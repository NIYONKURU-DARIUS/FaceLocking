# src/whole_person_tracker.py
"""
Whole-Person Tracking & Face-Association Module (v2 - CPU-Only Full Stack)
==========================================================================
Maintains continuous person identity across extended facial loss (turning sideways,
facing away, temporary occlusions, distance) using the state-of-the-art CPU stack:

1. Face Detection:       YuNet (lightweight ONNX neural detector, 5 landmarks)
2. Person Detection:     YOLOX-Nano (CPU-optimized ONNX person detector)
3. Body Re-ID:           OSNet-x0.25 (512-D deep appearance feature gallery)
4. Temporal Tracking:    ByteTrack (Kalman Filter + 2-stage Hungarian matching)
5. Identity Fusion:      IdentityManager (Face verification + Multi-view body ReID)

Gracefully falls back to HOG / Haar / IoU if neural models are unavailable.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.align import align_face_5pt
from src.haar_5pt import FaceKpsBox, Haar5ptDetector
from src.recognize import (
    ArcFaceEmbedderONNX,
    FaceDBMatcher,
    load_db_npz,
)

# Phase 2: YuNet face detector
try:
    from src.yunet_detector import YuNetDetector
    _YUNET_AVAILABLE = True
except ImportError:
    _YUNET_AVAILABLE = False

# Phase 3: YOLOX person detector
try:
    from src.yolox_detector import YOLOXDetector, PersonBox
    _YOLOX_AVAILABLE = True
except ImportError:
    _YOLOX_AVAILABLE = False

# Phase 4: OSNet body ReID
try:
    from src.osnet_embedder import OSNetEmbedder
    _OSNET_AVAILABLE = True
except ImportError:
    _OSNET_AVAILABLE = False

# Phase 5: ByteTrack
try:
    from src.bytetrack import ByteTracker, STrack
    _BYTETRACK_AVAILABLE = True
except ImportError:
    _BYTETRACK_AVAILABLE = False

# Phase 6: Identity Manager
try:
    from src.identity_manager import IdentityManager
    _IDENTITY_MGR_AVAILABLE = True
except ImportError:
    _IDENTITY_MGR_AVAILABLE = False


# -----------------------------------------------------------------
# CONSTANTS & TUNABLES
# -----------------------------------------------------------------
CONFIDENCE_DECAY        = 0.96   # Slower, more persistent decay with ReID
CONFIDENCE_HIGH_THRESH  = 0.60   # >= 60% is CONFIRMED (Green)
CONFIDENCE_LOW_THRESH   = 0.57   # 57% - 59% is TEMPORARY (Orange), < 57% is UNKNOWN (Gray)
BODY_IOU_ASSOC_THRESH   = 0.20
FACE_BODY_MAX_DIST_FRAC = 1.50
VERIFY_EVERY_N          = 5
LOST_BODY_TIMEOUT       = 45
EMA_ALPHA               = 0.28
DEAD_ZONE               = 0.07

HOG_WIN_STRIDE  = (8, 8)
HOG_PADDING     = (4, 4)
HOG_SCALE       = 1.05
HOG_HIT_THRESH  = 0.5
HOG_MIN_AREA    = 4000


# -----------------------------------------------------------------
# ENUMS & DATA-CLASSES
# -----------------------------------------------------------------
class IdentityState(Enum):
    CONFIRMED  = auto()
    TEMPORARY  = auto()
    UNKNOWN    = auto()


@dataclass
class TrackingSignal:
    error_x:    float
    error_y:    float
    horizontal: str
    vertical:   str


@dataclass
class PersonTrack:
    track_id:    int
    body_box:    Tuple[int, int, int, int]
    face_box:    Optional[Tuple[int, int, int, int]] = None
    name:        Optional[str]                    = None
    state:       IdentityState                    = IdentityState.UNKNOWN
    confidence:  float                            = 0.0
    smooth_ctr:  Optional[np.ndarray]             = None
    lost_frames: int                              = 0
    frame_born:  int                              = 0
    source_mode: str                              = "KALMAN"  # "FACE", "BODY", "KALMAN"
    body_gallery_size: int                        = 0


# -----------------------------------------------------------------
# GEOMETRY HELPERS
# -----------------------------------------------------------------
def _box_iou(a: Tuple, b: Tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _box_centre(b: Tuple) -> np.ndarray:
    x1, y1, x2, y2 = b
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


def _box_diag(b: Tuple) -> float:
    x1, y1, x2, y2 = b
    return max(1.0, math.hypot(x2 - x1, y2 - y1))


# -----------------------------------------------------------------
# FALLBACK HOG DETECTOR
# -----------------------------------------------------------------
class HOGBodyDetector:
    """Wraps OpenCV HOG people detector as CPU fallback."""
    def __init__(self) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        scale_w = min(1.0, 640.0 / w)
        scale_h = min(1.0, 480.0 / h)
        scale   = min(scale_w, scale_h)
        small   = frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale)

        rects, _ = self.hog.detectMultiScale(
            small,
            winStride=HOG_WIN_STRIDE,
            padding=HOG_PADDING,
            scale=HOG_SCALE,
            hitThreshold=HOG_HIT_THRESH,
        )

        boxes: List[Tuple[int, int, int, int]] = []
        if rects is None or len(rects) == 0:
            return boxes

        for (x, y, bw, bh) in rects:
            x1 = int(x / scale)
            y1 = int(y / scale)
            x2 = int((x + bw) / scale)
            y2 = int((y + bh) / scale)
            if (x2 - x1) * (y2 - y1) >= HOG_MIN_AREA:
                boxes.append((x1, y1, x2, y2))

        boxes = self._nms(boxes)
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes

    @staticmethod
    def _nms(boxes: List[Tuple], iou_thresh: float = 0.45) -> List[Tuple]:
        if not boxes:
            return []
        boxes_s = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        kept = []
        sup  = [False] * len(boxes_s)
        for i, a in enumerate(boxes_s):
            if sup[i]: continue
            kept.append(a)
            for j, b in enumerate(boxes_s[i + 1:], i + 1):
                if _box_iou(a, b) > iou_thresh:
                    sup[j] = True
        return kept


# -----------------------------------------------------------------
# FACE-TO-BODY MAPPER
# -----------------------------------------------------------------
def map_faces_to_bodies(
    face_boxes: List[Tuple[int, int, int, int]],
    body_boxes: List[Tuple[int, int, int, int]],
) -> Dict[int, int]:
    """Greedy one-to-one assignment: face_idx -> body_idx using head containment."""
    if not face_boxes or not body_boxes:
        return {}

    scores = np.full((len(face_boxes), len(body_boxes)), -1e9, dtype=np.float64)
    for fi, fb in enumerate(face_boxes):
        fc = _box_centre(fb)
        for bi, bb in enumerate(body_boxes):
            bx1, by1, bx2, by2 = bb
            bh = max(1, by2 - by1)
            bw = max(1, bx2 - bx1)
            # Face center should lie in the upper portion of the body box
            in_x = (bx1 - 0.15 * bw) <= fc[0] <= (bx2 + 0.15 * bw)
            in_y = (by1 - 0.25 * bh) <= fc[1] <= (by1 + 0.65 * bh)
            if in_x and in_y:
                dist_norm = abs(fc[1] - (by1 + 0.15 * bh)) / bh
                scores[fi, bi] = 1.0 - dist_norm
            else:
                bc = _box_centre(bb)
                dist_norm = float(np.linalg.norm(fc - bc)) / _box_diag(bb)
                if dist_norm <= 1.2:
                    scores[fi, bi] = -dist_norm

    assignments: Dict[int, int] = {}
    for _ in range(min(len(face_boxes), len(body_boxes))):
        fi, bi = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[fi, bi] < -2.0:
            break
        assignments[int(fi)] = int(bi)
        scores[fi, :] = -1e9
        scores[:, bi] = -1e9

    return assignments


def _confidence_to_state(c: float) -> IdentityState:
    if c >= CONFIDENCE_HIGH_THRESH:
        return IdentityState.CONFIRMED
    if c >= CONFIDENCE_LOW_THRESH:
        return IdentityState.TEMPORARY
    return IdentityState.UNKNOWN


# -----------------------------------------------------------------
# WHOLE-PERSON TRACKER
# -----------------------------------------------------------------
class WholePersonTracker:
    """
    Top-level tracker integrating:
    - YuNet face detection with 5-point alignment
    - YOLOX-Nano person detection (with HOG fallback)
    - OSNet body appearance embeddings
    - ByteTrack multi-object tracking (with Kalman filter)
    - IdentityManager for face-to-body binding & body ReID
    """

    def __init__(
        self,
        target_name:  str,
        detector:     Haar5ptDetector | YuNetDetector,
        embedder:     ArcFaceEmbedderONNX,
        matcher:      FaceDBMatcher,
        verify_every: int   = VERIFY_EVERY_N,
        dead_zone:    float = DEAD_ZONE,
        use_yolox:    bool  = True,
        use_osnet:    bool  = True,
        use_bytetrack: bool = True,
    ) -> None:
        self.detector     = detector
        self.embedder     = embedder
        self.matcher      = matcher
        self.verify_every = verify_every
        self.dead_zone    = dead_zone

        # Target resolution
        matched_target = None
        for k in self.matcher.db.keys():
            if k.lower() == target_name.lower():
                matched_target = k
                break
        self.target_name = matched_target if matched_target is not None else target_name

        self.target_aliases = set([self.target_name.lower()])
        self.target_emb = None
        if self.target_name in self.matcher.db:
            self.target_emb = self.matcher.db[self.target_name].reshape(-1).astype(np.float32)
            for k, emb in self.matcher.db.items():
                d = 1.0 - float(np.dot(self.target_emb, emb.reshape(-1).astype(np.float32)))
                if d <= 0.28:
                    self.target_aliases.add(k.lower())

        # 1. Person Detector: YOLOX with HOG fallback
        self.yolox: Optional[YOLOXDetector] = None
        if use_yolox and _YOLOX_AVAILABLE and Path("models/yolox_nano.onnx").exists():
            try:
                self.yolox = YOLOXDetector("models/yolox_nano.onnx")
                print("[WPT] Person detector: YOLOX-Nano (CPU ONNX)")
            except Exception as e:
                print(f"[WPT] Failed to load YOLOX: {e}. Falling back to HOG.")
        self.hog_det = HOGBodyDetector() if self.yolox is None else None

        # 2. Body ReID: OSNet
        self.osnet: Optional[OSNetEmbedder] = None
        if use_osnet and _OSNET_AVAILABLE and Path("models/osnet_x0_25_msmt17.onnx").exists():
            try:
                self.osnet = OSNetEmbedder("models/osnet_x0_25_msmt17.onnx")
                print("[WPT] Body Re-ID: OSNet-x0.25 (CPU ONNX)")
            except Exception as e:
                print(f"[WPT] Failed to load OSNet: {e}.")

        # 3. Tracker: ByteTrack
        self.bytetracker: Optional[ByteTracker] = None
        if use_bytetrack and _BYTETRACK_AVAILABLE:
            self.bytetracker = ByteTracker(track_thresh=0.45, high_thresh=0.55, match_thresh=0.75)
            print("[WPT] Tracker: ByteTrack (Kalman + 2-Stage Matching)")

        # 4. Identity Manager
        self.identity_mgr: Optional[IdentityManager] = None
        if _IDENTITY_MGR_AVAILABLE:
            self.identity_mgr = IdentityManager(
                face_match_thresh=self.matcher.dist_thresh,
                body_match_thresh=0.78,
                target_name=self.target_name,
            )
            names = list(self.matcher.db.keys())
            embs = [self.matcher.db[k].reshape(-1).astype(np.float32) for k in names]
            self.identity_mgr.register_face_db(names, embs)

        # Legacy fallback track store
        self._tracks: List[PersonTrack] = []
        self._next_id: int = 1
        self._frame_idx: int = 0
        self._verify_ctr: int = 0

    def update(self, frame: np.ndarray) -> Tuple[
        List[PersonTrack],
        Optional[PersonTrack],
        Optional[TrackingSignal],
    ]:
        self._frame_idx += 1
        self._verify_ctr += 1

        # 1. Person Detection (YOLOX-Nano or HOG)
        body_boxes: List[Tuple[int, int, int, int]] = []
        body_scores: List[float] = []
        if self.yolox is not None:
            pb_list = self.yolox.detect(frame)
            body_boxes = [pb.box_xyxy for pb in pb_list]
            body_scores = [pb.score for pb in pb_list]
        elif self.hog_det is not None:
            body_boxes = self.hog_det.detect(frame)
            body_scores = [0.85] * len(body_boxes)

        # 2. Face Detection (YuNet or Haar)
        face_objects: List[FaceKpsBox] = self.detector.detect(frame, max_faces=8)
        face_boxes = [(f.x1, f.y1, f.x2, f.y2) for f in face_objects]

        # 3. Pseudo-body fallback if person detector missed someone who has a visible face
        if not body_boxes and face_boxes:
            body_boxes = [self._face_to_pseudo_body(fb) for fb in face_boxes]
            body_scores = [0.70] * len(body_boxes)

        # 4. Extract OSNet Body ReID embeddings
        body_feats: List[Optional[np.ndarray]] = [None] * len(body_boxes)
        if self.osnet is not None and body_boxes:
            try:
                feats = self.osnet.extract_boxes(frame, body_boxes)
                body_feats = [f for f in feats]
            except Exception:
                pass

        # 5. Face-to-Body spatial association
        face_to_body = map_faces_to_bodies(face_boxes, body_boxes)
        body_to_face = {bi: fi for fi, bi in face_to_body.items()}

        # 6. Face Verification: Run immediately every frame until target is locked, then rate-limit
        target_locked = False
        if self.identity_mgr:
            for tid, name in self.identity_mgr.track_to_identity.items():
                if name == self.target_name:
                    target_locked = True
                    break

        do_verify = (not target_locked) or (self._verify_ctr >= self.verify_every)
        if do_verify:
            self._verify_ctr = 0

        face_verified_names: Dict[int, Optional[str]] = {}
        for fi, face_obj in enumerate(face_objects):
            if do_verify:
                face_verified_names[fi] = self._verify_identity(frame, face_obj)

        # 7. Tracking & Identity Update
        all_tracks: List[PersonTrack] = []
        if self.bytetracker is not None:
            boxes_np = np.array(body_boxes, dtype=np.float32) if body_boxes else np.empty((0, 4), dtype=np.float32)
            scores_np = np.array(body_scores, dtype=np.float32) if body_scores else np.empty((0,), dtype=np.float32)
            
            stracks = self.bytetracker.update(boxes_np, scores_np, body_feats)
            active_ids = [st.track_id for st in stracks]
            if self.identity_mgr:
                self.identity_mgr.cleanup_stale_tracks(active_ids)

            for st in stracks:
                x1, y1, x2, y2 = [int(v) for v in st.tlbr]
                body_box = (x1, y1, x2, y2)
                tid = st.track_id

                # Find which detection index corresponds to this strack
                matched_di = None
                best_iou = 0.30
                for di, bb in enumerate(body_boxes):
                    iou = _box_iou(body_box, bb)
                    if iou > best_iou:
                        best_iou = iou
                        matched_di = di

                # Check face binding
                face_box = None
                verified_name = None
                matched_feat = body_feats[matched_di] if (matched_di is not None and matched_di < len(body_feats)) else st.curr_feat

                if matched_di is not None and matched_di in body_to_face:
                    fi = body_to_face[matched_di]
                    face_box = face_boxes[fi]
                    verified_name = face_verified_names.get(fi)

                # Fuse with IdentityManager
                assigned_name = None
                source_mode = "KALMAN"
                gallery_size = 0

                if self.identity_mgr is not None:
                    if verified_name is not None:
                        # Face recognized: bind track and update body gallery!
                        self.identity_mgr.associate_face(
                            track_id=tid,
                            identity_name=verified_name,
                            face_score=0.85,
                            body_feat=matched_feat,
                            frame_id=self._frame_idx,
                        )
                        assigned_name = verified_name
                        source_mode = "FACE"
                    else:
                        # Face not verified this frame or face turned away:
                        # Maintain track continuity through ByteTrack & body appearance
                        curr_name, mode = self.identity_mgr.get_track_identity(tid)
                        if curr_name is not None:
                            assigned_name = curr_name
                            source_mode = "FACE" if (face_box is not None and mode == "FACE") else "BODY"
                            self.identity_mgr.update_track_continuity(tid, matched_feat, self._frame_idx)
                        elif matched_feat is not None and face_box is None:
                            # Re-identify an unassociated track via body gallery ONLY when face is not visible
                            reid_name, reid_sim = self.identity_mgr.reidentify_by_body(
                                tid, matched_feat, self._frame_idx, exclude_active=True
                            )
                            if reid_name is not None:
                                assigned_name = reid_name
                                source_mode = "BODY"

                    if assigned_name and assigned_name in self.identity_mgr.profiles:
                        gallery_size = len(self.identity_mgr.profiles[assigned_name].body_embeddings)

                # Maintain confidence
                if assigned_name is not None:
                    if source_mode == "FACE":
                        st.identity_score = min(1.0, (st.identity_score or 0.70) + 0.15)
                    elif source_mode == "BODY":
                        st.identity_score = max(0.0, (st.identity_score or 0.65) * 0.99)
                    else:
                        st.identity_score = max(0.0, (st.identity_score or 0.50) * CONFIDENCE_DECAY)
                else:
                    st.identity_score = max(0.0, (st.identity_score or 0.0) * CONFIDENCE_DECAY)

                state = _confidence_to_state(st.identity_score) if assigned_name else IdentityState.UNKNOWN
                ctr = _box_centre(body_box)

                all_tracks.append(PersonTrack(
                    track_id=tid,
                    body_box=body_box,
                    face_box=face_box,
                    name=assigned_name,
                    state=state,
                    confidence=st.identity_score,
                    smooth_ctr=ctr,
                    lost_frames=st.time_since_update,
                    frame_born=st.start_frame,
                    source_mode=source_mode,
                    body_gallery_size=gallery_size,
                ))

        else:
            # Fallback legacy track manager
            all_tracks = self._update_legacy(body_boxes, face_boxes, face_to_body, face_verified_names)

        # 8. Find target track
        target_track = self._find_target_track(all_tracks)

        # 9. Centring signal
        signal: Optional[TrackingSignal] = None
        if target_track is not None and target_track.smooth_ctr is not None:
            signal = self._position_signal(target_track.smooth_ctr, frame.shape)

        return all_tracks, target_track, signal

    def _update_legacy(self, body_boxes, face_boxes, face_associations, face_verified_names) -> List[PersonTrack]:
        body_to_face = {v: k for k, v in face_associations.items()}
        matched_tracks = {}
        matched_detections = set()

        if self._tracks and body_boxes:
            iou_mat = np.zeros((len(self._tracks), len(body_boxes)))
            for ti, trk in enumerate(self._tracks):
                for di, bb in enumerate(body_boxes):
                    iou_mat[ti, di] = _box_iou(trk.body_box, bb)
            while True:
                ti, di = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
                if iou_mat[ti, di] < BODY_IOU_ASSOC_THRESH:
                    break
                matched_tracks[int(ti)] = int(di)
                matched_detections.add(int(di))
                iou_mat[ti, :] = -1.0
                iou_mat[:, di] = -1.0

        for ti, trk in enumerate(self._tracks):
            if ti in matched_tracks:
                di = matched_tracks[ti]
                trk.body_box = body_boxes[di]
                trk.lost_frames = 0
                ctr = _box_centre(trk.body_box)
                trk.smooth_ctr = ctr if trk.smooth_ctr is None else EMA_ALPHA * ctr + (1.0 - EMA_ALPHA) * trk.smooth_ctr
                if di in body_to_face:
                    fi = body_to_face[di]
                    trk.face_box = face_boxes[fi]
                    vname = face_verified_names.get(fi)
                    if vname is not None:
                        trk.name = vname
                        trk.confidence = min(1.0, trk.confidence + 0.25)
                        trk.source_mode = "FACE"
                    elif trk.name is not None:
                        trk.confidence = max(0.0, trk.confidence * 0.98)
                        trk.source_mode = "BODY"
                else:
                    trk.face_box = None
                    if trk.name is not None:
                        trk.confidence = trk.confidence * CONFIDENCE_DECAY
                        trk.source_mode = "BODY"
            else:
                trk.lost_frames += 1
                trk.face_box = None
                if trk.name is not None:
                    trk.confidence = trk.confidence * CONFIDENCE_DECAY
                    trk.source_mode = "KALMAN"

            if trk.name is not None:
                trk.state = _confidence_to_state(trk.confidence)
            else:
                trk.state = IdentityState.UNKNOWN

        for di, bb in enumerate(body_boxes):
            if di in matched_detections:
                continue
            trk = PersonTrack(
                track_id=self._next_id,
                body_box=bb,
                smooth_ctr=_box_centre(bb),
                frame_born=self._frame_idx,
            )
            self._next_id += 1
            if di in body_to_face:
                fi = body_to_face[di]
                trk.face_box = face_boxes[fi]
                vname = face_verified_names.get(fi)
                if vname is not None:
                    trk.name = vname
                    trk.confidence = 0.65
                    trk.state = _confidence_to_state(trk.confidence)
                    trk.source_mode = "FACE"
            self._tracks.append(trk)

        self._tracks = [t for t in self._tracks if t.lost_frames < LOST_BODY_TIMEOUT]
        return self._tracks

    def _verify_identity(self, frame: np.ndarray, face_obj: FaceKpsBox) -> Optional[str]:
        try:
            aligned, _ = align_face_5pt(frame, face_obj.kps, out_size=(112, 112))
            emb = self.embedder.embed(aligned)

            dist_target = 1.0 - float(np.dot(emb, self.target_emb)) if self.target_emb is not None else 1.0
            result = self.matcher.match(emb)

            if (self._frame_idx % 15 == 0) or (dist_target <= self.matcher.dist_thresh):
                outcome = self.target_name if dist_target <= self.matcher.dist_thresh else (result.name if result.accepted else "UNKNOWN")
                print(f"[Face Verify] target='{self.target_name}' dist={dist_target:.3f} (thresh={self.matcher.dist_thresh:.2f}) -> {outcome}")

            if dist_target <= self.matcher.dist_thresh:
                return self.target_name

            if result.accepted and result.name:
                if result.name.lower() in self.target_aliases:
                    return self.target_name
                return result.name
            return None
        except Exception:
            return None

    def _find_target_track(self, tracks: List[PersonTrack]) -> Optional[PersonTrack]:
        candidates = [
            t for t in tracks
            if t.name == self.target_name
            and t.state != IdentityState.UNKNOWN
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda t: t.confidence)

    def _position_signal(self, smooth_ctr: np.ndarray, shape: Tuple) -> TrackingSignal:
        H, W = shape[:2]
        ex = float((smooth_ctr[0] - W / 2.0) / (W / 2.0))
        ey = float((smooth_ctr[1] - H / 2.0) / (H / 2.0))
        horiz = "LEFT" if ex < -self.dead_zone else ("RIGHT" if ex > self.dead_zone else "CENTER")
        vert = "UP" if ey < -self.dead_zone else ("DOWN" if ey > self.dead_zone else "CENTER")
        return TrackingSignal(ex, ey, horiz, vert)

    @staticmethod
    def _face_to_pseudo_body(face_box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = face_box
        fw, fh = x2 - x1, y2 - y1
        pad_x = int(0.15 * fw)
        return (max(0, x1 - pad_x), y1, x2 + pad_x, y2 + int(2.5 * fh))


# -----------------------------------------------------------------
# VISUALISATION
# -----------------------------------------------------------------
_STATE_COLOURS = {
    IdentityState.CONFIRMED: (0, 220, 0),
    IdentityState.TEMPORARY: (0, 165, 255),
    IdentityState.UNKNOWN:   (90, 90, 90),
}
_STATE_LABELS = {
    IdentityState.CONFIRMED: "CONFIRMED",
    IdentityState.TEMPORARY: "TEMPORARY",
    IdentityState.UNKNOWN:   "UNKNOWN",
}


def draw_badge(
    frame: np.ndarray,
    text: str,
    xy: Tuple[int, int],
    fg_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (20, 20, 20),
    scale: float = 0.50,
    pad: int = 4,
) -> None:
    x, y = xy
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    H, W = frame.shape[:2]

    x1 = max(0, x - pad)
    y1 = max(0, y - th - pad)
    x2 = min(W - 1, x + tw + pad)
    y2 = min(H - 1, y + baseline + pad)

    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (75, 75, 75), 1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg_color, 1, cv2.LINE_AA)


def draw_label(frame: np.ndarray, text: str, xy: Tuple[int, int], colour: Tuple[int, int, int], scale: float = 0.50):
    """Backward-compatible label drawer."""
    draw_badge(frame, text, xy, fg_color=colour, bg_color=(20, 20, 20), scale=scale)


def draw_confidence_bar(frame: np.ndarray, x1: int, y2: int, x2: int, confidence: float, colour: Tuple[int, int, int]):
    bw = max(1, x2 - x1)
    bar_h = 6
    bar_w = max(0, min(bw, int(bw * confidence)))
    cv2.rectangle(frame, (x1, y2 + 2), (x2, y2 + 2 + bar_h), (40, 40, 40), -1)
    if bar_w > 0:
        cv2.rectangle(frame, (x1, y2 + 2), (x1 + bar_w, y2 + 2 + bar_h), colour, -1)


def render_overlay(
    frame: np.ndarray,
    all_tracks: List[PersonTrack],
    target_track: Optional[PersonTrack],
    signal: Optional[TrackingSignal],
    target_name: str,
    frame_idx: int,
    fps: float,
) -> np.ndarray:
    vis = frame.copy()
    H, W = vis.shape[:2]

    for trk in all_tracks:
        is_target = (target_track is not None and trk.track_id == target_track.track_id)
        x1, y1, x2, y2 = trk.body_box

        if is_target:
            mode_tag = f"[{trk.source_mode}]"
            pct = int(trk.confidence * 100)

            # >= 60%: CONFIRMED (Green)
            # 57% - 59%: TEMPORARY (Orange)
            # < 57%: UNKNOWN (Gray)
            if trk.confidence >= 0.60:
                colour = (0, 220, 0)    # Green (CONFIRMED)
                lbl = f"CONFIRMED: {target_name} {mode_tag} {pct}%"
            elif trk.confidence >= 0.57:
                colour = (0, 140, 255)  # Orange (TEMPORARY)
                lbl = f"TEMPORARY: {target_name} {mode_tag} {pct}%"
            else:
                colour = (90, 90, 90)   # Gray (UNKNOWN)
                lbl = f"UNKNOWN {pct}%"

            cv2.rectangle(vis, (x1, y1), (x2, y2), colour, 3)
            draw_confidence_bar(vis, x1, y2, x2, trk.confidence, colour)
            draw_badge(vis, lbl, (x1, max(20, y1 - 8)), fg_color=(255, 255, 255), bg_color=colour, scale=0.52)

            if trk.face_box is not None:
                fx1, fy1, fx2, fy2 = trk.face_box
                cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), (0, 255, 255), 2)
                draw_badge(vis, "Face Locked", (fx1, max(18, fy1 - 4)), fg_color=(0, 0, 0), bg_color=(0, 255, 255), scale=0.40)

            if trk.smooth_ctr is not None:
                cx, cy = int(trk.smooth_ctr[0]), int(trk.smooth_ctr[1])
                cv2.circle(vis, (cx, cy), 6, colour, -1)
                cv2.circle(vis, (cx, cy), 2, (255, 255, 255), -1)

        else:
            if trk.name is not None and trk.state != IdentityState.UNKNOWN:
                known_colour = (200, 180, 0) if trk.state == IdentityState.CONFIRMED else (180, 100, 0)
                state_str = _STATE_LABELS[trk.state]
                mode_tag = f"[{trk.source_mode}]"
                cv2.rectangle(vis, (x1, y1), (x2, y2), known_colour, 2)
                draw_confidence_bar(vis, x1, y2, x2, trk.confidence, known_colour)

                lbl = f"ID: {trk.name} {mode_tag} {int(trk.confidence * 100)}%"
                draw_badge(vis, lbl, (x1, max(20, y1 - 8)), fg_color=(0, 0, 0), bg_color=known_colour, scale=0.50)

                if trk.face_box is not None:
                    fx1, fy1, fx2, fy2 = trk.face_box
                    cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), known_colour, 2)
            else:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (110, 110, 110), 1)
                lbl = f"Person #{trk.track_id}: Unknown"
                draw_badge(vis, lbl, (x1, max(20, y1 - 8)), fg_color=(190, 190, 190), bg_color=(35, 35, 35), scale=0.44)

                if trk.face_box is not None:
                    fx1, fy1, fx2, fy2 = trk.face_box
                    cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), (90, 90, 90), 1)

    # Dead-zone box
    dz = DEAD_ZONE
    cv2.rectangle(
        vis,
        (int(W * (0.5 - dz / 2)), int(H * (0.5 - dz / 2))),
        (int(W * (0.5 + dz / 2)), int(H * (0.5 + dz / 2))),
        (100, 100, 100), 1,
    )

    # Top HUD
    if target_track is not None:
        col = _STATE_COLOURS[target_track.state]
        st  = _STATE_LABELS[target_track.state]
        mode = target_track.source_mode
        gallery_info = f" | Body Gallery: {target_track.body_gallery_size}" if target_track.body_gallery_size > 0 else ""
        hud_text = f"TARGET: {target_name} [{st} - {mode}]{gallery_info} | Conf: {int(target_track.confidence * 100)}%"
        draw_badge(vis, hud_text, (12, 28), fg_color=(255, 255, 255), bg_color=col, scale=0.55)

        if signal is not None:
            sig_text = f"Direction: {signal.horizontal:6s} | {signal.vertical:6s}  (err_x={signal.error_x:+.2f}, err_y={signal.error_y:+.2f})"
            draw_badge(vis, sig_text, (12, 58), fg_color=(0, 240, 255), bg_color=(25, 25, 25), scale=0.48)
    else:
        draw_badge(vis, f"SEARCHING FOR TARGET: {target_name}", (12, 28), fg_color=(255, 255, 255), bg_color=(0, 0, 180), scale=0.55)

    # Bottom status bar
    draw_badge(vis, f"FPS: {fps:4.1f} | Frame: {frame_idx:5d} | Stack: YuNet+YOLOX+OSNet+ByteTrack", (12, H - 14), fg_color=(200, 200, 200), bg_color=(20, 20, 20), scale=0.40)
    draw_badge(vis, "Press [q] to exit", (W - 145, H - 14), fg_color=(200, 200, 200), bg_color=(20, 20, 20), scale=0.40)

    return vis


def build_signal_dict(frame_idx, all_tracks, target_track, signal, target_name) -> dict:
    d = {
        "part":            3,
        "frame":           frame_idx,
        "target":          target_name,
        "target_state":    target_track.state.name if target_track else "SEARCHING",
        "target_conf":     round(target_track.confidence, 4) if target_track else 0.0,
        "identity_locked": target_track is not None,
        "source_mode":     target_track.source_mode if target_track else "NONE",
        "tracks": [
            {
                "id":          t.track_id,
                "name":        t.name,
                "state":       t.state.name,
                "confidence":  round(t.confidence, 4),
                "has_face":    t.face_box is not None,
                "source_mode": t.source_mode,
                "body_box":    list(t.body_box),
            }
            for t in all_tracks
        ],
    }
    if signal is not None:
        d.update(
            error_x    = round(signal.error_x, 4),
            error_y    = round(signal.error_y, 4),
            horizontal = signal.horizontal,
            vertical   = signal.vertical,
        )
    return d


# -----------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="CPU-Only Whole-Person Tracking with YuNet, YOLOX, OSNet & ByteTrack"
    )
    parser.add_argument("--target",     required=True,            help="enrolled identity to track")
    parser.add_argument("--camera",     type=int,  default=0,     help="camera index (default 0)")
    parser.add_argument("--threshold",  type=float,default=0.45,  help="ArcFace distance threshold")
    parser.add_argument("--signal",     action="store_true",      help="headless JSON-per-frame output")
    parser.add_argument("--max-frames", type=int,  default=0,     help="stop after N frames (0=inf)")
    parser.add_argument("--width",      type=int,  default=0,     help="camera width override")
    parser.add_argument("--height",     type=int,  default=0,     help="camera height override")
    parser.add_argument("--decay",      type=float,default=CONFIDENCE_DECAY,
                        help=f"per-frame confidence decay lambda (default {CONFIDENCE_DECAY})")
    args = parser.parse_args()

    # 1. Face Detector: YuNet with Haar fallback
    if _YUNET_AVAILABLE and Path("models/face_detection_yunet_2023mar.onnx").exists():
        detector = YuNetDetector(min_confidence=0.50, max_faces=8)
        print("[WPT] Face detector: YuNet (CPU ONNX)")
    else:
        detector = Haar5ptDetector(min_size=(60, 60), debug=False, max_faces=8)
        print("[WPT] Face detector: Haar + MediaPipe (YuNet fallback)")

    embedder = ArcFaceEmbedderONNX(model_path="models/embedder_arcface.onnx", input_size=(112, 112))
    matcher  = FaceDBMatcher(load_db_npz(Path("data/db/face_db.npz")), dist_thresh=args.threshold)

    tracker = WholePersonTracker(
        target_name   = args.target,
        detector      = detector,
        embedder      = embedder,
        matcher       = matcher,
        use_yolox     = True,
        use_osnet     = True,
        use_bytetrack = True,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    if args.width > 0 and args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not args.signal:
        cv2.namedWindow("Whole-Person Tracker (YuNet + YOLOX + OSNet + ByteTrack)", cv2.WINDOW_NORMAL)

    frame_idx = 0
    t0        = time.time()
    fps       = 0.0
    fps_count = 0

    print(f"[WPT] Target: '{args.target}'  |  Press q to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WPT] Camera read failed.")
                break

            frame_idx += 1
            fps_count += 1
            elapsed    = time.time() - t0
            if elapsed >= 1.0:
                fps       = fps_count / elapsed
                fps_count = 0
                t0        = time.time()

            all_tracks, target_track, signal = tracker.update(frame)

            if args.signal:
                d = build_signal_dict(frame_idx, all_tracks, target_track, signal, args.target)
                print(json.dumps(d, sort_keys=True), flush=True)
            else:
                vis = render_overlay(frame, all_tracks, target_track, signal,
                                     args.target, frame_idx, fps)
                cv2.imshow("Whole-Person Tracker (YuNet + YOLOX + OSNet + ByteTrack)", vis)

            if args.max_frames and frame_idx >= args.max_frames:
                print(f"[WPT] max-frames={args.max_frames} reached.")
                break

            if not args.signal:
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"[WPT] Done. {frame_idx} frames processed.")


if __name__ == "__main__":
    main()
