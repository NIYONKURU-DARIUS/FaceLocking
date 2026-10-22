"""
ByteTrack: Multi-Object Tracking by Associating Every Detection Box
===================================================================
CPU-optimized implementation of ByteTrack (Zhang et al.) with Kalman filtering
and 2-stage Hungarian matching. Includes smooth integration hooks for
body ReID feature vectors and face identity binding.
"""

from __future__ import annotations
from enum import IntEnum
from typing import List, Tuple, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    import lapx as lap
    _HAS_LAPX = True
except ImportError:
    _HAS_LAPX = False


class TrackState(IntEnum):
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class KalmanFilter:
    """
    Standard 8-dimensional Kalman filter for bounding box tracking:
    State: [x, y, a, h, vx, vy, va, vh]
    - (x, y): center coordinates
    - a: aspect ratio (width / height)
    - h: height
    - velocities for each
    """
    def __init__(self):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)

        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create track from unassociated measurement (x, y, a, h)."""
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3],
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3],
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = np.dot(self._motion_mat, mean)
        covariance = np.linalg.multi_dot((self._motion_mat, covariance, self._motion_mat.T)) + motion_cov
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))
        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T)) + innovation_cov
        return mean, covariance

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        projected_mean, projected_cov = self.project(mean, covariance)
        chol_factor, lower = np.linalg.cholesky(projected_cov), True
        kalman_gain = np.linalg.solve(chol_factor, (np.dot(covariance, self._update_mat.T)).T).T
        kalman_gain = np.linalg.solve(chol_factor.T, kalman_gain.T).T
        innovation = measurement - projected_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot((kalman_gain, projected_cov, kalman_gain.T))
        return new_mean, new_covariance


def bbox_xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [xc, yc, aspect_ratio, height]."""
    x1, y1, x2, y2 = box[:4]
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w / h, h], dtype=np.float32)


def bbox_xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    """Convert [xc, yc, aspect_ratio, height] to [x1, y1, x2, y2]."""
    xc, yc, a, h = xyah[:4]
    w = a * h
    return np.array([xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0], dtype=np.float32)


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two sets of [x1, y1, x2, y2] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    boxes_a = np.ascontiguousarray(boxes_a, dtype=np.float32)
    boxes_b = np.ascontiguousarray(boxes_b, dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.where(union > 0, intersection / np.maximum(union, 1e-6), 0.0)


def linear_assignment(cost_matrix: np.ndarray, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Solve linear sum assignment using lapx or scipy."""
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    if _HAS_LAPX:
        cost, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
        matches, unmatched_a, unmatched_b = [], [], []
        for ix, mx in enumerate(x):
            if mx >= 0:
                matches.append((ix, mx))
            else:
                unmatched_a.append(ix)
        for iy, my in enumerate(y):
            if my < 0:
                unmatched_b.append(iy)
        return matches, unmatched_a, unmatched_b
    else:
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches, unmatched_a, unmatched_b = [], [], []
        matched_rows, matched_cols = set(), set()
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= thresh:
                matches.append((r, c))
                matched_rows.add(r)
                matched_cols.add(c)
        for r in range(cost_matrix.shape[0]):
            if r not in matched_rows:
                unmatched_a.append(r)
        for c in range(cost_matrix.shape[1]):
            if c not in matched_cols:
                unmatched_b.append(c)
        return matches, unmatched_a, unmatched_b


class STrack:
    """Individual person track representing state, history, and ReID features."""
    _count = 0

    def __init__(self, tlbr: np.ndarray, score: float, feature: Optional[np.ndarray] = None):
        self.tlbr = np.asarray(tlbr, dtype=np.float32)  # [x1, y1, x2, y2]
        self.score = float(score)
        self.track_id = 0
        self.is_activated = False
        self.state = TrackState.New

        self.kalman_filter: Optional[KalmanFilter] = None
        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None

        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0
        self.time_since_update = 0

        # Body ReID features buffer
        self.curr_feat: Optional[np.ndarray] = feature
        self.features: List[np.ndarray] = []
        if feature is not None:
            self.features.append(feature)
        self.smooth_feat: Optional[np.ndarray] = feature

        # Bound identity
        self.identity: Optional[str] = None
        self.identity_score: float = 0.0
        self.face_visible_last_frame: int = -1

    @classmethod
    def next_id(cls) -> int:
        cls._count += 1
        return cls._count

    @classmethod
    def reset_id(cls):
        cls._count = 0

    def activate(self, kalman_filter: KalmanFilter, frame_id: int):
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(bbox_xyxy_to_xyah(self.tlbr))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.time_since_update = 0

    def re_activate(self, new_track: STrack, frame_id: int, new_id: bool = False):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, bbox_xyxy_to_xyah(new_track.tlbr)
        )
        self.tlbr = bbox_xyah_to_xyxy(self.mean[:4])
        self.tracklet_len += 1
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.time_since_update = 0
        self.score = new_track.score
        if new_id:
            self.track_id = self.next_id()
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)

    def update(self, new_track: STrack, frame_id: int):
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.time_since_update = 0
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, bbox_xyxy_to_xyah(new_track.tlbr)
        )
        self.tlbr = bbox_xyah_to_xyxy(self.mean[:4])
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)

    def predict(self):
        if self.mean is not None and self.covariance is not None:
            self.mean, self.covariance = self.kalman_filter.predict(self.mean, self.covariance)
            self.tlbr = bbox_xyah_to_xyxy(self.mean[:4])
        self.time_since_update += 1

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed

    def update_features(self, feat: np.ndarray, alpha: float = 0.9):
        feat = feat / (np.linalg.norm(feat) + 1e-6)
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = alpha * self.smooth_feat + (1 - alpha) * feat
            self.smooth_feat /= (np.linalg.norm(self.smooth_feat) + 1e-6)
        self.features.append(feat)
        if len(self.features) > 30:
            self.features.pop(0)


class ByteTracker:
    """
    ByteTrack multi-object tracker:
    - High-score detections matched first via IoU / Kalman prediction
    - Low-score detections matched second with remaining tracks
    - Handles lost track maintenance up to max_time_lost frames
    """
    def __init__(
        self,
        track_thresh: float = 0.5,
        high_thresh: float = 0.6,
        match_thresh: float = 0.8,
        max_time_lost: int = 30,
        min_box_area: float = 100.0,
    ):
        self.track_thresh = track_thresh
        self.high_thresh = high_thresh
        self.match_thresh = match_thresh
        self.max_time_lost = max_time_lost
        self.min_box_area = min_box_area

        self.kalman_filter = KalmanFilter()
        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []
        self.removed_stracks: List[STrack] = []
        self.frame_id = 0

    def update(
        self,
        bboxes: np.ndarray,
        scores: np.ndarray,
        features: Optional[List[np.ndarray]] = None
    ) -> List[STrack]:
        """
        Update tracker with current frame detections.
        bboxes: (N, 4) in [x1, y1, x2, y2]
        scores: (N,) confidence scores
        features: optional list of ReID feature vectors (length N)
        """
        self.frame_id += 1
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if len(bboxes) == 0:
            detections = []
        else:
            detections = []
            for i in range(len(bboxes)):
                area = (bboxes[i][2] - bboxes[i][0]) * (bboxes[i][3] - bboxes[i][1])
                if area < self.min_box_area:
                    continue
                feat = features[i] if (features is not None and i < len(features)) else None
                detections.append(STrack(bboxes[i], scores[i], feat))

        # Split detections into high and low score
        det_high = [d for d in detections if d.score >= self.track_thresh]
        det_low = [d for d in detections if 0.1 <= d.score < self.track_thresh]

        # Predict current locations for tracked and lost
        unconfirmed = []
        tracked = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked.append(track)

        track_pool = tracked + self.lost_stracks
        for t in track_pool:
            t.predict()

        # --- Step 1: Match high-score detections with tracked tracks ---
        if len(track_pool) > 0 and len(det_high) > 0:
            pool_boxes = np.array([t.tlbr for t in track_pool])
            det_boxes = np.array([d.tlbr for d in det_high])
            dists = 1.0 - box_iou_matrix(pool_boxes, det_boxes)
            matches, u_track, u_det_high = linear_assignment(dists, thresh=self.match_thresh)
        else:
            matches = []
            u_track = list(range(len(track_pool)))
            u_det_high = list(range(len(det_high)))

        for itr, idt in matches:
            track = track_pool[itr]
            det = det_high[idt]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # --- Step 2: Match low-score detections with remaining tracked tracks ---
        remain_tracked = [track_pool[i] for i in u_track if track_pool[i].state == TrackState.Tracked]
        if len(remain_tracked) > 0 and len(det_low) > 0:
            rem_boxes = np.array([t.tlbr for t in remain_tracked])
            low_boxes = np.array([d.tlbr for d in det_low])
            dists = 1.0 - box_iou_matrix(rem_boxes, low_boxes)
            matches2, u_rem_track, _ = linear_assignment(dists, thresh=0.5)
        else:
            matches2 = []
            u_rem_track = list(range(len(remain_tracked)))

        for itr, idt in matches2:
            track = remain_tracked[itr]
            det = det_low[idt]
            track.update(det, self.frame_id)
            activated_stracks.append(track)

        for itr in u_rem_track:
            track = remain_tracked[itr]
            track.mark_lost()
            lost_stracks.append(track)

        # --- Step 3: Match remaining high-score detections with unconfirmed tracks ---
        remain_det_high = [det_high[i] for i in u_det_high]
        if len(unconfirmed) > 0 and len(remain_det_high) > 0:
            unc_boxes = np.array([t.tlbr for t in unconfirmed])
            rem_det_boxes = np.array([d.tlbr for d in remain_det_high])
            dists = 1.0 - box_iou_matrix(unc_boxes, rem_det_boxes)
            matches3, u_unc, u_remain_det = linear_assignment(dists, thresh=0.7)
        else:
            matches3 = []
            u_unc = list(range(len(unconfirmed)))
            u_remain_det = list(range(len(remain_det_high)))

        for itr, idt in matches3:
            unconfirmed[itr].update(remain_det_high[idt], self.frame_id)
            activated_stracks.append(unconfirmed[itr])

        for itr in u_unc:
            track = unconfirmed[itr]
            track.mark_removed()
            removed_stracks.append(track)

        # --- Step 4: Initialize new tracks from unassociated high-score detections ---
        for idt in u_remain_det:
            track = remain_det_high[idt]
            if track.score >= self.high_thresh:
                track.activate(self.kalman_filter, self.frame_id)
                activated_stracks.append(track)

        # --- Step 5: Update lost tracks and remove dead tracks ---
        for track in self.lost_stracks:
            if self.frame_id - track.frame_id > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        # Consolidate state
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = self._merge_tracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = self._merge_tracks(self.tracked_stracks, refind_stracks)

        self.lost_stracks = [t for t in self.lost_stracks if t.state == TrackState.Lost]
        self.lost_stracks = self._merge_tracks(self.lost_stracks, lost_stracks)
        self.lost_stracks = [t for t in self.lost_stracks if t not in self.tracked_stracks]

        self.removed_stracks.extend(removed_stracks)

        # Output active tracked tracks
        return [t for t in self.tracked_stracks if t.is_activated]

    @staticmethod
    def _merge_tracks(base: List[STrack], new: List[STrack]) -> List[STrack]:
        track_map = {t.track_id: t for t in base}
        for t in new:
            track_map[t.track_id] = t
        return list(track_map.values())
