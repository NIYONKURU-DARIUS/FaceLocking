"""
Identity Manager: Face Association, Body ReID Gallery, and Identity Continuity
==============================================================================
Maintains identity bindings across time by fusing:
1. Facial identity (YuNet + ArcFace) when face is visible.
2. Whole-body appearance gallery (OSNet x0.25) updated across different angles.
3. Multi-hypothesis matching to re-identify persons when faces are hidden.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class PersonProfile:
    name: str
    is_target: bool = False
    face_embeddings: List[np.ndarray] = field(default_factory=list)
    body_embeddings: List[np.ndarray] = field(default_factory=list)
    last_seen_frame: int = -1
    last_face_frame: int = -1
    total_face_matches: int = 0
    total_body_matches: int = 0
    max_body_gallery_size: int = 50

    def add_body_embedding(self, feat: np.ndarray, min_diversity: float = 0.05):
        """Add body embedding to gallery if it provides new appearance diversity."""
        feat = feat / (np.linalg.norm(feat) + 1e-6)
        if len(self.body_embeddings) == 0:
            self.body_embeddings.append(feat)
            return

        # Check maximum similarity to existing templates
        sims = [float(np.dot(feat, b)) for b in self.body_embeddings]
        max_sim = max(sims)
        
        # If sufficiently diverse or gallery isn't full, add it
        if max_sim < (1.0 - min_diversity) or len(self.body_embeddings) < 10:
            if len(self.body_embeddings) >= self.max_body_gallery_size:
                # Evict oldest
                self.body_embeddings.pop(0)
            self.body_embeddings.append(feat)

    def match_body(self, feat: np.ndarray) -> float:
        """Compute highest cosine similarity against this person's body gallery."""
        if not self.body_embeddings:
            return 0.0
        feat = feat / (np.linalg.norm(feat) + 1e-6)
        sims = [float(np.dot(feat, b)) for b in self.body_embeddings]
        # Return top-3 average or max
        top_k = sorted(sims, reverse=True)[:3]
        return float(np.mean(top_k))


class IdentityManager:
    """
    Manages identity profiles, associations between face detections and body tracks,
    and body-based re-identification when faces are not visible.
    """
    def __init__(
        self,
        face_match_thresh: float = 0.40,
        body_match_thresh: float = 0.78,
        target_name: Optional[str] = None,
    ):
        self.face_match_thresh = face_match_thresh
        self.body_match_thresh = body_match_thresh
        self.target_name = target_name
        self.profiles: Dict[str, PersonProfile] = {}
        
        # Track ID to identity name mapping
        self.track_to_identity: Dict[int, str] = {}
        self.track_mode: Dict[int, str] = {}  # "FACE", "BODY", "KALMAN"

        if self.target_name:
            self.get_or_create_profile(self.target_name, is_target=True)

    def get_or_create_profile(self, name: str, is_target: bool = False) -> PersonProfile:
        if name not in self.profiles:
            is_tgt = is_target or (self.target_name and name.lower() == self.target_name.lower())
            self.profiles[name] = PersonProfile(name=name, is_target=is_tgt)
        return self.profiles[name]

    def register_face_db(self, db_names: List[str], db_embeddings: List[np.ndarray]):
        """Initialize profiles with pre-enrolled face database."""
        for name, emb in zip(db_names, db_embeddings):
            profile = self.get_or_create_profile(name)
            profile.face_embeddings.append(emb)

    def associate_face(
        self,
        track_id: int,
        identity_name: str,
        face_score: float,
        body_feat: Optional[np.ndarray],
        frame_id: int,
    ):
        """Bind track to a face match and update its body appearance gallery (clean ground truth)."""
        profile = self.get_or_create_profile(identity_name)
        profile.last_seen_frame = frame_id
        profile.last_face_frame = frame_id
        profile.total_face_matches += 1

        self.track_to_identity[track_id] = identity_name
        self.track_mode[track_id] = "FACE"

        # Only add to gallery when face is verified! This prevents gallery poisoning.
        if body_feat is not None:
            profile.add_body_embedding(body_feat)

    def reidentify_by_body(
        self,
        track_id: int,
        body_feat: np.ndarray,
        frame_id: int,
        exclude_active: bool = True,
    ) -> Tuple[Optional[str], float]:
        """
        Attempt to identify a person track using body appearance when face is hidden.
        Conservative matching: does NOT poison gallery, and enforces uniqueness.
        """
        best_name = None
        best_score = 0.0

        # Find identities already actively confirmed on other tracks
        active_identities = set()
        if exclude_active:
            for tid, name in self.track_to_identity.items():
                if tid != track_id and name:
                    active_identities.add(name)

        for name, profile in self.profiles.items():
            # A person cannot be in two places at once in the same frame
            if exclude_active and name in active_identities:
                continue

            score = profile.match_body(body_feat)
            if score > best_score:
                best_score = score
                best_name = name

        # Strict conservative threshold for new body re-identification
        if best_name is not None and best_score >= self.body_match_thresh:
            self.track_to_identity[track_id] = best_name
            self.track_mode[track_id] = "BODY"
            profile = self.profiles[best_name]
            profile.last_seen_frame = frame_id
            profile.total_body_matches += 1
            # CRITICAL: Do NOT add body_feat here without face verification!
            return best_name, best_score

        return None, best_score

    def get_track_identity(self, track_id: int) -> Tuple[Optional[str], str]:
        """Returns (identity_name, mode). Mode is 'FACE', 'BODY', 'KALMAN', or 'UNKNOWN'."""
        name = self.track_to_identity.get(track_id)
        mode = self.track_mode.get(track_id, "KALMAN" if name else "UNKNOWN")
        return name, mode

    def update_track_continuity(self, track_id: int, body_feat: Optional[np.ndarray], frame_id: int):
        """Called when a track is updated without a face detection."""
        name = self.track_to_identity.get(track_id)
        if name:
            profile = self.profiles.get(name)
            if profile:
                profile.last_seen_frame = frame_id
                # Only add if the track was verified by face very recently (within 10 frames)
                if body_feat is not None and (frame_id - profile.last_face_frame) <= 10:
                    profile.add_body_embedding(body_feat, min_diversity=0.08)

    def cleanup_stale_tracks(self, active_track_ids: List[int]):
        """Remove tracks that have ceased to exist."""
        active_set = set(active_track_ids)
        stale = [tid for tid in self.track_to_identity if tid not in active_set]
        for tid in stale:
            self.track_to_identity.pop(tid, None)
            self.track_mode.pop(tid, None)
