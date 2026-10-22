"""
OSNet Person Re-Identification Embedder (CPU-optimized ONNX)
============================================================
Extracts 512-D L2-normalized deep body appearance embeddings from
person crops using the lightweight Omni-Scale Network (OSNet x0.25).
Enables robust cross-temporal person re-identification and tracking
even when faces are turned sideways, obscured, or facing away from the camera.
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Tuple, Optional
import cv2
import numpy as np
import onnxruntime as ort


class OSNetEmbedder:
    """
    Lightweight CPU body ReID embedder based on OSNet-x0.25.
    Input size: (128, 256) [width, height].
    Output: 512-dimensional L2-normalized appearance vector.
    """
    def __init__(
        self,
        model_path: str | Path = "models/osnet_x0_25_msmt17.onnx",
        crop_size: Tuple[int, int] = (128, 256),  # (width, height)
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"OSNet model not found: {self.model_path.resolve()}")

        self.crop_size = crop_size
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        
        # ImageNet normalization parameters
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def _preprocess_crop(self, crop: np.ndarray) -> np.ndarray:
        w_target, h_target = self.crop_size
        resized = cv2.resize(crop, (w_target, h_target), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - self.mean) / self.std
        # Transpose HWC -> CHW: (3, 256, 128)
        tensor = normalized.transpose(2, 0, 1)
        return tensor

    def extract_crop(self, crop: np.ndarray) -> np.ndarray:
        """Extract a single 512-D L2-normalized embedding vector from a person crop."""
        return self.extract_batch([crop])[0]

    def extract_batch(self, crops: List[np.ndarray]) -> List[np.ndarray]:
        """
        Extract 512-D L2-normalized embeddings for a list of crops.
        Handles batch padding for ONNX graph compatibility.
        """
        if not crops:
            return []

        tensors = [self._preprocess_crop(c) for c in crops]
        n_crops = len(tensors)

        # Batch execution with chunk size 16 (since ONNX graph dimension 0 is 16)
        all_embeddings = []
        batch_size = 16

        for i in range(0, n_crops, batch_size):
            chunk = tensors[i:i + batch_size]
            actual_count = len(chunk)
            
            padded_batch = np.zeros((batch_size, 3, self.crop_size[1], self.crop_size[0]), dtype=np.float32)
            padded_batch[:actual_count] = np.stack(chunk, axis=0)

            raw_out = self.session.run(None, {self.input_name: padded_batch})[0]
            # Take valid slice
            valid_feats = raw_out[:actual_count]
            
            # L2 normalize
            norms = np.linalg.norm(valid_feats, axis=1, keepdims=True) + 1e-6
            normed = valid_feats / norms
            all_embeddings.extend([normed[j] for j in range(actual_count)])

        return all_embeddings

    def extract_boxes(self, frame: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> List[np.ndarray]:
        """
        Crop person boxes from the frame and extract their embeddings.
        boxes: List of (x1, y1, x2, y2)
        """
        h_frame, w_frame = frame.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes:
            cx1 = max(0, min(w_frame - 1, int(x1)))
            cy1 = max(0, min(h_frame - 1, int(y1)))
            cx2 = max(cx1 + 5, min(w_frame, int(x2)))
            cy2 = max(cy1 + 5, min(h_frame, int(y2)))
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
                crop = np.zeros((self.crop_size[1], self.crop_size[0], 3), dtype=np.uint8)
            crops.append(crop)

        return self.extract_batch(crops)

    @staticmethod
    def cosine_similarity(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
        """Compute cosine similarity between two normalized feature vectors."""
        return float(np.dot(feat_a, feat_b))

    @staticmethod
    def batch_cosine_similarity(feats_a: np.ndarray, feats_b: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity matrix between two sets of normalized features.
        feats_a: (N, 512), feats_b: (M, 512) -> returns (N, M)
        """
        if len(feats_a) == 0 or len(feats_b) == 0:
            return np.zeros((len(feats_a), len(feats_b)), dtype=np.float32)
        return np.dot(feats_a, feats_b.T)
