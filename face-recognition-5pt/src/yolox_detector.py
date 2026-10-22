"""
YOLOX Person Detector (CPU-optimized ONNX Runtime)
===================================================
Uses YOLOX-Nano ONNX model with letterbox preprocessing,
grid decoding, and NMS. Tailored specifically for fast, accurate
pedestrian / whole-person detection on CPU.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional
import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class PersonBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    @property
    def box_xyxy(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height


class YOLOXDetector:
    """
    CPU-optimized YOLOX-Nano person detector.
    """
    def __init__(
        self,
        model_path: str | Path = "models/yolox_nano.onnx",
        input_size: Tuple[int, int] = (416, 416),
        score_thresh: float = 0.35,
        nms_thresh: float = 0.45,
        target_class: int = 0,  # 0 = person in COCO
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLOX model not found: {self.model_path.resolve()}")

        self.input_size = input_size
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.target_class = target_class

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self._precomputed_grids_and_strides = self._generate_grids_and_strides()

    def _generate_grids_and_strides(self) -> Tuple[np.ndarray, np.ndarray]:
        strides = [8, 16, 32]
        grids = []
        expanded_strides = []

        hsizes = [self.input_size[0] // s for s in strides]
        wsizes = [self.input_size[1] // s for s in strides]

        for hsize, wsize, stride in zip(hsizes, wsizes, strides):
            xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
            grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(grid)
            shape = grid.shape[:2]
            expanded_strides.append(np.full((*shape, 1), stride))

        grids = np.concatenate(grids, 1)
        expanded_strides = np.concatenate(expanded_strides, 1)
        return grids, expanded_strides

    def _preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        target_h, target_w = self.input_size
        r = min(target_h / h, target_w / w)

        resized_w = int(w * r)
        resized_h = int(h * r)
        resized = cv2.resize(img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

        padded = np.ones((target_h, target_w, 3), dtype=np.uint8) * 114
        padded[:resized_h, :resized_w] = resized

        # BGR -> RGB or maintain BGR (YOLOX expects BGR float32)
        tensor = padded.transpose(2, 0, 1).astype(np.float32)
        return tensor, r

    def detect(self, frame: np.ndarray) -> List[PersonBox]:
        """
        Detect persons in the given BGR frame.
        Returns list of PersonBox objects.
        """
        orig_h, orig_w = frame.shape[:2]
        tensor, ratio = self._preprocess(frame)

        outputs = self.session.run(None, {self.input_name: tensor[None, ...]})[0]
        # outputs shape: (1, 3549, 85)
        predictions = outputs[0]

        grids, expanded_strides = self._precomputed_grids_and_strides
        predictions[..., :2] = (predictions[..., :2] + grids[0]) * expanded_strides[0]
        predictions[..., 2:4] = np.exp(predictions[..., 2:4]) * expanded_strides[0]

        boxes = predictions[:, :4]
        obj_conf = predictions[:, 4]
        cls_scores = predictions[:, 5:]

        # Filter by target class (person)
        person_scores = obj_conf * cls_scores[:, self.target_class]
        mask = person_scores >= self.score_thresh
        if not np.any(mask):
            return []

        filtered_boxes = boxes[mask]
        filtered_scores = person_scores[mask]

        # Convert xc, yc, w, h -> x1, y1, x2, y2 on original frame
        xc = filtered_boxes[:, 0]
        yc = filtered_boxes[:, 1]
        w = filtered_boxes[:, 2]
        h = filtered_boxes[:, 3]

        x1 = np.clip((xc - w / 2.0) / ratio, 0, orig_w - 1)
        y1 = np.clip((yc - h / 2.0) / ratio, 0, orig_h - 1)
        x2 = np.clip((xc + w / 2.0) / ratio, 0, orig_w - 1)
        y2 = np.clip((yc + h / 2.0) / ratio, 0, orig_h - 1)

        cv_boxes = [[int(x1[i]), int(y1[i]), int(x2[i] - x1[i]), int(y2[i] - y1[i])] for i in range(len(x1))]
        cv_scores = [float(s) for s in filtered_scores]

        indices = cv2.dnn.NMSBoxes(cv_boxes, cv_scores, self.score_thresh, self.nms_thresh)
        if len(indices) == 0:
            return []

        results = []
        for idx in indices.flatten():
            bx, by, bw, bh = cv_boxes[idx]
            results.append(PersonBox(
                x1=bx,
                y1=by,
                x2=bx + bw,
                y2=by + bh,
                score=cv_scores[idx]
            ))

        return results
