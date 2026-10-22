# src/yunet_detector.py
from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
from src.haar_5pt import FaceKpsBox

MODEL_PATH = Path('models/face_detection_yunet_2023mar.onnx')
MODEL_URL = ('https://github.com/opencv/opencv_zoo/raw/main/models/'
             'face_detection_yunet/face_detection_yunet_2023mar.onnx')


class YuNetDetector:
    '''
    CPU-only YuNet face detector (cv2.FaceDetectorYN).
    Drop-in replacement for Haar5ptDetector: same FaceKpsBox output.
    Landmarks reordered to align_face_5pt convention:
      [left_eye, right_eye, nose_tip, mouth_left, mouth_right]
    '''

    def __init__(self, model_path=str(MODEL_PATH), min_confidence=0.50,
                 nms_thresh=0.30, max_faces=8, input_size=(320, 320)):
        self.max_faces = int(max_faces)
        self.min_confidence = float(min_confidence)
        if not Path(model_path).exists():
            raise FileNotFoundError(
                'YuNet model not found: ' + model_path + '\n'
                'Download: Invoke-WebRequest -Uri ' + MODEL_URL + ' -OutFile ' + model_path
            )
        self._detector = cv2.FaceDetectorYN.create(
            model=model_path, config='',
            input_size=input_size,
            score_threshold=self.min_confidence,
            nms_threshold=nms_thresh,
            top_k=self.max_faces,
            backend_id=cv2.dnn.DNN_BACKEND_DEFAULT,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )
        self._current_size = input_size

    def detect(self, frame_bgr, max_faces=None):
        '''Detect faces; return FaceKpsBox list sorted largest-first.'''
        if max_faces is None:
            max_faces = self.max_faces
        H, W = frame_bgr.shape[:2]
        self._maybe_resize_input(W, H)
        _, detections = self._detector.detect(frame_bgr)
        if detections is None or len(detections) == 0:
            return []
        results = []
        for det in detections:
            # YuNet row: [x,y,w,h, re_x,re_y, le_x,le_y, n_x,n_y, rm_x,rm_y, lm_x,lm_y, score]
            score = float(det[14])
            if score < self.min_confidence:
                continue
            x, y, bw, bh = float(det[0]), float(det[1]), float(det[2]), float(det[3])
            x1 = max(0, int(x));     y1 = max(0, int(y))
            x2 = min(W-1, int(x+bw)); y2 = min(H-1, int(y+bh))
            if x2 <= x1 or y2 <= y1:
                continue
            # Reorder to align_face_5pt convention:
            # dst[0]: eye with smaller x (left side of image)
            # dst[1]: eye with larger x (right side of image)
            # dst[2]: nose tip
            # dst[3]: mouth corner with smaller x
            # dst[4]: mouth corner with larger x
            eye1 = det[4:6].copy()
            eye2 = det[6:8].copy()
            nose = det[8:10].copy()
            mou1 = det[10:12].copy()
            mou2 = det[12:14].copy()

            if eye1[0] > eye2[0]:
                eye1, eye2 = eye2, eye1
            if mou1[0] > mou2[0]:
                mou1, mou2 = mou2, mou1

            kps = np.array([eye1, eye2, nose, mou1, mou2], dtype=np.float32)
            results.append(FaceKpsBox(x1=x1, y1=y1, x2=x2, y2=y2, score=score, kps=kps))
        results.sort(key=lambda f: (f.x2-f.x1)*(f.y2-f.y1), reverse=True)
        return results[:max_faces]

    def _maybe_resize_input(self, W, H):
        if self._current_size != (W, H):
            self._detector.setInputSize((W, H))
            self._current_size = (W, H)


def main():
    import time
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    det = YuNetDetector(min_confidence=0.60, max_faces=8)
    print('YuNet face detection test -- press q to quit')
    cv2.namedWindow('YuNet', cv2.WINDOW_NORMAL)
    t0 = time.time(); frames = 0; fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        faces = det.detect(frame)
        vis = frame.copy()
        for f in faces:
            cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), (0, 220, 0), 2)
            for px, py in f.kps.astype(int):
                cv2.circle(vis, (int(px), int(py)), 3, (0, 100, 255), -1)
            cv2.putText(vis, 'YuNet ' + str(round(f.score, 2)),
                        (f.x1, max(0, f.y1-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
        frames += 1
        dt = time.time() - t0
        if dt >= 1.0:
            fps = frames / dt; frames = 0; t0 = time.time()
        cv2.putText(vis, 'FPS: ' + str(round(fps, 1)) + ' | Faces: ' + str(len(faces)),
                    (10, vis.shape[0]-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 1, cv2.LINE_AA)
        cv2.imshow('YuNet', vis)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
