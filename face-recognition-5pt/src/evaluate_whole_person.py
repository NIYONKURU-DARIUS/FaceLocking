# src/evaluate_whole_person.py
"""
Evaluation Harness for Whole-Person Tracking & Face-Association
==============================================================
Evaluates the three-state model (Confirmed, Temporary, Unknown) with
exponential confidence decay across three real-world test scenarios:
  1. Head Turn / Look Away (temporary facial disappearance, body visible)
  2. Temporary Occlusion (body obstructed, re-identification on recovery)
  3. Path Crossing / Distractor (two persons swap or pass close by)

Usage:
  python -m src.evaluate_whole_person --target DariusN --scenario head_turn
  python -m src.evaluate_whole_person --target DariusN --scenario occlusion
  python -m src.evaluate_whole_person --target DariusN --scenario path_crossing
  python -m src.evaluate_whole_person --target DariusN --scenario all
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from src.haar_5pt import Haar5ptDetector
from src.recognize import ArcFaceEmbedderONNX, FaceDBMatcher, load_db_npz
try:
    from src.yunet_detector import YuNetDetector
    _YUNET_AVAILABLE = True
except ImportError:
    _YUNET_AVAILABLE = False
from src.whole_person_tracker import (
    IdentityState,
    PersonTrack,
    WholePersonTracker,
    draw_label,
    render_overlay,
)


@dataclass
class ScenarioMetrics:
    scenario_name: str
    total_frames: int = 0
    confirmed_frames: int = 0
    temporary_frames: int = 0
    unknown_frames: int = 0
    face_detections: int = 0
    body_detections: int = 0
    identity_switches: int = 0
    confidences: List[float] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    state_history: List[str] = field(default_factory=list)

    @property
    def confirmed_pct(self) -> float:
        return (self.confirmed_frames / max(1, self.total_frames)) * 100.0

    @property
    def temporary_pct(self) -> float:
        return (self.temporary_frames / max(1, self.total_frames)) * 100.0

    @property
    def unknown_pct(self) -> float:
        return (self.unknown_frames / max(1, self.total_frames)) * 100.0

    @property
    def avg_confidence(self) -> float:
        return float(np.mean(self.confidences)) if self.confidences else 0.0


def run_scenario(
    scenario: str,
    target_name: str,
    tracker: WholePersonTracker,
    cap: cv2.VideoCapture,
    duration_sec: int = 15,
) -> ScenarioMetrics:
    metrics = ScenarioMetrics(scenario_name=scenario)
    start_time = time.time()
    last_target_id: Optional[int] = None
    frame_idx = 0

    instructions = {
        "head_turn": "TEST: Turn head left/right slowly for 3-5 sec, then face forward.",
        "occlusion": "TEST: Cover camera or step behind an obstacle for 2-3 sec, then return.",
        "path_crossing": "TEST: Have a second person walk across your camera path.",
        "baseline": "TEST: Stay facing camera normally in center of frame.",
    }
    guidance = instructions.get(scenario, "Performing live tracking evaluation...")

    print(f"\n==================================================")
    print(f" STARTING SCENARIO: {scenario.upper()} ({duration_sec}s)")
    print(f" Guidance: {guidance}")
    print(f"==================================================")

    cv2.namedWindow("Evaluation - Falcon Eye WPT", cv2.WINDOW_NORMAL)

    t0 = time.time()
    fps = 0.0
    fps_count = 0

    while True:
        elapsed = time.time() - start_time
        if elapsed >= duration_sec:
            break

        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        fps_count += 1
        fps_elapsed = time.time() - t0
        if fps_elapsed >= 1.0:
            fps = fps_count / fps_elapsed
            fps_count = 0
            t0 = time.time()

        all_tracks, target_track, signal = tracker.update(frame)

        # Record metrics
        metrics.total_frames += 1
        if target_track is not None:
            if target_track.state == IdentityState.CONFIRMED:
                metrics.confirmed_frames += 1
            elif target_track.state == IdentityState.TEMPORARY:
                metrics.temporary_frames += 1
            else:
                metrics.unknown_frames += 1

            metrics.confidences.append(target_track.confidence)
            metrics.state_history.append(target_track.state.name)

            if target_track.face_box is not None:
                metrics.face_detections += 1

            if last_target_id is not None and target_track.track_id != last_target_id:
                metrics.identity_switches += 1
            last_target_id = target_track.track_id
        else:
            metrics.unknown_frames += 1
            metrics.confidences.append(0.0)
            metrics.state_history.append("SEARCHING")

        metrics.body_detections += len(all_tracks)
        metrics.timestamps.append(elapsed)

        # Render overlay
        vis = render_overlay(frame, all_tracks, target_track, signal, target_name, frame_idx, fps)
        
        # Display scenario banner
        H, W = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (W, 40), (20, 20, 20), -1)
        draw_label(vis, f"SCENARIO: {scenario.upper()} [{duration_sec - int(elapsed)}s left] - {guidance}", 
                   (12, 26), (0, 255, 255), 0.52)

        cv2.imshow("Evaluation - Falcon Eye WPT", vis)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            print("Evaluation interrupted by user.")
            break

    cv2.destroyAllWindows()
    return metrics


def save_report(results: List[ScenarioMetrics], out_dir: Path = Path("data/eval_reports")) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"evaluation_summary_{int(time.time())}.csv"

    with open(report_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Scenario",
            "Total Frames",
            "Confirmed %",
            "Temporary %",
            "Unknown %",
            "Avg Confidence",
            "Identity Switches",
            "Face Detections",
            "Body Detections",
        ])
        for r in results:
            writer.writerow([
                r.scenario_name,
                r.total_frames,
                f"{r.confirmed_pct:.1f}%",
                f"{r.temporary_pct:.1f}%",
                f"{r.unknown_pct:.1f}%",
                f"{r.avg_confidence:.3f}",
                r.identity_switches,
                r.face_detections,
                r.body_detections,
            ])

    return report_file


def main():
    parser = argparse.ArgumentParser(description="Evaluate Whole-Person Tracker Three-State Model")
    parser.add_argument("--target", required=True, help="Target identity (e.g. DariusN)")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--duration", type=int, default=12, help="Duration per scenario in seconds (default: 12)")
    parser.add_argument(
        "--scenario",
        default="all",
        choices=["head_turn", "occlusion", "path_crossing", "baseline", "all"],
        help="Evaluation scenario to run",
    )
    args = parser.parse_args()

    if _YUNET_AVAILABLE:
        detector = YuNetDetector(min_confidence=0.60, max_faces=8)
        print("[EVAL] Face detector: YuNet (CPU ONNX)")
    else:
        detector = Haar5ptDetector(min_size=(60, 60), debug=False, max_faces=8)
        print("[EVAL] Face detector: Haar + MediaPipe (YuNet model not found)")
    embedder = ArcFaceEmbedderONNX(model_path="models/embedder_arcface.onnx", input_size=(112, 112))
    matcher = FaceDBMatcher(load_db_npz(Path("data/db/face_db.npz")), dist_thresh=0.34)

    tracker = WholePersonTracker(
        target_name=args.target,
        detector=detector,
        embedder=embedder,
        matcher=matcher,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera}")

    scenarios = (
        ["baseline", "head_turn", "occlusion", "path_crossing"]
        if args.scenario == "all"
        else [args.scenario]
    )

    results: List[ScenarioMetrics] = []

    print("\n" + "=" * 60)
    print("WHOLE-PERSON TRACKING EVALUATION SUITE")
    print(f"Target: {args.target} | Scenarios: {', '.join(scenarios)}")
    print("=" * 60)

    try:
        for sc in scenarios:
            metric = run_scenario(sc, args.target, tracker, cap, duration_sec=args.duration)
            results.append(metric)

            print(f"\n--- Results for {sc} ---")
            print(f"  Frames:          {metric.total_frames}")
            print(f"  CONFIRMED:       {metric.confirmed_pct:.1f}%")
            print(f"  TEMPORARY:       {metric.temporary_pct:.1f}%")
            print(f"  UNKNOWN:         {metric.unknown_pct:.1f}%")
            print(f"  Avg Confidence:  {metric.avg_confidence:.3f}")
            print(f"  ID Switches:     {metric.identity_switches}")

    finally:
        cap.release()

    if results:
        csv_path = save_report(results)
        print("\n" + "=" * 60)
        print(f"Evaluation complete! Summary saved to:\n  {csv_path}")
        print("=" * 60)


if __name__ == "__main__":
    main()
