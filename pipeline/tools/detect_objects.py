"""YOLOv11 object detection wrapper.

Detects vehicles, pedestrians, cyclists, and other road objects.
Uses PyTorch locally, TensorRT on Spark for production.
"""

from __future__ import annotations

import logging

import numpy as np

from pipeline.evidence_schema import BBox, DetectedObject

logger = logging.getLogger(__name__)

# YOLO classes relevant to driving safety
ROAD_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
}

# Minimum confidence for detection
MIN_CONFIDENCE = 0.4


class ObjectDetector:
    """YOLO-based object detector for dashcam frames."""

    def __init__(self, model_path: str = "yolo11n.pt", device: str = "auto"):
        self.model_path = model_path
        self.device = device
        self._model = None

    def _load_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
            logger.info(f"Loaded YOLO model: {self.model_path}")

    def detect_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        frame_idx: int,
    ) -> list[DetectedObject]:
        """Run detection on a single frame."""
        self._load_model()

        results = self._model(frame, verbose=False, conf=MIN_CONFIDENCE)
        detections = []

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in ROAD_CLASSES:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                track_id = int(box.id[0]) if box.id is not None else None

                detections.append(
                    DetectedObject(
                        timestamp=timestamp,
                        frame_idx=frame_idx,
                        label=ROAD_CLASSES[cls_id],
                        bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf),
                        track_id=track_id,
                    )
                )

        return detections

    def detect_batch(
        self,
        frames: list[np.ndarray],
        timestamps: list[float],
        frame_indices: list[int],
    ) -> list[DetectedObject]:
        """Run detection on a batch of frames."""
        all_detections = []
        for frame, ts, idx in zip(frames, timestamps, frame_indices):
            dets = self.detect_frame(frame, ts, idx)
            all_detections.extend(dets)
        return all_detections

    def detect_with_tracking(
        self,
        frames: list[np.ndarray],
        timestamps: list[float],
        frame_indices: list[int],
    ) -> list[DetectedObject]:
        """Run detection with ByteTrack tracking for consistent IDs."""
        self._load_model()

        all_detections = []
        for frame, ts, idx in zip(frames, timestamps, frame_indices):
            results = self._model.track(frame, verbose=False, conf=MIN_CONFIDENCE, persist=True)

            for result in results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id not in ROAD_CLASSES:
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    track_id = int(box.id[0]) if box.id is not None else None

                    all_detections.append(
                        DetectedObject(
                            timestamp=ts,
                            frame_idx=idx,
                            label=ROAD_CLASSES[cls_id],
                            bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf),
                            track_id=track_id,
                        )
                    )

        return all_detections
