"""Main perception-to-instruction pipeline using Sonder's trained YOLOv8n."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from pathlib import Path
from typing import Any
import torch

from . import PROJECT_ROOT
from .engine import EngineOutput, Observation, ObservationStatus, PerceptionSnapshot, StateEngine


CLASS_NAMES = (
    "Motherboard", "CPU", "GPU", "RAM", "Storage",
    "Installed CPU", "Uninstalled CPU", "Installed GPU", "Uninstalled GPU",
    "Installed RAM", "Uninstalled RAM", "Installed Storage", "Uninstalled Storage",
)

COMPONENT_REGIONS = {
    "cpu": "cpu_socket",
    "gpu": "gpu_pcie_slot",
    "ram": "ram_slot",
    "storage": "storage_slot",
}

# Detector class ID -> (component ID, state).
INSTALL_CLASSES = {
    5: ("cpu", "installed"), 6: ("cpu", "not_installed"),
    7: ("gpu", "installed"), 8: ("gpu", "not_installed"),
    9: ("ram", "installed"), 10: ("ram", "not_installed"),
    11: ("storage", "installed"), 12: ("storage", "not_installed"),
}
PHYSICAL_CLASSES = {1: "cpu", 2: "gpu", 3: "ram", 4: "storage"}


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if isinstance(self.class_id, bool) or not isinstance(self.class_id, Integral) or not 0 <= self.class_id < len(CLASS_NAMES):
            raise ValueError("class_id must be a valid detector class ID.")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be finite and between 0 and 1.")
        if len(self.bbox_xyxy) != 4 or not all(isfinite(value) for value in self.bbox_xyxy):
            raise ValueError("bbox_xyxy must contain four finite coordinates.")
        x1, y1, x2, y2 = self.bbox_xyxy
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox_xyxy must have positive area.")


@dataclass(frozen=True)
class CoreResult:
    snapshot: PerceptionSnapshot
    decision: EngineOutput
    detections: tuple[Detection, ...] = ()


class SonderCore:
    """Loads YOLOv8n, maps its detections, then asks the task engine to decide."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        model: Any | None = None,
        engine: StateEngine | None = None,
        inference_confidence: float = 0.5,
        state_confidence: float = 0.5,
        image_size: int = 640,
    ):
        self.weights_path = (
            Path(weights_path) if weights_path is not None
            else PROJECT_ROOT / "models" / "best.pt"
        )
        self.inference_confidence = inference_confidence
        self.state_confidence = state_confidence
        self.image_size = image_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.engine = engine or StateEngine()
        if not 0.0 <= inference_confidence <= 1.0 or not 0.0 <= state_confidence <= 1.0:
            raise ValueError("Confidence thresholds must be between 0 and 1.")
        if image_size <= 0:
            raise ValueError("image_size must be positive.")
        self.model = model
        if model is not None:
            self._validate_classes()

    def _load_local(self) -> None:
        if self.model is None:
            if not self.weights_path.is_file():
                raise FileNotFoundError(
                    f"Trained checkpoint not found: {self.weights_path}. "
                    "Place the trained Sonder YOLOv8n checkpoint there; generic weights are not substituted."
                )
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError("Install Ultralytics 8.4.228 to run model inference.") from exc
            weights = self.weights_path
            # ponytail: in-place sibling .onnx cache on CPU; add atomic temp-file export if concurrent runs matter
            if self.device == "cpu" and weights.suffix.lower() == ".pt":
                onnx_path = weights.with_suffix(".onnx")
                if not onnx_path.is_file() or onnx_path.stat().st_mtime < weights.stat().st_mtime:
                    pt_model = YOLO(str(weights))
                    self._validate_classes(pt_model)
                    pt_model.export(format="onnx", dynamic=True, simplify=False)
                weights = onnx_path
            self.model = YOLO(str(weights))
            self._validate_classes()

    def _validate_classes(self, model: Any | None = None) -> None:
        names = (self.model if model is None else model).names
        if isinstance(names, dict):
            names = [names[index] for index in range(len(names))]
        if tuple(names) != CLASS_NAMES:
            raise ValueError(f"Checkpoint classes mismatch: expected {list(CLASS_NAMES)}, got {list(names)}")

    def predict(self, image: Any) -> tuple[list[Detection], tuple[int, int]]:
        self._load_local()
        options: dict[str, Any] = {
            "imgsz": self.image_size,
            "conf": self.inference_confidence,
            "verbose": False,
            "device": self.device,
        }
        results = self.model.predict(source=image, **options)
        if not results:
            raise RuntimeError("YOLO returned no result for the input image.")
        if len(results) != 1:
            raise ValueError("predict expects exactly one image/frame.")
        result = results[0]
        detections: list[Detection] = []
        if result.boxes is not None:
            for box in result.boxes:
                coords = box.xyxy[0].tolist()
                detections.append(Detection(
                    class_id=self._class_id(box.cls[0].item()),
                    confidence=float(box.conf[0].item()),
                    bbox_xyxy=tuple(float(value) for value in coords),
                ))
        return detections, self._image_shape(result.orig_shape)

    def to_snapshot(
        self,
        snapshot_id: str,
        detections: list[Detection],
        image_shape: tuple[int, int],
    ) -> PerceptionSnapshot:
        height, width = self._image_shape(image_shape)
        state_detections: dict[str, list[tuple[str, Detection]]] = {
            component: [] for component in COMPONENT_REGIONS
        }
        physical_detections: dict[str, list[Detection]] = {
            component: [] for component in COMPONENT_REGIONS
        }
        for detection in detections:
            if detection.class_id in INSTALL_CLASSES:
                component, state = INSTALL_CLASSES[detection.class_id]
                state_detections[component].append((state, detection))
            elif detection.class_id in PHYSICAL_CLASSES:
                component = PHYSICAL_CLASSES[detection.class_id]
                physical_detections[component].append(detection)

        components: dict[str, Observation] = {}
        regions: dict[str, Observation] = {}
        for component, group_id in COMPONENT_REGIONS.items():
            slot_groups: list[list[tuple[str, Detection]]] = []
            for state, detection in sorted(
                state_detections[component], key=lambda item: item[1].confidence, reverse=True
            ):
                matching = next((group for group in slot_groups
                                 if self._iou(detection.bbox_xyxy, group[0][1].bbox_xyxy) >= 0.58), None)
                if matching is None:
                    slot_groups.append([(state, detection)])
                else:
                    matching.append((state, detection))

            slots: list[Observation] = []
            for group in slot_groups:
                chosen_state, chosen_detection = max(group, key=lambda item: item[1].confidence)
                competing = [d for state, d in group if state != chosen_state]
                ambiguous = any(
                    d.confidence >= self.state_confidence
                    and chosen_detection.confidence - d.confidence < 0.08
                    for d in competing
                )
                confidence = chosen_detection.confidence
                status = (
                    ObservationStatus.OBSERVED
                    if confidence >= self.state_confidence and not ambiguous
                    else ObservationStatus.UNCERTAIN
                )
                slots.append(Observation(
                    id="",
                    state=("occupied" if chosen_state == "installed" else "empty")
                    if status == ObservationStatus.OBSERVED else "unknown",
                    status=status,
                    confidence=confidence,
                    attributes={
                        "bbox_xyxy": list(chosen_detection.bbox_xyxy),
                        "component_id": component,
                        "region_group": group_id,
                        "detector_class_id": chosen_detection.class_id,
                        "detector_class": CLASS_NAMES[chosen_detection.class_id],
                        "candidate_state": chosen_state,
                        "ambiguous": ambiguous,
                        "state_min_confidence": self.state_confidence,
                        "image_width": width,
                        "image_height": height,
                    },
                ))

            # IDs are frame-local spatial labels; temporal users must match geometry.
            slots.sort(key=lambda item: (
                (item.attributes["bbox_xyxy"][1] + item.attributes["bbox_xyxy"][3]) / 2,
                (item.attributes["bbox_xyxy"][0] + item.attributes["bbox_xyxy"][2]) / 2,
            ))
            slots = [
                Observation(
                    id=f"{group_id}_{index + 1}", state=slot.state,
                    status=slot.status, confidence=slot.confidence,
                    attributes={**slot.attributes, "slot_index": index + 1},
                )
                for index, slot in enumerate(slots)
            ]
            regions.update({slot.id: slot for slot in slots})

            installed_slots = [slot for slot in slots
                               if slot.status == ObservationStatus.OBSERVED and slot.state == "occupied"]
            empty_slots = [slot for slot in slots
                           if slot.status == ObservationStatus.OBSERVED and slot.state == "empty"]
            physical = self._dedupe_boxes(physical_detections[component])
            detached_parts = [
                {"bbox_xyxy": list(item.bbox_xyxy), "confidence": item.confidence}
                for item in physical if item.confidence >= self.state_confidence
                and not any(
                    self._iou(item.bbox_xyxy, slot.attributes["bbox_xyxy"]) >= 0.58
                    for slot in slots
                    if slot.status == ObservationStatus.OBSERVED and slot.state == "occupied"
                )

            ]
            detached_count = len(detached_parts)
            if component == "ram":
                if detached_count > 0 and empty_slots:
                    assembly_state = "in_progress"
                elif detached_count > 0:
                    assembly_state = "no_empty_slot"
                elif installed_slots:
                    assembly_state = "complete"
                else:
                    assembly_state = "no_component"
                component_state = (
                    "partially_installed" if installed_slots and empty_slots
                    else "installed" if installed_slots
                    else "not_installed" if empty_slots
                    else "unknown"
                )
            else:
                assembly_state = "complete" if installed_slots else "not_started"
                component_state = (
                    "installed" if installed_slots else "not_installed" if empty_slots else "unknown"
                )
            ambiguous_ram = component == "ram" and any(
                slot.status != ObservationStatus.OBSERVED for slot in slots
            )
            if ambiguous_ram:
                component_state = "unknown"
                assembly_state = "unknown"
            reliable_slots = [slot for slot in slots if slot.status == ObservationStatus.OBSERVED]
            component_status = (
                ObservationStatus.OBSERVED if reliable_slots and not ambiguous_ram else ObservationStatus.UNCERTAIN
            )
            if component_state == "partially_installed":
                component_confidence = min(
                    max(slot.confidence for slot in installed_slots),
                    max(slot.confidence for slot in empty_slots),
                )
            else:
                evidence = installed_slots if component_state == "installed" else empty_slots if component_state == "not_installed" else []
                component_confidence = max((slot.confidence for slot in evidence), default=0.0)
            components[component] = Observation(
                id=component,
                state=component_state,
                status=component_status,
                confidence=component_confidence,
                attributes={
                    "region_group": group_id,
                    "state_min_confidence": self.state_confidence,
                    "slot_instances": [
                        {"id": slot.id, "state": slot.state, "status": slot.status.value,
                         "confidence": slot.confidence,
                         "bbox_xyxy": slot.attributes["bbox_xyxy"]}
                        for slot in slots
                    ],
                    "installed_count": len(installed_slots),
                    "empty_count": len(empty_slots),
                    "detached_count": detached_count,
                    "detached_parts": detached_parts,
                    "assembly_state": assembly_state,
                    "image_width": width,
                    "image_height": height,
                },
            )
        return PerceptionSnapshot(snapshot_id, components, regions)

    @staticmethod
    def _class_id(value: Any) -> int:
        if not isfinite(value) or value != int(value):
            raise ValueError("Detector class ID must be a finite integer.")
        return int(value)

    @staticmethod
    def _image_shape(shape: Any) -> tuple[int, int]:
        if len(shape) != 2 or any(isinstance(value, bool) or not isinstance(value, Integral) or value <= 0 for value in shape):
            raise ValueError("image_shape must be positive integer (height, width).")
        return int(shape[0]), int(shape[1])

    @staticmethod
    def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union else 0.0

    @classmethod
    def _dedupe_boxes(cls, detections: list[Detection]) -> list[Detection]:
        result: list[Detection] = []
        for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
            if all(cls._iou(detection.bbox_xyxy, selected.bbox_xyxy) < 0.58 for selected in result):
                result.append(detection)
        return result

    def process_image(self, image: Any, snapshot_id: str) -> CoreResult:
        detections, image_shape = self.predict(image)
        snapshot = self.to_snapshot(snapshot_id, detections, image_shape)
        return CoreResult(
            snapshot=snapshot,
            decision=self.engine.evaluate(snapshot),
            detections=tuple(detections),
        )
