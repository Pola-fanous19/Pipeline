"""Live camera loop for the Sonder vision/task-graph core.

Run from this folder with: python live.py
Press Q or Escape in the preview window to stop.
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

try:
    import cv2
except ImportError as exc:
    raise SystemExit("OpenCV is required. Install it with: pip install opencv-python") from exc

from . import PROJECT_ROOT
from .stream import FrameStream
from .main import COMPONENT_REGIONS, SonderCore
from .engine import ObservationStatus, PerceptionSnapshot
from .visualize import SonderVisualizer


def windows_camera_names() -> list[str]:
    """Enumerate DirectShow names in the same order used by CAP_DSHOW."""
    script = r'''
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
[ComImport, Guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface ICameraEnumerator {
    [PreserveSig] int CreateClassEnumerator(ref Guid category, out IEnumMoniker result, int flags);
}
[ComImport, Guid("55272A00-42CB-11CE-8135-00AA004BB851"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface ICameraProperties {
    [PreserveSig] int Read([MarshalAs(UnmanagedType.LPWStr)] string name,
        [MarshalAs(UnmanagedType.Struct)] out object value, IntPtr errorLog);
    [PreserveSig] int Write([MarshalAs(UnmanagedType.LPWStr)] string name,
        [In, MarshalAs(UnmanagedType.Struct)] ref object value);
}
public static class SonderCameraNames {
    public static string[] List() {
        var names = new List<string>();
        object source = Activator.CreateInstance(Type.GetTypeFromCLSID(new Guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")));
        IEnumMoniker devices = null;
        try {
            var category = new Guid("860BB310-5D01-11D0-BD3B-00A0C911CE86");
            int hr = ((ICameraEnumerator)source).CreateClassEnumerator(ref category, out devices, 0);
            if (hr != 0 || devices == null) return names.ToArray();
            var row = new IMoniker[1];
            while (devices.Next(1, row, IntPtr.Zero) == 0) {
                object properties = null;
                try {
                    var iid = new Guid("55272A00-42CB-11CE-8135-00AA004BB851");
                    row[0].BindToStorage(null, null, ref iid, out properties);
                    object name;
                    int result = ((ICameraProperties)properties).Read("FriendlyName", out name, IntPtr.Zero);
                    names.Add(result == 0 ? Convert.ToString(name) : "Unnamed camera");
                } finally {
                    if (properties != null) Marshal.ReleaseComObject(properties);
                    Marshal.ReleaseComObject(row[0]);
                }
            }
            return names.ToArray();
        } finally {
            if (devices != null) Marshal.ReleaseComObject(devices);
            Marshal.ReleaseComObject(source);
        }
    }
}
'@
ConvertTo-Json -InputObject @([SonderCameraNames]::List()) -Compress
'''
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, check=True, timeout=20,
    )
    names = json.loads(result.stdout.strip() or "[]")
    return [names] if isinstance(names, str) else names


def select_camera(requested: str) -> tuple[int, str]:
    """Use original device indices without remapping or sorting."""
    if requested.isdecimal():
        return int(requested), f"camera {requested}"
    if sys.platform != "win32":
        if requested == "auto":
            return 0, "camera 0"
        raise ValueError("Select a numeric --camera index on this platform.")
    devices = list(enumerate(windows_camera_names()))
    if requested == "auto":
        matches = [device for device in devices if any(
            word in device[1].casefold() for word in ("integrated", "built-in", "builtin", "internal")
        )]
        if matches:
            return matches[0]
        raise RuntimeError("No integrated camera found; use --list-cameras and select --camera explicitly.")
    matches = [device for device in devices if requested.casefold() in device[1].casefold()]
    if len(matches) != 1:
        raise ValueError("Camera name must match exactly one device; use --list-cameras.")
    return matches[0]


def orient_frame(frame, turns, mirror):
    if turns:
        rotation = (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)[turns - 1]
        frame = cv2.rotate(frame, rotation)
    return cv2.flip(frame, 1) if mirror else frame


def droidcam_output_size(camera_index, backend):
    if sys.platform != "win32" or "APPDATA" not in os.environ:
        return None
    from cv2_enumerate_cameras import enumerate_cameras
    if not any(device.index == camera_index and "droidcam" in device.name.lower()
               for device in enumerate_cameras(backend)):
        return None
    root = Path(os.environ["APPDATA"]) / "droidcam-obs-client"
    config = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        config.read(root / "global.ini", encoding="utf-8-sig")
        profile = config["Basic"]["ProfileDir"]
        config.read(root / "basic" / "profiles" / profile / "basic.ini", encoding="utf-8-sig")
        width, height = (config.getint("Video", key) for key in ("OutputCX", "OutputCY"))
        return (width, height) if min(width, height) > 0 else None
    except (KeyError, ValueError, OSError, configparser.Error):
        return None


class LatestFrameCamera:
    """Capture continuously while keeping only the latest frame, not a queue."""

    def __init__(self, camera_index: int):
        self.capture = None
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if sys.platform == "win32" else (cv2.CAP_ANY,)
        for backend in backends:
            size = droidcam_output_size(camera_index, backend)
            if size:
                capture = cv2.VideoCapture(camera_index, backend, [
                    cv2.CAP_PROP_FRAME_WIDTH, size[0], cv2.CAP_PROP_FRAME_HEIGHT, size[1]])
                if capture.isOpened() and capture.grab():
                    self.capture = capture
                    break
                capture.release()
            capture = cv2.VideoCapture(camera_index, backend)
            if capture.isOpened():
                self.capture = capture
                break
            capture.release()
        if self.capture is None:
            raise RuntimeError(
                f"Could not open camera index {camera_index} with DirectShow or Media Foundation."
            )
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.frame: Any | None = None
        self.sequence = 0
        self.turns = 0
        self.mirror = False
        self.error: str | None = None
        self.last_frame_at = time.monotonic()
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _capture_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                ok, frame = self.capture.read()
            except Exception as exc:
                self.error = f"Camera capture failed: {exc}"
                return
            if not ok or frame is None:
                self.error = "Camera stopped delivering frames."
                return
            with self.lock:
                self.frame = orient_frame(frame, self.turns, self.mirror)
                self.sequence += 1
                self.last_frame_at = time.monotonic()

    def adjust_orientation(self, rotate):
        with self.lock:
            if rotate:
                self.turns = (self.turns + 1) % 4
            else:
                self.mirror = not self.mirror
            self.frame = None

    def latest(self) -> tuple[Any | None, int]:
        with self.lock:
            # Capture replaces this array; the renderer draws on its own copy.
            return self.frame, self.sequence

    def close(self) -> None:
        self.stop_event.set()
        self.capture.release()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


class ConsecutiveStateFilter:
    """Require the same confident state across several processed frames."""

    def __init__(self, frames: int, min_confidence: float = 0.5):
        if frames < 1:
            raise ValueError("confirm_frames must be at least 1.")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1.")
        self.frames = frames
        self.min_confidence = min_confidence
        self.slot_candidates: dict[str, tuple[str, int]] = {}
        self.part_candidates: dict[str, tuple[int, int]] = {}
        self.confirmed_part_counts: dict[str, int] = {}
        self.slot_boxes: dict[str, Any] = {}
        self.required_totals: dict[str, int] = {}

    def reset(self) -> None:
        self.slot_candidates.clear()
        self.part_candidates.clear()
        self.confirmed_part_counts.clear()
        self.slot_boxes.clear()
        self.required_totals.clear()

    @staticmethod
    def _same_location(previous: Any, current: Any) -> bool:
        if previous is None or current is None:
            return False
        ax, ay, bx, by = previous
        cx, cy, dx, dy = current
        intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
        union = max(0, bx - ax) * max(0, by - ay) + max(0, dx - cx) * max(0, dy - cy) - intersection
        return union > 0 and intersection / union >= 0.5

    def apply(self, snapshot: PerceptionSnapshot) -> PerceptionSnapshot:
        components = dict(snapshot.components)
        regions = dict(snapshot.regions)
        seen_region_ids: set[str] = set()
        for region_id, region in snapshot.regions.items():
            component_id = region.attributes.get("component_id")
            if component_id not in COMPONENT_REGIONS:
                continue
            seen_region_ids.add(region_id)
            box = region.attributes.get("bbox_xyxy")
            if not self._same_location(self.slot_boxes.get(region_id), box):
                self.slot_candidates.pop(region_id, None)
            self.slot_boxes[region_id] = box
            reliable = (
                region.status == ObservationStatus.OBSERVED
                and region.confidence >= self.min_confidence
                and region.state in ("occupied", "empty")
            )
            if reliable:
                old_state, old_count = self.slot_candidates.get(region_id, ("", 0))
                count = old_count + 1 if old_state == region.state else 1
                self.slot_candidates[region_id] = (region.state, count)
            else:
                count = 0
                self.slot_candidates[region_id] = ("", 0)

            if reliable and count >= self.frames:
                continue

            pending_state = region.state if reliable else "unknown"
            region_attributes = {**region.attributes, "pending_state": pending_state,
                                 "confirmed_frames": count, "required_frames": self.frames}
            regions[region_id] = replace(
                region,
                state="unknown",
                status=ObservationStatus.UNCERTAIN,
                attributes=region_attributes,
            )

        for region_id in set(self.slot_candidates) - seen_region_ids:
            self.slot_candidates.pop(region_id, None)
            self.slot_boxes.pop(region_id, None)

        for component_id in COMPONENT_REGIONS:
            component = snapshot.components[component_id]
            raw_parts = [part for part in component.attributes.get("detached_parts", [])
                         if part.get("confidence", 0.0) >= self.min_confidence]
            raw_count = len(raw_parts)
            old_count, old_votes = self.part_candidates.get(component_id, (-1, 0))
            votes = old_votes + 1 if raw_count == old_count else 1
            self.part_candidates[component_id] = (raw_count, votes)
            if votes >= self.frames:
                self.confirmed_part_counts[component_id] = raw_count
            confirmed_count = self.confirmed_part_counts.get(component_id, 0)
            confirmed_parts = raw_parts if confirmed_count == raw_count else []

            slots = [region for region in regions.values()
                     if region.attributes.get("component_id") == component_id]
            installed = [region for region in slots
                         if region.status == ObservationStatus.OBSERVED and region.state == "occupied"]
            empty = [region for region in slots
                     if region.status == ObservationStatus.OBSERVED and region.state == "empty"]
            inventory_pending = (votes < self.frames or len(raw_parts) != len(
                component.attributes.get("detached_parts", [])
            ))
            if (component_id == "ram" and not inventory_pending
                    and all(region.status == ObservationStatus.OBSERVED for region in slots)):
                self.required_totals[component_id] = max(
                    self.required_totals.get(component_id, 0), len(installed) + raw_count
                )
            if component_id == "ram":
                if confirmed_count > 0 and empty:
                    assembly_state = "in_progress"
                elif confirmed_count > 0:
                    assembly_state = "no_empty_slot"
                elif (installed and len(installed) >= self.required_totals.get(component_id, 0)
                      and not inventory_pending and raw_count == 0):
                    assembly_state = "complete"
                elif installed:
                    assembly_state = "in_progress"
                else:
                    assembly_state = "no_component"
                state = ("partially_installed" if installed and empty else
                         "installed" if installed else "not_installed" if empty else "unknown")
            else:
                assembly_state = "complete" if installed else "not_started"
                state = "installed" if installed else "not_installed" if empty else "unknown"

            reliable_slots = [region for region in slots
                              if region.status == ObservationStatus.OBSERVED]
            status = ObservationStatus.OBSERVED if reliable_slots else ObservationStatus.UNCERTAIN
            if inventory_pending or any(region.status != ObservationStatus.OBSERVED for region in slots):
                status = ObservationStatus.UNCERTAIN
                if component_id == "ram":
                    assembly_state = "unknown"
            evidence = installed if installed else reliable_slots
            confidence = min((region.confidence for region in evidence), default=0.0)
            attributes = {
                **component.attributes,
                "slot_instances": [
                    {"id": region.id, "state": region.state, "status": region.status.value,
                     "confidence": region.confidence,
                     "bbox_xyxy": region.attributes.get("bbox_xyxy")}
                    for region in slots
                ],
                "installed_count": len(installed),
                "empty_count": len(empty),
                "detached_count": confirmed_count,
                "detached_parts": confirmed_parts,
                "assembly_state": assembly_state,
                "required_total": self.required_totals.get(component_id, 0),
                "inventory_pending": inventory_pending,
            }
            components[component_id] = replace(
                component, state=state, status=status, confidence=confidence, attributes=attributes
            )
        return PerceptionSnapshot(snapshot.snapshot_id, components, regions)


def fit_frame_to_window(frame: Any, width: int, height: int) -> Any:
    """Fit the complete frame inside the viewport without changing its aspect ratio."""
    if width <= 0 or height <= 0:
        return frame
    frame_height, frame_width = frame.shape[:2]
    if (width, height) == (frame_width, frame_height):
        return frame
    scale = min(width / frame_width, height / frame_height)
    fitted_width = max(1, min(width, round(frame_width * scale)))
    fitted_height = max(1, min(height, round(frame_height * scale)))
    fitted = cv2.resize(
        frame, (fitted_width, fitted_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    left = (width - fitted_width) // 2
    top = (height - fitted_height) // 2
    return cv2.copyMakeBorder(
        fitted, top, height - fitted_height - top,
        left, width - fitted_width - left,
        cv2.BORDER_CONSTANT, value=(0, 0, 0),
    )


class LiveInferenceWorker:
    """Process the latest camera frame without blocking rendering or keyboard input."""

    def __init__(self, camera, core, confirmer):
        self.camera, self.core, self.confirmer = camera, core, confirmer
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.generation = 0
        self.packet = None
        self.error = None
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def reset(self):
        with self.lock:
            self.generation += 1
            self.packet = None

    def latest(self):
        with self.lock:
            return self.packet, self.error

    def _loop(self):
        sequence = -1
        local_generation = -1
        try:
            while not self.stop_event.is_set():
                with self.lock:
                    generation = self.generation
                if generation != local_generation:
                    self.confirmer.reset()
                    self.core.engine.reset_history()
                    local_generation = generation
                    sequence = -1
                frame, current = self.camera.latest()
                if frame is None or current == sequence:
                    self.stop_event.wait(.005)
                    continue
                sequence = current
                started = time.perf_counter()
                detections, shape = self.core.predict(frame)
                if self.stop_event.is_set() or self.camera.error is not None:
                    break
                snapshot = self.confirmer.apply(self.core.to_snapshot(
                    f"live-{generation}-{current}", detections, shape,
                ))
                decision = self.core.engine.evaluate(snapshot)
                completed = time.perf_counter()
                packet = (frame, tuple(detections), snapshot, decision,
                          1/max(completed-started, 1e-6), completed)
                with self.lock:
                    if generation == self.generation:
                        self.packet = packet
        except Exception as exc:
            with self.lock:
                self.error = exc

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2)


def run(args: argparse.Namespace) -> None:
    camera_index, camera_name = select_camera(str(args.camera))
    print(f"Selected camera: {camera_name}")
    core = SonderCore(
        weights_path=args.weights,
        inference_confidence=args.confidence,
        state_confidence=args.state_confidence,
        image_size=args.image_size,
    )
    confirmer = ConsecutiveStateFilter(args.confirm_frames, args.state_confidence)
    print(f"Inference device: {core.device.upper()}")
    visualizer = SonderVisualizer()
    camera = LatestFrameCamera(camera_index)
    worker = LiveInferenceWorker(camera, core, confirmer)
    stream = None
    try:
        stream = FrameStream()
        stream.start()
        camera.start()
        worker.start()
        print("Camera is live. T: rotate 90 degrees. M: mirror. Q/Escape: stop. R: reset.")
        window_name = "Assembly assistant"
        # Fit the image ourselves: Windows HighGUI can stretch it when maximized.
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
        window_shape = None
        resolution_reported = False
        while True:
            if camera.error is not None:
                raise RuntimeError(camera.error)
            if time.monotonic() - camera.last_frame_at > 5.0:
                raise RuntimeError("Camera timed out without a fresh frame.")
            frame, _ = camera.latest()
            packet, inference_error = worker.latest()
            if inference_error is not None:
                raise RuntimeError("Live inference failed.") from inference_error
            displayed = frame
            if frame is not None:
                if not resolution_reported:
                    actual_height, actual_width = frame.shape[:2]
                    print(f"Camera resolution: {actual_width}x{actual_height}")
                    resolution_reported = True
                if packet is not None and packet[0].shape == frame.shape and time.perf_counter()-packet[5] < 2.0:
                    processed, detections, snapshot, decision, process_fps, _ = packet
                    # Keep boxes aligned to the exact frame that produced them.
                    # Re-render it each display tick so entrances and dashes animate smoothly.
                    displayed = visualizer.render(
                        processed, detections, snapshot, decision, process_fps,
                    )
                else:
                    visualizer.reset()
                if window_shape != displayed.shape[:2]:
                    view_h, view_w = displayed.shape[:2]
                    cv2.resizeWindow(window_name, view_w, view_h)
                    window_shape = displayed.shape[:2]

            if displayed is not None:
                stream.publish(displayed)
                _, _, viewport_width, viewport_height = cv2.getWindowImageRect(window_name)
                cv2.imshow(
                    window_name,
                    fit_frame_to_window(displayed, viewport_width, viewport_height),
                )
            key = cv2.waitKey(16) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("r"), ord("R")):
                worker.reset()
                visualizer.reset()
            if key in (ord("t"), ord("T"), ord("m"), ord("M")):
                camera.adjust_orientation(key in (ord("t"), ord("T")))
                worker.reset()
                visualizer.reset()
    finally:
        if stream is not None:
            stream.close()
        worker.close()
        camera.close()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    default_weights = PROJECT_ROOT / "models" / "best.pt"
    parser = argparse.ArgumentParser(description="Live Sonder motherboard detection and next-step guidance")
    parser.add_argument("--camera", default="0", help="Original camera index (default: 0), device name, or auto")
    parser.add_argument("--list-cameras", action="store_true", help="List Windows cameras without opening them")
    parser.add_argument("--weights", type=Path, default=default_weights)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.5,
                        help="YOLO box threshold")
    parser.add_argument("--state-confidence", type=float, default=0.5,
                        help="Minimum confidence for component state")
    parser.add_argument("--confirm-frames", type=int, default=2,
                        help="Consecutive processed frames required to confirm a state")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_cameras:
        if sys.platform != "win32":
            raise SystemExit("Name enumeration currently supports Windows; use --camera INDEX.")
        for index, name in enumerate(windows_camera_names()):
            print(f"{index}: {name}")
    else:
        run(args)


if __name__ == "__main__":
    main()
