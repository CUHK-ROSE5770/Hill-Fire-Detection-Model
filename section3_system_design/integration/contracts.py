#!/usr/bin/env python3
"""
Shared Section 4 (AI Perception & Wind Forecast) <-> Section 3 (Ray-DEM & Swarm Control)
Data Contracts, JSONL/GeoJSON Adapters, and Lightweight ONNX Edge Detector.

Automatically binds directly to the companion repository's `section4_ai` modules
(`perception.py`, `wind_forecast.py`) when present as a sibling checkout
(`Hill-Fire-Detection-Sim/section4_ai`), and falls back to an identical contract-checked
implementation so `Hill-Fire-Detection-Model` also runs standalone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# 1. Dynamic Binding to Companion Section 4 Repository (`Hill-Fire-Detection-Sim`)
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_SECTION3_DIR = _THIS_DIR.parent
_REPO_ROOT = _SECTION3_DIR.parent
_SIBLING_SECTION4 = _REPO_ROOT.parent / "Hill-Fire-Detection-Sim" / "section4_ai"

SECTION4_SOURCE = "standalone_contract_shim"
SECTION4_DIR: Path | None = None

if (_SIBLING_SECTION4 / "perception.py").exists() and (_SIBLING_SECTION4 / "wind_forecast.py").exists():
    if str(_SIBLING_SECTION4) not in sys.path:
        sys.path.insert(0, str(_SIBLING_SECTION4))
    from perception import ConfirmationGate, Detection, Observation, iou  # type: ignore
    from wind_forecast import project_perimeter  # type: ignore
    SECTION4_SOURCE = str(_SIBLING_SECTION4)
    SECTION4_DIR = _SIBLING_SECTION4
else:
    # Contract-identical standalone shim matching CUHK-ROSE5770/Hill-Fire-Detection-Sim@e8b4289
    def iou(a, b):
        dx = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        dy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        area = dx * dy
        return area / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area)

    @dataclass(frozen=True)
    class Detection:
        label: str
        confidence: float
        xyxy: tuple[float, float, float, float]
        thermal_delta_c: float | None = None

    @dataclass(frozen=True)
    class Observation:
        track_id: int
        frame_id: int
        label: str
        confidence: float
        xyxy: tuple[float, float, float, float]
        bearing_pixel: tuple[float, float]
        consecutive_frames: int
        thermal_delta_c: float | None
        state: str
        new_alert: bool

    class ConfirmationGate:
        def __init__(self, confidence=0.10, frames=3, association_iou=0.30, min_thermal_delta_c=5.0, thermal_hits=1):
            self.confidence = confidence
            self.frames = frames
            self.association_iou = association_iou
            self.min_thermal_delta_c = min_thermal_delta_c
            self.thermal_hits = thermal_hits
            self._last_frame = None
            self._next_id = 1
            self._tracks = []

        def step(self, frame_id, detections):
            if self._last_frame is not None and frame_id <= self._last_frame:
                raise ValueError("Frame IDs must be strictly increasing")
            previous = self._tracks if self._last_frame is not None and frame_id == self._last_frame + 1 else []
            available = {track.track_id: (track, alerted, heat) for track, alerted, heat in previous}
            tracks = []
            for det in sorted(detections, key=lambda item: -item.confidence):
                if det.confidence < self.confidence:
                    continue
                match_iou, tid = max(
                    ((iou(tr.xyxy, det.xyxy), tr.track_id)
                     for tr, _, _ in available.values() if tr.label == det.label),
                    default=(0.0, -1),
                )
                if match_iou >= self.association_iou:
                    tr, alerted, heat_hist = available.pop(tid)
                    count = tr.consecutive_frames + 1
                else:
                    tid, count, alerted, heat_hist = self._next_id, 1, False, ()
                    self._next_id += 1
                delta = det.thermal_delta_c
                hot = delta is not None and delta >= self.min_thermal_delta_c
                heat_hist = (*heat_hist, hot)[-self.frames:]
                confirmed = count >= self.frames and hot and sum(heat_hist) >= self.thermal_hits
                state = "confirmed" if confirmed else ("rgb_candidate" if count >= self.frames else "tracking")
                x1, y1, x2, y2 = det.xyxy
                obs = Observation(tid, frame_id, det.label, det.confidence, det.xyxy,
                                  ((x1 + x2) / 2.0, (y1 + y2) / 2.0), count, delta, state,
                                  confirmed and not alerted)
                tracks.append((obs, alerted or confirmed, heat_hist))
            self._last_frame, self._tracks = frame_id, tracks
            return [obs for obs, _, _ in tracks]

    def project_perimeter(points, wind_xy_mps, seconds, *, base_spread=0.15, wind_factor=0.08, max_spread=0.80):
        pts = np.asarray(points, dtype=float)
        wind = np.asarray(wind_xy_mps, dtype=float)
        center = pts.mean(axis=0)
        radial = pts - center
        dirs = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
        downwind = dirs @ wind
        speed = np.minimum(max_spread, base_spread + wind_factor * np.maximum(downwind, 0.0))
        forecast = pts + seconds * speed[:, None] * dirs
        w_spd = float(np.linalg.norm(wind))
        priorities = np.flatnonzero(downwind >= 0.5 * w_spd) if w_spd > 0 else np.array([], dtype=int)
        return {
            "prediction": forecast.tolist(),
            "priority_indices": priorities.tolist(),
            "assumptions": {
                "seconds": seconds, "base_spread_mps": base_spread,
                "wind_factor": wind_factor, "max_spread_mps": max_spread,
                "wind_xy_mps": wind.tolist(),
            },
        }


def compute_thermal_delta(thermal_celsius: np.ndarray, box: tuple[float, float, float, float]) -> float | None:
    """
    Exact replica of Section 4 `infer.thermal_delta`:
    90th percentile temperature inside the RGB ROI minus median of surrounding ring.
    """
    h, w = thermal_celsius.shape
    x1, y1, x2, y2 = box
    x1_i, y1_i = max(0, int(x1)), max(0, int(y1))
    x2_i, y2_i = min(w, int(math.ceil(x2))), min(h, int(math.ceil(y2)))
    if x2_i <= x1_i or y2_i <= y1_i:
        return None
    pad = max(4, max(x2_i - x1_i, y2_i - y1_i) // 2)
    left, top = max(0, x1_i - pad), max(0, y1_i - pad)
    ring = thermal_celsius[top:min(h, y2_i + pad), left:min(w, x2_i + pad)].astype(float).copy()
    core = thermal_celsius[y1_i:y2_i, x1_i:x2_i]
    ring[y1_i - top:y2_i - top, x1_i - left:x2_i - left] = np.nan
    fg, bg = core[np.isfinite(core)], ring[np.isfinite(ring)]
    if fg.size < 4 or bg.size < 4:
        return None
    return float(np.percentile(fg, 90) - np.median(bg))


# ---------------------------------------------------------------------------
# 2. Section 3 Flight Telemetry, Camera Intrinsics & Geolocation Data Contracts
# ---------------------------------------------------------------------------
# Local ENU datum anchored at Tai Mo Shan Country Park, Hong Kong
HK_DATUM_LAT = 22.4120
HK_DATUM_LON = 114.1240
METERS_PER_DEG_LAT = 110_740.0
METERS_PER_DEG_LON = 111_320.0 * math.cos(math.radians(HK_DATUM_LAT))


def local_enu_to_wgs84(x_east: float, y_north: float, z_alt: float) -> tuple[float, float, float]:
    """Convert local 500x500 m hillside ENU coordinates to Hong Kong WGS-84 (lat, lon, alt_m)."""
    lat = HK_DATUM_LAT + y_north / METERS_PER_DEG_LAT
    lon = HK_DATUM_LON + x_east / METERS_PER_DEG_LON
    return (round(lat, 7), round(lon, 7), round(z_alt, 2))


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int = 640
    height: int = 480
    hfov_deg: float = 68.0

    @property
    def fx(self) -> float:
        return 0.5 * self.width / math.tan(0.5 * math.radians(self.hfov_deg))

    @property
    def fy(self) -> float:
        return self.fx

    @property
    def cx(self) -> float:
        return 0.5 * self.width

    @property
    def cy(self) -> float:
        return 0.5 * self.height


@dataclass(frozen=True)
class FlightTelemetry:
    """Section 3 EKF pose + active 2-axis gimbal attitude attached to every Section 4 frame."""
    uav_id: str
    timestamp_s: float
    frame_id: int
    ekf_pos_m: tuple[float, float, float]       # (East, North, Alt_MSL)
    ekf_yaw_rad: float                          # Heading (0 = East, pi/2 = North)
    gimbal_pitch_down_rad: float = math.radians(52.0)  # Active 2-axis gimbal pitch below horizon
    pose_uncertainty_m: float = 0.15


@dataclass(frozen=True)
class GeolocalizedAlert:
    """Unified Section 4 -> Section 3 Georeferenced Alert Message (Mesh & GIS GeoJSON)."""
    uav_id: str
    timestamp_s: float
    frame_id: int
    track_id: int
    label: str
    state: str                          # 'confirmed' | 'rgb_candidate' | 'tracking'
    new_alert: bool
    confidence: float
    thermal_delta_c: float | None
    bearing_pixel: tuple[float, float]
    world_xyz_m: tuple[float, float, float]
    wgs84_lat_lon_alt: tuple[float, float, float]
    geolocation_uncertainty_m: float
    smoke_drift_cue_only: bool
    swarm_action: str                   # 'SUMMON_SWARM' | 'DISPATCH_VERIFY_UAV' | 'CONTINUE_PATROL'


# ---------------------------------------------------------------------------
# 3. Camera <-> World Projection & Ray-DEM Geolocation
# ---------------------------------------------------------------------------
def build_camera_basis(yaw_rad: float, pitch_down_rad: float):
    """
    Orthonormal world-frame camera basis (right, down, forward) for an actively
    horizon-stabilized 2-axis gimbal (roll = 0) pitched downward by `pitch_down_rad`.
    """
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_down_rad), math.sin(pitch_down_rad)
    forward = np.array([cy * cp, sy * cp, -sp], dtype=float)
    right = np.array([sy, -cy, 0.0], dtype=float)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    return right, down, forward


def project_world_point_to_camera(
    world_pt: np.ndarray,
    telemetry: FlightTelemetry,
    cam: CameraIntrinsics,
) -> tuple[float, float] | None:
    """Project a 3D world point into the UAV's RGB pixel coordinates (u, v), or None if outside FOV."""
    origin = np.asarray(telemetry.ekf_pos_m, dtype=float)
    rel = np.asarray(world_pt, dtype=float) - origin
    right, down, forward = build_camera_basis(telemetry.ekf_yaw_rad, telemetry.gimbal_pitch_down_rad)
    z_c = float(np.dot(rel, forward))
    if z_c <= 1.0:
        return None
    x_c = float(np.dot(rel, right))
    y_c = float(np.dot(rel, down))
    u = cam.cx + cam.fx * (x_c / z_c)
    v = cam.cy + cam.fy * (y_c / z_c)
    if 0.0 <= u < cam.width and 0.0 <= v < cam.height:
        return (u, v)
    return None


def pixel_to_world_ray(
    pixel_uv: tuple[float, float],
    telemetry: FlightTelemetry,
    cam: CameraIntrinsics,
) -> np.ndarray:
    """Back-project Section 4 `Observation.bearing_pixel = (u, v)` into a unit 3D world ray."""
    u, v = pixel_uv
    right, down, forward = build_camera_basis(telemetry.ekf_yaw_rad, telemetry.gimbal_pitch_down_rad)
    ray = ((u - cam.cx) / cam.fx) * right + ((v - cam.cy) / cam.fy) * down + forward
    return ray / np.linalg.norm(ray)


def geolocate_observation(
    obs: Observation,
    telemetry: FlightTelemetry,
    cam: CameraIntrinsics,
    dem_fn,
    ray_intersect_fn,
    rng: np.random.Generator | None = None,
) -> GeolocalizedAlert:
    """
    Bridge one Section 4 `Observation` into a Section 3 `GeolocalizedAlert`:
      1. Back-project `obs.bearing_pixel` with `CameraIntrinsics` and `FlightTelemetry`.
      2. Intersect ray with Hong Kong hillside DEM (`ray_intersect_fn`).
      3. Map Section 4 confirmation state (`confirmed` / `rgb_candidate` / `tracking`)
         into Section 3 Behavior-Tree swarm actions while flagging smoke-only drift cues.
    """
    origin = np.asarray(telemetry.ekf_pos_m, dtype=float)
    ray = pixel_to_world_ray(obs.bearing_pixel, telemetry, cam)
    if rng is not None:
        origin = origin + rng.normal(0.0, telemetry.pose_uncertainty_m, size=3)
        ang_err = rng.normal(0.0, math.radians(0.30), size=3)
        ray = ray + np.cross(ang_err, ray)
        ray /= np.linalg.norm(ray)

    hit = ray_intersect_fn(origin, ray)
    wgs84 = local_enu_to_wgs84(float(hit[0]), float(hit[1]), float(hit[2]))

    # Smoke aloft without thermal corroboration is retained as a drift-uncertain verification cue;
    # when LWIR is active and proves cold background (delta < 5 deg C / <2 warm hits), reject safely.
    smoke_cue_only = (obs.label == "smoke" and obs.state == "rgb_candidate" and obs.thermal_delta_c is None)
    unc = 0.85 if obs.state == "confirmed" else (4.5 if smoke_cue_only else 2.0)

    if obs.state == "confirmed" and obs.new_alert:
        action = "SUMMON_SWARM"
    elif obs.state == "rgb_candidate" and obs.thermal_delta_c is None:
        action = "DISPATCH_VERIFY_UAV"
    else:
        action = "CONTINUE_PATROL"

    return GeolocalizedAlert(
        uav_id=telemetry.uav_id,
        timestamp_s=round(telemetry.timestamp_s, 3),
        frame_id=obs.frame_id,
        track_id=obs.track_id,
        label=obs.label,
        state=obs.state,
        new_alert=obs.new_alert,
        confidence=round(float(obs.confidence), 4),
        thermal_delta_c=round(float(obs.thermal_delta_c), 2) if obs.thermal_delta_c is not None else None,
        bearing_pixel=(round(float(obs.bearing_pixel[0]), 2), round(float(obs.bearing_pixel[1]), 2)),
        world_xyz_m=(round(float(hit[0]), 2), round(float(hit[1]), 2), round(float(hit[2]), 2)),
        wgs84_lat_lon_alt=wgs84,
        geolocation_uncertainty_m=unc,
        smoke_drift_cue_only=smoke_cue_only,
        swarm_action=action,
    )


def load_section4_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load newline-delimited observation frames emitted by `section4_ai/infer.py`."""
    records = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            obs_list = [
                Observation(
                    track_id=int(o["track_id"]),
                    frame_id=int(o["frame_id"]),
                    label=str(o["label"]),
                    confidence=float(o["confidence"]),
                    xyxy=tuple(float(v) for v in o["xyxy"]),
                    bearing_pixel=tuple(float(v) for v in o["bearing_pixel"]),
                    consecutive_frames=int(o["consecutive_frames"]),
                    thermal_delta_c=None if o["thermal_delta_c"] is None else float(o["thermal_delta_c"]),
                    state=str(o["state"]),
                    new_alert=bool(o["new_alert"]),
                )
                for o in item["observations"]
            ]
            records.append({
                "frame_id": int(item["frame_id"]),
                "height": int(item["height"]),
                "width": int(item["width"]),
                "observations": obs_list,
            })
    return records


def write_section4_jsonl(records: Iterable[dict[str, Any]], out_path: Path) -> None:
    """Write exact Section 4 `infer.py`-compatible JSONL observation records."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            payload = {
                "frame_id": int(rec["frame_id"]),
                "height": int(rec["height"]),
                "width": int(rec["width"]),
                "observations": [
                    asdict(o) if isinstance(o, Observation) else o
                    for o in rec["observations"]
                ],
            }
            fh.write(json.dumps(payload) + "\n")


def export_alerts_geojson(alerts: list[GeolocalizedAlert], out_path: Path) -> dict[str, Any]:
    """Export geolocalized fire alerts & verification cues as standard RFC 7946 GeoJSON."""
    features = []
    for a in alerts:
        lat, lon, alt = a.wgs84_lat_lon_alt
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat, alt]},
            "properties": {
                "uav_id": a.uav_id,
                "timestamp_s": a.timestamp_s,
                "frame_id": a.frame_id,
                "track_id": a.track_id,
                "label": a.label,
                "state": a.state,
                "new_alert": a.new_alert,
                "confidence": a.confidence,
                "thermal_delta_c": a.thermal_delta_c,
                "world_xyz_m": list(a.world_xyz_m),
                "geolocation_uncertainty_m": a.geolocation_uncertainty_m,
                "smoke_drift_cue_only": a.smoke_drift_cue_only,
                "swarm_action": a.swarm_action,
            },
        })
    fc = {
        "type": "FeatureCollection",
        "name": "HK_HillFire_Swarm_Geolocalized_Alerts",
        "crs_note": "WGS-84 anchored at Tai Mo Shan Country Park, Hong Kong",
        "features": features,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fc, indent=2) + "\n", encoding="utf-8")
    return fc


# ---------------------------------------------------------------------------
# 4. Real Section 4 YOLOv8n ONNX Edge Inference Adapter (Pure numpy + onnxruntime)
# ---------------------------------------------------------------------------
DEFAULT_SECTION4_ONNX_MODEL = "v8n_aerial_aug.onnx"


def resolve_section4_onnx_model(preferred: str = DEFAULT_SECTION4_ONNX_MODEL) -> Path | None:
    """
    Resolve Section 4's trained YOLOv8n ONNX checkpoint in priority order:
      1. Caller-specified preferred model (default: `v8n_aerial_aug.onnx`, 640x640 aerial-tuned)
      2. `v8n_aerial_aug.onnx` (640x640)
      3. `v8n_base_640.onnx`   (640x640)
      4. Legacy 256px baselines (`v8n_aug.onnx`, `v8n_base.onnx`)
    """
    if SECTION4_DIR is None:
        return None
    models_dir = SECTION4_DIR / "models"
    candidates = [preferred, "v8n_aerial_aug.onnx", "v8n_base_640.onnx", "v8n_aug.onnx", "v8n_base.onnx"]
    seen = set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        p = models_dir / name
        if p.exists():
            return p
    return None


class OnnxFireDetector:
    """
    Lightweight batch-1 YOLOv8 ONNX detector running Section 4's trained
    640x640 (`v8n_aerial_aug.onnx`, `v8n_base_640.onnx`) or legacy 256x256 weights
    directly via `onnxruntime` (zero PyTorch/Ultralytics dependency at runtime).
    Automatically infers `imgsz` from the ONNX model input tensor shape when `imgsz=None`.
    """

    CLASS_NAMES = {0: "smoke", 1: "fire"}

    def __init__(self, onnx_path: Path, imgsz: int | None = None, conf: float = 0.14, nms_iou: float = 0.50):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.conf = conf
        self.nms_iou = nms_iou
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        if imgsz is None:
            shape = inp.shape
            if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0:
                self.imgsz = int(shape[2])
            else:
                self.imgsz = 640
        else:
            self.imgsz = int(imgsz)

    def _letterbox(self, img_rgb: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        h, w = img_rgb.shape[:2]
        scale = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = np.asarray(Image.fromarray(img_rgb).resize((nw, nh), Image.BILINEAR))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        pad_y = (self.imgsz - nh) // 2
        pad_x = (self.imgsz - nw) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        tensor = canvas.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
        return tensor, scale, float(pad_x), float(pad_y)

    def predict(
        self,
        img_rgb: np.ndarray,
        thermal_celsius: np.ndarray | None = None,
    ) -> tuple[list[Detection], float]:
        """Run one RGB frame through Section 4 ONNX model and return (Detections, latency_ms)."""
        t0 = time.perf_counter()
        h, w = img_rgb.shape[:2]
        tensor, scale, pad_x, pad_y = self._letterbox(img_rgb)
        raw = self.session.run([self.output_name], {self.input_name: tensor})[0]
        # Shape (1, 6, 1344) -> (1344, 6): [cx, cy, bw, bh, score_smoke, score_fire]
        preds = raw[0].T
        scores = preds[:, 4:]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(preds)), cls_ids]
        keep = confs >= self.conf

        candidates: list[tuple[str, float, tuple[float, float, float, float]]] = []
        if np.any(keep):
            p_sel = preds[keep]
            c_sel = cls_ids[keep]
            s_sel = confs[keep]
            # Decode xywh -> original image xyxy
            cx = (p_sel[:, 0] - pad_x) / scale
            cy = (p_sel[:, 1] - pad_y) / scale
            bw = p_sel[:, 2] / scale
            bh = p_sel[:, 3] / scale
            x1 = np.clip(cx - 0.5 * bw, 0.0, w - 1.0)
            y1 = np.clip(cy - 0.5 * bh, 0.0, h - 1.0)
            x2 = np.clip(cx + 0.5 * bw, 0.0, float(w))
            y2 = np.clip(cy + 0.5 * bh, 0.0, float(h))

            # Class-aware greedy NMS
            for cls_id in (0, 1):
                mask = c_sel == cls_id
                if not np.any(mask):
                    continue
                idxs = np.where(mask)[0]
                order = idxs[np.argsort(-s_sel[idxs])]
                kept: list[tuple[float, float, float, float]] = []
                for idx in order:
                    box = (float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx]))
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    if all(iou(box, kb) < self.nms_iou for kb in kept):
                        kept.append(box)
                        candidates.append((self.CLASS_NAMES[cls_id], float(s_sel[idx]), box))

        detections = []
        for label, score, box in candidates:
            delta = None if thermal_celsius is None else compute_thermal_delta(thermal_celsius, box)
            detections.append(Detection(label, score, box, delta))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return detections, latency_ms
