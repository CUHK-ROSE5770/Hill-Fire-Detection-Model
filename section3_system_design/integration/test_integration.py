#!/usr/bin/env python3
"""
Automated Unit & Integration Test Suite for Section 4 <-> Section 3 Interface.
Run:
    python3 -m unittest discover -s section3_system_design/integration -v
"""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_SECTION3_DIR = _THIS_DIR.parent
for p in (str(_THIS_DIR), str(_SECTION3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from contracts import (
    CameraIntrinsics,
    ConfirmationGate,
    Detection,
    FlightTelemetry,
    OnnxFireDetector,
    SECTION4_DIR,
    compute_thermal_delta,
    export_alerts_geojson,
    geolocate_observation,
    load_section4_jsonl,
    project_perimeter,
    project_world_point_to_camera,
    resolve_section4_onnx_model,
    write_section4_jsonl,
)
from end_to_end_pipeline import run_closed_loop_mission, run_live_onnx_smoke_check
from ray_dem_and_minsnap_eval import ray_dem_intersect, terrain_dem


class TestSection3To4Integration(unittest.TestCase):
    def test_01_fog_and_single_thermal_spike_rejected(self):
        gate = ConfirmationGate(confidence=0.10, frames=3, association_iou=0.30, min_thermal_delta_c=5.0, thermal_hits=2)
        box = (200.0, 180.0, 260.0, 230.0)
        # Valley fog: 5 frames of RGB smoke but ΔT = 0.8°C -> never confirmed!
        for fid in range(5):
            obs = gate.step(fid, [Detection("smoke", 0.65, box, 0.8)])
            self.assertFalse(any(o.new_alert for o in obs))
            self.assertFalse(any(o.state == "confirmed" for o in obs))

        # Brief 1-frame thermal spike (13°C once, then 0°C) -> rejected by thermal_hits=2!
        gate2 = ConfirmationGate(thermal_hits=2)
        for fid, rise in enumerate([0.0, 0.0, 13.0, 0.0, 0.0]):
            obs = gate2.step(fid, [Detection("smoke", 0.65, box, rise)])
            self.assertFalse(any(o.new_alert for o in obs))

    def test_02_smoke_without_thermal_routes_to_verify_cue(self):
        gate = ConfirmationGate(thermal_hits=2)
        cam = CameraIntrinsics()
        tel = FlightTelemetry("UAV-4", 10.0, 2, (130.0, 350.0, terrain_dem(130.0, 350.0) + 70.0), 0.0)
        box = (300.0, 220.0, 340.0, 260.0)
        obs = []
        for fid in range(3):
            obs = gate.step(fid, [Detection("smoke", 0.55, box, None)])
        self.assertEqual(obs[0].state, "rgb_candidate")
        alert = geolocate_observation(obs[0], tel, cam, terrain_dem, ray_dem_intersect)
        self.assertEqual(alert.swarm_action, "DISPATCH_VERIFY_UAV")
        self.assertTrue(alert.smoke_drift_cue_only)

    def test_03_confirmed_fire_ray_dem_geolocation_accuracy(self):
        cam = CameraIntrinsics()
        true_xy = np.array([320.0, 325.0])
        true_pt = np.array([true_xy[0], true_xy[1], terrain_dem(320.0, 325.0)])
        uav_xy = np.array([360.0, 355.0])
        uav_z = terrain_dem(float(uav_xy[0]), float(uav_xy[1])) + 70.0
        yaw = math.atan2(true_xy[1] - uav_xy[1], true_xy[0] - uav_xy[0])
        pitch_down = math.atan2(70.0, float(np.linalg.norm(true_xy - uav_xy)))
        tel = FlightTelemetry("UAV-3", 14.0, 2, (float(uav_xy[0]), float(uav_xy[1]), uav_z), yaw, pitch_down)

        uv = project_world_point_to_camera(true_pt, tel, cam)
        self.assertIsNotNone(uv)
        u, v = uv
        box = (u - 20.0, v - 20.0, u + 20.0, v + 20.0)
        gate = ConfirmationGate(thermal_hits=2)
        obs = []
        for fid in range(3):
            obs = gate.step(fid, [Detection("fire", 0.85, box, 16.5)])
        self.assertEqual(obs[0].state, "confirmed")
        self.assertTrue(obs[0].new_alert)

        alert = geolocate_observation(obs[0], tel, cam, terrain_dem, ray_dem_intersect)
        self.assertEqual(alert.swarm_action, "SUMMON_SWARM")
        err_m = float(np.linalg.norm(np.array(alert.world_xyz_m[:2]) - true_xy))
        self.assertLess(err_m, 0.25)

    def test_04_jsonl_and_geojson_contract_roundtrip(self):
        gate = ConfirmationGate(thermal_hits=2)
        cam = CameraIntrinsics()
        tel = FlightTelemetry("UAV-3", 12.0, 2, (350.0, 350.0, terrain_dem(350.0, 350.0) + 70.0), 0.0)
        box = (300.0, 220.0, 340.0, 260.0)
        obs = []
        for fid in range(3):
            obs = gate.step(fid, [Detection("fire", 0.82, box, 15.0)])
        alert = geolocate_observation(obs[0], tel, cam, terrain_dem, ray_dem_intersect)

        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "obs.jsonl"
            gpath = Path(tmp) / "alerts.geojson"
            write_section4_jsonl([{"frame_id": 2, "height": 480, "width": 640, "observations": obs}], jpath)
            loaded = load_section4_jsonl(jpath)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["observations"][0].state, "confirmed")

            fc = export_alerts_geojson([alert], gpath)
            self.assertEqual(fc["type"], "FeatureCollection")
            self.assertEqual(len(fc["features"]), 1)
            lon, lat, _ = fc["features"][0]["geometry"]["coordinates"]
            self.assertTrue(22.0 < lat < 23.0 and 113.5 < lon < 114.6)  # Inside Hong Kong!

    def test_05_wind_forecast_and_closed_loop_zero_collisions(self):
        res = run_closed_loop_mission(prioritize_downwind=True, seed=42)
        self.assertEqual(res["false_swarm_summons"], 0)
        self.assertEqual(len(res["rgb_only_false_alarms"]), 3)
        self.assertEqual(res["verify_cues_emitted"], 1)
        self.assertIsNotNone(res["detect_time"])
        self.assertLess(res["geolocation_error_m"], 2.0)
        self.assertGreaterEqual(res["min_uav_dist_overall"], 25.0)
        self.assertGreaterEqual(res["min_fire_clear_overall"], 15.0)

    def test_06_live_section4_onnx_model_execution(self):
        onnx_model = resolve_section4_onnx_model("v8n_aerial_aug.onnx")
        if onnx_model is None:
            self.skipTest("Companion Hill-Fire-Detection-Sim/section4_ai/models/*.onnx not checked out")
        onnx_res = run_live_onnx_smoke_check(_THIS_DIR / "outputs")
        self.assertTrue(onnx_res["onnx_checked"])
        self.assertEqual(onnx_res["input_shape"], [1, 3, 640, 640])
        self.assertGreater(onnx_res["cpu_fps"], 35.0)
        self.assertLess(onnx_res["cpu_p95_ms"], 30.0)


if __name__ == "__main__":
    unittest.main()
