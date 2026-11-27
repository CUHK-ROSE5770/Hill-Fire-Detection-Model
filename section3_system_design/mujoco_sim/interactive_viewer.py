#!/usr/bin/env python3
"""
Native Interactive MuJoCo GUI Launcher (macOS mjpython compatible) for the
upgraded 1-to-1 Table 2 Industrial 4.5 kg UAV (4 individual motor actuators + 2-axis gimbal).

Usage (from section3_system_design/mujoco_sim):
    .venv/bin/mjpython interactive_viewer.py --scene swarm
    .venv/bin/mjpython interactive_viewer.py --scene single
"""

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from build_mjcf import build_all, eval_hillside_z
from run_mujoco_demos import (
    CascadedPIDController,
    HOME_MJ,
    WIND_RAD_MJ,
    draw_hillside_fire_and_fovs,
    fire_ellipse_mj,
    get_uav_state,
    spin_propellers,
    update_fire_light,
)


def run_interactive_single(base_dir: Path):
    model = mujoco.MjModel.from_xml_path(str(base_dir / "models" / "uav_single_scene.xml"))
    data = mujoco.MjData(model)
    ctrl = CascadedPIDController(0, arm_xy=0.23, kp_xy=3.4, kd_xy=3.1, ki_xy=0.8)
    dt = model.opt.timestep

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [1.8, 0.0, 0.8]
        viewer.cam.distance = 6.5
        viewer.cam.elevation = -28.0
        viewer.cam.azimuth = 125.0

        while viewer.is_running():
            t0 = time.perf_counter()
            t = data.time % 14.0
            pos, vel, quat, omega = get_uav_state(model, data, 0)

            if t < 2.0:
                s = t / 2.0
                p_des = np.array([-1.2, 0.0, 0.18 + 0.97 * (3 * s * s - 2 * s * s * s)])
            elif t < 9.0:
                u = (t - 2.0) / 7.0
                u_sm = 3 * u * u - 2 * u * u * u
                p_des = np.array([-1.2 + 5.8 * u_sm, 1.15 * math.sin(2.0 * math.pi * u_sm), 1.15])
            else:
                p_des = np.array([4.6, 0.0, 1.15])

            data.ctrl[0:6] = ctrl.compute_controls(pos, vel, quat, omega, p_des, np.zeros(3), dt=dt)
            mujoco.mj_step(model, data)
            spin_propellers(model, data, 1, data.time)
            viewer.sync()
            sleep_t = dt - (time.perf_counter() - t0)
            if sleep_t > 0:
                time.sleep(sleep_t)


def run_interactive_swarm(base_dir: Path):
    model = mujoco.MjModel.from_xml_path(str(base_dir / "models" / "swarm_hillside_scene.xml"))
    data = mujoco.MjData(model)
    ctrls = [CascadedPIDController(i, arm_xy=0.23 * 1.75, kp_xy=2.4, kd_xy=2.6, ki_xy=0.3) for i in range(4)]
    dt = model.opt.timestep
    trails = [[] for _ in range(4)]
    base_phi = 0.0
    step_k = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [1.5, 1.5, 4.0]
        viewer.cam.distance = 36.0
        viewer.cam.elevation = -34.0
        viewer.cam.azimuth = -125.0

        while viewer.is_running():
            t0 = time.perf_counter()
            t = data.time
            positions, vels, quats, omegas = [], [], [], []
            for i in range(4):
                p, v, q, w = get_uav_state(model, data, i)
                positions.append(p)
                vels.append(v)
                quats.append(q)
                omegas.append(w)

            states = ["PATROL"] * 4 if t < 3.5 else ["TRACK"] * 4
            if t >= 12.0:
                states[1] = "SWAP" if np.linalg.norm(positions[1][:2] - HOME_MJ) < 1.6 else "RTH"

            center, a, b = fire_ellipse_mj(min(t, 24.0))
            ct, st = math.cos(WIND_RAD_MJ), math.sin(WIND_RAD_MJ)
            tracking_ids = [i for i in range(4) if states[i] == "TRACK"]
            base_phi += 0.24 * dt

            for i in range(4):
                pxy = positions[i][:2]
                if states[i] == "TRACK":
                    rank = tracking_ids.index(i)
                    phi = base_phi + rank * (2.0 * math.pi / max(1, len(tracking_ids)))
                    lx, ly = (a + 3.4) * math.cos(phi), (b + 3.4) * math.sin(phi)
                    txy = np.array([center[0] + ct * lx - st * ly, center[1] + st * lx + ct * ly])
                    z_des = float(eval_hillside_z(pxy[0], pxy[1])) + 4.6
                elif states[i] == "RTH":
                    txy = HOME_MJ.copy()
                    dh = float(np.linalg.norm(HOME_MJ - pxy))
                    z_des = float(eval_hillside_z(pxy[0], pxy[1])) + 0.68 + 3.92 * np.clip((dh - 1.5) / 10.0, 0.0, 1.0)
                elif states[i] == "SWAP":
                    txy = HOME_MJ.copy()
                    z_des = float(eval_hillside_z(HOME_MJ[0], HOME_MJ[1])) + 0.65
                else:
                    txy = pxy + np.array([0.4, 0.4])
                    z_des = float(eval_hillside_z(pxy[0], pxy[1])) + 4.6

                err = txy - pxy
                ed = float(np.linalg.norm(err))
                step_xy = pxy + (err / ed) * min(ed, 3.8) if ed > 1e-6 else pxy
                yaw_d = math.atan2(center[1] - pxy[1], center[0] - pxy[0]) if states[i] == "TRACK" else 0.0
                data.ctrl[6 * i:6 * i + 6] = ctrls[i].compute_controls(
                    positions[i], vels[i], quats[i], omegas[i],
                    np.array([step_xy[0], step_xy[1], z_des]), np.zeros(3),
                    yaw_des=yaw_d, gimbal_pitch_target=0.55, dt=dt
                )

            mujoco.mj_step(model, data)
            spin_propellers(model, data, 4, t)
            step_k += 1
            if step_k % 12 == 0:
                for i in range(4):
                    trails[i].append(positions[i].copy())
                    if len(trails[i]) > 80:
                        trails[i].pop(0)
            with viewer.lock():
                update_fire_light(model, min(t, 24.0))
                viewer.user_scn.ngeom = 0
                draw_hillside_fire_and_fovs(viewer.user_scn, min(t, 24.0), positions, states, trails)
            viewer.sync()
            sleep_t = dt - (time.perf_counter() - t0)
            if sleep_t > 0:
                time.sleep(sleep_t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=["single", "swarm"], default="swarm")
    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parent
    build_all()
    if args.scene == "single":
        run_interactive_single(base_dir)
    else:
        run_interactive_swarm(base_dir)


if __name__ == "__main__":
    main()
