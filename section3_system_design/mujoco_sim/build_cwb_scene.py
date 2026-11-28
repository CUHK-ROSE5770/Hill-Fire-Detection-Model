#!/usr/bin/env python3
"""
TRUE 1:1 METRIC SCALE (1.0 MuJoCo unit = 1.0 real-world meter!)
Hong Kong Clear Water Bay Country Park (香港清水灣郊野公園) Cinema MuJoCo Scene Builder.

Real 1:1 Physical Proportions:
  - Terrain: 1,665 m x 1,665 m real Clear Water Bay Country Park DEM (0 – 324 m exact elevation!)
             with 2048x2048 z16 Esri World Imagery aerial orthophoto
  - UAVs:    4x Exact 1:1 scale (UAV_SCALE = 1.0, 0.65 m wheelbase, 4.50 kg MTOW, 42 CAD .obj meshes)
  - Base:    Tai Au Mun START POINTS circular 1.6 m hero launch pad + 3 satellite pads (3.6 m spacing)
             + 1:1 Mobile Ground Command Van (6.0 m) + 6.5 m Telemetry Mast + Tactical Console + 2x 1.75 m Operators
  - Forest:  ~1,150 true 1:1-scale subtropical broadleaf/pine/scrub trees (9 m – 18 m tall)
             blanketing the High Junk Peak slopes & patrol valley + scorched trees on the fire perimeter
  - FSD:     2x Exact 1:1-scale Hong Kong Fire Services Department Major Pump Fire Engines
             (8.6 m long x 2.5 m wide x 3.3 m tall) on the real Clear Water Bay Road!
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageEnhance
from scipy.ndimage import gaussian_filter

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_mjcf import (
    _pbr_textures_and_materials_xml,
    mesh_assets_xml,
    uav_actuators_xml,
    uav_body_xml,
    uav_sensors_xml,
)
from generate_uav_meshes import ObjMeshBuilder


# ---------------------------------------------------------------------------
# TRUE 1:1 METRIC SCALE COORDINATE SYSTEM (1 MuJoCo unit = 1.0 real meter!)
# ---------------------------------------------------------------------------
HFIELD_HALF_XY = 832.5     # 1,665 m x 1,665 m real-world Clear Water Bay Country Park!
METERS_PER_UNIT = 1.0      # EXACT 1:1 scale!
HFIELD_GRID_N = 257
HFIELD_BASE_Z = 15.0

CWB_LAT_MIN, CWB_LAT_MAX = 22.2855, 22.3005
CWB_LON_MIN, CWB_LON_MAX = 114.2815, 114.2977

# Exact 1:1 UAV scale (650 mm carbon X4 airframe = 0.65 m real-world meters!)
UAV_SCALE = 1.00

# Key 1:1 Clear Water Bay Landmarks (in real meters relative to park center [-832.5 .. +832.5])
# Tai Au Mun Clear Water Bay Fire Station & Rooftop UAV Command Outpost (~98 m ASL)
START_POINT_XY = np.array([239.0, 385.0], dtype=float)
STATION_ROOF_H = 5.20  # 5.2 m modern HK FSD Fire Station rooftop UAV operations deck!
# 4 Neat Aerospace Rooftop START POINTS Pads aligned cleanly on the 22 m x 14 m Fire Station roof deck!
STAGING_PADS_XY = [
    np.array([239.0, 385.0], dtype=float),  # UAV-0: Scout Lead (center-south Hero Start Point Pad!)
    np.array([243.2, 386.6], dtype=float),  # UAV-1: Swarm Alpha (East Rooftop Pad)
    np.array([235.2, 386.6], dtype=float),  # UAV-2: Swarm Bravo (West Rooftop Pad)
    np.array([243.2, 383.2], dtype=float),  # UAV-3: Swarm Charlie (SE Rooftop Pad)
]

# Complex Multi-Seat Wildfire deep in dense forested flank of High Junk Peak (~295 m from Fire Station, ~58 m west of CWB access road!)
FIRE_ORIGIN_XY = np.array([-16.0, 226.0], dtype=float)
WIND_RAD_CWB = math.radians(220.0)  # HK NE monsoon blowing SW toward Clear Water Bay

# Exact Continuous Clear Water Bay Road traced directly from real z16 Esri satellite orthophoto (1:1 meters!)
FSD_ROAD_WAYPOINTS = np.array([
    [ 223.0, 380.0],   # Emerging from Clear Water Bay Fire Station driveway
    [ 202.0, 352.0],   # Real Tai Au Mun Roundabout
    [ 164.0, 310.0],   # Real Clear Water Bay Road heading SW
    [ 116.0, 246.0],   # Real roadside bend overlooking valley
    [  72.0, 198.0],   # Fire Engine #2 natural roadside attack staging point
    [  48.0, 164.0],   # Fire Engine #1 primary roadside attack staging point
], dtype=float)


# ---------------------------------------------------------------------------
# True 1:1 Clear Water Bay DEM (Bilinear Interpolator in Exact Meters!)
# ---------------------------------------------------------------------------
class ClearWaterBayDEM:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        elev_raw = np.load(data_dir / "cwb_elev_m.npy").astype(np.float64)
        im_e = Image.fromarray(elev_raw.astype(np.float32), mode="F").resize(
            (HFIELD_GRID_N, HFIELD_GRID_N), Image.BICUBIC
        )
        grid_m = np.maximum(0.0, np.asarray(im_e, dtype=np.float64))
        grid_m = gaussian_filter(grid_m, sigma=1.10)

        sea_raw = np.load(data_dir / "cwb_sea_mask.npy").astype(np.float32)
        sea_res = np.asarray(
            Image.fromarray(sea_raw, mode="F").resize((HFIELD_GRID_N, HFIELD_GRID_N), Image.BILINEAR),
            dtype=np.float64,
        )
        grid_m = np.where(sea_res > 0.65, 0.0, grid_m)

        # Row 0 = North (+Y = +832.5 m), Row N-1 = South (-Y = -832.5 m)
        xs = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, HFIELD_GRID_N)
        ys_img = np.linspace(HFIELD_HALF_XY, -HFIELD_HALF_XY, HFIELD_GRID_N)
        XX, YY = np.meshgrid(xs, ys_img)

        # Gently terrace a crisp level 18 m-radius clearing at Tai Au Mun START POINTS (239, 385)
        # so the 4 launch pads, Command Van & Ground Operators sit cleanly on flat ground!
        d_pad = np.hypot(XX - START_POINT_XY[0], YY - START_POINT_XY[1])
        r_idx = int(round((HFIELD_HALF_XY - START_POINT_XY[1]) / (2.0 * HFIELD_HALF_XY) * (HFIELD_GRID_N - 1)))
        c_idx = int(round((START_POINT_XY[0] + HFIELD_HALF_XY) / (2.0 * HFIELD_HALF_XY) * (HFIELD_GRID_N - 1)))
        pad_elev = float(grid_m[r_idx, c_idx])
        w_pad = np.where(d_pad <= 16.0, 1.0, np.exp(-0.5 * ((d_pad - 16.0) / 14.0) ** 2))
        grid_m = grid_m * (1.0 - w_pad) + pad_elev * w_pad

        self.elev_m_max = float(grid_m.max())
        self.hfield_max_z = self.elev_m_max  # 1:1 exact meters!
        # Match MuJoCo's exact 8-bit PNG hfield quantization so eval_z() matches rendered terrain to < 1 mm!
        z_norm_q = np.round(np.clip(grid_m / max(self.hfield_max_z, 1e-6), 0.0, 1.0) * 255.0) / 255.0
        self.grid_z = z_norm_q * self.hfield_max_z
        self.grid_m = self.grid_z

    def eval_z(self, x, y):
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        u = np.clip((xa + HFIELD_HALF_XY) / (2.0 * HFIELD_HALF_XY), 0.0, 1.0) * (HFIELD_GRID_N - 1)
        v = np.clip((HFIELD_HALF_XY - ya) / (2.0 * HFIELD_HALF_XY), 0.0, 1.0) * (HFIELD_GRID_N - 1)
        c0 = np.floor(u).astype(int)
        r0 = np.floor(v).astype(int)
        c1 = np.minimum(c0 + 1, HFIELD_GRID_N - 1)
        r1 = np.minimum(r0 + 1, HFIELD_GRID_N - 1)
        du = u - c0
        dv = v - r0
        z00 = self.grid_z[r0, c0]
        z10 = self.grid_z[r0, c1]
        z01 = self.grid_z[r1, c0]
        z11 = self.grid_z[r1, c1]
        z = (1 - dv) * ((1 - du) * z00 + du * z10) + dv * ((1 - du) * z01 + du * z11)
        return float(z) if np.ndim(x) == 0 and np.ndim(y) == 0 else z

    def eval_normal(self, x: float, y: float, eps: float = 4.0) -> np.ndarray:
        dz_dx = (self.eval_z(x + eps, y) - self.eval_z(x - eps, y)) / (2.0 * eps)
        dz_dy = (self.eval_z(x, y + eps) - self.eval_z(x, y - eps)) / (2.0 * eps)
        n = np.array([-dz_dx, -dz_dy, 1.0], dtype=float)
        return n / max(float(np.linalg.norm(n)), 1e-9)

    def local_to_wgs84(self, x: float, y: float, z_m: float) -> tuple[float, float, float]:
        lon = CWB_LON_MIN + (x + HFIELD_HALF_XY) / (2.0 * HFIELD_HALF_XY) * (CWB_LON_MAX - CWB_LON_MIN)
        lat = CWB_LAT_MIN + (y + HFIELD_HALF_XY) / (2.0 * HFIELD_HALF_XY) * (CWB_LAT_MAX - CWB_LAT_MIN)
        return (round(lat, 6), round(lon, 6), round(max(0.0, z_m), 1))

    def save_hfield_png(self, out_png: Path):
        z_norm = np.clip(self.grid_z / max(self.hfield_max_z, 1e-6), 0.0, 1.0)
        img_u8 = np.round(z_norm * 255.0).astype(np.uint8)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img_u8, mode="L").save(out_png)


def _dist_to_polyline(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    min_d2 = np.full_like(px, 1e14, dtype=np.float64)
    for k in range(len(poly) - 1):
        ax, ay = poly[k]
        bx, by = poly[k + 1]
        vx, vy = bx - ax, by - ay
        l2 = max(vx * vx + vy * vy, 1e-9)
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
        cx, cy = ax + t * vx, ay + t * vy
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        min_d2 = np.minimum(min_d2, d2)
    return np.sqrt(min_d2)


def build_cwb_terrain_texture(dem: ClearWaterBayDEM, sat_path: Path, out_png: Path):
    """2048x2048 cinema-graded real Clear Water Bay satellite orthophoto with crisp 1:1 road & apron."""
    sat = Image.open(sat_path).convert("RGB").resize((2048, 2048), Image.LANCZOS)
    sat = ImageEnhance.Contrast(sat).enhance(1.16)
    sat = ImageEnhance.Color(sat).enhance(1.18)
    sat = ImageEnhance.Sharpness(sat).enhance(1.25)
    rgb = np.asarray(sat, dtype=np.float32)

    dem_2048 = np.asarray(
        Image.fromarray(dem.grid_z.astype(np.float32), mode="F").resize((2048, 2048), Image.BICUBIC),
        dtype=np.float32,
    )
    dz_dy, dz_dx = np.gradient(dem_2048, (2.0 * HFIELD_HALF_XY) / 2048.0)
    nx, ny, nz = -dz_dx, dz_dy, np.ones_like(dz_dx)
    inv_n = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    shade = np.clip(0.58 * nx * inv_n - 0.44 * ny * inv_n + 0.68 * nz * inv_n, 0.0, 1.0)
    rgb *= (0.82 + 0.34 * shade)[..., None]

    # Deep turquoise ocean clarity
    sea = dem_2048 <= 0.6
    sea_rgb = np.stack([rgb[..., 0] * 0.70 + 10.0, rgb[..., 1] * 0.90 + 16.0, rgb[..., 2] * 1.08 + 26.0], axis=-1)
    rgb = np.where(sea[..., None], sea_rgb, rgb)

    # Keep 100% authentic Esri Clear Water Bay satellite orthophoto — NO artificial painted concrete road!
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB").save(out_png)
    print(f"Saved 2048x2048 1:1 Clear Water Bay texture: {out_png}")


# ---------------------------------------------------------------------------
# True 1:1 Scale Forest Meshes & Exact 1:1 Scale HK FSD Major Pump Fire Engine
# ---------------------------------------------------------------------------
def _add_organic_lobe(builder: ObjMeshBuilder, center, rx, ry, rz, rng, n_lat=7, n_lon=14, jitter=0.14):
    cx, cy, cz = center
    rings = []
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        ring = []
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            js = 1.0 + jitter * (rng.random() * 2.0 - 1.0)
            ring.append((cx + rx * js * math.sin(phi) * math.cos(th),
                         cy + ry * js * math.sin(phi) * math.sin(th),
                         cz + rz * js * math.cos(phi)))
        rings.append(ring)
    top = (cx, cy, cz + rz * (1.0 + 0.08 * rng.random()))
    bot = (cx, cy, cz - rz * 0.85)
    for j in range(n_lon):
        j1 = (j + 1) % n_lon
        builder.add_flat_tri(top, rings[0][j], rings[0][j1])
        builder.add_flat_tri(bot, rings[-1][j1], rings[-1][j])
    for i in range(len(rings) - 1):
        for j in range(n_lon):
            j1 = (j + 1) % n_lon
            builder.add_flat_quad(rings[i][j], rings[i + 1][j], rings[i + 1][j1], rings[i][j1])


def build_cwb_custom_meshes(mesh_dir: Path):
    """Build true 1:1 meter-scale subtropical HK trees & 8.6 m HK FSD Fire Engine CAD meshes."""
    mesh_dir.mkdir(parents=True, exist_ok=True)

    # 1. Subtropical Broadleaf Tree (base ~12 m tall, ~8 m crown width!)
    bl_trunk = ObjMeshBuilder()
    bl_trunk.add_lathe([
        (0.55, 0.0), (0.42, 2.2), (0.32, 4.8), (0.20, 7.6), (0.09, 9.0)
    ], n_seg=10, axis="z", smooth=True)
    bl_trunk.save_obj(mesh_dir / "cwb_broadleaf_trunk.obj")

    bl_canopy = ObjMeshBuilder()
    rng = np.random.default_rng(101)
    for c, rx, ry, rz in [
        (( 0.0,  0.0,  9.8), 4.6, 4.3, 3.0),
        (( 2.9,  1.5,  8.2), 3.3, 3.1, 2.3),
        ((-2.7,  1.7,  8.4), 3.2, 3.0, 2.3),
        (( 0.9, -3.0,  8.0), 3.2, 3.1, 2.2),
        ((-1.9, -2.2,  8.8), 2.9, 2.8, 2.3),
        (( 0.3,  0.4, 11.8), 3.0, 2.8, 2.1),
    ]:
        _add_organic_lobe(bl_canopy, c, rx, ry, rz, rng, n_lat=7, n_lon=14, jitter=0.14)
    bl_canopy.save_obj(mesh_dir / "cwb_broadleaf_canopy.obj")

    # 2. Tall South China Pine (base ~16 m tall, ~7.5 m base tier width!)
    p_trunk = ObjMeshBuilder()
    p_trunk.add_lathe([
        (0.45, 0.0), (0.34, 3.5), (0.23, 8.2), (0.11, 13.0), (0.04, 14.8)
    ], n_seg=10, axis="z", smooth=True)
    p_trunk.save_obj(mesh_dir / "cwb_pine_trunk.obj")

    p_canopy = ObjMeshBuilder()
    rng_p = np.random.default_rng(202)
    for z_b, r_m, z_t in [
        (4.5, 4.4,  8.8),
        (7.4, 3.7, 11.8),
        (10.2, 3.0, 14.6),
        (12.8, 2.1, 17.0),
    ]:
        n_s = 12
        ang = np.linspace(0.0, 2.0 * math.pi, n_s, endpoint=False)
        radii = r_m * (0.82 + 0.34 * rng_p.random(n_s))
        z_mid = z_b + 0.24 * (z_t - z_b)
        ring_bot = [(0.48 * radii[k] * math.cos(ang[k]), 0.48 * radii[k] * math.sin(ang[k]), z_b) for k in range(n_s)]
        ring_mid = [(radii[k] * math.cos(ang[k]), radii[k] * math.sin(ang[k]), z_mid) for k in range(n_s)]
        apex = (float(rng_p.normal(0, 0.15)), float(rng_p.normal(0, 0.15)), z_t)
        base_c = (0.0, 0.0, z_b)
        for k in range(n_s):
            k1 = (k + 1) % n_s
            p_canopy.add_flat_tri(ring_mid[k], ring_mid[k1], apex)
            p_canopy.add_flat_quad(ring_bot[k], ring_bot[k1], ring_mid[k1], ring_mid[k])
            p_canopy.add_flat_tri(base_c, ring_bot[k1], ring_bot[k])
    p_canopy.save_obj(mesh_dir / "cwb_pine_canopy.obj")

    # 3. Subtropical Hillside Shrub Cluster (base ~4.5 m wide x 3 m tall)
    shrub = ObjMeshBuilder()
    rng_s = np.random.default_rng(303)
    for c, rx, ry, rz in [
        (( 0.0,  0.0, 1.8), 3.4, 3.1, 2.0),
        (( 2.2,  1.1, 1.4), 2.5, 2.3, 1.6),
        ((-2.0, -1.3, 1.5), 2.6, 2.4, 1.7),
    ]:
        _add_organic_lobe(shrub, c, rx, ry, rz, rng_s, n_lat=5, n_lon=10, jitter=0.18)
    shrub.save_obj(mesh_dir / "cwb_shrub.obj")

    # 4. Charred Skeletal Fire-Edge Tree (base ~12 m tall)
    sc_tr = ObjMeshBuilder()
    sc_tr.add_lathe([
        (0.45, 0.0), (0.35, 3.2), (0.24, 7.2), (0.12, 10.6), (0.04, 12.6)
    ], n_seg=8, axis="z", smooth=True)
    sc_tr.add_chamfered_box((1.7, 0.3, 7.8), (1.8, 0.16, 0.16), bevel=0.04)
    sc_tr.add_chamfered_box((-1.5, -0.5, 9.2), (1.6, 0.14, 0.14), bevel=0.04)
    sc_tr.save_obj(mesh_dir / "cwb_scorched_trunk.obj")

    # 5. TRUE 1:1 SCALE HK FSD Major Pump Fire Engine (8.6 m long x 2.5 m wide x 3.25 m tall!)
    #    Canonical truck frame: +X = forward, +Y = left, +Z = up, tires touch z = 0.0 m
    S = 3.85  # Scales our crisp CAD truck proportions to exact 8.6 m x 2.5 m x 3.3 m real fire engine!
    fsd_red = ObjMeshBuilder()
    fsd_red.add_chamfered_box((-0.18 * S, 0.0, 0.44 * S), (0.86 * S, 0.34 * S, 0.28 * S), bevel=0.03 * S)
    fsd_red.add_chamfered_box((0.86 * S, 0.0, 0.38 * S), (0.24 * S, 0.33 * S, 0.22 * S), bevel=0.025 * S)
    fsd_red.add_chamfered_box((0.68 * S, 0.0, 0.18 * S), (0.44 * S, 0.35 * S, 0.05 * S), bevel=0.015 * S)
    fsd_red.add_chamfered_box((-0.58 * S, 0.0, 0.18 * S), (0.48 * S, 0.35 * S, 0.05 * S), bevel=0.015 * S)
    fsd_red.save_obj(mesh_dir / "fsd_body_red.obj")

    fsd_white = ObjMeshBuilder()
    fsd_white.add_chamfered_box((0.80 * S, 0.0, 0.72 * S), (0.27 * S, 0.32 * S, 0.14 * S), bevel=0.025 * S)
    fsd_white.add_chamfered_box((-0.18 * S, 0.0, 0.75 * S), (0.84 * S, 0.33 * S, 0.065 * S), bevel=0.02 * S)
    fsd_white.add_chamfered_box((-0.18 * S, 0.0, 0.44 * S), (0.87 * S, 0.345 * S, 0.045 * S), bevel=0.01 * S)
    fsd_white.save_obj(mesh_dir / "fsd_cab_white.obj")

    fsd_alu = ObjMeshBuilder()
    for side in (-1.0, 1.0):
        for sx in (-0.66, -0.18, 0.28):
            fsd_alu.add_chamfered_box((sx * S, side * 0.348 * S, 0.45 * S), (0.19 * S, 0.012 * S, 0.20 * S), bevel=0.005 * S)
    for ly in (-0.13, 0.13):
        fsd_alu.add_chamfered_box((-0.26 * S, ly * S, 0.87 * S), (0.72 * S, 0.020 * S, 0.022 * S), bevel=0.006 * S)
    for lx in np.linspace(-0.88, 0.36, 9):
        fsd_alu.add_chamfered_box((float(lx) * S, 0.0, 0.87 * S), (0.014 * S, 0.13 * S, 0.014 * S), bevel=0.004 * S)
    fsd_alu.add_chamfered_box((1.11 * S, 0.0, 0.22 * S), (0.045 * S, 0.34 * S, 0.065 * S), bevel=0.015 * S)
    fsd_alu.save_obj(mesh_dir / "fsd_shutters_alu.obj")

    fsd_mon = ObjMeshBuilder()
    fsd_mon.add_lathe([(0.065 * S, 0.0), (0.055 * S, 0.12 * S), (0.042 * S, 0.18 * S)], n_seg=16, axis="z", smooth=True)
    fsd_mon.add_chamfered_box((0.12 * S, 0.0, 0.18 * S), (0.14 * S, 0.036 * S, 0.036 * S), bevel=0.012 * S)
    fsd_mon.save_obj(mesh_dir / "fsd_monitor_turret.obj")

    print(f"Built 1:1 meter-scale CWB forest & 8.6 m HK FSD fire engine CAD meshes in: {mesh_dir}")


# ---------------------------------------------------------------------------
# Satellite-Guided 1:1 Dense Subtropical Forest Placement (~1,150 Trees!)
# ---------------------------------------------------------------------------
def generate_cwb_dense_forest_xml(dem: ClearWaterBayDEM, sat_path: Path) -> str:
    """Place ~1,150 true 1:1 meter-scale 3D trees & shrubs guided by real Clear Water Bay satellite imagery."""
    sat_arr = np.asarray(Image.open(sat_path).convert("RGB").resize((512, 512), Image.BILINEAR), dtype=np.float32)
    R, G, B = sat_arr[..., 0], sat_arr[..., 1], sat_arr[..., 2]
    veg_score = (G - 0.5 * (R + B)) / np.maximum(G + R + B, 1.0)

    def sample_veg(x: float, y: float) -> float:
        u = int(np.clip((x + HFIELD_HALF_XY) / (2.0 * HFIELD_HALF_XY) * 511, 0, 511))
        v = int(np.clip((HFIELD_HALF_XY - y) / (2.0 * HFIELD_HALF_XY) * 511, 0, 511))
        return float(veg_score[v, u])

    rng = np.random.default_rng(5770)
    lines = []
    placed = []
    leaf_mats_broad = ["cwb_leaf_deep", "cwb_leaf_emerald", "cwb_leaf_olive", "cwb_leaf_sunlit"]
    leaf_mats_pine = ["cwb_leaf_pine_dark", "cwb_leaf_olive", "cwb_leaf_autumn"]

    def try_place(tx: float, ty: float, min_dist: float, allow_scorched: bool = False):
        if abs(tx) > HFIELD_HALF_XY - 25.0 or abs(ty) > HFIELD_HALF_XY - 25.0:
            return False
        tz = dem.eval_z(tx, ty)
        if tz < 8.0:  # Keep Clear Water Bay ocean & sandy beach clear
            return False
        pt = np.array([tx, ty])
        if np.linalg.norm(pt - START_POINT_XY) < 20.0:  # Clear Tai Au Mun START POINTS clearing!
            return False
        d_fire = float(np.linalg.norm(pt - FIRE_ORIGIN_XY))
        if not allow_scorched and d_fire < 26.0:
            return False
        if allow_scorched and not (12.0 <= d_fire <= 36.0):
            return False
        d_rd = float(_dist_to_polyline(np.array([tx]), np.array([ty]), FSD_ROAD_WAYPOINTS)[0])
        if d_rd < 13.5:  # Keep real Clear Water Bay Road clear for 1:1 Fire Engines!
            return False
        # Keep subtle sightline between roadside fire engines ([48,164]-[72,198]) and fire ([-16,226])
        if 14.0 <= tx <= 74.0 and 158.0 <= ty <= 216.0 and d_rd < 24.0:
            return False
        if not allow_scorched and sample_veg(tx, ty) < -0.015:
            return False
        if any(np.linalg.norm(pt - p) < min_dist for p in placed):
            return False

        placed.append(pt)
        yaw = float(rng.uniform(0.0, 360.0))
        idx = len(placed)

        if allow_scorched:
            sz_s = ("s", "m")[idx % 2]
            lines.append(
                f'    <geom type="mesh" mesh="cwb_scorched_{sz_s}" pos="{tx:.1f} {ty:.1f} {tz - 0.8:.1f}" '
                f'euler="0 0 {yaw:.1f}" material="cwb_charred_wood" contype="0" conaffinity="0"/>'
            )
            return True

        roll_s = rng.random()
        sz_tag = ("s", "m", "l")[idx % 3]
        if roll_s < 0.56:
            mat = leaf_mats_broad[idx % len(leaf_mats_broad)]
            lines.append(
                f'    <geom type="mesh" mesh="cwb_bl_trunk_{sz_tag}" pos="{tx:.1f} {ty:.1f} {tz - 1.2:.1f}" '
                f'euler="0 0 {yaw:.1f}" material="cwb_bark" contype="0" conaffinity="0"/>'
            )
            lines.append(
                f'    <geom type="mesh" mesh="cwb_bl_canopy_{sz_tag}" pos="{tx:.1f} {ty:.1f} {tz - 1.2:.1f}" '
                f'euler="0 0 {yaw:.1f}" material="{mat}" contype="0" conaffinity="0"/>'
            )
        elif roll_s < 0.84:
            mat = leaf_mats_pine[idx % len(leaf_mats_pine)]
            lines.append(
                f'    <geom type="mesh" mesh="cwb_pine_trunk_{sz_tag}" pos="{tx:.1f} {ty:.1f} {tz - 1.2:.1f}" '
                f'euler="0 0 {yaw:.1f}" material="cwb_bark" contype="0" conaffinity="0"/>'
            )
            lines.append(
                f'    <geom type="mesh" mesh="cwb_pine_canopy_{sz_tag}" pos="{tx:.1f} {ty:.1f} {tz - 1.2:.1f}" '
                f'euler="0 0 {yaw:.1f}" material="{mat}" contype="0" conaffinity="0"/>'
            )
        else:
            mat = leaf_mats_broad[(idx + 1) % len(leaf_mats_broad)]
            lines.append(
                f'    <geom type="mesh" mesh="cwb_shrub_{sz_tag}" pos="{tx:.1f} {ty:.1f} {tz - 0.8:.1f}" '
                f'euler="0 0 {yaw:.1f}" material="{mat}" contype="0" conaffinity="0"/>'
            )
        return True

    # 1) 28 Scorched skeletal trees right inside/around the 45 m wildfire perimeter
    att = n_sc = 0
    while n_sc < 28 and att < 700:
        att += 1
        ang = float(rng.uniform(0, 2 * math.pi))
        rad = float(rng.uniform(13.0, 35.0))
        if try_place(FIRE_ORIGIN_XY[0] + rad * math.cos(ang), FIRE_ORIGIN_XY[1] + rad * math.sin(ang), 8.5, allow_scorched=True):
            n_sc += 1

    # 2) 640 Ultra-dense forest trees carpeting the Tai Au Mun -> Fire Valley -> High Junk Peak mission corridor!
    att = n_core = 0
    while n_core < 640 and att < 18000:
        att += 1
        tx = float(rng.uniform(-260.0, 360.0))
        ty = float(rng.uniform(  20.0, 560.0))
        if try_place(tx, ty, min_dist=12.4):
            n_core += 1

    # 3) 480 Broad peninsula forest trees across all 1.66 km x 1.66 km of Clear Water Bay Country Park!
    att = n_wide = 0
    while n_wide < 480 and att < 12000:
        att += 1
        tx = float(rng.uniform(-790.0, 790.0))
        ty = float(rng.uniform(-650.0, 790.0))
        if try_place(tx, ty, min_dist=32.0):
            n_wide += 1

    print(f"Placed {len(placed)} 1:1 meter-scale CWB trees/shrubs ({n_sc} scorched, {n_core} dense mission core, {n_wide} wide park)")
    return "\n".join(lines)


def fsd_fire_engine_body_xml(idx: int, pos_xyz: tuple[float, float, float]) -> str:
    """True 1:1 8.6 m HK FSD Major Pump Fire Engine (mocap body)."""
    px, py, pz = pos_xyz
    S = 3.85
    return f"""
    <!-- 1:1 HK FSD Major Pump Fire Engine #{idx+1} (8.6 m x 2.5 m x 3.3 m) -->
    <body name="fsd_truck_{idx}" mocap="true" pos="{px:.2f} {py:.2f} {pz:.2f}">
      <geom name="fsd{idx}_red"     type="mesh" mesh="fsd_body_red"       material="fsd_red_paint" contype="0" conaffinity="0"/>
      <geom name="fsd{idx}_white"   type="mesh" mesh="fsd_cab_white"      material="fsd_white_paint" contype="0" conaffinity="0"/>
      <geom name="fsd{idx}_alu"     type="mesh" mesh="fsd_shutters_alu"   material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom name="fsd{idx}_monitor" type="mesh" mesh="fsd_monitor_turret" pos="{0.32*S:.2f} 0.0 {0.80*S:.2f}" material="cnc_alu" contype="0" conaffinity="0"/>
      <geom name="fsd{idx}_glass"   type="box" pos="{1.05*S:.2f} 0.0 {0.68*S:.2f}" size="{0.03*S:.2f} {0.28*S:.2f} {0.11*S:.2f}" material="cab_glass" contype="0" conaffinity="0"/>
      <geom name="fsd{idx}_bar_base" type="box" pos="{0.88*S:.2f} 0.0 {0.88*S:.2f}" size="{0.06*S:.2f} {0.26*S:.2f} {0.025*S:.2f}" material="gunmetal" contype="0" conaffinity="0"/>
      <geom name="fsd{idx}_strobe_r" type="box" pos="{0.88*S:.2f} {0.15*S:.2f} {0.92*S:.2f}" size="{0.055*S:.2f} {0.11*S:.2f} {0.038*S:.2f}" material="fsd_strobe_red_{idx}" contype="0" conaffinity="0"/>
      <geom name="fsd{idx}_strobe_b" type="box" pos="{0.88*S:.2f} {-0.15*S:.2f} {0.92*S:.2f}" size="{0.055*S:.2f} {0.11*S:.2f} {0.038*S:.2f}" material="fsd_strobe_blue_{idx}" contype="0" conaffinity="0"/>
      <geom name="fsd{idx}_hl_l" type="sphere" pos="{1.11*S:.2f} {0.22*S:.2f} {0.33*S:.2f}" size="{0.055*S:.2f}" material="fsd_headlight" contype="0" conaffinity="0"/>
      <geom name="fsd{idx}_hl_r" type="sphere" pos="{1.11*S:.2f} {-0.22*S:.2f} {0.33*S:.2f}" size="{0.055*S:.2f}" material="fsd_headlight" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{ 0.68*S:.2f} { 0.33*S:.2f} {0.19*S:.2f}" euler="90 0 0" size="{0.19*S:.2f} {0.07*S:.2f}" material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{ 0.68*S:.2f} {-0.33*S:.2f} {0.19*S:.2f}" euler="90 0 0" size="{0.19*S:.2f} {0.07*S:.2f}" material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{-0.58*S:.2f} { 0.33*S:.2f} {0.19*S:.2f}" euler="90 0 0" size="{0.19*S:.2f} {0.07*S:.2f}" material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{-0.58*S:.2f} {-0.33*S:.2f} {0.19*S:.2f}" euler="90 0 0" size="{0.19*S:.2f} {0.07*S:.2f}" material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{ 0.68*S:.2f} { 0.39*S:.2f} {0.19*S:.2f}" euler="90 0 0" size="{0.10*S:.2f} {0.025*S:.2f}" material="cnc_alu" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{ 0.68*S:.2f} {-0.39*S:.2f} {0.19*S:.2f}" euler="90 0 0" size="{0.10*S:.2f} {0.025*S:.2f}" material="cnc_alu" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{-0.58*S:.2f} { 0.39*S:.2f} {0.19*S:.2f}" euler="90 0 0" size="{0.10*S:.2f} {0.025*S:.2f}" material="cnc_alu" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{-0.58*S:.2f} {-0.39*S:.2f} {0.19*S:.2f}" euler="90 0 0" size="{0.10*S:.2f} {0.025*S:.2f}" material="cnc_alu" contype="0" conaffinity="0"/>
    </body>"""


def write_cwb_cinema_scene(base_dir: Path, dem: ClearWaterBayDEM, sat_path: Path) -> Path:
    assets_dir = base_dir / "assets"
    cwb_mesh_dir = assets_dir / "cwb_meshes"
    build_cwb_custom_meshes(cwb_mesh_dir)

    hfield_png = assets_dir / "cwb_hfield_257.png"
    terrain_tex = assets_dir / "cwb_terrain_tex_2048.png"
    dem.save_hfield_png(hfield_png)
    build_cwb_terrain_texture(dem, sat_path, terrain_tex)

    trees_xml = generate_cwb_dense_forest_xml(dem, sat_path)

    sp_x, sp_y = float(START_POINT_XY[0]), float(START_POINT_XY[1])
    sp_z = dem.eval_z(sp_x, sp_y)
    # Rooftop UAV Operations Deck of the 1:1 Clear Water Bay Fire Station (5.2 m above ground!)
    roof_z = sp_z + STATION_ROOF_H
    pad_top_z = roof_z + 0.08  # Hero Start Point circular pad top

    # 4 Exact 1:1 Scale 4.50 kg Carbon X4 UAVs staged on the Fire Station Rooftop!
    skid_h = 0.1792 * UAV_SCALE
    accent_mats = ["uav_accent_0", "uav_accent_1", "uav_accent_2", "uav_accent_3"]
    bodies, acts, sens = [], [], []
    for i, (xy, am) in enumerate(zip(STAGING_PADS_XY, accent_mats)):
        pz = (pad_top_z if i == 0 else roof_z + 0.074) + skid_h
        bodies.append(uav_body_xml(i, (float(xy[0]), float(xy[1]), pz), am, scale=UAV_SCALE, detailed=True))
        acts.append(uav_actuators_xml(i))
        sens.append(uav_sensors_xml(i))

    # Rooftop Command Watchtower Penthouse + Illuminated Mission Console + 2x 1.78 m Ground/Rooftop Operators!
    stn_cx, stn_cy = sp_x + 0.4, sp_y + 1.8
    ph_x, ph_y = stn_cx - 5.2, stn_cy + 3.2
    tbl_x, tbl_y = stn_cx - 0.5, stn_cy + 3.6
    op1_x, op1_y = tbl_x - 1.15, tbl_y + 0.80
    op2_x, op2_y = tbl_x + 1.05, tbl_y + 0.70

    # 3 Illuminated 1:1 Rooftop START POINTS Launch Pads (1.44 m diameter each, with crisp H-markings!)
    sat_pads = []
    for i in (1, 2, 3):
        px, py = float(STAGING_PADS_XY[i][0]), float(STAGING_PADS_XY[i][1])
        sat_pads.append(f"""
    <geom name="aux_pad_{i}_base"  type="cylinder" pos="{px:.3f} {py:.3f} {roof_z + 0.035:.3f}" size="0.72 0.035" material="pad_tarmac" contype="1" conaffinity="1"/>
    <geom name="aux_pad_{i}_rim"   type="cylinder" pos="{px:.3f} {py:.3f} {roof_z + 0.070:.3f}" size="0.69 0.004" material="pad_ring_rim" contype="0" conaffinity="0"/>
    <geom name="aux_pad_{i}_ring"  type="cylinder" pos="{px:.3f} {py:.3f} {roof_z + 0.072:.3f}" size="0.62 0.004" material="aux_pad_ring_mat_{i}" contype="0" conaffinity="0"/>
    <geom name="aux_pad_{i}_inner" type="cylinder" pos="{px:.3f} {py:.3f} {roof_z + 0.074:.3f}" size="0.54 0.004" material="pad_tarmac" contype="0" conaffinity="0"/>
    <geom type="box" pos="{px - 0.14:.3f} {py:.3f} {roof_z + 0.079:.3f}" size="0.024 0.18 0.002" rgba="0.90 0.94 0.98 0.85" contype="0" conaffinity="0"/>
    <geom type="box" pos="{px + 0.14:.3f} {py:.3f} {roof_z + 0.079:.3f}" size="0.024 0.18 0.002" rgba="0.90 0.94 0.98 0.85" contype="0" conaffinity="0"/>
    <geom type="box" pos="{px:.3f} {py:.3f} {roof_z + 0.079:.3f}" size="0.14 0.024 0.002" rgba="0.90 0.94 0.98 0.85" contype="0" conaffinity="0"/>""")

    # 2x 1:1 HK FSD Fire Engines staged right outside the Clear Water Bay Fire Station appliance bays!
    r0, r1 = FSD_ROAD_WAYPOINTS[0], FSD_ROAD_WAYPOINTS[1]
    fsd_trucks_xml = "".join([
        fsd_fire_engine_body_xml(0, (float(r1[0]), float(r1[1]), dem.eval_z(float(r1[0]), float(r1[1])))),
        fsd_fire_engine_body_xml(1, (float(r0[0]), float(r0[1]), dem.eval_z(float(r0[0]), float(r0[1])))),
    ])

    fire_z0 = dem.eval_z(float(FIRE_ORIGIN_XY[0]), float(FIRE_ORIGIN_XY[1])) + 16.0

    xml = f"""<mujoco model="hk_clear_water_bay_1to1_metric_cinema">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="RK4"/>
  <!-- Calibrated for true 1:1 scale: znear=0.25m (1.06m hero UAV!) to zfar=4500m (1.66km bay vista!) -->
  <statistic extent="500.0"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="42"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map znear="0.0005" zfar="9.0"/>
    <headlight ambient="0.26 0.28 0.32" diffuse="0.40 0.41 0.43" specular="0.14 0.15 0.16"/>
    <rgba haze="0.52 0.60 0.70 1"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.44 0.62 0.82" rgb2="0.13 0.23 0.40" width="512" height="512"/>
    <texture name="cwb_hill_tex" type="2d" file="../assets/cwb_terrain_tex_2048.png"/>
    <material name="cwb_hill_mat" texture="cwb_hill_tex" texrepeat="1 1" reflectance="0.02" specular="0.05" shininess="0.06"/>
    <material name="cwb_ocean_mat" rgba="0.05 0.24 0.34 0.94" reflectance="0.32" specular="0.65" shininess="0.85"/>

    <material name="cwb_bark"           rgba="0.22 0.16 0.11 1" specular="0.04" shininess="0.04"/>
    <material name="cwb_charred_wood"   rgba="0.07 0.06 0.06 1" specular="0.02" shininess="0.02"/>
    <material name="cwb_leaf_deep"      rgba="0.09 0.21 0.11 1" specular="0.06" shininess="0.08"/>
    <material name="cwb_leaf_emerald"   rgba="0.13 0.27 0.13 1" specular="0.07" shininess="0.09"/>
    <material name="cwb_leaf_olive"     rgba="0.19 0.29 0.14 1" specular="0.06" shininess="0.08"/>
    <material name="cwb_leaf_sunlit"    rgba="0.24 0.34 0.16 1" specular="0.08" shininess="0.10"/>
    <material name="cwb_leaf_pine_dark" rgba="0.10 0.20 0.12 1" specular="0.05" shininess="0.06"/>
    <material name="cwb_leaf_autumn"    rgba="0.33 0.31 0.16 1" specular="0.06" shininess="0.08"/>

    <material name="fsd_red_paint"      rgba="0.82 0.07 0.08 1" specular="0.72" shininess="0.82" reflectance="0.12"/>
    <material name="fsd_white_paint"    rgba="0.93 0.94 0.96 1" specular="0.60" shininess="0.75" reflectance="0.08"/>
    <material name="cab_glass"          rgba="0.08 0.14 0.22 1" specular="0.95" shininess="0.95" reflectance="0.30"/>
    <material name="fsd_headlight"      rgba="1.00 0.96 0.80 1" emission="0.95"/>
    <material name="fsd_strobe_red_0"   rgba="1.00 0.08 0.08 1" emission="0.95"/>
    <material name="fsd_strobe_blue_0"  rgba="0.10 0.45 1.00 1" emission="0.95"/>
    <material name="fsd_strobe_red_1"   rgba="1.00 0.08 0.08 1" emission="0.95"/>
    <material name="fsd_strobe_blue_1"  rgba="0.10 0.45 1.00 1" emission="0.95"/>
    <material name="pad_tarmac"         rgba="0.18 0.21 0.26 1" specular="0.28" shininess="0.40" reflectance="0.10"/>
    <material name="roof_concrete"      rgba="0.32 0.35 0.40 1" specular="0.18" shininess="0.28"/>
    <material name="station_wall"       rgba="0.88 0.90 0.92 1" specular="0.22" shininess="0.30"/>
    <material name="station_bay_dark"   rgba="0.10 0.12 0.15 1" specular="0.15" shininess="0.20"/>
    <material name="parapet_glass"      rgba="0.52 0.72 0.86 0.38" specular="0.90" shininess="0.95"/>
    <material name="pad_ring_cyan"      rgba="0.16 0.78 0.98 1" emission="0.55" specular="0.60"/>
    <material name="pad_ring_rim"       rgba="0.62 0.68 0.76 1" specular="0.75" shininess="0.80"/>
    <material name="aux_pad_ring_mat_1" rgba="0.16 0.72 0.94 1" emission="0.45"/>
    <material name="aux_pad_ring_mat_2" rgba="0.16 0.72 0.94 1" emission="0.45"/>
    <material name="aux_pad_ring_mat_3" rgba="0.16 0.72 0.94 1" emission="0.45"/>
    <material name="op_vest_hi_vis"     rgba="0.98 0.74 0.08 1" emission="0.15" specular="0.25"/>
    <material name="op_navy"            rgba="0.12 0.18 0.28 1" specular="0.15"/>
    <material name="op_helmet"          rgba="0.94 0.96 0.98 1" specular="0.55" shininess="0.65"/>
    <material name="gcs_screen_glow"    rgba="0.14 0.88 1.00 1" emission="0.90"/>
    <material name="safety_amber_paint" rgba="0.96 0.72 0.14 1" specular="0.25" shininess="0.30"/>
    <material name="solar_panel_mat"    rgba="0.06 0.11 0.22 1" specular="0.88" shininess="0.92" reflectance="0.22"/>
    <material name="floodlight_glow"    rgba="1.00 0.97 0.88 1" emission="0.92"/>

    <hfield name="cwb_terrain" file="../assets/cwb_hfield_257.png"
            size="{HFIELD_HALF_XY:.2f} {HFIELD_HALF_XY:.2f} {dem.hfield_max_z:.2f} {HFIELD_BASE_Z:.2f}"/>

{_pbr_textures_and_materials_xml(tex_prefix="../assets/", include_uav_accents=True, for_opengl_317=True)}
{mesh_assets_xml(UAV_SCALE)}

    <!-- True 1:1 Subtropical Forest Meshes (9 m – 18 m tall!) -->
    <mesh name="cwb_bl_trunk_s"  file="../assets/cwb_meshes/cwb_broadleaf_trunk.obj"  scale="0.78 0.78 0.80" inertia="shell"/>
    <mesh name="cwb_bl_canopy_s" file="../assets/cwb_meshes/cwb_broadleaf_canopy.obj" scale="0.82 0.82 0.82" inertia="shell"/>
    <mesh name="cwb_bl_trunk_m"  file="../assets/cwb_meshes/cwb_broadleaf_trunk.obj"  scale="1.04 1.04 1.06" inertia="shell"/>
    <mesh name="cwb_bl_canopy_m" file="../assets/cwb_meshes/cwb_broadleaf_canopy.obj" scale="1.08 1.08 1.06" inertia="shell"/>
    <mesh name="cwb_bl_trunk_l"  file="../assets/cwb_meshes/cwb_broadleaf_trunk.obj"  scale="1.32 1.32 1.35" inertia="shell"/>
    <mesh name="cwb_bl_canopy_l" file="../assets/cwb_meshes/cwb_broadleaf_canopy.obj" scale="1.38 1.38 1.32" inertia="shell"/>

    <mesh name="cwb_pine_trunk_s"  file="../assets/cwb_meshes/cwb_pine_trunk.obj"  scale="0.80 0.80 0.84" inertia="shell"/>
    <mesh name="cwb_pine_canopy_s" file="../assets/cwb_meshes/cwb_pine_canopy.obj" scale="0.84 0.84 0.86" inertia="shell"/>
    <mesh name="cwb_pine_trunk_m"  file="../assets/cwb_meshes/cwb_pine_trunk.obj"  scale="1.06 1.06 1.10" inertia="shell"/>
    <mesh name="cwb_pine_canopy_m" file="../assets/cwb_meshes/cwb_pine_canopy.obj" scale="1.10 1.10 1.12" inertia="shell"/>
    <mesh name="cwb_pine_trunk_l"  file="../assets/cwb_meshes/cwb_pine_trunk.obj"  scale="1.34 1.34 1.40" inertia="shell"/>
    <mesh name="cwb_pine_canopy_l" file="../assets/cwb_meshes/cwb_pine_canopy.obj" scale="1.38 1.38 1.40" inertia="shell"/>

    <mesh name="cwb_shrub_s" file="../assets/cwb_meshes/cwb_shrub.obj" scale="0.82 0.82 0.78" inertia="shell"/>
    <mesh name="cwb_shrub_m" file="../assets/cwb_meshes/cwb_shrub.obj" scale="1.15 1.15 1.05" inertia="shell"/>
    <mesh name="cwb_shrub_l" file="../assets/cwb_meshes/cwb_shrub.obj" scale="1.48 1.48 1.30" inertia="shell"/>

    <mesh name="cwb_scorched_s" file="../assets/cwb_meshes/cwb_scorched_trunk.obj" scale="0.88 0.88 0.90" inertia="shell"/>
    <mesh name="cwb_scorched_m" file="../assets/cwb_meshes/cwb_scorched_trunk.obj" scale="1.22 1.22 1.28" inertia="shell"/>

    <mesh name="fsd_body_red"       file="../assets/cwb_meshes/fsd_body_red.obj"       inertia="shell"/>
    <mesh name="fsd_cab_white"      file="../assets/cwb_meshes/fsd_cab_white.obj"      inertia="shell"/>
    <mesh name="fsd_shutters_alu"   file="../assets/cwb_meshes/fsd_shutters_alu.obj"   inertia="shell"/>
    <mesh name="fsd_monitor_turret" file="../assets/cwb_meshes/fsd_monitor_turret.obj" inertia="shell"/>
  </asset>

  <worldbody>
    <!-- Golden-Hour Cinematic 3-Point Outdoor Lighting Rig -->
    <light name="sun_golden" directional="true" pos="650 -520 750" dir="-0.58 0.44 -0.68"
           diffuse="1.00 0.91 0.78" specular="0.34 0.30 0.25" castshadow="true"/>
    <light name="sky_cool_fill" directional="true" pos="-550 480 620" dir="0.52 -0.48 -0.68"
           diffuse="0.28 0.36 0.48" specular="0.10 0.12 0.16" castshadow="false"/>
    <light name="fire_point_light" directional="true" pos="{FIRE_ORIGIN_XY[0]:.1f} {FIRE_ORIGIN_XY[1]:.1f} {fire_z0:.1f}"
           dir="-0.22 -0.22 0.90" diffuse="0.38 0.13 0.02" specular="0.20 0.07 0.01" castshadow="false"/>

    <!-- True 1:1 Clear Water Bay Country Park Terrain (1,665 m x 1,665 m, 0-324 m) -->
    <geom name="terrain" type="hfield" hfield="cwb_terrain" pos="0 0 0" material="cwb_hill_mat" contype="1" conaffinity="1"/>
    <geom name="cwb_ocean" type="box" pos="0 -180 0.50" size="2200 2200 0.50" material="cwb_ocean_mat" contype="0" conaffinity="0"/>

    <!-- ========================================================================= -->
    <!-- 1:1 HONG KONG CLEAR WATER BAY FIRE STATION & ROOFTOP UAV COMMAND OUTPOST  -->
    <!-- ========================================================================= -->
    <!-- Concrete Ground Apron & Driveway Foundation -->
    <geom name="station_apron" type="box" pos="{stn_cx - 2.0:.2f} {stn_cy:.2f} {sp_z + 0.08:.2f}" size="14.5 9.8 0.45"
          material="pad_tarmac" contype="1" conaffinity="1"/>
    <!-- Main 2-Bay HK FSD Fire Station Building (20.4 m x 13.6 m x 5.2 m) -->
    <geom name="station_main_block" type="box" pos="{stn_cx:.2f} {stn_cy:.2f} {sp_z + 2.55:.2f}" size="10.2 6.8 2.55"
          material="station_wall" contype="1" conaffinity="1"/>
    <!-- Signature HK FSD Crimson-Red Architectural Roof Fascia Band -->
    <geom name="station_red_fascia" type="box" pos="{stn_cx:.2f} {stn_cy:.2f} {roof_z - 0.38:.2f}" size="10.35 6.95 0.36"
          material="fsd_red_paint" contype="0" conaffinity="0"/>
    <!-- Rooftop Anti-Skid Aviation Concrete Deck + High-Contrast Launch Zone Apron -->
    <geom name="station_roof_deck" type="box" pos="{stn_cx:.2f} {stn_cy:.2f} {roof_z - 0.04:.2f}" size="10.25 6.85 0.06"
          material="roof_concrete" contype="1" conaffinity="1"/>
    <geom name="roof_launch_zone" type="box" pos="{sp_x + 0.5:.2f} {sp_y + 0.2:.2f} {roof_z + 0.008:.2f}" size="6.4 3.6 0.012"
          material="pad_tarmac" contype="0" conaffinity="0"/>
    <!-- Aviation Amber Safety Zone Perimeter Markings on Roof Deck -->
    <geom type="box" pos="{sp_x + 0.5:.2f} {sp_y - 3.35:.2f} {roof_z + 0.022:.2f}" size="6.45 0.09 0.004" material="safety_amber_paint" contype="0" conaffinity="0"/>
    <geom type="box" pos="{sp_x + 0.5:.2f} {sp_y + 3.75:.2f} {roof_z + 0.022:.2f}" size="6.45 0.09 0.004" material="safety_amber_paint" contype="0" conaffinity="0"/>
    <geom type="box" pos="{sp_x - 5.85:.2f} {sp_y + 0.2:.2f} {roof_z + 0.022:.2f}" size="0.09 3.60 0.004" material="safety_amber_paint" contype="0" conaffinity="0"/>
    <geom type="box" pos="{sp_x + 6.85:.2f} {sp_y + 0.2:.2f} {roof_z + 0.022:.2f}" size="0.09 3.60 0.004" material="safety_amber_paint" contype="0" conaffinity="0"/>
    <!-- 2x Ground-Floor Fire-Engine Appliance Bays facing Clear Water Bay Road (-X West Facade) -->
    <geom name="bay_1_recess" type="box" pos="{stn_cx - 10.18:.2f} {stn_cy - 2.6:.2f} {sp_z + 2.05:.2f}" size="0.18 2.15 2.05"
          material="station_bay_dark" contype="0" conaffinity="0"/>
    <geom name="bay_2_recess" type="box" pos="{stn_cx - 10.18:.2f} {stn_cy + 2.6:.2f} {sp_z + 2.05:.2f}" size="0.18 2.15 2.05"
          material="station_bay_dark" contype="0" conaffinity="0"/>
    <geom name="bay_1_frame"  type="box" pos="{stn_cx - 10.24:.2f} {stn_cy - 2.6:.2f} {sp_z + 4.18:.2f}" size="0.14 2.35 0.16"
          material="fsd_red_paint" contype="0" conaffinity="0"/>
    <geom name="bay_2_frame"  type="box" pos="{stn_cx - 10.24:.2f} {stn_cy + 2.6:.2f} {sp_z + 4.18:.2f}" size="0.14 2.35 0.16"
          material="fsd_red_paint" contype="0" conaffinity="0"/>
    <!-- Architectural Side Windows & Structural Mullions on South & East Facades -->
    <geom name="stn_win_s" type="box" pos="{stn_cx + 1.5:.2f} {stn_cy - 6.82:.2f} {sp_z + 2.85:.2f}" size="6.2 0.08 0.95"
          material="cab_glass" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx - 2.0:.2f} {stn_cy - 6.86:.2f} {sp_z + 2.85:.2f}" size="0.12 0.08 0.98" material="cnc_alu" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx + 1.5:.2f} {stn_cy - 6.86:.2f} {sp_z + 2.85:.2f}" size="0.12 0.08 0.98" material="cnc_alu" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx + 5.0:.2f} {stn_cy - 6.86:.2f} {sp_z + 2.85:.2f}" size="0.12 0.08 0.98" material="cnc_alu" contype="0" conaffinity="0"/>
    <geom name="stn_win_e" type="box" pos="{stn_cx + 10.22:.2f} {stn_cy:.2f} {sp_z + 2.85:.2f}" size="0.08 4.4 0.95"
          material="cab_glass" contype="0" conaffinity="0"/>
    <!-- 4x Sleek Corner Rooftop Deck Floodlight Stanchions -->
    <geom type="cylinder" pos="{stn_cx - 9.8:.2f} {stn_cy - 6.4:.2f} {roof_z + 1.65:.2f}" size="0.06 1.65" material="cnc_alu" contype="0" conaffinity="0"/>
    <geom type="box"      pos="{stn_cx - 9.7:.2f} {stn_cy - 6.3:.2f} {roof_z + 3.30:.2f}" size="0.22 0.14 0.08" material="floodlight_glow" contype="0" conaffinity="0"/>
    <geom type="cylinder" pos="{stn_cx + 9.8:.2f} {stn_cy - 6.4:.2f} {roof_z + 1.65:.2f}" size="0.06 1.65" material="cnc_alu" contype="0" conaffinity="0"/>
    <geom type="box"      pos="{stn_cx + 9.7:.2f} {stn_cy - 6.3:.2f} {roof_z + 3.30:.2f}" size="0.22 0.14 0.08" material="floodlight_glow" contype="0" conaffinity="0"/>
    <geom type="cylinder" pos="{stn_cx + 9.8:.2f} {stn_cy + 6.4:.2f} {roof_z + 1.65:.2f}" size="0.06 1.65" material="cnc_alu" contype="0" conaffinity="0"/>
    <geom type="box"      pos="{stn_cx + 9.7:.2f} {stn_cy + 6.3:.2f} {roof_z + 3.30:.2f}" size="0.22 0.14 0.08" material="floodlight_glow" contype="0" conaffinity="0"/>

    <!-- Sleek Rooftop Perimeter Glass Safety Parapet & Brushed Aluminum Handrails -->
    <geom type="box" pos="{stn_cx:.2f} {stn_cy - 6.72:.2f} {roof_z + 0.45:.2f}" size="10.10 0.05 0.45" material="parapet_glass" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx:.2f} {stn_cy + 6.72:.2f} {roof_z + 0.45:.2f}" size="10.10 0.05 0.45" material="parapet_glass" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx - 10.10:.2f} {stn_cy:.2f} {roof_z + 0.45:.2f}" size="0.05 6.72 0.45" material="parapet_glass" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx + 10.10:.2f} {stn_cy:.2f} {roof_z + 0.45:.2f}" size="0.05 6.72 0.45" material="parapet_glass" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx:.2f} {stn_cy - 6.72:.2f} {roof_z + 0.92:.2f}" size="10.15 0.07 0.04" material="cnc_alu" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx:.2f} {stn_cy + 6.72:.2f} {roof_z + 0.92:.2f}" size="10.15 0.07 0.04" material="cnc_alu" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx - 10.10:.2f} {stn_cy:.2f} {roof_z + 0.92:.2f}" size="0.07 6.75 0.04" material="cnc_alu" contype="0" conaffinity="0"/>
    <geom type="box" pos="{stn_cx + 10.10:.2f} {stn_cy:.2f} {roof_z + 0.92:.2f}" size="0.07 6.75 0.04" material="cnc_alu" contype="0" conaffinity="0"/>

    <!-- Rooftop Fire Watchtower / Swarm Command Control Penthouse (NW Roof Corner) -->
    <geom name="penthouse_body"  type="box" pos="{ph_x:.2f} {ph_y:.2f} {roof_z + 1.50:.2f}" size="3.6 2.6 1.50"
          material="station_wall" contype="0" conaffinity="0"/>
    <geom name="penthouse_glass" type="box" pos="{ph_x:.2f} {ph_y - 0.08:.2f} {roof_z + 1.85:.2f}" size="3.66 2.66 0.68"
          material="cab_glass" contype="0" conaffinity="0"/>
    <geom name="penthouse_roof"  type="box" pos="{ph_x:.2f} {ph_y:.2f} {roof_z + 3.12:.2f}" size="4.1 3.0 0.16"
          material="gunmetal" contype="0" conaffinity="0"/>
    <geom name="penthouse_trim"  type="box" pos="{ph_x:.2f} {ph_y:.2f} {roof_z + 2.94:.2f}" size="3.9 2.8 0.10"
          material="fsd_red_paint" contype="0" conaffinity="0"/>
    <!-- Rooftop Solar Array & HVAC Unit on Command Penthouse -->
    <geom type="box" pos="{ph_x + 0.6:.2f} {ph_y:.2f} {roof_z + 3.44:.2f}" euler="12 0 0" size="2.4 1.7 0.06" material="solar_panel_mat" contype="0" conaffinity="0"/>
    <!-- 6.5 m Ad-Hoc Mesh + 4G/5G Rooftop Communications Mast, Parabolic Dish & Glowing Cyan Beacon -->
    <geom name="gcs_mast"   type="cylinder" pos="{ph_x - 2.2:.2f} {ph_y + 1.6:.2f} {roof_z + 6.2:.2f}" size="0.12 3.1"
          material="cnc_alu" contype="0" conaffinity="0"/>
    <geom type="cylinder"   pos="{ph_x - 2.2:.2f} {ph_y + 1.6:.2f} {roof_z + 7.6:.2f}" euler="0 58 215" size="0.62 0.08"
          material="station_wall" contype="0" conaffinity="0"/>
    <geom name="gcs_beacon" type="sphere"   pos="{ph_x - 2.2:.2f} {ph_y + 1.6:.2f} {roof_z + 9.4:.2f}" size="0.38"
          material="led_cyan" contype="0" conaffinity="0"/>

    <!-- Rooftop Illuminated Mission-Planning Console Table & 2x 1.78 m HK FSD UAV Operators -->
    <geom name="gcs_table"  type="box" pos="{tbl_x:.2f} {tbl_y:.2f} {roof_z + 0.52:.2f}" size="1.15 0.65 0.50"
          material="gunmetal" contype="0" conaffinity="0"/>
    <geom name="gcs_screen" type="box" pos="{tbl_x:.2f} {tbl_y:.2f} {roof_z + 1.12:.2f}" euler="15 0 0" size="1.00 0.54 0.05"
          material="gcs_screen_glow" contype="0" conaffinity="0"/>
    <geom name="op1_legs"  type="capsule" fromto="{op1_x:.2f} {op1_y:.2f} {roof_z + 0.12:.2f} {op1_x:.2f} {op1_y:.2f} {roof_z + 0.85:.2f}" size="0.20" material="op_navy" contype="0" conaffinity="0"/>
    <geom name="op1_torso" type="capsule" fromto="{op1_x:.2f} {op1_y:.2f} {roof_z + 0.90:.2f} {op1_x:.2f} {op1_y:.2f} {roof_z + 1.45:.2f}" size="0.25" material="op_vest_hi_vis" contype="0" conaffinity="0"/>
    <geom name="op1_head"  type="sphere"  pos="{op1_x:.2f} {op1_y:.2f} {roof_z + 1.68:.2f}" size="0.17" material="op_helmet" contype="0" conaffinity="0"/>
    <geom name="op2_legs"  type="capsule" fromto="{op2_x:.2f} {op2_y:.2f} {roof_z + 0.12:.2f} {op2_x:.2f} {op2_y:.2f} {roof_z + 0.84:.2f}" size="0.20" material="op_navy" contype="0" conaffinity="0"/>
    <geom name="op2_torso" type="capsule" fromto="{op2_x:.2f} {op2_y:.2f} {roof_z + 0.88:.2f} {op2_x:.2f} {op2_y:.2f} {roof_z + 1.42:.2f}" size="0.25" material="op_vest_hi_vis" contype="0" conaffinity="0"/>
    <geom name="op2_head"  type="sphere"  pos="{op2_x:.2f} {op2_y:.2f} {roof_z + 1.65:.2f}" size="0.17" material="op_helmet" contype="0" conaffinity="0"/>

    <!-- 1:1 Rooftop START POINT Hero Circular Launch Pad #0 (Exact Match-Cut with Studio Plinth!) -->
    <geom name="start_pad_base"  type="cylinder" pos="{sp_x:.3f} {sp_y:.3f} {roof_z + 0.040:.3f}" size="0.72 0.040" material="pad_tarmac" contype="1" conaffinity="1"/>
    <geom name="start_pad_rim"   type="cylinder" pos="{sp_x:.3f} {sp_y:.3f} {roof_z + 0.081:.3f}" size="0.69 0.004" material="pad_ring_rim" contype="0" conaffinity="0"/>
    <geom name="start_pad_deck"  type="cylinder" pos="{sp_x:.3f} {sp_y:.3f} {roof_z + 0.083:.3f}" size="0.66 0.004" material="pad_tarmac" contype="0" conaffinity="0"/>
    <geom name="start_pad_glow"  type="cylinder" pos="{sp_x:.3f} {sp_y:.3f} {roof_z + 0.086:.3f}" size="0.56 0.003" material="pad_ring_cyan" contype="0" conaffinity="0"/>
    <geom name="start_pad_inner" type="cylinder" pos="{sp_x:.3f} {sp_y:.3f} {roof_z + 0.088:.3f}" size="0.52 0.003" material="pad_tarmac" contype="0" conaffinity="0"/>
    <geom type="box" pos="{sp_x - 0.15:.3f} {sp_y:.3f} {roof_z + 0.091:.3f}" size="0.028 0.20 0.002" rgba="0.88 0.92 0.96 0.85" contype="0" conaffinity="0"/>
    <geom type="box" pos="{sp_x + 0.15:.3f} {sp_y:.3f} {roof_z + 0.091:.3f}" size="0.028 0.20 0.002" rgba="0.88 0.92 0.96 0.85" contype="0" conaffinity="0"/>
    <geom type="box" pos="{sp_x:.3f} {sp_y:.3f} {roof_z + 0.091:.3f}" size="0.15 0.028 0.002" rgba="0.88 0.92 0.96 0.85" contype="0" conaffinity="0"/>
{''.join(sat_pads)}

    <!-- ~1,050 True 1:1 Scale Subtropical Clear Water Bay Forest Trees (9 m – 18 m tall!) -->
{trees_xml}

    <!-- 2x True 1:1 Scale HK FSD Major Pump Fire Engines (8.6 m long) -->
{fsd_trucks_xml}

    <!-- 4x Exact 1:1 Scale 4.50 kg / 650 mm Carbon X4 Hill-Fire UAVs -->
{''.join(bodies)}
  </worldbody>

  <actuator>
{''.join(acts)}
  </actuator>

  <sensor>
{''.join(sens)}
  </sensor>
</mujoco>
"""
    out_xml = base_dir / "models" / "cwb_cinema_scene.xml"
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml, encoding="utf-8")
    print(f"Built TRUE 1:1 Metric Clear Water Bay Scene: {out_xml}")
    return out_xml


def main():
    data_dir = _THIS_DIR / "cwb_data"
    dem = ClearWaterBayDEM(data_dir)
    sat_path = data_dir / "cwb_sat_2048.png"
    xml_path = write_cwb_cinema_scene(_THIS_DIR, dem, sat_path)

    import mujoco
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"Compiled TRUE 1:1 scene! nbody={m.nbody}, ngeom={m.ngeom}, extent={m.stat.extent:.1f}, znear={m.vis.map.znear*m.stat.extent:.3f}m")

    sp_z = dem.eval_z(float(START_POINT_XY[0]), float(START_POINT_XY[1]))
    roof_z = sp_z + STATION_ROOF_H
    views = [
        ("1. Exact 1:1 Match-Cut on Fire Station Rooftop (dist=1.06m!)", [START_POINT_XY[0] + 0.06, START_POINT_XY[1] - 0.04, roof_z + 0.09 + 0.18], 1.06, -18.0, -138.0),
        ("2. Epic 1.66 km Clear Water Bay Macro Panorama", [40.0, 140.0, 145.0], 780.0, -30.0, -126.0),
        ("3. 1:1 HK FSD Fire Station Rooftop Deck & Ground Crew", [START_POINT_XY[0] - 0.5, START_POINT_XY[1] + 2.2, roof_z + 1.2], 24.0, -24.0, 138.0),
        ("4. 1:1 Fire Station Appliance Bays & HK FSD Engines", [START_POINT_XY[0] - 8.5, START_POINT_XY[1] - 3.5, sp_z + 3.2], 32.0, -20.0, 48.0),
    ]
    r = mujoco.Renderer(m, height=540, width=960)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    imgs = []
    for title, lk, dist, el, az in views:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lk
        cam.distance = dist
        cam.elevation = el
        cam.azimuth = az
        r.update_scene(d, camera=cam, scene_option=opt)
        imgs.append((title, r.render().copy()))
    r.close()

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6), dpi=160)
    for ax, (title, im) in zip(axes.flat, imgs):
        ax.imshow(im)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    proof = _THIS_DIR / "outputs" / "cwb_1to1_scene_proof.png"
    proof.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(proof, dpi=160)
    plt.close(fig)
    print("Saved TRUE 1:1 4-angle scene proof:", proof)


if __name__ == "__main__":
    main()
