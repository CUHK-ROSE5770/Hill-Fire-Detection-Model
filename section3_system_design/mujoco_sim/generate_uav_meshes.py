#!/usr/bin/env python3
"""
Procedural Aerospace-CAD Mesh Generator (.obj with explicit normals & UVs)
for the ROSE5770 Section 3 Industrial 4.50 kg / 650 mm Hill-Fire UAV.

Generates clean, outward-wound, multi-part Wavefront OBJ meshes under
`mujoco_sim/assets/meshes/` plus high-resolution PBR-ready procedural textures
(512x512 2x2 twill carbon fiber, brushed CNC aluminum, and gold-trace PCB):
  - Chamfered octagonal carbon-fiber fuselage decks with 4 flared X-arm root lugs
  - Sculpted twisted NACA-2412 carbon propeller blades (CCW & CW) + conforming tips
  - Vented multi-part BLDC motor bells, 12-pole notched copper stators, teardrop mounts
  - CNC split-collar folding arm clamps with knurled locking knobs
  - Contoured 40A ESC enclosures with 7-fin extruded aluminum heatsinks
  - Sculpted 2-axis EO/LWIR gimbal turret, curved CNC U-yoke, stepped optical barrels & lenses
  - Beveled Pixhawk/PX4 Cube enclosure + NVIDIA Jetson 11-fin heatsink & 7-blade axial fan
  - Lathe-revolved RTK-GNSS aerodynamic dome, rugged ribbed 6S LiPo pack, Mesh/4G/ADS-B pods
  - CNC T-skid landing gear elbow clamps & curved rubber shock feet
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Lightweight CAD Mesh Builder (Outward Winding + Flat/Smooth Normals + UVs)
# ---------------------------------------------------------------------------
class ObjMeshBuilder:
    """Accumulates triangles with explicit vertex normals (vn) and UVs (vt)."""

    def __init__(self):
        self.verts: list[tuple[float, float, float]] = []
        self.uvs: list[tuple[float, float]] = []
        self.norms: list[tuple[float, float, float]] = []
        self.faces: list[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = []

    def _add_v(self, p) -> int:
        self.verts.append((float(p[0]), float(p[1]), float(p[2])))
        return len(self.verts)

    def _add_uv(self, uv) -> int:
        self.uvs.append((float(uv[0]), float(uv[1])))
        return len(self.uvs)

    def _add_n(self, n) -> int:
        v = np.asarray(n, dtype=float)
        ln = float(np.linalg.norm(v))
        if ln > 1e-12:
            v = v / ln
        else:
            v = np.array([0.0, 0.0, 1.0])
        self.norms.append((float(v[0]), float(v[1]), float(v[2])))
        return len(self.norms)

    def add_flat_tri(self, p0, p1, p2, uv0=None, uv1=None, uv2=None):
        p0 = np.asarray(p0, dtype=float)
        p1 = np.asarray(p1, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        n = np.cross(p1 - p0, p2 - p0)
        if np.linalg.norm(n) < 1e-14:
            return
        i0, i1, i2 = self._add_v(p0), self._add_v(p1), self._add_v(p2)
        ni = self._add_n(n)
        u0 = self._add_uv(uv0 if uv0 is not None else (p0[0] * 6.0, p0[1] * 6.0))
        u1 = self._add_uv(uv1 if uv1 is not None else (p1[0] * 6.0, p1[1] * 6.0))
        u2 = self._add_uv(uv2 if uv2 is not None else (p2[0] * 6.0, p2[1] * 6.0))
        self.faces.append(((i0, u0, ni), (i1, u1, ni), (i2, u2, ni)))

    def add_flat_quad(self, p0, p1, p2, p3, uvs=None):
        if uvs is None:
            self.add_flat_tri(p0, p1, p2)
            self.add_flat_tri(p0, p2, p3)
        else:
            self.add_flat_tri(p0, p1, p2, uvs[0], uvs[1], uvs[2])
            self.add_flat_tri(p0, p2, p3, uvs[0], uvs[2], uvs[3])

    def add_smooth_grid(self, grid_pts: np.ndarray, closed_u: bool = False, closed_v: bool = False,
                        uv_scale=(1.0, 1.0), flip: bool = False):
        """
        Add a smooth-shaded structured surface grid of shape (Nu, Nv, 3).
        If flip=True, reverses triangle winding and normals.
        """
        nu, nv, _ = grid_pts.shape
        # Compute smooth vertex normals by averaging adjacent face normals
        v_norms = np.zeros_like(grid_pts)

        u_end = nu if closed_u else nu - 1
        v_end = nv if closed_v else nv - 1

        tris = []
        for iu in range(u_end):
            iu1 = (iu + 1) % nu
            for iv in range(v_end):
                iv1 = (iv + 1) % nv
                a, b, c, d = (iu, iv), (iu1, iv), (iu1, iv1), (iu, iv1)
                if flip:
                    pair = ((a, c, b), (a, d, c))
                else:
                    pair = ((a, b, c), (a, c, d))
                for t0, t1, t2 in pair:
                    p0, p1, p2 = grid_pts[t0], grid_pts[t1], grid_pts[t2]
                    fn = np.cross(p1 - p0, p2 - p0)
                    ln = float(np.linalg.norm(fn))
                    if ln > 1e-14:
                        v_norms[t0] += fn
                        v_norms[t1] += fn
                        v_norms[t2] += fn
                        tris.append((t0, t1, t2))

        vid = np.zeros((nu, nv), dtype=int)
        nid = np.zeros((nu, nv), dtype=int)
        uid = np.zeros((nu, nv), dtype=int)
        for iu in range(nu):
            for iv in range(nv):
                vid[iu, iv] = self._add_v(grid_pts[iu, iv])
                nid[iu, iv] = self._add_n(v_norms[iu, iv])
                u_val = (iu / max(1, nu - 1)) * uv_scale[0]
                v_val = (iv / max(1, nv - 1)) * uv_scale[1]
                uid[iu, iv] = self._add_uv((u_val, v_val))

        for t0, t1, t2 in tris:
            self.faces.append((
                (int(vid[t0]), int(uid[t0]), int(nid[t0])),
                (int(vid[t1]), int(uid[t1]), int(nid[t1])),
                (int(vid[t2]), int(uid[t2]), int(nid[t2])),
            ))

    def add_beveled_polygon_prism(self, poly_xy: list[tuple[float, float]], z0: float, z1: float,
                                  bevel: float = 0.0012, uv_scale: float = 7.5):
        """
        Extrude a CCW 2D polygon from z0 to z1 with crisp 45-degree CNC top & bottom chamfers.
        """
        pts = np.asarray(poly_xy, dtype=float)
        n = len(pts)
        # Ensure CCW winding
        area2 = sum(pts[i, 0] * pts[(i + 1) % n, 1] - pts[(i + 1) % n, 0] * pts[i, 1] for i in range(n))
        if area2 < 0:
            pts = pts[::-1]

        # Inset polygon for chamfered top/bottom rim using vertex bisector miter
        b = min(bevel, 0.35 * (z1 - z0))
        inset = np.zeros_like(pts)
        for i in range(n):
            p_prev = pts[(i - 1) % n]
            p_curr = pts[i]
            p_next = pts[(i + 1) % n]
            e1 = p_curr - p_prev
            e2 = p_next - p_curr
            e1 /= max(np.linalg.norm(e1), 1e-9)
            e2 /= max(np.linalg.norm(e2), 1e-9)
            # Inward normals for CCW polygon: (-ey, ex)
            n1 = np.array([-e1[1], e1[0]])
            n2 = np.array([-e2[1], e2[0]])
            bis = n1 + n2
            bl = float(np.linalg.norm(bis))
            if bl < 1e-6:
                inset[i] = p_curr + b * n1
            else:
                bis /= bl
                denom = max(0.35, float(np.dot(bis, n1)))
                inset[i] = p_curr + (b / denom) * bis

        c_xy = pts.mean(axis=0)
        z_b0, z_b1 = z0 + b, z1 - b

        # Top & bottom flat caps (fan from centroid — valid for star-shaped frames!)
        for i in range(n):
            j = (i + 1) % n
            # Top cap (+Z)
            p_c = (c_xy[0], c_xy[1], z1)
            p_a = (inset[i, 0], inset[i, 1], z1)
            p_b = (inset[j, 0], inset[j, 1], z1)
            self.add_flat_tri(
                p_c, p_a, p_b,
                (p_c[0] * uv_scale, p_c[1] * uv_scale),
                (p_a[0] * uv_scale, p_a[1] * uv_scale),
                (p_b[0] * uv_scale, p_b[1] * uv_scale),
            )
            # Bottom cap (-Z)
            p_cb = (c_xy[0], c_xy[1], z0)
            p_ab = (inset[i, 0], inset[i, 1], z0)
            p_bb = (inset[j, 0], inset[j, 1], z0)
            self.add_flat_tri(
                p_cb, p_bb, p_ab,
                (p_cb[0] * uv_scale, p_cb[1] * uv_scale),
                (p_bb[0] * uv_scale, p_bb[1] * uv_scale),
                (p_ab[0] * uv_scale, p_ab[1] * uv_scale),
            )

            # Top bevel ring
            self.add_flat_quad(
                (pts[i, 0], pts[i, 1], z_b1),
                (pts[j, 0], pts[j, 1], z_b1),
                (inset[j, 0], inset[j, 1], z1),
                (inset[i, 0], inset[i, 1], z1),
            )
            # Vertical side wall
            self.add_flat_quad(
                (pts[i, 0], pts[i, 1], z_b0),
                (pts[j, 0], pts[j, 1], z_b0),
                (pts[j, 0], pts[j, 1], z_b1),
                (pts[i, 0], pts[i, 1], z_b1),
            )
            # Bottom bevel ring
            self.add_flat_quad(
                (inset[i, 0], inset[i, 1], z0),
                (inset[j, 0], inset[j, 1], z0),
                (pts[j, 0], pts[j, 1], z_b0),
                (pts[i, 0], pts[i, 1], z_b0),
            )

    def add_chamfered_box(self, center, half_size, bevel: float = 0.0025, uv_scale: float = 8.0):
        """
        True 3D beveled box (26 faces: 6 main faces, 12 edge chamfers, 8 corner facets).
        """
        cx, cy, cz = center
        hx, hy, hz = half_size
        b = min(bevel, 0.35 * min(hx, hy, hz))
        ix, iy, iz = hx - b, hy - b, hz - b

        # Build by slicing a rounded-corner octagon prism? Even cleaner: 8 corner-octant vertices!
        # For each sign (sx, sy, sz) in {-1, +1}^3, 3 corner vertices sit on the chamfered corner:
        #   vx: (sx*hx, sy*iy, sz*iz), vy: (sx*ix, sy*hy, sz*iz), vz: (sx*ix, sy*iy, sz*hz)
        def V(x, y, z):
            return (cx + x, cy + y, cz + z)

        # 6 main faces
        self.add_flat_quad(V(-ix, -iy, hz), V(ix, -iy, hz), V(ix, iy, hz), V(-ix, iy, hz))    # +Z
        self.add_flat_quad(V(-ix, iy, -hz), V(ix, iy, -hz), V(ix, -iy, -hz), V(-ix, -iy, -hz))  # -Z
        self.add_flat_quad(V(hx, -iy, -iz), V(hx, iy, -iz), V(hx, iy, iz), V(hx, -iy, iz))    # +X
        self.add_flat_quad(V(-hx, iy, -iz), V(-hx, -iy, -iz), V(-hx, -iy, iz), V(-hx, iy, iz))  # -X
        self.add_flat_quad(V(ix, hy, -iz), V(-ix, hy, -iz), V(-ix, hy, iz), V(ix, hy, iz))    # +Y
        self.add_flat_quad(V(-ix, -hy, -iz), V(ix, -hy, -iz), V(ix, -hy, iz), V(-ix, -hy, iz))  # -Y

        # 4 top edge chamfers (+Z)
        self.add_flat_quad(V(hx, -iy, iz), V(hx, iy, iz), V(ix, iy, hz), V(ix, -iy, hz))
        self.add_flat_quad(V(-hx, iy, iz), V(-hx, -iy, iz), V(-ix, -iy, hz), V(-ix, iy, hz))
        self.add_flat_quad(V(ix, hy, iz), V(-ix, hy, iz), V(-ix, iy, hz), V(ix, iy, hz))
        self.add_flat_quad(V(-ix, -hy, iz), V(ix, -hy, iz), V(ix, -iy, hz), V(-ix, -iy, hz))

        # 4 bottom edge chamfers (-Z)
        self.add_flat_quad(V(ix, -iy, -hz), V(ix, iy, -hz), V(hx, iy, -iz), V(hx, -iy, -iz))
        self.add_flat_quad(V(-ix, iy, -hz), V(-ix, -iy, -hz), V(-hx, -iy, -iz), V(-hx, iy, -iz))
        self.add_flat_quad(V(ix, iy, -hz), V(-ix, iy, -hz), V(-ix, hy, -iz), V(ix, hy, -iz))
        self.add_flat_quad(V(-ix, -iy, -hz), V(ix, -iy, -hz), V(ix, -hy, -iz), V(-ix, -hy, -iz))

        # 4 vertical edge chamfers
        self.add_flat_quad(V(hx, iy, -iz), V(ix, hy, -iz), V(ix, hy, iz), V(hx, iy, iz))
        self.add_flat_quad(V(-ix, hy, -iz), V(-hx, iy, -iz), V(-hx, iy, iz), V(-ix, hy, iz))
        self.add_flat_quad(V(-hx, -iy, -iz), V(-ix, -hy, -iz), V(-ix, -hy, iz), V(-hx, -iy, iz))
        self.add_flat_quad(V(ix, -hy, -iz), V(hx, -iy, -iz), V(hx, -iy, iz), V(ix, -hy, iz))

        # 8 triangular corner facets (outward normal = (sx, sy, sz))
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    px = V(sx * hx, sy * iy, sz * iz)
                    py = V(sx * ix, sy * hy, sz * iz)
                    pz = V(sx * ix, sy * iy, sz * hz)
                    if sx * sy * sz > 0:
                        self.add_flat_tri(px, py, pz)
                    else:
                        self.add_flat_tri(px, pz, py)

    def add_lathe(self, profile_rz: list[tuple[float, float]], n_seg: int = 36,
                  axis: str = "z", offset=(0.0, 0.0, 0.0), smooth: bool = True,
                  cap_bottom: bool = True, cap_top: bool = True):
        """
        Revolve a (radius, z) profile around `axis` ('z', 'x', or 'y').
        Profile should be ordered from bottom (smaller z) to top (larger z) for outward normals.
        Automatically caps open ends when radius > 0.0005 m to preserve closed 2-manifold topology.
        """
        prof = np.asarray(profile_rz, dtype=float)
        n_p = len(prof)
        ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
        grid = np.zeros((n_p, n_seg, 3), dtype=float)
        ox, oy, oz = offset

        def axis_pt(r_val: float, z_val: float, th_val: float):
            c, s = math.cos(th_val), math.sin(th_val)
            if axis == "z":
                return (ox + r_val * c, oy + r_val * s, oz + z_val)
            elif axis == "x":
                return (ox + z_val, oy + r_val * c, oz + r_val * s)
            else:
                return (ox + r_val * s, oy + z_val, oz + r_val * c)

        for ip, (r, z) in enumerate(prof):
            for ia, th in enumerate(ang):
                grid[ip, ia] = axis_pt(r, z, th)

        if smooth:
            # Flip=True makes (p_next_z - p_curr) x (p_next_th - p_curr) point outward!
            self.add_smooth_grid(grid, closed_u=False, closed_v=True, uv_scale=(2.0, 4.0), flip=True)
        else:
            for ip in range(n_p - 1):
                for ia in range(n_seg):
                    ia1 = (ia + 1) % n_seg
                    self.add_flat_quad(grid[ip, ia], grid[ip, ia1], grid[ip + 1, ia1], grid[ip + 1, ia])

        # Cap bottom/top discs so lathe bodies remain watertight closed shells
        if cap_bottom and prof[0, 0] > 0.0005:
            c_bot = axis_pt(0.0, prof[0, 1], 0.0)
            for ia in range(n_seg):
                ia1 = (ia + 1) % n_seg
                self.add_flat_tri(c_bot, grid[0, ia1], grid[0, ia])
        if cap_top and prof[-1, 0] > 0.0005:
            c_top = axis_pt(0.0, prof[-1, 1], 0.0)
            for ia in range(n_seg):
                ia1 = (ia + 1) % n_seg
                self.add_flat_tri(c_top, grid[-1, ia], grid[-1, ia1])

    def add_swept_tube(self, centerline: np.ndarray, radius: float, n_ring: int = 16, cap_ends: bool = True):
        """Sweep a circular cross-section smoothly along a 3D centerline curve."""
        pts = np.asarray(centerline, dtype=float)
        n_c = len(pts)
        tangents = np.zeros_like(pts)
        tangents[0] = pts[1] - pts[0]
        tangents[-1] = pts[-1] - pts[-2]
        for i in range(1, n_c - 1):
            tangents[i] = pts[i + 1] - pts[i - 1]
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)

        # Parallel transport frame along curve
        ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        u_vec = np.cross(tangents[0], ref)
        u_vec /= np.linalg.norm(u_vec)
        v_vec = np.cross(tangents[0], u_vec)

        ang = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
        grid = np.zeros((n_c, n_ring, 3), dtype=float)
        for i in range(n_c):
            if i > 0:
                t_prev, t_curr = tangents[i - 1], tangents[i]
                u_vec = u_vec - np.dot(u_vec, t_curr) * t_curr
                ln = float(np.linalg.norm(u_vec))
                if ln > 1e-9:
                    u_vec /= ln
                v_vec = np.cross(t_curr, u_vec)
            for j, th in enumerate(ang):
                grid[i, j] = pts[i] + radius * (math.cos(th) * u_vec + math.sin(th) * v_vec)

        self.add_smooth_grid(grid, closed_u=False, closed_v=True, uv_scale=(4.0, 1.0), flip=True)
        if cap_ends:
            for j in range(n_ring):
                j1 = (j + 1) % n_ring
                self.add_flat_tri(pts[0], grid[0, j1], grid[0, j])
                self.add_flat_tri(pts[-1], grid[-1, j], grid[-1, j1])

    def save_obj(self, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# Procedural CAD mesh: {out_path.name}"]
        for x, y, z in self.verts:
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        for u, v in self.uvs:
            lines.append(f"vt {u:.5f} {v:.5f}")
        for nx, ny, nz in self.norms:
            lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}")
        for (v0, t0, n0), (v1, t1, n1), (v2, t2, n2) in self.faces:
            lines.append(f"f {v0}/{t0}/{n0} {v1}/{t1}/{n1} {v2}/{t2}/{n2}")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# High-Resolution Multi-Layer Procedural PBR Textures (sRGB Basecolor + Linear Normal/Roughness/Metallic)
# ---------------------------------------------------------------------------
def _height_to_normal_rgb(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
    """Convert a 2D periodic heightfield in [0, 1] to an OpenGL tangent-space normal map (uint8 RGB)."""
    gx = 0.5 * (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    gy = 0.5 * (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx = -gx
    ny = -gy
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    n_rgb = np.stack([
        np.clip((0.5 * nx + 0.5) * 255.0, 0, 255),
        np.clip((0.5 * ny + 0.5) * 255.0, 0, 255),
        np.clip((0.5 * nz + 0.5) * 255.0, 0, 255),
    ], axis=-1).astype(np.uint8)
    return n_rgb


def _save_scalar_map(arr_01: np.ndarray, out_path: Path):
    """Save a linear [0, 1] PBR data map (roughness / metallic) as 8-bit 3-channel PNG for full MuJoCo compatibility."""
    u8 = np.clip(np.round(arr_01 * 255.0), 0, 255).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1)
    Image.fromarray(rgb, mode="RGB").save(out_path)


def generate_pbr_textures(tex_dir: Path):
    """
    Generate full SimReady multi-layer PBR texture sets (8-bit PNG):
      - Carbon 2x2 twill weave:  carbon_basecolor (sRGB), carbon_normal (linear), carbon_roughness (linear)
      - Brushed CNC aluminum:    alu_basecolor (sRGB), alu_normal (linear), alu_roughness (linear), alu_metallic (linear)
      - Gold-trace avionics PCB: pcb_basecolor (sRGB), pcb_normal (linear), pcb_roughness (linear), pcb_metallic (linear)
      - Anodized micro-beadblast: beadblast_normal (linear), beadblast_roughness (linear)
      - Rugged matte polymer:    matte_polymer_normal (linear), matte_polymer_roughness (linear)
    """
    tex_dir.mkdir(parents=True, exist_ok=True)

    # 1. Crisp 512x512 2x2 Twill Carbon-Fiber Weave (Basecolor + Normal + Roughness)
    size = 512
    cell = 16
    yy, xx = np.mgrid[0:size, 0:size]
    gx = (xx // cell) % 4
    gy = (yy // cell) % 4
    phase = (gx + gy) % 4
    lx = (xx % cell) / float(cell)
    ly = (yy % cell) / float(cell)
    is_warp = (phase == 0) | (phase == 1)

    warp_prof = (np.sin(math.pi * lx) ** 1.35) * (0.90 + 0.10 * np.sin(8.0 * math.pi * ly))
    weft_prof = (np.sin(math.pi * ly) ** 1.35) * (0.90 + 0.10 * np.sin(8.0 * math.pi * lx))
    weave_h = np.where(is_warp, 0.38 + 0.62 * warp_prof, 0.30 + 0.52 * weft_prof).astype(np.float32)
    edge_mask = (lx < 0.07) | (lx > 0.93) | (ly < 0.07) | (ly > 0.93)
    weave_h = np.where(edge_mask, weave_h * 0.42, weave_h)

    warp_sheen = 34.0 + 44.0 * warp_prof
    weft_sheen = 22.0 + 30.0 * weft_prof
    base = np.where(is_warp, warp_sheen, weft_sheen)
    base = np.where(edge_mask, base * 0.65, base)
    carbon = np.stack([
        np.clip(base, 0, 255),
        np.clip(base * 1.03 + 2.0, 0, 255),
        np.clip(base * 1.09 + 4.5, 0, 255),
    ], axis=-1).astype(np.uint8)
    Image.fromarray(carbon, mode="RGB").save(tex_dir / "carbon_basecolor.png")
    Image.fromarray(_height_to_normal_rgb(weave_h, strength=4.2), mode="RGB").save(tex_dir / "carbon_normal.png")
    # Clear-coat resin gloss on raised tows (~0.27), rougher epoxy valleys (~0.56)
    carbon_rough = np.clip(0.56 - 0.29 * weave_h, 0.24, 0.62)
    _save_scalar_map(carbon_rough, tex_dir / "carbon_roughness.png")

    # 2. 512x512 Brushed CNC Titanium-Aluminum (Basecolor + Normal + Roughness + Metallic)
    rng = np.random.default_rng(7)
    s2 = 512
    row_streaks = rng.normal(0.0, 1.0, size=(s2, 1)).astype(np.float32)
    # Smooth horizontal brush lines with subtle longitudinal micro-grain
    micro = rng.normal(0.0, 0.28, size=(s2, s2)).astype(np.float32)
    alu_h = np.clip(0.5 + 0.22 * row_streaks + 0.08 * micro, 0.0, 1.0)
    grad = 154.0 + 12.0 * np.sin(np.linspace(0, 2.0 * math.pi, s2))[:, None] + 10.5 * row_streaks + 2.5 * micro
    alu = np.stack([
        np.clip(grad, 118, 192),
        np.clip(grad + 4.0, 122, 198),
        np.clip(grad + 11.0, 128, 206),
    ], axis=-1).astype(np.uint8)
    Image.fromarray(alu, mode="RGB").save(tex_dir / "alu_basecolor.png")
    Image.fromarray(_height_to_normal_rgb(alu_h, strength=1.8), mode="RGB").save(tex_dir / "alu_normal.png")
    alu_rough = np.clip(0.32 - 0.07 * (alu_h - 0.5), 0.22, 0.42)
    alu_metal = np.clip(0.91 + 0.04 * (alu_h - 0.5), 0.85, 0.96)
    _save_scalar_map(alu_rough, tex_dir / "alu_roughness.png")
    _save_scalar_map(alu_metal, tex_dir / "alu_metallic.png")

    # 3. 512x512 Avionics Green PCB with Gold Traces, Solder Vias & IC Packages (All 4 PBR Maps)
    pcb = np.zeros((s2, s2, 3), dtype=np.uint8)
    pcb[:, :] = (16, 78, 42)
    pcb_h = np.full((s2, s2), 0.30, dtype=np.float32)
    pcb_r = np.full((s2, s2), 0.44, dtype=np.float32)
    pcb_m = np.full((s2, s2), 0.05, dtype=np.float32)
    # Horizontal & vertical copper trace buses under solder mask
    for k in range(24, s2, 36):
        pcb[k:k + 4, 20:s2 - 20] = (34, 124, 68)
        pcb[20:s2 - 20, k:k + 4] = (28, 110, 60)
        pcb_h[k:k + 4, 20:s2 - 20] = 0.52
        pcb_h[20:s2 - 20, k:k + 4] = 0.52
        pcb_r[k:k + 4, 20:s2 - 20] = 0.36
        pcb_r[20:s2 - 20, k:k + 4] = 0.36
    # Gold solder pads / vias
    for y in range(40, s2 - 32, 72):
        for x in range(40, s2 - 32, 72):
            pcb[y - 6:y + 7, x - 6:x + 7] = (218, 178, 66)
            pcb_h[y - 6:y + 7, x - 6:x + 7] = 0.72
            pcb_r[y - 6:y + 7, x - 6:x + 7] = 0.22
            pcb_m[y - 6:y + 7, x - 6:x + 7] = 0.92
            pcb[y - 2:y + 3, x - 2:x + 3] = (28, 32, 30)
            pcb_h[y - 2:y + 3, x - 2:x + 3] = 0.12
            pcb_m[y - 2:y + 3, x - 2:x + 3] = 0.10
    # Matte black QFP IC footprint with shiny tinned gull-wing leads
    pcb[192:320, 192:320] = (24, 28, 32)
    pcb_h[192:320, 192:320] = 0.92
    pcb_r[192:320, 192:320] = 0.68
    pcb_m[192:320, 192:320] = 0.04
    for k in range(200, 316, 12):
        for sl in (
            (slice(184, 192), slice(k, k + 6)),
            (slice(320, 328), slice(k, k + 6)),
            (slice(k, k + 6), slice(184, 192)),
            (slice(k, k + 6), slice(320, 328)),
        ):
            pcb[sl] = (204, 208, 214)
            pcb_h[sl] = 0.68
            pcb_r[sl] = 0.24
            pcb_m[sl] = 0.90
    Image.fromarray(pcb, mode="RGB").save(tex_dir / "pcb_basecolor.png")
    Image.fromarray(_height_to_normal_rgb(pcb_h, strength=3.6), mode="RGB").save(tex_dir / "pcb_normal.png")
    _save_scalar_map(pcb_r, tex_dir / "pcb_roughness.png")
    _save_scalar_map(pcb_m, tex_dir / "pcb_metallic.png")

    # 4. 256x256 Bead-Blasted Anodized Metal Micro-Grain (Normal + Roughness)
    s3 = 256
    bb_h = np.clip(0.5 + rng.normal(0.0, 0.16, size=(s3, s3)), 0.0, 1.0).astype(np.float32)
    Image.fromarray(_height_to_normal_rgb(bb_h, strength=1.1), mode="RGB").save(tex_dir / "beadblast_normal.png")
    bb_rough = np.clip(0.34 + 0.08 * (bb_h - 0.5), 0.26, 0.42)
    _save_scalar_map(bb_rough, tex_dir / "beadblast_roughness.png")

    # 5. 256x256 Rugged Matte Industrial Polymer / Rubber Stipple (Normal + Roughness)
    pm_h = np.clip(0.5 + rng.normal(0.0, 0.22, size=(s3, s3)), 0.0, 1.0).astype(np.float32)
    Image.fromarray(_height_to_normal_rgb(pm_h, strength=1.6), mode="RGB").save(tex_dir / "matte_polymer_normal.png")
    pm_rough = np.clip(0.66 + 0.12 * (pm_h - 0.5), 0.54, 0.78)
    _save_scalar_map(pm_rough, tex_dir / "matte_polymer_roughness.png")


def generate_highres_textures(assets_dir: Path):
    """Generate both legacy basecolor paths and full SimReady PBR texture directory."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    generate_pbr_textures(assets_dir)
    # Keep legacy filenames synced for any external references
    for src, dst in (
        ("carbon_basecolor.png", "carbon_weave.png"),
        ("alu_basecolor.png", "brushed_alu.png"),
        ("pcb_basecolor.png", "pcb_trace.png"),
    ):
        (assets_dir / dst).write_bytes((assets_dir / src).read_bytes())


# ---------------------------------------------------------------------------
# Individual Industrial UAV CAD Mesh Builders
# ---------------------------------------------------------------------------
def build_chassis_plates(mesh_dir: Path):
    """
    Build sleek chamfered industrial X4 carbon-fiber plates with 4 flared arm-root lugs
    and a nose gimbal extension tongue (inspired by Holybro X650 / DJI Matrice).
    """
    def make_deck_polygon(r_core: float, r_lug: float, lug_half_deg: float, include_nose_bridge: bool):
        pts = []
        # Walk CCW starting from +X (front nose)
        # Front nose flat / gimbal bridge
        if include_nose_bridge:
            pts.extend([
                (r_core + 0.036, -0.042),
                (r_core + 0.044, -0.028),
                (r_core + 0.044, +0.028),
                (r_core + 0.036, +0.042),
            ])
        else:
            pts.extend([
                (r_core * 1.03, -0.044),
                (r_core * 1.03, +0.044),
            ])

        # 4 corner arm-root lugs at +45, +135, +225, +315 deg with scalloped sides between them
        lug_angles = [45.0, 135.0, 225.0, 315.0]
        side_angles = [90.0, 180.0, 270.0]
        for idx, la in enumerate(lug_angles):
            a_lo = math.radians(la - lug_half_deg)
            a_m1 = math.radians(la - 0.55 * lug_half_deg)
            a_m2 = math.radians(la + 0.55 * lug_half_deg)
            a_hi = math.radians(la + lug_half_deg)
            pts.append((r_core * math.cos(a_lo), r_core * math.sin(a_lo)))
            pts.append((r_lug * math.cos(a_m1), r_lug * math.sin(a_m1)))
            pts.append((r_lug * math.cos(a_m2), r_lug * math.sin(a_m2)))
            pts.append((r_core * math.cos(a_hi), r_core * math.sin(a_hi)))
            if idx < 3:
                sa = math.radians(side_angles[idx])
                # Slight waist curve on flanks and flat rear bay
                r_side = r_core * (1.02 if idx == 1 else 0.94)
                pts.append((r_side * math.cos(sa - 0.16), r_side * math.sin(sa - 0.16)))
                pts.append((r_side * math.cos(sa + 0.16), r_side * math.sin(sa + 0.16)))
        return pts

    # Bottom structural deck (with front gimbal bridge tongue)
    bot = ObjMeshBuilder()
    bot.add_beveled_polygon_prism(
        make_deck_polygon(r_core=0.120, r_lug=0.156, lug_half_deg=15.0, include_nose_bridge=True),
        z0=-0.004, z1=0.005, bevel=0.0014, uv_scale=11.0
    )
    bot.save_obj(mesh_dir / "chassis_plate_bot.obj")

    # Top avionics deck (sleek chamfered X4 deck)
    top = ObjMeshBuilder()
    top.add_beveled_polygon_prism(
        make_deck_polygon(r_core=0.118, r_lug=0.152, lug_half_deg=14.5, include_nose_bridge=False),
        z0=-0.004, z1=0.005, bevel=0.0014, uv_scale=11.0
    )
    top.save_obj(mesh_dir / "chassis_plate_top.obj")

    # Aerodynamic Perimeter Accent Trim Bezel (sits right under top deck edge!)
    trim = ObjMeshBuilder()
    trim.add_beveled_polygon_prism(
        make_deck_polygon(r_core=0.122, r_lug=0.146, lug_half_deg=13.5, include_nose_bridge=False),
        z0=-0.003, z1=0.002, bevel=0.0010, uv_scale=4.0
    )
    trim.save_obj(mesh_dir / "chassis_accent_trim.obj")

    # Vented Fuselage Side Cowling Panels (closes inter-deck bay cleanly with 4 cooling louvers!)
    cowl = ObjMeshBuilder()
    for sy in (-1.0, 1.0):
        # Upper & lower frame rails + 5 vertical louver ribs on left/right flanks
        cowl.add_chamfered_box((0.0, sy * 0.098, 0.043), (0.056, 0.0045, 0.0055), bevel=0.0012)
        cowl.add_chamfered_box((0.0, sy * 0.098, 0.011), (0.056, 0.0045, 0.0055), bevel=0.0012)
        for kx in (-0.050, -0.025, 0.0, 0.025, 0.050):
            cowl.add_chamfered_box((kx, sy * 0.099, 0.027), (0.0045, 0.0048, 0.0155), bevel=0.0010)
    # Front chamfered avionics intake grille wall (between front lugs, leaves PDB faintly visible)
    cowl.add_chamfered_box((0.104, 0.0, 0.042), (0.0045, 0.044, 0.006), bevel=0.0012)
    cowl.add_chamfered_box((0.104, 0.0, 0.012), (0.0045, 0.044, 0.006), bevel=0.0012)
    for ky in (-0.036, -0.012, 0.012, 0.036):
        cowl.add_chamfered_box((0.105, ky, 0.027), (0.0045, 0.0040, 0.0145), bevel=0.0010)
    cowl.save_obj(mesh_dir / "fuselage_side_cowls.obj")

    # Sculpted Low-Profile Avionics Side Guard Rails (keeps PX4 front & RTK mast unobstructed!)
    brow = ObjMeshBuilder()
    for sy in (-1.0, 1.0):
        rail = np.array([
            [ 0.084, sy * 0.044, 0.057],
            [ 0.068, sy * 0.062, 0.074],
            [ 0.010, sy * 0.066, 0.078],
            [-0.068, sy * 0.062, 0.076],
            [-0.098, sy * 0.046, 0.057],
        ])
        brow.add_swept_tube(rail, radius=0.0036, n_ring=14, cap_ends=True)
    brow.save_obj(mesh_dir / "avionics_rollcage.obj")


def build_propeller_meshes(mesh_dir: Path, prop_r: float = 0.175):
    """
    Build true 3D twisted NACA-2412 cambered scimitar carbon-fiber propeller blades
    for both CCW and CW directions, plus seamlessly conforming yellow wingtips
    and a CNC folding blade-grip hub.
    """
    def naca2412_section(n_half: int = 10):
        # Cosine spacing from trailing edge (1) -> leading edge (0) -> trailing edge (1)
        beta = np.linspace(0.0, math.pi, n_half)
        xc = 0.5 * (1.0 - np.cos(beta))  # 0 to 1
        m, p, t = 0.035, 0.40, 0.14
        yt = 5.0 * t * (0.2969 * np.sqrt(np.maximum(xc, 1e-9)) - 0.1260 * xc
                        - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1015 * xc ** 4)
        yc = np.where(xc < p, m / p ** 2 * (2 * p * xc - xc ** 2),
                      m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * xc - xc ** 2))
        # Upper surface (LE -> TE) then Lower surface (TE -> LE)
        xu = xc - 0.32  # pitch axis at 32% chord
        yu = yc + yt
        xl = xc[::-1] - 0.32
        yl = yc[::-1] - yt[::-1]
        xs = np.concatenate([xu, xl[1:-1]])
        ys = np.concatenate([yu, yl[1:-1]])
        return xs, ys

    sec_x, sec_y = naca2412_section(10)
    n_sec = len(sec_x)

    def make_blade(builder: ObjMeshBuilder, r_start: float, r_end: float, n_span: int,
                   spin_sign: float, side_sign: float, cap_inner: bool = True, cap_outer: bool = True):
        rs = np.linspace(r_start, r_end, n_span)
        grid = np.zeros((n_span, n_sec, 3), dtype=float)
        for i, r in enumerate(rs):
            u = r / prop_r  # normalized radial station [0.08..1.0]
            # Realistic industrial scimitar chord envelope
            if u < 0.20:
                chord = 0.015 + 0.013 * ((u - 0.08) / 0.12)
            else:
                chord = 0.030 * math.sin(math.pi * (0.14 + 0.80 * (u - 0.20) / 0.80)) ** 0.72
                chord = max(chord, 0.0085)
            # Aerodynamic washout twist: 21 deg near root -> 8 deg at tip
            pitch = math.radians(21.0 - 13.0 * u) * spin_sign
            # Subtle backward scimitar sweep & gentle upturned wingtip dihedral
            sweep = (0.0065 * math.sin(math.pi * u) - 0.005 * (u ** 3)) * spin_sign
            z_dihedral = 0.0015 + 0.0055 * (max(0.0, u - 0.86) / 0.14) ** 2

            c_p, s_p = math.cos(pitch), math.sin(pitch)
            for j in range(n_sec):
                # Local chord along Y (leading edge toward +Y*spin_sign*side_sign)
                ly_loc = (-sec_x[j] * chord * spin_sign + sweep) * side_sign
                lz_loc = sec_y[j] * chord
                # Twist around X span axis
                y_rot = ly_loc * c_p - lz_loc * s_p * side_sign
                z_rot = ly_loc * s_p * side_sign + lz_loc * c_p + z_dihedral
                grid[i, j] = (r * side_sign, y_rot, z_rot)

        # Ensure outward winding for both +X and -X blades
        flip = (side_sign * spin_sign) > 0
        builder.add_smooth_grid(grid, closed_u=False, closed_v=True, uv_scale=(4.0, 1.0), flip=flip)
        if cap_inner:
            root_c = grid[0].mean(axis=0)
            for j in range(n_sec):
                j1 = (j + 1) % n_sec
                if flip:
                    builder.add_flat_tri(root_c, grid[0, j], grid[0, j1])
                else:
                    builder.add_flat_tri(root_c, grid[0, j1], grid[0, j])
        if cap_outer:
            tip_c = grid[-1].mean(axis=0)
            for j in range(n_sec):
                j1 = (j + 1) % n_sec
                if flip:
                    builder.add_flat_tri(tip_c, grid[-1, j1], grid[-1, j])
                else:
                    builder.add_flat_tri(tip_c, grid[-1, j], grid[-1, j1])

    for name, sgn in (("ccw", 1.0), ("cw", -1.0)):
        main_prop = ObjMeshBuilder()
        tip_prop = ObjMeshBuilder()
        r_split = 0.915 * prop_r
        for side in (1.0, -1.0):
            make_blade(main_prop, 0.015, r_split, 18, spin_sign=sgn, side_sign=side, cap_inner=True, cap_outer=True)
            make_blade(tip_prop, r_split, prop_r, 6, spin_sign=sgn, side_sign=side, cap_inner=True, cap_outer=True)
        # Central folding hub bridge yoke
        main_prop.add_chamfered_box((0.0, 0.0, 0.0015), (0.022, 0.011, 0.0045), bevel=0.0015)
        main_prop.save_obj(mesh_dir / f"propeller_{name}.obj")
        tip_prop.save_obj(mesh_dir / f"prop_tip_{name}.obj")


def build_motor_meshes(mesh_dir: Path):
    """Build multi-part industrial BLDC motor: teardrop mount, 12-pole copper stator, vented bell, CNC spinner."""
    # 1. Sculpted Teardrop Motor Mount Base (hugs carbon arm + circular motor pedestal)
    mount = ObjMeshBuilder()
    pts = []
    # Front circular motor flange + rear arm-collar extension along -X
    for k in range(20):
        th = math.radians(-125.0 + 250.0 * k / 19.0)
        pts.append((0.031 * math.cos(th), 0.031 * math.sin(th)))
    pts.extend([(-0.046, 0.016), (-0.052, 0.012), (-0.052, -0.012), (-0.046, -0.016)])
    mount.add_beveled_polygon_prism(pts, z0=-0.009, z1=0.008, bevel=0.0022, uv_scale=10.0)
    mount.save_obj(mesh_dir / "motor_mount_base.obj")

    # 2. 12-Pole Corrugated Copper Stator Core (visible through bell ventilation slots!)
    stator = ObjMeshBuilder()
    n_slots = 12
    poly = []
    for k in range(n_slots * 4):
        th = 2.0 * math.pi * k / (n_slots * 4)
        # Alternates between tooth outer radius (0.0245) and slot valley (0.0205)
        r = 0.0248 if (k % 4 in (0, 1)) else 0.0210
        poly.append((r * math.cos(th), r * math.sin(th)))
    stator.add_beveled_polygon_prism(poly, z0=0.0, z1=0.016, bevel=0.0008, uv_scale=12.0)
    stator.save_obj(mesh_dir / "motor_stator.obj")

    # 3. Sculpted Stepped CNC Gunmetal Rotor Bell with Top Cooling Spokes
    bell = ObjMeshBuilder()
    # Lathe lower skirt + chamfered upper rim + recessed top cap
    profile = [
        (0.0252, 0.000),
        (0.0282, 0.000),
        (0.0290, 0.002),
        (0.0290, 0.015),
        (0.0268, 0.0185),
        (0.0215, 0.0200),
        (0.0120, 0.0200),
        (0.0110, 0.0225),
        (0.0001, 0.0225),
    ]
    bell.add_lathe(profile, n_seg=36, axis="z", smooth=True)
    # 6 raised CNC structural spoke ribs on top of bell
    for k in range(6):
        ang = math.radians(60.0 * k)
        c, s = math.cos(ang), math.sin(ang)
        # Small chamfered spoke bar rotated into place
        p_in, p_out = 0.010, 0.0265
        hw = 0.0026
        poly_s = [
            (p_in * c - hw * s, p_in * s + hw * c),
            (p_out * c - hw * s, p_out * s + hw * c),
            (p_out * c + hw * s, p_out * s - hw * c),
            (p_in * c + hw * s, p_in * s - hw * c),
        ]
        bell.add_beveled_polygon_prism(poly_s, z0=0.018, z1=0.0218, bevel=0.0006)
    bell.save_obj(mesh_dir / "motor_bell.obj")

    # 4. Faceted Conical CNC Silver Prop Spinner Nut + Collar
    spin = ObjMeshBuilder()
    spin.add_lathe([
        (0.0135, 0.000),
        (0.0135, 0.0025),
        (0.0105, 0.0035),
        (0.0095, 0.0105),
        (0.0062, 0.0155),
        (0.0001, 0.0168),
    ], n_seg=24, axis="z", smooth=True)
    spin.save_obj(mesh_dir / "motor_spinner.obj")


def build_arm_hardware_meshes(mesh_dir: Path):
    """Build CNC folding arm clamp, knurled locking knob, contoured 40A ESC & 7-fin heatsink."""
    # 1. CNC Split-Collar Folding Clamp
    clamp = ObjMeshBuilder()
    clamp.add_chamfered_box((0.0, 0.0, 0.0), (0.021, 0.021, 0.018), bevel=0.0040)
    # Twin upper/lower hinge clevis tabs pointing inboard (-X)
    clamp.add_chamfered_box((-0.022, 0.0, 0.012), (0.010, 0.016, 0.0045), bevel=0.0012)
    clamp.add_chamfered_box((-0.022, 0.0, -0.012), (0.010, 0.016, 0.0045), bevel=0.0012)
    # Cylindrical reinforcement sleeve around arm exit (+X)
    clamp.add_lathe([
        (0.0135, 0.016),
        (0.0175, 0.017),
        (0.0175, 0.028),
        (0.0148, 0.030),
    ], n_seg=24, axis="x", smooth=True)
    clamp.save_obj(mesh_dir / "folding_clamp.obj")

    # 2. Knurled Quick-Release Locking Knob (anodized silver/red on side of clamp)
    knob = ObjMeshBuilder()
    knob.add_lathe([
        (0.0045, 0.000),
        (0.0045, 0.008),
        (0.0088, 0.009),
        (0.0088, 0.017),
        (0.0072, 0.0185),
        (0.0001, 0.0185),
    ], n_seg=16, axis="y", smooth=False)
    knob.save_obj(mesh_dir / "clamp_knob.obj")

    # 3. Contoured Industrial 40A ESC Enclosure
    esc = ObjMeshBuilder()
    esc.add_chamfered_box((0.0, 0.0, 0.0), (0.031, 0.0155, 0.0115), bevel=0.0032)
    # Tapered cable strain-relief boots at both ends
    esc.add_chamfered_box((0.033, 0.0, 0.0), (0.006, 0.011, 0.008), bevel=0.0020)
    esc.add_chamfered_box((-0.033, 0.0, 0.0), (0.006, 0.011, 0.008), bevel=0.0020)
    esc.save_obj(mesh_dir / "esc_housing.obj")

    # 4. Precision 7-Fin Extruded Aluminum Heatsink for 40A ESC
    hs = ObjMeshBuilder()
    hs.add_chamfered_box((0.0, 0.0, 0.0015), (0.025, 0.0125, 0.0015), bevel=0.0005)
    for k in range(-3, 4):
        hs.add_chamfered_box((0.0, k * 0.0036, 0.0052), (0.024, 0.0009, 0.0030), bevel=0.0003)
    hs.save_obj(mesh_dir / "esc_heatsink.obj")


def build_avionics_and_sensors_meshes(mesh_dir: Path):
    """Build PX4 Cube, Jetson Orin Nano 11-fin heatsink + 7-blade fan, RTK dome, battery & comms."""
    # 1. Pixhawk / PX4 Cube Enclosure (stepped beveled aerospace housing with side flutes)
    px4 = ObjMeshBuilder()
    px4.add_chamfered_box((0.0, 0.0, 0.0), (0.022, 0.021, 0.0105), bevel=0.0032)
    px4.add_chamfered_box((0.0, 0.0, 0.0105), (0.017, 0.016, 0.0028), bevel=0.0010)
    # Subtle metallic side heat flutes
    for k in (-2, -1, 0, 1, 2):
        px4.add_chamfered_box((k * 0.0065, 0.0215, 0.0), (0.0015, 0.0010, 0.0075), bevel=0.0003)
        px4.add_chamfered_box((k * 0.0065, -0.0215, 0.0), (0.0015, 0.0010, 0.0075), bevel=0.0003)
    px4.save_obj(mesh_dir / "px4_cube_case.obj")

    # 2. PX4 Carrier Board with Connector Header Banks
    px4_cb = ObjMeshBuilder()
    px4_cb.add_chamfered_box((0.0, 0.0, 0.0), (0.033, 0.026, 0.0035), bevel=0.0009)
    # JST-GH telemetry/GPS/CAN connector banks along sides
    for k in range(-2, 3):
        px4_cb.add_chamfered_box((0.030, k * 0.008, 0.0048), (0.0032, 0.0030, 0.0022), bevel=0.0004)
        px4_cb.add_chamfered_box((-0.030, k * 0.008, 0.0048), (0.0032, 0.0030, 0.0022), bevel=0.0004)
    px4_cb.save_obj(mesh_dir / "px4_carrier.obj")

    # 3. NVIDIA Jetson Orin Nano 11-Fin Extruded Heatsink with Circular Recessed Fan Shroud
    j_hs = ObjMeshBuilder()
    j_hs.add_chamfered_box((0.0, 0.0, 0.0), (0.038, 0.031, 0.0055), bevel=0.0018)
    for k in range(-5, 6):
        y_fin = k * 0.0056
        # Carve circular pocket around center (r = 0.017 m) for the axial fan!
        if abs(y_fin) < 0.0155:
            x_cut = math.sqrt(max(0.0, 0.0175 ** 2 - y_fin ** 2))
            seg_len = 0.5 * (0.0365 - x_cut)
            if seg_len > 0.002:
                cx_seg = x_cut + seg_len
                j_hs.add_chamfered_box((cx_seg, y_fin, 0.0095), (seg_len, 0.0012, 0.0058), bevel=0.0004)
                j_hs.add_chamfered_box((-cx_seg, y_fin, 0.0095), (seg_len, 0.0012, 0.0058), bevel=0.0004)
        else:
            j_hs.add_chamfered_box((0.0, y_fin, 0.0095), (0.0365, 0.0012, 0.0058), bevel=0.0004)
    j_hs.save_obj(mesh_dir / "jetson_heatsink.obj")

    # 4. Jetson 7-Blade Axial Cooling Fan Impeller (Closed 3D Solid 0.9mm Thick Blades!)
    fan = ObjMeshBuilder()
    fan.add_lathe([
        (0.0068, 0.000),
        (0.0068, 0.0055),
        (0.0055, 0.0065),
        (0.0001, 0.0065),
    ], n_seg=20, axis="z", smooth=True)
    for k in range(7):
        ang = 2.0 * math.pi * k / 7.0
        c, s = math.cos(ang), math.sin(ang)
        t_c, t_s = -s, c
        # True closed solid pitched fan blade (0.9 mm thickness, 0 duplicate faces!)
        p00 = np.array([0.0060 * c, 0.0060 * s, 0.0015])
        p01 = np.array([0.0060 * c + 0.0038 * t_c, 0.0060 * s + 0.0038 * t_s, 0.0052])
        p10 = np.array([0.0155 * c - 0.0025 * t_c, 0.0155 * s - 0.0025 * t_s, 0.0012])
        p11 = np.array([0.0155 * c + 0.0045 * t_c, 0.0155 * s + 0.0045 * t_s, 0.0055])
        n_b = np.cross(p10 - p00, p01 - p00)
        n_b = n_b / max(float(np.linalg.norm(n_b)), 1e-9)
        off = 0.00045 * n_b
        a00, a01, a10, a11 = p00 + off, p01 + off, p10 + off, p11 + off
        b00, b01, b10, b11 = p00 - off, p01 - off, p10 - off, p11 - off
        # Top, bottom, and 4 side walls with outward normals
        fan.add_flat_quad(a00, a10, a11, a01)
        fan.add_flat_quad(b01, b11, b10, b00)
        fan.add_flat_quad(a00, b00, b10, a10)
        fan.add_flat_quad(a10, b10, b11, a11)
        fan.add_flat_quad(a11, b11, b01, a01)
        fan.add_flat_quad(a01, b01, b00, a00)
    fan.save_obj(mesh_dir / "jetson_fan_blades.obj")

    # 4b. Hollow NVIDIA-Green Fan Shroud Ring (frames the 7-blade impeller cleanly without covering it!)
    ring = ObjMeshBuilder()
    ring.add_lathe([
        (0.0160, 0.000),
        (0.0185, 0.000),
        (0.0185, 0.0030),
        (0.0162, 0.0030),
        (0.0160, 0.000),
    ], n_seg=32, axis="z", smooth=True, cap_bottom=False, cap_top=False)
    ring.save_obj(mesh_dir / "jetson_fan_ring.obj")

    # 5. Aerodynamic Lathe-Revolved RTK-GNSS Dual-Band Mushroom Radome
    rtk = ObjMeshBuilder()
    rtk_prof = [
        (0.0001, -0.010),
        (0.0220, -0.010),
        (0.0320, -0.007),
        (0.0355, -0.002),
        (0.0360,  0.003),
        (0.0345,  0.008),
        (0.0305,  0.013),
        (0.0235,  0.0175),
        (0.0140,  0.0205),
        (0.0050,  0.0218),
        (0.0001,  0.0220),
    ]
    rtk.add_lathe(rtk_prof, n_seg=40, axis="z", smooth=True)
    rtk.save_obj(mesh_dir / "rtk_dome.obj")

    # RTK Folding Mast Base Collar
    rtk_base = ObjMeshBuilder()
    rtk_base.add_lathe([
        (0.0135, 0.000),
        (0.0135, 0.004),
        (0.0105, 0.006),
        (0.0095, 0.016),
        (0.0072, 0.019),
        (0.0052, 0.020),
    ], n_seg=24, axis="z", smooth=True)
    rtk_base.save_obj(mesh_dir / "rtk_mast_base.obj")

    # 6. Ruggedized Fireproof 6S 16,000 mAh Smart LiPo Hard-Case with Side Grip Ribs
    batt = ObjMeshBuilder()
    batt.add_chamfered_box((0.0, 0.0, 0.0), (0.085, 0.045, 0.032), bevel=0.0075)
    # Recessed protective bumpers / structural reinforcement ribs along flanks
    for kx in (-0.068, -0.022, 0.022, 0.068):
        batt.add_chamfered_box((kx, 0.0, 0.0), (0.0055, 0.0468, 0.026), bevel=0.0018)
    batt.save_obj(mesh_dir / "battery_hardcase.obj")

    # Curved Braided Silicone Power Cable Pair (Battery XT90 -> Central PDB)
    cable = ObjMeshBuilder()
    for dy, z_off in ((-0.005, 0.0), (0.005, 0.002)):
        pts = np.array([
            [-0.075, 0.048 + dy, -0.026],
            [-0.082, 0.064 + dy, -0.018],
            [-0.076, 0.070 + dy,  0.000],
            [-0.064, 0.062 + dy,  0.014 + z_off],
            [-0.045, 0.048 + dy,  0.016 + z_off],
        ])
        cable.add_swept_tube(pts, radius=0.0032, n_ring=10, cap_ends=True)
    cable.save_obj(mesh_dir / "battery_cables.obj")

    # 7. Finned Tactical Ad-Hoc Mesh Radio Housing + Tapered Articulated Dipole Antenna
    mesh_box = ObjMeshBuilder()
    mesh_box.add_chamfered_box((0.0, 0.0, 0.0), (0.022, 0.034, 0.0135), bevel=0.0030)
    for k in range(-3, 4):
        mesh_box.add_chamfered_box((-0.0225, k * 0.0085, 0.0), (0.0022, 0.0018, 0.0105), bevel=0.0005)
    mesh_box.save_obj(mesh_dir / "mesh_radio_body.obj")

    dipole = ObjMeshBuilder()
    dipole.add_lathe([
        (0.0045, 0.000),
        (0.0062, 0.003),
        (0.0062, 0.014),
        (0.0054, 0.017),
        (0.0048, 0.065),
        (0.0038, 0.095),
        (0.0024, 0.104),
        (0.0001, 0.106),
    ], n_seg=20, axis="z", smooth=True)
    dipole.save_obj(mesh_dir / "dipole_antenna.obj")

    # 8. Sculpted 4G/5G Aerodynamic Paddle Antenna
    paddle = ObjMeshBuilder()
    paddle.add_beveled_polygon_prism([
        (-0.006, -0.0035),
        ( 0.006, -0.0035),
        ( 0.013,  0.0000),
        ( 0.006,  0.0035),
        (-0.006,  0.0035),
        (-0.013,  0.0000),
    ], z0=0.0, z1=0.068, bevel=0.0018)
    paddle.save_obj(mesh_dir / "cellular_paddle.obj")

    # 9. Dedicated ADS-B In Module + Coil-Loaded Whip
    adsb = ObjMeshBuilder()
    adsb.add_chamfered_box((0.0, 0.0, 0.0), (0.017, 0.014, 0.0085), bevel=0.0024)
    adsb.save_obj(mesh_dir / "adsb_module.obj")

    # 10. Dual-Optic Laser Altimeter / LiDAR Rangefinder Pod
    lidar = ObjMeshBuilder()
    lidar.add_chamfered_box((0.0, 0.0, 0.0), (0.020, 0.0155, 0.0105), bevel=0.0028)
    lidar.save_obj(mesh_dir / "lidar_pod.obj")


def build_gimbal_meshes(mesh_dir: Path):
    """
    Build aerospace Zenmuse-style 2-axis stabilized EO Zoom + LWIR Thermal Gimbal:
      - Vibration isolation mount plate + hourglass damper balls
      - Curved CNC aluminum roll yoke U-arm
      - Sculpted chamfered rugged dual-sensor turret body with side cooling fins
      - Stepped optical zoom barrel + curved sapphire glass lens
      - Stepped LWIR Germanium barrel + metallic gold curved optic + protective hood
    """
    # 1. Chamfered Carbon Vibration-Isolation Plate
    plate = ObjMeshBuilder()
    plate.add_beveled_polygon_prism([
        (-0.032, -0.024), (-0.024, -0.032),
        ( 0.024, -0.032), ( 0.032, -0.024),
        ( 0.032,  0.024), ( 0.024,  0.032),
        (-0.024,  0.032), (-0.032,  0.024),
    ], z0=-0.003, z1=0.003, bevel=0.0010, uv_scale=10.0)
    plate.save_obj(mesh_dir / "gimbal_mount_plate.obj")

    # 2. Hourglass Rubber Vibration Damper Ball
    damp = ObjMeshBuilder()
    damp.add_lathe([
        (0.0068, -0.0085),
        (0.0082, -0.0055),
        (0.0052,  0.0000),
        (0.0082,  0.0055),
        (0.0068,  0.0085),
    ], n_seg=20, axis="z", smooth=True)
    damp.save_obj(mesh_dir / "gimbal_damper.obj")

    # 3. Curved CNC Aluminum Roll U-Yoke (Sweeps cleanly from rear roll motor to both pitch bearings!)
    yoke = ObjMeshBuilder()
    # Rear cross-arm spanning Y = [-0.044, +0.044]
    yoke.add_chamfered_box((-0.024, 0.0, 0.002), (0.007, 0.044, 0.0065), bevel=0.0020)
    # Two curved sweeping side arms from rear cross-bar forward & down to pitch axis (0.008, ±0.043, -0.024)
    for sy in (-1.0, 1.0):
        arm_curve = np.array([
            [-0.024, sy * 0.040,  0.002],
            [-0.020, sy * 0.043, -0.008],
            [-0.009, sy * 0.043, -0.019],
            [ 0.008, sy * 0.042, -0.024],
        ])
        yoke.add_swept_tube(arm_curve, radius=0.0052, n_ring=14, cap_ends=True)
    yoke.save_obj(mesh_dir / "gimbal_roll_yoke.obj")

    # 4. Brushless Gimbal Motor Drum (for roll axis and pitch axis joints)
    gmot = ObjMeshBuilder()
    gmot.add_lathe([
        (0.0001, -0.008),
        (0.0135, -0.008),
        (0.0148, -0.006),
        (0.0148,  0.006),
        (0.0130,  0.008),
        (0.0090,  0.009),
        (0.0001,  0.009),
    ], n_seg=28, axis="x", smooth=True)
    gmot.save_obj(mesh_dir / "gimbal_motor_drum.obj")

    # 5. Sculpted Aerospace Dual-Sensor Turret Body (EO + LWIR Housing with Side Cooling Fins)
    turret = ObjMeshBuilder()
    turret.add_chamfered_box((0.0, 0.0, 0.0), (0.032, 0.037, 0.024), bevel=0.0065)
    # Recessed optical faceplate collar on +X front
    turret.add_chamfered_box((0.030, 0.0, 0.0), (0.004, 0.033, 0.020), bevel=0.0020)
    # Side vertical cooling ribs on top/rear of camera turret
    for k in range(-3, 4):
        turret.add_chamfered_box((-0.004, k * 0.0085, 0.0245), (0.020, 0.0016, 0.0022), bevel=0.0005)
    turret.save_obj(mesh_dir / "gimbal_pitch_turret.obj")

    # 6. Stepped EO Optical Zoom Barrel + Concave/Convex Sapphire Glass Element
    eo_bar = ObjMeshBuilder()
    eo_bar.add_lathe([
        (0.0175, 0.000),
        (0.0185, 0.002),
        (0.0185, 0.009),
        (0.0168, 0.011),
        (0.0168, 0.018),
        (0.0155, 0.020),
        (0.0135, 0.020),
        (0.0128, 0.015),
    ], n_seg=36, axis="x", smooth=True)
    eo_bar.save_obj(mesh_dir / "eo_lens_barrel.obj")

    eo_glass = ObjMeshBuilder()
    eo_glass.add_lathe([
        (0.0130, 0.0155),
        (0.0105, 0.0176),
        (0.0065, 0.0190),
        (0.0001, 0.0196),
    ], n_seg=32, axis="x", smooth=True)
    eo_glass.save_obj(mesh_dir / "eo_lens_glass.obj")

    # 7. Stepped LWIR Germanium Thermal Barrel + Curved Gold Germanium Optic
    lw_bar = ObjMeshBuilder()
    lw_bar.add_lathe([
        (0.0150, 0.000),
        (0.0160, 0.002),
        (0.0160, 0.008),
        (0.0145, 0.010),
        (0.0145, 0.016),
        (0.0132, 0.0175),
        (0.0112, 0.0175),
        (0.0105, 0.0135),
    ], n_seg=36, axis="x", smooth=True)
    lw_bar.save_obj(mesh_dir / "lwir_lens_barrel.obj")

    lw_glass = ObjMeshBuilder()
    lw_glass.add_lathe([
        (0.0108, 0.0138),
        (0.0085, 0.0158),
        (0.0050, 0.0170),
        (0.0001, 0.0176),
    ], n_seg=32, axis="x", smooth=True)
    lw_glass.save_obj(mesh_dir / "lwir_lens_glass.obj")


def build_landing_gear_meshes(mesh_dir: Path):
    """Build CNC T-joint elbow clamps and ribbed rubber shock-absorbing skid foot pads."""
    # CNC T-Joint Clamp connecting leg tube to horizontal skid tube
    tj = ObjMeshBuilder()
    tj.add_lathe([
        (0.0102, -0.016),
        (0.0135, -0.014),
        (0.0135,  0.014),
        (0.0102,  0.016),
    ], n_seg=24, axis="x", smooth=True)
    tj.add_lathe([
        (0.0118, 0.002),
        (0.0118, 0.018),
        (0.0092, 0.022),
    ], n_seg=20, axis="z", smooth=True)
    tj.save_obj(mesh_dir / "skid_tjoint.obj")

    # Curved Ribbed Shock-Absorbing Rubber Skid End-Cap Foot
    foot = ObjMeshBuilder()
    foot.add_lathe([
        (0.0100, -0.022),
        (0.0138, -0.019),
        (0.0142, -0.010),
        (0.0128, -0.006),
        (0.0142, -0.002),
        (0.0142,  0.010),
        (0.0125,  0.018),
        (0.0075,  0.023),
        (0.0001,  0.025),
    ], n_seg=24, axis="x", smooth=True)
    foot.save_obj(mesh_dir / "skid_foot.obj")


def build_hillside_vegetation_meshes(mesh_dir: Path):
    """Build lightweight 3D Hong Kong hillside pine/eucalyptus trunk and tiered foliage meshes."""
    trunk = ObjMeshBuilder()
    trunk.add_lathe([
        (0.090, 0.00),
        (0.068, 0.35),
        (0.042, 0.80),
        (0.015, 1.05),
    ], n_seg=10, axis="z", smooth=True)
    trunk.save_obj(mesh_dir / "tree_trunk.obj")

    # 3 organic jagged foliage tiers (reads cleanly as subtropical HK country-park pines/scrub!)
    canopy = ObjMeshBuilder()
    rng = np.random.default_rng(19)
    tiers = [
        (0.65, 0.55, 1.15),   # (z_base, r_max, z_top)
        (1.00, 0.45, 1.55),
        (1.38, 0.30, 1.92),
    ]
    for z_b, r_m, z_t in tiers:
        n_s = 12
        ang = np.linspace(0.0, 2.0 * math.pi, n_s, endpoint=False)
        radii = r_m * (0.86 + 0.28 * rng.random(n_s))
        z_mid = z_b + 0.22 * (z_t - z_b)
        ring_bot = [(0.55 * radii[k] * math.cos(ang[k]), 0.55 * radii[k] * math.sin(ang[k]), z_b) for k in range(n_s)]
        ring_mid = [(radii[k] * math.cos(ang[k]), radii[k] * math.sin(ang[k]), z_mid) for k in range(n_s)]
        apex = (float(rng.normal(0, 0.03)), float(rng.normal(0, 0.03)), z_t)
        base_c = (0.0, 0.0, z_b)
        for k in range(n_s):
            k1 = (k + 1) % n_s
            canopy.add_flat_tri(ring_mid[k], ring_mid[k1], apex)
            canopy.add_flat_quad(ring_bot[k], ring_bot[k1], ring_mid[k1], ring_mid[k])
            canopy.add_flat_tri(base_c, ring_bot[k1], ring_bot[k])
    canopy.save_obj(mesh_dir / "tree_canopy.obj")


def generate_hk_hillside_texture(out_png: Path, eval_z_fn, half_xy: float = 25.0):
    """
    Generate a 1024x1024 realistic Hong Kong Country Park autumn-winter aerial terrain texture
    aligned 1-to-1 with the <hfield> DEM:
      - Subtropical valley forest greens -> autumn dry grass ridges -> steep granite outcrops
      - Multi-octave procedural fBm foliage & rock noise + dirt country-park hiking trail
    """
    size = 1024
    xs = np.linspace(-half_xy, half_xy, size)
    ys = np.linspace(-half_xy, half_xy, size)
    XX, YY = np.meshgrid(xs, ys)
    Z = eval_z_fn(XX, YY)
    z_norm = np.clip((Z - Z.min()) / max(float(Z.max() - Z.min()), 1e-6), 0.0, 1.0)

    # Terrain slope magnitude for exposed Hong Kong granite outcrops
    dz_dy, dz_dx = np.gradient(Z, 2.0 * half_xy / size)
    slope = np.hypot(dz_dx, dz_dy)

    # Fast deterministic multi-octave smooth value noise (fBm)
    rng = np.random.default_rng(2026)
    fbm = np.zeros((size, size), dtype=np.float32)
    amp_sum = 0.0
    for grid_n, amp in ((16, 0.45), (32, 0.28), (64, 0.16), (128, 0.08), (256, 0.03)):
        coarse = rng.random((grid_n, grid_n), dtype=np.float32)
        up = np.asarray(Image.fromarray((coarse * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
        fbm += amp * up
        amp_sum += amp
    fbm /= amp_sum

    # Second independent noise channel for dry grass vs shrub mottling
    mottle = np.zeros((size, size), dtype=np.float32)
    for grid_n, amp in ((24, 0.6), (72, 0.4)):
        coarse = rng.random((grid_n, grid_n), dtype=np.float32)
        up = np.asarray(Image.fromarray((coarse * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
        mottle += amp * up

    # Natural HK Country Park autumn-winter palette (RGB 0..255)
    col_valley = np.array([38.0, 62.0, 34.0])      # Deep subtropical valley woodland
    col_shrub  = np.array([58.0, 76.0, 42.0])      # Mid-slope hillside scrubland
    col_dry    = np.array([112.0, 100.0, 58.0])    # Dry autumn hillside grass (high fire fuel!)
    col_rock   = np.array([108.0, 104.0, 96.0])    # Exposed HK granite outcrop
    col_trail  = np.array([138.0, 118.0, 86.0])    # Country-park dirt footpath

    # Blend valley -> shrub -> dry autumn upland grass based on elevation + organic noise
    h_mix = np.clip(z_norm * 1.15 + 0.35 * (fbm - 0.5), 0.0, 1.0)
    w_mid = np.clip((h_mix - 0.18) / 0.35, 0.0, 1.0)[..., None]
    w_dry = np.clip((h_mix - 0.45) / 0.42 + 0.35 * (mottle - 0.48), 0.0, 1.0)[..., None]

    rgb = col_valley * (1.0 - w_mid) + col_shrub * w_mid
    rgb = rgb * (1.0 - w_dry) + col_dry * w_dry

    # Blend exposed granite rock on steeper slopes
    w_rock = np.clip((slope - 0.24) / 0.22 + 0.25 * (fbm - 0.55), 0.0, 0.72)[..., None]
    rgb = rgb * (1.0 - w_rock) + col_rock * w_rock

    # Add fine micro-grain & subtle topographic contour shading
    grain = (fbm - 0.5)[..., None] * 34.0 + (mottle - 0.5)[..., None] * 18.0
    rgb = rgb + grain

    # Subtle winding country-park hiking trail curving from valley swap pad (-19, -19) past south flank
    trail_y = -17.0 + 0.62 * (XX + 19.0) + 4.8 * np.sin((XX + 16.0) * 0.17) - 3.5 * np.exp(-((XX - 5.0) / 10.0) ** 2)
    dist_trail = np.abs(YY - trail_y)
    trail_mask = np.clip(1.0 - dist_trail / 0.95, 0.0, 1.0) * np.clip((XX + 20.0) / 4.0, 0.0, 1.0)
    rgb = rgb * (1.0 - 0.65 * trail_mask[..., None]) + col_trail * (0.65 * trail_mask[..., None])

    # Flip vertically to align row 0 (+Y) identically with hk_hillside_hfield.png
    rgb_img = np.flipud(np.clip(rgb, 0, 255).astype(np.uint8))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_img, mode="RGB").save(out_png)


def generate_all_uav_assets(assets_dir: Path):
    mesh_dir = assets_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    generate_highres_textures(assets_dir)
    build_chassis_plates(mesh_dir)
    build_propeller_meshes(mesh_dir, prop_r=0.175)
    build_motor_meshes(mesh_dir)
    build_arm_hardware_meshes(mesh_dir)
    build_avionics_and_sensors_meshes(mesh_dir)
    build_gimbal_meshes(mesh_dir)
    build_landing_gear_meshes(mesh_dir)
    build_hillside_vegetation_meshes(mesh_dir)

    # Also sync self-contained SimReady .mjz-ready asset package (`assets/hk_hillfire_uav/`)
    simready_dir = assets_dir / "hk_hillfire_uav"
    sr_meshes = simready_dir / "meshes"
    sr_textures = simready_dir / "textures"
    sr_meshes.mkdir(parents=True, exist_ok=True)
    generate_pbr_textures(sr_textures)
    for obj_f in sorted(mesh_dir.glob("*.obj")):
        if not obj_f.name.startswith("tree_"):
            (sr_meshes / obj_f.name).write_bytes(obj_f.read_bytes())

    obj_files = sorted(mesh_dir.glob("*.obj"))
    total_kb = sum(f.stat().st_size for f in obj_files) / 1024.0
    print(f"Generated {len(obj_files)} industrial CAD OBJ meshes ({total_kb:.1f} KB total) + full multi-layer PBR textures in {assets_dir} & {simready_dir}")


if __name__ == "__main__":
    generate_all_uav_assets(Path(__file__).resolve().parent / "assets")
