#!/usr/bin/env python3
"""
Fetch and cache 1:1 real-world Hong Kong Clear Water Bay Country Park (香港清水灣郊野公園)
elevation DEM (AWS Terrarium z15) and aerial satellite orthophoto (Esri World Imagery z15/z16).

Region covers:
  - High Junk Peak (釣魚翁, 344 m): 22.2958°N, 114.2858°E
  - Miu Tsai Tun (廟仔墩, 333 m): 22.3005°N, 114.2855°E
  - Tai Au Mun (大坳門) Launch Pad & Clear Water Bay Road: 22.2905°N, 114.2940°E
  - Clear Water Bay Peninsula coastline & dense subtropical woodland valleys
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# Exact Clear Water Bay Country Park 1:1 bounding box (~1.65 km x 1.65 km)
LAT_MIN, LAT_MAX = 22.2855, 22.3005
LON_MIN, LON_MAX = 114.2815, 114.2977

OUT_DIR = Path(__file__).resolve().parent / "cwb_data"
CACHE_DIR = OUT_DIR / "tile_cache"


def latlon_to_tile_f(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    xf = (lon + 180.0) / 360.0 * n
    yf = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return xf, yf


def download_tile(url: str, cache_path: Path, retries: int = 5) -> Image.Image:
    if cache_path.exists() and cache_path.stat().st_size > 100:
        return Image.open(cache_path).convert("RGB")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            cache_path.write_bytes(raw)
            return im
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def fetch_mosaic(lat_min: float, lat_max: float, lon_min: float, lon_max: float, z: int, tag: str, url_tmpl: str) -> Image.Image:
    x0f, y1f = latlon_to_tile_f(lat_min, lon_min, z)
    x1f, y0f = latlon_to_tile_f(lat_max, lon_max, z)
    x0, x1 = int(math.floor(x0f)), int(math.floor(x1f))
    y0, y1 = int(math.floor(y0f)), int(math.floor(y1f))
    w_t, h_t = x1 - x0 + 1, y1 - y0 + 1
    print(f"[{tag}] Fetching {w_t}x{h_t} tiles at z={z} (x={x0}..{x1}, y={y0}..{y1})...")
    mosaic = Image.new("RGB", (w_t * 256, h_t * 256))
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            url = url_tmpl.format(z=z, x=tx, y=ty)
            cpath = CACHE_DIR / f"{tag}_z{z}_{tx}_{ty}.img"
            tile = download_tile(url, cpath)
            mosaic.paste(tile, ((tx - x0) * 256, (ty - y0) * 256))
    px0 = int(round((x0f - x0) * 256))
    px1 = int(round((x1f - x0) * 256))
    py0 = int(round((y0f - y0) * 256))
    py1 = int(round((y1f - y0) * 256))
    return mosaic.crop((px0, py0, px1, py1))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dem_im = fetch_mosaic(
        LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, 15, "terrarium",
        "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png",
    )
    sat_im = fetch_mosaic(
        LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, 16, "esri_sat",
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    )

    arr = np.asarray(dem_im, dtype=np.float32)
    elev_raw = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
    sea_mask = elev_raw <= 1.0
    elev = np.maximum(0.0, elev_raw)

    # Compute exact real-world metric dimensions (1:1 scale!)
    lat_mid = 0.5 * (LAT_MIN + LAT_MAX)
    size_ns_m = (LAT_MAX - LAT_MIN) * 110_740.0
    size_ew_m = (LON_MAX - LON_MIN) * 111_320.0 * math.cos(math.radians(lat_mid))
    print(f"Real 1:1 Clear Water Bay extent: EW={size_ew_m:.1f} m x NS={size_ns_m:.1f} m, elev=0..{elev.max():.1f} m")

    np.save(OUT_DIR / "cwb_elev_m.npy", elev.astype(np.float32))
    np.save(OUT_DIR / "cwb_sea_mask.npy", sea_mask)
    sat_2048 = sat_im.resize((2048, 2048), Image.LANCZOS)
    sat_2048.save(OUT_DIR / "cwb_sat_2048.png")

    meta = {
        "name": "Clear Water Bay Country Park, Sai Kung, Hong Kong",
        "lat_min": LAT_MIN,
        "lat_max": LAT_MAX,
        "lon_min": LON_MIN,
        "lon_max": LON_MAX,
        "size_ew_m": round(size_ew_m, 2),
        "size_ns_m": round(size_ns_m, 2),
        "elev_min_m": round(float(elev.min()), 2),
        "elev_max_m": round(float(elev.max()), 2),
        "dem_shape": list(elev.shape),
        "sat_shape": [2048, 2048],
    }
    (OUT_DIR / "cwb_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Save diagnostic map with MuJoCo [-40..+40] local grid overlay so we can pick exact landmarks!
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), dpi=170)
    axes[0].imshow(sat_2048, extent=[-40, 40, -40, 40])
    axes[0].set_title("Clear Water Bay Country Park (1:1 Sat, Local Grid [-40..40])")
    axes[0].set_xlabel("Local East X (1 unit = ~20.8 m)")
    axes[0].set_ylabel("Local North Y (1 unit = ~20.8 m)")
    axes[0].grid(True, which="both", color="yellow", alpha=0.45, linewidth=0.7)
    axes[0].set_xticks(np.arange(-40, 41, 10))
    axes[0].set_yticks(np.arange(-40, 41, 10))

    im1 = axes[1].imshow(elev, extent=[-40, 40, -40, 40], cmap="terrain")
    xs = np.linspace(-40, 40, elev.shape[1])
    ys = np.linspace(40, -40, elev.shape[0])
    axes[1].contour(xs, ys, elev, levels=np.arange(0, 360, 30), colors="k", linewidths=0.5, alpha=0.55)
    axes[1].set_title(f"Clear Water Bay 1:1 Real DEM (0 - {elev.max():.0f} m)")
    axes[1].grid(True, color="white", alpha=0.35)
    axes[1].set_xticks(np.arange(-40, 41, 10))
    axes[1].set_yticks(np.arange(-40, 41, 10))
    plt.colorbar(im1, ax=axes[1], label="Elevation (m)")

    # Project key known HK landmarks onto [-40..40]
    def ll_to_local(lat, lon):
        x = -40.0 + 80.0 * (lon - LON_MIN) / (LON_MAX - LON_MIN)
        y = -40.0 + 80.0 * (lat - LAT_MIN) / (LAT_MAX - LAT_MIN)
        return x, y

    landmarks = [
        ("High Junk Peak (344m)", 22.2958, 114.2858, "r*"),
        ("Tai Au Mun (Start)", 22.2902, 114.2932, "co"),
        ("CWB Visitor Ctr", 22.2920, 114.2952, "ys"),
    ]
    for lbl, la, lo, mk in landmarks:
        lx, ly = ll_to_local(la, lo)
        for ax in axes:
            ax.plot(lx, ly, mk, ms=9, label=f"{lbl} ({lx:.1f},{ly:.1f})")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    preview_out = Path(__file__).resolve().parent / "outputs" / "cwb_dem_sat_preview.png"
    preview_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview_out, dpi=170)
    plt.close(fig)
    print("Saved diagnostic map:", preview_out)


if __name__ == "__main__":
    main()
