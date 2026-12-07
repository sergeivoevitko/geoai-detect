"""Run one detection job described by a JSON file and write a File Geodatabase.

Used by the ArcGIS Pro toolbox (arcgis/GeoAI Detect.pyt), which runs this in the GeoAI Detect
Python environment so that ArcGIS Pro's own Python is never changed:

    python -m geoai.runner job.json

Job file:
{
  "source": {"kind": "file", "path": "C:/.../clip.tif"}                       local raster
          | {"kind": "wmts", "url": ".../WMTSCapabilities.xml", "layer": ""}  tiled service
          | {"kind": "arcgis", "url": "https://.../MapServer" | ".../ImageServer"}
          | {"kind": "xyz", "url": "https://.../{z}/{x}/{y}.png"}
          | {"kind": "wms", "url": "...", "layer": "...", "crs": "EPSG:2039"}
          | {"kind": "tiles", "paths": ["tile_000_000.tif", ...]}  rendered by ArcGIS Pro,
  "area_wkt": "POLYGON ((...))",  "area_crs": "EPSG:2039" or WKT,
  "gsd": 0.15,                                    m/px to download services at
  "classes": ["building", "road", "tree", "solar panel"],
  "options": {"centerlines": true, "sidewalks": true, "crosswalks": true, "parking": true,
              "legacy_roads": false, "use_sam3": false, "fast": false},
  "out_dir": "C:/.../results", "name": "geoai_results",
  "target_crs": optional, default = the imagery's CRS
}

Prints "PROGRESS <0..1> <message>" lines while working and finally
"RESULT {json}" (gdb path, layer names and counts) or "ERROR <message>".
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

MARGIN_M = 20.0
OBJECT_CLASSES = {"building", "solar panel", "parking"}     # kept whole if their centre is inside


def _say(kind: str, text: str):
    sys.stdout.write(f"{kind} {text}\n")
    sys.stdout.flush()


def progress(p: float, msg: str):
    _say("PROGRESS", f"{max(0.0, min(1.0, float(p))):.3f} {msg}")


def _area(job):
    from pyproj import CRS
    from shapely import wkt
    g = wkt.loads(job["area_wkt"]).buffer(0)
    if g.is_empty or g.area <= 0:
        raise ValueError("The area polygon is empty.")
    return g, CRS.from_user_input(job["area_crs"])


def _to_crs(geom, src, dst):
    import shapely
    from pyproj import Transformer
    if src == dst:
        return geom
    t = Transformer.from_crs(src, dst, always_xy=True)
    return shapely.transform(geom, lambda xy: __import__("numpy").column_stack(t.transform(xy[:, 0], xy[:, 1])))


def _metre_margin(crs) -> float:
    """MARGIN_M in the units of crs (degrees for geographic CRSs)."""
    if crs.is_geographic:
        return MARGIN_M / 111320.0
    f = crs.axis_info[0].unit_conversion_factor if crs.axis_info else 1.0
    return MARGIN_M / (f or 1.0)


def prepare_imagery(job, area, area_crs, workdir: str) -> str:
    """GeoTIFF covering the area (+ margin) in the imagery's own CRS."""
    import rasterio
    from pyproj import CRS
    from rasterio.windows import from_bounds
    from . import sources

    s = job["source"]
    gsd = float(job.get("gsd") or 0.15)
    out = os.path.join(workdir, "aoi.tif")
    if s["kind"] == "file":
        with rasterio.open(s["path"]) as src:
            crs = CRS.from_user_input(src.crs)
            a = _to_crs(area, area_crs, crs).buffer(_metre_margin(crs))
            l, b, r, t = a.bounds
            bb = (max(l, src.bounds.left), max(b, src.bounds.bottom), min(r, src.bounds.right), min(t, src.bounds.top))
            if bb[0] >= bb[2] or bb[1] >= bb[3]:
                raise ValueError("The area does not overlap the imagery.")
            win = from_bounds(*bb, transform=src.transform).round_offsets().round_lengths()
            prof = src.profile.copy()
            prof.update(driver="GTiff", width=win.width, height=win.height, transform=src.window_transform(win),
                        compress="deflate", tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
            prof.pop("photometric", None)
            with rasterio.open(out, "w", **prof) as dst:
                dst.write(src.read(window=win))
        return out

    if s["kind"] == "tiles":
        # tiles rendered from the ArcGIS Pro map view (GeoTIFF tags): stitch by georeference
        from rasterio.merge import merge
        srcs = [rasterio.open(t) for t in s["paths"]]
        try:
            bands = min(min(d.count for d in srcs), 3)
            mosaic, tr = merge(srcs, indexes=list(range(1, bands + 1)), method="first")
            crs = srcs[0].crs
        finally:
            for d in srcs:
                d.close()
        if bands == 1:
            mosaic = mosaic.repeat(3, axis=0)
        with rasterio.open(out, "w", driver="GTiff", width=mosaic.shape[2], height=mosaic.shape[1], count=3,
                           dtype="uint8", crs=crs, transform=tr, compress="deflate", tiled=True,
                           blockxsize=512, blockysize=512, photometric="RGB", BIGTIFF="IF_SAFER") as dst:
            dst.write(mosaic[:3].astype("uint8"))
        return out

    wgs = CRS.from_epsg(4326)
    bbox = _to_crs(area, area_crs, wgs).buffer(MARGIN_M / 111320.0).bounds
    progress(0.01, "Downloading imagery for the area…")
    if s["kind"] == "wmts":
        return sources.fetch_wmts(s["url"], tuple(bbox), gsd, out, layer=s.get("layer") or None)
    if s["kind"] == "xyz":
        z = sources.zoom_for_gsd(gsd, (bbox[1] + bbox[3]) / 2)
        return sources.fetch_xyz(s["url"], tuple(bbox), z, out)
    if s["kind"] == "wms":
        crs = CRS.from_user_input(s.get("crs") or "EPSG:3857")
        bb = _to_crs(area, area_crs, crs).buffer(_metre_margin(crs)).bounds
        return sources.fetch_wms(s["url"], s["layer"], bb, crs.to_string(), gsd, out)
    if s["kind"] == "arcgis":
        info = sources.arcgis_service_info(s["url"])
        base = s["url"].split("?")[0].rstrip("/")
        # cached map services: use their tiles (WMTS), exactly like the standalone app
        if info.get("singleFusedMapCache") and info.get("tileInfo"):
            try:
                return sources.fetch_wmts(base + "/WMTS/1.0.0/WMTSCapabilities.xml", tuple(bbox), gsd, out)
            except Exception:
                pass                                    # fall back to the export endpoint
        sr = info.get("spatialReference") or info.get("extent", {}).get("spatialReference") or {}
        code = sr.get("latestWkid") or sr.get("wkid")
        crs = CRS.from_epsg(code) if code else (CRS.from_wkt(sr["wkt"]) if sr.get("wkt") else CRS.from_epsg(3857))
        if crs.is_geographic:
            crs = CRS.from_epsg(3857)
        bb = _to_crs(area, area_crs, crs).buffer(_metre_margin(crs)).bounds
        return sources.fetch_arcgis_export(s["url"], bb, crs.to_wkt(), gsd, out)
    raise ValueError(f"unknown imagery source kind {s['kind']!r}")


def clip_to_area(feats, area):
    """Objects (buildings, panels, lots): kept whole if their centre is inside the area.
    Surfaces and lines (roads, sidewalks, trees, centerlines): cut exactly at the area edge."""
    out = []
    for f in feats:
        g = f["geometry"]
        if f["label"] in OBJECT_CLASSES:
            if area.contains(g.representative_point()):
                out.append(f)
            continue
        if not g.intersects(area):
            continue
        c = g.intersection(area)
        parts = [c] if c.geom_type in ("Polygon", "LineString") else \
                [p for p in getattr(c, "geoms", []) if p.geom_type == g.geom_type]
        for p in parts:
            if p.is_empty or (p.geom_type == "Polygon" and p.area < 1.0) or (p.geom_type == "LineString" and p.length < 1.0):
                continue
            out.append({**f, "geometry": p})
    return out


def run(job: dict) -> dict:
    import tempfile
    from pyproj import CRS
    from .export import write_layers
    from .models import sam3_available
    from .pipeline import DetectOptions, detect_image
    from .raster import GeoImage

    t0 = time.time()
    opt_flags = {"centerlines": True, "sidewalks": True, "crosswalks": True, "parking": True,
                 "legacy_roads": False, "use_sam3": False, "fast": False, **(job.get("options") or {})}
    classes = list(job.get("classes") or [])
    if not classes:
        raise ValueError("Choose at least one thing to detect.")
    area, area_crs = _area(job)
    workdir = job.get("work_dir") or tempfile.mkdtemp(prefix="geoai_")
    os.makedirs(workdir, exist_ok=True)

    path = prepare_imagery(job, area, area_crs, workdir)
    img = GeoImage(path)
    crs = CRS.from_user_input(img.crs)
    use_sam3 = bool(opt_flags["use_sam3"])
    if use_sam3 and not sam3_available():
        progress(0.04, "SAM 3 is not installed: running without it")
        use_sam3 = False
    opt = DetectOptions(classes=classes, engine="hybrid", overlap=170, tta=not opt_flags["fast"],
                        sidewalks=bool(opt_flags["sidewalks"]), crosswalks=bool(opt_flags["crosswalks"]),
                        road_model="legacy" if opt_flags["legacy_roads"] else "tile2net", use_sam3=use_sam3)
    from .models import DEVICE
    if DEVICE == "cuda":
        import torch
        progress(0.05, f"Running on GPU: {torch.cuda.get_device_name(0)}")
    else:
        progress(0.05, "Running on CPU (no NVIDIA GPU with CUDA found)")
    progress(0.05, "Loading AI models…")
    feats = detect_image(img, opt, lambda p, m: progress(0.05 + 0.9 * p, m))
    if not opt_flags["centerlines"]:
        feats = [f for f in feats if not f["label"].endswith("_centerline")]
    if not opt_flags["parking"]:
        feats = [f for f in feats if f["label"] != "parking"]
    feats = clip_to_area(feats, _to_crs(area, area_crs, crs))
    for f in feats:
        f["crs"] = crs.to_wkt()

    progress(0.97, "Writing the geodatabase…")
    target = job.get("target_crs") or crs.to_wkt()
    name = job.get("name") or "geoai_results"
    fmt = job.get("format", "gdb")                       # "gpkg": the ArcGIS toolbox builds the gdb itself
    written = write_layers(feats, target, job["out_dir"], name, formats=(fmt,))
    counts: dict[str, int] = {}
    from .export import _layer_name
    for f in feats:
        k = _layer_name(f["label"])
        counts[k] = counts.get(k, 0) + 1
    progress(1.0, f"Found {len(feats)} objects in {int(time.time() - t0)} s")
    return {"gdb": written[0] if written else None, "format": fmt, "layers": counts, "seconds": int(time.time() - t0),
            "imagery_crs": crs.to_wkt(), "sam3_used": use_sam3}


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if not argv:
        print(__doc__)
        return 1
    try:
        with open(argv[0], encoding="utf-8") as f:
            job = json.load(f)
        res = run(job)
        _say("RESULT", json.dumps(res))
        return 0
    except Exception as ex:
        traceback.print_exc(file=sys.stderr)
        _say("ERROR", f"{type(ex).__name__}: {ex}".replace("\n", " "))
        return 2


if __name__ == "__main__":
    sys.exit(main())
