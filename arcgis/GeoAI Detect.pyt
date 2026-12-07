# -*- coding: utf-8 -*-
"""GeoAI Detect for ArcGIS Pro (3.3 or newer).

The AI models run in the GeoAI Detect Python environment (the .venv folder created by
install.bat), not in ArcGIS Pro's Python, so Pro's own environment is never changed. This
toolbox prepares the imagery and the area with arcpy, starts the engine
(python -m geoai.runner job.json), shows its progress and adds the results to the map.

Engine location, first match wins:
  1. environment variable GEOAI_PYTHON (full path of python.exe)
  2. "python" in engine.json next to this toolbox
  3. ..\\.venv\\Scripts\\python.exe relative to this toolbox (the default install)
"""
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

import arcpy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MARGIN_M = 20.0

# environment variables of ArcGIS Pro's own Python/GDAL that must not leak into the engine
_PRO_ENV = ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE", "GDAL_DATA", "GDAL_DRIVER_PATH",
            "PROJ_LIB", "PROJ_DATA", "PROJ_NETWORK", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PYTHON_EXE",
            "CONDA_SHLVL", "CONDA_EXE", "ARCGISPRO_PYTHON")


def engine_python():
    p = os.environ.get("GEOAI_PYTHON")
    if p and os.path.isfile(p):
        return p
    cfg = os.path.join(HERE, "engine.json")
    if os.path.isfile(cfg):
        try:
            with open(cfg, encoding="utf-8") as f:
                p = json.load(f).get("python")
            if p and os.path.isfile(p):
                return p
        except Exception:
            pass
    for p in (os.path.join(ROOT, ".venv", "Scripts", "python.exe"), os.path.join(ROOT, ".venv", "bin", "python")):
        if os.path.isfile(p):
            return p
    return None


def engine_env():
    env = {k: v for k, v in os.environ.items() if k.upper() not in _PRO_ENV}
    path = env.get("PATH", "").split(os.pathsep)
    env["PATH"] = os.pathsep.join(p for p in path if "\\arcgis\\pro\\" not in p.lower())   # Pro's own GDAL/Python DLLs
    # leave two processor cores to ArcGIS Pro so it stays responsive while the engine works
    env.setdefault("GEOAI_THREADS", str(max(1, (os.cpu_count() or 4) - 2)))
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


_TRACE = [None]


def trace(msg):
    """Append a time-stamped step to steps.log in the run folder (survives an ArcGIS Pro crash)."""
    if _TRACE[0]:
        try:
            with open(_TRACE[0], "a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S ") + msg + "\n")
        except OSError:
            pass


def run_engine(args, label, log_path, start=0, span=100):
    """Run the engine, mirror its PROGRESS lines in Pro's progress bar, honour Cancel.
    Returns (returncode, result dict or None, error text or None)."""
    py = engine_python()
    if not py:
        raise RuntimeError("The GeoAI Detect engine was not found. Run install.bat in the GeoAI Detect folder "
                           "first, or set GEOAI_PYTHON to its python.exe.")
    flags = 0x08000000 if sys.platform == "win32" else 0      # CREATE_NO_WINDOW
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen([py, "-u"] + args, cwd=ROOT, env=engine_env(), stdout=subprocess.PIPE,
                            stderr=log, stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                            errors="replace", creationflags=flags)
    lines = queue.Queue()

    def reader():
        for line in proc.stdout:
            lines.put(line.rstrip("\n"))
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    result, error, last = None, None, ""
    arcpy.SetProgressor("step", label, 0, 100, 1)
    while True:
        if getattr(arcpy.env, "isCancelled", False):
            proc.kill()
            log.close()
            raise RuntimeError("Cancelled")
        try:
            line = lines.get(timeout=0.5)
        except queue.Empty:
            continue
        if line is None:
            break
        if line.startswith("PROGRESS "):
            parts = line.split(" ", 2)
            try:
                p = float(parts[1])
            except ValueError:
                continue
            msg = parts[2] if len(parts) > 2 else ""
            if msg.startswith("Running on "):
                arcpy.AddMessage(msg)
            arcpy.SetProgressorPosition(int(start + span * p))
            if msg and msg != last:
                arcpy.SetProgressorLabel(msg)
                trace(f"engine {p:.2f} {msg}")
                last = msg
        elif line.startswith("RESULT "):
            result = json.loads(line[7:])
            trace("engine finished")
        elif line.startswith("ERROR "):
            error = line[6:]
        elif line.strip():
            arcpy.AddMessage(line)
    proc.wait()
    log.close()
    arcpy.ResetProgressor()
    return proc.returncode, result, error


def tail(path, n=12):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [l.rstrip() for l in f.readlines()[-n:] if "Warning" not in l]
    except Exception:
        return []


def find_layer(value):
    """The arcpy.mp Layer for a layer parameter value, or None (e.g. a dataset path)."""
    if hasattr(value, "isRasterLayer") or hasattr(value, "isWebLayer"):
        return value
    name = str(value)
    try:
        m = arcpy.mp.ArcGISProject("CURRENT").activeMap
        if m is not None:
            hits = [l for l in m.listLayers() if l.longName == name or l.name == name]
            if hits:
                return hits[0]
    except Exception:
        pass
    return None


def service_url(lyr):
    for get in (lambda: lyr.dataSource,
                lambda: lyr.connectionProperties.get("connection_info", {}).get("url"),
                lambda: lyr.connectionProperties.get("connection_info", {}).get("URL")):
        try:
            u = get()
            if u and str(u).lower().startswith("http"):
                return str(u)
        except Exception:
            pass
    try:
        u = re.search(r'https?://[^"\s]+', json.dumps(lyr.connectionProperties or {}))
        return u.group(0) if u else None
    except Exception:
        return None


def describe_source(value):
    """('raster', path-or-layer, spatial reference) for anything arcpy can read as a raster,
    ('service', url, None) for map / tile / WMTS / WMS service layers."""
    lyr = find_layer(value)
    if lyr is not None and getattr(lyr, "isRasterLayer", False):
        d = arcpy.Describe(lyr)
        return "raster", lyr, d.spatialReference
    if lyr is not None and (getattr(lyr, "isWebLayer", False) or getattr(lyr, "isBasemapLayer", False)):
        return "service", service_url(lyr), None
    try:
        d = arcpy.Describe(value)
        if getattr(d, "dataType", "") in ("RasterDataset", "RasterLayer", "MosaicDataset", "MosaicLayer",
                                          "ImageServiceLayer", "ImageService", "RasterBand"):
            return "raster", value, d.spatialReference
    except Exception:
        pass
    if lyr is not None:
        return "service", service_url(lyr), None          # no URL: rendered from the map
    raise ValueError("Choose a raster layer, an image service or a map / tile / WMTS / WMS service layer.")


def service_source(url):
    u = url.split("?")[0].rstrip("/")
    low = u.lower()
    if "wmtscapabilities" in low or "/wmts" in low or "service=wmts" in url.lower():
        if "wmtscapabilities" not in low and low.endswith("/wmts"):
            u += "/1.0.0/WMTSCapabilities.xml"
        return {"kind": "wmts", "url": u if "wmtscapabilities" in u.lower() else url, "layer": ""}
    if "{z}" in url.lower() or "{level}" in url.lower():
        return {"kind": "xyz", "url": url}
    if low.endswith("/mapserver") or low.endswith("/imageserver") or "/mapserver/" in low or "/imageserver/" in low:
        base = re.match(r"(.*/(MapServer|ImageServer))", u, re.I)
        return {"kind": "arcgis", "url": base.group(1) if base else u}
    if "service=wms" in url.lower() or "/wms" in low:
        raise ValueError("WMS layers are downloaded by rendering them from the map.")
    return {"kind": "arcgis", "url": u}


def _layer_and_parents(lyr, all_layers):
    keep = {id(lyr)}
    name = getattr(lyr, "longName", "")
    for l in all_layers:                               # group layers that contain it
        if getattr(l, "isGroupLayer", False) and name.startswith(l.longName + "\\"):
            keep.add(id(l))
    return keep


def render_from_map(lyr, area, gsd, work, tile_px=2000):
    """Export the area from the active map view as GeoTIFF tiles with only `lyr` visible.
    Works for anything ArcGIS Pro can draw (services with a login, WMS, layers without export)."""
    aprx = arcpy.mp.ArcGISProject("CURRENT")
    mv = aprx.activeView
    if mv is None or not hasattr(mv, "camera") or not hasattr(mv, "exportToTIFF"):
        raise RuntimeError("Rendering from the map needs an open map view: click on the map that contains "
                           "the imagery layer, then run the tool again.")
    m = mv.map
    all_layers = m.listLayers()
    if lyr is None or not any(l is lyr or l.longName == lyr.longName for l in all_layers):
        raise RuntimeError("The imagery layer must be in the active map to render it.")
    sr = m.spatialReference
    a = area.projectAs(sr)
    unit = getattr(sr, "metersPerUnit", 1.0) or 1.0
    if sr.type != "Projected":
        raise RuntimeError("Set the map's coordinate system to a projected one (e.g. Israel TM Grid) to render.")
    step_u = gsd / unit                                   # map units per pixel
    margin = MARGIN_M / unit
    e = a.extent
    x0 = (e.XMin - margin) // step_u * step_u          # snap to the pixel grid: tiles meet exactly
    y0 = (e.YMin - margin) // step_u * step_u
    x1, y1 = e.XMax + margin, e.YMax + margin
    tile_u = tile_px * step_u
    keep = _layer_and_parents(lyr, all_layers)
    vis = {id(l): l.visible for l in all_layers}
    cam = mv.camera
    saved = (cam.getExtent(), getattr(cam, "scale", None))
    paths = []
    try:
        for l in all_layers:
            try:
                l.visible = id(l) in keep
            except Exception:
                pass
        W = max(16, int(-(-(x1 - x0) // step_u)))         # whole pixels over the area
        H = max(16, int(-(-(y1 - y0) // step_u)))
        nx, ny = -(-W // tile_px), -(-H // tile_px)
        total = nx * ny
        arcpy.SetProgressor("step", f"Rendering imagery from the map ({total} tiles)…", 0, total, 1)
        for r in range(ny):
            for c in range(nx):
                if getattr(arcpy.env, "isCancelled", False):
                    raise RuntimeError("Cancelled")
                c0, r0 = c * tile_px, r * tile_px
                w, h = min(tile_px, W - c0), min(tile_px, H - r0)
                tx0, ty0 = x0 + c0 * step_u, y0 + r0 * step_u
                tx1, ty1 = tx0 + w * step_u, ty0 + h * step_u
                cam = mv.camera
                cam.setExtent(arcpy.Extent(tx0, ty0, tx1, ty1, spatial_reference=sr))
                mv.camera = cam
                path = os.path.join(work, f"render_{r:03d}_{c:03d}.tif")
                mv.exportToTIFF(path, width=w, height=h, world_file=False, color_mode="24-BIT_TRUE_COLOR",
                                geoTIFF_tags=True)
                paths.append(path)
                arcpy.SetProgressorPosition(len(paths))
    finally:
        for l in all_layers:
            try:
                l.visible = vis[id(l)]
            except Exception:
                pass
        try:
            cam = mv.camera
            cam.setExtent(saved[0])
            mv.camera = cam
        except Exception:
            pass
        arcpy.ResetProgressor()
    return {"kind": "tiles", "paths": paths}, a, sr


IMAGERY_EXT = (".gpkg", ".tif", ".tiff", ".tfw", ".aux.xml", ".ovr", ".tif.xml", ".pgw", ".jpg", ".png")


def remove_imagery(folder):
    """Delete the imagery of one run (downloaded / exported / rendered rasters); keep job.json and
    engine.log. Returns the number of bytes freed."""
    freed = 0
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(IMAGERY_EXT):
                path = os.path.join(root, f)
                try:
                    size = os.path.getsize(path)
                    os.remove(path)
                    freed += size
                except OSError:
                    pass                                 # still in use: removed with the next run
    return freed


def cleanup_old_runs(scratch, keep_imagery=False, keep_logs=20):
    """Remove leftover imagery of earlier runs (e.g. ArcGIS Pro closed mid-run) and keep only the
    last `keep_logs` run folders."""
    import shutil
    try:
        runs = sorted(d for d in os.listdir(scratch) if d.startswith("geoai_") and
                      os.path.isdir(os.path.join(scratch, d)))
    except OSError:
        return
    for d in runs[:-1]:
        if not keep_imagery:
            remove_imagery(os.path.join(scratch, d))
    for d in runs[:-keep_logs]:
        shutil.rmtree(os.path.join(scratch, d), ignore_errors=True)


def build_geodatabase(gpkg, layers, out_folder, name):
    """Create <out_folder>/<name>.gdb with ArcGIS Pro's own tools from the engine's GeoPackage, so the
    feature classes, extents and spatial indexes are written by ArcGIS itself."""
    arcpy.SetProgressor("default", "Writing the geodatabase…")
    gdb = os.path.join(out_folder, name + ".gdb")
    if arcpy.Exists(gdb):
        arcpy.management.Delete(gdb)
    arcpy.management.CreateFileGDB(out_folder, name + ".gdb")
    for k in layers:
        src = os.path.join(gpkg, "main." + k)
        if not arcpy.Exists(src):
            src = os.path.join(gpkg, k)
        arcpy.conversion.ExportFeatures(src, os.path.join(gdb, k))
    arcpy.ResetProgressor()
    return gdb


def area_geometry(area_param):
    geoms = [r[0] for r in arcpy.da.SearchCursor(area_param, ["SHAPE@"]) if r[0] is not None]
    if not geoms:
        raise ValueError("The area layer has no polygons (or none selected).")
    g = geoms[0]
    for x in geoms[1:]:
        g = g.union(x)
    return g


def crs_string(sr):
    code = getattr(sr, "factoryCode", 0) or getattr(sr, "PCSCode", 0) or getattr(sr, "GCSCode", 0)
    return f"EPSG:{code}" if code else sr.exportToString()


CLASSES = [("detect_buildings", "Buildings", "building", True),
           ("detect_roads", "Roads", "road", True),
           ("detect_trees", "Trees", "tree", True),
           ("detect_solar", "Solar panels", "solar panel", True)]
ROAD_OPTIONS = [("road_centerlines", "Road centerlines", "centerlines", True),
                ("road_sidewalks", "Sidewalks", "sidewalks", True),
                ("road_crosswalks", "Crosswalks", "crosswalks", True),
                ("road_parking", "Parking lots", "parking", True)]
RESOLUTIONS = {"15 cm": 0.15, "20 cm": 0.2, "30 cm": 0.3, "50 cm": 0.5}
METHODS = {"Automatic": "auto",
           "Download from the service (faster)": "download",
           "Render from the map (anything ArcGIS Pro can display)": "render"}


class Toolbox(object):
    def __init__(self):
        self.label = "GeoAI Detect"
        self.alias = "geoai"
        self.tools = [DetectFeatures, SetupSAM3]


class DetectFeatures(object):
    def __init__(self):
        self.label = "Detect Features"
        self.description = ("Detects buildings, roads (with centerlines, sidewalks, crosswalks and parking), trees "
                            "and solar panels in aerial imagery inside an area polygon, and writes them to a file "
                            "geodatabase in the imagery's coordinate system.")
        self.canRunInBackground = True

    def getParameterInfo(self):
        P = arcpy.Parameter
        imagery = P(displayName="Imagery", name="in_imagery", datatype=["GPRasterLayer", "DERasterDataset", "GPLayer"],
                    parameterType="Required", direction="Input")
        area = P(displayName="Area (polygon layer; selected polygons are used if any)", name="in_area",
                 datatype="GPFeatureLayer", parameterType="Required", direction="Input")
        area.filter.list = ["Polygon"]
        params = [imagery, area]
        for name, label, _, default in CLASSES:
            p = P(displayName=label, name=name, datatype="GPBoolean", parameterType="Optional",
                  direction="Input", category="What to detect")
            p.value = default
            params.append(p)
        for name, label, _, default in ROAD_OPTIONS:
            p = P(displayName=label, name=name, datatype="GPBoolean", parameterType="Optional",
                  direction="Input", category="Road layers")
            p.value = default
            params.append(p)
        sam3 = P(displayName="Use SAM 3 (more complete, slower)", name="use_sam3", datatype="GPBoolean",
                 parameterType="Optional", direction="Input", category="Models")
        sam3.value = False
        legacy = P(displayName="Use previous road model", name="legacy_roads", datatype="GPBoolean",
                   parameterType="Optional", direction="Input", category="Models")
        legacy.value = False
        fast = P(displayName="Fast mode (skip test-time augmentation)", name="fast", datatype="GPBoolean",
                 parameterType="Optional", direction="Input", category="Models")
        fast.value = False
        res = P(displayName="Download resolution for map / tile services", name="service_resolution",
                datatype="GPString", parameterType="Optional", direction="Input", category="Models")
        res.filter.type = "ValueList"
        res.filter.list = list(RESOLUTIONS)
        res.value = "15 cm"
        method = P(displayName="How to get imagery from map / tile / WMS services", name="service_method",
                   datatype="GPString", parameterType="Optional", direction="Input", category="Models")
        method.filter.type = "ValueList"
        method.filter.list = list(METHODS)
        method.value = "Automatic"
        out_folder = P(displayName="Output folder", name="out_folder", datatype="DEFolder",
                       parameterType="Required", direction="Input")
        out_name = P(displayName="Output geodatabase name", name="out_name", datatype="GPString",
                     parameterType="Required", direction="Input")
        out_name.value = "geoai_results"
        add_map = P(displayName="Add results to the map", name="add_to_map", datatype="GPBoolean",
                    parameterType="Optional", direction="Input")
        add_map.value = True
        out_gdb = P(displayName="Output geodatabase", name="out_gdb", datatype="DEWorkspace",
                    parameterType="Derived", direction="Output")
        keep = P(displayName="Keep the downloaded imagery (in ArcGIS Pro's scratch folder)", name="keep_imagery",
                 datatype="GPBoolean", parameterType="Optional", direction="Input", category="Models")
        keep.value = False
        return params + [sam3, legacy, fast, res, method, keep, out_folder, out_name, add_map, out_gdb]

    def isLicensed(self):
        return True

    def _p(self, parameters):
        return {p.name: p for p in parameters}

    def updateParameters(self, parameters):
        p = self._p(parameters)
        roads = bool(p["detect_roads"].value)
        for name, *_ in ROAD_OPTIONS:
            p[name].enabled = roads
        p["legacy_roads"].enabled = roads
        if p["out_name"].altered and p["out_name"].valueAsText:
            clean = re.sub(r"\.gdb$", "", p["out_name"].valueAsText.strip(), flags=re.I)
            clean = re.sub(r"[^A-Za-z0-9_]", "_", clean) or "geoai_results"
            if clean[0].isdigit():
                clean = "r_" + clean
            if clean != p["out_name"].valueAsText:
                p["out_name"].value = clean
        return

    def updateMessages(self, parameters):
        p = self._p(parameters)
        if not any(p[name].value for name, *_ in CLASSES):
            p["detect_buildings"].setErrorMessage("Choose at least one thing to detect.")
        if not engine_python():
            p["in_imagery"].setWarningMessage("The GeoAI Detect engine was not found. Run install.bat in the "
                                              "GeoAI Detect folder before running this tool.")
        if p["out_folder"].valueAsText and p["out_name"].valueAsText:
            gdb = os.path.join(p["out_folder"].valueAsText, p["out_name"].valueAsText + ".gdb")
            if os.path.exists(gdb):
                p["out_name"].setWarningMessage(f"{gdb} exists and will be replaced.")
        return

    def execute(self, parameters, messages):
        p = self._p(parameters)
        work = os.path.join(arcpy.env.scratchFolder, "geoai_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(work, exist_ok=True)
        _TRACE[0] = os.path.join(work, "steps.log")
        trace("start")
        cleanup_old_runs(arcpy.env.scratchFolder, keep_imagery=bool(p["keep_imagery"].value))
        try:
            self._execute(p, work)
            trace("done")
        except Exception as ex:
            trace(f"error: {ex}")
            raise
        finally:
            if not p["keep_imagery"].value:
                freed = remove_imagery(work)
                if freed:
                    arcpy.AddMessage(f"Deleted the downloaded imagery ({freed / 1e6:.0f} MB).")
            else:
                arcpy.AddMessage(f"Imagery kept in {work}")
        return

    def _execute(self, p, work):
        out_folder = p["out_folder"].valueAsText
        name = p["out_name"].valueAsText or "geoai_results"

        arcpy.SetProgressor("default", "Reading the area…")
        trace("reading the area and imagery")
        area = area_geometry(p["in_area"].valueAsText)
        kind, src, src_sr = describe_source(p["in_imagery"].value or p["in_imagery"].valueAsText)

        job = {"classes": [c for name_, _, c, _ in CLASSES if p[name_].value],
               "options": {opt: bool(p[name_].value) for name_, _, opt, _ in ROAD_OPTIONS},
               "out_dir": work, "name": "results", "format": "gpkg", "work_dir": work,
               "gsd": RESOLUTIONS.get(p["service_resolution"].valueAsText or "15 cm", 0.15)}
        job["options"].update(use_sam3=bool(p["use_sam3"].value), legacy_roads=bool(p["legacy_roads"].value),
                              fast=bool(p["fast"].value))

        if kind == "raster":
            # export the area (+ margin) with arcpy: works for every raster Pro can read,
            # including mosaic datasets and (signed-in) image services
            arcpy.SetProgressorLabel("Exporting imagery for the area…")
            a = area.projectAs(src_sr) if src_sr is not None and src_sr.name else area
            e = a.extent
            unit = getattr(src_sr, "metersPerUnit", 1.0) or 1.0
            m = MARGIN_M / unit if src_sr and src_sr.type == "Projected" else MARGIN_M / 111320.0
            rect = f"{e.XMin - m} {e.YMin - m} {e.XMax + m} {e.YMax + m}"
            clip = os.path.join(work, "imagery.tif")
            arcpy.management.Clip(src, rect, clip, "#", "#", "NONE", "NO_MAINTAIN_EXTENT")
            job["source"] = {"kind": "file", "path": clip}
            area_sr = src_sr
            area = a
        else:
            method = METHODS.get(p["service_method"].valueAsText or "Automatic", "auto")
            source = None
            if method in ("auto", "download") and src:
                try:
                    source = service_source(src)
                except ValueError as ex:
                    if method == "download":
                        raise
                    arcpy.AddMessage(f"{ex} Rendering from the map instead.")
            if source is not None:
                job["source"] = source
                arcpy.AddMessage(f"Imagery service: {source['url']}")
                area_sr = area.spatialReference
            else:
                lyr = find_layer(p["in_imagery"].value or p["in_imagery"].valueAsText)
                job["source"], area, area_sr = render_from_map(lyr, area, job["gsd"], work)
                arcpy.AddMessage(f"Rendered {len(job['source']['paths'])} tiles from the map.")
        job["area_wkt"] = area.WKT
        job["area_crs"] = crs_string(area_sr)

        job_path = os.path.join(work, "job.json")
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(job, f, indent=1)
        log = os.path.join(work, "engine.log")
        arcpy.AddMessage(f"Engine log: {log}")
        code, res, err = run_engine(["-m", "geoai.runner", job_path], "Detecting…", log)
        if code != 0 or not res:
            for line in tail(log):
                arcpy.AddMessage(line)
            raise RuntimeError(err or f"The detection engine stopped (exit code {code}). See {log}")

        layers = list(res.get("layers", {}))
        for k, n in res.get("layers", {}).items():
            arcpy.AddMessage(f"{k}: {n}")
        trace("writing the geodatabase")
        gdb = build_geodatabase(res["gdb"], layers, out_folder, name)
        arcpy.AddMessage(f"Done in {res.get('seconds', 0)} s. Results: {gdb}")
        if res.get("sam3_used") is False and job["options"]["use_sam3"]:
            arcpy.AddWarning("SAM 3 is not installed, so it was not used. Run 'Set Up SAM 3' once to install it.")
        p["out_gdb"].value = gdb
        if p["add_to_map"].value:
            trace("adding layers to the map")
            self._add_to_map(gdb, list(res.get("layers", {})))
        return

    @staticmethod
    def _add_to_map(gdb, layers):
        try:
            m = arcpy.mp.ArcGISProject("CURRENT").activeMap
        except Exception:
            m = None
        if m is None:
            arcpy.AddMessage("No active map: open the geodatabase from the Catalog pane.")
            return
        order = ["parking", "road", "sidewalk", "crosswalk", "tree", "road_centerline", "building", "solar_panel"]
        layers = sorted(layers, key=lambda k: order.index(k) if k in order else len(order))
        for k in layers:                                 # added bottom-up: later ones draw on top
            try:
                m.addDataFromPath(os.path.join(gdb, k))
            except Exception as ex:
                arcpy.AddWarning(f"Could not add {k} to the map: {ex}")

    def postExecute(self, parameters):
        return


class SetupSAM3(object):
    def __init__(self):
        self.label = "Set Up SAM 3"
        self.description = ("One-time setup: converts SAM 3 from the SAM3.dlpk package (or a sam3.pt file) into the "
                            "format GeoAI Detect uses. Takes 5-15 minutes and needs about 8 GB of free memory and "
                            "4 GB of disk. Nothing from the package is executed.")
        self.canRunInBackground = True

    def getParameterInfo(self):
        p = arcpy.Parameter(displayName="SAM 3 package (.dlpk) or sam3.pt", name="sam3_file", datatype="DEFile",
                            parameterType="Required", direction="Input")
        p.filter.list = ["dlpk", "pt"]
        return [p]

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        return

    def updateMessages(self, parameters):
        if not engine_python():
            parameters[0].setWarningMessage("The GeoAI Detect engine was not found. Run install.bat first.")
        return

    def execute(self, parameters, messages):
        src = parameters[0].valueAsText
        log = os.path.join(arcpy.env.scratchFolder, "geoai_sam3_setup.log")
        script = os.path.join(ROOT, "scripts", "convert_sam3.py")
        steps = [("extracting", 5, "Extracting SAM 3 from the package…"),
                 ("Loading original checkpoint", 30, "Reading the checkpoint…"),
                 ("Converting checkpoint keys", 40, "Converting…"),
                 ("Saving converted model", 65, "Saving the converted model…"),
                 ("Creating and saving processor", 80, "Saving the tokenizer…"),
                 ("Checking the converted model", 90, "Test run of the converted model…")]
        py = engine_python()
        if not py:
            raise RuntimeError("Run install.bat in the GeoAI Detect folder first.")
        flags = 0x08000000 if sys.platform == "win32" else 0
        arcpy.SetProgressor("step", "Setting up SAM 3…", 0, 100, 1)
        with open(log, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen([py, "-u", script, src], cwd=ROOT, env=engine_env(), stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                    creationflags=flags)
            for line in proc.stdout:
                lf.write(line)
                for key, pos, msg in steps:
                    if key in line:
                        arcpy.SetProgressorPosition(pos)
                        arcpy.SetProgressorLabel(msg)
                if line.startswith(("CHECK FAILED", "python ", "(transformers")) or "SAM 3 is ready" in line:
                    arcpy.AddMessage(line.strip())
                if getattr(arcpy.env, "isCancelled", False):
                    proc.kill()
                    raise RuntimeError("Cancelled")
            proc.wait()
        arcpy.ResetProgressor()
        if proc.returncode != 0:
            for line in tail(log):
                arcpy.AddMessage(line)
            raise RuntimeError(f"SAM 3 setup failed. Full log: {log}")
        arcpy.AddMessage("SAM 3 is installed. Tick 'Use SAM 3' in Detect Features.")
        return
