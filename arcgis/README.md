# GeoAI Detect for ArcGIS Pro

A geoprocessing toolbox for **ArcGIS Pro 3.3 or newer**. It detects buildings, roads (with
centerlines, sidewalks, crosswalks and parking lots), trees and solar panels in aerial imagery
inside an area polygon, and writes them to a file geodatabase in the imagery's coordinate system.

The AI models run in GeoAI Detect's own Python environment, not in ArcGIS Pro's Python, so your
ArcGIS Pro installation is never changed.

## Install (once per computer)

1. **Python 3.12** from python.org (tick *Add python.exe to PATH* during setup).
2. Put the GeoAI Detect folder somewhere permanent, e.g. `C:\GeoAI-Detect` (a folder path
   without Hebrew letters is safest).
3. Double-click **`install.bat`** in that folder. It creates the engine (the `.venv` folder) and
   installs the packages. 10-20 minutes.
4. Optional but recommended: download all models now (about 6 GB), so the first detection does not
   wait for downloads:
   ```
   C:\GeoAI-Detect\.venv\Scripts\python.exe C:\GeoAI-Detect\scripts\download_models.py
   ```
   No internet on that computer? Run it on a connected one and copy the folders
   `%USERPROFILE%\.cache\huggingface` and `%USERPROFILE%\.cache\geoai` to the same place.
5. In ArcGIS Pro: **Catalog** pane > right-click **Toolboxes** > **Add Toolbox** >
   choose `C:\GeoAI-Detect\arcgis\GeoAI Detect.pyt`.
6. Optional, for the best buildings, solar panels and parking: run **Set Up SAM 3** from the
   toolbox once and choose the `SAM3.dlpk` file (5-15 minutes, about 8 GB free memory).

## Use: Detect Features

| Parameter | |
|---|---|
| Imagery | a raster layer, mosaic dataset, image service, or a map / tile / WMTS service layer in the map |
| Area | a polygon layer. If polygons are selected, only those are used |
| What to detect | Buildings, Roads, Trees, Solar panels |
| Road layers | Road centerlines, Sidewalks, Crosswalks, Parking lots |
| Models | Use SAM 3, Use previous road model, Fast mode, download resolution for services (15 cm default) |
| Output folder / name | `<folder>\<name>.gdb`, one feature class per layer (replaced if it exists) |
| Add results to the map | on by default |

* Rasters (files, mosaics, image services) are cut to the area with arcpy, so anything ArcGIS Pro can
  open works, including services you are signed in to.
* Map / tile / WMTS / WMS service layers, option *How to get imagery from map / tile / WMS services*:
  * **Download from the service**: the engine downloads the area at the chosen resolution (cached
    services through their tiles, dynamic ones through their export function). Fastest, but it does
    not use your ArcGIS login.
  * **Render from the map**: ArcGIS Pro draws the area from the open map view, tile by tile at the
    chosen resolution, with only the imagery layer visible (other layers are hidden during the export
    and restored after). Works for anything Pro can display: services that need your login, WMS,
    services without an export option. Needs the map with the imagery layer open, in a projected
    coordinate system (e.g. Israel TM Grid).
  * **Automatic** (default): download when the layer has a usable service address, otherwise render.
* A 20 m margin around the area is processed as context; results are then cut to the area
  (buildings, panels and parking lots are kept whole when their centre is inside).
* Processing time on a CPU laptop: roughly 2-5 minutes per 300 x 300 m without SAM 3, 15-20 minutes
  with it. A computer with an NVIDIA GPU is much faster.

Each run keeps a small job file and log in ArcGIS Pro's scratch folder (the last 20 runs); the tool
messages show the log path. `steps.log` in the same folder records every step with the time, so if
ArcGIS Pro ever closes during a run it shows where it happened. The downloaded / exported imagery is deleted after every run, unless
*Keep the downloaded imagery* is ticked.

## Fields

`road_centerline`: `width_m`, `lanes`, `road_class` (highway / main / local), `shape`
(straight / curve / roundabout), `source` (`detected`, `inferred`, `occluded` = under trees),
`review` (1 = check it). Every layer: `class`, `score`, `source`, `area_m2`, `perim_m` (true
metres, also for Web Mercator imagery).

## GPU

With an NVIDIA GPU, `install.bat` installs the GPU (CUDA) version of PyTorch automatically and
every model runs on the GPU; the tool messages say "Running on GPU: <name>". Needs a recent NVIDIA
driver. An engine installed before this (CPU only) can be switched once with:
```
C:\GeoAI-Detect\.venv\Scripts\python.exe -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Troubleshooting

* *The GeoAI Detect engine was not found*: run `install.bat`, or if the engine is elsewhere, create
  `engine.json` next to the toolbox: `{"python": "D:\\path\\to\\.venv\\Scripts\\python.exe"}`
  (or set the environment variable `GEOAI_PYTHON`).
* Downloads fail behind a company proxy: set `HTTPS_PROXY` for your user, or use step 4 on a
  connected machine.
* Anything else: send the last lines of the engine log (path shown in the tool messages).
