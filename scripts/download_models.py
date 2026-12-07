"""Download every AI model GeoAI Detect uses, once, so detection works without internet afterwards.

    .venv\\Scripts\\python.exe scripts\\download_models.py

Models go to the Hugging Face cache (%USERPROFILE%\\.cache\\huggingface) and the GeoAI cache
(%USERPROFILE%\\.cache\\geoai). For a machine without internet, run this on a connected machine and
copy both folders to the same place on the other machine. SAM 3 is not included: it is set up from
the SAM3.dlpk with the 'Set Up SAM 3' tool (or scripts/convert_sam3.py).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def step(name, fn):
    print(f"- {name} ...", end=" ", flush=True)
    try:
        fn()
        print("ok")
        return True
    except Exception as ex:
        print(f"FAILED: {type(ex).__name__}: {ex}")
        return False


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    from geoai import landcover, models, samroad, tile2net
    from geoai.solar import YOLO_REPO

    def yolo():
        from huggingface_hub import hf_hub_download
        hf_hub_download(YOLO_REPO, "best.pt")

    ok = all([
        step("land cover (OpenEarthMap)", landcover.load_landcover),
        step("SAM 2 (building outlines)", models.load_sam2),
        step("SAM-Road (road network)", samroad.load_samroad),
        step("Tile2Net (roads, sidewalks, crosswalks, 578 MB)", lambda: tile2net.weights_path()),
        step("solar panel model (YOLO)", yolo),
        step("GroundingDINO (free-text objects)", models.load_gdino),
    ])
    print("\nAll models are ready." if ok else "\nSome downloads failed (see above). Check the internet "
          "connection or proxy and run this again.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
