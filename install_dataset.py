"""
run: python install_dataset.py
"""

import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

CATALOG_URL = "https://fermi.gsfc.nasa.gov/ssc/data/access/lat/10yr_catalog/gll_psc_v27.fit"
CATALOG_PATH = Path("data/gll_psc_v27.fit")

STEPS = [
    ("1/4 Generating source list", [
        "src/make_source_list.py", str(CATALOG_PATH), "data/sources.txt"
    ]),
    ("2/4 Downloading LCR light curves", [
        "src/download_lcr.py", "data/sources.txt", "--out", "data/raw"
    ]),
    ("3/4 Cleaning and normalizing light curves", [
        "src/clean_lcr.py", "data/raw", "data/processed", "--train-end-mjd", "59910"
    ]),
    ("4/4 Combining selected sources", [
        "src/combine_selected.py", "data/processed/quality_report.csv",
        "--min-detections", "300", "--out", "cleaned/cleaned_min300.csv"
    ]),
]


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[0/4] Found existing {dest}, skipping download.")
        return

    print(f"[0/4] Downloading {url} -> {dest}...")
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as response, open(tmp_dest, "wb") as out_file:
        shutil.copyfileobj(response, out_file)
    tmp_dest.replace(dest)
    print(f"[0/4] Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main():
    for folder in ("data", "data/raw", "data/processed", "cleaned"):
        Path(folder).mkdir(parents=True, exist_ok=True)

    download_file(CATALOG_URL, CATALOG_PATH)

    for label, cmd in STEPS:
        script = Path(cmd[0])
        if not script.exists():
            raise FileNotFoundError(f"Script not found: {script}")

        print(f"\n[{label}] Running: python {' '.join(cmd)}")
        subprocess.run([sys.executable, *cmd], check=True)

    print("\nSetup complete! Final dataset saved to cleaned/cleaned_min300.csv")


if __name__ == "__main__":
    main()