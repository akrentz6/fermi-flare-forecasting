"""Run segmentation, flare classification, and 90-day forecast feature generation."""

""" Execute: python create_training_dataset.py """
import subprocess
import sys
from pathlib import Path

INPUT_CSV = Path("cleaned/cleaned_min300.csv")

STEPS = [
    (
        "1/4 Fitting full-timeline segments on all observations",
        ["src/segment_light_curves.py", str(INPUT_CSV), "--mode", "bayesian-blocks"],
    ),
    (
        "2/4 Fitting training-period segments (MJD < 59910)",
        ["src/segment_light_curves.py", str(INPUT_CSV), "--mode", "bayesian-blocks", "--train-end-mjd", "59910"],
    ),
    (
        "3/4 Classifying flare events across all observations",
        ["src/classify_flares.py", str(INPUT_CSV), "--train-end-mjd", "59910"],
    ),
    (
        "4/4 Generating ML-ready features and 90-day flare target CSV",
        ["src/build_forecast_dataset.py"],
    ),
]


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_CSV}. Run install_dataset.py first."
        )

    for label, cmd in STEPS:
        script = Path(cmd[0])
        if not script.exists():
            raise FileNotFoundError(f"Script not found: {script}")

        print(f"\n[{label}] Running: python {' '.join(cmd)}")
        subprocess.run([sys.executable, *cmd], check=True)

    print("\nPipeline complete! Training dataset saved to cleaned/forecast_90d_dataset.csv")


if __name__ == "__main__":
    main()