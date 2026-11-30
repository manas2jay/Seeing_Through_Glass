"""One place for machine-specific paths.

Set DATA_ROOT per machine (Mac: small samples, MSI: full ClearGrasp):
  Mac   (zsh):        export DATA_ROOT=~/PycharmProjects/vision_project/data
  MSI   (PowerShell): setx DATA_ROOT "D:\\datasets"
Falls back to ./data inside the repo.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", REPO_ROOT / "outputs"))
