"""Create isolated core codebase for the leak-free Dataset 2 Augmented 60-20-20 reviewer suite."""
from pathlib import Path
import shutil

ROOT = Path(r"C:\Users\Shrizon\Desktop\Oral")
SRC = ROOT / "original_unique_path_multiseed_20261025" / "seed_42"
SUITE = ROOT / "clean_dataset_reviewer_suite_20261202"
CORE = SUITE / "core"

def main():
    SUITE.mkdir(parents=True, exist_ok=True)
    if CORE.exists():
        shutil.rmtree(CORE)
    CORE.mkdir(parents=True)
    for folder in ["configs", "data", "models", "engine", "utils"]:
        shutil.copytree(
            SRC / folder,
            CORE / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    shutil.copy2(ROOT / "latest_reviewer_checks_20261106" / "variants.py", CORE / "variants.py")
    print(f"Copied core modules to {CORE}")

if __name__ == "__main__":
    main()
