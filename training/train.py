import argparse
import sys
from pathlib import Path

# Add project root to path
base_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(base_dir))

from core.config import settings
from training.pipeline import TrainingPipeline


def main():
    parser = argparse.ArgumentParser(description="Train VendoKit Recommendation Engine Model.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(settings.DATA_DIR),
        help=f"Directory containing CSV training datasets (default: {settings.DATA_DIR})",
    )
    args = parser.parse_args()

    data_dir_path = Path(args.data_dir)
    print(f"[+] Starting Model Training with Data Directory: {data_dir_path.resolve()}")

    pipeline = TrainingPipeline(data_dir=data_dir_path)
    result = pipeline.run()

    print("\n" + "=" * 50)
    print(" VENDOKIT MODEL TRAINING RESULT SUMMARY")
    print("=" * 50)
    print(f"Active Version : {result.get('model_version')}")
    print(f"Artifact Path  : {result.get('path')}")
    print(f"Metrics        : {result.get('evaluation_metrics')}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
