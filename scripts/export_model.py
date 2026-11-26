import os
import json
import shutil
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
REC_MODELS_DIR = BASE_DIR / "models"
BACKEND_MODELS_DIR = BASE_DIR.parent / "backend" / "models"
CURRENT_POINTER = REC_MODELS_DIR / "current_model.json"


def export_model():
    """
    Copies the active offline trained model artifact and pointer metadata
    from recommendengine/models/ into backend/models/ for production deployment.
    """
    print("=" * 60)
    print("VendoKit Model Exporter: recommendengine -> backend")
    print("=" * 60)

    if not CURRENT_POINTER.exists():
        print("[-] Error: No active model pointer found at", CURRENT_POINTER)
        print("    Please train a model first: python -m training.train")
        return False

    with open(CURRENT_POINTER, "r") as f:
        metadata = json.load(f)

    version = metadata.get("model_version", "unknown")
    filename = metadata.get("filename") or f"recommendation_model_{version}.joblib"
    src_artifact = REC_MODELS_DIR / filename

    if not src_artifact.exists():
        print(f"[-] Error: Artifact file does not exist: {src_artifact}")
        return False

    if not BACKEND_MODELS_DIR.parent.exists():
        print(f"[-] Error: Backend directory does not exist at {BACKEND_MODELS_DIR.parent}")
        return False

    BACKEND_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dst_artifact = BACKEND_MODELS_DIR / filename

    print(f"[+] Copying artifact:\n    Source:      {src_artifact}\n    Destination: {dst_artifact}")
    shutil.copy2(src_artifact, dst_artifact)

    backend_pointer = {
        "model_version": version,
        "filename": filename,
        "path": f"models/{filename}",
        "trained_at": metadata.get("trained_at"),
        "evaluation_metrics": metadata.get("evaluation_metrics", {}),
        "status": "active",
    }

    dst_pointer = BACKEND_MODELS_DIR / "current_model.json"
    with open(dst_pointer, "w") as f:
        json.dump(backend_pointer, f, indent=2)

    print(f"[+] Updated backend pointer at {dst_pointer}")
    print("[+] Model export completed successfully!")
    print(f"    Active Model Version: {version}")
    return True


if __name__ == "__main__":
    export_model()
