import os
import json
import joblib
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import logging

from core.config import settings

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Manages versioned model artifacts and active model registration.
    Supports rollback, metadata tracking, and atomic activation.
    """

    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = models_dir or (settings.BASE_DIR / settings.MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.pointer_file = settings.BASE_DIR / settings.CURRENT_MODEL_POINTER

    def get_current_model_info(self) -> Optional[Dict[str, Any]]:
        """Read current_model.json pointer."""
        if not self.pointer_file.exists():
            return None
        try:
            with open(self.pointer_file, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Error reading model pointer file: {e}")
            return None

    def get_latest_version_number(self) -> int:
        """Find highest existing version number, e.g. v001 -> 1."""
        highest = 0
        if not self.models_dir.exists():
            return highest

        for fname in os.listdir(self.models_dir):
            if fname.startswith("recommendation_model_v") and fname.endswith(".joblib"):
                try:
                    num_str = fname.replace("recommendation_model_v", "").replace(".joblib", "")
                    num = int(num_str)
                    if num > highest:
                        highest = num
                except ValueError:
                    pass
        return highest

    def get_next_version_str(self) -> str:
        """Generate next version string, e.g. v001, v002."""
        latest = self.get_latest_version_number()
        return f"v{latest + 1:03d}"

    def save_model(
        self,
        artifact: Any,
        evaluation_metrics: Dict[str, Any],
        training_data_range: Dict[str, str],
        set_as_active: bool = True,
    ) -> Dict[str, Any]:
        """Save a new versioned model artifact with full metadata."""
        version = self.get_next_version_str()
        filename = f"recommendation_model_{version}.joblib"
        artifact_path = self.models_dir / filename

        # 1. Save artifact with joblib
        joblib.dump(artifact, artifact_path)

        metadata = {
            "model_version": version,
            "filename": filename,
            "path": str(artifact_path.relative_to(settings.BASE_DIR)),
            "trained_at": datetime.utcnow().isoformat() + "Z",
            "training_data_range": training_data_range,
            "evaluation_metrics": evaluation_metrics,
            "status": "active" if set_as_active else "staged",
        }

        # 2. Save version metadata sidecar file
        meta_file = self.models_dir / f"metadata_{version}.json"
        with open(meta_file, "w") as f:
            json.dump(metadata, f, indent=2)

        # 3. Update current_model.json pointer if active
        if set_as_active:
            current_info = self.get_current_model_info()
            metadata["previous_version"] = current_info.get("model_version") if current_info else None

            with open(self.pointer_file, "w") as f:
                json.dump(metadata, f, indent=2)

        logger.info(f"Model saved successfully: version {version} at {artifact_path}")
        return metadata

    def load_active_model(self) -> Optional[Any]:
        """Load the currently active model artifact."""
        info = self.get_current_model_info()
        if not info:
            logger.warning("No active model found in pointer.")
            return None

        rel_path = info.get("path")
        if not rel_path:
            return None

        full_path = settings.BASE_DIR / rel_path
        if not full_path.exists():
            logger.warning(f"Active model file does not exist at {full_path}")
            return None

        try:
            return joblib.load(full_path)
        except Exception as e:
            logger.error(f"Error loading model from {full_path}: {e}")
            return None

    def rollback_to_version(self, target_version: str) -> bool:
        """Rollback active model to a previous version."""
        meta_file = self.models_dir / f"metadata_{target_version}.json"
        artifact_file = self.models_dir / f"recommendation_model_{target_version}.joblib"

        if not meta_file.exists() or not artifact_file.exists():
            logger.error(f"Cannot rollback: version {target_version} does not exist.")
            return False

        with open(meta_file, "r") as f:
            metadata = json.load(f)

        metadata["status"] = "active"
        metadata["rolled_back_at"] = datetime.utcnow().isoformat() + "Z"

        with open(self.pointer_file, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Successfully rolled back active model to {target_version}")
        return True


model_manager = ModelManager()
