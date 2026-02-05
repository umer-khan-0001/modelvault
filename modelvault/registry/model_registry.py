"""
Model Registry - Central repository for ML model storage and versioning.
"""

import os
import json
import hashlib
from typing import Dict, List, Any, Optional, Union
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
import logging
import pickle
import joblib
from enum import Enum

logger = logging.getLogger(__name__)


class ModelFramework(str, Enum):
    """Supported ML frameworks."""
    PYTORCH = "pytorch"
    TENSORFLOW = "tensorflow"
    SKLEARN = "sklearn"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    CATBOOST = "catboost"
    ONNX = "onnx"
    CUSTOM = "custom"


class ModelStage(str, Enum):
    """Model lifecycle stages."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class ModelMetadata:
    """Metadata for a registered model."""
    model_id: str
    name: str
    version: str
    framework: ModelFramework
    stage: ModelStage
    description: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    created_by: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    parameters: Dict[str, Any] = field(default_factory=dict)
    artifact_uri: Optional[str] = None
    artifact_hash: Optional[str] = None
    artifact_size_bytes: int = 0
    model_signature: Optional[Dict[str, Any]] = None
    dependencies: List[str] = field(default_factory=list)
    training_dataset_id: Optional[str] = None
    parent_model_id: Optional[str] = None
    custom_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        data['created_at'] = self.created_at.isoformat()
        data['updated_at'] = self.updated_at.isoformat()
        data['framework'] = self.framework.value
        data['stage'] = self.stage.value
        return data


@dataclass
class ModelVersion:
    """Represents a specific version of a model."""
    version: str
    metadata: ModelMetadata
    changelog: Optional[str] = None
    is_latest: bool = False
    deployment_count: int = 0
    download_count: int = 0


class ModelRegistry:
    """
    Central registry for storing, versioning, and managing ML models.
    
    Features:
    - Multi-framework support (PyTorch, TensorFlow, sklearn, etc.)
    - Semantic versioning
    - Model lineage tracking
    - Artifact storage with integrity checks
    - Metadata management
    - Stage promotion workflow
    """

    def __init__(
        self,
        storage_backend: str = "local",
        storage_config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize model registry.

        Args:
            storage_backend: Storage backend type (local, s3, minio)
            storage_config: Configuration for storage backend
        """
        self.storage_backend = storage_backend
        self.storage_config = storage_config or {}
        self.models: Dict[str, Dict[str, ModelVersion]] = {}  # name -> version -> ModelVersion
        
        self._init_storage()

    def _init_storage(self):
        """Initialize storage backend."""
        if self.storage_backend == "local":
            self.storage_path = Path(self.storage_config.get("path", "./model_registry"))
            self.storage_path.mkdir(parents=True, exist_ok=True)
        elif self.storage_backend in ["s3", "minio"]:
            import boto3
            self.s3_client = boto3.client(
                's3',
                endpoint_url=self.storage_config.get('endpoint_url'),
                aws_access_key_id=self.storage_config.get('access_key'),
                aws_secret_access_key=self.storage_config.get('secret_key')
            )
            self.bucket_name = self.storage_config.get('bucket', 'modelvault')

    def register_model(
        self,
        name: str,
        model: Any,
        framework: Union[str, ModelFramework],
        version: str,
        description: Optional[str] = None,
        metrics: Optional[Dict[str, float]] = None,
        parameters: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        stage: ModelStage = ModelStage.DEVELOPMENT,
        **kwargs
    ) -> ModelMetadata:
        """
        Register a new model or version.

        Args:
            name: Model name
            model: Model object to register
            framework: ML framework used
            version: Model version (semantic versioning recommended)
            description: Model description
            metrics: Performance metrics
            parameters: Hyperparameters used
            tags: Classification tags
            stage: Model stage
            **kwargs: Additional metadata

        Returns:
            ModelMetadata object
        """
        # Generate unique model ID
        model_id = self._generate_model_id(name, version)

        # Convert framework to enum
        if isinstance(framework, str):
            framework = ModelFramework(framework.lower())

        # Serialize and save model artifact
        artifact_path = self._save_model_artifact(model_id, model, framework)
        artifact_hash = self._compute_hash(artifact_path)
        artifact_size = os.path.getsize(artifact_path)

        # Extract model signature
        signature = self._extract_model_signature(model, framework)

        # Create metadata
        metadata = ModelMetadata(
            model_id=model_id,
            name=name,
            version=version,
            framework=framework,
            stage=stage,
            description=description,
            tags=tags or [],
            metrics=metrics or {},
            parameters=parameters or {},
            artifact_uri=str(artifact_path),
            artifact_hash=artifact_hash,
            artifact_size_bytes=artifact_size,
            model_signature=signature,
            custom_metadata=kwargs
        )

        # Store in registry
        if name not in self.models:
            self.models[name] = {}

        is_latest = True
        if self.models[name]:
            # Mark previous latest as not latest
            for ver in self.models[name].values():
                ver.is_latest = False

        self.models[name][version] = ModelVersion(
            version=version,
            metadata=metadata,
            is_latest=is_latest
        )

        # Save metadata to storage
        self._save_metadata(metadata)

        logger.info(f"Registered model: {name} v{version} (ID: {model_id})")
        return metadata

    def get_model(
        self,
        name: str,
        version: Optional[str] = None,
        stage: Optional[ModelStage] = None
    ) -> Optional[Any]:
        """
        Retrieve a registered model.

        Args:
            name: Model name
            version: Specific version (defaults to latest)
            stage: Get model from specific stage

        Returns:
            Model object or None if not found
        """
        if name not in self.models:
            logger.warning(f"Model not found: {name}")
            return None

        # Get version
        if version:
            model_version = self.models[name].get(version)
        elif stage:
            model_version = self._get_model_by_stage(name, stage)
        else:
            # Get latest version
            model_version = next(
                (v for v in self.models[name].values() if v.is_latest),
                None
            )

        if not model_version:
            logger.warning(f"No model found for {name} with criteria")
            return None

        # Load model artifact
        return self._load_model_artifact(model_version.metadata)

    def get_metadata(
        self,
        name: str,
        version: Optional[str] = None
    ) -> Optional[ModelMetadata]:
        """Get model metadata."""
        if name not in self.models:
            return None

        if version:
            model_version = self.models[name].get(version)
        else:
            model_version = next(
                (v for v in self.models[name].values() if v.is_latest),
                None
            )

        return model_version.metadata if model_version else None

    def list_models(
        self,
        tags: Optional[List[str]] = None,
        framework: Optional[ModelFramework] = None,
        stage: Optional[ModelStage] = None
    ) -> List[ModelMetadata]:
        """
        List registered models with optional filters.

        Args:
            tags: Filter by tags
            framework: Filter by framework
            stage: Filter by stage

        Returns:
            List of matching model metadata
        """
        results = []

        for name, versions in self.models.items():
            for model_version in versions.values():
                metadata = model_version.metadata

                # Apply filters
                if tags and not any(tag in metadata.tags for tag in tags):
                    continue
                if framework and metadata.framework != framework:
                    continue
                if stage and metadata.stage != stage:
                    continue

                results.append(metadata)

        return results

    def promote_model(
        self,
        name: str,
        version: str,
        to_stage: ModelStage
    ) -> bool:
        """
        Promote model to a different stage.

        Args:
            name: Model name
            version: Model version
            to_stage: Target stage

        Returns:
            Success status
        """
        if name not in self.models or version not in self.models[name]:
            logger.error(f"Model not found: {name} v{version}")
            return False

        model_version = self.models[name][version]
        old_stage = model_version.metadata.stage

        # If promoting to production, demote current production model
        if to_stage == ModelStage.PRODUCTION:
            for ver in self.models[name].values():
                if ver.metadata.stage == ModelStage.PRODUCTION:
                    ver.metadata.stage = ModelStage.STAGING
                    ver.metadata.updated_at = datetime.now()

        model_version.metadata.stage = to_stage
        model_version.metadata.updated_at = datetime.now()

        self._save_metadata(model_version.metadata)

        logger.info(f"Promoted {name} v{version} from {old_stage} to {to_stage}")
        return True

    def delete_model(
        self,
        name: str,
        version: Optional[str] = None,
        hard_delete: bool = False
    ) -> bool:
        """
        Delete a model or specific version.

        Args:
            name: Model name
            version: Specific version (deletes all if None)
            hard_delete: Permanently delete (otherwise archive)

        Returns:
            Success status
        """
        if name not in self.models:
            return False

        if version:
            # Delete specific version
            if version not in self.models[name]:
                return False

            if hard_delete:
                # Remove artifact
                model_metadata = self.models[name][version].metadata
                self._delete_artifact(model_metadata.artifact_uri)
                del self.models[name][version]
            else:
                # Archive
                self.models[name][version].metadata.stage = ModelStage.ARCHIVED
                self.models[name][version].metadata.updated_at = datetime.now()

            logger.info(f"Deleted {name} v{version} (hard={hard_delete})")
        else:
            # Delete all versions
            if hard_delete:
                for version_obj in self.models[name].values():
                    self._delete_artifact(version_obj.metadata.artifact_uri)
                del self.models[name]
            else:
                for version_obj in self.models[name].values():
                    version_obj.metadata.stage = ModelStage.ARCHIVED
                    version_obj.metadata.updated_at = datetime.now()

            logger.info(f"Deleted all versions of {name} (hard={hard_delete})")

        return True

    def compare_models(
        self,
        model_ids: List[str]
    ) -> Dict[str, Any]:
        """
        Compare multiple models.

        Args:
            model_ids: List of model IDs to compare

        Returns:
            Comparison data
        """
        comparison = {
            "models": [],
            "metrics_comparison": {},
            "parameter_comparison": {}
        }

        for model_id in model_ids:
            # Find model by ID
            model_meta = None
            for name, versions in self.models.items():
                for version_obj in versions.values():
                    if version_obj.metadata.model_id == model_id:
                        model_meta = version_obj.metadata
                        break

            if model_meta:
                comparison["models"].append({
                    "id": model_id,
                    "name": model_meta.name,
                    "version": model_meta.version,
                    "metrics": model_meta.metrics,
                    "parameters": model_meta.parameters
                })

        return comparison

    def get_model_lineage(self, name: str, version: str) -> Dict[str, Any]:
        """
        Get complete lineage of a model (parent models, child models).

        Args:
            name: Model name
            version: Model version

        Returns:
            Lineage information
        """
        if name not in self.models or version not in self.models[name]:
            return {}

        current = self.models[name][version].metadata
        lineage = {
            "current": current.to_dict(),
            "ancestors": [],
            "descendants": []
        }

        # Find ancestors
        parent_id = current.parent_model_id
        while parent_id:
            parent = self._find_model_by_id(parent_id)
            if not parent:
                break
            lineage["ancestors"].append(parent.to_dict())
            parent_id = parent.parent_model_id

        # Find descendants
        for model_name, versions in self.models.items():
            for ver_obj in versions.values():
                if ver_obj.metadata.parent_model_id == current.model_id:
                    lineage["descendants"].append(ver_obj.metadata.to_dict())

        return lineage

    def _generate_model_id(self, name: str, version: str) -> str:
        """Generate unique model ID."""
        timestamp = datetime.now().isoformat()
        raw = f"{name}:{version}:{timestamp}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _save_model_artifact(
        self,
        model_id: str,
        model: Any,
        framework: ModelFramework
    ) -> str:
        """Save model artifact to storage."""
        if self.storage_backend == "local":
            model_dir = self.storage_path / model_id
            model_dir.mkdir(parents=True, exist_ok=True)

            if framework == ModelFramework.PYTORCH:
                import torch
                artifact_path = model_dir / "model.pt"
                torch.save(model.state_dict(), artifact_path)
            elif framework == ModelFramework.TENSORFLOW:
                artifact_path = model_dir / "model"
                model.save(str(artifact_path))
            elif framework in [ModelFramework.SKLEARN, ModelFramework.XGBOOST, 
                             ModelFramework.LIGHTGBM, ModelFramework.CATBOOST]:
                artifact_path = model_dir / "model.pkl"
                joblib.dump(model, artifact_path)
            else:
                artifact_path = model_dir / "model.pkl"
                pickle.dump(model, open(artifact_path, 'wb'))

            return str(artifact_path)

        # TODO: Implement S3/MinIO storage
        raise NotImplementedError(f"Storage backend {self.storage_backend} not implemented")

    def _load_model_artifact(self, metadata: ModelMetadata) -> Any:
        """Load model artifact from storage."""
        artifact_path = metadata.artifact_uri

        if metadata.framework == ModelFramework.PYTORCH:
            import torch
            model = torch.load(artifact_path)
            return model
        elif metadata.framework == ModelFramework.TENSORFLOW:
            import tensorflow as tf
            return tf.keras.models.load_model(artifact_path)
        else:
            return joblib.load(artifact_path)

    def _compute_hash(self, file_path: str) -> str:
        """Compute SHA256 hash of file."""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b''):
                sha256.update(chunk)
        return sha256.hexdigest()

    def _extract_model_signature(
        self,
        model: Any,
        framework: ModelFramework
    ) -> Optional[Dict[str, Any]]:
        """Extract model input/output signature."""
        # Simplified signature extraction
        return {
            "framework": framework.value,
            "type": type(model).__name__
        }

    def _save_metadata(self, metadata: ModelMetadata):
        """Save metadata to storage."""
        if self.storage_backend == "local":
            meta_dir = self.storage_path / metadata.model_id
            meta_dir.mkdir(parents=True, exist_ok=True)
            meta_path = meta_dir / "metadata.json"

            with open(meta_path, 'w') as f:
                json.dump(metadata.to_dict(), f, indent=2)

    def _delete_artifact(self, artifact_uri: str):
        """Delete model artifact."""
        if self.storage_backend == "local":
            path = Path(artifact_uri)
            if path.exists():
                if path.is_file():
                    path.unlink()
                else:
                    import shutil
                    shutil.rmtree(path)

    def _get_model_by_stage(
        self,
        name: str,
        stage: ModelStage
    ) -> Optional[ModelVersion]:
        """Get model by stage."""
        for version_obj in self.models[name].values():
            if version_obj.metadata.stage == stage:
                return version_obj
        return None

    def _find_model_by_id(self, model_id: str) -> Optional[ModelMetadata]:
        """Find model metadata by ID."""
        for name, versions in self.models.items():
            for version_obj in versions.values():
                if version_obj.metadata.model_id == model_id:
                    return version_obj.metadata
        return None
