"""
FastAPI server for ModelVault MLOps platform.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging

from modelvault.registry.model_registry import ModelRegistry, ModelFramework, ModelStage
from modelvault.experiments.experiment_tracker import ExperimentTracker
from modelvault.deployment.deployer import ModelDeployer, DeploymentStrategy
from modelvault.monitoring.monitor import ModelMonitor, DriftType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ModelVault API",
    description="Production-Grade MLOps Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
registry = ModelRegistry()
tracker = ExperimentTracker()
deployer = ModelDeployer()
monitor = ModelMonitor()


# Request models
class ModelListRequest(BaseModel):
    tags: Optional[List[str]] = None
    framework: Optional[str] = None
    stage: Optional[str] = None


class ExperimentRequest(BaseModel):
    name: str
    description: Optional[str] = None
    tags: Optional[List[str]] = None


class DeploymentRequest(BaseModel):
    model_id: str
    environment: str
    strategy: str = "rolling"
    replicas: int = 1


@app.get("/")
async def root():
    return {
        "name": "ModelVault API",
        "version": "1.0.0",
        "status": "operational"
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


# Model Registry Endpoints
@app.get("/api/models")
async def list_models(request: Optional[ModelListRequest] = None):
    models = registry.list_models()
    return {"models": [m.to_dict() for m in models], "count": len(models)}


@app.get("/api/models/{model_id}")
async def get_model(model_id: str):
    # Implementation would find model by ID
    return {"model_id": model_id, "status": "found"}


# Experiment Endpoints
@app.post("/api/experiments")
async def create_experiment(request: ExperimentRequest):
    experiment = tracker.create_experiment(
        name=request.name,
        description=request.description,
        tags=request.tags
    )
    return {"experiment_id": experiment.experiment_id, "name": experiment.name}


@app.get("/api/experiments")
async def list_experiments():
    experiments = list(tracker.experiments.values())
    return {
        "experiments": [
            {
                "id": exp.experiment_id,
                "name": exp.name,
                "runs": len(exp.runs)
            }
            for exp in experiments
        ]
    }


# Deployment Endpoints
@app.post("/api/deployments")
async def deploy_model(request: DeploymentRequest):
    deployment = deployer.deploy(
        model_id=request.model_id,
        environment=request.environment,
        strategy=DeploymentStrategy(request.strategy),
        replicas=request.replicas
    )
    return {
        "deployment_id": deployment.deployment_id,
        "status": deployment.status.value,
        "environment": deployment.environment
    }


@app.get("/api/deployments")
async def list_deployments():
    deployments = list(deployer.deployments.values())
    return {
        "deployments": [
            {
                "id": dep.deployment_id,
                "model_id": dep.model_id,
                "environment": dep.environment,
                "status": dep.status.value
            }
            for dep in deployments
        ]
    }


# Monitoring Endpoints
@app.get("/api/monitors/{model_id}/drift")
async def get_drift_report(model_id: str):
    reports = [r for r in monitor.drift_reports if r.model_id == model_id]
    return {
        "model_id": model_id,
        "reports": [
            {
                "drift_type": r.drift_type.value,
                "detected": r.detected,
                "score": r.score,
                "timestamp": r.timestamp.isoformat()
            }
            for r in reports[-10:]  # Last 10 reports
        ]
    }


@app.get("/api/stats")
async def get_stats():
    total_models = sum(len(versions) for versions in registry.models.values())
    total_experiments = len(tracker.experiments)
    total_deployments = len(deployer.deployments)

    return {
        "total_models": total_models,
        "total_experiments": total_experiments,
        "total_deployments": total_deployments,
        "active_runs": len(tracker.active_runs)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
