from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import numpy as np
import torch
from .model import GNN

DEFAULT_NUM_MODELS = 5
DEFAULT_HIDDEN_DIM = 160
ENSEMBLE_PREFIX = "gnn_solubility_fold_"
FALLBACK_FILENAME = "gnn_solubility.pth"


@dataclass(frozen=True)
class EnsemblePrediction:
    """Result of running inference across an ensemble of GNN models."""

    mean: float
    disagreement: float
    num_models: int
    predictions: list[float]


def resolve_model_paths(
    models_dir: str | Path,
    num_models: int = DEFAULT_NUM_MODELS,
    ensemble_prefix: str = ENSEMBLE_PREFIX,
    fallback_filename: str = FALLBACK_FILENAME,
) -> list[Path]:
    """Return the 5-model ensemble checkpoint paths if all exist, else the single-model fallback."""
    models_path = Path(models_dir)
    ensemble_paths = [models_path / f"{ensemble_prefix}{i}.pth" for i in range(num_models)]
    if all(p.is_file() for p in ensemble_paths):
        return ensemble_paths

    fallback_path = models_path / fallback_filename
    if fallback_path.is_file():
        return [fallback_path]

    raise FileNotFoundError(
        f"Neither {num_models}-model ensemble checkpoints ({ensemble_prefix}0..{num_models - 1}.pth) "
        f"nor fallback checkpoint ({fallback_filename}) found in {models_path}"
    )


class EnsemblePredictor:
    """Runs inference across one or more GNN models and reports mean and disagreement."""

    def __init__(self, models: Sequence[torch.nn.Module], device: torch.device | None = None):
        if not models:
            raise ValueError("EnsemblePredictor requires at least one model.")
        self.device = device or torch.device("cpu")
        self.models = []
        for model in models:
            model.to(self.device)
            model.eval()
            self.models.append(model)

    @classmethod
    def from_paths(
        cls,
        model_paths: Sequence[str | Path],
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        device: torch.device | None = None,
    ) -> "EnsemblePredictor":
        """Load GNN checkpoints from disk into an EnsemblePredictor."""
        target_device = device or torch.device("cpu")
        models = []
        for path in model_paths:
            model = GNN(hidden_dim=hidden_dim)
            state_dict = torch.load(path, map_location=target_device, weights_only=False)
            model.load_state_dict(state_dict)
            models.append(model)
        return cls(models=models, device=target_device)

    @property
    def num_models(self) -> int:
        return len(self.models)

    def predict(self, data) -> EnsemblePrediction:
        """Predict logS for a single PyG Data graph, returning mean and std disagreement."""
        data = data.to(self.device)
        preds: list[float] = []
        with torch.no_grad():
            for model in self.models:
                preds.append(float(model(data).item()))

        arr = np.asarray(preds, dtype=np.float64)
        return EnsemblePrediction(
            mean=float(np.mean(arr)),
            disagreement=float(np.std(arr)),
            num_models=len(preds),
            predictions=preds,
        )
