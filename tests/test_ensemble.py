import asyncio
from pathlib import Path
import numpy as np
import pytest
import torch
from starlette.requests import Request as StarletteRequest

from src.ensemble import (
    ENSEMBLE_PREFIX,
    FALLBACK_FILENAME,
    EnsemblePredictor,
    resolve_model_paths,
)
from src.model import GNN
from src.utils import smile_to_data


class _ConstantModel(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, data):
        return torch.tensor([[self.value]], dtype=torch.float32)


def _sample_graph():
    data = smile_to_data("CCO")
    assert data is not None
    data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)
    return data


def test_resolve_model_paths_prefers_five_model_ensemble(tmp_path: Path):
    for i in range(5):
        (tmp_path / f"{ENSEMBLE_PREFIX}{i}.pth").touch()
    (tmp_path / FALLBACK_FILENAME).touch()

    paths = resolve_model_paths(tmp_path)
    assert len(paths) == 5
    assert [p.name for p in paths] == [f"{ENSEMBLE_PREFIX}{i}.pth" for i in range(5)]


def test_resolve_model_paths_falls_back_to_single_model(tmp_path: Path):
    (tmp_path / f"{ENSEMBLE_PREFIX}0.pth").touch()
    (tmp_path / FALLBACK_FILENAME).touch()

    paths = resolve_model_paths(tmp_path)
    assert len(paths) == 1
    assert paths[0].name == FALLBACK_FILENAME


def test_resolve_model_paths_raises_when_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        resolve_model_paths(tmp_path)


def test_ensemble_predictor_mean_and_disagreement():
    values = [-2.0, -1.0, 0.0, 1.0, 2.0]
    predictor = EnsemblePredictor([_ConstantModel(v) for v in values])
    result = predictor.predict(_sample_graph())

    assert result.num_models == 5
    assert result.predictions == pytest.approx(values)
    assert result.mean == pytest.approx(0.0)
    assert result.disagreement == pytest.approx(float(np.std(values)))


def test_ensemble_predictor_single_model_zero_disagreement():
    predictor = EnsemblePredictor([_ConstantModel(-1.25)])
    result = predictor.predict(_sample_graph())

    assert result.num_models == 1
    assert result.mean == pytest.approx(-1.25)
    assert result.disagreement == pytest.approx(0.0)


def test_ensemble_predictor_requires_at_least_one_model():
    with pytest.raises(ValueError):
        EnsemblePredictor([])


def test_ensemble_predictor_from_paths_roundtrip(tmp_path: Path):
    paths = []
    for i in range(5):
        torch.manual_seed(i)
        model = GNN(hidden_dim=16)
        path = tmp_path / f"{ENSEMBLE_PREFIX}{i}.pth"
        torch.save(model.state_dict(), path)
        paths.append(path)

    predictor = EnsemblePredictor.from_paths(paths, hidden_dim=16)
    result = predictor.predict(_sample_graph())

    assert result.num_models == 5
    assert len(result.predictions) == 5
    assert result.disagreement >= 0.0


def test_server_predict_reports_mean_and_disagreement(monkeypatch):
    import src.server as server

    mock_ensemble = EnsemblePredictor([_ConstantModel(v) for v in [-3.0, -2.0, -1.0, 0.0, 1.0]])
    monkeypatch.setattr(server, "ensemble", mock_ensemble)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/predict",
        "headers": [],
        "client": ("127.0.0.1", 12345),
    }
    fastapi_req = StarletteRequest(scope)
    body = asyncio.run(server.predict(fastapi_req, server.Request(smiles="CCO")))

    assert body["molecule"] == "CCO"
    assert body["logS"] == pytest.approx(-1.0)
    assert body["disagreement"] == pytest.approx(round(float(np.std([-3.0, -2.0, -1.0, 0.0, 1.0])), 4))
    assert body["num_models"] == 5
    assert body["solubility"] == "Soluble"
