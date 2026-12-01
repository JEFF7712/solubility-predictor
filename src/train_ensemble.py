from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch_geometric.loader import DataLoader
from .ensemble import DEFAULT_HIDDEN_DIM, DEFAULT_NUM_MODELS, ENSEMBLE_PREFIX
from .model import GNN
from .utils import smile_to_data

EPOCHS = 100
SEED = 42
HIDDEN_DIM = DEFAULT_HIDDEN_DIM
LEARNING_RATE = 0.00014067650554894532
WEIGHT_DECAY = 0.000205739489609305
BATCH_SIZE = 32
DATA_URL = "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def load_dataset(base_dir: Path):
    local_csv = base_dir / "data" / "delaney-processed.csv"
    df = pd.read_csv(local_csv if local_csv.is_file() else DATA_URL)
    data_list = []
    for _, row in df.iterrows():
        data = smile_to_data(row["smiles"], row["measured log solubility in mols per litre"])
        if data is not None:
            data_list.append(data)
    return data_list


def evaluate_mse(model: torch.nn.Module, loader: DataLoader, device: torch.device, loss_fn) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            loss = loss_fn(out.view(-1), batch.y)
            total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def train_ensemble(
    num_models: int = DEFAULT_NUM_MODELS,
    epochs: int = EPOCHS,
    output_dir: Path | None = None,
) -> list[Path]:
    """Train a 5-fold GNN ensemble and save fold checkpoints."""
    base_dir = Path(__file__).resolve().parent.parent
    models_dir = output_dir or (base_dir / "models")
    models_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    data_list = load_dataset(base_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kfold = KFold(n_splits=num_models, shuffle=True, random_state=SEED)
    loss_fn = torch.nn.MSELoss()

    saved_paths: list[Path] = []
    for fold, (train_idx, val_idx) in enumerate(kfold.split(data_list)):
        set_seed(SEED + fold)
        train_data = [data_list[i] for i in train_idx]
        val_data = [data_list[i] for i in val_idx]

        train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

        model = GNN(hidden_dim=HIDDEN_DIM).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-5
        )

        for _ in range(epochs):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out = model(batch)
                loss = loss_fn(out.view(-1), batch.y)
                loss.backward()
                optimizer.step()

            val_loss = evaluate_mse(model, val_loader, device, loss_fn)
            scheduler.step(val_loss)

        final_val = evaluate_mse(model, val_loader, device, loss_fn)
        ckpt_path = models_dir / f"{ENSEMBLE_PREFIX}{fold}.pth"
        torch.save(model.state_dict(), ckpt_path)
        saved_paths.append(ckpt_path)
        print(f"Fold {fold + 1}/{num_models} | Val MSE: {final_val:.4f} | Saved: {ckpt_path}")

    return saved_paths


if __name__ == "__main__":
    train_ensemble()
