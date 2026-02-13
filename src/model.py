from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Literal
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ModelType = Literal["lstm", "transformer"]

@dataclass(frozen=True)
class TrainConfig:
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)
    model_type: ModelType = "lstm"
    # LSTM params
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    # Transformer params
    d_model: int = 64
    nhead: int = 4
    tf_layers: int = 2
    # Optimization
    lr: float = 1e-3
    batch_size: int = 128
    epochs: int = 30
    weight_decay: float = 1e-4
    seed: int = 42

class NpSeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]

class QuantileLSTM(nn.Module):
    def __init__(self, input_dim: int, quantiles: Tuple[float, ...], hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.quantiles = quantiles
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, len(quantiles)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 256):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)

class QuantileTransformer(nn.Module):
    def __init__(self, input_dim: int, quantiles: Tuple[float, ...], d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.quantiles = quantiles
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model, dropout=dropout, max_len=512)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4*d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, len(quantiles)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.pos(h)
        h = self.enc(h)
        pooled = h.mean(dim=1)
        return self.head(pooled)

def build_model(input_dim: int, cfg: TrainConfig) -> nn.Module:
    if cfg.model_type == "lstm":
        return QuantileLSTM(input_dim, cfg.quantiles, cfg.hidden_dim, cfg.num_layers, cfg.dropout)
    if cfg.model_type == "transformer":
        return QuantileTransformer(input_dim, cfg.quantiles, cfg.d_model, cfg.nhead, cfg.tf_layers, cfg.dropout)
    raise ValueError(f"Unknown model_type={cfg.model_type}")

def pinball_loss(pred: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor) -> torch.Tensor:
    target = target.view(-1, 1)
    q = quantiles.to(pred.device)
    err = target - pred
    loss = torch.maximum(q * err, (q - 1.0) * err)
    return loss.mean()

def _make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, sample_weights: Optional[np.ndarray] = None) -> DataLoader:
    ds = NpSeqDataset(X, y)
    if sample_weights is not None:
        # Be robust to pandas Index objects and scalar weights.
        weights = np.asarray(sample_weights, dtype=np.float64)
        if weights.ndim == 0:
            # A scalar was passed; expand to a per-sample vector.
            weights = np.full((len(ds),), float(weights), dtype=np.float64)
        else:
            weights = weights.reshape(-1)

        if len(weights) != len(ds):
            raise ValueError(f"sample_weights length {len(weights)} does not match n_samples {len(ds)}")

        w = torch.as_tensor(weights, dtype=torch.double)
        sampler = WeightedRandomSampler(weights=w, num_samples=w.numel(), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

def train_quantile_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: TrainConfig,
    device: Optional[str] = None,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(input_dim=X_train.shape[-1], cfg=cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    train_loader = _make_loader(X_train, y_train, cfg.batch_size, shuffle=(sample_weights is None), sample_weights=sample_weights)
    val_loader = _make_loader(X_val, y_val, cfg.batch_size, shuffle=False)

    hist = {"train": [], "val": []}
    best_val = float("inf")
    best_state = None
    patience = 6
    bad = 0

    q_tensor = torch.tensor(list(cfg.quantiles)).view(1, -1)

    for _epoch in range(cfg.epochs):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = pinball_loss(pred, yb, q_tensor)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        train_loss = float(np.mean(losses)) if losses else float("nan")

        model.eval()
        vlosses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                vlosses.append(pinball_loss(pred, yb, q_tensor).item())
        val_loss = float(np.mean(vlosses)) if vlosses else float("nan")

        hist["train"].append(train_loss)
        hist["val"].append(val_loss)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, hist

def predict_quantiles(model: nn.Module, X: np.ndarray, device: Optional[str] = None) -> np.ndarray:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    preds = []
    loader = DataLoader(NpSeqDataset(X, np.zeros((X.shape[0],), dtype=np.float32)), batch_size=512, shuffle=False)
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            preds.append(model(xb).detach().cpu().numpy())
    return np.vstack(preds)

def save_model(model: nn.Module, path: Path, cfg: TrainConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "quantiles": cfg.quantiles,
            "model_type": cfg.model_type,
            "hidden_dim": cfg.hidden_dim,
            "num_layers": cfg.num_layers,
            "dropout": cfg.dropout,
            "d_model": cfg.d_model,
            "nhead": cfg.nhead,
            "tf_layers": cfg.tf_layers,
        },
        path,
    )

def load_model(path: Path, input_dim: int, cfg_fallback: TrainConfig) -> nn.Module:
    ckpt = torch.load(path, map_location="cpu")
    quantiles = tuple(ckpt.get("quantiles", cfg_fallback.quantiles))
    model_type = ckpt.get("model_type", cfg_fallback.model_type)

    cfg = TrainConfig(
        quantiles=quantiles,
        model_type=model_type,
        hidden_dim=int(ckpt.get("hidden_dim", cfg_fallback.hidden_dim)),
        num_layers=int(ckpt.get("num_layers", cfg_fallback.num_layers)),
        dropout=float(ckpt.get("dropout", cfg_fallback.dropout)),
        d_model=int(ckpt.get("d_model", cfg_fallback.d_model)),
        nhead=int(ckpt.get("nhead", cfg_fallback.nhead)),
        tf_layers=int(ckpt.get("tf_layers", cfg_fallback.tf_layers)),
        lr=cfg_fallback.lr,
        batch_size=cfg_fallback.batch_size,
        epochs=cfg_fallback.epochs,
        weight_decay=cfg_fallback.weight_decay,
        seed=cfg_fallback.seed,
    )

    model = build_model(input_dim, cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model
