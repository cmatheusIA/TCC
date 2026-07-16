"""
GMM-AE v2 — Encoder-Classifier per-cloud com scalar_labels como target.

Antes: AE reconstrói 16D features, erro de reconstrução = score.
Agora: encoder comprime features → latente → head binária contra scalar_labels.
       Loss: BCE. Scalar_field permanece como feature de entrada.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from v2.utils import make_scalar_labels, pos_weight_tensor, _build_global_xy, _global_pos_weight


class EncoderClassifier(nn.Module):
    def __init__(self, in_dim: int, latent: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, latent), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(latent, 16), nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def score_cloud(features: np.ndarray, device: torch.device,
                epochs: int = 200,
                gt_labels: np.ndarray | None = None) -> np.ndarray:
    labels = make_scalar_labels(features, gt_labels)
    if labels.sum() < 5:
        return np.zeros(len(features), dtype=np.float32)

    x   = torch.tensor(features, dtype=torch.float32).to(device)
    y   = torch.tensor(labels, dtype=torch.float32).to(device)
    pw  = pos_weight_tensor(labels, device)

    model   = EncoderClassifier(features.shape[1]).to(device)
    opt     = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss_fn(model(x).squeeze(-1), y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(x).squeeze(-1)).cpu().numpy()
    return scores.astype(np.float32)


def train_global(train_data: list, device: torch.device,
                 epochs: int = 200) -> tuple:
    X, y = _build_global_xy(train_data)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X).astype(np.float32)

    pw = _global_pos_weight(y, device)
    model = EncoderClassifier(X_s.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    tensor_X = torch.tensor(X_s)
    tensor_y = torch.tensor(y)
    for _ in range(epochs):
        model.train()
        idx = torch.randperm(len(tensor_X))[:4096]
        xb, yb = tensor_X[idx].to(device), tensor_y[idx].to(device)
        opt.zero_grad()
        loss_fn(model(xb).squeeze(-1), yb).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    return model, scaler


def score_global(model_scaler: tuple, features: np.ndarray,
                 device: torch.device) -> np.ndarray:
    model, scaler = model_scaler
    X_s = scaler.transform(
        np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    )
    t = torch.tensor(X_s, dtype=torch.float32)
    parts = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(t), 65536):
            parts.append(torch.sigmoid(model(t[i:i+65536].to(device)).squeeze(-1)).cpu())
    return torch.cat(parts).numpy().astype(np.float32)
