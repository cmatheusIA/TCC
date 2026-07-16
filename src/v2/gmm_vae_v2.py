"""
GMM-VAE v2 — VAE semi-supervisionado per-cloud com scalar_labels como target.

Antes: GM-VAE aprende distribuição latente; score via ELBO + correlação scalar.
Agora: VAE continua (ELBO + KL) + head de classificação binária no espaço μ.
       Loss = reconstrução + KL + λ * BCE(scalar_labels).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from v2.utils import make_scalar_labels, pos_weight_tensor, _build_global_xy, _global_pos_weight

LATENT_DIM = 8
LAMBDA_CLS  = 1.0    # peso do termo classificação vs. ELBO
KL_WEIGHT   = 0.001  # peso do KL para evitar posterior collapse


class VAEClassifier(nn.Module):
    def __init__(self, in_dim: int, latent: int = LATENT_DIM):
        super().__init__()
        self.enc    = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.BatchNorm1d(32))
        self.mu_fc  = nn.Linear(32, latent)
        self.lv_fc  = nn.Linear(32, latent)
        self.dec    = nn.Sequential(
            nn.Linear(latent, 32), nn.ReLU(),
            nn.Linear(32, in_dim),
        )
        self.head = nn.Sequential(nn.Linear(latent, 16), nn.ReLU(), nn.Linear(16, 1))

    def reparameterize(self, mu: torch.Tensor, lv: torch.Tensor) -> torch.Tensor:
        return mu + (0.5 * lv).exp() * torch.randn_like(mu)

    def forward(self, x: torch.Tensor):
        h   = self.enc(x)
        mu, lv = self.mu_fc(h), self.lv_fc(h)
        z   = self.reparameterize(mu, lv)
        return self.head(mu), self.dec(z), mu, lv


def _loss(logit, recon, x, mu, lv, y, pw):
    rec = F.mse_loss(recon, x)
    kl  = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(dim=1).mean()
    cls = F.binary_cross_entropy_with_logits(logit.squeeze(-1), y, pos_weight=pw)
    return rec + KL_WEIGHT * kl + LAMBDA_CLS * cls


def score_cloud(features: np.ndarray, device: torch.device,
                epochs: int = 200,
                gt_labels: np.ndarray | None = None) -> np.ndarray:
    labels = make_scalar_labels(features, gt_labels)
    if labels.sum() < 5:
        return np.zeros(len(features), dtype=np.float32)

    x  = torch.tensor(features, dtype=torch.float32).to(device)
    y  = torch.tensor(labels, dtype=torch.float32).to(device)
    pw = pos_weight_tensor(labels, device)

    model = VAEClassifier(features.shape[1]).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logit, recon, mu, lv = model(x)
        _loss(logit, recon, x, mu, lv, y, pw).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logit, _, _, _ = model(x)
        scores = torch.sigmoid(logit.squeeze(-1)).cpu().numpy()
    return scores.astype(np.float32)


def train_global(train_data: list, device: torch.device,
                 epochs: int = 200) -> tuple:
    X, y = _build_global_xy(train_data)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X).astype(np.float32)

    pw = _global_pos_weight(y, device)
    model = VAEClassifier(X_s.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tensor_X = torch.tensor(X_s)
    tensor_y = torch.tensor(y)
    for _ in range(epochs):
        model.train()
        idx = torch.randperm(len(tensor_X))[:4096]
        xb, yb = tensor_X[idx].to(device), tensor_y[idx].to(device)
        opt.zero_grad()
        logit, recon, mu, lv = model(xb)
        _loss(logit, recon, xb, mu, lv, yb, pw).backward()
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
            logit, _, _, _ = model(t[i:i+65536].to(device))
            parts.append(torch.sigmoid(logit.squeeze(-1)).cpu())
    return torch.cat(parts).numpy().astype(np.float32)
