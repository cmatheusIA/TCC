"""
ScalarMAE v2 — MAE per-cloud + fine-tuning com scalar_labels como target.

Antes: MAE pré-treino em normais + FixMatch com labels manuais (cross-cloud).
Agora: MAE pré-treino na própria nuvem (150 ep) + fine-tuning com scalar_labels (50 ep).
       100% auto-supervisionado — não precisa de labels manuais nem de outras nuvens.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from v2.utils import make_scalar_labels, pos_weight_tensor, _build_global_xy, _global_pos_weight
from scalar_mae import ScalarMAEModel, binary_focal_loss


PRETRAIN_RATIO = 0.75   # 75% das épocas para MAE, 25% para fine-tuning


def score_cloud(features: np.ndarray, device: torch.device,
                epochs: int = 200,
                gt_labels: np.ndarray | None = None) -> np.ndarray:
    labels = make_scalar_labels(features, gt_labels)
    if labels.sum() < 5:
        return np.zeros(len(features), dtype=np.float32)

    n_pretrain  = int(epochs * PRETRAIN_RATIO)
    n_finetune  = epochs - n_pretrain

    x  = torch.tensor(features, dtype=torch.float32).to(device)
    y  = torch.tensor(labels, dtype=torch.float32).to(device)
    pw = pos_weight_tensor(labels, device)

    model = ScalarMAEModel().to(device)

    # ── Fase 1: MAE pré-treino na própria nuvem ───────────────────────────────
    opt_pre = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched_pre = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pre, T_max=n_pretrain)

    for _ in range(n_pretrain):
        model.train()
        opt_pre.zero_grad()
        model.pretrain_step(x).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_pre.step()
        sched_pre.step()

    # ── Fase 2: fine-tuning com scalar_labels ─────────────────────────────────
    opt_ft = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=n_finetune)

    for _ in range(n_finetune):
        model.train()
        opt_ft.zero_grad()
        logits = model.segment(x).squeeze(-1)
        binary_focal_loss(logits, y, pw).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_ft.step()
        sched_ft.step()

    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model.segment(x).squeeze(-1)).cpu().numpy()
    return scores.astype(np.float32)


def train_global(train_data: list, device: torch.device,
                 epochs: int = 200) -> tuple:
    X, y = _build_global_xy(train_data)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X).astype(np.float32)
    pw = _global_pos_weight(y, device)

    n_pretrain = int(epochs * PRETRAIN_RATIO)
    n_finetune = epochs - n_pretrain

    model = ScalarMAEModel().to(device)
    tensor_X = torch.tensor(X_s)
    tensor_y = torch.tensor(y)

    # Fase 1: MAE em todos os pontos (sem labels)
    opt_pre = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched_pre = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pre, T_max=n_pretrain)
    for _ in range(n_pretrain):
        model.train()
        idx = torch.randperm(len(tensor_X))[:4096]
        xb = tensor_X[idx].to(device)
        opt_pre.zero_grad()
        model.pretrain_step(xb).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_pre.step()
        sched_pre.step()

    # Fase 2: fine-tuning com GT labels (n_avaria=0, avaria=GT)
    opt_ft = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=n_finetune)
    for _ in range(n_finetune):
        model.train()
        idx = torch.randperm(len(tensor_X))[:4096]
        xb, yb = tensor_X[idx].to(device), tensor_y[idx].to(device)
        opt_ft.zero_grad()
        logits = model.segment(xb).squeeze(-1)
        binary_focal_loss(logits, yb, pw).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_ft.step()
        sched_ft.step()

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
            parts.append(torch.sigmoid(model.segment(t[i:i+65536].to(device)).squeeze(-1)).cpu())
    return torch.cat(parts).numpy().astype(np.float32)
