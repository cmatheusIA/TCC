"""
ScalarGAT v2 — GAT per-cloud com scalar_labels como target.

Antes: treino supervisionado cross-cloud com labels manuais (LOCO).
Agora: treino transductivo por nuvem com scalar_labels (Otsu).
       Não precisa de labels manuais → aplica em qualquer nuvem nova.
       200 épocas, mesma arquitetura GAT com atenção pelo scalar_field.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from v2.utils import make_scalar_labels, pos_weight_tensor, _build_global_xy, _global_pos_weight
from scalar_gat import ScalarGATModel, _build_edge_index, K_GRAPH, binary_focal_loss


def score_cloud(features: np.ndarray, device: torch.device,
                epochs: int = 200,
                gt_labels: np.ndarray | None = None) -> np.ndarray:
    labels = make_scalar_labels(features, gt_labels)
    if labels.sum() < 5:
        return np.zeros(len(features), dtype=np.float32)

    ei = _build_edge_index(features[:, :3].astype(np.float32), K_GRAPH).to(device)
    x  = torch.tensor(features, dtype=torch.float32).to(device)
    y  = torch.tensor(labels, dtype=torch.long).to(device)
    sf = x[:, 9:10]
    pw = pos_weight_tensor(labels, device)

    model = ScalarGATModel().to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(x, sf, edge_index=ei)
        binary_focal_loss(logits, y.float(), pw).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(x, sf, edge_index=ei)).cpu().numpy().ravel()
    return scores.astype(np.float32)


def train_global(train_data: list, device: torch.device,
                 epochs: int = 200) -> tuple:
    X, y = _build_global_xy(train_data)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X).astype(np.float32)

    pw = _global_pos_weight(y, device)
    model = ScalarGATModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tensor_X = torch.tensor(X_s)
    tensor_y = torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        model.train()
        idx = torch.randperm(len(tensor_X))[:4096]
        xb = tensor_X[idx].to(device)
        yb = tensor_y[idx].to(device)
        sf_b = xb[:, 9:10]
        opt.zero_grad()
        # edge_index=None → knn_graph computado sobre o mini-batch (comportamento MLP-like)
        logits = model(xb, sf_b, edge_index=None)
        binary_focal_loss(logits, yb.float(), pw).backward()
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
    t = torch.tensor(X_s, dtype=torch.float32).to(device)
    sf = t[:, 9:10]
    ei = _build_edge_index(features[:, :3].astype(np.float32), K_GRAPH).to(device)
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(t, sf, edge_index=ei)).cpu().numpy().ravel()
    return scores.astype(np.float32)
