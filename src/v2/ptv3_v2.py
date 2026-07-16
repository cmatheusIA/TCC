"""
PTv3 v2 — Backbone PTv3 frozen + head per-cloud com scalar_labels como target.

Antes: head treinada com labels manuais (cross-cloud, LOCO).
Agora: para cada nuvem nova, treina a head com scalar_labels (Otsu) em 200 épocas.
       Backbone sempre frozen → encoding rápido (1 forward pass).
       Head aprende a mapear features 512D → crack/normal naquela nuvem.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from v2.utils import make_scalar_labels, pos_weight_tensor, _global_pos_weight
from ptv3_binary import build_binary_model, BinarySegHead
from scalar_gat import binary_focal_loss

_teacher = None
_teacher_device = None


def _load_teacher(device: torch.device):
    global _teacher, _teacher_device
    if _teacher is None or _teacher_device != device:
        teacher, _ = build_binary_model()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()
        _teacher = teacher
        _teacher_device = device
    return _teacher


def score_cloud(features: np.ndarray, device: torch.device,
                epochs: int = 200,
                gt_labels: np.ndarray | None = None) -> np.ndarray:
    labels = make_scalar_labels(features, gt_labels)
    if labels.sum() < 5:
        return np.zeros(len(features), dtype=np.float32)

    teacher = _load_teacher(device)

    # Encoding com backbone (1 forward pass, frozen)
    x = torch.tensor(features, device=device)
    with torch.no_grad():
        backbone_feats = teacher(x)   # (N, 512)

    y  = torch.tensor(labels, dtype=torch.float32).to(device)
    pw = pos_weight_tensor(labels, device)

    head  = BinarySegHead(d_model=512).to(device)
    opt   = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss, best_state = float('inf'), copy.deepcopy(head.state_dict())

    for _ in range(epochs):
        head.train()
        opt.zero_grad()
        # Jitter leve no espaço latente como augmentação
        x_aug = backbone_feats + torch.randn_like(backbone_feats) * 0.01
        logits = head(x_aug).squeeze(-1)
        loss = binary_focal_loss(logits, y, pw)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = copy.deepcopy(head.state_dict())

    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        scores = torch.sigmoid(head(backbone_feats).squeeze(-1)).cpu().numpy()
    return scores.astype(np.float32)


def train_global(train_data: list, device: torch.device,
                 epochs: int = 200):
    """Extrai features 512D do backbone para todos os pontos de treino, treina só a head."""
    teacher = _load_teacher(device)

    all_feats, all_labels = [], []
    for d in train_data:
        x = torch.tensor(d['features'], dtype=torch.float32).to(device)
        with torch.no_grad():
            feat_512 = teacher(x).cpu().numpy()   # (N, 512)
        if d['has_crack']:
            lbl = (d['labels'] > 0).astype(np.float32)
        else:
            lbl = np.zeros(len(feat_512), dtype=np.float32)
        all_feats.append(feat_512)
        all_labels.append(lbl)

    X = np.concatenate(all_feats, axis=0).astype(np.float32)
    y = np.concatenate(all_labels, axis=0).astype(np.float32)
    # backbone já normaliza internamente — sem StandardScaler

    pw = _global_pos_weight(y, device)
    head = BinarySegHead(d_model=512).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    tensor_X = torch.tensor(X)
    tensor_y = torch.tensor(y)
    for _ in range(epochs):
        head.train()
        idx = torch.randperm(len(tensor_X))[:4096]
        xb, yb = tensor_X[idx].to(device), tensor_y[idx].to(device)
        opt.zero_grad()
        loss_fn(head(xb).squeeze(-1), yb).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()

    head.eval()
    return head   # backbone carregado via _load_teacher na inferência


def score_global(head, features: np.ndarray, device: torch.device) -> np.ndarray:
    teacher = _load_teacher(device)
    x = torch.tensor(features, dtype=torch.float32).to(device)
    with torch.no_grad():
        feat_512 = teacher(x)
        scores = torch.sigmoid(head(feat_512).squeeze(-1)).cpu().numpy()
    return scores.astype(np.float32)
