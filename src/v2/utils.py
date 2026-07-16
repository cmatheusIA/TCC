"""
Utilitários compartilhados pelos modelos v2.

Mudança central: scalar_labels (Otsu por nuvem) como TARGET.
                 scalar_field permanece como feature no vetor 16D.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_scalar_labels(features: np.ndarray,
                       gt_labels: np.ndarray | None = None) -> np.ndarray:
    """
    Labels binárias per-cloud. Usa GT do PLY quando disponível; fallback Otsu.

    GT preferred: anotação manual é muito mais precisa que Otsu (F1 médio Otsu≈0.19).
    Fallback Otsu: usado apenas quando gt_labels is None (nuvens sem anotação).
    """
    if gt_labels is not None:
        return (gt_labels > 0).astype(np.int64)

    # Fallback: Otsu no scalar_field (col 9)
    sf = features[:, 9].astype(np.float64)
    try:
        from skimage.filters import threshold_otsu
        thr = threshold_otsu(sf)
        labels = (sf < thr).astype(np.int64)
    except Exception:
        labels = (sf < float(np.median(sf))).astype(np.int64)
    if labels.mean() > 0.8:
        labels = 1 - labels
    return labels


def pos_weight_tensor(labels: np.ndarray, device, cap: float = 20.0) -> torch.Tensor:
    n_pos = max(int(labels.sum()), 1)
    n_neg = len(labels) - n_pos
    return torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device).clamp(max=cap)


def save_result_ply(features: np.ndarray, preds: np.ndarray, out_path: str):
    from utils.visualization import save_crack_ply
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_crack_ply(
        xyz=features[:, :3].astype(np.float32),
        rgb_orig=features[:, 3:6].astype(np.float32),
        pred_labels=preds,
        out_path=out_path,
    )


# DEPRECATED — não usada em src/v2/; versão diferente existe em src/predict_test.py.
def p95_threshold(scores: np.ndarray) -> float:
    return float(np.percentile(scores, 95))


def _build_global_xy(train_data: list) -> tuple:
    """Concatena features e labels de todas as nuvens de treino.

    n_avaria (has_crack=False) → labels todos 0.
    avaria   (has_crack=True)  → labels GT binarizados.
    """
    feats_list, labels_list = [], []
    for d in train_data:
        f = d['features']
        if d['has_crack']:
            l = (d['labels'] > 0).astype(np.float32)
        else:
            l = np.zeros(len(f), dtype=np.float32)
        feats_list.append(f)
        labels_list.append(l)
    X = np.concatenate(feats_list, axis=0).astype(np.float32)
    y = np.concatenate(labels_list, axis=0).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


def _global_pos_weight(y: np.ndarray, device: torch.device,
                       cap: float = 20.0) -> torch.Tensor:
    n_pos = max(int(y.sum()), 1)
    n_neg = len(y) - n_pos
    return torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device).clamp(max=cap)
