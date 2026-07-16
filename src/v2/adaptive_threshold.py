"""
adaptive_threshold.py — Threshold adaptativo por nuvem baseado no padrão Otsu.

Padrão identificado no treino (32 nuvens com GT):
  - Otsu sistematicamente superestima crack: GT média ≈ 7%, Otsu média ≈ 35%
  - NÃO há inversão de sinal — nuvens com Otsu% > 50% têm AUROC original 0.86-1.0

Dois regimes de correção (motivados pelos dados, sem overfitting a números):
  - Otsu% ≤ 20%: Otsu já está razoavelmente calibrado (superestima ~1.5×)
                  → usar otsu_pct diretamente como estimativa de crack
  - Otsu% > 20%: Otsu superestima muito (4× a 12×), fator de correção 0.22
                  → usar otsu_pct × 0.22

Três estratégias:
  A) fixed_0.5       — baseline, threshold fixo em 0.5
  B) otsu_on_scores  — Otsu aplicado nos próprios scores de saída do modelo
  C) prevalence      — threshold por percentil com correção birregime
"""
import numpy as np
from v2.utils import make_scalar_labels

CORRECTION_HIGH = 0.22   # Otsu% > 20%: superestima muito
OTSU_LOW_CUTOFF = 0.20   # abaixo disso, Otsu já é razoável


def compute_otsu_pct(features: np.ndarray) -> float:
    return float(make_scalar_labels(features).mean())


def _estimate_crack_pct(otsu_pct: float) -> float:
    """Dois regimes: sem correção para Otsu baixo, correção forte para Otsu alto."""
    if otsu_pct <= OTSU_LOW_CUTOFF:
        estimated = otsu_pct              # Otsu calibrado nessa faixa
    else:
        estimated = otsu_pct * CORRECTION_HIGH
    return float(np.clip(estimated, 0.01, 0.45))


def strategy_fixed(scores: np.ndarray, features: np.ndarray,
                   thr: float = 0.5) -> tuple[np.ndarray, float, bool]:
    preds = (scores >= thr).astype(np.int64)
    return preds, thr, False


def strategy_otsu_on_scores(scores: np.ndarray, features: np.ndarray
                             ) -> tuple[np.ndarray, float, bool]:
    """Aplica Otsu diretamente nos scores contínuos de saída do modelo."""
    try:
        from skimage.filters import threshold_otsu
        thr = float(threshold_otsu(scores))
    except Exception:
        thr = float(np.median(scores))
    preds = (scores >= thr).astype(np.int64)
    if preds.mean() > 0.8:   # sanidade: >80% crack é implausível
        preds = 1 - preds
        thr   = 1.0 - thr
    return preds, thr, False


def strategy_prevalence(scores: np.ndarray, features: np.ndarray
                        ) -> tuple[np.ndarray, float, bool]:
    """Threshold por percentil com correção birregime.

    Otsu% ≤ 20%: sem correção (Otsu já calibrado)
    Otsu% > 20%: fator 0.22 (corrige superestimação sistemática)
    """
    otsu_pct = compute_otsu_pct(features)
    estimated_crack = _estimate_crack_pct(otsu_pct)
    thr = float(np.percentile(scores, 100.0 * (1.0 - estimated_crack)))
    preds = (scores >= thr).astype(np.int64)
    return preds, thr, False


STRATEGIES = {
    'fixed_0.5'      : lambda s, f: strategy_fixed(s, f, thr=0.5),
    'otsu_on_scores' : strategy_otsu_on_scores,
    'prevalence'     : strategy_prevalence,
}
