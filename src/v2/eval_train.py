"""
eval_train.py — Avalia os modelos v2 nas nuvens de TREINO com ground truth.

Para cada nuvem avaria_* (has_crack=True):
  - Roda cada modelo v2 em modo per-cloud (treina com scalar_labels Otsu)
  - Avalia scores vs. labels manuais (ground truth do PLY)
  - Computa: AUROC, AP, F1@0.5

Inclui também o Otsu puro como baseline (score = 1 - scalar_field normalizado).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import csv, time
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from utils.config import BASE_PATH, DATA_TRAIN, setup_logging
from utils.data import load_folder
from v2.utils import make_scalar_labels
import scalar_membank as smb

log       = setup_logging(f'{BASE_PATH}/logs_v2')
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS    = 200
THRESHOLD = 0.5
RESULTS   = f'{BASE_PATH}/results_v2'

MODELS = {
    'GMMScalar_v2'    : 'v2.gmm_scalar_v2',
    'GMM-AE_v2'       : 'v2.gmm_ae_v2',
    'GMM-VAE_v2'      : 'v2.gmm_vae_v2',
    'ScalarGAT_v2'    : 'v2.scalar_gat_v2',
    'ScalarMAE_v2'    : 'v2.scalar_mae_v2',
    'ScalarMemBank_v2': 'v2.scalar_membank_v2',
    'PTv3_v2'         : 'v2.ptv3_v2',
    'NormFlow_v2'     : 'v2.norm_flow_v2',
}


def _compute_metrics(scores: np.ndarray, gt: np.ndarray) -> dict:
    """AUROC / AP / F1 — retorna NaN se classe única."""
    if gt.sum() == 0 or gt.sum() == len(gt):
        return {'auroc': float('nan'), 'ap': float('nan'), 'f1': float('nan')}
    try:
        auroc = roc_auc_score(gt, scores)
        ap    = average_precision_score(gt, scores)
        preds = (scores >= THRESHOLD).astype(int)
        f1    = f1_score(gt, preds, zero_division=0)
        return {'auroc': auroc, 'ap': ap, 'f1': f1}
    except Exception as e:
        return {'auroc': float('nan'), 'ap': float('nan'), 'f1': float('nan')}


def _otsu_scores(features: np.ndarray) -> np.ndarray:
    """Baseline Otsu: score = probabilidade de ser crack via scalar_field."""
    sf = features[:, 9].astype(np.float64)
    lo, hi = sf.min(), sf.max()
    if hi - lo < 1e-8:
        return np.full(len(sf), 0.5, dtype=np.float32)
    # Inverte: baixo scalar = mais escuro = mais crack → score alto
    return (1.0 - (sf - lo) / (hi - lo)).astype(np.float32)


def run_model(mod_name: str, mod_module, cloud: dict) -> dict:
    feat   = cloud['features']
    gt     = cloud['labels']

    t0 = time.time()
    try:
        if mod_name in ('ScalarMemBank_v2', 'NormFlow_v2'):
            scores = mod_module.score_cloud(feat, DEVICE, gt_labels=gt)
        else:
            scores = mod_module.score_cloud(feat, DEVICE, epochs=EPOCHS, gt_labels=gt)

        scores = np.nan_to_num(scores, nan=0.5, posinf=1.0, neginf=0.0)
        metrics = _compute_metrics(scores, gt)
        elapsed = time.time() - t0

        return {**metrics, 'elapsed_s': round(elapsed, 1), 'status': 'ok'}
    except Exception as e:
        log.error(f"    {mod_name} falhou: {e}")
        return {'auroc': float('nan'), 'ap': float('nan'), 'f1': float('nan'),
                'elapsed_s': 0, 'status': f'erro: {e}'}


def main():
    ts  = datetime.now().strftime('%d%m%Y_%H%M%S')
    sep = '═' * 70
    os.makedirs(RESULTS, exist_ok=True)

    log.info(f"\n{sep}")
    log.info(f"  eval_train v2 — {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"  Device: {DEVICE}  |  Epochs: {EPOCHS}  |  Threshold: {THRESHOLD}")
    log.info(f"  Avaliação: modelos v2 nas nuvens de TREINO (ground truth)")
    log.info(f"{sep}\n")

    # ── Dados ──────────────────────────────────────────────────────────────────
    all_data = load_folder(DATA_TRAIN)
    smb.apply_global_scalar_norm(all_data)

    crack_clouds  = [d for d in all_data if d['has_crack']]
    normal_clouds = [d for d in all_data if not d['has_crack']]
    log.info(f"Treino: {len(crack_clouds)} crack  |  {len(normal_clouds)} normais\n")

    # NormFlow v2 — treina/carrega uma única vez nas nuvens normais
    import v2.norm_flow_v2 as _nf
    import os as _os
    if not _os.path.exists(_nf._MODEL_PATH):
        log.info("  [NormFlow] Treinando flow em nuvens normais...")
        _nf.build_flow(normal_clouds, DEVICE)
    else:
        log.info(f"  [NormFlow] Carregando modelo salvo de {_nf._MODEL_PATH}")
        _nf._load_flow(DEVICE)

    # ── Importar módulos ───────────────────────────────────────────────────────
    import importlib
    loaded = {}
    for name, module_path in MODELS.items():
        try:
            loaded[name] = importlib.import_module(module_path)
            log.info(f"  ✓ {name}")
        except Exception as e:
            log.error(f"  ✗ {name}: {e}")

    # ── Avaliação per-cloud ────────────────────────────────────────────────────
    rows = []
    sep2 = '─' * 70

    # Acumula métricas por modelo
    all_auroc = {n: [] for n in list(loaded.keys()) + ['Otsu_baseline']}
    all_ap    = {n: [] for n in list(loaded.keys()) + ['Otsu_baseline']}
    all_f1    = {n: [] for n in list(loaded.keys()) + ['Otsu_baseline']}

    for i, cloud in enumerate(crack_clouds):
        fname = cloud['filename']
        gt    = cloud['labels']
        feat  = cloud['features']
        n_pts = len(feat)
        sl    = make_scalar_labels(feat)
        gt_pct  = 100.0 * gt.mean()
        sl_pct  = 100.0 * sl.mean()
        agree   = 100.0 * (gt == sl).mean()

        log.info(f"\n{sep2}")
        log.info(f"[{i+1:02d}/{len(crack_clouds)}] {fname}  ({n_pts:,} pts)")
        log.info(f"  GT crack: {gt_pct:.1f}%  |  Otsu pseudo-label: {sl_pct:.1f}%  |  Acordo Otsu/GT: {agree:.1f}%")
        log.info(f"{sep2}")

        # Baseline Otsu
        otsu_scores = _otsu_scores(feat)
        otsu_m      = _compute_metrics(otsu_scores, gt)
        log.info(f"  {'Otsu_baseline':<22} → AUROC={otsu_m['auroc']:.3f}  AP={otsu_m['ap']:.3f}  F1={otsu_m['f1']:.3f}")
        all_auroc['Otsu_baseline'].append(otsu_m['auroc'])
        all_ap['Otsu_baseline'].append(otsu_m['ap'])
        all_f1['Otsu_baseline'].append(otsu_m['f1'])

        row = {
            'filename'   : fname,
            'n_points'   : n_pts,
            'gt_crack_pct': round(gt_pct, 2),
            'otsu_pct'   : round(sl_pct, 2),
            'otsu_agree' : round(agree, 2),
            'Otsu_baseline_auroc': round(otsu_m['auroc'], 4),
            'Otsu_baseline_ap'   : round(otsu_m['ap'], 4),
            'Otsu_baseline_f1'   : round(otsu_m['f1'], 4),
        }

        for mod_name, mod in loaded.items():
            result = run_model(mod_name, mod, cloud)
            auroc, ap, f1 = result['auroc'], result['ap'], result['f1']
            log.info(f"  {mod_name:<22} → AUROC={auroc:.3f}  AP={ap:.3f}  F1={f1:.3f}  [{result['elapsed_s']:.1f}s]")

            if not np.isnan(auroc): all_auroc[mod_name].append(auroc)
            if not np.isnan(ap):    all_ap[mod_name].append(ap)
            if not np.isnan(f1):    all_f1[mod_name].append(f1)

            for k, v in result.items():
                row[f'{mod_name}_{k}'] = v

        rows.append(row)

    # ── CSV ────────────────────────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS, f'eval_train_{ts}.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # ── Tabela resumo final ────────────────────────────────────────────────────
    model_names = ['Otsu_baseline'] + list(loaded.keys())
    header_w = 22

    print(f"\n{'='*90}")
    print(f"  MÉDIAS ({len(crack_clouds)} nuvens com ground truth)")
    print(f"{'='*90}")
    print(f"  {'Modelo':<{header_w}}  {'AUROC':>8}  {'AP':>8}  {'F1@0.5':>8}  {'N':>4}")
    print(f"  {'─'*88}")

    for name in model_names:
        a_vals = [v for v in all_auroc[name] if not np.isnan(v)]
        p_vals = [v for v in all_ap[name]    if not np.isnan(v)]
        f_vals = [v for v in all_f1[name]    if not np.isnan(v)]

        mean_a = np.mean(a_vals) if a_vals else float('nan')
        mean_p = np.mean(p_vals) if p_vals else float('nan')
        mean_f = np.mean(f_vals) if f_vals else float('nan')
        n      = len(a_vals)

        a_str = f"{mean_a:.4f}" if not np.isnan(mean_a) else "  NaN "
        p_str = f"{mean_p:.4f}" if not np.isnan(mean_p) else "  NaN "
        f_str = f"{mean_f:.4f}" if not np.isnan(mean_f) else "  NaN "

        print(f"  {name:<{header_w}}  {a_str:>8}  {p_str:>8}  {f_str:>8}  {n:>4}")

    print(f"{'='*90}")
    print(f"\nCSV: {csv_path}\n")

    log.info(f"\nCSV: {csv_path}\n")


if __name__ == '__main__':
    main()
