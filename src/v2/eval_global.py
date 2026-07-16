"""
eval_global.py — Avalia modelos em modo global (LOCO: Leave-One-Cloud-Out).

Para cada avaria_i com GT labels:
  - Treino: todas n_avaria + todas avaria EXCETO avaria_i
  - Teste:  avaria_i
  - Threshold: prevalence birregime (mesmo adaptive_threshold.py)

Logs em:    {BASE_PATH}/logs_v2/run_TIMESTAMP.log
Resultados: {BASE_PATH}/results_v2/eval_global_TIMESTAMP.csv
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import csv
import time
import importlib
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from utils.config import BASE_PATH, DATA_TRAIN, setup_logging
from utils.data import load_folder
from v2.adaptive_threshold import strategy_prevalence
import scalar_membank as smb

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS  = 200
RESULTS = f'{BASE_PATH}/results_v2'
LOGS    = f'{BASE_PATH}/logs_v2'

MODELS = {
    'GMMScalar_global' : 'v2.gmm_scalar_v2',
    'GMM-AE_global'    : 'v2.gmm_ae_v2',
    'GMM-VAE_global'   : 'v2.gmm_vae_v2',
    'ScalarGAT_global' : 'v2.scalar_gat_v2',
    'ScalarMAE_global' : 'v2.scalar_mae_v2',
    'MemBank_global'   : 'v2.scalar_membank_v2',
    'NormFlow_global'  : 'v2.norm_flow_v2',
    'PTv3_global'      : 'v2.ptv3_v2',
}


def main():
    log = setup_logging(LOGS)
    ts  = datetime.now().strftime('%d%m%Y_%H%M%S')
    sep = '═' * 72
    os.makedirs(RESULTS, exist_ok=True)

    log.info(f"\n{sep}")
    log.info(f"  eval_global — {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"  Device: {DEVICE}  |  Epochs: {EPOCHS}  |  Protocolo: LOCO")
    log.info(f"  Modelos: {len(MODELS)}")
    log.info(f"{sep}\n")

    all_data = load_folder(DATA_TRAIN)
    smb.apply_global_scalar_norm(all_data)

    crack_clouds  = [d for d in all_data if d['has_crack']]
    normal_clouds = [d for d in all_data if not d['has_crack']]
    log.info(f"Nuvens avaria (GT): {len(crack_clouds)}  |  Nuvens normais: {len(normal_clouds)}\n")

    loaded = {}
    for name, module_path in MODELS.items():
        try:
            loaded[name] = importlib.import_module(module_path)
            log.info(f"  ✓ {name}")
        except Exception as e:
            log.error(f"  ✗ {name}: {e}")

    # acumuladores para tabela resumo
    all_auroc = {n: [] for n in loaded}
    all_ap    = {n: [] for n in loaded}
    all_f1    = {n: [] for n in loaded}

    rows = []
    sep2 = '─' * 72

    for i, test_cloud in enumerate(crack_clouds):
        fname = test_cloud['filename']
        gt    = (test_cloud['labels'] > 0).astype(np.int32)
        feat  = test_cloud['features']

        train_set = [c for c in crack_clouds if c is not test_cloud] + normal_clouds

        log.info(f"\n{sep2}")
        log.info(f"[{i+1:02d}/{len(crack_clouds)}] {fname}  ({len(feat):,} pts)"
                 f"  GT={gt.mean()*100:.1f}%  treino={len(train_set)} nuvens")
        log.info(f"{sep2}")

        row = {
            'filename': fname,
            'n_points': len(feat),
            'gt_pct':   round(float(gt.mean()) * 100, 2),
        }

        for mod_name, mod in loaded.items():
            t0 = time.time()
            try:
                model  = mod.train_global(train_set, DEVICE, epochs=EPOCHS)
                scores = mod.score_global(model, feat, DEVICE)
                scores = np.nan_to_num(scores, nan=0.5, posinf=1.0, neginf=0.0)

                preds, thr, _ = strategy_prevalence(scores, feat)

                auroc = (roc_auc_score(gt, scores)
                         if 0 < gt.sum() < len(gt) else float('nan'))
                ap    = (average_precision_score(gt, scores)
                         if 0 < gt.sum() < len(gt) else float('nan'))
                f1    = f1_score(gt, preds, zero_division=0)
                elapsed = time.time() - t0

                log.info(f"  {mod_name:<24} AUROC={auroc:.3f}  AP={ap:.3f}"
                         f"  F1={f1:.3f}  [{elapsed:.0f}s]")

                if not np.isnan(auroc): all_auroc[mod_name].append(auroc)
                if not np.isnan(ap):    all_ap[mod_name].append(ap)
                if not np.isnan(f1):    all_f1[mod_name].append(f1)

                row.update({
                    f'{mod_name}_auroc': round(float(auroc), 4),
                    f'{mod_name}_ap':    round(float(ap),    4),
                    f'{mod_name}_f1':    round(float(f1),    4),
                    f'{mod_name}_t':     round(elapsed, 1),
                    f'{mod_name}_thr':   round(float(thr),   4),
                })
            except Exception as e:
                log.error(f"  {mod_name:<24} ERRO: {e}")
                row.update({
                    f'{mod_name}_auroc': float('nan'),
                    f'{mod_name}_ap':    float('nan'),
                    f'{mod_name}_f1':    float('nan'),
                    f'{mod_name}_t':     float('nan'),
                    f'{mod_name}_thr':   float('nan'),
                })

        rows.append(row)

    # ── CSV ────────────────────────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS, f'eval_global_{ts}.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # ── Tabela resumo ──────────────────────────────────────────────────────────
    header_w = 24
    summary  = f"\n{'='*80}\n  MÉDIAS LOCO ({len(crack_clouds)} nuvens com GT)\n{'='*80}\n"
    summary += f"  {'Modelo':<{header_w}}  {'AUROC':>8}  {'AP':>8}  {'F1-prev':>8}  {'N':>4}\n"
    summary += f"  {'─'*78}\n"

    for name in loaded:
        a_vals = [v for v in all_auroc[name] if not np.isnan(v)]
        p_vals = [v for v in all_ap[name]    if not np.isnan(v)]
        f_vals = [v for v in all_f1[name]    if not np.isnan(v)]

        ma = f"{np.mean(a_vals):.4f}" if a_vals else "   NaN"
        mp = f"{np.mean(p_vals):.4f}" if p_vals else "   NaN"
        mf = f"{np.mean(f_vals):.4f}" if f_vals else "   NaN"

        summary += f"  {name:<{header_w}}  {ma:>8}  {mp:>8}  {mf:>8}  {len(a_vals):>4}\n"

    summary += f"{'='*80}\n\nCSV: {csv_path}\n"

    print(summary)
    log.info(summary)


if __name__ == '__main__':
    main()
