# DEPRECATED — experimento pontual concluído em 20/05/2026.
# Estratégia escolhida: prevalence birregime (adaptive_threshold.py).
# Resultados salvos em results_v2/eval_adaptive_*.csv. Não precisa re-rodar.

"""
eval_adaptive.py — Compara as 3 estratégias de threshold nas nuvens de TREINO.

Roda apenas GMMScalar_v2 e PTv3_v2 (rápidos) para validar as estratégias.
Estratégias:
  fixed_0.5       — baseline atual
  otsu_on_scores  — Otsu aplicado nos scores de saída
  prevalence      — threshold por percentil (0.22 × Otsu%)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import importlib, csv, time
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

from utils.config import BASE_PATH, DATA_TRAIN, setup_logging
from utils.data import load_folder
from v2.utils import make_scalar_labels
from v2.adaptive_threshold import STRATEGIES, compute_otsu_pct
import scalar_membank as smb

log     = setup_logging(f'{BASE_PATH}/logs_v2')
DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS  = 200
RESULTS = f'{BASE_PATH}/results_v2'

# Modelos a testar (escolhidos por velocidade + qualidade)
MODELS = {
    'GMMScalar_v2': 'v2.gmm_scalar_v2',
    'PTv3_v2'     : 'v2.ptv3_v2',
}


def metrics(gt, preds, scores):
    if gt.sum() == 0 or gt.sum() == len(gt):
        return {'f1': float('nan'), 'auroc': float('nan'), 'ap': float('nan'),
                'pred_pct': float(preds.mean() * 100)}
    return {
        'f1'      : f1_score(gt, preds, zero_division=0),
        'auroc'   : roc_auc_score(gt, scores),
        'ap'      : average_precision_score(gt, scores),
        'pred_pct': float(preds.mean() * 100),
    }


def main():
    ts  = datetime.now().strftime('%d%m%Y_%H%M%S')
    os.makedirs(RESULTS, exist_ok=True)

    print(f"\n{'='*95}")
    print(f"  eval_adaptive — {datetime.now():%Y-%m-%d %H:%M:%S}  |  Device: {DEVICE}")
    print(f"{'='*95}\n")

    all_data = load_folder(DATA_TRAIN)
    smb.apply_global_scalar_norm(all_data)
    crack_clouds = [d for d in all_data if d['has_crack']]
    print(f"Nuvens crack: {len(crack_clouds)}\n")

    loaded = {}
    for name, path in MODELS.items():
        try:
            loaded[name] = importlib.import_module(path)
            print(f"  ✓ {name}")
        except Exception as e:
            print(f"  ✗ {name}: {e}")

    # Acumuladores: model → strategy → lista de métricas
    acc = {m: {s: {'f1':[], 'auroc':[], 'ap':[], 'pred_pct':[]}
               for s in STRATEGIES} for m in loaded}

    rows = []
    sep = '─' * 95

    for i, cloud in enumerate(crack_clouds):
        fname    = cloud['filename']
        feat     = cloud['features']
        gt       = cloud['labels']
        otsu_pct = compute_otsu_pct(feat) * 100
        gt_pct   = gt.mean() * 100

        print(f"\n{sep}")
        print(f"[{i+1:02d}/{len(crack_clouds)}] {fname}  GT={gt_pct:.1f}%  Otsu={otsu_pct:.1f}%"
              f"{'  ← INVERTIDA?' if otsu_pct > 50 else ''}")
        print(f"{'Modelo':<18} {'Estratégia':<16} {'F1':>6} {'AUROC':>7} {'AP':>7} {'Pred%':>7} {'Thr':>7} {'Inv':>4}")
        print(f"{'─'*75}")

        row = {'filename': fname, 'gt_pct': round(gt_pct, 2), 'otsu_pct': round(otsu_pct, 2)}

        for mod_name, mod in loaded.items():
            # Obter scores brutos uma vez
            try:
                raw_scores = mod.score_cloud(feat, DEVICE, epochs=EPOCHS, gt_labels=gt)
                raw_scores = np.nan_to_num(raw_scores, nan=0.5)
            except Exception as e:
                print(f"  {mod_name} falhou: {e}")
                continue

            for strat_name, strat_fn in STRATEGIES.items():
                preds, thr, inverted = strat_fn(raw_scores, feat)
                # Para AUROC/AP usar os scores (possivelmente invertidos)
                s_eval = (1.0 - raw_scores) if inverted else raw_scores
                m = metrics(gt, preds, s_eval)

                f1_s   = f"{m['f1']:.3f}"   if not np.isnan(m['f1'])   else "  NaN"
                au_s   = f"{m['auroc']:.3f}" if not np.isnan(m['auroc']) else "  NaN"
                ap_s   = f"{m['ap']:.3f}"   if not np.isnan(m['ap'])   else "  NaN"

                print(f"  {mod_name:<16} {strat_name:<16} {f1_s:>6} {au_s:>7} {ap_s:>7}"
                      f" {m['pred_pct']:>6.1f}% {thr:>7.3f} {'SIM' if inverted else 'não':>4}")

                for k, v in m.items():
                    if not np.isnan(v): acc[mod_name][strat_name][k].append(v)

                row[f'{mod_name}_{strat_name}_f1']       = round(m['f1'], 4)   if not np.isnan(m['f1']) else None
                row[f'{mod_name}_{strat_name}_auroc']     = round(m['auroc'], 4) if not np.isnan(m['auroc']) else None
                row[f'{mod_name}_{strat_name}_pred_pct']  = round(m['pred_pct'], 2)
                row[f'{mod_name}_{strat_name}_inverted']  = inverted

        rows.append(row)

    # CSV
    csv_path = os.path.join(RESULTS, f'eval_adaptive_{ts}.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Tabela resumo
    print(f"\n\n{'='*95}")
    print(f"  MÉDIAS ({len(crack_clouds)} nuvens)")
    print(f"{'='*95}")
    print(f"  {'Modelo':<18} {'Estratégia':<16} {'F1':>7} {'AUROC':>7} {'AP':>7} {'Pred%':>7}")
    print(f"  {'─'*60}")

    for mod_name in loaded:
        for strat_name in STRATEGIES:
            a = acc[mod_name][strat_name]
            f1   = np.mean(a['f1'])       if a['f1']   else float('nan')
            auroc= np.mean(a['auroc'])    if a['auroc'] else float('nan')
            ap   = np.mean(a['ap'])       if a['ap']   else float('nan')
            pp   = np.mean(a['pred_pct']) if a['pred_pct'] else float('nan')

            f1_s  = f"{f1:.4f}"   if not np.isnan(f1)   else "   NaN"
            au_s  = f"{auroc:.4f}" if not np.isnan(auroc) else "   NaN"
            ap_s  = f"{ap:.4f}"   if not np.isnan(ap)   else "   NaN"
            pp_s  = f"{pp:.1f}%"  if not np.isnan(pp)   else "   NaN"

            print(f"  {mod_name:<18} {strat_name:<16} {f1_s:>7} {au_s:>7} {ap_s:>7} {pp_s:>7}")
        print()

    print(f"{'='*95}")
    print(f"\nCSV: {csv_path}\n")


if __name__ == '__main__':
    main()
