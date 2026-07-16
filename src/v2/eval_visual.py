"""
eval_visual.py — Análise visual + precision/recall/F1 por nuvem para todos os modelos v2.

TREINO (has_crack=True, tem ground truth):
  - Roda todos os 7 modelos com adaptive threshold (prevalence birregime)
  - Calcula precision/recall/F1/AUROC/AP por nuvem vs GT
  - Salva PLYs: _pred.ply (crack=vermelho), _gt.ply (GT=vermelho), _cmp.ply (4 cores)
  - Gera gráficos de barras por modelo (plot_loco_metrics)

TESTE (sem ground truth):
  - Roda todos os 7 modelos
  - Salva _pred.ply (crack=vermelho)
  - Mostra Otsu% vs pred% por nuvem

Uso:
  uv run python src/v2/eval_visual.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import importlib, time
from datetime import datetime

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, precision_score, recall_score)

from utils.config import BASE_PATH, DATA_TRAIN, setup_logging
from utils.data import load_folder
from utils.visualization import save_crack_ply, plot_loco_metrics
from v2.utils import make_scalar_labels
from v2.adaptive_threshold import strategy_prevalence, compute_otsu_pct
import scalar_membank as smb

log     = setup_logging(f'{BASE_PATH}/logs_v2')
DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS  = 400
RESULTS = f'{BASE_PATH}/results_v2/eval_visual'
DATA_TEST = f'{BASE_PATH}/data/test'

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


# ── Utilitários ───────────────────────────────────────────────────────────────

def _get_scores(mod_name, mod, feat, gt_labels=None):
    if mod_name in ('ScalarMemBank_v2', 'NormFlow_v2'):
        return mod.score_cloud(feat, DEVICE, gt_labels=gt_labels)
    return mod.score_cloud(feat, DEVICE, epochs=EPOCHS, gt_labels=gt_labels)


def _metrics(gt, preds, scores):
    if gt.sum() == 0 or gt.sum() == len(gt):
        nan = float('nan')
        return dict(precision=nan, recall=nan, f1=nan, auroc=nan, ap=nan)
    return dict(
        precision = precision_score(gt, preds, zero_division=0),
        recall    = recall_score(gt, preds, zero_division=0),
        f1        = f1_score(gt, preds, zero_division=0),
        auroc     = roc_auc_score(gt, scores),
        ap        = average_precision_score(gt, scores),
    )


def _save_cmp_ply(xyz, gt, preds, out_path):
    """PLY 4 cores: TP=verde, FP=vermelho, FN=azul, TN=cinza."""
    N  = len(xyz)
    tp = (preds == 1) & (gt == 1)
    fp = (preds == 1) & (gt == 0)
    fn = (preds == 0) & (gt == 1)

    colors = np.full((N, 3), 160, dtype=np.uint8)   # TN = cinza
    colors[tp] = [0, 200, 0]                          # TP = verde
    colors[fp] = [255, 50, 50]                        # FP = vermelho
    colors[fn] = [50, 100, 255]                       # FN = azul

    dtype = [('x','f4'),('y','f4'),('z','f4'),
             ('red','u1'),('green','u1'),('blue','u1'),
             ('tp','u1'),('fp','u1'),('fn','u1')]
    v = np.zeros(N, dtype=dtype)
    v['x'] = xyz[:,0]; v['y'] = xyz[:,1]; v['z'] = xyz[:,2]
    v['red'] = colors[:,0]; v['green'] = colors[:,1]; v['blue'] = colors[:,2]
    v['tp'] = tp.astype(np.uint8)
    v['fp'] = fp.astype(np.uint8)
    v['fn'] = fn.astype(np.uint8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    PlyData([PlyElement.describe(v, 'vertex')], text=False).write(out_path)


def _rgb_from_features(features):
    """Extrai RGB (cols 3:6) normalizado 0-1."""
    rgb = features[:, 3:6].copy()
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb


# ── Treino ────────────────────────────────────────────────────────────────────

def run_train(loaded, crack_clouds, ts):
    sep = '─' * 90

    # acumuladores por modelo: filename → métricas
    per_model_results = {m: [] for m in loaded}

    for i, cloud in enumerate(crack_clouds):
        fname = cloud['filename']
        feat  = cloud['features']
        gt    = cloud['labels']
        xyz   = feat[:, :3]
        rgb   = _rgb_from_features(feat)
        otsu_pct = compute_otsu_pct(feat) * 100
        gt_pct   = gt.mean() * 100

        print(f"\n{sep}")
        print(f"[{i+1:02d}/{len(crack_clouds)}] {fname}  GT={gt_pct:.1f}%  Otsu={otsu_pct:.1f}%")
        print(f"  {'Modelo':<20} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUROC':>7} {'AP':>7} {'Pred%':>7} {'t(s)':>5}")
        print(f"  {'─'*70}")

        for mod_name, mod in loaded.items():
            out_dir = os.path.join(RESULTS, mod_name)
            base    = fname.replace('.ply', '')
            t0 = time.time()

            try:
                raw_scores = _get_scores(mod_name, mod, feat, gt_labels=gt)
                raw_scores = np.nan_to_num(raw_scores, nan=0.5)
                preds, thr, _ = strategy_prevalence(raw_scores, feat)
                m = _metrics(gt, preds, raw_scores)
                elapsed = time.time() - t0

                # PLY predição + GT (save_crack_ply cuida de ambos)
                pred_path = os.path.join(out_dir, f'{base}_pred.ply')
                save_crack_ply(xyz, rgb, preds, pred_path, gt_labels=gt)

                # PLY comparação 4 cores
                cmp_path = os.path.join(out_dir, f'{base}_cmp.ply')
                _save_cmp_ply(xyz, gt, preds, cmp_path)

                prec_s  = f"{m['precision']:.3f}" if not np.isnan(m['precision']) else "  NaN"
                rec_s   = f"{m['recall']:.3f}"    if not np.isnan(m['recall'])    else "  NaN"
                f1_s    = f"{m['f1']:.3f}"        if not np.isnan(m['f1'])        else "  NaN"
                auroc_s = f"{m['auroc']:.3f}"     if not np.isnan(m['auroc'])     else "   NaN"
                ap_s    = f"{m['ap']:.3f}"        if not np.isnan(m['ap'])        else "   NaN"
                pred_pct = preds.mean() * 100

                print(f"  {mod_name:<20} {prec_s:>6} {rec_s:>6} {f1_s:>6} {auroc_s:>7} {ap_s:>7} {pred_pct:>6.1f}% {elapsed:>5.1f}")

                per_model_results[mod_name].append({
                    'filename': fname,
                    'gt_pct'  : round(gt_pct, 2),
                    'otsu_pct': round(otsu_pct, 2),
                    'precision': m['precision'],
                    'recall'   : m['recall'],
                    'f1'       : m['f1'],
                    'auroc'    : m['auroc'],
                    'ap'       : m['ap'],
                    'pred_pct' : round(pred_pct, 2),
                    'elapsed_s': round(elapsed, 1),
                })

            except Exception as e:
                log.error(f"  {mod_name} falhou em {fname}: {e}")
                print(f"  {mod_name:<20} ERRO: {e}")

    # Gráficos + tabela resumo por modelo
    print(f"\n\n{'='*90}")
    print(f"  RESUMO TREINO — Médias por modelo (threshold: prevalence birregime)")
    print(f"{'='*90}")
    print(f"  {'Modelo':<22} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUROC':>7} {'AP':>7} {'N':>4}")
    print(f"  {'─'*65}")

    for mod_name, results in per_model_results.items():
        if not results:
            continue
        plot_dir = os.path.join(RESULTS, mod_name)
        loco_fmt = [{'filename': r['filename'], 'auroc': r['auroc'],
                     'f1': r['f1'], 'ap': r['ap']} for r in results]
        plot_loco_metrics(loco_fmt, plot_dir, mod_name, ts)

        valid = [r for r in results if not np.isnan(r['f1'])]
        if not valid:
            continue
        mp = np.nanmean([r['precision'] for r in results])
        mr = np.nanmean([r['recall']    for r in results])
        mf = np.nanmean([r['f1']        for r in results])
        ma = np.nanmean([r['auroc']     for r in results])
        map_ = np.nanmean([r['ap']      for r in results])
        n  = len(valid)
        print(f"  {mod_name:<22} {mp:>7.4f} {mr:>7.4f} {mf:>7.4f} {ma:>7.4f} {map_:>7.4f} {n:>4}")

    print(f"{'='*90}")
    return per_model_results


# ── Teste ─────────────────────────────────────────────────────────────────────

def run_test(loaded, test_clouds, ts):
    sep = '─' * 90
    print(f"\n\n{'='*90}")
    print(f"  TESTE — Predições (sem ground truth)")
    print(f"{'='*90}")

    for i, cloud in enumerate(test_clouds):
        fname    = cloud['filename']
        feat     = cloud['features']
        xyz      = feat[:, :3]
        rgb      = _rgb_from_features(feat)
        otsu_pct = compute_otsu_pct(feat) * 100

        print(f"\n{sep}")
        print(f"[{i+1:02d}/{len(test_clouds)}] {fname}  Otsu={otsu_pct:.1f}%")
        print(f"  {'Modelo':<20} {'Pred%':>7} {'Thr':>7} {'t(s)':>5}")
        print(f"  {'─'*42}")

        for mod_name, mod in loaded.items():
            out_dir = os.path.join(RESULTS, mod_name, 'test')
            base    = fname.replace('.ply', '')
            t0 = time.time()

            try:
                raw_scores = _get_scores(mod_name, mod, feat, gt_labels=None)
                raw_scores = np.nan_to_num(raw_scores, nan=0.5)
                preds, thr, _ = strategy_prevalence(raw_scores, feat)
                elapsed = time.time() - t0

                pred_path = os.path.join(out_dir, f'{base}_pred.ply')
                save_crack_ply(xyz, rgb, preds, pred_path)

                pred_pct = preds.mean() * 100
                print(f"  {mod_name:<20} {pred_pct:>6.1f}% {thr:>7.3f} {elapsed:>5.1f}")

            except Exception as e:
                log.error(f"  {mod_name} falhou em {fname}: {e}")
                print(f"  {mod_name:<20} ERRO: {e}")

    print(f"\n{'='*90}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ts  = datetime.now().strftime('%d%m%Y_%H%M%S')
    os.makedirs(RESULTS, exist_ok=True)

    print(f"\n{'='*90}")
    print(f"  eval_visual v2 — {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Device: {DEVICE}  |  Epochs: {EPOCHS}  |  Threshold: prevalence birregime")
    print(f"  Saída:  {RESULTS}/")
    print(f"{'='*90}\n")

    # Dados
    train_data = load_folder(DATA_TRAIN)
    test_data  = load_folder(DATA_TEST)
    smb.apply_global_scalar_norm(train_data + test_data)

    crack_clouds  = [d for d in train_data if d['has_crack']]
    normal_clouds = [d for d in train_data if not d['has_crack']]
    print(f"Treino crack: {len(crack_clouds)}  |  Normais: {len(normal_clouds)}  |  Teste: {len(test_data)}\n")

    # NormFlow v2 — treina/carrega uma única vez nas nuvens normais
    import v2.norm_flow_v2 as _nf
    import os as _os
    if not _os.path.exists(_nf._MODEL_PATH):
        print("  [NormFlow] Treinando flow em nuvens normais...")
        _nf.build_flow(normal_clouds, DEVICE)
    else:
        print(f"  [NormFlow] Carregando modelo salvo de {_nf._MODEL_PATH}")
        _nf._load_flow(DEVICE)

    # Importar modelos
    loaded = {}
    for name, path in MODELS.items():
        try:
            loaded[name] = importlib.import_module(path)
            print(f"  ✓ {name}")
        except Exception as e:
            log.error(f"  ✗ {name}: {e}")
            print(f"  ✗ {name}: {e}")

    print()

    # Executar
    run_train(loaded, crack_clouds, ts)
    run_test(loaded, test_data, ts)

    print(f"\nPLYs salvos em: {RESULTS}/")
    print(f"  Legenda _cmp.ply: verde=TP  vermelho=FP  azul=FN  cinza=TN")
    print(f"  Abrir no CloudCompare: File → Open → selecionar os .ply\n")


if __name__ == '__main__':
    import importlib as _il
    main()
