"""
run_all.py — Roda todos os modelos v2 nas nuvens de data/test/.

Mudança central em todos os modelos:
  TARGET  = scalar_labels (Otsu por nuvem, dark=crack)
  FEATURE = vetor 16D completo (scalar_field incluído como feature)
  EPOCHS  = 200

Modelos per-cloud (treinam na própria nuvem de teste):
  GMM-Scalar v2, GMM-AE v2, GMM-VAE v2, ScalarGAT v2, ScalarMAE v2, PTv3 v2

Modelo com adaptação de domínio:
  ScalarMemBank v2 (encoder pré-treinado + memory bank estendido com patches normais do teste)

Saída: results_v2/<modelo>/<nuvem>_pred.ply + results_v2/resumo_<ts>.csv
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import csv, time
from datetime import datetime

import numpy as np
import torch

from utils.config import BASE_PATH, DATA_TRAIN, setup_logging
from utils.data import load_folder
from v2.utils import make_scalar_labels, save_result_ply
import scalar_membank as smb

log     = setup_logging(f'{BASE_PATH}/logs_v2')
DATA_TEST  = f'{BASE_PATH}/data/test'
RESULTS    = f'{BASE_PATH}/results_v2'
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS     = 200
THRESHOLD  = 0.5   # threshold fixo: probabilidade escalar_label=1


MODELS = {
    'GMMScalar_v2'  : 'v2.gmm_scalar_v2',
    'GMM-AE_v2'     : 'v2.gmm_ae_v2',
    'GMM-VAE_v2'    : 'v2.gmm_vae_v2',
    'ScalarGAT_v2'  : 'v2.scalar_gat_v2',
    'ScalarMAE_v2'  : 'v2.scalar_mae_v2',
    'ScalarMemBank_v2': 'v2.scalar_membank_v2',
    'PTv3_v2'       : 'v2.ptv3_v2',
    'NormFlow_v2'   : 'v2.norm_flow_v2',
}


def run_model(mod_name: str, mod_module, cloud: dict, ts: str) -> dict:
    fname  = cloud['filename']
    feat   = cloud['features']
    gt_lbl = cloud.get('labels')
    t0     = time.time()

    try:
        if mod_name in ('ScalarMemBank_v2', 'NormFlow_v2'):
            scores = mod_module.score_cloud(feat, DEVICE, gt_labels=gt_lbl)
        else:
            scores = mod_module.score_cloud(feat, DEVICE, epochs=EPOCHS, gt_labels=gt_lbl)

        scores = np.nan_to_num(scores, nan=0.5, posinf=1.0, neginf=0.0)
        preds  = (scores >= THRESHOLD).astype(np.int64)
        pct    = 100.0 * preds.mean()

        out_dir  = os.path.join(RESULTS, mod_name)
        out_path = os.path.join(out_dir, fname.replace('.ply', f'_pred_{ts}.ply'))
        save_result_ply(feat, preds, out_path)

        elapsed = time.time() - t0
        log.info(f"    {mod_name:<22} → {pct:5.1f}% crack  [{elapsed:.1f}s]")

        return {
            'crack_pct'  : round(pct, 2),
            'score_mean' : round(float(scores.mean()), 4),
            'score_p95'  : round(float(np.percentile(scores, 95)), 4),
            'elapsed_s'  : round(elapsed, 1),
            'status'     : 'ok',
        }

    except Exception as e:
        log.error(f"    {mod_name} falhou: {e}")
        return {'crack_pct': -1, 'status': f'erro: {e}'}


def main():
    ts  = datetime.now().strftime('%d%m%Y_%H%M%S')
    sep = '═' * 65
    os.makedirs(RESULTS, exist_ok=True)

    log.info(f"\n{sep}")
    log.info(f"  run_all v2 — {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"  Device: {DEVICE}  |  Epochs: {EPOCHS}  |  Threshold: {THRESHOLD}")
    log.info(f"  Mudança: scalar_labels (Otsu) como TARGET, 16D features como INPUT")
    log.info(f"{sep}\n")

    # ── Carregar dados ────────────────────────────────────────────────────────
    train_data = load_folder(DATA_TRAIN)
    test_data  = load_folder(DATA_TEST)
    if not test_data:
        log.error(f"Sem nuvens em {DATA_TEST}")
        return

    smb.apply_global_scalar_norm(train_data + test_data)
    train_normals = [d for d in train_data if not d['has_crack']]

    log.info(f"Treino: {len(train_normals)} normais  |  Teste: {len(test_data)} nuvens\n")

    # Scalar stats para MemBank v2
    mb_stats = smb.build_scalar_stats(train_normals)

    # NormFlow v2 — treina/carrega uma única vez nas nuvens normais
    import v2.norm_flow_v2 as _nf
    import os as _os
    if not _os.path.exists(_nf._MODEL_PATH):
        log.info("  [NormFlow] Treinando flow em nuvens normais...")
        _nf.build_flow(train_normals, DEVICE)
    else:
        log.info(f"  [NormFlow] Carregando modelo salvo de {_nf._MODEL_PATH}")
        _nf._load_flow(DEVICE)

    # ── Importar módulos ──────────────────────────────────────────────────────
    import importlib
    loaded = {}
    for name, module_path in MODELS.items():
        try:
            loaded[name] = importlib.import_module(module_path)
            log.info(f"  ✓ {name}")
        except Exception as e:
            log.error(f"  ✗ {name}: {e}")

    # ── Inferência por nuvem ──────────────────────────────────────────────────
    rows = []
    sep2 = '─' * 65

    for i, cloud in enumerate(test_data):
        fname  = cloud['filename']
        n_pts  = len(cloud['features'])
        gt_lbl = cloud.get('labels')
        sl     = make_scalar_labels(cloud['features'], gt_lbl)
        sl_pct = 100.0 * sl.mean()
        src    = 'GT' if gt_lbl is not None else 'Otsu'

        log.info(f"\n{sep2}")
        log.info(f"[{i+1:02d}/{len(test_data)}] {fname}  ({n_pts:,} pts)")
        log.info(f"  labels ({src}): {sl_pct:.1f}% marcado como crack")
        log.info(f"{sep2}")

        row = {'filename': fname, 'n_points': n_pts, 'otsu_crack_pct': round(sl_pct, 2)}

        for mod_name, mod in loaded.items():
            result = run_model(mod_name, mod, cloud, ts)
            for k, v in result.items():
                row[f'{mod_name}_{k}'] = v

        rows.append(row)

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS, f'resumo_{ts}.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # ── Tabela final ──────────────────────────────────────────────────────────
    print(f"\n{'='*100}")
    print(f"  {'Nuvem':<42} {'Otsu':>6}", end='')
    for name in loaded:
        print(f"  {name[:12]:>12}", end='')
    print()
    print(f"  {'─'*98}")

    for r in rows:
        print(f"  {r['filename']:<42} {r['otsu_crack_pct']:>5.1f}%", end='')
        for name in loaded:
            val = r.get(f'{name}_crack_pct', -1)
            s   = f"{val:.1f}%" if val >= 0 else ' ERRO'
            print(f"  {s:>12}", end='')
        print()

    print(f"{'='*100}")
    log.info(f"\nResultados: {RESULTS}/")
    log.info(f"CSV:        {csv_path}\n")


if __name__ == '__main__':
    main()
