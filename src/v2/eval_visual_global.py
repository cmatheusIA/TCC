"""
eval_visual_global.py — Geração de PLYs visuais com modelos treinados globalmente.

Protocolo (visualização, não métricas):
  - Treina cada modelo uma única vez em TODOS os dados de treino concatenados
    (22 normais + 32 avaria com GT labels).
  - Salva os pesos em results_v2/weights_global/<modelo>.pt após o treino.
  - Gera PLYs coloridos para cada nuvem de avaria (crack=vermelho):
      _pred.ply  — predições do modelo
      _pred_gt.ply — ground-truth
      _cmp.ply   — 4 cores: TP=verde FP=vermelho FN=azul TN=cinza
  - Gera PLYs para nuvens de teste (apenas _pred.ply, sem GT).
  - Ao final, apaga todos os pesos salvos.

Saída: results_v2/eval_visual_global/<Modelo>/
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import csv, importlib, time, shutil
from datetime import datetime

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, precision_score, recall_score)

from utils.config import BASE_PATH, DATA_TRAIN, setup_logging
from utils.data import load_folder
from utils.visualization import save_crack_ply
from v2.adaptive_threshold import strategy_prevalence, compute_otsu_pct
import scalar_membank as smb

DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS   = 200
RESULTS  = f'{BASE_PATH}/results_v2/eval_visual_global'
WEIGHTS  = f'{BASE_PATH}/results_v2/weights_global'
DATA_TEST = f'{BASE_PATH}/data/test'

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


# ── Utilitários ───────────────────────────────────────────────────────────────

def _rgb(features):
    return np.clip(features[:, 3:6], 0.0, 1.0)


def _save_cmp_ply(xyz, gt, preds, out_path):
    """TP=verde, FP=vermelho, FN=azul, TN=cinza."""
    N  = len(xyz)
    tp = (preds == 1) & (gt == 1)
    fp = (preds == 1) & (gt == 0)
    fn = (preds == 0) & (gt == 1)

    colors = np.full((N, 3), 160, dtype=np.uint8)
    colors[tp] = [0, 200, 0]
    colors[fp] = [255, 50, 50]
    colors[fn] = [50, 100, 255]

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


def _save_weights(mod_name, model_obj):
    """Salva pesos do modelo em WEIGHTS/<mod_name>.pt (best-effort)."""
    os.makedirs(WEIGHTS, exist_ok=True)
    path = os.path.join(WEIGHTS, f'{mod_name}.pt')
    try:
        if isinstance(model_obj, tuple):
            # (model, scaler) ou (model, mu, std) etc.
            first = model_obj[0]
            if hasattr(first, 'state_dict'):
                torch.save(first.state_dict(), path)
        elif hasattr(model_obj, 'state_dict'):
            torch.save(model_obj.state_dict(), path)
        else:
            # fallback: pickle via torch.save
            torch.save(model_obj, path)
        print(f"    [pesos] Salvo em {path}")
    except Exception as e:
        print(f"    [pesos] Não foi possível salvar {mod_name}: {e}")


def delete_weights():
    """Apaga a pasta de pesos — chamar manualmente quando desejar liberar espaço."""
    if os.path.isdir(WEIGHTS):
        shutil.rmtree(WEIGHTS)
        print(f"  [pesos] Pasta {WEIGHTS} apagada.")


# ── Treino global (todos os dados) ───────────────────────────────────────────

def train_all_models(loaded, all_data):
    """Treina cada modelo globalmente em all_data (sem exclusão LOCO)."""
    models_trained = {}
    sep = '─' * 70
    print(f"\n{sep}")
    print(f"  TREINAMENTO GLOBAL — todos os dados concatenados")
    print(f"  {len(all_data)} nuvens  |  {EPOCHS} épocas  |  Device: {DEVICE}")
    print(f"{sep}\n")

    for mod_name, mod in loaded.items():
        print(f"  [{mod_name}] Treinando...")
        t0 = time.time()
        try:
            model_obj = mod.train_global(all_data, DEVICE, epochs=EPOCHS)
            elapsed = time.time() - t0
            print(f"  [{mod_name}] Concluído em {elapsed:.0f}s")
            _save_weights(mod_name, model_obj)
            models_trained[mod_name] = (mod, model_obj)
        except Exception as e:
            print(f"  [{mod_name}] ERRO no treino: {e}")

    return models_trained


# ── Geração de PLYs — avaria (com GT) ────────────────────────────────────────

def run_crack_clouds(models_trained, crack_clouds, log):
    """Gera PLYs de predição para avarias e retorna dict de métricas acumuladas."""
    sep = '─' * 90
    print(f"\n{'='*90}")
    print(f"  AVARIAS — Predições + GT (crack=vermelho)")
    print(f"{'='*90}")

    # acumuladores: mod_name → lista de dicts com métricas por nuvem
    accum = {m: [] for m in models_trained}

    for i, cloud in enumerate(crack_clouds):
        fname    = cloud['filename']
        feat     = cloud['features']
        gt       = (cloud['labels'] > 0).astype(np.int32)
        xyz      = feat[:, :3]
        rgb      = _rgb(feat)
        gt_pct   = gt.mean() * 100
        otsu_pct = compute_otsu_pct(feat) * 100
        base     = fname.replace('.ply', '')

        msg = (f"\n[{i+1:02d}/{len(crack_clouds)}] {fname}"
               f"  GT={gt_pct:.1f}%  Otsu={otsu_pct:.1f}%")
        print(sep)
        print(msg)
        log.info(msg)
        header = (f"  {'Modelo':<24} {'Prec':>6} {'Rec':>6} {'F1':>6}"
                  f" {'AUROC':>7} {'AP':>7} {'Pred%':>7} {'t(s)':>5}")
        print(header)
        print(f"  {'─'*75}")

        for mod_name, (mod, model_obj) in models_trained.items():
            out_dir = os.path.join(RESULTS, mod_name)
            t0 = time.time()
            try:
                scores = mod.score_global(model_obj, feat, DEVICE)
                scores = np.nan_to_num(scores, nan=0.5, posinf=1.0, neginf=0.0)
                preds, thr, _ = strategy_prevalence(scores, feat)
                elapsed = time.time() - t0
                m = _metrics(gt, preds, scores)

                # PLY predições + GT
                pred_path = os.path.join(out_dir, f'{base}_pred.ply')
                save_crack_ply(xyz, rgb, preds, pred_path, gt_labels=gt)

                # PLY comparação 4 cores
                cmp_path = os.path.join(out_dir, f'{base}_cmp.ply')
                _save_cmp_ply(xyz, gt, preds, cmp_path)

                pred_pct = preds.mean() * 100
                prec_s   = f"{m['precision']:.3f}" if not np.isnan(m['precision']) else "  NaN"
                rec_s    = f"{m['recall']:.3f}"    if not np.isnan(m['recall'])    else "  NaN"
                f1_s     = f"{m['f1']:.3f}"        if not np.isnan(m['f1'])        else "  NaN"
                auroc_s  = f"{m['auroc']:.3f}"     if not np.isnan(m['auroc'])     else "   NaN"
                ap_s     = f"{m['ap']:.3f}"        if not np.isnan(m['ap'])        else "   NaN"

                line = (f"  {mod_name:<24} {prec_s:>6} {rec_s:>6} {f1_s:>6}"
                        f" {auroc_s:>7} {ap_s:>7} {pred_pct:>6.1f}% {elapsed:>5.1f}")
                print(line)
                log.info(line)

                accum[mod_name].append({
                    'filename' : fname,
                    'precision': m['precision'],
                    'recall'   : m['recall'],
                    'f1'       : m['f1'],
                    'auroc'    : m['auroc'],
                    'ap'       : m['ap'],
                    'pred_pct' : pred_pct,
                    'elapsed'  : elapsed,
                })

            except Exception as e:
                msg_err = f"  {mod_name:<24} ERRO: {e}"
                print(msg_err)
                log.error(msg_err)

    return accum


def save_results_csv(accum, ts):
    """
    Salva dois CSVs em RESULTS/:
      - eval_visual_global_<ts>.csv       — métricas por nuvem × modelo
      - eval_visual_global_<ts>_resumo.csv — médias por modelo
    """
    os.makedirs(RESULTS, exist_ok=True)

    # ── CSV por nuvem ─────────────────────────────────────────────────────────
    model_names = list(accum.keys())

    # recolhe todos os filenames em ordem
    all_fnames = []
    for rows in accum.values():
        for r in rows:
            if r['filename'] not in all_fnames:
                all_fnames.append(r['filename'])

    # índice rápido: mod_name → {filename: row}
    idx = {m: {r['filename']: r for r in rows} for m, rows in accum.items()}

    per_cloud_path = os.path.join(RESULTS, f'eval_visual_global_{ts}.csv')
    fieldnames = ['filename']
    for m in model_names:
        fieldnames += [f'{m}_auroc', f'{m}_ap', f'{m}_f1',
                       f'{m}_precision', f'{m}_recall', f'{m}_pred_pct', f'{m}_t']

    with open(per_cloud_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for fname in all_fnames:
            row = {'filename': fname}
            for m in model_names:
                r = idx[m].get(fname, {})
                row[f'{m}_auroc']     = round(r.get('auroc',     float('nan')), 4)
                row[f'{m}_ap']        = round(r.get('ap',        float('nan')), 4)
                row[f'{m}_f1']        = round(r.get('f1',        float('nan')), 4)
                row[f'{m}_precision'] = round(r.get('precision', float('nan')), 4)
                row[f'{m}_recall']    = round(r.get('recall',    float('nan')), 4)
                row[f'{m}_pred_pct']  = round(r.get('pred_pct',  float('nan')), 2)
                row[f'{m}_t']         = round(r.get('elapsed',   float('nan')), 1)
            w.writerow(row)

    # ── CSV resumo (médias) ───────────────────────────────────────────────────
    resumo_path = os.path.join(RESULTS, f'eval_visual_global_{ts}_resumo.csv')
    with open(resumo_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['modelo', 'auroc', 'ap', 'f1',
                                          'precision', 'recall', 'n'])
        w.writeheader()
        for m, rows in accum.items():
            def _mean(key):
                vals = [r[key] for r in rows if not np.isnan(r[key])]
                return round(float(np.mean(vals)), 4) if vals else float('nan')
            n = sum(1 for r in rows if not np.isnan(r['auroc']))
            w.writerow({'modelo': m, 'auroc': _mean('auroc'), 'ap': _mean('ap'),
                        'f1': _mean('f1'), 'precision': _mean('precision'),
                        'recall': _mean('recall'), 'n': n})

    return per_cloud_path, resumo_path


def print_summary(accum, log, ts):
    """Imprime, loga e salva em CSV a tabela resumo de médias por modelo."""
    sep = '=' * 80
    n_clouds = len(next(iter(accum.values())))
    header = (f"\n{sep}\n"
              f"  MÉDIAS GLOBAIS — {n_clouds} nuvens de avaria\n{sep}\n"
              f"  {'Modelo':<24} {'AUROC':>8} {'AP':>8} {'F1':>8} {'Prec':>8} {'Rec':>8}  {'N':>3}\n"
              f"  {'─'*72}")
    print(header)
    log.info(header)

    for mod_name, rows in accum.items():
        if not rows:
            continue
        auroc_v = [r['auroc'] for r in rows if not np.isnan(r['auroc'])]
        ap_v    = [r['ap']    for r in rows if not np.isnan(r['ap'])]
        f1_v    = [r['f1']    for r in rows if not np.isnan(r['f1'])]
        prec_v  = [r['precision'] for r in rows if not np.isnan(r['precision'])]
        rec_v   = [r['recall']    for r in rows if not np.isnan(r['recall'])]

        ma  = f"{np.mean(auroc_v):.4f}" if auroc_v else "     NaN"
        mp_ = f"{np.mean(ap_v):.4f}"    if ap_v    else "     NaN"
        mf  = f"{np.mean(f1_v):.4f}"    if f1_v    else "     NaN"
        mpr = f"{np.mean(prec_v):.4f}"  if prec_v  else "     NaN"
        mr  = f"{np.mean(rec_v):.4f}"   if rec_v   else "     NaN"
        n   = len(auroc_v)

        line = f"  {mod_name:<24} {ma:>8} {mp_:>8} {mf:>8} {mpr:>8} {mr:>8}  {n:>3}"
        print(line)
        log.info(line)

    per_cloud_path, resumo_path = save_results_csv(accum, ts)
    footer = (f"{'─'*80}\n"
              f"  CSV por nuvem : {per_cloud_path}\n"
              f"  CSV resumo    : {resumo_path}\n"
              f"{sep}\n")
    print(footer)
    log.info(footer)


# ── Geração de PLYs — teste (sem GT) ─────────────────────────────────────────

def run_test_clouds(models_trained, test_clouds):
    sep = '─' * 70
    print(f"\n\n{'='*90}")
    print(f"  TESTE — Predições (sem ground truth)")
    print(f"{'='*90}")

    for i, cloud in enumerate(test_clouds):
        fname    = cloud['filename']
        feat     = cloud['features']
        xyz      = feat[:, :3]
        rgb      = _rgb(feat)
        otsu_pct = compute_otsu_pct(feat) * 100
        base     = fname.replace('.ply', '')

        print(f"\n{sep}")
        print(f"[{i+1:02d}/{len(test_clouds)}] {fname}  Otsu={otsu_pct:.1f}%")
        print(f"  {'Modelo':<24} {'Pred%':>7} {'Thr':>7} {'t(s)':>5}")
        print(f"  {'─'*45}")

        for mod_name, (mod, model_obj) in models_trained.items():
            out_dir = os.path.join(RESULTS, mod_name, 'test')
            t0 = time.time()
            try:
                scores = mod.score_global(model_obj, feat, DEVICE)
                scores = np.nan_to_num(scores, nan=0.5, posinf=1.0, neginf=0.0)
                preds, thr, _ = strategy_prevalence(scores, feat)
                elapsed = time.time() - t0

                pred_path = os.path.join(out_dir, f'{base}_pred.ply')
                save_crack_ply(xyz, rgb, preds, pred_path)

                pred_pct = preds.mean() * 100
                print(f"  {mod_name:<24} {pred_pct:>6.1f}% {thr:>7.3f} {elapsed:>5.1f}")

            except Exception as e:
                print(f"  {mod_name:<24} ERRO: {e}")

    print(f"\n{'='*90}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ts = datetime.now().strftime('%d%m%Y_%H%M%S')
    log = setup_logging(f'{BASE_PATH}/logs_v2')
    os.makedirs(RESULTS, exist_ok=True)

    print(f"\n{'='*90}")
    print(f"  eval_visual_global — {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Device: {DEVICE}  |  Epochs: {EPOCHS}  |  Threshold: prevalence birregime")
    print(f"  Saída:  {RESULTS}/")
    print(f"{'='*90}\n")

    # Carregar dados
    train_data = load_folder(DATA_TRAIN)
    test_data  = load_folder(DATA_TEST)
    smb.apply_global_scalar_norm(train_data + test_data)

    crack_clouds  = [d for d in train_data if d['has_crack']]
    normal_clouds = [d for d in train_data if not d['has_crack']]
    print(f"Avaria: {len(crack_clouds)}  |  Normais: {len(normal_clouds)}  |  Teste: {len(test_data)}\n")

    # Importar módulos
    loaded = {}
    for name, path in MODELS.items():
        try:
            loaded[name] = importlib.import_module(path)
            print(f"  ✓ {name}")
        except Exception as e:
            print(f"  ✗ {name}: {e}")
    print()

    # Treinar todos globalmente (uma única vez em todos os dados)
    models_trained = train_all_models(loaded, train_data)

    # Gerar PLYs + coletar métricas
    accum = run_crack_clouds(models_trained, crack_clouds, log)
    run_test_clouds(models_trained, test_data)

    # Tabela resumo de médias + salvar CSVs
    print_summary(accum, log, ts)

    msg_fim = (f"PLYs salvos em: {RESULTS}/\n"
               f"  Legenda _cmp.ply: verde=TP  vermelho=FP  azul=FN  cinza=TN\n"
               f"  Pesos em: {WEIGHTS}/  (apagar manualmente com delete_weights())")
    print(msg_fim)
    log.info(msg_fim)


if __name__ == '__main__':
    main()
