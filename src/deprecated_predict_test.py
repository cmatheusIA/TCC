# DEPRECATED — inferência v1 com modelos legados; supersedido por src/v2/run_all.py.
"""
predict_test.py — Inferência em dados de teste sem rótulos

Aplica todos os modelos treinados às nuvens em data/test/ e salva PLYs
com as predições (vermelho = crack predito).

Modelos aplicados:
  ScalarMemBank — carrega encoder + memory_bank salvos (melhor run 18/05)
  ScalarGAT     — carrega model_full_*.pt treinado em todo o dataset
  ScalarMAE     — carrega model_full_*.pt treinado em todo o dataset
  PTv3-Binary   — carrega backbone PTv3 (frozen) + head_full_*.pt
  GMM-Scalar    — por nuvem, sem pesos (GMM bimodal no scalar_field)
  GMM-AE        — treina autoencoder por nuvem (per-cloud, sem supervisão)
  GMM-VAE       — treina GM-VAE por nuvem (per-cloud, sem supervisão)

Saída:
  results_predict_test/<modelo>/<nuvem>_pred.ply  — PLY colorido (crack = vermelho)
  results_predict_test/resumo_<ts>.csv            — scores por nuvem
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import csv, glob
from datetime import datetime

import numpy as np
import torch

from utils.config import BASE_PATH, DATA_TRAIN, setup_logging, NORMAL_CLASS
from utils.data import load_folder
from utils.visualization import save_crack_ply

import scalar_membank as smb

from gmm_ae    import fit_ae_gmm
from gmm_vae   import GMVAE, _train_gmvae, gmvae_crack_score
from gmm_scalar import fit_gmm, crack_score_from_gmm, otsu_score

log = setup_logging(f'{BASE_PATH}/logs_predict_test')

DATA_TEST = f'{BASE_PATH}/data/test'
OUT_DIR   = f'{BASE_PATH}/results_predict_test'
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Caminhos dos modelos ──────────────────────────────────────────────────────

MEMBANK_ENCODER = f'{BASE_PATH}/results_scalar_membank/encoder_18052026_145655.pt'
MEMBANK_MEMORY  = f'{BASE_PATH}/results_scalar_membank/memory_bank_18052026_145655.npy'


def _latest(pattern: str) -> str | None:
    """Retorna o arquivo mais recente que casa com o glob pattern, ou None."""
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


GAT_WEIGHTS  = _latest(f'{BASE_PATH}/results_scalar_gat/model_full_*.pt')
MAE_WEIGHTS  = _latest(f'{BASE_PATH}/results_scalar_mae/model_full_*.pt')
PTv3_HEAD    = _latest(f'{BASE_PATH}/results_ptv3_binary/head_full_*.pt')


# ─────────────────────────────────────────────────────────────────────────────
# Utilitários
# ─────────────────────────────────────────────────────────────────────────────

def p95_threshold(scores_list: list[np.ndarray]) -> float:
    """P95 dos scores de todas as nuvens normais — threshold conservador."""
    all_s = np.concatenate(scores_list)
    return float(np.percentile(all_s, 95))


def apply_threshold(score: np.ndarray, thr: float) -> np.ndarray:
    return (score >= thr).astype(np.int64)


def save_model_ply(cloud: dict, score: np.ndarray, preds: np.ndarray,
                   model_name: str, ts: str) -> str:
    model_dir = os.path.join(OUT_DIR, model_name)
    os.makedirs(model_dir, exist_ok=True)
    base = cloud['filename'].replace('.ply', '')
    out  = os.path.join(model_dir, f'{base}_pred_{ts}.ply')
    save_crack_ply(
        xyz         = cloud['features'][:, :3].astype(np.float32),
        rgb_orig    = cloud['features'][:, 3:6].astype(np.float32),
        pred_labels = preds,
        out_path    = out,
    )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# ScalarMemBank
# ─────────────────────────────────────────────────────────────────────────────

def load_membank(train_normals: list) -> tuple:
    log.info(f"  Carregando ScalarMemBank: {os.path.basename(MEMBANK_ENCODER)}")
    encoder = smb.PatchEncoder().to(DEVICE)
    encoder.load_state_dict(
        torch.load(MEMBANK_ENCODER, map_location=DEVICE, weights_only=True))
    encoder.eval()
    memory = np.load(MEMBANK_MEMORY)
    log.info(f"  Memory bank: {memory.shape[0]:,} protótipos × {memory.shape[1]}D")
    scalar_stats = smb.build_scalar_stats(train_normals)
    return encoder, memory, scalar_stats


def score_membank(encoder, memory, scalar_stats, cloud: dict) -> np.ndarray:
    r = smb.score_cloud(encoder, memory, cloud['features'], scalar_stats=scalar_stats)
    return r['score']


# ─────────────────────────────────────────────────────────────────────────────
# ScalarGAT
# ─────────────────────────────────────────────────────────────────────────────

def load_scalar_gat():
    if GAT_WEIGHTS is None:
        return None
    from scalar_gat import ScalarGATModel, _build_edge_index, K_GRAPH
    log.info(f"  Carregando ScalarGAT: {os.path.basename(GAT_WEIGHTS)}")
    model = ScalarGATModel().to(DEVICE)
    model.load_state_dict(torch.load(GAT_WEIGHTS, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


def score_gat(model, cloud: dict) -> np.ndarray:
    from scalar_gat import _build_edge_index, K_GRAPH
    feat_np = cloud['features']
    x   = torch.tensor(feat_np, dtype=torch.float32).to(DEVICE)
    sf  = x[:, 9:10]
    ei  = cloud.get('edge_index')
    if ei is None:
        ei = _build_edge_index(feat_np[:, :3], K_GRAPH).to(DEVICE)
    with torch.no_grad():
        logits = model(x, sf, edge_index=ei)
        probs  = torch.sigmoid(logits).cpu().numpy().ravel()
    return probs


# ─────────────────────────────────────────────────────────────────────────────
# ScalarMAE
# ─────────────────────────────────────────────────────────────────────────────

def load_scalar_mae():
    if MAE_WEIGHTS is None:
        return None
    from scalar_mae import ScalarMAEModel
    log.info(f"  Carregando ScalarMAE: {os.path.basename(MAE_WEIGHTS)}")
    model = ScalarMAEModel().to(DEVICE)
    model.load_state_dict(torch.load(MAE_WEIGHTS, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


def score_mae(model, cloud: dict) -> np.ndarray:
    x = torch.tensor(cloud['features'], dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        logits = model.segment(x).squeeze(-1)
        probs  = torch.sigmoid(logits).cpu().numpy()
    return probs


# ─────────────────────────────────────────────────────────────────────────────
# PTv3-Binary
# ─────────────────────────────────────────────────────────────────────────────

def load_ptv3():
    if PTv3_HEAD is None:
        return None, None
    from ptv3_binary import build_binary_model
    log.info(f"  Carregando PTv3-Binary head: {os.path.basename(PTv3_HEAD)}")
    teacher, head = build_binary_model()
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    head.load_state_dict(torch.load(PTv3_HEAD, map_location=DEVICE, weights_only=True))
    head.eval()
    return teacher, head


def score_ptv3(teacher, head, cloud: dict) -> np.ndarray:
    x = torch.tensor(cloud['features'], device=DEVICE)
    with torch.no_grad():
        feats  = teacher(x)
        logits = head(feats).squeeze(-1)
        probs  = torch.sigmoid(logits).cpu().numpy()
    return probs


# ─────────────────────────────────────────────────────────────────────────────
# GMM-Scalar
# ─────────────────────────────────────────────────────────────────────────────

def score_gmm_scalar(cloud: dict) -> np.ndarray:
    sf = cloud['features'][:, 9]
    try:
        gmm, lower_idx = fit_gmm(sf)
        vars_ = gmm.covariances_.ravel()
        if vars_.min() < 1e-6:
            raise ValueError("GMM colapsou")
        scores = crack_score_from_gmm(gmm, sf, lower_idx)
    except Exception:
        log.warning(f"    GMM-Scalar colapsou em {cloud['filename']} — usando Otsu fallback")
        scores = otsu_score(sf)
    return scores.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# GMM-AE
# ─────────────────────────────────────────────────────────────────────────────

def score_gmm_ae(cloud: dict) -> np.ndarray:
    feat = cloud['features']
    try:
        scores = fit_ae_gmm(feat, latent_dim=4, epochs=100)
    except Exception:
        log.warning(f"    GMM-AE colapsou em {cloud['filename']} — usando Otsu fallback")
        scores = otsu_score(feat[:, 9])
    return scores.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# GMM-VAE
# ─────────────────────────────────────────────────────────────────────────────

def score_gmm_vae(cloud: dict) -> np.ndarray:
    feat = cloud['features']
    try:
        q1  = np.percentile(feat, 25, axis=0)
        q3  = np.percentile(feat, 75, axis=0)
        iqr = (q3 - q1) + 1e-8
        feat_norm = ((feat - q1) / iqr).astype(np.float32)
        model = _train_gmvae(feat_norm, K=2, latent_dim=4, epochs=150)
        scores = gmvae_crack_score(model, feat_norm, scalar_col=9)
    except Exception:
        log.warning(f"    GMM-VAE falhou em {cloud['filename']} — usando Otsu fallback")
        scores = otsu_score(feat[:, 9])
    return scores.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline principal
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ts = datetime.now().strftime('%d%m%Y_%H%M%S')
    os.makedirs(OUT_DIR, exist_ok=True)

    sep = '═' * 60
    log.info(f"\n{sep}")
    log.info(f"  predict_test.py — Inferência cega em data/test/")
    log.info(f"  {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"  Device: {DEVICE}")
    log.info(f"{sep}\n")

    # ── Carregar dados ────────────────────────────────────────────────────────
    log.info("Carregando data/train/ (normais para calibração)...")
    train_data    = load_folder(DATA_TRAIN)
    train_normals = [d for d in train_data if not d['has_crack']]
    log.info(f"  {len(train_normals)} nuvens normais disponíveis")

    log.info("Carregando data/test/...")
    test_data = load_folder(DATA_TEST)
    log.info(f"  {len(test_data)} nuvens de teste\n")

    if not test_data:
        log.error(f"Nenhuma nuvem encontrada em {DATA_TEST}")
        return

    smb.apply_global_scalar_norm(train_data + test_data)
    train_normals = [d for d in train_data if not d['has_crack']]

    # ── Configurar modelos ────────────────────────────────────────────────────
    log.info("Configurando modelos...")

    mb_encoder, mb_memory, mb_stats = load_membank(train_normals)
    gat_model = load_scalar_gat()
    mae_model = load_scalar_mae()
    ptv3_teacher, ptv3_head = load_ptv3()

    # Thresholds P95 (calculados sobre nuvens normais do treino)
    log.info("  Calculando thresholds P95 nas normais...")

    mb_norm_scores = []
    for d in train_normals:
        r = smb.score_cloud(mb_encoder, mb_memory, d['features'], scalar_stats=mb_stats)
        mb_norm_scores.append(r['score'])
    mb_thr = p95_threshold(mb_norm_scores)
    log.info(f"  MemBank  threshold P95: {mb_thr:.4f}")

    if gat_model is not None:
        gat_norm_scores = [score_gat(gat_model, d) for d in train_normals]
        gat_thr = p95_threshold(gat_norm_scores)
        log.info(f"  ScalarGAT threshold P95: {gat_thr:.4f}")
    else:
        gat_thr = 0.5
        log.warning("  ScalarGAT: pesos não encontrados — modelo ausente")

    if mae_model is not None:
        mae_norm_scores = [score_mae(mae_model, d) for d in train_normals]
        mae_thr = p95_threshold(mae_norm_scores)
        log.info(f"  ScalarMAE threshold P95: {mae_thr:.4f}")
    else:
        mae_thr = 0.5
        log.warning("  ScalarMAE: pesos não encontrados — modelo ausente")

    if ptv3_teacher is not None:
        ptv3_norm_scores = [score_ptv3(ptv3_teacher, ptv3_head, d) for d in train_normals]
        ptv3_thr = p95_threshold(ptv3_norm_scores)
        log.info(f"  PTv3-Binary threshold P95: {ptv3_thr:.4f}")
    else:
        ptv3_thr = 0.5
        log.warning("  PTv3-Binary: pesos não encontrados — modelo ausente")

    gmm_thr = 0.5   # GMM-Scalar, GMM-AE, GMM-VAE: probabilidade direta

    # ── Inferência por nuvem ──────────────────────────────────────────────────
    sep2 = '─' * 60
    log.info(f"\n{sep2}")
    log.info(f"  Aplicando modelos a {len(test_data)} nuvens de teste")
    log.info(f"{sep2}\n")

    MODELS = ['ScalarMemBank', 'ScalarGAT', 'ScalarMAE', 'PTv3', 'GMM-Scalar', 'GMM-AE', 'GMM-VAE']

    rows = []
    for i, cloud in enumerate(test_data):
        fname = cloud['filename']
        n_pts = len(cloud['features'])
        log.info(f"[{i+1:02d}/{len(test_data)}] {fname}  ({n_pts:,} pts)")

        row = {'filename': fname, 'n_points': n_pts}

        # ScalarMemBank
        try:
            score_mb = score_membank(mb_encoder, mb_memory, mb_stats, cloud)
            preds_mb = apply_threshold(score_mb, mb_thr)
            path_mb  = save_model_ply(cloud, score_mb, preds_mb, 'ScalarMemBank', ts)
            pct      = 100 * preds_mb.mean()
            row['membank_crack_pct']  = round(pct, 2)
            row['membank_score_mean'] = round(float(score_mb.mean()), 4)
            row['membank_score_p95']  = round(float(np.percentile(score_mb, 95)), 4)
            log.info(f"  ScalarMemBank → {pct:.1f}% crack")
        except Exception as e:
            log.error(f"  ScalarMemBank falhou: {e}")
            row['membank_crack_pct'] = -1

        # ScalarGAT
        if gat_model is not None:
            try:
                score_sg = score_gat(gat_model, cloud)
                preds_sg = apply_threshold(score_sg, gat_thr)
                save_model_ply(cloud, score_sg, preds_sg, 'ScalarGAT', ts)
                pct = 100 * preds_sg.mean()
                row['gat_crack_pct']  = round(pct, 2)
                row['gat_score_mean'] = round(float(score_sg.mean()), 4)
                log.info(f"  ScalarGAT     → {pct:.1f}% crack")
            except Exception as e:
                log.error(f"  ScalarGAT falhou: {e}")
                row['gat_crack_pct'] = -1
        else:
            row['gat_crack_pct'] = -2   # sem modelo

        # ScalarMAE
        if mae_model is not None:
            try:
                score_sm = score_mae(mae_model, cloud)
                preds_sm = apply_threshold(score_sm, mae_thr)
                save_model_ply(cloud, score_sm, preds_sm, 'ScalarMAE', ts)
                pct = 100 * preds_sm.mean()
                row['mae_crack_pct']  = round(pct, 2)
                row['mae_score_mean'] = round(float(score_sm.mean()), 4)
                log.info(f"  ScalarMAE     → {pct:.1f}% crack")
            except Exception as e:
                log.error(f"  ScalarMAE falhou: {e}")
                row['mae_crack_pct'] = -1
        else:
            row['mae_crack_pct'] = -2

        # PTv3-Binary
        if ptv3_teacher is not None:
            try:
                score_pv = score_ptv3(ptv3_teacher, ptv3_head, cloud)
                preds_pv = apply_threshold(score_pv, ptv3_thr)
                save_model_ply(cloud, score_pv, preds_pv, 'PTv3', ts)
                pct = 100 * preds_pv.mean()
                row['ptv3_crack_pct']  = round(pct, 2)
                row['ptv3_score_mean'] = round(float(score_pv.mean()), 4)
                log.info(f"  PTv3-Binary   → {pct:.1f}% crack")
            except Exception as e:
                log.error(f"  PTv3-Binary falhou: {e}")
                row['ptv3_crack_pct'] = -1
        else:
            row['ptv3_crack_pct'] = -2

        # GMM-Scalar
        try:
            score_gs = score_gmm_scalar(cloud)
            preds_gs = apply_threshold(score_gs, gmm_thr)
            save_model_ply(cloud, score_gs, preds_gs, 'GMM-Scalar', ts)
            pct = 100 * preds_gs.mean()
            row['gmmscalar_crack_pct']  = round(pct, 2)
            row['gmmscalar_score_mean'] = round(float(score_gs.mean()), 4)
            log.info(f"  GMM-Scalar    → {pct:.1f}% crack")
        except Exception as e:
            log.error(f"  GMM-Scalar falhou: {e}")
            row['gmmscalar_crack_pct'] = -1

        # GMM-AE
        try:
            score_ae = score_gmm_ae(cloud)
            preds_ae = apply_threshold(score_ae, gmm_thr)
            save_model_ply(cloud, score_ae, preds_ae, 'GMM-AE', ts)
            pct = 100 * preds_ae.mean()
            row['gmmae_crack_pct']  = round(pct, 2)
            row['gmmae_score_mean'] = round(float(score_ae.mean()), 4)
            log.info(f"  GMM-AE        → {pct:.1f}% crack")
        except Exception as e:
            log.error(f"  GMM-AE falhou: {e}")
            row['gmmae_crack_pct'] = -1

        # GMM-VAE
        try:
            score_vae = score_gmm_vae(cloud)
            preds_vae = apply_threshold(score_vae, gmm_thr)
            save_model_ply(cloud, score_vae, preds_vae, 'GMM-VAE', ts)
            pct = 100 * preds_vae.mean()
            row['gmmvae_crack_pct']  = round(pct, 2)
            row['gmmvae_score_mean'] = round(float(score_vae.mean()), 4)
            log.info(f"  GMM-VAE       → {pct:.1f}% crack")
        except Exception as e:
            log.error(f"  GMM-VAE falhou: {e}")
            row['gmmvae_crack_pct'] = -1

        log.info("")
        rows.append(row)

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path = os.path.join(OUT_DIR, f'resumo_{ts}.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    log.info(f"\n{sep}")
    log.info(f"  Predições salvas em: {OUT_DIR}/")
    log.info(f"  CSV de resumo:       {csv_path}")
    log.info(f"{sep}\n")

    # ── Tabela final ──────────────────────────────────────────────────────────
    col_w = 40
    print(f"\n{'='*90}")
    print(f"  {'Nuvem':<{col_w}} {'MemBank':>8} {'GAT':>8} {'MAE':>8} {'PTv3':>8} {'GMMSc':>8} {'GMM-AE':>8} {'GMM-VAE':>8}")
    print(f"  {'─'*88}")

    def fmt(val):
        if val == -2: return '   N/A'
        if val < 0:   return '  ERRO'
        return f'{val:.1f}%'

    for r in rows:
        print(
            f"  {r['filename']:<{col_w}}"
            f" {fmt(r.get('membank_crack_pct', -1)):>8}"
            f" {fmt(r.get('gat_crack_pct', -2)):>8}"
            f" {fmt(r.get('mae_crack_pct', -2)):>8}"
            f" {fmt(r.get('ptv3_crack_pct', -2)):>8}"
            f" {fmt(r.get('gmmscalar_crack_pct', -1)):>8}"
            f" {fmt(r.get('gmmae_crack_pct', -1)):>8}"
            f" {fmt(r.get('gmmvae_crack_pct', -1)):>8}"
        )
    print(f"{'='*90}\n")


if __name__ == '__main__':
    main()
