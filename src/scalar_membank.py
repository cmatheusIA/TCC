# ============================================================================
# ScalarMemBank — Memory Bank com Encoder Contrastivo
# ============================================================================
# Detecção não supervisionada de rachaduras em nuvens de pontos.
#
# Fase 0 — Normalização global do scalar_field (P1-P99 das normais).
#
# Fase 1 — Pré-treino contrastivo (apenas nuvens normais):
#   NT-Xent (SimCLR) em pares de tokens multi-escala com augmentação.
#   Encoder: 75D → 256 → 128 → 32D (L2-normalizado)
#
# Fase 2 — Construção do memory bank:
#   Embeddings de todos os patches normais → protótipos.
#
# Fase 3 — Scoring:
#   Patch de teste → encoder → distância k-NN ao memory bank → score.
#
# Fase 4 — XAI:
#   Atribuição por gradiente, PCA do espaço latente, correlação de features,
#   ablation study por grupo de features.
#
# Referências:
#   PatchCore (Roth et al., CVPR 2022)   — paradigma memory bank
#   SimCLR   (Chen et al., ICML 2020)    — NT-Xent loss
#   PointCore (Jiang et al., 2024)       — adaptação 3D
#   BTF      (Horwitz & Hoshen, 2023)    — 3D anomaly detection benchmark
# ============================================================================
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import csv, time, argparse
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    jaccard_score, precision_recall_curve,
)

from utils.config import (
    BASE_PATH, DATA_TRAIN, DATA_TRAIN_ABNT, setup_logging, INPUT_DIM, NORMAL_CLASS,
)
from utils.data import load_folder
from utils.augmentation import augment_cloud
from utils.visualization import save_crack_ply, plot_loco_metrics

log = setup_logging(f'{BASE_PATH}/logs_scalar_membank')

RESULTS_DIR = f'{BASE_PATH}/results_scalar_membank'
PLY_DIR     = f'{RESULTS_DIR}/ply'
VIS_DIR     = f'{RESULTS_DIR}/vis'
XAI_DIR     = f'{RESULTS_DIR}/xai'
_VIS_KEYS   = {'xyz', 'rgb_orig', 'pred_labels', 'gt_labels', 'score',
               'score_mem', 'score_scalar', 'score_raw',
               'tokens', 'centers', 'score_patch', 'nn_idx'}
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Hiperparâmetros ───────────────────────────────────────────────────────────
M_PATCHES      = 64
K_PATCH_LOCAL  = 32    # vizinhança local  — captura textura da superfície
K_PATCH_GLOBAL = 96    # vizinhança global — captura contexto regional (elongação, conectividade)
TOKEN_DIM      = INPUT_DIM * 4 + 3   # mean_local+std_local+mean_global+std_global+xyz = 75
D_HIDDEN       = 256
D_LATENT       = 32
TEMPERATURE    = 0.07
EPOCHS         = 100
LR             = 3e-4
BATCH_SIZE     = 512
PATIENCE       = 20
M_AUG          = 6
K_NN           = 1

# ── Índices do scalar_field no token de 75D ───────────────────────────────────
# Estrutura do token:
#   cols  0-17 : mean_local  (18D) — média da vizinhança local  (k=32)
#   cols 18-35 : std_local   (18D) — desvio padrão local
#   cols 36-53 : mean_global (18D) — média da vizinhança global (k=96)
#   cols 54-71 : std_global  (18D) — desvio padrão global
#   cols 72-74 : center_xyz  (3D)
_SF_IN_MEAN     = [9, 16, 17]                            # scalar, z_score, grad_mag no bloco mean_local
_SF_IN_STD      = [18 + i for i in _SF_IN_MEAN]          # mesmas posições no bloco std_local
_SF_IN_MEAN_G   = [36 + i for i in _SF_IN_MEAN]          # bloco mean_global
_SF_IN_STD_G    = [54 + i for i in _SF_IN_MEAN]          # bloco std_global
SCALAR_DIMS     = _SF_IN_MEAN + _SF_IN_STD + _SF_IN_MEAN_G + _SF_IN_STD_G
_ALL_LOCAL      = list(range(36))
_ALL_GLOBAL     = list(range(36, 72))
NON_SC_DIMS     = [i for i in _ALL_LOCAL + _ALL_GLOBAL if i not in SCALAR_DIMS]

# Índices no feature vector (18D) para score Mahalanobis direto ponto-a-ponto
SCALAR_FEAT_DIMS = [9, 16, 17]

# BLEND_ALPHA: peso do score de memória.
# Com normalização global do scalar, o componente Mahalanobis (1-ALPHA) fica mais forte.
BLEND_ALPHA = 0.3   # 30% membank + 70% scalar Mahalanobis

# ── Nomes e grupos das features do token (75D) ────────────────────────────────
TOKEN_FEATURE_NAMES = (
    # bloco mean_local (0-17)
    ['ml_x','ml_y','ml_z',
     'ml_r','ml_g','ml_b',
     'ml_nx','ml_ny','ml_nz',
     'ml_scalar_field',                    # col 9  ← chave
     'ml_curvature','ml_density',
     'ml_variance','ml_surf_var',
     'ml_luminance','ml_saturation',
     'ml_zscore',                          # col 16 ← chave
     'ml_grad_mag'] +                      # col 17 ← chave
    # bloco std_local (18-35)
    ['sl_x','sl_y','sl_z',
     'sl_r','sl_g','sl_b',
     'sl_nx','sl_ny','sl_nz',
     'sl_scalar_field',                    # col 27 ← chave
     'sl_curvature','sl_density',
     'sl_variance','sl_surf_var',
     'sl_luminance','sl_saturation',
     'sl_zscore',                          # col 34 ← chave
     'sl_grad_mag'] +                      # col 35 ← chave
    # bloco mean_global (36-53)
    ['mg_x','mg_y','mg_z',
     'mg_r','mg_g','mg_b',
     'mg_nx','mg_ny','mg_nz',
     'mg_scalar_field',                    # col 45 ← chave
     'mg_curvature','mg_density',
     'mg_variance','mg_surf_var',
     'mg_luminance','mg_saturation',
     'mg_zscore',                          # col 52 ← chave
     'mg_grad_mag'] +                      # col 53 ← chave
    # bloco std_global (54-71)
    ['sg_x','sg_y','sg_z',
     'sg_r','sg_g','sg_b',
     'sg_nx','sg_ny','sg_nz',
     'sg_scalar_field',                    # col 63 ← chave
     'sg_curvature','sg_density',
     'sg_variance','sg_surf_var',
     'sg_luminance','sg_saturation',
     'sg_zscore',                          # col 70 ← chave
     'sg_grad_mag'] +                      # col 71 ← chave
    # centro xyz (72-74)
    ['ctr_x','ctr_y','ctr_z']
)

# Grupos de features para ablation study e gráficos agrupados
FEATURE_GROUPS = {
    'XYZ'              : [0,1,2,  18,19,20, 36,37,38, 54,55,56],
    'RGB'              : [3,4,5,  21,22,23, 39,40,41, 57,58,59],
    'Normais'          : [6,7,8,  24,25,26, 42,43,44, 60,61,62],
    'Scalar Field'     : [9, 27, 45, 63],
    'Geométrico'       : (list(range(10,16)) + list(range(28,34)) +
                          list(range(46,52)) + list(range(64,70))),
    'Z-score / GradMag': [16,17, 34,35, 52,53, 70,71],
    'Centro XYZ'       : [72, 73, 74],
}
# Grupos "físicos" do scalar (para destaque nos gráficos)
SCALAR_GROUPS = {'Scalar Field', 'Z-score / GradMag'}


# ─────────────────────────────────────────────────────────────────────────────
# Extração de patches
# ─────────────────────────────────────────────────────────────────────────────

def _fps(xyz: np.ndarray, M: int, seed: int | None = None) -> np.ndarray:
    """Greedy Farthest Point Sampling. Retorna (min(M,N), 3)."""
    N = len(xyz)
    M = min(M, N)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(N))]
    dists = np.full(N, np.inf, dtype=np.float32)
    for _ in range(M - 1):
        d = np.sum((xyz - xyz[chosen[-1]]) ** 2, axis=1).astype(np.float32)
        dists = np.minimum(dists, d)
        chosen.append(int(np.argmax(dists)))
    return xyz[chosen]


def build_patch_tokens(
    features: np.ndarray,
    M: int = M_PATCHES,
    k_local: int = K_PATCH_LOCAL,
    k_global: int = K_PATCH_GLOBAL,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Multi-scale patch tokens: vizinhança local (k=32) + global (k=96).
    Token = [mean_local(18), std_local(18), mean_global(18), std_global(18), xyz_centro(3)] = 75D.
    Retorna (tokens [M, TOKEN_DIM], centers [M, 3]).
    """
    xyz      = features[:, :3]
    centers  = _fps(xyz, M, seed=seed)
    tree     = cKDTree(xyz)
    k_l      = min(k_local,  len(xyz))
    k_g      = min(k_global, len(xyz))
    _, idx_l = tree.query(centers, k=k_l, workers=-1)
    _, idx_g = tree.query(centers, k=k_g, workers=-1)
    p_l      = features[idx_l]   # (M, k_l, 18)
    p_g      = features[idx_g]   # (M, k_g, 18)
    tokens   = np.concatenate([
        p_l.mean(axis=1), p_l.std(axis=1) + 1e-8,
        p_g.mean(axis=1), p_g.std(axis=1) + 1e-8,
        centers,
    ], axis=1).astype(np.float32)
    return tokens, centers


# ─────────────────────────────────────────────────────────────────────────────
# Augmentação de tokens
# ─────────────────────────────────────────────────────────────────────────────

def augment_tokens(tokens: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Cria visão augmentada dos tokens para aprendizado contrastivo.
    - xyz centro: jitter N(0, 0.01)
    - features geométricas: ruído N(0, 0.005) + dropout 10%
    - dims scalar: ruído mínimo N(0, 0.001) — preserva sinal físico
    """
    t = tokens.copy()
    N = len(t)
    t[:, -3:]         += rng.normal(0, 0.01,  (N, 3)            ).astype(np.float32)
    t[:, NON_SC_DIMS]  += rng.normal(0, 0.005, (N, len(NON_SC_DIMS))).astype(np.float32)
    t[:, SCALAR_DIMS]  += rng.normal(0, 0.001, (N, len(SCALAR_DIMS)) ).astype(np.float32)
    drop = rng.random((N, len(NON_SC_DIMS))) < 0.10
    t[:, NON_SC_DIMS] *= (1.0 - drop.astype(np.float32))
    return t


# ─────────────────────────────────────────────────────────────────────────────
# Coleta de tokens com augmentação em nível de nuvem
# ─────────────────────────────────────────────────────────────────────────────

def collect_tokens(normals: list, m_aug: int = M_AUG) -> np.ndarray:
    """
    Extrai tokens de todos os patches normais com augmentação no nível de nuvem.
    Retorna (N_total, TOKEN_DIM) = len(normals) × m_aug × M_PATCHES.
    """
    rng = np.random.default_rng()
    all_tokens = []
    for d in normals:
        feats = d['features']
        for aug_i in range(m_aug):
            if aug_i == 0:
                f = feats
            else:
                f, _ = augment_cloud(feats, rng=rng, jitter_std=0.005,
                                     scale_range=(0.9, 1.1), dropout_max=0.15,
                                     feat_jitter_sf=0.0)
                if len(f) < K_PATCH_GLOBAL + 1:
                    f = feats
            tokens, _ = build_patch_tokens(f, M_PATCHES, K_PATCH_LOCAL, K_PATCH_GLOBAL)
            all_tokens.append(tokens)
    return np.concatenate(all_tokens, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Encoder
# ─────────────────────────────────────────────────────────────────────────────

class PatchEncoder(nn.Module):
    """
    MLP encoder: TOKEN_DIM → D_LATENT (L2-normalizado na esfera unitária).

    Arquitetura: 39 → 128 → 64 → 32 com BN + ELU + Dropout.
    Treinado com NT-Xent; os embeddings normalizados permitem usar produto
    interno como medida de similaridade coseno no memory bank.
    """
    def __init__(self, input_dim: int = TOKEN_DIM,
                 d_hidden: int = D_HIDDEN, d_latent: int = D_LATENT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, d_hidden),
            nn.BatchNorm1d(d_hidden),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.BatchNorm1d(d_hidden // 2),
            nn.ELU(),
            nn.Linear(d_hidden // 2, d_latent),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# NT-Xent Loss (SimCLR)
# ─────────────────────────────────────────────────────────────────────────────

def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor,
                 temperature: float = TEMPERATURE) -> torch.Tensor:
    """
    NT-Xent: Normalized Temperature-scaled Cross Entropy.
    Par positivo: (z1[i], z2[i]). Todos outros pares = negativos.
    Chen et al., ICML 2020 — Eq. 1.
    """
    B   = z1.size(0)
    z   = torch.cat([z1, z2], dim=0)
    sim = torch.mm(z, z.T) / temperature
    sim.masked_fill_(torch.eye(2 * B, dtype=torch.bool, device=z.device), -1e9)
    labels = torch.cat([torch.arange(B, 2*B, device=z.device),
                        torch.arange(0, B,   device=z.device)])
    return F.cross_entropy(sim, labels)


# ─────────────────────────────────────────────────────────────────────────────
# Treino do encoder (Fase 1)
# ─────────────────────────────────────────────────────────────────────────────

def train_encoder(normals: list) -> PatchEncoder:
    """
    Fase 1: Pré-treino contrastivo NT-Xent em patches de nuvens normais.
    Cada época usa dois pares de augmentação independentes por token.
    """
    sep = '─' * 56
    log.info(f"\n{sep}")
    log.info(f"  FASE 1 — Encoder Contrastivo (NT-Xent / SimCLR)")
    log.info(f"{sep}")
    log.info(f"  Nuvens normais    : {len(normals)}")
    log.info(f"  Augmentações/nuvem: {M_AUG}")
    log.info(f"  Patches/nuvem     : {M_PATCHES}  "
             f"(k_local={K_PATCH_LOCAL}, k_global={K_PATCH_GLOBAL})")

    all_tokens = collect_tokens(normals, m_aug=M_AUG)
    N = len(all_tokens)
    log.info(f"  Tokens totais     : {N:,}  ({N // max(M_PATCHES,1)} amostras efetivas)")
    log.info(f"  Dimensão do token : {TOKEN_DIM}D  →  embedding {D_LATENT}D")
    log.info(f"  Temperatura τ     : {TEMPERATURE}  |  LR: {LR}  |  Batch: {BATCH_SIZE}")
    log.info(f"  Épocas            : {EPOCHS}  |  Early stop patience: {PATIENCE}")
    log.info(f"{sep}")

    # Estatísticas dos tokens de treino
    sf_vals = all_tokens[:, 9]   # mean_scalar_field
    zs_vals = all_tokens[:, 16]  # mean_zscore
    log.info(f"  Stats treino → scalar_field: "
             f"μ={sf_vals.mean():.3f} σ={sf_vals.std():.3f} "
             f"[{sf_vals.min():.3f}, {sf_vals.max():.3f}]")
    log.info(f"  Stats treino → z_score:      "
             f"μ={zs_vals.mean():.3f} σ={zs_vals.std():.3f} "
             f"[{zs_vals.min():.3f}, {zs_vals.max():.3f}]")

    encoder = PatchEncoder().to(DEVICE)
    n_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    log.info(f"  Parâmetros treináveis: {n_params:,}")

    opt   = torch.optim.AdamW(encoder.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    rng   = np.random.default_rng(42)

    best_loss, patience_cnt, best_state = np.inf, 0, None
    loss_history = []
    t_start = time.time()

    for epoch in range(EPOCHS):
        v1   = augment_tokens(all_tokens, rng)
        v2   = augment_tokens(all_tokens, rng)
        perm = np.random.permutation(N)
        v1, v2 = v1[perm], v2[perm]

        encoder.train()
        epoch_loss, n_batches, total_gnorm = 0.0, 0, 0.0

        for i in range(0, N, BATCH_SIZE):
            x1 = torch.tensor(v1[i:i+BATCH_SIZE], dtype=torch.float32).to(DEVICE)
            x2 = torch.tensor(v2[i:i+BATCH_SIZE], dtype=torch.float32).to(DEVICE)
            if x1.size(0) < 2:
                continue
            opt.zero_grad()
            loss = nt_xent_loss(encoder(x1), encoder(x2))
            loss.backward()
            gnorm = nn.utils.clip_grad_norm_(encoder.parameters(), 1.0).item()
            opt.step()
            epoch_loss   += loss.item()
            total_gnorm  += gnorm
            n_batches    += 1

        sched.step()
        avg       = epoch_loss / max(n_batches, 1)
        avg_gnorm = total_gnorm / max(n_batches, 1)
        loss_history.append(avg)

        improved = avg < best_loss - 1e-5
        if improved:
            best_loss    = avg
            best_state   = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                log.info(f"  ✗ Early stop @ época {epoch+1:3d}  "
                         f"best_loss={best_loss:.4f}")
                break

        if (epoch + 1) % 10 == 0:
            elapsed = time.time() - t_start
            flag    = '↓ best' if improved else f'patience {patience_cnt}/{PATIENCE}'
            log.info(f"  Época {epoch+1:3d}/{EPOCHS}  "
                     f"loss={avg:.4f}  gnorm={avg_gnorm:.3f}  "
                     f"lr={sched.get_last_lr()[0]:.2e}  "
                     f"[{elapsed:.0f}s]  {flag}")

    if best_state:
        encoder.load_state_dict(best_state)

    t_total = time.time() - t_start
    log.info(f"{sep}")
    log.info(f"  Encoder treinado  — best_loss={best_loss:.4f}  "
             f"tempo={t_total:.1f}s")
    if len(loss_history) >= 2:
        log.info(f"  Curva de loss     — inicial={loss_history[0]:.4f}  "
                 f"final={loss_history[-1]:.4f}  "
                 f"redução={loss_history[0]-loss_history[-1]:.4f}")
    log.info(f"{sep}\n")
    return encoder


# ─────────────────────────────────────────────────────────────────────────────
# Memory Bank (Fase 2)
# ─────────────────────────────────────────────────────────────────────────────

def build_memory_bank(encoder: PatchEncoder, normals: list) -> np.ndarray:
    """
    Fase 2: Encode todos os patches normais → memory bank de protótipos.
    FPS seed=0 para extração determinística.
    Retorna (M_total, D_LATENT).
    """
    sep = '─' * 56
    log.info(f"\n{sep}")
    log.info(f"  FASE 2 — Construção do Memory Bank")
    log.info(f"{sep}")
    log.info(f"  Codificando {len(normals)} nuvens normais × {M_PATCHES} patches...")

    encoder.eval()
    embeddings = []

    with torch.no_grad():
        for d in normals:
            tokens, _ = build_patch_tokens(d['features'], M_PATCHES, seed=0)
            x = torch.tensor(tokens, dtype=torch.float32).to(DEVICE)
            z = encoder(x).cpu().numpy()
            embeddings.append(z)

    memory = np.concatenate(embeddings, axis=0)

    # Estatísticas de cobertura do memory bank
    sample_idx = np.random.choice(len(memory), size=min(500, len(memory)), replace=False)
    sample     = memory[sample_idx]
    sim_mat    = sample @ sample.T
    np.fill_diagonal(sim_mat, 0)
    mean_sim   = sim_mat.max(axis=1).mean()
    dist_mat   = 1.0 - sim_mat
    mean_nn    = dist_mat.max(axis=1).mean()   # distância ao 1-NN (upper bound)

    log.info(f"  Protótipos          : {len(memory):,}  ({D_LATENT}D)")
    log.info(f"  Dim latente         : {memory.shape[1]}D  (L2-normalizado)")
    log.info(f"  Sim coseno média    : {sim_mat.flatten().mean():.4f}  "
             f"(1.0 = idêntico, 0.0 = ortogonal)")
    log.info(f"  Sim ao NN médio     : {mean_sim:.4f}  "
             f"(cobertura interna do banco)")
    log.info(f"  Interpretação       : sim_NN alta → banco denso/redundante; "
             f"baixa → boa cobertura")
    log.info(f"{sep}\n")
    return memory


def build_scalar_stats(normals: list) -> dict:
    """
    Ajusta distribuição gaussiana multivariada no subconjunto de features escalares
    [scalar_field, z_score_local, gradient_mag] de todas as nuvens normais.

    Retorna dict com:
      'mu'      — vetor de médias (3,)
      'inv_cov' — inversa da covariância (3,3)  para distância Mahalanobis
      'std'     — desvios padrão para log
    """
    all_pts = np.concatenate(
        [d['features'][:, SCALAR_FEAT_DIMS] for d in normals], axis=0
    ).astype(np.float64)

    mu  = all_pts.mean(axis=0)
    cov = np.cov(all_pts.T) + 1e-6 * np.eye(len(SCALAR_FEAT_DIMS))
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv_cov = np.diag(1.0 / (np.diag(cov) + 1e-8))

    sep = '─' * 56
    log.info(f"\n{sep}")
    log.info(f"  FASE 2b — Distribuição Escalar Normal (Mahalanobis)")
    log.info(f"{sep}")
    log.info(f"  Pontos normais amostrados : {len(all_pts):,}")
    log.info(f"  Features                  : scalar_field, z_score_local, gradient_mag")
    log.info(f"  μ  = {mu}")
    log.info(f"  σ  = {all_pts.std(axis=0)}")
    log.info(f"  Blend α={BLEND_ALPHA:.2f} → {BLEND_ALPHA:.0%} mem_bank + "
             f"{1-BLEND_ALPHA:.0%} scalar_direto")
    log.info(f"{sep}\n")

    return {'mu': mu, 'inv_cov': inv_cov, 'std': all_pts.std(axis=0)}


def _score_scalar_pointwise(features: np.ndarray, stats: dict) -> np.ndarray:
    """
    Distância de Mahalanobis de cada ponto ao cluster normal no espaço escalar.
    Retorna score normalizado [0,1].
    """
    pts  = features[:, SCALAR_FEAT_DIMS].astype(np.float64)
    diff = pts - stats['mu']
    maha = np.sqrt(np.clip(
        np.einsum('ni,ij,nj->n', diff, stats['inv_cov'], diff), 0, None
    )).astype(np.float32)
    lo, hi = maha.min(), maha.max()
    return (maha - lo) / (hi - lo + 1e-8)


# ─────────────────────────────────────────────────────────────────────────────
# Inferência (Fase 3)
# ─────────────────────────────────────────────────────────────────────────────

def score_cloud(
    encoder: PatchEncoder,
    memory: np.ndarray,
    features: np.ndarray,
    return_internals: bool = False,
    scalar_stats: dict | None = None,
) -> dict:
    """
    Fase 3: Score de anomalia por ponto.

    Pipeline:
      A) Memory bank (patch-level):
         features (N,18) → tokens (M,75) → encoder → embeddings (M,32)
                         → 1-NN coseno vs memory → score_patch (M,)
                         → interpolação via centro mais próximo → score_mem (N,)

      B) Scalar direto (point-level, Mahalanobis):
         features[:, [9,16,17]] → dist Mahalanobis ao cluster normal → score_sc (N,)

      C) Conectividade: difusão max-vizinho preenche interior de fissuras.

      Score final = _connectivity_smooth(BLEND_ALPHA*score_mem + (1-BLEND_ALPHA)*score_sc)

    Se return_internals=True, inclui tokens, centers, score_patch, nn_idx no retorno (XAI).
    """
    encoder.eval()
    tokens, centers = build_patch_tokens(features, M_PATCHES, seed=0)

    with torch.no_grad():
        x = torch.tensor(tokens, dtype=torch.float32).to(DEVICE)
        z = encoder(x).cpu().numpy()

    sim         = z @ memory.T                              # (M, M_bank)
    top_sim     = np.partition(sim, -K_NN, axis=1)[:, -K_NN:]
    score_patch = 1.0 - top_sim.mean(axis=1)               # (M,) ∈ [0,2]

    xyz      = features[:, :3]
    tree     = cKDTree(centers)
    _, nn    = tree.query(xyz, k=1)
    score_pt = score_patch[nn].astype(np.float32)

    lo, hi     = score_pt.min(), score_pt.max()
    score_mem  = (score_pt - lo) / (hi - lo + 1e-8)

    if scalar_stats is not None:
        score_sc   = _score_scalar_pointwise(features, scalar_stats)
        blended    = (BLEND_ALPHA * score_mem + (1.0 - BLEND_ALPHA) * score_sc).astype(np.float32)
    else:
        score_sc = None
        blended  = score_mem

    # Difusão de conectividade: preenche interior de fissuras sub-pontuadas
    xyz        = features[:, :3]
    score_norm = _connectivity_smooth(xyz, blended)

    result = {'score': score_norm, 'score_mem': score_mem,
              'score_raw': score_pt,
              'score_scalar': score_sc if score_sc is not None else score_mem}
    if return_internals:
        result.update({'tokens': tokens, 'centers': centers,
                       'score_patch': score_patch, 'nn_idx': nn})
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Utilitários
# ─────────────────────────────────────────────────────────────────────────────

def to_binary(labels: np.ndarray) -> np.ndarray:
    if labels.max() <= 1:
        return labels.astype(np.int64)
    return (labels != NORMAL_CLASS).astype(np.int64)


def _log_score_stats(name: str, score: np.ndarray, y_bin: np.ndarray) -> None:
    """Log distribuição do score separada por classe."""
    s_crack  = score[y_bin == 1]
    s_normal = score[y_bin == 0]
    if len(s_crack) == 0 or len(s_normal) == 0:
        return
    sep_ratio = (s_crack.mean() - s_normal.mean()) / (s_crack.std() + s_normal.std() + 1e-8)
    log.info(f"    Score — normal: μ={s_normal.mean():.3f}±{s_normal.std():.3f}  "
             f"crack: μ={s_crack.mean():.3f}±{s_crack.std():.3f}  "
             f"sep={sep_ratio:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# Normalização Global do Scalar Field
# ─────────────────────────────────────────────────────────────────────────────

def apply_global_scalar_norm(all_data: list) -> tuple[float, float]:
    """
    Substitui normalização per-cloud do scalar_field por normalização global.

    Ajusta [g_lo, g_hi] = [P1, P99] das nuvens normais e aplica a todas.
    Crack points (scalar baixo) ficam abaixo de 0 após normalização — sinal
    claro para o Mahalanobis que usa features[:,9].

    Modifica features[:,9] in-place. Retorna (g_lo, g_hi) para log.
    """
    normals = [d for d in all_data if not d['has_crack']]
    raw_list = []
    for d in normals:
        rs = d.get('raw_scalar')
        if rs is not None:
            raw_list.append(rs.astype(np.float64))
        else:
            raw_list.append(d['features'][:, 9].astype(np.float64))

    if not raw_list:
        log.warning("  apply_global_scalar_norm: sem raw_scalar disponível. Pulando.")
        return 0.0, 1.0

    all_vals = np.concatenate(raw_list)
    g_lo = float(np.percentile(all_vals, 1))
    g_hi = float(np.percentile(all_vals, 99))
    span = g_hi - g_lo

    for d in all_data:
        rs = d.get('raw_scalar')
        if rs is not None:
            d['features'][:, 9] = ((rs.astype(np.float32) - g_lo) / (span + 1e-8))

    sep = '─' * 56
    log.info(f"\n{sep}")
    log.info(f"  Normalização Global do Scalar Field")
    log.info(f"{sep}")
    log.info(f"  Nuvens normais    : {len(normals)}")
    log.info(f"  Intervalo global  : [{g_lo:.2f}, {g_hi:.2f}]  (P1–P99 das normais)")
    log.info(f"  Após norm: normais ∈ [≈0, ≈1]  |  crack < 0 (escuro < g_lo)")
    log.info(f"{sep}\n")
    return g_lo, g_hi


# ─────────────────────────────────────────────────────────────────────────────
# Suavização de Conectividade
# ─────────────────────────────────────────────────────────────────────────────

def _connectivity_smooth(
    xyz: np.ndarray,
    score: np.ndarray,
    k: int = 15,
    alpha: float = 0.35,
) -> np.ndarray:
    """
    Preenche o interior de fissuras: cada ponto recebe alpha*max_vizinho + (1-alpha)*self.
    O detector de borda (z_score/grad_mag) sub-pontua o interior da fissura porque
    esses pontos são rodeados por outros pontos de fissura — sem gradiente.
    Este passo de difusão propaga o sinal das bordas para dentro.
    """
    tree   = cKDTree(xyz)
    _, idx = tree.query(xyz, k=k + 1, workers=-1)   # k+1 inclui self
    neigh  = score[idx[:, 1:]]                       # excluir self
    max_n  = neigh.max(axis=1)
    return (alpha * max_n + (1.0 - alpha) * score).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# LOCO
# ─────────────────────────────────────────────────────────────────────────────

def run_loco(all_data: list) -> tuple:
    """
    LOCO não supervisionado:
    Treina encoder UMA vez em todas as nuvens normais (sem labels).
    Avalia cada nuvem de avaria individualmente com o mesmo modelo.
    """
    # Normalização global do scalar ANTES de construir qualquer token
    apply_global_scalar_norm(all_data)

    damaged = [d for d in all_data if d['has_crack']]
    normals = [d for d in all_data if not d['has_crack']]

    sep = '═' * 56
    log.info(f"\n{sep}")
    log.info(f"  ScalarMemBank — LOCO Não Supervisionado")
    log.info(f"  {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"{sep}")
    log.info(f"  Device             : {DEVICE}")
    log.info(f"  Nuvens normais     : {len(normals)}  (treino)")
    log.info(f"  Nuvens com avaria  : {len(damaged)}  (teste)")
    log.info(f"  Pontos por nuvem   : ~{np.mean([len(d['features']) for d in normals]):.0f} "
             f"(normais)")
    log.info(f"{sep}\n")

    if not normals:
        log.error("Nenhuma nuvem normal disponível para treinamento.")
        return [], None, None, {}

    t0           = time.time()
    encoder      = train_encoder(normals)
    memory       = build_memory_bank(encoder, normals)
    scalar_stats = build_scalar_stats(normals)

    # Threshold P95 nos scores de nuvens normais
    log.info("  Calculando threshold via scores em nuvens normais...")
    scores_norm_list = []
    for d in normals:
        r = score_cloud(encoder, memory, d['features'], scalar_stats=scalar_stats)
        scores_norm_list.append(r['score'])
        log.info(f"    Normal {d['filename']:<40} "
                 f"score: μ={r['score'].mean():.4f}  "
                 f"P95={np.percentile(r['score'],95):.4f}  "
                 f"max={r['score'].max():.4f}")

    scores_normais = np.concatenate(scores_norm_list)
    thr = float(np.percentile(scores_normais, 95))
    log.info(f"  → Threshold P95 (normais): {thr:.4f}  "
             f"(P99={np.percentile(scores_normais,99):.4f})")

    # ── Avaliação por nuvem de avaria ─────────────────────────────────────────
    sep2 = '─' * 56
    log.info(f"\n{sep2}")
    log.info(f"  FASE 3 — Avaliação LOCO ({len(damaged)} nuvens)")
    log.info(f"{sep2}")

    results = []
    for i, test_d in enumerate(damaged):
        y_bin    = to_binary(test_d['labels'])
        n_crack  = int(y_bin.sum())
        n_normal = int((y_bin == 0).sum())
        n_total  = len(y_bin)
        crack_pct = 100.0 * n_crack / max(n_total, 1)

        log.info(f"\n  [{i+1:02d}/{len(damaged)}] {test_d['filename']}")
        log.info(f"    Pontos: {n_total:,}  crack={n_crack:,} ({crack_pct:.1f}%)  "
                 f"normal={n_normal:,}")

        if n_crack < 5:
            log.warning(f"    ⚠ Skip: apenas {n_crack} pontos de crack rotulados (<5)")
            continue

        r     = score_cloud(encoder, memory, test_d['features'],
                            return_internals=True, scalar_stats=scalar_stats)
        score = r['score']
        _log_score_stats(test_d['filename'], score, y_bin)
        _log_score_stats(test_d['filename'] + ' [mem]', r['score_mem'], y_bin)
        _log_score_stats(test_d['filename'] + ' [sc]',  r['score_scalar'], y_bin)

        try:
            auroc    = float(roc_auc_score(y_bin, score))
            ap       = float(average_precision_score(y_bin, score))
            prec, rec, thrs = precision_recall_curve(y_bin, score)
            f1s      = 2 * prec * rec / (prec + rec + 1e-8)
            best_thr = float(thrs[np.argmax(f1s[:-1])]) if len(thrs) > 0 else thr
            preds    = (score >= best_thr).astype(np.int64)
            f1       = float(f1_score(y_bin, preds, zero_division=0))
            iou      = float(jaccard_score(y_bin, preds, zero_division=0))
            tp       = int((preds & y_bin).sum())
            fp       = int((preds & (1 - y_bin)).sum())
            fn       = int(((1-preds) & y_bin).sum())
        except Exception as e:
            log.warning(f"    ✗ Métricas falhou: {e}")
            auroc = ap = f1 = iou = float('nan')
            preds = np.zeros_like(y_bin)
            tp = fp = fn = 0

        log.info(f"    AUROC={auroc:.4f}  AP={ap:.4f}  "
                 f"F1={f1:.4f}  IoU={iou:.4f}  "
                 f"thr*={best_thr:.4f}")
        log.info(f"    TP={tp:,}  FP={fp:,}  FN={fn:,}  "
                 f"Precision={tp/(tp+fp+1e-8):.3f}  "
                 f"Recall={tp/(tp+fn+1e-8):.3f}")

        results.append({
            'filename'    : test_d['filename'],
            'n_crack'     : n_crack,
            'n_normal'    : n_normal,
            'auroc'       : round(auroc, 4),
            'f1'          : round(f1, 4),
            'ap'          : round(ap, 4),
            'iou'         : round(iou, 4),
            'gt_labels'   : y_bin,
            'pred_labels' : preds,
            'score'       : score,
            'score_mem'   : r['score_mem'],
            'score_scalar': r['score_scalar'],
            'score_raw'   : r['score_raw'],
            'score_patch' : r['score_patch'],    # (M,) para XAI
            'nn_idx'      : r['nn_idx'],          # (N,) → mapeamento ponto→patch
            'tokens'      : r['tokens'],
            'centers'     : r['centers'],
            'has_crack'   : True,
            'xyz'         : test_d['features'][:, :3].astype(np.float32),
            'rgb_orig'    : test_d['features'][:, 3:6].astype(np.float32),
        })

    # ── Resumo LOCO ───────────────────────────────────────────────────────────
    if results:
        log.info(f"\n{sep}")
        log.info(f"  RESUMO LOCO — {len(results)} nuvens avaliadas")
        log.info(f"{sep}")
        def _s(key):
            v = [r[key] for r in results if np.isfinite(r[key])]
            return (np.mean(v), np.std(v)) if v else (float('nan'), float('nan'))
        for metric in ['auroc','f1','ap','iou']:
            mu, sigma = _s(metric)
            log.info(f"  {metric.upper():<6}: {mu:.4f} ± {sigma:.4f}")
        log.info(f"  Tempo total: {time.time()-t0:.1f}s")
        log.info(f"{sep}\n")

    thr_info = {'method': 'P95_normais', 'threshold': thr}
    return results, encoder, memory, thr_info


# ─────────────────────────────────────────────────────────────────────────────
# XAI — Análise de Explicabilidade
# ─────────────────────────────────────────────────────────────────────────────

def _gradient_attribution(
    encoder: PatchEncoder,
    memory: np.ndarray,
    tokens: np.ndarray,
) -> np.ndarray:
    """
    Atribuição por gradiente: |∂score/∂token_i| para cada dim do token.
    Score = distância coseno ao vizinho mais próximo no memory bank.
    Retorna (N, TOKEN_DIM).
    """
    encoder.eval()
    mem_t = torch.tensor(memory, dtype=torch.float32, device=DEVICE)
    x     = torch.tensor(tokens, dtype=torch.float32, device=DEVICE)
    x.requires_grad_(True)
    z     = encoder(x)                       # (N, 32) L2-norm
    sim   = torch.mm(z, mem_t.T)            # (N, M_bank)
    score = 1.0 - sim.max(dim=1).values     # (N,)
    score.sum().backward()
    return x.grad.abs().detach().cpu().numpy()


def xai_analysis(
    encoder: PatchEncoder,
    memory: np.ndarray,
    results: list,
    normals: list,
    ts: str,
) -> None:
    """
    Análise XAI completa — 4 gráficos:

      1. Importância de features por gradiente (crack vs normal patches)
      2. Espaço de embedding PCA 2D (memory bank + patches de teste)
      3. Correlação score vs features chave do scalar_field
      4. Ablation study: AUROC ao zerear cada grupo de features
    """
    os.makedirs(XAI_DIR, exist_ok=True)
    sep = '─' * 56
    log.info(f"\n{sep}")
    log.info(f"  FASE 4 — XAI (Explainability Analysis)")
    log.info(f"{sep}")

    # ── Coletar tokens e scores de teste ─────────────────────────────────────
    all_crack_tokens, all_normal_tokens = [], []
    all_scores, all_gt = [], []

    for r in results:
        if 'tokens' not in r:
            continue
        tokens = r['tokens']          # (M, 39)
        score  = r['score_patch'] if 'score_patch' in r else None
        if score is None:
            score = r['score'][r['nn_idx']] if 'nn_idx' in r else None
        if score is None:
            continue
        y_patch = (score > np.percentile(score, 80)).astype(int)
        all_crack_tokens.append(tokens[y_patch == 1])
        all_normal_tokens.append(tokens[y_patch == 0])
        all_scores.append(score)
        all_gt.append(y_patch)

    if not all_crack_tokens:
        log.warning("  XAI: sem tokens de teste disponíveis. Pulando análise.")
        return

    crack_tok  = np.concatenate(all_crack_tokens,  axis=0)
    normal_tok = np.concatenate(all_normal_tokens, axis=0)
    log.info(f"  Tokens crack  (top 20% score): {len(crack_tok):,}")
    log.info(f"  Tokens normal (bot 80% score): {len(normal_tok):,}")

    # ── Plot 1: Importância por gradiente ─────────────────────────────────────
    log.info("  [Plot 1] Importância de features por gradiente...")
    sample_c = crack_tok[np.random.choice(len(crack_tok),
                                          min(500, len(crack_tok)), replace=False)]
    sample_n = normal_tok[np.random.choice(len(normal_tok),
                                           min(500, len(normal_tok)), replace=False)]

    grad_c = _gradient_attribution(encoder, memory, sample_c)   # (N, 39)
    grad_n = _gradient_attribution(encoder, memory, sample_n)

    # Agrupar por categoria
    group_names  = list(FEATURE_GROUPS.keys())
    gc_grouped   = [grad_c[:, FEATURE_GROUPS[g]].mean() for g in group_names]
    gn_grouped   = [grad_n[:, FEATURE_GROUPS[g]].mean() for g in group_names]
    gc_err       = [grad_c[:, FEATURE_GROUPS[g]].std()  for g in group_names]
    gn_err       = [grad_n[:, FEATURE_GROUPS[g]].std()  for g in group_names]

    fig, ax = plt.subplots(figsize=(10, 5))
    x       = np.arange(len(group_names))
    w       = 0.35
    bars_c  = ax.bar(x - w/2, gc_grouped, w, yerr=gc_err, capsize=4,
                     label='Patches de avaria (top 20%)',
                     color=['#f85149' if g in SCALAR_GROUPS else '#388bfd'
                            for g in group_names], alpha=0.85)
    bars_n  = ax.bar(x + w/2, gn_grouped, w, yerr=gn_err, capsize=4,
                     label='Patches normais (bot 80%)',
                     color=['#f9826c' if g in SCALAR_GROUPS else '#79c0ff'
                            for g in group_names], alpha=0.65)

    ax.set_xticks(x)
    ax.set_xticklabels(group_names, rotation=25, ha='right', fontsize=9)
    ax.set_ylabel('|∂score/∂feature| médio', fontsize=10)
    ax.set_title('Importância das Features por Gradiente — Patches de Avaria vs Normal\n'
                 '(barras vermelhas = grupos scalar_field; azuis = geométricas)',
                 fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    ax.set_facecolor('#0d1117')
    fig.patch.set_facecolor('#161b22')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    ax.tick_params(colors='#c9d1d9')
    ax.yaxis.label.set_color('#c9d1d9')
    ax.title.set_color('#c9d1d9')
    ax.legend(facecolor='#21262d', labelcolor='#c9d1d9', fontsize=9)

    p1_path = os.path.join(XAI_DIR, f'xai_01_feature_importance_{ts}.png')
    plt.tight_layout()
    plt.savefig(p1_path, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f"  → {p1_path}")

    # Logar top-5 features por gradiente em patches crack
    feat_importance = grad_c.mean(axis=0)
    top5_idx        = np.argsort(feat_importance)[::-1][:5]
    log.info("  Top-5 features (gradiente em patches de avaria):")
    for rank, idx in enumerate(top5_idx, 1):
        log.info(f"    #{rank}  {TOKEN_FEATURE_NAMES[idx]:<25}  "
                 f"grad={feat_importance[idx]:.5f}")

    # ── Plot 2: PCA do espaço de embedding ────────────────────────────────────
    log.info("  [Plot 2] PCA do espaço de embedding (memory bank + patches de teste)...")
    encoder.eval()

    with torch.no_grad():
        emb_bank   = memory                                    # (M_bank, 32)
        emb_crack  = encoder(
            torch.tensor(sample_c, dtype=torch.float32).to(DEVICE)
        ).cpu().numpy()
        emb_normal = encoder(
            torch.tensor(sample_n, dtype=torch.float32).to(DEVICE)
        ).cpu().numpy()

    all_emb = np.vstack([emb_bank, emb_crack, emb_normal])
    pca     = PCA(n_components=2, random_state=42)
    all_2d  = pca.fit_transform(all_emb)

    n_bank  = len(emb_bank)
    n_crack = len(emb_crack)
    b_2d    = all_2d[:n_bank]
    c_2d    = all_2d[n_bank:n_bank + n_crack]
    n_2d    = all_2d[n_bank + n_crack:]

    var_exp = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(b_2d[:, 0], b_2d[:, 1], s=8,  alpha=0.25, c='#79c0ff',
               label=f'Memory bank ({len(b_2d)} protótipos normais)')
    ax.scatter(n_2d[:, 0], n_2d[:, 1], s=12, alpha=0.50, c='#56d364',
               label=f'Patches normais de teste ({len(n_2d)})')
    ax.scatter(c_2d[:, 0], c_2d[:, 1], s=18, alpha=0.80, c='#f85149',
               label=f'Patches de avaria — top 20% score ({len(c_2d)})',
               zorder=5)
    ax.set_xlabel(f'PC1 ({var_exp[0]*100:.1f}% variância)', fontsize=10)
    ax.set_ylabel(f'PC2 ({var_exp[1]*100:.1f}% variância)', fontsize=10)
    ax.set_title('Espaço de Embedding (PCA 2D) — Memory Bank vs Patches de Teste\n'
                 'Separação crack ↔ normal indica discriminação do encoder contrastivo',
                 fontsize=10)
    ax.legend(fontsize=9, markerscale=2)
    ax.grid(alpha=0.2)
    ax.set_facecolor('#0d1117')
    fig.patch.set_facecolor('#161b22')
    for sp in ax.spines.values():
        sp.set_edgecolor('#30363d')
    ax.tick_params(colors='#c9d1d9')
    for lbl in [ax.xaxis.label, ax.yaxis.label, ax.title]:
        lbl.set_color('#c9d1d9')
    ax.legend(facecolor='#21262d', labelcolor='#c9d1d9', fontsize=9)

    p2_path = os.path.join(XAI_DIR, f'xai_02_pca_embedding_{ts}.png')
    plt.tight_layout()
    plt.savefig(p2_path, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f"  → {p2_path}")

    # ── Plot 3: Correlação score vs features chave ───────────────────────────
    log.info("  [Plot 3] Correlação score vs features chave do scalar_field...")
    all_t  = np.vstack([crack_tok, normal_tok])
    all_sc = np.concatenate([_gradient_attribution(encoder, memory,
                              all_t[np.random.choice(len(all_t),
                                    min(800, len(all_t)), replace=False)])
                              .mean(axis=1)])  # não é o que queremos aqui

    # Score por patch (recomputar)
    with torch.no_grad():
        x_all = torch.tensor(all_t[:min(800,len(all_t))],
                             dtype=torch.float32).to(DEVICE)
        z_all = encoder(x_all).cpu().numpy()
    sim_all      = z_all @ memory.T
    score_all    = 1.0 - sim_all.max(axis=1)
    tokens_sub   = all_t[:min(800, len(all_t))]
    labels_sub   = np.array([1]*min(len(crack_tok),400) +
                             [0]*min(len(normal_tok),400))[:len(tokens_sub)]

    KEY_FEATURES = [
        (9,  'mean_scalar_field', 'Scalar Field'),
        (16, 'mean_zscore',       'Z-score Local'),
        (17, 'mean_grad_mag',     'Gradient Mag'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (col_idx, col_name, title) in zip(axes, KEY_FEATURES):
        feat_vals = tokens_sub[:, col_idx]
        colors    = np.where(labels_sub == 1, '#f85149', '#388bfd')
        ax.scatter(feat_vals, score_all, c=colors, s=8, alpha=0.5)
        corr = np.corrcoef(feat_vals, score_all)[0, 1]
        ax.set_xlabel(col_name, fontsize=10)
        ax.set_ylabel('Anomaly Score', fontsize=10)
        ax.set_title(f'{title}\n'
                     f'Pearson r={corr:.3f}  '
                     f'(vermelho=avaria, azul=normal)',
                     fontsize=9)
        ax.grid(alpha=0.2)
        ax.set_facecolor('#0d1117')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#c9d1d9')
        for lbl in [ax.xaxis.label, ax.yaxis.label, ax.title]:
            lbl.set_color('#c9d1d9')
        log.info(f"    Correlação score × {col_name}: r={corr:.4f}")

    fig.patch.set_facecolor('#161b22')
    p3_path = os.path.join(XAI_DIR, f'xai_03_score_correlation_{ts}.png')
    plt.tight_layout()
    plt.savefig(p3_path, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f"  → {p3_path}")

    # ── Plot 4: Ablation study ────────────────────────────────────────────────
    log.info("  [Plot 4] Ablation study por grupo de features...")
    # Avaliar AUROC ao zerear cada grupo individualmente
    # Usa os tokens e scores já calculados dos resultados
    abl_tokens = np.vstack([r['tokens'] for r in results if 'tokens' in r])
    abl_labels = np.concatenate([
        (r['score_patch'] > np.percentile(r['score_patch'], 80)).astype(int)
        if 'score_patch' in r else
        (r['score'] > 0.5).astype(int)
        for r in results if 'tokens' in r
    ])

    if len(np.unique(abl_labels)) < 2:
        log.warning("  Ablation: labels insuficientes, pulando.")
    else:
        # AUROC baseline (sem ablação)
        with torch.no_grad():
            z_base = encoder(
                torch.tensor(abl_tokens, dtype=torch.float32).to(DEVICE)
            ).cpu().numpy()
        s_base = 1.0 - (z_base @ memory.T).max(axis=1)
        try:
            auroc_base = roc_auc_score(abl_labels, s_base)
        except Exception:
            auroc_base = float('nan')

        auroc_ablated = {}
        for group_name, group_idx in FEATURE_GROUPS.items():
            tok_abl = abl_tokens.copy()
            tok_abl[:, group_idx] = 0.0
            with torch.no_grad():
                z_abl = encoder(
                    torch.tensor(tok_abl, dtype=torch.float32).to(DEVICE)
                ).cpu().numpy()
            s_abl = 1.0 - (z_abl @ memory.T).max(axis=1)
            try:
                auroc_abl = roc_auc_score(abl_labels, s_abl)
            except Exception:
                auroc_abl = float('nan')
            auroc_ablated[group_name] = auroc_abl
            drop = auroc_base - auroc_abl
            log.info(f"    Sem {group_name:<22} → AUROC={auroc_abl:.4f}  "
                     f"drop={drop:+.4f}"
                     + (" ← mais impactante" if drop > 0.05 else ""))

        fig, ax = plt.subplots(figsize=(10, 5))
        groups_abl = list(auroc_ablated.keys())
        vals       = [auroc_ablated[g] for g in groups_abl]
        colors_abl = ['#f85149' if g in SCALAR_GROUPS else '#388bfd'
                      for g in groups_abl]
        ax.barh(groups_abl, vals, color=colors_abl, alpha=0.85)
        ax.axvline(auroc_base, color='#3fb950', lw=2, linestyle='--',
                   label=f'Baseline (completo): AUROC={auroc_base:.4f}')
        ax.set_xlabel('AUROC (ao zerear o grupo)', fontsize=10)
        ax.set_title('Ablation Study — Impacto de Cada Grupo de Features no AUROC\n'
                     '(barras vermelhas = scalar_field; queda maior = mais importante)',
                     fontsize=10)
        ax.legend(fontsize=9)
        ax.set_xlim(max(0, min(vals) - 0.05), min(1.0, auroc_base + 0.05))
        ax.grid(axis='x', alpha=0.3)
        ax.set_facecolor('#0d1117')
        fig.patch.set_facecolor('#161b22')
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')
        ax.tick_params(colors='#c9d1d9')
        for lbl in [ax.xaxis.label, ax.title]:
            lbl.set_color('#c9d1d9')
        ax.yaxis.label.set_color('#c9d1d9')
        ax.legend(facecolor='#21262d', labelcolor='#c9d1d9', fontsize=9)

        p4_path = os.path.join(XAI_DIR, f'xai_04_ablation_{ts}.png')
        plt.tight_layout()
        plt.savefig(p4_path, dpi=150, bbox_inches='tight')
        plt.close()
        log.info(f"  → {p4_path}")

    log.info(f"\n  XAI completo — gráficos salvos em: {XAI_DIR}/")
    log.info(f"{sep}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='ScalarMemBank — Memory Bank Contrastivo')
    parser.add_argument('--data-dir',    default=DATA_TRAIN)
    parser.add_argument('--epochs',      type=int,   default=EPOCHS)
    parser.add_argument('--lr',          type=float, default=LR)
    parser.add_argument('--temperature', type=float, default=TEMPERATURE)
    parser.add_argument('--m-aug',       type=int,   default=M_AUG)
    parser.add_argument('--m-patches',   type=int,   default=M_PATCHES)
    parser.add_argument('--k-patch-local',  type=int,   default=K_PATCH_LOCAL)
    parser.add_argument('--k-patch-global', type=int,   default=K_PATCH_GLOBAL)
    parser.add_argument('--blend-alpha', type=float, default=BLEND_ALPHA,
                        help='Peso do score de memória (0=só escalar, 1=só membank)')
    parser.add_argument('--no-xai',      action='store_true',
                        help='Pular análise XAI')
    args = parser.parse_args()

    import scalar_membank as _self
    _self.EPOCHS, _self.LR, _self.TEMPERATURE = args.epochs, args.lr, args.temperature
    _self.M_AUG, _self.M_PATCHES = args.m_aug, args.m_patches
    _self.K_PATCH_LOCAL, _self.K_PATCH_GLOBAL = args.k_patch_local, args.k_patch_global
    _self.BLEND_ALPHA = args.blend_alpha

    ts = datetime.now().strftime('%d%m%Y_%H%M%S')
    for d in [RESULTS_DIR, PLY_DIR, VIS_DIR, XAI_DIR]:
        os.makedirs(d, exist_ok=True)

    all_data = load_folder(args.data_dir)
    if not all_data:
        log.error(f"Nenhum dado em {args.data_dir}")
        return

    results, encoder, memory, thr_info = run_loco(all_data)
    if not results:
        log.error("Sem resultados para reportar.")
        return

    def _finite(lst):
        return [v for v in lst if np.isfinite(v)]

    aurocs = _finite([r['auroc'] for r in results])
    f1s    = _finite([r['f1']    for r in results])
    aps    = _finite([r['ap']    for r in results])
    ious   = _finite([r['iou']   for r in results])

    print(f"\n{'='*60}")
    print(f"  Nuvens avaliadas : {len(results)}")
    print(f"  AUROC : {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
    print(f"  F1    : {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print(f"  AP    : {np.mean(aps):.4f} ± {np.std(aps):.4f}")
    print(f"  IoU   : {np.mean(ious):.4f} ± {np.std(ious):.4f}")
    print(f"{'='*60}\n")

    # PLY
    for r in results:
        save_crack_ply(
            xyz=r['xyz'], rgb_orig=r['rgb_orig'],
            pred_labels=r['pred_labels'],
            out_path=os.path.join(PLY_DIR, r['filename'].replace('.ply','_membank.ply')),
            gt_labels=r.get('gt_labels'),
        )
    plot_loco_metrics(results, VIS_DIR, 'ScalarMemBank', ts)

    # CSV
    csv_rows = [{k: v for k, v in r.items() if k not in _VIS_KEYS} for r in results]
    with open(f'{RESULTS_DIR}/loco_{ts}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    log.info(f"CSV: {RESULTS_DIR}/loco_{ts}.csv")

    # Artefatos
    torch.save(encoder.state_dict(), f'{RESULTS_DIR}/encoder_{ts}.pt')
    np.save(f'{RESULTS_DIR}/memory_bank_{ts}.npy', memory)

    # XAI
    if not args.no_xai:
        normals = [d for d in all_data if not d['has_crack']]
        xai_analysis(encoder, memory, results, normals, ts)


if __name__ == '__main__':
    main()
