# DEPRECATED — SoftPT-BiGAN abandonado em 20/05/2026 por bugs críticos. Substituído por src/v2/.
"""
SoftPT-BiGAN — Detector não-supervisionado de rachaduras em nuvens de pontos.

Arquitetura:
  Encoder E:        embed → 3× SoftPTLayer → max_pool → MLP → z(128D)  [BiGAN]
  Gerador G:        z(128D) → MLP residual → (K=64, 16D)
  Discriminador D:  enc(x) → concat(z_x, z) → MLP(spectral_norm) → ℝ
    enc opção 1 — _DiscPatchEncoder:   PointNet simples, totalmente spec-normed
    enc opção 2 — _DiscPatchEncoderSN: 2× SoftPTLayerSN (atenção geométrica) spec-normed

SoftPTLayerSN: versão de SoftPTLayer com spectral_norm em todos os nn.Linear,
  garantindo constante de Lipschitz limitada no discriminador para WGAN-GP.

Treinamento:
  WGAN-GP (Gulrajani et al. NeurIPS 2017) com gradient penalty λ=10
  BiGAN: D discrimina (x_real, E(x_real)) vs (G(z), z)
  StyleGAN-ADA: probabilidade de augmentation adaptativa para datasets pequenos

Referências:
  Zhao et al. ICCV 2021 arXiv:2012.09164 (Point Transformer)
  Donahue et al. ICLR 2017 arXiv:1605.09782 (BiGAN)
  Gulrajani et al. NeurIPS 2017 arXiv:1704.00028 (WGAN-GP)
  Karras et al. NeurIPS 2020 arXiv:2006.06676 (StyleGAN-ADA)
  Vaswani et al. NeurIPS 2017 arXiv:1706.03762 (Attention is All You Need)
  Liu et al. 2024 arXiv:2408.16201 (Uni-3DAD)
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import argparse, csv, json, time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils.config import BASE_PATH, DATA_TRAIN_BIN, setup_logging, INPUT_DIM
from utils.data import load_folder
from utils.augmentation import augment_cloud
from utils.visualization import save_crack_ply, plot_loco_metrics
from utils.disc_enc_pointnet import DiscEncPointNetPP
from utils.disc_enc_attention import DiscEncAttention

DISC_ENCODERS = {
    'pointnet++': DiscEncPointNetPP,
    'attention':  DiscEncAttention,
}

log = setup_logging(f'{BASE_PATH}/logs_crack_gan')
RESULTS_DIR = f'{BASE_PATH}/results_crack_gan'
PLY_DIR     = f'{RESULTS_DIR}/ply'
VIS_DIR     = f'{RESULTS_DIR}/vis'
_VIS_KEYS   = {'xyz', 'rgb_orig', 'preds', 'gt_labels'}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Hiperparâmetros ───────────────────────────────────────────────────────────
K_PATCH     = 32    # pontos por patch  (↓64→32 para reduzir tensor (B,K,K,C))
PT_HIDDEN   = 64    # dimensão oculta do SoftPTEncoder
Z_DIM       = 128   # dimensão do espaço latente
D_IN        = INPUT_DIM  # dimensão das features de entrada
GP_LAMBDA   = 10    # WGAN-GP gradient penalty (paper original Gulrajani 2017)
LR_G        = 5e-5
LR_D        = 5e-5
MAX_NORM_D  = 50.0  # clip_grad_norm_ para D (GP parcial pós-encoder reduz gnD drasticamente)
N_CRITIC    = 5     # passos do discriminador por passo do gerador (máximo adaptativo)
ES_PATIENCE = 10    # early stopping: epochs sem melhora de W
ES_DELTA    = 0.005 # early stopping: queda mínima de W por epoch para contar como melhora
PRETRAIN_EP = 200   # epochs de treino GAN
P_AUG_FIXED = 0.3   # augmentação fixa — ADA incompatível com WGAN (crítico não é classificador)
PATCH_STRIDE = K_PATCH // 2   # sobreposição de patches na inferência
BATCH_SIZE   = 32             # patches por mini-batch  (↓64→32 para reduzir uso de RAM)
DISC_ENC_DEFAULT = 'attention'   # sobrescrito por --disc-enc na linha de comando
CKPT_EVERY       = 5            # salvar checkpoint a cada N epochs


# ── Módulos ────────────────────────────────────────────────────────────────────

class SoftPTLayer(nn.Module):
    """
    Point Transformer layer com penalidade de distância geométrica suave.

    Atenção vetorial (Zhao et al. ICCV 2021) augmentada por viés indutivo de
    vizinhança suave: os logits de atenção são penalizados por ||p_i - p_j||²/σ²,
    onde σ² é aprendido. Isso incentiva o encoder a focar em vizinhos geométricos
    sem descartar pontos distantes completamente (soft em vez de hard k-NN).

    Todo o forward é diferenciável — não há operações de argmin/argmax
    não-diferenciáveis como no DynamicEdgeConv (kNN), o que permite que
    WGAN-GP compute gradientes de 2ª ordem corretamente através do encoder.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.norm      = nn.LayerNorm(dim)
        self.to_q      = nn.Linear(dim, dim, bias=False)
        self.to_k      = nn.Linear(dim, dim, bias=False)
        self.to_v      = nn.Linear(dim, dim, bias=False)
        # codificação posicional relativa: ℝ³ → ℝ^dim
        self.pos_enc   = nn.Sequential(nn.Linear(3, dim), nn.ReLU(), nn.Linear(dim, dim))
        # MLP de atenção: opera em (q_i - k_j + δ_ij) ∈ ℝ^dim
        self.attn_mlp  = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        # σ² = exp(log_sigma)² + ε: raio de vizinhança suave aprendido
        self.log_sigma = nn.Parameter(torch.zeros(1))
        self.proj      = nn.Linear(dim, dim)

    def forward(self, feat: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """
        feat: (B, K, C)  — features dos pontos
        pos:  (B, K, 3)  — coordenadas XYZ normalizadas
        retorna: (B, K, C) com conexão residual
        """
        B, K, C = feat.shape
        h = self.norm(feat)
        q, k, v = self.to_q(h), self.to_k(h), self.to_v(h)    # (B, K, C) cada

        # posições relativas: rel[b,i,j] = p_i - p_j
        rel   = pos.unsqueeze(2) - pos.unsqueeze(1)             # (B, K, K, 3)
        delta = self.pos_enc(rel)                               # (B, K, K, C)

        # q_e[b,i,j] = q[b,i]; k_e[b,i,j] = k[b,j]
        q_e = q.unsqueeze(2).expand(B, K, K, C)
        k_e = k.unsqueeze(1).expand(B, K, K, C)

        # logits de atenção com penalidade de distância suave
        attn   = self.attn_mlp(q_e - k_e + delta)              # (B, K, K, C)
        dist2  = (rel ** 2).sum(-1, keepdim=True)               # (B, K, K, 1)
        sigma2 = self.log_sigma.exp().pow(2) + 1e-6
        w = torch.softmax(attn - dist2 / sigma2, dim=2)         # (B, K, K, C)

        # agregação: v_e[b,i,j] = v[b,j] + delta[b,i,j]
        v_e = v.unsqueeze(1).expand(B, K, K, C) + delta        # (B, K, K, C)
        y   = (w * v_e).sum(dim=2)                             # (B, K, C)
        return feat + self.proj(y)


class SoftPTEncoder(nn.Module):
    """
    Encoder baseado em SoftPTLayer: (B*K, D_IN) → z (B, out_dim).

    Pipeline: embed → N× SoftPTLayer → max-pool → MLP → F.normalize * sqrt(out_dim)
    A normalização final mantém ||z|| ≈ sqrt(out_dim), compatível com z_noise ~ N(0,I).
    """

    def __init__(self, in_ch: int = D_IN, out_dim: int = Z_DIM,
                 hidden: int = PT_HIDDEN, n_layers: int = 3):
        super().__init__()
        self.embed  = nn.Linear(in_ch, hidden)
        self.layers = nn.ModuleList([SoftPTLayer(hidden) for _ in range(n_layers)])
        self.head   = nn.Sequential(
            nn.Linear(hidden, hidden * 2), nn.ReLU(),
            nn.Linear(hidden * 2, out_dim),
        )

    def _extract(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """(B*K, D_IN), (B*K,) → (B, hidden)"""
        B = x.shape[0] // K_PATCH
        x3d = x.view(B, K_PATCH, -1)                           # (B, K, D_IN)
        pos = x3d[:, :, :3].clone()
        pos = pos - pos.mean(1, keepdim=True)
        pos = pos / pos.std(1, keepdim=True).clamp(min=1e-6)   # normaliza para [-1,1]≈
        h = F.relu(self.embed(x3d))                            # (B, K, hidden)
        for layer in self.layers:
            h = layer(h, pos)
        return h.max(dim=1).values                             # (B, hidden)

    def forward(self, x: torch.Tensor,
                batch: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B*K, D_IN), batch: (B*K,) → z: (B, out_dim)"""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        g = self._extract(x, batch)
        z = self.head(g)
        return F.normalize(z, dim=-1) * z.size(-1) ** 0.5

    def intermediate(self, x: torch.Tensor,
                     batch: torch.Tensor | None = None) -> tuple:
        """→ (z: (B, out_dim), g: (B, hidden))  para feature matching"""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        g = self._extract(x, batch)
        z = self.head(g)
        return F.normalize(z, dim=-1) * z.size(-1) ** 0.5, g


class Generator(nn.Module):
    """MLP residual: z (Z_DIM,) → patch (out_points, out_channels)."""

    def __init__(self, z_dim=Z_DIM, out_points=K_PATCH, out_channels=D_IN):
        super().__init__()
        self.out_points   = out_points
        self.out_channels = out_channels
        self.fc1 = nn.Linear(z_dim,  256)
        self.fc2 = nn.Linear(256,    512)
        self.fc3 = nn.Linear(512,    512)
        self.fc4 = nn.Linear(512,    out_points * out_channels)
        self.res = nn.Linear(z_dim, out_points * out_channels)  # residual direto
        self.bn1 = nn.LayerNorm(256)   # LayerNorm works for single-sample inference
        self.bn2 = nn.LayerNorm(512)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, Z_DIM) → (B, out_points, out_channels)"""
        h = F.relu(self.bn1(self.fc1(z)))
        h = F.relu(self.bn2(self.fc2(h)))
        h = F.relu(self.fc3(h))
        out = self.fc4(h) + self.res(z)
        return out.view(z.size(0), self.out_points, self.out_channels)


class Discriminator(nn.Module):
    """
    BiGAN discriminator: recebe (x, z) como par e retorna escalar WGAN.
    D(x, z): enc(x) → concat(z_x, z) → MLP(spectral_norm) → ℝ

    enc_type='pointnet++' → DiscEncPointNetPP (PointNet++ SSG, spec-normed)
    enc_type='attention'  → DiscEncAttention  (SoftPTLayerSN, Lipschitz limitada)
    """

    def __init__(self, in_channels: int = D_IN, z_dim: int = Z_DIM,
                 enc_type: str = DISC_ENC_DEFAULT):
        super().__init__()
        enc_cls = DISC_ENCODERS.get(enc_type)
        if enc_cls is None:
            raise ValueError(f"enc_type '{enc_type}' inválido. Opções: {list(DISC_ENCODERS)}")
        self.enc = enc_cls(in_channels, 256, k_patch=K_PATCH)
        self.mlp = nn.Sequential(
            spectral_norm(nn.Linear(256 + z_dim, 256)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(256, 128)),          nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(128, 1)),
        )

    def forward(self, x: torch.Tensor, z: torch.Tensor,
                batch: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B*K, D_IN), z: (B, Z_DIM), batch: (B*K,) → (B, 1)"""
        z_x = self.enc(x, batch)             # (B, 256)
        pair = torch.cat([z_x, z], dim=1)    # (B, 256+Z_DIM)
        return self.mlp(pair)                # (B, 1)

    def features(self, x: torch.Tensor, z: torch.Tensor,
                 batch: torch.Tensor | None = None) -> torch.Tensor:
        """Activations intermediárias para feature matching. → (B, 256)"""
        z_x = self.enc(x, batch)
        pair = torch.cat([z_x, z], dim=1)
        h = self.mlp[1](self.mlp[0](pair))
        return h


# ── Funções de treinamento ─────────────────────────────────────────────────────

def gradient_penalty(D: Discriminator, x_real: torch.Tensor, x_fake: torch.Tensor,
                     z_real: torch.Tensor, z_fake: torch.Tensor,
                     batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    WGAN-GP penalty parcial: interpolação no espaço latente do encoder (pós-enc),
    não no espaço de entrada. O create_graph=True passa APENAS pelo MLP head,
    evitando 2ª derivada através do encoder (spectral_norm ou kNN) que causa gnD explosivo.
    """
    B = z_real.size(0)
    alpha = torch.rand(B, 1, device=device)

    # encoder fixo: sem gradientes de 2ª ordem através dele
    with torch.no_grad():
        zx_real = D.enc(x_real, batch)   # (B, 256)
        zx_fake = D.enc(x_fake, batch)   # (B, 256)

    # interpolação no espaço latente (pós-encoder)
    zx_hat = (alpha * zx_real + (1 - alpha) * zx_fake).requires_grad_(True)  # (B, 256)
    z_hat  = (alpha * z_real  + (1 - alpha) * z_fake ).requires_grad_(True)  # (B, Z_DIM)

    pair  = torch.cat([zx_hat, z_hat], dim=1)   # (B, 256+Z_DIM)
    d_hat = D.mlp(pair)                          # (B, 1) — só MLP, sem encoder

    grads_zx, grads_z = torch.autograd.grad(
        outputs=d_hat.sum(), inputs=[zx_hat, z_hat],
        create_graph=True, retain_graph=True)
    # gradientes apenas no espaço latente — sem kNN, sem SVD do spectral_norm
    grad_norm = torch.cat([grads_zx, grads_z], dim=1).norm(2, dim=1)
    return ((grad_norm - 1) ** 2).mean()





# ── Extração de patches ────────────────────────────────────────────────────────

def extract_patches(features: np.ndarray, k: int = K_PATCH,
                    stride: int = PATCH_STRIDE) -> list:
    """
    Extrai patches de k pontos via FPS com passo stride.
    Retorna lista de arrays (k, 16).
    """
    from scipy.spatial import cKDTree
    N = len(features)
    if N < k:
        pad = np.tile(features[:1], (k - N, 1))
        return [np.vstack([features, pad]).astype(np.float32)]

    xyz = features[:, :3]
    tree = cKDTree(xyz)
    centers = []
    remaining = list(range(N))
    rng = np.random.default_rng(42)
    while len(remaining) >= stride:
        idx = rng.choice(remaining)
        centers.append(idx)
        _, nn_idx = tree.query(xyz[idx], k=stride)
        remaining = [i for i in remaining if i not in set(nn_idx.tolist())]

    patches = []
    for c in centers:
        _, nn_idx = tree.query(xyz[c], k=k)
        patches.append(features[nn_idx].astype(np.float32))
    return patches


# ── Anomaly score ──────────────────────────────────────────────────────────────

def anomaly_score(patch: torch.Tensor, E: SoftPTEncoder, G: Generator,
                  D: Discriminator, feat_std: torch.Tensor,
                  kappa: float = 0.1, sf_weight: float = 3.0,
                  gamma: float = 0.05) -> float:
    """
    A(x) = ||( x - G(E(x)) ) / feat_std||²_w  +  κ·||fD(x) - fD(G(E(x)))||²  -  γ·D(x, E(x))

    feat_std: desvio-padrão por feature nas patches de treino (D_IN,) — normaliza a
    reconstrução para que features de baixa variância (ex: scalar_field em nuvens normais)
    contribuam mais quando o crack as desvia.
    sf_weight: peso adicional na col 9 (scalar_field / scalar_R), além da normalização.
    gamma:     peso do score do crítico; D alto = par real (normal), D baixo = anômalo.
    patch: (K, D_IN) — já na GPU.
    """
    E.eval(); G.eval(); D.eval()
    with torch.no_grad():
        batch = torch.zeros(patch.size(0), dtype=torch.long, device=patch.device)
        z_hat = E(patch, batch)                         # (1, Z_DIM)
        x_rec = G(z_hat).squeeze(0)                    # (K, D_IN)

        diff    = (patch - x_rec) / feat_std            # (K, D_IN) normalizado
        weights = torch.ones(D_IN, device=patch.device)
        weights[9] = sf_weight                          # peso extra no scalar_field
        rec_loss  = (weights * diff ** 2).mean().item()

        feat_real = D.features(patch, z_hat, batch)    # (1, 256)
        feat_rec  = D.features(x_rec, z_hat, batch)
        feat_loss = ((feat_real - feat_rec) ** 2).mean().item()

        # sinal: D alto = par real (normal) → -D baixo para normais = score baixo = ok.
        # se treino divergiu (W negativo), o sinal inverte; nesse caso passar gamma=0.0
        d_score = -D(patch, z_hat, batch).mean().item()

    return rec_loss + kappa * feat_loss + gamma * d_score


# ── Training loop ──────────────────────────────────────────────────────────────

def _make_batch(patches_np: list, device: torch.device, p_aug: float,
                rng: np.random.Generator) -> tuple:
    """
    Augmenta patches em numpy (sem GPU), empilha e faz UMA transferência para device.
    Retorna (x_flat, batch_idx): (B*K, D_IN), (B*K,).
    """
    aug = []
    for p in patches_np:
        if rng.random() < p_aug:
            p_aug_np, _ = augment_cloud(
                p.copy(), labels=None,
                rotate_z=True, jitter_std=0.01, scale_range=(0.9, 1.1),
                flip_prob=0.3, dropout_max=0.0, feat_jitter_sf=0.0, rng=rng)
            n = len(p_aug_np)
            if n < K_PATCH:
                p_aug_np = np.vstack([p_aug_np, np.tile(p_aug_np[:1], (K_PATCH - n, 1))])
            elif n > K_PATCH:
                p_aug_np = p_aug_np[:K_PATCH]
            aug.append(p_aug_np.astype(np.float32))
        else:
            aug.append(p.astype(np.float32))
    x = torch.from_numpy(np.stack(aug)).to(device, non_blocking=True)  # 1 transferência
    B = x.size(0)
    x_flat    = x.view(B * K_PATCH, D_IN)
    batch_idx = torch.arange(B, device=device).repeat_interleave(K_PATCH)
    return x_flat, batch_idx


def _vram_str(device: torch.device) -> str:
    if device.type != 'cuda':
        return 'CPU'
    alloc = torch.cuda.memory_allocated(device) / 1024**2
    total = torch.cuda.get_device_properties(device).total_memory / 1024**2
    return f'{alloc:.0f}/{total:.0f} MiB'


def _flag(val: float, ok_hi: float, warn_hi: float) -> str:
    """Status inline por limiar (usa abs). '' ok | ' !' atenção | ' !!' alerta."""
    a = abs(val)
    if a <= ok_hi:   return ''
    if a <= warn_hi: return ' !'
    return ' !!'


def _wflag(w: float) -> str:
    """Status de W: ok se 0–10, atenção se negativo/-5 a 100, alerta fora disso."""
    if -0.5 <= w <= 10:  return ''
    if -5.0 <= w <= 100: return ' !'
    return ' !!'


def _pflag(p: float) -> str:
    """Status de p_aug: ok < 0.65, atenção < 0.85, alerta >= 0.85."""
    if p < 0.65: return ''
    if p < 0.85: return ' !'
    return ' !!'


def _save_training_curves(history: dict, path: str, n_epochs: int) -> None:
    """Salva PNG com curvas de convergência a cada 10 epochs."""
    ep = history['epochs']
    if not ep:
        return

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    fig.suptitle(
        f'SoftPT-BiGAN — Convergência  (epoch {ep[-1]}/{n_epochs})',
        fontsize=13, fontweight='bold',
    )

    _BLUE   = '#2077b4'
    _ORANGE = '#ff7f0e'
    _RED    = '#d62728'

    def _ax(ax, key, title, ylabel, refs=(), ylim=None):
        ax.plot(ep, history[key], color=_BLUE, lw=1.5)
        for val, color, label in refs:
            ax.axhline(val, color=color, lw=0.9, ls='--', label=label)
        if refs:
            ax.legend(fontsize=8, loc='upper right')
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel('Epoch', fontsize=9)
        ax.grid(True, alpha=0.25)

    _ax(axes[0, 0], 'W',    'Wasserstein Distance (W)',         'W')
    _ax(axes[0, 1], 'GP',   'Gradient Penalty (GP)',            'GP',
        refs=[(5, _ORANGE, 'warn=5'), (50, _RED, 'alert=50')])
    _ax(axes[1, 0], 'G',    'Generator Loss (G)',               'G',
        refs=[(5, _ORANGE, 'warn=5'), (20, _RED, 'alert=20')])
    _ax(axes[1, 1], 'gnD',  'Disc. Grad Norm (gnD)',            'gnD',
        refs=[(0.9, _ORANGE, 'ok=0.9'), (1.0, _RED, 'alert=1.0')])
    _ax(axes[2, 0], 'gnGE', 'Gen+Enc Grad Norm (gnGE)',         'gnGE',
        refs=[(0.9, _ORANGE, 'ok=0.9'), (1.0, _RED, 'alert=1.0')])
    _ax(axes[2, 1], 'p_aug','Augmentation Probability (p_aug)', 'p_aug',
        refs=[(0.65, _ORANGE, 'warn=0.65'), (0.85, _RED, 'alert=0.85')],
        ylim=(0, 1.05))

    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def train_bigan(normal_clouds: list, n_epochs: int = PRETRAIN_EP,
                device: torch.device = DEVICE,
                enc_type: str = DISC_ENC_DEFAULT,
                ckpt_dir: str | None = None,
                n_critic: int = N_CRITIC,
                gp_lambda: float = GP_LAMBDA,
                lr_d: float = LR_D,
                max_norm_d: float = 50.0) -> tuple:
    """
    Treina SoftPT-BiGAN em nuvens normais com mini-batching.
    Retorna (E, G, D, feat_std) treinados.
    """
    E = SoftPTEncoder(D_IN, Z_DIM, hidden=PT_HIDDEN, n_layers=3).to(device)
    G = Generator().to(device)
    D = Discriminator(enc_type=enc_type).to(device)

    opt_G = torch.optim.AdamW(list(G.parameters()) + list(E.parameters()),
                               lr=LR_G, betas=(0.0, 0.9), weight_decay=1e-4)
    opt_D = torch.optim.AdamW(D.parameters(), lr=lr_d, betas=(0.0, 0.9), weight_decay=1e-4)
    scheduler_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=n_epochs, eta_min=1e-6)
    scheduler_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=n_epochs, eta_min=1e-6)
    use_amp = device.type == 'cuda'

    start_epoch = 1
    p_aug       = P_AUG_FIXED   # fixo — ADA incompatível com WGAN
    _es_best_W  = float('inf')
    _es_no_imp  = 0
    _empty_hist = lambda: {'epochs': [], 'W': [], 'GP': [], 'G': [],
                           'gnD': [], 'gnGE': [], 'p_aug': []}
    history     = _empty_hist()
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        _ckpt_path = os.path.join(ckpt_dir, 'checkpoint.pt')
        if os.path.exists(_ckpt_path):
            _state = torch.load(_ckpt_path, map_location=device, weights_only=False)
            E.load_state_dict(_state['E'])
            G.load_state_dict(_state['G'])
            D.load_state_dict(_state['D'])
            opt_G.load_state_dict(_state['opt_G'])
            opt_D.load_state_dict(_state['opt_D'])
            if 'sched_G' in _state:
                scheduler_G.load_state_dict(_state['sched_G'])
                scheduler_D.load_state_dict(_state['sched_D'])
            history     = _state.get('history', _empty_hist())
            _es_best_W  = _state.get('es_best_W', float('inf'))
            _es_no_imp  = _state.get('es_no_imp', 0)
            start_epoch = _state['epoch'] + 1
            log.info(f"  Retomando do epoch {_state['epoch']} → "
                     f"continuando epoch {start_epoch}/{n_epochs}")

    if use_amp and hasattr(torch, 'compile'):
        E = torch.compile(E, mode='default')
        G = torch.compile(G, mode='default')
        # D NÃO compilado: gradient_penalty usa create_graph=True (grads 2ª ordem)
        # AOT Autograd do torch.compile faz ops in-place no backward que corrompem
        # o grafo retido → RuntimeError version mismatch. Eager mode resolve.

    all_patches = []
    for cloud in normal_clouds:
        all_patches.extend(extract_patches(cloud['features']))

    # desvio-padrão por feature das patches de treino — usado na normalização do anomaly score
    _feat_arr  = np.concatenate(all_patches, axis=0)          # (N_patches*K, D_IN)
    feat_std_np = _feat_arr.std(axis=0).clip(min=1e-6).astype(np.float32)
    feat_std    = torch.from_numpy(feat_std_np).to(device)    # (D_IN,)

    N          = len(all_patches)
    steps_ep   = N // BATCH_SIZE
    total_steps = n_epochs * steps_ep

    _compiled = use_amp and hasattr(torch, 'compile')
    log.info(f"  SoftPT-BiGAN treino | disc_enc={enc_type} | device={device} | "
             f"AMP={use_amp} | compile=E,G (D=eager) | VRAM={_vram_str(device)}")
    log.info(f"  {N} patches de {len(normal_clouds)} nuvens normais | "
             f"batch={BATCH_SIZE} | {steps_ep} steps/epoch | {n_epochs} epochs "
             f"({total_steps} steps total)")
    log.info(
        "  Status inline: sem marcador=ok  ' !'=atenção  ' !!'=alerta\n"
        "  W(ok 0–10) GP(ok<5 !!=50) G(ok<5 !!=20) gnD/gnGE(ok<0.9 !!=1.0) p_aug(ok<0.65 !!=0.85)"
    )

    rng     = np.random.default_rng(42)
    t_start = time.perf_counter()

    for epoch in range(start_epoch, n_epochs + 1):
        t_ep = time.perf_counter()
        order = rng.permutation(N)
        d_losses, g_losses, w_dists, gp_vals, gnorm_d, gnorm_ge = [], [], [], [], [], []

        step_times = []
        intra_log  = max(1, steps_ep // 4)   # loga 4× dentro da epoch 1

        for step, start in enumerate(range(0, N - BATCH_SIZE + 1, BATCH_SIZE)):
            t_step = time.perf_counter()
            idx = order[start : start + BATCH_SIZE]
            batch_patches = [all_patches[i] for i in idx]
            B = len(batch_patches)

            x_real, bi = _make_batch(batch_patches, device, p_aug, rng)

            # n_critic adaptativo: usa máximo enquanto W > 0.3, reduz para 1 após estabilização
            w_recent       = np.mean(w_dists[-50:]) if len(w_dists) >= 50 else float('inf')
            n_critic_atual = n_critic if w_recent > 0.3 else 1

            # ── Discriminador ────────────────────────────────────────────────
            for _ in range(n_critic_atual):
                z_noise = torch.randn(B, Z_DIM, device=device)
                with torch.no_grad():
                    x_fake = G(z_noise).view(B * K_PATCH, D_IN)
                    z_real = E(x_real, bi)

                D.zero_grad()
                # sem autocast no D — GP usa create_graph=True que exige FP32 puro
                d_r = D(x_real, z_real, bi).mean()
                d_f = D(x_fake, z_noise, bi).mean()
                loss_wgan = -d_r + d_f
                gp     = gradient_penalty(D, x_real, x_fake, z_real, z_noise, bi, device)
                loss_D = loss_wgan + gp_lambda * gp
                loss_D.backward()
                gn_d = nn.utils.clip_grad_norm_(D.parameters(), max_norm=max_norm_d).item()
                opt_D.step()
                d_losses.append(loss_D.item())
                w_dists.append((d_r - d_f).item())
                gp_vals.append(gp.item())
                gnorm_d.append(gn_d)

            # ── Gerador + Encoder (BiGAN) ────────────────────────────────────
            G.zero_grad(); E.zero_grad()
            z_noise = torch.randn(B, Z_DIM, device=device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                x_fake  = G(z_noise).view(B * K_PATCH, D_IN)
                z_real  = E(x_real, bi)
                loss_GE = (D(x_real, z_real, bi) - D(x_fake, z_noise, bi)).mean()
            loss_GE.backward()
            gn_ge = nn.utils.clip_grad_norm_(
                list(G.parameters()) + list(E.parameters()), max_norm=1.0).item()
            opt_G.step()
            g_losses.append(loss_GE.item())
            gnorm_ge.append(gn_ge)

            step_times.append(time.perf_counter() - t_step)

            # progresso intra-epoch apenas na epoch 1
            if epoch == 1 and (step + 1) % intra_log == 0:
                avg_step  = np.mean(step_times)
                rem_steps = steps_ep - (step + 1)
                eta_ep    = time.strftime('%H:%M:%S', time.gmtime(rem_steps * avg_step))
                _w_s  = np.mean(w_dists)
                _gp_s = np.mean(gp_vals)
                log.info(
                    f"  ep{epoch} step {step+1:>4}/{steps_ep} ({(step+1)/steps_ep*100:.0f}%) | "
                    f"{avg_step*1000:.0f} ms/step | "
                    f"ETA epoch: {eta_ep} | "
                    f"W={_w_s:+.4f}{_wflag(_w_s)}  "
                    f"GP={_gp_s:.4f}{_flag(_gp_s, 5, 50)}"
                )

        if epoch % 10 == 0 or epoch == start_epoch:
            ep_sec   = time.perf_counter() - t_ep
            elapsed  = time.perf_counter() - t_start
            done_ep  = epoch - start_epoch + 1
            eta_sec  = (elapsed / done_ep) * (n_epochs - epoch) if done_ep > 0 else 0
            eta_str  = time.strftime('%H:%M:%S', time.gmtime(eta_sec))
            _w  = np.mean(w_dists)
            _gp = np.mean(gp_vals)
            _g  = np.mean(g_losses)
            _gd = np.mean(gnorm_d)
            _gg = np.mean(gnorm_ge)
            log.info(
                f"  Epoch {epoch:>4}/{n_epochs} | "
                f"W={_w:+.4f}{_wflag(_w)}  "
                f"GP={_gp:.4f}{_flag(_gp, 5, 50)}  "
                f"G={_g:+.4f}{_flag(_g, 5, 20)} | "
                f"gnD={_gd:.3f}{_flag(_gd, 0.9, 1.0)}  "
                f"gnGE={_gg:.3f}{_flag(_gg, 0.9, 1.0)} | "
                f"p_aug={p_aug:.3f}{_pflag(p_aug)} | "
                f"lr={opt_G.param_groups[0]['lr']:.2e} | "
                f"{ep_sec:.1f}s/ep  ETA {eta_str} | "
                f"VRAM {_vram_str(device)}"
            )
            history['epochs'].append(epoch)
            history['W'].append(_w)
            history['GP'].append(_gp)
            history['G'].append(_g)
            history['gnD'].append(_gd)
            history['gnGE'].append(_gg)
            history['p_aug'].append(p_aug)
            if ckpt_dir:
                _save_training_curves(
                    history,
                    os.path.join(ckpt_dir, 'training_curves.png'),
                    n_epochs,
                )
        if ckpt_dir and epoch % CKPT_EVERY == 0:
            torch.save({
                'epoch': epoch, 'enc_type': enc_type,
                'E': E.state_dict(), 'G': G.state_dict(), 'D': D.state_dict(),
                'opt_G': opt_G.state_dict(), 'opt_D': opt_D.state_dict(),
                'sched_G': scheduler_G.state_dict(), 'sched_D': scheduler_D.state_dict(),
                'p_aug': p_aug,
                'history': history,
                'es_best_W': _es_best_W, 'es_no_imp': _es_no_imp,
            }, os.path.join(ckpt_dir, 'checkpoint.pt'))

        scheduler_G.step()
        scheduler_D.step()

        # early stopping por platô de W
        _w_ep = np.mean(w_dists)
        if _es_best_W - _w_ep > ES_DELTA:
            _es_best_W = _w_ep
            _es_no_imp = 0
        else:
            _es_no_imp += 1
            if _es_no_imp >= ES_PATIENCE:
                log.info(
                    f"  Early stop epoch {epoch} — "
                    f"W={_w_ep:.4f} sem melhora >{ES_DELTA} há {ES_PATIENCE} epochs"
                )
                break

    total_min = (time.perf_counter() - t_start) / 60
    log.info(f"  Treino concluído em {total_min:.1f} min")
    return E, G, D, feat_std


def evaluate_cloud_gan(cloud: dict, E: SoftPTEncoder, G: Generator,
                       D: Discriminator, device: torch.device,
                       feat_std: torch.Tensor | None = None,
                       gamma: float = 0.0) -> dict | None:
    """Avalia uma nuvem com DGCNN-BiGAN: score por patch → score por ponto → métricas."""
    features = cloud['features']   # (N, 16)
    labels   = cloud['labels']     # (N,) int64
    fname    = cloud.get('filename', '?')

    if labels is None or (labels == 1).sum() < 5:
        log.warning(f"  [eval] {fname} — pulada (< 5 pontos de rachadura)")
        return None

    patches = extract_patches(features)
    N       = len(features)
    n_crack = int((labels == 1).sum())
    log.info(f"  [eval] {fname} | {N} pts ({n_crack} crack, {N-n_crack} normal) | "
             f"{len(patches)} patches")

    scores_sum   = np.zeros(N, dtype=np.float32)
    scores_count = np.zeros(N, dtype=np.float32)

    from scipy.spatial import cKDTree
    tree      = cKDTree(features[:, :3])
    t_eval    = time.perf_counter()
    log_every = max(1, len(patches) // 4)

    if feat_std is None:
        feat_std = torch.ones(D_IN, device=device)

    for pi, patch_np in enumerate(patches):
        x = torch.tensor(patch_np, device=device)
        A = anomaly_score(x, E, G, D, feat_std, gamma=gamma)
        center = patch_np[:, :3].mean(0)
        if (pi + 1) % log_every == 0:
            pct = (pi + 1) / len(patches) * 100
            log.info(f"    patch {pi+1}/{len(patches)} ({pct:.0f}%)  "
                     f"score_atual={A:.5f}  "
                     f"elapsed={time.perf_counter()-t_eval:.1f}s")
        _, nn_idx = tree.query(center, k=K_PATCH)
        scores_sum[nn_idx]   += A
        scores_count[nn_idx] += 1

    scores_count = np.maximum(scores_count, 1)
    point_scores = scores_sum / scores_count

    # diagnóstico: distribuição de scores por label
    crack_s  = point_scores[labels == 1]
    normal_s = point_scores[labels == 0]
    log.info(
        f"  [eval] {fname} | scores — "
        f"crack: μ={crack_s.mean():.4f} σ={crack_s.std():.4f} | "
        f"normal: μ={normal_s.mean():.4f} σ={normal_s.std():.4f} | "
        f"separação: {(crack_s.mean() - normal_s.mean()) / (normal_s.std() + 1e-8):.2f}σ"
    )

    auroc = float(roc_auc_score(labels, point_scores))
    ap    = float(average_precision_score(labels, point_scores))
    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(labels, point_scores)
    f1s = 2 * prec * rec / (prec + rec + 1e-8)
    best_thr = float(thr[np.argmax(f1s[:-1])]) if len(thr) > 0 else 0.5
    preds = (point_scores >= best_thr).astype(np.int64)
    f1 = float(f1_score(labels, preds, zero_division=0))

    return {
        'filename' : cloud.get('filename', '?'),
        'auroc'    : round(auroc, 4),
        'f1'       : round(f1,    4),
        'ap'       : round(ap,    4),
        'n_crack'  : int((labels == 1).sum()),
        'n_normal' : int((labels == 0).sum()),
        # dados de visualização (filtrados antes do CSV)
        'xyz'      : features[:, :3].astype(np.float32),
        'rgb_orig' : features[:, 3:6].astype(np.float32),
        'preds'    : preds,
        'gt_labels': labels,
    }


def run_loco(labeled: list, normals: list,
             device: torch.device = DEVICE,
             enc_type: str = DISC_ENC_DEFAULT,
             ckpt_dir: str | None = None,
             n_epochs: int = PRETRAIN_EP,
             n_critic: int = N_CRITIC,
             max_folds: int = 0,
             gp_lambda: float = GP_LAMBDA,
             lr_d: float = LR_D,
             gamma: float = 0.0,
             max_norm_d: float = 50.0) -> list:
    """LOCO: para cada fold, treina BiGAN nos normais, avalia na nuvem de teste."""
    t_loco = time.perf_counter()

    progress_path = os.path.join(ckpt_dir, 'progress.json') if ckpt_dir else None
    completed     = set()
    results       = []
    if progress_path and os.path.exists(progress_path):
        _prog     = json.loads(open(progress_path).read())
        completed = set(_prog.get('completed', []))
        results   = list(_prog.get('csv_results', []))
        log.info(f"  Retomando: {len(completed)} folds já concluídos — {sorted(completed)}")

    folds_to_run = labeled[:max_folds] if max_folds > 0 else labeled

    for i, test_cloud in enumerate(folds_to_run):
        fname = test_cloud.get('filename', '?')
        log.info(f"{'='*60}")
        log.info(f"Fold {i+1}/{len(folds_to_run)} — {fname}")
        log.info(f"{'='*60}")

        if i in completed:
            log.info(f"  Fold {i+1} já concluído — pulando")
            continue

        t_fold    = time.perf_counter()
        fold_ckpt = os.path.join(ckpt_dir, f'fold_{i:02d}') if ckpt_dir else None
        E, G, D, feat_std = train_bigan(normals, n_epochs=n_epochs, device=device,
                                        enc_type=enc_type, ckpt_dir=fold_ckpt,
                                        n_critic=n_critic, gp_lambda=gp_lambda,
                                        lr_d=lr_d, max_norm_d=max_norm_d)
        r = evaluate_cloud_gan(test_cloud, E, G, D, device, feat_std, gamma=gamma)
        fold_min  = (time.perf_counter() - t_fold) / 60

        if r:
            results.append(r)
            aurocs = [x['auroc'] for x in results]
            f1s    = [x['f1']    for x in results]
            log.info(
                f"  Fold {i+1} resultado | "
                f"AUROC={r['auroc']:.4f}  F1={r['f1']:.4f}  AP={r['ap']:.4f} | "
                f"{fold_min:.1f} min"
            )
            log.info(
                f"  Running avg ({len(results)} folds) | "
                f"AUROC {np.mean(aurocs):.4f}±{np.std(aurocs):.4f}  "
                f"F1 {np.mean(f1s):.4f}±{np.std(f1s):.4f}"
            )
            if progress_path:
                completed.add(i)
                with open(progress_path, 'w') as _fp:
                    json.dump({
                        'completed'  : sorted(completed),
                        'csv_results': [{k: v for k, v in x.items()
                                         if k not in _VIS_KEYS} for x in results],
                    }, _fp, indent=2)
        else:
            log.warning(f"  Fold {i+1} sem resultado válido — pulado")

        elapsed_h  = (time.perf_counter() - t_loco) / 3600
        folds_left = len(folds_to_run) - i - 1
        eta_h      = (elapsed_h / (i + 1)) * folds_left
        log.info(f"  Elapsed {elapsed_h:.2f}h | ETA {eta_h:.2f}h")

    return results


def main():
    parser = argparse.ArgumentParser(description='SoftPT-BiGAN — detecção de rachaduras')
    parser.add_argument(
        '--disc-enc',
        choices=list(DISC_ENCODERS),
        default=DISC_ENC_DEFAULT,
        help=f'Encoder do discriminador (default: {DISC_ENC_DEFAULT})',
    )
    parser.add_argument(
        '--resume', metavar='DIR', default=None,
        help='Diretório de checkpoint para retomar (ex: results_crack_gan/ckpt_attention_...)',
    )
    parser.add_argument(
        '--epochs', type=int, default=100,
        help=f'Epochs de treino por fold (default: 100; completo: {PRETRAIN_EP})',
    )
    parser.add_argument(
        '--n-critic', type=int, default=N_CRITIC,
        help=f'Passos do discriminador por passo do gerador (default: {N_CRITIC})',
    )
    parser.add_argument(
        '--gp-lambda', type=float, default=GP_LAMBDA,
        help=f'Peso do gradient penalty WGAN-GP (default: {GP_LAMBDA})',
    )
    parser.add_argument(
        '--lr-d', type=float, default=LR_D,
        help=f'Learning rate do discriminador (default: {LR_D})',
    )
    parser.add_argument(
        '--gamma', type=float, default=0.0,
        help='Peso do critic score no anomaly_score (default: 0.0)',
    )
    parser.add_argument(
        '--max-norm-d', type=float, default=MAX_NORM_D,
        help=f'clip_grad_norm_ para D (default: {MAX_NORM_D})',
    )
    parser.add_argument(
        '--folds', type=int, default=0,
        help='Número máximo de folds a rodar (0 = todos)',
    )
    args = parser.parse_args()
    enc_type = args.disc_enc

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime('%d%m%Y_%H%M%S')

    ckpt_dir = args.resume
    if ckpt_dir is None:
        ckpt_dir = os.path.join(RESULTS_DIR, f'ckpt_{enc_type}_{ts}')
    os.makedirs(ckpt_dir, exist_ok=True)

    log.info(f"Discriminador enc: {enc_type} | epochs/fold: {args.epochs} | "
             f"n_critic: {args.n_critic} | gp_lambda: {args.gp_lambda} | "
             f"lr_d: {args.lr_d} | max_norm_d: {args.max_norm_d} | "
             f"gamma: {args.gamma} | folds: {args.folds or 'todos'} | ckpt: {ckpt_dir}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(DEVICE)
        log.info(f"GPU: {props.name} | {props.total_memory/1024**2:.0f} MiB VRAM | "
                 f"CUDA {torch.version.cuda}")
    else:
        log.warning("CUDA não disponível — rodando em CPU")

    all_data = load_folder(DATA_TRAIN_BIN)
    labeled  = [d for d in all_data if d.get('has_crack') and d['labels'] is not None]
    normals  = [d for d in all_data if not d.get('has_crack', False)]

    log.info(f"Dataset: {len(labeled)} nuvens com avaria | {len(normals)} normais | "
             f"{len(all_data)} total")
    if labeled:
        crack_pcts = [
            100 * (d['labels'] == 1).sum() / len(d['labels'])
            for d in labeled if d['labels'] is not None
        ]
        log.info(f"  Crack ratio por nuvem: min={min(crack_pcts):.1f}%  "
                 f"max={max(crack_pcts):.1f}%  mean={np.mean(crack_pcts):.1f}%")

    results = run_loco(labeled, normals, enc_type=enc_type,
                       ckpt_dir=ckpt_dir,
                       n_epochs=args.epochs,
                       n_critic=args.n_critic,
                       max_folds=args.folds,
                       gp_lambda=args.gp_lambda,
                       lr_d=args.lr_d,
                       gamma=args.gamma,
                       max_norm_d=args.max_norm_d)
    if not results:
        log.error("Sem resultados")
        return

    aurocs = [r['auroc'] for r in results]
    f1s    = [r['f1']    for r in results]
    print(f"\n{'='*55}")
    print(f"  SoftPT-BiGAN LOCO | AUROC {np.mean(aurocs):.4f}±{np.std(aurocs):.4f} "
          f"| F1 {np.mean(f1s):.4f}±{np.std(f1s):.4f}")
    print(f"{'='*55}")

    # PLY — avarias preditas em vermelho, restante em cor original
    os.makedirs(PLY_DIR, exist_ok=True)
    for r in results:
        if 'xyz' in r:
            save_crack_ply(
                xyz=r['xyz'], rgb_orig=r['rgb_orig'],
                pred_labels=r['preds'],
                out_path=os.path.join(PLY_DIR,
                                      r['filename'].replace('.ply', '_gan.ply')),
                gt_labels=r.get('gt_labels'),
            )
    log.info(f"PLY salvos em: {PLY_DIR}")

    # Gráficos 2D de métricas
    plot_loco_metrics(results, VIS_DIR, 'DGCNN-BiGAN', ts)

    # CSV — filtra arrays numpy antes de escrever
    csv_results = [{k: v for k, v in r.items() if k not in _VIS_KEYS}
                   for r in results]
    csv_path = f'{RESULTS_DIR}/loco_{ts}.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_results[0].keys())
        writer.writeheader()
        writer.writerows(csv_results)
    log.info(f"CSV: {csv_path}")


if __name__ == '__main__':
    main()
