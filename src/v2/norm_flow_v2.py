"""
NormFlow_v2 — Anomaly detection via Normalizing Flow treinado em nuvens normais.

Abordagem totalmente não supervisionada:
  - Treino: features contextuais de nuvens n_avaria_* (sem fissura, confirmadas)
  - Score: -log_prob por ponto + suavização espacial
  - gt_labels nunca é usado — modelo é 100% não supervisionado

Features por ponto (16D total):
  Base (8D): cols 10-17 — curvature, density, variance, surface_variation,
             lum, sat, z_score, gradient_mag.
             Exclui col 9 (scalar bruto, sofre regime overlap).
             z_score/gradient_mag já capturam contraste local do scalar.
  Contexto (8D): média k-NN (k=15) das mesmas 8 features.
             Captura "como este ponto difere da sua vizinhança" —
             fissuras têm curvatura/variância local anômala vs. região ao redor.

Score final: NLL per-ponto + suavização k-NN → reforça coerência espacial
             (fissuras são regiões contíguas, não pontos isolados).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
import torch.nn as nn
from utils.config import BASE_PATH

# Colunas base: exclui xyz(0-2), rgb(3-5), normals(6-8), scalar_bruto(9)
BASE_COLS    = slice(10, None)   # cols 10-17 = 8 features
K_NEIGHBORS  = 15
N_LAYERS     = 6
HIDDEN_DIM   = 128               # maior que antes: features mais ricas
TRAIN_EPOCHS = 500
BATCH_SIZE   = 4096
LR           = 1e-3
MAX_TRAIN_PTS = 200_000          # por nuvem

_MODEL_PATH  = f'{BASE_PATH}/results_norm_flow/flow.pt'
_SCALER_PATH = f'{BASE_PATH}/results_norm_flow/scaler.npz'

_flow_model  = None
_scaler_mu   = None
_scaler_std  = None


# ── Arquitetura RealNVP ───────────────────────────────────────────────────────

class _MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _CouplingLayer(nn.Module):
    def __init__(self, dim: int, mask_first: bool):
        super().__init__()
        d1 = dim // 2
        d2 = dim - d1
        self.d1 = d1
        self.d2 = d2
        self.mask_first = mask_first
        in_d  = d1 if mask_first else d2
        out_d = d2 if mask_first else d1
        self.scale = _MLP(in_d, out_d)
        self.shift = _MLP(in_d, out_d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = x[:, :self.d1], x[:, self.d1:]
        if self.mask_first:
            s = torch.tanh(self.scale(x1))
            t = self.shift(x1)
            y = torch.cat([x1, x2 * torch.exp(s) + t], dim=1)
            log_det = s.sum(dim=1)
        else:
            s = torch.tanh(self.scale(x2))
            t = self.shift(x2)
            y = torch.cat([x1 * torch.exp(s) + t, x2], dim=1)
            log_det = s.sum(dim=1)
        return y, log_det


class RealNVP(nn.Module):
    def __init__(self, dim: int, n_layers: int = N_LAYERS):
        super().__init__()
        self.dim    = dim
        self.layers = nn.ModuleList([
            _CouplingLayer(dim, mask_first=(i % 2 == 0))
            for i in range(n_layers)
        ])
        self._log2pi = float(np.log(2 * np.pi))

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        log_det = torch.zeros(x.shape[0], device=x.device)
        z = x
        for layer in self.layers:
            z, ld = layer(z)
            log_det += ld
        log_p_z = -0.5 * (z ** 2 + self._log2pi).sum(dim=1)
        return log_p_z + log_det

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -self.log_prob(x).mean()


# ── Extração de features contextuais ─────────────────────────────────────────

def _build_context_feats(features: np.ndarray, k: int = K_NEIGHBORS) -> np.ndarray:
    """
    Constrói features 16D = base(8D) + média_vizinhança(8D).
    A média k-NN captura como o ponto difere do seu contexto local.
    """
    from sklearn.neighbors import NearestNeighbors

    xyz  = features[:, :3].astype(np.float32)
    base = features[:, BASE_COLS].astype(np.float32)   # (N, 8)
    base = np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0)

    # k-NN no espaço xyz
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm='kd_tree', n_jobs=-1)
    nn.fit(xyz)
    _, idx = nn.kneighbors(xyz)
    idx = idx[:, 1:]           # exclui o próprio ponto

    neigh_mean = base[idx].mean(axis=1)          # (N, 8)

    return np.concatenate([base, neigh_mean], axis=1).astype(np.float32)  # (N, 16)


def _smooth_scores(scores: np.ndarray, xyz: np.ndarray,
                   k: int = K_NEIGHBORS) -> np.ndarray:
    """
    Suaviza scores com média k-NN no espaço 3D.
    Fissuras são regiões contíguas: pontuar a vizinhança amplifica o sinal.
    """
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1, algorithm='kd_tree', n_jobs=-1)
    nn.fit(xyz.astype(np.float32))
    _, idx = nn.kneighbors(xyz.astype(np.float32))
    idx = idx[:, 1:]
    return scores[idx].mean(axis=1).astype(np.float32)


# ── Normalização ──────────────────────────────────────────────────────────────

def _normalize(feats: np.ndarray) -> np.ndarray:
    return ((feats - _scaler_mu) / (_scaler_std + 1e-8)).astype(np.float32)


# ── Treino ────────────────────────────────────────────────────────────────────

def build_flow(normal_clouds: list, device: torch.device,
               epochs: int = TRAIN_EPOCHS) -> None:
    """
    Treina o RealNVP em features contextuais das nuvens normais.
    normal_clouds: lista de dicts com 'features' (n_avaria_*, has_crack=False).
    """
    global _flow_model, _scaler_mu, _scaler_std

    parts = []
    for i, cloud in enumerate(normal_clouds):
        feats = cloud['features']
        print(f"    [NormFlow] Preparando nuvem {i+1}/{len(normal_clouds)}: "
              f"{cloud['filename']}  ({len(feats):,} pts)")
        ctx = _build_context_feats(feats)
        if len(ctx) > MAX_TRAIN_PTS:
            idx = np.random.choice(len(ctx), MAX_TRAIN_PTS, replace=False)
            ctx = ctx[idx]
        parts.append(ctx)

    data = np.concatenate(parts, axis=0)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    mu  = data.mean(axis=0)
    std = data.std(axis=0)
    data_n = ((data - mu) / (std + 1e-8)).astype(np.float32)

    dim = data_n.shape[1]
    print(f"    [NormFlow] Treinando em {len(data):,} pts  dim={dim}  epochs={epochs}")

    model = RealNVP(dim).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tensor     = torch.tensor(data_n, dtype=torch.float32)
    n          = len(tensor)
    best_loss  = float('inf')
    best_state = None

    for ep in range(epochs):
        model.train()
        idx   = torch.randperm(n)[:BATCH_SIZE]
        batch = tensor[idx].to(device)
        loss  = model(batch)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if loss.item() < best_loss:
            best_loss  = loss.item()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (ep + 1) % 100 == 0:
            print(f"    [NormFlow] ep {ep+1:4d}/{epochs}  NLL={loss.item():.4f}")

    model.load_state_dict(best_state)
    model.eval()

    os.makedirs(os.path.dirname(_MODEL_PATH), exist_ok=True)
    torch.save({'state_dict': best_state, 'dim': dim}, _MODEL_PATH)
    np.savez(_SCALER_PATH, mu=mu, std=std)

    _flow_model = model
    _scaler_mu  = mu
    _scaler_std = std

    print(f"    [NormFlow] Concluído — melhor NLL={best_loss:.4f}")
    print(f"    [NormFlow] Modelo salvo em {_MODEL_PATH}")


# ── Carregamento lazy ─────────────────────────────────────────────────────────

def _load_flow(device: torch.device) -> RealNVP:
    global _flow_model, _scaler_mu, _scaler_std

    if _flow_model is not None:
        return _flow_model.to(device)

    if not os.path.exists(_MODEL_PATH):
        raise FileNotFoundError(
            f"Modelo NormFlow não encontrado em {_MODEL_PATH}. "
            "Chame build_flow(normal_clouds, device) antes de score_cloud()."
        )

    ckpt   = torch.load(_MODEL_PATH, map_location=device, weights_only=True)
    scaler = np.load(_SCALER_PATH)

    model = RealNVP(ckpt['dim']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    _flow_model = model
    _scaler_mu  = scaler['mu']
    _scaler_std = scaler['std']

    return _flow_model


# ── Interface pública ─────────────────────────────────────────────────────────

def score_cloud(features: np.ndarray, device: torch.device,
                gt_labels: np.ndarray | None = None, **_) -> np.ndarray:
    """
    Anomaly score por ponto: maior = mais provável crack.
    gt_labels ignorado — modelo não supervisionado.
    """
    model = _load_flow(device)

    xyz = features[:, :3].astype(np.float32)
    ctx = _build_context_feats(features)
    ctx_n = _normalize(ctx)

    # Score via NLL em batches (nuvens grandes podem não caber na GPU)
    SCORE_BATCH = 65536
    nll_parts = []
    t_all = torch.tensor(ctx_n, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(t_all), SCORE_BATCH):
            batch = t_all[start:start + SCORE_BATCH].to(device)
            lp    = model.log_prob(batch).cpu().numpy()
            nll_parts.append(-lp)
    nll = np.concatenate(nll_parts)

    # Suavização espacial: média k-NN nos scores
    nll_smooth = _smooth_scores(nll, xyz)

    # Calibração: min-max percentil (robusto a outliers extremos)
    p2, p98 = np.percentile(nll_smooth, 2), np.percentile(nll_smooth, 98)
    scores = np.clip((nll_smooth - p2) / (p98 - p2 + 1e-8), 0.0, 1.0)

    return scores.astype(np.float32)


def train_global(train_data: list, device: torch.device,
                 epochs: int = 200) -> tuple:
    """Treina RealNVP em pontos normais de TODAS as nuvens.

    Normal = nuvens n_avaria inteiras + pontos label=0 das avaria (GT).
    Pontos label=1 (crack) são excluídos — serão anomalias naturais para o flow.
    Retorna (model, mu, std) sem salvar em disco (para uso no loop LOCO).
    """
    parts = []
    for d in train_data:
        feats = d['features']
        if d['has_crack']:
            # inclui apenas pontos normais confirmados pelo GT
            normal_mask = (d['labels'] == 0)
            if normal_mask.sum() < K_NEIGHBORS + 1:
                continue
            feats = feats[normal_mask]
        ctx = _build_context_feats(feats)
        if len(ctx) > MAX_TRAIN_PTS:
            idx = np.random.choice(len(ctx), MAX_TRAIN_PTS, replace=False)
            ctx = ctx[idx]
        parts.append(ctx)

    data = np.concatenate(parts, axis=0)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    mu = data.mean(axis=0)
    std = data.std(axis=0)
    data_n = ((data - mu) / (std + 1e-8)).astype(np.float32)

    dim = data_n.shape[1]
    model = RealNVP(dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tensor = torch.tensor(data_n, dtype=torch.float32)
    n = len(tensor)
    best_loss = float('inf')
    best_state = None

    for _ in range(epochs):
        model.train()
        idx = torch.randperm(n)[:BATCH_SIZE]
        batch = tensor[idx].to(device)
        loss = model(batch)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, mu, std


def score_global(model_tuple: tuple, features: np.ndarray,
                 device: torch.device) -> np.ndarray:
    model, mu, std = model_tuple
    xyz = features[:, :3].astype(np.float32)
    ctx = _build_context_feats(features)
    ctx_n = ((ctx - mu) / (std + 1e-8)).astype(np.float32)

    t_all = torch.tensor(ctx_n, dtype=torch.float32)
    nll_parts = []
    with torch.no_grad():
        for start in range(0, len(t_all), 65536):
            batch = t_all[start:start + 65536].to(device)
            lp = model.log_prob(batch).cpu().numpy()
            nll_parts.append(-lp)
    nll = np.concatenate(nll_parts)

    nll_smooth = _smooth_scores(nll, xyz)
    p2, p98 = np.percentile(nll_smooth, 2), np.percentile(nll_smooth, 98)
    scores = np.clip((nll_smooth - p2) / (p98 - p2 + 1e-8), 0.0, 1.0)
    return scores.astype(np.float32)
