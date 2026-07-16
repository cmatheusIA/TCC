"""
Encoder do discriminador — variante SoftPT com atenção geométrica.

Usa SoftPTLayerSN: versão de SoftPTLayer (Zhao et al. ICCV 2021) com
spectral_norm em todos os nn.Linear, mantendo a constante de Lipschitz
limitada para que WGAN-GP compute gradientes de 2ª ordem corretamente.

Trade-off vs. PointNet:
  + Discriminador mais expressivo (capta geometria local via atenção)
  - Custo computacional maior (tensor B×K×K×C na atenção)
  - Lipschitz não é exatamente 1 (softmax não é 1-Lip), mas é limitada
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from utils.config import INPUT_DIM

D_IN     = INPUT_DIM
K_PATCH  = 64
PT_HIDDEN = 64


class SoftPTLayerSN(nn.Module):
    """
    SoftPTLayer com spectral_norm em todos os nn.Linear.

    Idêntico ao SoftPTLayer do crack_gan.py em lógica, mas com restrição
    de Lipschitz via spectral_norm para uso seguro no discriminador WGAN-GP.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.norm     = nn.LayerNorm(dim)
        self.to_q     = spectral_norm(nn.Linear(dim, dim, bias=False))
        self.to_k     = spectral_norm(nn.Linear(dim, dim, bias=False))
        self.to_v     = spectral_norm(nn.Linear(dim, dim, bias=False))
        self.pos_enc  = nn.Sequential(
            spectral_norm(nn.Linear(3, dim)), nn.ReLU(),
            spectral_norm(nn.Linear(dim, dim)),
        )
        self.attn_mlp = nn.Sequential(
            spectral_norm(nn.Linear(dim, dim)), nn.ReLU(),
            spectral_norm(nn.Linear(dim, dim)),
        )
        self.log_sigma = nn.Parameter(torch.zeros(1))
        self.proj      = spectral_norm(nn.Linear(dim, dim))

    def forward(self, feat: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """feat: (B, K, C), pos: (B, K, 3) → (B, K, C) com residual"""
        B, K, C = feat.shape
        h = self.norm(feat)
        q, k, v = self.to_q(h), self.to_k(h), self.to_v(h)

        rel   = pos.unsqueeze(2) - pos.unsqueeze(1)             # (B, K, K, 3)
        delta = self.pos_enc(rel)                               # (B, K, K, C)

        q_e = q.unsqueeze(2).expand(B, K, K, C)
        k_e = k.unsqueeze(1).expand(B, K, K, C)

        attn   = self.attn_mlp(q_e - k_e + delta)              # (B, K, K, C)
        dist2  = (rel ** 2).sum(-1, keepdim=True)               # (B, K, K, 1)
        sigma2 = self.log_sigma.exp().pow(2) + 1e-6
        w      = torch.softmax(attn - dist2 / sigma2, dim=2)   # (B, K, K, C)

        v_e = v.unsqueeze(1).expand(B, K, K, C) + delta
        y   = (w * v_e).sum(dim=2)                             # (B, K, C)
        return feat + self.proj(y)


class DiscEncAttention(nn.Module):
    """
    Encoder com atenção geométrica spec-normed para o discriminador BiGAN.
    x: (B*K, D_IN) → (B, out_dim)

    Pipeline: SN·embed → 2× SoftPTLayerSN → max-pool → SN·MLP
    """

    def __init__(self, in_ch: int = D_IN, out_dim: int = 256,
                 hidden: int = PT_HIDDEN, n_layers: int = 2, k_patch: int = K_PATCH):
        super().__init__()
        self.k_patch = k_patch
        self.embed  = spectral_norm(nn.Linear(in_ch, hidden))
        self.layers = nn.ModuleList([SoftPTLayerSN(hidden) for _ in range(n_layers)])
        self.head   = nn.Sequential(
            spectral_norm(nn.Linear(hidden, hidden * 2)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(hidden * 2, out_dim)),
        )

    def forward(self, x: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B*K, D_IN), batch: (B*K,) → (B, out_dim)"""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        B = x.shape[0] // self.k_patch

        x3d = x.view(B, self.k_patch, -1)
        pos  = x3d[:, :, :3].clone()
        pos  = pos - pos.mean(1, keepdim=True)
        pos  = pos / pos.std(1, keepdim=True).clamp(min=1e-6)

        h = F.leaky_relu(self.embed(x3d), 0.2)                 # (B, K, hidden)
        for layer in self.layers:
            h = layer(h, pos)
        h = h.max(dim=1).values                                # (B, hidden)
        return self.head(h)                                    # (B, out_dim)
