"""
Encoder do discriminador — variante PointNet++ SSG (Single-Scale Grouping).

Qi et al. NeurIPS 2017 arXiv:1706.02413

Hierarquia:
  SA1: FPS(npoint=16) + KNN(nsample=16) + shared MLP → (B, 16, 128)
  SA2: FPS(npoint=4)  + KNN(nsample=4)  + shared MLP → (B, 4,  256)
  Global max-pool + SN·head → (B, out_dim)

Todos os MLPs usam spectral_norm.
FPS e KNN são executados com torch.no_grad (índices detached);
a agregação de features permanece diferenciável para WGAN-GP.
"""
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

from utils.config import INPUT_DIM

D_IN    = INPUT_DIM
K_PATCH = 64


class SetAbstraction(nn.Module):
    """
    PointNet++ Set Abstraction layer (SSG).
    FPS → KNN grouping → shared MLP(SN) → max-pool.
    """

    def __init__(self, npoint: int, nsample: int, in_ch: int, mlp_channels: list[int]):
        super().__init__()
        self.npoint  = npoint
        self.nsample = nsample

        layers = []
        prev = in_ch + 3        # +3 para xyz relativo ao centróide
        for ch in mlp_channels:
            layers += [spectral_norm(nn.Linear(prev, ch)), nn.LeakyReLU(0.2)]
            prev = ch
        self.mlp = nn.Sequential(*layers)

    # ── índices (sem gradiente) ───────────────────────────────────────────────

    @staticmethod
    @torch.no_grad()
    def _fps(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
        """Farthest Point Sampling. xyz: (B, N, 3) → (B, npoint) índices."""
        B, N, _ = xyz.shape
        device   = xyz.device
        selected = torch.zeros(B, npoint, dtype=torch.long, device=device)
        dist     = torch.full((B, N), float('inf'), device=device)
        farthest = torch.randint(0, N, (B,), device=device)
        bidx     = torch.arange(B, device=device)
        for i in range(npoint):
            selected[:, i] = farthest
            c    = xyz[bidx, farthest].unsqueeze(1)     # (B, 1, 3)
            d    = ((xyz - c) ** 2).sum(-1)             # (B, N)
            dist = torch.minimum(dist, d)
            farthest = dist.argmax(dim=1)
        return selected                                 # (B, npoint)

    @staticmethod
    @torch.no_grad()
    def _knn(xyz: torch.Tensor, cent: torch.Tensor, nsample: int) -> torch.Tensor:
        """K-NN. xyz: (B,N,3), cent: (B,M,3) → (B,M,K) índices."""
        diff  = cent.unsqueeze(2) - xyz.unsqueeze(1)    # (B, M, N, 3)
        dist2 = (diff ** 2).sum(-1)                     # (B, M, N)
        _, idx = dist2.topk(nsample, dim=-1, largest=False)
        return idx                                      # (B, M, nsample)

    # ── gather diferenciável ──────────────────────────────────────────────────

    @staticmethod
    def _gather(feat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """feat: (B, N, C), idx: (B, M, K) → (B, M, K, C)"""
        B, N, C = feat.shape
        M, K    = idx.shape[1], idx.shape[2]
        offset  = torch.arange(B, device=feat.device) * N      # (B,)
        flat    = (idx + offset.view(B, 1, 1)).reshape(-1)      # (B*M*K,)
        return feat.reshape(B * N, C)[flat].view(B, M, K, C)

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, xyz: torch.Tensor,
                feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        xyz:  (B, N, 3)
        feat: (B, N, C)
        → cent_xyz: (B, npoint, 3),  new_feat: (B, npoint, mlp[-1])
        """
        B = xyz.size(0)
        bidx = torch.arange(B, device=xyz.device)

        cent_idx = self._fps(xyz, self.npoint)                  # (B, npoint)
        cent_xyz = xyz[bidx.unsqueeze(1), cent_idx]             # (B, npoint, 3)

        nn_idx       = self._knn(xyz, cent_xyz, self.nsample)   # (B, npoint, nsample)
        grouped_xyz  = self._gather(xyz,  nn_idx)               # (B, npoint, nsample, 3)
        grouped_feat = self._gather(feat, nn_idx)               # (B, npoint, nsample, C)

        grouped_xyz = grouped_xyz - cent_xyz.unsqueeze(2)       # coord relativa

        inp      = torch.cat([grouped_xyz, grouped_feat], dim=-1)  # (B, npoint, nsample, 3+C)
        h        = self.mlp(inp)                                   # (B, npoint, nsample, out)
        new_feat = h.max(dim=2).values                             # (B, npoint, out)

        return cent_xyz, new_feat


class DiscEncPointNetPP(nn.Module):
    """
    PointNet++ SSG encoder para o discriminador BiGAN.
    x: (B*K, D_IN) → (B, out_dim)

    SA1: npoint=16, nsample=16, mlp=[64, 128]  → (B, 16, 128)
    SA2: npoint=4,  nsample=4,  mlp=[128, 256] → (B,  4, 256)
    Global max-pool + SN·head                  → (B, out_dim)
    """

    def __init__(self, in_ch: int = D_IN, out_dim: int = 256, k_patch: int = K_PATCH):
        super().__init__()
        self.k_patch = k_patch
        self.sa1  = SetAbstraction(16, 16, in_ch, [64, 128])
        self.sa2  = SetAbstraction(4,   4, 128,   [128, 256])
        self.head = nn.Sequential(
            spectral_norm(nn.Linear(256, 256)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(256, out_dim)),
        )

    def forward(self, x: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B*K, D_IN), batch: (B*K,) → (B, out_dim)"""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        B = x.shape[0] // self.k_patch

        x3d = x.view(B, self.k_patch, -1)                           # (B, K, D_IN)
        xyz = x3d[:, :, :3].clone()
        xyz = xyz - xyz.mean(1, keepdim=True)
        xyz = xyz / xyz.std(1, keepdim=True).clamp(min=1e-6)

        xyz1, feat1 = self.sa1(xyz,  x3d)                      # (B, 16, 3), (B, 16, 128)
        _,    feat2 = self.sa2(xyz1, feat1)                     # (B, 4, 256)

        h = feat2.max(dim=1).values                             # (B, 256)
        return self.head(h)                                     # (B, out_dim)
