#!/usr/bin/env python3
# DEPRECATED — geração pontual de figura ModelNet40 para o TCC; figura já produzida.
"""
plot_modelnet40.py
------------------
Baixa (se necessário) 3 amostras do ModelNet40 e gera uma figura de 3 painéis
para uso no TCC.

Uso:
    uv run python src/plot_modelnet40.py

Saída:
    texto_latex_v2/figuras/modelnet40_3classes.png   (300 DPI, fundo branco)

Dependências: torch_geometric, matplotlib, numpy  (já no ambiente)
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")           # sem display — roda em WSL/servidor
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registro do subplot 3d)

import torch
from torch_geometric.datasets import ModelNet
from torch_geometric.transforms import SamplePoints, NormalizeScale, Compose

# ── Configuração ──────────────────────────────────────────────────────────────

DATA_ROOT   = Path("/tmp/modelnet40_tcc")
SAVE_PATH   = Path("texto_latex_v2/figuras/modelnet40_3classes.png")
N_POINTS    = 2048          # pontos amostrados por objeto

# Índices de classe no ModelNet40 e rótulos em português
CLASSES = {
    0:  "Avião",     # airplane  — forma plana/horizontal
    8:  "Cadeira",   # chair     — estrutura em ângulo reto
    19: "Luminária", # lamp      — forma cilíndrica/vertical
}

# Ângulo de visão 3D (elevation, azimuth) — idem ao livro "Deep Learning on Graphs"
VIEW = (25, -55)

# Colormap: cor mapeia a coordenada Y (altura) — visualmente informativo
CMAP    = "plasma"
PT_SIZE = 0.6


# ── Download e carga ──────────────────────────────────────────────────────────

def load_dataset() -> ModelNet:
    """Baixa o ModelNet40 via torch_geometric (cache em DATA_ROOT)."""
    transform = Compose([
        SamplePoints(N_POINTS),
        NormalizeScale(),          # normaliza para caber em [-1, 1]
    ])
    print(f"Carregando ModelNet40 (cache: {DATA_ROOT}) ...")
    ds = ModelNet(
        root=str(DATA_ROOT),
        name="40",
        train=True,
        transform=transform,
    )
    print(f"  Dataset: {len(ds)} amostras, {ds.num_classes} classes")
    return ds


def pick_sample(ds: ModelNet, class_idx: int) -> np.ndarray:
    """Retorna a primeira amostra da classe `class_idx` como ndarray (N×3)."""
    for data in ds:
        if int(data.y.item()) == class_idx:
            pts = data.pos.numpy()      # (N, 3)
            return pts
    raise ValueError(f"Classe {class_idx} não encontrada no dataset.")


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_cloud(ax: plt.Axes, pts: np.ndarray, title: str) -> None:
    """Plota uma nuvem de pontos em um eixo 3D com cor por altura."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    # Cor por coordenada Y (altura após NormalizeScale — eixo vertical)
    color_val = y
    norm = plt.Normalize(color_val.min(), color_val.max())
    colors = plt.colormaps[CMAP](norm(color_val))

    ax.scatter(
        x, z, y,               # swap y/z para orientação "em pé"
        c=colors,
        s=PT_SIZE,
        alpha=0.85,
        depthshade=True,
        linewidths=0,
        rasterized=True,       # menor tamanho de PDF ao incluir no LaTeX
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=6)
    ax.set_axis_off()
    ax.view_init(elev=VIEW[0], azim=VIEW[1])

    # Igualar proporção dos eixos manualmente
    max_range = np.max([x.max() - x.min(), y.max() - y.min(), z.max() - z.min()]) / 2
    mid_x = (x.max() + x.min()) / 2
    mid_y = (y.max() + y.min()) / 2
    mid_z = (z.max() + z.min()) / 2
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_z - max_range, mid_z + max_range)
    ax.set_zlim(mid_y - max_range, mid_y + max_range)


def make_figure(samples: dict[str, np.ndarray], save_path: Path) -> None:
    """Gera figura 3-painéis e salva em PNG."""
    fig = plt.figure(figsize=(12, 4.2), facecolor="white")

    for col, (label, pts) in enumerate(samples.items()):
        ax = fig.add_subplot(1, 3, col + 1, projection="3d")
        ax.set_facecolor("white")
        plot_cloud(ax, pts, label)

    plt.suptitle(
        "Exemplos de nuvens de pontos do ModelNet40",
        fontsize=14, y=1.02,
    )
    plt.tight_layout(pad=0.5)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    print(f"\n✅ Figura salva em: {save_path}  ({save_path.stat().st_size // 1024} KB)")
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Plota 3 nuvens ModelNet40 para o TCC")
    parser.add_argument(
        "--out", type=Path,
        default=SAVE_PATH,
        help="Caminho de saída do PNG (padrão: %(default)s)",
    )
    parser.add_argument(
        "--npts", type=int, default=N_POINTS,
        help="Número de pontos amostrados por objeto (padrão: %(default)s)",
    )
    args = parser.parse_args()

    ds = load_dataset()

    samples = {}
    for class_idx, label in CLASSES.items():
        print(f"  Buscando amostra: {label} (classe {class_idx}) ...", end=" ")
        pts = pick_sample(ds, class_idx)
        print(f"{pts.shape[0]} pontos")
        samples[label] = pts

    make_figure(samples, args.out)


if __name__ == "__main__":
    main()
