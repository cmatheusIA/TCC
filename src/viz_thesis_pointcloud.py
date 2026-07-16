"""
Visualizações de nuvem de pontos para o TCC — Open3D headless.

_cmp.ply: TP=verde, FP=vermelho, FN=azul, TN=cinza.
Câmera: PCA rotation — alinha normal da superfície com Z, Open3D renderiza frontal.
"""

import os
import csv
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

# ─────────────────────── caminhos ──────────────────────────
EVAL_DIR = "/home/cmatheus/projects/TCC/results_v2/eval_visual_global"
OUT_DIR  = "/home/cmatheus/projects/TCC/results_v2/viz_thesis"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────── parâmetros visuais ────────────────────
RENDER_W, RENDER_H = 800, 600
POINT_SIZE = 4.0
TN_KEEP    = 0.12   # fração de TN exibidos para reduzir oclusão

# cores canônicas dos _cmp.ply (float64 em [0,1])
C_TP = np.array([0,   200,  0  ], dtype=np.float64) / 255
C_FP = np.array([255,  50, 50  ], dtype=np.float64) / 255
C_FN = np.array([50,  100, 255 ], dtype=np.float64) / 255
C_TN = np.array([160, 160, 160 ], dtype=np.float64) / 255

# PIL: fundo e textos (branco para impressão)
CANVAS_BG    = (245, 245, 245)
LABEL_COLOR  = (30,  30,  30)
TITLE_COLOR  = (10,  10,  10)
METRIC_COLOR = (0,   120,  0)
FONT_BOLD    = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG     = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

MODELS_ORDERED = [
    "GMMScalar_global",
    "GMM-AE_global",
    "GMM-VAE_global",
    "PTv3_global",
    "ScalarGAT_global",
    "NormFlow_global",
    "ScalarMAE_global",
    "MemBank_global",
]
MODEL_LABELS = {
    "GMMScalar_global": "GMMScalar",
    "GMM-AE_global":    "GMM-AE",
    "GMM-VAE_global":   "GMM-VAE",
    "PTv3_global":      "PTv3",
    "ScalarGAT_global": "ScalarGAT",
    "NormFlow_global":  "NormFlow",
    "ScalarMAE_global": "ScalarMAE",
    "MemBank_global":   "MemBank",
}


# ─────────────────────── I/O ───────────────────────────────

def load_eval_csv():
    path = os.path.join(EVAL_DIR, "eval_visual_global_21052026_211946.csv")
    with open(path) as f:
        return list(csv.DictReader(f))


def load_and_prepare_pcd(path):
    """
    Carrega _cmp.ply, subsamplea TN, rotaciona via PCA
    (normal -> Z, maior variância -> X) para câmera frontal automática.
    Retorna PointCloud pronto para render.
    """
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)   # float64, [0,1]

    # classifica TN pelo intervalo de cor
    is_tn = (np.abs(colors - C_TN) < 0.18).all(1)

    # subsampla TN
    rng = np.random.default_rng(42)
    tn_idx    = np.where(is_tn)[0]
    crack_idx = np.where(~is_tn)[0]
    n_keep = max(1, int(len(tn_idx) * TN_KEEP))
    keep_tn = rng.choice(tn_idx, size=n_keep, replace=False)
    keep = np.sort(np.concatenate([keep_tn, crack_idx]))

    pts_sub    = pts[keep]
    colors_sub = colors[keep]

    # PCA: rotaciona para câmera frontal
    # Vt[0]=maior variância (X), Vt[1]=Y, Vt[2]=normal (Z)
    center = pts.mean(0)
    _, _, Vt = np.linalg.svd(pts - center, full_matrices=False)
    pts_rot = ((pts_sub - center) @ Vt.T).astype(np.float64)

    # garante que o Z médio dos pontos de crack seja negativo
    # (câmera olha de cima, +Z) — se não for, inverte Z
    if len(crack_idx) > 0:
        z_crack = pts_rot[np.isin(keep, crack_idx)][..., 2]
        # se crack está do lado positivo do Z, flipa
        if z_crack.mean() > 0:
            pts_rot[:, 2] *= -1

    pcd_out = o3d.geometry.PointCloud()
    pcd_out.points = o3d.utility.Vector3dVector(pts_rot)
    pcd_out.colors = o3d.utility.Vector3dVector(colors_sub)
    return pcd_out


# ───────────────────── render único ────────────────────────

def render_pcd(pcd):
    """Renderiza PointCloud em headless, retorna numpy uint8 (H, W, 3)."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=RENDER_W, height=RENDER_H)
    vis.add_geometry(pcd)
    vis.get_render_option().point_size = POINT_SIZE
    vis.update_renderer()
    vis.poll_events()
    vis.update_renderer()
    img = vis.capture_screen_float_buffer(do_render=True)
    arr = (np.asarray(img) * 255).astype(np.uint8)
    vis.destroy_window()
    return arr


def render_model(model, avaria_id):
    """Carrega e renderiza _cmp.ply de um modelo; retorna array ou None."""
    path = os.path.join(EVAL_DIR, model, f"{avaria_id}_cmp.ply")
    if not os.path.exists(path):
        return None
    pcd = load_and_prepare_pcd(path)
    return render_pcd(pcd)


# ─────────────────── composição PIL ────────────────────────

def get_font(bold=False, size=14):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
    except Exception:
        return ImageFont.load_default()


def make_legend(width):
    """Barra de legenda horizontal."""
    items = [
        ("TP — Verdadeiro Positivo", (0,   180,  0)),
        ("FP — Falso Positivo",      (220,  40, 40)),
        ("FN — Falso Negativo",      (40,   80, 220)),
        ("TN — Verdadeiro Negativo", (160, 160, 160)),
    ]
    h = 36
    img = Image.new("RGB", (width, h), CANVAS_BG)
    draw = ImageDraw.Draw(img)
    font = get_font(size=12)
    x = 16
    step = width // len(items)
    for i, (label, color) in enumerate(items):
        cx = i * step + 16
        draw.rectangle([cx, 10, cx + 16, 26], fill=color)
        draw.text((cx + 22, 10), label, fill=LABEL_COLOR, font=font)
    return img


def add_caption(render_arr, model_label, f1=None, auroc=None):
    """Adiciona faixa de texto abaixo do render."""
    h_cap = 50
    w = render_arr.shape[1]
    cap = Image.new("RGB", (w, h_cap), (230, 230, 230))
    draw = ImageDraw.Draw(cap)
    draw.text((8, 4),  model_label,           fill=TITLE_COLOR,  font=get_font(bold=True, size=16))
    if f1 is not None and auroc is not None:
        metrics = f"F1={f1:.3f}   AUROC={auroc:.3f}"
        draw.text((8, 26), metrics, fill=METRIC_COLOR, font=get_font(size=13))
    out = Image.new("RGB", (w, render_arr.shape[0] + h_cap), CANVAS_BG)
    out.paste(Image.fromarray(render_arr), (0, 0))
    out.paste(cap, (0, render_arr.shape[0]))
    return np.asarray(out)


def hstack(arrays, gap=6):
    h = max(a.shape[0] for a in arrays)
    strips = []
    for a in arrays:
        img = Image.fromarray(a)
        if img.size[1] != h:
            img = img.resize((img.size[0], h), Image.LANCZOS)
        strips.append(np.asarray(img))
        strips.append(np.full((h, gap, 3), CANVAS_BG, dtype=np.uint8))
    return np.concatenate(strips[:-1], axis=1)


def vstack(arrays, gap=8):
    w = max(a.shape[1] for a in arrays)
    strips = []
    for a in arrays:
        img = Image.fromarray(a)
        if img.size[0] != w:
            img = img.resize((w, img.size[1]), Image.LANCZOS)
        strips.append(np.asarray(img))
        strips.append(np.full((gap, w, 3), CANVAS_BG, dtype=np.uint8))
    return np.concatenate(strips[:-1], axis=0)


def add_title(arr, text, height=44):
    w = arr.shape[1]
    bar = Image.new("RGB", (w, height), (220, 220, 220))
    draw = ImageDraw.Draw(bar)
    draw.text((w // 2, height // 2), text, fill=TITLE_COLOR,
              font=get_font(bold=True, size=18), anchor="mm")
    out = Image.new("RGB", (w, height + arr.shape[0]), CANVAS_BG)
    out.paste(bar, (0, 0))
    out.paste(Image.fromarray(arr), (0, height))
    return np.asarray(out)


def finalize_and_save(arr, filename):
    legend = make_legend(arr.shape[1])
    out = Image.new("RGB", (arr.shape[1], arr.shape[0] + legend.height), CANVAS_BG)
    out.paste(Image.fromarray(arr), (0, 0))
    out.paste(legend, (0, arr.shape[0]))
    path = os.path.join(OUT_DIR, filename)
    out.save(path, dpi=(300, 300))
    kb = os.path.getsize(path) // 1024
    print(f"  -> {filename}  ({kb} KB)")
    return path


# ─────────────────────── figuras ───────────────────────────

def fig_model_comparison(avaria_id, models, rows_csv, out_name, title=None):
    """Grade horizontal: mesmo avaria, múltiplos modelos."""
    avaria_file = f"{avaria_id}.ply"
    row = next((r for r in rows_csv if r["filename"] == avaria_file), None)

    panels = []
    for model in models:
        arr = render_model(model, avaria_id)
        if arr is None:
            continue
        f1    = float(row[f"{model}_f1"])    if row else None
        auroc = float(row[f"{model}_auroc"]) if row else None
        arr = add_caption(arr, MODEL_LABELS[model], f1, auroc)
        panels.append(arr)

    if not panels:
        return

    composed = hstack(panels)
    av_num = avaria_id.split("_")[1]
    t = title or f"Avaria {av_num} — comparação entre modelos"
    composed = add_title(composed, t)
    finalize_and_save(composed, out_name)


def fig_avarias_grid(model, avaria_ids, rows_csv, ncols, out_name, title=None):
    """Grade de avarias para um único modelo."""
    cells = []
    for avaria_id in avaria_ids:
        arr = render_model(model, avaria_id)
        if arr is None:
            continue
        avaria_file = f"{avaria_id}.ply"
        row = next((r for r in rows_csv if r["filename"] == avaria_file), None)
        f1 = float(row[f"{model}_f1"]) if row else None
        av_num = avaria_id.split("_")[1]
        arr = add_caption(arr, f"Avaria {av_num}", f1, None)
        cells.append(arr)

    if not cells:
        return

    rows_img = []
    for i in range(0, len(cells), ncols):
        chunk = cells[i:i + ncols]
        while len(chunk) < ncols:
            h, w = chunk[0].shape[:2]
            chunk.append(np.full((h, w, 3), CANVAS_BG, dtype=np.uint8))
        rows_img.append(hstack(chunk))

    composed = vstack(rows_img)
    t = title or f"{MODEL_LABELS[model]} — resultados por nuvem"
    composed = add_title(composed, t)
    finalize_and_save(composed, out_name)


def fig_best_worst(model, rows_csv, n_each, out_name):
    """Linha superior: N melhores casos. Linha inferior: N piores casos."""
    f1_key = f"{model}_f1"
    ranked = sorted(
        [(r["filename"].replace(".ply", ""), float(r[f1_key]))
         for r in rows_csv if f1_key in r],
        key=lambda x: x[1]
    )
    best  = [a for a, _ in ranked[-n_each:]][::-1]
    worst = [a for a, _ in ranked[:n_each]]

    def render_row(avaria_ids):
        cells = []
        for avaria_id in avaria_ids:
            arr = render_model(model, avaria_id)
            if arr is None:
                continue
            row = next((r for r in rows_csv if r["filename"] == f"{avaria_id}.ply"), None)
            f1 = float(row[f1_key]) if row else None
            arr = add_caption(arr, f"Avaria {avaria_id.split('_')[1]}", f1, None)
            cells.append(arr)
        return hstack(cells) if cells else None

    row_best  = render_row(best)
    row_worst = render_row(worst)
    if row_best is None or row_worst is None:
        return

    row_best  = add_title(row_best,  f"Melhores casos — {MODEL_LABELS[model]}", height=34)
    row_worst = add_title(row_worst, f"Piores casos — {MODEL_LABELS[model]}",   height=34)
    composed  = vstack([row_best, row_worst])
    finalize_and_save(composed, out_name)


# ─────────────────────── main ──────────────────────────────

def main():
    rows_csv = load_eval_csv()

    # ranking por F1 do GMMScalar
    ranked_gmm = sorted(
        [(r["filename"].replace(".ply", ""), float(r["GMMScalar_global_f1"]))
         for r in rows_csv],
        key=lambda x: x[1]
    )

    top4   = ["GMMScalar_global", "GMM-AE_global", "GMM-VAE_global", "PTv3_global"]
    all_m  = MODELS_ORDERED

    # ── Fig 1: avaria_36 (caso motivador) — top-4 modelos ──
    print("[Fig 1] avaria_36, top-4...")
    fig_model_comparison("avaria_36", top4, rows_csv, "fig1_avaria36_top4.png")

    # ── Fig 2: avaria_36 — todos os modelos ──
    print("[Fig 2] avaria_36, todos...")
    fig_model_comparison("avaria_36", all_m, rows_csv, "fig2_avaria36_all.png")

    # ── Fig 3: melhor avaria GMMScalar — todos os modelos ──
    best_av = ranked_gmm[-1][0]
    print(f"[Fig 3] melhor avaria ({best_av}), todos...")
    fig_model_comparison(best_av, all_m, rows_csv,
                         f"fig3_{best_av}_all.png",
                         title=f"Avaria {best_av.split('_')[1]} (melhor caso) — todos os modelos")

    # ── Fig 4: pior avaria GMMScalar — todos os modelos ──
    worst_av = ranked_gmm[0][0]
    print(f"[Fig 4] pior avaria ({worst_av}), todos...")
    fig_model_comparison(worst_av, all_m, rows_csv,
                         f"fig4_{worst_av}_all.png",
                         title=f"Avaria {worst_av.split('_')[1]} (pior caso) — todos os modelos")

    # ── Fig 5: grade 8 avarias para GMMScalar ──
    print("[Fig 5] grade 8 avarias, GMMScalar...")
    best4  = [a for a, _ in ranked_gmm[-4:]][::-1]
    mid2   = [a for a, _ in ranked_gmm[len(ranked_gmm)//2-1 : len(ranked_gmm)//2+1]]
    worst2 = [a for a, _ in ranked_gmm[:2]]
    fig_avarias_grid("GMMScalar_global", best4 + mid2 + worst2, rows_csv,
                     ncols=4, out_name="fig5_gmm_scalar_grid.png",
                     title="GMMScalar — grade de resultados (4 melhores · 2 medianos · 2 piores)")

    # ── Fig 6: melhores vs piores — GMMScalar ──
    print("[Fig 6] best/worst, GMMScalar...")
    fig_best_worst("GMMScalar_global", rows_csv, n_each=4, out_name="fig6_gmm_scalar_best_worst.png")

    # ── Fig 7: grade 8 avarias para PTv3 ──
    print("[Fig 7] grade 8 avarias, PTv3...")
    ranked_ptv3 = sorted(
        [(r["filename"].replace(".ply", ""), float(r["PTv3_global_f1"]))
         for r in rows_csv],
        key=lambda x: x[1]
    )
    best4p  = [a for a, _ in ranked_ptv3[-4:]][::-1]
    worst4p = [a for a, _ in ranked_ptv3[:4]]
    fig_avarias_grid("PTv3_global", best4p + worst4p, rows_csv,
                     ncols=4, out_name="fig7_ptv3_grid.png",
                     title="PTv3 — grade de resultados (4 melhores · 4 piores)")

    print(f"\nDone. Figuras em: {OUT_DIR}/")
    for f in sorted(os.listdir(OUT_DIR)):
        if f.endswith(".png"):
            kb = os.path.getsize(os.path.join(OUT_DIR, f)) // 1024
            print(f"  {f}  ({kb} KB)")


if __name__ == "__main__":
    main()
