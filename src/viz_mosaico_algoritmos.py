"""
Mosaico por algoritmo: 2 linhas (avarias) × 3 colunas (pred_gt / pred / cmp).
Título = nome do algoritmo.

_pred_gt.ply : cor original + crack GT em vermelho
_pred.ply    : cor original + crack predito em vermelho
_cmp.ply     : TP=verde, FP=vermelho, FN=azul, TN=cinza
"""

import os
import csv
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

# ─────────────────────── caminhos ──────────────────────────
EVAL_DIR = "/home/cmatheus/projects/TCC/results_v2/eval_visual_global"
OUT_DIR  = "/home/cmatheus/projects/TCC/results_v2/viz_mosaico"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────── parâmetros visuais ────────────────────
RENDER_W, RENDER_H = 700, 520
POINT_SIZE    = 3.5
TN_KEEP_CMP   = 0.12   # subsample TN no _cmp
OTHER_KEEP    = 0.40   # subsample fundo no _pred / _pred_gt

C_TN = np.array([160, 160, 160], dtype=np.float64) / 255

CANVAS_BG    = (250, 250, 250)
TITLE_BG     = (30,  30,  30)
TITLE_FG     = (255, 255, 255)
COL_HDR_BG   = (60,  60,  60)
COL_HDR_FG   = (240, 240, 240)
ROW_LBL_BG   = (220, 220, 220)
ROW_LBL_FG   = (20,  20,  20)
METRIC_FG    = (0,   110,  0)

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG  = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

COL_HEADERS = ["Ground Truth (GT)", "Predição do Modelo", "Comparação TP/FP/FN/TN"]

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


# ───────────────────── utilidades ──────────────────────────

def load_eval_csv():
    path = os.path.join(EVAL_DIR, "eval_visual_global_21052026_211946.csv")
    with open(path) as f:
        return list(csv.DictReader(f))


def get_font(bold=False, size=14):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
    except Exception:
        return ImageFont.load_default()


def pick_avarias(model, rows_csv, n=2):
    """
    Retorna as n avarias mais representativas para o modelo:
    melhor F1 e mais próxima da mediana.
    """
    key = f"{model}_f1"
    pairs = sorted(
        [(r["filename"].replace(".ply", ""), float(r[key]))
         for r in rows_csv if key in r],
        key=lambda x: x[1]
    )
    best = pairs[-1][0]
    mid  = pairs[len(pairs) // 2][0]
    return [best, mid]


# ─────────────── carregamento e subsample ──────────────────

def _frontal_order(pts):
    """
    Retorna a permutação de colunas que move o eixo mais fino (normal
    à superfície) para Z — câmera padrão do Open3D olha ao longo de Z.
    """
    ranges = pts.max(0) - pts.min(0)
    thin = int(np.argmin(ranges))
    return [i for i in range(3) if i != thin] + [thin]


def _reordered(pts, keep, order):
    """Subsamplea e permuta colunas garantindo array contíguo para Vector3dVector."""
    return np.ascontiguousarray(pts[keep][:, order], dtype=np.float64)


def load_cmp(path):
    """_cmp.ply: subsamplea TN, permuta eixos para visão frontal."""
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    is_tn = (np.abs(colors - C_TN) < 0.18).all(1)
    rng = np.random.default_rng(42)
    tn_idx    = np.where(is_tn)[0]
    crack_idx = np.where(~is_tn)[0]
    keep_tn = rng.choice(tn_idx, size=max(1, int(len(tn_idx) * TN_KEEP_CMP)), replace=False)
    keep = np.sort(np.concatenate([keep_tn, crack_idx]))
    order = _frontal_order(pts)
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(_reordered(pts, keep, order))
    out.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(colors[keep], dtype=np.float64))
    return out, order


def load_pred(path, order):
    """_pred.ply ou _pred_gt.ply: subsamplea fundo, aplica mesma permutação."""
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    RED = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    is_crack = (np.abs(colors - RED) < 0.10).all(1)
    rng = np.random.default_rng(42)
    bg_idx    = np.where(~is_crack)[0]
    crack_idx = np.where(is_crack)[0]
    keep_bg = rng.choice(bg_idx, size=max(1, int(len(bg_idx) * OTHER_KEEP)), replace=False)
    keep = np.sort(np.concatenate([keep_bg, crack_idx]))
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(_reordered(pts, keep, order))
    out.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(colors[keep], dtype=np.float64))
    return out


# ─────────────────── render único ──────────────────────────

def render_pcd(pcd, point_size=None):
    ps = point_size or POINT_SIZE
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=RENDER_W, height=RENDER_H)
    vis.add_geometry(pcd)
    vis.get_render_option().point_size = ps
    vis.update_renderer()
    vis.poll_events()
    vis.update_renderer()
    img = vis.capture_screen_float_buffer(do_render=True)
    arr = (np.asarray(img) * 255).astype(np.uint8)
    vis.destroy_window()
    return arr


# ─────────────────── composição PIL ────────────────────────

def hstack(arrays, gap=4):
    h = max(a.shape[0] for a in arrays)
    parts = []
    for a in arrays:
        img = Image.fromarray(a)
        if img.height != h:
            img = img.resize((img.width, h), Image.LANCZOS)
        parts.append(np.asarray(img))
        parts.append(np.full((h, gap, 3), CANVAS_BG, dtype=np.uint8))
    return np.concatenate(parts[:-1], axis=1)


def vstack(arrays, gap=4):
    w = max(a.shape[1] for a in arrays)
    parts = []
    for a in arrays:
        img = Image.fromarray(a)
        if img.width != w:
            img = img.resize((w, img.height), Image.LANCZOS)
        parts.append(np.asarray(img))
        parts.append(np.full((gap, w, 3), CANVAS_BG, dtype=np.uint8))
    return np.concatenate(parts[:-1], axis=0)


def make_title_bar(text, width, height=56):
    bar = Image.new("RGB", (width, height), TITLE_BG)
    draw = ImageDraw.Draw(bar)
    draw.text((width // 2, height // 2), text,
              fill=TITLE_FG, font=get_font(bold=True, size=26), anchor="mm")
    return np.asarray(bar)


def make_col_headers(widths, height=38):
    """Uma faixa de cabeçalho para cada coluna, com larguras dadas."""
    parts = []
    for i, (w, label) in enumerate(zip(widths, COL_HEADERS)):
        bar = Image.new("RGB", (w, height), COL_HDR_BG)
        draw = ImageDraw.Draw(bar)
        draw.text((w // 2, height // 2), label,
                  fill=COL_HDR_FG, font=get_font(bold=True, size=13), anchor="mm")
        parts.append(np.asarray(bar))
        if i < len(widths) - 1:
            parts.append(np.full((height, 4, 3), CANVAS_BG, dtype=np.uint8))
    return np.concatenate(parts, axis=1)


def make_row_label(avaria_id, f1, width, height=32):
    text = f"Avaria {avaria_id.split('_')[1]}   F1 = {f1:.3f}"
    bar = Image.new("RGB", (width, height), ROW_LBL_BG)
    draw = ImageDraw.Draw(bar)
    draw.text((12, height // 2), text,
              fill=ROW_LBL_FG, font=get_font(bold=False, size=13), anchor="lm")
    return np.asarray(bar)


def make_legend(width, height=34):
    items = [
        ("TP", (0, 180, 0)),
        ("FP — falso positivo", (220, 40, 40)),
        ("FN — falso negativo", (40, 80, 220)),
        ("TN", (160, 160, 160)),
        ("GT/Pred crack", (220, 0, 0)),
    ]
    bar = Image.new("RGB", (width, height), (235, 235, 235))
    draw = ImageDraw.Draw(bar)
    font = get_font(size=11)
    x = 14
    step = width // len(items)
    for i, (label, color) in enumerate(items):
        cx = i * step + 12
        draw.rectangle([cx, 9, cx + 14, 23], fill=color)
        draw.text((cx + 18, 9), label, fill=(30, 30, 30), font=font)
    return np.asarray(bar)


# ─────────────────── mosaico por modelo ────────────────────

def make_mosaic(model, rows_csv):
    """
    Gera mosaico 2×3 para o modelo.
    Linhas = 2 avarias. Colunas = pred_gt | pred | cmp.
    """
    avarias = pick_avarias(model, rows_csv, n=2)
    f1_key  = f"{model}_f1"
    row_csv_map = {r["filename"]: r for r in rows_csv}

    row_arrays = []   # uma linha por avaria

    for avaria_id in avarias:
        base = avaria_id  # e.g. "avaria_36"
        avaria_file = f"{avaria_id}.ply"
        f1 = float(row_csv_map[avaria_file][f1_key]) if avaria_file in row_csv_map else 0.0

        cmp_path = os.path.join(EVAL_DIR, model, f"{base}_cmp.ply")
        pred_path    = os.path.join(EVAL_DIR, model, f"{base}_pred.ply")
        pred_gt_path = os.path.join(EVAL_DIR, model, f"{base}_pred_gt.ply")

        if not all(os.path.exists(p) for p in [cmp_path, pred_path, pred_gt_path]):
            print(f"  [skip] arquivos faltando para {base}")
            continue

        # cmp define a permutação frontal; pred/pred_gt usam a mesma
        pcd_cmp, order = load_cmp(cmp_path)
        print(f"    {base}: pred_gt...", flush=True)
        arr_gt   = render_pcd(load_pred(pred_gt_path, order))
        print(f"    {base}: pred...", flush=True)
        arr_pred = render_pcd(load_pred(pred_path, order))
        print(f"    {base}: cmp...", flush=True)
        arr_cmp  = render_pcd(pcd_cmp)

        # junta as 3 colunas
        row = hstack([arr_gt, arr_pred, arr_cmp])

        # faixa de label da linha (avaria + F1)
        row_label = make_row_label(avaria_id, f1, row.shape[1])
        row = vstack([row_label, row], gap=0)
        row_arrays.append(row)

    if not row_arrays:
        print(f"  [skip] sem dados para {model}")
        return

    # empilha linhas
    grid = vstack(row_arrays, gap=6)

    # cabeçalhos das colunas
    # calcula larguras de cada coluna a partir da grid
    col_w = (grid.shape[1] - 8) // 3   # aprox
    col_widths = [col_w, col_w, grid.shape[1] - 2 * col_w - 8]
    col_hdr = make_col_headers(col_widths)

    # redimensiona cabeçalho para mesma largura da grid
    col_hdr_img = Image.fromarray(col_hdr).resize((grid.shape[1], col_hdr.shape[0]), Image.LANCZOS)
    col_hdr = np.asarray(col_hdr_img)

    # título do algoritmo
    title = make_title_bar(MODEL_LABELS[model], grid.shape[1])

    # legenda
    legend = make_legend(grid.shape[1])

    # composição final
    final = vstack([title, col_hdr, grid, legend], gap=2)

    # salva
    out_name = f"mosaico_{MODEL_LABELS[model].replace('-', '_')}.png"
    out_path = os.path.join(OUT_DIR, out_name)
    Image.fromarray(final).save(out_path, dpi=(300, 300))
    kb = os.path.getsize(out_path) // 1024
    print(f"  -> {out_name}  ({kb} KB)")


# ───────────────────────── main ────────────────────────────

def main():
    rows_csv = load_eval_csv()

    for model in MODELS_ORDERED:
        print(f"\n[{MODEL_LABELS[model]}]", flush=True)
        make_mosaic(model, rows_csv)

    print(f"\nDone. Mosaicos em: {OUT_DIR}/")
    for f in sorted(os.listdir(OUT_DIR)):
        if f.endswith(".png"):
            kb = os.path.getsize(os.path.join(OUT_DIR, f)) // 1024
            print(f"  {f}  ({kb} KB)")


if __name__ == "__main__":
    main()
