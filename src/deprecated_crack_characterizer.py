# DEPRECATED — ferramenta de caracterização geométrica pontual; não integrada ao benchmark v2.
# ============================================================================
# crack_characterizer.py — Caracterização Geométrica de Avarias em PLY
# ============================================================================
# Lê uma pasta de arquivos .ply e extrai, para cada nuvem com rachadura:
#
#   Básico
#     n_crack_pts      — número de pontos rotulados como avaria
#     crack_pct        — proporção (%) de pontos de avaria
#
#   Geometria da avaria
#     abertura_mm      — largura: mediana da distância ao 2º vizinho dentro da avaria
#     comprimento_mm   — extensão da maior dimensão da avaria (PCA, 1º componente)
#     profundidade_mm  — distância máxima dos pontos de avaria ao plano local (PCA)
#     area_mm2         — estimativa de área = abertura × comprimento
#     excentricidade   — comprimento / abertura (avaria alongada vs. compacta)
#
#   Topologia
#     n_componentes    — número de componentes conectados isolados
#     maior_comp_pct   — % dos pontos de avaria no maior componente
#
#   Classificação normativa
#     categoria_abnt   — Microfissura / Fissura / Trinca / Rachadura
#     risco            — Mínimo / Baixo / Médio / Alto / Crítico
#     conforme_abnt    — conforme limite CAA III/IV (0.2 mm)?
#
# Referências:
#   ABNT NBR 6118:2014 — Projeto de estruturas de concreto
#   DNIT 061/2004-TER  — Inspeção de obras de arte especiais
#
# Uso:
#   uv run python src/crack_characterizer.py data/train/
#   uv run python src/crack_characterizer.py data/train/ --out relatorio.csv
#   uv run python src/crack_characterizer.py data/train/ --min-crack 10
# ============================================================================
import sys, os, csv, argparse
sys.path.insert(0, os.path.dirname(__file__))

from datetime import datetime
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from utils.config import NORMAL_CLASS, VOXEL_SIZE, BASE_PATH, setup_logging

log = setup_logging(f'{BASE_PATH}/logs_crack_characterizer')

# ── Limites ABNT NBR 6118:2014 ────────────────────────────────────────────────
CRACK_CATEGORIES = [
    ('Microfissura', 0.0,  0.05,  'Sem risco estrutural'),
    ('Fissura',      0.05, 0.2,   'Requer monitoramento periódico'),
    ('Trinca',       0.2,  1.5,   'Intervenção recomendada'),
    ('Rachadura',    1.5,  float('inf'), 'Risco estrutural imediato'),
]
ABNT_LIMITE_MM = 0.2    # CAA III/IV (zona costeira — Igreja dos Homens Pretos, Aracati-CE)

# Raio de conectividade: dois pontos de avaria no mesmo componente se dist ≤ raio
CONNECT_RADIUS = VOXEL_SIZE * 5   # 5 cm (5 voxels)


# ─────────────────────────────────────────────────────────────────────────────
# Leitura de PLY
# ─────────────────────────────────────────────────────────────────────────────

def read_ply(path: str) -> dict | None:
    """
    Lê um arquivo PLY e retorna dict com:
      xyz (N,3), labels (N,) binários, scalar_field (N,) ou None, filename
    Retorna None se o arquivo não tiver labels ou xyz.
    """
    try:
        ply  = PlyData.read(path)
        vert = ply['vertex']
        xyz  = np.stack([np.array(vert['x']),
                         np.array(vert['y']),
                         np.array(vert['z'])], axis=1).astype(np.float32)
    except Exception as e:
        log.warning(f"  Erro lendo {path}: {e}")
        return None

    # Labels — suporta campo 'scalar_labels' (binário e ABNT)
    labels = None
    for campo in ['scalar_labels', 'labels', 'label']:
        if campo in vert.data.dtype.names:
            raw = np.array(vert[campo])
            # Binário 0/1 → mantém; ABNT 0-4 → crack = tudo exceto NORMAL_CLASS (4)
            if raw.max() <= 1:
                labels = raw.astype(np.int32)
            else:
                labels = (raw != NORMAL_CLASS).astype(np.int32)
            break

    # Scalar field (intensidade LiDAR) — opcional
    sf = None
    for campo in vert.data.dtype.names:
        if 'scalar' in campo.lower() and 'label' not in campo.lower():
            sf = np.array(vert[campo]).astype(np.float32)
            break

    return {
        'filename'    : Path(path).name,
        'xyz'         : xyz,
        'labels'      : labels,
        'scalar_field': sf,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Caracterização geométrica
# ─────────────────────────────────────────────────────────────────────────────

def classify_abnt(abertura_mm: float) -> dict:
    if not np.isfinite(abertura_mm) or abertura_mm < 0:
        return {'categoria': 'Indeterminado', 'risco': 'Indeterminado',
                'conforme_abnt': None}
    cat, risco = 'Rachadura', 'Crítico — intervenção imediata'
    for nome, lo, hi, _ in CRACK_CATEGORIES:
        if lo <= abertura_mm < hi:
            cat = nome
            break
    if abertura_mm < 0.05:   risco = 'Mínimo'
    elif abertura_mm < 0.2:  risco = 'Baixo'
    elif abertura_mm < 0.5:  risco = 'Médio — requer monitoramento'
    elif abertura_mm < 1.5:  risco = 'Alto — intervenção recomendada'
    return {
        'categoria'    : cat,
        'risco'        : risco,
        'conforme_abnt': abertura_mm <= ABNT_LIMITE_MM,
    }


def count_components(crack_xyz: np.ndarray, radius: float) -> tuple[int, float]:
    """
    Conta componentes conexos na nuvem de avaria via grafo de raio.
    Retorna (n_componentes, pct_no_maior_componente).
    """
    N = len(crack_xyz)
    if N < 2:
        return 1, 100.0

    tree  = cKDTree(crack_xyz)
    pairs = tree.query_pairs(radius, output_type='ndarray')

    if len(pairs) == 0:
        return N, 100.0 / N

    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.float32)
    adj  = csr_matrix((data, (rows, cols)), shape=(N, N))

    n_comp, comp_labels = connected_components(adj, directed=False)
    sizes = np.bincount(comp_labels)
    maior_pct = float(sizes.max() / N * 100)
    return int(n_comp), maior_pct


def characterize(data: dict, min_crack: int = 5) -> dict | None:
    """
    Calcula todas as características geométricas da avaria num PLY.
    Retorna None se não houver pontos de avaria suficientes.
    """
    labels = data['labels']
    if labels is None:
        return None

    xyz   = data['xyz']
    crack = labels.astype(bool)
    n_crack = int(crack.sum())
    n_total = len(labels)

    row = {
        'arquivo'      : data['filename'],
        'n_total_pts'  : n_total,
        'n_crack_pts'  : n_crack,
        'crack_pct'    : round(n_crack / n_total * 100, 2),
    }

    if n_crack < min_crack:
        row.update({
            'abertura_mm'   : float('nan'), 'comprimento_mm': float('nan'),
            'profundidade_mm': float('nan'), 'area_mm2'      : float('nan'),
            'excentricidade' : float('nan'), 'n_componentes' : 0,
            'maior_comp_pct' : float('nan'), 'categoria_abnt': 'Sem avaria',
            'risco'          : '—',          'conforme_abnt' : None,
        })
        return row

    crack_pts  = xyz[crack].astype(np.float64)
    normal_pts = xyz[~crack].astype(np.float64)

    # ── Abertura: mediana dist ao 2º vizinho dentro da avaria ────────────────
    try:
        k_ab = min(3, n_crack)
        tree_c = cKDTree(crack_pts)
        dists, _ = tree_c.query(crack_pts, k=k_ab)
        nearest = dists[:, 1] if k_ab >= 2 else dists[:, 0]
        abertura_mm = float(np.median(nearest)) * 1000.0
    except Exception:
        abertura_mm = float('nan')

    # ── PCA da nuvem de avaria: 1º comp = direção de maior extensão ──────────
    try:
        centroid_c = crack_pts.mean(axis=0)
        centered_c = crack_pts - centroid_c
        _, _, Vt   = np.linalg.svd(centered_c, full_matrices=False)
        pc1 = Vt[0]   # direção de maior variância (comprimento)

        proj        = centered_c @ pc1
        comprimento_mm = float((proj.max() - proj.min())) * 1000.0
    except Exception:
        comprimento_mm = float('nan')

    # ── Profundidade: distância ao plano local (PCA nos pontos normais) ──────
    try:
        ref_pts = normal_pts if len(normal_pts) >= 10 else crack_pts
        centroid_n = ref_pts.mean(axis=0)
        centered_n = ref_pts - centroid_n
        _, _, Vt_n = np.linalg.svd(centered_n, full_matrices=False)
        normal_vec = Vt_n[-1]   # menor componente = normal ao plano
        dists_prof = np.abs((crack_pts - centroid_n) @ normal_vec)
        profundidade_mm = float(dists_prof.max()) * 1000.0
    except Exception:
        profundidade_mm = float('nan')

    # ── Área estimada e excentricidade ───────────────────────────────────────
    area_mm2 = (abertura_mm * comprimento_mm
                if np.isfinite(abertura_mm) and np.isfinite(comprimento_mm)
                else float('nan'))
    excentricidade = (comprimento_mm / abertura_mm
                      if np.isfinite(comprimento_mm) and np.isfinite(abertura_mm)
                         and abertura_mm > 0
                      else float('nan'))

    # ── Componentes conectados ────────────────────────────────────────────────
    n_comp, maior_pct = count_components(crack_pts.astype(np.float32), CONNECT_RADIUS)

    # ── Classificação ABNT ───────────────────────────────────────────────────
    abnt = classify_abnt(abertura_mm)

    row.update({
        'abertura_mm'    : round(abertura_mm,     3) if np.isfinite(abertura_mm)     else float('nan'),
        'comprimento_mm' : round(comprimento_mm,  3) if np.isfinite(comprimento_mm)  else float('nan'),
        'profundidade_mm': round(profundidade_mm, 3) if np.isfinite(profundidade_mm) else float('nan'),
        'area_mm2'       : round(area_mm2,        1) if np.isfinite(area_mm2)        else float('nan'),
        'excentricidade' : round(excentricidade,  1) if np.isfinite(excentricidade)  else float('nan'),
        'n_componentes'  : n_comp,
        'maior_comp_pct' : round(maior_pct, 1),
        'categoria_abnt' : abnt['categoria'],
        'risco'          : abnt['risco'],
        'conforme_abnt'  : abnt['conforme_abnt'],
    })
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Relatório de console
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(v, fmt='.1f', suffix=''):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '   —  '
    return f'{v:{fmt}}{suffix}'


def print_report(rows: list) -> None:
    crack_rows = [r for r in rows if r['n_crack_pts'] >= 1]

    print(f"\n{'═'*110}")
    print(f"  RELATÓRIO DE CARACTERIZAÇÃO DE AVARIAS — ABNT NBR 6118:2014")
    print(f"  Limite CAA III/IV (zona costeira): {ABNT_LIMITE_MM} mm")
    print(f"  Data: {datetime.now():%Y-%m-%d %H:%M}")
    print(f"{'═'*110}")

    header = (f"{'Arquivo':<30} {'%Crack':>6} {'Abert.':>8} {'Compr.':>8} "
              f"{'Prof.':>7} {'Área':>9} {'Exc.':>5} {'Comp':>4} "
              f"{'Categoria':<14} {'Risco':<35} {'Conf.'}")
    print(f"\n  {header}")
    print(f"  {'─'*107}")

    unit = f"  {'':30} {'(%)':>6} {'(mm)':>8} {'(mm)':>8} {'(mm)':>7} {'(mm²)':>9} {'':>5} {''}"
    print(unit)
    print(f"  {'─'*107}")

    n_conforme = 0
    for r in crack_rows:
        conf_str = ('✓' if r['conforme_abnt'] else '✗') if r['conforme_abnt'] is not None else '—'
        if r['conforme_abnt']:
            n_conforme += 1
        print(
            f"  {r['arquivo']:<30} "
            f"{_fmt(r['crack_pct'], '.1f', '%'):>6} "
            f"{_fmt(r['abertura_mm'], '.2f'):>8} "
            f"{_fmt(r['comprimento_mm'], '.1f'):>8} "
            f"{_fmt(r['profundidade_mm'], '.1f'):>7} "
            f"{_fmt(r['area_mm2'], '.0f'):>9} "
            f"{_fmt(r['excentricidade'], '.0f'):>5} "
            f"{r['n_componentes']:>4}  "
            f"{r['categoria_abnt']:<14} "
            f"{r['risco']:<35} "
            f"{conf_str}"
        )

    print(f"\n{'─'*110}")
    if crack_rows:
        ab_vals = [r['abertura_mm'] for r in crack_rows if np.isfinite(r['abertura_mm'])]
        co_vals = [r['comprimento_mm'] for r in crack_rows if np.isfinite(r['comprimento_mm'])]
        pr_vals = [r['profundidade_mm'] for r in crack_rows if np.isfinite(r['profundidade_mm'])]
        print(f"\n  SUMÁRIO ({len(crack_rows)} nuvens com avaria)")
        if ab_vals:
            print(f"    Abertura     — mín={min(ab_vals):.2f}  máx={max(ab_vals):.2f}  "
                  f"média={np.mean(ab_vals):.2f} mm")
        if co_vals:
            print(f"    Comprimento  — mín={min(co_vals):.1f}  máx={max(co_vals):.1f}  "
                  f"média={np.mean(co_vals):.1f} mm")
        if pr_vals:
            print(f"    Profundidade — mín={min(pr_vals):.1f}  máx={max(pr_vals):.1f}  "
                  f"média={np.mean(pr_vals):.1f} mm")

        from collections import Counter
        cats = Counter(r['categoria_abnt'] for r in crack_rows)
        print(f"\n  Distribuição ABNT:")
        for cat in ['Microfissura', 'Fissura', 'Trinca', 'Rachadura', 'Indeterminado']:
            if cat in cats:
                print(f"    {cat:<15}: {cats[cat]:3d} nuvens")

        total_com_limite = sum(1 for r in crack_rows if r['conforme_abnt'] is not None)
        if total_com_limite:
            print(f"\n  Conformidade ABNT CAA III/IV: "
                  f"{n_conforme}/{total_com_limite} nuvens "
                  f"({n_conforme/total_com_limite*100:.1f}%)")

    print(f"{'═'*110}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Caracterização geométrica de avarias em nuvens de pontos (.ply)'
    )
    parser.add_argument('pasta', help='Pasta com arquivos .ply (ou arquivo único)')
    parser.add_argument('--out', default='',
                        help='Caminho do CSV de saída (padrão: gerado automaticamente)')
    parser.add_argument('--min-crack', type=int, default=5,
                        help='Mínimo de pontos de avaria para calcular geometria (padrão: 5)')
    parser.add_argument('--sem-relatorio', action='store_true',
                        help='Não imprime o relatório no console')
    args = parser.parse_args()

    # Coletar arquivos
    p = Path(args.pasta)
    if p.is_file() and p.suffix == '.ply':
        arquivos = [p]
    elif p.is_dir():
        arquivos = sorted(p.glob('*.ply'))
    else:
        print(f"Erro: '{args.pasta}' não é uma pasta ou arquivo .ply válido.")
        sys.exit(1)

    if not arquivos:
        print(f"Nenhum arquivo .ply encontrado em '{args.pasta}'.")
        sys.exit(1)

    log.info(f"Encontrados {len(arquivos)} arquivos .ply em '{p}'")

    # Processar
    rows = []
    for arq in arquivos:
        data = read_ply(str(arq))
        if data is None:
            continue
        if data['labels'] is None:
            log.warning(f"  {arq.name}: sem campo de labels — pulando")
            continue

        n_crack = int(data['labels'].sum())
        log.info(f"  {arq.name:<40} {len(data['labels']):>7,} pts  "
                 f"crack={n_crack:>6,} ({n_crack/len(data['labels'])*100:.1f}%)")

        result = characterize(data, min_crack=args.min_crack)
        if result:
            rows.append(result)

    if not rows:
        print("Nenhuma nuvem processada com sucesso.")
        sys.exit(1)

    # Relatório console
    if not args.sem_relatorio:
        print_report(rows)

    # Salvar CSV
    ts = datetime.now().strftime('%d%m%Y_%H%M%S')
    out_path = args.out or f'{BASE_PATH}/results_crack_characterizer/caracterizacao_{ts}.csv'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    log.info(f"CSV salvo: {out_path}")
    print(f"  CSV: {out_path}\n")


if __name__ == '__main__':
    main()
