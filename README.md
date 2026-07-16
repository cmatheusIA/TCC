# Detecção de Rachaduras em Nuvens de Pontos 3D

Trabalho de Conclusão de Curso — Detecção automática de rachaduras em superfícies de alvenaria a partir de nuvens de pontos 3D capturadas por fotogrametria.

---

## O que o projeto faz

Dada uma nuvem de pontos 3D de uma parede ou estrutura de alvenaria, o sistema identifica automaticamente **quais pontos pertencem a uma rachadura**.

O pipeline extrai um vetor de features 16D por ponto (posição, normais, cor, scalar field geométrico) e treina diferentes arquiteturas para separar pontos normais de anômalos. O threshold de decisão é calibrado automaticamente por nuvem via estratégia de prevalência birregime (`adaptive_threshold.py`).

---

## Por que isso é difícil

- **Rachaduras são raras e caras de anotar.** Um único scan pode ter centenas de milhares de pontos; anotação manual ponto a ponto é inviável.
- **Nuvens de pontos não têm estrutura regular** como imagens — CNNs diretas não se aplicam.
- **Alta variabilidade de captura** — distância, ângulo e iluminação afetam a geometria medida.
- **Desbalanceamento extremo** — rachaduras ocupam 5–15% dos pontos nas nuvens anotadas.

---

## Benchmark v2 — `src/v2/`

Sete arquiteturas são comparadas em dois protocolos de avaliação. O baseline é o threshold de Otsu aplicado diretamente ao scalar field.

### Modelos

| Arquivo | Modelo | Princípio |
|---------|--------|-----------|
| `gmm_scalar_v2.py` | **GMMScalar** | MLP 16→64→32→1 com BCEWithLogitsLoss balanceado |
| `gmm_ae_v2.py` | **GMM-AE** | Encoder-Classifier com bottleneck (16→32→16→1) |
| `gmm_vae_v2.py` | **GMM-VAE** | VAE com loss ELBO + KL + BCE |
| `scalar_gat_v2.py` | **ScalarGAT** | Graph Attention Network sobre grafo k-NN |
| `scalar_mae_v2.py` | **ScalarMAE** | Masked Autoencoder (pré-treino) + fine-tuning |
| `scalar_membank_v2.py` | **ScalarMemBank** | Encoder pré-treinado + memory bank de normais |
| `ptv3_v2.py` | **PTv3** | Backbone Point Transformer V3 frozen + head linear |
| `norm_flow_v2.py` | **NormFlow** | Normalizing Flow (RealNVP) — só avaliação global |

### Scripts de execução

| Script | O que faz |
|--------|-----------|
| `run_all.py` | Roda todos os modelos per-cloud em `data/test/` |
| `eval_train.py` | Avalia modelos per-cloud nas 32 nuvens de treino com GT |
| `eval_global.py` | Avaliação LOCO global (Leave-One-Cloud-Out) com GT labels |
| `eval_adaptive.py` | Testa estratégias de threshold adaptativo |
| `eval_visual.py` | Gera PLYs coloridos per-cloud para o CloudCompare |
| `eval_visual_global.py` | Gera PLYs coloridos para o protocolo global |
| `adaptive_threshold.py` | Estratégia de threshold por prevalência birregime |
| `utils.py` | Helpers compartilhados: `make_scalar_labels`, `_build_global_xy`, etc. |

---

## Resultados — `results_v2/`

### Per-cloud (`eval_train_20052026_020615.csv`) — 32 nuvens

Cada modelo treina na própria nuvem de teste (200 épocas auto-supervisionadas). Target = Otsu local da nuvem.

| Modelo | F1 médio | AUROC médio |
|--------|----------|-------------|
| **Otsu baseline** | 0.289 | 0.920 |
| GMMScalar_v2 | 0.286 | 0.877 |
| PTv3_v2 | 0.281 | 0.895 |
| GMM-AE_v2 | 0.283 | 0.873 |
| GMM-VAE_v2 | 0.272 | 0.868 |
| ScalarGAT_v2 | 0.273 | 0.883 |
| ScalarMAE_v2 | 0.172 | 0.644 |
| ScalarMemBank_v2 | 0.123 | 0.649 |

> No protocolo per-cloud os modelos ficam próximos ao Otsu baseline — o desafio é o threshold, não a discriminação.

### Global LOCO (`eval_global_21052026_153749.csv`) — 32 nuvens

Treina em todas as nuvens exceto a de teste, usando GT labels das avarias. Permite generalização entre cenas.

| Modelo | F1 médio | AUROC médio |
|--------|----------|-------------|
| **GMMScalar_global** | **0.576** | **0.976** |
| PTv3_global | 0.573 | 0.966 |
| GMM-VAE_global | 0.565 | 0.972 |
| GMM-AE_global | 0.557 | 0.965 |
| ScalarGAT_global | 0.488 | 0.929 |
| NormFlow_global | 0.241 | 0.778 |
| MemBank_global | 0.174 | 0.626 |
| ScalarMAE_global | 0.149 | 0.649 |

> No protocolo global, GMMScalar lidera com F1=0.576 e AUROC=0.976. PTv3 e GMM-VAE ficam próximos. ScalarMAE e MemBank têm dificuldade com o threshold adaptativo.

### Saídas em `results_v2/`

```
results_v2/
  GMMScalar_v2/          ← PLYs coloridos per-cloud (verde=TP, vermelho=FP, azul=FN)
  GMM-AE_v2/
  GMM-VAE_v2/
  ScalarGAT_v2/
  ScalarMAE_v2/
  ScalarMemBank_v2/
  PTv3_v2/
  eval_visual/           ← visualizações per-cloud (eval_visual.py)
  eval_visual_global/    ← visualizações globais (eval_visual_global.py)
  weights_global/        ← pesos dos modelos treinados no protocolo global
  eval_train_*.csv       ← métricas per-cloud por nuvem
  eval_global_*.csv      ← métricas LOCO global por nuvem
  eval_adaptive_*.csv    ← testes de threshold adaptativo
  resumo_*.csv           ← resumos de execução do run_all.py
```

---

## Estrutura dos dados

```
data/
  train/
    n_avaria_1.ply    ← superfície normal (sem rachadura)
    n_avaria_2.ply
    ...
  test/
    n_avaria_1.ply    ← superfície normal (avaliação)
    avaria_1.ply      ← superfície com rachadura (com GT labels)
    ...
```

Cada PLY deve conter: `x, y, z, nx, ny, nz, red, green, blue, scalar_R, scalar_labels`  
(gerados pelo CloudCompare com normais e campos escalares).

---

## Como rodar

```bash
# Per-cloud — todos os modelos, todas as nuvens de data/test/
uv run python src/v2/run_all.py

# Per-cloud com GT — avalia nas 32 nuvens de treino que têm labels
uv run python src/v2/eval_train.py

# Global LOCO — treino supervisionado Leave-One-Cloud-Out
uv run python src/v2/eval_global.py

# Visualizações (gera PLYs coloridos)
uv run python src/v2/eval_visual.py
uv run python src/v2/eval_visual_global.py
```

**Requisitos:** Python 3.11+, PyTorch 2.7+cu128, CUDA 12.8, GPU ≥ 8GB VRAM  
Testado em: RTX 5060 Ti 16GB, WSL2 Ubuntu 24.04

---

## Pesos pré-treinados

Configurar caminho em `src/utils/config.py` (`PTRANSF_WEIGHTS`):

| Arquivo | Uso |
|---------|-----|
| `ptv3_scannet200.pth` | Backbone PTv3 (Point Transformer V3, CVPR 2024) |

Download: HuggingFace `Pointcept/PointTransformerV3`

---

## Referências principais

- Wu et al., *Point Transformer V3*, CVPR 2024 (Oral) — backbone PTv3
- Roth et al., *PatchCore*, CVPR 2022 — memory bank de features normais
- Otsu, *A threshold selection method from gray-level histograms*, 1979 — baseline de thresholding
