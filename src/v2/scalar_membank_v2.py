"""
ScalarMemBank v2 — Memory bank com adaptação ao domínio alvo via scalar_labels.

Antes: memory bank construído só de patches do domínio de treino.
Agora: memory bank estendido com patches scalar_label=0 (normais segundo Otsu)
       extraídos da própria nuvem de teste → domain adaptation não-supervisionada.
       Encoder pré-treinado é reutilizado (sem retreino).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
from v2.utils import make_scalar_labels
import scalar_membank as smb
from utils.config import BASE_PATH

# Pesos do melhor run do MemBank original
_ENCODER_PATH = f'{BASE_PATH}/results_scalar_membank/encoder_18052026_145655.pt'
_MEMORY_PATH  = f'{BASE_PATH}/results_scalar_membank/memory_bank_18052026_145655.npy'

_encoder = None
_orig_memory = None


def _load_encoder(device: torch.device):
    global _encoder, _orig_memory
    if _encoder is None:
        _encoder = smb.PatchEncoder().to(device)
        _encoder.load_state_dict(
            torch.load(_ENCODER_PATH, map_location=device, weights_only=True))
        _encoder.eval()
        _orig_memory = np.load(_MEMORY_PATH)
    return _encoder, _orig_memory


def _extract_normal_patches(features: np.ndarray, encoder, scalar_labels: np.ndarray,
                             device: torch.device) -> np.ndarray | None:
    """Extrai embeddings dos patches cujo centróide tem scalar_label=0."""
    normal_mask = (scalar_labels == 0)
    if normal_mask.sum() < smb.K_PATCH_LOCAL:
        return None

    normal_feats = features[normal_mask]
    # Extrai patches da região normal e embedda
    try:
        tokens, _ = smb.build_patch_tokens(normal_feats)  # (M, 75)
    except Exception:
        return None

    if tokens is None or len(tokens) == 0:
        return None

    t = torch.tensor(tokens, dtype=torch.float32).to(device)
    with torch.no_grad():
        emb = encoder(t).cpu().numpy()   # (M, 32) L2-normalizado
    return emb


def score_cloud(features: np.ndarray, device: torch.device,
                scalar_stats=None, gt_labels: np.ndarray | None = None,
                **_) -> np.ndarray:
    """
    Scoring com memory bank adaptado ao domínio da nuvem de teste.
    Adiciona patches normais (scalar_label=0) da nuvem atual ao memory bank original.
    """
    encoder, orig_memory = _load_encoder(device)

    # Labels para identificar patches "normais" nesta nuvem
    scalar_labels = make_scalar_labels(features, gt_labels)

    # Extrai embeddings dos patches normais desta nuvem
    test_normal_embs = _extract_normal_patches(features, encoder, scalar_labels, device)

    # Constrói memory bank adaptado
    if test_normal_embs is not None and len(test_normal_embs) > 0:
        adapted_memory = np.concatenate([orig_memory, test_normal_embs], axis=0)
    else:
        adapted_memory = orig_memory

    # Score com memory bank adaptado
    if scalar_stats is None:
        # Constrói scalar_stats mínimo da própria nuvem
        scalar_stats = {
            'mu': np.array([features[:, 9].mean(),
                            features[:, 10].mean() if features.shape[1] > 10 else 0.0,
                            features[:, 11].mean() if features.shape[1] > 11 else 0.0]),
            'inv_cov': np.eye(3),
        }

    result = smb.score_cloud(encoder, adapted_memory, features, scalar_stats=scalar_stats)
    return result['score'].astype(np.float32)


def train_global(train_data: list, device: torch.device,
                 epochs: int = 200) -> tuple:
    """Reconstrói o memory bank usando TODOS os pontos normais do conjunto de treino.

    Normal = nuvens n_avaria inteiras + pontos label=0 das nuvens avaria.
    epochs é ignorado — MemBank não tem treino iterativo.
    """
    encoder, _ = _load_encoder(device)

    embeddings = []
    for d in train_data:
        if d['has_crack']:
            # pontos label=0 da avaria = normais confirmados pelo GT
            normal_mask = (d['labels'] == 0)
            if normal_mask.sum() < smb.K_PATCH_GLOBAL + 1:
                continue
            feats_normal = d['features'][normal_mask]
        else:
            feats_normal = d['features']

        try:
            tokens, _ = smb.build_patch_tokens(feats_normal, smb.M_PATCHES, seed=0)
        except Exception:
            continue
        if tokens is None or len(tokens) == 0:
            continue

        t = torch.tensor(tokens, dtype=torch.float32).to(device)
        with torch.no_grad():
            emb = encoder(t).cpu().numpy()
        embeddings.append(emb)

    if embeddings:
        global_memory = np.concatenate(embeddings, axis=0)
    else:
        # fallback: usa o memory bank original
        _, global_memory = _load_encoder(device)

    return encoder, global_memory


def score_global(model_bank: tuple, features: np.ndarray,
                 device: torch.device) -> np.ndarray:
    encoder, memory = model_bank
    scalar_stats = {
        'mu': np.array([features[:, 9].mean(),
                        features[:, 10].mean() if features.shape[1] > 10 else 0.0,
                        features[:, 11].mean() if features.shape[1] > 11 else 0.0]),
        'inv_cov': np.eye(3),
    }
    result = smb.score_cloud(encoder, memory, features, scalar_stats=scalar_stats)
    return result['score'].astype(np.float32)
