# DEPRECATED — treino v1 para inferência via predict_test.py; ambos supersedidos pelo benchmark v2.
"""
train_full.py — Treina ScalarGAT, ScalarMAE e PTv3-Binary no dataset completo e salva pesos.

Necessário para depois rodar inferência cega em data/test/ via predict_test.py.
Pesos salvos em:
  results_scalar_gat/model_full_<ts>.pt
  results_scalar_mae/model_full_<ts>.pt
  results_ptv3_binary/head_full_<ts>.pt  (backbone PTv3 frozen — só o head)
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import copy
import numpy as np
import torch
from datetime import datetime

from utils.config import BASE_PATH, DATA_TRAIN_BIN, setup_logging
from utils.data import load_folder
import scalar_membank as smb

log = setup_logging(f'{BASE_PATH}/logs_train_full')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ─────────────────────────────────────────────────────────────────────────────
# ScalarGAT
# ─────────────────────────────────────────────────────────────────────────────

def train_scalar_gat(labeled: list, normals: list, ts: str) -> str:
    from scalar_gat import train_one_fold, _build_edge_index, K_GRAPH

    log.info(f"\n{'='*55}\n  ScalarGAT — Treino Completo\n{'='*55}")

    rng = np.random.default_rng(42)
    n_val = max(1, int(0.2 * len(labeled)))
    val_idx = set(rng.choice(len(labeled), n_val, replace=False).tolist())
    val_clouds = [labeled[i] for i in val_idx]
    tr_clouds  = [labeled[i] for i in range(len(labeled)) if i not in val_idx] + normals

    for d in labeled + normals:
        if 'edge_index' not in d:
            d['edge_index'] = _build_edge_index(
                d['features'][:, :3].astype(np.float32), K_GRAPH)

    model = train_one_fold(tr_clouds, val_clouds, fold_label='full', verbose=True)

    out_dir = f'{BASE_PATH}/results_scalar_gat'
    os.makedirs(out_dir, exist_ok=True)
    path = f'{out_dir}/model_full_{ts}.pt'
    torch.save(model.state_dict(), path)
    log.info(f"ScalarGAT salvo: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# ScalarMAE
# ─────────────────────────────────────────────────────────────────────────────

def train_scalar_mae(labeled: list, normals: list, ts: str) -> str:
    from scalar_mae import pretrain, finetune

    log.info(f"\n{'='*55}\n  ScalarMAE — Treino Completo\n{'='*55}")

    rng = np.random.default_rng(42)
    n_val = max(1, int(0.2 * len(labeled)))
    val_idx = set(rng.choice(len(labeled), n_val, replace=False).tolist())
    val_clouds = [labeled[i] for i in val_idx]
    tr_clouds  = [labeled[i] for i in range(len(labeled)) if i not in val_idx]

    pretrained = pretrain(normals)
    model = finetune(pretrained, tr_clouds, normals, val_clouds)

    out_dir = f'{BASE_PATH}/results_scalar_mae'
    os.makedirs(out_dir, exist_ok=True)
    path = f'{out_dir}/model_full_{ts}.pt'
    torch.save(model.state_dict(), path)
    log.info(f"ScalarMAE salvo: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# PTv3-Binary (backbone frozen, salva apenas o head)
# ─────────────────────────────────────────────────────────────────────────────

def train_ptv3(labeled: list, normals: list, ts: str) -> str:
    from ptv3_binary import (build_binary_model, _encode_clouds,
                              NUM_EPOCHS, PATIENCE, LR_HEAD,
                              VAL_SPLIT, POS_WEIGHT_CAP)
    from scalar_gat import binary_focal_loss, compute_pos_weight
    from utils.augmentation import CrackDatabase, crack_paste

    log.info(f"\n{'='*55}\n  PTv3-Binary — Treino Completo\n{'='*55}")

    db = CrackDatabase(labeled)
    synthetic = []
    if len(db) > 0:
        rng = np.random.default_rng(42)
        for n_cloud in normals:
            for _ in range(2):
                synthetic.append(crack_paste(n_cloud, db.sample(rng), rng))
    log.info(f"Dataset: {len(labeled)} avaria | {len(normals)} normais | "
             f"{len(synthetic)} sintéticos")

    all_train = labeled + normals + synthetic
    n_val  = max(1, int(len(all_train) * VAL_SPLIT))
    val_raw = all_train[:n_val]
    tr_raw  = all_train[n_val:]

    teacher, head = build_binary_model()
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    pos_weight = compute_pos_weight(labeled, DEVICE).clamp(max=POS_WEIGHT_CAP)
    log.info(f"pos_weight={pos_weight.item():.2f}")

    log.info(f"Pré-computando features de {len(tr_raw)} treino + {len(val_raw)} val...")
    tr_enc  = [e for e in _encode_clouds(teacher, tr_raw)  if e is not None]
    val_enc = [e for e in _encode_clouds(teacher, val_raw) if e is not None]
    log.info(f"Encoding pronto — {len(tr_enc)} treino, {len(val_enc)} val")

    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=1e-4)
    best_val   = float('inf')
    patience   = 0
    best_state = copy.deepcopy(head.state_dict())
    rng_np = np.random.default_rng(42)

    for epoch in range(NUM_EPOCHS):
        head.train()
        rng_np.shuffle(tr_enc)
        epoch_loss = 0.0
        for enc in tr_enc:
            x = enc['feats'] + torch.randn_like(enc['feats']) * 0.01
            y = enc['labels']
            logits = head(x).squeeze(-1)
            loss   = binary_focal_loss(logits, y, pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item()

        head.eval()
        val_loss = 0.0
        with torch.no_grad():
            for enc in val_enc:
                val_loss += binary_focal_loss(
                    head(enc['feats']).squeeze(-1), enc['labels'], pos_weight).item()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            log.info(f"  ep {epoch+1:3d}/{NUM_EPOCHS} | "
                     f"train={epoch_loss/max(len(tr_enc),1):.4f} val={val_loss:.4f}")

        if val_loss < best_val:
            best_val   = val_loss
            best_state = copy.deepcopy(head.state_dict())
            patience   = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                log.info(f"  Early stop ep {epoch+1}")
                break

    head.load_state_dict(best_state)

    out_dir = f'{BASE_PATH}/results_ptv3_binary'
    os.makedirs(out_dir, exist_ok=True)
    path = f'{out_dir}/head_full_{ts}.pt'
    torch.save(head.state_dict(), path)
    log.info(f"PTv3 head salvo: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ts = datetime.now().strftime('%d%m%Y_%H%M%S')
    sep = '═' * 60
    log.info(f"\n{sep}")
    log.info(f"  train_full.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"  Device: {DEVICE}")
    log.info(f"{sep}\n")

    all_data = load_folder(DATA_TRAIN_BIN)
    labeled  = [d for d in all_data if d.get('has_crack') and d['labels'] is not None]
    normals  = [d for d in all_data if not d.get('has_crack', False)]
    log.info(f"Dataset: {len(labeled)} avaria | {len(normals)} normais")

    # Mesma normalização global usada no predict_test.py
    smb.apply_global_scalar_norm(all_data)
    labeled = [d for d in all_data if d.get('has_crack') and d['labels'] is not None]
    normals = [d for d in all_data if not d.get('has_crack', False)]

    gat_path  = train_scalar_gat(labeled, normals, ts)
    mae_path  = train_scalar_mae(labeled, normals, ts)
    ptv3_path = train_ptv3(labeled, normals, ts)

    print(f"\n{sep}")
    print(f"  Pesos salvos:")
    print(f"  ScalarGAT : {gat_path}")
    print(f"  ScalarMAE : {mae_path}")
    print(f"  PTv3-head : {ptv3_path}")
    print(f"{sep}\n")


if __name__ == '__main__':
    main()
