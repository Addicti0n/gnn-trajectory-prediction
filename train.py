import argparse
import os
import torch
from data_builder import POS_SCALE, MAP_SIZE_M, to_pyg
from model import TrajectoryPredictor
from loss import laplacian_mdn_loss
from evaluate import evaluate
from map_utils import offroad_penalty_weighted
from torch_geometric.loader import DataLoader


parser = argparse.ArgumentParser()
parser.add_argument('--lam', type=float, default=5.0)
parser.add_argument('--cost_map', type=str, default='combo', choices=['sdf', 'binary', 'combo'])
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--eval_split', type=str, default='test', choices=['val', 'test'])
parser.add_argument('--out_dir', type=str, default='.')
args = parser.parse_args()

EPOCHS = 64
LAMBDA = args.lam              # βαρος off-road penalty
GOAL_W = 1.0                   # βαρος goal auxiliary loss
CLIP_M = 5.0                   # SDF ceiling (meters)
COST_MAP = args.cost_map       # binary, sdf, combo (binary+sdf)
METERS_PER_PX = MAP_SIZE_M/200
BATCH_SIZE = 64
SEED = args.seed                # random seed (0, 1, 2, ...)
EVAL_SPLIT = args.eval_split   # final evaluation: 'val' (tuning) or 'test' (final results)
OUT_DIR = args.out_dir         # folder where the model is saved

torch.manual_seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')
print(f'LAMBDA: {LAMBDA}')
print(f'COST_MAP: {COST_MAP}')
print(f'SEED: {SEED}')
print(f'EVAL_SPLIT: {EVAL_SPLIT}')
print(f'OUT_DIR: {OUT_DIR}')


train_set = torch.load('dataset_train.pt', weights_only=False)
val_set   = torch.load('dataset_train_val.pt', weights_only=False)
test_set  = torch.load('dataset_val.pt', weights_only=False)
print(f'Graphs: {len(train_set)}/{len(val_set)}/{len(test_set)}')

train_data = [to_pyg(g, METERS_PER_PX, CLIP_M) for g in train_set]
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)

val_data    = [to_pyg(g, METERS_PER_PX, CLIP_M) for g in val_set]
test_data   = [to_pyg(g, METERS_PER_PX, CLIP_M) for g in test_set]
val_loader  = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

model = TrajectoryPredictor().to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


for epoch in range(EPOCHS):
    model.train()
   
    total_loss = 0.0
    for batch in train_loader:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()
        means, scales, weights, goals = model(batch.x, batch.edge_index)
        target_idx = batch.ptr[:-1]
        means = means[target_idx]
        scales = scales[target_idx]
        weights = weights[target_idx]
        goals = goals[target_idx]
        future = batch.y     # [B, 12, 2]
        mask   = batch.y_mask      # [B, 12]
        mdn = laplacian_mdn_loss(means, scales, weights, future, mask)   

        if COST_MAP == "sdf":
            cost_map = batch.sdf_map.float() / 255
        elif COST_MAP == "combo":
            cost_map = (batch.sdf_map.float() / 255 + batch.penalty_map.float()) / 2     # [B, 200, 200]
        elif COST_MAP == "binary":
            cost_map = batch.penalty_map.float()
        else:
            raise ValueError(f"Unknown COST_MAP: {COST_MAP} (use binary, sdf or combo)")

        offroad = offroad_penalty_weighted(means * POS_SCALE, weights, mask, cost_map, MAP_SIZE_M)
        valid = mask[:, -1] == 1
        if valid.any():
            gt_end = future[valid, -1, :]
            g      = goals[valid]
            d      = ((g - gt_end.unsqueeze(1))**2).sum(-1)
            goal_loss = d.min(dim=1).values.mean()
        else:
            goal_loss = torch.zeros((), device=means.device)

        loss = mdn + LAMBDA*offroad + GOAL_W*goal_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()

    avg = total_loss / len(train_loader)

    lr = scheduler.get_last_lr()[0]
    scheduler.step()

    r = evaluate(model, val_loader)

    print(f"epoch {epoch}: loss={avg:.2f} | ADE={r['minADE_5']:.2f}m | FDE={r['minFDE_5']:.2f}m | "
          f"MR={r['MR_5']*100:.0f}% | off={r['offroad']*100:.0f}% | lr={lr:.6f}")

os.makedirs(OUT_DIR, exist_ok=True)
torch.save(model.state_dict(), os.path.join(OUT_DIR, f'model_lambda{LAMBDA:g}_{COST_MAP}_seed{SEED}.pth'))

# --- Τελικη αξιολογηση: VAL για tuning, TEST μονο για τα τελικα αποτελεσματα (μια φορα!) ---
if EVAL_SPLIT == 'val':
    r = evaluate(model, val_loader)
    print("--- VAL (tuning) ---")
else:
    r = evaluate(model, test_loader)
    print("--- TEST (unbiased) ---")
print(f"minADE  k1={r['minADE_1']:.2f}m  k5={r['minADE_5']:.2f}m  k10={r['minADE_10']:.2f}m")
print(f"minFDE  k1={r['minFDE_1']:.2f}m  k5={r['minFDE_5']:.2f}m  k10={r['minFDE_10']:.2f}m")

print(f"MR      k1={r['MR_1']*100:.1f}%  k5={r['MR_5']*100:.1f}%   k10={r['MR_10']*100:.1f}% ")
print(f"off-road={r['offroad']*100:.1f}%")

