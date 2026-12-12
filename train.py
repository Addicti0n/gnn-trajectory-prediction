import torch
from data_builder import POS_SCALE, MAP_SIZE_M
from model import TrajectoryPredictor
from loss import laplacian_mdn_loss
from evaluate import evaluate
from map_utils import offroad_penalty_weighted, compute_cost_map
import random

train_set = torch.load('dataset_train.pt', weights_only=False)
val_set   = torch.load('dataset_train_val.pt', weights_only=False)
test_set  = torch.load('dataset_val.pt', weights_only=False)
print(f'Graphs: {len(train_set)}/{len(val_set)}/{len(test_set)}')

model = TrajectoryPredictor()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
EPOCHS = 40
LAMBDA = 5.0  #0.0       # βαρος off-road penalty
GOAL_W = 1.0        # βαρος goal auxiliary loss
CLIP_M = 5.0 # SDF ceiling (meters)
METERS_PER_PX = MAP_SIZE_M/200


for epoch in range(EPOCHS):
    model.train()
    random.shuffle(train_set)
    total_loss = 0.0

    for node_features, future, mask, edges, penalty_map, _ in train_set:
        optimizer.zero_grad()
        means, scales, weights, goals = model(node_features, edges)
        means = means[0:1]
        scales = scales[0:1]
        weights = weights[0:1]
        goals = goals[0:1]
        mdn = laplacian_mdn_loss(means, scales, weights, future, mask)   
        cost_map = compute_cost_map(penalty_map,METERS_PER_PX,CLIP_M)
        offroad = offroad_penalty_weighted(means * POS_SCALE, weights ,mask, cost_map, MAP_SIZE_M)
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

    avg = total_loss / len(train_set)
    r = evaluate(model, val_set)



    print(f"epoch {epoch}: loss={avg:.2f} | ADE={r['minADE']:.2f}m | FDE={r['minFDE']:.2f}m | "
          f"MR={r['MR']*100:.0f}% | off={r['offroad']*100:.0f}%")

# --- Τελικη αξιολογηση στο TEST (μια φορα!) ---
torch.save(model.state_dict(), f'model_lambda{LAMBDA:g}.pth')

r = evaluate(model, test_set)

print(f"--- TEST (unbiased) --- ADE={r['minADE']:.2f}m | FDE={r['minFDE']:.2f}m | "
      f"MR={r['MR']*100:.1f}% | off-road={r['offroad']*100:.1f}%")


print(f"    (moving)           ADE={r['minADE_moving']:.2f}m | FDE={r['minFDE_moving']:.2f}m | "
      f"MR={r['MR_moving']*100:.1f}% | off-road={r['offroad_moving']*100:.1f}%")
