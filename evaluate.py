import torch
from data_builder import POS_SCALE, MAP_SIZE_M
from map_utils import offroad_flags

MISS_THRESH = 2.0     # μετρα: miss αν ΚΑΝΕΝΑ mode δεν μενει ολο μεσα στα 2m (max pointwise, επισημο nuScenes)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_ade, all_fde, all_off,  all_static, all_gt_off,all_maxd = [], [], [], [], [], []

    for batch in loader:
        means, scales, weights, _ = model(batch.x, batch.edge_index)
        target_idx = batch.ptr[:-1]
        means = means[target_idx]
        scales = scales[target_idx]
        weights = weights[target_idx]
        future      = batch.y
        mask        = batch.y_mask
        penalty_map = batch.penalty_map
        K, T = means.shape[1], means.shape[2]

        # (2.3) ΙΔΙΟΣ παρονομαστης παντου: μονο οχηματα με ΠΛΗΡΕΣ μελλον
        full = (mask.sum(dim=1) == 12)
        if full.sum() == 0:
            continue

        m  = means[full]                    # [M,K,T,2]
        gt = future[full].unsqueeze(1)      # [M,1,T,2]
        M  = m.shape[0]
        maps = penalty_map[full]            # [M, 200, 200]

        dist = torch.norm(m - gt, dim=-1)                    # [M,K,T]
        all_ade.append(dist.mean(dim=2).min(dim=1).values)   # [M] best-of-K
        all_fde.append(dist[:, :, -1].min(dim=1).values)     # [M]
        #original nuscenes MR rules (all spots of the mode must be <2 to be corret)
        worst = dist.max(dim=2).values        # [M, K]  χειρότερο σημείο κάθε mode
        best_worst = worst.min(dim=1).values  # [M]     καλύτερο mode
        all_maxd.append(best_worst)

        all_off.append(offroad_flags(m * POS_SCALE, maps, MAP_SIZE_M))
        #GT in meters
        gt_m= future[full] * POS_SCALE   #[M,12,2]
        #static vehicles (parked)
        moved= torch.norm(gt_m[:,-1] - gt_m[:,0],dim=-1) # [M]
        all_static.append(moved<1.0)

        #OFF-ROAD OF GT
        all_gt_off.append(offroad_flags(gt_m.unsqueeze(1), maps, MAP_SIZE_M).squeeze(1))   # [M]

    ade   = torch.cat(all_ade) * POS_SCALE      # -> μετρα
    fde   = torch.cat(all_fde) * POS_SCALE
    off   = torch.cat(all_off)                  # [total_M, K]
   
    static = torch.cat(all_static)
    gt_off = torch.cat(all_gt_off)
    maxd = torch.cat(all_maxd) * POS_SCALE            # → μέτρα

    moving = ~static

    return {
        'minADE':  ade.mean().item(),
        'minFDE':  fde.mean().item(),
        'MR':      (maxd > MISS_THRESH).float().mean().item(),    # (2.5)
        'offroad': off.mean().item(),


                # --- μόνο ΚΙΝΟΥΜΕΝΑ (οι «δύσκολες ερωτήσεις») ---
        'minADE_moving':  ade[moving].mean().item(),
        'minFDE_moving':  fde[moving].mean().item(),
        'MR_moving':      (maxd[moving] > MISS_THRESH).float().mean().item(),
        'offroad_moving': off[moving].mean().item(),
        'MR_fde':  (fde > MISS_THRESH).float().mean().item(),    # παλιός ορισμός (μόνο τελικό σημείο)

        # --- το «πάτωμα»: off-road της ΠΡΑΓΜΑΤΙΚΟΤΗΤΑΣ ---
        'offroad_gt':        gt_off.mean().item(),
        'offroad_gt_moving': gt_off[moving].mean().item(),

    }
