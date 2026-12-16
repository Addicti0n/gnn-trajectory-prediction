import torch
from data_builder import POS_SCALE, MAP_SIZE_M
from map_utils import offroad_flags

MISS_THRESH = 2.0     # μετρα: miss αν ΚΑΝΕΝΑ mode δεν μενει ολο μεσα στα 2m (max pointwise, επισημο nuScenes)
TOP_K = (1, 5, 10)    # επίσημα k του nuScenes prediction challenge


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    device = next(model.parameters()).device      
    all_ade  = {k: [] for k in TOP_K}
    all_fde  = {k: [] for k in TOP_K}
    all_maxd = {k: [] for k in TOP_K}
    all_off, all_gt_off = [], []

    for batch in loader:
        batch = batch.to(device)                                       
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

        w     = weights[full]                               # [M, K]
        order = w.argsort(dim=1, descending=True)           # [M, K] πιο πιθανό mode πρώτο
        ade_sorted   = dist.mean(dim=2).gather(1, order)     # [M, K] ADE ανά mode, σε σειρά πιθανότητας
        fde_sorted   = dist[:, :, -1].gather(1, order)        # [M, K] FDE ανά mode, ίδια σειρά
        worst_sorted = dist.max(dim=2).values.gather(1, order)  # [M, K] χειρότερο σημείο ανά mode, ίδια σειρά
 
        for k in TOP_K:
            all_ade[k].append(ade_sorted[:, :k].min(dim=1).values)       
            all_fde[k].append(fde_sorted[:, :k].min(dim=1).values)
            all_maxd[k].append(worst_sorted[:, :k].min(dim=1).values)


        all_off.append(offroad_flags(m * POS_SCALE, maps, MAP_SIZE_M))
        #GT in meters
        gt_m= future[full] * POS_SCALE   #[M,12,2]


        #OFF-ROAD OF GT
        all_gt_off.append(offroad_flags(gt_m.unsqueeze(1), maps, MAP_SIZE_M).squeeze(1))   # [M]
    
    
    results = {}
    for k in TOP_K:
        ade  = torch.cat(all_ade[k])  * POS_SCALE      # [όλοι οι στόχοι] σε μέτρα
        fde  = torch.cat(all_fde[k])      * POS_SCALE
        maxd = torch.cat(all_maxd[k])      * POS_SCALE
        results[f'minADE_{k}'] = ade.mean().item()
        results[f'minFDE_{k}'] = fde.mean().item()
        results[f'MR_{k}']     = (maxd > MISS_THRESH).float().mean().item()

    results['offroad']    = torch.cat(all_off).mean().item()       # % προβλεπόμενων τροχιών εκτός δρόμου
    results['offroad_gt'] = torch.cat(all_gt_off).mean().item()                     # % ΠΡΑΓΜΑΤΙΚΩΝ τροχιών εκτός δρόμου («πάτωμα»)
    return results