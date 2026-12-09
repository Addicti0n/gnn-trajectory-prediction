import torch
from nuscenes.nuscenes import NuScenes
from nuscenes.prediction import PredictHelper
from data_builder import build_split

nusc   = NuScenes(version='v1.0-trainval', dataroot='data/raw', verbose=False)
helper = PredictHelper(nusc)

for split_name in ['train', 'train_val', 'val']:
    graphs = build_split(nusc,helper,split_name)
    out = f'dataset_{split_name}.pt'
    torch.save(graphs, out)
    print(f'{split_name}: {len(graphs)} graphs -> {out}')