import os
import numpy as np
import torch
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion
from map_utils import get_drivable_mask, compute_sdf
import random
from nuscenes.eval.prediction.splits import get_prediction_challenge_split
from torch_geometric.data import Data


POS_SCALE = 25.0 #NORMALIZATION OF POSITIONS FOR EASIER LEARNING 
#(IN EVALUATION REMEMBER TO MULTIPLY AGAIN WITH X25 IN ORDER TO HAVE THE ACTUAL METERS!)

MAP_SIZE_M = 120   # 120m x 120m cost map (±60m γυρω απο το ego)

# ---  Ιστορικό του Δικού μας Οχήματος ---
def get_ego_history(nusc, current_sample, center_translation, inverse_quat, frames_back=4):
    trajectory = []
    trajectory_mask = []
    curr_sample_token = current_sample['token']
    
    for _ in range(frames_back + 1): # +1 για να πάρουμε και το τωρινό (t=0)
        if curr_sample_token == '':
            trajectory_mask.append(0.0)
            # Αν δεν υπάρχει πιο πίσω (πχ ξεκίνησε τώρα η σκηνή), αντιγράφουμε την τελευταία γνωστή θέση
            trajectory.append(trajectory[-1] if len(trajectory) > 0 else [0.0, 0.0])
            continue
            
        sample = nusc.get('sample', curr_sample_token)
        lidar_data = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        ego_pose = nusc.get('ego_pose', lidar_data['ego_pose_token'])
        
         # Ego-Centric Μετασχηματισμός (ΕΝΑ κοινό frame, κεντραρισμένο στο ego)

        global_pos = np.array(ego_pose['translation'])
        shifted = global_pos - center_translation
        local_pos = inverse_quat.rotate(shifted)
        trajectory_mask.append(1.0)

        trajectory.append([local_pos[0], local_pos[1]])
        curr_sample_token = sample['prev'] # Πάμε ένα καρέ πίσω!
        
    # Επειδή τα μαζέψαμε ανάποδα (t=0, t-1, t-2...), τα γυρνάμε στη σωστή σειρά
    trajectory.reverse() 
    trajectory_mask.reverse() 
    return trajectory, trajectory_mask



# ---  mellon του Δικού μας Οχήματος ---
def get_ego_future(nusc, current_sample, center_translation, inverse_quat, frames_forward=12):
    trajectory = []
    mask = []
    curr_sample_token = current_sample['next']
    
    for _ in range(frames_forward): 
        if curr_sample_token == '':
            trajectory.append(trajectory[-1] if len(trajectory) > 0 else [0.0, 0.0])
            mask.append(0.0)
            continue
            
        sample = nusc.get('sample', curr_sample_token)
        lidar_data = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        ego_pose = nusc.get('ego_pose', lidar_data['ego_pose_token'])
        
        global_pos = np.array(ego_pose['translation'])
        shifted = global_pos - center_translation
        local_pos = inverse_quat.rotate(shifted)
        
        trajectory.append([local_pos[0], local_pos[1]])
        mask.append(1.0)
        curr_sample_token = sample['next'] # Πάμε ένα καρέ μπροστα!

    return trajectory,mask


def split_by_scene(dataset, train_frac=0.70, val_frac=0.15, seed=0, shuffle=True):
    """Scene-level 3-way split.
    shuffle=True  -> τυχαιο (iid) split, αναμεμειγμενες τοποθεσιες  [ΚΑΝΟΝΙΚΟ]
    shuffle=False -> σειριακο split = γεωγραφικος διαχωρισμος       [ΠΕΙΡΑΜΑ domain-shift]
    """
    scene_ids = sorted(set(g[5] for g in dataset))
    if shuffle:
        random.Random(seed).shuffle(scene_ids)      
    n = len(scene_ids)
    train_ids = set(scene_ids[: int(train_frac*n)])
    val_ids   = set(scene_ids[int(train_frac*n) : int((train_frac+val_frac)*n)])
    test_ids  = set(scene_ids[int((train_frac+val_frac)*n) :])
    train = [g for g in dataset if g[5] in train_ids]
    val   = [g for g in dataset if g[5] in val_ids]
    test  = [g for g in dataset if g[5] in test_ids]
    return train, val, test

# --- history of other vehicles ---
def get_target_history(nusc, ann_token, center_translation, inverse_quat, frames_back=4):
    trajectory = []
    curr_ann_token = ann_token
    mask = []
    for _ in range(frames_back + 1):
        if curr_ann_token == '':
            mask.append(0.0)
            trajectory.append(trajectory[-1] if len(trajectory) > 0 else [0.0, 0.0])
            continue
            
        ann = nusc.get('sample_annotation', curr_ann_token)
        
        global_pos = np.array(ann['translation'])
        shifted = global_pos - center_translation
        local_pos = inverse_quat.rotate(shifted)
        
        trajectory.append([local_pos[0], local_pos[1]])
        curr_ann_token = ann['prev']
        mask.append(1.0)
    trajectory.reverse()
    mask.reverse()
    return trajectory,mask

#-- get target future  --
def get_target_future(nusc, ann_token, center_translation, inverse_quat, frames_forward=12):
    trajectory = []
    mask = []
    ann = nusc.get('sample_annotation',ann_token)
    curr_ann_token = ann['next'] #<-- t+1
    
    for _ in range(frames_forward):
        if curr_ann_token == '':
            #to oxima eksafanistike h teleiwse h skini padding
            trajectory.append(trajectory[-1] if len(trajectory) > 0 else [0.0, 0.0])
            mask.append(0.0)
            continue
            
        ann = nusc.get('sample_annotation', curr_ann_token)
        
        global_pos = np.array(ann['translation'])
        shifted = global_pos - center_translation
        local_pos = inverse_quat.rotate(shifted)
        
        trajectory.append([local_pos[0], local_pos[1]])
        mask.append(1.0)
        curr_ann_token = ann['next']
        
    return trajectory,mask



#creating the scene
def get_scene_sample_tokens(nusc, scene):
    tokens = []
    token = scene['first_sample_token']   # το πρώτο sample
    
    while token != '':
     
        tokens.append(token)
        token = nusc.get('sample',token)['next']
    return tokens




def build_graph_from_sample(nusc,sample):
   
    # 1.find where we are
    lidar_data = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    ego_pose = nusc.get('ego_pose', lidar_data['ego_pose_token'])
    ego_translation = np.array(ego_pose['translation'])
    inverse_quat = Quaternion(ego_pose['rotation']).inverse

    # 2. a list of nodes not just [x,y]  but 5 time spots
    nodes_data = []
    hist_mask_data = []
    future_data=[]
    future_mask_data=[]
    ego_fut,ego_mask = get_ego_future(nusc,sample,ego_translation,inverse_quat)
    future_data.append(ego_fut)
    future_mask_data.append(ego_mask)
    # get our history (node 0)
    ego_traj, ego_hmask = get_ego_history(nusc, sample, ego_translation, inverse_quat)
    nodes_data.append(ego_traj)

    hist_mask_data.append(ego_hmask)

    #get history loc (nodes) of the other cars
    for ann_token in sample['anns']:
        ann = nusc.get('sample_annotation', ann_token)
        if 'vehicle' in ann['category_name']:
            target_global = np.array(ann['translation'])
            shifted = target_global - ego_translation
            target_local = inverse_quat.rotate(shifted)
            
            if abs(target_local[0]) < 50 and abs(target_local[1]) < 50:
                target_traj,target_hmask = get_target_history(nusc, ann_token, ego_translation, inverse_quat)
                nodes_data.append(target_traj)
                hist_mask_data.append(target_hmask) 
                target_fut,target_mask = get_target_future(nusc,ann_token,ego_translation,inverse_quat)
                future_data.append(target_fut)
                future_mask_data.append(target_mask)
    # 3. TENSORINGGGGGGGGGG
    node_features = torch.tensor(nodes_data, dtype=torch.float32)
    num_nodes = node_features.shape[0]

    #create the FUTUREE
    future_features = torch.tensor(future_data,dtype=torch.float32)
    future_mask = torch.tensor(future_mask_data,dtype=torch.float32)

    
    # 4. Ακμές (Όπως ακριβώς πριν)
    sources = [i for i in range(num_nodes) for j in range(num_nodes) if i != j]
    targets = [j for i in range(num_nodes) for j in range(num_nodes) if i != j]
    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    node_features = node_features / POS_SCALE
    hist_mask = torch.tensor(hist_mask_data, dtype=torch.float32) 
    hist_mask = hist_mask.unsqueeze(-1)                                 # [N, 5] → [N, 5, 1]
    node_features = torch.cat([node_features, hist_mask], dim=-1) 
    future_features  = future_features  / POS_SCALE  
    drivable = get_drivable_mask(nusc, sample, ego_pose['translation'], ego_pose['rotation'], size_m=MAP_SIZE_M, canvas=200)
    penalty_map = torch.tensor(1.0 - drivable, dtype=torch.uint8)     #changed from float32 (because its 1 byte instead of 4)         # 1=OFF-road
    return node_features, future_features, future_mask, edge_index, penalty_map


def build_graph_for_target(nusc, helper, instance_token, sample_token):
    sample     = nusc.get('sample', sample_token)
    target_ann = helper.get_sample_annotation(instance_token, sample_token)

    center_translation = np.array(target_ann['translation'])      
    inverse_quat       = Quaternion(target_ann['rotation']).inverse     


    nodes_data = []
    hist_mask_data = []
    future_data=[]
    future_mask_data=[]

    

    target_fut,target_mask = get_target_future(nusc,target_ann['token'],center_translation,inverse_quat)
    future_data.append(target_fut)
    future_mask_data.append(target_mask)
    # get target history (node 0)
    target_traj,target_hmask  = get_target_history(nusc, target_ann['token'], center_translation, inverse_quat)
    ego_traj,ego_hmask  = get_ego_history (nusc, sample , center_translation, inverse_quat)
    nodes_data.append(target_traj)
    nodes_data.append(ego_traj)

    hist_mask_data.append(target_hmask)
    hist_mask_data.append(ego_hmask)



    #get history loc (nodes) of the other cars
    for ann_token in sample['anns']:
        ann = nusc.get('sample_annotation', ann_token)
        if ann['instance_token'] == instance_token: continue
        if 'vehicle' in ann['category_name'] or 'human' in ann['category_name']:                         
            nb_global = np.array(ann['translation'])                 
            shifted = nb_global - center_translation                
            nb_local = inverse_quat.rotate(shifted)                   
            
            if abs(nb_local[0]) < 50 and abs(nb_local[1]) < 50: 
                nb_traj,nb_hmask = get_target_history(nusc, ann_token, center_translation, inverse_quat)  
                nodes_data.append(nb_traj)                             
                hist_mask_data.append(nb_hmask)                      




    node_features = torch.tensor(nodes_data, dtype=torch.float32)
    num_nodes = node_features.shape[0]

    #create the FUTUREE
    future_features = torch.tensor(future_data,dtype=torch.float32)
    future_mask = torch.tensor(future_mask_data,dtype=torch.float32)

    
    sources = [i for i in range(num_nodes) for j in range(num_nodes) if i != j]
    targets = [j for i in range(num_nodes) for j in range(num_nodes) if i != j]
    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    node_features = node_features / POS_SCALE
    hist_mask = torch.tensor(hist_mask_data, dtype=torch.float32) 
    hist_mask = hist_mask.unsqueeze(-1)                                 # [N, 5] → [N, 5, 1]
    node_features = torch.cat([node_features, hist_mask], dim=-1) 
    future_features  = future_features  / POS_SCALE  
    drivable = get_drivable_mask(nusc, sample, target_ann['translation'], target_ann['rotation'], size_m=MAP_SIZE_M, canvas=200)
    penalty_map = torch.tensor(1.0 - drivable, dtype=torch.uint8)     #changed from float32 (because its 1 byte instead of 4)         # 1=OFF-road
    return node_features, future_features, future_mask, edge_index, penalty_map


def build_dataset(nusc):
    HIST, FUT = 4, 12
    all_graphs = []
    
    for scene_idx,scene in enumerate(nusc.scene):                          # για κάθε σκηνή
        tokens = get_scene_sample_tokens(nusc, scene) # όλα τα samples της
        anchors = tokens[HIST : len(tokens) - FUT]    # μόνο οι έγκυρες άγκυρες
        
        for anchor_token in anchors:                  # για κάθε άγκυρα
            # get anchor obj
            sample =   nusc.get('sample',anchor_token)

            # build da graph
            graph = build_graph_from_sample(nusc,sample)
            # add to all_graphs
            all_graphs.append(graph +(scene_idx,))
    
    return all_graphs




def build_split(nusc, helper, split_name):
    tokens = get_prediction_challenge_split(split_name, dataroot='data/raw')
    graphs = []
    for token in tokens:
        instance_token, sample_token = token.split('_')         
        graph = build_graph_for_target(nusc, helper,  instance_token, sample_token)
        graphs.append(graph + (token,))            
    return graphs


def to_pyg(graph, meters_per_px, clip_m):
    node_features, future, mask, edges, penalty_map, token = graph
    sdf = compute_sdf(penalty_map, meters_per_px, clip_m)
    sdf_u8 = (sdf * 255).round().to(torch.uint8)
    return Data(
        x           = node_features,             # [N, 5, 3]
        edge_index  = edges,                      # [2, E]   
        y           = future,                      # [1, 12, 2]
        y_mask      = mask,                      # [1, 12]
        penalty_map = penalty_map.unsqueeze(0),  # [200, 200] → [1, 200, 200]
        token       = token,
        sdf_map     = sdf_u8.unsqueeze(0),      #[1,200,200] uint8
    )

if __name__ == '__main__':
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataroot = os.path.join(current_dir, 'data', 'raw')
    nusc = NuScenes(version='v1.0-mini', dataroot=dataroot, verbose=False)
    
    dataset = build_dataset(nusc)
    print(f"✅ Έτοιμα {len(dataset)} γράφοι!")