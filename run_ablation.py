import argparse
import os
import subprocess
import sys

# Each plan: which (lambda, cost map) configs, which seeds, which split for the final evaluation.
PLANS = {
    # lambda sweep: choose lambda on VAL only (rule: lowest off-road with minADE_5 <= +5% vs lambda=0)
    'sweep': {
        'configs': [(0.0, 'combo'), (5.0, 'combo'), (20.0, 'combo'), (50.0, 'combo'), (100.0, 'combo'), (200.0, 'combo'), (500.0, 'combo')],
        'seeds': [0, 1],
        'eval_split': 'val',
    },
    # final ablation: one row of the thesis table per config, reported on TEST
    'ablation': {
        'configs': [(0.0, 'combo'),     # no map loss (map is ignored when lambda = 0)
                    (100.0, 'binary'),
                    (100.0, 'sdf'),
                    (100.0, 'combo')],
        'seeds': [0, 1, 2],
        'eval_split': 'test',
    },
}

parser = argparse.ArgumentParser()
parser.add_argument('--plan', type=str, required=True, choices=list(PLANS))
args = parser.parse_args()

plan = PLANS[args.plan]
out_dir = os.path.join('runs', args.plan)          # runs/sweep or runs/ablation
log_dir = os.path.join(out_dir, 'logs')
os.makedirs(log_dir, exist_ok=True)

for seed in plan['seeds']:
    for lam, cost_map in plan['configs']:
        name = f'lambda{lam:g}_{cost_map}_seed{seed}'

        if os.path.exists(os.path.join(out_dir, f'model_{name}.pth')):
            print(f'skip {name} (already done)', flush=True)
            continue

        cmd = [sys.executable, '-u', 'train.py',
               '--lam', str(lam), '--cost_map', cost_map, '--seed', str(seed),
               '--eval_split', plan['eval_split'], '--out_dir', out_dir]

        print(f'run  {name} ...', flush=True)
        with open(os.path.join(log_dir, f'{name}.txt'), 'w') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        print(f'done {name} (exit code {result.returncode})', flush=True)
