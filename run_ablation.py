import os
import subprocess
import sys

CONFIGS = [               # (lambda, cost map): one row of the ablation table
    (0.0, 'combo'),       # no map loss (map is ignored when lambda = 0)
    (5.0, 'binary'),
    (5.0, 'sdf'),
    (5.0, 'combo'),
]
SEEDS = [0, 1, 2]

os.makedirs('logs', exist_ok=True)

for seed in SEEDS:
    for lam, cost_map in CONFIGS:
        name = f'lambda{lam:g}_{cost_map}_seed{seed}'

        if os.path.exists(f'model_{name}.pth'):
            print(f'skip {name} (already done)', flush=True)
            continue

        cmd = [sys.executable, '-u', 'train.py',
               '--lam', str(lam), '--cost_map', cost_map, '--seed', str(seed)]

        print(f'run  {name} ...', flush=True)
        with open(f'logs/{name}.txt', 'w') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        print(f'done {name} (exit code {result.returncode})', flush=True)
