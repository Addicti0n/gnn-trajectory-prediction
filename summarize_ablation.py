"""Summarize the ablation: parse the TEST block of every log -> mean ± std per experiment."""
import glob
import os
import statistics

LOG_DIR = 'logs'
EXPERIMENTS = ['lambda0_combo', 'lambda5_binary', 'lambda5_sdf', 'lambda5_combo']
METRICS = ['minADE_1', 'minADE_5', 'minADE_10', 'minFDE_5', 'MR_5', 'offroad']


# --- 4a: one log -> dict of floats ---
def parse_log(path):
    """'logs/x.txt' -> {'minADE_1': 4.36, 'minADE_5': 2.38, ..., 'offroad': 10.5}"""
    results = {}
    with open(path) as f:
        for line in f:
            if line.startswith(('minADE', 'minFDE', 'MR')):
                parts = line.split()                  # ['minADE', 'k1=4.36m', 'k5=2.38m', 'k10=1.70m']
                for part in parts[1:]:
                    k, value = part.split('=')        # 'k5', '2.38m'
                    results[f'{parts[0]}_{k[1:]}'] = float(value.rstrip('m%'))
            elif line.startswith('off-road'):
                _, value = line.strip().split('=')    # 'off-road', '10.5%'
                results['offroad'] = float(value.rstrip('%'))
    return results


# --- 4b: all logs -> grouped by experiment ---
def group_runs(log_dir):
    """{'lambda5_sdf': [results_seed0, results_seed1, results_seed2], ...}"""
    groups = {}
    for path in sorted(glob.glob(os.path.join(log_dir, '*.txt'))):
        name = os.path.splitext(os.path.basename(path))[0]   # 'lambda5_sdf_seed1'
        experiment = name.rsplit('_seed', 1)[0]               # 'lambda5_sdf'
        results = parse_log(path)
        if 'offroad' not in results:                          # run crashed / unfinished
            print(f'WARNING: no TEST block in {path}, skipped')
            continue
        groups.setdefault(experiment, []).append(results)
    return groups


# --- 4c: mean ± std table ---
def print_table(groups):
    print(f"{'experiment':<16}" + ''.join(f'{m:>15}' for m in METRICS) + '    n')
    for exp in EXPERIMENTS:
        runs = groups.get(exp, [])
        row = f'{exp:<16}'
        for m in METRICS:
            values = [r[m] for r in runs]
            mean = statistics.mean(values)
            std = statistics.stdev(values)                    # sample std (n-1)
            row += f'{mean:>9.2f} ±{std:>4.2f}'
        print(row + f'{len(runs):>5}')


if __name__ == '__main__':
    print_table(group_runs(LOG_DIR))
