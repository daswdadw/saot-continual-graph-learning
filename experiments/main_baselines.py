import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathlib import Path
import yaml
from data.synthetic_tasks import make_synthetic_tasks
from baselines.common import run
from evaluation.metrics import average_performance, average_forgetting

try:
    from evaluation.metrics import write_result
except ImportError:
    # The repository's original metrics module predates the baseline bundle.
    # Keep this runner compatible without replacing that module.
    import csv
    import json
    import torch

    def write_result(out_dir, metrics, matrix, losses, state=None):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        with (out / 'performance_matrix.csv').open('w', newline='') as f:
            csv.writer(f).writerows(matrix.tolist())
        with (out / 'losses.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'loss'])
            writer.writerows(enumerate(losses))
        torch.save(state or {}, out / 'checkpoint.pt')

def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', default='configs/example.yaml'); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model', choices=['gcn','gae','replay'], default='gcn'); p.add_argument('--smoke-test', action='store_true'); p.add_argument('--output-root', default='results'); a = p.parse_args()
    c = yaml.safe_load(open(a.config)); n = 4 if a.smoke_test else int(c.get('num_tasks', 35)); tasks = make_synthetic_tasks(a.seed, n, 24 if a.smoke_test else 64, 8)
    learner, mat, losses = run(tasks, a.seed, 5 if a.smoke_test else 50, 200 if a.model == 'replay' else 0)
    out = Path(a.output_root) / a.model / 'synthetic' / 'class-il' / f'seed_{a.seed}'
    metrics = {'seed': a.seed, 'tasks': n, 'model': a.model, 'final_loss': losses[-1], 'average_performance': average_performance(mat), 'average_forgetting': average_forgetting(mat), 'smoke_test': a.smoke_test}
    write_result(out, metrics, mat, losses, learner.model.state_dict()); print(metrics)

if __name__ == '__main__': main()
