"""One fresh process per adapter to isolate upstream modules with common names."""
import argparse
import json
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    c=json.loads(args.config.read_text(encoding='utf-8'))
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required; use AutoDL')
    torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
    method=c['method']
    if method=='saot':from run_saot import run
    elif method in ('twp','ergnn'):from run_cglb import run
    elif method in ('cat','puma'):from run_condensation import run
    elif method=='trace':from run_trace import run
    elif method=='taco':from run_taco import run
    elif method=='joint':from run_joint import run
    elif method in ('gae','dgi','gbt','gcn_clu','gcn_par','gcn_comp'):from run_static_ssl import run
    elif method=='riegrace':
        raise RuntimeError('No verified public RieGrace author source located. This cell stays blocked; no surrogate is used.')
    else:raise ValueError(method)
    run(c,args.root,args.output)


if __name__=='__main__':main()
