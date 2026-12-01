"""Read-only AutoDL runtime inventory; no training, package installation or downloads."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, default=Path('runtime_logs'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = dict(python=sys.version, executable=sys.executable, platform=platform.platform())
    packages = {}
    for name in ('torch', 'dgl', 'torch-geometric', 'torch-sparse', 'torch-scatter',
                 'numpy', 'scipy', 'ogb', 'POT', 'geomloss', 'scikit-learn'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    runtime['packages'] = packages
    probes = {
        'cuda': "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); a=torch.randn(64,64,device='cuda'); (a@a).sum().backward() if a.requires_grad else print(float((a@a).sum())); print(torch.cuda.get_device_name(0))",
        'dgl_cuda': "import torch,dgl; g=dgl.graph(([0,1],[1,0])).to('cuda'); g.ndata['x']=torch.ones(2,3,device='cuda'); import dgl.function as fn; g.update_all(fn.copy_u('x','m'),fn.sum('m','h')); print(dgl.__version__,g.ndata['h'])",
        'pyg_cuda': "import torch; from torch_geometric.nn import GCNConv; c=GCNConv(3,4).cuda(); x=torch.ones(2,3,device='cuda'); e=torch.tensor([[0,1],[1,0]],device='cuda'); c(x,e).sum().backward(); print('PYG_CUDA_OK')",
        'pyg_sparse': "import torch; from torch_sparse import SparseTensor; from torch_scatter import scatter; a=SparseTensor.eye(3,3).cuda(); print(a.matmul(torch.ones(3,2,device='cuda'))); print(scatter(torch.ones(3,device='cuda'),torch.arange(3,device='cuda')))",
        'ot': "import torch,ot; x=torch.rand(4,3,device='cuda'); p=ot.unif(4,type_as=x); r=ot.gromov.semirelaxed_fused_gromov_wasserstein(torch.cdist(x,x),torch.eye(4,device='cuda'),torch.eye(4,device='cuda'),p=p); print(r.shape)",
    }
    results = {}
    for name, code in probes.items():
        try:
            result = subprocess.run([sys.executable, '-c', code], text=True,
                                    capture_output=True, timeout=90)
            results[name] = dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        except Exception as exc:
            results[name] = dict(returncode=-1, error=str(exc))
        print(name, 'PASS' if results[name]['returncode'] == 0 else 'FAIL', flush=True)
    runtime['compatibility'] = results
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=20)
        runtime['nvidia_smi'] = result.stdout + result.stderr
    except Exception as exc:
        runtime['nvidia_smi'] = str(exc)
    runtime['source_sha256'] = {
        str(p.relative_to(args.root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(args.root.rglob('*.py')) if '.git' not in p.parts
    }
    path = args.output / 'autodl_runtime.json'
    path.write_text(json.dumps(runtime, indent=2), encoding='utf-8')
    print('Saved', path, flush=True)
    print('This inventory does not mark any experiment complete.', flush=True)


if __name__ == '__main__':
    main()
