"""AutoDL installer: preserve PyTorch; choose wheels from official indexes.

Never downgrades torch. GPU execution is verified separately by acceptance.py.
"""
import argparse
import html
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import urlopen
from urllib.parse import urljoin,unquote


def pip(*args):
    subprocess.run([sys.executable,'-m','pip',*args],check=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--skip-dgl',action='store_true')
    args=p.parse_args()
    import torch
    if not torch.cuda.is_available():raise SystemExit('CUDA-enabled PyTorch required in the selected AutoDL environment')
    version=torch.__version__.split('+')[0]
    major,minor,patch=version.split('.')[:3]
    cuda=torch.version.cuda
    if not cuda:raise SystemExit('This PyTorch is CPU-only')
    cu='cu'+cuda.replace('.','')
    before=torch.__version__
    print('Preserving PyTorch',before,'CUDA',cuda,'GPU',torch.cuda.get_device_name(),flush=True)
    pip('install','POT','matplotlib','tqdm','progressbar2',
        'pygsp==0.5.1','sortedcontainers','quadprog','metis')
    # PyG wheel releases typically use the x.y.0 compatibility index for the
    # complete x.y.* torch series. URL comes from the official data.pyg.org.
    index=f'https://data.pyg.org/whl/torch-{major}.{minor}.0+{cu}.html'
    with urlopen(index,timeout=60) as r:page=r.read().decode()
    if '.whl' not in page:raise SystemExit('No matching official PyG wheel index: '+index)
    pip('install','pyg_lib','torch_scatter','torch_sparse','-f',index,'--only-binary=:all:')
    pip('install','torch-geometric')
    if not args.skip_dgl:
        try:
            import dgl
            print('Retaining installed DGL',dgl.__version__,flush=True)
        except ImportError:
            # DGL 1.1 has no GraphBolt binary tied to a particular torch minor.
            # Find an actual wheel matching Python/CUDA before invoking pip.
            py=f'cp{sys.version_info.major}{sys.version_info.minor}'
            index=f'https://data.dgl.ai/wheels/{cu}/repo.html'
            with urlopen(index,timeout=60) as r:page=r.read().decode()
            wheels=[]
            for href in re.findall(r'href=[\"\']([^\"\']+)',page):
                decoded=unquote(html.unescape(href))
                if ('dgl-1.1.3' in decoded and py in decoded and 'linux' in decoded and 'x86_64' in decoded):
                    wheels.append(urljoin(index,html.unescape(href)))
            if not wheels:
                raise SystemExit('No DGL 1.1.3 CUDA wheel for this environment. Keep current torch and use BUILD_DGL.md, or use an Ampere/Ada AutoDL instance with a matching released DGL wheel. No CPU wheel was silently installed.')
            pip('install',wheels[-1],'--no-deps')
    import importlib.metadata
    if importlib.metadata.version('torch')!=before:
        raise SystemExit('PyTorch version changed unexpectedly; stop and restore the original environment')
    print('DEPENDENCIES_INSTALLED; run adapters/acceptance.py for GPU verification',flush=True)


if __name__=='__main__':main()
