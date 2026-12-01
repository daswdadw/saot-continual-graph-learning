"""Common evaluation, upstream imports, provenance, and result writing."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import random
import sys
import time
import numpy as np
import torch
from probe_protocol import fit_probe, metrics
from data import sha, write_json

ROOT = Path(__file__).resolve().parents[1]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def path_for(name, subdir=''):
    path = ROOT / name / subdir
    sys.path.insert(0, str(path))
    return path


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dgl_compat():
    import dgl
    import dgl.function as fn
    if not hasattr(fn, 'copy_src'):
        def copy_src(src=None, out=None):
            return fn.copy_u(src, out)
        fn.copy_src = copy_src
    if not hasattr(dgl.dataloading, 'NodeDataLoader'):
        dgl.dataloading.NodeDataLoader = dgl.dataloading.DataLoader
    return dgl


def sync():
    torch.cuda.synchronize()


def evaluate_ssl(encode, tasks, stage, c):
    """encode(task)->CPU embeddings; common train/validation/test-only probes."""
    result = []
    devices = [torch.cuda.current_device()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            parts = [(encode(tasks[i]).detach().cpu(), tasks[i]) for i in range(stage+1)]
            if c['scenario'] == 'class':
                offsets, offset = [], 0
                for z, task in parts:
                    offsets.append(offset)
                    offset += len(z)
                z_all = torch.cat([z for z, _ in parts]).cuda()
                y_all = torch.cat([t['y'] for _, t in parts]).cuda()
                train = torch.cat([t['train_mask'].nonzero().flatten()+k for (_, t), k in zip(parts, offsets)])
                val = torch.cat([t['val_mask'].nonzero().flatten()+k for (_, t), k in zip(parts, offsets)])
                probe, _ = fit_probe(z_all, y_all, train, val, 2*(stage+1),
                                     seed=c['seed']+10000+stage, epochs=c['probe_epochs'])
            for i, (z, task) in enumerate(parts):
                z, y = z.cuda(), task['y'].cuda()
                if c['scenario'] == 'task':
                    y = y-2*i
                    probe, _ = fit_probe(z, y, task['train_mask'].nonzero().flatten(),
                                         task['val_mask'].nonzero().flatten(), 2,
                                         seed=c['seed']+10000+stage*100+i, epochs=c['probe_epochs'])
                mask = task['test_mask'].cuda()
                with torch.no_grad():
                    result.append(float((probe(z[mask]).argmax(1)==y[mask]).float().mean()))
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    return result


def evaluate_supervised(predict, tasks, stage, scenario):
    result = []
    with torch.no_grad():
        for i in range(stage+1):
            task = tasks[i]
            logits = predict(task)
            lo, hi = (2*i, 2*i+2) if scenario == 'task' else (0, 2*stage+2)
            mask = task['test_mask'].to(logits.device)
            pred = logits[mask, lo:hi].argmax(1)+lo
            result.append(float((pred == task['y'][task['test_mask']].to(logits.device)).float().mean()))
    return result


class Recorder:
    def __init__(self, output, c, tasks):
        self.output = Path(output)
        if (self.output/'COMPLETE.json').exists():
            raise FileExistsError(f'Completed result already exists: {output}; use queue validation/skip')
        self.output.mkdir(parents=True, exist_ok=True)
        self.c = c
        self.matrix = np.full((len(tasks), len(tasks)), np.nan)
        self.rows = []
        self.task_hash = sha(tasks.path)
        self.source_hash = {str(p.relative_to(ROOT)).replace('\\','/'): sha(p) for p in ROOT.rglob('*.py') if '.git' not in p.parts}
        write_json(self.output/'run.json', dict(config=c, split_manifest_sha256=self.task_hash,
                   source_sha256=self.source_hash, torch=str(torch.__version__), cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(), source_registry=json.loads((ROOT/'sources.lock.json').read_text(encoding='utf-8-sig')),
                   protocol='clean_validation_selection_test_only',
                   author_exact_protocol_verified=False))
        write_json(self.output/'split_manifest.json', tasks.manifest)
    def stage(self, task_id, scores, training_seconds, evaluation_seconds, detail=None):
        self.matrix[task_id, :task_id+1] = scores
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite accuracy')
        np.savetxt(self.output/'performance_matrix.csv', self.matrix, delimiter=',')
        self.rows.append(dict(task=task_id, training_seconds=training_seconds,
                              evaluation_seconds=evaluation_seconds, detail=detail or {}))
        write_json(self.output/'timing.json', self.rows)
        print('STAGE_DONE', self.c['method'], task_id+1, len(self.matrix),
              'AP', float(np.mean(scores)), flush=True)
    def finish(self):
        ap, af = metrics(self.matrix)
        result = dict(AP=ap, AF=af, tasks=len(self.matrix), config=self.c,
                      training_seconds=sum(r['training_seconds'] for r in self.rows),
                      evaluation_seconds=sum(r['evaluation_seconds'] for r in self.rows),
                      peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                      protocol='validation_selected_probe_test_only' if self.c['method'] in
                      ('saot','trace','gae','dgi','gbt','gcn_clu','gcn_par','gcn_comp') else 'supervised_direct_head_test_only',
                      author_exact_protocol_verified=False)
        result['seconds_per_task']=result['training_seconds']/len(self.matrix)
        write_json(self.output/'metrics.json', result)
        write_json(self.output/'COMPLETE.json', dict(AP=ap, AF=af, tasks=len(self.matrix),
                   run_sha256=sha(self.output/'run.json'), matrix_sha256=sha(self.output/'performance_matrix.csv')))
        print('RUN_COMPLETE', self.output, ap, af, flush=True)
