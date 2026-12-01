"""AutoDL evaluator for SAOT upstream checkpoints; validation-only probe selection."""
from pathlib import Path
import argparse
import importlib
import json
import hashlib
import sys
import random
import numpy as np
import torch
from probe_protocol import fit_probe, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--dataset', default='CoraFull-CL')
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--data-path', type=Path, required=True)
    p.add_argument('--raw-path', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scenario', choices=['class', 'task'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--probe-epochs', type=int, default=2000)
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    # The old import was renamed in DGL 1.x. Do not modify upstream files.
    import dgl
    import dgl.function as fn
    if not hasattr(fn, 'copy_src'):
        def copy_src(src=None, out=None):
            return fn.copy_u(src, out)
        fn.copy_src = copy_src
    if not hasattr(dgl.dataloading, 'NodeDataLoader'):
        dgl.dataloading.NodeDataLoader = dgl.dataloading.DataLoader
    upstream = importlib.import_module('evaluate')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(args.gpu)
    paths = sorted((args.model_dir / args.dataset / 'ot_replay').glob('task_*_model.pt'),
                   key=lambda q: int(q.stem.split('_')[1]))
    if not paths:
        raise FileNotFoundError('No official SAOT checkpoints found')
    first = torch.load(paths[0], map_location='cpu', weights_only=False)
    cfg = argparse.Namespace(**first['args'])
    cfg.data_path = str(args.data_path.resolve())
    cfg.ori_data_path = str(args.raw_path.resolve())
    # Use the exact training split cache; never generate a new split at evaluation.
    split_files = list(args.data_path.glob(f'*_split_{args.dataset}.pkl'))
    if len(split_files) != 1:
        raise ValueError(f'Expected one training split cache, found {split_files}')
    dataset = upstream.NodeLevelDataset(args.dataset, ratio_valid_test=cfg.ratio_valid_test, args=cfg)
    cfg.d_data, cfg.n_cls = dataset.d_data, dataset.n_cls
    sequence = [list(range(i, i + 2)) for i in range(0, cfg.n_cls - 1, 2)]
    if len(paths) != len(sequence):
        raise ValueError(f'Incomplete checkpoint sequence: {len(paths)} of {len(sequence)}')
    matrix = np.full((len(paths), len(paths)), np.nan)
    args.output.mkdir(parents=True, exist_ok=True)
    split_hash = hashlib.sha256(split_files[0].read_bytes()).hexdigest()
    for stage, path in enumerate(paths):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        encoders = [upstream.get_model(dataset, cfg).to(device) for _ in range(2)]
        for idx, encoder in enumerate(encoders):
            encoder.load_state_dict(checkpoint[f'encoder{idx + 1}_state_dict'], strict=True)
        frozen = upstream.FrozenEncoder(*encoders).to(device)
        parts = []
        for task_id in range(stage + 1):
            graph, _, ids = dataset.get_graph(tasks_to_retain=sequence[task_id])
            train_ids, val_ids, test_ids = [torch.as_tensor(v, dtype=torch.long) for v in ids]
            sets = [set(v.tolist()) for v in (train_ids, val_ids, test_ids)]
            if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
                raise ValueError('Overlapping train/validation/test nodes')
            graph = graph.to(device)
            with torch.no_grad():
                z = frozen(graph).detach().cpu()
            y = graph.ndata['label'].reshape(-1).cpu().long()
            parts.append((z, y, train_ids, val_ids, test_ids))
            del graph
        if args.scenario == 'class':
            offsets = []
            offset = 0
            for z, *_ in parts:
                offsets.append(offset)
                offset += len(z)
            z_all = torch.cat([v[0] for v in parts]).to(device)
            y_all = torch.cat([v[1] for v in parts]).to(device)
            train_all = torch.cat([v[2] + k for v, k in zip(parts, offsets)])
            val_all = torch.cat([v[3] + k for v, k in zip(parts, offsets)])
            probe, _ = fit_probe(z_all, y_all, train_all, val_all, 2 * (stage + 1),
                                 seed=args.seed + stage * 1000, epochs=args.probe_epochs)
        for task_id, (z, y, train_ids, val_ids, test_ids) in enumerate(parts):
            z = z.to(device)
            y = y.to(device)
            if args.scenario == 'task':
                y = y - 2 * task_id
                probe, _ = fit_probe(z, y, train_ids, val_ids, 2,
                                     seed=args.seed + stage * 1000 + task_id,
                                     epochs=args.probe_epochs)
            with torch.no_grad():
                pred = probe(z[test_ids.to(device)]).argmax(1)
                matrix[stage, task_id] = float((pred == y[test_ids.to(device)]).float().mean())
        np.savetxt(args.output / 'performance_matrix.csv', matrix, delimiter=',')
        print('EVAL_STAGE', stage + 1, 'AP', float(np.mean(matrix[stage, :stage + 1])), flush=True)
        del encoders, frozen, parts
        if args.scenario == 'class':
            del z_all, y_all
        torch.cuda.empty_cache()
    ap, af = metrics(matrix)
    result = dict(AP=ap, AF=af, scenario=args.scenario, seed=args.seed,
                  protocol='upstream_SAOT_encoder_validation_selected_probe_test_only',
                  upstream_source='rigmor2002/SAOT',
                  upstream_commit='f40ec060be7b7bda0c01b979b698bb9068a51dbc',
                  split_sha256=split_hash, tasks=len(paths),
                  probe_epochs=args.probe_epochs,
                  caveat='Clean evaluation differs from upstream validation-plus-test selection; paper numerical equivalence unverified')
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
