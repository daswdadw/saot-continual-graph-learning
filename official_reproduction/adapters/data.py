"""Shared, fixed-order continual tasks. Execute preparation only on AutoDL."""
from pathlib import Path
import hashlib
import json
import numpy as np
import scipy.sparse as sp
import torch

NAMES = {'corafull': 'CoraFull-CL', 'arxiv': 'Arxiv-CL', 'reddit': 'Reddit-CL', 'products': 'Products-CL'}
SIZES = {'corafull': (70, 35), 'arxiv': (40, 20), 'reddit': (40, 20), 'products': (46, 23)}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def prepare(root, dataset, seed):
    """Preserve task order across seeds; vary only stratified 60/20/20 split."""
    from sklearn.model_selection import train_test_split
    root = Path(root)
    dest = root / 'shared_data' / dataset / f'seed{seed}'
    manifest = dest / 'manifest.json'
    if manifest.exists():
        tasks = Tasks(root, dataset, seed)
        tasks.verify()
        print('SHARED_DATA_VERIFIED', manifest, flush=True)
        return
    if dataset in ('arxiv', 'products'):
        from ogb.nodeproppred import NodePropPredDataset
        raw = NodePropPredDataset(name='ogbn-' + dataset, root=str(root / 'raw' / 'ogb'))
        graph, labels = raw[0]
        x = graph['node_feat']
        e = graph['edge_index']
        y = labels.reshape(-1)
    else:
        from torch_geometric.datasets import CoraFull, Reddit
        constructor = CoraFull if dataset == 'corafull' else Reddit
        raw = constructor(root=str(root / 'raw' / dataset))
        graph = raw[0]
        x, e, y = graph.x.numpy(), graph.edge_index.numpy(), graph.y.numpy()
    classes, counts = np.unique(y, return_counts=True)
    expected, task_count = SIZES[dataset]
    removed = []
    # Paper states one least-populated Reddit/Products class is excluded.
    # The exact author filtering artefact is not published; record this choice.
    if len(classes) > expected:
        removed = classes[np.argsort(counts, kind='stable')[:len(classes)-expected]].tolist()
    retained = sorted(int(c) for c in classes if c not in removed)
    if len(retained) != expected:
        raise ValueError((dataset, len(retained), expected))
    label_map = {old: new for new, old in enumerate(retained)}
    a = sp.coo_matrix((np.ones(e.shape[1], dtype=np.uint8), (e[0], e[1])),
                      shape=(len(y), len(y))).tocsr()
    a = a.maximum(a.T)
    a.setdiag(0)
    a.eliminate_zeros()
    a.data[:] = 1
    dest.mkdir(parents=True, exist_ok=True)
    entries = []
    for task in range(task_count):
        pair = retained[2*task:2*task+2]
        ids = np.flatnonzero(np.isin(y, pair))
        mapping = {int(n): i for i, n in enumerate(ids)}
        graph_y = np.asarray([label_map[int(v)] for v in y[ids]], dtype=np.int64)
        aa = a[ids][:, ids].tocoo()
        payload = dict(task=task, x=torch.as_tensor(np.asarray(x[ids]), dtype=torch.float32),
                       y=torch.from_numpy(graph_y), node_ids=torch.from_numpy(ids.copy()),
                       classes=torch.tensor([2*task, 2*task+1]),
                       edge_index=torch.from_numpy(np.stack([aa.row, aa.col]).astype(np.int64)))
        split = {k: [] for k in ('train', 'val', 'test')}
        for old_class in pair:
            nodes = ids[y[ids] == old_class]
            train, held = train_test_split(nodes, test_size=.4, random_state=seed + old_class)
            val, test = train_test_split(held, test_size=.5, random_state=seed + old_class + 10000)
            for name, subset in zip(split, (train, val, test)):
                split[name].extend(mapping[int(n)] for n in subset)
        for name, subset in split.items():
            mask = torch.zeros(len(ids), dtype=torch.bool)
            mask[subset] = True
            payload[name + '_mask'] = mask
        file = dest / f'task{task:02d}.pt'
        torch.save(payload, file)
        entries.append(dict(file=file.name, sha256=sha(file), nodes=len(ids), edges=aa.nnz,
                            original_classes=pair, classes=[2*task, 2*task+1]))
    write_json(manifest, dict(dataset=dataset, seed=seed, tasks=entries, removed_classes=removed,
                              label_map=label_map, original_nodes=len(y),
                              task_order='ascending retained original class IDs; fixed across seeds',
                              splits='stratified per-class 60/20/20; explicit sklearn random states',
                              adjacency='symmetrized binary; no self loops stored; no inter-task edges',
                              author_exact_split_verified=False,
                              deviations=['Author split files unavailable; deterministic re-split.',
                                          'Reddit/Products filtering uses minimum population; original filtered IDs not released.']))
    Tasks(root, dataset, seed).verify()
    print('SHARED_DATA_PREPARED', dataset, seed, task_count, flush=True)


class Tasks:
    def __init__(self, root, dataset, seed):
        self.directory = Path(root) / 'shared_data' / dataset / f'seed{seed}'
        self.path = self.directory / 'manifest.json'
        self.manifest = json.loads(self.path.read_text(encoding='utf-8'))
        if self.manifest['seed'] != seed or self.manifest['dataset'] != dataset:
            raise ValueError('Manifest identity mismatch')
    def __len__(self):
        return len(self.manifest['tasks'])
    def __getitem__(self, index):
        entry = self.manifest['tasks'][index]
        return torch.load(self.directory / entry['file'], map_location='cpu', weights_only=False)
    def verify(self):
        for i, entry in enumerate(self.manifest['tasks']):
            if sha(self.directory / entry['file']) != entry['sha256']:
                raise ValueError('Task file hash mismatch')
            task = self[i]
            masks = sum(task[k].int() for k in ('train_mask', 'val_mask', 'test_mask'))
            if not torch.all(masks == 1):
                raise ValueError('Splits overlap or do not cover every node')
            if any(not task[k].any() for k in ('train_mask', 'val_mask', 'test_mask')):
                raise ValueError('Empty split')


def to_dgl(task, device='cpu'):
    import dgl
    graph = dgl.graph(tuple(task['edge_index']), num_nodes=len(task['x']))
    graph = dgl.add_self_loop(graph)
    graph.ndata['feat'] = task['x']
    graph.ndata['label'] = task['y'][:, None]
    graph.ndata['_ID'] = task['node_ids']
    return graph.to(device)


def to_pyg(task):
    from torch_geometric.data import Data
    from torch_sparse import SparseTensor
    graph = Data(x=task['x'], y=task['y'], edge_index=task['edge_index'])
    graph.adj_t = SparseTensor(row=task['edge_index'][1], col=task['edge_index'][0],
                              sparse_sizes=(len(task['x']), len(task['x']))).coalesce()
    for key in ('train_mask', 'val_mask', 'test_mask'):
        setattr(graph, key, task[key])
    graph.classes = task['classes'].tolist()
    return graph
