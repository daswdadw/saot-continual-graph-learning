"""Invoke CGLB method classes on the shared split, preserving upstream losses."""
import argparse
from types import SimpleNamespace
import importlib
import time
import torch
from data import Tasks, to_dgl
from common import path_for, dgl_compat, seed_all, sync, Recorder, evaluate_supervised


class Manager:
    def get_label_offset(self, task):
        return 0, 2*(task+1)


class ReplayDataset:
    def __init__(self, tasks):
        self.tasks = tasks
    def get_graph(self, node_ids, **kwargs):
        import dgl
        graphs = []
        wanted = set(int(v) for v in node_ids)
        for t in self.tasks:
            keep = torch.tensor([i for i, n in enumerate(t['node_ids'].tolist()) if n in wanted],dtype=torch.long)
            if len(keep):
                g = to_dgl(t)
                g = dgl.node_subgraph(g, keep, store_ids=False)
                g.remove_edges(torch.arange(g.num_edges()))
                g = dgl.add_self_loop(g)
                graphs.append(g)
        if not graphs:
            raise ValueError('Empty replay graph')
        return dgl.batch(graphs), None, None


def run(c, root, out):
    dgl_compat()
    path_for('CGLB', 'NCGL')
    from Backbones.model_factory import get_model
    tasks = Tasks(root, c['dataset'], c['seed'])
    tasks.verify()
    n = len(tasks)
    seed_all(c['seed'])
    args = SimpleNamespace(d_data=tasks[0]['x'].shape[1], n_cls=2*n, n_cls_per_task=2,
         gpu=0, epochs=c['epochs'], lr=c['lr'], weight_decay=5e-4,
         backbone='GAT' if c['method']=='twp' else 'GCN',
         GCN_args=dict(h_dims=[512], dropout=0.),
         GAT_args=dict(num_layers=1,num_hidden=32,heads=8,out_heads=1,
                       feat_drop=.6,attn_drop=.6,negative_slope=.2,residual=False),
         cls_balance=False,classifier_increase=True,
         twp_args=dict(lambda_l=10000.,lambda_t=10000.,beta=.01),
         ergnn_args=dict(budget=c['buffer']//2,d=.5,sampler='MF_plus'))
    model = get_model(None, args).cuda()
    module = importlib.import_module('Baselines.' + ('twp_model' if c['method']=='twp' else 'ergnn_model'))
    life = module.NET(model, Manager(), args)
    replay = ReplayDataset([tasks[i] for i in range(n)])
    record = Recorder(out,c,tasks)
    for stage in range(n):
        t = tasks[stage]
        graph = to_dgl(t,'cuda')
        train = t['train_mask'].nonzero().flatten().tolist()
        per_class = [(t['y']==j).nonzero().flatten().tolist() for j in (2*stage,2*stage+1)]
        observe = life.observe_task_IL if c['scenario']=='task' else life.observe
        sync(); start=time.perf_counter()
        for epoch in range(c['epochs']):
            observe(args,graph,graph.ndata['feat'],graph.ndata['label'].flatten(),stage,train,per_class,replay)
            if (epoch+1)%20==0:
                print('EPOCH',stage,epoch+1,flush=True)
        sync(); duration=time.perf_counter()-start
        model.eval()
        def predict(task):
            g=to_dgl(task,'cuda')
            value=model(g,g.ndata['feat'])
            return value[0] if isinstance(value,tuple) else value
        start=time.perf_counter()
        scores=evaluate_supervised(predict,tasks,stage,c['scenario'])
        sync(); evaluation=time.perf_counter()-start
        record.stage(stage,scores,duration,evaluation)
        torch.save(model.state_dict(),record.output/f'task{stage:02d}.pt')
        del graph
        torch.cuda.empty_cache()
    record.finish()
