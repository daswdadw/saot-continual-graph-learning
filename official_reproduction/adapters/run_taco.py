"""Official TACO coarsener/model port to disjoint two-class shared tasks."""
import random
import time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from data import Tasks
from common import path_for,dgl_compat,seed_all,sync,Recorder,evaluate_supervised


def run(c,root,out):
    dgl=dgl_compat();path_for('TACO','src')
    if not hasattr(np,'int'):np.int=int
    from coarsening_utils import coarsen
    from pygsp.graphs import Graph
    from models import GCN
    tasks=Tasks(root,c['dataset'],c['seed']);tasks.verify();seed_all(c['seed'])
    model=GCN(tasks[0]['x'].shape[1],48,2*len(tasks)).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=c['lr'])
    memory=None
    record=Recorder(out,c,tasks)
    def current_graph(t):
        g=dgl.graph(tuple(t['edge_index']),num_nodes=len(t['x']))
        g.ndata['x']=t['x'];g.ndata['y']=t['y']
        g.ndata['train_mask']=t['train_mask'];g.ndata['valid_mask']=t['val_mask']
        return g
    for stage in range(len(tasks)):
        current=current_graph(tasks[stage])
        if memory is not None:
            # Both use soft one-hot labels; only training labels contribute to
            # the historical coarse graph below.
            current.ndata['y']=F.one_hot(current.ndata['y'],2*len(tasks)).float()
            g=dgl.batch([current,memory])
        else:
            current.ndata['y']=F.one_hot(current.ndata['y'],2*len(tasks)).float();g=current
        g=dgl.add_self_loop(dgl.remove_self_loop(g)).to('cuda')
        sync();start=time.perf_counter();model.train()
        mask=g.ndata['train_mask'];target=g.ndata['y'].argmax(1)
        for epoch in range(c['epochs']):
            logits=model(g,g.ndata['x'])
            loss=F.cross_entropy(logits[mask,:2*(stage+1)],target[mask])
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            # Read the exact official GCN hidden layer without changing a
            # mutable return-mode flag during subsequent evaluations.
            h=F.relu(model.layer1(g,g.ndata['x'])).detach()
        row,col=g.edges();values=np.ones(len(row),dtype=np.float32)
        a=sp.csr_matrix((values,(row.cpu().numpy(),col.cpu().numpy())),shape=(g.num_nodes(),g.num_nodes()))
        a.setdiag(0);a.eliminate_zeros();a=a.maximum(a.T)
        train_ids=mask.nonzero().flatten().cpu().tolist()
        replay_nodes=random.sample(train_ids,min(c['buffer'],len(train_ids)))
        pygsp_graph=Graph(a)
        # Use the official representation/replay-protected coarsening function.
        C,coarse,_,_=coarsen(pygsp_graph,pygsp_graph,replay_nodes,h,
                            K=min(10,max(1,g.num_nodes()-2)),r=.5)
        coo=C.tocoo()
        ct=torch.sparse_coo_tensor(torch.tensor(np.stack([coo.row,coo.col]),device='cuda'),
              torch.tensor(coo.data,dtype=torch.float32,device='cuda'),C.shape).coalesce()
        coarse_x=torch.sparse.mm(ct,g.ndata['x'])
        coarse_y=torch.sparse.mm(ct,g.ndata['y']*mask[:,None])
        coarse_train=(coarse_y.sum(1)>0)
        edges=coarse.W.tocoo()
        memory=dgl.graph((torch.from_numpy(edges.row.astype(np.int64)),torch.from_numpy(edges.col.astype(np.int64))),num_nodes=C.shape[0])
        memory.ndata['x']=coarse_x.detach().cpu()
        memory.ndata['y']=coarse_y.detach().cpu()
        memory.ndata['train_mask']=coarse_train.cpu()
        memory.ndata['valid_mask']=torch.zeros(C.shape[0],dtype=torch.bool)
        sync();duration=time.perf_counter()-start
        def predict(t):
            graph=dgl.add_self_loop(current_graph(t)).to('cuda')
            return model(graph,graph.ndata['x'])
        start=time.perf_counter();scores=evaluate_supervised(predict,tasks,stage,c['scenario'])
        sync();evaluation=time.perf_counter()-start
        record.stage(stage,scores,duration,evaluation,dict(
            source='hanxiaoxue114/TACO coarsening_utils.py and models.py',
            adaptations=['disjoint SAOT tasks replace original temporal datasets','shared split',
                         'coarse labels aggregate train nodes only','fixed epochs; no validation labels reused for coarsening'],
            coarsening_rate=.5,coarse_nodes=C.shape[0],protected_replay_nodes=len(replay_nodes),
            status='adapted_TACO; author SAOT benchmark configuration unavailable'))
        torch.save(model.state_dict(),record.output/f'task{stage:02d}.pt')
        del g,h,ct
        torch.cuda.empty_cache()
    record.finish()
