"""Continual wrappers for original DGI/G-BT/SS-GCN objectives and GAE port."""
import time
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from data import Tasks
from common import ROOT,import_file,path_for,seed_all,sync,Recorder,evaluate_ssl


def adjacency(task,device,add_loops=True):
    n=len(task['x']);e=task['edge_index'].to(device)
    ids=torch.arange(n,device=device)
    if add_loops:e=torch.cat((e,torch.stack([ids,ids])),1)
    else:e=e[:,e[0]!=e[1]]
    a=torch.sparse_coo_tensor(e,torch.ones(e.shape[1],device=device),(n,n)).coalesce()
    row,col=a.indices();deg=torch.zeros(n,device=device).scatter_add_(0,row,a.values())
    w=a.values()*deg[row].clamp_min(1).rsqrt()*deg[col].clamp_min(1).rsqrt()
    return torch.sparse_coo_tensor(a.indices(),w,(n,n)).coalesce()


def run(c,root,out):
    tasks=Tasks(root,c['dataset'],c['seed']);tasks.verify();seed_all(c['seed'])
    method=c['method'];nin=tasks[0]['x'].shape[1]
    gbt=import_file('official_gbt_loss',ROOT/'graph-barlow-twins/gssl/loss.py')
    if method=='dgi':
        path_for('DGI')
        from models.dgi import DGI
        model=DGI(nin,512,'prelu').cuda()
    elif method=='gbt':
        encoders=import_file('official_gbt_encoders',ROOT/'graph-barlow-twins/gssl/full_batch/encoders.py')
        model=encoders.GATEncoder(nin,512) if c['dataset']=='reddit' else encoders.TwoLayerGCNEncoder(nin,512)
        model=model.cuda()
    elif method.startswith('gcn_'):
        source=import_file('official_ssgcn_net',ROOT/'SS-GCNs/SS-GCNs/net.py')
        ss_dim=32 if method in ('gcn_par','gcn_comp') else 2
        # Forward uses the official self-supervised branch only: true-label
        # classifier losses are removed for SAOT's label-free setting.
        model=source.net_gcn_multitask([nin,512,2],ss_dim).cuda()
    elif method=='gae':
        from torch_geometric.nn import GCNConv
        class GAE(nn.Module):
            def __init__(self):
                super().__init__();self.first=GCNConv(nin,512);self.second=GCNConv(512,128)
            def forward(self,x,e):
                return self.second(F.relu(self.first(x,e)),e)
        model=GAE().cuda()
    else:raise ValueError(method)
    optimizer=torch.optim.Adam(model.parameters(),lr=c['lr'],weight_decay=5e-4)
    record=Recorder(out,c,tasks)
    for stage in range(len(tasks)):
        task=tasks[stage];x=task['x'].cuda();e=task['edge_index'].cuda()
        a=adjacency(task,'cuda',add_loops=method!='gcn_comp')
        target=None
        if method=='gcn_clu':
            from sklearn.cluster import KMeans
            # Pure label-free cluster IDs: original static code maps clusters
            # through labeled centroids, unsuitable for SAOT's SSL setting.
            target=torch.tensor(KMeans(n_clusters=2,random_state=c['seed'],n_init=10).fit_predict(task['x'].numpy()),device='cuda',dtype=torch.long)
        elif method=='gcn_par':
            import metis
            neighbors=[[] for _ in range(len(x))]
            for u,v in task['edge_index'].T.tolist():
                if u!=v:neighbors[u].append(v)
            _,part=metis.part_graph(neighbors,nparts=32,seed=c['seed'])
            target=torch.tensor(part,device='cuda',dtype=torch.long)
        elif method=='gcn_comp':
            # Official completion predicts leading left singular vectors by L1.
            from sklearn.utils.extmath import randomized_svd
            u,_,_=randomized_svd(task['x'].numpy(),n_components=32,random_state=c['seed'])
            target=torch.from_numpy(u.copy()).cuda()
        sync();start=time.perf_counter();model.train()
        for epoch in range(c['epochs']):
            xx,ee=x,e
            if c['node_cap'] and len(x)>c['node_cap']:
                from torch_geometric.utils import subgraph
                ids=torch.randperm(len(x),device='cuda')[:c['node_cap']]
                ee,_=subgraph(ids,e,relabel_nodes=True,num_nodes=len(x));xx=x[ids]
            else:ids=None
            if method=='dgi':
                # Original bilinear summary/feature-shuffling objective.
                batch=dict(x=xx,edge_index=ee)
                aa=adjacency(batch,'cuda')
                shuffled=xx[torch.randperm(len(xx),device='cuda')]
                logits=model(xx[None],shuffled[None],aa,True,None,None,None)
                labels=torch.cat((torch.ones(len(xx),device='cuda'),torch.zeros(len(xx),device='cuda')))[None]
                loss=F.binary_cross_entropy_with_logits(logits,labels)
            elif method=='gbt':
                def view():
                    edge=ee[:,torch.rand(ee.shape[1],device='cuda')>=.2]
                    mask=(torch.rand(xx.shape[1],device='cuda')>=.1).float()
                    return model(xx*mask,edge)
                loss=gbt.barlow_twins_loss(view(),view())
            elif method.startswith('gcn_'):
                aa=a if ids is None else adjacency(dict(x=xx,edge_index=ee),'cuda',add_loops=method!='gcn_comp')
                _,pred=model(xx,aa)
                yy=target if ids is None else target[ids]
                loss=F.l1_loss(pred,yy)*100 if method=='gcn_comp' else F.cross_entropy(pred,yy)
            else:
                # Same weighted inner-product reconstruction objective as
                # tkipf/gae/gae/optimizer.py, computed on bounded point sample.
                z=model(xx,ee);k=min(c['ot_points'],len(xx))
                sample=torch.randperm(len(xx),device='cuda')[:k]
                lookup=torch.full((len(xx),),-1,device='cuda',dtype=torch.long)
                lookup[sample]=torch.arange(k,device='cuda')
                keep=(lookup[ee[0]]>=0)&(lookup[ee[1]]>=0)
                label=torch.eye(k,device='cuda');local=lookup[ee[:,keep]]
                label[local[0],local[1]]=1
                positive=label.sum().clamp_min(1)
                negative=(label.numel()-positive).clamp_min(1)
                loss=F.binary_cross_entropy_with_logits(z[sample]@z[sample].T,label,pos_weight=negative/positive)*label.numel()/(2*negative)
            if not torch.isfinite(loss):raise ValueError('Nonfinite static SSL loss')
            optimizer.zero_grad();loss.backward();optimizer.step()
            if (epoch+1)%20==0:print('SSL_EPOCH',stage,epoch+1,float(loss),flush=True)
        sync();duration=time.perf_counter()-start;model.eval()
        def encode(t):
            xx=t['x'].cuda();ee=t['edge_index'].cuda()
            with torch.no_grad():
                if method=='dgi':return model.embed(xx[None],adjacency(t,'cuda'),True,None)[0].squeeze(0).cpu()
                if method.startswith('gcn_'):
                    # Exact hidden branch from upstream net_gcn_multitask.
                    h=xx;aa=adjacency(t,'cuda')
                    for layer in model.net_layer[:-1]:h=F.relu(layer(torch.sparse.mm(aa,h)))
                    return h.cpu()
                return model(xx,ee).cpu()
        start=time.perf_counter();scores=evaluate_ssl(encode,tasks,stage,c)
        sync();evaluation=time.perf_counter()-start
        record.stage(stage,scores,duration,evaluation,dict(
            adaptation='sequential shared tasks; no replay; frozen clean probe',
            objective_source='original DGI/G-BT/SS-GCN source; GAE weighted BCE PyTorch port',
            ssgcn_label_policy='no true-label representation loss; unsupervised KMeans IDs',
            node_cap=c['node_cap']))
        torch.save(model.state_dict(),record.output/f'task{stage:02d}.pt')
        del x,e,a
        torch.cuda.empty_cache()
    record.finish()
