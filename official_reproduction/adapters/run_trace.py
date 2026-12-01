"""Adapter around TRACE's public toy release; all deviations are recorded."""
import copy
import os
import time
from types import SimpleNamespace
import torch
from torch_geometric.loader import NeighborSampler
from data import Tasks,to_pyg
from common import path_for,seed_all,sync,Recorder,evaluate_ssl


def run(c,root,out):
    path_for('TRACE')
    from models.model import TRACE,cos_sim
    from models.gnns import BatchedGAT,BatchedThreeLayerGCN
    from models.argument import GraphAugmentor
    from models.warmup import LinearWarmupCosineAnnealingLR
    tasks=Tasks(root,c['dataset'],c['seed']);tasks.verify();seed_all(c['seed'])
    args=SimpleNamespace(dataset={'corafull':'CoraFull-CL','arxiv':'Arxiv-CL','reddit':'Reddit-CL','products':'Products-CL'}[c['dataset']],
         device='cuda:0',emb_dim=128,init_num_clu=10,variance_threshold=.1,
         compactness_threshold_mode='avg',beta=.01,memory_retention_threshold=.8)
    slow=(BatchedThreeLayerGCN if c['dataset']=='arxiv' else BatchedGAT)(tasks[0]['x'].shape[1],128)
    model=TRACE(slow,GraphAugmentor(.1,.2),[10]*slow.num_layers,300,'cuda:0',len(tasks)).cuda()
    slow_opt=torch.optim.AdamW(model.slow_encoder.parameters(),lr=c['lr'],weight_decay=1e-5)
    novelty=[0.]*len(tasks);best_models=[]
    record=Recorder(out,c,tasks)
    for stage in range(len(tasks)):
        data=to_pyg(tasks[stage]).to('cpu')
        teacher=copy.deepcopy(model).eval() if stage else None
        if teacher is not None:
            for q in teacher.parameters():q.requires_grad_(False)
            best_models.append(copy.deepcopy(teacher.state_dict()))
        sync();start=time.perf_counter()
        if stage>=2:model.memory_retention_processing(stage,novelty)
        model.init_fast_encoder(args)
        # Replace hardcoded input feature dimensions with the shared data dimension.
        model.fast_encoder=(BatchedThreeLayerGCN if c['dataset']=='arxiv' else BatchedGAT)(data.num_features,128).cuda()
        loader=NeighborSampler(data.edge_index,node_idx=None,sizes=[10]*model.fast_encoder.num_layers,
                 batch_size=2048,shuffle=True,num_workers=0)
        fast_opt=torch.optim.AdamW(model.fast_encoder.parameters(),lr=c['lr'],weight_decay=1e-5)
        fast_schedule=LinearWarmupCosineAnnealingLR(fast_opt,warmup_epochs=min(20,max(1,c['epochs']//4)),max_epochs=c['epochs'])
        for epoch in range(c['epochs']):
            for _,ids,adjs in loader:
                fast_opt.zero_grad();loss=model.fast_learning(data,ids,adjs)
                if not torch.isfinite(loss):raise ValueError('Nonfinite TRACE fast loss')
                loss.backward();fast_opt.step()
            fast_schedule.step()
        model.node_proxies_processing(data,stage,args)
        if stage==0:
            # Public script never initializes its slow encoder from fast task 0.
            # Make this explicit correctness adaptation rather than evaluating random weights.
            model.slow_encoder.load_state_dict(model.fast_encoder.state_dict(),strict=True)
        else:
            schedule=LinearWarmupCosineAnnealingLR(slow_opt,warmup_epochs=min(20,max(1,c['epochs']//4)),max_epochs=c['epochs'])
            for epoch in range(c['epochs']):
                for _,ids,adjs in loader:
                    slow_opt.zero_grad()
                    loss=model.slow_learning(data,ids,adjs,stage,teacher,args,best_models)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite TRACE slow loss')
                    loss.backward();slow_opt.step()
                schedule.step()
        model.eval()
        proxy=model.predict(model.rep_memory_graph[stage]['g'])
        proxy=proxy[model.rep_memory_graph[stage]['idx']]
        novelty[stage]=max(float(cos_sim(proxy,proxy).mean()),1e-8)
        sync();duration=time.perf_counter()-start
        def encode(t):return model.predict(to_pyg(t)).cpu()
        start=time.perf_counter();scores=evaluate_ssl(encode,tasks,stage,c)
        sync();eval_seconds=time.perf_counter()-start
        record.stage(stage,scores,duration,eval_seconds,dict(
            source='HXFlowerSea/TRACE public toy task-IL release',
            adaptations=['common class/task frozen-probe evaluator','shared split','first-task fast-to-slow initialization',
                         'best_models stores state dicts as slow_learning expects','input dimension inferred from data'],
            original_hyperparameters_fully_verified=False,
            proxies=sum(len(v) for v in model.rep_memory_node)))
        torch.save(model.state_dict(),record.output/f'task{stage:02d}.pt')
        torch.cuda.empty_cache()
    record.finish()
