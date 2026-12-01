"""CaT/PUMA upstream condensation and classifier classes with a shared split."""
import time
import copy
import torch
import torch.nn.functional as F
from data import Tasks,to_pyg
from common import path_for,seed_all,sync,Recorder,evaluate_supervised


def run(c,root,out):
    name='CaT-CGL' if c['method']=='cat' else 'PUMA'
    path_for(name)
    from backbones.gcn import GCN
    from methods.cgm import CGM
    tasks=Tasks(root,c['dataset'],c['seed']);tasks.verify()
    seed_all(c['seed'])
    graphs=[to_pyg(tasks[i]) for i in range(len(tasks))]
    model=GCN(graphs[0].num_features,512,2*len(tasks),3 if name=='PUMA' else 2).cuda()
    budget={'corafull':4,'arxiv':29,'reddit':40,'products':318}[c['dataset']]
    settings=dict(n_encoders=c.get('condense_steps',100 if name=='PUMA' else
                  (5000 if c['dataset']=='corafull' else 3000)),
                  feat_lr=.001,hid_dim=4096 if name=='PUMA' else 512,emb_dim=256,
                  n_layers=2,hop=1,activation=True,feat_init='randomChoice',update_epoch=10,otp=True)
    if name=='PUMA':
        algorithm=CGM(model,c['lr'],graphs,budget,'all',False,'cuda:0',settings)
    else:
        algorithm=CGM(model,graphs,budget,'all','cuda:0',settings)
    memory=[]
    record=Recorder(out,c,tasks)
    for stage,graph in enumerate(graphs):
        graph=graph.to('cuda')
        sync(); start=time.perf_counter()
        # PUMA's pseudo-label phase is retained; it reads training labels only.
        if name=='PUMA':
            pseudo_model=GCN(graph.num_features,512,2*(stage+1),3).cuda()
            opt=torch.optim.Adam(pseudo_model.parameters(),lr=c['lr'],weight_decay=5e-4)
            pseudo_model.train()
            for epoch in range(c['epochs']):
                logits=pseudo_model(graph)
                loss=F.cross_entropy(logits[graph.train_mask],graph.y[graph.train_mask])
                opt.zero_grad();loss.backward();opt.step()
            pseudo_model.eval()
            with torch.no_grad():
                graph.pseudo_labels=pseudo_model(graph).argmax(1)
            graph.confident_select=~graph.train_mask
            algorithm.pseudo_label=True
            del pseudo_model
        condensed=algorithm.memorize(graph,algorithm.budgets[stage]).to('cpu')
        memory.append(condensed)
        graph.to('cpu')
        # Published tim/retrain reference trains a fresh classifier on all
        # condensed memories, without any held-out true labels.
        model.initialize()
        optimizer=torch.optim.Adam(model.parameters(),lr=c['lr'],weight_decay=5e-4)
        model.train()
        from torch_geometric.data import Batch
        batch=Batch.from_data_list(memory).to('cuda')
        for epoch in range(c['epochs']):
            logits=model(batch,with_edge=False) if name=='PUMA' else model(batch)
            loss=F.cross_entropy(logits[:,:2*(stage+1)],batch.y)
            optimizer.zero_grad();loss.backward();optimizer.step()
        sync();duration=time.perf_counter()-start
        model.eval()
        def predict(t):
            g=to_pyg(t).to('cuda')
            return model(g)
        start=time.perf_counter()
        scores=evaluate_supervised(predict,tasks,stage,c['scenario'])
        sync();eval_seconds=time.perf_counter()-start
        record.stage(stage,scores,duration,eval_seconds,dict(memory_nodes=sum(m.num_nodes for m in memory),
                     condensation=settings,budget_units='official total nodes per task',
                     adaptation='shared split; PUMA task-local pseudo-label fit; fixed epochs'))
        torch.save(model.state_dict(),record.output/f'task{stage:02d}.pt')
        del batch
        torch.cuda.empty_cache()
    record.finish()
