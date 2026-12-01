"""SAOT upstream encoders, augmentors, OT loss and replay sampler adapter.

Compatibility/correctness adaptations are explicit in each run's metadata.
"""
import copy
import time
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from data import Tasks,to_dgl
from common import path_for,dgl_compat,seed_all,sync,Recorder,evaluate_ssl,import_file,ROOT
from saot_variants import distillation_term


def run(c,root,out):
    dgl=dgl_compat(); source=path_for('SAOT')
    from Backbones.model_factory import get_model
    from Baselines.ot_subgraph_replay_model import OTSubgraphReplayModel
    from Baselines.losses_ot import OTLoss,rowwise_ce_distill
    gbt=import_file('official_gbt_loss',ROOT/'graph-barlow-twins/gssl/loss.py')
    tasks=Tasks(root,c['dataset'],c['seed']);tasks.verify()
    seed_all(c['seed']); n=len(tasks)
    args=SimpleNamespace(device='cuda:0',dataset=c['dataset'],d_data=tasks[0]['x'].shape[1],
         n_cls=2*n,n_cls_per_task=2,backbone='GAT' if c['dataset']=='reddit' else 'GCN',
         GCN_args=dict(h_dims=[512],dropout=0.),GAT_args=dict(num_layers=3,num_hidden=128,
         num_heads=4,heads=4,out_heads=1,feat_drop=0.,attn_drop=0.,negative_slope=.2,residual=False),
         lr=c['lr'],weight_decay=1e-5,pe=.3,pf=.3,pn=0.,ot_max_points=c['ot_points'],
         sgreplay_args=dict(sampler='d_samp',c_node_budget=c['buffer']//2,nei_budget=[50,50]),
         ot_struct_lambda=c['alpha'],enable_distill=c['variant']!='no_distill',distill_lambda=c['beta'])
    model=get_model(None,args).cuda()
    life=OTSubgraphReplayModel(model,args).cuda()

    class SampledOT(OTLoss):
        def _sample_nodes(self,N1,N2,seed=None):
            count=min(N1,N2,self.max_points)
            # Deterministic shared node IDs for teacher/student plan comparison.
            generator=torch.Generator(device=self.device).manual_seed(3407)
            ids=torch.randperm(min(N1,N2),generator=generator,device=self.device)[:count]
            return count,ids,ids
        def compute_loss(self,v1,v2,return_plans=False,sigma=None):
            # Induce only the sampled adjacency, never an N-by-N dense raw graph.
            n=min(len(v1[0]),len(v2[0]));m=min(n,self.max_points)
            gen=torch.Generator(device=self.device).manual_seed(3407)
            ids=torch.randperm(n,generator=gen,device=self.device)[:m]
            def local(view):
                x,z,e=view
                lookup=torch.full((len(x),),-1,dtype=torch.long,device=x.device)
                lookup[ids]=torch.arange(m,device=x.device)
                mask=(lookup[e[0]]>=0)&(lookup[e[1]]>=0)
                return x[ids],z[ids],lookup[e[:,mask]]
            return super().compute_loss(local(v1),local(v2),return_plans=return_plans,sigma=c['sigma'])
    life.ot_loss_fn=SampledOT(args,'cuda:0')
    def forward_views(graph):
        # Same normalized input scale for current and frozen encoders.
        raw=graph.ndata['feat'];edges=torch.stack(graph.edges())
        views=[]
        for augmentor,encoder in zip((life.aug1,life.aug2),(life.encoder1,life.encoder2)):
            x,e,_,_=augmentor(raw,edges)
            x=F.normalize(x,p=2,dim=1)
            view=dgl.graph(tuple(e),num_nodes=len(x),device=x.device)
            encoder(view,x);z=encoder.second_last_h
            if isinstance(z,tuple):z=z[0]
            views.append((x,F.normalize(z,p=2,dim=1),e))
        return views
    teachers=None;memory=[]
    record=Recorder(out,c,tasks)
    for stage in range(n):
        current=to_dgl(tasks[stage],'cuda')
        graphs=[current]+[g.to('cuda') for g in memory]
        graph=dgl.batch(graphs,ndata=['feat','label','_ID'],edata=[])
        sync();start=time.perf_counter()
        life.encoder1.train();life.encoder2.train()
        for epoch in range(c['epochs']):
            training_graph=graph
            if c['node_cap'] and graph.num_nodes()>c['node_cap']:
                # Explicit bounded induced context is a scaling adaptation.
                # This is never hidden in a headline paper-reproduction claim.
                ids=torch.randperm(graph.num_nodes(),device='cuda')[:c['node_cap']]
                training_graph=dgl.node_subgraph(graph,ids)
            v1,v2=forward_views(training_graph)
            if c['variant']=='no_ot':
                base=gbt.barlow_twins_loss(v1[1],v2[1]);struct=base*0;match=base
            else:
                struct,match=life.ot_loss_fn.compute_loss(v1,v2)
                base=match+c['alpha']*struct
            kd=base*0
            if teachers is not None and c['variant']!='no_distill':
                old=[]
                with torch.no_grad():
                    for teacher,view in zip(teachers,(v1,v2)):
                        x,_,edges=view
                        tg=dgl.graph(tuple(edges),num_nodes=len(x),device=x.device)
                        teacher(tg,x)
                        z=teacher.second_last_h
                        if isinstance(z,tuple):z=z[0]
                        old.append(F.normalize(z,p=2,dim=1))
                if c['variant'] in ('cosine','mse'):
                    kd=distillation_term(c['variant'],(v1[1],v2[1]),old)
                else:
                    _,_,_,new_plan=life.ot_loss_fn.compute_loss(v1,v2,return_plans=True)
                    with torch.no_grad():
                        _,_,_,old_plan=life.ot_loss_fn.compute_loss(
                            (v1[0],old[0],v1[2]),(v2[0],old[1],v2[2]),return_plans=True)
                    scale=(len(new_plan)/1024.)**.5
                    kd=rowwise_ce_distill(new_plan,old_plan,scale=scale)
            loss=base+c['beta']*kd
            if not torch.isfinite(loss):raise ValueError('Nonfinite SAOT loss')
            life.optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(list(life.encoder1.parameters())+list(life.encoder2.parameters()),1.)
            life.optimizer.step()
            if (epoch+1)%20==0:
                print('LOSS',stage,epoch+1,'mat',float(match),'str',float(struct),'kd',float(kd),flush=True)
        teachers=[]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for student in (life.encoder1,life.encoder2):
                teacher=get_model(None,args).to(next(student.parameters()).device)
                teacher.load_state_dict(student.state_dict(),strict=True)
                teacher.eval()
                teachers.append(teacher)
        for teacher in teachers:
            for p in teacher.parameters():p.requires_grad_(False)
        # Store bounded historical subgraphs AFTER training; no duplicate current graph.
        if c['buffer']>0:
            t=tasks[stage]
            per_class=[((t['y']==j)&t['train_mask']).nonzero().flatten().tolist()
                       for j in (2*stage,2*stage+1)]
            cpu=current.to('cpu')
            _,neighbors=life.sampler(cpu,c['buffer']//2,[50,50],life.encoder1,per_class)
            if neighbors:memory.append(dgl.node_subgraph(cpu,torch.as_tensor(neighbors),store_ids=False).to('cpu'))
        sync();duration=time.perf_counter()-start
        life.encoder1.eval();life.encoder2.eval()
        def encode(task):
            g=to_dgl(task,'cuda')
            with torch.no_grad():
                features=F.normalize(g.ndata['feat'],p=2,dim=1)
                life.encoder1(g,features);z1=life.encoder1.second_last_h
                life.encoder2(g,features);z2=life.encoder2.second_last_h
                return (z1+z2).cpu()
        start=time.perf_counter();scores=evaluate_ssl(encode,tasks,stage,c)
        sync();eval_time=time.perf_counter()-start
        record.stage(stage,scores,duration,eval_time,dict(replay_nodes=sum(g.num_nodes() for g in memory),
             adaptations=['fixed shared split','matched teacher/student sampling IDs',
                          'sampled adjacency only','validation-only probe selection',
                          'memory added after task; current graph not duplicated',
                          'identical normalized feature inputs for student/teacher/evaluation'],
             sigma=c['sigma'],node_cap=c['node_cap'],upstream='rigmor2002/SAOT'))
        torch.save(dict(encoder1_state_dict=life.encoder1.state_dict(),
                        encoder2_state_dict=life.encoder2.state_dict(),args=vars(args)),record.output/f'task{stage:02d}.pt')
        del graph,current,graphs
        torch.cuda.empty_cache()
    record.finish()
