"""Full accumulated-task joint training reference with real full-batch gradients."""
import time
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from data import Tasks
from common import seed_all,sync,Recorder,evaluate_supervised


def run(c,root,out):
    tasks=Tasks(root,c['dataset'],c['seed']);tasks.verify();seed_all(c['seed'])
    class GCN(torch.nn.Module):
        def __init__(self):
            super().__init__();self.a=GCNConv(tasks[0]['x'].shape[1],512);self.b=GCNConv(512,2*len(tasks))
        def forward(self,t):
            x,e=t['x'].cuda(),t['edge_index'].cuda()
            return self.b(F.relu(self.a(x,e)),e)
    record=Recorder(out,c,tasks)
    for stage in range(len(tasks)):
        model=GCN().cuda();opt=torch.optim.Adam(model.parameters(),lr=c['lr'],weight_decay=5e-4)
        sync();start=time.perf_counter();model.train()
        for epoch in range(c['epochs']):
            opt.zero_grad()
            # Backpropagate each full task into the same gradient accumulator.
            # This equals the mean full-task objective; no history sampling.
            for i in range(stage+1):
                t=tasks[i];lo,hi=(2*i,2*i+2) if c['scenario']=='task' else (0,2*stage+2)
                logits=model(t);mask=t['train_mask'].cuda()
                loss=F.cross_entropy(logits[mask,lo:hi],t['y'][t['train_mask']].cuda()-lo)/(stage+1)
                loss.backward()
            opt.step()
        sync();duration=time.perf_counter()-start;model.eval()
        start=time.perf_counter();scores=evaluate_supervised(model,tasks,stage,c['scenario'])
        sync();evaluation=time.perf_counter()-start
        record.stage(stage,scores,duration,evaluation,dict(history='all tasks; all training nodes',
                     replay=False,protocol='fresh full joint model at each stage; mean task CE',
                     caveat='full-joint reference; paper exact joint architecture/epochs not released'))
        torch.save(model.state_dict(),record.output/f'task{stage:02d}.pt')
        del model,opt
        torch.cuda.empty_cache()
    record.finish()
