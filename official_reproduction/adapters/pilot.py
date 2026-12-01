"""AutoDL-only two-task integration pilots; synthetic scores are not results."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
from data import write_json,sha
from acceptance import ROOT,source_hash


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--methods',nargs='+',default=['joint','twp','ergnn','cat','taco','puma','gae','dgi','gbt','gcn_clu','gcn_par','gcn_comp','trace','saot'])
    args=p.parse_args()
    gate=ROOT/'runtime_logs/ACCEPTANCE_OK.json'
    if not gate.exists() or json.loads(gate.read_text())['source_sha256']!=source_hash():
        raise SystemExit('Run adapters/acceptance.py first')
    work=ROOT/'pilot_artifacts'/source_hash()[:16]
    folder=work/'shared_data/corafull/seed42';folder.mkdir(parents=True,exist_ok=True)
    generator=torch.Generator().manual_seed(42);entries=[]
    for task_id in range(2):
        n=80
        x=torch.randn(n,40,generator=generator)
        y=torch.arange(n)//40+2*task_id
        row=[];col=[]
        for i in range(n):
            for shift in (1,2,3,5):
                j=(i//40)*40+(i+shift)%40
                row.extend((i,j));col.extend((j,i))
        t=dict(task=task_id,x=x,y=y,edge_index=torch.tensor([row,col]),classes=torch.tensor([2*task_id,2*task_id+1]),
               node_ids=torch.arange(n)+task_id*n)
        indices=torch.arange(n)%5
        t['train_mask']=indices<3;t['val_mask']=indices==3;t['test_mask']=indices==4
        file=folder/f'task{task_id:02d}.pt';torch.save(t,file)
        entries.append(dict(file=file.name,sha256=sha(file),nodes=n,edges=len(row)))
    write_json(folder/'manifest.json',dict(dataset='corafull',seed=42,tasks=entries,
                    source='synthetic integration pilot; never paper evidence'))
    passed=[]
    for method in args.methods:
        cases=[(scenario,'full',8) for scenario in ('class','task')]
        if method=='saot':
            cases += [('class',v,8) for v in ('cosine','mse','no_ot','no_distill')]
            cases += [('class','full',0)]
        for scenario,variant,buffer in cases:
            c=dict(method=method,dataset='corafull',scenario=scenario,seed=42,epochs=3,probe_epochs=5,
                   lr=.001,alpha=.5,beta=.6,sigma=.5,variant=variant,buffer=buffer,ot_points=32,
                   node_cap=0,condense_steps=2,source_protocol='synthetic_integration_pilot')
            target=work/f'{method}_{scenario}_{variant}_B{buffer}';config=work/f'{method}_{scenario}_{variant}_B{buffer}.json'
            if target.exists():
                import datetime
                target=work/f'{method}_{scenario}_{datetime.datetime.now().strftime("%H%M%S%f")}'
            target.mkdir(parents=True)
            write_json(config,c)
            print('PILOT_START',method,scenario,flush=True)
            with (target/'stdout.log').open('w') as log:
                result=subprocess.run([sys.executable,str(ROOT/'adapters/run_one.py'),'--config',str(config),
                         '--root',str(work),'--output',str(target)],stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                print((target/'stdout.log').read_text(errors='replace')[-12000:])
                raise SystemExit(f'PILOT_FAILED {method} {scenario}: {target / "stdout.log"}')
            if not (target/'COMPLETE.json').exists():raise SystemExit('Pilot process omitted completion record')
            passed.append(dict(method=method,scenario=scenario,variant=variant,buffer=buffer,output=str(target)))
            print('PILOT_PASSED',method,scenario,flush=True)
    write_json(ROOT/'runtime_logs/PILOT_OK.json',dict(source_sha256=source_hash(),passed=passed,
              claim='integration execution only; no numerical reproduction claim'))
    print('AUTODL_OFFICIAL_PILOTS_OK',flush=True)


if __name__=='__main__':main()
