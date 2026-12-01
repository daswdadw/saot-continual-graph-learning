"""All available paper-method adapters, manifest, execution, and honest coverage.

Named experiment_queue to avoid shadowing Python's standard-library queue.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import numpy as np
from data import prepare,sha,write_json
from probe_protocol import metrics

ROOT=Path(__file__).resolve().parents[1]
METHODS=['joint','twp','ergnn','cat','taco','puma','gae','dgi','gbt','gcn_clu','gcn_par','gcn_comp','trace','saot']
BUFFER={'corafull':[0,40,100,200,400],'arxiv':[0,160,400,800,1600],
        'reddit':[0,160,400,800,1600,4000],'products':[0,100,400,800,1600,4000]}


def jobs(datasets,seeds,methods,epochs):
    result={}
    def add(group,d,m,variant='full',**overrides):
        for seed in seeds:
            method_epochs={'cat':500,'puma':500,'trace':300,'twp':200,'ergnn':200,
                           'taco':50,'saot':100,'gae':200,'dgi':300,'gbt':300,
                           'gcn_clu':1000,'gcn_par':1000,'gcn_comp':500,'joint':200}
            c=dict(method=m,dataset=d,scenario='class',seed=seed,epochs=epochs or method_epochs[m],
                   probe_epochs=2000,lr=.001 if m!='trace' else .0003,
                   alpha=0. if d=='reddit' else .5,beta=.5 if d=='reddit' else .6,sigma=.5,variant=variant,
                   buffer=200 if d=='corafull' else 800,ot_points=1024,
                   node_cap=0,source_protocol='adapted_upstream_clean_evaluation')
            c.update(overrides)
            key=json.dumps(c,sort_keys=True)
            if key in result:result[key]['groups'].append(group);continue
            tag=hashlib.sha256(key.encode()).hexdigest()[:16]
            result[key]=dict(id=f'{m}_{d}_{c["scenario"]}_s{seed}_{variant}_{tag}',groups=[group],config=c)
    for d in datasets:
        for m in methods:
            for scenario in ('class','task'):add('main',d,m,scenario=scenario)
        if 'saot' in methods:
            for scenario in ('class','task'):
                for budget in BUFFER[d]:add('buffer',d,'saot',scenario=scenario,buffer=budget)
                if d=='corafull':
                    for v in ('cosine','mse','no_ot','no_distill'):add('ablation',d,'saot',variant=v,scenario=scenario)
            if d in ('corafull','reddit'):
                for v in [round(i/10,1) for i in range(11)]:
                    add('alpha',d,'saot',alpha=v)
                    add('beta',d,'saot',beta=v)
    return list(result.values())


def verify(path,c):
    done=json.loads((path/'COMPLETE.json').read_text())
    run=json.loads((path/'run.json').read_text())
    if run['config']!=c:raise ValueError('Run config differs from manifest')
    current_sources={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in ROOT.rglob('*.py') if '.git' not in p.parts}
    if run['source_sha256']!=current_sources:raise ValueError('Source changed since run; use original package to verify or rerun')
    if run['source_registry']!=json.loads((ROOT/'sources.lock.json').read_text(encoding='utf-8-sig')):
        raise ValueError('Upstream registry changed since run')
    if sha(path/'run.json')!=done['run_sha256'] or sha(path/'performance_matrix.csv')!=done['matrix_sha256']:
        raise ValueError('Run or matrix hash mismatch')
    for file in ('split_manifest.json','metrics.json','timing.json','stdout.log'):
        if not (path/file).is_file():raise ValueError(f'Missing {file}')
    matrix=np.loadtxt(path/'performance_matrix.csv',delimiter=',',ndmin=2)
    from data import Tasks,SIZES
    tasks=Tasks(path.parent.parent,c['dataset'],c['seed'])
    if sha(tasks.path)!=run['split_manifest_sha256']:raise ValueError('Split manifest changed')
    if matrix.shape!=(SIZES[c['dataset']][1],SIZES[c['dataset']][1]):raise ValueError('Incomplete task matrix')
    if np.any(matrix[np.tril_indices(len(matrix))]<0) or np.any(matrix[np.tril_indices(len(matrix))]>1):
        raise ValueError('Accuracy outside [0,1]')
    if not (path/f'task{len(matrix)-1:02d}.pt').is_file():raise ValueError('Missing last checkpoint')
    ap,af=metrics(matrix)
    result=json.loads((path/'metrics.json').read_text())
    if abs(ap-result['AP'])>1e-8 or abs(af-result['AF'])>1e-8:raise ValueError('Metric mismatch')
    return result


def summarize(root,manifest):
    rows=[];missing=[];invalid=[]
    for job in manifest:
        p=root/'official_results'/job['id']
        if not (p/'COMPLETE.json').exists():missing.append(job['id']);continue
        try:
            m=verify(p,job['config'])
            rows.append(dict(job=job['id'],groups=';'.join(job['groups']),method=m['config']['method'],
                  dataset=m['config']['dataset'],scenario=m['config']['scenario'],seed=m['config']['seed'],
                  variant=m['config']['variant'],alpha=m['config']['alpha'],beta=m['config']['beta'],
                  buffer=m['config']['buffer'],AP=m['AP'],AF=m['AF'],seconds_per_task=m['seconds_per_task'],
                  peak_gpu_bytes=m['peak_gpu_bytes']))
        except Exception as e:invalid.append(dict(job=job['id'],error=str(e)))
    folder=root/'official_results';folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'coverage.json',dict(expected=len(manifest),verified=len(rows),missing=missing,invalid=invalid,
       blocked_methods=['riegrace: verified public author code not located'],
       whole_paper_complete=False,all_available_adapter_jobs_complete=not missing and not invalid,
       protocol_verified=False,
       limitations=['Author exact split/hyperparameter files unavailable.',
                    'TRACE public toy release and TACO temporal-data source require declared adaptations.',
                    'Adapters have not been executed locally; AutoDL gates required.']))
    if rows:
        with (folder/'runs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        from collections import defaultdict
        groups=defaultdict(list)
        for row in rows:
            key=tuple(row[k] for k in ('method','dataset','scenario','variant','alpha','beta','buffer'))
            groups[key].append(row)
        summary=[]
        for key,values in groups.items():
            row=dict(zip(('method','dataset','scenario','variant','alpha','beta','buffer'),key));row['seeds']=len(values)
            for measure in ('AP','AF','seconds_per_task'):
                vals=[v[measure] for v in values]
                row[measure+'_mean']=statistics.mean(vals)
                row[measure+'_std']=statistics.stdev(vals) if len(vals)>1 else 0.
            summary.append(row)
        with (folder/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
        from plots import render
        render(folder,rows,summary)
    print('VERIFIED',len(rows),'EXPECTED',len(manifest),'MISSING',len(missing),'INVALID',len(invalid),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','manifest','run','status','summarize'])
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--datasets',nargs='+',default=['corafull','arxiv','reddit','products'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    p.add_argument('--group',default='all',choices=['all','main','buffer','ablation','alpha','beta'])
    p.add_argument('--epochs',type=int,default=0,help='0 uses explicit method-specific upstream/reference budgets')
    p.add_argument('--max-jobs',type=int,default=0)
    args=p.parse_args();root=args.root.resolve()
    if args.action=='prepare':
        for d in args.datasets:
            for seed in args.seeds:prepare(root,d,seed)
        return
    manifest=jobs(args.datasets,args.seeds,args.methods,args.epochs)
    if args.group!='all':manifest=[j for j in manifest if args.group in j['groups']]
    if args.action in ('status','summarize'):summarize(root,manifest);return
    folder=root/'official_manifests';folder.mkdir(exist_ok=True)
    write_json(folder/'jobs.json',manifest)
    write_json(folder/'scope.json',dict(methods=args.methods,datasets=args.datasets,seeds=args.seeds,
              expected_jobs=len(manifest),blocked=['RieGrace'],paper_complete=False,
              settings='shared clean protocol; upstream adaptation; author exact configuration not released'))
    if args.action=='manifest':print('JOBS',len(manifest),folder/'jobs.json');return
    from acceptance import source_hash
    gate=root/'runtime_logs/ACCEPTANCE_OK.json'
    if not gate.exists() or json.loads(gate.read_text())['source_sha256']!=source_hash():
        raise SystemExit('Run python adapters/acceptance.py on AutoDL after the latest code changes')
    pilot=root/'runtime_logs/PILOT_OK.json'
    if not pilot.exists():raise SystemExit('Run python adapters/pilot.py on AutoDL first')
    pilot_data=json.loads(pilot.read_text())
    passed={(r['method'],r['scenario']) for r in pilot_data['passed']}
    if pilot_data['source_sha256']!=source_hash() or any((m,s) not in passed for m in args.methods for s in ('class','task')):
        raise SystemExit('Selected methods need current-source AutoDL integration pilots')
    if 'saot' in args.methods:
        variants={(r.get('variant'),r.get('buffer')) for r in pilot_data['passed'] if r['method']=='saot'}
        if any((v,8) not in variants for v in ('cosine','mse','no_ot','no_distill')) or ('full',0) not in variants:
            raise SystemExit('SAOT ablation/zero-memory AutoDL pilots required')
    lock=root/'official_results/.queue.lock';lock.parent.mkdir(exist_ok=True)
    try:
        with lock.open('x') as f:f.write(str(__import__('os').getpid()))
    except FileExistsError:raise SystemExit('Queue lock exists; inspect running process before removing it')
    try:
        for index,job in enumerate(manifest):
            if args.max_jobs and index>=args.max_jobs:break
            target=root/'official_results'/job['id']
            if (target/'COMPLETE.json').exists():
                verify(target,job['config']);print('SKIP_VERIFIED',job['id'],flush=True);continue
            if target.exists() and any(target.iterdir()):
                raise RuntimeError(f'Partial result in {target}; inspect logs and archive it before retrying. No silent overwrite.')
            target.mkdir(parents=True,exist_ok=True)
            config=folder/(job['id']+'.json');write_json(config,job['config'])
            cmd=[sys.executable,str(ROOT/'adapters/run_one.py'),'--config',str(config),'--root',str(root),'--output',str(target)]
            print('JOB',index+1,len(manifest),job['id'],flush=True)
            with (target/'stdout.log').open('w') as log:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Job failed: {job["id"]}. See {target / "stdout.log"}')
            verify(target,job['config'])
    finally:
        lock.unlink(missing_ok=True)
        summarize(root,manifest)


if __name__=='__main__':main()
