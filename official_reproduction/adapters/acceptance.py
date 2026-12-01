"""Run mandatory checks on AutoDL; bind gate to current source hashes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from data import write_json
ROOT=Path(__file__).resolve().parents[1]


def source_hash():
    h=hashlib.sha256()
    for p in sorted(ROOT.rglob('*.py')):
        if '.git' in p.parts:continue
        h.update(str(p.relative_to(ROOT)).replace('\\','/').encode())
        h.update(p.read_bytes())
    h.update((ROOT/'sources.lock.json').read_bytes())
    return h.hexdigest()


def main():
    logs=ROOT/'runtime_logs';logs.mkdir(exist_ok=True)
    # Parse adapter sources on AutoDL before importing any training runner.
    # The unmodified TACO upstream script has known syntax errors; the adapter
    # imports its algorithm/model modules rather than that script.
    import ast
    for p in sorted((ROOT/'adapters').glob('*.py')):
        ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    print('ADAPTER_SYNTAX_OK',flush=True)
    subprocess.run([sys.executable,str(ROOT/'adapters/inspect_autodl.py'),'--root',str(ROOT),'--output',str(logs)],check=True)
    runtime=json.loads((logs/'autodl_runtime.json').read_text())
    failures=[name for name,result in runtime['compatibility'].items() if result['returncode']!=0]
    if failures:raise SystemExit('ENVIRONMENT_FAILED '+','.join(failures)+': inspect runtime_logs/autodl_runtime.json')
    with (logs/'adapter_tests.log').open('w') as f:
        result=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'adapters'),'-p','test_*.py','-v'],stdout=f,stderr=subprocess.STDOUT)
    print((logs/'adapter_tests.log').read_text())
    if result.returncode:raise SystemExit('ADAPTER_TESTS_FAILED')
    write_json(logs/'ACCEPTANCE_OK.json',dict(source_sha256=source_hash(),runtime_sha256=hashlib.sha256((logs/'autodl_runtime.json').read_bytes()).hexdigest()))
    print('AUTODL_OFFICIAL_ACCEPTANCE_OK',flush=True)


if __name__=='__main__':main()
