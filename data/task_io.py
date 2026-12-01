from pathlib import Path
import json
import torch

def save_tasks(tasks, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tasks, path)

def load_tasks(path, map_location='cpu'):
    obj = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(obj, (list, tuple)):
        raise ValueError('task file must contain a list or tuple')
    return list(obj)

def task_summary(tasks):
    return {'num_tasks': len(tasks), 'nodes': [int(t['x'].shape[0]) for t in tasks],
            'features': int(tasks[0]['x'].shape[1]) if tasks else 0,
            'classes': sorted({int(y) for t in tasks for y in t['y'].unique()})}

def save_json(data, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
