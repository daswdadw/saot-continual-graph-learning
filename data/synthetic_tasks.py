import torch

def make_synthetic_tasks(seed=42, num_tasks=4, nodes_per_task=24, feature_dim=8, classes_per_task=2):
    g = torch.Generator().manual_seed(seed); tasks = []
    for task in range(num_tasks):
        x = torch.randn(nodes_per_task, feature_dim, generator=g)
        y = torch.randint(0, classes_per_task, (nodes_per_task,), generator=g) + task * classes_per_task
        a = torch.rand(nodes_per_task, nodes_per_task, generator=g)
        edge_index = (a < 0.12).nonzero().t().contiguous()
        tasks.append({'x': x, 'y': y, 'edge_index': edge_index, 'task_id': task})
    return tasks
