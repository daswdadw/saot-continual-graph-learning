import torch

class LinearSequential:
    def __init__(self, dim, classes, lr=.01):
        self.model = torch.nn.Linear(dim, classes)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train_task(self, x, y, epochs=20, replay=None):
        losses = []; xx, yy = (x, y) if replay is None else (torch.cat([x, replay[0]]), torch.cat([y, replay[1]]))
        for _ in range(epochs):
            self.opt.zero_grad(); loss = torch.nn.functional.cross_entropy(self.model(xx), yy)
            loss.backward(); self.opt.step(); losses.append(float(loss))
        return losses

    def predict(self, x): return self.model(x).argmax(1)

def run(tasks, seed=42, epochs=20, replay_budget=0):
    torch.manual_seed(seed); dim = tasks[0]['x'].shape[1]
    classes = max(int(t['y'].max()) for t in tasks) + 1
    learner = LinearSequential(dim, classes); seen=[]; labels=[]; predictions=[]; losses=[]
    for t in tasks:
        replay = None
        if replay_budget and seen: replay = (torch.cat(seen)[-replay_budget:], torch.cat(labels)[-replay_budget:])
        losses.extend(learner.train_task(t['x'], t['y'], epochs, replay))
        seen.append(t['x']); labels.append(t['y'])
        predictions.append([learner.predict(q['x']) for q in tasks])
    from evaluation.metrics import performance_matrix
    return learner, performance_matrix(predictions, [t['y'] for t in tasks], len(tasks)), losses
