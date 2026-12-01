"""AutoDL tests: split disjointness and graph-conversion label/mask fidelity."""
import json
from pathlib import Path
import tempfile
import unittest
import torch
from data import Tasks,to_pyg,to_dgl,sha,write_json


class SharedTaskTests(unittest.TestCase):
    def task(self):
        return dict(x=torch.eye(6),y=torch.tensor([0,0,0,1,1,1]),
                    edge_index=torch.tensor([[0,1,3,4],[1,0,4,3]]),node_ids=torch.arange(6)+10,
                    classes=torch.tensor([0,1]),train_mask=torch.tensor([1,0,0,1,0,0]).bool(),
                    val_mask=torch.tensor([0,1,0,0,1,0]).bool(),
                    test_mask=torch.tensor([0,0,1,0,0,1]).bool())
    def test_pyg_conversion_preserves_labels_and_masks(self):
        t=self.task();g=to_pyg(t)
        self.assertTrue(torch.equal(g.y,t['y']))
        self.assertTrue(torch.equal(g.train_mask,t['train_mask']))
        self.assertEqual(g.adj_t.sparse_sizes(),(6,6))
    def test_dgl_conversion_preserves_global_ids_and_features(self):
        t=self.task();g=to_dgl(t)
        self.assertTrue(torch.equal(g.ndata['_ID'],t['node_ids']))
        self.assertTrue(torch.equal(g.ndata['feat'],t['x']))
        self.assertTrue(torch.equal(g.ndata['label'].flatten(),t['y']))
    def test_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'shared_data/corafull/seed42';folder.mkdir(parents=True)
            t=self.task();t['train_mask'][1]=True
            torch.save(t,folder/'task00.pt')
            write_json(folder/'manifest.json',dict(dataset='corafull',seed=42,tasks=[dict(file='task00.pt',sha256=sha(folder/'task00.pt'))]))
            with self.assertRaisesRegex(ValueError,'overlap'):
                Tasks(tmp,'corafull',42).verify()


if __name__=='__main__':unittest.main()
