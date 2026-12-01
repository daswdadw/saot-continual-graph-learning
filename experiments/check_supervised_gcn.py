"""Run on AutoDL only: behavior and protocol checks for supervised GCN."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.train_supervised_gcn import (
    SupervisedGCN, normalized_sparse_adjacency, restricted_logits, tensor_task,
)
from evaluation.metrics import average_performance, average_forgetting


class GCNChecks(unittest.TestCase):
    def test_graph_normalization_deduplicates_and_preserves_isolates(self):
        edges = torch.tensor([[0, 1, 0], [1, 0, 1]])
        a = normalized_sparse_adjacency(edges, 3, torch.device("cpu")).to_dense()
        expected = torch.tensor([[.5, .5, 0.], [.5, .5, 0.], [0., 0., 1.]])
        torch.testing.assert_close(a, expected)

    def test_edges_change_predictions(self):
        model = SupervisedGCN(1, 1, 2, 0).eval()
        with torch.no_grad():
            model.lin1.weight.fill_(1); model.lin1.bias.zero_()
            model.lin2.weight.fill_(1); model.lin2.bias.zero_()
            model.head.weight.zero_(); model.head.weight[0].fill_(1)
            model.head.bias.zero_()
        x = torch.tensor([[1.], [3.]])
        empty = torch.empty((2, 0), dtype=torch.long)
        edge = torch.tensor([[0], [1]])
        self.assertFalse(torch.allclose(model(x, empty), model(x, edge)))

    def test_mask_excludes_future_classes_and_backpropagates(self):
        logits = torch.tensor([[0., 1., 100., 200.]], requires_grad=True)
        out = restricted_logits(logits, torch.tensor([0, 1]))
        self.assertEqual(out.argmax(1).item(), 1)
        torch.nn.functional.cross_entropy(out, torch.tensor([0])).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[0, 2:].abs().sum().item(), 0.)

    def test_numpy_loader_output_and_overlap_rejection(self):
        task = dict(x=np.ones((3, 2)), y=np.array([0, 1, 1]),
                    classes=np.array([0, 1]), edge_index=np.array([[0], [1]]),
                    train_mask=np.array([True, False, False]),
                    test_mask=np.array([False, True, True]))
        self.assertEqual(tensor_task(task)["x"].dtype, torch.float32)
        task["test_mask"][0] = True
        with self.assertRaisesRegex(ValueError, "overlap"):
            tensor_task(task)

    def test_paper_accuracy_and_signed_backward_transfer(self):
        matrix = np.array([[.8, np.nan], [.5, .9]])
        self.assertAlmostEqual(average_performance(matrix), .7)
        self.assertAlmostEqual(average_forgetting(matrix), -.3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

