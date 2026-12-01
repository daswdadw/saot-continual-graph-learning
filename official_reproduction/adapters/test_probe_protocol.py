"""Run on AutoDL only: python -m unittest discover -s adapters -p 'test_*.py'."""
import importlib.util
from pathlib import Path
import unittest
import torch


def load_probe():
    path = Path(__file__).with_name('probe_protocol.py')
    spec = importlib.util.spec_from_file_location('probe_protocol', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ProbeProtocolTests(unittest.TestCase):
    def test_validation_selection_does_not_observe_test_labels(self):
        probe = load_probe()
        torch.manual_seed(3)
        x = torch.randn(24, 6)
        y = (x[:, 0] > 0).long()
        train, val = torch.arange(12), torch.arange(12, 18)
        altered = y.clone()
        altered[18:] = 1 - altered[18:]
        a, meta_a = probe.fit_probe(x, y, train, val, 2, seed=7, epochs=30)
        b, meta_b = probe.fit_probe(x, altered, train, val, 2, seed=7, epochs=30)
        self.assertEqual(meta_a, meta_b)
        for key in a.state_dict():
            self.assertTrue(torch.equal(a.state_dict()[key], b.state_dict()[key]))

    def test_overlap_is_rejected(self):
        probe = load_probe()
        with self.assertRaises(ValueError):
            probe.fit_probe(torch.randn(6, 2), torch.tensor([0, 1, 0, 1, 0, 1]),
                            torch.tensor([0, 1, 2]), torch.tensor([2, 3]), 2)

    def test_metrics_use_final_row_and_signed_forgetting(self):
        probe = load_probe()
        ap, af = probe.metrics([[.9, float('nan'), float('nan')],
                                [.8, .8, float('nan')], [.7, .6, .9]])
        self.assertAlmostEqual(ap, 2.2 / 3)
        self.assertAlmostEqual(af, -.2)


if __name__ == '__main__':
    unittest.main()
