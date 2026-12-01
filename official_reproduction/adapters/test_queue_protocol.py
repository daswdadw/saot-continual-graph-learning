"""AutoDL manifest coverage tests: method identity, paper grids, deduplication."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('official_queue',Path(__file__).with_name('experiment_queue.py'))
queue=importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class ManifestTests(unittest.TestCase):
    def test_all_available_main_methods_have_both_scenarios_and_five_seeds(self):
        manifest=queue.jobs(['corafull'],[42,43,44,45,46],queue.METHODS,100)
        expected={(m,s,seed) for m in queue.METHODS for s in ('class','task') for seed in range(42,47)}
        actual={(j['config']['method'],j['config']['scenario'],j['config']['seed']) for j in manifest if 'main' in j['groups']}
        self.assertEqual(expected,actual)
    def test_paper_sensitivity_grid_and_zero_buffer_are_present(self):
        manifest=queue.jobs(['corafull'],[42],['saot'],100)
        alpha={j['config']['alpha'] for j in manifest if 'alpha' in j['groups']}
        self.assertEqual(alpha,{round(i/10,1) for i in range(11)})
        buffer={j['config']['buffer'] for j in manifest if 'buffer' in j['groups']}
        self.assertEqual(buffer,{0,40,100,200,400})
    def test_no_duplicate_jobs(self):
        manifest=queue.jobs(['corafull','reddit'],[42],['saot'],100)
        self.assertEqual(len(manifest),len({j['id'] for j in manifest}))
    def test_riegrace_is_never_silently_substituted(self):
        self.assertNotIn('riegrace',queue.METHODS)


if __name__=='__main__':unittest.main()
