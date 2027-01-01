"""Local CPU-only tests for the 4.10 controllers. No imports of the training model."""
import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.server import phone69_tadastride_singles as queue


class TadaStrideSinglesTests(unittest.TestCase):
    def test_two_lanes_change_only_paths(self):
        self.assertEqual(set(queue.JOBS), {10, 12})
        self.assertEqual(queue.LOCKS, queue.SHARED / 'output/phone69_transfer_20261222')
        for depth, expected_gpu in ((10, 4), (12, 5)):
            gpu, recipe, cfg = queue.plan(depth)
            self.assertEqual(gpu, expected_gpu)
            expected = yaml.safe_load(recipe.read_text())
            expected['paths'].update(dataset_path='/home/researcher/datasets/librispeech',
                global_stats_path=str(queue.SHARED / 'artifacts/evaluations'
                                      / 'phone69_460h_stride_sweep_local_cpu_20261111/inputs/global_stats.json'),
                exp_dir=str(queue.OUT / f'l{depth}'))
            cache = '/home/researcher/.cache/phone69-depth-271b12e'
            expected['data']['phone69_mel_cache'] = dict(root=cache + '/mel', manifest_dir=cache + '/index')
            self.assertEqual(cfg, expected)
            model = cfg['model']
            self.assertEqual(model['time_reduction_input_dim'], 128)
            self.assertEqual(model['num_layers_block1'] + model['num_layers_block2'], depth)
            self.assertEqual(model['paper_control'], dict(method='tadastride', stride=4, sigma_square=5.0))

    def test_lock_exclusive_during_launch_and_no_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lockfile = root / 'gpu4.lock'
            lockfile.touch()

            def launch(recipe, cfg, snapshot, uuid, lock, state):
                with lockfile.open('r+') as other, self.assertRaises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(Path(lock.name), lockfile)
                self.assertEqual(uuid, 'GPU-4')
                self.assertEqual(yaml.safe_load(snapshot.read_text()), cfg)
                state('training', effective=str(snapshot), active=str(recipe), pid=123)
                return dict(code_commit='pin')

            with (patch.object(queue, 'OUT', root / 'runs'), patch.object(queue, 'LOCKS', root),
                  patch.object(queue, 'check_checkout'), patch.object(queue.lanes, 'wait_card') as wait,
                  patch.object(queue, 'preflight', return_value='GPU-4'),
                  patch.object(queue, 'gpu_query', return_value=''),
                  patch.object(queue.lanes, 'run_transfer', side_effect=launch) as train):
                queue.dispatch(10, 'pin')
                result = json.loads((queue.OUT / 'gpu4/state.json').read_text())
                self.assertEqual(result['status'], 'complete')
                self.assertEqual(wait.call_args.args[:2], (4, 'GPU-4'))
                with self.assertRaises(FileExistsError):
                    queue.dispatch(10, 'pin')
                train.assert_called_once()

    def test_busy_card_never_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'gpu5.lock').touch()
            with (patch.object(queue, 'OUT', root / 'runs'), patch.object(queue, 'LOCKS', root),
                  patch.object(queue, 'check_checkout'), patch.object(queue.lanes, 'wait_card'),
                  patch.object(queue, 'preflight', return_value='GPU-5'),
                  patch.object(queue, 'gpu_query', return_value='321'),
                  patch.object(queue.lanes, 'run_transfer') as train):
                with self.assertRaisesRegex(RuntimeError, 'GPU assignment changed'):
                    queue.dispatch(12, 'pin')
                self.assertEqual(json.loads((queue.OUT / 'gpu5/state.json').read_text())['status'], 'failed')
                train.assert_not_called()
