import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.server import phone69_wide_singles as wide


def load(recipe):
    return yaml.safe_load((wide.ROOT / recipe).read_text())


class WideSingleTests(unittest.TestCase):
    def test_five_recipes_share_the_single_gpu_protocol(self):
        ref = load('configs/server_phone69_460h_depth_gate7_d256_l08_ffn1024_h128_b6500_s42_e80_ddp4.yaml')
        self.assertEqual(wide.JOBS, {0: ('gate7', 10), 4: ('gate7', 6), 5: ('stride4', 10),
                                     6: ('stride4', 8), 7: ('stride4', 6)})
        outputs = set()
        for gpu, (method, layers) in wide.JOBS.items():
            recipe = wide.recipe_for(gpu)
            cfg = load(recipe)
            paths = cfg['paths']
            outputs.add(paths['exp_dir'])
            self.assertFalse(any(paths.get(k) for k in ('from_checkpoint', 'initial_weights', 'history')))
            self.assertEqual(Path(paths['exp_dir']).name, recipe.stem.replace('server_', 'exp_', 1))
            self.assertEqual(Path(paths['exp_dir']).parent.name, wide.OUT.name)
            self.assertTrue(paths['exp_dir'].startswith('/home/researcher/' if gpu else '/test21/'))
            for key in ('seed', 'training', 'tokenizer', 'decoding', 'debug'):
                self.assertEqual(cfg[key], ref[key])
            expected = dict(ref['trainer'], devices=1, strategy='auto', split_phone69_batches=False,
                            sync_batchnorm=False, accumulate_grad_batches=1)
            self.assertEqual(cfg['trainer'], expected)
            self.assertEqual(cfg['data'], dict(ref['data'], phone69_mel_cache=cfg['data']['phone69_mel_cache'],
                            phone69_batching=dict(max_padded_frames=88000, phone_bucket_width=8,
                                                 validation_token_limit=6500)))
            self.assertEqual(cfg['data']['max_token_limit'], 6500)
            if method == 'gate7':
                expected = dict(ref['model'], num_layers=layers)
            else:
                original = load(f'configs/server_phone69_460h_depth_stride4_d256_l{layers:02d}_s42_e80.yaml')
                expected = dict(original['model'], ffn_dim=1024)
            self.assertEqual(cfg['model'], expected)
        self.assertEqual(len(outputs), 5)

    def test_launch_once_and_refuse_busy_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (patch.object(wide, 'OUT', root), patch.object(wide.lanes, 'TRANSFER', root),
                  patch.object(wide, 'check_checkout'), patch.object(wide, 'preflight', return_value='GPU-unit'),
                  patch.object(wide.lanes, 'wait_card'), patch.object(wide, 'gpu_query', return_value='') as query,
                  patch.object(wide.lanes, 'run_transfer', return_value={'code_commit': 'main-id'}) as launch):
                wide.dispatch(4, 'main-id')
                self.assertEqual(json.loads((root / 'gpu4/state.json').read_text())['status'], 'complete')
                with self.assertRaises(FileExistsError):
                    wide.dispatch(4, 'main-id')
                query.return_value = '54321'
                with self.assertRaisesRegex(RuntimeError, 'availability'):
                    wide.dispatch(5, 'main-id')
                launch.assert_called_once()

    def test_config_preflight(self):
        for gpu in wide.JOBS:
            recipe = wide.recipe_for(gpu)
            cfg = load(recipe)
            out = Path(cfg['paths']['exp_dir']).parent
            cfg['paths']['global_stats_path'] = str(wide.ROOT / 'artifacts/evaluations'
                / 'phone69_460h_stride_sweep_local_cpu_20261111/inputs/global_stats.json')
            with (patch.object(wide, 'OUT', out), patch.object(Path, 'is_dir', return_value=True),
                  patch.object(wide, 'gpu_query', side_effect=['GPU-unit', 'NVIDIA L20' if gpu else 'A100'])):
                self.assertEqual(wide.preflight(gpu, recipe, cfg), 'GPU-unit')
                cfg['trainer']['accumulate_grad_batches'] = 4
                with self.assertRaisesRegex(ValueError, '6500'):
                    wide.preflight(gpu, recipe, cfg)
                cfg['paths']['from_checkpoint'] = 'old.ckpt'
                with self.assertRaisesRegex(ValueError, 'fresh'):
                    wide.preflight(gpu, recipe, cfg)
