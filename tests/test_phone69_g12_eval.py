"""G12 CPU evaluation must preserve architecture and the dev-selected weight."""
from pathlib import Path
import unittest

from scripts.evaluation.eval_phone69_g12_ablation import (
    PARAMETERS, VARIANTS, cpu_config, evaluation_layout, recipe, selection,
)


class G12EvalTests(unittest.TestCase):
    def test_cpu_recipe_does_not_change_training_or_compression(self):
        for name in VARIANTS:
            with self.subTest(variant=name):
                _, training, _ = recipe(name, 2, full_batch=True)
                cfg = cpu_config(training, Path('/tmp/example'))
                self.assertEqual(cfg['model'], training['model'])
                self.assertEqual(cfg['decoding']['beam_width'], 20)
                self.assertEqual(cfg['trainer']['accelerator'], 'cpu')
                self.assertNotIn('phone69_mel_cache', cfg['data'])
                self.assertNotIn('phone69_batching', cfg['data'])
                self.assertEqual(cfg['data']['num_workers'], 0)
                self.assertEqual(training['trainer']['devices'], 4)
                self.assertEqual(training['data']['phone69_batching']['per_rank_token_limit'], 8500)
                self.assertIn(name, PARAMETERS)
                layout = dict(stride=1) if name == 'c_kv_only' else dict(positions=[1])
                evaluation_layout(layout, cfg['model'])
                with self.assertRaises(ValueError):
                    evaluation_layout(dict(positions=[2]), cfg['model'])

    def test_best_and_last_checkpoints_are_distinct(self):
        record = dict(epoch=80, global_step=41280, best_validation_loss=8.8,
                      best_checkpoint='/exp/checkpoints/val-none-epoch=79-step=41128.ckpt')
        ckpt = dict(epoch=79, global_step=41128)
        sel = selection(record, ckpt)
        self.assertEqual((sel['epoch'], sel['step']), (80, 41128))
        for bad in (dict(ckpt, epoch=78), dict(ckpt, global_step=41280)):
            with self.assertRaises(ValueError):
                selection(record, bad)
        with self.assertRaises(ValueError):
            selection(dict(record, best_checkpoint='train-none-epoch=79-step=41128.ckpt'), ckpt)
