"""Check the actual encoder modules and simulate the serial queue locally."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.server import phone69_depth_sweep as sweep


class DepthSweepTests(unittest.TestCase):
    def test_pairs_and_protocol(self):
        gate = yaml.safe_load(sweep.previous.FRESH.read_text())
        plan = sweep.load_plan()
        self.assertEqual(list(sweep.RECIPES.values()), [
            (family, n) for n in (6, 8, 10, 12, 14) for family in ('gate7_d128', 'stride4_d256')])
        self.assertEqual(len({cfg['paths']['exp_dir'] for cfg in plan.values()}), 10)
        for recipe, cfg in plan.items():
            with self.subTest(config=recipe):
                self.assertEqual(cfg['data'], dict(gate['data'], max_token_limit=6500))
                self.assertEqual(cfg['training'], dict(gate['training'], min_epochs=40))
                self.assertEqual(cfg['seed'], 42)
                self.assertIsNone(cfg['paths']['from_checkpoint'])
                self.assertEqual(cfg['model']['position_encoding'], 'none')
                for key in ('trainer', 'tokenizer', 'decoding'):
                    self.assertEqual(cfg[key], gate[key])
                for key in ('predictor', 'joiner', 'ffn_dim', 'num_heads', 'dropout', 'encoding_dim',
                            'depthwise_conv_kernel_size', 'decoder', 'sequence_mode'):
                    self.assertEqual(cfg['model'][key], gate['model'][key])

    def test_actual_attention_and_width_at_every_depth(self):
        import torch
        from conformer_rnnt.compression.coverage_gate import DualHeadCoverageMixer
        from conformer_rnnt.compression.segment_attention import SegmentAttention
        from conformer_rnnt.lightning_module import LibriSpeechRNNTModule

        for recipe, cfg in sweep.load_plan().items():
            with self.subTest(config=recipe):
                family, n = sweep.RECIPES[recipe]
                gate = family == 'gate7_d128'
                cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
                module = LibriSpeechRNNTModule.from_config(cfg)
                encoder = module.model.transcriber
                self.assertIsNone(encoder.position_encoding)
                self.assertFalse(encoder.rotary_mel)
                self.assertEqual(encoder.time_reduction_stride, 1 if gate else 4)
                self.assertEqual(module.offline_native_definition['layers'], [1, n - 1] if gate else [2, n - 2])
                layers = [m for name, m in encoder.named_modules() if name.endswith('.self_attn')]
                self.assertEqual(len(layers), n)
                for attention in layers:
                    self.assertIsInstance(attention, SegmentAttention if gate else torch.nn.MultiheadAttention)
                    self.assertEqual((attention.num_heads, attention.embed_dim), (8, 128 if gate else 256))
                mixers = [m for m in encoder.modules() if isinstance(m, DualHeadCoverageMixer)]
                self.assertEqual(len(mixers), int(gate))
                if gate:
                    linears = [m for m in mixers[0].modules() if isinstance(m, torch.nn.Linear)]
                    self.assertEqual([(m.in_features, m.out_features) for m in linears],
                                     [(902, 64), (64, 32), (32, 7), (64, 16), (16, 1)])
                self.assertEqual(sum(p.numel() for p in module.parameters()),
                                 430382 + n * 384640 if gate else 396870 + n * 997632)

    def test_refuse_unfinished_predecessor(self):
        with patch.object(sweep, 'read_json', side_effect=[
                dict(status='failed', controller_pid=0), {}, dict(status='failed')]):
            with self.assertRaisesRegex(RuntimeError, 'predecessor stopped'):
                sweep.wait_for_nine(self.fail)

    def test_serial_execution_and_no_restarts(self):
        for failure in (False, True):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                plan = sweep.load_plan()
                for recipe, cfg in plan.items():
                    cfg['paths']['exp_dir'] = str(base / recipe.stem)
                audit = base / 'audit'
                calls = []

                def mock_run(recipe, cfg, lock, state):
                    calls.append(recipe)
                    state('training', active=str(recipe), pid=123)
                    if failure and len(calls) == 2:
                        raise RuntimeError('simulated failure')
                    return dict(config=str(recipe))

                old_mask = os.umask(0o077)
                try:
                    with patch.object(sweep, 'AUDIT', audit), patch.object(sweep.previous, 'LOCK', base / 'lock'), \
                            patch.object(sweep, 'load_plan', return_value=plan), \
                            patch.object(sweep, 'wait_for_nine', return_value={'epoch': 65}) as wait, \
                            patch.object(sweep.previous, 'wait_gpu') as gpu, \
                            patch.object(sweep, 'run_one', side_effect=mock_run):
                        if failure:
                            with self.assertRaisesRegex(RuntimeError, 'simulated failure'):
                                sweep.main()
                        else:
                            sweep.main()
                        wait.assert_called_once()
                        self.assertEqual(gpu.call_count, len(calls))
                        with self.assertRaises(FileExistsError):
                            sweep.main()
                finally:
                    os.umask(old_mask)
                self.assertEqual(calls, list(plan)[:2] if failure else list(plan))
                result = sweep.read_json(audit / 'queue_state.json')
                self.assertEqual(result['status'], 'failed' if failure else 'complete')
                self.assertEqual(len(result['completed']), 1 if failure else 10)
                self.assertEqual(len(result['queued']), 8 if failure else 0)

    def test_require_valid_early_stop_and_epoch_boundary(self):
        recipe, cfg = next(iter(sweep.load_plan().items()))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg['paths']['exp_dir'] = tmp
            last = folder / 'checkpoints/epoch-boundary-epoch=45-step=123-abc.ckpt'
            best = last.parent / 'best.ckpt'
            last.parent.mkdir()
            last.touch()
            best.touch()
            (folder / 'best_checkpoint.txt').write_text(str(best))
            run = dict(config=str(recipe), config_sha256=sweep.sha(recipe), epoch=45, global_step=123,
                       status='trained', resume_checkpoint=None, best_validation_loss=11., code_commit='abc',
                       stopped_early=True, epoch_stopping=dict(stopped_epoch=45), max_token_limit=6500,
                       epoch_boundary_checkpoint=str(last), best_checkpoint=str(best),
                       epoch_boundary_metadata=dict(resume_at_epoch_boundary=True, resume_completed_epochs=45,
                                                    resume_global_step=123, previous_max_token_limit=6500))
            sweep.save(folder / 'run.json', run)
            self.assertEqual(sweep.finished(recipe, cfg)['epoch'], 45)
            for change in (dict(epoch_stopping=dict(stopped_epoch=None)), dict(global_step=122),
                           dict(max_token_limit=8300), dict(resume_checkpoint='old.ckpt')):
                sweep.save(folder / 'run.json', dict(run, **change))
                with self.assertRaises(RuntimeError):
                    sweep.finished(recipe, cfg)
