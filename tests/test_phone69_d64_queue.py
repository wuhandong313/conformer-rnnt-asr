"""Validate D64 models on CPU and exercise both queue handoffs without GPUs."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from conformer_rnnt.compression.coverage_gate import DualHeadCoverageMixer
from conformer_rnnt.compression.segment_attention import SegmentAttention
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from scripts.server import phone69_d64_queue as queue

SNAPSHOT = Path('artifacts/runs/phone69_transfer_20261222/configs/gate7_d256_l06.yaml.log')
COUNTS = (968878, 932550, 1165102, 1128774, 1361326, 1324998, 1557550, 1521222)


class D64Tests(unittest.TestCase):
    def test_complete_recipes_and_actual_models(self):
        self.assertEqual(len(set(queue.RECIPES)), 8)
        self.assertEqual(queue.GPUS, (0, 0, 5, 4, 6, 7, 5, 4))
        for i, recipe in enumerate(queue.RECIPES):
            with self.subTest(recipe=recipe):
                gate, layers = i % 2 == 0, 6 + 2 * (i // 2)
                method = 'gate7' if gate else 'stride4'
                stem = f'phone69_460h_depth_{method}_d64_l{layers:02d}_b8300_s42_e80'
                self.assertEqual(recipe, Path(f'configs/server_{stem}.yaml'))
                source = Path(f'configs/server_phone69_460h_depth_{method}_d128_l12_b8300_s42_e80.yaml')
                expected = yaml.safe_load(source.read_text())
                expected['paths']['exp_dir'] = f'/test21/conformer-rnnt-asr/exp_{stem}'
                model = expected['model']
                model.update(num_heads=4, ffn_dim=256, time_reduction_input_dim=64 if gate else 16)
                model['num_layers' if gate else 'num_layers_block2'] = layers if gate else layers - 2
                cfg = yaml.safe_load(recipe.read_text())
                self.assertEqual(cfg, expected)
                self.assertIsNone(cfg['paths']['from_checkpoint'])
                self.assertEqual(model['predictor']['lstm_layer_norm_epsilon'], 0.001)
                self.assertEqual(cfg['training']['early_stopping'], dict(
                    monitor='Losses/val_loss', patience_epochs=12, min_delta=0.03))
                cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
                module = LibriSpeechRNNTModule.from_config(cfg).eval()
                self.assertEqual(sum(p.numel() for p in module.parameters()), COUNTS[i])
                encoder = module.model.transcriber
                self.assertEqual(module.offline_native_definition['layers'],
                                 [1, layers - 1] if gate else [2, layers - 2])
                self.assertEqual(encoder.input_linear.out_features, 64 if gate else 16)
                attention = [m for name, m in encoder.named_modules() if name.endswith('.self_attn')]
                self.assertEqual(len(attention), layers)
                for attn in attention:
                    self.assertIsInstance(attn, SegmentAttention if gate else torch.nn.MultiheadAttention)
                    self.assertEqual((attn.num_heads, attn.embed_dim), (4, 64))
                self.assertEqual(sum(isinstance(m, DualHeadCoverageMixer) for m in encoder.modules()), int(gate))
                if gate:
                    self.assertTrue(encoder.compression.stages[0].batched_plan)
                with torch.no_grad():
                    logits, sizes, _, _ = module.model(
                        torch.randn(2, 53, 80), torch.tensor([53, 39]),
                        torch.randint(0, 69, (2, 6)), torch.tensor([6, 4]))
                self.assertEqual(logits.shape[2:], (6, 70))
                self.assertTrue(torch.isfinite(logits).all())
                self.assertTrue((sizes > 0).all())

    def test_path_overrides_only(self):
        with patch.object(queue, 'ROOT', Path('/test21/conformer-rnnt-asr')):
            self.assertEqual(list(queue.plan_for(0, None)), list(queue.RECIPES[:2]))
        with self.assertRaises(ValueError):
            queue.plan_for(0, SNAPSHOT)
        with self.assertRaises(ValueError):
            queue.plan_for(5, None)
        for gpu in (4, 5, 6, 7):
            machine = yaml.safe_load(SNAPSHOT.read_text())
            machine['data']['max_token_limit'] = 6500
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'old.yaml'
                path.write_text(yaml.safe_dump(machine))
                with patch.object(queue, 'AUDIT', Path(tmp)):
                    plan = queue.plan_for(gpu, path)
                self.assertEqual(list(plan), [p for p, g in zip(queue.RECIPES, queue.GPUS) if g == gpu])
                for recipe, cfg in plan.items():
                    ref = yaml.safe_load(recipe.read_text())
                    ref['paths'].update(dataset_path=machine['paths']['dataset_path'],
                                        global_stats_path=machine['paths']['global_stats_path'],
                                        exp_dir=str(Path(tmp) / Path(ref['paths']['exp_dir']).name))
                    ref['data']['phone69_mel_cache'] = machine['data']['phone69_mel_cache']
                    self.assertEqual(cfg, ref)

    def test_a100_requires_original_order_and_success(self):
        before = dict(completed=[dict(config='a')], active='b', queued=['c', 'd'])
        after = dict(status='complete', queued=[], completed=[dict(config=s) for s in 'abcd'])
        queue.check_complete(0, before, after)
        for bad in (dict(status='failed'), dict(queued=['d']), dict(active='c'),
                    dict(completed=[dict(config=s) for s in 'abdc'])):
            with self.assertRaises(RuntimeError):
                queue.check_complete(0, before, dict(after, **bad))

    def test_a100_dispatch_and_no_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'serial').touch()
            edit = root / 'edit.lock'
            old = root / 'queue_state.json'
            queue.save(old, dict(completed=[dict(config='old')], queued=[], status='complete', edit_lock=str(edit)))
            original = old.read_bytes()
            plan = {p: yaml.safe_load(p.read_text()) for p in queue.RECIPES[:2]}
            with patch.object(queue, 'AUDIT', root / 'tail'), patch.object(queue.history, 'AUDIT', root), \
                    patch.object(queue.history, 'EDIT_LOCK', edit), patch.object(queue.serial, 'LOCK', root / 'serial'), \
                    patch.object(queue, 'plan_for', return_value=plan), patch.object(queue.serial, 'wait_gpu'), \
                    patch.object(queue.depth, 'run_one', side_effect=lambda p, *_: dict(config=str(p))) as runner:
                queue.dispatch(0)
                with self.assertRaises(FileExistsError):
                    queue.dispatch(0)
            self.assertEqual([c.args[0] for c in runner.call_args_list], list(plan))
            self.assertEqual(old.read_bytes(), original)

    def test_transfer_failure_never_retries_or_claims_next(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'gpu5.lock').touch()
            prior = root / 'gpu5.state.json'
            q = dict(gpu='5', uuid='GPU-five', status='complete', completed=[5, 2], queued=[], failed=[])
            queue.save(prior, q)
            original = prior.read_bytes()
            with patch.object(queue, 'AUDIT', root / 'tail'), patch.object(queue, 'TRANSFER', root), \
                    patch.object(queue, 'wait_card'), patch.object(queue.subprocess, 'Popen') as popen, \
                    patch.object(queue, 'git_head', return_value='commit'):
                popen.return_value.pid = 11
                def fail():
                    snapshot = Path(popen.call_args.args[0][-1])
                    cfg = yaml.safe_load(snapshot.read_text())
                    folder = Path(cfg['paths']['exp_dir'])
                    queue.save(folder / 'run.json', dict(status='failed', error='CUDA out of memory'))
                    return 1

                popen.return_value.wait.side_effect = fail
                with self.assertRaisesRegex(RuntimeError, 'Exit 1: CUDA out of memory'):
                    queue.dispatch(5, SNAPSHOT)
                self.assertEqual(popen.call_count, 1)
                env = popen.call_args.kwargs['env']
                self.assertEqual(env['PYTORCH_CUDA_ALLOC_CONF'], 'expandable_segments:True')
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], q['uuid'])
                self.assertEqual(env['RESUME_LAST'], '0')
                state = queue.depth.read_json(queue.AUDIT / 'gpu5/queue_state.json')
                self.assertEqual(state['status'], 'failed')
                self.assertEqual(state['active'], str(queue.RECIPES[2]))
                self.assertEqual(state['queued'], [str(queue.RECIPES[6])])
                self.assertEqual(prior.read_bytes(), original)
                with self.assertRaises(FileExistsError):
                    queue.plan_for(5, SNAPSHOT)
            for bad in (dict(uuid='GPU-other'), dict(status='running'), dict(completed=[5])):
                with self.assertRaises(RuntimeError):
                    queue.check_complete(5, q, dict(q, **bad))
