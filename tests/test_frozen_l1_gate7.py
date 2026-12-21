"""Local regression checks for the frozen L1 intervention and queue handoff."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from conformer_rnnt.checkpoint_utils import initialize_phone69_weights
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from scripts.server import phone69_depth_sweep as sweep


def module_from(recipe):
    cfg = yaml.safe_load(recipe.read_text())
    cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
    return LibriSpeechRNNTModule.from_config(cfg)


class FrozenL1Tests(unittest.TestCase):
    def test_transfer_and_freeze(self):
        original = module_from(Path('configs/server_phone69_460h_offline_native_stride1_none_proj128_s42_e50.yaml'))
        model = module_from(sweep.FROZEN)
        encoder = model.model.transcriber
        gate = encoder.compression.stages[0].mixer
        fresh = {k: v.clone() for k, v in gate.state_dict().items()}
        checkpoint = dict(state_dict=original.state_dict(), global_step=136173)
        original.on_save_checkpoint(checkpoint)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.ckpt'

            def transfer():
                torch.save(checkpoint, path)
                return initialize_phone69_weights(model, dict(path=str(path), sha256=sweep.sha(path)))

            metadata = transfer()
            self.assertEqual(metadata['new_gate_parameters'], 61160)
            self.assertEqual(metadata['frozen_parameters'], 394880)
            self.assertEqual(metadata['trainable_parameters'], 3881902)
            checkpoint['offline_native_definition'] = dict(checkpoint['offline_native_definition'], stride=4)
            with self.assertRaisesRegex(ValueError, 'uncompressed'):
                transfer()
        old = original.model.transcriber
        old_layers = [*old.conformer1.conformer_layers, *old.conformer2.conformer_layers]
        layers = [layer for block in encoder.conformer_blocks for layer in block.conformer_layers]
        self.assertEqual(len(layers), len(old_layers))
        for before, after in zip(old_layers, layers):
            torch.testing.assert_close(before.state_dict(), after.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(old.input_linear.state_dict(), encoder.input_linear.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(fresh, gate.state_dict(), atol=0, rtol=0)
        model.eval().train()
        frozen = (encoder.input_linear, encoder.conformer_blocks[0])
        params = {id(p) for group in model.optimizer.param_groups for p in group['params']}
        for block in frozen:
            self.assertTrue(all(not m.training for m in block.modules()))
            self.assertTrue(all(not p.requires_grad and id(p) not in params for p in block.parameters()))
        for block in (gate.weight_head, gate.score_head, encoder.conformer_blocks[1],
                      model.model.predictor, model.model.joiner):
            self.assertTrue(block.training)
            self.assertTrue(all(p.requires_grad and id(p) in params for p in block.parameters()))

    def test_pinned_resume_rejects_mutation_and_newer_last(self):
        plan = sweep.load_plan()
        first, active, *pending = plan
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / 'stride4_source'
            repo.symlink_to(sweep.ROOT, target_is_directory=True)
            folder = root / 'paused'
            plan[active]['paths']['exp_dir'] = str(folder)
            last = folder / 'checkpoints/epoch-boundary-epoch=06-step=15186-abc.ckpt'
            last.parent.mkdir(parents=True)
            last.write_bytes(b'full')
            (folder / 'train.pid').write_text('99999998')
            record = dict(config=str(first))
            old = dict(controller_pid=99999999, pid=99999998, active=str(active), status='training',
                       completed=[record], queued=list(map(str, pending)))
            run = dict(config=str(active), pid=old['pid'], status='training', global_step=15186,
                       code_commit='pinned', config_sha256=sweep.sha(active), resume_checkpoint=None,
                       epoch_boundary_checkpoint=str(last), epoch_boundary_metadata=dict(
                           resume_at_epoch_boundary=True, resume_completed_epochs=6,
                           resume_global_step=15186, previous_max_token_limit=6500))
            sweep.save(root / 'prepause.json', dict(queue=old, run=run, boundary_sha256=sweep.sha(last)))
            sweep.save(folder / 'run.json', dict(run, status='interrupted'))
            with patch.object(sweep, 'finished', return_value=record), \
                    patch.object(subprocess, 'check_output', side_effect=['pinned', b'', 'pinned', b'']):
                completed, resume = sweep.paused_handoff(plan, root)
                self.assertEqual(completed, [record])
                self.assertEqual(resume['checkpoint'], str(last))
                (last.parent / 'last.ckpt').touch()
                with self.assertRaisesRegex(RuntimeError, 'newer'):
                    sweep.check_resume(active, plan[active], resume)
                last.write_bytes(b'changed')
                with self.assertRaisesRegex(RuntimeError, 'recovery'):
                    sweep.check_resume(active, plan[active], resume)

    def test_priority_then_one_resume_then_remaining_depths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = sweep.load_plan()
            first, paused, *remaining = plan
            for recipe, cfg in plan.items():
                cfg['paths']['exp_dir'] = str(root / recipe.stem)
            (root / paused.stem).mkdir()
            priority = yaml.safe_load(sweep.FROZEN.read_text())
            source = root / 'source.ckpt'
            source.write_bytes(b'initial')
            priority['paths'].update(exp_dir=str(root / 'ft'), initial_weights=dict(
                path=str(source), sha256=sha256(b'initial').hexdigest()))
            recipe_path = root / 'ft.yaml'
            recipe_path.write_text(yaml.safe_dump(priority))
            calls = []
            resume_plan = dict(config=str(paused), metadata=dict(resume_global_step=15186))

            def execute(recipe, cfg, lock, state, *, resume=None):
                calls.append((recipe, resume))
                if recipe == recipe_path:
                    snapshot = sweep.read_json(sweep.AUDIT / 'queue_state.json')
                    self.assertEqual(snapshot['queued'], list(map(str, [paused, *remaining])))
                    self.assertEqual(cfg['training']['min_epochs'], cfg['training']['epochs'])
                return dict(config=str(recipe))

            mask = os.umask(0o077)
            try:
                with patch.object(sweep, 'AUDIT', root / 'audit'), patch.object(sweep, 'FROZEN', recipe_path), \
                        patch.object(sweep.previous, 'LOCK', root / 'lock'), patch.object(sweep.previous, 'wait_gpu'), \
                        patch.object(sweep, 'load_plan', return_value=plan), patch.object(sweep, 'wait_for_nine'), \
                        patch.object(sweep, 'paused_handoff', return_value=([dict(config=str(first))], resume_plan)), \
                        patch.object(sweep, 'run_one', side_effect=execute):
                    sweep.wait_for_nine.return_value = {}
                    sweep.main(priority_after_pause=root)
            finally:
                os.umask(mask)
            self.assertEqual(calls, [(recipe_path, None), (paused, resume_plan)] + [(r, None) for r in remaining])
            result = sweep.read_json(root / 'audit/queue_state.json')
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['priority_result']['config'], str(recipe_path))
            self.assertEqual([row['config'] for row in result['completed']], list(map(str, sweep.RECIPES)))
