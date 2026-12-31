"""G12 ablation definitions, differentiable memory bounds and serial DDP handoffs."""

from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from common import Batch
from conformer_rnnt.compression.coverage_gate import CoverageGate, ExtremaFrames
from conformer_rnnt.lightning_module import LibriSpeechRNNTModule
from conformer_rnnt.model import conformer_rnnt_model_from_config
from scripts.evaluation.theoretical_phone69_macs import encoder_macs, observed_trace
from scripts.server import phone69_g12_ablation as queue


def module_config(name):
    _, cfg, _ = queue.recipe(name, 0)
    cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
    return cfg


class G12AblationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_all_extrema_have_the_original_center_or_the_full_gate_weight_branch(self):
        hard = ExtremaFrames(8)
        dims = dict(hidden_dim=64, weight_head_dim=32)
        soft = ExtremaFrames(8, weights=dims)
        full = CoverageGate(8, 1.0, dual_head=dict(dims, score_head_dim=16), batched_plan=True).eval()
        soft.mixer.load_state_dict({k: p for k, p in full.mixer.state_dict().items()
                                    if not k.startswith('score_head.')}, strict=True)
        for m in (hard, soft, full):
            m.record_indices = True
        self.assertEqual(list(hard.parameters()), [])
        self.assertFalse(hasattr(soft.mixer, 'score_head'))
        for sizes in ([103, 64, 4, 1, 0], [1, 0], [0, 0]):
            lengths = torch.tensor(sizes, dtype=torch.int32)
            x = torch.randn(len(sizes), max(sizes), 8)
            expected = full(x, lengths)
            weighted = soft(x, lengths)
            direct, counts = hard(x, lengths)
            torch.testing.assert_close(weighted, expected)
            torch.testing.assert_close(counts, expected[1])
            self.assertEqual(soft.last_indices, full.last_indices)
            self.assertEqual(hard.last_indices, full.last_indices)
            for row, indices in enumerate(full.last_indices['centres']):
                self.assertEqual(indices, sorted(set(indices)))
                torch.testing.assert_close(direct[row, :len(indices)], x[row, indices])
                self.assertEqual(direct[row, len(indices):].count_nonzero(), 0)
                x[row, sizes[row]:] = 1e6
            torch.testing.assert_close(soft(x, lengths), expected)

    def test_architecture_checkpoints_and_counts(self):
        with patch.object(sys, 'path', [str(queue.ddp.ROOT / 'scripts/evaluation'), *sys.path]):
            from measure_phone69_460h_compute import observe
        for i, variant in enumerate(queue.VARIANTS):
            with self.subTest(variant=variant):
                cfg = module_config(variant)
                m = LibriSpeechRNNTModule.from_config(cfg).eval()
                standalone = conformer_rnnt_model_from_config(cfg)
                standalone.load_state_dict(m.model.state_dict(), strict=True)
                expected = (4984902, 5045005, 4984902, 5046062)
                self.assertEqual(sum(p.numel() for p in m.parameters()), expected[i])
                self.assertEqual(m.has_gate, i == 3)
                enc = m.model.transcriber
                layers = [layer for block in enc.conformer_blocks for layer in block.conformer_layers]
                self.assertEqual(len(layers), 12)
                self.assertTrue(all(hasattr(layer.self_attn, 'last_segment_counts') == (i != 3)
                                    for layer in layers))
                counts, lengths = Counter(), []
                observe(m, counts, lengths)
                with torch.no_grad():
                    _, out = enc(torch.randn(1, 129, 80), torch.tensor([129], dtype=torch.int32))
                n = out.item()
                self.assertEqual(lengths, [129] + [n] * 11)
                candidates, memory = {}, []
                if i == 2:
                    self.assertEqual(n, 129)
                    self.assertEqual(len(enc.compression.stages), 0)
                else:
                    candidates['1'] = enc.compression.stages[0].last_candidate_lengths[0]
                    if i != 3:
                        self.assertEqual(candidates['1'], n)
                if i != 3:
                    memory = [int(layer.self_attn.last_segment_counts.item()) for layer in layers]
                row = dict(layer_frames=lengths, output_steps=n, candidate_counts=candidates,
                           attention_segments=memory or None)
                model = cfg['model']
                structural = encoder_macs(model, observed_trace(model, 129, row))
                self.assertEqual({k: counts[k] for k in structural}, structural)
                if i == 1:
                    self.assertEqual(counts['fusion_mlp'], n * 60000)

    def test_grouped_loss_gradients_and_batchnorm_match_full_batch(self):
        batch = Batch(torch.randn(3, 81, 80), torch.tensor([81, 68, 47], dtype=torch.int32),
                      torch.tensor([[5, 6, 9], [13, 10, 0], [40, 0, 0]], dtype=torch.int32),
                      torch.tensor([3, 2, 1], dtype=torch.int32))
        for variant in queue.VARIANTS:
            with self.subTest(variant=variant):
                cfg = module_config(variant)
                cfg['training']['rnnt_group_max_b'] = 1
                bounded = LibriSpeechRNNTModule.from_config(cfg)
                cfg['training'].update(rnnt_loss_chunk='batch', checkpoint_encoder_layers=False)
                dense = LibriSpeechRNNTModule.from_config(cfg)
                dense.load_state_dict(bounded.state_dict(), strict=True)
                losses = []
                for m in (dense, bounded):
                    torch.manual_seed(44)
                    with patch.object(m, 'log'):
                        loss = m.training_step(batch, 0)
                    self.assertTrue(loss.isfinite())
                    losses.append(loss.detach())
                    loss.backward()
                torch.testing.assert_close(*losses)
                for (name, a), (_, b) in zip(dense.named_parameters(), bounded.named_parameters()):
                    self.assertIsNotNone(b.grad, name)
                    torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-5, msg=lambda msg: name + msg)
                for a, b in zip(dense.buffers(), bounded.buffers()):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_sequential_groups_with_two_verified_resumes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, 'OUT', Path(tmp).resolve()), \
                patch.object(queue.ddp, 'LOCKS', Path(tmp)), patch.object(queue, 'check_checkout'), \
                patch.object(queue.ddp, 'gpu_query', side_effect=lambda g, q: str(g) if q == 'gpu=uuid' else ''), \
                patch.object(queue.ddp, 'launch') as launch, patch.object(queue, 'verify_boundary') as verify:
            jobs = {name: [(*queue.recipe(name, i), 'digest') for i in range(3)] for name in queue.VARIANTS}
            devices = ['4', '5', '6', '7']
            sequence = []

            def train(path, cfg, folder, digest, physical, commit, state, resume):
                self.assertEqual(devices, physical)
                i = len(sequence) % 3
                limit, end, steps, _ = queue.PHASES[i]
                start = (0, 13860, 15780)[i]
                self.assertEqual(resume is None, i == 0)
                if resume:
                    self.assertEqual(resume['metadata']['resume_global_step'], start)
                    self.assertEqual(Path(cfg['paths']['from_checkpoint']).resolve(), Path(resume['checkpoint']))
                else:
                    (folder / 'checkpoints').mkdir(parents=True)
                boundary = folder / 'checkpoints' / f'epoch-{end}.ckpt'
                boundary.write_bytes(b'checkpoint')
                step = start + steps * (end - (0, 7, 10)[i])
                verify.return_value = dict(best_loss=1.0, best=str(boundary), boundary_sha256=queue.sha(boundary))
                queue.save(folder / 'run.json', dict(
                    epoch_boundary_checkpoint=str(boundary), precision='32-true',
                    early_stopping=cfg['training']['early_stopping'],
                    phone69_batching=cfg['data']['phone69_batching'],
                    last_epoch_throughput=dict(epoch_utterances=132553),
                    restored_adam_step=start, restored_scheduler_step=start,
                    epoch_boundary_metadata=dict(resume_global_step=step, resume_completed_epochs=end)))
                sequence.append((folder, limit))
                return dict(epoch=end, global_step=step, best_validation_loss=1.0)

            launch.side_effect = train
            pending, done = list(jobs), []
            queue.run(jobs, devices, 'commit', lambda *a, **kw: None, pending, done)
            self.assertEqual(sequence, [(job[2], job[1]['data']['max_token_limit'])
                                        for group in jobs.values() for job in group])
            self.assertEqual(pending, [])
            self.assertEqual([r['variant'] for r in done], list(jobs))
            self.assertEqual(verify.call_count, 8)

    def test_fresh_8500_queue_skips_both_smaller_budgets(self):
        actual = queue.plan(full_batch=True)
        for name, group in actual.items():
            self.assertEqual(len(group), 1)
            path, cfg, folder, digest = group[0]
            _, ref, _ = queue.recipe(name, 2)
            ref['paths'].update(exp_dir=str(folder), from_checkpoint=None)
            self.assertEqual(cfg, ref)
            self.assertEqual(folder.parent, queue.FULL_OUT)
            self.assertEqual(cfg['data']['phone69_batching']['per_rank_token_limit'], 8500)
            self.assertEqual(cfg['data']['max_token_limit'], 34000)
            self.assertEqual(cfg['training']['min_epochs'], 40)
            self.assertEqual(cfg['training']['epochs'], 80)
            self.assertEqual(cfg['training']['warmup_steps'], 10000)
        for item in queue.manifest(actual):
            phase, = item['phases']
            self.assertEqual(phase['steps_per_epoch'], 516)
            self.assertEqual(phase['token_limit'], 34000)
            self.assertEqual(phase['log'], str(Path(item['exp_dir']) / 'train.log'))
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue.ddp, 'LOCKS', Path(tmp)), \
                patch.object(queue, 'check_checkout'), patch.object(queue, 'read_json') as record, \
                patch.object(queue.ddp, 'gpu_query', side_effect=lambda g, q: str(g) if q == 'gpu=uuid' else ''), \
                patch.object(queue.ddp, 'launch', return_value=dict(epoch=40, global_step=20640)) as launch, \
                patch.object(queue, 'save'), patch.object(queue, 'verify_boundary') as boundary:
            cfg = actual[queue.VARIANTS[0]][0][1]
            record.return_value = dict(precision='32-true', last_epoch_throughput=dict(epoch_utterances=132553),
                                       early_stopping=cfg['training']['early_stopping'],
                                       phone69_batching=cfg['data']['phone69_batching'])
            pending, done = list(actual), []
            queue.run(actual, ['4', '5', '6', '7'], 'commit', lambda *a, **kw: None, pending, done)
            self.assertEqual(launch.call_count, 4)
            self.assertTrue(all(c.kwargs['resume'] is None for c in launch.call_args_list))
            self.assertEqual([r['variant'] for r in done], list(queue.VARIANTS))
            self.assertEqual(pending, [])
            boundary.assert_not_called()

    def test_replacement_only_stops_the_pinned_launcher(self):
        path, _, folder = queue.recipe(queue.VARIANTS[0], 0)
        controller, launcher, ranks = 2, 3, [4, 5, 6, 7]
        devices = list(map(str, ranks))
        source = dict(status='training', pid=launcher, controller_pid=controller, commit=queue.PILOT_COMMIT,
                      gpus=ranks, devices=devices, completed=[], queued=list(queue.VARIANTS[1:]), active=str(path))
        run = dict(status='training', pid=ranks[0], config=str(path), config_sha256=queue.sha(path),
                   code_commit=source['commit'], max_token_limit=8300, world_size=4, visible_devices=','.join(devices),
                   epoch_boundary_metadata=dict(resume_completed_epochs=1, resume_global_step=1980))
        commands = {controller: ['scripts/server/phone69_g12_ablation.py', source['commit']],
                    launcher: ['python', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                               '--nproc-per-node=4', '--max-restarts=0', queue.ddp.TRAIN, str(path)]}
        commands.update({pid: [queue.ddp.TRAIN, str(path)] for pid in ranks})
        with patch.object(queue, 'process', side_effect=lambda pid: ('R', commands[pid])), \
                patch.object(queue, 'read_json', side_effect=lambda p: run if p.name == 'run.json' else source), \
                patch.object(queue, 'save') as save, patch.object(queue, 'verify_boundary'), \
                patch.object(queue, 'wait_for'), patch.object(queue.os, 'kill') as kill:
            state = lambda *a, **kw: None
            commands[6][-1] = 'unrelated'
            with self.assertRaisesRegex(RuntimeError, 'identity'):
                queue.replace_pilot(launcher, ranks, devices, state)
            kill.assert_not_called()
            commands[6][-1] = str(path)
            queue.replace_pilot(launcher, ranks, devices, state)
            kill.assert_called_once_with(launcher, queue.signal.SIGTERM)
            self.assertEqual(save.call_args.args[1]['status'], 'superseded')

    def test_pinned_recipes(self):
        jobs = queue.plan()
        self.assertEqual(list(jobs), list(queue.VARIANTS))
        self.assertEqual(len({group[0][2] for group in jobs.values()}), 4)
        for group in jobs.values():
            self.assertEqual([cfg['training']['epochs'] for _, cfg, _, _ in group], [7, 10, 80])
            self.assertEqual([cfg['trainer']['val_check_interval'] for _, cfg, _, _ in group], [200, 65, 52])
            self.assertEqual([cfg['data']['max_token_limit'] for _, cfg, _, _ in group], [8300, 26000, 34000])
            self.assertIsNone(group[0][1]['paths']['from_checkpoint'])
            for _, cfg, folder, _ in group:
                self.assertEqual(folder, group[0][2])
                self.assertEqual(cfg['trainer']['devices'], 4)
                self.assertEqual(cfg['seed'], 42)
                self.assertEqual(cfg['model']['predictor']['lstm_layer_norm_epsilon'], 0.001)
