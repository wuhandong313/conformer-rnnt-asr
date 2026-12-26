"""Local checks of the four-GPU Gate7 batch transition."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import yaml

from conformer_rnnt.lightning_module import LibriSpeechRNNTModule, phone69_rank_batches
from scripts.server import phone69_ddp_resize as resize
from scripts.server.phone69_placement_supplement import save


class PerRankPackingTests(unittest.TestCase):
    def test_partial_groups_split_without_repeating_or_merging(self):
        for count in range(1, 14):
            batches = [list(range(5 * i, 5 * i + 5)) for i in range(count)]
            shards = [phone69_rank_batches(batches, rank, 4) for rank in range(4)]
            self.assertEqual({len(shard) for shard in shards}, {(count + 3) // 4})
            flat = [i for step in zip(*shards) for part in step for i in part]
            self.assertEqual(flat, list(range(5 * count)))
            for shard in shards:
                for part in shard:
                    self.assertTrue(part)
                    self.assertTrue(any(set(part).issubset(batch) for batch in batches))
        for bad in ([], [[]], [[0], [1], [2]], [[i] for i in range(5)]):
            with self.assertRaises(ValueError):
                phone69_rank_batches(bad, 0, 4)

    def test_real_loader_no_second_split_and_unchanged_validation(self):
        cfg = resize.recipe()
        self.assertEqual(cfg['model'], yaml.safe_load(resize.SOURCE.read_text())['model'])
        self.assertEqual(cfg['data']['max_token_limit'], 26000)
        self.assertEqual(cfg['data']['phone69_batching']['per_rank_token_limit'], 6500)
        self.assertEqual(cfg['trainer']['accumulate_grad_batches'], 1)
        self.assertEqual(cfg['trainer']['val_check_interval'], 50)
        self.assertEqual(cfg['trainer']['checkpoint']['train_checkpoint_interval'], 500)
        cfg['paths']['global_stats_path'] = 'assets/statistics/global_stats.json'
        cfg['data']['max_token_limit'] = 48
        cfg['data']['num_workers'] = 0
        cfg['data']['phone69_batching'].update(per_rank_token_limit=12, validation_token_limit=12,
                                               max_padded_frames=400)
        model = LibriSpeechRNNTModule.from_config(cfg)
        sizes = {'train-clean-100': 32, 'train-clean-360': 21, 'dev-clean': 12}

        def source(subset):
            labels = {str(i): 'HH AH0 L' for i in range(sizes[subset])}
            return SimpleNamespace(_url=subset, _walker=list(labels), phone_transcripts=labels,
                                   word_index=None, offsets=[(0, 100)] * len(labels))

        with patch.object(model, '_dataset', side_effect=source):
            model.trainer = SimpleNamespace(global_rank=0, world_size=2)
            with self.assertRaisesRegex(ValueError, 'world size'):
                model.train_dataloader()
            used = {name: [] for name in sizes}
            orders = []
            for rank in range(4):
                model.trainer = SimpleNamespace(global_rank=rank, world_size=4)
                train, dev = model.train_dataloader(), model.val_dataloader()
                train.sampler.set_epoch(7)
                orders.append(list(train.sampler))
                self.assertEqual(len(train), 4)
                self.assertEqual(len(dev), 3)
                for loader in (train, dev):
                    for subset in loader.dataset.datasets:
                        for batch in subset.batches:
                            self.assertTrue(0 < len(batch) <= (1 if loader is dev else 4))
                            used[subset.base_dataset._url].extend(batch)
            self.assertTrue(all(order == orders[0] for order in orders))
            for name, indices in used.items():
                self.assertEqual(sorted(indices), list(range(sizes[name])))
        cfg['trainer']['split_phone69_batches'] = False
        with self.assertRaisesRegex(ValueError, 'distributed'):
            LibriSpeechRNNTModule.from_config(cfg)

    def test_refuse_unrelated_process_or_other_queued_jobs(self):
        ranks = [71, 72, 73, 74]
        queue = dict(pid=70, controller_pid=68, status='training', queued=[], completed=[],
                     active=str(resize.SOURCE), commit='previous', gpus=[4, 5, 6, 7], devices=list('abcd'))
        run = dict(pid=71, status='training', config=queue['active'], code_commit='previous',
                   config_sha256=resize.sha(resize.SOURCE), visible_devices='a,b,c,d', world_size=4,
                   max_token_limit=6500, precision='32-true', resume_checkpoint=None)
        cmd = [resize.ddp.TRAIN, str(resize.SOURCE)]
        args = {68: ['python', 'scripts/server/phone69_ddp_queue.py', 'previous', '--wide-gate'],
                70: ['python', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=4',
                     '--max-restarts=0', *cmd], **{pid: ['python', '-u', *cmd] for pid in ranks}}
        with patch.object(resize, 'process', side_effect=lambda pid: ('S', args[pid])):
            resize.identify(queue, run, 70, ranks)
            for change in (dict(queued=['unrelated']), dict(gpus=[0, 1, 2, 3]), dict(pid=75)):
                with self.assertRaises(RuntimeError):
                    resize.identify(dict(queue, **change), run, 70, ranks)
            args[72] = ['python', 'other.py']
            with self.assertRaises(RuntimeError):
                resize.identify(queue, run, 70, ranks)

    def test_failed_verification_releases_rank_without_terminating_training(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            before = dict(pid=11, status='training', epoch=7, global_step=17000, min_epochs=40,
                          epoch_boundary_metadata=dict(resume_completed_epochs=6, resume_global_step=15186))
            after = dict(before, global_step=17717, epoch_boundary_metadata=dict(resume_completed_epochs=7),
                         last_epoch_throughput=dict(epoch=7, epoch_utterances=132553))
            save(root / 'run.json', before)
            save(root / 'queue_state.json', {})
            with (patch.object(resize.ddp, 'WIDE_OUT', root), patch.object(resize, 'identify'),
                  patch.object(resize, 'revision'), patch.object(resize, 'wait_for'),
                  patch.object(resize, 'process', return_value=('T', [])),
                  patch.object(resize.time, 'sleep', side_effect=lambda _: save(root / 'run.json', after)),
                  patch.object(resize, 'verify_boundary', side_effect=RuntimeError('Missing optimizer')),
                  patch.object(resize.os, 'kill') as kill):
                with self.assertRaisesRegex(RuntimeError, 'Missing optimizer'):
                    resize.retire(root, {}, 10, [11, 12, 13, 14], 7, 'revision', lambda *a, **kw: None)
                self.assertEqual([x.args for x in kill.call_args_list],
                                 [(11, resize.signal.SIGSTOP), (11, resize.signal.SIGCONT)])
