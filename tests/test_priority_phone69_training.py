import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.server import prioritize_phone69_training as queue


class PriorityTrainingTests(unittest.TestCase):
    def test_exited_linux_trainer_with_unreadable_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            proc = repo / "903"
            proc.mkdir()
            (proc / "comm").write_text("python")
            (proc / "stat").write_text("903 (python) Z 1")
            job = dict(repo=str(repo), config="train.yaml")
            with patch.object(queue, "PROC", repo):
                (proc / "cmdline").write_bytes(b"")
                self.assertFalse(queue.trainer_is_alive(903, job))
                (proc / "cmdline").write_bytes(
                    b"python\0scripts/server/train_phone69_460h_one.py\0train.yaml\0"
                )
                orig = Path.resolve

                def resolve(path, *args, **kwargs):
                    if path == proc / "cwd":
                        raise PermissionError("exiting task")
                    return orig(path, *args, **kwargs)

                with patch.object(Path, "resolve", resolve):
                    self.assertFalse(queue.trainer_is_alive(903, job))
                    (proc / "stat").write_text("903 (python) R 1")
                    with self.assertRaises(PermissionError):
                        queue.trainer_is_alive(903, job)

    def test_preflight_checks_source_before_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for subset in ("train-clean-100", "dev-clean"):
                (root / "LibriSpeech" / subset).mkdir(parents=True)
            (root / "source.ckpt").write_bytes(b"verified")
            recipe = dict(
                paths=dict(
                    dataset_path=tmp,
                    global_stats_path=str(root / "stats"),
                    exp_dir=str(root / "new"),
                    initial_weights=dict(
                        path=str(root / "source.ckpt"), sha256=hashlib.sha256(b"verified").hexdigest()
                    ),
                ),
                tokenizer=dict(vocab_path="vocab"),
                data=dict(train_subset=["train-clean-100"], val_subset="dev-clean"),
            )
            (root / "stats").touch()
            (root / "vocab").touch()
            (root / "config.yaml").write_text(yaml.safe_dump(recipe))
            with patch.object(queue, "revision", return_value="commit"):
                job = queue.experiment(root, "config.yaml")
                queue.verify_priority_inputs(job)
                (root / "source.ckpt").write_bytes(b"changed")
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    queue.verify_priority_inputs(job)

    def test_resume_order_from_checkpoint_and_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            priority = dict(
                repo=tmp, config="new.yaml", commit="a", config_sha256="new", exp_dir=str(root / "new")
            )
            old = dict(
                repo=tmp, config="old.yaml", commit="b", config_sha256="old", exp_dir=str(root / "old")
            )
            folder = Path(old["exp_dir"])
            (folder / "checkpoints").mkdir(parents=True)
            (root / "old.yaml").write_text("paths: {}")
            ckpt = str(folder / "checkpoints" / "epoch-boundary-epoch=03.ckpt")
            Path(ckpt).touch()
            meta = dict(resume_completed_epochs=3, resume_global_step=700, resume_at_epoch_boundary=True)
            (folder / "run.json").write_text(
                json.dumps(
                    dict(
                        status="training",
                        pid=982,
                        epoch=3,
                        code_commit="b",
                        config_sha256="old",
                        epoch_boundary_checkpoint=ckpt,
                        epoch_boundary_metadata=meta,
                        max_token_limit=100,
                        offline_native_definition={},
                    )
                )
            )
            events = []
            alive = True

            def stop(pid, sig):
                nonlocal alive
                self.assertEqual((pid, sig), (982, queue.signal.SIGTERM))
                events.append("pause")
                alive = False

            def start(job, log):
                snap = queue.read(root / "new" / "priority_queue.json")
                self.assertEqual(snap["boundary_step"], 700)
                events.append(job["config"])

            with (
                patch.object(queue, "verify_priority_inputs"),
                patch.object(queue, "trainer_is_alive", side_effect=lambda *args: alive),
                patch.object(queue, "old_boundary", return_value=meta),
                patch.object(queue.os, "kill", side_effect=stop),
                patch.object(queue, "select_phone69_resume_checkpoint", return_value=(ckpt, meta)),
                patch.object(queue, "run_or_attach", side_effect=start),
            ):
                queue.handoff(priority, old)
                queue.handoff(priority, old)
            self.assertEqual(events, ["pause", "new.yaml", "old.yaml"])
            self.assertEqual(queue.read(root / "new" / "priority_queue.json")["phase"], "complete")

    def test_missing_best_checkpoint_prevents_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            best = str(directory / "best.ckpt")
            state = {"status": "trained", "best_checkpoint": best}
            with self.assertRaises(RuntimeError):
                queue.verified_completed(state, directory)
            (directory / "best_checkpoint.txt").write_text(best + "\n")
            Path(best).touch()
            self.assertTrue(queue.verified_completed(state, directory))
