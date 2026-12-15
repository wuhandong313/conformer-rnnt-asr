"""Local coverage for a non-preemptive Phone69 handoff."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.server import queue_phone69_after as queue


class QueueAfterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.directory = root / "previous"
        self.directory.mkdir()
        self.previous = dict(exp_dir=str(self.directory), config_sha256="cfg", commit="new")
        self.job = dict(exp_dir=str(root / "next"))
        self.lock = root / "lock"
        self.state = dict(pid=42, status="training", config_sha256="cfg", started_at="a", code_commit="old")
        self.write()
        self.record = root / "next" / "queue_state.json"

    def write(self):
        (self.directory / "run.json").write_text(json.dumps(self.state))

    def finish(self, *_):
        self.assertEqual(queue.read(self.record)["phase"], "waiting")
        best = self.directory / "best.ckpt"
        best.touch()
        (self.directory / "best_checkpoint.txt").write_text(str(best))
        self.state.update(status="trained", best_checkpoint=str(best))
        self.write()

    def enqueue(self):
        queue.queue_after(self.job, self.previous, 42, self.lock)

    def test_launch_only_after_success_once(self):
        with (patch.object(queue, "trainer_is_alive", side_effect=[True, True, False, False]),
              patch.object(queue.time, "sleep", side_effect=self.finish),
              patch.object(queue, "run_or_attach") as start):
            self.enqueue()
            self.assertEqual(queue.read(self.record)["phase"], "complete")
            self.assertEqual(queue.read(self.record)["predecessor"]["commit"], "old")
            with self.assertRaises(FileExistsError):
                self.enqueue()
            start.assert_called_once_with(self.job, "training.log")

    def test_unverified_exit_never_launches(self):
        with (patch.object(queue, "trainer_is_alive", side_effect=[True, False]),
              patch.object(queue, "run_or_attach") as start):
            with self.assertRaisesRegex(RuntimeError, "without successful completion"):
                self.enqueue()
            start.assert_not_called()
            self.assertEqual(queue.read(self.record)["phase"], "error")

    def test_replaced_run_never_launches(self):
        def replace(_):
            self.finish()
            self.state["started_at"] = "b"
            self.write()

        with (patch.object(queue, "trainer_is_alive", side_effect=[True, True, False]),
              patch.object(queue.time, "sleep", side_effect=replace),
              patch.object(queue, "run_or_attach") as start):
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                self.enqueue()
            start.assert_not_called()

    def test_mismatched_pid_never_reserves(self):
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            queue.queue_after(self.job, self.previous, 99, self.lock)
        self.assertFalse(self.record.parent.exists())
