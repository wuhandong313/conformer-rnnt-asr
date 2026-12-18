"""Local checks for the read-only training view."""

import gzip
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from scripts.monitor.collect import Run, TRAINING, VALIDATION, recent_speed, validation_summary
from scripts.monitor.serve import DashboardServer, RemoteFeed


class MonitorTests(unittest.TestCase):
    def test_bridge_keeps_last_sample_and_age_across_outages(self):
        with patch("scripts.monitor.serve.tls_context"), patch("scripts.monitor.serve.time.monotonic") as clock:
            reader = RemoteFeed("127.0.0.1", 48876, Path("."))
            reader.reader = MagicMock()
            conn = MagicMock()
            response = conn.getresponse.return_value
            response.status = 200
            response.getheader.return_value = "gzip"
            response.read.return_value = gzip.compress(b'{"snapshot":null,"age":null}')
            self.assertFalse(reader.fetch(conn))
            clock.return_value = 100
            response.read.return_value = gzip.compress(b'{"snapshot":{"runs":[{"step":5}]},"age":2.5}')
            self.assertTrue(reader.fetch(conn))
            response.status = 503
            with self.assertRaises(ValueError):
                reader.fetch(conn)
            clock.return_value = 136
            self.assertEqual(reader.read(), dict(snapshot=dict(runs=[dict(step=5)]), age=38.5))
            response.status = 200
            response.read.return_value = gzip.compress(b'{"snapshot":{"runs":[{"step":6}]},"age":1.5}')
            self.assertTrue(reader.fetch(conn))
            self.assertEqual(reader.read()["age"], 1.5)

    def test_recent_rate_and_early_stopping(self):
        self.assertEqual(recent_speed([(1, 12, 5), (5, 96, 3), (105, 146, 2)]), 2)
        self.assertIsNone(recent_speed([]))
        self.assertIsNone(recent_speed([(5, 94, 3), (105, 160, 2)]))
        self.assertEqual(validation_summary([(20, 12), (30, 11.95)], .1), ((30, 11.95), 1))
        self.assertEqual(validation_summary([(20, 12), (30, 11.95), (40, 11.88)], .1)[1], 0)

    def test_clean_pair_metadata(self):
        for model, width in (("projected_gate7", 128), ("stride4", 168)):
            config, = Path("configs").glob(f"server_word_460h_{model}_*_l8_d{width}_ctc_bf16_f192k_t10k_s42_e80.yaml")
            run = Run(model, config)
            self.assertEqual(run.recipe, dict(
                layers=8, width=width, position="rope_mel", epochs=80,
                train=["train-clean-100", "train-clean-360"], val=["dev-clean"],
            ))
            self.assertFalse(run.early)

    def test_real_events_incremental_and_ragged_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "run.yaml"
            cfg.write_text(yaml.safe_dump(dict(paths=dict(exp_dir=tmp), training=dict(
                early_stopping=dict(patience=18, min_delta=.1)))))
            (root / "train.pid").write_text("99999999")
            (root / "train.log").write_text("Epoch 0:  3%| | 50/1815 [x]\rEpoch 1:  4%| | 75/1815 [y]\r")
            writer = EventFileWriter(str(root / "lightning_logs/version_1"))
            run = Run("s4", cfg)
            for idx in (500, 1000):
                for tag in (TRAINING, VALIDATION):
                    item = Summary.Value(tag=tag, simple_value=1000 / idx)
                    writer.add_event(Event(step=idx - 1, wall_time=100.0 + idx, summary=Summary(value=[item])))
                writer.flush()
                result = run.snapshot()
                self.assertEqual(result["state"], "stopped")
                self.assertEqual(result["step"], 1890)
                self.assertEqual(result["best"][0], idx)
                self.assertEqual(len(result["val"]), idx // 500)
            writer.close()
            self.assertEqual(run.snapshot()["val"], [[500, 2.0], [1000, 1.0]])

    def test_only_explicit_local_routes(self):
        with patch("scripts.monitor.serve.Feed") as source:
            source.read.return_value = dict(snapshot=None, age=None)
            with DashboardServer(("127.0.0.1", 0), source) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    for path, code in [("/", 200), ("/api/status", 200), ("/identity.key", 404)]:
                        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                        conn.request("GET", path)
                        response = conn.getresponse()
                        self.assertEqual(response.status, code)
                        body = response.read()
                        if path == "/api/status":
                            self.assertIsNone(json.loads(body)["snapshot"])
                        conn.close()
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                    conn.request("GET", "/api/status", headers={"Host": "foreign.example"})
                    self.assertEqual(conn.getresponse().status, 403)
                    conn.close()
                finally:
                    server.shutdown()
                    thread.join(3)
