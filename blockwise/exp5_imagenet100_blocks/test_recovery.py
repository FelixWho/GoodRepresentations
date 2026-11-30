import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from blockwise.exp3_imagenet100.run import epoch_history, write_json
from blockwise.exp5_imagenet100_blocks.run import config, result_row


class EpochLogRecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.log = self.folder / "epochs.json"
        self.metadata = {"config": asdict(config(4)), "commit": "training-revision"}
        self.history = [{"epoch": i, "alignment": 1 / i} for i in range(1, 101)]
        self.saved = {"metadata": self.metadata, "epochs": self.history}

    def test_resume_repairs_stale_log_and_preserves_current_log_timing(self):
        write_json(self.log, self.history[:-1])
        epoch_history(self.folder, self.metadata, self.saved)
        self.assertEqual(json.loads(self.log.read_text()), self.history)
        logged = json.loads(self.log.read_text())
        logged[-1]["wall_seconds"] = 12.5
        write_json(self.log, logged)
        self.assertEqual(epoch_history(self.folder, self.metadata, self.saved), logged)

    def test_completed_report_recovers_missing_log(self):
        write_json(self.folder / "config.json", self.metadata)
        write_json(self.folder / "metrics.json", dict(linear_top1_pct=50, knn20_pct=49,
                   training_hours=3, seconds_per_step=0.1, peak_memory_gib=4))
        torch.save(self.saved, self.folder / "checkpoint.pt")
        row = result_row(4, self.folder)
        self.assertEqual(row["final_epoch_alignment"], self.history[-1]["alignment"])
        self.assertEqual(json.loads(self.log.read_text()), self.history)

    def test_repair_rejects_mismatched_checkpoint(self):
        write_json(self.log, self.history[:-1])
        torch.save(self.saved, self.folder / "checkpoint.pt")
        with self.assertRaisesRegex(ValueError, "configuration or source differs"):
            epoch_history(self.folder, dict(self.metadata, commit="other-revision"))
        self.assertEqual(json.loads(self.log.read_text()), self.history[:-1])
