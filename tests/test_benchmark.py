"""Contract checks for the standardized sequential benchmark."""
import json
import tempfile
import unittest
from pathlib import Path

import benchmark


class BenchmarkContractTests(unittest.TestCase):
    def test_only_local_full_valid_runs_qualify_for_required_team_results(self):
        # Catches VM/cloud diagnostics accidentally qualifying as local submissions.
        self.assertTrue(benchmark.comparison_eligible("full", "local", True))
        for mode, location, valid in [("full", "cloud", True), ("full", "vm", True),
                                      ("smoke", "local", True), ("full", "local", False)]:
            self.assertFalse(benchmark.comparison_eligible(mode, location, valid))

    def test_summary_uses_sample_std_and_epoch_sample_count(self):
        # Catches population std, per-epoch averaging, and wrong throughput units.
        rows = [dict(machine="member06", cpu_model="test", logical_cores=12,
                     train_size=1000, epochs=10, total_time_s=t,
                     train_time_s=tr, val_time_s=2.0, cpu_time_s=t,
                     final_val_acc=0.9, final_train_acc=0.95,
                     final_val_loss=0.3, final_train_loss=0.2,
                     model_sha256="same") for t, tr in [(4.0, 2.0), (6.0, 4.0)]]
        row = benchmark.summarize(rows)[0]
        self.assertEqual(row["mean_total_s"], 5.0)
        self.assertAlmostEqual(row["std_total_s"], 2 ** 0.5)
        self.assertAlmostEqual(row["train_samples_per_s"], 10000 / 3)
        self.assertTrue(row["workload_identical"])
        rows[1]["model_sha256"] = "different"
        self.assertFalse(benchmark.summarize(rows)[0]["workload_identical"])

    def test_release_rejects_modified_code(self):
        # Catches release verification that trusts a filename/version alone.
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "code.py").write_text("original", encoding="utf-8")
            digest = hashlib.sha256(b"original").hexdigest()
            (root / "release_manifest.json").write_text(
                json.dumps({"files": {"code.py": digest}}), encoding="utf-8")
            benchmark.verify_release(root)
            (root / "code.py").write_text("edited", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "code.py"):
                benchmark.verify_release(root)

    def test_environment_rejects_different_runtime(self):
        # Catches silently accepting an incompatible training environment.
        required = {"python": "3.11.16", "torch": "2.8.0", "torchvision": "0.23.0",
                    "numpy": "1.26.4", "psutil": "7.0.0", "pillow": "11.3.0"}
        actual = dict(required, torch="2.8.0+cpu", torchvision="0.23.0+cpu")
        benchmark.validate_versions(actual, required)
        actual["torch"] = "2.9.0+cpu"
        with self.assertRaisesRegex(RuntimeError, "torch"):
            benchmark.validate_versions(actual, required)

    def test_nonfinite_metrics_are_rejected(self):
        # Catches a divergent model being submitted as a valid timing run.
        row = dict(final_train_loss=0.2, final_val_loss=0.3,
                   final_train_acc=0.8, final_val_acc=0.7,
                   train_time_s=1.0, val_time_s=1.0, total_time_s=2.0,
                   cpu_time_s=2.0)
        benchmark.validate_trial(row)
        for key, value in [("final_val_loss", float("nan")),
                           ("final_train_acc", 1.1), ("train_time_s", -1.0)]:
            bad = dict(row, **{key: value})
            with self.assertRaises(RuntimeError):
                benchmark.validate_trial(bad)

    def test_fresh_trials_replay_training_without_carrying_warmup_weights(self):
        # Catches model/optimizer reuse or failure to reset the shuffle generator.
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from baseline import MNISTData
        from unittest.mock import patch
        benchmark.configure_runtime()
        images = torch.arange(32 * 28 * 28, dtype=torch.float32).reshape(32, 1, 28, 28)
        images = (images % 256) / 255
        labels = torch.arange(32) % 10
        dataset = TensorDataset(images, labels)

        def prepare(**kwargs):
            train = DataLoader(dataset, batch_size=16, shuffle=True,
                               generator=torch.Generator().manual_seed(kwargs["seed"]))
            val = DataLoader(dataset, batch_size=16, shuffle=False)
            return MNISTData(train, val, val, 32, 32, 32)

        config = dict(seed=42, batch_size=16, epochs=2, learning_rate=0.001)
        # Only disk/data access is replaced; real model, Adam and timers run.
        with patch("benchmark.prepare_mnist", side_effect=prepare):
            first, epochs = benchmark.run_trial(32, config, Path("unused"))
            benchmark.run_trial(32, dict(config, epochs=1), Path("unused"))
            second, _ = benchmark.run_trial(32, config, Path("unused"))
        self.assertEqual(len(epochs), 2)
        self.assertEqual(first["model_sha256"], second["model_sha256"])
        self.assertEqual(first["final_val_loss"], second["final_val_loss"])
        self.assertAlmostEqual(first["total_time_s"],
                               first["train_time_s"] + first["val_time_s"])
        self.assertGreater(first["train_time_s"], 0)


if __name__ == "__main__":
    unittest.main()
