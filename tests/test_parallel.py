"""B2 regression checks, including real spawned processes and shared memory."""
import benchmark as seq  # thread controls before torch
import json
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

from correctness import compare, reference_run
from parallel_benchmark import main, run_one, run_workers
from baseline import SequentialCNN
from parallel_train import SharedComm, assert_replicas, buffer_width, index_loader, shard


def communication_probe(rank, world, name, barrier, directory, mode):
    net = SharedComm(rank, world, name, barrier, timeout=2)
    try:
        if mode == "divergence":
            torch.manual_seed(42)
            model = SequentialCNN()
            if rank == 1:
                with torch.no_grad():
                    next(model.parameters()).add_(1)
            try:
                assert_replicas(model, net)
            except RuntimeError:
                Path(directory, f"rank{rank}.json").write_text(json.dumps({"diverged": True}))
                return
            raise AssertionError("Divergent replica was accepted")
        if mode == "abort":
            net.barrier()
            if rank == 1:
                barrier.abort()
            try:
                net.barrier()
            except RuntimeError:
                Path(directory, f"rank{rank}.json").write_text(json.dumps({"aborted": True}))
                return
            raise AssertionError("Broken barrier was silently accepted")
        if mode == "timeout":
            if rank == 1:
                time.sleep(0.3)
                return
            net.timeout = 0.05
            try:
                net.barrier()
            except RuntimeError:
                Path(directory, "timeout.json").write_text("true")
                return
            raise AssertionError("Barrier timeout was silently accepted")
        for step in range(40):
            # Uneven arrival times and alternating lengths expose reuse races.
            time.sleep(((rank + step) % world) * 0.001)
            n = step % 31 + 1
            values = torch.full((n,), rank + step / 4, dtype=torch.float64)
            net.all_reduce(values)
            expected = world * (world - 1) / 2 + world * step / 4
            torch.testing.assert_close(values, torch.full_like(values, expected), rtol=0, atol=0)
            values = torch.full((n,), float(step if rank == 0 else -1))
            net.broadcast(values)
            torch.testing.assert_close(values, torch.full_like(values, step), rtol=0, atol=0)
        Path(directory, f"rank{rank}.json").write_text(json.dumps({"cycles": 40}))
    except BaseException:
        barrier.abort()
        raise
    finally:
        net.close()


class ParallelCorrectnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seq.configure_runtime()

    def test_cli_rejects_invalid_counts_and_diagnostic_benchmarks(self):
        for arguments in (("--check", "--procs", "0"), ("--check", "--procs", "2", "2"),
                          ("--member", "1", "--synthetic"), ("--member", "1", "--diagnostic-only")):
            with self.subTest(arguments=arguments), patch("sys.argv", ["parallel_benchmark.py", *arguments]):
                with patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    def test_intraop_metadata_records_applied_threads_and_smoke_is_ineligible(self):
        # Exercise stateful runtime setup and output; replace expensive training only.
        cfg = dict(seq.CONFIG, train_sizes=[17], epochs=1, repeats=2)
        row = dict(train_size=17, epochs=1, batch_size=128, train_time_s=1.0,
                   val_time_s=1.0, total_time_s=2.0, cpu_time_s=2.0,
                   final_train_loss=1.0, final_val_loss=1.0, final_train_acc=0.5,
                   final_val_acc=0.5, model_sha256="same")
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(member=1, location="local", notes="unit test", mode="smoke",
                                   data_dir=Path("unused"), output_dir=Path(directory))
            try:
                with patch("benchmark.dataset_checks", return_value={"verified": True}), \
                     patch("benchmark.run_trial", return_value=(row, [{"epoch": 1}])):
                    output = run_one("intraop", 2, cfg, args)
                info = json.loads((output / "environment.json").read_text())
                checks = json.loads((output / "checks.json").read_text())
                self.assertEqual(info["system"]["torch_threads"], 2)
                self.assertEqual(info["worker_intraop_threads"], 2)
                self.assertEqual(info["system"]["torch_interop_threads"], 1)
                self.assertTrue(checks["completed"])
                self.assertFalse(checks["eligible_for_team_comparison"])
            finally:
                torch.set_num_threads(1)

    def test_worker_failure_propagates_and_parent_unlinks_memory(self):
        cfg = dict(seq.CONFIG, synthetic=True, train_sizes=[0], validation_size=5,
                   epochs=1, repeats=1, skip_warmup=True, barrier_timeout_s=2)
        allocated = []

        def allocate(**kwargs):
            memory = SharedMemory(**kwargs)
            allocated.append(memory.name)
            return memory

        with tempfile.TemporaryDirectory() as directory:
            with patch("parallel_benchmark.SharedMemory", side_effect=allocate):
                with self.assertRaises(mp.ProcessRaisedException):
                    run_workers(2, cfg, Path(directory))
        self.assertEqual(len(allocated), 1)
        with self.assertRaises(FileNotFoundError):
            SharedMemory(name=allocated[0])

    def test_index_batches_match_baseline_across_epochs_and_seeds(self):
        for seed in (7, 42):
            for n, batch in ((17, 8), (16, 8), (3, 8)):
                cfg = dict(seed=seed, batch_size=batch)
                expected = DataLoader(range(n), batch_size=batch, shuffle=True,
                                      generator=torch.Generator().manual_seed(seed))
                actual = index_loader(range(n), cfg)
                for _ in range(3):
                    self.assertEqual([x.tolist() for x in expected], [x.tolist() for x in actual])

    def test_shards_cover_each_sample_once_including_empty_ranks(self):
        for n in (1, 3, 8, 17, 128):
            for p in (1, 2, 3, 4, 8):
                parts = [list(range(*shard(n, rank, p))) for rank in range(p)]
                self.assertEqual([i for part in parts for i in part], list(range(n)))
                self.assertLessEqual(max(map(len, parts)) - min(map(len, parts)), 1)

    def test_buffer_capacity_does_not_change_initial_weights(self):
        torch.manual_seed(42)
        state = torch.get_rng_state().clone()
        self.assertGreater(buffer_width(), 32)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_comparator_rejects_corruption_even_when_accuracy_matches(self):
        reference = [dict(indices=[0, 1], gradients=torch.ones(4), parameters=torch.ones(4))]
        metrics = [dict(train_loss=1.0, val_loss=1.0, train_accuracy=0.5, val_accuracy=0.5)]
        self.assertTrue(compare(reference, reference, metrics, metrics)["passed"])
        for key in ("gradients", "parameters"):
            for bad in (torch.zeros(4), torch.full((4,), float("nan")), torch.ones(3)):
                observed = [dict(reference[0], **{key: bad})]
                self.assertFalse(compare(reference, observed, metrics, metrics)["passed"])
        self.assertFalse(compare(reference, [dict(reference[0], indices=[1, 0])], metrics, metrics)["passed"])
        self.assertFalse(compare(reference, [], metrics, metrics)["passed"])
        self.assertFalse(compare(reference, reference, metrics, [dict(metrics[0], val_loss=2)])["passed"])

    def probe(self, mode, world=3):
        with tempfile.TemporaryDirectory() as directory:
            shm = SharedMemory(create=True, size=world * buffer_width() * 8)
            try:
                barrier = mp.get_context("spawn").Barrier(world)
                mp.spawn(communication_probe, args=(world, shm.name, barrier, directory, mode),
                         nprocs=world, join=True)
                return {p.name: json.loads(p.read_text()) for p in Path(directory).glob("*.json")}
            finally:
                shm.close()
                shm.unlink()

    def test_shared_buffer_reuse_under_uneven_arrivals(self):
        results = self.probe("stress")
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r["cycles"] == 40 for r in results.values()))

    def test_divergent_replica_is_rejected_on_every_rank(self):
        results = self.probe("divergence")
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r["diverged"] for r in results.values()))

    def test_aborted_worker_wakes_all_peers(self):
        results = self.probe("abort")
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r["aborted"] for r in results.values()))

    def test_missing_peer_times_out(self):
        self.assertTrue(self.probe("timeout", world=2)["timeout.json"])

    def test_training_matches_sequential_with_uneven_batches_and_empty_ranks(self):
        cfg = dict(seq.CONFIG, synthetic=True, train_sizes=[17], validation_size=5,
                   batch_size=8, seed=7, epochs=2, repeats=2, skip_warmup=True,
                   audit_steps=True, barrier_timeout_s=10)
        reference, epochs = reference_run(cfg)
        for world in (1, 2, 4):
            with self.subTest(world=world), tempfile.TemporaryDirectory() as directory:
                records = run_workers(world, cfg, Path(directory))
                audit = torch.load(Path(directory) / "audit.pt", weights_only=True)
                comparison = compare(reference, audit, epochs, records[-1]["epochs"])
                self.assertTrue(comparison["passed"], comparison)
                self.assertEqual(records[0]["trial"]["model_sha256"], records[1]["trial"]["model_sha256"])
                for epoch in records[-1]["epochs"]:
                    self.assertGreater(epoch["cpu_time_s"], 0)
