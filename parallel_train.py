"""Stage 3 (B1): synchronous data-parallel CPU training of the Stage 1 CNN.

Design
------
* Task division   : every process owns a full model replica and processes its own
                    contiguous slice of every global batch (global batch stays 128).
* Data partition  : all ranks draw the same seeded shuffle, so they agree on each
                    global batch; rank r loads/converts only its slice of it
                    (per-image conversion is part of the parallel work). Validation
                    images are split into static contiguous shards.
* Synchronisation : one all-reduce (SUM) of the flattened gradient per step and one
                    of 3 numbers per epoch, implemented with a shared-memory buffer
                    and two barriers (no network, works on Windows/Linux/macOS).
* Equivalence     : each rank backpropagates loss_sum / n_global, so the summed
                    gradient equals the gradient of the sequential mean loss over
                    the full 128-image batch. All ranks then take the identical Adam
                    step, so replicas never diverge.

baseline.py and benchmark.py are imported unchanged (release fingerprints stay valid).
"""
import gc
import json
import random
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Subset, TensorDataset

from baseline import SequentialCNN, prepare_mnist
from benchmark import tensor_hash, validate_trial

_POOL = {}


def make_datasets(train_size, cfg):
    """Return (train_dataset, validation_dataset); same split/subsets as Stage 1."""
    if cfg.get("synthetic"):  # code testing only, never for reported results
        gen = torch.Generator().manual_seed(cfg["seed"])
        total = train_size + cfg["validation_size"]
        x = torch.rand(total, 1, 28, 28, generator=gen)
        y = torch.randint(0, 10, (total,), generator=gen)
        return TensorDataset(x[:train_size], y[:train_size]), TensorDataset(x[train_size:], y[train_size:])
    key = cfg["data_dir"]
    if key not in _POOL:  # load MNIST once per process (untimed)
        data = prepare_mnist(data_dir=key, batch_size=cfg["batch_size"], train_size=None, seed=cfg["seed"])
        _POOL[key] = (data.train_loader.dataset, data.val_loader.dataset)
    pool, val = _POOL[key]
    return Subset(pool, range(train_size)), val


def fetch(dataset, indices):
    """Synchronous per-image fetch + collation (same work as the Stage 1 DataLoader)."""
    items = [dataset[i] for i in indices]
    x = torch.stack([item[0] for item in items])
    y = torch.tensor([int(item[1]) for item in items], dtype=torch.int64)
    return x, y


BARRIER_TIMEOUT_S = 1800


def buffer_width():
    """Floats per rank in the shared buffer: big enough for the flattened gradient."""
    return max(sum(p.numel() for p in SequentialCNN().parameters()), 3)


class SharedComm:
    """All-reduce / broadcast between processes through one shared float64 buffer.

    Each rank writes its row, a barrier makes all rows visible, every rank sums the
    rows in the same fixed order (so all ranks get bit-identical results), and a
    second barrier stops anyone overwriting the buffer too early.
    """

    def __init__(self, rank, world, shm_name=None, barrier=None):
        self.rank, self.world, self.barrier_obj, self.t = rank, world, barrier, 0.0
        self.shm = None
        if world > 1:
            self.shm = SharedMemory(name=shm_name)
            self.buf = np.ndarray((world, buffer_width()), dtype=np.float64, buffer=self.shm.buf)

    def barrier(self):
        if self.world > 1:
            self.barrier_obj.wait(BARRIER_TIMEOUT_S)

    def all_reduce(self, tensor, timed=True):
        """In-place SUM of a 1-D CPU tensor over all ranks."""
        if self.world == 1:
            return
        start = time.perf_counter()
        n = tensor.numel()
        self.buf[self.rank, :n] = tensor.numpy()
        self.barrier()
        tensor.copy_(torch.from_numpy(self.buf[:, :n].sum(axis=0)))
        self.barrier()
        if timed:
            self.t += time.perf_counter() - start

    def broadcast(self, tensor):
        """Copy rank 0's tensor to every rank."""
        if self.world == 1:
            return
        n = tensor.numel()
        if self.rank == 0:
            self.buf[0, :n] = tensor.reshape(-1).numpy()
        self.barrier()
        if self.rank != 0:
            tensor.copy_(torch.from_numpy(self.buf[0, :n].copy()).reshape(tensor.shape))
        self.barrier()

    def close(self):
        if self.shm is not None:
            self.buf = None
            self.shm.close()


def sync_gradients(params, net):
    """Sum gradients across ranks with a single all-reduce on one flat buffer."""
    if net.world == 1:
        return
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
    net.all_reduce(flat)
    offset = 0
    for p in params:
        count = p.numel()
        p.grad = flat[offset:offset + count].view_as(p)
        offset += count


def shard(n, rank, world):
    return n * rank // world, n * (rank + 1) // world


def finish(stats, net):
    net.all_reduce(stats)
    return {"loss": stats[0].item() / stats[2].item(), "accuracy": stats[1].item() / stats[2].item()}


def train_epoch(model, params, optimizer, dataset, gen, cfg, net):
    rank, world = net.rank, net.world
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    stats = torch.zeros(3, dtype=torch.float64)  # loss sum, correct, count (local)
    order = torch.randperm(len(dataset), generator=gen).tolist()  # identical on all ranks
    for start in range(0, len(order), cfg["batch_size"]):
        batch = order[start:start + cfg["batch_size"]]
        n = len(batch)
        lo, hi = shard(n, rank, world)
        optimizer.zero_grad(set_to_none=True)
        if hi > lo:
            x, y = fetch(dataset, batch[lo:hi])
            logits = model(x)
            loss = criterion(logits, y)
            (loss / n).backward()  # divide by GLOBAL batch size
            stats[0] += loss.item()
            stats[1] += (logits.argmax(dim=1) == y).sum().item()
            stats[2] += hi - lo
        sync_gradients(params, net)
        optimizer.step()
    return finish(stats, net)


def evaluate(model, dataset, cfg, net):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    stats = torch.zeros(3, dtype=torch.float64)
    lo, hi = shard(len(dataset), net.rank, net.world)
    with torch.no_grad():
        for start in range(lo, hi, cfg["batch_size"]):
            x, y = fetch(dataset, range(start, min(start + cfg["batch_size"], hi)))
            logits = model(x)
            stats[0] += criterion(logits, y).item()
            stats[1] += (logits.argmax(dim=1) == y).sum().item()
            stats[2] += y.size(0)
    return finish(stats, net)


def run_trial(train_size, cfg, net):
    # Loading, seeding, model/optimizer creation and GC are untimed (as in Stage 1).
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    train_ds, val_ds = make_datasets(train_size, cfg)
    model = SequentialCNN()
    params = list(model.parameters())
    for p in params:
        net.broadcast(p.data)  # guarantee identical replicas
    optimizer = torch.optim.Adam(params, lr=cfg["learning_rate"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    gc.collect()
    rows = []
    for epoch in range(1, cfg["epochs"] + 1):
        net.barrier()  # common start line, outside the timers
        net.t = 0.0
        w0, c0 = time.perf_counter(), time.process_time()
        train = train_epoch(model, params, optimizer, train_ds, gen, cfg, net)
        w1 = time.perf_counter()
        val = evaluate(model, val_ds, cfg, net)
        w2, c2 = time.perf_counter(), time.process_time()
        cpu = torch.tensor([c2 - c0], dtype=torch.float64)
        net.all_reduce(cpu, timed=False)  # total CPU seconds over all ranks (untimed)
        rows.append(dict(epoch=epoch, train_time_s=w1 - w0, val_time_s=w2 - w1,
                         cpu_time_s=cpu.item(), comm_time_s=net.t,
                         train_loss=train["loss"], train_accuracy=train["accuracy"],
                         val_loss=val["loss"], val_accuracy=val["accuracy"]))
    train_time = sum(r["train_time_s"] for r in rows)
    val_time = sum(r["val_time_s"] for r in rows)
    row = dict(train_size=train_size, epochs=cfg["epochs"], batch_size=cfg["batch_size"],
               train_time_s=train_time, val_time_s=val_time, total_time_s=train_time + val_time,
               cpu_time_s=sum(r["cpu_time_s"] for r in rows),
               comm_time_s=sum(r["comm_time_s"] for r in rows),
               final_train_acc=train["accuracy"], final_val_acc=val["accuracy"],
               final_train_loss=train["loss"], final_val_loss=val["loss"],
               model_sha256=tensor_hash(*model.state_dict().values()))
    validate_trial(row)
    return row, rows, model


def worker(rank, world, cfg, shm_name, barrier):
    """Entry point of one process (called by torch.multiprocessing.spawn)."""
    torch.set_num_threads(cfg.get("threads_per_proc", 1))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = True
    net = SharedComm(rank, world, shm_name, barrier)
    out = Path(cfg["out_dir"])
    records = []
    try:
        if not cfg.get("skip_warmup"):
            run_trial(cfg["warmup_train_size"], dict(cfg, epochs=cfg["warmup_epochs"]), net)
        for rep in range(1, cfg["repeats"] + 1):
            for size in cfg["train_sizes"]:
                row, epoch_rows, model = run_trial(size, cfg, net)
                if rank == 0:
                    records.append(dict(repeat=rep, size=size, trial=row, epochs=epoch_rows))
                    (out / "raw.json").write_text(json.dumps(records), encoding="utf-8")  # checkpoint
                    if cfg.get("dump_params"):
                        torch.save(model.state_dict(), out / "params.pt")
                    print(f"  p={world} repeat {rep} N={size:6,d} total={row['total_time_s']:.3f}s "
                          f"comm={row['comm_time_s']:.3f}s val acc={row['final_val_acc']:.2%}", flush=True)
    finally:
        net.close()
