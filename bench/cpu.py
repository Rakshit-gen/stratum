"""End-to-end durable publication and warm restore, two CPU ranks."""

import json
import os
import statistics
import tempfile
import time
import warnings
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from stratum import Store
from torch.distributed.tensor import DTensor, Shard

WORLD, LOCAL, REPEATS = 2, 2**21, 5
KEYS = ["weight", "exp_avg", "exp_avg_sq"]
SCHEMA = {k: {"dtype": "float32", "shape": [WORLD * LOCAL]} for k in KEYS}


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class DurableWriter(dcp.FileSystemWriter):
    def finish(self, *args, **kwargs):
        sync_dir(self.path)
        super().finish(*args, **kwargs)
        sync_dir(self.path)


def worker(rank, root, url):
    warnings.filterwarnings("error", message=".*fsync not supported.*")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=WORLD)
    mesh = dist.init_device_mesh("cpu", (WORLD,))
    samples = {"stratum": [], "dcp": []}
    for i in range(REPEATS + 1):
        torch.manual_seed(i * WORLD + rank)
        source = {k: torch.randn(LOCAL) for k in KEYS}
        for engine in list(samples) if i % 2 else list(reversed(samples)):
            path = root / f"{engine}-{i}"
            dest = {k: torch.empty_like(v) for k, v in source.items()}
            if rank == 0:
                path.mkdir()
                sync_dir(root)

            def dtensors(items):
                return {
                    k: DTensor.from_local(v, mesh, [Shard(0)]) for k, v in items.items()
                }

            def views(items):
                return [(k, rank * LOCAL, v) for k, v in items.items()]

            if engine == "dcp":
                src, dst = dtensors(source), dtensors(dest)
            else:
                src, dst = views(source), views(dest)
                store = Store(path)
            dist.barrier()
            start = time.perf_counter()
            if engine == "dcp":
                dcp.save(src, storage_writer=DurableWriter(path, sync_files=True))
            else:
                if rank == 0:
                    assert store.begin(WORLD, SCHEMA) == 1
                dist.barrier()
                store.snapshot(1, rank, src).prepared.result()
                dist.barrier()
                if rank == 0:
                    store.commit(1)
            dist.barrier()
            saved = time.perf_counter()
            if engine == "dcp":
                dcp.load(dst, storage_reader=dcp.FileSystemReader(path))
            else:
                store.restore(1, dst)
            dist.barrier()
            loaded = time.perf_counter()
            elapsed = (
                torch.tensor([saved - start, loaded - saved], dtype=torch.float64)
                * 1000
            )
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            assert all(torch.equal(dest[k], source[k]) for k in KEYS)
            if i:
                samples[engine].append(elapsed.tolist())
    if rank == 0:
        print(
            json.dumps(
                {
                    "torch": torch.__version__,
                    "ranks": WORLD,
                    "bytes": LOCAL * 12 * WORLD,
                    "samples_ms": samples,
                    "median_ms": {
                        k: list(map(statistics.median, zip(*v)))
                        for k, v in samples.items()
                    },
                }
            )
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        root = Path(tmp).resolve()
        mp.spawn(worker, (root, (root / "init").as_uri()), nprocs=WORLD)
