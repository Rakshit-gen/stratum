"""Measure each coordinator operation in a fresh Python process without torch."""

import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from stratum import Store


def measure(op, path):
    s = Store(path)
    t = time.perf_counter_ns()
    if op == "commit":
        s.commit(1)
    else:
        s.gc_plan()
    elapsed = (time.perf_counter_ns() - t) / 1e6
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps([elapsed, peak if sys.platform == "darwin" else peak * 1024]))


def prepare(path, blocks):
    import torch

    torch.set_num_threads(1)
    s = Store(path)
    epoch = s.begin(
        4, {"x": {"dtype": "uint8", "shape": [blocks * 16]}}, 16, paged=True
    )
    data = torch.arange(16, dtype=torch.uint8).repeat(blocks // 4)
    for r in reversed(range(4)):
        s.snapshot(epoch, r, [("x", r * data.numel(), data)]).prepared.result()


def child(*args):
    return subprocess.check_output(
        [sys.executable, __file__, *map(str, args)], text=True
    )


def bench():
    results = {}
    for blocks in [4096, 65536]:
        samples = {"commit": [], "gc-plan": []}
        with tempfile.TemporaryDirectory(dir=".") as path:
            child("prepare", path, blocks)
            store = Store(path)
            receipts = sum(f.stat().st_size for f in Path(path).glob("rank-*"))
            # Replay the same prepared fixture for each trial in fresh stores.
            roots = set()
            for i in range(3):
                with tempfile.TemporaryDirectory(dir=".") as trial:
                    for f in Path(path).iterdir():
                        os.link(f, Path(trial) / f.name)
                    for op, items in samples.items():
                        items.append(json.loads(child(op, trial)))
                    checked = Store(trial)
                    checked.verify(1)
                    root = checked.status()["roots"]["1"]
                    roots.add(root)
            assert len(roots) == 1
            assert store.progress(1)["prepared"] == list(range(4))
        results[blocks] = {
            "receipt_bytes": receipts,
            "root": root,
            "samples": samples,
            "median": {
                k: list(map(statistics.median, zip(*v))) for k, v in samples.items()
            },
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        bench()
    elif sys.argv[1] == "prepare":
        prepare(sys.argv[2], int(sys.argv[3]))
    else:
        measure(*sys.argv[1:])
