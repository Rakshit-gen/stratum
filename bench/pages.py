"""Paired warm reads of identical payloads through two manifest formats."""

import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from stratum import Store


def measure(root, tensors, chunk):
    store = Store(root)
    schema = {k: {"shape": list(t.shape), "dtype": "uint8"} for k, t in tensors.items()}
    views = [(k, 0, t) for k, t in tensors.items()]
    formats = {}
    for fmt in ("flat", "paged"):
        epoch = store.begin(1, schema, chunk, paged=fmt == "paged")
        store.snapshot(epoch, 0, views).prepared.result()
        store.commit(epoch)
        store.verify(epoch)
        formats[fmt] = (epoch, (root / f"manifest-{epoch}").stat().st_size)
    last = views[-1]
    cases = {"tail_8B": [(last[0], last[2].numel() - 8, last[2][-8:])], "full": views}
    report = {}
    for case, requests in cases.items():
        dest = [(k, offset, torch.empty_like(ref)) for k, offset, ref in requests]
        samples = {fmt: [] for fmt in formats}
        counts = {}
        for i in range(12):
            for fmt in list(formats) if i % 2 else reversed(formats):
                epoch, size = formats[fmt]
                for _, _, v in dest:
                    v.zero_()
                start = time.perf_counter_ns()
                stats = store.restore(epoch, dest)
                ms = (time.perf_counter_ns() - start) / 1e6
                assert all(
                    torch.equal(v, ref)
                    for (_, _, v), (_, _, ref) in zip(dest, requests)
                )
                if i:
                    samples[fmt].append(ms)
                counts[fmt] = {
                    "manifest_size": size,
                    "manifest_read": stats.get("manifest_bytes", size),
                    "payload_read": stats["verified_bytes"],
                    "useful": stats["useful_bytes"],
                }
        report[case] = {
            fmt: {
                **counts[fmt],
                "median_ms": statistics.median(values),
                "samples_ms": values,
            }
            for fmt, values in samples.items()
        }
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(108)
    cases = {
        "repeated_8192": ({"x": torch.arange(16, dtype=torch.uint8).repeat(8192)}, 16),
        "unique_256": (
            {"x": torch.randint(256, (16 << 20,), dtype=torch.uint8)},
            64 << 10,
        ),
        "names_1024": (
            {
                f"p.{i:04d}": torch.randint(256, (64,), dtype=torch.uint8)
                for i in range(1024)
            },
            64,
        ),
    }
    results = {"torch": torch.__version__}
    for label, (tensors, chunk) in cases.items():
        with tempfile.TemporaryDirectory(dir=".") as directory:
            results[label] = measure(Path(directory), tensors, chunk)
    print(json.dumps(results, indent=2))
