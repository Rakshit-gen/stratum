"""Read a narrow window of a deduplicated logical tensor in a fresh store."""

import json
import resource
import sys
import tempfile
from pathlib import Path

import torch
from stratum import Store


def high_water_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def measure():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    block = 4 << 20
    size = 1 << 30
    patterns = [torch.randint(256, (block,), dtype=torch.uint8) for _ in range(2)]
    target = torch.empty(8192, dtype=torch.uint8)
    start = size // 2 - target.numel() // 2
    with tempfile.TemporaryDirectory(dir=".") as root:
        store = Store(root)
        schema = {"x": {"shape": [size], "dtype": "uint8"}}
        epoch = store.begin(1, schema, chunk=block)
        # Reuse immutable source storage. All logical bytes are still copied,
        # hashed and passed to the writer, including deduplication hits.
        runs = [("x", i * block, patterns[i % 2]) for i in range(size // block)]
        before = high_water_bytes()
        store.snapshot(epoch, 0, runs).prepared.result()
        store.commit(epoch)
        stats = store.restore(epoch, [("x", start, target)])
        peak = high_water_bytes()
        assert torch.equal(target[:4096], patterns[1][-4096:])
        assert torch.equal(target[4096:], patterns[0][:4096])
        assert stats["reads"] == 2
        objects = list(Path(root).glob("?" * 64))
        assert len(objects) == 2
        return {
            "logical_bytes": size,
            "unique_payload_bytes": sum(f.stat().st_size for f in objects),
            "manifest_bytes": (Path(root) / "manifest-1").stat().st_size,
            "rss_high_water_before": before,
            "rss_high_water_after": peak,
            "read": stats,
        }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
