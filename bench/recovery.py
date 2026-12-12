"""Cost of local parity, two erasures and repair. CPU only, one process."""

import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from stratum import Store

MIB = 1 << 20
SIZE = 32 * MIB
WIDTH = 8


def elapsed(start):
    return (time.perf_counter_ns() - start) / 1e6


def trial(x, dest, width):
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        store = Store(tmp)
        start = time.perf_counter_ns()
        epoch = store.begin(
            1, {"x": {"shape": [SIZE], "dtype": "uint8"}}, MIB, stripe_width=width
        )
        store.snapshot(epoch, 0, [("x", 0, x)]).prepared.result()
        store.commit(epoch)
        result = {"save": elapsed(start)}

        def restore(phase):
            dest.zero_()
            start = time.perf_counter_ns()
            stats = store.restore(epoch, [("x", 0, dest)])
            result[phase] = elapsed(start)
            assert torch.equal(x, dest)
            return stats

        restore("healthy")
        if width:
            # Corrupt the first two members of the first stripe. The fixture
            # tags every 1 MiB input block with its ordinal in the first byte.
            for path in Path(tmp).glob("?" * 64):
                with path.open("rb") as stream:
                    ordinal = stream.read(1)[0]
                if ordinal in (0, 1):
                    path.unlink()
            stats = restore("degraded")
            assert stats["reconstructed"] == 2
            assert stats["reads"] == 30 + WIDTH
            start = time.perf_counter_ns()
            count = store.repair(epoch)
            result["repair"] = elapsed(start)
            assert count == 2
            report = store.audit(epoch)
            assert not report["damaged"] and report["parity_bytes"] == 8 * MIB
        return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    samples = {"plain": [], "pq": []}
    for i in range(6):
        torch.manual_seed(311 + i)
        x = torch.randint(256, (SIZE,), dtype=torch.uint8)
        x[::MIB] = torch.arange(32, dtype=torch.uint8)
        dest = torch.empty_like(x)
        for mode in list(samples) if i % 2 else list(reversed(samples)):
            sample = trial(x, dest, WIDTH if mode == "pq" else None)
            if i:
                samples[mode].append(sample)
    medians = {
        mode: {k: statistics.median(s[k] for s in group) for k in group[0]}
        for mode, group in samples.items()
    }
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "bytes": SIZE,
                "chunk": MIB,
                "width": WIDTH,
                "median_ms": medians,
                "samples_ms": samples,
            },
            indent=2,
        )
    )
