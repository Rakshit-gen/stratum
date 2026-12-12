"""Exercise the streaming coordinator through the normal storage API."""

import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from stratum import Store


class Merge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "store"
        self.root.mkdir()
        self.s = Store(self.root)

    def begin(self, world, n, **extra):
        return self.s.begin(
            world, {"x": {"shape": [n], "dtype": "uint8"}, **extra}, 16, paged=True
        )

    def child(self, stmt, fault=""):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, resource; from stratum import Store; s=Store(sys.argv[1]); "
                + stmt,
                self.root,
            ],
            env=dict(os.environ, STRATUM_FAULT=fault),
            timeout=40,
            check=False,
        )
        self.assertEqual(proc.returncode, 77 if fault else 0)

    def check(self, e, x):
        self.s.verify(e)
        out = torch.empty_like(x)
        self.s.restore(e, [("x", 0, out)])
        self.assertTrue(torch.equal(x, out))

    def test_spill_restart(self):
        x = torch.arange(16, dtype=torch.uint8).repeat(8257)[:-3]
        e = self.begin(1, len(x))
        self.s.snapshot(e, 0, [("x", 0, x)]).prepared.result()
        for fault in ("merged_leaf", "level_spill"):
            self.child("s.commit(1)", fault)
            self.assertFalse(self.s.status()["retained"])
            self.s.gc()
            self.assertEqual(self.s.progress(e)["prepared"], [0])
        self.s.commit(e)
        self.check(e, x)
        dest = self.root.parent / "replica"
        dest.mkdir()
        self.s.replicate(e, dest)
        self.assertEqual(
            (self.root / "manifest-1").read_bytes(), (dest / "manifest-1").read_bytes()
        )

    def test_interleaved(self):
        x = torch.arange(16 * 301 + 7).to(torch.uint8)
        roots = []
        for world in (1, 6):
            e = self.begin(
                world,
                len(x),
                empty={"shape": [0], "dtype": "uint8"},
                y={"shape": [], "dtype": "uint8"},
            )
            for rank in reversed(range(world)):
                views = [
                    ("x", j, x[j : j + 16])
                    for j in reversed(range(0, len(x), 16))
                    if j // 16 % max(1, world - 1) == rank
                ]
                if rank == 0:
                    views.append(("y", 0, x[0]))
                self.s.snapshot(e, rank, views).prepared.result()
            self.s.commit(e, scrub=True)
            self.check(e, x)
            roots.append(self.s.status()["roots"][str(e)])
        self.assertEqual(*roots)

    def test_random_partition_roots(self):
        rng = random.Random(9876)
        sizes = [0, 1, 2, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025]
        sizes.extend(rng.randrange(10) for _ in range(22))
        tensors = {
            str(i): torch.arange(16 * n).to(torch.uint8) for i, n in enumerate(sizes)
        }
        schema = {
            key: {"dtype": "uint8", "shape": [len(x)]} for key, x in tensors.items()
        }
        roots = set()
        for world in (1, 2, 7, 13):
            e = self.s.begin(world, schema, 16, paged=True)
            ranks = [[] for _ in range(world)]
            for key, x in tensors.items():
                start = 0
                while start < len(x):
                    end = min(len(x), start + 16 * rng.randint(1, 22))
                    rng.choice(ranks).append((key, start, x[start:end]))
                    start = end
            for rank, views in enumerate(ranks):
                rng.shuffle(views)
                self.s.snapshot(e, rank, views).prepared.result()
            self.s.commit(e)
            self.s.gc()
            self.s.verify(e)
            roots.add(self.s.status()["roots"][str(e)])
        self.assertEqual(len(roots), 1)

    def test_protected_replay(self):
        # This fixture's digest was recorded with the materializing writer
        # in bbb3ebc. Interleave its blocks across ranks instead.
        x = torch.arange(256, dtype=torch.uint8).repeat_interleave(16).repeat(16)
        e = self.s.begin(
            5,
            {"x": {"shape": [len(x)], "dtype": "uint8"}},
            16,
            paged=True,
            stripe_width=8,
        )
        for rank in range(5):
            views = [
                ("x", j, x[j : j + 16])
                for j in reversed(range(rank * 16, len(x), 5 * 16))
            ]
            self.s.snapshot(e, rank, views).prepared.result()
        for point in ("parity_written", "protected_replay", "merged_leaf"):
            self.child("s.commit(1)", point)
            self.assertFalse(self.s.status()["retained"])
            self.s.gc()
            self.assertFalse(list(self.root.glob("pq1-*")))
        self.s.commit(e)
        self.assertEqual(
            self.s.status()["roots"]["1"],
            "6bf46f8e228629046c1f2a8792927f05d68a39d06ab645f6fb4d52492bbad7d0",
        )
        self.check(e, x)

    def test_bad_trailer(self):
        x = torch.arange(16 * 257).to(torch.uint8)
        e = self.begin(1, len(x))
        self.s.snapshot(e, 0, [("x", 0, x)]).prepared.result()
        path = next(self.root.glob("rank-*"))
        data = bytearray(path.read_bytes())
        self.assertEqual(data[:4], b"SFR1")
        data[-1] ^= 1
        path.write_bytes(data)
        orphan = self.root / ("0" * 64)
        orphan.touch()
        for op in (self.s.gc_plan, self.s.gc, lambda: self.s.commit(e)):
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                op()
            self.assertTrue(orphan.exists())
        self.assertFalse(self.s.status()["retained"])
        self.assertIn("0", self.s.progress(e)["damaged"])
        attempt = self.s.replace(e, 0, expected=0)
        self.s.gc()
        self.assertFalse(orphan.exists())
        self.s.snapshot(e, 0, [("x", 0, x)], attempt=attempt).prepared.result()
        self.s.commit(e)
        self.check(e, x)

    def test_interrupted_rank(self):
        e = self.begin(1, 16)
        self.child(
            'import torch; s.snapshot(1,0,[("x",0,torch.zeros(16,dtype=torch.uint8))]).prepared.result()',
            "before_receipt_digest",
        )
        self.assertFalse(list(self.root.glob("rank-*")))
        self.s.gc()
        self.s.snapshot(
            e, 0, [("x", 0, torch.zeros(16, dtype=torch.uint8))]
        ).prepared.result()
        self.s.commit(e)

    def test_late_overlap(self):
        x = torch.arange(16 * 260).to(torch.uint8)
        e = self.begin(2, len(x))
        self.s.snapshot(e, 0, [("x", 0, x[:-16])]).prepared.result()
        self.s.snapshot(e, 1, [("x", len(x) - 17, x[-16:])]).prepared.result()
        with self.assertRaises(RuntimeError):
            self.s.commit(e)
        self.assertFalse(self.s.status()["retained"])

    def test_low_fd_limit(self):
        x = torch.arange(48 * 16).to(torch.uint8)
        e = self.begin(48, len(x))
        for i, part in enumerate(x.split(16)):
            self.s.snapshot(e, i, [("x", i * 16, part)]).prepared.result()
        self.child(
            "resource.setrlimit(resource.RLIMIT_NOFILE,(32,resource.getrlimit(resource.RLIMIT_NOFILE)[1])); s.commit(1)"
        )
        self.check(e, x)

    def test_mixed_receipts(self):
        x = torch.arange(16, dtype=torch.uint8)
        e = self.begin(2, 16, y={"shape": [4, 4], "dtype": "uint8"})
        self.s.snapshot(e, 0, [("x", 0, x)]).prepared.result()
        self.s.snapshot(e, 1, [("y", (0, 0), x.view(4, 4))]).prepared.result()
        self.s.commit(e)
        self.check(e, x)
        out = torch.empty((4, 4), dtype=x.dtype)
        self.s.restore(e, [("y", (0, 0), out)])
        self.assertTrue(torch.equal(out.flatten(), x))


if __name__ == "__main__":
    unittest.main()
