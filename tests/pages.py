"""Check the paged reader against dense tensors and deliberately broken files."""

import itertools
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from stratum import Store


class Pages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "store"
        self.root.mkdir()
        self.store = Store(self.root)

    def write(self, x, *, width=None, paged=True, commit=True):
        schema = {"x": {"shape": list(x.shape), "dtype": "uint8"}}
        e = self.store.begin(1, schema, 16, paged=paged, stripe_width=width)
        self.store.snapshot(e, 0, [("x", 0, x)]).prepared.result()
        if commit:
            self.store.commit(e)
        return e

    def test_multi_level_ranges(self):
        # More than 32*32 blocks with an irregular tail.
        x = torch.arange(16 * 2089 + 7, dtype=torch.int64).to(torch.uint8)
        e = self.write(x, paged=None)
        self.assertEqual(self.store.status()["paged"], [e])
        rng = random.Random(42)
        bounds = [0, 1, 15, 16, 511, 512, 513, 16383, 16384, len(x) - 3, len(x)]
        for lo, hi in [(a, b) for a, b in itertools.pairwise(bounds)] + [
            tuple(sorted(rng.sample(range(len(x)), 2))) for _ in range(40)
        ]:
            out = torch.empty(hi - lo, dtype=x.dtype)
            self.store.restore(e, [("x", lo, out)])
            self.assertTrue(torch.equal(x[lo:hi], out))
        self.store.verify(e)

    def test_name_directory_and_empty(self):
        x = torch.arange(16, dtype=torch.uint8)
        names = [f"layer.{i:04d}.μ" for i in range(1030)]
        schema = {k: {"shape": [16], "dtype": "uint8"} for k in names}
        schema["empty"] = {"shape": [5, 0], "dtype": "uint8"}
        e = self.store.begin(1, schema, 16)
        self.store.snapshot(
            e, 0, [(k, 0, x + i % 7) for i, k in enumerate(names)]
        ).prepared.result()
        out = torch.empty_like(x)
        self.store.commit(e)
        stats = self.store.restore(
            e,
            [(names[-1], 0, out), ("empty", (0, 0), torch.empty(5, 0, dtype=x.dtype))],
        )
        self.assertTrue(torch.equal(out, x + 1029 % 7))
        self.assertLess(
            stats["manifest_bytes"], (self.root / "manifest-1").stat().st_size // 8
        )
        self.assertEqual(self.store.inspect(e), schema)
        with self.assertRaisesRegex(RuntimeError, "unknown tensor"):
            self.store.restore(e, [("layer.0001.λ", 0, out)])

    def test_packed_columns_to_rows(self):
        x = torch.arange(103 * 37).reshape(103, 37).to(torch.uint8)
        schema = {"x": {"shape": list(x.shape), "dtype": "uint8"}}
        e = self.store.begin(3, schema, 16, paged=True)
        for rank in [2, 0, 1]:
            lo, hi = rank * 37 // 3, (rank + 1) * 37 // 3
            self.store.snapshot(
                e, rank, [("x", (0, lo), x[:, lo:hi].contiguous())]
            ).prepared.result()
        self.store.commit(e)
        for origin, ref in [
            ((18, 2), x[18:74, 2:33]),
            ((5, 0), x[5:93]),
            (503, x.flatten()[503:2903]),
        ]:
            out = torch.empty(ref.shape, dtype=x.dtype)
            stats = self.store.restore(e, [("x", origin, out)])
            self.assertEqual(stats["useful_bytes"], ref.numel())
            self.assertTrue(torch.equal(ref, out))

    def test_unrelated_leaf_corruption(self):
        x = torch.arange(16 * 200).to(torch.uint8)
        e = self.write(x)
        file = self.root / "manifest-1"
        raw = bytearray(file.read_bytes())
        raw[0] ^= 1
        file.write_bytes(raw)
        out = torch.empty(8, dtype=x.dtype)
        stats = self.store.restore(e, [("x", len(x) - 8, out)])
        self.assertTrue(torch.equal(out, x[-8:]))
        self.assertLess(stats["manifest_bytes"], len(raw) // 2)
        with self.assertRaisesRegex(RuntimeError, "page checksum"):
            self.store.restore(e, [("x", 0, out)])
        for op in (self.store.verify, self.store.audit, self.store.repair):
            with self.assertRaisesRegex(RuntimeError, "page checksum"):
                op(e)
        self.assertIsNone(self.store.select()["selected"])
        # The orphan would be deleted by a sweep with an incomplete mark.
        orphan = self.root / ".tmp-orphan"
        orphan.write_bytes(b"orphan")
        with self.assertRaisesRegex(RuntimeError, "page checksum"):
            self.store.gc()
        self.assertTrue(orphan.exists())

    def test_full_audit_detects_sampled_byte_flips(self):
        x = torch.arange(16 * 80, dtype=torch.int64).to(torch.uint8)
        epoch = self.write(x, width=4)
        path = self.root / "manifest-1"
        original = path.read_bytes()
        rng = random.Random(317)
        for offset in rng.sample(range(len(original)), 64):
            with self.subTest(offset=offset):
                with path.open("r+b") as f:
                    f.seek(offset)
                    f.write(bytes([original[offset] ^ 1]))
                with self.assertRaises(RuntimeError):
                    self.store.verify(epoch)
                path.write_bytes(original)
        self.store.verify(epoch)

    def test_inline_recovery_and_empty_generation(self):
        self.store.begin(1, {}, paged=True, stripe_width=2)
        self.store.snapshot(1, 0, []).prepared.result()
        self.store.commit(1)
        self.store.verify(1)
        self.assertEqual(self.store.inspect(1), {})
        x = torch.arange(13, dtype=torch.uint8)
        e = self.write(x, width=2)
        next(self.root.glob("?" * 64)).unlink()
        out = torch.empty_like(x)
        stats = self.store.restore(e, [("x", 0, out)])
        self.assertTrue(torch.equal(out, x))
        self.assertEqual(stats["reconstructed"], 1)
        self.assertEqual(self.store.repair(e), 1)
        self.store.verify(e)

    def test_branch_reuse_on_a_full_scan(self):
        # 1025 blocks -> 33 leaves, two first-level branches and one root
        # branch. The descriptor page and the file root add two more reads.
        x = torch.arange(16, dtype=torch.uint8).repeat(1025)
        e = self.write(x)
        out = torch.empty_like(x)
        stats = self.store.restore(e, [("x", 0, out)])
        self.assertEqual(stats["manifest_pages"], 38)
        self.assertEqual(
            stats["manifest_bytes"], (self.root / "manifest-1").stat().st_size
        )
        self.assertTrue(torch.equal(x, out))

    def test_footer_and_root_corruption(self):
        x = torch.arange(256).to(torch.uint8)
        self.write(x)
        p = self.root / "manifest-1"
        raw = p.read_bytes()
        for bad in (
            raw[:7],
            raw[:-1],
            raw[:-12] + b"\xff" * 8 + b"SPG1",
            raw[:-13] + b"!" + raw[-12:],
        ):
            p.write_bytes(bad)
            with self.assertRaises(RuntimeError):
                self.store.restore(1, [("x", 0, x.clone())])
        p.write_bytes(raw)
        self.store.verify(1)

    def test_crash_before_footer(self):
        x = torch.arange(65, dtype=torch.uint8)
        self.write(x, commit=False)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from stratum import Store;import sys;Store(sys.argv[1]).commit(1)",
                self.root,
            ],
            env=dict(os.environ, STRATUM_FAULT="before_page_footer"),
            check=False,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 77)
        self.assertEqual(self.store.status()["retained"], [])
        self.assertGreater(self.store.gc(), 0)
        self.store.commit(1)
        self.store.verify(1)

    def test_sparse_parity_and_replica(self):
        # Unique tags give this fixture over 32 parity stripes.
        x = torch.arange(16 * 300, dtype=torch.int32).view(torch.uint8)
        e = self.write(x, width=8)
        root = self.store.status()["roots"]["1"]
        target = self.root.parent / "backup"
        target.mkdir()
        self.store.replicate(e, target)
        self.assertTrue(self.store.replicate(e, target)["already_committed"])
        backup = Store(target)
        self.assertEqual(backup.status()["roots"]["1"], root)
        # Remove two consecutive data members inside one stripe.
        lost = {bytes(x[i * 16 : (i + 1) * 16].tolist()) for i in (1032, 1033)}
        for path in target.glob("?" * 64):
            if path.read_bytes() in lost:
                path.unlink()
        a = 1032 * 16
        out = torch.empty(32, dtype=x.dtype)
        stats = backup.restore(1, [("x", a, out)], expected_root=root)
        self.assertTrue(torch.equal(out, x[a : a + 32]))
        self.assertEqual(stats["reconstructed"], 2)
        self.assertEqual(stats["reads"], 8)
        self.assertLess(
            stats["manifest_bytes"], (target / "manifest-1").stat().st_size // 4
        )
        self.assertEqual(backup.repair(1), 2)
        backup.verify(1)
        backup.drop(1)
        backup.gc()
        self.assertFalse((target / "manifest-1").exists())

    def test_mixed_formats(self):
        x = torch.arange(64, dtype=torch.uint8)
        for mode in (False, True, False):
            self.write(x, paged=mode)
        self.store.drop(1)
        self.store.gc()
        self.store.verify(2)
        self.store.verify(3)
        self.assertEqual(self.store.status()["paged"], [2])
        self.store.drop(2)
        self.assertNotIn("paged", self.store.status())


if __name__ == "__main__":
    unittest.main(verbosity=2)
