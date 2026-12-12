"""Correct bytes from the wrong checkpoint must be rejected before use."""

import os
import shutil
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch
from stratum import Store

SCHEMA = {"x": {"shape": [16], "dtype": "int64"}}


class Identity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "store"
        self.root.mkdir()
        self.store = Store(self.root)
        self.x = torch.arange(16)

    def snapshot(self, e, step=None, attempt=0):
        self.store.snapshot(
            e, 0, [("x", 0, self.x)], step=step, attempt=attempt
        ).prepared.result(timeout=10)

    def save(self, step):
        e = self.store.begin(1, SCHEMA, step=step)
        self.snapshot(e, step)
        self.store.commit(e)
        return e

    def test_swapped_manifest(self):
        self.save(10)
        self.x.add_(7)
        self.save(20)
        self.store.gc()
        second = self.root / "manifest-2"
        original = second.read_bytes()
        shutil.copyfile(self.root / "manifest-1", second)
        out = torch.full_like(self.x, -1)
        for operation in [
            self.store.inspect,
            self.store.verify,
            self.store.audit,
            self.store.repair,
        ]:
            with self.assertRaisesRegex(RuntimeError, "manifest digest mismatch"):
                operation(2)
        with self.assertRaisesRegex(RuntimeError, "manifest digest mismatch"):
            self.store.restore(2, [("x", 0, out)])
        self.assertTrue((out == -1).all())
        with self.assertRaisesRegex(RuntimeError, "manifest digest mismatch"):
            self.store.gc()
        second.write_bytes(original)
        self.store.restore(2, [("x", 0, out)])
        self.assertTrue(torch.equal(self.x, out))

    def test_receipt_from_another_store(self):
        foreign = self.root.parent / "other"
        foreign.mkdir()
        other = Store(foreign)
        other.begin(1, SCHEMA)
        other.snapshot(1, 0, [("x", 0, self.x)]).prepared.result()
        self.store.begin(1, SCHEMA)
        self.snapshot(1)
        shutil.copyfile(foreign / "rank-1-0", self.root / "rank-1-0")
        self.assertIn("identity", self.store.progress(1)["damaged"]["0"])
        with self.assertRaisesRegex(RuntimeError, "receipt identity"):
            self.store.commit(1)
        with self.assertRaisesRegex(RuntimeError, "receipt identity"):
            self.store.gc()

    def test_replaying_a_fenced_attempt(self):
        self.store.begin(1, SCHEMA)
        self.snapshot(1)
        self.store.replace(1, 0, 0)
        shutil.copyfile(self.root / "rank-1-0", self.root / "rank-1-0-1")
        with self.assertRaisesRegex(RuntimeError, "receipt identity"):
            self.store.commit(1)
        token = self.store.replace(1, 0, 1)
        self.snapshot(1, attempt=token)
        self.store.commit(1)

    def test_worker_step_agreement(self):
        self.store.begin(2, SCHEMA, step=0)
        self.snapshot(1, step=0)
        for wrong in (None, 1):
            with self.assertRaisesRegex(RuntimeError, "training step mismatch"):
                self.store.snapshot(1, 1, [], step=wrong).prepared.result()
        self.assertEqual(self.store.progress(1)["prepared"], [0])
        self.store.snapshot(1, 1, [], step=0).prepared.result()
        self.store.commit(1)
        self.assertEqual(self.store.select()["selected"]["step"], 0)

    def test_explicit_rollback(self):
        self.save(12)
        self.x.add_(100)
        self.save(24)
        self.assertEqual(self.store.select()["selected"]["epoch"], 2)
        newest = next(
            f
            for f in self.root.glob("?" * 64)
            if f.read_bytes() == self.x.numpy().tobytes()
        )
        newest.unlink()
        report = self.store.select()
        self.assertEqual([r["epoch"] for r in report["rejected"]], [2])
        selected = report["selected"]
        self.assertEqual(selected["step"], 12)
        out = torch.empty_like(self.x)
        with self.assertRaises(RuntimeError):
            self.store.restore(2, [("x", 0, out)])
        self.store.restore(
            selected["epoch"], [("x", 0, out)], expected_root=selected["root"]
        )
        self.assertTrue(torch.equal(out, self.x - 100))
        self.store.drop(1)
        self.assertIsNone(self.store.select()["selected"])

    def test_replica_binding_and_wrong_worker_path(self):
        self.save(7)
        root = self.store.select()["selected"]["root"]
        dest = self.root.parent / "dest"
        dest.mkdir()
        replica = Store(dest)
        replica.begin(1, SCHEMA, step=7)
        replica.snapshot(1, 0, [("x", 0, self.x + 1)], step=7).prepared.result()
        replica.commit(1)
        out = torch.zeros_like(self.x)
        with self.assertRaisesRegex(RuntimeError, "selected manifest changed"):
            replica.restore(1, [("x", 0, out)], expected_root=root)
        self.assertEqual(out.count_nonzero(), 0)
        self.store.replicate(1, dest)
        selected = replica.select()["selected"]
        self.assertEqual(selected, {"root": root, "step": 7, "epoch": 2})
        replica.restore(2, [("x", 0, out)], expected_root=root)
        self.assertTrue(torch.equal(self.x, out))
        replica.drop(2)
        self.assertNotIn("2", replica.status()["roots"])

    def test_protected_passes_require_identical_receipts(self):
        epoch = self.store.begin(1, SCHEMA, 16, stripe_width=4, paged=True)
        self.snapshot(epoch)
        receipt = self.root / "rank-1-0"
        first = receipt.read_bytes()
        receipt.unlink()
        # Two individually authentic streams. Same lengths, identity and
        # chunk set, different order. Simulate an out-of-band replacement.
        self.x = self.x.roll(2)
        self.snapshot(epoch)
        second = receipt.read_bytes()
        self.assertNotEqual(first, second)
        receipt.write_bytes(first)
        flag = self.root.parent / "paused"
        with (
            patch.dict(
                os.environ, STRATUM_FAULT="protected_replay", STRATUM_PAUSE=str(flag)
            ),
            ThreadPoolExecutor(1) as pool,
        ):
            commit = pool.submit(self.store.commit, epoch)
            try:
                for _ in range(1000):
                    if flag.exists():
                        break
                    self.assertFalse(commit.done())
                    time.sleep(0.005)
                else:
                    self.fail("replay barrier not reached")
                receipt.write_bytes(second)
            finally:
                flag.unlink(missing_ok=True)
            with self.assertRaisesRegex(RuntimeError, "receipts changed"):
                commit.result(timeout=10)
        self.assertFalse(self.store.status()["retained"])
        self.store.gc()
        self.store.commit(epoch)
        self.store.verify(epoch)

    def test_mutation_barriers(self):
        for point in ("before_copy", "after_copy", "before_receipt"):
            with self.subTest(point=point):
                flag = self.root.parent / "paused"
                epoch = self.store.begin(1, SCHEMA)
                with patch.dict(
                    os.environ, STRATUM_PAUSE=str(flag), STRATUM_FAULT=point
                ):
                    job = self.store.snapshot(epoch, 0, [("x", 0, self.x)])
                    try:
                        for _ in range(1000):
                            if flag.exists():
                                break
                            self.assertFalse(job.prepared.done())
                            time.sleep(0.005)
                        else:
                            self.fail("fault not reached")
                        self.assertEqual(job.staged.done(), point == "before_receipt")
                        self.x.view(-1).add_(1)
                    finally:
                        flag.unlink(missing_ok=True)
                    if point == "before_receipt":
                        job.prepared.result(timeout=10)
                        self.store.commit(epoch)
                        out = torch.empty_like(self.x)
                        self.store.restore(epoch, [("x", 0, out)])
                        self.assertTrue(torch.equal(self.x - 1, out))
                    else:
                        for future in job.staged, job.prepared:
                            with self.assertRaisesRegex(RuntimeError, "source changed"):
                                future.result(timeout=10)
                        self.assertEqual(self.store.progress(epoch)["prepared"], [])
                        self.store.gc()


if __name__ == "__main__":
    unittest.main(verbosity=2)
