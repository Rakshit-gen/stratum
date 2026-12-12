"""Run against a build with --features faults. Children exit inside Rust."""

import ctypes
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from stratum import Store

SCHEMA = {"x": {"shape": [32], "dtype": "uint8"}}


def child():
    store = Store(sys.argv[1])
    op = sys.argv[2]
    if op in ("prepare", "restore"):
        data = ctypes.create_string_buffer(bytes(range(32)))
        view = {
            "name": "x",
            "start": 0,
            "ptr": ctypes.addressof(data),
            "size": 32,
            "dtype": "uint8",
        }
        store._call(op, epoch=1, rank=0, views=[view])
        if op == "restore":
            assert data.raw[:32] == bytes(range(32))
    elif op == "commit":
        try:
            store.commit(1)
        except RuntimeError as exc:
            if "closed epoch" in str(exc):
                sys.exit(2)
            raise
    else:
        store.gc()


class Failures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "store"
        self.root.mkdir()
        self.flag = self.root.parent / "ready"
        self.s = Store(self.root)
        self.s.begin(1, SCHEMA, 16)

    def spawn(self, op, fault="", pause=False):
        env = dict(os.environ, STRATUM_FAULT=fault)
        if pause:
            env["STRATUM_PAUSE"] = str(self.flag)
        proc = subprocess.Popen([sys.executable, __file__, self.root, op], env=env)

        def cleanup():
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        self.addCleanup(cleanup)
        if pause:
            for _ in range(1000):
                if self.flag.exists():
                    break
                self.assertIsNone(proc.poll())
                time.sleep(0.005)
            else:
                self.fail("pause not reached")
        return proc

    def run_child(self, op, fault=""):
        self.assertEqual(self.spawn(op, fault).wait(15), 77 if fault else 0)

    def test_partial_and_orphan(self):
        for point in ("partial_chunk", "before_receipt"):
            self.run_child("prepare", point)
            with self.assertRaises(RuntimeError):
                self.s.commit(1)
            self.assertGreater(self.s.gc(), 0)
        self.run_child("prepare")
        self.s.gc()
        self.s.commit(1)
        self.run_child("restore")

    def test_coordinator(self):
        self.run_child("prepare")
        for point in ("after_manifest", "before_catalog"):
            self.run_child("commit", point)
            self.assertEqual(self.s.status()["retained"], [])
            self.s.gc()
        self.run_child("commit", "after_catalog")
        self.assertEqual(self.s.status()["retained"], [1])
        self.s.verify(1)

    def test_two_coordinators(self):
        self.run_child("prepare")
        a = self.spawn("commit", "after_manifest", True)
        b = self.spawn("commit")
        self.flag.unlink()
        self.assertEqual(sorted([a.wait(15), b.wait(15)]), [0, 2])
        self.s.verify(1)

    def test_gc_and_writer(self):
        writer = self.spawn("prepare", "before_receipt", True)
        gc = self.spawn("gc")
        with self.assertRaises(subprocess.TimeoutExpired):
            gc.wait(0.25)
        self.flag.unlink()
        self.assertEqual(writer.wait(15), 0)
        self.assertEqual(gc.wait(15), 0)
        self.s.commit(1)
        self.s.verify(1)

    def test_reader_and_retirement(self):
        self.run_child("prepare")
        self.s.commit(1)
        reader = self.spawn("restore", "reading", True)
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(1) as pool:
            retire = pool.submit(self.s.drop, 1)
            try:
                with self.assertRaises(TimeoutError):
                    retire.result(0.1)
            finally:
                self.flag.unlink(missing_ok=True)
            retire.result(10)
        self.assertEqual(reader.wait(15), 0)
        self.assertGreater(self.s.gc(), 0)

    def test_corruption(self):
        self.run_child("prepare")
        self.s.commit(1)
        block = next(self.root.glob("?" * 64))
        block.write_bytes(bytes(16))
        with self.assertRaisesRegex(RuntimeError, "bad chunk"):
            self.s.verify(1)
        (self.root / "manifest-1").write_bytes(b"truncated")
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            self.s.gc()
        self.assertTrue(block.exists())

    def test_interleaved_runs(self):
        import torch

        x = torch.arange(35, dtype=torch.bfloat16).view(5, 7)
        schema = {
            "m": {"shape": [5, 7], "dtype": "bfloat16"},
            "empty": {"shape": [0, 3], "dtype": "float32"},
        }
        for writers in [1, 4, 9]:
            e = self.s.begin(writers, schema, 16)
            for rank in reversed(range(writers)):
                lo, hi = rank * 7 // writers, (rank + 1) * 7 // writers
                runs = [("m", i * 7 + lo, row[lo:hi]) for i, row in enumerate(x)]
                self.s.snapshot(e, rank, runs).prepared.result()
            self.s.commit(e)
            self.assertEqual(self.s.inspect(e), schema)
            for readers in [1, 2, 6, 39]:
                for rank in range(readers):
                    lo, hi = rank * 35 // readers, (rank + 1) * 35 // readers
                    dest = torch.empty(hi - lo, dtype=x.dtype)
                    self.s.restore(e, [("m", lo, dest), ("empty", 0, torch.empty(0))])
                    self.assertTrue(torch.equal(dest, x.flatten()[lo:hi]))
            with self.assertRaises(RuntimeError):
                self.s.restore(e, [("m", 35, x)])
            with self.assertRaises(RuntimeError):
                self.s.restore(e, [("m", 0, x.float())])

    def test_missing_and_duplicate(self):
        import torch

        e = self.s.begin(2, SCHEMA, 16)
        part = [("x", 0, torch.ones(32, dtype=torch.uint8))]
        self.s.snapshot(e, 0, part).prepared.result()
        with self.assertRaises(RuntimeError):
            self.s.commit(e)
        with self.assertRaises(RuntimeError):
            self.s.snapshot(e, 0, part).prepared.result()
        self.s.snapshot(e, 1, []).prepared.result()
        self.s.commit(e)
        self.s.verify(e)

    def test_fencing_and_coverage(self):
        import torch

        x = torch.arange(32, dtype=torch.uint8)
        e = self.s.begin(2, SCHEMA, 16)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.s.snapshot(1, 0, []).prepared.result()
        for rank in range(2):
            self.s.snapshot(e, rank, [("x", 0, x[:16])]).prepared.result()
        with self.assertRaisesRegex(RuntimeError, "coverage"):
            self.s.commit(e)
        self.s.abort(e)
        with self.assertRaises(RuntimeError):
            self.s.commit(e)

    def test_dedup_staging_and_empty_ranks(self):
        import torch

        for e in [1, 2]:
            if e == 2:
                self.s.begin(2, SCHEMA, 16)
                self.s.snapshot(e, 1, []).prepared.result()
            x = torch.arange(32, dtype=torch.uint8)
            job = self.s.snapshot(e, 0, [("x", 0, x)])
            job.staged.result()
            x.zero_()
            job.prepared.result()
            self.s.commit(e)
        self.assertEqual(len(list(self.root.glob("?" * 64))), 2)
        self.s.drop(1)
        self.s.gc()
        self.s.restore(2, [("x", 12, x[:9]), ("x", 32, x[:0])])
        self.assertEqual(x[:9].tolist(), list(range(12, 21)))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        child()
    else:
        unittest.main(verbosity=2)
