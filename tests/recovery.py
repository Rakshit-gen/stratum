"""Black-box recovery and independent-store tests against a fault-enabled build."""

import itertools
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
from stratum import Store

BIN = Path(__file__).resolve().parents[1] / "target/release/stratum"


def payloads(root):
    return sorted(root.glob("?" * 64))


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "a"
        self.dst = Path(tmp.name) / "b"
        self.src.mkdir()
        self.dst.mkdir()
        self.store = Store(self.src)
        self.copy = Store(self.dst)
        self.x = torch.arange(53, dtype=torch.uint8)

    def prepare(self, width=4, *, paged=None):
        s = self.store
        epoch = s.begin(
            1,
            {"x": {"shape": [len(self.x)], "dtype": "uint8"}},
            16,
            stripe_width=width,
            paged=paged,
        )
        s.snapshot(epoch, 0, [("x", 0, self.x)]).prepared.result()
        return epoch

    def check(self, s, epoch=1):
        out = torch.empty_like(self.x)
        stats = s.restore(epoch, [("x", 0, out)])
        self.assertTrue(torch.equal(self.x, out))
        return stats

    def cli(self, *args, fault="", code=0):
        proc = subprocess.run(
            [BIN, self.src, *map(str, args)],
            env=dict(os.environ, STRATUM_FAULT=fault),
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        self.assertEqual(proc.returncode, code, proc.stderr)
        if not code:
            return json.loads(proc.stdout)

    def test_every_pair_and_short_tail(self):
        self.store.commit(self.prepare())
        files = payloads(self.src) + list(self.src.glob("pq1-*"))
        self.assertEqual(len(files), 6)
        for a, b in itertools.combinations(files, 2):
            with self.subTest(a=a.name, b=b.name):
                a.unlink()
                b.write_bytes(bytes(x ^ 1 for x in b.read_bytes()))
                self.assertTrue(self.store.audit(1)["repairable"])
                self.check(self.store)
                self.assertFalse(a.exists())
                self.assertEqual(self.store.repair(1), 2)
                self.store.verify(1)
        self.assertEqual(self.store.repair(1), 0)

    def test_three_losses_fail_closed(self):
        self.store.commit(self.prepare())
        files = payloads(self.src)[:3]
        for f in files:
            f.unlink()
        self.assertFalse(self.cli("audit", "1")["repairable"])
        self.cli("verify", "1", code=1)
        with self.assertRaisesRegex(RuntimeError, "unrecoverable"):
            self.check(self.store)
        with self.assertRaisesRegex(RuntimeError, "unrecoverable"):
            self.store.repair(1)
        self.assertTrue(all(not f.exists() for f in files))

    def test_single_distinct_chunk(self):
        self.x = torch.zeros(80, dtype=torch.uint8)
        self.store.commit(self.prepare())
        self.assertEqual(self.store.audit(1)["unique_bytes"], 16)
        payloads(self.src)[0].unlink()
        next(self.src.glob("pq1-q-*")).unlink()
        self.assertEqual(self.check(self.store)["reconstructed"], 1)
        self.assertEqual(self.cli("repair", "1"), 2)
        self.store.verify(1)

    def test_interrupted_repair(self):
        self.store.commit(self.prepare())
        for point, remaining in [("before_repair", 2), ("after_repair", 1)]:
            for f in payloads(self.src)[:2]:
                f.unlink()
            self.cli("repair", "1", fault=point, code=77)
            self.assertEqual(self.store.repair(1), remaining)
            self.store.gc()
            self.check(self.store)
            self.store.verify(1)

    def test_interrupted_parity_commit(self):
        self.prepare()
        from sys import executable

        proc = subprocess.run(
            [
                executable,
                "-c",
                "from stratum import Store; import sys; Store(sys.argv[1]).commit(1)",
                self.src,
            ],
            env=dict(os.environ, STRATUM_FAULT="parity_written"),
            check=False,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 77)
        self.assertFalse(self.store.status()["retained"])
        self.assertEqual(self.store.gc_plan()["files"], 1)
        self.assertEqual(self.store.gc(), 1)
        self.store.commit(1)
        self.store.verify(1)

    def test_gc_retains_shared_parity(self):
        for _ in range(2):
            self.store.commit(self.prepare())
        self.store.drop(1)
        plan = self.cli("gc-plan")
        self.assertEqual(self.store.gc(), plan["files"])
        self.store.verify(2)
        self.store.drop(2)
        self.store.gc()
        self.assertFalse(list(self.src.glob("pq1-*")))

    def test_peer_loss_beyond_parity(self):
        # The backup's first epoch is unrelated. Damage spans data, parity
        # and the only local copy of the manifest.
        self.copy.abort(self.copy.begin(1, {"other": {"shape": [1], "dtype": "uint8"}}))
        self.store.commit(self.prepare(paged=True))
        self.assertEqual(self.store.replicate(1, self.dst)["epoch"], 2)
        catalog = (self.src / "catalog").read_bytes()
        for f in payloads(self.src)[:3]:
            f.unlink()
        parity = next(self.src.glob("pq1-*"))
        parity.write_bytes(bytes(16))
        with self.assertRaisesRegex(RuntimeError, "unrecoverable"):
            self.store.repair(1)
        (self.src / "manifest-1").unlink()
        for point in ["peer_object", "peer_manifest_ready", "peer_manifest_installed"]:
            self.cli("repair-from", 1, self.dst, fault=point, code=77)
            self.assertEqual((self.src / "catalog").read_bytes(), catalog)
        report = self.store.repair_from(1, self.dst)
        self.assertEqual(
            report,
            {
                "peer_epoch": 2,
                "repaired_objects": 0,
                "repaired_bytes": 0,
                "replaced_manifest": False,
            },
        )
        self.store.gc()
        self.store.verify(1)
        self.check(self.store)
        self.assertFalse((self.src / "manifest-1").samefile(self.dst / "manifest-2"))

    def test_peer_complementary_damage(self):
        self.store.commit(self.prepare())
        self.store.replicate(1, self.dst)
        good, bad = payloads(self.src)[:2]
        (self.dst / good.name).unlink()
        size = bad.stat().st_size
        bad.write_bytes(bytes(size))
        (self.src / "manifest-1").write_bytes(b"torn")
        report = self.store.repair_from(1, self.dst)
        self.assertTrue(report["replaced_manifest"])
        self.assertEqual(report["repaired_objects"], 1)
        self.assertEqual(report["repaired_bytes"], size)
        self.check(self.store)
        self.assertEqual(self.copy.repair_from(1, self.src)["repaired_objects"], 1)
        self.copy.verify(1)

    def test_peer_refuses_wrong_or_retired_root(self):
        self.store.commit(self.prepare(paged=True))
        self.copy.begin(
            1, {"x": {"shape": [53], "dtype": "uint8"}}, 16, paged=True, stripe_width=4
        )
        self.copy.snapshot(1, 0, [("x", 0, self.x + 1)]).prepared.result()
        self.copy.commit(1)
        with self.assertRaisesRegex(RuntimeError, "matching retained root"):
            self.store.repair_from(1, self.dst)
        self.store.replicate(1, self.dst)
        self.copy.drop(2)
        with self.assertRaisesRegex(RuntimeError, "matching retained root"):
            self.store.repair_from(1, self.dst)
        with self.assertRaisesRegex(RuntimeError, "same store"):
            self.store.repair_from(1, self.src)

    def test_peer_bad_source(self):
        import fcntl

        self.store.commit(self.prepare(paged=True))
        self.store.replicate(1, self.dst)
        f = payloads(self.src)[0]
        f.unlink()
        fd = os.open(self.dst, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "peer busy"):
                self.store.repair_from(1, self.dst)
        finally:
            os.close(fd)
        (self.dst / f.name).write_bytes(b"wrong")
        with self.assertRaisesRegex(RuntimeError, "bad peer object"):
            self.store.repair_from(1, self.dst)
        self.assertFalse(f.exists())
        (self.dst / "manifest-1").write_bytes(b"torn")
        with self.assertRaises(RuntimeError):
            self.store.repair_from(1, self.dst)
        self.assertFalse(f.exists())

    def test_replica_page_crash(self):
        self.store.commit(self.prepare(paged=True))
        self.cli("replicate", 1, self.dst, fault="replica_pages", code=77)
        self.assertEqual(self.copy.status()["retained"], [])
        self.copy.gc()
        self.assertFalse((self.dst / "manifest-1").exists())
        self.store.replicate(1, self.dst)
        self.copy.verify(1)
        (self.dst / "manifest-1").write_bytes(b"torn")
        with self.assertRaises(RuntimeError):
            self.store.replicate(1, self.dst)
        self.assertTrue(self.copy.repair_from(1, self.src)["replaced_manifest"])
        self.copy.verify(1)

    def test_replica_crashes(self):
        self.store.commit(self.prepare())
        for point in ["replica_object", "replica_ready", "replica_committed"]:
            self.cli("replicate", "1", self.dst, fault=point, code=77)
            self.assertEqual(
                self.copy.status()["retained"],
                [1] if point == "replica_committed" else [],
            )
        result = self.store.replicate(1, self.dst)
        self.assertEqual(result["copied_bytes"], 0)
        self.assertTrue(result["already_committed"])
        self.store.drop(1)
        self.store.gc()
        self.copy.gc()
        self.copy.verify(1)
        self.check(self.copy)

    def test_incremental_copy_and_independence(self):
        self.store.commit(self.prepare())
        self.cli("replicate", "1", self.dst)
        self.x[0] += 1
        self.store.commit(self.prepare())
        stats = self.store.replicate(2, self.dst)
        self.assertEqual(stats["reused_bytes"], 37)
        self.assertEqual(stats["copied_bytes"], 48)
        f = payloads(self.src)[0]
        self.assertFalse(f.samefile(self.dst / f.name))
        f.write_bytes(b"broken")
        self.copy.verify(2)
        self.check(self.copy, 2)
        self.copy.drop(2)
        self.copy.gc()
        self.copy.verify(1)

    def test_replica_does_not_wait_for_destination_lock(self):
        import fcntl

        self.store.commit(self.prepare())
        fd = os.open(self.dst, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            with self.assertRaisesRegex(RuntimeError, "destination busy"):
                self.store.replicate(1, self.dst)
        finally:
            os.close(fd)
        self.assertEqual(self.store.replicate(1, self.dst)["epoch"], 1)

    def test_replica_retry_after_gc(self):
        self.store.commit(self.prepare())
        self.cli("replicate", "1", self.dst, fault="replica_ready", code=77)
        self.assertGreater(self.copy.gc(), 0)
        self.assertEqual(self.store.replicate(1, self.dst)["copied_bytes"], 85)
        self.copy.verify(1)
        self.check(self.copy)

    def test_replica_refuses_active_and_self(self):
        self.store.commit(self.prepare())
        self.copy.begin(1, {})
        with self.assertRaisesRegex(RuntimeError, "active workers"):
            self.store.replicate(1, self.dst)
        with self.assertRaisesRegex(RuntimeError, "same store"):
            self.store.replicate(1, self.src)

    def test_unprotected_damage(self):
        self.store.commit(self.prepare(None))
        payloads(self.src)[0].unlink()
        self.assertFalse(self.store.audit(1)["repairable"])
        with self.assertRaises(RuntimeError):
            self.store.repair(1)
        with self.assertRaises(RuntimeError):
            self.store.replicate(1, self.dst)
        self.assertFalse(self.copy.status()["retained"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
