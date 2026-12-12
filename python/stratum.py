"""CPU views are (name, flat offset or N-D origin, contiguous local tensor)."""

import ctypes as C
import json
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

_suffix = "dylib" if sys.platform == "darwin" else "so"
_lib = C.CDLL(
    str(Path(__file__).resolve().parents[1] / f"target/release/libstratum.{_suffix}")
)
_callback = C.CFUNCTYPE(None)
_lib.stratum.argtypes = [C.c_char_p, _callback]
_lib.stratum.restype = C.c_void_p
_lib.release.argtypes = [C.c_void_p]
_lib.release.restype = None
_pool = ThreadPoolExecutor(1)


def _view(name, start, t):
    import torch

    if (
        type(t) not in (torch.Tensor, torch.nn.Parameter)
        or t.device.type != "cpu"
        or t.layout != torch.strided
        or not t.is_contiguous()
        or t.is_conj()
        or t.is_neg()
        or t.is_quantized
    ):
        raise ValueError("expected a contiguous, dense CPU tensor")
    geometry = {}
    if isinstance(start, (tuple, list)):
        geometry = {"origin": list(start), "shape": list(t.shape)}
        start = 0
    return {
        **geometry,
        "name": name,
        "start": start,
        "ptr": t.data_ptr(),
        "size": t.numel() * t.element_size(),
        "dtype": str(t.dtype).removeprefix("torch."),
    }


class Snapshot(NamedTuple):
    staged: Future
    prepared: Future


class Store:
    def __init__(self, path):
        self.path = str(Path(path).resolve())

    def _call(self, op, signal=lambda: None, **args):
        request = json.dumps(dict(root=self.path, op=op, **args)).encode()
        ptr = _lib.stratum(request, _callback(signal))
        try:
            response = json.loads(C.string_at(ptr))
        finally:
            _lib.release(ptr)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["value"]

    def begin(self, world, schema, chunk=4 << 20, *, stripe_width=None):
        return self._call(
            "begin", world=world, schema=schema, chunk=chunk, stripe_width=stripe_width
        )

    def snapshot(self, epoch, rank, views, *, attempt=0):
        # Hold references even if the caller supplied a generator.
        keep = tuple(views)
        desc = [_view(*v) for v in keep]
        staged = Future()

        def prepare(owners):
            try:
                self._call(
                    "prepare",
                    lambda: staged.set_result(None),
                    epoch=epoch,
                    rank=rank,
                    attempt=attempt,
                    views=desc,
                )
            except BaseException as exc:
                if not staged.done():
                    staged.set_exception(exc)
                raise

        done = _pool.submit(prepare, keep)
        done.add_done_callback(lambda f: staged.cancel() if f.cancelled() else None)
        return Snapshot(staged, done)

    def restore(self, epoch, views):
        import torch

        keep = tuple(views)
        desc = [_view(*v) for v in keep]
        try:
            return self._call("restore", epoch=epoch, views=desc)
        finally:
            torch.autograd.graph.increment_version([t for _, _, t in keep])

    def progress(self, epoch, *, scrub=False):
        return self._call("progress", epoch=epoch, scrub=scrub)

    def replace(self, epoch, rank, expected):
        return self._call("replace", epoch=epoch, rank=rank, expected=expected)

    def commit(self, epoch, *, scrub=False):
        self._call("commit", epoch=epoch, scrub=scrub)

    def abort(self, epoch):
        self._call("abort", epoch=epoch)

    def drop(self, epoch):
        self._call("drop", epoch=epoch)

    def verify(self, epoch):
        self._call("verify", epoch=epoch)

    def inspect(self, epoch):
        return self._call("inspect", epoch=epoch)

    def status(self):
        return self._call("status")

    def replicate(self, epoch, target):
        return self._call("replicate", epoch=epoch, target=str(Path(target).resolve()))

    def audit(self, epoch):
        return self._call("audit", epoch=epoch)

    def repair(self, epoch):
        return self._call("repair", epoch=epoch)

    def gc_plan(self):
        return self._call("gc_plan")

    def gc(self):
        return self._call("gc")
