"""Run two independent Gloo groups. No rank gathers the weight or Adam slots."""

import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from stratum import Store

N, OUT = 23, 11
SLOTS = ["exp_avg", "exp_avg_sq"]
SCHEMA = {k: {"shape": [OUT, N], "dtype": "float64"} for k in ["weight", *SLOTS]}
SCHEMA["step"] = {"shape": [], "dtype": "float32"}


def worker(rank, world, path, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    store = Store(path)
    # Save input columns. Resume on output rows, so neither the layout
    # nor the reduction performed by the forward pass survives restart.
    left, right = (rank * N // world, (rank + 1) * N // world) if world == 2 else (0, N)
    top, bottom = (
        (0, OUT) if world == 2 else (rank * OUT // world, (rank + 1) * OUT // world)
    )
    columns = torch.arange(left, right, dtype=torch.float64)
    outputs = torch.arange(top, bottom, dtype=torch.float64)
    origin = (top, left)
    weight = torch.nn.Parameter((outputs[:, None] + columns) / N)
    opt = torch.optim.Adam([weight], lr=0.01, foreach=False)
    state = opt.state[weight]

    def views(w, slots):
        return [("weight", origin, w)] + [(k, origin, slots[k]) for k in SLOTS]

    def save(epoch):
        if rank == 0:
            assert (
                store.begin(world, SCHEMA, 32, stripe_width=6 if epoch == 1 else None)
                == epoch
            )
        dist.barrier()
        parts = views(weight, state)
        if rank == 0:
            parts.append(("step", 0, state["step"]))
        job = store.snapshot(epoch, rank, parts)
        job.prepared.result()
        dist.barrier()
        if rank == 0:
            store.commit(epoch)
        dist.barrier()

    def restore(epoch, w, slots):
        slots.update({k: torch.empty_like(w) for k in SLOTS})
        slots["step"] = torch.empty(())
        reader = Store(path.parent / "replica") if epoch == 1 else store
        stats = reader.restore(epoch, views(w, slots) + [("step", 0, slots["step"])])
        if epoch == 1:
            count = torch.tensor(stats.get("reconstructed", 0))
            dist.all_reduce(count)
            assert count.item() >= 2

    if world == 3:
        restore(1, weight, state)
        assert state["step"].item() == 5
    for step in range(0 if world == 2 else 5, 12):
        opt.zero_grad()
        rows = torch.arange(8, dtype=torch.float64) + step * 8
        x = torch.cos((rows[:, None] + 1) * (columns + 1) / 17)
        local = x @ weight.T
        if world == 2:
            total = local.detach().clone()
            dist.all_reduce(total)
            prediction = total + (local - local.detach())
        else:
            prediction = local
        target = torch.sin(rows[:, None] + outputs)
        loss = (prediction - target).square().sum() / (len(rows) * OUT)
        loss.backward()
        opt.step()
        if world == 2 and step == 4:
            save(1)
    if world == 2:
        save(2)
    else:
        expected, slots = torch.empty_like(weight), {}
        restore(2, expected, slots)
        for actual, ref in [
            (weight, expected),
            *((state[k], slots[k]) for k in [*SLOTS, "step"]),
        ]:
            torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-12)
        print(
            f"rank {rank} max weight error {(weight.detach() - expected).abs().max().item():.3g}"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "store"
        directory.mkdir()
        for n in (2, 3):
            url = (Path(tmp) / f"init-{n}").as_uri()
            mp.spawn(worker, (n, directory, url), nprocs=n)
            if n == 2:
                replica = directory.parent / "replica"
                replica.mkdir()
                source = Store(directory)
                source.replicate(1, replica)
                source.drop(1)
                source.gc()
                # The restarted group has no access to the original step-5
                # manifest. Omit two real payloads from its independent copy.
                for f in sorted(replica.glob("?" * 64))[:2]:
                    f.unlink()
                report = Store(replica).audit(1)
                assert report["damaged"] and report["repairable"]
        assert Store(replica).repair(1) == 2
        Store(replica).verify(1)
    print("PASS degraded replica, 2 column shards -> 3 row shards, Adam step 5 -> 12")
