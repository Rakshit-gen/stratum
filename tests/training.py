"""Run two independent Gloo groups. No rank gathers the weight or Adam slots."""

import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from stratum import Store

N = 23
SLOTS = ["exp_avg", "exp_avg_sq"]
SCHEMA = {k: {"shape": [N], "dtype": "float64"} for k in ["weight", *SLOTS]}
SCHEMA["step"] = {"shape": [], "dtype": "float32"}


def worker(rank, world, path, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    store = Store(path)
    start, end = rank * N // world, (rank + 1) * N // world
    columns = torch.arange(start, end, dtype=torch.float64)
    weight = torch.nn.Parameter(columns / N)
    opt = torch.optim.Adam([weight], lr=0.01, foreach=False)
    state = opt.state[weight]

    def views(w, slots):
        return [("weight", start, w)] + [(k, start, slots[k]) for k in SLOTS]

    def save(epoch):
        if rank == 0:
            assert store.begin(world, SCHEMA, 32) == epoch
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
        store.restore(epoch, views(w, slots) + [("step", 0, slots["step"])])

    if world == 3:
        restore(1, weight, state)
        assert state["step"].item() == 5
    for step in range(0 if world == 2 else 5, 12):
        opt.zero_grad()
        rows = torch.arange(8, dtype=torch.float64) + step * 8
        x = torch.cos((rows[:, None] + 1) * (columns + 1) / 17)
        local = x @ weight
        total = local.detach().clone()
        dist.all_reduce(total)
        # d(sum of partial logits)/d(local logit) = 1.
        prediction = total + (local - local.detach())
        loss = (prediction - torch.sin(rows)).square().mean()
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
    print("PASS 2 -> 3, Adam step 5 -> 12")
