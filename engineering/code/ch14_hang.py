"""Chapter 14: two real processes, and one of them has one batch less."""

import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

BATCHES = {0: 4, 1: 3}  # the last file of rank 1 was shorter
TIMEOUT = timedelta(seconds=5)


# region hang
def worker(rank: int, folder: str, agree: bool) -> None:
    dist.init_process_group(
        "gloo", f"file://{folder}/{agree}", TIMEOUT, world_size=2, rank=rank
    )
    log = (Path(folder) / f"{agree}-{rank}.log").open("w")
    for step in range(max(BATCHES.values())):
        has_batch = torch.tensor(int(step < BATCHES[rank]))
        if agree:  # one extra number: stop together when one rank is empty
            dist.all_reduce(has_batch, op=dist.ReduceOp.MIN)
        if not has_batch:
            break
        try:
            dist.all_reduce(torch.ones(1_000))
            print(f"rank {rank} step {step}: ok", file=log, flush=True)
        except RuntimeError:
            print(
                f"rank {rank} step {step}: all-reduce failed "
                f"(timeout {TIMEOUT.total_seconds():g} s)",
                file=log,
                flush=True,
            )
            break
    print(f"rank {rank} finished", file=log, flush=True)


# endregion


def run(agree: bool) -> list[str]:
    """Start both ranks and return their logs, rank by rank."""
    with tempfile.TemporaryDirectory() as folder:
        mp.start_processes(
            worker, (folder, agree), nprocs=2, start_method="spawn", join=True
        )
        logs = [Path(folder) / f"{agree}-{rank}.log" for rank in (0, 1)]
        return [line for log in logs for line in log.read_text().splitlines()]


def main() -> None:
    for agree in (False, True):
        print("ranks agree before each step" if agree else "ranks do not agree")
        print("\n".join(f"  {line}" for line in run(agree)))


if __name__ == "__main__":
    main()
