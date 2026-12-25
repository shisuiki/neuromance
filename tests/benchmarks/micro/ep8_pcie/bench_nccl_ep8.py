#!/usr/bin/env python3
"""NCCL 8-GPU All-to-All & AllReduce baseline over PEX88096 for comparison against custom P2P DirectPush."""
import os, time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29517"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)

    H = 2048
    if rank == 0:
        print("\n=== NCCL 8-GPU Baseline (all_reduce vs all_to_all topk=8) ===")
        print(f"  {'M_tot':>6s} | {'AllReduce_us':>12s} {'40L(ms)':>8s} | {'A2A_2x(us)':>12s} {'40L(ms)':>8s}")

    for M in (8, 16, 32, 64, 128, 512, 2048):
        x = torch.randn(M, H, device=f"cuda:{rank}", dtype=torch.float16)
        # All-to-All with top_k=8: each GPU sends M/8 * 8 = M tokens total (distributed across 8 ranks)
        a_in = torch.randn(max(8, M), H, device=f"cuda:{rank}", dtype=torch.float16)
        a_out = torch.empty_like(a_in)

        iters = 200 if M <= 128 else 60
        for _ in range(20):
            dist.all_reduce(x)
            dist.all_to_all_single(a_out, a_in)
        torch.cuda.synchronize()
        dist.barrier()

        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        ar_us = (time.perf_counter() - t0) * 1e6 / iters

        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_to_all_single(a_out, a_in)
            dist.all_to_all_single(a_in, a_out)
        torch.cuda.synchronize()
        a2a_us = (time.perf_counter() - t0) * 1e6 / iters

        if rank == 0:
            print(f"  {M:6d} | {ar_us:12.2f} {ar_us*40/1000:8.2f} | {a2a_us:12.2f} {a2a_us*40/1000:8.2f}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(8,), nprocs=8, join=True)
