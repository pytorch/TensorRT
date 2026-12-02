"""Real two-process Gloo exchange test; no TensorRT/NCCL claims."""

from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from moe_ep_a2a_wrapper import RefMoE, md, shard_moe_block
from moe_kernel_lab.packed import install_packed_experts
from moe_kernel_lab.routing import install_indexed_routing


def check(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=Path(rendezvous).as_uri(), world_size=2, rank=rank
    )
    try:
        md.set_config(2, rank, dist.group.WORLD.group_name)
        torch.manual_seed(13)
        reference = RefMoE(7, 9, 4, 2).eval()
        # Random and maximally skewed routing both cross actual process boundaries.
        for skewed in (False, True):
            if skewed:
                reference.gate.weight.data.zero_()
            sample = torch.randn(1, 6, 7)
            for variant in ("loop", "packed", "indexed"):
                wrapped = shard_moe_block(reference, 2, rank).eval()
                if variant != "loop":
                    install_packed_experts(wrapped)
                if variant == "indexed":
                    install_indexed_routing(wrapped)
                with torch.no_grad():
                    expected = reference(sample)
                    torch.testing.assert_close(wrapped(sample)[0], expected)
                    exported = torch.export.export(wrapped, (sample,))
                    targets = [
                        str(n.target)
                        for n in exported.graph.nodes
                        if n.op == "call_function"
                    ]
                    assert sum("all_to_all_single" in name for name in targets) == 2
                    assert (
                        sum("all_gather_into_tensor" in name for name in targets) == 1
                    )
                    torch.testing.assert_close(exported.module()(sample)[0], expected)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(check, args=(sys.argv[1],), nprocs=2, join=True)
