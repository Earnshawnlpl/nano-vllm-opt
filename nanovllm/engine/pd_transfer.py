"""Compact handoff of live KV positions between independent paged caches."""

from contextlib import contextmanager, nullcontext
from multiprocessing.shared_memory import SharedMemory

import torch
import torch.distributed as dist


def cache_views(runner):
    """Expose raw storage as [K/V, layer, physical slot, ...] byte views.

    This also covers float8, which lacks some PyTorch indexing kernels. Scale
    storage travels alongside the corresponding data, without requantization.
    """
    tensors = [runner.kv_cache]
    if runner.kv_scales is not None:
        tensors.append(runner.kv_scales)
    return [tensor.flatten(2, 3).view(torch.uint8) for tensor in tensors]


def bytes_per_token(views):
    return sum(view.numel() // view.size(2) for view in views)


def prompt_slots(seqs, block_size):
    # Neither an unfinished page's tail nor the newly sampled ID has valid KV.
    slots = []
    for seq in seqs:
        left = seq.num_prompt_tokens
        for page in seq.block_table:
            count = min(left, block_size)
            start = page * block_size
            slots.extend(range(start, start + count))
            left -= count
        if left:
            raise ValueError("Incomplete page table at PD handoff")
    return slots


@contextmanager
def transfer_buffer(name, size):
    """Pin this process's shared mapping if CUDA permits it, else stage locally."""
    mapping = SharedMemory(name=name)
    shared = torch.frombuffer(mapping.buf, dtype=torch.uint8, count=size)
    runtime = torch.cuda.cudart()
    pinned = False
    try:
        pinned = int(runtime.cudaHostRegister(shared.data_ptr(), size, 1)) == 0
        if pinned:
            yield shared, None
        else:
            # A pageable mapping is still valid for local IPC on restricted hosts.
            yield shared, torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
    finally:
        if pinned:
            torch.cuda.check_error(runtime.cudaHostUnregister(shared.data_ptr()))
        mapping.close()


def transfer_views(views, slots, host, *, receive, verify=False, group=None):
    """Gather/scatter with bounded temporary storage and the same wire order on P/D."""
    offset = 0
    # Bound temporary GPU memory even when the configured prompt budget is large.
    for chunk in slots.split(256):
        for view in views:
            shape = (view.size(0), view.size(1), chunk.numel(), *view.shape[3:])
            size = chunk.numel() * (view.numel() // view.size(2))
            if group is None:
                segment = host.narrow(0, offset, size).view(shape)
            if receive:
                if group is None:
                    incoming = segment.to(device=view.device, non_blocking=True)
                else:
                    incoming = torch.empty(shape, dtype=torch.uint8, device=view.device)
                    group.recv([incoming], 0, 0).wait()
                view.index_copy_(2, chunk, incoming)
                if verify and not torch.equal(view.index_select(2, chunk), incoming):
                    raise RuntimeError("PD verification failed after GPU page remapping")
            else:
                outgoing = view.index_select(2, chunk)
                if group is None:
                    segment.copy_(outgoing, non_blocking=True)
                else:
                    group.send([outgoing], 1, 0).wait()
            offset += size
    if group is None and offset != host.numel():
        raise ValueError("PD cache payload size mismatch")
    return offset


class CacheTransport:
    def __init__(self, runner, rendezvous=None):
        self.views = cache_views(runner)
        self.block_size = runner.block_size
        self.bytes_per_token = bytes_per_token(self.views)
        self.stream = torch.cuda.Stream()
        self.rendezvous = rendezvous
        self.group = None

    def close(self):
        if self.group is not None:
            self.group.shutdown()

    def copy(self, slot_name, seqs, *, receive, verify=False):
        slots = prompt_slots(seqs, self.block_size)
        nbytes = self.bytes_per_token * len(slots)
        if not nbytes:
            return 0
        # This communicator is distinct from the workers' singleton TP groups.
        # Initialize it lazily, after both workers have finished starting up.
        if self.rendezvous and self.group is None:
            store = dist.FileStore(self.rendezvous, 2)
            self.group = dist.ProcessGroupNCCL(store, int(receive), 2)
        buffer = nullcontext((None, None)) if self.rendezvous else transfer_buffer(slot_name, nbytes)
        with buffer as (shared, staging):
            host = shared if staging is None else staging
            if receive and staging is not None:
                staging.copy_(shared)
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                indices = torch.tensor(slots, dtype=torch.long, device=self.views[0].device)
                transferred = transfer_views(self.views, indices, host, receive=receive,
                                             verify=verify, group=self.group)
            # Release P's pages and acknowledge D's slot only after the copy is complete.
            self.stream.synchronize()
            if not receive and staging is not None:
                shared.copy_(staging)
        return transferred
