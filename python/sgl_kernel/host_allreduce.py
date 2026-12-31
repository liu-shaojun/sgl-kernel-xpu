"""TP2 bf16 all-reduce through pinned host memory, for two Xe2 GPUs without peer
access (``sgl_kernel::host_allreduce``, src/sycl/HostAllReduceXe20.cpp).

Both ranks map one /dev/shm file and import it into their Level Zero driver; each
rank owns half: two data slots of ``slot_bytes`` and two 64-byte flag words.
"""

import logging
import mmap
import os
from typing import Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

DEFAULT_SLOT_BYTES = 32 << 20
_FLAG_BYTES = 128


class HostAllReduce:
    """Construction is collective over ``group`` (two ranks); every later
    ``all_reduce`` must be called by both ranks in the same order with tensors of
    the same size, eagerly or from captured graphs (replayed by both ranks alike)."""

    def __init__(self, group, tag: str, slot_bytes: int = DEFAULT_SLOT_BYTES):
        import ctypes

        from sgl_kernel.monokernel.qwen4.ops import _ZeImport

        if dist.get_world_size(group) != 2:
            raise ValueError("HostAllReduce needs exactly two ranks")
        self.rank = dist.get_rank(group)
        self.slot_bytes = slot_bytes
        rank_bytes = 2 * slot_bytes + _FLAG_BYTES
        total = 2 * rank_bytes
        path = "/dev/shm/sgl-host-ar-%d-%s" % (os.getppid(), tag)
        if self.rank == 0:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, total)
            os.close(fd)
        dist.barrier(group=group)
        fd = os.open(path, os.O_RDWR)
        try:
            self._map = mmap.mmap(fd, total, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        dist.barrier(group=group)
        if self.rank == 0:
            os.unlink(path)
        self._base = ctypes.addressof(ctypes.c_char.from_buffer(self._map))
        self._ze = _ZeImport()
        self._ze.import_ptr(self._base, total)
        self.own = self._base + self.rank * rank_bytes
        self.peer = self._base + (1 - self.rank) * rank_bytes
        self.seq = 0  # host count of calls, for messages; the kernels number calls on the device
        # The calls' sequence counter (advanced by the kernels, so captured graphs replay
        # with fresh numbers). Made here, before any graph capture.
        self._counter = torch.zeros(1, dtype=torch.int32, device=torch.device("xpu", torch.xpu.current_device()))
        # Error words of the two flag lines (word 8, then the peer flag seen in word 9),
        # written by a get kernel whose wait for the peer ran out of polls.
        self._err = [
            (ctypes.c_uint32 * 2).from_address(self.own + 2 * slot_bytes + i * 64 + 32)
            for i in range(2)
        ]
        dist.barrier(group=group)
        logger.info("host all-reduce ready (rank %d, slot %d MiB)", self.rank, slot_bytes >> 20)

    def fits(self, x: torch.Tensor) -> bool:
        return x.dtype == torch.bfloat16 and x.numel() * 2 <= self.slot_bytes

    def _raise_on_timeout(self) -> None:
        for err in self._err:
            if err[0] != 0:
                raise RuntimeError(
                    "host all-reduce (rank %d): the wait of call seq=%d for the peer gave "
                    "up (peer flag %d, %d host calls so far); the ranks diverged or the peer "
                    "stalled" % (self.rank, err[0], err[1], self.seq)
                )

    def all_reduce(self, x: torch.Tensor) -> None:
        """In place; ``x`` is a bf16 XPU tensor that ``fits``."""
        n = x.numel()
        if n == 0:
            return
        self._raise_on_timeout()
        self.seq += 1
        if x.is_contiguous() and n % 8 == 0 and x.data_ptr() % 16 == 0:
            torch.ops.sgl_kernel.host_allreduce(x, self._counter, self.own, self.peer, self.slot_bytes)
            return
        tmp = torch.zeros((n + 7) // 8 * 8, dtype=x.dtype, device=x.device)
        tmp[:n].copy_(x.reshape(-1))
        torch.ops.sgl_kernel.host_allreduce(tmp, self._counter, self.own, self.peer, self.slot_bytes)
        x.copy_(tmp[:n].view(x.shape))
