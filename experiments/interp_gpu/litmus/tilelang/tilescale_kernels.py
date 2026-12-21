"""Runnable TileScale (71e71457) kernel factories for S8.3 rows TS-01..TS-10 (Refs #281).

Zero top-level `tilelang` or `torch` imports so CPU-only tests can parse, inspect,
and mock every factory without GPU packages. The harness supplies the installed
`tilelang.language` module object as `T` (resolved via `importlib.import_module`).

API pin notes (`71e71457d40ed6e6a2dad297936bfdbff21d104b`):
- Peer memory ops use CUDA IPC / VMM mappings and do not call NVSHMEM (E-TS1).
- `T.atom_add(target, value, scope="gpu", sem="relaxed")` is the distributed
  `uint32` atomic-add intrinsic supporting `gpu` or `sys` scope with `relaxed`,
  `acquire`, `release`, or `acq_rel` semantics (E-TS5;
  `tilelang/language/distributed/comm.py:122-126`,
  `docs/distributed_api_reference.md:216,219-221`). It takes no `dst_pe`
  parameter and lowers directly to `tl::ptx_atom_add_<sem>_<scope>`
  (`src/cuda/codegen/codegen_cuda.cc:2678-2686`,
  `src/tl_templates/cuda/distributed/atomic.h:74-81`). For cross-rank `TS-09`,
  the harness allocates `acc` via `tilelang.tensor(..., allocator=allocator,
  return_peers=True)` (`docs/distributed_api_reference.md:155-161`,
  `tilelang/distributed/tensor.py:8-34`,
  `tilelang/distributed/allocator.py:670-686`) and passes rank 1's peer-mapped
  view `acc_peers[1]` to both ranks.
- `T.wait_eq` / `T.wait_ge` accept `scope="sys"` and `semantics="acquire"` (E-TS6).
- `TS-04`: `71e71457` has no NVSHMEM `barrier_all` (E-TS1) and `T.barrier_blocks`
  omits an exit acquire fence (E-TS8); `build_ts04` uses the intra-node symmetric
  release+acquire barrier (`T.barrier_blocks(barrier)` + `T.fence_sys()` +
  `T.sync_threads()`).
- `TS-03` (`build_ts03`): requires 3 ranks and NVSHMEM `put`/`quiet`/signal; the
  factory is provided and unit-tested here, while `TS-03` is explicitly deferred
  from the 2-GPU `litmus-tilescale-001` / `litmus-tilescale-002` batches
  (GpuExchangeProtocol.md §9).
"""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class TileScaleKernelSpec:
    """Execution specification for one multi-rank TileScale litmus row."""

    row_id: str
    builder: Callable
    ranks: int
    mode: str
    batch_runnable: bool = True


def build_ts01(T):
    """TS-01: Rank 0 puts 42 via T.put_block + T.st(sys, release); Rank 1 T.wait_eq(sys, acquire) + load."""

    @T.prim_func
    def ts01_put_block_wait_eq(
        src: T.Tensor((1,), "int32"),
        dst: T.Tensor((1,), "int32"),
        flag: T.Tensor((1,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if rank == 0:
                T.put_block(T.address_of(src[0]), T.address_of(dst[0]), 1, 1)
                T.sync_threads()
                if tx == 0:
                    T.st(flag[0], 1, scope="sys", sem="release", dst_pe=1)
            elif rank == 1:
                if tx == 0:
                    T.wait_eq(flag[0], 1, scope="sys", semantics="acquire")
                    v = T.alloc_var("int32")
                    T.ld(dst[0], v)
                    out[0] = v

    return ts01_put_block_wait_eq


def build_ts02(T):
    """TS-02 (UB): Rank 0 puts 42 via T.put_block + T.st(sys, release); Rank 1 omits T.wait_eq."""

    @T.prim_func
    def ts02_put_block_missing_wait(
        src: T.Tensor((1,), "int32"),
        dst: T.Tensor((1,), "int32"),
        flag: T.Tensor((1,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if rank == 0:
                T.put_block(T.address_of(src[0]), T.address_of(dst[0]), 1, 1)
                T.sync_threads()
                if tx == 0:
                    T.st(flag[0], 1, scope="sys", sem="release", dst_pe=1)
            elif rank == 1:
                if tx == 0:
                    v = T.alloc_var("int32")
                    T.ld(dst[0], v)
                    out[0] = v

    return ts02_put_block_missing_wait


def build_ts03(T):
    """TS-03 (D2, 3 ranks, deferred from 2-GPU batch): Rank 0 puts to rank 1 & signals rank 2; rank 2 T.get_block."""

    @T.prim_func
    def ts03_get_block_third_rank(
        src: T.Tensor((1,), "int32"),
        buf: T.Tensor((1,), "int32"),
        sig: T.Tensor((1,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if rank == 0:
                T.put_block(T.address_of(src[0]), T.address_of(buf[0]), 1, 1)
                T.fence_sys()
                T.sync_threads()
                if tx == 0:
                    T.st(sig[0], 1, scope="sys", sem="release", dst_pe=2)
            elif rank == 2:
                if tx == 0:
                    T.wait_eq(sig[0], 1, scope="sys", semantics="acquire")
                T.sync_threads()
                T.get_block(T.address_of(buf[0]), T.address_of(out[0]), 1, 1)

    return ts03_get_block_third_rank


def build_ts04(T):
    """TS-04: Symmetric 2-rank exchange with release+acquire barrier (T.barrier_blocks + T.fence_sys)."""

    @T.prim_func
    def ts04_symmetric_barrier(
        buf: T.Tensor((1,), "int32"),
        barrier: T.Tensor((2,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if tx == 0:
                if rank == 0:
                    T.st(buf[0], 42, dst_pe=1)
                else:
                    T.st(buf[0], 77, dst_pe=0)
            T.sync_threads()
            T.barrier_blocks(barrier)
            T.fence_sys()
            T.sync_threads()
            if tx == 0:
                v = T.alloc_var("int32")
                T.ld(buf[0], v)
                out[0] = v

    return ts04_symmetric_barrier


def build_ts05(T):
    """TS-05 (UB): Rank 0 stores 42 to rank 1 buf; both pass unordered T.sync_blocks; rank 1 loads."""

    @T.prim_func
    def ts05_sync_blocks_unordered(
        buf: T.Tensor((1,), "int32"),
        barrier: T.Tensor((2,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if rank == 0 and tx == 0:
                T.st(buf[0], 42, dst_pe=1)
            T.sync_threads()
            T.sync_blocks(barrier)
            if rank == 1 and tx == 0:
                v = T.alloc_var("int32")
                T.ld(buf[0], v)
                out[0] = v

    return ts05_sync_blocks_unordered


def build_ts06(T):
    """TS-06 (UB): Rank 0 writes 11, releases flag, overwrites 99 without reuse barrier; rank 1 wait_ge + load."""

    @T.prim_func
    def ts06_missing_reuse_barrier(
        buf: T.Tensor((1,), "int32"),
        flag: T.Tensor((1,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if rank == 0 and tx == 0:
                T.st(buf[0], 11, dst_pe=1)
                T.st(flag[0], 1, scope="sys", sem="release", dst_pe=1)
                T.st(buf[0], 99, dst_pe=1)
            elif rank == 1 and tx == 0:
                T.wait_ge(flag[0], 1, scope="sys", semantics="acquire")
                v = T.alloc_var("int32")
                T.ld(buf[0], v)
                out[0] = v

    return ts06_missing_reuse_barrier


def build_ts07(T):
    """TS-07: Scoped T.st(sys, release) and T.ld(sys, acquire) spin message passing."""

    @T.prim_func
    def ts07_scoped_st_ld_rel_acq(
        data: T.Tensor((1,), "int32"),
        flag: T.Tensor((1,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if rank == 0 and tx == 0:
                T.st(data[0], 42, dst_pe=1)
                T.st(flag[0], 1, scope="sys", sem="release", dst_pe=1)
            elif rank == 1 and tx == 0:
                f = T.alloc_var("int32")
                f = 0
                while f != 1:
                    T.ld(flag[0], f, scope="sys", sem="acquire")
                v = T.alloc_var("int32")
                T.ld(data[0], v)
                out[0] = v

    return ts07_scoped_st_ld_rel_acq


def build_ts08(T):
    """TS-08 (UB): Weakened T.st(sys, relaxed) flag with T.wait_eq(sys, acquire) breaks message passing."""

    @T.prim_func
    def ts08_relaxed_flag_store(
        data: T.Tensor((1,), "int32"),
        flag: T.Tensor((1,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if rank == 0 and tx == 0:
                T.st(data[0], 42, dst_pe=1)
                T.st(flag[0], 1, scope="sys", sem="relaxed", dst_pe=1)
            elif rank == 1 and tx == 0:
                T.wait_eq(flag[0], 1, scope="sys", semantics="acquire")
                v = T.alloc_var("int32")
                T.ld(data[0], v)
                out[0] = v

    return ts08_relaxed_flag_store


def build_ts08_relaxed_load(T):
    """TS-08 companion (UB): Release flag store paired with T.ld(sys, relaxed) spin."""

    @T.prim_func
    def ts08_relaxed_flag_load(
        data: T.Tensor((1,), "int32"),
        flag: T.Tensor((1,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if rank == 0 and tx == 0:
                T.st(data[0], 42, dst_pe=1)
                T.st(flag[0], 1, scope="sys", sem="release", dst_pe=1)
            elif rank == 1 and tx == 0:
                f = T.alloc_var("int32")
                f = 0
                while f != 1:
                    T.ld(flag[0], f, scope="sys", sem="relaxed")
                v = T.alloc_var("int32")
                T.ld(data[0], v)
                out[0] = v

    return ts08_relaxed_flag_load


def build_ts09(T):
    """TS-09: Cross-rank T.atom_add(sys, acq_rel) on rank 1 uint32 acc (init 2, deltas 3 & 7).

    TileScale `71e71457d40ed6e6a2dad297936bfdbff21d104b` citations:
    - `tilelang/language/distributed/comm.py:122-126` and
      `docs/distributed_api_reference.md:216,219-221`:
      `T.atom_add(target, value, scope="gpu", sem="relaxed")` has no `dst_pe`
      parameter and returns `uint32`.
    - `src/op/builtin.cc:598-599`, `src/cuda/codegen/codegen_cuda.cc:2678-2686`,
      and `src/tl_templates/cuda/distributed/atomic.h:74-81`: lowers
      `T.atom_add(acc[0], delta, scope="sys", sem="acq_rel")` to
      `tl::ptx_atom_add_acq_rel_sys` (`atom.add.acq_rel.sys.global.u32`).
    - `docs/distributed_api_reference.md:155-161`,
      `tilelang/distributed/tensor.py:8-34`, and
      `tilelang/distributed/allocator.py:670-686`: peer addressing uses
      `tilelang.tensor((1,), torch.uint32, allocator=allocator, return_peers=True)`
      so both ranks pass rank 1's peer-mapped tensor view `acc_peers[1]` as `acc`.
    - `examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:42,70`:
      assigns the `uint32` return value into a 1-element `T.alloc_local` buffer.
    """

    @T.prim_func
    def ts09_atom_add_sys(
        acc: T.Tensor((1,), "uint32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            prev = T.alloc_local((1,), "uint32")
            if tx == 0:
                if rank == 0:
                    prev[0] = T.atom_add(acc[0], 3, scope="sys", sem="acq_rel")
                elif rank == 1:
                    prev[0] = T.atom_add(acc[0], 7, scope="sys", sem="acq_rel")

    return ts09_atom_add_sys


def build_ts10(T):
    """TS-10 (UB): Plain weak remote RMW (T.ld/T.st sem='weak') on rank 1 acc (init 2, deltas 3 & 7)."""

    @T.prim_func
    def ts10_weak_rmw(
        acc: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            rank = T.get_rank()
            tx = T.get_thread_binding()
            if tx == 0:
                v = T.alloc_var("int32")
                if rank == 0:
                    T.ld(acc[0], v, sem="weak", src_pe=1)
                    T.st(acc[0], v + 3, sem="weak", dst_pe=1)
                elif rank == 1:
                    T.ld(acc[0], v, sem="weak")
                    T.st(acc[0], v + 7, sem="weak")

    return ts10_weak_rmw


TILESCALE_SPECS: dict[str, TileScaleKernelSpec] = {
    "TS-01": TileScaleKernelSpec("TS-01", build_ts01, 2, "put_flag_out"),
    "TS-02": TileScaleKernelSpec("TS-02", build_ts02, 2, "put_flag_out"),
    "TS-03": TileScaleKernelSpec("TS-03", build_ts03, 3, "third_rank_get", batch_runnable=False),
    "TS-04": TileScaleKernelSpec("TS-04", build_ts04, 2, "barrier_both_ranks"),
    "TS-05": TileScaleKernelSpec("TS-05", build_ts05, 2, "barrier_rank1"),
    "TS-06": TileScaleKernelSpec("TS-06", build_ts06, 2, "data_flag_out"),
    "TS-07": TileScaleKernelSpec("TS-07", build_ts07, 2, "data_flag_out"),
    "TS-08": TileScaleKernelSpec("TS-08", build_ts08, 2, "data_flag_out"),
    "TS-09": TileScaleKernelSpec("TS-09", build_ts09, 2, "acc_atom_add_u32"),
    "TS-10": TileScaleKernelSpec("TS-10", build_ts10, 2, "acc_weak_rmw_i32"),
}
