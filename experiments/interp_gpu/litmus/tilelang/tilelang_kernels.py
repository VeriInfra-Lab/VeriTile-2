"""Runnable TileLang (35850c06) kernel factories for S8.3 rows TL-01..TL-10 (Refs #281).

Zero top-level `tilelang` or `torch` imports so CPU-only tests can parse, inspect,
and mock every factory without GPU packages. The harness supplies the installed
`tilelang.language` module object as `T` (resolved via `importlib.import_module`).
"""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class TileLangKernelSpec:
    """Execution specification for one single-GPU TileLang litmus row."""

    row_id: str
    builder: Callable
    output_width: int
    mode: str  # "single_out" | "pipeline3" | "parallel2" | "acc_rmw"


def build_tl01(T):
    """TL-01: T.ws(1) TMA-copies 64B (16 x int32, A[0]=42) + arrives; T.ws(0) waits parity and reads."""

    @T.prim_func
    def tl01_ws_mbarrier_tma(
        A: T.Tensor((16,), "int32"),
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=256):
            smem = T.alloc_shared((16,), "int32")
            mbars = T.alloc_barrier([128])
            with T.ws(1):
                T.tma_copy(A[0:16], smem[0:16], barrier=mbars[0])
                T.mbarrier_arrive(mbarrier=mbars[0])
            with T.ws(0):
                T.mbarrier_wait_parity(mbarrier=mbars[0], parity=0)
                if T.get_thread_binding() == 0:
                    out[0] = smem[0]

    return tl01_ws_mbarrier_tma


def build_tl02(T):
    """TL-02 (UB): T.ws(1) stores 42 to smem and arrives; T.ws(0) reads smem without waiting."""

    @T.prim_func
    def tl02_ws_missing_wait(
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=256):
            smem = T.alloc_shared((16,), "int32")
            mbars = T.alloc_barrier([128])
            if T.get_thread_binding() == 0:
                smem[0] = 0
            T.sync_threads()
            with T.ws(1):
                if T.get_thread_binding() == 128:
                    smem[0] = 42
                T.mbarrier_arrive(mbarrier=mbars[0])
            with T.ws(0):
                if T.get_thread_binding() == 0:
                    out[0] = smem[0]

    return tl02_ws_missing_wait


def build_tl03(T):
    """TL-03 (UB): producer lane 128 stores smem without arriving; sibling lane 129 arrives early."""

    @T.prim_func
    def tl03_ws_missing_arrive(
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=256):
            smem = T.alloc_shared((16,), "int32")
            mbars = T.alloc_barrier([1])
            if T.get_thread_binding() == 0:
                smem[0] = 0
            T.sync_threads()
            with T.ws(1):
                tx = T.get_thread_binding()
                if tx == 128:
                    smem[0] = 42
                if tx == 129:
                    T.mbarrier_arrive(mbarrier=mbars[0])
            with T.ws(0):
                T.mbarrier_wait_parity(mbarrier=mbars[0], parity=0)
                if T.get_thread_binding() == 0:
                    out[0] = smem[0]

    return tl03_ws_missing_arrive


def build_tl04(T):
    """TL-04: 2-stage double-buffered handover across 3 iterations (ko=0,1,2) with full/empty barriers."""

    @T.prim_func
    def tl04_pipelined_2stage_safe(
        vals: T.Tensor((3,), "int32"),
        out: T.Tensor((3,), "int32"),
    ):
        with T.Kernel(1, threads=256):
            smem = T.alloc_shared((2, 16), "int32")
            mbars = T.alloc_barrier([128, 128, 128, 128])
            for ko in T.serial(3):
                stage = ko % 2
                phase = (ko // 2) % 2
                with T.ws(1):
                    T.mbarrier_wait_parity(mbarrier=mbars[stage + 2], parity=phase ^ 1)
                    if T.get_thread_binding() == 128:
                        smem[stage, 0] = vals[ko]
                    T.mbarrier_arrive(mbarrier=mbars[stage])
                with T.ws(0):
                    T.mbarrier_wait_parity(mbarrier=mbars[stage], parity=phase)
                    if T.get_thread_binding() == 0:
                        out[ko] = smem[stage, 0]
                    T.mbarrier_arrive(mbarrier=mbars[stage + 2])

    return tl04_pipelined_2stage_safe


def build_tl05(T):
    """TL-05 (UB): 2-stage pipeline omitting empty-barrier wait before reusing stage 0 at ko=2."""

    @T.prim_func
    def tl05_pipelined_missing_empty_wait(
        vals: T.Tensor((3,), "int32"),
        out: T.Tensor((3,), "int32"),
    ):
        with T.Kernel(1, threads=256):
            smem = T.alloc_shared((2, 16), "int32")
            mbars = T.alloc_barrier([128, 128, 128, 128])
            for ko in T.serial(3):
                stage = ko % 2
                phase = (ko // 2) % 2
                with T.ws(1):
                    if T.get_thread_binding() == 128:
                        smem[stage, 0] = vals[ko]
                    T.mbarrier_arrive(mbarrier=mbars[stage])
                with T.ws(0):
                    T.mbarrier_wait_parity(mbarrier=mbars[stage], parity=phase)
                    if T.get_thread_binding() == 0:
                        out[ko] = smem[stage, 0]
                    T.mbarrier_arrive(mbarrier=mbars[stage + 2])

    return tl05_pipelined_missing_empty_wait


def build_tl06(T):
    """TL-06: T.Parallel disjoint lanes execute B[i] = A[i] + 1 for A = [10, 20]."""

    @T.prim_func
    def tl06_parallel_disjoint(
        A: T.Tensor((2,), "int32"),
        B: T.Tensor((2,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(2):
                B[i] = A[i] + 1

    return tl06_parallel_disjoint


def build_tl07(T):
    """TL-07 (UB): T.Parallel aliased lanes write conflicting values A[i] to C[0]."""

    @T.prim_func
    def tl07_parallel_aliased(
        A: T.Tensor((2,), "int32"),
        C: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(2):
                C[0] = A[i]

    return tl07_parallel_aliased


def build_tl08(T):
    """TL-08: two CTAs execute T.atomic_add(acc[0], 3) and T.atomic_add(acc[0], 7) from acc=2."""

    @T.prim_func
    def tl08_atomic_add_cross_cta(
        acc: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(2, threads=32) as bx:
            if T.get_thread_binding() == 0:
                if bx == 0:
                    T.atomic_add(acc[0], 3)
                else:
                    T.atomic_add(acc[0], 7)

    return tl08_atomic_add_cross_cta


def build_tl09(T):
    """TL-09 (UB): two CTAs perform plain non-atomic load-add-store on acc[0] (init 2, deltas 3 & 7)."""

    @T.prim_func
    def tl09_plain_rmw_cross_cta(
        acc: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(2, threads=32) as bx:
            if T.get_thread_binding() == 0:
                v = T.alloc_var("int32")
                v = acc[0]
                if bx == 0:
                    acc[0] = v + 3
                else:
                    acc[0] = v + 7

    return tl09_plain_rmw_cross_cta


def build_tl10(T):
    """TL-10: thread 0 stores 42 to smem[0]; CTA calls T.sync_threads(); thread 1 reads smem[0]."""

    @T.prim_func
    def tl10_sync_threads(
        out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=64):
            smem = T.alloc_shared((16,), "int32")
            tx = T.get_thread_binding()
            if tx == 0:
                smem[0] = 42
            T.sync_threads()
            if tx == 1:
                out[0] = smem[0]

    return tl10_sync_threads


TILELANG_SPECS: dict[str, TileLangKernelSpec] = {
    "TL-01": TileLangKernelSpec("TL-01", build_tl01, 1, "tma_single_out"),
    "TL-02": TileLangKernelSpec("TL-02", build_tl02, 1, "single_out"),
    "TL-03": TileLangKernelSpec("TL-03", build_tl03, 1, "single_out"),
    "TL-04": TileLangKernelSpec("TL-04", build_tl04, 3, "pipeline3"),
    "TL-05": TileLangKernelSpec("TL-05", build_tl05, 3, "pipeline3"),
    "TL-06": TileLangKernelSpec("TL-06", build_tl06, 2, "parallel2"),
    "TL-07": TileLangKernelSpec("TL-07", build_tl07, 1, "parallel_alias"),
    "TL-08": TileLangKernelSpec("TL-08", build_tl08, 1, "acc_rmw"),
    "TL-09": TileLangKernelSpec("TL-09", build_tl09, 1, "acc_rmw"),
    "TL-10": TileLangKernelSpec("TL-10", build_tl10, 1, "single_out"),
}
