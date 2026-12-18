"""TileScale GPU litmus kernels for DeepEP `T.barrier_blocks` exit acquire (Issue #2132).

Reproduces the LIT-b11 shape (`tests/dist_litmus/b11_barrier_blocks_then_load.py`,
K23 `DD:70` / `DD:99`, K24 `DD:208`) directly on the pinned TileScale `9ba8a605`
`tl::barrier_blocks` CUDA template (`src/tl_templates/cuda/sync.h:156-185`):

- Writer (`rank == writer_rank`, `bx == 0`): performs plain peer stores
  `T.st(payload[trial, idx], expected_val, dst_pe=peer)` (default weak global
  store, matching `DD:66` and `DD:68`), then enters `T.barrier_blocks(handoff_barrier)`
  (entry `memory_fence_sys()`, `atomicAdd_system`/`atomicSub_system`,
  `ld_volatile_global` spin, plain exit with no acquire fence).
- Reader (`rank != writer_rank`, `bx == 0`): leaves `T.barrier_blocks(handoff_barrier)`
  and immediately performs plain loads `captured[trial, idx] = payload[trial, idx]`
  with no extra fence in the plain-exit variants, or after an explicit
  `T.fence_sys()` + `T.sync_threads()` in the acquire-exit control variants.

Five explicit `@T.prim_func` factories (zero parse-time branch ambiguity):

1. `build_lit_b11_direct_plain_exit`:
   1 CTA per rank; direct LIT-b11 shape with `T.barrier_blocks` and plain exit.
2. `build_lit_b11_direct_acquire_exit_control`:
   Identical to (1), plus `T.fence_sys()` + `T.sync_threads()` after `T.barrier_blocks`.
3. `build_lit_b11_l1_stress_plain_exit`:
   Same `bx == 0` `T.barrier_blocks` plain-exit protocol, plus co-resident
   helper CTAs (`bx >= 1`, reader rank only) that continuously load ONLY the
   read-only sector anchor word (`idx % 8 == 0`, word 0 of each 32-byte L1
   sector; never written by either rank) to re-populate reader SM L1 after
   `barrier_blocks`'s entry `memory_fence_sys()`, paired with a deterministic
   per-trial writer arrival stagger `(trial % 32) * writer_delay_step`.
4. `build_lit_b11_l1_stress_acquire_exit_control`:
   Identical to (3), plus `T.fence_sys()` + `T.sync_threads()` after `T.barrier_blocks`.
5. `build_lit_b11_l1_stress_sync_blocks_control`:
   Identical to (3), except `handoff_barrier` uses `T.sync_blocks`
   (`tl::barrier_blocks<false>`, no entry or exit fence) as a sensitivity control.

This module performs no top-level `tilelang` or `torch` imports so CPU-only
tests can inspect its AST and verify generated-CUDA invariants without GPU packages.
"""
import re

_BARRIER_BLOCKS_RE = re.compile(r"\btl::barrier_blocks\s*\(")
_SYNC_BLOCKS_RE = re.compile(r"\btl::barrier_blocks\s*<\s*false\s*>\s*\(")
_FENCE_SYS_RE = re.compile(r"\btl::memory_fence_sys\s*\(")


def build_lit_b11_direct_plain_exit(
    T,
    n_trials,
    n_sectors,
    sector_words,
    threads,
    num_ctas,
    writer_delay_step,
):
    """1-CTA direct LIT-b11 litmus: `T.st` -> `T.barrier_blocks` -> plain load."""
    del num_ctas, writer_delay_step
    total_words = n_sectors * sector_words
    words_per_thread = total_words // threads

    @T.prim_func
    def lit_b11_direct_plain_exit(
        rank: T.int32,
        writer_rank: T.int32,
        write_tag: T.int32,
        payload: T.Tensor((n_trials, total_words), "int32"),
        ready_barrier: T.Tensor((2,), "int32"),
        handoff_barrier: T.Tensor((2,), "int32"),
        warmup_sink: T.Tensor((n_trials, total_words), "int32"),
        captured: T.Tensor((n_trials, total_words), "int32"),
    ):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            peer = 1 - rank

            for trial in T.serial(n_trials):
                if rank != writer_rank:
                    for s in T.serial(words_per_thread):
                        idx = s * threads + tx
                        warmup_sink[trial, idx] = payload[trial, idx]
                T.sync_threads()

                T.barrier_blocks(ready_barrier)
                T.fence_sys()
                T.sync_threads()

                if rank == writer_rank:
                    for s in T.serial(words_per_thread):
                        idx = s * threads + tx
                        if idx % sector_words != 0:
                            val = T.alloc_var("int32")
                            val = write_tag + trial * total_words + idx
                            T.st(payload[trial, idx], val, dst_pe=peer)

                T.barrier_blocks(handoff_barrier)

                if rank != writer_rank:
                    for s in T.serial(words_per_thread):
                        idx = s * threads + tx
                        captured[trial, idx] = payload[trial, idx]
                T.sync_threads()

    return lit_b11_direct_plain_exit


def build_lit_b11_direct_acquire_exit_control(
    T,
    n_trials,
    n_sectors,
    sector_words,
    threads,
    num_ctas,
    writer_delay_step,
):
    """1-CTA control: identical to direct plain-exit plus `T.fence_sys()` after barrier exit."""
    del num_ctas, writer_delay_step
    total_words = n_sectors * sector_words
    words_per_thread = total_words // threads

    @T.prim_func
    def lit_b11_direct_acquire_exit_control(
        rank: T.int32,
        writer_rank: T.int32,
        write_tag: T.int32,
        payload: T.Tensor((n_trials, total_words), "int32"),
        ready_barrier: T.Tensor((2,), "int32"),
        handoff_barrier: T.Tensor((2,), "int32"),
        warmup_sink: T.Tensor((n_trials, total_words), "int32"),
        captured: T.Tensor((n_trials, total_words), "int32"),
    ):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            peer = 1 - rank

            for trial in T.serial(n_trials):
                if rank != writer_rank:
                    for s in T.serial(words_per_thread):
                        idx = s * threads + tx
                        warmup_sink[trial, idx] = payload[trial, idx]
                T.sync_threads()

                T.barrier_blocks(ready_barrier)
                T.fence_sys()
                T.sync_threads()

                if rank == writer_rank:
                    for s in T.serial(words_per_thread):
                        idx = s * threads + tx
                        if idx % sector_words != 0:
                            val = T.alloc_var("int32")
                            val = write_tag + trial * total_words + idx
                            T.st(payload[trial, idx], val, dst_pe=peer)

                T.barrier_blocks(handoff_barrier)
                T.fence_sys()
                T.sync_threads()

                if rank != writer_rank:
                    for s in T.serial(words_per_thread):
                        idx = s * threads + tx
                        captured[trial, idx] = payload[trial, idx]
                T.sync_threads()

    return lit_b11_direct_acquire_exit_control


def build_lit_b11_l1_stress_plain_exit(
    T,
    n_trials,
    n_sectors,
    sector_words,
    threads,
    num_ctas,
    writer_delay_step,
):
    """L1-stress LIT-b11 litmus: `T.barrier_blocks` plain exit with non-racing sector-anchor warming."""
    total_words = n_sectors * sector_words
    words_per_thread = total_words // threads

    @T.prim_func
    def lit_b11_l1_stress_plain_exit(
        rank: T.int32,
        writer_rank: T.int32,
        write_tag: T.int32,
        payload: T.Tensor((n_trials, total_words), "int32"),
        ready_barrier: T.Tensor((2,), "int32"),
        handoff_barrier: T.Tensor((2,), "int32"),
        warmup_sink: T.Tensor((n_trials, total_words), "int32"),
        captured: T.Tensor((n_trials, total_words), "int32"),
        trial_progress: T.Tensor((1,), "int32"),
        anchor_sink: T.Tensor((num_ctas, n_sectors), "int32"),
        delay_sink: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(num_ctas, threads=threads) as bx:
            tx = T.get_thread_binding()
            peer = 1 - rank

            if bx == 0:
                for trial in T.serial(n_trials):
                    if rank != writer_rank:
                        for s in T.serial(words_per_thread):
                            idx = s * threads + tx
                            warmup_sink[trial, idx] = payload[trial, idx]
                    T.sync_threads()

                    T.barrier_blocks(ready_barrier)
                    T.fence_sys()
                    T.sync_threads()

                    if rank == writer_rank:
                        delay_steps = (trial % 32) * writer_delay_step
                        spin = T.alloc_var("int32")
                        spin = trial
                        d = T.alloc_var("int32")
                        d = 0
                        while d < delay_steps:
                            spin = (spin * 33 + 17) % 65521
                            d = d + 1
                        if tx == 0:
                            delay_sink[0] = spin
                        T.sync_threads()

                        for s in T.serial(words_per_thread):
                            idx = s * threads + tx
                            if idx % sector_words != 0:
                                val = T.alloc_var("int32")
                                val = write_tag + trial * total_words + idx
                                T.st(payload[trial, idx], val, dst_pe=peer)
                    else:
                        if tx == 0:
                            T.st(trial_progress[0], trial, scope="gpu", sem="relaxed")
                        T.sync_threads()

                    T.barrier_blocks(handoff_barrier)

                    if rank != writer_rank:
                        for s in T.serial(words_per_thread):
                            idx = s * threads + tx
                            captured[trial, idx] = payload[trial, idx]
                    T.sync_threads()

                if rank != writer_rank:
                    if tx == 0:
                        T.st(trial_progress[0], n_trials, scope="gpu", sem="relaxed")
                    T.sync_threads()
            else:
                if rank != writer_rank:
                    if tx < n_sectors:
                        cur = T.alloc_var("int32")
                        cur = 0
                        acc = T.alloc_var("int32")
                        acc = 0
                        anchor_col = tx * sector_words
                        while cur < n_trials:
                            T.ld(trial_progress[0], cur, scope="gpu", sem="relaxed")
                            if cur >= 0:
                                if cur < n_trials:
                                    acc = acc + payload[cur, anchor_col]
                        anchor_sink[bx, tx] = acc

    return lit_b11_l1_stress_plain_exit


def build_lit_b11_l1_stress_acquire_exit_control(
    T,
    n_trials,
    n_sectors,
    sector_words,
    threads,
    num_ctas,
    writer_delay_step,
):
    """L1-stress strong control: identical to L1-stress plain-exit plus `T.fence_sys()` after barrier exit."""
    total_words = n_sectors * sector_words
    words_per_thread = total_words // threads

    @T.prim_func
    def lit_b11_l1_stress_acquire_exit_control(
        rank: T.int32,
        writer_rank: T.int32,
        write_tag: T.int32,
        payload: T.Tensor((n_trials, total_words), "int32"),
        ready_barrier: T.Tensor((2,), "int32"),
        handoff_barrier: T.Tensor((2,), "int32"),
        warmup_sink: T.Tensor((n_trials, total_words), "int32"),
        captured: T.Tensor((n_trials, total_words), "int32"),
        trial_progress: T.Tensor((1,), "int32"),
        anchor_sink: T.Tensor((num_ctas, n_sectors), "int32"),
        delay_sink: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(num_ctas, threads=threads) as bx:
            tx = T.get_thread_binding()
            peer = 1 - rank

            if bx == 0:
                for trial in T.serial(n_trials):
                    if rank != writer_rank:
                        for s in T.serial(words_per_thread):
                            idx = s * threads + tx
                            warmup_sink[trial, idx] = payload[trial, idx]
                    T.sync_threads()

                    T.barrier_blocks(ready_barrier)
                    T.fence_sys()
                    T.sync_threads()

                    if rank == writer_rank:
                        delay_steps = (trial % 32) * writer_delay_step
                        spin = T.alloc_var("int32")
                        spin = trial
                        d = T.alloc_var("int32")
                        d = 0
                        while d < delay_steps:
                            spin = (spin * 33 + 17) % 65521
                            d = d + 1
                        if tx == 0:
                            delay_sink[0] = spin
                        T.sync_threads()

                        for s in T.serial(words_per_thread):
                            idx = s * threads + tx
                            if idx % sector_words != 0:
                                val = T.alloc_var("int32")
                                val = write_tag + trial * total_words + idx
                                T.st(payload[trial, idx], val, dst_pe=peer)
                    else:
                        if tx == 0:
                            T.st(trial_progress[0], trial, scope="gpu", sem="relaxed")
                        T.sync_threads()

                    T.barrier_blocks(handoff_barrier)
                    T.fence_sys()
                    T.sync_threads()

                    if rank != writer_rank:
                        for s in T.serial(words_per_thread):
                            idx = s * threads + tx
                            captured[trial, idx] = payload[trial, idx]
                    T.sync_threads()

                if rank != writer_rank:
                    if tx == 0:
                        T.st(trial_progress[0], n_trials, scope="gpu", sem="relaxed")
                    T.sync_threads()
            else:
                if rank != writer_rank:
                    if tx < n_sectors:
                        cur = T.alloc_var("int32")
                        cur = 0
                        acc = T.alloc_var("int32")
                        acc = 0
                        anchor_col = tx * sector_words
                        while cur < n_trials:
                            T.ld(trial_progress[0], cur, scope="gpu", sem="relaxed")
                            if cur >= 0:
                                if cur < n_trials:
                                    acc = acc + payload[cur, anchor_col]
                        anchor_sink[bx, tx] = acc

    return lit_b11_l1_stress_acquire_exit_control


def build_lit_b11_l1_stress_sync_blocks_control(
    T,
    n_trials,
    n_sectors,
    sector_words,
    threads,
    num_ctas,
    writer_delay_step,
):
    """Sensitivity negative control: identical to L1-stress plain-exit using `T.sync_blocks`."""
    total_words = n_sectors * sector_words
    words_per_thread = total_words // threads

    @T.prim_func
    def lit_b11_l1_stress_sync_blocks_control(
        rank: T.int32,
        writer_rank: T.int32,
        write_tag: T.int32,
        payload: T.Tensor((n_trials, total_words), "int32"),
        ready_barrier: T.Tensor((2,), "int32"),
        handoff_barrier: T.Tensor((2,), "int32"),
        warmup_sink: T.Tensor((n_trials, total_words), "int32"),
        captured: T.Tensor((n_trials, total_words), "int32"),
        trial_progress: T.Tensor((1,), "int32"),
        anchor_sink: T.Tensor((num_ctas, n_sectors), "int32"),
        delay_sink: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(num_ctas, threads=threads) as bx:
            tx = T.get_thread_binding()
            peer = 1 - rank

            if bx == 0:
                for trial in T.serial(n_trials):
                    if rank != writer_rank:
                        for s in T.serial(words_per_thread):
                            idx = s * threads + tx
                            warmup_sink[trial, idx] = payload[trial, idx]
                    T.sync_threads()

                    T.barrier_blocks(ready_barrier)
                    T.fence_sys()
                    T.sync_threads()

                    if rank == writer_rank:
                        delay_steps = (trial % 32) * writer_delay_step
                        spin = T.alloc_var("int32")
                        spin = trial
                        d = T.alloc_var("int32")
                        d = 0
                        while d < delay_steps:
                            spin = (spin * 33 + 17) % 65521
                            d = d + 1
                        if tx == 0:
                            delay_sink[0] = spin
                        T.sync_threads()

                        for s in T.serial(words_per_thread):
                            idx = s * threads + tx
                            if idx % sector_words != 0:
                                val = T.alloc_var("int32")
                                val = write_tag + trial * total_words + idx
                                T.st(payload[trial, idx], val, dst_pe=peer)
                    else:
                        if tx == 0:
                            T.st(trial_progress[0], trial, scope="gpu", sem="relaxed")
                        T.sync_threads()

                    T.sync_blocks(handoff_barrier)

                    if rank != writer_rank:
                        for s in T.serial(words_per_thread):
                            idx = s * threads + tx
                            captured[trial, idx] = payload[trial, idx]
                    T.sync_threads()

                if rank != writer_rank:
                    if tx == 0:
                        T.st(trial_progress[0], n_trials, scope="gpu", sem="relaxed")
                    T.sync_threads()
            else:
                if rank != writer_rank:
                    if tx < n_sectors:
                        cur = T.alloc_var("int32")
                        cur = 0
                        acc = T.alloc_var("int32")
                        acc = 0
                        anchor_col = tx * sector_words
                        while cur < n_trials:
                            T.ld(trial_progress[0], cur, scope="gpu", sem="relaxed")
                            if cur >= 0:
                                if cur < n_trials:
                                    acc = acc + payload[cur, anchor_col]
                        anchor_sink[bx, tx] = acc

    return lit_b11_l1_stress_sync_blocks_control


KERNEL_BUILDERS = {
    "direct_plain_exit": build_lit_b11_direct_plain_exit,
    "direct_acquire_exit_control": build_lit_b11_direct_acquire_exit_control,
    "l1_stress_plain_exit": build_lit_b11_l1_stress_plain_exit,
    "l1_stress_acquire_exit_control": build_lit_b11_l1_stress_acquire_exit_control,
    "l1_stress_sync_blocks_control": build_lit_b11_l1_stress_sync_blocks_control,
}


def verify_generated_cuda(variant, cuda_source):
    """Verify lowered TileScale CUDA emits the exact barrier/fence sequence for `variant`.

    Runs in memory after `tilelang.compile(...)`; no compiled artifacts are saved.
    """
    if not isinstance(cuda_source, str) or not cuda_source.strip():
        raise ValueError(f"empty lowered CUDA source for variant {variant!r}")
    if variant not in KERNEL_BUILDERS:
        raise ValueError(f"unsupported variant {variant!r}")

    bar_pos = [m.start() for m in _BARRIER_BLOCKS_RE.finditer(cuda_source)]
    sync_pos = [m.start() for m in _SYNC_BLOCKS_RE.finditer(cuda_source)]
    fence_pos = [m.start() for m in _FENCE_SYS_RE.finditer(cuda_source)]

    if variant in ("direct_plain_exit", "l1_stress_plain_exit"):
        if len(bar_pos) != 2 or len(sync_pos) != 0 or len(fence_pos) != 1:
            raise ValueError(
                f"{variant}: expected 2 tl::barrier_blocks, 0 tl::barrier_blocks<false>, "
                f"and 1 tl::memory_fence_sys; got {len(bar_pos)}, {len(sync_pos)}, {len(fence_pos)}"
            )
        if not (bar_pos[0] < fence_pos[0] < bar_pos[1]):
            raise ValueError(
                f"{variant}: expected ready_barrier < memory_fence_sys < handoff_barrier "
                f"(no fence after handoff_barrier)"
            )
    elif variant in ("direct_acquire_exit_control", "l1_stress_acquire_exit_control"):
        if len(bar_pos) != 2 or len(sync_pos) != 0 or len(fence_pos) != 2:
            raise ValueError(
                f"{variant}: expected 2 tl::barrier_blocks, 0 tl::barrier_blocks<false>, "
                f"and 2 tl::memory_fence_sys; got {len(bar_pos)}, {len(sync_pos)}, {len(fence_pos)}"
            )
        if not (bar_pos[0] < fence_pos[0] < bar_pos[1] < fence_pos[1]):
            raise ValueError(
                f"{variant}: expected ready_barrier < fence_sys < handoff_barrier < exit_fence_sys"
            )
    elif variant == "l1_stress_sync_blocks_control":
        if len(bar_pos) != 1 or len(sync_pos) != 1 or len(fence_pos) != 1:
            raise ValueError(
                f"{variant}: expected 1 tl::barrier_blocks, 1 tl::barrier_blocks<false>, "
                f"and 1 tl::memory_fence_sys; got {len(bar_pos)}, {len(sync_pos)}, {len(fence_pos)}"
            )
        if not (bar_pos[0] < fence_pos[0] < sync_pos[0]):
            raise ValueError(
                f"{variant}: expected ready_barrier < memory_fence_sys < handoff_sync_blocks"
            )
