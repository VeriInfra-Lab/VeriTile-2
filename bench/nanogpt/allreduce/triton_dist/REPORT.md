# DDP gradient allreduce, Triton-distributed (K-N.23)

Ticket [#220](https://github.com/VeriInfra-Lab/VeriTile-2/issues/220). Pinned source: `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, [`python/triton_dist/kernels/nvidia/allreduce.py`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allreduce.py) (1209 lines; SHA-256 `8e1c869d83acdbcdbd2ed75bbe091105e9e955a9dd8271e87789eae614c45b56`), copied unmodified in [allreduce.py](allreduce.py) below a three-line attribution header. `AR:n` is line `n` of the pin; `RS:n` is line `n` of the pinned [`reduce_scatter.py`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py).

**State.** Transcription, inventory and value contract. No theorem relates any of the seven kernels to a launch, a schedule or memory; the all-schedules proof the ticket asks for is open.

## Target

nanoGPT wraps the model in `DDP`, which averages gradients over ranks ([KernelMap part 10](../../../../documents/nanogpt/KernelMap.md#10-ddp-gradient-allreduce)). `all_reduce` (`AR:1130-1209`) returns the **sum**; the division by the world size is not in this file. [Contract.lean](Contract.lean) transcribes the reduction order of `kernel_ring_reduce_non_tma` (`RS:639-662`) as a signed S7.3 `ReduceOrder` and proves:

- `ringOrder_leaves`: rank `r` of `n` adds segments `(i + r + 1) % n` for `i = 0, …, n − 1`, starting from segment `(r + 1) % n` without a leading zero (`RS:651-659`);
- `ringOrder_covers`: that order visits every rank exactly once;
- `ring_allReduce_eq_sum`: with that order on every rank and element, the S7.3 `allReduce` is the sum over ranks;
- `ddpMean_eq`: the DDP target `ddpMean` (the sum divided by `n`) is `(∑ q, x q i) / n`.

All four are `#axiomsClean`; `#print_trust_assumptions` prints `none` for the last two. `Example` checks the order `[2, 0, 1]` for rank 1 of 3, gives the mean 3 of the gradients 1, 2, 6, and `shortRing_wrong` shows that a ring stopping one step early (`range(1, NUM_SPLITS - 1)`) omits the rank's own segment and gives a different sum on two ranks. The statements are over real numbers: no floating-point claim, and none about the order-dependent BF16 or FP16 rounding of `accum += data`.

## Kernels and host entry points

`all_reduce` selects the method (`AR:1102-1127`): multimem methods when `is_nvshmem_multimem_supported()` (two-shot multimem above 64 KiB, one-shot multimem otherwise), else one-shot TMA below 16 KiB when TMA is available, else one-shot push. Inputs larger than the workspace are cut into chunks, one launch per chunk (`AR:1192-1207`). All seven kernels are intra-node.

| Method | Host wrapper | Kernel | Data path |
| --- | --- | --- | --- |
| `OneShot` | `AR:686-731` | `allreduce_one_shot_push_intra_node_kernel` `AR:333-384` | every rank puts its input into slot `rank` of every peer's symmetric buffer (self included), waits for all `world_size` signals, then `kernel_ring_reduce_non_tma` with `begin_idx = rank` |
| `OneShot_TMA` | `AR:798-845` | `allreduce_one_shot_tma_push_intra_node_kernel` `AR:388-444` | as `OneShot`, with `putmem_signal_nbi_block` and `kernel_ring_reduce_tma` |
| `TwoShot` | `AR:734-795` | `allreduce_two_shot_push_intra_node_kernel` `AR:448-525` | scatter of chunk `peer` to `peer`, local ring reduce of the own chunk, allgather of the reduced chunks, copy to `out_ptr` |
| `TwoShot_Multimem_ST` | `AR:1031-1099` (deprecated) | `allreduce_two_shot_multimem_st_intra_node_kernel` `AR:529-598` | scatter by put, per-tile reduction, broadcast by `multimem_st_b64` |
| `OneShot_Multimem` | `AR:848-892` | `allreduce_one_shot_multimem_intra_node_kernel` `AR:603-657` | copy of the input into the symmetric buffer inside the kernel, intra-node barrier, `multimem_ld_reduce_v4` into `out_ptr` |
| `TwoShot_Multimem` | `AR:969-1028` | `allreduce_two_shot_multimem_intra_node_kernel` `AR:661-683` | in-place: `multimem_ld_reduce_v4` of the own shard, `multimem_st_b64` to every rank |
| `DoubleTree` | `AR:895-966` (prototype) | `allreduce_double_tree_intra_node_kernel` `AR:216-330` | two binary trees, children's chunks pulled up with `remote_ptr`, result pulled down |

## Synchronization inventory

[check_sources.py](check_sources.py) checks the pin, the seven JIT roots with their line spans, the 68 call sites below, the dispatch table, and that the one-shot push kernel calls `kernel_ring_reduce_non_tma(symm_buffer_ptr, output_ptr, n_elements, rank, world_size, BLOCK_SIZE=BLOCK_SIZE)`. It reads the helper from the unmodified T06 copy [reduce_scatter_final.py](../../../dist/tutorials/T06/reduce_scatter_final.py) and checks the three order lines that `Contract.lean` transcribes. `--self-test` mutates the pin, `begin_idx`, the ring step and the ring bound, and each mutation is rejected. Semantics of the primitives: [PrimitiveSources.md](../../../../documents/dist/PrimitiveSources.md) and [MultimemSources.md](../../../../documents/dist/MultimemSources.md).

| Kernel | Sites (line, call) |
| --- | --- |
| one-shot push | 357 `barrier_all_block` (CTA 0, after zeroing `world_size` signal words); 359 `barrier_on_this_grid`; 363 `putmem_signal_block` SET 1 on `signal[rank]` of each peer; 374 `signal_wait_until` EQ 1 by threads `< world_size`; 375 `__syncthreads`; 377 ring reduce |
| one-shot TMA | 415, 416, 420 (`_nbi`), 431, 432 as one-shot push; 435 `kernel_ring_reduce_tma` |
| two-shot push | 472 `barrier_all_block` (CTA 0, after zeroing `2 * world_size` words); 473 grid barrier; 478 put of chunk `peer`; 489 wait on all `world_size` first-shot signals; 490; 491 `fence`; 494 ring reduce into the own chunk of `symm_out`; 502 grid barrier; 508 put of the reduced own chunk; 519 wait on the `world_size − 1` peer signals; 520; 521 `fence`; 525 `copy_continuous_kernel` |
| two-shot multimem st | 555, 556; 561 put; 572 wait; 574; 587 `__syncthreads` per tile; 590 `remote_mc_ptr`; 593, 594 `multimem_st_b64`; 596 grid barrier; 598 `barrier_all_block` |
| one-shot multimem | 634 or 636 intra-node barrier (CTA 0, by `HAS_ATOMIC_CAS`); 639 grid barrier when `num_pid != 1`; 641 `remote_mc_ptr`; 646 `multimem_ld_reduce_v4`; 651 grid barrier; 655 `signal_op` SET `phase`; 656 wait EQ `phase`; 657 |
| two-shot multimem | 667 `remote_mc_ptr`; 671 `barrier_all_block`; 672 grid barrier; 677 `multimem_ld_reduce_v4`; 678, 679 `multimem_st_b64`; 681 grid barrier; 683 `barrier_all_block` |
| double tree | 248, 253, 258 `remote_ptr`; 267, 272 waits on children; 269, 274; 295, 297 `signal_op` to parent; 303 wait on parent; 305; 322, 324, 327, 329 `signal_op` to children |

## Candidate findings (not proved)

Each item below is read from the source; none has a Lean counterexample yet.

1. **(I) One-shot multimem: input copy not ordered before the cross-rank barrier.** The host passes `x` as `in_ptr` (`AR:878`), so every CTA copies its tiles of the input into `symm_in_ptr` (`AR:623-629`). CTA 0 then enters the intra-node barrier (`AR:631-636`) with no grid barrier before it; the grid barrier comes after (`AR:639`). A peer can leave the barrier, pass its own grid barrier and `multimem_ld_reduce_v4` this rank's `symm_in_ptr` (`AR:646`) while this rank's CTAs other than 0 still store into it. This has the shape of the D5 finding 1 ([moe_reduce_ar REPORT](../../../dist/moe/moe_reduce_ar/REPORT.md)). With one CTA (`num_pid == 1`) the copy precedes the barrier in program order.
2. **(I) Two-shot push with `n_elements` not divisible by `world_size`.** `elem_per_rank = tl.cdiv(n_elements, world_size)` (`AR:464`); the put of chunk `peer = world_size − 1` reads `input_ptr` up to `world_size * elem_per_rank > n_elements` (`AR:478-486`), and the reduced chunk of the last rank, `symm_out[(world_size − 1) * elem_per_rank, world_size * elem_per_rank)` (`AR:494-501`), overlaps the start of `symm_recv = symm_out + n_elements` (`AR:466`), which the same kernel reads. The host asserts no divisibility (`AR:763-770`).
3. **(I) Two-shot multimem st: tiles dropped.** `tiles_per_rank = num_total_tiles // world_size` (`AR:545`) floors; when `cdiv(n_elements, BLOCK_SIZE)` is not a multiple of `world_size`, the last tiles are neither reduced nor broadcast. The method is deprecated in its docstring.
4. **(I) Double tree: `signal_op` after plain stores.** A node with children stores its partial sums (`AR:291`), runs `__syncthreads` and has thread 0 `signal_op` its parent (`AR:295-298`); the parent loads that buffer through `remote_ptr` (`AR:287`, `AR:289`) after its waits (`AR:267`, `AR:272`). No `fence` or `quiet` lies between the stores and the signal; whether `signal_op` alone orders them is to be read in PrimitiveSources. The host calls the method a prototype.

## Front-end status

A probe of the verbatim one-shot push body with the fork front end (on `main` at `97d72bffc`; not part of the gate) stopped at, in order: `tl.constexpr(input_ptr.dtype.element_ty.primitive_bitwidth) // 8` (`AR:349`); `tl.cast(symm_buffer_ptr, input_ptr.dtype)` (`AR:351`; the opt-in PayloadForms cast accepts only `tl.float8e4nv`); and, with those two specialized away, the guarded wait `if thread_idx < world_size:` (`AR:373`), refused with "implicit region requires a separating __syncthreads after CTA work" because the block put precedes it without a barrier. The helper call to `kernel_ring_reduce_non_tma` was not reached. The multimem kernels need the S6.6 multimem pattern ([#65](https://github.com/VeriInfra-Lab/VeriTile-2/issues/65), open).

## Open on #220

- a compiled or hand-transcribed launch of at least one kernel (one-shot push first), with `DRF`, `Completes` and the all-schedules result `ring_allReduce_eq_sum` on every rank, and a negative example;
- a Lean counterexample or a dismissal for each candidate finding above;
- the remaining kernels, or a recorded reason to leave a method out of the DDP target.

## Reproduction

```bash
python3 -B bench/nanogpt/allreduce/triton_dist/check_sources.py --self-test
lake build NanoGPTAllReduceTritonDist
```
