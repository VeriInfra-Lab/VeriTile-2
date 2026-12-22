# Two-rank allgather and grouped GEMM

[K-M.23](https://github.com/VeriInfra-Lab/VeriTile-2/issues/288) uses an
[original TileScale factory](allgather_group_gemm.py). Each rank contributes
one two-element int32 row, gathers both rows, and produces one output column.
Expert 0 consumes token 1, expert 1 consumes token 0. Each product has shape
(1×2) × (2×1). Both groups write in token order.

| Rank | Local token | Weights for experts 0 and 1 | Local outputs for tokens 0 and 1 |
| --- | --- | --- | --- |
| 0 | (1, 2) | (2, 1), (3, 2) | 7, 10 |
| 1 | (3, 4) | (1, 4), (2, 5) | 12, 19 |

Use fresh symmetric G and Ready on both ranks, with Ready initially zero.
One CTA copies its row locally and to its peer. A CTA barrier precedes the
leader's system release to the peer. Its system acquire waits for the other
row before the second barrier and the two products. See the
[copy](../../../../VeriTile/TileLang/Scale/Comm.lean) and
[memory](../../../../VeriTile/TileLang/Scale/Mem.lean) models.

[The source check](check_sources.py) compares the complete factory AST to the
quotation. [The S4 client](Kernels.lean) is a separate hand transcription
at CTA boundaries. It groups the two copies into one segment per rank, keeps
the remote release and local acquire as separate events, and reads the
gathered cells and rank-local weights for the products. The fixture uses
natural numbers for nonnegative, in-range int32 operands and intermediates.
The unreduced explorer checks both outputs on each rank and both flags.
Relaxing either the flag store or the wait still gives the same final values.
The explorer checks that the wait is present. It does not check release/acquire
ordering or data-race freedom.

Dropping the peer wait permits a stale result. Selecting the other expert
changes the products. This checks one fixture, with no proof of general
lowering, lane interleavings, repeated launches, or GPU execution.

From the repository root run `python3 -B bench/tilelang/moe/allgather_group_gemm/check_sources.py`
and `lake env lean bench/tilelang/moe/allgather_group_gemm/Kernels.lean`.

## Symbolic generalisation (Part of #2601, unsigned)

[Parametric.lean](../allgather_group_gemm_proof/Parametric.lean) adds new **unsigned**
symbolic S4 theorems beside the unchanged two-rank fixture in `Kernels.lean` and
`Correct.lean`:

- **Symbolic model (`parametricLaunch`):** parametric in rank count `W > 0`, local rows
  `rows > 0`, hidden dimension `K > 0`, output columns `N > 0`, expert count `E > 0`,
  top-k fanout `topk > 0`, routing map `expertOf`, exact-real input rows `X`, per-rank
  expert weights `W`, `CellWrites`, and initial state satisfying `FreshFlags`.
  Each rank `actor r = .cta ⟨r, [0]⟩` executes `put_block` into symmetric `"G"` on all
  ranks `d < W`, system-scope release stores to peer `"Ready"` words, system-scope
  acquire waits on peer `"Ready"` words, and a local exact-real grouped-GEMM segment
  `multiplySeg` writing `"Y"`.
- **Correctness theorems (`#axiomsClean`, `#print_trust_assumptions: none`, zero
  `CountingEdge`s):** `parametricLaunch_soundLaunch`, `parametricLaunch_drf`,
  `parametricLaunch_noFault`, `parametricLaunch_safe`,
  `parametricLaunch_canCompleteFromEveryPrefix`, `parametricLaunch_completes`, and
  `parametricLaunch_implementsAll` against signed `MoeAGGroupGemm.expected`.
- **Single-change negative controls:** `neg_droppedWait_not_drf` (all `W ≥ 2`, plus
  concrete stale output witness `neg_droppedWait_stale_output`),
  `neg_relaxedSignal_not_drf` (all `W ≥ 2`), `neg_nonSymmetric_fault` (all `W ≥ 2`,
  `¬ Safe`), and `neg_wrongExpert_mismatch` (`expertOf` perturbation changes output).
- **Non-vacuity witnesses & `W = 2` bridge:** `witness_2rank_fixture` recovers the exact
  `[7, 10, 12, 19]` outputs of `#288`/`#289`, `parametric_fixture2_matches_kernels_launch`
  bridges `parametricLaunch fixture2Params repairedCfg stdCells` directly to
  `Kernels.launch true false` (`Correct.launch_correct`) showing identical numerical `Y`
  (`7, 10, 12, 19`) and exact `Ready` (`1, 1`) observations across every complete run of both
  launches on the matching 2-rank fixture inputs, and `witness_3rank_multiCol` instantiates
  `W = 3, rows = 1, K = 2, N = 2, E = 3` across all three ranks.
- **Fixed in this model / scope disclosure:** no TileScale source program exists for `W > 2`
  (the quoted `allgather_group_gemm.py` hard-codes two ranks `dst_pe = 1 - rank`,
  `Ready[1 - rank]`, `T.Parallel(2)`); no proved link to pinned TileScale source or `#1606`
  (hand-written S4 transcription, bridged at `W = 2` to `Kernels.launch true false` by
  `parametric_fixture2_matches_kernels_launch`); **carrier change (`int32` → exact real in
  `.fp16` cells):** the TileScale source (`allgather_group_gemm.py:7–9`) uses `int32` tensors
  and `Kernels.lean:71, 85` uses `.nat` cells, whereas `Parametric.lean` stores and reads
  `MemCell.of .fp16 (some x)` with exact `ℝ` sums so that cross-frontend equivalence with
  Triton-distributed `MoeAGGroupGemm.expected` type-checks (`int32` overflow and wrap are not
  modelled on the TileScale side); single-node `reach := .global` (E-TS1, A8); CTA-level
  abstraction (A5(a)); single-call scope from `FreshFlags`.
