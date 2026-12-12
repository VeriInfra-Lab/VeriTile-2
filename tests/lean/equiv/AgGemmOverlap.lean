import bench.equiv.ag_gemm_overlap.Equiv
import VeriTile.Staging.Equiv.EquivLibSpec
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Public client for **#255 (V3.7): AG+GEMM ≡ allgather then GEMM** (zero `open private`).

Instantiates:
1. Full multi-rank T07 all-schedules equivalence (`bench.equiv.ag_gemm_overlap.Equiv`), proved
   directly from the signed T07 theorems (the headline does **not** use `#244` `Chunked.overlap`):
   - `client_4x2_equiv_seq`: 4-rank (`2 × 2` multi-node) overlapped `t07Launch` ≡ non-overlapped
     `seqLaunch` across all schedules (`SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`,
     `Completes`, exact per-cell equality matching signed S7.1 `allGatherGemm`, `DistEquiv`,
     and concrete nonzero FP16 outputs `C[0][128, 0] = 66` and `C[3][0, 0] = 260`).
   - `client_1x2_straddle_equiv_seq`: 2-rank (`1 × 2` single-node straddling-tile) overlapped ≡
     non-overlapped across all schedules with zero relay hops (no caller-supplied `order` premise).
   - `client_4x2_noWait_not_equiv`: negative control removing K17 CTA `(dst = 0, pid = 1)`'s
     turn-0 ready wait (`t07SkipWaitLaunch`) on the 4-rank shape — exhibits a concrete `DataRace`
     (`¬ DRF`, `¬ Safe`), a concrete completed stale-read run producing `C[0][128, 0] ≠ 66`, and
     `¬ DistEquiv` against both `seqLaunch` and `t07Launch` (conditioned on `order`).
   - `client_1x2_straddle_noWait_not_equiv`: unconditional negative control on the 2-rank single-node
     `straddleShape` (`dst = 1, pid = 1`, `src = 0`, discharging `RelayStreamOrder` via
     `straddle_no_relay`) — exhibits a concrete `DataRace` (`¬ DRF`, `¬ Safe`), a concrete completed
     stale-read run producing `C[1][0, 0] ≠ 128`, and `¬ DistEquiv` against both `seqLaunch` and
     `t07Launch` with no open premises.
2. Illustrative `#244` `VeriTile.Equiv.Optimization.Chunked.overlap` instantiation on a separate
   hand-written 2-chunk layout (`t07ChunkedLayout`) placed at T07 cell addresses; this layout is
   **not** linked to the T07 launch or front end (its chunk function `(a0 + 64) * B` matches
   `nonzeroA`/`nonzeroB` numerically for this single instance rather than modeling K17):
   - `client_chunked_t07_overlap`: proves `Layout.Valid`, applies `Chunked.overlap` (`eager` vs
     `delayed`) for `Safe`, `Completes`, and `DistEquiv`, verifies concrete nonzero FP16 outputs
     `(130, 132)` attained by both launches via `CompleteOutput`, and checks that those two values
     agree numerically with `specObserveC multiNodeShape nonzeroA nonzeroB`.
   - `client_chunked_t07_noWait_unsafe`: negative control removing the first chunk's ready wait
     from `eager` — exhibits a concrete `DataRace` (`¬ DRF`, `¬ Safe`) and a concrete completed
     stale-read execution producing `C[1][0, 0] = 238 ≠ 130`. -/

namespace VeriTile.Tests.Equiv.AgGemmOverlap
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Equiv
open VeriTile.Equiv.Optimization
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.Equiv.AgGemmOverlap
open VeriTile.Bench.Equiv.AgGemmOverlap.Examples

noncomputable section

/-! ### Section 1: Multi-rank T07 overlapped ≡ sequential (`allgather` then `GEMM`) clients -/

/-- Public client instantiating multi-rank all-schedules equivalence on the 4-rank (`2 × 2`
multi-node) signed T07 shape with concrete nonzero FP16 matrices (`C[0][128, 0] = 66`,
`C[3][0, 0] = 260`, overwriting sentinel `C = 73`). -/
theorem client_4x2_equiv_seq (order : multiNodeShape.RelayStreamOrder) :
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let Lov := multiNodeShape.t07Launch canonicalWriter
    let Lseq := seqLaunch multiNodeShape canonicalWriter
    SoundLaunch Lov ∧ SoundLaunch Lseq ∧
    DRF Lov init ∧ DRF Lseq init ∧
    Safe Lov init ∧ Safe Lseq init ∧
    CanCompleteFromEveryPrefix Lov init ∧ CanCompleteFromEveryPrefix Lseq init ∧
    Completes Lov init ∧ Completes Lseq init ∧
    DistEquiv Lov Lseq init (observeC multiNodeShape) ∧
    CompleteOutput Lov init (observeC multiNodeShape) (specObserveC multiNodeShape nonzeroA nonzeroB) ∧
    CompleteOutput Lseq init (observeC multiNodeShape) (specObserveC multiNodeShape nonzeroA nonzeroB) ∧
    (∀ sched_ov f_ov, Run Lov (Lov.initial init) sched_ov f_ov → Complete f_ov →
      ∀ sched_seq f_seq, Run Lseq (Lseq.initial init) sched_seq f_seq → Complete f_seq →
        f_ov.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) ∧
        f_seq.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) ∧
        f_ov.mem.cell (multiNodeShape.cCell 3 0 0) = MemCell.of .fp16 (some (260 : ℝ)) ∧
        f_seq.mem.cell (multiNodeShape.cCell 3 0 0) = MemCell.of .fp16 (some (260 : ℝ))) := by
  intro init Lov Lseq
  obtain ⟨hsov, hsseq, hdov, hdseq, hsafeOv, hsafeSeq, hcanOv, hcanSeq, hcompOv, hcompSeq,
    hall, heq, hcoOv, hcoSeq⟩ :=
    ag_gemm_overlap_equiv_seq multiNodeShape canonicalWriter (makeInit_ok multiNodeShape nonzeroA nonzeroB) order
  obtain ⟨hv0, hv3⟩ := multiNode_expected_values
  refine ⟨hsov, hsseq, hdov, hdseq, hsafeOv, hsafeSeq, hcanOv, hcanSeq, hcompOv, hcompSeq,
    heq, hcoOv, hcoSeq, fun sov fov hrov hcov sseq fseq hrseq hcseq => ?_⟩
  obtain ⟨heq0, hspec0⟩ := hall sov fov hrov hcov sseq fseq hrseq hcseq ⟨0, by decide⟩ 128 0 (by decide) (by decide)
  obtain ⟨heq3, hspec3⟩ := hall sov fov hrov hcov sseq fseq hrseq hcseq ⟨3, by decide⟩ 0 0 (by decide) (by decide)
  exact ⟨hspec0.trans hv0, heq0.symm.trans (hspec0.trans hv0),
    hspec3.trans hv3, heq3.symm.trans (hspec3.trans hv3)⟩

/-- Public client instantiating multi-rank all-schedules equivalence on the 2-rank (`1 × 2`
single-node straddling-tile) signed T07 shape (zero relay hops; no `order` premise required). -/
theorem client_1x2_straddle_equiv_seq :
    let init := makeInit straddleShape nonzeroA nonzeroB
    let Lov := straddleShape.t07Launch canonicalWriter
    let Lseq := seqLaunch straddleShape canonicalWriter
    SoundLaunch Lov ∧ SoundLaunch Lseq ∧
    DRF Lov init ∧ DRF Lseq init ∧
    Safe Lov init ∧ Safe Lseq init ∧
    CanCompleteFromEveryPrefix Lov init ∧ CanCompleteFromEveryPrefix Lseq init ∧
    Completes Lov init ∧ Completes Lseq init ∧
    DistEquiv Lov Lseq init (observeC straddleShape) := by
  intro init Lov Lseq
  obtain ⟨hsov, hsseq, hdov, hdseq, hsafeOv, hsafeSeq, hcanOv, hcanSeq, hcompOv, hcompSeq,
    _, heq, _, _⟩ :=
    ag_gemm_overlap_equiv_seq straddleShape canonicalWriter (makeInit_ok straddleShape nonzeroA nonzeroB) straddle_no_relay
  exact ⟨hsov, hsseq, hdov, hdseq, hsafeOv, hsafeSeq, hcanOv, hcanSeq, hcompOv, hcompSeq, heq⟩

/-- Public negative client: removing CTA `(dst = 0, pid = 1)`'s ready wait on the 4-rank T07
fixture yields a concrete `DataRace` (`¬ DRF`, `¬ Safe`), a completed stale-read run outputting
`C[0][128, 0] ≠ 66`, and `¬ DistEquiv` against both `seqLaunch` and `t07Launch`. -/
theorem client_4x2_noWait_not_equiv (order : multiNodeShape.RelayStreamOrder) :
    let dst0 : Fin 4 := ⟨0, by decide⟩
    let pid0 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let Lbad := multiNodeShape.t07SkipWaitLaunch canonicalWriter dst0 pid0
    let Lseq := seqLaunch multiNodeShape canonicalWriter
    let Lov := multiNodeShape.t07Launch canonicalWriter
    (∃ sched_r f_r, Run Lbad (Lbad.initial init) sched_r f_r ∧ DataRace Lbad f_r.history) ∧
    ¬ DRF Lbad init ∧
    ¬ Safe Lbad init ∧
    (∃ sched_b f_b, Run Lbad (Lbad.initial init) sched_b f_b ∧ Complete f_b ∧
      f_b.mem.cell (multiNodeShape.cCell 0 128 0) ≠ MemCell.of .fp16 (some (66 : ℝ))) ∧
    ¬ DistEquiv Lbad Lseq init (observeC multiNodeShape) ∧
    ¬ DistEquiv Lbad Lov init (observeC multiNodeShape) :=
  example4x2_noWait_not_equiv order

/-- Unconditional public negative client on the 2-rank single-node `straddleShape` (zero relay hops;
no open premises): removing CTA `(dst = 1, pid = 1)`'s turn-0 ready wait yields a concrete `DataRace`
(`¬ DRF`, `¬ Safe`), a completed stale-read run outputting `C[1][0, 0] ≠ 128`, and `¬ DistEquiv`
against both `seqLaunch` and `t07Launch`. -/
theorem client_1x2_straddle_noWait_not_equiv :
    let dst0 : Fin 2 := ⟨1, by decide⟩
    let pid0 : Fin straddleShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit straddleShape nonzeroA nonzeroB
    let Lbad := straddleShape.t07SkipWaitLaunch canonicalWriter dst0 pid0
    let Lseq := seqLaunch straddleShape canonicalWriter
    let Lov := straddleShape.t07Launch canonicalWriter
    (∃ sched_r f_r, Run Lbad (Lbad.initial init) sched_r f_r ∧ DataRace Lbad f_r.history) ∧
    ¬ DRF Lbad init ∧
    ¬ Safe Lbad init ∧
    (∃ sched_b f_b, Run Lbad (Lbad.initial init) sched_b f_b ∧ Complete f_b ∧
      f_b.mem.cell (straddleShape.cCell 1 0 0) ≠ MemCell.of .fp16 (some (128 : ℝ))) ∧
    ¬ DistEquiv Lbad Lseq init (observeC straddleShape) ∧
    ¬ DistEquiv Lbad Lov init (observeC straddleShape) :=
  example1x2_straddle_noWait_not_equiv

/-! ### Section 2: Illustrative `#244` `Chunked.overlap` client on a separate 2-chunk layout -/

/-- Extract the real value from an FP16 cell (defaulting to `0` if absent). -/
private def fp16Head (vs : List MemCell) : ℝ :=
  match vs.head? >>= (·.readAs .fp16) with
  | some (some x) => x
  | _ => 0

private theorem fp16Head_cons (x : ℝ) (xs : List MemCell) :
    fp16Head (MemCell.of .fp16 (some x) :: xs) = x := by
  simp [fp16Head, MemCell.of, MemCell.readAs]

/-- T07-shaped FP16 chunk on destination rank 1: publishes shard `src`'s leading `A` element
`a0` (with the remaining 64 `K` coordinates fixed at `1`, matching `multiNodeShape` / `nonzeroA`),
sets `multiNodeShape.readyCell 1 src`, and computes the T07 GEMM cell `C[1][row, 0] = (a0 + 64) * B[1][0, 0]`. -/
def t07Chunk (src row : Nat) (a0 : ℝ) : Chunked.Chunk where
  flag := multiNodeShape.readyCell 1 src
  payload := [(multiNodeShape.aCell 1 row 0, MemCell.of .fp16 (some a0))]
  inputs := [multiNodeShape.bCell 1 0 0]
  outputs := [multiNodeShape.cCell 1 row 0]
  value := fun payload ins _ _ =>
    MemCell.of .fp16 (some ((fp16Head payload + 64) * fp16Head ins))

/-- Two-shard T07-shaped `Chunked.Layout` (publisher rank 0 → receiver rank 1, shards 0 and 1). -/
def t07ChunkedLayout : Chunked.Layout where
  publisher := ⟨0, [0]⟩
  receiver := ⟨1, [0]⟩
  chunks := [t07Chunk 0 0 1, t07Chunk 1 128 2]

/-- Ambient launch environment for `t07ChunkedLayout` using `canonicalWriter` (`DistState.putCell`). -/
def t07ChunkedEnv : Launch Nat where
  program a := { segment := fun _ => Protocol.idleSegment a, next := fun _ _ => .finish }
  start _ := none
  symm := fun r => r = "A" ∨ r = "ready"
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalWriter

/-- Initial state for `t07ChunkedLayout`: unset ready flags (`0`), stale `A` sentinels (`55`),
nonzero `B[1][0, 0] = 2` (`nonzeroB 1 0 0`), and sentinel `C = 73`. -/
def t07ChunkedInit : DistState where
  numRanks := 4
  context _ := (DistState.single default).context (.rank 0)
  cell p :=
    if p = multiNodeShape.readyCell 1 0 ∨ p = multiNodeShape.readyCell 1 1 then
      MemCell.of .nat 0
    else if p = multiNodeShape.aCell 1 0 0 ∨ p = multiNodeShape.aCell 1 128 0 then
      MemCell.of .fp16 (some 55)
    else if p = multiNodeShape.bCell 1 0 0 then
      MemCell.of .fp16 (some 2)
    else if p = multiNodeShape.cCell 1 0 0 ∨ p = multiNodeShape.cCell 1 128 0 then
      MemCell.of .fp16 (some 73)
    else MemCell.of .nat 0

/-- Observe the two T07 output cells `(C[1][0, 0], C[1][128, 0])` on destination rank 1. -/
def observeChunkedC (m : Addr → MemCell) : MemCell × MemCell :=
  (m (multiNodeShape.cCell 1 0 0), m (multiNodeShape.cCell 1 128 0))

theorem t07ChunkedLayout_valid : t07ChunkedLayout.Valid t07ChunkedEnv t07ChunkedInit := by
  constructor
  · rfl
  · decide
  · decide
  · decide
  · intro c hc p hp
    simp only [t07ChunkedLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [t07Chunk] at hp <;> rcases hp with rfl | rfl <;> decide
  · intro c hc p hp
    simp only [t07ChunkedLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [t07Chunk] at hp <;> subst p <;> decide
  · intro c hc
    simp only [t07ChunkedLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [t07Chunk, t07ChunkedInit]
  · intro c hc p hp
    simp only [t07ChunkedLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [t07Chunk] at hp <;> rcases hp with rfl | rfl
    all_goals exact ⟨⟨1, rfl⟩,
      ⟨trivial, Or.inr (by simp [t07ChunkedEnv, GlobalShape.readyCell, GlobalShape.aCell])⟩,
      ⟨trivial, Or.inl rfl⟩⟩
  · intro c hc p hp
    simp only [t07ChunkedLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [t07Chunk] at hp <;> rcases hp with rfl | rfl <;>
      exact ⟨trivial, Or.inl rfl⟩

/-- Signed S7.1 `allGatherGemm` values at rank 1 coordinates `(0, 0)` and `(128, 0)` on
`multiNodeShape` with `nonzeroA`/`nonzeroB` equal `(130, 132)`. -/
theorem multiNode_rank1_spec_values :
    specObserveC multiNodeShape nonzeroA nonzeroB ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ =
      MemCell.of .fp16 (some (130 : ℝ)) ∧
    specObserveC multiNodeShape nonzeroA nonzeroB ⟨1, by decide⟩ ⟨128, by decide⟩ ⟨0, by decide⟩ =
      MemCell.of .fp16 (some (132 : ℝ)) := by
  constructor
  · rw [specObserveC_eq_expectedC, GlobalShape.expectedC]
    have hsum : gemmSum (fun k => nonzeroA (0 / 128) (0 % 128) k) (nonzeroB 1 0) 65 = (130 : ℝ) := by
      unfold gemmSum nonzeroA nonzeroB
      rw [Finset.sum_range_succ']
      norm_num [Finset.sum_const, Finset.card_range]
    simpa [multiNodeShape] using congrArg (fun x => MemCell.of .fp16 (some x)) hsum
  · rw [specObserveC_eq_expectedC, GlobalShape.expectedC]
    have hsum : gemmSum (fun k => nonzeroA (128 / 128) (128 % 128) k) (nonzeroB 1 0) 65 = (132 : ℝ) := by
      unfold gemmSum nonzeroA nonzeroB
      rw [Finset.sum_range_succ']
      norm_num [Finset.sum_const, Finset.card_range]
    simpa [multiNodeShape] using congrArg (fun x => MemCell.of .fp16 (some x)) hsum

/-- Illustrative `#244` `Chunked.overlap` client on the separate hand-written 2-chunk layout
(`t07ChunkedLayout`, placed at T07 cell addresses but not linked to the T07 launch or front end):
1. Applies `VeriTile.Equiv.Optimization.Chunked.overlap` (`eager` vs `delayed`) to establish
   `Safe`, `Completes`, and `DistEquiv` between overlapped and non-overlapped chunk execution.
2. Exhibits a concrete complete execution of `delayed` producing `(C[1][0, 0] = 130, C[1][128, 0] = 132)`,
   transfers `CompleteOutput` to overlapped `eager` via `DistEquiv`, and verifies that these two
   values agree numerically with `specObserveC multiNodeShape nonzeroA nonzeroB` on `nonzeroA`/`nonzeroB`. -/
theorem client_chunked_t07_overlap :
    let x := t07ChunkedLayout.launch t07ChunkedEnv (Chunked.eager [] t07ChunkedLayout.chunks)
    let y := t07ChunkedLayout.launch t07ChunkedEnv (Chunked.delayed t07ChunkedLayout.chunks)
    let expected : MemCell × MemCell :=
      (specObserveC multiNodeShape nonzeroA nonzeroB ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩,
       specObserveC multiNodeShape nonzeroA nonzeroB ⟨1, by decide⟩ ⟨128, by decide⟩ ⟨0, by decide⟩)
    Safe x t07ChunkedInit ∧ Completes x t07ChunkedInit ∧
    Safe y t07ChunkedInit ∧ Completes y t07ChunkedInit ∧
    DistEquiv x y t07ChunkedInit observeChunkedC ∧
    expected = (MemCell.of .fp16 (some (130 : ℝ)), MemCell.of .fp16 (some (132 : ℝ))) ∧
    CompleteOutput x t07ChunkedInit observeChunkedC expected ∧
    CompleteOutput y t07ChunkedInit observeChunkedC expected := by
  intro x y expected
  obtain ⟨sx, cx, sy, cy, heq⟩ :=
    Chunked.overlap t07ChunkedLayout t07ChunkedEnv t07ChunkedInit t07ChunkedLayout_valid observeChunkedC
  obtain ⟨hspec0, hspec1⟩ := multiNode_rank1_spec_values
  have hexp : expected = (MemCell.of .fp16 (some (130 : ℝ)), MemCell.of .fp16 (some (132 : ℝ))) := by
    simp [expected, hspec0, hspec1]
  -- Construct an explicit complete run of `y` (`delayed`: publisher publishes chunks 0 & 1,
  -- receiver awaits flags 0 & 1 then executes `[chunk0, chunk1]`):
  let aP : Agent := .cta t07ChunkedLayout.publisher
  let aR : Agent := .cta t07ChunkedLayout.receiver
  have hnePR : aP ≠ aR := by decide
  let s0 := t07ChunkedInit
  let s1 := s0.putCell (multiNodeShape.aCell 1 0 0) (MemCell.of .fp16 (some (1 : ℝ)))
  let s2 := s1.putCell (multiNodeShape.readyCell 1 0) (MemCell.of .nat 1)
  let s3 := s2.putCell (multiNodeShape.aCell 1 128 0) (MemCell.of .fp16 (some (2 : ℝ)))
  let s4 := s3.putCell (multiNodeShape.readyCell 1 1) (MemCell.of .nat 1)
  let s5 := (t07Chunk 1 128 2).apply canonicalWriter ((t07Chunk 0 0 1).apply canonicalWriter s4)
  -- Helper: no event in `y` is a transfer or fence, so `¬ InFlight` and `¬ PendingFence` hold on any
  -- history without transfers/fences.
  have hnoInf : ∀ (h : History),
      (∀ o ∈ h, ∀ a t, o.event? ≠ some (a, .initiate t)) →
      ∀ p, ¬ InFlight (Machine.trace ⟨s0, h, []⟩) p := by
    intro h hno p ⟨tr, hpos, _⟩
    unfold Transfer.pending Machine.trace at hpos
    have hzero : (h.filterMap Occurrence.event?).countP (fun e => decide (e.2 = .initiate tr)) = 0 := by
      rw [List.countP_eq_zero]
      intro e he
      obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp he
      simp only [decide_eq_true_eq]
      intro htr
      have : o.event? = some (e.1, .initiate tr) := by rw [hoe, ← htr]
      exact hno o ho e.1 tr this
    change 0 < (h.filterMap Occurrence.event?).countP (fun e => decide (e.2 = .initiate tr)) -
      (h.filterMap Occurrence.event?).countP (fun e => decide (e.2 = .complete tr)) at hpos
    rw [hzero] at hpos; simp at hpos
  -- Step-by-step helper for empty-segment + issue transitions of `Chunked.program`
  let em0 : Emission := ⟨aP, .access .store (multiNodeShape.aCell 1 0 0) .plain, .store (MemCell.of .fp16 (some (1 : ℝ)))⟩
  let em1 : Emission := ⟨aP, .bump ⟨.word (multiNodeShape.readyCell 1 0), .set, 1, .atomic .sys .release⟩, .noValue⟩
  let em2 : Emission := ⟨aP, .access .store (multiNodeShape.aCell 1 128 0) .plain, .store (MemCell.of .fp16 (some (2 : ℝ)))⟩
  let em3 : Emission := ⟨aP, .bump ⟨.word (multiNodeShape.readyCell 1 1), .set, 1, .atomic .sys .release⟩, .noValue⟩
  let emW0 : Emission := ⟨aR, .wait (.word (multiNodeShape.readyCell 1 0)) .eq 1 (.atomic .sys .acquire), .noValue⟩
  let emW1 : Emission := ⟨aR, .wait (.word (multiNodeShape.readyCell 1 1)) .eq 1 (.atomic .sys .acquire), .noValue⟩
  let c0 := y.initial s0
  let stepEmptySeg := fun (c : Config Nat) (a : Agent) (i : Nat) (em : Emission) =>
    ({ c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a (some (.waiting em [] (fun _ => i + 1))) } : Config Nat)
  -- Execute publisher cuts 0..3 and receiver cuts 0..2 explicitly!
  let c1 := stepEmptySeg c0 aP 0 em0
  let c2 : Config Nat := { mem := s1, history := c1.history ++ [.issued aP em0], pending := [], pc := Function.update c1.pc aP (some (.ready 1)) }
  let c3 := stepEmptySeg c2 aP 1 em1
  let c4 : Config Nat := { mem := s2, history := c3.history ++ [.issued aP em1], pending := [], pc := Function.update c3.pc aP (some (.ready 2)) }
  let c5 := stepEmptySeg c4 aP 2 em2
  let c6 : Config Nat := { mem := s3, history := c5.history ++ [.issued aP em2], pending := [], pc := Function.update c5.pc aP (some (.ready 3)) }
  let c7 := stepEmptySeg c6 aP 3 em3
  let c8 : Config Nat := { mem := s4, history := c7.history ++ [.issued aP em3], pending := [], pc := Function.update c7.pc aP (some (.ready 4)) }
  let c9 : Config Nat := { c8 with history := c8.history ++ [.segment aP ∅ ∅], pc := Function.update c8.pc aP none }
  let c10 := stepEmptySeg c9 aR 0 emW0
  let c11 : Config Nat := { mem := s4, history := c10.history ++ [.issued aR emW0], pending := [], pc := Function.update c10.pc aR (some (.ready 1)) }
  let c12 := stepEmptySeg c11 aR 1 emW1
  let c13 : Config Nat := { mem := s4, history := c12.history ++ [.issued aR emW1], pending := [], pc := Function.update c12.pc aR (some (.ready 2)) }
  let segR2 := (y.program aR).segment 2
  let c14 : Config Nat :=
    { mem := s5
      history := c13.history ++ [.segment aR (segR2.reads s4) (segR2.writes s4)]
      pending := []
      pc := Function.update c13.pc aR none }
  have hst0 : step y c0 (.agent aP) c1 := by
    have hpc : c0.pc aP = some (.ready 0) := by simp [c0, Launch.initial, y, Chunked.Layout.launch, aP]
    have hseg : (y.program aP).segment 0 = { agent := aP, run := fun s => some s, reads := fun _ => ∅, writes := fun _ => ∅ } := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, Chunked.Cut.segment, t07ChunkedLayout, t07Chunk, aP]
    have hnxt : ((y.program aP).next 0 s0).cursor = some (.waiting em0 [] (fun _ => 1)) := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, t07ChunkedLayout, t07Chunk, aP, Next.cursor, em0]
    have hs := step.segment (mem := s0) hpc hseg.symm rfl (fun _ hp => by simp at hp) rfl
    simpa [c1, stepEmptySeg, c0, Launch.initial, hseg, hnxt] using hs
  have hst1 : step y c1 (.agent aP) c2 := by
    have hpc : c1.pc aP = some (.waiting em0 [] (fun _ => 1)) := by simp [c1, stepEmptySeg, Function.update_self]
    have hacc : em0.event.AccessibleBy y.symm em0.actor := by
      intro k p m hpm; simp [em0, Event.accesses] at hpm; rcases hpm with ⟨_, rfl, _⟩
      exact ⟨trivial, Or.inr (by simp [y, Chunked.Layout.launch, t07ChunkedEnv, GlobalShape.aCell])⟩
    have hinf : ∀ k p m, (k, p, m) ∈ em0.event.accesses → ¬ InFlight c1.trace p := fun _ p _ _ =>
      hnoInf c1.history (fun o ho => by simp [c1, stepEmptySeg, c0, Launch.initial] at ho; subst ho; simp [Occurrence.event?]) p
    have hord : ¬ PendingFence c1.toMachine em0 := by
      rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨_, _, h1⟩, _⟩)
      · obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hfi
        have hm := List.mem_of_getElem? ho; simp [c1, stepEmptySeg, c0, Launch.initial] at hm; subst hm; simp [Occurrence.event?] at hoe
      · simp [em0] at h1
    exact step.fire hpc (fun e he => by simp at he; subst he; decide)
      (.cons hacc hinf hord (.store aP (multiNodeShape.aCell 1 0 0) .plain (MemCell.of .fp16 (some (1 : ℝ)))) (.nil _))
  have hst2 : step y c2 (.agent aP) c3 := by
    have hpc : c2.pc aP = some (.ready 1) := by simp [c2, Function.update_self]
    have hseg : (y.program aP).segment 1 = { agent := aP, run := fun s => some s, reads := fun _ => ∅, writes := fun _ => ∅ } := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, Chunked.Cut.segment, t07ChunkedLayout, t07Chunk, aP]
    have hnxt : ((y.program aP).next 1 s1).cursor = some (.waiting em1 [] (fun _ => 2)) := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, t07ChunkedLayout, t07Chunk, aP, Next.cursor, em1]
    have hs := step.segment (mem := s1) hpc hseg.symm rfl (fun _ hp => by simp at hp) rfl
    simpa [c3, stepEmptySeg, c2, hseg, hnxt] using hs
  have hst3 : step y c3 (.agent aP) c4 := by
    have hpc : c3.pc aP = some (.waiting em1 [] (fun _ => 2)) := by simp [c3, stepEmptySeg, Function.update_self]
    have hacc : em1.event.AccessibleBy y.symm em1.actor := by
      intro k p m hpm; simp [em1, Event.accesses, Bump.accesses] at hpm; rcases hpm with ⟨_, rfl, _⟩
      exact ⟨trivial, Or.inr (by simp [y, Chunked.Layout.launch, t07ChunkedEnv, GlobalShape.readyCell])⟩
    have hinf : ∀ k p m, (k, p, m) ∈ em1.event.accesses → ¬ InFlight c3.trace p := fun _ p _ _ =>
      hnoInf c3.history (fun o ho => by
        simp [c3, stepEmptySeg, c2, c1, c0, Launch.initial] at ho
        rcases ho with rfl | rfl | rfl <;> simp [Occurrence.event?, em0]) p
    have hord : ¬ PendingFence c3.toMachine em1 := by
      rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨_, _, h1⟩, _⟩)
      · obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hfi
        have hm := List.mem_of_getElem? ho; simp [c3, stepEmptySeg, c2, c1, c0, Launch.initial] at hm
        rcases hm with rfl | rfl | rfl <;> simp [Occurrence.event?, em0] at hoe
      · simp [em1] at h1
    exact step.fire hpc (fun e he => by simp at he; subst he; decide)
      (.cons hacc hinf hord (.bump aP ⟨.word (multiNodeShape.readyCell 1 0), .set, 1, .atomic .sys .release⟩ 0 (fun h => by cases h)) (.nil _))
  have hst4 : step y c4 (.agent aP) c5 := by
    have hpc : c4.pc aP = some (.ready 2) := by simp [c4, Function.update_self]
    have hseg : (y.program aP).segment 2 = { agent := aP, run := fun s => some s, reads := fun _ => ∅, writes := fun _ => ∅ } := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, Chunked.Cut.segment, t07ChunkedLayout, t07Chunk, aP]
    have hnxt : ((y.program aP).next 2 s2).cursor = some (.waiting em2 [] (fun _ => 3)) := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, t07ChunkedLayout, t07Chunk, aP, Next.cursor, em2]
    have hs := step.segment (mem := s2) hpc hseg.symm rfl (fun _ hp => by simp at hp) rfl
    simpa [c5, stepEmptySeg, c4, hseg, hnxt] using hs
  have hst5 : step y c5 (.agent aP) c6 := by
    have hpc : c5.pc aP = some (.waiting em2 [] (fun _ => 3)) := by simp [c5, stepEmptySeg, Function.update_self]
    have hacc : em2.event.AccessibleBy y.symm em2.actor := by
      intro k p m hpm; simp [em2, Event.accesses] at hpm; rcases hpm with ⟨_, rfl, _⟩
      exact ⟨trivial, Or.inr (by simp [y, Chunked.Layout.launch, t07ChunkedEnv, GlobalShape.aCell])⟩
    have hinf : ∀ k p m, (k, p, m) ∈ em2.event.accesses → ¬ InFlight c5.trace p := fun _ p _ _ =>
      hnoInf c5.history (fun o ho => by
        simp [c5, stepEmptySeg, c4, c3, c2, c1, c0, Launch.initial] at ho
        rcases ho with rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, em0, em1]) p
    have hord : ¬ PendingFence c5.toMachine em2 := by
      rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨_, _, h1⟩, _⟩)
      · obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hfi
        have hm := List.mem_of_getElem? ho; simp [c5, stepEmptySeg, c4, c3, c2, c1, c0, Launch.initial] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, em0, em1] at hoe
      · simp [em2] at h1
    exact step.fire hpc (fun e he => by simp at he; subst he; decide)
      (.cons hacc hinf hord (.store aP (multiNodeShape.aCell 1 128 0) .plain (MemCell.of .fp16 (some (2 : ℝ)))) (.nil _))
  have hst6 : step y c6 (.agent aP) c7 := by
    have hpc : c6.pc aP = some (.ready 3) := by simp [c6, Function.update_self]
    have hseg : (y.program aP).segment 3 = { agent := aP, run := fun s => some s, reads := fun _ => ∅, writes := fun _ => ∅ } := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, Chunked.Cut.segment, t07ChunkedLayout, t07Chunk, aP]
    have hnxt : ((y.program aP).next 3 s3).cursor = some (.waiting em3 [] (fun _ => 4)) := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, t07ChunkedLayout, t07Chunk, aP, Next.cursor, em3]
    have hs := step.segment (mem := s3) hpc hseg.symm rfl (fun _ hp => by simp at hp) rfl
    simpa [c7, stepEmptySeg, c6, hseg, hnxt] using hs
  have hst7 : step y c7 (.agent aP) c8 := by
    have hpc : c7.pc aP = some (.waiting em3 [] (fun _ => 4)) := by simp [c7, stepEmptySeg, Function.update_self]
    have hacc : em3.event.AccessibleBy y.symm em3.actor := by
      intro k p m hpm; simp [em3, Event.accesses, Bump.accesses] at hpm; rcases hpm with ⟨_, rfl, _⟩
      exact ⟨trivial, Or.inr (by simp [y, Chunked.Layout.launch, t07ChunkedEnv, GlobalShape.readyCell])⟩
    have hinf : ∀ k p m, (k, p, m) ∈ em3.event.accesses → ¬ InFlight c7.trace p := fun _ p _ _ =>
      hnoInf c7.history (fun o ho => by
        simp [c7, stepEmptySeg, c6, c5, c4, c3, c2, c1, c0, Launch.initial] at ho
        rcases ho with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, em0, em1, em2]) p
    have hord : ¬ PendingFence c7.toMachine em3 := by
      rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨_, _, h1⟩, _⟩)
      · obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hfi
        have hm := List.mem_of_getElem? ho; simp [c7, stepEmptySeg, c6, c5, c4, c3, c2, c1, c0, Launch.initial] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, em0, em1, em2] at hoe
      · simp [em3] at h1
    exact step.fire hpc (fun e he => by simp at he; subst he; decide)
      (.cons hacc hinf hord (.bump aP ⟨.word (multiNodeShape.readyCell 1 1), .set, 1, .atomic .sys .release⟩ 0 (fun h => by cases h)) (.nil _))
  have hst8 : step y c8 (.agent aP) c9 := by
    have hpc : c8.pc aP = some (.ready 4) := by simp [c8, Function.update_self]
    have hseg : (y.program aP).segment 4 = { agent := aP, run := fun s => some s, reads := fun _ => ∅, writes := fun _ => ∅ } := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, Protocol.idleSegment, t07ChunkedLayout, t07Chunk, aP]
    have hnxt : ((y.program aP).next 4 s4).cursor = none := by
      simp [y, Chunked.Layout.launch, Chunked.program, Chunked.publish, t07ChunkedLayout, t07Chunk, aP, Next.cursor]
    have hs := step.segment (mem := s4) hpc hseg.symm rfl (fun _ hp => by simp at hp) rfl
    simpa [c9, c8, hseg, hnxt] using hs
  have hyR : y.program aR = Chunked.program (Chunked.delayed t07ChunkedLayout.chunks) t07ChunkedEnv.cells aR := by
    change Chunked.program (if aR = aP then _ else if aR = aR then _ else _) _ _ = _
    rw [if_neg hnePR.symm, if_pos rfl]
  have hst9 : step y c9 (.agent aR) c10 := by
    have hpc : c9.pc aR = some (.ready 0) := by
      simp [c9, c8, c7, c6, c5, c4, c3, c2, c1, stepEmptySeg, Function.update_of_ne hnePR.symm,
        c0, Launch.initial, y, Chunked.Layout.launch, aR]
    have hseg : (y.program aR).segment 0 = { agent := aR, run := fun s => some s, reads := fun _ => ∅, writes := fun _ => ∅ } := by
      rw [hyR]; simp [Chunked.program, Chunked.delayed, Chunked.awaitChunk, Chunked.Cut.segment, t07ChunkedLayout, t07Chunk]
    have hnxt : ((y.program aR).next 0 s4).cursor = some (.waiting emW0 [] (fun _ => 1)) := by
      rw [hyR]; simp [Chunked.program, Chunked.delayed, Chunked.awaitChunk, t07ChunkedLayout, t07Chunk, Next.cursor, emW0]
    have hs := step.segment (mem := s4) hpc hseg.symm rfl (fun _ hp => by simp at hp) rfl
    simpa [c10, stepEmptySeg, c9, hseg, hnxt] using hs
  have hst10 : step y c10 (.agent aR) c11 := by
    have hpc : c10.pc aR = some (.waiting emW0 [] (fun _ => 1)) := by simp [c10, stepEmptySeg, Function.update_self]
    have hacc : emW0.event.AccessibleBy y.symm emW0.actor := by
      intro k p m hpm; simp [emW0, Event.accesses] at hpm; rcases hpm with ⟨_, rfl, _⟩
      exact ⟨trivial, Or.inl rfl⟩
    have hinf : ∀ k p m, (k, p, m) ∈ emW0.event.accesses → ¬ InFlight c10.trace p := fun _ p _ _ =>
      hnoInf c10.history (fun o ho => by
        simp [c10, stepEmptySeg, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, Launch.initial] at ho
        rcases ho with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          simp [Occurrence.event?, em0, em1, em2, em3]) p
    have hord : ¬ PendingFence c10.toMachine emW0 := by
      rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨_, _, h1⟩, _⟩)
      · obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hfi
        have hm := List.mem_of_getElem? ho
        simp [c10, stepEmptySeg, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, Launch.initial] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          simp [Occurrence.event?, em0, em1, em2, em3] at hoe
      · simp [emW0] at h1
    have hread : c10.toMachine.count? y.initialCount (.word (multiNodeShape.readyCell 1 0)) = some 1 := by
      change (s4.cell (multiNodeShape.readyCell 1 0)).readAs .nat = some 1
      have hne1 : multiNodeShape.readyCell 1 0 ≠ multiNodeShape.readyCell 1 1 := by decide
      have hne2 : multiNodeShape.readyCell 1 0 ≠ multiNodeShape.aCell 1 128 0 := by decide
      simp [s4, s3, s2, DistState.cell_putCell_ne _ hne1, DistState.cell_putCell_ne _ hne2, DistState.cell_putCell]
    exact step.fire hpc (fun e he => by simp at he; subst he; decide)
      (.cons hacc hinf hord (.wait aR (.word (multiNodeShape.readyCell 1 0)) .eq 1 (.atomic .sys .acquire) 1 hread rfl) (.nil _))
  have hst11 : step y c11 (.agent aR) c12 := by
    have hpc : c11.pc aR = some (.ready 1) := by simp [c11, Function.update_self]
    have hseg : (y.program aR).segment 1 = { agent := aR, run := fun s => some s, reads := fun _ => ∅, writes := fun _ => ∅ } := by
      rw [hyR]; simp [Chunked.program, Chunked.delayed, Chunked.awaitChunk, Chunked.Cut.segment, t07ChunkedLayout, t07Chunk]
    have hnxt : ((y.program aR).next 1 s4).cursor = some (.waiting emW1 [] (fun _ => 2)) := by
      rw [hyR]; simp [Chunked.program, Chunked.delayed, Chunked.awaitChunk, t07ChunkedLayout, t07Chunk, Next.cursor, emW1]
    have hs := step.segment (mem := s4) hpc hseg.symm rfl (fun _ hp => by simp at hp) rfl
    simpa [c12, stepEmptySeg, c11, hseg, hnxt] using hs
  have hst12 : step y c12 (.agent aR) c13 := by
    have hpc : c12.pc aR = some (.waiting emW1 [] (fun _ => 2)) := by simp [c12, stepEmptySeg, Function.update_self]
    have hacc : emW1.event.AccessibleBy y.symm emW1.actor := by
      intro k p m hpm; simp [emW1, Event.accesses] at hpm; rcases hpm with ⟨_, rfl, _⟩
      exact ⟨trivial, Or.inl rfl⟩
    have hinf : ∀ k p m, (k, p, m) ∈ emW1.event.accesses → ¬ InFlight c12.trace p := fun _ p _ _ =>
      hnoInf c12.history (fun o ho => by
        simp [c12, stepEmptySeg, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, Launch.initial] at ho
        rcases ho with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          simp [Occurrence.event?, em0, em1, em2, em3, emW0]) p
    have hord : ¬ PendingFence c12.toMachine emW1 := by
      rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨_, _, h1⟩, _⟩)
      · obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hfi
        have hm := List.mem_of_getElem? ho
        simp [c12, stepEmptySeg, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, Launch.initial] at hm
        rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          simp [Occurrence.event?, em0, em1, em2, em3, emW0] at hoe
      · simp [emW1] at h1
    have hread : c12.toMachine.count? y.initialCount (.word (multiNodeShape.readyCell 1 1)) = some 1 := by
      change (s4.cell (multiNodeShape.readyCell 1 1)).readAs .nat = some 1
      simp [s4, DistState.cell_putCell]
    exact step.fire hpc (fun e he => by simp at he; subst he; decide)
      (.cons hacc hinf hord (.wait aR (.word (multiNodeShape.readyCell 1 1)) .eq 1 (.atomic .sys .acquire) 1 hread rfl) (.nil _))
  have hst13 : step y c13 (.agent aR) c14 := by
    have hpc : c13.pc aR = some (.ready 2) := by simp [c13, Function.update_self]
    have hsegR2 : segR2 = (⟨t07ChunkedLayout.chunks, none⟩ : Chunked.Cut).segment canonicalWriter aR := by
      change ((y.program aR).segment 2) = _
      rw [hyR]; rfl
    have hown : segR2.agent = aR := by rw [hsegR2]; rfl
    have hacc : ∀ p ∈ segR2.reads s4 ∪ segR2.writes s4, AccessibleAt y.symm aR p ∧ ¬ InFlight c13.trace p := by
      intro p hp
      refine ⟨?_, hnoInf c13.history (fun o ho => by
        simp [c13, c12, stepEmptySeg, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, c0, Launch.initial] at ho
        rcases ho with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          simp [Occurrence.event?, em0, em1, em2, em3, emW0, emW1]) p⟩
      rw [hsegR2] at hp
      simp only [Set.mem_union, Chunked.Cut.segment, t07ChunkedLayout, Set.mem_setOf_eq,
        List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with ⟨c, rfl | rfl, hp'⟩ | ⟨c, rfl | rfl, hp'⟩
      · simp [t07Chunk] at hp'; rcases hp' with rfl | rfl | rfl <;> exact ⟨trivial, Or.inl rfl⟩
      · simp [t07Chunk] at hp'; rcases hp' with rfl | rfl | rfl <;> exact ⟨trivial, Or.inl rfl⟩
      · simp [t07Chunk] at hp'; subst hp'; exact ⟨trivial, Or.inl rfl⟩
      · simp [t07Chunk] at hp'; subst hp'; exact ⟨trivial, Or.inl rfl⟩
    have hrun : segR2.run s4 = some s5 := by rw [hsegR2]; rfl
    have hnxt : ((y.program aR).next 2 s4).cursor = none := by rw [hyR]; rfl
    have hs := step.segment hpc rfl hown hacc hrun
    simpa [c14, c13, hnxt] using hs
  have hrunY : Run y (y.initial s0)
      [.agent aP, .agent aP, .agent aP, .agent aP, .agent aP, .agent aP, .agent aP, .agent aP, .agent aP,
       .agent aR, .agent aR, .agent aR, .agent aR, .agent aR] c14 :=
    .cons hst0 (.cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.cons hst5 (.cons hst6 (.cons hst7
      (.cons hst8 (.cons hst9 (.cons hst10 (.cons hst11 (.cons hst12 (.cons hst13 (.nil _))))))))))))))
  have hcompY : Complete c14 := by
    refine ⟨fun a => ?_, fun _ h => by cases h⟩
    by_cases hR : a = aR
    · subst hR; simp [c14, Function.update_self]
    · by_cases hP : a = aP
      · subst hP; simp [c14, c13, c12, c11, c10, c9, stepEmptySeg, Function.update_of_ne hnePR, Function.update_self]
      · simp [c14, c13, c12, c11, c10, c9, c8, c7, c6, c5, c4, c3, c2, c1, stepEmptySeg,
          Function.update_of_ne hR, Function.update_of_ne hP, c0, Launch.initial, y, Chunked.Layout.launch, aP, aR]
        exact ⟨hP, hR⟩
  have hobsY : observeChunkedC c14.mem.cell = expected := by
    rw [hexp]
    have hs4_a0 : s4.cell (multiNodeShape.aCell 1 0 0) = MemCell.of .fp16 (some (1 : ℝ)) := by
      have h1 : multiNodeShape.aCell 1 0 0 ≠ multiNodeShape.readyCell 1 1 := by decide
      have h2 : multiNodeShape.aCell 1 0 0 ≠ multiNodeShape.aCell 1 128 0 := by decide
      have h3 : multiNodeShape.aCell 1 0 0 ≠ multiNodeShape.readyCell 1 0 := by decide
      simp [s4, s3, s2, s1, DistState.cell_putCell_ne _ h1, DistState.cell_putCell_ne _ h2,
        DistState.cell_putCell_ne _ h3, DistState.cell_putCell]
    have hs4_a1 : s4.cell (multiNodeShape.aCell 1 128 0) = MemCell.of .fp16 (some (2 : ℝ)) := by
      have h1 : multiNodeShape.aCell 1 128 0 ≠ multiNodeShape.readyCell 1 1 := by decide
      simp [s4, s3, DistState.cell_putCell_ne _ h1, DistState.cell_putCell]
    have hs4_b : s4.cell (multiNodeShape.bCell 1 0 0) = MemCell.of .fp16 (some (2 : ℝ)) := by
      have h1 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.readyCell 1 1 := by decide
      have h2 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.aCell 1 128 0 := by decide
      have h3 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.readyCell 1 0 := by decide
      have h4 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.aCell 1 0 0 := by decide
      simp [s4, s3, s2, s1, s0, DistState.cell_putCell_ne _ h1, DistState.cell_putCell_ne _ h2,
        DistState.cell_putCell_ne _ h3, DistState.cell_putCell_ne _ h4]
      unfold t07ChunkedInit
      have hr0 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.readyCell 1 0 := by decide
      have hr1 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.readyCell 1 1 := by decide
      have ha0 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.aCell 1 0 0 := by decide
      have ha1 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.aCell 1 128 0 := by decide
      simp [hr0, hr1, ha0, ha1]
    have hstepA : (t07Chunk 0 0 1).apply canonicalWriter s4 =
        s4.putCell (multiNodeShape.cCell 1 0 0) (MemCell.of .fp16 (some (130 : ℝ))) := by
      unfold Chunked.Chunk.apply t07Chunk
      simp only [List.map_cons, List.map_nil, List.ofFn_succ, List.ofFn_zero, List.foldl_cons, List.foldl_nil,
        Fin.val_zero, List.getElem_cons_zero, hs4_a0, hs4_b, fp16Head_cons, canonicalWriter]
      exact congrArg (s4.putCell (multiNodeShape.cCell 1 0 0)) (congrArg (fun x : ℝ => MemCell.of .fp16 (some x)) (by norm_num))
    have hstepB : s5 = (s4.putCell (multiNodeShape.cCell 1 0 0) (MemCell.of .fp16 (some (130 : ℝ)))).putCell
        (multiNodeShape.cCell 1 128 0) (MemCell.of .fp16 (some (132 : ℝ))) := by
      change (t07Chunk 1 128 2).apply canonicalWriter ((t07Chunk 0 0 1).apply canonicalWriter s4) = _
      rw [hstepA]
      have ha1' : (s4.putCell (multiNodeShape.cCell 1 0 0) (MemCell.of .fp16 (some (130 : ℝ)))).cell
          (multiNodeShape.aCell 1 128 0) = MemCell.of .fp16 (some (2 : ℝ)) := by
        rw [DistState.cell_putCell_ne _ (by decide), hs4_a1]
      have hb' : (s4.putCell (multiNodeShape.cCell 1 0 0) (MemCell.of .fp16 (some (130 : ℝ)))).cell
          (multiNodeShape.bCell 1 0 0) = MemCell.of .fp16 (some (2 : ℝ)) := by
        rw [DistState.cell_putCell_ne _ (by decide), hs4_b]
      unfold Chunked.Chunk.apply t07Chunk
      simp only [List.map_cons, List.map_nil, List.ofFn_succ, List.ofFn_zero, List.foldl_cons, List.foldl_nil,
        Fin.val_zero, List.getElem_cons_zero, ha1', hb', fp16Head_cons, canonicalWriter]
      exact congrArg ((s4.putCell (multiNodeShape.cCell 1 0 0) (MemCell.of .fp16 (some (130 : ℝ)))).putCell
        (multiNodeShape.cCell 1 128 0)) (congrArg (fun x : ℝ => MemCell.of .fp16 (some x)) (by norm_num))
    change (s5.cell (multiNodeShape.cCell 1 0 0), s5.cell (multiNodeShape.cCell 1 128 0)) = _
    rw [hstepB]
    refine Prod.ext ?_ ?_
    · rw [DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell]
    · rw [DistState.cell_putCell]
  have hcoY : CompleteOutput y t07ChunkedInit observeChunkedC expected :=
    ⟨_, c14, hrunY, hcompY, hobsY⟩
  exact ⟨sx, cx, sy, cy, heq, hexp, (heq expected).mpr hcoY, hcoY⟩

private theorem chunked_intoSegment {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {a : Agent} {reads writes : Set Addr}
    (target : h[j]? = some (.segment a reads writes)) (edge : DirectHB l h p i j) :
    ∃ x, h[i]? = some x ∧ x.program? = some a := by
  obtain ⟨x, y, hx, hy, _, po | round | transfer | rel | count | m6 | quiet⟩ := edge
  all_goals rw [target] at hy; cases hy
  · obtain ⟨_, px, py⟩ := po; cases py; exact ⟨x, hx, px⟩
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, atEnd, _⟩ := round
    simp [target, Occurrence.event?] at atEnd
  · obtain ⟨_, _, _, bad⟩ := transfer; cases bad
  · obtain ⟨_, _, _, _, _, bad, _⟩ := rel; cases bad
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, bad, _⟩ := count
    simp [target, Occurrence.event?] at bad
  · obtain ⟨_, edge⟩ := m6.round
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, atEnd, _⟩ := edge
    simp [target, Occurrence.event?] at atEnd
  · obtain ⟨_, _, _, _, atEnd, -, -⟩ := quiet.target
    simp [target, Occurrence.event?] at atEnd

private theorem chunked_firstTileNoHB {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {a : Agent} {reads writes : Set Addr}
    (target : h[j]? = some (.segment a reads writes))
    (fresh : ∀ k < j, ∀ x, h[k]? = some x → x.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hb
  have reject : ∀ {k}, DirectHB l h p k j → False := by
    intro k e
    obtain ⟨x, hx, owner⟩ := chunked_intoSegment target e
    obtain ⟨_, _, _, _, lt, _⟩ := e
    exact fresh k lt x hx owner
  cases hb with
  | single e => exact reject e
  | tail _ e => exact reject e

/-- Negative control on `#244`'s T07-shaped `Chunked` launch: dropping the first chunk's ready
wait from `Chunked.eager` breaks `DRF` and `Safe` via a concrete 3-step racing execution on
`multiNodeShape.aCell 1 0 0`, and also admits a concrete stale-read step writing
`C[1][0, 0] = (55 + 64) * 2 = 238 ≠ 130`. -/
theorem client_chunked_t07_noWait_unsafe :
    let lBad := t07ChunkedLayout.launch t07ChunkedEnv ((Chunked.eager [] t07ChunkedLayout.chunks).drop 1)
    t07ChunkedLayout.Valid t07ChunkedEnv t07ChunkedInit ∧
    (∃ sched f, Run lBad (lBad.initial t07ChunkedInit) sched f ∧ DataRace lBad f.history) ∧
    ¬ DRF lBad t07ChunkedInit ∧
    ¬ Safe lBad t07ChunkedInit ∧
    (∃ sched f, Run lBad (lBad.initial t07ChunkedInit) sched f ∧
      f.mem.cell (multiNodeShape.cCell 1 0 0) = MemCell.of .fp16 (some (238 : ℝ)) ∧
      f.mem.cell (multiNodeShape.cCell 1 0 0) ≠
        specObserveC multiNodeShape nonzeroA nonzeroB ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) := by
  intro lBad
  let aP : Agent := .cta t07ChunkedLayout.publisher
  let aR : Agent := .cta t07ChunkedLayout.receiver
  have hnePR : aP ≠ aR := by decide
  let s0 := t07ChunkedInit
  let s1 := s0.putCell (multiNodeShape.aCell 1 0 0) (MemCell.of .fp16 (some (1 : ℝ)))
  let em0 : Emission := ⟨aP, .access .store (multiNodeShape.aCell 1 0 0) .plain, .store (MemCell.of .fp16 (some (1 : ℝ)))⟩
  let cutP0 := (lBad.program aP).segment 0
  let cutR0 := (lBad.program aR).segment 0
  let occP := Occurrence.segment aP (cutP0.reads s0) (cutP0.writes s0)
  let occR := Occurrence.segment aR (cutR0.reads s1) (cutR0.writes s1)
  let c0 := lBad.initial s0
  let c1 : Config Nat := { c0 with history := [occP], pc := Function.update c0.pc aP (some (.waiting em0 [] (fun _ => 1))) }
  let c2 : Config Nat := { mem := s1, history := [occP, .issued aP em0], pending := [], pc := Function.update c1.pc aP (some (.ready 1)) }
  let s2 := (t07Chunk 0 0 1).apply canonicalWriter s1
  let c3 : Config Nat :=
    { mem := s2
      history := [occP, .issued aP em0, occR]
      pending := []
      pc := Function.update c2.pc aR (((lBad.program aR).next 0 s1).cursor) }
  have hlBadR : lBad.program aR =
      Chunked.program ((Chunked.eager [] t07ChunkedLayout.chunks).drop 1) t07ChunkedEnv.cells aR := by
    change Chunked.program (if aR = aP then _ else if aR = aR then _ else _) _ _ = _
    rw [if_neg hnePR.symm, if_pos rfl]
  have hcutR0 : cutR0 = (Chunked.awaitChunk (t07Chunk 1 128 2) [t07Chunk 0 0 1]).segment canonicalWriter aR := by
    change (lBad.program aR).segment 0 = _
    rw [hlBadR]; rfl
  have hst0 : step lBad c0 (.agent aP) c1 := by
    have hpc : c0.pc aP = some (.ready 0) := by simp [c0, Launch.initial, lBad, Chunked.Layout.launch, aP]
    have hnxt : ((lBad.program aP).next 0 s0).cursor = some (.waiting em0 [] (fun _ => 1)) := by
      simp [lBad, Chunked.Layout.launch, Chunked.program, Chunked.publish, t07ChunkedLayout, t07Chunk, aP, Next.cursor, em0]
    have hacc : ∀ p ∈ cutP0.reads s0 ∪ cutP0.writes s0, AccessibleAt lBad.symm aP p ∧ ¬ InFlight c0.trace p := by
      intro p hp
      simp [cutP0, lBad, Chunked.Layout.launch, Chunked.program, Chunked.publish, Chunked.Cut.segment,
        t07ChunkedLayout, t07Chunk, aP] at hp
    have hs := step.segment (mem := s0) hpc rfl
      (by simp [lBad, Chunked.Layout.launch, Chunked.program, Chunked.publish, Chunked.Cut.segment, t07ChunkedLayout, t07Chunk, aP])
      hacc
      (by simp [c0, Launch.initial, lBad, Chunked.Layout.launch, Chunked.program, Chunked.publish, Chunked.Cut.segment, t07ChunkedLayout, t07Chunk, aP])
    simpa [c1, c0, Launch.initial, occP, hnxt] using hs
  have hst1 : step lBad c1 (.agent aP) c2 := by
    have hpc : c1.pc aP = some (.waiting em0 [] (fun _ => 1)) := by simp [c1, Function.update_self]
    have hacc : em0.event.AccessibleBy lBad.symm em0.actor := by
      intro k p m hpm; simp [em0, Event.accesses] at hpm; rcases hpm with ⟨_, rfl, _⟩
      exact ⟨trivial, Or.inr (by simp [lBad, Chunked.Layout.launch, t07ChunkedEnv, GlobalShape.aCell])⟩
    have hinf : ∀ k p m, (k, p, m) ∈ em0.event.accesses → ¬ InFlight c1.trace p := by
      intro _ p _ _ ⟨tr, hpos, _⟩
      simp [c1, occP, Machine.trace, Occurrence.event?, Transfer.pending] at hpos
    have hord : ¬ PendingFence c1.toMachine em0 := by
      rintro (⟨_, _, idx, _, _, _, _, _, _, _, hfi, _⟩ | ⟨⟨_, _, h1⟩, _⟩)
      · obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hfi
        have hm := List.mem_of_getElem? ho; simp [c1] at hm; subst hm; simp [occP, Occurrence.event?] at hoe
      · simp [em0] at h1
    exact step.fire hpc (fun e he => by simp at he; subst he; decide)
      (.cons hacc hinf hord (.store aP (multiNodeShape.aCell 1 0 0) .plain (MemCell.of .fp16 (some (1 : ℝ)))) (.nil _))
  have hst2 : step lBad c2 (.agent aR) c3 := by
    have hpc : c2.pc aR = some (.ready 0) := by
      simp [c2, c1, Function.update_of_ne hnePR.symm, c0, Launch.initial, lBad, Chunked.Layout.launch, aR]
    have hown : cutR0.agent = aR := by rw [hcutR0]; rfl
    have hacc : ∀ p ∈ cutR0.reads s1 ∪ cutR0.writes s1, AccessibleAt lBad.symm aR p ∧ ¬ InFlight c2.trace p := by
      intro p hp
      refine ⟨?_, fun ⟨tr, hpos, _⟩ => by
        simp [c2, occP, Machine.trace, Occurrence.event?, em0, Transfer.pending] at hpos⟩
      rw [hcutR0] at hp
      simp only [Set.mem_union, Chunked.awaitChunk, Chunked.Cut.segment, Set.mem_setOf_eq,
        List.mem_singleton, exists_eq_left] at hp
      rcases hp with hp' | hp'
      · simp [t07Chunk] at hp'; rcases hp' with rfl | rfl | rfl <;> exact ⟨trivial, Or.inl rfl⟩
      · simp [t07Chunk] at hp'; subst hp'; exact ⟨trivial, Or.inl rfl⟩
    have hrun : cutR0.run s1 = some s2 := by rw [hcutR0]; rfl
    exact step.segment hpc rfl hown hacc hrun
  have hrunRace : Run lBad (lBad.initial s0) [.agent aP, .agent aP, .agent aR] c3 :=
    .cons hst0 (.cons hst1 (.cons hst2 (.nil _)))
  have hrace : DataRace lBad c3.history := by
    refine ⟨1, 2, .issued aP em0, occR, multiNodeShape.aCell 1 0 0, .store, .load, .plain, .plain,
      by decide, rfl, rfl, ?_, ?_, Or.inl rfl, ?_, ?_⟩
    · simp [Occurrence.access, em0, Event.accesses]
    · simp [occR, Occurrence.access, hcutR0, Chunked.awaitChunk, Chunked.Cut.segment, t07Chunk]
      exact Or.inl ⟨.fp16, some 1, rfl⟩
    · simp [Mode.AtomicFor]
    · apply chunked_firstTileNoHB (a := aR) (reads := cutR0.reads s1) (writes := cutR0.writes s1) rfl
      intro k hk x hx
      interval_cases k <;> simp [c3] at hx <;> subst hx <;> simp [occP, Occurrence.program?, hnePR]
  -- Also exhibit a 1-step stale-read run where `aR` runs first on `s0` (reading `A[1][0, 0] = 55`)
  -- and writes `C[1][0, 0] = (55 + 64) * 2 = 238 ≠ 130`:
  let sBad := (t07Chunk 0 0 1).apply canonicalWriter s0
  let cBad : Config Nat :=
    { mem := sBad
      history := [.segment aR (cutR0.reads s0) (cutR0.writes s0)]
      pending := []
      pc := Function.update c0.pc aR (((lBad.program aR).next 0 s0).cursor) }
  have hstBad : step lBad c0 (.agent aR) cBad := by
    have hpc : c0.pc aR = some (.ready 0) := by simp [c0, Launch.initial, lBad, Chunked.Layout.launch, aR]
    have hown : cutR0.agent = aR := by rw [hcutR0]; rfl
    have hacc : ∀ p ∈ cutR0.reads s0 ∪ cutR0.writes s0, AccessibleAt lBad.symm aR p ∧ ¬ InFlight c0.trace p := by
      intro p hp
      refine ⟨?_, fun ⟨tr, hpos, _⟩ => by simp [c0, Launch.initial, Machine.trace, Transfer.pending] at hpos⟩
      rw [hcutR0] at hp
      simp only [Set.mem_union, Chunked.awaitChunk, Chunked.Cut.segment, Set.mem_setOf_eq,
        List.mem_singleton, exists_eq_left] at hp
      rcases hp with hp' | hp'
      · simp [t07Chunk] at hp'; rcases hp' with rfl | rfl | rfl <;> exact ⟨trivial, Or.inl rfl⟩
      · simp [t07Chunk] at hp'; subst hp'; exact ⟨trivial, Or.inl rfl⟩
    have hrun : cutR0.run s0 = some sBad := by rw [hcutR0]; rfl
    have hs := step.segment hpc rfl hown hacc hrun
    simpa [cBad, c0, Launch.initial] using hs
  have hval238 : sBad.cell (multiNodeShape.cCell 1 0 0) = MemCell.of .fp16 (some (238 : ℝ)) := by
    have ha0 : s0.cell (multiNodeShape.aCell 1 0 0) = MemCell.of .fp16 (some (55 : ℝ)) := by
      unfold s0 t07ChunkedInit
      have h1 : multiNodeShape.aCell 1 0 0 ≠ multiNodeShape.readyCell 1 0 := by decide
      have h2 : multiNodeShape.aCell 1 0 0 ≠ multiNodeShape.readyCell 1 1 := by decide
      simp [h1, h2]
    have hb0 : s0.cell (multiNodeShape.bCell 1 0 0) = MemCell.of .fp16 (some (2 : ℝ)) := by
      unfold s0 t07ChunkedInit
      have h1 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.readyCell 1 0 := by decide
      have h2 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.readyCell 1 1 := by decide
      have h3 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.aCell 1 0 0 := by decide
      have h4 : multiNodeShape.bCell 1 0 0 ≠ multiNodeShape.aCell 1 128 0 := by decide
      simp [h1, h2, h3, h4]
    unfold sBad Chunked.Chunk.apply t07Chunk
    simp [ha0, hb0, fp16Head_cons, canonicalWriter]
    exact congrArg (fun x : ℝ => MemCell.of .fp16 (some x)) (by norm_num)
  have hne130 : sBad.cell (multiNodeShape.cCell 1 0 0) ≠
      specObserveC multiNodeShape nonzeroA nonzeroB ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ := by
    rw [hval238, multiNode_rank1_spec_values.1]
    intro heq
    have hv := congrArg (fun m => m.readAs .fp16) heq
    simp [MemCell.of, MemCell.readAs] at hv
    have hr : (238 : ℝ) = (130 : ℝ) := WithBot.coe_inj.mp hv
    norm_num at hr
  refine ⟨t07ChunkedLayout_valid, ⟨_, c3, hrunRace, hrace⟩,
    fun hdrf => hdrf _ _ hrunRace hrace, fun ⟨_, hdrf, _⟩ => hdrf _ _ hrunRace hrace,
    ⟨[.agent aR], cBad, .cons hstBad (.nil _), hval238, hne130⟩⟩

/-! ### Section 3: Axiom and trust-assumption audits -/

#axiomsClean client_4x2_equiv_seq
#axiomsClean client_1x2_straddle_equiv_seq
#axiomsClean client_4x2_noWait_not_equiv
#axiomsClean client_1x2_straddle_noWait_not_equiv
#axiomsClean t07ChunkedLayout_valid
#axiomsClean client_chunked_t07_overlap
#axiomsClean client_chunked_t07_noWait_unsafe

#print_trust_assumptions client_4x2_equiv_seq
#print_trust_assumptions client_1x2_straddle_equiv_seq
#print_trust_assumptions client_4x2_noWait_not_equiv
#print_trust_assumptions client_1x2_straddle_noWait_not_equiv
#print_trust_assumptions t07ChunkedLayout_valid
#print_trust_assumptions client_chunked_t07_overlap
#print_trust_assumptions client_chunked_t07_noWait_unsafe

end
end VeriTile.Tests.Equiv.AgGemmOverlap
