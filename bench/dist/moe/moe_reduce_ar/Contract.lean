import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.moe_reduce_ar.Proofs.Reference

/-! Eight-actor distributed contract for MoE D5 (`moe_reduce_ar`, `#188`).

Combines the overlapped grouped-GEMM producer (`D5:395-401`, repaired with a GPU
`acq_rel` counter RMW under `repairCounter = true` following D4 decision `cs` (a),
or the pinned release-only counter under `repairCounter = false`) and the
`reduce_topk_allreduce_kernel` consumer (`D5:563-642`, repaired with a pre-publish
grid barrier under `withPreBarrier = true`, or the pinned missing-prebarrier path
under `withPreBarrier = false`) in a single `Dist.Launch` on a fixed 2-rank ×
2-slot × 2-column geometry:

- 4 post-GEMM producer CTAs (`prod r k`, `r k : Fin 2`, 1-D grid coordinate `[k.val]`):
  write both columns of slot `k` into `grouped_gemm_out`, execute the counter RMW on
  `gemm_counter[0]` (`GPU .acqRel` if `repairCounter = true`, else `GPU .release`),
  and on the last CTA (`old = 1`) publish `gemm_done_flag[0]` (`SYS .release`, `+1`)
  followed by the plain `tl.store(gemm_counter + 0, 0)` reset.
- 4 consumer CTAs (`cons r p`, `r p : Fin 2`, 1-D grid coordinate `[2 + p.val]`):
  wait on `gemm_done_flag[0] == 1` (`GPU .acquire`), sum both local expert slots into
  `symm_reduce_buffer[p]`, synchronize via a single-counter `barrier_on_this_grid`
  model, hand-written after the frontend's `Call.gridBarrier` lowering and not derived
  from it (`gridBar r := .rendezvous r.val`, `.gpu .release`
  `+1` bump and `.gpu .acquire` `≥ phase * 2` wait: phase 1 `≥ 2` pre-publish when
  `withPreBarrier = true`, phase 2 `≥ 4` post-poll when `withPreBarrier = true` or
  phase 1 `≥ 2` when `withPreBarrier = false`), have `cons r 0` publish
  `topk_done_ptr[0] = 1` (`SYS .release`) and poll both ranks' `topk_done_ptr[0] == 1`
  (`SYS .acquire`), and sum both ranks' `symm_reduce_buffer[p]` into
  `symm_output_buffer[p]`.

Payload cells use dtype-erased S3 reals (`MemCell.real`); software-BF16 exactness
connects through `Reference.exact_bf16_coordinate` under explicit intermediate-sum
representability hypotheses (`w, B1 (a)`). No hardware floating-point rounding claim
is made.

**Precondition.** `ClearedD5Flags` is taken as a hypothesis and is not proved. At source
level it rests on the host prologue `D5:670-674`: the zeroing at `D5:670-672`, the §5.9 host
barrier `nvshmem_barrier_all_on_stream` at `D5:673`, and the B3(b) stream join
`reduce_stream.wait_stream` at `D5:674`.

**Abstractions.** This is a hand-built abstract model. No machine check ties it to the pinned
source (`check_sources.py` does not read this file).
- 2 ranks × 2 producer CTAs × 2 consumer CTAs, 1 token, 1 chunk, 2 columns, instead of
  `NUM_COMM_SM = 32` consumer CTAs and the multi-chunk loops of `run_moe_reduce_ar`.
- Segments are real-valued cell actions that abstract `tl.dot`, routing, `consume_token`,
  and the `fp32` local / BF16 cross-rank accumulation (`D5:607-614`, `D5:637-641`).
- The producer GEMM kernel (compute stream) and `reduce_topk_allreduce_kernel` (reduce
  stream, cooperative grid) are two launches on two streams. The model merges them into one
  `Dist.Launch`, whose grid-barrier roster holds only the consumer CTAs.
- Only the non-persistent producer (`D5:395-401`, the `persistent=False` default) is
  modelled; the persistent producer (`D5:476-482`, E4) is not.
- The source has one `grid_barrier` word per rank, which the host never resets. The model
  uses a fresh `.rendezvous r` counter per call.

**Source assumptions.** `#print_trust_assumptions` prints `none` on the model's theorems
because the model takes its primitives as given. Representing the pinned source rests on:
- A1 (a)/(b): the scope and semantic vocabulary of `atomic_add`, `st`, `ld` and `dl.wait`;
- A3 (b): the `dl.wait` at `D5:591` and the `while ld(...) != 1` poll at `D5:619-622`, each
  taken as one blocking event;
- A8: system-scope atomics on peer memory;
- A9: `barrier_on_this_grid` in a cooperative launch, as a rendezvous of the launch's CTAs;
- A14: each producer CTA taken as one whole-CTA agent across
  `__syncthreads(); if thread_idx == 0:` (`D5:395-397`), under exception E3.

**Open at source level.** The compiled-body connection of a repaired kernel, 32-CTA and
multi-chunk geometry, repeated-call reuse (see `d5_two_call_reuse`), completion of arbitrary
distributed schedules, and physical GPU execution. -/

namespace VeriTile.Bench.MoeReduceAR.Contract
open VeriTile.Triton VeriTile.Dist
open scoped BigOperators
open private cell_write_of_visible cell_write_of_not_visible DistState.write from VeriTile.Dist.State

/-- Post-GEMM real input tensor: `input r k p` is rank `r`, expert slot `k`, column `p`. -/
abbrev Inputs := Fin 2 → Fin 2 → Fin 2 → ℝ

/-- Producer GEMM output cell for rank `r`, expert slot `k`, column `p`. -/
def gemmCell (r k p : Nat) : Addr := ⟨.global r, "grouped_gemm_out", 2 * k + p⟩

/-- Producer arrival counter cell `gemm_counter[0]` on rank `r`. -/
def cntCell (r : Nat) : Addr := ⟨.global r, "gemm_counter", 0⟩

/-- Producer-to-consumer chunk ready flag `gemm_done_flag[0]` on rank `r`. -/
def gemmDoneCell (r : Nat) : Addr := ⟨.global r, "gemm_done_flag", 0⟩

/-- Symmetric local top-k reduced buffer cell `symm_reduce_buffer[p]` on rank `r`. -/
def reduceCell (r p : Nat) : Addr := ⟨.global r, "symm_reduce_buffer", p⟩

/-- Symmetric cross-PE ready flag `topk_done_ptr[0]` on rank `r`. -/
def topkDoneCell (r : Nat) : Addr := ⟨.global r, "topk_done_ptr", 0⟩

/-- Symmetric final allreduce output cell `symm_output_buffer[p]` on rank `r`. -/
def outCell (r p : Nat) : Addr := ⟨.global r, "symm_output_buffer", p⟩

/-- Symmetric regions matching `MoEReduceARContext.__post_init__` (`D5:297-301`). -/
def isSymm : RegionName → Bool
  | "symm_reduce_buffer" | "topk_done_ptr" | "symm_output_buffer" => true
  | _ => false

/-- Producer CTA `k` on rank `r` (1-D coordinate `[k.val]`). -/
def prod (r k : Fin 2) : Agent := .cta ⟨r.val, [k.val]⟩

/-- Consumer CTA `p` on rank `r` (1-D coordinate `[2 + p.val]`). -/
def cons (r p : Fin 2) : Agent := .cta ⟨r.val, [2 + p.val]⟩

/-- Single per-rank rendezvous counter for `barrier_on_this_grid` on rank `r`
(phase 1 threshold `2`, phase 2 threshold `4`), modelled after (hand-written, not derived
from) the frontend's single-counter `.release`/`.acquire` `phase * participants` lowering of
`Call.gridBarrier`, which uses `Counter.rendezvous (2 * key)` with participants from
`cooperativeGrid`. -/
def gridBar (r : Fin 2) : Counter := .rendezvous r.val

/-- Program counter for the 8-actor D5 launch. -/
inductive PC where
  | prodStore
  | prodPublish
  | prodReset
  | prodDone
  | consGemmWait
  | consLocalReduce
  | consPreWait
  | consPublish
  | consPoll0
  | consPoll1
  | consPostArrive
  | consPostWait
  | consAllReduce
  deriving DecidableEq

/-- Read a real value from a `MemCell`, defaulting to `0` if absent. -/
noncomputable def readReal (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some (some x) => x
  | _ => 0

@[simp] theorem readReal_real (x : ℝ) : readReal (MemCell.real x) = x := by
  simp [readReal, MemCell.real]

/-- Initial flag precondition: `gemm_counter`, `gemm_done_flag`, and `topk_done_ptr`
start at `0` on both ranks. The theorems take it as a hypothesis; it is not proved. At source
level it rests on the host zeroing at `D5:670-672`, `nvshmem_barrier_all_on_stream` at
`D5:673` (a §5.9 host barrier; §5.9 admits one call per history), and
`reduce_stream.wait_stream` at `D5:674` (B3(b) stream join). The model proves none of these. -/
def ClearedD5Flags (s : DistState) : Prop :=
  ∀ r : Fin 2,
    s.cell (cntCell r.val) = .of .nat 0 ∧
    s.cell (gemmDoneCell r.val) = .of .nat 0 ∧
    s.cell (topkDoneCell r.val) = .of .nat 0

/-- Model of the host-side flag reset between consecutive calls (`D5:671-672`): clears
`gemm_done_flag` and `topk_done_ptr` on both ranks and preserves all other cells. The source
also zeroes `gemm_counter` at `D5:670`; the model omits that write and relies instead on
call 1's kernel reset (`D5:401`), which `d5_post` proves leaves `gemm_counter = 0`. The reset
is a pure state update at an assumed global quiescent point; `d5_two_call_reuse` lists the
inter-call orders this assumes. -/
noncomputable def resetHostFlags (s : DistState) : DistState :=
  let s1 := (s.putCell (gemmDoneCell 0) (.of .nat 0)).putCell (gemmDoneCell 1) (.of .nat 0)
  (s1.putCell (topkDoneCell 0) (.of .nat 0)).putCell (topkDoneCell 1) (.of .nat 0)

/-- Addresses written by any step of `d5Launch`. -/
def WrittenByD5 (p : Addr) : Prop :=
  (∃ r k c : Fin 2, p = gemmCell r.val k.val c.val) ∨
  (∃ r : Fin 2, p = cntCell r.val) ∨
  (∃ r : Fin 2, p = gemmDoneCell r.val) ∨
  (∃ r c : Fin 2, p = reduceCell r.val c.val) ∨
  (∃ r : Fin 2, p = topkDoneCell r.val) ∨
  (∃ r c : Fin 2, p = outCell r.val c.val)

/-- Canonical covering reduction order `0 + 1` for `Reference.output`. -/
def canonOrder : Fin 2 → Fin 1 × Fin 2 → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

theorem canonOrder_covers (dst : Fin 2) (tc : Fin 1 × Fin 2) :
    (canonOrder dst tc).Covers := by
  refine ⟨by simp [canonOrder, ReduceOrder.leaves], fun q => ?_⟩
  fin_cases q <;> simp [canonOrder, ReduceOrder.leaves]

/-- Embed 2×2×2 `Inputs` into `Reference.output`'s `(ranks, tokens=1, slots=2, cols=2)` shape. -/
def toRefRows (inp : Inputs) : Fin 2 → Fin 1 → Fin 2 → Fin 2 → ℝ :=
  fun r _ k c => inp r k c

/-- Expected coordinate at `(dst, p)` under signed S7.3 `Reference.output`. -/
noncomputable def expectedOutput (inp : Inputs) (dst p : Fin 2) : ℝ :=
  Reference.output canonOrder (toRefRows inp) dst (0, p)

theorem expectedOutput_eq (inp : Inputs) (dst p : Fin 2) :
    expectedOutput inp dst p =
      (inp 0 0 p + inp 0 1 p) + (inp 1 0 p + inp 1 1 p) := by
  unfold expectedOutput
  rw [Reference.output_of_covers _ _ _ _ _ (canonOrder_covers dst (0, p))]
  simp [toRefRows, Fin.sum_univ_two]

/-! ### Local-view write helpers -/

/-- Write a single cell in CTA `a`'s local view via `DistState.setView`. -/
noncomputable def writeLocalCell (σ : DistState) (a : Agent) (reg : RegionName)
    (off : Nat) (val : MemCell) : DistState :=
  σ.setView a { σ.view a with
    mem := fun r' o' => if r' = reg ∧ o' = off then val else (σ.view a).mem r' o' }

/-- Write two cells in CTA `a`'s local view via a single `DistState.setView`. -/
noncomputable def writeLocalCell2 (σ : DistState) (a : Agent) (reg : RegionName)
    (off₀ : Nat) (val₀ : MemCell) (off₁ : Nat) (val₁ : MemCell) : DistState :=
  σ.setView a { σ.view a with
    mem := fun r' o' =>
      if r' = reg ∧ o' = off₁ then val₁
      else if r' = reg ∧ o' = off₀ then val₀
      else (σ.view a).mem r' o' }

theorem writeLocalCell_cell (σ : DistState) {r : Nat} {c : Cta} (reg : RegionName)
    (off : Nat) (val : MemCell)
    (hvis0 : ViewName.Visible (.cta c) ⟨.global r, reg, off⟩)
    (hplain : ViewName.address (.cta c) reg off = ⟨.global r, reg, off⟩) (q : Addr) :
    (writeLocalCell σ (.cta c) reg off val).cell q =
      if q = ⟨.global r, reg, off⟩ then val else σ.cell q := by
  unfold writeLocalCell
  rw [DistState.setView_eq_setSubView]
  change (DistState.write σ (.cta c) _).cell q = _
  by_cases hvis : ViewName.Visible (.cta c) q
  · rw [cell_write_of_visible σ (.cta c) _ q hvis]
    dsimp only
    have hiff : (ViewName.name (.cta c) q hvis = reg ∧ q.offset = off) ↔ q = ⟨.global r, reg, off⟩ := by
      constructor
      · rintro ⟨hn, ho⟩
        have h1 := ViewName.address_name (.cta c) q hvis
        rw [hn, ho, hplain] at h1
        exact h1.symm
      · rintro rfl
        have hna := ViewName.name_address (.cta c) reg off (by rw [hplain]; exact hvis0)
        exact ⟨by simpa [hplain] using hna, rfl⟩
    by_cases hq : q = ⟨.global r, reg, off⟩
    · rw [if_pos (hiff.mpr hq), if_pos hq]
    · have hnot : ¬ (ViewName.name (.cta c) q hvis = reg ∧ q.offset = off) := mt hiff.mp hq
      simp only [hq, hnot, ↓reduceIte]
      have hv : (σ.view (.cta c)).mem (ViewName.name (.cta c) q hvis) q.offset =
          σ.cell (ViewName.address (.cta c) (ViewName.name (.cta c) q hvis) q.offset) := rfl
      rw [hv, ViewName.address_name]
  · rw [cell_write_of_not_visible σ (.cta c) _ q hvis]
    have hne : q ≠ ⟨.global r, reg, off⟩ := fun h => hvis (h ▸ hvis0)
    simp [hne]

theorem writeLocalCell2_cell (σ : DistState) {r : Nat} {c : Cta} (reg : RegionName)
    (off₀ : Nat) (val₀ : MemCell) (off₁ : Nat) (val₁ : MemCell)
    (hvis₀ : ViewName.Visible (.cta c) ⟨.global r, reg, off₀⟩)
    (hplain₀ : ViewName.address (.cta c) reg off₀ = ⟨.global r, reg, off₀⟩)
    (hvis₁ : ViewName.Visible (.cta c) ⟨.global r, reg, off₁⟩)
    (hplain₁ : ViewName.address (.cta c) reg off₁ = ⟨.global r, reg, off₁⟩) (q : Addr) :
    (writeLocalCell2 σ (.cta c) reg off₀ val₀ off₁ val₁).cell q =
      if q = ⟨.global r, reg, off₁⟩ then val₁
      else if q = ⟨.global r, reg, off₀⟩ then val₀
      else σ.cell q := by
  unfold writeLocalCell2
  rw [DistState.setView_eq_setSubView]
  change (DistState.write σ (.cta c) _).cell q = _
  by_cases hvis : ViewName.Visible (.cta c) q
  · rw [cell_write_of_visible σ (.cta c) _ q hvis]
    dsimp only
    have hiff₁ : (ViewName.name (.cta c) q hvis = reg ∧ q.offset = off₁) ↔ q = ⟨.global r, reg, off₁⟩ := by
      constructor
      · rintro ⟨hn, ho⟩; have h1 := ViewName.address_name (.cta c) q hvis; rw [hn, ho, hplain₁] at h1; exact h1.symm
      · rintro rfl; have hna := ViewName.name_address (.cta c) reg off₁ (by rw [hplain₁]; exact hvis₁); exact ⟨by simpa [hplain₁] using hna, rfl⟩
    have hiff₀ : (ViewName.name (.cta c) q hvis = reg ∧ q.offset = off₀) ↔ q = ⟨.global r, reg, off₀⟩ := by
      constructor
      · rintro ⟨hn, ho⟩; have h1 := ViewName.address_name (.cta c) q hvis; rw [hn, ho, hplain₀] at h1; exact h1.symm
      · rintro rfl; have hna := ViewName.name_address (.cta c) reg off₀ (by rw [hplain₀]; exact hvis₀); exact ⟨by simpa [hplain₀] using hna, rfl⟩
    by_cases hq₁ : q = ⟨.global r, reg, off₁⟩
    · rw [if_pos (hiff₁.mpr hq₁), if_pos hq₁]
    · rw [if_neg (mt hiff₁.mp hq₁), if_neg hq₁]
      by_cases hq₀ : q = ⟨.global r, reg, off₀⟩
      · rw [if_pos (hiff₀.mpr hq₀), if_pos hq₀]
      · rw [if_neg (mt hiff₀.mp hq₀), if_neg hq₀]
        have hv : (σ.view (.cta c)).mem (ViewName.name (.cta c) q hvis) q.offset =
            σ.cell (ViewName.address (.cta c) (ViewName.name (.cta c) q hvis) q.offset) := rfl
        rw [hv, ViewName.address_name]
  · rw [cell_write_of_not_visible σ (.cta c) _ q hvis]
    have hne₁ : q ≠ ⟨.global r, reg, off₁⟩ := fun h => hvis (h ▸ hvis₁)
    have hne₀ : q ≠ ⟨.global r, reg, off₀⟩ := fun h => hvis (h ▸ hvis₀)
    simp [hne₁, hne₀]

private theorem sameLocal_setView_self (σ : DistState) (c : Cta) (mem' : RegionName → Nat → MemCell) :
    DistState.SameLocal (.cta c) σ (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }) := by
  unfold DistState.SameLocal
  have hview : (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }).view (.cta c) =
      { σ.view (.cta c) with mem := mem' } :=
    DistState.view_setView rfl σ _ rfl rfl rfl
  rw [hview]

private theorem sameLocal_setView_other (σ : DistState) (c : Cta) (b : Agent)
    (mem' : RegionName → Nat → MemCell)
    (h1 : ¬ b.within (.cta c)) :
    DistState.SameLocal b σ (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }) :=
  DistState.sameLocal_setView_ne σ (fun heq => h1 (by subst heq; simp [Agent.within, Agent.cta?])) _

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂) (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  have h1' := congrArg (fun b => { b with mem := (σ₃.view a).mem }) h1
  dsimp only at h1'
  exact h1'.trans h2

private theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at *
  have h' := congrArg (fun b => { b with mem := (σ₁.view a).mem }) h
  dsimp only at h'
  exact h'.symm

private theorem prod_vis (r k : Fin 2) (reg : RegionName) (off : Nat) :
    ViewName.Visible (prod r k) ⟨.global r.val, reg, off⟩ := by
  fin_cases r <;> fin_cases k <;> rfl

private theorem prod_plain_gemm (r k : Fin 2) (off : Nat) :
    ViewName.address (prod r k) "grouped_gemm_out" off = ⟨.global r.val, "grouped_gemm_out", off⟩ := by
  fin_cases r <;> fin_cases k <;> rfl

private theorem prod_plain_cnt (r k : Fin 2) (off : Nat) :
    ViewName.address (prod r k) "gemm_counter" off = ⟨.global r.val, "gemm_counter", off⟩ := by
  fin_cases r <;> fin_cases k <;> rfl

private theorem cons_vis (r p : Fin 2) (reg : RegionName) (off : Nat) :
    ViewName.Visible (cons r p) ⟨.global r.val, reg, off⟩ := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem cons_plain_red (r p : Fin 2) (off : Nat) :
    ViewName.address (cons r p) "symm_reduce_buffer" off = ⟨.global r.val, "symm_reduce_buffer", off⟩ := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem cons_plain_out (r p : Fin 2) (off : Nat) :
    ViewName.address (cons r p) "symm_output_buffer" off = ⟨.global r.val, "symm_output_buffer", off⟩ := by
  fin_cases r <;> fin_cases p <;> rfl

/-! ### Segments and `FootprintSound` -/

/-- Empty no-op segment for agent `a`. -/
def emptySeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

theorem emptySeg_sound (a : Agent) : (emptySeg a).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun q _; cases Option.some.inj hrun; rfl
  · intro σ σ' hrun
    cases Option.some.inj hrun
    refine ⟨⟨σ.view a, ?_⟩, fun b _ _ => rfl⟩
    exact (DistState.setView_view σ a).symm
  · intro σ₁ σ₂ _ hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases Option.some.inj hrun
    exact ⟨σ₂, rfl, fun _ h => False.elim h, hloc⟩

/-- Producer post-GEMM store segment for `(r, k)`: writes columns 0 and 1 of slot `k`. -/
noncomputable def prodStoreSeg (inp : Inputs) (r k : Fin 2) : Segment where
  agent := prod r k
  reads _ := ∅
  writes _ := {gemmCell r.val k.val 0, gemmCell r.val k.val 1}
  run s := some (writeLocalCell2 s (prod r k) "grouped_gemm_out"
    (2 * k.val + 0) (MemCell.real (inp r k 0))
    (2 * k.val + 1) (MemCell.real (inp r k 1)))

theorem prodStoreSeg_cell (inp : Inputs) (r k : Fin 2) (s : DistState) (q : Addr) :
    (writeLocalCell2 s (prod r k) "grouped_gemm_out"
      (2 * k.val + 0) (MemCell.real (inp r k 0))
      (2 * k.val + 1) (MemCell.real (inp r k 1))).cell q =
    if q = gemmCell r.val k.val 1 then MemCell.real (inp r k 1)
    else if q = gemmCell r.val k.val 0 then MemCell.real (inp r k 0)
    else s.cell q :=
  writeLocalCell2_cell s "grouped_gemm_out" _ _ _ _
    (prod_vis r k _ _) (prod_plain_gemm r k _)
    (prod_vis r k _ _) (prod_plain_gemm r k _) q

theorem prodStoreSeg_sound (inp : Inputs) (r k : Fin 2) :
    (prodStoreSeg inp r k).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun q hq
    cases Option.some.inj hrun
    simp only [prodStoreSeg, Set.mem_insert_iff, Set.mem_singleton_iff, not_or] at hq
    rw [prodStoreSeg_cell, if_neg hq.2, if_neg hq.1]
  · intro σ σ' hrun
    cases Option.some.inj hrun
    exact ⟨⟨_, rfl⟩, fun b h1 _ => sameLocal_setView_other σ ⟨r.val, [k.val]⟩ b _ h1⟩
  · intro σ₁ σ₂ _ hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases Option.some.inj hrun
    refine ⟨_, rfl, ?_, ?_⟩
    · intro q hq
      simp only [prodStoreSeg, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rw [prodStoreSeg_cell, prodStoreSeg_cell]
      rcases hq with rfl | rfl <;> simp
    · exact sameLocal_trans (sameLocal_symm (sameLocal_setView_self σ₁ ⟨r.val, [k.val]⟩ _))
        (sameLocal_trans hloc (sameLocal_setView_self σ₂ ⟨r.val, [k.val]⟩ _))

/-- Plain counter reset segment (`D5:401`): writes `0` to `cntCell r`. -/
noncomputable def prodResetSeg (r k : Fin 2) : Segment where
  agent := prod r k
  reads _ := ∅
  writes _ := {cntCell r.val}
  run s := some (writeLocalCell s (prod r k) "gemm_counter" 0 (.of .nat 0))

theorem prodResetSeg_cell (r k : Fin 2) (s : DistState) (q : Addr) :
    (writeLocalCell s (prod r k) "gemm_counter" 0 (.of .nat 0)).cell q =
    if q = cntCell r.val then .of .nat 0 else s.cell q :=
  writeLocalCell_cell s "gemm_counter" 0 (.of .nat 0)
    (prod_vis r k _ _) (prod_plain_cnt r k _) q

theorem prodResetSeg_sound (r k : Fin 2) : (prodResetSeg r k).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun q hq
    cases Option.some.inj hrun
    simp only [prodResetSeg, Set.mem_singleton_iff] at hq
    rw [prodResetSeg_cell, if_neg hq]
  · intro σ σ' hrun
    cases Option.some.inj hrun
    exact ⟨⟨_, rfl⟩, fun b h1 _ => sameLocal_setView_other σ ⟨r.val, [k.val]⟩ b _ h1⟩
  · intro σ₁ σ₂ _ hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases Option.some.inj hrun
    refine ⟨_, rfl, ?_, ?_⟩
    · intro q hq
      simp only [prodResetSeg, Set.mem_singleton_iff] at hq
      subst hq
      rw [prodResetSeg_cell, prodResetSeg_cell, if_pos rfl, if_pos rfl]
    · exact sameLocal_trans (sameLocal_symm (sameLocal_setView_self σ₁ ⟨r.val, [k.val]⟩ _))
        (sameLocal_trans hloc (sameLocal_setView_self σ₂ ⟨r.val, [k.val]⟩ _))

/-- Consumer local top-k reduction segment (`D5:607-614`) for `(r, p)`: sums slots 0 and 1. -/
noncomputable def consLocalReduceSeg (r p : Fin 2) : Segment where
  agent := cons r p
  reads _ := {gemmCell r.val 0 p.val, gemmCell r.val 1 p.val}
  writes _ := {reduceCell r.val p.val}
  run s :=
    let v := readReal (s.cell (gemmCell r.val 0 p.val)) + readReal (s.cell (gemmCell r.val 1 p.val))
    some (writeLocalCell s (cons r p) "symm_reduce_buffer" p.val (MemCell.real v))

theorem consLocalReduceSeg_cell (r p : Fin 2) (s : DistState) (q : Addr) :
    (writeLocalCell s (cons r p) "symm_reduce_buffer" p.val
      (MemCell.real (readReal (s.cell (gemmCell r.val 0 p.val)) +
                     readReal (s.cell (gemmCell r.val 1 p.val))))).cell q =
    if q = reduceCell r.val p.val then
      MemCell.real (readReal (s.cell (gemmCell r.val 0 p.val)) +
                    readReal (s.cell (gemmCell r.val 1 p.val)))
    else s.cell q :=
  writeLocalCell_cell s "symm_reduce_buffer" p.val _
    (cons_vis r p _ _) (cons_plain_red r p _) q

theorem consLocalReduceSeg_sound (r p : Fin 2) :
    (consLocalReduceSeg r p).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun q hq
    cases Option.some.inj hrun
    simp only [consLocalReduceSeg, Set.mem_singleton_iff] at hq
    rw [consLocalReduceSeg_cell, if_neg hq]
  · intro σ σ' hrun
    cases Option.some.inj hrun
    exact ⟨⟨_, rfl⟩, fun b h1 _ => sameLocal_setView_other σ ⟨r.val, [2 + p.val]⟩ b _ h1⟩
  · intro σ₁ σ₂ hEq hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases Option.some.inj hrun
    have h0 : σ₁.cell (gemmCell r.val 0 p.val) = σ₂.cell (gemmCell r.val 0 p.val) :=
      hEq _ (by simp [consLocalReduceSeg])
    have h1 : σ₁.cell (gemmCell r.val 1 p.val) = σ₂.cell (gemmCell r.val 1 p.val) :=
      hEq _ (by simp [consLocalReduceSeg])
    refine ⟨_, rfl, ?_, ?_⟩
    · intro q hq
      simp only [consLocalReduceSeg, Set.mem_singleton_iff] at hq
      subst hq
      rw [consLocalReduceSeg_cell, consLocalReduceSeg_cell, if_pos rfl, if_pos rfl, h0, h1]
    · exact sameLocal_trans (sameLocal_symm (sameLocal_setView_self σ₁ ⟨r.val, [2 + p.val]⟩ _))
        (sameLocal_trans hloc (sameLocal_setView_self σ₂ ⟨r.val, [2 + p.val]⟩ _))

/-- Consumer cross-PE allreduce segment (`D5:637-642`) for `(r, p)`: sums ranks 0 and 1. -/
noncomputable def consAllReduceSeg (r p : Fin 2) : Segment where
  agent := cons r p
  reads _ := {reduceCell 0 p.val, reduceCell 1 p.val}
  writes _ := {outCell r.val p.val}
  run s :=
    let v := readReal (s.cell (reduceCell 0 p.val)) + readReal (s.cell (reduceCell 1 p.val))
    some (writeLocalCell s (cons r p) "symm_output_buffer" p.val (MemCell.real v))

theorem consAllReduceSeg_cell (r p : Fin 2) (s : DistState) (q : Addr) :
    (writeLocalCell s (cons r p) "symm_output_buffer" p.val
      (MemCell.real (readReal (s.cell (reduceCell 0 p.val)) +
                     readReal (s.cell (reduceCell 1 p.val))))).cell q =
    if q = outCell r.val p.val then
      MemCell.real (readReal (s.cell (reduceCell 0 p.val)) +
                    readReal (s.cell (reduceCell 1 p.val)))
    else s.cell q :=
  writeLocalCell_cell s "symm_output_buffer" p.val _
    (cons_vis r p _ _) (cons_plain_out r p _) q

theorem consAllReduceSeg_sound (r p : Fin 2) :
    (consAllReduceSeg r p).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' hrun q hq
    cases Option.some.inj hrun
    simp only [consAllReduceSeg, Set.mem_singleton_iff] at hq
    rw [consAllReduceSeg_cell, if_neg hq]
  · intro σ σ' hrun
    cases Option.some.inj hrun
    exact ⟨⟨_, rfl⟩, fun b h1 _ => sameLocal_setView_other σ ⟨r.val, [2 + p.val]⟩ b _ h1⟩
  · intro σ₁ σ₂ hEq hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases Option.some.inj hrun
    have h0 : σ₁.cell (reduceCell 0 p.val) = σ₂.cell (reduceCell 0 p.val) :=
      hEq _ (by simp [consAllReduceSeg])
    have h1 : σ₁.cell (reduceCell 1 p.val) = σ₂.cell (reduceCell 1 p.val) :=
      hEq _ (by simp [consAllReduceSeg])
    refine ⟨_, rfl, ?_, ?_⟩
    · intro q hq
      simp only [consAllReduceSeg, Set.mem_singleton_iff] at hq
      subst hq
      rw [consAllReduceSeg_cell, consAllReduceSeg_cell, if_pos rfl, if_pos rfl, h0, h1]
    · exact sameLocal_trans (sameLocal_symm (sameLocal_setView_self σ₁ ⟨r.val, [2 + p.val]⟩ _))
        (sameLocal_trans hloc (sameLocal_setView_self σ₂ ⟨r.val, [2 + p.val]⟩ _))

/-! ### Emissions and Programs -/

/-- Counter RMW ordering: `.acqRel` when repaired, `.release` in the pinned source. -/
def counterOrder (repairCounter : Bool) : MemOrder :=
  if repairCounter then .acqRel else .release

/-- Producer counter RMW emission (`D5:398`): increments `cntCell r` by 1 and returns old value. -/
def prodCounterEmit (repairCounter : Bool) (r k : Fin 2) : Emission where
  actor := prod r k
  event := .access .update (cntCell r.val) (.atomic .gpu (counterOrder repairCounter))
  data := .update fun c =>
    match c.readAs .nat with
    | some n => .of .nat (n + 1)
    | none => .of .nat 1

/-- Producer ready-flag publication emission (`D5:400`): increments `gemmDoneCell r` by 1. -/
def prodPublishEmit (r k : Fin 2) : Emission where
  actor := prod r k
  event := .access .update (gemmDoneCell r.val) (.atomic .sys .release)
  data := .update fun c =>
    match c.readAs .nat with
    | some n => .of .nat (n + 1)
    | none => .of .nat 1

/-- Consumer wait on `gemmDoneCell r == 1` (`D5:591`). -/
def consGemmWaitEmit (r p : Fin 2) : Emission where
  actor := cons r p
  event := .wait (.word (gemmDoneCell r.val)) .eq 1 (.atomic .gpu .acquire)
  data := .noValue

/-- Consumer `barrier_on_this_grid` arrival on `gridBar r` (`.gpu .release` `+1`). -/
def consBarArriveEmit (r p : Fin 2) : Emission where
  actor := cons r p
  event := .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  data := .noValue

/-- Consumer `barrier_on_this_grid` wait on `gridBar r ≥ thresh` (`.gpu .acquire`). -/
def consBarWaitEmit (r p : Fin 2) (thresh : Nat) : Emission where
  actor := cons r p
  event := .wait (gridBar r) .ge thresh (.atomic .gpu .acquire)
  data := .noValue

/-- Consumer `pid == 0` sys/release store `1` to `topkDoneCell r` (`D5:617`). -/
def consPublishEmit (r : Fin 2) : Emission where
  actor := cons r 0
  event := .access .store (topkDoneCell r.val) (.atomic .sys .release)
  data := .store (.of .nat 1)

/-- Consumer `pid == 0` sys/acquire poll `topkDoneCell peer == 1` (`D5:620-621`). -/
def consPollEmit (r peer : Fin 2) : Emission where
  actor := cons r 0
  event := .wait (.word (topkDoneCell peer.val)) .eq 1 (.atomic .sys .acquire)
  data := .noValue

/-- Program for producer CTA `prod r k`. -/
noncomputable def prodProg (repairCounter : Bool) (inp : Inputs) (r k : Fin 2) : AgentProgram PC where
  segment
    | .prodStore => prodStoreSeg inp r k
    | .prodReset => prodResetSeg r k
    | _ => emptySeg (prod r k)
  next
    | .prodStore, _ =>
        .emitGroup (prodCounterEmit repairCounter r k) [] fun vs =>
          match vs.head? with
          | some (some c) =>
              if c.readAs .nat = some 1 then .prodPublish else .prodDone
          | _ => .prodDone
    | .prodPublish, _ =>
        .emitGroup (prodPublishEmit r k) [] fun _ => .prodReset
    | .prodReset, _ => .finish
    | _, _ => .finish

/-- Program for consumer CTA `cons r p`. -/
noncomputable def consProg (withPreBarrier : Bool) (r p : Fin 2) : AgentProgram PC where
  segment
    | .consLocalReduce => consLocalReduceSeg r p
    | .consAllReduce => consAllReduceSeg r p
    | _ => emptySeg (cons r p)
  next
    | .consGemmWait, _ =>
        .emitGroup (consGemmWaitEmit r p) [] fun _ => .consLocalReduce
    | .consLocalReduce, _ =>
        if withPreBarrier then
          .emitGroup (consBarArriveEmit r p) [] fun _ => .consPreWait
        else if p = 0 then
          .emitGroup (consPublishEmit r) [] fun _ => .consPoll0
        else
          .emitGroup (consBarArriveEmit r p) [] fun _ => .consPostWait
    | .consPreWait, _ =>
        .emitGroup (consBarWaitEmit r p 2) [] fun _ =>
          if p = 0 then .consPublish else .consPostArrive
    | .consPublish, _ =>
        if p = 0 then .emitGroup (consPublishEmit r) [] fun _ => .consPoll0 else .finish
    | .consPoll0, _ =>
        if p = 0 then .emitGroup (consPollEmit r 0) [] fun _ => .consPoll1 else .finish
    | .consPoll1, _ =>
        if p = 0 then .emitGroup (consPollEmit r 1) [] fun _ => .consPostArrive else .finish
    | .consPostArrive, _ =>
        .emitGroup (consBarArriveEmit r p) [] fun _ => .consPostWait
    | .consPostWait, _ =>
        .emitGroup (consBarWaitEmit r p (if withPreBarrier then 4 else 2)) [] fun _ =>
          .consAllReduce
    | .consAllReduce, _ => .finish
    | _, _ => .finish

/-- Empty program for non-participating agents. -/
def idleProg (a : Agent) : AgentProgram PC where
  segment _ := emptySeg a
  next _ _ := .finish

/-- Single-counter grid-barrier roster for each rank `r ∈ {0, 1}`. -/
def gridRoster : Counter → Option (List Agent)
  | .rendezvous 0 => some [cons 0 0, cons 0 1]
  | .rendezvous 1 => some [cons 1 0, cons 1 1]
  | _ => none

/-- Active 8-actor D5 `Dist.Launch`. -/
noncomputable def d5Launch (repairCounter withPreBarrier : Bool) (inp : Inputs)
    (reach : ShmemReach) (w : CellWrites) : Launch PC where
  symm := isSymm
  reach := reach
  gridRank _ := 1
  roster := gridRoster
  abstractInitial _ := 0
  cells := w
  start
    | .cta ⟨0, [0]⟩ => some .prodStore
    | .cta ⟨0, [1]⟩ => some .prodStore
    | .cta ⟨1, [0]⟩ => some .prodStore
    | .cta ⟨1, [1]⟩ => some .prodStore
    | .cta ⟨0, [2]⟩ => some .consGemmWait
    | .cta ⟨0, [3]⟩ => some .consGemmWait
    | .cta ⟨1, [2]⟩ => some .consGemmWait
    | .cta ⟨1, [3]⟩ => some .consGemmWait
    | _ => none
  program
    | .cta ⟨0, [0]⟩ => prodProg repairCounter inp 0 0
    | .cta ⟨0, [1]⟩ => prodProg repairCounter inp 0 1
    | .cta ⟨1, [0]⟩ => prodProg repairCounter inp 1 0
    | .cta ⟨1, [1]⟩ => prodProg repairCounter inp 1 1
    | .cta ⟨0, [2]⟩ => consProg withPreBarrier 0 0
    | .cta ⟨0, [3]⟩ => consProg withPreBarrier 0 1
    | .cta ⟨1, [2]⟩ => consProg withPreBarrier 1 0
    | .cta ⟨1, [3]⟩ => consProg withPreBarrier 1 1
    | a => idleProg a

/-- Full postcondition of the repaired D5 launch:
1. Every destination rank and column matches signed S7.3 `Reference.output`;
2. Every rank's `gemm_counter[0]` is reset back to `0` by the last producer CTA;
3. Every cell outside `WrittenByD5` keeps its initial value. -/
def d5Post (inp : Inputs) (init : DistState) (final : Config PC) : Prop :=
  (∀ r p : Fin 2, final.mem.cell (outCell r.val p.val) = MemCell.real (expectedOutput inp r p)) ∧
  (∀ r : Fin 2, final.mem.cell (cntCell r.val) = .of .nat 0) ∧
  (∀ q : Addr, ¬ WrittenByD5 q → final.mem.cell q = init.cell q)

/-! ### Basic structural lemmas -/

theorem fin2_cases (i : Fin 2) : i = 0 ∨ i = 1 := by
  fin_cases i <;> simp

theorem prod_ne_cons (r₁ k r₂ p : Fin 2) : prod r₁ k ≠ cons r₂ p := by
  fin_cases r₁ <;> fin_cases k <;> fin_cases r₂ <;> fin_cases p <;> decide

theorem prod_inj {r₁ k₁ r₂ k₂ : Fin 2} (h : prod r₁ k₁ = prod r₂ k₂) :
    r₁ = r₂ ∧ k₁ = k₂ := by
  fin_cases r₁ <;> fin_cases k₁ <;> fin_cases r₂ <;> fin_cases k₂ <;> simp [prod] at h ⊢

theorem cons_inj {r₁ p₁ r₂ p₂ : Fin 2} (h : cons r₁ p₁ = cons r₂ p₂) :
    r₁ = r₂ ∧ p₁ = p₂ := by
  fin_cases r₁ <;> fin_cases p₁ <;> fin_cases r₂ <;> fin_cases p₂ <;> simp [cons] at h ⊢

theorem program_prod (rc wp : Bool) (inp : Inputs) (reach : ShmemReach) (w : CellWrites) (r k : Fin 2) :
    (d5Launch rc wp inp reach w).program (prod r k) = prodProg rc inp r k := by
  fin_cases r <;> fin_cases k <;> rfl

theorem program_cons (rc wp : Bool) (inp : Inputs) (reach : ShmemReach) (w : CellWrites) (r p : Fin 2) :
    (d5Launch rc wp inp reach w).program (cons r p) = consProg wp r p := by
  fin_cases r <;> fin_cases p <;> rfl

theorem start_prod (rc wp : Bool) (inp : Inputs) (reach : ShmemReach) (w : CellWrites) (r k : Fin 2) :
    (d5Launch rc wp inp reach w).start (prod r k) = some .prodStore := by
  fin_cases r <;> fin_cases k <;> rfl

theorem start_cons (rc wp : Bool) (inp : Inputs) (reach : ShmemReach) (w : CellWrites) (r p : Fin 2) :
    (d5Launch rc wp inp reach w).start (cons r p) = some .consGemmWait := by
  fin_cases r <;> fin_cases p <;> rfl

theorem resetHostFlags_cleared {s : DistState}
    (hcnt : ∀ r : Fin 2, s.cell (cntCell r.val) = .of .nat 0) :
    ClearedD5Flags (resetHostFlags s) := by
  intro r
  fin_cases r
  · refine ⟨?_, ?_, ?_⟩
    · simp only [resetHostFlags]
      rw [DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell_ne _ (by decide),
          DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell_ne _ (by decide)]
      exact hcnt 0
    · simp only [resetHostFlags]
      rw [DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell_ne _ (by decide),
          DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell]
    · simp only [resetHostFlags]
      rw [DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell]
  · refine ⟨?_, ?_, ?_⟩
    · simp only [resetHostFlags]
      rw [DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell_ne _ (by decide),
          DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell_ne _ (by decide)]
      exact hcnt 1
    · simp only [resetHostFlags]
      rw [DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell_ne _ (by decide),
          DistState.cell_putCell]
    · simp only [resetHostFlags]
      rw [DistState.cell_putCell]

theorem topkDone_writtenByD5 (r : Fin 2) : WrittenByD5 (topkDoneCell r.val) := by
  fin_cases r <;> simp [WrittenByD5]

theorem resetHostFlags_nonflag {s : DistState} {q : Addr}
    (hq : ¬ WrittenByD5 q) :
    (resetHostFlags s).cell q = s.cell q := by
  have h1 : q ≠ topkDoneCell 1 := fun h => hq (h ▸ topkDone_writtenByD5 1)
  have h2 : q ≠ topkDoneCell 0 := fun h => hq (h ▸ topkDone_writtenByD5 0)
  have h3 : q ≠ gemmDoneCell 1 := fun h => hq (.inr (.inr (.inl ⟨1, h⟩)))
  have h4 : q ≠ gemmDoneCell 0 := fun h => hq (.inr (.inr (.inl ⟨0, h⟩)))
  simp only [resetHostFlags]
  rw [DistState.cell_putCell_ne _ h1, DistState.cell_putCell_ne _ h2,
      DistState.cell_putCell_ne _ h3, DistState.cell_putCell_ne _ h4]

end VeriTile.Bench.MoeReduceAR.Contract
