import VeriTile.Dist.Judgment
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Spec.AllReduce
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeW4

/-! # Positive Atomic-Acquire Software Grid Barrier Model for D5 (`use_cooperative=False`, `#1517` Part 8)

A separate parametric hand-written abstract model sitting **beside** the 11 unchanged signed D5 rows
(`228–238`) and the signed `#1788` parametric D5 rows.

Models the repaired D5 two-barrier consumer protocol (`pre-publish` + `post-wait`, `2` ranks × `P`
CTAs per rank, `1 ≤ P ≤ 2^31`, `1` chunk, `TOPK = 2`, `N = P` columns, `reach := .ownRank`, zero
new ML1 sites, zero `CountingEdge`s, zero `.rendezvous`/`.phase` counters) when `nonCoopAtomicLaunch`
reads `ld_acquire` on `grid_barrier_ptr` as a GPU-scope acquire atomic load (`.atomic .gpu .acquire`),
using the exact `w4Addend` addends (`nb = 2^31 - (P - 1)` on pid `0`, `1` on pid `> 0`) and bit-31
flip detection (`w4Polling`) across **both** barriers (`0 → 2^31` on Barrier 1, and `2^31 → 2^32` on
Barrier 2, with `(2^31 ^^^ 2^32) &&& 2^31 ≠ 0`).

**Extra unregistered premise on `ld_acquire`:** Reading `ld_acquire` as a GPU-scope acquire atomic
load (`.atomic .gpu .acquire`) is **stronger than the registered W1 reading** (W1 reads `ld_acquire`
as a plain load). Consequently, the `DRF`, `ImplementsAll`, `Completes`, `CanCompleteFromEveryPrefix`,
and related results proved for `nonCoopAtomicLaunch` below are **conditional on that extra unregistered
premise** and are **not a proof of the fallback under the registry**.

## Main results (`nonCoopAtomicLaunch P hP hPmax inp w`)
- `nonCoopAtomic_sound`: unconditional 7-field `SoundLaunch` (including M2 `RosterDiscipline`);
- `nonCoopAtomic_drf`: zero-`CountingEdge` all-schedules `DRF` using signed C++20/CUDA release-sequence
  `ReadsFrom` + `SyncEdge` on `grid_barrier_ptr` and `topk_done_ptr`;
- `nonCoopAtomic_no_fault` and `nonCoopAtomic_safe`: `¬ Fault` and `Safe`;
- `nonCoopAtomic_implements_all`: `ImplementsAll` against signed S7.3 `Reference.output`, exact
  `symm_reduce_buffer` readback, `topk_done_ptr = 1`, `grid_barrier_ptr = 2^32`, and untouched-cell
  frame preservation;
- `nonCoopAtomic_can_complete_from_every_prefix` and `nonCoopAtomic_completes`;
- `nonCoopAtomic_bf16_exact`: software nearest-even BF16 exactness under representability premises.

## Explicit limits (`no, abstract model`, unsigned)
- **Extra unregistered premise:** `nonCoopAtomicLaunch` reads `ld_acquire` as a GPU-scope acquire
  atomic load (`.atomic .gpu .acquire`), which is stronger than the registered W1 reading (W1 reads
  `ld_acquire` as a plain load); its `DRF`/`ImplementsAll`/`Completes`/`CanCompleteFromEveryPrefix`
  results are conditional on that extra unregistered premise and are not a proof of the fallback
  under the registry.
- Real-valued S3 cells (no hardware FP rounding claim; `nonCoopAtomic_bf16_exact` is a software
  nearest-even reference under explicit representability hypotheses).
- Separate hand-written abstract model sitting **beside** the 11 unchanged signed D5 rows (not a
  refinement of compiled `reduce_topk_allreduce_kernel`).
- Assumption A9 does not apply when `use_cooperative=False` (no `.rendezvous` counter is used).
- VeriTile's interleaved scheduler does **not** model physical CUDA non-cooperative CTA occupancy
  deadlock (when `NUM_COMM_SM` exceeds resident SMs without `launch_cooperative_grid`). -/

namespace VeriTile.Bench.MoeReduceAR.NonCooperative

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist (w4HighBit w4Polling AtomicOp)
open scoped BigOperators
open private cell_write_of_visible cell_write_of_not_visible DistState.write from VeriTile.Dist.State

/-! ### Section 1: Addresses, actors, S7.3 reference bridge, and launch configuration -/

/-- Post-GEMM real input tensor: `inp r k p` is rank `r`, expert slot `k`, column `p`. -/
abbrev NonCoopInputs (P : Nat) := Fin 2 → Fin 2 → Fin P → ℝ

/-- Consumer CTA `p` on rank `r` (1-D coordinate `[p.val]`). -/
def consCta {P : Nat} (r : Fin 2) (p : Fin P) : Agent := .cta ⟨r.val, [p.val]⟩

/-- Address of `gemm_done_flag_ptr[0]` on rank `r`. -/
def gemmDoneCell (r : Nat) : Addr := ⟨.global r, "gemm_done_flag_ptr", 0⟩

/-- Address of `symm_reduce_buffer[p]` on rank `r`. -/
def reduceCell (r p : Nat) : Addr := ⟨.global r, "symm_reduce_buffer", p⟩

/-- Address of `topk_done_ptr[0]` on rank `r`. -/
def topkDoneCell (r : Nat) : Addr := ⟨.global r, "topk_done_ptr", 0⟩

/-- Address of `symm_output_buffer[p]` on rank `r`. -/
def outCell (r p : Nat) : Addr := ⟨.global r, "symm_output_buffer", p⟩

theorem consCta_inj {P : Nat} {r₁ r₂ : Fin 2} {p₁ p₂ : Fin P}
    (h : consCta r₁ p₁ = consCta r₂ p₂) : r₁ = r₂ ∧ p₁ = p₂ := by
  simp only [consCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

/-- Read a real value from a `MemCell`, defaulting to `0` if absent. -/
noncomputable def readReal (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some (some x) => x
  | _ => 0

@[simp] theorem readReal_real (x : ℝ) : readReal (MemCell.real x) = x := by
  simp [readReal, MemCell.real]

/-- Read a natural number from the first element of an emission result list, defaulting to `0`. -/
def readNatRes : List (Option MemCell) → Nat
  | some c :: _ => (c.readAs .nat).getD 0
  | _ => 0

@[simp] theorem readNatRes_nat (n : Nat) : readNatRes [some (.of .nat n)] = n := rfl

/-- Atomic-add update function on a `.nat` cell (agrees with `(AtomicOp.add .nat delta).apply`
on every `.of .nat v`). -/
def addNatCell (delta : Nat) : MemCell → MemCell
  | ⟨.nat, v⟩ => .of .nat (v + delta)
  | c => c

@[simp] theorem addNatCell_nat (delta v : Nat) :
    addNatCell delta (.of .nat v) = .of .nat (v + delta) := rfl

theorem addNatCell_eq_atomicOp (delta v : Nat) :
    addNatCell delta (.of .nat v) = (AtomicOp.add .nat delta).apply (.of .nat v) := rfl

/-- Addresses written by `nonCoopLaunch P`. -/
inductive WrittenByNonCoop (P : Nat) : Addr → Prop where
  | reduce (r : Fin 2) (p : Fin P) : WrittenByNonCoop P (reduceCell r.val p.val)
  | topkDone (r : Fin 2) : WrittenByNonCoop P (topkDoneCell r.val)
  | gridBar (r : Fin 2) : WrittenByNonCoop P (gridWord r.val)
  | out (r : Fin 2) (p : Fin P) : WrittenByNonCoop P (outCell r.val p.val)

/-- Canonical covering reduction order `0 + 1` for S7.3 `Reference.output`. -/
def nonCoopOrder (P : Nat) : Fin 2 → Fin 1 × Fin P → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

theorem nonCoopOrder_covers (P : Nat) (dst : Fin 2) (tc : Fin 1 × Fin P) :
    (nonCoopOrder P dst tc).Covers := by
  refine ⟨by simp [nonCoopOrder, ReduceOrder.leaves], fun q => ?_⟩
  fin_cases q <;> simp [nonCoopOrder, ReduceOrder.leaves]

/-- Expected S3 real output at `(dst, p)` matching signed S7.3 `VeriTile.Dist.allReduce`
(definitionally equal to `Reference.output`). -/
noncomputable def expectedNonCoopOutput {P : Nat} (inp : NonCoopInputs P)
    (dst : Fin 2) (p : Fin P) : ℝ :=
  allReduce (nonCoopOrder P) (fun r tc => ∑ k : Fin 2, inp r k tc.2) dst (0, p)

theorem expectedNonCoopOutput_eq {P : Nat} (inp : NonCoopInputs P) (dst : Fin 2) (p : Fin P) :
    expectedNonCoopOutput inp dst p =
      (inp 0 0 p + inp 0 1 p) + (inp 1 0 p + inp 1 1 p) := by
  unfold expectedNonCoopOutput
  rw [allReduce_eq_sum_of_covers _ _ _ _ (nonCoopOrder_covers P dst (0, p))]
  simp [Fin.sum_univ_two]

/-- Initial-state precondition for `nonCoopAtomicLaunch`:
- `gemm_done_flag_ptr[0] = 1` on both ranks (GEMM chunk 0 complete);
- `topk_done_ptr[0] = 0` on both ranks (host zero at `D5:672`);
- `grid_barrier_ptr[0] = 0` on both ranks (host allocation `torch.zeros` in `MoEReduceARContext`). -/
def ValidNonCoopInit (init : DistState) : Prop :=
  (∀ r : Fin 2, init.cell (gemmDoneCell r.val) = .of .nat 1) ∧
  (∀ r : Fin 2, init.cell (topkDoneCell r.val) = .of .nat 0) ∧
  (∀ r : Fin 2, init.cell (gridWord r.val) = .of .nat 0)

/-- Configuration switches for the non-cooperative barrier model (shared with negative controls). -/
structure NonCoopCfg where
  /-- Memory mode of the barrier poll load (`.atomic .gpu .acquire` in the positive model;
  `.plain` or `.atomic .gpu .relaxed` in negative controls). -/
  pollMode : Mode := .atomic .gpu .acquire
  /-- Whether the pre-publish non-cooperative barrier executes before `pid == 0` publishes
  `topk_done_ptr` (`true` in the positive model; `false` in negative control). -/
  withPreBarrier : Bool := Bool.true
  deriving DecidableEq

/-- Program counter for each consumer CTA in `nonCoopLaunch`. -/
inductive NonCoopPC where
  | waitGemm
  | localReduce
  | bar1Poll (old : Nat)
  | pubTopk
  | pollTopk0
  | pollTopk1
  | bar2Arrive
  | bar2Poll (old : Nat)
  | allreduce
  deriving DecidableEq

/-- Functional postcondition for every completed schedule of `nonCoopAtomicLaunch`:
1. every `symm_output_buffer[p]` on both ranks equals signed S7.3 `Reference.output`;
2. every `symm_reduce_buffer[p]` holds the exact rank-local top-k sum;
3. `topk_done_ptr[0] = 1` on both ranks;
4. `grid_barrier_ptr[0] = 2^32` (`2 * w4HighBit`) on both ranks after both bit-31 flips;
5. every address outside `WrittenByNonCoop P` is preserved from `init`. -/
def nonCoopPost (P : Nat) (inp : NonCoopInputs P) (init : DistState) (final : Config NonCoopPC) : Prop :=
  (∀ (dst : Fin 2) (p : Fin P),
    final.mem.cell (outCell dst.val p.val) = MemCell.real (expectedNonCoopOutput inp dst p)) ∧
  (∀ (r : Fin 2) (p : Fin P),
    final.mem.cell (reduceCell r.val p.val) = MemCell.real (inp r 0 p + inp r 1 p)) ∧
  (∀ (r : Fin 2), final.mem.cell (topkDoneCell r.val) = .of .nat 1) ∧
  (∀ (r : Fin 2), final.mem.cell (gridWord r.val) = .of .nat (2 * w4HighBit)) ∧
  (∀ q : Addr, ¬ WrittenByNonCoop P q → final.mem.cell q = init.cell q)

/-! ### Section 2: Single-cell local-view segments and `FootprintSound` -/

/-- Update one cell `(reg, off)` in CTA `a`'s local view via a single `DistState.setView`. -/
noncomputable def writeLocalCell (σ : DistState) (a : Agent) (reg : RegionName)
    (off : Nat) (val : MemCell) : DistState :=
  σ.setView a { σ.view a with
    mem := fun r' o' =>
      if r' = reg ∧ o' = off then val else (σ.view a).mem r' o' }

private theorem writeLocalCell_cell (σ : DistState) (c : Cta) (reg : RegionName)
    (off : Nat) (val : MemCell)
    (hplain : ViewName.address (.cta c) reg off = ⟨.global c.rank, reg, off⟩) (q : Addr) :
    (writeLocalCell σ (.cta c) reg off val).cell q =
      if q = ⟨.global c.rank, reg, off⟩ then val else σ.cell q := by
  unfold writeLocalCell
  rw [DistState.setView_eq_setSubView]
  change (DistState.write σ (.cta c) _).cell q = _
  have hvis0 : ViewName.Visible (.cta c) ⟨.global c.rank, reg, off⟩ := by
    have hv := ViewName.visible_address (.cta c) reg off
    rwa [hplain] at hv
  by_cases hvis : ViewName.Visible (.cta c) q
  · rw [cell_write_of_visible σ (.cta c) _ q hvis]
    dsimp only
    have hiff : (ViewName.name (.cta c) q hvis = reg ∧ q.offset = off) ↔
        q = ⟨.global c.rank, reg, off⟩ := by
      constructor
      · rintro ⟨hn, ho⟩
        have h1 := ViewName.address_name (.cta c) q hvis
        rw [hn, ho, hplain] at h1
        exact h1.symm
      · rintro rfl
        refine ⟨?_, rfl⟩
        have hna := ViewName.name_address (.cta c) reg off (by rw [hplain]; exact hvis0)
        revert hvis
        rw [← hplain]
        intro _
        exact hna
    by_cases hq : q = ⟨.global c.rank, reg, off⟩
    · rw [if_pos (hiff.mpr hq), if_pos hq]
    · rw [if_neg (mt hiff.mp hq), if_neg hq]
      have hv : (σ.view (.cta c)).mem (ViewName.name (.cta c) q hvis) q.offset =
          σ.cell (ViewName.address (.cta c) (ViewName.name (.cta c) q hvis) q.offset) := rfl
      rw [hv, ViewName.address_name]
  · rw [cell_write_of_not_visible σ (.cta c) _ q hvis]
    have hne : q ≠ ⟨.global c.rank, reg, off⟩ := fun hq => hvis (hq ▸ hvis0)
    rw [if_neg hne]

private theorem sameLocal_setView_self (σ : DistState) (c : Cta) (mem' : RegionName → Nat → MemCell) :
    DistState.SameLocal (.cta c) σ (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }) := by
  unfold DistState.SameLocal
  have hview : (σ.setView (.cta c) { σ.view (.cta c) with mem := mem' }).view (.cta c) =
      { σ.view (.cta c) with mem := mem' } :=
    DistState.view_setView rfl σ _ rfl rfl rfl
  rw [hview]

private theorem sameLocal_setView_other (σ : DistState) (c : Cta) (b : Agent)
    (mem' : RegionName → Nat → MemCell) (h1 : ¬ b.within (.cta c)) :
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

private theorem viewName_address_reduce (r p o : Nat) :
    ViewName.address (.cta ⟨r, [p]⟩) "symm_reduce_buffer" o = ⟨.global r, "symm_reduce_buffer", o⟩ := rfl

private theorem viewName_address_out (r p o : Nat) :
    ViewName.address (.cta ⟨r, [p]⟩) "symm_output_buffer" o = ⟨.global r, "symm_output_buffer", o⟩ := rfl

/-- No-op segment with empty read and write footprints. -/
def skipSeg (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

private theorem skipSeg_sound (a : Agent) : (skipSeg a).FootprintSound where
  frame σ σ' h _ _ := by cases h; rfl
  confined σ σ' h := by
    cases h
    refine ⟨⟨σ.view a, (DistState.setView_view σ a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine σ₁ σ₂ _ hloc := ⟨rfl, rfl, fun σ₁' h1 => by
    cases h1; exact ⟨σ₂, rfl, fun _ hp => False.elim hp, hloc⟩⟩

/-- Local top-k reduction segment for CTA `(r, p)`: writes `inp r 0 p + inp r 1 p` to
`reduceCell r.val p.val`. -/
noncomputable def localReduceSeg {P : Nat} (inp : NonCoopInputs P) (r : Fin 2) (p : Fin P) : Segment where
  agent := consCta r p
  run σ := some (writeLocalCell σ (consCta r p) "symm_reduce_buffer" p.val
    (MemCell.real (inp r 0 p + inp r 1 p)))
  reads _ := ∅
  writes _ := {reduceCell r.val p.val}

private theorem localReduceSeg_sound {P : Nat} (inp : NonCoopInputs P) (r : Fin 2) (p : Fin P) :
    (localReduceSeg inp r p).FootprintSound where
  frame σ σ' h q hq := by
    cases h
    simp only [consCta]
    rw [writeLocalCell_cell σ ⟨r.val, [p.val]⟩ "symm_reduce_buffer" p.val _
      (viewName_address_reduce r.val p.val p.val) q]
    have hne : q ≠ reduceCell r.val p.val := hq
    simp [reduceCell] at hne
    simp [hne]
  confined σ σ' h := by
    cases h
    refine ⟨⟨_, rfl⟩, fun b hb _ => sameLocal_setView_other σ ⟨r.val, [p.val]⟩ b _ hb⟩
  reads_determine σ₁ σ₂ _ hloc := by
    refine ⟨rfl, rfl, fun σ₁' h1 => ?_⟩
    cases h1
    refine ⟨writeLocalCell σ₂ (consCta r p) "symm_reduce_buffer" p.val
      (MemCell.real (inp r 0 p + inp r 1 p)), rfl, ?_, ?_⟩
    · intro q hq
      have hq' : q = reduceCell r.val p.val := hq
      subst hq'
      simp only [consCta]
      rw [writeLocalCell_cell σ₁ ⟨r.val, [p.val]⟩ _ _ _ (viewName_address_reduce _ _ _),
          writeLocalCell_cell σ₂ ⟨r.val, [p.val]⟩ _ _ _ (viewName_address_reduce _ _ _)]
      simp [reduceCell]
    · exact sameLocal_trans (sameLocal_symm (sameLocal_setView_self σ₁ ⟨r.val, [p.val]⟩ _))
        (sameLocal_trans hloc (sameLocal_setView_self σ₂ ⟨r.val, [p.val]⟩ _))

/-- Cross-rank allreduce segment for CTA `(r, p)`: reads `reduceCell 0 p` and `reduceCell 1 p`,
sums them in S3 reals, and writes `outCell r.val p.val`. -/
noncomputable def allreduceSeg {P : Nat} (r : Fin 2) (p : Fin P) : Segment where
  agent := consCta r p
  run σ :=
    let v0 := readReal (σ.cell (reduceCell 0 p.val))
    let v1 := readReal (σ.cell (reduceCell 1 p.val))
    some (writeLocalCell σ (consCta r p) "symm_output_buffer" p.val (MemCell.real (v0 + v1)))
  reads _ := {reduceCell 0 p.val, reduceCell 1 p.val}
  writes _ := {outCell r.val p.val}

private theorem allreduceSeg_sound {P : Nat} (r : Fin 2) (p : Fin P) :
    (allreduceSeg r p).FootprintSound where
  frame σ σ' h q hq := by
    cases h
    simp only [consCta]
    rw [writeLocalCell_cell σ ⟨r.val, [p.val]⟩ "symm_output_buffer" p.val _
      (viewName_address_out r.val p.val p.val) q]
    have hne : q ≠ outCell r.val p.val := hq
    simp [outCell] at hne
    simp [hne]
  confined σ σ' h := by
    cases h
    refine ⟨⟨_, rfl⟩, fun b hb _ => sameLocal_setView_other σ ⟨r.val, [p.val]⟩ b _ hb⟩
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' h1 => ?_⟩
    cases h1
    have h0 : σ₁.cell (reduceCell 0 p.val) = σ₂.cell (reduceCell 0 p.val) :=
      hag _ (Set.mem_insert _ _)
    have h1' : σ₁.cell (reduceCell 1 p.val) = σ₂.cell (reduceCell 1 p.val) :=
      hag _ (Set.mem_insert_of_mem _ (Set.mem_singleton _))
    refine ⟨_, rfl, ?_, ?_⟩
    · intro q hq
      have hq' : q = outCell r.val p.val := hq
      subst hq'
      simp only [consCta]
      rw [writeLocalCell_cell σ₁ ⟨r.val, [p.val]⟩ _ _ _ (viewName_address_out _ _ _),
          writeLocalCell_cell σ₂ ⟨r.val, [p.val]⟩ _ _ _ (viewName_address_out _ _ _),
          h0, h1']
      simp [outCell]
    · exact sameLocal_trans (sameLocal_symm (sameLocal_setView_self σ₁ ⟨r.val, [p.val]⟩ _))
        (sameLocal_trans hloc (sameLocal_setView_self σ₂ ⟨r.val, [p.val]⟩ _))

/-! ### Section 3: Non-cooperative `AgentProgram` and `Launch` -/

/-- Emission constructors for CTA `(r, p)` in `nonCoopLaunch`. -/
def emWaitGemm {P : Nat} (r : Fin 2) (p : Fin P) : Emission :=
  ⟨consCta r p, .wait (.word (gemmDoneCell r.val)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

def emBarArrive {P : Nat} (r : Fin 2) (p : Fin P) : Emission :=
  ⟨consCta r p, .access .update (gridWord r.val) (.atomic .gpu .release),
   .update (addNatCell (w4AddendVal P p.val))⟩

def emBarPoll {P : Nat} (cfg : NonCoopCfg) (r : Fin 2) (p : Fin P) : Emission :=
  ⟨consCta r p, .access .load (gridWord r.val) cfg.pollMode, .noValue⟩

def emPubTopk {P : Nat} (r : Fin 2) (p : Fin P) : Emission :=
  ⟨consCta r p, .access .store (topkDoneCell r.val) (.atomic .sys .release), .store (.of .nat 1)⟩

def emPollTopk {P : Nat} (r peer : Fin 2) (p : Fin P) : Emission :=
  ⟨consCta r p, .wait (.word (topkDoneCell peer.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩

/-- Agent program for consumer CTA `(r, p)` under configuration `cfg`. -/
noncomputable def nonCoopProgram {P : Nat} (cfg : NonCoopCfg) (inp : NonCoopInputs P)
    (r : Fin 2) (p : Fin P) : AgentProgram NonCoopPC where
  segment
    | .localReduce => localReduceSeg inp r p
    | .allreduce => allreduceSeg r p
    | _ => skipSeg (consCta r p)
  next
    | .waitGemm, _ => .emitGroup (emWaitGemm r p) [] (fun _ => .localReduce)
    | .localReduce, _ =>
      if cfg.withPreBarrier then
        .emitGroup (emBarArrive r p) [] (fun res => .bar1Poll (readNatRes res))
      else if p.val = 0 then
        .emitGroup (emPubTopk r p) [] (fun _ => .pollTopk0)
      else
        .emitGroup (emBarArrive r p) [] (fun res => .bar2Poll (readNatRes res))
    | .bar1Poll old, _ =>
      .emitGroup (emBarPoll cfg r p) [] (fun res =>
        if w4Polling old (readNatRes res) then .bar1Poll old
        else if p.val = 0 then .pubTopk else .bar2Arrive)
    | .pubTopk, _ => .emitGroup (emPubTopk r p) [] (fun _ => .pollTopk0)
    | .pollTopk0, _ => .emitGroup (emPollTopk r 0 p) [] (fun _ => .pollTopk1)
    | .pollTopk1, _ => .emitGroup (emPollTopk r 1 p) [] (fun _ => .bar2Arrive)
    | .bar2Arrive, _ => .emitGroup (emBarArrive r p) [] (fun res => .bar2Poll (readNatRes res))
    | .bar2Poll old, _ =>
      .emitGroup (emBarPoll cfg r p) [] (fun res =>
        if w4Polling old (readNatRes res) then .bar2Poll old else .allreduce)
    | .allreduce, _ => .finish

/-- Idle program for non-launched agents. -/
def idleProgram (a : Agent) : AgentProgram NonCoopPC where
  segment _ := skipSeg a
  next _ _ := .finish

/-- Parametric non-cooperative `Dist.Launch` (`2` ranks × `P` CTAs, `reach := .ownRank`,
zero `.rendezvous`/`.phase` counters, zero ML1 sites). -/
noncomputable def nonCoopLaunch (P : Nat) (cfg : NonCoopCfg) (inp : NonCoopInputs P)
    (w : CellWrites) : Launch NonCoopPC where
  program
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then
        if hp : p < P then nonCoopProgram cfg inp ⟨r, hr⟩ ⟨p, hp⟩
        else idleProgram (.cta ⟨r, [p]⟩)
      else idleProgram (.cta ⟨r, [p]⟩)
    | a => idleProgram a
  start
    | .cta ⟨r, [p]⟩ => if r < 2 ∧ p < P then some .waitGemm else none
    | _ => none
  symm := isSymm
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Positive atomic-acquire non-cooperative barrier launch (`pollMode := .atomic .gpu .acquire`,
`withPreBarrier := true`). -/
noncomputable def nonCoopAtomicLaunch (P : Nat) (inp : NonCoopInputs P)
    (w : CellWrites) : Launch NonCoopPC :=
  nonCoopLaunch P {} inp w

private theorem program_cons {P : Nat} (cfg : NonCoopCfg) (inp : NonCoopInputs P) (w : CellWrites)
    (r : Fin 2) (p : Fin P) :
    (nonCoopLaunch P cfg inp w).program (consCta r p) = nonCoopProgram cfg inp r p := by
  unfold nonCoopLaunch consCta
  simp only [r.isLt, p.isLt, ↓reduceDIte, Fin.eta]

private theorem start_cons {P : Nat} (cfg : NonCoopCfg) (inp : NonCoopInputs P) (w : CellWrites)
    (r : Fin 2) (p : Fin P) :
    (nonCoopLaunch P cfg inp w).start (consCta r p) = some .waitGemm := by
  unfold nonCoopLaunch consCta
  simp only [r.isLt, p.isLt, and_self, ↓reduceIte]

private theorem start_other {P : Nat} (cfg : NonCoopCfg) (inp : NonCoopInputs P) (w : CellWrites)
    {a : Agent} (h : ∀ (r : Fin 2) (p : Fin P), a ≠ consCta r p) :
    (nonCoopLaunch P cfg inp w).start a = none := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => rfl
    | cons p rest =>
      cases rest with
      | nil =>
        simp only [nonCoopLaunch]
        split_ifs with hlt
        · exact False.elim (h ⟨r, hlt.1⟩ ⟨p, hlt.2⟩ rfl)
        · rfl
      | cons _ _ => rfl
  | _ => rfl

/-! ### Section 4: Unconditional 7-field `SoundLaunch` -/

private def isDirectEventM : Event → Bool
  | .access .. | .bump .. | .wait .. | .fence .. => Bool.true
  | _ => Bool.false

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem not_inFlight_of_directM {tr : Trace}
    (h : ∀ ae ∈ tr, isDirectEventM ae.2 = Bool.true) (q : Addr) :
    ¬ InFlight tr q := by
  rw [← VeriTile.Dist.Explore.inFlightB_iff]
  unfold VeriTile.Dist.Explore.inFlightB
  simp only [List.any_eq_true, not_exists, not_and]
  intro x hx
  have hd := h x hx
  cases he : x.2 <;> simp [he, isDirectEventM] at hd ⊢

private def NoBarHist (h : History) : Prop :=
  ∀ x ∈ h,
    (∃ c : Cta, x.owner = .cta c ∧ x.program? = some (.cta c)) ∧
    (∀ ae ∈ x.event?,
      isDirectEventM ae.2 = Bool.true ∧
      (∀ b, ae.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c cmp n m, ae.2 = .wait c cmp n m → ¬ c.IsBarrier))

private theorem noBarHist_of_step {P : Nat} {cfg : NonCoopCfg} {inp : NonCoopInputs P}
    {w : CellWrites} {s t : Config NonCoopPC} {ch : Choice}
    (hstep : step (nonCoopLaunch P cfg inp w) s ch t)
    (hp : s.pending = [])
    (hnb : NoBarHist s.history)
    (hpc : ∀ a h tl k, s.pc a = some (.waiting h tl k) →
      ∃ (r : Fin 2) (p : Fin P), a = consCta r p ∧ tl = [] ∧ h.actor = a ∧
        isDirectEventM h.event = Bool.true ∧
        (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
        (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier))
    (hrdy : ∀ a pc, s.pc a = some (.ready pc) → ∃ (r : Fin 2) (p : Fin P), a = consCta r p) :
    t.pending = [] ∧ NoBarHist t.history ∧
    (∀ a h tl k, t.pc a = some (.waiting h tl k) →
      ∃ (r : Fin 2) (p : Fin P), a = consCta r p ∧ tl = [] ∧ h.actor = a ∧
        isDirectEventM h.event = Bool.true ∧
        (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
        (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier)) ∧
    (∀ a pc, t.pc a = some (.ready pc) → ∃ (r : Fin 2) (p : Fin P), a = consCta r p) := by
  cases hstep with
  | @segment a pc seg mem atPC =>
    obtain ⟨r, p, rfl⟩ := hrdy a pc atPC
    refine ⟨hp, ?_, ?_, ?_⟩
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact hnb x hx
      · simp only [List.mem_singleton] at hx; subst hx
        exact ⟨⟨⟨r.val, [p.val]⟩, rfl, rfl⟩, fun _ h => by simp [Occurrence.event?] at h⟩
    · intro a' h' tl' k' hp'
      by_cases ha : a' = consCta r p
      · subst ha
        simp only [Function.update_self, program_cons] at hp'
        cases pc <;> simp only [nonCoopProgram, Next.cursor] at hp' <;>
          try split_ifs at hp'
        all_goals
          first
          | (solve | cases hp')
          | (simp only [Option.some.injEq, Cursor.waiting.injEq] at hp'
             rcases hp' with ⟨rfl, rfl, rfl⟩
             exact ⟨r, p, rfl, rfl, rfl, rfl,
               fun _ hb => by
                 first
                 | (solve | simp [emWaitGemm, Event.bump?] at hb)
                 | (solve | simp [emBarArrive, Event.bump?] at hb)
                 | (solve | simp [emBarPoll, Event.bump?] at hb)
                 | (solve | simp [emPubTopk, Event.bump?] at hb)
                 | (solve | simp [emPollTopk, Event.bump?] at hb),
               fun _ _ _ _ hw => by
                 first
                 | (solve | (simp [emWaitGemm] at hw; rcases hw with ⟨rfl, _⟩; intro h; cases h))
                 | (solve | simp [emBarArrive] at hw)
                 | (solve | simp [emBarPoll] at hw)
                 | (solve | simp [emPubTopk] at hw)
                 | (solve | (simp [emPollTopk] at hw; rcases hw with ⟨rfl, _⟩; intro h; cases h))⟩)
      · simp only [Function.update_of_ne ha] at hp'
        exact hpc a' h' tl' k' hp'
    · intro a' pc' hp'
      by_cases ha : a' = consCta r p
      · subst ha
        exact ⟨r, p, rfl⟩
      · simp only [Function.update_of_ne ha] at hp'
        exact hrdy a' pc' hp'
  | @fire a h tl k final values atPC owned events =>
    obtain ⟨r, p, rfl, rfl, hact, hdir, hnbump, hnwait⟩ := hpc a h tl k atPC
    cases events with
    | cons _ _ _ hf rest =>
      cases rest with
      | nil =>
        have hpend_eq : ∀ {m' pend' v'}, Fire (nonCoopLaunch P cfg inp w) s.toMachine h m' pend' v' →
            pend' = [] := by
          intro m' pend' v' hf'
          cases hf' <;> simp [hp]
          case initiate => simp [isDirectEventM] at hdir
        have hp' := hpend_eq hf
        refine ⟨hp', ?_, ?_, ?_⟩
        · intro x hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hnb x hx
          · simp only [List.mem_singleton] at hx; subst hx
            refine ⟨⟨⟨r.val, [p.val]⟩, hact, rfl⟩, fun ae hae => ?_⟩
            simp only [Occurrence.event?] at hae
            injection hae with hae
            rw [← hae]
            exact ⟨hdir, hnbump, hnwait⟩
        · intro a' h' tl' k' hp'
          by_cases ha : a' = consCta r p
          · subst ha; simp at hp'
          · simp only [Function.update_of_ne ha] at hp'; exact hpc a' h' tl' k' hp'
        · intro a' pc' hp'
          by_cases ha : a' = consCta r p
          · subst ha; exact ⟨r, p, rfl⟩
          · simp only [Function.update_of_ne ha] at hp'; exact hrdy a' pc' hp'
  | @deliver pre post o b old hout =>
    simp [hp] at hout

private theorem noBarHist_of_run {P : Nat} {cfg : NonCoopCfg} {inp : NonCoopInputs P}
    {w : CellWrites} {σ : DistState} {sched : Schedule} {f : Config NonCoopPC}
    (hrun : Run (nonCoopLaunch P cfg inp w) ((nonCoopLaunch P cfg inp w).initial σ) sched f) :
    f.pending = [] ∧ NoBarHist f.history := by
  have go : ∀ {s u : Config NonCoopPC} {cs}, Run (nonCoopLaunch P cfg inp w) s cs u →
      (s.pending = [] ∧ NoBarHist s.history ∧
       (∀ a h tl k, s.pc a = some (.waiting h tl k) →
         ∃ (r : Fin 2) (p : Fin P), a = consCta r p ∧ tl = [] ∧ h.actor = a ∧
           isDirectEventM h.event = Bool.true ∧
           (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
           (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier)) ∧
       (∀ a pc, s.pc a = some (.ready pc) → ∃ (r : Fin 2) (p : Fin P), a = consCta r p)) →
      u.pending = [] ∧ NoBarHist u.history := by
    intro s u cs hr
    induction hr with
    | nil => intro hi; exact ⟨hi.1, hi.2.1⟩
    | cons st _ ih =>
      intro hi
      exact ih (noBarHist_of_step st hi.1 hi.2.1 hi.2.2.1 hi.2.2.2)
  refine go hrun ⟨rfl, fun _ h => by simp [Launch.initial] at h, ?_, ?_⟩
  · intro a h tl k hp
    simp only [Launch.initial] at hp
    cases hst : (nonCoopLaunch P cfg inp w).start a <;> simp [hst] at hp
  · intro a pc hp
    simp only [Launch.initial] at hp
    cases a with
    | cta c =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => simp [nonCoopLaunch] at hp
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [nonCoopLaunch] at hp
          split_ifs at hp with hlt
          · exact ⟨⟨r, hlt.1⟩, ⟨p, hlt.2⟩, rfl⟩
          · simp at hp
        | cons _ _ => simp [nonCoopLaunch] at hp
    | _ => simp [nonCoopLaunch] at hp

/-- **Unconditional 7-field `SoundLaunch`** for every `nonCoopLaunch P cfg inp w` (including M2
`RosterDiscipline`, vacuously discharged because no `.phase` or `.rendezvous` counter is emitted). -/
theorem nonCoopLaunch_sound (P : Nat) (cfg : NonCoopCfg) (inp : NonCoopInputs P)
    (w : CellWrites) : SoundLaunch (nonCoopLaunch P cfg inp w) where
  localNext a pc σ τ _ _ := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => rfl
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [nonCoopLaunch]
          split_ifs <;> cases pc <;> rfl
        | cons _ _ => rfl
    | _ => rfl
  footprints a pc := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => exact skipSeg_sound _
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [nonCoopLaunch]
          split_ifs with hr hp
          · cases pc with
            | localReduce => exact localReduceSeg_sound inp ⟨r, hr⟩ ⟨p, hp⟩
            | allreduce => exact allreduceSeg_sound ⟨r, hr⟩ ⟨p, hp⟩
            | _ => exact skipSeg_sound _
          · exact skipSeg_sound _
          · exact skipSeg_sound _
        | cons _ _ => exact skipSeg_sound _
    | _ => exact skipSeg_sound _
  pidLength a c hsome hcta := by
    cases a with
    | cta c' =>
      rcases c' with ⟨r, pids⟩
      cases hcta
      cases pids with
      | nil => simp [nonCoopLaunch] at hsome
      | cons p rest =>
        cases rest with
        | nil => rfl
        | cons _ _ => simp [nonCoopLaunch] at hsome
    | _ => simp [nonCoopLaunch] at hsome
  groups a pc s h tl k hnext := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => simp [nonCoopLaunch, idleProgram] at hnext
      | cons p rest =>
        cases rest with
        | nil =>
          simp only [nonCoopLaunch] at hnext
          split_ifs at hnext with hr hp
          · cases pc <;> simp only [nonCoopProgram] at hnext <;>
              try split_ifs at hnext
            all_goals
              first
              | (solve | cases hnext)
              | (simp only [Next.emitGroup.injEq] at hnext
                 rcases hnext with ⟨rfl, rfl, rfl⟩
                 exact ⟨Or.inl rfl, fun y hy => by
                   simp at hy; subst hy
                   first
                   | (solve | simp [emWaitGemm, consCta, agent_within_refl])
                   | (solve | simp [emBarArrive, consCta, agent_within_refl])
                   | (solve | simp [emBarPoll, consCta, agent_within_refl])
                   | (solve | simp [emPubTopk, consCta, agent_within_refl])
                   | (solve | simp [emPollTopk, consCta, agent_within_refl])⟩)
          · simp [idleProgram] at hnext
          · simp [idleProgram] at hnext
        | cons _ _ => simp [nonCoopLaunch, idleProgram] at hnext
    | _ => simp [nonCoopLaunch, idleProgram] at hnext
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    have ⟨_, hnb⟩ := noBarHist_of_run hrun
    obtain ⟨⟨cx, hox, hpx'⟩, _⟩ := hnb x hx
    obtain ⟨⟨cy, hoy, hpy'⟩, _⟩ := hnb y hy
    rw [hpx'] at hpx; rw [hpy'] at hpy
    injection hpx with h1; injection hpy with h2
    rw [hox, hoy, h1, ← h2]
    exact Or.inl (agent_within_refl _)
  uniqueThreadPath s sched f hrun x hx _ _ c g t hox := by
    have ⟨_, hnb⟩ := noBarHist_of_run hrun
    obtain ⟨⟨cx, hox', _⟩, _⟩ := hnb x hx
    rw [hox'] at hox; cases hox
  rosters s sched f hrun pre x post htr c hbar := by
    have ⟨_, hnb⟩ := noBarHist_of_run hrun
    have hx_mem : x ∈ f.trace := by rw [htr]; simp
    obtain ⟨occ, hocc_mem, hocc_ev⟩ := List.mem_filterMap.mp hx_mem
    obtain ⟨_, hev⟩ := hnb occ hocc_mem
    obtain ⟨_, hnbump, hnwait⟩ := hev x hocc_ev
    refine ⟨fun b hb hbc => False.elim (hnbump b hb (hbc ▸ hbar)),
            fun cmp n m _ hw _ => False.elim (hnwait c cmp n m hw hbar)⟩

/-- Unconditional 7-field `SoundLaunch` for the positive atomic-acquire non-cooperative launch. -/
theorem nonCoopAtomic_sound (P : Nat) (inp : NonCoopInputs P) (w : CellWrites) :
    SoundLaunch (nonCoopAtomicLaunch P inp w) :=
  nonCoopLaunch_sound P {} inp w

/-! ### Section 5: Reachability invariant, `DRF`, `¬ Fault`, `Safe`, and `ImplementsAll` -/

/-- Coarse stage of a consumer CTA `(r, p)` in `nonCoopAtomicLaunch`. -/
private def pcStage : Option (VeriTile.Dist.Cursor NonCoopPC) → Nat
  | some (.ready .waitGemm) => 0
  | some (.waiting _ _ _) => 0 -- refined per-stage via `stageOf` below
  | _ => 0

/-- Exact fine-grained stage `0..17` of a consumer CTA `(r, p)` in `nonCoopAtomicLaunch`:
- `0`: ready `waitGemm`
- `1`: waiting `emWaitGemm`
- `2`: ready `localReduce`
- `3`: waiting `emBarArrive` (Barrier 1)
- `4`: ready `bar1Poll old`
- `5`: waiting `emBarPoll` (Barrier 1)
- `6`: ready `pubTopk` (`p = 0` only)
- `7`: waiting `emPubTopk` (`p = 0` only)
- `8`: ready `pollTopk0` (`p = 0` only)
- `9`: waiting `emPollTopk 0` (`p = 0` only)
- `10`: ready `pollTopk1` (`p = 0` only)
- `11`: waiting `emPollTopk 1` (`p = 0` only)
- `12`: ready `bar2Arrive`
- `13`: waiting `emBarArrive` (Barrier 2)
- `14`: ready `bar2Poll old`
- `15`: waiting `emBarPoll` (Barrier 2)
- `16`: ready `allreduce`
- `17`: `none` (finished). -/
private def CursorMatches {P : Nat} (r : Fin 2) (p : Fin P) (st : Nat)
    (cur : Option (VeriTile.Dist.Cursor NonCoopPC)) : Prop :=
  match st with
  | 0 => cur = some (.ready .waitGemm)
  | 1 => cur = some (.waiting (emWaitGemm r p) [] (fun _ => .localReduce))
  | 2 => cur = some (.ready .localReduce)
  | 3 => cur = some (.waiting (emBarArrive r p) [] (fun res => .bar1Poll (readNatRes res)))
  | 4 => ∃ old < w4HighBit, cur = some (.ready (.bar1Poll old))
  | 5 => ∃ old < w4HighBit,
      cur = some (.waiting (emBarPoll {} r p) [] (fun res =>
        if w4Polling old (readNatRes res) then .bar1Poll old
        else if p.val = 0 then .pubTopk else .bar2Arrive))
  | 6 => p.val = 0 ∧ cur = some (.ready .pubTopk)
  | 7 => p.val = 0 ∧ cur = some (.waiting (emPubTopk r p) [] (fun _ => .pollTopk0))
  | 8 => p.val = 0 ∧ cur = some (.ready .pollTopk0)
  | 9 => p.val = 0 ∧ cur = some (.waiting (emPollTopk r 0 p) [] (fun _ => .pollTopk1))
  | 10 => p.val = 0 ∧ cur = some (.ready .pollTopk1)
  | 11 => p.val = 0 ∧ cur = some (.waiting (emPollTopk r 1 p) [] (fun _ => .bar2Arrive))
  | 12 => cur = some (.ready .bar2Arrive)
  | 13 => cur = some (.waiting (emBarArrive r p) [] (fun res => .bar2Poll (readNatRes res)))
  | 14 => ∃ old, w4HighBit ≤ old ∧ old < 2 * w4HighBit ∧ cur = some (.ready (.bar2Poll old))
  | 15 => ∃ old, w4HighBit ≤ old ∧ old < 2 * w4HighBit ∧
      cur = some (.waiting (emBarPoll {} r p) [] (fun res =>
        if w4Polling old (readNatRes res) then .bar2Poll old else .allreduce))
  | 16 => cur = some (.ready .allreduce)
  | 17 => cur = none
  | _ => False

/-- Deterministic tag recovering the unique ghost stage `0..17` from any cursor satisfying
`CursorMatches`. -/
private def cursorTag (cur : Option (VeriTile.Dist.Cursor NonCoopPC)) : Nat :=
  match cur with
  | none => 17
  | some (.ready .waitGemm) => 0
  | some (.ready .localReduce) => 2
  | some (.ready (.bar1Poll _)) => 4
  | some (.ready .pubTopk) => 6
  | some (.ready .pollTopk0) => 8
  | some (.ready .pollTopk1) => 10
  | some (.ready .bar2Arrive) => 12
  | some (.ready (.bar2Poll _)) => 14
  | some (.ready .allreduce) => 16
  | some (.waiting em _ k) =>
    match em.event with
    | .wait (.word a) _ _ _ =>
      if a.region.name = "gemm_done_flag_ptr" then 1
      else if a.space = .global 0 then 9 else 11
    | .access .update _ _ =>
      match k [] with
      | .bar1Poll _ => 3
      | _ => 13
    | .access .load _ _ =>
      match k [some (.of .nat (2 * w4HighBit))] with
      | .allreduce => 15
      | _ => 5
    | .access .store _ _ => 7
    | _ => 99

private theorem cursorTag_of_matches {P : Nat} {r : Fin 2} {p : Fin P}
    {s : Nat} {c : Option (VeriTile.Dist.Cursor NonCoopPC)}
    (hs : s ≤ 17) (hm : CursorMatches r p s c) : cursorTag c = s := by
  interval_cases s
  · rw [hm]; rfl
  · rw [hm]; simp [cursorTag, emWaitGemm, gemmDoneCell]
  · rw [hm]; rfl
  · rw [hm]; simp [cursorTag, emBarArrive]
  · rcases hm with ⟨_, _, rfl⟩; rfl
  · rcases hm with ⟨old, hold, rfl⟩
    have hp : w4Polling old (2 * w4HighBit) = Bool.true := by
      rw [w4Polling_eq_beq_testBit31, testBit31_of_lt_highBit hold, testBit31_two_highBit]; rfl
    simp [cursorTag, emBarPoll, readNatRes, MemCell.readAs, MemCell.of, hp]
  · rcases hm with ⟨_, rfl⟩; rfl
  · rcases hm with ⟨_, rfl⟩; simp [cursorTag, emPubTopk]
  · rcases hm with ⟨_, rfl⟩; rfl
  · rcases hm with ⟨_, rfl⟩; simp [cursorTag, emPollTopk, topkDoneCell]
  · rcases hm with ⟨_, rfl⟩; rfl
  · rcases hm with ⟨_, rfl⟩; simp [cursorTag, emPollTopk, topkDoneCell]
  · rw [hm]; rfl
  · rw [hm]; simp [cursorTag, emBarArrive]
  · rcases hm with ⟨_, _, _, rfl⟩; rfl
  · rcases hm with ⟨old, ho1, ho2, rfl⟩
    have hp : w4Polling old (2 * w4HighBit) = Bool.false := w4Polling_barrier2_done ho1 ho2
    simp [cursorTag, emBarPoll, readNatRes, MemCell.readAs, MemCell.of, hp]
  · rw [hm]; rfl
  · rw [hm]; rfl

private theorem cursorMatches_inj {P : Nat} {r : Fin 2} {p : Fin P}
    {c : Option (VeriTile.Dist.Cursor NonCoopPC)} {s1 s2 : Nat}
    (h1 : s1 ≤ 17) (h2 : s2 ≤ 17)
    (hm1 : CursorMatches r p s1 c) (hm2 : CursorMatches r p s2 c) : s1 = s2 :=
  (cursorTag_of_matches h1 hm1).symm.trans (cursorTag_of_matches h2 hm2)

private theorem cursorMatches_waiting_odd {P : Nat} {r : Fin 2} {p : Fin P} {s : Nat}
    {h : Emission} {tl : List Emission} {k : List (Option MemCell) → NonCoopPC}
    (hs : s ≤ 17) (hm : CursorMatches r p s (some (.waiting h tl k))) :
    s = 1 ∨ s = 3 ∨ s = 5 ∨ s = 7 ∨ s = 9 ∨ s = 11 ∨ s = 13 ∨ s = 15 := by
  interval_cases s <;> simp only [CursorMatches] at hm
  · cases hm
  · decide
  · cases hm
  · decide
  · rcases hm with ⟨_, _, hm⟩; cases hm
  · decide
  · rcases hm with ⟨_, hm⟩; cases hm
  · decide
  · rcases hm with ⟨_, hm⟩; cases hm
  · decide
  · rcases hm with ⟨_, hm⟩; cases hm
  · decide
  · cases hm
  · decide
  · rcases hm with ⟨_, _, _, hm⟩; cases hm
  · decide
  · cases hm
  · cases hm

/-- Number of completed barrier arrivals (`0`, `1`, or `2`) for stage `st`. -/
private def stageArrCount (st : Nat) : Nat :=
  if st < 4 then 0 else if st < 14 then 1 else 2

private theorem sum_arr_lt_highBit {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (st : Fin P → Nat) (hle : ∀ p, stageArrCount (st p) ≤ 1)
    (hzero : ∃ q : Fin P, stageArrCount (st q) = 0) :
    (∑ p : Fin P, stageArrCount (st p) * w4AddendVal P p.val) < w4HighBit := by
  obtain ⟨q, hq⟩ := hzero
  have hmem : q ∈ Finset.univ := Finset.mem_univ q
  rw [← Finset.add_sum_erase _ _ hmem, hq, Nat.zero_mul, Nat.zero_add]
  have hsum_le : (∑ p ∈ Finset.univ.erase q, stageArrCount (st p) * w4AddendVal P p.val) ≤
      ∑ p ∈ Finset.univ.erase q, w4AddendVal P p.val := by
    apply Finset.sum_le_sum
    intro p _
    have h1 := hle p
    calc stageArrCount (st p) * w4AddendVal P p.val
        ≤ 1 * w4AddendVal P p.val := Nat.mul_le_mul_right _ h1
      _ = w4AddendVal P p.val := Nat.one_mul _
  have htot : w4AddendVal P q.val + ∑ p ∈ Finset.univ.erase q, w4AddendVal P p.val = w4HighBit := by
    rw [Finset.add_sum_erase Finset.univ (fun p : Fin P => w4AddendVal P p.val) hmem]
    exact sum_w4AddendVal hP hPmax
  have hpos : 1 ≤ w4AddendVal P q.val := w4AddendVal_pos hP hPmax
  omega

private theorem sum_arr_ge_highBit {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (st : Fin P → Nat) (hge : ∀ p, 1 ≤ stageArrCount (st p)) :
    w4HighBit ≤ ∑ p : Fin P, stageArrCount (st p) * w4AddendVal P p.val := by
  rw [← sum_w4AddendVal hP hPmax]
  apply Finset.sum_le_sum
  intro p _
  calc w4AddendVal P p.val = 1 * w4AddendVal P p.val := (Nat.one_mul _).symm
    _ ≤ stageArrCount (st p) * w4AddendVal P p.val := Nat.mul_le_mul_right _ (hge p)

private theorem sum_arr_lt_two_highBit {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (st : Fin P → Nat) (hle : ∀ p, stageArrCount (st p) ≤ 2)
    (hlt : ∃ q : Fin P, stageArrCount (st q) ≤ 1) :
    (∑ p : Fin P, stageArrCount (st p) * w4AddendVal P p.val) < 2 * w4HighBit := by
  obtain ⟨q, hq⟩ := hlt
  have hmem : q ∈ Finset.univ := Finset.mem_univ q
  rw [← Finset.add_sum_erase _ _ hmem]
  have hq_le : stageArrCount (st q) * w4AddendVal P q.val ≤ w4AddendVal P q.val := by
    calc stageArrCount (st q) * w4AddendVal P q.val
        ≤ 1 * w4AddendVal P q.val := Nat.mul_le_mul_right _ hq
      _ = w4AddendVal P q.val := Nat.one_mul _
  have hrest_le : (∑ p ∈ Finset.univ.erase q, stageArrCount (st p) * w4AddendVal P p.val) ≤
      2 * ∑ p ∈ Finset.univ.erase q, w4AddendVal P p.val := by
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro p _
    exact Nat.mul_le_mul_right _ (hle p)
  have htot : w4AddendVal P q.val + ∑ p ∈ Finset.univ.erase q, w4AddendVal P p.val = w4HighBit := by
    rw [Finset.add_sum_erase Finset.univ (fun p : Fin P => w4AddendVal P p.val) hmem]
    exact sum_w4AddendVal hP hPmax
  have hpos : 1 ≤ w4AddendVal P q.val := w4AddendVal_pos hP hPmax
  omega

private theorem sum_arr_eq_two_highBit {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (st : Fin P → Nat) (hall : ∀ p, stageArrCount (st p) = 2) :
    (∑ p : Fin P, stageArrCount (st p) * w4AddendVal P p.val) = 2 * w4HighBit := by
  have heq : (∑ p : Fin P, stageArrCount (st p) * w4AddendVal P p.val) =
      ∑ p : Fin P, 2 * w4AddendVal P p.val := by
    apply Finset.sum_congr rfl; intro p _; rw [hall p]
  rw [heq, ← Finset.mul_sum, sum_w4AddendVal hP hPmax]

/-- Ghost state witnessing the exact stage and HB history indices of every CTA in
`nonCoopAtomicLaunch`. -/
private structure NonCoopGhost (P : Nat) where
  st : Fin 2 → Fin P → Nat
  iB1Arr : Fin 2 → Fin P → Nat
  jB1Exit : Fin 2 → Fin P → Nat
  iPub : Fin 2 → Nat
  jPoll : Fin 2 → Fin 2 → Nat
  iB2Arr : Fin 2 → Fin P → Nat
  jB2Exit : Fin 2 → Fin P → Nat

/-- Classification of every memory access in a history of `nonCoopAtomicLaunch`. -/
private inductive NonCoopAccessClass {P : Nat} (g : NonCoopGhost P) (k : Nat) (x : Occurrence)
    (q : Addr) (m' : Mode) (k' : AccessKind) : Prop where
  | grid (r : Fin 2) (hq : q = gridWord r.val) (ho : ∃ p : Fin P, x.owner = consCta r p)
      (hm : m' = .atomic .gpu .release ∨ m' = .atomic .gpu .acquire)
  | topk (r : Fin 2) (hq : q = topkDoneCell r.val)
      (hm : m' = .atomic .sys .release ∨ m' = .atomic .sys .acquire)
  | gemm (r : Fin 2) (hq : q = gemmDoneCell r.val) (hk : k' = .load)
  | out (r : Fin 2) (p : Fin P) (hq : q = outCell r.val p.val) (ho : x.owner = consCta r p)
      (hp : x.program? = some (consCta r p)) (hk : k' = .store)
  | reduceW (r : Fin 2) (p : Fin P) (hq : q = reduceCell r.val p.val) (hk : k' = .store)
      (ho : x.owner = consCta r p) (hp : x.program? = some (consCta r p))
      (h3 : 3 ≤ g.st r p) (h4 : 4 ≤ g.st r p → k < g.iB1Arr r p)
  | reduceR (r₁ r₂ : Fin 2) (p : Fin P) (hq : q = reduceCell r₁.val p.val) (hk : k' = .load)
      (ho : x.owner = consCta r₂ p) (hp : x.program? = some (consCta r₂ p))
      (h17 : g.st r₂ p = 17) (hj : g.jB2Exit r₂ p < k)

private theorem NonCoopAccessClass.mono {P : Nat} {g g' : NonCoopGhost P} {k : Nat} {x : Occurrence}
    {q : Addr} {m' : Mode} {k' : AccessKind}
    (h : NonCoopAccessClass g k x q m' k')
    (h3 : ∀ r p, 3 ≤ g.st r p → 3 ≤ g'.st r p)
    (h4 : ∀ r p, 4 ≤ g'.st r p → (4 ≤ g.st r p ∧ g'.iB1Arr r p = g.iB1Arr r p) ∨ k < g'.iB1Arr r p)
    (h17 : ∀ r p, g.st r p = 17 → g'.st r p = 17 ∧ g'.jB2Exit r p = g.jB2Exit r p) :
    NonCoopAccessClass g' k x q m' k' := by
  cases h with
  | grid r hq ho hm => exact .grid r hq ho hm
  | topk r hq hm => exact .topk r hq hm
  | gemm r hq hk => exact .gemm r hq hk
  | out r p hq ho hp hk => exact .out r p hq ho hp hk
  | reduceW r p hq hk ho hp h3g h4g =>
    refine .reduceW r p hq hk ho hp (h3 r p h3g) (fun h4' => ?_)
    rcases h4 r p h4' with ⟨h4old, hi⟩ | hlt
    · rw [hi]; exact h4g h4old
    · exact hlt
  | reduceR r₁ r₂ p hq hk ho hp h17g hj =>
    obtain ⟨h17', hj'⟩ := h17 r₂ p h17g
    exact .reduceR r₁ r₂ p hq hk ho hp h17' (hj'.symm ▸ hj)

private def NonCoopInv {P : Nat} (hP : 1 ≤ P) (inp : NonCoopInputs P)
    (init : DistState) (_w : CellWrites) (f : Config NonCoopPC) (g : NonCoopGhost P) : Prop :=
  let p0 : Fin P := ⟨0, hP⟩
  f.pending = [] ∧
  (∀ ae ∈ f.trace, isDirectEventM ae.2 = Bool.true) ∧
  -- Non-launched agents are none
  (∀ a, (∀ (r : Fin 2) (p : Fin P), a ≠ consCta r p) → f.pc a = none) ∧
  -- Each CTA matches its ghost stage `st r p ≤ 17`
  (∀ r p, g.st r p ≤ 17 ∧ CursorMatches r p (g.st r p) (f.pc (consCta r p))) ∧
  -- Barrier phase discipline
  (∀ r, (∃ q, g.st r q < 4) → ∀ p, g.st r p < 6) ∧
  (∀ r, (∃ q, g.st r q < 14) → ∀ p, g.st r p < 16) ∧
  -- Exact memory invariants
  (∀ r : Fin 2, f.mem.cell (gemmDoneCell r.val) = .of .nat 1) ∧
  (∀ r : Fin 2, f.mem.cell (topkDoneCell r.val) = .of .nat (if 8 ≤ g.st r p0 then 1 else 0)) ∧
  (∀ r : Fin 2, f.mem.cell (gridWord r.val) =
    .of .nat (∑ p : Fin P, stageArrCount (g.st r p) * w4AddendVal P p.val)) ∧
  (∀ r p, 3 ≤ g.st r p → f.mem.cell (reduceCell r.val p.val) = MemCell.real (inp r 0 p + inp r 1 p)) ∧
  (∀ r p, g.st r p = 17 → f.mem.cell (outCell r.val p.val) = MemCell.real (expectedNonCoopOutput inp r p)) ∧
  (∀ q, ¬ WrittenByNonCoop P q → f.mem.cell q = init.cell q) ∧
  -- History release-sequence extension on `gridWord` and single-write discipline on `topkDoneCell`
  (∀ k x, f.history[k]? = some x →
    (∀ r : Fin 2, x.extendsRelease (.word (gridWord r.val))) ∧
    (∀ r : Fin 2, (8 ≤ g.st r p0 → g.iPub r < k → x.extendsRelease (.word (topkDoneCell r.val)))) ∧
    (∀ q m' k', x.access q k' m' → NonCoopAccessClass g k x q m' k')) ∧
  -- Recorded HB anchor positions in `f.history`
  (∀ r p, 4 ≤ g.st r p →
    g.iB1Arr r p < f.history.length ∧
    f.history[g.iB1Arr r p]? = some (.issued (consCta r p) (emBarArrive r p))) ∧
  (∀ r p, 6 ≤ g.st r p →
    g.jB1Exit r p < f.history.length ∧
    f.history[g.jB1Exit r p]? = some (.issued (consCta r p) (emBarPoll {} r p)) ∧
    (∀ q : Fin P, g.iB1Arr r q < g.jB1Exit r p)) ∧
  (∀ r, 8 ≤ g.st r p0 →
    g.iPub r < f.history.length ∧
    g.jB1Exit r p0 < g.iPub r ∧
    f.history[g.iPub r]? = some (.issued (consCta r p0) (emPubTopk r p0))) ∧
  (∀ r peer, (if peer.val = 0 then 10 else 12) ≤ g.st r p0 →
    8 ≤ g.st peer p0 ∧
    g.jPoll r peer < f.history.length ∧
    g.iPub peer < g.jPoll r peer ∧
    f.history[g.jPoll r peer]? = some (.issued (consCta r p0) (emPollTopk r peer p0))) ∧
  (∀ r p, 14 ≤ g.st r p →
    g.iB2Arr r p < f.history.length ∧
    (p = p0 → ∀ peer : Fin 2, g.jPoll r peer < g.iB2Arr r p) ∧
    f.history[g.iB2Arr r p]? = some (.issued (consCta r p) (emBarArrive r p))) ∧
  (∀ r p, 16 ≤ g.st r p →
    g.jB2Exit r p < f.history.length ∧
    f.history[g.jB2Exit r p]? = some (.issued (consCta r p) (emBarPoll {} r p)) ∧
    (∀ q : Fin P, g.iB2Arr r q < g.jB2Exit r p))

private theorem inv_initial {P : Nat} (hP : 1 ≤ P) (inp : NonCoopInputs P)
    (init : DistState) (w : CellWrites) (hinit : ValidNonCoopInit init) :
    NonCoopInv hP inp init w ((nonCoopAtomicLaunch P inp w).initial init)
      ⟨fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0⟩ := by
  refine ⟨rfl, by simp [Launch.initial, Machine.trace], ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a h; simp [Launch.initial, nonCoopAtomicLaunch, start_other _ _ _ h]
  · intro r p; exact ⟨by dsimp; omega, by simp [CursorMatches, Launch.initial, nonCoopAtomicLaunch, start_cons]⟩
  · intro _ _ _; dsimp; omega
  · intro _ _ _; dsimp; omega
  · exact hinit.1
  · intro r; dsimp [Launch.initial]; simp [hinit.2.1 r]
  · intro r; dsimp [Launch.initial]; simp [hinit.2.2 r, stageArrCount]
  · intro _ _ h; dsimp at h; omega
  · intro _ _ h; dsimp at h; omega
  · intro _ _; rfl
  · intro k x hx; simp [Launch.initial] at hx
  · intro _ _ h; dsimp at h; omega
  · intro _ _ h; dsimp at h; omega
  · intro _ h; dsimp at h; omega
  · intro _ peer h; dsimp at h; split_ifs at h <;> omega
  · intro _ _ h; dsimp at h; omega
  · intro _ _ h; dsimp at h; omega

/-- Helper: updating `g.st` at `(r, p)` preserves `stageArrCount` sum if `stageArrCount` is unchanged,
or adds `w4AddendVal P p.val` when `stageArrCount` increases by 1. -/
private theorem sum_stageArrCount_update_same {P : Nat} (st : Fin P → Nat) (p : Fin P) (v : Nat)
    (heq : stageArrCount v = stageArrCount (st p)) :
    (∑ q : Fin P, stageArrCount (Function.update st p v q) * w4AddendVal P q.val) =
      ∑ q : Fin P, stageArrCount (st q) * w4AddendVal P q.val := by
  apply Finset.sum_congr rfl
  intro q _
  by_cases hq : q = p
  · subst hq; simp [heq]
  · simp [hq]

private theorem sum_stageArrCount_update_inc {P : Nat} (st : Fin P → Nat) (p : Fin P) (v : Nat)
    (hinc : stageArrCount v = stageArrCount (st p) + 1) :
    (∑ q : Fin P, stageArrCount (Function.update st p v q) * w4AddendVal P q.val) =
      (∑ q : Fin P, stageArrCount (st q) * w4AddendVal P q.val) + w4AddendVal P p.val := by
  have hmem : p ∈ Finset.univ := Finset.mem_univ p
  rw [← Finset.add_sum_erase _ _ hmem,
      ← Finset.add_sum_erase Finset.univ (fun q : Fin P => stageArrCount (st q) * w4AddendVal P q.val) hmem]
  have hrest : (∑ q ∈ Finset.univ.erase p, stageArrCount (Function.update st p v q) * w4AddendVal P q.val) =
      ∑ q ∈ Finset.univ.erase p, stageArrCount (st q) * w4AddendVal P q.val := by
    apply Finset.sum_congr rfl
    intro q hq
    have hne : q ≠ p := (Finset.mem_erase.mp hq).1
    simp [hne]
  rw [hrest, Function.update_self, hinc, Nat.add_mul, Nat.one_mul]
  omega

/-- Helper: stepping `nonCoopAtomicLaunch` preserves `NonCoopInv`. -/
private theorem inv_step {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    {inp : NonCoopInputs P} {init : DistState} {w : CellWrites}
    {s t : Config NonCoopPC} {ch : Choice} {g : NonCoopGhost P}
    (hinv : NonCoopInv hP inp init w s g)
    (hstep : step (nonCoopAtomicLaunch P inp w) s ch t) :
    ∃ g', NonCoopInv hP inp init w t g' := by
  dsimp only [NonCoopInv] at hinv ⊢
  set p0 : Fin P := ⟨0, hP⟩
  obtain ⟨hpend, hdir, hother, hcur, hbar1, hbar2, hgemm, htopk, hgrid, hred, hout, hframe,
    hhist, hB1A, hB1E, hPub, hPoll, hB2A, hB2E⟩ := hinv
  let L := nonCoopAtomicLaunch P inp w
  cases hstep with
  | @segment a pc seg mem atPC hcode hown hacc hrun =>
    -- Identify `a = consCta r p`
    have hex : ∃ (r : Fin 2) (p : Fin P), a = consCta r p := by
      by_contra hnone
      push Not at hnone
      rw [hother a hnone] at atPC; cases atPC
    obtain ⟨r, p, rfl⟩ := hex
    obtain ⟨hst_le, hcm⟩ := hcur r p
    -- Helper for updating ghost stage `st` at `(r, p)` without changing arrival counts or history anchors
    have updStage : ∀ (newSt : Nat), newSt ≤ 17 →
        stageArrCount newSt = stageArrCount (g.st r p) →
        g.st r p ≤ newSt →
        (newSt < 6 ∨ 6 ≤ g.st r p) →
        (newSt < 8 ∨ 8 ≤ g.st r p) →
        (newSt < 10 ∨ 10 ≤ g.st r p) →
        (newSt < 12 ∨ 12 ≤ g.st r p) →
        (newSt < 14 ∨ 14 ≤ g.st r p) →
        (newSt < 16 ∨ 16 ≤ g.st r p) →
        CursorMatches r p newSt (((L.program (consCta r p)).next pc s.mem).cursor) →
        (∀ r' : Fin 2, mem.cell (gemmDoneCell r'.val) = .of .nat 1) →
        (∀ r' : Fin 2, mem.cell (topkDoneCell r'.val) = .of .nat (if 8 ≤ g.st r' p0 then 1 else 0)) →
        (∀ r' : Fin 2, mem.cell (gridWord r'.val) =
          .of .nat (∑ q : Fin P, stageArrCount (g.st r' q) * w4AddendVal P q.val)) →
        (∀ r' p', 3 ≤ (if r' = r ∧ p' = p then newSt else g.st r' p') →
          mem.cell (reduceCell r'.val p'.val) = MemCell.real (inp r' 0 p' + inp r' 1 p')) →
        (∀ r' p', (if r' = r ∧ p' = p then newSt else g.st r' p') = 17 →
          mem.cell (outCell r'.val p'.val) = MemCell.real (expectedNonCoopOutput inp r' p')) →
        (∀ q, ¬ WrittenByNonCoop P q → mem.cell q = init.cell q) →
        (∀ q m' k', (Occurrence.segment (consCta r p) (seg.reads s.mem) (seg.writes s.mem)).access q k' m' →
          (∃ (r' : Fin 2) (p' : Fin P), q = outCell r'.val p'.val ∧ consCta r p = consCta r' p' ∧ k' = .store) ∨
          (∃ (r' : Fin 2) (p' : Fin P), q = reduceCell r'.val p'.val ∧ k' = .store ∧ consCta r p = consCta r' p' ∧
            3 ≤ newSt ∧ newSt < 4) ∨
          (∃ (r₁ : Fin 2) (r₂ : Fin 2) (p' : Fin P), q = reduceCell r₁.val p'.val ∧ k' = .load ∧ consCta r p = consCta r₂ p' ∧
            newSt = 17 ∧ g.jB2Exit r₂ p' < s.history.length)) →
        ∃ g', NonCoopInv hP inp init w
          { s with
            mem := mem
            history := s.history ++ [.segment (consCta r p) (seg.reads s.mem) (seg.writes s.mem)]
            pc := Function.update s.pc (consCta r p) (((L.program (consCta r p)).next pc s.mem).cursor) } g' := by
      intro newSt hle harr hmono h6 h8 h10 h12 h14 h16 hnewCm hgm htk hgr hrd hot hfr hsegAcc
      let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p then newSt else g.st r' p'
      refine ⟨{ g with st := st' }, ?_⟩
      dsimp only [NonCoopInv]
      rw [show (⟨0, hP⟩ : Fin P) = p0 from rfl]
      refine ⟨hpend, ?_, ?_, ?_, ?_, ?_, hgm, ?_, ?_, hrd, hot, hfr, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro ae hae
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, List.append_nil] at hae
        exact hdir ae hae
      · intro a ha
        simp only [Function.update_of_ne (ha r p)]
        exact hother a ha
      · intro r' p'
        by_cases hEq : r' = r ∧ p' = p
        · rcases hEq with ⟨rfl, rfl⟩
          simp only [st', and_self, ↓reduceIte, Function.update_self]
          exact ⟨hle, hnewCm⟩
        · have hne : consCta r' p' ≠ consCta r p := fun h => hEq (consCta_inj h)
          simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]
          exact hcur r' p'
      · intro r' ⟨q, hq⟩ p'
        have hq' : g.st r' q < 4 := by
          by_cases hEq : r' = r ∧ q = p
          · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at hq; omega
          · simp only [st', hEq, ↓reduceIte] at hq; exact hq
        have hp' := hbar1 r' ⟨q, hq'⟩ p'
        by_cases hEq : r' = r ∧ p' = p
        · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
        · simp only [st', hEq, ↓reduceIte]; exact hp'
      · intro r' ⟨q, hq⟩ p'
        have hq' : g.st r' q < 14 := by
          by_cases hEq : r' = r ∧ q = p
          · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at hq; omega
          · simp only [st', hEq, ↓reduceIte] at hq; exact hq
        have hp' := hbar2 r' ⟨q, hq'⟩ p'
        by_cases hEq : r' = r ∧ p' = p
        · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
        · simp only [st', hEq, ↓reduceIte]; exact hp'
      · intro r'
        rw [htk r']
        have hiff : (8 ≤ st' r' p0) ↔ (8 ≤ g.st r' p0) := by
          by_cases hEq : r' = r ∧ p0 = p
          · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
          · simp only [st', hEq, ↓reduceIte]
        simp only [hiff]
      · intro r'
        rw [hgr r']
        congr 1
        apply Finset.sum_congr rfl; intro q _
        by_cases hEq : r' = r ∧ q = p
        · rcases hEq with ⟨rfl, rfl⟩; simp [st', harr]
        · simp [st', hEq]
      · intro k x hx
        by_cases hlt : k < s.history.length
        · rw [List.getElem?_append_left hlt] at hx
          obtain ⟨he1, he2, hacc'⟩ := hhist k x hx
          refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k' ha => ?_⟩
          · by_cases hEq : r' = r ∧ p0 = p
            · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at h8'; omega
            · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
          · refine (hacc' q m' k' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ⟨?_, rfl⟩)
            · by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
              · simp only [st', hEq, ↓reduceIte]; exact h3
            · by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at h4'
                unfold stageArrCount at harr; split_ifs at harr <;> omega
              · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
            · by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
              · simp only [st', hEq, ↓reduceIte]; exact h17
        · rw [List.getElem?_append_right (by omega)] at hx
          have hk : k = s.history.length := by
            have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
          subst hk; simp at hx; subst hx
          refine ⟨fun r' k' m' ha hw => ?_, fun r' _ _ k' m' ha hw => ?_, fun q m' k' ha => ?_⟩
          · rcases hsegAcc (gridWord r'.val) m' k' ha with ⟨_, _, heq, _⟩ | ⟨_, _, heq, _⟩ | ⟨_, _, _, heq, _⟩ <;>
              simp [gridWord, outCell, reduceCell] at heq
          · rcases hsegAcc (topkDoneCell r'.val) m' k' ha with ⟨_, _, heq, _⟩ | ⟨_, _, heq, _⟩ | ⟨_, _, _, heq, _⟩ <;>
              simp [topkDoneCell, outCell, reduceCell] at heq
          · rcases hsegAcc q m' k' ha with ⟨r', p', h1, h2, h3⟩ | ⟨r', p', h1, h2, h3, h4, h5⟩ |
                ⟨r₁, r₂, p', h1, h2, h3, h4, h5⟩
            · exact .out r' p' h1 h2 (by simp [Occurrence.program?, h2]) h3
            · rcases consCta_inj h3 with ⟨rfl, rfl⟩
              exact .reduceW r p h1 h2 rfl rfl (by simp [st', h4]) (fun hge => by simp [st'] at hge; omega)
            · rcases consCta_inj h3 with ⟨rfl, rfl⟩
              exact .reduceR r₁ r p h1 h2 rfl rfl (by simp [st', h4]) h5
      · intro r' p' h4'
        have h4 : 4 ≤ g.st r' p' := by
          by_cases hEq : r' = r ∧ p' = p
          · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at h4'
            unfold stageArrCount at harr; split_ifs at harr <;> omega
          · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
        obtain ⟨hlt, heq⟩ := hB1A r' p' h4
        exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
      · intro r' p' h6'
        have h6g : 6 ≤ g.st r' p' := by
          by_cases hEq : r' = r ∧ p' = p
          · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at h6'; omega
          · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
        obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
        exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
      · intro r' h8'
        have h8g : 8 ≤ g.st r' p0 := by
          by_cases hEq : r' = r ∧ p0 = p
          · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at h8'; omega
          · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
        obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
        exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
      · intro r' peer hp'
        have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
          by_cases hEq : r' = r ∧ p0 = p
          · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at hp'
            split_ifs at hp' ⊢ <;> omega
          · simp only [st', hEq, ↓reduceIte] at hp'; exact hp'
        obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
        refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
        by_cases hEq : peer = r ∧ p0 = p
        · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
        · simp only [st', hEq, ↓reduceIte]; exact h8p
      · intro r' p' h14'
        have h14g : 14 ≤ g.st r' p' := by
          by_cases hEq : r' = r ∧ p' = p
          · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at h14'; omega
          · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
        obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
        exact ⟨by simp; omega, hp0, by rw [List.getElem?_append_left hlt]; exact heq⟩
      · intro r' p' h16'
        have h16g : 16 ≤ g.st r' p' := by
          by_cases hEq : r' = r ∧ p' = p
          · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte] at h16'; omega
          · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
        obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
        exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
    -- Dispatch on the current ghost stage `g.st r p` (only even stages are `.ready`!)
    have hst_cases : g.st r p = 0 ∨ g.st r p = 2 ∨ g.st r p = 4 ∨ g.st r p = 6 ∨
        g.st r p = 8 ∨ g.st r p = 10 ∨ g.st r p = 12 ∨ g.st r p = 14 ∨ g.st r p = 16 := by
      have htag := cursorTag_of_matches hst_le hcm
      rw [atPC] at htag
      cases pc <;> simp [cursorTag] at htag <;> omega
    rcases hst_cases with hs0 | hs2 | hs4 | hs6 | hs8 | hs10 | hs12 | hs14 | hs16
    · -- Stage 0 -> 1 (`waitGemm`, skipSeg)
      rw [hs0] at hcm; simp only [CursorMatches, atPC, Option.some.injEq, Cursor.ready.injEq] at hcm; subst hcm
      rw [hcode, nonCoopAtomicLaunch, program_cons] at hrun; simp [nonCoopProgram, skipSeg] at hrun; subst hrun
      refine updStage 1 (by omega) (by rw [hs0]; rfl) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) ?_ hgemm htopk hgrid ?_ ?_ hframe ?_
      · simp [CursorMatches, L, nonCoopAtomicLaunch, program_cons, nonCoopProgram, Next.cursor]
      · intro r' p' h3; apply hred r' p'; split_ifs at h3 with hEq
        · omega
        · exact h3
      · intro r' p' h17; apply hout r' p'; split_ifs at h17 with hEq
        · omega
        · exact h17
      · intro q m' k' ha; rw [hcode, nonCoopAtomicLaunch, program_cons] at ha; cases k' <;> cases m' <;> simp [nonCoopProgram, skipSeg, Occurrence.access] at ha
    · -- Stage 2 -> 3 (`localReduce`, writes `reduceCell r p`)
      rw [hs2] at hcm; simp only [CursorMatches, atPC, Option.some.injEq, Cursor.ready.injEq] at hcm; subst hcm
      rw [hcode, nonCoopAtomicLaunch, program_cons] at hrun; simp only [nonCoopProgram, localReduceSeg, Option.some.injEq] at hrun; subst hrun
      have hcell : ∀ q, (writeLocalCell s.mem (consCta r p) "symm_reduce_buffer" p.val
          (MemCell.real (inp r 0 p + inp r 1 p))).cell q =
          if q = reduceCell r.val p.val then MemCell.real (inp r 0 p + inp r 1 p) else s.mem.cell q :=
        fun q => writeLocalCell_cell s.mem ⟨r.val, [p.val]⟩ "symm_reduce_buffer" p.val _
          (viewName_address_reduce r.val p.val p.val) q
      refine updStage 3 (by omega) (by rw [hs2]; rfl) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
      · simp [CursorMatches, L, nonCoopAtomicLaunch, program_cons, nonCoopProgram, Next.cursor]
      · intro r'; rw [hcell, if_neg (by simp [gemmDoneCell, reduceCell])]; exact hgemm r'
      · intro r'; rw [hcell, if_neg (by simp [topkDoneCell, reduceCell])]; exact htopk r'
      · intro r'; rw [hcell, if_neg (by simp [gridWord, reduceCell])]; exact hgrid r'
      · intro r' p' h3
        rw [hcell]
        by_cases hEq : r' = r ∧ p' = p
        · rcases hEq with ⟨rfl, rfl⟩; simp
        · have hne : reduceCell r'.val p'.val ≠ reduceCell r.val p.val := by
            intro h; simp [reduceCell] at h; exact hEq ⟨Fin.ext h.1, Fin.ext h.2⟩
          simp only [hEq, ↓reduceIte] at h3
          rw [if_neg hne]; exact hred r' p' h3
      · intro r' p' h17
        rw [hcell]
        have hne : outCell r'.val p'.val ≠ reduceCell r.val p.val := by simp [outCell, reduceCell]
        rw [if_neg hne]
        apply hout r' p'; split_ifs at h17 <;> omega
      · intro q hnw
        rw [hcell]
        have hne : q ≠ reduceCell r.val p.val := fun heq => hnw (heq ▸ WrittenByNonCoop.reduce r p)
        rw [if_neg hne]; exact hframe q hnw
      · intro q m' k' ha
        rw [hcode, nonCoopAtomicLaunch, program_cons] at ha
        simp only [nonCoopProgram, localReduceSeg, Occurrence.access] at ha
        cases k' <;> cases m' <;> simp at ha
        subst ha
        exact Or.inr (Or.inl ⟨r, p, rfl, rfl, rfl, by omega, by omega⟩)
    · -- Stage 4 -> 5 (`bar1Poll old`, skipSeg)
      rw [hs4] at hcm; obtain ⟨old, hold, hcm⟩ := hcm
      simp only [atPC, Option.some.injEq, Cursor.ready.injEq] at hcm; subst hcm
      rw [hcode, nonCoopAtomicLaunch, program_cons] at hrun; simp [nonCoopProgram, skipSeg] at hrun; subst hrun
      refine updStage 5 (by omega) (by rw [hs4]; rfl) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) ?_ hgemm htopk hgrid ?_ ?_ hframe ?_
      · exact ⟨old, hold, by simp [L, nonCoopAtomicLaunch, program_cons, nonCoopProgram, Next.cursor]⟩
      · intro r' p' h3; apply hred r' p'; split_ifs at h3 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h3
      · intro r' p' h17; apply hout r' p'; split_ifs at h17 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h17
      · intro q m' k' ha; rw [hcode, nonCoopAtomicLaunch, program_cons] at ha; cases k' <;> cases m' <;> simp [nonCoopProgram, skipSeg, Occurrence.access] at ha
    · -- Stage 6 -> 7 (`pubTopk`, skipSeg)
      rw [hs6] at hcm; obtain ⟨hp0, hcm⟩ := hcm
      simp only [atPC, Option.some.injEq, Cursor.ready.injEq] at hcm; subst hcm
      rw [hcode, nonCoopAtomicLaunch, program_cons] at hrun; simp [nonCoopProgram, skipSeg] at hrun; subst hrun
      refine updStage 7 (by omega) (by rw [hs6]; rfl) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) ?_ hgemm htopk hgrid ?_ ?_ hframe ?_
      · exact ⟨hp0, by simp [L, nonCoopAtomicLaunch, program_cons, nonCoopProgram, Next.cursor]⟩
      · intro r' p' h3; apply hred r' p'; split_ifs at h3 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h3
      · intro r' p' h17; apply hout r' p'; split_ifs at h17 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h17
      · intro q m' k' ha; rw [hcode, nonCoopAtomicLaunch, program_cons] at ha; cases k' <;> cases m' <;> simp [nonCoopProgram, skipSeg, Occurrence.access] at ha
    · -- Stage 8 -> 9 (`pollTopk0`, skipSeg)
      rw [hs8] at hcm; obtain ⟨hp0, hcm⟩ := hcm
      simp only [atPC, Option.some.injEq, Cursor.ready.injEq] at hcm; subst hcm
      rw [hcode, nonCoopAtomicLaunch, program_cons] at hrun; simp [nonCoopProgram, skipSeg] at hrun; subst hrun
      refine updStage 9 (by omega) (by rw [hs8]; rfl) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) ?_ hgemm htopk hgrid ?_ ?_ hframe ?_
      · exact ⟨hp0, by simp [L, nonCoopAtomicLaunch, program_cons, nonCoopProgram, Next.cursor]⟩
      · intro r' p' h3; apply hred r' p'; split_ifs at h3 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h3
      · intro r' p' h17; apply hout r' p'; split_ifs at h17 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h17
      · intro q m' k' ha; rw [hcode, nonCoopAtomicLaunch, program_cons] at ha; cases k' <;> cases m' <;> simp [nonCoopProgram, skipSeg, Occurrence.access] at ha
    · -- Stage 10 -> 11 (`pollTopk1`, skipSeg)
      rw [hs10] at hcm; obtain ⟨hp0, hcm⟩ := hcm
      simp only [atPC, Option.some.injEq, Cursor.ready.injEq] at hcm; subst hcm
      rw [hcode, nonCoopAtomicLaunch, program_cons] at hrun; simp [nonCoopProgram, skipSeg] at hrun; subst hrun
      refine updStage 11 (by omega) (by rw [hs10]; rfl) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) ?_ hgemm htopk hgrid ?_ ?_ hframe ?_
      · exact ⟨hp0, by simp [L, nonCoopAtomicLaunch, program_cons, nonCoopProgram, Next.cursor]⟩
      · intro r' p' h3; apply hred r' p'; split_ifs at h3 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h3
      · intro r' p' h17; apply hout r' p'; split_ifs at h17 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h17
      · intro q m' k' ha; rw [hcode, nonCoopAtomicLaunch, program_cons] at ha; cases k' <;> cases m' <;> simp [nonCoopProgram, skipSeg, Occurrence.access] at ha
    · -- Stage 12 -> 13 (`bar2Arrive`, skipSeg)
      rw [hs12] at hcm; simp only [CursorMatches, atPC, Option.some.injEq, Cursor.ready.injEq] at hcm; subst hcm
      rw [hcode, nonCoopAtomicLaunch, program_cons] at hrun; simp [nonCoopProgram, skipSeg] at hrun; subst hrun
      refine updStage 13 (by omega) (by rw [hs12]; rfl) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) ?_ hgemm htopk hgrid ?_ ?_ hframe ?_
      · simp [CursorMatches, L, nonCoopAtomicLaunch, program_cons, nonCoopProgram, Next.cursor]
      · intro r' p' h3; apply hred r' p'; split_ifs at h3 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h3
      · intro r' p' h17; apply hout r' p'; split_ifs at h17 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h17
      · intro q m' k' ha; rw [hcode, nonCoopAtomicLaunch, program_cons] at ha; cases k' <;> cases m' <;> simp [nonCoopProgram, skipSeg, Occurrence.access] at ha
    · -- Stage 14 -> 15 (`bar2Poll old`, skipSeg)
      rw [hs14] at hcm; obtain ⟨old, ho1, ho2, hcm⟩ := hcm
      simp only [atPC, Option.some.injEq, Cursor.ready.injEq] at hcm; subst hcm
      rw [hcode, nonCoopAtomicLaunch, program_cons] at hrun; simp [nonCoopProgram, skipSeg] at hrun; subst hrun
      refine updStage 15 (by omega) (by rw [hs14]; rfl) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) ?_ hgemm htopk hgrid ?_ ?_ hframe ?_
      · exact ⟨old, ho1, ho2, by simp [L, nonCoopAtomicLaunch, program_cons, nonCoopProgram, Next.cursor]⟩
      · intro r' p' h3; apply hred r' p'; split_ifs at h3 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h3
      · intro r' p' h17; apply hout r' p'; split_ifs at h17 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h17
      · intro q m' k' ha; rw [hcode, nonCoopAtomicLaunch, program_cons] at ha; cases k' <;> cases m' <;> simp [nonCoopProgram, skipSeg, Occurrence.access] at ha
    · -- Stage 16 -> 17 (`allreduce`, reads `reduceCell 0 p, reduceCell 1 p`, writes `outCell r p`)
      rw [hs16] at hcm; simp only [CursorMatches, atPC, Option.some.injEq, Cursor.ready.injEq] at hcm; subst hcm
      rw [hcode, nonCoopAtomicLaunch, program_cons] at hrun; simp only [nonCoopProgram, allreduceSeg, Option.some.injEq] at hrun; subst hrun
      -- Since `g.st r p = 16`, `hbar2` implies `∀ q, 14 ≤ g.st r q`, in particular `14 ≤ g.st r p0`,
      -- so `hPoll` implies `8 ≤ g.st 0 p0` and `8 ≤ g.st 1 p0`, so `hbar1` implies `∀ r₁ q, 4 ≤ g.st r₁ q`!
      have hall_r_14 : ∀ q : Fin P, 14 ≤ g.st r q := by
        intro q; by_contra hlt; push Not at hlt; have := hbar2 r ⟨q, hlt⟩ p; omega
      have h14_p0 : 14 ≤ g.st r p0 := hall_r_14 p0
      have h8_peer : ∀ peer : Fin 2, 8 ≤ g.st peer p0 := by
        intro peer
        have hge : (if peer.val = 0 then 10 else 12) ≤ g.st r p0 := by split_ifs <;> omega
        exact (hPoll r peer hge).1
      have h3_both : ∀ r₁ : Fin 2, 3 ≤ g.st r₁ p := by
        intro r₁
        have hall_4 : ∀ q : Fin P, 4 ≤ g.st r₁ q := by
          intro q; by_contra hlt; push Not at hlt; have := hbar1 r₁ ⟨q, hlt⟩ p0; have := h8_peer r₁; omega
        have := hall_4 p; omega
      have hred0 := hred 0 p (h3_both 0)
      have hred1 := hred 1 p (h3_both 1)
      simp only [Fin.val_zero] at hred0
      simp only [Fin.val_one] at hred1
      have hval_eq :
          readReal (s.mem.cell (reduceCell 0 p.val)) + readReal (s.mem.cell (reduceCell 1 p.val)) =
            expectedNonCoopOutput inp r p := by
        rw [hred0, hred1, readReal_real, readReal_real, expectedNonCoopOutput_eq]
      have hcell : ∀ q, (writeLocalCell s.mem (consCta r p) "symm_output_buffer" p.val
          (MemCell.real (readReal (s.mem.cell (reduceCell 0 p.val)) + readReal (s.mem.cell (reduceCell 1 p.val))))).cell q =
          if q = outCell r.val p.val then MemCell.real (expectedNonCoopOutput inp r p) else s.mem.cell q := by
        intro q
        rw [hval_eq]
        exact writeLocalCell_cell s.mem ⟨r.val, [p.val]⟩ "symm_output_buffer" p.val _
          (viewName_address_out r.val p.val p.val) q
      obtain ⟨hjB2_lt, _, _⟩ := hB2E r p (by omega)
      refine updStage 17 (by omega) (by rw [hs16]; rfl) (by omega) (by omega) (by omega) (by omega)
        (by omega) (by omega) (by omega) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
      · simp [CursorMatches, L, nonCoopAtomicLaunch, program_cons, nonCoopProgram, Next.cursor]
      · intro r'; rw [hcell, if_neg (by simp [gemmDoneCell, outCell])]; exact hgemm r'
      · intro r'; rw [hcell, if_neg (by simp [topkDoneCell, outCell])]; exact htopk r'
      · intro r'; rw [hcell, if_neg (by simp [gridWord, outCell])]; exact hgrid r'
      · intro r' p' h3
        rw [hcell]; simp only [show reduceCell r'.val p'.val ≠ outCell r.val p.val by simp [reduceCell, outCell], ↓reduceIte]
        apply hred r' p'; split_ifs at h3 with hEq <;> first | (rcases hEq with ⟨rfl, rfl⟩; omega) | exact h3
      · intro r' p' h17
        rw [hcell]
        by_cases hEq : r' = r ∧ p' = p
        · rcases hEq with ⟨rfl, rfl⟩; simp
        · have hne : outCell r'.val p'.val ≠ outCell r.val p.val := by
            intro h; simp [outCell] at h; exact hEq ⟨Fin.ext h.1, Fin.ext h.2⟩
          simp only [hEq, ↓reduceIte] at h17
          rw [if_neg hne]; exact hout r' p' h17
      · intro q hnw
        rw [hcell]
        have hne : q ≠ outCell r.val p.val := fun heq => hnw (heq ▸ WrittenByNonCoop.out r p)
        rw [if_neg hne]; exact hframe q hnw
      · intro q m' k' ha
        rw [hcode, nonCoopAtomicLaunch, program_cons] at ha
        simp only [nonCoopProgram, allreduceSeg, Occurrence.access] at ha
        cases k' <;> cases m' <;> simp at ha
        · rcases ha with rfl | rfl
          · exact Or.inr (Or.inr ⟨0, r, p, rfl, rfl, rfl, rfl, hjB2_lt⟩)
          · exact Or.inr (Or.inr ⟨1, r, p, rfl, rfl, rfl, rfl, hjB2_lt⟩)
        · subst ha
          exact Or.inl ⟨r, p, rfl, rfl, rfl⟩
  | @fire a h tl k final values atPC owned events =>
    -- Identify `a = consCta r p`
    have hex : ∃ (r : Fin 2) (p : Fin P), a = consCta r p := by
      by_contra hnone
      push Not at hnone
      rw [hother a hnone] at atPC; cases atPC
    obtain ⟨r, p, rfl⟩ := hex
    obtain ⟨hst_le, hcm⟩ := hcur r p
    -- Only odd stages `1, 3, 5, 7, 9, 11, 13, 15` are `.waiting`!
    have hst_cases : g.st r p = 1 ∨ g.st r p = 3 ∨ g.st r p = 5 ∨ g.st r p = 7 ∨
        g.st r p = 9 ∨ g.st r p = 11 ∨ g.st r p = 13 ∨ g.st r p = 15 :=
      cursorMatches_waiting_odd hst_le (atPC ▸ hcm)
    rcases hst_cases with hs1 | hs3 | hs5 | hs7 | hs9 | hs11 | hs13 | hs15
    · -- Stage 1 -> 2: fire `emWaitGemm r p`
      rw [hs1] at hcm; simp only [CursorMatches, atPC, Option.some.injEq, Cursor.waiting.injEq] at hcm
      rcases hcm with ⟨rfl, rfl, rfl⟩
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          cases hf with
          | wait _ _ _ _ _ old hread hena =>
            let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p then 2 else g.st r' p'
            refine ⟨{ g with st := st' }, hpend, ?_, ?_, ?_, ?_, ?_, hgemm, ?_, ?_, ?_, ?_, hframe,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro ae hae
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                Occurrence.event?, List.mem_append, List.mem_singleton] at hae
              rcases hae with hae | rfl
              · exact hdir ae hae
              · rfl
            · intro a' ha'; simp only [Function.update_of_ne (ha' r p)]; exact hother a' ha'
            · intro r' p'
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', CursorMatches]
              · have hne : consCta r' p' ≠ consCta r p := fun h => hEq (consCta_inj h)
                simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 4 := by
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st']
              · simp only [st', hEq, ↓reduceIte]; exact hbar1 r' ⟨q, hq'⟩ p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 14 := by
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st']
              · simp only [st', hEq, ↓reduceIte]; exact hbar2 r' ⟨q, hq'⟩ p'
            · intro r'; rw [htopk r']
              by_cases hEq : r' = r ∧ p0 = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs1]
              · simp [st', hEq]
            · intro r'; rw [hgrid r']; congr 1
              apply Finset.sum_congr rfl; intro q _
              by_cases hEq : r' = r ∧ q = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs1, stageArrCount]
              · simp [st', hEq]
            · intro r' p' h3; apply hred r' p'; simp only [st'] at h3; split_ifs at h3 <;> omega
            · intro r' p' h17; apply hout r' p'; simp only [st'] at h17; split_ifs at h17 <;> omega
            · intro k' x hx
              by_cases hlt : k' < s.history.length
              · rw [List.getElem?_append_left hlt] at hx
                obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k'' ha => ?_⟩
                · by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h8'
                  · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ⟨?_, rfl⟩)
                  · by_cases hEq : r' = r ∧ p' = p
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte]; exact h3
                  · by_cases hEq : r' = r ∧ p' = p
                    · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h4'
                    · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                  · by_cases hEq : r' = r ∧ p' = p
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte]; exact h17
              · rw [List.getElem?_append_right (by omega)] at hx
                have hk : k' = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                subst hk; simp at hx; subst hx
                refine ⟨fun r' k'' m' ha hw => ?_, fun r' _ _ k'' m' ha hw => ?_, fun q m' k'' ha => ?_⟩
                · simp [Occurrence.access, emWaitGemm, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                · simp [Occurrence.access, emWaitGemm, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                · simp [Occurrence.access, emWaitGemm, Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩
                  exact .gemm r rfl rfl
            · intro r' p' h4'
              have h4 : 4 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h4'
                · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
              obtain ⟨hlt, heq⟩ := hB1A r' p' h4
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h6'
              have h6g : 6 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h6'
                · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
              obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
            · intro r' h8'
              have h8g : 8 ≤ g.st r' p0 := by
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h8'
                · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
              obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
              exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' peer hp'
              have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hp'; split_ifs at hp' <;> omega
                · simp only [st', hEq, ↓reduceIte] at hp'; exact hp'
              obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
              refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
              by_cases hEq : peer = r ∧ p0 = p
              · rcases hEq with ⟨rfl, rfl⟩; omega
              · simp only [st', hEq, ↓reduceIte]; exact h8p
            · intro r' p' h14'
              have h14g : 14 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h14'
                · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
              obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
              exact ⟨by simp; omega, hp0, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h16'
              have h16g : 16 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h16'
                · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
              obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
    · -- Stage 3 -> 4: fire `emBarArrive r p` (Barrier 1 atomic add!)
      rw [hs3] at hcm; simp only [CursorMatches, atPC, Option.some.injEq, Cursor.waiting.injEq] at hcm
      rcases hcm with ⟨rfl, rfl, rfl⟩
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          cases hf with
          | update _ _ _ _ =>
            -- Because `g.st r p = 3 < 4`, `hbar1` gives `∀ q, g.st r q < 6`, so `stageArrCount ≤ 1`!
            have hle1 : ∀ q : Fin P, stageArrCount (g.st r q) ≤ 1 := by
              intro q; have := hbar1 r ⟨p, by omega⟩ q; unfold stageArrCount; split_ifs <;> omega
            have hold_lt : (∑ q : Fin P, stageArrCount (g.st r q) * w4AddendVal P q.val) < w4HighBit :=
              sum_arr_lt_highBit hP hPmax (g.st r) hle1 ⟨p, by simp [stageArrCount, hs3]⟩
            let oldVal := ∑ q : Fin P, stageArrCount (g.st r q) * w4AddendVal P q.val
            let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p then 4 else g.st r' p'
            let iB1' : Fin 2 → Fin P → Nat := fun r' p' =>
              if r' = r ∧ p' = p then s.history.length else g.iB1Arr r' p'
            refine ⟨{ g with st := st', iB1Arr := iB1' }, hpend, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro ae hae
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                Occurrence.event?, List.mem_append, List.mem_singleton] at hae
              rcases hae with hae | rfl
              · exact hdir ae hae
              · rfl
            · intro a' ha'; simp only [Function.update_of_ne (ha' r p)]; exact hother a' ha'
            · intro r' p'
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩
                simp only [st', and_self, ↓reduceIte, Function.update_self]
                refine ⟨by omega, oldVal, hold_lt, ?_⟩
                simp [hgrid r', oldVal]
              · have hne : consCta r' p' ≠ consCta r p := fun h => hEq (consCta_inj h)
                simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 4 := by
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st']
              · simp only [st', hEq, ↓reduceIte]; exact hbar1 r' ⟨q, hq'⟩ p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 14 := by
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st']
              · simp only [st', hEq, ↓reduceIte]; exact hbar2 r' ⟨q, hq'⟩ p'
            · intro r'; dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, gridWord])]; exact hgemm r'
            · intro r'; dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [topkDoneCell, gridWord]), htopk r']
              by_cases hEq : r' = r ∧ p0 = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs3]
              · simp [st', hEq]
            · intro r'
              by_cases hr' : r' = r
              · subst hr'
                dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_same, hgrid r', addNatCell_nat]
                have hsum := sum_stageArrCount_update_inc (g.st r') p 4 (by simp [stageArrCount, hs3])
                congr 1
                rw [← hsum]
                apply Finset.sum_congr rfl; intro q _
                by_cases hq : q = p
                · subst hq; simp [st']
                · simp [st', hq]
              · have hne : gridWord r'.val ≠ gridWord r.val := by
                  intro h; simp [gridWord] at h; exact hr' (Fin.ext h)
                dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ hne, hgrid r']
                congr 1
                apply Finset.sum_congr rfl; intro q _
                simp [st', hr']
            · intro r' p' h3
              dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [reduceCell, gridWord])]
              apply hred r' p'
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; omega
              · simp only [st', hEq, ↓reduceIte] at h3; exact h3
            · intro r' p' h17
              dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [outCell, gridWord])]
              apply hout r' p'
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h17
              · simp only [st', hEq, ↓reduceIte] at h17; exact h17
            · intro q hnw
              have hne : q ≠ gridWord r.val := fun heq => hnw (heq ▸ WrittenByNonCoop.gridBar r)
              dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ hne]; exact hframe q hnw
            · intro k' x hx
              by_cases hlt : k' < s.history.length
              · rw [List.getElem?_append_left hlt] at hx
                obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k'' ha => ?_⟩
                · by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h8'
                  · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => ?_) (fun r' p' h17 => ⟨?_, rfl⟩)
                  · by_cases hEq : r' = r ∧ p' = p
                    · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                    · simp only [st', hEq, ↓reduceIte]; exact h3
                  · by_cases hEq : r' = r ∧ p' = p
                    · rcases hEq with ⟨rfl, rfl⟩; exact Or.inr (by simp [iB1', hlt])
                    · simp only [st', iB1', hEq, ↓reduceIte] at h4' ⊢; exact Or.inl ⟨h4', trivial⟩
                  · by_cases hEq : r' = r ∧ p' = p
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte]; exact h17
              · rw [List.getElem?_append_right (by omega)] at hx
                have hk : k' = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                subst hk; simp at hx; subst hx
                refine ⟨fun r' k'' m' ha _ => ?_, fun r' _ _ k'' m' ha _ => ?_, fun q m' k'' ha => ?_⟩
                · simp [Occurrence.access, emBarArrive, Event.accesses] at ha
                  rcases ha with ⟨rfl, _, rfl⟩
                  exact ⟨rfl, .gpu, .release, rfl⟩
                · simp [Occurrence.access, emBarArrive, Event.accesses, gridWord, topkDoneCell] at ha
                · simp [Occurrence.access, emBarArrive, Event.accesses] at ha
                  rcases ha with ⟨rfl, rfl, rfl⟩
                  exact .grid r rfl ⟨p, rfl⟩ (Or.inl rfl)
            · intro r' p' h4'
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩
                simp [iB1']
              · simp only [st', iB1', hEq, ↓reduceIte] at h4' ⊢
                obtain ⟨hlt, heq⟩ := hB1A r' p' h4'
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h6'
              have h6g : 6 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h6'
                · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
              -- Note `r' ≠ r` because `g.st r p = 3 < 4` implies `∀ q, g.st r q < 6`!
              have hrne : r' ≠ r := by
                intro heq; subst heq; have := hbar1 r' ⟨p, by omega⟩ p'; omega
              obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq,
                fun q => by simp [iB1', hrne, hltq q]⟩
            · intro r' h8'
              have h8g : 8 ≤ g.st r' p0 := by
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h8'
                · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
              obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
              exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' peer hp'
              have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hp'; split_ifs at hp' <;> omega
                · simp only [st', hEq, ↓reduceIte] at hp'; exact hp'
              obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
              refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
              by_cases hEq : peer = r ∧ p0 = p
              · rcases hEq with ⟨rfl, rfl⟩; omega
              · simp only [st', hEq, ↓reduceIte]; exact h8p
            · intro r' p' h14'
              have h14g : 14 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h14'
                · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
              obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
              exact ⟨by simp; omega, hp0, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h16'
              have h16g : 16 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h16'
                · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
              obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
    · -- Stage 5 -> 4 (loop) OR 6 (`p = 0`) / 12 (`p > 0`): fire `emBarPoll {} r p` (Barrier 1!)
      rw [hs5] at hcm; obtain ⟨old, hold_lt, hcm⟩ := hcm
      simp only [atPC, Option.some.injEq, Cursor.waiting.injEq] at hcm
      rcases hcm with ⟨rfl, rfl, rfl⟩
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          cases hf with
          | load _ _ _ =>
            let curVal := ∑ q : Fin P, stageArrCount (g.st r q) * w4AddendVal P q.val
            have hcurCell : s.mem.cell (gridWord r.val) = .of .nat curVal := hgrid r
            by_cases hpoll : w4Polling old curVal = Bool.true
            · -- Bit 31 NOT flipped: stays in stage 4 (`bar1Poll old`)!
              let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p then 4 else g.st r' p'
              refine ⟨{ g with st := st' }, hpend, ?_, ?_, ?_, ?_, ?_, hgemm, ?_, ?_, ?_, ?_, hframe,
                ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro ae hae
                simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                  Occurrence.event?, List.mem_append, List.mem_singleton] at hae
                rcases hae with hae | rfl
                · exact hdir ae hae
                · rfl
              · intro a' ha'; simp only [Function.update_of_ne (ha' r p)]; exact hother a' ha'
              · intro r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩
                  simp only [st', and_self, ↓reduceIte, Function.update_self]
                  refine ⟨by omega, old, hold_lt, ?_⟩
                  simp [hcurCell, hpoll]
                · have hne : consCta r' p' ≠ consCta r p := fun h => hEq (consCta_inj h)
                  simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
              · intro r' ⟨q, hq⟩ p'
                have hq' : g.st r' q < 4 := by
                  by_cases hEq : r' = r ∧ q = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                  · simp only [st', hEq, ↓reduceIte] at hq; exact hq
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                · simp only [st', hEq, ↓reduceIte]; exact hbar1 r' ⟨q, hq'⟩ p'
              · intro r' ⟨q, hq⟩ p'
                have hq' : g.st r' q < 14 := by
                  by_cases hEq : r' = r ∧ q = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at hq; exact hq
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                · simp only [st', hEq, ↓reduceIte]; exact hbar2 r' ⟨q, hq'⟩ p'
              · intro r'; rw [htopk r']
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs5]
                · simp [st', hEq]
              · intro r'; rw [hgrid r']; congr 1
                apply Finset.sum_congr rfl; intro q _
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs5, stageArrCount]
                · simp [st', hEq]
              · intro r' p' h3; apply hred r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h3; exact h3
              · intro r' p' h17; apply hout r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h17
                · simp only [st', hEq, ↓reduceIte] at h17; exact h17
              · intro k' x hx
                by_cases hlt : k' < s.history.length
                · rw [List.getElem?_append_left hlt] at hx
                  obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                  refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k'' ha => ?_⟩
                  · by_cases hEq : r' = r ∧ p0 = p
                    · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h8'
                    · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                  · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ⟨?_, rfl⟩)
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
                      · simp only [st', hEq, ↓reduceIte]; exact h3
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; omega
                      · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; omega
                      · simp only [st', hEq, ↓reduceIte]; exact h17
                · rw [List.getElem?_append_right (by omega)] at hx
                  have hk : k' = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                  subst hk; simp at hx; subst hx
                  refine ⟨fun r' k'' m' ha hw => ?_, fun r' _ _ k'' m' ha hw => ?_, fun q m' k'' ha => ?_⟩
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩
                    exact .grid r rfl ⟨p, rfl⟩ (Or.inr rfl)
              · intro r' p' h4'
                have h4 : 4 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                obtain ⟨hlt, heq⟩ := hB1A r' p' h4
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' p' h6'
                have h6g : 6 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h6'
                  · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
                obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
              · intro r' h8'
                have h8g : 8 ≤ g.st r' p0 := by
                  by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h8'
                  · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
                exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' peer hp'
                have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                  by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hp'; split_ifs at hp' <;> omega
                  · simp only [st', hEq, ↓reduceIte] at hp'; exact hp'
                obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
                refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
                by_cases hEq : peer = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte]; exact h8p
              · intro r' p' h14'
                have h14g : 14 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h14'
                  · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
                obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
                exact ⟨by simp; omega, hp0, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' p' h16'
                have h16g : 16 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h16'
                  · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
                obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
            · -- Bit 31 FLIPPED (`w4Polling old curVal = false`): ALL CTAs on rank `r` have arrived at Barrier 1!
              have hpollF : w4Polling old curVal = Bool.false := Bool.eq_false_iff.mpr hpoll
              have hall4 : ∀ q : Fin P, 4 ≤ g.st r q := by
                intro q
                by_contra hlt; push Not at hlt
                have hle1 : ∀ q' : Fin P, stageArrCount (g.st r q') ≤ 1 := by
                  intro q'; have := hbar1 r ⟨q, hlt⟩ q'; unfold stageArrCount; split_ifs <;> omega
                have hcur_lt : curVal < w4HighBit :=
                  sum_arr_lt_highBit hP hPmax (g.st r) hle1 ⟨q, by unfold stageArrCount; simp [hlt]⟩
                have := w4Polling_barrier1_partial hold_lt hcur_lt
                rw [hpollF] at this; cases this
              let newSt := if p.val = 0 then 6 else 12
              let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p then newSt else g.st r' p'
              let jB1' : Fin 2 → Fin P → Nat := fun r' p' =>
                if r' = r ∧ p' = p then s.history.length else g.jB1Exit r' p'
              refine ⟨{ g with st := st', jB1Exit := jB1' }, hpend, ?_, ?_, ?_, ?_, ?_, hgemm, ?_, ?_, ?_, ?_, hframe,
                ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro ae hae
                simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                  Occurrence.event?, List.mem_append, List.mem_singleton] at hae
                rcases hae with hae | rfl
                · exact hdir ae hae
                · rfl
              · intro a' ha'; simp only [Function.update_of_ne (ha' r p)]; exact hother a' ha'
              · intro r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩
                  simp only [st', and_self, ↓reduceIte, Function.update_self]
                  by_cases hpz : p'.val = 0
                  · refine ⟨by simp [newSt, hpz], ?_⟩
                    simp [newSt, hpz, CursorMatches, hcurCell, hpollF]
                  · refine ⟨by simp [newSt, hpz], ?_⟩
                    simp [newSt, hpz, CursorMatches, hcurCell, hpollF]
                · have hne : consCta r' p' ≠ consCta r p := fun h => hEq (consCta_inj h)
                  simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
              · intro r' ⟨q, hq⟩ p'
                by_cases hr' : r' = r
                · subst hr'
                  have hq' : 4 ≤ st' r' q := by
                    by_cases hqp : q = p
                    · subst hqp; simp [st', newSt]; split_ifs <;> omega
                    · simp only [st', hqp, and_false, ↓reduceIte]; exact hall4 q
                  dsimp only at hq; omega
                · simp only [st', hr', false_and, ↓reduceIte] at hq ⊢
                  exact hbar1 r' ⟨q, hq⟩ p'
              · intro r' ⟨q, hq⟩ p'
                have hq' : g.st r' q < 14 := by
                  by_cases hEq : r' = r ∧ q = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at hq; exact hq
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st', newSt]; split_ifs <;> omega
                · simp only [st', hEq, ↓reduceIte]; exact hbar2 r' ⟨q, hq'⟩ p'
              · intro r'; rw [htopk r']
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st', newSt, hs5, p0]
                · simp [st', hEq]
              · intro r'; rw [hgrid r']; congr 1
                apply Finset.sum_congr rfl; intro q _
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩
                  simp only [st', and_self, ↓reduceIte, newSt, hs5]
                  split_ifs <;> rfl
                · simp [st', hEq]
              · intro r' p' h3; apply hred r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h3; exact h3
              · intro r' p' h17; apply hout r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st', newSt] at h17; split_ifs at h17 <;> omega
                · simp only [st', hEq, ↓reduceIte] at h17; exact h17
              · intro k' x hx
                by_cases hlt : k' < s.history.length
                · rw [List.getElem?_append_left hlt] at hx
                  obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                  refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k'' ha => ?_⟩
                  · by_cases hEq : r' = r ∧ p0 = p
                    · rcases hEq with ⟨rfl, rfl⟩; simp [st', newSt, p0] at h8'
                    · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                  · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ⟨?_, rfl⟩)
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, newSt]; split_ifs <;> omega
                      · simp only [st', hEq, ↓reduceIte]; exact h3
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; omega
                      · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; omega
                      · simp only [st', hEq, ↓reduceIte]; exact h17
                · rw [List.getElem?_append_right (by omega)] at hx
                  have hk : k' = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                  subst hk; simp at hx; subst hx
                  refine ⟨fun r' k'' m' ha hw => ?_, fun r' _ _ k'' m' ha hw => ?_, fun q m' k'' ha => ?_⟩
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩
                    exact .grid r rfl ⟨p, rfl⟩ (Or.inr rfl)
              · intro r' p' h4'
                have h4 : 4 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                obtain ⟨hlt, heq⟩ := hB1A r' p' h4
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' p' h6'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩
                  simp only [jB1', and_self, ↓reduceIte]
                  refine ⟨by simp, by simp, fun q => (hB1A r' q (hall4 q)).1⟩
                · simp only [st', jB1', hEq, ↓reduceIte] at h6' ⊢
                  obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6'
                  exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
              · intro r' h8'
                have h8g : 8 ≤ g.st r' p0 := by
                  by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st', newSt, p0] at h8'
                  · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                have hne : ¬ (r' = r ∧ p0 = p) := by rintro ⟨rfl, rfl⟩; omega
                obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
                exact ⟨by simp; omega, by simp [jB1', hne, hlt2], by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' peer hp'
                have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                  by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st', newSt, p0] at hp'; split_ifs at hp' <;> omega
                  · simp only [st', hEq, ↓reduceIte] at hp'; exact hp'
                obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
                refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
                by_cases hEq : peer = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte]; exact h8p
              · intro r' p' h14'
                have h14g : 14 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st', newSt] at h14'; split_ifs at h14' <;> omega
                  · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
                obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
                exact ⟨by simp; omega, hp0, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' p' h16'
                have h16g : 16 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st', newSt] at h16'; split_ifs at h16' <;> omega
                  · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
                obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
    · -- Stage 7 -> 8: fire `emPubTopk r p` (`p = p0`, writes `topkDoneCell r := 1`)
      rw [hs7] at hcm; obtain ⟨hp0_val, hcm⟩ := hcm
      have hp_eq : p = p0 := Fin.ext hp0_val
      subst hp_eq
      simp only [atPC, Option.some.injEq, Cursor.waiting.injEq] at hcm
      rcases hcm with ⟨rfl, rfl, rfl⟩
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          cases hf with
          | store _ _ _ _ =>
            let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p0 then 8 else g.st r' p'
            let iPub' : Fin 2 → Nat := fun r' => if r' = r then s.history.length else g.iPub r'
            refine ⟨{ g with st := st', iPub := iPub' }, hpend, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro ae hae
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                Occurrence.event?, List.mem_append, List.mem_singleton] at hae
              rcases hae with hae | rfl
              · exact hdir ae hae
              · rfl
            · intro a' ha'; simp only [Function.update_of_ne (ha' r p0)]; exact hother a' ha'
            · intro r' p'
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', CursorMatches, p0]
              · have hne : consCta r' p' ≠ consCta r p0 := fun h => hEq (consCta_inj h)
                simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 4 := by
                by_cases hEq : r' = r ∧ q = p0
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              have hrne : r' ≠ r := by intro heq; subst heq; have := hbar1 r' ⟨q, hq'⟩ p0; omega
              simp only [st', hrne, false_and, ↓reduceIte]; exact hbar1 r' ⟨q, hq'⟩ p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 14 := by
                by_cases hEq : r' = r ∧ q = p0
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st']
              · simp only [st', hEq, ↓reduceIte]; exact hbar2 r' ⟨q, hq'⟩ p'
            · intro r'; dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]; exact hgemm r'
            · intro r'
              by_cases hr' : r' = r
              · subst hr'; dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_same]; simp [st']
              · have hne : topkDoneCell r'.val ≠ topkDoneCell r.val := by
                  intro h; simp [topkDoneCell] at h; exact hr' (Fin.ext h)
                dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ hne, htopk r']; simp [st', hr']
            · intro r'; dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [gridWord, topkDoneCell]), hgrid r']
              congr 1
              apply Finset.sum_congr rfl; intro q _
              by_cases hEq : r' = r ∧ q = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs7, stageArrCount]
              · simp [st', hEq]
            · intro r' p' h3
              dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [reduceCell, topkDoneCell])]
              apply hred r' p'
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; omega
              · simp only [st', hEq, ↓reduceIte] at h3; exact h3
            · intro r' p' h17
              dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [outCell, topkDoneCell])]
              apply hout r' p'
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h17
              · simp only [st', hEq, ↓reduceIte] at h17; exact h17
            · intro q hnw
              have hne : q ≠ topkDoneCell r.val := fun heq => hnw (heq ▸ WrittenByNonCoop.topkDone r)
              dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ hne]; exact hframe q hnw
            · intro k' x hx
              by_cases hlt : k' < s.history.length
              · rw [List.getElem?_append_left hlt] at hx
                obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                refine ⟨he1, fun r' h8' hlt' => ?_, fun q m' k'' ha => ?_⟩
                · by_cases hr' : r' = r
                  · subst hr'; simp only [iPub', ↓reduceIte] at hlt'; omega
                  · simp only [st', iPub', hr', false_and, ↓reduceIte] at h8' hlt'
                    exact he2 r' h8' hlt'
                · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ⟨?_, rfl⟩)
                  · by_cases hEq : r' = r ∧ p' = p0
                    · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                    · simp only [st', hEq, ↓reduceIte]; exact h3
                  · by_cases hEq : r' = r ∧ p' = p0
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                  · by_cases hEq : r' = r ∧ p' = p0
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte]; exact h17
              · rw [List.getElem?_append_right (by omega)] at hx
                have hk : k' = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                subst hk; simp at hx; subst hx
                refine ⟨fun r' k'' m' ha _ => ?_, fun r' _ hlt' k'' m' ha _ => ?_, fun q m' k'' ha => ?_⟩
                · simp [Occurrence.access, emPubTopk, Event.accesses, gridWord, topkDoneCell] at ha
                · simp [Occurrence.access, emPubTopk, Event.accesses] at ha
                  rcases ha with ⟨rfl, heq, rfl⟩
                  have hreq : r' = r := Fin.ext (by simp [topkDoneCell] at heq; exact heq)
                  subst hreq; simp only [iPub', ↓reduceIte] at hlt'; omega
                · simp [Occurrence.access, emPubTopk, Event.accesses] at ha
                  rcases ha with ⟨rfl, rfl, rfl⟩
                  exact .topk r rfl (Or.inl rfl)
            · intro r' p' h4'
              have h4 : 4 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
              obtain ⟨hlt, heq⟩ := hB1A r' p' h4
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h6'
              have h6g : 6 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
              obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
            · intro r' h8'
              by_cases hr' : r' = r
              · subst hr'
                simp only [iPub', ↓reduceIte]
                obtain ⟨hlt, _, _⟩ := hB1E r' p0 (by omega)
                exact ⟨by simp, hlt, by simp⟩
              · simp only [st', iPub', hr', false_and, ↓reduceIte] at h8' ⊢
                obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8'
                exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' peer hp'
              have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                by_cases hr' : r' = r
                · subst hr'; simp [st'] at hp'; split_ifs at hp' <;> omega
                · simp only [st', hr', false_and, ↓reduceIte] at hp'; exact hp'
              obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
              have hne : peer ≠ r := by intro heq; subst heq; omega
              refine ⟨?_, by simp; omega, by simp [iPub', hne, hlt2], by rw [List.getElem?_append_left hlt]; exact heq⟩
              simp [st', hne, h8p]
            · intro r' p' h14'
              have h14g : 14 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h14'
                · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
              obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
              exact ⟨by simp; omega, hp0, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h16'
              have h16g : 16 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h16'
                · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
              obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
    · -- Stage 9 -> 10: fire `emPollTopk r 0 p` (`p = p0`, observes `topkDoneCell 0 = 1`)
      rw [hs9] at hcm; obtain ⟨hp0_val, hcm⟩ := hcm
      have hp_eq : p = p0 := Fin.ext hp0_val; subst hp_eq
      simp only [atPC, Option.some.injEq, Cursor.waiting.injEq] at hcm
      rcases hcm with ⟨rfl, rfl, rfl⟩
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          cases hf with
          | wait _ _ _ _ _ old hread hena =>
            have h8_0 : 8 ≤ g.st 0 p0 := by
              simp only [Machine.count?, htopk 0] at hread
              split_ifs at hread with h8
              · exact h8
              · simp [MemCell.readAs, MemCell.of] at hread; subst hread; cases hena
            let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p0 then 10 else g.st r' p'
            let jPoll' : Fin 2 → Fin 2 → Nat := fun r' peer =>
              if r' = r ∧ peer = 0 then s.history.length else g.jPoll r' peer
            refine ⟨{ g with st := st', jPoll := jPoll' }, hpend, ?_, ?_, ?_, ?_, ?_, hgemm, ?_, ?_, ?_, ?_, hframe,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro ae hae
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                Occurrence.event?, List.mem_append, List.mem_singleton] at hae
              rcases hae with hae | rfl
              · exact hdir ae hae
              · rfl
            · intro a' ha'; simp only [Function.update_of_ne (ha' r p0)]; exact hother a' ha'
            · intro r' p'
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', CursorMatches, p0]
              · have hne : consCta r' p' ≠ consCta r p0 := fun h => hEq (consCta_inj h)
                simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 4 := by
                by_cases hEq : r' = r ∧ q = p0
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              have hrne : r' ≠ r := by intro heq; subst heq; have := hbar1 r' ⟨q, hq'⟩ p0; omega
              simp only [st', hrne, false_and, ↓reduceIte]; exact hbar1 r' ⟨q, hq'⟩ p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 14 := by
                by_cases hEq : r' = r ∧ q = p0
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st']
              · simp only [st', hEq, ↓reduceIte]; exact hbar2 r' ⟨q, hq'⟩ p'
            · intro r'; rw [htopk r']
              by_cases hr' : r' = r
              · subst hr'; simp [st', hs9]
              · simp [st', hr']
            · intro r'; rw [hgrid r']; congr 1
              apply Finset.sum_congr rfl; intro q _
              by_cases hEq : r' = r ∧ q = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs9, stageArrCount]
              · simp [st', hEq]
            · intro r' p' h3; apply hred r' p'
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; omega
              · simp only [st', hEq, ↓reduceIte] at h3; exact h3
            · intro r' p' h17; apply hout r' p'
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h17
              · simp only [st', hEq, ↓reduceIte] at h17; exact h17
            · intro k' x hx
              by_cases hlt : k' < s.history.length
              · rw [List.getElem?_append_left hlt] at hx
                obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k'' ha => ?_⟩
                · by_cases hr' : r' = r
                  · subst hr'; omega
                  · simp only [st', hr', false_and, ↓reduceIte] at h8'; exact h8'
                · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ⟨?_, rfl⟩)
                  · by_cases hEq : r' = r ∧ p' = p0
                    · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                    · simp only [st', hEq, ↓reduceIte]; exact h3
                  · by_cases hEq : r' = r ∧ p' = p0
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                  · by_cases hEq : r' = r ∧ p' = p0
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte]; exact h17
              · rw [List.getElem?_append_right (by omega)] at hx
                have hk : k' = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                subst hk; simp at hx; subst hx
                refine ⟨fun r' k'' m' ha hw => ?_, fun r' _ _ k'' m' ha hw => ?_, fun q m' k'' ha => ?_⟩
                · simp [Occurrence.access, emPollTopk, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                · simp [Occurrence.access, emPollTopk, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                · simp [Occurrence.access, emPollTopk, Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩
                  exact .topk 0 rfl (Or.inr rfl)
            · intro r' p' h4'
              have h4 : 4 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
              obtain ⟨hlt, heq⟩ := hB1A r' p' h4
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h6'
              have h6g : 6 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
              obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
            · intro r' h8'
              have h8g : 8 ≤ g.st r' p0 := by
                by_cases hr' : r' = r
                · subst hr'; omega
                · simp only [st', hr', false_and, ↓reduceIte] at h8'; exact h8'
              obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
              exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' peer hp'
              by_cases hEq : r' = r ∧ peer = 0
              · rcases hEq with ⟨rfl, rfl⟩
                simp only [jPoll', and_self, ↓reduceIte]
                obtain ⟨hlt, _, _⟩ := hPub 0 h8_0
                refine ⟨?_, by simp, hlt, by simp⟩
                by_cases h0 : (0 : Fin 2) = r'
                · subst h0; simp [st']
                · simp [st', h0, h8_0]
              · have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                  by_cases hr' : r' = r
                  · subst hr'
                    have hne0 : peer ≠ 0 := fun hp0 => hEq ⟨rfl, hp0⟩
                    have hne0' : peer.val ≠ 0 := fun hv => hne0 (Fin.ext hv)
                    simp only [st', and_self, ↓reduceIte, hne0'] at hp'; omega
                  · simp only [st', hr', false_and, ↓reduceIte] at hp'; exact hp'
                obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
                dsimp only; simp only [jPoll', hEq, ↓reduceIte]
                refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
                by_cases hr' : peer = r
                · subst hr'; simp [st']
                · simp [st', hr', h8p]
            · intro r' p' h14'
              have h14g : 14 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h14'
                · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
              have hne : ¬ (r' = r ∧ p' = p0) := by rintro ⟨rfl, rfl⟩; omega
              obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
              refine ⟨by simp; omega, fun hpeq peer => ?_, by rw [List.getElem?_append_left hlt]; exact heq⟩
              subst hpeq
              have hrne : r' ≠ r := fun hr => hne ⟨hr, rfl⟩
              simp [jPoll', hrne, hp0 rfl peer]
            · intro r' p' h16'
              have h16g : 16 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h16'
                · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
              obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
    · -- Stage 11 -> 12: fire `emPollTopk r 1 p` (`p = p0`, observes `topkDoneCell 1 = 1`)
      rw [hs11] at hcm; obtain ⟨hp0_val, hcm⟩ := hcm
      have hp_eq : p = p0 := Fin.ext hp0_val; subst hp_eq
      simp only [atPC, Option.some.injEq, Cursor.waiting.injEq] at hcm
      rcases hcm with ⟨rfl, rfl, rfl⟩
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          cases hf with
          | wait _ _ _ _ _ old hread hena =>
            have h8_1 : 8 ≤ g.st 1 p0 := by
              simp only [Machine.count?, htopk 1] at hread
              split_ifs at hread with h8
              · exact h8
              · simp [MemCell.readAs, MemCell.of] at hread; subst hread; cases hena
            let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p0 then 12 else g.st r' p'
            let jPoll' : Fin 2 → Fin 2 → Nat := fun r' peer =>
              if r' = r ∧ peer = 1 then s.history.length else g.jPoll r' peer
            refine ⟨{ g with st := st', jPoll := jPoll' }, hpend, ?_, ?_, ?_, ?_, ?_, hgemm, ?_, ?_, ?_, ?_, hframe,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro ae hae
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                Occurrence.event?, List.mem_append, List.mem_singleton] at hae
              rcases hae with hae | rfl
              · exact hdir ae hae
              · rfl
            · intro a' ha'; simp only [Function.update_of_ne (ha' r p0)]; exact hother a' ha'
            · intro r' p'
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', CursorMatches]
              · have hne : consCta r' p' ≠ consCta r p0 := fun h => hEq (consCta_inj h)
                simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 4 := by
                by_cases hEq : r' = r ∧ q = p0
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              have hrne : r' ≠ r := by intro heq; subst heq; have := hbar1 r' ⟨q, hq'⟩ p0; omega
              simp only [st', hrne, false_and, ↓reduceIte]; exact hbar1 r' ⟨q, hq'⟩ p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 14 := by
                by_cases hEq : r' = r ∧ q = p0
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st']
              · simp only [st', hEq, ↓reduceIte]; exact hbar2 r' ⟨q, hq'⟩ p'
            · intro r'; rw [htopk r']
              by_cases hr' : r' = r
              · subst hr'; simp [st', hs11]
              · simp [st', hr']
            · intro r'; rw [hgrid r']; congr 1
              apply Finset.sum_congr rfl; intro q _
              by_cases hEq : r' = r ∧ q = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs11, stageArrCount]
              · simp [st', hEq]
            · intro r' p' h3; apply hred r' p'
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; omega
              · simp only [st', hEq, ↓reduceIte] at h3; exact h3
            · intro r' p' h17; apply hout r' p'
              by_cases hEq : r' = r ∧ p' = p0
              · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h17
              · simp only [st', hEq, ↓reduceIte] at h17; exact h17
            · intro k' x hx
              by_cases hlt : k' < s.history.length
              · rw [List.getElem?_append_left hlt] at hx
                obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k'' ha => ?_⟩
                · by_cases hr' : r' = r
                  · subst hr'; omega
                  · simp only [st', hr', false_and, ↓reduceIte] at h8'; exact h8'
                · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ⟨?_, rfl⟩)
                  · by_cases hEq : r' = r ∧ p' = p0
                    · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                    · simp only [st', hEq, ↓reduceIte]; exact h3
                  · by_cases hEq : r' = r ∧ p' = p0
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                  · by_cases hEq : r' = r ∧ p' = p0
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte]; exact h17
              · rw [List.getElem?_append_right (by omega)] at hx
                have hk : k' = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                subst hk; simp at hx; subst hx
                refine ⟨fun r' k'' m' ha hw => ?_, fun r' _ _ k'' m' ha hw => ?_, fun q m' k'' ha => ?_⟩
                · simp [Occurrence.access, emPollTopk, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                · simp [Occurrence.access, emPollTopk, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                · simp [Occurrence.access, emPollTopk, Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩
                  exact .topk 1 rfl (Or.inr rfl)
            · intro r' p' h4'
              have h4 : 4 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
              obtain ⟨hlt, heq⟩ := hB1A r' p' h4
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h6'
              have h6g : 6 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
              obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
            · intro r' h8'
              have h8g : 8 ≤ g.st r' p0 := by
                by_cases hr' : r' = r
                · subst hr'; omega
                · simp only [st', hr', false_and, ↓reduceIte] at h8'; exact h8'
              obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
              exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' peer hp'
              by_cases hEq : r' = r ∧ peer = 1
              · rcases hEq with ⟨rfl, rfl⟩
                simp only [jPoll', and_self, ↓reduceIte]
                obtain ⟨hlt, _, _⟩ := hPub 1 h8_1
                refine ⟨?_, by simp, hlt, by simp⟩
                by_cases h1 : (1 : Fin 2) = r'
                · subst h1; simp [st']
                · simp [st', h1, h8_1]
              · have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                  by_cases hr' : r' = r
                  · subst hr'
                    have hne1 : peer ≠ 1 := fun hp1 => hEq ⟨rfl, hp1⟩
                    have hp0' : peer.val = 0 := by omega
                    simp only [hp0', ↓reduceIte]; omega
                  · simp only [st', hr', false_and, ↓reduceIte] at hp'; exact hp'
                obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
                dsimp only; simp only [jPoll', hEq, ↓reduceIte]
                refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
                by_cases hr' : peer = r
                · subst hr'; simp [st']
                · simp [st', hr', h8p]
            · intro r' p' h14'
              have h14g : 14 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h14'
                · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
              have hne : ¬ (r' = r ∧ p' = p0) := by rintro ⟨rfl, rfl⟩; omega
              obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
              refine ⟨by simp; omega, fun hpeq peer => ?_, by rw [List.getElem?_append_left hlt]; exact heq⟩
              subst hpeq
              have hrne : r' ≠ r := fun hr => hne ⟨hr, rfl⟩
              simp [jPoll', hrne, hp0 rfl peer]
            · intro r' p' h16'
              have h16g : 16 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p0
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h16'
                · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
              obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
    · -- Stage 13 -> 14: fire `emBarArrive r p` (Barrier 2 atomic add!)
      rw [hs13] at hcm; simp only [CursorMatches, atPC, Option.some.injEq, Cursor.waiting.injEq] at hcm
      rcases hcm with ⟨rfl, rfl, rfl⟩
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          cases hf with
          | update _ _ _ _ =>
            -- Since `g.st r p = 13 ≥ 6`, `hbar1` gives `∀ q, 4 ≤ g.st r q`, so `stageArrCount ≥ 1`!
            have hge1 : ∀ q : Fin P, 1 ≤ stageArrCount (g.st r q) := by
              intro q
              have h4 : 4 ≤ g.st r q := by
                by_contra hlt; push Not at hlt; have := hbar1 r ⟨q, hlt⟩ p; omega
              unfold stageArrCount; split_ifs <;> omega
            have hle2 : ∀ q : Fin P, stageArrCount (g.st r q) ≤ 2 := by
              intro q; unfold stageArrCount; split_ifs <;> omega
            let oldVal := ∑ q : Fin P, stageArrCount (g.st r q) * w4AddendVal P q.val
            have hold_lo : w4HighBit ≤ oldVal := sum_arr_ge_highBit hP hPmax (g.st r) hge1
            have hold_hi : oldVal < 2 * w4HighBit :=
              sum_arr_lt_two_highBit hP hPmax (g.st r) hle2 ⟨p, by simp [stageArrCount, hs13]⟩
            let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p then 14 else g.st r' p'
            let iB2' : Fin 2 → Fin P → Nat := fun r' p' =>
              if r' = r ∧ p' = p then s.history.length else g.iB2Arr r' p'
            refine ⟨{ g with st := st', iB2Arr := iB2' }, hpend, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro ae hae
              simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                Occurrence.event?, List.mem_append, List.mem_singleton] at hae
              rcases hae with hae | rfl
              · exact hdir ae hae
              · rfl
            · intro a' ha'; simp only [Function.update_of_ne (ha' r p)]; exact hother a' ha'
            · intro r' p'
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩
                simp only [st', and_self, ↓reduceIte, Function.update_self]
                refine ⟨by omega, oldVal, hold_lo, hold_hi, ?_⟩
                simp [hgrid r', oldVal]
              · have hne : consCta r' p' ≠ consCta r p := fun h => hEq (consCta_inj h)
                simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 4 := by
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              have hrne : r' ≠ r := by intro heq; subst heq; have := hbar1 r' ⟨q, hq'⟩ p; omega
              simp only [st', hrne, false_and, ↓reduceIte]; exact hbar1 r' ⟨q, hq'⟩ p'
            · intro r' ⟨q, hq⟩ p'
              have hq' : g.st r' q < 14 := by
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                · simp only [st', hEq, ↓reduceIte] at hq; exact hq
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st']
              · simp only [st', hEq, ↓reduceIte]; exact hbar2 r' ⟨q, hq'⟩ p'
            · intro r'; dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, gridWord])]; exact hgemm r'
            · intro r'; dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [topkDoneCell, gridWord]), htopk r']
              by_cases hEq : r' = r ∧ p0 = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs13]
              · simp [st', hEq]
            · intro r'
              by_cases hr' : r' = r
              · subst hr'
                dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_same, hgrid r', addNatCell_nat]
                have hsum := sum_stageArrCount_update_inc (g.st r') p 14 (by simp [stageArrCount, hs13])
                congr 1; rw [← hsum]
                apply Finset.sum_congr rfl; intro q _
                by_cases hq : q = p
                · subst hq; simp [st']
                · simp [st', hq]
              · have hne : gridWord r'.val ≠ gridWord r.val := by
                  intro h; simp [gridWord] at h; exact hr' (Fin.ext h)
                dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ hne, hgrid r']
                congr 1
                apply Finset.sum_congr rfl; intro q _
                simp [st', hr']
            · intro r' p' h3
              dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [reduceCell, gridWord])]
              apply hred r' p'
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; omega
              · simp only [st', hEq, ↓reduceIte] at h3; exact h3
            · intro r' p' h17
              dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ (by simp [outCell, gridWord])]
              apply hout r' p'
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h17
              · simp only [st', hEq, ↓reduceIte] at h17; exact h17
            · intro q hnw
              have hne : q ≠ gridWord r.val := fun heq => hnw (heq ▸ WrittenByNonCoop.gridBar r)
              dsimp only [nonCoopAtomicLaunch, nonCoopLaunch]; rw [w.read_other _ _ _ _ hne]; exact hframe q hnw
            · intro k' x hx
              by_cases hlt : k' < s.history.length
              · rw [List.getElem?_append_left hlt] at hx
                obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k'' ha => ?_⟩
                · by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ⟨?_, rfl⟩)
                  · by_cases hEq : r' = r ∧ p' = p
                    · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                    · simp only [st', hEq, ↓reduceIte]; exact h3
                  · by_cases hEq : r' = r ∧ p' = p
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                  · by_cases hEq : r' = r ∧ p' = p
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte]; exact h17
              · rw [List.getElem?_append_right (by omega)] at hx
                have hk : k' = s.history.length := by
                  have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                subst hk; simp at hx; subst hx
                refine ⟨fun r' k'' m' ha _ => ?_, fun r' _ _ k'' m' ha _ => ?_, fun q m' k'' ha => ?_⟩
                · simp [Occurrence.access, emBarArrive, Event.accesses] at ha
                  rcases ha with ⟨rfl, _, rfl⟩
                  exact ⟨rfl, .gpu, .release, rfl⟩
                · simp [Occurrence.access, emBarArrive, Event.accesses, gridWord, topkDoneCell] at ha
                · simp [Occurrence.access, emBarArrive, Event.accesses] at ha
                  rcases ha with ⟨rfl, rfl, rfl⟩
                  exact .grid r rfl ⟨p, rfl⟩ (Or.inl rfl)
            · intro r' p' h4'
              have h4 : 4 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
              obtain ⟨hlt, heq⟩ := hB1A r' p' h4
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h6'
              have h6g : 6 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
              obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
            · intro r' h8'
              have h8g : 8 ≤ g.st r' p0 := by
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
              obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
              exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' peer hp'
              have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; split_ifs <;> omega
                · simp only [st', hEq, ↓reduceIte] at hp'; exact hp'
              obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
              refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
              by_cases hEq : peer = r ∧ p0 = p
              · rcases hEq with ⟨rfl, rfl⟩; simp [st']
              · simp only [st', hEq, ↓reduceIte]; exact h8p
            · intro r' p' h14'
              by_cases hEq : r' = r ∧ p' = p
              · rcases hEq with ⟨rfl, rfl⟩
                simp only [iB2', and_self, ↓reduceIte]
                refine ⟨by simp, fun hp0 peer => ?_, by simp⟩
                subst hp0
                exact (hPoll r' peer (by split_ifs <;> omega)).2.1
              · simp only [st', iB2', hEq, ↓reduceIte] at h14' ⊢
                obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14'
                exact ⟨by simp; omega, hp0, by rw [List.getElem?_append_left hlt]; exact heq⟩
            · intro r' p' h16'
              have h16g : 16 ≤ g.st r' p' := by
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h16'
                · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
              have hrne : r' ≠ r := by intro heq; subst heq; have := hbar2 r' ⟨p, by omega⟩ p'; omega
              obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
              exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq,
                fun q => by simp [iB2', hrne, hltq q]⟩
    · -- Stage 15 -> 14 (loop) OR 16 (`allreduce`): fire `emBarPoll {} r p` (Barrier 2!)
      rw [hs15] at hcm; obtain ⟨old, ho1, ho2, hcm⟩ := hcm
      simp only [atPC, Option.some.injEq, Cursor.waiting.injEq] at hcm
      rcases hcm with ⟨rfl, rfl, rfl⟩
      cases events with
      | cons _ _ _ hf rest =>
        cases rest with
        | nil =>
          cases hf with
          | load _ _ _ =>
            let curVal := ∑ q : Fin P, stageArrCount (g.st r q) * w4AddendVal P q.val
            have hcurCell : s.mem.cell (gridWord r.val) = .of .nat curVal := hgrid r
            by_cases hpoll : w4Polling old curVal = Bool.true
            · -- Bit 31 NOT flipped: stays in stage 14 (`bar2Poll old`)!
              let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p then 14 else g.st r' p'
              refine ⟨{ g with st := st' }, hpend, ?_, ?_, ?_, ?_, ?_, hgemm, ?_, ?_, ?_, ?_, hframe,
                ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro ae hae
                simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                  Occurrence.event?, List.mem_append, List.mem_singleton] at hae
                rcases hae with hae | rfl
                · exact hdir ae hae
                · rfl
              · intro a' ha'; simp only [Function.update_of_ne (ha' r p)]; exact hother a' ha'
              · intro r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩
                  simp only [st', and_self, ↓reduceIte, Function.update_self]
                  refine ⟨by omega, old, ho1, ho2, ?_⟩
                  simp [hcurCell, hpoll]
                · have hne : consCta r' p' ≠ consCta r p := fun h => hEq (consCta_inj h)
                  simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
              · intro r' ⟨q, hq⟩ p'
                have hq' : g.st r' q < 4 := by
                  by_cases hEq : r' = r ∧ q = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                  · simp only [st', hEq, ↓reduceIte] at hq; exact hq
                have hrne : r' ≠ r := by intro heq; subst heq; have := hbar1 r' ⟨q, hq'⟩ p; omega
                simp only [st', hrne, false_and, ↓reduceIte]; exact hbar1 r' ⟨q, hq'⟩ p'
              · intro r' ⟨q, hq⟩ p'
                have hq' : g.st r' q < 14 := by
                  by_cases hEq : r' = r ∧ q = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                  · simp only [st', hEq, ↓reduceIte] at hq; exact hq
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                · simp only [st', hEq, ↓reduceIte]; exact hbar2 r' ⟨q, hq'⟩ p'
              · intro r'; rw [htopk r']
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs15]
                · simp [st', hEq]
              · intro r'; rw [hgrid r']; congr 1
                apply Finset.sum_congr rfl; intro q _
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs15, stageArrCount]
                · simp [st', hEq]
              · intro r' p' h3; apply hred r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h3; exact h3
              · intro r' p' h17; apply hout r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h17
                · simp only [st', hEq, ↓reduceIte] at h17; exact h17
              · intro k' x hx
                by_cases hlt : k' < s.history.length
                · rw [List.getElem?_append_left hlt] at hx
                  obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                  refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k'' ha => ?_⟩
                  · by_cases hEq : r' = r ∧ p0 = p
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                  · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ⟨?_, rfl⟩)
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
                      · simp only [st', hEq, ↓reduceIte]; exact h3
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; omega
                      · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; omega
                      · simp only [st', hEq, ↓reduceIte]; exact h17
                · rw [List.getElem?_append_right (by omega)] at hx
                  have hk : k' = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                  subst hk; simp at hx; subst hx
                  refine ⟨fun r' k'' m' ha hw => ?_, fun r' _ _ k'' m' ha hw => ?_, fun q m' k'' ha => ?_⟩
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩
                    exact .grid r rfl ⟨p, rfl⟩ (Or.inr rfl)
              · intro r' p' h4'
                have h4 : 4 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                obtain ⟨hlt, heq⟩ := hB1A r' p' h4
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' p' h6'
                have h6g : 6 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
                obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
              · intro r' h8'
                have h8g : 8 ≤ g.st r' p0 := by
                  by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
                exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' peer hp'
                have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                  by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; split_ifs <;> omega
                  · simp only [st', hEq, ↓reduceIte] at hp'; exact hp'
                obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
                refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
                by_cases hEq : peer = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                · simp only [st', hEq, ↓reduceIte]; exact h8p
              · intro r' p' h14'
                have h14g : 14 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
                obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
                exact ⟨by simp; omega, hp0, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' p' h16'
                have h16g : 16 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h16'
                  · simp only [st', hEq, ↓reduceIte] at h16'; exact h16'
                obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16g
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
            · -- Bit 31 FLIPPED (`w4Polling old curVal = false`): ALL CTAs on rank `r` arrived at Barrier 2!
              have hpollF : w4Polling old curVal = Bool.false := Bool.eq_false_iff.mpr hpoll
              have hall4 : ∀ q : Fin P, 4 ≤ g.st r q := by
                intro q; by_contra hlt; push Not at hlt; have := hbar1 r ⟨q, hlt⟩ p; omega
              have hge1 : ∀ q : Fin P, 1 ≤ stageArrCount (g.st r q) := by
                intro q; have := hall4 q; unfold stageArrCount; split_ifs <;> omega
              have hle2 : ∀ q : Fin P, stageArrCount (g.st r q) ≤ 2 := by
                intro q; unfold stageArrCount; split_ifs <;> omega
              have hall14 : ∀ q : Fin P, 14 ≤ g.st r q := by
                intro q
                by_contra hlt; push Not at hlt
                have hlo : w4HighBit ≤ curVal := sum_arr_ge_highBit hP hPmax (g.st r) hge1
                have hhi : curVal < 2 * w4HighBit :=
                  sum_arr_lt_two_highBit hP hPmax (g.st r) hle2
                    ⟨q, by unfold stageArrCount; split_ifs <;> omega⟩
                have := w4Polling_barrier2_partial ho1 ho2 hlo hhi
                rw [hpollF] at this; cases this
              let st' : Fin 2 → Fin P → Nat := fun r' p' => if r' = r ∧ p' = p then 16 else g.st r' p'
              let jB2' : Fin 2 → Fin P → Nat := fun r' p' =>
                if r' = r ∧ p' = p then s.history.length else g.jB2Exit r' p'
              refine ⟨{ g with st := st', jB2Exit := jB2' }, hpend, ?_, ?_, ?_, ?_, ?_, hgemm, ?_, ?_, ?_, ?_, hframe,
                ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro ae hae
                simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
                  Occurrence.event?, List.mem_append, List.mem_singleton] at hae
                rcases hae with hae | rfl
                · exact hdir ae hae
                · rfl
              · intro a' ha'; simp only [Function.update_of_ne (ha' r p)]; exact hother a' ha'
              · intro r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩
                  simp only [st', and_self, ↓reduceIte, Function.update_self]
                  exact ⟨by omega, by simp [CursorMatches, hcurCell, hpollF]⟩
                · have hne : consCta r' p' ≠ consCta r p := fun h => hEq (consCta_inj h)
                  simp only [st', hEq, ↓reduceIte, Function.update_of_ne hne]; exact hcur r' p'
              · intro r' ⟨q, hq⟩ p'
                have hq' : g.st r' q < 4 := by
                  by_cases hEq : r' = r ∧ q = p
                  · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at hq
                  · simp only [st', hEq, ↓reduceIte] at hq; exact hq
                have hrne : r' ≠ r := by intro heq; subst heq; have := hbar1 r' ⟨q, hq'⟩ p; omega
                simp only [st', hrne, false_and, ↓reduceIte]; exact hbar1 r' ⟨q, hq'⟩ p'
              · intro r' ⟨q, hq⟩ p'
                by_cases hr' : r' = r
                · subst hr'
                  have hq' : 14 ≤ st' r' q := by
                    by_cases hqp : q = p
                    · subst hqp; simp [st']
                    · simp only [st', hqp, and_false, ↓reduceIte]; exact hall14 q
                  dsimp only at hq; omega
                · simp only [st', hr', false_and, ↓reduceIte] at hq ⊢
                  exact hbar2 r' ⟨q, hq⟩ p'
              · intro r'; rw [htopk r']
                by_cases hEq : r' = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs15]
                · simp [st', hEq]
              · intro r'; rw [hgrid r']; congr 1
                apply Finset.sum_congr rfl; intro q _
                by_cases hEq : r' = r ∧ q = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st', hs15, stageArrCount]
                · simp [st', hEq]
              · intro r' p' h3; apply hred r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; omega
                · simp only [st', hEq, ↓reduceIte] at h3; exact h3
              · intro r' p' h17; apply hout r' p'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st'] at h17
                · simp only [st', hEq, ↓reduceIte] at h17; exact h17
              · intro k' x hx
                by_cases hlt : k' < s.history.length
                · rw [List.getElem?_append_left hlt] at hx
                  obtain ⟨he1, he2, hacc'⟩ := hhist k' x hx
                  refine ⟨he1, fun r' h8' hlt' => he2 r' ?_ hlt', fun q m' k'' ha => ?_⟩
                  · by_cases hEq : r' = r ∧ p0 = p
                    · rcases hEq with ⟨rfl, rfl⟩; omega
                    · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                  · refine (hacc' q m' k'' ha).mono (fun r' p' h3 => ?_) (fun r' p' h4' => Or.inl ⟨?_, rfl⟩) (fun r' p' h17 => ?_)
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                      · simp only [st', hEq, ↓reduceIte]; exact h3
                    · by_cases hEq : r' = r ∧ p' = p
                      · rcases hEq with ⟨rfl, rfl⟩; omega
                      · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                    · have hne : ¬ (r' = r ∧ p' = p) := by rintro ⟨rfl, rfl⟩; omega
                      simp [st', jB2', hne, h17]
                · rw [List.getElem?_append_right (by omega)] at hx
                  have hk : k' = s.history.length := by
                    have := (List.getElem?_eq_some_iff.mp hx).1; simp at this; omega
                  subst hk; simp at hx; subst hx
                  refine ⟨fun r' k'' m' ha hw => ?_, fun r' _ _ k'' m' ha hw => ?_, fun q m' k'' ha => ?_⟩
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, _⟩; cases hw
                  · simp [Occurrence.access, emBarPoll, Event.accesses] at ha; rcases ha with ⟨rfl, rfl, rfl⟩
                    exact .grid r rfl ⟨p, rfl⟩ (Or.inr rfl)
              · intro r' p' h4'
                have h4 : 4 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h4'; exact h4'
                obtain ⟨hlt, heq⟩ := hB1A r' p' h4
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' p' h6'
                have h6g : 6 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h6'; exact h6'
                obtain ⟨hlt, heq, hltq⟩ := hB1E r' p' h6g
                exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
              · intro r' h8'
                have h8g : 8 ≤ g.st r' p0 := by
                  by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h8'; exact h8'
                obtain ⟨hlt, hlt2, heq⟩ := hPub r' h8g
                exact ⟨by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' peer hp'
                have hpg : (if peer.val = 0 then 10 else 12) ≤ g.st r' p0 := by
                  by_cases hEq : r' = r ∧ p0 = p
                  · rcases hEq with ⟨rfl, rfl⟩; split_ifs <;> omega
                  · simp only [st', hEq, ↓reduceIte] at hp'; exact hp'
                obtain ⟨h8p, hlt, hlt2, heq⟩ := hPoll r' peer hpg
                refine ⟨?_, by simp; omega, hlt2, by rw [List.getElem?_append_left hlt]; exact heq⟩
                by_cases hEq : peer = r ∧ p0 = p
                · rcases hEq with ⟨rfl, rfl⟩; simp [st']
                · simp only [st', hEq, ↓reduceIte]; exact h8p
              · intro r' p' h14'
                have h14g : 14 ≤ g.st r' p' := by
                  by_cases hEq : r' = r ∧ p' = p
                  · rcases hEq with ⟨rfl, rfl⟩; omega
                  · simp only [st', hEq, ↓reduceIte] at h14'; exact h14'
                obtain ⟨hlt, hp0, heq⟩ := hB2A r' p' h14g
                exact ⟨by simp; omega, hp0, by rw [List.getElem?_append_left hlt]; exact heq⟩
              · intro r' p' h16'
                by_cases hEq : r' = r ∧ p' = p
                · rcases hEq with ⟨rfl, rfl⟩
                  simp only [jB2', and_self, ↓reduceIte]
                  exact ⟨by simp, by simp, fun q => (hB2A r' q (hall14 q)).1⟩
                · simp only [st', jB2', hEq, ↓reduceIte] at h16' ⊢
                  obtain ⟨hlt, heq, hltq⟩ := hB2E r' p' h16'
                  exact ⟨by simp; omega, by rw [List.getElem?_append_left hlt]; exact heq, hltq⟩
  | @deliver pre post o b old hout =>
    simp [hpend] at hout

private theorem inv_of_run {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    {inp : NonCoopInputs P} {init : DistState} {w : CellWrites}
    (hinit : ValidNonCoopInit init) {sched : Schedule} {f : Config NonCoopPC}
    (hrun : Run (nonCoopAtomicLaunch P inp w) ((nonCoopAtomicLaunch P inp w).initial init) sched f) :
    ∃ g, NonCoopInv hP inp init w f g := by
  have go : ∀ {s u : Config NonCoopPC} {cs},
      Run (nonCoopAtomicLaunch P inp w) s cs u →
      (∃ g, NonCoopInv hP inp init w s g) →
      ∃ g', NonCoopInv hP inp init w u g' := by
    intro s u cs hr
    induction hr with
    | nil => exact id
    | cons st _ ih => intro ⟨g, hg⟩; exact ih (inv_step hP hPmax hg st)
  exact go hrun ⟨_, inv_initial hP inp init w hinit⟩

/-- **Zero-`CountingEdge` all-schedules `DRF`** for `nonCoopAtomicLaunch` (`1 ≤ P ≤ 2^31`):
uses only same-CTA program order and signed C++20/CUDA release-sequence `ReadsFrom` + `SyncEdge`
(`SyncEdge.hb_of_readsFrom`) on `grid_barrier_ptr` and `topk_done_ptr`. -/
theorem nonCoopAtomic_drf {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    DRF (nonCoopAtomicLaunch P inp w) init := by
  intro sched final hrun hrace
  obtain ⟨g, hinv⟩ := inv_of_run hP hPmax hinit hrun
  dsimp only [NonCoopInv] at hinv
  set p0 : Fin P := ⟨0, hP⟩
  obtain ⟨_, _, _, _, hbar1, hbar2, _, _, _, _, _, _, hhist, hB1A, hB1E, hPub, hPoll, hB2A, hB2E⟩ := hinv
  let L := nonCoopAtomicLaunch P inp w
  obtain ⟨i, j, x, y, q, k, k', m, m', hij, hxi, hyj, hax, hay, hwr, hna, hnohb⟩ := hrace
  have hpo : ∀ {a b : Nat} {ox oy : Occurrence} {ag : Agent},
      a < b → final.history[a]? = some ox → final.history[b]? = some oy →
      ox.program? = some ag → oy.program? = some ag →
      HB L final.history q a b := by
    intro a b ox oy ag hab ha hb hpa hpb
    exact Relation.TransGen.single ⟨ox, oy, ha, hb, hab, Or.inl ⟨ag, hpa, hpb⟩⟩
  have hrfGrid : ∀ {a b : Nat} {r : Fin 2} {p₁ p₂ : Fin P},
      a < b →
      final.history[a]? = some (.issued (consCta r p₁) (emBarArrive r p₁)) →
      final.history[b]? = some (.issued (consCta r p₂) (emBarPoll {} r p₂)) →
      HB L final.history q a b := by
    intro a b r p₁ p₂ hab ha hb
    refine SyncEdge.hb_of_readsFrom (c := .word (gridWord r.val)) (m := .atomic .gpu .release)
      (rel := (consCta r p₁, (emBarArrive r p₁).event))
      (acq := (consCta r p₂, (emBarPoll {} r p₂).event)) ?_
      (by simp [ha, Occurrence.event?, emBarArrive]) (by simp [hb, Occurrence.event?, emBarPoll])
      (by simp [emBarArrive, Event.releaseOf?, AccessKind.writes])
      ⟨hab, fun k'' z _ _ hzk => (hhist k'' z hzk).1 r, id⟩
    exact ⟨.word (gridWord r.val), .atomic .gpu .release, .atomic .gpu .acquire,
      by simp [emBarArrive, Event.releaseOf?, AccessKind.writes],
      by simp [emBarPoll, Event.acquireOf?, AccessKind.reads],
      by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, consCta, Agent.rankOf]⟩
  have hrfTopk : ∀ {a b : Nat} {r₁ r₂ : Fin 2},
      8 ≤ g.st r₁ p0 → a = g.iPub r₁ → a < b →
      final.history[a]? = some (.issued (consCta r₁ p0) (emPubTopk r₁ p0)) →
      final.history[b]? = some (.issued (consCta r₂ p0) (emPollTopk r₂ r₁ p0)) →
      HB L final.history q a b := by
    intro a b r₁ r₂ h8 heqa hab ha hb
    refine SyncEdge.hb_of_readsFrom (c := .word (topkDoneCell r₁.val)) (m := .atomic .sys .release)
      (rel := (consCta r₁ p0, (emPubTopk r₁ p0).event))
      (acq := (consCta r₂ p0, (emPollTopk r₂ r₁ p0).event)) ?_
      (by simp [ha, Occurrence.event?, emPubTopk]) (by simp [hb, Occurrence.event?, emPollTopk])
      (by simp [emPubTopk, Event.releaseOf?, AccessKind.writes])
      ⟨hab, fun k'' z hlt _ hzk => (hhist k'' z hzk).2.1 r₁ h8 (heqa ▸ hlt), id⟩
    exact ⟨.word (topkDoneCell r₁.val), .atomic .sys .release, .atomic .sys .acquire,
      by simp [emPubTopk, Event.releaseOf?, AccessKind.writes],
      by simp [emPollTopk, Event.acquireOf?],
      by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
  -- Classify accesses of `x` and `y` at `q`
  have hxC := (hhist i x hxi).2.2 q m k hax
  have hyC := (hhist j y hyj).2.2 q m' k' hay
  cases hxC with
  | grid rx hqx hox hmx =>
    subst hqx
    cases hyC with
    | grid ry heq hoy hmy =>
      obtain ⟨px, hox⟩ := hox; obtain ⟨py, hoy⟩ := hoy
      have hr : rx = ry := Fin.ext (by simp [gridWord] at heq; exact heq)
      subst hr; apply hna; rw [hox, hoy]
      rcases hmx with rfl | rfl <;> rcases hmy with rfl | rfl <;>
        simp [Mode.AtomicFor, Scope.covers, consCta, Agent.rankOf]
    | topk _ heq _ | gemm _ heq _ | out _ _ heq _ _ _ | reduceW _ _ heq _ _ _ _ _ | reduceR _ _ _ heq _ _ _ _ _ =>
      simp [gridWord, topkDoneCell, gemmDoneCell, outCell, reduceCell] at heq
  | topk rx hqx hmx =>
    subst hqx
    cases hyC with
    | topk ry heq hmy =>
      apply hna
      rcases hmx with rfl | rfl <;> rcases hmy with rfl | rfl <;>
        simp [Mode.AtomicFor, Scope.covers]
    | grid _ heq _ _ | gemm _ heq _ | out _ _ heq _ _ _ | reduceW _ _ heq _ _ _ _ _ | reduceR _ _ _ heq _ _ _ _ _ =>
      simp [gridWord, topkDoneCell, gemmDoneCell, outCell, reduceCell] at heq
  | gemm rx hqx hkx =>
    subst hqx; subst hkx
    cases hyC with
    | gemm _ _ hky => subst hky; simp [AccessKind.writes] at hwr
    | grid _ heq _ _ | topk _ heq _ | out _ _ heq _ _ _ | reduceW _ _ heq _ _ _ _ _ | reduceR _ _ _ heq _ _ _ _ _ =>
      simp [gridWord, topkDoneCell, gemmDoneCell, outCell, reduceCell] at heq
  | out rx px hqx hox hpx hkx =>
    subst hqx; subst hkx
    cases hyC with
    | out ry py heq _ hpy _ =>
      simp [outCell] at heq; rcases heq with ⟨hr, hp⟩
      have hr' : rx = ry := Fin.ext hr; have hp' : px = py := Fin.ext hp
      subst hr'; subst hp'; exact hnohb (hpo hij hxi hyj hpx hpy)
    | grid _ heq _ _ | topk _ heq _ | gemm _ heq _ | reduceW _ _ heq _ _ _ _ _ | reduceR _ _ _ heq _ _ _ _ _ =>
      simp [gridWord, topkDoneCell, gemmDoneCell, outCell, reduceCell] at heq
  | reduceW rx px hqx hkx hox hpx h3x h4x =>
    subst hqx; subst hkx
    cases hyC with
    | reduceW ry py heq _ _ hpy _ _ =>
      simp [reduceCell] at heq; rcases heq with ⟨hr, hp⟩
      have hr' : rx = ry := Fin.ext hr; have hp' : px = py := Fin.ext hp
      subst hr'; subst hp'; exact hnohb (hpo hij hxi hyj hpx hpy)
    | reduceR r1y r2y py heq hky _ hpy h17y hjB2y =>
      subst hky
      simp [reduceCell] at heq; rcases heq with ⟨hr, hp⟩
      have hr' : rx = r1y := Fin.ext hr; have hp' : px = py := Fin.ext hp
      subst hr'; subst hp'
      have hall_r2_14 : ∀ q' : Fin P, 14 ≤ g.st r2y q' := by
        intro q'; by_contra hlt; push Not at hlt; have := hbar2 r2y ⟨q', hlt⟩ px; omega
      have h14_r2_p0 : 14 ≤ g.st r2y p0 := hall_r2_14 p0
      have hpoll_r2_rx := hPoll r2y rx (by split_ifs <;> omega)
      have h8_rx_p0 : 8 ≤ g.st rx p0 := hpoll_r2_rx.1
      have hall_rx_4 : ∀ q' : Fin P, 4 ≤ g.st rx q' := by
        intro q'; by_contra hlt; push Not at hlt; have := hbar1 rx ⟨q', hlt⟩ p0; omega
      have h4_rx_px : 4 ≤ g.st rx px := hall_rx_4 px
      have hi_lt_b1 : i < g.iB1Arr rx px := h4x h4_rx_px
      obtain ⟨_, hb1a_at⟩ := hB1A rx px h4_rx_px
      obtain ⟨_, hb1e_at, hb1_lt⟩ := hB1E rx p0 (by omega)
      obtain ⟨_, hb1e_lt_pub, hpub_at⟩ := hPub rx h8_rx_p0
      obtain ⟨_, _, hpub_lt_poll, hpoll_at⟩ := hpoll_r2_rx
      obtain ⟨_, hpoll_lt_b2a, hb2a_at⟩ := hB2A r2y p0 h14_r2_p0
      obtain ⟨_, hb2e_at, hb2_lt⟩ := hB2E r2y px (by omega)
      have h1 : HB L final.history (reduceCell rx.val px.val) i (g.iB1Arr rx px) :=
        hpo hi_lt_b1 hxi hb1a_at hpx rfl
      have h2 : HB L final.history (reduceCell rx.val px.val) (g.iB1Arr rx px) (g.jB1Exit rx p0) :=
        hrfGrid (hb1_lt px) hb1a_at hb1e_at
      have h3 : HB L final.history (reduceCell rx.val px.val) (g.jB1Exit rx p0) (g.iPub rx) :=
        hpo hb1e_lt_pub hb1e_at hpub_at rfl rfl
      have h4 : HB L final.history (reduceCell rx.val px.val) (g.iPub rx) (g.jPoll r2y rx) :=
        hrfTopk h8_rx_p0 rfl hpub_lt_poll hpub_at hpoll_at
      have h5 : HB L final.history (reduceCell rx.val px.val) (g.jPoll r2y rx) (g.iB2Arr r2y p0) :=
        hpo (hpoll_lt_b2a rfl rx) hpoll_at hb2a_at rfl rfl
      have h6 : HB L final.history (reduceCell rx.val px.val) (g.iB2Arr r2y p0) (g.jB2Exit r2y px) :=
        hrfGrid (hb2_lt p0) hb2a_at hb2e_at
      have h7 : HB L final.history (reduceCell rx.val px.val) (g.jB2Exit r2y px) j :=
        hpo hjB2y hb2e_at hyj rfl hpy
      exact hnohb (h1.trans (h2.trans (h3.trans (h4.trans (h5.trans (h6.trans h7))))))
    | grid _ heq _ _ | topk _ heq _ | gemm _ heq _ | out _ _ heq _ _ _ =>
      simp [gridWord, topkDoneCell, gemmDoneCell, outCell, reduceCell] at heq
  | reduceR r1x r2x px hqx hkx hox hpx h17x hjB2x =>
    subst hqx; subst hkx
    cases hyC with
    | reduceW ry py heq hky _ _ _ h4y =>
      subst hky
      simp [reduceCell] at heq; rcases heq with ⟨hr, hp⟩
      have hr' : r1x = ry := Fin.ext hr; have hp' : px = py := Fin.ext hp
      subst hr'; subst hp'
      have hall_r2_14 : ∀ q' : Fin P, 14 ≤ g.st r2x q' := by
        intro q'; by_contra hlt; push Not at hlt; have := hbar2 r2x ⟨q', hlt⟩ px; omega
      have h14_r2_p0 : 14 ≤ g.st r2x p0 := hall_r2_14 p0
      have hpoll_r2_r1 := hPoll r2x r1x (by split_ifs <;> omega)
      have h8_r1_p0 : 8 ≤ g.st r1x p0 := hpoll_r2_r1.1
      have hall_r1_4 : ∀ q' : Fin P, 4 ≤ g.st r1x q' := by
        intro q'; by_contra hlt; push Not at hlt; have := hbar1 r1x ⟨q', hlt⟩ p0; omega
      have hj_lt_b1 : j < g.iB1Arr r1x px := h4y (hall_r1_4 px)
      have hb1_lt := (hB1E r1x p0 (by omega)).2.2 px
      have hb1e_lt_pub := (hPub r1x h8_r1_p0).2.1
      have hpub_lt_poll := hpoll_r2_r1.2.2.1
      have hpoll_lt_b2a := (hB2A r2x p0 h14_r2_p0).2.1 rfl r1x
      have hb2_lt := (hB2E r2x px (by omega)).2.2 p0
      omega
    | reduceR _ _ _ _ hky _ _ _ _ => subst hky; simp [AccessKind.writes] at hwr
    | grid _ heq _ _ | topk _ heq _ | gemm _ heq _ | out _ _ heq _ _ _ =>
      simp [gridWord, topkDoneCell, gemmDoneCell, outCell, reduceCell] at heq

/-- **Fault freedom** (`¬ Fault`) for every reachable configuration of `nonCoopAtomicLaunch`. -/
theorem nonCoopAtomic_no_fault {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    ∀ sched final,
      Run (nonCoopAtomicLaunch P inp w) ((nonCoopAtomicLaunch P inp w).initial init) sched final →
      ¬ Fault (nonCoopAtomicLaunch P inp w) final := by
  intro sched final hrun hfault
  obtain ⟨g, hinv⟩ := inv_of_run hP hPmax hinit hrun
  dsimp only [NonCoopInv] at hinv
  set p0 : Fin P := ⟨0, hP⟩
  obtain ⟨hpend, hdir, hother, hcur, _, _, hgemm, htopk, _, _, _, _, _, _, _, _, _, _, _⟩ := hinv
  let L := nonCoopAtomicLaunch P inp w
  rcases hfault with ⟨a, cur, hpc, hnostep, hbody⟩ | ⟨o, ho, _⟩
  · have hex : ∃ (r : Fin 2) (p : Fin P), a = consCta r p := by
      by_contra hnone; push Not at hnone; rw [hother a hnone] at hpc; cases hpc
    obtain ⟨r, p, rfl⟩ := hex
    obtain ⟨hst_le, hcm⟩ := hcur r p
    have hnf : ∀ q, ¬ InFlight final.trace q := not_inFlight_of_directM hdir
    have hord : ∀ x, ¬ PendingFence final.toMachine x := by
      intro x; rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpend] at ho
    cases cur with
    | ready pc =>
      -- Every ready segment can always run!
      have hseg_ok : ∃ mem', ((L.program (consCta r p)).segment pc).run final.mem = some mem' ∧
          ∀ q ∈ ((L.program (consCta r p)).segment pc).reads final.mem ∪
                ((L.program (consCta r p)).segment pc).writes final.mem,
            AccessibleAt isSymm (consCta r p) q ∧ ¬ InFlight final.trace q := by
        rw [show L = nonCoopLaunch P {} inp w from rfl, program_cons]
        cases pc with
        | localReduce =>
          refine ⟨_, rfl, fun q hq => ⟨?_, hnf q⟩⟩
          simp [nonCoopProgram, localReduceSeg] at hq; rcases hq with rfl
          simp [AccessibleAt, Accessible, consCta, reduceCell, isSymm]
        | allreduce =>
          refine ⟨_, rfl, fun q hq => ⟨?_, hnf q⟩⟩
          simp [nonCoopProgram, allreduceSeg] at hq
          rcases hq with hq | hq | hq <;> subst hq <;>
            simp [AccessibleAt, Accessible, consCta, reduceCell, outCell, isSymm]
        | _ =>
          refine ⟨final.mem, rfl, fun q hq => by simp [nonCoopProgram, skipSeg] at hq⟩
      obtain ⟨mem', hrun', hacc'⟩ := hseg_ok
      exact hnostep ⟨_, step.segment hpc rfl
        (by rw [nonCoopAtomicLaunch, program_cons]; cases pc <;> rfl) hacc' hrun'⟩
    | waiting h tl k =>
      -- Dispatch on odd stages `1, 3, 5, 7, 9, 11, 13, 15`
      have hodd : g.st r p = 1 ∨ g.st r p = 3 ∨ g.st r p = 5 ∨ g.st r p = 7 ∨
          g.st r p = 9 ∨ g.st r p = 11 ∨ g.st r p = 13 ∨ g.st r p = 15 :=
        cursorMatches_waiting_odd hst_le (hpc ▸ hcm)
      rcases hodd with hs1 | hs3 | hs5 | hs7 | hs9 | hs11 | hs13 | hs15
      · -- Wait gemm: always enabled since `gemmDoneCell r = 1`!
        rw [hs1] at hcm; simp only [CursorMatches, hpc, Option.some.injEq, Cursor.waiting.injEq] at hcm
        rcases hcm with ⟨rfl, rfl, rfl⟩
        have hacc : (emWaitGemm r p).event.AccessibleBy isSymm (consCta r p) := by
          intro _ q _ hq; simp [emWaitGemm, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
          simp [AccessibleAt, Accessible, consCta, gemmDoneCell, Agent.rankOf]
        have hf : Fire L final.toMachine (emWaitGemm r p) final.mem final.pending (some (.of .nat 1)) :=
          Fire.wait (consCta r p) (.word (gemmDoneCell r.val)) .eq 1 (.atomic .gpu .acquire) 1
            (by simp [Machine.count?, hgemm r]) rfl
        exact hnostep ⟨_, step.fire hpc (by intro y hy; simp at hy; subst hy; exact agent_within_refl _)
          (FireGroup.cons hacc (fun _ q _ _ => hnf q) (hord _) hf (FireGroup.nil _))⟩
      · -- Bar1 arrive: always enabled!
        rw [hs3] at hcm; simp only [CursorMatches, hpc, Option.some.injEq, Cursor.waiting.injEq] at hcm
        rcases hcm with ⟨rfl, rfl, rfl⟩
        have hacc : (emBarArrive r p).event.AccessibleBy isSymm (consCta r p) := by
          intro _ q _ hq; simp [emBarArrive, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
          simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]
        have hf := Fire.update (l := L) (s := final.toMachine) (consCta r p) (gridWord r.val)
          (.atomic .gpu .release) (addNatCell (w4AddendVal P p.val))
        exact hnostep ⟨_, step.fire hpc (by intro y hy; simp at hy; subst hy; exact agent_within_refl _)
          (FireGroup.cons hacc (fun _ q _ _ => hnf q) (hord _) hf (FireGroup.nil _))⟩
      · -- Bar1 poll: always enabled!
        rw [hs5] at hcm; obtain ⟨_, _, hcm⟩ := hcm
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hcm; rcases hcm with ⟨rfl, rfl, rfl⟩
        have hacc : (emBarPoll {} r p).event.AccessibleBy isSymm (consCta r p) := by
          intro _ q _ hq; simp [emBarPoll, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
          simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]
        have hf := Fire.load (l := L) (s := final.toMachine) (consCta r p) (gridWord r.val) (.atomic .gpu .acquire)
        exact hnostep ⟨_, step.fire hpc (by intro y hy; simp at hy; subst hy; exact agent_within_refl _)
          (FireGroup.cons hacc (fun _ q _ _ => hnf q) (hord _) hf (FireGroup.nil _))⟩
      · -- PubTopk: always enabled!
        rw [hs7] at hcm; obtain ⟨_, hcm⟩ := hcm
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hcm; rcases hcm with ⟨rfl, rfl, rfl⟩
        have hacc : (emPubTopk r p).event.AccessibleBy isSymm (consCta r p) := by
          intro _ q _ hq; simp [emPubTopk, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
          simp [AccessibleAt, Accessible, consCta, topkDoneCell, isSymm]
        have hf := Fire.store (l := L) (s := final.toMachine) (consCta r p) (topkDoneCell r.val)
          (.atomic .sys .release) (.of .nat 1)
        exact hnostep ⟨_, step.fire hpc (by intro y hy; simp at hy; subst hy; exact agent_within_refl _)
          (FireGroup.cons hacc (fun _ q _ _ => hnf q) (hord _) hf (FireGroup.nil _))⟩
      · -- PollTopk 0: either enabled (`topkDone 0 = 1`) or `BlockedGroup` (`topkDone 0 = 0`)!
        rw [hs9] at hcm; obtain ⟨_, hcm⟩ := hcm
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hcm; rcases hcm with ⟨rfl, rfl, rfl⟩
        have hacc : (emPollTopk r 0 p).event.AccessibleBy isSymm (consCta r p) := by
          intro _ q _ hq; simp [emPollTopk, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
          simp [AccessibleAt, Accessible, consCta, topkDoneCell, isSymm]
        by_cases h8 : 8 ≤ g.st 0 p0
        · have hf := Fire.wait (l := L) (s := final.toMachine) (consCta r p) (.word (topkDoneCell 0))
            .eq 1 (.atomic .sys .acquire) 1
            (by rw [Machine.count?]; change (final.mem.cell (topkDoneCell (0 : Fin 2).val)).readAs .nat = some 1; rw [htopk 0]; simp [h8, MemCell.readAs, MemCell.of]) rfl
          exact hnostep ⟨_, step.fire hpc (by intro y hy; simp at hy; subst hy; exact agent_within_refl _)
            (FireGroup.cons hacc (fun _ q _ _ => hnf q) (hord _) hf (FireGroup.nil _))⟩
        · apply hbody
          refine ⟨by intro y hy; simp at hy; subst hy; exact agent_within_refl _,
            [], emPollTopk r 0 p, [], final.toMachine, [], rfl, FireGroup.nil _, hacc,
            fun _ q _ _ => hnf q, Or.inr ⟨.word (topkDoneCell 0), .eq, 1, .atomic .sys .acquire, 0,
              rfl, rfl,
              by rw [Machine.count?]; change (final.mem.cell (topkDoneCell (0 : Fin 2).val)).readAs .nat = some 0; rw [htopk 0]; simp [h8, MemCell.readAs, MemCell.of],
              by decide⟩⟩
      · -- PollTopk 1: either enabled (`topkDone 1 = 1`) or `BlockedGroup` (`topkDone 1 = 0`)!
        rw [hs11] at hcm; obtain ⟨_, hcm⟩ := hcm
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hcm; rcases hcm with ⟨rfl, rfl, rfl⟩
        have hacc : (emPollTopk r 1 p).event.AccessibleBy isSymm (consCta r p) := by
          intro _ q _ hq; simp [emPollTopk, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
          simp [AccessibleAt, Accessible, consCta, topkDoneCell, isSymm]
        by_cases h8 : 8 ≤ g.st 1 p0
        · have hf := Fire.wait (l := L) (s := final.toMachine) (consCta r p) (.word (topkDoneCell 1))
            .eq 1 (.atomic .sys .acquire) 1
            (by rw [Machine.count?]; change (final.mem.cell (topkDoneCell (1 : Fin 2).val)).readAs .nat = some 1; rw [htopk 1]; simp [h8, MemCell.readAs, MemCell.of]) rfl
          exact hnostep ⟨_, step.fire hpc (by intro y hy; simp at hy; subst hy; exact agent_within_refl _)
            (FireGroup.cons hacc (fun _ q _ _ => hnf q) (hord _) hf (FireGroup.nil _))⟩
        · apply hbody
          refine ⟨by intro y hy; simp at hy; subst hy; exact agent_within_refl _,
            [], emPollTopk r 1 p, [], final.toMachine, [], rfl, FireGroup.nil _, hacc,
            fun _ q _ _ => hnf q, Or.inr ⟨.word (topkDoneCell 1), .eq, 1, .atomic .sys .acquire, 0,
              rfl, rfl,
              by rw [Machine.count?]; change (final.mem.cell (topkDoneCell (1 : Fin 2).val)).readAs .nat = some 0; rw [htopk 1]; simp [h8, MemCell.readAs, MemCell.of],
              by decide⟩⟩
      · -- Bar2 arrive: always enabled!
        rw [hs13] at hcm; simp only [CursorMatches, hpc, Option.some.injEq, Cursor.waiting.injEq] at hcm
        rcases hcm with ⟨rfl, rfl, rfl⟩
        have hacc : (emBarArrive r p).event.AccessibleBy isSymm (consCta r p) := by
          intro _ q _ hq; simp [emBarArrive, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
          simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]
        have hf := Fire.update (l := L) (s := final.toMachine) (consCta r p) (gridWord r.val)
          (.atomic .gpu .release) (addNatCell (w4AddendVal P p.val))
        exact hnostep ⟨_, step.fire hpc (by intro y hy; simp at hy; subst hy; exact agent_within_refl _)
          (FireGroup.cons hacc (fun _ q _ _ => hnf q) (hord _) hf (FireGroup.nil _))⟩
      · -- Bar2 poll: always enabled!
        rw [hs15] at hcm; obtain ⟨_, _, _, hcm⟩ := hcm
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hcm; rcases hcm with ⟨rfl, rfl, rfl⟩
        have hacc : (emBarPoll {} r p).event.AccessibleBy isSymm (consCta r p) := by
          intro _ q _ hq; simp [emBarPoll, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
          simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]
        have hf := Fire.load (l := L) (s := final.toMachine) (consCta r p) (gridWord r.val) (.atomic .gpu .acquire)
        exact hnostep ⟨_, step.fire hpc (by intro y hy; simp at hy; subst hy; exact agent_within_refl _)
          (FireGroup.cons hacc (fun _ q _ _ => hnf q) (hord _) hf (FireGroup.nil _))⟩
  · simp [hpend] at ho

/-- **`Safe`** (`SoundLaunch ∧ DRF ∧ ¬ Fault`) for `nonCoopAtomicLaunch`. -/
theorem nonCoopAtomic_safe {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    Safe (nonCoopAtomicLaunch P inp w) init :=
  ⟨nonCoopAtomic_sound P inp w, nonCoopAtomic_drf hP hPmax inp w hinit,
   nonCoopAtomic_no_fault hP hPmax inp w hinit⟩

/-- Exact postcondition on every completed run of `nonCoopAtomicLaunch`. -/
theorem nonCoopAtomic_post {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init)
    {sched : Schedule} {final : Config NonCoopPC}
    (hrun : Run (nonCoopAtomicLaunch P inp w) ((nonCoopAtomicLaunch P inp w).initial init) sched final)
    (hcomp : Complete final) :
    nonCoopPost P inp init final := by
  obtain ⟨g, hinv⟩ := inv_of_run hP hPmax hinit hrun
  obtain ⟨_, _, _, hcur, _, _, _, htopk, hgrid, hred, hout, hframe, _, _, _, _, _, _, _⟩ := hinv
  have hall17 : ∀ (r : Fin 2) (p : Fin P), g.st r p = 17 := by
    intro r p
    have hnone := hcomp.1 (consCta r p)
    obtain ⟨hle, hcm⟩ := hcur r p
    have htag := cursorTag_of_matches hle hcm
    rw [hnone] at htag
    exact htag.symm
  refine ⟨fun dst p => hout dst p (hall17 dst p),
          fun r p => hred r p (by rw [hall17 r p]; omega),
          fun r => by rw [htopk r, hall17 r ⟨0, hP⟩]; rfl,
          fun r => ?_, hframe⟩
  rw [hgrid r]
  congr 1
  exact sum_arr_eq_two_highBit hP hPmax (g.st r) (fun p => by rw [hall17 r p]; rfl)

/-- **`ImplementsAll`** for `nonCoopAtomicLaunch` against signed S7.3 `Reference.output`,
`symm_reduce_buffer`, `topk_done_ptr = 1`, `grid_barrier_ptr = 2^32`, and exterior frame. -/
theorem nonCoopAtomic_implements_all {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    ImplementsAll (nonCoopAtomicLaunch P inp w) init (nonCoopPost P inp init) :=
  ⟨nonCoopAtomic_safe hP hPmax inp w hinit,
   fun _ _ hrun hcomp => nonCoopAtomic_post hP hPmax inp w hinit hrun hcomp⟩

/-! ### Section 6: All-prefix progress (`CanCompleteFromEveryPrefix`), `Completes`, and BF16 exactness -/

/-- Remaining distance to completion for a configuration with ghost `g`:
we measure `∑ r : Fin 2, ∑ p : Fin P, (17 - g.st r p)`.
From ANY non-complete reachable configuration, at least one CTA can take a strictly progress-making
step (increasing `g.st r p` by at least 1, never looping in `bar1Poll` or `bar2Poll`!):
- If any `(r, p)` has `g.st r p < 4`, pick one: its next step strictly increases `g.st r p` (`0→1→2→3→4`).
- Else all `(r, p)` on BOTH ranks have `4 ≤ g.st r p`, so `gridWord r ≥ 2^31` and `< 2^32` whenever
  anyone has `< 14`!
  - If any `(r, p)` has `g.st r p ∈ {4, 5}`:
    - if `4`: `4 → 5` (strictly increases!).
    - if `5`: since ALL CTAs on `r` have `≥ 4`, `curVal ≥ 2^31`; and since this CTA itself has `st = 5 < 14`,
      `curVal < 2^32`; hence `w4Polling old curVal = false`, so firing `emBarPoll` advances `5 → 6` or `5 → 12`!
- Else all `(r, p)` have `6 ≤ g.st r p`.
  - If any `r` has `g.st r p0 ∈ {6, 7}`: advance `6 → 7 → 8` (`topkDoneCell r := 1`).
- Else BOTH ranks have `8 ≤ g.st r p0` (`topkDoneCell 0 = topkDoneCell 1 = 1`!).
  - If any `(r, p)` has `8 ≤ g.st r p < 14`: advance `8 → 9 → 10 → 11 → 12 → 13 → 14` (all enabled!).
- Else all `(r, p)` have `14 ≤ g.st r p`, so `gridWord r = 2^32`!
  - If any `(r, p)` has `14 ≤ g.st r p < 17`:
    - `14 → 15`, `15 → 16` (since `curVal = 2^32`, `w4Polling old (2^32) = false`!), `16 → 17`!
- Else all `(r, p)` have `g.st r p = 17` → `Complete f`! -/
private theorem progress_step {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    {inp : NonCoopInputs P} {init : DistState} {w : CellWrites}
    {f : Config NonCoopPC} {g : NonCoopGhost P}
    (hinv : NonCoopInv hP inp init w f g)
    (hnotc : ¬ Complete f) :
    ∃ ch f' g', step (nonCoopAtomicLaunch P inp w) f ch f' ∧
      NonCoopInv hP inp init w f' g' ∧
      (∑ r : Fin 2, ∑ p : Fin P, (17 - g'.st r p)) <
        ∑ r : Fin 2, ∑ p : Fin P, (17 - g.st r p) := by
  let L := nonCoopAtomicLaunch P inp w
  have hinv_copy := hinv
  dsimp only [NonCoopInv] at hinv
  set p0 : Fin P := ⟨0, hP⟩
  obtain ⟨hpend, hdir, hother, hcur, hbar1, hbar2, hgemm, htopk, hgrid, _, _, _, _, _, _, _, _, _, _⟩ := hinv
  have hnf : ∀ q, ¬ InFlight f.trace q := not_inFlight_of_directM hdir
  have hord : ∀ x, ¬ PendingFence f.toMachine x := by
    intro x; rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpend] at ho
  -- Helper: given a step by `(r, p)` whose new ghost `g'` has `g'.st r p > g.st r p` and same elsewhere,
  -- the sum of `(17 - st)` strictly decreases!
  have sum_dec : ∀ (r : Fin 2) (p : Fin P) (g' : NonCoopGhost P),
      g.st r p < g'.st r p → g'.st r p ≤ 17 →
      (∀ r' p', ¬ (r' = r ∧ p' = p) → g'.st r' p' = g.st r' p') →
      (∑ r' : Fin 2, ∑ p' : Fin P, (17 - g'.st r' p')) <
        ∑ r' : Fin 2, ∑ p' : Fin P, (17 - g.st r' p') := by
    intro r p g' hlt hle hsame
    apply Finset.sum_lt_sum
    · intro r' _
      apply Finset.sum_le_sum; intro p' _
      by_cases hEq : r' = r ∧ p' = p
      · rcases hEq with ⟨rfl, rfl⟩; omega
      · rw [hsame r' p' hEq]
    · refine ⟨r, Finset.mem_univ r, ?_⟩
      apply Finset.sum_lt_sum
      · intro p' _
        by_cases hp : p' = p
        · subst hp; omega
        · rw [hsame r p' (fun h => hp h.2)]
      · refine ⟨p, Finset.mem_univ p, by omega⟩
  -- Helper: take a step for `(r, p)` when we know `step L f (.agent (consCta r p)) f'` increases stage
  have advance_ready : ∀ (r : Fin 2) (p : Fin P) (pc : NonCoopPC),
      f.pc (consCta r p) = some (.ready pc) →
      ∃ f' g', step L f (.agent (consCta r p)) f' ∧
        NonCoopInv hP inp init w f' g' ∧
        (∑ r' : Fin 2, ∑ p' : Fin P, (17 - g'.st r' p')) <
          ∑ r' : Fin 2, ∑ p' : Fin P, (17 - g.st r' p') := by
    intro r p pc hpc
    have hseg_ok : ∃ mem', ((L.program (consCta r p)).segment pc).run f.mem = some mem' ∧
        ∀ q ∈ ((L.program (consCta r p)).segment pc).reads f.mem ∪
              ((L.program (consCta r p)).segment pc).writes f.mem,
          AccessibleAt isSymm (consCta r p) q ∧ ¬ InFlight f.trace q := by
      rw [show L = nonCoopLaunch P {} inp w from rfl, program_cons]
      cases pc with
      | localReduce =>
        refine ⟨_, rfl, fun q hq => ⟨?_, hnf q⟩⟩
        simp [nonCoopProgram, localReduceSeg] at hq; rcases hq with rfl
        simp [AccessibleAt, Accessible, consCta, reduceCell, isSymm]
      | allreduce =>
        refine ⟨_, rfl, fun q hq => ⟨?_, hnf q⟩⟩
        simp [nonCoopProgram, allreduceSeg] at hq
        rcases hq with hq | hq | hq <;> subst hq <;>
          simp [AccessibleAt, Accessible, consCta, reduceCell, outCell, isSymm]
      | _ =>
        refine ⟨f.mem, rfl, fun q hq => by simp [nonCoopProgram, skipSeg] at hq⟩
    obtain ⟨mem', hrun', hacc'⟩ := hseg_ok
    have hst := step.segment (l := L) (s := f) (a := consCta r p) (pc := pc) hpc rfl
      (by rw [show L = nonCoopLaunch P {} inp w from rfl, program_cons]; cases pc <;> rfl) hacc' hrun'
    obtain ⟨g', hinv'⟩ := inv_step hP hPmax hinv_copy hst
    have hsame : ∀ r' p', ¬ (r' = r ∧ p' = p) → g'.st r' p' = g.st r' p' := by
      intro r' p' hne
      have hneA : consCta r' p' ≠ consCta r p := fun h => hne (consCta_inj h)
      obtain ⟨hl1, hm1⟩ := hcur r' p'
      obtain ⟨hl2, hm2⟩ := hinv'.2.2.2.1 r' p'
      dsimp only at hm2
      rw [Function.update_of_ne hneA] at hm2
      exact cursorMatches_inj hl2 hl1 hm2 hm1
    have hinc : g.st r p < g'.st r p := by
      obtain ⟨hl1, hm1⟩ := hcur r p
      obtain ⟨hl2, hm2⟩ := hinv'.2.2.2.1 r p
      simp only [Function.update_self, L, nonCoopAtomicLaunch, program_cons] at hm2
      have htag1 := cursorTag_of_matches hl1 hm1
      rw [hpc] at htag1
      have htag2 := cursorTag_of_matches hl2 hm2
      cases pc with
      | waitGemm => simp [cursorTag, nonCoopProgram, Next.cursor, emWaitGemm, gemmDoneCell] at htag1 htag2; omega
      | localReduce => simp [cursorTag, nonCoopProgram, Next.cursor, emBarArrive] at htag1 htag2; omega
      | bar1Poll old =>
        have h4 : g.st r p = 4 := by simp [cursorTag] at htag1; omega
        rw [h4] at hm1; rcases hm1 with ⟨old', hold', heq⟩
        rw [hpc] at heq
        injection heq with heq; injection heq with heq; injection heq with hEqOld; subst hEqOld
        have hp : w4Polling old (2 * w4HighBit) = Bool.true := by
          rw [w4Polling_eq_beq_testBit31, testBit31_of_lt_highBit hold', testBit31_two_highBit]; rfl
        simp [cursorTag, nonCoopProgram, Next.cursor, emBarPoll, readNatRes, MemCell.readAs, MemCell.of, hp] at htag2
        omega
      | pubTopk => simp [cursorTag, nonCoopProgram, Next.cursor, emPubTopk] at htag1 htag2; omega
      | pollTopk0 => simp [cursorTag, nonCoopProgram, Next.cursor, emPollTopk, topkDoneCell] at htag1 htag2; omega
      | pollTopk1 => simp [cursorTag, nonCoopProgram, Next.cursor, emPollTopk, topkDoneCell] at htag1 htag2; omega
      | bar2Arrive => simp [cursorTag, nonCoopProgram, Next.cursor, emBarArrive] at htag1 htag2; omega
      | bar2Poll old =>
        have h14 : g.st r p = 14 := by simp [cursorTag] at htag1; omega
        rw [h14] at hm1; rcases hm1 with ⟨old', ho1, ho2, heq⟩
        rw [hpc] at heq
        injection heq with heq; injection heq with heq; injection heq with hEqOld; subst hEqOld
        have hp : w4Polling old (2 * w4HighBit) = Bool.false := w4Polling_barrier2_done ho1 ho2
        simp [cursorTag, nonCoopProgram, Next.cursor, emBarPoll, readNatRes, MemCell.readAs, MemCell.of, hp] at htag2
        omega
      | allreduce => simp [cursorTag, nonCoopProgram, Next.cursor] at htag1 htag2; omega
    exact ⟨_, g', hst, hinv', sum_dec r p g' hinc (hinv'.2.2.2.1 r p).1 hsame⟩
  -- Helper for firing a waiting CTA `(r, p)` whose next stage is strictly greater than `g.st r p`:
  have advance_waiting : ∀ (r : Fin 2) (p : Fin P) (x : Emission) (k : List (Option MemCell) → NonCoopPC)
      (mem' : DistState) (val : Option MemCell),
      f.pc (consCta r p) = some (.waiting x [] k) →
      x.actor = consCta r p →
      x.event.AccessibleBy isSymm (consCta r p) →
      Fire L f.toMachine x mem' f.pending val →
      (∀ old, g.st r p = 5 → k [val] ≠ .bar1Poll old) →
      (∀ old, g.st r p = 15 → k [val] ≠ .bar2Poll old) →
      ∃ f' g', step L f (.agent (consCta r p)) f' ∧
        NonCoopInv hP inp init w f' g' ∧
        (∑ r' : Fin 2, ∑ p' : Fin P, (17 - g'.st r' p')) <
          ∑ r' : Fin 2, ∑ p' : Fin P, (17 - g.st r' p') := by
    intro r p x k mem' val hpc hact hacc hfire hno5 hno15
    have hfg : FireGroup L (consCta r p) f.toMachine [x]
        ⟨mem', f.history ++ [.issued (consCta r p) x], f.pending⟩ [val] :=
      FireGroup.cons (by simpa [hact, L, nonCoopAtomicLaunch] using hacc)
        (fun _ q _ _ => hnf q) (hord x) hfire (FireGroup.nil _)
    have hst := step.fire hpc (by intro y hy; simp at hy; subst hy; rw [hact]; exact agent_within_refl _) hfg
    obtain ⟨g', hinv'⟩ := inv_step hP hPmax hinv_copy hst
    have hsame : ∀ r' p', ¬ (r' = r ∧ p' = p) → g'.st r' p' = g.st r' p' := by
      intro r' p' hne
      have hneA : consCta r' p' ≠ consCta r p := fun h => hne (consCta_inj h)
      obtain ⟨hl1, hm1⟩ := hcur r' p'
      obtain ⟨hl2, hm2⟩ := hinv'.2.2.2.1 r' p'
      dsimp only at hm2
      rw [Function.update_of_ne hneA] at hm2
      exact cursorMatches_inj hl2 hl1 hm2 hm1
    have hinc : g.st r p < g'.st r p := by
      obtain ⟨hl1, hm1⟩ := hcur r p
      obtain ⟨hl2, hm2⟩ := hinv'.2.2.2.1 r p
      simp only [Function.update_self] at hm2
      have htag2 := cursorTag_of_matches hl2 hm2
      have hodd : g.st r p = 1 ∨ g.st r p = 3 ∨ g.st r p = 5 ∨ g.st r p = 7 ∨
          g.st r p = 9 ∨ g.st r p = 11 ∨ g.st r p = 13 ∨ g.st r p = 15 :=
        cursorMatches_waiting_odd hl1 (hpc ▸ hm1)
      rcases hodd with hs | hs | hs | hs | hs | hs | hs | hs
      · rw [hs] at hm1; simp only [CursorMatches, hpc, Option.some.injEq, Cursor.waiting.injEq] at hm1
        rcases hm1 with ⟨_, _, rfl⟩; simp [cursorTag] at htag2; omega
      · rw [hs] at hm1; simp only [CursorMatches, hpc, Option.some.injEq, Cursor.waiting.injEq] at hm1
        rcases hm1 with ⟨_, _, rfl⟩; simp [cursorTag] at htag2; omega
      · rw [hs] at hm1; rcases hm1 with ⟨old, _, hm1⟩
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hm1
        rcases hm1 with ⟨_, _, rfl⟩
        have hne := hno5 old hs
        dsimp only at hne htag2
        split_ifs at hne htag2
        · exact False.elim (hne rfl)
        · simp [cursorTag] at htag2; omega
        · simp [cursorTag] at htag2; omega
      · rw [hs] at hm1; rcases hm1 with ⟨_, hm1⟩
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hm1
        rcases hm1 with ⟨_, _, rfl⟩; simp [cursorTag] at htag2; omega
      · rw [hs] at hm1; rcases hm1 with ⟨_, hm1⟩
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hm1
        rcases hm1 with ⟨_, _, rfl⟩; simp [cursorTag] at htag2; omega
      · rw [hs] at hm1; rcases hm1 with ⟨_, hm1⟩
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hm1
        rcases hm1 with ⟨_, _, rfl⟩; simp [cursorTag] at htag2; omega
      · rw [hs] at hm1; simp only [CursorMatches, hpc, Option.some.injEq, Cursor.waiting.injEq] at hm1
        rcases hm1 with ⟨_, _, rfl⟩; simp [cursorTag] at htag2; omega
      · rw [hs] at hm1; rcases hm1 with ⟨old, _, _, hm1⟩
        simp only [hpc, Option.some.injEq, Cursor.waiting.injEq] at hm1
        rcases hm1 with ⟨_, _, rfl⟩
        have hne := hno15 old hs
        dsimp only at hne htag2
        split_ifs at hne htag2
        · exact False.elim (hne rfl)
        · simp [cursorTag] at htag2; omega
    exact ⟨_, g', hst, hinv', sum_dec r p g' hinc (hinv'.2.2.2.1 r p).1 hsame⟩
  -- Phase-ordered selection!
  by_cases hph1 : ∃ (r : Fin 2) (p : Fin P), g.st r p < 4
  · obtain ⟨r, p, hlt⟩ := hph1
    obtain ⟨_, hcm⟩ := hcur r p
    interval_cases hst : g.st r p <;> simp only [CursorMatches] at hcm
    · obtain ⟨f', g', hs, hi, hd⟩ := advance_ready r p .waitGemm hcm; exact ⟨_, f', g', hs, hi, hd⟩
    · have hacc : (emWaitGemm r p).event.AccessibleBy isSymm (consCta r p) := by
        intro _ q _ hq; simp [emWaitGemm, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, consCta, gemmDoneCell, Agent.rankOf]
      have hf := Fire.wait (l := L) (s := f.toMachine) (consCta r p) (.word (gemmDoneCell r.val))
        .eq 1 (.atomic .gpu .acquire) 1 (by simp [Machine.count?, hgemm r]) rfl
      obtain ⟨f', g', hs, hi, hd⟩ := advance_waiting r p _ _ _ _ hcm rfl hacc hf
        (fun _ h => by omega) (fun _ h => by omega)
      exact ⟨_, f', g', hs, hi, hd⟩
    · obtain ⟨f', g', hs, hi, hd⟩ := advance_ready r p .localReduce hcm; exact ⟨_, f', g', hs, hi, hd⟩
    · have hacc : (emBarArrive r p).event.AccessibleBy isSymm (consCta r p) := by
        intro _ q _ hq; simp [emBarArrive, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]
      have hf := Fire.update (l := L) (s := f.toMachine) (consCta r p) (gridWord r.val)
        (.atomic .gpu .release) (addNatCell (w4AddendVal P p.val))
      obtain ⟨f', g', hs, hi, hd⟩ := advance_waiting r p _ _ _ _ hcm rfl hacc hf
        (fun _ h => by omega) (fun _ h => by omega)
      exact ⟨_, f', g', hs, hi, hd⟩
  · push Not at hph1
    by_cases hph2 : ∃ (r : Fin 2) (p : Fin P), g.st r p < 6
    · obtain ⟨r, p, hlt⟩ := hph2
      have hge := hph1 r p
      obtain ⟨_, hcm⟩ := hcur r p
      interval_cases hst : g.st r p <;> simp only [CursorMatches] at hcm
      · obtain ⟨old, _, hcm⟩ := hcm
        obtain ⟨f', g', hs, hi, hd⟩ := advance_ready r p (.bar1Poll old) hcm; exact ⟨_, f', g', hs, hi, hd⟩
      · obtain ⟨old, hold_lt, hcm⟩ := hcm
        have hacc : (emBarPoll {} r p).event.AccessibleBy isSymm (consCta r p) := by
          intro _ q _ hq; simp [emBarPoll, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
          simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]
        have hf := Fire.load (l := L) (s := f.toMachine) (consCta r p) (gridWord r.val) (.atomic .gpu .acquire)
        have hge1 : ∀ q : Fin P, 1 ≤ stageArrCount (g.st r q) := by
          intro q; have := hph1 r q; unfold stageArrCount; split_ifs <;> omega
        have hle2 : ∀ q : Fin P, stageArrCount (g.st r q) ≤ 2 := by
          intro q; unfold stageArrCount; split_ifs <;> omega
        have hlo : w4HighBit ≤ ∑ q : Fin P, stageArrCount (g.st r q) * w4AddendVal P q.val :=
          sum_arr_ge_highBit hP hPmax (g.st r) hge1
        have hhi : (∑ q : Fin P, stageArrCount (g.st r q) * w4AddendVal P q.val) < 2 * w4HighBit :=
          sum_arr_lt_two_highBit hP hPmax (g.st r) hle2 ⟨p, by simp [stageArrCount, hst]⟩
        have hflip : w4Polling old (∑ q : Fin P, stageArrCount (g.st r q) * w4AddendVal P q.val) = Bool.false :=
          w4Polling_barrier1_done hold_lt hlo hhi
        obtain ⟨f', g', hs, hi, hd⟩ := advance_waiting r p _ _ _ _ hcm rfl hacc hf
          (fun _ _ => by simp [hgrid r, hflip]; split_ifs <;> simp) (fun _ h => by omega)
        exact ⟨_, f', g', hs, hi, hd⟩
    · push Not at hph2
      by_cases hph3 : ∃ (r : Fin 2), g.st r p0 < 8
      · obtain ⟨r, hlt⟩ := hph3
        have hge := hph2 r p0
        obtain ⟨_, hcm⟩ := hcur r p0
        interval_cases hst : g.st r p0 <;> simp only [CursorMatches] at hcm
        · obtain ⟨_, hcm⟩ := hcm
          obtain ⟨f', g', hs, hi, hd⟩ := advance_ready r p0 .pubTopk hcm; exact ⟨_, f', g', hs, hi, hd⟩
        · obtain ⟨_, hcm⟩ := hcm
          have hacc : (emPubTopk r p0).event.AccessibleBy isSymm (consCta r p0) := by
            intro _ q _ hq; simp [emPubTopk, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
            simp [AccessibleAt, Accessible, consCta, topkDoneCell, isSymm]
          have hf := Fire.store (l := L) (s := f.toMachine) (consCta r p0) (topkDoneCell r.val)
            (.atomic .sys .release) (.of .nat 1)
          obtain ⟨f', g', hs, hi, hd⟩ := advance_waiting r p0 _ _ _ _ hcm rfl hacc hf
            (fun _ h => by omega) (fun _ h => by omega)
          exact ⟨_, f', g', hs, hi, hd⟩
      · push Not at hph3
        by_cases hph4 : ∃ (r : Fin 2) (p : Fin P), g.st r p < 14
        · obtain ⟨r, p, hlt⟩ := hph4
          have hge := hph2 r p
          obtain ⟨_, hcm⟩ := hcur r p
          interval_cases hst : g.st r p <;> simp only [CursorMatches] at hcm
          · obtain ⟨hpz, _⟩ := hcm; have := hph3 r; have : p = p0 := Fin.ext hpz; subst this; omega
          · obtain ⟨hpz, _⟩ := hcm; have := hph3 r; have : p = p0 := Fin.ext hpz; subst this; omega
          · obtain ⟨_, hcm⟩ := hcm
            obtain ⟨f', g', hs, hi, hd⟩ := advance_ready r p .pollTopk0 hcm; exact ⟨_, f', g', hs, hi, hd⟩
          · obtain ⟨_, hcm⟩ := hcm
            have hacc : (emPollTopk r 0 p).event.AccessibleBy isSymm (consCta r p) := by
              intro _ q _ hq; simp [emPollTopk, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
              simp [AccessibleAt, Accessible, consCta, topkDoneCell, isSymm]
            have hf := Fire.wait (l := L) (s := f.toMachine) (consCta r p) (.word (topkDoneCell 0))
              .eq 1 (.atomic .sys .acquire) 1
              (by rw [Machine.count?]; change (f.mem.cell (topkDoneCell (0 : Fin 2).val)).readAs .nat = some 1; rw [htopk 0]; simp [hph3 0, MemCell.readAs, MemCell.of]) rfl
            obtain ⟨f', g', hs, hi, hd⟩ := advance_waiting r p _ _ _ _ hcm rfl hacc hf
              (fun _ h => by omega) (fun _ h => by omega)
            exact ⟨_, f', g', hs, hi, hd⟩
          · obtain ⟨_, hcm⟩ := hcm
            obtain ⟨f', g', hs, hi, hd⟩ := advance_ready r p .pollTopk1 hcm; exact ⟨_, f', g', hs, hi, hd⟩
          · obtain ⟨_, hcm⟩ := hcm
            have hacc : (emPollTopk r 1 p).event.AccessibleBy isSymm (consCta r p) := by
              intro _ q _ hq; simp [emPollTopk, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
              simp [AccessibleAt, Accessible, consCta, topkDoneCell, isSymm]
            have hf := Fire.wait (l := L) (s := f.toMachine) (consCta r p) (.word (topkDoneCell 1))
              .eq 1 (.atomic .sys .acquire) 1
              (by rw [Machine.count?]; change (f.mem.cell (topkDoneCell (1 : Fin 2).val)).readAs .nat = some 1; rw [htopk 1]; simp [hph3 1, MemCell.readAs, MemCell.of]) rfl
            obtain ⟨f', g', hs, hi, hd⟩ := advance_waiting r p _ _ _ _ hcm rfl hacc hf
              (fun _ h => by omega) (fun _ h => by omega)
            exact ⟨_, f', g', hs, hi, hd⟩
          · obtain ⟨f', g', hs, hi, hd⟩ := advance_ready r p .bar2Arrive hcm; exact ⟨_, f', g', hs, hi, hd⟩
          · have hacc : (emBarArrive r p).event.AccessibleBy isSymm (consCta r p) := by
              intro _ q _ hq; simp [emBarArrive, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
              simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]
            have hf := Fire.update (l := L) (s := f.toMachine) (consCta r p) (gridWord r.val)
              (.atomic .gpu .release) (addNatCell (w4AddendVal P p.val))
            obtain ⟨f', g', hs, hi, hd⟩ := advance_waiting r p _ _ _ _ hcm rfl hacc hf
              (fun _ h => by omega) (fun _ h => by omega)
            exact ⟨_, f', g', hs, hi, hd⟩
        · push Not at hph4
          by_cases hph5 : ∃ (r : Fin 2) (p : Fin P), g.st r p < 17
          · obtain ⟨r, p, hlt⟩ := hph5
            have hge := hph4 r p
            obtain ⟨_, hcm⟩ := hcur r p
            interval_cases hst : g.st r p <;> simp only [CursorMatches] at hcm
            · obtain ⟨old, _, _, hcm⟩ := hcm
              obtain ⟨f', g', hs, hi, hd⟩ := advance_ready r p (.bar2Poll old) hcm; exact ⟨_, f', g', hs, hi, hd⟩
            · obtain ⟨old, ho1, ho2, hcm⟩ := hcm
              have hacc : (emBarPoll {} r p).event.AccessibleBy isSymm (consCta r p) := by
                intro _ q _ hq; simp [emBarPoll, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
                simp [AccessibleAt, Accessible, consCta, gridWord, Agent.rankOf]
              have hf := Fire.load (l := L) (s := f.toMachine) (consCta r p) (gridWord r.val) (.atomic .gpu .acquire)
              have hall2 : ∀ q : Fin P, stageArrCount (g.st r q) = 2 := by
                intro q; have := hph4 r q; unfold stageArrCount; split_ifs <;> omega
              have hval2 : (∑ q : Fin P, stageArrCount (g.st r q) * w4AddendVal P q.val) = 2 * w4HighBit :=
                sum_arr_eq_two_highBit hP hPmax (g.st r) hall2
              have hflip : w4Polling old (2 * w4HighBit) = Bool.false := w4Polling_barrier2_done ho1 ho2
              obtain ⟨f', g', hs, hi, hd⟩ := advance_waiting r p _ _ _ _ hcm rfl hacc hf
                (fun _ h => by omega) (fun _ _ => by simp [hgrid r, hval2, hflip])
              exact ⟨_, f', g', hs, hi, hd⟩
            · obtain ⟨f', g', hs, hi, hd⟩ := advance_ready r p .allreduce hcm; exact ⟨_, f', g', hs, hi, hd⟩
          · push Not at hph5
            exfalso
            apply hnotc
            refine ⟨fun a => ?_, fun o ho => by simp [hpend] at ho⟩
            by_cases hex : ∃ (r : Fin 2) (p : Fin P), a = consCta r p
            · obtain ⟨r, p, rfl⟩ := hex
              obtain ⟨hle, hcm⟩ := hcur r p
              have h17 : g.st r p = 17 := by have := hph5 r p; omega
              rw [h17] at hcm; exact hcm
            · push Not at hex; exact hother a hex

/-- **All-prefix progress (`CanCompleteFromEveryPrefix`)** for `nonCoopAtomicLaunch`
(parametric `1 ≤ P ≤ 2^31`). -/
theorem nonCoopAtomic_can_complete_from_every_prefix {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    CanCompleteFromEveryPrefix (nonCoopAtomicLaunch P inp w) init := by
  intro sched f hrun
  obtain ⟨g, hinv⟩ := inv_of_run hP hPmax hinit hrun
  suffices hgo : ∀ (fuel : Nat) (s : Config NonCoopPC) (gs : NonCoopGhost P),
      NonCoopInv hP inp init w s gs →
      (∑ r : Fin 2, ∑ p : Fin P, (17 - gs.st r p)) ≤ fuel →
      ∃ rest fin, Run (nonCoopAtomicLaunch P inp w) s rest fin ∧ Complete fin by
    exact hgo _ f g hinv (Nat.le_refl _)
  intro fuel
  induction fuel with
  | zero =>
    intro s gs hinv' hle
    refine ⟨[], s, Run.nil _, fun a => ?_, fun o ho => by simp [hinv'.1] at ho⟩
    by_cases hex : ∃ (r : Fin 2) (p : Fin P), a = consCta r p
    · obtain ⟨r, p, rfl⟩ := hex
      have hterm : 17 - gs.st r p = 0 := by
        have hle1 : (∑ p' : Fin P, (17 - gs.st r p')) ≤ 0 :=
          le_trans (Finset.single_le_sum (f := fun r' => ∑ p' : Fin P, (17 - gs.st r' p'))
            (fun _ _ => Nat.zero_le _) (Finset.mem_univ r)) hle
        have hle2 : 17 - gs.st r p ≤ 0 :=
          le_trans (Finset.single_le_sum (f := fun p' => 17 - gs.st r p')
            (fun _ _ => Nat.zero_le _) (Finset.mem_univ p)) hle1
        omega
      obtain ⟨h17le, hcm⟩ := hinv'.2.2.2.1 r p
      have h17 : gs.st r p = 17 := by omega
      rw [h17] at hcm; exact hcm
    · push Not at hex; exact hinv'.2.2.1 a hex
  | succ n ih =>
    intro s gs hinv' hle
    by_cases hc : Complete s
    · exact ⟨[], s, Run.nil _, hc⟩
    · obtain ⟨ch, s', gs', hst, hinv'', hlt⟩ := progress_step hP hPmax hinv' hc
      obtain ⟨rest, fin, hrest, hfin⟩ := ih s' gs' hinv'' (by omega)
      exact ⟨ch :: rest, fin, Run.cons hst hrest, hfin⟩

/-- **`Completes`** for `nonCoopAtomicLaunch` (derived from all-prefix progress at the empty prefix
and `nonCoopAtomic_drf`). -/
theorem nonCoopAtomic_completes {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    Completes (nonCoopAtomicLaunch P inp w) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    nonCoopAtomic_can_complete_from_every_prefix hP hPmax inp w hinit [] _ (Run.nil _)
  exact ⟨sched, final, hrun, hcomp, nonCoopAtomic_drf hP hPmax inp w hinit sched final hrun⟩

/-- **Combined full judgment** for `nonCoopAtomicLaunch` (`ImplementsAll ∧ Completes ∧
CanCompleteFromEveryPrefix`, parametric `1 ≤ P ≤ 2^31`). -/
theorem nonCoopAtomic_full_judgment {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (inp : NonCoopInputs P) (w : CellWrites) {init : DistState} (hinit : ValidNonCoopInit init) :
    ImplementsAll (nonCoopAtomicLaunch P inp w) init (nonCoopPost P inp init) ∧
    Completes (nonCoopAtomicLaunch P inp w) init ∧
    CanCompleteFromEveryPrefix (nonCoopAtomicLaunch P inp w) init :=
  ⟨nonCoopAtomic_implements_all hP hPmax inp w hinit,
   nonCoopAtomic_completes hP hPmax inp w hinit,
   nonCoopAtomic_can_complete_from_every_prefix hP hPmax inp w hinit⟩

/-! ### Section 7: Axiom and trust-assumption pins -/

#axiomsClean nonCoopLaunch_sound
#axiomsClean nonCoopAtomic_sound
#axiomsClean nonCoopAtomic_drf
#axiomsClean nonCoopAtomic_no_fault
#axiomsClean nonCoopAtomic_safe
#axiomsClean nonCoopAtomic_post
#axiomsClean nonCoopAtomic_implements_all
#axiomsClean nonCoopAtomic_can_complete_from_every_prefix
#axiomsClean nonCoopAtomic_completes
#axiomsClean nonCoopAtomic_full_judgment

/--
info: Trust assumptions used by nonCoopLaunch_sound:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopLaunch_sound
/--
info: Trust assumptions used by nonCoopAtomic_sound:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_sound
/--
info: Trust assumptions used by nonCoopAtomic_drf:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_drf
/--
info: Trust assumptions used by nonCoopAtomic_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_no_fault
/--
info: Trust assumptions used by nonCoopAtomic_safe:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_safe
/--
info: Trust assumptions used by nonCoopAtomic_post:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_post
/--
info: Trust assumptions used by nonCoopAtomic_implements_all:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_implements_all
/--
info: Trust assumptions used by nonCoopAtomic_can_complete_from_every_prefix:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_can_complete_from_every_prefix
/--
info: Trust assumptions used by nonCoopAtomic_completes:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_completes
/--
info: Trust assumptions used by nonCoopAtomic_full_judgment:
  none
-/
#guard_msgs in #print_trust_assumptions nonCoopAtomic_full_judgment

end VeriTile.Bench.MoeReduceAR.NonCooperative
