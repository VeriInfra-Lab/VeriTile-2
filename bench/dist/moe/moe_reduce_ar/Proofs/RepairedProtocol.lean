import VeriTile.Dist.Judgment
import VeriTile.Dist.Slice
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Repaired 2-rank, 2-CTA synchronization protocol for `reduce_topk_allreduce_kernel`
(`moe_reduce_ar.py:597-642`, `#188`).

Inserting a pre-publish `barrier_on_this_grid` (`preBarrier r`) between each CTA's
local top-k reduction store (`D5:614`) and CTA `0`'s `st(topk_done_ptr + n_chunk, 1,
scope="sys", semantic="release")` (`D5:617`) repairs the cross-PE/inter-CTA data race
exhibited in `OriginalRace.lean` and `SourceRace.lean`.

Scope note: this module models the 2-rank, 2-CTA (`pid ∈ {0, 1}`), 1-chunk repaired
synchronization protocol in `VeriTile.Dist` with `gridRank _ := 1` (matching 1-D CTA
coordinates `[p.val]`). It proves, for every `CellWrites` and every initial state
whose `topk_done_ptr[0]` flags start at `0`:
- `repaired_sound`: `SoundLaunch (repairedLaunch w)`;
- `repaired_localWrite_hb_allreduceRead`: every local reduction store happens-before
  every same-tile allreduce read across both ranks;
- `repaired_drf`: `DRF (repairedLaunch w) init`;
- `repaired_completes`: `Completes (repairedLaunch w) init` (concrete non-vacuous
  completing schedule).

Whole-kernel overlapped producer-to-consumer functional correctness waits on `#187`
and on an owner-approved source repair; this module makes no whole-kernel claim. -/

namespace VeriTile.Bench.MoeReduceAR.RepairedProtocol
open VeriTile.Dist VeriTile.Triton
open private bumpMem from VeriTile.Dist.Exec
open private cell_write_of_visible cell_write_of_not_visible DistState.write from VeriTile.Dist.State

/-- Symmetric address for tile `p` of `symm_reduce_buffer` on rank `r`. -/
def reduceCell (r p : Nat) : Addr := ⟨.global r, "symm_reduce_buffer", p⟩

/-- Symmetric address for `topk_done_ptr[0]` on rank `r`. -/
def flagCell (r : Nat) : Addr := ⟨.global r, "topk_done_ptr", 0⟩

/-- Symmetric address for tile `p` of `symm_output_buffer` on rank `r`. -/
def outCell (r p : Nat) : Addr := ⟨.global r, "symm_output_buffer", p⟩

/-- CTA `p` on rank `r` (1-D grid coordinate `[p.val]`). -/
def cta (r p : Fin 2) : Agent := .cta ⟨r.val, [p.val]⟩

/-- Symmetric regions matching `MoEReduceARContext.__post_init__` (`D5:297-301`). -/
def isSymm : RegionName → Bool
  | "symm_reduce_buffer" | "topk_done_ptr" | "symm_output_buffer" => true
  | _ => false

/-- Pre-publish grid barrier counter on rank `r` (inserted before `D5:616`). -/
def preBarrier (r : Nat) : Counter := .rendezvous r

/-- Post-poll grid barrier counter on rank `r` (`D5:624`). -/
def postBarrier (r : Nat) : Counter := .rendezvous (2 + r)

/-- Initial-state hypothesis: `topk_done_ptr[0] = 0` on both ranks (established by
`ctx.topk_done_flag.zero_()` + `nvshmem_barrier_all_on_stream`, `D5:672-674`). -/
def FlagsZero (init : DistState) : Prop :=
  ∀ r : Fin 2, init.cell (flagCell r.val) = .of .nat 0

inductive PC where
  | localWrite
  | waitPre
  | publish
  | pollPeer0
  | pollPeer1
  | arrivePost
  | waitPost
  | allreduceRead
  deriving DecidableEq

/-- Write a single cell at local global address `(global r, reg, off)` through
`DistState.setView`, preserving every other cell and every other agent's local view. -/
private noncomputable def writeLocalCell (σ : DistState) (a : Agent) (reg : RegionName)
    (off : Nat) (val : MemCell) : DistState :=
  σ.setView a { σ.view a with
    mem := fun r' o' => if r' = reg ∧ o' = off then val else (σ.view a).mem r' o' }

private theorem writeLocalCell_cell (σ : DistState) (r p : Fin 2) (reg : RegionName) (off : Nat)
    (val : MemCell) (hplain : ViewName.address (cta r p) reg off = ⟨.global r.val, reg, off⟩)
    (q : Addr) :
    (writeLocalCell σ (cta r p) reg off val).cell q =
      if q = ⟨.global r.val, reg, off⟩ then val else σ.cell q := by
  unfold writeLocalCell
  rw [DistState.setView_eq_setSubView]
  change (DistState.write σ (cta r p) _).cell q = _
  by_cases hvis : ViewName.Visible (cta r p) q
  · rw [cell_write_of_visible σ (cta r p) _ q hvis]
    dsimp only
    have hiff : (ViewName.name (cta r p) q hvis = reg ∧ q.offset = off) ↔
        q = ⟨.global r.val, reg, off⟩ := by
      constructor
      · rintro ⟨hn, ho⟩
        have h1 := ViewName.address_name (cta r p) q hvis
        rw [hn, ho, hplain] at h1
        exact h1.symm
      · rintro rfl
        have hvis0 : ViewName.Visible (cta r p) (ViewName.address (cta r p) reg off) := by
          rw [hplain]; exact hvis
        have hna := ViewName.name_address (cta r p) reg off hvis0
        refine ⟨?_, rfl⟩
        simpa [hplain] using hna
    by_cases hq : q = ⟨.global r.val, reg, off⟩
    · rw [if_pos (hiff.mpr hq), if_pos hq]
    · have hnot : ¬ (ViewName.name (cta r p) q hvis = reg ∧ q.offset = off) := mt hiff.mp hq
      simp only [hq, hnot, ↓reduceIte]
      have hv : (σ.view (cta r p)).mem (ViewName.name (cta r p) q hvis) q.offset =
          σ.cell (ViewName.address (cta r p) (ViewName.name (cta r p) q hvis) q.offset) := rfl
      rw [hv, ViewName.address_name]
  · rw [cell_write_of_not_visible σ (cta r p) _ q hvis]
    have hne : q ≠ ⟨.global r.val, reg, off⟩ := by
      rintro rfl
      exact hvis (by fin_cases r <;> fin_cases p <;> rfl)
    simp [hne]

private theorem sameLocal_writeLocalCell (σ : DistState) (r p : Fin 2) (reg : RegionName)
    (off : Nat) (val : MemCell) :
    DistState.SameLocal (cta r p) σ (writeLocalCell σ (cta r p) reg off val) := by
  unfold writeLocalCell DistState.SameLocal
  have hview : (σ.setView (cta r p) { σ.view (cta r p) with
      mem := fun r' o' => if r' = reg ∧ o' = off then val else (σ.view (cta r p)).mem r' o' }).view (cta r p) =
      { σ.view (cta r p) with
        mem := fun r' o' => if r' = reg ∧ o' = off then val else (σ.view (cta r p)).mem r' o' } :=
    DistState.view_setView rfl σ _ rfl rfl rfl
  rw [hview]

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

private noncomputable def idleSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

private noncomputable def localStoreSeg (_w : CellWrites) (r p : Fin 2) : Segment where
  agent := cta r p
  run s := some (writeLocalCell s (cta r p) "symm_reduce_buffer" p.val (.of .nat (10 * r.val + p.val + 1)))
  reads _ := ∅
  writes _ := {reduceCell r.val p.val}

private noncomputable def allreduceReadSeg (_w : CellWrites) (r p : Fin 2) : Segment where
  agent := cta r p
  run s := some (writeLocalCell s (cta r p) "symm_output_buffer" p.val (s.cell (reduceCell 0 p.val)))
  reads _ := {reduceCell 0 p.val, reduceCell 1 p.val}
  writes _ := {outCell r.val p.val}

private def arrivePreEmit (r p : Fin 2) : Emission :=
  ⟨cta r p, .bump ⟨preBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩, .noValue⟩

private def waitPreEmit (r p : Fin 2) : Emission :=
  ⟨cta r p, .wait (preBarrier r.val) .ge 2 (.atomic .gpu .acqRel), .noValue⟩

private def publishEmit (r : Fin 2) : Emission :=
  ⟨cta r 0, .access .store (flagCell r.val) (.atomic .sys .release), .store (.of .nat 1)⟩

private def pollEmit (r peer : Fin 2) : Emission :=
  ⟨cta r 0, .wait (.word (flagCell peer.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩

private def arrivePostEmit (r p : Fin 2) : Emission :=
  ⟨cta r p, .bump ⟨postBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩, .noValue⟩

private def waitPostEmit (r p : Fin 2) : Emission :=
  ⟨cta r p, .wait (postBarrier r.val) .ge 2 (.atomic .gpu .acqRel), .noValue⟩

private noncomputable def repProgram (w : CellWrites) (r p : Fin 2) : AgentProgram PC where
  segment
    | .localWrite => localStoreSeg w r p
    | .allreduceRead => allreduceReadSeg w r p
    | _ => idleSeg (cta r p)
  next pc _ :=
    match pc with
    | .localWrite => .emitGroup (arrivePreEmit r p) [] (fun _ => .waitPre)
    | .waitPre =>
        .emitGroup (waitPreEmit r p) [] (fun _ => if p = 0 then .publish else .arrivePost)
    | .publish => if p = 0 then .emitGroup (publishEmit r) [] (fun _ => .pollPeer0) else .finish
    | .pollPeer0 => if p = 0 then .emitGroup (pollEmit r 0) [] (fun _ => .pollPeer1) else .finish
    | .pollPeer1 => if p = 0 then .emitGroup (pollEmit r 1) [] (fun _ => .arrivePost) else .finish
    | .arrivePost => .emitGroup (arrivePostEmit r p) [] (fun _ => .waitPost)
    | .waitPost => .emitGroup (waitPostEmit r p) [] (fun _ => .allreduceRead)
    | .allreduceRead => .finish

private noncomputable def dummyProgram (a : Agent) : AgentProgram PC where
  segment _ := idleSeg a
  next _ _ := .finish

private def gridRoster : Counter → Option (List Agent)
  | .rendezvous 0 => some [cta 0 0, cta 0 1]
  | .rendezvous 1 => some [cta 1 0, cta 1 1]
  | .rendezvous 2 => some [cta 0 0, cta 0 1]
  | .rendezvous 3 => some [cta 1 0, cta 1 1]
  | _ => none

/-- 2-rank, 2-CTA repaired protocol launch with `gridRank _ := 1`. -/
noncomputable def repairedLaunch (w : CellWrites) : Launch PC where
  program
    | .cta ⟨0, [0]⟩ => repProgram w 0 0
    | .cta ⟨0, [1]⟩ => repProgram w 0 1
    | .cta ⟨1, [0]⟩ => repProgram w 1 0
    | .cta ⟨1, [1]⟩ => repProgram w 1 1
    | a => dummyProgram a
  start
    | .cta ⟨0, [0]⟩ => some .localWrite
    | .cta ⟨0, [1]⟩ => some .localWrite
    | .cta ⟨1, [0]⟩ => some .localWrite
    | .cta ⟨1, [1]⟩ => some .localWrite
    | _ => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster := gridRoster
  cells := w

private theorem program_cta (w : CellWrites) (r p : Fin 2) :
    (repairedLaunch w).program (cta r p) = repProgram w r p := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem start_cta (w : CellWrites) (r p : Fin 2) :
    (repairedLaunch w).start (cta r p) = some .localWrite := by
  fin_cases r <;> fin_cases p <;> rfl

private theorem cta_inj {r1 p1 r2 p2 : Fin 2} (h : cta r1 p1 = cta r2 p2) :
    r1 = r2 ∧ p1 = p2 := by
  fin_cases r1 <;> fin_cases p1 <;> fin_cases r2 <;> fin_cases p2 <;> simp [cta] at h ⊢

private theorem start_eq_some_iff (w : CellWrites) (a : Agent) :
    ((repairedLaunch w).start a).isSome ↔ ∃ r p : Fin 2, a = cta r p := by
  constructor
  · intro h
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact ⟨0, 0, rfl⟩
      | 0, [1] => exact ⟨0, 1, rfl⟩
      | 1, [0] => exact ⟨1, 0, rfl⟩
      | 1, [1] => exact ⟨1, 1, rfl⟩
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 2) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 2) :: _
      | _ + 2, _ => simp [repairedLaunch] at h
    | rank _ | group _ _ | thread _ _ _ => simp [repairedLaunch] at h
  · rintro ⟨r, p, rfl⟩
    rw [start_cta]; rfl

/-! ### Reachable-state invariant -/

/-- Exact stage number (`0..15`) of CTA `p` on rank `r`, checking that its cursor
is in the unique canonical form for that stage. -/
private def AtStage (r p : Fin 2) (cur : Option (Cursor PC)) : Nat → Prop
  | 0 => cur = some (.ready .localWrite)
  | 1 => cur = some (.waiting (arrivePreEmit r p) [] (fun _ => .waitPre))
  | 2 => cur = some (.ready .waitPre)
  | 3 => cur = some (.waiting (waitPreEmit r p) [] (fun _ => if p = 0 then .publish else .arrivePost))
  | 4 => p = 0 ∧ cur = some (.ready .publish)
  | 5 => p = 0 ∧ cur = some (.waiting (publishEmit r) [] (fun _ => .pollPeer0))
  | 6 => p = 0 ∧ cur = some (.ready .pollPeer0)
  | 7 => p = 0 ∧ cur = some (.waiting (pollEmit r 0) [] (fun _ => .pollPeer1))
  | 8 => p = 0 ∧ cur = some (.ready .pollPeer1)
  | 9 => p = 0 ∧ cur = some (.waiting (pollEmit r 1) [] (fun _ => .arrivePost))
  | 10 => cur = some (.ready .arrivePost)
  | 11 => cur = some (.waiting (arrivePostEmit r p) [] (fun _ => .waitPost))
  | 12 => cur = some (.ready .waitPost)
  | 13 => cur = some (.waiting (waitPostEmit r p) [] (fun _ => .allreduceRead))
  | 14 => cur = some (.ready .allreduceRead)
  | 15 => cur = none
  | _ => False

/-- Exhaustive classification of occurrences produced by `repairedLaunch`. -/
private def LegalOcc (o : Occurrence) : Prop :=
  (∃ r p : Fin 2, o = .segment (cta r p) ∅ {reduceCell r.val p.val}) ∨
  (∃ r p : Fin 2, o = .segment (cta r p) ∅ ∅) ∨
  (∃ r p : Fin 2, o = .segment (cta r p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell r.val p.val}) ∨
  (∃ r p : Fin 2, o = .issued (cta r p) (arrivePreEmit r p)) ∨
  (∃ r p : Fin 2, o = .issued (cta r p) (waitPreEmit r p)) ∨
  (∃ r : Fin 2, o = .issued (cta r 0) (publishEmit r)) ∨
  (∃ r peer : Fin 2, o = .issued (cta r 0) (pollEmit r peer)) ∨
  (∃ r p : Fin 2, o = .issued (cta r p) (arrivePostEmit r p)) ∨
  (∃ r p : Fin 2, o = .issued (cta r p) (waitPostEmit r p))

private theorem legalOcc_issued_1 {o : Occurrence}
    (h : (∃ r p : Fin 2, o = .issued (cta r p) (arrivePreEmit r p)) ∨
         (∃ r p : Fin 2, o = .issued (cta r p) (waitPreEmit r p)) ∨
         (∃ r : Fin 2, o = .issued (cta r 0) (publishEmit r)) ∨
         (∃ r peer : Fin 2, o = .issued (cta r 0) (pollEmit r peer)) ∨
         (∃ r p : Fin 2, o = .issued (cta r p) (arrivePostEmit r p)) ∨
         (∃ r p : Fin 2, o = .issued (cta r p) (waitPostEmit r p))) : LegalOcc o :=
  Or.inr (Or.inr (Or.inr h))

private theorem legalOcc_issued_2 {o : Occurrence}
    (h : (∃ r peer : Fin 2, o = .issued (cta r 0) (pollEmit r peer)) ∨
         (∃ r p : Fin 2, o = .issued (cta r p) (arrivePostEmit r p)) ∨
         (∃ r p : Fin 2, o = .issued (cta r p) (waitPostEmit r p))) : LegalOcc o :=
  legalOcc_issued_1 (Or.inr (Or.inr (Or.inr h)))

/-- Main invariant over all runs of `repairedLaunch w` from any `init` satisfying
`FlagsZero init`. -/
private structure RepInv (s : Config PC) : Prop where
  pending_nil : s.pending = []
  other_pc : ∀ a, (∀ r p : Fin 2, a ≠ cta r p) → s.pc a = none
  stage : ∀ r p : Fin 2, ∃ n ≤ 15, AtStage r p (s.pc (cta r p)) n
  legal : ∀ o ∈ s.history, LegalOcc o
  -- Unique occurrence counts per CTA
  localWrite_at : ∀ r p : Fin 2, ∀ n, AtStage r p (s.pc (cta r p)) n →
    (n = 0 → ∀ i : Nat, s.history[i]? ≠ some (Occurrence.segment (cta r p) ∅ {reduceCell r.val p.val})) ∧
    (1 ≤ n → ∃ i : Nat, s.history[i]? = some (Occurrence.segment (cta r p) ∅ {reduceCell r.val p.val}) ∧
      ∀ j : Nat, s.history[j]? = some (Occurrence.segment (cta r p) ∅ {reduceCell r.val p.val}) → j = i)
  arrivePre_at : ∀ r p : Fin 2, ∀ n, AtStage r p (s.pc (cta r p)) n →
    (n ≤ 1 → ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (cta r p) (arrivePreEmit r p))) ∧
    (2 ≤ n → ∃ i : Nat, s.history[i]? = some (Occurrence.issued (cta r p) (arrivePreEmit r p)) ∧
      ∀ j : Nat, s.history[j]? = some (Occurrence.issued (cta r p) (arrivePreEmit r p)) → j = i)
  waitPre_at : ∀ r p : Fin 2, ∀ n, AtStage r p (s.pc (cta r p)) n →
    (n ≤ 3 → ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (cta r p) (waitPreEmit r p))) ∧
    (4 ≤ n → ∃ i : Nat, s.history[i]? = some (Occurrence.issued (cta r p) (waitPreEmit r p)) ∧
      (∀ q : Fin 2, ∃ a < i, s.history[a]? = some (Occurrence.issued (cta r q) (arrivePreEmit r q))) ∧
      ∀ j : Nat, s.history[j]? = some (Occurrence.issued (cta r p) (waitPreEmit r p)) → j = i)
  publish_at : ∀ r : Fin 2, ∀ n, AtStage r 0 (s.pc (cta r 0)) n →
    (n ≤ 5 → ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (cta r 0) (publishEmit r))) ∧
    (6 ≤ n → ∃ i : Nat, s.history[i]? = some (Occurrence.issued (cta r 0) (publishEmit r)) ∧
      (∃ w < i, s.history[w]? = some (Occurrence.issued (cta r 0) (waitPreEmit r 0))) ∧
      ∀ j : Nat, s.history[j]? = some (Occurrence.issued (cta r 0) (publishEmit r)) → j = i)
  flag_val : ∀ r : Fin 2, ∀ n, AtStage r 0 (s.pc (cta r 0)) n →
    s.mem.cell (flagCell r.val) = .of .nat (if 6 ≤ n then 1 else 0)
  poll_at : ∀ r peer : Fin 2, ∀ n, AtStage r 0 (s.pc (cta r 0)) n →
    (n < 8 + 2 * peer.val → ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (cta r 0) (pollEmit r peer))) ∧
    (8 + 2 * peer.val ≤ n → ∃ i : Nat, s.history[i]? = some (Occurrence.issued (cta r 0) (pollEmit r peer)) ∧
      (∃ pub < i, s.history[pub]? = some (Occurrence.issued (cta peer 0) (publishEmit peer))) ∧
      ∀ j : Nat, s.history[j]? = some (Occurrence.issued (cta r 0) (pollEmit r peer)) → j = i)
  arrivePost_at : ∀ r p : Fin 2, ∀ n, AtStage r p (s.pc (cta r p)) n →
    (n ≤ 11 → ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (cta r p) (arrivePostEmit r p))) ∧
    (12 ≤ n → ∃ i : Nat, s.history[i]? = some (Occurrence.issued (cta r p) (arrivePostEmit r p)) ∧
      (p = 0 → ∀ peer : Fin 2, ∃ pl < i, s.history[pl]? = some (Occurrence.issued (cta r 0) (pollEmit r peer))) ∧
      ∀ j : Nat, s.history[j]? = some (Occurrence.issued (cta r p) (arrivePostEmit r p)) → j = i)
  waitPost_at : ∀ r p : Fin 2, ∀ n, AtStage r p (s.pc (cta r p)) n →
    (n ≤ 13 → ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (cta r p) (waitPostEmit r p))) ∧
    (14 ≤ n → ∃ i : Nat, s.history[i]? = some (Occurrence.issued (cta r p) (waitPostEmit r p)) ∧
      (∀ q : Fin 2, ∃ a < i, s.history[a]? = some (Occurrence.issued (cta r q) (arrivePostEmit r q))) ∧
      ∀ j : Nat, s.history[j]? = some (Occurrence.issued (cta r p) (waitPostEmit r p)) → j = i)
  allreduce_at : ∀ r p : Fin 2, ∀ n, AtStage r p (s.pc (cta r p)) n →
    (n ≤ 14 → ∀ i : Nat, s.history[i]? ≠ some (Occurrence.segment (cta r p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell r.val p.val})) ∧
    (n = 15 → ∃ i : Nat, s.history[i]? = some (Occurrence.segment (cta r p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell r.val p.val}) ∧
      (∃ wp < i, s.history[wp]? = some (Occurrence.issued (cta r p) (waitPostEmit r p))) ∧
      ∀ j : Nat, s.history[j]? = some (Occurrence.segment (cta r p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell r.val p.val}) → j = i)
  -- Local program-order monotonicity: `localWrite < arrivePre`
  local_before_arrivePre : ∀ r p : Fin 2, ∀ i : Nat,
    s.history[i]? = some (Occurrence.issued (cta r p) (arrivePreEmit r p)) →
    ∃ lw < i, s.history[lw]? = some (Occurrence.segment (cta r p) ∅ {reduceCell r.val p.val})

private def stageOf : Option (Cursor PC) → Nat
  | some (.ready pc) =>
    match pc with
    | .localWrite => 0 | .waitPre => 2 | .publish => 4 | .pollPeer0 => 6
    | .pollPeer1 => 8 | .arrivePost => 10 | .waitPost => 12 | .allreduceRead => 14
  | none => 15
  | some (.waiting h _ _) =>
    match h.event with
    | .bump b => match b.counter with | .rendezvous k => if k < 2 then 1 else 11 | _ => 99
    | .wait c _ _ _ =>
      match c with
      | .rendezvous k => if k < 2 then 3 else 13
      | .word addr => match addr.space with | .global 0 => 7 | .global 1 => 9 | _ => 99
      | _ => 99
    | .access _ _ _ => 5
    | _ => 99

private theorem atStage_stageOf {r p : Fin 2} {cur : Option (Cursor PC)} {n : Nat}
    (hn : AtStage r p cur n) : stageOf cur = n := by
  match n with
  | 0 => rw [hn]; rfl
  | 1 => rw [hn]; fin_cases r <;> rfl
  | 2 => rw [hn]; rfl
  | 3 => rw [hn]; fin_cases r <;> rfl
  | 4 => rw [hn.2]; rfl
  | 5 => rw [hn.2]; rfl
  | 6 => rw [hn.2]; rfl
  | 7 => rw [hn.2]; rfl
  | 8 => rw [hn.2]; rfl
  | 9 => rw [hn.2]; rfl
  | 10 => rw [hn]; rfl
  | 11 => rw [hn]; fin_cases r <;> rfl
  | 12 => rw [hn]; rfl
  | 13 => rw [hn]; fin_cases r <;> rfl
  | 14 => rw [hn]; rfl
  | 15 => rw [hn]; rfl
  | _ + 16 => exact False.elim hn

private theorem atStage_unique {r p : Fin 2} {cur : Option (Cursor PC)} {n m : Nat}
    (hn : AtStage r p cur n) (hm : AtStage r p cur m) : n = m :=
  (atStage_stageOf hn).symm.trans (atStage_stageOf hm)

private theorem inv_init (w : CellWrites) (init : DistState) (hz : FlagsZero init) :
    RepInv ((repairedLaunch w).initial init) where
  pending_nil := rfl
  other_pc a ha := by
    simp only [Launch.initial]
    cases hs : (repairedLaunch w).start a with
    | none => rfl
    | some pc =>
      have ⟨r, p, hrp⟩ := (start_eq_some_iff w a).mp (by simp [hs])
      exact absurd hrp (ha r p)
  stage r p := ⟨0, by omega, by simp [Launch.initial, start_cta, AtStage]⟩
  legal _ h := nomatch h
  localWrite_at r p n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ => by simp [Launch.initial], fun h => by omega⟩
  arrivePre_at r p n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ _ => by simp [Launch.initial], fun h => by omega⟩
  waitPre_at r p n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ _ => by simp [Launch.initial], fun h => by omega⟩
  publish_at r n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ _ => by simp [Launch.initial], fun h => by omega⟩
  flag_val r n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; simpa [Launch.initial] using hz r
  poll_at r peer n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ _ => by simp [Launch.initial], fun h => by omega⟩
  arrivePost_at r p n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ _ => by simp [Launch.initial], fun h => by omega⟩
  waitPost_at r p n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ _ => by simp [Launch.initial], fun h => by omega⟩
  allreduce_at r p n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ _ => by simp [Launch.initial], fun h => by omega⟩
  local_before_arrivePre _ _ _ h := by simp [Launch.initial] at h

/-- Computable predicate matching a barrier arrival occurrence for `(a, c)`. -/
private def isBumpOcc (a : Agent) (c : Counter) : Occurrence → Bool
  | .issued a' e => match e.event with
    | .bump op => decide (a' = a ∧ op.counter = c)
    | _ => false
  | _ => false

private theorem isBumpOcc_pre_iff {o : Occurrence} (ho : LegalOcc o) (r q : Fin 2) :
    isBumpOcc (cta r q) (preBarrier r.val) o = true ↔
      o = .issued (cta r q) (arrivePreEmit r q) := by
  rcases ho with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
    ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩
  all_goals
    simp [isBumpOcc, arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
      arrivePostEmit, waitPostEmit, preBarrier, postBarrier]
    try (fin_cases r <;> fin_cases q <;> fin_cases r' <;> fin_cases p' <;>
      simp [cta])

private theorem isBumpOcc_post_iff {o : Occurrence} (ho : LegalOcc o) (r q : Fin 2) :
    isBumpOcc (cta r q) (postBarrier r.val) o = true ↔
      o = .issued (cta r q) (arrivePostEmit r q) := by
  rcases ho with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
    ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩
  all_goals
    simp [isBumpOcc, arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
      arrivePostEmit, waitPostEmit, preBarrier, postBarrier]
    try (fin_cases r <;> fin_cases q <;> fin_cases r' <;> fin_cases p' <;>
      simp [cta])

private theorem countP_le_one_of_unique {L : List Occurrence} {p : Occurrence → Bool}
    (huniq : ∀ a b : Nat, ∀ x y, L[a]? = some x → p x = true → L[b]? = some y → p y = true → a = b) :
    L.countP p ≤ 1 := by
  induction L with
  | nil => simp
  | cons hd tl ih =>
    rw [List.countP_cons]
    cases hp : p hd
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      exact ih (fun a b x y ha hx hb hy => by
        have := huniq (a + 1) (b + 1) x y (by simpa using ha) hx (by simpa using hb) hy
        omega)
    · have hzero : tl.countP p = 0 := by
        rw [List.countP_eq_zero]
        intro y hy hpy
        obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hy
        have := huniq 0 (k + 1) hd y rfl hp (by simpa using hk) hpy
        omega
      simp [hzero]

/-- Helper: in any history satisfying `RepInv`, a barrier counter `c ∈ {preBarrier r, postBarrier r}`
has `Counter.value _ trace c = (count of arrive(r,0)) + (count of arrive(r,1)) ≤ 2`,
and equals `2` iff both CTAs on rank `r` have already arrived. -/
private theorem counter_ge_two_pre {w : CellWrites} {s : Config PC} (hinv : RepInv s) (r : Fin 2)
    (hge : 2 ≤ Counter.value (repairedLaunch w).initialCount s.trace (preBarrier r.val)) :
    ∀ q : Fin 2, ∃ a < s.history.length,
      s.history[a]? = some (Occurrence.issued (cta r q) (arrivePreEmit r q)) := by
  have hcount : ∀ (L : List Occurrence),
      (∀ o ∈ L, LegalOcc o) →
      Counter.value (repairedLaunch w).initialCount (L.filterMap Occurrence.event?) (preBarrier r.val) =
        L.countP (isBumpOcc (cta r 0) (preBarrier r.val)) +
        L.countP (isBumpOcc (cta r 1) (preBarrier r.val)) := by
    intro L hL
    induction L using List.reverseRecOn with
    | nil =>
      fin_cases r <;> rfl
    | append_singleton xs x ih =>
      have hxs : ∀ o ∈ xs, LegalOcc o := fun o ho => hL o (List.mem_append_left _ ho)
      have hx : LegalOcc x := hL x (List.mem_append_right _ (List.mem_singleton_self _))
      have hfm : (xs ++ [x]).filterMap Occurrence.event? =
          xs.filterMap Occurrence.event? ++ [x].filterMap Occurrence.event? := by
        simp [List.filterMap_append]
      rw [hfm, List.countP_append, List.countP_append]
      rcases hx with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
        ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩
      · rw [show [Occurrence.segment (cta r' p') ∅ {reduceCell r'.val p'.val}].filterMap Occurrence.event? = [] from rfl,
          List.append_nil, ih hxs]; simp [isBumpOcc]
      · rw [show [Occurrence.segment (cta r' p') ∅ ∅].filterMap Occurrence.event? = [] from rfl,
          List.append_nil, ih hxs]; simp [isBumpOcc]
      · rw [show [Occurrence.segment (cta r' p') {reduceCell 0 p'.val, reduceCell 1 p'.val} {outCell r'.val p'.val}].filterMap Occurrence.event? = [] from rfl,
          List.append_nil, ih hxs]; simp [isBumpOcc]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change (if preBarrier r'.val = preBarrier r.val then
          Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (preBarrier r.val) + 1
          else Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (preBarrier r.val)) = _
        rw [ih hxs]
        fin_cases r <;> fin_cases r' <;> fin_cases p' <;>
          simp [preBarrier, arrivePreEmit, isBumpOcc, cta] <;> omega
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (preBarrier r.val) = _
        rw [ih hxs]; simp [waitPreEmit, isBumpOcc]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (preBarrier r.val) = _
        rw [ih hxs]; simp [publishEmit, isBumpOcc]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (preBarrier r.val) = _
        rw [ih hxs]; simp [pollEmit, isBumpOcc]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change (if postBarrier r'.val = preBarrier r.val then _ else
          Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (preBarrier r.val)) = _
        rw [ih hxs]; fin_cases r <;> fin_cases r' <;> fin_cases p' <;>
          simp [preBarrier, postBarrier, arrivePostEmit, isBumpOcc, cta]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (preBarrier r.val) = _
        rw [ih hxs]; simp [waitPostEmit, isBumpOcc]
  have hle1 : ∀ q : Fin 2, s.history.countP (isBumpOcc (cta r q) (preBarrier r.val)) ≤ 1 := by
    intro q
    obtain ⟨n, _, hn⟩ := hinv.stage r q
    have ha := hinv.arrivePre_at r q n hn
    by_cases h2 : 2 ≤ n
    · obtain ⟨i, _, huniq⟩ := ha.2 h2
      refine countP_le_one_of_unique (fun a b x y ha' hx hb' hy => ?_)
      have hx_eq := (isBumpOcc_pre_iff (hinv.legal x (List.mem_of_getElem? ha')) r q).mp hx
      have hy_eq := (isBumpOcc_pre_iff (hinv.legal y (List.mem_of_getElem? hb')) r q).mp hy
      exact (huniq a (hx_eq ▸ ha')).trans (huniq b (hy_eq ▸ hb')).symm
    · have hzero : s.history.countP (isBumpOcc (cta r q) (preBarrier r.val)) = 0 := by
        rw [List.countP_eq_zero]
        intro y hy hpy
        have hy_eq := (isBumpOcc_pre_iff (hinv.legal y hy) r q).mp hpy
        obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hy
        exact ha.1 (by omega) k (hy_eq ▸ hk)
      omega
  rw [Machine.trace, hcount s.history hinv.legal] at hge
  have hc0 := hle1 0
  have hc1 := hle1 1
  intro q
  have hpos : 0 < s.history.countP (isBumpOcc (cta r q) (preBarrier r.val)) := by
    fin_cases q
    · exact (by omega : 0 < s.history.countP (isBumpOcc (cta r 0) (preBarrier r.val)))
    · exact (by omega : 0 < s.history.countP (isBumpOcc (cta r 1) (preBarrier r.val)))
  obtain ⟨y, hy, hyeq⟩ := List.countP_pos_iff.mp hpos
  have hy' : y = .issued (cta r q) (arrivePreEmit r q) :=
    (isBumpOcc_pre_iff (hinv.legal y hy) r q).mp hyeq
  subst hy'
  obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hy
  exact ⟨k, (List.getElem?_eq_some_iff.mp hk).1, hk⟩

private theorem counter_ge_two_post {w : CellWrites} {s : Config PC} (hinv : RepInv s) (r : Fin 2)
    (hge : 2 ≤ Counter.value (repairedLaunch w).initialCount s.trace (postBarrier r.val)) :
    ∀ q : Fin 2, ∃ a < s.history.length,
      s.history[a]? = some (Occurrence.issued (cta r q) (arrivePostEmit r q)) := by
  have hcount : ∀ (L : List Occurrence),
      (∀ o ∈ L, LegalOcc o) →
      Counter.value (repairedLaunch w).initialCount (L.filterMap Occurrence.event?) (postBarrier r.val) =
        L.countP (isBumpOcc (cta r 0) (postBarrier r.val)) +
        L.countP (isBumpOcc (cta r 1) (postBarrier r.val)) := by
    intro L hL
    induction L using List.reverseRecOn with
    | nil =>
      fin_cases r <;> rfl
    | append_singleton xs x ih =>
      have hxs : ∀ o ∈ xs, LegalOcc o := fun o ho => hL o (List.mem_append_left _ ho)
      have hx : LegalOcc x := hL x (List.mem_append_right _ (List.mem_singleton_self _))
      have hfm : (xs ++ [x]).filterMap Occurrence.event? =
          xs.filterMap Occurrence.event? ++ [x].filterMap Occurrence.event? := by
        simp [List.filterMap_append]
      rw [hfm, List.countP_append, List.countP_append]
      rcases hx with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
        ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩
      · rw [show [Occurrence.segment (cta r' p') ∅ {reduceCell r'.val p'.val}].filterMap Occurrence.event? = [] from rfl,
          List.append_nil, ih hxs]; simp [isBumpOcc]
      · rw [show [Occurrence.segment (cta r' p') ∅ ∅].filterMap Occurrence.event? = [] from rfl,
          List.append_nil, ih hxs]; simp [isBumpOcc]
      · rw [show [Occurrence.segment (cta r' p') {reduceCell 0 p'.val, reduceCell 1 p'.val} {outCell r'.val p'.val}].filterMap Occurrence.event? = [] from rfl,
          List.append_nil, ih hxs]; simp [isBumpOcc]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change (if preBarrier r'.val = postBarrier r.val then _ else
          Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (postBarrier r.val)) = _
        rw [ih hxs]; fin_cases r <;> fin_cases r' <;> fin_cases p' <;>
          simp [preBarrier, postBarrier, arrivePreEmit, isBumpOcc, cta]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (postBarrier r.val) = _
        rw [ih hxs]; simp [waitPreEmit, isBumpOcc]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (postBarrier r.val) = _
        rw [ih hxs]; simp [publishEmit, isBumpOcc]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (postBarrier r.val) = _
        rw [ih hxs]; simp [pollEmit, isBumpOcc]
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change (if postBarrier r'.val = postBarrier r.val then
          Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (postBarrier r.val) + 1
          else Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (postBarrier r.val)) = _
        rw [ih hxs]
        fin_cases r <;> fin_cases r' <;> fin_cases p' <;>
          simp [postBarrier, arrivePostEmit, isBumpOcc, cta] <;> omega
      · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, Counter.value,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        change Counter.value (repairedLaunch w).initialCount (xs.filterMap Occurrence.event?) (postBarrier r.val) = _
        rw [ih hxs]; simp [waitPostEmit, isBumpOcc]
  have hle1 : ∀ q : Fin 2, s.history.countP (isBumpOcc (cta r q) (postBarrier r.val)) ≤ 1 := by
    intro q
    obtain ⟨n, _, hn⟩ := hinv.stage r q
    have ha := hinv.arrivePost_at r q n hn
    by_cases h12 : 12 ≤ n
    · obtain ⟨i, _, _, huniq⟩ := ha.2 h12
      refine countP_le_one_of_unique (fun a b x y ha' hx hb' hy => ?_)
      have hx_eq := (isBumpOcc_post_iff (hinv.legal x (List.mem_of_getElem? ha')) r q).mp hx
      have hy_eq := (isBumpOcc_post_iff (hinv.legal y (List.mem_of_getElem? hb')) r q).mp hy
      exact (huniq a (hx_eq ▸ ha')).trans (huniq b (hy_eq ▸ hb')).symm
    · have hzero : s.history.countP (isBumpOcc (cta r q) (postBarrier r.val)) = 0 := by
        rw [List.countP_eq_zero]
        intro y hy hpy
        have hy_eq := (isBumpOcc_post_iff (hinv.legal y hy) r q).mp hpy
        obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hy
        exact ha.1 (by omega) k (hy_eq ▸ hk)
      omega
  rw [Machine.trace, hcount s.history hinv.legal] at hge
  have hc0 := hle1 0
  have hc1 := hle1 1
  intro q
  have hpos : 0 < s.history.countP (isBumpOcc (cta r q) (postBarrier r.val)) := by
    fin_cases q
    · exact (by omega : 0 < s.history.countP (isBumpOcc (cta r 0) (postBarrier r.val)))
    · exact (by omega : 0 < s.history.countP (isBumpOcc (cta r 1) (postBarrier r.val)))
  obtain ⟨y, hy, hyeq⟩ := List.countP_pos_iff.mp hpos
  have hy' : y = .issued (cta r q) (arrivePostEmit r q) :=
    (isBumpOcc_post_iff (hinv.legal y hy) r q).mp hyeq
  subst hy'
  obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hy
  exact ⟨k, (List.getElem?_eq_some_iff.mp hk).1, hk⟩

private theorem getElem?_append_singleton_eq {α : Type} {xs : List α} {x y : α} {j : Nat}
    (h : (xs ++ [x])[j]? = some y) :
    (j < xs.length ∧ xs[j]? = some y) ∨ (j = xs.length ∧ y = x) := by
  by_cases hj : j < xs.length
  · left; exact ⟨hj, by simpa [List.getElem?_append_left hj] using h⟩
  · right
    have hge : xs.length ≤ j := by omega
    rw [List.getElem?_append_right hge] at h
    cases hj' : j - xs.length with
    | zero =>
      rw [hj'] at h; simp at h; exact ⟨by omega, h.symm⟩
    | succ k =>
      rw [hj'] at h; simp at h

private theorem inv_step {w : CellWrites} {s t : Config PC} {c : Choice}
    (hinv : RepInv s) (hstep : step (repairedLaunch w) s c t) : RepInv t := by
  cases hstep with
  | @deliver pre _ _ _ _ outstanding =>
    rw [hinv.pending_nil] at outstanding
    cases pre <;> simp at outstanding
  | @segment a pc seg mem atPC code owner access success =>
    -- Identify actor as `cta r p`
    have hact : ∃ r p : Fin 2, a = cta r p := by
      by_contra hno
      push Not at hno
      rw [hinv.other_pc a hno] at atPC
      cases atPC
    obtain ⟨r, p, rfl⟩ := hact
    obtain ⟨n, hn_le, hn_at⟩ := hinv.stage r p
    rw [program_cta] at code
    have hpc_eq : s.pc (cta r p) = some (.ready pc) := atPC
    -- Helper to update stage of `(r, p)` to `n + 1` with appended occurrence `occ`
    -- Case split on `n` (only even stages `0, 2, 4, 6, 8, 10, 12, 14` have `.ready`)
    have hseg_cases :
        (n = 0 ∧ pc = .localWrite) ∨ (n = 2 ∧ pc = .waitPre) ∨
        (n = 4 ∧ p = 0 ∧ pc = .publish) ∨ (n = 6 ∧ p = 0 ∧ pc = .pollPeer0) ∨
        (n = 8 ∧ p = 0 ∧ pc = .pollPeer1) ∨ (n = 10 ∧ pc = .arrivePost) ∨
        (n = 12 ∧ pc = .waitPost) ∨ (n = 14 ∧ pc = .allreduceRead) := by
      interval_cases n <;> simp only [AtStage, hpc_eq] at hn_at <;>
        first | (rcases hn_at with ⟨hp, h⟩; injection h with h'; cases h' <;> simp [hp])
              | (injection hn_at with h'; cases h' <;> simp)
              | cases hn_at
              | exact False.elim hn_at
    -- Show every cell `flagCell r'` is unchanged by any segment step
    have hflag_pres : ∀ r' : Fin 2, mem.cell (flagCell r'.val) = s.mem.cell (flagCell r'.val) := by
      intro r'
      subst code
      rcases hseg_cases with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
        ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
      · simp [repProgram, localStoreSeg] at success; subst success
        rw [writeLocalCell_cell s.mem r p "symm_reduce_buffer" p.val _ (by fin_cases r <;> fin_cases p <;> rfl)]
        simp [flagCell]
      · simp [repProgram, idleSeg] at success; subst success; rfl
      · simp [repProgram, idleSeg] at success; subst success; rfl
      · simp [repProgram, idleSeg] at success; subst success; rfl
      · simp [repProgram, idleSeg] at success; subst success; rfl
      · simp [repProgram, idleSeg] at success; subst success; rfl
      · simp [repProgram, idleSeg] at success; subst success; rfl
      · simp [repProgram, allreduceReadSeg] at success; subst success
        rw [writeLocalCell_cell s.mem r p "symm_output_buffer" p.val _ (by fin_cases r <;> fin_cases p <;> rfl)]
        simp [flagCell]
    -- Next cursor and appended occurrence
    have hstep_n : AtStage r p (((repairedLaunch w).program (cta r p)).next pc s.mem).cursor (n + 1) := by
      rw [program_cta]
      rcases hseg_cases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ |
        ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
        simp [repProgram, Next.cursor, AtStage]
    have hocc_legal : LegalOcc (.segment (cta r p) (seg.reads s.mem) (seg.writes s.mem)) := by
      subst code
      rcases hseg_cases with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
        ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
      · exact Or.inl ⟨r, p, rfl⟩
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨r, p, rfl⟩))
    have hnew_stage : ∀ r' p' : Fin 2, ∃ m ≤ 15,
        AtStage r' p' (Function.update s.pc (cta r p) (((repairedLaunch w).program (cta r p)).next pc s.mem).cursor (cta r' p')) m := by
      intro r' p'
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq
        refine ⟨n + 1, by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
          ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega, ?_⟩
        simpa [Function.update_self] using hstep_n
      · rw [Function.update_of_ne heq]
        exact hinv.stage r' p'
    have hstage_eq : ∀ r' p' : Fin 2, ∀ m,
        AtStage r' p' (Function.update s.pc (cta r p) (((repairedLaunch w).program (cta r p)).next pc s.mem).cursor (cta r' p')) m →
        (r = r' ∧ p = p' ∧ m = n + 1) ∨ ((r' ≠ r ∨ p' ≠ p) ∧ AtStage r' p' (s.pc (cta r' p')) m) := by
      intro r' p' m hm
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq
        rw [Function.update_self] at hm
        exact Or.inl ⟨rfl, rfl, atStage_unique hm hstep_n⟩
      · rw [Function.update_of_ne heq] at hm
        have hne : r' ≠ r ∨ p' ≠ p := by
          by_contra h; push Not at h; exact heq (by rw [h.1, h.2])
        exact Or.inr ⟨hne, hm⟩
    have hseg_ne_issued : ∀ a' e',
        Occurrence.segment (cta r p) (seg.reads s.mem) (seg.writes s.mem) ≠ .issued a' e' :=
      fun _ _ h => by cases h
    have hseg_lw_iff : ∀ r' p' : Fin 2,
        Occurrence.segment (cta r p) (seg.reads s.mem) (seg.writes s.mem) =
          .segment (cta r' p') ∅ {reduceCell r'.val p'.val} ↔
        (r' = r ∧ p' = p ∧ n = 0) := by
      intro r' p'
      subst code
      constructor
      · intro h
        rcases hseg_cases with ⟨rfl, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
          ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
        · simp only [repProgram, localStoreSeg, Occurrence.segment.injEq] at h
          obtain ⟨rfl, rfl⟩ := cta_inj h.1
          exact ⟨rfl, rfl, rfl⟩
        all_goals
          simp only [repProgram, idleSeg, allreduceReadSeg, Occurrence.segment.injEq] at h
          have hw := congrArg (reduceCell r'.val p'.val ∈ ·) h.2.2
          simp [reduceCell, outCell] at hw
      · rintro ⟨rfl, rfl, rfl⟩
        rcases hseg_cases with ⟨_, rfl⟩ | ⟨h, _⟩ | ⟨h, _, _⟩ | ⟨h, _, _⟩ |
          ⟨h, _, _⟩ | ⟨h, _⟩ | ⟨h, _⟩ | ⟨h, _⟩
        · rfl
        all_goals omega
    have hseg_ar_iff : ∀ r' p' : Fin 2,
        Occurrence.segment (cta r p) (seg.reads s.mem) (seg.writes s.mem) =
          .segment (cta r' p') {reduceCell 0 p'.val, reduceCell 1 p'.val} {outCell r'.val p'.val} ↔
        (r' = r ∧ p' = p ∧ n = 14) := by
      intro r' p'
      subst code
      constructor
      · intro h
        rcases hseg_cases with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
          ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨rfl, rfl⟩
        case inr.inr.inr.inr.inr.inr.inr =>
          simp only [repProgram, allreduceReadSeg, Occurrence.segment.injEq] at h
          obtain ⟨rfl, rfl⟩ := cta_inj h.1
          exact ⟨rfl, rfl, rfl⟩
        all_goals
          simp only [repProgram, localStoreSeg, idleSeg, Occurrence.segment.injEq] at h
          have hw := congrArg (outCell r'.val p'.val ∈ ·) h.2.2
          simp [reduceCell, outCell] at hw
      · rintro ⟨rfl, rfl, rfl⟩
        rcases hseg_cases with ⟨h, _⟩ | ⟨h, _⟩ | ⟨h, _, _⟩ | ⟨h, _, _⟩ |
          ⟨h, _, _⟩ | ⟨h, _⟩ | ⟨h, _⟩ | ⟨_, rfl⟩
        case inr.inr.inr.inr.inr.inr.inr => rfl
        all_goals omega
    refine
      { pending_nil := hinv.pending_nil
        other_pc := fun a' ha' => by
          dsimp only
          rw [Function.update_of_ne (ha' r p)]
          exact hinv.other_pc a' ha'
        stage := hnew_stage
        legal := fun o ho => by
          simp only [List.mem_append, List.mem_singleton] at ho
          exact ho.elim (hinv.legal o) (fun h => h ▸ hocc_legal)
        localWrite_at := fun r' p' m hm => by
          rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨hne, hprev⟩
          · constructor
            · intro h; omega
            · intro _
              by_cases hn0 : n = 0
              · subst hn0
                have hseg0 := (hseg_lw_iff r p).mpr ⟨rfl, rfl, rfl⟩
                refine ⟨s.history.length, by simp [hseg0], fun j hj => ?_⟩
                rcases getElem?_append_singleton_eq hj with ⟨_, hprev⟩ | ⟨rfl, _⟩
                · exact absurd hprev ((hinv.localWrite_at r p 0 hn_at).1 rfl j)
                · rfl
              · obtain ⟨i, hi, huniq⟩ := (hinv.localWrite_at r p n hn_at).2 (by omega)
                have hi_lt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun j hj => ?_⟩
                rcases getElem?_append_singleton_eq hj with ⟨_, hprev⟩ | ⟨_, hEq⟩
                · exact huniq j hprev
                · exact absurd ((hseg_lw_iff r p).mp hEq.symm).2.2 hn0
          · have hprev_lw := hinv.localWrite_at r' p' m hprev
            have hne_seg : Occurrence.segment (cta r p) (seg.reads s.mem) (seg.writes s.mem) ≠
                .segment (cta r' p') ∅ {reduceCell r'.val p'.val} := fun h => by
              obtain ⟨rfl, rfl, _⟩ := (hseg_lw_iff r' p').mp h; exact hne.elim (· rfl) (· rfl)
            refine ⟨fun hm0 i hi => ?_, fun hm1 => ?_⟩
            · rcases getElem?_append_singleton_eq hi with ⟨_, hp⟩ | ⟨_, hEq⟩
              · exact hprev_lw.1 hm0 i hp
              · exact hne_seg hEq.symm
            · obtain ⟨i, hi, huniq⟩ := hprev_lw.2 hm1
              have hi_lt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
              refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨_, hEq⟩
              · exact huniq j hp
              · exact absurd hEq.symm hne_seg
        arrivePre_at := fun r' p' m hm => by
          have hprev_m : ∃ m0, AtStage r' p' (s.pc (cta r' p')) m0 ∧ (m ≤ 1 ↔ m0 ≤ 1) ∧ (2 ≤ m ↔ 2 ≤ m0) := by
            rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨_, hp⟩
            · exact ⟨n, hn_at, by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega,
                by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega⟩
            · exact ⟨m, hp, Iff.rfl, Iff.rfl⟩
          obtain ⟨m0, hm0, hle, hge⟩ := hprev_m
          have hp := hinv.arrivePre_at r' p' m0 hm0
          refine ⟨fun h i hi => ?_, fun h => ?_⟩
          · rcases getElem?_append_singleton_eq hi with ⟨_, h1⟩ | ⟨_, h2⟩
            · exact hp.1 (hle.mp h) i h1
            · exact hseg_ne_issued _ _ h2.symm
          · obtain ⟨i, hi, huniq⟩ := hp.2 (hge.mp h)
            have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
            refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun j hj => ?_⟩
            rcases getElem?_append_singleton_eq hj with ⟨_, h1⟩ | ⟨_, h2⟩
            · exact huniq j h1
            · exact absurd h2.symm (hseg_ne_issued _ _)
        waitPre_at := fun r' p' m hm => by
          have hprev_m : ∃ m0, AtStage r' p' (s.pc (cta r' p')) m0 ∧ (m ≤ 3 ↔ m0 ≤ 3) ∧ (4 ≤ m ↔ 4 ≤ m0) := by
            rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨_, hp⟩
            · exact ⟨n, hn_at, by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega,
                by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega⟩
            · exact ⟨m, hp, Iff.rfl, Iff.rfl⟩
          obtain ⟨m0, hm0, hle, hge⟩ := hprev_m
          have hp := hinv.waitPre_at r' p' m0 hm0
          refine ⟨fun h i hi => ?_, fun h => ?_⟩
          · rcases getElem?_append_singleton_eq hi with ⟨_, h1⟩ | ⟨_, h2⟩
            · exact hp.1 (hle.mp h) i h1
            · exact hseg_ne_issued _ _ h2.symm
          · obtain ⟨i, hi, harr, huniq⟩ := hp.2 (hge.mp h)
            have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
            refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun q => ?_, fun j hj => ?_⟩
            · obtain ⟨a, ha_lt, ha⟩ := harr q
              exact ⟨a, ha_lt, by simp [List.getElem?_append_left (lt_trans ha_lt hi_lt), ha]⟩
            · rcases getElem?_append_singleton_eq hj with ⟨_, h1⟩ | ⟨_, h2⟩
              · exact huniq j h1
              · exact absurd h2.symm (hseg_ne_issued _ _)
        publish_at := fun r' m hm => by
          have hprev_m : ∃ m0, AtStage r' 0 (s.pc (cta r' 0)) m0 ∧ (m ≤ 5 ↔ m0 ≤ 5) ∧ (6 ≤ m ↔ 6 ≤ m0) := by
            rcases hstage_eq r' 0 m hm with ⟨rfl, rfl, rfl⟩ | ⟨_, hp⟩
            · exact ⟨n, hn_at, by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega,
                by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega⟩
            · exact ⟨m, hp, Iff.rfl, Iff.rfl⟩
          obtain ⟨m0, hm0, hle, hge⟩ := hprev_m
          have hp := hinv.publish_at r' m0 hm0
          refine ⟨fun h i hi => ?_, fun h => ?_⟩
          · rcases getElem?_append_singleton_eq hi with ⟨_, h1⟩ | ⟨_, h2⟩
            · exact hp.1 (hle.mp h) i h1
            · exact hseg_ne_issued _ _ h2.symm
          · obtain ⟨i, hi, ⟨wp, hwp_lt, hwp⟩, huniq⟩ := hp.2 (hge.mp h)
            have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
            refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi],
              ⟨wp, hwp_lt, by simp [List.getElem?_append_left (lt_trans hwp_lt hi_lt), hwp]⟩, fun j hj => ?_⟩
            rcases getElem?_append_singleton_eq hj with ⟨_, h1⟩ | ⟨_, h2⟩
            · exact huniq j h1
            · exact absurd h2.symm (hseg_ne_issued _ _)
        flag_val := fun r' m hm => by
          rw [hflag_pres r']
          rcases hstage_eq r' 0 m hm with ⟨rfl, rfl, rfl⟩ | ⟨_, hp⟩
          · rw [hinv.flag_val r n hn_at]
            rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
              ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp
          · exact hinv.flag_val r' m hp
        poll_at := fun r' peer m hm => by
          have hprev_m : ∃ m0, AtStage r' 0 (s.pc (cta r' 0)) m0 ∧
              (m < 8 + 2 * peer.val ↔ m0 < 8 + 2 * peer.val) ∧
              (8 + 2 * peer.val ≤ m ↔ 8 + 2 * peer.val ≤ m0) := by
            rcases hstage_eq r' 0 m hm with ⟨rfl, rfl, rfl⟩ | ⟨_, hp⟩
            · exact ⟨n, hn_at, by fin_cases peer <;> (rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega),
                by fin_cases peer <;> (rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega)⟩
            · exact ⟨m, hp, Iff.rfl, Iff.rfl⟩
          obtain ⟨m0, hm0, hlt, hge⟩ := hprev_m
          have hp := hinv.poll_at r' peer m0 hm0
          refine ⟨fun h i hi => ?_, fun h => ?_⟩
          · rcases getElem?_append_singleton_eq hi with ⟨_, h1⟩ | ⟨_, h2⟩
            · exact hp.1 (hlt.mp h) i h1
            · exact hseg_ne_issued _ _ h2.symm
          · obtain ⟨i, hi, ⟨pub, hpub_lt, hpub⟩, huniq⟩ := hp.2 (hge.mp h)
            have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
            refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi],
              ⟨pub, hpub_lt, by simp [List.getElem?_append_left (lt_trans hpub_lt hi_lt), hpub]⟩, fun j hj => ?_⟩
            rcases getElem?_append_singleton_eq hj with ⟨_, h1⟩ | ⟨_, h2⟩
            · exact huniq j h1
            · exact absurd h2.symm (hseg_ne_issued _ _)
        arrivePost_at := fun r' p' m hm => by
          have hprev_m : ∃ m0, AtStage r' p' (s.pc (cta r' p')) m0 ∧ (m ≤ 11 ↔ m0 ≤ 11) ∧ (12 ≤ m ↔ 12 ≤ m0) := by
            rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨_, hp⟩
            · exact ⟨n, hn_at, by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega,
                by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega⟩
            · exact ⟨m, hp, Iff.rfl, Iff.rfl⟩
          obtain ⟨m0, hm0, hle, hge⟩ := hprev_m
          have hp := hinv.arrivePost_at r' p' m0 hm0
          refine ⟨fun h i hi => ?_, fun h => ?_⟩
          · rcases getElem?_append_singleton_eq hi with ⟨_, h1⟩ | ⟨_, h2⟩
            · exact hp.1 (hle.mp h) i h1
            · exact hseg_ne_issued _ _ h2.symm
          · obtain ⟨i, hi, hpl, huniq⟩ := hp.2 (hge.mp h)
            have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
            refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun hp0 peer => ?_, fun j hj => ?_⟩
            · obtain ⟨pl, hpl_lt, hpl_eq⟩ := hpl hp0 peer
              exact ⟨pl, hpl_lt, by simp [List.getElem?_append_left (lt_trans hpl_lt hi_lt), hpl_eq]⟩
            · rcases getElem?_append_singleton_eq hj with ⟨_, h1⟩ | ⟨_, h2⟩
              · exact huniq j h1
              · exact absurd h2.symm (hseg_ne_issued _ _)
        waitPost_at := fun r' p' m hm => by
          have hprev_m : ∃ m0, AtStage r' p' (s.pc (cta r' p')) m0 ∧ (m ≤ 13 ↔ m0 ≤ 13) ∧ (14 ≤ m ↔ 14 ≤ m0) := by
            rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨_, hp⟩
            · exact ⟨n, hn_at, by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega,
                by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega⟩
            · exact ⟨m, hp, Iff.rfl, Iff.rfl⟩
          obtain ⟨m0, hm0, hle, hge⟩ := hprev_m
          have hp := hinv.waitPost_at r' p' m0 hm0
          refine ⟨fun h i hi => ?_, fun h => ?_⟩
          · rcases getElem?_append_singleton_eq hi with ⟨_, h1⟩ | ⟨_, h2⟩
            · exact hp.1 (hle.mp h) i h1
            · exact hseg_ne_issued _ _ h2.symm
          · obtain ⟨i, hi, harr, huniq⟩ := hp.2 (hge.mp h)
            have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
            refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun q => ?_, fun j hj => ?_⟩
            · obtain ⟨a, ha_lt, ha⟩ := harr q
              exact ⟨a, ha_lt, by simp [List.getElem?_append_left (lt_trans ha_lt hi_lt), ha]⟩
            · rcases getElem?_append_singleton_eq hj with ⟨_, h1⟩ | ⟨_, h2⟩
              · exact huniq j h1
              · exact absurd h2.symm (hseg_ne_issued _ _)
        allreduce_at := fun r' p' m hm => by
          rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨hne, hprev⟩
          · by_cases hn14 : n = 14
            · subst hn14
              have hseg14 := (hseg_ar_iff r p).mpr ⟨rfl, rfl, rfl⟩
              refine ⟨fun h => by omega, fun _ => ?_⟩
              obtain ⟨wp, hwp, _, _⟩ := (hinv.waitPost_at r p 14 hn_at).2 (by omega)
              have hwp_lt := (List.getElem?_eq_some_iff.mp hwp).1
              refine ⟨s.history.length, by simp [hseg14],
                ⟨wp, hwp_lt, by simp [List.getElem?_append_left hwp_lt, hwp]⟩, fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨rfl, _⟩
              · exact absurd hp ((hinv.allreduce_at r p 14 hn_at).1 (by omega) j)
              · rfl
            · have hlt14 : n + 1 ≤ 14 := by
                rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
                  ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega
              refine ⟨fun _ i hi => ?_, fun h => by omega⟩
              rcases getElem?_append_singleton_eq hi with ⟨_, hp⟩ | ⟨_, hEq⟩
              · exact (hinv.allreduce_at r p n hn_at).1 (by omega) i hp
              · exact hn14 ((hseg_ar_iff r p).mp hEq.symm).2.2
          · have hprev_ar := hinv.allreduce_at r' p' m hprev
            have hne_seg : Occurrence.segment (cta r p) (seg.reads s.mem) (seg.writes s.mem) ≠
                .segment (cta r' p') {reduceCell 0 p'.val, reduceCell 1 p'.val} {outCell r'.val p'.val} := fun h => by
              obtain ⟨rfl, rfl, _⟩ := (hseg_ar_iff r' p').mp h; exact hne.elim (· rfl) (· rfl)
            refine ⟨fun h i hi => ?_, fun h => ?_⟩
            · rcases getElem?_append_singleton_eq hi with ⟨_, hp⟩ | ⟨_, hEq⟩
              · exact hprev_ar.1 h i hp
              · exact hne_seg hEq.symm
            · obtain ⟨i, hi, ⟨wp, hwp_lt, hwp⟩, huniq⟩ := hprev_ar.2 h
              have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
              refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi],
                ⟨wp, hwp_lt, by simp [List.getElem?_append_left (lt_trans hwp_lt hi_lt), hwp]⟩, fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨_, hEq⟩
              · exact huniq j hp
              · exact absurd hEq.symm hne_seg
        local_before_arrivePre := fun r' p' i hi => by
          rcases getElem?_append_singleton_eq hi with ⟨hi_lt, hp⟩ | ⟨_, hEq⟩
          · obtain ⟨lw, hlw_lt, hlw⟩ := hinv.local_before_arrivePre r' p' i hp
            exact ⟨lw, hlw_lt, by simp [List.getElem?_append_left (lt_trans hlw_lt hi_lt), hlw]⟩
          · exact absurd hEq.symm (hseg_ne_issued _ _) }
  | @fire a h t_1 k _ _ atPC owned events =>
    have hact : ∃ r p : Fin 2, a = cta r p := by
      by_contra hno
      push Not at hno
      rw [hinv.other_pc a hno] at atPC
      cases atPC
    obtain ⟨r, p, rfl⟩ := hact
    obtain ⟨n, hn_le, hn_at⟩ := hinv.stage r p
    have hpc_eq : s.pc (cta r p) = some (.waiting h t_1 k) := atPC
    -- Only odd stages `1, 3, 5, 7, 9, 11, 13` have `.waiting`
    have hfire_cases :
        (n = 1 ∧ h = arrivePreEmit r p ∧ t_1 = [] ∧ k = fun _ => .waitPre) ∨
        (n = 3 ∧ h = waitPreEmit r p ∧ t_1 = [] ∧ k = fun _ => if p = 0 then .publish else .arrivePost) ∨
        (n = 5 ∧ p = 0 ∧ h = publishEmit r ∧ t_1 = [] ∧ k = fun _ => .pollPeer0) ∨
        (n = 7 ∧ p = 0 ∧ h = pollEmit r 0 ∧ t_1 = [] ∧ k = fun _ => .pollPeer1) ∨
        (n = 9 ∧ p = 0 ∧ h = pollEmit r 1 ∧ t_1 = [] ∧ k = fun _ => .arrivePost) ∨
        (n = 11 ∧ h = arrivePostEmit r p ∧ t_1 = [] ∧ k = fun _ => .waitPost) ∨
        (n = 13 ∧ h = waitPostEmit r p ∧ t_1 = [] ∧ k = fun _ => .allreduceRead) := by
      interval_cases n <;> simp only [AtStage, hpc_eq] at hn_at <;>
        first | (rcases hn_at with ⟨hp, h'⟩; injection h' with h''; cases h'' <;> simp [hp])
              | (injection hn_at with h'; cases h' <;> simp)
              | cases hn_at
              | exact False.elim hn_at
    -- Extract the single Fire step from FireGroup (since `t_1 = []`)
    have ht_nil : t_1 = [] := by
      rcases hfire_cases with ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ |
        ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ <;> rfl
    subst ht_nil
    cases events with
    | @cons _ _ mem pending v _ _ _ _ _ _ hfire hrest =>
    cases hrest with
    | nil =>
    -- Next stage number `nNext`
    let nNext : Nat := if n = 3 ∧ p = 1 then 10 else n + 1
    have hnext_stage : AtStage r p (some (.ready (k [v]))) nNext := by
      rcases hfire_cases with ⟨rfl, _, _, rfl⟩ | ⟨rfl, _, _, rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ |
        ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, _, _, rfl⟩ | ⟨rfl, _, _, rfl⟩
      · simp [nNext, AtStage]
      · fin_cases p <;> simp [nNext, AtStage]
      · simp [nNext, AtStage]
      · simp [nNext, AtStage]
      · simp [nNext, AtStage]
      · simp [nNext, AtStage]
      · simp [nNext, AtStage]
    have hnext_le : nNext ≤ 15 := by
      rcases hfire_cases with ⟨rfl, _, _, _⟩ | ⟨rfl, _, _, _⟩ | ⟨rfl, _, _, _, _⟩ |
        ⟨rfl, _, _, _, _⟩ | ⟨rfl, _, _, _, _⟩ | ⟨rfl, _, _, _⟩ | ⟨rfl, _, _, _⟩ <;>
        simp [nNext] <;> split <;> omega
    have hocc_legal : LegalOcc (.issued (cta r p) h) := by
      rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ |
        ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩
      · exact legalOcc_issued_1 (Or.inl ⟨r, p, rfl⟩)
      · exact legalOcc_issued_1 (Or.inr (Or.inl ⟨r, p, rfl⟩))
      · exact legalOcc_issued_1 (Or.inr (Or.inr (Or.inl ⟨r, rfl⟩)))
      · exact legalOcc_issued_2 (Or.inl ⟨r, 0, rfl⟩)
      · exact legalOcc_issued_2 (Or.inl ⟨r, 1, rfl⟩)
      · exact legalOcc_issued_2 (Or.inr (Or.inl ⟨r, p, rfl⟩))
      · exact legalOcc_issued_2 (Or.inr (Or.inr ⟨r, p, rfl⟩))
    have hstage_eq : ∀ r' p' : Fin 2, ∀ m,
        AtStage r' p' (Function.update s.pc (cta r p) (some (.ready (k [v]))) (cta r' p')) m →
        (r = r' ∧ p = p' ∧ m = nNext) ∨ ((r' ≠ r ∨ p' ≠ p) ∧ AtStage r' p' (s.pc (cta r' p')) m) := by
      intro r' p' m hm
      by_cases heq : cta r' p' = cta r p
      · obtain ⟨rfl, rfl⟩ := cta_inj heq
        rw [Function.update_self] at hm
        exact Or.inl ⟨rfl, rfl, atStage_unique hm hnext_stage⟩
      · rw [Function.update_of_ne heq] at hm
        have hne : r' ≠ r ∨ p' ≠ p := by
          by_contra h'; push Not at h'; exact heq (by rw [h'.1, h'.2])
        exact Or.inr ⟨hne, hm⟩
    have hpend_eq : pending = [] := by
      cases hfire <;> try exact hinv.pending_nil
      rcases hfire_cases with ⟨_, h1, _, _⟩ | ⟨_, h1, _, _⟩ | ⟨_, _, h1, _, _⟩ |
        ⟨_, _, h1, _, _⟩ | ⟨_, _, h1, _, _⟩ | ⟨_, h1, _, _⟩ | ⟨_, h1, _, _⟩ <;>
        simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit, arrivePostEmit, waitPostEmit] at h1
    have hmem_flag : ∀ r' : Fin 2,
        mem.cell (flagCell r'.val) =
          if n = 5 ∧ r' = r then .of .nat 1 else s.mem.cell (flagCell r'.val) := by
      intro r'
      rcases hfire_cases with ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, rfl, _, _⟩ |
        ⟨rfl, rfl, rfl, _, _⟩ | ⟨rfl, rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩
      · cases hfire; simp [preBarrier, bumpMem]
      · cases hfire; simp
      · cases hfire
        by_cases hrr : r' = r
        · subst hrr; simp [repairedLaunch, w.read_same]
        · rw [if_neg (by simp [hrr])]
          exact w.read_other s.mem (flagCell r.val) (flagCell r'.val) (.of .nat 1) (by
            intro heq; apply hrr; exact Fin.ext (by simp only [flagCell, Addr.mk.injEq, Space.global.injEq] at heq; exact heq.1))
      · cases hfire; simp
      · cases hfire; simp
      · cases hfire; simp [postBarrier, bumpMem]
      · cases hfire; simp
    refine
      { pending_nil := hpend_eq
        other_pc := fun a' ha' => by
          dsimp only
          rw [Function.update_of_ne (ha' r p)]
          exact hinv.other_pc a' ha'
        stage := fun r' p' => by
          dsimp only
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq
            exact ⟨nNext, hnext_le, by simpa [Function.update_self] using hnext_stage⟩
          · rw [Function.update_of_ne heq]
            exact hinv.stage r' p'
        legal := fun o ho => by
          simp only [List.mem_append, List.mem_singleton] at ho
          exact ho.elim (hinv.legal o) (fun heq => heq ▸ hocc_legal)
        localWrite_at := fun r' p' m hm => by
          have hprev_m : ∃ m0, AtStage r' p' (s.pc (cta r' p')) m0 ∧ (m = 0 ↔ m0 = 0) ∧ (1 ≤ m ↔ 1 ≤ m0) := by
            rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨_, hp⟩
            · exact ⟨n, hn_at, by rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ |
                ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [nNext] <;> split <;> omega,
                by rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ |
                ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [nNext] <;> split <;> omega⟩
            · exact ⟨m, hp, Iff.rfl, Iff.rfl⟩
          obtain ⟨m0, hm0, h0, h1⟩ := hprev_m
          have hp := hinv.localWrite_at r' p' m0 hm0
          refine ⟨fun h i hi => ?_, fun h => ?_⟩
          · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
            · exact hp.1 (h0.mp h) i ha
            · cases hb
          · obtain ⟨i, hi, huniq⟩ := hp.2 (h1.mp h)
            have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
            refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun j hj => ?_⟩
            rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
            · exact huniq j ha
            · cases hb
        arrivePre_at := fun r' p' m hm => by
          rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨hne, hprev⟩
          · by_cases hn1 : n = 1
            · subst hn1
              have hh : h = arrivePreEmit r p := by
                rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩
                · rfl
                all_goals omega
              refine ⟨fun h' => by simp [nNext] at h', fun _ => ?_⟩
              refine ⟨s.history.length, by simp [hh], fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨rfl, _⟩
              · exact absurd hp ((hinv.arrivePre_at r p 1 hn_at).1 (by omega) j)
              · rfl
            · have h2n : 2 ≤ n := by
                rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega
              have hne_em : h ≠ arrivePreEmit r p := by
                rcases hfire_cases with ⟨h', _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ |
                  ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩
                · exact absurd h' hn1
                all_goals intro heq; simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
                  arrivePostEmit, waitPostEmit, preBarrier, postBarrier] at heq
              obtain ⟨i, hi, huniq⟩ := (hinv.arrivePre_at r p n hn_at).2 h2n
              have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
              refine ⟨fun h' => by simp [nNext] at h'; split at h' <;> omega, fun _ => ?_⟩
              refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨_, hEq⟩
              · exact huniq j hp
              · injection hEq with _ hEq'; exact absurd hEq'.symm hne_em
          · have hp := hinv.arrivePre_at r' p' m hprev
            have hne_occ : Occurrence.issued (cta r p) h ≠ .issued (cta r' p') (arrivePreEmit r' p') := fun h' => by
              injection h' with ha _; obtain ⟨rfl, rfl⟩ := cta_inj ha; exact hne.elim (· rfl) (· rfl)
            refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
            · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact hp.1 h' i ha
              · exact hne_occ hb.symm
            · obtain ⟨i, hi, huniq⟩ := hp.2 h'
              have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
              refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact huniq j ha
              · exact absurd hb.symm hne_occ
        waitPre_at := fun r' p' m hm => by
          rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨hne, hprev⟩
          · by_cases hn3 : n = 3
            · subst hn3
              have hh : h = waitPreEmit r p := by
                rcases hfire_cases with ⟨h', _⟩ | ⟨_, rfl, _, _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩
                case inr.inl => rfl
                all_goals omega
              have hge2 : 2 ≤ Counter.value (repairedLaunch w).initialCount s.trace (preBarrier r.val) := by
                rw [hh] at hfire
                cases hfire with
                | wait _ _ _ _ _ _ hread henab =>
                  simp only [Machine.count?, preBarrier] at hread
                  cases hread
                  simpa [Cmp.holds] using henab
              have harr := counter_ge_two_pre hinv r hge2
              refine ⟨fun h' => by simp [nNext] at h'; split at h' <;> omega, fun _ => ?_⟩
              refine ⟨s.history.length, by simp [hh], fun q => ?_, fun j hj => ?_⟩
              · obtain ⟨a, ha_lt, ha⟩ := harr q
                exact ⟨a, ha_lt, by simp [List.getElem?_append_left ha_lt, ha]⟩
              · rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨rfl, _⟩
                · exact absurd hp ((hinv.waitPre_at r p 3 hn_at).1 (by omega) j)
                · rfl
            · have hne_em : h ≠ waitPreEmit r p := by
                rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨h', _⟩ | ⟨_, rfl, rfl, _, _⟩ |
                  ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩
                case inr.inl => exact absurd h' hn3
                all_goals intro heq; simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
                  arrivePostEmit, waitPostEmit, preBarrier, postBarrier] at heq
              have hprev_wp := hinv.waitPre_at r p n hn_at
              have hle_iff : nNext ≤ 3 ↔ n ≤ 3 := by
                rcases hfire_cases with ⟨rfl, _⟩ | ⟨h', _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩
                case inr.inl => exact absurd h' hn3
                all_goals simp [nNext]
              have hge_iff : 4 ≤ nNext ↔ 4 ≤ n := by
                rcases hfire_cases with ⟨rfl, _⟩ | ⟨h', _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩
                case inr.inl => exact absurd h' hn3
                all_goals simp [nNext]
              refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
              · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
                · exact hprev_wp.1 (hle_iff.mp h') i ha
                · injection hb with _ hb'; exact hne_em hb'.symm
              · obtain ⟨i, hi, harr, huniq⟩ := hprev_wp.2 (hge_iff.mp h')
                have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
                refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun q => ?_, fun j hj => ?_⟩
                · obtain ⟨a, ha_lt, ha⟩ := harr q
                  exact ⟨a, ha_lt, by simp [List.getElem?_append_left (lt_trans ha_lt hi_lt), ha]⟩
                · rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
                  · exact huniq j ha
                  · injection hb with _ hb'; exact absurd hb'.symm hne_em
          · have hp := hinv.waitPre_at r' p' m hprev
            have hne_occ : Occurrence.issued (cta r p) h ≠ .issued (cta r' p') (waitPreEmit r' p') := fun h' => by
              injection h' with ha _; obtain ⟨rfl, rfl⟩ := cta_inj ha; exact hne.elim (· rfl) (· rfl)
            refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
            · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact hp.1 h' i ha
              · exact hne_occ hb.symm
            · obtain ⟨i, hi, harr, huniq⟩ := hp.2 h'
              have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
              refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun q => ?_, fun j hj => ?_⟩
              · obtain ⟨a, ha_lt, ha⟩ := harr q
                exact ⟨a, ha_lt, by simp [List.getElem?_append_left (lt_trans ha_lt hi_lt), ha]⟩
              · rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
                · exact huniq j ha
                · exact absurd hb.symm hne_occ
        publish_at := fun r' m hm => by
          rcases hstage_eq r' 0 m hm with ⟨rfl, rfl, rfl⟩ | ⟨hne, hprev⟩
          · by_cases hn5 : n = 5
            · subst hn5
              have hh : h = publishEmit r := by
                rcases hfire_cases with ⟨h', _⟩ | ⟨h', _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩
                case inr.inr.inl => rfl
                all_goals omega
              obtain ⟨wp, hwp, _, _⟩ := (hinv.waitPre_at r 0 5 hn_at).2 (by omega)
              have hwp_lt := (List.getElem?_eq_some_iff.mp hwp).1
              refine ⟨fun h' => by simp [nNext] at h', fun _ => ?_⟩
              refine ⟨s.history.length, by simp [hh],
                ⟨wp, hwp_lt, by simp [List.getElem?_append_left hwp_lt, hwp]⟩, fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨rfl, _⟩
              · exact absurd hp ((hinv.publish_at r 5 hn_at).1 (by omega) j)
              · rfl
            · have hne_em : h ≠ publishEmit r := by
                rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨h', _⟩ |
                  ⟨_, _, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩
                case inr.inr.inl => exact absurd h' hn5
                all_goals intro heq; simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
                  arrivePostEmit, waitPostEmit] at heq
              have hprev_pub := hinv.publish_at r n hn_at
              have hle_iff : nNext ≤ 5 ↔ n ≤ 5 := by
                rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨h', _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩
                case inr.inr.inl => exact absurd h' hn5
                all_goals simp [nNext]
              have hge_iff : 6 ≤ nNext ↔ 6 ≤ n := by
                rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨h', _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩
                case inr.inr.inl => exact absurd h' hn5
                all_goals simp [nNext]
              refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
              · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
                · exact hprev_pub.1 (hle_iff.mp h') i ha
                · injection hb with _ hb'; exact hne_em hb'.symm
              · obtain ⟨i, hi, ⟨wp, hwp_lt, hwp⟩, huniq⟩ := hprev_pub.2 (hge_iff.mp h')
                have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
                refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi],
                  ⟨wp, hwp_lt, by simp [List.getElem?_append_left (lt_trans hwp_lt hi_lt), hwp]⟩, fun j hj => ?_⟩
                rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
                · exact huniq j ha
                · injection hb with _ hb'; exact absurd hb'.symm hne_em
          · have hp := hinv.publish_at r' m hprev
            have hne_occ : Occurrence.issued (cta r p) h ≠ .issued (cta r' 0) (publishEmit r') := fun h' => by
              injection h' with ha _; obtain ⟨rfl, rfl⟩ := cta_inj ha; exact hne.elim (· rfl) (· rfl)
            refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
            · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact hp.1 h' i ha
              · exact hne_occ hb.symm
            · obtain ⟨i, hi, ⟨wp, hwp_lt, hwp⟩, huniq⟩ := hp.2 h'
              have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
              refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi],
                ⟨wp, hwp_lt, by simp [List.getElem?_append_left (lt_trans hwp_lt hi_lt), hwp]⟩, fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact huniq j ha
              · exact absurd hb.symm hne_occ
        flag_val := fun r' m hm => by
          rw [hmem_flag r']
          rcases hstage_eq r' 0 m hm with ⟨rfl, rfl, rfl⟩ | ⟨hne, hprev⟩
          · rw [hinv.flag_val r n hn_at]
            rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ |
              ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [nNext]
          · have hne5 : ¬ (n = 5 ∧ r' = r) := by
              rintro ⟨rfl, rfl⟩
              rcases hfire_cases with ⟨h', _⟩ | ⟨h', _⟩ | ⟨_, hp0, _, _, _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩
              case inr.inr.inl => exact hne.elim (· rfl) (· hp0.symm)
              all_goals omega
            simp only [hne5, ↓reduceIte]
            exact hinv.flag_val r' m hprev
        poll_at := fun r' peer m hm => by
          rcases hstage_eq r' 0 m hm with ⟨rfl, rfl, rfl⟩ | ⟨hne, hprev⟩
          · by_cases hcur : (n = 7 ∧ peer = 0) ∨ (n = 9 ∧ peer = 1)
            · have hh : h = pollEmit r peer := by
                rcases hcur with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
                · rcases hfire_cases with ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩
                  · omega
                  · omega
                  · omega
                  · rfl
                  · omega
                  · omega
                  · omega
                · rcases hfire_cases with ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨h', _⟩ | ⟨h', _⟩
                  · omega
                  · omega
                  · omega
                  · omega
                  · rfl
                  · omega
                  · omega
              -- Because the wait on `flagCell peer == 1` succeeded, `flagCell peer` was 1, so `publishEmit peer` already occurred
              have hflag1 : s.mem.cell (flagCell peer.val) = .of .nat 1 := by
                rw [hh] at hfire
                cases hfire with
                | wait _ _ _ _ _ old hread henab =>
                  simp only [Machine.count?] at hread
                  have hold : old = 1 := by simpa [Cmp.holds] using henab
                  subst hold
                  obtain ⟨np, _, hnp⟩ := hinv.stage peer 0
                  have hfv := hinv.flag_val peer np hnp
                  rw [hfv] at hread ⊢
                  split at hread
                  · simp_all
                  · simp only [↓reduceIte, MemCell.readAs, MemCell.of] at hread
                    cases hread
              obtain ⟨np, _, hnp⟩ := hinv.stage peer 0
              have hnp6 : 6 ≤ np := by
                have hfv := hinv.flag_val peer np hnp
                rw [hflag1] at hfv
                by_contra hlt
                simp only [hlt, ↓reduceIte] at hfv
                have hv := congrArg (fun c : MemCell => c.readAs .nat) hfv
                simp only [MemCell.readAs, MemCell.of] at hv
                cases hv
              obtain ⟨pub, hpub, _, _⟩ := (hinv.publish_at peer np hnp).2 hnp6
              have hpub_lt := (List.getElem?_eq_some_iff.mp hpub).1
              refine ⟨fun h' => by rcases hcur with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> simp [nNext] at h', fun _ => ?_⟩
              refine ⟨s.history.length, by simp [hh],
                ⟨pub, hpub_lt, by simp [List.getElem?_append_left hpub_lt, hpub]⟩, fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨rfl, _⟩
              · exact absurd hp ((hinv.poll_at r peer n hn_at).1
                  (by rcases hcur with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> omega) j)
              · rfl
            · have hne_em : h ≠ pollEmit r peer := by
                rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ |
                  ⟨rfl, _, rfl, _, _⟩ | ⟨rfl, _, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩
                · intro heq; simp [arrivePreEmit, pollEmit] at heq
                · intro heq; simp [waitPreEmit, pollEmit] at heq
                · intro heq; simp [publishEmit, pollEmit] at heq
                · intro heq; simp [pollEmit, flagCell] at heq
                  exact hcur (Or.inl ⟨rfl, by fin_cases peer <;> simp at heq ⊢⟩)
                · intro heq; simp [pollEmit, flagCell] at heq
                  exact hcur (Or.inr ⟨rfl, by fin_cases peer <;> simp at heq ⊢⟩)
                · intro heq; simp [arrivePostEmit, pollEmit] at heq
                · intro heq; simp [waitPostEmit, pollEmit] at heq
              have hprev_pl := hinv.poll_at r peer n hn_at
              have hlt_iff : nNext < 8 + 2 * peer.val ↔ n < 8 + 2 * peer.val := by
                fin_cases peer <;> (rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ |
                  ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [nNext] at hcur ⊢ <;> omega)
              have hge_iff : 8 + 2 * peer.val ≤ nNext ↔ 8 + 2 * peer.val ≤ n := by
                fin_cases peer <;> (rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ |
                  ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [nNext] at hcur ⊢ <;> omega)
              refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
              · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
                · exact hprev_pl.1 (hlt_iff.mp h') i ha
                · injection hb with _ hb'; exact hne_em hb'.symm
              · obtain ⟨i, hi, ⟨pub, hpub_lt, hpub⟩, huniq⟩ := hprev_pl.2 (hge_iff.mp h')
                have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
                refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi],
                  ⟨pub, hpub_lt, by simp [List.getElem?_append_left (lt_trans hpub_lt hi_lt), hpub]⟩, fun j hj => ?_⟩
                rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
                · exact huniq j ha
                · injection hb with _ hb'; exact absurd hb'.symm hne_em
          · have hp := hinv.poll_at r' peer m hprev
            have hne_occ : Occurrence.issued (cta r p) h ≠ .issued (cta r' 0) (pollEmit r' peer) := fun h' => by
              injection h' with ha _; obtain ⟨rfl, rfl⟩ := cta_inj ha; exact hne.elim (· rfl) (· rfl)
            refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
            · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact hp.1 h' i ha
              · exact hne_occ hb.symm
            · obtain ⟨i, hi, ⟨pub, hpub_lt, hpub⟩, huniq⟩ := hp.2 h'
              have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
              refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi],
                ⟨pub, hpub_lt, by simp [List.getElem?_append_left (lt_trans hpub_lt hi_lt), hpub]⟩, fun j hj => ?_⟩
              rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact huniq j ha
              · exact absurd hb.symm hne_occ
        arrivePost_at := fun r' p' m hm => by
          rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨hne, hprev⟩
          · by_cases hn11 : n = 11
            · subst hn11
              have hh : h = arrivePostEmit r p := by
                rcases hfire_cases with ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨_, rfl, _, _⟩ | ⟨h', _⟩ <;>
                first | rfl | omega
              refine ⟨fun h' => by simp [nNext] at h', fun _ => ?_⟩
              refine ⟨s.history.length, by simp [hh], fun hp0 peer => ?_, fun j hj => ?_⟩
              · subst hp0
                obtain ⟨pl, hpl, _, _⟩ := (hinv.poll_at r peer 11 hn_at).2 (by fin_cases peer <;> omega)
                have hpl_lt := (List.getElem?_eq_some_iff.mp hpl).1
                exact ⟨pl, hpl_lt, by simp [List.getElem?_append_left hpl_lt, hpl]⟩
              · rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨rfl, _⟩
                · exact absurd hp ((hinv.arrivePost_at r p 11 hn_at).1 (by omega) j)
                · rfl
            · have hne_em : h ≠ arrivePostEmit r p := by
                rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ |
                  ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ | ⟨h', _⟩ | ⟨_, rfl, _, _⟩ <;>
                first
                | exact absurd h' hn11
                | (intro heq; simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
                    arrivePostEmit, waitPostEmit, preBarrier, postBarrier] at heq)
              have hprev_ap := hinv.arrivePost_at r p n hn_at
              have hle_iff : nNext ≤ 11 ↔ n ≤ 11 := by
                rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨h', _⟩ | ⟨rfl, _⟩ <;>
                first | exact absurd h' hn11 | (simp [nNext]; try split <;> omega)
              have hge_iff : 12 ≤ nNext ↔ 12 ≤ n := by
                rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨h', _⟩ | ⟨rfl, _⟩ <;>
                first | exact absurd h' hn11 | (simp [nNext]; try split <;> omega)
              refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
              · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
                · exact hprev_ap.1 (hle_iff.mp h') i ha
                · injection hb with _ hb'; exact hne_em hb'.symm
              · obtain ⟨i, hi, hpl, huniq⟩ := hprev_ap.2 (hge_iff.mp h')
                have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
                refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun hp0 peer => ?_, fun j hj => ?_⟩
                · obtain ⟨pl, hpl_lt, hpl_eq⟩ := hpl hp0 peer
                  exact ⟨pl, hpl_lt, by simp [List.getElem?_append_left (lt_trans hpl_lt hi_lt), hpl_eq]⟩
                · rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
                  · exact huniq j ha
                  · injection hb with _ hb'; exact absurd hb'.symm hne_em
          · have hp := hinv.arrivePost_at r' p' m hprev
            have hne_occ : Occurrence.issued (cta r p) h ≠ .issued (cta r' p') (arrivePostEmit r' p') := fun h' => by
              injection h' with ha _; obtain ⟨rfl, rfl⟩ := cta_inj ha; exact hne.elim (· rfl) (· rfl)
            refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
            · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact hp.1 h' i ha
              · exact hne_occ hb.symm
            · obtain ⟨i, hi, hpl, huniq⟩ := hp.2 h'
              have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
              refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun hp0 peer => ?_, fun j hj => ?_⟩
              · obtain ⟨pl, hpl_lt, hpl_eq⟩ := hpl hp0 peer
                exact ⟨pl, hpl_lt, by simp [List.getElem?_append_left (lt_trans hpl_lt hi_lt), hpl_eq]⟩
              · rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
                · exact huniq j ha
                · exact absurd hb.symm hne_occ
        waitPost_at := fun r' p' m hm => by
          rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨hne, hprev⟩
          · by_cases hn13 : n = 13
            · subst hn13
              have hh : h = waitPostEmit r p := by
                rcases hfire_cases with ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨h', _⟩ | ⟨_, rfl, _, _⟩
                case inr.inr.inr.inr.inr.inr => rfl
                all_goals omega
              have hge2 : 2 ≤ Counter.value (repairedLaunch w).initialCount s.trace (postBarrier r.val) := by
                rw [hh] at hfire
                cases hfire with
                | wait _ _ _ _ _ _ hread henab =>
                  simp only [Machine.count?, postBarrier] at hread
                  cases hread
                  simpa [Cmp.holds] using henab
              have harr := counter_ge_two_post hinv r hge2
              refine ⟨fun h' => by simp [nNext] at h', fun _ => ?_⟩
              refine ⟨s.history.length, by simp [hh], fun q => ?_, fun j hj => ?_⟩
              · obtain ⟨a, ha_lt, ha⟩ := harr q
                exact ⟨a, ha_lt, by simp [List.getElem?_append_left ha_lt, ha]⟩
              · rcases getElem?_append_singleton_eq hj with ⟨_, hp⟩ | ⟨rfl, _⟩
                · exact absurd hp ((hinv.waitPost_at r p 13 hn_at).1 (by omega) j)
                · rfl
            · have hne_em : h ≠ waitPostEmit r p := by
                rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ |
                  ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨h', _⟩
                case inr.inr.inr.inr.inr.inr => exact absurd h' hn13
                all_goals intro heq; simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
                  arrivePostEmit, waitPostEmit, preBarrier, postBarrier] at heq
              have hprev_wp := hinv.waitPost_at r p n hn_at
              have hlt13 : nNext ≤ 13 ∧ n ≤ 13 := by
                rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨h', _⟩
                case inr.inr.inr.inr.inr.inr => exact absurd h' hn13
                all_goals simp [nNext]; try split <;> omega
              refine ⟨fun _ i hi => ?_, fun h' => by omega⟩
              rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact hprev_wp.1 hlt13.2 i ha
              · injection hb with _ hb'; exact hne_em hb'.symm
          · have hp := hinv.waitPost_at r' p' m hprev
            have hne_occ : Occurrence.issued (cta r p) h ≠ .issued (cta r' p') (waitPostEmit r' p') := fun h' => by
              injection h' with ha _; obtain ⟨rfl, rfl⟩ := cta_inj ha; exact hne.elim (· rfl) (· rfl)
            refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
            · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
              · exact hp.1 h' i ha
              · exact hne_occ hb.symm
            · obtain ⟨i, hi, harr, huniq⟩ := hp.2 h'
              have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
              refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi], fun q => ?_, fun j hj => ?_⟩
              · obtain ⟨a, ha_lt, ha⟩ := harr q
                exact ⟨a, ha_lt, by simp [List.getElem?_append_left (lt_trans ha_lt hi_lt), ha]⟩
              · rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
                · exact huniq j ha
                · exact absurd hb.symm hne_occ
        allreduce_at := fun r' p' m hm => by
          have hprev_m : ∃ m0, AtStage r' p' (s.pc (cta r' p')) m0 ∧ (m ≤ 14 ↔ m0 ≤ 14) ∧ (m = 15 ↔ m0 = 15) := by
            rcases hstage_eq r' p' m hm with ⟨rfl, rfl, rfl⟩ | ⟨_, hp⟩
            · exact ⟨n, hn_at, by rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ |
                ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [nNext] <;> try split <;> omega,
                by rcases hfire_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ |
                ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> simp [nNext] <;> try split <;> omega⟩
            · exact ⟨m, hp, Iff.rfl, Iff.rfl⟩
          obtain ⟨m0, hm0, hle, heq15⟩ := hprev_m
          have hp := hinv.allreduce_at r' p' m0 hm0
          refine ⟨fun h' i hi => ?_, fun h' => ?_⟩
          · rcases getElem?_append_singleton_eq hi with ⟨_, ha⟩ | ⟨_, hb⟩
            · exact hp.1 (hle.mp h') i ha
            · cases hb
          · obtain ⟨i, hi, ⟨wp, hwp_lt, hwp⟩, huniq⟩ := hp.2 (heq15.mp h')
            have hi_lt := (List.getElem?_eq_some_iff.mp hi).1
            refine ⟨i, by simp [List.getElem?_append_left hi_lt, hi],
              ⟨wp, hwp_lt, by simp [List.getElem?_append_left (lt_trans hwp_lt hi_lt), hwp]⟩, fun j hj => ?_⟩
            rcases getElem?_append_singleton_eq hj with ⟨_, ha⟩ | ⟨_, hb⟩
            · exact huniq j ha
            · cases hb
        local_before_arrivePre := fun r' p' i hi => by
          rcases getElem?_append_singleton_eq hi with ⟨hi_lt, hp⟩ | ⟨rfl, hEq⟩
          · obtain ⟨lw, hlw_lt, hlw⟩ := hinv.local_before_arrivePre r' p' i hp
            exact ⟨lw, hlw_lt, by simp [List.getElem?_append_left (lt_trans hlw_lt hi_lt), hlw]⟩
          · injection hEq with ha he
            obtain ⟨rfl, rfl⟩ := cta_inj ha
            have hn1 : n = 1 := by
              rcases hfire_cases with ⟨rfl, _, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ |
                ⟨_, _, rfl, _, _⟩ | ⟨_, _, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩
              · rfl
              all_goals simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
                arrivePostEmit, waitPostEmit, preBarrier, postBarrier] at he
            subst hn1
            obtain ⟨lw, hlw, _⟩ := (hinv.localWrite_at r' p' 1 hn_at).2 (by omega)
            have hlw_lt := (List.getElem?_eq_some_iff.mp hlw).1
            exact ⟨lw, hlw_lt, by simp [List.getElem?_append_left hlw_lt, hlw]⟩ }

private theorem inv_run {w : CellWrites} {init : DistState} (hz : FlagsZero init)
    {sched : Schedule} {final : Config PC}
    (hrun : Run (repairedLaunch w) ((repairedLaunch w).initial init) sched final) :
    RepInv final := by
  have hgen : ∀ {s : Config PC}, RepInv s →
      ∀ {cs f}, Run (repairedLaunch w) s cs f → RepInv f := by
    intro s hs cs f hr
    induction hr with
    | nil => exact hs
    | cons st _ ih => exact ih (inv_step hs st)
  exact hgen (inv_init w init hz) hrun

/-! ### `SoundLaunch` -/

/-! ### `SoundLaunch` (universal over all initial states `init`) -/

/-- Lightweight invariant over arbitrary initial states (without `FlagsZero`),
sufficient for `SoundLaunch` (`nestedPath`, `uniqueThreadPath`, `rosters`). -/
private structure BaseInv (w : CellWrites) (s : Config PC) : Prop where
  pending_nil : s.pending = []
  other_pc : ∀ a, (∀ r p : Fin 2, a ≠ cta r p) → s.pc a = none
  stage : ∀ r p : Fin 2, ∃ n ≤ 15, AtStage r p (s.pc (cta r p)) n
  legal : ∀ o ∈ s.history, LegalOcc o
  arrPre_le : ∀ r p : Fin 2, ∀ n, AtStage r p (s.pc (cta r p)) n →
    (n ≤ 1 → Trace.arrivals s.trace (cta r p) (preBarrier r.val) = 0) ∧
    (2 ≤ n → Trace.arrivals s.trace (cta r p) (preBarrier r.val) = 1)
  arrPost_le : ∀ r p : Fin 2, ∀ n, AtStage r p (s.pc (cta r p)) n →
    (n ≤ 11 → Trace.arrivals s.trace (cta r p) (postBarrier r.val) = 0) ∧
    (12 ≤ n → Trace.arrivals s.trace (cta r p) (postBarrier r.val) = 1)
  rosters : RosterDiscipline (repairedLaunch w) s.trace

private theorem append_singleton_inj {α : Type} {xs ys : List α} {x y : α}
    (h : xs ++ [x] = ys ++ [y]) : xs = ys ∧ x = y := by
  have hr := congrArg List.reverse h
  simp only [List.reverse_append, List.reverse_singleton, List.singleton_append, List.cons.injEq] at hr
  exact ⟨List.reverse_injective hr.2, hr.1⟩

private theorem trace_arrivals_append (tr : Trace) (e : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [e]) who c =
      Trace.arrivals tr who c + (if e.1 = who ∧ e.2.bump?.map Bump.counter = some c then 1 else 0) := by
  simp [Trace.arrivals, List.countP_append]

private theorem roster_append_nonbarrier {w : CellWrites} {tr : Trace} {x : Agent × Event}
    (hr : RosterDiscipline (repairedLaunch w) tr)
    (hnb : ∀ c, c.IsBarrier → (∀ b, x.2.bump? = some b → b.counter ≠ c) ∧
      (∀ cmp n m, x.2 ≠ .wait c cmp n m)) :
    RosterDiscipline (repairedLaunch w) (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    have ⟨hpre, hy⟩ := append_singleton_inj heq
    subst hy
    refine ⟨fun b hb hbc => absurd hbc ((hnb c hc).1 b hb),
      fun cmp n m _ hw _ => absurd hw ((hnb c hc).2 cmp n m)⟩
  | append_singleton rest last =>
    have hsplit : pre ++ y :: (rest ++ [last]) = (pre ++ y :: rest) ++ [last] := by simp
    rw [hsplit] at heq
    have ⟨hpref, _⟩ := append_singleton_inj heq
    exact hr pre y rest hpref c hc

private theorem roster_append_bump {w : CellWrites} {tr : Trace} {a : Agent} {c : Counter} {m : Mode}
    {members : List Agent}
    (hr : RosterDiscipline (repairedLaunch w) tr)
    (hros : (repairedLaunch w).roster c = some members)
    (hnodup : members.Nodup) (hinit : (repairedLaunch w).initialCount c = 0)
    (hmem : a ∈ members) (harr0 : Trace.arrivals tr a c = 0) :
    RosterDiscipline (repairedLaunch w) (tr ++ [(a, .bump ⟨c, .add, 1, m⟩)]) := by
  intro pre y post heq c' hc'
  cases post using List.reverseRecOn with
  | nil =>
    have ⟨hpre, hy⟩ := append_singleton_inj heq
    subst hpre; subst hy
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw _ => by cases hw⟩
    simp [Event.bump?] at hb; subst hb; subst hbc
    exact ⟨members, m, hros, hnodup, hinit, hmem, rfl, Or.inl harr0⟩
  | append_singleton rest last =>
    have hsplit : pre ++ y :: (rest ++ [last]) = (pre ++ y :: rest) ++ [last] := by simp
    rw [hsplit] at heq
    have ⟨hpref, _⟩ := append_singleton_inj heq
    exact hr pre y rest hpref c' hc'

private theorem roster_append_wait {w : CellWrites} {tr : Trace} {a : Agent} {c : Counter} {m : Mode}
    {members : List Agent}
    (hr : RosterDiscipline (repairedLaunch w) tr)
    (hros : (repairedLaunch w).roster c = some members)
    (hmem : a ∈ members) (hlen : members.length = 2) (harr1 : Trace.arrivals tr a c = 1) :
    RosterDiscipline (repairedLaunch w) (tr ++ [(a, .wait c .ge 2 m)]) := by
  intro pre y post heq c' hc'
  cases post using List.reverseRecOn with
  | nil =>
    have ⟨hpre, hy⟩ := append_singleton_inj heq
    subst hpre; subst hy
    refine ⟨fun _ hb => by simp [Event.bump?] at hb, fun cmp n m' ms hw hrm => ?_⟩
    cases hw
    rw [hros] at hrm; injection hrm with hms; subst hms
    exact ⟨hmem, rfl, by dsimp; omega, by rw [harr1, hlen]⟩
  | append_singleton rest last =>
    have hsplit : pre ++ y :: (rest ++ [last]) = (pre ++ y :: rest) ++ [last] := by simp
    rw [hsplit] at heq
    have ⟨hpref, _⟩ := append_singleton_inj heq
    exact hr pre y rest hpref c' hc'

private theorem baseInv_init (w : CellWrites) (init : DistState) :
    BaseInv w ((repairedLaunch w).initial init) where
  pending_nil := rfl
  other_pc a ha := by
    simp only [Launch.initial]
    cases hs : (repairedLaunch w).start a with
    | none => rfl
    | some pc =>
      have ⟨r, p, hrp⟩ := (start_eq_some_iff w a).mp (by simp [hs])
      exact absurd hrp (ha r p)
  stage r p := ⟨0, by omega, by simp [Launch.initial, start_cta, AtStage]⟩
  legal _ h := nomatch h
  arrPre_le r p n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ => by simp [Trace.arrivals, Machine.trace, Launch.initial], fun h => by omega⟩
  arrPost_le r p n hn := by
    have h0 : n = 0 := atStage_unique hn (by simp [Launch.initial, start_cta, AtStage])
    subst h0; exact ⟨fun _ => by simp [Trace.arrivals, Machine.trace, Launch.initial], fun h => by omega⟩
  rosters pre x post heq := by cases pre <;> simp [Machine.trace, Launch.initial] at heq

private theorem baseInv_step {w : CellWrites} {s t : Config PC} {c : Choice}
    (hinv : BaseInv w s) (hstep : step (repairedLaunch w) s c t) :
    BaseInv w t := by
  cases hstep with
  | @deliver pre _ _ _ _ outstanding =>
    rw [hinv.pending_nil] at outstanding
    cases pre <;> simp at outstanding
  | @segment a pc seg mem atPC code owner access success =>
    have hact : ∃ r p : Fin 2, a = cta r p := by
      by_contra hno; push Not at hno; rw [hinv.other_pc a hno] at atPC; cases atPC
    obtain ⟨r, p, rfl⟩ := hact
    obtain ⟨n, hn_le, hn_at⟩ := hinv.stage r p
    rw [program_cta] at code
    have hseg_cases :
        (n = 0 ∧ pc = .localWrite) ∨ (n = 2 ∧ pc = .waitPre) ∨
        (n = 4 ∧ p = 0 ∧ pc = .publish) ∨ (n = 6 ∧ p = 0 ∧ pc = .pollPeer0) ∨
        (n = 8 ∧ p = 0 ∧ pc = .pollPeer1) ∨ (n = 10 ∧ pc = .arrivePost) ∨
        (n = 12 ∧ pc = .waitPost) ∨ (n = 14 ∧ pc = .allreduceRead) := by
      interval_cases n <;> simp only [AtStage, atPC] at hn_at <;>
        first | (rcases hn_at with ⟨hp, h⟩; injection h with h'; cases h' <;> simp [hp])
              | (injection hn_at with h'; cases h' <;> simp)
              | cases hn_at
              | exact False.elim hn_at
    have hstep_n : AtStage r p (((repairedLaunch w).program (cta r p)).next pc s.mem).cursor (n + 1) := by
      rw [program_cta]
      rcases hseg_cases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ |
        ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
        simp [repProgram, Next.cursor, AtStage]
    have htr : (s.history ++ [Occurrence.segment (cta r p) (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event? = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    have hocc_legal : LegalOcc (.segment (cta r p) (seg.reads s.mem) (seg.writes s.mem)) := by
      subst code
      rcases hseg_cases with ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
        ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
      · exact Or.inl ⟨r, p, rfl⟩
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨r, p, rfl⟩))
    refine
      { pending_nil := hinv.pending_nil
        other_pc := fun a' ha' => by dsimp only; rw [Function.update_of_ne (ha' r p)]; exact hinv.other_pc a' ha'
        stage := fun r' p' => by
          dsimp only
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq
            exact ⟨n + 1, by rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
              ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega,
              by simpa [Function.update_self] using hstep_n⟩
          · rw [Function.update_of_ne heq]; exact hinv.stage r' p'
        legal := fun o ho => by
          simp only [List.mem_append, List.mem_singleton] at ho
          exact ho.elim (hinv.legal o) (fun h => h ▸ hocc_legal)
        arrPre_le := fun r' p' m hm => by
          change (_ → Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = 0) ∧
                 (_ → Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = 1)
          rw [htr]
          dsimp only at hm
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            rw [Function.update_self] at hm
            have hm' := atStage_unique hm hstep_n; subst hm'
            have hprev := hinv.arrPre_le r p n hn_at
            rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
              ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;>
              exact ⟨fun h => hprev.1 (by omega), fun h => hprev.2 (by omega)⟩
          · rw [Function.update_of_ne heq] at hm; exact hinv.arrPre_le r' p' m hm
        arrPost_le := fun r' p' m hm => by
          change (_ → Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = 0) ∧
                 (_ → Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = 1)
          rw [htr]
          dsimp only at hm
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            rw [Function.update_self] at hm
            have hm' := atStage_unique hm hstep_n; subst hm'
            have hprev := hinv.arrPost_le r p n hn_at
            rcases hseg_cases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ |
              ⟨rfl, _, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;>
              exact ⟨fun h => hprev.1 (by omega), fun h => hprev.2 (by omega)⟩
          · rw [Function.update_of_ne heq] at hm; exact hinv.arrPost_le r' p' m hm
        rosters := by
          change RosterDiscipline (repairedLaunch w) ((s.history ++ [_]).filterMap Occurrence.event?)
          rw [htr]; exact hinv.rosters }
  | @fire a h t_1 k _ _ atPC owned events =>
    have hact : ∃ r p : Fin 2, a = cta r p := by
      by_contra hno; push Not at hno; rw [hinv.other_pc a hno] at atPC; cases atPC
    obtain ⟨r, p, rfl⟩ := hact
    obtain ⟨n, hn_le, hn_at⟩ := hinv.stage r p
    have hfire_cases :
        (n = 1 ∧ h = arrivePreEmit r p ∧ t_1 = [] ∧ k = fun _ => .waitPre) ∨
        (n = 3 ∧ h = waitPreEmit r p ∧ t_1 = [] ∧ k = fun _ => if p = 0 then .publish else .arrivePost) ∨
        (n = 5 ∧ p = 0 ∧ h = publishEmit r ∧ t_1 = [] ∧ k = fun _ => .pollPeer0) ∨
        (n = 7 ∧ p = 0 ∧ h = pollEmit r 0 ∧ t_1 = [] ∧ k = fun _ => .pollPeer1) ∨
        (n = 9 ∧ p = 0 ∧ h = pollEmit r 1 ∧ t_1 = [] ∧ k = fun _ => .arrivePost) ∨
        (n = 11 ∧ h = arrivePostEmit r p ∧ t_1 = [] ∧ k = fun _ => .waitPost) ∨
        (n = 13 ∧ h = waitPostEmit r p ∧ t_1 = [] ∧ k = fun _ => .allreduceRead) := by
      interval_cases n <;> simp only [AtStage, atPC] at hn_at <;>
        first | (rcases hn_at with ⟨hp, h'⟩; injection h' with h''; cases h'' <;> simp [hp])
              | (injection hn_at with h'; cases h' <;> simp)
              | cases hn_at
              | exact False.elim hn_at
    have ht_nil : t_1 = [] := by
      rcases hfire_cases with ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ |
        ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ <;> rfl
    subst ht_nil
    cases events with
    | @cons _ _ mem pending v _ _ _ _ _ _ hfire hrest =>
    cases hrest with
    | nil =>
    let nNext : Nat := if n = 3 ∧ p = 1 then 10 else n + 1
    have hnext_stage : AtStage r p (some (.ready (k [v]))) nNext := by
      rcases hfire_cases with ⟨rfl, _, _, rfl⟩ | ⟨rfl, _, _, rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ |
        ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, rfl, _, _, rfl⟩ | ⟨rfl, _, _, rfl⟩ | ⟨rfl, _, _, rfl⟩
      · simp [nNext, AtStage]
      · fin_cases p <;> simp [nNext, AtStage]
      · simp [nNext, AtStage]
      · simp [nNext, AtStage]
      · simp [nNext, AtStage]
      · simp [nNext, AtStage]
      · simp [nNext, AtStage]
    have hnext_le : nNext ≤ 15 := by
      rcases hfire_cases with ⟨rfl, _, _, _⟩ | ⟨rfl, _, _, _⟩ | ⟨rfl, _, _, _, _⟩ |
        ⟨rfl, _, _, _, _⟩ | ⟨rfl, _, _, _, _⟩ | ⟨rfl, _, _, _⟩ | ⟨rfl, _, _, _⟩ <;>
        simp [nNext] <;> split <;> omega
    have hpend_eq : pending = [] := by
      cases hfire <;> try exact hinv.pending_nil
      rcases hfire_cases with ⟨_, h1, _, _⟩ | ⟨_, h1, _, _⟩ | ⟨_, _, h1, _, _⟩ |
        ⟨_, _, h1, _, _⟩ | ⟨_, _, h1, _, _⟩ | ⟨_, h1, _, _⟩ | ⟨_, h1, _, _⟩ <;>
        simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit, arrivePostEmit, waitPostEmit] at h1
    have hocc_legal : LegalOcc (.issued (cta r p) h) := by
      rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ |
        ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩
      · exact legalOcc_issued_1 (Or.inl ⟨r, p, rfl⟩)
      · exact legalOcc_issued_1 (Or.inr (Or.inl ⟨r, p, rfl⟩))
      · exact legalOcc_issued_1 (Or.inr (Or.inr (Or.inl ⟨r, rfl⟩)))
      · exact legalOcc_issued_2 (Or.inl ⟨r, 0, rfl⟩)
      · exact legalOcc_issued_2 (Or.inl ⟨r, 1, rfl⟩)
      · exact legalOcc_issued_2 (Or.inr (Or.inl ⟨r, p, rfl⟩))
      · exact legalOcc_issued_2 (Or.inr (Or.inr ⟨r, p, rfl⟩))
    have htr : (s.history ++ [Occurrence.issued (cta r p) h]).filterMap Occurrence.event? =
        s.trace ++ [(h.actor, h.event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    refine
      { pending_nil := hpend_eq
        other_pc := fun a' ha' => by dsimp only; rw [Function.update_of_ne (ha' r p)]; exact hinv.other_pc a' ha'
        stage := fun r' p' => by
          dsimp only
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq
            exact ⟨nNext, hnext_le, by simpa [Function.update_self] using hnext_stage⟩
          · rw [Function.update_of_ne heq]; exact hinv.stage r' p'
        legal := fun o ho => by
          simp only [List.mem_append, List.mem_singleton] at ho
          exact ho.elim (hinv.legal o) (fun heq => heq ▸ hocc_legal)
        arrPre_le := fun r' p' m hm => by
          change (_ → Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = 0) ∧
                 (_ → Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = 1)
          rw [htr, trace_arrivals_append]
          dsimp only at hm
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            rw [Function.update_self] at hm
            have hm' := atStage_unique hm hnext_stage; subst hm'
            have hprev := hinv.arrPre_le r p n hn_at
            rcases hfire_cases with ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, rfl, _, _⟩ |
              ⟨rfl, rfl, rfl, _, _⟩ | ⟨rfl, rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩
            · simp [arrivePreEmit, Event.bump?, nNext, hprev.1 (by omega)]
            · have h2 : 2 ≤ nNext := by dsimp [nNext]; split <;> omega
              simp [waitPreEmit, Event.bump?, show ¬ nNext ≤ 1 by omega, h2, hprev.2 (by omega)]
            · simp [publishEmit, Event.bump?, nNext, hprev.2 (by omega)]
            · simp [pollEmit, Event.bump?, nNext, hprev.2 (by omega)]
            · simp [pollEmit, Event.bump?, nNext, hprev.2 (by omega)]
            · have hne_c : postBarrier r.val ≠ preBarrier r.val := by fin_cases r <;> decide
              simp [arrivePostEmit, Event.bump?, hne_c, nNext, hprev.2 (by omega)]
            · simp [waitPostEmit, Event.bump?, nNext, hprev.2 (by omega)]
          · rw [Function.update_of_ne heq] at hm
            have hprev := hinv.arrPre_le r' p' m hm
            have hno : ¬ (h.actor = cta r' p' ∧ h.event.bump?.map Bump.counter = some (preBarrier r'.val)) := by
              rintro ⟨ha, _⟩
              apply heq
              rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ |
                ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ <;>
                exact ha.symm
            exact ⟨fun h' => by dsimp only; rw [if_neg hno, hprev.1 h'],
                   fun h' => by dsimp only; rw [if_neg hno, hprev.2 h']⟩
        arrPost_le := fun r' p' m hm => by
          change (_ → Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = 0) ∧
                 (_ → Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = 1)
          rw [htr, trace_arrivals_append]
          dsimp only at hm
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            rw [Function.update_self] at hm
            have hm' := atStage_unique hm hnext_stage; subst hm'
            have hprev := hinv.arrPost_le r p n hn_at
            rcases hfire_cases with ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, rfl, _, _⟩ |
              ⟨rfl, rfl, rfl, _, _⟩ | ⟨rfl, rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩
            · have hne_c : preBarrier r.val ≠ postBarrier r.val := by fin_cases r <;> decide
              simp [arrivePreEmit, Event.bump?, hne_c, nNext, hprev.1 (by omega)]
            · have h11 : nNext ≤ 11 := by dsimp [nNext]; split <;> omega
              simp [waitPreEmit, Event.bump?, h11, show ¬ 12 ≤ nNext by omega, hprev.1 (by omega)]
            · simp [publishEmit, Event.bump?, nNext, hprev.1 (by omega)]
            · simp [pollEmit, Event.bump?, nNext, hprev.1 (by omega)]
            · simp [pollEmit, Event.bump?, nNext, hprev.1 (by omega)]
            · simp [arrivePostEmit, Event.bump?, nNext, hprev.1 (by omega)]
            · simp [waitPostEmit, Event.bump?, nNext, hprev.2 (by omega)]
          · rw [Function.update_of_ne heq] at hm
            have hprev := hinv.arrPost_le r' p' m hm
            have hno : ¬ (h.actor = cta r' p' ∧ h.event.bump?.map Bump.counter = some (postBarrier r'.val)) := by
              rintro ⟨ha, _⟩
              apply heq
              rcases hfire_cases with ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ |
                ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, rfl, _, _⟩ <;>
                exact ha.symm
            exact ⟨fun h' => by dsimp only; rw [if_neg hno, hprev.1 h'],
                   fun h' => by dsimp only; rw [if_neg hno, hprev.2 h']⟩
        rosters := by
          change RosterDiscipline (repairedLaunch w) ((s.history ++ [_]).filterMap Occurrence.event?)
          rw [htr]
          rcases hfire_cases with ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, rfl, _, _⟩ |
            ⟨rfl, rfl, rfl, _, _⟩ | ⟨rfl, rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩ | ⟨rfl, rfl, _, _⟩
          · exact roster_append_bump (members := [cta r 0, cta r 1]) hinv.rosters (by fin_cases r <;> rfl)
              (by fin_cases r <;> simp [cta]) (by fin_cases r <;> rfl)
              (by fin_cases p; exact List.mem_cons_self ..; exact List.mem_cons_of_mem _ (List.mem_cons_self ..))
              ((hinv.arrPre_le r p 1 hn_at).1 (by omega))
          · exact roster_append_wait (members := [cta r 0, cta r 1]) hinv.rosters (by fin_cases r <;> rfl)
              (by fin_cases p; exact List.mem_cons_self ..; exact List.mem_cons_of_mem _ (List.mem_cons_self ..)) rfl
              ((hinv.arrPre_le r p 3 hn_at).2 (by omega))
          · exact roster_append_nonbarrier hinv.rosters fun c _ =>
              ⟨fun _ hb => by simp [publishEmit, Event.bump?] at hb, fun _ _ _ hw => by cases hw⟩
          · exact roster_append_nonbarrier hinv.rosters fun c hc =>
              ⟨fun _ hb => by simp [pollEmit, Event.bump?] at hb, fun _ _ _ hw => by
                cases hw; simp [Counter.IsBarrier] at hc⟩
          · exact roster_append_nonbarrier hinv.rosters fun c hc =>
              ⟨fun _ hb => by simp [pollEmit, Event.bump?] at hb, fun _ _ _ hw => by
                cases hw; simp [Counter.IsBarrier] at hc⟩
          · exact roster_append_bump (members := [cta r 0, cta r 1]) hinv.rosters (by fin_cases r <;> rfl)
              (by fin_cases r <;> simp [cta]) (by fin_cases r <;> rfl)
              (by fin_cases p; exact List.mem_cons_self ..; exact List.mem_cons_of_mem _ (List.mem_cons_self ..))
              ((hinv.arrPost_le r p 11 hn_at).1 (by omega))
          · exact roster_append_wait (members := [cta r 0, cta r 1]) hinv.rosters (by fin_cases r <;> rfl)
              (by fin_cases p; exact List.mem_cons_self ..; exact List.mem_cons_of_mem _ (List.mem_cons_self ..)) rfl
              ((hinv.arrPost_le r p 13 hn_at).2 (by omega)) }

private theorem baseInv_run {w : CellWrites} {init : DistState} {sched : Schedule} {final : Config PC}
    (hrun : Run (repairedLaunch w) ((repairedLaunch w).initial init) sched final) :
    BaseInv w final := by
  have hgen : ∀ {s : Config PC}, BaseInv w s →
      ∀ {cs f}, Run (repairedLaunch w) s cs f → BaseInv w f := by
    intro s hs cs f hr
    induction hr with
    | nil => exact hs
    | cons st _ ih => exact ih (baseInv_step hs st)
  exact hgen (baseInv_init w init) hrun

private theorem legalOcc_owner_eq_program {o : Occurrence} (h : LegalOcc o) :
    (∀ a, o.program? = some a → o.owner = a) ∧ (∀ c g t, o.owner ≠ .thread c g t) := by
  rcases h with ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩ |
    ⟨r, rfl⟩ | ⟨r, peer, rfl⟩ | ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩ <;>
    exact ⟨fun _ ha => by
        simp [Occurrence.program?, Occurrence.owner, arrivePreEmit, waitPreEmit,
          publishEmit, pollEmit, arrivePostEmit, waitPostEmit] at ha ⊢
        exact ha,
      fun _ _ _ ht => by
        simp [Occurrence.owner, arrivePreEmit, waitPreEmit, publishEmit,
          pollEmit, arrivePostEmit, waitPostEmit, cta] at ht⟩

/-- `repairedLaunch` satisfies the signed S4.5 `SoundLaunch` contract for every
`CellWrites` (including `pidLength` with `gridRank _ := 1` and M2 `RosterDiscipline`). -/
theorem repaired_sound (w : CellWrites) : SoundLaunch (repairedLaunch w) where
  localNext a pc σ τ _ _ := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] | 0, [1] | 1, [0] | 1, [1] => rfl
      | 0, [] | 0, (_ + 2) :: _
      | 1, [] | 1, (_ + 2) :: _
      | _ + 2, _ => rfl
      | 0, x :: y :: zs | 1, x :: y :: zs => match x with | 0 | 1 | _ + 2 => rfl
    | rank _ | group _ _ | thread _ _ _ => rfl
  footprints a pc := by
    have hIdle : ∀ ag, (idleSeg ag).FootprintSound := fun ag => by
      refine ⟨fun _ _ h _ _ => by cases h; rfl,
        fun σ _ h => by
          cases h
          exact ⟨⟨σ.view ag, (DistState.setView_view σ ag).symm⟩, fun _ _ _ => rfl⟩,
        fun _ σ₂ _ hloc => ⟨rfl, rfl, fun _ h => by
          cases h; exact ⟨σ₂, rfl, fun _ hp => False.elim hp, hloc⟩⟩⟩
    have hLocal : ∀ r p : Fin 2, (localStoreSeg w r p).FootprintSound := fun r p => by
      have hpl : ViewName.address (cta r p) "symm_reduce_buffer" p.val = reduceCell r.val p.val := by
        fin_cases r <;> fin_cases p <;> rfl
      refine ⟨fun σ σ' h q hq => by
        simp [localStoreSeg] at h; subst h
        rw [writeLocalCell_cell σ r p "symm_reduce_buffer" p.val _ hpl]
        have hne : q ≠ reduceCell r.val p.val := by simpa [localStoreSeg] using hq
        simp only [reduceCell] at hne; simp [hne],
        fun σ σ' h => by
          simp [localStoreSeg] at h; subst h
          refine ⟨⟨_, rfl⟩, fun a' h1 _ =>
            DistState.sameLocal_setView_ne σ (fun heq => h1 (by subst heq; simp [localStoreSeg, Agent.within, Agent.cta?, cta])) _⟩,
        fun σ₁ σ₂ _ hloc => ⟨rfl, rfl, fun σ₁' h => by
          simp [localStoreSeg] at h; subst h
          refine ⟨_, rfl, fun q hq => ?_,
            sameLocal_trans (sameLocal_symm (sameLocal_writeLocalCell σ₁ ..))
              (sameLocal_trans hloc (sameLocal_writeLocalCell σ₂ ..))⟩
          simp [localStoreSeg] at hq; subst hq
          rw [writeLocalCell_cell σ₁ r p "symm_reduce_buffer" p.val _ hpl,
              writeLocalCell_cell σ₂ r p "symm_reduce_buffer" p.val _ hpl]
          simp [reduceCell]⟩⟩
    have hAR : ∀ r p : Fin 2, (allreduceReadSeg w r p).FootprintSound := fun r p => by
      have hpl : ViewName.address (cta r p) "symm_output_buffer" p.val = outCell r.val p.val := by
        fin_cases r <;> fin_cases p <;> rfl
      refine ⟨fun σ σ' h q hq => by
        simp [allreduceReadSeg] at h; subst h
        rw [writeLocalCell_cell σ r p "symm_output_buffer" p.val _ hpl]
        have hne : q ≠ outCell r.val p.val := by simpa [allreduceReadSeg] using hq
        simp only [outCell] at hne; simp [hne],
        fun σ σ' h => by
          simp [allreduceReadSeg] at h; subst h
          refine ⟨⟨_, rfl⟩, fun a' h1 _ =>
            DistState.sameLocal_setView_ne σ (fun heq => h1 (by subst heq; simp [allreduceReadSeg, Agent.within, Agent.cta?, cta])) _⟩,
        fun σ₁ σ₂ hag hloc => ⟨rfl, rfl, fun σ₁' h => by
          simp [allreduceReadSeg] at h; subst h
          refine ⟨_, rfl, fun q hq => ?_,
            sameLocal_trans (sameLocal_symm (sameLocal_writeLocalCell σ₁ ..))
              (sameLocal_trans hloc (sameLocal_writeLocalCell σ₂ ..))⟩
          simp [allreduceReadSeg] at hq; subst hq
          rw [writeLocalCell_cell σ₁ r p "symm_output_buffer" p.val _ hpl,
              writeLocalCell_cell σ₂ r p "symm_output_buffer" p.val _ hpl]
          simp [outCell]
          exact hag (reduceCell 0 p.val) (Or.inl rfl)⟩⟩
    have hRepFoot : ∀ r p : Fin 2, ((repProgram w r p).segment pc).FootprintSound := fun r p => by
      cases pc
      · exact hLocal r p
      · exact hIdle _
      · exact hIdle _
      · exact hIdle _
      · exact hIdle _
      · exact hIdle _
      · exact hIdle _
      · exact hAR r p
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact hRepFoot 0 0
      | 0, [1] => exact hRepFoot 0 1
      | 1, [0] => exact hRepFoot 1 0
      | 1, [1] => exact hRepFoot 1 1
      | 0, [] | 0, (_ + 2) :: _
      | 1, [] | 1, (_ + 2) :: _
      | _ + 2, _ => exact hIdle _
      | 0, x :: y :: zs | 1, x :: y :: zs => match x with | 0 | 1 | _ + 2 => exact hIdle _
    | rank _ | group _ _ | thread _ _ _ => exact hIdle _
  pidLength a c hs hc := by
    obtain ⟨r, p, rfl⟩ := (start_eq_some_iff w a).mp hs
    simp [cta, Agent.cta?] at hc
    subst hc
    rfl
  groups a pc s h t k hn := by
    have hRep : ∀ r p : Fin 2, (repProgram w r p).next pc s = .emitGroup h t k →
        CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within (cta r p) := by
      intro r p hnext
      cases pc <;> simp only [repProgram] at hnext <;>
        (try split at hnext) <;>
        simp only [Next.emitGroup.injEq, reduceCtorEq] at hnext <;>
        (rcases hnext with ⟨rfl, rfl, _⟩;
         refine ⟨Or.inl rfl, fun x hx => ?_⟩;
         simp only [List.mem_singleton] at hx; subst hx;
         simp_all [arrivePreEmit, waitPreEmit, publishEmit, pollEmit, arrivePostEmit, waitPostEmit,
           cta, Agent.within, Agent.cta?])
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact hRep 0 0 hn
      | 0, [1] => exact hRep 0 1 hn
      | 1, [0] => exact hRep 1 0 hn
      | 1, [1] => exact hRep 1 1 hn
      | 0, [] | 0, (_ + 2) :: _
      | 1, [] | 1, (_ + 2) :: _
      | _ + 2, _ => cases hn
      | 0, x :: y :: zs | 1, x :: y :: zs => match x with | 0 | 1 | _ + 2 => cases hn
    | rank _ | group _ _ | thread _ _ _ => cases hn
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    have hb := baseInv_run hrun
    rw [(legalOcc_owner_eq_program (hb.legal x hx)).1 a hpx,
        (legalOcc_owner_eq_program (hb.legal y hy)).1 a hpy]
    exact Or.inl (by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf])
  uniqueThreadPath s sched f hrun x hx _ _ c g t hth :=
    absurd hth ((legalOcc_owner_eq_program ((baseInv_run hrun).legal x hx)).2 c g t)
  rosters _ _ _ hrun := (baseInv_run hrun).rosters

/-! ### Universal happens-before and DRF -/

private theorem po_hb {l : Launch PC} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent} (hlt : i < j)
    (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hx, hy⟩⟩

private theorem countP_arrive_take {h : History} {a : Agent} {c : Counter} {m : Mode}
    {idx n : Nat} (hlt : idx < n) (hat : h[idx]? = some (Occurrence.issued a ⟨a, .bump ⟨c, .add, 1, m⟩, .noValue⟩))
    (huniq : ∀ j, h[j]? = some (Occurrence.issued a ⟨a, .bump ⟨c, .add, 1, m⟩, .noValue⟩) → j = idx)
    (hinj : ∀ o ∈ h, o.event? = some (a, .bump ⟨c, .add, 1, m⟩) →
      o = .issued a ⟨a, .bump ⟨c, .add, 1, m⟩, .noValue⟩)
    (hnoOther : ∀ o ∈ h, ∀ ae ∈ o.event?, ae.1 = a → ae.2.bump? = some ⟨c, .add, 1, m⟩ →
      ae.2 = .bump ⟨c, .add, 1, m⟩) :
    ((h.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) = 1 := by
  let x : Occurrence := .issued a ⟨a, .bump ⟨c, .add, 1, m⟩, .noValue⟩
  have htake_at : (h.take n)[idx]? = some x := by rw [List.getElem?_take_of_lt hlt]; exact hat
  have htake_uniq : ∀ j, (h.take n)[j]? = some x → j = idx := by
    intro j hj
    by_cases hjn : j < n
    · rw [List.getElem?_take_of_lt hjn] at hj; exact huniq j hj
    · rw [List.getElem?_take] at hj; simp [show ¬ j < n by omega] at hj
  have hgen : ∀ (L : List Occurrence) (k : Nat),
      L[k]? = some x → (∀ j, L[j]? = some x → j = k) →
      (∀ o ∈ L, ∀ ae ∈ o.event?, ae.1 = a → ae.2.bump? = some ⟨c, .add, 1, m⟩ → o = x) →
      (L.filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) = 1 := by
    intro L
    induction L with
    | nil => intro _ hk; simp at hk
    | cons hd tl ih =>
      intro k hk hux hmem
      cases k with
      | zero =>
        simp at hk; subst hk
        have htl0 : (tl.filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) = 0 := by
          rw [List.countP_eq_zero]
          intro ae hae
          rw [List.mem_filterMap] at hae
          obtain ⟨y, hy, hye⟩ := hae
          simp only [decide_eq_true_eq]
          rintro ⟨ha1, hb1⟩
          have hyx := hmem y (List.mem_cons_of_mem _ hy) ae hye ha1 hb1
          subst hyx
          obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hy
          have := hux (j + 1) (by simpa using hj); omega
        have hcons : (x :: tl).filterMap Occurrence.event? =
            (a, .bump ⟨c, .add, 1, m⟩) :: tl.filterMap Occurrence.event? := rfl
        rw [hcons, List.countP_cons, htl0]
        simp [Event.bump?]
      | succ k' =>
        have hne_hd : hd ≠ x := fun h => by have := hux 0 (by simp [h]); omega
        have hih := ih k' (by simpa using hk)
          (fun j hj => by have := hux (j + 1) (by simpa using hj); omega)
          (fun o ho => hmem o (List.mem_cons_of_mem _ ho))
        cases hev : hd.event? with
        | none =>
          have hcons : (hd :: tl).filterMap Occurrence.event? = tl.filterMap Occurrence.event? := by
            simp [hev]
          rw [hcons]; exact hih
        | some ae =>
          have hcons : (hd :: tl).filterMap Occurrence.event? = ae :: tl.filterMap Occurrence.event? := by
            simp [hev]
          rw [hcons, List.countP_cons]
          have hfalse : ¬ (ae.1 = a ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩) := fun ⟨h1, h2⟩ =>
            hne_hd (hmem hd (List.mem_cons_self ..) ae hev h1 h2)
          simp only [hfalse, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
          exact hih
  exact hgen (h.take n) idx htake_at htake_uniq (fun o ho ae hae ha1 hb1 => by
    have ho' := List.mem_of_mem_take ho
    exact hinj o ho' (by rw [hae]; congr 1; exact Prod.ext ha1 (hnoOther o ho' ae hae ha1 hb1)))

private theorem round_hb_pre {w : CellWrites} {s : Config PC} (hinv : RepInv s)
    {r p q : Fin 2} {i j : Nat} {cell : Addr}
    (hlt : i < j)
    (hi : s.history[i]? = some (Occurrence.issued (cta r p) (arrivePreEmit r p)))
    (hj : s.history[j]? = some (Occurrence.issued (cta r q) (waitPreEmit r q))) :
    HB (repairedLaunch w) s.history cell i j := by
  obtain ⟨np, _, hnp⟩ := hinv.stage r p
  have huniq_p : ∀ k, s.history[k]? = some (Occurrence.issued (cta r p) (arrivePreEmit r p)) → k = i := by
    have h2 : 2 ≤ np := by
      by_contra hlt2
      exact (hinv.arrivePre_at r p np hnp).1 (by omega) i hi
    obtain ⟨i0, _, hu⟩ := (hinv.arrivePre_at r p np hnp).2 h2
    exact fun k hk => (hu k hk).trans (hu i hi).symm
  obtain ⟨nq, _, hnq⟩ := hinv.stage r q
  have h4q : 4 ≤ nq := by
    by_contra hlt4
    exact (hinv.waitPre_at r q nq hnq).1 (by omega) j hj
  obtain ⟨j0, hj0, harr, huj⟩ := (hinv.waitPre_at r q nq hnq).2 h4q
  have hj_eq : j = j0 := huj j hj
  subst hj_eq
  have hinj_pre : ∀ (u : Fin 2), ∀ o ∈ s.history,
      o.event? = some (cta r u, .bump ⟨preBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩) →
      o = .issued (cta r u) (arrivePreEmit r u) := by
    intro u o ho hev
    rcases hinv.legal o ho with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
      ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ <;>
      simp [Occurrence.event?, arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
        arrivePostEmit, waitPostEmit, preBarrier, postBarrier] at hev
    · obtain ⟨rfl, rfl⟩ := cta_inj hev.1; rfl
    · omega
  have hnoOther_pre : ∀ (u : Fin 2), ∀ o ∈ s.history, ∀ ae ∈ o.event?,
      ae.1 = cta r u → ae.2.bump? = some ⟨preBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩ →
      ae.2 = .bump ⟨preBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩ := by
    intro u o ho ae hae _ hb
    rcases hinv.legal o ho with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
      ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩
    all_goals
      simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      cases hae <;>
      simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
        arrivePostEmit, waitPostEmit, Event.bump?, preBarrier, postBarrier] at hb
    · have hr' : r' = r := Fin.ext hb; subst hr'; rfl
    · fin_cases r <;> fin_cases r' <;> simp at hb
  refine .single ⟨_, _, hi, hj, hlt, Or.inr (Or.inl ?_)⟩
  refine ⟨preBarrier r.val, cta r p, cta r q, .atomic .gpu .acqRel, .atomic .gpu .acqRel,
    [cta r 0, cta r 1], 1, trivial, by fin_cases r <;> rfl, by fin_cases r <;> simp [cta],
    by fin_cases p <;> simp, by fin_cases q <;> simp, by fin_cases r <;> rfl,
    Nat.zero_lt_one, hlt, by simp [hi, Occurrence.event?, arrivePreEmit],
    by simp [hj, Occurrence.event?, waitPreEmit], ?_, ?_, ?_⟩
  · intro x hx ae hae bump hbump hbc
    have hx' := List.mem_of_mem_take hx
    rcases hinv.legal x hx' with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
      ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩
    all_goals
      simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      cases hae <;>
      simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
        arrivePostEmit, waitPostEmit, Event.bump?, preBarrier, postBarrier] at hbump
    · subst hbump; simp only [preBarrier, Counter.rendezvous.injEq] at hbc
      have hr' : r' = r := Fin.ext hbc; subst hr'
      exact ⟨by fin_cases p'; exact List.mem_cons_self ..; exact List.mem_cons_of_mem _ (List.mem_cons_self ..), rfl⟩
    · subst hbump; simp only [preBarrier, postBarrier, Counter.rendezvous.injEq] at hbc
      omega
  · refine ⟨countP_arrive_take (Nat.lt_succ_self i) hi huniq_p (hinj_pre p) (hnoOther_pre p), ?_⟩
    intro who hwho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
    rcases hwho with rfl | rfl
    · obtain ⟨a, ha_lt, ha⟩ := harr 0
      obtain ⟨n0, _, hn0⟩ := hinv.stage r 0
      have h20 : 2 ≤ n0 := by by_contra h'; exact (hinv.arrivePre_at r 0 n0 hn0).1 (by omega) a ha
      obtain ⟨a0, _, hua⟩ := (hinv.arrivePre_at r 0 n0 hn0).2 h20
      have h1 := countP_arrive_take ha_lt ha (fun k hk => (hua k hk).trans (hua a ha).symm)
        (hinj_pre 0) (hnoOther_pre 0)
      exact Nat.le_of_eq h1.symm
    · obtain ⟨a, ha_lt, ha⟩ := harr 1
      obtain ⟨n1, _, hn1⟩ := hinv.stage r 1
      have h21 : 2 ≤ n1 := by by_contra h'; exact (hinv.arrivePre_at r 1 n1 hn1).1 (by omega) a ha
      obtain ⟨a1, _, hua⟩ := (hinv.arrivePre_at r 1 n1 hn1).2 h21
      have h1 := countP_arrive_take ha_lt ha (fun k hk => (hua k hk).trans (hua a ha).symm)
        (hinj_pre 1) (hnoOther_pre 1)
      exact Nat.le_of_eq h1.symm
  · exact ⟨rfl, rfl, by simp [Scope.covers, cta, Agent.rankOf], by simp [Scope.covers, cta, Agent.rankOf]⟩

private theorem round_hb_post {w : CellWrites} {s : Config PC} (hinv : RepInv s)
    {r p q : Fin 2} {i j : Nat} {cell : Addr}
    (hlt : i < j)
    (hi : s.history[i]? = some (Occurrence.issued (cta r p) (arrivePostEmit r p)))
    (hj : s.history[j]? = some (Occurrence.issued (cta r q) (waitPostEmit r q))) :
    HB (repairedLaunch w) s.history cell i j := by
  obtain ⟨np, _, hnp⟩ := hinv.stage r p
  have huniq_p : ∀ k, s.history[k]? = some (Occurrence.issued (cta r p) (arrivePostEmit r p)) → k = i := by
    have h12 : 12 ≤ np := by
      by_contra hlt12; exact (hinv.arrivePost_at r p np hnp).1 (by omega) i hi
    obtain ⟨i0, _, _, hu⟩ := (hinv.arrivePost_at r p np hnp).2 h12
    exact fun k hk => (hu k hk).trans (hu i hi).symm
  obtain ⟨nq, _, hnq⟩ := hinv.stage r q
  have h14q : 14 ≤ nq := by
    by_contra hlt14; exact (hinv.waitPost_at r q nq hnq).1 (by omega) j hj
  obtain ⟨j0, hj0, harr, huj⟩ := (hinv.waitPost_at r q nq hnq).2 h14q
  have hj_eq : j = j0 := huj j hj
  subst hj_eq
  have hinj_post : ∀ (u : Fin 2), ∀ o ∈ s.history,
      o.event? = some (cta r u, .bump ⟨postBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩) →
      o = .issued (cta r u) (arrivePostEmit r u) := by
    intro u o ho hev
    rcases hinv.legal o ho with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
      ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ <;>
      simp [Occurrence.event?, arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
        arrivePostEmit, waitPostEmit, preBarrier, postBarrier] at hev
    · omega
    · obtain ⟨rfl, rfl⟩ := cta_inj hev.1; rfl
  have hnoOther_post : ∀ (u : Fin 2), ∀ o ∈ s.history, ∀ ae ∈ o.event?,
      ae.1 = cta r u → ae.2.bump? = some ⟨postBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩ →
      ae.2 = .bump ⟨postBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩ := by
    intro u o ho ae hae _ hb
    rcases hinv.legal o ho with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
      ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩
    all_goals
      simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      cases hae <;>
      simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
        arrivePostEmit, waitPostEmit, Event.bump?, preBarrier, postBarrier] at hb
    · fin_cases r <;> fin_cases r' <;> simp at hb
    · have hr' : r' = r := Fin.ext (by omega); subst hr'; rfl
  refine .single ⟨_, _, hi, hj, hlt, Or.inr (Or.inl ?_)⟩
  refine ⟨postBarrier r.val, cta r p, cta r q, .atomic .gpu .acqRel, .atomic .gpu .acqRel,
    [cta r 0, cta r 1], 1, trivial, by fin_cases r <;> rfl, by fin_cases r <;> simp [cta],
    by fin_cases p <;> simp, by fin_cases q <;> simp, by fin_cases r <;> rfl,
    Nat.zero_lt_one, hlt, by simp [hi, Occurrence.event?, arrivePostEmit],
    by simp [hj, Occurrence.event?, waitPostEmit], ?_, ?_, ?_⟩
  · intro x hx ae hae bump hbump hbc
    have hx' := List.mem_of_mem_take hx
    rcases hinv.legal x hx' with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
      ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩
    all_goals
      simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      cases hae <;>
      simp [arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
        arrivePostEmit, waitPostEmit, Event.bump?, preBarrier, postBarrier] at hbump
    · subst hbump; simp only [preBarrier, postBarrier, Counter.rendezvous.injEq] at hbc; omega
    · subst hbump; simp only [postBarrier, Counter.rendezvous.injEq] at hbc
      have hr' : r' = r := Fin.ext (by omega); subst hr'
      exact ⟨by fin_cases p'; exact List.mem_cons_self ..; exact List.mem_cons_of_mem _ (List.mem_cons_self ..), rfl⟩
  · refine ⟨countP_arrive_take (Nat.lt_succ_self i) hi huniq_p (hinj_post p) (hnoOther_post p), ?_⟩
    intro who hwho
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
    rcases hwho with rfl | rfl
    · obtain ⟨a, ha_lt, ha⟩ := harr 0
      obtain ⟨n0, _, hn0⟩ := hinv.stage r 0
      have h120 : 12 ≤ n0 := by by_contra h'; exact (hinv.arrivePost_at r 0 n0 hn0).1 (by omega) a ha
      obtain ⟨a0, _, _, hua⟩ := (hinv.arrivePost_at r 0 n0 hn0).2 h120
      have h1 := countP_arrive_take ha_lt ha (fun k hk => (hua k hk).trans (hua a ha).symm)
        (hinj_post 0) (hnoOther_post 0)
      exact Nat.le_of_eq h1.symm
    · obtain ⟨a, ha_lt, ha⟩ := harr 1
      obtain ⟨n1, _, hn1⟩ := hinv.stage r 1
      have h121 : 12 ≤ n1 := by by_contra h'; exact (hinv.arrivePost_at r 1 n1 hn1).1 (by omega) a ha
      obtain ⟨a1, _, _, hua⟩ := (hinv.arrivePost_at r 1 n1 hn1).2 h121
      have h1 := countP_arrive_take ha_lt ha (fun k hk => (hua k hk).trans (hua a ha).symm)
        (hinj_post 1) (hnoOther_post 1)
      exact Nat.le_of_eq h1.symm
  · exact ⟨rfl, rfl, by simp [Scope.covers, cta, Agent.rankOf], by simp [Scope.covers, cta, Agent.rankOf]⟩

private theorem sync_hb_flag {w : CellWrites} {s : Config PC} (hinv : RepInv s)
    {src dst : Fin 2} {i j : Nat} {cell : Addr} (hlt : i < j)
    (hi : s.history[i]? = some (Occurrence.issued (cta src 0) (publishEmit src)))
    (hj : s.history[j]? = some (Occurrence.issued (cta dst 0) (pollEmit dst src))) :
    HB (repairedLaunch w) s.history cell i j := by
  apply SyncEdge.hb_of_readsFrom (rel := (cta src 0, (publishEmit src).event))
    (acq := (cta dst 0, (pollEmit dst src).event))
    (c := .word (flagCell src.val)) (m := .atomic .sys .release)
  · refine ⟨.word (flagCell src.val), .atomic .sys .release, .atomic .sys .acquire,
      rfl, rfl, ⟨rfl, rfl, trivial, trivial⟩⟩
  · simp [hi, Occurrence.event?, publishEmit]
  · simp [hj, Occurrence.event?, pollEmit]
  · rfl
  · refine ⟨hlt, fun k x hik hkj hx => ?_, by simp [Counter.IsBarrier]⟩
    have hx_mem : x ∈ s.history := List.mem_of_getElem? hx
    intro kd md hacc hwr
    rcases hinv.legal x hx_mem with ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩ |
      ⟨r', p', rfl⟩ | ⟨r', rfl⟩ | ⟨r', peer', rfl⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl⟩
    · cases kd <;> cases md <;> simp [Occurrence.access, flagCell, reduceCell] at hacc
    · cases kd <;> cases md <;> simp [Occurrence.access] at hacc
    · cases kd <;> cases md <;> simp [Occurrence.access, flagCell, reduceCell, outCell] at hacc
    · simp [Occurrence.access, arrivePreEmit, preBarrier, Event.accesses, Bump.accesses] at hacc
    · simp [Occurrence.access, waitPreEmit, preBarrier, Event.accesses] at hacc
    · simp [Occurrence.access, publishEmit, Event.accesses, flagCell] at hacc
      have hr' : r' = src := Fin.ext hacc.2.1.symm; subst r'
      obtain ⟨ns, _, hns⟩ := hinv.stage src 0
      have h6 : 6 ≤ ns := by by_contra h'; exact (hinv.publish_at src ns hns).1 (by omega) i hi
      obtain ⟨i0, _, _, huniq⟩ := (hinv.publish_at src ns hns).2 h6
      have := (huniq k hx).trans (huniq i hi).symm
      omega
    · simp [Occurrence.access, pollEmit, Event.accesses] at hacc
      rw [hacc.1] at hwr; simp [AccessKind.writes] at hwr
    · simp [Occurrence.access, arrivePostEmit, postBarrier, Event.accesses, Bump.accesses] at hacc
    · simp [Occurrence.access, waitPostEmit, postBarrier, Event.accesses] at hacc

/-- Universal cross-PE and intra-PE happens-before on `repairedLaunch`: on every
reachable run from `FlagsZero init`, rank `src` CTA `p`'s local top-k reduction
store happens-before rank `dst` CTA `p`'s allreduce load of `reduceCell src p`. -/
theorem repaired_localWrite_hb_allreduceRead (w : CellWrites) (init : DistState)
    (hz : FlagsZero init) (sched : Schedule) (final : Config PC)
    (hrun : Run (repairedLaunch w) ((repairedLaunch w).initial init) sched final)
    (src dst p : Fin 2) (i j : Nat)
    (hi : final.history[i]? = some (Occurrence.segment (cta src p) ∅ {reduceCell src.val p.val}))
    (hj : final.history[j]? = some (Occurrence.segment (cta dst p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell dst.val p.val})) :
    HB (repairedLaunch w) final.history (reduceCell src.val p.val) i j := by
  have hinv := inv_run hz hrun
  -- Walk backward from `allreduceRead(dst, p)` at `j`
  obtain ⟨ndp, _, hndp⟩ := hinv.stage dst p
  have hndp15 : ndp = 15 := by
    by_contra hne
    have hle14 : ndp ≤ 14 := by omega
    exact (hinv.allreduce_at dst p ndp hndp).1 hle14 j hj
  obtain ⟨j0, hj0, ⟨wp, hwp_lt, hwp⟩, huniq_j⟩ := (hinv.allreduce_at dst p ndp hndp).2 hndp15
  have hj_eq : j = j0 := huniq_j j hj; subst hj_eq
  -- `waitPost(dst, p)` at `wp` has `arrivePost(dst, 0)` at `ap < wp`
  obtain ⟨ndp', _, hndp'⟩ := hinv.stage dst p
  have hndp14 : 14 ≤ ndp' := by by_contra h'; exact (hinv.waitPost_at dst p ndp' hndp').1 (by omega) wp hwp
  obtain ⟨wp0, _, harrPost, huwp⟩ := (hinv.waitPost_at dst p ndp' hndp').2 hndp14
  have hwp_eq : wp = wp0 := huwp wp hwp; subst hwp_eq
  obtain ⟨ap, hap_lt, hap⟩ := harrPost 0
  -- `arrivePost(dst, 0)` at `ap` has `pollPeer(dst, src)` at `pl < ap`
  obtain ⟨nd0, _, hnd0⟩ := hinv.stage dst 0
  have hnd012 : 12 ≤ nd0 := by by_contra h'; exact (hinv.arrivePost_at dst 0 nd0 hnd0).1 (by omega) ap hap
  obtain ⟨ap0, _, hpl_all, huap⟩ := (hinv.arrivePost_at dst 0 nd0 hnd0).2 hnd012
  have hap_eq : ap = ap0 := huap ap hap; subst hap_eq
  obtain ⟨pl, hpl_lt, hpl⟩ := hpl_all rfl src
  -- `pollPeer(dst, src)` at `pl` has `publish(src)` at `pub < pl`
  have hnd0_pl : 8 + 2 * src.val ≤ nd0 := by
    by_contra h'; exact (hinv.poll_at dst src nd0 hnd0).1 (by omega) pl hpl
  obtain ⟨pl0, _, ⟨pub, hpub_lt, hpub⟩, hupl⟩ := (hinv.poll_at dst src nd0 hnd0).2 hnd0_pl
  have hpl_eq : pl = pl0 := hupl pl hpl; subst hpl_eq
  -- `publish(src)` at `pub` has `waitPre(src, 0)` at `wpre < pub`
  obtain ⟨ns0, _, hns0⟩ := hinv.stage src 0
  have hns06 : 6 ≤ ns0 := by by_contra h'; exact (hinv.publish_at src ns0 hns0).1 (by omega) pub hpub
  obtain ⟨pub0, _, ⟨wpre, hwpre_lt, hwpre⟩, hupub⟩ := (hinv.publish_at src ns0 hns0).2 hns06
  have hpub_eq : pub = pub0 := hupub pub hpub; subst hpub_eq
  -- `waitPre(src, 0)` at `wpre` has `arrivePre(src, p)` at `apre < wpre`
  have hns04 : 4 ≤ ns0 := by omega
  obtain ⟨wpre0, _, harrPre, huwpre⟩ := (hinv.waitPre_at src 0 ns0 hns0).2 hns04
  have hwpre_eq : wpre = wpre0 := huwpre wpre hwpre; subst hwpre_eq
  obtain ⟨apre, hapre_lt, hapre⟩ := harrPre p
  -- `arrivePre(src, p)` at `apre` has `localWrite(src, p)` at `lw < apre`, and `lw = i` by uniqueness!
  obtain ⟨lw, hlw_lt, hlw⟩ := hinv.local_before_arrivePre src p apre hapre
  obtain ⟨nsp, _, hnsp⟩ := hinv.stage src p
  have hnsp1 : 1 ≤ nsp := by by_contra h'; exact (hinv.localWrite_at src p nsp hnsp).1 (by omega) i hi
  obtain ⟨i0, _, hui⟩ := (hinv.localWrite_at src p nsp hnsp).2 hnsp1
  have hlw_eq : lw = i := (hui lw hlw).trans (hui i hi).symm
  subst hlw_eq
  -- Chain the 7 HB edges: lw --po--> apre --preBarrier--> wpre --po--> pub --sys--> pl --po--> ap --postBarrier--> wp --po--> j
  have e1 := po_hb (l := repairedLaunch w) (p := reduceCell src.val p.val) hlw_lt hlw hapre rfl rfl
  have e2 := round_hb_pre (w := w) hinv (cell := reduceCell src.val p.val) hapre_lt hapre hwpre
  have e3 := po_hb (l := repairedLaunch w) (p := reduceCell src.val p.val) hwpre_lt hwpre hpub rfl rfl
  have e4 := sync_hb_flag (w := w) hinv (cell := reduceCell src.val p.val) hpub_lt hpub hpl
  have e5 := po_hb (l := repairedLaunch w) (p := reduceCell src.val p.val) hpl_lt hpl hap rfl rfl
  have e6 := round_hb_post (w := w) hinv (cell := reduceCell src.val p.val) hap_lt hap hwp
  have e7 := po_hb (l := repairedLaunch w) (p := reduceCell src.val p.val) hwp_lt hwp hj rfl rfl
  exact e1.trans (e2.trans (e3.trans (e4.trans (e5.trans (e6.trans e7)))))

/-- Universal DRF for `repairedLaunch` from every initial state with zeroed
`topk_done_ptr[0]` flags. -/
theorem repaired_drf (w : CellWrites) (init : DistState) (hz : FlagsZero init) :
    DRF (repairedLaunch w) init := by
  intro sched final hrun hrav
  have hinv := inv_run hz hrun
  obtain ⟨i, j, x, y, cell, kd, kd', md, md', hij, hx, hy, hax, hay, hwr, hnotAt, hnotHB⟩ := hrav
  have hx_legal := hinv.legal x (List.mem_of_getElem? hx)
  have hy_legal := hinv.legal y (List.mem_of_getElem? hy)
  -- Classify `x`'s access to `cell`
  have haccess_cases : ∀ {idx : Nat} {o : Occurrence} {k' : AccessKind} {m' : Mode},
      final.history[idx]? = some o → LegalOcc o → o.access cell k' m' →
      (∃ r p : Fin 2, o = .segment (cta r p) ∅ {reduceCell r.val p.val} ∧
        cell = reduceCell r.val p.val ∧ k' = .store ∧ m' = .plain) ∨
      (∃ r p : Fin 2, o = .segment (cta r p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell r.val p.val} ∧
        ((cell = reduceCell 0 p.val ∨ cell = reduceCell 1 p.val) ∧ k' = .load ∧ m' = .plain ∨
         cell = outCell r.val p.val ∧ k' = .store ∧ m' = .plain)) ∨
      (∃ r : Fin 2, o = .issued (cta r 0) (publishEmit r) ∧
        cell = flagCell r.val ∧ k' = .store ∧ m' = .atomic .sys .release) ∨
      (∃ r peer : Fin 2, o = .issued (cta r 0) (pollEmit r peer) ∧
        cell = flagCell peer.val ∧ k' = .load ∧ m' = .atomic .sys .acquire) := by
    intro idx o k' m' _ hleg hacc
    rcases hleg with ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩ |
      ⟨r, rfl⟩ | ⟨r, peer, rfl⟩ | ⟨r, p, rfl⟩ | ⟨r, p, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hacc
      exact Or.inl ⟨r, p, rfl, hacc, rfl, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hacc
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hacc
      · exact Or.inr (Or.inl ⟨r, p, rfl, Or.inl ⟨hacc, rfl, rfl⟩⟩)
      · exact Or.inr (Or.inl ⟨r, p, rfl, Or.inr ⟨hacc, rfl, rfl⟩⟩)
    · simp [Occurrence.access, arrivePreEmit, preBarrier, Event.accesses, Bump.accesses] at hacc
    · simp [Occurrence.access, waitPreEmit, preBarrier, Event.accesses] at hacc
    · simp [Occurrence.access, publishEmit, Event.accesses] at hacc
      exact Or.inr (Or.inr (Or.inl ⟨r, rfl, hacc.2.1, hacc.1, hacc.2.2⟩))
    · simp [Occurrence.access, pollEmit, Event.accesses] at hacc
      exact Or.inr (Or.inr (Or.inr ⟨r, peer, rfl, hacc.2.1, hacc.1, hacc.2.2⟩))
    · simp [Occurrence.access, arrivePostEmit, postBarrier, Event.accesses, Bump.accesses] at hacc
    · simp [Occurrence.access, waitPostEmit, postBarrier, Event.accesses] at hacc
  rcases haccess_cases hx hx_legal hax with
    ⟨rx, px, rfl, hcx, rfl, rfl⟩ |
    ⟨rx, px, rfl, ⟨hcx, rfl, rfl⟩ | ⟨hcx, rfl, rfl⟩⟩ |
    ⟨rx, rfl, hcx, rfl, rfl⟩ |
    ⟨rx, peerx, rfl, hcx, rfl, rfl⟩ <;>
  rcases haccess_cases hy hy_legal hay with
    ⟨ry, py, rfl, hcy, rfl, rfl⟩ |
    ⟨ry, py, rfl, ⟨hcy, rfl, rfl⟩ | ⟨hcy, rfl, rfl⟩⟩ |
    ⟨ry, rfl, hcy, rfl, rfl⟩ |
    ⟨ry, peery, rfl, hcy, rfl, rfl⟩
  -- 1. localWrite vs localWrite: same cell → same (r, p) → unique index, contradicts i < j
  · have hEq := hcx.symm.trans hcy
    simp [reduceCell] at hEq
    have hr : rx = ry := Fin.ext hEq.1
    have hp : px = py := Fin.ext hEq.2
    subst hr; subst hp
    obtain ⟨n, _, hn⟩ := hinv.stage rx px
    have h1 : 1 ≤ n := by by_contra h'; exact (hinv.localWrite_at rx px n hn).1 (by omega) i hx
    obtain ⟨k0, _, hu⟩ := (hinv.localWrite_at rx px n hn).2 h1
    have := (hu i hx).trans (hu j hy).symm; omega
  -- 2. localWrite vs allreduceRead (load): HB holds by `repaired_localWrite_hb_allreduceRead`!
  · have hp : px = py := by
      rcases hcy with hcy | hcy <;> (have hEq := hcx.symm.trans hcy; simp [reduceCell] at hEq; exact Fin.ext hEq.2)
    subst hp
    rw [hcx] at hnotHB
    exact hnotHB (repaired_localWrite_hb_allreduceRead w init hz sched final hrun rx ry px i j hx hy)
  -- 3. localWrite vs allreduceRead (store): reduceCell ≠ outCell
  · have hEq := hcx.symm.trans hcy; simp [reduceCell, outCell] at hEq
  -- 4. localWrite vs publish: reduceCell ≠ flagCell
  · have hEq := hcx.symm.trans hcy; simp [reduceCell, flagCell] at hEq
  -- 5. localWrite vs poll: reduceCell ≠ flagCell
  · have hEq := hcx.symm.trans hcy; simp [reduceCell, flagCell] at hEq
  -- 6. allreduceRead (load) vs localWrite: impossible since localWrite HB allreduceRead implies j < i!
  · have hp : px = py := by
      rcases hcx with hcx | hcx <;> (have hEq := hcx.symm.trans hcy; simp [reduceCell] at hEq; exact Fin.ext hEq.2)
    subst hp
    have hlt := (repaired_localWrite_hb_allreduceRead w init hz sched final hrun ry rx px j i hy hx).lt
    omega
  -- 7. allreduceRead (load) vs allreduceRead (load): neither writes
  · simp [AccessKind.writes] at hwr
  -- 8. allreduceRead (load) vs allreduceRead (store): reduceCell ≠ outCell
  · rcases hcx with hcx | hcx <;> (have hEq := hcx.symm.trans hcy; simp [reduceCell, outCell] at hEq)
  -- 9. allreduceRead (load) vs publish: reduceCell ≠ flagCell
  · rcases hcx with hcx | hcx <;> (have hEq := hcx.symm.trans hcy; simp [reduceCell, flagCell] at hEq)
  -- 10. allreduceRead (load) vs poll: reduceCell ≠ flagCell
  · rcases hcx with hcx | hcx <;> (have hEq := hcx.symm.trans hcy; simp [reduceCell, flagCell] at hEq)
  -- 11. allreduceRead (store) vs localWrite: outCell ≠ reduceCell
  · have hEq := hcx.symm.trans hcy; simp [outCell, reduceCell] at hEq
  -- 12. allreduceRead (store) vs allreduceRead (load): outCell ≠ reduceCell
  · rcases hcy with hcy | hcy <;> (have hEq := hcx.symm.trans hcy; simp [outCell, reduceCell] at hEq)
  -- 13. allreduceRead (store) vs allreduceRead (store): unique index, contradicts i < j
  · have hEq := hcx.symm.trans hcy; simp [outCell] at hEq
    have hr : rx = ry := Fin.ext hEq.1
    have hp : px = py := Fin.ext hEq.2
    subst hr; subst hp
    obtain ⟨n, _, hn⟩ := hinv.stage rx px
    have h15 : n = 15 := by by_contra h'; exact (hinv.allreduce_at rx px n hn).1 (by omega) i hx
    obtain ⟨k0, _, _, hu⟩ := (hinv.allreduce_at rx px n hn).2 h15
    have := (hu i hx).trans (hu j hy).symm; omega
  -- 14. allreduceRead (store) vs publish: outCell ≠ flagCell
  · have hEq := hcx.symm.trans hcy; simp [outCell, flagCell] at hEq
  -- 15. allreduceRead (store) vs poll: outCell ≠ flagCell
  · have hEq := hcx.symm.trans hcy; simp [outCell, flagCell] at hEq
  -- 16. publish vs localWrite: flagCell ≠ reduceCell
  · have hEq := hcx.symm.trans hcy; simp [flagCell, reduceCell] at hEq
  -- 17. publish vs allreduceRead (load): flagCell ≠ reduceCell
  · rcases hcy with hcy | hcy <;> (have hEq := hcx.symm.trans hcy; simp [flagCell, reduceCell] at hEq)
  -- 18. publish vs allreduceRead (store): flagCell ≠ outCell
  · have hEq := hcx.symm.trans hcy; simp [flagCell, outCell] at hEq
  -- 19. publish vs publish: both .atomic .sys
  · exact hnotAt (by simp [Mode.AtomicFor, Scope.covers])
  -- 20. publish vs poll: both .atomic .sys
  · exact hnotAt (by simp [Mode.AtomicFor, Scope.covers])
  -- 21. poll vs localWrite: flagCell ≠ reduceCell
  · have hEq := hcx.symm.trans hcy; simp [flagCell, reduceCell] at hEq
  -- 22. poll vs allreduceRead (load): flagCell ≠ reduceCell
  · rcases hcy with hcy | hcy <;> (have hEq := hcx.symm.trans hcy; simp [flagCell, reduceCell] at hEq)
  -- 23. poll vs allreduceRead (store): flagCell ≠ outCell
  · have hEq := hcx.symm.trans hcy; simp [flagCell, outCell] at hEq
  -- 24. poll vs publish: both .atomic .sys
  · exact hnotAt (by simp [Mode.AtomicFor, Scope.covers])
  -- 25. poll vs poll: neither writes
  · simp [AccessKind.writes] at hwr

/-! ### Non-vacuous completion witness -/

private theorem symm_acc (a : Agent) (p : Addr) (hs : isSymm p.region = true)
    (hg : ∃ r, p.space = .global r) : AccessibleAt isSymm a p := by
  obtain ⟨r, hp⟩ := hg
  exact ⟨by rw [hp]; exact accessible_global a r, by rw [hp]; exact Or.inr hs⟩

private theorem no_inFlight_of_inv {s : Config PC} (hinv : RepInv s) (p : Addr) :
    ¬ InFlight s.trace p := by
  rintro ⟨t, hpos, _⟩
  change 0 < s.trace.countP _ - s.trace.countP _ at hpos
  have hzero : s.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    rw [Machine.trace, List.mem_filterMap] at hae
    obtain ⟨o, ho, heo⟩ := hae
    have hne : ae.2 ≠ .initiate t := by
      rcases hinv.legal o ho with ⟨r, p', rfl⟩ | ⟨r, p', rfl⟩ | ⟨r, p', rfl⟩ | ⟨r, p', rfl⟩ |
        ⟨r, p', rfl⟩ | ⟨r, rfl⟩ | ⟨r, peer, rfl⟩ | ⟨r, p', rfl⟩ | ⟨r, p', rfl⟩ <;>
        simp [Occurrence.event?, arrivePreEmit, waitPreEmit, publishEmit, pollEmit,
          arrivePostEmit, waitPostEmit] at heo <;>
        subst heo <;> intro h <;> cases h
    simp [hne]
  omega

private theorem segStep_of_ready {w : CellWrites} {s : Config PC} (hinv : RepInv s)
    (r p : Fin 2) (pc : PC) (mem : DistState)
    (atPC : s.pc (cta r p) = some (.ready pc))
    (hrun : ((repProgram w r p).segment pc).run s.mem = some mem) :
    step (repairedLaunch w) s (.agent (cta r p))
      { s with
        mem := mem
        history := s.history ++ [.segment (cta r p) (((repProgram w r p).segment pc).reads s.mem)
          (((repProgram w r p).segment pc).writes s.mem)]
        pc := Function.update s.pc (cta r p) (((repProgram w r p).next pc s.mem).cursor) } := by
  have hacc : ∀ q, q ∈ ((repProgram w r p).segment pc).reads s.mem ∪
      ((repProgram w r p).segment pc).writes s.mem →
      AccessibleAt isSymm (cta r p) q ∧ ¬ InFlight s.trace q := by
    intro q hq
    refine ⟨?_, no_inFlight_of_inv hinv q⟩
    cases pc <;> simp [repProgram, localStoreSeg, idleSeg, allreduceReadSeg] at hq
    · rw [hq]; exact symm_acc _ _ (by simp [isSymm, reduceCell]) ⟨r.val, rfl⟩
    · rcases hq with hq | hq | hq
      · rw [hq]; exact symm_acc _ _ (by simp [isSymm, outCell]) ⟨r.val, rfl⟩
      · rw [hq]; exact symm_acc _ _ (by simp [isSymm, reduceCell]) ⟨0, rfl⟩
      · rw [hq]; exact symm_acc _ _ (by simp [isSymm, reduceCell]) ⟨1, rfl⟩
  have hown : ((repProgram w r p).segment pc).agent = cta r p := by
    cases pc <;> rfl
  have hstep := step.segment (l := repairedLaunch w) (s := s) (a := cta r p) (pc := pc)
    (seg := (repProgram w r p).segment pc) atPC (congrArg (·.segment pc) (program_cta w r p).symm) hown hacc hrun
  simpa [program_cta] using hstep

private theorem fireStep_of_waiting {w : CellWrites} {s : Config PC} (hinv : RepInv s)
    (r p : Fin 2) (x : Emission) (k : List (Option MemCell) → PC) (mem : DistState) (v : Option MemCell)
    (atPC : s.pc (cta r p) = some (.waiting x [] k))
    (hown : x.actor = cta r p)
    (hacc : x.event.AccessibleBy isSymm x.actor)
    (hfire : Fire (repairedLaunch w) s.toMachine x mem s.pending v) :
    step (repairedLaunch w) s (.agent (cta r p))
      { mem := mem
        history := s.history ++ [.issued (cta r p) x]
        pending := s.pending
        pc := Function.update s.pc (cta r p) (some (.ready (k [v]))) } := by
  apply step.fire atPC
  · intro y hy; simp at hy; subst y; rw [hown]; simp [cta, Agent.within, Agent.cta?, Agent.rankOf]
  · exact FireGroup.cons hacc (fun _ q _ _ => no_inFlight_of_inv hinv q)
      (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hinv.pending_nil] at ho; cases ho))
      hfire (FireGroup.nil _)

/-- Concrete non-vacuity witness: from every `init` with `FlagsZero init`,
`repairedLaunch` admits a finite race-free completing schedule (`Completes`). -/
theorem repaired_completes (w : CellWrites) (init : DistState) (hz : FlagsZero init) :
    Completes (repairedLaunch w) init := by
  -- Helper: advance one CTA by a segment step, updating `RepInv`
  have doSeg : ∀ (s : Config PC), RepInv s → ∀ (r p : Fin 2) (pc : PC) (mem : DistState),
      s.pc (cta r p) = some (.ready pc) →
      ((repProgram w r p).segment pc).run s.mem = some mem →
      ∃ s', step (repairedLaunch w) s (.agent (cta r p)) s' ∧ RepInv s' ∧
        s'.pc = Function.update s.pc (cta r p) (((repProgram w r p).next pc s.mem).cursor) ∧
        s'.trace = s.trace ∧
        (∀ r' : Fin 2, s'.mem.cell (flagCell r'.val) = s.mem.cell (flagCell r'.val)) := by
    intro s hinv r p pc mem hpc hrun
    have hst := segStep_of_ready hinv r p pc mem hpc hrun
    have hinv' := inv_step hinv hst
    refine ⟨_, hst, hinv', rfl, by simp [Machine.trace, List.filterMap_append, Occurrence.event?], fun r' => ?_⟩
    cases pc <;> simp [repProgram, localStoreSeg, idleSeg, allreduceReadSeg] at hrun <;> subst hrun
    · rw [writeLocalCell_cell s.mem r p "symm_reduce_buffer" p.val _ (by fin_cases r <;> fin_cases p <;> rfl)]
      simp [flagCell]
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rfl
    · rw [writeLocalCell_cell s.mem r p "symm_output_buffer" p.val _ (by fin_cases r <;> fin_cases p <;> rfl)]
      simp [flagCell]
  -- Helper: advance one CTA by a single-event fire step, updating `RepInv`
  have doFire : ∀ (s : Config PC), RepInv s → ∀ (r p : Fin 2) (x : Emission) (k : List (Option MemCell) → PC)
      (mem : DistState) (v : Option MemCell),
      s.pc (cta r p) = some (.waiting x [] k) →
      x.actor = cta r p → x.event.AccessibleBy isSymm x.actor →
      Fire (repairedLaunch w) s.toMachine x mem s.pending v →
      ∃ s', step (repairedLaunch w) s (.agent (cta r p)) s' ∧ RepInv s' ∧
        s'.pc = Function.update s.pc (cta r p) (some (.ready (k [v]))) ∧
        s'.trace = s.trace ++ [(x.actor, x.event)] ∧ s'.mem = mem := by
    intro s hinv r p x k mem v hpc hown hacc hf
    have hst := fireStep_of_waiting hinv r p x k mem v hpc hown hacc hf
    exact ⟨_, hst, inv_step hinv hst, rfl, by simp [Machine.trace, List.filterMap_append, Occurrence.event?], rfl⟩
  -- Helper: chain `Run` with a single step
  have chain1 : ∀ {s0 s1 s2 : Config PC} {c : Choice} {cs : Schedule},
      step (repairedLaunch w) s0 c s1 → Run (repairedLaunch w) s1 cs s2 →
      Run (repairedLaunch w) s0 (c :: cs) s2 := fun h1 h2 => Run.cons h1 h2
  -- Build the 4-phase completing schedule:
  -- Phase 1: all 4 CTAs do localWrite + arrivePre (8 steps)
  let s0 := (repairedLaunch w).initial init
  have hi0 : RepInv s0 := inv_init w init hz
  -- Helper for 1 CTA doing localWrite + arrivePre
  have phase1One : ∀ (s : Config PC), RepInv s → ∀ (r p : Fin 2),
      s.pc (cta r p) = some (.ready .localWrite) →
      ∃ s' c1 c2, Run (repairedLaunch w) s [c1, c2] s' ∧ RepInv s' ∧
        s'.pc = Function.update s.pc (cta r p) (some (.ready .waitPre)) ∧
        s'.trace = s.trace ++ [(cta r p, (arrivePreEmit r p).event)] ∧
        (∀ r' : Fin 2, s'.mem.cell (flagCell r'.val) = s.mem.cell (flagCell r'.val)) := by
    intro s hs r p hpc
    obtain ⟨s1, hst1, hi1, hpc1, htr1, hfl1⟩ := doSeg s hs r p .localWrite _ hpc rfl
    have hpc1' : s1.pc (cta r p) = some (.waiting (arrivePreEmit r p) [] (fun _ => .waitPre)) := by
      rw [hpc1, Function.update_self]; rfl
    have hf1 : Fire (repairedLaunch w) s1.toMachine (arrivePreEmit r p) s1.mem s1.pending none := by
      simpa [arrivePreEmit, preBarrier, bumpMem] using
        Fire.bump (l := repairedLaunch w) (s := s1.toMachine) (cta r p)
          ⟨preBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩
          (Counter.value (repairedLaunch w).initialCount s1.trace (preBarrier r.val)) (fun _ => rfl)
    obtain ⟨s2, hst2, hi2, hpc2, htr2, hmem2⟩ :=
      doFire s1 hi1 r p (arrivePreEmit r p) (fun _ => .waitPre) s1.mem none hpc1' rfl
        (by intro _ _ _ h; simp [arrivePreEmit, preBarrier, Event.accesses, Bump.accesses] at h) hf1
    refine ⟨s2, .agent (cta r p), .agent (cta r p),
      Run.cons hst1 (Run.cons hst2 (Run.nil _)), hi2, ?_, ?_, ?_⟩
    · rw [hpc2, hpc1, Function.update_idem]
    · rw [htr2, htr1]; rfl
    · intro r'; rw [hmem2, hfl1]
  obtain ⟨s1, _, _, hr1, hi1, hpc1, htr1, hfl1⟩ := phase1One s0 hi0 0 0 (by simp [s0, Launch.initial, start_cta])
  obtain ⟨s2, _, _, hr2, hi2, hpc2, htr2, hfl2⟩ := phase1One s1 hi1 0 1 (by rw [hpc1, Function.update_of_ne (by decide)]; simp [s0, Launch.initial, start_cta])
  obtain ⟨s3, _, _, hr3, hi3, hpc3, htr3, hfl3⟩ := phase1One s2 hi2 1 0 (by rw [hpc2, Function.update_of_ne (by decide), hpc1, Function.update_of_ne (by decide)]; simp [s0, Launch.initial, start_cta])
  obtain ⟨s4, _, _, hr4, hi4, hpc4, htr4, hfl4⟩ := phase1One s3 hi3 1 1 (by rw [hpc3, Function.update_of_ne (by decide), hpc2, Function.update_of_ne (by decide), hpc1, Function.update_of_ne (by decide)]; simp [s0, Launch.initial, start_cta])
  -- Now both preBarriers have count 2!
  have htr4_eq : s4.trace = [(cta 0 0, (arrivePreEmit 0 0).event), (cta 0 1, (arrivePreEmit 0 1).event),
      (cta 1 0, (arrivePreEmit 1 0).event), (cta 1 1, (arrivePreEmit 1 1).event)] := by
    rw [htr4, htr3, htr2, htr1]; rfl
  -- Phase 2: all 4 CTAs pass waitPre (8 steps)
  have phase2One : ∀ (s : Config PC), RepInv s → ∀ (r p : Fin 2),
      s.pc (cta r p) = some (.ready .waitPre) →
      Counter.value (repairedLaunch w).initialCount s.trace (preBarrier r.val) = 2 →
      ∃ s' c1 c2, Run (repairedLaunch w) s [c1, c2] s' ∧ RepInv s' ∧
        s'.pc = Function.update s.pc (cta r p) (some (.ready (if p = 0 then .publish else .arrivePost))) ∧
        s'.trace = s.trace ++ [(cta r p, (waitPreEmit r p).event)] ∧
        (∀ r' : Fin 2, s'.mem.cell (flagCell r'.val) = s.mem.cell (flagCell r'.val)) := by
    intro s hs r p hpc hcnt
    obtain ⟨s1, hst1, hi1, hpc1, htr1, hfl1⟩ := doSeg s hs r p .waitPre _ hpc rfl
    have hpc1' : s1.pc (cta r p) = some (.waiting (waitPreEmit r p) [] (fun _ => if p = 0 then .publish else .arrivePost)) := by
      rw [hpc1, Function.update_self]; rfl
    have hf1 : Fire (repairedLaunch w) s1.toMachine (waitPreEmit r p) s1.mem s1.pending none := by
      simpa [waitPreEmit, preBarrier] using
        Fire.wait (l := repairedLaunch w) (s := s1.toMachine) (cta r p) (preBarrier r.val) .ge 2
          (.atomic .gpu .acqRel) 2 (by
            change some (Counter.value (repairedLaunch w).initialCount s1.trace (preBarrier r.val)) = some 2
            rw [htr1, hcnt]) (by simp [Cmp.holds])
    obtain ⟨s2, hst2, hi2, hpc2, htr2, hmem2⟩ :=
      doFire s1 hi1 r p (waitPreEmit r p) _ s1.mem none hpc1' rfl
        (by intro _ _ _ h; simp [waitPreEmit, preBarrier, Event.accesses] at h) hf1
    refine ⟨s2, .agent (cta r p), .agent (cta r p),
      Run.cons hst1 (Run.cons hst2 (Run.nil _)), hi2, ?_, ?_, ?_⟩
    · rw [hpc2, hpc1, Function.update_idem]
    · rw [htr2, htr1]; rfl
    · intro r'; rw [hmem2, hfl1]
  have hval_nonbump : ∀ (tr : Trace) (a : Agent) (c1 c2 : Counter) (cmp : Cmp) (n : Nat) (m : Mode),
      Counter.value (repairedLaunch w).initialCount (tr ++ [(a, .wait c1 cmp n m)]) c2 =
      Counter.value (repairedLaunch w).initialCount tr c2 := by
    intro tr a c1 c2 cmp n m
    unfold Counter.value
    rw [List.foldl_append]
    rfl
  have hpre0_4 : Counter.value (repairedLaunch w).initialCount s4.trace (preBarrier 0) = 2 := by
    rw [htr4_eq]; rfl
  have hpre1_4 : Counter.value (repairedLaunch w).initialCount s4.trace (preBarrier 1) = 2 := by
    rw [htr4_eq]; rfl
  obtain ⟨s5, _, _, hr5, hi5, hpc5, htr5, _⟩ := phase2One s4 hi4 0 0
    (by rw [hpc4, Function.update_of_ne (by decide), hpc3, Function.update_of_ne (by decide),
      hpc2, Function.update_of_ne (by decide), hpc1, Function.update_self]) hpre0_4
  obtain ⟨s6, _, _, hr6, hi6, hpc6, htr6, _⟩ := phase2One s5 hi5 0 1
    (by rw [hpc5, Function.update_of_ne (by decide), hpc4, Function.update_of_ne (by decide),
      hpc3, Function.update_of_ne (by decide), hpc2, Function.update_self])
    (by rw [htr5]; exact (hval_nonbump ..).trans hpre0_4)
  obtain ⟨s7, _, _, hr7, hi7, hpc7, htr7, _⟩ := phase2One s6 hi6 1 0
    (by rw [hpc6, Function.update_of_ne (by decide), hpc5, Function.update_of_ne (by decide),
      hpc4, Function.update_of_ne (by decide), hpc3, Function.update_self])
    (by rw [htr6, htr5]; simp [Counter.value, List.foldl_append, waitPreEmit]; exact hpre1_4)
  obtain ⟨s8, _, _, hr8, hi8, hpc8, htr8, _⟩ := phase2One s7 hi7 1 1
    (by rw [hpc7, Function.update_of_ne (by decide), hpc6, Function.update_of_ne (by decide),
      hpc5, Function.update_of_ne (by decide), hpc4, Function.update_self])
    (by rw [htr7, htr6, htr5]; simp [Counter.value, List.foldl_append, waitPreEmit]; exact hpre1_4)
  -- Phase 3a: CTA (0,0) and CTA (1,0) publish `topk_done_ptr[0] = 1`
  have publishOne : ∀ (s : Config PC), RepInv s → ∀ (r : Fin 2),
      s.pc (cta r 0) = some (.ready .publish) →
      ∃ s' c1 c2, Run (repairedLaunch w) s [c1, c2] s' ∧ RepInv s' ∧
        s'.pc = Function.update s.pc (cta r 0) (some (.ready .pollPeer0)) ∧
        s'.trace = s.trace ++ [(cta r 0, (publishEmit r).event)] := by
    intro s hs r hpc
    obtain ⟨s1, hst1, hi1, hpc1, htr1, _⟩ := doSeg s hs r 0 .publish _ hpc rfl
    have hpc1' : s1.pc (cta r 0) = some (.waiting (publishEmit r) [] (fun _ => .pollPeer0)) := by
      rw [hpc1, Function.update_self]; rfl
    have hf1 : Fire (repairedLaunch w) s1.toMachine (publishEmit r)
        (w.put s1.mem (flagCell r.val) (.of .nat 1)) s1.pending none :=
      Fire.store (cta r 0) (flagCell r.val) (.atomic .sys .release) (.of .nat 1)
    obtain ⟨s2, hst2, hi2, hpc2, htr2, _⟩ :=
      doFire s1 hi1 r 0 (publishEmit r) _ _ none hpc1' rfl
        (by intro _ q _ hq; simp [publishEmit, Event.accesses] at hq; rw [hq.2.1]; exact symm_acc _ _ (by simp [isSymm, flagCell]) ⟨r.val, rfl⟩) hf1
    exact ⟨s2, .agent (cta r 0), .agent (cta r 0), Run.cons hst1 (Run.cons hst2 (Run.nil _)),
      hi2, by rw [hpc2, hpc1, Function.update_idem], by rw [htr2, htr1]; rfl⟩
  obtain ⟨s9, _, _, hr9, hi9, hpc9, htr9⟩ := publishOne s8 hi8 0
    (by rw [hpc8, Function.update_of_ne (by decide), hpc7, Function.update_of_ne (by decide),
      hpc6, Function.update_of_ne (by decide), hpc5, Function.update_self]; rfl)
  obtain ⟨s10, _, _, hr10, hi10, hpc10, htr10⟩ := publishOne s9 hi9 1
    (by rw [hpc9, Function.update_of_ne (by decide), hpc8, Function.update_of_ne (by decide),
      hpc7, Function.update_self]; rfl)
  -- Phase 3b: CTA (0,0) and CTA (1,0) poll peer 0 and peer 1 (both flags are now 1 via `RepInv.flag_val`)
  have pollBoth : ∀ (s : Config PC), RepInv s → ∀ (r : Fin 2),
      s.pc (cta r 0) = some (.ready .pollPeer0) →
      (∀ peer : Fin 2, s.mem.cell (flagCell peer.val) = .of .nat 1) →
      ∃ s' c1 c2 c3 c4, Run (repairedLaunch w) s [c1, c2, c3, c4] s' ∧ RepInv s' ∧
        s'.pc = Function.update s.pc (cta r 0) (some (.ready .arrivePost)) ∧
        s'.trace = s.trace ++ [(cta r 0, (pollEmit r 0).event), (cta r 0, (pollEmit r 1).event)] ∧
        (∀ peer : Fin 2, s'.mem.cell (flagCell peer.val) = .of .nat 1) := by
    intro s hs r hpc hflags
    obtain ⟨s1, hst1, hi1, hpc1, htr1, hfl1⟩ := doSeg s hs r 0 .pollPeer0 _ hpc rfl
    have hpc1' : s1.pc (cta r 0) = some (.waiting (pollEmit r 0) [] (fun _ => .pollPeer1)) := by
      rw [hpc1, Function.update_self]; rfl
    have hf1 : Fire (repairedLaunch w) s1.toMachine (pollEmit r 0) s1.mem s1.pending (some (.of .nat 1)) :=
      Fire.wait (cta r 0) (.word (flagCell 0)) .eq 1 (.atomic .sys .acquire) 1
        (by
          change (s1.mem.cell (flagCell 0)).readAs .nat = some 1
          have h0 := hfl1 0; have hf0 := hflags 0; dsimp at h0 hf0
          rw [h0, hf0]; rfl) (by simp [Cmp.holds])
    obtain ⟨s2, hst2, hi2, hpc2, htr2, hmem2⟩ :=
      doFire s1 hi1 r 0 (pollEmit r 0) _ s1.mem (some (.of .nat 1)) hpc1' rfl
        (by intro _ q _ hq; simp [pollEmit, Event.accesses] at hq; rw [hq.2.1]; exact symm_acc _ _ (by simp [isSymm, flagCell]) ⟨0, rfl⟩) hf1
    have hpc2' : s2.pc (cta r 0) = some (.ready .pollPeer1) := by rw [hpc2, Function.update_self]
    obtain ⟨s3, hst3, hi3, hpc3, htr3, hfl3⟩ := doSeg s2 hi2 r 0 .pollPeer1 _ hpc2' rfl
    have hpc3' : s3.pc (cta r 0) = some (.waiting (pollEmit r 1) [] (fun _ => .arrivePost)) := by
      rw [hpc3, Function.update_self]; rfl
    have hf2 : Fire (repairedLaunch w) s3.toMachine (pollEmit r 1) s3.mem s3.pending (some (.of .nat 1)) :=
      Fire.wait (cta r 0) (.word (flagCell 1)) .eq 1 (.atomic .sys .acquire) 1
        (by
          change (s3.mem.cell (flagCell 1)).readAs .nat = some 1
          have h3 := hfl3 1; have h1 := hfl1 1; have hf1' := hflags 1; dsimp at h3 h1 hf1'
          rw [h3, hmem2, h1, hf1']; rfl) (by simp [Cmp.holds])
    obtain ⟨s4, hst4, hi4, hpc4, htr4, hmem4⟩ :=
      doFire s3 hi3 r 0 (pollEmit r 1) _ s3.mem (some (.of .nat 1)) hpc3' rfl
        (by intro _ q _ hq; simp [pollEmit, Event.accesses] at hq; rw [hq.2.1]; exact symm_acc _ _ (by simp [isSymm, flagCell]) ⟨1, rfl⟩) hf2
    refine ⟨s4, _, _, _, _, Run.cons hst1 (Run.cons hst2 (Run.cons hst3 (Run.cons hst4 (Run.nil _)))),
      hi4, ?_, ?_, fun peer => by rw [hmem4, hfl3, hmem2, hfl1, hflags]⟩
    · rw [hpc4, hpc3, hpc2, hpc1, Function.update_idem, Function.update_idem, Function.update_idem]
    · rw [htr4, htr3, htr2, htr1, List.append_assoc]; rfl
  have hflags10 : ∀ peer : Fin 2, s10.mem.cell (flagCell peer.val) = .of .nat 1 := by
    intro peer
    have hpc_p : s10.pc (cta peer 0) = some (.ready .pollPeer0) := by
      fin_cases peer
      · change s10.pc (cta 0 0) = _
        rw [hpc10, Function.update_of_ne (by decide), hpc9, Function.update_self]
      · change s10.pc (cta 1 0) = _
        rw [hpc10, Function.update_self]
    simpa using hi10.flag_val peer 6 ⟨rfl, hpc_p⟩
  obtain ⟨s11, _, _, _, _, hr11, hi11, hpc11, htr11, hfl11⟩ := pollBoth s10 hi10 0
    (by rw [hpc10, Function.update_of_ne (by decide), hpc9, Function.update_self]) hflags10
  obtain ⟨s12, _, _, _, _, hr12, hi12, hpc12, htr12, _⟩ := pollBoth s11 hi11 1
    (by rw [hpc11, Function.update_of_ne (by decide), hpc10, Function.update_self]) hfl11
  -- Phase 4a: all 4 CTAs arrive at postBarrier
  have postArriveOne : ∀ (s : Config PC), RepInv s → ∀ (r p : Fin 2),
      s.pc (cta r p) = some (.ready .arrivePost) →
      ∃ s' c1 c2, Run (repairedLaunch w) s [c1, c2] s' ∧ RepInv s' ∧
        s'.pc = Function.update s.pc (cta r p) (some (.ready .waitPost)) ∧
        s'.trace = s.trace ++ [(cta r p, (arrivePostEmit r p).event)] := by
    intro s hs r p hpc
    obtain ⟨s1, hst1, hi1, hpc1, htr1, _⟩ := doSeg s hs r p .arrivePost _ hpc rfl
    have hpc1' : s1.pc (cta r p) = some (.waiting (arrivePostEmit r p) [] (fun _ => .waitPost)) := by
      rw [hpc1, Function.update_self]; rfl
    have hf1 : Fire (repairedLaunch w) s1.toMachine (arrivePostEmit r p) s1.mem s1.pending none := by
      simpa [arrivePostEmit, postBarrier, bumpMem] using
        Fire.bump (l := repairedLaunch w) (s := s1.toMachine) (cta r p)
          ⟨postBarrier r.val, .add, 1, .atomic .gpu .acqRel⟩
          (Counter.value (repairedLaunch w).initialCount s1.trace (postBarrier r.val)) (fun _ => rfl)
    obtain ⟨s2, hst2, hi2, hpc2, htr2, _⟩ :=
      doFire s1 hi1 r p (arrivePostEmit r p) _ s1.mem none hpc1' rfl
        (by intro _ _ _ h; simp [arrivePostEmit, postBarrier, Event.accesses, Bump.accesses] at h) hf1
    exact ⟨s2, .agent (cta r p), .agent (cta r p), Run.cons hst1 (Run.cons hst2 (Run.nil _)),
      hi2, by rw [hpc2, hpc1, Function.update_idem], by rw [htr2, htr1]; rfl⟩
  obtain ⟨s13, _, _, hr13, hi13, hpc13, htr13⟩ := postArriveOne s12 hi12 0 0
    (by rw [hpc12, Function.update_of_ne (by decide), hpc11, Function.update_self])
  obtain ⟨s14, _, _, hr14, hi14, hpc14, htr14⟩ := postArriveOne s13 hi13 0 1
    (by rw [hpc13, Function.update_of_ne (by decide), hpc12, Function.update_of_ne (by decide),
      hpc11, Function.update_of_ne (by decide), hpc10, Function.update_of_ne (by decide),
      hpc9, Function.update_of_ne (by decide), hpc8, Function.update_of_ne (by decide),
      hpc7, Function.update_of_ne (by decide), hpc6, Function.update_self]; rfl)
  obtain ⟨s15, _, _, hr15, hi15, hpc15, htr15⟩ := postArriveOne s14 hi14 1 0
    (by rw [hpc14, Function.update_of_ne (by decide), hpc13, Function.update_of_ne (by decide),
      hpc12, Function.update_self])
  obtain ⟨s16, _, _, hr16, hi16, hpc16, htr16⟩ := postArriveOne s15 hi15 1 1
    (by rw [hpc15, Function.update_of_ne (by decide), hpc14, Function.update_of_ne (by decide),
      hpc13, Function.update_of_ne (by decide), hpc12, Function.update_of_ne (by decide),
      hpc11, Function.update_of_ne (by decide), hpc10, Function.update_of_ne (by decide),
      hpc9, Function.update_of_ne (by decide), hpc8, Function.update_self]; rfl)
  -- Check both postBarriers have count 2 at `s16`!
  have htr12_post0 : Counter.value (repairedLaunch w).initialCount s12.trace (postBarrier 0) = 0 := by
    rw [htr12, htr11, htr10, htr9, htr8, htr7, htr6, htr5, htr4_eq]; rfl
  have htr12_post1 : Counter.value (repairedLaunch w).initialCount s12.trace (postBarrier 1) = 0 := by
    rw [htr12, htr11, htr10, htr9, htr8, htr7, htr6, htr5, htr4_eq]; rfl
  have hpost0_16 : Counter.value (repairedLaunch w).initialCount s16.trace (postBarrier 0) = 2 := by
    rw [htr16, htr15, htr14, htr13]
    simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, arrivePostEmit, postBarrier]
    change (Counter.value (repairedLaunch w).initialCount s12.trace (postBarrier 0)) + 1 + 1 = 2
    rw [htr12_post0]
  have hpost1_16 : Counter.value (repairedLaunch w).initialCount s16.trace (postBarrier 1) = 2 := by
    rw [htr16, htr15, htr14, htr13]
    simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, arrivePostEmit, postBarrier]
    change (Counter.value (repairedLaunch w).initialCount s12.trace (postBarrier 1)) + 1 + 1 = 2
    rw [htr12_post1]
  -- Phase 4b: all 4 CTAs pass waitPost + allreduceRead → finish!
  have finishOne : ∀ (s : Config PC), RepInv s → ∀ (r p : Fin 2),
      s.pc (cta r p) = some (.ready .waitPost) →
      Counter.value (repairedLaunch w).initialCount s.trace (postBarrier r.val) = 2 →
      ∃ s' c1 c2 c3, Run (repairedLaunch w) s [c1, c2, c3] s' ∧ RepInv s' ∧
        s'.pc = Function.update s.pc (cta r p) none ∧
        s'.trace = s.trace ++ [(cta r p, (waitPostEmit r p).event)] := by
    intro s hs r p hpc hcnt
    obtain ⟨s1, hst1, hi1, hpc1, htr1, _⟩ := doSeg s hs r p .waitPost _ hpc rfl
    have hpc1' : s1.pc (cta r p) = some (.waiting (waitPostEmit r p) [] (fun _ => .allreduceRead)) := by
      rw [hpc1, Function.update_self]; rfl
    have hf1 : Fire (repairedLaunch w) s1.toMachine (waitPostEmit r p) s1.mem s1.pending none := by
      simpa [waitPostEmit, postBarrier] using
        Fire.wait (l := repairedLaunch w) (s := s1.toMachine) (cta r p) (postBarrier r.val) .ge 2
          (.atomic .gpu .acqRel) 2 (by
            change some (Counter.value (repairedLaunch w).initialCount s1.trace (postBarrier r.val)) = some 2
            rw [htr1, hcnt]) (by simp [Cmp.holds])
    obtain ⟨s2, hst2, hi2, hpc2, htr2, _⟩ :=
      doFire s1 hi1 r p (waitPostEmit r p) _ s1.mem none hpc1' rfl
        (by intro _ _ _ h; simp [waitPostEmit, postBarrier, Event.accesses] at h) hf1
    have hpc2' : s2.pc (cta r p) = some (.ready .allreduceRead) := by rw [hpc2, Function.update_self]
    obtain ⟨s3, hst3, hi3, hpc3, htr3, _⟩ := doSeg s2 hi2 r p .allreduceRead _ hpc2' rfl
    refine ⟨s3, _, _, _, Run.cons hst1 (Run.cons hst2 (Run.cons hst3 (Run.nil _))), hi3, ?_, ?_⟩
    · rw [hpc3, hpc2, hpc1, Function.update_idem, Function.update_idem]; rfl
    · rw [htr3, htr2, htr1]; rfl
  obtain ⟨s17, _, _, _, hr17, hi17, hpc17, htr17⟩ := finishOne s16 hi16 0 0
    (by rw [hpc16, Function.update_of_ne (by decide), hpc15, Function.update_of_ne (by decide),
      hpc14, Function.update_of_ne (by decide), hpc13, Function.update_self]) hpost0_16
  obtain ⟨s18, _, _, _, hr18, hi18, hpc18, htr18⟩ := finishOne s17 hi17 0 1
    (by rw [hpc17, Function.update_of_ne (by decide), hpc16, Function.update_of_ne (by decide),
      hpc15, Function.update_of_ne (by decide), hpc14, Function.update_self])
    (by rw [htr17]; simp [Counter.value, List.foldl_append, waitPostEmit]; exact hpost0_16)
  obtain ⟨s19, _, _, _, hr19, hi19, hpc19, htr19⟩ := finishOne s18 hi18 1 0
    (by rw [hpc18, Function.update_of_ne (by decide), hpc17, Function.update_of_ne (by decide),
      hpc16, Function.update_of_ne (by decide), hpc15, Function.update_self])
    (by rw [htr18, htr17]; simp [Counter.value, List.foldl_append, waitPostEmit]; exact hpost1_16)
  obtain ⟨s20, _, _, _, hr20, hi20, hpc20, _⟩ := finishOne s19 hi19 1 1
    (by rw [hpc19, Function.update_of_ne (by decide), hpc18, Function.update_of_ne (by decide),
      hpc17, Function.update_of_ne (by decide), hpc16, Function.update_self])
    (by rw [htr19, htr18, htr17]; simp [Counter.value, List.foldl_append, waitPostEmit]; exact hpost1_16)
  -- Concatenate all Run segments
  have run_append : ∀ {a b c : Config PC} {l1 l2 : Schedule},
      Run (repairedLaunch w) a l1 b → Run (repairedLaunch w) b l2 c →
      Run (repairedLaunch w) a (l1 ++ l2) c := by
    intro a b c l1 l2 h1 h2
    induction h1 with
    | nil => exact h2
    | cons st _ ih => exact Run.cons st (ih h2)
  have hfull := run_append hr1 (run_append hr2 (run_append hr3 (run_append hr4
    (run_append hr5 (run_append hr6 (run_append hr7 (run_append hr8
    (run_append hr9 (run_append hr10 (run_append hr11 (run_append hr12
    (run_append hr13 (run_append hr14 (run_append hr15 (run_append hr16
    (run_append hr17 (run_append hr18 (run_append hr19 hr20))))))))))))))))))
  refine ⟨_, s20, hfull, ⟨?_, fun o ho => by rw [hi20.pending_nil] at ho; cases ho⟩,
    repaired_drf w init hz _ _ hfull⟩
  intro a
  by_cases ha : ∃ r p : Fin 2, a = cta r p
  · obtain ⟨r, p, rfl⟩ := ha
    fin_cases r <;> fin_cases p
    · change s20.pc (cta 0 0) = none
      rw [hpc20, Function.update_of_ne (by decide), hpc19, Function.update_of_ne (by decide),
        hpc18, Function.update_of_ne (by decide), hpc17, Function.update_self]
    · change s20.pc (cta 0 1) = none
      rw [hpc20, Function.update_of_ne (by decide), hpc19, Function.update_of_ne (by decide),
        hpc18, Function.update_self]
    · change s20.pc (cta 1 0) = none
      rw [hpc20, Function.update_of_ne (by decide), hpc19, Function.update_self]
    · change s20.pc (cta 1 1) = none
      rw [hpc20, Function.update_self]
  · push Not at ha
    exact hi20.other_pc a ha

#axiomsClean repaired_sound
#axiomsClean repaired_localWrite_hb_allreduceRead
#axiomsClean repaired_drf
#axiomsClean repaired_completes
#print_trust_assumptions repaired_sound
#print_trust_assumptions repaired_localWrite_hb_allreduceRead
#print_trust_assumptions repaired_drf
#print_trust_assumptions repaired_completes

end VeriTile.Bench.MoeReduceAR.RepairedProtocol
