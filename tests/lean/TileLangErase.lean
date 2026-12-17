import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.8 (#102), first part: the reordering lemma, the `order`/`stage` schedule, the
negative example and `T.annotate_layout` erasure. -/
namespace TileLangEraseTests
open Lean VeriTile.TileLang VeriTile.TileLang.Erase

-- The schedule of the negative example: each read runs one key earlier than its write.
#guard pipelineSteps 2 2 [0, 1] [1, 0] == [(0, 1), (0, 0), (1, 1), (1, 0)]
#guard serialSteps 2 2 == [(0, 0), (0, 1), (1, 0), (1, 1)]
-- A three-stage copy/compute split (`stage = [0, 0, 1]`) runs iteration `i + 1`'s loads
-- before iteration `i`'s compute.
#guard pipelineSteps 2 3 [0, 1, 2] [0, 0, 1] ==
  [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)]

/-- Non-vacuous witness for `runSteps_eq_of_perm` (signed-row witness, #102): steps that add
to a counter commute, so a reordering that swaps them keeps the result. -/
theorem addReorder : runSteps (fun (a s : Nat) => s + a) [1, 2, 3] 0 =
    runSteps (fun (a s : Nat) => s + a) [3, 1, 2] 0 :=
  runSteps_eq_of_perm _ (by decide) (fun _ _ _ _ s => Nat.add_right_comm s _ _) 0

/-- `T.annotate_layout` leaves; `T.use_swizzle` and the other calls stay. -/
private def layoutCall : TileOpCall := ⟨`T.annotate_layout, []⟩
private def swizzleCall : TileOpCall := ⟨`T.use_swizzle, []⟩
private def gemmCall : TileOpCall := ⟨`T.gemm, []⟩
#guard eraseAnnotateLayout [layoutCall, gemmCall, swizzleCall, layoutCall] == [gemmCall, swizzleCall]

/-! ### The standard `order = [0, 1]`, `stage = [0, 1]` schedule (#102 Q2 (a))

With one buffer per declared name it fails the obligation of `pipelineSteps_eq_serial`
(`stage01_fails_obligation`, the acceptance negative of #102). A caller that models two buffer
versions meets it (`twoBufPipelined`, the signed-row witness). The pin's documented
`order = [1, 0]`, `stage = [0, 1]` is the serial order here (`order10_serial`). -/

/-- The copy of iteration `i + 1` runs before the compute of iteration `i`. -/
theorem stage01_schedule : pipelineSteps 2 2 [0, 1] [0, 1] = [(0, 0), (1, 0), (0, 1), (1, 1)] := by
  have hs : serialSteps 2 2 = [(0, 0), (0, 1), (1, 0), (1, 1)] := by decide
  have hp := pipelineSteps_perm 2 2 [0, 1] [0, 1]
  rw [hs] at hp
  have keys : ∀ a ∈ [(0, 0), (0, 1), (1, 0), (1, 1)], ∀ b ∈ [(0, 0), (1, 0), (0, 1), (1, 1)],
      keyLe (pipelineKey [0, 1] [0, 1] a) (pipelineKey [0, 1] [0, 1] b) = true →
      keyLe (pipelineKey [0, 1] [0, 1] b) (pipelineKey [0, 1] [0, 1] a) = true → a = b := by
    decide
  refine List.Perm.eq_of_pairwise ?_ (pipelineSteps_sorted 2 2 [0, 1] [0, 1]) (by decide)
    (hp.trans (by decide))
  intro a b ha hb
  exact keys a (hp.mem_iff.mp ha) b hb

theorem stage01_reorders : pipelineSteps 2 2 [0, 1] [0, 1] ≠ serialSteps 2 2 := by
  rw [stage01_schedule]; decide

/-- On one buffer the log is `[2, 2]`, not `[1, 2]`. -/
theorem stage01_ne_serial :
    runSteps writeRead (pipelineSteps 2 2 [0, 1] [0, 1]) (0, []) = (2, [2, 2]) ∧
    runSteps writeRead (serialSteps 2 2) (0, []) = (2, [1, 2]) := by
  rw [stage01_schedule]; decide

/-- The acceptance negative of #102: the write of iteration 1 and the read of iteration 0 run in
opposite orders and do not commute, so the obligation fails. -/
theorem stage01_fails_obligation : ¬ ∀ x y, [x, y].Sublist (pipelineSteps 2 2 [0, 1] [0, 1]) →
    [y, x].Sublist (serialSteps 2 2) → Commutes writeRead x y := by
  intro h
  have := h (1, 0) (0, 1) (by rw [stage01_schedule]; decide) (by decide) (0, [])
  revert this; decide

/-- Two buffers indexed by iteration parity: `(i, 0)` writes `i + 1` to buffer `i % 2`,
`(i, 1)` logs buffer `i % 2`. -/
def twoBuf : Nat × Nat → (Nat × Nat) × List Nat → (Nat × Nat) × List Nat
  | (i, 0), ((b0, b1), o) => (if i % 2 = 0 then (i + 1, b1) else (b0, i + 1), o)
  | (i, _), ((b0, b1), o) => ((b0, b1), o ++ [if i % 2 = 0 then b0 else b1])

/-- Witness for `pipelineSteps_eq_serial` (signed-row witness, #102) that exercises the
per-pair obligation: with two buffers, the reordering `stage = [0, 1]` schedule meets it (the
only reversed pair, write 1 / read 0, commutes), although write 0 / read 0 does not commute
(`twoBuf_not_all_commute`). -/
theorem twoBufPipelined :
    runSteps twoBuf (pipelineSteps 2 2 [0, 1] [0, 1]) ((0, 0), []) =
    runSteps twoBuf (serialSteps 2 2) ((0, 0), []) :=
  pipelineSteps_eq_serial _ 2 2 _ _ (by
    rw [stage01_schedule]
    intro x y hxy hyx
    have hs : serialSteps 2 2 = [(0, 0), (0, 1), (1, 0), (1, 1)] := by decide
    rw [hs] at hyx
    have key : ∀ x ∈ [(0, 0), (1, 0), (0, 1), (1, 1)], ∀ y ∈ [(0, 0), (1, 0), (0, 1), (1, 1)],
        [x, y].Sublist [(0, 0), (1, 0), (0, 1), (1, 1)] →
        [y, x].Sublist [(0, 0), (0, 1), (1, 0), (1, 1)] → x = (1, 0) ∧ y = (0, 1) := by decide
    obtain ⟨rfl, rfl⟩ := key x (hxy.subset (by simp)) y (hxy.subset (by simp)) hxy hyx
    intro s; obtain ⟨⟨b0, b1⟩, o⟩ := s; simp [twoBuf]) _

theorem twoBuf_not_all_commute : ¬ Commutes twoBuf (0, 0) (0, 1) := by
  intro h; have := h ((0, 0), []); revert this; decide

/-- The pin's documented example `order = [1, 0]`, `stage = [0, 1]` is the serial order here. -/
theorem order10_serial : pipelineSteps 2 2 [1, 0] [0, 1] = serialSteps 2 2 := by
  have hs : serialSteps 2 2 = [(0, 0), (0, 1), (1, 0), (1, 1)] := by decide
  have hp := pipelineSteps_perm 2 2 [1, 0] [0, 1]
  rw [hs] at hp ⊢
  have keys : ∀ a ∈ [(0, 0), (0, 1), (1, 0), (1, 1)], ∀ b ∈ [(0, 0), (0, 1), (1, 0), (1, 1)],
      keyLe (pipelineKey [1, 0] [0, 1] a) (pipelineKey [1, 0] [0, 1] b) = true →
      keyLe (pipelineKey [1, 0] [0, 1] b) (pipelineKey [1, 0] [0, 1] a) = true → a = b := by
    decide
  refine List.Perm.eq_of_pairwise ?_ (pipelineSteps_sorted 2 2 [1, 0] [0, 1]) (by decide)
    (hp.trans (by decide))
  intro a b ha hb
  exact keys a (hp.mem_iff.mp ha) b hb

#axiomsClean runSteps_eq_of_perm
#axiomsClean pipelineSteps_perm
#axiomsClean pipelineSteps_sorted
#axiomsClean pipelineSteps_identity
#axiomsClean pipelineSteps_eq_serial
#axiomsClean pipelineSteps_writeRead
#axiomsClean writeRead_pipelined_ne_serial
#axiomsClean eraseAnnotateLayout_runSteps
#axiomsClean addReorder
#axiomsClean twoBufPipelined
#axiomsClean twoBuf_not_all_commute
#axiomsClean stage01_schedule
#axiomsClean stage01_reorders
#axiomsClean stage01_ne_serial
#axiomsClean stage01_fails_obligation
#axiomsClean order10_serial
#print_trust_assumptions runSteps_eq_of_perm
#print_trust_assumptions pipelineSteps_eq_serial
#print_trust_assumptions writeRead_pipelined_ne_serial
#print_trust_assumptions eraseAnnotateLayout_runSteps

/-! ### Source-accepted `order` narrowing (#102 Q5c (i′), unsigned) -/

-- Source-accepted orders: exact length `k` and distinct values (`inject_pipeline.cc:3238-3247, 3619, 3626`).
#guard decide (ValidOrder 2 [0, 1])
#guard decide (ValidOrder 2 [1, 0])
#guard decide (ValidOrder 3 [0, 2, 5])
#guard pipelineStepsChecked 2 2 [0, 1] [0, 1] == some [(0, 0), (1, 0), (0, 1), (1, 1)]
#guard pipelineStepsChecked 2 3 [0, 1, 2] [0, 0, 1] ==
  some [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2)]

-- Rejected by Q5c (i′): duplicate `order` values or wrong `order`/`stage` length.
#guard !decide (ValidOrder 2 [0, 0])
#guard pipelineStepsChecked 2 2 [0, 0] [0, 1] == none
#guard pipelineStepsChecked 2 3 [0, 1, 0] [0, 0, 1] == none
#guard pipelineStepsChecked 2 2 [0] [0, 1] == none
#guard pipelineStepsChecked 2 2 [] [0, 1] == none
#guard pipelineStepsChecked 2 2 [0, 1, 2] [0, 1] == none
#guard pipelineStepsChecked 2 2 [0, 1] [0] == none
#guard pipelineStepsChecked 2 2 [0, 1] [0, 1, 2] == none

/-- Checked witness using `pipelineStepsChecked_eq_serial` on `twoBuf` with source-accepted
`order = [0, 1]`, `stage = [0, 1]`. -/
theorem twoBufPipelinedChecked :
    runSteps twoBuf (pipelineSteps 2 2 [0, 1] [0, 1]) ((0, 0), []) =
    runSteps twoBuf (serialSteps 2 2) ((0, 0), []) :=
  pipelineStepsChecked_eq_serial _ 2 2 [0, 1] [0, 1]
    ((pipelineStepsChecked_eq_some_iff 2 2 [0, 1] [0, 1] _).mpr ⟨by decide, rfl⟩)
    (by
      rw [stage01_schedule]
      intro x y hxy hyx
      have hs : serialSteps 2 2 = [(0, 0), (0, 1), (1, 0), (1, 1)] := by decide
      rw [hs] at hyx
      have key : ∀ x ∈ [(0, 0), (1, 0), (0, 1), (1, 1)], ∀ y ∈ [(0, 0), (1, 0), (0, 1), (1, 1)],
          [x, y].Sublist [(0, 0), (1, 0), (0, 1), (1, 1)] →
          [y, x].Sublist [(0, 0), (0, 1), (1, 0), (1, 1)] → x = (1, 0) ∧ y = (0, 1) := by decide
      obtain ⟨rfl, rfl⟩ := key x (hxy.subset (by simp)) y (hxy.subset (by simp)) hxy hyx
      intro s; obtain ⟨⟨b0, b1⟩, o⟩ := s; simp [twoBuf]) _

/-- Negative theorem: duplicate `order = [0, 0]` is rejected by `pipelineStepsChecked`. -/
theorem dupOrder_rejected : pipelineStepsChecked 2 2 [0, 0] [0, 1] = none := by
  rw [pipelineStepsChecked_eq_none_iff]
  decide

/-- Negative theorem: short `order = [0]` (missing entry) is rejected by `pipelineStepsChecked`. -/
theorem shortOrder_rejected : pipelineStepsChecked 2 2 [0] [0, 1] = none := by
  rw [pipelineStepsChecked_eq_none_iff]
  decide

#axiomsClean validOrder_range
#axiomsClean validStageOrder_identity
#axiomsClean pipelineKey_inj_of_validOrder
#axiomsClean pipelineSteps_unique_of_validOrder
#axiomsClean pipelineStepsChecked_eq_some_iff
#axiomsClean pipelineStepsChecked_eq_none_iff
#axiomsClean pipelineStepsChecked_identity
#axiomsClean pipelineStepsChecked_eq_serial
#axiomsClean writeRead_stage10_fails_obligation
#axiomsClean twoBufPipelinedChecked
#axiomsClean dupOrder_rejected
#axiomsClean shortOrder_rejected

/--
info: Trust assumptions used by pipelineKey_inj_of_validOrder:
  none
-/
#guard_msgs in #print_trust_assumptions pipelineKey_inj_of_validOrder
/--
info: Trust assumptions used by pipelineSteps_unique_of_validOrder:
  none
-/
#guard_msgs in #print_trust_assumptions pipelineSteps_unique_of_validOrder
/--
info: Trust assumptions used by pipelineStepsChecked_eq_serial:
  none
-/
#guard_msgs in #print_trust_assumptions pipelineStepsChecked_eq_serial
/--
info: Trust assumptions used by writeRead_stage10_fails_obligation:
  none
-/
#guard_msgs in #print_trust_assumptions writeRead_stage10_fails_obligation

end TileLangEraseTests
