import bench.dist.tutorials.T06.Proofs.Symbolic.Readout
import bench.dist.tutorials.T06.Proofs.Symbolic.Frame
import bench.dist.tutorials.T06.Proofs.Symbolic.Final

/-! #1811. The word written by each finished reader persists. This yields
the S7 tensor for every completed run under the existing input composition
and exactness hypotheses. This file makes no progress or safety claim. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (offset index owner)
open VeriTile.Bench.T06.Symbolic.Readers (output)
open VeriTile.Bench.T06.WholeGrid (owner_lt_numReaders)
open private run_append_dist run_step_one from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
variable {L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}
  {srcWords ownWords : Fin (2*L) → Fin (rows*cols) → Word}

theorem finished_word
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (valid : ValidInit rows cols init srcWords ownWords)
    (r : Fin (2*L)) (v : Coordinate rows cols)
    (halt : f.pc (Readers.actor r (owner tma v)) = none) :
    readBF16 (f.mem.cell (output r (offset v))) =
      some (addWords [srcWords (peer r) (index v), ownWords r (index v)]) := by
  let a := Readers.actor r (owner tma v)
  let P (s : Config Nat) := s.pc a = none →
    readBF16 (s.mem.cell (output r (offset v))) =
      some (addWords [srcWords (peer r) (index v), ownWords r (index v)])
  have go {s z : Config Nat} {ys ds}
      (pre : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) ds s)
      (path : Run (launch L tma rows cols w) s ys z) (ih : P s) : P z := by
    induction path generalizing ds with
    | nil => exact ih
    | @cons s u z c cs one _ later =>
      apply later (run_append_dist pre (run_step_one one))
      intro stop
      by_cases old : s.pc a = none
      · have keep := step_frame pre one (output r (offset v))
          (fun _ eq => (by decide : ("output" : RegionName) ≠ "T06.final.stream") (congrArg Addr.region eq))
          (fun _ _ eq => (by decide : ("output" : RegionName) ≠ "p2p") (congrArg Addr.region eq))
          (no_later_output pre one r v old)
        rw [keep]
        exact ih old
      · exact word_at_finish pre one valid r v old stop
  refine go (.nil _) run ?_ halt
  intro impossible
  simp [Launch.initial, launch, a, isActive_reader tma rows cols r (owner_lt_numReaders tma v)] at impossible

/-- Exact BF16 output words and preservation outside the actual footprint.
No premise requires the reader value as an input. -/
theorem completed_words
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (valid : ValidInit rows cols init srcWords ownWords) (done : Complete f) :
    (∀ (r : Fin (2*L)) (v : Coordinate rows cols),
      readBF16 (f.mem.cell (output r (offset v))) =
        some (addWords [srcWords (peer r) (index v), ownWords r (index v)])) ∧
    (∀ p, (∀ r : Fin (2*L), p ≠ marker r) →
      (∀ (r : Fin (2*L)) (j : Fin (rows*cols)), p ≠ Symbolic.dest r (rows*cols) j) →
      (∀ (r : Fin (2*L)) (v : Coordinate rows cols), p ≠ output r (offset v)) →
      f.mem.cell p = init.cell p) :=
  ⟨fun r v => finished_word run valid r v (done.1 _), frame_of_run run⟩

/-- S7 for the computed cells of a completed suffix on two nodes.
The earlier local reductions still enter through ComposedIntraNode. -/
theorem completed_s7
    (x : GlobalWords L rows cols) (value : GlobalValues L rows cols)
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    (nodeExact : NodeExact value)
    (composed : ComposedIntraNode rows cols x init srcWords ownWords)
    (run : Run (launch L tma rows cols w) ((launch L tma rows cols w).initial init) cs f)
    (done : Complete f) :
    (∀ (r : Fin (2*L)) (v : Coordinate rows cols), observation f r v = some (reference value r v)) ∧
    (∀ p, (∀ r : Fin (2*L), p ≠ marker r) →
      (∀ (r : Fin (2*L)) (j : Fin (rows*cols)), p ≠ Symbolic.dest r (rows*cols) j) →
      (∀ (r : Fin (2*L)) (v : Coordinate rows cols), p ≠ output r (offset v)) →
      f.mem.cell p = init.cell p) := by
  obtain ⟨words, frame⟩ := completed_words run composed.valid done
  exact ⟨fun r v => s7_at x value finite localExact nodeExact composed f r v (words r v), frame⟩

end

#axiomsClean finished_word
/--
info: Trust assumptions used by finished_word:
  none
-/
#guard_msgs in
#print_trust_assumptions finished_word

#axiomsClean completed_words
/--
info: Trust assumptions used by completed_words:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_words

#axiomsClean completed_s7
/--
info: Trust assumptions used by completed_s7:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_s7

end VeriTile.Bench.T06.Symbolic.Grid
