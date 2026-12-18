import bench.dist.tutorials.T06.Proofs.Nodes.ReadersSource

/-! Applying the final reduction to all physical node slices.
K13 and K14 execute for each valid reader PID, including idle flat CTAs. -/
namespace VeriTile.Bench.T06.Nodes.Readers
open VeriTile VeriTile.Interp VeriTile.Triton VeriTile.Dist
open VeriTile.Tests.T05Pilot (Coordinate tileAction tileAction_sound senders)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (offset index owner)
open VeriTile.Bench.T06.WholeGrid (numReaders paintState reader_active_or_idle)

noncomputable section
variable {N L : Nat}

/-- Each owned coordinate receives the BF16 sum in the source's rotated node order. -/
theorem readerValues_of_slices {tma rows cols pid} (hpid : pid < numReaders tma rows cols)
    (r : Fin (N * L)) (s : DistState) (words : Fin N → Fin (rows * cols) → Word)
    (hplaced : ∀ (q : Fin N) (j : Fin (rows * cols)),
      readBF16 (s.cell (slot r q (rows * cols) j)) = some (words q j)) :
    ∃ val, readerValues tma r rows cols pid s = some val ∧
      ∀ v : Coordinate rows cols, owner tma v = pid →
        val (output r (offset v)) =
          bf16Payload (addWords ((senders (node r)).map fun n => words n (index v))) := by
  have hcoord (v : Coordinate rows cols) :
      ∃ f, execute tma r rows cols (owner tma v) s = some f ∧
        (f.read "output" (offset v)).read .bf16 =
          some (addWords ((senders (node r)).map fun n => words n (index v))) := by
    cases tma
    · exact k14_output r v s (fun q => words q (index v)) (fun q => hplaced q (index v))
    · exact k13_output r v s (fun q => words q (index v)) (fun q => hplaced q (index v))
  obtain ⟨f, hran⟩ : ∃ f, execute tma r rows cols pid s = some f := by
    rcases reader_active_or_idle tma rows cols pid hpid with ⟨u, hu⟩ | ⟨htma, hidle, _⟩
    · obtain ⟨f, hr, _⟩ := hcoord u
      exact ⟨f, hu ▸ hr⟩
    · subst htma
      exact k14_idle_execute r rows cols pid s hidle
  have hout (v : Coordinate rows cols) (hv : owner tma v = pid) :
      (f.read "output" (offset v)).read .bf16 =
        some (addWords ((senders (node r)).map fun n => words n (index v))) := by
    obtain ⟨g, hrg, hval⟩ := hcoord v
    rw [hv, hran] at hrg; cases hrg; exact hval
  have hvalid :
      (((List.finRange rows).flatMap fun a => (List.finRange cols).map (fun b => (a, b))).all fun v =>
        decide (owner tma v ≠ pid) || ((f.read "output" (offset v)).read .bf16).isSome) = Bool.true := by
    apply List.all_eq_true.mpr
    intro v _
    by_cases hv : owner tma v = pid
    · simp [hv, hout v hv]
    · simp [hv]
  unfold readerValues
  rw [hran]
  change ∃ val, (guard _ >>= fun _ : Unit => some _) = some val ∧ _
  rw [show guard _ = (some () : Option Unit) from by unfold guard; exact if_pos hvalid]
  refine ⟨_, rfl, fun v hv => ?_⟩
  simp [output, hout v hv]

#axiomsClean readerValues_of_slices
/--
info: Trust assumptions used by readerValues_of_slices:
  none
-/
#guard_msgs in
#print_trust_assumptions readerValues_of_slices

end
end VeriTile.Bench.T06.Nodes.Readers
