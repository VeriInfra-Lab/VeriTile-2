import bench.dist.tutorials.T06.Proofs.Symbolic.ReadersSource
import bench.dist.tutorials.T06.Proofs.Symbolic.Packet

/-! The delivered K12 packet supplies the remote slice of the receiving
rank. The same proof supports active K13 and K14 CTAs and K14's idle PIDs. -/
namespace VeriTile.Bench.T06.Symbolic.Readers
open VeriTile VeriTile.Interp VeriTile.Triton VeriTile.Dist
open VeriTile.Tests.T05Pilot (Coordinate tileAction tileAction_sound senders)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (offset index owner)
open VeriTile.Bench.T06.WholeGrid (numReaders paintState reader_active_or_idle)

noncomputable section
variable {L : Nat}

/-- The rank at the same local index on the other node sends to this rank. -/
theorem peer_dest (r : Fin (2 * L)) (size j : Nat) :
    dest (peer r) size j = slot r (other (node r)) size j := by
  simp only [dest, slot, peer_peer, peer_node]

/-- Every valid reader PID executes when both slices decode. Each owned
coordinate receives the source-ordered BF16 sum of peer and local words. -/
theorem readerValues_of_slices {tma rows cols pid} (hpid : pid < numReaders tma rows cols)
    (r : Fin (2 * L)) (s : DistState) (srcWords ownWords : Fin (2 * L) → Fin (rows * cols) → Word)
    (hsrc : ∀ j : Fin (rows * cols),
      readBF16 (s.cell (dest (peer r) (rows * cols) j)) = some (srcWords (peer r) j))
    (hown : ∀ j : Fin (rows * cols),
      readBF16 (s.cell (slot r (node r) (rows * cols) j)) = some (ownWords r j)) :
    ∃ val, readerValues tma r rows cols pid s = some val ∧
      ∀ v : Coordinate rows cols, owner tma v = pid →
        val (output r (offset v)) =
          bf16Payload (addWords [srcWords (peer r) (index v), ownWords r (index v)]) := by
  let words (q : Fin 2) : Fin (rows * cols) → Word :=
    if q = node r then ownWords r else srcWords (peer r)
  have hatS (q : Fin 2) (j : Fin (rows * cols)) :
      readBF16 (s.cell (slot r q (rows * cols) j)) = some (words q j) := by
    by_cases hq : q = node r
    · subst q; simpa [words] using hown j
    · have ho : q = other (node r) := by
        have eqv : ∀ a b : Fin 2, a ≠ b → a = other b := by decide
        exact eqv q (node r) hq
      rw [ho, ← peer_dest]; simpa [words, other_ne] using hsrc j
  have hcoord (v : Coordinate rows cols) :
      ∃ f, execute tma r rows cols (owner tma v) s = some f ∧
        (f.read "output" (offset v)).read .bf16 =
          some (addWords [srcWords (peer r) (index v), ownWords r (index v)]) := by
    have hsum : addWords [words (other (node r)) (index v), words (node r) (index v)] =
        addWords [srcWords (peer r) (index v), ownWords r (index v)] := by
      simp [words, other_ne]
    rw [← hsum]
    cases tma
    · exact k14_output r v s (fun q => words q (index v)) (fun q => hatS q (index v))
    · exact k13_output r v s (fun q => words q (index v)) (fun q => hatS q (index v))
  obtain ⟨f, hran⟩ : ∃ f, execute tma r rows cols pid s = some f := by
    rcases reader_active_or_idle tma rows cols pid hpid with ⟨u, hu⟩ | ⟨htma, hidle, _⟩
    · obtain ⟨f, hr, _⟩ := hcoord u
      exact ⟨f, hu ▸ hr⟩
    · subst htma
      exact k14_idle_execute r rows cols pid s hidle
  have hout (v : Coordinate rows cols) (hv : owner tma v = pid) :
      (f.read "output" (offset v)).read .bf16 =
        some (addWords [srcWords (peer r) (index v), ownWords r (index v)]) := by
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

#axiomsClean peer_dest
/--
info: Trust assumptions used by peer_dest:
  none
-/
#guard_msgs in
#print_trust_assumptions peer_dest
#axiomsClean readerValues_of_slices
/--
info: Trust assumptions used by readerValues_of_slices:
  none
-/
#guard_msgs in
#print_trust_assumptions readerValues_of_slices

end
end VeriTile.Bench.T06.Symbolic.Readers
