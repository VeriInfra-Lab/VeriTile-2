import bench.dist.tutorials.T03.Proofs.HostInit
import bench.dist.tutorials.T02.Correct

namespace VeriTile.Tests.T03Initialization
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T03 HostInit
noncomputable section

private abbrev writer := VeriTile.Bench.T02.RouteB.Example.writer
private def dirty : DistState := {DistState.single default with
  numRanks := 4
  cell := fun p =>
    if p.region = "buf0" then (.of .int 90) else (.of .nat 11)}
private def x (_ : Fin 4) (i : Fin 2) : Byte := if i=0 then 3 else 177

/-- Prior to initialization the stale 11 can satisfy the actual EQ11 with no
delivery, while the destination still has 90. After the barrier and owner copy
both source bytes arrive (3 and signed −79) in the committed seven choices. -/
theorem dirty_then_clean :
    (dirty.cell (HostRounds.byte .first 1 0)).readAs .int = some 90 ∧
    (∃ m ps v, Fire (HostRounds.launch .first writer)
      (HostRounds.issuedState .first writer dirty).toMachine (HostRounds.poll .first) m ps v) ∧
    ∃ c f, Run (launch writer) ((launch writer).initial dirty) schedule c ∧ Complete c ∧
      (∀ r b i, c.mem.cell (flag r b i) = .of .nat 0) ∧
      (¬ ∃ m ps v, Fire (HostRounds.launch .first writer)
        (HostRounds.issuedState .first writer (stageOwner c.mem (x 0))).toMachine
        (HostRounds.poll .first) m ps v) ∧
      HostRounds.Completed .first writer (stageOwner c.mem (x 0)) f ∧
      (f.mem.cell (HostRounds.byte .first 1 0)).readAs .int = some 3 ∧
      (f.mem.cell (HostRounds.byte .first 1 1)).readAs .int = some (-79) := by
  obtain ⟨c,f,steps,done_,flags,blocked,run,s7⟩ := first_delivery writer dirty x
  have afterCopy : ∀ i : Fin 2, ((f.mem.cell (HostRounds.byte .first 1 i)).readAs .int).map (fun z => (z:ℝ)) =
      some ((signedByte (x 0 i):Int):ℝ) := by
    intro i; simpa only [allGather_apply] using s7 i
  have physical (i : Fin 2) : (f.mem.cell (HostRounds.byte .first 1 i)).readAs .int = some (signedByte (x 0 i)) := by
    have e := afterCopy i
    cases h : (f.mem.cell (HostRounds.byte .first 1 i)).readAs .int with
    | none => simp [h] at e
    | some v =>
      rw [h] at e
      have he : (v : ℝ) = (signedByte (x 0 i) : ℝ) := Option.some.inj e
      exact congrArg some (by exact_mod_cast he)
  refine ⟨rfl,?_,c,f,steps,done_,flags,blocked,run,physical 0,physical 1⟩
  exact ⟨_,_,_,Fire.wait _ _ .eq 11 _ 11 rfl rfl⟩

#axiomsClean dirty_then_clean
#print_trust_assumptions dirty_then_clean
end
end VeriTile.Tests.T03Initialization
