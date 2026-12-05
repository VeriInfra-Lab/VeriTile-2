import bench.dist.tutorials.T03.Proofs.HostRounds
import bench.dist.tutorials.T02.Correct

/-! The receiving PE's completed communication projection reads the selected
physical data bank across epochs 11, 12 and 13. Each next call starts from
the previous completed call's entire memory, without initializing it again. -/
namespace VeriTile.Tests.T03HostRounds
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T03 HostRounds

private def reference (r : Fin 4) (i : Fin 2) : Byte := ⟨2*r.val+i.val+1,by omega⟩
private def alternate (_ : Fin 4) (_ : Fin 2) : Byte := 177
/-- Import signed zeros from both real four-word host banks. The host
initialization barrier must have completed before the first projected call. -/
private def initialCount (bank : Fin 2) (pe slot : Fin 4) : Nat :=
  let cell := (FirstHost.initialized bank pe)[slot.val]?.get (by fin_cases slot <;> rfl)
  ((Frontend.SignalRegion.Reading.nvshmem Bool.true).fromStorage "T03 signal" cell).toOption.get (by
    fin_cases slot <;> rfl)
private def fixture : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p := match p.space with
    | .global r =>
      if p.region = "buf1" then
        if p.offset/2 = r then byteCell 177 else .of .int 90  -- Only owner bytes hold 0xB1 (−79).
      else if p.region = "buf0" then
        if h : r < 4 ∧ p.offset/2 = r then byteCell (reference ⟨r,h.1⟩ ⟨p.offset%2,Nat.mod_lt _ (by decide)⟩)
        else .of .int 90
      else if h : r < 4 ∧ p.offset < 4 then
        .of .nat (initialCount (if p.region = "flag1" then 1 else 0) ⟨r,h.1⟩ ⟨p.offset,h.2⟩)
      else .of .nat 0
    | _ => .of .nat 0
private abbrev writer := VeriTile.Bench.T02.RouteB.Example.writer

/-- Compare to the signed S7 tensor of the physical bank chosen by this
call. Its PE0 bytes are distinct from the staged reference. -/
theorem second_s7 : ∃ f, Completed .second writer fixture f ∧
    (∀ i : Fin 2, ((f.mem.cell (byte .second 1 i)).readAs .int).map (fun z => (z:ℝ)) =
      some (allGather (tensor alternate) 1 (finProdFinEquiv ((0:Fin 4),i),()))) ∧
    allGather (tensor alternate) 1 (finProdFinEquiv ((0:Fin 4),(0:Fin 2)),()) ≠
      allGather (tensor reference) 1 (finProdFinEquiv ((0:Fin 4),(0:Fin 2)),()) := by
  have ok : InputsAt .second alternate fixture := by intro r i; fin_cases r <;> fin_cases i <;> rfl
  obtain ⟨f,done_,values⟩ := selected_s7 .second writer fixture alternate ok
  refine ⟨f,done_,values,?_⟩
  rw [allGather_apply,allGather_apply]
  change ((-79:Int):ℝ) ≠ ((1:Int):ℝ)
  norm_num

/-- The first and third completed calls copy 1,2 from bank 0. The intervening
completed call copies −79,−79 from the distinct bank 1. Its flag update
leaves the previously published 11 intact, which cannot authorize EQ13. -/
theorem three_calls : ∃ first second third,
    Completed .first writer fixture first ∧ Completed .second writer first.mem second ∧
    Completed .third writer second.mem third ∧
    (first.mem.cell (byte .first 1 0)).readAs .int = some 1 ∧
    (first.mem.cell (byte .first 1 1)).readAs .int = some 2 ∧
    (second.mem.cell (byte .second 1 0)).readAs .int = some (-79) ∧
    (second.mem.cell (byte .second 1 1)).readAs .int = some (-79) ∧
    (second.mem.cell (flag .third)).readAs .nat = some 11 ∧
    (∀ m p v, ¬ Fire (launch .third writer) (issuedState .third writer second.mem).toMachine (poll .third) m p v) ∧
    (third.mem.cell (byte .third 1 0)).readAs .int = some 1 ∧
    (third.mem.cell (byte .third 1 1)).readAs .int = some 2 ∧
    (third.mem.cell (byte .second 1 0)).readAs .int = some (-79) := by
  obtain ⟨one,o,oneData,oneFrame⟩ := complete_call .first writer fixture
  obtain ⟨two,t,twoData,twoFrame⟩ := complete_call .second writer one.mem
  obtain ⟨three,h,threeData,threeFrame⟩ := complete_call .third writer two.mem
  have orig (i : Fin 2) : two.mem.cell (byte .third 0 i) = fixture.cell (byte .first 0 i) := by
    rw [twoFrame _ (by decide +revert) (by decide +revert) (by decide +revert),oneFrame _ (by decide +revert) (by decide +revert) (by decide +revert)]
    rfl
  have alt (i : Fin 2) : one.mem.cell (byte .second 0 i) = byteCell 177 := by
    rw [oneFrame _ (by decide +revert) (by decide +revert) (by decide +revert)]
    fin_cases i <;> rfl
  have old : (two.mem.cell (flag .third)).readAs .nat = some 11 := by
    rw [twoFrame _ (by decide) (by decide) (by decide)]
    change (one.mem.cell (flag .first)).readAs .nat = _
    rw [o.2.2.2.2]; rfl
  refine ⟨one,two,three,o,t,h,?_,?_,?_,?_,old,?_,?_,?_,?_⟩
  · rw [oneData ⟨0,by decide⟩]; rfl
  · rw [oneData ⟨1,by decide⟩]; rfl
  · rw [twoData ⟨0,by decide⟩,alt]; rfl
  · rw [twoData ⟨1,by decide⟩,alt]; rfl
  · intro m p v; exact stale_blocks .third writer two.mem (by rw [old]; decide)
  · rw [threeData ⟨0,by decide⟩,orig]; rfl
  · rw [threeData ⟨1,by decide⟩,orig]; rfl
  · rw [threeFrame _ (by decide) (by decide) (by decide),twoData ⟨0,by decide⟩,alt]; rfl

#axiomsClean second_s7
#axiomsClean three_calls
#print_trust_assumptions three_calls
end VeriTile.Tests.T03HostRounds
