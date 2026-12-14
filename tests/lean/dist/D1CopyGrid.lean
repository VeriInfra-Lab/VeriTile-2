import bench.dist.moe.all_to_all_single_2d.Proofs.CopyGrid

/-! D1 (#1472). An unequal split matrix, full 1024-row masks, and both grid orders.
Tag the twelve input cells by their original sender and offset. -/
namespace VeriTile.Tests.D1CopyGrid
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.MoeAllToAllSingle2D
open Layout Sender CopyGrid

private def tags (d : Nat) : List Nat :=
  if d = 0 then [1, 2, 97, 98, 11, 12, 13, 14]
  else [3, 4, 5, 6, 15, 16, 97, 98]

private noncomputable def recv (d i : Nat) : MemCell :=
  .of .bf16 (some ((tags d).getD i 99 : Nat))

private noncomputable def prior (_ : Nat) : MemCell := .of .bf16 (some 77)

private noncomputable def snapshot : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun a =>
      match a.space, a.region with
      | .global d, { name := "recv_buf" } => recv d a.offset
      | _, _ => prior a.offset }

private noncomputable def send : RankTensor 2 (Nat × Fin 2) :=
  fun s pos => ((10 * s.val + 2 * pos.1 + pos.2.val + 1 : Nat) : ℝ)

private theorem slots : AllToAllV two.slottedLayout send (tensor snapshot "recv_buf") := by
  intro s d i hi j
  have cap : i < 2 := by
    change i < two.count s d at hi
    simp only [two] at hi
    split at hi <;> omega
  interval_cases i <;> fin_cases d <;> fin_cases s <;> fin_cases j <;>
    first | rfl | exact False.elim ((by decide : ¬ (1 < 1)) hi)

/-- Start the two CTAs in opposite orders on the two receivers. -/
theorem compact_grid :
    ∃ out : Fin 2 → Nat → MemCell,
      (∀ d : Fin 2, grid d d (recv d) prior = some (out d)) ∧
      AllToAllV two.compactLayout send
        (fun d pos => ((out d (pos.1 * 2 + pos.2.val)).readAs .bf16).join.getD 0) ∧
      ∀ d : Fin 2, ∀ k ≥ 6, out d k = prior k :=
  CopyGrid.compact snapshot send id slots

/-- On rank zero slot one starts at index four, but the second CTA must
write its first element at compact offset two. A slot-preserving copy fails. -/
theorem compact_offset :
    (grid 0 1 (recv 0) prior).map (fun cells => cells 2) = some (recv 0 4) ∧
    (grid 0 1 (recv 0) prior).map (fun cells => cells 2) ≠ some (recv 0 2) := by
  rw [grid_eq, Option.map_some]
  constructor
  · rfl
  · intro h
    have bad : ((11 : Nat) : ℝ) = ((97 : Nat) : ℝ) := congrArg
      (fun c : MemCell => (c.readAs .bf16).join.getD 0) (Option.some.inj h)
    norm_num at bad

/-- Omitting the second CTA on rank one leaves a sentinel in the last cell. -/
theorem missing_cta :
    (fromRoot 1 0 (recv 1) prior).map (fun m => m "output" 5) ≠
      (grid 1 0 (recv 1) prior).map (fun cells => cells 5) := by
  rw [cursor, grid_eq, Option.map_some, Option.map_some]
  intro h
  have bad : (77 : ℝ) = ((16 : Nat) : ℝ) := congrArg
    (fun c : MemCell => (c.readAs .bf16).join.getD 0) (Option.some.inj h)
  norm_num at bad

example :
    (grid 1 0 (recv 1) prior).map (fun out => out 5) =
      ((two.copyAllSeg (1 : Fin 2) "output").run snapshot).map (fun f => f.cell (outAddr (1 : Fin 2) 5)) :=
  agrees_finite snapshot 1 0 1 0 (by decide) 1 ((16 : Nat) : ℝ) rfl

#axiomsClean compact_grid
#axiomsClean compact_offset
#axiomsClean missing_cta
#print_trust_assumptions compact_grid
#print_trust_assumptions compact_offset
#print_trust_assumptions missing_cta

end VeriTile.Tests.D1CopyGrid
