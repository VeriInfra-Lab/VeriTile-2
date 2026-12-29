import bench.tilelang.deepep_v1.GeneratedK23ChanB

/-! # K23 DD:111 exchange typing and DL-158 (#2597)

UNSIGNED. `WarpShuffle.Faithful` relates three integer functions. A memory
realising the site also stores the function's values at the generated local
addresses. We distinguish the occurrence range of the declared view from
the unbounded quantifier in the existing channel walk. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

namespace DD111

/-- Realisation for the four warps of one K23 CTA. Use `Set.univ` for the
total cell function or `Set.Iio WarpShuffle.occurrenceBound` for its view. -/
structure Realises (σ : DistState) (r bx : Nat) (indices : Set Nat)
    (cell operand arg : Nat → Nat → Nat → Int) : Prop where
  faithful : WarpShuffle.Faithful [.sum] cell operand arg
  stored : ∀ tx < 128, ∀ k ∈ indices,
    σ.cell (exA r bx tx k) = VeriTile.Triton.MemCell.of .int (cell tx 0 k)

variable {σ : DistState} {r bx tx : Nat} {cell operand arg : Nat → Nat → Nat → Int}

/-- UNSIGNED. The typed read returns the exact 32-lane sum at this occurrence.
No claim that a hardware sum avoids overflow is made. -/
theorem read_sum {indices : Set Nat} (h : Realises σ r bx indices cell operand arg)
    (ht : tx < 128) {k : Nat} (hk : k ∈ indices) :
    (σ.cell (exA r bx tx k)).readAs .int =
      some (((List.finRange 32).map fun j => operand (32 * (tx / 32) + j) 0 k).sum) := by
  have he := WarpShuffle.faithful_sum h.faithful (i := 0) (by decide) rfl
    (tx / 32) ⟨tx % 32, by omega⟩ k
  rw [show 32 * (tx / 32) + (⟨tx % 32, by omega⟩ : Fin 32).val = tx from
    Nat.div_add_mod tx 32] at he
  rw [h.stored tx ht k hk, VeriTile.Triton.MemCell.readAs_of_same, he]

/-- UNSIGNED. This is exactly the unrestricted `hx` in `chanLoopW_run`, for a
total realisation. Integer here means the model's `.int` tag. -/
theorem hx (h : Realises σ r bx Set.univ cell operand arg) (ht : tx < 128) :
    ∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z :=
  fun k => ⟨_, read_sum h ht (Set.mem_univ k)⟩

/-- UNSIGNED. For the declared view, the only part of the existing `hx` still
needed is the tag of each cell *outside* the occurrence range. No warp
semantics are required on that tail. -/
theorem hx_iff_tail
    (h : Realises σ r bx (Set.Iio WarpShuffle.occurrenceBound) cell operand arg)
    (ht : tx < 128) :
    (∀ k, ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z) ↔
    (∀ k, WarpShuffle.occurrenceBound ≤ k →
      ∃ z, (σ.cell (exA r bx tx k)).readAs .int = some z) := by
  refine ⟨fun all k _ => all k, fun tail k => ?_⟩
  rcases lt_or_ge k WarpShuffle.occurrenceBound with hk | hk
  · exact ⟨_, read_sum h ht hk⟩
  · exact tail k hk

/-- UNSIGNED. Apply the generated channel walk with the exchange premise discharged.
The boolean input and the original geometry and size conditions remain. -/
theorem channel {lib : Ops.Library} {N E C A T : Nat} {fl : Option Expr.Floats}
    (hTC : T + C + 32 < 2^31) (h1 : 1 ≤ bx) (hbx : bx < N + 1) (ht : tx < 128)
    (hb : ∀ j < T, ∃ b, (σ.cell (itrAddr N r j (bx - 1))).readAs .bool = some b)
    (h : Realises σ r bx Set.univ cell operand arg) :
    ∃ m', (stmtFx (genArgs N E C T r bx tx).worker (chanLoopW tx) lib).run
      (dstFrameB N E C A T r bx tx σ fl) =
        .ok {dstFrameB N E C A T r bx tx σ fl with memory := m'} :=
  genK23_chanLoopB_run hTC h1 hbx hb (hx h ht)

private def sums : Nat → Nat → Nat → Int := fun _ _ _ => 32
private def ones : Nat → Nat → Nat → Int := fun _ _ _ => 1
private def args : Nat → Nat → Nat → Int := fun _ _ _ => 0

private theorem all_ones : WarpShuffle.Faithful [.sum] sums ones args := by
  intro w l i k hi
  have : i = 0 := by simpa using hi
  subst i
  change (32 : Int) = ((List.finRange 32).map fun _ => (1 : Int)).sum
  decide +kernel

private def exampleMem : DistState := itrBool
  { oneMem with numRanks := 2, cell := fun _ => VeriTile.Triton.MemCell.of .int 32 }

private theorem example_realises : Realises exampleMem 0 1 Set.univ sums ones args := by
  refine ⟨all_ones, ?_⟩
  intro t _ k _
  unfold exampleMem
  rw [itrBool_ne _ (by simp [exA])]
  rfl

/-- UNSIGNED. Thread 0 of CTA 1 enters the channel loop with one channel and
32 tokens. The read at site 0 yields 32. This is a segment witness only. -/
theorem example_channel (lib : Ops.Library) :
    (exampleMem.cell (exA 0 1 0 0)).readAs .int = some 32 ∧
    ∃ m', (stmtFx (genArgs 2 8 1 32 0 1 0).worker (chanLoopW 0) lib).run
      (dstFrameB 2 8 1 1 32 0 1 0 exampleMem none) =
        .ok {dstFrameB 2 8 1 1 32 0 1 0 exampleMem none with memory := m'} := by
  refine ⟨?_, channel (by decide) (by decide) (by decide) (by decide)
    (itrBool_hb _ _ _ _ _) example_realises⟩
  rw [example_realises.stored 0 (by decide) 0 (Set.mem_univ _)]
  rfl

/-- UNSIGNED. Restricting realisation to legal offsets alone cannot imply the
unrestricted `hx`. The first offset outside the view can carry a boolean. -/
theorem view_only_counterexample :
    ∃ m, Realises m 0 1 (Set.Iio WarpShuffle.occurrenceBound) sums ones args ∧
      ¬ (∀ k, ∃ z, (m.cell (exA 0 1 0 k)).readAs .int = some z) := by
  let p := exA 0 1 0 WarpShuffle.occurrenceBound
  let v := VeriTile.Triton.MemCell.of .bool Bool.true
  refine ⟨exampleMem.putCell p v, ⟨all_ones, ?_⟩, ?_⟩
  · intro t ht k hk
    have hne : exA 0 1 t k ≠ p := by
      intro e
      exact (Nat.ne_of_lt hk) (congrArg Addr.offset e)
    rw [DistState.cell_putCell_ne _ hne]
    exact example_realises.stored t ht k (Set.mem_univ _)
  · intro h
    obtain ⟨z, hz⟩ := h WarpShuffle.occurrenceBound
    change ((exampleMem.putCell p v).cell p).readAs .int = some z at hz
    rw [DistState.cell_putCell] at hz
    cases hz

#axiomsClean read_sum
#axiomsClean hx
#axiomsClean hx_iff_tail
#axiomsClean channel
#axiomsClean example_channel
#axiomsClean view_only_counterexample

end DD111
end VeriTile.Bench.DeepEP.GeneratedK23
