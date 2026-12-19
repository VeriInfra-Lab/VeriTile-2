import bench.tilelang.examples.softmax.IO

/-! Common memory and scalar facts for both families. -/
namespace VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton

theorem read_writeRow {dst : Nat → Addr} (hinj : Function.Injective dst)
    (v : Nat → MemCell) (s : DistState) (n j : Nat) (h : j < n) :
    (writeRow dst v s n).cell (dst j) = v j := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [writeRow]
    by_cases he : j = n
    · subst j; rw [DistState.cell_putCell]
    · rw [DistState.cell_putCell_ne _ (hinj.ne he)]
      exact ih (by omega)

theorem frame_writeRow (dst : Nat → Addr) (v : Nat → MemCell) (s : DistState)
    (n : Nat) (p : Addr) (hp : ∀ j : Fin n, p ≠ dst j.val) :
    (writeRow dst v s n).cell p = s.cell p := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [writeRow, DistState.cell_putCell_ne _ (show p ≠ dst n from hp (Fin.last n))]
    apply ih
    exact fun j => hp j.castSucc

theorem read_fp32 {s : DistState} {p : Addr} {x : WithBot ℝ}
    (h : s.cell p = floatCell .fp32 x) : read s p = x := by
  rw [read, h]
  rfl

theorem exp2e_log2e (x : WithBot ℝ) : exp2e (some log2e) x = WithBot.realExp x := by
  cases x with
  | bot => rfl
  | coe x =>
    change some (Real.exp ((x * log2e) * Real.log 2)) = some (Real.exp x)
    have h : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
    rw [log2e, mul_assoc, one_div, inv_mul_cancel₀ h, mul_one]

theorem div_pos_denominator {B : Nat} (hB : 0 < B) (x : Fin B → ℝ) :
    0 < ∑ j, Real.exp (x j) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨⟨0, hB⟩, Finset.mem_univ _⟩

/-- The requested row is the only external effect of the scalar output loop. -/
theorem write_outputs {M B i : Nat} {s t : DistState} (f : Form) (R : RoundingModel)
    (v : Nat → WithBot ℝ) (ys : Fin B → ℝ)
    (hr : runCTA f R M B i s = some (writeRow (globalCell "Out" i B)
      (fun j => store R f.dtype (v j)) t B))
    (hv : ∀ j : Fin B, v j.val = some (ys j))
    (hf : ∀ p : Addr, p.space = .global 0 → t.cell p = s.cell p) :
    Writes f R M B i s ys := by
  refine ⟨_, hr, ?_, ?_⟩
  · intro j
    have hinj : Function.Injective (globalCell "Out" i B) :=
      fun _ _ e => Nat.add_left_cancel (congrArg Addr.offset e)
    rw [read_writeRow hinj _ _ _ _ j.isLt, hv]
    cases f <;> rfl
  · intro p hg hne
    rw [frame_writeRow _ _ _ _ _ hne, hf p hg]

end VeriTile.Bench.TileLang.Examples.Softmax
