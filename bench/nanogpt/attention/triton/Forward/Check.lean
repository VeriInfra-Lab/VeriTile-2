import bench.nanogpt.attention.triton.Forward.RealCorrect

namespace VeriTile.Bench.NanoGPT.Attention.Forward.Tests
open VeriTile.Triton VeriTile.Examples

private def views : FA1Views4D 1 1 2 2 1 :=
  ⟨⟨2,2,1,1, 2,2,1,1, 2,2,1,1, 2,2,1,1, by norm_num [Offset.StridesValid, Offset.maxOffset]⟩, "q", "k", "v", "o"⟩
private noncomputable def zero : Tensor 1 1 2 1 := fun _ => 0
private noncomputable def values : Tensor 1 1 2 1 := fun (_, _, i, _, _) => if i.val = 0 then 0 else 2
private noncomputable def input : BlockState :=
  { (default : BlockState) with mem := fun r off => MemCell.real (if r = "v" ∧ off = 1 then 2 else 0) }

private def first : TileIndex [1,1,2,1] := (0, 0, 0, 0, ⟨⟩)
private def lane : TileIndex [16,16] := (0, 0, ⟨⟩)

private theorem loaded_inputs :
    TensorView.loaded input views.qView zero ∧ TensorView.loaded input views.kView zero ∧
    TensorView.loaded input views.vView values := by
  refine ⟨fun _ => rfl, fun _ => rfl, ?_⟩
  rintro ⟨b, h, i, d, u⟩
  fin_cases b; fin_cases h; fin_cases i <;> fin_cases d <;> rfl

/-- Equal scores and values [0, 2]. The first row changes from 0 to 1 if it may see the next key. -/
theorem next_key_changes_output :
    sdpa zero zero values first = 0 ∧
    masked (fun i j => j.val ≤ i.val + 1) zero zero values first = 1 := by
  have allKeys : ∀ x : Fin 2, x.val ≤ 1 := fun x => by omega
  norm_num [sdpa, masked, zero, values, first, Fin.sum_univ_two, Fin.sum_univ_one, allKeys]

/-- A real program with padded query, key and head dimensions returns the causal answer,
so the lookahead specification is false for this execution. Its zero observation also equals the
`readMem` default for undefined or differently tagged cells. -/
theorem lookahead_fails :
    ∃ finished, exec (kernel views 16 16 16 1).toAlgKernel input = some finished ∧
      finished.readMem "o" 0 = 0 ∧
      finished.readMem "o" 0 ≠ masked (fun i j => j.val ≤ i.val + 1) zero zero values first := by
  obtain ⟨hq, hk, hv⟩ := loaded_inputs
  obtain ⟨finished, run, value⟩ := forward_correct (M := 16) (Bd := 16) (Bk := 16) (blocks := 1)
    (by decide) (by decide) (by decide) (by decide) views zero zero values input
    (by decide) (by decide) hq hk hv lane (by decide) (by decide)
  change finished.readMem "o" 0 = sdpa zero zero values first at value
  rw [next_key_changes_output.1] at value
  exact ⟨finished, run, value, by rw [value, next_key_changes_output.2]; norm_num⟩

/-- Every nonzero real observation identifies the complete tagged cell. -/
theorem nonzero_pins_cell (s : BlockState) (r : RegionName) (off : Nat) (x : ℝ)
    (ne : x ≠ 0) (observed : s.readMem r off = x) : s.mem r off = MemCell.real x := by
  unfold BlockState.readMem at observed
  generalize cell : s.mem r off = c at observed ⊢
  obtain ⟨d, value⟩ := c
  by_cases same : d = .real
  · subst d
    change Option ℝ at value
    cases value with
    | none => simp [MemCell.readAs] at observed; exact (ne observed.symm).elim
    | some y => simp [MemCell.readAs] at observed; subst x; rfl
  · simp [MemCell.readAs, same] at observed
    exact (ne observed.symm).elim

private theorem real_cells_ne {x y : ℝ} (ne : x ≠ y) : MemCell.real x ≠ MemCell.real y := by
  intro eq
  have observed := congrArg (fun c : MemCell => c.readAs .real) eq
  exact ne (Option.some.inj (Option.some.inj observed))

private noncomputable def nonzeroValues : Tensor 1 1 2 1 :=
  fun (_, _, i, _, _) => if i.val = 0 then 1 else 3

private noncomputable def nonzeroInput : BlockState :=
  { (default : BlockState) with
    mem := fun r off => MemCell.real (if r = "v" then (if off = 0 then 1 else 3) else 0) }

/-- With V = [1, 3] the causal program changes its output cell from real 0 to real 1.
Allowing the second key would put real 2 in that cell. -/
theorem lookahead_fails_nonzero :
    ∃ finished, exec (kernel views 16 16 16 1).toAlgKernel nonzeroInput = some finished ∧
      finished.mem "o" 0 = MemCell.real 1 ∧ finished.mem "o" 0 ≠ nonzeroInput.mem "o" 0 ∧
      finished.mem "o" 0 ≠
        MemCell.real (masked (fun i j => j.val ≤ i.val + 1) zero zero nonzeroValues first) := by
  have hv : TensorView.loaded nonzeroInput views.vView nonzeroValues := by
    rintro ⟨b, h, i, d, u⟩
    fin_cases b; fin_cases h; fin_cases i <;> fin_cases d <;> rfl
  obtain ⟨finished, run, value⟩ := forward_correct (M := 16) (Bd := 16) (Bk := 16) (blocks := 1)
    (by decide) (by decide) (by decide) (by decide) views zero zero nonzeroValues nonzeroInput
    (by decide) (by decide) (fun _ => rfl) (fun _ => rfl) hv lane (by decide) (by decide)
  change finished.readMem "o" 0 = sdpa zero zero nonzeroValues first at value
  have allKeys : ∀ x : Fin 2, x.val ≤ 1 := fun x => by omega
  have causal : sdpa zero zero nonzeroValues first = 1 := by
    norm_num [sdpa, masked, zero, nonzeroValues, first, Fin.sum_univ_two, Fin.sum_univ_one]
  have lookahead : masked (fun i j => j.val ≤ i.val + 1) zero zero nonzeroValues first = 2 := by
    norm_num [masked, zero, nonzeroValues, first, Fin.sum_univ_two, Fin.sum_univ_one, allKeys]
  have stored := nonzero_pins_cell finished "o" 0 1 (by norm_num) (value.trans causal)
  refine ⟨finished, run, stored, ?_, ?_⟩
  · rw [stored]; change MemCell.real 1 ≠ MemCell.real 0
    exact real_cells_ne (by norm_num)
  · rw [stored, lookahead]
    exact real_cells_ne (by norm_num)

#axiomsClean nonzero_pins_cell
#axiomsClean lookahead_fails_nonzero

#axiomsClean sdpa_eq_fa1
#axiomsClean next_key_changes_output
#axiomsClean lookahead_fails

end VeriTile.Bench.NanoGPT.Attention.Forward.Tests
