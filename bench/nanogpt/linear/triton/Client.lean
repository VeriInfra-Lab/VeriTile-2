import VeriTile.Meta.StatementAudit
import bench.nanogpt.linear.triton.Grid

/-! Concrete rectangular tensors detect a lost bias term, the wrong weight
stride in dX, and missing token contributions to dW and db. Each negative
excludes the incorrect readback from the *actual* Triton program. -/
namespace VeriTile.NanoGPT.Linear.Triton.Client
open VeriTile.Triton

private noncomputable def s : BlockState :=
  { (default : BlockState) with
    mem := fun r off => .real (if r.name = "b" then 7 + off else off + 1)
    pids := fun ax => if ax = 0 then 1 else 0 }

private def tensor (r c : Nat) : Matrix r c :=
  fun i j => (i.val * c + j.val + 1 : Nat)

private theorem loaded {name : String} (ne : name ≠ "b") (r c : Nat) :
    Loaded s ⟨name⟩ (tensor r c) := by
  intro i j
  simp [s, BlockState.readMem, tensor, ne]

private def bias : Fin 2 → ℝ := fun o => 7 + o.val

private theorem loadedBias : BiasLoaded s (some bias) := by
  rintro b e o
  cases e
  simp [s, BlockState.readMem, bias]

private theorem excludes {k : ComputeKernel} {out : RegionName} {off : Nat} {right wrong : ℝ}
    (ok : Writes k s out off right) (ne : right ≠ wrong) : ¬ Writes k s out off wrong := by
  obtain ⟨t, run, value, _⟩ := ok
  rintro ⟨u, other, bad, _⟩
  rw [run] at other
  cases other
  exact ne (value.symm.trans bad)

theorem forward_keeps_bias :
    ¬ Writes (Kernel.forward 3 2 4 Bool.true) s ⟨"y"⟩ 2 32 := by
  apply excludes (forward_correct s (tensor 2 3) (tensor 2 3) (some bias) 1 0 4
    (by decide) rfl rfl (loaded (by decide) 2 3) (loaded (by decide) 2 3) loadedBias)
  norm_num [forward, tensor, bias, Fin.sum_univ_succ]

theorem gradX_uses_weight_columns :
    ¬ Writes (Kernel.gradX 3 2 2) s ⟨"dx"⟩ 3 11 := by
  apply excludes (gradX_correct s (tensor 2 2) (tensor 2 3) 1 0 2
    (by decide) rfl rfl (loaded (by decide) 2 2) (loaded (by decide) 2 3))
  norm_num [gradX, tensor, Fin.sum_univ_succ]

theorem gradW_uses_second_token :
    ¬ Writes (Kernel.gradW 2 3 2 2) s ⟨"dw"⟩ 3 2 := by
  apply excludes (gradW_correct s (tensor 2 2) (tensor 2 3) 1 0 2
    (by decide) rfl rfl (loaded (by decide) 2 2) (loaded (by decide) 2 3))
  norm_num [gradW, tensor, Fin.sum_univ_succ]

theorem gradB_uses_second_token :
    ¬ Writes (Kernel.gradB 2 2 2) s ⟨"db"⟩ 1 2 := by
  apply excludes (gradB_correct s (tensor 2 2) 1 2 (by decide) rfl (loaded (by decide) 2 2))
  norm_num [gradB, tensor, Fin.sum_univ_succ]

private noncomputable def vocabState : BlockState :=
  { (default : BlockState) with
    mem := fun _ _ => .real 1
    pids := fun ax => if ax = 0 then 65535 else 50303 }

private theorem unit_width_run (row : Fin rows) (col : Fin outputs)
    (pr : vocabState.pids 0 = row.val) (pc : vocabState.pids 1 = col.val) :
    Writes (Kernel.forward 1 outputs 1 Bool.false) vocabState ⟨"y"⟩ (row.val * outputs + col.val) 1 := by
  have run := forward_correct (rows := rows) (inputs := 1) (outputs := outputs) vocabState
    (fun _ _ => 1) (fun _ _ => 1) none row col 1 (by decide) pr pc
    (fun _ _ => rfl) (fun _ _ => rfl) (by intro _ impossible; cases impossible)
  simpa [forward] using run

/-- The last vocabulary cell of the 64 × 1024 token launch with 50,304
outputs lies beyond signed int32. The one-term dot reaches this address in the unbounded
integer model. Removing the source widening also satisfies this theorem. -/
theorem vocabulary_offset_over_int32 :
    let last := 65535 * 50304 + 50303
    2^31 ≤ last ∧ Writes (Kernel.forward 1 50304 1 Bool.false) vocabState ⟨"y"⟩ last 1 := by
  constructor
  · norm_num
  · exact unit_width_run (⟨65535, by norm_num⟩ : Fin 65536)
      (⟨50303, by norm_num⟩ : Fin 50304) rfl rfl

#axiomsClean vocabulary_offset_over_int32
#axiomsClean forward_keeps_bias
#axiomsClean gradX_uses_weight_columns
#axiomsClean gradW_uses_second_token
#axiomsClean gradB_uses_second_token
end VeriTile.NanoGPT.Linear.Triton.Client
