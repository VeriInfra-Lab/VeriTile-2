import VeriTile.Meta.StatementAudit
import bench.nanogpt.linear.triton.Correct
import VeriTile.Triton.Launch.Composition
import VeriTile.Triton.Memory.Locality
import VeriTile.Triton.KernelLemmas.OffsetInjective

/-! The host launches one ordinary writer per output cell. These theorems
construct the official merged memory from the actual program executions. -/
namespace VeriTile.NanoGPT.Linear.Triton
open VeriTile.Triton

private theorem grid_of_writes (k : ComputeKernel) (g : Grid) (s : BlockState)
    (out : RegionName) (off : GridIndex g → Nat) (v : GridIndex g → ℝ)
    (unique : Function.Injective off)
    (run : ∀ p, Writes k (s.withGridIndex p) out (off p) (v p)) :
    VeriTile.Triton.Kernel.LaunchCorrect k.toAlgKernel g s (fun p => some (out, off p)) v := by
  classical
  choose final done value frame using run
  let frames : VeriTile.Triton.Kernel.GridFrames k.toAlgKernel g s := fun p =>
    { final := final p
      writes := fun a => a = (out, off p)
      h_exec := done p
      h_writeWithin := by
        intro r i miss
        exact (frame p r i (not_and_or.mp (fun ⟨er, ei⟩ => miss (Prod.ext er ei)))).symm }
  have disjoint : VeriTile.Triton.Kernel.GridWritesDisjoint frames := by
    intro p q ne a hp hq
    exact ne (unique (congrArg Prod.snd (hp.symm.trans hq)))
  let launched : VeriTile.Triton.Kernel.GridLaunchedOrdinary k.toAlgKernel g s
      (VeriTile.Triton.Kernel.mergeFrames g s frames) := ⟨frames, disjoint, rfl⟩
  refine ⟨_, launched, ?_⟩
  rintro p addr eq
  cases eq
  exact (BlockState.readMem_congr (launched.observeOrdinaryCell p out (off p) rfl)).trans (value p)

abbrev matrixGrid (r c : Nat) : Grid := ⟨[r,c]⟩
abbrev vectorGrid (c : Nat) : Grid := ⟨[c]⟩

def outputOffset (p : GridIndex (matrixGrid r c)) := (p (0 : Fin 2)).val * c + (p (1 : Fin 2)).val

private theorem offset_unique : Function.Injective (@outputOffset r c) := by
  intro p q equal
  have h : ((p (0 : Fin 2), p (1 : Fin 2), PUnit.unit) : TileIndex [r, c]) = (q (0 : Fin 2), q (1 : Fin 2), PUnit.unit) :=
    rowMajor2D_inj 0 c (le_refl c) (by simpa [outputOffset] using equal)
  have h₀ := congrArg Prod.fst h
  have h₁ := congrArg (fun z : TileIndex [r,c] => z.2.1) h
  funext j
  change Fin 2 at j
  fin_cases j
  · exact h₀
  · exact h₁

/-- Full output tensor of the forward launch, including the bias-free lm head. -/
theorem forward_grid (s : BlockState) (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (cover : inputs ≤ block) (hx : Loaded s ⟨"x"⟩ x)
    (hw : Loaded s ⟨"w"⟩ w) (hb : BiasLoaded s bias) :
    VeriTile.Triton.Kernel.LaunchCorrect (Kernel.forward inputs outputs block bias.isSome).toAlgKernel
      (matrixGrid rows outputs) s (fun p => some (⟨"y"⟩, outputOffset p))
      (fun p => forward x w bias (p (0 : Fin 2)) (p (1 : Fin 2))) := by
  apply grid_of_writes _ _ _ _ _ _ offset_unique
  intro p
  exact forward_correct _ x w bias (p (0 : Fin 2)) (p (1 : Fin 2)) _ cover rfl rfl hx hw hb

theorem gradX_grid (s : BlockState) (dy : Matrix rows outputs) (w : Matrix outputs inputs)
    (cover : outputs ≤ block) (hd : Loaded s ⟨"dy"⟩ dy) (hw : Loaded s ⟨"w"⟩ w) :
    VeriTile.Triton.Kernel.LaunchCorrect (Kernel.gradX inputs outputs block).toAlgKernel
      (matrixGrid rows inputs) s (fun p => some (⟨"dx"⟩, outputOffset p))
      (fun p => gradX dy w (p (0 : Fin 2)) (p (1 : Fin 2))) := by
  apply grid_of_writes _ _ _ _ _ _ offset_unique
  intro p
  exact gradX_correct _ dy w (p (0 : Fin 2)) (p (1 : Fin 2)) _ cover rfl rfl hd hw

theorem gradW_grid (s : BlockState) (dy : Matrix rows outputs) (x : Matrix rows inputs)
    (cover : rows ≤ block) (hd : Loaded s ⟨"dy"⟩ dy) (hx : Loaded s ⟨"x"⟩ x) :
    VeriTile.Triton.Kernel.LaunchCorrect (Kernel.gradW rows inputs outputs block).toAlgKernel
      (matrixGrid outputs inputs) s (fun p => some (⟨"dw"⟩, outputOffset p))
      (fun p => gradW dy x (p (0 : Fin 2)) (p (1 : Fin 2))) := by
  apply grid_of_writes _ _ _ _ _ _ offset_unique
  intro p
  exact gradW_correct _ dy x (p (0 : Fin 2)) (p (1 : Fin 2)) _ cover rfl rfl hd hx

theorem gradB_grid (s : BlockState) (dy : Matrix rows outputs) (cover : rows ≤ block)
    (hd : Loaded s ⟨"dy"⟩ dy) :
    VeriTile.Triton.Kernel.LaunchCorrect (Kernel.gradB rows outputs block).toAlgKernel
      (vectorGrid outputs) s (fun p : GridIndex (vectorGrid outputs) => some (⟨"db"⟩, (p (0 : Fin 1)).val))
      (fun p => gradB dy (p (0 : Fin 1))) := by
  apply grid_of_writes
  · intro p q eq
    funext j
    change Fin 1 at j
    fin_cases j
    exact Fin.ext eq
  · intro p
    exact gradB_correct _ dy (p (0 : Fin 1)) _ cover rfl hd

#axiomsClean forward_grid
#axiomsClean gradX_grid
#axiomsClean gradW_grid
#axiomsClean gradB_grid
end VeriTile.NanoGPT.Linear.Triton
