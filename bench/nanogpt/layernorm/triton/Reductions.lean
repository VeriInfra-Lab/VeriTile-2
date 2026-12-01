import VeriTile.Meta.StatementAudit
import bench.nanogpt.layernorm.triton.Backward
import Mathlib.Algebra.BigOperators.Fin

/-! Real-arithmetic meaning of the padded feature and chunked batch reductions
in layernorm.py. Invalid feature lanes contribute zero *after* centering. -/

namespace VeriTile.Bench.NanoGPT.LayerNorm

noncomputable section

def loadMasked {n} (x : Row n) (k : Nat) : ℝ := if h : k < n then x ⟨k,h⟩ else 0

def maskedSum {n} (block : Nat) (x : Row n) : ℝ :=
  ∑ k ∈ Finset.range block, loadMasked x k

theorem maskedSum_eq {n block} (covers : n ≤ block) (x : Row n) :
    maskedSum block x = ∑ i, x i := by
  rw [Finset.sum_fin_eq_sum_range]
  apply Eq.symm
  apply Finset.sum_subset (Finset.range_mono covers)
  intro k _ hk
  simpa [loadMasked, Finset.mem_range] using (dif_neg (by simpa using hk) :
    (if h : k < n then x ⟨k,h⟩ else 0) = 0)

def savedMean {n} (block : Nat) (x : Row n) := maskedSum block x / n

def savedRstd {n} (block : Nat) (x : Row n) :=
  (Real.sqrt (maskedSum block (fun i => (x i - savedMean block x) ^ 2) / n + epsilon))⁻¹

theorem saved_statistics {n block} (covers : n ≤ block) (x : Row n) :
    savedMean block x = mean x ∧ savedRstd block x = invStd x := by
  simp [savedMean, savedRstd, maskedSum_eq covers, mean, invStd, variance, center]

def maskedForward {n} (block : Nat) (x w : Row n) (bias : Option (Row n)) (i : Fin n) :=
  (x i - savedMean block x) * savedRstd block x * w i + bias.getD (fun _ => 0) i

theorem maskedForward_correct {n block} (covers : n ≤ block) (x w : Row n)
    (bias : Option (Row n)) (i : Fin n) :
    maskedForward block x w bias i = affine x w bias i := by
  obtain ⟨hm, hs⟩ := saved_statistics covers x
  simp [maskedForward, hm, hs, affine, normalized, center]

def maskedDX {n} (block : Nat) (x w dy : Row n) (i : Fin n) :=
  let z := fun j => (x j - savedMean block x) * savedRstd block x
  let g := fun j => dy j * w j
  (g i - maskedSum block g / n - z i * (maskedSum block (fun j => g j * z j) / n)) *
    savedRstd block x

theorem maskedDX_correct {n block} (covers : n ≤ block) (x w dy : Row n) (i : Fin n) :
    maskedDX block x w dy i = inputGrad x w dy i := by
  obtain ⟨hm, hs⟩ := saved_statistics covers x
  simp [maskedDX, hm, hs, inputGrad, maskedSum_eq covers, normalized, center, mean]

private theorem flatten_chunks (chunks tile : Nat) (f : Nat → ℝ) :
    (∑ c ∈ Finset.range chunks, ∑ k ∈ Finset.range tile, f (c * tile + k)) =
      ∑ k ∈ Finset.range (chunks * tile), f k := by
  induction chunks with
  | zero => simp
  | succ c ih => rw [Finset.sum_range_succ, ih, Nat.succ_mul, Finset.sum_range_add]

/-- The affine backward kernel keeps one accumulator per lane across chunks,
then sums the lanes. This order visits each logical row exactly once. -/
def chunkedSum {m} (chunks tile : Nat) (f : Row m) :=
  ∑ k ∈ Finset.range tile, ∑ c ∈ Finset.range chunks, loadMasked f (c * tile + k)

theorem chunkedSum_eq {m chunks tile} (covers : m ≤ chunks * tile) (f : Row m) :
    chunkedSum chunks tile f = ∑ r, f r := by
  unfold chunkedSum
  rw [Finset.sum_comm, flatten_chunks]
  exact maskedSum_eq covers f

def affineGradients {m n} (chunks tile block : Nat) (x dy : Fin m → Row n)
    (hasBias : Bool) (i : Fin n) : ℝ × Option ℝ :=
  (chunkedSum chunks tile (fun r => dy r i * ((x r i - savedMean block (x r)) *
      savedRstd block (x r))),
    if hasBias then some (chunkedSum chunks tile (fun r => dy r i)) else none)

theorem affineGradients_correct {m n chunks tile block} (rowCover : m ≤ chunks * tile)
    (colCover : n ≤ block) (x dy : Fin m → Row n) (hasBias : Bool) (i : Fin n) :
    affineGradients chunks tile block x dy hasBias i =
      (weightGrad x dy i, if hasBias then some (biasGrad dy i) else none) := by
  simp [affineGradients, weightGrad, biasGrad, chunkedSum_eq rowCover, normalized, center,
    fun a => (saved_statistics colCover a).1, fun a => (saved_statistics colCover a).2]

end

end VeriTile.Bench.NanoGPT.LayerNorm
