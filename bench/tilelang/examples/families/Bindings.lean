-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/attention_fwd_triton2/RealCorrect.lean:1-35; VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/matmul_triton1/RealCorrect.lean:1-27; VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/matrix_transpose/RealCorrect.lean:1-22; VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/rotary_transform/RealCorrect.lean:1-47; VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/softmax_triton3/RealCorrect.lean:1-45; VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/vector_addition/RealCorrect.lean:1-26
-- Licence: MIT
-- Changes: transcribed to Lean; specialize the six logical results and prove their TileLang counterparts
import bench.tilelang.examples.families.Schedules
import bench.tilelang.examples.families.Product
import bench.tilelang.examples.families.Reduction
import bench.tilelang.examples.families.Rotary

/-! Logical projections of the six selected real targets. Shapes and
metadata are decoded before these boundaries. See REPORT.md for the
obligations that remain outside the statements. -/
namespace VeriTile.Bench.TileLang.Examples.Families.Bindings
open VeriTile.Triton VeriTile.Dist VeriTile.TileLang Elementwise
noncomputable section

def add (xs ys : Nat → ℝ) (i : Nat) := xs i + ys i

theorem add_output (n : Nat) (pids : List Nat)
    (cover : pids.Perm (List.range ((n+1023)/1024)))
    (assign : Nat → List Nat → Agent) (ha : ∀ p is, (assign p is).cta? = some ⟨0,[p]⟩)
    (order : Nat → List (List Nat))
    (ho : ∀ p, (order p).Perm ((List.range (width n p)).map fun j => [j]))
    (xs ys : Nat → ℝ) (s : DistState)
    (hx : ∀ i, i < n → s.cell (addr `X i) = .of .fp32 (some (xs i)))
    (hy : ∀ i, i < n → s.cell (addr `Y i) = .of .fp32 (some (ys i))) :
    ∃ t, addRun n pids assign order s = some t ∧
      (∀ i, i < n → t.cell (addr `Out i) = .of .fp32 (some (add xs ys i))) ∧
      (∀ (r : Lean.Name) i, (∀ j, j < n → addr r i ≠ addr `Out j) →
        t.cell (addr r i) = s.cell (addr r i)) :=
  masked_add_all n pids cover assign ha order ho xs ys s hx hy

def softmax {n : Nat} (xs ms : Fin n → ℝ) (i : Fin n) :=
  Real.exp (xs i + ms i) / ∑ j : Fin n, Real.exp (xs j + ms j)

theorem softmax_output {n : Nat} (xs ms : Fin n → ℝ) (i : Fin n) :
    runSoftmax xs (some ms) i = softmax xs ms i ∧
    runSoftmax xs none i = Real.exp (xs i) / ∑ j : Fin n, Real.exp (xs j) := by
  exact ⟨softmax_serial xs (some ms) i, by simpa [bias] using softmax_serial xs none i⟩

def product {m k n : Nat} (a : Fin m → Fin k → ℝ) (b : Fin k → Fin n → ℝ)
    (row : Fin m) (col : Fin n) := ∑ j : Fin k, a row j * b j col

theorem product_output {m n : Nat} (r : Fin m) (c : Fin n) (k : Nat)
    (x y : Nat → ℝ) (s : DistState) :
    let cols := (n+31)/32
    let pid := (r.val/32)*cols + c.val/32
    let z : Cta := ⟨0, [pid]⟩
    pid < (m+31)/32 * cols ∧
    ∃ u, Product.runTile z (fun i j => x (i*k+j)) (fun i j => y (i*n+j))
      m n k (pid/cols*32) (pid%cols*32) s ((k+31)/32) = some u ∧
      u.cell ((Product.acc z).addrAt [r.val%32, c.val%32]) = .of .fp32 (some
        (product (k := k) (fun i j => x (i.val*k+j.val)) (fun i j => y (i.val*n+j.val)) r c)) := by
  simpa only [product, Nat.mul_one] using Product.product_accumulator r c k k 1 n 1 x y s

def transpose (xs : Nat → Nat → ℝ) (col row : Nat) := xs row col

theorem transpose_output {m d : Nat} (order : List (Fin m × Fin d))
    (covers : ∀ rc, rc ∈ order) (s : DistState) (x : Nat → ℝ)
    (hx : ∀ i, i < m*d → s.cell (globalCell "X" i) = .of .fp16 (some (x i))) :
    ∃ t, transposeRun order s = some t ∧
      (∀ (c : Fin d) (r : Fin m), t.cell (globalCell "Out" (c.val*m+r.val)) =
        .of .fp16 (some (transpose (fun i j => x (i*d+j)) c.val r.val))) ∧
      (∀ p, (p ≠ globalCell "Out" p.offset ∨ d*m ≤ p.offset) → t.cell p = s.cell p) :=
  transpose_all order covers s x hx

def attentionScore (q k : Nat → Nat → ℝ) (qs ks : Nat → ℝ) (m j : Nat) : ℝ :=
  ((Finset.range 96).sum (fun d => q m d*k j d))*qs (m/128)*ks (j/64)

def attention (N : Nat) (q k v : Nat → Nat → ℝ) (qs ks : Nat → ℝ) (m d : Nat) : ℝ :=
  ((List.range N).map (fun j => pow2 (attentionScore q k qs ks m j)*v j d)).sum /
    ((List.range N).map (fun j => pow2 (attentionScore q k qs ks m j))).sum

theorem attention_output (n : Nat) (m : Fin n) (d : Fin 96)
    (q k v : Nat → Nat → ℝ) (qs ks : Nat → ℝ) :
    let score := fun j => (List.range 96).foldl (fun z i => z + q m.val i * k j i) 0 *
      qs (m.val/128) * ks (j/64)
    runOnline (blocks64 ((List.range n).map fun j => (score j, v j d.val))) =
      attention n q k v qs ks m.val d.val :=
  attention_serial n m.val d.val q k v qs ks

open Classical in
def rotation (il conj : Bool) (h rows pos : Nat) (x : Nat → ℝ)
    (cos sin : Nat → Nat → ℝ) (col : Nat) :=
  if col < 2*h then
    let k := pairAt il h col
    let a := x (left il k)
    let b := x (right il h k)
    let co := if pos < rows then cos pos k else 1
    let sn := if pos < rows then sin pos k else 0
    let signed := if conj then -sn else sn
    if isSecond il h col then a*signed+b*co else a*co-b*signed
  else x col

theorem rotation_output (ip il conj : Bool) (h rows pos : Nat)
    (x entry : Nat → ℝ) (cos sin : Nat → Nat → ℝ)
    (hAlias : ip = Bool.true → entry = x)
    (suffix : ∀ i, 2*h ≤ i → entry i = x i) (col : Nat) :
    runPairs ip il conj h rows pos x entry cos sin h col =
      rotation il conj h rows pos x cos sin col := by
  rw [← show rotaryRow il conj h rows pos x entry cos sin col =
      rotation il conj h rows pos x cos sin col from rotary_correct il conj h rows pos x entry cos sin suffix col]
  rw [runPairs_prefix ip il conj _ _ _ _ _ _ _ hAlias _ le_rfl]
  by_cases hc : col < 2*h
  · rw [if_pos ⟨hc, (pair_partition il h col hc).1⟩]
  · simp [hc, rotaryRow]

#axiomsClean add_output
#axiomsClean softmax_output
#axiomsClean product_output
#axiomsClean transpose_output
#axiomsClean attention_output
#axiomsClean rotation_output
end
end VeriTile.Bench.TileLang.Examples.Families.Bindings
