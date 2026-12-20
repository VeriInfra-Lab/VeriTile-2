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

/-! ## Concrete output-value witnesses (A1, B1, B2)

Exact numeric instances of `add_output`, `product_output`, and `transpose_output`
matching the K-L GPU-batch reference checks (`tilelang-examples-001` and
`tilelang-examples-triton-001`). -/

def witnessAddX : Nat → ℝ
  | 0 => 10
  | 1 => 1
  | 2 => -4
  | _ => 0

def witnessAddY : Nat → ℝ
  | 0 => 5
  | 1 => 3
  | 2 => 4
  | _ => 0

def witnessAddState : DistState where
  numRanks := 1
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell a :=
    if a.space = .global 0 then
      if a.region = ⟨(`X : Lean.Name).toString⟩ then .of .fp32 (some (witnessAddX a.offset))
      else if a.region = ⟨(`Y : Lean.Name).toString⟩ then .of .fp32 (some (witnessAddY a.offset))
      else .of .fp32 (some 99)
    else .of .fp32 (some 99)

/-- Concrete output-value witness for A1 `vector_addition`:
`[10, 1, -4] + [5, 3, 4] = [15, 4, 0]`, overwriting initial sentinel `99` on
`Out[0..2]` while leaving untouched tail cell `Out[3] = 99`. -/
theorem witness_vector_addition_values :
    witnessAddState.cell (addr `Out 0) = .of .fp32 (some 99) ∧
    witnessAddState.cell (addr `Out 3) = .of .fp32 (some 99) ∧
    ∃ t, addRun 3 [0] (fun p _ => .cta ⟨0, [p]⟩)
        (fun p => (List.range (width 3 p)).map fun j => [j]) witnessAddState = some t ∧
      t.cell (addr `Out 0) = .of .fp32 (some 15) ∧
      t.cell (addr `Out 1) = .of .fp32 (some 4) ∧
      t.cell (addr `Out 2) = .of .fp32 (some 0) ∧
      t.cell (addr `Out 3) = .of .fp32 (some 99) := by
  obtain ⟨t, ht, hout, hframe⟩ :=
    add_output 3 [0] (List.Perm.refl _) (fun p _ => .cta ⟨0, [p]⟩) (fun _ _ => rfl)
      (fun p => (List.range (width 3 p)).map fun j => [j]) (fun _ => List.Perm.refl _)
      witnessAddX witnessAddY witnessAddState
      (fun i _ => by simp [witnessAddState, addr])
      (fun i _ => by
        simp [witnessAddState, addr,
          show (`Y : Lean.Name).toString ≠ (`X : Lean.Name).toString from DSL.atomicName_toString_ne])
  have hinit0 : witnessAddState.cell (addr `Out 0) = .of .fp32 (some 99) := by
    simp [witnessAddState, addr,
      show (`Out : Lean.Name).toString ≠ (`X : Lean.Name).toString from DSL.atomicName_toString_ne,
      show (`Out : Lean.Name).toString ≠ (`Y : Lean.Name).toString from DSL.atomicName_toString_ne]
  have hinit3 : witnessAddState.cell (addr `Out 3) = .of .fp32 (some 99) := by
    simp [witnessAddState, addr,
      show (`Out : Lean.Name).toString ≠ (`X : Lean.Name).toString from DSL.atomicName_toString_ne,
      show (`Out : Lean.Name).toString ≠ (`Y : Lean.Name).toString from DSL.atomicName_toString_ne]
  refine ⟨hinit0, hinit3, t, ht, ?_, ?_, ?_, ?_⟩
  · have h0 := hout 0 (by decide)
    norm_num [add, witnessAddX, witnessAddY] at h0
    exact h0
  · have h1 := hout 1 (by decide)
    norm_num [add, witnessAddX, witnessAddY] at h1
    exact h1
  · have h2 := hout 2 (by decide)
    norm_num [add, witnessAddX, witnessAddY] at h2
    exact h2
  · rw [hframe `Out 3 (fun j hj eq => by
      have := congrArg Addr.offset eq; simp [addr] at this; omega)]
    exact hinit3

def witnessProductX : Nat → ℝ
  | 0 => 1
  | 1 => 2
  | 2 => 3
  | 3 => 4
  | _ => 0

def witnessProductY : Nat → ℝ
  | 0 => 5
  | 1 => 6
  | 2 => 7
  | 3 => 8
  | _ => 0

def witnessProductState : DistState where
  numRanks := 1
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell _ := .of .fp32 (some (-7))

/-- Concrete output-value witness for B1 `matmul_triton1`:
`[[1, 2], [3, 4]] · [[5, 6], [7, 8]] = [[19, 22], [43, 50]]` in the FP32
tile accumulator of `Product.runTile`, replacing initial sentinel `-7`. -/
theorem witness_matmul_triton1_values :
    witnessProductState.cell ((Product.acc ⟨0, [0]⟩).addrAt [0, 0]) = .of .fp32 (some (-7)) ∧
    ∃ u, Product.runTile ⟨0, [0]⟩
        (fun i j => witnessProductX (i * 2 + j))
        (fun i j => witnessProductY (i * 2 + j))
        2 2 2 0 0 witnessProductState 1 = some u ∧
      u.cell ((Product.acc ⟨0, [0]⟩).addrAt [0, 0]) = .of .fp32 (some 19) ∧
      u.cell ((Product.acc ⟨0, [0]⟩).addrAt [0, 1]) = .of .fp32 (some 22) ∧
      u.cell ((Product.acc ⟨0, [0]⟩).addrAt [1, 0]) = .of .fp32 (some 43) ∧
      u.cell ((Product.acc ⟨0, [0]⟩).addrAt [1, 1]) = .of .fp32 (some 50) := by
  obtain ⟨_, u00, h00, v00⟩ :=
    product_output (m := 2) (n := 2) ⟨0, by decide⟩ ⟨0, by decide⟩ 2
      witnessProductX witnessProductY witnessProductState
  obtain ⟨_, u01, h01, v01⟩ :=
    product_output (m := 2) (n := 2) ⟨0, by decide⟩ ⟨1, by decide⟩ 2
      witnessProductX witnessProductY witnessProductState
  obtain ⟨_, u10, h10, v10⟩ :=
    product_output (m := 2) (n := 2) ⟨1, by decide⟩ ⟨0, by decide⟩ 2
      witnessProductX witnessProductY witnessProductState
  obtain ⟨_, u11, h11, v11⟩ :=
    product_output (m := 2) (n := 2) ⟨1, by decide⟩ ⟨1, by decide⟩ 2
      witnessProductX witnessProductY witnessProductState
  have heq01 : u01 = u00 := Option.some.inj (h01.symm.trans h00)
  have heq10 : u10 = u00 := Option.some.inj (h10.symm.trans h00)
  have heq11 : u11 = u00 := Option.some.inj (h11.symm.trans h00)
  rw [heq01] at v01
  rw [heq10] at v10
  rw [heq11] at v11
  refine ⟨rfl, u00, h00, ?_, ?_, ?_, ?_⟩
  · norm_num [product, witnessProductX, witnessProductY, Fin.sum_univ_two] at v00
    exact v00
  · norm_num [product, witnessProductX, witnessProductY, Fin.sum_univ_two] at v01
    exact v01
  · norm_num [product, witnessProductX, witnessProductY, Fin.sum_univ_two] at v10
    exact v10
  · norm_num [product, witnessProductX, witnessProductY, Fin.sum_univ_two] at v11
    exact v11

def witnessTransposeX : Nat → ℝ
  | 0 => 1
  | 1 => 2
  | 2 => 3
  | 3 => 4
  | 4 => 5
  | 5 => 6
  | _ => 0

def witnessTransposeOrder : List (Fin 2 × Fin 3) :=
  [(⟨0, by decide⟩, ⟨0, by decide⟩), (⟨0, by decide⟩, ⟨1, by decide⟩), (⟨0, by decide⟩, ⟨2, by decide⟩),
   (⟨1, by decide⟩, ⟨0, by decide⟩), (⟨1, by decide⟩, ⟨1, by decide⟩), (⟨1, by decide⟩, ⟨2, by decide⟩)]

def witnessTransposeState : DistState where
  numRanks := 1
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell a :=
    if a.space = .global 0 ∧ a.region = ⟨"X"⟩ then .of .fp16 (some (witnessTransposeX a.offset))
    else .of .fp16 (some 99)

/-- Concrete output-value witness for B2 `matrix_transpose`:
transposing `2×3` `[[1, 2, 3], [4, 5, 6]]` yields `3×2` `[[1, 4], [2, 5], [3, 6]]`
in flat row-major `Out[0..5]`, overwriting sentinel `99` while leaving untouched
`Out[6] = 99`. -/
theorem witness_matrix_transpose_values :
    witnessTransposeState.cell (globalCell "Out" 0) = .of .fp16 (some 99) ∧
    witnessTransposeState.cell (globalCell "Out" 6) = .of .fp16 (some 99) ∧
    ∃ t, transposeRun witnessTransposeOrder witnessTransposeState = some t ∧
      t.cell (globalCell "Out" 0) = .of .fp16 (some 1) ∧
      t.cell (globalCell "Out" 1) = .of .fp16 (some 4) ∧
      t.cell (globalCell "Out" 2) = .of .fp16 (some 2) ∧
      t.cell (globalCell "Out" 3) = .of .fp16 (some 5) ∧
      t.cell (globalCell "Out" 4) = .of .fp16 (some 3) ∧
      t.cell (globalCell "Out" 5) = .of .fp16 (some 6) ∧
      t.cell (globalCell "Out" 6) = .of .fp16 (some 99) := by
  have hcovers : ∀ rc : Fin 2 × Fin 3, rc ∈ witnessTransposeOrder := by
    rintro ⟨⟨r, hr⟩, ⟨c, hc⟩⟩
    interval_cases r <;> interval_cases c <;> simp [witnessTransposeOrder]
  obtain ⟨t, ht, hout, hframe⟩ :=
    transpose_output witnessTransposeOrder hcovers witnessTransposeState witnessTransposeX
      (fun i _ => by simp [witnessTransposeState, globalCell])
  have hinit0 : witnessTransposeState.cell (globalCell "Out" 0) = .of .fp16 (some 99) := by
    simp [witnessTransposeState, globalCell]
  have hinit6 : witnessTransposeState.cell (globalCell "Out" 6) = .of .fp16 (some 99) := by
    simp [witnessTransposeState, globalCell]
  refine ⟨hinit0, hinit6, t, ht, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [transpose, witnessTransposeX] using hout ⟨0, by decide⟩ ⟨0, by decide⟩
  · simpa [transpose, witnessTransposeX] using hout ⟨0, by decide⟩ ⟨1, by decide⟩
  · simpa [transpose, witnessTransposeX] using hout ⟨1, by decide⟩ ⟨0, by decide⟩
  · simpa [transpose, witnessTransposeX] using hout ⟨1, by decide⟩ ⟨1, by decide⟩
  · simpa [transpose, witnessTransposeX] using hout ⟨2, by decide⟩ ⟨0, by decide⟩
  · simpa [transpose, witnessTransposeX] using hout ⟨2, by decide⟩ ⟨1, by decide⟩
  · rw [hframe (globalCell "Out" 6) (Or.inr (by decide))]
    exact hinit6

#axiomsClean witness_vector_addition_values
#axiomsClean witness_matmul_triton1_values
#axiomsClean witness_matrix_transpose_values

/--
info: Trust assumptions used by witness_vector_addition_values:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_vector_addition_values

/--
info: Trust assumptions used by witness_matmul_triton1_values:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matmul_triton1_values

/--
info: Trust assumptions used by witness_matrix_transpose_values:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_matrix_transpose_values

end
end VeriTile.Bench.TileLang.Examples.Families.Bindings
