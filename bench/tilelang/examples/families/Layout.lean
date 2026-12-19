import VeriTile.TileLang
import VeriTile.Meta.StatementAudit

/-! B2 and C2. The memory seen by all reads is the input snapshot. -/
namespace VeriTile.Bench.TileLang.Examples.Families
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
noncomputable section

def globalCell (name : String) (i : Nat) : Addr := ⟨.global 0, ⟨name⟩, i⟩

/-- Single-tile FP16 transpose. There is one writer per (column,row). -/
def transposeTile (m d : Nat) (a : Agent) : Contract :=
  writeContract a True
    {p | p = globalCell "X" p.offset ∧ p.offset < m * d}
    {p | p = globalCell "Out" p.offset ∧ p.offset < d * m}
    (fun mem p => mem (globalCell "X" (p.offset % m * d + p.offset / m)))

theorem transpose_index {m d : Nat} (r : Fin m) (c : Fin d) :
    (c.val * m + r.val) % m * d + (c.val * m + r.val) / m = r.val * d + c.val := by
  have hm := Nat.zero_lt_of_lt r.isLt
  rw [Nat.add_comm (c.val * m), Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt r.isLt,
    Nat.add_mul_div_right _ _ hm, Nat.div_eq_of_lt r.isLt, zero_add]

theorem flat_bound {m d : Nat} (r : Fin m) (c : Fin d) :
    r.val * d + c.val < m * d := by
  calc
    _ < r.val * d + d := by omega
    _ = (r.val + 1) * d := (Nat.succ_mul ..).symm
    _ ≤ m * d := Nat.mul_le_mul_right d r.isLt

theorem transpose_correct (m d : Nat) (a : Agent) (s : DistState) (x : Nat → ℝ)
    (hx : ∀ i, i < m*d → s.cell (globalCell "X" i) = .of .fp16 (some (x i))) :
    ∃ t, (transposeTile m d a).run s = some t ∧
      (∀ (c : Fin d) (r : Fin m), t.cell (globalCell "Out" (c.val * m + r.val)) =
        .of .fp16 (some (x (r.val * d + c.val)))) ∧
      (∀ p, (p ≠ globalCell "Out" p.offset ∨ d * m ≤ p.offset) → t.cell p = s.cell p) := by
  refine ⟨_, Contract.run_eq_some_of_pre _ (by exact True.intro), ?_, ?_⟩
  · intro c r
    unfold transposeTile writeContract
    rw [overlay_cell_of_mem _ _ (show globalCell "Out" (c.val*m+r.val) ∈
      {p : Addr | p = globalCell "Out" p.offset ∧ p.offset < d*m} from ⟨rfl, flat_bound c r⟩)]
    change s.cell (globalCell "X" ((c.val*m+r.val)%m*d+(c.val*m+r.val)/m)) = _
    rw [transpose_index r c, hx _ (flat_bound r c)]
  · intro p hp
    apply overlay_cell_of_not_mem
    intro h
    exact hp.elim (fun hn => hn h.1) (fun hn => Nat.not_lt_of_ge hn h.2)

def matrixView (name : String) (m d : Nat) : Expr.Region :=
  { base := globalCell name 0, axes := [⟨m, d⟩, ⟨d, 1⟩], dtype := .fp16 }

theorem cell_select (name : String) {m d : Nat} (r : Fin m) (c : Fin d) :
    (matrixView name m d).select [.point r.val, .point c.val] =
      .ok { base := globalCell name (r.val*d+c.val), axes := [], dtype := .fp16 } := by
  have hr := Int.ofNat_lt.mpr r.isLt
  have hc := Int.ofNat_lt.mpr c.isLt
  simp [matrixView, globalCell, Expr.Region.select, hr, hc]
  rfl

def transposeFrame {m d : Nat} (r : Fin m) (c : Fin d) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`row, .integer r.val), (`col, .integer c.val),
      (`X, .region (matrixView "X" m d)), (`Out, .region (matrixView "Out" d m))]
    fixed := [`row, `col, `X, `Out]
    floats := some (.real .triv) }

def transposeStore : Statement :=
  .assign (.index `Out [.atIndex (.ident `col), .atIndex (.ident `row)])
    (.index `X [.atIndex (.ident `row), .atIndex (.ident `col)])

open private Expr.assign Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
theorem transpose_step {m d : Nat} (r : Fin m) (c : Fin d) (s : DistState) (v : ℝ)
    (hx : s.cell (globalCell "X" (r.val*d+c.val)) = .of .fp16 (some v)) :
    Expr.step (transposeFrame r c s) transposeStore =
      .ok { transposeFrame r c s with memory := s.putCell (globalCell "Out" (c.val*m+r.val)) (.of .fp16 (some v)) } := by
  let f := transposeFrame r c s
  have hr : f.names.lookup `row = some (.integer r.val) := rfl
  have hc : f.names.lookup `col = some (.integer c.val) := rfl
  have hi : f.names.lookup `X = some (.region (matrixView "X" m d)) := rfl
  have ho : f.names.lookup `Out = some (.region (matrixView "Out" d m)) := rfl
  have hf : f.floats = some (.real .triv) := rfl
  have hm : f.memory = s := rfl
  change Expr.step f _ = _
  simp only [transposeStore, Expr.step, Expr.assign, Expr.read, Expr.eval, Expr.lookupView,
    Expr.subscripts, Expr.integer, Expr.floats, hr, hc, hi, ho, hf, hm, cell_select "X" r c,
    cell_select "Out" c r, hx, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

#axiomsClean transpose_step

/-! C2. `fixed` and `scalar` are specializations of the two metadata switches.
Metadata is decoded to natural indices by the checked host contract. -/

def startAt (cu : Option (Nat → Nat)) (fixed b : Nat) : Nat :=
  match cu with
  | none => b * fixed
  | some starts => starts b

def shiftAt (perBatch : Option (Nat → Nat)) (scalar b : Nat) : Nat :=
  match perBatch with
  | none => scalar
  | some offsets => offsets b

def left (interleaved : Bool) (k : Nat) := if interleaved then 2*k else k
def right (interleaved : Bool) (h k : Nat) := if interleaved then 2*k+1 else k+h

def pairAt (interleaved : Bool) (h col : Nat) :=
  if interleaved then col / 2 else if col < h then col else col - h

def isSecond (interleaved : Bool) (h col : Nat) : Prop :=
  if interleaved then col % 2 = 1 else h ≤ col

theorem pair_partition (il : Bool) (h col : Nat) (hc : col < 2*h) :
    pairAt il h col < h ∧
    (isSecond il h col ↔ right il h (pairAt il h col) = col) ∧
    (¬isSecond il h col ↔ left il (pairAt il h col) = col) := by
  cases il <;> simp [left, right, pairAt, isSecond] <;> (try split_ifs) <;> omega

theorem pair_bounds (il : Bool) (h k : Nat) (hk : k < h) :
    left il k < 2*h ∧ right il h k < 2*h ∧ left il k ≠ right il h k ∧
    pairAt il h (left il k) = k ∧ pairAt il h (right il h k) = k := by
  cases il <;> simp [left, right, pairAt] <;> omega

def pairValues (il conj : Bool) (h rows pos k : Nat)
    (x : Nat → ℝ) (cos sin : Nat → Nat → ℝ) : ℝ × ℝ :=
  let a := x (left il k)
  let b := x (right il h k)
  let co := if pos < rows then cos pos k else 1
  let sn := if pos < rows then sin pos k else 0
  let s := if conj then -sn else sn
  (a * co - b * s, a * s + b * co)

/-- Evaluate only prefix pairs. All suffix cells retain their entry value. -/
def rotaryRow (il conj : Bool) (h rows pos : Nat)
    (x entry : Nat → ℝ) (cos sin : Nat → Nat → ℝ) (col : Nat) : ℝ :=
  if col < 2*h then
    let k := pairAt il h col
    let v := pairValues il conj h rows pos k x cos sin
    if right il h k = col then v.2 else v.1
  else entry col

open Classical in
theorem rotary_correct (il conj : Bool) (h rows pos : Nat)
    (x entry : Nat → ℝ) (cos sin : Nat → Nat → ℝ)
    (suffix : ∀ i, 2*h ≤ i → entry i = x i) (col : Nat) :
    rotaryRow il conj h rows pos x entry cos sin col =
      if col < 2*h then
        let k := pairAt il h col
        let a := x (left il k)
        let b := x (right il h k)
        let co := if pos < rows then cos pos k else 1
        let sn := if pos < rows then sin pos k else 0
        let s := if conj then -sn else sn
        if isSecond il h col then a*s + b*co else a*co - b*s
      else x col := by
  by_cases hc : col < 2*h
  · simp only [rotaryRow, hc, if_true, pairValues, (pair_partition il h col hc).2.1]
  · simp [rotaryRow, hc, suffix col (by omega)]

#axiomsClean transpose_correct
#axiomsClean rotary_correct
end
end VeriTile.Bench.TileLang.Examples.Families
