import bench.tilelang.examples.reduce.Kernels
import bench.tilelang.examples.reduce.Proofs.Fragment

/-! Per-CTA row IO and the execution of the row-reduction idiom. These quotations mix
a serial loop and a tile operator, outside the expression-only thread evaluator. -/
namespace VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell)

def input (i N j : Nat) : Addr := ⟨.global 0, ⟨"X"⟩, i * N + j⟩
def output (i : Nat) : Addr := ⟨.global 0, ⟨"Out"⟩, i⟩
def block (i : Nat) : Cta := ⟨0, [i]⟩
def lane (i j : Nat) : Addr := ⟨.fragment (block i), ⟨"Row"⟩, j⟩
def result (i : Nat) : Addr := (accumulator (block i) "Acc").pointAddr [0]

/-- Exact input cells of one full tile. No requirements on padding or on previous outputs. -/
def Reads {B : Nat} (i N : Nat) (xs : Fin B → ℝ) (s : DistState) : Prop :=
  ∀ j, s.cell (input i N j.val) = floatCell .fp32 (some (xs j))

/-- All global cells outside Out[i] survive this CTA. -/
def Frame (i : Nat) (s t : DistState) : Prop :=
  ∀ p : Addr, p.space = .global 0 → p ≠ output i → t.cell p = s.cell p

def column (rev : Bool) (B j : Nat) : Nat := if rev then B - 1 - j else j

/-- Interpret the serial staging loop one load/store pair at a time. -/
def stage (rev : Bool) (i N B : Nat) (s : DistState) : Nat → DistState
  | 0 => s
  | j + 1 =>
    let t := stage rev i N B s j
    t.putCell (lane i j) (t.cell (input i N (column rev B j)))

/-- Read the subscript from the elaborated serial-loop body. -/
def direction (p : Program) : Option Bool := do
  let [⟨.serial, [⟨`j, .integer 0, .ident `B, .integer 1⟩],
    [.assign (.index `Row [.atIndex (.integer 0), .atIndex (.ident `j)])
      (.index `X [.atIndex (.ident `i), .atIndex idx])]⟩] ← p.loops.toOption | none
  match idx with
  | .ident `j => some false
  | .binary .sub (.binary .sub (.ident `B) (.integer 1)) (.ident `j) => some true
  | _ => none

/-- A5.5 dispatch on the actual A3.6 call of the quotation. -/
noncomputable def call (p : Program) (i B : Nat) (s : DistState) : Option DistState := do
  let [c] ← p.tileOps.toOption | none
  c.run reduceLibrary (.cta (block i))
    [(`Row, .region (rowFragment (block i) "Row" B)),
     (`Acc, .region (accumulator (block i) "Acc"))] s

def specialized (p : Program) (name op : Lean.Name)
    (rev aliasResult : Bool) (axis M N B : Nat) : Program :=
  let col : Value := if rev then .binary .sub (.binary .sub (.integer B) (.integer 1)) (.ident `j)
                     else .ident `j
  let acc : Value := .index `Acc [.atIndex (.integer 0)]
  let out : Place := .index `Out [.atIndex (.ident `i)]
  let finish := if aliasResult then
      [Statement.assign (.variable `result) acc, .assign out (.ident `result)]
    else [.assign out acc]
  let body : List Statement := [
    .assign (.variable `Row) (.call `T.alloc_fragment
      [.pos (.list [.integer 1, .integer B]), .pos (.ident `T.float32)]),
    .assign (.variable `Acc) (.call `T.alloc_fragment
      [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .loop [`j] `T.serial [.pos (.integer B)]
      [.assign (.index `Row [.atIndex (.integer 0), .atIndex (.ident `j)])
        (.index `X [.atIndex (.ident `i), .atIndex col])],
    .invoke op [.pos (.ident `Row), .pos (.ident `Acc), .keyword `dim (.integer axis),
      .keyword `clear (.boolean true)]]
  { p with definition := .direct {
      name := name, params := [.required `X], body := [
        .annotate `X (.list [.integer M, .integer N]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer M]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer M), .keyword `threads (.integer 1)] [`i] (body ++ finish),
        .ret (.ident `Out)] } }

/-- Match the complete bound loop and store, including the optional scalar alias.
The actual operator, axis and clear argument are dispatched by `call`. -/
def MatchesForm (p : Program) (rev : Bool) (M N B : Nat) : Prop :=
  ∃ name op aliasResult axis,
    p.bind [(`M, .integer M), (`N, .integer N), (`B, .integer B)] =
      .ok (specialized p name op rev aliasResult axis M N B)

open Classical in
/-- Interpret one CTA of the five verified source forms. The exact-real FP32 store
rounds trivially. The temporary of the non-inlined maximum is a scalar alias. -/
noncomputable def runCTA (p : Program) (M N B i : Nat) (s : DistState) : Option DistState := do
  guard (i < M ∧ M ≤ 2^31 ∧ B ≤ N ∧ N < 2^31 ∧ 0 < s.numRanks)
  let rev ← direction p
  guard (MatchesForm p rev M N B)
  let t ← call p i B (stage rev i N B s B)
  return t.putCell (output i)
    (Expr.storeCell .triv (.global 0) .fp32 .fp32 (readFloat .fp32 (t.cell (result i))))

end VeriTile.Bench.TileLang.Examples.Reduce
