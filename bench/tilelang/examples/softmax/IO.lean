import bench.tilelang.examples.softmax.Proofs.Source
import bench.tilelang.examples.reduce.Proofs.Fragment
import VeriTile.Triton.Math.Softmax

/-! Row addresses, inputs and execution of the four checked source forms.
The interpreted scalar graph uses the TileLang real carrier and abstract
rounding at the final global store. -/
namespace VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton VeriTile.Triton.TiledSoftmax
open VeriTile.Bench.TileLang.Examples.Reduce

noncomputable section

def cta (i : Nat) : Cta := ⟨0, [i]⟩
def globalCell (buf : String) (i B j : Nat) : Addr := ⟨.global 0, ⟨buf⟩, i * B + j⟩
def constant (j : Nat) : Addr := ⟨.global 0, ⟨"Consts"⟩, j⟩
def frag (i : Nat) (buf : String) (j : Nat) : Addr := ⟨.fragment (cta i), ⟨buf⟩, j⟩

def log2e : ℝ := 1 / Real.log 2

/-- All row coordinates and serial indices fit in the one-dimensional launch. -/
def Valid (M B i : Nat) (s : DistState) : Prop :=
  0 < B ∧ i < M ∧ M ≤ 2^31 ∧ B < 2^31 ∧ 0 < s.numRanks

/-- Actual typed cells. Only the online form also needs the negative-infinity seed. -/
structure Input {B : Nat} (i : Nat) (s : DistState) (xs : Fin B → ℝ) : Prop where
  row : ∀ j : Fin B, s.cell (globalCell "X" i B j.val) = floatCell .fp32 (some (xs j))
  scale : s.cell (constant 0) = floatCell .fp32 (some log2e)

def Seed (s : DistState) : Prop := s.cell (constant 1) = floatCell .fp32 ⊥

/-- The serial stores have destinations distinct from their sources. The right
sides use the pre-loop snapshot and the writes occur in ascending j order. -/
def writeRow (atAddr : Nat → Addr) (value : Nat → MemCell) (s : DistState) : Nat → DistState
  | 0 => s
  | j + 1 => (writeRow atAddr value s j).putCell (atAddr j) (value j)

def read (s : DistState) (p : Addr) : WithBot ℝ := readFloat .fp32 (s.cell p)

def exp2e (scale x : WithBot ℝ) : WithBot ℝ :=
  WithBot.realExp2 (WithBot.realMul x scale)

def store (R : RoundingModel) (d : FloatDType) (x : WithBot ℝ) : MemCell :=
  Expr.storeCell R (.global 0) d .fp32 x

def dispatch (op : TileOpCall) (i B : Nat) (s : DistState) : Option DistState :=
  op.run reduceLibrary (.cta (cta i))
    [(`Row, .region (rowFragment (cta i) "Row" B)), (`Peak, .region (accumulator (cta i) "Peak")),
     (`E, .region (rowFragment (cta i) "E" B)), (`Total, .region (accumulator (cta i) "Total"))] s

def stage (i B : Nat) (s : DistState) : DistState :=
  writeRow (frag i "Row") (fun j => s.cell (globalCell "X" i B j)) s B

def exponentiate (shift : Bool) (i B : Nat) (s : DistState) : DistState :=
  writeRow (frag i "E") (fun j =>
    let x := read s (frag i "Row" j)
    let u := if shift then WithBot.realSub x (read s (frag i "Peak" 0)) else x
    floatCell .fp32 (exp2e (read s (constant 0)) u)) s B

def finish (R : RoundingModel) (d : FloatDType) (i B : Nat) (s : DistState) : DistState :=
  writeRow (globalCell "Out" i B) (fun j =>
    store R d (WithBot.realDiv (read s (frag i "E" j)) (read s (frag i "Total" 0)))) s B

/-- Local scalar state of the first pass. Both terms use the new maximum,
and the left product uses the previous total. -/
def scan (i B : Nat) (s : DistState) : Nat → WithBot ℝ × WithBot ℝ
  | 0 => (read s (constant 1), some 0)
  | j + 1 =>
    let (m, l) := scan i B s j
    let x := read s (globalCell "X" i B j)
    let next := if m < x then x else m
    let scale := exp2e (read s (constant 0)) (WithBot.realSub m next)
    let term := exp2e (read s (constant 0)) (WithBot.realSub x next)
    (next, WithBot.realAdd (WithBot.realMul scale l) term)

def secondPass (R : RoundingModel) (i B : Nat) (s : DistState) : DistState :=
  let (m, l) := scan i B s B
  writeRow (globalCell "Out" i B) (fun j =>
    let x := read s (globalCell "X" i B j)
    store R .fp32 (WithBot.realDiv (exp2e (read s (constant 0)) (WithBot.realSub x m)) l)) s B

open Classical in
/-- Require the complete bound form, including each scalar loop and store, before
dispatching its tile calls. The default program is the quotation for this form. -/
def runCTA (f : Form) (R : RoundingModel) (M B i : Nat) (s : DistState)
    (p : Program := f.source) : Option DistState := do
  guard (0 < B ∧ i < M ∧ M ≤ 2^31 ∧ B < 2^31 ∧ 0 < s.numRanks)
  guard (p.bind [(`M, .integer M), (`B, .integer B)] = .ok (Shape.bound f M B))
  match ← p.tileOps.toOption with
  | [] => return secondPass R i B s
  | [add] =>
    let t ← dispatch add i B (exponentiate false i B (stage i B s))
    return finish R f.dtype i B t
  | [high, add] =>
    let t ← dispatch high i B (stage i B s)
    let u ← dispatch add i B (exponentiate true i B t)
    return finish R f.dtype i B u
  | _ => none

def Frame (i B : Nat) (s t : DistState) : Prop :=
  ∀ p : Addr, p.space = .global 0 → (∀ j : Fin B, p ≠ globalCell "Out" i B j.val) →
    t.cell p = s.cell p

/-- Readback test for the actual destination dtype, including all lanes and the global frame. -/
def Writes (f : Form) (R : RoundingModel) (M B i : Nat) (s : DistState) (ys : Fin B → ℝ)
    (p : Program := f.source) : Prop :=
  ∃ t, runCTA f R M B i s p = some t ∧
    (∀ j : Fin B, t.cell (globalCell "Out" i B j.val) =
      floatCell f.dtype (some (R.round f.dtype (ys j)))) ∧ Frame i B s t

end
end VeriTile.Bench.TileLang.Examples.Softmax
