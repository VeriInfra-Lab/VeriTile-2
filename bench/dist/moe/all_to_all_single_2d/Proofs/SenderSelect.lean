import bench.dist.moe.all_to_all_single_2d.Proofs.SenderPrelude

/-! #1472. The two get_element_at calls in the D1 sender loop reduce
a one-hot selection of cumulative split values. The left endpoint uses
a signed predecessor and the right endpoint uses the natural target. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

variable {p : Params} {s : Fin p.W} {sms pid : Nat} {st : BlockState}
namespace Select

def input (prev : Bool) := if prev then "vt_sum_input1" else "vt_sum_input2"
def offsets (prev : Bool) := if prev then "vt_sum_offsets1" else "vt_sum_offsets2"
def lane (prev : Bool) := if prev then "vt_sum_lane1" else "vt_sum_lane2"
def value (prev : Bool) := if prev then "vt_sum_value1" else "vt_sum_value2"
def dest (prev : Bool) := if prev then "input_row_start" else "input_row_end"

def mask (W : Nat) (prev : Bool) : Op .int [W] :=
  let a := Op.arange W
  let t := Op.ref .nat [] "tgt_rank"
  let pred := Op.intToSigned 32 (.sub .int .nil (.intToSigned 32 (.castNatToInt t)) (.constInt 1))
  let q : Op .bool [W] := if prev then .eq .int .scalarR (.castNatToInt a) pred
    else .eq .nat .scalarR a t
  .where q (.ref .int [W] "input_splits_cumsum") (.broadcast (.constInt 0) [W])

def pick (W : Nat) (prev : Bool) : Op .int [] :=
  .reduceMaxInt (shape := [W]) ⟨0, by simp⟩ Bool.false
    (.where (.eq .nat .scalarR (.ref .nat [W] (offsets prev)) (.ref .nat [] (lane prev)))
      (.ref .int [W] (input prev))
      (.broadcast (.constInt (-2147483648)) [W]))

def body (W : Nat) (prev : Bool) : List Stmt :=
  [.assign .int [] (value prev) (pick W prev),
   .assign .int [] (dest prev) (.intToSigned 32
      (.add .int .nil (.ref .int [] (dest prev)) (.ref .int [] (value prev))))]

def code (W : Nat) (prev : Bool) : List Stmt :=
  [.assign .int [W] (input prev) (mask W prev),
   .assign .nat [W] (offsets prev) (.arange W),
   .assign .int [] (dest prev) (.full [] (.constInt 0)),
   .forRange (lane prev) 0 W 1 (body W prev)]

def segment (W : Nat) : List Stmt :=
  [.assign .int [] "input_row_start" (.full [] (.constInt 0)),
   .ifThen (.gt .nat .nil (.ref .nat [] "tgt_rank") (.constNat 0)) (code W Bool.true)] ++
    code W Bool.false

def before (d : Fin p.W) (prev : Bool) : Nat := if prev then d.val - 1 else d.val

def selected (p : Params) (s d : Fin p.W) (prev : Bool) (i : Fin p.W) :=
  if i.val = before d prev then p.sendOffset s i + p.count s i else 0

def bound (p : Params) (s d : Fin p.W) (prev : Bool) :=
  if prev then p.sendOffset s d else p.sendOffset s d + p.count s d

def partialSum (p : Params) (s d : Fin p.W) (prev : Bool) (j : Nat) :=
  if before d prev < j then bound p s d prev else 0

structure Live (p : Params) (s d : Fin p.W) (st : BlockState) : Prop where
  rank : st.regs .nat [] "tgt_rank" = some (Tile.scalar d.val)
  sums : st.regs .int [p.W] "input_splits_cumsum" = some (cumulative p s)

def left (p : Params) (s d : Fin p.W) (st : BlockState) :=
  st.regs .int [] "input_row_start" = some (Tile.scalar (p.sendOffset s d : Int))

structure Invariant (p : Params) (s d : Fin p.W) (prev : Bool) (j : Nat) (st : BlockState) : Prop
    extends Live p s d st where
  earlier : prev = Bool.false → left p s d st
  xs : st.regs .int [p.W] (input prev) = some (Tile.vec (fun i => (selected p s d prev i : Int)))
  idx : st.regs .nat [p.W] (offsets prev) = some (Tile.vec (fun i => i.val))
  acc : st.regs .int [] (dest prev) = some (Tile.scalar (partialSum p s d prev j : Int))

variable {d : Fin p.W} {prev : Bool}

theorem selected_bound (positive : prev = Bool.true → 0 < d.val)
    (j : Fin p.W) (hit : j.val = before d prev) :
    p.sendOffset s j + p.count s j = bound p s d prev := by
  cases prev
  · have eq : j = d := Fin.ext hit
    rw [eq]; rfl
  · have pos := positive rfl
    change j.val = d.val - 1 at hit
    change _ = p.sendOffset s d
    unfold Params.sendOffset
    rw [show d.val = j.val + 1 by omega, prefixSum_succ, dif_pos j.isLt]

theorem next_sum (positive : prev = Bool.true → 0 < d.val) (j : Fin p.W) :
    partialSum p s d prev j.val + selected p s d prev j =
      partialSum p s d prev (j.val + 1) := by
  unfold partialSum selected
  by_cases hit : j.val = before d prev
  · rw [if_pos hit, selected_bound positive j hit, if_neg (by omega), if_pos (by omega), Nat.zero_add]
  · rw [if_neg hit, Nat.add_zero]
    split_ifs <;> omega

theorem partial_fit (fit : p.totalSend s < 2^31) (j : Nat) :
    partialSum p s d prev j < 2^31 := by
  have := p.sendOffset_add_le_totalSend s d
  unfold partialSum bound
  split_ifs <;> omega

#axiomsClean selected_bound
/--
info: Trust assumptions used by selected_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions selected_bound

#axiomsClean next_sum
/--
info: Trust assumptions used by next_sum:
  none
-/
#guard_msgs in
#print_trust_assumptions next_sum

#axiomsClean partial_fit
/--
info: Trust assumptions used by partial_fit:
  none
-/
#guard_msgs in
#print_trust_assumptions partial_fit

end Select
end VeriTile.Bench.MoeAllToAllSingle2D.Sender
