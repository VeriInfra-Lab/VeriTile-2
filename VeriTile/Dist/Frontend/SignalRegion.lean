import VeriTile.Dist.State

/-! Counting views at the signed-storage boundary (#897).
The actual allocation determines the interpretation. There is no second counter map. -/
namespace VeriTile.Dist.Frontend.SignalRegion
open VeriTile.Triton (MemCell)

/-- NVSHMEM reads its argument as uint64 even when backed by torch.int64.
Typed flags compare signed values at the width of their allocation. -/
inductive Reading where
  | nvshmem (signedStorage : Bool)
  | int32
  | int64
  deriving DecidableEq, Repr

def Reading.limit : Reading → Nat
  | .nvshmem _ => 2^64
  | .int32 => 2^31
  | .int64 => 2^63

/-- Read a source allocation or a signed store payload before admitting it into S4.
The storage tag is checked even when the value would be numerically representable. -/
def Reading.fromStorage (r : Reading) (context : String) (v : MemCell) : Except String Nat := do
  match r with
  | .nvshmem true =>
    let some i := v.readAs .int | throw (context ++ ": expected an int64 cell")
    let bits := BitVec.ofInt 64 i
    unless bits.toInt == i do throw (context ++ ": stored value outside int64 range")
    return bits.toNat
  | .nvshmem false =>
    let some n := v.readAs .nat | throw (context ++ ": expected a uint64 cell")
    unless n < 2^64 do throw (context ++ ": stored value outside uint64 range")
    return n
  | .int32 | .int64 =>
    let some i := v.readAs .int | throw (context ++ ": expected a signed flag cell")
    unless 0 ≤ i && i.toNat < r.limit do throw (context ++ ": signed flag outside counting range")
    return i.toNat

/-- A projected word, shared by ld/st, CAS and waits, has the tag S4 actually inspects. -/
def Reading.install (r : Reading) (context : String) (s : DistState) (p : Addr) :
    Except String DistState := do
  return s.putCell p (.of .nat (← r.fromStorage context (s.cell p)))

def Reading.readCount (r : Reading) (context : String) (v : MemCell) : Except String Nat := do
  let some n := v.readAs .nat | throw (context ++ ": expected a projected counting word")
  unless n < r.limit do throw (context ++ ": projected word outside counting range")
  return n

/-- Typed loads and stores use the source tag on the source side of the projection. -/
def Reading.toStorage (r : Reading) (context : String) (cell : MemCell) : Except String MemCell := do
  let n ← r.readCount context cell
  return match r with
    | .nvshmem true => .of .int (BitVec.ofNat 64 n).toInt
    | .nvshmem false => .of .nat n
    | .int32 | .int64 => .of .int (Int.ofNat n)

/-- The pinned NVSHMEM binding casts its scalar API operand to uint64,
including a representable signed source operand. -/
def nvOperand (i : Int) : Option (BitVec 64) := do
  guard (-(2^63) ≤ i && i < 2^64)
  return BitVec.ofInt 64 i

/-- A typed word operation needs the input range common to the signed source and
its counting view. The abstract S2 call table can also be evaluated without a
physical allocation; the checked execution rejects unregistered word events. -/
def typedOperand (layout : Addr → Option Reading) (p : Addr) (n : Nat) : Option Nat := do
  let some r := layout p | return n
  match r with
  | .nvshmem _ => none
  | .int32 | .int64 => guard (n < r.limit); return n

end VeriTile.Dist.Frontend.SignalRegion
