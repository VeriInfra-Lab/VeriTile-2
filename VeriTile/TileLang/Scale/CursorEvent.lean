import VeriTile.TileLang.Scale.Mem
import VeriTile.Dist.Exec

/-! UNSIGNED (#2637). S3 cuts shared by the TileScale cursor and address
lowering (#2595). Each continuation consumes the one result supplied by Fire.
No memory snapshot is an argument of either event constructor. -/
namespace VeriTile.TileLang.Scale.CursorEvent
open VeriTile.Dist
open VeriTile.Triton (MemCell)

private def result {α : Type} (k : MemCell → Except String α) :
    List (Option MemCell) → Except String α
  | [some cell] => k cell
  | _ => .error "expected a single event result"

/-- E-TS5: the uint32 word is represented by a natural. Outside that domain
the update leaves the cell intact and the continuation rejects the result. -/
def addWord (delta : BitVec 32) (old : MemCell) : MemCell :=
  match old.readAs .nat with
  | some n => if n < 2^32 then .of .nat ((BitVec.ofNat 32 n + delta).toNat) else old
  | none => old

/-- `T.atom_add` returns the value read by this very update. The pinned
primitive table selects the mode and rejects unsupported scope/order pairs. -/
def atomAdd {α : Type} (a : Agent) (p : Addr) (scope sem : String) (delta : BitVec 32)
    (k : BitVec 32 → Except String α) : Option (Next (Except String α)) := do
  let some (.lanes [[.access .update dst mode]]) := Mem.lower .tileScale71e7145 .atomAdd scope sem
      { issuer := a, cells := [p], src := [], dst := [], word := p } | none
  return .emitGroup ⟨a, .access .update dst mode, .update (addWord delta)⟩ [] (result fun old => do
    let some n := old.readAs .nat | throw "expected a uint32 atom_add result"
    unless n < 2^32 do throw "atom_add result outside uint32"
    k (BitVec.ofNat 32 n))

/-- One guard read by the waiting agent. The guard function receives the
load result, including its actual tag. The call site supplies its read mode. -/
def signalGuard {α : Type} (a : Agent) (p : Addr) (mode : Dist.Mode)
    (test : MemCell → Except String Bool) (k : Bool → Except String α) :
    Next (Except String α) :=
  .emitGroup ⟨a, .access .load p mode, .noValue⟩ [] (result fun old => test old >>= k)

theorem atomAdd_fires {P : Type} (l : Launch P) (s : Machine) (a : Agent) (p : Addr)
    (mode : Dist.Mode) (delta : BitVec 32) :
    Fire l s ⟨a, .access .update p mode, .update (addWord delta)⟩
      (l.cells.put s.mem p (addWord delta (s.mem.cell p))) s.pending (some (s.mem.cell p)) :=
  .update ..

theorem signalGuard_fires {P : Type} (l : Launch P) (s : Machine) (a : Agent) (p : Addr)
    (mode : Dist.Mode) :
    Fire l s ⟨a, .access .load p mode, .noValue⟩ s.mem s.pending (some (s.mem.cell p)) :=
  .load ..

end VeriTile.TileLang.Scale.CursorEvent
