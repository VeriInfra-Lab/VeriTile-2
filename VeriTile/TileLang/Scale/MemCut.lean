import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.DSL.Expr

/-! UNSIGNED (#2804 F1). Launch facts, peer addresses and cell values for the
`T.ld`/`T.st` cut arms of the TileScale cursor (`Cursor.resolveCut`).

As for the barrier cut (`SyncCut`), the facts live in the cursor's bindings under
names that no Python identifier can spell:

- `ranksName`: the world size, needed only for a peer operand (`dst_pe`/`src_pe`).
- `deepEPName`: `True` selects the `Mem.Source.deepEPIntranode9ba8a605` reading of
  the scope and order strings (the version-1 intranode port), and otherwise
  `tileScale71e7145` applies. `Scale.Mem` states that the tag is the caller's
  obligation, so the launch declares it.

A peer address keeps the region and offset and moves to `.global pe`. Whether
the region is on the symmetric heap is not checked here: an event on a
non-symmetric peer cell is not `AccessibleAt`, so it cannot fire (`FireGroup`).
`peer_eq_resolvePeAddr` (in `MemCutMeta`) states agreement with
`Scale.resolvePeAddr` on symmetric regions.

The arms admit int32 cells only (DL-111). A stored value must not read memory,
because cut resolution sees no memory. `hoistStores` binds such a value to a
fresh name in the segment before the store. -/

namespace VeriTile.TileLang.Scale.MemCut
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell)

/-- Not a Python identifier. -/
def ranksName : Name := .str .anonymous "#num_ranks"

/-- Not a Python identifier. -/
def deepEPName : Name := .str .anonymous "#deepep_intranode_9ba8a605"

/-- Not a Python identifier. The hoisted value of a `T.st`. -/
def valueName : Name := .str .anonymous "#st_value"

def declareRanks (n : Nat) : Statement := .assign (.variable ranksName) (.integer n)

def declareDeepEP : Statement := .assign (.variable deepEPName) (.boolean Bool.true)

def ranksOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup ranksName with
  | some (.integer n) => if 0 < n then .ok n.toNat else .error "peer access needs a positive world size"
  | _ => .error "peer access needs the world size"

def sourceOf (names : List (Name × Expr.Scalar)) : Mem.Source :=
  match names.lookup deepEPName with
  | some (.boolean Bool.true) => .deepEPIntranode9ba8a605
  | _ => .tileScale71e7145

/-- The TileScale optional PE operand: `none` or `-1` is a local access, which must
be on the agent's rank or in its CTA; `0 ≤ k < numRanks` is the peer cell. -/
def peer (a : Agent) (names : List (Name × Expr.Scalar)) (p : Addr) : Option Int → Except String Addr
  | none | some (-1) =>
    let ok := match p.space with
      | .global r => r == a.rankOf
      | s => s.cta? == a.cta?
    if ok then .ok p else .error "local address is not accessible to this agent"
  | some k => do
    if k < 0 then throw "invalid negative peer rank"
    let n ← ranksOf names
    unless k.toNat < n do throw "peer rank outside world size"
    unless p.space == .global a.rankOf do throw "peer mapping requires a global address on the local rank"
    return {p with space := .global k.toNat}

/-- One-cell arguments, as `ScaleArgs.memArgs` builds them. -/
def args (a : Agent) (p : Addr) : Primitive.Args :=
  { issuer := a, cells := [p], src := [], dst := [], word := p,
    targetRank := match p.space with | .global r => r | _ => a.rankOf }

/-- An int32 cell value, in the cell's own representation. -/
def storeCell (v : Expr.Scalar) : Except String MemCell :=
  match v with
  | .integer i =>
    if -2^31 ≤ i ∧ i < 2^31 then .ok (.of .int i) else .error "st value outside int32"
  | _ => .error "expected an int32 st value"

/-- A source literal for an int32 result, read by `Expr.eval` without overflow. -/
def literal (i : Int) : Value :=
  if 0 ≤ i then .integer i.toNat else .binary .sub (.neg (.integer (-i - 1).toNat)) (.integer 1)

/-- #2804 F1c. The counting-view cell of a declared int32 signal word: the word's 32
two's-complement bits as a natural, the form in which waits, guards and `atom_add` read a
word (`Machine.count?` reads `.nat`). On `0 ≤ i < 2^31` it is the existing conversion
`SignalRegion.Reading.int32.fromStorage` (`signalCell_fromStorage`). A negative word such as
DeepEP's `-value - 1` is carried as `2^32 + i`, so `wait_ne(w, 0)` sees a nonzero word. -/
def signalCell (v : Expr.Scalar) : Except String MemCell :=
  match v with
  | .integer i =>
    if -2^31 ≤ i ∧ i < 2^31 then .ok (.of .nat (BitVec.ofInt 32 i).toNat) else .error "st value outside int32"
  | _ => .error "expected an int32 st value"

/-- An int32 load result. An `.int` cell is the value itself. A `.nat` cell is a word in its
counting view (written by a signal store, a wait-side bump or `atom_add`), read back as the
signed int32 of its 32 bits (#2804 F1c); on `n < 2^31` this is `Reading.int32.toStorage`. -/
def loadValue (cell : MemCell) : Except String Value :=
  match cell.readAs .int, cell.readAs .nat with
  | some i, _ => if -2^31 ≤ i ∧ i < 2^31 then .ok (literal i) else .error "ld result outside int32"
  | none, some n => if n < 2^32 then .ok (literal (BitVec.ofNat 32 n).toInt) else .error "ld result outside int32"
  | none, none => .error "expected an int32 ld result"

/-- #2804 F1c (F1 review). `na` is an L1 allocation hint with no ordering effect; only a
literal boolean is accepted, as for `nc`. -/
def naLiteral (na : Option Value) : Bool :=
  match na with
  | none | some (.boolean _) => Bool.true
  | _ => Bool.false

private def setValue (v : Value) : List Argument → List Argument
  | [] => []
  | [.pos _] => [.pos v]
  | .pos x :: .pos _ :: rest => .pos x :: .pos v :: rest
  | x :: rest => match x with
    | .keyword `value _ => .keyword `value v :: rest
    | x => x :: setValue v rest

private def valueOf : List Argument → Option Value
  | .pos _ :: .pos v :: _ => some v
  | args => args.findSome? fun | .keyword `value v => some v | _ => none

/-- Bind a memory-reading `T.st` value to `valueName` just before the store, at the
top level of a statement list. The store then reads only the lexical binding.
shortcut: top level only; nested stores are refused by `localPrefix` (F7) anyway. -/
def hoistStores : List Statement → List Statement
  | [] => []
  | s@(.invoke `T.st args) :: ss =>
    match valueOf args with
    | some v => if (Params.valueNames v).isEmpty then s :: hoistStores ss
        else .assign (.variable valueName) v :: .invoke `T.st (setValue (.ident valueName) args) ::
          hoistStores ss
    | none => s :: hoistStores ss
  | s :: ss => s :: hoistStores ss

end VeriTile.TileLang.Scale.MemCut
