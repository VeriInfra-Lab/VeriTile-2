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

/-- #2804. Per-site temporary name for hoisted `T.st` values: index `0` keeps `valueName`
(`#st_value`) for single-site compatibility, and subsequent sites get `#st_value_1`,
`#st_value_2`, ... so stores of different dtypes (`int32`, `int64`, `float32`, `bool`) never
share a scalar binding across the kernel body (clearing K25 `DD:388` `scalar assignment changes
its dtype`). -/
def valueNameAt (k : Nat) : Name :=
  if k = 0 then valueName else .str .anonymous s!"#st_value_{k}"

theorem valueNameAt_zero : valueNameAt 0 = valueName := rfl

theorem valueNameAt_lexical (k : Nat) :
    (Params.valueNames (.ident (valueNameAt k))).isEmpty = Bool.true := by
  unfold valueNameAt; split <;> rfl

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

/-- Bind each memory-reading `T.st` value at the top level of a statement list to a fresh
per-site temporary `valueNameAt k`, threading the site counter `k` forward. -/
def hoistStoresAt : Nat → List Statement → Nat × List Statement
  | k, [] => (k, [])
  | k, s@(.invoke `T.st args) :: ss =>
    match valueOf args with
    | some v =>
      if (Params.valueNames v).isEmpty then
        let r := hoistStoresAt k ss
        (r.1, s :: r.2)
      else
        let n := valueNameAt k
        let r := hoistStoresAt (k + 1) ss
        (r.1, .assign (.variable n) v :: .invoke `T.st (setValue (.ident n) args) :: r.2)
    | none =>
      let r := hoistStoresAt k ss
      (r.1, s :: r.2)
  | k, s :: ss =>
    let r := hoistStoresAt k ss
    (r.1, s :: r.2)

/-- Bind a memory-reading `T.st` value to a fresh per-site temporary (`#st_value`,
`#st_value_1`, ...) just before each store, at the top level of a statement list. The store then
reads only the lexical binding. -/
def hoistStores (ss : List Statement) : List Statement :=
  (hoistStoresAt 0 ss).2

mutual
/-- Recursively hoist memory-reading `T.st` values across `branch`, `loop`, and `whileLoop`
arms (matching `Arm.stmt`), threading one site counter `k` through the whole body so no two
hoisted stores share a temporary binding. -/
def hoistStoresDeepS (k : Nat) : Statement → Nat × List Statement
  | .branch c y n =>
    let (k1, y') := hoistStoresDeepL k y
    let (k2, n') := hoistStoresDeepL k1 n
    (k2, [.branch c y' n'])
  | .loop bs it args body =>
    let (k1, body') := hoistStoresDeepL k body
    (k1, [.loop bs it args body'])
  | .whileLoop c body =>
    let (k1, body') := hoistStoresDeepL k body
    (k1, [.whileLoop c body'])
  | .invoke n args =>
    if n = `T.st then
      match valueOf args with
      | some v =>
        if (Params.valueNames v).isEmpty then (k, [.invoke n args])
        else
          let tmp := valueNameAt k
          (k + 1, [.assign (.variable tmp) v, .invoke n (setValue (.ident tmp) args)])
      | none => (k, [.invoke n args])
    else (k, [.invoke n args])
  | s => (k, [s])

def hoistStoresDeepL (k : Nat) : List Statement → Nat × List Statement
  | [] => (k, [])
  | s :: ss =>
    let (k1, s') := hoistStoresDeepS k s
    let (k2, ss') := hoistStoresDeepL k1 ss
    (k2, s' ++ ss')
end

/-- UNSIGNED (#2804). Hoist every memory-reading `T.st` value at every depth (`branch`, `loop`,
`whileLoop`) using a distinct per-site temporary (`valueNameAt 0`, `valueNameAt 1`, ...). -/
def hoistStoresDeep (ss : List Statement) : List Statement :=
  (hoistStoresDeepL 0 ss).2

end VeriTile.TileLang.Scale.MemCut
