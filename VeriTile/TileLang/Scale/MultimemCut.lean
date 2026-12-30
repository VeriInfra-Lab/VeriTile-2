import VeriTile.TileLang.Scale.ResolverProgram

/-! UNSIGNED (#2596). Additive TileScale cursor cut for `T.multimem_st` (`DL-98`), built on
`Scale.Mem.lowerMultimem`, leaving `Cursor.lean`, `CursorNested.lean`, `CursorLoop.lean`,
`ResolverProgram.lean`, `Mem.lean`, `Args.lean`, and every frozen definition untouched.

Scope and fail-closed boundaries (TileScale pin `71e71457`):
- **`T.multimem_ld_reduce` is refused fail-closed for every call** until floating-point reduction
  semantics land (`#1677`–`#1691`, zenan; owner lists 71/72). No exact-real floating-point
  reduction and no `int32` reduction are modeled here; Part C1 (`one_shot` `bf16` pilot upgrade)
  waits on FP.
- **`T.multimem_st(src, dst)`** (`tilelang/language/distributed/multimem.py:54-83`,
  `src/op/multimem.cc:35-43,228-244,250-304,311-341,429-434,475-477`) is modeled strictly as a
  typed bit-copy (zero arithmetic): each owned element of the `local.fragment` source buffer `src`
  is read via a plain load and broadcast via `Scale.Mem.lowerMultimem .st` as W1 plain per-replica
  stores to every peer replica `r ∈ 0 .. numRanks - 1` of the symmetric global slice `dst`.
- **Matching region rank (`src/op/multimem.cc:429-434`):**
  - Operand selection (`selectRegionPreservingRank`) retains one axis per subscript, turning each
    scalar `.point` index into an extent-1 axis rather than squeezing it away (matching TileScale
    `to_buffer_region` + `MultimemOp`, where `src_range.size() == src->shape.size()` and
    `dst_range.size() == dst->shape.size()`).
  - `multimemStPlan` checks `src.axes.length == dst.axes.length` across all pin-admissible dtypes
    (`.fp32`, `.fp16`, `.bf16`) and all agents (`.cta`, `.thread`), refusing rank-mismatched
    regions fail-closed with `rankMismatchRefusal` immediately after `isWholeZeroBased` and before
    per-axis extent, dtype, and packed 16-bit destination layout checks.
- **Source buffer restrictions (`src/op/multimem.cc:228-244,475-477`):**
  - `src` must reside in `local.fragment` of the issuing CTA (`Space.fragment c`); `.shared`,
    `.global`, `.local`, `.barrier`, `.tmem`, and foreign-CTA `.fragment` sources are refused
    fail-closed.
  - `src` must cover the whole declared `local.fragment` buffer starting at offset `0`
    (`src.base.offset = 0`, `src.base = baseView.base`, and `src.axes = baseView.axes`); partial
    or offset subslices (such as `acc4[2:4]` or `acc4[0:2]`) are refused fail-closed.
    Note: `isWholeZeroBased` is applied fail-closed across all pin-admissible dtypes (`.fp32`,
    `.fp16`, `.bf16`), whereas at pin `71e7145` the whole-buffer `ICHECK`
    (`src/op/multimem.cc:228-237`) is on the packed 16-bit path only.
  - For packed 16-bit dtypes (`.fp16`, `.bf16`), the last extent of `src.axes` must be even
    (`ax.extent % 2 = 0`, `src/op/multimem.cc:240-244`); odd last extents (including 2D shapes such
    as `[2, 3]` with even total count) are refused fail-closed.
- **Packed 16-bit multicast destination physical-buffer checks (`ValidatePacked16BitPhysicalBuffers`,
  `src/op/multimem.cc:250-304`):** applied ONLY to packed 16-bit dtypes (`.fp16`, `.bf16`), NOT to
  `.fp32` (which lowers through the generic `ParallelOp` path):
  - **Base-alignment premise (`src/op/multimem.cc:256-257`):** models the 4-byte base alignment
    premise (`RequireBufferBaseAlignment(local_buf, 4, ...)` and
    `RequireBufferBaseAlignment(mcast_buf, 4, ...)`) for the underlying local and multicast backing
    buffers, alongside even local start offset (`src.base.offset = 0` via `isWholeZeroBased`).
  - **Even multicast start offset (`src/op/multimem.cc:279-282`):** `dst.base.offset % 2 = 0`.
  - **Contiguous last dimension (`src/op/multimem.cc:292-296`):** the last axis of `dst.axes` has
    `ax.stride = 1`.
  - **Even stride on every varying leading dimension (`src/op/multimem.cc:297-302`):** every axis
    before the last in `dst.axes` with `ax.extent ≠ 1` has `ax.stride % 2 = 0`.
- **Pin-admissible dtypes only (`src/op/multimem.cc:35-43`, `DTypeToTag`):** `T.multimem_st`
  accepts only `.fp32`, `.fp16`, and `.bf16`. Every other dtype (including `.int`, `.real`,
  `.nat`, `.bool`, `.f8e4`, `.f8e5`) is refused fail-closed.
- **Thread ownership (`src/op/multimem.cc:311-341`):**
  - `.cta c` executes as a whole-CTA operation over all `0 .. n - 1` elements for `.fp32`, `.fp16`,
    and `.bf16`.
  - `.thread c g t` is admitted ONLY for packed 16-bit dtypes (`.fp16` and `.bf16`), requiring
    `SyncCut.threadsOf q.names = .ok B` and `t < B`, and assigning each 32-bit packed pair `i / 2`
    uniquely to owner thread `(i / 2) % B` (`threadElems B 2 n t`). `.thread` agents on `.fp32` are
    refused fail-closed because `.fp32` thread ownership requires inferred fragment layout.
  - **Fail-closed coverage gap (non-blocking):** threads with no owned pair (`threadElems = []`)
    are refused fail-closed (`"multimem_st thread has no owned element"`), whereas at pin
    `71e7145` (`src/op/multimem.cc:809`) those threads are predicated off as a no-op.
  - `.group` and `.rank` agents are refused fail-closed.
- **Ordering boundary:** every emitted group is a singleton (`tail = []`, satisfying `CASGroup`
  and `SoundLaunch.groups`), and every emitted access has `.plain` mode (W1: zero `SyncEdge`).

Per-call progress lives in three reserved cursor bindings whose names no Python identifier can
spell (`elemName`, `rankName`, `accName`), while the call remains at the head of `todo` until
its final owned element completes, at which point all three reserved bindings are cleared. -/

namespace VeriTile.TileLang.Scale.MultimemCut
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell TileDType)

/-! ## Fail-closed refusal message for `T.multimem_ld_reduce` -/

/-- Exact fail-closed refusal message returned for every `T.multimem_ld_reduce` cut until
floating-point reduction semantics land (`#1677`–`#1691`, zenan; owner lists 71/72). -/
def ldReduceRefusal : String :=
  "T.multimem_ld_reduce is refused until floating-point reduction semantics land (#1677-#1691, zenan; owner lists 71/72)"

/-- Exact fail-closed refusal message returned when `T.multimem_st` receives source and
destination regions of different rank (`src/op/multimem.cc:429-434`, TileScale pin `71e71457`). -/
def rankMismatchRefusal : String :=
  "multimem expects source and destination regions with matching rank"

/-! ## Reserved cursor state bindings -/

/-- Not a Python identifier, so no source name collides with it. Current owned-element index `j`. -/
def elemName : Name := .str .anonymous "#multimem_elem"

/-- Not a Python identifier. Current replica phase `q`. -/
def rankName : Name := .str .anonymous "#multimem_rank"

/-- Not a Python identifier. Loaded scalar value awaiting per-replica broadcast stores. -/
def accName : Name := .str .anonymous "#multimem_acc"

/-- Predicate recognizing the three reserved multimem progress bindings. -/
def reserved (n : Name) : Bool :=
  n == elemName || n == rankName || n == accName

/-- Drop all reserved multimem progress bindings from a cursor binding list. -/
def clear (names : List (Name × Expr.Scalar)) : List (Name × Expr.Scalar) :=
  names.filter fun x => !reserved x.1

/-- Record owned-element index `j`, replica phase `q`, and optional scalar `v` in front of `names`. -/
def bindState (j q : Nat) (v : Option Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    List (Name × Expr.Scalar) :=
  (elemName, .integer j) :: (rankName, .integer q) ::
    match v with
    | some w => (accName, w) :: names
    | none => names

/-- Read the current owned-element index `j` from cursor bindings (defaults to `0`). -/
def elemOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup elemName with
  | none => .ok 0
  | some (.integer j) =>
    if 0 ≤ j then .ok j.toNat else .error "negative multimem element index"
  | some _ => .error "multimem element index is not an integer"

/-- Read the current replica phase `q` from cursor bindings (defaults to `0`). -/
def rankOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup rankName with
  | none => .ok 0
  | some (.integer q) =>
    if 0 ≤ q then .ok q.toNat else .error "negative multimem rank phase"
  | some _ => .error "multimem rank phase is not an integer"

/-! ## Argument parsing, replica lowering, and typed bit-copy helpers -/

/-- Python-style argument lookup (positional at `index` or keyword `key`). -/
def arg? (args : List Argument) (key : Name) (index : Nat) : Option Value :=
  match args[index]? with
  | some (.pos v) => some v
  | _ => args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | _ => none

/-- Check whether `sp` is a `local.fragment` buffer owned by agent `a`'s CTA
(`src/op/multimem.cc:475-477`). Refuses `.shared`, `.global`, `.local`, `.barrier`, `.tmem`,
and foreign-CTA `.fragment` fail-closed. -/
def isLocalFragment (a : Agent) : Space → Bool
  | .fragment c => a.cta? == some c
  | _ => Bool.false

/-- Check whether `src` covers the whole declared buffer `baseView` starting at offset `0`
(`src/op/multimem.cc:228-244`). -/
def isWholeZeroBased (baseView src : Expr.Region) : Bool :=
  src.base.offset == 0 && src.base == baseView.base && src.axes == baseView.axes

/-- Select axes from `axs` according to `subs` while preserving one axis per subscript
(`src/op/multimem.cc:429-434`, TileScale pin `71e71457`): a scalar `.point i` subscript advances
the base offset by `i * ax.stride` and retains an extent-1 axis `⟨1, ax.stride⟩` instead of
squeezing the axis away. -/
def selectAxesPreservingRank :
    List Expr.Axis → List Expr.Subscript → Nat → Except String (Nat × List Expr.Axis)
  | [], [], off => .ok (off, [])
  | ax :: axs, sub :: subs, off => do
    match sub with
    | .point i =>
      unless 0 ≤ i && i < ax.extent do throw "element index outside region"
      let (off', rest) ← selectAxesPreservingRank axs subs (off + i.toNat * ax.stride)
      return (off', ⟨1, ax.stride⟩ :: rest)
    | .range low high =>
      let i := low.getD 0
      let j := high.getD (Int.ofNat ax.extent)
      unless 0 ≤ i && i ≤ j && j ≤ ax.extent do throw "slice outside region"
      let (off', rest) ← selectAxesPreservingRank axs subs (off + i.toNat * ax.stride)
      return (off', ⟨(j - i).toNat, ax.stride⟩ :: rest)
  | _, _, _ => .error "index rank differs from region rank"

/-- Rank-preserving region selection for `T.multimem_st` operands (`src/op/multimem.cc:429-434`).
Unlike `Expr.Region.select`, scalar `.point` subscripts retain an extent-1 axis so that every
admitted region keeps the full rank of its underlying buffer (`r.axes.length = v.axes.length`). -/
def selectRegionPreservingRank (v : Expr.Region) (subs : List Expr.Subscript) :
    Except String Expr.Region := do
  unless subs.length == v.axes.length do throw "index rank differs from region rank"
  let (off, axes) ← selectAxesPreservingRank v.axes subs v.base.offset
  return { v with base := { v.base with offset := off }, axes := axes }

/-- Check whether `r` is a packed 16-bit dtype (`.fp16` or `.bf16`). -/
def isPacked16 : TileDType → Bool
  | .fp16 | .bf16 => Bool.true
  | _ => Bool.false

/-- Check whether the innermost (last) extent of `r.axes` is even
(`src/op/multimem.cc:240-244`, packed 16-bit path). -/
def hasEvenLastExtent (r : Expr.Region) : Bool :=
  match r.axes.getLast? with
  | some ax => ax.extent % 2 == 0
  | none => Bool.false

/-- Check whether `r`'s flat start element offset is even
(`src/op/multimem.cc:279-282`, packed 16-bit multicast destination). -/
def hasEvenStartOffset (r : Expr.Region) : Bool :=
  r.base.offset % 2 == 0

/-- Check whether the innermost (last) axis of `r.axes` exists and is contiguous (`stride = 1`)
(`src/op/multimem.cc:292-296`, packed 16-bit multicast destination). -/
def hasContiguousLastDim (r : Expr.Region) : Bool :=
  match r.axes.getLast? with
  | some ax => ax.stride == 1
  | none => Bool.false

/-- Check whether every varying leading axis (every axis before the last with `extent ≠ 1`) has
an even physical stride (`src/op/multimem.cc:297-302`, packed 16-bit multicast destination). -/
def hasEvenVaryingLeadingStrides (r : Expr.Region) : Bool :=
  r.axes.dropLast.all fun ax => ax.extent == 1 || ax.stride % 2 == 0

/-- Validate packed 16-bit (`.fp16` / `.bf16`) multicast destination physical-buffer constraints
(`ValidatePacked16BitPhysicalBuffers`, `src/op/multimem.cc:250-304`): even start offset,
contiguous last dimension (`stride = 1`), and even stride on every varying leading dimension. -/
def checkPacked16Dst (dst : Expr.Region) : Except String Unit :=
  if !hasEvenStartOffset dst then
    .error "multimem_st packed 16-bit multicast destination requires an even start offset"
  else if !hasContiguousLastDim dst then
    .error "multimem_st packed 16-bit multicast destination requires contiguous last dimension (stride 1)"
  else if !hasEvenVaryingLeadingStrides dst then
    .error "multimem_st packed 16-bit multicast destination requires an even stride on every varying leading dimension"
  else
    .ok ()

/-- Apply `checkPacked16Dst` on packed 16-bit dtypes (`.fp16`, `.bf16`) and succeed trivially on
other dtypes (such as `.fp32`, which uses the generic `ParallelOp` path). -/
def checkPacked16DstFor (dtype : TileDType) (dst : Expr.Region) : Except String Unit :=
  if isPacked16 dtype then checkPacked16Dst dst else .ok ()

/-- Pin-admissible `T.multimem_st` dtypes (`src/op/multimem.cc:35-43`, `DTypeToTag`): strictly
`.fp32`, `.fp16`, and `.bf16`. Pure typed bit-copy; zero arithmetic. -/
def stSupported : TileDType → Bool
  | .fp32 | .fp16 | .bf16 => Bool.true
  | _ => Bool.false

/-- Check rank, per-axis shape, and dtype compatibility of `T.multimem_st` source and destination
regions (`src/op/multimem.cc:35-43,429-434,439-452`). Region rank is checked first so any
rank-mismatched call returns `rankMismatchRefusal` before shape or dtype checks. -/
def checkStCompat (src dst : Expr.Region) : Except String Unit :=
  if !(src.axes.length == dst.axes.length) then
    .error rankMismatchRefusal
  else if !(src.extents == dst.extents) then
    .error "multimem source and destination shapes differ"
  else if !(decide (src.dtype = dst.dtype) && src.int64 == dst.int64) then
    .error "multimem source and destination dtypes differ"
  else if !stSupported src.dtype then
    .error "unsupported multimem_st dtype (expected fp32, fp16, or bf16)"
  else
    .ok ()

/-- Physical replica addresses of a global cell `p` across all ranks `0 .. numRanks - 1`. -/
def replicaAddrs (p : Addr) (numRanks : Nat) : List Addr :=
  (List.range numRanks).map fun r => { p with space := .global r }

/-- Primitive arguments for one symmetric cell `p` across `numRanks` peers, matching
`ScaleArgs.multimemArgs`. -/
def primArgs (a : Agent) (p : Addr) (numRanks : Nat) : Primitive.Args :=
  { issuer := a
    cells := replicaAddrs p numRanks
    src := []
    dst := []
    word := p
    targetRank := a.rankOf }

/-- Extract the single W1 event from one replica lane returned by `Scale.Mem.lowerMultimem`. -/
def extractLaneEvent : List Event → Except String Event
  | [e] => .ok e
  | _ => .error "unexpected multimem lane shape"

/-- Lower one `T.multimem_st` cell operation through `Scale.Mem.lowerMultimem .st` and extract its
ordered per-replica W1 plain store events across `0 .. numRanks - 1`. -/
def lowerReplicaEvents (a : Agent) (p : Addr) (numRanks : Nat) :
    Except String (List Event) := do
  unless 0 < numRanks do throw "multimem needs a positive world size"
  match Mem.lowerMultimem .st (primArgs a p numRanks) with
  | some (.lanes lanes) => lanes.mapM extractLaneEvent
  | _ => throw "unexpected multimem row instance"

/-- Number of scalar elements packed into one 32-bit multimem vector unit at TileScale pin
`71e71457` (`src/op/multimem.cc:311-341`): `1` for `.fp32`, `2` for `.fp16` / `.bf16`
(`f16x2` / `bf16x2`). Returns `0` for unsupported dtypes. -/
def vecElems : TileDType → Nat
  | .fp32 => 1
  | .fp16 | .bf16 => 2
  | _ => 0

/-- Convert a scalar binding to a `MemCell` of pin-admissible dtype `dtype` (pure typed copy). -/
def storeCellOf (dtype : TileDType) (v : Expr.Scalar) : Except String MemCell :=
  if stSupported dtype then
    match PutCut.ofScalar v with
    | some c =>
      if c.1 == dtype then .ok c else .error "multimem_st stored value dtype mismatch"
    | none => .error "unsupported multimem_st stored value"
  else .error "unsupported multimem_st dtype (expected fp32, fp16, or bf16)"

/-- Convert a loaded cell for `T.multimem_st` to a scalar binding, checking its pin-admissible
dtype (pure typed copy). -/
def loadStoreCell (dtype : TileDType) (cell : MemCell) : Except String Expr.Scalar :=
  if stSupported dtype then
    if cell.1 == dtype then
      match PutCut.toScalar cell with
      | some v => .ok v
      | none => .error "unsupported multimem_st cell"
    else .error "multimem_st loaded cell dtype mismatch"
  else .error "unsupported multimem_st dtype (expected fp32, fp16, or bf16)"

/-! ## Thread ownership (`src/op/multimem.cc:311-341`) -/

/-- Unique owner thread id within a `B`-thread CTA for element `i` under 32-bit vector width `vec`:
vector unit `i / vec` belongs to thread `(i / vec) % B`. -/
def ownerThread (B vec i : Nat) : Nat :=
  (i / vec) % B

/-- Ordered list of element indices in `0 .. n - 1` owned by thread `t` in a `B`-thread CTA under
32-bit vector width `vec`. -/
def threadElems (B vec n t : Nat) : List Nat :=
  (List.range n).filter fun i => ownerThread B vec i == t

/-- Project an address list onto the ordered element indices in `idxs`. -/
def selectAddrs (addrs : List Addr) (idxs : List Nat) : List Addr :=
  idxs.filterMap fun i => addrs[i]?

/-- Select the element indices in `0 .. n - 1` owned by agent `a` for a `T.multimem_st` of `n`
elements with dtype `dtype`:
- `.cta _`: owns every element `0 .. n - 1` (whole-CTA model, for `.fp32`, `.fp16`, `.bf16`);
- `.thread _ _ t`: admitted ONLY for packed 16-bit dtypes (`.fp16`, `.bf16`), requiring
  `SyncCut.threadsOf names = .ok B` and `t < B`, and owning only `threadElems B 2 n t` (each
  32-bit packed pair has one owner `(i / 2) % B`; threads with no owned pair are refused
  fail-closed). `.thread` on `.fp32` is refused fail-closed because `.fp32` thread ownership
  requires inferred fragment layout;
- `.group _ _` / `.rank _`: refused fail-closed. -/
def ownedElems (names : List (Name × Expr.Scalar)) (a : Agent) (dtype : TileDType) (n : Nat) :
    Except String (List Nat) := do
  let vec := vecElems dtype
  unless 0 < vec && n % vec = 0 do
    throw "multimem_st element count must be a multiple of the 32-bit vector width"
  match a with
  | .cta _ =>
    if 0 < n then .ok (List.range n)
    else throw "multimem operand is empty"
  | .thread _ _ t =>
    match dtype with
    | .fp16 | .bf16 =>
      let B ← SyncCut.threadsOf names
      unless t < B do throw "multimem_st thread index out of block bounds"
      let idxs := threadElems B vec n t
      if idxs.isEmpty then throw "multimem_st thread has no owned element"
      else .ok idxs
    | .fp32 =>
      throw "multimem_st fp32 thread ownership requires inferred fragment layout"
    | _ =>
      throw "unsupported multimem_st dtype (expected fp32, fp16, or bf16)"
  | .group _ _ | .rank _ =>
    throw "multimem_st needs a CTA or thread agent"

/-! ## Lowered call plan and single-event stepper for `T.multimem_st` -/

/-- Validated per-call plan for `T.multimem_st(src, dst)`, restricted to the elements owned by the
issuing agent. -/
structure StPlan where
  srcAddrs : List Addr
  dstAddrs : List Addr
  dtype : TileDType
  numRanks : Nat

/-- One singleton event of `T.multimem_st` at owned-element index `j`, phase `q`:
- `q = 0`: plain load of local `P.srcAddrs[j]`;
- `1 ≤ q ≤ P.numRanks`: W1 plain store of the loaded value to replica `q - 1` of `P.dstAddrs[j]`,
  read directly off `Scale.Mem.lowerMultimem .st`. -/
def stepSt {α : Type} (a : Agent) (P : StPlan) (j q : Nat)
    (val : Option Expr.Scalar) (again : Nat → Nat → Option Expr.Scalar → α) (done : α) :
    Except String (Next (Except String α)) := do
  let some srcAddr := P.srcAddrs[j]? | throw "multimem_st element index out of bounds"
  let some dstAddr := P.dstAddrs[j]? | throw "multimem_st destination index out of bounds"
  let events ← lowerReplicaEvents a dstAddr P.numRanks
  if q = 0 then
    return .emitGroup ⟨a, .access .load srcAddr .plain, .noValue⟩ [] fun
      | [some cell] => do
        let v ← loadStoreCell P.dtype cell
        return again j 1 (some v)
      | _ => .error "expected a single multimem_st load result"
  else if q ≤ P.numRanks then
    let some ev := events[q - 1]? | throw "multimem_st replica index out of bounds"
    let some v := val | throw "missing multimem_st loaded value"
    let c ← storeCellOf P.dtype v
    return .emitGroup ⟨a, ev, .store c⟩ [] fun _ =>
      .ok (if q < P.numRanks then again j (q + 1) (some v)
           else if j + 1 < P.srcAddrs.length then again (j + 1) 0 none
           else done)
  else
    throw "multimem_st rank phase out of bounds"

/-! ## Core algebraic lemmas -/

theorem reserved_elemName : reserved elemName = Bool.true := by decide
theorem reserved_rankName : reserved rankName = Bool.true := by decide
theorem reserved_accName : reserved accName = Bool.true := by decide

theorem clear_clear (names : List (Name × Expr.Scalar)) : clear (clear names) = clear names := by
  simp [clear, List.filter_filter]

theorem clear_bindState (j q : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    clear (bindState j q v names) = clear names := by
  cases v <;>
    simp [bindState, clear, reserved_elemName, reserved_rankName, reserved_accName]

theorem elemOf_bindState (j q : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    elemOf (bindState j q v names) = .ok j := by
  simp [elemOf, bindState]

theorem rankOf_bindState (j q : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    rankOf (bindState j q v names) = .ok q := by
  have h : (rankName == elemName) = Bool.false := by decide
  simp [rankOf, bindState, List.lookup, h]

theorem lookup_acc_bindState (j q : Nat) (v : Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    (bindState j q (some v) names).lookup accName = some v := by
  have h1 : (accName == elemName) = Bool.false := by decide
  have h2 : (accName == rankName) = Bool.false := by decide
  simp [bindState, List.lookup, h1, h2]

theorem vecElems_pos_of_stSupported {d : TileDType} (h : stSupported d = Bool.true) :
    0 < vecElems d := by
  cases d <;> simp [stSupported] at h <;> simp [vecElems]

/-- `selectAxesPreservingRank` preserves the axis count on every successful selection. -/
theorem selectAxesPreservingRank_length {axs : List Expr.Axis} {subs : List Expr.Subscript}
    {off off' : Nat} {axes : List Expr.Axis}
    (h : selectAxesPreservingRank axs subs off = .ok (off', axes)) :
    axes.length = axs.length := by
  induction axs generalizing subs off off' axes with
  | nil =>
    cases subs with
    | nil => cases h; rfl
    | cons _ _ => cases h
  | cons ax axs ih =>
    cases subs with
    | nil => cases h
    | cons sub subs =>
      cases sub with
      | point i =>
        unfold selectAxesPreservingRank at h
        dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure, throw, throwThe,
          MonadExceptOf.throw] at h
        split at h; swap; · cases h
        cases hrec : selectAxesPreservingRank axs subs (off + i.toNat * ax.stride) with
        | error _ => simp [hrec] at h
        | ok p =>
          simp [hrec] at h
          obtain ⟨-, rfl⟩ := h
          simp [ih hrec]
      | range low high =>
        unfold selectAxesPreservingRank at h
        dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure, throw, throwThe,
          MonadExceptOf.throw] at h
        split at h; swap; · cases h
        cases hrec : selectAxesPreservingRank axs subs
            (off + (low.getD 0).toNat * ax.stride) with
        | error _ => simp [hrec] at h
        | ok p =>
          simp [hrec] at h
          obtain ⟨-, rfl⟩ := h
          simp [ih hrec]

/-- `selectRegionPreservingRank` preserves the underlying buffer's rank (`r.axes.length =
v.axes.length`) and matches the subscript count (`r.axes.length = subs.length`). -/
theorem selectRegionPreservingRank_rank {v r : Expr.Region} {subs : List Expr.Subscript}
    (h : selectRegionPreservingRank v subs = .ok r) :
    r.axes.length = v.axes.length ∧ r.axes.length = subs.length := by
  unfold selectRegionPreservingRank at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure, throw, throwThe,
    MonadExceptOf.throw] at h
  split at h; swap; · cases h
  rename_i hlen
  cases hrec : selectAxesPreservingRank v.axes subs v.base.offset with
  | error _ => simp [hrec] at h
  | ok p =>
    simp [hrec] at h
    subst h
    have hax := selectAxesPreservingRank_length hrec
    exact ⟨hax, by rw [hax]; exact (beq_iff_eq.mp hlen).symm⟩

/-- `checkStCompat` refuses any source and destination regions of different rank with exact
`rankMismatchRefusal` (`src/op/multimem.cc:429-434`). -/
theorem checkStCompat_rank_mismatch {src dst : Expr.Region}
    (hne : src.axes.length ≠ dst.axes.length) :
    checkStCompat src dst = .error rankMismatchRefusal := by
  have hbeq : (src.axes.length == dst.axes.length) = Bool.false := by
    cases h : (src.axes.length == dst.axes.length) with
    | «false» => rfl
    | «true» => exact absurd (beq_iff_eq.mp h) hne
  simp [checkStCompat, hbeq]

/-- Characterization of `checkStCompat` success. -/
theorem checkStCompat_ok_iff {src dst : Expr.Region} :
    checkStCompat src dst = .ok () ↔
      src.axes.length = dst.axes.length ∧
      src.extents = dst.extents ∧
      src.dtype = dst.dtype ∧
      src.int64 = dst.int64 ∧
      stSupported src.dtype = Bool.true := by
  unfold checkStCompat
  constructor
  · intro h
    cases hr : (src.axes.length == dst.axes.length) with
    | «false» => simp [hr] at h
    | «true» =>
      cases he : (src.extents == dst.extents) with
      | «false» => simp [hr, he] at h
      | «true» =>
        cases hd : (decide (src.dtype = dst.dtype) && src.int64 == dst.int64) with
        | «false» => simp [hr, he, hd] at h
        | «true» =>
          cases hs : stSupported src.dtype with
          | «false» => simp [hr, he, hd, hs] at h
          | «true» =>
            simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hr he hd
            exact ⟨hr, he, hd.1, hd.2, rfl⟩
  · rintro ⟨hr, he, hdt, hi64, hs⟩
    simp [hr, he, ← hdt, hi64, hs]

/-- Characterization of `checkPacked16Dst` success in terms of the three packed 16-bit multicast
destination invariants (`src/op/multimem.cc:250-304`). -/
theorem checkPacked16Dst_ok_iff {dst : Expr.Region} :
    checkPacked16Dst dst = .ok () ↔
      dst.base.offset % 2 = 0 ∧
      (∃ ax, dst.axes.getLast? = some ax ∧ ax.stride = 1) ∧
      (∀ ax ∈ dst.axes.dropLast, ax.extent = 1 ∨ ax.stride % 2 = 0) := by
  unfold checkPacked16Dst
  constructor
  · intro h
    cases hoff : hasEvenStartOffset dst with
    | «false» => simp [hoff] at h
    | «true» =>
      cases hlast : hasContiguousLastDim dst with
      | «false» => simp [hoff, hlast] at h
      | «true» =>
        cases hlead : hasEvenVaryingLeadingStrides dst with
        | «false» => simp [hoff, hlast, hlead] at h
        | «true» =>
          refine ⟨by simpa [hasEvenStartOffset] using hoff, ?_, ?_⟩
          · unfold hasContiguousLastDim at hlast
            cases hg : dst.axes.getLast? with
            | none => simp [hg] at hlast
            | some ax =>
              simp only [hg, beq_iff_eq] at hlast
              exact ⟨ax, rfl, hlast⟩
          · intro ax hax
            have hmem := (List.all_eq_true.mp hlead) ax hax
            simpa using hmem
  · rintro ⟨hoff, ⟨ax, hax, hstride⟩, hlead⟩
    have hoffB : hasEvenStartOffset dst = Bool.true := by simp [hasEvenStartOffset, hoff]
    have hlastB : hasContiguousLastDim dst = Bool.true := by
      simp [hasContiguousLastDim, hax, hstride]
    have hleadB : hasEvenVaryingLeadingStrides dst = Bool.true := by
      unfold hasEvenVaryingLeadingStrides
      rw [List.all_eq_true]
      intro a ha
      rcases hlead a ha with h | h <;> simp [h]
    simp [hoffB, hlastB, hleadB]

/-- `checkPacked16Dst` refuses any destination slice with an odd start element offset. -/
theorem checkPacked16Dst_odd_offset {dst : Expr.Region} (h : dst.base.offset % 2 ≠ 0) :
    checkPacked16Dst dst =
      .error "multimem_st packed 16-bit multicast destination requires an even start offset" := by
  have hoff : hasEvenStartOffset dst = Bool.false := by
    simp [hasEvenStartOffset, h]
  simp [checkPacked16Dst, hoff]

/-- `checkPacked16Dst` refuses any destination slice with an even start offset whose last dimension
is missing or non-contiguous (`stride ≠ 1`). -/
theorem checkPacked16Dst_noncontig_last {dst : Expr.Region} (hoff : dst.base.offset % 2 = 0)
    (hlast : hasContiguousLastDim dst = Bool.false) :
    checkPacked16Dst dst =
      .error "multimem_st packed 16-bit multicast destination requires contiguous last dimension (stride 1)" := by
  have hoffB : hasEvenStartOffset dst = Bool.true := by simp [hasEvenStartOffset, hoff]
  simp [checkPacked16Dst, hoffB, hlast]

/-- `checkPacked16Dst` refuses any destination slice with an even start offset and contiguous last
dimension when a varying leading dimension (`extent ≠ 1`) has an odd stride. -/
theorem checkPacked16Dst_odd_leading {dst : Expr.Region} (hoff : dst.base.offset % 2 = 0)
    (hlast : hasContiguousLastDim dst = Bool.true)
    (hlead : ∃ ax ∈ dst.axes.dropLast, ax.extent ≠ 1 ∧ ax.stride % 2 ≠ 0) :
    checkPacked16Dst dst =
      .error "multimem_st packed 16-bit multicast destination requires an even stride on every varying leading dimension" := by
  have hoffB : hasEvenStartOffset dst = Bool.true := by simp [hasEvenStartOffset, hoff]
  have hleadB : hasEvenVaryingLeadingStrides dst = Bool.false := by
    unfold hasEvenVaryingLeadingStrides
    obtain ⟨ax, hmem, hne, hodd⟩ := hlead
    cases hall : dst.axes.dropLast.all fun a => a.extent == 1 || a.stride % 2 == 0 with
    | «false» => rfl
    | «true» =>
      have := (List.all_eq_true.mp hall) ax hmem
      simp [hne, hodd] at this
  simp [checkPacked16Dst, hoffB, hlast, hleadB]

/-- **Pure typed bit-copy round-trip.** Loading any pin-admissible cell and converting back to a
`MemCell` reproduces the exact cell unchanged, with zero arithmetic. -/
theorem loadStoreCell_roundtrip {cell : MemCell} (h : stSupported cell.1 = Bool.true) :
    ∃ v, loadStoreCell cell.1 cell = .ok v ∧ storeCellOf cell.1 v = .ok cell := by
  obtain ⟨d, x⟩ := cell
  cases d <;> simp [stSupported] at h
  · exact ⟨.float .fp32 x, by simp [loadStoreCell, stSupported, PutCut.toScalar],
      by simp [storeCellOf, stSupported, PutCut.ofScalar]⟩
  · exact ⟨.float .fp16 x, by simp [loadStoreCell, stSupported, PutCut.toScalar],
      by simp [storeCellOf, stSupported, PutCut.ofScalar]⟩
  · exact ⟨.float .bf16 x, by simp [loadStoreCell, stSupported, PutCut.toScalar],
      by simp [storeCellOf, stSupported, PutCut.ofScalar]⟩

/-- Membership characterization for `threadElems`. -/
theorem threadElems_mem {B vec n t i : Nat} :
    i ∈ threadElems B vec n t ↔ i < n ∧ ownerThread B vec i = t := by
  simp [threadElems, List.mem_filter, List.mem_range]

/-- Every index returned by `threadElems` lies strictly below `n`. -/
theorem threadElems_lt {B vec n t i : Nat} (h : i ∈ threadElems B vec n t) : i < n :=
  (threadElems_mem.mp h).1

/-- **Disjoint thread ownership.** Distinct threads in a CTA never own the same element. -/
theorem threadElems_disjoint {B vec n t₁ t₂ i : Nat} (hne : t₁ ≠ t₂)
    (h₁ : i ∈ threadElems B vec n t₁) : i ∉ threadElems B vec n t₂ := by
  intro h₂
  rw [threadElems_mem] at h₁ h₂
  exact hne (h₁.2.symm.trans h₂.2)

/-- **Complete unique thread ownership.** For positive block size `B`, every element `i < n` has
exactly one owner thread `t < B`. -/
theorem threadElems_complete {B vec n i : Nat} (hB : 0 < B) (hi : i < n) :
    ∃! t, t < B ∧ i ∈ threadElems B vec n t := by
  refine ⟨ownerThread B vec i, ⟨Nat.mod_lt _ hB, threadElems_mem.mpr ⟨hi, rfl⟩⟩, ?_⟩
  rintro t ⟨_, ht⟩
  exact (threadElems_mem.mp ht).2.symm

/-- Length preservation for `selectAddrs` when every index is in bounds. -/
theorem selectAddrs_length {addrs : List Addr} {idxs : List Nat}
    (h : ∀ i ∈ idxs, i < addrs.length) :
    (selectAddrs addrs idxs).length = idxs.length := by
  induction idxs with
  | nil => rfl
  | cons i is ih =>
    have hi : i < addrs.length := h i (by simp)
    have his : ∀ k ∈ is, k < addrs.length := fun k hk => h k (by simp [hk])
    simp only [selectAddrs, List.filterMap_cons, List.getElem?_eq_getElem hi, List.length_cons]
    exact congrArg Nat.succ (ih his)

/-- Element-wise lookup for `selectAddrs` when every index is in bounds. -/
theorem selectAddrs_getElem? {addrs : List Addr} {idxs : List Nat}
    (h : ∀ i ∈ idxs, i < addrs.length) :
    ∀ j : Nat, (selectAddrs addrs idxs)[j]? = (idxs[j]?).bind fun i => addrs[i]? := by
  induction idxs with
  | nil => intro j; simp [selectAddrs]
  | cons i is ih =>
    have hi : i < addrs.length := h i (by simp)
    have his : ∀ k ∈ is, k < addrs.length := fun k hk => h k (by simp [hk])
    intro j
    cases j with
    | zero => simp [selectAddrs, List.getElem?_eq_getElem hi]
    | succ j =>
      simp only [selectAddrs, List.filterMap_cons, List.getElem?_eq_getElem hi,
        List.getElem?_cons_succ]
      exact ih his j

/-- Selecting `List.range addrs.length` returns `addrs` unchanged (whole-CTA case). -/
theorem selectAddrs_range (addrs : List Addr) :
    selectAddrs addrs (List.range addrs.length) = addrs := by
  apply List.ext_getElem?
  intro j
  rw [selectAddrs_getElem? (fun i hi => List.mem_range.mp hi)]
  by_cases hj : j < addrs.length
  · simp [List.getElem?_range hj]
  · have h1 : (List.range addrs.length)[j]? = none := List.getElem?_eq_none (by simp; omega)
    have h2 : addrs[j]? = none := List.getElem?_eq_none (by omega)
    simp [h1, h2]

private theorem mapM_extractLaneEvent_map {α : Type} (f : α → Event) (xs : List α) :
    (xs.map fun x => [f x]).mapM extractLaneEvent = .ok (xs.map f) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.mapM_cons, extractLaneEvent, bind, Except.bind, pure,
      Except.pure]
    rw [ih]

/-- For `0 < numRanks`, `lowerReplicaEvents` produces the exact W1 plain stores for every rank
`0 .. numRanks - 1`. -/
theorem lowerReplicaEvents_st (a : Agent) (p : Addr) {numRanks : Nat}
    (hpos : 0 < numRanks) :
    lowerReplicaEvents a p numRanks =
      .ok ((List.range numRanks).map fun r => .access .store { p with space := .global r } .plain) := by
  unfold lowerReplicaEvents
  simp only [hpos, ↓reduceIte, Mem.lowerMultimem_st_eq, primArgs, replicaAddrs,
    List.map_map, Function.comp_def]
  exact mapM_extractLaneEvent_map (fun r => Event.access .store { p with space := .global r } .plain)
    (List.range numRanks)

/-- `stepSt` at phase `0` emits the plain load of local `srcAddr`. -/
theorem stepSt_load {α : Type} {a : Agent} {P : StPlan} {j : Nat}
    {srcAddr dstAddr : Addr} {val : Option Expr.Scalar}
    {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    (hsrc : P.srcAddrs[j]? = some srcAddr) (hdst : P.dstAddrs[j]? = some dstAddr)
    (hpos : 0 < P.numRanks) :
    stepSt a P j 0 val again done =
      .ok (.emitGroup ⟨a, .access .load srcAddr .plain, .noValue⟩ [] fun
        | [some cell] => do
          let v ← loadStoreCell P.dtype cell
          return again j 1 (some v)
        | _ => .error "expected a single multimem_st load result") := by
  simp only [stepSt, hsrc, hdst, lowerReplicaEvents_st a dstAddr hpos,
    bind, Except.bind, pure, Except.pure, ↓reduceIte]

/-- `stepSt` at phase `r + 1` (`r < P.numRanks`) emits the W1 plain store of `c` to replica `r`. -/
theorem stepSt_store {α : Type} {a : Agent} {P : StPlan} {j r : Nat}
    {srcAddr dstAddr : Addr} {v : Expr.Scalar} {c : MemCell}
    {again : Nat → Nat → Option Expr.Scalar → α} {done : α}
    (hsrc : P.srcAddrs[j]? = some srcAddr) (hdst : P.dstAddrs[j]? = some dstAddr)
    (hr : r < P.numRanks) (hc : storeCellOf P.dtype v = .ok c) :
    stepSt a P j (r + 1) (some v) again done =
      .ok (.emitGroup ⟨a, .access .store { dstAddr with space := .global r } .plain, .store c⟩ []
        fun _ => .ok (if r + 1 < P.numRanks then again j (r + 2) (some v)
                      else if j + 1 < P.srcAddrs.length then again (j + 1) 0 none
                      else done)) := by
  have hpos : 0 < P.numRanks := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
  have hle : r + 1 ≤ P.numRanks := hr
  have hget : ((List.range P.numRanks).map fun k =>
      Event.access .store { dstAddr with space := .global k } .plain)[r]? =
      some (.access .store { dstAddr with space := .global r } .plain) := by
    simp [List.getElem?_range hr]
  simp only [stepSt, hsrc, hdst, lowerReplicaEvents_st a dstAddr hpos,
    bind, Except.bind, pure, Except.pure, Nat.add_one_ne_zero, ↓reduceIte, hle,
    Nat.add_sub_cancel, hget, hc]

end VeriTile.TileLang.Scale.MultimemCut

/-! ## Cursor cut resolvers and `ResolverProgram` instantiations -/

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- Evaluate a whole-buffer (`buf`) or indexed/sliced (`buf[lo:hi, ...]`) multimem source operand
from lexical cursor bindings only, returning both the underlying declared buffer view and the
rank-preserving selected region (`src/op/multimem.cc:429-434`). -/
noncomputable def evalMultimemSrc (q : Cursor) : Value → Except String (Expr.Region × Expr.Region)
  | .ident n =>
    match q.names.lookup n with
    | some (.region r) => .ok (r, r)
    | _ => .error s!"unknown multimem buffer {n}"
  | .index n cs => do
    unless (Params.indicesNames cs).isEmpty do
      throw "multimem operand indices must be lexical"
    let some (.region view) := q.names.lookup n
      | throw s!"unknown multimem buffer {n}"
    let sel ← MultimemCut.selectRegionPreservingRank view
      (← Expr.subscripts (q.frame (.single default)) cs)
    return (view, sel)
  | _ => .error "expected a buffer or slice multimem operand"

/-- Evaluate a whole-buffer (`buf`) or indexed/sliced (`buf[lo:hi, ...]`) multimem operand from
lexical cursor bindings only (no `DistState` read), preserving buffer rank across scalar `.point`
subscripts (`src/op/multimem.cc:429-434`). -/
noncomputable def evalMultimemRegion (q : Cursor) : Value → Except String Expr.Region
  | .ident n =>
    match q.names.lookup n with
    | some (.region r) => .ok r
    | _ => .error s!"unknown multimem buffer {n}"
  | .index n cs => do
    unless (Params.indicesNames cs).isEmpty do
      throw "multimem operand indices must be lexical"
    let some (.region view) := q.names.lookup n
      | throw s!"unknown multimem buffer {n}"
    MultimemCut.selectRegionPreservingRank view
      (← Expr.subscripts (q.frame (.single default)) cs)
  | _ => .error "expected a buffer or slice multimem operand"

/-- Validate and plan `T.multimem_st(src, dst)` from lexical cursor bindings only, enforcing
`local.fragment` whole-buffer zero-offset source, matching source/destination region rank
(`src/op/multimem.cc:429-434`, checked before per-axis extents, dtype, and packed 16-bit
destination layout), even last extent and packed 16-bit multicast destination layout
(`ValidatePacked16BitPhysicalBuffers`) for `.fp16` / `.bf16`, pin-admissible dtypes (`.fp32`,
`.fp16`, `.bf16`), and single-owner element assignment (with `.thread` restricted to packed
`.fp16` / `.bf16`). -/
noncomputable def multimemStPlan (q : Cursor) (a : Agent) (args : List Argument) :
    Except String MultimemCut.StPlan := do
  match a with
  | .cta _ | .thread _ _ _ => pure ()
  | .group _ _ | .rank _ => throw "multimem_st needs a CTA or thread agent"
  unless TileSignature.binds ⟨[`src, `dst], 2, 2⟩ args do
    throw "invalid multimem_st arguments"
  let some srcExpr := MultimemCut.arg? args `src 0 | throw "missing multimem_st source"
  let some dstExpr := MultimemCut.arg? args `dst 1 | throw "missing multimem_st destination"
  let numRanks ← MemCut.ranksOf q.names
  unless a.rankOf < numRanks do throw "multimem actor rank outside world size"
  let (srcBase, src) ← q.evalMultimemSrc srcExpr
  let dst ← q.evalMultimemRegion dstExpr
  unless MultimemCut.isLocalFragment a src.base.space do
    throw "multimem_st source must be a local.fragment buffer"
  unless dst.base.space == .global a.rankOf do
    throw "multimem_st destination must be a global buffer on the local rank"
  unless MultimemCut.isWholeZeroBased srcBase src do
    throw "multimem_st source must cover the whole fragment buffer starting at offset 0"
  let _ ← MultimemCut.checkStCompat src dst
  let allSrc := src.addrs
  let allDst := dst.addrs
  unless !allSrc.isEmpty do throw "multimem operand is empty"
  unless !MultimemCut.isPacked16 src.dtype || MultimemCut.hasEvenLastExtent src do
    throw "multimem_st packed 16-bit source requires an even last extent"
  let _ ← MultimemCut.checkPacked16DstFor src.dtype dst
  let idxs ← MultimemCut.ownedElems q.names a src.dtype allSrc.length
  return ⟨MultimemCut.selectAddrs allSrc idxs, MultimemCut.selectAddrs allDst idxs,
    src.dtype, numRanks⟩

/-- Keep `s` at the head of `todo` with updated multimem progress bindings `(j, qRank, v)`. -/
def multimemNext (q : Cursor) (s : Statement) (j qRank : Nat) (v : Option Expr.Scalar) : Cursor :=
  { q with
    names := MultimemCut.bindState j qRank v (MultimemCut.clear q.names)
    todo := s :: q.todo }

/-- Clear all reserved multimem progress bindings and resume the statements after the call. -/
def multimemDone (q : Cursor) : Cursor :=
  { q with names := MultimemCut.clear q.names }

/-- UNSIGNED (#2596). `T.multimem_ld_reduce` is refused fail-closed for every call until
floating-point reduction semantics land (`#1677`–`#1691`, zenan; owner lists 71/72). -/
def resolveMultimemLdReduce (_q : Cursor) (_s : Statement) (_a : Agent)
    (_args : List Argument) : Except String (Next (Except String Cursor)) :=
  .error MultimemCut.ldReduceRefusal

/-- UNSIGNED (#2596). Resolve one singleton event of `T.multimem_st` from cursor `q`. -/
noncomputable def resolveMultimemSt (q : Cursor) (s : Statement) (a : Agent)
    (args : List Argument) : Except String (Next (Except String Cursor)) := do
  let P ← q.multimemDone.multimemStPlan a args
  let j ← MultimemCut.elemOf q.names
  let qRank ← MultimemCut.rankOf q.names
  MultimemCut.stepSt a P j qRank (q.names.lookup MultimemCut.accName)
    (q.multimemNext s) q.multimemDone

/-- UNSIGNED (#2596). Additive cut resolver extending untouched `Cursor.resolveCut` with
`T.multimem_st` and fail-closed refusal of `T.multimem_ld_reduce`. Every other site delegates
identically to `Cursor.resolveCut`. -/
noncomputable def resolveCutWithMultimem (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.multimem_ld_reduce args => q.resolveMultimemLdReduce s a args
  | .invoke `T.multimem_st args => q.resolveMultimemSt s a args
  | _ => q.resolveCut s a layout

/-- On every non-multimem statement, `resolveCutWithMultimem` agrees with `Cursor.resolveCut`. -/
theorem resolveCutWithMultimem_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hLd : ∀ args, s ≠ .invoke `T.multimem_ld_reduce args)
    (hSt : ∀ args, s ≠ .invoke `T.multimem_st args) :
    q.resolveCutWithMultimem s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.multimem_ld_reduce
    · exact absurd (by subst h1; rfl) (hLd args)
    · by_cases h2 : fn = `T.multimem_st
      · exact absurd (by subst h2; rfl) (hSt args)
      · unfold resolveCutWithMultimem; simp
  | _ => rfl

/-! ### `Cursor` `Multimem` instantiations (via `ResolverProgram`) -/

noncomputable abbrev cutAfterWithMultimem (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :=
  p.cutAfterWith Cursor.resolveCutWithMultimem ctx layout f

noncomputable abbrev checkedEffectWithMultimem (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  p.checkedEffectWith Cursor.resolveCutWithMultimem ctx layout lib

noncomputable abbrev programWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithMultimem ctx layout lib

end VeriTile.TileLang.Scale.Cursor

namespace VeriTile.TileLang.Scale.Nested
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-! ### `Nested` `Multimem` instantiations (via `ResolverProgram`) -/

noncomputable abbrev walkWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  walkWith Cursor.resolveCutWithMultimem ctx layout p lib

noncomputable abbrev programWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithMultimem ctx layout lib

noncomputable abbrev threadLaunchWithMultimem (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :=
  threadLaunchWith Cursor.resolveCutWithMultimem env σ threads body signals floats lib

noncomputable abbrev threadLaunchAtWithMultimem (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :=
  threadLaunchAtWith Cursor.resolveCutWithMultimem plan env σ threads body signals floats

end VeriTile.TileLang.Scale.Nested

namespace VeriTile.TileLang.Scale.Unroll
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-! ### `Unroll` `Multimem` instantiations (via `ResolverProgram`) -/

noncomputable abbrev cutInWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :=
  cutInWith Cursor.resolveCutWithMultimem ctx layout p f

noncomputable abbrev walkWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  walkWith Cursor.resolveCutWithMultimem ctx layout p lib

noncomputable abbrev programWithMultimem (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithMultimem ctx layout lib

noncomputable abbrev threadLaunchWithMultimem (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) :=
  threadLaunchWith Cursor.resolveCutWithMultimem env σ threads body signals floats

noncomputable abbrev threadLaunchLibWithMultimem (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :=
  threadLaunchLibWith Cursor.resolveCutWithMultimem env σ threads body signals floats lib

end VeriTile.TileLang.Scale.Unroll
