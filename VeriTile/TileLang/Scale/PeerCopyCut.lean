import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.PutCutMeta
import VeriTile.TileLang.Scale.PutBlockCut
import VeriTile.Dist.Event.Access
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Additive peer `T.copy` (`src_pe` / `dst_pe`) cut arm and named W6 unscoped
refusal for `T.atomic_add`, plus `ResolverProgram` instantiations (`Cursor.programWithPeerCopy`,
`Nested.programWithPeerCopy`, `Nested.threadLaunchWithPeerCopy`,
`Nested.threadLaunchAtWithPeerCopy`, `Unroll.programWithPeerCopy`,
`Unroll.threadLaunchWithPeerCopy`, `Unroll.threadLaunchLibWithPeerCopy`), leaving every frozen
definition and existing `VeriTile/` module untouched.

Both peer `T.copy` (with `src_pe` or `dst_pe` keyword) and statement-form `T.atomic_add` are
already recognized by frozen `Cursor.site`, so `Cursor.resolveCutWithPeerCopy` plugs directly into
`ResolverProgram` with no new site classifier.

- **Peer `T.copy` (W1, `Rows.TileScale.«copy»`, E-TS3)**: at TileScale pin `71e7145`, `Copy::Lower`
  (`src/cuda/op/copy.cc:983,1023-1027`) invokes `LowerRemoteSIMTCopy`
  (`src/cuda/op/copy.cc:406-450`) only when `has_remote_pe = IsRemotePE(src_pe) || IsRemotePE(dst_pe)`
  (otherwise it lowers through `LowerNormal` — inferred parallel-loop layout, `cp.async`, TMA, or
  LDSM — and never emits `cp_block`). `LowerRemoteSIMTCopy` lowers to `tl::cp_block<N>(dst, src)`
  → `tl::threadgroup_cp<N>` (`src/tl_templates/cuda/distributed/copy.h:75-147`). With
  `c = PutVec.chunk dtype int64` (`16 / sizeof(dtype)` elements per 16-byte `int4` chunk), chunk
  `j < N / c` belongs to linear thread `t < B` iff `j % B = t`, where `B` is the block size
  (`SyncCut.threadsOf q.names`).
  - *16-byte base-alignment premise*: the offset check `offset % c = 0` matches `threadgroup_cp`'s
    `(uintptr_t)dst % 16 == 0` test (`copy.h:83`) under the premise that every local or
    symmetric-heap remapped buffer base is 16-byte aligned (otherwise a misaligned base takes the
    8/4/2/1-byte paths with a different chunk size).
  - *`int4` granularity note*: one 16-byte `int4` load/store in `threadgroup_cp` is modeled as `c`
    element loads/stores by the same owning thread; the per-thread owner sets match, so race
    verdicts are unchanged.
  Admits exact 2 positional operands `(src, dst)` plus keyword arguments strictly from
  `{`src_pe, `dst_pe}` with no duplicates and at least one present, **exactly one** remote PE
  (`IsRemotePE`, `src/op/distributed_utils.h:21-26`: every PE other than omitted or literal `-1`),
  contiguous source and destination regions (`copy.cc:414-417`), whole-chunk element count
  (`n % c = 0`), and 16-byte-aligned start offsets on both `src` and `dst`. Refuses any extra hint
  or TMA keyword (`use_tma`, `disable_tma`, `coalesced_width`, `eviction_policy`, `annotations`),
  wrong arity, non-thread agents, out-of-range threads, threads owning no chunk, memory-dependent
  indices or PE expressions, non-literal `-1` PEs, two remote PEs, no remote PE (omitted or literal
  `-1` on both sides, which lowers through `LowerNormal` rather than `LowerRemoteSIMTCopy`),
  out-of-range or negative PEs, remote non-global buffers, remote copies touching shared memory
  (`copy.cc:238-254`, E-TS4, where TMA-capable targets may lower to TMA), non-global sides on remote
  copies, non-contiguous regions, non-whole-chunk sizes, unaligned start offsets, empty regions,
  mismatched shapes or dtypes, unsupported cell dtypes, and overlapping source/destination address
  lists. Emits one plain load and one plain store per cell owned by thread `t` (16-byte `int4`
  chunks `j % B = t`, `cp_block` / `threadgroup_cp`) via `Rows.TileScale.«copy»` (singleton
  `tail = []` satisfying `CASGroup`, `.plain` mode, zero `SyncEdge`), carrying raw typed cells
  through `PutCut.toScalar`/`PutCut.ofScalar` with fail-closed dtype verification on load and store
  (zero new floating-point rounding semantics).
- **`T.atomic_add` (W6, `Rows.TileScale.«atomic_add»`, E-TS11)**: `Rows.TileScale.«atomic_add»`
  instantiates to `.unscopedAtomic x.cells` with no scope stated; `Cursor.resolveCutWithPeerCopy`
  refuses both statement (`.invoke `T.atomic_add _`) and assignment
  (`.assign _ (.call `T.atomic_add _)`) forms fail-closed with a named diagnostic directing callers
  to scoped `T.atom_add` (under `ResolverProgram` / frozen `Cursor.site`, the assignment form also
  fails closed in the local segment because `Expr.eval` refuses `.call `T.atomic_add _`). -/

namespace VeriTile.TileLang.Scale.PeerCopyCut
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell TileCarrier TileDType)

/-! ## Reserved Cursor Progress Bindings -/

/-- Not a Python identifier, and distinct from `PutCut` progress names. -/
def stepName : Name := .str .anonymous "#peercopy_step"

/-- Not a Python identifier, and distinct from `PutCut` progress names. -/
def valueName : Name := .str .anonymous "#peercopy_val"

def reserved (n : Name) : Bool := n == stepName || n == valueName

/-- Strip the two reserved peer-copy progress bindings from `names`. -/
def clear (names : List (Name × Expr.Scalar)) : List (Name × Expr.Scalar) :=
  names.filter fun x => !reserved x.1

/-- Record that peer-copy event `k` is next, together with an optional pending loaded scalar `v`. -/
def bindState (k : Nat) (v : Option Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    List (Name × Expr.Scalar) :=
  (stepName, .integer k) :: match v with
    | some v => (valueName, v) :: names
    | none => names

/-- Read the peer-copy event index `k` (missing binding defaults to `0`). -/
def stepOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup stepName with
  | none => .ok 0
  | some (.integer k) => if 0 ≤ k then .ok k.toNat else .error "negative peer copy step"
  | some _ => .error "peer copy step is not an integer"

theorem reserved_stepName : reserved stepName = Bool.true := by decide

theorem reserved_valueName : reserved valueName = Bool.true := by decide

theorem clear_clear (names : List (Name × Expr.Scalar)) : clear (clear names) = clear names := by
  simp [clear, List.filter_filter]

theorem clear_bindState (k : Nat) (v : Option Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    clear (bindState k v names) = clear names := by
  cases v <;> simp [bindState, clear, reserved_stepName, reserved_valueName]

theorem stepOf_bindState (k : Nat) (v : Option Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    stepOf (bindState k v names) = .ok k := by
  simp [stepOf, bindState]

theorem lookup_value_bindState (k : Nat) (v : Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    (bindState k (some v) names).lookup valueName = some v := by
  have : (valueName == stepName) = Bool.false := by decide
  simp [bindState, List.lookup, this]

/-! ## Block-Level 16-Byte Chunk Ownership (`cp_block` / `threadgroup_cp`) -/

/-- The thread of a `B`-thread block that copies element `i` of an `n`-element `cp_block`
whose 16-byte chunks hold `c` elements (shared with `PutBlockCut.owner`). -/
abbrev owner (B c n i : Nat) : Nat := PutBlockCut.owner B c n i

/-- The elements thread `t` copies, in increasing order (shared with `PutBlockCut.elems`). -/
abbrev elems (B c n t : Nat) : List Nat := PutBlockCut.elems B c n t

/-- Every element has an owner within `0 .. B - 1`. -/
theorem owner_lt {B c n i : Nat} (hB : 0 < B) : owner B c n i < B :=
  PutBlockCut.owner_lt hB

/-- Element `i < n` is owned by thread `t` iff `owner B c n i = t`. -/
theorem mem_elems {B c n t i : Nat} : i ∈ elems B c n t ↔ i < n ∧ owner B c n i = t :=
  PutBlockCut.mem_elems

/-- For a whole-chunk copy (`n % c = 0`), every element `i < n` belongs to thread `(i / c) % B`. -/
theorem owner_of_dvd {B c n i : Nat} (hdvd : n % c = 0) (hi : i < n) :
    owner B c n i = i / c % B := by
  have hmul : n / c * c = n := by
    have h := Nat.div_add_mod n c
    rw [hdvd, Nat.add_zero, Nat.mul_comm] at h
    exact h
  simp [owner, PutBlockCut.owner, hmul, hi]

/-- Whole-chunk membership: when `n % c = 0`, thread `t` owns `i` iff `i < n` and `(i / c) % B = t`. -/
theorem mem_elems_of_dvd {B c n t i : Nat} (hdvd : n % c = 0) :
    i ∈ elems B c n t ↔ i < n ∧ i / c % B = t := by
  rw [mem_elems]
  constructor
  · rintro ⟨hi, ho⟩
    exact ⟨hi, by rwa [owner_of_dvd hdvd hi] at ho⟩
  · rintro ⟨hi, ho⟩
    exact ⟨hi, by rwa [owner_of_dvd hdvd hi]⟩

/-- Distinct threads own disjoint sets of elements. -/
theorem elems_disjoint {B c n t₁ t₂ i : Nat} (hne : t₁ ≠ t₂)
    (h₁ : i ∈ elems B c n t₁) : i ∉ elems B c n t₂ := by
  intro h₂
  rw [mem_elems] at h₁ h₂
  exact hne (h₁.2.symm.trans h₂.2)

/-- Every element `i < n` belongs to a unique thread `t < B` in a non-empty block. -/
theorem elems_complete {B c n i : Nat} (hB : 0 < B) (hi : i < n) :
    ∃! t, t < B ∧ i ∈ elems B c n t := by
  refine ⟨owner B c n i, ⟨owner_lt hB, mem_elems.mpr ⟨hi, rfl⟩⟩, ?_⟩
  rintro t ⟨-, ht⟩
  exact (mem_elems.mp ht).2.symm

/-- Every element in `elems B c n t` is below `n`. -/
theorem elems_lt {B c n t i : Nat} (hi : i ∈ elems B c n t) : i < n :=
  (mem_elems.mp hi).1

/-- Any nonzero thread `t` at or above the whole-chunk count `n / c` owns no element. -/
theorem elems_empty_of_ge_chunks {B c n t : Nat} (ht : 0 < t) (hle : n / c ≤ t) :
    elems B c n t = [] := by
  rw [List.eq_nil_iff_forall_not_mem]
  intro i hi
  obtain ⟨-, ho⟩ := mem_elems.mp hi
  unfold owner PutBlockCut.owner at ho
  split at ho
  · rename_i hlt
    have hc : 0 < c := by
      cases c with
      | zero => simp at hlt
      | succ _ => exact Nat.succ_pos _
    have hdiv : i / c < n / c := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hmod : i / c % B ≤ i / c := Nat.mod_le _ _
    omega
  · omega

/-- Each thread's element list has no duplicates. -/
theorem elems_nodup (B c n t : Nat) : (elems B c n t).Nodup :=
  List.nodup_range.filter _

/-- Each thread's elements are strictly increasing. -/
theorem elems_pairwise_lt (B c n t : Nat) : (elems B c n t).Pairwise (· < ·) :=
  List.pairwise_lt_range.filter _

/-- Every dtype admitted by `PutVec.chunk` is supported by `PutCut`. -/
theorem supported_of_chunk {d : TileDType} {b : Bool} {c : Nat}
    (h : PutVec.chunk d b = some c) : PutCut.supported d = Bool.true := by
  cases d <;> cases b <;> simp [PutVec.chunk, PutCut.supported] at h ⊢

/-! ## Site Predicates, Argument Parsing, Contiguity, and Operands -/

/-- Whether an argument list of `T.copy` carries a `src_pe` or `dst_pe` keyword (matching
`Cursor.site`). -/
def isPeerCopyArgs (args : List Argument) : Bool :=
  args.any fun
    | .keyword n _ => n == `src_pe || n == `dst_pe
    | _ => Bool.false

/-- Whether a statement is a peer `T.copy` call (with `src_pe` or `dst_pe`). -/
def isPeerCopy : Statement → Bool
  | .invoke `T.copy args => isPeerCopyArgs args
  | _ => Bool.false

/-- Whether a statement is an unscoped `T.atomic_add` call (statement or assignment form). -/
def isAtomicAdd : Statement → Bool
  | .invoke `T.atomic_add _ => Bool.true
  | .assign _ (.call `T.atomic_add _) => Bool.true
  | _ => Bool.false

/-- Statements handled differently by `Cursor.resolveCutWithPeerCopy` than by `Cursor.resolveCut`. -/
def isPeerCopyOrAtomicAdd (s : Statement) : Bool :=
  isPeerCopy s || isAtomicAdd s

/-- Named fail-closed diagnostic for unscoped `T.atomic_add` (W6, `Rows.TileScale.«atomic_add»`). -/
def atomicAddRefusal : String :=
  "T.atomic_add is unscoped (W6, Rows.TileScale.atomic_add); use scoped T.atom_add"

/-- Named fail-closed diagnostic for peer-keyword `T.copy` with no remote PE (`Copy::Lower` at
`src/cuda/op/copy.cc:983,1023-1027` takes `LowerNormal`, not `LowerRemoteSIMTCopy`). -/
def noRemotePeRefusal : String :=
  "peer T.copy with no remote PE lowers through LowerNormal (not modeled)"

/-- Parsed peer `T.copy` call operands. -/
structure ParsedArgs where
  src : Value
  dst : Value
  srcPe : Option Value
  dstPe : Option Value

/-- Parse trailing keyword arguments of peer `T.copy`: strictly drawn from `{`src_pe, `dst_pe}`,
with no duplicates and at least one present. -/
def parseKeywords : List Argument → Option Value → Option Value →
    Except String (Option Value × Option Value)
  | [], srcPe, dstPe =>
    if srcPe.isSome || dstPe.isSome then .ok (srcPe, dstPe)
    else .error "peer copy requires src_pe or dst_pe"
  | .pos _ :: _, _, _ => .error "peer copy takes exactly two positional operands"
  | .keyword `src_pe v :: rest, none, dstPe => parseKeywords rest (some v) dstPe
  | .keyword `src_pe _ :: _, some _, _ => .error "duplicate peer copy src_pe keyword"
  | .keyword `dst_pe v :: rest, srcPe, none => parseKeywords rest srcPe (some v)
  | .keyword `dst_pe _ :: _, _, some _ => .error "duplicate peer copy dst_pe keyword"
  | .keyword _ _ :: _, _, _ => .error "unsupported peer copy keyword"

/-- Parse exact 2 positional operands `(src, dst)` and strict `{`src_pe, `dst_pe}` keywords. -/
def parseArgs : List Argument → Except String ParsedArgs
  | .pos src :: .pos dst :: rest => do
    let (srcPe, dstPe) ← parseKeywords rest none none
    return ⟨src, dst, srcPe, dstPe⟩
  | _ => .error "peer copy takes exactly two positional operands"

/-- Resolve a peer-copy buffer operand (whole buffer `.ident n` or indexed slice `.index n cs`)
lexically in a memory-erased frame, refusing memory-dependent index expressions fail-closed. -/
noncomputable def operand (f : Expr.Frame) : Value → Except String Expr.Region
  | .ident n =>
    match f.names.lookup n with
    | some (.region view) => .ok view
    | _ => .error "unbound peer copy buffer"
  | .index n cs => do
    unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do
      throw "expected scalar peer copy indices"
    let some (.region view) := f.names.lookup n | throw "unbound peer copy buffer"
    view.select (← Expr.subscripts f cs)
  | _ => .error "expected a peer copy buffer or slice"

/-- Whether an evaluated PE argument names a remote PE (`IsRemotePE`,
`src/op/distributed_utils.h:21-26`): true for every PE except omitted (`none`) or `-1`. -/
def isRemotePe : Option Int → Bool
  | none | some (-1) => Bool.false
  | some _ => Bool.true

/-- Whether an address space is CTA shared memory. -/
def isSharedSpace : Space → Bool
  | .shared _ => Bool.true
  | _ => Bool.false

/-- Whether an address space is global memory. -/
def isGlobalSpace : Space → Bool
  | .global _ => Bool.true
  | _ => Bool.false

/-- Contiguity check (`src/cuda/op/copy.cc:414-417`): `r.addrs` is a contiguous stride-1 address
range starting at `r.base`, rejecting strided 2D sub-tiles such as `m[0:2, 0:2]` of a 4×4 buffer
while accepting contiguous 1D slices and full-row contiguous 2D slices. -/
def isContiguous (r : Expr.Region) : Bool :=
  r.addrs == (List.range r.addrs.length).map (fun i => { r.base with offset := r.base.offset + i })

theorem isContiguous_iff {r : Expr.Region} :
    isContiguous r = Bool.true ↔
      r.addrs = (List.range r.addrs.length).map (fun i => { r.base with offset := r.base.offset + i }) := by
  simp [isContiguous]

/-- Pairwise disjointness check between remapped source and destination address lists. -/
def disjoint (src dst : List Addr) : Bool :=
  src.all fun p => !dst.contains p

/-- `disjoint src dst = Bool.true` iff no source address appears in the destination address list. -/
theorem disjoint_iff {src dst : List Addr} :
    disjoint src dst = Bool.true ↔ ∀ x ∈ src, x ∉ dst := by
  simp [disjoint, List.all_eq_true, List.contains_eq_mem]

/-! ## Copy Plan and Single-Event Stepper -/

/-- A validated peer `T.copy` plan: contiguous, 16-byte-aligned, whole-chunk remapped source and
destination address lists of equal positive length, pairwise disjoint, with shared supported dtype
and 16-byte chunk length `chunk = 16 / sizeof(dtype)`. -/
structure Plan where
  srcAddrs : List Addr
  dstAddrs : List Addr
  dtype : TileDType
  int64 : Bool
  chunk : Nat

/-- The one-pair arguments of signed W1 row `Rows.TileScale.«copy»` for `(srcAddr, dstAddr)`. -/
def rowArgs (a : Agent) (srcAddr dstAddr : Addr) : Primitive.Args :=
  { MemCut.args a dstAddr with src := [srcAddr], dst := [dstAddr] }

/-- Continuation of a peer-copy load: verify that the returned cell has dtype `expected` and carry
it through `PutCut.toScalar` without introducing any rounding semantics. -/
def loadResult {α : Type} (expected : TileDType) (again : Option Expr.Scalar → α) :
    List (Option MemCell) → Except String α
  | [some c] =>
    if c.1 == expected then
      match PutCut.toScalar c with
      | some v => .ok (again (some v))
      | none => .error "unsupported peer copy cell"
    else .error "peer copy loaded cell dtype mismatch"
  | _ => .error "expected a single peer copy load result"

/-- Event `k` of a thread whose owned elements in `P` are `es : List Nat`: the plain load of
`P.srcAddrs[es[k / 2]]` (even `k`) or the plain store of the loaded cell to `P.dstAddrs[es[k / 2]]`
(odd `k`), driven directly off the signed W1 row `Rows.TileScale.«copy»`. After a store, `again`
advances to `k + 1` if more owned elements remain, or `done` resumes after the final element. A
thread with no owned element (`es = []`) fails closed with `"peer copy thread has no element"`. -/
def step {α : Type} (a : Agent) (P : Plan) (es : List Nat) (k : Nat) (value : Option Expr.Scalar)
    (again : Nat → Option Expr.Scalar → α) (done : α) :
    Except String (Next (Except String α)) := do
  let j := k / 2
  let some i := es[j]? | throw "peer copy thread has no element"
  let some srcAddr := P.srcAddrs[i]? | throw "peer copy step out of bounds"
  let some dstAddr := P.dstAddrs[i]? | throw "peer copy step out of bounds"
  let some (.lanes [[ld, st]]) :=
      Primitive.Rows.TileScale.«copy».instantiate (rowArgs a srcAddr dstAddr)
    | throw "unexpected peer copy row instance"
  if k % 2 = 0 then
    return .emitGroup ⟨a, ld, .noValue⟩ [] (loadResult P.dtype (again (k + 1)))
  else
    let some v := value | throw "missing peer copy value"
    let some c := PutCut.ofScalar v | throw "unsupported peer copy value"
    unless c.1 == P.dtype do throw "peer copy stored cell dtype mismatch"
    return .emitGroup ⟨a, st, .store c⟩ [] fun _ =>
      .ok (if j + 1 < es.length then again (k + 1) none else done)

/-! ## Row and Stepper Metatheorems -/

/-- Signed row `Rows.TileScale.«copy»` instantiates one `(srcAddr, dstAddr)` pair to a single lane
of plain load followed by plain store. -/
theorem row_args (a : Agent) (srcAddr dstAddr : Addr) :
    Primitive.Rows.TileScale.«copy».instantiate (rowArgs a srcAddr dstAddr) =
      some (.lanes [[.access .load srcAddr .plain, .access .store dstAddr .plain]]) :=
  rfl

/-- Signed row `Rows.TileScale.«atomic_add»` instantiates to `.unscopedAtomic x.cells` for every
`Primitive.Args` (W6, E-TS11: atomic, no scope stated, zero `Event` or `SyncEdge`). -/
theorem atomic_add_row_unscoped (x : Primitive.Args) :
    Primitive.Rows.TileScale.«atomic_add».instantiate x = some (.unscopedAtomic x.cells) :=
  rfl

/-- An empty owned-element list is always refused fail-closed by `PeerCopyCut.step`. -/
theorem step_nil {α : Type} (a : Agent) (P : Plan) (k : Nat) (value : Option Expr.Scalar)
    (again : Nat → Option Expr.Scalar → α) (done : α) :
    step a P [] k value again done = .error "peer copy thread has no element" := rfl

/-- Even event `2 * j`: plain load of `P.srcAddrs[i]` for `es[j]? = some i`, with fail-closed
dtype-checking continuation. -/
theorem step_load {α : Type} {a : Agent} {P : Plan} {es : List Nat} {j i : Nat}
    {srcAddr dstAddr : Addr} {value : Option Expr.Scalar}
    {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : es[j]? = some i)
    (hs : P.srcAddrs[i]? = some srcAddr) (hd : P.dstAddrs[i]? = some dstAddr) :
    step a P es (2 * j) value again done =
      .ok (.emitGroup ⟨a, .access .load srcAddr .plain, .noValue⟩ []
        (loadResult P.dtype (again (2 * j + 1)))) := by
  have h2 : 2 * j / 2 = j := by omega
  simp [step, h2, hi, hs, hd, row_args]; rfl

/-- Odd event `2 * j + 1`: plain store of the loaded cell `c` (of dtype `P.dtype`) to
`P.dstAddrs[i]` for `es[j]? = some i`, advancing to `2 * j + 2` if `j + 1 < es.length` or
resuming `done`. -/
theorem step_store {α : Type} {a : Agent} {P : Plan} {es : List Nat} {j i : Nat}
    {srcAddr dstAddr : Addr} {v : Expr.Scalar} {c : MemCell}
    {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : es[j]? = some i)
    (hs : P.srcAddrs[i]? = some srcAddr) (hd : P.dstAddrs[i]? = some dstAddr)
    (hc : PutCut.ofScalar v = some c) (hdt : c.1 = P.dtype) :
    step a P es (2 * j + 1) (some v) again done =
      .ok (.emitGroup ⟨a, .access .store dstAddr .plain, .store c⟩ []
        fun _ => .ok (if j + 1 < es.length then again (2 * j + 2) none else done)) := by
  have h2 : (2 * j + 1) / 2 = j := by omega
  have h3 : (2 * j + 1) % 2 = 1 := by omega
  simp [step, h2, h3, hi, hs, hd, row_args, hc, hdt]; rfl

/-- Case inversion for a successful `PeerCopyCut.step`. -/
theorem step_cases {α : Type} {a : Agent} {P : Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : step a P es k value again done = .ok n) :
    ∃ i srcAddr dstAddr, es[k / 2]? = some i ∧ P.srcAddrs[i]? = some srcAddr ∧
      P.dstAddrs[i]? = some dstAddr ∧
      ((k % 2 = 0 ∧ n = .emitGroup ⟨a, .access .load srcAddr .plain, .noValue⟩ []
          (loadResult P.dtype (again (k + 1)))) ∨
       (k % 2 = 1 ∧ ∃ v c, value = some v ∧ PutCut.ofScalar v = some c ∧ c.1 = P.dtype ∧
          n = .emitGroup ⟨a, .access .store dstAddr .plain, .store c⟩ []
            fun _ => .ok (if k / 2 + 1 < es.length then again (k + 1) none else done))) := by
  unfold step at h
  cases hi : es[k / 2]? with
  | none => simp [hi] at h
  | some i =>
    cases hs : P.srcAddrs[i]? with
    | none => simp [hi, hs] at h
    | some srcAddr =>
      cases hd : P.dstAddrs[i]? with
      | none => simp [hi, hs, hd] at h
      | some dstAddr =>
        refine ⟨i, srcAddr, dstAddr, rfl, hs, hd, ?_⟩
        by_cases hk : k % 2 = 0
        · simp [hi, hs, hd, hk, row_args] at h
          exact .inl ⟨hk, by cases h; rfl⟩
        · refine .inr ⟨by omega, ?_⟩
          cases hv : value with
          | none => simp [hi, hs, hd, hk, hv, row_args] at h
          | some v =>
            cases hc : PutCut.ofScalar v with
            | none => simp [hi, hs, hd, hk, hv, hc, row_args] at h
            | some c =>
              by_cases hdt : c.1 = P.dtype
              · simp [hi, hs, hd, hk, hv, hc, hdt, row_args] at h
                exact ⟨v, c, rfl, hc, hdt, by cases h; rfl⟩
              · have hbeq : (c.1 == P.dtype) = Bool.false := beq_false_of_ne hdt
                simp [hi, hs, hd, hk, hv, hc, hbeq, row_args, throw, throwThe,
                  MonadExceptOf.throw] at h

private theorem plain_load_no_syncEdge (reach : ShmemReach) (p q : Addr) (a : Agent)
    (x : Agent × Event) :
    ¬ SyncEdge reach p (a, .access .load q .plain) x ∧
    ¬ SyncEdge reach p x (a, .access .load q .plain) := by
  constructor
  · intro ⟨_, _, _, hr, _, _⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
  · exact not_syncEdge_of_plain (c := .word q) (.inr (by simp [Event.acquireOf?, AccessKind.reads]))

private theorem plain_store_no_syncEdge (reach : ShmemReach) (p q : Addr) (a : Agent)
    (x : Agent × Event) :
    ¬ SyncEdge reach p (a, .access .store q .plain) x ∧
    ¬ SyncEdge reach p x (a, .access .store q .plain) := by
  constructor
  · exact not_syncEdge_of_plain (c := .word q) (.inl (by simp [Event.releaseOf?, AccessKind.writes]))
  · intro ⟨_, _, _, _, ha, _⟩
    simp [Event.acquireOf?, AccessKind.reads] at ha

/-- **W1 No-SyncEdge.** Every event emitted by `PeerCopyCut.step` is a singleton emission
(`ms = []`, hence satisfying `CASGroup`) issued by `a` in `.plain` mode, and can never be the
source or target of any `SyncEdge`. -/
theorem step_no_syncEdge {α : Type} {a a' : Agent} {P : Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String α}
    (h : step a P es k value again done = .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ CASGroup ⟨a', e, d⟩ ms ∧ a' = a ∧
      (∃ ak p, e = .access ak p .plain) ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  obtain ⟨_, srcAddr, dstAddr, -, -, -, ⟨-, heq⟩ | ⟨-, _, _, -, -, -, heq⟩⟩ := step_cases h
  · cases heq
    exact ⟨rfl, .inl rfl, rfl, ⟨.load, srcAddr, rfl⟩,
      fun reach p x => plain_load_no_syncEdge reach p srcAddr a x⟩
  · cases heq
    exact ⟨rfl, .inl rfl, rfl, ⟨.store, dstAddr, rfl⟩,
      fun reach p x => plain_store_no_syncEdge reach p dstAddr a x⟩

end VeriTile.TileLang.Scale.PeerCopyCut

/-! ## `Cursor` Peer-Copy Plan, Resolver, and Wrappers -/

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell TileDType)

/-- Whether a `src_pe`/`dst_pe` keyword argument is syntactically omitted (`none`) or literal
`-1` (`some (.neg (.integer 1))`). -/
def isLiteralLocalPe : Option Value → Bool
  | none | some (.neg (.integer 1)) => Bool.true
  | _ => Bool.false

/-- Evaluate an optional `src_pe`/`dst_pe` keyword lexically, refusing a non-literal `-1` (matching
`IsRemotePE` in `src/op/distributed_utils.h:21-26`). -/
private noncomputable def peerCopyPeArg (q : Cursor) (peerArg : Option Value) :
    Except String (Option Int) := do
  let pe ← q.peArg peerArg
  if pe == some (-1) && !isLiteralLocalPe peerArg then throw "non-literal peer -1"
  return pe

/-- Validate a peer `T.copy(src, dst, src_pe=..., dst_pe=...)` call in the memory-erased frame
`q.frame (.single default)`, producing a `PeerCopyCut.Plan` with non-empty contiguous
16-byte-aligned whole-chunk remapped address lists, exactly one remote PE, global source and
destination buffers (no shared side), pairwise disjoint source and destination addresses, and
shared chunk-supported dtype. -/
noncomputable def peerCopyPlan (q : Cursor) (a : Agent) (args : List Argument) :
    Except String PeerCopyCut.Plan := do
  let parsed ← PeerCopyCut.parseArgs args
  let f0 := q.frame (.single default)
  let s ← PeerCopyCut.operand f0 parsed.src
  let d ← PeerCopyCut.operand f0 parsed.dst
  unless s.extents == d.extents do
    throw "peer copy source and destination shapes differ"
  unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
    throw "peer copy source and destination dtypes differ"
  let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported peer copy dtype"
  let rawSrc := s.addrs
  let rawDst := d.addrs
  unless !rawSrc.isEmpty do
    throw "empty peer copy region"
  unless PeerCopyCut.isContiguous s && PeerCopyCut.isContiguous d do
    throw "SIMT remote copy requires contiguous source and destination regions"
  unless rawSrc.length % c = 0 do
    throw "peer copy size is not a multiple of 16 bytes"
  unless s.base.offset % c = 0 && d.base.offset % c = 0 do
    throw "peer copy offset is not 16-byte aligned"
  let srcPe ← peerCopyPeArg q parsed.srcPe
  let dstPe ← peerCopyPeArg q parsed.dstPe
  if PeerCopyCut.isRemotePe srcPe && PeerCopyCut.isRemotePe dstPe then
    throw "SIMT remote copy cannot specify both src_pe and dst_pe"
  unless PeerCopyCut.isRemotePe srcPe || PeerCopyCut.isRemotePe dstPe do
    throw PeerCopyCut.noRemotePeRefusal
  let srcAddrs ← rawSrc.mapM (MemCut.peer a q.names · srcPe)
  let dstAddrs ← rawDst.mapM (MemCut.peer a q.names · dstPe)
  if PeerCopyCut.isSharedSpace s.base.space || PeerCopyCut.isSharedSpace d.base.space then
    throw "remote T.copy to or from shared memory may lower to TMA (E-TS4)"
  unless PeerCopyCut.isGlobalSpace s.base.space && PeerCopyCut.isGlobalSpace d.base.space do
    throw "SIMT remote copy requires global source and destination buffers"
  unless PeerCopyCut.disjoint srcAddrs dstAddrs do
    throw "peer copy source and destination overlap"
  return ⟨srcAddrs, dstAddrs, s.dtype, s.int64, c⟩

/-- Keep the peer-copy statement at the head of `todo` with progress counter `k` and optional
loaded value `v`. -/
def peerCopyNext (q : Cursor) (s : Statement) (k : Nat) (v : Option Expr.Scalar) : Cursor :=
  { q with names := PeerCopyCut.bindState k v (PeerCopyCut.clear q.names), todo := s :: q.todo }

/-- Drop the reserved peer-copy progress bindings and resume the statements after the call. -/
def peerCopyDone (q : Cursor) : Cursor :=
  { q with names := PeerCopyCut.clear q.names }

/-- Resolve one event of thread `t`'s owned elements (`PeerCopyCut.elems B P.chunk n t`,
16-byte `int4` chunks `j % B = t` in a block of `B = SyncCut.threadsOf q.names` threads) of a peer
`T.copy` call. The plan is resolved from bindings with the reserved peer-copy bindings stripped, so
every event of the call sees the same plan. -/
noncomputable def resolvePeerCopy (q : Cursor) (s : Statement) (a : Agent) (args : List Argument) :
    Except String (Next (Except String Cursor)) := do
  let .thread _ _ t := a | throw "peer copy needs a thread agent"
  let B ← SyncCut.threadsOf q.names
  unless t < B do throw "peer copy thread index out of range"
  let P ← q.peerCopyDone.peerCopyPlan a args
  PeerCopyCut.step a P (PeerCopyCut.elems B P.chunk P.srcAddrs.length t)
    (← PeerCopyCut.stepOf q.names) (q.names.lookup PeerCopyCut.valueName)
    (q.peerCopyNext s) q.peerCopyDone

/-- Named fail-closed refusal for `T.atomic_add` (W6 unscoped atomic, `Rows.TileScale.«atomic_add»`). -/
def resolveAtomicAddRefusal : Except String (Next (Except String Cursor)) :=
  .error PeerCopyCut.atomicAddRefusal

/-- Additive cut resolver extending frozen `Cursor.resolveCut` with peer `T.copy`
(`resolvePeerCopy`) and named W6 refusal for `T.atomic_add` (`resolveAtomicAddRefusal`, both
statement and assignment forms). Every other statement delegates unchanged to `Cursor.resolveCut`. -/
noncomputable def resolveCutWithPeerCopy (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.copy args =>
    if PeerCopyCut.isPeerCopyArgs args then q.resolvePeerCopy s a args
    else q.resolveCut s a layout
  | .invoke `T.atomic_add _ | .assign _ (.call `T.atomic_add _) => resolveAtomicAddRefusal
  | _ => q.resolveCut s a layout

/-! ### `Cursor` `PeerCopy` Instantiations via `ResolverProgram` -/

noncomputable abbrev cutAfterWithPeerCopy (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :=
  p.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout f

noncomputable abbrev checkedEffectWithPeerCopy (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  p.checkedEffectWith Cursor.resolveCutWithPeerCopy ctx layout lib

noncomputable abbrev programWithPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithPeerCopy ctx layout lib

/-! ### `Cursor` Metatheorems -/

theorem site_peerCopy (signals : List Name) {args : List Argument}
    (h : PeerCopyCut.isPeerCopyArgs args = Bool.true) :
    site signals (.invoke `T.copy args) = Bool.true := by
  simpa [site, PeerCopyCut.isPeerCopyArgs] using h

theorem site_atomicAdd (signals : List Name) (args : List Argument) :
    site signals (.invoke `T.atomic_add args) = Bool.true := by
  simp [site]

theorem resolveCutWithPeerCopy_peerCopy (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {args : List Argument}
    (h : PeerCopyCut.isPeerCopyArgs args = Bool.true) :
    q.resolveCutWithPeerCopy (.invoke `T.copy args) a layout =
      q.resolvePeerCopy (.invoke `T.copy args) a args := by
  simp [resolveCutWithPeerCopy, h]

/-- Every statement-form `T.atomic_add` call (with or without `dst_pe`) is refused fail-closed with
the named W6 unscoped-atomic error. -/
theorem resolveCutWithPeerCopy_atomic_add_refused (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithPeerCopy (.invoke `T.atomic_add args) a layout =
      .error PeerCopyCut.atomicAddRefusal :=
  rfl

/-- Every assignment-form `T.atomic_add` call (`old = T.atomic_add(...)`) is also refused
fail-closed by `resolveCutWithPeerCopy` with the named W6 unscoped-atomic error. -/
theorem resolveCutWithPeerCopy_atomic_add_assign_refused (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lhs : Place) (args : List Argument) :
    q.resolveCutWithPeerCopy (.assign lhs (.call `T.atomic_add args)) a layout =
      .error PeerCopyCut.atomicAddRefusal :=
  rfl

/-- On every statement that is neither a peer `T.copy` nor `T.atomic_add`,
`resolveCutWithPeerCopy` agrees identically with frozen `Cursor.resolveCut`. -/
theorem resolveCutWithPeerCopy_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : PeerCopyCut.isPeerCopyOrAtomicAdd s = Bool.false) :
    q.resolveCutWithPeerCopy s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hcopy : fn = `T.copy
    · subst hcopy
      have hpc : PeerCopyCut.isPeerCopyArgs args = Bool.false := by
        simpa [PeerCopyCut.isPeerCopyOrAtomicAdd, PeerCopyCut.isPeerCopy,
          PeerCopyCut.isAtomicAdd] using h
      simp [resolveCutWithPeerCopy, hpc]
    · by_cases hatom : fn = `T.atomic_add
      · subst hatom
        simp [PeerCopyCut.isPeerCopyOrAtomicAdd, PeerCopyCut.isAtomicAdd] at h
      · simp [resolveCutWithPeerCopy, hcopy, hatom]
  | assign lhs rhs =>
    cases rhs with
    | call fn args =>
      by_cases hatom : fn = `T.atomic_add
      · subst hatom
        simp [PeerCopyCut.isPeerCopyOrAtomicAdd, PeerCopyCut.isAtomicAdd] at h
      · simp [resolveCutWithPeerCopy, hatom]
    | _ => rfl
  | _ => rfl

/-- `peerCopyPlan` depends only on `names`, `fixed`, and `floats`. -/
theorem peerCopyPlan_congr {q q' : Cursor} (a : Agent) (args : List Argument)
    (hn : q.names = q'.names) (hf : q.fixed = q'.fixed) (hl : q.floats = q'.floats) :
    q.peerCopyPlan a args = q'.peerCopyPlan a args := by
  obtain ⟨_, _, _, _, _, _, _⟩ := q
  obtain ⟨_, _, _, _, _, _, _⟩ := q'
  simp only at hn hf hl
  subst hn hf hl
  rfl

private theorem list_mapM_length {α β : Type} {f : α → Except String β} :
    ∀ {xs : List α} {ys : List β}, xs.mapM f = .ok ys → ys.length = xs.length
  | [], ys, h => by
    simp only [List.mapM, List.mapM.loop, pure, Except.pure, List.reverse_nil, Except.ok.injEq] at h
    subst h; rfl
  | x :: xs, ys, h => by
    rw [List.mapM_cons] at h
    obtain ⟨y, -, h1⟩ := Expr.bind_ok h
    obtain ⟨ys', hys', h2⟩ := Expr.bind_ok h1
    cases h2
    simp [list_mapM_length hys']

private theorem peerCopyPeArg_ok {q : Cursor} {peerArg : Option Value} {pe : Option Int}
    (h : peerCopyPeArg q peerArg = .ok pe) : q.peArg peerArg = .ok pe := by
  unfold peerCopyPeArg at h
  obtain ⟨pe', hpe', h⟩ := Expr.bind_ok h
  cases hcond : (pe' == some (-1) && !isLiteralLocalPe peerArg) with
  | «true» => simp [hcond, bind, Except.bind] at h
  | «false» =>
    simp only [hcond, Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure,
      Except.ok.injEq] at h
    subst h; exact hpe'

private theorem peerCopyPeArg_local (q : Cursor) {v : Option Value}
    (hv : v = none ∨ v = some (.neg (.integer 1))) :
    ∃ pe, peerCopyPeArg q v = .ok pe ∧ PeerCopyCut.isRemotePe pe = Bool.false := by
  rcases hv with rfl | rfl
  · exact ⟨none, rfl, rfl⟩
  · exact ⟨some (-1), by rfl', rfl⟩

/-- Every admitted `peerCopyPlan` has positive 16-byte chunk length `P.chunk`, non-empty
equal-length whole-chunk source and destination address lists (`P.srcAddrs.length % P.chunk = 0`),
pairwise disjoint (`∀ x ∈ P.srcAddrs, x ∉ P.dstAddrs`), a chunk-supported dtype, and **exactly
one** remote PE (`(isRemotePe srcPe = true ∧ isRemotePe dstPe = false) ∨
(isRemotePe srcPe = false ∧ isRemotePe dstPe = true)`). -/
theorem peerCopyPlan_invariants {q : Cursor} {a : Agent} {args : List Argument}
    {P : PeerCopyCut.Plan} (h : q.peerCopyPlan a args = .ok P) :
    0 < P.chunk ∧ 0 < P.srcAddrs.length ∧ P.srcAddrs.length = P.dstAddrs.length ∧
      P.srcAddrs.length % P.chunk = 0 ∧ (∀ x ∈ P.srcAddrs, x ∉ P.dstAddrs) ∧
      PutVec.chunk P.dtype P.int64 = some P.chunk ∧ PutCut.supported P.dtype = Bool.true ∧
      ∃ parsed srcPe dstPe, PeerCopyCut.parseArgs args = .ok parsed ∧
        q.peArg parsed.srcPe = .ok srcPe ∧ q.peArg parsed.dstPe = .ok dstPe ∧
        ((PeerCopyCut.isRemotePe srcPe = Bool.true ∧ PeerCopyCut.isRemotePe dstPe = Bool.false) ∨
         (PeerCopyCut.isRemotePe srcPe = Bool.false ∧ PeerCopyCut.isRemotePe dstPe = Bool.true)) := by
  unfold peerCopyPlan at h
  obtain ⟨parsed, hparsed, h⟩ := Expr.bind_ok h
  obtain ⟨s, -, h⟩ := Expr.bind_ok h
  obtain ⟨d, -, h⟩ := Expr.bind_ok h
  cases hext : (s.extents == d.extents) with
  | «false» => simp [hext, bind, Except.bind] at h
  | «true» =>
    simp only [hext, ↓reduceIte, bind, Except.bind, pure, Except.pure] at h
    have hextEq : s.extents = d.extents := beq_iff_eq.mp hext
    cases hdt : (decide (s.dtype = d.dtype) && s.int64 == d.int64) with
    | «false» => simp [hdt] at h
    | «true» =>
      simp only [hdt, ↓reduceIte] at h
      cases hch : PutVec.chunk s.dtype s.int64 with
      | none => simp [hch] at h
      | some c =>
        simp only [hch] at h
        cases hne : s.addrs.isEmpty with
        | «true» => simp [hne] at h
        | «false» =>
          simp only [hne, Bool.not_false, ↓reduceIte] at h
          cases hctg : (PeerCopyCut.isContiguous s && PeerCopyCut.isContiguous d) with
          | «false» => simp [hctg] at h
          | «true» =>
            simp only [hctg, ↓reduceIte] at h
            by_cases hdvd : s.addrs.length % c = 0
            · simp only [hdvd, ↓reduceIte] at h
              cases hal : (decide (s.base.offset % c = 0) && decide (d.base.offset % c = 0)) with
              | «false» => simp [hal] at h
              | «true» =>
                simp only [hal, ↓reduceIte] at h
                obtain ⟨srcPe, hsrcPe, h⟩ := Expr.bind_ok h
                obtain ⟨dstPe, hdstPe, h⟩ := Expr.bind_ok h
                cases hboth : (PeerCopyCut.isRemotePe srcPe && PeerCopyCut.isRemotePe dstPe) with
                | «true» => simp [hboth] at h
                | «false» =>
                  simp only [hboth, Bool.false_eq_true, ↓reduceIte] at h
                  cases hrem : (PeerCopyCut.isRemotePe srcPe || PeerCopyCut.isRemotePe dstPe) with
                  | «false» => simp [hrem] at h
                  | «true» =>
                    simp only [hrem, ↓reduceIte] at h
                    obtain ⟨srcAddrs, hms, h⟩ := Expr.bind_ok h
                    obtain ⟨dstAddrs, hmd, h⟩ := Expr.bind_ok h
                    cases hsh : (PeerCopyCut.isSharedSpace s.base.space ||
                        PeerCopyCut.isSharedSpace d.base.space) with
                    | «true» => simp [hsh] at h
                    | «false» =>
                      simp only [hsh, Bool.false_eq_true, ↓reduceIte] at h
                      cases hgl : (PeerCopyCut.isGlobalSpace s.base.space &&
                          PeerCopyCut.isGlobalSpace d.base.space) with
                      | «false» => simp [hgl] at h
                      | «true» =>
                        simp only [hgl, ↓reduceIte] at h
                        cases hdisj : PeerCopyCut.disjoint srcAddrs dstAddrs with
                        | «false» => simp [hdisj] at h
                        | «true» =>
                          simp only [hdisj, ↓reduceIte, Except.ok.injEq] at h
                          subst h
                          have hls : srcAddrs.length = s.addrs.length := list_mapM_length hms
                          have hld : dstAddrs.length = d.addrs.length := list_mapM_length hmd
                          have hpos : 0 < s.addrs.length := by
                            cases hs' : s.addrs with
                            | nil => simp [hs'] at hne
                            | cons _ _ => simp
                          have haddEq : s.addrs.length = d.addrs.length := by
                            simp [Expr.Region.addrs, hextEq]
                          have hexact :
                              (PeerCopyCut.isRemotePe srcPe = Bool.true ∧
                                PeerCopyCut.isRemotePe dstPe = Bool.false) ∨
                              (PeerCopyCut.isRemotePe srcPe = Bool.false ∧
                                PeerCopyCut.isRemotePe dstPe = Bool.true) := by
                            cases hr1 : PeerCopyCut.isRemotePe srcPe <;>
                              cases hr2 : PeerCopyCut.isRemotePe dstPe <;>
                              simp [hr1, hr2] at hboth hrem ⊢
                          dsimp only
                          exact ⟨PutVec.chunk_pos hch, by omega, by omega, by rw [hls]; exact hdvd,
                            PeerCopyCut.disjoint_iff.mp hdisj, hch, PeerCopyCut.supported_of_chunk hch,
                            ⟨parsed, srcPe, dstPe, hparsed, peerCopyPeArg_ok hsrcPe,
                              peerCopyPeArg_ok hdstPe, hexact⟩⟩
            · simp [hdvd] at h

theorem peerCopyPlan_disjoint {q : Cursor} {a : Agent} {args : List Argument}
    {P : PeerCopyCut.Plan} (h : q.peerCopyPlan a args = .ok P) :
    ∀ x ∈ P.srcAddrs, x ∉ P.dstAddrs :=
  (peerCopyPlan_invariants h).2.2.2.2.1

/-- Any peer-keyword `T.copy` whose `src_pe` and `dst_pe` both evaluate to non-remote PEs
(omitted or `-1`) is never admitted by `peerCopyPlan`. -/
theorem peerCopyPlan_noRemotePe_not_ok {q : Cursor} {a : Agent} {args : List Argument}
    {parsed : PeerCopyCut.ParsedArgs} {srcPe dstPe : Option Int}
    (hp : PeerCopyCut.parseArgs args = .ok parsed)
    (hs : q.peArg parsed.srcPe = .ok srcPe) (hd : q.peArg parsed.dstPe = .ok dstPe)
    (hnoSrc : PeerCopyCut.isRemotePe srcPe = Bool.false)
    (hnoDst : PeerCopyCut.isRemotePe dstPe = Bool.false) :
    ∀ P, q.peerCopyPlan a args ≠ .ok P := by
  intro P hok
  obtain ⟨-, -, -, -, -, -, -, parsed', srcPe', dstPe', hp', hs', hd', hexact⟩ :=
    peerCopyPlan_invariants hok
  rw [hp] at hp'; cases hp'
  rw [hs] at hs'; cases hs'
  rw [hd] at hd'; cases hd'
  rcases hexact with ⟨h1, _⟩ | ⟨_, h2⟩
  · rw [hnoSrc] at h1; cases h1
  · rw [hnoDst] at h2; cases h2

/-- Any otherwise well-formed peer-keyword `T.copy` whose `src_pe` and `dst_pe` are each omitted or
literal `-1` (so neither side is remote) is refused fail-closed with
`PeerCopyCut.noRemotePeRefusal` (`LowerNormal`, `src/cuda/op/copy.cc:983,1023-1027`). -/
theorem peerCopyPlan_noRemotePe_refused {q : Cursor} {a : Agent} {args : List Argument}
    {parsed : PeerCopyCut.ParsedArgs} {s d : Expr.Region} {c : Nat}
    (hp : PeerCopyCut.parseArgs args = .ok parsed)
    (hs : PeerCopyCut.operand (q.frame (.single default)) parsed.src = .ok s)
    (hd : PeerCopyCut.operand (q.frame (.single default)) parsed.dst = .ok d)
    (hext : s.extents = d.extents)
    (hdt : s.dtype = d.dtype) (hi64 : s.int64 = d.int64)
    (hch : PutVec.chunk s.dtype s.int64 = some c)
    (hne : s.addrs.isEmpty = Bool.false)
    (hcs : PeerCopyCut.isContiguous s = Bool.true)
    (hcd : PeerCopyCut.isContiguous d = Bool.true)
    (hdvd : s.addrs.length % c = 0)
    (hals : s.base.offset % c = 0) (hald : d.base.offset % c = 0)
    (hsrc : parsed.srcPe = none ∨ parsed.srcPe = some (.neg (.integer 1)))
    (hdst : parsed.dstPe = none ∨ parsed.dstPe = some (.neg (.integer 1))) :
    q.peerCopyPlan a args = .error PeerCopyCut.noRemotePeRefusal := by
  obtain ⟨srcPe, hsp, hns⟩ := peerCopyPeArg_local q hsrc
  obtain ⟨dstPe, hdp, hnd⟩ := peerCopyPeArg_local q hdst
  rw [hdt, hi64] at hch
  unfold peerCopyPlan
  simp [hp, hs, hd, hext, hdt, hi64, hch, hne, hcs, hcd, hdvd, hals, hald, hsp, hdp, hns, hnd,
    bind, Except.bind, pure, Except.pure]

/-- **ValidWork, peer `T.copy`.** Every successful `resolvePeerCopy` is issued by a thread `t < B`
in a `B`-thread block and steps on thread `t`'s owned elements
`PeerCopyCut.elems B P.chunk P.srcAddrs.length t`. -/
theorem resolvePeerCopy_spec {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePeerCopy s a args = .ok n) :
    ∃ cta g t B P k, a = .thread cta g t ∧ SyncCut.threadsOf q.names = .ok B ∧ t < B ∧
      q.peerCopyDone.peerCopyPlan a args = .ok P ∧
      PeerCopyCut.stepOf q.names = .ok k ∧
      PeerCopyCut.step a P (PeerCopyCut.elems B P.chunk P.srcAddrs.length t) k
        (q.names.lookup PeerCopyCut.valueName) (q.peerCopyNext s) q.peerCopyDone = .ok n := by
  unfold resolvePeerCopy at h
  split at h
  · rename_i cta g t
    dsimp only [Bind.bind, Except.bind] at h
    obtain ⟨B, hB, h⟩ := Expr.bind_ok h
    split at h; swap; · cases h
    rename_i ht
    obtain ⟨P, hP, h⟩ := Expr.bind_ok h
    obtain ⟨k, hk, h⟩ := Expr.bind_ok h
    exact ⟨cta, g, t, B, P, k, rfl, hB, ht, hP, hk, h⟩
  · cases h

/-- `resolvePeerCopy` refuses any non-thread agent fail-closed. -/
theorem resolvePeerCopy_nonThread {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    (ha : ∀ c g t, a ≠ .thread c g t) :
    q.resolvePeerCopy s a args = .error "peer copy needs a thread agent" := by
  cases a with
  | thread c g t => exact absurd rfl (ha c g t)
  | _ => rfl

/-- `resolvePeerCopy` never admits a peer-keyword `T.copy` whose `src_pe` and `dst_pe` both
evaluate to non-remote PEs (omitted or `-1`). -/
theorem resolvePeerCopy_noRemotePe_not_ok {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {parsed : PeerCopyCut.ParsedArgs} {srcPe dstPe : Option Int}
    (hp : PeerCopyCut.parseArgs args = .ok parsed)
    (hs : q.peerCopyDone.peArg parsed.srcPe = .ok srcPe)
    (hd : q.peerCopyDone.peArg parsed.dstPe = .ok dstPe)
    (hnoSrc : PeerCopyCut.isRemotePe srcPe = Bool.false)
    (hnoDst : PeerCopyCut.isRemotePe dstPe = Bool.false) :
    ∀ n, q.resolvePeerCopy s a args ≠ .ok n := by
  intro n hok
  obtain ⟨_, _, _, _, P, _, -, -, -, hP, -, -⟩ := resolvePeerCopy_spec hok
  exact peerCopyPlan_noRemotePe_not_ok hp hs hd hnoSrc hnoDst P hP

/-- **W1 No-SyncEdge, `resolvePeerCopy`.** Every emitted peer-copy event is a singleton `.plain`
access issued by `a`, satisfying `CASGroup`, and never participates in any `SyncEdge`. -/
theorem resolvePeerCopy_no_syncEdge {q : Cursor} {s : Statement} {a a' : Agent}
    {args : List Argument} {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (h : q.resolvePeerCopy s a args = .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ CASGroup ⟨a', e, d⟩ ms ∧ a' = a ∧
      (∃ ak p, e = .access ak p .plain) ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  obtain ⟨_, _, _, _, _, _, -, -, -, -, -, hstep⟩ := resolvePeerCopy_spec h
  exact PeerCopyCut.step_no_syncEdge hstep

private theorem peerCopy_step_conts {α : Type} {a : Agent} {P : PeerCopyCut.Plan}
    {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : PeerCopyCut.step a P es k value again done = .ok n) :
    Conts (fun x => (∃ k' v, x = again k' v) ∨ x = done) n := by
  obtain ⟨_, _, _, -, -, -, ⟨-, rfl⟩ | ⟨-, _, _, -, -, -, rfl⟩⟩ := PeerCopyCut.step_cases h
  · intro vs x hx
    match vs, hx with
    | [some c], hx =>
      simp only [PeerCopyCut.loadResult] at hx
      split at hx
      · split at hx
        · cases hx; exact .inl ⟨_, _, rfl⟩
        · cases hx
      · cases hx
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    split
    · exact .inl ⟨_, _, rfl⟩
    · exact .inr rfl

/-- **KeepsSignals, `resolvePeerCopy`.** Every continuation preserves signals, fixed names,
floating semantics, and all non-reserved bindings. -/
theorem resolvePeerCopy_keeps {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePeerCopy s a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ PeerCopyCut.clear q'.names = PeerCopyCut.clear q.names) n := by
  obtain ⟨_, _, _, _, _, _, -, -, -, -, -, hs⟩ := resolvePeerCopy_spec h
  have hc := peerCopy_step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨k', v, rfl⟩ | rfl
    · exact ⟨⟨rfl, rfl, rfl⟩,
        by simp [peerCopyNext, PeerCopyCut.clear_bindState, PeerCopyCut.clear_clear]⟩
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [peerCopyDone, PeerCopyCut.clear_clear]⟩

/-- **ReadFree, `resolvePeerCopy`.** Every continuation runs the same call again or resumes the
remainder of `todo`. -/
theorem resolvePeerCopy_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) (h : q.resolvePeerCopy s a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨_, _, _, _, _, _, -, -, -, -, -, hs⟩ := resolvePeerCopy_spec h
  have hc := peerCopy_step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨k', v, rfl⟩ | rfl
    · exact hrf
    · exact hrf.tail

private theorem toScalar_ne_region {c : MemCell} {v : Expr.Scalar}
    (h : PutCut.toScalar c = some v) (r : Expr.Region) : v ≠ .region r := by
  obtain ⟨d, x⟩ := c
  cases d <;> simp only [PutCut.toScalar, Option.some.injEq, reduceCtorEq] at h <;>
    subst h <;> intro hr <;> cases hr

private theorem clear_scoped {a : Agent} {names : List (Name × Expr.Scalar)}
    (hs : Expr.Scoped a names) : Expr.Scoped a (PeerCopyCut.clear names) :=
  fun n r hm => hs n r (List.mem_filter.mp hm).1

private theorem bindState_scoped {a : Agent} {names : List (Name × Expr.Scalar)} {k : Nat}
    {v : Option Expr.Scalar} (hv : ∀ r, v ≠ some (.region r))
    (hs : Expr.Scoped a names) : Expr.Scoped a (PeerCopyCut.bindState k v names) := by
  intro n r hm
  cases v with
  | none =>
    simp only [PeerCopyCut.bindState, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false,
      false_or] at hm
    exact hs n r hm
  | some w =>
    simp only [PeerCopyCut.bindState, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false,
      false_or] at hm
    rcases hm with ⟨-, hwr⟩ | hm
    · exact False.elim (hv r (congrArg some hwr.symm))
    · exact hs n r hm

/-- **Scoped, `resolvePeerCopy`.** Every continuation cursor preserves `Expr.Scoped a`. -/
theorem resolvePeerCopy_scoped {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : Expr.Scoped a q.names)
    (h : q.resolvePeerCopy s a args = .ok n) :
    Conts (fun q' => Expr.Scoped a q'.names) n := by
  obtain ⟨_, _, _, _, _, _, -, -, -, -, -, hstep⟩ := resolvePeerCopy_spec h
  obtain ⟨_, _, _, -, -, -, ⟨-, rfl⟩ | ⟨-, _, _, -, -, -, rfl⟩⟩ := PeerCopyCut.step_cases hstep
  · intro vs q' hq
    match vs, hq with
    | [some c], hq =>
      simp only [PeerCopyCut.loadResult] at hq
      split at hq
      · cases hsc : PutCut.toScalar c with
        | none => simp [hsc] at hq
        | some v =>
          simp only [hsc, Except.ok.injEq] at hq
          subst hq
          exact bindState_scoped (fun r hr => toScalar_ne_region hsc r (Option.some.inj hr))
            (clear_scoped hs)
      · cases hq
  · intro vs q' hq
    simp only [Except.ok.injEq] at hq
    subst hq
    split
    · exact bindState_scoped (v := none) (fun _ hr => nomatch hr) (clear_scoped hs)
    · exact clear_scoped hs

private theorem after_empty_pc {ctx : Worker} {p : Cursor} (hc : p.code = [])
    (hp : p.pending = none) (σ : DistState) : p.after ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefix = .ok [] := by simp [localPrefix, hc, Macro.anyNestedList]
  simp [after, effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]

private theorem lookup_clear_ne_pc {names : List (Name × Expr.Scalar)} {k : Name}
    (hk : PeerCopyCut.reserved k = Bool.false) :
    (PeerCopyCut.clear names).lookup k = names.lookup k := by
  induction names with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨n, v⟩ := x
    by_cases hkn : k == n
    · have heq : k = n := beq_iff_eq.mp hkn
      subst heq
      simp [PeerCopyCut.clear, hk, List.lookup]
    · simp only [PeerCopyCut.clear, List.filter_cons]
      split
      · simp only [List.lookup, hkn]; exact ih
      · simp only [List.lookup, hkn]; exact ih

private theorem threadsOf_bindState (k : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    SyncCut.threadsOf (PeerCopyCut.bindState k v (PeerCopyCut.clear names)) =
      SyncCut.threadsOf names := by
  have h1 : (SyncCut.threadsName == PeerCopyCut.stepName) = Bool.false := by decide
  have h2 : (SyncCut.threadsName == PeerCopyCut.valueName) = Bool.false := by decide
  have hres : PeerCopyCut.reserved SyncCut.threadsName = Bool.false := by decide
  unfold SyncCut.threadsOf
  cases v with
  | none =>
    simp [PeerCopyCut.bindState, List.lookup, h1, lookup_clear_ne_pc hres]
  | some w =>
    simp [PeerCopyCut.bindState, List.lookup, h1, h2, lookup_clear_ne_pc hres]

/-- **WorkRuns, peer `T.copy`.** At a peer `T.copy` cut of thread `t < B` at event `2 * j` with
owned element `i = (PeerCopyCut.elems B P.chunk P.srcAddrs.length t)[j]`,
`P.srcAddrs[i]? = some srcAddr`, and `P.dstAddrs[i]? = some dstAddr`, `cutAfterWithPeerCopy` emits
the plain load of `srcAddr`. For every returned cell of dtype `P.dtype` carrying `v` via
`PutCut.toScalar`, the continuation has an empty local prefix and its cut is the plain store of
that exact cell to `dstAddr`. After the store the cursor advances to event `2 * j + 2` if
`j + 1 < (PeerCopyCut.elems B P.chunk P.srcAddrs.length t).length`, or resumes `ss` with the
reserved bindings cleared. -/
theorem peerCopy_pair {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {args : List Argument} {cta : Cta} {g t B j i : Nat} {P : PeerCopyCut.Plan}
    {srcAddr dstAddr : Addr}
    (hag : ctx.agent = .thread cta g t)
    (hterm : p.terminal = none)
    (hrest : p.rest = .invoke `T.copy args :: ss)
    (hpc : PeerCopyCut.isPeerCopyArgs args = Bool.true)
    (hB : SyncCut.threadsOf f.names = .ok B)
    (ht : t < B)
    (hP : (start f ss p.signals).peerCopyDone.peerCopyPlan ctx.agent args = .ok P)
    (hk : PeerCopyCut.stepOf f.names = .ok (2 * j))
    (hi : (PeerCopyCut.elems B P.chunk P.srcAddrs.length t)[j]? = some i)
    (hs : P.srcAddrs[i]? = some srcAddr) (hd : P.dstAddrs[i]? = some dstAddr) :
    ∃ k1, p.cutAfterWithPeerCopy ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load srcAddr .plain, .noValue⟩ [] k1) ∧
      ∀ cell v, cell.1 = P.dtype → PutCut.toScalar cell = some v →
        ∃ p1, k1 [some cell] = .ok p1 ∧ p1.code = [] ∧
          (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
          ∀ σ, ∃ k2, p1.cutAfterWithPeerCopy ctx layout (p1.frame σ) =
              .ok (.emitGroup ⟨ctx.agent, .access .store dstAddr .plain, .store cell⟩ [] k2) ∧
            ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.signals = p.signals ∧ p2.fixed = f.fixed ∧
              p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
              PeerCopyCut.clear p2.names = PeerCopyCut.clear f.names ∧
              (if j + 1 < (PeerCopyCut.elems B P.chunk P.srcAddrs.length t).length then
                p2.todo = .invoke `T.copy args :: ss ∧ PeerCopyCut.stepOf p2.names = .ok (2 * j + 2)
              else p2.todo = ss ∧ p2.names = PeerCopyCut.clear f.names) := by
  let s : Statement := .invoke `T.copy args
  let q := start f ss p.signals
  have h1 : p.cutAfterWithPeerCopy ctx layout f = q.resolvePeerCopy s ctx.agent args := by
    simp [cutAfterWithPeerCopy, cutAfterWith, hterm, hrest, resolveCutWithPeerCopy_peerCopy _ _ _ hpc,
      q, s]
  have hk' : PeerCopyCut.stepOf q.names = .ok (2 * j) := hk
  have hB' : SyncCut.threadsOf q.names = .ok B := hB
  have hP' : q.peerCopyDone.peerCopyPlan ctx.agent args = .ok P := hP
  have hload : q.resolvePeerCopy s ctx.agent args =
      .ok (.emitGroup ⟨ctx.agent, .access .load srcAddr .plain, .noValue⟩ []
        (PeerCopyCut.loadResult P.dtype (q.peerCopyNext s (2 * j + 1)))) := by
    rw [hag] at hP' ⊢
    simp only [resolvePeerCopy, hB', ht, ↓reduceIte, hP', hk', bind, Except.bind, pure, Except.pure,
      PeerCopyCut.step_load hi hs hd]
  refine ⟨_, h1.trans hload, fun cell v hdt hcv => ⟨q.peerCopyNext s (2 * j + 1) (some v), ?_, ?_, ?_, ?_⟩⟩
  · simp [PeerCopyCut.loadResult, hdt, hcv]
  · simp [code, peerCopyNext, q, s, site_peerCopy _ hpc]
  · exact after_empty_pc (by simp [code, peerCopyNext, q, s, site_peerCopy _ hpc]) rfl
  · intro σ
    let p1 := q.peerCopyNext s (2 * j + 1) (some v)
    let q1 := start (p1.frame σ) ss p1.signals
    have h2 : p1.cutAfterWithPeerCopy ctx layout (p1.frame σ) =
        q1.resolvePeerCopy s ctx.agent args := by
      have hr1 : p1.rest = s :: ss := by
        simp [p1, rest, peerCopyNext, q, s, start, site_peerCopy _ hpc]
      simp only [cutAfterWithPeerCopy, cutAfterWith, hr1]
      exact resolveCutWithPeerCopy_peerCopy _ _ _ hpc
    have hB1 : SyncCut.threadsOf q1.names = .ok B := by
      change SyncCut.threadsOf
        (PeerCopyCut.bindState (2 * j + 1) (some v) (PeerCopyCut.clear f.names)) = .ok B
      rw [threadsOf_bindState]
      exact hB
    have hP1 : q1.peerCopyDone.peerCopyPlan ctx.agent args = .ok P := by
      rw [← hP]
      apply peerCopyPlan_congr
      · simp [q1, p1, q, peerCopyDone, peerCopyNext, start, frame,
          PeerCopyCut.clear_bindState, PeerCopyCut.clear_clear]
      · rfl
      · rfl
    have hk1 : PeerCopyCut.stepOf q1.names = .ok (2 * j + 1) :=
      PeerCopyCut.stepOf_bindState (2 * j + 1) (some v) (PeerCopyCut.clear q.names)
    have hv1 : q1.names.lookup PeerCopyCut.valueName = some v :=
      PeerCopyCut.lookup_value_bindState (2 * j + 1) v (PeerCopyCut.clear q.names)
    have hc := PutCut.ofScalar_toScalar hcv
    have hst : q1.resolvePeerCopy s ctx.agent args =
        .ok (.emitGroup ⟨ctx.agent, .access .store dstAddr .plain, .store cell⟩ []
          fun _ => .ok (if j + 1 < (PeerCopyCut.elems B P.chunk P.srcAddrs.length t).length then
            q1.peerCopyNext s (2 * j + 2) none else q1.peerCopyDone)) := by
      rw [hag] at hP1 ⊢
      simp only [resolvePeerCopy, hB1, ht, ↓reduceIte, hP1, hk1, hv1, bind, Except.bind, pure,
        Except.pure, PeerCopyCut.step_store hi hs hd hc hdt]
    refine ⟨_, h2.trans hst, fun _ => ⟨_, rfl, ?_⟩⟩
    have hn1 : PeerCopyCut.clear q1.names = PeerCopyCut.clear f.names := by
      simp [q1, p1, q, peerCopyNext, start, frame,
        PeerCopyCut.clear_bindState, PeerCopyCut.clear_clear]
    split
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl,
        PeerCopyCut.stepOf_bindState (2 * j + 2) none (PeerCopyCut.clear q1.names)⟩
      simp [peerCopyNext, PeerCopyCut.clear_bindState, PeerCopyCut.clear_clear, hn1]
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, ?_⟩
      · simp [peerCopyDone, PeerCopyCut.clear_clear, hn1]
      · simp [peerCopyDone, hn1]

/-- **SoundAt / FootprintSound, `Cursor.programWithPeerCopy`** for any sound library `lib`. -/
theorem programWithPeerCopy_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithPeerCopy ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithPeerCopy hk ha layout pc hs

/-- **FootprintSound, `Cursor.programWithPeerCopy`** at the default library `libraryAt`. -/
theorem programWithPeerCopy_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithPeerCopy ctx layout).segment pc).FootprintSound :=
  programWithPeerCopy_sound_lib (contractsSoundAt_libraryAt ctx) ha layout pc hs

/-- **Frame, `Cursor.programWithPeerCopy`.** A step of `programWithPeerCopy` modifies no cell
outside its write footprint, and agreement on its read footprint and agent-local state yields
the exact same next cut and matching written cells. -/
theorem programWithPeerCopy_frame {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithPeerCopy ctx layout lib).segment (.ok p)).run σ = some τ)
    (hag : DistState.AgreesOn (((programWithPeerCopy ctx layout lib).segment (.ok p)).reads σ) σ σ')
    (hl : DistState.SameLocal ctx.agent σ σ') :
    (∀ addr, addr ∉ ((programWithPeerCopy ctx layout lib).segment (.ok p)).writes σ →
      τ.cell addr = σ.cell addr) ∧
    (∃ τ', ((programWithPeerCopy ctx layout lib).segment (.ok p)).run σ' = some τ' ∧
      DistState.AgreesOn (((programWithPeerCopy ctx layout lib).segment (.ok p)).writes σ) τ τ' ∧
      DistState.SameLocal ctx.agent τ τ') ∧
    (programWithPeerCopy ctx layout lib).next (.ok p) σ' =
      (programWithPeerCopy ctx layout lib).next (.ok p) σ := by
  have hsound := programWithPeerCopy_sound_lib hk ha layout (.ok p) (fun _ h => by cases h; exact hs)
  have heff := p.checkedEffectWith_sound_lib Cursor.resolveCutWithPeerCopy hk ha layout
  obtain ⟨p', f, hp', hf, hmem, hcut⟩ := programWith_run Cursor.resolveCutWithPeerCopy hrun
  cases hp'
  have hchk : (p.checkedEffectWithPeerCopy ctx layout lib).run (p.frame σ) = .ok f := by
    show (p.effect ctx lib).run (p.frame σ) >>= _ = _
    rw [hf]
    show (p.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout f >>= fun _ => .ok f) = _
    rw [hcut]; rfl
  obtain ⟨-, -, hdet⟩ := heff.determine (p.frame σ) σ' hag hl
  obtain ⟨υ, hυ, hagree, hloc⟩ := hdet f hchk
  have hrun' : ((programWithPeerCopy ctx layout lib).segment (.ok p)).run σ' = some υ := by
    change ((p.checkedEffectWithPeerCopy ctx layout lib).run (p.frame σ')).toOption.map (·.memory) =
      some υ
    have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
    rw [hfr] at hυ
    rw [hυ]; rfl
  refine ⟨fun addr haddr => hsound.frame σ τ hrun addr haddr,
    ⟨υ, hrun', by rw [← hmem]; exact hagree, by rw [← hmem]; exact hloc⟩, ?_⟩
  have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
  rw [hfr] at hυ
  obtain ⟨x', hx', h1'⟩ := Expr.bind_ok hυ
  obtain ⟨e', he', h2'⟩ := Expr.bind_ok h1'
  have hx'eq : x' = { f with memory := υ } := Except.ok.inj h2'
  subst hx'eq
  show (((p.effect ctx lib).run (p.frame σ') >>= p.cutAfterWithPeerCopy ctx layout).toOption.getD .finish) =
    (((p.effect ctx lib).run (p.frame σ) >>= p.cutAfterWithPeerCopy ctx layout).toOption.getD .finish)
  rw [hx', hf]
  rfl

end VeriTile.TileLang.Scale.Cursor

/-! ## `Nested` and `Unroll` `PeerCopy` Instantiations and Agreement with Frozen Programs -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

section NoPeerCopyHelpers

private abbrev noPC (l : List Statement) : Prop :=
  Macro.anyNestedList PeerCopyCut.isPeerCopyOrAtomicAdd l = Bool.false

private theorem noPC_nil : noPC [] := rfl

private theorem noPC_cons {s : Statement} {ss : List Statement} :
    noPC (s :: ss) ↔
      Macro.anyNested PeerCopyCut.isPeerCopyOrAtomicAdd s = Bool.false ∧ noPC ss := by
  simp [noPC, Macro.anyNestedList]

private theorem noPC_append {a b : List Statement} :
    noPC (a ++ b) ↔ noPC a ∧ noPC b := by
  induction a with
  | nil => exact ⟨fun h => ⟨noPC_nil, h⟩, fun h => h.2⟩
  | cons s ss ih => simp [noPC_cons, ih, and_assoc]

private theorem noPC_self {s : Statement}
    (h : Macro.anyNested PeerCopyCut.isPeerCopyOrAtomicAdd s = Bool.false) :
    PeerCopyCut.isPeerCopyOrAtomicAdd s = Bool.false := by
  cases s <;> simp_all [Macro.anyNested]

private theorem noPC_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested PeerCopyCut.isPeerCopyOrAtomicAdd (.branch c yes no) = Bool.false) :
    noPC yes ∧ noPC no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

private theorem noPC_loop {bs : List Name} {it : Name} {args : List Argument}
    {body : List Statement}
    (h : Macro.anyNested PeerCopyCut.isPeerCopyOrAtomicAdd (.loop bs it args body) = Bool.false) :
    noPC body := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact h.2

private theorem noPC_dropWhile (q : Statement → Bool) :
    ∀ {l : List Statement}, noPC l → noPC (l.dropWhile q)
  | [], _ => rfl
  | s :: ss, h => by
    by_cases hq : q s = Bool.true
    · rw [List.dropWhile_cons_of_pos hq]
      exact noPC_dropWhile q (noPC_cons.mp h).2
    · rw [List.dropWhile_cons_of_neg hq]
      exact h

private theorem noPC_of_replayable :
    ∀ {Rb : List Statement}, Rb.all Unroll.replayable = Bool.true → noPC Rb
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine noPC_cons.mpr ⟨?_, noPC_of_replayable h.2⟩
    cases s with
    | assign p v =>
      cases p with
      | «variable» _ =>
        cases v with
        | call fn args =>
          by_cases hfn : fn = `T.atomic_add
          · subst hfn
            simp [Unroll.replayable, Unroll.replayValue] at h
          · simp [Macro.anyNested, PeerCopyCut.isPeerCopyOrAtomicAdd,
              PeerCopyCut.isPeerCopy, PeerCopyCut.isAtomicAdd, hfn]
        | _ => rfl
      | _ => simp [Unroll.replayable] at h
    | _ => simp [Unroll.replayable] at h

private theorem noPC_unit (i : Name) (v : Nat) {B : List Statement} (h : noPC B) :
    Macro.anyNested PeerCopyCut.isPeerCopyOrAtomicAdd (Unroll.unit i v B) = Bool.false := by
  simpa [Unroll.unit, Macro.anyNested, PeerCopyCut.isPeerCopyOrAtomicAdd,
    PeerCopyCut.isPeerCopy, PeerCopyCut.isAtomicAdd] using h

private theorem noPC_units (i : Name) {B : List Statement} (h : noPC B) :
    ∀ vs : List Nat, noPC (Unroll.units i B vs)
  | [] => rfl
  | v :: vs => noPC_cons.mpr ⟨noPC_unit i v h, noPC_units i h vs⟩

private theorem walk_ext {W₁ W₂ : Walk} (hr : ∀ f, W₁.run f = W₂.run f)
    (hR : ∀ f, W₁.reads f = W₂.reads f) (hW : ∀ f, W₁.writes f = W₂.writes f) :
    W₁ = W₂ := by
  cases W₁; cases W₂
  congr <;> funext f
  · exact hr f
  · exact hR f
  · exact hW f

private theorem sizeOf_append_right_pc {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

end NoPeerCopyHelpers

namespace Cursor

/-- On any cursor whose `todo` contains neither a peer `T.copy` nor a `T.atomic_add`,
`cutAfterWithPeerCopy` agrees with frozen `Cursor.cutAfter`. -/
theorem cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (h : Macro.anyNestedList PeerCopyCut.isPeerCopyOrAtomicAdd p.todo = Bool.false)
    (f : Expr.Frame) :
    p.cutAfterWithPeerCopy ctx layout f = p.cutAfter ctx layout f := by
  unfold cutAfterWithPeerCopy cutAfterWith cutAfter
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases hrest : p.rest with
    | nil => rfl
    | cons s ss =>
      have hr : noPC p.rest := noPC_dropWhile _ h
      rw [hrest] at hr
      exact resolveCutWithPeerCopy_other _ s ctx.agent layout (noPC_self (noPC_cons.mp hr).1)

/-- Exact agreement of `Cursor.programWithPeerCopy` with frozen `Cursor.program` on any cursor
whose `todo` contains neither a peer `T.copy` nor a `T.atomic_add`. -/
theorem programWithPeerCopy_eq_program_of_noPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Macro.anyNestedList PeerCopyCut.isPeerCopyOrAtomicAdd p.todo = Bool.false) :
    (programWithPeerCopy ctx layout lib).segment (.ok p) =
        (Cursor.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithPeerCopy ctx layout lib).next (.ok p) σ =
        (Cursor.program ctx layout lib).next (.ok p) σ := by
  have hcut : p.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout = p.cutAfter ctx layout :=
    funext fun f => cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy ctx layout h f
  refine ⟨?_, fun σ => ?_⟩
  · show (p.checkedEffectWith Cursor.resolveCutWithPeerCopy ctx layout lib).segment ctx (p.frame (.single default)) =
      (p.checkedEffect ctx layout lib).segment ctx (p.frame (.single default))
    simp only [checkedEffectWith, checkedEffect, hcut]
  · show ((p.effect ctx lib).run (p.frame σ) >>= p.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout).toOption.getD .finish =
      ((p.effect ctx lib).run (p.frame σ) >>= p.cutAfter ctx layout).toOption.getD .finish
    rw [hcut]

end Cursor

namespace Nested

noncomputable abbrev walkWithPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  walkWith Cursor.resolveCutWithPeerCopy ctx layout p lib

noncomputable abbrev programWithPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithPeerCopy ctx layout lib

noncomputable abbrev threadLaunchWithPeerCopy (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a => Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :=
  threadLaunchWith Cursor.resolveCutWithPeerCopy env σ threads body signals floats lib

noncomputable abbrev threadLaunchAtWithPeerCopy (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :=
  threadLaunchAtWith Cursor.resolveCutWithPeerCopy plan env σ threads body signals floats

/-- **SoundAt / FootprintSound, `Nested.programWithPeerCopy`.** -/
theorem programWithPeerCopy_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithPeerCopy ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithPeerCopy hk ha layout pc hs

/-- **FootprintSound, `Nested.threadLaunchAtWithPeerCopy`.** -/
theorem threadLaunchAtWithPeerCopy_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithPeerCopy plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  threadLaunchAtWith_footprints Cursor.resolveCutWithPeerCopy actor pc hs

private theorem checkWithPeerCopy_eq_of_noPC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {r : List Statement}
    (hr : noPC r) :
    checkWith Cursor.resolveCutWithPeerCopy ctx layout p r =
      checkWith Cursor.resolveCut ctx layout p r := by
  funext f
  simp only [checkWith]
  have hres : (resume p r).todo = r := rfl
  have hcut := Cursor.cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy ctx layout
    (p := resume p r) (by rw [hres]; exact hr) f
  rw [Cursor.cutAfterWith_resolveCut]
  rw [show (resume p r).cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout f =
    (resume p r).cutAfter ctx layout f from hcut]

private theorem walkL_eq_of_noPC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K₁ K₂, noPC l → noPC after → K₁ = K₂ →
      walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) l after K₁ lib =
        walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noPC_cons.mp hl
    have hK' : walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) ss after K₁ lib =
        walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) ss after K₂ lib :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K₁ K₂
        hss ha hK
    have hcons : noPC (s :: (ss ++ after)) := noPC_cons.mpr ⟨hs, noPC_append.mpr ⟨hss, ha⟩⟩
    have hchk : checkWith Cursor.resolveCutWithPeerCopy ctx layout p (s :: (ss ++ after)) =
        checkWith Cursor.resolveCut ctx layout p (s :: (ss ++ after)) :=
      checkWithPeerCopy_eq_of_noPC ctx layout p hcons
    show walkS ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) ss after K₁ lib) lib =
      walkS ctx p.signals (checkWith Cursor.resolveCut ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) ss after K₂ lib) lib
    cases s with
    | branch c yes no =>
      simp only [walkS]
      split
      · rw [hchk]
      · split
        · congr 1
          funext v
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noPC_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hno (noPC_append.mpr ⟨hss, ha⟩) hK'
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hyes (noPC_append.mpr ⟨hss, ha⟩) hK'
          | _ => rfl
        · rw [hK']
    | _ =>
      simp only [walkS, plain]
      split
      · rw [hchk]
      · split
        · rfl
        · rw [hK']

private theorem walkL_noPC_out (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K, noPC l → noPC after →
      (∀ f g r, K.run f = .ok (g, r) → noPC r) →
      ∀ f g r,
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) l after K lib).run f =
          .ok (g, r) → noPC r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noPC_cons.mp hl
    have hK' : ∀ f g r,
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) ss after K lib).run f =
          .ok (g, r) → noPC r :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
        hss ha hK
    have hcons : noPC (s :: (ss ++ after)) := noPC_cons.mpr ⟨hs, noPC_append.mpr ⟨hss, ha⟩⟩
    change (walkS ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) s (ss ++ after)
      (walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) ss after K lib) lib).run f =
      .ok (g, r) at hrun
    cases s with
    | branch c yes no =>
      simp only [walkS] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · obtain ⟨v, -, hrun⟩ := Expr.bind_ok hrun
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noPC_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hno (noPC_append.mpr ⟨hss, ha⟩) hK' f g r hrun
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hyes (noPC_append.mpr ⟨hss, ha⟩) hK' f g r hrun
          | _ => cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun
    | _ =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun

/-- Exact agreement of `Nested.programWithPeerCopy` with frozen `Nested.program` on any cursor
whose `todo` contains neither a peer `T.copy` nor a `T.atomic_add`. -/
theorem programWithPeerCopy_eq_program_of_noPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Macro.anyNestedList PeerCopyCut.isPeerCopyOrAtomicAdd p.todo = Bool.false) :
    (programWithPeerCopy ctx layout lib).segment (.ok p) =
        (Nested.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithPeerCopy ctx layout lib).next (.ok p) σ =
        (Nested.program ctx layout lib).next (.ok p) σ := by
  have hwalk : walkWithPeerCopy ctx layout p lib = walkWith Cursor.resolveCut ctx layout p lib := by
    unfold walkWithPeerCopy walkWith
    split
    · congr 1
      apply walkL_eq_of_noPC ctx layout p lib p.todo [] _ _ h noPC_nil
      rw [checkWithPeerCopy_eq_of_noPC ctx layout p noPC_nil]
    · unfold flatWith
      have hcut : p.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout =
          p.cutAfterWith Cursor.resolveCut ctx layout :=
        funext fun f => Cursor.cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy ctx layout h f
      simp only [Cursor.checkedEffectWith, hcut]
  have hresNoPC : ∀ f g r, (walkWithPeerCopy ctx layout p lib).run f = .ok (g, r) → noPC r := by
    intro f g r hr
    unfold walkWithPeerCopy walkWith at hr
    split at hr
    · obtain ⟨g₁, -, hr⟩ := Expr.bind_ok hr
      exact walkL_noPC_out ctx layout p lib p.todo [] _ h noPC_nil
        (fun f g r hleaf => by
          obtain ⟨_, _, hpair⟩ := Walk.map_ok hleaf
          obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
          exact noPC_nil) g₁ g r hr
    · obtain ⟨g₀, -, hpair⟩ := Walk.map_ok hr
      obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
      exact noPC_dropWhile _ h
  rw [← programWith_resolveCut ctx layout lib]
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWithPeerCopy ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (walkWith Cursor.resolveCut ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hwalk]
  · show ((walkWithPeerCopy ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout fr.1).toOption.getD .finish =
      ((walkWith Cursor.resolveCut ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCut ctx layout fr.1).toOption.getD .finish
    cases hw : (walkWithPeerCopy ctx layout p lib).run (p.frame σ) with
    | error _ => rw [← hwalk, hw]; rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hnr := hresNoPC (p.frame σ) g r hw
      rw [← hwalk, hw]
      show ((resume p r).cutAfterWithPeerCopy ctx layout g).toOption.getD .finish =
        ((resume p r).cutAfterWith Cursor.resolveCut ctx layout g).toOption.getD .finish
      rw [Cursor.cutAfterWith_resolveCut,
        Cursor.cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy ctx layout (p := resume p r) hnr g]

end Nested

namespace Unroll

noncomputable abbrev cutInWithPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :=
  cutInWith Cursor.resolveCutWithPeerCopy ctx layout p f

noncomputable abbrev walkWithPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  walkWith Cursor.resolveCutWithPeerCopy ctx layout p lib

noncomputable abbrev programWithPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithPeerCopy ctx layout lib

noncomputable abbrev threadLaunchWithPeerCopy (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) :=
  threadLaunchWith Cursor.resolveCutWithPeerCopy env σ threads body signals floats

noncomputable abbrev threadLaunchLibWithPeerCopy (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :=
  threadLaunchLibWith Cursor.resolveCutWithPeerCopy env σ threads body signals floats lib

/-- **SoundAt / FootprintSound, `Unroll.programWithPeerCopy`.** -/
theorem programWithPeerCopy_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithPeerCopy ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithPeerCopy hk ha layout pc hs

private theorem cutInWithPeerCopy_eq_of_noPC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (h : noPC p.todo) :
    cutInWith Cursor.resolveCutWithPeerCopy ctx layout p f =
      cutInWith Cursor.resolveCut ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWith, cutInWith]
  cases hterm : p.terminal with
  | some _ =>
    rw [Cursor.cutAfterWith_resolveCut]
    exact Cursor.cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy ctx layout h f
  | none =>
    cases htodo : p.todo with
    | nil =>
      rw [Cursor.cutAfterWith_resolveCut]
      exact Cursor.cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy ctx layout h f
    | cons s ss =>
      dsimp only
      cases hu : unitHead? p.signals s with
      | none =>
        rw [Cursor.cutAfterWith_resolveCut]
        exact Cursor.cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy ctx layout h f
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hbody : noPC (Rb ++ t :: S) := by
          have hs0 : Macro.anyNested PeerCopyCut.isPeerCopyOrAtomicAdd s = Bool.false := by
            rw [htodo] at h; exact (noPC_cons.mp h).1
          rw [hspec.1] at hs0
          exact noPC_loop hs0
        have htS : noPC (t :: S) := (noPC_append.mp hbody).2
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, ↓reduceIte]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_pc Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g htS rfl]
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]
              have ht0 : PeerCopyCut.isPeerCopyOrAtomicAdd t = Bool.false :=
                noPC_self (noPC_cons.mp htS).1
              rw [Cursor.resolveCutWithPeerCopy_other _ t ctx.agent layout ht0]

private theorem checkWithPeerCopy_eq_of_noPC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {r : List Statement}
    (hr : noPC r) :
    checkWith Cursor.resolveCutWithPeerCopy ctx layout p r =
      checkWith Cursor.resolveCut ctx layout p r := by
  funext f
  simp only [checkWith]
  rw [cutInWithPeerCopy_eq_of_noPC ctx layout (Nested.resume p r) f hr]

private theorem dynK_noPC_out (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : noPC B) (ha : noPC after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → noPC r)
    (hK : ∀ f g r, K.run f = .ok (g, r) → noPC r) :
    ∀ vs f g r, (dynK ctx p.signals (checkWith res ctx layout p) i B Wb after K vs).run f = .ok (g, r) →
      noPC r
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, hr₁, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynK_noPC_out res ctx layout p i B Wb after K hB ha hWb hK vs
        { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterCont] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨_, _, hpair⟩ := Walk.map_ok h
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hB'
        have htS : noPC (t :: S) := hWb _ _ _ hr₁
        have hB'no : noPC (Rb ++ t :: S) := noPC_append.mpr ⟨noPC_of_replayable hR, htS⟩
        exact noPC_cons.mpr ⟨noPC_unit i v hB'no, noPC_append.mpr ⟨noPC_units i hB vs, ha⟩⟩
      · cases h

private theorem dynamicCells_body {cells signals : List Name} {bs : List Name} {it : Name}
    {args : List Argument} {body B' : List Statement} {l' : LoopForm} {i' : Name}
    (h : dynamicCells? cells signals (.loop bs it args body) = some (l', i', B')) :
    B' = body := by
  simp only [dynamicCells?] at h
  split at h
  · split at h
    · split at h
      · cases h; rfl
      · cases h
    · cases h
  · cases h

private theorem walkL_noPC_out (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K, noPC l → noPC after →
      (∀ f g r, K.run f = .ok (g, r) → noPC r) →
      ∀ f g r,
        (walkL ctx p.signals (checkWith res ctx layout p) l after K lib).run f = .ok (g, r) →
          noPC r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noPC_cons.mp hl
    have hK' : ∀ f g r,
        (walkL ctx p.signals (checkWith res ctx layout p) ss after K lib).run f = .ok (g, r) →
          noPC r :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
        hss ha hK
    have hcons : noPC (s :: (ss ++ after)) := noPC_cons.mpr ⟨hs, noPC_append.mpr ⟨hss, ha⟩⟩
    change (walkS ctx p.signals (checkWith res ctx layout p) s (ss ++ after)
      (walkL ctx p.signals (checkWith res ctx layout p) ss after K lib) lib).run f = .ok (g, r) at hrun
    cases s with
    | branch c yes no =>
      simp only [walkS] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · obtain ⟨v, -, hrun⟩ := Expr.bind_ok hrun
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noPC_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hno (noPC_append.mpr ⟨hss, ha⟩) hK' f g r hrun
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hyes (noPC_append.mpr ⟨hss, ha⟩) hK' f g r hrun
          | _ => cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun
    | loop bs it args body =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · rename_i l' i' B' hdyn
          obtain rfl : body = B' := (dynamicCells_body hdyn).symm
          obtain ⟨vs, -, hrun⟩ := Expr.bind_ok hrun
          have hBno : noPC body := noPC_loop hs
          have hWb : ∀ f g r,
              (walkL ctx p.signals (checkWith res ctx layout p) body []
                (.leaf (checkWith res ctx layout p []) []) lib).run f = .ok (g, r) → noPC r :=
            ih (sizeOf body)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              body rfl [] _ hBno noPC_nil (fun f g r hl' => by
                obtain ⟨_, _, hp⟩ := Walk.map_ok hl'
                obtain ⟨-, rfl⟩ := Prod.mk.inj hp
                exact noPC_nil)
          exact dynK_noPC_out res ctx layout p i' body _ (ss ++ after) _ hBno
            (noPC_append.mpr ⟨hss, ha⟩) hWb hK' vs f g r hrun
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact hK' g₁ g r hrun
    | _ =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · rename_i hdyn; simp [dynamicCells?] at hdyn
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact hK' g₁ g r hrun

private theorem dynK_eq_of_noPC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : noPC B) (ha : noPC after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → noPC r) :
    ∀ vs,
      dynK ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) i B Wb after K vs =
        dynK ctx p.signals (checkWith Cursor.resolveCut ctx layout p) i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    have ih := dynK_eq_of_noPC ctx layout p i B Wb after K hB ha hWb vs
    have hiter : ∀ g r, noPC r →
        iterCont ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p)
          i v (units i B vs ++ after)
          (dynK ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) i B Wb after K vs)
          g r =
        iterCont ctx p.signals (checkWith Cursor.resolveCut ctx layout p)
          i v (units i B vs ++ after)
          (dynK ctx p.signals (checkWith Cursor.resolveCut ctx layout p) i B Wb after K vs)
          g r := by
      intro g r hr
      cases r with
      | nil => exact ih
      | cons t S =>
        simp only [iterCont]
        split
        · apply walk_ext <;> intro f
          · simp only [Walk.cond]
            cases hsc : scopeStop ctx i v f g (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hsc
              have hno : noPC (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                noPC_cons.mpr ⟨noPC_unit i v (noPC_append.mpr ⟨noPC_of_replayable hR, hr⟩),
                  noPC_append.mpr ⟨noPC_units i hB vs, ha⟩⟩
              simp only [bind, Except.bind, Walk.leaf,
                checkWithPeerCopy_eq_of_noPC ctx layout p hno]
          · simp only [Walk.cond, Fx.cond]
            cases hsc : scopeStop ctx i v f g (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hsc
              have hno : noPC (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                noPC_cons.mpr ⟨noPC_unit i v (noPC_append.mpr ⟨noPC_of_replayable hR, hr⟩),
                  noPC_append.mpr ⟨noPC_units i hB vs, ha⟩⟩
              simp only [Walk.leaf, Fx.cond, checkWithPeerCopy_eq_of_noPC ctx layout p hno]
          · simp only [Walk.cond, Fx.cond]
            cases hsc : scopeStop ctx i v f g (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hsc
              have hno : noPC (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                noPC_cons.mpr ⟨noPC_unit i v (noPC_append.mpr ⟨noPC_of_replayable hR, hr⟩),
                  noPC_append.mpr ⟨noPC_units i hB vs, ha⟩⟩
              simp only [Walk.leaf, Fx.cond, checkWithPeerCopy_eq_of_noPC ctx layout p hno]
        · rfl
    apply walk_ext <;> intro f
    · simp only [dynK, scopeW]
      cases hrun : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr =>
        simp only [bind, Except.bind]
        rw [hiter gr.1 gr.2 (hWb _ _ _ hrun)]
    · simp only [dynK, scopeW]
      cases hrun : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr => dsimp only; rw [hiter gr.1 gr.2 (hWb _ _ _ hrun)]
    · simp only [dynK, scopeW]
      cases hrun : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr => dsimp only; rw [hiter gr.1 gr.2 (hWb _ _ _ hrun)]

private theorem walkL_eq_of_noPC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K₁ K₂, noPC l → noPC after → K₁ = K₂ →
      walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) l after K₁ lib =
        walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noPC_cons.mp hl
    have hK' : walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) ss after K₁ lib =
        walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) ss after K₂ lib :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K₁ K₂
        hss ha hK
    have hcons : noPC (s :: (ss ++ after)) := noPC_cons.mpr ⟨hs, noPC_append.mpr ⟨hss, ha⟩⟩
    have hchk : checkWith Cursor.resolveCutWithPeerCopy ctx layout p (s :: (ss ++ after)) =
        checkWith Cursor.resolveCut ctx layout p (s :: (ss ++ after)) :=
      checkWithPeerCopy_eq_of_noPC ctx layout p hcons
    show walkS ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) ss after K₁ lib) lib =
      walkS ctx p.signals (checkWith Cursor.resolveCut ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) ss after K₂ lib) lib
    cases s with
    | branch c yes no =>
      simp only [walkS]
      split
      · rw [hchk]
      · split
        · congr 1
          funext v
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noPC_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hno (noPC_append.mpr ⟨hss, ha⟩) hK'
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hyes (noPC_append.mpr ⟨hss, ha⟩) hK'
          | _ => rfl
        · rw [hK']
    | loop bs it args body =>
      simp only [walkS, plain]
      split
      · rw [hchk]
      · split
        · rename_i l' i' B' hdyn
          obtain rfl : body = B' := (dynamicCells_body hdyn).symm
          have hBno : noPC body := noPC_loop hs
          have hWbEq : walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p)
              body [] (.leaf (checkWith Cursor.resolveCutWithPeerCopy ctx layout p []) []) lib =
            walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p)
              body [] (.leaf (checkWith Cursor.resolveCut ctx layout p []) []) lib := by
            apply ih (sizeOf body)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              body rfl [] _ _ hBno noPC_nil
            rw [checkWithPeerCopy_eq_of_noPC ctx layout p noPC_nil]
          have hWbOut : ∀ f g r,
              (walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) body []
                (.leaf (checkWith Cursor.resolveCut ctx layout p []) []) lib).run f = .ok (g, r) →
                noPC r :=
            walkL_noPC_out Cursor.resolveCut ctx layout p lib body [] _ hBno noPC_nil
              (fun f g r hl' => by
                obtain ⟨_, _, hp⟩ := Walk.map_ok hl'
                obtain ⟨-, rfl⟩ := Prod.mk.inj hp
                exact noPC_nil)
          rw [hWbEq, hK']
          congr 1
          funext vs
          exact dynK_eq_of_noPC ctx layout p i' body _ (ss ++ after) _ hBno
            (noPC_append.mpr ⟨hss, ha⟩) hWbOut vs
        · split
          · rfl
          · rw [hK']
    | _ =>
      simp only [walkS, plain]
      split
      · rw [hchk]
      · split
        · rename_i hdyn; simp [dynamicCells?] at hdyn
        · split
          · rfl
          · rw [hK']

/-- Exact agreement of `Unroll.programWithPeerCopy` with frozen `Unroll.program` on any cursor
whose `todo` contains neither a peer `T.copy` nor a `T.atomic_add`. -/
theorem programWithPeerCopy_eq_program_of_noPeerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Macro.anyNestedList PeerCopyCut.isPeerCopyOrAtomicAdd p.todo = Bool.false) :
    (programWithPeerCopy ctx layout lib).segment (.ok p) =
        (Unroll.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithPeerCopy ctx layout lib).next (.ok p) σ =
        (Unroll.program ctx layout lib).next (.ok p) σ := by
  have hwalk : walkWithPeerCopy ctx layout p lib = walkWith Cursor.resolveCut ctx layout p lib := by
    unfold walkWithPeerCopy walkWith
    split
    · congr 1
      apply walkL_eq_of_noPC ctx layout p lib p.todo [] _ _ h noPC_nil
      rw [checkWithPeerCopy_eq_of_noPC ctx layout p noPC_nil]
    · unfold Nested.flatWith
      have hcut : p.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout =
          p.cutAfterWith Cursor.resolveCut ctx layout :=
        funext fun f => Cursor.cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy ctx layout h f
      simp only [Cursor.checkedEffectWith, hcut]
  have hresNoPC : ∀ f g r, (walkWithPeerCopy ctx layout p lib).run f = .ok (g, r) → noPC r := by
    intro f g r hr
    unfold walkWithPeerCopy walkWith at hr
    split at hr
    · obtain ⟨g₁, -, hr⟩ := Expr.bind_ok hr
      exact walkL_noPC_out Cursor.resolveCutWithPeerCopy ctx layout p lib p.todo [] _ h noPC_nil
        (fun f g r hleaf => by
          obtain ⟨_, _, hpair⟩ := Walk.map_ok hleaf
          obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
          exact noPC_nil) g₁ g r hr
    · obtain ⟨g₀, -, hpair⟩ := Walk.map_ok hr
      obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
      exact noPC_dropWhile _ h
  rw [← programWith_resolveCut ctx layout lib]
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWithPeerCopy ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (walkWith Cursor.resolveCut ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hwalk]
  · show ((walkWithPeerCopy ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWith Cursor.resolveCutWithPeerCopy ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((walkWith Cursor.resolveCut ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWith Cursor.resolveCut ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
    cases hw : (walkWithPeerCopy ctx layout p lib).run (p.frame σ) with
    | error _ => rw [← hwalk, hw]; rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hnr := hresNoPC (p.frame σ) g r hw
      rw [← hwalk, hw]
      show (cutInWith Cursor.resolveCutWithPeerCopy ctx layout (Nested.resume p r) g).toOption.getD .finish =
        (cutInWith Cursor.resolveCut ctx layout (Nested.resume p r) g).toOption.getD .finish
      rw [cutInWithPeerCopy_eq_of_noPC ctx layout (Nested.resume p r) g hnr]

end Unroll

/-! ## Axiom Cleanliness Audit -/

#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.reserved_stepName
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.reserved_valueName
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.clear_clear
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.clear_bindState
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.stepOf_bindState
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.lookup_value_bindState
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.owner_lt
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.mem_elems
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.owner_of_dvd
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.mem_elems_of_dvd
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.elems_disjoint
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.elems_complete
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.elems_lt
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.elems_empty_of_ge_chunks
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.elems_nodup
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.elems_pairwise_lt
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.supported_of_chunk
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.isContiguous_iff
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.disjoint_iff
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.row_args
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.atomic_add_row_unscoped
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.step_nil
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.step_load
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.step_store
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.step_cases
#axiomsClean VeriTile.TileLang.Scale.PeerCopyCut.step_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.site_peerCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.site_atomicAdd
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithPeerCopy_peerCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithPeerCopy_atomic_add_refused
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithPeerCopy_atomic_add_assign_refused
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithPeerCopy_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.peerCopyPlan_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.peerCopyPlan_invariants
#axiomsClean VeriTile.TileLang.Scale.Cursor.peerCopyPlan_disjoint
#axiomsClean VeriTile.TileLang.Scale.Cursor.peerCopyPlan_noRemotePe_not_ok
#axiomsClean VeriTile.TileLang.Scale.Cursor.peerCopyPlan_noRemotePe_refused
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePeerCopy_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePeerCopy_nonThread
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePeerCopy_noRemotePe_not_ok
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePeerCopy_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePeerCopy_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePeerCopy_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePeerCopy_scoped
#axiomsClean VeriTile.TileLang.Scale.Cursor.peerCopy_pair
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithPeerCopy_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithPeerCopy_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithPeerCopy_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithPeerCopy_eq_cutAfter_of_noPeerCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithPeerCopy_eq_program_of_noPeerCopy
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithPeerCopy_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithPeerCopy_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithPeerCopy_eq_program_of_noPeerCopy
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithPeerCopy_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithPeerCopy_eq_program_of_noPeerCopy

end VeriTile.TileLang.Scale
