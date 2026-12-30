import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.UnifiedScaleUnrollAgreement
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! TileScale (#2596): Concrete positive witnesses and exact counterexample / separation theorems
for `VeriTile.TileLang.Scale.UnifiedScaleUnrollAgreement`:

- **Positive agreement witnesses (segment & next equality across frozen + every landed cut)**:
  1. Frozen `Unroll.program`: `T.serial(2)` loop enclosing a branch + frozen `T.st` via
     `UnifiedScaleLaunch.unrollProgramWithScale_eq_program`.
  2. `BlockTransferProgram` (`Unroll.programWithBlockTransfer`): `T.serial(2)` loop enclosing
     both `T.put_block` and `T.get_block` via `UnifiedScaleLaunch.unrollProgramWithScale_eq_blockTransfer`.
  3. `FenceSysCut` (`Unroll.programWithFenceSys`): `T.serial(2)` loop enclosing `T.fence_sys()`
     and `T.fence_gpu()` via `UnifiedScaleLaunch.unrollProgramWithScale_eq_fenceSys`.
  4. `PeerCopyCut` (`Unroll.programWithPeerCopy`): `T.serial(2)` loop enclosing peer-keyword
     `T.copy(dst_pe=peer_rank)` and statement-form `T.atomic_add(...)` via
     `UnifiedScaleLaunch.unrollProgramWithScale_eq_peerCopy`.
  5. `PutBlockCut` (`Unroll.programWithPutBlock`): top-level `T.put_block` alongside a
     `T.serial(2)` loop enclosing a frozen `T.st` via `UnifiedScaleLaunch.unrollProgramWithScale_eq_putBlock`.
  6. `GetBlockCut` (`Unroll.programWithGetBlock`): top-level `T.get_block` alongside a
     `T.serial(2)` loop enclosing a frozen `T.st` via `UnifiedScaleLaunch.unrollProgramWithScale_eq_getBlock`.
  7. `GetWarpCut` (`Unroll.programWithGetWarp`): top-level `T.get_warp` alongside a
     `T.serial(2)` loop enclosing a frozen `T.st` via `UnifiedScaleLaunch.unrollProgramWithScale_eq_getWarp`.
  8. `Uint32GuardCut` (`Nested.programWithUint32Guard`): `T.atom_add` + explicit
     `T.Cast(T.int32, val[0]) == 3` branch guard + `T.st` via
     `UnifiedScaleLaunch.nestedProgramWithScale_eq_uint32Guard`.
- **Exact counterexample / separation theorems (proving every side condition is sharp)**:
  1. `counterexample_putBlock_in_loop_diverges`: unit-iteration `T.serial` loop enclosing a
     1-element `T.put_block` diverges in `.next` continuation (`unrollProgramWithScale` returns
     `.ok _` via `exitAtWithBlockTransfer`, while `Unroll.programWithPutBlock` returns
     `.error Unroll.scopeRefusal` via strict `exitAt`).
  2. `counterexample_getBlock_in_loop_diverges`: unit-iteration `T.serial` loop enclosing a
     1-element `T.get_block` diverges in `.next` continuation (`unrollProgramWithScale` returns
     `.ok _`, while `Unroll.programWithGetBlock` returns `.error Unroll.scopeRefusal`).
  3. `counterexample_getWarp_in_loop_diverges`: unit-iteration `T.serial` loop enclosing a
     4-element `T.get_warp` diverges in `.next` continuation (`unrollProgramWithScale` returns
     `.ok _`, while `Unroll.programWithGetWarp` returns `.error Unroll.scopeRefusal`).
  4. `counterexample_peerCopy_atomicAdd_assign_diverges`: assignment-form
     `old = T.atomic_add(sig_u32[0], 1)` diverges in both `cutIn` (`PeerCopyCut.atomicAddRefusal`
     vs `.ok .finish`) and `segment` (`reads = ∅` vs reading `sig_u32[0]`), because
     `Cursor.siteWithScale` classifies assignment-form `T.atomic_add` as a cut site whereas frozen
     `Cursor.site` (used by `Unroll.programWithPeerCopy`) does not. -/

namespace VeriTile.Tests.TileScaleUnifiedUnrollAgreement
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

/-! ## Shared Fixtures -/

private def cta1 : Cta := ⟨1, [0]⟩
private def cta0 : Cta := ⟨0, [0]⟩

private def threadWorker (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta := cta1 },
    some (t / 32, t)⟩

private def worker0 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta := cta0 },
    some (0, 0)⟩

private def int32Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32
private def u32Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def globalBuf (rank : Nat) (name : String) (shape : List Nat) (dtype : TileDType) :
    Expr.Scalar :=
  .region ⟨⟨.global rank, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def addr1 (b : Name) (i : Value) : Value :=
  .call `T.address_of [.pos (.index b [.atIndex i])]

private def baseFrame (threads : Nat := 32) : Expr.Frame :=
  { memory := .single default,
    fixed := [`peer_rank],
    floats := none,
    names :=
      [(SyncCut.threadsName, Expr.Scalar.integer threads),
       (MemCut.ranksName, .integer 4),
       (`peer_rank, .integer 2),
       (`a, globalBuf 1 "a" [64] .int),
       (`b, globalBuf 1 "b" [64] .int),
       (`c, globalBuf 1 "c" [64] .int),
       (`signal_buf, globalBuf 1 "signal_buf" [4] .int),
       (`sig_u32, globalBuf 1 "sig_u32" [4] .nat)] }

private def putBlockStmt (src dst : Name) (s d n : Nat) : Statement :=
  .invoke `T.put_block
    [.pos (addr1 src (.integer s)), .pos (addr1 dst (.integer d)),
     .pos (.integer n), .keyword `dst_pe (.ident `peer_rank)]

private def getBlockStmt (src dst : Name) (s d n : Nat) : Statement :=
  .invoke `T.get_block
    [.pos (addr1 src (.integer s)), .pos (addr1 dst (.integer d)),
     .pos (.integer n), .keyword `src_pe (.ident `peer_rank)]

private def getWarpStmt (src dst : Name) (s d n : Nat) : Statement :=
  .invoke `T.get_warp
    [.pos (addr1 src (.integer s)), .pos (addr1 dst (.integer d)),
     .pos (.integer n), .keyword `src_pe (.ident `peer_rank)]

private def peerCopyDstStmt (src dst : Name) (s d n : Nat) : Statement :=
  .invoke `T.copy
    [.pos (.index src [.slice (some (.integer s)) (some (.integer (s + n)))]),
     .pos (.index dst [.slice (some (.integer d)) (some (.integer (d + n)))]),
     .keyword `dst_pe (.ident `peer_rank)]

private def fenceSysStmt : Statement := .invoke `T.fence_sys []
private def fenceGpuStmt : Statement := .invoke `T.fence_gpu []

private def frozenStStmt : Statement :=
  .invoke `T.st
    [.pos (.index `signal_buf [.atIndex (.integer 0)]),
     .pos (.integer 1),
     .keyword `scope (.string "gpu"),
     .keyword `sem (.string "release")]

private def atomicAddInvokeStmt : Statement :=
  .invoke `T.atomic_add
    [.pos (.index `sig_u32 [.atIndex (.integer 0)]), .pos (.integer 1)]

private def atomicAddAssignStmt : Statement :=
  .assign (.variable `old)
    (.call `T.atomic_add
      [.pos (.index `sig_u32 [.atIndex (.integer 0)]), .pos (.integer 1)])

private def z1Stmt : Statement := .assign (.variable `z) (.integer 1)

private def stepContinuation (n : Next (Except String Cursor))
    (res : List (Option MemCell)) : Option (Except String Cursor) :=
  match n with
  | .emitGroup _ [] k => some (k res)
  | _ => none

/-! ## 1. Positive Agreement Witnesses (Frozen + All Landed Cuts) -/

private def frozenLoopBody : List Statement :=
  [z1Stmt,
   .loop [`i] `T.serial [.pos (.integer 2)]
     [.branch (.boolean Bool.true) [frozenStStmt] []]]

/-- Exact `Unroll` agreement with frozen `Unroll.program` on a `T.serial(2)` loop enclosing a
branch and a frozen `T.st` site. -/
theorem pos_agree_frozen_unroll :
    let c := Cursor.start (baseFrame 1) frozenLoopBody [`signal_buf]
    (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment (.ok c) =
      (Unroll.program (threadWorker 0) int32Layout).segment (.ok c) ∧
    ∀ σ, (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next (.ok c) σ =
      (Unroll.program (threadWorker 0) int32Layout).next (.ok c) σ := by
  refine UnifiedScaleLaunch.unrollProgramWithScale_eq_program (threadWorker 0) int32Layout (hp := ?_)
  exact ⟨⟨rfl, rfl⟩, ⟨⟨⟨rfl, rfl⟩, ⟨⟨⟨rfl, rfl⟩, ⟨⟨rfl, rfl⟩, trivial⟩, trivial⟩, trivial⟩⟩, trivial⟩⟩

private def blockTransferLoopBody : List Statement :=
  [.loop [`i] `T.serial [.pos (.integer 2)]
     [putBlockStmt `a `b 0 0 1, getBlockStmt `b `c 0 0 1]]

/-- Exact `Unroll` agreement with `Unroll.programWithBlockTransfer` on a `T.serial(2)` loop
enclosing both `T.put_block` and `T.get_block`. -/
theorem pos_agree_blockTransfer_unroll_loop :
    let c := Cursor.start (baseFrame 1) blockTransferLoopBody [`signal_buf]
    (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment (.ok c) =
      (Unroll.programWithBlockTransfer (threadWorker 0) int32Layout).segment (.ok c) ∧
    ∀ σ, (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next (.ok c) σ =
      (Unroll.programWithBlockTransfer (threadWorker 0) int32Layout).next (.ok c) σ := by
  refine UnifiedScaleLaunch.unrollProgramWithScale_eq_blockTransfer (threadWorker 0) int32Layout (hp := ?_)
  exact ⟨⟨⟨rfl, rfl⟩, ⟨⟨rfl, rfl⟩, ⟨rfl, rfl⟩, trivial⟩⟩, trivial⟩

private def fenceSysLoopBody : List Statement :=
  [.loop [`i] `T.serial [.pos (.integer 2)] [fenceSysStmt, fenceGpuStmt]]

/-- Exact `Unroll` agreement with `Unroll.programWithFenceSys` on a `T.serial(2)` loop enclosing
`T.fence_sys()` and `T.fence_gpu()`. -/
theorem pos_agree_fenceSys_unroll_loop :
    let c := Cursor.start (baseFrame 1) fenceSysLoopBody [`signal_buf]
    (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment (.ok c) =
      (Unroll.programWithFenceSys (threadWorker 0) int32Layout).segment (.ok c) ∧
    ∀ σ, (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next (.ok c) σ =
      (Unroll.programWithFenceSys (threadWorker 0) int32Layout).next (.ok c) σ := by
  refine UnifiedScaleLaunch.unrollProgramWithScale_eq_fenceSys (threadWorker 0) int32Layout (hp := ?_)
  exact ⟨⟨⟨rfl, rfl⟩, ⟨⟨rfl, rfl⟩, ⟨rfl, rfl⟩, trivial⟩⟩, trivial⟩

private def peerCopyLoopBody : List Statement :=
  [.loop [`i] `T.serial [.pos (.integer 2)] [peerCopyDstStmt `a `b 0 0 4],
   atomicAddInvokeStmt]

/-- Exact `Unroll` agreement with `Unroll.programWithPeerCopy` on a `T.serial(2)` loop enclosing
peer-keyword `T.copy` followed by statement-form `T.atomic_add`. -/
theorem pos_agree_peerCopy_unroll_loop :
    let c := Cursor.start (baseFrame 1) peerCopyLoopBody [`signal_buf]
    (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment (.ok c) =
      (Unroll.programWithPeerCopy (threadWorker 0) int32Layout).segment (.ok c) ∧
    ∀ σ, (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next (.ok c) σ =
      (Unroll.programWithPeerCopy (threadWorker 0) int32Layout).next (.ok c) σ := by
  refine UnifiedScaleLaunch.unrollProgramWithScale_eq_peerCopy (threadWorker 0) int32Layout (hp := ?_)
  exact ⟨⟨⟨rfl, rfl⟩, ⟨⟨rfl, rfl⟩, trivial⟩⟩, ⟨⟨rfl, rfl⟩, trivial⟩⟩

private def putBlockNoLoopBody : List Statement :=
  [putBlockStmt `a `b 0 0 1,
   .loop [`i] `T.serial [.pos (.integer 2)] [frozenStStmt]]

/-- Exact `Unroll` agreement with `Unroll.programWithPutBlock` on a top-level `T.put_block`
followed by a `T.serial(2)` loop around a frozen `T.st` site. -/
theorem pos_agree_putBlock_unroll_noLoop :
    let c := Cursor.start (baseFrame 1) putBlockNoLoopBody [`signal_buf]
    (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment (.ok c) =
      (Unroll.programWithPutBlock (threadWorker 0) int32Layout).segment (.ok c) ∧
    ∀ σ, (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next (.ok c) σ =
      (Unroll.programWithPutBlock (threadWorker 0) int32Layout).next (.ok c) σ := by
  refine UnifiedScaleLaunch.unrollProgramWithScale_eq_putBlock (threadWorker 0) int32Layout
    (hp := ?_) (hnoLoop := rfl)
  exact ⟨⟨rfl, rfl⟩, ⟨⟨⟨rfl, rfl⟩, ⟨⟨rfl, rfl⟩, trivial⟩⟩, trivial⟩⟩

private def getBlockNoLoopBody : List Statement :=
  [getBlockStmt `a `b 0 0 1,
   .loop [`i] `T.serial [.pos (.integer 2)] [frozenStStmt]]

/-- Exact `Unroll` agreement with `Unroll.programWithGetBlock` on a top-level `T.get_block`
followed by a `T.serial(2)` loop around a frozen `T.st` site. -/
theorem pos_agree_getBlock_unroll_noLoop :
    let c := Cursor.start (baseFrame 1) getBlockNoLoopBody [`signal_buf]
    (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment (.ok c) =
      (Unroll.programWithGetBlock (threadWorker 0) int32Layout).segment (.ok c) ∧
    ∀ σ, (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next (.ok c) σ =
      (Unroll.programWithGetBlock (threadWorker 0) int32Layout).next (.ok c) σ := by
  refine UnifiedScaleLaunch.unrollProgramWithScale_eq_getBlock (threadWorker 0) int32Layout
    (hp := ?_) (hnoLoop := rfl)
  exact ⟨⟨rfl, rfl⟩, ⟨⟨⟨rfl, rfl⟩, ⟨⟨rfl, rfl⟩, trivial⟩⟩, trivial⟩⟩

private def getWarpNoLoopBody : List Statement :=
  [getWarpStmt `a `b 0 0 4,
   .loop [`i] `T.serial [.pos (.integer 2)] [frozenStStmt]]

/-- Exact `Unroll` agreement with `Unroll.programWithGetWarp` on a top-level `T.get_warp`
followed by a `T.serial(2)` loop around a frozen `T.st` site. -/
theorem pos_agree_getWarp_unroll_noLoop :
    let c := Cursor.start (baseFrame 32) getWarpNoLoopBody [`signal_buf]
    (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment (.ok c) =
      (Unroll.programWithGetWarp (threadWorker 0) int32Layout).segment (.ok c) ∧
    ∀ σ, (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next (.ok c) σ =
      (Unroll.programWithGetWarp (threadWorker 0) int32Layout).next (.ok c) σ := by
  refine UnifiedScaleLaunch.unrollProgramWithScale_eq_getWarp (threadWorker 0) int32Layout
    (hp := ?_) (hnoLoop := rfl)
  exact ⟨⟨rfl, rfl⟩, ⟨⟨⟨rfl, rfl⟩, ⟨⟨rfl, rfl⟩, trivial⟩⟩, trivial⟩⟩

private def u32GuardBody : List Statement :=
  [.branch
     (.binary .eq
       (.call `T.Cast [.pos (.ident `T.int32), .pos (.index `val [.atIndex (.integer 0)])])
       (.integer 3))
     [frozenStStmt] []]

/-- Exact `Nested` agreement with `Nested.programWithUint32Guard` on an explicit
`uint32 -> int32` cast branch guard enclosing a frozen `T.st` site. -/
theorem pos_agree_uint32Guard_nested :
    let c := Cursor.start (baseFrame 1) u32GuardBody [`signal_buf]
    (UnifiedScaleLaunch.nestedProgramWithScale worker0 u32Layout).segment (.ok c) =
      (Nested.programWithUint32Guard worker0 u32Layout).segment (.ok c) ∧
    ∀ σ, (UnifiedScaleLaunch.nestedProgramWithScale worker0 u32Layout).next (.ok c) σ =
      (Nested.programWithUint32Guard worker0 u32Layout).next (.ok c) σ := by
  refine UnifiedScaleLaunch.nestedProgramWithScale_eq_uint32Guard worker0 u32Layout (hp := ?_)
  exact ⟨⟨rfl, ⟨rfl, trivial⟩, trivial⟩, trivial⟩

/-! ## 2. Exact Counterexample / Separation Theorems (All Four Divergence Points) -/

private def putBlockUnitCursor : Cursor :=
  Cursor.start (baseFrame 1) [Unroll.unit `i 0 [putBlockStmt `a `b 0 0 1]] [`signal_buf]

/-- **Counterexample 1 (`PutBlockCut` inside a `T.serial` loop):**
On a unit-iteration `T.serial` loop enclosing a 1-element `T.put_block`:
- `unrollProgramWithScale` widens DL-123 via `Unroll.exitAtWithBlockTransfer` so the post-load
  continuation succeeds (`.isOk = true`, preserving `PutCut.reserved` progress bindings).
- `Unroll.programWithPutBlock` uses strict `Unroll.exitAt` so the post-load continuation fails
  with `.error Unroll.scopeRefusal`.
Hence `(unrollProgramWithScale ...).next (.ok p) σ ≠ (Unroll.programWithPutBlock ...).next (.ok p) σ`. -/
theorem counterexample_putBlock_in_loop_diverges :
    let σ : DistState := .single default
    let nScale := (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next
      (.ok putBlockUnitCursor) σ
    let nPut := (Unroll.programWithPutBlock (threadWorker 0) int32Layout).next
      (.ok putBlockUnitCursor) σ
    (stepContinuation nScale [some (.of .int 42)]).map Except.isOk = some Bool.true ∧
    stepContinuation nPut [some (.of .int 42)] = some (.error Unroll.scopeRefusal) ∧
    nScale ≠ nPut := by
  have h1 : (stepContinuation
      ((UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next
        (.ok putBlockUnitCursor) (.single default))
      [some (.of .int 42)]).map Except.isOk = some Bool.true := by
    rfl'
  have h2 : stepContinuation
      ((Unroll.programWithPutBlock (threadWorker 0) int32Layout).next
        (.ok putBlockUnitCursor) (.single default))
      [some (.of .int 42)] = some (.error Unroll.scopeRefusal) := by
    rfl'
  refine ⟨h1, h2, fun heq => ?_⟩
  rw [heq, h2] at h1
  cases h1

private def getBlockUnitCursor : Cursor :=
  Cursor.start (baseFrame 1) [Unroll.unit `i 0 [getBlockStmt `a `b 0 0 1]] [`signal_buf]

/-- **Counterexample 2 (`GetBlockCut` inside a `T.serial` loop):**
On a unit-iteration `T.serial` loop enclosing a 1-element `T.get_block`:
- `unrollProgramWithScale` widens DL-123 via `Unroll.exitAtWithBlockTransfer` so the post-load
  continuation succeeds (`.isOk = true`).
- `Unroll.programWithGetBlock` uses strict `Unroll.exitAt` so the post-load continuation fails
  with `.error Unroll.scopeRefusal`.
Hence `(unrollProgramWithScale ...).next (.ok p) σ ≠ (Unroll.programWithGetBlock ...).next (.ok p) σ`. -/
theorem counterexample_getBlock_in_loop_diverges :
    let σ : DistState := .single default
    let nScale := (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next
      (.ok getBlockUnitCursor) σ
    let nGet := (Unroll.programWithGetBlock (threadWorker 0) int32Layout).next
      (.ok getBlockUnitCursor) σ
    (stepContinuation nScale [some (.of .int 42)]).map Except.isOk = some Bool.true ∧
    stepContinuation nGet [some (.of .int 42)] = some (.error Unroll.scopeRefusal) ∧
    nScale ≠ nGet := by
  have h1 : (stepContinuation
      ((UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next
        (.ok getBlockUnitCursor) (.single default))
      [some (.of .int 42)]).map Except.isOk = some Bool.true := by
    rfl'
  have h2 : stepContinuation
      ((Unroll.programWithGetBlock (threadWorker 0) int32Layout).next
        (.ok getBlockUnitCursor) (.single default))
      [some (.of .int 42)] = some (.error Unroll.scopeRefusal) := by
    rfl'
  refine ⟨h1, h2, fun heq => ?_⟩
  rw [heq, h2] at h1
  cases h1

private def getWarpUnitCursor : Cursor :=
  Cursor.start (baseFrame 32) [Unroll.unit `i 0 [getWarpStmt `a `b 0 0 4]] [`signal_buf]

/-- **Counterexample 3 (`GetWarpCut` inside a `T.serial` loop):**
On a unit-iteration `T.serial` loop enclosing a 4-element `T.get_warp`:
- `unrollProgramWithScale` widens DL-123 via `Unroll.exitAtWithBlockTransfer` so the post-load
  continuation succeeds (`.isOk = true`).
- `Unroll.programWithGetWarp` uses strict `Unroll.exitAt` so the post-load continuation fails
  with `.error Unroll.scopeRefusal`.
Hence `(unrollProgramWithScale ...).next (.ok p) σ ≠ (Unroll.programWithGetWarp ...).next (.ok p) σ`. -/
theorem counterexample_getWarp_in_loop_diverges :
    let σ : DistState := .single default
    let nScale := (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next
      (.ok getWarpUnitCursor) σ
    let nWarp := (Unroll.programWithGetWarp (threadWorker 0) int32Layout).next
      (.ok getWarpUnitCursor) σ
    (stepContinuation nScale [some (.of .int 42)]).map Except.isOk = some Bool.true ∧
    stepContinuation nWarp [some (.of .int 42)] = some (.error Unroll.scopeRefusal) ∧
    nScale ≠ nWarp := by
  have h1 : (stepContinuation
      ((UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).next
        (.ok getWarpUnitCursor) (.single default))
      [some (.of .int 42)]).map Except.isOk = some Bool.true := by
    rfl'
  have h2 : stepContinuation
      ((Unroll.programWithGetWarp (threadWorker 0) int32Layout).next
        (.ok getWarpUnitCursor) (.single default))
      [some (.of .int 42)] = some (.error Unroll.scopeRefusal) := by
    rfl'
  refine ⟨h1, h2, fun heq => ?_⟩
  rw [heq, h2] at h1
  cases h1

private def atomicAddAssignCursor : Cursor :=
  Cursor.start (baseFrame 1) [atomicAddAssignStmt] [`signal_buf]

private def sigU32Addr0 : Addr := ⟨.global 1, ⟨"sig_u32"⟩, 0⟩

/-- **Counterexample 4 (`PeerCopyCut` on assignment-form `old = T.atomic_add(...)`):**
- `Cursor.siteWithScale` classifies `.assign _ (.call `T.atomic_add _)` as a cut site (`true`),
  so `Unroll.cutInWithTable landedScaleTable` returns `.error PeerCopyCut.atomicAddRefusal` and
  `(unrollProgramWithScale ...).segment (.ok p).reads σ` is `∅`.
- Frozen `Cursor.site` (used by `Unroll.programWithPeerCopy`) classifies it as non-site (`false`),
  so `Unroll.cutInWithPeerCopy` sees an empty cut tail (`p.rest = []`) and returns `.ok .finish`,
  while `(Unroll.programWithPeerCopy ...).segment (.ok p).reads σ` reads `sig_u32[0]`.
Hence both `cutIn` and `segment` diverge. -/
theorem counterexample_peerCopy_atomicAdd_assign_diverges :
    let σ : DistState := .single default
    let f := atomicAddAssignCursor.frame σ
    Unroll.cutInWithTable UnifiedScaleLaunch.landedScaleTable (threadWorker 0) int32Layout
        atomicAddAssignCursor f = .error PeerCopyCut.atomicAddRefusal ∧
    Unroll.cutInWithPeerCopy (threadWorker 0) int32Layout atomicAddAssignCursor f = .ok .finish ∧
    sigU32Addr0 ∉
      ((UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment
        (.ok atomicAddAssignCursor)).reads σ ∧
    sigU32Addr0 ∈
      ((Unroll.programWithPeerCopy (threadWorker 0) int32Layout).segment
        (.ok atomicAddAssignCursor)).reads σ ∧
    (UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment
        (.ok atomicAddAssignCursor) ≠
      (Unroll.programWithPeerCopy (threadWorker 0) int32Layout).segment
        (.ok atomicAddAssignCursor) := by
  have hcut1 :
      Unroll.cutInWithTable UnifiedScaleLaunch.landedScaleTable (threadWorker 0) int32Layout
        atomicAddAssignCursor (atomicAddAssignCursor.frame (.single default)) =
      .error PeerCopyCut.atomicAddRefusal := by
    rfl'
  have hcut2 :
      Unroll.cutInWithPeerCopy (threadWorker 0) int32Layout
        atomicAddAssignCursor (atomicAddAssignCursor.frame (.single default)) = .ok .finish := by
    rfl'
  have hnotIn : sigU32Addr0 ∉
      ((UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment
        (.ok atomicAddAssignCursor)).reads (.single default) := by
    have hflat : Unroll.walkWithTable UnifiedScaleLaunch.landedScaleTable (threadWorker 0)
        int32Layout atomicAddAssignCursor =
      Nested.flatWithTable UnifiedScaleLaunch.landedScaleTable (threadWorker 0) int32Layout
        atomicAddAssignCursor := rfl
    have hloc : atomicAddAssignCursor.localPrefixWithTable UnifiedScaleLaunch.landedScaleTable =
        .ok [] := rfl
    have hreads :
        ((UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment
          (.ok atomicAddAssignCursor)).reads (.single default) =
        (atomicAddAssignCursor.checkedEffectWithTable UnifiedScaleLaunch.landedScaleTable
          (threadWorker 0) int32Layout).reads (atomicAddAssignCursor.frame (.single default)) := by
      simp only [UnifiedScaleLaunch.unrollProgramWithScale, Unroll.programWithTable, hflat,
        Walk.fx, Fx.segment, Nested.flatWithTable]
      rfl
    rw [hreads]
    unfold Cursor.checkedEffectWithTable Cursor.effectWithTable
    rw [hloc]
    simp only [LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond, stmtsFx, atomicAddAssignCursor,
      Cursor.start, Cursor.frame, Set.mem_union, Set.mem_empty_iff_false, false_or]
    split <;> (try split) <;> simp
  have hcell : Expr.indexCell (atomicAddAssignCursor.frame (.single default)) `sig_u32
      [.atIndex (.integer 0)] = {sigU32Addr0} := by
    rfl'
  have hIn : sigU32Addr0 ∈
      ((Unroll.programWithPeerCopy (threadWorker 0) int32Layout).segment
        (.ok atomicAddAssignCursor)).reads (.single default) := by
    have hflat : Unroll.walkWith Cursor.resolveCutWithPeerCopy (threadWorker 0) int32Layout
        atomicAddAssignCursor =
      Nested.flatWith Cursor.resolveCutWithPeerCopy (threadWorker 0) int32Layout
        atomicAddAssignCursor := rfl
    have hreads :
        ((Unroll.programWithPeerCopy (threadWorker 0) int32Layout).segment
          (.ok atomicAddAssignCursor)).reads (.single default) =
        (atomicAddAssignCursor.checkedEffectWith Cursor.resolveCutWithPeerCopy (threadWorker 0)
          int32Layout).reads (atomicAddAssignCursor.frame (.single default)) := by
      simp only [Unroll.programWithPeerCopy, Unroll.programWith, hflat, Walk.fx, Fx.segment,
        Nested.flatWith]
      rfl
    rw [hreads]
    simp only [Cursor.checkedEffectWith, Cursor.effect, LocalWord.writeback, Fx.seq, Fx.ok,
      atomicAddAssignCursor, atomicAddAssignStmt, Cursor.start, Cursor.frame, Set.mem_union]
    refine Or.inl (Or.inr (Or.inl (Or.inl (Or.inr ?_))))
    change sigU32Addr0 ∈ Expr.indexCell (atomicAddAssignCursor.frame (.single default)) `sig_u32
      [.atIndex (.integer 0)]
    rw [hcell]
    rfl
  refine ⟨hcut1, hcut2, hnotIn, hIn, fun heq => ?_⟩
  rw [heq] at hnotIn
  exact hnotIn hIn

/-! ## 3. Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.pos_agree_frozen_unroll
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.pos_agree_blockTransfer_unroll_loop
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.pos_agree_fenceSys_unroll_loop
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.pos_agree_peerCopy_unroll_loop
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.pos_agree_putBlock_unroll_noLoop
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.pos_agree_getBlock_unroll_noLoop
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.pos_agree_getWarp_unroll_noLoop
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.pos_agree_uint32Guard_nested
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_putBlock_in_loop_diverges
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_getBlock_in_loop_diverges
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_getWarp_in_loop_diverges
#axiomsClean VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_peerCopy_atomicAdd_assign_diverges

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_program:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_program

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_blockTransfer:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_blockTransfer

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_fenceSys:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_fenceSys

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_peerCopy:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_peerCopy

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_putBlock:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_putBlock

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_getBlock:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_getBlock

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_getWarp:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.unrollProgramWithScale_eq_getWarp

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.nestedProgramWithScale_eq_uint32Guard:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.nestedProgramWithScale_eq_uint32Guard

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_putBlock_in_loop_diverges:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_putBlock_in_loop_diverges

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_getBlock_in_loop_diverges:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_getBlock_in_loop_diverges

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_getWarp_in_loop_diverges:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_getWarp_in_loop_diverges

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_peerCopy_atomicAdd_assign_diverges:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedUnrollAgreement.counterexample_peerCopy_atomicAdd_assign_diverges

end VeriTile.Tests.TileScaleUnifiedUnrollAgreement
