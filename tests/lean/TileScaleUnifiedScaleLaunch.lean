import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.UnifiedScaleLaunch
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! TileScale (#2596): Concrete mixed-cut positive witnesses, metatheorem instantiations,
per-cut fail-closed non-fallback negative controls, excluded-cut refusal checks, and axiom/trust
audits for `VeriTile.TileLang.Scale.UnifiedScaleLaunch`:

- **Mixed-cut positive witnesses (multiple cuts composed in one program/launch)**:
  1. P2P-style `T.get_block` + `T.fence_sys()` in one program & `threadLaunchAtWithScale`.
  2. `T.put_block` + `T.get_warp` + `T.fence_gpu()` in one program (`cursorProgramWithScale` and
     `nestedProgramWithScale`).
  3. `T.atom_add` + `if T.Cast(T.int32, val[0]) == 3:` (`Uint32GuardCut`) + `T.st` +
     `T.fence_sys()` in one program & `threadLaunchAtWithScale` (both last-arriver `old = 3`
     and non-last-arriver `old = 2`).
  4. `T.cast(old_cnt, "int32") == 3` (`CastRewrite`) + `T.get_block` + `T.fence_sys()` through
     `UnifiedScaleLaunch.rewrittenLaunchAtWithScale`.
  5. `T.serial` loop-nested `T.get_block` + `T.fence_sys()` through `unrollProgramWithScale` and
     `threadLaunchAtWithScale`.
  6. Peer-keyword `T.copy` (`PeerCopyCut`, `#3131`) + `T.fence_sys()` in one program &
     `threadLaunchAtWithScale`.
  7. `T.multimem_st` (`MultimemCut`, `#3128`) + `T.fence_sys()` in one program
     (`cursorProgramWithScale`, CTA `.bf16`) and `threadLaunchAtWithScale` (thread `.bf16`).
  8. `T.atom_add` + `Uint32GuardCut` + `T.st` into a declared global `T.uint32` signal buffer
     (`Uint32StoreCut`, `#3139`, storing `.of .nat 2147483647` into a `.nat` signal cell refused
     by frozen `Cursor.resolveSt`) + `T.fence_sys()` in one program (`nestedProgramWithScale`)
     and `threadLaunchAtWithScale`.
  9. `LocalNormalCopy` (`#3143`) local `T.copy` (Regime B `global -> .local c t` non-singleton
     with literal `dst_pe=-1` AND Regime A plain `shared -> shared`) composed with `T.get_block`,
     remote peer `T.copy(..., dst_pe=peer_rank)`, and `T.fence_sys()` in one
     `threadLaunchAtWithScale`, verifying exact local cell readback alongside emitted cut events.
  10. Concrete `FootprintSound`, `programWithTable_frame`, `landedScaleTable_sound`, W1/W6
      no-`SyncEdge`, and exact frozen agreement (`cursorProgramWithScale_default_eq_program`,
      `nestedProgramWithScale_default_eq_program`).
- **Per-cut fail-closed non-fallback negative controls (exact refusal strings checked)**:
  1. Bad `T.put_block` (CTA agent and unaligned offset) -> exact `PutBlockCut` refusal strings.
  2. Bad `T.get_block` (CTA agent, unaligned offset, and empty thread) -> exact `GetBlockCut`
     refusal strings.
  3. Bad `T.get_warp` (non-whole-chunk size and CTA agent) -> exact `GetWarpCut` refusal strings.
  4. Bad `T.fence_sys(1)` / `T.fence_gpu(x=1)` -> exact `FenceSysCut` refusal strings
     (`"fence_sys takes no arguments"` / `"fence_gpu takes no arguments"`).
  5. Bad `uint32` cast guard (`old = 2^31`) -> exact `Uint32GuardCut` refusal
     (`"uint32 value outside signed int32 range"`) in both local walk and global cut continuation.
  6. Bad peer-keyword `T.copy` (`dst_pe=-1` / no remote PE -> `PeerCopyCut.noRemotePeRefusal`,
     CTA agent -> `"peer copy needs a thread agent"`, unaligned offset ->
     `"peer copy offset is not 16-byte aligned"`).
  7. Landed `#3131` `PeerCopyCut` `T.atomic_add` refusal (statement `.invoke `T.atomic_add _` with
     or without `dst_pe`, and assignment `.assign _ (.call `T.atomic_add _)`) -> exact
     `PeerCopyCut.atomicAddRefusal` through both `Cursor.resolveCutWithScale` and
     `UnifiedScaleLaunch.cutAfterWithScale`.
  8. `MultimemCut` non-fallback controls (`T.multimem_ld_reduce` -> `MultimemCut.ldReduceRefusal`,
     `.thread` on `.fp32` `T.multimem_st`, packed-16 odd destination start offset, non-fragment
     source buffer, and `.group` agent) -> exact `MultimemCut` refusal strings.
  9. `Uint32StoreCut` (`#3139`) non-fallback controls (`.int64` value ->
     `"int64 T.st value lowers to a 64-bit store"`, negative `.integer (-1)` and overflow `2^32` ->
     `"uint32 T.st value outside [0, 2^32)"`, non-integer value ->
     `"expected an integer uint32 T.st value"`, and layout conflict ->
     `"uint32 conflicts with a signed signal layout"`) -> exact `Uint32StoreCut` refusal strings.
  10. `LocalNormalCopy` (`#3143`) non-fallback & mutual-disjointness controls (1-element `.local` /
      `T.alloc_var` -> `LocalNormalCopy.threadLocalSingletonDstRefusal`, CTA `global <-> shared` ->
      `LocalNormalCopy.ctaLocalNormalCopyRefusal`, CTA `-> .local` ->
      `LocalNormalCopy.ctaLocalNormalLocalRefusal`, per-thread `global -> shared` ->
      `Ops.threadCopyRefusal`, `.local -> .global` ->
      `LocalNormalCopy.threadLocalToSharedGlobalRefusal`, non-`kNormal` hint ->
      `LocalNormalCopy.nonNormalHintRefusal`, remote PE passed to local builders ->
      `LocalNormalCopy.remotePeRefusal`, plus refused segments in `threadLaunchAtWithScale` and
      `cursorProgramWithScale`).
  11. Unmodeled calls outside all 11 landed cuts on `728c3356c` -> refused fail-closed via frozen
      `Cursor.resolveCut`. -/

namespace VeriTile.Tests.TileScaleUnifiedScaleLaunch
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

/-! ## Shared Fixtures -/

private def cta1 : Cta := ⟨1, [0]⟩
private def cta0 : Cta := ⟨0, [0]⟩

private def threadWorker (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta := cta1 },
    some (t / 32, t)⟩

private def ctaWorker : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta := cta1 },
    none⟩

private def worker0 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta := cta0 },
    some (0, 0)⟩

private def int32Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32
private def u32Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def globalBuf (rank : Nat) (name : String) (shape : List Nat) (dtype : TileDType) :
    Expr.Scalar :=
  .region ⟨⟨.global rank, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def u32Reg (addr : Addr) : Expr.Scalar :=
  .region ⟨addr, Expr.denseAxes [1], .nat, Bool.false⟩

private def i32Reg (addr : Addr) : Expr.Scalar :=
  .region ⟨addr, Expr.denseAxes [1], .int, Bool.false⟩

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

private def peerCopyDstStmt (src dst : Name) (s d n : Nat)
    (dstPe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.copy
    [.pos (.index src [.slice (some (.integer s)) (some (.integer (s + n)))]),
     .pos (.index dst [.slice (some (.integer d)) (some (.integer (d + n)))]),
     .keyword `dst_pe dstPe]

private def fenceSysStmt : Statement := .invoke `T.fence_sys []
private def fenceGpuStmt : Statement := .invoke `T.fence_gpu []
private def z1Stmt : Statement := .assign (.variable `z) (.integer 1)

/-- Drive an `AgentProgram` through a sequence of cut steps, feeding each response list into the
continuation cursor. -/
private noncomputable def driveProg (prog : AgentProgram (Except String Cursor))
    (σ : DistState := .single default) :
    List (List (Option MemCell)) → Except String Cursor →
    List (Agent × Event × AccessValue) × Option (List Statement)
  | [], .ok p => ([], some p.todo)
  | [], .error _ => ([], none)
  | vs :: rest, pc =>
    match prog.next pc σ with
    | .emitGroup ⟨a, e, d⟩ [] k =>
      let r := driveProg prog σ rest (k vs)
      ((a, e, d) :: r.1, r.2)
    | _ => ([], none)

/-! ## 1. Positive Witness: P2P-Style `T.get_block` + `T.fence_sys()` -/

private def p2pBody : List Statement :=
  [getBlockStmt `a `b 0 0 1, fenceSysStmt, z1Stmt]

/-- Mixed `T.get_block` (1 int element on thread 0 -> load from rank 2 `a[0]`, store to rank 1
`b[0]`) followed immediately by `T.fence_sys()` (`.fence .plain`) and trailing `z = 1` in a single
`cursorProgramWithScale`. -/
theorem pos_mixed_getBlock_fenceSys_cursor :
    let prog := UnifiedScaleLaunch.cursorProgramWithScale (threadWorker 0) int32Layout
    let c0 := Cursor.start (baseFrame 1) p2pBody [`signal_buf]
    driveProg prog (.single default) [[some (.of .int 42)], [], []] (.ok c0) =
      ([(.thread cta1 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 42)),
        (.thread cta1 0 0, .fence .plain, .noValue)],
       some [z1Stmt]) := by
  rfl'

private def p2pScaleArgs : ScaleArgs where
  rank := 1
  numRanks := 4
  cta := cta1
  grid := [1]
  binders := [`bid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := [(`a, globalBuf 1 "a" [64] .int),
              (`b, globalBuf 1 "b" [64] .int),
              (`signal_buf, globalBuf 1 "signal_buf" [4] .int)]
  signalRegion := int32Layout
  support := Ops.supportConservative

private def state4 : DistState := { DistState.single default with numRanks := 4 }

private def p2pLaunchBody : List Statement :=
  [.assign (.variable SyncCut.threadsName) (.integer 1),
   .assign (.variable MemCut.ranksName) (.integer 4),
   .assign (.variable `peer_rank) (.integer 2)] ++ p2pBody

private def p2pThreads : Agent → Option ScaleArgs
  | a => if a = p2pScaleArgs.threadAgent then some p2pScaleArgs else none

private def unitPlan : Ops.FillPlan := fun _ => (0, 1, 1)

/-- The same P2P-style `T.get_block` + `T.fence_sys()` sequence executed through
`UnifiedScaleLaunch.threadLaunchAtWithScale`. -/
theorem pos_mixed_getBlock_fenceSys_launch (env : Dist.Launch Unit) :
    let L := UnifiedScaleLaunch.threadLaunchAtWithScale unitPlan env state4 p2pThreads
      p2pLaunchBody [`signal_buf]
    (L.start p2pScaleArgs.threadAgent).map
        (driveProg (L.program p2pScaleArgs.threadAgent) state4
          [[some (.of .int 77)], [], []]) =
      some ([(.thread cta1 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 77)),
             (.thread cta1 0 0, .fence .plain, .noValue)],
            some [z1Stmt]) := by
  rfl'

/-! ## 2. Positive Witness: `T.put_block` + `T.get_warp` + `T.fence_gpu()` in One Program -/

private def putWarpFenceBody : List Statement :=
  [putBlockStmt `a `b 0 0 1,
   getWarpStmt `b `c 0 0 4,
   fenceGpuStmt,
   z1Stmt]

/-- Single program mixing `T.put_block` (1 element: rank 1 `a[0]` -> rank 2 `b[0]`),
`T.get_warp` (4-element 16B chunk owned by lane 0: rank 2 `b[0..3]` -> rank 1 `c[0..3]`), and
`T.fence_gpu()` (`.fence .plain`) through `UnifiedScaleLaunch.nestedProgramWithScale`. -/
theorem pos_mixed_putBlock_getWarp_fenceGpu :
    let prog := UnifiedScaleLaunch.nestedProgramWithScale (threadWorker 0) int32Layout
    let c0 := Cursor.start (baseFrame 32) putWarpFenceBody [`signal_buf]
    driveProg prog (.single default)
        [[some (.of .int 10)], [],
         [some (.of .int 20)], [],
         [some (.of .int 21)], [],
         [some (.of .int 22)], [],
         [some (.of .int 23)], [],
         []] (.ok c0) =
      ([(.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 10)),
        (.thread cta1 0 0, .access .load ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"c"⟩, 0⟩ .plain, .store (.of .int 20)),
        (.thread cta1 0 0, .access .load ⟨.global 2, ⟨"b"⟩, 1⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"c"⟩, 1⟩ .plain, .store (.of .int 21)),
        (.thread cta1 0 0, .access .load ⟨.global 2, ⟨"b"⟩, 2⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"c"⟩, 2⟩ .plain, .store (.of .int 22)),
        (.thread cta1 0 0, .access .load ⟨.global 2, ⟨"b"⟩, 3⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"c"⟩, 3⟩ .plain, .store (.of .int 23)),
        (.thread cta1 0 0, .fence .plain, .noValue)],
       some [z1Stmt]) := by
  rfl'

/-! ## 3. Positive Witness: `T.atom_add` + `T.Cast(T.int32, val[0]) == ...` + `T.st` + `T.fence_sys()` -/

private def counterAddr : Addr := ⟨.global 0, ⟨"counter_signal_buf"⟩, 0⟩
private def scatterAddr : Addr := ⟨.global 0, ⟨"scatter_signal_buf"⟩, 0⟩
private def valAddr : Addr := ⟨.local cta0 0, ⟨"val"⟩, 0⟩

private def k19AtomStmt : Statement :=
  .assign (.index `val [.atIndex (.integer 0)])
    (.call `T.atom_add
      [.pos (.index `counter_signal_buf [.atIndex (.ident `segment)]),
       .pos (.integer 1),
       .keyword `scope (.string "gpu"),
       .keyword `sem (.string "release")])

private def k19StStmt : Statement :=
  .invoke `T.st
    [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
     .pos (.integer 1),
     .keyword `scope (.string "gpu"),
     .keyword `sem (.string "release")]

private def k19Cond : Value :=
  .binary .eq
    (.call `T.Cast [.pos (.ident `T.int32), .pos (.index `val [.atIndex (.integer 0)])])
    (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1))

private def k19FenceBody : List Statement :=
  [k19AtomStmt, .branch k19Cond [k19StStmt, fenceSysStmt] []]

private def k19Names : List (Name × Expr.Scalar) :=
  [(`counter_signal_buf, u32Reg counterAddr),
   (`scatter_signal_buf, i32Reg scatterAddr),
   (`val, u32Reg valAddr),
   (`segment, .integer 0),
   (`num_pid_n, .integer 2),
   (`tiled_m_size, .integer 2)]

private def k19Cursor : Cursor :=
  Cursor.start ⟨.single default, k19Names, [`counter_signal_buf, `scatter_signal_buf, `val], none⟩
    k19FenceBody [`counter_signal_buf]

private noncomputable def stepProg (prog : AgentProgram (Except String Cursor))
    (pc : Except String Cursor) (σ : DistState) (res : List (Option MemCell)) :
    Option (Event × AccessValue × Except String Cursor) :=
  match prog.next pc σ with
  | .finish => none
  | .emitGroup m [] k => some (m.event, m.data, k res)
  | .emitGroup _ (_ :: _) _ => none

/-- Drive `atom_add` (returning `oldVal`), writeback + local `uint32` cast guard, then optional
`T.st` and `T.fence_sys()`. -/
private noncomputable def runU32FenceSequence (prog : AgentProgram (Except String Cursor))
    (pc0 : Except String Cursor) (oldVal : Nat) :
    Option (Event × Option (Event × AccessValue) × Option Event × Bool) := do
  let σ0 : DistState := .single default
  let (ev1, _, pc1) ← stepProg prog pc0 σ0 [some (.of .nat oldVal)]
  let σ1 ← (prog.segment pc1).run σ0
  match stepProg prog pc1 σ0 [] with
  | none =>
    match prog.next pc1 σ0 with
    | .finish => return (ev1, none, none, Bool.true)
    | _ => none
  | some (ev2, d2, pc2) =>
    match stepProg prog pc2 σ1 [] with
    | some (ev3, _, pc3) =>
      let fin := match prog.next pc3 σ1 with | .finish => Bool.true | _ => Bool.false
      return (ev1, some (ev2, d2), some ev3, fin)
    | none => none

/-- Mixed `T.atom_add` + `T.Cast(T.int32, val[0]) == 3` (`Uint32GuardCut`) + `T.st` +
`T.fence_sys()` through `UnifiedScaleLaunch.nestedProgramWithScale`:
- last arriver (`old = 3`) emits `atom_add`, then release `T.st`, then `.fence .plain`, then finishes;
- non-last arriver (`old = 2`) emits `atom_add`, skips the branch, and finishes cleanly. -/
theorem pos_mixed_uint32Guard_st_fenceSys :
    let prog := UnifiedScaleLaunch.nestedProgramWithScale worker0 u32Layout
    runU32FenceSequence prog (.ok k19Cursor) 3 =
      some (.access .update counterAddr (.atomic .gpu .release),
        some (.access .store scatterAddr (.atomic .gpu .release), .store (.of .int 1)),
        some (.fence .plain), Bool.true) ∧
    runU32FenceSequence prog (.ok k19Cursor) 2 =
      some (.access .update counterAddr (.atomic .gpu .release),
        none, none, Bool.true) := by
  exact ⟨by rfl', by rfl'⟩

private def k19ScaleArgs : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := cta0
  grid := [1]
  binders := [`bid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := [(`counter_signal_buf, u32Reg counterAddr),
              (`scatter_signal_buf, i32Reg scatterAddr),
              (`val, u32Reg valAddr)]
  signalRegion := u32Layout
  support := Ops.supportConservative

private def k19LaunchBody : List Statement :=
  [.assign (.variable `segment) (.integer 0),
   .assign (.variable `num_pid_n) (.integer 2),
   .assign (.variable `tiled_m_size) (.integer 2)] ++ k19FenceBody

private def k19Threads : Agent → Option ScaleArgs
  | a => if a = k19ScaleArgs.threadAgent then some k19ScaleArgs else none

/-- Same mixed `Uint32GuardCut` + `T.st` + `T.fence_sys()` executed through
`UnifiedScaleLaunch.threadLaunchAtWithScale`. -/
theorem pos_mixed_uint32Guard_st_fenceSys_launch (env : Dist.Launch Unit) :
    let L := UnifiedScaleLaunch.threadLaunchAtWithScale unitPlan env (.single default) k19Threads
      k19LaunchBody [`counter_signal_buf]
    ((L.start k19ScaleArgs.threadAgent).bind fun pc0 =>
      runU32FenceSequence (L.program k19ScaleArgs.threadAgent) pc0 3) =
      some (.access .update counterAddr (.atomic .gpu .release),
        some (.access .store scatterAddr (.atomic .gpu .release), .store (.of .int 1)),
        some (.fence .plain), Bool.true) := by
  rfl'

/-! ## 4. Positive Witness: `CastRewrite` + `T.get_block` + `T.fence_sys()` via `rewrittenLaunchAtWithScale` -/

private def castGetFenceBody : List Statement :=
  [.assign (.variable SyncCut.threadsName) (.integer 1),
   .assign (.variable MemCut.ranksName) (.integer 4),
   .assign (.variable `peer_rank) (.integer 2),
   .assign (.variable `old_cnt) (.integer 3),
   .branch
     (.binary .eq (.call `T.cast [.pos (.ident `old_cnt), .pos (.string "int32")]) (.integer 3))
     [getBlockStmt `a `b 0 0 1, fenceSysStmt]
     []]

/-- Composed `CastRewrite` (`T.cast(old_cnt, "int32") == 3`) composed with `T.get_block` and
`T.fence_sys()` through `UnifiedScaleLaunch.rewrittenLaunchAtWithScale`. -/
theorem pos_rewrittenLaunch_cast_getBlock_fenceSys (env : Dist.Launch Unit) :
    let L := UnifiedScaleLaunch.rewrittenLaunchAtWithScale unitPlan env state4 p2pThreads
      [`a, `b, `signal_buf, `peer_rank] castGetFenceBody [`signal_buf]
    (L.start p2pScaleArgs.threadAgent).map
        (driveProg (L.program p2pScaleArgs.threadAgent) state4
          [[some (.of .int 99)], [], []]) =
      some ([(.thread cta1 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 99)),
             (.thread cta1 0 0, .fence .plain, .noValue)],
            some []) := by
  rfl'

/-! ## 5. Positive Witness: `T.serial` Loop-Nested `T.get_block` + `T.fence_sys()` -/

private def loopGetFenceBody : List Statement :=
  [.assign (.variable SyncCut.threadsName) (.integer 1),
   .assign (.variable MemCut.ranksName) (.integer 4),
   .assign (.variable `peer_rank) (.integer 2),
   .loop [`i] `T.serial [.pos (.integer 2)]
    [getBlockStmt `a `b 0 0 1, fenceSysStmt]]

/-- `T.serial(2)` loop enclosing both `T.get_block` and `T.fence_sys()` through
`UnifiedScaleLaunch.threadLaunchAtWithScale` (verifying `Unroll` + widened progress exit across
both iterations, plus clean `.finish` after the final iteration). -/
theorem pos_loop_getBlock_fenceSys_launch (env : Dist.Launch Unit) :
    let L := UnifiedScaleLaunch.threadLaunchAtWithScale unitPlan env state4 p2pThreads
      loopGetFenceBody [`signal_buf]
    (L.start p2pScaleArgs.threadAgent).map
        (fun pc0 =>
          let r := driveProg (L.program p2pScaleArgs.threadAgent) state4
            [[some (.of .int 5)], [], [], [some (.of .int 6)], [], []] pc0
          r.1) =
      some
        [(.thread cta1 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
         (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 5)),
         (.thread cta1 0 0, .fence .plain, .noValue),
         (.thread cta1 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
         (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 6)),
         (.thread cta1 0 0, .fence .plain, .noValue)] := by
  rfl'

/-! ## 5b. Positive Witness: Peer-Keyword `T.copy` (`PeerCopyCut`, `#3131`) + `T.fence_sys()` -/

private def peerCopyFenceBody : List Statement :=
  [peerCopyDstStmt `a `b 0 0 4, fenceSysStmt, z1Stmt]

private def peerCopyFenceLaunchBody : List Statement :=
  [.assign (.variable SyncCut.threadsName) (.integer 1),
   .assign (.variable MemCut.ranksName) (.integer 4),
   .assign (.variable `peer_rank) (.integer 2)] ++ peerCopyFenceBody

/-- Mixed peer-keyword `T.copy(a[0:4], b[0:4], dst_pe=peer_rank)` (16-byte chunk of 4 `.int`
elements: rank 1 `a[0..3]` -> rank 2 `b[0..3]`) followed by `T.fence_sys()` (`.fence .plain`)
and trailing `z = 1` in one `cursorProgramWithScale` and one `threadLaunchAtWithScale`. -/
theorem pos_mixed_peerCopy_fenceSys :
    let prog := UnifiedScaleLaunch.cursorProgramWithScale (threadWorker 0) int32Layout
    let c0 := Cursor.start (baseFrame 1) peerCopyFenceBody [`signal_buf]
    driveProg prog (.single default)
        [[some (.of .int 11)], [],
         [some (.of .int 12)], [],
         [some (.of .int 13)], [],
         [some (.of .int 14)], [],
         []] (.ok c0) =
      ([(.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 11)),
        (.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 12)),
        (.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 2⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 2⟩ .plain, .store (.of .int 13)),
        (.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 3⟩ .plain, .noValue),
        (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 3⟩ .plain, .store (.of .int 14)),
        (.thread cta1 0 0, .fence .plain, .noValue)],
       some [z1Stmt]) := by
  rfl'

theorem pos_mixed_peerCopy_fenceSys_launch (env : Dist.Launch Unit) :
    let L := UnifiedScaleLaunch.threadLaunchAtWithScale unitPlan env state4 p2pThreads
      peerCopyFenceLaunchBody [`signal_buf]
    (L.start p2pScaleArgs.threadAgent).map
        (driveProg (L.program p2pScaleArgs.threadAgent) state4
          [[some (.of .int 31)], [],
           [some (.of .int 32)], [],
           [some (.of .int 33)], [],
           [some (.of .int 34)], [],
           []]) =
      some ([(.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 31)),
             (.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 32)),
             (.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 2⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 2⟩ .plain, .store (.of .int 33)),
             (.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 3⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 3⟩ .plain, .store (.of .int 34)),
             (.thread cta1 0 0, .fence .plain, .noValue)],
            some [z1Stmt]) := by
  rfl'

/-! ## 5c. Positive Witness: `T.multimem_st` (`MultimemCut`, `#3128`) + `T.fence_sys()` -/

private def fragBuf (c : Cta) (name : String) (shape : List Nat) (dtype : TileDType) :
    Expr.Scalar :=
  .region ⟨⟨.fragment c, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def sharedBuf (c : Cta) (name : String) (shape : List Nat) (dtype : TileDType) :
    Expr.Scalar :=
  .region ⟨⟨.shared c, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def bfCell (x : ℝ) : Option MemCell := some (.of .bf16 (some x))

private def multimemStStmt (src dst : Name) (lo hi : Nat) : Statement :=
  .invoke `T.multimem_st
    [.pos (.ident src),
     .pos (.index dst [.slice (some (.integer lo)) (some (.integer hi))])]

private def multimemFrame (threads : Nat := 1) : Expr.Frame :=
  { memory := .single default
    fixed := [`mcast_bf16, `mcast_fp32, `acc_bf16, `acc_fp32, `sh_bf16]
    floats := none
    names :=
      [(SyncCut.threadsName, Expr.Scalar.integer threads),
       (MemCut.ranksName, .integer 2),
       (`mcast_bf16, globalBuf 1 "mcast_bf16" [8] .bf16),
       (`mcast_fp32, globalBuf 1 "mcast_fp32" [8] .fp32),
       (`acc_bf16, fragBuf cta1 "acc_bf16" [2] .bf16),
       (`acc_fp32, fragBuf cta1 "acc_fp32" [2] .fp32),
       (`sh_bf16, sharedBuf cta1 "sh_bf16" [2] .bf16),
       (`signal_buf, globalBuf 1 "signal_buf" [4] .int)] }

private def multimemFenceBody : List Statement :=
  [multimemStStmt `acc_bf16 `mcast_bf16 2 4, fenceSysStmt, z1Stmt]

/-- Mixed `T.multimem_st(acc_bf16, mcast_bf16[2:4])` (CTA, `.bf16`, `W = 2`, symbolic `u, v : ℝ`)
followed immediately by `T.fence_sys()` (`.fence .plain`) and trailing `z = 1` in one
`cursorProgramWithScale`. -/
theorem pos_mixed_multimemSt_fenceSys (u v : ℝ) :
    let prog := UnifiedScaleLaunch.cursorProgramWithScale ctaWorker int32Layout
    let c0 := Cursor.start (multimemFrame 1) multimemFenceBody [`signal_buf]
    driveProg prog (.single default)
        [[bfCell u], [], [],
         [bfCell v], [], [],
         []] (.ok c0) =
      ([(.cta cta1, .access .load ⟨.fragment cta1, ⟨"acc_bf16"⟩, 0⟩ .plain, .noValue),
        (.cta cta1, .access .store ⟨.global 0, ⟨"mcast_bf16"⟩, 2⟩ .plain, .store (.of .bf16 (some u))),
        (.cta cta1, .access .store ⟨.global 1, ⟨"mcast_bf16"⟩, 2⟩ .plain, .store (.of .bf16 (some u))),
        (.cta cta1, .access .load ⟨.fragment cta1, ⟨"acc_bf16"⟩, 1⟩ .plain, .noValue),
        (.cta cta1, .access .store ⟨.global 0, ⟨"mcast_bf16"⟩, 3⟩ .plain, .store (.of .bf16 (some v))),
        (.cta cta1, .access .store ⟨.global 1, ⟨"mcast_bf16"⟩, 3⟩ .plain, .store (.of .bf16 (some v))),
        (.cta cta1, .fence .plain, .noValue)],
       some [z1Stmt]) := by
  rfl'

private def multimemScaleArgs : ScaleArgs where
  rank := 1
  numRanks := 2
  cta := cta1
  grid := [1]
  binders := [`bid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := [(`mcast_bf16, globalBuf 1 "mcast_bf16" [8] .bf16),
              (`acc_bf16, fragBuf cta1 "acc_bf16" [2] .bf16),
              (`signal_buf, globalBuf 1 "signal_buf" [4] .int)]
  signalRegion := int32Layout
  support := Ops.supportConservative

private def state2 : DistState := { DistState.single default with numRanks := 2 }

private def multimemLaunchBody : List Statement :=
  [.assign (.variable SyncCut.threadsName) (.integer 1),
   .assign (.variable MemCut.ranksName) (.integer 2)] ++ multimemFenceBody

private def multimemThreads : Agent → Option ScaleArgs
  | a => if a = multimemScaleArgs.threadAgent then some multimemScaleArgs else none

set_option maxRecDepth 8192 in
/-- Packed 16-bit thread-owned `T.multimem_st(acc_bf16, mcast_bf16[2:4])` + `T.fence_sys()`
executed through `UnifiedScaleLaunch.threadLaunchAtWithScale` (`W = 2`, `B = 1` thread, symbolic
`u, v : ℝ`). -/
theorem pos_mixed_multimemSt_fenceSys_launch (env : Dist.Launch Unit) (u v : ℝ) :
    let L := UnifiedScaleLaunch.threadLaunchAtWithScale unitPlan env state2 multimemThreads
      multimemLaunchBody [`signal_buf]
    (L.start multimemScaleArgs.threadAgent).map
        (driveProg (L.program multimemScaleArgs.threadAgent) state2
          [[bfCell u], [], [],
           [bfCell v], [], [],
           []]) =
      some ([(.thread cta1 0 0, .access .load ⟨.fragment cta1, ⟨"acc_bf16"⟩, 0⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 0, ⟨"mcast_bf16"⟩, 2⟩ .plain,
               .store (.of .bf16 (some u))),
             (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"mcast_bf16"⟩, 2⟩ .plain,
               .store (.of .bf16 (some u))),
             (.thread cta1 0 0, .access .load ⟨.fragment cta1, ⟨"acc_bf16"⟩, 1⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 0, ⟨"mcast_bf16"⟩, 3⟩ .plain,
               .store (.of .bf16 (some v))),
             (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"mcast_bf16"⟩, 3⟩ .plain,
               .store (.of .bf16 (some v))),
             (.thread cta1 0 0, .fence .plain, .noValue)],
            some [z1Stmt]) := by
  rfl'

/-! ## 5d. Positive Witness: `T.atom_add` + `Uint32GuardCut` + `Uint32StoreCut` (`#3139`) + `T.fence_sys()` -/

private def scatterU32Addr : Addr := ⟨.global 0, ⟨"scatter_u32_buf"⟩, 0⟩

private def u32StStmt (val : Value) : Statement :=
  .invoke `T.st
    [.pos (.index `scatter_u32_buf [.atIndex (.ident `segment)]),
     .pos val,
     .keyword `scope (.string "gpu"),
     .keyword `sem (.string "release")]

private def u32GuardStoreFenceBody : List Statement :=
  [k19AtomStmt, .branch k19Cond [u32StStmt (.integer 2147483647), fenceSysStmt] []]

private def u32GuardStoreNames : List (Name × Expr.Scalar) :=
  [(`counter_signal_buf, u32Reg counterAddr),
   (`scatter_u32_buf, u32Reg scatterU32Addr),
   (`val, u32Reg valAddr),
   (`segment, .integer 0),
   (`num_pid_n, .integer 2),
   (`tiled_m_size, .integer 2)]

private def u32GuardStoreCursor : Cursor :=
  Cursor.start
    ⟨.single default, u32GuardStoreNames, [`counter_signal_buf, `scatter_u32_buf, `val], none⟩
    u32GuardStoreFenceBody [`counter_signal_buf, `scatter_u32_buf]

/-- Mixed `T.atom_add` + `Uint32GuardCut` (`T.Cast(T.int32, val[0]) == 3`) + `Uint32StoreCut`
(`T.st` into declared global `uint32` buffer `scatter_u32_buf` storing `.of .nat 2147483647`) +
`T.fence_sys()` through `UnifiedScaleLaunch.nestedProgramWithScale`. -/
theorem pos_mixed_uint32Guard_uint32Store_fenceSys :
    let prog := UnifiedScaleLaunch.nestedProgramWithScale worker0 u32Layout
    runU32FenceSequence prog (.ok u32GuardStoreCursor) 3 =
      some (.access .update counterAddr (.atomic .gpu .release),
        some (.access .store scatterU32Addr (.atomic .gpu .release), .store (.of .nat 2147483647)),
        some (.fence .plain), Bool.true) ∧
    runU32FenceSequence prog (.ok u32GuardStoreCursor) 2 =
      some (.access .update counterAddr (.atomic .gpu .release),
        none, none, Bool.true) := by
  exact ⟨by rfl', by rfl'⟩

private def u32StoreScaleArgs : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := cta0
  grid := [1]
  binders := [`bid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := [(`counter_signal_buf, u32Reg counterAddr),
              (`scatter_u32_buf, u32Reg scatterU32Addr),
              (`val, u32Reg valAddr)]
  signalRegion := u32Layout
  support := Ops.supportConservative

private def u32StoreLaunchBody : List Statement :=
  [.assign (.variable `segment) (.integer 0),
   .assign (.variable `num_pid_n) (.integer 2),
   .assign (.variable `tiled_m_size) (.integer 2)] ++ u32GuardStoreFenceBody

private def u32StoreThreads : Agent → Option ScaleArgs
  | a => if a = u32StoreScaleArgs.threadAgent then some u32StoreScaleArgs else none

/-- Same mixed `Uint32GuardCut` + `Uint32StoreCut` (`#3139`) + `T.fence_sys()` executed through
`UnifiedScaleLaunch.threadLaunchAtWithScale`. -/
theorem pos_mixed_uint32Guard_uint32Store_fenceSys_launch (env : Dist.Launch Unit) :
    let L := UnifiedScaleLaunch.threadLaunchAtWithScale unitPlan env (.single default)
      u32StoreThreads u32StoreLaunchBody [`counter_signal_buf, `scatter_u32_buf]
    ((L.start u32StoreScaleArgs.threadAgent).bind fun pc0 =>
      runU32FenceSequence (L.program u32StoreScaleArgs.threadAgent) pc0 3) =
      some (.access .update counterAddr (.atomic .gpu .release),
        some (.access .store scatterU32Addr (.atomic .gpu .release), .store (.of .nat 2147483647)),
        some (.fence .plain), Bool.true) := by
  rfl'

/-! ## 5e. Positive Witness: `LocalNormalCopy` (`#3143`) + `PeerCopyCut` + `T.get_block` + `T.fence_sys()` -/

private def locBuf4 (c : Cta) (t : Nat) (name : String) : Expr.Scalar :=
  .region ⟨⟨.local c t, ⟨name⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

private def locVar1 (c : Cta) (t : Nat) (name : String) : Expr.Scalar :=
  .region ⟨⟨.local c t, ⟨name⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

private def locVar0 (c : Cta) (t : Nat) (name : String) : Expr.Scalar :=
  .region ⟨⟨.local c t, ⟨name⟩, 0⟩, Expr.denseAxes [], .int, Bool.false⟩

private def localCopyMixedScaleArgs : ScaleArgs where
  rank := 1
  numRanks := 4
  cta := cta1
  grid := [1]
  binders := [`bid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := [(`a, globalBuf 1 "a" [64] .int),
              (`b, globalBuf 1 "b" [64] .int),
              (`sh_src, sharedBuf cta1 "sh_src" [4] .int),
              (`sh_dst, sharedBuf cta1 "sh_dst" [4] .int),
              (`loc_dst, locBuf4 cta1 0 "loc_dst"),
              (`signal_buf, globalBuf 1 "signal_buf" [4] .int)]
  signalRegion := int32Layout
  support := Ops.supportConservative

private def localCopyMixedThreads : Agent → Option ScaleArgs
  | a => if a = localCopyMixedScaleArgs.threadAgent then some localCopyMixedScaleArgs else none

private def slice04 (n : Name) : Value :=
  .index n [.slice (some (.integer 0)) (some (.integer 4))]

private def localCopyMixedLaunchBody : List Statement :=
  [.assign (.variable SyncCut.threadsName) (.integer 1),
   .assign (.variable MemCut.ranksName) (.integer 4),
   .assign (.variable `peer_rank) (.integer 2),
   -- Regime B local copy (global -> non-singleton .local cta1 0) with literal dst_pe=-1
   .invoke `T.copy [.pos (slice04 `a), .pos (slice04 `loc_dst), .keyword `dst_pe (.neg (.integer 1))],
   -- Regime A local copy (shared -> shared, plain non-peer T.copy)
   .invoke `T.copy [.pos (slice04 `sh_src), .pos (slice04 `sh_dst)],
   -- Remote peer T.copy (PeerCopyCut) in the SAME body
   peerCopyDstStmt `a `b 0 0 4,
   -- Block transfer (GetBlockCut) + fence (FenceSysCut)
   getBlockStmt `a `b 0 0 1,
   fenceSysStmt,
   z1Stmt]

private def localCopyInitState : DistState :=
  let s0 := state4
  let s1 := s0.putCell ⟨.global 1, ⟨"a"⟩, 0⟩ (.of .int 101)
  let s2 := s1.putCell ⟨.global 1, ⟨"a"⟩, 1⟩ (.of .int 102)
  let s3 := s2.putCell ⟨.global 1, ⟨"a"⟩, 2⟩ (.of .int 103)
  let s4 := s3.putCell ⟨.global 1, ⟨"a"⟩, 3⟩ (.of .int 104)
  let s5 := s4.putCell ⟨.shared cta1, ⟨"sh_src"⟩, 0⟩ (.of .int 201)
  let s6 := s5.putCell ⟨.shared cta1, ⟨"sh_src"⟩, 1⟩ (.of .int 202)
  let s7 := s6.putCell ⟨.shared cta1, ⟨"sh_src"⟩, 2⟩ (.of .int 203)
  s7.putCell ⟨.shared cta1, ⟨"sh_src"⟩, 3⟩ (.of .int 204)

/-- Mixed `LocalNormalCopy` (`#3143`: Regime B `global -> .local` with literal `dst_pe=-1` +
Regime A plain `shared -> shared`) composed with remote `PeerCopyCut` (`dst_pe=peer_rank`),
`T.get_block`, and `T.fence_sys()` in ONE `UnifiedScaleLaunch.threadLaunchAtWithScale`:
- local segment executes BOTH local copies and writes exact cells to `loc_dst[0..3]` and
  `sh_dst[0..3]` without intercepting remote peer `T.copy`;
- subsequent cut steps emit exact remote `PeerCopyCut`, `T.get_block`, and `T.fence_sys()` events. -/
theorem pos_mixed_localNormalCopy_peerCopy_getBlock_fenceSys_launch (env : Dist.Launch Unit) :
    let L := UnifiedScaleLaunch.threadLaunchAtWithScale unitPlan env localCopyInitState
      localCopyMixedThreads localCopyMixedLaunchBody [`signal_buf]
    let agent := localCopyMixedScaleArgs.threadAgent
    let segCheck := (L.start agent).bind fun pc0 =>
      ((L.program agent).segment pc0).run localCopyInitState |>.map fun σ' =>
        (σ'.cell ⟨.local cta1 0, ⟨"loc_dst"⟩, 0⟩,
         σ'.cell ⟨.local cta1 0, ⟨"loc_dst"⟩, 3⟩,
         σ'.cell ⟨.shared cta1, ⟨"sh_dst"⟩, 0⟩,
         σ'.cell ⟨.shared cta1, ⟨"sh_dst"⟩, 3⟩)
    let cutCheck := (L.start agent).map
      (driveProg (L.program agent) localCopyInitState
        [[some (.of .int 101)], [],
         [some (.of .int 102)], [],
         [some (.of .int 103)], [],
         [some (.of .int 104)], [],
         [some (.of .int 88)], [],
         []])
    segCheck = some (.of .int 101, .of .int 104, .of .int 201, .of .int 204) ∧
    cutCheck =
      some ([(.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 101)),
             (.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 102)),
             (.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 2⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 2⟩ .plain, .store (.of .int 103)),
             (.thread cta1 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 3⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 3⟩ .plain, .store (.of .int 104)),
             (.thread cta1 0 0, .access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
             (.thread cta1 0 0, .access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 88)),
             (.thread cta1 0 0, .fence .plain, .noValue)],
            some [z1Stmt]) := by
  exact ⟨by rfl', by rfl'⟩

/-! ## 6. Concrete Metatheorem Witnesses (`FootprintSound`, `frame`, `Sound`, `no_syncEdge`, Frozen Agreement) -/

private theorem scoped_baseFrame : Expr.Scoped (threadWorker 0).agent (baseFrame 1).names := by
  intro n v hmem
  simp only [baseFrame, List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with h | h | h | h | h | h | h | h <;> cases h <;> trivial

/-- Concrete `FootprintSound` across `Cursor`, `Nested`, `Unroll`, `threadLaunchAtWithScale`, and
`rewrittenLaunchAtWithScale`. -/
theorem meta_footprintSound_all_layers (env : Dist.Launch Unit) :
    let c := Cursor.start (baseFrame 1) p2pBody [`signal_buf]
    ((UnifiedScaleLaunch.cursorProgramWithScale (threadWorker 0) int32Layout).segment (.ok c)).FootprintSound ∧
    ((UnifiedScaleLaunch.nestedProgramWithScale (threadWorker 0) int32Layout).segment (.ok c)).FootprintSound ∧
    ((UnifiedScaleLaunch.unrollProgramWithScale (threadWorker 0) int32Layout).segment (.ok c)).FootprintSound ∧
    (((UnifiedScaleLaunch.threadLaunchAtWithScale unitPlan env (.single default) p2pThreads
        p2pBody [`signal_buf]).program p2pScaleArgs.threadAgent).segment (.ok c)).FootprintSound ∧
    (((UnifiedScaleLaunch.rewrittenLaunchAtWithScale unitPlan env (.single default) p2pThreads
        [`a, `b, `signal_buf, `peer_rank] castGetFenceBody [`signal_buf]).program
        p2pScaleArgs.threadAgent).segment (.ok c)).FootprintSound := by
  have ha : AllocsScoped (threadWorker 0) := fun _ h => nomatch h
  have hs : ∀ p, (Except.ok (Cursor.start (baseFrame 1) p2pBody [`signal_buf]) : Except String Cursor) =
      .ok p → Expr.Scoped (threadWorker 0).agent p.names := by
    intro p hp; cases hp; exact scoped_baseFrame
  have hsc : ∀ a p, p2pThreads p2pScaleArgs.threadAgent = some a →
      (Except.ok (Cursor.start (baseFrame 1) p2pBody [`signal_buf]) : Except String Cursor) =
      .ok p → Expr.Scoped a.threadAgent p.names := by
    intro a p ha' hp
    simp only [p2pThreads, ↓reduceIte, Option.some.injEq] at ha'
    subst ha'; cases hp; exact scoped_baseFrame
  exact ⟨UnifiedScaleLaunch.cursorProgramWithScale_sound ha int32Layout _ hs,
         UnifiedScaleLaunch.nestedProgramWithScale_sound ha int32Layout _ hs,
         UnifiedScaleLaunch.unrollProgramWithScale_sound ha int32Layout _ hs,
         UnifiedScaleLaunch.threadLaunchAtWithScale_footprints p2pScaleArgs.threadAgent _ hsc,
         UnifiedScaleLaunch.rewrittenLaunchAtWithScale_footprints p2pScaleArgs.threadAgent _ hsc⟩

/-- Concrete `Nested.programWithTable_frame` instantiation on `p2pBody`. -/
theorem meta_nested_program_frame_witness {σ τ σ' : DistState}
    (hrun : ((UnifiedScaleLaunch.nestedProgramWithScale (threadWorker 0) int32Layout).segment
      (.ok (Cursor.start (baseFrame 1) p2pBody [`signal_buf]))).run σ = some σ')
    (hag : DistState.AgreesOn
      (((UnifiedScaleLaunch.nestedProgramWithScale (threadWorker 0) int32Layout).segment
        (.ok (Cursor.start (baseFrame 1) p2pBody [`signal_buf]))).reads σ) σ τ)
    (hl : DistState.SameLocal (threadWorker 0).agent σ τ) :
    (∀ q, q ∉ ((UnifiedScaleLaunch.nestedProgramWithScale (threadWorker 0) int32Layout).segment
      (.ok (Cursor.start (baseFrame 1) p2pBody [`signal_buf]))).writes σ → σ'.cell q = σ.cell q) ∧
    (UnifiedScaleLaunch.nestedProgramWithScale (threadWorker 0) int32Layout).next
      (.ok (Cursor.start (baseFrame 1) p2pBody [`signal_buf])) τ =
    (UnifiedScaleLaunch.nestedProgramWithScale (threadWorker 0) int32Layout).next
      (.ok (Cursor.start (baseFrame 1) p2pBody [`signal_buf])) σ := by
  have ha : AllocsScoped (threadWorker 0) := fun _ h => nomatch h
  have hf := Nested.programWithTable_frame UnifiedScaleLaunch.landedScaleTable
    (LocalNormalCopy.contractsSoundAt_libraryWithLocalNormalCopy (threadWorker 0))
    ha scoped_baseFrame hrun hag hl
  exact ⟨hf.1, hf.2.2.2.2⟩

/-- Exact frozen agreement witness (`Cursor` and `Nested`, default `scaleLibraryAt` vs frozen
`Ops.libraryAt`) on a body with no landed extension cuts, `uint32` cast guards, `T.st`, or
`T.copy`. -/
theorem meta_frozen_agreement_witness :
    let body : List Statement := [z1Stmt, .invoke `T.sync_threads []]
    let c := Cursor.start (baseFrame 1) body [`signal_buf]
    ((UnifiedScaleLaunch.cursorProgramWithScale (threadWorker 0) int32Layout).segment (.ok c) =
      (Cursor.program (threadWorker 0) int32Layout).segment (.ok c) ∧
     ∀ σ, (UnifiedScaleLaunch.cursorProgramWithScale (threadWorker 0) int32Layout).next (.ok c) σ =
      (Cursor.program (threadWorker 0) int32Layout).next (.ok c) σ) ∧
    ((UnifiedScaleLaunch.nestedProgramWithScale (threadWorker 0) int32Layout).segment (.ok c) =
      (Nested.program (threadWorker 0) int32Layout).segment (.ok c) ∧
     ∀ σ, (UnifiedScaleLaunch.nestedProgramWithScale (threadWorker 0) int32Layout).next (.ok c) σ =
      (Nested.program (threadWorker 0) int32Layout).next (.ok c) σ) := by
  have hno : UnifiedScaleLaunch.noScaleExtList [z1Stmt, .invoke `T.sync_threads []] :=
    ⟨⟨rfl, rfl, rfl, rfl⟩, ⟨⟨rfl, rfl, rfl, rfl⟩, trivial⟩⟩
  exact ⟨UnifiedScaleLaunch.cursorProgramWithScale_default_eq_program (threadWorker 0) rfl int32Layout hno,
         UnifiedScaleLaunch.nestedProgramWithScale_default_eq_program (threadWorker 0) rfl int32Layout hno⟩

/-! ## 7. Per-Cut Fail-Closed Non-Fallback Negative Controls (Exact Refusal Strings) -/

private def emptyCursor (threads : Nat := 32) : Cursor :=
  Cursor.start (baseFrame threads) [] [`signal_buf, `sig_u32]

/-- Neg 1 (`PutBlockCut`): CTA agent and unaligned offset return exact `PutBlockCut` refusals
through `resolveCutWithScale` (never falling back to frozen `Cursor`). -/
theorem neg_putBlock_nonFallback :
    (emptyCursor 32).resolveCutWithScale (putBlockStmt `a `b 0 0 4) (.cta cta1) int32Layout =
      .error "put_block needs a thread agent" ∧
    (emptyCursor 32).resolveCutWithScale (putBlockStmt `a `b 1 0 4) (.thread cta1 0 0) int32Layout =
      .error "put_block range is not 16-byte aligned" := by
  exact ⟨by rfl', by rfl'⟩

/-- Neg 2 (`GetBlockCut`): CTA agent, unaligned offset, and empty thread return exact `GetBlockCut`
refusals through `resolveCutWithScale` (never falling back). -/
theorem neg_getBlock_nonFallback :
    (emptyCursor 32).resolveCutWithScale (getBlockStmt `a `b 0 0 4) (.cta cta1) int32Layout =
      .error "get_block needs a thread agent" ∧
    (emptyCursor 32).resolveCutWithScale (getBlockStmt `a `b 1 0 4) (.thread cta1 0 0) int32Layout =
      .error "get_block range is not 16-byte aligned" ∧
    (emptyCursor 32).resolveCutWithScale (getBlockStmt `a `b 0 0 4) (.thread cta1 0 1) int32Layout =
      .error "get_block thread has no element" := by
  exact ⟨by rfl', by rfl', by rfl'⟩

/-- Neg 3 (`GetWarpCut`): non-whole-chunk size (`size = 3` on `.int`, 12 bytes != 16B multiple)
and CTA agent return exact `GetWarpCut` refusals through `resolveCutWithScale`. -/
theorem neg_getWarp_nonFallback :
    (emptyCursor 32).resolveCutWithScale (getWarpStmt `a `b 0 0 3) (.thread cta1 0 0) int32Layout =
      .error "get_warp size is not a multiple of 16 bytes" ∧
    (emptyCursor 32).resolveCutWithScale (getWarpStmt `a `b 0 0 4) (.cta cta1) int32Layout =
      .error "get_warp needs a thread agent" := by
  exact ⟨by rfl', by rfl'⟩

/-- Neg 4 (`FenceSysCut`): positional argument to `T.fence_sys(1)` and keyword argument to
`T.fence_gpu(x=1)` return exact `FenceSysCut` refusals through `resolveCutWithScale`. -/
theorem neg_fenceSys_nonFallback :
    (emptyCursor 32).resolveCutWithScale
        (.invoke `T.fence_sys [.pos (.integer 1)]) (.thread cta1 0 0) int32Layout =
      .error "fence_sys takes no arguments" ∧
    (emptyCursor 32).resolveCutWithScale
        (.invoke `T.fence_gpu [.keyword `x (.integer 1)]) (.thread cta1 0 0) int32Layout =
      .error "fence_gpu takes no arguments" := by
  exact ⟨by rfl', by rfl'⟩

/-- Neg 5 (`Uint32GuardCut`): upper-half `uint32` value `2^31` (`2147483648`) is refused fail-closed
with `"uint32 value outside signed int32 range"` both in local `Nested.walkWithTable` (after
`T.atom_add` + writeback) and in global `resolveCutWithScale` continuation. -/
theorem neg_uint32Guard_overflow_nonFallback :
    let prog := UnifiedScaleLaunch.nestedProgramWithScale worker0 u32Layout
    let localErr : Except String (Expr.Frame × List Statement) :=
      match stepProg prog (.ok k19Cursor) (.single default) [some (.of .nat 2147483648)] with
      | some (_, _, .ok c1) =>
        (UnifiedScaleLaunch.nestedWalkWithScale worker0 u32Layout c1).run (c1.frame (.single default))
      | _ => .error "unexpected step"
    let globalStmt : Statement :=
      .branch
        (.binary .eq
          (.call `T.Cast [.pos (.ident `T.int32), .pos (.index `sig_u32 [.atIndex (.integer 0)])])
          (.integer 1))
        [z1Stmt] []
    let globalErr : Except String Cursor :=
      match (emptyCursor 32).resolveCutWithScale globalStmt (.thread cta1 0 0) u32Layout with
      | .ok (.emitGroup _ [] k) => k [some (.of .nat 2147483648)]
      | .error e => .error e
      | _ => .error "unexpected next"
    localErr = .error "uint32 value outside signed int32 range" ∧
    globalErr = .error "uint32 value outside signed int32 range" := by
  exact ⟨by rfl', by rfl'⟩

/-- Neg 6 (`PeerCopyCut`): peer-keyword `T.copy` with `dst_pe=-1` (no remote PE ->
`PeerCopyCut.noRemotePeRefusal`), CTA agent (`"peer copy needs a thread agent"`), and unaligned
start offset (`"peer copy offset is not 16-byte aligned"`) return exact `PeerCopyCut` refusals
through `resolveCutWithScale` (never falling back). -/
theorem neg_peerCopy_nonFallback :
    let sNoRemote : Statement := peerCopyDstStmt `a `b 0 0 4 (.neg (.integer 1))
    let sBothLocal : Statement :=
      .invoke `T.copy
        [.pos (.index `a [.slice (some (.integer 0)) (some (.integer 4))]),
         .pos (.index `b [.slice (some (.integer 0)) (some (.integer 4))]),
         .keyword `src_pe (.neg (.integer 1)),
         .keyword `dst_pe (.neg (.integer 1))]
    (emptyCursor 32).resolveCutWithScale sNoRemote (.thread cta1 0 0) int32Layout =
      .error PeerCopyCut.noRemotePeRefusal ∧
    (emptyCursor 32).resolveCutWithScale sBothLocal (.thread cta1 0 0) int32Layout =
      .error PeerCopyCut.noRemotePeRefusal ∧
    (emptyCursor 32).resolveCutWithScale (peerCopyDstStmt `a `b 0 0 4) (.cta cta1) int32Layout =
      .error "peer copy needs a thread agent" ∧
    (emptyCursor 32).resolveCutWithScale (peerCopyDstStmt `a `b 1 0 4) (.thread cta1 0 0) int32Layout =
      .error "peer copy offset is not 16-byte aligned" := by
  exact ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Neg 7 (`PeerCopyCut`, `#3131`, W6 unscoped `T.atomic_add`): both statement form
(`.invoke `T.atomic_add _`, with or without `dst_pe`) and assignment form
(`.assign _ (.call `T.atomic_add _)`) are handled by `resolveCutWithScale` and `cutAfterWithScale`
with the exact named refusal `PeerCopyCut.atomicAddRefusal` (never falling back to frozen
`Cursor.resolveCut`). -/
theorem neg_atomicAdd_nonFallback :
    let sAtomicAdd : Statement :=
      .invoke `T.atomic_add [.pos (.index `sig_u32 [.atIndex (.integer 0)]), .pos (.integer 1)]
    let sAtomicAddDstPe : Statement :=
      .invoke `T.atomic_add
        [.pos (.index `sig_u32 [.atIndex (.integer 0)]), .pos (.integer 1),
         .keyword `dst_pe (.ident `peer_rank)]
    let sAtomicAddAssign : Statement :=
      .assign (.variable `old)
        (.call `T.atomic_add [.pos (.index `sig_u32 [.atIndex (.integer 0)]), .pos (.integer 1)])
    let expected : String :=
      "T.atomic_add is unscoped (W6, Rows.TileScale.atomic_add); use scoped T.atom_add"
    PeerCopyCut.atomicAddRefusal = expected ∧
    UnifiedScaleLaunch.isLandedInvokeCut sAtomicAdd = Bool.true ∧
    UnifiedScaleLaunch.isLandedInvokeCut sAtomicAddAssign = Bool.true ∧
    Cursor.siteWithScale [`signal_buf] sAtomicAdd = Bool.true ∧
    Cursor.siteWithScale [`signal_buf] sAtomicAddAssign = Bool.true ∧
    (emptyCursor 32).resolveCutWithScale sAtomicAdd (.thread cta1 0 0) int32Layout =
      .error PeerCopyCut.atomicAddRefusal ∧
    (emptyCursor 32).resolveCutWithScale sAtomicAddDstPe (.thread cta1 0 0) int32Layout =
      .error PeerCopyCut.atomicAddRefusal ∧
    (emptyCursor 32).resolveCutWithScale sAtomicAddAssign (.thread cta1 0 0) int32Layout =
      .error PeerCopyCut.atomicAddRefusal ∧
    UnifiedScaleLaunch.cutAfterWithScale (threadWorker 0)
        (Cursor.start (baseFrame 32) [sAtomicAdd] [`signal_buf]) int32Layout (baseFrame 32) =
      .error PeerCopyCut.atomicAddRefusal ∧
    UnifiedScaleLaunch.cutAfterWithScale (threadWorker 0)
        (Cursor.start (baseFrame 32) [sAtomicAddDstPe] [`signal_buf]) int32Layout (baseFrame 32) =
      .error PeerCopyCut.atomicAddRefusal ∧
    UnifiedScaleLaunch.cutAfterWithScale (threadWorker 0)
        (Cursor.start (baseFrame 32) [sAtomicAddAssign] [`signal_buf]) int32Layout (baseFrame 32) =
      .error PeerCopyCut.atomicAddRefusal := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Neg 8 (`MultimemCut`): `T.multimem_ld_reduce` universal refusal (`MultimemCut.ldReduceRefusal`),
`.thread` on `.fp32` `T.multimem_st`, packed-16 odd destination start offset, non-fragment source,
and `.group` agent return exact `MultimemCut` refusal strings through `resolveCutWithScale`
(never falling back to frozen `Cursor`). -/
theorem neg_multimem_nonFallback :
    let mc := Cursor.start (multimemFrame 1) [] [`signal_buf]
    let sLd : Statement :=
      .invoke `T.multimem_ld_reduce
        [.pos (.index `mcast_bf16 [.slice (some (.integer 0)) (some (.integer 2))]),
         .pos (.ident `acc_bf16)]
    mc.resolveCutWithScale sLd (.cta cta1) int32Layout =
      .error MultimemCut.ldReduceRefusal ∧
    mc.resolveCutWithScale sLd (.thread cta1 0 0) int32Layout =
      .error MultimemCut.ldReduceRefusal ∧
    mc.resolveCutWithScale (multimemStStmt `acc_fp32 `mcast_fp32 0 2) (.thread cta1 0 0) int32Layout =
      .error "multimem_st fp32 thread ownership requires inferred fragment layout" ∧
    mc.resolveCutWithScale (multimemStStmt `acc_bf16 `mcast_bf16 1 3) (.cta cta1) int32Layout =
      .error "multimem_st packed 16-bit multicast destination requires an even start offset" ∧
    mc.resolveCutWithScale (multimemStStmt `sh_bf16 `mcast_bf16 0 2) (.cta cta1) int32Layout =
      .error "multimem_st source must be a local.fragment buffer" ∧
    mc.resolveCutWithScale (multimemStStmt `acc_bf16 `mcast_bf16 0 2) (.group cta1 0) int32Layout =
      .error "multimem_st needs a CTA or thread agent" := by
  exact ⟨rfl, rfl, by rfl', by rfl', by rfl', by rfl'⟩

/-- Neg 9 (`Uint32StoreCut`, `#3139`): exact refusal strings preserved through
`resolveCutWithScale` (never falling back to frozen `Cursor`):
- `.int64` value -> `"int64 T.st value lowers to a 64-bit store"`
- negative `.integer (-1)` -> `"uint32 T.st value outside [0, 2^32)"` (documented gap)
- overflow `.integer (2^32)` (`4294967296`) -> `"uint32 T.st value outside [0, 2^32)"`
- non-integer scalar -> `"expected an integer uint32 T.st value"`
- layout conflict (`int32Layout` on `sig_u32`) -> `"uint32 conflicts with a signed signal layout"` -/
theorem neg_uint32Store_nonFallback :
    let u32Frame : Expr.Frame :=
      { baseFrame 32 with
        names := (`v_i64, .int64 1) :: (`v_over, .integer 4294967296) ::
          (`v_bool, .boolean Bool.true) :: (baseFrame 32).names }
    let c := Cursor.start u32Frame [] [`signal_buf, `sig_u32]
    let mkSt (v : Value) : Statement :=
      .invoke `T.st
        [.pos (.index `sig_u32 [.atIndex (.integer 0)]),
         .pos v,
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    c.resolveCutWithScale (mkSt (.ident `v_i64)) (.thread cta1 0 0) u32Layout =
      .error "int64 T.st value lowers to a 64-bit store" ∧
    c.resolveCutWithScale (mkSt (.neg (.integer 1))) (.thread cta1 0 0) u32Layout =
      .error "uint32 T.st value outside [0, 2^32)" ∧
    c.resolveCutWithScale (mkSt (.ident `v_over)) (.thread cta1 0 0) u32Layout =
      .error "uint32 T.st value outside [0, 2^32)" ∧
    c.resolveCutWithScale (mkSt (.ident `v_bool)) (.thread cta1 0 0) u32Layout =
      .error "expected an integer uint32 T.st value" ∧
    c.resolveCutWithScale (mkSt (.integer 1)) (.thread cta1 0 0) int32Layout =
      .error "uint32 conflicts with a signed signal layout" := by
  exact ⟨by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Neg 10 (`LocalNormalCopy`, `#3143`): exact non-fallback refusal strings and mutual
disjointness with `PeerCopyCut`:
- 1-element `.local` destination (`T.alloc_var` / `local.var`, shape `[1]` and scalar `[]`) ->
  `LocalNormalCopy.threadLocalSingletonDstRefusal` (and refused segment in
  `threadLaunchAtWithScale`);
- CTA agent `global -> shared` and `shared -> global` -> `LocalNormalCopy.ctaLocalNormalCopyRefusal`
  (and refused segment in `cursorProgramWithScale ctaWorker`);
- CTA agent `-> .local` -> `LocalNormalCopy.ctaLocalNormalLocalRefusal`;
- per-thread `global -> shared` -> `Ops.threadCopyRefusal`;
- per-thread `.local -> .global` -> `LocalNormalCopy.threadLocalToSharedGlobalRefusal`;
- non-`kNormal` hint (`prefer_instruction="tma"`) -> `LocalNormalCopy.nonNormalHintRefusal`;
- remote PE (`dst_pe=peer_rank`) passed to `scaleLibraryAt` or `scaleThreadLibraryAt` ->
  `LocalNormalCopy.remotePeRefusal`, while `Cursor.siteWithScale` claims remote peer `T.copy` and
  never intercepts plain or normalized local `T.copy`. -/
theorem neg_localNormalCopy_nonFallback (env : Dist.Launch Unit) :
    let locFrame : Expr.Frame :=
      { baseFrame 1 with
        names :=
          (`g1, globalBuf 1 "g1" [1] .int) ::
          (`g0, globalBuf 1 "g0" [] .int) ::
          (`var1, locVar1 cta1 0 "var1") ::
          (`var0, locVar0 cta1 0 "var0") ::
          (`loc4, locBuf4 cta1 0 "loc4") ::
          (`sh4, sharedBuf cta1 "sh4" [4] .int) ::
          (baseFrame 1).names }
    let tLib := UnifiedScaleLaunch.scaleThreadLibraryAt (threadWorker 0) unitPlan
    let cLib := UnifiedScaleLaunch.scaleLibraryAt ctaWorker
    let sVar1 : Statement := .invoke `T.copy [.pos (.ident `g1), .pos (.ident `var1)]
    let sVar0 : Statement := .invoke `T.copy [.pos (.ident `g0), .pos (.ident `var0)]
    let sG2S : Statement := .invoke `T.copy [.pos (slice04 `a), .pos (.ident `sh4)]
    let sS2G : Statement := .invoke `T.copy [.pos (.ident `sh4), .pos (slice04 `a)]
    let sCtaLoc : Statement := .invoke `T.copy [.pos (slice04 `a), .pos (.ident `loc4)]
    let sLoc2G : Statement := .invoke `T.copy [.pos (.ident `loc4), .pos (slice04 `a)]
    let tmaCall : TileOpCall :=
      ⟨`T.copy,
       [(`src, some (slice04 `a)), (`dst, some (slice04 `b)),
        (`prefer_instruction, some (.string "tma"))]⟩
    let sRemote : Statement := peerCopyDstStmt `a `b 0 0 4
    let sNegOne : Statement :=
      .invoke `T.copy [.pos (slice04 `a), .pos (.ident `loc4), .keyword `dst_pe (.neg (.integer 1))]
    let varArgs : ScaleArgs :=
      { localCopyMixedScaleArgs with
        tensors := (`g1, globalBuf 1 "g1" [1] .int) ::
                   (`var1, locVar1 cta1 0 "var1") ::
                   localCopyMixedScaleArgs.tensors }
    let varThreads : Agent → Option ScaleArgs :=
      fun a => if a = varArgs.threadAgent then some varArgs else none
    let Lvar := UnifiedScaleLaunch.threadLaunchAtWithScale unitPlan env state4 varThreads
      [sVar1] [`signal_buf]
    let ctaCursor := Cursor.start locFrame [sG2S] [`signal_buf]
    contractFor (threadWorker 0).toContext locFrame sVar1 (threadWorker 0).agent tLib =
      .error LocalNormalCopy.threadLocalSingletonDstRefusal ∧
    contractFor (threadWorker 0).toContext locFrame sVar0 (threadWorker 0).agent tLib =
      .error LocalNormalCopy.threadLocalSingletonDstRefusal ∧
    contractFor ctaWorker.toContext locFrame sG2S ctaWorker.agent cLib =
      .error LocalNormalCopy.ctaLocalNormalCopyRefusal ∧
    contractFor ctaWorker.toContext locFrame sS2G ctaWorker.agent cLib =
      .error LocalNormalCopy.ctaLocalNormalCopyRefusal ∧
    contractFor ctaWorker.toContext locFrame sCtaLoc ctaWorker.agent cLib =
      .error LocalNormalCopy.ctaLocalNormalLocalRefusal ∧
    contractFor (threadWorker 0).toContext locFrame sG2S (threadWorker 0).agent tLib =
      .error Ops.threadCopyRefusal ∧
    contractFor (threadWorker 0).toContext locFrame sLoc2G (threadWorker 0).agent tLib =
      .error LocalNormalCopy.threadLocalToSharedGlobalRefusal ∧
    (tLib `T.copy).map (fun b => b (threadWorker 0).agent locFrame.names tmaCall) =
      some (.error LocalNormalCopy.nonNormalHintRefusal) ∧
    contractFor (threadWorker 0).toContext locFrame sRemote (threadWorker 0).agent tLib =
      .error LocalNormalCopy.remotePeRefusal ∧
    contractFor ctaWorker.toContext locFrame sRemote ctaWorker.agent cLib =
      .error LocalNormalCopy.remotePeRefusal ∧
    Cursor.siteWithScale [`signal_buf] sVar1 = Bool.false ∧
    Cursor.siteWithScale [`signal_buf] (LocalNormalCopy.normalizeLocalNormalCopyStmt sNegOne) =
      Bool.false ∧
    Cursor.siteWithScale [`signal_buf] (LocalNormalCopy.normalizeLocalNormalCopyStmt sRemote) =
      Bool.true ∧
    ((Lvar.start varArgs.threadAgent).bind fun pc =>
      ((Lvar.program varArgs.threadAgent).segment pc).run state4) = none ∧
    ((UnifiedScaleLaunch.cursorProgramWithScale ctaWorker int32Layout).segment
      (.ok ctaCursor)).run state4 = none := by
  exact ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl',
         by rfl', rfl, rfl, rfl, by rfl', by rfl'⟩

/-- Neg 11 (Unmodeled calls outside all 11 landed cuts on `728c3356c`):
unknown/unmodeled calls are NOT handled by `isLandedInvokeCut`, delegate directly to frozen
`Cursor.resolveCut`, and are refused fail-closed. -/
theorem neg_excluded_cuts_refused :
    let sUnknown : Statement :=
      .invoke `T.unmodeled_scale_op [.pos (.ident `a)]
    let sUnknownAssign : Statement :=
      .assign (.variable `x) (.call `T.unmodeled_scale_op [.pos (.ident `a)])
    UnifiedScaleLaunch.isLandedInvokeCut sUnknown = Bool.false ∧
    UnifiedScaleLaunch.isLandedInvokeCut sUnknownAssign = Bool.false ∧
    Cursor.siteWithScale [`signal_buf, `sig_u32] sUnknown = Bool.false ∧
    ((emptyCursor 32).resolveCutWithScale sUnknown (.thread cta1 0 0) int32Layout).isOk = Bool.false ∧
    ((emptyCursor 32).resolveCutWithScale sUnknownAssign (.thread cta1 0 0) int32Layout).isOk =
      Bool.false := by
  exact ⟨rfl, rfl, rfl, by rfl', by rfl'⟩

/-! ## 8. Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithTable_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithTable_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithTable_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithTable_eq_program
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithTable_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithTable_sound
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithTable_frame
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithTable_eq_program
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtLibWithTable_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtLibWithTable_frame
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithTable_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithTable_frame
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_sound
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithTable_frame
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithTable_footprints
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.rewrittenLaunchAtWithTable_footprints
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.rewrittenLaunchAtWithTable_frame
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_putBlock
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_putBlock_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_getBlock
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_getBlock_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_getWarp
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_getWarp_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_fenceSys
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_fenceSys_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_fenceGpu
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_fenceGpu_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_peerCopy
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_peerCopy_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_peerCopy_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_atomicAdd
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_atomicAdd_assign
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_localCopy_fallback
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_multimemSt
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_multimemSt_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_multimemLdReduce
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_multimemLdReduce_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_multimemSt_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_multimemLdReduce_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_uint32St
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_uint32St_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_uint32St_emit
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_st_nonUint32_fallback
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_uint32GuardAndStore_fallback
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_uint32Guard_fallback
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_uint32Guard_branch_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_uint32Guard_while_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_frozen_fallback
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_frozen_fallback_of_not_uint32Signal
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_frozen_error
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_landed_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.landedScaleTable_sound
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.siteWithScale_localCopy_false
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.siteWithScale_normalizeLocalNormalCopy_local_false
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.normalizeLocalNormalCopyStmt_remote_siteWithScale_true
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.scaleLibraryAt_remote_pe_refused
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.scaleThreadLibraryAt_local_singleton_refused
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.scaleLibraryAt_cta_crossSpace_refused
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.scaleThreadLibraryAt_crossSpace_refused
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.cursorProgramWithScale_eq_program
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.cursorProgramWithScale_default_eq_program
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.nestedProgramWithScale_eq_program
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.nestedProgramWithScale_default_eq_program
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.rewrittenLaunchAtWithScale_of_not_hasCast
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.threadLaunchAtWithScale_footprints
#axiomsClean VeriTile.TileLang.Scale.UnifiedScaleLaunch.rewrittenLaunchAtWithScale_footprints

#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_getBlock_fenceSys_cursor
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_getBlock_fenceSys_launch
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_putBlock_getWarp_fenceGpu
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_uint32Guard_st_fenceSys
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_uint32Guard_st_fenceSys_launch
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_rewrittenLaunch_cast_getBlock_fenceSys
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_loop_getBlock_fenceSys_launch
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_peerCopy_fenceSys
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_peerCopy_fenceSys_launch
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_multimemSt_fenceSys
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_multimemSt_fenceSys_launch
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_uint32Guard_uint32Store_fenceSys
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_uint32Guard_uint32Store_fenceSys_launch
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_localNormalCopy_peerCopy_getBlock_fenceSys_launch
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.meta_footprintSound_all_layers
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.meta_nested_program_frame_witness
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.meta_frozen_agreement_witness
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_putBlock_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_getBlock_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_getWarp_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_fenceSys_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_uint32Guard_overflow_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_peerCopy_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_atomicAdd_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_multimem_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_uint32Store_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_localNormalCopy_nonFallback
#axiomsClean VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_excluded_cuts_refused

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_multimemSt_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_multimemSt_no_syncEdge

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_multimemSt_fenceSys:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_multimemSt_fenceSys

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_multimemSt_fenceSys_launch:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_multimemSt_fenceSys_launch

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_multimem_nonFallback:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_multimem_nonFallback

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_peerCopy_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_peerCopy_no_syncEdge

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_peerCopy_fenceSys:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_peerCopy_fenceSys

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.landedScaleTable_sound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.landedScaleTable_sound

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_landed_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_landed_no_syncEdge

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.programWithTable_frame:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.programWithTable_frame

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.rewrittenLaunchAtWithTable_frame:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.rewrittenLaunchAtWithTable_frame

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.nestedProgramWithScale_eq_program:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.nestedProgramWithScale_eq_program

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_putBlock_getWarp_fenceGpu:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_putBlock_getWarp_fenceGpu

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_rewrittenLaunch_cast_getBlock_fenceSys:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_rewrittenLaunch_cast_getBlock_fenceSys

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_atomicAdd:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_atomicAdd

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_atomicAdd_assign:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_atomicAdd_assign

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_atomicAdd_nonFallback:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_atomicAdd_nonFallback

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_excluded_cuts_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_excluded_cuts_refused

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_uint32St_emit:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.resolveCutWithScale_uint32St_emit

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_uint32Guard_uint32Store_fenceSys:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_uint32Guard_uint32Store_fenceSys

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_uint32Guard_uint32Store_fenceSys_launch:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_uint32Guard_uint32Store_fenceSys_launch

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_uint32Store_nonFallback:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_uint32Store_nonFallback

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.scaleThreadLibraryAt_local_singleton_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.scaleThreadLibraryAt_local_singleton_refused

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.UnifiedScaleLaunch.scaleLibraryAt_cta_crossSpace_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.UnifiedScaleLaunch.scaleLibraryAt_cta_crossSpace_refused

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_localNormalCopy_peerCopy_getBlock_fenceSys_launch:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.pos_mixed_localNormalCopy_peerCopy_getBlock_fenceSys_launch

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_localNormalCopy_nonFallback:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUnifiedScaleLaunch.neg_localNormalCopy_nonFallback

end VeriTile.Tests.TileScaleUnifiedScaleLaunch
