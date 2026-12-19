import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanBridge
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#1468), part 4a: exact compiled scan extraction for all 15 payload types

Extracts the exact compiled output-scan `List Node` (the 8 prelude nodes binding
`nsplits`, `thread_idx = tid(0)`, `lane_id = laneid()`, `warp_id = thread_idx // 32`,
`prefix_target`, and `MAJOR_ALIGN <= 1`, together with the `MAJOR_ALIGN <= 1` `then`-arm
`List Node` containing every statement and `CallSite`) directly from the compiled V1 root
`Kernels.all_to_all_v_2d_kernel`, for **all 15 `SourceDType` payload types**, both
`rankInRow`, both `hasInputOff`, and arbitrary symbolic region names and constexprs.

Headlines:
1. **`v1CompiledScanNodes_eq`**: exact `List Node` equality (`=`, zero erasure) between the
   extracted compiled scan nodes from `all_to_all_v_2d_kernel` and the explicit parametric
   IR `scanSpecNodes`, for all 15 `SourceDType`s, both `rankInRow`, both `hasInputOff`,
   and all region names and constexprs.
2. **`v1CompiledScanNodes_stripStorage_all_dtypes`**: stripping `CallSite.sourceStorage`
   makes the extracted compiled scan literally identical across all 15 `SourceDType`s.
3. **`v1_scan_flat_sites_all_dtypes`**: upgrades `ScanBridge.v1_scan_flat_sites` from
   `.bf16` only to **all 15 `SourceDType`s** (both routes, both `hasInputOff`, all
   region names and constexprs), proved directly from `v1ScanFragment_eq` with no second
   60-case root reduction.
4. **`v1CompiledScanNodes_noMem`, `v1CompiledScanNodes_atomicCasModes`**: every `.code`
   node in the extracted compiled scan is pure register arithmetic (no base loads, stores,
   or atomics).

Scope: `MAJOR_ALIGN <= 1` flat arm only; the `MAJOR_ALIGN > 1` `else` arm (D2:94–142)
is out of scope here. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.ScanExtract
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.ExchangeBridge
open VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge

/-! ## Naming layout and storage classification -/

/-- Generated naming parameters of the output scan in `all_to_all_v_2d_kernel`:
when `hasInputOff = false`, the exchange first inlines a scan of `in_splits`, shifting
the procedure, helper, control-label, and site counters uniformly. -/
structure ScanLayout where
  proc : String
  procNext : String
  ctrl : String
  helperBase : Nat
  siteBase : Nat
  deriving DecidableEq, Repr

/-- Exact generated naming layout for the V1 output scan. -/
def scanLayout (hasInputOff : Bool) : ScanLayout :=
  if hasInputOff then
    { proc := "vt_dist_proc_0_"
      procNext := "vt_dist_proc_1_"
      ctrl := "__triton_dist_control_9_0_58"
      helperBase := 0
      siteBase := 31 }
  else
    { proc := "vt_dist_proc_1_"
      procNext := "vt_dist_proc_2_"
      ctrl := "__triton_dist_control_9_0_74"
      helperBase := 20
      siteBase := 76 }

/-- Source-storage classification of a payload `SourceDType` in `v1Signature`. -/
def payloadStorage : SourceDType → SignalStorage
  | .i32 => .i32
  | .i64 => .i64
  | .u64 => .u64
  | _ => .other

/-- Canonical representative `SourceDType` with the same `SignalStorage`. -/
def payloadRep : SourceDType → SourceDType
  | .i32 => .i32
  | .i64 => .i64
  | .u64 => .u64
  | _ => .bf16

/-- Exact `CallSite.sourceStorage` table emitted by `v1Signature payloadType`. -/
def v1SourceStorage (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) :
    List (RegionName × SignalStorage) :=
  [(prof, .u64), (ins, .i32), (outs, .i32), (loc, .i32), (psum, .i32), (sig, .i64),
   (recv, payloadStorage payloadType), (send, payloadStorage payloadType)]

theorem v1SourceStorage_payloadRep (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) :
    v1SourceStorage (payloadRep payloadType) prof ins outs loc psum sig recv send =
      v1SourceStorage payloadType prof ins outs loc psum sig recv send := by
  cases payloadType <;> rfl

/-! ## Exact compiled IR extractor on `Body` -/

/-- Extract the compiled output-scan fragment from V1's `pid == 0` lane program:
the 8 prelude nodes (`simtParam(false)`, `simtParam(true)`, `M, N, nsplits`, `tid(0)`,
`laneid()`, `warp_id`, `prefix_target`, `MAJOR_ALIGN <= 1` condition), the branch condition
register, and the compiled `MAJOR_ALIGN <= 1` `then`-arm `List Node` (dropping the
out-of-scope `else` arm and trailing A14 `handoff(false)`). -/
def v1ScanFragment? (b : Body) : Option (List Node × RegName × List Node) :=
  ((laneNodes? b).bind firstBranchThen?).bind fun pid0 =>
    match pid0.drop (pid0.length - 10) with
    | [n0, n1, n2, n3, n4, n5, n6, n7, .branch c yes _, .site _] =>
      some ([n0, n1, n2, n3, n4, n5, n6, n7], c, yes)
    | _ => none

/-- The exact compiled executable scan `List Node` extracted from `Kernels.all_to_all_v_2d_kernel`,
retaining the prelude and the `MAJOR_ALIGN <= 1` branch with its compiled `then`-arm. -/
def v1CompiledScanNodes (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) : List Node :=
  match v1ScanFragment? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
      stride E align warps rankInRow hasInputOff) with
  | some (pre, c, yes) => pre ++ [.branch c yes []]
  | none => []

/-! ## Explicit parametric specification of the compiled scan `List Node` -/

/-- Ident `Syntax` node generated by the frontend for a site operand register. -/
def mkArgSyntax (name : String) : Lean.Syntax :=
  Lean.Syntax.node .none `VeriTile.Triton.DSL.tritonExpr__3
    #[Lean.Syntax.ident .none name.toRawSubstring (Lean.Name.mkSimple name) []]

/-- Compiled `tl.cast(0, tl.int32)` expression emitted by the frontend. -/
def cast0Int32Op : Op .int [] :=
  let m : Op .nat [] :=
    .mod .nat .nil (.castIntToNat (.mod .int .nil (.castNatToInt (.constNat 0)) (.full [] (.constInt 4294967296))))
      (.full [] (.constNat 4294967296))
  .where (.lt .nat .nil (.mul .nat .nil (.full [] (.constNat 2)) m) (.full [] (.constNat 4294967296)))
    (.castNatToInt m)
    (.sub .int .nil (.castNatToInt m) (.full [] (.constInt 4294967296)))

/-- Compiled `tl.cdiv(a, d)` expression emitted by the frontend for integer `a` and natural `d`. -/
def cdivIntOp (a : Op .int []) (d : Nat) : Op .int [] :=
  let num : Op .int [] := .add .int .nil (.add .int .nil a (.sub .int .nil (.castNatToInt (.constNat d)) (.constInt 1))) (.full [] (.constInt 0))
  let div : Op .int [] := .castNatToInt (.constNat d)
  let den : Op .int [] := .add .int .nil (.full [] (.constInt 0))
    (.intRequire (.ne .int .nil div (.constInt 0)) div)
  .where (.lt .int .nil num (.full [] (.constInt 0)))
    (.sub .int .nil (.full [] (.constInt 0)) (.floorDiv .int .nil (.sub .int .nil (.full [] (.constInt 0)) num) den))
    (.floorDiv .int .nil num den)

/-- Compiled `tl.minimum(a, b)` expression on scalar `int`. -/
def minIntOp (a b : Op .int []) : Op .int [] :=
  .where (.lt .int .nil a b) a b

/-- Compiled `CallSite` for a `ld` (relaxed GPU-scope atomic load of scalar `int`). -/
def mkLoadSite (id : Nat) (storage : List (RegionName × SignalStorage)) : CallSite :=
  let arg0 := siteReg id "_arg0"
  { id := id
    call := .extra (.memory (mkArgSyntax arg0) none (.atomic .gpu .relaxed) .load)
    operands := [arg0]
    dest := some ⟨siteReg id "_result", .int, []⟩
    waitSource := none
    operandTypes := [⟨arg0, .ptr, []⟩]
    sourceStorage := storage }

/-- Compiled `CallSite` for a `st` (relaxed GPU-scope atomic store of scalar `int`). -/
def mkStoreSite (id : Nat) (storage : List (RegionName × SignalStorage)) : CallSite :=
  let arg0 := siteReg id "_arg0"
  let arg1 := siteReg id "_arg1"
  { id := id
    call := .extra (.memory (mkArgSyntax arg0) none (.atomic .gpu .relaxed) (.store (mkArgSyntax arg1)))
    operands := [arg0, arg1]
    dest := none
    waitSource := none
    operandTypes := [⟨arg0, .ptr, []⟩, ⟨arg1, .int, []⟩]
    sourceStorage := storage }

/-- Compiled `CallSite` for `__shfl_up_sync_i32`. -/
def mkShflUpSite (id : Nat) (storage : List (RegionName × SignalStorage)) : CallSite :=
  let arg0 := siteReg id "_arg0"
  let arg1 := siteReg id "_arg1"
  let arg2 := siteReg id "_arg2"
  { id := id
    call := .extra (.shuffle .up (mkArgSyntax arg0) (mkArgSyntax arg1) (mkArgSyntax arg2))
    operands := [arg0, arg1, arg2]
    dest := some ⟨siteReg id "_result", .int, []⟩
    waitSource := none
    operandTypes := [⟨arg0, .int, []⟩, ⟨arg1, .int, []⟩, ⟨arg2, .int, []⟩]
    sourceStorage := storage }

/-- Compiled `CallSite` for `__syncthreads()`. -/
def mkSyncSite (id : Nat) (storage : List (RegionName × SignalStorage)) : CallSite :=
  { id := id
    call := .extra .barrier
    operands := []
    dest := none
    waitSource := none
    operandTypes := []
    sourceStorage := storage }

/-- Compiled 5-guard nested `warp_prefix_sum_kernel` nodes (`Node` level, exact `CallSite`s). -/
def warpPrefixArmNodes (storage : List (RegionName × SignalStorage))
    (v lane len ctr res : RegName) (cond : String) : List Nat → List Node
  | [] => []
  | s :: rest =>
    let step : List Stmt :=
      [.assign .int [] res (.ref .int [] (siteReg s "_result")),
       .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
         [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
       .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))]
    [.code [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
            .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
            .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)],
     .site (mkShflUpSite s storage)] ++
    match rest with
    | [] => [.code step]
    | _ :: _ =>
      [.code (step ++ [.assign .bool [] (cond ++ "_0_7_condition") (guardOp len ctr)]),
       .branch (cond ++ "_0_7_condition")
         (warpPrefixArmNodes storage v lane len ctr res (cond ++ "_0_7") rest) []]

/-- Exact 8-node prelude of the compiled V1 output scan. -/
def scanSpecPrelude (L : ScanLayout) (align : Nat)
    (storage : List (RegionName × SignalStorage)) : List Node :=
  let s0 := L.siteBase
  [.site { id := s0, call := .simtParam Bool.false, operands := [],
           dest := some ⟨siteReg s0 "_result", .nat, []⟩, waitSource := none,
           operandTypes := [], sourceStorage := storage },
   .code [.assign .nat [] (L.proc ++ "lane") (.ref .nat [] (siteReg s0 "_result"))],
   .site { id := s0 + 1, call := .simtParam Bool.true, operands := [],
           dest := some ⟨siteReg (s0 + 1) "_result", .nat, []⟩, waitSource := none,
           operandTypes := [], sourceStorage := storage },
   .code [.assign .nat [] (L.proc ++ "width") (.ref .nat [] (siteReg (s0 + 1) "_result")),
          .assign .int [] (L.proc ++ "M") (.castNatToInt (.ref .nat [] "N")),
          .assign .int [] (L.proc ++ "N") (.castNatToInt (.ref .nat [] "M")),
          .assign .int [] (L.procNext ++ "nsplits")
            (.mul .int .nil (.ref .int [] (L.proc ++ "M")) (.ref .int [] (L.proc ++ "N")))],
   .site { id := s0 + 2, call := .extra (.tid .x), operands := [],
           dest := some ⟨siteReg (s0 + 2) "_result", .nat, []⟩, waitSource := none,
           operandTypes := [], sourceStorage := storage },
   .code [.assign .nat [] (L.procNext ++ "thread_idx") (.ref .nat [] (siteReg (s0 + 2) "_result"))],
   .site { id := s0 + 3, call := .extra .laneid, operands := [],
           dest := some ⟨siteReg (s0 + 3) "_result", .nat, []⟩, waitSource := none,
           operandTypes := [], sourceStorage := storage },
   .code [.assign .nat [] (L.proc ++ "lane_id") (.ref .nat [] (siteReg (s0 + 3) "_result")),
          .assign .nat [] (L.proc ++ "warp_id")
            (.floorDiv .nat .nil (.ref .nat [] (L.procNext ++ "thread_idx"))
              (.natRequire (.ne .nat .nil (.constNat 32) (.constNat 0)) (.constNat 32))),
          .assign .int [] (L.proc ++ "prefix_target") cast0Int32Op,
          .assign .bool [] (L.ctrl ++ "_condition") (.le .nat .nil (.constNat align) (.constNat 1))]]

/-- Exact compiled body of the `for i in range(iters):` loop in the flat (`MAJOR_ALIGN <= 1`) arm. -/
def scanSpecLoopBody (L : ScanLayout) (loc psum : RegionName) (warps : Nat)
    (storage : List (RegionName × SignalStorage)) : List Node :=
  let s := L.siteBase
  let h := L.helperBase
  let loopCtrl := L.ctrl ++ "_0_2"
  let p1Ctrl := loopCtrl ++ "_0_3"
  let p2Ctrl := loopCtrl ++ "_0_6"
  let p3Ctrl := loopCtrl ++ "_0_8"
  let p1ShflCond := p1Ctrl ++ "_0_5"
  let p2ShflCond := p2Ctrl ++ "_0_5"
  let rI : Op .int [] := .ref .int [] (L.proc ++ "i")
  let rW : Op .nat [] := .ref .nat [] (L.proc ++ "warp_id")
  let rL : Op .nat [] := .ref .nat [] (L.proc ++ "lane_id")
  let rNsp : Op .int [] := .ref .int [] (L.procNext ++ "nsplits")
  let rTot : Op .int [] := .ref .int [] (L.proc ++ "total_tiles")
  let rWtid : Op .int [] := .ref .int [] (L.proc ++ "warp_task_id")
  let rTstart : Op .int [] := .ref .int [] (L.proc ++ "tile_start")
  let rVlen : Op .int [] := .ref .int [] (L.proc ++ "valid_len")
  let rVal : Op .int [] := .ref .int [] (L.proc ++ "val")
  let rPinc : Op .int [] := .ref .int [] (L.proc ++ "prefix_inclusive")
  let rPtgt : Op .int [] := .ref .int [] (L.proc ++ "prefix_target")
  let rNti : Op .int [] := .ref .int [] (L.proc ++ "num_tiles_this_iter")
  let cWarps : Op .int [] := .castNatToInt (.constNat warps)
  [ .code [.assign .int [] (L.proc ++ "warp_task_id")
             (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rW)),
           .assign .int [] (L.proc ++ "tile_start")
             (.mul .int .nil rWtid (.castNatToInt (.constNat 32))),
           .assign .int [] (L.proc ++ "valid_len")
             (minIntOp (.castNatToInt (.constNat 32)) (.sub .int .nil rNsp rTstart)),
           .assign .bool [] (p1Ctrl ++ "_condition") (.gt .int .nil rVlen (.constInt 0))],
    .branch (p1Ctrl ++ "_condition")
      [.code [.assign .bool [] (p1Ctrl ++ "_0_0_condition") (.lt .int .nil (.castNatToInt rL) rVlen)],
       .branch (p1Ctrl ++ "_0_0_condition")
         [.code [.assign .ptr [] (siteReg (s + 4) "_arg0")
                   (.ptrAdd .nil (.ptrAdd .nil (.ref .ptr [] "out_splits") (.castIntToNat rTstart)) rL)],
          .site (mkLoadSite (s + 4) storage),
          .code [.assign .int [] (L.proc ++ "val") (.ref .int [] (siteReg (s + 4) "_result"))]]
         [.code [.assign .int [] (L.proc ++ "val") cast0Int32Op]],
       .code [.assign .int [] (helper h) rVal,
              .assign .nat [] (helper (h + 1)) rL,
              .assign .int [] (helper (h + 2)) rVlen,
              .assign .int [] (helper (h + 3)) (.constInt 1),
              .assign .bool [] (p1ShflCond ++ "_condition") (guardOp (helper (h + 2)) (helper (h + 3)))],
       .branch (p1ShflCond ++ "_condition")
         (warpPrefixArmNodes storage (helper h) (helper (h + 1)) (helper (h + 2))
           (helper (h + 3)) (helper (h + 4)) p1ShflCond [s + 5, s + 6, s + 7, s + 8, s + 9]) [],
       .code [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper h)),
              .assign .int [] (L.proc ++ "prefix_target") (.sub .int .nil rPinc rVal),
              .assign .bool [] (p1Ctrl ++ "_0_8_condition")
                (.eq .int .nil (.castNatToInt rL) (.sub .int .nil rVlen (.constInt 1)))],
       .branch (p1Ctrl ++ "_0_8_condition")
         [.code [.assign .ptr [] (siteReg (s + 10) "_arg0")
                   (.ptrAdd .nil (.ptrBase psum) (.castIntToNat rWtid)),
                 .assign .int [] (siteReg (s + 10) "_arg1") rPinc],
          .site (mkStoreSite (s + 10) storage)] []] [],
    .site (mkSyncSite (s + 11) storage),
    .code [.assign .int [] (L.proc ++ "num_tiles_this_iter")
             (minIntOp cWarps (.sub .int .nil rTot (.mul .int .nil rI cWarps))),
           .assign .bool [] (p2Ctrl ++ "_condition") (.eq .nat .nil rW (.constNat 0))],
    .branch (p2Ctrl ++ "_condition")
      [.code [.assign .bool [] (p2Ctrl ++ "_0_0_condition") (.lt .int .nil (.castNatToInt rL) rNti)],
       .branch (p2Ctrl ++ "_0_0_condition")
         [.code [.assign .ptr [] (siteReg (s + 12) "_arg0")
                   (.ptrAdd .nil (.ptrBase psum)
                     (.castIntToNat (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rL))))],
          .site (mkLoadSite (s + 12) storage),
          .code [.assign .int [] (L.proc ++ "val") (.ref .int [] (siteReg (s + 12) "_result"))]]
         [.code [.assign .int [] (L.proc ++ "val") cast0Int32Op]],
       .code [.assign .int [] (helper (h + 5)) rVal,
              .assign .nat [] (helper (h + 6)) rL,
              .assign .int [] (helper (h + 7)) rNti,
              .assign .int [] (helper (h + 8)) (.constInt 1),
              .assign .bool [] (p2ShflCond ++ "_condition") (guardOp (helper (h + 7)) (helper (h + 8)))],
       .branch (p2ShflCond ++ "_condition")
         (warpPrefixArmNodes storage (helper (h + 5)) (helper (h + 6)) (helper (h + 7))
           (helper (h + 8)) (helper (h + 9)) p2ShflCond [s + 13, s + 14, s + 15, s + 16, s + 17]) [],
       .code [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper (h + 5))),
              .assign .bool [] (p2Ctrl ++ "_0_7_condition") (.gt .int .nil rI (.constInt 0))],
       .branch (p2Ctrl ++ "_0_7_condition")
         [.code [.assign .ptr [] (siteReg (s + 18) "_arg0")
                   (.ptrAdd .nil (.ptrBase psum)
                     (.castIntToNat (.sub .int .nil (.mul .int .nil rI cWarps) (.constInt 1))))],
          .site (mkLoadSite (s + 18) storage),
          .code [.assign .int [] (L.proc ++ "prefix_inclusive")
                   (.add .int .nil rPinc (.ref .int [] (siteReg (s + 18) "_result")))]] [],
       .code [.assign .bool [] (p2Ctrl ++ "_0_8_condition") (.lt .int .nil (.castNatToInt rL) rNti)],
       .branch (p2Ctrl ++ "_0_8_condition")
         [.code [.assign .ptr [] (siteReg (s + 19) "_arg0")
                   (.ptrAdd .nil (.ptrBase psum)
                     (.castIntToNat (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rL)))),
                 .assign .int [] (siteReg (s + 19) "_arg1") rPinc],
          .site (mkStoreSite (s + 19) storage)] []] [],
    .site (mkSyncSite (s + 20) storage),
    .code [.assign .bool [] (p3Ctrl ++ "_condition") (.lt .int .nil (.castNatToInt rL) rVlen)],
    .branch (p3Ctrl ++ "_condition")
      [.code [.assign .bool [] (p3Ctrl ++ "_0_0_condition") (.gt .int .nil rWtid (.constInt 0))],
       .branch (p3Ctrl ++ "_0_0_condition")
         [.code [.assign .ptr [] (siteReg (s + 21) "_arg0")
                   (.ptrAdd .nil (.ptrBase psum) (.castIntToNat (.sub .int .nil rWtid (.constInt 1))))],
          .site (mkLoadSite (s + 21) storage),
          .code [.assign .int [] (L.proc ++ "prefix_target")
                   (.add .int .nil rPtgt (.ref .int [] (siteReg (s + 21) "_result")))]] [],
       .code [.assign .ptr [] (siteReg (s + 22) "_arg0")
                (.ptrAdd .nil (.ptrBase loc) (.castIntToNat (.add .int .nil rTstart (.castNatToInt rL)))),
              .assign .int [] (siteReg (s + 22) "_arg1") rPtgt],
       .site (mkStoreSite (s + 22) storage)] []]

/-- Exact compiled `MAJOR_ALIGN <= 1` `then`-arm `List Node`. -/
def scanSpecThen (L : ScanLayout) (loc psum : RegionName) (warps : Nat)
    (storage : List (RegionName × SignalStorage)) : List Node :=
  let loopCtrl := L.ctrl ++ "_0_2"
  [.code [.assign .int [] (L.proc ++ "total_tiles")
            (cdivIntOp (.ref .int [] (L.procNext ++ "nsplits")) 32),
          .assign .int [] (L.proc ++ "iters")
            (cdivIntOp (.ref .int [] (L.proc ++ "total_tiles")) warps),
          .assign .int [] (loopCtrl ++ "_start") (.constInt 0),
          .assign .int [] (loopCtrl ++ "_stop") (.ref .int [] (L.proc ++ "iters")),
          .assign .nat [] (loopCtrl ++ "_step") (.constNat 1)],
   .loop (L.proc ++ "i")
     (.intRange (loopCtrl ++ "_start") (loopCtrl ++ "_stop") (loopCtrl ++ "_step"))
     (scanSpecLoopBody L loc psum warps storage)]

/-- Full exact compiled scan `List Node` (prelude + `MAJOR_ALIGN <= 1` branch). -/
def scanSpecNodes (hasInputOff : Bool) (loc psum : RegionName) (align warps : Nat)
    (storage : List (RegionName × SignalStorage)) : List Node :=
  let L := scanLayout hasInputOff
  scanSpecPrelude L align storage ++
    [.branch (L.ctrl ++ "_condition") (scanSpecThen L loc psum warps storage) []]

/-! ## Fast factored extraction across all 15 `SourceDType`s -/

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
private theorem v1ScanFragment_payloadRep (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    v1ScanFragment? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
    v1ScanFragment? (all_to_all_v_2d_kernel (payloadRep payloadType) prof ins outs loc psum sig
        recv send stride E align warps rankInRow hasInputOff) := by
  cases payloadType <;> cases rankInRow <;> cases hasInputOff <;> rfl

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
private theorem v1ScanFragment_rep_rankInRow (prof ins outs loc psum sig recv send : RegionName)
    (stride E align warps : Nat) (rankInRow hasInputOff : Bool) :
    (v1ScanFragment? (all_to_all_v_2d_kernel .bf16 prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      v1ScanFragment? (all_to_all_v_2d_kernel .bf16 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff)) ∧
    (v1ScanFragment? (all_to_all_v_2d_kernel .i32 prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      v1ScanFragment? (all_to_all_v_2d_kernel .i32 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff)) ∧
    (v1ScanFragment? (all_to_all_v_2d_kernel .i64 prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      v1ScanFragment? (all_to_all_v_2d_kernel .i64 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff)) ∧
    (v1ScanFragment? (all_to_all_v_2d_kernel .u64 prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      v1ScanFragment? (all_to_all_v_2d_kernel .u64 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff)) := by
  cases rankInRow <;> cases hasInputOff <;> exact ⟨rfl, rfl, rfl, rfl⟩

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
private theorem v1ScanFragment_rep_spec (prof ins outs loc psum sig recv send : RegionName)
    (stride E align warps : Nat) (hasInputOff : Bool) :
    (v1ScanFragment? (all_to_all_v_2d_kernel .bf16 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage .bf16 prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            scanSpecThen (scanLayout hasInputOff) loc psum warps
              (v1SourceStorage .bf16 prof ins outs loc psum sig recv send))) ∧
    (v1ScanFragment? (all_to_all_v_2d_kernel .i32 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage .i32 prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            scanSpecThen (scanLayout hasInputOff) loc psum warps
              (v1SourceStorage .i32 prof ins outs loc psum sig recv send))) ∧
    (v1ScanFragment? (all_to_all_v_2d_kernel .i64 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage .i64 prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            scanSpecThen (scanLayout hasInputOff) loc psum warps
              (v1SourceStorage .i64 prof ins outs loc psum sig recv send))) ∧
    (v1ScanFragment? (all_to_all_v_2d_kernel .u64 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage .u64 prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            scanSpecThen (scanLayout hasInputOff) loc psum warps
              (v1SourceStorage .u64 prof ins outs loc psum sig recv send))) := by
  cases hasInputOff <;> exact ⟨rfl, rfl, rfl, rfl⟩

/-- **Headline (exact compiled scan extraction, all 15 `SourceDType`s).**
For all 15 payload types, both `rankInRow`, both `hasInputOff`, and all symbolic region names
and constexprs, the output-scan fragment extracted from `Kernels.all_to_all_v_2d_kernel` is
equal (`=`, zero erasure) to `(scanSpecPrelude, condReg, scanSpecThen)`. -/
theorem v1ScanFragment_eq (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    v1ScanFragment? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage payloadType prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            scanSpecThen (scanLayout hasInputOff) loc psum warps
              (v1SourceStorage payloadType prof ins outs loc psum sig recv send)) := by
  rw [v1ScanFragment_payloadRep, ← v1SourceStorage_payloadRep]
  have hr := v1ScanFragment_rep_rankInRow prof ins outs loc psum sig recv send stride E align warps rankInRow hasInputOff
  have hs := v1ScanFragment_rep_spec prof ins outs loc psum sig recv send stride E align warps hasInputOff
  cases payloadType with
  | i32 => exact hr.2.1.trans hs.2.1
  | i64 => exact hr.2.2.1.trans hs.2.2.1
  | u64 => exact hr.2.2.2.trans hs.2.2.2
  | _ => exact hr.1.trans hs.1

/-- **Exact executable node-list equality** between `v1CompiledScanNodes` and `scanSpecNodes`,
for all 15 `SourceDType`s, both routes, both `hasInputOff`, and all region names and constexprs. -/
theorem v1CompiledScanNodes_eq (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff =
      scanSpecNodes hasInputOff loc psum align warps
        (v1SourceStorage payloadType prof ins outs loc psum sig recv send) := by
  unfold v1CompiledScanNodes scanSpecNodes
  rw [v1ScanFragment_eq]

mutual
/-- Erase `CallSite.sourceStorage` on a node tree (the only field that depends on `payloadType`). -/
def stripStorageNode : Node → Node
  | .code ss => .code ss
  | .site s => .site { s with sourceStorage := [] }
  | .loop i b body => .loop i b (stripStorageNodes body)
  | .branch c y n => .branch c (stripStorageNodes y) (stripStorageNodes n)
  | .atomic id num sh a v m => .atomic id num sh a v m

def stripStorageNodes : List Node → List Node
  | [] => []
  | n :: rest => stripStorageNode n :: stripStorageNodes rest
end

private theorem stripStorageNodes_append (a b : List Node) :
    stripStorageNodes (a ++ b) = stripStorageNodes a ++ stripStorageNodes b := by
  induction a with
  | nil => rfl
  | cons x xs ih => simp [stripStorageNodes, ih]

private theorem stripStorage_warpPrefix (st : List (RegionName × SignalStorage))
    (v lane len ctr res cond : String) (ss : List Nat) :
    stripStorageNodes (warpPrefixArmNodes st v lane len ctr res cond ss) =
      warpPrefixArmNodes [] v lane len ctr res cond ss := by
  induction ss generalizing cond with
  | nil => rfl
  | cons s rest ih =>
    cases rest with
    | nil => rfl
    | cons s' rest' =>
      rw [warpPrefixArmNodes, warpPrefixArmNodes]
      simp only [List.cons_append, List.nil_append, stripStorageNodes, stripStorageNode, mkShflUpSite]
      rw [ih (cond ++ "_0_7")]

private theorem stripStorage_scanSpecNodes (hasInputOff : Bool) (loc psum : RegionName)
    (align warps : Nat) (st : List (RegionName × SignalStorage)) :
    stripStorageNodes (scanSpecNodes hasInputOff loc psum align warps st) =
      scanSpecNodes hasInputOff loc psum align warps [] := by
  unfold scanSpecNodes scanSpecPrelude scanSpecThen scanSpecLoopBody
  rw [stripStorageNodes_append]
  simp only [stripStorageNodes, stripStorageNode, mkLoadSite, mkStoreSite, mkSyncSite,
    stripStorage_warpPrefix]

/-- **Payload-type independence of the compiled scan IR.**
Across all 15 `SourceDType`s (and both `rankInRow`, all `prof, ins, outs, sig, recv, send, stride, E`),
the compiled scan prelude and flat `then`-arm have the exact same statements, control flow,
site IDs, calls, operands, and destination registers (differing only in `CallSite.sourceStorage`). -/
theorem v1CompiledScanNodes_stripStorage_all_dtypes (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    stripStorageNodes (v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      scanSpecNodes hasInputOff loc psum align warps [] := by
  rw [v1CompiledScanNodes_eq, stripStorage_scanSpecNodes]

/-! ## All-15-dtypes `v1_scan_flat_sites_all_dtypes` as a fast corollary of `v1ScanFragment_eq` -/

private theorem lastScan?_append_tail {pfx tail : List Node} {r : Stmt × RegName × List Node}
    (h : lastScan? tail = some r) : lastScan? (pfx ++ tail) = some r := by
  induction pfx with
  | nil => exact h
  | cons n rest ih =>
    cases n with
    | code pre =>
      cases rest with
      | nil =>
        cases tail with
        | nil => simp [lastScan?] at h
        | cons t ts =>
          cases t with
          | branch c yes no =>
            have hts : lastScan? ts = some r := by simpa [lastScan?] using h
            simp [lastScan?, hts]
          | _ => simpa [lastScan?] using h
      | cons n2 rest2 =>
        cases n2 with
        | branch c yes no =>
          simp only [List.cons_append, lastScan?]
          have h' : lastScan? (rest2 ++ tail) = some r := by
            have := ih
            simp only [List.cons_append, lastScan?] at this
            exact this
          -- `lastScan? (.code pre :: .branch c yes no :: (rest2 ++ tail))`
          -- reduces to `match lastScan? (rest2 ++ tail) with | some r => some r | ...`
          rw [h']
        | _ => simpa [List.cons_append, lastScan?] using ih
    | _ => simpa [List.cons_append, lastScan?] using ih

private theorem scanArm_of_v1ScanFragment {b : Body} {n0 n1 n2 n3 n4 n5 n6 : Node}
    {pre c0 : List Stmt} {c : RegName} {lv : RegName} {lb : LoopBounds} {lbody : List Node} {st : Stmt}
    (hf : v1ScanFragment? b = some ([n0, n1, n2, n3, n4, n5, n6, .code pre], c, [.code c0, .loop lv lb lbody]))
    (hlast : pre.getLast? = some st) :
    scanArm b = some (st, c, skL [.code c0, .loop lv lb lbody]) := by
  unfold v1ScanFragment? at hf
  cases hpid : (laneNodes? b).bind firstBranchThen? with
  | none => simp [hpid] at hf
  | some pid0 =>
    simp only [hpid, Option.bind_some] at hf
    split at hf
    · rename_i m0 m1 m2 m3 m4 m5 m6 m7 c' yes' else' site' hdrop
      simp only [Option.some.injEq, Prod.mk.injEq, List.cons.injEq] at hf
      obtain ⟨⟨h0, h1, h2, h3, h4, h5, h6, h7, -⟩, hc, hyes⟩ := hf
      subst h0 h1 h2 h3 h4 h5 h6 h7 hc hyes
      have hsplit : pid0 = pid0.take (pid0.length - 10) ++ pid0.drop (pid0.length - 10) :=
        (List.take_append_drop _ _).symm
      have htail : lastScan? [m0, m1, m2, m3, m4, m5, m6, .code pre, .branch c' [.code c0, .loop lv lb lbody] else', .site site'] =
          some (st, c', [.code c0, .loop lv lb lbody]) := by
        have h3 : lastScan? [.code pre, .branch c' [.code c0, .loop lv lb lbody] else', .site site'] =
            some (st, c', [.code c0, .loop lv lb lbody]) := by
          simp only [lastScan?, List.any_cons, hlast, Option.map_some]
          rfl
        have hlist : [m0, m1, m2, m3, m4, m5, m6, .code pre, .branch c' [.code c0, .loop lv lb lbody] else', .site site'] =
            [m0, m1, m2, m3, m4, m5, m6] ++ [.code pre, .branch c' [.code c0, .loop lv lb lbody] else', .site site'] := rfl
        rw [hlist]
        exact lastScan?_append_tail h3
      have hlastPid : lastScan? pid0 = some (st, c', [.code c0, .loop lv lb lbody]) := by
        rw [hsplit, hdrop]
        exact lastScan?_append_tail htail
      unfold scanArm
      rw [hpid, Option.bind_some, hlastPid]
      rfl
    · simp at hf

private theorem kindsL_skL_warpPrefix (st : List (RegionName × SignalStorage))
    (v lane len ctr res cond : String) (ss : List Nat) :
    kindsL (skL (warpPrefixArmNodes st v lane len ctr res cond ss)) =
      List.replicate ss.length (some .shflUp) := by
  induction ss generalizing cond with
  | nil => rfl
  | cons s rest ih =>
    cases rest with
    | nil => rfl
    | cons s' rest' =>
      rw [warpPrefixArmNodes]
      simp only [skL, skN, kindsL, kindsS, mkShflUpSite, callKind, List.nil_append, List.cons_append,
        List.append_nil, List.length_cons, List.replicate_succ]
      exact congrArg (some Kind.shflUp :: ·) (ih (cond ++ "_0_7"))

private theorem kindsL_skL_scanSpecThen (hasInputOff : Bool) (loc psum : RegionName)
    (warps : Nat) (st : List (RegionName × SignalStorage)) :
    kindsL (skL (scanSpecThen (scanLayout hasInputOff) loc psum warps st)) = flatKinds := by
  unfold scanSpecThen scanSpecLoopBody
  simp only [skL, skN, kindsL, kindsS, mkLoadSite, mkStoreSite, mkSyncSite, callKind,
    kindsL_skL_warpPrefix, List.length_cons, List.length_nil, List.replicate,
    List.append_nil, List.nil_append, List.cons_append, flatKinds]

/-- **Item 2 Headline (`v1_scan_flat_sites_all_dtypes`).**
For **all 15 `SourceDType` payload types**, both routes (`rankInRow`), both `hasInputOff`,
and all symbolic region names and constexprs, the compiled flat scan arm has the exact
site sequence `flatKinds` of D2:62–93. Proved directly from `v1ScanFragment_eq` without a
second 60-case root reduction. -/
theorem v1_scan_flat_sites_all_dtypes (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    (scanArm (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff)).map (fun (_, _, yes) => kindsL yes) =
      some flatKinds := by
  have harm := scanArm_of_v1ScanFragment
    (v1ScanFragment_eq payloadType prof ins outs loc psum sig recv send stride E align warps
      rankInRow hasInputOff)
    (by rfl)
  rw [harm]
  simp only [Option.map_some, Option.some.injEq]
  exact kindsL_skL_scanSpecThen hasInputOff loc psum warps _

/-! ## Static cursor well-formedness (`Nodes.atomicCasModes` and `nodesNoMem`) -/

private theorem atomicCasModes_append (a b : List Node) :
    Nodes.atomicCasModes (a ++ b) = (Nodes.atomicCasModes a && Nodes.atomicCasModes b) := by
  induction a with
  | nil => simp [Nodes.atomicCasModes]
  | cons x xs ih => simp [Nodes.atomicCasModes, ih, Bool.and_assoc]

private theorem warpPrefixArmNodes_atomicCasModes (st : List (RegionName × SignalStorage))
    (v lane len ctr res cond : String) (ss : List Nat) :
    Nodes.atomicCasModes (warpPrefixArmNodes st v lane len ctr res cond ss) = Bool.true := by
  induction ss generalizing cond with
  | nil => rfl
  | cons s rest ih =>
    cases rest with
    | nil => rfl
    | cons s' rest' =>
      rw [warpPrefixArmNodes]
      simp only [List.cons_append, List.nil_append, Nodes.atomicCasModes, Node.atomicCasModes,
        mkShflUpSite, Call.atomicCasModes, Bool.true_and, Bool.and_true]
      exact ih (cond ++ "_0_7")

/-- Every compiled scan node has valid `atomicCasModes` (in fact, zero CAS sites). -/
theorem scanSpecNodes_atomicCasModes (hasInputOff : Bool) (loc psum : RegionName)
    (align warps : Nat) (st : List (RegionName × SignalStorage)) :
    Nodes.atomicCasModes (scanSpecNodes hasInputOff loc psum align warps st) = Bool.true := by
  unfold scanSpecNodes scanSpecPrelude scanSpecThen scanSpecLoopBody
  rw [atomicCasModes_append]
  simp only [Nodes.atomicCasModes, Node.atomicCasModes, Call.atomicCasModes,
    mkLoadSite, mkStoreSite, mkSyncSite, warpPrefixArmNodes_atomicCasModes,
    Bool.true_and, Bool.and_true]

theorem v1CompiledScanNodes_atomicCasModes (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    Nodes.atomicCasModes (v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) = Bool.true := by
  rw [v1CompiledScanNodes_eq]
  exact scanSpecNodes_atomicCasModes hasInputOff loc psum align warps _

/-- Structural check: every `.code` node in a `List Node` contains only pure register
assignments and pure `ifThen` statements (no `Stmt.load`, `Stmt.store`, `Stmt.atomicAdd`,
or `Stmt.atomicRMW`). -/
def opNoMem : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .ref _ _ _ | .ptrBase _ => Bool.true
  | .full _ e | .broadcast e _ | .castNatToInt e | .castIntToNat e => opNoMem e
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b | .floorDiv _ _ a b | .mod _ _ a b
  | .lt _ _ a b | .le _ _ a b | .eq _ _ a b | .gt _ _ a b | .ge _ _ a b | .ne _ _ a b
  | .natRequire a b | .intRequire a b
  | .ptrAdd _ a b | .ptrSub _ a b => opNoMem a && opNoMem b
  | .where c a b | .ite c a b => opNoMem c && opNoMem a && opNoMem b
  | _ => Bool.false

mutual
def stmtNoMem : Stmt → Bool
  | .assign _ _ _ e => opNoMem e
  | .ifThen c bs => opNoMem c && stmtsNoMem bs
  | _ => Bool.false

def stmtsNoMem : List Stmt → Bool
  | [] => Bool.true
  | s :: rest => stmtNoMem s && stmtsNoMem rest
end

mutual
def nodeNoMem : Node → Bool
  | .code ss => stmtsNoMem ss
  | .site _ => Bool.true
  | .loop _ _ body => nodesNoMem body
  | .branch _ y n => nodesNoMem y && nodesNoMem n
  | .atomic .. => Bool.false

def nodesNoMem : List Node → Bool
  | [] => Bool.true
  | n :: rest => nodeNoMem n && nodesNoMem rest
end

private theorem nodesNoMem_append (a b : List Node) :
    nodesNoMem (a ++ b) = (nodesNoMem a && nodesNoMem b) := by
  induction a with
  | nil => simp [nodesNoMem]
  | cons x xs ih => simp [nodesNoMem, ih, Bool.and_assoc]

/-- Every `.code` statement in the compiled scan is pure register arithmetic (`nodesNoMem = true`). -/
theorem scanSpecNodes_noMem (hasInputOff : Bool) (loc psum : RegionName)
    (align warps : Nat) (st : List (RegionName × SignalStorage)) :
    nodesNoMem (scanSpecNodes hasInputOff loc psum align warps st) = Bool.true := by
  cases hasInputOff <;> rfl

theorem v1CompiledScanNodes_noMem (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    nodesNoMem (v1CompiledScanNodes payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) = Bool.true := by
  rw [v1CompiledScanNodes_eq]
  exact scanSpecNodes_noMem hasInputOff loc psum align warps _

#axiomsClean v1ScanFragment_eq
#axiomsClean v1CompiledScanNodes_eq
#axiomsClean v1CompiledScanNodes_stripStorage_all_dtypes
#axiomsClean v1_scan_flat_sites_all_dtypes
#axiomsClean scanSpecNodes_atomicCasModes
#axiomsClean v1CompiledScanNodes_atomicCasModes
#axiomsClean scanSpecNodes_noMem
#axiomsClean v1CompiledScanNodes_noMem
#print_trust_assumptions v1CompiledScanNodes_eq
#print_trust_assumptions v1_scan_flat_sites_all_dtypes

end VeriTile.Bench.AllToAllVdev2DOffset.ScanExtract
