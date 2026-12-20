import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExtract

/-! # D2 (#1530), compiled aligned output scan, UNSIGNED

The scan is the outer V1 output scan, not the scan of input offsets nested in the
exchange. The flat branch is erased only in the aligned view. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedExtract
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.ExchangeBridge
open VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExtract

/-- Recover the eight prelude nodes, branch register and original else arm from V1. -/
def v1AlignedFragment? (b : Body) : Option (List Node × RegName × List Node) :=
  ((laneNodes? b).bind firstBranchThen?).bind fun pid0 =>
    match pid0.drop (pid0.length - 10) with
    | [n0, n1, n2, n3, n4, n5, n6, n7, .branch c _ no, .site _] =>
      some ([n0, n1, n2, n3, n4, n5, n6, n7], c, no)
    | _ => none

/-- The executable aligned fragment retains the original branch guard. Use for align > 1. -/
def v1CompiledAlignedNodes (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) : List Node :=
  match v1AlignedFragment? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
      stride E align warps rankInRow hasInputOff) with
  | some (pre, c, no) => pre ++ [.branch c [] no]
  | none => []

/-- Signed frontend quotient for the row and alignment expressions. -/
def quotOp (a b : Op .int []) : Op .int [] :=
  let z : Op .int [] := .full [] (.constInt 0)
  let num : Op .int [] := .add .int .nil a z
  let den : Op .int [] := .add .int .nil z (.intRequire (.ne .int .nil b (.constInt 0)) b)
  .where (.lt .int .nil num z)
    (.sub .int .nil z (.floorDiv .int .nil (.sub .int .nil z num) den))
    (.floorDiv .int .nil num den)

/-- Signed frontend remainder, including the broadcast zeros. -/
def remOp (a b : Op .int []) : Op .int [] :=
  let z : Op .int [] := .full [] (.constInt 0)
  .sub .int .nil (.add .int .nil a z)
    (.mul .int .nil (.add .int .nil z (.intRequire (.ne .int .nil b (.constInt 0)) b)) (quotOp a b))

/-- D2:128 uses an indexed shuffle. The mask, value and index registers are assigned
immediately before the site in `rowEndLoop`. -/
def mkIndexSite (id : Nat) (storage : List (RegionName × SignalStorage)) : CallSite :=
  { mkShflUpSite id storage with
    call := .extra (.shuffle .index (mkArgSyntax (siteReg id "_arg0"))
      (mkArgSyntax (siteReg id "_arg1")) (mkArgSyntax (siteReg id "_arg2"))) }

/-- Compiled inner loop at D2:125–133. The actual shuffle operand is the updated
inclusive sum, including previous row-end adjustments in this iteration. -/
def rowEndLoop (L : ScanLayout) (align warps : Nat)
    (storage : List (RegionName × SignalStorage)) : Node :=
  let s := L.siteBase + 38
  let ctrl := L.ctrl ++ "_1_3_0_9_0_8"
  let cond := ctrl ++ "_0_1_condition"
  let p := L.proc
  let i : Op .int [] := .ref .int [] (p ++ "i")
  let k : Op .int [] := .ref .int [] (p ++ "k")
  let a : Op .int [] := .castNatToInt (.constNat align)
  let x : Op .int [] := .ref .int [] (p ++ "row_end_sum")
  let y : Op .int [] := .ref .int [] (p ++ "aligned_val")
  let v : Op .int [] := .ref .int [] (p ++ "prefix_inclusive")
  let g : Op .int [] := .ref .int [] (p ++ "g_tile_id")
  let n : Op .int [] := .ref .int [] (p ++ "num_tiles_per_row")
  let lane : Op .int [] := .castNatToInt (.ref .nat [] (p ++ "lane_id"))
  .loop (p ++ "k") (.intRange (ctrl ++ "_start") (ctrl ++ "_stop") (ctrl ++ "_step"))
    [.code [.assign .int [] (p ++ "g_tile_id")
              (.add .int .nil (.mul .int .nil i (.castNatToInt (.constNat warps))) k),
            .assign .bool [] cond
              (.eq .int .nil (remOp (.add .int .nil g (.constInt 1)) n) (.constInt 0))],
     .branch cond
       [.code [.assign .int [] (siteReg s "_arg0") (.constInt 4294967295),
               .assign .int [] (siteReg s "_arg1") v,
               .assign .int [] (siteReg s "_arg2") k],
        .site (mkIndexSite s storage),
        .code [.assign .int [] (p ++ "row_end_sum") (.ref .int [] (siteReg s "_result")),
               .assign .int [] (p ++ "aligned_val") (.mul .int .nil
                 (quotOp (.sub .int .nil (.add .int .nil x a) (.constInt 1)) a) a),
               .assign .int [] (p ++ "aligned_val") (.where (.gt .int .nil y a) y a),
               .assign .int [] (p ++ "delta") (.sub .int .nil y x),
               .ifThen (.ge .int .nil lane k)
                 [.assign .int [] (p ++ "prefix_inclusive")
                    (.add .int .nil v (.ref .int [] (p ++ "delta")))]]] []]

/-- Exact outer iteration. D2:108 and D2:139 use different guards. -/
def alignedLoopBody (L : ScanLayout) (loc psum : RegionName) (align warps : Nat)
    (storage : List (RegionName × SignalStorage)) : List Node :=
  let s := L.siteBase + 19
  let h := L.helperBase + 10
  let loopCtrl := L.ctrl ++ "_1_3"
  let p1Ctrl := loopCtrl ++ "_0_6"
  let p2Ctrl := loopCtrl ++ "_0_9"
  let p3Ctrl := loopCtrl ++ "_0_11"
  let p1ShflCond := p1Ctrl ++ "_0_5"
  let p2ShflCond := p2Ctrl ++ "_0_5"
  let rI : Op .int [] := .ref .int [] (L.proc ++ "i")
  let rW : Op .nat [] := .ref .nat [] (L.proc ++ "warp_id")
  let rL : Op .nat [] := .ref .nat [] (L.proc ++ "lane_id")
  let rN : Op .int [] := .ref .int [] (L.proc ++ "N")
  let rTiles : Op .int [] := .ref .int [] (L.proc ++ "num_tiles_per_row")
  let rCol : Op .int [] := .ref .int [] (L.proc ++ "col_tile_idx")
  let rRow : Op .int [] := .ref .int [] (L.proc ++ "row_idx")
  let size : Op .int [] := .castNatToInt (.constNat 32)
  let rTot : Op .int [] := .ref .int [] (L.proc ++ "total_tiles")
  let rWtid : Op .int [] := .ref .int [] (L.proc ++ "warp_task_id")
  let rTstart : Op .int [] := .ref .int [] (L.proc ++ "tile_start_flat")
  let rVlen : Op .int [] := .ref .int [] (L.proc ++ "valid_len")
  let rVal : Op .int [] := .ref .int [] (L.proc ++ "val")
  let rPinc : Op .int [] := .ref .int [] (L.proc ++ "prefix_inclusive")
  let rPtgt : Op .int [] := .ref .int [] (L.proc ++ "prefix_target")
  let rNti : Op .int [] := .ref .int [] (L.proc ++ "num_tiles_this_iter")
  let cWarps : Op .int [] := .castNatToInt (.constNat warps)
  [ .code [.assign .int [] (L.proc ++ "warp_task_id")
             (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rW)),
           .assign .int [] (L.proc ++ "row_idx") (quotOp rWtid rTiles),
           .assign .int [] (L.proc ++ "col_tile_idx") (remOp rWtid rTiles),
           .assign .int [] (L.proc ++ "tile_start_flat")
             (.add .int .nil (.mul .int .nil rRow rN) (.mul .int .nil rCol size)),
           .assign .int [] (L.proc ++ "valid_len")
             (minIntOp size (.sub .int .nil rN (.mul .int .nil rCol size))),
           .assign .bool [] (L.proc ++ "is_valid_tile")
             (.boolAnd .nil (.lt .int .nil rWtid rTot) (.gt .int .nil rVlen (.constInt 0))),
           .assign .bool [] (p1Ctrl ++ "_condition") (.ref .bool [] (L.proc ++ "is_valid_tile"))],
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
       .code [.assign .int [] (p2Ctrl ++ "_0_8_start") (.constInt 0),
              .assign .int [] (p2Ctrl ++ "_0_8_stop") rNti,
              .assign .nat [] (p2Ctrl ++ "_0_8_step") (.constNat 1)],
       rowEndLoop L align warps storage,
       .code [.assign .bool [] (p2Ctrl ++ "_0_9_condition") (.lt .int .nil (.castNatToInt rL) rNti)],
       .branch (p2Ctrl ++ "_0_9_condition")
         [.code [.assign .ptr [] (siteReg (s + 20) "_arg0")
                   (.ptrAdd .nil (.ptrBase psum)
                     (.castIntToNat (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rL)))),
                 .assign .int [] (siteReg (s + 20) "_arg1") rPinc],
          .site (mkStoreSite (s + 20) storage)] []] [],
    .site (mkSyncSite (s + 21) storage),
    .code [.assign .bool [] (p3Ctrl ++ "_condition") (.lt .int .nil (.castNatToInt rL) rVlen)],
    .branch (p3Ctrl ++ "_condition")
      [.code [.assign .bool [] (p3Ctrl ++ "_0_0_condition") (.gt .int .nil rWtid (.constInt 0))],
       .branch (p3Ctrl ++ "_0_0_condition")
         [.code [.assign .ptr [] (siteReg (s + 22) "_arg0")
                   (.ptrAdd .nil (.ptrBase psum) (.castIntToNat (.sub .int .nil rWtid (.constInt 1))))],
          .site (mkLoadSite (s + 22) storage),
          .code [.assign .int [] (L.proc ++ "prefix_target")
                   (.add .int .nil rPtgt (.ref .int [] (siteReg (s + 22) "_result")))]] [],
       .code [.assign .ptr [] (siteReg (s + 23) "_arg0")
                (.ptrAdd .nil (.ptrBase loc) (.castIntToNat (.add .int .nil rTstart (.castNatToInt rL)))),
              .assign .int [] (siteReg (s + 23) "_arg1") rPtgt],
       .site (mkStoreSite (s + 23) storage)] []]

/-- Exact compiled `MAJOR_ALIGN > 1` `else`-arm `List Node`. -/
def alignedSpecElse (L : ScanLayout) (loc psum : RegionName) (align warps : Nat)
    (storage : List (RegionName × SignalStorage)) : List Node :=
  let loopCtrl := L.ctrl ++ "_1_3"
  [.code [.assign .int [] (L.proc ++ "num_tiles_per_row")
            (cdivIntOp (.ref .int [] (L.proc ++ "N")) 32),
          .assign .int [] (L.proc ++ "total_tiles")
            (.mul .int .nil (.ref .int [] (L.proc ++ "M"))
              (.ref .int [] (L.proc ++ "num_tiles_per_row"))),
          .assign .int [] (L.proc ++ "iters")
            (cdivIntOp (.ref .int [] (L.proc ++ "total_tiles")) warps),
          .assign .int [] (loopCtrl ++ "_start") (.constInt 0),
          .assign .int [] (loopCtrl ++ "_stop") (.ref .int [] (L.proc ++ "iters")),
          .assign .nat [] (loopCtrl ++ "_step") (.constNat 1)],
   .loop (L.proc ++ "i")
     (.intRange (loopCtrl ++ "_start") (loopCtrl ++ "_stop") (loopCtrl ++ "_step"))
     (alignedLoopBody L loc psum align warps storage)]

/-- Full exact compiled scan `List Node` (prelude + `MAJOR_ALIGN > 1` branch). -/
def alignedSpecNodes (hasInputOff : Bool) (loc psum : RegionName) (align warps : Nat)
    (storage : List (RegionName × SignalStorage)) : List Node :=
  let L := scanLayout hasInputOff
  scanSpecPrelude L align storage ++
    [.branch (L.ctrl ++ "_condition") [] (alignedSpecElse L loc psum align warps storage)]

/-! ## Fast factored extraction across all 15 `SourceDType`s -/

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
private theorem v1AlignedFragment_payloadRep (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    v1AlignedFragment? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
    v1AlignedFragment? (all_to_all_v_2d_kernel (payloadRep payloadType) prof ins outs loc psum sig
        recv send stride E align warps rankInRow hasInputOff) := by
  cases payloadType <;> cases rankInRow <;> cases hasInputOff <;> rfl

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
private theorem v1AlignedFragment_rep_rankInRow (prof ins outs loc psum sig recv send : RegionName)
    (stride E align warps : Nat) (rankInRow hasInputOff : Bool) :
    (v1AlignedFragment? (all_to_all_v_2d_kernel .bf16 prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      v1AlignedFragment? (all_to_all_v_2d_kernel .bf16 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff)) ∧
    (v1AlignedFragment? (all_to_all_v_2d_kernel .i32 prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      v1AlignedFragment? (all_to_all_v_2d_kernel .i32 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff)) ∧
    (v1AlignedFragment? (all_to_all_v_2d_kernel .i64 prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      v1AlignedFragment? (all_to_all_v_2d_kernel .i64 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff)) ∧
    (v1AlignedFragment? (all_to_all_v_2d_kernel .u64 prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      v1AlignedFragment? (all_to_all_v_2d_kernel .u64 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff)) := by
  cases rankInRow <;> cases hasInputOff <;> exact ⟨rfl, rfl, rfl, rfl⟩

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
private theorem v1AlignedFragment_rep_spec (prof ins outs loc psum sig recv send : RegionName)
    (stride E align warps : Nat) (hasInputOff : Bool) :
    (v1AlignedFragment? (all_to_all_v_2d_kernel .bf16 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage .bf16 prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            alignedSpecElse (scanLayout hasInputOff) loc psum align warps
              (v1SourceStorage .bf16 prof ins outs loc psum sig recv send))) ∧
    (v1AlignedFragment? (all_to_all_v_2d_kernel .i32 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage .i32 prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            alignedSpecElse (scanLayout hasInputOff) loc psum align warps
              (v1SourceStorage .i32 prof ins outs loc psum sig recv send))) ∧
    (v1AlignedFragment? (all_to_all_v_2d_kernel .i64 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage .i64 prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            alignedSpecElse (scanLayout hasInputOff) loc psum align warps
              (v1SourceStorage .i64 prof ins outs loc psum sig recv send))) ∧
    (v1AlignedFragment? (all_to_all_v_2d_kernel .u64 prof ins outs loc psum sig recv send
        stride E align warps Bool.true hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage .u64 prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            alignedSpecElse (scanLayout hasInputOff) loc psum align warps
              (v1SourceStorage .u64 prof ins outs loc psum sig recv send))) := by
  cases hasInputOff <;> exact ⟨rfl, rfl, rfl, rfl⟩

/-- **Headline (exact compiled scan extraction, all 15 `SourceDType`s).**
For all 15 payload types, both `rankInRow`, both `hasInputOff`, and all symbolic region names
and constexprs, the output-scan fragment extracted from `Kernels.all_to_all_v_2d_kernel` is
equal (`=`, zero erasure) to `(scanSpecPrelude, condReg, alignedSpecElse)`. -/
theorem v1AlignedFragment_eq (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    v1AlignedFragment? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff) =
      some (scanSpecPrelude (scanLayout hasInputOff) align
              (v1SourceStorage payloadType prof ins outs loc psum sig recv send),
            (scanLayout hasInputOff).ctrl ++ "_condition",
            alignedSpecElse (scanLayout hasInputOff) loc psum align warps
              (v1SourceStorage payloadType prof ins outs loc psum sig recv send)) := by
  rw [v1AlignedFragment_payloadRep, ← v1SourceStorage_payloadRep]
  have hr := v1AlignedFragment_rep_rankInRow prof ins outs loc psum sig recv send stride E align warps rankInRow hasInputOff
  have hs := v1AlignedFragment_rep_spec prof ins outs loc psum sig recv send stride E align warps hasInputOff
  cases payloadType with
  | i32 => exact hr.2.1.trans hs.2.1
  | i64 => exact hr.2.2.1.trans hs.2.2.1
  | u64 => exact hr.2.2.2.trans hs.2.2.2
  | _ => exact hr.1.trans hs.1

/-- **Exact executable node-list equality** between `v1CompiledAlignedNodes` and `alignedSpecNodes`,
for all 15 `SourceDType`s, both routes, both `hasInputOff`, and all region names and constexprs. -/
theorem v1CompiledAlignedNodes_eq (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    v1CompiledAlignedNodes payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff =
      alignedSpecNodes hasInputOff loc psum align warps
        (v1SourceStorage payloadType prof ins outs loc psum sig recv send) := by
  unfold v1CompiledAlignedNodes alignedSpecNodes
  rw [v1AlignedFragment_eq]

#axiomsClean v1AlignedFragment_eq
#axiomsClean v1CompiledAlignedNodes_eq
#print_trust_assumptions v1CompiledAlignedNodes_eq

/-! ## Address controls for the public aligned call (D2:718–733)

D2:678–695 sets 32 warps. Take two ranks, a BF16 payload and alignment 2. In the
rank-in-row route, root M = world_size and root N = E, swapped at D2:264–265.
Both controls concern the addresses produced by a scan lane. They do not assert
that a distributed execution has committed the events, or that its waits are enabled.
-/

namespace Control

open Lean Elab Tactic Meta in
/-- The kernel checks the complete definitional equality without duplicating the reduction
in the elaborator, as for T04 WholePath. -/
local elab "aligned_kernel_rfl" : tactic => liftMetaFinishingTactic fun g => do
  let some (_, lhs, _) := (← whnfR (← g.getType)).eq? | throwError "expected equality"
  g.assign (← mkEqRefl lhs)

def args (t : Nat) (shuffle : LanguageExtra.Shuffle → Nat → Nat → Nat → Int) :
    LaunchArgs where
  agent := .thread ⟨0, [0]⟩ 0 t
  numRanks := 2
  symmetric := fun _ => Bool.true
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false
  threadCount := 32 * 32
  warpPremise := some { laneId := fun _ lane _ => lane % 32, shuffle := shuffle }

def initial (E : Nat) : BlockState :=
  let s : BlockState := default
  let s := s.setReg "M" .nat [] (Tile.scalar 2)
  let s := s.setReg "N" .nat [] (Tile.scalar E)
  s.setReg "out_splits" .ptr [] (Tile.scalar ("out", 0))

/-- One lane's first n projected events. Continue through barriers and use `value`
for the sole load of each probe. A projection failure or early termination yields none. -/
noncomputable def project (a : LaunchArgs) (value : Int) :
    Nat → Cursor → BlockState → Option (List Event)
  | 0, _, _ => some []
  | n + 1, pc, s => do
    let cut ← pc.prepare a s
    let (g, next) ← cut.next
    guard g.tail.isEmpty
    let rest := next.resume g (if g.readLane.isSome then [some (.of .int value)] else [])
    return g.head.event :: (← project a value n rest cut.evaluated.state)

noncomputable def trace (E t n : Nat) (value : Int)
    (shuffle : LanguageExtra.Shuffle → Nat → Nat → Nat → Int) : Option (List Event) :=
  let nodes := v1CompiledAlignedNodes .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"
    16 E 2 32 Bool.true Bool.false
  project (args t shuffle) value n { work := [.code nodes], wholeSimt := Bool.true } (initial E)

def arrival : Event :=
  .bump ⟨.phase ⟨0, [0]⟩ 0, .add, 1, .atomic .cta .release⟩

def gate (round : Nat) : Event :=
  .wait (.phase ⟨0, [0]⟩ 0) .ge (round * 1024) (.atomic .cta .acquire)

/-- D2:543,562–564, in elements. -/
def locSize (E : Nat) : Nat := 2 * E
def psumSize (E : Nat) : Nat := 2 * ((locSize E + 31) / 32)

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
/-- Two valid row tiles. Warp 2 lane 0 skips D2:108, then passes D2:139.
Its carry load is in bounds. The output index equals the length of the entire allocation. -/
theorem invalidTile (value : Int) (shuffle : LanguageExtra.Shuffle → Nat → Nat → Nat → Int) :
    trace 2 64 6 value shuffle = some [arrival, gate 1, arrival, gate 2,
      .access .load ⟨.global 0, "psum", 1⟩ (.atomic .gpu .relaxed),
      .access .store ⟨.global 0, "loc", 4⟩ (.atomic .gpu .relaxed)] ∧
      1 < psumSize 2 ∧ locSize 2 = 4 := by
  refine ⟨?_, by decide⟩
  unfold trace
  rw [v1CompiledAlignedNodes_eq]
  aligned_kernel_rfl


open private stepPrefixStmt from VeriTile.Dist.Frontend.TritonDist.Segments

/-- Expose a guarded single assignment without reducing the opaque well-founded
recursor of stepStmt. -/
private theorem guarded (c : Op .bool []) (d : TileDType) (sh : TileShape)
    (name : RegName) (v : Op d sh) (s : BlockState) :
    stepPrefixStmt (.ifThen c [.assign d sh name v]) s =
      (do
        let b ← evalOp c s
        if b.data PUnit.unit then stepPrefixStmt (.assign d sh name v) s else some s) := by
  simp only [stepPrefixStmt, stepStmt, stepStmts]
  cases evalOp c s with
  | none => rfl
  | some t =>
    simp only [Bind.bind, Option.bind_some]
    split
    · cases evalOp v s <;> rfl
    · rfl

private theorem contextEq (slow fast : Option BlockState) (rhs : Option (List Event))
    (f : Option BlockState → Option (List Event)) (h : slow = fast)
    (next : f fast = rhs) : f slow = rhs := (congrArg f h).trans next

open Lean Meta Elab Tactic in
/-- Peel the next guarded update along the kernel's reduction path.
Only the equation `guarded`, congruence and definitional equality enter the proof. -/
local elab "aligned_guard" : tactic => withMainContext do
  let g ← getMainGoal
  let some (_, lhs, rhs) := (← g.getType').eq? | throwError "expected equality"
  let mut e := lhs
  let mut frames : List (Expr × Nat) := []
  for _ in [:30] do
    if e.isAppOf ``stepPrefixStmt then break
    let .ok w := Kernel.whnf (← getEnv) (← getLCtx) e | throwError "cannot reduce"
    let some n := w.getAppFn.constName? | throwError "expected recursor"
    let .recInfo ri ← getConstInfo n | throwError "expected recursor"
    let i := ri.getMajorIdx
    frames := (w, i) :: frames
    e := w.getAppArgs[i]!
  unless e.isAppOfArity ``stepPrefixStmt 2 do throwError "missing prefix statement"
  let s := e.getArg! 1
  let .ok st := Kernel.whnf (← getEnv) (← getLCtx) (e.getArg! 0) | throwError "expected if"
  unless st.isAppOfArity ``Stmt.ifThen 2 do throwError "expected conditional"
  let c := st.getArg! 0
  let body := st.getArg! 1
  unless body.isAppOfArity ``List.cons 3 do throwError "expected nonempty body"
  let upd := body.getArg! 1
  unless upd.isAppOfArity ``Stmt.assign 4 do throwError "expected assignment"
  let h := mkAppN (mkConst ``guarded) (#[c] ++ upd.getAppArgs ++ #[s])
  let f ← withLocalDeclD `x (← inferType e) fun x => do
    let mut t := x
    for (w, i) in frames do
      t := mkAppN w.getAppFn (w.getAppArgs.set! i t)
    mkLambdaFVars #[x] t
  let some (_, slow, fast) := (← inferType h).eq? | throwError "expected equation"
  let g' ← mkFreshExprSyntheticOpaqueMVar (← mkEq (mkApp f fast) rhs)
  g.assign (mkAppN (mkConst ``contextEq) #[slow, fast, rhs, f, h, g'])
  replaceMainGoal [g'.mvarId!]

/-- Responses for lane 1 of the third tile when both split counts are 1.
The first up-shuffle returns 1. Lane 1 does not add the second response.
This fixture makes no assumption about the behavior of other lanes. -/
def thirdTileShuffle : LanguageExtra.Shuffle → Nat → Nat → Nat → Int :=
  fun _ _ _ step => if step = 1 then 1 else 2

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
/-- Three valid row tiles. Warp 2 lane 1 loads the last split and is the last
valid lane of this tile. The D2:114 store alone exceeds the host partial table. -/
theorem shortPartialTable :
    trace 3 65 2 1 thirdTileShuffle = some [
      .access .load ⟨.global 0, "out", 5⟩ (.atomic .gpu .relaxed),
      .access .store ⟨.global 0, "psum", 2⟩ (.atomic .gpu .relaxed)] ∧
      5 < locSize 3 ∧ psumSize 3 = 2 := by
  refine ⟨?_, by decide⟩
  unfold trace
  rw [v1CompiledAlignedNodes_eq]
  aligned_guard
  aligned_guard
  aligned_kernel_rfl

#axiomsClean invalidTile
#axiomsClean shortPartialTable
#print_trust_assumptions invalidTile
#print_trust_assumptions shortPartialTable
end Control

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedExtract
