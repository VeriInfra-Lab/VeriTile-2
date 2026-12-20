import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.OffsetLayout
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ExchangeBridge
import VeriTile.Dist.Frontend.TritonExt.WarpPremise
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#184), part 3: the scan computes the offset table (unbounded-`Int` model; superseded for A16 by `ScanI32` and `ScanLanes`)

Discharges the `ScanGap` premise of `OffsetLayout.Route.pull_allToAllV` for the
`MAJOR_ALIGN ≤ 1` branch of `single_block_prefix_sum_kernel_scan_scan` (D2:61–93, called at
D2:260–268 with `exclusive = True`) on the unbounded-`Int` transcription `WarpPremise.D2ScanRun`.
Because A16 (PrimitiveSources.md §7, clause 5) covers `i32` operands only, `v1_scan_allToAllV`
below does **not** cite `Assumption.cuda_warp_shuffle_premise` (`#print_trust_assumptions`: `none`);
the `i32`-scoped A16 theorems live in `ScanI32.v1_scan_allToAllV_i32` (model level) and
`ScanLanes.v1_executed_scan_allToAllV` (executed compiled lanes):

1. **`scan_exclScan`.** Every run of D2's two-level block scan (`WarpPremise.D2ScanRun`,
   `cdiv (cdiv nsplits 32) numWarps` iterations) under `D2ScanPremises` leaves
   `res j = exclScan x j` for every `j < nsplits`, for natural split counts `x`.
   `D2ScanPremises` is: A16's geometry (`WarpGeometry (numWarps * 32)`); the clause-2 value
   contract of `__shfl_up_sync` at every taken stride of both phases on unbounded `Int`
   (`phase1ShflUp`, `phase2ShflUp`); all 32 lanes active at every taken stride (`phase1Uniform`,
   `phase2Uniform`; assumed here, not proved); and the launch bound `numWarps ≤ 32` (`warpsBound`).
2. **`scan_gap`, `scan_fits_i32`.** Its table, read back as naturals, satisfies `ScanGap`; when
   the total row count is below `2^31`, every entry fits in `int32` (A16 status link (f) for the table
   entries; the phase-1 and phase-2 shuffle operands are not bounded here).
3. **`v1_scan_allToAllV`.** Unconditional-premise model theorem over unbounded `Int` (does not cite
   A16; `#print_trust_assumptions`: `none`, superseded for A16 by `ScanI32.v1_scan_allToAllV_i32`
   and `ScanLanes.v1_executed_scan_allToAllV`): if each receiver's scan runs on its exchanged
   `out_splits` (Headline 1 of part 1) under `ReceiverScans`, V1's completed gets satisfy the
   signed S7 `AllToAllV` for every expert with the scan's own table: `ScanGap` is no longer a
   premise.
4. **`v1_scan_flat_arm`, `v1_scan_flat_sites`, `v1_scan_warp_prefix`.** In the compiled V1 root
   (`Kernels.all_to_all_v_2d_kernel`, every route, `has_input_off`, region names and
   constexprs): for every payload type, the output scan selects its flat arm by
   `MAJOR_ALIGN <= 1` (`v1_scan_flat_arm`); for the BF16 payload only, the arm has the site
   sequence of D2:62–93 (`v1_scan_flat_sites`); and for every payload type, it contains exactly
   the two five-guard `warp_prefix_sum_kernel` expansions (D2:71, D2:82) that `D2ScanIter`
   transcribes (`v1_scan_warp_prefix`), each
   shuffle taking the running sum, the doubling counter `1, 2, 4, 8, 16` (A16 link (b)) and the
   mask literal `0xFFFFFFFF` (link (c)).
   Proved by reduction of the actual root.

Instance `instance_scan` (two ranks, two experts, one warp: table `[0, 1, 3, 5]`); negative
`wrong_shuffle_breaks` (a shuffle that returns `0` instead of the lower lane's value gives a
table that violates `ScanGap`).

**Scope.** `D2ScanRun` is the hand transcription of D2:61–93 in `WarpPremise` (#1137, c1′); it is
tied to the compiled code by the shape theorems of item 4, not by executing the compiled lane
programs. The A16 status row requires these frontend links before a ledger row cites A16 for
the lowered body: the oracle input is each lane's real `val` at the same dynamic step (a),
uniform non-negative stride (b, item 4), mask `0xFFFFFFFF` (c, item 4), same program point
(d), `numWarps * 32 = threadCount` (e), `int32` range (f, for the table entries only,
`scan_fits_i32`); (a), (d) and (e) remain, and (f) for the shuffle operands. The `MAJOR_ALIGN > 1` branch (the `else` branch, D2:94–142,
`__shfl_sync_i32` row alignment) is not covered. The barrier-separated phases' memory (`partial_sum_ptr`,
D2:73–92) are fields of `D2ScanIter`, not loads and stores of the execution model. The register
and site names are those the frontend generates; the theorems fix them.

This part rests on the signed A16 premise (signed 2026-12-06); the D2 row cites A16 only after the independent clause-by-clause check that the Lean premises match the signed text (#1137) and the root-level links listed in #1255. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset VeriTile.Bench.AllToAllVdev2DOffset.ExchangeBridge
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open scoped BigOperators

/-- The iteration count `iters = cdiv(cdiv(nsplits, 32), num_warps)` of D2:62–63. -/
def iters (nsplits numWarps : Nat) : Nat :=
  VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv
    (VeriTile.Dist.Frontend.TritonExt.WarpPremise.cdiv nsplits 32) numWarps

theorem exclScan_eq_sum (x : Nat → Nat) (j : Nat) :
    (Route.exclScan x j : Int) = ∑ m ∈ Finset.range j, (x m : Int) := by
  induction j with
  | zero => simp [Route.exclScan]
  | succ j ih => rw [Route.exclScan, Finset.sum_range_succ, ← ih]; push_cast; rfl

/-- **Headline 1.** Under the A16 shuffle premises (`D2ScanPremises`), every run of the
two-level scan with `exclusive = True` on natural counts `x` computes the flat exclusive
prefix sum `exclScan x`. -/
theorem scan_exclScan (nsplits numWarps : Nat) (x : Nat → Nat)
    (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int) (a1 : Nat → Nat → Nat → Fin 32 → Bool)
    (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int) (a2 : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises nsplits numWarps (iters nsplits numWarps) o1 a1 o2 a2)
    (pFinal res : Nat → Int)
    (hrun : D2ScanRun nsplits numWarps Bool.true (fun m => (x m : Int)) o1 a1 o2 a2
      (iters nsplits numWarps) pFinal res) :
    ∀ j < nsplits, res j = Route.exclScan x j := by
  intro j hj
  rw [d2_scan_majorAlign1_correct nsplits numWarps Bool.true _ o1 a1 o2 a2 hPrem pFinal res hrun j hj,
    exclScan_eq_sum]
  rfl

/-- The table as the natural numbers the gets use (`local_split_offset` is `int32`). -/
def table (res : Nat → Int) (k : Nat) : Nat := (res k).toNat

/-- **Headline 2a.** The scan's table leaves each task's interval before the next one. -/
theorem scan_gap (nsplits numWarps : Nat) (x : Nat → Nat)
    (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int) (a1 : Nat → Nat → Nat → Fin 32 → Bool)
    (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int) (a2 : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises nsplits numWarps (iters nsplits numWarps) o1 a1 o2 a2)
    (pFinal res : Nat → Int)
    (hrun : D2ScanRun nsplits numWarps Bool.true (fun m => (x m : Int)) o1 a1 o2 a2
      (iters nsplits numWarps) pFinal res) :
    Route.ScanGap (table res) x nsplits := by
  intro k hk hk1
  have h := scan_exclScan nsplits numWarps x o1 a1 o2 a2 hPrem pFinal res hrun
  simp only [table, h k hk, h (k + 1) hk1, Int.toNat_natCast, Route.exclScan, Nat.le_refl]

/-- **Headline 2b (A16 link (f) for the table entries).** If all rows together are fewer than `2^31`, every table
entry is a non-negative `int32`. -/
theorem scan_fits_i32 (nsplits numWarps : Nat) (x : Nat → Nat)
    (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int) (a1 : Nat → Nat → Nat → Fin 32 → Bool)
    (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int) (a2 : Nat → Nat → Fin 32 → Bool)
    (hPrem : D2ScanPremises nsplits numWarps (iters nsplits numWarps) o1 a1 o2 a2)
    (pFinal res : Nat → Int)
    (hrun : D2ScanRun nsplits numWarps Bool.true (fun m => (x m : Int)) o1 a1 o2 a2
      (iters nsplits numWarps) pFinal res)
    (hfit : Route.exclScan x nsplits < 2 ^ 31) :
    ∀ j < nsplits, 0 ≤ res j ∧ res j < 2 ^ 31 := by
  intro j hj
  have hmono : ∀ a b, a ≤ b → Route.exclScan x a ≤ Route.exclScan x b := by
    intro a b hab
    induction b, hab using Nat.le_induction with
    | base => exact Nat.le_refl _
    | succ b _ ih => exact Nat.le_trans ih (Nat.le_add_right _ _)
  rw [scan_exclScan nsplits numWarps x o1 a1 o2 a2 hPrem pFinal res hrun j hj]
  have := hmono j nsplits (Nat.le_of_lt hj)
  omega

/-- One scan run per receiver `d`, on its exchanged counts, with its premises. -/
structure ReceiverScans (p : Route) (inSplits : Nat → Nat → Nat) (numWarps : Nat)
    (res : Nat → Nat → Int) : Prop where
  run : ∀ d < p.W, ∃ (o1 : Nat → Nat → Nat → WarpVec Int → Fin 32 → Int)
      (a1 : Nat → Nat → Nat → Fin 32 → Bool) (o2 : Nat → Nat → WarpVec Int → Fin 32 → Int)
      (a2 : Nat → Nat → Fin 32 → Bool) (pFinal : Nat → Int),
    D2ScanPremises p.nsplits numWarps (iters p.nsplits numWarps) o1 a1 o2 a2 ∧
    D2ScanRun p.nsplits numWarps Bool.true (fun m => (p.outSplits inSplits d m : Int)) o1 a1 o2 a2
      (iters p.nsplits numWarps) pFinal (res d)

variable {ι : Type}

/-- **Headline 3 (unbounded-`Int` model theorem; does not cite A16).**
With each receiver's scan run on its exchanged `out_splits` under the unbounded-`Int`
`ReceiverScans` premise, V1's completed gets (any covering order, e.g. the CTA order of
D2:283–285) satisfy the signed S7 `AllToAllV` of every expert with the scan's own table, which
also equals `localOffSpec` of part 1 for `MAJOR_ALIGN ≤ 1`. Superseded for A16 by
`ScanI32.v1_scan_allToAllV_i32` (model level) and `ScanLanes.v1_executed_scan_allToAllV`
(executed compiled lanes), which enforce A16 clause 5 (`FitsI32`). -/
theorem v1_scan_allToAllV
    (p : Route) (A numWarps numPid : Nat) (hA : A ≤ 1) (hnp : 0 < numPid)
    (inSplits inOff : Nat → Nat → Nat) (res : Nat → Nat → Int)
    (hscan : ReceiverScans p inSplits numWarps res)
    (send init : RankTensor p.W (Nat × ι)) {e : Nat} (he : e < p.E) :
    (∀ d < p.W, ∀ k < p.nsplits, table (res d) k = p.localOffSpec A inSplits d k) ∧
    AllToAllV (p.layout inSplits inOff (fun d => table (res d)) e) send
      (p.pull inSplits inOff (fun d => table (res d)) (fun d => p.v1Order d numPid) send init) := by
  refine ⟨?_, ?_⟩
  · intro d hd k hk
    obtain ⟨o1, a1, o2, a2, pF, hPrem, hrun⟩ := hscan.run d hd
    simp only [table, scan_exclScan _ _ _ o1 a1 o2 a2 hPrem pF _ hrun k hk, Int.toNat_natCast,
      Route.localOffSpec, if_pos hA]
  · apply p.pull_allToAllV
    · intro d hd
      obtain ⟨o1, a1, o2, a2, pF, hPrem, hrun⟩ := hscan.run d hd
      exact scan_gap _ _ _ o1 a1 o2 a2 hPrem pF _ hrun
    · intro d _ k hk; exact (p.mem_v1Order d numPid hnp k).mpr hk
    · intro d _ k hk; exact (p.mem_v1Order d numPid hnp k).mp hk
    · exact he

/-! ## The compiled scan in V1 (A16 links (b), (c) per site)

`v1_scan_flat_arm` and `v1_scan_warp_prefix` read the compiled V1 root (`Kernels.all_to_all_v_2d_kernel`). In the
`pid == 0` lane program, the last top-level branch with a loop is the output scan's
`if MAJOR_ALIGN <= 1` (D2:61, inlined from D2:260–268): its condition register is assigned
`MAJOR_ALIGN <= 1`; its `then` arm (D2:62–93) has, for the BF16 payload, the site sequence
`flatKinds`; and, for every payload type, it holds exactly two
`warp_prefix_sum_kernel` expansions (D2:71 and D2:82), each the five nested guards of the pinned
helper with the stride counter starting at `1`, the guard `i < min(len * 2, 32)`, one
`__shfl_up_sync_i32` per guard whose value operand is the running sum and whose stride operand is
the counter, the add under `lane_id >= i`, and the doubling `i = i * 2`. The running sum starts
in the lane's `val` register; that this register holds the loaded split or the loaded partial
sum is link (a), open here. `len` is `valid_len`
(phase 1) or `num_tiles_this_iter` (phase 2). This is the shape `WarpPrefix.UnrollRun` and
`D2ScanIter.phase1Run`/`phase2Run` transcribe. All ten sites take the mask literal
`0xFFFFFFFF`. -/

/-- Site kinds. -/
inductive Kind where
  | ld | st | shflUp | shflIdx | sync | tid | laneid | other
  deriving DecidableEq, Repr

/-- A node with its call reduced to a kind, its operand registers and its result register. -/
inductive Sk where
  | code (stmts : List Stmt)
  | site (kind : Kind) (operands : List RegName) (dest : Option RegName)
  | loop (index : RegName) (body : List Sk)
  | branch (condition : RegName) (yes no : List Sk)

/-- The kind of a call site. -/
def callKind : Call → Kind
  | .extra (.memory _ _ _ .load) => .ld
  | .extra (.memory _ _ _ (.store _)) => .st
  | .extra (.shuffle .up ..) => .shflUp
  | .extra (.shuffle .index ..) => .shflIdx
  | .extra .barrier => .sync
  | .extra (.tid _) => .tid
  | .extra .laneid => .laneid
  | _ => .other

mutual
/-- Skeleton of a node. -/
def skN : Node → Sk
  | .code ss => .code ss
  | .site s => .site (callKind s.call) s.operands (s.dest.map (·.name))
  | .loop i _ b => .loop i (skL b)
  | .branch c y n => .branch c (skL y) (skL n)
  | .atomic .. => .site .other [] none
/-- Skeleton of a node list. -/
def skL : List Node → List Sk
  | [] => []
  | n :: r => skN n :: skL r
end

mutual
/-- Site kinds in program order, through branches; `none` marks a loop entry. -/
def kindsS : Sk → List (Option Kind)
  | .site k _ _ => [some k]
  | .loop _ b => none :: kindsL b
  | .branch _ y n => kindsL y ++ kindsL n
  | .code _ => []
/-- Site kinds of a list. -/
def kindsL : List Sk → List (Option Kind)
  | [] => []
  | s :: r => kindsS s ++ kindsL r
end

mutual
/-- Every branch whose arm starts with code and a `shfl_up` site, with the last five statements
of the code right before it. -/
def chainsL : List Sk → List (List Stmt × Sk)
  | [] => []
  | .code pre :: .branch c (.code a :: .site .shflUp o d :: t) [] :: rest =>
    (pre.drop (pre.length - 5), .branch c (.code a :: .site .shflUp o d :: t) []) :: chainsL rest
  | s :: rest => chainsS s ++ chainsL rest
/-- Chains inside a node. -/
def chainsS : Sk → List (List Stmt × Sk)
  | .loop _ b => chainsL b
  | .branch _ y n => chainsL y ++ chainsL n
  | _ => []
end

private def isLoop : Node → Bool
  | .loop .. => Bool.true
  | _ => Bool.false

/-- The last top-level branch whose `then` arm holds a loop, with the statement right before it. -/
def lastScan? : List Node → Option (Stmt × RegName × List Node)
  | [] => none
  | .code pre :: .branch c yes _ :: rest =>
    match lastScan? rest with
    | some r => some r
    | none => if yes.any isLoop then pre.getLast?.map (·, c, yes) else none
  | _ :: rest => lastScan? rest

/-- `i < min(len * 2, 32)` (the pinned helper's guard, widened comparisons erased). -/
def guardOp (len ctr : RegName) : Op .bool [] :=
  .lt .int .nil (.ref .int [] ctr)
    (.where (.lt .int .nil (.mul .int .nil (.ref .int [] len) (.constInt 2)) (.constInt 32))
      (.mul .int .nil (.ref .int [] len) (.constInt 2)) (.constInt 32))

/-- A register the frontend generates for site `s`. -/
def siteReg (s : Nat) (suffix : String) : RegName := "__triton_dist_site" ++ toString s ++ suffix

/-- The nested guards of `warp_prefix_sum_kernel` (D2:21–28 of the helper), one per site in `ss`:
shuffle the running sum `v` by the counter `ctr`, add it under `lane >= ctr`, double `ctr`. -/
def chainArm (mask : Op .int []) (v lane len ctr res : RegName) (cond : String) :
    List Nat → List Sk
  | [] => []
  | s :: rest =>
    let step : List Stmt := [.assign .int [] res (.ref .int [] (siteReg s "_result")),
      .ifThen (.ge .int .nil (.castNatToInt (.ref .nat [] lane)) (.ref .int [] ctr))
        [.assign .int [] v (.add .int .nil (.ref .int [] v) (.ref .int [] res))],
      .assign .int [] ctr (.mul .int .nil (.ref .int [] ctr) (.constInt 2))]
    [.code [.assign .int [] (siteReg s "_arg0") mask, .assign .int [] (siteReg s "_arg1") (.ref .int [] v),
        .assign .int [] (siteReg s "_arg2") (.ref .int [] ctr)],
      .site .shflUp [siteReg s "_arg0", siteReg s "_arg1", siteReg s "_arg2"] (some (siteReg s "_result"))] ++
    match rest with
    | [] => [.code step]
    | _ :: _ => [.code (step ++ [.assign .bool [] (cond ++ "_0_7_condition") (guardOp len ctr)]),
        .branch (cond ++ "_0_7_condition") (chainArm mask v lane len ctr res (cond ++ "_0_7") rest) []]

/-- A helper register of the inlined `warp_prefix_sum_kernel`. -/
def helper (n : Nat) : RegName := "vt_helper_" ++ toString n

/-- One inlined `warp_prefix_sum_kernel(val, lane_id, len)` call: the bindings `value = val`,
`lane_id`, `len`, `i = 1` and the first guard, then five nested guards on sites `s … s+4`. -/
def chainOf (mask : Op .int []) (proc lenSrc : String) (h : Nat) (cond : String) (s : Nat) :
    List Stmt × Sk :=
  ([.assign .int [] (helper h) (.ref .int [] (proc ++ "val")),
    .assign .nat [] (helper (h + 1)) (.ref .nat [] (proc ++ "lane_id")),
    .assign .int [] (helper (h + 2)) (.ref .int [] (proc ++ lenSrc)),
    .assign .int [] (helper (h + 3)) (.constInt 1),
    .assign .bool [] (cond ++ "_condition") (guardOp (helper (h + 2)) (helper (h + 3)))],
   .branch (cond ++ "_condition")
    (chainArm mask (helper h) (helper (h + 1)) (helper (h + 2)) (helper (h + 3)) (helper (h + 4)) cond
      [s, s + 1, s + 2, s + 3, s + 4]) [])

/-- Site kinds of the `MAJOR_ALIGN <= 1` arm (D2:62–93): the iteration loop with phase 1
(load, five shuffles, partial-sum store), barrier, phase 2 (load, five shuffles, carry load,
store), barrier, phase 3 (carry load, result store). -/
def flatKinds : List (Option Kind) :=
  [none, some .ld, some .shflUp, some .shflUp, some .shflUp, some .shflUp, some .shflUp, some .st,
    some .sync, some .ld, some .shflUp, some .shflUp, some .shflUp, some .shflUp, some .shflUp,
    some .ld, some .st, some .sync, some .ld, some .st]

/-- Generated names of the output scan: without `has_input_off` the exchange also inlines a scan
of `in_splits` first, which shifts the counters. -/
def scanNames (hasInputOff : Bool) : String × String × Nat × Nat × Nat :=
  if hasInputOff then ("vt_dist_proc_0_", "__triton_dist_control_9_0_58", 0, 36, 44)
  else ("vt_dist_proc_1_", "__triton_dist_control_9_0_74", 20, 81, 89)

/-- The output scan's branch in a body: the statement before it, its condition register, and the
skeleton of its `then` arm. -/
def scanArm (b : Body) : Option (Stmt × RegName × List Sk) :=
  ((laneNodes? b).bind firstBranchThen? |>.bind lastScan?).map fun (st, c, yes) => (st, c, skL yes)

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
/-- **Headline 4a (compiled scan selection).** For every payload type, route, `has_input_off`,
region names and constexprs, the output scan in V1's compiled `pid == 0` lane program is the
branch on `MAJOR_ALIGN <= 1` (D2:61) whose `then` arm `v1_scan_flat_sites` and
`v1_scan_warp_prefix` describe. -/
theorem v1_scan_flat_arm (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    (scanArm (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send stride E align
        warps rankInRow hasInputOff)).map (fun (st, c, _) => (st, c)) =
      some (.assign .bool [] ((scanNames hasInputOff).2.1 ++ "_condition")
          (.le .nat .nil (.constNat align) (.constNat 1)),
        (scanNames hasInputOff).2.1 ++ "_condition") := by
  cases payloadType <;> cases rankInRow <;> cases hasInputOff <;> rfl

set_option maxRecDepth 24000 in
set_option maxHeartbeats 100000000 in
/-- **Headline 4a′ (compiled scan sites).** The flat arm's site sequence is D2:62–93's: the
loop; load, five shuffles, store; barrier; load, five shuffles, carry load, store; barrier;
carry load, result store. Stated for the BF16 payload (the D2 benchmark's), every route,
`has_input_off`, region names and constexprs: the elaborator needs about 25 s per case, so the
other fourteen payload types (56 cases) are left out. -/
theorem v1_scan_flat_sites (prof ins outs loc psum sig recv send : RegionName)
    (stride E align warps : Nat) (rankInRow hasInputOff : Bool) :
    (scanArm (all_to_all_v_2d_kernel .bf16 prof ins outs loc psum sig recv send stride E align
        warps rankInRow hasInputOff)).map (fun (_, _, yes) => kindsL yes) = some flatKinds := by
  cases rankInRow <;> cases hasInputOff <;> rfl

set_option maxRecDepth 24000 in
set_option maxHeartbeats 20000000 in
/-- **Headline 4b (compiled warp prefix sums, A16 links (b), (c) per site).** The flat arm
contains exactly two `warp_prefix_sum_kernel` expansions, `chainOf` on `valid_len` (D2:71) and
on `num_tiles_this_iter` (D2:82): five nested guards, one `__shfl_up_sync_i32` per guard on the
running sum with the doubling counter as stride, the add under `lane_id >= i`; all ten shuffles
take the integer mask literal `0xFFFFFFFF` (A16 link (c)). -/
theorem v1_scan_warp_prefix (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    (scanArm (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send stride E
        align warps rankInRow hasInputOff)).map (fun (_, _, yes) => chainsL yes) =
      some [chainOf (.constInt 4294967295) (scanNames hasInputOff).1 "valid_len"
              (scanNames hasInputOff).2.2.1 ((scanNames hasInputOff).2.1 ++ "_0_2_0_3_0_5")
              (scanNames hasInputOff).2.2.2.1,
            chainOf (.constInt 4294967295) (scanNames hasInputOff).1 "num_tiles_this_iter"
              ((scanNames hasInputOff).2.2.1 + 5) ((scanNames hasInputOff).2.1 ++ "_0_2_0_6_0_5")
              (scanNames hasInputOff).2.2.2.2] := by
  cases payloadType <;> cases rankInRow <;> cases hasInputOff <;> rfl

/-! ## Instance and negative -/

/-- The exact A16 oracles satisfy the premises for every count and warp number `≤ 32`. -/
theorem exact_premises (nsplits numWarps : Nat) (h0 : 0 < numWarps) (h32 : numWarps ≤ 32) :
    D2ScanPremises (α := Int) nsplits numWarps (iters nsplits numWarps)
      (fun _ _ => exactShflUp) (fun _ _ => allActive) (fun _ => exactShflUp) (fun _ => allActive) :=
  { geometry := ⟨by omega, by omega⟩
    warpsBound := h32
    phase1Uniform := fun _ _ _ _ _ _ _ => rfl
    phase1ShflUp := fun _ _ _ _ _ _ _ _ => rfl
    phase2Uniform := fun _ _ _ _ _ => rfl
    phase2ShflUp := fun _ _ _ _ _ _ => rfl }

/-- Instance: two ranks, two experts, rank-major, counts `s + k + 1` (part 1's `inSplits1`),
one warp. Receiver 0's counts are `[1, 2, 2, 3]`; every scan run under the exact oracles gives
the table `[0, 1, 3, 5]`, and such a run exists. -/
theorem instance_scan :
    (∃ pF res : Nat → Int, D2ScanRun 4 1 Bool.true (fun m => (p1.outSplits inSplits1 0 m : Int))
      (fun _ _ => exactShflUp) (fun _ _ => allActive) (fun _ => exactShflUp) (fun _ => allActive)
      (iters 4 1) pF res) ∧
    ∀ pF res : Nat → Int, D2ScanRun 4 1 Bool.true (fun m => (p1.outSplits inSplits1 0 m : Int))
      (fun _ _ => exactShflUp) (fun _ _ => allActive) (fun _ => exactShflUp) (fun _ => allActive)
      (iters 4 1) pF res →
      (List.range 4).map (table res) = [0, 1, 3, 5] := by
  refine ⟨d2_scan_run_exists _ _ _ _ _ _ _ _ _, fun pF res hrun => ?_⟩
  have h := scan_exclScan 4 1 (p1.outSplits inSplits1 0) _ _ _ _ (exact_premises 4 1 (by decide) (by decide))
    pF res hrun
  simp only [List.range, List.range.loop, List.map, table, h 0 (by decide), h 1 (by decide),
    h 2 (by decide), h 3 (by decide), Int.toNat_natCast]
  decide

/-- Instance: the hypothesis of `v1_scan_allToAllV` is satisfiable. For the route of
`instance_scan` with one warp, both receivers have a scan run under the exact oracles. -/
theorem instance_receiverScans : ∃ res : Nat → Nat → Int, ReceiverScans p1 inSplits1 1 res := by
  have h := fun d => d2_scan_run_exists p1.nsplits 1 Bool.true
    (fun m => (p1.outSplits inSplits1 d m : Int))
    (fun _ _ => exactShflUp) (fun _ _ => allActive) (fun _ => exactShflUp) (fun _ => allActive)
    (iters p1.nsplits 1)
  refine ⟨fun d => Classical.choose (Classical.choose_spec (h d)), ⟨fun d _ => ?_⟩⟩
  exact ⟨_, _, _, _, Classical.choose (h d), exact_premises _ 1 (by decide) (by decide),
    Classical.choose_spec (Classical.choose_spec (h d))⟩

/-- A shuffle that returns `0` (violating A16 clause 2) on a single warp. -/
def zeroShfl : Nat → WarpVec Int → Fin 32 → Int := fun _ _ _ => 0

/-- **Negative.** With the zero shuffle in phase 1, the one-warp scan of counts `[1, 1]`
returns lane 1's own exclusive value `0` instead of `1`: the table `[0, 0]` violates
`ScanGap`, so the A16 premise is needed. -/
theorem wrong_shuffle_breaks (pF res : Nat → Int)
    (hrun : D2ScanRun 2 1 Bool.true (fun _ => (1 : Int))
      (fun _ _ => zeroShfl) (fun _ _ => allActive) (fun _ => exactShflUp) (fun _ => allActive)
      (iters 2 1) pF res) :
    res 1 = 0 ∧ ¬ Route.ScanGap (table res) (fun _ => 1) 2 := by
  have h1 : res 1 = 0 := by
    have hi : iters 2 1 = 0 + 1 := rfl
    rw [hi] at hrun
    cases hrun with
    | succ hprev hit =>
      cases hprev
      obtain ⟨it⟩ := hit
      have hr := it.resAfter_cur 0 (by decide) ⟨1, by decide⟩ (by decide)
      have hl := it.phase1Run 0 (by decide) (by decide)
      try simp only [Nat.zero_mul, Nat.zero_add, Nat.add_zero, Nat.lt_irrefl,
        ↓reduceIte] at hr
      try simp only [Nat.zero_mul, Nat.add_zero, Nat.sub_zero] at hl
      refine hr.trans ?_
      generalize it.phase1Out 0 = out at hl ⊢
      -- strides 1 and 2 run (bound `min 4 32`), stride 4 stops
      cases hl with
      | stop hs => exact absurd (by decide) hs
      | next _ s1 hl =>
        cases hl with
        | stop hs => exact absurd (by decide) hs
        | next _ s2 hl =>
          cases hl with
          | next hg _ _ => exact absurd hg (by decide)
          | stop _ =>
            rw [s2 ⟨1, by decide⟩, s1 ⟨1, by decide⟩]
            simp [allActive, zeroShfl]
  refine ⟨h1, fun hg => ?_⟩
  have := hg 0 (by decide) (by decide)
  simp only [table, h1] at this
  omega

#axiomsClean exclScan_eq_sum
#axiomsClean scan_exclScan
#axiomsClean scan_gap
#axiomsClean scan_fits_i32
#axiomsClean v1_scan_allToAllV
#axiomsClean exact_premises
#axiomsClean instance_scan
#axiomsClean instance_receiverScans
#axiomsClean wrong_shuffle_breaks
#axiomsClean v1_scan_flat_arm
#axiomsClean v1_scan_flat_sites
#axiomsClean v1_scan_warp_prefix
#print_trust_assumptions scan_exclScan
#print_trust_assumptions v1_scan_allToAllV
#print_trust_assumptions instance_scan

end VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge
