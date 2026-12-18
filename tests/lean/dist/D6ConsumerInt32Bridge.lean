import bench.dist.moe.allgather_group_gemm.Proofs.ConsumerInt32Bridge
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D6 fixed consumer `int32` no-overflow bridge (#2125, DL-71)

Uses only public exports (zero `open private`) of
`bench.dist.moe.allgather_group_gemm.Proofs.ConsumerInt32Bridge`. Closed client checks covering:

1. `consumer_int32_fixture_witness_instance`: closed non-vacuous witness proving the
   `launch_instance` / `cta_instance` / Lane-fixture geometry (two PEs, `ntiles_pad = 2`) satisfies
   `ConsumerInt32NoOverflow`, instantiating `consumerIndices_int32_exact` with concrete readback
   values (including the C offset `1` of slot 1 that `cta_instance` stores to), with zero trust
   assumptions.
2. `consumer_int32_routing_discharge_instance`: discharges `ConsumerInt32NoOverflow` directly from
   `Int32NoOverflow demoCfg 2 4` via `routing_swizzle_i32_consumerIndices_exact` and verifies
   concrete readbacks on both valid and `-1`-padded lanes, with zero trust assumptions.
3. `consumer_int32_lowered_link_instance`: instantiates `consumerIndices_int32_matches_lowered`
   on `DistState.single gridState` (`pid = 1`), connecting `Fixed.kernel`'s lowered top,
   pre-barrier, and post-barrier code (`source_top`, `source_pre`, `source_post`, `top_run`,
   `pre_run`, `postStmts[0]`, `ev_kRest`, `consumer_tile`) to `consumerIndicesI32`, with zero
   trust assumptions.
4. `consumer_int32_boundary_counterexamples_instance`: instantiates the sharp contiguous-`c`
   boundary pair (`2^31 - 1` passes vs `+1` wraps to `-2^31`) together with `offs_token * stride_cm`,
   A K-loop increment, B expert offset, and `swizzle_2d` group-span overflow counterexamples, with
   zero trust assumptions. -/

namespace VeriTile.Tests.D6ConsumerInt32Bridge

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle
open VeriTile.Bench.MoeAGGroupGemm.Int32Bridge
open VeriTile.Bench.MoeAGGroupGemm.ConsumerInt32Bridge

/-- Closed non-vacuous witness on the `launch_instance` / `cta_instance` / Lane-fixture geometry
(two PEs, `ntiles_pad = 2`): satisfies `ConsumerInt32NoOverflow`, verifies concrete `int32`
readbacks for program `pid = 1` (slot 1, peer PE's token), and matches `cta_instance`'s C store
at offset `1` (`#print_trust_assumptions`: `none`). -/
theorem consumer_int32_fixture_witness_instance :
    let out0 := consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 2
      (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    let out1 := consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 2
      (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 1
    ConsumerInt32NoOverflow fixture 1 1 1 1 1 1 1 1 1 1 1 2 1 ∧
    out0.pidMI32 = 1 ∧ out0.pidNI32 = 0 ∧ out0.runsTile = Bool.true ∧
    out0.tiledMI32 = 1 ∧ out0.offsTokenIdI32 = 1 ∧ out0.offsTokenI32 = 1 ∧
    out0.tokenMaskI32 = Bool.true ∧ out0.offsKI32 = 0 ∧
    out0.aPtrInitOffI32 = 1 ∧ out1.aPtrIterOffI32 = 2 ∧
    out0.offsBnI32 = 0 ∧ out0.offsBeI32 = 0 ∧
    out0.bPtrInitOffI32 = 0 ∧ out1.bPtrIterOffI32 = 1 ∧
    out0.kItersI32 = 1 ∧ out0.kRestI32 = 1 ∧
    out0.offsCnI32 = 0 ∧ out0.cPtrOffI32 = 1 ∧ out0.cMaskI32 = Bool.true ∧
    ∃ σ0, (Segment.ofStmts (.cta ⟨0, [1]⟩) (topStmts ntilesR 1 1 1)).run (DistState.single gridState) = some σ0 ∧
      (σ0.view (.cta ⟨0, [1]⟩)).regs .bool [] topCond = some (Tile.scalar out0.runsTile) ∧
      ∃ σ1 σ2,
        (Segment.ofStmts (.cta ⟨0, [1]⟩) (preStmts ⟨"a"⟩ sortedR expertsR tiledR 1 1 1 1 2 1 1 1)).run σ0 = some σ1 ∧
        (Segment.ofStmts (.cta ⟨0, [1]⟩) (postStmts ⟨"b"⟩ ⟨"c"⟩ 1 1 1 1 1 1 1 1 1 1 1)).run σ1 = some σ2 ∧
        (σ2.view (.cta ⟨0, [1]⟩)).mem ⟨"c"⟩ out0.cPtrOffI32.toNat =
          MemCell.of .fp16 (some (expected fixture
            (fun q ik => bufOf gridState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0
            (wOf gridState ⟨"b"⟩ 1 1 1) (fun _ => 0) peerSlot 0)) :=
  fixture_consumerIndices_int32_witness

/-- Closed routing-to-consumer `int32` discharge witness on `demoCfg` / `demoI32Res`, deriving
`ConsumerInt32NoOverflow` from `Int32NoOverflow demoCfg 2 4` and checking concrete readbacks on
both valid (`slot 3`) and `-1`-padded lanes (`#print_trust_assumptions`: `none`). -/
theorem consumer_int32_routing_discharge_instance :
    let outValid := consumerIndicesI32 (demoCfg.toShape 1 1 (by decide)) demoCfg.tileSizeM 1 1 1
      1 1 1 1 1 1 1 demoCfg.numBlockM demoI32Res.2.ntiles demoI32Res.2.tiledM demoI32Res.1
      demoI32Res.2.expertIds 2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    let outPad := consumerIndicesI32 (demoCfg.toShape 1 1 (by decide)) demoCfg.tileSizeM 1 1 1
      1 1 1 1 1 1 1 demoCfg.numBlockM demoI32Res.2.ntiles demoI32Res.2.tiledM demoI32Res.1
      demoI32Res.2.expertIds 2 ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    ConsumerInt32NoOverflow (demoCfg.toShape 1 1 (by decide)) demoCfg.tileSizeM 1 1 1
      1 1 1 1 1 1 1 demoCfg.numBlockM demoCfg.numExperts ∧
    outValid.runsTile = Bool.true ∧ outValid.offsTokenI32 = 3 ∧ outValid.aPtrIterOffI32 = 3 ∧
    outValid.cPtrOffI32 = 3 ∧ outValid.cMaskI32 = Bool.true ∧
    outPad.runsTile = Bool.true ∧ outPad.offsTokenI32 = -1 ∧ outPad.aPtrIterOffI32 = -1 ∧
    outPad.cPtrOffI32 = -1 ∧ outPad.cMaskI32 = Bool.false :=
  demo_routing_consumer_int32_witness

/-- Public client instantiation of `consumerIndices_int32_matches_lowered` on
`DistState.single gridState` (`pid = 1`), tying `Fixed.kernel`'s lowered `topStmts`, `preStmts`,
`postStmts`, registers, and `consumer_tile` C store directly to `consumerIndicesI32`
(`#print_trust_assumptions`: `none`). -/
theorem consumer_int32_lowered_link_instance :
    let body := Fixed.kernel ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1
    let sp := (DistState.single gridState).view (.cta ⟨0, [1]⟩)
    let out := consumerIndicesI32 fixture 1 1 1 1 1 1 1 1 1 1 1 2 2
      (tbl sp tiledR) (tbl sp sortedR) (tbl sp expertsR)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
    (∃ nodes, body.nodes = [.code (topStmts ntilesR 1 1 1), .branch topCond nodes []]) ∧
    guarded body 0 = preStmts ⟨"a"⟩ sortedR expertsR tiledR 1 1 fixture.bk fixture.topk fixture.M 1 1 1 ∧
    guarded body 2 = postStmts ⟨"b"⟩ ⟨"c"⟩ 1 1 fixture.bk 1 fixture.K 1 1 1 1 1 1 ∧
    ∃ s0, stepStmts (topStmts ntilesR 1 1 1) sp = some s0 ∧
      s0.regs .int [] "pid_m" = some (Tile.scalar out.pidMI32) ∧
      s0.regs .int [] "pid_n" = some (Tile.scalar out.pidNI32) ∧
      s0.regs .bool [] topCond = some (Tile.scalar out.runsTile) ∧
      ∃ s1 aP,
        stepStmts (preStmts ⟨"a"⟩ sortedR expertsR tiledR 1 1 fixture.bk fixture.topk fixture.M 1 1 1) s0 =
          some s1 ∧
        s1.regs .int [] "offs_be" = some (Tile.scalar out.offsBeI32) ∧
        s1.regs .ptr [1, fixture.bk] "a_ptrs" = some aP ∧
        aP.data (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit) = (⟨"a"⟩, out.aPtrInitOffI32.toNat) ∧
        cOff (BN := 1) (tokTile sp sortedR tiledR 1 1) 1 1 0 ⟨0, by decide⟩ ⟨0, by decide⟩ = out.cPtrOffI32.toNat := by
  dsimp only
  have hv := view_gridState
  have hs : tbl gridState sortedR = tbl tileState sortedR := tbl_gridState_ne (by decide)
  have ht : tbl gridState tiledR = tbl tileState tiledR := tbl_gridState_ne (by decide)
  have he : tbl gridState expertsR = tbl tileState expertsR := tbl_gridState_ne (by decide)
  have host : HostLaunch fixture 1 1 1 1 1 :=
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  have hlink := consumerIndices_int32_matches_lowered (DistState.single gridState) ⟨0, [1]⟩ fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
    1 1 1 1 1 1 1 1 1 1 1 2 1 2 1
    (fun q ik => bufOf gridState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0 (fun _ => 0)
    fixture_consumerInt32NoOverflow host
    (by rw [hv]; rfl) (by rw [hv]; rfl) (by decide)
    (by rw [hv, tbl_gridState, if_pos (⟨rfl, rfl⟩ : ntilesR = ntilesR ∧ 0 = 0)]; rfl)
    (by rw [hv, hs, ht, he]; exact tileState_routing)
    (by rw [hv, hs, ht, he]; exact tileState_tableRange)
    (by rw [hv]; exact gathered_of_buf _ _ _)
    ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0 (by decide)
  obtain ⟨hsrcT, hsrcPre, hsrcPost, s0, htop, hpm, hpn, hcond, hact⟩ := hlink
  obtain ⟨s1, aP, hpre, hbe, -, -, -, -, -, haPr, -, -, hvalid⟩ := hact (by decide)
  have htok : tbl ((DistState.single gridState).view (.cta ⟨0, [1]⟩)) sortedR
      ((tbl ((DistState.single gridState).view (.cta ⟨0, [1]⟩)) tiledR
        (swizzle 2 ((1 + 1 - 1) / 1) 1 1).1).toNat * 1 + 0) = ((peerSlot.val : Nat) : Int) := by
    rw [hv, hs, ht, show (swizzle 2 ((1 + 1 - 1) / 1) 1 1).1 = 1 from by decide,
      tbl_tileState, tbl_tileState]
    rfl
  obtain ⟨haP, -, hcOff, -⟩ := hvalid peerSlot htok
  exact ⟨hsrcT, hsrcPre, hsrcPost, s0, htop, hpm, hpn, hcond, s1, aP, hpre, hbe, haPr, haP, hcOff⟩

/-- Sharp boundary-below instance (`2^31 - 1` exact on contiguous `c`) and load-bearing overflow
counterexamples just past `ConsumerInt32NoOverflow`: contiguous `c` `+1` addition wrap,
`offs_token * stride_cm` multiplication wrap, A K-loop increment wrap, B expert-offset wrap, and
`swizzle_2d` group-span wrap (`#print_trust_assumptions`: `none`). -/
theorem consumer_int32_boundary_counterexamples_instance :
    -- Sharp boundary-below (contiguous `c` at `N = 2^30` hits `2^31 - 1` exactly)
    (let out := consumerIndicesI32 fixture 1 4 1 (2 ^ 30) 1 1 1 1 1 (2 ^ 30) 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      (2 ^ 29 - 1) ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ 0
     ConsumerInt32NoOverflow fixture 1 4 1 (2 ^ 30) 1 1 1 1 1 (2 ^ 30) 1 2 1 ∧
     out.cPtrOffI32 = (2 ^ 31 - 1 : Int)) ∧
    -- Counterexample 1a: `+1` past `N = 2^30` wraps contiguous `c_ptrs` to `-2^31`
    (let N := 2 ^ 30 + 1
     let scm := 2 ^ 30 + 1
     let out := consumerIndicesI32 fixture 1 4 1 N 1 1 1 1 1 scm 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      ((2 ^ 28 + 1) + (2 ^ 28 - 1)) ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ 0
     ¬ ConsumerInt32NoOverflow fixture 1 4 1 N 1 1 1 1 1 scm 1 2 1 ∧
     out.cPtrOffI32 = -(2 ^ 31 : Int) ∧
     out.cPtrOffI32 ≠ ((1 * scm + (2 ^ 30 - 1) * 1 : Nat) : Int)) ∧
    -- Counterexample 1b: `offs_token * stride_cm` wraps negative on contiguous `c` (`M = 3`)
    (let N := 2 ^ 30
     let scm := 2 ^ 30
     let out := consumerIndicesI32 shapeM3 1 4 1 N 1 1 1 1 1 scm 1 3 3
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      (2 * 2 ^ 28) ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
     ¬ ConsumerInt32NoOverflow shapeM3 1 4 1 N 1 1 1 1 1 scm 1 3 1 ∧
     out.cRowOffI32 = -(2 ^ 31 : Int) ∧
     out.cPtrOffI32 = -(2 ^ 31 : Int) ∧
     out.cPtrOffI32 ≠ ((2 * scm + 0 * 1 : Nat) : Int)) ∧
    -- Counterexample 2: A K-loop increment `a_ptrs += BLOCK_SIZE_K * stride_ak` wraps negative
    (let out1 := consumerIndicesI32 shapeK2 1 1 1 1 (2 ^ 30) (2 ^ 30) 1 1 1 1 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 1
     ¬ ConsumerInt32NoOverflow shapeK2 1 1 1 1 (2 ^ 30) (2 ^ 30) 1 1 1 1 1 2 1 ∧
     out1.aPtrIterOffI32 = -(2 ^ 31 : Int) ∧
     out1.aPtrIterOffI32 ≠ ((1 * 2 ^ 30 + (1 * 1 + 0) * 2 ^ 30 : Nat) : Int)) ∧
    -- Counterexample 3: B expert offset `offs_be * stride_be` wraps negative
    (let expIds : Nat → Int := fun pm => if pm = 1 then 2 else 0
     let out := consumerIndicesI32 fixture 1 1 1 1 1 1 (2 ^ 30) 1 1 1 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) expIds
      1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
     ¬ ConsumerInt32NoOverflow fixture 1 1 1 1 1 1 (2 ^ 30) 1 1 1 1 2 3 ∧
     out.bPtrInitOffI32 = -(2 ^ 31 : Int) ∧
     out.bPtrInitOffI32 ≠ ((2 * 2 ^ 30 + 0 * 1 + 0 * 1 : Nat) : Int)) ∧
    -- Counterexample 4: `swizzle_2d` group span `GROUP_SIZE_M * num_block_n` wraps negative
    (let out := consumerIndicesI32 fixture 1 1 (2 ^ 30) 2 1 1 1 1 1 2 1 2 2
      (fun pm => (pm : Int)) (fun o => (o : Int)) (fun _ => 0)
      0 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ 0
     ¬ ConsumerInt32NoOverflow fixture 1 1 (2 ^ 30) 2 1 1 1 1 1 2 1 2 1 ∧
     out.swiz.numPidInGroup = -(2 ^ 31 : Int) ∧
     out.swiz.numPidInGroup ≠ ((2 ^ 30 * 2 : Nat) : Int)) := by
  obtain ⟨hcno, -, -, -, -, -, -, hcPtr, -⟩ := boundary_below_c_offset_exact
  obtain ⟨h1a, -, -, -, -, -, -, h1aVal, -, h1aNe⟩ := overflow_c_offset_add_wraps_negative
  obtain ⟨h1b, -, -, -, -, -, -, h1bRow, h1bPtr, -, h1bNe⟩ := overflow_c_row_mul_wraps_negative
  obtain ⟨h2, -, -, h2Val, -, h2Ne⟩ := overflow_a_kstep_wraps_negative
  obtain ⟨h3, -, -, h3Val, -, h3Ne⟩ := overflow_b_expert_wraps_negative
  obtain ⟨h4, -, h4Val, -, h4Ne⟩ := overflow_swizzle_group_wraps_negative
  exact ⟨⟨hcno, hcPtr⟩, ⟨h1a, h1aVal, h1aNe⟩, ⟨h1b, h1bRow, h1bPtr, h1bNe⟩,
    ⟨h2, h2Val, h2Ne⟩, ⟨h3, h3Val, h3Ne⟩, ⟨h4, h4Val, h4Ne⟩⟩

#axiomsClean consumer_int32_fixture_witness_instance
#axiomsClean consumer_int32_routing_discharge_instance
#axiomsClean consumer_int32_lowered_link_instance
#axiomsClean consumer_int32_boundary_counterexamples_instance

/--
info: Trust assumptions used by consumer_int32_fixture_witness_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions consumer_int32_fixture_witness_instance

/--
info: Trust assumptions used by consumer_int32_routing_discharge_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions consumer_int32_routing_discharge_instance

/--
info: Trust assumptions used by consumer_int32_lowered_link_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions consumer_int32_lowered_link_instance

/--
info: Trust assumptions used by consumer_int32_boundary_counterexamples_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions consumer_int32_boundary_counterexamples_instance

end VeriTile.Tests.D6ConsumerInt32Bridge
