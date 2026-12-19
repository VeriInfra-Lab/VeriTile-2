import bench.dist.moe.allgather_group_gemm.Proofs.BarrierSite
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D6 fixed `allgather_group_gemm` barrier site vs. the front end (#190)

Uses only public exports (zero `open private`) of `bench.dist.moe.allgather_group_gemm.Proofs.BarrierSite`.
Closed client checks covering:

1. `barrier_cut_instance`: `Fixed.kernel` cuts at `__syncthreads()` into the exact three frontend
   stages (`Cursor.prepare` / `Cursor.resume`), with zero trust assumptions.
2. `barrier_launch_sound_instance`: `barrierLaunch` satisfies `SoundLaunch` unconditionally, with
   zero trust assumptions.
3. `barrier_launch_values_instance`: concrete nonzero values (`c[0] = 2`, `c[1] = 3`) on `valState`
   for both `barrierLaunch` and `rawFrontendLaunch`, carrying ONLY A20 `d6_fixed_allgather_gathered`.
4. `barrier_correspondence_instance`: cell-for-cell final-memory correspondence between
   `barrierLaunch` and signed `consumerLaunch` on `valState`, carrying ONLY A20
   `d6_fixed_allgather_gathered`.
5. `raw_frontend_correspondence_instance`: full transfer (`DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`,
   `Completes`, and cell-for-cell final-memory correspondence with signed `consumerLaunch`) on raw
   `rawFrontendLaunch : Launch Cursor`, carrying ONLY A20 `d6_fixed_allgather_gathered`. -/

namespace VeriTile.Tests.Dist.D6BarrierSite

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer

/-- Frontend barrier-cut structure of `Fixed.kernel` at the fixture parameters for an in-grid program. -/
theorem barrier_cut_instance (symm : RegionName → Bool) (s : BlockState)
    (inGrid : s.pids 0 < s.numPids 0) :
    (∃ s0 bval, stepStmts (topStmts ntilesR 1 1 1) s = some s0 ∧
      s0.regs .bool [] topCond = some (Tile.scalar (dtype := .bool) bval) ∧
      ((bval = Bool.false ∧
        (fixedBody ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
          1 1 1 1 1 2 1 1 1 1 1 1 1 1 1).start.prepare (consumerArgs 0 0 symm) s =
          some ⟨⟨s0, topStmts ntilesR 1 1 1⟩, none⟩) ∨
       (bval = Bool.true ∧ ∃ s1,
        stepStmts (preStmts ⟨"a"⟩ sortedR expertsR tiledR 1 1 1 1 2 1 1 1) s0 = some s1 ∧
        (fixedBody ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
          1 1 1 1 1 2 1 1 1 1 1 1 1 1 1).start.prepare (consumerArgs 0 0 symm) s =
          some ⟨⟨s1, topStmts ntilesR 1 1 1 ++ preStmts ⟨"a"⟩ sortedR expertsR tiledR 1 1 1 1 2 1 1 1⟩,
            some ({ head := ctaBarrierArriveEvent (gridCta 0 0) },
              barrierCursor ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
                ntilesR 1 1 1 1 1 2 1 1 1 1 1 1 1 1 1 0 0 .barrierWait)⟩))) ∧
    ((barrierCursor ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
        1 1 1 1 1 2 1 1 1 1 1 1 1 1 1 0 0 .barrierWait).prepare (consumerArgs 0 0 symm) s =
      some ⟨⟨s, []⟩, some ({ head := ctaBarrierWaitEvent (gridCta 0 0) },
        barrierCursor ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
          1 1 1 1 1 2 1 1 1 1 1 1 1 1 1 0 0 .post)⟩) ∧
    ((barrierCursor ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
        1 1 1 1 1 2 1 1 1 1 1 1 1 1 1 0 0 .post).prepare (consumerArgs 0 0 symm) s =
      (stepStmts (postStmts ⟨"b"⟩ ⟨"c"⟩ 1 1 1 1 1 1 1 1 1 1 1) s).map
        fun s2 => ⟨⟨s2, postStmts ⟨"b"⟩ ⟨"c"⟩ 1 1 1 1 1 1 1 1 1 1 1⟩, none⟩) := by
  obtain ⟨h1, h2, h3, -, -⟩ := fixedBody_barrier_cut ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR
    tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 1 1 1 2 1 1 1 1 1 1 1 1 1 0 0 symm s
  refine ⟨?_, h2, h3⟩
  rcases h1 with refused | ok
  · obtain ⟨s0, htop, -, -, hpm, hpn, hcond⟩ := top_run s ntilesR 1 1 1 (s.numPids 0)
      (s.pids 0) (by decide) (by decide) (by decide) rfl (by simp) (by simpa using inGrid)
    generalize hb : decide (((swizzle (s.numPids 0) ((1 + 1 - 1) / 1) 1 (s.pids 0)).1 : Int) < tbl s ntilesR 0) = b at hcond
    cases b
    · have run := prepare_start_false ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR
        tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 1 1 1 2 1 1 1 1 1 1 1 1 1 0 0 symm htop hcond
      rw [refused] at run; cases run
    · obtain ⟨s1, hpre⟩ := preStmts_total ⟨"a"⟩ sortedR expertsR tiledR 1 1 1 1 2 1 1 1
        s0 (by decide) (by decide) hpm hpn
      have run := prepare_start_true ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR
        tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 1 1 1 2 1 1 1 1 1 1 1 1 1 0 0 symm htop hcond hpre
      rw [refused] at run; cases run
  · exact ok

-- With no swizzle group left, the divisor guard rejects the prefix.
example : stepStmts (topStmts ntilesR 1 1 1)
    { (default : BlockState) with pids := fun _ => 1, numPids := fun _ => 1 } = none := by
  simp [topStmts, stepStmts, stepStmt, Op.truncDiv, evalOp, Tile.bop, Tile.cop, Tile.scalar,
    ComparableDType.ne, ComparableDType.lt, TileShape.allIndices, Broadcast.leftIndex,
    Broadcast.rightIndex, NumericDType.add, NumericDType.sub, NumericDType.mul,
    IntegralDType.floorDiv, Tile.select, BlockState.setReg, -Tile.scalar_eta]

/-- Unconditional `SoundLaunch` on `barrierLaunch` at the concrete fixture parameters. -/
theorem barrier_launch_sound_instance (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0 2 symm reach w) :=
  by apply barrierLaunch_sound <;> decide

/-- Non-vacuous concrete values instance on `valState` for both `barrierLaunch` and
`rawFrontendLaunch`, carrying ONLY A20 `d6_fixed_allgather_gathered`. -/
theorem barrier_launch_values_instance (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let l := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    let lR := rawFrontendLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    (SoundLaunch l ∧ DRF l (DistState.single valState) ∧ Completes l (DistState.single valState) ∧
      ∀ sched f, Run l (l.initial (DistState.single valState)) sched f → Complete f →
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3)) ∧
    (DRF lR (DistState.single valState) ∧ Completes lR (DistState.single valState) ∧
      ∀ sched f, Run lR (lR.initial (DistState.single valState)) sched f → Complete f →
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
        f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3)) :=
  barrier_launch_values symm reach w gsrc

private theorem valState_premises :
    HostLaunch fixture 1 1 1 1 1 ∧
    LaunchBuffers ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR ∧
    (∀ p < 2 * ((1 + 1 - 1) / 1),
      ((DistState.single valState).view (gridAgent 0 p)).numPids 0 = 2 * ((1 + 1 - 1) / 1)) ∧
    tbl ((DistState.single valState).view (gridAgent 0 0)) ntilesR 0 = 2 ∧
    RoutingTables fixture.M 1 2 2
      (tbl ((DistState.single valState).view (gridAgent 0 0)) tiledR)
      (tbl ((DistState.single valState).view (gridAgent 0 0)) sortedR)
      (tbl ((DistState.single valState).view (gridAgent 0 0)) expertsR) (fun _ => 0) ∧
    Gathered fixture
      (fun q ik => bufOf valState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0
      (bufOf ((DistState.single valState).view (gridAgent 0 0)) ⟨"a"⟩ 1 1) := by
  have hv : ∀ p, ((DistState.single valState).view (gridAgent 0 p)).mem = valState.mem :=
    view_single_mem valState
  have htbl : tbl ((DistState.single valState).view (gridAgent 0 0)) = tbl valState := tbl_congr (hv 0)
  have hs : tbl valState sortedR = tbl tileState sortedR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have ht : tbl valState tiledR = tbl tileState tiledR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have he : tbl valState expertsR = tbl tileState expertsR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  refine ⟨⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩,
    ⟨by
      intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
     by decide⟩,
    fun _ _ => rfl,
    by rw [htbl, tbl_valState (by decide) (by decide), tbl_gridState,
      if_pos (⟨rfl, rfl⟩ : ntilesR = ntilesR ∧ 0 = 0)],
    by rw [htbl, hs, ht, he]; exact tileState_routing,
    by rw [bufOf_congr (hv 0)]; exact gathered_of_buf _ _ _⟩

/-- Cell-for-cell correspondence between `barrierLaunch` and signed `consumerLaunch` on `valState`. -/
theorem barrier_correspondence_instance (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let lB := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    let lC := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 fixture.bk 1
      fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0 (2 * ((1 + 1 - 1) / 1)) symm reach w
    (SoundLaunch lB ∧ DRF lB (DistState.single valState) ∧
      (∀ sched f, Run lB (lB.initial (DistState.single valState)) sched f → ¬ Fault lB f) ∧
      CanCompleteFromEveryPrefix lB (DistState.single valState) ∧
      Completes lB (DistState.single valState)) ∧
    (∀ schedB fB, Run lB (lB.initial (DistState.single valState)) schedB fB → Complete fB →
      ∀ schedC fC, Run lC (lC.initial (DistState.single valState)) schedC fC → Complete fC →
        ∀ y : Addr, fB.mem.cell y = fC.mem.cell y) := by
  intro lB lC
  obtain ⟨hhost, hbufs, hgrid, hntp, hroute, hgather⟩ := valState_premises
  exact consumer_barrier_corresponds_to_consumer_launch (DistState.single valState) 0 fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
    1 1 1 1 1 1 1 1 1 1 1 2 2
    (fun q ik => bufOf valState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0 (fun _ => 0)
    symm reach w hhost hbufs hgrid hntp hroute hgather gsrc

/-- Raw `Launch Cursor` (`rawFrontendLaunch`) transfer and correspondence on `valState`. -/
theorem raw_frontend_correspondence_instance (symm : RegionName → Bool) (reach : ShmemReach)
    (w : CellWrites) (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let lR := rawFrontendLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    let lC := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 fixture.bk 1
      fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0 (2 * ((1 + 1 - 1) / 1)) symm reach w
    DRF lR (DistState.single valState) ∧
    (∀ sched f, Run lR (lR.initial (DistState.single valState)) sched f → ¬ Fault lR f) ∧
    (∀ schedR fR, Run lR (lR.initial (DistState.single valState)) schedR fR → Complete fR →
      ∀ schedC fC, Run lC (lC.initial (DistState.single valState)) schedC fC → Complete fC →
        ∀ y : Addr, fR.mem.cell y = fC.mem.cell y) ∧
    CanCompleteFromEveryPrefix lR (DistState.single valState) ∧
    Completes lR (DistState.single valState) := by
  intro lR lC
  obtain ⟨hhost, hbufs, hgrid, hntp, hroute, hgather⟩ := valState_premises
  obtain ⟨hDRF, hNF, -, hCorr, hCan, hComp⟩ := rawFrontendLaunch_transfers (DistState.single valState) 0
    fixture ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
    1 1 1 1 1 1 1 1 1 1 1 2 2
    (fun q ik => bufOf valState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0 (fun _ => 0)
    symm reach w hhost hbufs hgrid hntp hroute hgather gsrc
  exact ⟨hDRF, hNF, hCorr, hCan, hComp⟩

#axiomsClean barrier_cut_instance
#axiomsClean barrier_launch_sound_instance
#axiomsClean barrier_launch_values_instance
#axiomsClean barrier_correspondence_instance
#axiomsClean raw_frontend_correspondence_instance

/--
info: Trust assumptions used by barrier_cut_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions barrier_cut_instance

/--
info: Trust assumptions used by barrier_launch_sound_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions barrier_launch_sound_instance

/--
info: Trust assumptions used by barrier_launch_values_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions barrier_launch_values_instance

/--
info: Trust assumptions used by barrier_correspondence_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions barrier_correspondence_instance

/--
info: Trust assumptions used by raw_frontend_correspondence_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions raw_frontend_correspondence_instance

end VeriTile.Tests.Dist.D6BarrierSite
