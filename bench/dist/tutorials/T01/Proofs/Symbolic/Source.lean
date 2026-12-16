import bench.dist.tutorials.T01.Proofs.Symbolic.SourceEntry
import bench.dist.tutorials.T01.Proofs.WholeBridge
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! K1 payload, barrier and notification cuts for all admitted ranks and items.
The payload proof uses the physical memory operations of the fixed kernel. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open ConsumerOutput (physicalWriter)
open private intBindings iterationBindings intReg natReg stepPrefixCode visitWork visitNodes visitNode visitSite visitIterations
  Advance Advance.more Advance.cut Prefix.run lowerSite
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private lanes copied copied_lane copy ptr baseWord output natBlock natSlot natLane readback
  from bench.dist.tutorials.T01.Proofs.Output
open private fold_frame writeback_frame from bench.dist.tutorials.T01.Correct
open private prologueStmt prologueOp prologueOp_empty prologue_empty from bench.dist.tutorials.T01.Proofs.Execution
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private pCode4 pSite2 pCode6 pSite4 pCode8 pSite3
  pCode10 pSite5 pSite6 pSite7 pCode14 pSite8
  cCode2 cSite10 cCode4 cSite11 cSite12
  cSite13 cCode8 cSite14 pCode4_pure pCode6_pure
  pCode8_pure pCode14_pure cCode2_pure pCode4_noAt pCode6_noAt pCode8_noAt
  pCode10_noAt pCode14_noAt cCode2_noAt cCode4_noAt sigBase pCode4_spec
  pCode6_spec pCode8_spec pCode10_spec pCode14_spec cCode2_spec cCode4_spec
  prefix_run_eq visitNodes_code visitNodes_site_code visitNodes_site_emit
  skipHeader stepStmts_prologue_mem lanesAtOff
  from bench.dist.tutorials.T01.Proofs.WholeBridge

variable {g : Cfg}

theorem cCode8_pure (r : Fin g.n) : (cCode8 r.val).all prologueStmt = Bool.true := by
  rfl'

theorem cCode8_noAt (r : Fin g.n) : noAtomicStmts (cCode8 r.val) = Bool.true := by
  rfl'

theorem cCode8_spec (r : Fin g.n) : cCode8 r.val = [
    .assign .ptr [] "__triton_dist_site14_arg0"
      (.ptrAdd .nil sigBase (.castIntToNat (.ref .int [] "queue_offset"))),
    .assign .nat [] "__triton_dist_site14_arg1" (.constNat r.val),
    .assign .int [] "__triton_dist_site14_arg2"
      (.add .int .nil (.mul .int .nil (.ref .int [] "queue_repeat") (.constInt 2)) (.constInt 2))
  ] := by rfl'

theorem step_pCode14 (r : Fin g.n) (i : Nat) (b : BlockState)
    (hpeer : b.regs .nat [] "peer_rank" = some (Tile.scalar ((r.val + 1) % g.n)))
    (hoff : b.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)))
    (hrep : b.regs .int [] "queue_repeat" = some (Tile.scalar ((i / 32 : Nat) : Int))) :
    stepStmts pCode14 b = some
      (((b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
        "__triton_dist_site8_arg1" .nat [] (Tile.scalar ((r.val + 1) % g.n))).setReg
        "__triton_dist_site8_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 1 : Nat) : Int))) := by
  rw [pCode14_spec]
  have hmul : ((i : Int) / 32) * 2 = 2 * ((i : Int) / 32) := Int.mul_comm _ _
  have hmod : ((i : Int) % 32).toNat = i % 32 := by omega
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, sigBase, hpeer, hoff, hrep, BlockState.setReg,
    Tile.scalar, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add,
    Broadcast.leftIndex, Broadcast.rightIndex, hmul, hmod]

theorem step_cCode8 (r : Fin g.n) (i : Nat) (b : BlockState)
    (hoff : b.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)))
    (hrep : b.regs .int [] "queue_repeat" = some (Tile.scalar ((i / 32 : Nat) : Int))) :
    stepStmts (cCode8 r.val) b = some
      (((b.setReg "__triton_dist_site14_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
        "__triton_dist_site14_arg1" .nat [] (Tile.scalar r.val)).setReg
        "__triton_dist_site14_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 2 : Nat) : Int))) := by
  rw [cCode8_spec r]
  have hmul : ((i : Int) / 32) * 2 = 2 * ((i : Int) / 32) := Int.mul_comm _ _
  have hmod : ((i : Int) % 32).toNat = i % 32 := by omega
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, sigBase, hoff, hrep, BlockState.setReg,
    Tile.scalar, Tile.ptrAdd, Tile.bop, NumericDType.mul, NumericDType.add,
    Broadcast.leftIndex, Broadcast.rightIndex, hmul, hmod]

set_option maxHeartbeats 1500000 in
/-- Seg 2 (Payload): from `curWaitReady q j` on any state with `LiveRegs q j`,
the CTA runs the quoted 128-lane copy (`send` or `receive`), cuts at `__syncthreads()` arrival,
preserves `LiveRegs q j`, touches only accessible addresses, and matches `sendPhysical`/`receivePhysical`
on every physical memory cell! -/
theorem payload_prepare (rd : DL.WaitReading) (q : CTA g) {j : Nat} (_hj : j < iterCount q)
    (s : DistState) (hgeo : s.numRanks = g.n) (hlive : LiveRegs q j (s.view (ctaAgent q))) :
    let l := hostLaunch g rd physicalWriter
    let a := ctaAgent q
    let pc := curWaitReady q j
    let seg := (l.program a).segment pc
    ∃ mem' : DistState,
      seg.run s = some mem' ∧
      (∀ p, p ∈ seg.reads s ∪ seg.writes s → AccessibleAt l.symm a p) ∧
      (l.program a).next pc s = .emitGroup (arrEv q) [] (fun _ => curArrReady q j) ∧
      LiveRegs q j (mem'.view a) ∧
      mem'.numRanks = g.n ∧
      (∀ other, other ≠ a → mem'.context other = s.context other) ∧
      (if isProd q then
         ∃ t, Output.sendPhysical q.1.val (destRank q).val s (itemOf q j) = some t ∧
           ∀ p, mem'.cell p = t.cell p
       else
         ∃ t, Output.receivePhysical (destRank q).val s (itemOf q j) = some t ∧
           ∀ p, mem'.cell p = t.cell p) ∧
      (if isProd q then
         (∀ p, p ∈ seg.reads s → ∃ k : Fin 128, p = ⟨.global q.1.val, "input", itemOf q j * 128 + k.val⟩) ∧
         (∀ p, p ∈ seg.writes s → ∃ k : Fin 128, p = ⟨.global (destRank q).val, "queue", itemOf q j % 32 * 128 + k.val⟩)
       else
         (∀ p, p ∈ seg.reads s → ∃ k : Fin 128, p = ⟨.global (destRank q).val, "queue", itemOf q j % 32 * 128 + k.val⟩) ∧
         (∀ p, p ∈ seg.writes s → ∃ k : Fin 128, p = ⟨.global (destRank q).val, "output", itemOf q j * 128 + k.val⟩)) := by
  let l := hostLaunch g rd physicalWriter
  let a := ctaAgent q
  let args := launchArgs rd g.n q.1.val q.2.val
  let pc := curWaitReady q j
  let b := s.view a
  let i := itemOf q j
  have hlt2 : q.1.val < g.n := q.1.isLt
  have hprog : l.program a = agentProgram args := rfl
  have henter : enterDist args pc s = some s := rfl
  change LiveRegs q j b at hlive
  rcases hlive with ⟨hbase, hi, hoff, hrep⟩
  by_cases hp : isProd q = Bool.true
  · have hlt : q.2.val < producers := by simpa [isProd] using hp
    have hdest : destRank q = ⟨(q.1.val + 1) % g.n, Nat.mod_lt _ (by have := g.hRanks; omega)⟩ := by simp [destRank, hlt, nextRank]
    rcases (by simpa [LiveBase, hp] using hbase) with ⟨hpeer, hoffs, hinp, hq⟩
    let remQ := ViewName.ofSpace a (.global ((q.1.val + 1) % g.n)) "queue"
    let site0Bind : Stmt := .assign .nat [] "__triton_dist_site0_result" (.constNat 0)
    let site2Stmt : Stmt := .assign .ptr [] "__triton_dist_site2_result" (.ref .ptr [] "__triton_dist_site2_arg0")
    let site4Stmt : Stmt := .assign .ptr [] "__triton_dist_site4_result" (.ptrAdd .nil (.ptrBase remQ) (.constNat 0))
    let site3Stmt : Stmt := .assign .ptr [] "__triton_dist_site3_result" (.ref .ptr [] "__triton_dist_site3_arg0")
    let bindRemQ : Stmt := .assign .ptr [] "remote_queue_ptr" (.ref .ptr [] "__triton_dist_site3_result")
    let hdr : List Stmt := [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6 ++ [site4Stmt] ++ pCode8 ++ [site3Stmt, bindRemQ]
    have hhdrPure : hdr.all prologueStmt = Bool.true := by
      simp [hdr, prologueStmt, prologueOp, pCode4_pure, pCode6_pure, pCode8_pure,
        site0Bind, site2Stmt, site4Stmt, site3Stmt, bindRemQ]
    -- Step through the pure header statements
    set b1 := b.setReg "__triton_dist_site0_result" .nat [] (Tile.scalar (0 : Nat))
    have hs_b1 : stepStmts [site0Bind] b = some b1 := by
      simp [-Tile.scalar_eta, site0Bind, b1, stepStmts, stepStmt, Tile.scalar]
    set b2 := (b1.setReg "token" .nat [] (Tile.scalar (0 : Nat))).setReg
      "__triton_dist_site2_arg0" .ptr [] (Tile.scalar (("input" : RegionName), (0 : Nat)))
    have hs_b2 : stepStmts pCode4 b1 = some b2 := by
      rw [pCode4_spec]
      simp [-Tile.scalar_eta, b2, b1, stepStmts, stepStmt, hinp, BlockState.setReg, Tile.scalar]
    set b3 := b2.setReg "__triton_dist_site2_result" .ptr [] (Tile.scalar (("input" : RegionName), (0 : Nat)))
    have hs_b3 : stepStmts [site2Stmt] b2 = some b3 := by
      simp [-Tile.scalar_eta, site2Stmt, b3, b2, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    set b4 := ((b3.setReg "input_ptr" .ptr [] (Tile.scalar (("input" : RegionName), (0 : Nat)))).setReg
      "__triton_dist_site4_arg0" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))).setReg
      "__triton_dist_site4_arg1" .nat [] (Tile.scalar ((q.1.val + 1) % g.n))
    have hs_b4 : stepStmts pCode6 b3 = some b4 := by
      rw [pCode6_spec]
      simp [-Tile.scalar_eta, b4, b3, b2, b1, stepStmts, stepStmt, evalOp, hq, hpeer, BlockState.setReg,
        Tile.scalar, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex]
    set b5 := b4.setReg "__triton_dist_site4_result" .ptr [] (Tile.scalar (remQ, (0 : Nat)))
    have hs_b5 : stepStmts [site4Stmt] b4 = some b5 := by
      simp [-Tile.scalar_eta, site4Stmt, b5, stepStmts, stepStmt, evalOp, Tile.scalar, Tile.ptrAdd,
        Broadcast.leftIndex, Broadcast.rightIndex]
    set b6 := b5.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar (remQ, (0 : Nat)))
    have hs_b6 : stepStmts pCode8 b5 = some b6 := by
      rw [pCode8_spec]
      simp [-Tile.scalar_eta, b6, b5, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    set b7 := b6.setReg "__triton_dist_site3_result" .ptr [] (Tile.scalar (remQ, (0 : Nat)))
    have hs_b7 : stepStmts [site3Stmt] b6 = some b7 := by
      simp [-Tile.scalar_eta, site3Stmt, b7, b6, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    set mid := b7.setReg "remote_queue_ptr" .ptr [] (Tile.scalar (remQ, (0 : Nat)))
    have hs_mid : stepStmts [bindRemQ] b7 = some mid := by
      simp [-Tile.scalar_eta, bindRemQ, mid, b7, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    have hhdrRun : stepStmts hdr b = some mid := by
      have hhdrEq : hdr = [site0Bind] ++ (pCode4 ++ ([site2Stmt] ++ (pCode6 ++ ([site4Stmt] ++ (pCode8 ++ ([site3Stmt] ++ [bindRemQ])))))) := by
        simp [hdr]
      rw [hhdrEq, stepStmts.append_some hs_b1, stepStmts.append_some hs_b2, stepStmts.append_some hs_b3,
          stepStmts.append_some hs_b4, stepStmts.append_some hs_b5, stepStmts.append_some hs_b6]
      exact (stepStmts.append_some hs_b7).trans hs_mid
    -- Now step `Output.send` from `mid`
    have hmid_i : mid.regs .int [] "i" = some (Tile.scalar (i : Int)) := by
      simp only [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg]
      exact hi
    have hmid_off : mid.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)) := by
      simp only [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg]
      exact hoff
    have hmid_offs : mid.regs .nat [128] "offs" = some lanes := by
      simp only [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg]
      exact hoffs
    have hmid_inp : mid.regs .ptr [] "input_ptr" = some (Tile.scalar (("input" : RegionName), (0 : Nat))) := by
      simp [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg]
    have hmid_rem : mid.regs .ptr [] "remote_queue_ptr" = some (Tile.scalar (remQ, (0 : Nat))) := by
      simp [mid, BlockState.setReg]
    let afterCopy := copied mid "input" remQ (i * 128) (i % 32 * 128)
    have hsendRun : stepStmts Output.send mid = some afterCopy := by
      simp [-Tile.scalar_eta, Output.send, copy, ptr, baseWord, stepStmts, stepStmt, evalOp,
        hmid_i, hmid_off, hmid_offs, hmid_inp, hmid_rem, BlockState.setReg, Tile.scalar, afterCopy,
        copied, Tile.ptrAdd, Tile.bop, lanes, NumericDType.mul, Broadcast.leftIndex,
        Broadcast.rightIndex, natBlock, natSlot]
    have hpCode10Run : stepStmts pCode10 b7 = some afterCopy := by
      rw [pCode10_spec]
      exact (stepStmts.append_some hs_mid).trans hsendRun
    -- Prove `pc.prepare args b`
    let pcBase : Cursor := { work := [], ctaPhase := j, waits := 0 :: List.replicate j 0 }
    have hwaits_mem : 0 ∈ pcBase.waits := by simp [pcBase]
    have hlow2 := lower_pSite2 rd q.1 q.2.val pcBase b2 hwaits_mem
    have hlow4 := lower_pSite4 rd q.1 q.2.val pcBase b4 (by simp [b4, BlockState.setReg]) (by simp [b4, BlockState.setReg])
    have hlow3 := lower_pSite3 rd q.1 q.2.val pcBase b6 hwaits_mem
    have hlow5 := lower_pSite5 rd q.1 q.2.val pcBase afterCopy
    have hprep : pc.prepare args b =
        some ⟨⟨afterCopy, hdr ++ Output.send⟩,
          some ({ head := .mk (arrEv q).event none }, curArrReady q j)⟩ := by
      have hdrop4 : afterWaitNodes q =
          .code pCode4 :: .site pSite2 :: .code pCode6 :: .site pSite4 ::
           .code pCode8 :: .site pSite3 :: .code pCode10 :: .site pSite5 :: afterBarrierNodes q := by
        simp [afterWaitNodes, afterBarrierNodes, hp, prodNodes_eq q.1]
      have hprep0 : pc.prepare args b = visitWork args pc.work ⟨b, []⟩ { pc with work := [], returned := none } :=
        prepare_simp_ready pc rd q b rfl rfl rfl
      have hr1 := prefix_run_eq ⟨b, []⟩ [site0Bind] b1 rfl hs_b1
      have hr2 := prefix_run_eq ⟨b1, [site0Bind]⟩ pCode4 b2 pCode4_noAt hs_b2
      have hr3 := prefix_run_eq ⟨b2, [site0Bind] ++ pCode4⟩ [site2Stmt] b3 rfl hs_b3
      have hr4 := prefix_run_eq ⟨b3, [site0Bind] ++ pCode4 ++ [site2Stmt]⟩ pCode6 b4 pCode6_noAt hs_b4
      have hr5 := prefix_run_eq ⟨b4, [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6⟩ [site4Stmt] b5 rfl hs_b5
      have hr6 := prefix_run_eq ⟨b5, [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6 ++ [site4Stmt]⟩ pCode8 b6 pCode8_noAt hs_b6
      have hr7 := prefix_run_eq ⟨b6, [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6 ++ [site4Stmt] ++ pCode8⟩ [site3Stmt] b7 rfl hs_b7
      have hr8 := prefix_run_eq ⟨b7, [site0Bind] ++ pCode4 ++ [site2Stmt] ++ pCode6 ++ [site4Stmt] ++ pCode8 ++ [site3Stmt]⟩ pCode10 afterCopy pCode10_noAt hpCode10Run
      have hnodesRun : visitNodes args (afterWaitNodes q) ⟨b1, [site0Bind]⟩ pcBase =
          some (Advance.cut ⟨afterCopy, hdr ++ Output.send⟩
            { head := .mk (arrEv q).event none }
            { work := [.emit { head := .mk (phaseWaitEv q (j + 1)).event none }, .code (afterBarrierNodes q)],
              ctaPhase := j + 1, waits := List.replicate (j + 1) (waitSiteId q) }) := by
        rw [hdrop4]
        dsimp only [pcBase, site0Bind, site2Stmt, site4Stmt, site3Stmt, remQ, a, ctaAgent, ctaOf] at hr2 hr3 hr4 hr5 hr6 hr7 hr8 hlow2 hlow4 hlow3 hlow5 ⊢
        rw [visitNodes_code _ _ _ _ _ _ hr2]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow2 hr3]
        rw [visitNodes_code _ _ _ _ _ _ hr4]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow4 hr5]
        rw [visitNodes_code _ _ _ _ _ _ hr6]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow3 hr7]
        rw [visitNodes_code _ _ _ _ _ _ hr8]
        rw [visitNodes_site_emit _ _ _ _ _ _ _ _ hlow5]
        simp [arrEv, phaseWaitEv, ctaOf, waitSiteId, hp, pCode10_spec, hdr,
          site0Bind, site2Stmt, site4Stmt, site3Stmt, bindRemQ, remQ, a, ctaAgent,
          List.replicate_succ, List.append_assoc]
      rw [hprep0]
      simp only [pc, curWaitReady, waitSiteId, waitBindWork, hp, ite_true, List.cons_append,
        visitWork]
      rw [visitNodes_code _ _ _ _ _ _ (by simpa [site0Bind] using hr1)]
      simp only [visitNodes, Option.bind_some, bind, pure, List.nil_append]
      dsimp only [pcBase] at hnodesRun
      rw [hnodesRun]
      simp [curArrReady]
    have hprepIn : prepareIn args pc s = some ⟨⟨afterCopy, hdr ++ Output.send⟩,
        some ({ head := .mk (arrEv q).event none }, curArrReady q j)⟩ := by
      simp only [prepareIn, Agent.cta?, Option.isSome_some, hgeo, args, launchArgs,
        guard, ite_true, Option.bind_some, bind, pure]
      exact hprep
    -- Compute footprint of `hdr ++ Output.send`
    have hfoot : stmtsFoot (hdr ++ Output.send) b = (lanesAtOff "input" (i * 128), lanesAtOff remQ (i % 32 * 128)) := by
      rw [skipHeader hdr Output.send b mid hhdrPure hhdrRun]
      let loadOp : Op .real [128] := .load .real (ptr "input_ptr" "i") .none
      let loaded := mid.setReg "data" .real [128] ⟨fun k => mid.readMemValue .real "input" (i * 128 + k.1.val)⟩
      let storeStmt : Stmt := .store .real [128] (ptr "remote_queue_ptr" "queue_offset") (.ref .real [128] "data") .none
      have hloadFoot : stmtFoot (.assign .real [128] "data" loadOp) mid = (lanesAtOff "input" (i * 128), ∅) := by
        simp [-Tile.scalar_eta, stmtFoot, loadOp, ptr, baseWord, opReads, accessCells, MaskOpt.Active, evalOp,
          hmid_inp, hmid_i, hmid_offs, Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natBlock, lanesAtOff]
      have hloadStep : stepStmt (.assign .real [128] "data" loadOp) mid = some loaded := by
        simp [-Tile.scalar_eta, stepStmt, loadOp, ptr, baseWord, evalOp,
          hmid_inp, hmid_i, hmid_offs, Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natBlock, loaded]
      have hstoreFoot : stmtFoot storeStmt loaded = (∅, lanesAtOff remQ (i % 32 * 128)) := by
        simp [-Tile.scalar_eta, stmtFoot, storeStmt, memReads, maskReads, ptr, baseWord, opReads,
          accessCells, MaskOpt.Active, evalOp, loaded, hmid_rem, hmid_off, hmid_offs, BlockState.setReg,
          Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natSlot, lanesAtOff]
      change stmtsFoot [.assign .real [128] "data" loadOp, storeStmt] mid = _
      rw [stmtsFoot, hloadFoot, hloadStep]
      change Foot.seq (lanesAtOff "input" (i * 128), ∅) (stmtsFoot [storeStmt] loaded) = _
      rw [stmtsFoot, hstoreFoot]
      cases stepStmt storeStmt loaded <;> simp [stmtsFoot, Foot.seq]
    -- Show `afterCopy` matches `Output.sendPhysical` on every cell!
    let mem' := s.setView a afterCopy
    have hrunCode : stepStmts (hdr ++ Output.send) b = some afterCopy :=
      (stepStmts.append_some hhdrRun).trans hsendRun
    have hview' : mem'.view a = afterCopy :=
      DistState.view_setView_after_stepStmts (c := ctaOf q) rfl _ _ hrunCode
    have hmid_mem : mid.mem = b.mem := stepStmts_prologue_mem hdr b mid hhdrPure hhdrRun
    have hafterCopy_regs : ∀ (dt : TileDType) (sh : TileShape) (nm : RegName),
        nm ≠ "data" → afterCopy.regs dt sh nm = mid.regs dt sh nm := by
      intro dt sh nm hne
      have hfold : ∀ (xs : List (TileIndex [128])) (st : BlockState),
          (xs.foldl (fun acc (k : TileIndex [128]) =>
            acc.writeMemTyped .real remQ (i % 32 * 128 + k.1.val)
              (mid.readMemValue .real "input" (i * 128 + k.1.val))) st).regs = st.regs := by
        intro xs; induction xs with
        | nil => intro st; rfl
        | cons x xs ih => intro st; rw [List.foldl_cons, ih]; rfl
      dsimp only [afterCopy, copied]
      rw [hfold]
      simp [BlockState.setReg, hne]
    refine ⟨mem', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · change ((agentProgram args).segment pc).run s = some mem'
      simp only [agentProgram, hprepIn, henter, Option.bind_some, bind]
      rw [Segment.ofStmts_run_view]
      change (stepStmts (hdr ++ Output.send) b).map (s.setView a) = some mem'
      rw [hrunCode]; rfl
    · intro p hpMem
      change p ∈ ((agentProgram args).segment pc).reads s ∪ ((agentProgram args).segment pc).writes s at hpMem
      simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpMem
      rcases hpMem with ⟨c, hc, rfl⟩ | ⟨c, hc, rfl⟩
      · change c ∈ (stmtsFoot (hdr ++ Output.send) b).1 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        change AccessibleAt l.symm a (ViewName.address a "input" (i * 128 + k.val))
        have haddr : ViewName.address a "input" (i * 128 + k.val) = ⟨.global q.1.val, "input", i * 128 + k.val⟩ := rfl
        rw [haddr]; exact ⟨trivial, Or.inl rfl⟩
      · change c ∈ (stmtsFoot (hdr ++ Output.send) b).2 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        change AccessibleAt l.symm a (ViewName.address a remQ (i % 32 * 128 + k.val))
        have haddr : ViewName.address a remQ (i % 32 * 128 + k.val) = ⟨.global ((q.1.val + 1) % g.n), "queue", i % 32 * 128 + k.val⟩ :=
          ViewName.address_name a _ (ViewName.visible_global _ _ _ _)
        rw [haddr]; exact ⟨trivial, Or.inr (by simp [l, hostLaunch, launchArgs])⟩
    · change (agentProgram args).next pc s = _
      simp only [agentProgram, hprepIn, Option.bind_some]
      rfl
    · rw [hview']
      simp only [LiveRegs, LiveBase, hp, ite_true]
      rw [hafterCopy_regs _ _ "peer_rank" (by decide), hafterCopy_regs _ _ "offs" (by decide),
          hafterCopy_regs _ _ "input_ptr" (by decide), hafterCopy_regs _ _ "queue_ptr" (by decide),
          hafterCopy_regs _ _ "i" (by decide), hafterCopy_regs _ _ "queue_offset" (by decide),
          hafterCopy_regs _ _ "queue_repeat" (by decide)]
      refine ⟨⟨?_, hmid_offs, hmid_inp, ?_⟩, hmid_i, hmid_off, ?_⟩
      · simp [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg, hpeer]
      · simp [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg, hq]
      · simp [mid, b7, b6, b5, b4, b3, b2, b1, BlockState.setReg, hrep]
    · exact hgeo
    · intro other hne
      dsimp only [mem']
      rw [DistState.setView_eq_setSubView]
      exact DistState.context_setSubView_ne s hne afterCopy
    · simp only [hp, ite_true, hdest]
      obtain ⟨t, hsend, _⟩ := Output.sendCell q.1.val ((q.1.val + 1) % g.n) s i 0
      refine ⟨t, hsend, fun p => ?_⟩
      by_cases hhit : ∃ k : Fin 128, (⟨.global ((q.1.val + 1) % g.n), "queue", i % 32 * 128 + k.val⟩ : Addr) = p
      · obtain ⟨k, rfl⟩ := hhit
        obtain ⟨t', hsend', hcell'⟩ := Output.sendCell q.1.val ((q.1.val + 1) % g.n) s i k
        rw [hsend] at hsend'; cases hsend'
        rw [hcell']
        have haddr : ViewName.address a remQ (i % 32 * 128 + k.val) =
            ⟨.global ((q.1.val + 1) % g.n), "queue", i % 32 * 128 + k.val⟩ :=
          ViewName.address_name a _ (ViewName.visible_global _ _ _ _)
        rw [← haddr]
        change (s.setView (.cta (ctaOf q)) afterCopy).cell (ViewName.address (.cta (ctaOf q)) remQ (i % 32 * 128 + k.val)) = _
        rw [readback, copied_lane mid "input" remQ (i * 128) (i % 32 * 128) (k, PUnit.unit)]
        simp only [BlockState.readMem, hmid_mem]
        rfl
      · push Not at hhit
        have hframeT := PayloadTrace.send_frame hsend p hhit
        rw [hframeT]
        apply (Segment.ofStmts_footprintSound (ctaOf q) (hdr ++ Output.send)).frame s mem'
        · rw [Segment.ofStmts_run_view]; change (stepStmts (hdr ++ Output.send) b).map (s.setView a) = some mem'
          rw [hrunCode]; rfl
        · simp only [Segment.ofStmts]
          rintro ⟨c, hc, rfl⟩
          change c ∈ (stmtsFoot (hdr ++ Output.send) b).2 at hc
          rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
          have haddr : ViewName.address (.cta (ctaOf q)) remQ (i % 32 * 128 + k.val) =
              ⟨.global ((q.1.val + 1) % g.n), "queue", i % 32 * 128 + k.val⟩ :=
            ViewName.address_name (.cta (ctaOf q)) _ (ViewName.visible_global _ _ _ _)
          exact hhit k haddr.symm
    · simp only [hp, ite_true, hdest]
      refine ⟨?_, ?_⟩
      · intro p hpR
        change p ∈ ((agentProgram args).segment pc).reads s at hpR
        simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpR
        obtain ⟨c, hc, rfl⟩ := hpR
        change c ∈ (stmtsFoot (hdr ++ Output.send) b).1 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        exact ⟨k, (show ViewName.address a "input" (i * 128 + k.val) = ⟨.global q.1.val, "input", i * 128 + k.val⟩ from rfl)⟩
      · intro p hpW
        change p ∈ ((agentProgram args).segment pc).writes s at hpW
        simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpW
        obtain ⟨c, hc, rfl⟩ := hpW
        change c ∈ (stmtsFoot (hdr ++ Output.send) b).2 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        exact ⟨k, ViewName.address_name a (⟨.global ((q.1.val + 1) % g.n), "queue", i % 32 * 128 + k.val⟩ : Addr) (ViewName.visible_global _ _ _ _)⟩
  · -- Consumer branch!
    have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
    have hdest : destRank q = q.1 := by simp [destRank, hge]
    rcases (by simpa [LiveBase, hhp] using hbase) with ⟨hoffs, hq⟩
    let site9Bind : Stmt := .assign .nat [] "__triton_dist_site9_result" (.constNat 9)
    let site10Stmt : Stmt := .assign .ptr [] "__triton_dist_site10_result" (.ref .ptr [] "__triton_dist_site10_arg0")
    let bindQ : Stmt := .assign .ptr [] "queue_ptr" (.ref .ptr [] "__triton_dist_site10_result")
    let hdr : List Stmt := [site9Bind] ++ cCode2 ++ [site10Stmt, bindQ]
    have hhdrPure : hdr.all prologueStmt = Bool.true := by
      simp [hdr, prologueStmt, prologueOp, cCode2_pure, site9Bind, site10Stmt, bindQ]
    set b1 := b.setReg "__triton_dist_site9_result" .nat [] (Tile.scalar (9 : Nat))
    have hs_b1 : stepStmts [site9Bind] b = some b1 := by
      simp [-Tile.scalar_eta, site9Bind, b1, stepStmts, stepStmt, Tile.scalar]
    set b2 := (b1.setReg "token" .nat [] (Tile.scalar (9 : Nat))).setReg
      "__triton_dist_site10_arg0" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))
    have hs_b2 : stepStmts cCode2 b1 = some b2 := by
      rw [cCode2_spec]
      simp [-Tile.scalar_eta, b2, b1, stepStmts, stepStmt, hq, BlockState.setReg, Tile.scalar]
    set b3 := b2.setReg "__triton_dist_site10_result" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))
    have hs_b3 : stepStmts [site10Stmt] b2 = some b3 := by
      simp [-Tile.scalar_eta, site10Stmt, b3, b2, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    set mid := b3.setReg "queue_ptr" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))
    have hs_mid : stepStmts [bindQ] b3 = some mid := by
      simp [-Tile.scalar_eta, bindQ, mid, b3, stepStmts, stepStmt, BlockState.setReg, Tile.scalar]
    have hhdrRun : stepStmts hdr b = some mid := by
      have hhdrEq : hdr = [site9Bind] ++ (cCode2 ++ ([site10Stmt] ++ [bindQ])) := by simp [hdr]
      rw [hhdrEq, stepStmts.append_some hs_b1, stepStmts.append_some hs_b2]
      exact (stepStmts.append_some hs_b3).trans hs_mid
    have hmid_i : mid.regs .int [] "i" = some (Tile.scalar (i : Int)) := by
      simp only [mid, b3, b2, b1, BlockState.setReg]
      exact hi
    have hmid_off : mid.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)) := by
      simp only [mid, b3, b2, b1, BlockState.setReg]
      exact hoff
    have hmid_offs : mid.regs .nat [128] "offs" = some lanes := by
      simp only [mid, b3, b2, b1, BlockState.setReg]
      exact hoffs
    have hmid_q : mid.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))) := by
      simp [mid, BlockState.setReg]
    let afterCopy := copied mid "queue" "output" (i % 32 * 128) (i * 128)
    have hrecvRun : stepStmts Output.receive mid = some afterCopy := by
      simp [-Tile.scalar_eta, Output.receive, output, copy, ptr, baseWord, stepStmts, stepStmt, evalOp,
        hmid_i, hmid_off, hmid_offs, hmid_q, BlockState.setReg, Tile.scalar, afterCopy,
        copied, Tile.ptrAdd, Tile.bop, lanes, NumericDType.mul, NumericDType.add,
        Broadcast.leftIndex, Broadcast.rightIndex, natSlot, natLane]
    have hcCode4Run : stepStmts cCode4 b3 = some afterCopy := by
      rw [cCode4_spec]
      exact (stepStmts.append_some hs_mid).trans hrecvRun
    let pcBase : Cursor := { work := [], ctaPhase := j, waits := 9 :: List.replicate j 9 }
    have hwaits_mem : 9 ∈ pcBase.waits := by simp [pcBase]
    have hlow10 := lower_cSite10 rd q.1 q.2.val pcBase b2 hwaits_mem
    have hlow11 := lower_cSite11 rd q.1 q.2.val pcBase afterCopy
    have hprep : pc.prepare args b =
        some ⟨⟨afterCopy, hdr ++ Output.receive⟩,
          some ({ head := .mk (arrEv q).event none }, curArrReady q j)⟩ := by
      have hdrop2 : afterWaitNodes q =
          .code cCode2 :: .site cSite10 :: .code cCode4 :: .site cSite11 :: afterBarrierNodes q := by
        simp [afterWaitNodes, afterBarrierNodes, hhp, consNodes_eq q.1]
      have hprep0 : pc.prepare args b = visitWork args pc.work ⟨b, []⟩ { pc with work := [], returned := none } :=
        prepare_simp_ready pc rd q b rfl rfl rfl
      have hr1 := prefix_run_eq ⟨b, []⟩ [site9Bind] b1 rfl hs_b1
      have hr2 := prefix_run_eq ⟨b1, [site9Bind]⟩ cCode2 b2 cCode2_noAt hs_b2
      have hr3 := prefix_run_eq ⟨b2, [site9Bind] ++ cCode2⟩ [site10Stmt] b3 rfl hs_b3
      have hr4 := prefix_run_eq ⟨b3, [site9Bind] ++ cCode2 ++ [site10Stmt]⟩ cCode4 afterCopy cCode4_noAt hcCode4Run
      have hnodesRun : visitNodes args (afterWaitNodes q) ⟨b1, [site9Bind]⟩ pcBase =
          some (Advance.cut ⟨afterCopy, hdr ++ Output.receive⟩
            { head := .mk (arrEv q).event none }
            { work := [.emit { head := .mk (phaseWaitEv q (j + 1)).event none }, .code (afterBarrierNodes q)],
              ctaPhase := j + 1, waits := List.replicate (j + 1) (waitSiteId q) }) := by
        rw [hdrop2]
        dsimp only [pcBase, site9Bind, site10Stmt] at hr2 hr3 hr4 hlow10 hlow11 ⊢
        rw [visitNodes_code _ _ _ _ _ _ hr2]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow10 hr3]
        rw [visitNodes_code _ _ _ _ _ _ hr4]
        rw [visitNodes_site_emit _ _ _ _ _ _ _ _ hlow11]
        simp [arrEv, phaseWaitEv, ctaOf, waitSiteId, hhp, cCode4_spec, hdr,
          site9Bind, site10Stmt, bindQ, List.replicate_succ, List.append_assoc]
      rw [hprep0]
      simp only [pc, curWaitReady, waitSiteId, waitBindWork, hhp, Bool.false_eq_true, ite_false, List.cons_append,
        visitWork]
      rw [visitNodes_code _ _ _ _ _ _ (by simpa [site9Bind] using hr1)]
      simp only [visitNodes, Option.bind_some, bind, pure, List.nil_append]
      dsimp only [pcBase] at hnodesRun
      rw [hnodesRun]
      simp [curArrReady]
    have hprepIn : prepareIn args pc s = some ⟨⟨afterCopy, hdr ++ Output.receive⟩,
        some ({ head := .mk (arrEv q).event none }, curArrReady q j)⟩ := by
      simp only [prepareIn, Agent.cta?, Option.isSome_some, hgeo, args, launchArgs,
        guard, ite_true, Option.bind_some, bind, pure]
      exact hprep
    have hfoot : stmtsFoot (hdr ++ Output.receive) b = (lanesAtOff "queue" (i % 32 * 128), lanesAtOff "output" (i * 128)) := by
      rw [skipHeader hdr Output.receive b mid hhdrPure hhdrRun]
      let loadOp : Op .real [128] := .load .real (ptr "queue_ptr" "queue_offset") .none
      let loaded := mid.setReg "data" .real [128] ⟨fun k => mid.readMemValue .real "queue" (i % 32 * 128 + k.1.val)⟩
      let storeStmt : Stmt := .store .real [128] output (.ref .real [128] "data") .none
      have hloadFoot : stmtFoot (.assign .real [128] "data" loadOp) mid = (lanesAtOff "queue" (i % 32 * 128), ∅) := by
        simp [-Tile.scalar_eta, stmtFoot, loadOp, ptr, baseWord, opReads, accessCells, MaskOpt.Active, evalOp,
          hmid_q, hmid_off, hmid_offs, Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natSlot, lanesAtOff]
      have hloadStep : stepStmt (.assign .real [128] "data" loadOp) mid = some loaded := by
        simp [-Tile.scalar_eta, stepStmt, loadOp, ptr, baseWord, evalOp,
          hmid_q, hmid_off, hmid_offs, Tile.ptrAdd, Tile.bop, Tile.scalar, lanes, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex, natSlot, loaded]
      have hstoreFoot : stmtFoot storeStmt loaded = (∅, lanesAtOff "output" (i * 128)) := by
        simp [-Tile.scalar_eta, stmtFoot, storeStmt, memReads, maskReads, output, baseWord, opReads,
          accessCells, MaskOpt.Active, evalOp, loaded, hmid_i, hmid_offs, BlockState.setReg,
          Tile.bop, Tile.scalar, lanes, NumericDType.mul, NumericDType.add,
          Broadcast.leftIndex, Broadcast.rightIndex, Region.cast, natLane, lanesAtOff]
      change stmtsFoot [.assign .real [128] "data" loadOp, storeStmt] mid = _
      rw [stmtsFoot, hloadFoot, hloadStep]
      change Foot.seq (lanesAtOff "queue" (i % 32 * 128), ∅) (stmtsFoot [storeStmt] loaded) = _
      rw [stmtsFoot, hstoreFoot]
      cases stepStmt storeStmt loaded <;> simp [stmtsFoot, Foot.seq]
    let mem' := s.setView a afterCopy
    have hrunCode : stepStmts (hdr ++ Output.receive) b = some afterCopy :=
      (stepStmts.append_some hhdrRun).trans hrecvRun
    have hview' : mem'.view a = afterCopy :=
      DistState.view_setView_after_stepStmts (c := ctaOf q) rfl _ _ hrunCode
    have hmid_mem : mid.mem = b.mem := stepStmts_prologue_mem hdr b mid hhdrPure hhdrRun
    have hafterCopy_regs : ∀ (dt : TileDType) (sh : TileShape) (nm : RegName),
        nm ≠ "data" → afterCopy.regs dt sh nm = mid.regs dt sh nm := by
      intro dt sh nm hne
      have hfold : ∀ (xs : List (TileIndex [128])) (st : BlockState),
          (xs.foldl (fun acc (k : TileIndex [128]) =>
            acc.writeMemTyped .real "output" (i * 128 + k.1.val)
              (mid.readMemValue .real "queue" (i % 32 * 128 + k.1.val))) st).regs = st.regs := by
        intro xs; induction xs with
        | nil => intro st; rfl
        | cons x xs ih => intro st; rw [List.foldl_cons, ih]; rfl
      dsimp only [afterCopy, copied]
      rw [hfold]
      simp [BlockState.setReg, hne]
    refine ⟨mem', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · change ((agentProgram args).segment pc).run s = some mem'
      simp only [agentProgram, hprepIn, henter, Option.bind_some, bind]
      rw [Segment.ofStmts_run_view]
      change (stepStmts (hdr ++ Output.receive) b).map (s.setView a) = some mem'
      rw [hrunCode]; rfl
    · intro p hpMem
      change p ∈ ((agentProgram args).segment pc).reads s ∪ ((agentProgram args).segment pc).writes s at hpMem
      simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpMem
      rcases hpMem with ⟨c, hc, rfl⟩ | ⟨c, hc, rfl⟩
      · change c ∈ (stmtsFoot (hdr ++ Output.receive) b).1 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        change AccessibleAt l.symm a (ViewName.address a "queue" (i % 32 * 128 + k.val))
        have haddr : ViewName.address a "queue" (i % 32 * 128 + k.val) = ⟨.global q.1.val, "queue", i % 32 * 128 + k.val⟩ := rfl
        rw [haddr]; exact ⟨trivial, Or.inl rfl⟩
      · change c ∈ (stmtsFoot (hdr ++ Output.receive) b).2 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        change AccessibleAt l.symm a (ViewName.address a "output" (i * 128 + k.val))
        have haddr : ViewName.address a "output" (i * 128 + k.val) = ⟨.global q.1.val, "output", i * 128 + k.val⟩ := rfl
        rw [haddr]; exact ⟨trivial, Or.inl rfl⟩
    · change (agentProgram args).next pc s = _
      simp only [agentProgram, hprepIn, Option.bind_some]
      rfl
    · rw [hview']
      simp only [LiveRegs, LiveBase, hhp, Bool.false_eq_true, ite_false]
      rw [hafterCopy_regs _ _ "offs" (by decide), hafterCopy_regs _ _ "queue_ptr" (by decide),
          hafterCopy_regs _ _ "i" (by decide), hafterCopy_regs _ _ "queue_offset" (by decide),
          hafterCopy_regs _ _ "queue_repeat" (by decide)]
      refine ⟨⟨hmid_offs, hmid_q⟩, hmid_i, hmid_off, ?_⟩
      simp [mid, b3, b2, b1, BlockState.setReg, hrep]
    · exact hgeo
    · intro other hne
      dsimp only [mem']
      rw [DistState.setView_eq_setSubView]
      exact DistState.context_setSubView_ne s hne afterCopy
    · simp only [hhp, Bool.false_eq_true, ite_false, hdest]
      obtain ⟨t, hrecv, _⟩ := Output.receiveCell q.1.val s i 0
      refine ⟨t, hrecv, fun p => ?_⟩
      by_cases hhit : ∃ k : Fin 128, (⟨.global q.1.val, "output", i * 128 + k.val⟩ : Addr) = p
      · obtain ⟨k, rfl⟩ := hhit
        obtain ⟨t', hrecv', hcell'⟩ := Output.receiveCell q.1.val s i k
        rw [hrecv] at hrecv'; cases hrecv'
        rw [hcell']
        have haddr : ViewName.address (.cta (ctaOf q)) "output" (i * 128 + k.val) =
            ⟨.global q.1.val, "output", i * 128 + k.val⟩ := rfl
        rw [← haddr]
        change (s.setView (.cta (ctaOf q)) afterCopy).cell (ViewName.address (.cta (ctaOf q)) "output" (i * 128 + k.val)) = _
        rw [readback, copied_lane mid "queue" "output" (i % 32 * 128) (i * 128) (k, PUnit.unit)]
        simp only [BlockState.readMem, hmid_mem]
        rfl
      · push Not at hhit
        have hframeT := PayloadTrace.receive_frame hrecv p hhit
        rw [hframeT]
        apply (Segment.ofStmts_footprintSound (ctaOf q) (hdr ++ Output.receive)).frame s mem'
        · rw [Segment.ofStmts_run_view]; change (stepStmts (hdr ++ Output.receive) b).map (s.setView a) = some mem'
          rw [hrunCode]; rfl
        · simp only [Segment.ofStmts]
          rintro ⟨c, hc, rfl⟩
          change c ∈ (stmtsFoot (hdr ++ Output.receive) b).2 at hc
          rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
          have haddr : ViewName.address (.cta (ctaOf q)) "output" (i * 128 + k.val) =
              ⟨.global q.1.val, "output", i * 128 + k.val⟩ := rfl
          exact hhit k haddr.symm
    · simp only [hhp, Bool.false_eq_true, ite_false, hdest]
      refine ⟨?_, ?_⟩
      · intro p hpR
        change p ∈ ((agentProgram args).segment pc).reads s at hpR
        simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpR
        obtain ⟨c, hc, rfl⟩ := hpR
        change c ∈ (stmtsFoot (hdr ++ Output.receive) b).1 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        exact ⟨k, (show ViewName.address a "queue" (i % 32 * 128 + k.val) = ⟨.global q.1.val, "queue", i % 32 * 128 + k.val⟩ from rfl)⟩
      · intro p hpW
        change p ∈ ((agentProgram args).segment pc).writes s at hpW
        simp only [agentProgram, hprepIn, henter, Segment.ofStmts] at hpW
        obtain ⟨c, hc, rfl⟩ := hpW
        change c ∈ (stmtsFoot (hdr ++ Output.receive) b).2 at hc
        rw [hfoot] at hc; obtain ⟨k, rfl⟩ := hc
        exact ⟨k, (show ViewName.address a "output" (i * 128 + k.val) = ⟨.global q.1.val, "output", i * 128 + k.val⟩ from rfl)⟩

/-- Segs 3, 4, 5 (Empty segments between barrier arrival, phase wait, shmem fence, and sys fence). -/
theorem arrReady_prepare (rd : DL.WaitReading) (q : CTA g) (j : Nat) (b : BlockState) :
    (curArrReady q j).prepare (launchArgs rd g.n q.1.val q.2.val) b =
      some ⟨⟨b, []⟩, some ({ head := .mk (phaseWaitEv q (j + 1)).event none }, curPhaseReady q j)⟩ := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  simp [curArrReady, curPhaseReady, visitWork]

theorem phaseReady_prepare (rd : DL.WaitReading) (q : CTA g) (j : Nat) (b : BlockState) :
    (curPhaseReady q j).prepare (launchArgs rd g.n q.1.val q.2.val) b =
      some ⟨⟨b, []⟩, some ({ head := .mk (shmemEv q).event none }, curShmemReady q j)⟩ := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  by_cases hp : isProd q = Bool.true
  · have hdrop12 : afterBarrierNodes q = [.site pSite6, .site pSite7, .code pCode14, .site pSite8] := by
      simp [afterBarrierNodes, hp, prodNodes_eq q.1]
    have hdrop13 : afterShmemNodes q = [.site pSite7, .code pCode14, .site pSite8] := by
      simp [afterShmemNodes, hp, prodNodes_eq q.1]
    simp [curPhaseReady, curShmemReady, visitWork, hdrop12, hdrop13, visitNodes, visitNode,
      lower_pSite6, visitSite, shmemEv]
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hdrop6 : afterBarrierNodes q = [.site cSite12, .site cSite13, .code (cCode8 q.1.val), .site cSite14] := by
      simp [afterBarrierNodes, hhp, consNodes_eq q.1]
    have hdrop7 : afterShmemNodes q = [.site cSite13, .code (cCode8 q.1.val), .site cSite14] := by
      simp [afterShmemNodes, hhp, consNodes_eq q.1]
    simp [curPhaseReady, curShmemReady, visitWork, hdrop6, hdrop7, visitNodes, visitNode,
      lower_cSite12, visitSite, shmemEv]

theorem shmemReady_prepare (rd : DL.WaitReading) (q : CTA g) (j : Nat) (b : BlockState) :
    (curShmemReady q j).prepare (launchArgs rd g.n q.1.val q.2.val) b =
      some ⟨⟨b, []⟩, some ({ head := .mk (sysEv q).event none }, curSysReady q j)⟩ := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  by_cases hp : isProd q = Bool.true
  · have hdrop13 : afterShmemNodes q = [.site pSite7, .code pCode14, .site pSite8] := by
      simp [afterShmemNodes, hp, prodNodes_eq q.1]
    have hdrop14 : afterSysNodes q = [.code pCode14, .site pSite8] := by
      simp [afterSysNodes, hp, prodNodes_eq q.1]
    simp [curShmemReady, curSysReady, visitWork, hdrop13, hdrop14, visitNodes, visitNode,
      lower_pSite7, visitSite, sysEv]
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hdrop7 : afterShmemNodes q = [.site cSite13, .code (cCode8 q.1.val), .site cSite14] := by
      simp [afterShmemNodes, hhp, consNodes_eq q.1]
    have hdrop8 : afterSysNodes q = [.code (cCode8 q.1.val), .site cSite14] := by
      simp [afterSysNodes, hhp, consNodes_eq q.1]
    simp [curShmemReady, curSysReady, visitWork, hdrop7, hdrop8, visitNodes, visitNode,
      lower_cSite13, visitSite, sysEv]

/-- Seg 6 (Notify setup): from `curSysReady q j` on any state with `LiveRegs q j`,
the CTA runs pure notify-operand code, preserves `LiveRegs q j`, and parks at `setEv q j`. -/
theorem sysReady_prepare (rd : DL.WaitReading) (q : CTA g) {j : Nat} (hj : j < iterCount q)
    (b : BlockState) (hlive : LiveRegs q j b) :
    ∃ evalState code,
      (curSysReady q j).prepare (launchArgs rd g.n q.1.val q.2.val) b =
        some ⟨⟨evalState, code⟩, some ({ head := .mk (setEv q j).event none }, curSetReady q j)⟩ ∧
      code.all prologueStmt = Bool.true ∧
      LiveRegs q j evalState ∧ evalState.mem = b.mem := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  have hfits := g.fits
  have hi_div : itemOf q j / slots < (g.D + 31) / 32 := itemOf_div_lt q hj
  rcases hlive with ⟨hbase, hi, hoff, hrep⟩
  let i := itemOf q j
  by_cases hp : isProd q = Bool.true
  · have hlt : q.2.val < producers := by simpa [isProd] using hp
    have hdest : destRank q = ⟨(q.1.val + 1) % g.n, Nat.mod_lt _ (by have := g.hRanks; omega)⟩ := by simp [destRank, hlt, nextRank]
    rcases (by simpa [LiveBase, hp] using hbase) with ⟨hpeer, hoffs, hinp, hq⟩
    have hs14 := step_pCode14 q.1 i b hpeer hoff hrep
    set b1 := ((b.setReg "__triton_dist_site8_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
      "__triton_dist_site8_arg1" .nat [] (Tile.scalar ((q.1.val + 1) % g.n))).setReg
      "__triton_dist_site8_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 1 : Nat) : Int))
    let pcBase : Cursor := { work := [], ctaPhase := j + 1, waits := List.replicate (j + 1) 0 }
    have hlow8 := lower_pSite8 rd q.1 q.2.val (i % 32) (2 * (i / 32) + 1) (by unfold slots at hi_div; omega) pcBase b1
      (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg])
    have hdrop14 : afterSysNodes q = [.code pCode14, .site pSite8] := by
      simp [afterSysNodes, hp, prodNodes_eq q.1]
    refine ⟨b1, pCode14, ?_, pCode14_pure, ?_, rfl⟩
    · have hr14 := prefix_run_eq ⟨b, []⟩ pCode14 b1 pCode14_noAt hs14
      dsimp only [pcBase] at hlow8
      simp only [curSysReady, waitSiteId, hp, ite_true, List.cons_append,
        visitWork, hdrop14, visitNodes, visitNode, hr14, Option.bind_some, bind, pure,
        List.nil_append, hlow8, visitSite]
      simp [curSetReady, setEv, sig, hp, hdest, waitSiteId, slots, i]
    · simp only [LiveRegs, LiveBase, hp, ite_true, b1, BlockState.setReg, hpeer, hoffs, hinp, hq, hi, hoff, hrep, i]
      exact ⟨⟨rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl⟩
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
    have hdest : destRank q = q.1 := by simp [destRank, hge]
    rcases (by simpa [LiveBase, hhp] using hbase) with ⟨hoffs, hq⟩
    have hs8 := step_cCode8 q.1 i b hoff hrep
    set b1 := ((b.setReg "__triton_dist_site14_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
      "__triton_dist_site14_arg1" .nat [] (Tile.scalar q.1.val)).setReg
      "__triton_dist_site14_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 2 : Nat) : Int))
    let pcBase : Cursor := { work := [], ctaPhase := j + 1, waits := List.replicate (j + 1) 9 }
    have hlow14 := lower_cSite14 rd q.1 q.2.val (i % 32) (2 * (i / 32) + 2) (by unfold slots at hi_div; omega) pcBase b1
      (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg])
    have hdrop8 : afterSysNodes q = [.code (cCode8 q.1.val), .site cSite14] := by
      simp [afterSysNodes, hhp, consNodes_eq q.1]
    refine ⟨b1, cCode8 q.1.val, ?_, cCode8_pure q.1, ?_, rfl⟩
    · have hr8 := prefix_run_eq ⟨b, []⟩ (cCode8 q.1.val) b1 (cCode8_noAt q.1) hs8
      dsimp only [pcBase] at hlow14
      simp only [curSysReady, waitSiteId, hhp, Bool.false_eq_true, ite_false, List.cons_append,
        visitWork, hdrop8, visitNodes, visitNode, hr8, Option.bind_some, bind, pure,
        List.nil_append, hlow14, visitSite]
      simp [curSetReady, setEv, sig, hhp, hdest, waitSiteId, slots, i]
    · simp only [LiveRegs, LiveBase, hhp, Bool.false_eq_true, ite_false, b1, BlockState.setReg, hoffs, hq, hi, hoff, hrep, i]
      exact ⟨⟨rfl, rfl⟩, rfl, rfl, rfl⟩

/-- Seg 7a (Next iteration): from `curSetReady q j` when `j + 1 < iterCount q`,
the CTA runs pure next-iteration setup, updates `LiveRegs` to `j + 1`, and parks at `waitEv rd q (j + 1)`. -/
theorem setReady_prepare_next (rd : DL.WaitReading) (q : CTA g) {j : Nat}
    (hnext : j + 1 < iterCount q) (b : BlockState) (hlive : LiveRegs q j b) :
    ∃ evalState code,
      (curSetReady q j).prepare (launchArgs rd g.n q.1.val q.2.val) b =
        some ⟨⟨evalState, code⟩, some ({ head := .mk (waitEv rd q (j + 1)).event none }, curWaitReady q (j + 1))⟩ ∧
      code.all prologueStmt = Bool.true ∧
      LiveRegs q (j + 1) evalState ∧ evalState.mem = b.mem := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  obtain ⟨evalState, added, hiter, hpure, hlive', hmem⟩ :=
    eval_iter_wait rd q hnext b [] hlive.1 (j + 1) (List.replicate (j + 1) (waitSiteId q)) ((allBindings q).drop (j + 2))
  refine ⟨evalState, added, ?_, hpure, hlive', hmem⟩
  have hdrop := allBindings_drop_lt q hnext
  simp only [curSetReady, List.cons_append, visitWork, visitNodes, Option.bind_some, bind, pure,
    hdrop, hiter, List.nil_append]
  rfl

/-- Seg 7b (Exit): from `curSetReady q j` on the last iteration (`j + 1 = iterCount q`),
the CTA executes empty code and finishes (`cut.next = none`). -/
theorem setReady_prepare_done (rd : DL.WaitReading) (q : CTA g) {j : Nat}
    (hlast : j + 1 = iterCount q) (b : BlockState) :
    (curSetReady q j).prepare (launchArgs rd g.n q.1.val q.2.val) b = some ⟨⟨b, []⟩, none⟩ := by
  rw [prepare_simp_ready _ rd q b rfl rfl rfl]
  have hdrop : (allBindings q).drop (j + 1) = [] := by rw [hlast]; exact allBindings_drop_done q
  simp only [curSetReady, List.cons_append, visitWork, visitNodes, Option.bind_some, bind, pure,
    hdrop, visitIterations, List.nil_append, visitWork_tailWork]

#axiomsClean cCode8_pure
#print_trust_assumptions cCode8_pure
#axiomsClean cCode8_noAt
#print_trust_assumptions cCode8_noAt
#axiomsClean cCode8_spec
#print_trust_assumptions cCode8_spec
#axiomsClean step_pCode14
#print_trust_assumptions step_pCode14
#axiomsClean step_cCode8
#print_trust_assumptions step_cCode8
#axiomsClean payload_prepare
#print_trust_assumptions payload_prepare
#axiomsClean arrReady_prepare
#print_trust_assumptions arrReady_prepare
#axiomsClean phaseReady_prepare
#print_trust_assumptions phaseReady_prepare
#axiomsClean shmemReady_prepare
#print_trust_assumptions shmemReady_prepare
#axiomsClean sysReady_prepare
#print_trust_assumptions sysReady_prepare
#axiomsClean setReady_prepare_next
#print_trust_assumptions setReady_prepare_next
#axiomsClean setReady_prepare_done
#print_trust_assumptions setReady_prepare_done

end VeriTile.Bench.T01.Symbolic
