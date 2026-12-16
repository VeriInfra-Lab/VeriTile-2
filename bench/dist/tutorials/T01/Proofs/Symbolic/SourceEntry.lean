import bench.dist.tutorials.T01.Proofs.Symbolic.SourceLowering
import bench.dist.tutorials.T01.Proofs.WholeBridge
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! K1 entry and iteration cuts. The rank-specific prologue computes the
successor modulo the actual number of ranks. The loop trip count uses g.D. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed
open private intBindings iterationBindings intReg natReg stepPrefixCode visitWork visitNodes visitNode visitSite visitIterations
  Advance Advance.more Advance.cut Prefix.run lowerSite
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private lanes copied copied_lane copy ptr baseWord output natBlock natSlot natLane readback
  from bench.dist.tutorials.T01.Proofs.Output
open private fold_frame writeback_frame from bench.dist.tutorials.T01.Correct
open private prologueStmt prologueOp prologueOp_empty prologue_empty from bench.dist.tutorials.T01.Proofs.Execution
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private pCode0 pSite1 pCode2 pSite0 pCode4 pSite2
  pCode6 pSite4 pCode8 pSite3 pCode10 pSite5
  pSite6 pSite7 pCode14 pSite8 cCode0 cSite9
  cCode2 cSite10 cCode4 cSite11 cSite12 cSite13
  cCode8 cSite14 pCode0_pure pCode2_pure cCode0_pure pCode0_noAt
  pCode2_noAt cCode0_noAt slotOp genOp sigBase pCode0_spec
  prefix_run_eq step_slot_gen step_pCode2
  step_cCode0 setReg_ne setReg_same visitNodes_code visitNodes_site_code visitNodes_site_emit
  visitNodes_branch_nil_true visitNodes_branch_nil_false visitNodes_loop_nil topCommon topCond topConsPro
  topProdBounds topConsBounds topCommon_pure topCond_pure topConsPro_pure topCommon_noAt
  topCond_noAt topConsPro_noAt topCond_spec step_topCommon topConsPro_spec
  from bench.dist.tutorials.T01.Proofs.WholeBridge

variable {g : Cfg}

theorem prodNodes_eq (r : Fin g.n) :
    prodNodes g r.val =
      [.code pCode0, .site pSite1, .code pCode2, .site pSite0,
       .code pCode4, .site pSite2, .code pCode6, .site pSite4,
       .code pCode8, .site pSite3, .code pCode10, .site pSite5,
       .site pSite6, .site pSite7, .code pCode14, .site pSite8] := by
  rfl'

theorem consNodes_eq (r : Fin g.n) :
    consNodes g r.val =
      [.code cCode0, .site cSite9, .code cCode2, .site cSite10,
       .code cCode4, .site cSite11, .site cSite12, .site cSite13,
       .code (cCode8 r.val), .site cSite14] := by
  rfl'

theorem step_pCode0 (r : Fin g.n) (i : Nat) (b : BlockState)
    (hpeer : b.regs .nat [] "peer_rank" = some (Tile.scalar ((r.val + 1) % g.n)))
    (hi : b.regs .int [] "i" = some (Tile.scalar (i : Int))) :
    stepStmts pCode0 b = some
      ((((b.setReg "queue_offset" .int [] (Tile.scalar ((i % 32 : Nat) : Int))).setReg
        "queue_repeat" .int [] (Tile.scalar ((i / 32 : Nat) : Int))).setReg
        "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), (0 : Nat)))).setReg
        "__triton_dist_site1_arg1" .nat [] (Tile.scalar ((r.val + 1) % g.n))) := by
  rw [pCode0_spec]
  have h12 := step_slot_gen b i hi
  change stepStmts ([.assign .int [] "queue_offset" slotOp, .assign .int [] "queue_repeat" genOp] ++
    [.assign .ptr [] "__triton_dist_site1_arg0" (.ptrAdd .nil sigBase (.constNat 0)),
     .assign .nat [] "__triton_dist_site1_arg1" (.ref .nat [] "peer_rank")]) b = _
  rw [stepStmts.append_some h12]
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, sigBase, hpeer, BlockState.setReg,
    Tile.scalar, Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex]

theorem eval_iter_wait (rd : DL.WaitReading) (q : CTA g) {j : Nat} (hj : j < iterCount q)
    (b : BlockState) (preCode : List Stmt) (base : LiveBase q b)
    (phase : Nat) (waits : List Nat) (rem : List Stmt) :
    let args := launchArgs rd g.n q.1.val q.2.val
    let pc : Cursor := { work := [], ctaPhase := phase, waits }
    let bindStmt := Stmt.assign .int [] "i" (.constInt (itemOf q j : Int))
    ∃ evalState added,
      visitIterations (visitNodes args (loopNodes q)) (loopNodes q) (bindStmt :: rem) ⟨b, preCode⟩ pc =
        some (Advance.cut ⟨evalState, preCode ++ added⟩
          { head := .mk (waitEv rd q j).event none }
          { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q),
                     .iterations rem (loopNodes q)],
            ctaPhase := phase, waits }) ∧
      added.all prologueStmt = Bool.true ∧
      LiveRegs q j evalState ∧ evalState.mem = b.mem := by
  let args := launchArgs rd g.n q.1.val q.2.val
  let pc : Cursor := { work := [], ctaPhase := phase, waits }
  let i := itemOf q j
  have hfits := g.fits
  have hi_div : i / slots < (g.D + 31) / 32 := itemOf_div_lt q hj
  have hbind : Prefix.run (⟨b, preCode⟩ : Prefix) [Stmt.assign .int [] "i" (.constInt (i : Int))] =
      some ⟨b.setReg "i" .int [] (Tile.scalar (i : Int)), preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ := by
    apply prefix_run_eq _ _ _ rfl
    simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, Tile.scalar]
  by_cases hp : isProd q = Bool.true
  · have hlt : q.2.val < producers := by simpa [isProd] using hp
    rcases (by simpa [LiveBase, hp] using base) with ⟨hpeer, hoffs, hinp, hq⟩
    let b1 := b.setReg "i" .int [] (Tile.scalar (i : Int))
    have hs0 := step_pCode0 q.1 i b1 (by simp [b1, BlockState.setReg, hpeer]) (by simp [b1, BlockState.setReg])
    set b2 := (((b1.setReg "queue_offset" .int [] (Tile.scalar ((i % 32 : Nat) : Int))).setReg
      "queue_repeat" .int [] (Tile.scalar ((i / 32 : Nat) : Int))).setReg
      "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), (0 : Nat)))).setReg
      "__triton_dist_site1_arg1" .nat [] (Tile.scalar ((q.1.val + 1) % g.n))
    let remSig := ViewName.ofSpace (.cta ⟨q.1.val, [q.2.val]⟩) (.global ((q.1.val + 1) % g.n)) "signal"
    let site1Stmt : Stmt := .assign .ptr [] "__triton_dist_site1_result" (.ptrAdd .nil (.ptrBase remSig) (.constNat 0))
    have hlow1 := lower_pSite1 rd q.1 q.2.val pc b2 (by simp [b2, BlockState.setReg]) (by simp [b2, BlockState.setReg])
    let b3 := b2.setReg "__triton_dist_site1_result" .ptr [] (Tile.scalar (remSig, (0 : Nat)))
    have hs1 : stepStmts [site1Stmt] b2 = some b3 := by
      simp [-Tile.scalar_eta, site1Stmt, b3, stepStmts, stepStmt, evalOp, Tile.scalar, Tile.ptrAdd,
        Broadcast.leftIndex, Broadcast.rightIndex]
    have hs2 := step_pCode2 remSig i b3 (by simp [b3, BlockState.setReg])
      (by simp [b3, b2, BlockState.setReg]) (by simp [b3, b2, BlockState.setReg])
    set b4 := ((b3.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (remSig, i % 32))).setReg
      "__triton_dist_site0_arg1" .nat [] (Tile.scalar (1 : Nat))).setReg
      "__triton_dist_site0_arg2" .int [] (Tile.scalar ((2 * (i / 32) : Nat) : Int))
    have hlow0 := lower_pSite0 rd q.1 q.2.val (i % 32) (2 * (i / 32)) (by unfold slots at hi_div; omega) pc b4
      (by simp [b4, BlockState.setReg]; rfl) (by simp [b4, BlockState.setReg]) (by simp [b4, BlockState.setReg])
    let added := [Stmt.assign .int [] "i" (.constInt (i : Int))] ++ pCode0 ++ [site1Stmt] ++ pCode2
    refine ⟨b4, added, ?_, ?_, ?_, ?_⟩
    · have hnodes : loopNodes q = prodNodes g q.1.val := by simp [loopNodes, hp]
      have hdest : destRank q = ⟨(q.1.val + 1) % g.n, Nat.mod_lt _ (by have := g.hRanks; omega)⟩ := by simp [destRank, hlt, nextRank]
      have hsplit : prodNodes g q.1.val =
          .code pCode0 :: .site pSite1 :: .code pCode2 :: .site pSite0 :: afterWaitNodes q := by
        simp [afterWaitNodes, hp, prodNodes_eq q.1]
      have hr0 := prefix_run_eq ⟨b1, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ pCode0 b2 pCode0_noAt hs0
      have hr1 := prefix_run_eq ⟨b2, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))] ++ pCode0⟩ [site1Stmt] b3 rfl hs1
      have hr2 := prefix_run_eq ⟨b3, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))] ++ pCode0 ++ [site1Stmt]⟩ pCode2 b4 pCode2_noAt hs2
      have hbody : visitNodes args (prodNodes g q.1.val) ⟨b1, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ pc =
          some (Advance.cut ⟨b4, preCode ++ added⟩
            { head := .mk (waitEv rd q j).event none }
            { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q)],
              ctaPhase := phase, waits }) := by
        rw [hsplit]
        dsimp only [b1, b3, i, site1Stmt, remSig, pc] at hr0 hr1 hr2 hlow1 hlow0 ⊢
        rw [visitNodes_code _ _ _ _ _ _ hr0]
        rw [visitNodes_site_code _ _ _ _ _ _ _ _ hlow1 hr1]
        rw [visitNodes_code _ _ _ _ _ _ hr2]
        exact (visitNodes_site_emit args pSite0 (afterWaitNodes q)
          ⟨b4, preCode ++ [Stmt.assign .int [] "i" (.constInt (itemOf q j : Int))] ++ pCode0 ++ [site1Stmt] ++ pCode2⟩
          pc pc _ _ hlow0).trans (by
            simp [waitEv, hp, hdest, waitSiteId, waitBindWork, slots, i, pc, added, List.append_assoc])
      rw [visitIterations, hbind]; dsimp only [Option.bind_some, bind]
      rw [hnodes, hbody]
      rfl
    · simp [added, prologueStmt, prologueOp, pCode0_pure, pCode2_pure, site1Stmt]
    · have h4peer : b4.regs .nat [] "peer_rank" = some (Tile.scalar ((q.1.val + 1) % g.n)) := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact hpeer
      have h4offs : b4.regs .nat [128] "offs" = some lanes := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact hoffs
      have h4inp : b4.regs .ptr [] "input_ptr" = some (Tile.scalar (("input" : RegionName), (0 : Nat))) := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact hinp
      have h4q : b4.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))) := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact hq
      have h4i : b4.regs .int [] "i" = some (Tile.scalar (i : Int)) := by
        dsimp only [b4, b3, b2, b1]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact setReg_same ..
      have h4off : b4.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)) := by
        dsimp only [b4, b3, b2]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact setReg_same ..
      have h4rep : b4.regs .int [] "queue_repeat" = some (Tile.scalar ((i / 32 : Nat) : Int)) := by
        dsimp only [b4, b3, b2]
        repeat rw [setReg_ne _ _ _ _ _ _ _ _ (by decide)]
        exact setReg_same ..
      simpa [LiveRegs, LiveBase, hp, i] using ⟨⟨h4peer, h4offs, h4inp, h4q⟩, h4i, h4off, h4rep⟩
    · rfl
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
    rcases (by simpa [LiveBase, hhp] using base) with ⟨hoffs, hq⟩
    let b1 := b.setReg "i" .int [] (Tile.scalar (i : Int))
    have hs0 := step_cCode0 i b1 (by simp [b1, BlockState.setReg])
    set b2 := ((((b1.setReg "queue_offset" .int [] (Tile.scalar ((i % 32 : Nat) : Int))).setReg
      "queue_repeat" .int [] (Tile.scalar ((i / 32 : Nat) : Int))).setReg
      "__triton_dist_site9_arg0" .ptr [] (Tile.scalar (("signal" : RegionName), i % 32))).setReg
      "__triton_dist_site9_arg1" .nat [] (Tile.scalar (1 : Nat))).setReg
      "__triton_dist_site9_arg2" .int [] (Tile.scalar ((2 * (i / 32) + 1 : Nat) : Int))
    have hlow9 := lower_cSite9 rd q.1 q.2.val (i % 32) (2 * (i / 32) + 1) (by unfold slots at hi_div; omega) pc b2
      (by simp [b2, BlockState.setReg]) (by simp [b2, BlockState.setReg]) (by simp [b2, BlockState.setReg])
    let added := [Stmt.assign .int [] "i" (.constInt (i : Int))] ++ cCode0
    refine ⟨b2, added, ?_, ?_, ?_, ?_⟩
    · have hnodes : loopNodes q = consNodes g q.1.val := by simp [loopNodes, hhp]
      have hdest : destRank q = q.1 := by simp [destRank, hge]
      have hsplit : consNodes g q.1.val = .code cCode0 :: .site cSite9 :: afterWaitNodes q := by
        simp [afterWaitNodes, hhp, consNodes_eq q.1]
      have hr0 := prefix_run_eq ⟨b1, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ cCode0 b2 cCode0_noAt hs0
      have hbody : visitNodes args (consNodes g q.1.val) ⟨b1, preCode ++ [Stmt.assign .int [] "i" (.constInt (i : Int))]⟩ pc =
          some (Advance.cut ⟨b2, preCode ++ added⟩
            { head := .mk (waitEv rd q j).event none }
            { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q)],
              ctaPhase := phase, waits }) := by
        rw [hsplit]
        dsimp only [b1, i, pc] at hr0 hlow9 ⊢
        rw [visitNodes_code _ _ _ _ _ _ hr0]
        rw [visitNodes_site_emit _ _ _ _ _ _ _ _ hlow9]
        simp [waitEv, hhp, hdest, waitSiteId, waitBindWork, slots, i, added, List.append_assoc]
      rw [visitIterations, hbind]; dsimp only [Option.bind_some, bind]
      rw [hnodes, hbody]
      rfl
    · simp [added, prologueStmt, prologueOp, cCode0_pure]
    · have h2offs : b2.regs .nat [128] "offs" = some lanes := by
        simp [b2, b1, BlockState.setReg, hoffs]
      have h2q : b2.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))) := by
        simp [b2, b1, BlockState.setReg, hq]
      have h2i : b2.regs .int [] "i" = some (Tile.scalar (i : Int)) := by
        simp [b2, b1, BlockState.setReg]
      have h2off : b2.regs .int [] "queue_offset" = some (Tile.scalar ((i % 32 : Nat) : Int)) := by
        simp [b2, BlockState.setReg]
      have h2rep : b2.regs .int [] "queue_repeat" = some (Tile.scalar ((i / 32 : Nat) : Int)) := by
        simp [b2, BlockState.setReg]
      simpa [LiveRegs, LiveBase, hhp, i] using ⟨⟨h2offs, h2q⟩, h2i, h2off, h2rep⟩
    · rfl

-- Helper: trailing `.code []` list in `tailWork q` finishes cleanly with no code
theorem visitWork_tailWork (args : LaunchArgs) (q : CTA g) (p : Prefix) (pc : Cursor) :
    visitWork args (tailWork q) p pc = some ⟨p, none⟩ := by
  unfold tailWork
  split <;> simp [visitWork, visitNodes]

private def topProdPro (g : Cfg) (r : Nat) : List Stmt :=
  match (body g.n r).nodes with | [_, .branch _ (.code pr :: _) _] => pr | _ => []

theorem body_nodes_eq (r : Fin g.n) :
    (body g.n r.val).nodes =
      [.code topCommon,
       .branch "__triton_dist_control_3_condition"
         [.code (topProdPro g r.val), .loop "i" topProdBounds (prodNodes g r.val)]
         [.code topCond,
          .branch "__triton_dist_control_3_1_0_condition"
            [.code topConsPro, .loop "i" topConsBounds (consNodes g r.val)] []]] := by
  rfl'

theorem topProdPro_pure (r : Fin g.n) : (topProdPro g r.val).all prologueStmt = Bool.true := by rfl'

theorem topProdPro_noAt (r : Fin g.n) : noAtomicStmts (topProdPro g r.val) = Bool.true := by rfl'

theorem topProdPro_spec (r : Fin g.n) : topProdPro g r.val = [
    .assign .nat [] "peer_rank" (.mod .nat .nil (.constNat (r.val + 1)) (.constNat g.n)),
    .assign .nat [128] "offs" (.arange 128),
    .assign .int [] "__triton_dist_control_3_0_2_start" (.castNatToInt (.ref .nat [] "pid")),
    .assign .int [] "__triton_dist_control_3_0_2_stop" (.ref .int [] "num_inputs"),
    .assign .nat [] "__triton_dist_control_3_0_2_step" (.constNat 16)
  ] := by rfl'

theorem step_topProdPro (r : Fin g.n) (pid : Nat) (b : BlockState)
    (hpid : b.regs .nat [] "pid" = some (Tile.scalar pid))
    (hnum : b.regs .int [] "num_inputs" = some (Tile.scalar (g.D : Int))) :
    stepStmts (topProdPro g r.val) b = some
      (((((b.setReg "peer_rank" .nat [] (Tile.scalar ((r.val + 1) % g.n))).setReg
        "offs" .nat [128] lanes).setReg
        "__triton_dist_control_3_0_2_start" .int [] (Tile.scalar (pid : Int))).setReg
        "__triton_dist_control_3_0_2_stop" .int [] (Tile.scalar (g.D : Int))).setReg
        "__triton_dist_control_3_0_2_step" .nat [] (Tile.scalar (16 : Nat))) := by
  rw [topProdPro_spec r]
  simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, hpid, hnum, BlockState.setReg,
    Tile.scalar, Tile.bop, IntegralDType.mod, Broadcast.leftIndex, Broadcast.rightIndex]
  rfl

theorem step_topConsPro (c : Fin 4) (b : BlockState)
    (hpid : b.regs .nat [] "pid" = some (Tile.scalar (16 + c.val)))
    (hnum : b.regs .int [] "num_inputs" = some (Tile.scalar (g.D : Int)))
    (hq : b.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat)))) :
    ∃ y, stepStmts topConsPro b = some y ∧
      y.regs .nat [128] "offs" = some lanes ∧
      y.regs .ptr [] "queue_ptr" = some (Tile.scalar (("queue" : RegionName), (0 : Nat))) ∧
      y.regs .int [] "__triton_dist_control_3_1_0_0_2_start" = some (Tile.scalar (c.val : Int)) ∧
      y.regs .int [] "__triton_dist_control_3_1_0_0_2_stop" = some (Tile.scalar (g.D : Int)) ∧
      y.regs .nat [] "__triton_dist_control_3_1_0_0_2_step" = some (Tile.scalar (4 : Nat)) ∧
      y.mem = b.mem := by
  rw [topConsPro_spec]
  have hs : stepStmts [
      .assign .int [] "pid"
        (.intToSigned 32 (.sub .int .nil (.intToSigned 32 (.castNatToInt (.ref .nat [] "pid"))) (.constInt 16))),
      .assign .nat [128] "offs" (.arange 128),
      .assign .int [] "__triton_dist_control_3_1_0_0_2_start" (.ref .int [] "pid"),
      .assign .int [] "__triton_dist_control_3_1_0_0_2_stop" (.ref .int [] "num_inputs"),
      .assign .nat [] "__triton_dist_control_3_1_0_0_2_step" (.constNat 4)
    ] b = some (((((b.setReg "pid" .int [] (Tile.scalar (c.val : Int))).setReg
      "offs" .nat [128] lanes).setReg
      "__triton_dist_control_3_1_0_0_2_start" .int [] (Tile.scalar (c.val : Int))).setReg
      "__triton_dist_control_3_1_0_0_2_stop" .int [] (Tile.scalar (g.D : Int))).setReg
      "__triton_dist_control_3_1_0_0_2_step" .nat [] (Tile.scalar (4 : Nat))) := by
    fin_cases c <;>
      simp [-Tile.scalar_eta, stepStmts, stepStmt, evalOp, hpid, hnum, BlockState.setReg,
        Tile.scalar, Tile.bop, NumericDType.sub, Broadcast.leftIndex, Broadcast.rightIndex] <;>
      rfl
  refine ⟨_, hs, ?_, ?_, ?_, ?_, ?_, rfl⟩
  all_goals simp [BlockState.setReg, hq]

theorem prepare_simp_ready (pc : Cursor) (rd : DL.WaitReading) (q : CTA g) (b : BlockState)
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false) (hsimt : pc.wholeSimt = Bool.false) :
    pc.prepare (launchArgs rd g.n q.1.val q.2.val) b =
      visitWork (launchArgs rd g.n q.1.val q.2.val) pc.work ⟨b, []⟩ { pc with work := [], returned := none } := by
  have hlt : q.1.val < g.n := q.1.isLt
  simp [Cursor.prepare, Cursor.enter, hret, hinv, hsimt, launchArgs, Agent.cta?, Agent.rankOf, hlt, guard]

/-- Seg 1 (Entry): from `(body g.n q.1).start` on any state locally agreeing with `(hostState g)`,
the CTA runs pure prologue code, establishes `LiveRegs q 0`, and parks at `waitEv rd q 0`. -/
theorem entry_prepare (rd : DL.WaitReading) (q : CTA g) (s : DistState)
    (hlocal : DistState.SameLocal (ctaAgent q) (hostState g) s) :
    let args := launchArgs rd g.n q.1.val q.2.val
    ∃ evalState code,
      (body g.n q.1.val).start.prepare args (s.view (ctaAgent q)) =
        some ⟨⟨evalState, code⟩, some ({ head := .mk (waitEv rd q 0).event none }, curWaitReady q 0)⟩ ∧
      code.all prologueStmt = Bool.true ∧
      LiveRegs q 0 evalState ∧ evalState.mem = (s.view (ctaAgent q)).mem := by
  dsimp only
  let a := ctaAgent q
  let args := launchArgs rd g.n q.1.val q.2.val
  let b := s.view a
  have hregs : b.regs = ((hostState g).view a).regs := (congrArg BlockState.regs hlocal).symm
  have hpids0 : b.pids 0 = q.2.val := rfl
  have hnum : b.regs .int [] "num_inputs" = some (Tile.scalar (g.D : Int)) := by
    rw [hregs]; rfl
  have hcm := step_topCommon b q.2.val hpids0
  set b1 := (((b.setReg "input_ptr" .ptr [] (Tile.scalar (("input" : RegionName), (0 : Nat)))).setReg
    "queue_ptr" .ptr [] (Tile.scalar (("queue" : RegionName), (0 : Nat)))).setReg
    "pid" .nat [] (Tile.scalar q.2.val)).setReg
    "__triton_dist_control_3_condition" .bool [] (Tile.scalar (decide (q.2.val < 16)))
  have hws : (body g.n q.1.val).wholeSimt = Bool.false := by rfl'
  have hstart_prep : (body g.n q.1.val).start.prepare args b =
      visitWork args [.code (body g.n q.1.val).nodes] ⟨b, []⟩ { work := [] } := by
    simpa [Body.start, hws] using prepare_simp_ready (body g.n q.1.val).start rd q b rfl rfl hws
  change ∃ evalState code, (body g.n q.1.val).start.prepare args b = _ ∧ _
  rw [hstart_prep, body_nodes_eq q.1]
  by_cases hp : isProd q = Bool.true
  · have hlt : q.2.val < producers := by simpa [isProd] using hp
    have hlt16 : q.2.val < 16 := hlt
    have hpr := step_topProdPro q.1 q.2.val b1 (by simp [b1, BlockState.setReg]) (by simp [b1, BlockState.setReg, hnum])
    set b2 := ((((b1.setReg "peer_rank" .nat [] (Tile.scalar ((q.1.val + 1) % g.n))).setReg
      "offs" .nat [128] lanes).setReg
      "__triton_dist_control_3_0_2_start" .int [] (Tile.scalar (q.2.val : Int))).setReg
      "__triton_dist_control_3_0_2_stop" .int [] (Tile.scalar (g.D : Int))).setReg
      "__triton_dist_control_3_0_2_step" .nat [] (Tile.scalar (16 : Nat))
    have hlb : LiveBase q b2 := by
      simp [LiveBase, hp, b2, b1, BlockState.setReg]
    have hbinds : iterationBindings b2 "i" topProdBounds = some (allBindings q) := by
      simp [-Tile.scalar_eta, iterationBindings, topProdBounds, intReg, natReg, b2, BlockState.setReg,
        Tile.scalar, allBindings, rolePid, strideOf, producers, hlt16]
    obtain ⟨evalState, added, hiter, haddPure, hlive, hmem⟩ :=
      eval_iter_wait rd q (iterCount_pos q) b2 (topCommon ++ topProdPro g q.1.val) hlb 0 [] ((allBindings q).drop 1)
    have hdrop0 := allBindings_drop_lt q (iterCount_pos q)
    rw [List.drop_zero] at hdrop0
    have hnodes : loopNodes q = prodNodes g q.1.val := by simp [loopNodes, hp]
    refine ⟨evalState, (topCommon ++ topProdPro g q.1.val) ++ added, ?_, ?_, hlive, hmem⟩
    · have hrcm := prefix_run_eq ⟨b, []⟩ topCommon b1 topCommon_noAt hcm
      have hrpr := prefix_run_eq ⟨b1, topCommon⟩ (topProdPro g q.1.val) b2 (topProdPro_noAt q.1) hpr
      have hcond : b1.regs .bool [] "__triton_dist_control_3_condition" = some (Tile.scalar Bool.true) := by
        simp [b1, BlockState.setReg, hlt16]
      have hloop : visitNodes args [.loop "i" topProdBounds (prodNodes g q.1.val)]
          ⟨b2, topCommon ++ topProdPro g q.1.val⟩ { work := [] } =
          some (Advance.cut ⟨evalState, (topCommon ++ topProdPro g q.1.val) ++ added⟩
            { head := .mk (waitEv rd q 0).event none }
            { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q),
                       .iterations ((allBindings q).drop 1) (loopNodes q)] ++ [.code []],
              ctaPhase := 0, waits := [] }) := by
        exact visitNodes_loop_nil args "i" topProdBounds (prodNodes g q.1.val)
          ⟨b2, topCommon ++ topProdPro g q.1.val⟩ _ { work := [] } _ _ (allBindings q) hbinds
          (by rw [hdrop0, ← hnodes]; exact hiter)
      have hbr := (visitNodes_code _ _ _ _ _ _ hrpr).trans hloop
      rw [visitWork, visitNodes_code _ _ _ _ _ _ (by simpa using hrcm),
          visitNodes_branch_nil_true _ _ _ _ _ _ _ _ _ hcond hbr]
      simp [curWaitReady, tailWork, hp, List.append_assoc]
    · simp [topCommon_pure, topProdPro_pure q.1, haddPure]
  · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
    have hge : ¬ (q.2.val < producers) := by simpa [isProd] using hhp
    have hge16 : ¬ (q.2.val < 16) := hge
    have hlt20 : q.2.val < 20 := q.2.isLt
    let c : Fin 4 := ⟨q.2.val - 16, by omega⟩
    have hcEq : 16 + c.val = q.2.val := by dsimp [c]; omega
    have hcd : stepStmts topCond b1 = some (b1.setReg "__triton_dist_control_3_1_0_condition" .bool [] (Tile.scalar Bool.true)) := by
      rw [topCond_spec]
      simp [-Tile.scalar_eta, stepStmts, stepStmt, b1, BlockState.setReg,
        Tile.scalar, Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex, hlt20]
    set b1' := b1.setReg "__triton_dist_control_3_1_0_condition" .bool [] (Tile.scalar Bool.true)
    obtain ⟨b2, hcs, hoffs, hq, hstart, hstop, hstep, hb2mem⟩ :=
      step_topConsPro (g := g) c b1' (by simp [b1', b1, BlockState.setReg, hcEq])
        (by simp [b1', b1, BlockState.setReg, hnum]) (by simp [b1', b1, BlockState.setReg])
    have hlb : LiveBase q b2 := by simp [LiveBase, hhp, hoffs, hq]
    have hbinds : iterationBindings b2 "i" topConsBounds = some (allBindings q) := by
      simp [-Tile.scalar_eta, iterationBindings, topConsBounds, intReg, natReg, hstart, hstop, hstep,
        Tile.scalar, allBindings, rolePid, strideOf, producers, consumers, hge16, c]
    obtain ⟨evalState, added, hiter, haddPure, hlive, hmem⟩ :=
      eval_iter_wait rd q (iterCount_pos q) b2 (topCommon ++ topCond ++ topConsPro) hlb 0 [] ((allBindings q).drop 1)
    have hdrop0 := allBindings_drop_lt q (iterCount_pos q)
    rw [List.drop_zero] at hdrop0
    have hnodes : loopNodes q = consNodes g q.1.val := by simp [loopNodes, hhp]
    refine ⟨evalState, (topCommon ++ topCond ++ topConsPro) ++ added, ?_, ?_, hlive, hmem.trans hb2mem⟩
    · have hrcm := prefix_run_eq ⟨b, []⟩ topCommon b1 topCommon_noAt hcm
      have hrcd := prefix_run_eq ⟨b1, topCommon⟩ topCond b1' topCond_noAt hcd
      have hrcs := prefix_run_eq ⟨b1', topCommon ++ topCond⟩ topConsPro b2 topConsPro_noAt hcs
      have hcond1 : b1.regs .bool [] "__triton_dist_control_3_condition" = some (Tile.scalar Bool.false) := by
        simp [b1, BlockState.setReg, hge16]
      have hcond2 : b1'.regs .bool [] "__triton_dist_control_3_1_0_condition" = some (Tile.scalar Bool.true) := by
        simp [b1', BlockState.setReg]
      have hloop : visitNodes args [.loop "i" topConsBounds (consNodes g q.1.val)]
          ⟨b2, topCommon ++ topCond ++ topConsPro⟩ { work := [] } =
          some (Advance.cut ⟨evalState, (topCommon ++ topCond ++ topConsPro) ++ added⟩
            { head := .mk (waitEv rd q 0).event none }
            { work := [.finishWait (waitSiteId q), waitBindWork q, .code (afterWaitNodes q),
                       .iterations ((allBindings q).drop 1) (loopNodes q)] ++ [.code []],
              ctaPhase := 0, waits := [] }) := by
        exact visitNodes_loop_nil args "i" topConsBounds (consNodes g q.1.val)
          ⟨b2, topCommon ++ topCond ++ topConsPro⟩ _ { work := [] } _ _ (allBindings q) hbinds
          (by rw [hdrop0, ← hnodes]; exact hiter)
      have hbr2 := (visitNodes_code _ _ _ _ _ _ hrcs).trans hloop
      rw [visitWork, visitNodes_code _ _ _ _ _ _ (by simpa using hrcm),
          visitNodes_branch_nil_false _ _ _ _ _ _ _ _ _ hcond1
            ((visitNodes_code _ _ _ _ _ _ hrcd).trans
              (visitNodes_branch_nil_true _ _ _ _ _ _ _ _ _ hcond2 hbr2))]
      simp [curWaitReady, tailWork, hhp, List.append_assoc]
    · simp [topCommon_pure, topCond_pure, topConsPro_pure, haddPure]

#axiomsClean prodNodes_eq
#print_trust_assumptions prodNodes_eq
#axiomsClean consNodes_eq
#print_trust_assumptions consNodes_eq
#axiomsClean step_pCode0
#print_trust_assumptions step_pCode0
#axiomsClean eval_iter_wait
#print_trust_assumptions eval_iter_wait
#axiomsClean visitWork_tailWork
#print_trust_assumptions visitWork_tailWork
#axiomsClean body_nodes_eq
#print_trust_assumptions body_nodes_eq
#axiomsClean topProdPro_pure
#print_trust_assumptions topProdPro_pure
#axiomsClean topProdPro_noAt
#print_trust_assumptions topProdPro_noAt
#axiomsClean topProdPro_spec
#print_trust_assumptions topProdPro_spec
#axiomsClean step_topProdPro
#print_trust_assumptions step_topProdPro
#axiomsClean step_topConsPro
#print_trust_assumptions step_topConsPro
#axiomsClean prepare_simp_ready
#print_trust_assumptions prepare_simp_ready
#axiomsClean entry_prepare
#print_trust_assumptions entry_prepare

end VeriTile.Bench.T01.Symbolic
