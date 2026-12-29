import bench.tilelang.deepep_v1.GeneratedK22ParamRank
import bench.tilelang.deepep_v1.GeneratedK22DrfClosed

/-!
# K22 symbolic rank-CTA count premises and local simulation (#2597)

Unsigned. These results run one rank with every CTA of its own grid.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout (K22BarrierCfg LayoutParams K22PC)
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer

variable {L : LayoutParams} {rank : Rank}

/-- The rank clear barrier count invariant uses each thread's actual
start frame and its own CTA's bounds, including a short final block. -/
theorem k22P_hP (h : K22PShape L) (hr : rank < L.numRanks) :
    ∀ bx, L.smBegin ≤ bx → ∀ b : ScaleArgs, k22PFull L rank b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f, K22Count2Prem (k22PMem L L.numRanks rank) k22WCfg (k22PVals L) L rank bx b t f ∧
          ∀ m ∈ k22HeadTNames, f.names.lookup m = none := by
  intro bx hsm b hb g t hagt
  obtain ⟨bx', tx, -, hbl, htx, hx, rfl⟩ := k22PThreads_some hb
  rw [hx] at hagt
  simp only [Layout.layoutCta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true,
    true_and] at hagt
  obtain ⟨rfl, rfl, rfl⟩ := hagt
  let a := k22PArgs L L.numRanks rank bx' tx
  have htxq : evalQueryNat a `T.get_thread_binding none = .ok tx :=
    evalQueryNat_tx a rfl rfl htx
  have hnr : L.numRanks < int32Limit := by have := h.hnr; unfold int32Limit; omega
  obtain ⟨f, hf⟩ := k22P_frame_ok hr hnr h.hg hbl htx (σ := k22PMem L L.numRanks rank) rfl
  obtain ⟨hn, hxf⟩ := k22P_frame hf
  obtain ⟨hstR, hstE, hst, hsb, hse, hstb, hste⟩ := k22StorageP18_of k22EscapeLabels_holds a
  have hTr : K22TensorsRead L rank a := by
    intro n hn r hm
    simp [a, k22PArgs, k22PTens] at hm
    rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact fun q hq => .inr (.inr ⟨hq.1, hq.2⟩)
    all_goals simp [k22SegReadNames] at hn
  have hTs : K22TensorsScoped a := by
    intro n r hm
    simp [a, k22PArgs, k22PTens] at hm
    rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      exact ViewName.visible_global _ _ _ _
  refine ⟨rfl, by rw [ScaleArgs.worker_agent, hx], f, ?_, ?_⟩
  · obtain ⟨m, nm, fx, fl⟩ := f
    simp only at hn hxf
    subst hn hxf
    exact
      { hc := k22WCfg_loweredAllocs, htxq := htxq, hf0 := by rw [k22PDims_eq _ _ h.hT]; exact hf,
        htx := htx, hctx := rfl, hk := ⟨rfl, rfl, rfl⟩,
        htid := by simp [ScaleArgs.worker, Worker.tid, k22PArgs, ScaleArgs.linearThreadIdx],
        hcta := rfl, hstR := hstR, hstE := hstE, hst := hst, hsb := hsb, hse := hse,
        hstb := hstb, hste := hste,
        hf := by
          refine ⟨?_, ?_, rfl, rfl⟩ <;> simp +decide [k22PTens, k22PCaps],
        hph := rfl, hbx := rfl, heps := rfl, hne := rfl, hrps := rfl,
        hnr := rfl, htok := ⟨_, rfl, rfl, rfl⟩, hnt := rfl, hth' := rfl,
        hfi := rfl, hfj := rfl, hfree := by
          intro n hm
          simp [k22TokNames, rankHeadScalars] at hm
          rcases hm with rfl | rfl | rfl | rfl | rfl <;> rfl,
        h4 := h.h4, h8 := h.h8, hsm := hsm,
        hlt := L.rankBegin_lt_numRanks hsm hbl,
        hb := h.hb hbl, hner := h.hner, hnrr := hnr,
        hrb8 := by have := (h.hLb _ hsm hbl).1; omega,
        hTr := hTr, hTs := hTs }
  · rw [hn]
    intro n hm
    simp [k22HeadTNames] at hm
    rcases hm with rfl | rfl | rfl | rfl | rfl <;> rfl

theorem k22P_hros (h : K22PShape L) (hr : rank < L.numRanks) (env : Dist.Launch Unit) :
    ∀ bx, L.smBegin ≤ bx → ∃ members : List Agent,
      (k22WEnvR env).roster (k22Phase (Layout.layoutCta rank bx)) = some members ∧
      members.length = 256 ∧ members.Nodup ∧
      (∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t) ∧
      ∀ x : ScaleArgs, k22PFull L rank x.threadAgent = some x → ∀ g t,
        x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members :=
  genK22C_hros_ofP (k22WEnvR_roster_hinit env (k22PMem L L.numRanks rank) (k22PFull L rank)
      (k22PVals L) k22WCfg k22WClear L rank).1 (k22P_hP h hr)

theorem k22P_expRoster (L : LayoutParams) (rank : Rank) (env : Dist.Launch Unit) :
    K22ExpRoster (k22WEnvR env) (k22PFull L rank) L rank := by
  intro bx _
  refine ⟨rfl, k22RosterOf (Layout.layoutCta rank bx), rfl, by simp [k22RosterOf],
    List.nodup_range.map fun t t' h => by injection h, ?_, ?_⟩
  · intro a ha
    obtain ⟨t, -, rfl⟩ := List.mem_map.mp ha
    exact ⟨_, _, rfl⟩
  · intro x hx g t hagt
    obtain ⟨bx', tx', -, -, htx, hx', -⟩ := k22PThreads_some hx
    rw [hagt]
    rw [hagt] at hx'
    simp only [Agent.thread.injEq] at hx'
    obtain ⟨-, rfl, rfl⟩ := hx'
    exact List.mem_map.mpr ⟨_, List.mem_range.mpr htx, rfl⟩

theorem k22P_rankPairPrems (h : K22PShape L) (hr : rank < L.numRanks) (env : Dist.Launch Unit) :
    K22RankPairPrems (k22WEnvR env) (k22PMem L L.numRanks rank) (k22PFull L rank)
      (k22PVals L) k22WCfg k22WClear L rank := by
  intro bx hsm tx hst
  have hT : k22PFull L rank (.thread (Layout.layoutCta rank bx) (tx / 32) tx) ≠ none := fun hn => by
    rw [genLaunchC_start_none _ _ _ _ _ _ hn] at hst
    cases hst
  obtain ⟨b, hb⟩ := Option.ne_none_iff_exists'.1 hT
  obtain ⟨bx', tx', -, hbl, htx, hx, rfl⟩ := k22PThreads_some hb
  simp only [Layout.layoutCta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true,
    true_and] at hx
  obtain ⟨rfl, -, rfl⟩ := hx
  refine ⟨h.hLb _ hsm hbl, rfl, k22P_hros h hr env bx hsm, ?_⟩
  have hth := k22PThreads_self (world := L.numRanks) (rank := rank)
    (S := fun _ => Bool.true) rfl hbl htx
  obtain ⟨-, hwag, f0, P, hfree0⟩ := k22P_hP h hr bx hsm _ hth (tx / 32) tx
    (k22PArgs_agent _ _ _ _ _)
  have hf1 := P.hf0
  rw [k22PDims_eq _ _ h.hT] at hf1
  obtain ⟨hn, -⟩ := k22P_frame hf1
  refine ⟨_, f0, tx / 32, hth, k22PArgs_agent _ _ _ _ _, hwag, ?_, P, hfree0, rfl,
    k22Label_ne (by decide) _, ?_⟩
  · simp [ScaleArgs.worker, k22PArgs, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, warpSize]
  · rw [hn]
    exact ⟨_, rfl, rfl, rfl⟩

/-- Discharge the four remaining local-step premises using the actual
CTA roster. The rank count, launch dimensions and expert-count bound
enter through the source layout. The cell bound covers top-k values. -/
theorem k22P_localStep_pairs (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState) {u0 : Config K22PC} :
    LocalStepR (k22PLaunch L rank (k22WEnvR env)) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim k22WCfg k22WClear L rank) (K22Occ L rank)
      (k22PInitial L rank (k22WEnvR env)) u0 ∧
    K22ExpPairPrems (k22WEnvR env) (k22PMem L L.numRanks rank) (k22PFull L rank)
      (k22PVals L) k22WCfg k22WClear L rank initH u0 := by
  have hw : L.numRanks < int32Limit := by have := h.hnr; unfold int32Limit; omega
  let σ := k22PMem L L.numRanks rank
  have hscSW := genK22C_hscSW Nested.dl135StepScoped (k22WEnvR env) σ (k22PFull L rank)
    (k22PVals L) k22WCfg k22WClear (k22PThreads_wf _ _ _ _) (fun a _ => k22Worker_allocsScoped a)
  obtain ⟨hstartE, hstartR⟩ := k22P_startTables hr hw h.hg h.hT h.h4 h.hsm8 h.h8 h.hn
    (by have := h.hnr; omega) (fun _ => Bool.true) (k22WEnvR env) (σ := σ) rfl σ k22WCfg k22WClear
  have hctx : ∀ a : ScaleArgs, k22PFull L rank a.threadAgent = some a →
      a.worker.allocs = k22Allocs := by
    intro a ha
    obtain ⟨_, _, -, -, -, rfl⟩ := k22PThreads_eq ha
    rfl
  have hsc00 := scopedCursorsW_initial (k22P_scoped_init hr hw h.hg h.hT (fun _ => Bool.true)
    (k22WEnvR env) (σ := σ) rfl σ k22WCfg k22WClear)
  have hinit := (k22WEnvR_roster_hinit env σ (k22PFull L rank) (k22PVals L) k22WCfg k22WClear L rank).2
  constructor
  · exact @genK22C_localStepR_initCasesRBWB (k22WEnvR env) σ (k22PFull L rank) (k22PVals L)
      k22WCfg k22WClear ⟨rfl⟩ rfl rfl L rank initH u0 h.h256 h.h8 h.h4 h.hTK h.hREb h.hB h.hSM
      hinit (k22ThrInv_initial _ _ _ _ _ _ _) hstartE (fun a b => k22P_pinArgs h.hT h.h4 h.hsm8 hw a b)
      hstartR hctx (fun a _ => k22Worker_allocsScoped a) k22P_hmatch hscSW _
      (k22PThreads_lowered L L.numRanks rank _ k22WCfg h.hn).2 hsc00
      (fun _ a _ => k22P_hviews h.hT a) (k22PMem_topk hrng) (k22P_topkNames h.hT)
      (k22P_hros h hr env) (genK22C_hinitK_of_hinit hinit) (k22P_hP h hr)
      (k22P_hall _ _ _) h.hLb
  · exact @genK22C_expPairPrems_ofBW (k22WEnvR env) σ (k22PFull L rank) (k22PVals L)
      k22WCfg k22WClear ⟨rfl⟩ rfl rfl L rank initH u0 h.h256 h.h8 h.h4 h.hTK h.hREb h.hB h.hSM
      (k22ThrInv_initial _ _ _ _ _ _ _) hstartE hstartR hctx (fun a _ => k22Worker_allocsScoped a)
      hscSW hsc00 (fun _ a _ => k22P_hviews h.hT a) (k22PMem_topk hrng) (k22P_topkNames h.hT)
      (k22P_hros h hr env) (genK22C_hinitK_of_hinit hinit) (k22P_hP h hr)
      (k22P_hall _ _ _) h.hLb (k22P_expRoster _ _ _)


/-- Every generated prefix simulates a hand prefix. This statement does
not identify the two final memories. -/
theorem k22P_run (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState) {sched : Schedule}
    {s : Config (Except String Cursor)}
    (hrun : Run (k22PLaunch L rank (k22WEnvR env))
      (k22PInitial L rank (k22WEnvR env)) sched s) :
    s.pending = [] ∧
    ∃ cs u, Run (Layout.k22Launch L rank {}) ((Layout.k22Launch L rank {}).initial initH) cs u ∧
      K22SimRel k22WCfg k22WClear L rank initH s u ∧
      K22Reach (k22WEnvR env) (k22PMem L L.numRanks rank) (k22PFull L rank) (k22PVals L)
        k22WCfg k22WClear L rank initH (k22PInitial L rank (k22WEnvR env))
        ((Layout.k22Launch L rank {}).initial initH) s u := by
  have hw : L.numRanks < int32Limit := by have := h.hnr; unfold int32Limit; omega
  have hR0 := k22P_simRel_init hr hw h.hg h.hT h.h256 (k22WEnvR env)
    (σ := k22PMem L L.numRanks rank) rfl k22WCfg k22WClear initH (k22PMem L L.numRanks rank)
  obtain ⟨cs, u, hru, hR, hreach⟩ := genK22C_sim_run_fwdR _ _ _ _ _ _ _ initH
    (k22P_localStep_pairs h hr hrng env initH (u0 := (Layout.k22Launch L rank {}).initial initH)).1 hR0 hrun
  exact ⟨hR.pendG, cs, u, hru, hR, hreach⟩

/-- A nonempty generated prefix for every admitted layout with an expert.
The initial agent is the first expert CTA's first thread. -/
theorem k22P_start_step (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (hen : 0 < L.numExperts) (env : Dist.Launch Unit) :
    ∃ s', step (k22PLaunch L rank (k22WEnvR env)) (k22PInitial L rank (k22WEnvR env))
      (.agent (.thread (Layout.layoutCta rank 0) (0 / 32) 0)) s' ∧ s'.history ≠ [] := by
  change ∃ s', step (genLaunchC (k22WEnvR env) (k22PMem L L.numRanks rank) (k22PFull L rank)
    (k22PVals L) k22WCfg k22WClear) _ _ s' ∧ s'.history ≠ []
  let σ := k22PMem L L.numRanks rank
  have hw : L.numRanks < int32Limit := by have := h.hnr; unfold int32Limit; omega
  obtain ⟨hstartE, hstartR⟩ := k22P_startTables hr hw h.hg h.hT h.h4 h.hsm8 h.h8 h.hn
    (by have := h.hnr; omega) (fun _ => Bool.true) (k22WEnvR env) (σ := σ) rfl σ k22WCfg k22WClear
  have hh : RankClearBarrier k22WClear := ⟨rfl⟩
  have hsm : 0 < L.smBegin := by rw [LayoutParams.smBegin, h.h4]; omega
  have hs0 := k22ThrInv_initial (k22WEnvR env) σ (k22PFull L rank) (k22PVals L) k22WCfg k22WClear σ
  have hreach := k22P_reach_initial h hr (k22WEnvR env) σ
  have htkN := @genK22C_htkN_ofArgs (k22WEnvR env) σ (k22PFull L rank) (k22PVals L) k22WCfg
    k22WClear hh rfl L rank σ _ ((Layout.k22Launch L rank {}).initial σ)
    hs0 hstartE hstartR (k22P_topkNames h.hT)
  have hthF : k22PFull L rank (k22PArgs L L.numRanks rank 0 0).threadAgent =
      some (k22PArgs L L.numRanks rank 0 0) :=
    k22PThreads_self rfl (lt_trans hsm h.hSM) (by decide)
  have hagt := k22PArgs_agent L L.numRanks rank 0 0
  obtain ⟨f0, hp0, σ0, args, ne, hf0, hbs, hfc, hlc, -, hctx, hcta, -, hf, hph, hbx, hne,
    hdims, hfi, hfj, -, hb31, hner, hexp⟩ := hstartE hsm hthF hagt
  have hpc : ((genLaunchC (k22WEnvR env) (k22PMem L L.numRanks rank) (k22PFull L rank) (k22PVals L) k22WCfg
      k22WClear).initial (k22PMem L L.numRanks rank)).pc (.thread (Layout.layoutCta rank 0) (0 / 32) 0) =
      some (.ready (.ok (Cursor.start f0 (k22LowBody k22WCfg k22WClear 0) []))) := by
    rw [← hagt]; exact hp0
  have htopk : K22TopkInput L rank
      ((Cursor.start f0 (k22LowBody k22WCfg k22WClear 0) []).frame (k22PMem L L.numRanks rank)) :=
    K22TopkInput.of_parts (htkN hreach hpc) (k22PMem_topk hrng)
  have hlcA := hlc _ _ hthF
  have hk : K22Consts (k22PArgs L L.numRanks rank 0 0).consts := k22Consts_of_captures k22WCfg args hlcA
  have hag : (k22PArgs L L.numRanks rank 0 0).worker.agent =
      .thread (k22PArgs L L.numRanks rank 0 0).worker.cta (0 / 32) 0 := by
    rw [ScaleArgs.worker_agent, hagt, hcta]
  have hag' : (k22PArgs L L.numRanks rank 0 0).worker.agent = .thread (Layout.layoutCta rank 0) (0 / 32) 0 := by
    rw [ScaleArgs.worker_agent, hagt]
  obtain ⟨heps, -, hne', -, -⟩ := k22Frame_of_captures_dyn hf0 hbs hfc hk
  obtain ⟨g1, h1, g2, h2, -⟩ := genK22C_expertBarrier_curSim_frame k22WCfg k22WClear hh rfl rfl
    L rank 0 0 (0 / 32) (k22PArgs L L.numRanks rank 0 0) (k22PArgs L L.numRanks rank 0 0).signalRegion σ0 (k22PMem L L.numRanks rank) hf0
    hbs hfc hlcA hcta hag' (by decide) hctx (k22Worker_tid _) hf hph hbx hne hdims hfi hfj htopk
    h.h256 h.hB hb31 hner hexp (k22LowBody k22WCfg k22WClear 0)
  obtain ⟨g1', h1', hb1, he1, hth1, hph1, -⟩ := genK22_lowHead8_ok k22WCfg k22WClear
    (by decide : 0 < 256) (k22PArgs L L.numRanks rank 0 0).worker hctx (by rw [k22Worker_consts]; exact hk) hag
    (k22Worker_tid _) (k22Worker_storage_ne _)
    ((Cursor.start f0 (k22LowBody k22WCfg k22WClear 0) []).frame (k22PMem L L.numRanks rank)) hf hbx heps (hne' hne) ⟨by omega, hb31⟩ hner
  cases h1.symm.trans h1'
  have hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true) := by
    rw [eval_expertGuard hb1 he1, decide_eq_true (lt_min (by omega) hexp)]
  obtain ⟨hn2, -, -⟩ := dl95C_take1_fields k22WCfg k22WClear (k22PArgs L L.numRanks rank 0 0).worker _ h2
  have hthr : SyncCut.threadsOf g2.names = .ok 256 := by rw [hn2]; exact hth1
  have hk0 : SyncCut.phaseOf g2.names = .ok 0 := by
    rw [hn2, hph1]
    show SyncCut.phaseOf f0.names = _
    simp [SyncCut.phaseOf, hph]
  have hw := genK22C_expertBarrier_walkRun k22WCfg k22WClear hh rfl rfl (k22PArgs L L.numRanks rank 0 0).worker
    (k22PArgs L L.numRanks rank 0 0).signalRegion (Cursor.start f0 (k22LowBody k22WCfg k22WClear 0) []) rfl rfl rfl
    rfl hag' (k22PMem L L.numRanks rank) h1 hg1 h2 hthr hk0
  have hseg := (genLaunchC_program_nested (env := k22WEnvR env) (σ := k22PMem L L.numRanks rank)
    (vals := (k22PVals L)) (cfg := k22WCfg) (clearCfg := k22WClear) hthF
    (p := Cursor.start f0 (k22LowBody k22WCfg k22WClear 0) [])
    (.inl (k22LowBody_noLoopHide k22WCfg k22WClear 0))).1
  rw [hagt] at hseg
  have hfr := k22P_frame (by rw [k22PDims_eq _ _ h.hT] at hf0; exact hf0)
  have hhome : Expr.Home (genLaunchC (k22WEnvR env) (k22PMem L L.numRanks rank) (k22PFull L rank) (k22PVals L) k22WCfg
      k22WClear).symm (k22PArgs L L.numRanks rank 0 0).worker.agent
      (Cursor.start f0 (k22LowBody k22WCfg k22WClear 0) []).names := by
    change Expr.Home _ _ f0.names
    rw [hfr.1, hag']
    intro n r hm
    simp [k22PTens, k22PCaps] at hm
    rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      exact ⟨trivial, .inl rfl⟩
  refine ⟨_, .segment (mem := g2.memory) hpc rfl ?_ ?_ ?_, by simp⟩
  · rw [hseg]; exact hag'
  · intro q hq
    refine ⟨?_, ?_⟩
    · rw [← hagt, genLaunchC_program hthF] at hq
      rw [← hag']
      exact Unroll.program_segment_home
        (threadLibraryAt_contractsHome _ _ _ _ _ _) (k22Worker_allocsScoped _) _ _ hhome _ q hq
    · rintro ⟨t, ht, -⟩
      simp [Transfer.pending, Machine.trace, Launch.initial] at ht
  · rw [hseg]
    simp only [Nested.program, Fx.segment, Walk.fx]
    change (Prod.fst <$> (Nested.walk (k22PArgs L L.numRanks rank 0 0).worker (k22PArgs L L.numRanks rank 0 0).signalRegion
      (Cursor.start f0 (k22LowBody k22WCfg k22WClear 0) []) _).run
        ((Cursor.start f0 (k22LowBody k22WCfg k22WClear 0) []).frame (k22PMem L L.numRanks rank))).toOption.map
      (·.memory) = _
    rw [hw]
    rfl

/-- The partial-block fixture on the last executing rank has a generated
step and a corresponding hand prefix. No reflective wait or final-state
claim is used to establish nonemptiness. -/
theorem k22P_tail_run :
    let env := k22WEnvR (Protocol.Examples.exampleEnv Protocol.Examples.writes)
    let sched := [Choice.agent (.thread (Layout.layoutCta 10 0) (0 / 32) 0)]
    let σ := k22PMem k22PTail k22PTail.numRanks 10
    ∃ s cs u, Run (k22PLaunch k22PTail 10 env) (k22PInitial k22PTail 10 env) sched s ∧
      s.history ≠ [] ∧
      Run (Layout.k22Launch k22PTail 10 {}) ((Layout.k22Launch k22PTail 10 {}).initial σ) cs u ∧
      K22SimRel k22WCfg k22WClear k22PTail 10 σ s u := by
  let env := Protocol.Examples.exampleEnv Protocol.Examples.writes
  have hr : 10 < k22PTail.numRanks := by decide
  have hrng : ∀ t j, -2^31 ≤ k22PTail.topkIdx t j ∧ k22PTail.topkIdx t j < 2^31 := by
    intro t j
    simp only [k22PTail]
    omega
  obtain ⟨s, hs, hn⟩ := k22P_start_step k22PTail_shape hr hrng (by decide) env
  obtain ⟨-, cs, u, hu, hr', -⟩ := k22P_run k22PTail_shape hr hrng env
    (k22PMem k22PTail k22PTail.numRanks 10) (.cons hs (.nil _))
  exact ⟨s, cs, u, .cons hs (.nil _), hn, hu, hr'⟩

#axiomsClean k22P_hP
#axiomsClean k22P_rankPairPrems
#axiomsClean k22P_localStep_pairs
#axiomsClean k22P_run
#axiomsClean k22P_start_step
#axiomsClean k22P_tail_run

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
