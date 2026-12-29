import bench.tilelang.deepep_v1.GeneratedK22ParamRankTransfer

/-!
# K22 symbolic conflict-pair witness through the expert barrier (#2597)

Unsigned. For a selected executing rank with at least one expert, the
schedule runs all 256 threads in expert CTA zero up to their arrivals,
then thread zero through its return and reduction. Column zero exists even
when this is a partial expert block. Only in-range columns are tracked.
This generalizes the fixed-size construction of GeneratedK22Drf §§69–71.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankPair

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout (LayoutParams K22BarrierCfg)
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankTransfer

structure Input where
  L : LayoutParams
  rank : Rank
  shape : K22PShape L
  hr : rank < L.numRanks
  hen : 0 < L.numExperts

namespace Input

theorem hw (tk : Input) : tk.L.numRanks < int32Limit := by
  have := tk.shape.hnr
  unfold int32Limit
  omega

theorem hsm (tk : Input) : 0 < tk.L.smBegin := by
  have := tk.hen
  rw [LayoutParams.smBegin, tk.shape.h4]
  omega

theorem hb (tk : Input) : 0 < tk.L.numSMs := lt_trans tk.hsm tk.shape.hSM

theorem hc (tk : Input) : 0 < tk.L.expertCount 0 := by
  simp [LayoutParams.expertCount, LayoutParams.expertBegin, LayoutParams.expertEnd,
    tk.shape.h4, tk.hen]

theorem hc4 (tk : Input) : tk.L.expertCount 0 ≤ 4 :=
  tk.shape.h4 ▸ tk.L.expertCount_le_expertsPerSM 0

abbrev args (tk : Input) := k22PArgs tk.L tk.L.numRanks tk.rank 0
abbrev mem (tk : Input) := k22PMem tk.L tk.L.numRanks tk.rank
abbrev T (tk : Input) (t : Nat) := Agent.thread (Layout.layoutCta tk.rank 0) (t / 32) t
abbrev Q (tk : Input) (t e : Nat) := φSh 4 (Layout.shExpertAddr tk.rank 0 t e)
abbrev arr (tk : Input) (t : Nat) : Emission :=
  ⟨tk.T t, SyncCut.half (Layout.layoutCta tk.rank 0) 256 0, .noValue⟩
abbrev ret (tk : Input) (t : Nat) : Emission :=
  ⟨tk.T t, SyncCut.half (Layout.layoutCta tk.rank 0) 256 1, .noValue⟩
abbrev out (tk : Input) : Expr.Region :=
  ⟨⟨.global tk.rank, "num_tokens_per_expert", 0⟩, Expr.denseAxes [tk.L.numExperts], .int, Bool.false⟩
def sched (tk : Input) (k : Nat) : Schedule :=
  (List.range k).flatMap fun t => [.agent (tk.T t), .agent (tk.T t)]

end Input

noncomputable abbrev runLaunch (tk : Input) (env : Dist.Launch Unit) :=
  genLaunchC (k22WEnvR env) tk.mem (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear

/-- The two local range cells, read in any frame preserving their bindings. -/
def Values (tk : Input) (tx : Nat) (σ : DistState) (bv ev : Int) : Prop :=
  ∀ F : Expr.Frame, (∀ q, q.space = .local (Layout.layoutCta tk.rank 0) tx → F.memory.cell q = σ.cell q) →
    (F.names.lookup `expert_begin_idx =
        some (.region (k22LocalVar (Layout.layoutCta tk.rank 0) tx `expert_begin_idx)) →
      Expr.eval F (sc `expert_begin_idx) = .ok (.integer bv)) ∧
    (F.names.lookup `expert_end_idx =
        some (.region (k22LocalVar (Layout.layoutCta tk.rank 0) tx `expert_end_idx)) →
      Expr.eval F (sc `expert_end_idx) = .ok (.integer ev))

def Names (tk : Input) (env0 : Dist.Launch Unit) (tx : Nat)
    (ns : List (Name × Expr.Scalar)) : Prop :=
  Expr.Home (runLaunch tk env0).symm (tk.T tx) ns ∧
    ns.lookup `num_tokens_per_expert = some (.region tk.out)

theorem Names.cons_phase {tk : Input} {env0 : Dist.Launch Unit} {tx : Nat}
    {ns : List (Name × Expr.Scalar)} (h : Names tk env0 tx ns) (v : Int) :
    Names tk env0 tx ((SyncCut.phaseName, .integer v) :: ns) := by
  refine ⟨fun n r hm => ?_, by rw [lookup_cons_ne (by decide)]; exact h.2⟩
  rcases List.mem_cons.1 hm with h' | h'
  · simp at h'
  · exact h.1 n r h'

/-- One generated expert start, through the local count writes and up to
its first arrival. The write frame also covers the clear of padding cells. -/
theorem startStep (tk : Input) (env0 : Dist.Launch Unit) {tx : Nat} (htx : tx < 256)
    {s : Config (Except String Cursor)}
    (hpc : s.pc (tk.T tx) = ((runLaunch tk env0).initial tk.mem).pc (tk.T tx))
    (htk : K22TopkCells tk.L tk.rank s.mem) (hfl : ∀ p, ¬ InFlight s.trace p) :
    ∃ s' k1, step (runLaunch tk env0) s (.agent (tk.T tx)) s' ∧
      (∃ R W, s'.history = s.history ++ [.segment (tk.T tx) R W] ∧
        (∀ q, q ∉ W → s'.mem.cell q = s.mem.cell q) ∧
        (∀ q ∈ W, q ∈ localCells ∨ ∃ e < 4, q = tk.Q tx e) ∧
        ∀ q ∈ W, AccessibleAt (runLaunch tk env0).symm (tk.T tx) q) ∧
      s'.pending = s.pending ∧
      s'.pc = Function.update s.pc (tk.T tx) (some (.waiting (tk.arr tx) [] k1)) ∧
      (∀ col < tk.L.expertCount 0, s'.mem.cell (tk.Q tx col) =
        .of .int (tk.L.threadExpertCount 0 tx col)) ∧
      (∀ vs, ∃ p1, k1 vs = .ok p1) ∧
      (∀ vs p1, k1 vs = .ok p1 →
        K22MidPin k22WCfg k22WClear tk.L (Layout.layoutCta tk.rank 0) 0 tx p1 ∧ p1.code = [] ∧
          p1.pending = none ∧ p1.terminal = none ∧ SyncCut.threadsOf p1.names = .ok 256 ∧
          SyncCut.phaseOf p1.names = .ok 1 ∧ Names tk env0 tx p1.names) ∧
      Values tk tx s'.mem 0 (min 4 (tk.L.numExperts : Int)) := by
  have hh : RankClearBarrier k22WClear := ⟨rfl⟩
  have h256 := tk.shape.h256
  have hB := tk.shape.hB
  obtain ⟨hstartE, -⟩ := k22P_startTables tk.hr tk.hw tk.shape.hg tk.shape.hT tk.shape.h4
    tk.shape.hsm8 tk.shape.h8 tk.shape.hn (by have := tk.shape.hnr; omega)
    (fun _ => Bool.true) (k22WEnvR env0) (σ := tk.mem) rfl tk.mem k22WCfg k22WClear
  have hthF : (k22PFull tk.L tk.rank) (tk.args tx).threadAgent = some (tk.args tx) :=
    k22PThreads_self rfl tk.hb htx
  have hagt : (tk.args tx).threadAgent = .thread (Layout.layoutCta tk.rank 0) (tx / 32) tx :=
    k22PArgs_agent _ _ _ 0 tx
  have hsm := tk.hsm
  obtain ⟨f0, hp0, σ0, args, ne, hf0, hbs, hfc, hlc, hfree, hctx, hcta, hstE, hf, hph, hbx, hne,
    hdims, hfi, hfj, hNE, hb31, hner, hexp⟩ := hstartE hsm hthF hagt
  have hpcS : s.pc (.thread (Layout.layoutCta tk.rank 0) (tx / 32) tx) =
      some (.ready (.ok (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []))) := by
    rw [hpc, show tk.T tx = (tk.args tx).threadAgent from hagt.symm]; exact hp0
  have htopk : K22TopkInput tk.L tk.rank
      ((Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem) :=
    K22TopkInput.of_parts (k22P_topkNames tk.shape.hT hthF hf0 : K22TopkNames tk.L tk.rank f0) htk
  have hlcA := hlc _ _ hthF
  have hk : K22Consts (tk.args tx).consts := k22Consts_of_captures k22WCfg args hlcA
  have hag : (tk.args tx).worker.agent =
      .thread (tk.args tx).worker.cta (tx / 32) tx := by
    rw [ScaleArgs.worker_agent, hagt, hcta]
  have hag' : (tk.args tx).worker.agent = .thread (Layout.layoutCta tk.rank 0) (tx / 32) tx := by
    rw [ScaleArgs.worker_agent, hagt]
  obtain ⟨heps, -, hne', -, hth'⟩ := k22Frame_of_captures_dyn hf0 hbs hfc hk
  have hnt := k22Dyn_num_tokens hf0 hbs hlcA hdims
  obtain ⟨g1, h1, g2, h2, k1, hnext, -, hcont⟩ := genK22C_expertBarrier_curSim_frame k22WCfg k22WClear hh
    rfl rfl tk.L tk.rank 0 tx (tx / 32) (tk.args tx) (tk.args tx).signalRegion σ0 s.mem hf0
    hbs hfc hlcA hcta hag' htx hctx (k22Worker_tid _) hf hph hbx hne hdims hfi hfj htopk
    h256 hB hb31 hner hexp (k22LowBody k22WCfg k22WClear tx)
  obtain ⟨g1', h1', hb1, he1, hth1, hph1, hl1, hfx1, htx1, hsh1, hlb1, hle1, -, hm1⟩ :=
    genK22_lowHead8_ok k22WCfg k22WClear
    htx (tk.args tx).worker hctx (by rw [k22Worker_consts]; exact hk) hag
    (k22Worker_tid _) (k22Worker_storage_ne _)
    ((Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem) hf hbx heps (hne' hne)
      ⟨by omega, hb31⟩ hner
  cases h1.symm.trans h1'
  have hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true) := by
    rw [eval_expertGuard hb1 he1, decide_eq_true (lt_min (by omega) hexp)]
  obtain ⟨hn2, -, -⟩ := dl95C_take1_fields k22WCfg k22WClear (tk.args tx).worker _ h2
  have hthr : SyncCut.threadsOf g2.names = .ok 256 := by rw [hn2]; exact hth1
  have hk0 : SyncCut.phaseOf g2.names = .ok 0 := by
    rw [hn2, hph1]
    show SyncCut.phaseOf f0.names = _
    simp [SyncCut.phaseOf, hph]
  have hw := genK22C_expertBarrier_walkRun k22WCfg k22WClear hh rfl rfl (tk.args tx).worker
    (tk.args tx).signalRegion (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []) rfl rfl rfl
    rfl hag' s.mem h1 hg1 h2 hthr hk0
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := k22WEnvR env0) (σ := tk.mem)
    (vals := k22PVals tk.L) (cfg := k22WCfg) (clearCfg := k22WClear) hthF
    (p := Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) [])
    (.inl (k22LowBody_noLoopHide k22WCfg k22WClear tx))
  rw [hagt] at hseg hnx
  have hfr := k22P_frame (L := tk.L) (world := tk.L.numRanks) (rank := tk.rank) (bx := 0) (tx := tx)
    (σ := σ0) (f := f0) (by rw [k22PDims_eq _ _ tk.shape.hT] at hf0; exact hf0)
  have hhome : Expr.Home (runLaunch tk env0).symm (tk.args tx).worker.agent
      (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).names := by
    intro n r hm
    change (n, Expr.Scalar.region r) ∈ f0.names at hm
    rw [hfr.1] at hm
    simp [k22PTens, k22PCaps] at hm
    rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      exact ⟨trivial, .inl rfl⟩
  have hsucc : (((runLaunch tk env0).program (tk.T tx)).segment
      (.ok (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []))).run s.mem = some g2.memory := by
    rw [hseg]
    simp only [Nested.program, Fx.segment, Walk.fx]
    change (Prod.fst <$> (Nested.walk (tk.args tx).worker (tk.args tx).signalRegion
      (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []) _).run
        ((Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem)).toOption.map
      (·.memory) = _
    rw [hw]
    rfl
  -- the start facts of `genK22C_expStart_writes`
  have hEPS := tk.shape.h4
  have hs0 : RegionsIn k22ExpHeadNames localCells
      ((Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem) :=
    k22_regionsIn_start_free_dyn hf0 hfree (by decide) localCells _ _
  have hW : ∀ q ∈ (((runLaunch tk env0).program (tk.T tx)).segment
      (.ok (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []))).writes s.mem,
      q ∈ localCells ∨ ∃ e < 4, q = tk.Q tx e := by
    intro q hq
    exact genK22C_expStart_writes (k22WEnvR env0) tk.mem (k22PFull tk.L tk.rank) (vals := k22PVals tk.L)
      k22WCfg k22WClear hh rfl rfl tk.L tk.rank hthF (σ := s.mem) hagt htx hctx (by rw [k22Worker_consts]; exact hk) hstE rfl rfl rfl
      hf hbx heps (hne' hne) hth' hnt hfi hfj htopk hs0 h256 hB hEPS hNE hb31 hner hexp q
      (by rw [hagt]; exact hq)
  have hfs := genK22C_segFrame (k22WEnvR env0) tk.mem (k22PFull tk.L tk.rank) (vals := k22PVals tk.L) k22WCfg
    k22WClear (tk.T tx) (.ok (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []))
  -- the counts
  obtain ⟨g1'', h1'', g2', h2', hcnt⟩ := genK22_expertSeg_handCounts k22WCfg k22WClear tk.L tk.rank 0 tx
    (tx / 32) (tk.args tx).worker htx hctx (by rw [k22Worker_consts]; exact hk) hag
    (k22Worker_tid _) (k22Worker_storage_ne _) (k22Worker_storage_exp _).1
    (k22Worker_storage_exp _).2 ((Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem)
    hf hbx heps (hne' hne) hth' hnt hfi hfj htopk h256 hB hEPS hNE hb31 hner
  cases h1.symm.trans h1''
  cases h2.symm.trans h2'
  have hbase : (k22View (tk.args tx).worker.storage (tk.args tx).worker.cta
      (tk.args tx).worker.tid expShAlloc [256, 4]).base =
      ⟨.shared (Layout.layoutCta tk.rank 0), "tokens_per_expert_per_thread", 0⟩ := by
    simp [k22View, expShAlloc, Allocation.addr, AllocForm.space, hcta, hstE]
  -- the arrival's continuation
  obtain ⟨ne', nr, hne'', hnr, hntpe, hNE', hner', hnrr, hrb, hexp', hbt⟩ :=
    k22P_pinArgs tk.shape.hT tk.shape.h4 tk.shape.hsm8 tk.hw hthF hf0 hagt hsm
  have hnext' := hnx s.mem
  rw [hnext] at hnext'
  have hacc : ∀ q, q ∈ (((runLaunch tk env0).program (tk.T tx)).segment
      (.ok (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []))).reads s.mem ∪
      (((runLaunch tk env0).program (tk.T tx)).segment
      (.ok (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []))).writes s.mem →
      AccessibleAt (runLaunch tk env0).symm (tk.T tx) q ∧ ¬ InFlight s.trace q := by
    intro q hq
    refine ⟨?_, hfl q⟩
    have hq' : q ∈ (((genLaunchC (k22WEnvR env0) tk.mem (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg
        k22WClear).program (tk.args tx).threadAgent).segment
        (.ok (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []))).reads s.mem ∪
        (((genLaunchC (k22WEnvR env0) tk.mem (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg
        k22WClear).program (tk.args tx).threadAgent).segment
        (.ok (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []))).writes s.mem := by
      rw [hagt]; exact hq
    rw [genLaunchC_program hthF] at hq'
    show AccessibleAt _ (Agent.thread (Layout.layoutCta tk.rank 0) (tx / 32) tx) q
    rw [← hag']
    exact Unroll.program_segment_home
      (threadLibraryAt_contractsHome _ _ _ _ _ _) (k22Worker_allocsScoped _) _ _ hhome _ q hq'
  -- the range cells of thread `tx` after the segment
  obtain ⟨hcta', htid'⟩ := k22Worker_of_agent hagt
  have H := k22ExpLoopFrame_of_head (rank := tk.rank) (L := tk.L)
    (f := (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem) h256 htx hctx (k22Worker_tid _)
    (k22Worker_storage_exp _).1 (k22Worker_storage_exp _).2 hnt hth' hfi hfj htopk hb1 he1 hl1
    hfx1 htx1 hsh1 hlb1 hle1 hm1
  have hloc : K22ExpLocal g1 := by
    rintro n r (rfl | rfl) hl
    · rw [hlb1] at hl; cases hl; exact k22Var_local _ _
    · rw [hle1] at hl; cases hl; exact k22Var_local _ _
  have hV : ∀ n, k22Var (tk.args tx).worker n = k22LocalVar (Layout.layoutCta tk.rank 0) tx n :=
    fun n => by rw [k22Var_eq_localVar, hcta', htid']
  have hsp : ∀ n, ({ (k22Var (tk.args tx).worker n).base with
      offset := (k22Var (tk.args tx).worker n).base.offset + 0 } : Addr).space =
      .local (Layout.layoutCta tk.rank 0) tx := fun n => by
    rw [hV]; simp [k22LocalVar, Allocation.addr, AllocForm.space]
  have hnw : ∀ n, (n = `expert_begin_idx ∨ n = `expert_end_idx) →
      { (k22Var (tk.args tx).worker n).base with
        offset := (k22Var (tk.args tx).worker n).base.offset + 0 } ∉
      (stmtsFx (tk.args tx).worker ((armOf (dl95C k22WCfg k22WClear)).take 1)
        (Ops.threadLibraryAt (tk.args tx).worker.mode (tk.args tx).worker.support
          (tk.args tx).worker.rounding k22Plan)).writes g1 := by
    intro n hn hw
    rcases (genK22_expSeg_fp k22WCfg k22WClear (plan := k22Plan) H hloc (k22Worker_allocsScoped _)
      (σ := g1.memory) (fun _ _ => rfl)).1 hw with hm | ⟨e, -, he⟩
    · have h2 := hm.2
      rw [hV, hV] at h2
      rcases hn with rfl | rfl <;> (simp [k22LocalVar] at h2; revert h2; decide)
    · have h3 := congrArg Addr.space he
      rw [hsp] at h3
      simp only [rowCell, hbase] at h3
      cases h3
  have hcell : ∀ n, (n = `expert_begin_idx ∨ n = `expert_end_idx) →
      g2.memory.cell { (k22Var (tk.args tx).worker n).base with
        offset := (k22Var (tk.args tx).worker n).base.offset + 0 } =
      g1.memory.cell { (k22Var (tk.args tx).worker n).base with
        offset := (k22Var (tk.args tx).worker n).base.offset + 0 } := fun n hn =>
    (stmtsFx_sound_lib _ (contractsSoundAt_threadLibraryAt _ k22Plan) (k22Worker_allocsScoped _)
      _).frame g1 g2 h2 _ (hnw n hn)
  have hrng : Values tk tx g2.memory 0 (min 4 (tk.L.numExperts : Int)) := by
    intro F hF
    have key : ∀ n, (n = `expert_begin_idx ∨ n = `expert_end_idx) →
        g1.names.lookup n = some (.region (k22Var (tk.args tx).worker n)) →
        F.names.lookup n = some (.region (k22LocalVar (Layout.layoutCta tk.rank 0) tx n)) →
        Expr.eval F (sc n) = Expr.eval g1 (sc n) := by
      intro n hn hl1' hlF
      rw [← eval_sc_floats (fl := g1.floats) hlF rfl rfl]
      exact eval_sc_cell0 hl1' rfl (hlF.trans (by rw [hl1', hV])) rfl
        ((hF _ (hsp n)).trans (hcell n hn))
    refine ⟨fun hlF => (key _ (.inl rfl) hlb1 hlF).trans ?_, fun hlF => (key _ (.inr rfl) hle1 hlF).trans ?_⟩
    · rw [hb1]; norm_num
    · rw [he1, ← hNE]; norm_num
  refine ⟨_, k1, .segment (mem := g2.memory) hpcS rfl ?_ hacc hsucc,
    ⟨_, _, rfl, ?_, hW, fun q hq => (hacc q (.inr hq)).1⟩, rfl, ?_,
    fun col hcol => ?_, fun vs => (hcont vs).imp fun _ h => h.1, fun vs p1 hp1 => ?_, hrng⟩
  · rw [hseg]; exact hag'
  · exact fun q hq => hfs _ _ hsucc q hq
  · show Function.update s.pc _ (((runLaunch tk env0).program (tk.T tx)).next _ s.mem).cursor = _
    rw [hnext', hag']
    rfl
  · have := hcnt col hcol
    rw [rowCell_shExp hbase tk.L tx col, k22φ_shExp_φSh] at this
    show g2.memory.cell _ = _
    exact this
  · obtain ⟨hc1, hp1', ht1, -, hn1, hk1, -⟩ := genK22C_expertBarrier_mid k22WCfg k22WClear hh rfl rfl
      (tk.args tx).worker (tk.args tx).signalRegion
      (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []) rfl rfl rfl rfl hag' s.mem h1 hg1 h2
      hthr hk0 hnext hp1
    have hnm := k22R_expertBarrier_names k22WCfg k22WClear hh rfl rfl (tk.args tx).worker
      (tk.args tx).signalRegion (Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []) rfl rfl rfl
      rfl hag' s.mem h1 hg1 h2 hthr hk0 hnext hp1
    have hwU := hw
    rw [← Unroll.walk_eq_nested (p := Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []) _ _ _
      (.inl (k22LowBody_noLoopHide k22WCfg k22WClear tx))] at hwU
    have hHg2 : Expr.Home (runLaunch tk env0).symm (tk.T tx) g2.names := by
      rw [show tk.T tx = (tk.args tx).worker.agent from hag'.symm]
      exact (Unroll.walk_home (threadLibraryAt_contractsHome _ _ _ _ _ _) (k22Worker_allocsScoped _)
        _ _).keeps ((Cursor.start f0 (k22LowBody k22WCfg k22WClear tx) []).frame s.mem) g2 hhome
        (by simp only [Walk.fx]; rw [hwU]; rfl)
    have hN : Names tk env0 tx p1.names := by
      rw [hnm]
      refine Names.cons_phase ⟨hHg2, ?_⟩ 1
      rw [hn2, hl1 `num_tokens_per_expert (by decide)]
      show f0.names.lookup _ = _
      rw [hfr.1]
      rfl
    exact ⟨genK22C_expSeg_pin0 k22WCfg k22WClear hh rfl rfl tk.L tk.rank (σ := s.mem) hagt hf0 hbs
      hfc hlcA hfree hctx hcta hstE h256 (by rw [h256]; exact htx) hf hph hbx hne'' hnr hfi hntpe hNE' hb31 hner' hnrr hrb
      hexp' hbt h1 h2 k1 hnext vs p1 hp1, hc1, hp1', ht1, hn1, hk1, hN⟩

theorem arriveStep (tk : Input) (env0 : Dist.Launch Unit) {tx : Nat}
    {s : Config (Except String Cursor)} {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : s.pc (tk.T tx) = some (.waiting (tk.arr tx) [] k1)) (hpend : s.pending = []) :
    step (runLaunch tk env0) s (.agent (tk.T tx))
      { s with history := s.history ++ [.issued (tk.T tx) (tk.arr tx)]
               pc := Function.update s.pc (tk.T tx) (some (.ready (k1 [none]))) } := by
  have hacc : (tk.arr tx).event.AccessibleBy (runLaunch tk env0).symm (tk.arr tx).actor := by
    intro k p m h
    simp [SyncCut.half, Event.accesses, Bump.accesses, SyncCut.phaseObject] at h
  exact .fire hpc (fun x hx => by simp at hx; subst hx; simp [Agent.within])
    (.cons hacc (fun k p m h => by
        simp [SyncCut.half, Event.accesses, Bump.accesses, SyncCut.phaseObject] at h)
      (by simp [PendingFence, PendingArrival, hpend])
      (.bump _ _ _ (fun _ => rfl)) (.nil _))

theorem thread_inj {tk : Input} {t t' : Nat} (h : tk.T t = tk.T t') : t = t' := by
  simp only [Input.T, Agent.thread.injEq] at h
  exact h.2.2

theorem cell_eq (tk : Input) (t e : Nat) :
    tk.Q t e = ⟨.shared (Layout.layoutCta tk.rank 0), "tokens_per_expert_per_thread", t * 4 + e⟩ := by
  simp [Input.Q, φSh, Layout.shExpertAddr]

theorem cell_inj {tk : Input} {t t' e e' : Nat} (he : e < 4) (he' : e' < 4) (h : tk.Q t e = tk.Q t' e') :
    t = t' ∧ e = e' := by
  rw [cell_eq, cell_eq] at h
  simp only [Addr.mk.injEq] at h
  omega

theorem cell_not_local (tk : Input) (t e : Nat) : tk.Q t e ∉ localCells := by
  rw [cell_eq]; rintro ⟨c, t', h⟩; cases h

structure Arrived (tk : Input) (env0 : Dist.Launch Unit) (k : Nat)
    (s : Config (Except String Cursor)) : Prop where
  len : s.history.length = 2 * k
  seg : ∀ t < k, ∃ R W, s.history[2 * t]? = some (.segment (tk.T t) R W) ∧
    (∀ q ∈ W, q ∈ localCells ∨ ∃ e < 4, q = tk.Q t e) ∧
    ∀ col < tk.L.expertCount 0, tk.mem.cell (tk.Q t col) ≠
      .of .int (tk.L.threadExpertCount 0 t col) → tk.Q t col ∈ W
  arr : ∀ t < k, s.history[2 * t + 1]? = some (.issued (tk.T t) (tk.arr t))
  trace : s.trace = roundBlock (Layout.layoutCta tk.rank 0) 0 k
  pend : s.pending = []
  done : ∀ t < k, ∃ k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor,
    s.pc (tk.T t) = some (.ready (k1 [none])) ∧ (∀ vs, ∃ p1, k1 vs = .ok p1) ∧
    ∀ vs p1, k1 vs = .ok p1 →
      K22MidPin k22WCfg k22WClear tk.L (Layout.layoutCta tk.rank 0) 0 t p1 ∧ p1.code = [] ∧
        p1.pending = none ∧ p1.terminal = none ∧ SyncCut.threadsOf p1.names = .ok 256 ∧
        SyncCut.phaseOf p1.names = .ok 1 ∧ Names tk env0 t p1.names
  rest : ∀ a, (∀ t < k, a ≠ tk.T t) →
    s.pc a = ((runLaunch tk env0).initial tk.mem).pc a
  topk : K22TopkCells tk.L tk.rank s.mem
  rows : ∀ t < k, ∀ col < tk.L.expertCount 0, s.mem.cell (tk.Q t col) =
    .of .int (tk.L.threadExpertCount 0 t col)
  fresh : ∀ t, k ≤ t → ∀ col < 4, s.mem.cell (tk.Q t col) = tk.mem.cell (tk.Q t col)

  rng : 0 < k → Values tk 0 s.mem 0 (min 4 (tk.L.numExperts : Int))

/-- Run the first k threads through their expert arrivals in order. -/
theorem phase1 (tk : Input)
    (hrng : ∀ t j, -2^31 ≤ tk.L.topkIdx t j ∧ tk.L.topkIdx t j < 2^31)
    (env0 : Dist.Launch Unit) :
    ∀ k ≤ 256, ∃ s, Run (runLaunch tk env0) ((runLaunch tk env0).initial tk.mem) (tk.sched k) s ∧
      Arrived tk env0 k s
  | 0, _ => ⟨_, .nil _,
      { len := rfl
        seg := fun _ h => absurd h (Nat.not_lt_zero _)
        arr := fun _ h => absurd h (Nat.not_lt_zero _)
        trace := rfl
        pend := rfl
        done := fun _ h => absurd h (Nat.not_lt_zero _)
        rest := fun _ _ => rfl
        topk := k22PMem_topk hrng
        rows := fun _ h => absurd h (Nat.not_lt_zero _)
        fresh := fun _ _ _ _ => rfl
        rng := fun h => absurd h (Nat.lt_irrefl 0) }⟩
  | k + 1, hk => by
    obtain ⟨s, hr, I⟩ := phase1 tk hrng env0 k (by omega)
    have hne : ∀ t < k, tk.T k ≠ tk.T t := fun t ht h => by have := thread_inj h; omega
    obtain ⟨s1, k1, st1, ⟨R, W, hh1, hfr, hW, hWa⟩, hp1, hpc1, hrow1, hok1, hpin1, hrng1⟩ :=
      startStep tk env0 (tx := k) (by omega) (I.rest _ hne) I.topk
        (by rw [I.trace]; exact k22R_noInFlight _ _ _)
    have hpcw : s1.pc (tk.T k) = some (.waiting (tk.arr k) [] k1) := by
      rw [hpc1, Function.update_self]
    have st2 := arriveStep tk env0 hpcw (by rw [hp1]; exact I.pend)
    refine ⟨{ s1 with history := s1.history ++ [.issued (tk.T k) (tk.arr k)]
                      pc := Function.update s1.pc (tk.T k) (some (.ready (k1 [none]))) }, ?_, ?_⟩
    · have e : tk.sched (k + 1) = tk.sched k ++ [.agent (tk.T k), .agent (tk.T k)] := by
        simp [Input.sched, List.range_succ, List.flatMap_append]
      rw [e]
      exact k22R_runAppend hr (.cons st1 (.cons st2 (.nil _)))
    -- the cells outside thread `k`'s writes
    have hkeep : ∀ q, (q ∈ localCells → False) → (∀ e < 4, q ≠ tk.Q k e) → s1.mem.cell q = s.mem.cell q :=
      fun q h1 h2 => hfr q fun hq => (hW q hq).elim h1 fun ⟨e, he, hqe⟩ => h2 e he hqe
    have hrowk : ∀ t, t ≠ k → ∀ col < 4, s1.mem.cell (tk.Q t col) = s.mem.cell (tk.Q t col) :=
      fun t ht col hcol => hkeep _ (cell_not_local tk t col) fun e he h =>
        ht (cell_inj hcol he h).1
    have hlen := I.len
    constructor
    · simp [hh1, hlen]; ring
    · intro t ht
      by_cases htk : t < k
      · obtain ⟨R', W', h', hw', hc'⟩ := I.seg t htk
        refine ⟨R', W', ?_, hw', hc'⟩
        simp only [hh1, List.append_assoc]
        rw [List.getElem?_append_left (by omega)]; exact h'
      · have htk' : t = k := by omega
        subst htk'
        refine ⟨R, W, ?_, hW, fun col hcol hneq => ?_⟩
        · simp only [hh1, List.append_assoc]
          rw [List.getElem?_append_right (by omega)]; simp [hlen]
        · by_contra hn
          apply hneq
          rw [← I.fresh t le_rfl col (lt_of_lt_of_le hcol tk.hc4), ← hfr _ hn, hrow1 col hcol]
    · intro t ht
      by_cases htk : t < k
      · simp only [hh1, List.append_assoc]
        rw [List.getElem?_append_left (by omega)]; exact I.arr t htk
      · have htk' : t = k := by omega
        subst htk'
        simp only [hh1, List.append_assoc]
        rw [List.getElem?_append_right (by omega)]; simp [hlen]
    · show (s1.history ++ [_]).filterMap Occurrence.event? = _
      have := I.trace
      simp only [Machine.trace] at this
      rw [hh1, List.filterMap_append, List.filterMap_append, this]
      simp [Occurrence.event?, roundBlock, List.range_succ]
    · exact hp1.trans I.pend
    · intro t ht
      by_cases htk : t < k
      · obtain ⟨k1', h', h1', h2'⟩ := I.done t htk
        refine ⟨k1', ?_, h1', h2'⟩
        show Function.update s1.pc (tk.T k) _ (tk.T t) = _
        rw [Function.update_of_ne (hne t htk).symm, hpc1, Function.update_of_ne (hne t htk).symm]
        exact h'
      · have htk' : t = k := by omega
        subst htk'
        exact ⟨k1, by show Function.update s1.pc (tk.T t) _ (tk.T t) = _; rw [Function.update_self],
          hok1, hpin1⟩
    · intro a ha
      have h1 : a ≠ tk.T k := ha k (by omega)
      show Function.update s1.pc (tk.T k) _ a = _
      rw [Function.update_of_ne h1, hpc1, Function.update_of_ne h1]
      exact I.rest a fun t ht => ha t (by omega)
    · refine ⟨fun t j => ?_, I.topk.2⟩
      show s1.mem.cell _ = _
      rw [hkeep _ (by rintro ⟨c, t', h⟩; cases h) (fun e _ h => by rw [cell_eq] at h; cases h)]
      exact I.topk.1 t j
    · intro t ht col hcol
      show s1.mem.cell _ = _
      by_cases htk : t < k
      · rw [hrowk t (by omega) col (lt_of_lt_of_le hcol tk.hc4)]; exact I.rows t htk col hcol
      · have htk' : t = k := by omega
        subst htk'; exact hrow1 col hcol
    · intro t ht col hcol
      show s1.mem.cell _ = _
      rw [hrowk t (by omega) col hcol]; exact I.fresh t (by omega) col hcol
    · intro _
      by_cases hk0 : k = 0
      · subst hk0; exact hrng1
      · intro F hF
        refine I.rng (by omega) F fun q hq => (hF q hq).trans (hfr q fun hqW => hk0 ?_)
        have hA := (hWa q hqW).1
        rw [hq] at hA
        simp only [Accessible] at hA
        exact hA.2

theorem midStep (tk : Input) (env0 : Dist.Launch Unit) {t : Nat}
    (ht : t < 256) {s : Config (Except String Cursor)} {p1 : Cursor}
    (hpc : s.pc (tk.T t) = some (.ready (.ok p1)))
    (hpin : K22MidPin k22WCfg k22WClear tk.L (Layout.layoutCta tk.rank 0) 0 t p1)
    (hc : p1.code = []) (hpd : p1.pending = none) (htm : p1.terminal = none)
    (hn : SyncCut.threadsOf p1.names = .ok 256) (hk : SyncCut.phaseOf p1.names = .ok 1)
    (hNm : Names tk env0 t p1.names) :
    ∃ k2 : List (Option VeriTile.Triton.MemCell) → Except String Cursor,
      step (runLaunch tk env0) s (.agent (tk.T t))
        { s with history := s.history ++ [.segment (tk.T t) ∅ ∅]
                 pc := Function.update s.pc (tk.T t) (some (.waiting (tk.ret t) [] k2)) } ∧
      ∀ vs, ∃ p2, k2 vs = .ok p2 ∧
        K22PostPin k22WCfg k22WClear tk.L (Layout.layoutCta tk.rank 0) 0 t p2 ∧
        Names tk env0 t p2.names := by
  have hthF : (k22PFull tk.L tk.rank) (tk.args t).threadAgent = some (tk.args t) :=
    k22PThreads_self rfl tk.hb ht
  have hagt : (tk.args t).threadAgent = .thread (Layout.layoutCta tk.rank 0) (t / 32) t :=
    k22PArgs_agent _ _ _ 0 t
  have hag' : (tk.args t).worker.agent = .thread (Layout.layoutCta tk.rank 0) (t / 32) t := by
    rw [ScaleArgs.worker_agent, hagt]
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := k22WEnvR env0) (σ := tk.mem)
    (vals := k22PVals tk.L) (cfg := k22WCfg) (clearCfg := k22WClear) hthF (p := p1)
    (.inr (by simp [hc, Macro.anyNestedList]))
  rw [hagt] at hseg hnx
  obtain ⟨hrP, hsP, ns, hnsP, hN⟩ := hpin
  obtain ⟨k2, hk2, hres2⟩ := Cursor.cut_mid_resume (layout := (tk.args t).signalRegion)
    (ctx := (tk.args t).worker) hag' htm hrP hn hk (by decide) s.mem
  obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil (tk.args t).worker (tk.args t).signalRegion
    (Ops.threadLibraryAt (tk.args t).worker.mode (tk.args t).worker.support
      (tk.args t).worker.rounding k22Plan) hc hpd s.mem
  have hnext := Nested.program_next_nil (tk.args t).worker (tk.args t).signalRegion
    (Ops.threadLibraryAt (tk.args t).worker.mode (tk.args t).worker.support
      (tk.args t).worker.rounding k22Plan) hc hpd s.mem hk2
  have hpc' : s.pc (.thread (Layout.layoutCta tk.rank 0) (t / 32) t) = some (.ready (.ok p1)) := hpc
  have st := step.segment (l := runLaunch tk env0) (mem := s.mem) hpc' rfl (by rw [hseg]; exact hag')
    (fun q hq => by rw [hseg, hrd, hwr] at hq; simp at hq)
    (by rw [hseg]; exact k22R_nilSeg_run _ _ _ hc hpd s.mem hk2)
  rw [hseg, hrd, hwr, hnx s.mem, hnext] at st
  refine ⟨k2, ?_, fun vs => ?_⟩
  · simp only [Next.cursor, hag'] at st
    exact st
  · obtain ⟨p2, hp2, ht2, hpd2, htm2, -, hsg2, hnm2⟩ := hres2 vs
    have hfx := Cursor.cut_mid_fixed (layout := (tk.args t).signalRegion)
      (ctx := (tk.args t).worker) hag' htm hrP hn hk s.mem hk2 hp2
    exact ⟨p2, hp2, ⟨ht2, hsg2.trans hsP, hpd2, htm2, ns, by rw [hnm2, hnsP]; rfl,
      by rw [hfx]; exact hN⟩, by rw [hnm2]; exact hNm.cons_phase _⟩

theorem half_odd (tk : Input) : SyncCut.half (Layout.layoutCta tk.rank 0) 256 1 =
    .wait (k22Phase (Layout.layoutCta tk.rank 0)) .ge 256 (.atomic .cta .acquire) := by
  simp [SyncCut.half]

theorem waitStep (tk : Input) (env0 : Dist.Launch Unit) {t : Nat}
    {s : Config (Except String Cursor)} {k2 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hpc : s.pc (tk.T t) = some (.waiting (tk.ret t) [] k2)) (hpend : s.pending = [])
    (htr : s.trace = roundBlock (Layout.layoutCta tk.rank 0) 0 256) :
    step (runLaunch tk env0) s (.agent (tk.T t))
      { s with history := s.history ++ [.issued (tk.T t) (tk.ret t)]
               pc := Function.update s.pc (tk.T t) (some (.ready (k2 [none]))) } := by
  have h0 := (k22WEnvR_roster_hinit env0 tk.mem (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg k22WClear
    tk.L tk.rank).2 0
  have hv : Counter.value (runLaunch tk env0).initialCount s.trace (k22Phase (Layout.layoutCta tk.rank 0)) =
      256 := by
    rw [htr, ← List.nil_append (roundBlock _ 0 256), value_roundBlock]
    simp only [Counter.value, List.foldl_nil]
    rw [h0]; rfl
  have hacc : (tk.ret t).event.AccessibleBy (runLaunch tk env0).symm (tk.ret t).actor := by
    intro k p m h
    simp [SyncCut.half, Event.accesses, SyncCut.phaseObject] at h
  have hpc' : s.pc (tk.T t) = some (.waiting
      ⟨tk.T t, .wait (k22Phase (Layout.layoutCta tk.rank 0)) .ge 256 (.atomic .cta .acquire), .noValue⟩ []
        k2) := by
    rw [hpc]
    show some (Cursor.waiting ⟨tk.T t, SyncCut.half (Layout.layoutCta tk.rank 0) 256 1, .noValue⟩ [] k2) = _
    rw [half_odd]
  have st := step.fire (l := runLaunch tk env0) hpc' (fun x hx => by simp at hx; subst hx; simp [Agent.within])
    (.cons (by rw [← half_odd]; exact hacc)
      (fun k p m h => by simp [Event.accesses, SyncCut.phaseObject] at h)
      (by simp [PendingFence, PendingArrival, hpend])
      (.wait _ _ _ _ _ _ rfl (by show 256 ≤ _; rw [hv])) (.nil _))
  rw [← half_odd] at st
  exact st

theorem take_trace {tk : Input} {h : History} {k : Nat}
    (hseg : ∀ t < k, ∃ R W, h[2 * t]? = some (.segment (tk.T t) R W))
    (harr : ∀ t < k, h[2 * t + 1]? = some (.issued (tk.T t) (tk.arr t))) :
    ∀ u ≤ k, (h.take (2 * u)).filterMap Occurrence.event? = roundBlock (Layout.layoutCta tk.rank 0) 0 u := by
  intro u
  induction u with
  | zero => intro _; simp [roundBlock]
  | succ u ih =>
    intro hu
    obtain ⟨R, W, h1⟩ := hseg u (by omega)
    have h2 := harr u (by omega)
    rw [show 2 * (u + 1) = 2 * u + 1 + 1 by ring, List.take_add_one, List.take_add_one, h1, h2]
    simp only [Option.toList_some, List.filterMap_append, ih (by omega)]
    simp [Occurrence.event?, roundBlock, List.range_succ]

theorem init_ne (tk : Input) (t e : Nat) (v : Int) :
    tk.mem.cell (tk.Q t e) ≠ .of .int v := by
  simp only [Input.mem, k22PMem, cell_eq, DistState.single]
  intro h
  simp at h
  cases h

/-- Thread zero runs the reduction on column zero after the return. -/
theorem postStep (tk : Input) (env0 : Dist.Launch Unit)
    {s : Config (Except String Cursor)} {p2 : Cursor}
    (hpc : s.pc (tk.T 0) = some (.ready (.ok p2)))
    (hP : K22PostPin k22WCfg k22WClear tk.L (Layout.layoutCta tk.rank 0) 0 0 p2)
    (hN : Names tk env0 0 p2.names) (hfl : ∀ p, ¬ InFlight s.trace p)
    (hR : Values tk 0 s.mem 0 (min 4 (tk.L.numExperts : Int)))
    (hrows : ∀ i < 256, s.mem.cell (tk.Q i 0) =
      .of .int (tk.L.threadExpertCount 0 i 0)) :
    ∃ s', step (runLaunch tk env0) s (.agent (tk.T 0)) s' ∧
      ∃ R W, s'.history = s.history ++ [.segment (tk.T 0) R W] ∧ ∀ i < 256, tk.Q i 0 ∈ R := by
  have hh : RankClearBarrier k22WClear := ⟨rfl⟩
  have h256 := tk.shape.h256
  have hthF : (k22PFull tk.L tk.rank) (tk.args 0).threadAgent = some (tk.args 0) :=
    k22PThreads_self rfl tk.hb (by decide)
  have hagt : (tk.args 0).threadAgent = .thread (Layout.layoutCta tk.rank 0) (0 / 32) 0 :=
    k22PArgs_agent _ _ _ 0 0
  have hag' : (tk.args 0).worker.agent = .thread (Layout.layoutCta tk.rank 0) (0 / 32) 0 := by
    rw [ScaleArgs.worker_agent, hagt]
  have hctx : (tk.args 0).worker.allocs = k22Allocs := rfl
  have htid := k22Worker_tid (tk.args 0)
  obtain ⟨htodo, hsig, hpend, hterm, ns, hns, htx1, hth1, hfi1,
    ⟨rsh, hsh1, hshax, hshd, hsh64, hbase⟩, -, ⟨rb, re, hlb1, hle1, -, -, hrbS, hrbE, hreE⟩,
    ⟨ne, nr, hbx1, heps1, hne1, hrps1, hnr1, hner, hnrr, hrb, hexp, hNE, -⟩, -⟩ := hP
  set lib := Ops.threadLibraryAt (tk.args 0).worker.mode (tk.args 0).worker.support
    (tk.args 0).worker.rounding k22Plan with hlib
  have hF : ∀ n, (n == SyncCut.phaseName) = Bool.false →
      (p2.frame s.mem).names.lookup n = ns.lookup n := fun n hn => by
    show p2.names.lookup n = _
    rw [hns, lookup_cons_ne hn, lookup_cons_ne hn]
  have hltx := (hF `tx (by decide)).trans htx1
  have hthF' := (hF `threads (by decide)).trans hth1
  have hshF := (hF `tokens_per_expert_per_thread (by decide)).trans hsh1
  have hlbF := (hF `expert_begin_idx (by decide)).trans hlb1
  have hleF := (hF `expert_end_idx (by decide)).trans hle1
  have houtF : (p2.frame s.mem).names.lookup `num_tokens_per_expert = some (.region tk.out) := hN.2
  have hfiF : (p2.frame s.mem).fixed.contains `i = Bool.false := hfi1
  have hvb : Expr.eval (p2.frame s.mem) (sc `expert_begin_idx) = .ok (.integer 0) :=
    (hR (p2.frame s.mem) fun _ _ => rfl).1 (by rw [hlbF, hrbE])
  have hve : Expr.eval (p2.frame s.mem) (sc `expert_end_idx) =
      .ok (.integer (min 4 (tk.L.numExperts : Int))) :=
    (hR (p2.frame s.mem) fun _ _ => rfl).2 (by rw [hleF, hreE])
  have hpos := tk.hen
  have hrbs : ∀ q ∈ regionSet rb, q ∉ regionSet (k22Var (tk.args 0).worker `sum) :=
    fun q hq hq' => hrbS (hq.2.symm.trans hq'.2)
  have hshs : ∀ i, rowCell rsh i 0 ∉ regionSet (k22Var (tk.args 0).worker `sum) := fun i h => by
    obtain ⟨c, t, hsp⟩ := k22Var_local _ _ h
    simp [rowCell, hbase] at hsp
  have hin : K22RedSums rsh 0 (p2.frame s.mem).memory :=
    K22RedSums_of_counts tk.L (tk.shape.hB) h256 (bx := 0) fun i hi => by
      rw [rowCell_shExp hbase tk.L i 0, k22φ_shExp_φSh]
      exact hrows i hi
  have hbt : -2^31 ≤ (0 : Int) + ((0 : Nat) : Int) ∧ (0 : Int) + ((0 : Nat) : Int) < 2^31 := by
    norm_num
  obtain ⟨g, hg⟩ := k22R_expRed_run (tk.args 0).worker hctx htid hltx hthF' hfiF hshF hshax hshd
    hsh64 hshs houtF rfl rfl rfl hlbF hrbs hvb hve hbt le_rfl (by omega) (by omega)
    (by decide) hin
  have hgv : Expr.eval (p2.frame s.mem) redGuard =
      .ok (.boolean (decide ((0 : Int) + ((0 : Nat) : Int) < min 4 (tk.L.numExperts : Int)))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt) hve
  have hG : ∀ n, n ≠ `sum → (n == SyncCut.phaseName) = Bool.false →
      g.names.lookup n = ns.lookup n := fun n hn hn' =>
    ((genK22C_expRed_namesExt (tk.args 0).worker hctx htid lib hgv hg).lookup
      (by simpa using hn)).trans (hF n hn')
  have hin' : K22RankHeadIn g ((0 : Nat) : Int) ne nr :=
    ⟨(hG `bx (by decide) (by decide)).trans hbx1,
      (hG `experts_per_sm (by decide) (by decide)).trans heps1,
      (hG `num_experts (by decide) (by decide)).trans hne1,
      (hG `ranks_per_sm (by decide) (by decide)).trans hrps1,
      (hG `num_ranks (by decide) (by decide)).trans hnr1, hner, hnrr, hrb, hexp⟩
  have hst : (tk.args 0).worker.storage `rank_begin_idx ≠
      (tk.args 0).worker.storage `rank_end_idx := by
    show (`rank_begin_idx : Name).toString (escape := Bool.false) ≠
      (`rank_end_idx : Name).toString (escape := Bool.false)
    decide
  obtain ⟨g', hw⟩ := k22R_expPost_walkRun k22WCfg k22WClear hh rfl rfl (tk.args 0).worker hctx
    htid hst (tk.args 0).signalRegion lib htodo hsig hpend hterm s.mem hg hin'
  obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := k22WEnvR env0) (σ := tk.mem)
    (vals := k22PVals tk.L) (cfg := k22WCfg) (clearCfg := k22WClear) hthF (p := p2)
    (.inl (by rw [htodo, hsig]; exact k22ExpPost_noLoopHide k22WCfg k22WClear))
  rw [hagt] at hseg
  have hsucc : (((runLaunch tk env0).program (tk.T 0)).segment (.ok p2)).run s.mem =
      some g'.memory := by
    rw [hseg]
    simp only [Nested.program, Fx.segment, Walk.fx]
    change (Prod.fst <$> (Nested.walk (tk.args 0).worker (tk.args 0).signalRegion p2 lib).run
      (p2.frame s.mem)).toOption.map (·.memory) = _
    rw [hw]
    rfl
  have hacc : ∀ q, q ∈ (((runLaunch tk env0).program (tk.T 0)).segment (.ok p2)).reads s.mem ∪
      (((runLaunch tk env0).program (tk.T 0)).segment (.ok p2)).writes s.mem →
      AccessibleAt (runLaunch tk env0).symm (tk.T 0) q ∧ ¬ InFlight s.trace q := by
    intro q hq
    refine ⟨?_, hfl q⟩
    have hq' : q ∈ (((genLaunchC (k22WEnvR env0) tk.mem (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg
        k22WClear).program (tk.args 0).threadAgent).segment (.ok p2)).reads s.mem ∪
        (((genLaunchC (k22WEnvR env0) tk.mem (k22PFull tk.L tk.rank) (k22PVals tk.L) k22WCfg
        k22WClear).program (tk.args 0).threadAgent).segment (.ok p2)).writes s.mem := by
      rw [hagt]; exact hq
    rw [genLaunchC_program hthF] at hq'
    show AccessibleAt _ (Agent.thread (Layout.layoutCta tk.rank 0) (0 / 32) 0) q
    rw [← hag']
    exact Unroll.program_segment_home (threadLibraryAt_contractsHome _ _ _ _ _ _)
      (k22Worker_allocsScoped _) _ _ (by rw [hag']; exact hN.1) _ q hq'
  have hR1 := fun i (hi : i < 256) => (genK22C_expRed_hits k22WCfg k22WClear rfl (tk.args 0).worker hctx htid hltx
    hthF' hfiF hshF hshax hshd hsh64 hshs houtF rfl hlbF hrbs hvb hve hbt le_rfl (by omega)
    (by omega) (by decide) hin).1 i hi
  have hR2 : ∀ i < 256, tk.Q i 0 ∈
      ((Nested.program (tk.args 0).worker (tk.args 0).signalRegion lib).segment
        (.ok p2)).reads s.mem := fun i hi => by
    have h := (genK22C_expPost_segFp k22WCfg k22WClear hh rfl (tk.args 0).worker
      (tk.args 0).signalRegion lib htodo hsig hpend s.mem).1.1 (hR1 i hi)
    rwa [rowCell_shExp hbase tk.L i 0, k22φ_shExp_φSh] at h
  refine ⟨_, .segment (mem := g'.memory) hpc rfl ?_ hacc hsucc, _, _, rfl, ?_⟩
  · rw [hseg]; exact hag'
  · rw [hseg]; exact hR2

/-- A committed prefix containing the conflicting accesses and their two
synchronizing events. The return at index 513 is an issued event, not a
pending wait. The generated reduction actually reads the count. -/
def ConflictRun (tk : Input) (env : Dist.Launch Unit) : Prop :=
  ∃ s, Run (runLaunch tk env) ((runLaunch tk env).initial tk.mem)
      (tk.sched 256 ++ [.agent (tk.T 0), .agent (tk.T 0), .agent (tk.T 0)]) s ∧
    s.history.length = 515 ∧
    s.history[3]? = some (.issued (tk.T 1) (tk.arr 1)) ∧
    s.history[513]? = some (.issued (tk.T 0) (tk.ret 0)) ∧
    ∃ x y, s.history[2]? = some x ∧ s.history[514]? = some y ∧
      x.owner = tk.T 1 ∧ y.owner = tk.T 0 ∧
      x.access (tk.Q 1 0) .store .plain ∧ y.access (tk.Q 1 0) .load .plain ∧
      x.owner ≠ y.owner ∧ HB (runLaunch tk env) s.history (tk.Q 1 0) 2 514

theorem conflict_run (tk : Input)
    (hrng : ∀ t j, -2^31 ≤ tk.L.topkIdx t j ∧ tk.L.topkIdx t j < 2^31)
    (env0 : Dist.Launch Unit) : ConflictRun tk env0 := by
  obtain ⟨s, hr, I⟩ := phase1 tk hrng env0 256 le_rfl
  obtain ⟨k1, hpc, hok, hpin⟩ := I.done 0 (by decide)
  obtain ⟨p1, hp1⟩ := hok [none]
  obtain ⟨hmid, hc1, hpd1, htm1, hn1, hk1, hN1⟩ := hpin [none] p1 hp1
  rw [hp1] at hpc
  obtain ⟨k2, st1, hpost⟩ := midStep tk env0 (by decide) hpc hmid hc1 hpd1 htm1 hn1 hk1 hN1
  have htr := I.trace
  simp only [Machine.trace] at htr
  let sM : Config (Except String Cursor) := { s with
    history := s.history ++ [.segment (tk.T 0) ∅ ∅],
    pc := Function.update s.pc (tk.T 0) (some (.waiting (tk.ret 0) [] k2)) }
  let sW : Config (Except String Cursor) := { sM with
    history := sM.history ++ [.issued (tk.T 0) (tk.ret 0)],
    pc := Function.update sM.pc (tk.T 0) (some (.ready (k2 [none]))) }
  have st2 : step (runLaunch tk env0) sM (.agent (tk.T 0)) sW :=
    waitStep tk env0 (t := 0) (k2 := k2) (s := sM) (by simp [sM]) I.pend (by
      show (s.history ++ _).filterMap Occurrence.event? = _
      rw [List.filterMap_append, htr]
      simp [Occurrence.event?])
  obtain ⟨p2, hp2, hP, hN2⟩ := hpost [none]
  set c := Layout.layoutCta tk.rank 0
  have htrW : sW.history.filterMap Occurrence.event? = roundBlock c 0 256 ++ roundBlock c 1 1 := by
    show (s.history ++ [_] ++ [_]).filterMap Occurrence.event? = _
    rw [List.filterMap_append, List.filterMap_append, htr]
    simp [Occurrence.event?, roundBlock, c]
  obtain ⟨s3, st3, R3, W3, hh3, hR3⟩ := postStep tk env0 (s := sW) (p2 := p2)
    (by simp [sW, hp2])
    hP hN2 (fun q => by
      show ¬ InFlight (sW.history.filterMap Occurrence.event?) q
      rw [htrW]; exact k22R_noInFlight2 _ _ _ _ _ q)
    (I.rng (by decide)) (fun i hi => I.rows i hi 0 tk.hc)
  have run := k22R_runAppend hr (.cons st1 (.cons st2 (.cons st3 (.nil _))))
  have hlen := I.len
  -- the history of the run
  have hH : s3.history = s.history ++ [.segment (tk.T 0) ∅ ∅] ++ [.issued (tk.T 0) (tk.ret 0)] ++
      [.segment (tk.T 0) R3 W3] := hh3
  -- the store of thread 1 at position 2
  obtain ⟨R, W, hseg, -, hcell⟩ := I.seg 1 (by decide)
  have hW : tk.Q 1 0 ∈ W := hcell 0 tk.hc (init_ne tk 1 0 _)
  have hx : s3.history[2 * 1]? = some (.segment (tk.T 1) R W) := by
    rw [hH, List.append_assoc, List.append_assoc, List.getElem?_append_left (by omega)]; exact hseg
  have hxa : s3.history[2 * 1 + 1]? = some (.issued (tk.T 1) (tk.arr 1)) := by
    rw [hH, List.append_assoc, List.append_assoc, List.getElem?_append_left (by omega)]
    exact I.arr 1 (by decide)
  have hret : s3.history[513]? = some (.issued (tk.T 0) (tk.ret 0)) := by
    rw [hH, List.getElem?_append_left (by simp [hlen]), List.getElem?_append_right (by simp [hlen])]
    simp [hlen]
  have hy : s3.history[514]? = some (.segment (tk.T 0) R3 W3) := by
    rw [hH, List.getElem?_append_right (by simp [hlen])]; simp [hlen]
  -- the phase program of the run's trace
  have h0 : K22PhaseProgram ([] ++ roundBlock c 0 256) c (k22GenMembers c) :=
    K22PhaseProgram.append_block (fun pre x post e => by simp at e)
      (fun u _ => by simp [phaseCount]) 256 le_rfl
  have hp1' : K22PhaseProgram (roundBlock c 0 256 ++ roundBlock c 1 1) c (k22GenMembers c) :=
    K22PhaseProgram.append_block (by simpa using h0)
      (fun u hu => by rw [phaseCount_roundBlock]; simp [hu]) 1 (by decide)
  have htr3 : s3.history.filterMap Occurrence.event? = roundBlock c 0 256 ++ roundBlock c 1 1 := by
    rw [hh3, List.filterMap_append, htrW]
    simp [Occurrence.event?]
  have hp : K22PhaseProgram (s3.history.filterMap Occurrence.event?) c (k22GenMembers c) := by
    rw [htr3]; exact hp1'
  have hmem : ∀ u < 256, tk.T u ∈ k22GenMembers c := fun u hu => by
    simp only [k22GenMembers, List.mem_map, List.mem_range]
    exact ⟨u, hu, rfl⟩
  have R0 := genK22C_rankRound_of_run (k22WEnvR env0) tk.mem (k22PFull tk.L tk.rank) k22WCfg k22WClear
    run (c := c) (members := k22GenMembers c) rfl (by simp [k22GenMembers])
    (List.Nodup.map (fun a b e => by injection e) List.nodup_range)
    (fun a ha => by obtain ⟨u, -, rfl⟩ := List.mem_map.1 ha; exact ⟨u / 32, u, rfl⟩) rfl hp
  have hkA : phaseCount ((s3.history.take (2 * 1 + 1)).filterMap Occurrence.event?) c (tk.T 1) =
      2 * 0 := by
    have e1 : s3.history.take (2 * 1 + 1) = s.history.take (2 * 1 + 1) := by
      rw [hH, List.append_assoc, List.append_assoc, List.take_append_of_le_length (by omega)]
    rw [e1, List.take_add_one, hseg]
    simp only [Option.toList_some, List.filterMap_append,
      take_trace (tk := tk) (fun u hu => (I.seg u hu).imp fun _ h => h.imp fun _ h => h.1) I.arr 1
        (by omega)]
    simp only [Occurrence.event?, List.filterMap_cons, List.filterMap_nil, List.append_nil]
    rw [phaseCount_roundBlock]; simp
  have hkR : phaseCount ((s3.history.take 513).filterMap Occurrence.event?) c (tk.T 0) = 2 * 0 + 1 := by
    have e1 : s3.history.take 513 = s.history ++ [.segment (tk.T 0) ∅ ∅] := by
      rw [hH, List.append_assoc, List.take_append_of_le_length (by simp [hlen])]
      exact List.take_of_length_le (by simp [hlen])
    rw [e1, List.filterMap_append, htr]
    simp only [Occurrence.event?, List.filterMap_cons, List.filterMap_nil, List.append_nil]
    rw [phaseCount_roundBlock]; simp
  have hA := K22PhaseProgram.arriveAt hp hxa rfl rfl (isPhaseEv_half c 0) hkA
  have hB := K22PhaseProgram.returnAt hp hret rfl rfl (isPhaseEv_half c 1) hkR
  have hRE := R0.roundEdge (tk.Q 1 0) (hmem 1 (by decide)) (hmem 0 (by decide)) hA hB
  refine ⟨_, run, by rw [hH]; simp [hlen], hxa, hret, _, _, hx, hy, rfl, rfl, hW,
    hR3 1 (by decide), fun h => ?_, ?_⟩
  · have := thread_inj h; omega
  · exact .tail (.tail (.single ⟨_, _, hx, hxa, by omega, Or.inl ⟨tk.T 1, rfl, rfl⟩⟩)
      ⟨_, _, hxa, hret, by omega, Or.inr (Or.inl hRE)⟩)
      ⟨_, _, hret, hy, by omega, Or.inl ⟨tk.T 0, rfl, rfl⟩⟩

/-- Omitting the last arrival lets thread zero reach its wait but the
counter is 255. The same return cannot fire on that committed prefix. -/
theorem missing_arrival (tk : Input)
    (hrng : ∀ t j, -2^31 ≤ tk.L.topkIdx t j ∧ tk.L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) :
    ∃ s k, Run (runLaunch tk env) ((runLaunch tk env).initial tk.mem)
        (tk.sched 255 ++ [.agent (tk.T 0)]) s ∧
      s.pc (tk.T 0) = some (.waiting (tk.ret 0) [] k) ∧
      Counter.value (runLaunch tk env).initialCount s.trace
        (k22Phase (Layout.layoutCta tk.rank 0)) = 255 ∧
      ¬ ∃ m pending v, Fire (runLaunch tk env) s.toMachine (tk.ret 0) m pending v := by
  obtain ⟨s, hs, I⟩ := phase1 tk hrng env 255 (by decide)
  obtain ⟨k1, hpc, hok, hpin⟩ := I.done 0 (by decide)
  obtain ⟨p1, hp1⟩ := hok [none]
  obtain ⟨hmid, hc1, hpd1, htm1, hn1, hk1, hN1⟩ := hpin [none] p1 hp1
  rw [hp1] at hpc
  obtain ⟨k2, st1, -⟩ := midStep tk env (by decide) hpc hmid hc1 hpd1 htm1 hn1 hk1 hN1
  let t : Config (Except String Cursor) := { s with
    history := s.history ++ [.segment (tk.T 0) ∅ ∅],
    pc := Function.update s.pc (tk.T 0) (some (.waiting (tk.ret 0) [] k2)) }
  have htr : t.trace = roundBlock (Layout.layoutCta tk.rank 0) 0 255 := by
    show (s.history ++ _).filterMap Occurrence.event? = _
    rw [List.filterMap_append]
    simpa [Occurrence.event?] using I.trace
  have hv : Counter.value (runLaunch tk env).initialCount t.trace
      (k22Phase (Layout.layoutCta tk.rank 0)) = 255 := by
    rw [htr, ← List.nil_append (roundBlock _ 0 255), value_roundBlock]
    rfl
  refine ⟨t, k2, k22R_runAppend hs (.cons st1 (.nil _)), by simp [t], hv, ?_⟩
  rintro ⟨m, pending, v, fire⟩
  unfold Input.ret at fire
  rw [half_odd] at fire
  cases fire with
  | wait _ _ _ _ _ old read enabled =>
    change some (Counter.value (runLaunch tk env).initialCount t.trace
      (k22Phase (Layout.layoutCta tk.rank 0))) = some old at read
    change 256 ≤ old at enabled
    rw [hv] at read
    cases read
    omega

/-- The same generated launch and input satisfy race freedom and expose
the ordered, non-atomic write/read pair. -/
theorem generated_drf_pair (tk : Input)
    (hrng : ∀ t j, -2^31 ≤ tk.L.topkIdx t j ∧ tk.L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) :
    DRF (runLaunch tk env) tk.mem ∧ ConflictRun tk env :=
  ⟨k22P_generated_drf tk.shape tk.hr hrng env, conflict_run tk hrng env⟩

/-- Nonzero rank in a rank tail and an expert CTA with three live columns. -/
def partialInput : Input where
  L := { numRanks := 3, numTokens := 257, numExperts := 3, topK := 2, threads := 256
         hThreads := by decide, hExpertsPerSMLe := by decide, hRanksPerSMLe := by decide
         topkIdx := fun _ j => j.val }
  rank := 2
  shape := by constructor <;> first | decide | unfold K22ExpertCountBound; decide
  hr := by decide
  hen := by decide

theorem partial_pair :
    let env := Protocol.Examples.exampleEnv Protocol.Examples.writes
    DRF (runLaunch partialInput env) partialInput.mem ∧ ConflictRun partialInput env := by
  apply generated_drf_pair
  intro t j
  simp only [partialInput]
  omega

#axiomsClean generated_drf_pair
#axiomsClean missing_arrival
#axiomsClean partial_pair

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankPair
