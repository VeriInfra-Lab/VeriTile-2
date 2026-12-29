import bench.tilelang.deepep_v1.GeneratedK22ParamCorrect

/-! # K22 local scratch refutes the literal generated frame (#2597)

Unsigned candidate control. The existing `GenK22Post` frame exempts
shared cells but also requires unchanged thread-local scratch. On the
symbolic launch, evaluating `rank_end_idx[0]` on entry to a rank
thread's last segment yields an integer. The cell starts as a
real-valued default cell. Only the sum and the global result are in the
final segment's write bound. Local ownership preserves this changed slot
after the thread finishes. This concerns the frame alone, independently
of the output conversion or the numerical correctness of the three arrays.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamLocalFrame
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale Lean
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open VeriTile.Bench.TileScaleDeepEPV1.Layout (K22PC)
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamCorrect
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankTransfer
open private rank_facts from bench.tilelang.deepep_v1.GeneratedK22ParamCorrect
open private lookupView read from VeriTile.TileLang.DSL.Expr

variable {tk : Input} {env : Dist.Launch Unit} {bx tx : Nat}

private abbrev pcType := Except String Scale.Cursor
private abbrev actor (tk : Input) (bx tx : Nat) := Agent.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx
private abbrev mem (tk : Input) := k22PMem tk.L tk.L.numRanks tk.rank
private abbrev slot (tk : Input) (bx tx : Nat) :=
  (k22LocalVar (Layout.layoutCta tk.rank bx) tx `rank_end_idx).base
private abbrev tracePair (tk : Input) (env : Dist.Launch Unit) :=
  reach tk.L tk.rank env (mem tk) ((Layout.k22Launch tk.L tk.rank {}).initial (mem tk))

private theorem good {s : Config pcType} {u : Config K22PC} (hr : tracePair tk env s u) :
    K22RunInv k22WCfg k22WClear tk.L tk.rank (mem tk) (k22PFull tk.L tk.rank) s := by
  apply K22RunInvW.toRunInv
  exact ⟨⟨_, simReach_rel hr⟩, k22P_reach_scoped tk.h tk.hr (k22WEnvR env) (mem tk) hr⟩

/-- The last ready step occurs after the return of the final barrier. -/
private theorem cursor {s : Config pcType} {u : Config K22PC}
    (hr : tracePair tk env s u)
    (hp : s.pc (actor tk bx tx) ≠ none)
    (hwait : ∀ e tl k, s.pc (actor tk bx tx) ≠ some (.waiting e tl k))
    (hs : 2 * k22J tk.L bx + 2 ≤ seenOf s.history (actor tk bx tx)) :
    ∃ p, s.pc (actor tk bx tx) = some (.ready (.ok p)) ∧
      u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (afterWaitPC tk.L bx tx)) := by
  have hT := (simReach_rel hr).pcSim (Layout.layoutCta tk.rank bx) tx
  rcases hT with ⟨h, -⟩ | ⟨bx', body, he, hcur, hS⟩
  · exact (hp h).elim
  have he' : bx = bx' := by simpa [Layout.layoutCta] using he
  subst bx'
  generalize hu : u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = v at hcur hS
  unfold actor at hp hwait hs ⊢
  generalize hg : s.pc (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx) = w at hcur hS hwait hp
  cases hcur with
  | start p =>
    have h9 := hS.2.2.2.2.2.2.2.2.1 p rfl rfl
    omega
  | betweenHalves p _ _ _ _ _ _ _ hh =>
    have h3 := hS.2.2.1 p rfl hh
    omega
  | afterExpBarrier p | afterBarrier p => exact ⟨p, rfl, rfl⟩
  | atClearBarrier | atBarrier => exact (hwait _ _ _ rfl).elim
  | finished => exact (hp rfl).elim

private theorem initial_bad {p : Scale.Cursor}
    (hl : p.names.lookup `rank_end_idx = some (.region
      (k22LocalVar (Layout.layoutCta tk.rank bx) tx `rank_end_idx))) :
    Expr.eval (p.frame (mem tk)) (sc `rank_end_idx) ≠
      .ok (.integer (tk.L.rankBegin bx + tk.L.rankCount bx)) := by
  let r := k22LocalVar (Layout.layoutCta tk.rank bx) tx `rank_end_idx
  have hs : ∀ f' : Expr.Frame, Expr.subscripts f' [.atIndex (.integer 0)] = .ok [.point 0] := by
    intro f'
    simp [Expr.subscripts, Expr.eval, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have hl' : (p.frame (mem tk)).names.lookup `rank_end_idx = some (.region r) := hl
  simp only [sc, Expr.eval, lookupView, hl', hs, select_cell0 r rfl, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  have hz : (p.frame (mem tk)).memory.cell r.base = .real 0 := by
    change (k22PMem tk.L tk.L.numRanks tk.rank).cell (slot tk bx tx) = .real 0
    rfl
  have hd : r.dtype = .int := rfl
  simp only [hd, Nat.add_zero, hz]
  intro h
  cases h

/-- The final rank reduction excludes the rank-end slot from its writes. -/
private theorem avoid_last_write
    {s : Config pcType} {u : Config K22PC} {p : Scale.Cursor}
    (hr : tracePair tk env s u) (hsm : tk.L.smBegin ≤ bx)
    (hb : bx < tk.L.numSMs) (ht : tx < 256)
    (hp : s.pc (actor tk bx tx) = some (.ready (.ok p)))
    (hu : u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = some (.ready (afterWaitPC tk.L bx tx))) :
    slot tk bx tx ∉ (((launch tk.L tk.rank env).program (actor tk bx tx)).segment (.ok p)).writes s.mem ∧
    s.mem.cell (slot tk bx tx) ≠ (mem tk).cell (slot tk bx tx) := by
  obtain ⟨a, ha, hagt⟩ := (k22PThreads_matched (world := tk.L.numRanks) (S := fun _ => Bool.true)).mpr
    ⟨rfl, hb, ht⟩
  obtain ⟨hvb, hve, -⟩ := (rank_facts tk env (mem tk)).2 hr hsm hp hu
  have hpin := k22Seen_rankPostPin (simReach_rel hr) hsm hp hu
  have hTC := k22RankPostPin_fields hpin
  have hT := k22TailInv_of_rankPostPin tk.L tk.rank s.mem hagt hpin hvb hve
  constructor
  · obtain ⟨hb31, hc8, hcN⟩ := tk.h.hLb bx hsm hb
    obtain ⟨hcode, -, hfree⟩ := k22TailCur_code ⟨rfl⟩ rfl hTC
    change slot tk bx tx ∉ (((genLaunchC (k22WEnvR env) (mem tk) (k22PFull tk.L tk.rank)
      (k22PVals tk.L) k22WCfg k22WClear).program
        (.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx)).segment (.ok p)).writes s.mem
    rw [← hagt, (genLaunchC_program_nested ha (.inr hfree)).1]
    obtain ⟨-, hwr⟩ := Nested.program_segment_flat a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hfree
      hTC.2.2.1 s.mem
    rw [hwr, hcode]
    intro hw
    have hctx : a.worker.allocs = k22Allocs := by obtain ⟨_,_,_,_,_,rfl⟩ := k22PThreads_eq ha; rfl
    rcases (genK22C_tail_footprint k22WCfg k22WClear ⟨rfl⟩ rfl tk.L tk.rank a.worker hctx
      (k22Worker_tid a) (k22Worker_allocsScoped a) hb31 hc8 hcN ht hT).2 hw with hl | hg
    · rw [k22Var_eq_localVar] at hl
      have he := (k22LocalVar_mem_addr hl)
      have hq := congrArg Addr.region he
      exact (by decide : (⟨"rank_end_idx"⟩ : Triton.RegionName) ≠ ⟨"sum"⟩) hq
    · rw [Set.mem_setOf_eq] at hg
      cases hg
  · intro he
    obtain ⟨-, -, -, -, ns, hnames, hh⟩ := hpin
    obtain ⟨_, re, -, hl, -, rfl⟩ := hh.2.2.2.2.2.1
    have hlook : p.names.lookup `rank_end_idx =
        some (.region (k22LocalVar (Layout.layoutCta tk.rank bx) tx `rank_end_idx)) := by
      rw [hnames, lookup_cons_ne (by decide), lookup_cons_ne (by decide)]
      exact hl
    have hi : Expr.eval (p.frame (mem tk)) (sc `rank_end_idx) =
        Expr.eval (p.frame s.mem) (sc `rank_end_idx) :=
      eval_sc_cell0 (f := p.frame s.mem) (g := p.frame (mem tk)) (n := `rank_end_idx)
        hlook rfl rfl rfl he.symm
    exact initial_bad hlook (hi.trans hve)

/-- No other thread can overwrite the changed local after its owner exits. -/
private theorem slot_kept {s v : Config pcType} {u z : Config K22PC}
    (hr : tracePair tk env s u)
    (hdone : s.pc (actor tk bx tx) = none)
    (hseg : K22Reach (k22WEnvR env) (mem tk) (k22PFull tk.L tk.rank) (k22PVals tk.L)
      k22WCfg k22WClear tk.L tk.rank (mem tk) s u v z) :
    v.mem.cell (slot tk bx tx) = s.mem.cell (slot tk bx tx) := by
  induction hseg with
  | init => rfl
  | @next x y xh yh ch cs hx st hrun hR' ih =>
    have hx' := simReach_trans hr hx
    have hD := run_pc_none (simReach_runs hx).1.choose_spec hdone
    refine Eq.trans (step_localCell_frame st
      (show (slot tk bx tx).space = .local (Layout.layoutCta tk.rank bx) tx from rfl)
      (genK22C_localKeepStep_ch _ _ _ _ _ _ _ _ (good hx') st ?_)) ih
    intro g pc _ hp
    obtain ⟨c, t, he⟩ := (simReach_rel hx').pcDomG _ (by rw [hp]; rfl)
    cases he
    rw [show x.pc (actor tk bx tx) = none from hD] at hp
    cases hp

private theorem slot_changed {s : Config pcType} {sched : Schedule}
    (hrun : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (hc : Complete s) (hsm : tk.L.smBegin ≤ bx)
    (hb : bx < tk.L.numSMs) (ht : tx < 256) :
    s.mem.cell (slot tk bx tx) ≠ (mem tk).cell (slot tk bx tx) := by
  obtain ⟨-, _, u, -, -, hr⟩ := k22P_run tk.h tk.hr tk.hrng env (mem tk) hrun
  have hm : K22Matched (k22PFull tk.L tk.rank) (actor tk bx tx) :=
    k22PThreads_matched.mpr ⟨rfl, hb, ht⟩
  have hstart : (initial tk.L tk.rank env).pc (actor tk bx tx) ≠ none := by
    intro h
    have hs := k22P_noEarlyFinish tk.h tk.hr env (mem tk)
      (k22P_reach_initial tk.h tk.hr (k22WEnvR env) (mem tk)) hm h
    exact (Nat.not_succ_le_zero _ hs).elim
  obtain ⟨x, xh, ch, w, wh, cs, hx, hn, st, hhand, hw, hseg⟩ :=
    simReach_split (fun x => x.pc (actor tk bx tx) = none) hr (hc.1 _) hstart
  have hch := step_pc_changed st (by rw [hw]; exact Ne.symm hn)
  subst ch
  have hrw := SimReach.next hx st hhand (simReach_start_rel hseg)
  have hwait : ∀ e tl k, x.pc (actor tk bx tx) ≠ some (.waiting e tl k) := by
    intro e tl k hp
    obtain ⟨_, hy⟩ := step_waiting_ready hp st
    rw [hw] at hy
    contradiction
  have hs := k22P_noEarlyFinish tk.h tk.hr env (mem tk) hrw hm hw
  rcases step_seen_cases st (actor tk bx tx) with he | ⟨-, _, _, _, hpc⟩
  case inr => exact (hwait _ _ _ hpc).elim
  unfold actor at he
  rw [he] at hs
  obtain ⟨p, hp, hu⟩ := cursor hx hn hwait hs
  obtain ⟨hnw, hne⟩ := avoid_last_write hx hsm hb ht hp hu
  rw [slot_kept hrw hw hseg]
  intro hcell
  apply hne
  refine Eq.trans (Eq.symm (step_localCell_frame st
    (show (slot tk bx tx).space = .local (Layout.layoutCta tk.rank bx) tx from rfl)
    (genK22C_localKeepStep_ch _ _ _ _ _ _ _ _ (good hx) st ?_))) hcell
  intro g pc hag hat
  unfold actor at hag hp hnw
  cases hag
  rw [hp] at hat
  cases hat
  exact hnw

/-- Actual cell inequality on the first rank CTA, thread zero. -/
theorem rank_end_changed (tk : Input) (env : Launch Unit) {sched : Schedule}
    {s : Config (Except String Scale.Cursor)}
    (hrun : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (hc : Complete s) :
    let q := (k22LocalVar (Layout.layoutCta tk.rank tk.L.smBegin) 0 `rank_end_idx).base
    s.mem.cell q ≠ (k22PMem tk.L tk.L.numRanks tk.rank).cell q :=
  slot_changed (tk := tk) (tx := 0) hrun hc (le_refl _) tk.h.hSM (by decide)

/-- The literal frame fails on every complete run for the layout map
`k22φ` and every cell conversion. -/
theorem no_literal_frame (tk : Input) (env : Launch Unit) {sched : Schedule}
    {s : Config (Except String Scale.Cursor)}
    (hrun : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (hc : Complete s) (ψ : Triton.MemCell → Triton.MemCell) :
    ¬ GenK22Post tk.L tk.rank (k22φ tk.L) ψ (k22PMem tk.L tk.L.numRanks tk.rank) s := by
  intro post
  let p := slot tk tk.L.smBegin 0
  have hnot : ∀ q, Layout.IsK22WrittenAddr tk.L tk.rank q → p ≠ k22φ tk.L q := by
    intro q hq he
    have hs := (congrArg Addr.space he).trans (k22φ_space_region tk.L q).1
    rcases hq with ⟨_, _, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, _, rfl⟩ |
      ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, _, rfl⟩ <;> cases hs
  rcases post.2.2.2 p hnot with he | ⟨_, hs⟩
  · exact rank_end_changed tk env hrun hc he
  · cases hs

/-- Such a complete race-free run exists for every admissible symbolic input. -/
theorem completed_frame_counterexample (tk : Input) (env : Launch Unit) :
    ∃ sched s, Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s ∧ Complete s ∧
      ¬ DataRace (launch tk.L tk.rank env) s.history ∧
      ∀ ψ, ¬ GenK22Post tk.L tk.rank (k22φ tk.L) ψ (k22PMem tk.L tk.L.numRanks tk.rank) s := by
  obtain ⟨sched, s, hrun, hc, hnr⟩ := (k22P_progress tk.h tk.hr tk.hrng env).2.2.2
  exact ⟨sched, s, hrun, hc, hnr, no_literal_frame tk env hrun hc⟩

/-- Concrete instance with 257 tokens, 11 ranks and partial tiles. All
final barrier returns and the changed cell occur in the same run. -/
theorem tail_counterexample (env : Launch Unit) :
    ∃ sched s, Run (launch k22PTail 10 env) (initial k22PTail 10 env) sched s ∧
      Complete s ∧
      s.mem.cell ⟨.local (Layout.layoutCta 10 9) 0, "rank_end_idx", 0⟩ ≠
        (k22PMem k22PTail 11 10).cell ⟨.local (Layout.layoutCta 10 9) 0, "rank_end_idx", 0⟩ ∧
      (∀ ψ, ¬ GenK22Post k22PTail 10 (k22φ k22PTail) ψ (k22PMem k22PTail 11 10) s) ∧
      ∀ bx tx : Nat, bx < 11 → tx < 256 →
        ∃ (w : Nat) (e : Emission),
          s.history[w]? = some (.issued (.thread (Layout.layoutCta 10 bx) (tx / 32) tx) e) ∧
          e.event = SyncCut.half (Layout.layoutCta 10 bx) 256 (2 * k22J k22PTail bx + 1) := by
  have hrng : ∀ t j, -2^31 ≤ k22PTail.topkIdx t j ∧ k22PTail.topkIdx t j < 2^31 := by
    intro t j
    simp only [k22PTail]
    omega
  let tk : Input := ⟨k22PTail, 10, k22PTail_shape, by decide, hrng⟩
  obtain ⟨sched, s, run, hc, ret⟩ := k22P_tail_returns env
  have hslot := rank_end_changed tk env run hc
  rw [show tk.L.smBegin = 9 by change k22PTail.smBegin = 9; decide] at hslot
  exact ⟨sched, s, run, hc, hslot, no_literal_frame tk env run hc, ret⟩

#axiomsClean tail_counterexample
#axiomsClean rank_end_changed
#axiomsClean no_literal_frame
#axiomsClean completed_frame_counterexample

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamLocalFrame
