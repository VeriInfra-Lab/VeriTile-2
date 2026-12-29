import bench.tilelang.deepep_v1.GeneratedK22ParamBounds
import VeriTile.TileLang.Scale.StepScoped
import VeriTile.Dist.Protocol.Basic

/-!
# K22 symbolic launch at any one executing rank (#2597, list 88 (c1))

Unsigned. The execution world contains the participating rank. The table
runs only that rank, with all its expert and rank CTAs when the selector
is constantly true. This file proves launch-entry facts and a conditional local step. The union
of concurrent launches and the final-output simulation remain open.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout (K22BarrierCfg LayoutParams K22PC k22StartPC)

variable {L : LayoutParams} {world rank bx tx : Nat} {S : Nat → Bool}

/-- The values and the fixed names seen by the thread after dynamic binding. -/
theorem k22P_frame {σ : DistState} {f : Expr.Frame}
    (hf : (k22PArgs L world rank bx tx).toExecFrameDyn
      [(`num_tokens, .integer L.numTokens)] σ none = .ok f) :
    f.names = [(`bx, .integer bx)] ++ k22PTens L rank ++ k22PCaps L ++
      [(`num_tokens, .integer L.numTokens)] ∧
    f.fixed = (k22PTens L rank).map Prod.fst ++ [`bx] ++
      (k22PCaps L).map Prod.fst ++ [`num_tokens] := by
  obtain ⟨g, hg, hn, hx, -⟩ := toExecFrameDyn_spec hf
  obtain ⟨f₀, h₀, hn₀, hx₀, -⟩ := toExecFrameBound_spec hg
  unfold ScaleArgs.toExecFrame at h₀
  split at h₀
  · cases h₀
  · split at h₀
    · cases h₀
    · cases h₀
      exact ⟨by rw [hn, hn₀]; rfl, by rw [hx, hx₀]; rfl⟩

/-- The dynamic frame binds the selected rank’s global tensor views. Neither the input cells nor
the existence of a rank-segment run is assumed here. -/
theorem k22P_rankViews (ht : L.numTokens < int32Limit)
    {σ : DistState} {f : Expr.Frame}
    (hf : (k22PArgs L world rank bx tx).toExecFrameDyn
      [(`num_tokens, .integer L.numTokens)] σ none = .ok f) :
    K22RankViews L rank (k22PVals L) (k22PArgs L world rank bx tx) f := by
  obtain ⟨hn, hx⟩ := k22P_frame hf
  obtain ⟨m, nm, fx, fl⟩ := f
  simp only at hn hx
  subst hn hx
  refine ⟨⟨_, rfl, rfl, rfl, rfl⟩, ⟨_, rfl, rfl, rfl⟩,
    by
      rw [← k22PCaps_experts L]; rfl, k22PVals_dims ht, rfl, rfl,
    of_decide_eq_true rfl, ?_, rfl, rfl⟩
  intro n hn r hm
  change (n, Expr.Scalar.region r) ∈
    ([(`bx, .integer bx)] ++ k22PTens L rank ++ k22PCaps L ++
      [(`num_tokens, .integer L.numTokens)]) at hm
  simp [k22PTens, k22PCaps] at hm
  rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · exact fun q hq => .inr (.inr ⟨hq.1, hq.2⟩)
  all_goals simp [k22SegReadNames] at hn


/-- An in-bounds participating thread can bind its dynamic frame over
any launch memory with the advertised execution-world size. -/
theorem k22P_frame_ok (hr : rank < world) (hw : world < int32Limit)
    (hg : L.numSMs < int32Limit) (hb : bx < L.numSMs) (ht : tx < 256)
    {σ : DistState} (hσ : σ.numRanks = world) :
    ∃ f, (k22PArgs L world rank bx tx).toExecFrameDyn
      [(`num_tokens, .integer L.numTokens)] σ none = .ok f := by
  unfold ScaleArgs.toExecFrameDyn ScaleArgs.toExecFrameBound ScaleArgs.toExecFrame
  rw [k22PArgs_valid hr hw hg hb ht]
  have he : (k22PArgs L world rank bx tx).numRanks = σ.numRanks := hσ.symm
  simp only [Bool.not_true, Bool.false_eq_true, if_false, he, bne_self_eq_false]
  exact ⟨_, rfl⟩

/-- Every selected agent starts at the generated low-level body, with
the frame informed by the actual launch dimensions. -/
theorem k22P_start (hr : rank < world) (hw : world < int32Limit)
    (hg : L.numSMs < int32Limit) (hn : L.numTokens < int32Limit)
    (hs : S bx = Bool.true) (hb : bx < L.numSMs) (ht : tx < 256)
    (env : Dist.Launch Unit) {σ : DistState} (hσ : σ.numRanks = world)
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    ∃ f, (k22PArgs L world rank bx tx).toExecFrameDyn
        [(`num_tokens, .integer L.numTokens)] σ none = .ok f ∧
      (genLaunchC env σ (k22PThreads L world rank S) (k22PVals L) cfg clearCfg).start
        (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
          some (.ok (Cursor.start f (k22LowBody cfg clearCfg tx) [])) := by
  obtain ⟨f, hf⟩ := k22P_frame_ok hr hw hg hb ht hσ
  have h := genLaunchC_start_lowered env σ (k22PThreads L world rank S) (vals := k22PVals L)
    cfg clearCfg (loweredAllocs_all cfg) (k22PThreads_self hs hb ht)
    (evalQueryNat_tx (k22PArgs L world rank bx tx) rfl rfl ht)
  rw [k22PDims_eq L cfg hn, hf, k22PArgs_agent] at h
  exact ⟨f, hf, h⟩

/-- Initial simulation with the hand launch on the selected executing rank.
Every CTA of that rank is present. No CTA of any other rank starts. -/
theorem k22P_simRel_init (hr : rank < world) (hw : world < int32Limit)
    (hg : L.numSMs < int32Limit) (hn : L.numTokens < int32Limit)
    (hth : L.threads = 256) (env : Dist.Launch Unit) {σ : DistState} (hσ : σ.numRanks = world)
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (initH σ0 : DistState) :
    K22SimRel cfg clearCfg L rank initH
      ((genLaunchC env σ (k22PThreads L world rank fun _ => Bool.true)
        (k22PVals L) cfg clearCfg).initial σ0)
      ((Layout.k22Launch L rank {}).initial initH) := by
  refine genK22C_simRel_init env σ _ cfg clearCfg L rank initH σ0 ?_ ?_ ?_
  · intro a ha
    cases hT : k22PThreads L world rank (fun _ => Bool.true) a with
    | none => rw [genLaunchC_start_none env σ _ _ cfg clearCfg hT] at ha; cases ha
    | some x =>
      obtain ⟨bx, tx, -, -, -, rfl, -⟩ := k22PThreads_some hT
      exact ⟨_, _, rfl⟩
  · intro bx tx hb ht
    rw [hth] at ht
    obtain ⟨_, -, hs⟩ := k22P_start (S := fun _ => Bool.true) hr hw hg hn rfl hb ht
      env hσ cfg clearCfg
    exact ⟨_, hs, rfl⟩
  · intro c tx hout
    apply genLaunchC_start_none
    cases hT : k22PThreads L world rank (fun _ => Bool.true) (.thread c (tx / 32) tx) with
    | none => rfl
    | some x =>
      obtain ⟨bx, tx', -, hb, ht, he, -⟩ := k22PThreads_some hT
      obtain ⟨rfl, -, rfl⟩ := Agent.thread.inj he
      exact absurd ⟨bx, rfl, hb, by rw [hth]; exact ht⟩ hout


theorem k22PThreads_agent_eq {a : ScaleArgs}
    (h : k22PThreads L world rank S a.threadAgent = some a)
    (ha : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx) :
    a = k22PArgs L world rank bx tx ∧ S bx = Bool.true ∧ bx < L.numSMs ∧ tx < 256 := by
  obtain ⟨b, i, hs, hb, hi, rfl⟩ := k22PThreads_eq h
  rw [k22PArgs_agent] at ha
  obtain ⟨hc, -, rfl⟩ := Agent.thread.inj ha
  simp [Layout.layoutCta] at hc
  subst hc
  exact ⟨rfl, hs, hb, hi⟩

/-- Dynamic top-k names at every thread in the table, without selecting
a particular CTA, launch memory or cursor. -/
theorem k22P_topkNames (hn : L.numTokens < int32Limit)
    {a : ScaleArgs} {σ : DistState} {f : Expr.Frame} {cfg : K22BarrierCfg}
    (h : k22PThreads L world rank S a.threadAgent = some a)
    (hf : a.toExecFrameDyn ((genProgram cfg).launchDims (k22PVals L)) σ none = .ok f) :
    K22TopkNames L rank f := by
  obtain ⟨b, i, -, -, -, rfl⟩ := k22PThreads_eq h
  rw [k22PDims_eq L cfg hn] at hf
  unfold K22TopkNames
  rw [(k22P_frame hf).1]
  exact ⟨⟨_, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩

/-- The rank view premise for every CTA with a rank entry. -/
theorem k22P_hviews (hn : L.numTokens < int32Limit)
    {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg} {a : ScaleArgs} {f : Expr.Frame}
    (h : k22PThreads L world rank S a.threadAgent = some a)
    (hL : K22RankLaunchAt cfg clearCfg rank (k22PVals L)
      (k22PThreads L world rank S) a bx tx f) :
    K22RankViews L rank (k22PVals L) a f := by
  obtain ⟨b, i, -, -, -, rfl⟩ := k22PThreads_eq h
  obtain ⟨σ, -, -, -, hf, -⟩ := hL
  rw [k22PDims_eq L cfg hn] at hf
  exact k22P_rankViews hn hf

/-- Each initially ready cursor with a thread-table entry has scoped
names. Its tensor bases are global addresses at the executing rank. -/
theorem k22P_scoped_init (hr : rank < world) (hw : world < int32Limit)
    (hg : L.numSMs < int32Limit) (hn : L.numTokens < int32Limit)
    (S : Nat → Bool) (env : Dist.Launch Unit) {σ : DistState} (hσ : σ.numRanks = world)
    (σ₀ : DistState) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    K22ScopedCursors (k22PThreads L world rank S)
      ((genLaunchC env σ (k22PThreads L world rank S) (k22PVals L) cfg clearCfg).initial σ₀) := by
  intro actor a p hth hpc
  obtain ⟨b, i, hs, hb, hi, rfl, rfl⟩ := k22PThreads_some hth
  obtain ⟨f, hf, hstart⟩ := k22P_start hr hw hg hn hs hb hi env hσ cfg clearCfg
  change Option.map VeriTile.Dist.Cursor.ready _ = _ at hpc
  rw [hstart] at hpc
  cases hpc
  intro n r hm
  change (n, Expr.Scalar.region r) ∈ f.names at hm
  rw [(k22P_frame hf).1] at hm
  simp [k22PTens, k22PCaps] at hm
  rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    exact ViewName.visible_global _ _ _ _

/-- The signed-int32 checks required before the expert arrival.
The negative arithmetic bound matters even on an expert CTA because the
rank-index computation is evaluated at the head before branching. -/
theorem k22P_pinArgs (hn : L.numTokens < int32Limit) (he : L.expertsPerSM = 4)
    (he8 : L.smBegin * 8 ≤ 2^31) (hr : L.numRanks < int32Limit)
    {a : ScaleArgs} {σ : DistState} {f : Expr.Frame} {cfg : K22BarrierCfg}
    (h : k22PThreads L world rank S a.threadAgent = some a)
    (hf : a.toExecFrameDyn ((genProgram cfg).launchDims (k22PVals L)) σ none = .ok f)
    (ha : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hb : bx < L.smBegin) : K22PinArgs L rank a bx tx f := by
  obtain ⟨rfl, -, -, ht⟩ := k22PThreads_agent_eq h ha
  rw [k22PDims_eq L cfg hn] at hf
  refine ⟨L.numExperts, L.numRanks, rfl, rfl, ?_, rfl, ?_, ?_, ?_, ?_, ?_⟩
  · unfold K22NtpeInput
    rw [(k22P_frame hf).1]
    exact ⟨_, rfl, rfl, rfl⟩
  all_goals
    unfold LayoutParams.smBegin at he8 hb
    rw [he] at he8 hb
    unfold int32Limit at hr
    omega


/-- The two start tables from the actual generated initial PC. The signed
arithmetic bounds cover the eager head computations of both CTA kinds.
The expert and rank tails use ceil division, not exact multiples. -/
theorem k22P_startTables (hr : rank < world) (hw : world < int32Limit)
    (hg : L.numSMs < int32Limit) (hn : L.numTokens < int32Limit)
    (he : L.expertsPerSM = 4) (he8 : L.smBegin * 8 ≤ 2^31) (hr8 : L.ranksPerSM = 8)
    (hrp : 0 < L.numRanks) (hrb : L.numRanks + 8 < 2^31)
    (S : Nat → Bool) (env : Dist.Launch Unit) {σ : DistState} (hσ : σ.numRanks = world)
    (σ₀ : DistState) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    (∀ {b i : Nat} {a : ScaleArgs}, b < L.smBegin →
      k22PThreads L world rank S a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank b) (i / 32) i →
      ∃ f, ((genLaunchC env σ (k22PThreads L world rank S) (k22PVals L) cfg clearCfg).initial σ₀).pc
          a.threadAgent = some (.ready (.ok (Cursor.start f (k22LowBody cfg clearCfg i) []))) ∧
        K22ExpLaunchAt cfg clearCfg L rank (k22PVals L) (k22PThreads L world rank S) a b i f) ∧
    (∀ {b i : Nat} {a : ScaleArgs}, L.smBegin ≤ b →
      k22PThreads L world rank S a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank b) (i / 32) i →
      ∃ f, ((genLaunchC env σ (k22PThreads L world rank S) (k22PVals L) cfg clearCfg).initial σ₀).pc
          a.threadAgent = some (.ready (.ok (Cursor.start f (k22LowBody cfg clearCfg i) []))) ∧
        K22RankLaunchAt cfg clearCfg rank (k22PVals L) (k22PThreads L world rank S) a b i f) := by
  have hlc := (k22PThreads_lowered L world rank S cfg hrp).2
  have hsme : L.smBegin = (L.numExperts + 3) / 4 := by
    simp [LayoutParams.smBegin, he]
  have hsms : L.numSMs = L.smBegin + (L.numRanks + 7) / 8 := by
    simp [LayoutParams.numSMs, LayoutParams.rankSMs, hr8]
  constructor <;> intro b i a hside hth ha
  all_goals
    obtain ⟨rfl, hs, hb, hi⟩ := k22PThreads_agent_eq hth ha
    obtain ⟨f, hf, hstart⟩ := k22P_start hr hw hg hn hs hb hi env hσ cfg clearCfg
    refine ⟨f, ?_, ?_⟩
    · change Option.map VeriTile.Dist.Cursor.ready _ = _
      rw [k22PArgs_agent, hstart]
      rfl
    have hfr : (k22PArgs L world rank b i).toExecFrameDyn
        ((genProgram cfg).launchDims (k22PVals L)) σ none = .ok f := by
      rw [k22PDims_eq L cfg hn]
      exact hf
    have hff : K22FrameFree (k22PArgs L world rank b i) := by
      unfold K22FrameFree
      exact of_decide_eq_true rfl
    have hhf : K22HeadNamesFree (k22PArgs L world rank b i) := by
      unfold K22HeadNamesFree
      exact of_decide_eq_true rfl
    obtain ⟨hname, hfix⟩ := k22P_frame hf
    obtain ⟨m, nm, fx, fl⟩ := f
    simp only at hname hfix
    subst hname hfix
  · refine ⟨σ, k22PBindings L, L.numExperts, hfr, rfl, hff, hlc, hhf, rfl, rfl,
      k22Worker_storage_shE _, ⟨of_decide_eq_true rfl, of_decide_eq_true rfl, rfl, rfl⟩,
      rfl, rfl, rfl, k22PVals_dims hn, rfl, rfl, rfl, ?_, ?_, ?_⟩ <;> omega
  · refine ⟨σ, k22PBindings L, L.numExperts, L.numRanks, hfr, rfl, hff, hlc, hhf, rfl, rfl,
      k22Worker_storage_shE _, k22Worker_storage_shR _,
      ⟨of_decide_eq_true rfl, of_decide_eq_true rfl, rfl, rfl⟩,
      rfl, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_⟩ <;> omega


/-- One execution world of the layout's size, with precisely the chosen
rank's CTAs. The other ranks do not execute. -/
abbrev k22PFull (L : LayoutParams) (rank : Rank) :=
  k22PThreads L L.numRanks rank fun _ => Bool.true

noncomputable abbrev k22PLaunch (L : LayoutParams) (rank : Rank) (env : Dist.Launch Unit) :=
  genLaunchC (k22WEnv env) (k22PMem L L.numRanks rank) (k22PFull L rank)
    (k22PVals L) k22WCfg k22WClear

noncomputable abbrev k22PInitial (L : LayoutParams) (rank : Rank) (env : Dist.Launch Unit) :=
  (k22PLaunch L rank env).initial (k22PMem L L.numRanks rank)

private theorem worldBound (h : K22PShape L) : L.numRanks < int32Limit := by
  have := h.hnr
  unfold int32Limit
  omega

/-- The generated/hand chain used below contains its initial pair for every
executing rank, including the final rank of an incomplete rank block. -/
theorem k22P_reach_initial (h : K22PShape L) (hr : rank < L.numRanks)
    (env : Dist.Launch Unit) (initH : DistState) :
    K22Reach (k22WEnv env) (k22PMem L L.numRanks rank) (k22PFull L rank) (k22PVals L)
      k22WCfg k22WClear L rank initH (k22PInitial L rank env)
      ((Layout.k22Launch L rank {}).initial initH)
      (k22PInitial L rank env) ((Layout.k22Launch L rank {}).initial initH) :=
  SimReach.init (k22P_simRel_init hr (worldBound h) h.hg h.hT h.h256 (k22WEnv env)
    (σ := k22PMem L L.numRanks rank) rfl k22WCfg k22WClear initH _)

/-- Scoping is maintained for ready cursors and waiting continuations.
This avoids the false ready-only preservation premise. -/
theorem k22P_reach_scoped (h : K22PShape L) (hr : rank < L.numRanks)
    (env : Dist.Launch Unit) (initH : DistState)
    {s : Config (Except String Cursor)} {u : Config K22PC}
    (hx : K22Reach (k22WEnv env) (k22PMem L L.numRanks rank) (k22PFull L rank) (k22PVals L)
      k22WCfg k22WClear L rank initH (k22PInitial L rank env)
      ((Layout.k22Launch L rank {}).initial initH) s u) :
    ScopedCursorsW (k22PFull L rank) s :=
  k22Reach_scopedW Nested.dl135StepScoped _ _ _ _ _ _ _ _ _ _ (k22PThreads_wf _ _ _ _)
    (fun a _ => k22Worker_allocsScoped a)
    (k22P_scoped_init hr (worldBound h) h.hg h.hT _ _ (σ := k22PMem L L.numRanks rank)
      rfl _ _ _) hx

/-- Symbolic counterpart of `k22WF_localStepR_pinnedQWB` with scoping and
lowering discharged. The clear-barrier memory frame and zero rows, plus
top-k preservation and the local step after the rank barrier, remain
explicit hypotheses. This does not yet establish a whole-run simulation. -/
theorem k22P_localStepR (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState)
    (hmemL : K22RankSegMemLoc (k22WEnv env) (k22PMem L L.numRanks rank) (k22PFull L rank)
      (k22PVals L) k22WCfg k22WClear L rank initH (k22PInitial L rank env)
      ((Layout.k22Launch L rank {}).initial initH))
    (hz : ∀ {s : Config (Except String Cursor)} {u : Config K22PC} {b i : Nat} {p : Cursor},
      K22Reach (k22WEnv env) (k22PMem L L.numRanks rank) (k22PFull L rank) (k22PVals L)
        k22WCfg k22WClear L rank initH (k22PInitial L rank env)
        ((Layout.k22Launch L rank {}).initial initH) s u → L.smBegin ≤ b →
      s.pc (.thread (Layout.layoutCta rank b) (i / 32) i) = some (.ready (.ok p)) →
      u.pc (.thread (Layout.layoutCta rank b) 0 i) = some (.ready (k22StartPC L b i)) →
      seenOf s.history (.thread (Layout.layoutCta rank b) (i / 32) i) = 2 →
      ∀ col < L.rankCount b, s.mem.cell (k22ShCell rank b i col) = .of .int 0)
    (hPRk : K22TopkCaseR (k22WEnv env) (k22PMem L L.numRanks rank) (k22PFull L rank)
      (k22PVals L) k22WCfg k22WClear L rank initH (k22PInitial L rank env)
      ((Layout.k22Launch L rank {}).initial initH) (K22PostCase L (L.smBegin ≤ ·)))
    (hPR : K22CaseStep (k22WEnv env) (k22PMem L L.numRanks rank) (k22PFull L rank)
      (k22PVals L) k22WCfg k22WClear L rank initH (k22PInitial L rank env)
      ((Layout.k22Launch L rank {}).initial initH) (K22PostCase L (L.smBegin ≤ ·))) :
    LocalStepR (k22PLaunch L rank env) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim k22WCfg k22WClear L rank) (K22Occ L rank)
      (k22PInitial L rank env) ((Layout.k22Launch L rank {}).initial initH) := by
  have hw := worldBound h
  let σ := k22PMem L L.numRanks rank
  have hscSW := genK22C_hscSW Nested.dl135StepScoped (k22WEnv env) σ (k22PFull L rank)
    (k22PVals L) k22WCfg k22WClear (k22PThreads_wf _ _ _ _) (fun a _ => k22Worker_allocsScoped a)
  obtain ⟨hstartE, hstartR⟩ := k22P_startTables hr hw h.hg h.hT h.h4 h.hsm8 h.h8 h.hn
    (by have := h.hnr; omega) (fun _ => Bool.true) (k22WEnv env) (σ := σ) rfl σ k22WCfg k22WClear
  have hctx : ∀ a : ScaleArgs, k22PFull L rank a.threadAgent = some a →
      a.worker.allocs = k22Allocs := by
    intro a ha
    obtain ⟨_, _, -, -, -, rfl⟩ := k22PThreads_eq ha
    rfl
  have hsc00 := scopedCursorsW_initial (k22P_scoped_init hr hw h.hg h.hT (fun _ => Bool.true)
    (k22WEnv env) (σ := σ) rfl σ k22WCfg k22WClear)
  intro s u c tx s' reach st
  exact genK22C_localStepR_initCasesRQWB (k22WEnv env) σ (k22PFull L rank)
    k22WCfg k22WClear ⟨rfl⟩ rfl rfl L rank initH σ h.h256 h.h8 h.h4 h.hTK h.hREb h.hB
    (k22WEnv_hinit env _ _ _ _ _ rank) (k22ThrInv_initial _ _ _ _ _ _ _) hstartE
    (fun a b => k22P_pinArgs h.hT h.h4 h.hsm8 hw a b) hstartR hctx
    (fun a _ => k22Worker_allocsScoped a) k22P_hmatch hscSW
    (k22PThreads_lowered L L.numRanks rank _ k22WCfg h.hn).2 hsc00
    (fun _ a _ => k22P_hviews h.hT a) hmemL hz hPRk (k22PMem_topk hrng)
    (k22P_topkNames h.hT) hPR reach st


/-- Changing only the launch memory's world size takes the real entry
point to a diagnostic before any instruction can execute. -/
theorem k22P_wrongWorld (h : K22PShape L) (hr : rank < L.numRanks)
    (hb : bx < L.numSMs) (ht : tx < 256) (env : Dist.Launch Unit)
    (other : Nat) (hne : L.numRanks ≠ other) :
    (genLaunchC (k22WEnv env) (k22PMem L other rank) (k22PFull L rank)
      (k22PVals L) k22WCfg k22WClear).start (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
        some (.error "ScaleArgs.numRanks differs from DistState.numRanks") := by
  have hs := genLaunchC_start_lowered (k22WEnv env) (k22PMem L other rank)
    (k22PFull L rank) (vals := k22PVals L) k22WCfg k22WClear (loweredAllocs_all k22WCfg)
    (k22PThreads_self rfl hb ht)
    (evalQueryNat_tx (k22PArgs L L.numRanks rank bx tx) rfl rfl ht)
  rw [k22PArgs_agent] at hs
  rw [hs]
  unfold ScaleArgs.toExecFrameDyn ScaleArgs.toExecFrameBound ScaleArgs.toExecFrame
  rw [k22PArgs_valid hr (worldBound h) h.hg hb ht]
  have hm : (k22PArgs L L.numRanks rank bx tx).numRanks ≠ (k22PMem L other rank).numRanks := hne
  simp only [Bool.not_true, Bool.false_eq_true, if_false, bne_iff_ne.mpr hm, if_true]
  rfl

/-- Rank 10 of 11, in the last (partial) rank CTA, thread 255.
The same thread at rank zero has no entry, and the old one-rank memory
cannot be substituted for the selected rank's execution world. -/
theorem k22P_lastRank_fixture :
    let env := Protocol.Examples.exampleEnv Protocol.Examples.writes
    let l := k22PLaunch k22PTail 10 env
    let a := Agent.thread (Layout.layoutCta 10 10) 7 255
    (∃ p, l.start a = some (.ok p) ∧ p.todo = k22LowBody k22WCfg k22WClear 255) ∧
    l.start (.thread (Layout.layoutCta 0 10) 7 255) = none ∧
    (genLaunchC (k22WEnv env) (k22PMem k22PTail 1 10) (k22PFull k22PTail 10)
      (k22PVals k22PTail) k22WCfg k22WClear).start a =
        some (.error "ScaleArgs.numRanks differs from DistState.numRanks") := by
  let env := Protocol.Examples.exampleEnv Protocol.Examples.writes
  have hr : 10 < k22PTail.numRanks := by decide
  have hb : 10 < k22PTail.numSMs := by decide
  obtain ⟨f, -, hs⟩ := k22P_start (S := fun _ => Bool.true) hr (worldBound k22PTail_shape)
    k22PTail_shape.hg k22PTail_shape.hT rfl hb (by decide : 255 < 256)
    (k22WEnv env) (σ := k22PMem k22PTail k22PTail.numRanks 10) rfl k22WCfg k22WClear
  exact ⟨⟨_, hs, rfl⟩, genLaunchC_start_none _ _ _ _ _ _ rfl,
    k22P_wrongWorld k22PTail_shape hr hb (by decide : 255 < 256) env 1 (by decide)⟩

#axiomsClean k22P_startTables
#axiomsClean k22P_reach_initial
#axiomsClean k22P_reach_scoped
#axiomsClean k22P_localStepR
#axiomsClean k22P_wrongWorld
#axiomsClean k22P_lastRank_fixture

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
