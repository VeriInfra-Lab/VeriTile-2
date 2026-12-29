import bench.tilelang.deepep_v1.GeneratedK22ParamDrf

/-!
# K22 all four expert columns, including padding (#2597)

Unsigned. The fixed launch has no inactive expert columns. On a partial
final block the old upper bound `k22Extra` permits a read or write of any
padding column. Here we sharpen both bounds before using the same
history classification and barrier order as the fixed grid.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout (K22BarrierCfg LayoutParams K22PC)

/-- Before the barrier every shared access by thread t is in row t.
The head reads only local cells. The loop adds global top-k reads. -/
private theorem sharedRow (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (h256 : L.threads = 256) (hB : K22ExpertCountBound L) (hEPS : L.expertsPerSM = 4)
    {bx t : Nat} {σ : DistState} {actor : Agent} {pc : Except String Cursor}
    (hk : K22ExpStartAt cfg clearCfg L rank threads bx t σ actor pc) {q : Addr}
    (hq : q ∈ (((genLaunchC env σL threads vals cfg clearCfg).program actor).segment pc).reads σ ∪
      (((genLaunchC env σL threads vals cfg clearCfg).program actor).segment pc).writes σ)
    {c : Cta} (hs : q.space = .shared c) :
    ∃ e < 4, q = φSh 4 (Layout.shExpertAddr rank bx t e) := by
  obtain ⟨a, p, ne, hth, rfl, hagt, ht, rfl, hctx, hkc, hstor, htodo, hsig, hpend, hf, hbx, heps,
    hne, hth256, hnt, hfi, hfj, htopk, hs0, hNE, hb, hner, hexp⟩ := hk
  rcases hq with hq | hq
  case inr =>
    rcases genK22C_expStart_writes env σL threads cfg clearCfg h he hr L rank hth hagt ht hctx hkc
      hstor htodo hsig hpend hf hbx heps hne hth256 hnt hfi hfj htopk hs0 h256 hB hEPS hNE hb hner
      hexp _ hq with ⟨c', t'', hl⟩ | hrow
    · rw [hs] at hl; cases hl
    · exact hrow
  obtain ⟨hcta, -⟩ := k22Worker_of_agent hagt
  have hag' : a.worker.agent = .thread a.worker.cta (t / 32) t := by
    rw [ScaleArgs.worker_agent, hagt, hcta]
  obtain ⟨g1, h1, g2, h2, -⟩ := genK22_expertSeg_handCounts cfg clearCfg L rank bx t (t / 32)
    a.worker ht hctx hkc hag' (k22Worker_tid a) (k22Worker_storage_ne a) (k22Worker_storage_exp a).1
    (k22Worker_storage_exp a).2 _ hf hbx heps hne hth256 hnt hfi hfj htopk h256 hB hEPS hNE hb hner
  obtain ⟨g1', h1', hb1, he1, -, -, hl1, hfx1, htx1, hsh1, hlb1, hle1, -, hm1⟩ :=
    genK22_lowHead8_ok cfg clearCfg ht a.worker hctx hkc hag' (k22Worker_tid a)
      (k22Worker_storage_ne a) _ hf hbx heps hne ⟨by omega, hb⟩ hner
  cases h1.symm.trans h1'
  have hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true) := by
    rw [eval_expertGuard hb1 he1, decide_eq_true (lt_min (by omega) hexp)]
  have H := k22ExpLoopFrame_of_head (rank := rank) h256 ht hctx (k22Worker_tid a)
    (k22Worker_storage_exp a).1 (k22Worker_storage_exp a).2 hnt hth256 hfi hfj htopk hb1 he1 hl1
    hfx1 htx1 hsh1 hlb1 hle1 hm1
  have hloc : K22ExpLocal g1 := by
    rintro n r (rfl | rfl) hl
    · rw [hlb1] at hl; cases hl; exact k22Var_local _ _
    · rw [hle1] at hl; cases hl; exact k22Var_local _ _
  have hbase : (k22View a.worker.storage a.worker.cta a.worker.tid expShAlloc [256, 4]).base =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩ := by
    simp [k22View, expShAlloc, Allocation.addr, AllocForm.space, hcta, hstor]
  rw [(genLaunchC_program_nested hth
      (.inl (by rw [hsig, htodo]; exact k22LowBody_noLoopHide cfg clearCfg t))).1,
    (genK22C_expSeg_segFp cfg clearCfg h he hr a.worker a.signalRegion p htodo hsig hpend σ h1 hg1
      h2).2] at hq
  rcases hq with hq | hq
  · obtain ⟨-, hr', hend⟩ := genK22C_expHead_fp cfg clearCfg a.worker hag' ht hctx hkc _ hs0
    have hl : q ∈ localCells := Set.union_subset hr'
      (valReads_sub (hend g1 h1) expertGuard (by decide +kernel)) hq
    obtain ⟨c', t', ht'⟩ := hl
    rw [hs] at ht'
    cases ht'
  · rcases (genK22_expSeg_fp cfg clearCfg (plan := k22Plan) H hloc (k22Worker_allocsScoped a)
      (σ := g1.memory) (fun _ _ => rfl)).2 hq with (hm | hm) | ⟨e, he', rfl⟩
    · obtain ⟨c', t', ht'⟩ := hm
      rw [hs] at ht'
      cases ht'
    · have hg := hm.1
      rw [hs] at hg
      cases hg
    · refine ⟨e, ?_, by rw [rowCell_shExp hbase L, k22φ_shExp_φSh]⟩
      have := (lt_min_iff.1 he').1
      omega

/-- A post-barrier write can only target a local cell or the global result.
In particular it cannot write any padding cell of the expert count buffer. -/
private theorem postNoWrite (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (hEPS : L.expertsPerSM = 4) {bx t : Nat} {σ : DistState} {actor : Agent}
    {pc : Except String Cursor} (hk : K22ExpPostAt cfg clearCfg L rank threads bx t σ actor pc) :
    ∀ q ∈ (((genLaunchC env σL threads vals cfg clearCfg).program actor).segment pc).writes σ,
      q ∉ k22ExpCleared L rank := by
  obtain ⟨a, p, hth, rfl, rfl, hctx, hpin, hvb, hve⟩ := hk
  rintro q hw ⟨bx', t', col, hsm, ht, hc4, rfl⟩
  rcases genK22C_expPost_segWritesT env σL threads cfg clearCfg h he hr L rank hth hctx hEPS hpin hvb
    hve hw with hx | hg
  · obtain ⟨_, _, hl⟩ := hx
    simp [φSh_shExp] at hl
  · simp [φSh_shExp] at hg

/-- Classify each segment by the seen count at its origin. -/
private theorem columnOccurrence (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (vals : List (Name × Int)) (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) {u0 : Config K22PC}
    (hprem : K22ExpPairPrems env σ threads vals cfg clearCfg L rank initH u0)
    {f : Config (Except String Cursor)} {fh : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 f fh)
    {bx t n : Nat} {R W : Set Addr} (hsm : bx < L.smBegin)
    (hx : f.history[n]? = some (.segment (.thread (Layout.layoutCta rank bx) (t / 32) t) R W)) :
    (∃ a : ScaleArgs, threads a.threadAgent = some a ∧
      a.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t) ∧
    ((seenOf (f.history.take n) (.thread (Layout.layoutCta rank bx) (t / 32) t) = 0 ∧
        ∀ q ∈ R ∪ W, q ∈ k22ExpCleared L rank → ∃ e < 4, q = φSh 4 (Layout.shExpertAddr rank bx t e)) ∨
      (R = ∅ ∧ W = ∅) ∨
      (seenOf (f.history.take n) (.thread (Layout.layoutCta rank bx) (t / 32) t) = 2 ∧
        ∀ q ∈ W, q ∉ k22ExpCleared L rank)) := by
  obtain ⟨h256, hB, hEPS, -, hatS, hatP⟩ := hprem
  obtain ⟨x, xH, pc, hxr, hxh, hpc, hR1, hW1⟩ :=
    simReach_segment_origin hreach (by simp [Launch.initial]) hx
  have hk0 : k22J L bx = 0 := by simp [k22J, hsm]
  have hR := simReach_rel hxr
  have hS := k22Seen_of_rel hR (bx := bx) (tx := t) (by rw [hpc]; rfl)
  obtain ⟨body, hcs⟩ : ∃ body, CurSim L bx t body (Layout.layoutCta rank bx) (k22J L bx)
      (k22J L bx) (x.pc (.thread (Layout.layoutCta rank bx) (t / 32) t))
      (xH.pc (.thread (Layout.layoutCta rank bx) 0 t)) := by
    rcases hR.pcSim (Layout.layoutCta rank bx) t with ⟨h0, -⟩ | ⟨bx', body, hc, hcs, -⟩
    · rw [hpc] at h0; cases h0
    · have : bx' = bx := by simp [Layout.layoutCta] at hc; omega
      subst this
      exact ⟨body, hcs⟩
  rw [hpc] at hcs hS
  obtain ⟨q, rfl⟩ : ∃ q, pc = .ok q := by
    generalize xH.pc (.thread (Layout.layoutCta rank bx) 0 t) = hcur at hcs
    cases hcs <;> exact ⟨_, rfl⟩
  obtain ⟨a, hth, hagt⟩ := genK22C_thr_reach env σ threads cfg clearCfg L rank initH
    (k22ThrInv_initial env σ threads vals cfg clearCfg σ) hxr hpc
  refine ⟨⟨a, hth, hagt⟩, ?_⟩
  rw [← hxh]
  obtain ⟨-, -, -, -, hS5, -, -, -, hS9, -, -⟩ := hS
  generalize hu : xH.pc (.thread (Layout.layoutCta rank bx) 0 t) = hcur at hcs hS5 hS9
  cases hcs with
  | start _ _ =>
    refine .inl ⟨by have := hS9 q rfl rfl; omega, fun r hr' hown => ?_⟩
    rw [hR1, hW1] at hr'
    obtain ⟨b, i, e, -, -, -, rfl⟩ := hown
    exact sharedRow env σ threads cfg clearCfg h he hr L rank h256 hB hEPS
      (hatS hxr hsm hpc hu) hr' (c := Layout.layoutCta rank b) (by rw [φSh_shExp])
  | betweenHalves _ _ hcode hpend _ _ _ _ _ =>
    rw [← hagt, (genLaunchC_program_nested hth (.inr (by rw [hcode]; rfl))).1] at hR1 hW1
    obtain ⟨h1, h2⟩ := Nested.program_segment_nil a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hcode hpend x.mem
    exact .inr (.inl ⟨hR1.trans h1, hW1.trans h2⟩)
  | afterExpBarrier _ _ _ _ =>
    refine .inr (.inr ⟨by have := hS5 q rfl rfl; omega, fun r hr' => ?_⟩)
    rw [hW1] at hr'
    exact postNoWrite env σ threads cfg clearCfg h he hr L rank hEPS
      (hatP hxr hsm hpc hu) r hr'
  | afterBarrier _ _ =>
    refine .inr (.inr ⟨by have := hS5 q rfl rfl; omega, fun r hr' => ?_⟩)
    rw [hW1] at hr'
    exact postNoWrite env σ threads cfg clearCfg h he hr L rank hEPS
      (hatP hxr hsm hpc hu) r hr'

/-- No race on any of the expert clear cells of any symbolic launch
satisfying the pair premises. Two start occurrences in distinct threads
use different rows, and two post-barrier occurrences cannot conflict.
The mixed case uses round zero of the expert barrier. -/
theorem k22P_noRace_expCleared (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (vals : List (Name × Int)) (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) {u0 : Config K22PC}
    (hprem : K22ExpPairPrems env σ threads vals cfg clearCfg L rank initH u0) :
    K22NoRaceOn env σ threads vals cfg clearCfg L rank initH u0 (k22ExpCleared L rank) := by
  intro s u hreach i j x y p k k' m m' hij hx hy hAx hAy hW hp
  have hpo := hp
  obtain ⟨bx, t, col, hsm, -, hc4, hpq⟩ := hp
  have hsp : p.space = .shared (Layout.layoutCta rank bx) := by rw [hpq, φSh_shExp]
  obtain ⟨tx, R, W, rfl⟩ :=
    k22_genOnly_shared_agent env σ threads vals cfg clearCfg L rank initH u0 hreach hx hAx hsp
  obtain ⟨tx', R', W', rfl⟩ :=
    k22_genOnly_shared_agent env σ threads vals cfg clearCfg L rank initH u0 hreach hy hAy hsp
  by_cases htt : tx = tx'
  · subst htt
    exact .single ⟨_, _, hx, hy, hij, .inl ⟨_, rfl, by simp [Occurrence.program?]⟩⟩
  have acc : ∀ {A : Agent} {R W : Set Addr} {k : AccessKind} {md : Dist.Mode},
      (Occurrence.segment A R W).access p k md → p ∈ R ∪ W ∧ (k.writes = Bool.true → p ∈ W) := by
    intro A R W k md hacc
    cases k <;> cases md <;> simp only [Occurrence.access] at hacc
    · exact ⟨.inl hacc, fun hk => by simp [AccessKind.writes] at hk⟩
    · exact ⟨.inr hacc, fun _ => hacc⟩
  have row : ∀ {t' e : Nat}, e < 4 → p = φSh 4 (Layout.shExpertAddr rank bx t' e) → t' = t := by
    intro t' e he4 heq
    rw [hpq, φSh_shExp, φSh_shExp] at heq
    simp only [Addr.mk.injEq, true_and] at heq
    omega
  obtain ⟨hinit, members, hros, hlen, hnd, hthr, hm⟩ := hprem.2.2.2.1 bx hsm
  obtain ⟨⟨a, hth, hagt⟩, hkx⟩ :=
    columnOccurrence env σ threads vals cfg clearCfg h he hr L rank initH hprem hreach hsm hx
  obtain ⟨⟨a', hth', hagt'⟩, hky⟩ :=
    columnOccurrence env σ threads vals cfg clearCfg h he hr L rank initH hprem hreach hsm hy
  have HBr := fun hcnt => genK22C_reach_rounds_hb cfg clearCfg L rank env σ threads initH hreach
    hros hlen hnd hthr hinit hm hth hth' hagt hagt' 0 hij hx hy (by rw [hagt']; rfl) p hcnt
  rcases hkx with ⟨h0, hS⟩ | ⟨rfl, rfl⟩ | ⟨h2, hP⟩ <;>
    rcases hky with ⟨h0', hS'⟩ | ⟨rfl, rfl⟩ | ⟨h2', hP'⟩
  · obtain ⟨e, he4, he⟩ := hS p (acc hAx).1 hpo
    obtain ⟨e', he4', he'⟩ := hS' p (acc hAy).1 hpo
    exact absurd ((row he4 he).trans (row he4' he').symm) htt
  · exact absurd (acc hAy).1 (by simp)
  · exact HBr (.inl ⟨⟨R, W, by rw [hagt]⟩, by rw [hagt]; omega, by rw [hagt']; omega⟩)
  · exact absurd (acc hAx).1 (by simp)
  · exact absurd (acc hAx).1 (by simp)
  · exact absurd (acc hAx).1 (by simp)
  · exact HBr (.inr ⟨by rw [hagt]; omega, by rw [hagt']; omega⟩)
  · exact absurd (acc hAy).1 (by simp)
  · exfalso
    rcases hW with hk | hk
    · exact hP p ((acc hAx).2 hk) hpo
    · exact hP' p ((acc hAy).2 hk) hpo

/-- All inactive expert columns of the actual symbolic launch are
covered without a divisibility-by-four assumption. -/
theorem k22P_noRace_expPad {L : LayoutParams} {rank : Rank}
    (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState) {u0 : Config K22PC} :
    K22NoRaceOn (k22WEnvR env) (k22PMem L L.numRanks rank) (k22PFull L rank)
      (k22PVals L) k22WCfg k22WClear L rank initH u0 (k22ExpPad L rank) :=
  K22NoRaceOn.mono (k22ExpPad_sub_expCleared _ _)
    (k22P_noRace_expCleared _ _ _ _ k22WCfg k22WClear ⟨rfl⟩ rfl rfl _ _ _
      (k22P_localStep_pairs h hr hrng env initH (u0 := u0)).2)

/-- Last partial expert block, last thread, last column. On this
layout the padding class is inhabited. -/
theorem k22P_tail_pad :
    φSh 4 (Layout.shExpertAddr 10 8 255 3) ∈ k22ExpPad k22PTail 10 ∧
    ¬ 4 ∣ k22PTail.numExperts :=
  ⟨⟨8, 255, 3, by decide, by decide, by decide, by decide, rfl⟩, by decide⟩

#axiomsClean k22P_noRace_expCleared
#axiomsClean k22P_noRace_expPad
#axiomsClean k22P_tail_pad

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
