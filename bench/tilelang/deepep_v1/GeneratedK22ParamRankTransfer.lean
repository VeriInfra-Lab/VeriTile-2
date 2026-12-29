import bench.tilelang.deepep_v1.GeneratedK22ParamPad

/-!
# K22 transfer for a symbolic single-executing-rank layout (#2597, list 88 (c1))

Unsigned. The fixed-row transfer's general lemmas on hand histories and
addresses apply unchanged. The reachability, block roster and ordered-pair
proofs below run on the selected rank's full grid. The generated barrier
counts are computed on its own 256-thread CTAs.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankTransfer
open VeriTile.Dist
open VeriTile.Bench.TileScaleDeepEPV1.Layout (LayoutParams)
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer

noncomputable abbrev launch (L : LayoutParams) (rank : Rank) (env : Dist.Launch Unit) :=
  k22PLaunch L rank (k22WEnvR env)

noncomputable abbrev initial (L : LayoutParams) (rank : Rank) (env : Dist.Launch Unit) :=
  k22PInitial L rank (k22WEnvR env)

abbrev reach (L : LayoutParams) (rank : Rank) (env : Dist.Launch Unit) (initH : DistState) :=
  K22Reach (k22WEnvR env) (k22PMem L L.numRanks rank) (k22PFull L rank) (k22PVals L)
    k22WCfg k22WClear L rank initH (initial L rank env)

def RaceReflect (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit) (initH : DistState) :
    Prop :=
  ∀ {s u}, reach L rank env0 initH
      ((Layout.k22Launch L rank {}).initial initH) s u →
    DataRace (launch L rank env0)
      s.history →
    DataRace (Layout.k22Launch L rank {}) u.history

def GenOnlyNoRace (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit) (initH : DistState) :
    Prop :=
  K22NoRaceOn (k22WEnvR env0) (k22PMem L L.numRanks rank) (k22PFull L rank) (k22PVals L) k22WCfg k22WClear L rank
    initH ((Layout.k22Launch L rank {}).initial initH)
    (k22Extra L rank ∪ k22Cleared L rank)

/-- Transport hand-side order for two distinct generated segments. -/
def HBCarry (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit) (initH : DistState) : Prop :=
  ∀ {s u}, reach L rank env0 initH
      ((Layout.k22Launch L rank {}).initial initH) s u →
    ∀ {bs : List (List Occurrence)} {i j i' j' : Nat} {x y y1 y2 : Occurrence}
      {bi bj : List Occurrence} {q : Addr} {kx ky k1 k2 : AccessKind},
      handEvents u.history = bs.flatten → HistRel (K22Occ L rank) [] s.history bs →
      i < j → s.history[i]? = some x → s.history[j]? = some y → x.program? ≠ y.program? →
      x.access (k22φ L q) kx .plain → y.access (k22φ L q) ky .plain →
      bs[i]? = some bi → bs[j]? = some bj → y1 ∈ bi → y2 ∈ bj →
      i' < j' → u.history[i']? = some y1 → u.history[j']? = some y2 →
      y1.access q k1 .plain → y2.access q k2 .plain → (k1 = .store ∨ k2 = .store) →
      HB (Layout.k22Launch L rank {}) u.history q i' j' →
      HB (launch L rank env0)
        s.history (k22φ L q) i j

def RaceReflectHand (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit) (initH : DistState) :
    Prop :=
  ∀ {s u}, reach L rank env0 initH
      ((Layout.k22Launch L rank {}).initial initH) s u →
    ∀ {i j : Nat} {x y : Occurrence} {p : Addr} {k k' : AccessKind} {m m' : Mode}, i < j →
      s.history[i]? = some x → s.history[j]? = some y → x.access p k m → y.access p k' m' →
      (k.writes = Bool.true ∨ k'.writes = Bool.true) →
      ¬ HB (launch L rank env0)
        s.history p i j →
      p ∉ k22Extra L rank → p ∉ k22Cleared L rank →
      DataRace (Layout.k22Launch L rank {}) u.history

theorem k22P_raceReflectHand_of_carry (L : LayoutParams) (rank : Rank) (shape : K22PShape L) (env0 : Dist.Launch Unit)
    (initH : DistState) (hC : HBCarry L rank env0 initH) : RaceReflectHand L rank env0 initH := by
  intro s u hreach i j x y p k k' m m' hij hx hy hAx hAy hW hNoHB hE hCl
  have hrel := simReach_rel hreach
  obtain ⟨bs, hfl, hH⟩ := hrel.histSim
  obtain ⟨bi, hbi, hOi⟩ := histRel_get hH hx
  obtain ⟨bj, hbj, hOj⟩ := histRel_get hH hy
  simp only [List.nil_append] at hOi hOj
  obtain ⟨hm, hk, q1, y1, k1, hq1, hy1, hA1, hs1⟩ := mirror_of_access hOi hAx hE hCl
  obtain ⟨hm', hk', q2, y2, k2, hq2, hy2, hA2, hs2⟩ := mirror_of_access hOj hAy hE hCl
  subst hm hm' hq1
  obtain ⟨P1, P2, h12, hP1, hP2⟩ := flatten_getElem?_pair hij hbi hbj hy1 hy2
  rw [← hfl] at hP1 hP2
  obtain ⟨i', j', hij', hi', hj'⟩ :=
    sublist_getElem?_pair (List.filter_sublist (l := u.history)) h12 hP1 hP2
  obtain ⟨cs, hrun⟩ := hrel.handRun
  have hw1 := (k22Hand_access L rank {} initH hrun (List.mem_of_getElem? hi') hA1).2
  have hw2 := (k22Hand_access L rank {} initH hrun (List.mem_of_getElem? hj') hA2).2
  have hq := k22φ_written_inj L rank shape.h4.le shape.h8.le hw1 hw2 hq2
  subst hq
  have hst : k1 = .store ∨ k2 = .store := by
    rcases hk with rfl | rfl <;> rcases hk' with rfl | rfl
    · exact .inl (hs1 rfl)
    · exact .inl (hs1 rfl)
    · exact .inr (hs2 rfl)
    · simp [AccessKind.writes] at hW
  by_cases hprog : x.program? = y.program?
  · exfalso
    apply hNoHB
    obtain ⟨-, a, R, W, rfl, -⟩ := k22Occ_access hOi hAx
    exact .single ⟨_, y, hx, hy, hij, Or.inl ⟨a, rfl, hprog.symm⟩⟩
  · by_contra hnr
    apply hNoHB
    refine hC hreach hfl hH hij hx hy hprog hAx hAy hbi hbj hy1 hy2 hij' hi' hj' hA1 hA2 hst ?_
    by_contra hnhb
    refine hnr ⟨i', j', y1, y2, q1, k1, k2, .plain, .plain, hij', hi', hj', hA1, hA2, ?_,
      by simp [Mode.AtomicFor], hnhb⟩
    rcases hst with rfl | rfl <;> simp [AccessKind.writes]

theorem k22P_raceReflect_of_hand_genOnly (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit)
    (initH : DistState) (hR : RaceReflectHand L rank env0 initH)
    (hG : GenOnlyNoRace L rank env0 initH) : RaceReflect L rank env0 initH := by
  intro s u hreach hrace
  obtain ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, hAx, hAy, hW, -, hNoHB⟩ := hrace
  by_cases hg : p ∈ k22Extra L rank ∪ k22Cleared L rank
  · exact absurd (hG s u hreach i j x y p k k' m m' hij hx hy hAx hAy hW hg) hNoHB
  · rw [Set.mem_union, not_or] at hg
    exact hR hreach hij hx hy hAx hAy hW hNoHB hg.1 hg.2

theorem k22P_rosterAll (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit) (bx : Nat) :
    (k22WEnvR env0).roster (k22Phase (Layout.layoutCta rank bx)) =
      some (k22RosterOf (Layout.layoutCta rank bx)) ∧
    (k22RosterOf (Layout.layoutCta rank bx)).length = 256 ∧ (k22RosterOf (Layout.layoutCta rank bx)).Nodup ∧
    (∀ a ∈ k22RosterOf (Layout.layoutCta rank bx), ∃ g t, a = .thread (Layout.layoutCta rank bx) g t) ∧
    (k22WEnvR env0).initialCount (k22Phase (Layout.layoutCta rank bx)) = 0 ∧
    ∀ x : VeriTile.TileLang.Scale.ScaleArgs, (k22PFull L rank) x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t →
        x.threadAgent ∈ k22RosterOf (Layout.layoutCta rank bx) := by
  refine ⟨rfl, by simp [k22RosterOf], List.nodup_range.map fun t t' h => by injection h, ?_, rfl, ?_⟩
  · intro a ha
    obtain ⟨t, -, rfl⟩ := List.mem_map.mp ha
    exact ⟨_, _, rfl⟩
  · intro x hx g t hagt
    obtain ⟨bx', tx, -, -, htx, hta, -⟩ := k22PThreads_some hx
    have he := hagt.symm.trans hta
    simp only [Agent.thread.injEq] at he
    obtain ⟨-, rfl, rfl⟩ := he
    rw [hagt]
    exact List.mem_map.mpr ⟨_, List.mem_range.mpr htx, rfl⟩

theorem k22P_phase (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit) (initH : DistState)
    {u0 : Config Layout.K22PC} {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH u0 s u) (bx : Nat) :
    K22PhaseProgram (s.history.filterMap Occurrence.event?) (Layout.layoutCta rank bx)
      (k22RosterOf (Layout.layoutCta rank bx)) ∧
    K22RankRound (launch L rank env0)
      s.history (Layout.layoutCta rank bx) (k22RosterOf (Layout.layoutCta rank bx)) := by
  obtain ⟨hros, hlen, hnd, hthr, hinit, hm⟩ := k22P_rosterAll L rank env0 bx
  obtain ⟨sched, run⟩ := (simReach_runs hreach).1
  exact ⟨k22PhaseProgram_of_cut run
      (genK22C_startPhase (k22WEnvR env0) (k22PMem L L.numRanks rank) (k22PFull L rank) (vals := k22PVals L) k22WCfg
        k22WClear)
      (genK22C_cutPhase (k22WEnvR env0) (k22PMem L L.numRanks rank) (k22PFull L rank) (vals := k22PVals L) k22WCfg
        k22WClear (k22WalkSync_of_walkFacts (k22PFull L rank) k22WCfg k22WClear)
        (k22WalkG_noLoopHide k22WCfg k22WClear) hm hthr),
    genK22C_rankRound_generated (k22WEnvR env0) (k22PMem L L.numRanks rank) (k22PFull L rank) (vals := k22PVals L)
      k22WCfg k22WClear run hros hlen hnd hthr hinit hm⟩

/-- Two segments on opposite sides of one two-half barrier are ordered,
and observing the later count before the earlier count is impossible. -/
theorem k22P_rounds_hbR (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit) (initH : DistState)
    {u0 : Config Layout.K22PC} {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH u0 s u)
    {bx g t g' t' : Nat} {A B : Agent} (hA : A = .thread (Layout.layoutCta rank bx) g t)
    (hB : B = .thread (Layout.layoutCta rank bx) g' t') (hAm : K22Matched (k22PFull L rank) A)
    (hBm : K22Matched (k22PFull L rank) B) (m : Nat) {i j : Nat} {x y : Occurrence} (hij : i < j)
    (hx : s.history[i]? = some x) (hy : s.history[j]? = some y) (hpy : y.program? = some B)
    (p : Addr)
    (hcnt : ((∃ R W, x = .segment A R W) ∧ seenOf (s.history.take i) A ≤ 2 * m ∧
        2 * m + 2 ≤ seenOf (s.history.take j) B) ∨
      (2 * m + 2 ≤ seenOf (s.history.take i) A ∧ seenOf (s.history.take j) B ≤ 2 * m)) :
    HB (launch L rank env0)
      s.history p i j := by
  obtain ⟨-, -, -, -, -, hm⟩ := k22P_rosterAll L rank env0 bx
  obtain ⟨hp, Rr⟩ := k22P_phase L rank env0 initH hreach bx
  obtain ⟨hissA, hlA⟩ := genK22C_thread_countsR (k22WEnvR env0) (k22PMem L L.numRanks rank) (k22PFull L rank) k22WCfg
    k22WClear L rank initH hreach hp hA
  obtain ⟨hissB, hlB⟩ := genK22C_thread_countsR (k22WEnvR env0) (k22PMem L L.numRanks rank) (k22PFull L rank) k22WCfg
    k22WClear L rank initH hreach hp hB
  have hAm' : A ∈ k22RosterOf (Layout.layoutCta rank bx) := by
    obtain ⟨a, hth, rfl⟩ := hAm; exact hm a hth _ _ hA
  have hBm' : B ∈ k22RosterOf (Layout.layoutCta rank bx) := by
    obtain ⟨a, hth, rfl⟩ := hBm; exact hm a hth _ _ hB
  rcases hcnt with ⟨⟨R, W, rfl⟩, hi, hj⟩ | ⟨hi, hj⟩
  · obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissB hlB (m := m) (j := j) (by omega)
    have hn := k22_seen_of_return Rr hp hlA hret hAm'
    have hBef := k22_beforeRound_of_seen hp hissA hlA (m := m) hx hi hn
    exact Rr.hb p hAm' hBm' hx rfl hBef hy hpy ⟨w, hw, hret⟩
  · exfalso
    obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissA hlA (m := m) (j := i) (by omega)
    have hn := k22_seen_of_return Rr hp hlB hret hBm'
    have := seenOf_take_mono s.history B (show w ≤ j by omega)
    omega

theorem k22P_thrInv (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit) (initH : DistState)
    {u0 : Config Layout.K22PC} {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH u0 s u) : K22ThrInv (k22PFull L rank) s :=
  simReach_inv (fun x => K22ThrInv (k22PFull L rank) x)
    (fun _ hx st => k22ThrInv_step (k22WEnvR env0) (k22PMem L L.numRanks rank) (k22PFull L rank) k22WCfg k22WClear hx st)
    (k22ThrInv_initial _ _ _ _ _ _ _) hreach

theorem k22P_seg_mid_empty (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit)
    (initH : DistState) {u0 : Config Layout.K22PC}
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH u0 s u)
    {bx tx i : Nat} {R W : Set Addr}
    (hx : s.history[i]? = some (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx) R W))
    (hc : seenOf (s.history.take i) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
      2 * k22J L bx + 1) : R = ∅ ∧ W = ∅ := by
  obtain ⟨t, th, pc, hrt, hth, hpc, hR', hW'⟩ :=
    simReach_segment_origin hreach (by simp [Launch.initial]) hx
  have hRt : K22SimRel k22WCfg k22WClear L rank initH t th := simReach_rel hrt
  have hI := k22P_thrInv L rank env0 initH hrt
  have hT := hRt.pcSim (Layout.layoutCta rank bx) tx
  rw [hpc] at hT
  rcases hT with ⟨h0, -⟩ | ⟨bx', body, hcta, hcs, hs⟩
  · cases h0
  · rw [hth, hc] at hs
    have hb : bx' = bx := by simp [Layout.layoutCta] at hcta; omega
    subst hb
    generalize th.pc (.thread (Layout.layoutCta rank bx') 0 tx) = hcur at hcs hs
    obtain ⟨-, -, -, -, h5, -, -, -, h9, -⟩ := hs
    cases hcs with
    | start p hp => have := h9 p rfl rfl; omega
    | betweenHalves p hu hc0 hpend hterm hrest hn hph hh =>
      obtain ⟨a, hta, hag⟩ : K22Matched (k22PFull L rank) (.thread (Layout.layoutCta rank bx') (tx / 32) tx) := by
        by_contra hnm; exact (hI _ hnm).1 p hpc
      rw [← hag] at hR' hW'
      obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := k22WEnvR env0) (σ := k22PMem L L.numRanks rank)
        (vals := k22PVals L) (cfg := k22WCfg) (clearCfg := k22WClear) hta (p := p)
        (.inr (by simp [hc0, VeriTile.TileLang.Macro.anyNestedList]))
      rw [hseg] at hR' hW'
      obtain ⟨hrd, hwr⟩ := VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.Nested.program_segment_nil
        _ _ _ hc0 hpend t.mem
      exact ⟨hR'.trans hrd, hW'.trans hwr⟩
    | afterExpBarrier p hpend hterm hph => have := h5 p rfl rfl; omega
    | afterBarrier p hp => have := h5 p rfl rfl; omega

theorem k22P_return_event (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit)
    (initH : DistState) {u0 : Config Layout.K22PC}
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH u0 s u)
    {bx g tx w : Nat} {e : Emission}
    (hxw : s.history[w]? = some (.issued (.thread (Layout.layoutCta rank bx) g tx) e))
    (hsw : seenOf (s.history.take w) (.thread (Layout.layoutCta rank bx) g tx) =
      2 * k22J L bx + 1) :
    e.event = VeriTile.TileLang.Scale.SyncCut.half (Layout.layoutCta rank bx) 256
      (2 * k22J L bx + 1) := by
  obtain ⟨hp, -⟩ := k22P_phase L rank env0 initH hreach bx
  obtain ⟨hiss, hl⟩ := genK22C_thread_countsR (k22WEnvR env0) (k22PMem L L.numRanks rank) (k22PFull L rank) k22WCfg
    k22WClear L rank initH hreach hp rfl
  obtain ⟨hact, hph⟩ := hiss w e hxw
  obtain ⟨xr, hxr, -, hev⟩ := hp.returnAt hxw rfl (by simp [Occurrence.event?, hact]) hph
    (by rw [← hl, hsw])
  rw [hxw] at hxr
  cases hxr
  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
  exact hev.2

theorem k22P_store_count (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit)
    (initH : DistState) {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH ((Layout.k22Launch L rank {}).initial initH) s u)
    {bs : List (List Occurrence)} (hfl : handEvents u.history = bs.flatten)
    (hH : HistRel (K22Occ L rank) [] s.history bs)
    {bx tx i : Nat} {R W : Set Addr} {p : Addr} {bi : List Occurrence} {e1 : Emission}
    (hx : s.history[i]? = some (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx) R W))
    (hp : p ∈ R ∨ p ∈ W) (hbi : bs[i]? = some bi)
    (hy1 : Occurrence.issued (.thread (Layout.layoutCta rank bx) 0 tx) e1 ∈ bi)
    (hr1 : k22EvRank e1.event < 3) :
    seenOf (s.history.take i) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) ≤
      2 * k22J L bx := by
  by_contra hlt
  rcases Nat.lt_or_ge (seenOf (s.history.take i) (.thread (Layout.layoutCta rank bx) (tx / 32) tx))
    (2 * k22J L bx + 2) with h1 | h2
  · obtain ⟨rfl, rfl⟩ := k22P_seg_mid_empty L rank env0 initH hreach hx (by omega)
    simp at hp
  · obtain ⟨w, e, hw, hxw, hsw⟩ := seenOf_reach (n := 2 * k22J L bx + 1)
      (show _ < seenOf (s.history.take i) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) by omega)
    have hev := k22P_return_event L rank env0 initH hreach hxw hsw
    obtain ⟨bw, hbw, hOw⟩ := histRel_get hH hxw
    obtain ⟨e', rfl, hr'⟩ := k22Occ_return_block (by simpa using hOw) hev
    obtain ⟨P1, P2, h12, hP1, hP2⟩ :=
      flatten_getElem?_pair hw hbw hbi (List.mem_singleton_self _) hy1
    rw [← hfl] at hP1 hP2
    obtain ⟨i', j', hij', hi', hj'⟩ :=
      sublist_getElem?_pair (List.filter_sublist (l := u.history)) h12 hP1 hP2
    obtain ⟨cs, hrun⟩ := (simReach_rel hreach).handRun
    have := k22Hand_rank_mono L rank {} initH hrun hij' hi' hj'
    omega

def NoEarlyFinish (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit) (initH : DistState) :
    Prop :=
  ∀ {s u}, reach L rank env0 initH
      ((Layout.k22Launch L rank {}).initial initH) s u →
    ∀ {bx tx : Nat}, K22Matched (k22PFull L rank) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) →
      s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = none →
      2 * k22J L bx + 2 ≤ seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx)

theorem k22P_post_hand (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit)
    (initH : DistState) {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH ((Layout.k22Launch L rank {}).initial initH) s u)
    {bx tx : Nat} {e2 : Emission}
    (hy2 : Occurrence.issued (.thread (Layout.layoutCta rank bx) 0 tx) e2 ∈ u.history)
    (hr2 : k22EvRank e2.event = 4) :
    s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = none ∨
      seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
        2 * k22J L bx + 2 := by
  have hRs : K22SimRel k22WCfg k22WClear L rank initH s u := simReach_rel hreach
  obtain ⟨cs, hrun⟩ := hRs.handRun
  obtain ⟨-, -, hRd, hWt⟩ := k22HandRankInv_run L rank {} initH hrun
  have hwait : ∀ e' es hk, u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.waiting e' es hk) →
      k22EvRank e'.event ≤ 3 → False := by
    intro e' es hk h he'
    obtain ⟨bx2, tx2, pc2, -, hn2, hle⟩ := hWt _ e' es hk h
    have := (k22Next_rank L rank {} hn2).1
    have := hle e2 hy2
    omega
  have hT := hRs.pcSim (Layout.layoutCta rank bx) tx
  rcases hT with ⟨h0, -⟩ | ⟨bx', body, hcta, hcs, hs⟩
  · exact .inl h0
  · have hb : bx' = bx := by simp [Layout.layoutCta] at hcta; omega
    subst hb
    generalize hgc : s.pc (.thread (Layout.layoutCta rank bx') (tx / 32) tx) = gc at hcs hs
    generalize hhc : u.pc (.thread (Layout.layoutCta rank bx') 0 tx) = hc at hcs hs
    obtain ⟨-, -, -, -, h5, -⟩ := hs
    cases hcs with
    | start p hp =>
      have := hRd _ _ hhc e2 hy2; rw [k22PCRank_start] at this; omega
    | atClearBarrier e gk k hk he =>
      have := hRd _ _ hhc e2 hy2; rw [k22PCRank_start] at this; omega
    | atBarrier e e' gk hk ha hev =>
      exfalso
      obtain ⟨k, -, -, hh⟩ := hev
      refine hwait e' [] hk hhc ?_
      rw [hh]; split_ifs <;> simp [k22EvRank]
    | betweenHalves p hu hc0 hpend hterm hrest hn hph hh =>
      exfalso
      rcases hh with hh | ⟨e', hk, hh, -, he'⟩
      · subst hh; have := hRd _ _ hhc e2 hy2; simp [k22PCRank] at this; omega
      · subst hh; exact hwait e' [] hk hhc (by rw [he']; simp [k22EvRank])
    | afterExpBarrier p hpend hterm hph => exact .inr (h5 p rfl rfl)
    | afterBarrier p hp => exact .inr (h5 p rfl rfl)
    | finished => exact .inl rfl

theorem k22P_seg_matched (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit)
    (initH : DistState) {u0 : Config Layout.K22PC}
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH u0 s u)
    {bx tx j : Nat} {R W : Set Addr}
    (hy : s.history[j]? = some (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx) R W)) :
    K22Matched (k22PFull L rank) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) := by
  obtain ⟨t, th, pc, hrt, -, hpc, -, -⟩ :=
    simReach_segment_origin hreach (by simp [Launch.initial]) hy
  by_contra hnm
  have hI := (k22P_thrInv L rank env0 initH hrt _ hnm).1
  have hRt : K22SimRel k22WCfg k22WClear L rank initH t th := simReach_rel hrt
  have hT := hRt.pcSim (Layout.layoutCta rank bx) tx
  rw [hpc] at hT
  rcases hT with ⟨h0, -⟩ | ⟨bx', body, -, hcs, -⟩
  · cases h0
  · generalize th.pc (.thread (Layout.layoutCta rank bx) 0 tx) = hcur at hcs
    cases hcs with
    | start p _ => exact hI p hpc
    | betweenHalves p hu hc0 hpend hterm hrest hn hph hh => exact hI p hpc
    | afterExpBarrier p hpend hterm hph => exact hI p hpc
    | afterBarrier p _ => exact hI p hpc

theorem k22P_load_count (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit)
    (initH : DistState) (hNF : NoEarlyFinish L rank env0 initH)
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH ((Layout.k22Launch L rank {}).initial initH) s u)
    {bs : List (List Occurrence)} (hfl : handEvents u.history = bs.flatten)
    (hH : HistRel (K22Occ L rank) [] s.history bs)
    {bx tx j : Nat} {R W : Set Addr} {p : Addr} {bj : List Occurrence} {e2 : Emission}
    (hy : s.history[j]? = some (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx) R W))
    (hp : p ∈ R ∨ p ∈ W) (hbj : bs[j]? = some bj)
    (hy2 : Occurrence.issued (.thread (Layout.layoutCta rank bx) 0 tx) e2 ∈ bj)
    (hr2 : k22EvRank e2.event = 4) :
    2 * k22J L bx + 2 ≤
      seenOf (s.history.take j) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) := by
  by_contra hlt
  rcases Nat.lt_or_ge (seenOf (s.history.take j) (.thread (Layout.layoutCta rank bx) (tx / 32) tx))
    (2 * k22J L bx + 1) with h1 | h2
  swap
  · obtain ⟨rfl, rfl⟩ := k22P_seg_mid_empty L rank env0 initH hreach hy (by omega)
    simp at hp
  have hmemU : Occurrence.issued (.thread (Layout.layoutCta rank bx) 0 tx) e2 ∈ u.history := by
    have : Occurrence.issued (.thread (Layout.layoutCta rank bx) 0 tx) e2 ∈ handEvents u.history := by
      rw [hfl]; exact List.mem_flatten.mpr ⟨bj, List.mem_of_getElem? hbj, hy2⟩
    exact (List.mem_filter.mp this).1
  have hall : 2 * k22J L bx + 2 ≤
      seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) := by
    rcases k22P_post_hand L rank env0 initH hreach hmemU hr2 with h0 | h0
    · exact hNF hreach (k22P_seg_matched L rank env0 initH hreach hy) h0
    · omega
  obtain ⟨w, e, hw, hxw, hsw⟩ := seenOf_reach (n := 2 * k22J L bx + 1)
    (j := s.history.length) (show 2 * k22J L bx + 1 <
      seenOf (s.history.take s.history.length) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) by
        rw [List.take_length]; omega)
  rcases Nat.lt_trichotomy w j with hwj | rfl | hjw
  · have := seenOf_take_mono s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
      (show w + 1 ≤ j by omega)
    rw [seenOf_take_succ hxw] at this
    simp [issuedBy] at this
    omega
  · rw [hy] at hxw; cases hxw
  · have hev := k22P_return_event L rank env0 initH hreach hxw hsw
    obtain ⟨bw, hbw, hOw⟩ := histRel_get hH hxw
    obtain ⟨e', rfl, hr'⟩ := k22Occ_return_block (by simpa using hOw) hev
    obtain ⟨P1, P2, h12, hP1, hP2⟩ :=
      flatten_getElem?_pair hjw hbj hbw hy2 (List.mem_singleton_self _)
    rw [← hfl] at hP1 hP2
    obtain ⟨i', j', hij', hi', hj'⟩ :=
      sublist_getElem?_pair (List.filter_sublist (l := u.history)) h12 hP1 hP2
    obtain ⟨cs, hrun⟩ := (simReach_rel hreach).handRun
    have := k22Hand_rank_mono L rank {} initH hrun hij' hi' hj'
    omega

/-- Distinct threads with a common hand cell and a write must be in the
same CTA with a count store before stage 3 and a reduction read at stage 4. -/
theorem k22P_hand_pair (L : LayoutParams) (rank : Rank) (shape : K22PShape L) {bx1 tx1 bx2 tx2 r1 r2 : Nat}
    {k1 k2 : AccessKind} {q : Addr}
    (ht1 : tx1 < 256) (ht2 : tx2 < 256)
    (h1 : K22AccCls L rank bx1 tx1 k1 q r1) (h2 : K22AccCls L rank bx2 tx2 k2 q r2)
    (hne : ¬ (bx1 = bx2 ∧ tx1 = tx2)) (hst : k1 = .store ∨ k2 = .store) :
    bx1 = bx2 ∧ ((r1 < 3 ∧ r2 = 4) ∨ (r1 = 4 ∧ r2 < 3)) := by
  have hE := shape.h4
  have hR := shape.h8
  have hT := shape.h256
  have he1 := L.expertCount_le_expertsPerSM bx1
  have he2 := L.expertCount_le_expertsPerSM bx2
  have hr1 := L.rankCount_le_ranksPerSM bx1
  have hr2 := L.rankCount_le_ranksPerSM bx2
  rw [hE] at he1 he2
  rw [hR] at hr1 hr2
  simp only [Layout.LayoutParams.expertBegin, Layout.LayoutParams.rankBegin, hE, hR, hT,
    K22AccCls] at h1 h2
  rcases h1 with ⟨rfl, rfl, i1, hq1 | hq1⟩ | ⟨rfl, rfl, ⟨c1, hq1 | hq1⟩ | ⟨t1, c1, htx1, hs1, hc1, hq1⟩⟩ |
      ⟨rfl, rfl, ⟨hs1, hc1, hq1⟩ | ⟨hs1, hc1, hq1⟩⟩ <;>
    rcases h2 with ⟨rfl, rfl, i2, hq2 | hq2⟩ | ⟨rfl, rfl, ⟨c2, hq2 | hq2⟩ | ⟨t2, c2, htx2, hs2, hc2, hq2⟩⟩ |
      ⟨rfl, rfl, ⟨hs2, hc2, hq2⟩ | ⟨hs2, hc2, hq2⟩⟩ <;>
    rw [hq1] at hq2 <;>
    simp only [Layout.shExpertAddr, Layout.shRankAddr, Layout.isTokenInRankAddr,
      Layout.numTokensPerExpertAddr, Layout.numTokensPerRankAddr, Layout.layoutCta, Addr.mk.injEq,
      Space.shared.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and, Nat.pair_eq_pair] at hq2 <;>
    (try simp at hq2) <;>
    (try simp at hst)
  all_goals first
    | (refine ⟨?_, ?_⟩; omega; decide)
    | (exfalso; exact hne ⟨hq2.1, hq2.2.1⟩)
    | (exfalso; obtain ⟨hq2a, hq2b⟩ := hq2; exact hne ⟨by omega, by omega⟩)
    | (exfalso; exact hne ⟨by omega, by omega⟩)

theorem k22P_seg_warp (L : LayoutParams) (rank : Rank) (env0 : Dist.Launch Unit)
    (initH : DistState) {u0 : Config Layout.K22PC}
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : reach L rank env0 initH u0 s u)
    {c : Cta} {g tx j : Nat} {R W : Set Addr}
    (hy : s.history[j]? = some (.segment (.thread c g tx) R W)) : g = tx / 32 := by
  obtain ⟨t, th, pc, hrt, -, hpc, -, -⟩ :=
    simReach_segment_origin hreach (by simp [Launch.initial]) hy
  obtain ⟨c', t', he⟩ := (simReach_rel hrt).pcDomG _ (by rw [hpc]; rfl)
  simp only [Agent.thread.injEq] at he
  obtain ⟨rfl, rfl, rfl⟩ := he
  rfl

/-- The stage order supplies the two counts for the generated barrier. -/
theorem k22P_hbCarry_of_noEarlyFinish (L : LayoutParams) (rank : Rank) (shape : K22PShape L) (env0 : Dist.Launch Unit)
    (initH : DistState) (hNF : NoEarlyFinish L rank env0 initH) : HBCarry L rank env0 initH := by
  intro s u hreach bs i j i' j' x y y1 y2 bi bj q kx ky k1 k2 hfl hH hij hx hy hprog hAx hAy hbi
    hbj hy1 hy2 hij' hi' hj' hA1 hA2 hst _
  obtain ⟨bi0, hbi0, hOi⟩ := histRel_get hH hx
  obtain ⟨bj0, hbj0, hOj⟩ := histRel_get hH hy
  rw [hbi] at hbi0
  rw [hbj] at hbj0
  cases hbi0
  cases hbj0
  simp only [List.nil_append] at hOi hOj
  obtain ⟨-, aX, RX, WX, rfl, hfX⟩ := k22Occ_access hOi hAx
  obtain ⟨-, aY, RY, WY, rfl, hfY⟩ := k22Occ_access hOj hAy
  have hpX : k22φ L q ∈ RX ∨ k22φ L q ∈ WX := by
    rcases hfX with ⟨-, h, -⟩ | ⟨-, h, -⟩
    · exact .inr h
    · exact .inl h
  have hpY : k22φ L q ∈ RY ∨ k22φ L q ∈ WY := by
    rcases hfY with ⟨-, h, -⟩ | ⟨-, h, -⟩
    · exact .inr h
    · exact .inl h
  obtain ⟨bxA, gA, txA, hpA, hSA⟩ := hOi
  obtain ⟨bxB, gB, txB, hpB, hSB⟩ := hOj
  simp only [Occurrence.program?, Option.some.injEq] at hpA hpB
  subst hpA hpB
  have hgA := k22P_seg_warp L rank env0 initH hreach hx
  have hgB := k22P_seg_warp L rank env0 initH hreach hy
  subst hgA hgB
  obtain ⟨e1, rfl, -⟩ := hSA.1 y1 hy1
  obtain ⟨e2, rfl, -⟩ := hSB.1 y2 hy2
  simp only [simAgent] at hy1 hy2 hi' hj' hA1 hA2
  obtain ⟨cs, hrun⟩ := (simReach_rel hreach).handRun
  obtain ⟨bx1, tx1, hag1, hc1⟩ :=
    k22Hand_cls L rank {} initH hrun (List.mem_of_getElem? hi') hA1
  obtain ⟨bx2, tx2, hag2, hc2⟩ :=
    k22Hand_cls L rank {} initH hrun (List.mem_of_getElem? hj') hA2
  simp only [Layout.layoutThread, Agent.thread.injEq] at hag1 hag2
  obtain ⟨hcA, -, rfl⟩ := hag1
  obtain ⟨hcB, -, rfl⟩ := hag2
  have hbA : bxA = bx1 := by simp [Layout.layoutCta] at hcA; omega
  have hbB : bxB = bx2 := by simp [Layout.layoutCta] at hcB; omega
  subst hbA hbB
  have hmA := k22P_seg_matched L rank env0 initH hreach hx
  have hmB := k22P_seg_matched L rank env0 initH hreach hy
  obtain ⟨-, -, ht1⟩ := k22PThreads_matched.1 hmA
  obtain ⟨-, -, ht2⟩ := k22PThreads_matched.1 hmB
  have hne : ¬ (bxA = bxB ∧ txA = txB) := by
    rintro ⟨rfl, rfl⟩; exact hprog rfl
  obtain ⟨rfl, hr⟩ := k22P_hand_pair L rank shape ht1 ht2 hc1 hc2 hne hst
  rcases hr with ⟨r1, r2⟩ | ⟨r1, r2⟩
  · have hcA := k22P_store_count L rank env0 initH hreach hfl hH hx hpX hbi hy1 r1
    have hcB := k22P_load_count L rank env0 initH hNF hreach hfl hH hy hpY hbj hy2 r2
    exact k22P_rounds_hbR L rank env0 initH hreach rfl rfl hmA hmB (k22J L bxA) hij hx hy rfl _
      (.inl ⟨⟨RX, WX, rfl⟩, hcA, hcB⟩)
  · have hcA := k22P_load_count L rank env0 initH hNF hreach hfl hH hx hpX hbi hy1 r1
    have hcB := k22P_store_count L rank env0 initH hreach hfl hH hy hpY hbj hy2 r2
    exact k22P_rounds_hbR L rank env0 initH hreach rfl rfl hmA hmB (k22J L bxA) hij hx hy rfl _
      (.inr ⟨hcA, hcB⟩)

variable {L : LayoutParams} {rank : Rank}

/-- The generated program cannot finish before both halves of its CTA's
last synchronization point. This concerns event counts on a matched chain,
and gives no scheduler or physical termination guarantee. -/
theorem k22P_noEarlyFinish (h : K22PShape L) (hr : rank < L.numRanks)
    (env : Dist.Launch Unit) (initH : DistState) :
    NoEarlyFinish L rank env initH := by
  intro s u hreach bx tx hm hnone
  have hw : L.numRanks < VeriTile.TileLang.Scale.int32Limit := by
    have := h.hnr
    unfold VeriTile.TileLang.Scale.int32Limit
    omega
  let σ := k22PMem L L.numRanks rank
  obtain ⟨hstartE, hstartR⟩ := k22P_startTables hr hw h.hg h.hT h.h4 h.hsm8 h.h8 h.hn
    (by have := h.hnr; omega) (fun _ => Bool.true) (k22WEnvR env) (σ := σ) rfl σ k22WCfg k22WClear
  exact (genK22C_reach_noEarlyFinish (k22WEnvR env) σ (k22PFull L rank) k22WCfg k22WClear
    ⟨rfl⟩ rfl rfl L rank initH h.h256 σ hstartE hstartR hreach hm).1 hnone

/-- No tensor in the write-name set designates any input cell. -/
theorem k22P_tensorsAvoid_topk (L : LayoutParams) (rank o : Nat) :
    K22TensorsAvoid (k22PFull L rank) ⟨.global rank, "topk_idx", o⟩ := by
  intro x hx n hn r hm hq
  obtain ⟨bx, tx, -, -, -, -, rfl⟩ := k22PThreads_some hx
  simp only [k22PArgs, k22PTens, List.mem_cons, Prod.mk.injEq,
    VeriTile.TileLang.Expr.Scalar.region.injEq, List.not_mem_nil, or_false] at hm
  rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · simp [k22WriteNames] at hn
  all_goals simp [regionSet] at hq

theorem k22P_genOnly_noRace (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState)
    (hEC : K22NoRaceOn (k22WEnvR env) (k22PMem L L.numRanks rank) (k22PFull L rank)
      (k22PVals L) k22WCfg k22WClear L rank initH ((Layout.k22Launch L rank {}).initial initH)
      (k22ExpCleared L rank)) :
    GenOnlyNoRace L rank env initH := by
  obtain ⟨hloc, -⟩ := k22P_localStep_pairs h hr hrng env initH
    (u0 := (Layout.k22Launch L rank {}).initial initH)
  have hp := k22P_rankPairPrems h hr env
  have hsh := k22_genOnly_noRace_rankShared _ _ _ _ _ _ ⟨rfl⟩ rfl rfl L rank h.h256 initH hloc hp
  refine k22_genOnly_noRace_of_classes ?_
    (k22_genOnly_noRace_topk _ _ _ _ _ _ _ _ _ _ (k22P_tensorsAvoid_topk L rank))
    (k22_genOnly_noRace_rankCleared _ _ _ _ _ _ ⟨rfl⟩ rfl rfl L rank h.h256 initH hloc hp) hEC
  refine K22NoRaceOn.mono (fun p hₚ => ?_) (hsh.union hEC)
  obtain ⟨bx, hb | hpad, hsp, -⟩ := hₚ
  · exact .inl ⟨bx, hb, hsp⟩
  · exact .inr (k22ExpPad_sub_expCleared _ _ hpad)

/-- Transfer of the hand launch's race freedom to the generated one. -/
theorem k22P_drf_of_generated_cells (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) (initH : DistState) (hG : GenOnlyNoRace L rank env initH) :
    DRF (launch L rank env) (k22PMem L L.numRanks rank) := by
  intro sched s hrun hrace
  obtain ⟨-, cs, u, hu, -, hreach⟩ := k22P_run h hr hrng env initH hrun
  have hN : NoEarlyFinish L rank env initH := k22P_noEarlyFinish h hr env initH
  have hC : HBCarry L rank env initH := k22P_hbCarry_of_noEarlyFinish L rank h env initH hN
  have hR : RaceReflectHand L rank env initH := k22P_raceReflectHand_of_carry L rank h env initH hC
  exact Layout.k22_drf L rank {} Layout.dl85CompilerBarrier_satisfiable initH cs u hu
    (k22P_raceReflect_of_hand_genOnly L rank env initH hR hG hreach hrace)

#axiomsClean k22P_noEarlyFinish
#axiomsClean k22P_genOnly_noRace
#axiomsClean k22P_drf_of_generated_cells

/-- Race freedom on the barrier-inserted generated launch for each executing
rank and symbolic sizes. Neither expert divisibility by four nor rank
divisibility by eight is required. The generated memory is the layout's
top-k tensor at the chosen rank and the default state elsewhere. -/
theorem k22P_generated_drf (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (env : Dist.Launch Unit) :
    DRF (launch L rank env) (k22PMem L L.numRanks rank) := by
  let σ := k22PMem L L.numRanks rank
  refine k22P_drf_of_generated_cells h hr hrng env σ (k22P_genOnly_noRace h hr hrng env σ ?_)
  exact k22P_noRace_expCleared _ _ _ _ k22WCfg k22WClear ⟨rfl⟩ rfl rfl L rank σ
    (k22P_localStep_pairs h hr hrng env σ (u0 := (Layout.k22Launch L rank {}).initial σ)).2

/-- On a layout with an expert, the race-free launch has a nonempty history.
This is only the first step, not a witness to a completed barrier round. -/
theorem k22P_drf_first_step (h : K22PShape L) (hr : rank < L.numRanks)
    (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31)
    (hen : 0 < L.numExperts) (env : Dist.Launch Unit) :
    ∃ s, Run (launch L rank env) (initial L rank env)
        [.agent (.thread (Layout.layoutCta rank 0) 0 0)] s ∧
      s.history ≠ [] ∧ ¬ DataRace (launch L rank env) s.history := by
  obtain ⟨s, hs, hn⟩ := k22P_start_step h hr hrng hen env
  exact ⟨s, .cons hs (.nil _), hn, k22P_generated_drf h hr hrng env _ _ (.cons hs (.nil _))⟩

/-- Nonzero rank and nonempty padding on both sides of the grid. -/
theorem k22P_drf_tail :
    let env := Protocol.Examples.exampleEnv Protocol.Examples.writes
    DRF (launch k22PTail 10 env) (k22PMem k22PTail k22PTail.numRanks 10) ∧
    ∃ s, Run (launch k22PTail 10 env) (initial k22PTail 10 env)
        [.agent (.thread (Layout.layoutCta 10 0) 0 0)] s ∧
      s.history ≠ [] ∧ ¬ DataRace (launch k22PTail 10 env) s.history := by
  have hrng : ∀ t j, -2^31 ≤ k22PTail.topkIdx t j ∧ k22PTail.topkIdx t j < 2^31 := by
    intro t j
    simp only [k22PTail]
    omega
  exact ⟨k22P_generated_drf k22PTail_shape (by decide) hrng _,
    k22P_drf_first_step k22PTail_shape (by decide) hrng (by decide) _⟩

#axiomsClean k22P_generated_drf
#axiomsClean k22P_drf_first_step
#axiomsClean k22P_drf_tail

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22ParamRankTransfer
