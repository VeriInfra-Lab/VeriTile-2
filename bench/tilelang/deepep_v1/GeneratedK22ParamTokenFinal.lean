import bench.tilelang.deepep_v1.GeneratedK22ParamTokenValue
import bench.tilelang.deepep_v1.GeneratedK22ParamFinish

/-! # K22 completed token flags (#2597)

Unsigned. These stores precede the rank reduction. Their unique writer
has a later segment of its own, so ownership alone does not establish
preservation. The matched history also bounds the writer's event count.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.ParamToken
open VeriTile.Dist VeriTile.TileLang
open Layout (LayoutParams K22PC)
open GeneratedK22ParamCorrect (Input)
open GeneratedK22ParamRankTransfer (launch initial reach k22P_noEarlyFinish k22P_store_count)
open GeneratedK22DrfTransfer
open ParamFinal (writer PC)
open private run_chain topk_stable waiting_half from bench.tilelang.deepep_v1.GeneratedK22ParamCorrect

variable {tk : Input} {env : Launch Unit} {initH : DistState} {s : Config PC}
    {u : Config K22PC} {bx tx : Nat}

/-- The hand address fixes both the writing thread and the pre-reduction phase. -/
private theorem token_class {L : LayoutParams} {r : Rank} (t : Fin L.numTokens)
    (d : Fin L.numRanks) {b i j : Nat}
    (h : K22AccCls L r b i .store (Layout.isTokenInRankAddr r t.val d.val) j) :
    b = L.smBegin + d.val / L.ranksPerSM ∧ i = t.val % L.threads ∧ j = 0 := by
  rcases h with ⟨h, -⟩ | ⟨-, rfl, ⟨col, h | h⟩ | ⟨t', col, ht, hb, hc, h⟩⟩ |
    ⟨-, -, ⟨_, _, h⟩ | ⟨_, _, h⟩⟩
  · cases h
  · cases h
  · cases h
  · have e := congrArg (fun a : Addr => Nat.unpair a.offset) h
    simp only [Layout.isTokenInRankAddr, Nat.unpair_pair, Prod.mk.injEq] at e
    have hb' := L.rank_unique hb (L.rank_bx_bounds d).1 hc (L.rank_col_lt_count d)
      (e.2.symm.trans (L.rank_decomp d).symm)
    exact ⟨hb'.1, by rw [e.1, ht], rfl⟩
  · exact False.elim ((by decide : ("is_token_in_rank" : Triton.RegionName) ≠
      "num_tokens_per_expert") (congrArg Addr.region h))
  · exact False.elim ((by decide : ("is_token_in_rank" : Triton.RegionName) ≠
      "num_tokens_per_rank") (congrArg Addr.region h))

private theorem writer_time
    (hr : reach tk.L tk.rank env initH
      ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u)
    (t : Fin tk.L.numTokens) (d : Fin tk.L.numRanks)
    {c : Cta} {lane : Nat} {R W : Set Addr} {pre : List Occurrence}
    (hh : s.history = pre ++ [.segment (.thread c (lane / 32) lane) R W])
    (hw : k22φ tk.L (Layout.isTokenInRankAddr tk.rank t.val d.val) ∈ W) :
    .thread c (lane / 32) lane =
      writer tk (tk.L.smBegin + d.val / tk.L.ranksPerSM) (t.val % tk.L.threads) ∧
    seenOf pre (.thread c (lane / 32) lane) ≤ 2 := by
  let q := Layout.isTokenInRankAddr tk.rank t.val d.val
  have hg : q.space = .global tk.rank := rfl
  have hq : Layout.IsK22WrittenAddr tk.L tk.rank q :=
    .inr (.inr (.inr (.inr ⟨_, _, t.isLt, d.isLt, rfl⟩)))
  have hi : s.history[pre.length]? = some (.segment (.thread c (lane / 32) lane) R W) := by
    rw [hh]; simp
  have h := simReach_rel hr
  obtain ⟨bs, hb, rel⟩ := h.histSim
  obtain ⟨ys, hy, hm⟩ := histRel_get rel hi
  have hn : k22φ tk.L q ∉ k22Cleared tk.L tk.rank := by
    intro hc
    obtain ⟨c, he⟩ : ∃ c, (k22φ tk.L q).space = .shared c :=
      hc.elim (fun z => k22RankCleared_shared _ _ z) (fun z => k22ExpCleared_shared _ _ z)
    rw [(k22φ_space_region _ _).1, hg] at he
    cases he
  obtain ⟨-, -, p, y, k, eq, mem, acc, st⟩ := mirror_of_access hm
    (k := .store) (m := .plain) hw (k22φ_written_not_extra _ _ hq) hn
  have ht : y ∈ handEvents u.history := by
    rw [hb]
    exact List.mem_flatten.mpr ⟨ys, List.mem_iff_getElem?.mpr ⟨pre.length, hy⟩, mem⟩
  have hu := (List.mem_filter.mp ht).1
  obtain ⟨_, run⟩ := h.handRun
  have hp := (k22Hand_access tk.L tk.rank {} initH run hu acc).2
  have he := k22φ_written_inj tk.L tk.rank (by rw [tk.h.h4]) (by rw [tk.h.h8]) hq hp eq
  subst p
  have hk := st rfl
  subst k
  obtain ⟨_, _, _, _, hooks⟩ := hm
  obtain ⟨e, rfl, -⟩ := hooks.1 y mem
  obtain ⟨b, t, hbt, hc⟩ := k22Hand_cls tk.L tk.rank {} initH run hu
    (q := q) (k := .store) (m := .plain) acc
  obtain ⟨hb', ht', hrank⟩ := token_class _ d hc
  obtain ⟨rfl, rfl⟩ := simAgent_inj (c' := Layout.layoutCta tk.rank b) (t' := t) hbt
  refine ⟨by rw [← hb', ← ht'], ?_⟩
  have hcnt := k22P_store_count tk.L tk.rank env initH hr hb rel hi (.inr hw) hy mem
    (by rw [hrank]; decide)
  rw [hh, List.take_left] at hcnt
  exact hcnt.trans (by unfold k22J; split <;> decide)

private theorem ready_two
    (hr : reach tk.L tk.rank env initH
      ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u)
    {pc : PC} (hp : s.pc (writer tk bx tx) = some (.ready pc))
    (hbx : tk.L.smBegin ≤ bx) (hl : 2 = seenOf s.history (writer tk bx tx)) :
    (∃ p, pc = .ok p) ∧
      u.pc (Layout.layoutThread tk.rank bx tx) = some (.ready (Layout.k22StartPC tk.L bx tx)) := by
  have hT := (simReach_rel hr).pcSim (Layout.layoutCta tk.rank bx) tx
  unfold writer at hp hl
  rw [hp] at hT
  rcases hT with ⟨h, -⟩ | ⟨bx', body, he, hcur, hS⟩
  · cases h
  have he' : bx = bx' := by simpa [Layout.layoutCta] using he
  subst bx'
  unfold Layout.layoutThread
  generalize hu : u.pc (.thread (Layout.layoutCta tk.rank bx) 0 tx) = v at hcur hS ⊢
  cases hcur with
  | start => exact ⟨⟨_, rfl⟩, rfl⟩
  | betweenHalves _ _ _ _ _ _ _ _ hh =>
    have he := hS.2.2.1 _ rfl hh
    omega
  | afterExpBarrier | afterBarrier =>
    have he := hS.2.2.2.2.1 _ rfl rfl
    rw [show k22J tk.L bx = 1 by simp [k22J, Nat.not_lt.mpr hbx]] at he
    omega

private theorem middle_store
    (hr : reach tk.L tk.rank env initH
      ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u)
    {pc : PC} (hp : s.pc (writer tk bx tx) = some (.ready pc))
    (hs : tk.L.smBegin ≤ bx) (hn : seenOf s.history (writer tk bx tx) = 2)
    {y : Config PC} (st : step (launch tk.L tk.rank env) s (.agent (writer tk bx tx)) y)
    (t : Fin tk.L.numTokens) (d : Fin tk.L.numRanks)
    (ht : t ∈ tk.L.stridedTokens tx) (hd : tk.L.rankBegin bx ≤ d.val)
    (he : d.val < tk.L.rankEnd bx) :
    y.mem.cell (k22φ tk.L (Layout.isTokenInRankAddr tk.rank t.val d.val)) =
      .of .bool (tk.L.specIsTokenInRank t d) := by
  obtain ⟨⟨p, rfl⟩, hand⟩ := ready_two (tk := tk) hr hp hs hn.symm
  have cells : K22TopkCells tk.L tk.rank s.mem :=
    ⟨fun i j => (topk_stable (tk := tk) hr _).trans
      ((k22PMem_topk (world := tk.L.numRanks) (rank := tk.rank) tk.hrng).1 i j), tk.hrng⟩
  rw [k22φ_tok]
  exact (k22P_token_reach_value tk.h tk.hr (k22WEnvR env) initH hr cells hs hp hand hn st
    t ht d hd he).2

/-- Once the thread is waiting at count two, its rank segment has run.
After the next event the same fact follows from the event count alone. -/
private def past (a : Agent) (x : Config PC) : Prop :=
  2 < seenOf x.history a ∨
  (seenOf x.history a = 2 ∧ ∃ e tl k, x.pc a = some (.waiting e tl k))

private theorem past_fire (hr : reach tk.L tk.rank env initH
    ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u)
    {y : Config PC} {a : Agent} {e tl k}
    (st : step (launch tk.L tk.rank env) s (.agent a) y)
    (hp : s.pc a = some (.waiting e tl k))
    (hy : past (writer tk bx tx) y) : past (writer tk bx tx) s := by
  by_cases ha : a = writer tk bx tx
  · subst a
    have ht := (waiting_half (tk := tk) hr hp).1
    subst tl
    cases st with
    | segment atPC => rw [hp] at atPC; cases atPC
    | @fire _ _ _ _ fin vals atPC _ events =>
      rw [hp] at atPC
      cases atPC
      simp only [past, Function.update_self, fireGroup_seen events, ↓reduceIte,
        List.length_cons, List.length_nil] at hy
      rcases hy with h | ⟨_, _, _, _, hw⟩
      · by_cases he : seenOf s.history (writer tk bx tx) = 2
        · exact .inr ⟨he, _, _, _, hp⟩
        · exact .inl (by omega)
      · cases hw
  · obtain ⟨h1, h2⟩ := k22NF_step_other _ _ _ _ _ _ _ _ (simReach_rel hr) st
      (A := writer tk bx tx) (by simp [ha])
    unfold past at hy
    rw [h1, h2] at hy
    exact hy

/-- The launch prefix through the writer's rank-barrier arrival already
has the final value. No condition on other rank blocks is needed. -/
theorem after_arrival (tk : Input) (env : Launch Unit)
    {sched : Schedule} {s : Config PC}
    (run : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (t : Fin tk.L.numTokens) (d : Fin tk.L.numRanks)
    (hseen : 2 < seenOf s.history
      (writer tk (tk.L.smBegin + d.val / tk.L.ranksPerSM) (t.val % tk.L.threads))) :
    s.mem.cell ⟨.global tk.rank, "is_token_in_rank", t.val * tk.L.numRanks + d.val⟩ =
      .of .bool (tk.L.specIsTokenInRank t d) := by
  let initH := k22PMem tk.L tk.L.numRanks tk.rank
  let bx := tk.L.smBegin + d.val / tk.L.ranksPerSM
  let tx := t.val % tk.L.threads
  let addr := k22φ tk.L (Layout.isTokenInRankAddr tk.rank t.val d.val)
  let val := Triton.MemCell.of .bool (tk.L.specIsTokenInRank t d)
  let l := launch tk.L tk.rank env
  let start := initial tk.L tk.rank env
  have ht : t ∈ tk.L.stridedTokens tx := (tk.L.mem_stridedTokens tx t).2 rfl
  have hs : tk.L.smBegin ≤ bx := (tk.L.rank_bx_bounds d).1
  have hc : d.val % tk.L.ranksPerSM < tk.L.rankEnd bx - tk.L.rankBegin bx :=
    tk.L.rank_col_lt_count d
  have hd : tk.L.rankBegin bx + d.val % tk.L.ranksPerSM = d.val := tk.L.rank_decomp d
  have go : ∀ {x y : Config PC} {zs}, Run l x zs y →
      (∃ ys, Run l start ys x) →
      (past (writer tk bx tx) x → x.mem.cell addr = val) →
      past (writer tk bx tx) y → y.mem.cell addr = val := by
    intro x y zs path
    induction path with
    | nil => exact fun _ h => h
    | @cons x z y a xs mv rest ih =>
      rintro ⟨us, hu⟩ inv
      have hz := run_append' hu (.cons mv (.nil _))
      refine ih ⟨_, hz⟩ ?_
      intro dn
      obtain ⟨u, hr⟩ := run_chain tk env initH hu
      obtain ⟨v, hv⟩ := run_chain tk env initH hz
      have rel := simReach_rel hv
      have step0 := mv
      cases mv with
      | @segment b pc seg mem atPC code owner access success =>
        subst code
        simp only [past, seenOf_seg] at dn
        by_cases mid : b = writer tk bx tx ∧ seenOf x.history (writer tk bx tx) = 2
        · obtain ⟨rfl, he⟩ := mid
          exact middle_store (tk := tk) hr atPC hs he step0 t d ht (by omega) (by omega)
        have prev : past (writer tk bx tx) x := by
          rcases dn with h | ⟨h, e, tl, k, hw⟩
          · exact .inl h
          · have ne : writer tk bx tx ≠ b := fun e => mid ⟨e.symm, h⟩
            rw [Function.update_of_ne ne] at hw
            exact .inr ⟨h, e, tl, k, hw⟩
        rw [← inv prev]
        have fp := (GeneratedK22ParamCorrect.k22P_correspondence tk env initH hu).2.1 b pc atPC
        refine fp.frame _ _ success addr (fun hw => ?_)
        obtain ⟨c, lane, rfl⟩ := (simReach_rel hr).pcDomG b (by rw [atPC]; rfl)
        obtain ⟨hown, hcnt⟩ := writer_time (tk := tk) hv t d (pre := x.history) rfl hw
        apply mid
        refine ⟨hown, ?_⟩
        rw [← show Agent.thread c (lane / 32) lane = writer tk bx tx from hown]
        rcases prev with hp | ⟨hp, -⟩ <;> rw [← show Agent.thread c (lane / 32) lane =
          writer tk bx tx from hown] at hp <;> omega
      | @fire b head tl k final vs atPC owned events =>
        rw [← inv (past_fire (tk := tk) hr step0 atPC dn)]
        refine fireGroup_cell_frame events (fun e he k mode ha => ?_)
        obtain ⟨bs, _, hrel⟩ := rel.histSim
        have mem : .issued b e ∈ final.history := by
          rw [fireGroup_history_eq events]
          exact List.mem_append_right _ (List.mem_map_of_mem he)
        obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp mem
        obtain ⟨_, _, occ⟩ := histRel_get hrel hi
        obtain ⟨_, _, _, _, eq, _⟩ := k22Occ_access occ (p := addr) (k := k) (m := mode) ha
        cases eq
      | deliver outstanding =>
        rw [(simReach_rel hr).pendG] at outstanding
        simp at outstanding
  rw [← k22φ_tok]
  refine go run ⟨[], .nil _⟩ ?_ (.inl hseen)
  intro hbad
  rcases hbad with hbad | ⟨hbad, -⟩ <;> cases hbad

/-- Every token and destination on any completed generated run of one
executing rank. Both true and false are specified by the same top-k inputs. -/
theorem k22P_token_final (tk : Input) (env : Launch Unit)
    {sched : Schedule} {s : Config (Except String Scale.Cursor)}
    (run : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (hc : Complete s) (t : Fin tk.L.numTokens) (d : Fin tk.L.numRanks) :
    s.mem.cell ⟨.global tk.rank, "is_token_in_rank", t.val * tk.L.numRanks + d.val⟩ =
      .of .bool (tk.L.specIsTokenInRank t d) := by
  apply after_arrival tk env run t d
  let bx := tk.L.smBegin + d.val / tk.L.ranksPerSM
  let tx := t.val % tk.L.threads
  have active : K22Matched (k22PFull tk.L tk.rank) (writer tk bx tx) :=
    k22PThreads_matched.mpr ⟨rfl, (tk.L.rank_bx_bounds d).2,
      by unfold tx; rw [tk.h.h256]; exact Nat.mod_lt _ (by decide)⟩
  let initH := k22PMem tk.L tk.L.numRanks tk.rank
  obtain ⟨_, hr⟩ := run_chain tk env initH run
  have he := k22P_noEarlyFinish tk.h tk.hr env initH hr active (hc.1 _)
  rw [show k22J tk.L bx = 1 by simp [k22J, bx]] at he
  exact lt_of_lt_of_le (by decide) he

#axiomsClean k22P_token_final

/-- The partial rank block in a completed run on rank 10 of 11. Thread
zero handles token 256 on its second pass. Its choices 25, 26, 27 hit rank
8 twice and miss rank 10. Both global flags differ from their initial cells,
and the writer issues the final rank barrier return. -/
theorem token_tail_complete (env : Launch Unit) :
    ∃ sched s, Run (launch k22PTail 10 env) (initial k22PTail 10 env) sched s ∧
      Complete s ∧
      s.mem.cell ⟨.global 10, "is_token_in_rank", 2824⟩ = .of .bool Bool.true ∧
      s.mem.cell ⟨.global 10, "is_token_in_rank", 2826⟩ = .of .bool Bool.false ∧
      (∀ i ∈ [2824, 2826], s.mem.cell ⟨.global 10, "is_token_in_rank", i⟩ ≠
        (initial k22PTail 10 env).mem.cell ⟨.global 10, "is_token_in_rank", i⟩) ∧
      ∃ (w : Nat) (e : Emission),
        s.history[w]? = some (.issued (.thread (Layout.layoutCta 10 10) 0 0) e) ∧
          e.event = Scale.SyncCut.half (Layout.layoutCta 10 10) 256 3 := by
  let tk : Input := ⟨k22PTail, 10, k22PTail_shape, by decide, by
    intro t j
    simp only [k22PTail]
    omega⟩
  obtain ⟨sched, s, run, hc, fired⟩ := GeneratedK22ParamCorrect.k22P_tail_returns env
  have yes : s.mem.cell ⟨.global 10, "is_token_in_rank", 2824⟩ = .of .bool Bool.true :=
    by
      have v := k22P_token_final tk env run hc (⟨256, by decide⟩ : Fin k22PTail.numTokens)
        (⟨8, by decide⟩ : Fin k22PTail.numRanks)
      have hf : k22PTail.specIsTokenInRank ⟨256, by decide⟩ ⟨8, by decide⟩ = Bool.true := by decide
      rw [← hf]
      exact v
  have no : s.mem.cell ⟨.global 10, "is_token_in_rank", 2826⟩ = .of .bool Bool.false :=
    by
      have v := k22P_token_final tk env run hc (⟨256, by decide⟩ : Fin k22PTail.numTokens)
        (⟨10, by decide⟩ : Fin k22PTail.numRanks)
      have hf : k22PTail.specIsTokenInRank ⟨256, by decide⟩ ⟨10, by decide⟩ = Bool.false := by decide
      rw [← hf]
      exact v
  refine ⟨sched, s, run, hc, yes, no, ?_, fired 10 0 (by decide) (by decide)⟩
  intro i hi
  change s.mem.cell ⟨.global 10, "is_token_in_rank", i⟩ ≠ .real 0
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hi
  rcases hi with rfl | rfl
  · rw [yes]; intro h; cases h
  · rw [no]; intro h; cases h

#axiomsClean token_tail_complete
#print axioms token_tail_complete

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.ParamToken
