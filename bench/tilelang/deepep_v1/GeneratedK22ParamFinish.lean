import bench.tilelang.deepep_v1.GeneratedK22ParamCorrect

/-! # K22 single-writer reduction outputs in completed runs (#2597)

Unsigned. A final segment computes the desired value, and nobody else
can overwrite that cell. Segment ownership is recovered from the hand
history, without assuming generated value agreement. -/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.ParamFinal
open VeriTile.Dist
open Layout (LayoutParams K22PC)
open GeneratedK22ParamCorrect (Input)
open GeneratedK22ParamRankTransfer (launch initial reach k22P_noEarlyFinish)
open GeneratedK22DrfTransfer
open private run_chain from bench.tilelang.deepep_v1.GeneratedK22ParamCorrect

abbrev PC := Except String TileLang.Scale.Cursor
abbrev writer (tk : Input) (bx tx : Nat) :=
  Agent.thread (Layout.layoutCta tk.rank bx) (tx / 32) tx

variable {tk : Input} {env : Launch Unit} {initH : DistState} {s : Config PC}
    {u : Config K22PC} {bx tx : Nat} {q : Addr}

private theorem written_by
    (hr : reach tk.L tk.rank env initH
      ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u)
    (hq : Layout.IsK22WrittenAddr tk.L tk.rank q) (hg : q.space = .global tk.rank)
    (only : ∀ b t j, K22AccCls tk.L tk.rank b t .store q j → b = bx ∧ t = tx)
    {a : Agent} {R W : Set Addr} (ho : .segment a R W ∈ s.history)
    (hw : k22φ tk.L q ∈ W) : simAgent a = Layout.layoutThread tk.rank bx tx := by
  have h := simReach_rel hr
  obtain ⟨bs, hb, rel⟩ := h.histSim
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp ho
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
    exact List.mem_flatten.mpr ⟨ys, List.mem_iff_getElem?.mpr ⟨i, hy⟩, mem⟩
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
  obtain ⟨rfl, rfl⟩ := only b t _ hc
  exact hbt

private theorem ready_last
    (hr : reach tk.L tk.rank env initH
      ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u)
    {pc : PC} (hp : s.pc (writer tk bx tx) = some (.ready pc))
    (hl : 2 * k22J tk.L bx + 2 ≤ seenOf s.history (writer tk bx tx)) :
    (∃ p, pc = .ok p) ∧
      u.pc (Layout.layoutThread tk.rank bx tx) = some (.ready (afterWaitPC tk.L bx tx)) := by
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
  | start =>
    have h9 := hS.2.2.2.2.2.2.2.2.1 _ rfl rfl
    omega
  | betweenHalves _ _ _ _ _ _ _ _ hh =>
    have he := hS.2.2.1 _ rfl hh
    omega
  | afterExpBarrier | afterBarrier => exact ⟨⟨_, rfl⟩, rfl⟩

/-- Once the designated thread is finished its global output holds the
value proved by its post-return segment. No final-state value is assumed. -/
theorem finish_value (tk : Input) (env : Launch Unit) (initH : DistState)
    {bx tx : Nat} (hb : bx < tk.L.numSMs) (ht : tx < 256)
    {addr : Addr} (hq : Layout.IsK22WrittenAddr tk.L tk.rank addr)
    (hg : addr.space = .global tk.rank) (hm : k22φ tk.L addr = addr)
    (only : ∀ b t j, K22AccCls tk.L tk.rank b t .store addr j → b = bx ∧ t = tx)
    (val : Triton.MemCell)
    (last : ∀ {s u p}, reach tk.L tk.rank env initH
      ((Layout.k22Launch tk.L tk.rank {}).initial initH) s u →
      s.pc (writer tk bx tx) = some (.ready (.ok p)) →
      u.pc (Layout.layoutThread tk.rank bx tx) = some (.ready (afterWaitPC tk.L bx tx)) →
      ∀ y, step (launch tk.L tk.rank env) s (.agent (writer tk bx tx)) y → y.mem.cell addr = val)
    {sched : Schedule} {s : Config PC}
    (hrun : Run (launch tk.L tk.rank env) (initial tk.L tk.rank env) sched s)
    (hdone : s.pc (writer tk bx tx) = none) :
    s.mem.cell addr = val := by
  let l := launch tk.L tk.rank env
  let start := initial tk.L tk.rank env
  have active : K22Matched (k22PFull tk.L tk.rank) (writer tk bx tx) :=
    k22PThreads_matched.mpr ⟨rfl, hb, tk.h.h256 ▸ ht⟩
  have late : ∀ {s cs}, Run l start cs s → s.pc (writer tk bx tx) = none →
      2 * k22J tk.L bx + 2 ≤ seenOf s.history (writer tk bx tx) := by
    intro x cs run dn
    obtain ⟨_, h⟩ := run_chain tk env initH run
    exact k22P_noEarlyFinish tk.h tk.hr env initH h active dn
  have go : ∀ {x y : Config PC} {zs}, Run l x zs y →
      (∃ ys, Run l start ys x) →
      (x.pc (writer tk bx tx) = none → x.mem.cell addr = val) →
      y.pc (writer tk bx tx) = none → y.mem.cell addr = val := by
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
        by_cases eq : writer tk bx tx = b
        · subst b
          have hn := late hz dn
          rw [seenOf_seg] at hn
          obtain ⟨⟨p, rfl⟩, hand⟩ := ready_last (tk := tk) hr atPC hn
          exact last hr atPC hand _ step0
        · simp only [Function.update_of_ne eq] at dn
          rw [← inv dn]
          have fp := (GeneratedK22ParamCorrect.k22P_correspondence tk env initH hu).2.1 b pc atPC
          refine fp.frame _ _ success addr (fun hw => ?_)
          have own := written_by (tk := tk) hv hq hg only
            (List.mem_append_right _ List.mem_cons_self) (by rw [hm]; exact hw)
          obtain ⟨c, t, rfl⟩ := (simReach_rel hr).pcDomG b (by rw [atPC]; rfl)
          obtain ⟨ce, te⟩ := simAgent_inj (c' := Layout.layoutCta tk.rank bx) (t' := tx) own
          exact eq (by rw [ce, te])
      | @fire b head tl k final vs atPC owned events =>
        by_cases eq : writer tk bx tx = b
        · subst b; simp at dn
        simp only [Function.update_of_ne eq] at dn
        rw [← inv dn]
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
  refine go hrun ⟨[], .nil _⟩ (fun hd => ?_) hdone
  have he := late (.nil _) hd
  change _ ≤ 0 at he
  omega

#axiomsClean finish_value
#print axioms finish_value

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.ParamFinal
