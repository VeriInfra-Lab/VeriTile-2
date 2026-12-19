import bench.tilelang.moe.all_to_all_vdev_2d_offset_proof.Step

/-!
# K-M.20 (#285): TileScale `all_to_all_vdev_2d_offset` — Universal S4 + S7 Correctness

Proves the complete universal S4 + S7 correctness package for `tsLaunch P w` across arbitrary
rank count `W`, arbitrary valid `Params W`, arbitrary `CellWrites`, and every initial state
satisfying `TSPre P init`:
1. `ts_drf`: Data-race freedom (`DRF (tsLaunch P w) init`) on every reachable prefix, using only
   same-CTA program order and CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom` (zero `CountingEdge`s).
2. `ts_noFault` and `ts_safe`: Absence of `Fault` on every reachable configuration, hence
   `Safe (tsLaunch P w) init`.
3. `ts_canComplete` and `ts_completes`: Every reachable finite prefix extends to a complete,
   race-free run (`CanCompleteFromEveryPrefix` and `Completes`).
4. `ts_post` and `ts_implementsAll`: Every complete run satisfies `TSPost P init final`
   (exact payload `Delivered`, signed S7 `AllToAllV (P.route.layout ... e)`, exact metadata tables
   `out_splits` / post-`cw` `source_offset` / `local_split_offset`, completed sync flags, and
   frame preservation on untouched cells).
5. `ts_unique_outputs` and `ts_correct`: Uniqueness of every observable output cell across all
   complete schedules, bundled with the closed-form step bound `ts_step_bound`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart

/-! ## 1. `gridArr0` history ordering helper -/

private theorem pcPhaseRank_step_ge5 {W : Nat} {P : Params W} {r : Fin W} {pid : Fin 2}
    {pc : TSPC} {h : Emission} {t : List Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext P normalCfg r pid pc = .emitGroup h t k)
    (hge5 : 5 ≤ pcPhaseRank pc) (vs : List (Option MemCell)) :
    5 ≤ pcPhaseRank (k vs) := by
  cases pc <;> simp only [tsStepNext, normalCfg] at hnext <;> simp only [pcPhaseRank] at hge5 <;> try omega
  all_goals obtain ⟨_, _, rfl⟩ := hnext
  all_goals solve
    | simp [pcPhaseRank]
    | (unfold afterPullTask; split_ifs <;> simp [pcPhaseRank])
    | (unfold afterWbTask; split_ifs <;> simp [pcPhaseRank])
    | (split_ifs <;> simp [pcPhaseRank])

private theorem gridArr0Done_of_cursor_eq {W : Nat} {P : Params W} {r : Fin W} {pid : Fin 2}
    {v1 v2 : Option (TSPC × Bool)} (hcur : ghostCursor P r pid v1 = ghostCursor P r pid v2) :
    gridArr0Done v1 = gridArr0Done v2 := by
  rcases v1 with _ | ⟨pc1, b1⟩ <;> rcases v2 with _ | ⟨pc2, b2⟩
  · rfl
  · cases b2
    · simp [ghostCursor] at hcur
    · simp only [ghostCursor] at hcur
      cases hne : tsStepNext P normalCfg r pid pc2 with
      | finish =>
        cases pc2 <;> simp [tsStepNext] at hne
        simp [gridArr0Done, ghostRank, pcPhaseRank]
      | emitGroup _ _ _ => simp [hne, Next.cursor] at hcur
  · cases b1
    · simp [ghostCursor] at hcur
    · simp only [ghostCursor] at hcur
      cases hne : tsStepNext P normalCfg r pid pc1 with
      | finish =>
        cases pc1 <;> simp [tsStepNext] at hne
        simp [gridArr0Done, ghostRank, pcPhaseRank]
      | emitGroup _ _ _ => simp [hne, Next.cursor] at hcur
  · cases b1 <;> cases b2
    · simp only [ghostCursor, Option.some.injEq, Cursor.ready.injEq] at hcur; subst hcur; rfl
    · simp only [ghostCursor] at hcur
      cases hne : tsStepNext P normalCfg r pid pc2 <;> simp [hne, Next.cursor] at hcur
    · simp only [ghostCursor] at hcur
      cases hne : tsStepNext P normalCfg r pid pc1 <;> simp [hne, Next.cursor] at hcur
    · simp only [ghostCursor] at hcur
      cases hne1 : tsStepNext P normalCfg r pid pc1 <;>
        cases hne2 : tsStepNext P normalCfg r pid pc2 <;>
        simp [hne1, hne2, Next.cursor] at hcur
      · cases pc1 <;> cases pc2 <;> simp [tsStepNext] at hne1 hne2; rfl
      · obtain ⟨hHead, _, hCont⟩ := hcur
        cases pc1 <;> cases pc2 <;> simp [tsStepNext, normalCfg] at hne1 hne2
        all_goals obtain ⟨rfl, _, rfl⟩ := hne1; obtain ⟨rfl, _, rfl⟩ := hne2
        all_goals solve
          | rfl
          | (exfalso; simp [Emission.mk.injEq, Event.access.injEq, inSplitsCell, inOffCell,
              outSplitsCell, srcOffCell, localOffCell, sendCell, recvCell, metaFlagCell,
              compFlagCell, gridBarCell] at hHead)
          | (exfalso; have hK := congrFun hCont []; simp only [afterWbTask] at hK;
              first | cases hK | split_ifs at hK)

/-- In every reachable configuration, every plain store to `localOffCell d k` precedes every
`gridArrEmit d 0 0` occurrence in `f.history`. -/
private theorem gridArr0_after_localWrites {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {sched : Schedule} {f : Config TSPC}
    (hpre : TSPre P init) (run : Run (tsLaunch P w) ((tsLaunch P w).initial init) sched f) :
    ∀ (d : Fin W) (iArr0 : Nat), f.history[iArr0]? = some (Occurrence.issued (cta d 0) (gridArrEmit d 0 0)) →
      ∀ (i : Nat) (occ : Occurrence) (k : Nat), f.history[i]? = some occ →
        occ.access (localOffCell d.val k) .store .plain → i < iArr0 := by
  have go : ∀ {c f : Config TSPC} {g : GhostMap W} {cs : Schedule},
      InvAt P init c g →
      (∀ (d : Fin W) (iArr0 : Nat), c.history[iArr0]? = some (Occurrence.issued (cta d 0) (gridArrEmit d 0 0)) →
        gridArr0Done (g d 0) = Bool.true ∧
        ∀ (i : Nat) (occ : Occurrence) (k : Nat), c.history[i]? = some occ →
          occ.access (localOffCell d.val k) .store .plain → i < iArr0) →
      Run (tsLaunch P w) c cs f →
      ∀ (d : Fin W) (iArr0 : Nat), f.history[iArr0]? = some (Occurrence.issued (cta d 0) (gridArrEmit d 0 0)) →
        ∀ (i : Nat) (occ : Occurrence) (k : Nat), f.history[i]? = some occ →
          occ.access (localOffCell d.val k) .store .plain → i < iArr0 := by
    intro c f g cs inv hprop r
    induction r generalizing g with
    | nil => intro d iArr0 hA; exact (hprop d iArr0 hA).2
    | cons st _ ih =>
      obtain ⟨g', inv', _⟩ := inv.step hpre st
      refine ih inv' (fun d iArr0 hA => ?_)
      cases st with
      | @segment a0 pc0 seg0 mem0 atPC segEq _ _ _ =>
        have hEqA := getElem?_append_cases hA
        rcases hEqA with ⟨_, hgetA⟩ | ⟨_, h2⟩
        · obtain ⟨hDone, hBef⟩ := hprop d iArr0 hgetA
          have hDone' : gridArr0Done (g' d 0) = Bool.true := by
            by_cases ha : cta d 0 = a0
            · subst ha
              have hcur := inv.pc_cta d 0; rw [atPC] at hcur
              have hgEq : g d 0 = some (pc0, Bool.false) := ghostCursor_eq_ready_iff.mp hcur.symm
              have hcur' := inv'.pc_cta d 0
              simp only [Function.update_self, tsLaunch, tsLaunchCfg, ctaOf_cta] at hcur'
              cases hne : tsStepNext P normalCfg d 0 pc0 with
              | finish =>
                rw [hne, Next.cursor] at hcur'
                have hEq := gridArr0Done_of_cursor_eq (v1 := g' d 0) (v2 := none) hcur'.symm
                simpa [gridArr0Done, ghostRank] using hEq
              | emitGroup hh tt kk =>
                rw [hne, Next.cursor] at hcur'
                have hEq := gridArr0Done_of_cursor_eq (v1 := g' d 0) (v2 := some (pc0, Bool.true))
                  (by rw [← hcur']; simp [ghostCursor, hne, Next.cursor])
                rw [hEq]; simpa [hgEq] using hDone
            · have hcur' := inv'.pc_cta d 0
              simp only [Function.update_of_ne ha] at hcur'
              rw [inv.pc_cta d 0] at hcur'
              rw [gridArr0Done_of_cursor_eq hcur'.symm]; exact hDone
          refine ⟨hDone', fun i occ k hi hacc => ?_⟩
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact hBef i occ k hgeti hacc
          · have hseg : seg0 = idleSegment a0 := by
              rw [segEq]; simp only [tsLaunch, tsLaunchCfg]; cases ctaOf W a0 <;> rfl
            subst hseg; simp [Occurrence.access, idleSegment] at hacc
        · simp at h2
      | @fire a0 e0 es0 cont0 final0 vs0 atPC _ events =>
        have hcta : ∃ r0 pid0, ctaOf W a0 = some (r0, pid0) := by
          cases h : ctaOf W a0 with
          | none => rw [inv.pc_other a0 h] at atPC; cases atPC
          | some rp => exact ⟨rp.1, rp.2, rfl⟩
        obtain ⟨r0, pid0, hrole⟩ := hcta
        have haEq := ctaOf_eq_some hrole; subst haEq
        have hcur := inv.pc_cta r0 pid0; rw [atPC] at hcur
        obtain ⟨pc0, hg0, _, hnext0⟩ := ghostCursor_eq_waiting_iff.mp hcur.symm
        have hts : es0 = [] := (tsStepNext_emits_self P normalCfg r0 pid0 pc0 hnext0).1
        subst hts
        cases events with
        | @cons _ _ _ _ v0 _ _ _ _ _ _ _ rest =>
          cases rest with
          | nil =>
            dsimp only at hA ⊢
            rcases getElem?_append_cases hA with ⟨hltA, hgetA⟩ | ⟨rfl, hEqE⟩
            · obtain ⟨hDone, hBef⟩ := hprop d iArr0 hgetA
              have hDone' : gridArr0Done (g' d 0) = Bool.true := by
                by_cases ha : cta d 0 = cta r0 pid0
                · obtain ⟨rfl, h0⟩ := cta_inj ha; subst h0
                  have hge5 : 5 ≤ pcPhaseRank pc0 := by
                    rw [hg0] at hDone; simpa [gridArr0Done, ghostRank] using hDone
                  have hge5' := pcPhaseRank_step_ge5 hnext0 hge5 [v0]
                  have hcur' := inv'.pc_cta d 0; simp only [Function.update_self] at hcur'
                  have hg' := ghostCursor_eq_ready_iff.mp hcur'.symm
                  rw [hg']; simpa [gridArr0Done, ghostRank] using hge5'
                · have hcur' := inv'.pc_cta d 0
                  simp only [Function.update_of_ne ha] at hcur'
                  rw [inv.pc_cta d 0] at hcur'
                  rw [gridArr0Done_of_cursor_eq hcur'.symm]; exact hDone
              refine ⟨hDone', fun i occ k hi hacc => ?_⟩
              rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
              · exact hBef i occ k hgeti hacc
              · exfalso
                simp only [Occurrence.access] at hacc
                have hpcScan : ∃ k' a1 a2, pc0 = .scanStore k' a1 a2 := by
                  cases pc0 <;> simp [tsStepNext, normalCfg] at hnext0
                  all_goals obtain ⟨rfl, _, _⟩ := hnext0
                  all_goals simp [Event.accesses, inSplitsCell, inOffCell, outSplitsCell, srcOffCell,
                    localOffCell, sendCell, recvCell, metaFlagCell, compFlagCell, gridBarCell] at hacc
                  · exact ⟨_, _, _, rfl⟩
                obtain ⟨k', a1, a2, rfl⟩ := hpcScan
                simp [tsStepNext] at hnext0; obtain ⟨rfl, _, _⟩ := hnext0
                simp [Event.accesses] at hacc
                have hdEq : d = r0 := Fin.ext (localOffCell_inj hacc).1
                subst hdEq
                have hpid0 : pid0 = 0 := by
                  have hvg := inv.valid_ghost d pid0; rw [hg0] at hvg; exact Fin.ext hvg.1.1
                subst hpid0
                rw [hg0] at hDone; simp [gridArr0Done, ghostRank, pcPhaseRank] at hDone
            · simp only [Occurrence.issued.injEq] at hEqE
              obtain ⟨hctaEq, hEmitEq⟩ := hEqE
              obtain ⟨hdEq, h0⟩ := cta_inj hctaEq.symm; subst r0; subst h0
              have hpcArr0 : pc0 = .gridArr0 := by
                cases pc0 <;> simp [tsStepNext, normalCfg] at hnext0
                all_goals obtain ⟨rfl, _, _⟩ := hnext0
                all_goals simp [gridArrEmit, Emission.mk.injEq, Event.access.injEq,
                  inSplitsCell, inOffCell, outSplitsCell, srcOffCell, localOffCell,
                  sendCell, recvCell, metaFlagCell, compFlagCell, gridBarCell] at hEmitEq
                · rfl
              subst hpcArr0
              simp [tsStepNext] at hnext0; obtain ⟨rfl, _, rfl⟩ := hnext0
              have hDone' : gridArr0Done (g' d 0) = Bool.true := by
                have hcur' := inv'.pc_cta d 0; simp only [Function.update_self] at hcur'
                have hg' := ghostCursor_eq_ready_iff.mp hcur'.symm
                rw [hg']; rfl
              refine ⟨hDone', fun i occ k hi hacc => ?_⟩
              rcases getElem?_append_cases hi with ⟨hlti, _⟩ | ⟨_, rfl⟩
              · exact hlti
              · simp [Occurrence.access, Event.accesses] at hacc
      | deliver out =>
        rw [inv.pending_empty] at out; simp at out
  exact go (InvAt.init hpre) (fun _ _ h => by simp [Launch.initial] at h) run

/-! ## 2. Happens-before helpers & Data-Race Freedom (`ts_drf`) -/

private theorem hb_po {W : Nat} {P : Params W} {w : CellWrites} {h : History} {p : Addr}
    {i j : Nat} {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB (tsLaunch P w) h p i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem hb_meta_rf {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {c : Config TSPC} {g : GhostMap W} (inv : InvAt P init c g)
    {p : Addr} {s d : Fin W} {iRel iWait : Nat}
    (hlt : iRel < iWait)
    (hR : c.history[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)))
    (hW : c.history[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s))) :
    HB (tsLaunch P w) c.history p iRel iWait := by
  have hrel : d.val < metaRelCount W (g s 0) := by
    by_contra hnr
    have hwr := inv.metaFlag_unwritten s d hnr iRel _ .store (.atomic .sys .release) hR
      (by simp [Occurrence.access, metaRelEmit, Event.accesses])
    cases hwr
  obtain ⟨iRel', _, _, huniq⟩ := inv.metaRel_hist s d hrel
  have hiEq : iRel = iRel' := by
    by_contra hne
    have hwr := huniq iRel _ .store (.atomic .sys .release) hR hne
      (by simp [Occurrence.access, metaRelEmit, Event.accesses])
    cases hwr
  subst hiEq
  have hSync : SyncEdge (tsLaunch P w).reach p
      (cta s 0, (metaRelEmit s d).event) (cta d 0, (metaWaitEmit d s).event) :=
    ⟨.word (metaFlagCell d.val s.val), .atomic .sys .release, .atomic .sys .acquire,
      by simp [metaRelEmit, Event.releaseOf?, AccessKind.writes],
      by simp [metaWaitEmit, Event.acquireOf?],
      by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
  have hRF : ReadsFrom c.history iRel iWait (.word (metaFlagCell d.val s.val)) := by
    refine ⟨hlt, fun k x hk1 _ hget ak m hacc hwr => ?_, by simp [Counter.IsBarrier]⟩
    have hnw := huniq k x ak m hget (by omega) hacc
    rw [hnw] at hwr; cases hwr
  exact hSync.hb_of_readsFrom (m := .atomic .sys .release)
    (by simp [hR, Occurrence.event?, metaRelEmit])
    (by simp [hW, Occurrence.event?, metaWaitEmit])
    (by simp [metaRelEmit, Event.releaseOf?, AccessKind.writes]) hRF

private theorem hb_grid0_rf {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {c : Config TSPC} {g : GhostMap W} (inv : InvAt P init c g)
    {p : Addr} {d : Fin W} {pid : Fin 2} {iArr0 iW0 : Nat}
    (hlt : iArr0 < iW0)
    (hA : c.history[iArr0]? = some (.issued (cta d 0) (gridArrEmit d 0 0)))
    (hG : c.history[iW0]? = some (.issued (cta d pid) (gridWaitEmit d pid 0))) :
    HB (tsLaunch P w) c.history p iArr0 iW0 := by
  have hSync : SyncEdge (tsLaunch P w).reach p
      (cta d 0, (gridArrEmit d 0 0).event) (cta d pid, (gridWaitEmit d pid 0).event) :=
    ⟨.word (gridBarCell d.val 0), .atomic .gpu .release, .atomic .gpu .acquire,
      by simp [gridArrEmit, Event.releaseOf?, AccessKind.writes],
      by simp [gridWaitEmit, Event.acquireOf?],
      by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cta, Agent.rankOf]⟩
  have hRF : ReadsFrom c.history iArr0 iW0 (.word (gridBarCell d.val 0)) := by
    refine ⟨hlt, fun k x _ _ hget ak m hacc hwr => ?_, by simp [Counter.IsBarrier]⟩
    have htag := inv.hist_access k x (gridBarCell d.val 0) ak m hget hacc
    cases htag with
    | gridBar _ _ _ _ hm hupd =>
      exact ⟨hupd hwr, .gpu, _, hm⟩
    | inRead _ _ ha _ _ =>
      rcases ha with ha | ha <;> exact (addr_ne_of_region (by simp [gridBarCell, inSplitsCell, inOffCell]) ha).elim
    | sendRead _ _ ha _ _ => exact (addr_ne_of_region (by simp [gridBarCell, sendCell]) ha).elim
    | metaFlag _ _ ha _ => exact (addr_ne_of_region (by simp [gridBarCell, metaFlagCell]) ha).elim
    | compFlag _ _ ha _ => exact (addr_ne_of_region (by simp [gridBarCell, compFlagCell]) ha).elim
    | exOutWrite _ _ _ _ _ ha _ _ _ _ => exact (addr_ne_of_region (by simp [gridBarCell, outSplitsCell]) ha).elim
    | exSrcWrite _ _ _ _ _ ha _ _ _ _ => exact (addr_ne_of_region (by simp [gridBarCell, srcOffCell]) ha).elim
    | scanOutRead _ _ _ _ _ ha _ _ _ _ _ _ _ _ _ => exact (addr_ne_of_region (by simp [gridBarCell, outSplitsCell]) ha).elim
    | scanLocalWrite _ _ _ ha _ _ _ => exact (addr_ne_of_region (by simp [gridBarCell, localOffCell]) ha).elim
    | pullOutRead _ _ _ _ _ _ ha _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact (addr_ne_of_region (by simp [gridBarCell, outSplitsCell]) ha).elim
    | pullSrcRead _ _ _ _ _ _ ha _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact (addr_ne_of_region (by simp [gridBarCell, srcOffCell]) ha).elim
    | pullLocalRead _ _ _ _ ha _ _ _ _ _ _ _ _ _ => exact (addr_ne_of_region (by simp [gridBarCell, localOffCell]) ha).elim
    | pullRecvWrite _ _ _ _ _ _ ha _ _ _ => exact (addr_ne_of_region (by simp [gridBarCell, recvCell]) ha).elim
    | wbSrcWrite _ _ _ _ _ _ ha _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact (addr_ne_of_region (by simp [gridBarCell, srcOffCell]) ha).elim
  exact hSync.hb_of_readsFrom (m := .atomic .gpu .release)
    (by simp [hA, Occurrence.event?, gridArrEmit])
    (by simp [hG, Occurrence.event?, gridWaitEmit])
    (by simp [gridArrEmit, Event.releaseOf?, AccessKind.writes]) hRF

private theorem ex_lt_rel {W : Nat} {h : History} {i iRel : Nat} {x : Occurrence}
    {s d : Fin W} {p : Addr}
    (hx : h[i]? = some x) (hacc : x.access p .store .plain)
    (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (cta s 0) (metaRelEmit s d)))
    (hR : h[iRel]? = some (.issued (cta s 0) (metaRelEmit s d))) :
    i < iRel := by
  by_contra hge
  have hle : iRel ≤ i := by omega
  rcases Nat.lt_or_eq_of_le hle with hlt | rfl
  · exact hnoRel iRel hlt hR
  · rw [hR] at hx; cases hx
    simp [Occurrence.access, metaRelEmit, Event.accesses] at hacc

/-- Universal Data-Race Freedom (`DRF`) of `tsLaunch P w` for every `W`, `P`, `w`, and `TSPre P init`. -/
theorem ts_drf {W : Nat} (P : Params W) (w : CellWrites) {init : DistState}
    (hpre : TSPre P init) :
    DRF (tsLaunch P w) init := by
  intro sched f run
  obtain ⟨g, inv⟩ := InvAt.of_run hpre run
  have hGridBef := gridArr0_after_localWrites hpre run
  rintro ⟨i, j, x, y, p, k1, k2, m1, m2, hij, hx, hy, hax, hay, hwr, hnotAt, hnotHB⟩
  have t1 := inv.hist_access i x p k1 m1 hx hax
  have t2 := inv.hist_access j y p k2 m2 hy hay
  cases t1 with
  | inRead _ _ ha1 hk1 _ =>
    cases t2 with
    | inRead _ _ _ hk2 _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | sendRead _ _ _ hk2 _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | metaFlag _ _ ha2 _ =>
      rcases ha1 with ha1 | ha1 <;> exact addr_ne_of_region (by simp [inSplitsCell, inOffCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ =>
      rcases ha1 with ha1 | ha1 <;> exact addr_ne_of_region (by simp [inSplitsCell, inOffCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ =>
      rcases ha1 with ha1 | ha1 <;> exact addr_ne_of_region (by simp [inSplitsCell, inOffCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ =>
      rcases ha1 with ha1 | ha1 <;> exact addr_ne_of_region (by simp [inSplitsCell, inOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ =>
      rcases ha1 with ha1 | ha1 <;> exact addr_ne_of_region (by simp [inSplitsCell, inOffCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanOutRead _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | scanLocalWrite _ _ _ ha2 _ _ _ =>
      rcases ha1 with ha1 | ha1 <;> exact addr_ne_of_region (by simp [inSplitsCell, inOffCell, localOffCell]) (ha1.symm.trans ha2)
    | pullOutRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | pullSrcRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | pullLocalRead _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ =>
      rcases ha1 with ha1 | ha1 <;> exact addr_ne_of_region (by simp [inSplitsCell, inOffCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
      rcases ha1 with ha1 | ha1 <;> exact addr_ne_of_region (by simp [inSplitsCell, inOffCell, srcOffCell]) (ha1.symm.trans ha2)
  | sendRead _ _ ha1 hk1 _ =>
    cases t2 with
    | inRead _ _ _ hk2 _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | sendRead _ _ _ hk2 _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [sendCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [sendCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [sendCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [sendCell, outSplitsCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [sendCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanOutRead _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [sendCell, localOffCell]) (ha1.symm.trans ha2)
    | pullOutRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | pullSrcRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | pullLocalRead _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [sendCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [sendCell, srcOffCell]) (ha1.symm.trans ha2)
  | metaFlag _ _ ha1 hm1 =>
    subst hm1
    cases t2 with
    | metaFlag _ _ _ hm2 =>
      subst hm2
      exact hnotAt ⟨trivial, trivial⟩
    | inRead _ _ ha2 _ _ =>
      rcases ha2 with ha2 | ha2 <;> exact addr_ne_of_region (by simp [metaFlagCell, inSplitsCell, inOffCell]) (ha1.symm.trans ha2)
    | sendRead _ _ ha2 _ _ => exact addr_ne_of_region (by simp [metaFlagCell, sendCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [metaFlagCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, outSplitsCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanOutRead _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, outSplitsCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, localOffCell]) (ha1.symm.trans ha2)
    | pullOutRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, outSplitsCell]) (ha1.symm.trans ha2)
    | pullSrcRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, srcOffCell]) (ha1.symm.trans ha2)
    | pullLocalRead _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, localOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [metaFlagCell, srcOffCell]) (ha1.symm.trans ha2)
  | compFlag _ _ ha1 hm1 =>
    subst hm1
    cases t2 with
    | compFlag _ _ _ hm2 =>
      subst hm2
      exact hnotAt ⟨trivial, trivial⟩
    | inRead _ _ ha2 _ _ =>
      rcases ha2 with ha2 | ha2 <;> exact addr_ne_of_region (by simp [compFlagCell, inSplitsCell, inOffCell]) (ha1.symm.trans ha2)
    | sendRead _ _ ha2 _ _ => exact addr_ne_of_region (by simp [compFlagCell, sendCell]) (ha1.symm.trans ha2)
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [compFlagCell, metaFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, outSplitsCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanOutRead _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, outSplitsCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, localOffCell]) (ha1.symm.trans ha2)
    | pullOutRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, outSplitsCell]) (ha1.symm.trans ha2)
    | pullSrcRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, srcOffCell]) (ha1.symm.trans ha2)
    | pullLocalRead _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, localOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [compFlagCell, srcOffCell]) (ha1.symm.trans ha2)
  | gridBar r1 _ ha1 hown1 hm1 _ =>
    subst hm1
    cases t2 with
    | gridBar r2 _ ha2 hown2 hm2 _ =>
      subst hm2
      have hrEq : r1.val = r2.val := (gridBarCell_inj (ha1.symm.trans ha2)).1
      exact hnotAt ⟨hown1.trans (hrEq.trans hown2.symm), hown1.trans (hrEq.trans hown2.symm)⟩
    | inRead _ _ ha2 _ _ =>
      rcases ha2 with ha2 | ha2 <;> exact addr_ne_of_region (by simp [gridBarCell, inSplitsCell, inOffCell]) (ha1.symm.trans ha2)
    | sendRead _ _ ha2 _ _ => exact addr_ne_of_region (by simp [gridBarCell, sendCell]) (ha1.symm.trans ha2)
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [gridBarCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [gridBarCell, compFlagCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [gridBarCell, outSplitsCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [gridBarCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanOutRead _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [gridBarCell, outSplitsCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [gridBarCell, localOffCell]) (ha1.symm.trans ha2)
    | pullOutRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [gridBarCell, outSplitsCell]) (ha1.symm.trans ha2)
    | pullSrcRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [gridBarCell, srcOffCell]) (ha1.symm.trans ha2)
    | pullLocalRead _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [gridBarCell, localOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [gridBarCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [gridBarCell, srcOffCell]) (ha1.symm.trans ha2)
  | exOutWrite d1 s1 k1 _ hp1 ha1 hprog1 hk1 hm1 hnoRel1 =>
    subst hk1; subst hm1
    cases t2 with
    | exOutWrite d2 s2 k2 _ hp2 ha2 hprog2 _ _ _ =>
      obtain ⟨_, hkEq⟩ := outSplitsCell_inj (ha1.symm.trans ha2)
      have hsEq : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2))
      subst hsEq
      exact hnotHB (hb_po hij hx hy hprog1 hprog2)
    | scanOutRead d2 s2 k2 _ hp2 ha2 hprog2 _ _ iRel iWait hRW hWj hR hW =>
      obtain ⟨hdEq, hkEq⟩ := outSplitsCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hs : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2)); subst hs
      have hiRel := ex_lt_rel hx hax hnoRel1 hR
      have h1 := hb_po (P := P) (w := w) (p := p) hiRel hx hR hprog1 (by simp [Occurrence.program?])
      have h2 := hb_meta_rf (w := w) (p := p) inv hRW hR hW
      have h3 := hb_po (P := P) (w := w) (p := p) hWj hW hy (by simp [Occurrence.program?]) hprog2
      exact hnotHB (h1.trans (h2.trans h3))
    | pullOutRead d2 s2 pid2 k2 _ hp2 ha2 hprog2 _ _ iRel iWait iArr0 iW0 hRW hWA hAW hWj hR hW hA hG =>
      obtain ⟨hdEq, hkEq⟩ := outSplitsCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hs : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2)); subst hs
      have hiRel := ex_lt_rel hx hax hnoRel1 hR
      have h1 := hb_po (P := P) (w := w) (p := p) hiRel hx hR hprog1 (by simp [Occurrence.program?])
      have h2 := hb_meta_rf (w := w) (p := p) inv hRW hR hW
      have h3 := hb_po (P := P) (w := w) (p := p) hWA hW hA rfl rfl
      have h4 := hb_grid0_rf (w := w) (p := p) inv hAW hA hG
      have h5 := hb_po (P := P) (w := w) (p := p) hWj hG hy (by simp [Occurrence.program?]) hprog2
      exact hnotHB (h1.trans (h2.trans (h3.trans (h4.trans h5))))
    | inRead _ _ ha2 _ _ =>
      rcases ha2 with ha2 | ha2 <;> exact addr_ne_of_region (by simp [outSplitsCell, inSplitsCell, inOffCell]) (ha1.symm.trans ha2)
    | sendRead _ _ ha2 _ _ => exact addr_ne_of_region (by simp [outSplitsCell, sendCell]) (ha1.symm.trans ha2)
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [outSplitsCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [outSplitsCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, gridBarCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, localOffCell]) (ha1.symm.trans ha2)
    | pullSrcRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, srcOffCell]) (ha1.symm.trans ha2)
    | pullLocalRead _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, localOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, srcOffCell]) (ha1.symm.trans ha2)
  | exSrcWrite d1 s1 k1 _ hp1 ha1 hprog1 hk1 hm1 hnoRel1 =>
    subst hk1; subst hm1
    cases t2 with
    | exSrcWrite d2 s2 k2 _ hp2 ha2 hprog2 _ _ _ =>
      obtain ⟨_, hkEq⟩ := srcOffCell_inj (ha1.symm.trans ha2)
      have hs : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2)); subst hs
      exact hnotHB (hb_po hij hx hy hprog1 hprog2)
    | pullSrcRead d2 s2 pid2 k2 _ hp2 ha2 hprog2 _ _ iRel iWait iArr0 iW0 hRW hWA hAW hWj hR hW hA hG =>
      obtain ⟨hdEq, hkEq⟩ := srcOffCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hs : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2)); subst hs
      have hiRel := ex_lt_rel hx hax hnoRel1 hR
      have h1 := hb_po (P := P) (w := w) (p := p) hiRel hx hR hprog1 (by simp [Occurrence.program?])
      have h2 := hb_meta_rf (w := w) (p := p) inv hRW hR hW
      have h3 := hb_po (P := P) (w := w) (p := p) hWA hW hA rfl rfl
      have h4 := hb_grid0_rf (w := w) (p := p) inv hAW hA hG
      have h5 := hb_po (P := P) (w := w) (p := p) hWj hG hy (by simp [Occurrence.program?]) hprog2
      exact hnotHB (h1.trans (h2.trans (h3.trans (h4.trans h5))))
    | wbSrcWrite d2 s2 pid2 k2 _ hp2 ha2 hprog2 _ _ iRel iWait iArr0 iW0 hRW hWA hAW hWj hR hW hA hG =>
      obtain ⟨hdEq, hkEq⟩ := srcOffCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hs : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2)); subst hs
      have hiRel := ex_lt_rel hx hax hnoRel1 hR
      have h1 := hb_po (P := P) (w := w) (p := p) hiRel hx hR hprog1 (by simp [Occurrence.program?])
      have h2 := hb_meta_rf (w := w) (p := p) inv hRW hR hW
      have h3 := hb_po (P := P) (w := w) (p := p) hWA hW hA rfl rfl
      have h4 := hb_grid0_rf (w := w) (p := p) inv hAW hA hG
      have h5 := hb_po (P := P) (w := w) (p := p) hWj hG hy (by simp [Occurrence.program?]) hprog2
      exact hnotHB (h1.trans (h2.trans (h3.trans (h4.trans h5))))
    | inRead _ _ ha2 _ _ =>
      rcases ha2 with ha2 | ha2 <;> exact addr_ne_of_region (by simp [srcOffCell, inSplitsCell, inOffCell]) (ha1.symm.trans ha2)
    | sendRead _ _ ha2 _ _ => exact addr_ne_of_region (by simp [srcOffCell, sendCell]) (ha1.symm.trans ha2)
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [srcOffCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [srcOffCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | scanOutRead _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, localOffCell]) (ha1.symm.trans ha2)
    | pullOutRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | pullLocalRead _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, localOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, recvCell]) (ha1.symm.trans ha2)
  | scanOutRead d1 s1 k1 _ hp1 ha1 _ hk1 _ iRel iWait hRW hWi hR _ =>
    subst hk1
    cases t2 with
    | exOutWrite d2 s2 k2 _ hp2 ha2 _ _ _ hnoRel2 =>
      obtain ⟨hdEq, hkEq⟩ := outSplitsCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hs : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2)); subst hs
      exact hnoRel2 iRel (by omega) hR
    | inRead _ _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | sendRead _ _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | scanOutRead _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullOutRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullSrcRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullLocalRead _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [outSplitsCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [outSplitsCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, gridBarCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, localOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, srcOffCell]) (ha1.symm.trans ha2)
  | scanLocalWrite d1 k1 _ ha1 hprog1 hk1 hm1 =>
    subst hk1; subst hm1
    cases t2 with
    | scanLocalWrite d2 _ _ ha2 hprog2 _ _ =>
      have hd : d1 = d2 := Fin.ext (localOffCell_inj (ha1.symm.trans ha2)).1; subst hd
      exact hnotHB (hb_po hij hx hy hprog1 hprog2)
    | pullLocalRead d2 pid2 _ _ ha2 hprog2 _ _ iArr0 iW0 hAW hWj hA hG =>
      have hd : d1 = d2 := Fin.ext (localOffCell_inj (ha1.symm.trans ha2)).1; subst hd
      have hiArr0 : i < iArr0 := hGridBef d1 iArr0 hA i x k1 hx (ha1 ▸ hax)
      have h1 := hb_po (P := P) (w := w) (p := p) hiArr0 hx hA hprog1 (by simp [Occurrence.program?])
      have h2 := hb_grid0_rf (w := w) (p := p) inv hAW hA hG
      have h3 := hb_po (P := P) (w := w) (p := p) hWj hG hy (by simp [Occurrence.program?]) hprog2
      exact hnotHB (h1.trans (h2.trans h3))
    | inRead _ _ ha2 _ _ =>
      rcases ha2 with ha2 | ha2 <;> exact addr_ne_of_region (by simp [localOffCell, inSplitsCell, inOffCell]) (ha1.symm.trans ha2)
    | sendRead _ _ ha2 _ _ => exact addr_ne_of_region (by simp [localOffCell, sendCell]) (ha1.symm.trans ha2)
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [localOffCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [localOffCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [localOffCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [localOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [localOffCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanOutRead _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [localOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | pullOutRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [localOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | pullSrcRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [localOffCell, srcOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [localOffCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [localOffCell, srcOffCell]) (ha1.symm.trans ha2)
  | pullOutRead d1 s1 _ k1 _ hp1 ha1 _ hk1 _ iRel iWait iArr0 iW0 hRW hWA hAW hWi hR _ _ _ =>
    subst hk1
    cases t2 with
    | exOutWrite d2 s2 k2 _ hp2 ha2 _ _ _ hnoRel2 =>
      obtain ⟨hdEq, hkEq⟩ := outSplitsCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hs : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2)); subst hs
      exact hnoRel2 iRel (by omega) hR
    | inRead _ _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | sendRead _ _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | scanOutRead _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullOutRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullSrcRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullLocalRead _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [outSplitsCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [outSplitsCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, gridBarCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, localOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [outSplitsCell, srcOffCell]) (ha1.symm.trans ha2)
  | pullSrcRead d1 s1 pid1 k1 hk1Mem hp1 ha1 hprog1 hk1 _ iRel iWait iArr0 iW0 hRW hWA hAW hWi hR _ _ _ =>
    subst hk1
    cases t2 with
    | exSrcWrite d2 s2 k2 _ hp2 ha2 _ _ _ hnoRel2 =>
      obtain ⟨hdEq, hkEq⟩ := srcOffCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hs : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2)); subst hs
      exact hnoRel2 iRel (by omega) hR
    | wbSrcWrite d2 _ pid2 k2 hk2Mem _ ha2 hprog2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
      obtain ⟨hdEq, hkEq⟩ := srcOffCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hpid : pid1 = pid2 := tasks_ne hk1Mem (hkEq ▸ hk2Mem); subst hpid
      exact hnotHB (hb_po hij hx hy hprog1 hprog2)
    | inRead _ _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | sendRead _ _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | scanOutRead _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullOutRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullSrcRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullLocalRead _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [srcOffCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [srcOffCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, localOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, recvCell]) (ha1.symm.trans ha2)
  | pullLocalRead d1 _ _ _ ha1 _ hk1 _ iArr0 iW0 hAW hWi hA _ =>
    subst hk1
    cases t2 with
    | scanLocalWrite d2 k2 _ ha2 _ hk2 hm2 =>
      subst hk2; subst hm2
      have hd : d1 = d2 := Fin.ext (localOffCell_inj (ha1.symm.trans ha2)).1; subst hd
      have hjArr0 : j < iArr0 := hGridBef d1 iArr0 hA j y k2 hy (ha2 ▸ hay)
      omega
    | inRead _ _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | sendRead _ _ _ hk2 _ => subst hk2; simp [AccessKind.writes] at hwr
    | scanOutRead _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullOutRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullSrcRead _ _ _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | pullLocalRead _ _ _ _ _ _ hk2 _ _ _ _ _ _ _ => subst hk2; simp [AccessKind.writes] at hwr
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [localOffCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [localOffCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [localOffCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [localOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [localOffCell, srcOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [localOffCell, recvCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [localOffCell, srcOffCell]) (ha1.symm.trans ha2)
  | pullRecvWrite d1 pid1 k1 j1 hk1Mem hj1 ha1 hprog1 _ _ =>
    cases t2 with
    | pullRecvWrite d2 pid2 k2 j2 hk2Mem hj2 ha2 hprog2 _ _ =>
      obtain ⟨hdEq, hoff⟩ := recvCell_inj' (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      obtain ⟨hkEq, _⟩ := recv_inj P d1 (mem_tasks_lt hk1Mem) (mem_tasks_lt hk2Mem) hj1 hj2 hoff
      have hpid : pid1 = pid2 := tasks_ne hk1Mem (hkEq ▸ hk2Mem); subst hpid
      exact hnotHB (hb_po hij hx hy hprog1 hprog2)
    | inRead _ _ ha2 _ _ =>
      rcases ha2 with ha2 | ha2 <;> exact addr_ne_of_region (by simp [recvCell, inSplitsCell, inOffCell]) (ha1.symm.trans ha2)
    | sendRead _ _ ha2 _ _ => exact addr_ne_of_region (by simp [recvCell, sendCell]) (ha1.symm.trans ha2)
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [recvCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [recvCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [recvCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [recvCell, outSplitsCell]) (ha1.symm.trans ha2)
    | exSrcWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [recvCell, srcOffCell]) (ha1.symm.trans ha2)
    | scanOutRead _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [recvCell, outSplitsCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [recvCell, localOffCell]) (ha1.symm.trans ha2)
    | pullOutRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [recvCell, outSplitsCell]) (ha1.symm.trans ha2)
    | pullSrcRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [recvCell, srcOffCell]) (ha1.symm.trans ha2)
    | pullLocalRead _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [recvCell, localOffCell]) (ha1.symm.trans ha2)
    | wbSrcWrite _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [recvCell, srcOffCell]) (ha1.symm.trans ha2)
  | wbSrcWrite d1 s1 pid1 k1 hk1Mem hp1 ha1 hprog1 _ _ iRel iWait iArr0 iW0 hRW hWA hAW hWi hR _ _ _ =>
    cases t2 with
    | exSrcWrite d2 s2 k2 _ hp2 ha2 _ _ _ hnoRel2 =>
      obtain ⟨hdEq, hkEq⟩ := srcOffCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hs : s1 = s2 := Fin.ext (hp1.symm.trans (hkEq ▸ hp2)); subst hs
      exact hnoRel2 iRel (by omega) hR
    | pullSrcRead d2 _ pid2 k2 hk2Mem _ ha2 hprog2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
      obtain ⟨hdEq, hkEq⟩ := srcOffCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hpid : pid1 = pid2 := tasks_ne hk1Mem (hkEq ▸ hk2Mem); subst hpid
      exact hnotHB (hb_po hij hx hy hprog1 hprog2)
    | wbSrcWrite d2 _ pid2 k2 hk2Mem _ ha2 hprog2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
      obtain ⟨hdEq, hkEq⟩ := srcOffCell_inj (ha1.symm.trans ha2)
      have hd : d1 = d2 := Fin.ext hdEq; subst hd
      have hpid : pid1 = pid2 := tasks_ne hk1Mem (hkEq ▸ hk2Mem); subst hpid
      exact hnotHB (hb_po hij hx hy hprog1 hprog2)
    | inRead _ _ ha2 _ _ =>
      rcases ha2 with ha2 | ha2 <;> exact addr_ne_of_region (by simp [srcOffCell, inSplitsCell, inOffCell]) (ha1.symm.trans ha2)
    | sendRead _ _ ha2 _ _ => exact addr_ne_of_region (by simp [srcOffCell, sendCell]) (ha1.symm.trans ha2)
    | metaFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [srcOffCell, metaFlagCell]) (ha1.symm.trans ha2)
    | compFlag _ _ ha2 _ => exact addr_ne_of_region (by simp [srcOffCell, compFlagCell]) (ha1.symm.trans ha2)
    | gridBar _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, gridBarCell]) (ha1.symm.trans ha2)
    | exOutWrite _ _ _ _ _ ha2 _ _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | scanOutRead _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | scanLocalWrite _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, localOffCell]) (ha1.symm.trans ha2)
    | pullOutRead _ _ _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, outSplitsCell]) (ha1.symm.trans ha2)
    | pullLocalRead _ _ _ _ ha2 _ _ _ _ _ _ _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, localOffCell]) (ha1.symm.trans ha2)
    | pullRecvWrite _ _ _ _ _ _ ha2 _ _ _ => exact addr_ne_of_region (by simp [srcOffCell, recvCell]) (ha1.symm.trans ha2)

/-! ## 3. Fault freedom (`ts_noFault`) and `Safe` (`ts_safe`) -/

private theorem not_inFlight_of_noInit {h : History} (hni : NoInitiates h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq]
    intro heq
    rcases x with ⟨a, ev⟩; simp at heq; subst heq
    exact hni occ hocc a t hev
  simp only [Transfer.pending] at hpos
  omega

private theorem not_pendingFence_of_empty {c : Config TSPC} (he : c.pending = []) (x : Emission) :
    ¬ PendingFence c.toMachine x := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [he] at ho; cases ho)

private theorem tsStepNext_accessible {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2)
    (pc : TSPC) {h : Emission} {t : List Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext P normalCfg r pid pc = .emitGroup h t k) :
    h.event.AccessibleBy tsSymm h.actor := by
  intro ak p m hm
  cases pc <;> simp [tsStepNext, normalCfg] at hnext
  all_goals obtain ⟨rfl, rfl, _⟩ := hnext
  all_goals simp [Event.accesses] at hm
  all_goals obtain ⟨_, rfl, _⟩ := hm
  all_goals solve
    | (apply accessibleAt_local (cta r pid); simp [inSplitsCell, inOffCell, outSplitsCell, srcOffCell, localOffCell, recvCell, gridBarCell, cta, Agent.rankOf])
    | (apply accessibleAt_symm (cta r pid); exact ⟨_, rfl⟩; simp [tsSymm, outSplitsCell, srcOffCell, metaFlagCell, sendCell, compFlagCell])

private theorem waiting_step_or_blocked {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {c : Config TSPC} {g : GhostMap W} (inv : InvAt P init c g)
    {r : Fin W} {pid : Fin 2} {pc : TSPC} {e : Emission} {k : List (Option MemCell) → TSPC}
    (hg : g r pid = some (pc, Bool.true))
    (atPC : c.pc (cta r pid) = some (.waiting e [] k))
    (hnext : tsStepNext P normalCfg r pid pc = .emitGroup e [] k) :
    (∃ c', step (tsLaunch P w) c (.agent (cta r pid)) c') ∨
    BlockedGroup (tsLaunch P w) (cta r pid) c.toMachine [e] := by
  have hacc := tsStepNext_accessible P r pid pc hnext
  have hact := (tsStepNext_emits_self P normalCfg r pid pc hnext).2.1
  have hown : ∀ x ∈ [e], x.actor.within (cta r pid) := by
    intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_self _
  have havail : ∀ ak p m, (ak, p, m) ∈ e.event.accesses → ¬ InFlight c.toMachine.trace p :=
    fun _ p _ _ => not_inFlight_of_noInit inv.no_init p
  have hord : ¬ PendingFence c.toMachine e := not_pendingFence_of_empty inv.pending_empty e
  have hv : ValidPC P init r pid pc := by
    have hvg := inv.valid_ghost r pid; rw [hg] at hvg; exact hvg.1
  cases pc with
  | done => simp [tsStepNext] at hnext
  | exLoadSplit idx | exLoadOff idx _ | scanLoad _ _ | pullLoadSplit _ | pullLoadSrcOff _ _
  | pullLoadLocalOff _ _ _ | pullRowLoad _ _ _ _ _ | wbLoad _ =>
    simp [tsStepNext] at hnext; obtain ⟨rfl, rfl⟩ := hnext
    exact Or.inl ⟨_, .fire atPC hown (.cons hacc havail hord (.load _ _ _) (.nil _))⟩
  | exStoreSplit _ _ _ | exStoreOff _ _ | metaRel _ | scanStore _ _ _
  | pullRowStore _ _ _ _ _ _ | wbStore _ _ | compRel _ =>
    simp [tsStepNext] at hnext; obtain ⟨rfl, rfl⟩ := hnext
    exact Or.inl ⟨_, .fire atPC hown (.cons hacc havail hord (.store _ _ _ _) (.nil _))⟩
  | gridArr0 | gridArr1 =>
    simp [tsStepNext] at hnext; obtain ⟨rfl, rfl⟩ := hnext
    exact Or.inl ⟨_, .fire atPC hown (.cons hacc havail hord (.update _ _ _ _) (.nil _))⟩
  | metaWait peer =>
    simp [tsStepNext] at hnext; obtain ⟨rfl, rfl⟩ := hnext
    have hpeer : peer < W := hv.2
    have hmem := inv.metaFlag_mem r ⟨peer, hpeer⟩
    by_cases h1 : r.val < metaRelCount W (g ⟨peer, hpeer⟩ 0)
    · simp only [h1, ↓reduceIte] at hmem
      have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (metaFlagCell r.val peer)) = some 1 := by
        simp [Machine.count?, hmem]
      exact Or.inl ⟨_, .fire atPC hown (.cons hacc havail hord (.wait _ _ _ _ _ 1 hcnt rfl) (.nil _))⟩
    · simp only [h1, ↓reduceIte] at hmem
      have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (metaFlagCell r.val peer)) = some 0 := by
        simp [Machine.count?, hmem]
      exact Or.inr ⟨[], _, [], c.toMachine, [], rfl, .nil _, hacc, havail,
        Or.inr ⟨_, _, _, _, 0, rfl, rfl, hcnt, by simp [Cmp.holds]⟩⟩
  | gridWait0 =>
    simp [tsStepNext] at hnext; obtain ⟨rfl, rfl⟩ := hnext
    have hmem := inv.gridBar0_mem r
    let v := (if gridArr0Done (g r 0) = Bool.true then 1 else 0) +
             (if gridArr0Done (g r 1) = Bool.true then 1 else 0)
    have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (gridBarCell r.val 0)) = some v := by
      simp [Machine.count?, hmem, v]
    by_cases h2 : v = 2
    · exact Or.inl ⟨_, .fire atPC hown (.cons hacc havail hord (.wait _ _ _ _ _ v hcnt h2) (.nil _))⟩
    · exact Or.inr ⟨[], _, [], c.toMachine, [], rfl, .nil _, hacc, havail,
        Or.inr ⟨_, _, _, _, v, rfl, rfl, hcnt, h2⟩⟩
  | gridWait1 =>
    simp [tsStepNext] at hnext; obtain ⟨rfl, rfl⟩ := hnext
    have hmem := inv.gridBar1_mem r
    let v := (if gridArr1Done (g r 0) = Bool.true then 1 else 0) +
             (if gridArr1Done (g r 1) = Bool.true then 1 else 0)
    have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (gridBarCell r.val 1)) = some v := by
      simp [Machine.count?, hmem, v]
    by_cases h2 : v = 2
    · exact Or.inl ⟨_, .fire atPC hown (.cons hacc havail hord (.wait _ _ _ _ _ v hcnt h2) (.nil _))⟩
    · exact Or.inr ⟨[], _, [], c.toMachine, [], rfl, .nil _, hacc, havail,
        Or.inr ⟨_, _, _, _, v, rfl, rfl, hcnt, h2⟩⟩
  | compWait peer =>
    simp [tsStepNext] at hnext; obtain ⟨rfl, rfl⟩ := hnext
    have hpeer : peer < W := hv.2
    have hmem := inv.compFlag_mem r ⟨peer, hpeer⟩
    by_cases h1 : r.val < compRelCount W (g ⟨peer, hpeer⟩ 0)
    · simp only [h1, ↓reduceIte] at hmem
      have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (compFlagCell r.val peer)) = some 1 := by
        simp [Machine.count?, hmem]
      exact Or.inl ⟨_, .fire atPC hown (.cons hacc havail hord (.wait _ _ _ _ _ 1 hcnt rfl) (.nil _))⟩
    · simp only [h1, ↓reduceIte] at hmem
      have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (compFlagCell r.val peer)) = some 0 := by
        simp [Machine.count?, hmem]
      exact Or.inr ⟨[], _, [], c.toMachine, [], rfl, .nil _, hacc, havail,
        Or.inr ⟨_, _, _, _, 0, rfl, rfl, hcnt, by simp [Cmp.holds]⟩⟩

/-- No reachable configuration of `tsLaunch P w` is a `Fault`. -/
theorem ts_noFault {W : Nat} (P : Params W) (w : CellWrites) {init : DistState}
    (hpre : TSPre P init) :
    ∀ sched f, Run (tsLaunch P w) ((tsLaunch P w).initial init) sched f → ¬ Fault (tsLaunch P w) f := by
  intro sched f run hfault
  obtain ⟨g, inv⟩ := InvAt.of_run hpre run
  rcases hfault with ⟨a, cur, atPC, hnoStep, hbad⟩ | ⟨o, ho, _⟩
  · have hcta : ∃ r pid, ctaOf W a = some (r, pid) := by
      cases h : ctaOf W a with
      | none => rw [inv.pc_other a h] at atPC; cases atPC
      | some rp => exact ⟨rp.1, rp.2, rfl⟩
    obtain ⟨r, pid, hrole⟩ := hcta
    have haEq := ctaOf_eq_some hrole; subst haEq
    cases cur with
    | ready pc =>
      apply hnoStep
      exact ⟨_, .segment (seg := idleSegment (cta r pid)) atPC (by simp [tsLaunch, tsLaunchCfg]) rfl
        (fun p hp => by simp [idleSegment] at hp) rfl⟩
    | waiting h t k =>
      have hcur := inv.pc_cta r pid; rw [atPC] at hcur
      obtain ⟨pc, hg, _, hnext⟩ := ghostCursor_eq_waiting_iff.mp hcur.symm
      have hts : t = [] := (tsStepNext_emits_self P normalCfg r pid pc hnext).1
      subst hts
      rcases waiting_step_or_blocked inv hg atPC hnext with hstep | hblk
      · exact hnoStep hstep
      · apply hbad
        refine ⟨fun x hx => ?_, hblk⟩
        simp at hx; subst hx
        rw [(tsStepNext_emits_self P normalCfg r pid pc hnext).2.1]
        exact agent_within_self _
  · rw [inv.pending_empty] at ho; cases ho

/-- Universal `Safe (tsLaunch P w) init`: `SoundLaunch`, `DRF`, and fault freedom. -/
theorem ts_safe {W : Nat} (P : Params W) (w : CellWrites) {init : DistState}
    (hpre : TSPre P init) :
    Safe (tsLaunch P w) init :=
  ⟨tsLaunch_sound P normalCfg w, ts_drf P w hpre, ts_noFault P w hpre⟩

/-! ## 4. Deadlock-free progress (`ts_canComplete`, `ts_completes`) -/

private theorem exists_min_rank {W : Nat} (g : GhostMap W)
    (hne : ∃ r : Fin W, ∃ pid : Fin 2, g r pid ≠ none) :
    ∃ r : Fin W, ∃ pid : Fin 2, g r pid ≠ none ∧
      ∀ r' : Fin W, ∀ pid' : Fin 2, g r' pid' ≠ none →
        ghostRank (g r pid) ≤ ghostRank (g r' pid') := by
  let S : Finset (Fin W × Fin 2) := Finset.univ.filter (fun p => g p.1 p.2 ≠ none)
  have hS : S.Nonempty := by
    obtain ⟨r, pid, hr⟩ := hne
    exact ⟨(r, pid), Finset.mem_filter.mpr ⟨Finset.mem_univ _, hr⟩⟩
  obtain ⟨⟨r, pid⟩, hmem, hmin⟩ := S.exists_min_image (fun p => ghostRank (g p.1 p.2)) hS
  refine ⟨r, pid, (Finset.mem_filter.mp hmem).2, fun r' pid' hne' => ?_⟩
  exact hmin (r', pid') (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hne'⟩)

private theorem ghostRank_ge_of_min {W : Nat} {g : GhostMap W} {k : Nat}
    (hmin : ∀ r' : Fin W, ∀ pid' : Fin 2, g r' pid' ≠ none → k ≤ ghostRank (g r' pid'))
    (hk : k ≤ 12) (r' : Fin W) (pid' : Fin 2) :
    k ≤ ghostRank (g r' pid') := by
  by_cases h : g r' pid' = none
  · rw [h]; simp only [ghostRank]; omega
  · exact hmin r' pid' h

private theorem ts_progress_step {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {c : Config TSPC} {g : GhostMap W} (inv : InvAt P init c g) (hnc : ¬ Complete c) :
    ∃ ch c', step (tsLaunch P w) c ch c' := by
  have hsome : ∃ a cur, c.pc a = some cur := by
    by_contra hall
    apply hnc
    refine ⟨fun a => ?_, fun o ho => by rw [inv.pending_empty] at ho; cases ho⟩
    cases h : c.pc a with
    | none => rfl
    | some cur => exact (hall ⟨a, cur, h⟩).elim
  by_cases hready : ∃ a pc, c.pc a = some (.ready pc)
  · obtain ⟨a, pc, atPC⟩ := hready
    exact ⟨.agent a, _, .segment atPC (by simp [tsLaunch, tsLaunchCfg]; cases ctaOf W a <;> rfl) rfl
      (fun p hp => by simp [idleSegment] at hp) rfl⟩
  · have hne : ∃ r : Fin W, ∃ pid : Fin 2, g r pid ≠ none := by
      obtain ⟨a, cur, atPC⟩ := hsome
      cases hc : ctaOf W a with
      | none => rw [inv.pc_other a hc] at atPC; cases atPC
      | some rp =>
        have haEq := ctaOf_eq_some hc; subst haEq
        refine ⟨rp.1, rp.2, fun hnone => ?_⟩
        have hcur := inv.pc_cta rp.1 rp.2; rw [hnone] at hcur; simp [ghostCursor] at hcur
        rw [hcur] at atPC; cases atPC
    obtain ⟨r, pid, hneG, hmin⟩ := exists_min_rank g hne
    cases hg : g r pid with
    | none => exact (hneG hg).elim
    | some pb =>
      rcases pb with ⟨pc, b⟩
      cases b
      · exfalso; apply hready
        exact ⟨cta r pid, pc, by rw [inv.pc_cta r pid, hg]; rfl⟩
      · have hvg := inv.valid_ghost r pid; rw [hg] at hvg
        obtain ⟨hvalid, hnotDone⟩ := hvg
        have hcur := inv.pc_cta r pid; rw [hg] at hcur
        simp only [ghostCursor] at hcur
        cases hneNext : tsStepNext P normalCfg r pid pc with
        | finish =>
          cases pc <;> simp [tsStepNext, normalCfg] at hneNext
          exact (hnotDone rfl).elim
        | emitGroup e es k =>
          have hts : es = [] := (tsStepNext_emits_self P normalCfg r pid pc hneNext).1
          subst hts
          rw [hneNext] at hcur
          have hacc := tsStepNext_accessible P r pid pc hneNext
          have hact := (tsStepNext_emits_self P normalCfg r pid pc hneNext).2.1
          have hown : ∀ x ∈ [e], x.actor.within (cta r pid) := by
            intro x hx; simp at hx; subst hx; rw [hact]; exact agent_within_self _
          have havail : ∀ ak p m, (ak, p, m) ∈ e.event.accesses → ¬ InFlight c.toMachine.trace p :=
            fun _ p _ _ => not_inFlight_of_noInit inv.no_init p
          have hord : ¬ PendingFence c.toMachine e := not_pendingFence_of_empty inv.pending_empty e
          have hrankAll : ∀ r' pid', pcPhaseRank pc ≤ ghostRank (g r' pid') := fun r' pid' =>
            ghostRank_ge_of_min (k := pcPhaseRank pc)
              (fun r'' pid'' hne'' => by simpa [hg, ghostRank] using hmin r'' pid'' hne'')
              (by cases pc <;> simp [pcPhaseRank]) r' pid'
          cases pc with
          | done => exact (hnotDone rfl).elim
          | exLoadSplit _ | exLoadOff _ _ | scanLoad _ _ | pullLoadSplit _ | pullLoadSrcOff _ _
          | pullLoadLocalOff _ _ _ | pullRowLoad _ _ _ _ _ | wbLoad _ =>
            simp [tsStepNext] at hneNext; obtain ⟨rfl, rfl⟩ := hneNext
            exact ⟨.agent (cta r pid), _, .fire hcur hown (.cons hacc havail hord (.load _ _ _) (.nil _))⟩
          | exStoreSplit _ _ _ | exStoreOff _ _ | metaRel _ | scanStore _ _ _
          | pullRowStore _ _ _ _ _ _ | wbStore _ _ | compRel _ =>
            simp [tsStepNext] at hneNext; obtain ⟨rfl, rfl⟩ := hneNext
            exact ⟨.agent (cta r pid), _, .fire hcur hown (.cons hacc havail hord (.store _ _ _ _) (.nil _))⟩
          | gridArr0 | gridArr1 =>
            simp [tsStepNext] at hneNext; obtain ⟨rfl, rfl⟩ := hneNext
            exact ⟨.agent (cta r pid), _, .fire hcur hown (.cons hacc havail hord (.update _ _ _ _) (.nil _))⟩
          | metaWait peer =>
            simp [tsStepNext] at hneNext; obtain ⟨rfl, rfl⟩ := hneNext
            have hpeer : peer < W := hvalid.2
            have hge2 : 2 ≤ ghostRank (g ⟨peer, hpeer⟩ 0) := hrankAll ⟨peer, hpeer⟩ 0
            have hmr : metaRelCount W (g ⟨peer, hpeer⟩ 0) = W := by
              cases hgp : g ⟨peer, hpeer⟩ 0 with
              | none => simp [metaRelCount, ghostRank]
              | some q =>
                rcases q with ⟨pcq, bq⟩
                cases pcq <;> simp [hgp, ghostRank, pcPhaseRank] at hge2 <;> simp [metaRelCount, ghostRank, pcPhaseRank]
            have hmem := inv.metaFlag_mem r ⟨peer, hpeer⟩
            rw [hmr, if_pos r.isLt] at hmem
            have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (metaFlagCell r.val peer)) = some 1 := by
              simp [Machine.count?, hmem]
            exact ⟨.agent (cta r pid), _, .fire hcur hown (.cons hacc havail hord (.wait _ _ _ _ _ 1 hcnt rfl) (.nil _))⟩
          | gridWait0 =>
            simp [tsStepNext] at hneNext; obtain ⟨rfl, rfl⟩ := hneNext
            have h0 : gridArr0Done (g r 0) = Bool.true := by
              have := hrankAll r 0; simp [gridArr0Done]; exact this
            have h1 : gridArr0Done (g r 1) = Bool.true := by
              have := hrankAll r 1; simp [gridArr0Done]; exact this
            have hmem := inv.gridBar0_mem r
            rw [h0, h1] at hmem
            have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (gridBarCell r.val 0)) = some 2 := by
              simp [Machine.count?, hmem]
            exact ⟨.agent (cta r pid), _, .fire hcur hown (.cons hacc havail hord (.wait _ _ _ _ _ 2 hcnt rfl) (.nil _))⟩
          | gridWait1 =>
            simp [tsStepNext] at hneNext; obtain ⟨rfl, rfl⟩ := hneNext
            have h0 : gridArr1Done (g r 0) = Bool.true := by
              have := hrankAll r 0; simp [gridArr1Done]; exact this
            have h1 : gridArr1Done (g r 1) = Bool.true := by
              have := hrankAll r 1; simp [gridArr1Done]; exact this
            have hmem := inv.gridBar1_mem r
            rw [h0, h1] at hmem
            have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (gridBarCell r.val 1)) = some 2 := by
              simp [Machine.count?, hmem]
            exact ⟨.agent (cta r pid), _, .fire hcur hown (.cons hacc havail hord (.wait _ _ _ _ _ 2 hcnt rfl) (.nil _))⟩
          | compWait peer =>
            simp [tsStepNext] at hneNext; obtain ⟨rfl, rfl⟩ := hneNext
            have hpeer : peer < W := hvalid.2
            have hge11 : 11 ≤ ghostRank (g ⟨peer, hpeer⟩ 0) := hrankAll ⟨peer, hpeer⟩ 0
            have hcr : compRelCount W (g ⟨peer, hpeer⟩ 0) = W := by
              cases hgp : g ⟨peer, hpeer⟩ 0 with
              | none => simp [compRelCount, ghostRank]
              | some q =>
                rcases q with ⟨pcq, bq⟩
                cases pcq <;> simp [hgp, ghostRank, pcPhaseRank] at hge11 <;> simp [compRelCount, ghostRank, pcPhaseRank]
            have hmem := inv.compFlag_mem r ⟨peer, hpeer⟩
            rw [hcr, if_pos r.isLt] at hmem
            have hcnt : c.toMachine.count? (tsLaunch P w).initialCount (.word (compFlagCell r.val peer)) = some 1 := by
              simp [Machine.count?, hmem]
            exact ⟨.agent (cta r pid), _, .fire hcur hown (.cons hacc havail hord (.wait _ _ _ _ _ 1 hcnt rfl) (.nil _))⟩

private theorem canComplete_of_inv {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    (hpre : TSPre P init) :
    ∀ n (c : Config TSPC) (g : GhostMap W), InvAt P init c g → totalBudget P g ≤ n →
      ∃ rest f, Run (tsLaunch P w) c rest f ∧ Complete f := by
  intro n
  induction n with
  | zero =>
    intro c g inv hle
    by_cases hc : Complete c
    · exact ⟨[], c, .nil c, hc⟩
    · obtain ⟨ch, c', st⟩ := ts_progress_step (w := w) inv hc
      obtain ⟨g', _, hlt⟩ := inv.step hpre st
      omega
  | succ n ih =>
    intro c g inv hle
    by_cases hc : Complete c
    · exact ⟨[], c, .nil c, hc⟩
    · obtain ⟨ch, c', st⟩ := ts_progress_step (w := w) inv hc
      obtain ⟨g', inv', hlt⟩ := inv.step hpre st
      obtain ⟨rest, f, run', hcomp⟩ := ih c' g' inv' (by omega)
      exact ⟨ch :: rest, f, .cons st run', hcomp⟩

/-- Every reachable finite prefix of `tsLaunch P w` extends to a complete configuration. -/
theorem ts_canComplete {W : Nat} (P : Params W) (w : CellWrites) {init : DistState}
    (hpre : TSPre P init) :
    CanCompleteFromEveryPrefix (tsLaunch P w) init := by
  intro sched f run
  obtain ⟨g, inv⟩ := InvAt.of_run hpre run
  exact canComplete_of_inv hpre (totalBudget P g) f g inv (Nat.le_refl _)

/-- `tsLaunch P w` admits a complete, race-free run from every initial state satisfying `TSPre`. -/
theorem ts_completes {W : Nat} (P : Params W) (w : CellWrites) {init : DistState}
    (hpre : TSPre P init) :
    Completes (tsLaunch P w) init := by
  obtain ⟨sched, f, run, hcomp⟩ := ts_canComplete P w hpre [] _ (.nil _)
  exact ⟨sched, f, run, hcomp, ts_drf P w hpre sched f run⟩

/-! ## 5. Full S4 + S7 postcondition, `ImplementsAll`, and output uniqueness -/

private theorem ghost_none_of_complete {W : Nat} {P : Params W} {init : DistState}
    {f : Config TSPC} {g : GhostMap W} (inv : InvAt P init f g) (hcomp : Complete f)
    (r : Fin W) (pid : Fin 2) : g r pid = none := by
  have hpc := hcomp.1 (cta r pid)
  have hcur := inv.pc_cta r pid
  rw [hpc] at hcur
  cases hg : g r pid with
  | none => rfl
  | some pb =>
    rcases pb with ⟨pc, b⟩
    rw [hg] at hcur
    cases b
    · simp [ghostCursor] at hcur
    · have hnotDone : pc ≠ .done := by
        have hvg := inv.valid_ghost r pid; rw [hg] at hvg; exact hvg.2
      simp only [ghostCursor] at hcur
      cases hne : tsStepNext P normalCfg r pid pc with
      | finish =>
        cases pc <;> simp [tsStepNext, normalCfg] at hne
        exact (hnotDone rfl).elim
      | emitGroup _ _ _ => simp [hne, Next.cursor] at hcur

/-- Every complete run of `tsLaunch P w` satisfies `TSPost P init final` (exact `Delivered`,
signed S7 `AllToAllV`, exact metadata tables, completed sync flags, and frame preservation). -/
theorem ts_post {W : Nat} (P : Params W) (w : CellWrites) {init : DistState}
    (hpre : TSPre P init) :
    ∀ sched final, Run (tsLaunch P w) ((tsLaunch P w).initial init) sched final →
      Complete final → TSPost P init final := by
  intro sched final run hcomp
  obtain ⟨g, inv⟩ := InvAt.of_run hpre run
  have hnone : ∀ r pid, g r pid = none := ghost_none_of_complete inv hcomp
  have hdeliv : Delivered P init final.mem := by
    intro d k hk i hi
    have hcov : ∃ pid : Fin 2, k ∈ P.tasks d pid := by
      rcases (tasks_cover P d k).mpr hk with h0 | h1
      · exact ⟨0, h0⟩
      · exact ⟨1, h1⟩
    obtain ⟨pid, hkMem⟩ := hcov
    obtain ⟨tIdx, htIdx, hget⟩ := List.mem_iff_getElem.mp hkMem
    have hgetD : (P.tasks d pid).getD tIdx 0 = k := by
      simp [List.getD_eq_getElem?_getD, htIdx, hget]
    have hdone : pullRowDone tIdx i (g d pid) := by
      rw [hnone d pid]; simp [pullRowDone, ghostRank]
    have hmem := inv.recv_mem d pid tIdx htIdx i (by rw [hgetD]; exact hi) hdone
    rw [hgetD] at hmem; exact hmem
  refine ⟨hdeliv, fun dec e he => allToAllV_of_delivered P hdeliv dec he, ?_, ?_, ?_, inv.frame⟩
  · intro d k hk
    have hAllRel : ∀ s : Fin W, d.val < metaRelCount W (g s 0) := fun s => by
      rw [hnone s 0]; simp [metaRelCount, ghostRank, d.isLt]
    have hOut := inv.outSplits_ready hAllRel hk
    have hLoc := inv.localOff_ready (by rw [hnone d 0]; rfl) hk
    have hcov : ∃ pid : Fin 2, k ∈ P.tasks d pid := by
      rcases (tasks_cover P d k).mpr hk with h0 | h1
      · exact ⟨0, h0⟩
      · exact ⟨1, h1⟩
    obtain ⟨pid, hkMem⟩ := hcov
    obtain ⟨tIdx, htIdx, hget⟩ := List.mem_iff_getElem.mp hkMem
    have hgetD : (P.tasks d pid).getD tIdx 0 = k := by
      simp [List.getD_eq_getElem?_getD, htIdx, hget]
    have hWb : final.mem.cell (srcOffCell d.val k) = .of .nat (P.localOff d.val k) := by
      have hlt : tIdx < wbCount P d pid (g d pid) := by
        rw [hnone d pid]; simp [wbCount, ghostRank, htIdx]
      have hmem := inv.wb_mem d pid tIdx hlt htIdx
      rw [hgetD] at hmem; exact hmem
    exact ⟨readsNat_iff.mpr hOut, readsNat_iff.mpr hWb, readsNat_iff.mpr hLoc⟩
  · intro d s
    have hm := inv.metaFlag_mem d s
    have hc := inv.compFlag_mem d s
    rw [hnone s 0] at hm hc
    simp only [metaRelCount, compRelCount, ghostRank, Nat.not_lt_of_le (by omega : 1 ≤ 12),
      Nat.not_lt_of_le (by omega : 10 ≤ 12), ↓reduceIte, d.isLt] at hm hc
    exact ⟨readsNat_iff.mpr hm, readsNat_iff.mpr hc⟩
  · intro r
    have h0 := inv.gridBar0_mem r
    have h1 := inv.gridBar1_mem r
    rw [hnone r 0, hnone r 1] at h0 h1
    simp only [gridArr0Done, gridArr1Done, ghostRank] at h0 h1
    exact ⟨readsNat_iff.mpr h0, readsNat_iff.mpr h1⟩

/-- Universal S4 + S7 `ImplementsAll` judgment for `tsLaunch P w`. -/
theorem ts_implementsAll {W : Nat} (P : Params W) (w : CellWrites) {init : DistState}
    (hpre : TSPre P init) :
    ImplementsAll (tsLaunch P w) init (TSPost P init) :=
  ⟨ts_safe P w hpre, ts_post P w hpre⟩

/-- Every observable cell (delivered `recv_data`, `out_splits`, post-`cw` `source_offset`,
`local_split_offset`, sync flags, and untouched frame cells) has a unique `MemCell` value across
all complete schedules of `tsLaunch P w`. -/
theorem ts_unique_outputs {W : Nat} (P : Params W) (w : CellWrites) {init : DistState}
    (hpre : TSPre P init) {s₁ s₂ : Schedule} {f₁ f₂ : Config TSPC}
    (r₁ : Run (tsLaunch P w) ((tsLaunch P w).initial init) s₁ f₁) (c₁ : Complete f₁)
    (r₂ : Run (tsLaunch P w) ((tsLaunch P w).initial init) s₂ f₂) (c₂ : Complete f₂) :
    (∀ d : Fin W, ∀ k < P.nsplits, ∀ i < P.route.outSplits P.inSplits d.val k,
      f₁.mem.cell (recvCell d.val (P.localOff d.val k + i)) =
      f₂.mem.cell (recvCell d.val (P.localOff d.val k + i))) ∧
    (∀ d : Fin W, ∀ k < P.nsplits,
      f₁.mem.cell (outSplitsCell d.val k) = f₂.mem.cell (outSplitsCell d.val k) ∧
      f₁.mem.cell (srcOffCell d.val k) = f₂.mem.cell (srcOffCell d.val k) ∧
      f₁.mem.cell (localOffCell d.val k) = f₂.mem.cell (localOffCell d.val k)) ∧
    (∀ q, ¬ TSTouched P q → f₁.mem.cell q = f₂.mem.cell q) := by
  have p₁ := ts_post P w hpre s₁ f₁ r₁ c₁
  have p₂ := ts_post P w hpre s₂ f₂ r₂ c₂
  refine ⟨fun d k hk i hi => (p₁.1 d k hk i hi).trans (p₂.1 d k hk i hi).symm,
    fun d k hk => ?_, fun q hnt => (p₁.2.2.2.2.2 q hnt).trans (p₂.2.2.2.2.2 q hnt).symm⟩
  obtain ⟨ho1, hs1, hl1⟩ := p₁.2.2.1 d k hk
  obtain ⟨ho2, hs2, hl2⟩ := p₂.2.2.1 d k hk
  exact ⟨(readsNat_iff.mp ho1).trans (readsNat_iff.mp ho2).symm,
    (readsNat_iff.mp hs1).trans (readsNat_iff.mp hs2).symm,
    (readsNat_iff.mp hl1).trans (readsNat_iff.mp hl2).symm⟩

/-- Bundled headline theorem for K-M.20 (#285): `ImplementsAll`, `Completes`,
`CanCompleteFromEveryPrefix`, and the closed-form universal step bound `tsStepBound P`. -/
theorem ts_correct {W : Nat} (P : Params W) (w : CellWrites) {init : DistState}
    (hpre : TSPre P init) :
    ImplementsAll (tsLaunch P w) init (TSPost P init) ∧
    Completes (tsLaunch P w) init ∧
    CanCompleteFromEveryPrefix (tsLaunch P w) init ∧
    (∀ sched f, Run (tsLaunch P w) ((tsLaunch P w).initial init) sched f →
      sched.length ≤ tsStepBound P) :=
  ⟨ts_implementsAll P w hpre, ts_completes P w hpre, ts_canComplete P w hpre,
    fun _ _ run => ts_step_bound hpre run⟩

/-! ## 6. Axiom and trust-assumption pins -/

#axiomsClean ts_drf
/--
info: Trust assumptions used by ts_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_drf

#axiomsClean ts_safe
/--
info: Trust assumptions used by ts_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_safe

#axiomsClean ts_canComplete
/--
info: Trust assumptions used by ts_canComplete:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_canComplete

#axiomsClean ts_completes
/--
info: Trust assumptions used by ts_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_completes

#axiomsClean ts_implementsAll
/--
info: Trust assumptions used by ts_implementsAll:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_implementsAll

#axiomsClean ts_unique_outputs
/--
info: Trust assumptions used by ts_unique_outputs:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_unique_outputs

#axiomsClean ts_correct
/--
info: Trust assumptions used by ts_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_correct

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof
