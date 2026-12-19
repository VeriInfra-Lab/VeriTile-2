import bench.tilelang.moe.all_to_all_vdev_2d_offset_proof.Invariant

/-!
# K-M.20 (#285): TileScale `all_to_all_vdev_2d_offset` — Fire-Step Preservation & Step Bound

Proves `InvAt.step` (every S4 `step` of `tsLaunch P w` preserves `InvAt` and strictly decreases
`totalBudget P g`), `InvAt.of_run`, `RunInv.of_run`, and the closed-form universal step bound
`ts_step_bound`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart

/-! ## 1. Singleton `FireGroup` unpacking and small helpers -/

private theorem fireGroup_singleton {P : Type} {l : Launch P} {a : Agent} {m : Machine}
    {e : Emission} {final : Machine} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [e] final vs) :
    ∃ mem' pend' v,
      Fire l m e mem' pend' v ∧
      final = ⟨mem', m.history ++ [.issued a e], pend'⟩ ∧
      vs = [v] := by
  cases fg with
  | cons _ _ _ hfire rest =>
    cases rest with
    | nil => exact ⟨_, _, _, hfire, rfl, rfl⟩

private theorem noInit_append_nonInit {h : History} (hni : NoInitiates h) {a : Agent} {e : Emission}
    (hnot : ∀ t, e.event ≠ .initiate t) : NoInitiates (h ++ [.issued a e]) := by
  intro x hx b t hev
  rcases List.mem_append.mp hx with hx | hx
  · exact hni x hx b t hev
  · rw [List.mem_singleton.mp hx] at hev
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
    exact hnot t hev.2

private theorem hist_access_append {W : Nat} {P : Params W} {h : History} {a : Agent} {e : Emission}
    (hprev : ∀ i occ addr ak m, h[i]? = some occ → occ.access addr ak m → AccessTag P h i occ addr ak m)
    (hnew : ∀ addr ak m, (ak, addr, m) ∈ e.event.accesses →
      AccessTag P (h ++ [.issued a e]) h.length (.issued a e) addr ak m) :
    ∀ i occ addr ak m, (h ++ [.issued a e])[i]? = some occ → occ.access addr ak m →
      AccessTag P (h ++ [.issued a e]) i occ addr ak m := by
  intro i occ addr ak m hi hacc
  rcases getElem?_append_cases hi with ⟨hlt, hget⟩ | ⟨rfl, rfl⟩
  · exact (hprev i occ addr ak m hget hacc).append hlt
  · exact hnew addr ak m hacc

private theorem getD_mem_tasks {W : Nat} {P : Params W} {r : Fin W} {pid : Fin 2} {tIdx : Nat}
    (ht : tIdx < (P.tasks r pid).length) :
    (P.tasks r pid).getD tIdx 0 ∈ P.tasks r pid := by
  have hget : (P.tasks r pid).getD tIdx 0 = (P.tasks r pid)[tIdx] := by
    simp [List.getD_eq_getElem?_getD, ht]
  rw [hget]; exact List.getElem_mem ht

private theorem getD_tasks_inj {W : Nat} {P : Params W} {r : Fin W} {pid : Fin 2} {t1 t2 : Nat}
    (h1 : t1 < (P.tasks r pid).length) (h2 : t2 < (P.tasks r pid).length)
    (heq : (P.tasks r pid).getD t1 0 = (P.tasks r pid).getD t2 0) : t1 = t2 := by
  have g1 : (P.tasks r pid).getD t1 0 = (P.tasks r pid)[t1] := by
    simp [List.getD_eq_getElem?_getD, h1]
  have g2 : (P.tasks r pid).getD t2 0 = (P.tasks r pid)[t2] := by
    simp [List.getD_eq_getElem?_getD, h2]
  rw [g1, g2] at heq
  exact (List.Nodup.getElem_inj_iff (tasks_nodup P r pid)).mp heq

private theorem pcRem_afterPullTask {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) (tIdx : Nat) :
    pcRem P r pid (afterPullTask P r pid tIdx) = restPullSteps P r pid tIdx + tailAfterPull P r pid := by
  unfold afterPullTask
  split_ifs with h
  · simp only [pcRem, restPullSteps_cons P r pid h, Nat.add_assoc]
  · rw [restPullSteps_eq_zero P r pid (by omega), Nat.zero_add]; rfl

private theorem pcRem_afterWbTask {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) (tIdx : Nat)
    (hle : tIdx ≤ (P.tasks r pid).length) :
    pcRem P r pid (afterWbTask P r pid tIdx) =
      4 * ((P.tasks r pid).length - tIdx) + (if pid.val = 0 then 4 * W + 1 else 1) := by
  unfold afterWbTask
  by_cases h1 : tIdx < (P.tasks r pid).length
  · simp only [h1, ↓reduceIte, pcRem]; split_ifs <;> omega
  · have heq : (P.tasks r pid).length - tIdx = 0 := by omega
    by_cases h2 : pid.val = 0
    · simp only [h1, h2, ↓reduceIte, pcRem, heq]; omega
    · simp only [h1, h2, ↓reduceIte, pcRem, heq]

private theorem pcRem_afterMetaPhase {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) :
    pcRem P r pid (afterMetaPhase P) =
      4 * P.nsplits + 4 + restPullSteps P r pid 0 + tailAfterPull P r pid := by
  unfold afterMetaPhase
  split_ifs with h
  · simp only [pcRem]; omega
  · have h0 : P.nsplits = 0 := by omega
    rw [h0]; simp only [pcRem, Nat.mul_zero, Nat.zero_add]

private theorem localOff_succ {W : Nat} (P : Params W) (d k : Nat) :
    P.localOff d (k + 1) = P.localOff d k + P.route.outSplits P.inSplits d k := by
  simp [Params.localOff, Route.localOffSpec, Route.exclScan]

private theorem ex_write_not_in_other {W : Nat} {P : Params W} {s : Fin W} {idx : Nat}
    (hidx : idx < P.nsplits) :
    P.route.exPeer s.val idx < W ∧ P.route.exDst s.val idx < P.nsplits ∧
    P.route.taskPeer (P.route.exDst s.val idx) = s.val ∧
    P.route.exLd s.val idx = P.route.sendIdx (P.route.exPeer s.val idx) (P.route.taskExpert (P.route.exDst s.val idx)) := by
  obtain ⟨hp, he⟩ := P.route.ex_bounds s.isLt hidx
  have hdst : P.route.exDst s.val idx = P.route.recvIdx s.val (P.route.exExpert idx) := P.route.ex_dst s.val idx
  obtain ⟨hdstLt, htp, hte⟩ := P.route.recvIdx_decode s.isLt he
  rw [← hdst] at hdstLt htp hte
  refine ⟨hp, hdstLt, htp, ?_⟩
  rw [P.route.ex_ld, hte]

private theorem ex_cell_inj {W : Nat} {P : Params W} {s1 s2 : Fin W} {i1 i2 : Nat}
    (hi1 : i1 < P.nsplits) (hi2 : i2 < P.nsplits)
    (hp : P.route.exPeer s1.val i1 = P.route.exPeer s2.val i2)
    (hd : P.route.exDst s1.val i1 = P.route.exDst s2.val i2) : s1 = s2 ∧ i1 = i2 := by
  obtain ⟨hp1, hd1, _, _⟩ := ex_write_not_in_other (P := P) (s := s1) hi1
  obtain ⟨⟨w0, -, huniq⟩, -⟩ := P.route.exchange_writes_exactly_once hp1 hd1
  have eq1 := huniq (s1.val, i1) ⟨s1.isLt, hi1, rfl, rfl⟩
  have eq2 := huniq (s2.val, i2) ⟨s2.isLt, hi2, hp.symm, hd.symm⟩
  have eq12 := eq1.trans eq2.symm
  exact ⟨Fin.ext (congrArg Prod.fst eq12), congrArg Prod.snd eq12⟩

private theorem lift_gridWait0_synced {W : Nat} {h : History} {x : Occurrence}
    {d : Fin W} {pid : Fin 2} {iArr0 iW0 : Nat}
    (h1 : iArr0 < iW0) (h2 : iW0 < h.length)
    (hA : h[iArr0]? = some (.issued (cta d 0) (gridArrEmit d 0 0)))
    (hG : h[iW0]? = some (.issued (cta d pid) (gridWaitEmit d pid 0)))
    (hmw : ∀ s : Fin W, ∃ iRel iWait, iRel < iWait ∧ iWait < iArr0 ∧
      h[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)) ∧
      h[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s))) :
    ∃ iA iW, iA < iW ∧ iW < (h ++ [x]).length ∧
      (h ++ [x])[iA]? = some (.issued (cta d 0) (gridArrEmit d 0 0)) ∧
      (h ++ [x])[iW]? = some (.issued (cta d pid) (gridWaitEmit d pid 0)) ∧
      (∀ s : Fin W, ∃ iRel iWait, iRel < iWait ∧ iWait < iA ∧
        (h ++ [x])[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)) ∧
        (h ++ [x])[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s))) := by
  refine ⟨iArr0, iW0, h1, by simp; omega,
    by rw [List.getElem?_append_left (by omega)]; exact hA,
    by rw [List.getElem?_append_left h2]; exact hG, fun s => ?_⟩
  obtain ⟨iRel, iWait, hr1, hr2, hR, hW⟩ := hmw s
  exact ⟨iRel, iWait, hr1, hr2,
    by rw [List.getElem?_append_left (by omega)]; exact hR,
    by rw [List.getElem?_append_left (by omega)]; exact hW⟩

/-! ## 2. Generic preservation builder for plain-load fires -/

private theorem mkPlainLoadFire {W : Nat} {P : Params W} {init : DistState}
    {c : Config TSPC} {g : GhostMap W} (inv : InvAt P init c g)
    {r : Fin W} {pid : Fin 2} {pc nextPC : TSPC} {p : Addr}
    (hg : g r pid = some (pc, Bool.true))
    (hnextValid : ValidPC P init r pid nextPC)
    (hCta1 : pid = 1 → 4 ≤ pcPhaseRank nextPC)
    (hExS : exSplitCount P (some (nextPC, Bool.false)) = exSplitCount P (some (pc, Bool.true)))
    (hExO : exOffCount P (some (nextPC, Bool.false)) = exOffCount P (some (pc, Bool.true)))
    (hMR : metaRelCount W (some (nextPC, Bool.false)) = metaRelCount W (some (pc, Bool.true)))
    (hMW : metaWaitCount W (some (nextPC, Bool.false)) = metaWaitCount W (some (pc, Bool.true)))
    (hSc : scanCount P (some (nextPC, Bool.false)) = scanCount P (some (pc, Bool.true)))
    (hGA0 : gridArr0Done (some (nextPC, Bool.false)) = gridArr0Done (some (pc, Bool.true)))
    (hGW0 : gridWait0Done (some (nextPC, Bool.false)) = gridWait0Done (some (pc, Bool.true)))
    (hGA1 : gridArr1Done (some (nextPC, Bool.false)) = gridArr1Done (some (pc, Bool.true)))
    (hGW1 : gridWait1Done (some (nextPC, Bool.false)) = gridWait1Done (some (pc, Bool.true)))
    (hPull : ∀ tIdx < (P.tasks r pid).length,
      let k := (P.tasks r pid).getD tIdx 0
      ∀ i < P.route.outSplits P.inSplits r.val k,
      pullRowDone tIdx i (some (nextPC, Bool.false)) → pullRowDone tIdx i (some (pc, Bool.true)))
    (hWb : wbCount P r pid (some (nextPC, Bool.false)) = wbCount P r pid (some (pc, Bool.true)))
    (hCR : compRelCount W (some (nextPC, Bool.false)) = compRelCount W (some (pc, Bool.true)))
    (hCW : compWaitCount W (some (nextPC, Bool.false)) = compWaitCount W (some (pc, Bool.true)))
    (hBdg : pcRem P r pid nextPC < pcRem P r pid pc - 1)
    (hTag : AccessTag P (c.history ++ [.issued (cta r pid) ⟨cta r pid, .access .load p .plain, .noValue⟩])
      c.history.length (.issued (cta r pid) ⟨cta r pid, .access .load p .plain, .noValue⟩) p .load .plain) :
    let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
    let c' : Config TSPC := {
      mem := c.mem
      history := c.history ++ [.issued (cta r pid) e]
      pending := []
      pc := Function.update c.pc (cta r pid) (some (.ready nextPC))
    }
    ∃ g', InvAt P init c' g' ∧ totalBudget P g' < totalBudget P g := by
  let e : Emission := ⟨cta r pid, .access .load p .plain, .noValue⟩
  let g' := updateGhost g r pid (some (nextPC, Bool.false))
  have hExSAll : ∀ s, exSplitCount P (g' s 0) = exSplitCount P (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hExS]
    · simp [g', updateGhost, h]
  have hExOAll : ∀ s, exOffCount P (g' s 0) = exOffCount P (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hExO]
    · simp [g', updateGhost, h]
  have hMRAll : ∀ s, metaRelCount W (g' s 0) = metaRelCount W (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hMR]
    · simp [g', updateGhost, h]
  have hMWAll : ∀ d, metaWaitCount W (g' d 0) = metaWaitCount W (g d 0) := fun d => by
    by_cases h : d = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hMW]
    · simp [g', updateGhost, h]
  have hScAll : ∀ d, scanCount P (g' d 0) = scanCount P (g d 0) := fun d => by
    by_cases h : d = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hSc]
    · simp [g', updateGhost, h]
  have hGA0All : ∀ d p', gridArr0Done (g' d p') = gridArr0Done (g d p') := fun d p' => by
    by_cases h : d = r ∧ p' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hg, hGA0]
    · simp [g', updateGhost, h]
  have hGW0All : ∀ d p', gridWait0Done (g' d p') = gridWait0Done (g d p') := fun d p' => by
    by_cases h : d = r ∧ p' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hg, hGW0]
    · simp [g', updateGhost, h]
  have hGA1All : ∀ d p', gridArr1Done (g' d p') = gridArr1Done (g d p') := fun d p' => by
    by_cases h : d = r ∧ p' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hg, hGA1]
    · simp [g', updateGhost, h]
  have hGW1All : ∀ d p', gridWait1Done (g' d p') = gridWait1Done (g d p') := fun d p' => by
    by_cases h : d = r ∧ p' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hg, hGW1]
    · simp [g', updateGhost, h]
  have hWbAll : ∀ d p', wbCount P d p' (g' d p') = wbCount P d p' (g d p') := fun d p' => by
    by_cases h : d = r ∧ p' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hg, hWb]
    · simp [g', updateGhost, h]
  have hCRAll : ∀ s, compRelCount W (g' s 0) = compRelCount W (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hCR]
    · simp [g', updateGhost, h]
  have hCWAll : ∀ d, compWaitCount W (g' d 0) = compWaitCount W (g d 0) := fun d => by
    by_cases h : d = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hCW]
    · simp [g', updateGhost, h]
  have hNoWriteNew : ∀ addr ak m, (Occurrence.issued (cta r pid) e).access addr ak m → ak.writes = Bool.false := by
    intro addr ak m hacc; simp [Occurrence.access, e, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; rfl
  refine ⟨g', {
    pending_empty := rfl
    no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
    pc_cta := fun r' pid' => by
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor]
      · have hne : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
        simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
    pc_other := fun b hnone => by
      have hne : b ≠ cta r pid := by intro heq; subst heq; simp at hnone
      simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
    valid_ghost := fun r' pid' => by
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', ValidGhost, hnextValid]
      · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
    cta1_ge4 := fun r' => by
      by_cases h : r' = r ∧ (1 : Fin 2) = pid
      · rcases h with ⟨rfl, h1⟩; subst h1; simp [g', ghostRank, hCta1 rfl]
      · simp [g', updateGhost, h]; exact inv.cta1_ge4 r'
    frame := inv.frame
    outSplits_mem := fun s idx hlt => inv.outSplits_mem s idx (by rwa [← hExSAll])
    srcOff_pre_mem := fun s idx hlt hns hnowb =>
      inv.srcOff_pre_mem s idx (by rwa [← hExOAll]) hns
        (fun d hd pid' t ht hk => by rw [← hWbAll]; exact hnowb d hd pid' t ht hk)
    localOff_mem := fun d k hlt => inv.localOff_mem d k (by rwa [← hScAll])
    recv_mem := fun d p' t ht i hi hd => by
      have hdOld : pullRowDone t i (g d p') := by
        by_cases h : d = r ∧ p' = pid
        · rcases h with ⟨rfl, rfl⟩; rw [hg]; exact hPull t ht i hi (by simpa [g'] using hd)
        · simp [g', updateGhost, h] at hd; exact hd
      exact inv.recv_mem d p' t ht i hi hdOld
    wb_mem := fun d p' t hlt => inv.wb_mem d p' t (by rwa [← hWbAll])
    metaFlag_mem := fun d s => by rw [hMRAll]; exact inv.metaFlag_mem d s
    compFlag_mem := fun d s => by rw [hCRAll]; exact inv.compFlag_mem d s
    gridBar0_mem := fun r' => by rw [hGA0All, hGA0All]; exact inv.gridBar0_mem r'
    gridBar1_mem := fun r' => by rw [hGA1All, hGA1All]; exact inv.gridBar1_mem r'
    metaRel_hist := fun s d hrel => by
      rw [hMRAll] at hrel
      obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s d hrel
      refine ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
        fun i occ ak m hi hne hacc => ?_⟩
      rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
      · exact huniq i occ ak m hgeti hne hacc
      · exact hNoWriteNew _ _ _ hacc
    metaFlag_unwritten := fun s d hnr i occ ak m hi hacc => by
      rw [hMRAll] at hnr
      rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
      · exact inv.metaFlag_unwritten s d hnr i occ ak m hgeti hacc
      · exact hNoWriteNew _ _ _ hacc
    metaWait_synced := fun d s hlt => by
      rw [hMWAll] at hlt
      obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d s hlt
      exact ⟨by rw [hMRAll]; exact hrel, iRel, iWait, h1, by simp; omega,
        by rw [List.getElem?_append_left (by omega)]; exact hR,
        by rw [List.getElem?_append_left h2]; exact hW⟩
    gridArr0_hist := fun d harr => by
      rw [hGA0All] at harr
      obtain ⟨iArr0, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d harr
      refine ⟨iArr0, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
        fun i occ k hi hacc => ?_, fun s => ?_⟩
      · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
        · exact hbef i occ k hgeti hacc
        · exact absurd (hNoWriteNew _ _ _ hacc) (by decide)
      · obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s
        exact ⟨iRel, iWait, h1, h2,
          by rw [List.getElem?_append_left (by omega)]; exact hR,
          by rw [List.getElem?_append_left (by omega)]; exact hW⟩
    gridWait0_synced := fun d p' hw => by
      rw [hGW0All] at hw
      obtain ⟨h0, h1, iArr0, iW0, hlt1, hlt2, hA, hG, hmw⟩ := inv.gridWait0_synced d p' hw
      exact ⟨by rw [hGA0All]; exact h0, by rw [hGA0All]; exact h1,
        lift_gridWait0_synced hlt1 hlt2 hA hG hmw⟩
    gridWait1_synced := fun d p' hw => by
      rw [hGW1All] at hw
      obtain ⟨h0, h1⟩ := inv.gridWait1_synced d p' hw
      exact ⟨by rw [hGA1All]; exact h0, by rw [hGA1All]; exact h1⟩
    compWait_synced := fun d s hlt => by
      rw [hCWAll] at hlt; rw [hCRAll]; exact inv.compWait_synced d s hlt
    hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
      simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact hTag)
  }, totalBudget_updateGhost_lt P g r pid _ (by rw [hg]; exact hBdg)⟩

/-! ## 3. Generic preservation builder for plain-store fires -/

private theorem inv_metaFlag_mem_eq {W : Nat} {P : Params W} {init : DistState} {c : Config TSPC}
    {g : GhostMap W} (inv : InvAt P init c g) {d s : Fin W}
    (h1 : c.mem.cell (metaFlagCell d.val s.val) = .of .nat 1) :
    d.val < metaRelCount W (g s 0) := by
  have hm := inv.metaFlag_mem d s
  rw [h1] at hm
  by_contra hlt
  simp [hlt] at hm
  have := congrArg (fun x : MemCell => x.readAs .nat) hm
  simp at this

private theorem inv_compFlag_mem_eq {W : Nat} {P : Params W} {init : DistState} {c : Config TSPC}
    {g : GhostMap W} (inv : InvAt P init c g) {d s : Fin W}
    (h1 : c.mem.cell (compFlagCell d.val s.val) = .of .nat 1) :
    d.val < compRelCount W (g s 0) := by
  have hm := inv.compFlag_mem d s
  rw [h1] at hm
  by_contra hlt
  simp [hlt] at hm
  have := congrArg (fun x : MemCell => x.readAs .nat) hm
  simp at this

private theorem inv_gridBar0_eq2 {W : Nat} {P : Params W} {init : DistState} {c : Config TSPC}
    {g : GhostMap W} (inv : InvAt P init c g) {r : Fin W}
    (h2 : c.mem.cell (gridBarCell r.val 0) = .of .nat 2) :
    gridArr0Done (g r 0) = Bool.true ∧ gridArr0Done (g r 1) = Bool.true := by
  have hm := inv.gridBar0_mem r
  rw [h2] at hm
  have hval := congrArg (fun x : MemCell => x.readAs .nat) hm
  simp only [MemCell.readAs_of_same, Option.some.injEq] at hval
  cases h0 : gridArr0Done (g r 0) <;> cases h1 : gridArr0Done (g r 1) <;> simp [h0, h1] at hval ⊢

private theorem inv_gridBar1_eq2 {W : Nat} {P : Params W} {init : DistState} {c : Config TSPC}
    {g : GhostMap W} (inv : InvAt P init c g) {r : Fin W}
    (h2 : c.mem.cell (gridBarCell r.val 1) = .of .nat 2) :
    gridArr1Done (g r 0) = Bool.true ∧ gridArr1Done (g r 1) = Bool.true := by
  have hm := inv.gridBar1_mem r
  rw [h2] at hm
  have hval := congrArg (fun x : MemCell => x.readAs .nat) hm
  simp only [MemCell.readAs_of_same, Option.some.injEq] at hval
  cases h0 : gridArr1Done (g r 0) <;> cases h1 : gridArr1Done (g r 1) <;> simp [h0, h1] at hval ⊢

private theorem mkPlainStoreFire {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {c : Config TSPC} {g : GhostMap W} (inv : InvAt P init c g)
    {r : Fin W} {pid : Fin 2} {pc nextPC : TSPC} {p : Addr} {val : MemCell}
    (hg : g r pid = some (pc, Bool.true))
    (hnextValid : ValidPC P init r pid nextPC)
    (hTouched : TSTouched P p)
    (hNotMetaFlag : ∀ d s : Fin W, p ≠ metaFlagCell d.val s.val)
    (hNotCompFlag : ∀ d s : Fin W, p ≠ compFlagCell d.val s.val)
    (hNotGridBar : ∀ (r' : Fin W) (b : Nat), p ≠ gridBarCell r'.val b)
    (hMR : metaRelCount W (some (nextPC, Bool.false)) = metaRelCount W (some (pc, Bool.true)))
    (hMW : metaWaitCount W (some (nextPC, Bool.false)) = metaWaitCount W (some (pc, Bool.true)))
    (hGA0 : gridArr0Done (some (nextPC, Bool.false)) = gridArr0Done (some (pc, Bool.true)))
    (hGW0 : gridWait0Done (some (nextPC, Bool.false)) = gridWait0Done (some (pc, Bool.true)))
    (hGA1 : gridArr1Done (some (nextPC, Bool.false)) = gridArr1Done (some (pc, Bool.true)))
    (hGW1 : gridWait1Done (some (nextPC, Bool.false)) = gridWait1Done (some (pc, Bool.true)))
    (hCR : pid = 0 → compRelCount W (some (nextPC, Bool.false)) = compRelCount W (some (pc, Bool.true)))
    (hCW : pid = 0 → compWaitCount W (some (nextPC, Bool.false)) = compWaitCount W (some (pc, Bool.true)))
    (hCta1 : pid = 1 → 4 ≤ pcPhaseRank nextPC)
    (hOutMem : ∀ s : Fin W, ∀ idx < exSplitCount P (updateGhost g r pid (some (nextPC, Bool.false)) s 0),
      idx < P.nsplits →
      (w.put c.mem p val).cell (outSplitsCell (P.route.exPeer s.val idx) (P.route.exDst s.val idx)) =
        .of .nat (P.inSplits s.val (P.route.exLd s.val idx)))
    (hSrcMem : ∀ s : Fin W, ∀ idx < exOffCount P (updateGhost g r pid (some (nextPC, Bool.false)) s 0),
      idx < P.nsplits →
      (∀ d : Fin W, d.val = P.route.exPeer s.val idx →
        ∀ pid' : Fin 2, ∀ tIdx < (P.tasks d pid').length,
          (P.tasks d pid').getD tIdx 0 = P.route.exDst s.val idx →
          wbCount P d pid' (updateGhost g r pid (some (nextPC, Bool.false)) d pid') ≤ tIdx) →
      (w.put c.mem p val).cell (srcOffCell (P.route.exPeer s.val idx) (P.route.exDst s.val idx)) =
        .of .nat (P.inOff s.val (P.route.exLd s.val idx)))
    (hLocMem : ∀ d : Fin W, ∀ k < scanCount P (updateGhost g r pid (some (nextPC, Bool.false)) d 0),
      k < P.nsplits → (w.put c.mem p val).cell (localOffCell d.val k) = .of .nat (P.localOff d.val k))
    (hRecvMem : ∀ d : Fin W, ∀ pid' : Fin 2, ∀ tIdx < (P.tasks d pid').length,
      let k := (P.tasks d pid').getD tIdx 0
      ∀ i < P.route.outSplits P.inSplits d.val k,
      pullRowDone tIdx i (updateGhost g r pid (some (nextPC, Bool.false)) d pid') →
      (w.put c.mem p val).cell (recvCell d.val (P.localOff d.val k + i)) =
        init.cell (sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i)))
    (hWbMem : ∀ d : Fin W, ∀ pid' : Fin 2, ∀ tIdx < wbCount P d pid' (updateGhost g r pid (some (nextPC, Bool.false)) d pid'),
      tIdx < (P.tasks d pid').length →
      let k := (P.tasks d pid').getD tIdx 0
      (w.put c.mem p val).cell (srcOffCell d.val k) = .of .nat (P.localOff d.val k))
    (hNoLocAfterArr0 : ∀ d : Fin W, gridArr0Done (g d 0) = Bool.true →
      ∀ k, p = localOffCell d.val k → False)
    (hTag : AccessTag P (c.history ++ [.issued (cta r pid) ⟨cta r pid, .access .store p .plain, .store val⟩])
      c.history.length (.issued (cta r pid) ⟨cta r pid, .access .store p .plain, .store val⟩) p .store .plain)
    (hBdg : pcRem P r pid nextPC < pcRem P r pid pc - 1) :
    let e : Emission := ⟨cta r pid, .access .store p .plain, .store val⟩
    let c' : Config TSPC := {
      mem := w.put c.mem p val
      history := c.history ++ [.issued (cta r pid) e]
      pending := []
      pc := Function.update c.pc (cta r pid) (some (.ready nextPC))
    }
    ∃ g', InvAt P init c' g' ∧ totalBudget P g' < totalBudget P g := by
  let e : Emission := ⟨cta r pid, .access .store p .plain, .store val⟩
  let g' := updateGhost g r pid (some (nextPC, Bool.false))
  have hMRAll : ∀ s, metaRelCount W (g' s 0) = metaRelCount W (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hMR]
    · simp [g', updateGhost, h]
  have hMWAll : ∀ d, metaWaitCount W (g' d 0) = metaWaitCount W (g d 0) := fun d => by
    by_cases h : d = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hMW]
    · simp [g', updateGhost, h]
  have hGA0All : ∀ d p', gridArr0Done (g' d p') = gridArr0Done (g d p') := fun d p' => by
    by_cases h : d = r ∧ p' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hg, hGA0]
    · simp [g', updateGhost, h]
  have hGW0All : ∀ d p', gridWait0Done (g' d p') = gridWait0Done (g d p') := fun d p' => by
    by_cases h : d = r ∧ p' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hg, hGW0]
    · simp [g', updateGhost, h]
  have hGA1All : ∀ d p', gridArr1Done (g' d p') = gridArr1Done (g d p') := fun d p' => by
    by_cases h : d = r ∧ p' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hg, hGA1]
    · simp [g', updateGhost, h]
  have hGW1All : ∀ d p', gridWait1Done (g' d p') = gridWait1Done (g d p') := fun d p' => by
    by_cases h : d = r ∧ p' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hg, hGW1]
    · simp [g', updateGhost, h]
  have hCRAll : ∀ s, compRelCount W (g' s 0) = compRelCount W (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hCR rfl]
    · simp [g', updateGhost, h]
  have hCWAll : ∀ d, compWaitCount W (g' d 0) = compWaitCount W (g d 0) := fun d => by
    by_cases h : d = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, hCW rfl]
    · simp [g', updateGhost, h]
  refine ⟨g', {
    pending_empty := rfl
    no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
    pc_cta := fun r' pid' => by
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor]
      · have hne : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
        simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
    pc_other := fun b hnone => by
      have hne : b ≠ cta r pid := by intro heq; subst heq; simp at hnone
      simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
    valid_ghost := fun r' pid' => by
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', ValidGhost, hnextValid]
      · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
    cta1_ge4 := fun r' => by
      by_cases h : r' = r ∧ (1 : Fin 2) = pid
      · rcases h with ⟨rfl, h1⟩; subst h1; simp [g', ghostRank, hCta1 rfl]
      · simp [g', updateGhost, h]; exact inv.cta1_ge4 r'
    frame := fun q hnt => by
      have hne : q ≠ p := fun heq => hnt (heq ▸ hTouched)
      rw [w.read_other _ _ _ _ hne]; exact inv.frame q hnt
    outSplits_mem := hOutMem
    srcOff_pre_mem := hSrcMem
    localOff_mem := hLocMem
    recv_mem := hRecvMem
    wb_mem := hWbMem
    metaFlag_mem := fun d s => by
      rw [w.read_other _ _ _ _ (hNotMetaFlag d s).symm, hMRAll]; exact inv.metaFlag_mem d s
    compFlag_mem := fun d s => by
      rw [w.read_other _ _ _ _ (hNotCompFlag d s).symm, hCRAll]; exact inv.compFlag_mem d s
    gridBar0_mem := fun r' => by
      rw [w.read_other _ _ _ _ (hNotGridBar r' 0).symm, hGA0All, hGA0All]; exact inv.gridBar0_mem r'
    gridBar1_mem := fun r' => by
      rw [w.read_other _ _ _ _ (hNotGridBar r' 1).symm, hGA1All, hGA1All]; exact inv.gridBar1_mem r'
    metaRel_hist := fun s d hrel => by
      rw [hMRAll] at hrel
      obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s d hrel
      refine ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
        fun i occ ak m hi hne hacc => ?_⟩
      rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
      · exact huniq i occ ak m hgeti hne hacc
      · simp [Occurrence.access, Event.accesses] at hacc
        exact (hNotMetaFlag d s hacc.2.1.symm).elim
    metaFlag_unwritten := fun s d hnr i occ ak m hi hacc => by
      rw [hMRAll] at hnr
      rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
      · exact inv.metaFlag_unwritten s d hnr i occ ak m hgeti hacc
      · simp [Occurrence.access, Event.accesses] at hacc
        exact (hNotMetaFlag d s hacc.2.1.symm).elim
    metaWait_synced := fun d s hlt => by
      rw [hMWAll] at hlt
      obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d s hlt
      exact ⟨by rw [hMRAll]; exact hrel, iRel, iWait, h1, by simp; omega,
        by rw [List.getElem?_append_left (by omega)]; exact hR,
        by rw [List.getElem?_append_left h2]; exact hW⟩
    gridArr0_hist := fun d harr => by
      rw [hGA0All] at harr
      obtain ⟨iArr0, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d harr
      refine ⟨iArr0, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
        fun i occ k hi hacc => ?_, fun s => ?_⟩
      · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
        · exact hbef i occ k hgeti hacc
        · simp [Occurrence.access, Event.accesses] at hacc
          exact (hNoLocAfterArr0 d harr k hacc.symm).elim
      · obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s
        exact ⟨iRel, iWait, h1, h2,
          by rw [List.getElem?_append_left (by omega)]; exact hR,
          by rw [List.getElem?_append_left (by omega)]; exact hW⟩
    gridWait0_synced := fun d p' hw => by
      rw [hGW0All] at hw
      obtain ⟨h0, h1, iArr0, iW0, hlt1, hlt2, hA, hG, hmw⟩ := inv.gridWait0_synced d p' hw
      exact ⟨by rw [hGA0All]; exact h0, by rw [hGA0All]; exact h1,
        lift_gridWait0_synced hlt1 hlt2 hA hG hmw⟩
    gridWait1_synced := fun d p' hw => by
      rw [hGW1All] at hw
      obtain ⟨h0, h1⟩ := inv.gridWait1_synced d p' hw
      exact ⟨by rw [hGA1All]; exact h0, by rw [hGA1All]; exact h1⟩
    compWait_synced := fun d s hlt => by
      rw [hCWAll] at hlt; rw [hCRAll]; exact inv.compWait_synced d s hlt
    hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
      simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact hTag)
  }, totalBudget_updateGhost_lt P g r pid _ (by rw [hg]; exact hBdg)⟩

/-! ## 4. All 21 fire cases (`inv_step_fire`) -/

private theorem inv_step_fire {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {c : Config TSPC} {g : GhostMap W} (hpre : TSPre P init) (inv : InvAt P init c g)
    {a : Agent} {e : Emission} {es : List Emission} {cont : List (Option MemCell) → TSPC}
    {final : Machine} {vs : List (Option MemCell)}
    (atPC : c.pc a = some (.waiting e es cont))
    (events : FireGroup (tsLaunch P w) a c.toMachine (e :: es) final vs) :
    ∃ g', InvAt P init
      { mem := final.mem, history := final.history, pending := final.pending,
        pc := Function.update c.pc a (some (.ready (cont vs))) } g' ∧
      totalBudget P g' < totalBudget P g := by
  have hcta : ∃ r pid, ctaOf W a = some (r, pid) := by
    cases h : ctaOf W a with
    | none => rw [inv.pc_other a h] at atPC; cases atPC
    | some rp => exact ⟨rp.1, rp.2, rfl⟩
  obtain ⟨r, pid, hrole⟩ := hcta
  have haEq := ctaOf_eq_some hrole; subst haEq
  have hcur := inv.pc_cta r pid
  rw [atPC] at hcur
  obtain ⟨pc, hg, hnotDone, hnext⟩ := ghostCursor_eq_waiting_iff.mp hcur.symm
  have hv : ValidPC P init r pid pc := by
    have hvg := inv.valid_ghost r pid; rw [hg] at hvg; exact hvg.1
  have hts : es = [] := (tsStepNext_emits_self P normalCfg r pid pc hnext).1
  subst hts
  obtain ⟨mem', pend', v, hfire, hfinEq, hvsEq⟩ := fireGroup_singleton events
  subst hfinEq; subst hvsEq
  have hWpos : 0 < W := Nat.zero_lt_of_lt r.isLt
  cases pc with
  | done => exact (hnotDone rfl).elim
  | exLoadSplit idx =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨hpid0, hidx⟩ := hv
    have hldLt : P.route.exLd r.val idx < P.nsplits := by
      obtain ⟨hp, he⟩ := P.route.ex_bounds r.isLt hidx
      rw [P.route.ex_ld]
      cases hrir : P.route.rankInRow
      · simp [Route.sendIdx, Route.nsplits, hrir]
        rw [Nat.mul_comm P.route.W P.route.E]; exact lt_mul_of he hp
      · simp [Route.sendIdx, Route.nsplits, hrir]; exact lt_mul_of hp he
    have hcell : c.mem.cell (inSplitsCell r.val (P.route.exLd r.val idx)) =
        .of .nat (P.inSplits r.val (P.route.exLd r.val idx)) := by
      rw [inv.frame _ (by rintro (⟨_, _, _, h | h | h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, h | h⟩ | ⟨_, h | h⟩) <;>
        exact addr_ne_of_region (by simp [inSplitsCell, outSplitsCell, srcOffCell, localOffCell, recvCell, metaFlagCell, compFlagCell, gridBarCell]) h)]
      exact readsNat_iff.mp (hpre.1 r _ hldLt).1
    simpa [inv.pending_empty, hcell] using
      mkPlainLoadFire inv hg (nextPC := .exLoadOff idx (P.inSplits r.val (P.route.exLd r.val idx)))
        ⟨hpid0, hidx, rfl⟩ (fun h => by subst h; omega)
        rfl rfl rfl rfl rfl rfl rfl rfl rfl (fun _ _ _ _ h => h) rfl rfl rfl
        (by simp [pcRem, tailAfterPull]; omega) (.inRead r _ (Or.inl rfl) rfl rfl)
  | exLoadOff idx sVal =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨hpid0, hidx, hsEq⟩ := hv
    have hldLt : P.route.exLd r.val idx < P.nsplits := by
      obtain ⟨hp, he⟩ := P.route.ex_bounds r.isLt hidx
      rw [P.route.ex_ld]
      cases hrir : P.route.rankInRow
      · simp [Route.sendIdx, Route.nsplits, hrir]
        rw [Nat.mul_comm P.route.W P.route.E]; exact lt_mul_of he hp
      · simp [Route.sendIdx, Route.nsplits, hrir]; exact lt_mul_of hp he
    have hcell : c.mem.cell (inOffCell r.val (P.route.exLd r.val idx)) =
        .of .nat (P.inOff r.val (P.route.exLd r.val idx)) := by
      rw [inv.frame _ (by rintro (⟨_, _, _, h | h | h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, h | h⟩ | ⟨_, h | h⟩) <;>
        exact addr_ne_of_region (by simp [inOffCell, outSplitsCell, srcOffCell, localOffCell, recvCell, metaFlagCell, compFlagCell, gridBarCell]) h)]
      exact readsNat_iff.mp (hpre.1 r _ hldLt).2
    simpa [inv.pending_empty, hcell] using
      mkPlainLoadFire inv hg (nextPC := .exStoreSplit idx sVal (P.inOff r.val (P.route.exLd r.val idx)))
        ⟨hpid0, hidx, hsEq, rfl⟩ (fun h => by subst h; omega)
        rfl rfl rfl rfl rfl rfl rfl rfl rfl (fun _ _ _ _ h => h) rfl rfl rfl
        (by simp [pcRem, tailAfterPull]; omega) (.inRead r _ (Or.inr rfl) rfl rfl)
  | exStoreSplit idx sVal oVal =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨hpid0, hidx, hsEq, hoEq⟩ := hv
    have hpidEq : pid = 0 := Fin.ext hpid0; subst hpidEq
    obtain ⟨hpLt, hdLt, htp, _⟩ := ex_write_not_in_other (P := P) (s := r) hidx
    let dPeer : Fin W := ⟨P.route.exPeer r.val idx, hpLt⟩
    have hTch : TSTouched P (outSplitsCell dPeer.val (P.route.exDst r.val idx)) :=
      Or.inl ⟨dPeer, P.route.exDst r.val idx, hdLt, Or.inl rfl⟩
    simpa [inv.pending_empty] using
      mkPlainStoreFire (w := w) inv hg (nextPC := .exStoreOff idx oVal)
        ⟨rfl, hidx, hoEq⟩ hTch
        (fun _ _ => addr_ne_of_region (by simp [outSplitsCell, metaFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [outSplitsCell, compFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [outSplitsCell, gridBarCell]))
        rfl rfl rfl rfl rfl rfl (fun _ => rfl) (fun _ => rfl) (fun h => by cases h)
        (fun s' idx' hlt' hi' => by
          by_cases hEq : s' = r ∧ idx' = idx
          · rcases hEq with ⟨rfl, rfl⟩; rw [w.read_same, hsEq]
          · have hneCell : outSplitsCell (P.route.exPeer s'.val idx') (P.route.exDst s'.val idx') ≠
                outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) := fun h => by
              obtain ⟨h1, h2⟩ := outSplitsCell_inj h
              exact hEq (ex_cell_inj hi' hidx h1 h2)
            rw [w.read_other _ _ _ _ hneCell]
            have hltOld : idx' < exSplitCount P (g s' 0) := by
              by_cases hs : s' = r
              · subst hs; simp only [updateGhost_self, exSplitCount] at hlt'
                rw [hg]; simp only [exSplitCount]; have : idx' ≠ idx := fun heq => hEq ⟨rfl, heq⟩; omega
              · rw [updateGhost_ne g (Or.inl hs)] at hlt'; exact hlt'
            exact inv.outSplits_mem s' idx' hltOld hi')
        (fun s' idx' hlt' hi' hnowb => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, outSplitsCell]))]
          have hltOld : idx' < exOffCount P (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; simp only [updateGhost_self, exOffCount] at hlt'; rw [hg]; exact hlt'
            · rw [updateGhost_ne g (Or.inl hs)] at hlt'; exact hlt'
          exact inv.srcOff_pre_mem s' idx' hltOld hi' (fun d' hd' pid' t ht hk => by
            have hwbEq : wbCount P d' pid' (updateGhost g r 0 (some (.exStoreOff idx oVal, Bool.false)) d' pid') =
                wbCount P d' pid' (g d' pid') := by
              by_cases h' : d' = r ∧ pid' = 0
              · rcases h' with ⟨rfl, rfl⟩; simp [hg, wbCount, ghostRank, pcPhaseRank]
              · simp [updateGhost, h']
            rw [← hwbEq]; exact hnowb d' hd' pid' t ht hk))
        (fun d' k' hlt' hk' => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [localOffCell, outSplitsCell]))]
          have hltOld : k' < scanCount P (g d' 0) := by
            by_cases hd : d' = r
            · subst hd; simp [scanCount, ghostRank, pcPhaseRank] at hlt' ⊢
            · rw [updateGhost_ne g (Or.inl hd)] at hlt'; exact hlt'
          exact inv.localOff_mem d' k' hltOld hk')
        (fun d' pid' tIdx ht i hi hdone => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [recvCell, outSplitsCell]))]
          have hdOld : pullRowDone tIdx i (g d' pid') := by
            by_cases h' : d' = r ∧ pid' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp [pullRowDone, ghostRank, pcPhaseRank] at hdone
            · simp [updateGhost, h'] at hdone; exact hdone
          exact inv.recv_mem d' pid' tIdx ht i hi hdOld)
        (fun d' pid' tIdx hlt' ht => by
          dsimp only
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, outSplitsCell]))]
          have hltOld : tIdx < wbCount P d' pid' (g d' pid') := by
            by_cases h' : d' = r ∧ pid' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp [wbCount, ghostRank, pcPhaseRank] at hlt'
            · simp [updateGhost, h'] at hlt'; exact hlt'
          exact inv.wb_mem d' pid' tIdx hltOld ht)
        (fun _ _ _ h => addr_ne_of_region (by simp [outSplitsCell, localOffCell]) h)
        (.exOutWrite dPeer r (P.route.exDst r.val idx) hdLt htp rfl rfl rfl rfl (fun j hj hAt => by
          rw [List.getElem?_append_left hj] at hAt
          have hwr := inv.metaFlag_unwritten r dPeer (by rw [hg]; simp [metaRelCount, ghostRank, pcPhaseRank])
            j _ .store (.atomic .sys .release) hAt (by simp [Occurrence.access, metaRelEmit, Event.accesses])
          cases hwr))
        (by simp [pcRem, tailAfterPull]; omega)
  | exStoreOff idx oVal =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨hpid0, hidx, hoEq⟩ := hv
    have hpidEq : pid = 0 := Fin.ext hpid0; subst hpidEq
    obtain ⟨hpLt, hdLt, htp, _⟩ := ex_write_not_in_other (P := P) (s := r) hidx
    let dPeer : Fin W := ⟨P.route.exPeer r.val idx, hpLt⟩
    let nextPC : TSPC := if idx + 1 < P.nsplits then .exLoadSplit (idx + 1) else .metaRel 0
    have hNextValid : ValidPC P init r 0 nextPC := by
      dsimp only [nextPC]; split_ifs with hlt
      · exact ⟨rfl, hlt⟩
      · exact ⟨rfl, hWpos⟩
    have hMR : metaRelCount W (some (nextPC, Bool.false)) = metaRelCount W (some (.exStoreOff idx oVal, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
    have hMW : metaWaitCount W (some (nextPC, Bool.false)) = metaWaitCount W (some (.exStoreOff idx oVal, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
    have hGA0 : gridArr0Done (some (nextPC, Bool.false)) = gridArr0Done (some (.exStoreOff idx oVal, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
    have hGW0 : gridWait0Done (some (nextPC, Bool.false)) = gridWait0Done (some (.exStoreOff idx oVal, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [gridWait0Done, ghostRank, pcPhaseRank]
    have hGA1 : gridArr1Done (some (nextPC, Bool.false)) = gridArr1Done (some (.exStoreOff idx oVal, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
    have hGW1 : gridWait1Done (some (nextPC, Bool.false)) = gridWait1Done (some (.exStoreOff idx oVal, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
    have hCR : compRelCount W (some (nextPC, Bool.false)) = compRelCount W (some (.exStoreOff idx oVal, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [compRelCount, ghostRank, pcPhaseRank]
    have hCW : compWaitCount W (some (nextPC, Bool.false)) = compWaitCount W (some (.exStoreOff idx oVal, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [compWaitCount, ghostRank, pcPhaseRank]
    have hBdg : pcRem P r 0 nextPC < pcRem P r 0 (.exStoreOff idx oVal) - 1 := by
      dsimp only [nextPC]; split_ifs with hlt
      · simp only [pcRem, tailAfterPull]; omega
      · have h0 : P.nsplits - (idx + 1) = 0 := by omega
        simp only [pcRem, h0, tailAfterPull]; omega
    have hTch : TSTouched P (srcOffCell dPeer.val (P.route.exDst r.val idx)) :=
      Or.inl ⟨dPeer, P.route.exDst r.val idx, hdLt, Or.inr (Or.inl rfl)⟩
    have hWbEq : ∀ d' pid', wbCount P d' pid' (updateGhost g r 0 (some (nextPC, Bool.false)) d' pid') =
        wbCount P d' pid' (g d' pid') := fun d' pid' => by
      by_cases h' : d' = r ∧ pid' = 0
      · rcases h' with ⟨rfl, rfl⟩
        simp only [updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [wbCount, ghostRank, pcPhaseRank]
      · simp [updateGhost, h']
    simpa [inv.pending_empty] using
      mkPlainStoreFire (w := w) inv hg (nextPC := nextPC) hNextValid hTch
        (fun _ _ => addr_ne_of_region (by simp [srcOffCell, metaFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [srcOffCell, compFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [srcOffCell, gridBarCell]))
        hMR hMW hGA0 hGW0 hGA1 hGW1 (fun _ => hCR) (fun _ => hCW) (fun h => by cases h)
        (fun s' idx' hlt' hi' => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [outSplitsCell, srcOffCell]))]
          have hltOld : idx' < exSplitCount P (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; simp only [updateGhost_self] at hlt'
              rw [hg]; simp only [exSplitCount]
              dsimp only [nextPC] at hlt'; split_ifs at hlt' with hlt <;> simp [exSplitCount] at hlt' <;> omega
            · rw [updateGhost_ne g (Or.inl hs)] at hlt'; exact hlt'
          exact inv.outSplits_mem s' idx' hltOld hi')
        (fun s' idx' hlt' hi' hnowb => by
          by_cases hEq : s' = r ∧ idx' = idx
          · rcases hEq with ⟨rfl, rfl⟩; rw [w.read_same, hoEq]
          · have hneCell : srcOffCell (P.route.exPeer s'.val idx') (P.route.exDst s'.val idx') ≠
                srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) := fun h => by
              obtain ⟨h1, h2⟩ := srcOffCell_inj h
              exact hEq (ex_cell_inj hi' hidx h1 h2)
            rw [w.read_other _ _ _ _ hneCell]
            have hltOld : idx' < exOffCount P (g s' 0) := by
              by_cases hs : s' = r
              · subst hs; simp only [updateGhost_self] at hlt'
                rw [hg]; simp only [exOffCount]
                have hne : idx' ≠ idx := fun heq => hEq ⟨rfl, heq⟩
                dsimp only [nextPC] at hlt'; split_ifs at hlt' with hlt <;> simp [exOffCount] at hlt' <;> omega
              · rw [updateGhost_ne g (Or.inl hs)] at hlt'; exact hlt'
            exact inv.srcOff_pre_mem s' idx' hltOld hi'
              (fun d' hd' pid' t ht hk => by rw [← hWbEq]; exact hnowb d' hd' pid' t ht hk))
        (fun d' k' hlt' hk' => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [localOffCell, srcOffCell]))]
          have hltOld : k' < scanCount P (g d' 0) := by
            by_cases hd : d' = r
            · subst hd; simp only [updateGhost_self] at hlt'
              dsimp only [nextPC] at hlt'; split_ifs at hlt' <;> simp [scanCount, ghostRank, pcPhaseRank] at hlt'
            · rw [updateGhost_ne g (Or.inl hd)] at hlt'; exact hlt'
          exact inv.localOff_mem d' k' hltOld hk')
        (fun d' pid' tIdx ht i hi hdone => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [recvCell, srcOffCell]))]
          have hdOld : pullRowDone tIdx i (g d' pid') := by
            by_cases h' : d' = r ∧ pid' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp only [updateGhost_self] at hdone
              dsimp only [nextPC] at hdone; split_ifs at hdone <;> simp [pullRowDone, ghostRank, pcPhaseRank] at hdone
            · simp [updateGhost, h'] at hdone; exact hdone
          exact inv.recv_mem d' pid' tIdx ht i hi hdOld)
        (fun d' pid' tIdx hlt' ht => by
          dsimp only
          rw [hWbEq] at hlt'
          have hneCell : srcOffCell d'.val ((P.tasks d' pid').getD tIdx 0) ≠
              srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) := fun h => by
            have hge9 : 9 ≤ ghostRank (g d' pid') := by
              cases hgd : g d' pid' with
              | none => simp [ghostRank]
              | some p =>
                rcases p with ⟨pc', b'⟩
                cases pc' <;> simp [hgd, wbCount, ghostRank, pcPhaseRank] at hlt' ⊢
            have hgw0 : gridWait0Done (g d' pid') = Bool.true := by simp [gridWait0Done]; omega
            have harr0 := (inv.gridWait0_synced d' pid' hgw0).1
            have hrel := inv.all_metaRel_of_gridArr0 harr0 r
            rw [hg] at hrel; simp [metaRelCount, ghostRank, pcPhaseRank] at hrel
          rw [w.read_other _ _ _ _ hneCell]
          exact inv.wb_mem d' pid' tIdx hlt' ht)
        (fun _ _ _ h => addr_ne_of_region (by simp [srcOffCell, localOffCell]) h)
        (.exSrcWrite dPeer r (P.route.exDst r.val idx) hdLt htp rfl rfl rfl rfl (fun j hj hAt => by
          rw [List.getElem?_append_left hj] at hAt
          have hwr := inv.metaFlag_unwritten r dPeer (by rw [hg]; simp [metaRelCount, ghostRank, pcPhaseRank])
            j _ .store (.atomic .sys .release) hAt (by simp [Occurrence.access, metaRelEmit, Event.accesses])
          cases hwr))
        hBdg
  | metaRel peer =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    simp only [inv.pending_empty, tsLaunch, tsLaunchCfg]
    obtain ⟨hpid0, hpeer⟩ := hv
    have hpidEq : pid = 0 := Fin.ext hpid0; subst hpidEq
    let dPeer : Fin W := ⟨peer, hpeer⟩
    let nextPC : TSPC := if peer + 1 < W then .metaRel (peer + 1) else .metaWait 0
    let g' := updateGhost g r 0 (some (nextPC, Bool.false))
    have hMRNext : metaRelCount W (some (nextPC, Bool.false)) = peer + 1 := by
      dsimp only [nextPC]; split_ifs with hlt
      · rfl
      · simp [metaRelCount, ghostRank, pcPhaseRank]; omega
    have hMWNext : metaWaitCount W (some (nextPC, Bool.false)) = 0 := by
      dsimp only [nextPC]; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
    have hScNext : scanCount P (some (nextPC, Bool.false)) = 0 := by
      dsimp only [nextPC]; split_ifs <;> simp [scanCount, ghostRank, pcPhaseRank]
    have hGA0Next : gridArr0Done (some (nextPC, Bool.false)) = Bool.false := by
      dsimp only [nextPC]; split_ifs <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
    have hGW0Next : gridWait0Done (some (nextPC, Bool.false)) = Bool.false := by
      dsimp only [nextPC]; split_ifs <;> simp [gridWait0Done, ghostRank, pcPhaseRank]
    have hGA1Next : gridArr1Done (some (nextPC, Bool.false)) = Bool.false := by
      dsimp only [nextPC]; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
    have hGW1Next : gridWait1Done (some (nextPC, Bool.false)) = Bool.false := by
      dsimp only [nextPC]; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
    have hCRNext : compRelCount W (some (nextPC, Bool.false)) = 0 := by
      dsimp only [nextPC]; split_ifs <;> simp [compRelCount, ghostRank, pcPhaseRank]
    have hCWNext : compWaitCount W (some (nextPC, Bool.false)) = 0 := by
      dsimp only [nextPC]; split_ifs <;> simp [compWaitCount, ghostRank, pcPhaseRank]
    have hWbNext : wbCount P r 0 (some (nextPC, Bool.false)) = 0 := by
      dsimp only [nextPC]; split_ifs <;> simp [wbCount, ghostRank, pcPhaseRank]
    have hNotDone : ∀ d' s' : Fin W, metaFlagCell d'.val s'.val = metaFlagCell peer r.val → d' = dPeer ∧ s' = r := by
      intro d' s' h; obtain ⟨h1, h2⟩ := metaFlagCell_inj h; exact ⟨Fin.ext h1, Fin.ext h2⟩
    refine ⟨g', {
      pending_empty := rfl
      no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
      pc_cta := fun r' pid' => by
        by_cases h : r' = r ∧ pid' = 0
        · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor, nextPC, normalCfg]
        · have hne : cta r' pid' ≠ cta r 0 := fun heq => h (cta_inj heq)
          simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
      pc_other := fun b hnone => by
        have hne : b ≠ cta r 0 := by intro heq; subst heq; simp at hnone
        simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
      valid_ghost := fun r' pid' => by
        by_cases h : r' = r ∧ pid' = 0
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', updateGhost_self, ValidGhost]
          dsimp only [nextPC]; split_ifs with hlt
          · exact ⟨rfl, hlt⟩
          · exact ⟨rfl, hWpos⟩
        · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
      cta1_ge4 := fun r' => by simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]; exact inv.cta1_ge4 r'
      frame := fun q hnt => by
        have hne : q ≠ metaFlagCell peer r.val := fun heq =>
          hnt (Or.inr (Or.inr (Or.inl ⟨dPeer, r, Or.inl heq⟩)))
        rw [w.read_other _ _ _ _ hne]; exact inv.frame q hnt
      outSplits_mem := fun s' idx hlt hi => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [outSplitsCell, metaFlagCell]))]
        have hltOld : idx < exSplitCount P (g s' 0) := by
          by_cases hs : s' = r
          · subst hs; rw [hg]; exact hi
          · simp only [g', updateGhost_ne g (Or.inl hs)] at hlt; exact hlt
        exact inv.outSplits_mem s' idx hltOld hi
      srcOff_pre_mem := fun s' idx hlt hi hnowb => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, metaFlagCell]))]
        have hltOld : idx < exOffCount P (g s' 0) := by
          by_cases hs : s' = r
          · subst hs; rw [hg]; exact hi
          · simp only [g', updateGhost_ne g (Or.inl hs)] at hlt; exact hlt
        exact inv.srcOff_pre_mem s' idx hltOld hi (fun d' hd' pid' t ht hk => by
          have hwbEq : wbCount P d' pid' (g' d' pid') = wbCount P d' pid' (g d' pid') := by
            by_cases h' : d' = r ∧ pid' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hWbNext, hg]; simp [wbCount, ghostRank, pcPhaseRank]
            · simp [g', updateGhost, h']
          rw [← hwbEq]; exact hnowb d' hd' pid' t ht hk)
      localOff_mem := fun d' k hlt hk => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [localOffCell, metaFlagCell]))]
        have hltOld : k < scanCount P (g d' 0) := by
          by_cases hd : d' = r
          · subst hd; simp [g', hScNext] at hlt
          · simp only [g', updateGhost_ne g (Or.inl hd)] at hlt; exact hlt
        exact inv.localOff_mem d' k hltOld hk
      recv_mem := fun d' pid' t ht i hi hdone => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [recvCell, metaFlagCell]))]
        have hdOld : pullRowDone t i (g d' pid') := by
          by_cases h' : d' = r ∧ pid' = 0
          · rcases h' with ⟨rfl, rfl⟩; simp only [g', updateGhost_self] at hdone
            dsimp only [nextPC] at hdone; split_ifs at hdone <;> simp [pullRowDone, ghostRank, pcPhaseRank] at hdone
          · simp [g', updateGhost, h'] at hdone; exact hdone
        exact inv.recv_mem d' pid' t ht i hi hdOld
      wb_mem := fun d' pid' t hlt ht => by
        dsimp only
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, metaFlagCell]))]
        have hltOld : t < wbCount P d' pid' (g d' pid') := by
          by_cases h' : d' = r ∧ pid' = 0
          · rcases h' with ⟨rfl, rfl⟩; simp [g', hWbNext] at hlt
          · simp [g', updateGhost, h'] at hlt; exact hlt
        exact inv.wb_mem d' pid' t hltOld ht
      metaFlag_mem := fun d' s' => by
        by_cases hEq : d' = dPeer ∧ s' = r
        · rcases hEq with ⟨rfl, rfl⟩; rw [w.read_same]; simp [g', hMRNext, dPeer]
        · have hne : metaFlagCell d'.val s'.val ≠ metaFlagCell peer r.val := fun h => hEq (hNotDone d' s' h)
          rw [w.read_other _ _ _ _ hne]
          by_cases hs : s' = r
          · subst s'; simp only [g', updateGhost_self, hMRNext]
            have hneD : d'.val ≠ peer := fun heq => hEq ⟨Fin.ext heq, rfl⟩
            have hm := inv.metaFlag_mem d' r; rw [hg] at hm; simp only [metaRelCount] at hm
            have hiff : d'.val < peer + 1 ↔ d'.val < peer := by omega
            simp only [hiff]; exact hm
          · simp only [g', updateGhost_ne g (Or.inl hs)]; exact inv.metaFlag_mem d' s'
      compFlag_mem := fun d' s' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [compFlagCell, metaFlagCell]))]
        by_cases hs : s' = r
        · subst s'; simp only [g', updateGhost_self, hCRNext]
          have hm := inv.compFlag_mem d' r; rw [hg] at hm; simpa [compRelCount, ghostRank, pcPhaseRank] using hm
        · simp only [g', updateGhost_ne g (Or.inl hs)]; exact inv.compFlag_mem d' s'
      gridBar0_mem := fun r' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [gridBarCell, metaFlagCell]))]
        have h0 : gridArr0Done (g' r' 0) = gridArr0Done (g r' 0) := by
          by_cases hr : r' = r
          · subst hr; simp only [g', updateGhost_self, hGA0Next, hg]; rfl
          · simp [g', updateGhost, hr]
        have h1 : gridArr0Done (g' r' 1) = gridArr0Done (g r' 1) := by
          simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]
        rw [h0, h1]; exact inv.gridBar0_mem r'
      gridBar1_mem := fun r' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [gridBarCell, metaFlagCell]))]
        have h0 : gridArr1Done (g' r' 0) = gridArr1Done (g r' 0) := by
          by_cases hr : r' = r
          · subst hr; simp only [g', updateGhost_self, hGA1Next, hg]; rfl
          · simp [g', updateGhost, hr]
        have h1 : gridArr1Done (g' r' 1) = gridArr1Done (g r' 1) := by
          simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]
        rw [h0, h1]; exact inv.gridBar1_mem r'
      metaRel_hist := fun s' d' hrel => by
        by_cases hEq : s' = r ∧ d' = dPeer
        · rcases hEq with ⟨hs', hd'⟩; subst s'; subst d'
          refine ⟨c.history.length, by simp, by simp [metaRelEmit, dPeer], fun i occ ak m hi hne hacc => ?_⟩
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨rfl, _⟩
          · exact inv.metaFlag_unwritten r dPeer (by rw [hg]; simp [metaRelCount, dPeer]) i occ ak m hgeti hacc
          · exact (hne rfl).elim
        · have hrelOld : d'.val < metaRelCount W (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; simp only [g', updateGhost_self, hMRNext] at hrel
              have hneD : d'.val ≠ peer := fun heq => hEq ⟨rfl, Fin.ext heq⟩
              rw [hg]; simp only [metaRelCount]; omega
            · simp only [g', updateGhost_ne g (Or.inl hs)] at hrel; exact hrel
          obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s' d' hrelOld
          refine ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ ak m hi hne hacc => ?_⟩
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact huniq i occ ak m hgeti hne hacc
          · simp [Occurrence.access, Event.accesses] at hacc
            obtain ⟨hd, hs⟩ := hNotDone d' s' hacc.2.1
            exact (hEq ⟨hs, hd⟩).elim
      metaFlag_unwritten := fun s' d' hnr i occ ak m hi hacc => by
        have hnePair : ¬ (s' = r ∧ d' = dPeer) := by
          rintro ⟨rfl, rfl⟩; simp [g', hMRNext, dPeer] at hnr
        have hnrOld : ¬ (d'.val < metaRelCount W (g s' 0)) := by
          by_cases hs : s' = r
          · subst hs; simp only [g', updateGhost_self, hMRNext] at hnr
            rw [hg]; simp only [metaRelCount]; omega
          · simp only [g', updateGhost_ne g (Or.inl hs)] at hnr; exact hnr
        rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
        · exact inv.metaFlag_unwritten s' d' hnrOld i occ ak m hgeti hacc
        · simp [Occurrence.access, Event.accesses] at hacc
          obtain ⟨hd, hs⟩ := hNotDone d' s' hacc.2.1
          exact (hnePair ⟨hs, hd⟩).elim
      metaWait_synced := fun d' s' hlt => by
        have hltOld : s'.val < metaWaitCount W (g d' 0) := by
          by_cases hd : d' = r
          · subst hd; simp [g', hMWNext] at hlt
          · simp only [g', updateGhost_ne g (Or.inl hd)] at hlt; exact hlt
        obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d' s' hltOld
        have hrelNew : d'.val < metaRelCount W (g' s' 0) := by
          by_cases hs : s' = r
          · subst hs; rw [hg] at hrel; simp only [metaRelCount] at hrel; simp only [g', updateGhost_self, hMRNext]; omega
          · simp only [g', updateGhost_ne g (Or.inl hs)]; exact hrel
        exact ⟨hrelNew, iRel, iWait, h1, by simp; omega,
          by rw [List.getElem?_append_left (by omega)]; exact hR,
          by rw [List.getElem?_append_left h2]; exact hW⟩
      gridArr0_hist := fun d' harr => by
        have harrOld : gridArr0Done (g d' 0) = Bool.true := by
          by_cases hd : d' = r
          · subst hd; simp [g', hGA0Next] at harr
          · simp only [g', updateGhost_ne g (Or.inl hd)] at harr; exact harr
        obtain ⟨iArr0, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d' harrOld
        refine ⟨iArr0, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
          fun i occ k hi hacc => ?_, fun s' => ?_⟩
        · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact hbef i occ k hgeti hacc
          · simp [Occurrence.access, Event.accesses] at hacc
        · obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s'
          exact ⟨iRel, iWait, h1, h2,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left (by omega)]; exact hW⟩
      gridWait0_synced := fun d' pid' hw => by
        have hEqG : ∀ p', gridArr0Done (g' d' p') = gridArr0Done (g d' p') := fun p' => by
          by_cases h' : d' = r ∧ p' = 0
          · rcases h' with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hGA0Next, hg]; rfl
          · simp [g', updateGhost, h']
        have hwOld : gridWait0Done (g d' pid') = Bool.true := by
          by_cases h' : d' = r ∧ pid' = 0
          · rcases h' with ⟨rfl, rfl⟩; simp [g', hGW0Next] at hw
          · simp [g', updateGhost, h'] at hw; exact hw
        obtain ⟨h0, h1, iArr0, iW0, hlt1, hlt2, hA, hG, hmw⟩ := inv.gridWait0_synced d' pid' hwOld
        exact ⟨by rw [hEqG]; exact h0, by rw [hEqG]; exact h1,
          lift_gridWait0_synced hlt1 hlt2 hA hG hmw⟩
      gridWait1_synced := fun d' pid' hw => by
        have hEqG : ∀ p', gridArr1Done (g' d' p') = gridArr1Done (g d' p') := fun p' => by
          by_cases h' : d' = r ∧ p' = 0
          · rcases h' with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hGA1Next, hg]; rfl
          · simp [g', updateGhost, h']
        have hwOld : gridWait1Done (g d' pid') = Bool.true := by
          by_cases h' : d' = r ∧ pid' = 0
          · rcases h' with ⟨rfl, rfl⟩; simp [g', hGW1Next] at hw
          · simp [g', updateGhost, h'] at hw; exact hw
        obtain ⟨h0, h1⟩ := inv.gridWait1_synced d' pid' hwOld
        exact ⟨by rw [hEqG]; exact h0, by rw [hEqG]; exact h1⟩
      compWait_synced := fun d' s' hlt => by
        have hltOld : s'.val < compWaitCount W (g d' 0) := by
          by_cases hd : d' = r
          · subst hd; simp [g', hCWNext] at hlt
          · simp only [g', updateGhost_ne g (Or.inl hd)] at hlt; exact hlt
        have hcr := inv.compWait_synced d' s' hltOld
        by_cases hs : s' = r
        · subst hs; rw [hg] at hcr; simp [compRelCount, ghostRank, pcPhaseRank] at hcr
        · simp only [g', updateGhost_ne g (Or.inl hs)]; exact hcr
      hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
        simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm
        exact .metaFlag dPeer r rfl rfl)
    }, totalBudget_updateGhost_lt P g r 0 _ (by
      rw [hg]; simp only [ghostBudget]; dsimp only [nextPC]; split_ifs with hlt
      · simp only [pcRem, tailAfterPull]; omega
      · have h0 : W - peer = 1 := by omega
        simp only [pcRem, h0, tailAfterPull]; omega)⟩
  | metaWait peer =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext
    cases hfire with
    | wait _ _ _ _ _ old hread henab =>
      simp only [inv.pending_empty]
      obtain ⟨hpid0, hpeer⟩ := hv
      have hpidEq : pid = 0 := Fin.ext hpid0; subst hpidEq
      let sPeer : Fin W := ⟨peer, hpeer⟩
      simp only [Cmp.holds] at henab; subst henab
      have hcell : c.mem.cell (metaFlagCell r.val peer) = .of .nat 1 := by
        simp only [Machine.count?] at hread; exact eq_of_readAs_nat hread
      have hrelS : r.val < metaRelCount W (g sPeer 0) := inv_metaFlag_mem_eq inv hcell
      obtain ⟨iRel, hiRelLt, hAtRel, _⟩ := inv.metaRel_hist sPeer r hrelS
      let nextPC : TSPC := if peer + 1 < W then .metaWait (peer + 1) else afterMetaPhase P
      let g' := updateGhost g r 0 (some (nextPC, Bool.false))
      have hValidNext : ValidPC P init r 0 nextPC := by
        dsimp only [nextPC]; split_ifs with hlt
        · exact ⟨rfl, hlt⟩
        · unfold afterMetaPhase; split_ifs with hp
          · exact ⟨rfl, hp, by simp [Params.localOff, Route.localOffSpec, Route.exclScan]⟩
          · trivial
      have hMWNext : metaWaitCount W (some (nextPC, Bool.false)) = peer + 1 := by
        dsimp only [nextPC]; split_ifs with hlt
        · rfl
        · unfold afterMetaPhase; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank] <;> omega
      have hScNext : scanCount P (some (nextPC, Bool.false)) = 0 := by
        dsimp only [nextPC]; split_ifs
        · simp [scanCount, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs with hp
          · rfl
          · simp [scanCount, ghostRank, pcPhaseRank]; omega
      have hGA0Next : gridArr0Done (some (nextPC, Bool.false)) = Bool.false := by
        dsimp only [nextPC]; split_ifs
        · simp [gridArr0Done, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
      have hGW0Next : gridWait0Done (some (nextPC, Bool.false)) = Bool.false := by
        dsimp only [nextPC]; split_ifs
        · simp [gridWait0Done, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs <;> simp [gridWait0Done, ghostRank, pcPhaseRank]
      have hGA1Next : gridArr1Done (some (nextPC, Bool.false)) = Bool.false := by
        dsimp only [nextPC]; split_ifs
        · simp [gridArr1Done, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
      have hGW1Next : gridWait1Done (some (nextPC, Bool.false)) = Bool.false := by
        dsimp only [nextPC]; split_ifs
        · simp [gridWait1Done, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
      have hMRNext : metaRelCount W (some (nextPC, Bool.false)) = W := by
        dsimp only [nextPC]; split_ifs
        · simp [metaRelCount, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
      have hCRNext : compRelCount W (some (nextPC, Bool.false)) = 0 := by
        dsimp only [nextPC]; split_ifs
        · simp [compRelCount, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs <;> simp [compRelCount, ghostRank, pcPhaseRank]
      have hCWNext : compWaitCount W (some (nextPC, Bool.false)) = 0 := by
        dsimp only [nextPC]; split_ifs
        · simp [compWaitCount, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs <;> simp [compWaitCount, ghostRank, pcPhaseRank]
      have hWbNext : wbCount P r 0 (some (nextPC, Bool.false)) = 0 := by
        dsimp only [nextPC]; split_ifs
        · simp [wbCount, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs <;> simp [wbCount, ghostRank, pcPhaseRank]
      have hPullNext : ∀ t i, ¬ pullRowDone t i (some (nextPC, Bool.false)) := fun t i => by
        dsimp only [nextPC]; split_ifs
        · simp [pullRowDone, ghostRank, pcPhaseRank]
        · unfold afterMetaPhase; split_ifs <;> simp [pullRowDone, ghostRank, pcPhaseRank]
      refine ⟨g', {
        pending_empty := rfl
        no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
        pc_cta := fun r' pid' => by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor, nextPC]
          · have hne : cta r' pid' ≠ cta r 0 := fun heq => h (cta_inj heq)
            simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
        pc_other := fun b hnone => by
          have hne : b ≠ cta r 0 := by intro heq; subst heq; simp at hnone
          simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
        valid_ghost := fun r' pid' => by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; simp [g', ValidGhost, hValidNext]
          · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
        cta1_ge4 := fun r' => by simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]; exact inv.cta1_ge4 r'
        frame := inv.frame
        outSplits_mem := fun s' idx hlt hi => by
          have hltOld : idx < exSplitCount P (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; rw [hg]; exact hi
            · simp only [g', updateGhost_ne g (Or.inl hs)] at hlt; exact hlt
          exact inv.outSplits_mem s' idx hltOld hi
        srcOff_pre_mem := fun s' idx hlt hi hnowb => by
          have hltOld : idx < exOffCount P (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; rw [hg]; exact hi
            · simp only [g', updateGhost_ne g (Or.inl hs)] at hlt; exact hlt
          exact inv.srcOff_pre_mem s' idx hltOld hi (fun d' hd' pid' t ht hk => by
            have hwbEq : wbCount P d' pid' (g' d' pid') = wbCount P d' pid' (g d' pid') := by
              by_cases h' : d' = r ∧ pid' = 0
              · rcases h' with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hWbNext, hg]; simp [wbCount, ghostRank, pcPhaseRank]
              · simp [g', updateGhost, h']
            rw [← hwbEq]; exact hnowb d' hd' pid' t ht hk)
        localOff_mem := fun d' k hlt hk => by
          have hltOld : k < scanCount P (g d' 0) := by
            by_cases hd : d' = r
            · subst hd; simp [g', hScNext] at hlt
            · simp only [g', updateGhost_ne g (Or.inl hd)] at hlt; exact hlt
          exact inv.localOff_mem d' k hltOld hk
        recv_mem := fun d' pid' t ht i hi hdone => by
          have hdOld : pullRowDone t i (g d' pid') := by
            by_cases h' : d' = r ∧ pid' = 0
            · rcases h' with ⟨rfl, rfl⟩; exact (hPullNext t i (by simpa [g'] using hdone)).elim
            · simp [g', updateGhost, h'] at hdone; exact hdone
          exact inv.recv_mem d' pid' t ht i hi hdOld
        wb_mem := fun d' pid' t hlt ht => by
          have hltOld : t < wbCount P d' pid' (g d' pid') := by
            by_cases h' : d' = r ∧ pid' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp [g', hWbNext] at hlt
            · simp [g', updateGhost, h'] at hlt; exact hlt
          exact inv.wb_mem d' pid' t hltOld ht
        metaFlag_mem := fun d' s' => by
          by_cases hs : s' = r
          · subst s'; simp only [g', updateGhost_self, hMRNext]
            have hm := inv.metaFlag_mem d' r; rw [hg] at hm; simpa [metaRelCount, ghostRank, pcPhaseRank] using hm
          · simp only [g', updateGhost_ne g (Or.inl hs)]; exact inv.metaFlag_mem d' s'
        compFlag_mem := fun d' s' => by
          by_cases hs : s' = r
          · subst s'; simp only [g', updateGhost_self, hCRNext]
            have hm := inv.compFlag_mem d' r; rw [hg] at hm; simpa [compRelCount, ghostRank, pcPhaseRank] using hm
          · simp only [g', updateGhost_ne g (Or.inl hs)]; exact inv.compFlag_mem d' s'
        gridBar0_mem := fun r' => by
          have h0 : gridArr0Done (g' r' 0) = gridArr0Done (g r' 0) := by
            by_cases hr : r' = r
            · subst hr; simp only [g', updateGhost_self, hGA0Next, hg]; rfl
            · simp [g', updateGhost, hr]
          have h1 : gridArr0Done (g' r' 1) = gridArr0Done (g r' 1) := by
            simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]
          rw [h0, h1]; exact inv.gridBar0_mem r'
        gridBar1_mem := fun r' => by
          have h0 : gridArr1Done (g' r' 0) = gridArr1Done (g r' 0) := by
            by_cases hr : r' = r
            · subst hr; simp only [g', updateGhost_self, hGA1Next, hg]; rfl
            · simp [g', updateGhost, hr]
          have h1 : gridArr1Done (g' r' 1) = gridArr1Done (g r' 1) := by
            simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]
          rw [h0, h1]; exact inv.gridBar1_mem r'
        metaRel_hist := fun s' d' hrel => by
          have hrelOld : d'.val < metaRelCount W (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; rw [hg]; simp [metaRelCount, ghostRank, pcPhaseRank, d'.isLt]
            · simp only [g', updateGhost_ne g (Or.inl hs)] at hrel; exact hrel
          obtain ⟨iR, hlt, hget, huniq⟩ := inv.metaRel_hist s' d' hrelOld
          refine ⟨iR, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ ak m hi hne hacc => ?_⟩
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact huniq i occ ak m hgeti hne hacc
          · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; rfl
        metaFlag_unwritten := fun s' d' hnr i occ ak m hi hacc => by
          have hnrOld : ¬ (d'.val < metaRelCount W (g s' 0)) := by
            by_cases hs : s' = r
            · subst hs; simp [g', hMRNext, d'.isLt] at hnr
            · simp only [g', updateGhost_ne g (Or.inl hs)] at hnr; exact hnr
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact inv.metaFlag_unwritten s' d' hnrOld i occ ak m hgeti hacc
          · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; rfl
        metaWait_synced := fun d' s' hlt => by
          have hMRNew : ∀ x, metaRelCount W (g' x 0) = metaRelCount W (g x 0) := fun x => by
            by_cases hx : x = r
            · subst hx; simp only [g', updateGhost_self, hMRNext, hg]; rfl
            · simp [g', updateGhost, hx]
          by_cases hEq : d' = r ∧ s' = sPeer
          · rcases hEq with ⟨rfl, rfl⟩
            refine ⟨by rw [hMRNew]; exact hrelS, iRel, c.history.length, hiRelLt, by simp,
              by rw [List.getElem?_append_left hiRelLt]; exact hAtRel,
              by simp [metaWaitEmit, sPeer]⟩
          · have hltOld : s'.val < metaWaitCount W (g d' 0) := by
              by_cases hd : d' = r
              · subst hd; simp only [g', updateGhost_self, hMWNext] at hlt
                have hneS : s'.val ≠ peer := fun heq => hEq ⟨rfl, Fin.ext heq⟩
                rw [hg]; simp only [metaWaitCount]; omega
              · simp only [g', updateGhost_ne g (Or.inl hd)] at hlt; exact hlt
            obtain ⟨hrel, iR, iW, h1, h2, hR, hW⟩ := inv.metaWait_synced d' s' hltOld
            exact ⟨by rw [hMRNew]; exact hrel, iR, iW, h1, by simp; omega,
              by rw [List.getElem?_append_left (by omega)]; exact hR,
              by rw [List.getElem?_append_left h2]; exact hW⟩
        gridArr0_hist := fun d' harr => by
          have harrOld : gridArr0Done (g d' 0) = Bool.true := by
            by_cases hd : d' = r
            · subst hd; simp [g', hGA0Next] at harr
            · simp only [g', updateGhost_ne g (Or.inl hd)] at harr; exact harr
          obtain ⟨iArr0, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d' harrOld
          refine ⟨iArr0, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ k hi hacc => ?_, fun s' => ?_⟩
          · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
            · exact hbef i occ k hgeti hacc
            · simp [Occurrence.access, Event.accesses] at hacc
          · obtain ⟨iR, iW, h1, h2, hR, hW⟩ := hmw s'
            exact ⟨iR, iW, h1, h2,
              by rw [List.getElem?_append_left (by omega)]; exact hR,
              by rw [List.getElem?_append_left (by omega)]; exact hW⟩
        gridWait0_synced := fun d' pid' hw => by
          have hEqG : ∀ p', gridArr0Done (g' d' p') = gridArr0Done (g d' p') := fun p' => by
            by_cases h' : d' = r ∧ p' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hGA0Next, hg]; rfl
            · simp [g', updateGhost, h']
          have hwOld : gridWait0Done (g d' pid') = Bool.true := by
            by_cases h' : d' = r ∧ pid' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp [g', hGW0Next] at hw
            · simp [g', updateGhost, h'] at hw; exact hw
          obtain ⟨h0, h1, iArr0, iW0, hlt1, hlt2, hA, hG, hmw⟩ := inv.gridWait0_synced d' pid' hwOld
          exact ⟨by rw [hEqG]; exact h0, by rw [hEqG]; exact h1,
            lift_gridWait0_synced hlt1 hlt2 hA hG hmw⟩
        gridWait1_synced := fun d' pid' hw => by
          have hEqG : ∀ p', gridArr1Done (g' d' p') = gridArr1Done (g d' p') := fun p' => by
            by_cases h' : d' = r ∧ p' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hGA1Next, hg]; rfl
            · simp [g', updateGhost, h']
          have hwOld : gridWait1Done (g d' pid') = Bool.true := by
            by_cases h' : d' = r ∧ pid' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp [g', hGW1Next] at hw
            · simp [g', updateGhost, h'] at hw; exact hw
          obtain ⟨h0, h1⟩ := inv.gridWait1_synced d' pid' hwOld
          exact ⟨by rw [hEqG]; exact h0, by rw [hEqG]; exact h1⟩
        compWait_synced := fun d' s' hlt => by
          have hltOld : s'.val < compWaitCount W (g d' 0) := by
            by_cases hd : d' = r
            · subst hd; simp [g', hCWNext] at hlt
            · simp only [g', updateGhost_ne g (Or.inl hd)] at hlt; exact hlt
          have hcr := inv.compWait_synced d' s' hltOld
          by_cases hs : s' = r
          · subst hs; rw [hg] at hcr; simp [compRelCount, ghostRank, pcPhaseRank] at hcr
          · simp only [g', updateGhost_ne g (Or.inl hs)]; exact hcr
        hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
          simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm
          exact .metaFlag r sPeer rfl rfl)
      }, totalBudget_updateGhost_lt P g r 0 _ (by
        rw [hg]; simp only [ghostBudget]; dsimp only [nextPC]; split_ifs with hlt
        · simp only [pcRem, tailAfterPull]; omega
        · rw [pcRem_afterMetaPhase]
          have h0 : W - peer = 1 := by omega
          simp only [pcRem, h0, tailAfterPull]; omega)⟩
  | scanLoad k acc =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨hpid0, hk, haccEq⟩ := hv
    have hpidEq : pid = 0 := Fin.ext hpid0; subst hpidEq
    have hAllRel := inv.all_metaRel_of_scan (d := r) (by rw [hg]; simp [ghostRank, pcPhaseRank])
    have hcell := inv.outSplits_ready hAllRel hk
    have htpLt : P.route.taskPeer k < W := (P.route.task_decode hk).1
    let sPeer : Fin W := ⟨P.route.taskPeer k, htpLt⟩
    have hmw : sPeer.val < metaWaitCount W (g r 0) := by
      rw [hg]; simp [metaWaitCount, ghostRank, pcPhaseRank, sPeer.isLt]
    obtain ⟨_, iRel, iWait, hRW, hWLt, hR, hW⟩ := inv.metaWait_synced r sPeer hmw
    have hNextAcc : acc + P.route.outSplits P.inSplits r.val k = P.localOff r.val (k + 1) := by
      rw [haccEq, localOff_succ]
    simpa [inv.pending_empty, hcell, hNextAcc] using
      mkPlainLoadFire inv hg (nextPC := .scanStore k acc (P.localOff r.val (k + 1)))
        ⟨rfl, hk, haccEq, rfl⟩ (fun h => by cases h)
        rfl rfl rfl rfl rfl rfl rfl rfl rfl (fun _ _ _ _ h => h) rfl rfl rfl
        (by simp [pcRem, tailAfterPull]; omega)
        (.scanOutRead r sPeer k hk rfl rfl rfl rfl rfl iRel iWait hRW hWLt
          (by rw [List.getElem?_append_left (by omega)]; exact hR)
          (by rw [List.getElem?_append_left hWLt]; exact hW))
  | scanStore k acc nextAcc =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨hpid0, hk, haccEq, hnextEq⟩ := hv
    have hpidEq : pid = 0 := Fin.ext hpid0; subst hpidEq
    let nextPC : TSPC := if k + 1 < P.nsplits then .scanLoad (k + 1) nextAcc else .gridArr0
    have hValidNext : ValidPC P init r 0 nextPC := by
      dsimp only [nextPC]; split_ifs with hlt
      · exact ⟨rfl, hlt, hnextEq⟩
      · trivial
    have hMR : metaRelCount W (some (nextPC, Bool.false)) = metaRelCount W (some (.scanStore k acc nextAcc, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
    have hMW : metaWaitCount W (some (nextPC, Bool.false)) = metaWaitCount W (some (.scanStore k acc nextAcc, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
    have hGA0 : gridArr0Done (some (nextPC, Bool.false)) = gridArr0Done (some (.scanStore k acc nextAcc, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
    have hGW0 : gridWait0Done (some (nextPC, Bool.false)) = gridWait0Done (some (.scanStore k acc nextAcc, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [gridWait0Done, ghostRank, pcPhaseRank]
    have hGA1 : gridArr1Done (some (nextPC, Bool.false)) = gridArr1Done (some (.scanStore k acc nextAcc, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
    have hGW1 : gridWait1Done (some (nextPC, Bool.false)) = gridWait1Done (some (.scanStore k acc nextAcc, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
    have hCR : compRelCount W (some (nextPC, Bool.false)) = compRelCount W (some (.scanStore k acc nextAcc, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [compRelCount, ghostRank, pcPhaseRank]
    have hCW : compWaitCount W (some (nextPC, Bool.false)) = compWaitCount W (some (.scanStore k acc nextAcc, Bool.true)) := by
      dsimp only [nextPC]; split_ifs <;> simp [compWaitCount, ghostRank, pcPhaseRank]
    have hWbEq : ∀ d' pid', wbCount P d' pid' (updateGhost g r 0 (some (nextPC, Bool.false)) d' pid') =
        wbCount P d' pid' (g d' pid') := fun d' pid' => by
      by_cases h' : d' = r ∧ pid' = 0
      · rcases h' with ⟨rfl, rfl⟩; simp only [updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [wbCount, ghostRank, pcPhaseRank]
      · simp [updateGhost, h']
    have hTch : TSTouched P (localOffCell r.val k) := Or.inl ⟨r, k, hk, Or.inr (Or.inr rfl)⟩
    simpa [inv.pending_empty] using
      mkPlainStoreFire (w := w) inv hg (nextPC := nextPC) hValidNext hTch
        (fun _ _ => addr_ne_of_region (by simp [localOffCell, metaFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [localOffCell, compFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [localOffCell, gridBarCell]))
        hMR hMW hGA0 hGW0 hGA1 hGW1 (fun _ => hCR) (fun _ => hCW) (fun h => by cases h)
        (fun s' idx' hlt' hi' => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [outSplitsCell, localOffCell]))]
          have hltOld : idx' < exSplitCount P (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; rw [hg]; exact hi'
            · rw [updateGhost_ne g (Or.inl hs)] at hlt'; exact hlt'
          exact inv.outSplits_mem s' idx' hltOld hi')
        (fun s' idx' hlt' hi' hnowb => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, localOffCell]))]
          have hltOld : idx' < exOffCount P (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; rw [hg]; exact hi'
            · rw [updateGhost_ne g (Or.inl hs)] at hlt'; exact hlt'
          exact inv.srcOff_pre_mem s' idx' hltOld hi'
            (fun d' hd' pid' t ht hk' => by rw [← hWbEq]; exact hnowb d' hd' pid' t ht hk'))
        (fun d' k' hlt' hk' => by
          by_cases hEq : d' = r ∧ k' = k
          · rcases hEq with ⟨rfl, rfl⟩; rw [w.read_same, haccEq]
          · have hne : localOffCell d'.val k' ≠ localOffCell r.val k := fun h => by
              obtain ⟨h1, h2⟩ := localOffCell_inj h; exact hEq ⟨Fin.ext h1, h2⟩
            rw [w.read_other _ _ _ _ hne]
            have hltOld : k' < scanCount P (g d' 0) := by
              by_cases hd : d' = r
              · subst hd; simp only [updateGhost_self] at hlt'
                have hneK : k' ≠ k := fun heq => hEq ⟨rfl, heq⟩
                rw [hg]; simp only [scanCount]
                dsimp only [nextPC] at hlt'; split_ifs at hlt' with hlt <;>
                  simp [scanCount, ghostRank, pcPhaseRank] at hlt' <;> omega
              · rw [updateGhost_ne g (Or.inl hd)] at hlt'; exact hlt'
            exact inv.localOff_mem d' k' hltOld hk')
        (fun d' pid' tIdx ht i hi hdone => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [recvCell, localOffCell]))]
          have hdOld : pullRowDone tIdx i (g d' pid') := by
            by_cases h' : d' = r ∧ pid' = 0
            · rcases h' with ⟨rfl, rfl⟩; simp only [updateGhost_self] at hdone
              dsimp only [nextPC] at hdone; split_ifs at hdone <;> simp [pullRowDone, ghostRank, pcPhaseRank] at hdone
            · simp [updateGhost, h'] at hdone; exact hdone
          exact inv.recv_mem d' pid' tIdx ht i hi hdOld)
        (fun d' pid' tIdx hlt' ht => by
          dsimp only
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, localOffCell]))]
          rw [hWbEq] at hlt'; exact inv.wb_mem d' pid' tIdx hlt' ht)
        (fun d' harr k' hEq => by
          obtain ⟨hd, _⟩ := localOffCell_inj hEq
          have hdEq : d' = r := Fin.ext hd.symm; subst hdEq
          rw [hg] at harr; simp [gridArr0Done, ghostRank, pcPhaseRank] at harr)
        (.scanLocalWrite r k hk rfl rfl rfl rfl)
        (by
          dsimp only [nextPC]; split_ifs with hlt
          · simp only [pcRem, tailAfterPull]; omega
          · have h0 : P.nsplits - (k + 1) = 0 := by omega
            simp only [pcRem, h0, tailAfterPull]; omega)
  | gridArr0 =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    simp only [inv.pending_empty, tsLaunch, tsLaunchCfg]
    let g' := updateGhost g r pid (some (.gridWait0, Bool.false))
    have hOldFalse : gridArr0Done (g r pid) = Bool.false := by
      rw [hg]; simp [gridArr0Done, ghostRank, pcPhaseRank]
    have hNewTrue : gridArr0Done (g' r pid) = Bool.true := by
      simp [g', gridArr0Done, ghostRank, pcPhaseRank]
    have hBarVal : addOne (c.mem.cell (gridBarCell r.val 0)) =
        .of .nat ((if gridArr0Done (g' r 0) then 1 else 0) + (if gridArr0Done (g' r 1) then 1 else 0)) := by
      rw [inv.gridBar0_mem r, addOne_of_nat]
      have hpid2 : pid = 0 ∨ pid = 1 := by
        rcases pid with ⟨v, hv⟩
        have : v = 0 ∨ v = 1 := by omega
        rcases this with rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr rfl
      rcases hpid2 with rfl | rfl
      · have h1 : gridArr0Done (g' r 1) = gridArr0Done (g r 1) := by
          simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]
        rw [hOldFalse, hNewTrue, h1]; cases gridArr0Done (g r 1) <;> simp
      · have h0 : gridArr0Done (g' r 0) = gridArr0Done (g r 0) := by
          simp [g', updateGhost_ne g (Or.inr (by decide : (0 : Fin 2) ≠ 1))]
        rw [hOldFalse, hNewTrue, h0]; simp
    have hNotDoneG : ∀ r' : Fin W, ∀ p' : Fin 2, (r' ≠ r ∨ p' ≠ pid) → g' r' p' = g r' p' :=
      fun _ _ hne => updateGhost_ne g hne _
    have hMRAll : ∀ s, metaRelCount W (g' s 0) = metaRelCount W (g s 0) := fun s => by
      by_cases h : s = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, metaRelCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hMWAll : ∀ d, metaWaitCount W (g' d 0) = metaWaitCount W (g d 0) := fun d => by
      by_cases h : d = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, metaWaitCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hScAll : ∀ d, scanCount P (g' d 0) = scanCount P (g d 0) := fun d => by
      by_cases h : d = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, scanCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hWbAll : ∀ d p', wbCount P d p' (g' d p') = wbCount P d p' (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', hg, wbCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hGW0All : ∀ d p', gridWait0Done (g' d p') = gridWait0Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', hg, gridWait0Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hGA1All : ∀ d p', gridArr1Done (g' d p') = gridArr1Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', hg, gridArr1Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hGW1All : ∀ d p', gridWait1Done (g' d p') = gridWait1Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', hg, gridWait1Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hCRAll : ∀ s, compRelCount W (g' s 0) = compRelCount W (g s 0) := fun s => by
      by_cases h : s = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, compRelCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hCWAll : ∀ d, compWaitCount W (g' d 0) = compWaitCount W (g d 0) := fun d => by
      by_cases h : d = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, compWaitCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    refine ⟨g', {
      pending_empty := rfl
      no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
      pc_cta := fun r' pid' => by
        by_cases h : r' = r ∧ pid' = pid
        · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor, normalCfg]
        · have hne : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
          simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
      pc_other := fun b hnone => by
        have hne : b ≠ cta r pid := by intro heq; subst heq; simp at hnone
        simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
      valid_ghost := fun r' pid' => by
        by_cases h : r' = r ∧ pid' = pid
        · rcases h with ⟨rfl, rfl⟩; simp [g', ValidGhost, ValidPC]
        · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
      cta1_ge4 := fun r' => by
        by_cases h : r' = r ∧ (1 : Fin 2) = pid
        · rcases h with ⟨rfl, h1⟩; subst h1; simp [g', ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]; exact inv.cta1_ge4 r'
      frame := fun q hnt => by
        have hne : q ≠ gridBarCell r.val 0 := fun heq => hnt (Or.inr (Or.inr (Or.inr ⟨r, Or.inl heq⟩)))
        rw [w.read_other _ _ _ _ hne]; exact inv.frame q hnt
      outSplits_mem := fun s' idx hlt hi => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [outSplitsCell, gridBarCell]))]
        have hltOld : idx < exSplitCount P (g s' 0) := by
          by_cases h : s' = r ∧ (0 : Fin 2) = pid
          · rcases h with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi
          · simp [g', updateGhost, h] at hlt; exact hlt
        exact inv.outSplits_mem s' idx hltOld hi
      srcOff_pre_mem := fun s' idx hlt hi hnowb => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, gridBarCell]))]
        have hltOld : idx < exOffCount P (g s' 0) := by
          by_cases h : s' = r ∧ (0 : Fin 2) = pid
          · rcases h with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi
          · simp [g', updateGhost, h] at hlt; exact hlt
        exact inv.srcOff_pre_mem s' idx hltOld hi
          (fun d' hd' pid' t ht hk => by rw [← hWbAll]; exact hnowb d' hd' pid' t ht hk)
      localOff_mem := fun d' k hlt hk => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [localOffCell, gridBarCell]))]
        rw [hScAll] at hlt; exact inv.localOff_mem d' k hlt hk
      recv_mem := fun d' pid' t ht i hi hdone => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [recvCell, gridBarCell]))]
        have hdOld : pullRowDone t i (g d' pid') := by
          by_cases h : d' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; simp [g', pullRowDone, ghostRank, pcPhaseRank] at hdone
          · simp [g', updateGhost, h] at hdone; exact hdone
        exact inv.recv_mem d' pid' t ht i hi hdOld
      wb_mem := fun d' pid' t hlt ht => by
        dsimp only
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, gridBarCell]))]
        rw [hWbAll] at hlt; exact inv.wb_mem d' pid' t hlt ht
      metaFlag_mem := fun d' s' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [metaFlagCell, gridBarCell])), hMRAll]
        exact inv.metaFlag_mem d' s'
      compFlag_mem := fun d' s' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [compFlagCell, gridBarCell])), hCRAll]
        exact inv.compFlag_mem d' s'
      gridBar0_mem := fun r' => by
        by_cases hr : r' = r
        · subst hr; rw [w.read_same]; exact hBarVal
        · have hne : gridBarCell r'.val 0 ≠ gridBarCell r.val 0 := fun h => hr (Fin.ext (gridBarCell_inj h).1)
          rw [w.read_other _ _ _ _ hne, hNotDoneG r' 0 (Or.inl hr), hNotDoneG r' 1 (Or.inl hr)]
          exact inv.gridBar0_mem r'
      gridBar1_mem := fun r' => by
        have hne : gridBarCell r'.val 1 ≠ gridBarCell r.val 0 := fun h => by
          have := (gridBarCell_inj h).2; omega
        rw [w.read_other _ _ _ _ hne, hGA1All, hGA1All]; exact inv.gridBar1_mem r'
      metaRel_hist := fun s' d' hrel => by
        rw [hMRAll] at hrel
        obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s' d' hrel
        refine ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
          fun i occ ak m hi hne hacc => ?_⟩
        rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
        · exact huniq i occ ak m hgeti hne hacc
        · simp [Occurrence.access, Event.accesses] at hacc
          exact (addr_ne_of_region (by simp [metaFlagCell, gridBarCell]) hacc.2.1.symm).elim
      metaFlag_unwritten := fun s' d' hnr i occ ak m hi hacc => by
        rw [hMRAll] at hnr
        rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
        · exact inv.metaFlag_unwritten s' d' hnr i occ ak m hgeti hacc
        · simp [Occurrence.access, Event.accesses] at hacc
          exact (addr_ne_of_region (by simp [metaFlagCell, gridBarCell]) hacc.2.1.symm).elim
      metaWait_synced := fun d' s' hlt => by
        rw [hMWAll] at hlt
        obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d' s' hlt
        exact ⟨by rw [hMRAll]; exact hrel, iRel, iWait, h1, by simp; omega,
          by rw [List.getElem?_append_left (by omega)]; exact hR,
          by rw [List.getElem?_append_left h2]; exact hW⟩
      gridArr0_hist := fun d' harr => by
        by_cases hEq : d' = r ∧ pid = 0
        · rcases hEq with ⟨hd', rfl⟩; subst d'
          refine ⟨c.history.length, by simp, by simp [gridArrEmit], ?_, ?_⟩
          · intro i occ k hi hacc
            rcases getElem?_append_cases hi with ⟨hlt, _⟩ | ⟨_, rfl⟩
            · exact hlt
            · simp [Occurrence.access, Event.accesses] at hacc
          · intro s'
            have hmw : s'.val < metaWaitCount W (g r 0) := by
              rw [hg]; simp [metaWaitCount, ghostRank, pcPhaseRank, s'.isLt]
            obtain ⟨_, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced r s' hmw
            exact ⟨iRel, iWait, h1, h2,
              by rw [List.getElem?_append_left (by omega)]; exact hR,
              by rw [List.getElem?_append_left h2]; exact hW⟩
        · have harrOld : gridArr0Done (g d' 0) = Bool.true := by
            have hne : d' ≠ r ∨ (0 : Fin 2) ≠ pid := by
              by_cases hd : d' = r
              · exact Or.inr (fun h0 => hEq ⟨hd, h0.symm⟩)
              · exact Or.inl hd
            rw [hNotDoneG d' 0 hne] at harr; exact harr
          obtain ⟨iArr0, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d' harrOld
          refine ⟨iArr0, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ k hi hacc => ?_, fun s' => ?_⟩
          · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
            · exact hbef i occ k hgeti hacc
            · simp [Occurrence.access, Event.accesses] at hacc
          · obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s'
            exact ⟨iRel, iWait, h1, h2,
              by rw [List.getElem?_append_left (by omega)]; exact hR,
              by rw [List.getElem?_append_left (by omega)]; exact hW⟩
      gridWait0_synced := fun d' pid' hw => by
        rw [hGW0All] at hw
        obtain ⟨h0, h1, iArr0, iW0, hlt1, hlt2, hA, hG, hmw⟩ := inv.gridWait0_synced d' pid' hw
        have hkeep : ∀ p', gridArr0Done (g d' p') = Bool.true → gridArr0Done (g' d' p') = Bool.true := fun p' hp' => by
          by_cases h' : d' = r ∧ p' = pid
          · rcases h' with ⟨rfl, rfl⟩; exact hNewTrue
          · simp [g', updateGhost, h', hp']
        exact ⟨hkeep 0 h0, hkeep 1 h1, lift_gridWait0_synced hlt1 hlt2 hA hG hmw⟩
      gridWait1_synced := fun d' pid' hw => by
        rw [hGW1All] at hw; rw [hGA1All, hGA1All]; exact inv.gridWait1_synced d' pid' hw
      compWait_synced := fun d' s' hlt => by
        rw [hCWAll] at hlt; rw [hCRAll]; exact inv.compWait_synced d' s' hlt
      hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
        simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm
        exact .gridBar r 0 rfl rfl rfl (fun _ => rfl))
    }, totalBudget_updateGhost_lt P g r pid _ (by
      rw [hg]; simp only [ghostBudget, pcRem, tailAfterPull]; omega)⟩
  | gridWait0 =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext
    cases hfire with
    | wait _ _ _ _ _ old hread henab =>
      simp only [inv.pending_empty]
      simp only [Cmp.holds] at henab; subst henab
      have hcell : c.mem.cell (gridBarCell r.val 0) = .of .nat 2 := by
        simp only [Machine.count?] at hread; exact eq_of_readAs_nat hread
      obtain ⟨hArr0, hArr1⟩ := inv_gridBar0_eq2 inv hcell
      obtain ⟨iArr0, hiArr0Lt, hAtArr0, _, hmwArr0⟩ := inv.gridArr0_hist r hArr0
      let nextPC := afterPullTask P r pid 0
      let g' := updateGhost g r pid (some (nextPC, Bool.false))
      have hValidNext : ValidPC P init r pid nextPC := by
        dsimp only [nextPC, afterPullTask]; split_ifs with h <;> simp [ValidPC, h]
      have hRankGe6 : 6 ≤ pcPhaseRank nextPC := by
        dsimp only [nextPC, afterPullTask]; split_ifs <;> simp [pcPhaseRank]
      have hMRAll : ∀ s, metaRelCount W (g' s 0) = metaRelCount W (g s 0) := fun s => by
        by_cases h : s = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterPullTask]; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hMWAll : ∀ d, metaWaitCount W (g' d 0) = metaWaitCount W (g d 0) := fun d => by
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterPullTask]; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hScAll : ∀ d, scanCount P (g' d 0) = scanCount P (g d 0) := fun d => by
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterPullTask]; split_ifs <;> simp [scanCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hGA0All : ∀ d p', gridArr0Done (g' d p') = gridArr0Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = pid
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg, gridArr0Done, ghostRank]
          have h5 : 5 ≤ pcPhaseRank nextPC := by omega
          simp only [h5, decide_true]; rfl
        · simp [g', updateGhost, h]
      have hGA1All : ∀ d p', gridArr1Done (g' d p') = gridArr1Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = pid
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterPullTask]; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hGW1All : ∀ d p', gridWait1Done (g' d p') = gridWait1Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = pid
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterPullTask]; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hWbAll : ∀ d p', wbCount P d p' (g' d p') = wbCount P d p' (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = pid
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterPullTask]; split_ifs <;> simp [wbCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hCRAll : ∀ s, compRelCount W (g' s 0) = compRelCount W (g s 0) := fun s => by
        by_cases h : s = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterPullTask]; split_ifs <;> simp [compRelCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hCWAll : ∀ d, compWaitCount W (g' d 0) = compWaitCount W (g d 0) := fun d => by
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterPullTask]; split_ifs <;> simp [compWaitCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      refine ⟨g', {
        pending_empty := rfl
        no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
        pc_cta := fun r' pid' => by
          by_cases h : r' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor, nextPC]
          · have hne : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
            simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
        pc_other := fun b hnone => by
          have hne : b ≠ cta r pid := by intro heq; subst heq; simp at hnone
          simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
        valid_ghost := fun r' pid' => by
          by_cases h : r' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; simp [g', ValidGhost, hValidNext]
          · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
        cta1_ge4 := fun r' => by
          by_cases h : r' = r ∧ (1 : Fin 2) = pid
          · rcases h with ⟨rfl, h1⟩; subst h1; simp [g', ghostRank]; omega
          · simp [g', updateGhost, h]; exact inv.cta1_ge4 r'
        frame := inv.frame
        outSplits_mem := fun s' idx hlt hi => by
          have hltOld : idx < exSplitCount P (g s' 0) := by
            by_cases h : s' = r ∧ (0 : Fin 2) = pid
            · rcases h with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi
            · simp [g', updateGhost, h] at hlt; exact hlt
          exact inv.outSplits_mem s' idx hltOld hi
        srcOff_pre_mem := fun s' idx hlt hi hnowb => by
          have hltOld : idx < exOffCount P (g s' 0) := by
            by_cases h : s' = r ∧ (0 : Fin 2) = pid
            · rcases h with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi
            · simp [g', updateGhost, h] at hlt; exact hlt
          exact inv.srcOff_pre_mem s' idx hltOld hi
            (fun d' hd' pid' t ht hk => by rw [← hWbAll]; exact hnowb d' hd' pid' t ht hk)
        localOff_mem := fun d' k hlt hk => by rw [hScAll] at hlt; exact inv.localOff_mem d' k hlt hk
        recv_mem := fun d' pid' t ht i hi hdone => by
          by_cases h : d' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self] at hdone
            dsimp only [nextPC, afterPullTask] at hdone
            split_ifs at hdone with hpos
            · simp [pullRowDone] at hdone
            · omega
          · simp [g', updateGhost, h] at hdone; exact inv.recv_mem d' pid' t ht i hi hdone
        wb_mem := fun d' pid' t hlt ht => by rw [hWbAll] at hlt; exact inv.wb_mem d' pid' t hlt ht
        metaFlag_mem := fun d' s' => by rw [hMRAll]; exact inv.metaFlag_mem d' s'
        compFlag_mem := fun d' s' => by rw [hCRAll]; exact inv.compFlag_mem d' s'
        gridBar0_mem := fun r' => by rw [hGA0All, hGA0All]; exact inv.gridBar0_mem r'
        gridBar1_mem := fun r' => by rw [hGA1All, hGA1All]; exact inv.gridBar1_mem r'
        metaRel_hist := fun s' d' hrel => by
          rw [hMRAll] at hrel
          obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s' d' hrel
          refine ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ ak m hi hne hacc => ?_⟩
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact huniq i occ ak m hgeti hne hacc
          · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; rfl
        metaFlag_unwritten := fun s' d' hnr i occ ak m hi hacc => by
          rw [hMRAll] at hnr
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact inv.metaFlag_unwritten s' d' hnr i occ ak m hgeti hacc
          · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; rfl
        metaWait_synced := fun d' s' hlt => by
          rw [hMWAll] at hlt
          obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d' s' hlt
          exact ⟨by rw [hMRAll]; exact hrel, iRel, iWait, h1, by simp; omega,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left h2]; exact hW⟩
        gridArr0_hist := fun d' harr => by
          rw [hGA0All] at harr
          obtain ⟨iA, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d' harr
          refine ⟨iA, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ k hi hacc => ?_, fun s' => ?_⟩
          · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
            · exact hbef i occ k hgeti hacc
            · simp [Occurrence.access, Event.accesses] at hacc
          · obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s'
            exact ⟨iRel, iWait, h1, h2,
              by rw [List.getElem?_append_left (by omega)]; exact hR,
              by rw [List.getElem?_append_left (by omega)]; exact hW⟩
        gridWait0_synced := fun d' pid' hw => by
          by_cases hEq : d' = r ∧ pid' = pid
          · rcases hEq with ⟨rfl, rfl⟩
            refine ⟨by rw [hGA0All]; exact hArr0, by rw [hGA0All]; exact hArr1,
              iArr0, c.history.length, hiArr0Lt, by simp,
              by rw [List.getElem?_append_left hiArr0Lt]; exact hAtArr0,
              by simp [gridWaitEmit], fun s' => ?_⟩
            obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmwArr0 s'
            exact ⟨iRel, iWait, h1, h2,
              by rw [List.getElem?_append_left (by omega)]; exact hR,
              by rw [List.getElem?_append_left (by omega)]; exact hW⟩
          · have hwOld : gridWait0Done (g d' pid') = Bool.true := by
              simp [g', updateGhost, hEq] at hw; exact hw
            obtain ⟨h0, h1, iA, iW, h1', h2', hA, hG, hmw⟩ := inv.gridWait0_synced d' pid' hwOld
            exact ⟨by rw [hGA0All]; exact h0, by rw [hGA0All]; exact h1,
              lift_gridWait0_synced h1' h2' hA hG hmw⟩
        gridWait1_synced := fun d' pid' hw => by
          rw [hGW1All] at hw; rw [hGA1All, hGA1All]; exact inv.gridWait1_synced d' pid' hw
        compWait_synced := fun d' s' hlt => by
          rw [hCWAll] at hlt; rw [hCRAll]; exact inv.compWait_synced d' s' hlt
        hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
          simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm
          exact .gridBar r 0 rfl rfl rfl (fun h => by cases h))
      }, totalBudget_updateGhost_lt P g r pid _ (by
        rw [hg]; simp only [ghostBudget]
        rw [pcRem_afterPullTask]; simp only [pcRem]; omega)⟩
  | pullLoadSplit tIdx =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    have ht : tIdx < (P.tasks r pid).length := hv
    have hkMem := getD_mem_tasks ht
    have hkLt : (P.tasks r pid).getD tIdx 0 < P.nsplits := mem_tasks_lt hkMem
    have hgw0 : gridWait0Done (g r pid) = Bool.true := by rw [hg]; simp [gridWait0Done, ghostRank, pcPhaseRank]
    obtain ⟨hArr0, _, iArr0, iW0, hAW, hW0Lt, hA, hG, hmw⟩ := inv.gridWait0_synced r pid hgw0
    have hAllRel := inv.all_metaRel_of_gridArr0 hArr0
    have hcell := inv.outSplits_ready hAllRel hkLt
    have htpLt : P.route.taskPeer ((P.tasks r pid).getD tIdx 0) < W := (P.route.task_decode hkLt).1
    let sPeer : Fin W := ⟨P.route.taskPeer ((P.tasks r pid).getD tIdx 0), htpLt⟩
    obtain ⟨iRel, iWait, hRW, hWA, hR, hW⟩ := hmw sPeer
    rw [inv.pending_empty]; dsimp only; rw [hcell]
    simpa using
      mkPlainLoadFire inv hg
        (nextPC := .pullLoadSrcOff tIdx (P.route.outSplits P.inSplits r.val ((P.tasks r pid).getD tIdx 0)))
        ⟨ht, rfl⟩ (fun _ => by simp [pcPhaseRank])
        rfl rfl rfl rfl rfl rfl rfl rfl rfl (fun _ _ _ _ h => h) rfl rfl rfl
        (by simp [pcRem, tailAfterPull]; omega)
        (.pullOutRead r sPeer pid _ hkMem rfl rfl rfl rfl rfl iRel iWait iArr0 iW0 hRW hWA hAW hW0Lt
          (by rw [List.getElem?_append_left (by omega)]; exact hR)
          (by rw [List.getElem?_append_left (by omega)]; exact hW)
          (by rw [List.getElem?_append_left (by omega)]; exact hA)
          (by rw [List.getElem?_append_left hW0Lt]; exact hG))
  | pullLoadSrcOff tIdx cnt =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨ht, hcnt⟩ := hv
    have hkMem := getD_mem_tasks ht
    have hkLt : (P.tasks r pid).getD tIdx 0 < P.nsplits := mem_tasks_lt hkMem
    have hgw0 : gridWait0Done (g r pid) = Bool.true := by rw [hg]; simp [gridWait0Done, ghostRank, pcPhaseRank]
    obtain ⟨hArr0, _, iArr0, iW0, hAW, hW0Lt, hA, hG, hmw⟩ := inv.gridWait0_synced r pid hgw0
    have hAllRel := inv.all_metaRel_of_gridArr0 hArr0
    have hnowb : wbCount P r pid (g r pid) ≤ tIdx := by rw [hg]; simp [wbCount, ghostRank, pcPhaseRank]
    have hcell := inv.srcOff_pre_ready ht hAllRel hnowb
    have htpLt : P.route.taskPeer ((P.tasks r pid).getD tIdx 0) < W := (P.route.task_decode hkLt).1
    let sPeer : Fin W := ⟨P.route.taskPeer ((P.tasks r pid).getD tIdx 0), htpLt⟩
    obtain ⟨iRel, iWait, hRW, hWA, hR, hW⟩ := hmw sPeer
    rw [inv.pending_empty]; dsimp only; rw [hcell]
    simpa using
      mkPlainLoadFire inv hg
        (nextPC := .pullLoadLocalOff tIdx cnt (P.route.srcOff P.inOff r.val ((P.tasks r pid).getD tIdx 0)))
        ⟨ht, hcnt, rfl⟩ (fun _ => by simp [pcPhaseRank])
        rfl rfl rfl rfl rfl rfl rfl rfl rfl (fun _ _ _ _ h => h) rfl rfl rfl
        (by simp [pcRem, tailAfterPull]; omega)
        (.pullSrcRead r sPeer pid _ hkMem rfl rfl rfl rfl rfl iRel iWait iArr0 iW0 hRW hWA hAW hW0Lt
          (by rw [List.getElem?_append_left (by omega)]; exact hR)
          (by rw [List.getElem?_append_left (by omega)]; exact hW)
          (by rw [List.getElem?_append_left (by omega)]; exact hA)
          (by rw [List.getElem?_append_left hW0Lt]; exact hG))
  | pullLoadLocalOff tIdx cnt srcOff =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨ht, hcnt, hsrc⟩ := hv
    have hkMem := getD_mem_tasks ht
    have hkLt : (P.tasks r pid).getD tIdx 0 < P.nsplits := mem_tasks_lt hkMem
    have hgw0 : gridWait0Done (g r pid) = Bool.true := by rw [hg]; simp [gridWait0Done, ghostRank, pcPhaseRank]
    obtain ⟨hArr0, _, iArr0, iW0, hAW, hW0Lt, hA, hG, _⟩ := inv.gridWait0_synced r pid hgw0
    have hcell := inv.localOff_ready hArr0 hkLt
    let nextPC : TSPC :=
      if 0 < cnt then .pullRowLoad tIdx cnt srcOff (P.localOff r.val ((P.tasks r pid).getD tIdx 0)) 0
      else afterPullTask P r pid (tIdx + 1)
    have hValidNext : ValidPC P init r pid nextPC := by
      dsimp only [nextPC]; split_ifs with hpos
      · exact ⟨ht, hcnt, hsrc, rfl, hpos⟩
      · unfold afterPullTask; split_ifs with hlt <;> simp [ValidPC, hlt]
    have hCta1 : pid = 1 → 4 ≤ pcPhaseRank nextPC := fun _ => by
      dsimp only [nextPC]; split_ifs
      · simp [pcPhaseRank]
      · unfold afterPullTask; split_ifs <;> simp [pcPhaseRank]
    have hMR : metaRelCount W (some (nextPC, Bool.false)) = metaRelCount W (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
    have hMW : metaWaitCount W (some (nextPC, Bool.false)) = metaWaitCount W (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
    have hSc : scanCount P (some (nextPC, Bool.false)) = scanCount P (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [scanCount, ghostRank, pcPhaseRank]
    have hGA0 : gridArr0Done (some (nextPC, Bool.false)) = gridArr0Done (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
    have hGW0 : gridWait0Done (some (nextPC, Bool.false)) = gridWait0Done (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [gridWait0Done, ghostRank, pcPhaseRank]
    have hGA1 : gridArr1Done (some (nextPC, Bool.false)) = gridArr1Done (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
    have hGW1 : gridWait1Done (some (nextPC, Bool.false)) = gridWait1Done (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
    have hWb : wbCount P r pid (some (nextPC, Bool.false)) = wbCount P r pid (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [wbCount, ghostRank, pcPhaseRank]
    have hCR : compRelCount W (some (nextPC, Bool.false)) = compRelCount W (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [compRelCount, ghostRank, pcPhaseRank]
    have hCW : compWaitCount W (some (nextPC, Bool.false)) = compWaitCount W (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [compWaitCount, ghostRank, pcPhaseRank]
    have hExS : exSplitCount P (some (nextPC, Bool.false)) = exSplitCount P (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> rfl
    have hExO : exOffCount P (some (nextPC, Bool.false)) = exOffCount P (some (.pullLoadLocalOff tIdx cnt srcOff, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> rfl
    rw [inv.pending_empty]; dsimp only; rw [hcell]
    simpa using
      mkPlainLoadFire inv hg (nextPC := nextPC) hValidNext hCta1
        hExS hExO hMR hMW hSc hGA0 hGW0 hGA1 hGW1
        (fun t' ht' i' hi' hdone => by
          dsimp only [nextPC] at hdone; split_ifs at hdone with hpos
          · simp only [pullRowDone] at hdone ⊢; omega
          · have hcnt0 : cnt = 0 := by omega
            unfold afterPullTask at hdone; split_ifs at hdone with hlt
            · simp only [pullRowDone] at hdone ⊢
              by_cases hteq : t' = tIdx
              · subst hteq; omega
              · omega
            · simp only [pullRowDone]
              by_cases hteq : t' = tIdx
              · subst hteq; omega
              · omega)
        hWb hCR hCW
        (by
          dsimp only [nextPC]; split_ifs with hpos
          · simp only [pcRem, tailAfterPull]; omega
          · have hcnt0 : cnt = 0 := by omega
            rw [pcRem_afterPullTask]; simp only [pcRem, hcnt0, tailAfterPull]; omega)
        (.pullLocalRead r pid _ hkMem rfl rfl rfl rfl iArr0 iW0 hAW hW0Lt
          (by rw [List.getElem?_append_left (by omega)]; exact hA)
          (by rw [List.getElem?_append_left hW0Lt]; exact hG))
  | pullRowLoad tIdx cnt srcOff localOff i =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨ht, hcnt, hsrc, hloc, hi⟩ := hv
    have hcell : c.mem.cell (sendCell (P.route.taskPeer ((P.tasks r pid).getD tIdx 0)) (srcOff + i)) =
        init.cell (sendCell (P.route.taskPeer ((P.tasks r pid).getD tIdx 0)) (srcOff + i)) :=
      inv.frame _ (by rintro (⟨_, _, _, h | h | h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, h | h⟩ | ⟨_, h | h⟩) <;>
        exact addr_ne_of_region (by simp [sendCell, outSplitsCell, srcOffCell, localOffCell, recvCell, metaFlagCell, compFlagCell, gridBarCell]) h)
    rw [inv.pending_empty]; dsimp only; rw [hcell]
    simpa using
      mkPlainLoadFire inv hg
        (nextPC := .pullRowStore tIdx cnt srcOff localOff i (init.cell (sendCell (P.route.taskPeer ((P.tasks r pid).getD tIdx 0)) (srcOff + i))))
        ⟨ht, hcnt, hsrc, hloc, hi, rfl⟩ (fun _ => by simp [pcPhaseRank])
        rfl rfl rfl rfl rfl rfl rfl rfl rfl (fun _ _ _ _ h => h) rfl rfl rfl
        (by simp [pcRem, tailAfterPull]; omega)
        (.sendRead _ _ rfl rfl rfl)
  | pullRowStore tIdx cnt srcOff localOff i val =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨ht, hcnt, hsrc, hloc, hi, hval⟩ := hv
    have hkMem := getD_mem_tasks ht
    have hkLt : (P.tasks r pid).getD tIdx 0 < P.nsplits := mem_tasks_lt hkMem
    let k0 := (P.tasks r pid).getD tIdx 0
    have hTch : TSTouched P (recvCell r.val (localOff + i)) := by
      rw [hloc]; exact Or.inr (Or.inl ⟨r, k0, hkLt, i, by dsimp only [k0]; omega, rfl⟩)
    let nextPC : TSPC :=
      if i + 1 < cnt then .pullRowLoad tIdx cnt srcOff localOff (i + 1)
      else afterPullTask P r pid (tIdx + 1)
    have hValidNext : ValidPC P init r pid nextPC := by
      dsimp only [nextPC]; split_ifs with hlt
      · exact ⟨ht, hcnt, hsrc, hloc, hlt⟩
      · unfold afterPullTask; split_ifs with ht' <;> simp [ValidPC, ht']
    have hMR : metaRelCount W (some (nextPC, Bool.false)) = metaRelCount W (some (.pullRowStore tIdx cnt srcOff localOff i val, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
    have hMW : metaWaitCount W (some (nextPC, Bool.false)) = metaWaitCount W (some (.pullRowStore tIdx cnt srcOff localOff i val, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
    have hGA0 : gridArr0Done (some (nextPC, Bool.false)) = gridArr0Done (some (.pullRowStore tIdx cnt srcOff localOff i val, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
    have hGW0 : gridWait0Done (some (nextPC, Bool.false)) = gridWait0Done (some (.pullRowStore tIdx cnt srcOff localOff i val, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [gridWait0Done, ghostRank, pcPhaseRank]
    have hGA1 : gridArr1Done (some (nextPC, Bool.false)) = gridArr1Done (some (.pullRowStore tIdx cnt srcOff localOff i val, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
    have hGW1 : gridWait1Done (some (nextPC, Bool.false)) = gridWait1Done (some (.pullRowStore tIdx cnt srcOff localOff i val, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
    have hCR : compRelCount W (some (nextPC, Bool.false)) = compRelCount W (some (.pullRowStore tIdx cnt srcOff localOff i val, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [compRelCount, ghostRank, pcPhaseRank]
    have hCW : compWaitCount W (some (nextPC, Bool.false)) = compWaitCount W (some (.pullRowStore tIdx cnt srcOff localOff i val, Bool.true)) := by
      dsimp only [nextPC]; split_ifs
      · rfl
      · unfold afterPullTask; split_ifs <;> simp [compWaitCount, ghostRank, pcPhaseRank]
    have hWbEq : ∀ d' pid', wbCount P d' pid' (updateGhost g r pid (some (nextPC, Bool.false)) d' pid') =
        wbCount P d' pid' (g d' pid') := fun d' pid' => by
      by_cases h' : d' = r ∧ pid' = pid
      · rcases h' with ⟨rfl, rfl⟩; simp only [updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs
        · rfl
        · unfold afterPullTask; split_ifs <;> simp [wbCount, ghostRank, pcPhaseRank]
      · simp [updateGhost, h']
    simpa [inv.pending_empty] using
      mkPlainStoreFire (w := w) inv hg (nextPC := nextPC) hValidNext hTch
        (fun _ _ => addr_ne_of_region (by simp [recvCell, metaFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [recvCell, compFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [recvCell, gridBarCell]))
        hMR hMW hGA0 hGW0 hGA1 hGW1 (fun _ => hCR) (fun _ => hCW)
        (fun _ => by
          dsimp only [nextPC]
          split_ifs
          · simp [pcPhaseRank]
          · unfold afterPullTask; split_ifs <;> simp [pcPhaseRank])
        (fun s' idx' hlt' hi' => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [outSplitsCell, recvCell]))]
          have hltOld : idx' < exSplitCount P (g s' 0) := by
            by_cases h' : s' = r ∧ (0 : Fin 2) = pid
            · rcases h' with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi'
            · simp [updateGhost, h'] at hlt'; exact hlt'
          exact inv.outSplits_mem s' idx' hltOld hi')
        (fun s' idx' hlt' hi' hnowb => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, recvCell]))]
          have hltOld : idx' < exOffCount P (g s' 0) := by
            by_cases h' : s' = r ∧ (0 : Fin 2) = pid
            · rcases h' with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi'
            · simp [updateGhost, h'] at hlt'; exact hlt'
          exact inv.srcOff_pre_mem s' idx' hltOld hi'
            (fun d' hd' pid' t ht' hk' => by rw [← hWbEq]; exact hnowb d' hd' pid' t ht' hk'))
        (fun d' k' hlt' hk' => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [localOffCell, recvCell]))]
          have hltOld : k' < scanCount P (g d' 0) := by
            by_cases h' : d' = r ∧ (0 : Fin 2) = pid
            · rcases h' with ⟨rfl, h0⟩; subst h0; rw [hg]; simp [scanCount, ghostRank, pcPhaseRank, hk']
            · simp [updateGhost, h'] at hlt'; exact hlt'
          exact inv.localOff_mem d' k' hltOld hk')
        (fun d' pid' t' ht' j hj hdone => by
          by_cases hEq : d' = r ∧ pid' = pid ∧ t' = tIdx ∧ j = i
          · rcases hEq with ⟨rfl, rfl, rfl, rfl⟩
            rw [← hloc, w.read_same, hval, hsrc]
          · have hneCell : recvCell d'.val (P.localOff d'.val ((P.tasks d' pid').getD t' 0) + j) ≠
                recvCell r.val (localOff + i) := fun h => by
              obtain ⟨hd, hoff⟩ := recvCell_inj' h
              have hdEq : d' = r := Fin.ext hd; subst d'
              rw [hloc] at hoff
              have hk'Mem := getD_mem_tasks ht'
              obtain ⟨hkEq, hjEq⟩ := recv_inj P r (mem_tasks_lt hk'Mem) hkLt hj (by omega) hoff
              have hpidEq : pid' = pid := tasks_ne (hkEq ▸ hk'Mem) hkMem
              subst pid'
              have htEq : t' = tIdx := getD_tasks_inj ht' ht hkEq
              exact hEq ⟨rfl, rfl, htEq, hjEq⟩
            rw [w.read_other _ _ _ _ hneCell]
            have hdOld : pullRowDone t' j (g d' pid') := by
              by_cases h' : d' = r ∧ pid' = pid
              · rcases h' with ⟨rfl, rfl⟩
                simp only [updateGhost_self] at hdone
                rw [hg]; simp only [pullRowDone]
                dsimp only [nextPC] at hdone; split_ifs at hdone with hlt
                · simp only [pullRowDone] at hdone
                  rcases hdone with h1 | ⟨rfl, h2⟩
                  · exact Or.inl h1
                  · have hjne : j ≠ i := fun heq => hEq ⟨rfl, rfl, rfl, heq⟩
                    exact Or.inr ⟨rfl, by omega⟩
                · unfold afterPullTask at hdone; split_ifs at hdone with ht2
                  · simp only [pullRowDone] at hdone
                    by_cases hteq : t' = tIdx
                    · subst hteq
                      have hjne : j ≠ i := fun heq => hEq ⟨rfl, rfl, rfl, heq⟩
                      exact Or.inr ⟨rfl, by omega⟩
                    · exact Or.inl (by omega)
                  · by_cases hteq : t' = tIdx
                    · subst hteq
                      have hjne : j ≠ i := fun heq => hEq ⟨rfl, rfl, rfl, heq⟩
                      exact Or.inr ⟨rfl, by omega⟩
                    · exact Or.inl (by omega)
              · simp [updateGhost, h'] at hdone; exact hdone
            exact inv.recv_mem d' pid' t' ht' j hj hdOld)
        (fun d' pid' t' hlt' ht' => by
          dsimp only
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, recvCell]))]
          rw [hWbEq] at hlt'; exact inv.wb_mem d' pid' t' hlt' ht')
        (fun _ _ _ h => addr_ne_of_region (by simp [recvCell, localOffCell]) h)
        (.pullRecvWrite r pid k0 i hkMem (by dsimp only [k0]; omega) (by rw [hloc]) rfl rfl rfl)
        (by
          dsimp only [nextPC]; split_ifs with hlt
          · simp only [pcRem, tailAfterPull]; omega
          · rw [pcRem_afterPullTask]; have h0 : cnt - (i + 1) = 0 := by omega
            simp only [pcRem, h0, tailAfterPull]; omega)
  | gridArr1 =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    simp only [inv.pending_empty, tsLaunch, tsLaunchCfg]
    let g' := updateGhost g r pid (some (.gridWait1, Bool.false))
    have hOldFalse : gridArr1Done (g r pid) = Bool.false := by
      rw [hg]; simp [gridArr1Done, ghostRank, pcPhaseRank]
    have hNewTrue : gridArr1Done (g' r pid) = Bool.true := by
      simp [g', gridArr1Done, ghostRank, pcPhaseRank]
    have hBarVal : addOne (c.mem.cell (gridBarCell r.val 1)) =
        .of .nat ((if gridArr1Done (g' r 0) then 1 else 0) + (if gridArr1Done (g' r 1) then 1 else 0)) := by
      rw [inv.gridBar1_mem r, addOne_of_nat]
      have hpid2 : pid = 0 ∨ pid = 1 := by
        rcases pid with ⟨v, hv⟩
        have : v = 0 ∨ v = 1 := by omega
        rcases this with rfl | rfl
        · exact Or.inl rfl
        · exact Or.inr rfl
      rcases hpid2 with rfl | rfl
      · have h1 : gridArr1Done (g' r 1) = gridArr1Done (g r 1) := by
          simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]
        rw [hOldFalse, hNewTrue, h1]; cases gridArr1Done (g r 1) <;> simp
      · have h0 : gridArr1Done (g' r 0) = gridArr1Done (g r 0) := by
          simp [g', updateGhost_ne g (Or.inr (by decide : (0 : Fin 2) ≠ 1))]
        rw [hOldFalse, hNewTrue, h0]; simp
    have hMRAll : ∀ s, metaRelCount W (g' s 0) = metaRelCount W (g s 0) := fun s => by
      by_cases h : s = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, metaRelCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hMWAll : ∀ d, metaWaitCount W (g' d 0) = metaWaitCount W (g d 0) := fun d => by
      by_cases h : d = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, metaWaitCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hScAll : ∀ d, scanCount P (g' d 0) = scanCount P (g d 0) := fun d => by
      by_cases h : d = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, scanCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hGA0All : ∀ d p', gridArr0Done (g' d p') = gridArr0Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', hg, gridArr0Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hGW0All : ∀ d p', gridWait0Done (g' d p') = gridWait0Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', hg, gridWait0Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hGW1All : ∀ d p', gridWait1Done (g' d p') = gridWait1Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', hg, gridWait1Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hWbAll : ∀ d p', wbCount P d p' (g' d p') = wbCount P d p' (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = pid
      · rcases h with ⟨rfl, rfl⟩; simp [g', hg, wbCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hCRAll : ∀ s, compRelCount W (g' s 0) = compRelCount W (g s 0) := fun s => by
      by_cases h : s = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, compRelCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hCWAll : ∀ d, compWaitCount W (g' d 0) = compWaitCount W (g d 0) := fun d => by
      by_cases h : d = r ∧ (0 : Fin 2) = pid
      · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hg, compWaitCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    refine ⟨g', {
      pending_empty := rfl
      no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
      pc_cta := fun r' pid' => by
        by_cases h : r' = r ∧ pid' = pid
        · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor]
        · have hne : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
          simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
      pc_other := fun b hnone => by
        have hne : b ≠ cta r pid := by intro heq; subst heq; simp at hnone
        simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
      valid_ghost := fun r' pid' => by
        by_cases h : r' = r ∧ pid' = pid
        · rcases h with ⟨rfl, rfl⟩; simp [g', ValidGhost, ValidPC]
        · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
      cta1_ge4 := fun r' => by
        by_cases h : r' = r ∧ (1 : Fin 2) = pid
        · rcases h with ⟨rfl, h1⟩; subst h1; simp [g', ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]; exact inv.cta1_ge4 r'
      frame := fun q hnt => by
        have hne : q ≠ gridBarCell r.val 1 := fun heq => hnt (Or.inr (Or.inr (Or.inr ⟨r, Or.inr heq⟩)))
        rw [w.read_other _ _ _ _ hne]; exact inv.frame q hnt
      outSplits_mem := fun s' idx hlt hi => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [outSplitsCell, gridBarCell]))]
        have hltOld : idx < exSplitCount P (g s' 0) := by
          by_cases h : s' = r ∧ (0 : Fin 2) = pid
          · rcases h with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi
          · simp [g', updateGhost, h] at hlt; exact hlt
        exact inv.outSplits_mem s' idx hltOld hi
      srcOff_pre_mem := fun s' idx hlt hi hnowb => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, gridBarCell]))]
        have hltOld : idx < exOffCount P (g s' 0) := by
          by_cases h : s' = r ∧ (0 : Fin 2) = pid
          · rcases h with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi
          · simp [g', updateGhost, h] at hlt; exact hlt
        exact inv.srcOff_pre_mem s' idx hltOld hi
          (fun d' hd' pid' t ht hk => by rw [← hWbAll]; exact hnowb d' hd' pid' t ht hk)
      localOff_mem := fun d' k hlt hk => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [localOffCell, gridBarCell]))]
        rw [hScAll] at hlt; exact inv.localOff_mem d' k hlt hk
      recv_mem := fun d' pid' t ht i hi hdone => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [recvCell, gridBarCell]))]
        have hdOld : pullRowDone t i (g d' pid') := by
          by_cases h : d' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; rw [hg]; simp [pullRowDone, ghostRank, pcPhaseRank]
          · simp [g', updateGhost, h] at hdone; exact hdone
        exact inv.recv_mem d' pid' t ht i hi hdOld
      wb_mem := fun d' pid' t hlt ht => by
        dsimp only
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, gridBarCell]))]
        rw [hWbAll] at hlt; exact inv.wb_mem d' pid' t hlt ht
      metaFlag_mem := fun d' s' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [metaFlagCell, gridBarCell])), hMRAll]
        exact inv.metaFlag_mem d' s'
      compFlag_mem := fun d' s' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [compFlagCell, gridBarCell])), hCRAll]
        exact inv.compFlag_mem d' s'
      gridBar0_mem := fun r' => by
        have hne : gridBarCell r'.val 0 ≠ gridBarCell r.val 1 := fun h => by
          have := (gridBarCell_inj h).2; omega
        rw [w.read_other _ _ _ _ hne, hGA0All, hGA0All]; exact inv.gridBar0_mem r'
      gridBar1_mem := fun r' => by
        by_cases hr : r' = r
        · subst hr; rw [w.read_same]; exact hBarVal
        · have hne : gridBarCell r'.val 1 ≠ gridBarCell r.val 1 := fun h => hr (Fin.ext (gridBarCell_inj h).1)
          rw [w.read_other _ _ _ _ hne]
          simp only [g', updateGhost_ne g (Or.inl hr)]
          exact inv.gridBar1_mem r'
      metaRel_hist := fun s' d' hrel => by
        rw [hMRAll] at hrel
        obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s' d' hrel
        refine ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
          fun i occ ak m hi hne hacc => ?_⟩
        rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
        · exact huniq i occ ak m hgeti hne hacc
        · simp [Occurrence.access, Event.accesses] at hacc
          exact (addr_ne_of_region (by simp [metaFlagCell, gridBarCell]) hacc.2.1.symm).elim
      metaFlag_unwritten := fun s' d' hnr i occ ak m hi hacc => by
        rw [hMRAll] at hnr
        rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
        · exact inv.metaFlag_unwritten s' d' hnr i occ ak m hgeti hacc
        · simp [Occurrence.access, Event.accesses] at hacc
          exact (addr_ne_of_region (by simp [metaFlagCell, gridBarCell]) hacc.2.1.symm).elim
      metaWait_synced := fun d' s' hlt => by
        rw [hMWAll] at hlt
        obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d' s' hlt
        exact ⟨by rw [hMRAll]; exact hrel, iRel, iWait, h1, by simp; omega,
          by rw [List.getElem?_append_left (by omega)]; exact hR,
          by rw [List.getElem?_append_left h2]; exact hW⟩
      gridArr0_hist := fun d' harr => by
        rw [hGA0All] at harr
        obtain ⟨iArr0, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d' harr
        refine ⟨iArr0, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
          fun i occ k hi hacc => ?_, fun s' => ?_⟩
        · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact hbef i occ k hgeti hacc
          · simp [Occurrence.access, Event.accesses] at hacc
        · obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s'
          exact ⟨iRel, iWait, h1, h2,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left (by omega)]; exact hW⟩
      gridWait0_synced := fun d' pid' hw => by
        rw [hGW0All] at hw
        obtain ⟨h0, h1, iArr0, iW0, hlt1, hlt2, hA, hG, hmw⟩ := inv.gridWait0_synced d' pid' hw
        exact ⟨by rw [hGA0All]; exact h0, by rw [hGA0All]; exact h1,
          lift_gridWait0_synced hlt1 hlt2 hA hG hmw⟩
      gridWait1_synced := fun d' pid' hw => by
        rw [hGW1All] at hw
        obtain ⟨h0, h1⟩ := inv.gridWait1_synced d' pid' hw
        have hkeep : ∀ p', gridArr1Done (g d' p') = Bool.true → gridArr1Done (g' d' p') = Bool.true := fun p' hp' => by
          by_cases h' : d' = r ∧ p' = pid
          · rcases h' with ⟨rfl, rfl⟩; exact hNewTrue
          · simp [g', updateGhost, h', hp']
        exact ⟨hkeep 0 h0, hkeep 1 h1⟩
      compWait_synced := fun d' s' hlt => by
        rw [hCWAll] at hlt; rw [hCRAll]; exact inv.compWait_synced d' s' hlt
      hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
        simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm
        exact .gridBar r 1 rfl rfl rfl (fun _ => rfl))
    }, totalBudget_updateGhost_lt P g r pid _ (by
      rw [hg]; simp only [ghostBudget, pcRem, tailAfterPull]; omega)⟩
  | gridWait1 =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext
    cases hfire with
    | wait _ _ _ _ _ old hread henab =>
      simp only [inv.pending_empty]
      simp only [Cmp.holds] at henab; subst henab
      have hcell : c.mem.cell (gridBarCell r.val 1) = .of .nat 2 := by
        simp only [Machine.count?] at hread; exact eq_of_readAs_nat hread
      obtain ⟨hArr0, hArr1⟩ := inv_gridBar1_eq2 inv hcell
      let nextPC := afterWbTask P r pid 0
      let g' := updateGhost g r pid (some (nextPC, Bool.false))
      have hValidNext : ValidPC P init r pid nextPC := by
        dsimp only [nextPC, afterWbTask]; split_ifs with h1 h2
        · exact h1
        · exact ⟨h2, hWpos⟩
        · trivial
      have hRankGe9 : 9 ≤ pcPhaseRank nextPC := by
        dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [pcPhaseRank]
      have hMRAll : ∀ s, metaRelCount W (g' s 0) = metaRelCount W (g s 0) := fun s => by
        by_cases h : s = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hMWAll : ∀ d, metaWaitCount W (g' d 0) = metaWaitCount W (g d 0) := fun d => by
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hScAll : ∀ d, scanCount P (g' d 0) = scanCount P (g d 0) := fun d => by
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [scanCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hGA0All : ∀ d p', gridArr0Done (g' d p') = gridArr0Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = pid
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg, gridArr0Done, ghostRank]
          have h5 : 5 ≤ pcPhaseRank nextPC := by omega
          simp only [h5, decide_true]; rfl
        · simp [g', updateGhost, h]
      have hGW0All : ∀ d p', gridWait0Done (g' d p') = gridWait0Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = pid
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg, gridWait0Done, ghostRank]
          have h6 : 6 ≤ pcPhaseRank nextPC := by omega
          simp only [h6, decide_true]; rfl
        · simp [g', updateGhost, h]
      have hGA1All : ∀ d p', gridArr1Done (g' d p') = gridArr1Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = pid
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg, gridArr1Done, ghostRank]
          have h8 : 8 ≤ pcPhaseRank nextPC := by omega
          simp only [h8, decide_true]; rfl
        · simp [g', updateGhost, h]
      have hWbAll : ∀ d p', wbCount P d p' (g' d p') = wbCount P d p' (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = pid
        · rcases h with ⟨hd, hp'⟩; subst d; subst p'
          simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterWbTask]; split_ifs with h1 h2
          · simp only [wbCount, ghostRank, pcPhaseRank]; rfl
          · simp only [wbCount, ghostRank, pcPhaseRank]; split_ifs <;> omega
          · simp only [wbCount, ghostRank, pcPhaseRank]; split_ifs <;> omega
        · simp [g', updateGhost, h]
      have hCRAll : ∀ s, compRelCount W (g' s 0) = compRelCount W (g s 0) := fun s => by
        by_cases h : s = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterWbTask]; split_ifs with h1 h2
          · simp [compRelCount, ghostRank, pcPhaseRank]
          · simp [compRelCount, ghostRank, pcPhaseRank]
          · simp at h2
        · simp [g', updateGhost, h]
      have hCWAll : ∀ d, compWaitCount W (g' d 0) = compWaitCount W (g d 0) := fun d => by
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · rcases h with ⟨rfl, h0⟩; subst h0; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC, afterWbTask]; split_ifs with h1 h2
          · simp [compWaitCount, ghostRank, pcPhaseRank]
          · simp [compWaitCount, ghostRank, pcPhaseRank]
          · simp at h2
        · simp [g', updateGhost, h]
      refine ⟨g', {
        pending_empty := rfl
        no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
        pc_cta := fun r' pid' => by
          by_cases h : r' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor, nextPC]
          · have hne : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
            simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
        pc_other := fun b hnone => by
          have hne : b ≠ cta r pid := by intro heq; subst heq; simp at hnone
          simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
        valid_ghost := fun r' pid' => by
          by_cases h : r' = r ∧ pid' = pid
          · rcases h with ⟨rfl, rfl⟩; simp [g', ValidGhost, hValidNext]
          · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
        cta1_ge4 := fun r' => by
          by_cases h : r' = r ∧ (1 : Fin 2) = pid
          · rcases h with ⟨rfl, h1⟩; subst h1; simp [g', ghostRank]; omega
          · simp [g', updateGhost, h]; exact inv.cta1_ge4 r'
        frame := inv.frame
        outSplits_mem := fun s' idx hlt hi => by
          have hltOld : idx < exSplitCount P (g s' 0) := by
            by_cases h : s' = r ∧ (0 : Fin 2) = pid
            · rcases h with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi
            · simp [g', updateGhost, h] at hlt; exact hlt
          exact inv.outSplits_mem s' idx hltOld hi
        srcOff_pre_mem := fun s' idx hlt hi hnowb => by
          have hltOld : idx < exOffCount P (g s' 0) := by
            by_cases h : s' = r ∧ (0 : Fin 2) = pid
            · rcases h with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi
            · simp [g', updateGhost, h] at hlt; exact hlt
          exact inv.srcOff_pre_mem s' idx hltOld hi
            (fun d' hd' pid' t ht hk => by rw [← hWbAll]; exact hnowb d' hd' pid' t ht hk)
        localOff_mem := fun d' k hlt hk => by rw [hScAll] at hlt; exact inv.localOff_mem d' k hlt hk
        recv_mem := fun d' pid' t ht i hi hdone => by
          have hdOld : pullRowDone t i (g d' pid') := by
            by_cases h : d' = r ∧ pid' = pid
            · rcases h with ⟨rfl, rfl⟩; rw [hg]; simp [pullRowDone, ghostRank, pcPhaseRank]
            · simp [g', updateGhost, h] at hdone; exact hdone
          exact inv.recv_mem d' pid' t ht i hi hdOld
        wb_mem := fun d' pid' t hlt ht => by rw [hWbAll] at hlt; exact inv.wb_mem d' pid' t hlt ht
        metaFlag_mem := fun d' s' => by rw [hMRAll]; exact inv.metaFlag_mem d' s'
        compFlag_mem := fun d' s' => by rw [hCRAll]; exact inv.compFlag_mem d' s'
        gridBar0_mem := fun r' => by rw [hGA0All, hGA0All]; exact inv.gridBar0_mem r'
        gridBar1_mem := fun r' => by rw [hGA1All, hGA1All]; exact inv.gridBar1_mem r'
        metaRel_hist := fun s' d' hrel => by
          rw [hMRAll] at hrel
          obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s' d' hrel
          refine ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ ak m hi hne hacc => ?_⟩
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact huniq i occ ak m hgeti hne hacc
          · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; rfl
        metaFlag_unwritten := fun s' d' hnr i occ ak m hi hacc => by
          rw [hMRAll] at hnr
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact inv.metaFlag_unwritten s' d' hnr i occ ak m hgeti hacc
          · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; rfl
        metaWait_synced := fun d' s' hlt => by
          rw [hMWAll] at hlt
          obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d' s' hlt
          exact ⟨by rw [hMRAll]; exact hrel, iRel, iWait, h1, by simp; omega,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left h2]; exact hW⟩
        gridArr0_hist := fun d' harr => by
          rw [hGA0All] at harr
          obtain ⟨iA, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d' harr
          refine ⟨iA, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ k hi hacc => ?_, fun s' => ?_⟩
          · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
            · exact hbef i occ k hgeti hacc
            · simp [Occurrence.access, Event.accesses] at hacc
          · obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s'
            exact ⟨iRel, iWait, h1, h2,
              by rw [List.getElem?_append_left (by omega)]; exact hR,
              by rw [List.getElem?_append_left (by omega)]; exact hW⟩
        gridWait0_synced := fun d' pid' hw => by
          rw [hGW0All] at hw
          obtain ⟨h0, h1, iA, iW, h1', h2', hA, hG, hmw⟩ := inv.gridWait0_synced d' pid' hw
          exact ⟨by rw [hGA0All]; exact h0, by rw [hGA0All]; exact h1,
            lift_gridWait0_synced h1' h2' hA hG hmw⟩
        gridWait1_synced := fun d' pid' hw => by
          by_cases hEq : d' = r ∧ pid' = pid
          · rcases hEq with ⟨rfl, rfl⟩; exact ⟨by rw [hGA1All]; exact hArr0, by rw [hGA1All]; exact hArr1⟩
          · have hwOld : gridWait1Done (g d' pid') = Bool.true := by
              simp [g', updateGhost, hEq] at hw; exact hw
            obtain ⟨h0, h1⟩ := inv.gridWait1_synced d' pid' hwOld
            exact ⟨by rw [hGA1All]; exact h0, by rw [hGA1All]; exact h1⟩
        compWait_synced := fun d' s' hlt => by
          rw [hCWAll] at hlt; rw [hCRAll]; exact inv.compWait_synced d' s' hlt
        hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
          simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm
          exact .gridBar r 1 rfl rfl rfl (fun h => by cases h))
      }, totalBudget_updateGhost_lt P g r pid _ (by
        rw [hg]; simp only [ghostBudget]
        rw [pcRem_afterWbTask P r pid 0 (Nat.zero_le _)]; simp only [pcRem, Nat.sub_zero]; omega)⟩
  | wbLoad tIdx =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    have ht : tIdx < (P.tasks r pid).length := hv
    have hkMem := getD_mem_tasks ht
    have hkLt : (P.tasks r pid).getD tIdx 0 < P.nsplits := mem_tasks_lt hkMem
    have hgw0 : gridWait0Done (g r pid) = Bool.true := by rw [hg]; simp [gridWait0Done, ghostRank, pcPhaseRank]
    obtain ⟨hArr0, _, iArr0, iW0, hAW, hW0Lt, hA, hG, _⟩ := inv.gridWait0_synced r pid hgw0
    have hcell := inv.localOff_ready hArr0 hkLt
    rw [inv.pending_empty]; dsimp only; rw [hcell]
    simpa using
      mkPlainLoadFire inv hg
        (nextPC := .wbStore tIdx (.of .nat (P.localOff r.val ((P.tasks r pid).getD tIdx 0))))
        ⟨ht, rfl⟩ (fun _ => by simp [pcPhaseRank])
        rfl rfl rfl rfl rfl rfl rfl rfl rfl (fun _ _ _ _ h => h) rfl rfl rfl
        (by simp [pcRem]; omega)
        (.pullLocalRead r pid _ hkMem rfl rfl rfl rfl iArr0 iW0 hAW hW0Lt
          (by rw [List.getElem?_append_left (by omega)]; exact hA)
          (by rw [List.getElem?_append_left hW0Lt]; exact hG))
  | wbStore tIdx val =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    obtain ⟨ht, hval⟩ := hv
    have hkMem := getD_mem_tasks ht
    have hkLt : (P.tasks r pid).getD tIdx 0 < P.nsplits := mem_tasks_lt hkMem
    have hgw0 : gridWait0Done (g r pid) = Bool.true := by rw [hg]; simp [gridWait0Done, ghostRank, pcPhaseRank]
    obtain ⟨_, _, iArr0, iW0, hAW, hW0Lt, hA, hG, hmw⟩ := inv.gridWait0_synced r pid hgw0
    have htpLt : P.route.taskPeer ((P.tasks r pid).getD tIdx 0) < W := (P.route.task_decode hkLt).1
    let sPeer : Fin W := ⟨P.route.taskPeer ((P.tasks r pid).getD tIdx 0), htpLt⟩
    obtain ⟨iRel, iWait, hRW, hWA, hR, hW⟩ := hmw sPeer
    let nextPC := afterWbTask P r pid (tIdx + 1)
    have hValidNext : ValidPC P init r pid nextPC := by
      dsimp only [nextPC, afterWbTask]; split_ifs with h1 h2
      · exact h1
      · exact ⟨h2, Nat.zero_lt_of_lt r.isLt⟩
      · trivial
    have hRankGe9 : 9 ≤ pcPhaseRank nextPC := by
      dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [pcPhaseRank]
    have hMR : metaRelCount W (some (nextPC, Bool.false)) = metaRelCount W (some (.wbStore tIdx val, Bool.true)) := by
      dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
    have hMW : metaWaitCount W (some (nextPC, Bool.false)) = metaWaitCount W (some (.wbStore tIdx val, Bool.true)) := by
      dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
    have hGA0 : gridArr0Done (some (nextPC, Bool.false)) = gridArr0Done (some (.wbStore tIdx val, Bool.true)) := by
      dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
    have hGW0 : gridWait0Done (some (nextPC, Bool.false)) = gridWait0Done (some (.wbStore tIdx val, Bool.true)) := by
      dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [gridWait0Done, ghostRank, pcPhaseRank]
    have hGA1 : gridArr1Done (some (nextPC, Bool.false)) = gridArr1Done (some (.wbStore tIdx val, Bool.true)) := by
      dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
    have hGW1 : gridWait1Done (some (nextPC, Bool.false)) = gridWait1Done (some (.wbStore tIdx val, Bool.true)) := by
      dsimp only [nextPC, afterWbTask]; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
    have hCR : pid = 0 → compRelCount W (some (nextPC, Bool.false)) = compRelCount W (some (.wbStore tIdx val, Bool.true)) := by
      intro hp0; subst hp0
      dsimp only [nextPC, afterWbTask]; split_ifs with h1 h2
      · simp [compRelCount, ghostRank, pcPhaseRank]
      · simp [compRelCount, ghostRank, pcPhaseRank]
      · simp at h2
    have hCW : pid = 0 → compWaitCount W (some (nextPC, Bool.false)) = compWaitCount W (some (.wbStore tIdx val, Bool.true)) := by
      intro hp0; subst hp0
      dsimp only [nextPC, afterWbTask]; split_ifs with h1 h2
      · simp [compWaitCount, ghostRank, pcPhaseRank]
      · simp [compWaitCount, ghostRank, pcPhaseRank]
      · simp at h2
    have hWbNext : wbCount P r pid (some (nextPC, Bool.false)) = tIdx + 1 := by
      dsimp only [nextPC, afterWbTask]; split_ifs with h1 h2
      · rfl
      · simp [wbCount, ghostRank, pcPhaseRank]; omega
      · simp [wbCount, ghostRank, pcPhaseRank]; omega
    let k0 := (P.tasks r pid).getD tIdx 0
    have hTch : TSTouched P (srcOffCell r.val k0) := Or.inl ⟨r, k0, hkLt, Or.inr (Or.inl rfl)⟩
    simpa [inv.pending_empty] using
      mkPlainStoreFire (w := w) inv hg (nextPC := nextPC) hValidNext hTch
        (fun _ _ => addr_ne_of_region (by simp [srcOffCell, metaFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [srcOffCell, compFlagCell]))
        (fun _ _ => addr_ne_of_region (by simp [srcOffCell, gridBarCell]))
        hMR hMW hGA0 hGW0 hGA1 hGW1 hCR hCW (fun _ => by omega)
        (fun s' idx' hlt' hi' => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [outSplitsCell, srcOffCell]))]
          have hltOld : idx' < exSplitCount P (g s' 0) := by
            by_cases h' : s' = r ∧ (0 : Fin 2) = pid
            · rcases h' with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi'
            · simp [updateGhost, h'] at hlt'; exact hlt'
          exact inv.outSplits_mem s' idx' hltOld hi')
        (fun s' idx' hlt' hi' hnowb => by
          have hneCell : srcOffCell (P.route.exPeer s'.val idx') (P.route.exDst s'.val idx') ≠ srcOffCell r.val k0 := by
            intro h
            obtain ⟨hp, hd⟩ := srcOffCell_inj h
            have hle := hnowb r hp.symm pid tIdx ht hd.symm
            simp only [updateGhost_self, hWbNext] at hle; omega
          rw [w.read_other _ _ _ _ hneCell]
          have hltOld : idx' < exOffCount P (g s' 0) := by
            by_cases h' : s' = r ∧ (0 : Fin 2) = pid
            · rcases h' with ⟨rfl, h0⟩; subst h0; rw [hg]; exact hi'
            · simp [updateGhost, h'] at hlt'; exact hlt'
          exact inv.srcOff_pre_mem s' idx' hltOld hi' (fun d' hd' pid' t' ht' hk' => by
            have hle' := hnowb d' hd' pid' t' ht' hk'
            by_cases h' : d' = r ∧ pid' = pid
            · rcases h' with ⟨rfl, rfl⟩
              simp only [updateGhost_self, hWbNext] at hle'; rw [hg]; simp only [wbCount]; omega
            · simp [updateGhost, h'] at hle'; exact hle'))
        (fun d' k' hlt' hk' => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [localOffCell, srcOffCell]))]
          have hltOld : k' < scanCount P (g d' 0) := by
            by_cases h' : d' = r ∧ (0 : Fin 2) = pid
            · rcases h' with ⟨rfl, h0⟩; subst h0; rw [hg]; simp [scanCount, ghostRank, pcPhaseRank, hk']
            · simp [updateGhost, h'] at hlt'; exact hlt'
          exact inv.localOff_mem d' k' hltOld hk')
        (fun d' pid' t' ht' i hi hdone => by
          rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [recvCell, srcOffCell]))]
          have hdOld : pullRowDone t' i (g d' pid') := by
            by_cases h' : d' = r ∧ pid' = pid
            · rcases h' with ⟨rfl, rfl⟩; rw [hg]; simp [pullRowDone, ghostRank, pcPhaseRank]
            · simp [updateGhost, h'] at hdone; exact hdone
          exact inv.recv_mem d' pid' t' ht' i hi hdOld)
        (fun d' pid' t' hlt' ht' => by
          dsimp only
          by_cases hEq : d' = r ∧ pid' = pid ∧ t' = tIdx
          · rcases hEq with ⟨rfl, rfl, rfl⟩; rw [w.read_same, hval]
          · have hneCell : srcOffCell d'.val ((P.tasks d' pid').getD t' 0) ≠ srcOffCell r.val k0 := fun h => by
              obtain ⟨hd, hkEq⟩ := srcOffCell_inj h
              have hdEq : d' = r := Fin.ext hd; subst d'
              have hk'Mem := getD_mem_tasks ht'
              have hkEq' : (P.tasks r pid').getD t' 0 = (P.tasks r pid).getD tIdx 0 := hkEq
              have hpidEq : pid' = pid := tasks_ne (hkEq' ▸ hk'Mem) hkMem
              subst pid'
              exact hEq ⟨rfl, rfl, getD_tasks_inj ht' ht hkEq'⟩
            rw [w.read_other _ _ _ _ hneCell]
            have hltOld : t' < wbCount P d' pid' (g d' pid') := by
              by_cases h' : d' = r ∧ pid' = pid
              · rcases h' with ⟨rfl, rfl⟩
                simp only [updateGhost_self, hWbNext] at hlt'
                have hneT : t' ≠ tIdx := fun heq => hEq ⟨rfl, rfl, heq⟩
                rw [hg]; simp only [wbCount]; omega
              · simp [updateGhost, h'] at hlt'; exact hlt'
            exact inv.wb_mem d' pid' t' hltOld ht')
        (fun _ _ _ h => addr_ne_of_region (by simp [srcOffCell, localOffCell]) h)
        (.wbSrcWrite r sPeer pid k0 hkMem rfl rfl rfl rfl rfl iRel iWait iArr0 iW0 hRW hWA hAW hW0Lt
          (by rw [List.getElem?_append_left (by omega)]; exact hR)
          (by rw [List.getElem?_append_left (by omega)]; exact hW)
          (by rw [List.getElem?_append_left (by omega)]; exact hA)
          (by rw [List.getElem?_append_left hW0Lt]; exact hG))
        (by
          rw [pcRem_afterWbTask P r pid (tIdx + 1) (by omega)]
          simp only [pcRem]; omega)
  | compRel peer =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext; cases hfire
    simp only [inv.pending_empty, tsLaunch, tsLaunchCfg]
    obtain ⟨hpid0, hpeer⟩ := hv
    have hpidEq : pid = 0 := Fin.ext hpid0; subst hpidEq
    let dPeer : Fin W := ⟨peer, hpeer⟩
    let nextPC : TSPC := if peer + 1 < W then .compRel (peer + 1) else .compWait 0
    let g' := updateGhost g r 0 (some (nextPC, Bool.false))
    have hCRNext : compRelCount W (some (nextPC, Bool.false)) = peer + 1 := by
      dsimp only [nextPC]; split_ifs with hlt
      · rfl
      · simp [compRelCount, ghostRank, pcPhaseRank]; omega
    have hCWNext : compWaitCount W (some (nextPC, Bool.false)) = 0 := by
      dsimp only [nextPC]; split_ifs <;> simp [compWaitCount, ghostRank, pcPhaseRank]
    have hMRAll : ∀ s, metaRelCount W (g' s 0) = metaRelCount W (g s 0) := fun s => by
      by_cases hs : s = r
      · subst hs; simp only [g', updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, hs]
    have hMWAll : ∀ d, metaWaitCount W (g' d 0) = metaWaitCount W (g d 0) := fun d => by
      by_cases hd : d = r
      · subst hd; simp only [g', updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, hd]
    have hScAll : ∀ d, scanCount P (g' d 0) = scanCount P (g d 0) := fun d => by
      by_cases hd : d = r
      · subst hd; simp only [g', updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [scanCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, hd]
    have hGA0All : ∀ d p', gridArr0Done (g' d p') = gridArr0Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = 0
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hGW0All : ∀ d p', gridWait0Done (g' d p') = gridWait0Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = 0
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [gridWait0Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hGA1All : ∀ d p', gridArr1Done (g' d p') = gridArr1Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = 0
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hGW1All : ∀ d p', gridWait1Done (g' d p') = gridWait1Done (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = 0
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hWbAll : ∀ d p', wbCount P d p' (g' d p') = wbCount P d p' (g d p') := fun d p' => by
      by_cases h : d = r ∧ p' = 0
      · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
        dsimp only [nextPC]; split_ifs <;> simp [wbCount, ghostRank, pcPhaseRank]
      · simp [g', updateGhost, h]
    have hNotDone : ∀ d' s' : Fin W, compFlagCell d'.val s'.val = compFlagCell peer r.val → d' = dPeer ∧ s' = r := by
      intro d' s' h; obtain ⟨h1, h2⟩ := compFlagCell_inj h; exact ⟨Fin.ext h1, Fin.ext h2⟩
    refine ⟨g', {
      pending_empty := rfl
      no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
      pc_cta := fun r' pid' => by
        by_cases h : r' = r ∧ pid' = 0
        · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor, nextPC]
        · have hne : cta r' pid' ≠ cta r 0 := fun heq => h (cta_inj heq)
          simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
      pc_other := fun b hnone => by
        have hne : b ≠ cta r 0 := by intro heq; subst heq; simp at hnone
        simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
      valid_ghost := fun r' pid' => by
        by_cases h : r' = r ∧ pid' = 0
        · rcases h with ⟨rfl, rfl⟩
          simp only [g', updateGhost_self, ValidGhost]
          dsimp only [nextPC]; split_ifs with hlt
          · exact ⟨rfl, hlt⟩
          · exact ⟨rfl, hWpos⟩
        · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
      cta1_ge4 := fun r' => by
        simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]; exact inv.cta1_ge4 r'
      frame := fun q hnt => by
        have hne : q ≠ compFlagCell peer r.val := fun heq =>
          hnt (Or.inr (Or.inr (Or.inl ⟨dPeer, r, Or.inr heq⟩)))
        rw [w.read_other _ _ _ _ hne]; exact inv.frame q hnt
      outSplits_mem := fun s' idx hlt hi => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [outSplitsCell, compFlagCell]))]
        have hltOld : idx < exSplitCount P (g s' 0) := by
          by_cases hs : s' = r
          · subst hs; rw [hg]; exact hi
          · simp only [g', updateGhost_ne g (Or.inl hs)] at hlt; exact hlt
        exact inv.outSplits_mem s' idx hltOld hi
      srcOff_pre_mem := fun s' idx hlt hi hnowb => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, compFlagCell]))]
        have hltOld : idx < exOffCount P (g s' 0) := by
          by_cases hs : s' = r
          · subst hs; rw [hg]; exact hi
          · simp only [g', updateGhost_ne g (Or.inl hs)] at hlt; exact hlt
        exact inv.srcOff_pre_mem s' idx hltOld hi
          (fun d' hd' pid' t ht hk => by rw [← hWbAll]; exact hnowb d' hd' pid' t ht hk)
      localOff_mem := fun d' k hlt hk => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [localOffCell, compFlagCell]))]
        rw [hScAll] at hlt; exact inv.localOff_mem d' k hlt hk
      recv_mem := fun d' pid' t ht i hi hdone => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [recvCell, compFlagCell]))]
        have hdOld : pullRowDone t i (g d' pid') := by
          by_cases h : d' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; rw [hg]; simp [pullRowDone, ghostRank, pcPhaseRank]
          · simp [g', updateGhost, h] at hdone; exact hdone
        exact inv.recv_mem d' pid' t ht i hi hdOld
      wb_mem := fun d' pid' t hlt ht => by
        dsimp only
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [srcOffCell, compFlagCell]))]
        rw [hWbAll] at hlt; exact inv.wb_mem d' pid' t hlt ht
      metaFlag_mem := fun d' s' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [metaFlagCell, compFlagCell])), hMRAll]
        exact inv.metaFlag_mem d' s'
      compFlag_mem := fun d' s' => by
        by_cases hEq : d' = dPeer ∧ s' = r
        · rcases hEq with ⟨rfl, rfl⟩; rw [w.read_same]; simp [g', hCRNext, dPeer]
        · have hne : compFlagCell d'.val s'.val ≠ compFlagCell peer r.val := fun h => hEq (hNotDone d' s' h)
          rw [w.read_other _ _ _ _ hne]
          by_cases hs : s' = r
          · subst s'; simp only [g', updateGhost_self, hCRNext]
            have hneD : d'.val ≠ peer := fun heq => hEq ⟨Fin.ext heq, rfl⟩
            have hm := inv.compFlag_mem d' r; rw [hg] at hm; simp only [compRelCount] at hm
            have hiff : d'.val < peer + 1 ↔ d'.val < peer := by omega
            simp only [hiff]; exact hm
          · simp only [g', updateGhost_ne g (Or.inl hs)]; exact inv.compFlag_mem d' s'
      gridBar0_mem := fun r' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [gridBarCell, compFlagCell])), hGA0All, hGA0All]
        exact inv.gridBar0_mem r'
      gridBar1_mem := fun r' => by
        rw [w.read_other _ _ _ _ (addr_ne_of_region (by simp [gridBarCell, compFlagCell])), hGA1All, hGA1All]
        exact inv.gridBar1_mem r'
      metaRel_hist := fun s' d' hrel => by
        rw [hMRAll] at hrel
        obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s' d' hrel
        refine ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
          fun i occ ak m hi hne hacc => ?_⟩
        rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
        · exact huniq i occ ak m hgeti hne hacc
        · simp [Occurrence.access, Event.accesses] at hacc
          exact (addr_ne_of_region (by simp [metaFlagCell, compFlagCell]) hacc.2.1.symm).elim
      metaFlag_unwritten := fun s' d' hnr i occ ak m hi hacc => by
        rw [hMRAll] at hnr
        rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
        · exact inv.metaFlag_unwritten s' d' hnr i occ ak m hgeti hacc
        · simp [Occurrence.access, Event.accesses] at hacc
          exact (addr_ne_of_region (by simp [metaFlagCell, compFlagCell]) hacc.2.1.symm).elim
      metaWait_synced := fun d' s' hlt => by
        rw [hMWAll] at hlt
        obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d' s' hlt
        exact ⟨by rw [hMRAll]; exact hrel, iRel, iWait, h1, by simp; omega,
          by rw [List.getElem?_append_left (by omega)]; exact hR,
          by rw [List.getElem?_append_left h2]; exact hW⟩
      gridArr0_hist := fun d' harr => by
        rw [hGA0All] at harr
        obtain ⟨iArr0, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d' harr
        refine ⟨iArr0, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
          fun i occ k hi hacc => ?_, fun s' => ?_⟩
        · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact hbef i occ k hgeti hacc
          · simp [Occurrence.access, Event.accesses] at hacc
        · obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s'
          exact ⟨iRel, iWait, h1, h2,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left (by omega)]; exact hW⟩
      gridWait0_synced := fun d' pid' hw => by
        rw [hGW0All] at hw
        obtain ⟨h0, h1, iArr0, iW0, hlt1, hlt2, hA, hG, hmw⟩ := inv.gridWait0_synced d' pid' hw
        exact ⟨by rw [hGA0All]; exact h0, by rw [hGA0All]; exact h1,
          lift_gridWait0_synced hlt1 hlt2 hA hG hmw⟩
      gridWait1_synced := fun d' pid' hw => by
        rw [hGW1All] at hw; rw [hGA1All, hGA1All]; exact inv.gridWait1_synced d' pid' hw
      compWait_synced := fun d' s' hlt => by
        have hltOld : s'.val < compWaitCount W (g d' 0) := by
          by_cases hd : d' = r
          · subst hd; simp [g', hCWNext] at hlt
          · simp only [g', updateGhost_ne g (Or.inl hd)] at hlt; exact hlt
        have hcr := inv.compWait_synced d' s' hltOld
        by_cases hs : s' = r
        · subst hs; rw [hg] at hcr; simp only [compRelCount] at hcr; simp only [g', updateGhost_self, hCRNext]; omega
        · simp only [g', updateGhost_ne g (Or.inl hs)]; exact hcr
      hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
        simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm
        exact .compFlag dPeer r rfl rfl)
    }, totalBudget_updateGhost_lt P g r 0 _ (by
      rw [hg]; simp only [ghostBudget]; dsimp only [nextPC]; split_ifs with hlt
      · simp only [pcRem]; omega
      · have h0 : W - peer = 1 := by omega
        simp only [pcRem, h0]; omega)⟩
  | compWait peer =>
    simp only [tsStepNext, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, rfl⟩ := hnext
    cases hfire with
    | wait _ _ _ _ _ old hread henab =>
      simp only [inv.pending_empty]
      obtain ⟨hpid0, hpeer⟩ := hv
      have hpidEq : pid = 0 := Fin.ext hpid0; subst hpidEq
      let sPeer : Fin W := ⟨peer, hpeer⟩
      simp only [Cmp.holds] at henab; subst henab
      have hcell : c.mem.cell (compFlagCell r.val peer) = .of .nat 1 := by
        simp only [Machine.count?] at hread; exact eq_of_readAs_nat hread
      have hrelS : r.val < compRelCount W (g sPeer 0) := inv_compFlag_mem_eq inv hcell
      let nextPC : TSPC := if peer + 1 < W then .compWait (peer + 1) else .done
      let g' := updateGhost g r 0 (some (nextPC, Bool.false))
      have hCWNext : compWaitCount W (some (nextPC, Bool.false)) = peer + 1 := by
        dsimp only [nextPC]; split_ifs with hlt
        · rfl
        · simp [compWaitCount, ghostRank, pcPhaseRank]; omega
      have hMRAll : ∀ s, metaRelCount W (g' s 0) = metaRelCount W (g s 0) := fun s => by
        by_cases hs : s = r
        · subst hs; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC]; split_ifs <;> simp [metaRelCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, hs]
      have hMWAll : ∀ d, metaWaitCount W (g' d 0) = metaWaitCount W (g d 0) := fun d => by
        by_cases hd : d = r
        · subst hd; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC]; split_ifs <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, hd]
      have hScAll : ∀ d, scanCount P (g' d 0) = scanCount P (g d 0) := fun d => by
        by_cases hd : d = r
        · subst hd; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC]; split_ifs <;> simp [scanCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, hd]
      have hGA0All : ∀ d p', gridArr0Done (g' d p') = gridArr0Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = 0
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC]; split_ifs <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hGW0All : ∀ d p', gridWait0Done (g' d p') = gridWait0Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = 0
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC]; split_ifs <;> simp [gridWait0Done, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hGA1All : ∀ d p', gridArr1Done (g' d p') = gridArr1Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = 0
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC]; split_ifs <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hGW1All : ∀ d p', gridWait1Done (g' d p') = gridWait1Done (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = 0
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC]; split_ifs <;> simp [gridWait1Done, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hWbAll : ∀ d p', wbCount P d p' (g' d p') = wbCount P d p' (g d p') := fun d p' => by
        by_cases h : d = r ∧ p' = 0
        · rcases h with ⟨rfl, rfl⟩; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC]; split_ifs <;> simp [wbCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, h]
      have hCRAll : ∀ s, compRelCount W (g' s 0) = compRelCount W (g s 0) := fun s => by
        by_cases hs : s = r
        · subst hs; simp only [g', updateGhost_self, hg]
          dsimp only [nextPC]; split_ifs <;> simp [compRelCount, ghostRank, pcPhaseRank]
        · simp [g', updateGhost, hs]
      refine ⟨g', {
        pending_empty := rfl
        no_init := noInit_append_nonInit inv.no_init (fun _ h => by simp at h)
        pc_cta := fun r' pid' => by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩; simp [g', ghostCursor, nextPC]
          · have hne : cta r' pid' ≠ cta r 0 := fun heq => h (cta_inj heq)
            simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]; exact inv.pc_cta r' pid'
        pc_other := fun b hnone => by
          have hne : b ≠ cta r 0 := by intro heq; subst heq; simp at hnone
          simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
        valid_ghost := fun r' pid' => by
          by_cases h : r' = r ∧ pid' = 0
          · rcases h with ⟨rfl, rfl⟩
            simp only [g', updateGhost_self, ValidGhost]
            dsimp only [nextPC]; split_ifs with hlt
            · exact ⟨rfl, hlt⟩
            · trivial
          · simp [g', updateGhost, h]; exact inv.valid_ghost r' pid'
        cta1_ge4 := fun r' => by
          simp [g', updateGhost_ne g (Or.inr (by decide : (1 : Fin 2) ≠ 0))]; exact inv.cta1_ge4 r'
        frame := inv.frame
        outSplits_mem := fun s' idx hlt hi => by
          have hltOld : idx < exSplitCount P (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; rw [hg]; exact hi
            · simp only [g', updateGhost_ne g (Or.inl hs)] at hlt; exact hlt
          exact inv.outSplits_mem s' idx hltOld hi
        srcOff_pre_mem := fun s' idx hlt hi hnowb => by
          have hltOld : idx < exOffCount P (g s' 0) := by
            by_cases hs : s' = r
            · subst hs; rw [hg]; exact hi
            · simp only [g', updateGhost_ne g (Or.inl hs)] at hlt; exact hlt
          exact inv.srcOff_pre_mem s' idx hltOld hi
            (fun d' hd' pid' t ht hk => by rw [← hWbAll]; exact hnowb d' hd' pid' t ht hk)
        localOff_mem := fun d' k hlt hk => by rw [hScAll] at hlt; exact inv.localOff_mem d' k hlt hk
        recv_mem := fun d' pid' t ht i hi hdone => by
          have hdOld : pullRowDone t i (g d' pid') := by
            by_cases h : d' = r ∧ pid' = 0
            · rcases h with ⟨rfl, rfl⟩; rw [hg]; simp [pullRowDone, ghostRank, pcPhaseRank]
            · simp [g', updateGhost, h] at hdone; exact hdone
          exact inv.recv_mem d' pid' t ht i hi hdOld
        wb_mem := fun d' pid' t hlt ht => by rw [hWbAll] at hlt; exact inv.wb_mem d' pid' t hlt ht
        metaFlag_mem := fun d' s' => by rw [hMRAll]; exact inv.metaFlag_mem d' s'
        compFlag_mem := fun d' s' => by rw [hCRAll]; exact inv.compFlag_mem d' s'
        gridBar0_mem := fun r' => by rw [hGA0All, hGA0All]; exact inv.gridBar0_mem r'
        gridBar1_mem := fun r' => by rw [hGA1All, hGA1All]; exact inv.gridBar1_mem r'
        metaRel_hist := fun s' d' hrel => by
          rw [hMRAll] at hrel
          obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s' d' hrel
          refine ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ ak m hi hne hacc => ?_⟩
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact huniq i occ ak m hgeti hne hacc
          · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; rfl
        metaFlag_unwritten := fun s' d' hnr i occ ak m hi hacc => by
          rw [hMRAll] at hnr
          rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
          · exact inv.metaFlag_unwritten s' d' hnr i occ ak m hgeti hacc
          · simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; rfl
        metaWait_synced := fun d' s' hlt => by
          rw [hMWAll] at hlt
          obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d' s' hlt
          exact ⟨by rw [hMRAll]; exact hrel, iRel, iWait, h1, by simp; omega,
            by rw [List.getElem?_append_left (by omega)]; exact hR,
            by rw [List.getElem?_append_left h2]; exact hW⟩
        gridArr0_hist := fun d' harr => by
          rw [hGA0All] at harr
          obtain ⟨iArr0, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d' harr
          refine ⟨iArr0, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
            fun i occ k hi hacc => ?_, fun s' => ?_⟩
          · rcases getElem?_append_cases hi with ⟨_, hgeti⟩ | ⟨_, rfl⟩
            · exact hbef i occ k hgeti hacc
            · simp [Occurrence.access, Event.accesses] at hacc
          · obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s'
            exact ⟨iRel, iWait, h1, h2,
              by rw [List.getElem?_append_left (by omega)]; exact hR,
              by rw [List.getElem?_append_left (by omega)]; exact hW⟩
        gridWait0_synced := fun d' pid' hw => by
          rw [hGW0All] at hw
          obtain ⟨h0, h1, iArr0, iW0, hlt1, hlt2, hA, hG, hmw⟩ := inv.gridWait0_synced d' pid' hw
          exact ⟨by rw [hGA0All]; exact h0, by rw [hGA0All]; exact h1,
            lift_gridWait0_synced hlt1 hlt2 hA hG hmw⟩
        gridWait1_synced := fun d' pid' hw => by
          rw [hGW1All] at hw; rw [hGA1All, hGA1All]; exact inv.gridWait1_synced d' pid' hw
        compWait_synced := fun d' s' hlt => by
          by_cases hEq : d' = r ∧ s' = sPeer
          · rcases hEq with ⟨rfl, rfl⟩; rw [hCRAll]; exact hrelS
          · have hltOld : s'.val < compWaitCount W (g d' 0) := by
              by_cases hd : d' = r
              · subst hd; simp only [g', updateGhost_self, hCWNext] at hlt
                have hneS : s'.val ≠ peer := fun heq => hEq ⟨rfl, Fin.ext heq⟩
                rw [hg]; simp only [compWaitCount]; omega
              · simp only [g', updateGhost_ne g (Or.inl hd)] at hlt; exact hlt
            rw [hCRAll]; exact inv.compWait_synced d' s' hltOld
        hist_access := hist_access_append inv.hist_access (fun addr ak m hm => by
          simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm
          exact .compFlag r sPeer rfl rfl)
      }, totalBudget_updateGhost_lt P g r 0 _ (by
        rw [hg]; simp only [ghostBudget]; dsimp only [nextPC]; split_ifs with hlt
        · simp only [pcRem]; omega
        · have h0 : W - peer = 1 := by omega
          simp only [pcRem, h0]; omega)⟩

/-! ## 5. Full step preservation, run invariant, and closed-form step bound -/

/-- Every S4 step of `tsLaunch P w` preserves `InvAt` and strictly decreases `totalBudget P g`. -/
theorem InvAt.step {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {c c' : Config TSPC} {g : GhostMap W} {ch : Choice}
    (hpre : TSPre P init) (inv : InvAt P init c g)
    (st : step (tsLaunch P w) c ch c') :
    ∃ g', InvAt P init c' g' ∧ totalBudget P g' < totalBudget P g := by
  cases st with
  | segment atPC segEq _ _ hrun => exact inv.step_segment atPC segEq.symm hrun
  | fire atPC _ events => exact inv_step_fire hpre inv atPC events
  | @deliver pre post o _ _ out _ _ _ _ _ _ =>
    have hmem : o ∈ c.pending := by rw [out]; simp
    rw [inv.pending_empty] at hmem; cases hmem

/-- Every reachable configuration of `tsLaunch P w` carries a ghost map `g` with `InvAt` and
`sched.length + totalBudget P g ≤ totalBudget P (initGhost P)`. -/
theorem InvAt.of_run_budget {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {c f : Config TSPC} {g : GhostMap W} {sched : Schedule}
    (hpre : TSPre P init) (inv : InvAt P init c g)
    (run : Run (tsLaunch P w) c sched f) :
    ∃ gf, InvAt P init f gf ∧ sched.length + totalBudget P gf ≤ totalBudget P g := by
  induction run generalizing g with
  | nil _ => exact ⟨g, inv, by simp⟩
  | cons st _ ih =>
    obtain ⟨g1, inv1, hlt⟩ := inv.step hpre st
    obtain ⟨gf, invf, hle⟩ := ih inv1
    exact ⟨gf, invf, by simp only [List.length_cons]; omega⟩

/-- Every reachable configuration of `tsLaunch P w` satisfies `InvAt` for some ghost map `g`. -/
theorem InvAt.of_run {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {sched : Schedule} {f : Config TSPC}
    (hpre : TSPre P init) (run : Run (tsLaunch P w) ((tsLaunch P w).initial init) sched f) :
    ∃ g, InvAt P init f g := by
  obtain ⟨g, inv, _⟩ := InvAt.of_run_budget hpre (InvAt.init hpre) run
  exact ⟨g, inv⟩

/-- Every reachable configuration of `tsLaunch P w` satisfies `RunInv`. -/
theorem RunInv.of_run {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {sched : Schedule} {f : Config TSPC}
    (hpre : TSPre P init) (run : Run (tsLaunch P w) ((tsLaunch P w).initial init) sched f) :
    RunInv P init f :=
  InvAt.of_run hpre run

/-- Closed-form universal step bound: every reachable schedule of `tsLaunch P w` has length at most
`tsStepBound P`. -/
theorem ts_step_bound {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {sched : Schedule} {f : Config TSPC}
    (hpre : TSPre P init) (run : Run (tsLaunch P w) ((tsLaunch P w).initial init) sched f) :
    sched.length ≤ tsStepBound P := by
  obtain ⟨_, _, hle⟩ := InvAt.of_run_budget hpre (InvAt.init hpre) run
  exact Nat.le_trans (Nat.le_add_right _ _) hle

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof
