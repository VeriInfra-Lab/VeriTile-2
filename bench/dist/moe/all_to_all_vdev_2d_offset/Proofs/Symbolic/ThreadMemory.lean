import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.ThreadPositions
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehavesOrder
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! #1812. Preservation of input cells, strided exchanges, scan and receiver cells on all prefixes. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadHeadline
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart
attribute [local instance] Classical.propDecidable

variable {W : Nat}

open Collapsed PerThreadModel PerThreadBehaves FinalMemory
open VeriTile.Dist.Frontend.RegionHandoff
open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## 2. The per-thread final-memory invariant `PTMemInv` -/

section inv
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

/-- Index-table invariant for `perThreadComp`: each thread `thr r' t` owns its strided slice
`exWThread T P r' t.val` of `out_splits` and `source_offset`. -/
structure PTTabInv (T : Nat) (hT : W ≤ T) (P : Params W) (s : Config Nat) : Prop where
  outs : ∀ r' : Fin W, ∀ t : Fin T, ExDoneThr s r' t → ∀ d : Fin W, ∀ k < P.nsplits,
    outSplitsCell d.val k ∈ exWThread T P r' t.val →
    ReadsNat s.mem (outSplitsCell d.val k) (P.route.outSplits P.inSplits d.val k)
  srcs : ∀ r' : Fin W, ∀ t : Fin T, ExDoneThr s r' t → ∀ d : Fin W, ∀ k < P.nsplits,
    srcOffCell d.val k ∈ exWThread T P r' t.val →
    (∀ pid, k ∈ P.tasks d pid → ¬ WbDone s d pid) →
    ReadsNat s.mem (srcOffCell d.val k) (P.route.srcOff P.inOff d.val k)
  wbs : ∀ (d : Fin W) pid, WbDone s d pid → ∀ k ∈ P.tasks d pid,
    ReadsNat s.mem (srcOffCell d.val k) (P.localOff d.val k)
  locs : ∀ d : Fin W, ScDonePT T hT P s d → ∀ k < P.nsplits,
    ReadsNat s.mem (localOffCell d.val k) (P.localOff d.val k)

/-- Final-memory invariant for `perThreadComp`. -/
structure PTMemInv (T : Nat) (hT : W ≤ T) (P : Params W) (init : DistState) (s : Config Nat) : Prop where
  frame : ∀ q, ¬ WrittenCell P q → s.mem.cell q = init.cell q
  vals : ∀ o ∈ s.pending, o.values = none
  recv : ∀ (d : Fin W) pid k, k ∈ P.tasks d pid → Initiated P s d pid k →
    (∃ o ∈ s.pending, o.transfer = getT P d pid k) ∨ RowOk P init s.mem d k
  tab : PTTabInv T hT P s

theorem PTTabInv.transfer {s u : Config Nat} (ti : PTTabInv T hT P s)
    (hcell : ∀ d : Fin W, ∀ k,
      u.mem.cell (outSplitsCell d.val k) = s.mem.cell (outSplitsCell d.val k) ∧
      u.mem.cell (srcOffCell d.val k) = s.mem.cell (srcOffCell d.val k) ∧
      u.mem.cell (localOffCell d.val k) = s.mem.cell (localOffCell d.val k))
    (hex : ∀ (r' : Fin W) (t : Fin T), ExDoneThr u r' t → ExDoneThr s r' t)
    (hsc : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d)
    (hwb : ∀ (d : Fin W) pid, WbDone u d pid ↔ WbDone s d pid) : PTTabInv T hT P u where
  outs r' t he d k hk hm := readsNat_of_eq (hcell d k).1 (ti.outs r' t (hex r' t he) d k hk hm)
  srcs r' t he d k hk hm hn := readsNat_of_eq (hcell d k).2.1
    (ti.srcs r' t (hex r' t he) d k hk hm fun pid hkp hw => hn pid hkp ((hwb d pid).mpr hw))
  wbs d pid hw k hk := readsNat_of_eq (hcell d k).2.1 (ti.wbs d pid ((hwb d pid).mp hw) k hk)
  locs d hs k hk := readsNat_of_eq (hcell d k).2.2 (ti.locs d (hsc d hs) k hk)

theorem exWThread_subset_exW {r : Fin W} {t : Nat} {q : Addr} (h : q ∈ exWThread T P r t) :
    q ∈ exW P r := by
  obtain ⟨idx, hidx, -, hq⟩ := h; exact ⟨idx, hidx, hq⟩

theorem exWThread_meta {r : Fin W} {t : Nat} {q : Addr} (h : q ∈ exWThread T P r t) :
    MetaCell W q :=
  exW_meta (exWThread_subset_exW h)

/-- Helper: every `(d, k)` with `k < P.nsplits` belongs to `exWThread` of its unique sender
`(r', t)` where `r'.val = taskPeer k`. -/
theorem exWThread_owner_out (hTpos : 0 < T) {d : Fin W} {k : Nat} (hk : k < P.nsplits) :
    ∃ r' : Fin W, ∃ t : Fin T, P.route.taskPeer k = r'.val ∧
      outSplitsCell d.val k ∈ exWThread T P r' t.val := by
  let r' : Fin W := ⟨P.route.taskPeer k, (P.route.task_decode hk).1⟩
  have hmem : outSplitsCell d.val k ∈ exW P r' := (exW_out hk).mpr rfl
  rw [← exchThread_cover hTpos P r', Set.mem_iUnion] at hmem
  obtain ⟨t, hmt⟩ := hmem
  exact ⟨r', t, rfl, hmt⟩

theorem exWThread_owner_src (hTpos : 0 < T) {d : Fin W} {k : Nat} (hk : k < P.nsplits) :
    ∃ r' : Fin W, ∃ t : Fin T, P.route.taskPeer k = r'.val ∧
      srcOffCell d.val k ∈ exWThread T P r' t.val := by
  let r' : Fin W := ⟨P.route.taskPeer k, (P.route.task_decode hk).1⟩
  have hmem : srcOffCell d.val k ∈ exW P r' := (exW_src hk).mpr rfl
  rw [← exchThread_cover hTpos P r', Set.mem_iUnion] at hmem
  obtain ⟨t, hmt⟩ := hmem
  exact ⟨r', t, rfl, hmt⟩

/-- Every group firing in `perThreadComp` only writes `entW`, `extW`, or `flag` words. -/
theorem pt_fire_mem {init : DistState} {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    {a : Agent} {h : Emission} {tl : List Emission} {k} {final : Machine} {values}
    (atPC : s.pc a = some (.waiting h tl k))
    (events : FireGroup (d2Launch P (perThreadComp T hT P) reach w) a s.toMachine (h :: tl) final values)
    {q : Addr} (hq : (∀ r : Fin W, q ≠ entW r) ∧ (∀ r : Fin W, q ≠ extW r) ∧ (∀ d e : Fin W, q ≠ flag d e)) :
    final.mem.cell q = s.mem.cell q := by
  rcases pt_group_cases run atPC with
    (⟨r, rfl, rfl, rfl⟩ |
     ⟨r, rnd, -, rfl, rfl, rfl⟩ |
     ⟨r, t, rnd, -, rfl, rfl, rfl⟩ |
     ⟨r, t, rfl, rfl, rfl⟩) |
    (⟨r, t, rfl, rfl, rfl⟩ |
     ⟨r, t, rfl, rfl, rfl⟩ |
     hno)
  · obtain ⟨old, -, hmem, -⟩ := fireGroup_addWord events
    rw [hmem]; exact w.read_other _ _ _ _ (hq.1 r)
  · obtain ⟨-, -, -, hmem, -⟩ := fireGroup_waitWord events; rw [hmem]
  · obtain ⟨-, -, -, hmem, -⟩ := fireGroup_waitWord events; rw [hmem]
  · obtain ⟨old, -, hmem, -⟩ := fireGroup_addWord events
    rw [hmem]; exact w.read_other _ _ _ _ (hq.2.1 r)
  · obtain ⟨-, hmem, -⟩ := fireGroup_cas events
    rw [hmem]; exact w.read_other _ _ _ _ (hq.2.2 t r)
  · obtain ⟨-, hmem, -⟩ := fireGroup_cas events
    rw [hmem]; exact w.read_other _ _ _ _ (hq.2.2 r t)
  · obtain ⟨hmem, -⟩ := fireGroup_noPad events hno; rw [hmem]

/-! ### Segment steps -/

theorem pt_memInv_seg {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (mi : PTMemInv T hT P init s) {a : Agent} {pc : Nat} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((d2Launch P (perThreadComp T hT P) reach w).program a).segment pc)
    (success : seg.run s.mem = some mem) :
    PTMemInv T hT P init { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a
        (((d2Launch P (perThreadComp T hT P) reach w).program a).next pc s.mem).cursor } := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hc := inv.cursor a; rw [atPC] at hc
  obtain ⟨pl, hpl, hle, hpe0⟩ := hc
  set u : Config Nat := { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a
        (((d2Launch P (perThreadComp T hT P) reach w).program a).next pc s.mem).cursor } with hu
  have hpe : ∀ b, progEmits u.history b = progEmits s.history b := fun b => by simp [hu, progEmits]
  have hpend : u.pending = s.pending := rfl
  have recv_of : (∀ d : Fin W, ∀ k i, u.mem.cell (recvCell d.val (P.localOff d.val k + i)) =
      s.mem.cell (recvCell d.val (P.localOff d.val k + i))) →
      ∀ (d : Fin W) pid' k, k ∈ P.tasks d pid' → Initiated P u d pid' k →
        (∃ o ∈ u.pending, o.transfer = getT P d pid' k) ∨ RowOk P init u.mem d k := by
    intro hrc d pid' k hk hi
    rcases mi.recv d pid' k hk (by simpa [Initiated, hpe] using hi) with h | h
    · exact .inl h
    · exact .inr fun i hi => (hrc d k i).trans (h i hi)
  cases ha : ctaOf W a with
  | none =>
    cases hth : thrOf W T a with
    | none => rw [plan_other ha hth] at hpl; cases hpl
    | some rt =>
      obtain ⟨r, t⟩ := rt
      obtain rfl := thrOf_eq_some hth
      rw [plan_thr r t.isLt] at hpl; cases hpl
      dsimp only [threadPlan] at hle hpe0
      rw [pt_seg_thr r t.isLt] at code; subst code
      have hcta_pc : ∀ (r' : Fin W) pid', u.pc (cta r' pid') = s.pc (cta r' pid') := fun r' pid' => by
        simp only [hu]; exact Function.update_of_ne (Ne.symm (thr_ne_cta r r' pid' t.val)) _ _
      have hcta_pos : ∀ (r' : Fin W) pid', pos P (perThreadComp T hT P) u r' pid' =
          pos P (perThreadComp T hT P) s r' pid' :=
        fun r' pid' => pos_frame (hcta_pc r' pid') (hpe _)
      have hwb : ∀ (r' : Fin W) pid', WbDone u r' pid' ↔ WbDone s r' pid' := fun r' pid' => by
        unfold WbDone; rw [hcta_pc]
      have hsc : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d := fun d h => by
        unfold ScDonePT at h ⊢; rwa [hcta_pos] at h
      have hoth_thr : ∀ (r' : Fin W) (t' : Fin T), ¬ (r' = r ∧ t' = t) →
          u.pc (thr r' t'.val) = s.pc (thr r' t'.val) := by
        intro r' t' hne
        exact Function.update_of_ne (fun h => hne (by obtain ⟨h1, h2⟩ := thr_inj.mp h; exact ⟨h1, Fin.ext h2⟩)) _ _
      have hoth_tpos : ∀ (r' : Fin W) (t' : Fin T), ¬ (r' = r ∧ t' = t) →
          thrPos u r' t'.val = thrPos s r' t'.val :=
        fun r' t' hne => thrPos_frame (hoth_thr r' t' hne) (hpe _)
      have htpos_s : thrPos s r t.val = 2 * (flat ((threadSteps T P r t.val).take pc)).length := by
        unfold thrPos; rw [atPC]; dsimp only; rw [hpe0]
      have hcur_lt : pc < (threadSteps T P r t.val).length →
          thrPos u r t.val = 2 * (flat ((threadSteps T P r t.val).take pc)).length + 1 := by
        intro hlt
        obtain ⟨st, hst⟩ : ∃ st, (threadSteps T P r t.val)[pc]? = some st := ⟨_, List.getElem?_eq_getElem hlt⟩
        have hpcu : u.pc (thr r t.val) = some (.waiting st.head st.tail (fun _ => pc + 1)) := by
          simp only [hu, Function.update_self, pt_cursor_thr r t.isLt, hst]
        unfold thrPos; rw [hpcu]; dsimp only; rw [hpe, hpe0]
      rcases pt_thr_seg_kinds r t.val hle with ⟨hlt, hne, hrun⟩ | ⟨hlt, heq_em, hsg⟩ | ⟨heq_len, hrun⟩
      · -- idle thread segment (not at `exchThreadSeg`)
        rw [hrun, Option.some.injEq] at success
        have hmem : u.mem = s.mem := success.symm
        have htpos_u := hcur_lt hlt
        refine ⟨fun q hq => by rw [hmem]; exact mi.frame q hq, by rw [hpend]; exact mi.vals,
          recv_of (fun d k i => by rw [hmem]), ?_⟩
        refine mi.tab.transfer (fun d k => ⟨by rw [hmem], by rw [hmem], by rw [hmem]⟩)
          (fun r' t' he => ?_) hsc hwb
        by_cases hrt : r' = r ∧ t' = t
        · obtain ⟨rfl, rfl⟩ := hrt; unfold ExDoneThr at he ⊢; omega
        · unfold ExDoneThr at he ⊢; rwa [hoth_tpos r' t' hrt] at he
      · -- `exchThreadSeg T P r t.val`
        rw [hsg] at success
        simp only [exchThreadSeg, copySegThread, Option.some.injEq] at success
        have hvis : ∀ q ∈ exWThread T P r t.val, ViewName.Visible (thr r t.val) q := fun q hq => by
          obtain ⟨idx, -, -, hq | hq⟩ := hq <;> exact hq ▸ ViewName.visible_global _ _ _ _
        have hcell : ∀ q, u.mem.cell q =
            if q ∈ exWThread T P r t.val then s.mem.cell (exSrc P r q) else s.mem.cell q := by
          intro q; show mem.cell q = _; rw [← success]; exact copySegThread_cell _ _ _ _ _ q hvis
        have hnowb : ∀ (d : Fin W) pid', WbDone s d pid' → False := by
          intro d pid' hw
          have h7 := arrived_of_none_pt run hw
          have hko := k11_order_perThread hpre run (d := d) (by omega) r t
          rw [hpe0, heq_em] at hko; omega
        have hfr := mi.frame
        have hin := in_reads hpre hfr
        refine ⟨fun q hq => ?_, by rw [hpend]; exact mi.vals, recv_of (fun d k i => ?_), ?_⟩
        · rw [hcell, if_neg (fun h => hq (metaCell_written (exWThread_meta h)))]; exact hfr q hq
        · rw [hcell, if_neg]
          rintro ⟨idx, -, -, h | h⟩ <;> simp [recvCell, outSplitsCell, srcOffCell] at h
        · refine ⟨fun r' t' he d k hk hmem => ?_, fun r' t' he d k hk hmem hn => ?_,
            fun d pid' hw => (hnowb d pid' ((hwb d pid').mp hw)).elim, fun d hs k hk => ?_⟩
          · by_cases hrt : r' = r ∧ t' = t
            · obtain ⟨rfl, rfl⟩ := hrt
              have hp : P.route.taskPeer k = r'.val := (exW_out hk).mp (exWThread_subset_exW hmem)
              rw [ReadsNat, hcell, if_pos hmem, exSrc_out]
              have := (hin r' (P.route.sendIdx d.val (P.route.taskExpert k))).1
              unfold ReadsNat at this; rw [← hp] at this ⊢; exact this
            · have hex : ExDoneThr s r' t' := by
                unfold ExDoneThr at he ⊢; rwa [← hoth_tpos r' t' hrt]
              rw [ReadsNat, hcell, if_neg]
              · exact mi.tab.outs r' t' hex d k hk hmem
              · intro hmem2
                obtain ⟨hr, ht⟩ := exchThread_unique_writer hmem hmem2
                exact hrt ⟨hr, Fin.ext ht⟩
          · by_cases hrt : r' = r ∧ t' = t
            · obtain ⟨rfl, rfl⟩ := hrt
              have hp : P.route.taskPeer k = r'.val := (exW_src hk).mp (exWThread_subset_exW hmem)
              rw [ReadsNat, hcell, if_pos hmem, exSrc_src]
              have := (hin r' (P.route.sendIdx d.val (P.route.taskExpert k))).2
              unfold ReadsNat at this; rw [← hp] at this ⊢; exact this
            · have hex : ExDoneThr s r' t' := by
                unfold ExDoneThr at he ⊢; rwa [← hoth_tpos r' t' hrt]
              rw [ReadsNat, hcell, if_neg]
              · exact mi.tab.srcs r' t' hex d k hk hmem fun pid' hkp hw => hn pid' hkp ((hwb d pid').mpr hw)
              · intro hmem2
                obtain ⟨hr, ht⟩ := exchThread_unique_writer hmem hmem2
                exact hrt ⟨hr, Fin.ext ht⟩
          · rw [ReadsNat, hcell, if_neg]
            · exact mi.tab.locs d (hsc d hs) k hk
            · rintro ⟨idx, -, -, h | h⟩ <;> simp [localOffCell, outSplitsCell, srcOffCell] at h
      · -- final idle segment of `thr r t.val` (`pc = len`, thread has already exited Region 2!)
        rw [hrun, Option.some.injEq] at success
        have hmem : u.mem = s.mem := success.symm
        have hex_already : ExDoneThr s r t := by
          unfold ExDoneThr; rw [htpos_s, heq_len, List.take_length, flat_threadSteps_eq, len_thrEmList]
          by_cases ht2 : t.val < W <;> simp [ht2, exitPos]
        refine ⟨fun q hq => by rw [hmem]; exact mi.frame q hq, by rw [hpend]; exact mi.vals,
          recv_of (fun d k i => by rw [hmem]), ?_⟩
        refine mi.tab.transfer (fun d k => ⟨by rw [hmem], by rw [hmem], by rw [hmem]⟩)
          (fun r' t' he => ?_) hsc hwb
        by_cases hrt : r' = r ∧ t' = t
        · obtain ⟨rfl, rfl⟩ := hrt; exact hex_already
        · unfold ExDoneThr at he ⊢; rwa [hoth_tpos r' t' hrt] at he
  | some rp =>
    obtain ⟨r, pid⟩ := rp
    obtain rfl := ctaOf_eq_some ha
    rw [plan_cta] at hpl; cases hpl
    dsimp only at hle hpe0
    change pc ≤ (ctaSteps P (perThreadComp T hT P) r pid).length at hle
    change progEmits s.history (cta r pid) = flat ((ctaSteps P (perThreadComp T hT P) r pid).take pc) at hpe0
    rw [pt_seg_cta] at code; subst code
    have hthr_pc : ∀ (r' : Fin W) t', u.pc (thr r' t') = s.pc (thr r' t') := fun r' t' => by
      simp only [hu]; exact Function.update_of_ne (thr_ne_cta r' r pid t') _ _
    have hex_keep : ∀ (r' : Fin W) (t' : Fin T), ExDoneThr u r' t' → ExDoneThr s r' t' := fun r' t' h => by
      unfold ExDoneThr at h ⊢; rwa [thrPos_frame (hthr_pc r' t'.val) (hpe _)] at h
    have other : ∀ (r' : Fin W) pid', ¬ (r' = r ∧ pid' = pid) → u.pc (cta r' pid') = s.pc (cta r' pid') :=
      fun r' pid' hne => Function.update_of_ne (fun he => hne (ne_cta he)) _ _
    have opos : ∀ (r' : Fin W) pid', ¬ (r' = r ∧ pid' = pid) →
        pos P (perThreadComp T hT P) u r' pid' = pos P (perThreadComp T hT P) s r' pid' :=
      fun r' pid' hne => pos_frame (other r' pid' hne) (hpe _)
    have hpos_s : pos P (perThreadComp T hT P) s r pid =
        2 * (flat ((ctaSteps P (perThreadComp T hT P) r pid).take pc)).length := by
      unfold pos; rw [atPC]; dsimp only; rw [hpe0]
    have hcur_lt : pc < (ctaSteps P (perThreadComp T hT P) r pid).length →
        pos P (perThreadComp T hT P) u r pid =
          2 * (flat ((ctaSteps P (perThreadComp T hT P) r pid).take pc)).length + 1 ∧
        u.pc (cta r pid) ≠ none := by
      intro hlt
      obtain ⟨st, hst⟩ : ∃ st, (ctaSteps P (perThreadComp T hT P) r pid)[pc]? = some st :=
        ⟨_, List.getElem?_eq_getElem hlt⟩
      have hpcu : u.pc (cta r pid) = some (.waiting st.head st.tail (fun _ => pc + 1)) := by
        simp only [hu, Function.update_self, pt_cursor_cta, hst]
      refine ⟨?_, by rw [hpcu]; simp⟩
      unfold pos; rw [hpcu]; dsimp only; rw [hpe, hpe0]
    have hcur_eq : pc = (ctaSteps P (perThreadComp T hT P) r pid).length → u.pc (cta r pid) = none := by
      intro he
      simp only [hu, Function.update_self, pt_cursor_cta,
        List.getElem?_eq_none (by omega : (ctaSteps P (perThreadComp T hT P) r pid).length ≤ pc)]
    rcases pt_cta_seg_kinds r pid hle with ⟨hlt, hne, hrun⟩ | ⟨rfl, rfl, hsg⟩ | ⟨heq, hsg⟩
    · -- idle CTA segment
      rw [hrun, Option.some.injEq] at success
      have hmem : u.mem = s.mem := success.symm
      obtain ⟨hposu, hnn⟩ := hcur_lt hlt
      have hne6 : pid = 0 → (flat ((ctaSteps P (perThreadComp T hT P) r 0).take pc)).length ≠ 6 := by
        rintro rfl hv
        have h6 : pc ≠ 6 := fun h => hne ⟨rfl, h⟩
        obtain ⟨h5, -, h7⟩ := pt_cta0_ftake (T := T) (hT := hT) (P := P) r
        by_cases h1 : pc ≤ 5
        · have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) h1; omega
        · have := flat_take_mono (ctaSteps P (perThreadComp T hT P) r 0) (show 7 ≤ pc by omega); omega
      refine ⟨fun q hq => by rw [hmem]; exact mi.frame q hq, by rw [hpend]; exact mi.vals,
        recv_of (fun d k i => by rw [hmem]), ?_⟩
      refine mi.tab.transfer (fun d k => ⟨by rw [hmem], by rw [hmem], by rw [hmem]⟩)
        hex_keep (fun d hs => ?_) (fun r' pid' => ?_)
      · unfold ScDonePT at hs ⊢
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · obtain ⟨rfl, rfl⟩ := h; have := hne6 rfl; omega
        · rw [← opos d 0 h]; exact hs
      · unfold WbDone
        by_cases h : r' = r ∧ pid' = pid
        · obtain ⟨rfl, rfl⟩ := h; rw [atPC]; simp [hnn]
        · rw [other r' pid' h]
    · -- `scanSeg P r` on CTA 0
      rw [hsg] at success
      simp only [scanSeg, calcSeg, Option.some.injEq] at success
      have hvis : ∀ q ∈ scanW P r, ViewName.Visible (.cta ⟨r.val, [0]⟩) q := fun q hq => by
        obtain ⟨k, -, rfl⟩ := hq; exact ViewName.visible_global _ _ _ _
      have hcell : ∀ q, u.mem.cell q = if q ∈ scanW P r then scanVal r s.mem.cell q else s.mem.cell q := by
        intro q; show mem.cell q = _; rw [← success]; exact calcSeg_cell _ _ _ _ q hvis
      have h6 : (progEmits s.history (cta r 0)).length = 6 := by
        rw [hpe0, flat_perThread_take6]
      obtain ⟨-, hnn⟩ := hcur_lt (by have := pt_cta0_len7 (T := T) (hT := hT) (P := P) r; omega)
      have notScan : ∀ q, q.region ≠ ("local_split_offset" : RegionName) → u.mem.cell q = s.mem.cell q := by
        intro q hq; rw [hcell, if_neg]; rintro ⟨k, -, rfl⟩; exact hq rfl
      have hwb : ∀ (r' : Fin W) pid', WbDone u r' pid' ↔ WbDone s r' pid' := by
        intro r' pid'; unfold WbDone
        by_cases h : r' = r ∧ pid' = 0
        · obtain ⟨rfl, rfl⟩ := h; rw [atPC]; simp [hnn]
        · rw [other r' pid' h]
      refine ⟨fun q hq => ?_, by rw [hpend]; exact mi.vals,
        recv_of (fun d k i => notScan _ (by simp [recvCell])), ?_⟩
      · rw [hcell, if_neg]
        · exact mi.frame q hq
        · rintro ⟨k, -, rfl⟩; exact hq (metaCell_written (metaCell_loc r k))
      · refine ⟨fun r' t' he d k hk hmem => ?_, fun r' t' he d k hk hmem hn => ?_,
          fun d pid' hw k hk => ?_, fun d hs k hk => ?_⟩
        · rw [ReadsNat, notScan _ (by simp [outSplitsCell])]
          exact mi.tab.outs r' t' (hex_keep r' t' he) d k hk hmem
        · rw [ReadsNat, notScan _ (by simp [srcOffCell])]
          exact mi.tab.srcs r' t' (hex_keep r' t' he) d k hk hmem fun pid' hkp hw =>
            hn pid' hkp ((hwb d pid').mpr hw)
        · rw [ReadsNat, notScan _ (by simp [srcOffCell])]
          exact mi.tab.wbs d pid' ((hwb d pid').mp hw) k hk
        · by_cases hr : d = r
          · subst hr
            have hout : ∀ j < P.nsplits, ((s.mem.cell (outSplitsCell d.val j)).readAs .nat).getD 0 =
                P.route.outSplits P.inSplits d.val j := by
              intro j hj
              obtain ⟨r', t', -, hmem⟩ := exWThread_owner_out (T := T) (by have := d.isLt; omega) (d := d) hj
              have hko := k11_order_perThread hpre run (d := d) (by omega) r' t'
              have hex := exDoneThr_of_emits inv hko
              have := mi.tab.outs r' t' hex d j hj hmem
              unfold ReadsNat at this; rw [this]; rfl
            apply readsNat_of
            rw [hcell, if_pos ⟨k, hk, rfl⟩]
            simp only [scanVal, localOffCell, Params.localOff, Route.localOffSpec, if_pos (le_refl 1)]
            congr 1
            exact exclScan_congr fun j hj => hout j (by omega)
          · have hsc : ScDonePT T hT P s d := by
              unfold ScDonePT at hs ⊢; rw [← opos d 0 (fun h => hr h.1)]; exact hs
            rw [ReadsNat, hcell, if_neg]
            · exact mi.tab.locs d hsc k hk
            · rintro ⟨k', -, h⟩
              simp only [localOffCell, Addr.mk.injEq, Space.global.injEq] at h
              exact hr (Fin.ext h.1)
    · -- `writeback P r pid`
      rw [hsg] at success
      simp only [writeback, copySeg, Option.some.injEq] at success
      set written : Set Addr := {q | ∃ k ∈ P.tasks r pid, q = srcOffCell r.val k}
      have hvis : ∀ q ∈ written, ViewName.Visible (.cta ⟨r.val, [pid.val]⟩) q := fun q hq => by
        obtain ⟨k, -, rfl⟩ := hq; exact ViewName.visible_global _ _ _ _
      have hcell : ∀ q, u.mem.cell q =
          if q ∈ written then s.mem.cell ⟨q.space, "local_split_offset", q.offset⟩ else s.mem.cell q := by
        intro q; show mem.cell q = _; rw [← success, copySeg_cell _ _ _ _ q hvis]
        by_cases h : q ∈ written <;> simp [h]
      have hnone : u.pc (cta r pid) = none := hcur_eq heq
      have hall : progEmits s.history (cta r pid) = flat (ctaSteps P (perThreadComp T hT P) r pid) := by
        rw [hpe0, heq, List.take_length]
      obtain ⟨-, -, -, -, -, -, h7⟩ := arrived_of_wait_pt run (d := r) (pid := pid)
        (by rw [hall]; exact flat_pre_le_pt r pid)
      have hsc_s : ScDonePT T hT P s r := by unfold ScDonePT; have := pos_ge inv r 0; omega
      have notW : ∀ q, q.region ≠ ("source_offset" : RegionName) → u.mem.cell q = s.mem.cell q := by
        intro q hq; rw [hcell, if_neg]; rintro ⟨k, -, rfl⟩; exact hq rfl
      have hscs : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d := by
        intro d hs; unfold ScDonePT at hs ⊢
        by_cases h : d = r ∧ (0 : Fin 2) = pid
        · obtain ⟨rfl, rfl⟩ := h; exact hsc_s
        · rw [← opos d 0 h]; exact hs
      have hwbs : ∀ (r' : Fin W) pid', WbDone s r' pid' → WbDone u r' pid' := by
        intro r' pid' hw; unfold WbDone at hw ⊢
        by_cases h : r' = r ∧ pid' = pid
        · obtain ⟨rfl, rfl⟩ := h; rw [atPC] at hw; cases hw
        · rw [other r' pid' h]; exact hw
      have hwbu : ∀ (r' : Fin W) pid', WbDone u r' pid' → (r' = r ∧ pid' = pid) ∨ WbDone s r' pid' := by
        intro r' pid' hw
        by_cases h : r' = r ∧ pid' = pid
        · exact .inl h
        · right; unfold WbDone at hw ⊢; rw [← other r' pid' h]; exact hw
      refine ⟨fun q hq => ?_, by rw [hpend]; exact mi.vals,
        recv_of (fun d k i => notW _ (by simp [recvCell])), ?_⟩
      · rw [hcell, if_neg]
        · exact mi.frame q hq
        · rintro ⟨k, -, rfl⟩; exact hq (metaCell_written (metaCell_src r k))
      refine ⟨fun r' t' he d k hk hmem => ?_, fun r' t' he d k hk hmem hn => ?_,
        fun d pid' hw k hk => ?_, fun d hs k hk => ?_⟩
      · rw [ReadsNat, notW _ (by simp [outSplitsCell])]
        exact mi.tab.outs r' t' (hex_keep r' t' he) d k hk hmem
      · rw [ReadsNat, hcell, if_neg]
        · exact mi.tab.srcs r' t' (hex_keep r' t' he) d k hk hmem fun pid' hkp hw =>
            hn pid' hkp (hwbs d pid' hw)
        · rintro ⟨k', hk', he'⟩
          simp only [srcOffCell, Addr.mk.injEq, Space.global.injEq] at he'
          obtain ⟨hdr, -, rfl⟩ := he'
          have hdr' : d = r := Fin.ext hdr; subst hdr'
          exact hn pid hk' hnone
      · rcases hwbu d pid' hw with ⟨rfl, rfl⟩ | hw'
        · rw [ReadsNat, hcell, if_pos ⟨k, hk, rfl⟩]
          exact mi.tab.locs d hsc_s k (mem_tasks_lt hk)
        · rw [ReadsNat, hcell, if_neg]
          · exact mi.tab.wbs d pid' hw' k hk
          · rintro ⟨k', hk', he'⟩
            simp only [srcOffCell, Addr.mk.injEq, Space.global.injEq] at he'
            obtain ⟨hdr, -, rfl⟩ := he'
            have hdr' : d = r := Fin.ext hdr; subst hdr'
            have := tasks_ne hk hk'; subst this
            unfold WbDone at hw'; rw [atPC] at hw'; cases hw'
      · rw [ReadsNat, notW _ (by simp [localOffCell])]; exact mi.tab.locs d (hscs d hs) k hk

/-! ### Group firing steps -/

theorem pt_memInv_fire {init : DistState} {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (mi : PTMemInv T hT P init s) {a : Agent} {h : Emission} {tl : List Emission} {k} {final : Machine} {values}
    (atPC : s.pc a = some (.waiting h tl k))
    (events : FireGroup (d2Launch P (perThreadComp T hT P) reach w) a s.toMachine (h :: tl) final values) :
    PTMemInv T hT P init { final with pc := Function.update s.pc a (some (.ready (k values))) } := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hc := inv.cursor a; rw [atPC] at hc
  obtain ⟨pl, kk, st, hpl, hget, rfl, rfl, rfl, hpe0⟩ := hc
  set u : Config Nat := { final with pc := Function.update s.pc a (some (.ready (kk + 1))) } with hu
  have hhist : u.history = s.history ++ (st.head :: st.tail).map (Occurrence.issued a) := fire_hist events
  have hpe : ∀ b, progEmits u.history b = progEmits s.history b ++
      if a = b then st.head :: st.tail else [] := by
    intro b; rw [hhist, progEmits_append]; congr 1
    by_cases hb : a = b
    · subst hb; simp only [if_true]
      generalize st.head :: st.tail = xs
      induction xs with
      | nil => rfl
      | cons x xs ih => simp [progEmits]
    · simp only [hb, if_false]
      generalize st.head :: st.tail = xs
      induction xs with
      | nil => rfl
      | cons x xs ih => simp [progEmits, hb]
  have hmem_other : ∀ q, (∀ r : Fin W, q ≠ entW r) ∧ (∀ r : Fin W, q ≠ extW r) ∧ (∀ d e : Fin W, q ≠ flag d e) →
      u.mem.cell q = s.mem.cell q := fun q hq => pt_fire_mem run atPC events hq
  have hmem_reg : ∀ q, q.region ≠ ("simt_region_handoff" : RegionName) →
      q.region ≠ ("signal_pad" : RegionName) → u.mem.cell q = s.mem.cell q := fun q h1 h2 =>
    hmem_other q ⟨fun r he => h1 (by rw [he]; rfl), fun r he => h1 (by rw [he]; rfl),
      fun d e he => h2 (by rw [he]; rfl)⟩
  obtain ⟨pk, pn, pi⟩ := fireGroup_pend events
  have hframe : ∀ q, ¬ WrittenCell P q → u.mem.cell q = init.cell q := fun q hq => by
    rw [hmem_other q ⟨fun r he => hq (he ▸ metaCell_written (metaCell_entW r)),
      fun r he => hq (he ▸ metaCell_written (metaCell_extW r)),
      fun d e he => hq (he ▸ metaCell_written (Collapsed.metaCell_flag d e))⟩]
    exact mi.frame q hq
  cases ha : ctaOf W a with
  | none =>
    cases hth : thrOf W T a with
    | none => rw [plan_other ha hth] at hpl; cases hpl
    | some rt =>
      obtain ⟨r, t⟩ := rt
      obtain rfl := thrOf_eq_some hth
      rw [plan_thr r t.isLt] at hpl; cases hpl
      dsimp only [threadPlan] at hget hpe0
      have hkk : kk < (threadSteps T P r t.val).length := (List.getElem?_eq_some_iff.mp hget).1
      have hcta_pc : ∀ (r' : Fin W) pid', u.pc (cta r' pid') = s.pc (cta r' pid') := fun r' pid' => by
        simp only [hu]; exact Function.update_of_ne (Ne.symm (thr_ne_cta r r' pid' t.val)) _ _
      have hcta_pe : ∀ (r' : Fin W) pid', progEmits u.history (cta r' pid') = progEmits s.history (cta r' pid') :=
        fun r' pid' => by rw [hpe, if_neg (thr_ne_cta r r' pid' t.val), List.append_nil]
      have hcta_pos : ∀ (r' : Fin W) pid', pos P (perThreadComp T hT P) u r' pid' =
          pos P (perThreadComp T hT P) s r' pid' :=
        fun r' pid' => pos_frame (hcta_pc r' pid') (hcta_pe r' pid')
      have hwb : ∀ (r' : Fin W) pid', WbDone u r' pid' ↔ WbDone s r' pid' := fun r' pid' => by
        unfold WbDone; rw [hcta_pc]
      have hsc : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d := fun d hs => by
        unfold ScDonePT at hs ⊢; rwa [hcta_pos] at hs
      have hno_init : ∀ x ∈ st.head :: st.tail, ∀ tr, x.event ≠ .initiate tr := by
        intro x hx tr htr
        exact (perThread_structural T hT P).lanesNoTransfer (thr r t.val) (threadPlan T P r t.val)
          (ctaOf_thr r t.val) (by simp [perThreadComp, thrOf_thr r t.isLt])
          st (List.mem_of_getElem? hget) x hx tr htr
      have htpos_s : thrPos s r t.val = 2 * (flat ((threadSteps T P r t.val).take kk)).length + 1 := by
        unfold thrPos; rw [atPC]; dsimp only; rw [hpe0]
      have htpos_u : thrPos u r t.val = 2 * (flat ((threadSteps T P r t.val).take (kk + 1))).length := by
        unfold thrPos; simp only [hu, Function.update_self]
        rw [hpe, if_pos rfl, hpe0, PlanLaunch.flat_take_succ hget]; rfl
      have hex : ∀ (r' : Fin W) (t' : Fin T), ExDoneThr u r' t' → ExDoneThr s r' t' := by
        intro r' t' he; unfold ExDoneThr at he ⊢
        by_cases hrt : r' = r ∧ t' = t
        · obtain ⟨rfl, rfl⟩ := hrt
          by_contra hn
          have hlt := pt_thr_fire_no_cross (T := T) (P := P) r' t'.val hkk (by omega)
          omega
        · have hne : thr r t.val ≠ thr r' t'.val := fun h => hrt (by obtain ⟨h1, h2⟩ := thr_inj.mp h; exact ⟨h1.symm, Fin.ext h2.symm⟩)
          have hpc' : u.pc (thr r' t'.val) = s.pc (thr r' t'.val) := Function.update_of_ne (Ne.symm hne) _ _
          have hpe' : progEmits u.history (thr r' t'.val) = progEmits s.history (thr r' t'.val) := by
            rw [hpe, if_neg hne, List.append_nil]
          rwa [thrPos_frame hpc' hpe'] at he
      refine ⟨hframe, fun o ho => ?_, fun d pid' j hj hi => ?_, ?_⟩
      · rcases pn o ho with h' | ⟨x, hx, hxe, -⟩
        · exact mi.vals o h'
        · exact absurd hxe (hno_init x hx _)
      · have hi' : Initiated P s d pid' j := by simpa [Initiated, hcta_pe] using hi
        rcases mi.recv d pid' j hj hi' with ⟨o, ho, hot⟩ | hrow'
        · exact .inl ⟨o, pk o ho, hot⟩
        · exact .inr fun i hi => (hmem_reg _ (by simp [recvCell]) (by simp [recvCell])).trans (hrow' i hi)
      · exact mi.tab.transfer (fun d j => ⟨hmem_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]),
          hmem_reg _ (by simp [srcOffCell]) (by simp [srcOffCell]),
          hmem_reg _ (by simp [localOffCell]) (by simp [localOffCell])⟩) hex hsc hwb
  | some rp =>
    obtain ⟨r, pid⟩ := rp
    obtain rfl := ctaOf_eq_some ha
    have hpl' := hpl
    rw [plan_cta] at hpl'; cases hpl'
    change (ctaSteps P (perThreadComp T hT P) r pid)[kk]? = some st at hget
    change progEmits s.history (cta r pid) = flat ((ctaSteps P (perThreadComp T hT P) r pid).take kk) at hpe0
    have hthr_pc : ∀ (r' : Fin W) t', u.pc (thr r' t') = s.pc (thr r' t') := fun r' t' => by
      simp only [hu]; exact Function.update_of_ne (thr_ne_cta r' r pid t') _ _
    have hthr_pe : ∀ (r' : Fin W) t', progEmits u.history (thr r' t') = progEmits s.history (thr r' t') :=
      fun r' t' => by rw [hpe, if_neg (Ne.symm (thr_ne_cta r' r pid t')), List.append_nil]
    have hex : ∀ (r' : Fin W) (t' : Fin T), ExDoneThr u r' t' → ExDoneThr s r' t' := fun r' t' h => by
      unfold ExDoneThr at h ⊢; rwa [thrPos_frame (hthr_pc r' t'.val) (hthr_pe r' t'.val)] at h
    have other : ∀ (r' : Fin W) pid', ¬ (r' = r ∧ pid' = pid) → u.pc (cta r' pid') = s.pc (cta r' pid') :=
      fun r' pid' hne => Function.update_of_ne (fun he => hne (ne_cta he)) _ _
    have hpe_o : ∀ (r' : Fin W) pid', ¬ (r' = r ∧ pid' = pid) →
        progEmits u.history (cta r' pid') = progEmits s.history (cta r' pid') := fun r' pid' hne => by
      rw [hpe, if_neg (fun he => hne (by obtain ⟨h1, h2⟩ := ne_cta he; exact ⟨h1.symm, h2.symm⟩)), List.append_nil]
    have opos : ∀ (r' : Fin W) pid', ¬ (r' = r ∧ pid' = pid) →
        pos P (perThreadComp T hT P) u r' pid' = pos P (perThreadComp T hT P) s r' pid' :=
      fun r' pid' hne => pos_frame (other r' pid' hne) (hpe_o r' pid' hne)
    have hpos_s : pos P (perThreadComp T hT P) s r pid =
        2 * (flat ((ctaSteps P (perThreadComp T hT P) r pid).take kk)).length + 1 := by
      unfold pos; rw [atPC]; dsimp only; rw [hpe0]
    have hpos_u : pos P (perThreadComp T hT P) u r pid =
        2 * (flat ((ctaSteps P (perThreadComp T hT P) r pid).take (kk + 1))).length := by
      unfold pos; simp only [hu, Function.update_self]
      rw [hpe, if_pos rfl, hpe0, PlanLaunch.flat_take_succ hget]; rfl
    have hsc : ∀ d, ScDonePT T hT P u d → ScDonePT T hT P s d := by
      intro d hs; unfold ScDonePT at hs ⊢
      by_cases h : d = r ∧ (0 : Fin 2) = pid
      · obtain ⟨rfl, rfl⟩ := h
        by_contra hn
        obtain ⟨-, h6, -⟩ := pt_cta0_ftake (T := T) (hT := hT) (P := P) d
        have hk5 : kk ≤ 5 := by
          by_contra hk
          have := flat_take_mono (ctaSteps P (perThreadComp T hT P) d 0) (show 6 ≤ kk by omega); omega
        have := flat_take_mono (ctaSteps P (perThreadComp T hT P) d 0) (show kk + 1 ≤ 6 by omega); omega
      · rw [← opos d 0 h]; exact hs
    have hwb : ∀ (r' : Fin W) pid', WbDone u r' pid' ↔ WbDone s r' pid' := by
      intro r' pid'; unfold WbDone
      by_cases h : r' = r ∧ pid' = pid
      · obtain ⟨rfl, rfl⟩ := h; rw [atPC]; simp [hu]
      · rw [other r' pid' h]
    have hgets : ∀ x ∈ st.head :: st.tail, ∀ tr, x.event = .initiate tr → ∃ j, tr = getT P r pid j := by
      intro x hx tr htr
      obtain ⟨r', pid', j, hb, -, -, htj⟩ := plan_initiate (perThread_structural T hT P) hpl
        (List.mem_of_getElem? hget) (show x ∈ st.emits from hx) htr
      obtain ⟨rfl, rfl⟩ := ne_cta hb
      exact ⟨j, htj⟩
    refine ⟨hframe, fun o ho => ?_, fun d pid' j hj hi => ?_, ?_⟩
    · rcases pn o ho with h' | ⟨x, hx, hxe, hv⟩
      · exact mi.vals o h'
      · obtain ⟨j, htj⟩ := hgets x hx _ hxe; exact hv (by rw [htj]; rfl)
    · have hrow : ∀ i, u.mem.cell (recvCell d.val (P.localOff d.val j + i)) =
          s.mem.cell (recvCell d.val (P.localOff d.val j + i)) :=
        fun i => hmem_reg _ (by simp [recvCell]) (by simp [recvCell])
      by_cases hold : Initiated P s d pid' j
      · rcases mi.recv d pid' j hj hold with ⟨o, ho, hot⟩ | hrow'
        · exact .inl ⟨o, pk o ho, hot⟩
        · exact .inr fun i hi => (hrow i).trans (hrow' i hi)
      · unfold Initiated at hi hold
        rw [hpe] at hi
        rcases List.mem_append.mp hi with h' | h'
        · exact absurd h' hold
        · split at h'
          · obtain ⟨o, ho, hot⟩ := pi _ h' _ rfl; exact .inl ⟨o, ho, hot⟩
          · cases h'
    · exact mi.tab.transfer (fun d j => ⟨hmem_reg _ (by simp [outSplitsCell]) (by simp [outSplitsCell]),
        hmem_reg _ (by simp [srcOffCell]) (by simp [srcOffCell]),
        hmem_reg _ (by simp [localOffCell]) (by simp [localOffCell])⟩) hex hsc hwb

/-! ### Delivery steps and full run induction -/

theorem pt_memInv_deliver {init : DistState} {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (mi : PTMemInv T hT P init s) {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (outstanding : s.pending = pre ++ o :: post) (bound : o.transfer.completion = some b) :
    PTMemInv T hT P init { s with
      mem := deliverMemory (d2Launch P (perThreadComp T hT P) reach w).cells s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hoin : o ∈ s.pending := by rw [outstanding]; simp
  obtain ⟨r, pid, j, x, hj, -, htr, -, -⟩ := pending_classify (perThread_structural T hT P) run hoin
  rw [htr] at bound; simp only [getT, Option.some.injEq] at bound; subst bound
  have hval := mi.vals o hoin
  set u : Config Nat := { s with
      mem := deliverMemory (d2Launch P (perThreadComp T hT P) reach w).cells s.toMachine o
        ⟨.delivered (cta r pid), .add, 1, .shmem .release⟩ old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } with hu
  have hpe : ∀ b, progEmits u.history b = progEmits s.history b := fun b => by simp [hu, progEmits]
  have hcopy : u.mem = ((o.transfer.dst.zip (o.transfer.src.map s.mem.cell)).foldl
      (fun acc (x : Addr × MemCell) => w.put acc x.1 x.2) s.mem) := by
    simp only [hu, deliverMemory, bumpMem, hval, Option.getD_none]; rfl
  have hout : ∀ q, q ∉ o.transfer.dst → u.mem.cell q = s.mem.cell q := by
    intro q hq; rw [hcopy, foldl_put_other]
    intro y hy he; exact hq (he ▸ (List.of_mem_zip hy).1)
  have hrow : ∀ i < P.route.outSplits P.inSplits r.val j,
      u.mem.cell (recvCell r.val (P.localOff r.val j + i)) =
        s.mem.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i)) := by
    intro i hi; rw [hcopy, htr]
    have hz : (getT P r pid j).dst.zip ((getT P r pid j).src.map s.mem.cell) =
        (List.range (P.route.outSplits P.inSplits r.val j)).map fun i =>
          (recvCell r.val (P.localOff r.val j + i),
            s.mem.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i))) := by
      simp only [getT, List.map_map, List.zip_map']; rfl
    rw [hz]; apply foldl_put_unique
    · intro y hy hyq
      simp only [List.mem_map, List.mem_range] at hy; obtain ⟨i', -, rfl⟩ := hy
      simp only [recvCell, Addr.mk.injEq] at hyq
      have hi' : i' = i := by omega
      subst hi'; rfl
    · exact ⟨_, List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩, rfl⟩
  have send_init : ∀ i, s.mem.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i)) =
      init.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i)) :=
    fun i => mi.frame _ (not_written_global _ (by decide))
  have hdst : ∀ q ∈ o.transfer.dst, WrittenCell P q := by
    intro q hq; rw [htr] at hq; simp only [getT, List.mem_map, List.mem_range] at hq
    obtain ⟨i, hi, rfl⟩ := hq; exact .inr ⟨r, j, mem_tasks_lt hj, i, hi, rfl⟩
  refine ⟨fun q hq => ?_, fun o' ho' => ?_, fun d pid' k hk hi => ?_, ?_⟩
  · rw [hout q (fun h => hq (hdst q h))]; exact mi.frame q hq
  · have ho'' : o' ∈ pre ++ post := ho'
    exact mi.vals o' (by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at ho'' ⊢
      rcases ho'' with h | h
      · exact .inl h
      · exact .inr (.inr h))
  · have hi' : Initiated P s d pid' k := by simpa [Initiated, hpe] using hi
    by_cases hsame : d = r ∧ pid' = pid ∧ k = j
    · obtain ⟨rfl, rfl, rfl⟩ := hsame; exact .inr fun i hi => (hrow i hi).trans (send_init i)
    · have hnot : ∀ i < P.route.outSplits P.inSplits d.val k,
          recvCell d.val (P.localOff d.val k + i) ∉ o.transfer.dst := by
        intro i hi hd; rw [htr] at hd
        have hd' : recvCell d.val (P.localOff d.val k + i) ∈ (getT P d pid' k).dst := by
          simp only [getT, List.mem_map, List.mem_range]; exact ⟨i, hi, rfl⟩
        obtain ⟨h1, h2, h3⟩ := getT_inj hk hj hd' hd; exact hsame ⟨h1, h2, h3⟩
      rcases mi.recv d pid' k hk hi' with ⟨o', ho', hot⟩ | hrow'
      · rw [outstanding] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with h | rfl | h
        · exact .inl ⟨o', by show o' ∈ pre ++ post; simp [h], hot⟩
        · right; intro i hi; exfalso
          exact hnot i hi (by rw [hot]; simp only [getT, List.mem_map, List.mem_range]; exact ⟨i, hi, rfl⟩)
        · exact .inl ⟨o', by show o' ∈ pre ++ post; simp [h], hot⟩
      · exact .inr fun i hi => (hout _ (hnot i hi)).trans (hrow' i hi)
  · refine mi.tab.transfer (fun d k => ⟨hout _ ?_, hout _ ?_, hout _ ?_⟩)
      (fun r' t' h => ?_) (fun d h => ?_) (fun r' pid' => Iff.rfl)
    · intro hq; rw [htr] at hq; simp [getT, recvCell, outSplitsCell] at hq
    · intro hq; rw [htr] at hq; simp [getT, recvCell, srcOffCell] at hq
    · intro hq; rw [htr] at hq; simp [getT, recvCell, localOffCell] at hq
    · unfold ExDoneThr at h ⊢; rwa [thrPos_frame (u := u) (s := s) rfl (hpe _)] at h
    · unfold ScDonePT at h ⊢; rwa [pos_frame (u := u) (s := s) rfl (hpe _)] at h

theorem pt_memInv_step {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {s u : Config Nat}
    {c : Choice} (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched s)
    (mi : PTMemInv T hT P init s) (mv : step (d2Launch P (perThreadComp T hT P) reach w) s c u) :
    PTMemInv T hT P init u := by
  cases mv with
  | segment atPC code _ _ success => exact pt_memInv_seg hpre run mi atPC code success
  | fire atPC _ events => exact pt_memInv_fire run mi atPC events
  | deliver outstanding bound => exact pt_memInv_deliver run mi outstanding bound

theorem pt_memInv_init {init : DistState} :
    PTMemInv T hT P init ((d2Launch P (perThreadComp T hT P) reach w).initial init) := by
  have hpc_cta : ∀ (r : Fin W) pid, ((d2Launch P (perThreadComp T hT P) reach w).initial init).pc (cta r pid) =
      some (.ready 0) := fun r pid => by simp [Launch.initial, d2Launch, planLaunch, plan_cta]
  have hpc_thr : ∀ (r : Fin W) (t : Fin T), ((d2Launch P (perThreadComp T hT P) reach w).initial init).pc (thr r t.val) =
      some (.ready 0) := fun r t => by simp [Launch.initial, d2Launch, planLaunch, plan_thr r t.isLt]
  have hpos_cta : ∀ (r : Fin W) pid, pos P (perThreadComp T hT P)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) r pid = 0 := fun r pid => by
    unfold pos; rw [hpc_cta]; simp [Launch.initial, progEmits]
  have hpos_thr : ∀ (r : Fin W) (t : Fin T), thrPos
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) r t.val = 0 := fun r t => by
    unfold thrPos; rw [hpc_thr r t]; simp [Launch.initial, progEmits]
  refine ⟨fun q _ => rfl, fun o ho => by simp [Launch.initial] at ho, fun d pid k _ hi => ?_, ?_⟩
  · simp [Initiated, Launch.initial, progEmits] at hi
  · refine ⟨fun r' t' he => ?_, fun r' t' he => ?_, fun d pid hw => ?_, fun d hs => ?_⟩
    · unfold ExDoneThr at he; rw [hpos_thr] at he; omega
    · unfold ExDoneThr at he; rw [hpos_thr] at he; omega
    · unfold WbDone at hw; rw [hpc_cta] at hw; cases hw
    · unfold ScDonePT at hs; rw [hpos_cta] at hs; omega

theorem perThread_memInv_run {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f) :
    PTMemInv T hT P init f := by
  have go : ∀ {s u : Config Nat} {cs},
      Run (d2Launch P (perThreadComp T hT P) reach w) s cs u →
      ∀ {sched0}, Run (d2Launch P (perThreadComp T hT P) reach w)
        ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched0 s →
      PTMemInv T hT P init s → PTMemInv T hT P init u := by
    intro s u cs r
    induction r with
    | nil => exact fun _ h => h
    | cons first _ ih => exact fun r0 h => ih (run_snoc r0 first) (pt_memInv_step hpre r0 h first)
  exact go run (.nil _) pt_memInv_init

end inv

#axiomsClean PTTabInv.transfer
/--
info: Trust assumptions used by PTTabInv.transfer:
  none
-/
#guard_msgs in
#print_trust_assumptions PTTabInv.transfer
#axiomsClean exWThread_subset_exW
/--
info: Trust assumptions used by exWThread_subset_exW:
  none
-/
#guard_msgs in
#print_trust_assumptions exWThread_subset_exW
#axiomsClean exWThread_meta
/--
info: Trust assumptions used by exWThread_meta:
  none
-/
#guard_msgs in
#print_trust_assumptions exWThread_meta
#axiomsClean exWThread_owner_out
/--
info: Trust assumptions used by exWThread_owner_out:
  none
-/
#guard_msgs in
#print_trust_assumptions exWThread_owner_out
#axiomsClean exWThread_owner_src
/--
info: Trust assumptions used by exWThread_owner_src:
  none
-/
#guard_msgs in
#print_trust_assumptions exWThread_owner_src
#axiomsClean pt_fire_mem
/--
info: Trust assumptions used by pt_fire_mem:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_fire_mem
#axiomsClean pt_memInv_seg
/--
info: Trust assumptions used by pt_memInv_seg:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_memInv_seg
#axiomsClean pt_memInv_fire
/--
info: Trust assumptions used by pt_memInv_fire:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_memInv_fire
#axiomsClean pt_memInv_deliver
/--
info: Trust assumptions used by pt_memInv_deliver:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_memInv_deliver
#axiomsClean pt_memInv_step
/--
info: Trust assumptions used by pt_memInv_step:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_memInv_step
#axiomsClean pt_memInv_init
/--
info: Trust assumptions used by pt_memInv_init:
  none
-/
#guard_msgs in
#print_trust_assumptions pt_memInv_init
#axiomsClean perThread_memInv_run
/--
info: Trust assumptions used by perThread_memInv_run:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_memInv_run

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadHeadline
