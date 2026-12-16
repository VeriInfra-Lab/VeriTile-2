import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Collapsed

/-! # D2 (#184), step 4: the final memory and `Headline` (threads collapsed)

Step 4 of the plan in #1498, for the concrete collapsed component `comp` of step 2b
(`Collapsed.lean`; owner decision 2026-12-11, list 4, item 7: option (a′), "threads collapsed").
**There is no refinement theorem** from `comp` to a per-thread model, and **K11's serial order is
assumed** (#1507); both carry over to everything proved here.

**`headline`.** `Headline P (comp P) reach w` for every `P`, `reach` and `w`: for every initial
state meeting `D2Pre`, `ImplementsAll` of the launch against `Postcondition` (exact delivery, the
signed S7 `AllToAllV (layout e)` of every expert, `out_splits`, `source_offset` and
`local_split_offset` after the cw writeback, and the frame), `Completes`,
`CanCompleteFromEveryPrefix`, and the component's `DataContract`. `Headline`'s statement
(`LaunchModel.lean`) is unchanged.

It composes step 2 (`d2_sound`), step 3b (`d2_noFault`, `d2_drf`, `d2_completes`,
`d2_canComplete`) and step 2b (`comp_behaves`, the K11 chain `con_before`, `histInv_run`,
`counts_take`), and adds the final-memory invariant `MemInv`, kept by every step of every run:
- `frame`: a cell no step may write (`¬ WrittenCell`) keeps its initial value;
- `recv`: once a get is started, it is pending or its receive row holds the send row;
- `outs`, `srcs`: once the exchange of rank `r'` has run (`ExDone`), the cells it writes hold
  `out_splits` and `source_offset` as `Params` gives them, until the writeback;
- `wbs`: after CTA `(d, pid)`'s writeback (`WbDone`), its tasks' `source_offset` cells hold the
  scan's `local_split_offset`;
- `locs`: after the scan of rank `d` (`ScDone`), `local_split_offset` holds the flat exclusive
  scan of the exchanged `out_splits`.

The orders it needs: the scan of rank `d` and the first grid arrival of CTA 0 of rank `d` come
after both exchanges (`k11_order`: K11's second call); every writeback comes after that arrival
(`arrived_of_wait`: the first grid barrier, `round1`); so no exchange runs after a writeback of
a cell it writes.

**Proved here.** `memInv_run`, `final_post` (the `Postcondition` on every completed run),
`comp_dataContract`, `headline`, and the instance `p1_headline` (`P1` of step 2b). -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.FinalMemory
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
attribute [local instance] Classical.propDecidable

open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## 1. Positions of CTA 0 -/

section pos
variable {P : Params}

/-- CTA 0's emissions before cut `pc`, at the cuts that matter (6: the exchange, 12: the scan). -/
theorem ftake (r : Fin 2) :
    (flat ((ctaSteps P (comp P) r 0).take 5)).length = 9 ∧
    (flat ((ctaSteps P (comp P) r 0).take 6)).length = 10 ∧
    (flat ((ctaSteps P (comp P) r 0).take 7)).length = 12 ∧
    (flat ((ctaSteps P (comp P) r 0).take 11)).length = 19 ∧
    (flat ((ctaSteps P (comp P) r 0).take 12)).length = 20 ∧
    (flat ((ctaSteps P (comp P) r 0).take 13)).length = 21 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, flat_take13 r⟩ <;>
    simp [ctaSteps, pre, comp, k11, mainSteps, flat, Step.emits, ev, barEvs,
      VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem len13 (r : Fin 2) : 13 ≤ (ctaSteps P (comp P) r 0).length := by
  simp [ctaSteps, pre, comp, k11, mainSteps, barEvs,
    VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

/-- Bounds on CTA 0's emissions before cut `pc`. -/
theorem ft_bounds (r : Fin 2) (pc : Nat) :
    (pc ≤ 5 → (flat ((ctaSteps P (comp P) r 0).take pc)).length ≤ 9) ∧
    (7 ≤ pc → 12 ≤ (flat ((ctaSteps P (comp P) r 0).take pc)).length) ∧
    (pc ≤ 11 → (flat ((ctaSteps P (comp P) r 0).take pc)).length ≤ 19) ∧
    (13 ≤ pc → 21 ≤ (flat ((ctaSteps P (comp P) r 0).take pc)).length) := by
  obtain ⟨h5, -, h7, h11, -, h13⟩ := ftake (P := P) r
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩
  · have := flat_take_mono (ctaSteps P (comp P) r 0) h; omega
  · have := flat_take_mono (ctaSteps P (comp P) r 0) h; omega
  · have := flat_take_mono (ctaSteps P (comp P) r 0) h; omega
  · have := flat_take_mono (ctaSteps P (comp P) r 0) h; omega

theorem flat_all_ge (r : Fin 2) : 21 ≤ (flat (ctaSteps P (comp P) r 0)).length := by
  have h := (ft_bounds (P := P) r (ctaSteps P (comp P) r 0).length).2.2.2 (len13 r)
  rwa [List.take_length] at h

theorem pos_frame {m : Meta} {s u : Config Nat} {r pid : Fin 2}
    (hpc : u.pc (cta r pid) = s.pc (cta r pid))
    (hpe : progEmits u.history (cta r pid) = progEmits s.history (cta r pid)) :
    pos P m u r pid = pos P m s r pid := by
  unfold pos; rw [hpc, hpe]

/-- A CTA's position is at least twice its number of emissions. -/
theorem pos_ge {m : Meta} {l : Launch Nat} {s : Config Nat} (inv : Inv (plan P m) l s) (r pid : Fin 2) :
    2 * (progEmits s.history (cta r pid)).length ≤ pos P m s r pid := by
  have hc := inv.cursor (cta r pid)
  unfold pos bnd
  cases hpc : s.pc (cta r pid) with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, h⟩
    · rw [plan_cta] at h0; cases h0
    · rw [plan_cta] at hpl; cases hpl; rw [h]; dsimp only
      have : (flat (pre m r pid ++ mainSteps P r pid (first m r pid))).length =
        (flat (ctaSteps P m r pid)).length := rfl
      omega
  | some cur => cases cur <;> dsimp only <;> omega

end pos

/-! ## 2. The segments of a CTA -/

section segs
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem seg_cta (r pid : Fin 2) (pc : Nat) :
    ((d2Launch P (comp P) reach w).program (cta r pid)).segment pc =
      segAt ⟨ctaSteps P (comp P) r pid, writeback P r pid⟩ pc := by
  rw [seg_eq, plan_cta]; rfl

theorem cursor_cta (r pid : Fin 2) (pc : Nat) (σ : DistState) :
    (((d2Launch P (comp P) reach w).program (cta r pid)).next pc σ).cursor =
      match (ctaSteps P (comp P) r pid)[pc]? with
      | some st => some (.waiting st.head st.tail (fun _ => pc + 1))
      | none => none := by
  show (match plan P (comp P) (cta r pid) with
    | none => Next.finish
    | some pl => match pl.steps[pc]? with
      | some st => .emitGroup st.head st.tail (fun _ => pc + 1)
      | none => .finish).cursor = _
  rw [plan_cta]
  dsimp only
  cases (ctaSteps P (comp P) r pid)[pc]? <;> rfl

/-- **The segments of CTA `(r, pid)`.** A segment that changes no memory, the exchange (CTA 0,
cut 6), the scan (CTA 0, cut 12), or the writeback (the last segment). -/
theorem seg_kinds (r pid : Fin 2) {pc : Nat} (hpc : pc ≤ (ctaSteps P (comp P) r pid).length) :
    (pc < (ctaSteps P (comp P) r pid).length ∧ ¬ (pid = 0 ∧ (pc = 6 ∨ pc = 12)) ∧
      ∀ σ, (segAt ⟨ctaSteps P (comp P) r pid, writeback P r pid⟩ pc).run σ = some σ) ∨
    (pid = 0 ∧ pc = 6 ∧ segAt ⟨ctaSteps P (comp P) r pid, writeback P r pid⟩ pc = exchSeg P r) ∨
    (pid = 0 ∧ pc = 12 ∧ segAt ⟨ctaSteps P (comp P) r pid, writeback P r pid⟩ pc = scanSeg P r) ∨
    (pc = (ctaSteps P (comp P) r pid).length ∧
      segAt ⟨ctaSteps P (comp P) r pid, writeback P r pid⟩ pc = writeback P r pid) := by
  have hplen : (pre (comp P) r pid).length = if pid = 0 then 12 else 0 := by
    by_cases h : pid = 0 <;> simp [pre, h, len_cta0]
  by_cases hlt : pc < (ctaSteps P (comp P) r pid).length
  · by_cases hpre : pc < (pre (comp P) r pid).length
    · have hpid : pid = 0 := by by_contra h; simp [pre, h] at hpre
      subst hpid
      have h12 : pc < 12 := by simpa [pre, len_cta0] using hpre
      interval_cases pc <;>
        simp [segAt, ctaSteps, pre, comp, k11, barEvs, ev, idleSeg,
          VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]
    · push Not at hpre
      obtain ⟨st, hst⟩ : ∃ st, (ctaSteps P (comp P) r pid)[pc]? = some st :=
        ⟨_, List.getElem?_eq_getElem hlt⟩
      have hseg : segAt ⟨ctaSteps P (comp P) r pid, writeback P r pid⟩ pc = st.seg := by
        simp [segAt, hst]
      rw [hseg]
      have hget := hst
      simp only [ctaSteps] at hget
      rw [List.getElem?_append_right hpre] at hget
      obtain ⟨j, hj⟩ : ∃ j, pc - (pre (comp P) r pid).length = j := ⟨_, rfl⟩
      rw [hj] at hget
      match j, hj with
      | 0, hj =>
        simp only [mainSteps, List.getElem?_cons_zero, Option.some.injEq] at hget
        subst hget
        by_cases hpid : pid = 0
        · subst hpid
          have h12 : pc = 12 := by have := hplen; simp at this; omega
          exact .inr (.inr (.inl ⟨rfl, h12, by simp [first, comp]⟩))
        · refine .inl ⟨hlt, fun h => hpid h.1, fun σ => ?_⟩
          simp [first, hpid, idleSeg]
      | 1, hj =>
        simp only [mainSteps, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
        subst hget
        refine .inl ⟨hlt, ?_, fun σ => rfl⟩
        rintro ⟨rfl, h⟩; have := hplen; simp at this; omega
      | j + 2, hj =>
        simp only [mainSteps, List.getElem?_cons_succ] at hget
        have hmem := List.mem_of_getElem? hget
        have hne : ¬ (pid = 0 ∧ (pc = 6 ∨ pc = 12)) := by
          rintro ⟨rfl, h⟩; have := hplen; simp at this; omega
        simp only [getSteps, quietStep, List.mem_append, List.mem_map, List.mem_cons,
          List.not_mem_nil, or_false] at hmem
        rcases hmem with ⟨k, -, rfl⟩ | rfl | rfl | rfl
        · exact .inl ⟨hlt, hne, fun σ => rfl⟩
        · exact .inl ⟨hlt, hne, fun σ => rfl⟩
        · exact .inl ⟨hlt, hne, fun σ => rfl⟩
        · exact .inl ⟨hlt, hne, fun σ => rfl⟩
  · have he : pc = (ctaSteps P (comp P) r pid).length := by omega
    refine .inr (.inr (.inr ⟨he, ?_⟩))
    simp [segAt, List.getElem?_eq_none (by omega : (ctaSteps P (comp P) r pid).length ≤ pc)]

end segs

/-! ## 3. Cells -/

section cells
variable {P : Params}

theorem readsNat_of_eq {σ σ' : DistState} {q q' : Addr} {v : Nat} (he : σ.cell q = σ'.cell q')
    (h : ReadsNat σ' q' v) : ReadsNat σ q v := by
  unfold ReadsNat at *; rw [he]; exact h

theorem readsNat_of (v : Nat) {σ : DistState} {q : Addr} (h : σ.cell q = .of .nat v) :
    ReadsNat σ q v := by
  unfold ReadsNat; rw [h]; exact MemCell.readAs_of_same _ _

/-- The input tables and the send buffer are never written. -/
theorem not_written_global {s : Nat} {n : RegionName} (j : Nat)
    (hn : n ≠ "out_splits" ∧ n ≠ "source_offset" ∧ n ≠ "local_split_offset" ∧ n ≠ "signal_pad" ∧
      n ≠ "partial_sum" ∧ n ≠ "recv_data") :
    ¬ WrittenCell P ⟨.global s, n, j⟩ := by
  intro hw
  rcases hw with hm | ⟨d, k, -, i, -, he⟩
  · rcases hm with ⟨s', -, -, hr⟩ | ⟨r', h⟩
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with h | h | h | h | h <;> simp_all
    · rcases h with h | h | ⟨_, h⟩ | h | h <;> cases h
  · simp only [recvCell, Addr.mk.injEq] at he
    exact hn.2.2.2.2.2 he.2.1

theorem metaCell_written {q : Addr} (h : MetaCell q) : WrittenCell P q := .inl h

theorem metaCell_out (d : Fin 2) (k : Nat) : MetaCell (outSplitsCell d.val k) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [outSplitsCell]⟩
theorem metaCell_src (d : Fin 2) (k : Nat) : MetaCell (srcOffCell d.val k) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [srcOffCell]⟩
theorem metaCell_flag (d e : Fin 2) : MetaCell (flag d e) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [flag]⟩
theorem metaCell_loc (d : Fin 2) (k : Nat) : MetaCell (localOffCell d.val k) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [localOffCell]⟩

/-- The exchange of rank `r` writes cell `k` of rank `d` exactly when `r` is the sender of
task `k`. -/
theorem exW_out {r d : Fin 2} {k : Nat} (hk : k < P.nsplits) :
    outSplitsCell d.val k ∈ exW P r ↔ P.route.taskPeer k = r.val := by
  have ewe := P.route.exchange_writes_exactly_once (d := d.val) d.isLt hk
  constructor
  · rintro ⟨idx, hidx, h | h⟩
    · simp only [outSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
      exact (ewe.2 r.val idx r.isLt hidx h.1.symm h.2.2.symm).1.symm
    · simp [outSplitsCell, srcOffCell] at h
  · intro hr
    obtain ⟨⟨s0, idx⟩, ⟨hs0, hidx, hp, hd⟩, -⟩ := ewe.1
    have := (ewe.2 s0 idx hs0 hidx hp hd).1
    have hs : s0 = r.val := this.trans hr
    subst hs
    exact ⟨idx, hidx, .inl (by simp [outSplitsCell, hp, hd])⟩

theorem exW_src {r d : Fin 2} {k : Nat} (hk : k < P.nsplits) :
    srcOffCell d.val k ∈ exW P r ↔ P.route.taskPeer k = r.val := by
  have ewe := P.route.exchange_writes_exactly_once (d := d.val) d.isLt hk
  constructor
  · rintro ⟨idx, hidx, h | h⟩
    · simp [outSplitsCell, srcOffCell] at h
    · simp only [srcOffCell, Addr.mk.injEq, Space.global.injEq] at h
      exact (ewe.2 r.val idx r.isLt hidx h.1.symm h.2.2.symm).1.symm
  · intro hr
    obtain ⟨⟨s0, idx⟩, ⟨hs0, hidx, hp, hd⟩, -⟩ := ewe.1
    have := (ewe.2 s0 idx hs0 hidx hp hd).1
    have hs : s0 = r.val := this.trans hr
    subst hs
    exact ⟨idx, hidx, .inr (by simp [srcOffCell, hp, hd])⟩

theorem exW_cases {r : Fin 2} {q : Addr} (h : q ∈ exW P r) :
    ∃ d : Fin 2, ∃ k < P.nsplits, P.route.taskPeer k = r.val ∧
      (q = outSplitsCell d.val k ∨ q = srcOffCell d.val k) := by
  obtain ⟨idx, hidx, hq⟩ := h
  obtain ⟨hp, -⟩ := P.route.ex_bounds r.isLt hidx
  have hdst : P.route.exDst r.val idx < P.nsplits := by
    rw [Route.ex_dst]
    exact (P.route.recvIdx_decode r.isLt (P.route.ex_bounds r.isLt hidx).2).1
  refine ⟨⟨_, hp⟩, _, hdst, ?_, hq⟩
  have ewe := P.route.exchange_writes_exactly_once (d := P.route.exPeer r.val idx) hp hdst
  exact (ewe.2 r.val idx r.isLt hidx rfl rfl).1.symm

theorem exW_meta {r : Fin 2} {q : Addr} (h : q ∈ exW P r) : MetaCell q := by
  obtain ⟨d, k, -, -, rfl | rfl⟩ := exW_cases h
  · exact metaCell_out d k
  · exact metaCell_src d k

/-- What the exchange copies into `out_splits[k]` and `source_offset[k]` of rank `d`. -/
theorem exSrc_out (r d : Fin 2) (k : Nat) :
    exSrc P r (outSplitsCell d.val k) = ⟨.global r.val, "in_splits", P.route.sendIdx d.val (P.route.taskExpert k)⟩ := by
  simp [exSrc, outSplitsCell, spaceRank]
theorem exSrc_src (r d : Fin 2) (k : Nat) :
    exSrc P r (srcOffCell d.val k) = ⟨.global r.val, "in_offset", P.route.sendIdx d.val (P.route.taskExpert k)⟩ := by
  simp [exSrc, srcOffCell, spaceRank]

end cells

/-! ## 4. Orders from K11 and the first grid barrier -/

section orders
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- **K11's second call orders the exchanges.** Once CTA 0 of rank `d` has issued its whole
component (20 emissions), CTA 0 of every rank has issued its second-round publication into `d`'s
flag, which comes after its exchange (cut 6, 10 emissions). -/
theorem k11_order {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {d : Fin 2} (h : 20 ≤ (progEmits f.history (cta d 0)).length) (r' : Fin 2) :
    12 ≤ (progEmits f.history (cta r' 0)).length := by
  obtain ⟨v, -, hv, hcv, -⟩ := con_before run (t := d) (s := r') (m := 1) (by decide)
    (jt := f.history.length) (by rw [List.take_length]; exact h)
  have h1 := (histInv_run hpre run).conFire v d r' hv
  rw [hcv, (counts_take run r' d v).1] at h1
  have hle : (progEmits (f.history.take v) (cta r' 0)).length ≤ (progEmits f.history (cta r' 0)).length :=
    (progEmits_take_prefix _ _ _).length_le
  have := d.isLt
  unfold PF at h1
  split_ifs at h1 <;> omega

/-- Once CTA `(d, pid)` has passed its first grid wait, it issued that wait at some position. -/
theorem wait1_at {l : Launch Nat} {s : Config Nat} (inv : Inv (plan P (comp P)) l s) {d pid : Fin 2}
    (hlen : (flat (pre (comp P) d pid)).length + 2 ≤ (progEmits s.history (cta d pid)).length) :
    ∃ wt < s.history.length, (s.history[wt]? >>= Occurrence.event?) =
      some (cta d pid, .wait (gridBar d) .ge 2 (.atomic .gpu .acquire)) := by
  have hn : (flat (pre (comp P) d pid)).length + 1 <
      (progEmits (s.history.take s.history.length) (cta d pid)).length := by
    rw [List.take_length]; omega
  obtain ⟨wt, hwt, he⟩ := issued_of_lt hn
  refine ⟨wt, hwt, ?_⟩
  have hp : progEmits (s.history.take s.history.length) (cta d pid) <+: flat (ctaSteps P (comp P) d pid) := by
    rw [List.take_length]; exact progEmits_prefix_flat inv (plan_cta P (comp P) d pid)
  have h1 : (progEmits (s.history.take s.history.length) (cta d pid))[(flat (pre (comp P) d pid)).length + 1]? =
      some (emitE (cta d pid) (.wait (gridBar d) .ge 2 (.atomic .gpu .acquire))) := by
    obtain ⟨t, ht⟩ := hp
    have hb := (flat_base P (comp P) d pid).2
    rw [← ht, List.getElem?_append_left hn] at hb
    exact hb
  have h2 : (progEmits (s.history.take s.history.length) (cta d pid))[(flat (pre (comp P) d pid)).length + 1] =
      emitE (cta d pid) (.wait (gridBar d) .ge 2 (.atomic .gpu .acquire)) := by
    rw [List.getElem?_eq_getElem hn] at h1
    exact Option.some.inj h1
  rw [he, h2]
  rfl

/-- At its first grid arrival CTA 0 has issued 21 emissions. -/
theorem arrived_of_first {sched : Schedule} {init : DistState} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {r : Fin 2} {j : Nat} (hj : FirstArrival f.history r j) :
    21 ≤ (progEmits (f.history.take (j + 1)) (cta r 0)).length := by
  obtain ⟨h20, y, hy, hyp⟩ := first_len run hj
  obtain ⟨o, ho, hoe⟩ := Option.bind_eq_some_iff.mp hj.1
  rw [hy, Option.some.injEq] at ho; subst ho
  cases y with
  | segment => simp [Occurrence.event?] at hoe
  | delivered => simp [Occurrence.event?] at hoe
  | issued b x =>
    simp only [Occurrence.program?, Option.some.injEq] at hyp; subst hyp
    rw [progEmits_issued hy, List.length_append, List.length_singleton]; omega

/-- **The first grid barrier.** Once CTA `(d, pid)` has passed its first grid wait, CTA 0 of rank
`d` has made its first grid arrival, before that wait. -/
theorem arrived_of_wait {sched : Schedule} {init : DistState} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {d pid : Fin 2}
    (hlen : (flat (pre (comp P) d pid)).length + 2 ≤ (progEmits f.history (cta d pid)).length) :
    ∃ wt < f.history.length, ∃ j₀ < wt, FirstArrival f.history d j₀ ∧
      (f.history[wt]? >>= Occurrence.event?) = some (cta d pid, .wait (gridBar d) .ge 2 (.atomic .gpu .acquire)) ∧
      21 ≤ (progEmits f.history (cta d 0)).length := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  obtain ⟨wt, hwt, he⟩ := wait1_at inv hlen
  obtain ⟨j₀, hj₀, hfa, -⟩ := round1 (comp_structural P) run he (outSplitsCell 0 0)
  refine ⟨wt, hwt, j₀, hj₀, hfa, he, ?_⟩
  have := arrived_of_first run hfa
  have hp : progEmits (f.history.take (j₀ + 1)) (cta d 0) <+: progEmits f.history (cta d 0) :=
    progEmits_take_prefix _ _ _
  have := hp.length_le; omega

/-- A CTA that has returned has issued all its emissions. -/
theorem pe_of_none {l : Launch Nat} {s : Config Nat} (inv : Inv (plan P (comp P)) l s) {d pid : Fin 2}
    (h : s.pc (cta d pid) = none) :
    progEmits s.history (cta d pid) = flat (ctaSteps P (comp P) d pid) := by
  have hc := inv.cursor (cta d pid)
  rw [h] at hc
  rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, he⟩
  · rw [plan_cta] at h0; cases h0
  · rw [plan_cta] at hpl; cases hpl; exact he

theorem flat_pre_le (d pid : Fin 2) :
    (flat (pre (comp P) d pid)).length + 2 ≤ (flat (ctaSteps P (comp P) d pid)).length := by
  simp only [ctaSteps, flat, List.flatMap_append, List.length_append]
  have := congrArg List.length (flat_main P d pid (first (comp P) d pid))
  simp only [flat] at this
  rw [this]; simp

/-- A CTA that has returned has passed its first grid wait, so CTA 0 of its rank has arrived. -/
theorem arrived_of_none {sched : Schedule} {init : DistState} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {d pid : Fin 2} (h : f.pc (cta d pid) = none) : 21 ≤ (progEmits f.history (cta d 0)).length := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  obtain ⟨-, -, -, -, -, -, h21⟩ := arrived_of_wait run (d := d) (pid := pid)
    (by rw [pe_of_none inv h]; exact flat_pre_le d pid)
  exact h21

end orders

/-! ## 5. The invariant -/

section inv
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- CTA 0 of rank `r` has run its exchange (cut 6). -/
def ExDone (P : Params) (s : Config Nat) (r : Fin 2) : Prop := 21 ≤ pos P (comp P) s r 0
/-- CTA 0 of rank `r` has run its scan (cut 12). -/
def ScDone (P : Params) (s : Config Nat) (r : Fin 2) : Prop := 41 ≤ pos P (comp P) s r 0
/-- CTA `(r, pid)` has run its writeback and returned. -/
def WbDone (s : Config Nat) (r pid : Fin 2) : Prop := s.pc (cta r pid) = none
/-- CTA `(d, pid)` has started the get of task `k`. -/
def Initiated (P : Params) (s : Config Nat) (d pid : Fin 2) (k : Nat) : Prop :=
  emitE (cta d pid) (.initiate (getT P d pid k)) ∈ progEmits s.history (cta d pid)
/-- Task `k`'s receive row of rank `d` holds its send row. -/
def RowOk (P : Params) (init σ : DistState) (d : Fin 2) (k : Nat) : Prop :=
  ∀ i < P.route.outSplits P.inSplits d.val k,
    σ.cell (recvCell d.val (P.localOff d.val k + i)) =
      init.cell (sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i))

/-- The index tables. -/
structure TabInv (P : Params) (s : Config Nat) : Prop where
  outs : ∀ r' : Fin 2, ExDone P s r' → ∀ d : Fin 2, ∀ k < P.nsplits, P.route.taskPeer k = r'.val →
    ReadsNat s.mem (outSplitsCell d.val k) (P.route.outSplits P.inSplits d.val k)
  srcs : ∀ r' : Fin 2, ExDone P s r' → ∀ d : Fin 2, ∀ k < P.nsplits, P.route.taskPeer k = r'.val →
    (∀ pid, k ∈ P.tasks d pid → ¬ WbDone s d pid) →
    ReadsNat s.mem (srcOffCell d.val k) (P.route.srcOff P.inOff d.val k)
  wbs : ∀ d pid, WbDone s d pid → ∀ k ∈ P.tasks d pid,
    ReadsNat s.mem (srcOffCell d.val k) (P.localOff d.val k)
  locs : ∀ d : Fin 2, ScDone P s d → ∀ k < P.nsplits,
    ReadsNat s.mem (localOffCell d.val k) (P.localOff d.val k)

/-- **The final-memory invariant.** -/
structure MemInv (P : Params) (init : DistState) (s : Config Nat) : Prop where
  frame : ∀ q, ¬ WrittenCell P q → s.mem.cell q = init.cell q
  vals : ∀ o ∈ s.pending, o.values = none
  recv : ∀ d pid k, k ∈ P.tasks d pid → Initiated P s d pid k →
    (∃ o ∈ s.pending, o.transfer = getT P d pid k) ∨ RowOk P init s.mem d k
  tab : TabInv P s

/-- The tables carry over a step that changes none of their cells and no position that matters. -/
theorem TabInv.transfer {s u : Config Nat} (ti : TabInv P s)
    (hcell : ∀ d : Fin 2, ∀ k, u.mem.cell (outSplitsCell d.val k) = s.mem.cell (outSplitsCell d.val k) ∧
      u.mem.cell (srcOffCell d.val k) = s.mem.cell (srcOffCell d.val k) ∧
      u.mem.cell (localOffCell d.val k) = s.mem.cell (localOffCell d.val k))
    (hex : ∀ r, ExDone P u r → ExDone P s r) (hsc : ∀ r, ScDone P u r → ScDone P s r)
    (hwb : ∀ r pid, WbDone u r pid ↔ WbDone s r pid) : TabInv P u where
  outs r' he d k hk hp := readsNat_of_eq (hcell d k).1 (ti.outs r' (hex r' he) d k hk hp)
  srcs r' he d k hk hp hn := readsNat_of_eq (hcell d k).2.1
    (ti.srcs r' (hex r' he) d k hk hp fun pid hkp hw => hn pid hkp ((hwb d pid).mpr hw))
  wbs d pid hw k hk := readsNat_of_eq (hcell d k).2.1 (ti.wbs d pid ((hwb d pid).mp hw) k hk)
  locs d hs k hk := readsNat_of_eq (hcell d k).2.2 (ti.locs d (hsc d hs) k hk)

theorem in_reads {init : DistState} (hpre : D2Pre P init) {σ : DistState}
    (hf : ∀ q, ¬ WrittenCell P q → σ.cell q = init.cell q) (s : Fin 2) (j : Nat) :
    ReadsNat σ ⟨.global s.val, "in_splits", j⟩ (P.inSplits s.val j) ∧
      ReadsNat σ ⟨.global s.val, "in_offset", j⟩ (P.inOff s.val j) := by
  refine ⟨readsNat_of_eq (hf _ (not_written_global j (by decide))) (hpre.1 s j).1,
    readsNat_of_eq (hf _ (not_written_global j (by decide))) (hpre.1 s j).2⟩

/-- The `(r, 0)` position of a CTA after a step of another agent. -/
theorem ne_cta {r pid r' pid' : Fin 2} (h : cta r pid = cta r' pid') : r = r' ∧ pid = pid' := by
  have := congrArg ctaOf h; simpa using this

/-! ### Segment steps -/

theorem memInv_seg {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched s)
    (mi : MemInv P init s) {a : Agent} {pc : Nat} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc)) (code : seg = ((d2Launch P (comp P) reach w).program a).segment pc)
    (success : seg.run s.mem = some mem) :
    MemInv P init { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((d2Launch P (comp P) reach w).program a).next pc s.mem).cursor } := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have hc := inv.cursor a
  rw [atPC] at hc
  obtain ⟨pl, hpl, hle, hpe0⟩ := hc
  obtain ⟨r, pid, rfl⟩ : ∃ r pid, a = cta r pid := by
    cases ha : ctaOf a with
    | none => rw [comp_lane ha] at hpl; cases hpl
    | some rp => exact ⟨rp.1, rp.2, ctaOf_eq_some ha⟩
  rw [plan_cta] at hpl; cases hpl
  dsimp only at hle hpe0
  change pc ≤ (ctaSteps P (comp P) r pid).length at hle
  change progEmits s.history (cta r pid) = flat ((ctaSteps P (comp P) r pid).take pc) at hpe0
  rw [seg_cta] at code; subst code
  set u : Config Nat := { s with
      mem := mem
      history := s.history ++ [.segment (cta r pid) ((segAt ⟨ctaSteps P (comp P) r pid, writeback P r pid⟩ pc).reads s.mem)
        ((segAt ⟨ctaSteps P (comp P) r pid, writeback P r pid⟩ pc).writes s.mem)]
      pc := Function.update s.pc (cta r pid) (((d2Launch P (comp P) reach w).program (cta r pid)).next pc s.mem).cursor }
    with hu
  have hpe : ∀ b, progEmits u.history b = progEmits s.history b := fun b => by
    simp [hu, progEmits]
  -- every other CTA keeps its position and its cursor
  have other : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) → u.pc (cta r' pid') = s.pc (cta r' pid') := by
    intro r' pid' hne
    simp only [hu]
    exact Function.update_of_ne (fun he => hne (ne_cta he)) _ _
  have opos : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) → pos P (comp P) u r' pid' = pos P (comp P) s r' pid' :=
    fun r' pid' hne => pos_frame (other r' pid' hne) (hpe _)
  have hpos_s : pos P (comp P) s r pid = 2 * (flat ((ctaSteps P (comp P) r pid).take pc)).length := by
    unfold pos; rw [atPC]; dsimp only; rw [hpe0]
  -- the new cursor of the CTA
  have hcur_lt : pc < (ctaSteps P (comp P) r pid).length →
      pos P (comp P) u r pid = 2 * (flat ((ctaSteps P (comp P) r pid).take pc)).length + 1 ∧
        u.pc (cta r pid) ≠ none := by
    intro hlt
    obtain ⟨st, hst⟩ : ∃ st, (ctaSteps P (comp P) r pid)[pc]? = some st := ⟨_, List.getElem?_eq_getElem hlt⟩
    have hpcu : u.pc (cta r pid) = some (.waiting st.head st.tail (fun _ => pc + 1)) := by
      simp only [hu, Function.update_self, cursor_cta, hst]
    refine ⟨?_, by rw [hpcu]; simp⟩
    unfold pos; rw [hpcu]; dsimp only; rw [hpe, hpe0]
  have hcur_eq : pc = (ctaSteps P (comp P) r pid).length → u.pc (cta r pid) = none := by
    intro he
    simp only [hu, Function.update_self, cursor_cta,
      List.getElem?_eq_none (by omega : (ctaSteps P (comp P) r pid).length ≤ pc)]
  have hpend : u.pending = s.pending := rfl
  -- frame of the recv part: the segment writes no receive row and no pending changes
  have recv_of : (∀ d : Fin 2, ∀ k i, u.mem.cell (recvCell d.val (P.localOff d.val k + i)) =
      s.mem.cell (recvCell d.val (P.localOff d.val k + i))) →
      ∀ d pid' k, k ∈ P.tasks d pid' → Initiated P u d pid' k →
        (∃ o ∈ u.pending, o.transfer = getT P d pid' k) ∨ RowOk P init u.mem d k := by
    intro hrc d pid' k hk hi
    rcases mi.recv d pid' k hk (by simpa [Initiated, hpe] using hi) with h | h
    · exact .inl h
    · exact .inr fun i hi => (hrc d k i).trans (h i hi)
  rcases seg_kinds r pid hle with ⟨hlt, hne, hrun⟩ | ⟨rfl, rfl, hsg⟩ | ⟨rfl, rfl, hsg⟩ | ⟨heq, hsg⟩
  · -- a segment that changes nothing
    rw [hrun, Option.some.injEq] at success
    have hmem : u.mem = s.mem := success.symm
    obtain ⟨hposu, hnn⟩ := hcur_lt hlt
    -- positions of CTA 0 cross no threshold
    have hx : pid = 0 → (flat ((ctaSteps P (comp P) r 0).take pc)).length ≠ 10 ∧
        (flat ((ctaSteps P (comp P) r 0).take pc)).length ≠ 20 := by
      rintro rfl
      obtain ⟨b5, b7, b11, b13⟩ := ft_bounds (P := P) r pc
      have h6 : pc ≠ 6 := fun h => hne ⟨rfl, .inl h⟩
      have h12 : pc ≠ 12 := fun h => hne ⟨rfl, .inr h⟩
      constructor <;> intro hv
      · by_cases h1 : pc ≤ 5
        · have := b5 h1; omega
        · have := b7 (by omega); omega
      · by_cases h1 : pc ≤ 11
        · by_cases h2 : pc ≤ 5
          · have := b5 h2; omega
          · have := b7 (by omega); have := b11 h1; omega
        · have := b13 (by omega); omega
    have hposeq : ∀ r', (pos P (comp P) u r' 0 = pos P (comp P) s r' 0) ∨
        (r' = r ∧ pid = 0 ∧ pos P (comp P) u r' 0 = pos P (comp P) s r' 0 + 1 ∧
          pos P (comp P) s r' 0 ≠ 20 ∧ pos P (comp P) s r' 0 ≠ 40) := by
      intro r'
      by_cases h : r' = r ∧ (0 : Fin 2) = pid
      · obtain ⟨rfl, rfl⟩ := h
        obtain ⟨h10, h20⟩ := hx rfl
        exact .inr ⟨rfl, rfl, by rw [hposu, hpos_s], by rw [hpos_s]; omega, by rw [hpos_s]; omega⟩
      · exact .inl (opos r' 0 h)
    refine ⟨fun q hq => by rw [hmem]; exact mi.frame q hq, by rw [hpend]; exact mi.vals,
      recv_of (fun d k i => by rw [hmem]), ?_⟩
    refine mi.tab.transfer (fun d k => ⟨by rw [hmem], by rw [hmem], by rw [hmem]⟩) (fun r' h => ?_)
      (fun r' h => ?_) (fun r' pid' => ?_)
    · unfold ExDone at h ⊢
      rcases hposeq r' with e | ⟨-, -, e, h1, -⟩ <;> omega
    · unfold ScDone at h ⊢
      rcases hposeq r' with e | ⟨-, -, e, -, h1⟩ <;> omega
    · unfold WbDone
      by_cases h : r' = r ∧ pid' = pid
      · obtain ⟨rfl, rfl⟩ := h
        rw [atPC]; simp [hnn]
      · rw [other r' pid' h]
  · -- the exchange of rank `r`
    rw [hsg] at success
    simp only [exchSeg, copySeg, Option.some.injEq] at success
    have hvis : ∀ q ∈ exW P r, ViewName.Visible (.cta ⟨r.val, [0]⟩) q := fun q hq => by
      obtain ⟨idx, -, hq | hq⟩ := hq <;> exact hq ▸ ViewName.visible_global _ _ _ _
    have hcell : ∀ q, u.mem.cell q = if q ∈ exW P r then s.mem.cell (exSrc P r q) else s.mem.cell q := by
      intro q
      show mem.cell q = _
      rw [← success]; exact copySeg_cell _ _ _ _ q hvis
    have h10 : (progEmits s.history (cta r 0)).length = 10 := by rw [hpe0]; exact (ftake r).2.1
    obtain ⟨hposu, hnn⟩ := hcur_lt (by have := len13 (P := P) r; omega)
    have hps : pos P (comp P) s r 0 = 20 := by rw [hpos_s, (ftake r).2.1]
    have hpu : pos P (comp P) u r 0 = 21 := by rw [hposu, (ftake r).2.1]
    -- no writeback of a cell this exchange writes has happened
    have nowb : ∀ d pid', WbDone s d pid' → False := by
      intro d pid' hw
      have h21 := arrived_of_none run hw
      have := k11_order hpre run (d := d) (by omega) r
      omega
    have hfr := mi.frame
    have hin := in_reads hpre hfr
    refine ⟨fun q hq => ?_, by rw [hpend]; exact mi.vals, recv_of (fun d k i => ?_), ?_⟩
    · rw [hcell, if_neg (fun h => hq (metaCell_written (exW_meta h)))]; exact hfr q hq
    · rw [hcell, if_neg]
      rintro ⟨idx, -, h | h⟩ <;> simp [recvCell, outSplitsCell, srcOffCell] at h
    · have hwb : ∀ r' pid', WbDone u r' pid' ↔ WbDone s r' pid' := by
        intro r' pid'
        unfold WbDone
        by_cases h : r' = r ∧ pid' = 0
        · obtain ⟨rfl, rfl⟩ := h; rw [atPC]; simp [hnn]
        · rw [other r' pid' h]
      refine ⟨fun r' he d k hk hp => ?_, fun r' he d k hk hp hn => ?_, fun d pid' hw => ?_,
        fun d hs k hk => ?_⟩
      · by_cases hr : r' = r
        · subst hr
          rw [ReadsNat, hcell, if_pos ((exW_out hk).mpr hp), exSrc_out]
          have := (hin r' (P.route.sendIdx d.val (P.route.taskExpert k))).1
          unfold ReadsNat at this
          rw [← hp] at this ⊢
          exact this
        · have hex : ExDone P s r' := by unfold ExDone at he ⊢; rw [← opos r' 0 (fun h => hr h.1)]; exact he
          rw [ReadsNat, hcell, if_neg (fun h => hr (Fin.ext ((exW_out hk).mp h ▸ hp).symm))]
          exact mi.tab.outs r' hex d k hk hp
      · by_cases hr : r' = r
        · subst hr
          rw [ReadsNat, hcell, if_pos ((exW_src hk).mpr hp), exSrc_src]
          have := (hin r' (P.route.sendIdx d.val (P.route.taskExpert k))).2
          unfold ReadsNat at this
          rw [← hp] at this ⊢
          exact this
        · have hex : ExDone P s r' := by unfold ExDone at he ⊢; rw [← opos r' 0 (fun h => hr h.1)]; exact he
          rw [ReadsNat, hcell, if_neg (fun h => hr (Fin.ext ((exW_src hk).mp h ▸ hp).symm))]
          exact mi.tab.srcs r' hex d k hk hp fun pid' hkp hw => hn pid' hkp ((hwb d pid').mpr hw)
      · exact (nowb d pid' ((hwb d pid').mp hw)).elim
      · have hsc : ScDone P s d := by
          unfold ScDone at hs ⊢
          by_cases hr : d = r
          · subst hr; omega
          · rw [← opos d 0 (fun h => hr h.1)]; exact hs
        rw [ReadsNat, hcell, if_neg]
        · exact mi.tab.locs d hsc k hk
        · rintro ⟨idx, -, h | h⟩ <;> simp [localOffCell, outSplitsCell, srcOffCell] at h
  · -- the scan of rank `r`
    rw [hsg] at success
    simp only [scanSeg, calcSeg, Option.some.injEq] at success
    have hvis : ∀ q ∈ scanW P r, ViewName.Visible (.cta ⟨r.val, [0]⟩) q := fun q hq => by
      obtain ⟨k, -, rfl⟩ := hq; exact ViewName.visible_global _ _ _ _
    have hcell : ∀ q, u.mem.cell q = if q ∈ scanW P r then scanVal r s.mem.cell q else s.mem.cell q := by
      intro q
      show mem.cell q = _
      rw [← success]; exact calcSeg_cell _ _ _ _ q hvis
    have h20 : (progEmits s.history (cta r 0)).length = 20 := by rw [hpe0]; exact (ftake r).2.2.2.2.1
    obtain ⟨hposu, hnn⟩ := hcur_lt (by have := len13 (P := P) r; omega)
    have hps : pos P (comp P) s r 0 = 40 := by rw [hpos_s, (ftake r).2.2.2.2.1]
    have hpu : pos P (comp P) u r 0 = 41 := by rw [hposu, (ftake r).2.2.2.2.1]
    have hfr := mi.frame
    have notScan : ∀ q, q.region ≠ ("local_split_offset" : RegionName) → u.mem.cell q = s.mem.cell q := by
      intro q hq; rw [hcell, if_neg]; rintro ⟨k, -, rfl⟩; exact hq rfl
    have hwb : ∀ r' pid', WbDone u r' pid' ↔ WbDone s r' pid' := by
      intro r' pid'
      unfold WbDone
      by_cases h : r' = r ∧ pid' = 0
      · obtain ⟨rfl, rfl⟩ := h; rw [atPC]; simp [hnn]
      · rw [other r' pid' h]
    refine ⟨fun q hq => ?_, by rw [hpend]; exact mi.vals,
      recv_of (fun d k i => notScan _ (by simp [recvCell])), ?_⟩
    · rw [hcell, if_neg]
      · exact hfr q hq
      · rintro ⟨k, -, rfl⟩; exact hq (metaCell_written (metaCell_loc r k))
    · have hexs : ∀ r', ExDone P u r' → ExDone P s r' := by
        intro r' he
        unfold ExDone at he ⊢
        by_cases hr : r' = r
        · subst hr; omega
        · rw [← opos r' 0 (fun h => hr h.1)]; exact he
      refine ⟨fun r' he d k hk hp => ?_, fun r' he d k hk hp hn => ?_, fun d pid' hw k hk => ?_,
        fun d hs k hk => ?_⟩
      · rw [ReadsNat, notScan _ (by simp [outSplitsCell])]; exact mi.tab.outs r' (hexs r' he) d k hk hp
      · rw [ReadsNat, notScan _ (by simp [srcOffCell])]
        exact mi.tab.srcs r' (hexs r' he) d k hk hp fun pid' hkp hw => hn pid' hkp ((hwb d pid').mpr hw)
      · rw [ReadsNat, notScan _ (by simp [srcOffCell])]; exact mi.tab.wbs d pid' ((hwb d pid').mp hw) k hk
      · by_cases hr : d = r
        · subst hr
          -- the scan reads the exchanged `out_splits`
          have hout : ∀ j < P.nsplits, ((s.mem.cell (outSplitsCell d.val j)).readAs .nat).getD 0 =
              P.route.outSplits P.inSplits d.val j := by
            intro j hj
            have hlt : P.route.taskPeer j < 2 := (P.route.task_decode hj).1
            have h12 := k11_order hpre run (d := d) (by omega) ⟨_, hlt⟩
            have hex : ExDone P s ⟨_, hlt⟩ := by
              unfold ExDone
              have := pos_ge inv ⟨_, hlt⟩ 0; omega
            have := mi.tab.outs ⟨_, hlt⟩ hex d j hj rfl
            unfold ReadsNat at this; rw [this]; rfl
          apply readsNat_of
          rw [hcell, if_pos ⟨k, hk, rfl⟩]
          simp only [scanVal, localOffCell, Params.localOff, Route.localOffSpec, if_pos (le_refl 1)]
          congr 1
          exact exclScan_congr fun j hj => hout j (by omega)
        · have hsc : ScDone P s d := by
            unfold ScDone at hs ⊢; rw [← opos d 0 (fun h => hr h.1)]; exact hs
          rw [ReadsNat, hcell, if_neg]
          · exact mi.tab.locs d hsc k hk
          · rintro ⟨k', -, h⟩
            simp only [localOffCell, Addr.mk.injEq, Space.global.injEq] at h
            exact hr (Fin.ext h.1)
  · -- the writeback of CTA `(r, pid)`
    rw [hsg] at success
    simp only [writeback, copySeg, Option.some.injEq] at success
    set W : Set Addr := {q | ∃ k ∈ P.tasks r pid, q = srcOffCell r.val k}
    have hvis : ∀ q ∈ W, ViewName.Visible (.cta ⟨r.val, [pid.val]⟩) q := fun q hq => by
      obtain ⟨k, -, rfl⟩ := hq; exact ViewName.visible_global _ _ _ _
    have hcell : ∀ q, u.mem.cell q = if q ∈ W then s.mem.cell ⟨q.space, "local_split_offset", q.offset⟩
        else s.mem.cell q := by
      intro q
      show mem.cell q = _
      rw [← success, copySeg_cell _ _ _ _ q hvis]
      by_cases h : q ∈ W <;> simp [h]
    have hnone : u.pc (cta r pid) = none := hcur_eq heq
    have hall : progEmits s.history (cta r pid) = flat (ctaSteps P (comp P) r pid) := by
      rw [hpe0, heq, List.take_length]
    -- CTA 0 of rank `r` has arrived, so it has run its scan
    obtain ⟨-, -, -, -, -, -, h21⟩ := arrived_of_wait run (d := r) (pid := pid)
      (by rw [hall]; exact flat_pre_le r pid)
    have hsc_s : ScDone P s r := by unfold ScDone; have := pos_ge inv r 0; omega
    have notW : ∀ q, q.region ≠ ("source_offset" : RegionName) → u.mem.cell q = s.mem.cell q := by
      intro q hq; rw [hcell, if_neg]; rintro ⟨k, -, rfl⟩; exact hq rfl
    have hposr : pid = 0 → pos P (comp P) s r 0 ≤ pos P (comp P) u r 0 := by
      rintro rfl
      unfold pos; rw [hnone, atPC]; dsimp only; unfold bnd; rw [hpe0]
      have := flat_take_mono (ctaSteps P (comp P) r 0) (le_of_eq heq)
      rw [List.take_length] at this; omega
    have hposs : pid = 0 → 41 ≤ pos P (comp P) s r 0 := by
      rintro rfl; exact hsc_s
    have hexs : ∀ r', ExDone P u r' → ExDone P s r' := by
      intro r' he
      unfold ExDone at he ⊢
      by_cases h : r' = r ∧ (0 : Fin 2) = pid
      · obtain ⟨rfl, rfl⟩ := h; have := hposs rfl; omega
      · rw [← opos r' 0 h]; exact he
    have hscs : ∀ r', ScDone P u r' → ScDone P s r' := by
      intro r' he
      unfold ScDone at he ⊢
      by_cases h : r' = r ∧ (0 : Fin 2) = pid
      · obtain ⟨rfl, rfl⟩ := h; exact hposs rfl
      · rw [← opos r' 0 h]; exact he
    have hwbs : ∀ r' pid', WbDone s r' pid' → WbDone u r' pid' := by
      intro r' pid' hw
      unfold WbDone at hw ⊢
      by_cases h : r' = r ∧ pid' = pid
      · obtain ⟨rfl, rfl⟩ := h; rw [atPC] at hw; cases hw
      · rw [other r' pid' h]; exact hw
    have hwbu : ∀ r' pid', WbDone u r' pid' → (r' = r ∧ pid' = pid) ∨ WbDone s r' pid' := by
      intro r' pid' hw
      by_cases h : r' = r ∧ pid' = pid
      · exact .inl h
      · right; unfold WbDone at hw ⊢; rw [← other r' pid' h]; exact hw
    have hfr := mi.frame
    refine ⟨fun q hq => ?_, by rw [hpend]; exact mi.vals,
      recv_of (fun d k i => notW _ (by simp [recvCell])), ?_⟩
    · rw [hcell, if_neg]
      · exact hfr q hq
      · rintro ⟨k, -, rfl⟩; exact hq (metaCell_written (metaCell_src r k))
    refine ⟨fun r' he d k hk hp => ?_, fun r' he d k hk hp hn => ?_, fun d pid' hw k hk => ?_,
      fun d hs k hk => ?_⟩
    · rw [ReadsNat, notW _ (by simp [outSplitsCell])]; exact mi.tab.outs r' (hexs r' he) d k hk hp
    · rw [ReadsNat, hcell, if_neg]
      · exact mi.tab.srcs r' (hexs r' he) d k hk hp fun pid' hkp hw => hn pid' hkp (hwbs d pid' hw)
      · rintro ⟨k', hk', he'⟩
        simp only [srcOffCell, Addr.mk.injEq, Space.global.injEq] at he'
        obtain ⟨hdr, -, rfl⟩ := he'
        have hdr' : d = r := Fin.ext hdr
        subst hdr'
        exact hn pid hk' hnone
    · rcases hwbu d pid' hw with ⟨rfl, rfl⟩ | hw'
      · rw [ReadsNat, hcell, if_pos ⟨k, hk, rfl⟩]
        exact mi.tab.locs d hsc_s k (mem_tasks_lt hk)
      · rw [ReadsNat, hcell, if_neg]
        · exact mi.tab.wbs d pid' hw' k hk
        · rintro ⟨k', hk', he'⟩
          simp only [srcOffCell, Addr.mk.injEq, Space.global.injEq] at he'
          obtain ⟨hdr, -, rfl⟩ := he'
          have hdr' : d = r := Fin.ext hdr
          subst hdr'
          have := tasks_ne hk hk'
          subst this
          unfold WbDone at hw'; rw [atPC] at hw'; cases hw'
    · rw [ReadsNat, notW _ (by simp [localOffCell])]; exact mi.tab.locs d (hscs d hs) k hk

/-! ### Groups -/

/-- What a group does to the pending transfers. -/
theorem fireGroup_pend {l : Launch Nat} {a : Agent} {m f : Machine} {xs vs}
    (g : FireGroup l a m xs f vs) :
    (∀ o ∈ m.pending, o ∈ f.pending) ∧
    (∀ o ∈ f.pending, o ∈ m.pending ∨
      ∃ x ∈ xs, x.event = .initiate o.transfer ∧ (o.transfer.nbi → o.values = none)) ∧
    (∀ x ∈ xs, ∀ t, x.event = .initiate t → ∃ o ∈ f.pending, o.transfer = t) := by
  induction g with
  | nil => exact ⟨fun o h => h, fun o h => .inl h, fun x h => by cases h⟩
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    obtain ⟨i1, i2, i3⟩ := ih
    -- the effect of `x` on the pending list
    have hx : (∀ o ∈ s.pending, o ∈ pending) ∧
        (∀ o ∈ pending, o ∈ s.pending ∨ (x.event = .initiate o.transfer ∧
          (o.transfer.nbi → o.values = none))) ∧
        (∀ t, x.event = .initiate t → ∃ o ∈ pending, o.transfer = t) := by
      cases fire with
      | initiate a' t _ =>
        refine ⟨fun o h => List.mem_cons_of_mem _ h, fun o h => ?_, fun t' ht => ?_⟩
        · rcases List.mem_cons.mp h with rfl | h
          · exact .inr ⟨rfl, fun hn => by dsimp only at hn ⊢; rw [if_pos hn]⟩
          · exact .inl h
        · simp only [Event.initiate.injEq] at ht; subst ht
          exact ⟨_, List.mem_cons_self .., rfl⟩
      | _ => exact ⟨fun o h => h, fun o h => .inl h, fun t ht => by cases ht⟩
    refine ⟨fun o h => i1 o (hx.1 o h), fun o h => ?_, fun y hy t ht => ?_⟩
    · rcases i2 o h with h' | ⟨y, hy, hye⟩
      · rcases hx.2.1 o h' with h'' | h''
        · exact .inl h''
        · exact .inr ⟨x, List.mem_cons_self .., h''⟩
      · exact .inr ⟨y, List.mem_cons_of_mem _ hy, hye⟩
    · rcases List.mem_cons.mp hy with rfl | hy
      · obtain ⟨o, ho, hot⟩ := hx.2.2 t ht
        exact ⟨o, i1 o ho, hot⟩
      · exact i3 y hy t ht

theorem fire_mem {init : DistState} {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched s)
    {a : Agent} {h : Emission} {t : List Emission} {k} {final : Machine} {values}
    (atPC : s.pc a = some (.waiting h t k))
    (events : FireGroup (d2Launch P (comp P) reach w) a s.toMachine (h :: t) final values)
    {q : Addr} (hq : ∀ d e, q ≠ flag d e) : final.mem.cell q = s.mem.cell q := by
  rcases group_cases run atPC with ⟨r, v, rfl, rfl, rfl⟩ | ⟨r, v, rfl, rfl, rfl⟩ | hno
  · obtain ⟨-, hmem, -⟩ := fireGroup_cas events
    rw [hmem]; exact w.read_other _ _ _ _ (hq _ _)
  · obtain ⟨-, hmem, -⟩ := fireGroup_cas events
    rw [hmem]; exact w.read_other _ _ _ _ (hq _ _)
  · obtain ⟨hmem, -⟩ := fireGroup_noPad events hno
    rw [hmem]

theorem fire_hist {l : Launch Nat} {a : Agent} {m f : Machine} {xs vs}
    (g : FireGroup l a m xs f vs) : f.history = m.history ++ xs.map (Occurrence.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => rw [ih]; simp

theorem memInv_fire {init : DistState} (_hpre : D2Pre P init) {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched s)
    (mi : MemInv P init s) {a : Agent} {h : Emission} {t : List Emission} {k} {final : Machine} {values}
    (atPC : s.pc a = some (.waiting h t k))
    (events : FireGroup (d2Launch P (comp P) reach w) a s.toMachine (h :: t) final values) :
    MemInv P init { final with pc := Function.update s.pc a (some (.ready (k values))) } := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have hc := inv.cursor a
  rw [atPC] at hc
  obtain ⟨pl, kk, st, hpl, hget, rfl, rfl, rfl, hpe0⟩ := hc
  obtain ⟨r, pid, rfl⟩ : ∃ r pid, a = cta r pid := by
    cases ha : ctaOf a with
    | none => rw [comp_lane ha] at hpl; cases hpl
    | some rp => exact ⟨rp.1, rp.2, ctaOf_eq_some ha⟩
  have hpl' := hpl
  rw [plan_cta] at hpl'; cases hpl'
  change (ctaSteps P (comp P) r pid)[kk]? = some st at hget
  change progEmits s.history (cta r pid) = flat ((ctaSteps P (comp P) r pid).take kk) at hpe0
  set u : Config Nat := { final with pc := Function.update s.pc (cta r pid) (some (.ready (kk + 1))) } with hu
  have hhist : u.history = s.history ++ (st.head :: st.tail).map (Occurrence.issued (cta r pid)) :=
    fire_hist events
  have hpe : ∀ b, progEmits u.history b = progEmits s.history b ++
      if cta r pid = b then st.head :: st.tail else [] := by
    intro b
    rw [hhist, progEmits_append]
    congr 1
    by_cases hb : cta r pid = b
    · subst hb; simp only [if_true]
      generalize st.head :: st.tail = xs
      induction xs with
      | nil => rfl
      | cons x xs ih => simp [progEmits] at ih ⊢; try exact ih
    · simp only [hb, if_false]
      generalize st.head :: st.tail = xs
      induction xs with
      | nil => rfl
      | cons x xs ih => simp [progEmits, hb] at ih ⊢; try exact ih
  have other : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) → u.pc (cta r' pid') = s.pc (cta r' pid') := by
    intro r' pid' hne
    exact Function.update_of_ne (fun he => hne (ne_cta he)) _ _
  have hpe_o : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) →
      progEmits u.history (cta r' pid') = progEmits s.history (cta r' pid') := by
    intro r' pid' hne
    rw [hpe, if_neg (fun he => hne (by obtain ⟨h1, h2⟩ := ne_cta he; exact ⟨h1.symm, h2.symm⟩)), List.append_nil]
  have opos : ∀ r' pid', ¬ (r' = r ∧ pid' = pid) → pos P (comp P) u r' pid' = pos P (comp P) s r' pid' :=
    fun r' pid' hne => pos_frame (other r' pid' hne) (hpe_o r' pid' hne)
  -- the firing CTA crosses no threshold
  have hkk : kk < (ctaSteps P (comp P) r pid).length := (List.getElem?_eq_some_iff.mp hget).1
  have hpos_s : pos P (comp P) s r pid = 2 * (flat ((ctaSteps P (comp P) r pid).take kk)).length + 1 := by
    unfold pos; rw [atPC]; dsimp only; rw [hpe0]
  have hpos_u : pos P (comp P) u r pid = 2 * (flat ((ctaSteps P (comp P) r pid).take (kk + 1))).length := by
    unfold pos
    simp only [hu, Function.update_self]
    rw [hpe, if_pos rfl, hpe0, PlanLaunch.flat_take_succ hget]
    rfl
  have cross : pid = 0 → (pos P (comp P) s r 0 < 21 → pos P (comp P) u r 0 < 21) ∧
      (pos P (comp P) s r 0 < 41 → pos P (comp P) u r 0 < 41) := by
    rintro rfl
    obtain ⟨b5, -, b11, -⟩ := ft_bounds (P := P) r kk
    obtain ⟨-, h6, -, -, h12, -⟩ := ftake (P := P) r
    rw [hpos_s, hpos_u]
    constructor <;> intro hlt
    · have hk5 : kk ≤ 5 := by
        by_contra hk
        have := flat_take_mono (ctaSteps P (comp P) r 0) (show 6 ≤ kk by omega); omega
      have := flat_take_mono (ctaSteps P (comp P) r 0) (show kk + 1 ≤ 6 by omega); omega
    · have hk11 : kk ≤ 11 := by
        by_contra hk
        have := flat_take_mono (ctaSteps P (comp P) r 0) (show 12 ≤ kk by omega); omega
      have := flat_take_mono (ctaSteps P (comp P) r 0) (show kk + 1 ≤ 12 by omega); omega
  have hexs : ∀ r', ExDone P u r' → ExDone P s r' := by
    intro r' he; unfold ExDone at he ⊢
    by_cases h : r' = r ∧ (0 : Fin 2) = pid
    · obtain ⟨rfl, rfl⟩ := h; by_contra hn; have := (cross rfl).1 (by omega); omega
    · rw [← opos r' 0 h]; exact he
  have hscs : ∀ r', ScDone P u r' → ScDone P s r' := by
    intro r' he; unfold ScDone at he ⊢
    by_cases h : r' = r ∧ (0 : Fin 2) = pid
    · obtain ⟨rfl, rfl⟩ := h; by_contra hn; have := (cross rfl).2 (by omega); omega
    · rw [← opos r' 0 h]; exact he
  have hwb : ∀ r' pid', WbDone u r' pid' ↔ WbDone s r' pid' := by
    intro r' pid'
    unfold WbDone
    by_cases h : r' = r ∧ pid' = pid
    · obtain ⟨rfl, rfl⟩ := h; rw [atPC]; simp [hu]
    · rw [other r' pid' h]
  -- memory: only flag words change
  have hmem : ∀ q, q.region ≠ ("signal_pad" : RegionName) → u.mem.cell q = s.mem.cell q := fun q hq =>
    fire_mem run atPC events (fun d e he => hq (by rw [he]; rfl))
  obtain ⟨pk, pn, pi⟩ := fireGroup_pend events
  -- the group's initiations are gets
  have hgets : ∀ x ∈ st.head :: st.tail, ∀ tr, x.event = .initiate tr → ∃ j, tr = getT P r pid j := by
    intro x hx tr htr
    obtain ⟨r', pid', j, hb, -, -, htj⟩ := plan_initiate (comp_structural P) hpl
      (List.mem_of_getElem? hget) (show x ∈ st.emits from hx) htr
    obtain ⟨rfl, rfl⟩ := ne_cta hb
    exact ⟨j, htj⟩
  refine ⟨fun q hq => ?_, fun o ho => ?_, fun d pid' j hj hi => ?_, ?_⟩
  · show final.mem.cell q = _
    rw [fire_mem run atPC events (fun d e he => hq (by rw [he]; exact metaCell_written (metaCell_flag d e)))]
    exact mi.frame q hq
  · rcases pn o ho with h' | ⟨x, hx, hxe, hv⟩
    · exact mi.vals o h'
    · obtain ⟨j, htj⟩ := hgets x hx _ hxe
      exact hv (by rw [htj]; rfl)
  · have hrow : ∀ i, u.mem.cell (recvCell d.val (P.localOff d.val j + i)) =
        s.mem.cell (recvCell d.val (P.localOff d.val j + i)) := fun i => hmem _ (by simp [recvCell])
    by_cases hold : Initiated P s d pid' j
    · rcases mi.recv d pid' j hj hold with ⟨o, ho, hot⟩ | hrow'
      · exact .inl ⟨o, pk o ho, hot⟩
      · exact .inr fun i hi => (hrow i).trans (hrow' i hi)
    · -- the group started it
      unfold Initiated at hi hold
      rw [hpe] at hi
      rcases List.mem_append.mp hi with h' | h'
      · exact absurd h' hold
      · split at h'
        · obtain ⟨o, ho, hot⟩ := pi _ h' _ rfl
          exact .inl ⟨o, ho, hot⟩
        · cases h'
  · exact mi.tab.transfer (fun d j => ⟨hmem _ (by simp [outSplitsCell]), hmem _ (by simp [srcOffCell]),
      hmem _ (by simp [localOffCell])⟩) hexs hscs hwb

/-! ### Deliveries -/

theorem foldl_put_unique (L : List (Addr × MemCell)) (σ : DistState) (q : Addr) (v : MemCell)
    (hv : ∀ x ∈ L, x.1 = q → x.2 = v) (hm : ∃ x ∈ L, x.1 = q) :
    (L.foldl (fun acc (x : Addr × MemCell) => w.put acc x.1 x.2) σ).cell q = v := by
  induction L generalizing σ with
  | nil => simp at hm
  | cons x L ih =>
    simp only [List.foldl_cons]
    by_cases hL : ∃ y ∈ L, y.1 = q
    · exact ih _ (fun y hy => hv y (List.mem_cons_of_mem _ hy)) hL
    · push Not at hL
      rw [foldl_put_other (w := w) L _ q hL]
      have hx : x.1 = q := by
        obtain ⟨y, hy, hyq⟩ := hm
        rcases List.mem_cons.mp hy with rfl | hy
        · exact hyq
        · exact absurd hyq (hL y hy)
      rw [← hx, w.read_same]; exact hv x (List.mem_cons_self ..) hx

theorem memInv_deliver {init : DistState} {sched : Schedule} {s : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched s)
    (mi : MemInv P init s) {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (outstanding : s.pending = pre ++ o :: post) (bound : o.transfer.completion = some b) :
    MemInv P init { s with
      mem := deliverMemory (d2Launch P (comp P) reach w).cells s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hoin : o ∈ s.pending := by rw [outstanding]; simp
  obtain ⟨r, pid, j, x, hj, -, htr, -, -⟩ := pending_classify (comp_structural P) run hoin
  rw [htr] at bound
  simp only [getT, Option.some.injEq] at bound
  subst bound
  have hval := mi.vals o hoin
  set u : Config Nat := { s with
      mem := deliverMemory (d2Launch P (comp P) reach w).cells s.toMachine o
        ⟨.delivered (cta r pid), .add, 1, .shmem .release⟩ old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } with hu
  have hpe : ∀ b, progEmits u.history b = progEmits s.history b := fun b => by
    simp [hu, progEmits]
  -- the copied cells
  have hcopy : u.mem = ((o.transfer.dst.zip (o.transfer.src.map s.mem.cell)).foldl
      (fun acc (x : Addr × MemCell) => w.put acc x.1 x.2) s.mem) := by
    simp only [hu, deliverMemory, bumpMem, hval, Option.getD_none]; rfl
  have hout : ∀ q, q ∉ o.transfer.dst → u.mem.cell q = s.mem.cell q := by
    intro q hq
    rw [hcopy, foldl_put_other]
    intro y hy he
    exact hq (he ▸ (List.of_mem_zip hy).1)
  have hrow : ∀ i < P.route.outSplits P.inSplits r.val j,
      u.mem.cell (recvCell r.val (P.localOff r.val j + i)) =
        s.mem.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i)) := by
    intro i hi
    rw [hcopy, htr]
    have hz : (getT P r pid j).dst.zip ((getT P r pid j).src.map s.mem.cell) =
        (List.range (P.route.outSplits P.inSplits r.val j)).map fun i =>
          (recvCell r.val (P.localOff r.val j + i),
            s.mem.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i))) := by
      simp only [getT, List.map_map, List.zip_map']; rfl
    rw [hz]
    apply foldl_put_unique
    · intro y hy hyq
      simp only [List.mem_map, List.mem_range] at hy
      obtain ⟨i', -, rfl⟩ := hy
      simp only [recvCell, Addr.mk.injEq] at hyq
      have : i' = i := by omega
      subst this; rfl
    · exact ⟨_, List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩, rfl⟩
  have send_init : ∀ i, s.mem.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i)) =
      init.cell (sendCell (P.route.taskPeer j) (P.route.srcOff P.inOff r.val j + i)) :=
    fun i => mi.frame _ (not_written_global _ (by decide))
  have hdst : ∀ q ∈ o.transfer.dst, WrittenCell P q := by
    intro q hq
    rw [htr] at hq
    simp only [getT, List.mem_map, List.mem_range] at hq
    obtain ⟨i, hi, rfl⟩ := hq
    exact .inr ⟨r, j, mem_tasks_lt hj, i, hi, rfl⟩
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
    · obtain ⟨rfl, rfl, rfl⟩ := hsame
      exact .inr fun i hi => (hrow i hi).trans (send_init i)
    · -- another get: its row is not this delivery's
      have hnot : ∀ i < P.route.outSplits P.inSplits d.val k,
          recvCell d.val (P.localOff d.val k + i) ∉ o.transfer.dst := by
        intro i hi hd
        rw [htr] at hd
        have hd' : recvCell d.val (P.localOff d.val k + i) ∈ (getT P d pid' k).dst := by
          simp only [getT, List.mem_map, List.mem_range]; exact ⟨i, hi, rfl⟩
        obtain ⟨h1, h2, h3⟩ := getT_inj hk hj hd' hd
        exact hsame ⟨h1, h2, h3⟩
      rcases mi.recv d pid' k hk hi' with ⟨o', ho', hot⟩ | hrow'
      · rw [outstanding] at ho'
        simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with h | rfl | h
        · exact .inl ⟨o', by show o' ∈ pre ++ post; simp [h], hot⟩
        · right
          intro i hi
          exfalso
          exact hnot i hi (by rw [hot]; simp only [getT, List.mem_map, List.mem_range]; exact ⟨i, hi, rfl⟩)
        · exact .inl ⟨o', by show o' ∈ pre ++ post; simp [h], hot⟩
      · exact .inr fun i hi => (hout _ (hnot i hi)).trans (hrow' i hi)
  · refine mi.tab.transfer (fun d k => ⟨hout _ ?_, hout _ ?_, hout _ ?_⟩) (fun r' h => ?_) (fun r' h => ?_)
      (fun r' pid' => Iff.rfl)
    · intro hq; have := hdst _ hq; rw [htr] at hq; simp [getT, recvCell, outSplitsCell] at hq
    · intro hq; rw [htr] at hq; simp [getT, recvCell, srcOffCell] at hq
    · intro hq; rw [htr] at hq; simp [getT, recvCell, localOffCell] at hq
    · unfold ExDone at h ⊢; rwa [pos_frame (u := u) (s := s) rfl (hpe _)] at h
    · unfold ScDone at h ⊢; rwa [pos_frame (u := u) (s := s) rfl (hpe _)] at h

/-! ### Runs -/

theorem memInv_step {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {s u : Config Nat} {c : Choice}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched s)
    (mi : MemInv P init s) (mv : step (d2Launch P (comp P) reach w) s c u) : MemInv P init u := by
  cases mv with
  | segment atPC code _ access success => exact memInv_seg hpre run mi atPC code success
  | fire atPC _ events => exact memInv_fire hpre run mi atPC events
  | deliver outstanding bound => exact memInv_deliver run mi outstanding bound

theorem memInv_init {init : DistState} :
    MemInv P init ((d2Launch P (comp P) reach w).initial init) := by
  have hpc : ∀ r pid, ((d2Launch P (comp P) reach w).initial init).pc (cta r pid) = some (.ready 0) := by
    intro r pid
    simp [Launch.initial, d2Launch, planLaunch, plan_cta]
  have hpos : ∀ r pid, pos P (comp P) ((d2Launch P (comp P) reach w).initial init) r pid = 0 := by
    intro r pid; unfold pos; rw [hpc]; simp [Launch.initial, progEmits]
  refine ⟨fun q _ => rfl, fun o ho => by simp [Launch.initial] at ho, fun d pid k _ hi => ?_, ?_⟩
  · simp [Initiated, Launch.initial, progEmits] at hi
  · refine ⟨fun r' he => ?_, fun r' he => ?_, fun d pid hw => ?_, fun d hs => ?_⟩
    · unfold ExDone at he; rw [hpos] at he; omega
    · unfold ExDone at he; rw [hpos] at he; omega
    · unfold WbDone at hw; rw [hpc] at hw; cases hw
    · unfold ScDone at hs; rw [hpos] at hs; omega

theorem memInv_run {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f) :
    MemInv P init f := by
  have go : ∀ {s u : Config Nat} {cs}, Run (d2Launch P (comp P) reach w) s cs u →
      ∀ {sched0}, Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched0 s →
      MemInv P init s → MemInv P init u := by
    intro s u cs r
    induction r with
    | nil => exact fun _ h => h
    | cons first _ ih => exact fun r0 h => ih (run_snoc r0 first) (memInv_step hpre r0 h first)
  exact go run (.nil _) memInv_init

end inv

/-! ## 6. The final memory, the data contract and `Headline` -/

section final
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

/-- **The final memory.** Every completed run from a `D2Pre` state ends in the `Postcondition`. -/
theorem final_post {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (hc : Complete f) : Postcondition P init f := by
  have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
  have mi := memInv_run hpre run
  -- nothing is pending: every pending transfer is a get with a completion
  have hnil : f.pending = [] := by
    rcases hpend : f.pending with _ | ⟨o, rest⟩
    · rfl
    · exfalso
      have ho : o ∈ f.pending := by rw [hpend]; simp
      obtain ⟨r, pid, j, x, -, -, htr, -, -⟩ := pending_classify (comp_structural P) run ho
      have := hc.2 o ho
      rw [htr] at this; simp [getT] at this
  have hdone : ∀ r pid, WbDone f r pid := fun r pid => hc.1 _
  have hpos : ∀ r, 42 ≤ pos P (comp P) f r 0 := by
    intro r; unfold pos; rw [hdone r 0]; dsimp only; unfold bnd
    have := flat_all_ge (P := P) r; omega
  refine postcondition_of P ?_ ?_ ?_
  · intro d k hk i hi
    obtain ⟨pid, hkp⟩ : ∃ pid, k ∈ P.tasks d pid := by
      rcases (tasks_cover P d k).mpr hk with h | h
      · exact ⟨0, h⟩
      · exact ⟨1, h⟩
    have hini : Initiated P f d pid k := by
      unfold Initiated
      rw [pe_of_none inv (hdone d pid)]
      simp only [ctaSteps, flat, List.flatMap_append, List.mem_append]
      right
      have := flat_main P d pid (first (comp P) d pid)
      simp only [flat] at this
      rw [this]
      simp only [List.mem_cons, List.mem_append, List.mem_map]
      exact .inr (.inr (.inl ⟨k, hkp, rfl⟩))
    rcases mi.recv d pid k hkp hini with ⟨o, ho, -⟩ | hrow
    · rw [hnil] at ho; cases ho
    · exact hrow i hi
  · intro d k hk
    obtain ⟨pid, hkp⟩ : ∃ pid, k ∈ P.tasks d pid := by
      rcases (tasks_cover P d k).mpr hk with h | h
      · exact ⟨0, h⟩
      · exact ⟨1, h⟩
    have hlt : P.route.taskPeer k < 2 := (P.route.task_decode hk).1
    refine ⟨mi.tab.outs ⟨_, hlt⟩ (by unfold ExDone; have := hpos ⟨_, hlt⟩; omega) d k hk rfl,
      mi.tab.wbs d pid (hdone d pid) k hkp,
      mi.tab.locs d (by unfold ScDone; have := hpos d; omega) k hk⟩
  · exact mi.frame

/-- A component write is an access that writes the cell. -/
theorem occWrites_access {o : Occurrence} {q : Addr} (h : OccWrites o q) :
    ∃ k mo, o.access q k mo ∧ k.writes := by
  rcases h with ⟨a, rs, ws, rfl, hq⟩ | ⟨x, k, mo, hx, hacc, hk⟩
  · exact ⟨.store, .plain, hq, rfl⟩
  · refine ⟨k, mo, ?_, by cases k <;> simp_all [AccessKind.writes]⟩
    cases o with
    | segment => simp [Occurrence.event?] at hx
    | issued b y =>
      simp only [Occurrence.event?, Option.some.injEq] at hx; subst hx; exact hacc
    | delivered a t st =>
      simp only [Occurrence.event?, Option.some.injEq] at hx; subst hx; exact hacc

/-- **The component's data contract.** -/
theorem comp_dataContract {init : DistState} (hpre : D2Pre P init) :
    DataContract (d2Launch P (comp P) reach w) P init := by
  intro sched f run r j hj
  refine ⟨fun i q hq hcw => ?_, fun hlen => ?_⟩
  · obtain ⟨o, ho, hw, hown⟩ := hcw
    obtain ⟨k, mo, hacc, hk⟩ := occWrites_access hw
    exact (comp_behaves P reach w).before init hpre sched f run i o q k mo ho ⟨o, ho, hown⟩ hacc r hq
      (.inl hk) j hj
  · have inv := plan_inv (plan_ok P (comp P) (comp_sound P)) run
    have mi := memInv_run hpre run
    have h21 : 21 ≤ (progEmits f.history (cta r 0)).length := by
      have := arrived_of_first run hj
      rwa [← hlen, List.take_length] at this
    intro k hk
    have hlt : P.route.taskPeer k < 2 := (P.route.task_decode hk).1
    have h12 := k11_order hpre run (d := r) (by omega) ⟨_, hlt⟩
    have hex : ExDone P f ⟨_, hlt⟩ := by unfold ExDone; have := pos_ge inv ⟨_, hlt⟩ 0; omega
    -- no CTA of rank `r` has passed its first grid wait yet
    have nowb : ∀ pid, ¬ WbDone f r pid := by
      intro pid hw
      have inv' := inv
      obtain ⟨wt, hwt, j₀, hj₀, hfa, hwe, -⟩ := arrived_of_wait run (d := r) (pid := pid)
        (by rw [pe_of_none inv' hw]; exact flat_pre_le r pid)
      have hjj : j₀ = j := by
        rcases Nat.lt_trichotomy j₀ j with h | h | h
        · exact absurd hfa.1 (hj.2 j₀ h)
        · exact h
        · exact absurd hj.1 (hfa.2 j h)
      subst hjj
      omega
    refine ⟨mi.tab.outs ⟨_, hlt⟩ hex r k hk rfl, mi.tab.srcs ⟨_, hlt⟩ hex r k hk rfl
      (fun pid _ => nowb pid), mi.tab.locs r ?_ k hk⟩
    unfold ScDone; have := pos_ge inv r 0; omega

/-- **`Headline` for the collapsed component** (threads collapsed: no refinement theorem to a
per-thread model, K11's serial order assumed, #1507). -/
theorem headline (P : Params) (reach : ShmemReach) (w : CellWrites) : Headline P (comp P) reach w := by
  intro init hpre
  have hb := comp_behaves P reach w
  exact ⟨⟨⟨d2_sound P (comp P) (comp_sound P) reach w, d2_drf hb init hpre, d2_noFault hb init hpre⟩,
      fun sched f run hc => final_post hpre run hc⟩,
    d2_completes hb init hpre, d2_canComplete hb init hpre, comp_dataContract hpre⟩

/-- **A completed run of the instance `P1`** (one expert per rank, every split `1`, every offset
`0`): from a `D2Pre` state, a completed race-free run exists, and it ends in the
`Postcondition`. -/
theorem p1_headline (reach : ShmemReach) (w : CellWrites) (σ : DistState) :
    ∃ init sched final, D2Pre P1 init ∧
      Run (d2Launch P1 (comp P1) reach w) ((d2Launch P1 (comp P1) reach w).initial init) sched final ∧
      Complete final ∧ ¬ DataRace (d2Launch P1 (comp P1) reach w) final.history ∧
      Postcondition P1 init final := by
  obtain ⟨init, h⟩ := FixedPartWitness.d2Pre_sat P1 σ
  obtain ⟨⟨-, hpost⟩, ⟨sched, final, hr, hc, hd⟩, -, -⟩ := headline P1 reach w init h
  exact ⟨init, sched, final, h, hr, hc, hd, hpost sched final hr hc⟩

end final

#axiomsClean seg_kinds
#axiomsClean k11_order
#axiomsClean arrived_of_wait
#axiomsClean memInv_seg
#axiomsClean memInv_fire
#axiomsClean memInv_deliver
#axiomsClean memInv_run
#axiomsClean final_post
#axiomsClean comp_dataContract
#axiomsClean headline
#axiomsClean p1_headline
#print_trust_assumptions headline
#print_trust_assumptions p1_headline

end VeriTile.Bench.AllToAllVdev2DOffset.FinalMemory

#stmtSurfaceSubset VeriTile.Bench.AllToAllVdev2DOffset.FinalMemory.headline ⊆
  [VeriTile.Bench.AllToAllVdev2DOffset.Collapsed.comp,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Headline,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Params, VeriTile.Dist.CellWrites,
   VeriTile.Dist.ShmemReach]
