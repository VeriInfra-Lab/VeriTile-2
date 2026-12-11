import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPartWitness
import VeriTile.Dist.Frontend.TritonDist.LanguageExtra

/-! # D2 (#184), step 2b: the SIMT-region component with the threads collapsed

Owner decision 2026-12-11 (list 4, item 7), recorded on #184: option (a′), "threads collapsed".
The SIMT-region threads of CTA 0 are one agent, `cta r 0`, whose program runs the metadata
phase of V1 (`pid == 0`, D2:242–268, repaired cw variant; D2:1–291 are byte-identical in the
pinned and the cw file) in K11's serial order:

1. K11, first call (D2:243): `barrier_all_intra_node_atomic_cas_block(rank, rank, world_size,
   barrier_ptr)`. In the collapsed order, first the publications of threads `t = 0, 1`
   (`atomic_cas(symm_at(flags + rank, t), 0, 1, "sys", "release")` until it reads `0`: a CAS
   group, wait for word `flags[rank]` of rank `t` to be `0`, then set it to `1`), then their
   consumptions (`atomic_cas(flags + t, 1, 0, "sys", "acquire")` until it reads `1`), then the
   helper's closing `__syncthreads()`, lowered as the frontend lowers a whole-CTA barrier
   (`LanguageExtra.Barrier.events`, one participant: the collapsed CTA).
2. The exchange (D2:246–256, `has_input_off = True`, so D2:165–174 is skipped; the region
   D2:179–197): one segment that stores, for every `idx < nsplits`, `in_splits[ld_idx]` and
   `in_offset[ld_idx]` into `out_splits[dst_offset]` and `source_offset[dst_offset]` of rank
   `peer` (`exchSeg`). It is the segment before K11's second call.
3. K11, second call (D2:199), as in 1, with the barrier's second round.
4. The scan (D2:260–268, `MAJOR_ALIGN ≤ 1`): one segment that writes the flat exclusive scan of
   `out_splits` into `local_split_offset` (`scanSeg`). It is `cta0Last`, the segment before
   CTA 0's first grid arrival.

The A14 handoffs around the SIMT regions (`ctaEntry`/`ctaExit`, `threadEntry`/`threadExit`)
collapse to program order. **There is no refinement theorem** from this program to a
per-thread model (per-thread modelling: #1507, batch:later), and K11's serial order
(publications of threads 0 and 1, then their consumptions) is **assumed**, not derived.

Words: `flag d s` is word `flags[s]` of rank `d` (`signal_pad_ptr + s` on rank `d`,
D2:237 `barrier_ptr = signal_pad_ptr`). Rank `r` publishes into `flag t r` and consumes
`flag r t`.

**Proved here (`comp_structural`).** The component is `Meta.Structural`: footprint-sound
segments of CTA 0, CAS-shaped groups, no grid-counter event, no `delivered` write, no transfer,
and barrier discipline of CTA 0's whole prefix under the roster `[cta r 0]` of its own
`phase (cta r 0) 0` barrier. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Collapsed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart
attribute [local instance] Classical.propDecidable

/-! ## 1. A computing segment -/

/-- The memory of CTA `c` after it sets every visible cell `p ∈ W` to `val σ.cell p`. -/
noncomputable def calcMem (c : Cta) (W : Set Addr) (val : (Addr → MemCell) → Addr → MemCell)
    (σ : DistState) : RegionName → Nat → MemCell :=
  fun n i => if ViewName.address (.cta c) n i ∈ W then val σ.cell (ViewName.address (.cta c) n i)
    else (σ.view (.cta c)).mem n i

/-- CTA `c` reads `R` and sets every cell `p ∈ W` to `val σ.cell p` (plain loads and stores
without events). -/
noncomputable def calcSeg (c : Cta) (R W : Set Addr) (val : (Addr → MemCell) → Addr → MemCell) :
    Segment where
  agent := .cta c
  run σ := some (σ.setView (.cta c) { σ.view (.cta c) with mem := calcMem c W val σ })
  reads _ := R
  writes _ := W

theorem calcSeg_cell (c : Cta) (W : Set Addr) (val : (Addr → MemCell) → Addr → MemCell)
    (σ : DistState) (p : Addr) (hW : ∀ q ∈ W, ViewName.Visible (.cta c) q) :
    (σ.setView (.cta c) { σ.view (.cta c) with mem := calcMem c W val σ }).cell p =
      if p ∈ W then val σ.cell p else σ.cell p := by
  rw [cell_setView_cta]
  split
  · rename_i hv
    simp only [calcMem, ViewName.address_name]
    split
    · rfl
    · exact DistState.subView_mem_visible σ rfl p hv
  · rename_i hv
    rw [if_neg (fun hp => hv (hW p hp))]

-- The next three lemmas repeat private helpers of `PlanLaunch` (`copySeg_footprintSound`).
private theorem blockState_eq_of_fields {x y : BlockState}
    (hm : x.mem = y.mem) (hr : x.regs = y.regs) (hp : x.pids = y.pids)
    (hu : x.undef = y.undef) (hn : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases hm; cases hr; cases hp; cases hu; cases hn; rfl

private theorem sameLocal_setView_self (σ : DistState) (c : Cta) (m : RegionName → Nat → MemCell) :
    DistState.SameLocal (.cta c) σ (σ.setView (.cta c) { σ.view (.cta c) with mem := m }) := by
  let b : BlockState := { σ.view (.cta c) with mem := m }
  change { σ.subView (.cta c) with mem := ((σ.setSubView (.cta c) b).subView (.cta c)).mem } =
    (σ.setSubView (.cta c) b).subView (.cta c)
  rw [DistState.subView_setSubView σ (a := .cta c) (c := c) rfl b]
  have hpids : (σ.subView (.cta c)).pids = DistState.programIds c.pid :=
    DistState.subView_pids σ (a := .cta c) (c := c) rfl
  exact blockState_eq_of_fields rfl rfl hpids rfl rfl

private theorem sameLocal_setView_other (σ : DistState) (c : Cta) (b : BlockState)
    (a : Agent) (hne : a ≠ .cta c) :
    DistState.SameLocal a σ (σ.setView (.cta c) b) := by
  have hctx : (σ.setSubView (.cta c) b).context a = σ.context a :=
    DistState.context_setSubView_ne σ (a := .cta c) (t := a) hne b
  cases a with
  | rank _ => rfl
  | cta c' =>
    change { σ.subView (.cta c') with mem := ((σ.setSubView (.cta c) b).subView (.cta c')).mem } =
      (σ.setSubView (.cta c) b).subView (.cta c')
    have hp1 := DistState.subView_pids σ (a := .cta c') (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.cta c) b) (a := .cta c') (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | group c' g =>
    change { σ.subView (.group c' g) with mem := ((σ.setSubView (.cta c) b).subView (.group c' g)).mem } =
      (σ.setSubView (.cta c) b).subView (.group c' g)
    have hp1 := DistState.subView_pids σ (a := .group c' g) (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.cta c) b) (a := .group c' g) (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm
  | thread c' g t =>
    change { σ.subView (.thread c' g t) with mem := ((σ.setSubView (.cta c) b).subView (.thread c' g t)).mem } =
      (σ.setSubView (.cta c) b).subView (.thread c' g t)
    have hp1 := DistState.subView_pids σ (a := .thread c' g t) (c := c') rfl
    have hp2 := DistState.subView_pids (σ.setSubView (.cta c) b) (a := .thread c' g t) (c := c') rfl
    exact blockState_eq_of_fields rfl
      (congrArg (fun x => x.regs) hctx).symm (hp1.trans hp2.symm)
      (congrArg (fun x => x.undef) hctx).symm (congrArg (fun x => x.numPids) hctx).symm

private theorem sameLocal_setView_pair (σ₁ σ₂ : DistState) (c : Cta)
    (m₁ m₂ : RegionName → Nat → MemCell) (hloc : DistState.SameLocal (.cta c) σ₁ σ₂) :
    DistState.SameLocal (.cta c)
      (σ₁.setView (.cta c) { σ₁.view (.cta c) with mem := m₁ })
      (σ₂.setView (.cta c) { σ₂.view (.cta c) with mem := m₂ }) := by
  have h1 := sameLocal_setView_self σ₁ c m₁
  have h2 := sameLocal_setView_self σ₂ c m₂
  unfold DistState.SameLocal at h1 h2 hloc ⊢
  have hm1 := congrArg (fun b => { b with mem := ((σ₂.setView (.cta c) { σ₂.view (.cta c) with mem := m₂ }).view (.cta c)).mem }) h1
  have hml := congrArg (fun b => { b with mem := ((σ₂.setView (.cta c) { σ₂.view (.cta c) with mem := m₂ }).view (.cta c)).mem }) hloc
  exact hm1.symm.trans (hml.trans h2)

theorem within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- A computing segment is footprint-sound when every written cell is visible and its new
value depends only on the read cells. -/
theorem calcSeg_footprintSound (c : Cta) (R W : Set Addr) (val : (Addr → MemCell) → Addr → MemCell)
    (hW : ∀ q ∈ W, ViewName.Visible (.cta c) q)
    (hval : ∀ f g : Addr → MemCell, (∀ p ∈ R, f p = g p) → ∀ q ∈ W, val f q = val g q) :
    (calcSeg c R W val).FootprintSound where
  frame σ σ' h p hp := by
    cases h
    have hp' : p ∉ W := hp
    rw [calcSeg_cell c W val σ p hW, if_neg hp']
  confined σ σ' h := by
    cases h
    exact ⟨⟨_, rfl⟩, fun a ha _ => sameLocal_setView_other σ c _ a
      (fun he => ha (he ▸ within_refl _))⟩
  reads_determine σ₁ σ₂ hagree hloc := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    cases h
    refine ⟨_, rfl, fun p hp => ?_, sameLocal_setView_pair σ₁ σ₂ c _ _ hloc⟩
    have hp' : p ∈ W := hp
    rw [calcSeg_cell c W val σ₁ p hW, calcSeg_cell c W val σ₂ p hW, if_pos hp', if_pos hp']
    exact hval _ _ (fun q hq => hagree q hq) p hp'

/-! ## 2. The component -/

/-- Word `flags[s]` of rank `d`. -/
def flag (d s : Fin 2) : Addr := ⟨.global d.val, "signal_pad", s.val⟩

/-- Thread `t`'s publication in K11 (common_ops.py:162–163): wait for `flags[r]` of rank `t`
to be `0`, then set it to `1` with release. -/
def pubE (r t : Fin 2) : Emission := emitE (cta r 0) (.wait (.word (flag t r)) .eq 0 (.atomic .sys .relaxed))
def pubS (r t : Fin 2) : Emission := emitE (cta r 0) (.bump ⟨.word (flag t r), .set, 1, .atomic .sys .release⟩)
/-- Thread `t`'s consumption in K11 (common_ops.py:164–166): wait for the local `flags[t]` to
be `1` with acquire, then set it to `0`. -/
def conE (r t : Fin 2) : Emission := emitE (cta r 0) (.wait (.word (flag r t)) .eq 1 (.atomic .sys .acquire))
def conS (r t : Fin 2) : Emission := emitE (cta r 0) (.bump ⟨.word (flag r t), .set, 0, .atomic .sys .relaxed⟩)

/-- The barrier object of the collapsed CTA 0 of rank `r` (`__syncthreads()`). -/
def ctaBar (r : Fin 2) : Counter := .phase ⟨r.val, [0]⟩ 0

/-- Round `n` of the collapsed CTA's `__syncthreads()`, as the frontend lowers a whole-CTA
barrier with one participant. -/
def barEvs (r : Fin 2) (n : Nat) : List Event :=
  VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events ⟨⟨r.val, [0]⟩, ⟨n, 1⟩⟩

/-- One K11 call of CTA 0 of rank `r` in the collapsed serial order: the publications of
threads 0 and 1, their consumptions, the closing barrier (round `n`). `seg` is the segment
before the first publication. -/
def k11 (r : Fin 2) (seg : Segment) (n : Nat) : List Step :=
  [⟨seg, pubE r 0, [pubS r 0]⟩, ⟨idleSeg (cta r 0), pubE r 1, [pubS r 1]⟩,
   ⟨idleSeg (cta r 0), conE r 0, [conS r 0]⟩, ⟨idleSeg (cta r 0), conE r 1, [conS r 1]⟩] ++
  (barEvs r n).map (ev (cta r 0))

/-- The rank of a global cell (`0` for any other space; used only on global cells). -/
def spaceRank : Space → Nat
  | .global d => d
  | _ => 0

/-- The exchange's stores of rank `r` (D2:180–197): for every `idx < nsplits`, cells
`dst_offset` of `out_splits` and `source_offset` on rank `peer`. -/
def exW (P : Params) (r : Fin 2) : Set Addr :=
  {q | ∃ idx < P.nsplits, q = outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) ∨
    q = srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)}

/-- The cell each exchange store copies: `in_splits[ld_idx]` or `in_offset[ld_idx]` of rank
`r`, with `ld_idx = sendIdx peer (taskExpert dst_offset)` (`ex_ld`, `ex_dst`). -/
def exSrc (P : Params) (r : Fin 2) (q : Addr) : Addr :=
  ⟨.global r.val, if q.region = "out_splits" then "in_splits" else "in_offset",
   P.route.sendIdx (spaceRank q.space) (P.route.taskExpert q.offset)⟩

/-- The exchange of rank `r` (D2:179–197), threads collapsed: one copying segment. -/
noncomputable def exchSeg (P : Params) (r : Fin 2) : Segment :=
  copySeg ⟨r.val, [0]⟩ (exW P r) (exSrc P r)

/-- The scan's reads (D2:260: `out_splits` of rank `r`). -/
def scanR (P : Params) (r : Fin 2) : Set Addr := {q | ∃ k < P.nsplits, q = outSplitsCell r.val k}
/-- The scan's writes (D2:262: `local_split_offset` of rank `r`). -/
def scanW (P : Params) (r : Fin 2) : Set Addr := {q | ∃ k < P.nsplits, q = localOffCell r.val k}

/-- `local_split_offset[k] := exclScan(out_splits)[k]`, the `MAJOR_ALIGN ≤ 1` arm. -/
noncomputable def scanVal (r : Fin 2) (f : Addr → MemCell) (q : Addr) : MemCell :=
  .of .nat (Route.exclScan (fun j => ((f (outSplitsCell r.val j)).readAs .nat).getD 0) q.offset)

/-- The scan of rank `r` (D2:260–268), threads collapsed: one computing segment. -/
noncomputable def scanSeg (P : Params) (r : Fin 2) : Segment :=
  calcSeg ⟨r.val, [0]⟩ (scanR P r) (scanW P r) (scanVal r)

/-- **The component under (a′).** CTA 0 of rank `r` runs K11 (D2:243), the exchange and K11
again (D2:246, D2:199), then the scan (D2:260) as the segment before its first grid arrival. -/
noncomputable def comp (P : Params) : Meta where
  cta0 r := k11 r (idleSeg (cta r 0)) 1 ++ k11 r (exchSeg P r) 2
  cta0Last r := scanSeg P r
  lanes _ := none
  roster c := if c = ctaBar 0 then some [cta 0 0] else if c = ctaBar 1 then some [cta 1 0] else none

/-! ## 3. `Meta.Structural` -/

theorem exchSeg_sound (P : Params) (r : Fin 2) : (exchSeg P r).FootprintSound :=
  copySeg_footprintSound _ _ _ fun q hq => by
    obtain ⟨idx, -, hq | hq⟩ := hq <;> exact hq ▸ ViewName.visible_global _ _ _ _

theorem exclScan_congr {x y : Nat → Nat} {k : Nat} (h : ∀ j < k, x j = y j) :
    Route.exclScan x k = Route.exclScan y k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [Route.exclScan]
    rw [ih (fun j hj => h j (by omega)), h k (by omega)]

theorem scanSeg_sound (P : Params) (r : Fin 2) : (scanSeg P r).FootprintSound := by
  apply calcSeg_footprintSound
  · intro q hq; obtain ⟨k, -, rfl⟩ := hq; exact ViewName.visible_global _ _ _ _
  · intro f g hfg q hq
    obtain ⟨k, hk, rfl⟩ := hq
    simp only [scanVal, localOffCell]
    rw [exclScan_congr (y := fun j => ((g (outSplitsCell r.val j)).readAs .nat).getD 0)
      (fun j hj => by simp only; rw [hfg _ ⟨j, by omega, rfl⟩])]

@[simp] theorem cta_zero_eq (r : Fin 2) : (Agent.cta ⟨r.val, [0]⟩ : Agent) = cta r 0 := rfl

/-- The collapsed CTA's barrier skeleton: two rounds of a one-member barrier. -/
theorem ctaSkel_ok {R : Counter → Option (List Agent)} {a : Agent} {g : Counter} {mo mo' : Mode}
    (hR : R g = some [a]) :
    BarrierOk R a [.bump ⟨g, .add, 1, mo⟩, .wait g .ge (1 * 1) mo', .bump ⟨g, .add, 1, mo⟩,
      .wait g .ge (2 * 1) mo'] := by
  intro k e hk c _
  match k, hk with
  | 0, hk =>
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    exact ⟨[a], mo, hR, List.nodup_singleton a, List.mem_singleton_self a, rfl, .inl (by simp [arrivalsIn])⟩
  | 1, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
    simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    rw [hR] at hr; cases hr
    simp [arrivalsIn, Event.bump?]
  | 2, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb hbc => ?_, fun _ _ _ _ hw => by cases hw⟩
    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hbc
    refine ⟨[a], mo, hR, List.nodup_singleton a, List.mem_singleton_self a, rfl, .inr ⟨mo', ?_⟩⟩
    simp [arrivalsIn, Event.bump?]
  | 3, hk =>
    simp at hk; subst hk
    refine ⟨fun b hb => by simp [Event.bump?] at hb, fun cmp n m members hw hr => ?_⟩
    simp only [Event.wait.injEq] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
    rw [hR] at hr; cases hr
    simp [arrivalsIn, Event.bump?]
  | k + 4, hk => simp at hk

theorem roster_ctaBar (P : Params) (r : Fin 2) :
    launchRoster (comp P) (ctaBar r) = some [cta r 0] := by
  fin_cases r <;> simp [launchRoster, gridBar, ctaBar, comp]

/-- The emissions of CTA 0's component prefix. -/
def emList (r : Fin 2) : List Emission :=
  let bar := fun n => (barEvs r n).map (emitE (cta r 0))
  ([pubE r 0, pubS r 0, pubE r 1, pubS r 1, conE r 0, conS r 0, conE r 1, conS r 1] ++ bar 1) ++
  ([pubE r 0, pubS r 0, pubE r 1, pubS r 1, conE r 0, conS r 0, conE r 1, conS r 1] ++ bar 2)

theorem flat_cta0 (P : Params) (r : Fin 2) : flat ((comp P).cta0 r) = emList r := by
  simp [flat, comp, k11, emList, Step.emits, ev, barEvs,
    VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem mem_cta0 {P : Params} {r : Fin 2} {st : Step} (h : st ∈ (comp P).cta0 r) :
    (st.seg = idleSeg (cta r 0) ∨ st.seg = exchSeg P r) ∧
    ((∃ t, st.head = pubE r t ∧ st.tail = [pubS r t]) ∨ (∃ t, st.head = conE r t ∧ st.tail = [conS r t]) ∨
      (∃ e ∈ barEvs r 1 ++ barEvs r 2, st.head = emitE (cta r 0) e ∧ st.tail = [])) := by
  simp only [comp, k11, List.mem_append, List.mem_cons, List.mem_map, List.not_mem_nil, or_false] at h
  rcases h with ((h | h | h | h) | ⟨e, he, rfl⟩) | ((h | h | h | h) | ⟨e, he, rfl⟩) <;> (try subst h)
  · exact ⟨.inl rfl, .inl ⟨0, rfl, rfl⟩⟩
  · exact ⟨.inl rfl, .inl ⟨1, rfl, rfl⟩⟩
  · exact ⟨.inl rfl, .inr (.inl ⟨0, rfl, rfl⟩)⟩
  · exact ⟨.inl rfl, .inr (.inl ⟨1, rfl, rfl⟩)⟩
  · exact ⟨.inl rfl, .inr (.inr ⟨e, List.mem_append_left _ he, rfl, rfl⟩)⟩
  · exact ⟨.inr rfl, .inl ⟨0, rfl, rfl⟩⟩
  · exact ⟨.inl rfl, .inl ⟨1, rfl, rfl⟩⟩
  · exact ⟨.inl rfl, .inr (.inl ⟨0, rfl, rfl⟩)⟩
  · exact ⟨.inl rfl, .inr (.inl ⟨1, rfl, rfl⟩)⟩
  · exact ⟨.inl rfl, .inr (.inr ⟨e, List.mem_append_right _ he, rfl, rfl⟩)⟩

theorem barEvs_cases {r : Fin 2} {n : Nat} {e : Event} (h : e ∈ barEvs r n) :
    e = .bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩ ∨
      e = .wait (ctaBar r) .ge (n * 1) (.atomic .cta .acquire) := by
  simpa [barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events, ctaBar] using h

theorem evsOf_filter (P : Params) (r : Fin 2) :
    (evsOf ((comp P).cta0 r)).filter isBarEv =
      [.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩, .wait (ctaBar r) .ge (1 * 1) (.atomic .cta .acquire),
       .bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩, .wait (ctaBar r) .ge (2 * 1) (.atomic .cta .acquire)] := by
  rw [evsOf, flat_cta0]
  simp [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events, pubE, pubS,
    conE, conS, emitE, isBarEv, isBarC, Event.bump?, ctaBar]

theorem comp_sound (P : Params) : (comp P).Sound where
  cta0 r st hst := by
    obtain ⟨hseg, hg⟩ := mem_cta0 hst
    refine ⟨?_, ?_, ?_, ?_⟩
    · rcases hseg with h | h <;> rw [h]
      · exact idleSeg_footprintSound _
      · exact exchSeg_sound P r
    · rcases hseg with h | h <;> rw [h] <;> rfl
    · rcases hg with ⟨t, h1, h2⟩ | ⟨t, h1, h2⟩ | ⟨e, -, h1, h2⟩
      · exact .inr ⟨_, _, _, _, _, _, _, h1, h2, rfl, rfl⟩
      · exact .inr ⟨_, _, _, _, _, _, _, h1, h2, rfl, rfl⟩
      · exact .inl h2
    · intro x hx
      simp only [Step.emits, List.mem_cons] at hx
      rcases hg with ⟨t, h1, h2⟩ | ⟨t, h1, h2⟩ | ⟨e, he, h1, h2⟩
      · rw [h1, h2] at hx
        rcases hx with rfl | hx
        · refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [pubE, emitE]⟩ <;>
            simp [pubE, emitE, Touches, Event.bump?, gridBar]
        · simp only [List.mem_singleton] at hx; subst hx
          refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [pubS, emitE]⟩ <;>
            simp [pubS, emitE, Touches, Event.bump?, gridBar]
      · rw [h1, h2] at hx
        rcases hx with rfl | hx
        · refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [conE, emitE]⟩ <;>
            simp [conE, emitE, Touches, Event.bump?, gridBar]
        · simp only [List.mem_singleton] at hx; subst hx
          refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [conS, emitE]⟩ <;>
            simp [conS, emitE, Touches, Event.bump?, gridBar]
      · rw [h1, h2] at hx
        simp only [List.not_mem_nil, or_false] at hx; subst hx
        have he' : e ∈ barEvs r 1 ∨ e ∈ barEvs r 2 := by simpa using he
        rcases he' with he' | he' <;> rcases barEvs_cases he' with rfl | rfl <;>
          refine ⟨rfl, ⟨fun r' => ?_, ?_, ?_⟩, fun t' => by simp [emitE]⟩ <;>
          simp [emitE, Touches, Event.bump?, gridBar, ctaBar]
  cta0Barriers r := by
    apply barrierOk_of_filter
    rw [evsOf_filter]
    exact ctaSkel_ok (roster_ctaBar P r)
  cta0Last r := ⟨scanSeg_sound P r, rfl⟩
  lanes _ _ _ h := by simp [comp] at h

theorem comp_structural (P : Params) : (comp P).Structural where
  sound := comp_sound P
  lanesNoTransfer _ _ _ h := by simp [comp] at h

/-! ## 4. Component occurrences and `writesIn` -/

section runs
variable {P : Params} {reach : ShmemReach} {w : CellWrites}

theorem comp_lane {a : Agent} (h : ctaOf a = none) : plan P (comp P) a = none := by
  rw [plan_lane h]; rfl

theorem len_emList (r : Fin 2) : (emList r).length = 20 := by
  simp [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem len_cta0 (r : Fin 2) : ((comp P).cta0 r).length = 12 := by
  simp [comp, k11, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

theorem flat_pre_len (r : Fin 2) : (flat (pre (comp P) r 0)).length = 20 := by
  simp [pre, flat_cta0, len_emList]

/-- Once CTA 0 has issued more than its component emissions, its first grid arrival is in the
history. -/
theorem first_of_long {m : Meta} (hm : m.Sound) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r : Fin 2} {n : Nat}
    (hlen : (flat (pre m r 0)).length < (progEmits (f.history.take n) (cta r 0)).length) :
    ∃ j < n, FirstArrival f.history r j := by
  have inv := plan_inv (plan_ok P m hm) run
  have hp : progEmits (f.history.take n) (cta r 0) <+: flat (ctaSteps P m r 0) :=
    (progEmits_take_prefix _ _ _).trans (progEmits_prefix_flat inv (plan_cta P m r 0))
  obtain ⟨w0, hw0, hw0e⟩ := issued_of_lt (h := f.history) (a := cta r 0) (i := n) hlen
  have h0 := (flat_base P m r 0).1
  rw [List.getElem?_eq_some_iff] at h0
  obtain ⟨hl0, he'⟩ := h0
  have hx : (progEmits (f.history.take n) (cta r 0))[(flat (pre m r 0)).length] =
      emitE (cta r 0) (.bump (gridArrive r)) := by
    rw [hp.getElem hlen]; exact he'
  rw [hx] at hw0e
  have hQ : ∃ j, (f.history[j]? >>= Occurrence.event?) = some (cta r 0, .bump (gridArrive r)) :=
    ⟨w0, by simp [hw0e, Occurrence.event?, emitE]⟩
  exact ⟨Nat.find hQ, lt_of_le_of_lt (Nat.find_min' hQ (by simp [hw0e, Occurrence.event?, emitE])) hw0,
    Nat.find_spec hQ, fun i hi => Nat.find_min hQ hi⟩

theorem flat_take_mono (steps : List Step) {a b : Nat} (hab : a ≤ b) :
    (flat (steps.take a)).length ≤ (flat (steps.take b)).length := by
  have h : steps.take a <+: steps.take b := by
    have := List.take_prefix a (steps.take b)
    rwa [List.take_take, Nat.min_eq_left hab] at this
  exact (h.flatMap Step.emits).length_le

theorem flat_take13 (r : Fin 2) :
    (flat ((pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0)).take 13)).length = 21 := by
  simp [pre, comp, k11, mainSteps, flat, Step.emits, ev, barEvs,
    VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events]

/-- The segments of CTA 0's component prefix. -/
def CompSeg (P : Params) (r : Fin 2) (sg : Segment) : Prop :=
  sg = idleSeg (cta r 0) ∨ sg = exchSeg P r ∨ sg = scanSeg P r

/-- **Component occurrences.** A component occurrence is a segment of CTA 0's component prefix
(idle, the exchange or the scan) or one of its component emissions. -/
theorem compOcc_cases {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i) :
    ∃ r : Fin 2, (∃ sg σ, CompSeg P r sg ∧ o = .segment (cta r 0) (sg.reads σ) (sg.writes σ)) ∨
      (∃ x ∈ emList r, o = .issued (cta r 0) x) := by
  have hs := comp_sound P
  have inv := plan_inv (plan_ok P (comp P) hs) run
  obtain ⟨o', ho', hown⟩ := hc
  rw [hi] at ho'; cases ho'
  have far : ∀ r : Fin 2, (∀ j ≤ i, ¬ FirstArrival f.history r j) → ∀ n, n ≤ i + 1 →
      (progEmits (f.history.take n) (cta r 0)).length ≤ 20 := by
    intro r hno n hn
    by_contra hlt
    obtain ⟨j, hj, hfa⟩ := first_of_long hs run (r := r) (n := n) (by rw [flat_pre_len]; omega)
    exact hno j (by omega) hfa
  cases o with
  | segment a R W =>
    obtain ⟨pl, pc, σ, hpl, hpc, hpref, hR, hW⟩ := segInv_run (plan_ok P (comp P) hs) run i a R W hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl; rw [comp_lane hl] at hpl; cases hpl
    · simp only [Occurrence.owner] at hra; subst hra
      rw [plan_cta] at hpl; cases hpl
      have hle := far r hno i (by omega)
      rw [hpref] at hle
      dsimp only at hle
      have hpc12 : pc ≤ 12 := by
        by_contra hgt
        have := flat_take_mono (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))
          (a := 13) (b := pc) (by omega)
        rw [flat_take13] at this; omega
      refine ⟨r, .inl ⟨_, σ, ?_, by rw [hR, hW]⟩⟩
      rcases Nat.lt_or_eq_of_le hpc12 with hlt | rfl
      · have hlt' : pc < (pre (comp P) r 0).length := by simp [pre, len_cta0]; exact hlt
        have hget : (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))[pc]? =
            (pre (comp P) r 0)[pc]? := List.getElem?_append_left hlt'
        obtain ⟨st, hst⟩ : ∃ st, (pre (comp P) r 0)[pc]? = some st :=
          ⟨_, List.getElem?_eq_getElem hlt'⟩
        have hmem : st ∈ (comp P).cta0 r := by
          have := List.mem_of_getElem? hst; simpa [pre] using this
        have hseg : segAt ⟨pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0), writeback P r 0⟩ pc =
            st.seg := by simp [segAt, hget, hst]
        rw [hseg]
        rcases (mem_cta0 hmem).1 with h | h
        · exact .inl h
        · exact .inr (.inl h)
      · right; right
        have hlen : (pre (comp P) r 0).length = 12 := by simp [pre, len_cta0]
        have hget : (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0))[12]? =
            (mainSteps P r 0 (first (comp P) r 0))[0]? := by
          rw [List.getElem?_append_right (by omega), hlen]
        simp only [segAt, hget]
        simp [mainSteps, first, comp]
  | issued b x =>
    have hxb := owner_issued inv hi
    rcases hown with hl | ⟨r, hra, hno⟩
    · simp only [Occurrence.owner] at hl; rw [hxb] at hl
      obtain ⟨pl, hpl, -⟩ := issued_mem_flat inv hi
      rw [comp_lane hl] at hpl; cases hpl
    · simp only [Occurrence.owner] at hra; rw [hxb] at hra; subst hra
      have hat := issued_at inv (plan_cta P (comp P) r 0) hi
      have hle := far r hno (i + 1) le_rfl
      rw [progEmits_issued hi, List.length_append, List.length_singleton] at hle
      refine ⟨r, .inr ⟨x, ?_, rfl⟩⟩
      have hflat : flat (pre (comp P) r 0 ++ mainSteps P r 0 (first (comp P) r 0)) =
          flat (pre (comp P) r 0) ++ flat (mainSteps P r 0 (first (comp P) r 0)) := by simp [flat]
      rw [hflat, List.getElem?_append_left (by rw [flat_pre_len]; omega)] at hat
      have := List.mem_of_getElem? hat
      simpa [pre, flat_cta0] using this
  | delivered a t st =>
    obtain ⟨hlt, hev⟩ := (StartInv.run run).deliv i a t st hi
    obtain ⟨o2, ho2, he2⟩ := Option.bind_eq_some_iff.mp hev
    cases o2 with
    | segment => simp [Occurrence.event?] at he2
    | delivered => simp [Occurrence.event?] at he2
    | issued b x =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he2
      have hxb := owner_issued inv ho2
      have hba : b = a := hxb.symm.trans he2.1
      subst hba
      rcases hown with hl | ⟨r, hra, hno⟩
      · simp only [Occurrence.owner] at hl
        obtain ⟨pl, hpl, -⟩ := issued_mem_flat inv ho2
        rw [comp_lane hl] at hpl; cases hpl
      · simp only [Occurrence.owner] at hra; subst hra
        have hat := issued_at inv (plan_cta P (comp P) r 0) ho2
        have h2 := initiate_after_wait hs hat he2.2
        have hle := far r hno (st + 1) (by omega)
        rw [progEmits_issued ho2, List.length_append, List.length_singleton] at hle
        rw [flat_pre_len] at h2
        omega

theorem metaCell_flag (d s : Fin 2) : MetaCell (flag d s) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [flag]⟩

/-- What a component occurrence writes. -/
theorem compOcc_writes {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    {i : Nat} {o : Occurrence} (hi : f.history[i]? = some o) (hc : CompOcc f.history i)
    {p : Addr} {k : AccessKind} {mo : Mode} (hacc : o.access p k mo) (hk : k.writes = Bool.true) :
    ∃ r : Fin 2, (∃ σ, o = .segment (cta r 0) ((exchSeg P r).reads σ) ((exchSeg P r).writes σ) ∧ p ∈ exW P r) ∨
      (∃ σ, o = .segment (cta r 0) ((scanSeg P r).reads σ) ((scanSeg P r).writes σ) ∧ p ∈ scanW P r) ∨
      (∃ t : Fin 2, o = .issued (cta r 0) (pubS r t) ∧ p = flag t r ∧ mo = .atomic .sys .release) ∨
      (∃ t : Fin 2, o = .issued (cta r 0) (conS r t) ∧ p = flag r t ∧ mo = .atomic .sys .relaxed) := by
  obtain ⟨r, ⟨sg, σ, hsg, rfl⟩ | ⟨x, hx, rfl⟩⟩ := compOcc_cases run hi hc
  · refine ⟨r, ?_⟩
    have hw : p ∈ sg.writes σ := by
      cases k <;> cases mo <;> simp [Occurrence.access, AccessKind.writes] at hacc hk ⊢ <;> exact hacc
    rcases hsg with rfl | rfl | rfl
    · simp [idleSeg] at hw
    · exact .inl ⟨σ, rfl, hw⟩
    · exact .inr (.inl ⟨σ, rfl, hw⟩)
  · refine ⟨r, .inr (.inr ?_)⟩
    simp only [Occurrence.access] at hacc
    simp only [emList, barEvs, VeriTile.Dist.Frontend.TritonDist.LanguageExtra.Barrier.events,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.mem_cons,
      List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
        rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [pubE, pubS, conE, conS, emitE, Event.accesses, Bump.accesses, SignalOp.kind] at hacc <;>
      (try obtain ⟨rfl, rfl, rfl⟩ := hacc) <;> simp_all [AccessKind.writes]

theorem comp_writesIn {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (comp P) reach w) ((d2Launch P (comp P) reach w).initial init) sched f)
    (i : Nat) (o : Occurrence) (p : Addr) (k : AccessKind) (mo : Mode) (hi : f.history[i]? = some o)
    (hc : CompOcc f.history i) (hacc : o.access p k mo) (hk : k.writes = Bool.true) : MetaCell p := by
  obtain ⟨r, ⟨σ, -, hp⟩ | ⟨σ, -, hp⟩ | ⟨t, -, rfl, -⟩ | ⟨t, -, rfl, -⟩⟩ := compOcc_writes run hi hc hacc hk
  · obtain ⟨idx, hidx, rfl | rfl⟩ := hp <;>
      exact .inl ⟨_, (P.route.ex_bounds r.isLt hidx).1, rfl, by simp [outSplitsCell, srcOffCell]⟩
  · obtain ⟨k, -, rfl⟩ := hp
    exact .inl ⟨r.val, r.isLt, rfl, by simp [localOffCell]⟩
  · exact metaCell_flag t r
  · exact metaCell_flag r t

end runs

#axiomsClean calcSeg_footprintSound
#axiomsClean comp_sound
#axiomsClean comp_structural
#print_trust_assumptions comp_structural
#axiomsClean compOcc_cases
#axiomsClean comp_writesIn

end VeriTile.Bench.AllToAllVdev2DOffset.Collapsed
