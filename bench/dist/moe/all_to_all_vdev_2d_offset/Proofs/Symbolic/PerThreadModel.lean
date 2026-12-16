import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.Collapsed
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadModel

/-! D2 per-thread metadata component for W ranks and T threads (W ≤ T).
Each peer has one participating K11 thread per rank, while every thread
joins both CTA barriers and copies its strided part of the exchange. The
scan is the single segment from Symbolic.Collapsed. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadModel
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open PlanLaunch OffsetLayout Symbolic.LaunchModel Symbolic.FixedPart Symbolic.Collapsed
attribute [local instance] Classical.propDecidable
variable {W : Nat}

export VeriTile.Bench.AllToAllVdev2DOffset.PerThreadModel
  (copyMemAgent copySegThread cell_setView_thread copySegThread_cell
   copySegThread_footprintSound ctaSkelN_ok)

/-- CTA 0 of rank `r`. -/
def cta0Cta (r : Fin W) : Cta := ⟨r.val, [0]⟩

/-- Thread `t` of CTA 0 on rank `r`. -/
def thr (r : Fin W) (t : Nat) : Agent := .thread (cta0Cta r) 0 t

/-- Decode an active thread agent of CTA 0 (ranks `< W`, threads `< T`). -/
def thrOf (W T : Nat) : Agent → Option (Fin W × Fin T)
  | .thread ⟨r, [0]⟩ 0 t => if h : r < W ∧ t < T then some (⟨r, h.1⟩, ⟨t, h.2⟩) else none
  | _ => none

@[simp] theorem ctaOf_thr (r : Fin W) (t : Nat) : ctaOf W (thr r t) = none := rfl
@[simp] theorem thr_cta? (r : Fin W) (t : Nat) : (thr r t).cta? = some (cta0Cta r) := rfl
@[simp] theorem thr_rankOf (r : Fin W) (t : Nat) : (thr r t).rankOf = r.val := rfl

@[simp] theorem thrOf_thr {T : Nat} (r : Fin W) {t : Nat} (ht : t < T) :
    thrOf W T (thr r t) = some (r, ⟨t, ht⟩) := by
  simp [thrOf, thr, cta0Cta, r.isLt, ht]

theorem thrOf_eq_some {T : Nat} {a : Agent} {r : Fin W} {t : Fin T}
    (h : thrOf W T a = some (r, t)) : a = thr r t.val := by
  unfold thrOf at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · cases h

@[simp] theorem thrOf_cta (T : Nat) (r : Fin W) (pid : Fin 2) : thrOf W T (cta r pid) = none := rfl

theorem thr_inj {r₁ r₂ : Fin W} {t₁ t₂ : Nat} : thr r₁ t₁ = thr r₂ t₂ ↔ r₁ = r₂ ∧ t₁ = t₂ := by
  constructor
  · intro h
    simp only [thr, cta0Cta, Agent.thread.injEq, Cta.mk.injEq] at h
    exact ⟨Fin.ext h.1.1, h.2.2⟩
  · rintro ⟨rfl, rfl⟩; rfl

theorem thr_ne_cta (r r' : Fin W) (pid : Fin 2) (t : Nat) : thr r t ≠ cta r' pid := by
  simp [thr, cta]

/-- A14 entry handoff word of CTA 0 on rank `r`. -/
def entW (r : Fin W) : Addr := perCta.entry (cta0Cta r)

/-- A14 exit handoff word of CTA 0 on rank `r`. -/
def extW (r : Fin W) : Addr := perCta.exit (cta0Cta r)

theorem entW_ne_extW (r r' : Fin W) : entW r ≠ extW r' :=
  perCta_separated.distinct (cta0Cta r) (cta0Cta r')

theorem entW_inj {r r' : Fin W} (h : entW r = entW r') : r = r' := by
  have := perCta_separated.entry_injective h
  simp only [cta0Cta, Cta.mk.injEq] at this
  exact Fin.ext this.1

theorem extW_inj {r r' : Fin W} (h : extW r = extW r') : r = r' := by
  have := perCta_separated.exit_injective h
  simp only [cta0Cta, Cta.mk.injEq] at this
  exact Fin.ext this.1

theorem metaCell_entW (r : Fin W) : MetaCell W (entW r) :=
  .inr ⟨r, .inl rfl⟩

theorem metaCell_extW (r : Fin W) : MetaCell W (extW r) :=
  .inr ⟨r, .inl rfl⟩

theorem accessibleAt_entW_cta (r : Fin W) : AccessibleAt isSymm (cta r 0) (entW r) :=
  ⟨accessible_shared_iff.mpr rfl, trivial⟩

theorem accessibleAt_extW_cta (r : Fin W) : AccessibleAt isSymm (cta r 0) (extW r) :=
  ⟨accessible_shared_iff.mpr rfl, trivial⟩

theorem accessibleAt_entW_thr (r : Fin W) (t : Nat) : AccessibleAt isSymm (thr r t) (entW r) :=
  ⟨accessible_shared_iff.mpr rfl, trivial⟩

theorem accessibleAt_extW_thr (r : Fin W) (t : Nat) : AccessibleAt isSymm (thr r t) (extW r) :=
  ⟨accessible_shared_iff.mpr rfl, trivial⟩

/-- The `T`-thread roster of CTA 0's `__syncthreads()` barrier on rank `r`. -/
def ctaRoster (T : Nat) (r : Fin W) : List Agent :=
  (List.finRange T).map (fun t => thr r t.val)

theorem ctaRoster_length (T : Nat) (r : Fin W) : (ctaRoster T r).length = T := by
  simp [ctaRoster]

theorem ctaRoster_nodup (T : Nat) (r : Fin W) : (ctaRoster T r).Nodup := by
  unfold ctaRoster
  exact (List.nodup_finRange T).map (fun a b h => Fin.ext (thr_inj.mp h).2)

theorem mem_ctaRoster {T : Nat} {r : Fin W} {t : Nat} (ht : t < T) :
    thr r t ∈ ctaRoster T r := by
  unfold ctaRoster
  exact List.mem_map.mpr ⟨⟨t, ht⟩, List.mem_finRange _, rfl⟩

theorem mem_ctaRoster_iff {T : Nat} {r : Fin W} {a : Agent} :
    a ∈ ctaRoster T r ↔ ∃ t : Fin T, a = thr r t.val := by
  simp only [ctaRoster, List.mem_map, List.mem_finRange, true_and]
  constructor
  · rintro ⟨t, rfl⟩; exact ⟨t, rfl⟩
  · rintro ⟨t, rfl⟩; exact ⟨t, rfl⟩

/-- Thread `t` of rank `r` publishes into `flag t r` (K11, common_ops.py:162–163). -/
def pubE_thr (r t : Fin W) : Emission :=
  emitE (thr r t.val) (.wait (.word (flag t r)) .eq 0 (.atomic .sys .relaxed))

def pubS_thr (r t : Fin W) : Emission :=
  emitE (thr r t.val) (.bump ⟨.word (flag t r), .set, 1, .atomic .sys .release⟩)

/-- Thread `t` of rank `r` consumes `flag r t` (K11, common_ops.py:164–166). -/
def conE_thr (r t : Fin W) : Emission :=
  emitE (thr r t.val) (.wait (.word (flag r t)) .eq 1 (.atomic .sys .acquire))

def conS_thr (r t : Fin W) : Emission :=
  emitE (thr r t.val) (.bump ⟨.word (flag r t), .set, 0, .atomic .sys .relaxed⟩)

/-- Thread `t` of rank `r` arrives at CTA 0's `__syncthreads()` barrier. -/
def ctaBarBump (r : Fin W) (t : Nat) : Emission :=
  emitE (thr r t) (.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩)

/-- Thread `t` of rank `r` waits on round `n` of CTA 0's `T`-thread `__syncthreads()` barrier. -/
def ctaBarWait (T : Nat) (r : Fin W) (t : Nat) (n : Nat) : Emission :=
  emitE (thr r t) (.wait (ctaBar r) .ge (n * T) (.atomic .cta .acquire))

/-- The exchange stores of thread `t` on rank `r` (D2:180–197, strided by `T`):
for every `idx < P.nsplits` with `idx % T = t`, cells `dst_offset` of `out_splits` and
`source_offset` on rank `peer`. -/
def exWThread (T : Nat) (P : Params W) (r : Fin W) (t : Nat) : Set Addr :=
  {q | ∃ idx < P.nsplits, idx % T = t ∧
    (q = outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) ∨
     q = srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx))}

/-- Thread `t`'s exchange segment on rank `r` (D2:179–197). -/
noncomputable def exchThreadSeg (T : Nat) (P : Params W) (r : Fin W) (t : Nat) : Segment :=
  copySegThread (cta0Cta r) t (exWThread T P r t) (exSrc P r)

theorem exWThread_subset_exW (T : Nat) (P : Params W) (r : Fin W) (t : Nat) :
    exWThread T P r t ⊆ exW P r := fun _ ⟨idx, hidx, _, hq⟩ => ⟨idx, hidx, hq⟩

/-- Every cell written by a per-thread exchange identifies its unique `(rank, thread)` writer. -/
theorem exchThread_unique_writer {T : Nat} {P : Params W} {r₁ r₂ : Fin W} {t₁ t₂ : Nat} {q : Addr}
    (h₁ : q ∈ exWThread T P r₁ t₁) (h₂ : q ∈ exWThread T P r₂ t₂) :
    r₁ = r₂ ∧ t₁ = t₂ := by
  obtain ⟨i₁, hi₁, hm₁, e₁ | e₁⟩ := h₁ <;> obtain ⟨i₂, hi₂, hm₂, e₂ | e₂⟩ := h₂ <;>
    rw [e₁] at e₂ <;> simp only [outSplitsCell, srcOffCell, Addr.mk.injEq, Space.global.injEq] at e₂
  · obtain ⟨ep, -, ed⟩ := e₂
    have hb₁ := P.route.ex_bounds r₁.isLt hi₁
    have hd : P.route.exDst r₁.val i₁ < P.nsplits := by
      rw [P.route.ex_dst]; exact (P.route.recvIdx_decode r₁.isLt hb₁.2).1
    have huniq := (P.route.exchange_writes_exactly_once hb₁.1 hd).1
    obtain ⟨w, -, hw⟩ := huniq
    have hw₁ := hw (r₁.val, i₁) ⟨r₁.isLt, hi₁, rfl, rfl⟩
    have hw₂ := hw (r₂.val, i₂) ⟨r₂.isLt, hi₂, ep.symm, ed.symm⟩
    have heq : (r₁.val, i₁) = (r₂.val, i₂) := hw₁.trans hw₂.symm
    have hr : r₁ = r₂ := Fin.ext (congrArg Prod.fst heq)
    have hi : i₁ = i₂ := congrArg Prod.snd heq
    exact ⟨hr, by rw [← hm₁, ← hm₂, hi]⟩
  · exact absurd e₂.2.1 (by decide)
  · exact absurd e₂.2.1 (by decide)
  · obtain ⟨ep, -, ed⟩ := e₂
    have hb₁ := P.route.ex_bounds r₁.isLt hi₁
    have hd : P.route.exDst r₁.val i₁ < P.nsplits := by
      rw [P.route.ex_dst]; exact (P.route.recvIdx_decode r₁.isLt hb₁.2).1
    have huniq := (P.route.exchange_writes_exactly_once hb₁.1 hd).1
    obtain ⟨w, -, hw⟩ := huniq
    have hw₁ := hw (r₁.val, i₁) ⟨r₁.isLt, hi₁, rfl, rfl⟩
    have hw₂ := hw (r₂.val, i₂) ⟨r₂.isLt, hi₂, ep.symm, ed.symm⟩
    have heq : (r₁.val, i₁) = (r₂.val, i₂) := hw₁.trans hw₂.symm
    have hr : r₁ = r₂ := Fin.ext (congrArg Prod.fst heq)
    have hi : i₁ = i₂ := congrArg Prod.snd heq
    exact ⟨hr, by rw [← hm₁, ← hm₂, hi]⟩

/-- Distinct threads of the same rank write disjoint exchange cells. -/
theorem exchThread_disjoint {T : Nat} {P : Params W} {r : Fin W} {t₁ t₂ : Nat}
    (hne : t₁ ≠ t₂) : Disjoint (exWThread T P r t₁) (exWThread T P r t₂) := by
  rw [Set.disjoint_left]
  intro q h₁ h₂
  exact hne (exchThread_unique_writer h₁ h₂).2

/-- The per-thread exchange write sets across `t < T` cover `exW P r` exactly. -/
theorem exchThread_cover {T : Nat} (hT : 0 < T) (P : Params W) (r : Fin W) :
    (⋃ t : Fin T, exWThread T P r t.val) = exW P r := by
  ext q
  simp only [Set.mem_iUnion]
  constructor
  · rintro ⟨t, hq⟩; exact exWThread_subset_exW T P r t.val hq
  · rintro ⟨idx, hidx, hq⟩
    exact ⟨⟨idx % T, Nat.mod_lt idx hT⟩, idx, hidx, rfl, hq⟩

theorem exchThreadSeg_sound (T : Nat) (P : Params W) (r : Fin W) (t : Nat) :
    (exchThreadSeg T P r t).FootprintSound :=
  copySegThread_footprintSound (cta0Cta r) t (exWThread T P r t) (exSrc P r) fun q hq => by
    obtain ⟨idx, -, -, rfl | rfl⟩ := hq <;> exact ViewName.visible_global _ _ _ _

/-! ## 3. The per-thread component `perThreadComp` -/

/-- CTA 0's component steps on rank `r`: three A14 entry/exit rounds (K11 #1, Exchange, K11 #2). -/
def perThreadCta0 (T : Nat) (r : Fin W) : List Step :=
  [ev (cta r 0) (ctaEntry perCta (cta0Cta r)),
   ev (cta r 0) (ctaExit perCta (cta0Cta r) 1 T),
   ev (cta r 0) (ctaEntry perCta (cta0Cta r)),
   ev (cta r 0) (ctaExit perCta (cta0Cta r) 2 T),
   ev (cta r 0) (ctaEntry perCta (cta0Cta r)),
   ev (cta r 0) (ctaExit perCta (cta0Cta r) 3 T)]

/-- One K11 SIMT region for thread `t` on rank `r`: A14 entry `entRound`, CAS publish and consume
when `t < W`, closing `T`-thread `__syncthreads()` round `barRound`, and A14 exit. -/
def threadK11 (T : Nat) (r : Fin W) (t : Nat) (entRound barRound : Nat) : List Step :=
  [ev (thr r t) (threadEntry perCta (cta0Cta r) entRound)] ++
  (if ht : t < W then
    [⟨idleSeg (thr r t), pubE_thr r ⟨t, ht⟩, [pubS_thr r ⟨t, ht⟩]⟩,
     ⟨idleSeg (thr r t), conE_thr r ⟨t, ht⟩, [conS_thr r ⟨t, ht⟩]⟩]
   else []) ++
  [ev (thr r t) (ctaBarBump r t).event,
   ev (thr r t) (ctaBarWait T r t barRound).event,
   ev (thr r t) (threadExit perCta (cta0Cta r))]

/-- The exchange SIMT region for thread `t` on rank `r`: A14 entry 2, strided copy segment
`exchThreadSeg`, and A14 exit. -/
noncomputable def threadExch (T : Nat) (P : Params W) (r : Fin W) (t : Nat) : List Step :=
  [ev (thr r t) (threadEntry perCta (cta0Cta r) 2),
   ⟨exchThreadSeg T P r t, emitE (thr r t) (threadExit perCta (cta0Cta r)), []⟩]

/-- Full step list of thread `t` on rank `r`: K11 #1, Exchange, K11 #2. -/
noncomputable def threadSteps (T : Nat) (P : Params W) (r : Fin W) (t : Nat) : List Step :=
  threadK11 T r t 1 1 ++ threadExch T P r t ++ threadK11 T r t 3 2

/-- Plan of thread `t` on rank `r`. -/
noncomputable def threadPlan (T : Nat) (P : Params W) (r : Fin W) (t : Nat) : Plan where
  steps := threadSteps T P r t
  last := idleSeg (thr r t)

/-- **The per-thread component (option (b)).** One agent per thread `t < T` on each rank's CTA 0,
synchronized with CTA 0 via A14 `perCta` handoff words and with sibling threads via `ctaBar r`. -/
noncomputable def perThreadComp (T : Nat) (_hT : W ≤ T) (P : Params W) : Meta W where
  cta0 r := perThreadCta0 T r
  cta0Last r := scanSeg P r
  lanes a := match thrOf W T a with
    | some (r, t) => some (threadPlan T P r t.val)
    | none => none
  roster
    | .phase ⟨r, [0]⟩ 0 => if h : r < W then some (ctaRoster T ⟨r, h⟩) else none
    | _ => none

theorem roster_perThread_ctaBar (T : Nat) (hT : W ≤ T) (P : Params W) (r : Fin W) :
    launchRoster (perThreadComp T hT P) (ctaBar r) = some (ctaRoster T r) := by
  simp [launchRoster, ctaBar, perThreadComp, r.isLt]

theorem cta0_filter_bar (T : Nat) (r : Fin W) :
    (evsOf (perThreadCta0 T r)).filter isBarEv = [] := by
  simp [evsOf, flat, perThreadCta0, ev, emitE, Step.emits, ctaEntry, ctaExit,
    isBarEv, isBarC, Event.bump?]

theorem threadSteps_filter_bar (T : Nat) (P : Params W) (r : Fin W) (t : Nat) :
    (evsOf (threadSteps T P r t)).filter isBarEv =
      [.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩,
       .wait (ctaBar r) .ge (1 * T) (.atomic .cta .acquire),
       .bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩,
       .wait (ctaBar r) .ge (2 * T) (.atomic .cta .acquire)] := by
  by_cases ht : t < W <;>
    simp [evsOf, flat, threadSteps, threadK11, threadExch, ht, ev, emitE, Step.emits,
      threadEntry, threadExit, pubE_thr, pubS_thr, conE_thr, conS_thr,
      ctaBarBump, ctaBarWait, isBarEv, isBarC, Event.bump?, ctaBar]

private theorem fixedFree_word_bump (p : Addr) (op : SignalOp) (n : Nat) (mo : Mode) :
    FixedFree W (.bump ⟨.word p, op, n, mo⟩) :=
  ⟨fun r => by simp [Touches, Event.bump?, gridBar],
   fun b hb r pid => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; simp,
   fun _ _ h => by cases h⟩

private theorem fixedFree_word_wait (p : Addr) (cmp : Cmp) (n : Nat) (mo : Mode) :
    FixedFree W (.wait (.word p) cmp n mo) :=
  ⟨fun r => by simp [Touches, Event.bump?, gridBar],
   fun _ hb => by simp [Event.bump?] at hb,
   fun _ _ h => by cases h⟩

private theorem fixedFree_ctaBar_bump (r : Fin W) :
    FixedFree W (.bump ⟨ctaBar r, .add, 1, .atomic .cta .release⟩) :=
  ⟨fun r' => by simp [Touches, Event.bump?, ctaBar, gridBar],
   fun b hb r' pid => by simp only [Event.bump?, Option.some.injEq] at hb; subst hb; simp [ctaBar],
   fun _ _ h => by cases h⟩

private theorem fixedFree_ctaBar_wait (r : Fin W) (n : Nat) :
    FixedFree W (.wait (ctaBar r) .ge n (.atomic .cta .acquire)) :=
  ⟨fun r' => by simp [Touches, Event.bump?, ctaBar, gridBar],
   fun _ hb => by simp [Event.bump?] at hb,
   fun _ _ h => by cases h⟩

/-- Classification of every step in `threadSteps T P r t`. -/
theorem mem_threadSteps {T : Nat} {P : Params W} {r : Fin W} {t : Nat} {st : Step}
    (h : st ∈ threadSteps T P r t) :
    (st.seg = idleSeg (thr r t) ∨ st.seg = exchThreadSeg T P r t) ∧
    (((∃ rnd, st.head = emitE (thr r t) (threadEntry perCta (cta0Cta r) rnd) ∧ st.tail = []) ∨
      (st.head = emitE (thr r t) (threadExit perCta (cta0Cta r)) ∧ st.tail = []) ∨
      (∃ ht : t < W, st.head = pubE_thr r ⟨t, ht⟩ ∧ st.tail = [pubS_thr r ⟨t, ht⟩])) ∨
     ((∃ ht : t < W, st.head = conE_thr r ⟨t, ht⟩ ∧ st.tail = [conS_thr r ⟨t, ht⟩]) ∨
      (st.head = ctaBarBump r t ∧ st.tail = []) ∨
      (∃ n, st.head = ctaBarWait T r t n ∧ st.tail = []))) := by
  simp only [threadSteps, threadK11, threadExch, List.mem_append] at h
  by_cases ht : t < W
  · simp only [ht, ↓reduceDIte, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with (((rfl | (rfl | rfl)) | (rfl | rfl | rfl)) | (rfl | rfl)) |
        ((rfl | (rfl | rfl)) | (rfl | rfl | rfl))
    · exact ⟨.inl rfl, .inl (.inl ⟨1, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inl (.inr (.inr ⟨ht, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inl ⟨ht, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inr (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inr (.inr ⟨1, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inl ⟨2, rfl, rfl⟩)⟩
    · exact ⟨.inr rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inl ⟨3, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inl (.inr (.inr ⟨ht, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inl ⟨ht, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inr (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inr (.inr ⟨2, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
  · simp only [ht, ↓reduceDIte, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with (((rfl | rfl) | (rfl | rfl | rfl)) | (rfl | rfl)) |
        ((rfl | rfl) | (rfl | rfl | rfl))
    · exact ⟨.inl rfl, .inl (.inl ⟨1, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inr (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inr (.inr ⟨1, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inl ⟨2, rfl, rfl⟩)⟩
    · exact ⟨.inr rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inl ⟨3, rfl, rfl⟩)⟩
    · exact ⟨.inl rfl, .inr (.inr (.inl ⟨rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inr (.inr (.inr ⟨2, rfl, rfl⟩))⟩
    · exact ⟨.inl rfl, .inl (.inr (.inl ⟨rfl, rfl⟩))⟩

theorem perThread_sound (T : Nat) (hT : W ≤ T) (P : Params W) : (perThreadComp T hT P).Sound where
  cta0 r st hst := by
    simp only [perThreadComp, perThreadCta0, List.mem_cons, List.not_mem_nil, or_false] at hst
    rcases hst with rfl | rfl | rfl | rfl | rfl | rfl <;>
      refine ⟨idleSeg_footprintSound _, rfl, .inl rfl, fun x hx => ?_⟩ <;>
      simp only [ev, Step.emits, List.mem_singleton] at hx <;> subst hx
    · exact ⟨rfl, fixedFree_word_bump .., fun _ => by simp [emitE, ctaEntry]⟩
    · exact ⟨rfl, fixedFree_word_wait .., fun _ => by simp [emitE, ctaExit]⟩
    · exact ⟨rfl, fixedFree_word_bump .., fun _ => by simp [emitE, ctaEntry]⟩
    · exact ⟨rfl, fixedFree_word_wait .., fun _ => by simp [emitE, ctaExit]⟩
    · exact ⟨rfl, fixedFree_word_bump .., fun _ => by simp [emitE, ctaEntry]⟩
    · exact ⟨rfl, fixedFree_word_wait .., fun _ => by simp [emitE, ctaExit]⟩
  cta0Barriers r := by
    apply barrierOk_of_filter
    simp only [perThreadComp]
    rw [cta0_filter_bar]
    intro k e hk; simp at hk
  cta0Last r := ⟨scanSeg_sound P r, rfl⟩
  lanes a pl _ hpl := by
    simp only [perThreadComp] at hpl
    cases hth : thrOf W T a with
    | none => rw [hth] at hpl; cases hpl
    | some rt =>
      obtain ⟨r, t⟩ := rt
      rw [hth] at hpl
      simp only [Option.some.injEq] at hpl; subst hpl
      obtain rfl := thrOf_eq_some hth
      refine ⟨⟨fun st hst => ?_, idleSeg_footprintSound _, fun c hc => ?_,
        fun st hst x hx tr b htr _ => ?_, ?_⟩, fun st hst x hx => ?_⟩
      · obtain ⟨hseg, hgrp⟩ := mem_threadSteps hst
        refine ⟨?_, ?_, ?_, ?_⟩
        · rcases hseg with h | h <;> rw [h]
          · exact idleSeg_footprintSound _
          · exact exchThreadSeg_sound T P r t.val
        · rcases hseg with h | h <;> rw [h] <;> rfl
        · intro x hx
          simp only [Step.emits, List.mem_cons] at hx
          rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
            rw [h1, h2] at hx
          · simp only [List.not_mem_nil, or_false] at hx; subst hx; rfl
          · simp only [List.not_mem_nil, or_false] at hx; subst hx; rfl
          · rcases hx with rfl | hx
            · rfl
            · simp only [List.mem_singleton] at hx; subst hx; rfl
          · rcases hx with rfl | hx
            · rfl
            · simp only [List.mem_singleton] at hx; subst hx; rfl
          · simp only [List.not_mem_nil, or_false] at hx; subst hx; rfl
          · simp only [List.not_mem_nil, or_false] at hx; subst hx; rfl
        · rcases hgrp with (⟨_, _, h2⟩ | ⟨_, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨_, h2⟩ | ⟨_, _, h2⟩)
          · exact .inl h2
          · exact .inl h2
          · exact .inr ⟨_, _, _, _, _, _, _, h1, h2, rfl, rfl⟩
          · exact .inr ⟨_, _, _, _, _, _, _, h1, h2, rfl, rfl⟩
          · exact .inl h2
          · exact .inl h2
      · simp only [thr_cta?, Option.some.injEq] at hc; subst hc; rfl
      · obtain ⟨-, hgrp⟩ := mem_threadSteps hst
        simp only [Step.emits, List.mem_cons] at hx
        rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
          rw [h1, h2] at hx
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [emitE, threadEntry] at htr
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [emitE, threadExit] at htr
        · rcases hx with rfl | hx
          · simp [pubE_thr, emitE] at htr
          · simp only [List.mem_singleton] at hx; subst hx; simp [pubS_thr, emitE] at htr
        · rcases hx with rfl | hx
          · simp [conE_thr, emitE] at htr
          · simp only [List.mem_singleton] at hx; subst hx; simp [conS_thr, emitE] at htr
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [ctaBarBump, emitE] at htr
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [ctaBarWait, emitE] at htr
      · apply barrierOk_of_filter
        simp only [threadPlan]
        rw [threadSteps_filter_bar]
        exact ctaSkelN_ok (roster_perThread_ctaBar T hT P r) (ctaRoster_nodup T r)
          (mem_ctaRoster t.isLt) (ctaRoster_length T r)
      · obtain ⟨-, hgrp⟩ := mem_threadSteps hst
        simp only [Step.emits, List.mem_cons] at hx
        rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
          rw [h1, h2] at hx
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; exact fixedFree_word_wait ..
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; exact fixedFree_word_bump ..
        · rcases hx with rfl | hx
          · exact fixedFree_word_wait ..
          · simp only [List.mem_singleton] at hx; subst hx; exact fixedFree_word_bump ..
        · rcases hx with rfl | hx
          · exact fixedFree_word_wait ..
          · simp only [List.mem_singleton] at hx; subst hx; exact fixedFree_word_bump ..
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; exact fixedFree_ctaBar_bump r
        · simp only [List.not_mem_nil, or_false] at hx; subst hx; exact fixedFree_ctaBar_wait r _

theorem perThread_structural (T : Nat) (hT : W ≤ T) (P : Params W) :
    (perThreadComp T hT P).Structural where
  sound := perThread_sound T hT P
  lanesNoTransfer a pl _ hpl st hst x hx tr := by
    simp only [perThreadComp] at hpl
    cases hth : thrOf W T a with
    | none => rw [hth] at hpl; cases hpl
    | some rt =>
      obtain ⟨r, t⟩ := rt
      rw [hth] at hpl; simp only [Option.some.injEq] at hpl; subst hpl
      obtain ⟨-, hgrp⟩ := mem_threadSteps hst
      simp only [Step.emits, List.mem_cons] at hx
      rcases hgrp with (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) | (⟨_, h1, h2⟩ | ⟨h1, h2⟩ | ⟨_, h1, h2⟩) <;>
        rw [h1, h2] at hx
      · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [emitE, threadEntry]
      · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [emitE, threadExit]
      · rcases hx with rfl | hx
        · simp [pubE_thr, emitE]
        · simp only [List.mem_singleton] at hx; subst hx; simp [pubS_thr, emitE]
      · rcases hx with rfl | hx
        · simp [conE_thr, emitE]
        · simp only [List.mem_singleton] at hx; subst hx; simp [conS_thr, emitE]
      · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [ctaBarBump, emitE]
      · simp only [List.not_mem_nil, or_false] at hx; subst hx; simp [ctaBarWait, emitE]

/-! ## 5. Component occurrences and `perThread_writesIn` -/

section writes
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

theorem plan_thr (r : Fin W) {t : Nat} (ht : t < T) :
    plan P (perThreadComp T hT P) (thr r t) = some (threadPlan T P r t) := by
  rw [plan_lane (ctaOf_thr r t)]
  simp [perThreadComp, thrOf_thr r ht]

theorem plan_other {a : Agent} (hc : ctaOf W a = none) (ht : thrOf W T a = none) :
    plan P (perThreadComp T hT P) a = none := by
  rw [plan_lane hc]
  simp [perThreadComp, ht]

theorem len_perThreadCta0 (r : Fin W) : (perThreadCta0 T r).length = 6 := rfl

theorem flat_perThreadCta0 (r : Fin W) :
    flat (perThreadCta0 T r) =
      [emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
       emitE (cta r 0) (ctaExit perCta (cta0Cta r) 1 T),
       emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
       emitE (cta r 0) (ctaExit perCta (cta0Cta r) 2 T),
       emitE (cta r 0) (ctaEntry perCta (cta0Cta r)),
       emitE (cta r 0) (ctaExit perCta (cta0Cta r) 3 T)] := rfl

theorem flat_perThread_pre_len (r : Fin W) :
    (flat (pre (perThreadComp T hT P) r 0)).length = 6 := rfl

theorem flat_perThread_take7 (r : Fin W) :
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 7)).length = 7 := by
  simp [ctaSteps, pre, perThreadComp, perThreadCta0, mainSteps, flat, Step.emits, ev]

theorem flat_perThread_take6 (r : Fin W) :
    (flat ((ctaSteps P (perThreadComp T hT P) r 0).take 6)).length = 6 := by
  simp [ctaSteps, pre, perThreadComp, perThreadCta0, mainSteps, flat, Step.emits, ev]
end writes

#axiomsClean ctaOf_thr
/--
info: Trust assumptions used by ctaOf_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions ctaOf_thr
#axiomsClean thr_cta?
/--
info: Trust assumptions used by thr_cta?:
  none
-/
#guard_msgs in
#print_trust_assumptions thr_cta?
#axiomsClean thr_rankOf
/--
info: Trust assumptions used by thr_rankOf:
  none
-/
#guard_msgs in
#print_trust_assumptions thr_rankOf
#axiomsClean thrOf_thr
/--
info: Trust assumptions used by thrOf_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions thrOf_thr
#axiomsClean thrOf_eq_some
/--
info: Trust assumptions used by thrOf_eq_some:
  none
-/
#guard_msgs in
#print_trust_assumptions thrOf_eq_some
#axiomsClean thrOf_cta
/--
info: Trust assumptions used by thrOf_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions thrOf_cta
#axiomsClean thr_inj
/--
info: Trust assumptions used by thr_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions thr_inj
#axiomsClean thr_ne_cta
/--
info: Trust assumptions used by thr_ne_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions thr_ne_cta
#axiomsClean entW_ne_extW
/--
info: Trust assumptions used by entW_ne_extW:
  none
-/
#guard_msgs in
#print_trust_assumptions entW_ne_extW
#axiomsClean entW_inj
/--
info: Trust assumptions used by entW_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions entW_inj
#axiomsClean extW_inj
/--
info: Trust assumptions used by extW_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions extW_inj
#axiomsClean metaCell_entW
/--
info: Trust assumptions used by metaCell_entW:
  none
-/
#guard_msgs in
#print_trust_assumptions metaCell_entW
#axiomsClean metaCell_extW
/--
info: Trust assumptions used by metaCell_extW:
  none
-/
#guard_msgs in
#print_trust_assumptions metaCell_extW
#axiomsClean accessibleAt_entW_cta
/--
info: Trust assumptions used by accessibleAt_entW_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions accessibleAt_entW_cta
#axiomsClean accessibleAt_extW_cta
/--
info: Trust assumptions used by accessibleAt_extW_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions accessibleAt_extW_cta
#axiomsClean accessibleAt_entW_thr
/--
info: Trust assumptions used by accessibleAt_entW_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions accessibleAt_entW_thr
#axiomsClean accessibleAt_extW_thr
/--
info: Trust assumptions used by accessibleAt_extW_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions accessibleAt_extW_thr
#axiomsClean ctaRoster_length
/--
info: Trust assumptions used by ctaRoster_length:
  none
-/
#guard_msgs in
#print_trust_assumptions ctaRoster_length
#axiomsClean ctaRoster_nodup
/--
info: Trust assumptions used by ctaRoster_nodup:
  none
-/
#guard_msgs in
#print_trust_assumptions ctaRoster_nodup
#axiomsClean mem_ctaRoster
/--
info: Trust assumptions used by mem_ctaRoster:
  none
-/
#guard_msgs in
#print_trust_assumptions mem_ctaRoster
#axiomsClean mem_ctaRoster_iff
/--
info: Trust assumptions used by mem_ctaRoster_iff:
  none
-/
#guard_msgs in
#print_trust_assumptions mem_ctaRoster_iff
#axiomsClean exWThread_subset_exW
/--
info: Trust assumptions used by exWThread_subset_exW:
  none
-/
#guard_msgs in
#print_trust_assumptions exWThread_subset_exW
#axiomsClean exchThread_unique_writer
/--
info: Trust assumptions used by exchThread_unique_writer:
  none
-/
#guard_msgs in
#print_trust_assumptions exchThread_unique_writer
#axiomsClean exchThread_disjoint
/--
info: Trust assumptions used by exchThread_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions exchThread_disjoint
#axiomsClean exchThread_cover
/--
info: Trust assumptions used by exchThread_cover:
  none
-/
#guard_msgs in
#print_trust_assumptions exchThread_cover
#axiomsClean exchThreadSeg_sound
/--
info: Trust assumptions used by exchThreadSeg_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions exchThreadSeg_sound
#axiomsClean roster_perThread_ctaBar
/--
info: Trust assumptions used by roster_perThread_ctaBar:
  none
-/
#guard_msgs in
#print_trust_assumptions roster_perThread_ctaBar
#axiomsClean cta0_filter_bar
/--
info: Trust assumptions used by cta0_filter_bar:
  none
-/
#guard_msgs in
#print_trust_assumptions cta0_filter_bar
#axiomsClean threadSteps_filter_bar
/--
info: Trust assumptions used by threadSteps_filter_bar:
  none
-/
#guard_msgs in
#print_trust_assumptions threadSteps_filter_bar
#axiomsClean fixedFree_word_bump
/--
info: Trust assumptions used by fixedFree_word_bump:
  none
-/
#guard_msgs in
#print_trust_assumptions fixedFree_word_bump
#axiomsClean fixedFree_word_wait
/--
info: Trust assumptions used by fixedFree_word_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions fixedFree_word_wait
#axiomsClean fixedFree_ctaBar_bump
/--
info: Trust assumptions used by fixedFree_ctaBar_bump:
  none
-/
#guard_msgs in
#print_trust_assumptions fixedFree_ctaBar_bump
#axiomsClean fixedFree_ctaBar_wait
/--
info: Trust assumptions used by fixedFree_ctaBar_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions fixedFree_ctaBar_wait
#axiomsClean mem_threadSteps
/--
info: Trust assumptions used by mem_threadSteps:
  none
-/
#guard_msgs in
#print_trust_assumptions mem_threadSteps
#axiomsClean perThread_sound
/--
info: Trust assumptions used by perThread_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_sound
#axiomsClean perThread_structural
/--
info: Trust assumptions used by perThread_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_structural
#axiomsClean plan_thr
/--
info: Trust assumptions used by plan_thr:
  none
-/
#guard_msgs in
#print_trust_assumptions plan_thr
#axiomsClean plan_other
/--
info: Trust assumptions used by plan_other:
  none
-/
#guard_msgs in
#print_trust_assumptions plan_other
#axiomsClean len_perThreadCta0
/--
info: Trust assumptions used by len_perThreadCta0:
  none
-/
#guard_msgs in
#print_trust_assumptions len_perThreadCta0
#axiomsClean flat_perThreadCta0
/--
info: Trust assumptions used by flat_perThreadCta0:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_perThreadCta0
#axiomsClean flat_perThread_pre_len
/--
info: Trust assumptions used by flat_perThread_pre_len:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_perThread_pre_len
#axiomsClean flat_perThread_take7
/--
info: Trust assumptions used by flat_perThread_take7:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_perThread_take7
#axiomsClean flat_perThread_take6
/--
info: Trust assumptions used by flat_perThread_take6:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_perThread_take6

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadModel
