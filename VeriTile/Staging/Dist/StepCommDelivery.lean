/- C1 for delivery choices (#51; owner's decision of 2026-12-08 on #55 G2 (a)).

UNSIGNED. Everything in this file is a candidate for the C1 sign-off, not a certificate.
It changes no frozen row: the signed `Reserves` still gives `.delivery _` no reservation,
and the signed `step_comm_canonical_reachable` keeps covering agent choices only.

`DeliveryReserves` reserves, for a delivery ticket, every pending transfer with that
ticket: its owner, the transfer, the accesses of its completion event, its sources when
it reads them on delivery, and its completion counter. It also requires that such a
transfer exists; without that, `[x, .delivery n]` could deliver a transfer that `x`
itself just initiated, which the reverse order cannot. `ReservesAll` combines it with the
signed `Reserves`, and `step_comm_choices` is C1 over every pair of choices.

Proof outline. The agent/agent case is `step_comm_canonical_reachable`. The delivery
owner is reserved, so `Independent` forbids any agent of the other side to cover it as a
fence caller (`FencedBefore`, `PendingFence`) or to own it (`PendingArrival`). The other
side's new transfers write reserved cells only, so the `free` premise survives;
`InFlight` counts are order-insensitive and the completion counter is reserved
(`value_skip`). With the canonical writer, `deliverMemory` changes only reserved cells,
to values fixed by the transfer, its data and the counter's old value. Reachable
configurations have every pending `start` below the history length (`pendingStart_run`),
so an agent step never creates a second transfer with an existing ticket. -/
import VeriTile.Staging.Dist.StepComm

namespace VeriTile.Dist
open VeriTile.Triton (MemCell)
open private deliverMemory bumpMem from VeriTile.Dist.Exec

variable {P : Type}

/-- UNSIGNED (#51). Reservation of a delivery choice (proposal D1 (a), D2 (a) on #51). -/
def DeliveryReserves (s : Config P) (ticket : Nat) (r : Resources) : Prop :=
  (∃ o ∈ s.pending, o.start = ticket) ∧ ∀ o ∈ s.pending, o.start = ticket →
    o.owner ∈ r.agents ∧ o.transfer ∈ r.transfers ∧
    (∀ k p m, (k,p,m) ∈ (Event.complete o.transfer).accesses →
      (k.reads → p ∈ r.reads) ∧ (k.writes → p ∈ r.writes)) ∧
    (o.values = none → ∀ p ∈ o.transfer.src, p ∈ r.reads) ∧
    (∀ b, o.transfer.completion = some b → b.counter ∈ r.counters)

/-- UNSIGNED (#51). The signed `Reserves` for agents, `DeliveryReserves` for deliveries. -/
def ReservesAll (l : Launch P) (s : Config P) : Choice → Resources → Prop
  | .agent a, r => Reserves l s (.agent a) r
  | .delivery n, r => DeliveryReserves s n r

namespace StepComm

/-! ### Pending tickets -/

theorem fire_news {l : Launch P} {m : Machine} {x : Emission} {mem pending v}
    (f : Fire l m x mem pending v) : pending = m.pending ∨
      ∃ o, pending = o :: m.pending ∧ o.owner = x.actor ∧ x.event = .initiate o.transfer ∧
        o.start = m.history.length := by
  cases f <;> simp

/-- The transfers a group adds: initiated by its members, with tickets in its own range. -/
theorem fireGroup_news {l : Launch P} {a : Agent} {m final : Machine} {es vs}
    (g : FireGroup l a m es final vs) :
    ∃ news, final.pending = news ++ m.pending ∧ ∀ o ∈ news,
      (∃ x ∈ es, o.owner = x.actor ∧ x.event = .initiate o.transfer) ∧
      m.history.length ≤ o.start ∧ o.start < m.history.length + es.length := by
  induction g with
  | nil => exact ⟨[], by simp, by simp⟩
  | @cons s x mem pending v xs final vs access available ordered fire rest ih =>
    obtain ⟨news, pend, each⟩ := ih
    simp only [List.length_append, List.length_singleton] at each
    rcases fire_news fire with p0 | ⟨o, p0, own, ev, st⟩
    · refine ⟨news, by rw [pend, p0], fun o h => ?_⟩
      obtain ⟨⟨y, hy, e⟩, lo, hi⟩ := each o h
      exact ⟨⟨y, List.mem_cons_of_mem _ hy, e⟩, by omega, by simp; omega⟩
    · refine ⟨news ++ [o], by rw [pend, p0]; simp, fun o' h => ?_⟩
      rcases List.mem_append.1 h with h | h
      · obtain ⟨⟨y, hy, e⟩, lo, hi⟩ := each o' h
        exact ⟨⟨y, List.mem_cons_of_mem _ hy, e⟩, by omega, by simp; omega⟩
      · rw [List.mem_singleton.1 h]
        exact ⟨⟨x, List.mem_cons_self, own, ev⟩, by omega, by simp; omega⟩

/-- Every pending ticket is below the history length. -/
def PendingStart (s : Config P) : Prop := ∀ o ∈ s.pending, o.start < s.history.length

theorem pendingStart_step {l : Launch P} {s u : Config P} {c : Choice}
    (inv : PendingStart s) (move : step l s c u) : PendingStart u := by
  cases move with
  | segment => intro o ho; have := inv o ho; simp; omega
  | @fire a h t k final values atPC owned events =>
    obtain ⟨news, pend, each⟩ := fireGroup_news events
    obtain ⟨hist, _, _⟩ := fireGroup_shape events
    intro o ho
    change o ∈ final.pending at ho
    change o.start < final.history.length
    rw [hist, List.length_append, List.length_map]
    rw [pend] at ho
    rcases List.mem_append.1 ho with ho | ho
    · exact (each o ho).2.2
    · have := inv o ho; omega
  | deliver outstanding =>
    intro o ho
    have : o ∈ s.pending := by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at ho ⊢; tauto
    have := inv o this; simp; omega

theorem pendingStart_run {l : Launch P} {σ₀ : DistState} {pre : Schedule} {s : Config P}
    (reach : Run l (l.initial σ₀) pre s) : PendingStart s := by
  have go : ∀ {u v : Config P} {cs}, Run l u cs v → PendingStart u → PendingStart v := by
    intro u v cs run
    induction run with
    | nil => exact id
    | cons move _ ih => exact fun inv => ih (pendingStart_step inv move)
  exact go reach (by intro o ho; simp [Launch.initial] at ho)

/-- What an agent step adds to the pending transfers. -/
theorem step_news {l : Launch P} {s s' : Config P} {x : Agent} {r : Resources}
    (move : step l s (.agent x) s') (res : Reserves l s (.agent x) r) :
    ∃ news, s'.pending = news ++ s.pending ∧ ∀ o ∈ news, o.owner ∈ r.agents ∧
      (∀ p ∈ o.transfer.dst, p ∈ r.writes) ∧ s.history.length ≤ o.start := by
  cases move with
  | segment => exact ⟨[], rfl, by simp⟩
  | @fire _ h t k final values atPC owned events =>
    obtain ⟨_, each⟩ := reserves_waiting res atPC
    obtain ⟨news, pend, own⟩ := fireGroup_news events
    refine ⟨news, pend, fun o ho => ?_⟩
    obtain ⟨⟨y, hy, e, ev⟩, lo, _⟩ := own o ho
    obtain ⟨actor, _, _, _, inits⟩ := each y hy
    exact ⟨e ▸ actor, (inits _ ev).2, lo⟩

/-! ### Fences between independent owners -/

theorem no_common_caller {ra rb : Resources} (apart : Independent ra rb) {c i j : Agent}
    (hi : i ∈ ra.agents) (hj : j ∈ rb.agents) (ci : FenceCovers c i) (cj : FenceCovers c j) : False := by
  rcases ci with rfl | ⟨cc, g, t, rfl, rfl⟩
  · exact fenceCovers_apart apart hi hj cj
  · rcases cj with e | ⟨cc', g', t', e1, rfl⟩
    · subst e; exact (apart.1 _ hi _ hj).2 (by simp [Agent.within, Agent.cta?])
    · cases e1; exact (apart.1 _ hi _ hj).1 (within_refl _)

theorem fencedBefore_mono {m m' : Machine} {x y : Outstanding} {occs}
    (hist : m'.history = m.history ++ occs) (h : FencedBefore m x y) : FencedBefore m' x y := by
  obtain ⟨nx, ny, ⟨c, i, md, cx, cy, lo, hi, at_⟩, rest⟩ := h
  exact ⟨nx, ny, ⟨c, i, md, cx, cy, lo, hi, by rw [hist]; exact getElem?_bind_append at_⟩, rest⟩

/-- A fence that orders `y` after some `x` in `m'` is already in `m`, if every fence
`m'` adds is by an agent that cannot cover `y`'s owner. -/
theorem fencedBefore_of_appended {m m' : Machine} {x y : Outstanding} {occs : List Occurrence}
    (hist : m'.history = m.history ++ occs)
    (nocover : ∀ o ∈ occs, ∀ c md, o.event? = some (c, .fence (.shmem md)) → ¬ FenceCovers c y.owner)
    (h : FencedBefore m' x y) : FencedBefore m x y := by
  obtain ⟨nx, ny, ⟨c, i, md, cx, cy, lo, hi, at_⟩, rest⟩ := h
  refine ⟨nx, ny, ⟨c, i, md, cx, cy, lo, hi, ?_⟩, rest⟩
  rw [hist] at at_
  by_cases lt : i < m.history.length
  · rwa [List.getElem?_append_left lt] at at_
  · rw [List.getElem?_append_right (by omega)] at at_
    cases ho : occs[i - m.history.length]? with
    | none => rw [ho] at at_; cases at_
    | some o =>
      rw [ho] at at_
      exact absurd cy (nocover o (List.mem_of_getElem? ho) c md at_)

/-! ### Traces with one completion -/

theorem trace_deliver (s : Machine) (o : Outstanding) (mem pending) :
    Machine.trace ⟨mem, s.history ++ [.delivered o.owner o.transfer o.start], pending⟩ =
      s.trace ++ [(o.owner, .complete o.transfer)] := by
  simp [Machine.trace, List.filterMap_append, Occurrence.event?]

theorem inFlight_drop_complete {X E : Trace} {a : Agent} {t : Transfer} {p : Addr}
    (h : InFlight (X ++ [(a, .complete t)] ++ E) p) : InFlight (X ++ E) p := by
  obtain ⟨u, pos, mem⟩ := h
  refine ⟨u, ?_, mem⟩
  have hi : (X ++ [(a, Event.complete t)] ++ E).countP (fun x : Agent × Event => x.2 = Event.initiate u) =
      (X ++ E).countP (fun x : Agent × Event => x.2 = Event.initiate u) := by simp [List.countP_append]
  have hc : (X ++ E).countP (fun x : Agent × Event => x.2 = Event.complete u) ≤
      (X ++ [(a, Event.complete t)] ++ E).countP (fun x : Agent × Event => x.2 = Event.complete u) := by
    simp only [List.countP_append]; omega
  unfold Transfer.pending at pos ⊢; omega

theorem inFlight_add_complete {X E : Trace} {a : Agent} {t : Transfer} {p : Addr}
    (hp : p ∉ t.dst) (h : InFlight (X ++ E) p) : InFlight (X ++ [(a, .complete t)] ++ E) p := by
  obtain ⟨u, pos, mem⟩ := h
  refine ⟨u, ?_, mem⟩
  have ne : ¬ t = u := by rintro rfl; exact hp mem
  simp only [Transfer.pending, List.countP_append, List.countP_cons, List.countP_nil] at pos ⊢
  simp only [Event.complete.injEq, ne, decide_false]; simp; omega

theorem value_skip_complete {init : Counter → Nat} {X E : Trace} {a : Agent} {t : Transfer}
    {c : Counter} (skip : ∀ b, t.completion = some b → b.counter ≠ c) :
    Counter.value init (X ++ [(a, .complete t)] ++ E) c = Counter.value init (X ++ E) c :=
  value_skip (by intro z hz b hb; rw [List.mem_singleton.1 hz] at hb; exact skip b hb)

/-! ### The memory effect of a delivery under the canonical writer -/

theorem putCell_eq {w : CellWrites} (canonical : ∀ s p v, w.put s p v = s.putCell p v) :
    w.put = DistState.putCell := by funext s p v; exact canonical s p v

theorem foldl_put_other (L : List (Addr × MemCell)) (σ : DistState) {q : Addr}
    (hq : q ∉ L.map Prod.fst) :
    (L.foldl (fun acc (pv : Addr × MemCell) => acc.putCell pv.1 pv.2) σ).cell q = σ.cell q := by
  induction L generalizing σ with
  | nil => rfl
  | cons pv L ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at hq
    rw [List.foldl_cons, ih _ hq.2, DistState.cell_putCell_ne _ hq.1]

theorem foldl_put_key (L : List (Addr × MemCell)) (σ τ : DistState) {q : Addr}
    (hq : q ∈ L.map Prod.fst) :
    (L.foldl (fun acc (pv : Addr × MemCell) => acc.putCell pv.1 pv.2) σ).cell q =
      (L.foldl (fun acc (pv : Addr × MemCell) => acc.putCell pv.1 pv.2) τ).cell q := by
  induction L generalizing σ τ with
  | nil => cases hq
  | cons pv L ih =>
    rw [List.foldl_cons, List.foldl_cons]
    by_cases e : q ∈ L.map Prod.fst
    · exact ih _ _ e
    · rw [foldl_put_other _ _ e, foldl_put_other _ _ e]
      have : q = pv.1 := by simpa [e] using hq
      subst this; simp

theorem foldl_put_frame (L : List (Addr × MemCell)) (σ : DistState) :
    (L.foldl (fun acc (pv : Addr × MemCell) => acc.putCell pv.1 pv.2) σ).numRanks = σ.numRanks ∧
    (L.foldl (fun acc (pv : Addr × MemCell) => acc.putCell pv.1 pv.2) σ).context = σ.context := by
  induction L generalizing σ with
  | nil => exact ⟨rfl, rfl⟩
  | cons pv L ih => rw [List.foldl_cons]; exact ih _

/-- The data a delivery copies. -/
noncomputable def deliverData (s : Machine) (o : Outstanding) : List MemCell :=
  o.values.getD (o.transfer.src.map s.mem.cell)

/-- The cells a delivery writes. -/
def deliverKeys (o : Outstanding) (data : List MemCell) (b : Bump) : Set Addr :=
  {q | q ∈ (o.transfer.dst.zip data).map Prod.fst ∨ b.counter = .word q}

theorem deliverMemory_eq {w : CellWrites} (canonical : ∀ s p v, w.put s p v = s.putCell p v)
    (s : Machine) (o : Outstanding) (b : Bump) (old : Nat) :
    deliverMemory w s o b old =
      (match b.counter with
        | .word p => fun σ : DistState => σ.putCell p (.of .nat (b.op.apply old b.amount))
        | _ => id)
      (((o.transfer.dst.zip (deliverData s o)).foldl
        (fun acc (pv : Addr × MemCell) => acc.putCell pv.1 pv.2) s.mem)) := by
  simp only [deliverMemory, bumpMem, putCell_eq canonical, deliverData]
  cases b.counter <;> rfl

theorem deliver_other {w : CellWrites} (canonical : ∀ s p v, w.put s p v = s.putCell p v)
    (s : Machine) (o : Outstanding) (b : Bump) (old : Nat) {q : Addr}
    (hq : q ∉ deliverKeys o (deliverData s o) b) :
    (deliverMemory w s o b old).cell q = s.mem.cell q := by
  simp only [deliverKeys, Set.mem_setOf_eq, not_or] at hq
  rw [deliverMemory_eq canonical]
  cases hb : b.counter with
  | word p =>
    have : q ≠ p := fun e => hq.2 (e ▸ hb)
    simp only [DistState.cell_putCell_ne _ this]
    exact foldl_put_other _ _ hq.1
  | phase => exact foldl_put_other _ _ hq.1
  | rendezvous => exact foldl_put_other _ _ hq.1
  | delivered => exact foldl_put_other _ _ hq.1

theorem deliver_key {w : CellWrites} (canonical : ∀ s p v, w.put s p v = s.putCell p v)
    (s t : Machine) (o : Outstanding) (b : Bump) (old : Nat)
    (data : deliverData s o = deliverData t o) {q : Addr}
    (hq : q ∈ deliverKeys o (deliverData s o) b) :
    (deliverMemory w s o b old).cell q = (deliverMemory w t o b old).cell q := by
  rw [deliverMemory_eq canonical, deliverMemory_eq canonical, ← data]
  simp only [deliverKeys, Set.mem_setOf_eq] at hq
  cases hb : b.counter with
  | word p =>
    by_cases e : q = p
    · subst e; simp
    · simp only [DistState.cell_putCell_ne _ e]
      exact foldl_put_key _ _ _ (hq.resolve_right (fun h => e (by rw [hb] at h; cases h; rfl)))
  | phase => exact foldl_put_key _ _ _ (hq.resolve_right (by rw [hb]; simp))
  | rendezvous => exact foldl_put_key _ _ _ (hq.resolve_right (by rw [hb]; simp))
  | delivered => exact foldl_put_key _ _ _ (hq.resolve_right (by rw [hb]; simp))

theorem deliver_frame {w : CellWrites} (canonical : ∀ s p v, w.put s p v = s.putCell p v)
    (s : Machine) (o : Outstanding) (b : Bump) (old : Nat) :
    (deliverMemory w s o b old).numRanks = s.mem.numRanks ∧
    (deliverMemory w s o b old).context = s.mem.context := by
  rw [deliverMemory_eq canonical]
  obtain ⟨n, c⟩ := foldl_put_frame (o.transfer.dst.zip (deliverData s o)) s.mem
  cases b.counter <;> exact ⟨n, c⟩

/-- The cells a reserved delivery writes are reserved writes. -/
theorem deliverKeys_sub {o : Outstanding} {data : List MemCell} {b : Bump} {r : Resources}
    (bound : o.transfer.completion = some b)
    (acc : ∀ k p m, (k,p,m) ∈ (Event.complete o.transfer).accesses →
      (k.reads → p ∈ r.reads) ∧ (k.writes → p ∈ r.writes)) :
    ∀ q ∈ deliverKeys o data b, q ∈ r.writes := by
  intro q hq
  rcases hq with hq | hq
  · have hd : q ∈ o.transfer.dst := by
      obtain ⟨⟨q', v⟩, hm, rfl⟩ := List.mem_map.1 hq
      exact (List.of_mem_zip hm).1
    exact (acc .store q .plain (by simp [Event.accesses, hd])).2 rfl
  · have h := acc b.op.kind q b.mode (by simp [Event.accesses, bound, Bump.accesses, hq])
    cases hop : b.op <;> simp only [hop, SignalOp.kind] at h <;> exact h.2 rfl

/-- The cells a reserved delivery reads are reserved reads. -/
theorem deliver_reads {o : Outstanding} {b : Bump} {r : Resources}
    (bound : o.transfer.completion = some b)
    (acc : ∀ k p m, (k,p,m) ∈ (Event.complete o.transfer).accesses →
      (k.reads → p ∈ r.reads) ∧ (k.writes → p ∈ r.writes))
    (src : o.values = none → ∀ p ∈ o.transfer.src, p ∈ r.reads) :
    (∀ p, b.op = .add → b.counter = .word p → p ∈ r.reads) ∧
    ∀ s t : Machine, (∀ q ∈ r.reads, s.mem.cell q = t.mem.cell q) → deliverData s o = deliverData t o := by
  constructor
  · intro p add hp
    have h := acc b.op.kind p b.mode (by simp [Event.accesses, bound, Bump.accesses, hp])
    exact h.1 (by simp [add, SignalOp.kind, AccessKind.reads])
  · intro s t agree
    simp only [deliverData]
    cases hv : o.values with
    | some v => rfl
    | none =>
      simp only [Option.getD_none, List.map_inj_left]
      exact fun p hp => agree p (src hv p hp)

/-! ### Pending-fence guards across a delivery -/

theorem pendingFence_shrink {m m' : Machine} {e : Emission} {occs : List Occurrence}
    (hist : m'.history = m.history ++ occs)
    (nofence : ∀ z ∈ occs, ∀ c md, z.event? ≠ some (c, .fence (.shmem md)))
    (pend : ∀ z ∈ m'.pending, z ∈ m.pending) (h : PendingFence m' e) : PendingFence m e := by
  rcases h with ⟨old, mem, i, mode, b, p, r, nbi, cov, lt, at_, rest⟩ | ⟨arr, old, mem, own, bnd⟩
  · refine .inl ⟨old, pend old mem, i, mode, b, p, r, nbi, cov, lt, ?_, rest⟩
    rw [hist] at at_
    by_cases lt' : i < m.history.length
    · rwa [List.getElem?_append_left lt'] at at_
    · rw [List.getElem?_append_right (by omega)] at at_
      cases ho : occs[i - m.history.length]? with
      | none => rw [ho] at at_; cases at_
      | some z => rw [ho] at at_; exact absurd at_ (nofence z (List.mem_of_getElem? ho) _ _)
  · exact .inr ⟨arr, old, pend old mem, own, bnd⟩

theorem pendingFence_drop {m m' : Machine} {e : Emission} {o : Outstanding} {occs : List Occurrence}
    (hist : m'.history = m.history ++ occs) (pend : ∀ z ∈ m.pending, z = o ∨ z ∈ m'.pending)
    (cov : ¬ FenceCovers e.actor o.owner) (h : PendingFence m e) : PendingFence m' e := by
  rcases h with ⟨old, mem, i, mode, b, p, r, nbi, cv, lt, at_, rest⟩ | ⟨arr, old, mem, own, bnd⟩
  · rcases pend old mem with rfl | mem'
    · exact absurd cv cov
    · exact .inl ⟨old, mem', i, mode, b, p, r, nbi, cv, lt, by rw [hist]; exact getElem?_bind_append at_, rest⟩
  · rcases pend old mem with rfl | mem'
    · exact absurd (.inl own.symm) cov
    · exact .inr ⟨arr, old, mem', own, bnd⟩

theorem delivered_not_fence (o : Outstanding) :
    ∀ z ∈ [Occurrence.delivered o.owner o.transfer o.start], ∀ c md,
      z.event? ≠ some (c, .fence (.shmem md)) := by
  intro z hz c md; rw [List.mem_singleton.1 hz]; simp [Occurrence.event?]

/-! ### Lists and resources -/

theorem split_news {news L pre post : List Outstanding} {o : Outstanding}
    (eq : news ++ L = pre ++ o :: post) (fresh : o ∉ news) :
    ∃ pre0, pre = news ++ pre0 ∧ L = pre0 ++ o :: post := by
  induction news generalizing pre with
  | nil => exact ⟨pre, rfl, eq⟩
  | cons y ys ih =>
    cases pre with
    | nil =>
      simp only [List.cons_append, List.nil_append, List.cons.injEq] at eq
      exact absurd (eq.1 ▸ List.mem_cons_self) fresh
    | cons z zs =>
      simp only [List.cons_append, List.cons.injEq] at eq
      obtain ⟨rfl, eq⟩ := eq
      obtain ⟨pre0, rfl, h⟩ := ih eq (fun h => fresh (List.mem_cons_of_mem _ h))
      exact ⟨pre0, rfl, h⟩

theorem mem_mid {α : Type} {a b c : List α} {z : α} (h : z ∈ b ++ c) : z ∈ a ++ b ++ c := by
  rcases List.mem_append.1 h with h | h
  · exact List.mem_append_left _ (List.mem_append_right _ h)
  · exact List.mem_append_right _ h

theorem independent_symm {x y : Resources} (h : Independent x y) : Independent y x :=
  ⟨fun a ha b hb => ⟨(h.1 b hb a ha).2, (h.1 b hb a ha).1⟩, h.2.2.1, h.2.1, h.2.2.2.1.symm,
    h.2.2.2.2.symm⟩

theorem writes_apart {x y : Resources} (h : Independent x y) {q : Addr} (hx : q ∈ x.writes)
    (hy : q ∈ y.reads ∨ q ∈ y.writes) : False :=
  Set.disjoint_left.1 h.2.1 hx hy

/-- The frame of a known agent step (as in `step_comm_canonical_reachable`). -/
theorem step_frame {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v) {S S' : Config P} {z : Agent}
    {r : Resources} (move : step l S (.agent z) S') (res : Reserves l S (.agent z) r)
    (cas : CasCursors S) :
    Ovr S'.mem S.mem S'.mem r.writes z ∧ S'.pc = Function.update S.pc z (S'.pc z) := by
  obtain ⟨T', move', ovr, pcs⟩ := step_transfer sound canonical move res cas rfl (fun _ _ => rfl)
    rfl (fun _ _ _ h => h) (fun _ _ _ _ => rfl) (fun _ _ h => h)
  cases step_agent_det move' move
  exact ⟨ovr, pcs⟩

theorem adds_trace {m m' : Machine} {occs : List Occurrence}
    (hist : m'.history = m.history ++ occs) :
    m'.trace = m.trace ++ occs.filterMap Occurrence.event? := by
  simp [Machine.trace, hist, List.filterMap_append]

/-! ### Agent step, then a delivery -/

theorem comm_agent_delivery {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {s s1 final : Config P} {x : Agent} {n : Nat} {ra rd : Resources}
    (inv : PendingStart s) (cas : CasCursors s)
    (f1 : step l s (.agent x) s1) (f2 : step l s1 (.delivery n) final)
    (ha : Reserves l s (.agent x) ra) (hd : DeliveryReserves s n rd) (apart : Independent ra rd) :
    ∃ sw, Run l s [.delivery n, .agent x] sw ∧ sw.mem = final.mem ∧ sw.pc = final.pc := by
  have xin : x ∈ ra.agents := ha.1
  obtain ⟨⟨o0, o0mem, o0st⟩, hdall⟩ := hd
  obtain ⟨news, pend1, newsP⟩ := step_news f1 ha
  obtain ⟨occA, _, histA, _, evA, _⟩ := step_adds f1 ha
  obtain ⟨fx, px⟩ := step_frame sound canonical f1 ha cas
  cases f2 with
  | @deliver pre1 post1 o b old outstanding bound counter ordered disjointSignal access free =>
  have fresh : o ∉ news := fun h => by
    have := (newsP o h).2.2; have := inv o0 o0mem; omega
  obtain ⟨pre0, rfl, sOut⟩ := split_news (pend1 ▸ outstanding) fresh
  have omem : o ∈ s.pending := by rw [sOut]; simp
  obtain ⟨oown, _, oacc, osrc, octr⟩ := hdall o omem rfl
  have keysW := deliverKeys_sub (data := deliverData s.toMachine o) bound oacc
  obtain ⟨sigR, dataEq⟩ := deliver_reads bound oacc osrc
  have outA : ∀ q, q ∈ rd.reads ∨ q ∈ rd.writes → q ∉ ra.writes := fun q hq hw =>
    writes_apart apart hw hq
  -- the delivery first, from `s`
  have skipA : ∀ c, c ∈ rd.counters → ∀ z ∈ occA.filterMap Occurrence.event?, ∀ b', z.2.bump? = some b' →
      b'.counter ≠ c := by
    intro c hc z hz b' hb' e
    obtain ⟨o', ho', ev⟩ := List.mem_filterMap.1 hz
    exact Set.disjoint_left.1 apart.2.2.2.1 ((evA o' ho' z.1 z.2 ev).2.1 b' hb') (e ▸ hc)
  have cnt : b.op = .add → s1.count? l.initialCount b.counter = s.count? l.initialCount b.counter :=
    fun add => count_eq (fun p hp => fx.2.2.1 p (outA p (.inl (sigR p add hp)))) (fun _ => by
      rw [adds_trace histA, ← List.append_nil (s.trace ++ _), value_skip (skipA _ (octr b bound)),
        List.append_nil])
  have d1 : step l s (.delivery o.start) { s with
      mem := deliverMemory l.cells s.toMachine o b old
      pending := pre0 ++ post1
      history := s.history ++ [.delivered o.owner o.transfer o.start] } :=
    step.deliver sOut bound (fun add => (cnt add).symm.trans (counter add))
      (fun prior hp h => ordered prior (mem_mid hp)
        (fencedBefore_mono histA h))
      disjointSignal access
      (fun k p m hk other ho => free k p m hk other (mem_mid ho))
  set t1 : Config P := { s with
      mem := deliverMemory l.cells s.toMachine o b old
      pending := pre0 ++ post1
      history := s.history ++ [.delivered o.owner o.transfer o.start] } with ht1
  have keyOut : ∀ q, q ∈ ra.reads ∨ q ∈ ra.writes → q ∉ deliverKeys o (deliverData s.toMachine o) b :=
    fun q hq hk => writes_apart (independent_symm apart) (keysW q hk) hq
  have tr1 : t1.trace = s.trace ++ [(o.owner, .complete o.transfer)] := trace_deliver _ _ _ _
  obtain ⟨sw, g2, ox, psw⟩ := step_transfer (T := t1) sound canonical f1 ha cas rfl
    (fun q hq => deliver_other canonical _ _ _ _ (keyOut q hq))
    (by rw [(deliver_frame canonical _ _ _ _).2])
    (fun p _ E h => by rw [tr1] at h; exact inFlight_drop_complete h)
    (fun c hc _ E => by
      rw [tr1]
      exact value_skip_complete (fun b' hb' e => by
        cases bound.symm.trans hb'
        exact Set.disjoint_left.1 apart.2.2.2.1 hc (e ▸ octr b bound)))
    (fun e _ h => pendingFence_shrink (occs := [_]) rfl (delivered_not_fence o)
      (fun z hz => by
        change z ∈ pre0 ++ post1 at hz
        rw [sOut]; rcases List.mem_append.1 hz with h | h <;> simp [h]) h)
  refine ⟨sw, .cons d1 (.cons g2 (.nil _)), ?_, ?_⟩
  · obtain ⟨dn, dc⟩ := deliver_frame canonical s.toMachine o b old
    obtain ⟨dn1, dc1⟩ := deliver_frame canonical s1.toMachine o b old
    have dataEq1 : deliverData s1.toMachine o = deliverData s.toMachine o :=
      dataEq _ _ (fun q hq => fx.2.2.1 q (outA q (.inl hq)))
    apply distState_ext
    · show sw.mem.numRanks = (deliverMemory l.cells s1.toMachine o b old).numRanks
      rw [ox.1, dn1, fx.1]; exact dn
    · intro q
      show sw.mem.cell q = (deliverMemory l.cells s1.toMachine o b old).cell q
      by_cases qa : q ∈ ra.writes
      · rw [ox.2.1 q qa, deliver_other canonical _ _ _ _ (dataEq1 ▸ keyOut q (.inr qa))]
      · rw [ox.2.2.1 q qa]
        by_cases qk : q ∈ deliverKeys o (deliverData s.toMachine o) b
        · exact deliver_key canonical _ _ _ _ _ dataEq1.symm qk
        · rw [deliver_other canonical _ _ _ _ qk, deliver_other canonical _ _ _ _ (dataEq1 ▸ qk)]
          exact (fx.2.2.1 q qa).symm
    · intro z
      show sw.mem.context z = (deliverMemory l.cells s1.toMachine o b old).context z
      rw [dc1]
      by_cases zx : z = x
      · subst zx; exact ox.2.2.2.1
      · rw [ox.2.2.2.2 z zx, fx.2.2.2.2 z zx]; show (deliverMemory _ _ _ _ _).context z = _; rw [dc]
  · show sw.pc = s1.pc
    rw [psw]; conv_rhs => rw [px]

/-! ### A delivery, then an agent step -/

theorem comm_delivery_agent {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {s s1 final : Config P} {x : Agent} {n : Nat} {ra rd : Resources} (cas : CasCursors s)
    (f1 : step l s (.delivery n) s1) (f2 : step l s1 (.agent x) final)
    (ha : Reserves l s (.agent x) ra) (hd : DeliveryReserves s n rd) (apart : Independent ra rd) :
    ∃ sw, Run l s [.agent x, .delivery n] sw ∧ sw.mem = final.mem ∧ sw.pc = final.pc := by
  have xin : x ∈ ra.agents := ha.1
  have cas1 := casCursors_step sound cas f1
  cases f1 with
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
  have omem : o ∈ s.pending := by rw [outstanding]; simp
  obtain ⟨oown, _, oacc, osrc, octr⟩ := hd.2 o omem rfl
  have keysW := deliverKeys_sub (data := deliverData s.toMachine o) bound oacc
  obtain ⟨sigR, dataEq⟩ := deliver_reads bound oacc osrc
  have outA : ∀ q, q ∈ rd.reads ∨ q ∈ rd.writes → q ∉ ra.writes := fun q hq hw =>
    writes_apart apart hw hq
  have keyOut : ∀ q, q ∈ ra.reads ∨ q ∈ ra.writes → q ∉ deliverKeys o (deliverData s.toMachine o) b :=
    fun q hq hk => writes_apart (independent_symm apart) (keysW q hk) hq
  set s1 : Config P := { s with
      mem := deliverMemory l.cells s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } with hs1
  have cell1 : ∀ q, q ∈ ra.reads ∨ q ∈ ra.writes → s1.mem.cell q = s.mem.cell q :=
    fun q hq => deliver_other canonical _ _ _ _ (keyOut q hq)
  have ctx1 : s1.mem.context = s.mem.context := (deliver_frame canonical _ _ _ _).2
  have tr1 : s1.trace = s.trace ++ [(o.owner, .complete o.transfer)] := trace_deliver _ _ _ _
  have ha1 : Reserves l s1 (.agent x) ra :=
    reserves_transfer sound ha f2 rfl (fun q hq => cell1 q (.inl hq)) (by rw [ctx1])
  have noCov : ¬ FenceCovers x o.owner := fenceCovers_apart apart xin oown
  obtain ⟨fz, pz⟩ := step_frame sound canonical f2 ha1 cas1
  obtain ⟨t1, g1, oy, pt1⟩ := step_transfer (T := s) sound canonical f2 ha1 cas1 rfl
    (fun q hq => (cell1 q hq).symm) (by rw [ctx1])
    (fun p hp E h => by
      rw [tr1]
      exact inFlight_add_complete (fun hd => writes_apart (independent_symm apart)
        ((oacc .store p .plain (by simp [Event.accesses, hd])).2 rfl) hp) h)
    (fun c hc _ E => by
      rw [tr1, value_skip_complete]
      intro b' hb' e
      cases bound.symm.trans hb'
      exact Set.disjoint_left.1 apart.2.2.2.1 hc (e ▸ octr b bound))
    (fun e actor h => pendingFence_drop (occs := [_]) rfl
      (fun z hz => by
        rw [outstanding] at hz
        change z = o ∨ z ∈ pre ++ post
        rcases List.mem_append.1 hz with h | h
        · exact .inr (List.mem_append_left _ h)
        · rcases List.mem_cons.1 h with h | h
          · exact .inl h
          · exact .inr (List.mem_append_right _ h))
      (fenceCovers_apart apart actor oown) h)
  -- now the delivery, from `t1`
  obtain ⟨news, pendT, newsP⟩ := step_news g1 ha
  obtain ⟨occA, _, histA, _, evA, _⟩ := step_adds g1 ha
  have skipA : ∀ z ∈ occA.filterMap Occurrence.event?, ∀ b', z.2.bump? = some b' →
      b'.counter ≠ b.counter := by
    intro z hz b' hb' e
    obtain ⟨o', ho', ev⟩ := List.mem_filterMap.1 hz
    exact Set.disjoint_left.1 apart.2.2.2.1 ((evA o' ho' z.1 z.2 ev).2.1 b' hb') (e ▸ octr b bound)
  have cnt : b.op = .add → t1.count? l.initialCount b.counter = s.count? l.initialCount b.counter :=
    fun add => count_eq (fun p hp => oy.2.2.1 p (outA p (.inl (sigR p add hp)))) (fun _ => by
      rw [adds_trace histA, ← List.append_nil (s.trace ++ _), value_skip skipA, List.append_nil])
  have tOut : t1.pending = (news ++ pre) ++ o :: post := by rw [pendT, outstanding]; simp
  have d2 : step l t1 (.delivery o.start) { t1 with
      mem := deliverMemory l.cells t1.toMachine o b old
      pending := (news ++ pre) ++ post
      history := t1.history ++ [.delivered o.owner o.transfer o.start] } :=
    step.deliver tOut bound (fun add => (cnt add).trans (counter add))
      (fun prior hp h => by
        rcases List.mem_append.1 hp with hp | hp
        · rcases List.mem_append.1 hp with hp | hp
          · obtain ⟨_, _, ⟨c, _, _, cx, cy, _⟩, _⟩ := h
            exact no_common_caller apart (newsP prior hp).1 oown cx cy
          · exact ordered prior (List.mem_append_left _ hp) (fencedBefore_of_appended histA
              (fun z hz c md ev => fenceCovers_apart apart ((evA z hz c _ ev).1) oown) h)
        · exact ordered prior (List.mem_append_right _ hp) (fencedBefore_of_appended histA
            (fun z hz c md ev => fenceCovers_apart apart ((evA z hz c _ ev).1) oown) h))
      disjointSignal access
      (fun k p m hk other ho hp => by
        rcases List.mem_append.1 ho with ho | ho
        · rcases List.mem_append.1 ho with ho | ho
          · exact writes_apart apart ((newsP other ho).2.1 p hp) (kind_mem (oacc k p m hk))
          · exact free k p m hk other (List.mem_append_left _ ho) hp
        · exact free k p m hk other (List.mem_append_right _ ho) hp)
  refine ⟨_, .cons g1 (.cons d2 (.nil _)), ?_, ?_⟩
  · obtain ⟨dn, dc⟩ := deliver_frame canonical s.toMachine o b old
    obtain ⟨dnt, dct⟩ := deliver_frame canonical t1.toMachine o b old
    have dataEqT : deliverData t1.toMachine o = deliverData s.toMachine o :=
      dataEq _ _ (fun q hq => oy.2.2.1 q (outA q (.inl hq)))
    apply distState_ext
    · show (deliverMemory l.cells t1.toMachine o b old).numRanks = final.mem.numRanks
      rw [dnt, oy.1, fz.1]; exact dn.symm
    · intro q
      show (deliverMemory l.cells t1.toMachine o b old).cell q = final.mem.cell q
      by_cases qk : q ∈ deliverKeys o (deliverData s.toMachine o) b
      · have qa : q ∉ ra.writes := fun h => keyOut q (.inr h) qk
        rw [deliver_key canonical _ _ _ _ _ dataEqT (dataEqT ▸ qk), fz.2.2.1 q qa]
      · rw [deliver_other canonical _ _ _ _ (dataEqT ▸ qk)]
        by_cases qa : q ∈ ra.writes
        · exact oy.2.1 q qa
        · rw [oy.2.2.1 q qa, fz.2.2.1 q qa]
          exact (deliver_other canonical _ _ _ _ qk).symm
    · intro z
      show (deliverMemory l.cells t1.toMachine o b old).context z = final.mem.context z
      rw [dct]
      by_cases zx : z = x
      · subst zx; exact oy.2.2.2.1
      · rw [oy.2.2.2.2 z zx, fz.2.2.2.2 z zx]; show _ = (deliverMemory _ _ _ _ _).context z; rw [dc]
  · show t1.pc = final.pc
    rw [pt1, pz, Function.update_self]

/-! ### Two deliveries -/

theorem comm_delivery_delivery {l : Launch P}
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {s s1 final : Config P} {n1 n2 : Nat} {r1 r2 : Resources}
    (f1 : step l s (.delivery n1) s1) (f2 : step l s1 (.delivery n2) final)
    (h1 : DeliveryReserves s n1 r1) (h2 : DeliveryReserves s n2 r2) (apart : Independent r1 r2) :
    ∃ sw, Run l s [.delivery n2, .delivery n1] sw ∧ sw.mem = final.mem ∧ sw.pc = final.pc := by
  cases f1 with
  | @deliver pre1 post1 o1 b1 old1 out1 bound1 counter1 ordered1 sig1 access1 free1 =>
  set s1 : Config P := { s with
      mem := deliverMemory l.cells s.toMachine o1 b1 old1
      pending := pre1 ++ post1
      history := s.history ++ [.delivered o1.owner o1.transfer o1.start] } with hs1
  cases f2 with
  | @deliver pre2 post2 o2 b2 old2 out2 bound2 counter2 ordered2 sig2 access2 free2 =>
  change pre1 ++ post1 = pre2 ++ o2 :: post2 at out2
  have m1 : o1 ∈ s.pending := by rw [out1]; simp
  have m2 : o2 ∈ s.pending := by
    have : o2 ∈ pre1 ++ post1 := by rw [out2]; simp
    rw [out1]; rcases List.mem_append.1 this with h | h <;> simp [h]
  obtain ⟨own1, _, acc1, src1, ctr1⟩ := h1.2 o1 m1 rfl
  obtain ⟨own2, _, acc2, src2, ctr2⟩ := h2.2 o2 m2 rfl
  have keysW1 := deliverKeys_sub (data := deliverData s.toMachine o1) bound1 acc1
  have keysW2 := deliverKeys_sub (data := deliverData s.toMachine o2) bound2 acc2
  obtain ⟨sigR1, dataEq1⟩ := deliver_reads bound1 acc1 src1
  obtain ⟨sigR2, dataEq2⟩ := deliver_reads bound2 acc2 src2
  have out12 : ∀ q, q ∈ r2.reads ∨ q ∈ r2.writes → q ∉ deliverKeys o1 (deliverData s.toMachine o1) b1 :=
    fun q hq hk => writes_apart apart (keysW1 q hk) hq
  have out21 : ∀ q, q ∈ r1.reads ∨ q ∈ r1.writes → q ∉ deliverKeys o2 (deliverData s.toMachine o2) b2 :=
    fun q hq hk => writes_apart (independent_symm apart) (keysW2 q hk) hq
  have ctrNe : b1.counter ≠ b2.counter := fun e =>
    Set.disjoint_left.1 apart.2.2.2.1 (ctr1 b1 bound1) (e ▸ ctr2 b2 bound2)
  -- pending lists, up to permutation
  have perm1 : s.pending.Perm (o1 :: o2 :: (pre2 ++ post2)) := by
    rw [out1]; refine List.perm_middle.trans (List.Perm.cons _ ?_)
    rw [out2]; exact List.perm_middle
  obtain ⟨A, B, sOut⟩ := List.append_of_mem m2
  have permAB : (A ++ B).Perm (o1 :: (pre2 ++ post2)) := by
    have := (sOut ▸ perm1 : (A ++ o2 :: B).Perm _)
    exact (List.perm_middle.symm.trans (this.trans (List.Perm.swap _ _ _))).cons_inv
  have inAB : ∀ z ∈ A ++ B, z = o1 ∨ z ∈ pre2 ++ post2 := fun z hz => by
    simpa using permAB.mem_iff.1 hz
  obtain ⟨C, D, abOut⟩ := List.append_of_mem (permAB.mem_iff.2 List.mem_cons_self)
  have inCD : ∀ z ∈ C ++ D, z ∈ pre2 ++ post2 := fun z hz =>
    ((List.perm_middle.symm.trans (abOut ▸ permAB)).cons_inv).mem_iff.1 hz
  have sub21 : ∀ z ∈ pre2 ++ post2, z ∈ pre1 ++ post1 := fun z hz => by
    rw [out2]; rcases List.mem_append.1 hz with h | h <;> simp [h]
  have tr1 : s1.trace = s.trace ++ [(o1.owner, .complete o1.transfer)] := trace_deliver _ _ _ _
  -- the second delivery first, from `s`
  have cnt2 : b2.op = .add → s1.count? l.initialCount b2.counter = s.count? l.initialCount b2.counter :=
    fun add => count_eq (fun p hp => deliver_other canonical _ _ _ _ (out12 p (.inl (sigR2 p add hp))))
      (fun _ => by
        rw [tr1, ← List.append_nil (s.trace ++ _), value_skip_complete, List.append_nil]
        intro b' hb' e; cases bound1.symm.trans hb'; exact ctrNe e)
  have d2 : step l s (.delivery o2.start) { s with
      mem := deliverMemory l.cells s.toMachine o2 b2 old2
      pending := A ++ B
      history := s.history ++ [.delivered o2.owner o2.transfer o2.start] } :=
    step.deliver sOut bound2 (fun add => (cnt2 add).symm.trans (counter2 add))
      (fun prior hp h => by
        rcases inAB prior hp with rfl | hp
        · obtain ⟨_, _, ⟨c, _, _, cx, cy, _⟩, _⟩ := h
          exact no_common_caller apart own1 own2 cx cy
        · exact ordered2 prior hp (fencedBefore_mono (occs := [_]) rfl h))
      sig2 access2
      (fun k p m hk other ho hp => by
        rcases inAB other ho with rfl | ho
        · exact writes_apart apart ((acc1 .store p .plain (by simp [Event.accesses, hp])).2 rfl)
            (kind_mem (acc2 k p m hk))
        · exact free2 k p m hk other ho hp)
  set t1 : Config P := { s with
      mem := deliverMemory l.cells s.toMachine o2 b2 old2
      pending := A ++ B
      history := s.history ++ [.delivered o2.owner o2.transfer o2.start] } with ht1
  have trT : t1.trace = s.trace ++ [(o2.owner, .complete o2.transfer)] := trace_deliver _ _ _ _
  have cnt1 : b1.op = .add → t1.count? l.initialCount b1.counter = s.count? l.initialCount b1.counter :=
    fun add => count_eq (fun p hp => deliver_other canonical _ _ _ _ (out21 p (.inl (sigR1 p add hp))))
      (fun _ => by
        rw [trT, ← List.append_nil (s.trace ++ _), value_skip_complete, List.append_nil]
        intro b' hb' e; cases bound2.symm.trans hb'; exact ctrNe e.symm)
  have d1 : step l t1 (.delivery o1.start) { t1 with
      mem := deliverMemory l.cells t1.toMachine o1 b1 old1
      pending := C ++ D
      history := t1.history ++ [.delivered o1.owner o1.transfer o1.start] } :=
    step.deliver abOut bound1 (fun add => (cnt1 add).trans (counter1 add))
      (fun prior hp h => ordered1 prior (sub21 prior (inCD prior hp))
        (fencedBefore_of_appended (occs := [_]) rfl
          (fun z hz c md ev => absurd ev (delivered_not_fence o2 z hz c md)) h))
      sig1 access1
      (fun k p m hk other ho hp => free1 k p m hk other (sub21 other (inCD other ho)) hp)
  refine ⟨_, .cons d2 (.cons d1 (.nil _)), ?_, ?_⟩
  · obtain ⟨dn1, dc1⟩ := deliver_frame canonical s.toMachine o1 b1 old1
    obtain ⟨dn2, dc2⟩ := deliver_frame canonical s.toMachine o2 b2 old2
    have dataT1 : deliverData t1.toMachine o1 = deliverData s.toMachine o1 :=
      dataEq1 _ _ (fun q hq => deliver_other canonical _ _ _ _ (out21 q (.inl hq)))
    have dataS2 : deliverData s1.toMachine o2 = deliverData s.toMachine o2 :=
      dataEq2 _ _ (fun q hq => deliver_other canonical _ _ _ _ (out12 q (.inl hq)))
    apply distState_ext
    · show (deliverMemory l.cells t1.toMachine o1 b1 old1).numRanks =
        (deliverMemory l.cells s1.toMachine o2 b2 old2).numRanks
      rw [(deliver_frame canonical t1.toMachine o1 b1 old1).1,
        (deliver_frame canonical s1.toMachine o2 b2 old2).1]
      exact dn2.trans dn1.symm
    · intro q
      show (deliverMemory l.cells t1.toMachine o1 b1 old1).cell q =
        (deliverMemory l.cells s1.toMachine o2 b2 old2).cell q
      by_cases k1 : q ∈ deliverKeys o1 (deliverData s.toMachine o1) b1
      · have k2 : q ∉ deliverKeys o2 (deliverData s.toMachine o2) b2 :=
          out21 q (.inr (keysW1 q k1))
        exact (deliver_key canonical t1.toMachine s.toMachine o1 b1 old1 dataT1
          (by rw [dataT1]; exact k1)).trans
          (deliver_other canonical s1.toMachine o2 b2 old2 (by rw [dataS2]; exact k2)).symm
      · have k1' : q ∉ deliverKeys o1 (deliverData t1.toMachine o1) b1 := by rw [dataT1]; exact k1
        by_cases k2 : q ∈ deliverKeys o2 (deliverData s.toMachine o2) b2
        · exact (deliver_other canonical t1.toMachine o1 b1 old1 k1').trans
            (deliver_key canonical s.toMachine s1.toMachine o2 b2 old2 dataS2.symm k2)
        · have k2' : q ∉ deliverKeys o2 (deliverData s1.toMachine o2) b2 := by rw [dataS2]; exact k2
          exact ((deliver_other canonical t1.toMachine o1 b1 old1 k1').trans
            (deliver_other canonical s.toMachine o2 b2 old2 k2)).trans
            ((deliver_other canonical s1.toMachine o2 b2 old2 k2').trans
              (deliver_other canonical s.toMachine o1 b1 old1 k1)).symm
    · intro z
      show (deliverMemory l.cells t1.toMachine o1 b1 old1).context z =
        (deliverMemory l.cells s1.toMachine o2 b2 old2).context z
      rw [(deliver_frame canonical t1.toMachine o1 b1 old1).2,
        (deliver_frame canonical s1.toMachine o2 b2 old2).2]
      exact (congrFun dc2 z).trans (congrFun dc1 z).symm
  · rfl

/-! ### Distinct tickets, and determinism of a delivery -/

/-- Pending tickets are below the history length and pairwise distinct. -/
def Tickets (s : Config P) : Prop :=
  PendingStart s ∧ (s.pending.map Outstanding.start).Nodup

theorem fireGroup_news_nodup {l : Launch P} {a : Agent} {m final : Machine} {es vs}
    (g : FireGroup l a m es final vs) :
    ∃ news, final.pending = news ++ m.pending ∧ (news.map Outstanding.start).Nodup ∧
      ∀ o ∈ news, m.history.length ≤ o.start := by
  induction g with
  | nil => exact ⟨[], by simp, by simp, by simp⟩
  | @cons s x mem pending v xs final vs access available ordered fire rest ih =>
    obtain ⟨news, pend, nd, each⟩ := ih
    simp only [List.length_append, List.length_singleton] at each
    rcases fire_news fire with p0 | ⟨o, p0, _, _, st⟩
    · exact ⟨news, by rw [pend, p0], nd, fun o h => by have := each o h; omega⟩
    · refine ⟨news ++ [o], by rw [pend, p0]; simp, ?_, fun o' h => ?_⟩
      · rw [List.map_append, List.nodup_append]
        refine ⟨nd, by simp, fun x hx y hy e => ?_⟩
        obtain ⟨o', ho', rfl⟩ := List.mem_map.1 hx
        simp only [List.map_cons, List.map_nil, List.mem_singleton] at hy
        have := each o' ho'; omega
      · rcases List.mem_append.1 h with h | h
        · have := each o' h; omega
        · rw [List.mem_singleton.1 h]; omega

theorem tickets_step {l : Launch P} {s u : Config P} {c : Choice}
    (inv : Tickets s) (move : step l s c u) : Tickets u := by
  refine ⟨pendingStart_step inv.1 move, ?_⟩
  cases move with
  | segment => exact inv.2
  | @fire a h t k final values atPC owned events =>
    obtain ⟨news, pend, nd, each⟩ := fireGroup_news_nodup events
    change (final.pending.map Outstanding.start).Nodup
    rw [pend, List.map_append, List.nodup_append]
    refine ⟨nd, inv.2, fun x hx y hy e => ?_⟩
    obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hx
    obtain ⟨o', ho', rfl⟩ := List.mem_map.1 hy
    have := each o ho; have := inv.1 o' ho'; omega
  | deliver outstanding =>
    have nd := inv.2; rw [outstanding] at nd
    exact nd.sublist ((List.Sublist.append_left (List.sublist_cons_self _ _) _).map _)

theorem tickets_run {l : Launch P} {σ₀ : DistState} {pre : Schedule} {s : Config P}
    (reach : Run l (l.initial σ₀) pre s) : Tickets s := by
  have go : ∀ {u v : Config P} {cs}, Run l u cs v → Tickets u → Tickets v := by
    intro u v cs run
    induction run with
    | nil => exact id
    | cons move _ ih => exact fun inv => ih (tickets_step inv move)
  exact go reach ⟨by intro o ho; simp [Launch.initial] at ho, by simp [Launch.initial]⟩

theorem split_unique {α : Type} {pre post pre' post' : List α} {o : α}
    (nd : (pre ++ o :: post).Nodup) (e : pre ++ o :: post = pre' ++ o :: post') :
    pre = pre' ∧ post = post' := by
  induction pre generalizing pre' with
  | nil =>
    cases pre' with
    | nil => simp only [List.nil_append, List.cons.injEq] at e; exact ⟨rfl, e.2⟩
    | cons z zs =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at e
      obtain ⟨rfl, rfl⟩ := e
      exact absurd (by simp) (List.nodup_cons.1 nd).1
  | cons z zs ih =>
    cases pre' with
    | nil =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at e
      obtain ⟨rfl, rfl⟩ := e
      exact absurd (by simp) (List.nodup_cons.1 nd).1
    | cons z' zs' =>
      simp only [List.cons_append, List.cons.injEq] at e
      obtain ⟨rfl, e⟩ := e
      obtain ⟨h1, h2⟩ := ih (List.nodup_cons.1 nd).2 e
      exact ⟨by rw [h1], h2⟩

theorem bumpMem_set {w : CellWrites} {σ : DistState} {b : Bump} (set : b.op = .set) (old old' : Nat) :
    bumpMem w σ b old = bumpMem w σ b old' := by
  unfold bumpMem; split <;> simp [set, SignalOp.apply]

/-- With distinct tickets, a step of a given choice is deterministic. -/
theorem step_det {l : Launch P} {s u v : Config P} {c : Choice}
    (nd : (s.pending.map Outstanding.start).Nodup) (m : step l s c u) (m' : step l s c v) : u = v := by
  cases c with
  | agent x => exact step_agent_det m m'
  | delivery n =>
  generalize h1 : Choice.delivery n = c at m
  cases m with
  | segment => cases h1
  | fire => cases h1
  | @deliver pre post o b old out bound counter _ _ _ _ =>
  generalize h2 : Choice.delivery n = c at m'
  cases m' with
  | segment => cases h2
  | fire => cases h2
  | @deliver pre' post' o' b' old' out' bound' counter' _ _ _ _ =>
  cases h1; injection h2 with st
  have om : o ∈ s.pending := by rw [out]; simp
  have om' : o' ∈ s.pending := by rw [out']; simp
  cases List.inj_on_of_nodup_map nd om om' st
  cases bound.symm.trans bound'
  obtain ⟨rfl, rfl⟩ := split_unique (out ▸ nd.of_map _) (out.symm.trans out')
  have mem : deliverMemory l.cells s.toMachine o b old = deliverMemory l.cells s.toMachine o b old' := by
    cases op : b.op with
    | add => cases Option.some.inj ((counter op).symm.trans (counter' op)); rfl
    | set => unfold deliverMemory; exact bumpMem_set op _ _
  rw [mem]

/-! ### Persistence: an independent choice stays enabled -/

theorem persist_aa {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {s sx sy : Config P} {x y : Agent} {ra rb : Resources} (cas : CasCursors s)
    (fx : step l s (.agent x) sx) (fy : step l s (.agent y) sy)
    (ha : Reserves l s (.agent x) ra) (hb : Reserves l s (.agent y) rb) (apart : Independent ra rb) :
    ∃ u, step l sx (.agent y) u := by
  have xy : x ≠ y := fun e => (apart.1 x ha.1 y hb.1).1 (e ▸ within_refl x)
  obtain ⟨frx, px⟩ := step_frame sound canonical fx ha cas
  obtain ⟨occA, _, histA, _, evA, _⟩ := step_adds fx ha
  have ofA : ∀ z ∈ occA.filterMap Occurrence.event?, z.1 ∈ ra.agents ∧
      (∀ b, z.2.bump? = some b → b.counter ∈ ra.counters) ∧
      (∀ t, z.2 = .initiate t → ∀ p ∈ t.dst, p ∈ ra.writes) ∧ ∀ t, z.2 ≠ .complete t := by
    intro z hz
    obtain ⟨o, ho, e⟩ := List.mem_filterMap.1 hz
    exact evA o ho z.1 z.2 e
  obtain ⟨u, g, -, -⟩ := step_transfer (T := sx) sound canonical fy hb cas
    (by rw [px, Function.update_of_ne xy.symm])
    (fun q hq => frx.2.2.1 q (fun hw => writes_apart apart hw hq)) (frx.2.2.2.2 y xy.symm)
    (fun p hp E h => by
      rw [adds_trace histA] at h
      exact inFlight_of_inserted (fun z hz => (ofA z hz).2.2.2)
        (fun z hz t e hd => writes_apart apart ((ofA z hz).2.2.1 t e p hd) hp) h)
    (fun c hc _ E => by
      rw [adds_trace histA, value_skip]
      intro z hz b hb e
      exact Set.disjoint_left.1 apart.2.2.2.1 ((ofA z hz).2.1 b hb) (e ▸ hc))
    (fun e actor h => pendingFence_of_inserted (independent_symm apart) actor (step_adds fx ha) h)
  exact ⟨u, g⟩

theorem persist_ad {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {s sx sd : Config P} {x : Agent} {n : Nat} {ra rd : Resources} (cas : CasCursors s)
    (fx : step l s (.agent x) sx) (fd : step l s (.delivery n) sd)
    (ha : Reserves l s (.agent x) ra) (hd : DeliveryReserves s n rd) (apart : Independent ra rd) :
    ∃ u, step l sx (.delivery n) u := by
  obtain ⟨oy, _⟩ := step_frame sound canonical fx ha cas
  obtain ⟨news, pendT, newsP⟩ := step_news fx ha
  obtain ⟨occA, _, histA, _, evA, _⟩ := step_adds fx ha
  cases fd with
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
  have omem : o ∈ s.pending := by rw [outstanding]; simp
  obtain ⟨oown, _, oacc, osrc, octr⟩ := hd.2 o omem rfl
  obtain ⟨sigR, _⟩ := deliver_reads bound oacc osrc
  have skipA : ∀ z ∈ occA.filterMap Occurrence.event?, ∀ b', z.2.bump? = some b' →
      b'.counter ≠ b.counter := by
    intro z hz b' hb' e
    obtain ⟨o', ho', ev⟩ := List.mem_filterMap.1 hz
    exact Set.disjoint_left.1 apart.2.2.2.1 ((evA o' ho' z.1 z.2 ev).2.1 b' hb') (e ▸ octr b bound)
  have cnt : b.op = .add → sx.count? l.initialCount b.counter = s.count? l.initialCount b.counter :=
    fun add => count_eq (fun p hp => oy.2.2.1 p (fun hw => writes_apart apart hw (.inl (sigR p add hp))))
      (fun _ => by
        rw [adds_trace histA, ← List.append_nil (s.trace ++ _), value_skip skipA, List.append_nil])
  have tOut : sx.pending = (news ++ pre) ++ o :: post := by rw [pendT, outstanding]; simp
  refine ⟨_, step.deliver tOut bound (fun add => (cnt add).trans (counter add)) ?_ disjointSignal access ?_⟩
  · intro prior hp h
    rcases List.mem_append.1 hp with hp | hp
    · rcases List.mem_append.1 hp with hp | hp
      · obtain ⟨_, _, ⟨c, _, _, cx, cy, _⟩, _⟩ := h
        exact no_common_caller apart (newsP prior hp).1 oown cx cy
      · exact ordered prior (List.mem_append_left _ hp) (fencedBefore_of_appended histA
          (fun z hz c md ev => fenceCovers_apart apart ((evA z hz c _ ev).1) oown) h)
    · exact ordered prior (List.mem_append_right _ hp) (fencedBefore_of_appended histA
        (fun z hz c md ev => fenceCovers_apart apart ((evA z hz c _ ev).1) oown) h)
  · intro k p m hk other ho hp
    rcases List.mem_append.1 ho with ho | ho
    · rcases List.mem_append.1 ho with ho | ho
      · exact writes_apart apart ((newsP other ho).2.1 p hp) (kind_mem (oacc k p m hk))
      · exact free k p m hk other (List.mem_append_left _ ho) hp
    · exact free k p m hk other (List.mem_append_right _ ho) hp

theorem persist_da {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {s sx sd : Config P} {x : Agent} {n : Nat} {ra rd : Resources} (cas : CasCursors s)
    (fx : step l s (.agent x) sx) (fd : step l s (.delivery n) sd)
    (ha : Reserves l s (.agent x) ra) (hd : DeliveryReserves s n rd) (apart : Independent ra rd) :
    ∃ v, step l sd (.agent x) v := by
  cases fd with
  | @deliver pre post o b old sOut bound counter ordered disjointSignal access free =>
  have omem : o ∈ s.pending := by rw [sOut]; simp
  obtain ⟨_, _, oacc, _, octr⟩ := hd.2 o omem rfl
  have keysW := deliverKeys_sub (data := deliverData s.toMachine o) bound oacc
  have keyOut : ∀ q, q ∈ ra.reads ∨ q ∈ ra.writes → q ∉ deliverKeys o (deliverData s.toMachine o) b :=
    fun q hq hk => writes_apart (independent_symm apart) (keysW q hk) hq
  obtain ⟨v, g, -, -⟩ := step_transfer (T := { s with
      mem := deliverMemory l.cells s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }) sound canonical fx ha cas rfl
    (fun q hq => deliver_other canonical _ _ _ _ (keyOut q hq))
    (by rw [(deliver_frame canonical _ _ _ _).2])
    (fun p _ E h => by rw [trace_deliver] at h; exact inFlight_drop_complete h)
    (fun c hc _ E => by
      rw [trace_deliver]
      exact value_skip_complete (fun b' hb' e => by
        cases bound.symm.trans hb'
        exact Set.disjoint_left.1 apart.2.2.2.1 hc (e ▸ octr b bound)))
    (fun e _ h => pendingFence_shrink (occs := [_]) rfl (delivered_not_fence o)
      (fun z hz => by
        change z ∈ pre ++ post at hz
        rw [sOut]; rcases List.mem_append.1 hz with h | h <;> simp [h]) h)
  exact ⟨v, g⟩

theorem persist_dd {l : Launch P}
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {s s1 s2 : Config P} {n1 n2 : Nat} {r1 r2 : Resources}
    (f1 : step l s (.delivery n1) s1) (f2 : step l s (.delivery n2) s2)
    (h1 : DeliveryReserves s n1 r1) (h2 : DeliveryReserves s n2 r2) (apart : Independent r1 r2) :
    ∃ u, step l s1 (.delivery n2) u := by
  cases f1 with
  | @deliver pre1 post1 o1 b1 old1 out1 bound1 counter1 ordered1 sig1 access1 free1 =>
  cases f2 with
  | @deliver pre2 post2 o2 b2 old2 out2 bound2 counter2 ordered2 sig2 access2 free2 =>
  have m1 : o1 ∈ s.pending := by rw [out1]; simp
  have m2 : o2 ∈ s.pending := by rw [out2]; simp
  obtain ⟨own1, _, acc1, src1, ctr1⟩ := h1.2 o1 m1 rfl
  obtain ⟨own2, _, acc2, src2, ctr2⟩ := h2.2 o2 m2 rfl
  have keysW1 := deliverKeys_sub (data := deliverData s.toMachine o1) bound1 acc1
  obtain ⟨sigR2, _⟩ := deliver_reads bound2 acc2 src2
  have ne : o2 ≠ o1 := fun e => (apart.1 _ own1 _ own2).1 (e ▸ within_refl o2.owner)
  have ctrNe : b1.counter ≠ b2.counter := fun e =>
    Set.disjoint_left.1 apart.2.2.2.1 (ctr1 b1 bound1) (e ▸ ctr2 b2 bound2)
  -- `o2` is still pending after `o1` is delivered
  have perm1 : s.pending.Perm (o1 :: (pre1 ++ post1)) := by rw [out1]; exact List.perm_middle
  have m2' : o2 ∈ pre1 ++ post1 := by
    rcases List.mem_cons.1 (perm1.mem_iff.1 m2) with e | h
    · exact absurd e ne
    · exact h
  obtain ⟨C, D, cdOut⟩ := List.append_of_mem m2'
  have perm2 : (pre2 ++ post2).Perm (o1 :: (C ++ D)) := by
    have a : s.pending.Perm (o2 :: (pre2 ++ post2)) := by rw [out2]; exact List.perm_middle
    have b : s.pending.Perm (o2 :: o1 :: (C ++ D)) :=
      perm1.trans ((List.Perm.cons _ (cdOut ▸ List.perm_middle)).trans (List.Perm.swap _ _ _))
    exact (a.symm.trans b).cons_inv
  have inCD : ∀ z ∈ C ++ D, z ∈ pre2 ++ post2 := fun z hz =>
    perm2.mem_iff.2 (List.mem_cons_of_mem _ hz)
  have tr1 : Machine.trace ⟨deliverMemory l.cells s.toMachine o1 b1 old1,
      s.history ++ [.delivered o1.owner o1.transfer o1.start], pre1 ++ post1⟩ =
      s.trace ++ [(o1.owner, .complete o1.transfer)] := trace_deliver _ _ _ _
  refine ⟨_, step.deliver (s := { s with
      mem := deliverMemory l.cells s.toMachine o1 b1 old1
      pending := pre1 ++ post1
      history := s.history ++ [.delivered o1.owner o1.transfer o1.start] })
    (pre := C) (post := D) (o := o2) (b := b2) (old := old2) cdOut bound2 ?_ ?_ sig2 access2 ?_⟩
  · intro add
    refine (count_eq (fun p hp => deliver_other canonical _ _ _ _
      (fun hk => writes_apart apart (keysW1 p hk) (.inl (sigR2 p add hp)))) (fun _ => ?_)).trans
      (counter2 add)
    show Counter.value _ (Machine.trace ⟨_, _, _⟩) _ = _
    rw [tr1, ← List.append_nil (s.trace ++ _), value_skip_complete, List.append_nil]
    intro b' hb' e; cases bound1.symm.trans hb'; exact ctrNe e
  · intro prior hp h
    exact ordered2 prior (inCD prior hp) (fencedBefore_of_appended (occs := [_]) rfl
      (fun z hz c md ev => absurd ev (delivered_not_fence o1 z hz c md)) h)
  · intro k p m hk other ho
    exact free2 k p m hk other (inCD other ho)

/-! ### C1 over every choice -/

end StepComm

open StepComm in
/-- UNSIGNED candidate (#51): C1 over every pair of choices, with a delivery reserved by
`DeliveryReserves`. The agent/agent case is the signed `step_comm_canonical_reachable`. -/
theorem step_comm_choices {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {σ₀ : DistState} {pre : Schedule} {s final : Config P} {a b : Choice}
    (reach : Run l (l.initial σ₀) pre s)
    (first : Run l s [a,b] final) (ra rb : Resources) (ha : ReservesAll l s a ra)
    (hb : ReservesAll l s b rb) (apart : Independent ra rb) :
    ∃ swapped, Run l s [b,a] swapped ∧ swapped.mem = final.mem ∧ swapped.pc = final.pc := by
  obtain ⟨s1, f1, f2⟩ : ∃ s1, step l s a s1 ∧ step l s1 b final := by
    cases first with | cons m r => cases r with | cons m' r' => cases r'; exact ⟨_, m, m'⟩
  have cas := casCursors_run sound reach (casCursors_initial l σ₀)
  cases a with
  | agent x =>
    cases b with
    | agent y => exact step_comm_canonical_reachable sound canonical reach first ra rb ha hb apart
    | delivery n =>
      exact comm_agent_delivery sound canonical (pendingStart_run reach) cas f1 f2 ha hb apart
  | delivery n =>
    cases b with
    | agent y => exact comm_delivery_agent sound canonical cas f1 f2 hb ha (independent_symm apart)
    | delivery m => exact comm_delivery_delivery canonical f1 f2 ha hb apart

open StepComm in
/-- UNSIGNED candidate (#51): the diamond form of C1. Two independent choices that are both
enabled at a reachable configuration stay enabled after each other, and the two ways
round end in the same memory and cursors. -/
theorem step_diamond_choices {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {σ₀ : DistState} {pre : Schedule} {s sa sb : Config P} {a b : Choice}
    (reach : Run l (l.initial σ₀) pre s) (fa : step l s a sa) (fb : step l s b sb)
    (ra rb : Resources) (ha : ReservesAll l s a ra) (hb : ReservesAll l s b rb)
    (apart : Independent ra rb) :
    ∃ u v, step l sa b u ∧ step l sb a v ∧ u.mem = v.mem ∧ u.pc = v.pc := by
  have cas := casCursors_run sound reach (casCursors_initial l σ₀)
  obtain ⟨u, fu⟩ : ∃ u, step l sa b u := by
    cases a with
    | agent x =>
      cases b with
      | agent y => exact persist_aa sound canonical cas fa fb ha hb apart
      | delivery n => exact persist_ad sound canonical cas fa fb ha hb apart
    | delivery n =>
      cases b with
      | agent y => exact persist_da sound canonical cas fb fa hb ha (independent_symm apart)
      | delivery m => exact persist_dd canonical fa fb ha hb apart
  obtain ⟨sw, run, hm, hp⟩ := step_comm_choices sound canonical reach (.cons fa (.cons fu (.nil _)))
    ra rb ha hb apart
  obtain ⟨sb', g1, g2⟩ : ∃ sb', step l s b sb' ∧ step l sb' a sw := by
    cases run with | cons m r => cases r with | cons m' r' => cases r'; exact ⟨_, m, m'⟩
  cases step_det (tickets_run reach).2 g1 fb
  exact ⟨u, sw, fu, g2, hm.symm, hp.symm⟩

end VeriTile.Dist
