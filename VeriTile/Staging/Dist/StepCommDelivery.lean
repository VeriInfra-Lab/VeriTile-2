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

end StepComm

end VeriTile.Dist
