/- C1 repair (#51): `step_comm_canonical_reachable`, proved.

The former C1 `step_comm` (deleted by #51 decision D3 (a)) is false; two counterexamples are in
tests/lean/dist/StepCommAbstractWriter.lean (an abstract writer that changes
`numRanks`) and tests/lean/dist/StepCommUnreachableStart.lean (an unreachable
start whose waiting group puts a fence before a signal). The candidate below
keeps the conclusion of `step_comm` and adds two premises: the launch writes
cells with the canonical `putCell`, and the start is reachable from an initial
configuration. It is the signed C1 (bv package 2026-12-05, re-signed in the
M6 round 2026-12-07). It lives here because `Reserves` and `Independent` are
staging definitions.

Proof outline. Both choices are agents (a delivery has no reservation), and
the two agents differ. `step_transfer` replays a known step of one agent on a
configuration that agrees with its start on the reserved cells and on the
agent's context, and whose trace and pending transfers enable it no less; the
result differs from the replayed configuration only in the reserved writes
and the agent's context (`Ovr`). Footprint soundness and `NextLocal` cover a
segment; a group is a `CASGroup` in every reachable configuration
(`casCursors_run`), so a pending-fence guard looks only at fences already in
the history, and the other agent's fences and transfers never cover this
agent's (`pendingFence_of_inserted`). Applying it twice, once in each
direction, and comparing cells and contexts gives equal memory and cursors. -/
import VeriTile.Staging.Dist.JudgmentSpec

namespace VeriTile.Dist
namespace StepComm
open VeriTile.Triton (MemCell BlockState)

theorem within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

theorem setView_numRanks (σ : DistState) (a : Agent) (b) : (σ.setView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

theorem setView_context_ne (σ : DistState) {a y : Agent} (h : y ≠ a) (b) :
    (σ.setView a b).context y = σ.context y := by
  cases a with
  | rank => rfl
  | cta c => exact DistState.context_setSubView_ne σ h b
  | group => exact DistState.context_setSubView_ne σ h b
  | thread => exact DistState.context_setSubView_ne σ h b

theorem sameLocal_of_context {σ τ : DistState} {a : Agent} (h : σ.context a = τ.context a) :
    DistState.SameLocal a σ τ := by
  cases a with
  | rank => rfl
  | cta c =>
    show { σ.block c.rank c.pid with mem := (τ.block c.rank c.pid).mem } = τ.block c.rank c.pid
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs h) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef h) _) _
      | exact congrFun (congrArg AgentContext.numPids h) _
  | group c g =>
    show { σ.subView (.group c g) with mem := (τ.subView (.group c g)).mem } = τ.subView (.group c g)
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs h) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef h) _) _
      | exact congrFun (congrArg AgentContext.numPids h) _
  | thread c g t =>
    show { σ.subView (.thread c g t) with mem := (τ.subView (.thread c g t)).mem } = τ.subView (.thread c g t)
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs h) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef h) _) _
      | exact congrFun (congrArg AgentContext.numPids h) _

theorem context_ext {x y : AgentContext} (r : x.regs = y.regs) (u : x.undef = y.undef)
    (n : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases r; cases u; cases n; rfl

theorem context_of_sameLocal {σ τ : DistState} {a : Agent} (h : DistState.SameLocal a σ τ)
    (nr : ∀ r, a ≠ .rank r) : σ.context a = τ.context a := by
  have regs := congrArg (·.regs) h
  have undef := congrArg (·.undef) h
  have num := congrArg (·.numPids) h
  cases a with
  | rank r => exact absurd rfl (nr r)
  | cta c => exact context_ext regs undef num
  | group => exact context_ext regs undef num
  | thread => exact context_ext regs undef num

theorem distState_ext {σ τ : DistState} (n : σ.numRanks = τ.numRanks)
    (c : ∀ q, σ.cell q = τ.cell q) (x : ∀ y, σ.context y = τ.context y) : σ = τ := by
  cases σ; cases τ
  simp only at n
  subst n
  congr
  · funext q; exact c q
  · funext y; exact x y

variable {P : Type}

/-- `t'` is `t` with the cells of `W` and the context of `x` taken from `s'`. -/
def Ovr (t' t s' : DistState) (W : Set Addr) (x : Agent) : Prop :=
  t'.numRanks = t.numRanks ∧ (∀ q ∈ W, t'.cell q = s'.cell q) ∧ (∀ q, q ∉ W → t'.cell q = t.cell q) ∧
  t'.context x = s'.context x ∧ ∀ y, y ≠ x → t'.context y = t.context y

theorem step_agent_det {l : Launch P} {s u u' : Config P} {x : Agent}
    (h : step l s (.agent x) u) (h' : step l s (.agent x) u') : u = u' := by
  cases h with
  | segment atPC code owner access success =>
    cases h' with
    | segment atPC' code' owner' access' success' =>
      rw [atPC] at atPC'; cases atPC'; subst code code'; rw [success] at success'; cases success'; rfl
    | fire atPC' => rw [atPC] at atPC'; cases atPC'
  | fire atPC owned events =>
    cases h' with
    | segment atPC' => rw [atPC] at atPC'; cases atPC'
    | fire atPC' owned' events' =>
      rw [atPC] at atPC'; cases atPC'
      obtain ⟨rfl, rfl⟩ := events.deterministic events'; rfl

/-- Every waiting cursor is a group that some program state emitted. -/
def CasCursors (s : Config P) : Prop :=
  ∀ a h t k, s.pc a = some (.waiting h t k) → CASGroup h t

theorem casCursors_initial (l : Launch P) (σ : DistState) : CasCursors (l.initial σ) := by
  intro a h t k at_
  simp [Launch.initial] at at_

theorem casCursors_step {l : Launch P} (sound : SoundLaunch l) {s u : Config P} {c : Choice}
    (inv : CasCursors s) (move : step l s c u) : CasCursors u := by
  intro a h t k at_
  cases move with
  | @segment b pc seg mem atPC code owner access success =>
    by_cases e : a = b
    · subst e
      simp only [Function.update_self] at at_
      cases nx : (l.program a).next pc s.mem with
      | finish => simp [nx, Next.cursor] at at_
      | emitGroup h' t' k' =>
        simp only [nx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at at_
        obtain ⟨rfl, rfl, rfl⟩ := at_
        exact (sound.groups a pc s.mem h' t' k' nx).1
    · dsimp only at at_; rw [Function.update_of_ne e] at at_; exact inv a h t k at_
  | @fire b _ _ _ _ _ atPC owned events =>
    by_cases e : a = b
    · subst e; simp at at_
    · dsimp only at at_; rw [Function.update_of_ne e] at at_; exact inv a h t k at_
  | deliver => exact inv a h t k at_

theorem casCursors_run {l : Launch P} (sound : SoundLaunch l) {s u : Config P} {cs : Schedule}
    (run : Run l s cs u) (inv : CasCursors s) : CasCursors u := by
  induction run with
  | nil => exact inv
  | cons move _ ih => exact ih (casCursors_step sound inv move)

theorem fire_shape {l : Launch P} {m : Machine} {x : Emission} {mem pending v}
    (f : Fire l m x mem pending v) : (∀ t, x.event ≠ .complete t) ∧
      (pending = m.pending ∨ ∃ o, pending = o :: m.pending ∧ o.owner = x.actor) := by
  cases f <;> simp

theorem fireGroup_shape {l : Launch P} {a : Agent} {m final : Machine} {es vs}
    (g : FireGroup l a m es final vs) :
    final.history = m.history ++ es.map (Occurrence.issued a) ∧
    (∃ news, final.pending = news ++ m.pending ∧ ∀ o ∈ news, ∃ x ∈ es, o.owner = x.actor) ∧
    ∀ x ∈ es, ∀ t, x.event ≠ .complete t := by
  induction g with
  | nil => exact ⟨by simp, ⟨[], by simp, by simp⟩, by simp⟩
  | @cons s x mem pending v xs final vs access available ordered fire rest ih =>
    obtain ⟨hist, ⟨news, pend, owners⟩, nc⟩ := ih
    obtain ⟨nc0, p0⟩ := fire_shape fire
    refine ⟨by simp [hist], ?_, ?_⟩
    · rcases p0 with p0 | ⟨o, p0, own⟩
      · refine ⟨news, by simp [pend, p0], fun o h => ?_⟩
        obtain ⟨y, hy, e⟩ := owners o h
        exact ⟨y, List.mem_cons_of_mem _ hy, e⟩
      · refine ⟨news ++ [o], by simp [pend, p0], fun o' h => ?_⟩
        rcases List.mem_append.1 h with h | h
        · obtain ⟨y, hy, e⟩ := owners o' h
          exact ⟨y, List.mem_cons_of_mem _ hy, e⟩
        · rw [List.mem_singleton.1 h]; exact ⟨x, List.mem_cons_self, own⟩
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact nc0
      · exact nc y hy

/-- What one agent step adds to the history and the pending transfers. -/
def Adds (r : Resources) (s s' : Machine) : Prop :=
  ∃ occs news, s'.history = s.history ++ occs ∧ s'.pending = news ++ s.pending ∧
    (∀ o ∈ occs, ∀ y e, o.event? = some (y, e) → y ∈ r.agents ∧
      (∀ b, e.bump? = some b → b.counter ∈ r.counters) ∧
      (∀ t, e = .initiate t → ∀ p ∈ t.dst, p ∈ r.writes) ∧ ∀ t, e ≠ .complete t) ∧
    ∀ o ∈ news, o.owner ∈ r.agents

theorem step_adds {l : Launch P} {s s' : Config P} {x : Agent} {r : Resources}
    (move : step l s (.agent x) s') (res : Reserves l s (.agent x) r) :
    Adds r s.toMachine s'.toMachine := by
  cases move with
  | segment atPC code owner access success =>
    refine ⟨[_], [], rfl, by simp, ?_, by simp⟩
    intro o ho y e ev
    simp only [List.mem_singleton] at ho
    subst ho; simp [Occurrence.event?] at ev
  | @fire _ h t k final values atPC owned events =>
    dsimp only [Reserves] at res; rw [atPC] at res
    obtain ⟨_, each⟩ := res
    obtain ⟨hist, ⟨news, pend, owners⟩, nc⟩ := fireGroup_shape events
    refine ⟨_, news, hist, pend, ?_, ?_⟩
    · intro o ho y e ev
      obtain ⟨z, hz, rfl⟩ := List.mem_map.1 ho
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at ev
      obtain ⟨rfl, rfl⟩ := ev
      obtain ⟨actor, _, bumps, _, inits⟩ := each z hz
      exact ⟨actor, bumps, fun t e p hp => (inits t e).2 p hp, nc z hz⟩
    · intro o ho
      obtain ⟨z, hz, e⟩ := owners o ho
      rw [e]; exact (each z hz).1

theorem trace_append (m : Machine) (occs : List Occurrence) (mem pending) :
    Machine.trace ⟨mem, m.history ++ occs, pending⟩ = m.trace ++ occs.filterMap Occurrence.event? := by
  simp [Machine.trace, List.filterMap_append]

theorem inFlight_mono {X Y E : Trace} {p : Addr} (nc : ∀ z ∈ Y, ∀ t, z.2 ≠ .complete t)
    (h : InFlight (X ++ E) p) : InFlight (X ++ Y ++ E) p := by
  obtain ⟨t, pos, mem⟩ := h
  refine ⟨t, ?_, mem⟩
  have c0 : Y.countP (fun x => x.2 = .complete t) = 0 :=
    List.countP_eq_zero.2 (fun z hz => by simpa using nc z hz t)
  simp only [Transfer.pending, List.countP_append] at pos ⊢
  omega

theorem inFlight_of_inserted {X Y E : Trace} {p : Addr} (nc : ∀ z ∈ Y, ∀ t, z.2 ≠ .complete t)
    (fresh : ∀ z ∈ Y, ∀ t, z.2 = .initiate t → p ∉ t.dst)
    (h : InFlight (X ++ Y ++ E) p) : InFlight (X ++ E) p := by
  obtain ⟨t, pos, mem⟩ := h
  refine ⟨t, ?_, mem⟩
  have c0 : Y.countP (fun x => x.2 = .complete t) = 0 :=
    List.countP_eq_zero.2 (fun z hz => by simpa using nc z hz t)
  have i0 : Y.countP (fun x => x.2 = .initiate t) = 0 :=
    List.countP_eq_zero.2 (fun z hz e => fresh z hz t (by simpa using e) mem)
  simp only [Transfer.pending, List.countP_append] at pos ⊢
  omega

theorem value_skip {init : Counter → Nat} {X Y E : Trace} {c : Counter}
    (skip : ∀ z ∈ Y, ∀ b, z.2.bump? = some b → b.counter ≠ c) :
    Counter.value init (X ++ Y ++ E) c = Counter.value init (X ++ E) c := by
  simp only [Counter.value, List.foldl_append]
  congr 1
  generalize X.foldl _ _ = v
  induction Y generalizing v with
  | nil => rfl
  | cons z zs ih =>
    have ih' := ih (fun z' hz => skip z' (List.mem_cons_of_mem _ hz))
    rw [List.foldl_cons]
    cases hb : z.2.bump? with
    | none => exact ih' v
    | some b => simp only [if_neg (skip z List.mem_cons_self b hb)]; exact ih' v

theorem fenceCovers_apart {ra rb : Resources} (apart : Independent ra rb) {c i : Agent}
    (hc : c ∈ ra.agents) (hi : i ∈ rb.agents) : ¬ FenceCovers c i := by
  rintro (rfl | ⟨cc, g, t, rfl, rfl⟩)
  · exact (apart.1 c hc c hi).1 (within_refl c)
  · exact (apart.1 _ hc _ hi).1 rfl

theorem getElem?_bind_append {h occs : List Occurrence} {i : Nat} {z}
    (e : (h[i]? >>= Occurrence.event?) = some z) : ((h ++ occs)[i]? >>= Occurrence.event?) = some z := by
  cases hi : h[i]? with
  | none => rw [hi] at e; cases e
  | some o =>
    have lt : i < h.length := (List.getElem?_eq_some_iff.1 hi).1
    rw [List.getElem?_append_left lt, hi]; rw [hi] at e; exact e

theorem pendingFence_mono {m m' : Machine} {x : Emission} {occs news}
    (hist : m'.history = m.history ++ occs) (pend : m'.pending = news ++ m.pending)
    (h : PendingFence m x) : PendingFence m' x := by
  rcases h with ⟨old, mem, i, mode, b, p, r, nbi, cov, lt, at_, rest⟩ | ⟨arr, old, mem, own, bnd⟩
  · refine .inl ⟨old, by rw [pend]; exact List.mem_append_right _ mem, i, mode, b, p, r, nbi, cov, lt, ?_, rest⟩
    rw [hist]; exact getElem?_bind_append at_
  · exact .inr ⟨arr, old, by rw [pend]; exact List.mem_append_right _ mem, own, bnd⟩

theorem pendingFence_of_inserted {m m' : Machine} {x : Emission} {ra rb : Resources}
    (apart : Independent ra rb) (actor : x.actor ∈ ra.agents) (adds : Adds rb m m')
    (h : PendingFence m' x) : PendingFence m x := by
  obtain ⟨occs, news, hist, pend, events, owners⟩ := adds
  rcases h with ⟨old, mem, i, mode, b, p, r, nbi, cov, lt, at_, rest⟩ | ⟨arr, old, mem, own, bnd⟩
  swap
  · rw [pend] at mem
    rcases List.mem_append.1 mem with mem | mem
    · exact absurd (.inl own.symm) (fenceCovers_apart apart actor (owners old mem))
    exact .inr ⟨arr, old, mem, own, bnd⟩
  rw [pend] at mem
  rcases List.mem_append.1 mem with mem | mem
  · exact absurd cov (fenceCovers_apart apart actor (owners old mem))
  refine .inl ⟨old, mem, i, mode, b, p, r, nbi, cov, lt, ?_, rest⟩
  rw [hist] at at_
  by_cases lt' : i < m.history.length
  · rwa [List.getElem?_append_left lt'] at at_
  · rw [List.getElem?_append_right (by omega)] at at_
    cases ho : occs[i - m.history.length]? with
    | none => rw [ho] at at_; cases at_
    | some o =>
      rw [ho] at at_
      have := (events o (List.mem_of_getElem? ho) _ _ at_).1
      exact absurd (within_refl x.actor) ((apart.1 _ actor _ this).1)

theorem count_eq {m m' : Machine} {init : Counter → Nat} {c : Counter}
    (cells : ∀ p, c = .word p → m'.mem.cell p = m.mem.cell p)
    (vals : (∀ p, c ≠ .word p) → Counter.value init m'.trace c = Counter.value init m.trace c) :
    m'.count? init c = m.count? init c := by
  cases c with
  | word p => simp only [Machine.count?, cells p rfl]
  | phase => simp only [Machine.count?, vals (by intro p h; cases h)]
  | rendezvous => simp only [Machine.count?, vals (by intro p h; cases h)]
  | delivered => simp only [Machine.count?, vals (by intro p h; cases h)]

/-- Two firings change memory alike: not at all, or by one put to the same reserved cell. -/
def Same (W : Set Addr) (σ σ' τ τ' : DistState) : Prop :=
  (σ' = σ ∧ τ' = τ) ∨ ∃ p val, p ∈ W ∧ σ' = σ.putCell p val ∧ τ' = τ.putCell p val

theorem same_agree {W : Set Addr} {R : Addr → Prop} {σ σ' τ τ' : DistState} (s : Same W σ σ' τ τ')
    (agree : ∀ q, R q → τ.cell q = σ.cell q) : ∀ q, R q → τ'.cell q = σ'.cell q := by
  rcases s with ⟨rfl, rfl⟩ | ⟨p, val, _, rfl, rfl⟩
  · exact agree
  · intro q hq
    by_cases e : q = p
    · subst e; simp
    · rw [DistState.cell_putCell_ne _ e, DistState.cell_putCell_ne _ e]; exact agree q hq

theorem ovr_base {τ σ : DistState} {W : Set Addr} {x : Agent} (agree : ∀ q ∈ W, τ.cell q = σ.cell q)
    (ctx : τ.context x = σ.context x) : Ovr τ τ σ W x :=
  ⟨rfl, agree, fun _ _ => rfl, ctx, fun _ _ => rfl⟩

theorem same_ovr {W : Set Addr} {x : Agent} {T σ σ' τ τ' : DistState} (s : Same W σ σ' τ τ')
    (o : Ovr τ T σ W x) : Ovr τ' T σ' W x := by
  rcases s with ⟨rfl, rfl⟩ | ⟨p, val, hp, rfl, rfl⟩
  · exact o
  obtain ⟨n, inW, outW, cx, cy⟩ := o
  refine ⟨n, fun q hq => ?_, fun q hq => ?_, cx, cy⟩
  · by_cases e : q = p
    · subst e; simp
    · rw [DistState.cell_putCell_ne _ e, DistState.cell_putCell_ne _ e]; exact inW q hq
  · have e : q ≠ p := fun e => hq (e ▸ hp)
    rw [DistState.cell_putCell_ne _ e]; exact outW q hq

theorem kind_mem {k : AccessKind} {r : Resources} {p : Addr}
    (h : (k.reads = true → p ∈ r.reads) ∧ (k.writes = true → p ∈ r.writes)) :
    p ∈ r.reads ∨ p ∈ r.writes := by
  cases k
  · exact .inl (h.1 rfl)
  · exact .inr (h.2 rfl)
  · exact .inl (h.1 rfl)

theorem fire_transfer {l : Launch P} (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {ms mt : Machine} {e : Emission} {mem pend v} {r : Resources}
    (f : Fire l ms e mem pend v)
    (acc : ∀ k p m, (k,p,m) ∈ e.event.accesses → (k.reads → p ∈ r.reads) ∧ (k.writes → p ∈ r.writes))
    (bumps : ∀ b, e.event.bump? = some b → b.counter ∈ r.counters)
    (waits : ∀ q cmp n m, e.event = .wait q cmp n m → q ∈ r.counters)
    (agree : ∀ q, q ∈ r.reads ∨ q ∈ r.writes → mt.mem.cell q = ms.mem.cell q)
    (count : ∀ c ∈ r.counters, (∀ p, c ≠ .word p) →
      Counter.value l.initialCount mt.trace c = Counter.value l.initialCount ms.trace c) :
    ∃ mem' pend', Fire l mt e mem' pend' v ∧ Same r.writes ms.mem mem mt.mem mem' := by
  have cnt : ∀ c ∈ r.counters, (∀ p, c = .word p → p ∈ r.reads ∨ p ∈ r.writes) →
      mt.count? l.initialCount c = ms.count? l.initialCount c :=
    fun c hc hw => count_eq (fun p e => agree p (hw p e)) (count c hc)
  cases f with
  | load a p m =>
    have hp := kind_mem (acc .load p m (by simp [Event.accesses]))
    refine ⟨mt.mem, mt.pending, ?_, .inl ⟨rfl, rfl⟩⟩
    rw [← agree p hp]; exact .load a p m
  | store a p m val =>
    have hp := (acc .store p m (by simp [Event.accesses])).2 rfl
    exact ⟨_, _, .store a p m val, .inr ⟨p, val, hp, canonical _ _ _, canonical _ _ _⟩⟩
  | update a p m g =>
    have hp := acc .update p m (by simp [Event.accesses])
    have ag := agree p (.inl (hp.1 rfl))
    refine ⟨l.cells.put mt.mem p (g (mt.mem.cell p)), mt.pending, ?_,
      .inr ⟨p, g (ms.mem.cell p), hp.2 rfl, canonical _ _ _, by rw [canonical, ag]⟩⟩
    rw [← ag]; exact .update a p m g
  | fence a m => exact ⟨_, _, .fence a m, .inl ⟨rfl, rfl⟩⟩
  | wait a c cmp n m old read enabled =>
    have e' := cnt c (waits c cmp n m rfl)
      (by rintro p rfl; exact kind_mem (acc .load p m (by simp [Event.accesses])))
    exact ⟨_, _, .wait a c cmp n m old (e'.trans read) enabled, .inl ⟨rfl, rfl⟩⟩
  | bump a b old read =>
    have e' := cnt b.counter (bumps b rfl) (by
      intro p hp
      exact kind_mem (acc b.op.kind p b.mode (by simp [Event.accesses, Bump.accesses, hp])))
    refine ⟨_, _, .bump a b old (fun h => e'.trans (read h)), ?_⟩
    rcases b with ⟨counter, op, amount, mode⟩
    cases counter with
    | word p =>
      have hp := acc op.kind p mode (by simp [Event.accesses, Bump.accesses])
      have hw : p ∈ r.writes := by cases op <;> exact hp.2 rfl
      exact .inr ⟨p, .of .nat (op.apply old amount), hw, canonical ms.mem p _, canonical mt.mem p _⟩
    | phase => exact .inl ⟨rfl, rfl⟩
    | rendezvous => exact .inl ⟨rfl, rfl⟩
    | delivered => exact .inl ⟨rfl, rfl⟩
  | discardAdd a p n m old read =>
    have hp := acc .update p m (by simp [Event.accesses, Bump.accesses, SignalOp.kind])
    have e' := cnt (.word p) (bumps _ rfl) (by rintro q ⟨⟩; exact .inl (hp.1 rfl))
    exact ⟨_, _, .discardAdd a p n m old (e'.trans read),
      .inr ⟨p, _, hp.2 rfl, canonical _ _ _, canonical _ _ _⟩⟩
  | initiate a t sizes => exact ⟨_, _, .initiate a t sizes, .inl ⟨rfl, rfl⟩⟩

theorem reserves_ready {l : Launch P} {s : Config P} {x : Agent} {r : Resources} {pc : P}
    (res : Reserves l s (.agent x) r) (atPC : s.pc x = some (.ready pc)) :
    x ∈ r.agents ∧ ((l.program x).segment pc).reads s.mem ⊆ r.reads ∧
      ((l.program x).segment pc).writes s.mem ⊆ r.writes := by
  dsimp only [Reserves] at res; rw [atPC] at res; exact res

theorem reserves_waiting {l : Launch P} {s : Config P} {x : Agent} {r : Resources} {h t k}
    (res : Reserves l s (.agent x) r) (atPC : s.pc x = some (.waiting h t k)) :
    x ∈ r.agents ∧ ∀ e ∈ h :: t, e.actor ∈ r.agents ∧
      (∀ k p m, (k,p,m) ∈ e.event.accesses → (k.reads → p ∈ r.reads) ∧ (k.writes → p ∈ r.writes)) ∧
      (∀ b, e.event.bump? = some b → b.counter ∈ r.counters) ∧
      (∀ q cmp v m, e.event = .wait q cmp v m → q ∈ r.counters) ∧
      (∀ tr, e.event = .initiate tr → tr ∈ r.transfers ∧ ∀ p ∈ tr.dst, p ∈ r.writes) := by
  dsimp only [Reserves] at res; rw [atPC] at res; exact res

/-- A reservation of `y` stays valid when cells it reads and the context of `y` are unchanged. -/
theorem reserves_transfer {l : Launch P} (sound : SoundLaunch l) {S S' T : Config P} {y : Agent}
    {r : Resources} (res : Reserves l T (.agent y) r) (move : step l S (.agent y) S')
    (pc : T.pc y = S.pc y) (agree : ∀ q ∈ r.reads, S.mem.cell q = T.mem.cell q)
    (ctx : T.mem.context y = S.mem.context y) : Reserves l S (.agent y) r := by
  cases move with
  | @segment _ pc0 seg mem atPC code owner access success =>
    subst code
    obtain ⟨yin, rd, wr⟩ := reserves_ready res (pc.trans atPC)
    have agreeOn : DistState.AgreesOn (((l.program y).segment pc0).reads T.mem) T.mem S.mem :=
      fun p hp => (agree p (rd hp)).symm
    have local0 : DistState.SameLocal ((l.program y).segment pc0).agent T.mem S.mem := by
      rw [owner]; exact sameLocal_of_context ctx
    obtain ⟨hr, hw, _⟩ := (sound.footprints y pc0).reads_determine T.mem S.mem agreeOn local0
    dsimp only [Reserves]; rw [atPC]
    exact ⟨yin, hr ▸ rd, hw ▸ wr⟩
  | fire atPC owned events =>
    have := reserves_waiting res (pc.trans atPC)
    dsimp only [Reserves]; rw [atPC]; exact this

/-- Replay a known agent step from `S` on a configuration `T` that agrees with `S` on the
reserved cells and the agent's context, and whose trace and pending transfers enable no less. -/
theorem step_transfer {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {S S' T : Config P} {x : Agent} {r : Resources}
    (move : step l S (.agent x) S') (res : Reserves l S (.agent x) r) (cas : CasCursors S)
    (pc : T.pc x = S.pc x)
    (agree : ∀ q, q ∈ r.reads ∨ q ∈ r.writes → T.mem.cell q = S.mem.cell q)
    (ctx : T.mem.context x = S.mem.context x)
    (flight : ∀ p, p ∈ r.reads ∨ p ∈ r.writes → ∀ E,
      InFlight (T.trace ++ E) p → InFlight (S.trace ++ E) p)
    (count : ∀ c ∈ r.counters, (∀ p, c ≠ .word p) → ∀ E,
      Counter.value l.initialCount (T.trace ++ E) c = Counter.value l.initialCount (S.trace ++ E) c)
    (fence : ∀ e : Emission, e.actor ∈ r.agents → PendingFence T.toMachine e →
      PendingFence S.toMachine e) :
    ∃ T', step l T (.agent x) T' ∧ Ovr T'.mem T.mem S'.mem r.writes x ∧
      T'.pc = Function.update T.pc x (S'.pc x) := by
  cases move with
  | @segment _ pc0 seg mem atPC code owner access success =>
    subst code
    obtain ⟨_, rd, wr⟩ := reserves_ready res atPC
    have fs := sound.footprints x pc0
    have agreeOn : DistState.AgreesOn (((l.program x).segment pc0).reads S.mem) S.mem T.mem :=
      fun p hp => (agree p (.inl (rd hp))).symm
    have local0 : DistState.SameLocal ((l.program x).segment pc0).agent S.mem T.mem := by
      rw [owner]; exact sameLocal_of_context ctx.symm
    obtain ⟨hr, hw, run⟩ := fs.reads_determine S.mem T.mem agreeOn local0
    obtain ⟨mem2, success2, agreeW, local2⟩ := run mem success
    have nextEq := sound.localNext x pc0 S.mem T.mem agreeOn local0
    refine ⟨_, step.segment (pc.trans atPC) rfl owner ?_ success2, ?_, ?_⟩
    · intro p hp
      rw [hr, hw] at hp
      obtain ⟨ok, nf⟩ := access p hp
      refine ⟨ok, fun h => nf ?_⟩
      have hR : p ∈ r.reads ∨ p ∈ r.writes := hp.elim (fun h => .inl (rd h)) (fun h => .inr (wr h))
      simpa using flight p hR [] (by simpa using h)
    · obtain ⟨bS, eS⟩ := (fs.confined _ _ success).1
      obtain ⟨bT, eT⟩ := (fs.confined _ _ success2).1
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · rw [eT, setView_numRanks]
      · intro q hq
        by_cases hs : q ∈ ((l.program x).segment pc0).writes S.mem
        · exact (agreeW q hs).symm
        · rw [fs.frame _ _ success2 q (by rwa [hw]), fs.frame _ _ success q hs]
          exact agree q (.inr hq)
      · intro q hq
        exact fs.frame _ _ success2 q (by rw [hw]; exact fun h => hq (wr h))
      · by_cases nr : ∀ rk, x ≠ .rank rk
        · exact (context_of_sameLocal (owner ▸ local2) nr).symm
        · obtain ⟨rk, rfl⟩ : ∃ rk, x = .rank rk := by simpa using nr
          rw [eT, eS, owner]; exact ctx
      · intro y hy; rw [eT, owner]; exact setView_context_ne _ hy _
    · simp [nextEq]
  | @fire _ h t k final values atPC owned events =>
    obtain ⟨_, each⟩ := reserves_waiting res atPC
    have base : Ovr T.mem T.mem S.mem r.writes x := ovr_base (fun q hq => agree q (.inr hq)) ctx
    cases events with
    | @cons _ _ mem1 pend1 v1 xs final' vs access available ordered fire rest =>
      obtain ⟨actor1, acc1, bumps1, waits1, _⟩ := each h List.mem_cons_self
      obtain ⟨mem1', pend1', fire1', same1⟩ := fire_transfer canonical fire acc1 bumps1 waits1 agree
        (fun c hc nw => by simpa using count c hc nw [])
      have available' : ∀ k p m, (k,p,m) ∈ h.event.accesses → ¬ InFlight T.trace p :=
        fun k p m hk hf => available k p m hk
          (by simpa using flight p (kind_mem (acc1 k p m hk)) [] (by simpa using hf))
      have ordered' : ¬ PendingFence T.toMachine h := fun hf => ordered (fence h actor1 hf)
      rcases cas x h t k atPC with rfl | ⟨a', p, expected, nxt, sc, ro, wo, rfl, rfl, _, _⟩
      · cases rest
        exact ⟨_, step.fire (pc.trans atPC) owned (.cons access available' ordered' fire1' (.nil _)),
          same_ovr same1 base, by simp⟩
      · cases rest with
        | cons access2 available2 ordered2 fire2 rest2 =>
          cases rest2
          obtain ⟨_, acc2, bumps2, waits2, _⟩ := each _ (List.mem_cons_of_mem _ List.mem_cons_self)
          have agree1 := same_agree same1 agree
          obtain ⟨mem2', pend2', fire2', same2⟩ := fire_transfer canonical fire2 acc2 bumps2 waits2
            agree1 (fun c hc nw => by
              rw [trace_append T.toMachine, trace_append S.toMachine]; exact count c hc nw _)
          have flight2 : ∀ k q m, (k,q,m) ∈ (Emission.event ⟨a', .bump ⟨.word p, .set, nxt,
              .atomic sc wo⟩, .noValue⟩).accesses → ∀ occ,
              InFlight (T.trace ++ [occ].filterMap Occurrence.event?) q →
              InFlight (S.trace ++ [occ].filterMap Occurrence.event?) q :=
            fun k q m hk occ hf => flight q (kind_mem (acc2 k q m hk)) _ hf
          exact ⟨_, step.fire (pc.trans atPC) owned (.cons access available' ordered' fire1'
              (.cons access2
                (fun k q m hk hf => available2 k q m hk (by
                  rw [trace_append S.toMachine]
                  rw [trace_append T.toMachine] at hf
                  exact flight2 k q m hk _ hf))
                (by rintro (⟨_, _, _, _, b, _, _, _, _, _, _, ev, _, ⟨o, md⟩, _⟩ | ⟨⟨_, _, ev⟩, _⟩) <;> cases ev; cases md)
                fire2' (.nil _))),
            same_ovr same2 (same_ovr same1 base), by simp⟩

end StepComm

open StepComm in
/-- C1 (#51), signed (bv package 2026-12-05; M6 round 2026-12-07), proved. The former `step_comm` is false
(tests/lean/dist/StepCommAbstractWriter.lean and StepCommUnreachableStart.lean); this
version adds two premises and keeps its conclusion: the launch writes cells with the
canonical `putCell`, and the start configuration is reachable from an initial one. -/
theorem step_comm_canonical_reachable {l : Launch P} (sound : SoundLaunch l)
    (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v)
    {σ₀ : DistState} {pre : Schedule} {s final : Config P} {a b : Choice}
    (reach : Run l (l.initial σ₀) pre s)
    (first : Run l s [a,b] final) (ra rb : Resources) (ha : Reserves l s a ra)
    (hb : Reserves l s b rb) (apart : Independent ra rb) :
    ∃ swapped, Run l s [b,a] swapped ∧ swapped.mem = final.mem ∧ swapped.pc = final.pc := by
  cases a with
  | delivery => exact ha.elim
  | agent x =>
  cases b with
  | delivery => exact hb.elim
  | agent y =>
  have xin : x ∈ ra.agents := ha.1
  have yin : y ∈ rb.agents := hb.1
  have xy : x ≠ y := fun e => (apart.1 x xin y yin).1 (e ▸ within_refl x)
  obtain ⟨s1, f1, rest⟩ : ∃ s1, step l s (.agent x) s1 ∧ Run l s1 [.agent y] final := by
    cases first with | cons m r => exact ⟨_, m, r⟩
  have f2 : step l s1 (.agent y) final := by
    cases rest with | cons m r => cases r; exact m
  have cas0 : CasCursors s := casCursors_run sound reach (casCursors_initial l σ₀)
  have cas1 : CasCursors s1 := casCursors_step sound cas0 f1
  have frame : ∀ {S S' : Config P} {z : Agent} {r : Resources}, step l S (.agent z) S' →
      Reserves l S (.agent z) r → CasCursors S →
      Ovr S'.mem S.mem S'.mem r.writes z ∧ S'.pc = Function.update S.pc z (S'.pc z) := by
    intro S S' z r move res cas
    obtain ⟨T', move', ovr, pcs⟩ := step_transfer sound canonical move res cas rfl (fun _ _ => rfl)
      rfl (fun _ _ _ h => h) (fun _ _ _ _ => rfl) (fun _ _ h => h)
    cases step_agent_det move' move
    exact ⟨ovr, pcs⟩
  have wa : ∀ q, q ∈ ra.writes → q ∉ rb.reads ∧ q ∉ rb.writes := fun q hq =>
    have := Set.disjoint_left.1 apart.2.1 hq; ⟨fun h => this (.inl h), fun h => this (.inr h)⟩
  have wb : ∀ q, q ∈ rb.writes → q ∉ ra.reads ∧ q ∉ ra.writes := fun q hq =>
    have := Set.disjoint_left.1 apart.2.2.1 hq; ⟨fun h => this (.inl h), fun h => this (.inr h)⟩
  have notB : ∀ q, q ∈ rb.reads ∨ q ∈ rb.writes → q ∉ ra.writes := fun q hq h =>
    hq.elim (wa q h).1 (wa q h).2
  have notA : ∀ q, q ∈ ra.reads ∨ q ∈ ra.writes → q ∉ rb.writes := fun q hq h =>
    hq.elim (wb q h).1 (wb q h).2
  obtain ⟨fx, px⟩ := frame f1 ha cas0
  have pcy : s1.pc y = s.pc y := by rw [px, Function.update_of_ne xy.symm]
  have hb1 : Reserves l s1 (.agent y) rb :=
    reserves_transfer sound hb f2 pcy.symm (fun q hq => fx.2.2.1 q (notB q (.inl hq)))
      (fx.2.2.2.2 y xy.symm).symm
  obtain ⟨fy, py⟩ := frame f2 hb1 cas1
  obtain ⟨occA, newA, histA, pendA, evA, _⟩ := step_adds f1 ha
  have traceA : s1.trace = s.trace ++ occA.filterMap Occurrence.event? := by
    simp [Machine.trace, histA, List.filterMap_append]
  have ofA : ∀ z ∈ occA.filterMap Occurrence.event?, z.1 ∈ ra.agents ∧
      (∀ b, z.2.bump? = some b → b.counter ∈ ra.counters) ∧
      (∀ t, z.2 = .initiate t → ∀ p ∈ t.dst, p ∈ ra.writes) ∧ ∀ t, z.2 ≠ .complete t := by
    intro z hz
    obtain ⟨o, ho, e⟩ := List.mem_filterMap.1 hz
    exact evA o ho z.1 z.2 e
  obtain ⟨t1, g1, oy, pt1⟩ := step_transfer (T := s) sound canonical f2 hb1 cas1 pcy.symm
    (fun q hq => (fx.2.2.1 q (notB q hq)).symm) (fx.2.2.2.2 y xy.symm).symm
    (fun p _ E h => by rw [traceA]; exact inFlight_mono (fun z hz => (ofA z hz).2.2.2) h)
    (fun c hc _ E => by
      rw [traceA, value_skip]
      intro z hz b hb e
      exact Set.disjoint_left.1 apart.2.2.2.1 ((ofA z hz).2.1 b hb) (e ▸ hc))
    (fun e _ h => pendingFence_mono histA pendA h)
  obtain ⟨occB, newB, histB, pendB, evB, _⟩ := step_adds g1 hb
  have traceB : t1.trace = s.trace ++ occB.filterMap Occurrence.event? := by
    simp [Machine.trace, histB, List.filterMap_append]
  have ofB : ∀ z ∈ occB.filterMap Occurrence.event?, z.1 ∈ rb.agents ∧
      (∀ b, z.2.bump? = some b → b.counter ∈ rb.counters) ∧
      (∀ t, z.2 = .initiate t → ∀ p ∈ t.dst, p ∈ rb.writes) ∧ ∀ t, z.2 ≠ .complete t := by
    intro z hz
    obtain ⟨o, ho, e⟩ := List.mem_filterMap.1 hz
    exact evB o ho z.1 z.2 e
  have pcx : t1.pc x = s.pc x := by rw [pt1, Function.update_of_ne xy]
  obtain ⟨sw, g2, ox, psw⟩ := step_transfer (T := t1) sound canonical f1 ha cas0 pcx
    (fun q hq => oy.2.2.1 q (notA q hq)) (oy.2.2.2.2 x xy)
    (fun p hp E h => by
      rw [traceB] at h
      exact inFlight_of_inserted (fun z hz => (ofB z hz).2.2.2)
        (fun z hz t e hd => notA p hp ((ofB z hz).2.2.1 t e p hd)) h)
    (fun c hc _ E => by
      rw [traceB, value_skip]
      intro z hz b hb e
      exact Set.disjoint_left.1 apart.2.2.2.1 (e ▸ hc) ((ofB z hz).2.1 b hb))
    (fun e actor h => pendingFence_of_inserted apart actor (step_adds g1 hb) h)
  refine ⟨sw, .cons g1 (.cons g2 (.nil _)), ?_, ?_⟩
  · apply distState_ext
    · rw [ox.1, oy.1, fy.1, fx.1]
    · intro q
      by_cases qa : q ∈ ra.writes
      · rw [ox.2.1 q qa, fy.2.2.1 q (wa q qa).2]
      · rw [ox.2.2.1 q qa]
        by_cases qb : q ∈ rb.writes
        · rw [oy.2.1 q qb]
        · rw [oy.2.2.1 q qb, fy.2.2.1 q qb, fx.2.2.1 q qa]
    · intro z
      by_cases zx : z = x
      · subst zx; rw [ox.2.2.2.1, fy.2.2.2.2 _ xy]
      · rw [ox.2.2.2.2 z zx]
        by_cases zy : z = y
        · subst zy; rw [oy.2.2.2.1]
        · rw [oy.2.2.2.2 z zy, fy.2.2.2.2 z zy, fx.2.2.2.2 z zx]
  · funext z
    by_cases zx : z = x
    · subst zx; rw [psw, Function.update_self, py, Function.update_of_ne xy]
    · rw [psw, Function.update_of_ne zx, pt1]
      by_cases zy : z = y
      · subst zy; rw [Function.update_self]
      · rw [Function.update_of_ne zy, py, Function.update_of_ne zy, px, Function.update_of_ne zx]

end VeriTile.Dist
