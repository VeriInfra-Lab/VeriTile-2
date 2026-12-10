/- S6.6 (#65). Multimem store collective, in the S6.1 shape: obligations
imply a sound launch, race freedom, fault freedom, a completing schedule and
the final memory on every completed schedule.

Documented semantics used (documents/dist/PrimitiveSources.md, rows
`multimem_st` of section 5.5 and `multimem_st_b64` … of section 5.4;
documents/dist/MultimemSources.md): a multimem store is "a plain store to every
replica" (W1), one plain, unordered, non-atomic store per replica, as the event
rows of `VeriTile/Dist/Event/Instances.lean` lower it (`.access .store .plain`,
`.individual`). The documentation gives the store no ordering, completion or
release effect, so no ordering comes from the store itself: each reader is
ordered after it only by a separate release write of a flag by the writer and
an acquire wait of the reader, whose modes the caller supplies with the
`Mode.Pairs` obligation `visible`. No assumption is registered or used.

It stays in staging because `Outcome`, `Realizes` and the protocol core are staging
definitions in `VeriTile/Staging/Dist/ProtocolSpec.lean`. -/
import VeriTile.Staging.Dist.ProtocolSpec
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)
open private scriptTrace from VeriTile.Staging.Dist.ProtocolSpec

/-- One writer stores `value` through a multicast address: one plain store to
the replica `replica a` of each reader `a` (W1). It then writes 1 to `flag`
with mode `release`. Each reader waits until `flag` is 1 with mode `acquire`,
then copies its own replica into its private `result` cell. -/
structure MultimemStore where
  writer : Agent
  readers : List Agent
  replica : Agent → Addr
  result : Agent → Addr
  value : MemCell
  flag : Addr
  release : Mode
  acquire : Mode

namespace MultimemStore

/-- The multimem store: one plain store per replica. -/
def broadcast (m : MultimemStore) : List Instr :=
  m.readers.map fun a => store (m.replica a) m.value

def writerCode (m : MultimemStore) : List Instr :=
  m.broadcast ++ [signal (.word m.flag) .set 1 m.release]

def readerCode (m : MultimemStore) (a : Agent) : List Instr :=
  [wait (.word m.flag) .eq 1 m.acquire, .copy (m.replica a) (m.result a)]

def body (m : MultimemStore) (a : Agent) : Option (List Instr) :=
  if a = m.writer then some m.writerCode
  else if a ∈ m.readers then some (m.readerCode a) else none

/-- Every replica holds `value`, the flag is 1, and every reader's result holds `value`. -/
def sequentialWrites (m : MultimemStore) : List (Addr × MemCell) :=
  m.readers.map (fun a => (m.replica a, m.value)) ++
    (m.flag, .of .nat 1) :: m.readers.map (fun a => (m.result a, m.value))

/-- Client obligations. `onRank` places each reader's copy in the device memory
of its rank. `visible` is the caller's choice of release and acquire modes that
pair at the flag and at the reader's replica. -/
structure Valid (m : MultimemStore) (l : Launch P) (s : DistState) : Prop where
  oneRole : m.writer ∉ m.readers
  /-- Fixes what a replica is (each reader's copy is on its rank); the proof does not use it. -/
  onRank : ∀ a ∈ m.readers, (m.replica a).space = .global a.rankOf
  separate : (m.sequentialWrites.map Prod.fst).Nodup
  initiallyClear : s.cell m.flag = .of .nat 0
  writerAccess : ∀ p ∈ m.flag :: m.readers.map m.replica, AccessibleAt l.symm m.writer p
  readerAccess : ∀ a ∈ m.readers, ∀ p ∈ [m.flag, m.replica a, m.result a],
    AccessibleAt l.symm a p
  visible : ∀ a ∈ m.readers, ∀ p ∈ [m.flag, m.replica a],
    Mode.Pairs l.reach p m.writer a m.release m.acquire

/-! ## Proof -/

section Proof

variable {P : Type} {m : MultimemStore} {l : Launch P} {s : DistState}

def storeEv (m : MultimemStore) (a : Agent) : Event := .access .store (m.replica a) .plain
def signalEv (m : MultimemStore) : Event := .bump ⟨.word m.flag, .set, 1, m.release⟩
def waitEv (m : MultimemStore) : Event := .wait (.word m.flag) .eq 1 m.acquire
def loadEv (m : MultimemStore) (a : Agent) : Event := .access .load (m.replica a) .plain
def resultEv (m : MultimemStore) (a : Agent) : Event := .access .store (m.result a) .plain

/-- The cell write of a trace event. A store writes `value`, the only value
the codes below store. -/
def traceWrite (m : MultimemStore) : Agent × Event → Option (Addr × MemCell)
  | (_, .access .store p _) => some (p, m.value)
  | (_, .bump ⟨.word p, .set, n, _⟩) => some (p, .of .nat n)
  | _ => none

def writeAll (w : CellWrites) (s : DistState) (ws : List (Addr × MemCell)) : DistState :=
  ws.foldl (fun σ q => w.put σ q.1 q.2) s

def At (a : Agent) (enc : List Instr → P) (code : List Instr) : Option (Cursor P) → Prop
  | none => code = []
  | some (.ready pc) => pc = enc code
  | some (.waiting h t k) => nextAction a enc code = .emitGroup h t k

def Reach (m : MultimemStore) (a : Agent) (code : List Instr) : Prop :=
  if a = m.writer then code <:+ m.writerCode
  else if a ∈ m.readers then
    code = m.readerCode a ∨ code = [.copy (m.replica a) (m.result a)] ∨
      code = [store (m.result a) m.value] ∨ code = []
  else code = []

def Earlier (h : History) (trig : Agent × Event → Prop)
    (want : Agent × Event → Agent × Event → Prop) : Prop :=
  ∀ (j : Nat) (e : Agent × Event), (h[j]? >>= Occurrence.event?) = some e → trig e →
    ∃ i < j, ∃ e', (h[i]? >>= Occurrence.event?) = some e' ∧ want e e'

def script (m : MultimemStore) (a : Agent) : Trace := scriptTrace a ((m.body a).getD [])

structure Inv (m : MultimemStore) (l : Launch P) (s : DistState)
    (enc : Agent → List Instr → P) (c : Config P) : Prop where
  pend : c.pending = []
  idle : ∀ a, m.body a = none → c.pc a = none
  cur : ∀ a, ∃ code, m.Reach a code ∧ At a (enc a) code (c.pc a) ∧
    c.trace.filter (fun y => decide (y.1 = a)) ++ scriptTrace a code = m.script a
  occ : ∀ x ∈ c.history, (∃ b, x = .segment b ∅ ∅) ∨ ∃ e : Emission, x = .issued e.actor e
  mem : c.mem = writeAll l.cells s (c.trace.filterMap m.traceWrite)
  sig : ∀ b ∈ m.readers, Earlier c.history (· = (m.writer, m.signalEv))
    (fun _ e' => e' = (m.writer, m.storeEv b))
  waited : Earlier c.history (·.2 = m.waitEv) (fun _ e' => e' = (m.writer, m.signalEv))
  loaded : Earlier c.history (fun e => e.2 = m.loadEv e.1) (fun e e' => e' = (e.1, m.waitEv))

/-! ### Lists and histories -/

theorem scriptTrace_append (a : Agent) (xs ys : List Instr) :
    scriptTrace a (xs ++ ys) = scriptTrace a xs ++ scriptTrace a ys := by
  induction xs with
  | nil => rfl
  | cons i rest ih => cases i <;> simp [scriptTrace, ih]

theorem scriptTrace_actor {a : Agent} {code : List Instr} {y : Agent × Event}
    (hy : y ∈ scriptTrace a code) : y.1 = a := by
  induction code with
  | nil => simp [scriptTrace] at hy
  | cons i rest ih =>
    cases i <;> simp only [scriptTrace, List.mem_cons] at hy
    · rcases hy with rfl | hy
      · rfl
      · exact ih hy
    · rcases hy with rfl | rfl | hy
      · rfl
      · rfl
      · exact ih hy

theorem scriptTrace_broadcast (m : MultimemStore) (a : Agent) :
    scriptTrace a m.broadcast = m.readers.map fun b => (a, m.storeEv b) := by
  unfold broadcast
  generalize m.readers = L
  induction L with
  | nil => rfl
  | cons b rest ih => rw [List.map_cons, List.map_cons, ← ih]; rfl

theorem writer_script (m : MultimemStore) :
    m.script m.writer = m.readers.map (fun b => (m.writer, m.storeEv b)) ++ [(m.writer, m.signalEv)] := by
  simp [script, body, writerCode, scriptTrace_append, scriptTrace_broadcast, scriptTrace, signal,
    signalEv]

theorem reader_script (m : MultimemStore) {a : Agent} (ha : a ∈ m.readers) (hw : a ≠ m.writer) :
    m.script a = [(a, m.waitEv), (a, m.loadEv a), (a, m.resultEv a)] := by
  simp [script, body, hw, ha, readerCode, scriptTrace, wait, waitEv, loadEv, resultEv]

theorem other_script (m : MultimemStore) {a : Agent} (hb : m.body a = none) : m.script a = [] := by
  simp [script, hb, scriptTrace]

theorem getElem?_event_append {h : History} {x : Occurrence} {k : Nat} {e : Agent × Event}
    (hk : ((h ++ [x])[k]? >>= Occurrence.event?) = some e) :
    ((h[k]? >>= Occurrence.event?) = some e ∧ k < h.length) ∨ (k = h.length ∧ x.event? = some e) := by
  by_cases lt : k < h.length
  · rw [List.getElem?_append_left lt] at hk
    exact .inl ⟨hk, lt⟩
  · rw [List.getElem?_append_right (by omega)] at hk
    by_cases eq : k = h.length
    · subst eq
      simp at hk
      exact .inr ⟨rfl, hk⟩
    · rw [List.getElem?_eq_none (by simp; omega)] at hk
      simp at hk

theorem getElem?_event_lift {h t : History} {k : Nat} {e : Agent × Event}
    (hk : (h[k]? >>= Occurrence.event?) = some e) : ((h ++ t)[k]? >>= Occurrence.event?) = some e := by
  obtain ⟨x, hx, ex⟩ := Option.bind_eq_some_iff.mp hk
  have lt : k < h.length := (List.getElem?_eq_some_iff.mp hx).1
  rw [List.getElem?_append_left lt, hx]
  exact ex

theorem getElem?_event_lt {h : History} {k : Nat} {e : Agent × Event}
    (hk : (h[k]? >>= Occurrence.event?) = some e) : k < h.length := by
  obtain ⟨x, hx, _⟩ := Option.bind_eq_some_iff.mp hk
  exact (List.getElem?_eq_some_iff.mp hx).1

theorem mem_trace_index {h : History} {e : Agent × Event}
    (he : e ∈ h.filterMap Occurrence.event?) :
    ∃ k < h.length, (h[k]? >>= Occurrence.event?) = some e := by
  obtain ⟨x, hx, ex⟩ := List.mem_filterMap.mp he
  obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hx
  exact ⟨k, (List.getElem?_eq_some_iff.mp hk).1, by rw [hk]; exact ex⟩

theorem index_mem_trace {h : History} {k : Nat} {e : Agent × Event}
    (hk : (h[k]? >>= Occurrence.event?) = some e) : e ∈ h.filterMap Occurrence.event? := by
  obtain ⟨x, hx, ex⟩ := Option.bind_eq_some_iff.mp hk
  exact List.mem_filterMap.mpr ⟨x, List.mem_of_getElem? hx, ex⟩

theorem two_le_count {h : History} {i j : Nat} {e : Agent × Event} (lt : i < j)
    (hi : (h[i]? >>= Occurrence.event?) = some e) (hj : (h[j]? >>= Occurrence.event?) = some e) :
    2 ≤ (h.filterMap Occurrence.event?).count e := by
  induction h generalizing i j with
  | nil => simp at hi
  | cons x t ih =>
    cases j with
    | zero => omega
    | succ j =>
      cases i with
      | zero =>
        simp only [List.getElem?_cons_succ] at hj
        change x.event? = some e at hi
        have mem := index_mem_trace hj
        have := List.count_pos_iff.mpr mem
        simp only [List.filterMap_cons, hi, List.count_cons_self]
        omega
      | succ i =>
        simp only [List.getElem?_cons_succ] at hi hj
        have := ih (by omega) hi hj
        rw [List.filterMap_cons]
        split
        · exact this
        · rw [List.count_cons]; omega

theorem Earlier.append {h : History} {x : Occurrence} {trig want}
    (old : Earlier h trig want)
    (new : ∀ e, x.event? = some e → trig e →
      ∃ i < h.length, ∃ e', (h[i]? >>= Occurrence.event?) = some e' ∧ want e e') :
    Earlier (h ++ [x]) trig want := by
  intro j e hj ht
  rcases getElem?_event_append hj with ⟨hj, _⟩ | ⟨rfl, hx⟩
  · obtain ⟨i, lt, e', hi, hw⟩ := old j e hj ht
    exact ⟨i, lt, e', getElem?_event_lift hi, hw⟩
  · obtain ⟨i, lt, e', hi, hw⟩ := new e hx ht
    exact ⟨i, lt, e', getElem?_event_lift hi, hw⟩

theorem writeAll_append (w : CellWrites) (s : DistState) (ws : List (Addr × MemCell)) (p : Addr)
    (v : MemCell) : writeAll w s (ws ++ [(p, v)]) = w.put (writeAll w s ws) p v := by
  simp [writeAll, List.foldl_append]

theorem writeAll_cell_of_not_mem (w : CellWrites) {p : Addr} :
    ∀ {s : DistState} {ws : List (Addr × MemCell)}, p ∉ ws.map Prod.fst →
      (writeAll w s ws).cell p = s.cell p := by
  intro s ws
  induction ws generalizing s with
  | nil => intro; rfl
  | cons q rest ih =>
    intro hp
    simp only [List.map_cons, List.mem_cons, not_or] at hp
    simp only [writeAll, List.foldl_cons] at ih ⊢
    rw [ih hp.2, w.read_other _ _ _ _ hp.1]

theorem writeAll_cell (w : CellWrites) {p : Addr} {v : MemCell} :
    ∀ {s : DistState} {ws : List (Addr × MemCell)}, (∀ q ∈ ws, q.1 = p → q.2 = v) →
      p ∈ ws.map Prod.fst → (writeAll w s ws).cell p = v := by
  intro s ws
  induction ws generalizing s with
  | nil => simp
  | cons q rest ih =>
    intro all hp
    simp only [writeAll, List.foldl_cons] at ih ⊢
    by_cases inRest : p ∈ rest.map Prod.fst
    · exact ih (fun q' hq' => all q' (List.mem_cons_of_mem _ hq')) inRest
    · have hq : q.1 = p := by
        simp only [List.map_cons, List.mem_cons] at hp
        rcases hp with hp | hp
        · exact hp.symm
        · exact absurd hp inRest
      change (writeAll w (w.put s q.1 q.2) rest).cell p = v
      rw [writeAll_cell_of_not_mem w inRest, hq, w.read_same, all q (List.mem_cons_self ..) hq]

theorem writeAll_perm (w : CellWrites) (s : DistState) {l₁ l₂ : List (Addr × MemCell)}
    (perm : List.Perm l₁ l₂) (keys : (l₁.map Prod.fst).Nodup) : writeAll w s l₁ = writeAll w s l₂ := by
  apply perm.foldl_eq'
  intro x hx y hy z
  by_cases same : x.1 = y.1
  · rw [List.inj_on_of_nodup_map keys hx hy same]
  · exact w.commute z x.1 y.1 x.2 y.2 same

theorem last_unique {α : Type} {x : α} : ∀ {A B C : List α}, x ∉ C → A ++ x :: B = C ++ [x] → A = C
  | A, B, [], _, eq => by
    cases A with
    | nil => rfl
    | cons a A => simp at eq
  | A, B, c :: C, notIn, eq => by
    cases A with
    | nil =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at eq
      exact absurd (List.mem_cons_self ..) (eq.1 ▸ notIn)
    | cons a A =>
      simp only [List.cons_append, List.cons.injEq] at eq
      rw [eq.1, last_unique (fun h => notIn (List.mem_cons_of_mem _ h)) eq.2]

theorem withinSelf (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

/-! ### Addresses and scripts -/

structure Addrs (m : MultimemStore) : Prop where
  replica_flag : ∀ a ∈ m.readers, m.replica a ≠ m.flag
  result_flag : ∀ a ∈ m.readers, m.result a ≠ m.flag
  replica_result : ∀ a ∈ m.readers, ∀ b ∈ m.readers, m.replica a ≠ m.result b
  replica_inj : ∀ a ∈ m.readers, ∀ b ∈ m.readers, m.replica a = m.replica b → a = b
  result_inj : ∀ a ∈ m.readers, ∀ b ∈ m.readers, m.result a = m.result b → a = b
  readers_nodup : m.readers.Nodup

theorem Valid.addrs (valid : m.Valid l s) : m.Addrs := by
  have sep := valid.separate
  simp only [sequentialWrites, List.map_append, List.map_cons, List.map_map, List.nodup_append,
    List.nodup_cons, List.mem_cons, List.mem_map, Function.comp_def] at sep
  obtain ⟨repNodup, ⟨flagNot, resNodup⟩, disj⟩ := sep
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a ha eq
    exact disj _ ⟨a, ha, rfl⟩ _ (.inl rfl) eq
  · intro a ha eq
    exact flagNot ⟨a, ha, eq⟩
  · intro a ha b hb eq
    exact disj _ ⟨a, ha, rfl⟩ _ (.inr ⟨b, hb, rfl⟩) eq
  · intro a ha b hb eq
    exact List.inj_on_of_nodup_map (f := m.replica) (by simpa [Function.comp_def] using repNodup) ha hb eq
  · intro a ha b hb eq
    exact List.inj_on_of_nodup_map (f := m.result) (by simpa [Function.comp_def] using resNodup) ha hb eq
  · exact List.Nodup.of_map _ (by simpa [Function.comp_def] using repNodup)

/-- What each participant's script contains. -/
def Shape (m : MultimemStore) (y : Agent × Event) : Prop :=
  (y.1 = m.writer ∧ ∃ r ∈ m.readers, y.2 = m.storeEv r) ∨ (y.1 = m.writer ∧ y.2 = m.signalEv) ∨
  (y.1 ∈ m.readers ∧ y.1 ≠ m.writer ∧
    (y.2 = m.waitEv ∨ y.2 = m.loadEv y.1 ∨ y.2 = m.resultEv y.1))

theorem shape_of_script {a : Agent} {y : Agent × Event} (hy : y ∈ m.script a) : m.Shape y := by
  have actor := scriptTrace_actor hy
  subst actor
  by_cases hw : y.1 = m.writer
  · rw [hw, writer_script] at hy
    simp only [List.mem_append, List.mem_map, List.mem_singleton] at hy
    rcases hy with ⟨r, hr, eq⟩ | eq
    · exact .inl ⟨hw, r, hr, by rw [← eq]⟩
    · exact .inr (.inl ⟨hw, by rw [eq]⟩)
  · by_cases hr : y.1 ∈ m.readers
    · rw [reader_script m hr hw] at hy
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hy
      refine .inr (.inr ⟨hr, hw, ?_⟩)
      rcases hy with eq | eq | eq <;> rw [eq] <;> simp
    · rw [other_script m (by simp [body, hw, hr])] at hy
      simp at hy

theorem script_nodup (valid : m.Valid l s) (a : Agent) : (m.script a).Nodup := by
  have ad := valid.addrs
  by_cases hw : a = m.writer
  · subst hw
    rw [writer_script, List.nodup_append]
    refine ⟨?_, List.nodup_singleton _, ?_⟩
    · refine List.Nodup.map_on ?_ ad.readers_nodup
      intro x hx y hy eq
      simp only [Prod.mk.injEq, storeEv, Event.access.injEq, true_and, and_true] at eq
      exact ad.replica_inj x hx y hy eq
    · intro x hx y hy
      simp only [List.mem_map, List.mem_singleton] at hx hy
      obtain ⟨r, _, rfl⟩ := hx
      subst hy
      simp [storeEv, signalEv]
  · by_cases hr : a ∈ m.readers
    · rw [reader_script m hr hw]
      simp [waitEv, loadEv, resultEv]
    · rw [other_script m (by simp [body, hw, hr])]
      exact List.nodup_nil

/-! ### Invariant consequences -/

theorem Inv.count_le {enc} {c : Config P} (inv : m.Inv l s enc c) (e : Agent × Event) :
    c.trace.count e ≤ (m.script e.1).count e := by
  obtain ⟨code, _, _, eq⟩ := inv.cur e.1
  rw [← List.count_filter (p := fun y => decide (y.1 = e.1)) (by simp), ← eq, List.count_append]
  omega

theorem Inv.mem_script {enc} {c : Config P} (inv : m.Inv l s enc c) {e : Agent × Event}
    (he : e ∈ c.trace) : e ∈ m.script e.1 := by
  have := inv.count_le e
  have pos := List.count_pos_iff.mpr he
  exact List.count_pos_iff.mp (by omega)

theorem Inv.shape {enc} {c : Config P} (inv : m.Inv l s enc c) {e : Agent × Event}
    (he : e ∈ c.trace) : m.Shape e :=
  shape_of_script (inv.mem_script he)

theorem Inv.unique (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c)
    {i j : Nat} {e : Agent × Event}
    (hi : (c.history[i]? >>= Occurrence.event?) = some e)
    (hj : (c.history[j]? >>= Occurrence.event?) = some e) : i = j := by
  have one : c.trace.count e ≤ 1 :=
    (inv.count_le e).trans (List.nodup_iff_count_le_one.mp (script_nodup valid e.1) e)
  rcases Nat.lt_trichotomy i j with lt | eq | gt
  · have := two_le_count lt hi hj; change 2 ≤ c.trace.count e at this; omega
  · exact eq
  · have := two_le_count gt hj hi; change 2 ≤ c.trace.count e at this; omega

/-- Only the writer's signal writes the flag, and only stores of `value` write a replica. -/
theorem Inv.writes_flag (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c)
    {q : Addr × MemCell} (hq : q ∈ c.trace.filterMap m.traceWrite) (flag : q.1 = m.flag) :
    q.2 = .of .nat 1 ∧ (m.writer, m.signalEv) ∈ c.trace := by
  have ad := valid.addrs
  obtain ⟨e, he, ew⟩ := List.mem_filterMap.mp hq
  rcases inv.shape he with ⟨_, r, hr, ev⟩ | ⟨act, ev⟩ | ⟨hr, _, ev | ev | ev⟩ <;>
    obtain ⟨a, x⟩ := e <;> simp only at ev <;> subst ev
  · simp only [traceWrite, storeEv, Option.some.injEq] at ew; subst ew
    exact absurd flag (ad.replica_flag r hr)
  · simp only at act; subst act; simp only [traceWrite, signalEv, Option.some.injEq] at ew; subst ew
    exact ⟨rfl, he⟩
  · simp [traceWrite, waitEv] at ew
  · simp [traceWrite, loadEv] at ew
  · simp only [traceWrite, resultEv, Option.some.injEq] at ew; subst ew
    exact absurd flag (ad.result_flag a hr)

theorem Inv.writes_replica (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c)
    {a : Agent} (ha : a ∈ m.readers) :
    ∀ q ∈ c.trace.filterMap m.traceWrite, q.1 = m.replica a → q.2 = m.value := by
  have ad := valid.addrs
  intro q hq rep
  obtain ⟨e, he, ew⟩ := List.mem_filterMap.mp hq
  rcases inv.shape he with ⟨_, r, hr, ev⟩ | ⟨act, ev⟩ | ⟨hr, _, ev | ev | ev⟩ <;>
    obtain ⟨b, x⟩ := e <;> simp only at ev <;> subst ev
  · simp only [traceWrite, storeEv, Option.some.injEq] at ew; subst ew; rfl
  · simp only [traceWrite, signalEv, Option.some.injEq] at ew; subst ew
    exact absurd rep.symm (ad.replica_flag a ha)
  · simp [traceWrite, waitEv] at ew
  · simp [traceWrite, loadEv] at ew
  · simp only [traceWrite, resultEv, Option.some.injEq] at ew; subst ew; rfl

theorem Inv.flag_cell (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c) :
    ((m.writer, m.signalEv) ∈ c.trace ∧ c.mem.cell m.flag = .of .nat 1) ∨
      ((m.writer, m.signalEv) ∉ c.trace ∧ c.mem.cell m.flag = .of .nat 0) := by
  rw [inv.mem]
  by_cases written : m.flag ∈ (c.trace.filterMap m.traceWrite).map Prod.fst
  · obtain ⟨q, hq, hk⟩ := List.mem_map.mp written
    exact .inl ⟨(inv.writes_flag valid hq hk).2, writeAll_cell _
      (fun q hq hk => (inv.writes_flag valid hq hk).1) written⟩
  · refine .inr ⟨fun sig => written ?_, by rw [writeAll_cell_of_not_mem _ written, valid.initiallyClear]⟩
    exact List.mem_map.mpr ⟨(m.flag, .of .nat 1),
      List.mem_filterMap.mpr ⟨_, sig, by simp [traceWrite, signalEv]⟩, rfl⟩

theorem Inv.noInFlight {enc} {c : Config P} (inv : m.Inv l s enc c) (p : Addr) :
    ¬ InFlight c.trace p := by
  rintro ⟨t, pos, _⟩
  have zero : c.trace.countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    rcases inv.shape hx with ⟨_, r, _, ev⟩ | ⟨_, ev⟩ | ⟨_, _, ev | ev | ev⟩ <;>
      simp [ev, storeEv, signalEv, waitEv, loadEv, resultEv]
  simp [Transfer.pending, zero] at pos

theorem Inv.notFence {enc} {c : Config P} (inv : m.Inv l s enc c) (x : Emission) :
    ¬ PendingFence c.toMachine x := by
  simp [PendingFence, PendingArrival, inv.pend]

theorem Inv.body_some {enc} {c : Config P} (inv : m.Inv l s enc c) {a : Agent} {cur : Cursor P}
    (hc : c.pc a = some cur) : ∃ entry, m.body a = some entry := by
  cases hb : m.body a with
  | none => rw [inv.idle a hb] at hc; cases hc
  | some entry => exact ⟨entry, rfl⟩

theorem body_participant {a : Agent} {entry : List Instr} (hb : m.body a = some entry) :
    a = m.writer ∨ (a ∈ m.readers ∧ a ≠ m.writer) := by
  by_cases hw : a = m.writer
  · exact .inl hw
  · by_cases hr : a ∈ m.readers
    · exact .inr ⟨hr, hw⟩
    · simp [body, hw, hr] at hb

theorem emits_suffix {entry code : List Instr} :
    ∀ {pre : List Instr}, (∀ i ∈ pre, ∃ e v, i = .emit e v) → Suffix entry (pre ++ code) →
      Suffix entry code
  | [], _, h => h
  | i :: _, all, h => by
    obtain ⟨e, v, rfl⟩ := all i (List.mem_cons_self ..)
    exact emits_suffix (fun j hj => all j (List.mem_cons_of_mem _ hj)) (.emit h)

/-! ### Steps preserve the invariant -/

/-- `Realizes`, with the encoding fixed. -/
def Real (m : MultimemStore) (l : Launch P) (enc : Agent → List Instr → P) : Prop :=
  ∀ a entry, m.body a = some entry → ∀ code, Suffix entry code →
    (l.program a).segment (enc a code) = idleSegment a ∧
      ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code

theorem writer_body : m.body m.writer = some m.writerCode := by simp [body]

theorem reader_body {a : Agent} (hr : a ∈ m.readers) (hw : a ≠ m.writer) :
    m.body a = some (m.readerCode a) := by simp [body, hw, hr]

theorem mem_writerCode {i : Instr} (hi : i ∈ m.writerCode) :
    (∃ r ∈ m.readers, i = store (m.replica r) m.value) ∨ i = signal (.word m.flag) .set 1 m.release := by
  simp only [writerCode, broadcast, List.mem_append, List.mem_map, List.mem_singleton] at hi
  rcases hi with ⟨r, hr, rfl⟩ | rfl
  · exact .inl ⟨r, hr, rfl⟩
  · exact .inr rfl

theorem reach_suffix {a : Agent} {entry code : List Instr} (hb : m.body a = some entry)
    (hr : m.Reach a code) : Suffix entry code := by
  rcases body_participant hb with rfl | ⟨hr', hw⟩
  · rw [writer_body] at hb
    cases hb
    simp only [Reach, if_true] at hr
    obtain ⟨pre, eq⟩ := hr
    refine emits_suffix (pre := pre) ?_ (by rw [eq]; exact .start)
    intro i hi
    rcases mem_writerCode (eq ▸ List.mem_append_left _ hi) with ⟨r, _, rfl⟩ | rfl
    · exact ⟨_, _, rfl⟩
    · exact ⟨_, _, rfl⟩
  · rw [reader_body hr' hw] at hb
    cases hb
    simp only [Reach, hw, if_false, hr', if_true] at hr
    have s0 : Suffix (m.readerCode a) (m.readerCode a) := .start
    have s1 : Suffix (m.readerCode a) [.copy (m.replica a) (m.result a)] := .emit s0
    have s2 : Suffix (m.readerCode a) [store (m.result a) m.value] := .copy m.value s1
    have s3 : Suffix (m.readerCode a) [] := .emit s2
    rcases hr with rfl | rfl | rfl | rfl <;> assumption

theorem at_cursor (a : Agent) (enc : List Instr → P) (code : List Instr) :
    At a enc code (nextAction a enc code).cursor := by
  cases code with
  | nil => rfl
  | cons i rest => cases i <;> rfl

theorem trace_issued (mem : DistState) (h : History) (pending : List Outstanding) (a : Agent)
    (e : Emission) :
    Machine.trace ⟨mem, h ++ [.issued a e], pending⟩ = Machine.trace ⟨mem, h, pending⟩ ++ [(e.actor, e.event)] := by
  simp [Machine.trace, Occurrence.event?]

theorem trace_segment (mem mem' : DistState) (h : History) (pending : List Outstanding) (a : Agent)
    (r w : Set Addr) :
    Machine.trace ⟨mem, h ++ [.segment a r w], pending⟩ = Machine.trace ⟨mem', h, pending⟩ := by
  simp [Machine.trace, Occurrence.event?]

theorem filter_snoc_self (tr : Trace) (a : Agent) (ev : Event) :
    (tr ++ [(a, ev)]).filter (fun y => decide (y.1 = a)) = tr.filter (fun y => decide (y.1 = a)) ++ [(a, ev)] := by
  simp [List.filter_append]

theorem filter_snoc_other (tr : Trace) {a b : Agent} (ne : b ≠ a) (ev : Event) :
    (tr ++ [(a, ev)]).filter (fun y => decide (y.1 = b)) = tr.filter (fun y => decide (y.1 = b)) := by
  simp [List.filter_append, Ne.symm ne]

theorem inv_initial (_valid : m.Valid l s) {enc} (start : ∀ a, l.start a = (m.body a).map (enc a)) :
    m.Inv l s enc (l.initial s) := by
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a hb; simp [Launch.initial, start, hb]
  · intro a
    refine ⟨(m.body a).getD [], ?_, ?_, by simp [Machine.trace, Launch.initial, script]⟩
    · rcases hb : m.body a with _ | entry
      · simp only [Reach]
        split_ifs with hw hr
        · subst hw; simp [writer_body] at hb
        · simp [reader_body hr hw] at hb
        · rfl
      · rcases body_participant hb with rfl | ⟨hr, hw⟩
        · rw [writer_body] at hb; cases hb; simp [Reach]
        · rw [reader_body hr hw] at hb; cases hb; simp [Reach, hw, hr]
    · rcases hb : m.body a with _ | entry <;> simp [Launch.initial, start, hb, At]
  · intro x hx; simp [Launch.initial] at hx
  · simp [Launch.initial, Machine.trace, writeAll]
  · intro b _ j e hj; simp [Launch.initial] at hj
  · intro j e hj; simp [Launch.initial] at hj
  · intro j e hj; simp [Launch.initial] at hj

theorem inv_after_segment {enc} {c : Config P} (inv : m.Inv l s enc c) {a : Agent}
    {entry code : List Instr} (hb : m.body a = some entry) (hr : m.Reach a code)
    (htr : c.trace.filter (fun y => decide (y.1 = a)) ++ scriptTrace a code = m.script a) :
    m.Inv l s enc { c with
      history := c.history ++ [.segment a ∅ ∅]
      pc := Function.update c.pc a (nextAction a (enc a) code).cursor } := by
  have tr : Machine.trace ⟨c.mem, c.history ++ [.segment a ∅ ∅], c.pending⟩ = c.trace :=
    trace_segment _ _ _ _ _ _ _
  refine ⟨inv.pend, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro b hb'
    have ne : b ≠ a := by rintro rfl; rw [hb] at hb'; cases hb'
    simp [Function.update_of_ne ne, inv.idle b hb']
  · intro b
    change ∃ cd, _ ∧ _ ∧ (Machine.trace ⟨c.mem, c.history ++ [.segment a ∅ ∅], c.pending⟩).filter _ ++ _ = _
    rw [tr]
    by_cases same : b = a
    · subst same
      exact ⟨code, hr, by simpa using at_cursor b (enc b) code, htr⟩
    · obtain ⟨cd, h1, h2, h3⟩ := inv.cur b
      exact ⟨cd, h1, by simpa [Function.update_of_ne same] using h2, h3⟩
  · intro x hx
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact inv.occ x hx
    · exact .inl ⟨a, rfl⟩
  · change c.mem = writeAll l.cells s ((Machine.trace ⟨c.mem, c.history ++ [.segment a ∅ ∅], c.pending⟩).filterMap _)
    rw [tr]; exact inv.mem
  · intro b hb'; exact (inv.sig b hb').append (by simp [Occurrence.event?])
  · exact inv.waited.append (by simp [Occurrence.event?])
  · exact inv.loaded.append (by simp [Occurrence.event?])

theorem inv_after_fire {enc} {c : Config P} (inv : m.Inv l s enc c) {a : Agent}
    {entry : List Instr} (hb : m.body a = some entry) {ev : Event} {d : AccessValue}
    {mem' : DistState} {rest : List Instr} (hr : m.Reach a rest)
    (htr : c.trace.filter (fun y => decide (y.1 = a)) ++ (a, ev) :: scriptTrace a rest = m.script a)
    (hmem : mem' = writeAll l.cells s ((c.trace ++ [(a, ev)]).filterMap m.traceWrite))
    (nsig : (a, ev) = (m.writer, m.signalEv) → ∀ b ∈ m.readers,
      ∃ i < c.history.length, (c.history[i]? >>= Occurrence.event?) = some (m.writer, m.storeEv b))
    (nwait : ev = m.waitEv →
      ∃ i < c.history.length, (c.history[i]? >>= Occurrence.event?) = some (m.writer, m.signalEv))
    (nload : ev = m.loadEv a →
      ∃ i < c.history.length, (c.history[i]? >>= Occurrence.event?) = some (a, m.waitEv)) :
    m.Inv l s enc (Config.mk ⟨mem', c.history ++ [.issued a ⟨a, ev, d⟩], c.pending⟩
      (Function.update c.pc a (some (.ready (enc a rest))))) := by
  have tr : Machine.trace ⟨mem', c.history ++ [.issued a ⟨a, ev, d⟩], c.pending⟩ = c.trace ++ [(a, ev)] :=
    trace_issued _ _ _ _ _
  refine ⟨inv.pend, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro b hb'
    have ne : b ≠ a := by rintro rfl; rw [hb] at hb'; cases hb'
    simp [Function.update_of_ne ne, inv.idle b hb']
  · intro b
    change ∃ cd, _ ∧ _ ∧ (Machine.trace ⟨mem', c.history ++ [.issued a ⟨a, ev, d⟩], c.pending⟩).filter _ ++ _ = _
    rw [tr]
    by_cases same : b = a
    · subst same
      refine ⟨rest, hr, by simp [At], ?_⟩
      rw [filter_snoc_self, List.append_assoc]
      exact htr
    · obtain ⟨cd, h1, h2, h3⟩ := inv.cur b
      exact ⟨cd, h1, by simpa [Function.update_of_ne same] using h2, by rw [filter_snoc_other _ same]; exact h3⟩
  · intro x hx
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact inv.occ x hx
    · exact .inr ⟨⟨a, ev, d⟩, rfl⟩
  · change mem' = writeAll l.cells s ((Machine.trace ⟨mem', c.history ++ [.issued a ⟨a, ev, d⟩], c.pending⟩).filterMap _)
    rw [tr]; exact hmem
  · intro b hb'
    refine (inv.sig b hb').append ?_
    intro e he ht
    simp only [Occurrence.event?, Option.some.injEq] at he
    subst he
    obtain ⟨i, lt, hi⟩ := nsig ht b hb'
    exact ⟨i, lt, _, hi, rfl⟩
  · refine inv.waited.append ?_
    intro e he ht
    simp only [Occurrence.event?, Option.some.injEq] at he
    subst he
    obtain ⟨i, lt, hi⟩ := nwait ht
    exact ⟨i, lt, _, hi, rfl⟩
  · refine inv.loaded.append ?_
    intro e he ht
    simp only [Occurrence.event?, Option.some.injEq] at he
    subst he
    obtain ⟨i, lt, hi⟩ := nload ht
    exact ⟨i, lt, _, hi, rfl⟩

theorem Inv.signal_of_writer_stores {c : Config P} {rest : List Instr}
    (htr : c.trace.filter (fun y => decide (y.1 = m.writer)) ++ (m.writer, m.signalEv) :: scriptTrace m.writer rest =
      m.script m.writer) :
    ∀ b ∈ m.readers, (m.writer, m.storeEv b) ∈ c.trace := by
  intro b hb
  rw [writer_script] at htr
  have eq := last_unique (by simp [storeEv, signalEv]) htr
  have : (m.writer, m.storeEv b) ∈ c.trace.filter (fun y => decide (y.1 = m.writer)) := by
    rw [eq]; exact List.mem_map.mpr ⟨b, hb, rfl⟩
  exact (List.mem_filter.mp this).1

theorem Inv.mem_write {enc} {c : Config P} (inv : m.Inv l s enc c) {e : Agent × Event} {p : Addr}
    {v : MemCell} (hq : m.traceWrite e = some (p, v)) :
    l.cells.put c.mem p v = writeAll l.cells s ((c.trace ++ [e]).filterMap m.traceWrite) := by
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, hq]
  rw [writeAll_append, inv.mem]

theorem Inv.mem_skip {enc} {c : Config P} (inv : m.Inv l s enc c) {e : Agent × Event}
    (hq : m.traceWrite e = none) : c.mem = writeAll l.cells s ((c.trace ++ [e]).filterMap m.traceWrite) := by
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, hq, List.append_nil]
  exact inv.mem

theorem inv_fire (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c) {a : Agent}
    {entry cd : List Instr} {h : Emission} {t : List Emission} {k : List (Option MemCell) → P}
    {final : Machine} {values : List (Option MemCell)}
    (hb : m.body a = some entry) (hr : m.Reach a cd) (hat : nextAction a (enc a) cd = .emitGroup h t k)
    (htr : c.trace.filter (fun y => decide (y.1 = a)) ++ scriptTrace a cd = m.script a)
    (events : FireGroup l a c.toMachine (h :: t) final values) :
    m.Inv l s enc { final with pc := Function.update c.pc a (some (.ready (k values))) } := by
  have ad := valid.addrs
  rcases body_participant hb with rfl | ⟨hrd, hw⟩
  · simp only [Reach, if_true] at hr
    obtain ⟨pre, eq⟩ := hr
    cases cd with
    | nil => simp [nextAction] at hat
    | cons i rest =>
      have restReach : m.Reach m.writer rest := by
        simp only [Reach, if_true]; exact ⟨pre ++ [i], by simpa using eq⟩
      rcases mem_writerCode (eq ▸ List.mem_append_right pre (List.mem_cons_self ..)) with ⟨r, hr', rfl⟩ | rfl
      · simp only [store, nextAction] at hat
        cases hat
        cases events with
        | cons _ _ _ fire tail =>
          cases tail
          cases fire
          refine inv_after_fire inv hb restReach htr ?_ ?_ ?_ ?_
          · exact inv.mem_write rfl
          · intro eq'; simp [signalEv] at eq'
          · intro eq'; cases eq'
          · intro eq'; simp [loadEv] at eq'
      · simp only [signal, nextAction] at hat
        cases hat
        cases events with
        | cons _ _ _ fire tail =>
          cases tail
          cases fire
          refine inv_after_fire inv hb restReach htr ?_ ?_ ?_ ?_
          · exact inv.mem_write rfl
          · intro _ b hb'
            exact mem_trace_index (Inv.signal_of_writer_stores htr b hb')
          · intro eq'; cases eq'
          · intro eq'; cases eq'
  · simp only [Reach, hw, if_false, hrd, if_true] at hr
    rcases hr with rfl | rfl | rfl | rfl
    · simp only [readerCode, wait, nextAction] at hat
      cases hat
      cases events with
      | cons _ _ _ fire tail =>
        cases tail
        cases fire with
        | wait _ _ _ _ _ old read enabled =>
          have restReach : m.Reach a [.copy (m.replica a) (m.result a)] := by simp [Reach, hw, hrd]
          refine inv_after_fire inv hb restReach htr ?_ ?_ ?_ ?_
          · exact inv.mem_skip rfl
          · intro eq'; simp [signalEv] at eq'
          · intro _
            rcases inv.flag_cell valid with ⟨sig, _⟩ | ⟨_, cell⟩
            · exact mem_trace_index sig
            · simp only [Machine.count?, cell, VeriTile.Triton.MemCell.readAs_of_same,
                Option.some.injEq] at read
              simp [Cmp.holds, ← read] at enabled
          · intro eq'; cases eq'
    · simp only [nextAction] at hat
      cases hat
      cases events with
      | cons _ _ _ fire tail =>
        cases tail
        cases fire
        rw [reader_script m hrd hw] at htr
        have waitIn : (a, m.waitEv) ∈ c.trace := by
          have h2 : c.trace.filter (fun y => decide (y.1 = a)) ++ [(a, m.loadEv a), (a, m.resultEv a)] =
              [(a, m.waitEv)] ++ [(a, m.loadEv a), (a, m.resultEv a)] := htr
          have : c.trace.filter (fun y => decide (y.1 = a)) = [(a, m.waitEv)] := List.append_cancel_right h2
          have mem : (a, m.waitEv) ∈ c.trace.filter (fun y => decide (y.1 = a)) := by rw [this]; simp
          exact (List.mem_filter.mp mem).1
        obtain ⟨mi, miLt, hmi⟩ := mem_trace_index waitIn
        have hv : c.mem.cell (m.replica a) = m.value := by
          obtain ⟨kk, _, _, hkk, rfl⟩ := inv.waited mi _ hmi rfl
          obtain ⟨ii, _, _, hii, rfl⟩ := inv.sig a hrd kk _ hkk rfl
          rw [inv.mem]
          refine writeAll_cell _ (inv.writes_replica valid hrd) (List.mem_map.mpr ⟨(m.replica a, m.value), ?_, rfl⟩)
          exact List.mem_filterMap.mpr ⟨_, index_mem_trace hii, by simp [traceWrite, storeEv]⟩
        show m.Inv l s enc (Config.mk ⟨c.mem, c.history ++ [.issued a ⟨a, m.loadEv a, .noValue⟩], c.pending⟩
          (Function.update c.pc a (some (.ready (enc a [store (m.result a) (c.mem.cell (m.replica a))])))))
        rw [hv]
        refine inv_after_fire inv hb (by simp [Reach, hw, hrd]) (by rw [reader_script m hrd hw]; exact htr) ?_ ?_ ?_ ?_
        · exact inv.mem_skip rfl
        · intro eq'; simp [loadEv, signalEv] at eq'
        · intro eq'; simp [loadEv, waitEv] at eq'
        · intro _; exact ⟨mi, miLt, hmi⟩
    · simp only [store, nextAction] at hat
      cases hat
      cases events with
      | cons _ _ _ fire tail =>
        cases tail
        cases fire
        refine inv_after_fire inv hb (by simp [Reach, hw, hrd]) htr ?_ ?_ ?_ ?_
        · exact inv.mem_write rfl
        · intro eq'; simp [signalEv] at eq'
        · intro eq'; cases eq'
        · intro eq'; simp [loadEv] at eq'
    · simp [nextAction] at hat

theorem inv_step (valid : m.Valid l s) {enc} (real : m.Real l enc) {c u : Config P} {ch : Choice}
    (inv : m.Inv l s enc c) (mv : step l c ch u) : m.Inv l s enc u := by
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    obtain ⟨entry, hb⟩ := inv.body_some atPC
    obtain ⟨cd, hr, hat, htr⟩ := inv.cur a
    rw [atPC] at hat
    change pc = enc a cd at hat
    subst hat code
    obtain ⟨hseg, hnext⟩ := real a entry hb cd (reach_suffix hb hr)
    have hm : mem = c.mem := by
      rw [hseg] at success; simpa [idleSegment] using success.symm
    subst hm
    rw [hseg, hnext]
    exact inv_after_segment inv hb hr htr
  | @fire a h t k final values atPC owned events =>
    obtain ⟨entry, hb⟩ := inv.body_some atPC
    obtain ⟨cd, hr, hat, htr⟩ := inv.cur a
    rw [atPC] at hat
    exact inv_fire valid inv hb hr hat htr events
  | deliver outstanding => rw [inv.pend] at outstanding; simp at outstanding

theorem inv_run (valid : m.Valid l s) {enc} (real : m.Real l enc) {c f : Config P} {sched : Schedule}
    (inv : m.Inv l s enc c) (run : Run l c sched f) : m.Inv l s enc f := by
  induction run with
  | nil => exact inv
  | cons first _ ih => exact ih (inv_step valid real inv first)

/-! ### Progress and fault freedom -/

theorem Inv.fire_step {enc} {c : Config P} (inv : m.Inv l s enc c) {a : Agent} {x : Emission}
    {k : List (Option MemCell) → P} {mem : DistState} {pending : List Outstanding}
    {v : Option MemCell} (hc : c.pc a = some (.waiting x [] k)) (actor : x.actor = a)
    (acc : x.event.AccessibleBy l.symm x.actor) (fire : Fire l c.toMachine x mem pending v) :
    ∃ u, step l c (.agent a) u :=
  ⟨_, step.fire hc (by intro y hy; simp at hy; subst hy; rw [actor]; exact withinSelf a)
    (.cons acc (fun _ p _ _ => inv.noInFlight p) (inv.notFence x) fire (.nil _))⟩

theorem progress (valid : m.Valid l s) {enc} (real : m.Real l enc) {c : Config P}
    (inv : m.Inv l s enc c) {a : Agent} {cur : Cursor P} (hc : c.pc a = some cur) :
    (∃ u, step l c (.agent a) u) ∨
      (a ≠ m.writer ∧ (m.writer, m.signalEv) ∉ c.trace ∧
        ∃ h k, cur = .waiting h [] k ∧ h.actor = a ∧ BlockedGroup l a c.toMachine [h]) := by
  obtain ⟨entry, hb⟩ := inv.body_some hc
  obtain ⟨cd, hr, hat, _⟩ := inv.cur a
  rw [hc] at hat
  cases cur with
  | ready pc =>
    change pc = enc a cd at hat
    subst hat
    obtain ⟨hseg, _⟩ := real a entry hb cd (reach_suffix hb hr)
    refine .inl ⟨_, step.segment (seg := (l.program a).segment (enc a cd)) (mem := c.mem) hc rfl
      (by rw [hseg]; rfl) ?_ (by rw [hseg]; rfl)⟩
    intro p hp
    rw [hseg] at hp
    simp [idleSegment] at hp
  | waiting h t k =>
    change nextAction a (enc a) cd = .emitGroup h t k at hat
    rcases body_participant hb with rfl | ⟨hrd, hw⟩
    · simp only [Reach, if_true] at hr
      obtain ⟨pre, eq⟩ := hr
      cases cd with
      | nil => simp [nextAction] at hat
      | cons i rest =>
        rcases mem_writerCode (eq ▸ List.mem_append_right pre (List.mem_cons_self ..)) with ⟨r, hr', rfl⟩ | rfl
        · simp only [store, nextAction] at hat
          cases hat
          refine .inl (inv.fire_step hc rfl ?_ (.store _ _ _ _))
          intro kind p mode hm
          simp [Event.accesses] at hm
          obtain ⟨rfl, rfl, rfl⟩ := hm
          exact valid.writerAccess _ (List.mem_cons_of_mem _ (List.mem_map_of_mem hr'))
        · simp only [signal, nextAction] at hat
          cases hat
          refine .inl (inv.fire_step hc rfl ?_ (.bump _ _ 0 (by simp)))
          intro kind p mode hm
          simp [Event.accesses, Bump.accesses] at hm
          obtain ⟨rfl, rfl, rfl⟩ := hm
          exact valid.writerAccess _ (List.mem_cons_self ..)
    · simp only [Reach, hw, if_false, hrd, if_true] at hr
      have acc : ∀ p ∈ [m.flag, m.replica a, m.result a], AccessibleAt l.symm a p :=
        valid.readerAccess a hrd
      rcases hr with rfl | rfl | rfl | rfl
      · simp only [readerCode, wait, nextAction] at hat
        cases hat
        have accW : (Event.wait (.word m.flag) .eq 1 m.acquire).AccessibleBy l.symm a := by
          intro kind p mode hm
          simp [Event.accesses] at hm
          obtain ⟨rfl, rfl, rfl⟩ := hm
          exact acc _ (by simp)
        rcases inv.flag_cell valid with ⟨_, cell⟩ | ⟨nsig, cell⟩
        · exact .inl (inv.fire_step hc rfl accW
            (.wait _ _ _ _ _ 1 (by simp [Machine.count?, cell]) (by simp [Cmp.holds])))
        · refine .inr ⟨hw, nsig, _, _, rfl, rfl, [], _, [], c.toMachine, [], rfl, .nil _, accW,
            fun _ p _ _ => inv.noInFlight p, .inr ⟨.word m.flag, .eq, 1, m.acquire, 0, rfl, rfl, ?_, ?_⟩⟩
          · simp [Machine.count?, cell]
          · simp [Cmp.holds]
      · simp only [nextAction] at hat
        cases hat
        refine .inl (inv.fire_step hc rfl ?_ (.load _ _ _))
        intro kind p mode hm
        simp [Event.accesses] at hm
        obtain ⟨rfl, rfl, rfl⟩ := hm
        exact acc _ (by simp)
      · simp only [store, nextAction] at hat
        cases hat
        refine .inl (inv.fire_step hc rfl ?_ (.store _ _ _ _))
        intro kind p mode hm
        simp [Event.accesses] at hm
        obtain ⟨rfl, rfl, rfl⟩ := hm
        exact acc _ (by simp)
      · simp [nextAction] at hat

theorem Inv.noFault (valid : m.Valid l s) {enc} (real : m.Real l enc) {c : Config P}
    (inv : m.Inv l s enc c) : ¬ Fault l c := by
  rintro (⟨a, cur, hc, nostep, hm⟩ | ⟨o, ho, _⟩)
  · rcases progress valid real inv hc with st | ⟨_, _, h, k, rfl, actor, blocked⟩
    · exact nostep st
    · exact hm ⟨by intro x hx; simp at hx; subst hx; rw [actor]; exact withinSelf a, blocked⟩
  · rw [inv.pend] at ho; cases ho

/-! ### Race freedom -/

theorem Inv.event_of_access {enc} {c : Config P} (inv : m.Inv l s enc c) {i : Nat} {x : Occurrence}
    {p : Addr} {k : AccessKind} {mo : Mode} (hx : c.history[i]? = some x) (ax : x.access p k mo) :
    ∃ e : Emission, x = .issued e.actor e ∧ (k, p, mo) ∈ e.event.accesses ∧
      (c.history[i]? >>= Occurrence.event?) = some (e.actor, e.event) ∧ m.Shape (e.actor, e.event) := by
  rcases inv.occ x (List.mem_of_getElem? hx) with ⟨b, rfl⟩ | ⟨e, rfl⟩
  · cases k <;> cases mo <;> simp [Occurrence.access] at ax
  · have ev : (c.history[i]? >>= Occurrence.event?) = some (e.actor, e.event) := by
      rw [hx]; rfl
    exact ⟨e, rfl, ax, ev, inv.shape (index_mem_trace ev)⟩

theorem Inv.event_program {enc} {c : Config P} (inv : m.Inv l s enc c) {i : Nat} {e : Agent × Event}
    (hi : (c.history[i]? >>= Occurrence.event?) = some e) :
    ∃ x, c.history[i]? = some x ∧ x.program? = some e.1 ∧ x.event? = some e := by
  obtain ⟨x, hx, ex⟩ := Option.bind_eq_some_iff.mp hi
  rcases inv.occ x (List.mem_of_getElem? hx) with ⟨b, rfl⟩ | ⟨f, rfl⟩
  · simp [Occurrence.event?] at ex
  · simp only [Occurrence.event?, Option.some.injEq] at ex
    subst ex
    exact ⟨_, hx, rfl, rfl⟩

/-- Which access of which script event touches `p`. -/
theorem shape_access (_ad : m.Addrs) {y : Agent × Event} {k : AccessKind} {p : Addr} {mo : Mode}
    (shape : m.Shape y) (hy : (k, p, mo) ∈ y.2.accesses) :
    (p = m.flag ∧ ((y = (m.writer, m.signalEv) ∧ k = .store) ∨
      (y.1 ∈ m.readers ∧ y.1 ≠ m.writer ∧ y.2 = m.waitEv ∧ k = .load))) ∨
    (∃ r ∈ m.readers, p = m.replica r ∧
      ((y = (m.writer, m.storeEv r) ∧ k = .store) ∨ (y = (r, m.loadEv r) ∧ r ≠ m.writer ∧ k = .load))) ∨
    (∃ r ∈ m.readers, p = m.result r ∧ y = (r, m.resultEv r) ∧ k = .store) := by
  obtain ⟨b, ev⟩ := y
  rcases shape with ⟨hb, r, hr, he⟩ | ⟨hb, he⟩ | ⟨hb, hw, he | he | he⟩ <;>
    simp only at hb he <;> subst he
  · subst hb
    simp [storeEv, Event.accesses] at hy
    obtain ⟨rfl, rfl, rfl⟩ := hy
    exact .inr (.inl ⟨r, hr, rfl, .inl ⟨rfl, rfl⟩⟩)
  · subst hb
    simp [signalEv, Event.accesses, Bump.accesses] at hy
    obtain ⟨rfl, rfl, rfl⟩ := hy
    exact .inl ⟨rfl, .inl ⟨rfl, rfl⟩⟩
  · simp [waitEv, Event.accesses] at hy
    obtain ⟨rfl, rfl, rfl⟩ := hy
    exact .inl ⟨rfl, .inr ⟨hb, hw, rfl, rfl⟩⟩
  · simp [loadEv, Event.accesses] at hy
    obtain ⟨rfl, rfl, rfl⟩ := hy
    exact .inr (.inl ⟨b, hb, rfl, .inr ⟨rfl, hw, rfl⟩⟩)
  · simp [resultEv, Event.accesses] at hy
    obtain ⟨rfl, rfl, rfl⟩ := hy
    exact .inr (.inr ⟨b, hb, rfl, rfl, rfl⟩)

theorem Inv.readsFrom (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c) {i j : Nat}
    (lt : i < j) (hi : (c.history[i]? >>= Occurrence.event?) = some (m.writer, m.signalEv)) :
    ReadsFrom c.history i j (.word m.flag) := by
  refine ⟨lt, ?_, by simp [Counter.IsBarrier]⟩
  intro k' z ik kj hz kk mo az wz
  obtain ⟨e, rfl, acc, ev, shape⟩ := inv.event_of_access hz az
  rcases shape_access valid.addrs shape acc with ⟨_, ⟨eq, _⟩ | ⟨_, _, _, rfl⟩⟩ | ⟨r, hr, eq, _⟩ |
      ⟨r, hr, eq, _⟩
  · rw [eq] at ev
    have := inv.unique valid ev hi
    omega
  · simp [AccessKind.writes] at wz
  · exact absurd eq.symm (valid.addrs.replica_flag r hr)
  · exact absurd eq.symm (valid.addrs.result_flag r hr)

theorem Inv.syncHB (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c) {i j : Nat}
    {b : Agent} {p : Addr} (hb : b ∈ m.readers) (hp : p ∈ [m.flag, m.replica b]) (lt : i < j)
    (hi : (c.history[i]? >>= Occurrence.event?) = some (m.writer, m.signalEv))
    (hj : (c.history[j]? >>= Occurrence.event?) = some (b, m.waitEv)) :
    DirectHB l c.history p i j := by
  obtain ⟨x, hx, _, ex⟩ := inv.event_program hi
  obtain ⟨y, hy, _, ey⟩ := inv.event_program hj
  exact ⟨x, y, hx, hy, lt, .inr (.inr (.inr (.inl ⟨_, _, .word m.flag, m.release, ex, ey, rfl,
    inv.readsFrom valid lt hi, ⟨.word m.flag, m.release, m.acquire, rfl, rfl, valid.visible b hb p hp⟩⟩)))⟩

theorem Inv.programHB {enc} {c : Config P} (inv : m.Inv l s enc c) {i j : Nat} {p : Addr}
    {e e' : Agent × Event} (lt : i < j)
    (hi : (c.history[i]? >>= Occurrence.event?) = some e)
    (hj : (c.history[j]? >>= Occurrence.event?) = some e') (same : e.1 = e'.1) :
    DirectHB l c.history p i j := by
  obtain ⟨x, hx, px, _⟩ := inv.event_program hi
  obtain ⟨y, hy, py, _⟩ := inv.event_program hj
  exact ⟨x, y, hx, hy, lt, .inl ⟨e.1, px, same ▸ py⟩⟩

theorem Inv.drf (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c) :
    ¬ DataRace l c.history := by
  have ad := valid.addrs
  rintro ⟨i, j, x, y, p, k, k', mo, mo', lt, hx, hy, ax, ay, wr, _, nhb⟩
  obtain ⟨ex, rfl, accx, evx, shx⟩ := inv.event_of_access hx ax
  obtain ⟨ey, rfl, accy, evy, shy⟩ := inv.event_of_access hy ay
  by_cases same : ex.actor = ey.actor
  · exact nhb (.single (inv.programHB lt evx evy same))
  -- The pairs of different participants that touch one cell.
  have cross1 : ∀ r ∈ m.readers, ∀ {i j : Nat}, i < j →
      (c.history[i]? >>= Occurrence.event?) = some (m.writer, m.storeEv r) →
      (c.history[j]? >>= Occurrence.event?) = some (r, m.loadEv r) → HB l c.history (m.replica r) i j := by
    intro r hr i j lt hi hj
    obtain ⟨mi, miLt, _, hmi, rfl⟩ := inv.loaded j _ hj rfl
    obtain ⟨kk, kkLt, _, hkk, rfl⟩ := inv.waited mi _ hmi rfl
    obtain ⟨ii, iiLt, _, hii, rfl⟩ := inv.sig r hr kk _ hkk rfl
    have := inv.unique valid hii hi
    subst this
    exact .tail (.tail (.single (inv.programHB iiLt hii hkk rfl))
      (inv.syncHB valid hr (by simp) kkLt hkk hmi)) (inv.programHB miLt hmi hj rfl)
  have order1 : ∀ r ∈ m.readers, ∀ {i j : Nat}, i < j →
      (c.history[i]? >>= Occurrence.event?) = some (r, m.loadEv r) →
      (c.history[j]? >>= Occurrence.event?) = some (m.writer, m.storeEv r) → False := by
    intro r hr i j lt hi hj
    obtain ⟨mi, miLt, _, hmi, rfl⟩ := inv.loaded i _ hi rfl
    obtain ⟨kk, kkLt, _, hkk, rfl⟩ := inv.waited mi _ hmi rfl
    obtain ⟨ii, iiLt, _, hii, rfl⟩ := inv.sig r hr kk _ hkk rfl
    have := inv.unique valid hii hj
    omega
  have order2 : ∀ {i j : Nat} {b : Agent}, i < j →
      (c.history[i]? >>= Occurrence.event?) = some (b, m.waitEv) →
      (c.history[j]? >>= Occurrence.event?) = some (m.writer, m.signalEv) → False := by
    intro i j b lt hi hj
    obtain ⟨kk, kkLt, _, hkk, rfl⟩ := inv.waited i _ hi rfl
    have := inv.unique valid hkk hj
    omega
  rcases shape_access ad shx accx with ⟨rfl, hX⟩ | ⟨r, hr, rfl, hX⟩ | ⟨r, hr, rfl, hX⟩ <;>
    rcases shape_access ad shy accy with ⟨pe, hY⟩ | ⟨r', hr', pe, hY⟩ | ⟨r', hr', pe, hY⟩
  -- flag / flag
  · rcases hX with ⟨eX, rfl⟩ | ⟨bX, wX, eX, rfl⟩ <;> rcases hY with ⟨eY, rfl⟩ | ⟨bY, wY, eY, rfl⟩
    · exact same ((congrArg Prod.fst eX).trans (congrArg Prod.fst eY).symm)
    · rw [eX] at evx
      exact nhb (.single (inv.syncHB valid (b := ey.actor) bY (by simp) lt evx
        (by rw [evy, show ey.event = m.waitEv from eY])))
    · rw [eY] at evy
      exact order2 (b := ex.actor) lt (by rw [evx, show ex.event = m.waitEv from eX]) evy
    · simp [AccessKind.writes] at wr
  · exact absurd pe.symm (ad.replica_flag r' hr')
  · exact absurd pe.symm (ad.result_flag r' hr')
  · exact absurd pe (ad.replica_flag r hr)
  -- replica / replica
  · have rr := ad.replica_inj r hr r' hr' pe
    subst rr
    rcases hX with ⟨eX, rfl⟩ | ⟨eX, wX, rfl⟩ <;> rcases hY with ⟨eY, rfl⟩ | ⟨eY, wY, rfl⟩
    · exact same ((congrArg Prod.fst eX).trans (congrArg Prod.fst eY).symm)
    · rw [eX] at evx; rw [eY] at evy
      exact nhb (cross1 r hr lt evx evy)
    · rw [eX] at evx; rw [eY] at evy
      exact order1 r hr lt evx evy
    · exact same ((congrArg Prod.fst eX).trans (congrArg Prod.fst eY).symm)
  · exact absurd pe (ad.replica_result r hr r' hr')
  · exact absurd pe (ad.result_flag r hr)
  · exact absurd pe.symm (ad.replica_result r' hr' r hr)
  -- result / result
  · have rr := ad.result_inj r hr r' hr' pe
    subst rr
    exact same ((congrArg Prod.fst hX.1).trans (congrArg Prod.fst hY.1).symm)

/-! ### Completion and final memory -/

def parts (m : MultimemStore) : List Agent := m.writer :: m.readers

def allScripts (m : MultimemStore) : Trace := m.parts.flatMap m.script

def isReady : Option (Cursor P) → Bool
  | some (.ready _) => true
  | _ => false

def μ (m : MultimemStore) (c : Config P) : Nat :=
  2 * (m.allScripts.length - c.trace.length) + m.parts.countP (fun b => isReady (c.pc b))

theorem parts_nodup (valid : m.Valid l s) : m.parts.Nodup :=
  List.nodup_cons.mpr ⟨valid.oneRole, valid.addrs.readers_nodup⟩

theorem sum_single {L : List Agent} (nd : L.Nodup) (g : Agent → Nat) (x : Agent)
    (zero : ∀ b ∈ L, b ≠ x → g b = 0) : (L.map g).sum = if x ∈ L then g x else 0 := by
  induction L with
  | nil => simp
  | cons y ys ih =>
    obtain ⟨notIn, nd'⟩ := List.nodup_cons.mp nd
    rw [List.map_cons, List.sum_cons, ih nd' (fun b hb ne => zero b (List.mem_cons_of_mem _ hb) ne)]
    by_cases hy : y = x
    · subst hy; simp [notIn]
    · rw [zero y (List.mem_cons_self ..) hy]
      by_cases hx : x ∈ ys
      · simp [hx]
      · have : x ∉ y :: ys := by simp [hx, Ne.symm hy]
        simp [hx, this]

theorem count_allScripts (valid : m.Valid l s) (e : Agent × Event) :
    m.allScripts.count e = (m.script e.1).count e := by
  rw [allScripts, List.count_flatMap]
  have zero : ∀ b ∈ m.parts, b ≠ e.1 → (List.count e ∘ m.script) b = 0 := by
    intro b _ ne
    exact List.count_eq_zero.mpr fun he => ne (scriptTrace_actor he).symm
  rw [sum_single (parts_nodup valid) _ e.1 zero]
  split_ifs with hin
  · rfl
  · have hb : m.body e.1 = none := by
      simp only [parts, List.mem_cons, not_or] at hin
      simp [body, hin.1, hin.2]
    simp [other_script m hb]

theorem Inv.length_le (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c) :
    c.trace.length ≤ m.allScripts.length := by
  refine List.Subperm.length_le (List.subperm_ext_iff.mpr fun e _ => ?_)
  rw [count_allScripts valid]
  exact inv.count_le e

theorem Inv.perm_of_complete (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c)
    (done : ∀ a, c.pc a = none) : List.Perm c.trace m.allScripts := by
  refine List.perm_iff_count.mpr fun e => ?_
  rw [count_allScripts valid]
  obtain ⟨code, _, hat, eq⟩ := inv.cur e.1
  rw [done] at hat
  change code = [] at hat
  subst hat
  rw [← List.count_filter (p := fun y => decide (y.1 = e.1)) (by simp), ← eq]
  simp [scriptTrace]

theorem filterMap_readers (m : MultimemStore) (L : List Agent) :
    (L.flatMap fun b => [(b, m.waitEv), (b, m.loadEv b), (b, m.resultEv b)]).filterMap m.traceWrite =
      L.map fun b => (m.result b, m.value) := by
  induction L with
  | nil => rfl
  | cons b L ih =>
    rw [List.flatMap_cons, List.filterMap_append, ih]
    simp [traceWrite, waitEv, loadEv, resultEv]

theorem allScripts_writes (valid : m.Valid l s) :
    m.allScripts.filterMap m.traceWrite = m.sequentialWrites := by
  have readers : m.readers.flatMap m.script =
      m.readers.flatMap fun b => [(b, m.waitEv), (b, m.loadEv b), (b, m.resultEv b)] :=
    List.flatMap_congr fun b hb => reader_script m hb (fun eq => valid.oneRole (eq ▸ hb))
  rw [allScripts, parts, List.flatMap_cons, readers, writer_script, List.filterMap_append,
    filterMap_readers]
  simp [sequentialWrites, traceWrite, storeEv, signalEv, List.filterMap_map]

theorem Inv.final_mem (valid : m.Valid l s) {enc} {c : Config P} (inv : m.Inv l s enc c)
    (done : ∀ a, c.pc a = none) :
    c.mem = m.sequentialWrites.foldl (fun mem pv => l.cells.put mem pv.1 pv.2) s := by
  have perm : List.Perm m.sequentialWrites (c.trace.filterMap m.traceWrite) := by
    rw [← allScripts_writes valid]
    exact ((inv.perm_of_complete valid done).filterMap m.traceWrite).symm
  rw [inv.mem, ← writeAll_perm l.cells s perm valid.separate]
  rfl

theorem isReady_cursor (n : Next P) : isReady n.cursor = false := by
  cases n <;> rfl

theorem countP_drop {L : List Agent} {f g : Agent → Bool} {a : Agent}
    (others : ∀ b, b ≠ a → g b = f b) (was : f a = true) (now : g a = false) (ha : a ∈ L) :
    L.countP g < L.countP f := by
  induction L with
  | nil => cases ha
  | cons x xs ih =>
    rw [List.countP_cons, List.countP_cons]
    by_cases hx : x = a
    · subst hx
      have le : xs.countP g ≤ xs.countP f := List.countP_mono_left fun b _ hb => by
        by_cases e : b = x
        · subst e; simp [now] at hb
        · rwa [← others b e]
      simp [was, now]; omega
    · have := ih ((List.mem_cons.mp ha).resolve_left (Ne.symm hx))
      rw [others x hx]; omega

theorem countP_raise {L : List Agent} (nd : L.Nodup) {f g : Agent → Bool} {a : Agent}
    (others : ∀ b, b ≠ a → g b = f b) : L.countP g ≤ L.countP f + 1 := by
  induction L with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨notIn, nd'⟩ := List.nodup_cons.mp nd
    rw [List.countP_cons, List.countP_cons]
    by_cases hx : x = a
    · subst hx
      have : xs.countP g = xs.countP f :=
        List.countP_congr fun b hb => by rw [others b (fun e => notIn (e ▸ hb))]
      split <;> split <;> omega
    · rw [others x hx]; have := ih nd'; omega

theorem next_tail {a : Agent} {e : List Instr → P} {cd : List Instr} {h t k}
    (hat : nextAction a e cd = .emitGroup h t k) : t = [] := by
  cases cd with
  | nil => cases hat
  | cons i rest => cases i <;> cases hat <;> rfl

theorem FireGroup.history_eq {a : Agent} {s f : Machine} {xs : List Emission} {vs}
    (g : FireGroup l a s xs f vs) : f.history = s.history ++ xs.map (.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => rw [ih]; simp

theorem μ_step (valid : m.Valid l s) {enc} {c u : Config P} {a : Agent}
    (inv : m.Inv l s enc c) (invU : m.Inv l s enc u) (mv : step l c (.agent a) u) : m.μ u < m.μ c := by
  have nd := parts_nodup valid
  have inParts : ∀ {cur}, c.pc a = some cur → a ∈ m.parts := by
    intro cur hc
    obtain ⟨_, hb⟩ := inv.body_some hc
    rcases body_participant hb with rfl | ⟨hr, _⟩
    · exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem _ hr
  cases mv with
  | @segment _ pc seg mem atPC code owner access success =>
    have tr : Machine.trace ⟨mem, c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)], c.pending⟩ =
        c.trace := by simp [Machine.trace, Occurrence.event?]
    have := countP_drop (L := m.parts) (f := fun b => isReady (c.pc b)) (a := a)
      (g := fun b => isReady (Function.update c.pc a ((l.program a).next pc c.mem).cursor b))
      (fun b ne => by simp [Function.update_of_ne ne]) (by simp [atPC, isReady])
      (by simp [isReady_cursor]) (inParts atPC)
    change 2 * (m.allScripts.length -
        (Machine.trace ⟨mem, c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)], c.pending⟩).length) +
      m.parts.countP (fun b => isReady (Function.update c.pc a ((l.program a).next pc c.mem).cursor b)) <
      2 * (m.allScripts.length - c.trace.length) + m.parts.countP (fun b => isReady (c.pc b))
    rw [tr]
    omega
  | @fire _ h t k final values atPC owned events =>
    obtain ⟨cd, _, hat, _⟩ := inv.cur a
    rw [atPC] at hat
    have tEmpty := next_tail (show nextAction a (enc a) cd = .emitGroup h t k from hat)
    subst tEmpty
    have hist := FireGroup.history_eq events
    have tr : Machine.trace final = c.trace ++ [(h.actor, h.event)] := by
      simp [Machine.trace, hist, Occurrence.event?]
    have bound := invU.length_le valid
    change (Machine.trace final).length ≤ _ at bound
    rw [tr, List.length_append, List.length_singleton] at bound
    have raise := countP_raise (L := m.parts) nd (f := fun b => isReady (c.pc b)) (a := a)
      (g := fun b => isReady (Function.update c.pc a (some (.ready (k values))) b))
      (fun b ne => by simp [Function.update_of_ne ne])
    have drop : (m.parts.countP fun b => isReady (Function.update c.pc a (some (.ready (k values))) b)) ≤
        m.parts.countP (fun b => isReady (c.pc b)) + 1 := raise
    change 2 * (m.allScripts.length - (Machine.trace final).length) +
      m.parts.countP (fun b => isReady (Function.update c.pc a (some (.ready (k values))) b)) <
      2 * (m.allScripts.length - c.trace.length) + m.parts.countP (fun b => isReady (c.pc b))
    rw [tr, List.length_append, List.length_singleton]
    omega

theorem complete_from (valid : m.Valid l s) {enc} (real : m.Real l enc) :
    ∀ n (c : Config P), m.Inv l s enc c → m.μ c = n → ∃ sched f, Run l c sched f ∧ Complete f := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro c inv hn
    by_cases done : ∀ a, c.pc a = none
    · exact ⟨[], c, .nil _, done, by simp [inv.pend]⟩
    · simp only [not_forall] at done
      -- The writer moves first; once it is done, the flag is set and no reader blocks.
      have pick : ∃ a cur, c.pc a = some cur ∧ (a = m.writer ∨ (m.writer, m.signalEv) ∈ c.trace) := by
        cases hw : c.pc m.writer with
        | some cur => exact ⟨m.writer, cur, hw, .inl rfl⟩
        | none =>
          obtain ⟨a, ha⟩ := done
          obtain ⟨cur, hc⟩ := Option.ne_none_iff_exists'.mp ha
          refine ⟨a, cur, hc, .inr ?_⟩
          obtain ⟨code, _, hat, eq⟩ := inv.cur m.writer
          rw [hw] at hat
          change code = [] at hat
          subst hat
          have : (m.writer, m.signalEv) ∈ c.trace.filter (fun y => decide (y.1 = m.writer)) := by
            rw [show c.trace.filter (fun y => decide (y.1 = m.writer)) = m.script m.writer by
              simpa [scriptTrace] using eq, writer_script]
            simp
          exact (List.mem_filter.mp this).1
      obtain ⟨a, cur, hc, why⟩ := pick
      rcases progress valid real inv hc with ⟨u, mv⟩ | ⟨ne, nsig, _⟩
      · have invU := inv_step valid real inv mv
        obtain ⟨sched, f, run, fin⟩ := ih _ (hn ▸ μ_step valid inv invU mv) u invU rfl
        exact ⟨_, f, .cons mv run, fin⟩
      · rcases why with rfl | sig
        · exact absurd rfl ne
        · exact absurd sig nsig

end Proof

/-- The codes touch no phase or rendezvous counter, so `launch_rosters` applies. -/
theorem body_barrierFree {m : MultimemStore} {a : Agent} {entry : List Instr}
    (hb : m.body a = some entry) : BarrierFreeCode entry := by
  rcases body_participant hb with rfl | ⟨hr, hw⟩
  · rw [writer_body] at hb
    cases hb
    simp [BarrierFreeCode, writerCode, broadcast, store, signal, touchesBarrier, barrierCounter]
  · rw [reader_body hr hw] at hb
    cases hb
    simp [BarrierFreeCode, readerCode, wait, touchesBarrier, barrierCounter]

/-- UNSIGNED. S6.6/#65. A multimem store reaches every reader's copy. The writer's
multimem store (one plain store per replica, W1) and its release write of the
flag, followed by each reader's acquire wait and copy of its own replica, form
a sound, race-free, fault-free launch with a completing schedule. On every
completed schedule each replica and each result holds `value` and the flag
holds 1. -/
theorem multimemStore_correct (m : MultimemStore) (l : Launch P) (s : DistState)
    (sound : SoundLaunch l) (valid : m.Valid l s) (program : Realizes l m.body) :
    Outcome l s (fun final => final =
      m.sequentialWrites.foldl (fun mem pv => l.cells.put mem pv.1 pv.2) s) := by
  obtain ⟨enc, start, real⟩ := program
  have reach : ∀ {sched f}, Run l (l.initial s) sched f → m.Inv l s enc f :=
    fun run => inv_run valid real (inv_initial valid start) run
  refine ⟨⟨⟨sound, fun _ _ run => (reach run).drf valid,
    fun _ _ run => (reach run).noFault valid real⟩, fun _ _ run done => (reach run).final_mem valid done.1⟩, ?_⟩
  obtain ⟨sched, f, run, done⟩ := complete_from valid real _ _ (inv_initial valid start) rfl
  exact ⟨sched, f, run, done, (reach run).drf valid⟩


#axiomsClean multimemStore_correct
#print_trust_assumptions multimemStore_correct

end MultimemStore

end VeriTile.Dist.Protocol
