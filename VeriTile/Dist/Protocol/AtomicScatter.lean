/- #2603 step 1. Atomic scatter-add: the multi-cell form of S6.5 (#64,
`AtomicAccumulation` in `VeriTile/Staging/Dist/ProtocolSpec.lean`). Each
member of a finite roster issues its listed exact-real atomic additions, each
to its own physical cell, in program order and in one fixed access mode. Every
complete S3 schedule ends at the memory of the canonical sequential order.
Main target: no staging import, so the update is restated here. UNSIGNED. -/
import VeriTile.Dist.Protocol.Core
import VeriTile.Meta.StatementAudit

namespace VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)

/-- The finite roster fixes the reference order. A member's increments are
(physical cell, exact-real payload) pairs in program order. -/
structure AtomicScatter where
  agents : List Agent
  unique : agents.Nodup
  mode : Mode
  increments : Agent → List (Addr × ℝ)

namespace AtomicScatter

/-- The real payload accessor of the upstream atomic-add trace model, as in
`AtomicAccumulation.add`; a non-real or undefined old cell reads as 0. -/
noncomputable def add (x : ℝ) (old : MemCell) : MemCell :=
  .real (old.realPayload + x)

/-- One atomic update instruction of the access mode of `q`. -/
noncomputable def instr (q : AtomicScatter) (u : Addr × ℝ) : Instr :=
  .emit (.access .update u.1 q.mode) (.update (add u.2))

noncomputable def instrs (q : AtomicScatter) (xs : List (Addr × ℝ)) : List Instr :=
  xs.map q.instr

/-- The generated per-agent body depends on the inputs alone, so returned old
values never determine later work. -/
noncomputable def body (q : AtomicScatter) (a : Agent) : Option (List Instr) :=
  if a ∈ q.agents then some (q.instrs (q.increments a)) else none

/-- One sequential update of a cell. -/
noncomputable def apply (σ : DistState) (u : Addr × ℝ) : DistState :=
  σ.putCell u.1 (add u.2 (σ.cell u.1))

/-- The independent reference: the roster in the declared order, each member's
increments in list order, starting from the actual initial memory. -/
noncomputable def final (q : AtomicScatter) (s : DistState) : DistState :=
  (q.agents.flatMap q.increments).foldl apply s

/-- Two sequential updates commute, at the same and at different cells. -/
theorem apply_comm (σ : DistState) (u v : Addr × ℝ) :
    apply (apply σ u) v = apply (apply σ v) u := by
  by_cases h : u.1 = v.1
  · obtain ⟨p, x⟩ := u
    obtain ⟨q, y⟩ := v
    simp only at h
    subst h
    simp [apply, add, DistState.putCell, add_right_comm]
  · simp only [apply, DistState.cell_putCell_ne _ h, DistState.cell_putCell_ne _ (Ne.symm h)]
    exact DistState.putCell_commute _ h _ _

instance : RightCommutative apply := ⟨apply_comm⟩

/-- The value of a cell after a list of sequential updates: the old cell if
no update targets it, else the real payload plus the sum of its increments. -/
theorem cell_foldl (L : List (Addr × ℝ)) (σ : DistState) (p : Addr) :
    (L.foldl apply σ).cell p =
      if p ∈ L.map Prod.fst then
        .real ((σ.cell p).realPayload + ((L.filter (·.1 = p)).map Prod.snd).sum)
      else σ.cell p := by
  induction L generalizing σ with
  | nil => simp
  | cons u L ih =>
    rw [List.foldl_cons, ih]
    by_cases hu : u.1 = p
    · subst hu
      have hc : (apply σ u).cell u.1 = .real ((σ.cell u.1).realPayload + u.2) := by
        simp [apply, add]
      rw [hc]
      by_cases hm : u.1 ∈ L.map Prod.fst
      · simp [hm, add_assoc]
      · have hz : L.filter (fun x => decide (x.1 = u.1)) = [] := by
          rw [List.filter_eq_nil_iff]
          intro x hx h
          exact hm (List.mem_map.mpr ⟨x, hx, by simpa using h⟩)
        simp [hm, hz]
    · have hne : p ≠ u.1 := fun h => hu h.symm
      have hc : (apply σ u).cell p = σ.cell p := by
        simp [apply, DistState.cell_putCell_ne _ hne]
      have hf : (u :: L).filter (fun x => decide (x.1 = p)) =
          L.filter (fun x => decide (x.1 = p)) := by
        simp [hu]
      rw [hc, hf]
      simp only [List.map_cons, List.mem_cons, hne, false_or]

/-- Any order of the same updates reaches the same memory. -/
theorem foldl_perm {L L' : List (Addr × ℝ)} (h : L.Perm L') (σ : DistState) :
    L.foldl apply σ = L'.foldl apply σ :=
  h.foldl_eq σ

/-- UNSIGNED (#2638). Extend the roster with a partial map of ordinary
destinations to their sole writer and exact-real result. A missing entry
selects the original atomic addition. -/
structure Mixed extends AtomicScatter where
  stores : Addr → Option (Agent × ℝ)

namespace Mixed

def Owned (q : Mixed) : Prop :=
  ∀ a ∈ q.agents, ∀ x ∈ q.increments a, ∀ b v,
    q.stores x.1 = some (b, v) → some (b, v) = some (a, x.2)

def kind (q : Mixed) (p : Addr) : AccessKind :=
  if (q.stores p).isSome then .store else .update

def modeAt (q : Mixed) (p : Addr) : Mode :=
  if (q.stores p).isSome then .plain else q.mode

noncomputable def payload (q : Mixed) (u : Addr × ℝ) : AccessValue :=
  match q.stores u.1 with
  | none => .update (add u.2)
  | some (_, v) => .store (.real v)

noncomputable def instr (q : Mixed) (u : Addr × ℝ) : Instr :=
  .emit (.access (q.kind u.1) u.1 (q.modeAt u.1)) (q.payload u)

noncomputable def instrs (q : Mixed) (xs : List (Addr × ℝ)) := xs.map q.instr

noncomputable def body (q : Mixed) (a : Agent) : Option (List Instr) :=
  if a ∈ q.agents then some (q.instrs (q.increments a)) else none

noncomputable def value (q : Mixed) (u : Addr × ℝ) (old : MemCell) : MemCell :=
  match q.stores u.1 with
  | none => add u.2 old
  | some (_, v) => .real v

noncomputable def apply (q : Mixed) (σ : DistState) (u : Addr × ℝ) : DistState :=
  σ.putCell u.1 (q.value u (σ.cell u.1))

noncomputable def final (q : Mixed) (s : DistState) : DistState :=
  (q.agents.flatMap q.increments).foldl q.apply s

instance (q : Mixed) : RightCommutative q.apply where
  right_comm σ u v := by
    by_cases h : u.1 = v.1
    · cases hs : q.stores v.1 with
      | none =>
        simpa [Mixed.apply, value, h, hs, AtomicScatter.apply] using apply_comm σ u v
      | some w => simp [apply, value, h, hs]
    · simp only [apply, DistState.cell_putCell_ne _ h, DistState.cell_putCell_ne _ (Ne.symm h)]
      exact DistState.putCell_commute _ h _ _

private theorem fire_effect {P : Type} {l : Launch P} {s : Machine} {a : Agent}
    {m ps v} (q : Mixed) (x : Addr × ℝ)
    (h : Fire l s ⟨a, .access (q.kind x.1) x.1 (q.modeAt x.1), q.payload x⟩ m ps v) :
    m = l.cells.put s.mem x.1 (q.value x (s.mem.cell x.1)) ∧ ps = s.pending := by
  cases hs : q.stores x.1 <;> simp [kind, modeAt, payload, value, hs] at h ⊢ <;>
    cases h <;> exact ⟨rfl, rfl⟩

private theorem can_fire {P : Type} (q : Mixed) (x : Addr × ℝ) (l : Launch P)
    (s : Machine) (a : Agent) :
    ∃ v, Fire l s ⟨a, .access (q.kind x.1) x.1 (q.modeAt x.1), q.payload x⟩
      (l.cells.put s.mem x.1 (q.value x (s.mem.cell x.1))) s.pending v := by
  cases hs : q.stores x.1 <;> simp [kind, modeAt, payload, value, hs]
  · exact ⟨_, .update ..⟩
  · exact ⟨_, .store ..⟩

/-! The invariant over every reachable configuration records each member's
remaining increments, the memory as the sequential application of the updates
already issued, and the history as idle segments and updates in the mode. -/

private theorem body_of_mem (q : Mixed) {a : Agent} (h : a ∈ q.agents) :
    q.body a = some (q.instrs (q.increments a)) := by
  simp [body, h]

private theorem body_of_not_mem (q : Mixed) {a : Agent} (h : a ∉ q.agents) :
    q.body a = none := by
  simp [body, h]

private def readyBit {P : Type} : Option (Cursor P) → Nat
  | some (.ready _) => 1
  | _ => 0

private def Shape {P : Type} (q : Mixed) (enc : Agent → List Instr → P)
    (cur : Option (Cursor P)) (xs : List (Addr × ℝ)) (a : Agent) : Prop :=
  (cur = none ∧ xs = []) ∨ cur = some (.ready (enc a (q.instrs xs))) ∨
    ∃ x r, xs = x :: r ∧ cur = some (.waiting
      ⟨a, .access (q.kind x.1) x.1 (q.modeAt x.1), q.payload x⟩ []
      fun _ => enc a (q.instrs r))

private structure Inv {P : Type} (q : Mixed) (s : DistState)
    (enc : Agent → List Instr → P) (c : Config P) (rem : Agent → List (Addr × ℝ)) : Prop where
  pending : c.pending = []
  history : ∀ x ∈ c.history, (∃ a, x = .segment a ∅ ∅) ∨
    ∃ a e u, x = .issued a e ∧ e.actor = a ∧ a ∈ q.agents ∧ u ∈ q.increments a ∧
      e.event = .access (q.kind u.1) u.1 (q.modeAt u.1)
  outside : ∀ a, a ∉ q.agents → c.pc a = none
  suffix : ∀ a ∈ q.agents, Suffix (q.instrs (q.increments a)) (q.instrs (rem a))
  tail : ∀ a ∈ q.agents, rem a <:+ q.increments a
  cursor : ∀ a ∈ q.agents, Shape q enc (c.pc a) (rem a) a
  mem : ∃ done : List (Addr × ℝ), c.mem = done.foldl q.apply s ∧
    (done ++ q.agents.flatMap rem).Perm (q.agents.flatMap q.increments)

private def weight {P : Type} (q : Mixed) (c : Config P) (rem : Agent → List (Addr × ℝ)) :
    Nat :=
  (q.agents.map fun a => 2 * (rem a).length + readyBit (c.pc a)).sum

private theorem sum_update {L : List Agent} (nd : L.Nodup)
    {a : Agent} (ha : a ∈ L) (f g : Agent → Nat) (off : ∀ b, b ≠ a → f b = g b) :
    (L.map f).sum + g a = (L.map g).sum + f a := by
  induction L with
  | nil => cases ha
  | cons b L ih =>
    rw [List.nodup_cons] at nd
    simp only [List.map_cons, List.sum_cons]
    by_cases hb : b = a
    · subst hb
      rw [List.map_congr_left (fun c hc => off c (fun h => nd.1 (h ▸ hc)))]
      omega
    · rw [off b hb]
      have := ih nd.2 ((List.mem_cons.mp ha).resolve_left (fun h => hb h.symm))
      omega

/-- Replacing one member's list permutes the concatenation accordingly. -/
private theorem flatMap_update_perm {α : Type} {L : List Agent} (nd : L.Nodup) {a : Agent}
    (ha : a ∈ L) (f : Agent → List α) (xs : List α) :
    (L.flatMap f ++ xs).Perm (L.flatMap (Function.update f a xs) ++ f a) := by
  induction L with
  | nil => cases ha
  | cons b L ih =>
    rw [List.nodup_cons] at nd
    simp only [List.flatMap_cons, List.append_assoc]
    by_cases hb : b = a
    · subst hb
      have same : L.flatMap (Function.update f b xs) = L.flatMap f :=
        List.flatMap_congr (fun c hc => Function.update_of_ne (by rintro rfl; exact nd.1 hc) _ _)
      rw [same, Function.update_self]
      have h1 : (f b ++ (L.flatMap f ++ xs)).Perm ((L.flatMap f ++ xs) ++ f b) :=
        List.perm_append_comm
      have h2 : ((L.flatMap f ++ xs) ++ f b).Perm ((xs ++ L.flatMap f) ++ f b) :=
        List.perm_append_comm.append_right _
      exact (h1.trans h2).trans (List.Perm.of_eq (List.append_assoc _ _ _))
    · rw [Function.update_of_ne hb]
      exact (ih nd.2 ((List.mem_cons.mp ha).resolve_left (fun h => hb h.symm))).append_left _

section
variable {P : Type} {q : Mixed} {s : DistState} {enc : Agent → List Instr → P}

private theorem Inv.free {c : Config P} {rem : Agent → List (Addr × ℝ)}
    (inv : Inv q s enc c rem) (p : Addr) : ¬ InFlight c.trace p := by
  rintro ⟨t, pos, _⟩
  have hz : c.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨o, ho, ev⟩ := List.mem_filterMap.mp hx
    rcases inv.history o ho with ⟨a, rfl⟩ | ⟨a, e, p, rfl, _, _, _, he⟩
    · simp [Occurrence.event?] at ev
    · simp only [Occurrence.event?, Option.some.injEq] at ev
      subst ev
      simp [he]
  simp [Transfer.pending, hz] at pos

private theorem Inv.update {c t : Config P} {rem : Agent → List (Addr × ℝ)}
    (inv : Inv q s enc c rem) {a : Agent} {cur : Option (Cursor P)} {xs : List (Addr × ℝ)}
    {o : Occurrence} (pending : t.pending = []) (history : t.history = c.history ++ [o])
    (fresh : (∃ b, o = .segment b ∅ ∅) ∨
      ∃ b e u, o = .issued b e ∧ e.actor = b ∧ b ∈ q.agents ∧ u ∈ q.increments b ∧
      e.event = .access (q.kind u.1) u.1 (q.modeAt u.1))
    (pc : t.pc = Function.update c.pc a cur)
    (suffix : Suffix (q.instrs (q.increments a)) (q.instrs xs))
    (tail : xs <:+ q.increments a) (shape : Shape q enc cur xs a)
    (mem : ∃ done : List (Addr × ℝ), t.mem = done.foldl q.apply s ∧
      (done ++ q.agents.flatMap (Function.update rem a xs)).Perm (q.agents.flatMap q.increments))
    (ha : a ∈ q.agents) :
    Inv q s enc t (Function.update rem a xs) where
  pending := pending
  history := by
    intro y hy
    rw [history] at hy
    rcases List.mem_append.mp hy with old | new
    · exact inv.history y old
    · rw [List.mem_singleton.mp new]; exact fresh
  outside := by
    intro b hb
    rw [pc, Function.update_of_ne (by rintro rfl; exact hb ha)]
    exact inv.outside b hb
  suffix := by
    intro b hb
    by_cases e : b = a
    · subst e; simpa using suffix
    · simpa [Function.update_of_ne e] using inv.suffix b hb
  tail := by
    intro b hb
    by_cases e : b = a
    · subst e; simpa using tail
    · simpa [Function.update_of_ne e] using inv.tail b hb
  cursor := by
    intro b hb
    by_cases e : b = a
    · subst e; simpa [pc] using shape
    · simpa [pc, Function.update_of_ne e] using inv.cursor b hb
  mem := mem

private theorem weight_update {c t : Config P} {rem : Agent → List (Addr × ℝ)} {a : Agent}
    (ha : a ∈ q.agents) {cur : Option (Cursor P)} {xs : List (Addr × ℝ)}
    (pc : t.pc = Function.update c.pc a cur)
    (drop : 2 * xs.length + readyBit cur + 1 = 2 * (rem a).length + readyBit (c.pc a)) :
    q.weight t (Function.update rem a xs) + 1 = q.weight c rem := by
  have key := sum_update q.unique ha (fun b => 2 * (rem b).length + readyBit (c.pc b))
    (fun b => 2 * (Function.update rem a xs b).length + readyBit (t.pc b)) (by
      intro b hb
      simp [pc, Function.update_of_ne hb])
  simp only [pc, Function.update_self] at key drop
  unfold weight
  rw [pc]
  omega

variable {l : Launch P}

private theorem Inv.step
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (writes : l.cells.put = DistState.putCell)
    {c t : Config P} {rem : Agent → List (Addr × ℝ)} {ch : Choice}
    (inv : Inv q s enc c rem) (move : VeriTile.Dist.step l c ch t) :
    ∃ rem', Inv q s enc t rem' ∧ q.weight t rem' + 1 = q.weight c rem := by
  cases move with
  | @segment a pc seg mem atPC hcode owner access success =>
    by_cases ha : a ∈ q.agents
    swap
    · simp [inv.outside a ha] at atPC
    obtain ⟨hseg, hnext⟩ := prog a ha _ (inv.suffix a ha)
    rcases inv.cursor a ha with ⟨hn, _⟩ | hr | ⟨x, r, _, hw⟩
    · simp [hn] at atPC
    swap
    · simp [hw] at atPC
    rw [hr] at atPC
    cases atPC
    rw [hseg] at hcode
    subst hcode
    obtain rfl : c.mem = mem := Option.some.inj success
    rw [hnext]
    refine ⟨Function.update rem a (rem a), ?_, ?_⟩
    · refine inv.update inv.pending rfl (.inl ⟨a, rfl⟩) rfl (inv.suffix a ha) (inv.tail a ha) ?_
        (by simpa using inv.mem) ha
      cases h : rem a with
      | nil => exact .inl ⟨by simp [instrs, nextAction, Next.cursor], rfl⟩
      | cons x r => exact .inr (.inr ⟨x, r, rfl, by simp [instrs, instr, nextAction, Next.cursor]⟩)
    · refine weight_update ha rfl ?_
      rw [hr]
      cases h : rem a <;> simp [instrs, instr, nextAction, Next.cursor, readyBit]
  | @fire a h es k final values atPC owned events =>
    by_cases ha : a ∈ q.agents
    swap
    · simp [inv.outside a ha] at atPC
    rcases inv.cursor a ha with ⟨hn, _⟩ | hr | ⟨x, r, hx, hw⟩
    · simp [hn] at atPC
    · simp [hr] at atPC
    rw [hw] at atPC
    cases atPC
    cases events with
    | cons acc free ordered fire rest =>
      cases rest
      obtain ⟨hmemory, hpending⟩ := fire_effect q x fire
      have member : x ∈ q.increments a := (inv.tail a ha).subset (by simp [hx])
      obtain ⟨done, hm, hp⟩ := inv.mem
      refine ⟨Function.update rem a r, ?_, ?_⟩
      · refine inv.update (hpending.trans inv.pending) rfl (.inr ⟨a, _, x, rfl, rfl, ha, member, rfl⟩) rfl ?_ ?_
          (.inr (.inl rfl)) ⟨done ++ [x], ?_, ?_⟩ ha
        · have suf := inv.suffix a ha
          rw [hx] at suf
          exact .emit suf
        · have tl := inv.tail a ha
          rw [hx] at tl
          exact (List.suffix_cons x r).trans tl
        · rw [List.foldl_append, ← hm]
          exact hmemory.trans (by rw [writes]; rfl)
        · have key := flatMap_update_perm q.unique ha rem r
          rw [hx, show q.agents.flatMap (Function.update rem a r) ++ x :: r =
            (q.agents.flatMap (Function.update rem a r) ++ [x]) ++ r by simp] at key
          have key' := (List.perm_append_right_iff r).mp key
          refine List.Perm.trans ?_ hp
          rw [List.append_assoc]
          refine List.Perm.append_left done ?_
          exact (List.perm_append_comm.trans key'.symm)
      · refine weight_update ha rfl ?_
        rw [hw, hx]
        simp [readyBit]
        omega
  | deliver outstanding => simp [inv.pending] at outstanding

private theorem Inv.run
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (writes : l.cells.put = DistState.putCell)
    {c f : Config P} {sched : Schedule} (run : Run l c sched f) {rem : Agent → List (Addr × ℝ)}
    (inv : Inv q s enc c rem) : ∃ rem', Inv q s enc f rem' := by
  induction run generalizing rem with
  | nil => exact ⟨rem, inv⟩
  | cons first _ ih =>
    obtain ⟨rem', inv', _⟩ := inv.step prog writes first
    exact ih inv'

private theorem Inv.progress
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (access : ∀ a ∈ q.agents, ∀ u ∈ q.increments a, AccessibleAt l.symm a u.1)
    {c : Config P} {rem : Agent → List (Addr × ℝ)} (inv : Inv q s enc c rem)
    {a : Agent} {cur : Cursor P} (at_ : c.pc a = some cur) :
    ∃ t, VeriTile.Dist.step l c (.agent a) t := by
  by_cases ha : a ∈ q.agents
  swap
  · simp [inv.outside a ha] at at_
  obtain ⟨hseg, -⟩ := prog a ha _ (inv.suffix a ha)
  rcases inv.cursor a ha with ⟨hn, _⟩ | hr | ⟨x, r, hx, hw⟩
  · simp [hn] at at_
  · exact ⟨_, .segment (seg := idleSegment a) hr hseg.symm rfl (by simp [idleSegment]) rfl⟩
  · have mem : x ∈ q.increments a := (inv.tail a ha).subset (by simp [hx])
    obtain ⟨v, hfire⟩ := can_fire q x l c.toMachine a
    refine ⟨_, .fire (t := []) hw (by simp [withinSelf])
      (.cons ?_ (fun _ p _ _ => inv.free p) ?_ hfire (.nil _))⟩
    · intro k p m hm
      simp [Event.accesses] at hm
      rw [hm.2.1]
      exact access a ha x mem
    · simp [PendingFence, inv.pending]

private theorem Inv.finish
    (prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code)
    (access : ∀ a ∈ q.agents, ∀ u ∈ q.increments a, AccessibleAt l.symm a u.1)
    (writes : l.cells.put = DistState.putCell) :
    ∀ n (c : Config P) rem, q.weight c rem = n → Inv q s enc c rem →
      ∃ sched g, Run l c sched g ∧ Complete g := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro c rem hw inv
    by_cases done : ∀ a, c.pc a = none
    · exact ⟨[], c, .nil _, done, by simp [inv.pending]⟩
    simp only [not_forall] at done
    obtain ⟨a, ha⟩ := done
    obtain ⟨cur, hcur⟩ := Option.ne_none_iff_exists'.mp ha
    obtain ⟨t, move⟩ := inv.progress prog access hcur
    obtain ⟨rem', inv', dec⟩ := inv.step prog writes move
    obtain ⟨sched, g, run, complete⟩ := ih _ (by omega) t rem' rfl inv'
    exact ⟨_, g, .cons move run, complete⟩

end

/-- UNSIGNED (#2638). Add single-owner ordinary stores to the atomic scatter.
Each address has one fixed kind across the launch. An owned address must
receive its owner's specified payload on every visit. -/
theorem mixedScatter_correct {P : Type} (q : Mixed) (l : Launch P) (s : DistState)
    (sound : SoundLaunch l) (owned : q.Owned)
    (atomic : ∀ a ∈ q.agents, ∀ b ∈ q.agents, Mode.AtomicFor a b q.mode q.mode)
    (access : ∀ a ∈ q.agents, ∀ u ∈ q.increments a, AccessibleAt l.symm a u.1)
    (writes : l.cells.put = DistState.putCell) (programs : Realizes l q.body) :
    Outcome l s (fun final => final = q.final s) := by
  obtain ⟨enc, hstart, hprog⟩ := programs
  have prog : ∀ a ∈ q.agents, ∀ code, Suffix (q.instrs (q.increments a)) code →
      (l.program a).segment (enc a code) = idleSegment a ∧
        ∀ σ, (l.program a).next (enc a code) σ = nextAction a (enc a) code :=
    fun a ha => hprog a _ (q.body_of_mem ha)
  have init : Inv q s enc (l.initial s) q.increments := by
    refine ⟨rfl, by simp [Launch.initial], ?_, fun _ _ => .start, fun _ _ => List.suffix_refl _,
      ?_, ⟨[], rfl, by simp⟩⟩
    · intro a ha
      simp [Launch.initial, hstart, q.body_of_not_mem ha]
    · intro a ha
      exact .inr (.inl (by simp [Launch.initial, hstart, q.body_of_mem ha]))
  have reach : ∀ sched f, Run l (l.initial s) sched f → ∃ rem, Inv q s enc f rem :=
    fun _ _ run => Inv.run prog writes run init
  have drf : DRF l s := by
    intro sched f run
    obtain ⟨rem, inv⟩ := reach sched f run
    rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, _, apart, unordered⟩
    have upd {o : Occurrence} (mem : o ∈ f.history) {k m} (acc : o.access p k m) :
        m = q.modeAt p ∧ o.owner ∈ q.agents ∧ o.program? = some o.owner ∧
          ∀ a v, q.stores p = some (a, v) → o.owner = a := by
      rcases inv.history o mem with ⟨b, rfl⟩ | ⟨b, e, u, rfl, hact, ha, hu, he⟩
      · cases k <;> cases m <;> simp [Occurrence.access] at acc
      · simp [Occurrence.access, he, Event.accesses] at acc
        rw [acc.2.1]
        refine ⟨acc.2.2, by simpa [Occurrence.owner, hact], by simp [Occurrence.program?, Occurrence.owner, hact], ?_⟩
        intro a v hv
        exact hact.trans (congrArg Prod.fst (Option.some.inj ((owned b ha u hu a v hv).symm)))
    obtain ⟨mx, ox, px, sx⟩ := upd (List.mem_of_getElem? hx) ax
    obtain ⟨my, oy, py, sy⟩ := upd (List.mem_of_getElem? hy) ay
    rw [mx, my] at apart
    cases h : q.stores p with
    | none => exact apart (by simpa [modeAt, h] using atomic _ ox _ oy)
    | some z =>
      obtain ⟨a, v⟩ := z
      exact unordered (.single ⟨x, y, hx, hy, lt, .inl ⟨a,
        px.trans (congrArg some (sx a v h)), py.trans (congrArg some (sy a v h))⟩⟩)
  refine ⟨⟨⟨sound, drf, ?_⟩, ?_⟩, ?_⟩
  · intro sched f run fault
    obtain ⟨rem, inv⟩ := reach sched f run
    rcases fault with ⟨a, cur, hcur, stuck, _⟩ | ⟨o, ho, _⟩
    · exact stuck (inv.progress prog access hcur)
    · simp [inv.pending] at ho
  · intro sched f run done
    obtain ⟨rem, inv⟩ := reach sched f run
    have empty : ∀ a ∈ q.agents, rem a = [] := by
      intro a ha
      rcases inv.cursor a ha with ⟨_, h⟩ | hr | ⟨_, _, _, hw⟩
      · exact h
      · simp [done.1 a] at hr
      · simp [done.1 a] at hw
    obtain ⟨doneL, hm, hp⟩ := inv.mem
    have nil : q.agents.flatMap rem = [] := by
      simp only [List.flatMap_eq_nil_iff]
      exact empty
    rw [nil, List.append_nil] at hp
    show f.mem = _
    rw [hm, final]
    exact hp.foldl_eq s
  · obtain ⟨sched, g, run, complete⟩ := Inv.finish prog access writes _ _ _ rfl init
    exact ⟨sched, g, run, complete, drf _ _ run⟩

#axiomsClean mixedScatter_correct

end Mixed

/-- UNSIGNED. #2603 step 1, the multi-cell form of S6.5. The launch is sound,
race free and fault free on every prefix, some schedule completes, and every
complete schedule leaves exactly the memory of the canonical sequential order
(`final`): local contexts, geometry and every untargeted cell are unchanged. The
access mode must be atomic for every pair of members (`atomic`). -/
theorem atomicScatter_correct {P : Type} (q : AtomicScatter) (l : Launch P) (s : DistState)
    (sound : SoundLaunch l)
    (atomic : ∀ a ∈ q.agents, ∀ b ∈ q.agents, Mode.AtomicFor a b q.mode q.mode)
    (access : ∀ a ∈ q.agents, ∀ u ∈ q.increments a, AccessibleAt l.symm a u.1)
    (writes : l.cells.put = DistState.putCell) (programs : Realizes l q.body) :
    Outcome l s (fun final => final = q.final s) := by
  exact Mixed.mixedScatter_correct ⟨q, fun _ => none⟩ l s sound
    (by intro a ha x hx b v h; cases h) atomic access writes programs

#axiomsClean atomicScatter_correct

end AtomicScatter

end VeriTile.Dist.Protocol
