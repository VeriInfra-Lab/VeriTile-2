import bench.dist.tutorials.T06.Proofs.FinalSchedule

namespace VeriTile.Bench.T06.FinalFour
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Bench.T05.BF16
open WorldBarrier

abbrev actor (r : Fin 4) : Agent := .cta ⟨r,[0]⟩
def node (r : Fin 4) : Fin 2 := ⟨r.val/2,by omega⟩
def slot (r : Fin 4) (k : Fin 2) : Addr := ⟨.global r,"p2p",k⟩
def output (r : Fin 4) : Addr := ⟨.global r,"output",0⟩
def reads (r : Fin 4) : Set Addr := {slot r 0,slot r 1}
def writes (r : Fin 4) : Set Addr := {output r}

private def wordFrom (tma : Bool) (r : Fin 4) (a b : MemCell) : Option Word := do
  let state ← FinalSchedule.executeAt tma (node r) (← readBF16 a) (← readBF16 b)
  (state.read "output" 0).read .bf16

/-- The real kernel's begin_idx is the destination's node_id. Its two BF16
operands are the physical slots 0 and 1 on that same destination. -/
def payload (tma : Bool) (r : Fin 4) (s : DistState) : Option Word :=
  wordFrom tma r (s.cell (slot r 0)) (s.cell (slot r 1))

def segment (tma : Bool) (r : Fin 4) : Segment where
  agent := actor r
  run s := (payload tma r s).map fun v => s.putCell (output r) (bf16Payload v)
  reads _ := reads r
  writes _ := writes r

open private paint from tests.lean.dist.Tutorial05K10 in
theorem footprint (tma : Bool) (r : Fin 4) : (segment tma r).FootprintSound := by
  let values (s : DistState) := (payload tma r s).map fun v => fun _ : Addr => bf16Payload v
  have equal : segment tma r = VeriTile.Tests.T05Pilot.tileAction ⟨r,[0]⟩ (reads r) (writes r) values := by
    unfold segment VeriTile.Tests.T05Pilot.tileAction
    congr 1
    funext s
    change (payload tma r s).map _ = (values s).map _
    cases h : payload tma r s with
    | none => simp [values,h]
    | some v =>
      simp only [values,h,Option.map_some]
      apply congrArg some
      cases s with
      | mk n cell ctx =>
        apply congrArg₂ (DistState.mk n) _ rfl
        funext p
        by_cases hp : p = output r <;> simp [writes,Function.update,hp]
  rw [equal]
  apply VeriTile.Tests.T05Pilot.tileAction_sound
  · intro p h; obtain rfl : p = output r := h; fin_cases r <;> decide
  · intro s t agree
    simp only [values,payload,agree _ (show slot r 0 ∈ reads r by simp [reads]),
      agree _ (show slot r 1 ∈ reads r by simp [reads])]

#axiomsClean footprint

def occurrence (r : Fin 4) : Occurrence := .segment (actor r) (reads r) (writes r)

private def rank? (a : Agent) : Option (Fin 4) :=
  if h : a.rankOf < 4 then
    let r : Fin 4 := ⟨a.rankOf,h⟩
    if a = actor r then some r else none
  else none

private theorem at_actor (r : Fin 4) : rank? (actor r) = some r := by
  simp [rank?,actor,Agent.rankOf]

private theorem of_rank {a : Agent} {r : Fin 4} (h : rank? a = some r) : a = actor r := by
  unfold rank? at h
  split at h
  next bound =>
    dsimp only at h
    split at h
    next eq => cases h; exact eq
    next => contradiction
  next => contradiction

def launch (tma : Bool) (w : CellWrites) : Launch Nat :=
  { WorldBarrier.launch Bool.true w with
    start := fun a => (rank? a).map (fun _ => 0)
    program := fun a => ⟨fun _ => match rank? a with
      | some r => segment tma r
      | none => ⟨a,some,fun _ => ∅,fun _ => ∅⟩,fun _ _ => .finish⟩ }

private def sourceCell (init : DistState) (r : Fin 4) (k : Fin 2) : MemCell :=
  if k = node r then init.cell (slot r k) else init.cell (srcOf (peer r))

def afterDelivery (tma : Bool) (r : Fin 4) (init : DistState) : Option Word :=
  wordFrom tma r (sourceCell init r 0) (sourceCell init r 1)

theorem completed_inputs {w : CellWrites} {init : DistState} {cs f}
    (run : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs f)
    (complete : Complete f) (r : Fin 4) (k : Fin 2) :
    f.mem.cell (slot r k) = sourceCell init r k := by
  obtain ⟨copied,frame⟩ := all_completed_values run complete
  by_cases h : k = node r
  · rw [sourceCell,if_pos h]
    apply frame
    intro q
    subst k
    fin_cases r <;> fin_cases q <;> decide
  · rw [sourceCell,if_neg h]
    have addr : slot r k = dstOf (peer r) := by
      fin_cases r <;> fin_cases k <;> first | rfl | exact (h rfl).elim
    rw [addr,copied]

private def store (v : Fin 4 → Word) (m : DistState) (r : Fin 4) : DistState :=
  m.putCell (output r) (bf16Payload (v r))

private theorem frame {v : Fin 4 → Word} {p : Addr} (m : DistState) (done : List (Fin 4))
    (apart : ∀ r ∈ done, p ≠ output r) : (done.foldl (store v) m).cell p = m.cell p := by
  induction done generalizing m with
  | nil => rfl
  | cons r rs ih =>
    rw [List.foldl_cons, ih (store v m r) (fun q h => apart q (by simp [h]))]
    exact DistState.cell_putCell_ne _ (apart r (by simp)) _

/-- Activate the four new CTAs while retaining the barrier's entire machine.
The stage parameter identifies the CTAs that have already issued their sole segment. -/
def stage (s : Config Nat) (v : Fin 4 → Word) (done : List (Fin 4)) : Config Nat :=
  {mem := done.foldl (store v) s.mem, history := s.history ++ done.map occurrence, pending := s.pending,
   pc := fun a => (rank? a).bind fun r => if r ∈ done then none else some (.ready 0)}

/-- The host initializes only the program counters of the four final CTAs.
Inputs and earlier history are carried into this launch unchanged. -/
def restart (s : Config Nat) : Config Nat :=
  {s with pc := fun a => (rank? a).map fun _ => .ready 0}

private theorem empty_stage (s : Config Nat) (v : Fin 4 → Word) : stage s v [] = restart s := by
  simp only [stage,restart,List.foldl_nil,List.map_nil,List.append_nil,List.not_mem_nil,ite_false]
  congr 1
  funext a
  cases rank? a <;> rfl

private theorem trace_same (s : Config Nat) (v : Fin 4 → Word) (done : List (Fin 4)) :
    (stage s v done).trace = s.trace := by
  simp only [Machine.trace,stage,List.filterMap_append]
  have : (done.map occurrence).filterMap Occurrence.event? = [] := by
    induction done with
    | nil => rfl
    | cons r rs ih => simp [occurrence,Occurrence.event?]
  simp [this]

/-- An encompassing host schedule can run this successor at any ready
destination rank once its actual input and output footprint is available. -/
theorem step_at {tma : Bool} {l : Launch Nat} {s : Config Nat} {pc : Nat} {v : Word}
    (r : Fin 4) (ready : s.pc (actor r) = some (.ready pc))
    (code : (l.program (actor r)).segment pc = segment tma r)
    (finish : (l.program (actor r)).next pc s.mem = .finish)
    (clear : ∀ p, p ∈ reads r ∪ writes r → ¬ InFlight s.trace p)
    (value : payload tma r s.mem = some v) :
    step l s (.agent (actor r)) { s with
      mem := s.mem.putCell (output r) (bf16Payload v)
      history := s.history ++ [occurrence r]
      pc := Function.update s.pc (actor r) none } := by
  have allowed (p : Addr) (h : p ∈ reads r ∪ writes r) : AccessibleAt l.symm (actor r) p := by
    rcases h with h | h
    · rcases h with rfl | h
      · exact ⟨by trivial, Or.inl rfl⟩
      · obtain rfl : p = slot r 1 := h; exact ⟨by trivial,Or.inl rfl⟩
    · obtain rfl : p = output r := h; exact ⟨by trivial,Or.inl rfl⟩
  have effect : (segment tma r).run s.mem = some (s.mem.putCell (output r) (bf16Payload v)) := by
    simp [segment,value]
  have stp := step.segment (l := l) ready code.symm rfl
    (fun p h => ⟨allowed p h,clear p h⟩) effect
  simpa only [finish,Next.cursor,segment,occurrence] using stp

#axiomsClean step_at

private theorem advance {tma : Bool} {w : CellWrites} {s : Config Nat} {v : Fin 4 → Word}
    (ready : ∀ r, payload tma r s.mem = some (v r))
    (done : List (Fin 4)) (r : Fin 4) (fresh : r ∉ done)
    (clear : ∀ p, p ∈ reads r ∪ writes r → ¬ InFlight s.trace p) :
    step (launch tma w) (stage s v done) (.agent (actor r)) (stage s v (done ++ [r])) := by
  let before := stage s v done
  have pc : before.pc (actor r) = some (.ready 0) := by simp [before,stage,at_actor,fresh]
  have code : ((launch tma w).program (actor r)).segment 0 = segment tma r := by simp [launch,at_actor]
  have cell (k : Fin 2) : before.mem.cell (slot r k) = s.mem.cell (slot r k) := by
    apply frame
    intro q _
    exact fun eq => (by decide : ("p2p" : RegionName) ≠ "output") (congrArg Addr.region eq)
  have raw : payload tma r before.mem = some (v r) := by simpa only [payload,cell] using ready r
  have stp := step_at r pc code (by rfl) (fun p h => by
    rw [show before.trace = s.trace from trace_same ..]; exact clear p h) raw
  convert stp using 1
  simp [stage,before,List.foldl_append,List.append_assoc,store]
  funext a
  by_cases eq : a = actor r
  · subst a; simp [at_actor,Function.update]
  · have ne : rank? a ≠ some r := fun h => eq (of_rank h)
    simp only [Function.update_of_ne eq]
    cases h : rank? a with
    | none => rfl
    | some q =>
      have qr : q ≠ r := fun e => ne (e ▸ h)
      simp [qr]

def allRanks : List (Fin 4) := [0,1,2,3]

private theorem seen_word (v : Fin 4 → Word) (m : DistState) (done : List (Fin 4)) :
    ∀ r ∈ done, (done.foldl (store v) m).cell (output r) = bf16Payload (v r) := by
  induction done generalizing m with
  | nil => simp
  | cons q qs ih =>
    intro r mem
    rw [List.foldl_cons]
    by_cases later : r ∈ qs
    · exact ih _ r later
    have eq : r = q := (List.mem_cons.mp mem).resolve_right later
    subst q
    rw [frame _ _]
    · exact DistState.cell_putCell ..
    · intro q h eq
      exact later ((Fin.ext (Space.global.inj (congrArg Addr.space eq))).symm ▸ h)

private theorem can_advance_list {tma : Bool} {w : CellWrites} {s : Config Nat} {v : Fin 4 → Word}
    (clear : ∀ p, ¬ InFlight s.trace p) (ready : ∀ r, payload tma r s.mem = some (v r))
    (done upcoming : List (Fin 4)) (unique : (done ++ upcoming).Nodup) :
    Run (launch tma w) (stage s v done) (upcoming.map (fun r => .agent (actor r)))
      (stage s v (done ++ upcoming)) := by
  induction upcoming generalizing done with
  | nil => simp; exact .nil _
  | cons r rs ih =>
    have fresh : r ∉ done := by
      intro h
      exact (List.nodup_append.mp unique).2.2 r h r (by simp) rfl
    have rest : (done ++ [r] ++ rs).Nodup := by simpa [List.append_assoc] using unique
    simpa only [List.map_cons,List.append_assoc,List.singleton_append] using
      Run.cons (advance (w := w) ready done r fresh (fun p _ => clear p)) (ih (done++[r]) rest)

/-- Each permutation of the four active PIDs is a complete distributed
schedule, with the corresponding occurrence order and identical physical
results at all four PEs. -/
theorem run_permutation {tma : Bool} {w : CellWrites} {s : Config Nat} {v : Fin 4 → Word}
    (clear : ∀ p, ¬ InFlight s.trace p) (drained : s.pending = [])
    (ready : ∀ r, payload tma r s.mem = some (v r))
    (order : List (Fin 4)) (perm : order.Perm allRanks) :
    ∃ f, Run (launch tma w) (restart s) (order.map (fun r => .agent (actor r))) f ∧
      Complete f ∧ f.history = s.history ++ order.map occurrence ∧
      (∀ r, readBF16 (f.mem.cell (output r)) = some (v r)) ∧
      (∀ p, (∀ r, p ≠ output r) → f.mem.cell p = s.mem.cell p) := by
  have every r : r ∈ order := perm.mem_iff.mpr (by fin_cases r <;> decide)
  have nodup : order.Nodup := perm.nodup_iff.mpr (by decide)
  refine ⟨stage s v order, ?_, ⟨?_,by simp [stage,drained]⟩, rfl, ?_, ?_⟩
  · rw [← empty_stage s v]
    simpa only [List.nil_append] using can_advance_list (w := w) clear ready [] order (by simpa)
  · intro a
    simp only [stage]
    cases rank? a with
    | none => rfl
    | some r => simp [every r]
  · intro r; exact (congrArg readBF16 (seen_word v s.mem order r (every r))).trans (read_written_word _)
  · intro p h; exact frame _ _ (fun r _ => h r)

#axiomsClean run_permutation

/-- All four PE final CTAs execute in the same S4 history and update distinct
destination cells; all physical inputs and masked neighbours remain unchanged. -/
theorem run_four {tma : Bool} {w : CellWrites} {s : Config Nat} {v : Fin 4 → Word}
    (clear : ∀ p, ¬ InFlight s.trace p) (drain : s.pending = [])
    (ready : ∀ r, payload tma r s.mem = some (v r)) :
    ∃ f, Run (launch tma w) (restart s) (allRanks.map (fun r => .agent (actor r))) f ∧
      Complete f ∧ f.history = s.history ++ allRanks.map occurrence ∧
      (∀ r, readBF16 (f.mem.cell (output r)) = some (v r)) ∧
      (∀ p, (∀ r, p ≠ output r) → f.mem.cell p = s.mem.cell p) := by
  exact run_permutation clear drain ready allRanks (.refl _)

/-- Raw output on each rank provided by the two physical slots selected by K12.
All four words are computed with the actual rank's K13/K14 source arguments. -/
def values? (tma : Bool) (init : DistState) : Option {v : Fin 4 → Word //
    ∀ r, afterDelivery tma r init = some (v r)} :=
  match h0 : afterDelivery tma 0 init with
  | none => none
  | some v0 => match h1 : afterDelivery tma 1 init with
    | none => none
    | some v1 => match h2 : afterDelivery tma 2 init with
      | none => none
      | some v2 => match h3 : afterDelivery tma 3 init with
        | none => none
        | some v3 => some ⟨![v0,v1,v2,v3],by
            intro r
            fin_cases r <;> first | exact h0 | exact h1 | exact h2 | exact h3⟩

/-- The actual four final CTAs preserve the four-rank barrier's history.
The postcondition names every physical destination and frames every other
cell. If any source lookup or quoted execution fails there is no certificate. -/
def handoff (tma : Bool) (w : CellWrites) (init : DistState) :
    Option {v : Fin 4 → Word //
      (∀ cs f, Run (WorldBarrier.launch Bool.true w)
        ((WorldBarrier.launch Bool.true w).initial init) cs f → Complete f →
        ∀ order : List (Fin 4), order.Perm allRanks →
        ∃ last, Run (launch tma w) (restart f) (order.map (fun r => .agent (actor r))) last ∧
          Complete last ∧ last.history = f.history ++ order.map occurrence ∧
          (∀ r, readBF16 (last.mem.cell (output r)) = some (v r)) ∧
          (∀ p, (∀ r, p ≠ output r) → last.mem.cell p = f.mem.cell p)) ∧
      ∃ cs f, Run (WorldBarrier.launch Bool.true w)
        ((WorldBarrier.launch Bool.true w).initial init) cs f ∧ Complete f ∧
        (∀ r : Fin 4, (f.history[53+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll)) ∧
        (∀ r : Fin 4, HB (WorldBarrier.launch Bool.true w) f.history
          (dstOf r) (2+3*r.val) (13+10*(peer r).val+2*r.val)) } := do
  let ⟨v,accepted⟩ ← values? tma init
  return ⟨v,by
    constructor
    · intro cs f run complete order perm
      have drained := FinalSchedule.phase_clear run complete
      refine run_permutation drained.2 drained.1 ?_ order perm
      intro r
      simpa only [payload,afterDelivery,completed_inputs run complete] using accepted r
    · obtain ⟨cs,f,run,complete,_,_,waits,edges⟩ := complete_world w init
      exact ⟨cs,f,run,complete,waits,edges⟩⟩

#axiomsClean handoff
#print_trust_assumptions run_four

#axiomsClean completed_inputs
#axiomsClean run_four
private theorem ready_det {l : Launch Nat} {s u v : Config Nat} {a : Agent} {k : Nat}
    (pc : s.pc a = some (.ready k)) (one : step l s (.agent a) u) (two : step l s (.agent a) v) : u = v := by
  cases one with
  | fire h _ _ => rw [pc] at h; cases h
  | @segment _ k1 seg1 m1 h1 code1 _ _ eff1 =>
    cases two with
    | fire h _ _ => rw [pc] at h; cases h
    | @segment _ k2 seg2 m2 h2 code2 _ _ eff2 =>
      obtain rfl : k1 = k2 := Cursor.ready.inj (Option.some.inj (h1.symm.trans h2))
      obtain rfl : seg1 = seg2 := code1.trans code2.symm
      obtain rfl : m1 = m2 := Option.some.inj (eff1.symm.trans eff2)
      rfl

/-- In this final-only launch, a fresh ready rank has just one possible step. -/
private theorem next_rank {tma : Bool} {w : CellWrites} {s : Config Nat} {v : Fin 4 → Word}
    (drained : s.pending = [])
    (ready : ∀ r, payload tma r s.mem = some (v r)) (done : List (Fin 4)) {c f}
    (st : step (launch tma w) (stage s v done) c f) :
    ∃ r, r ∉ done ∧ c = .agent (actor r) ∧ f = stage s v (done++[r]) := by
  cases st with
  | @fire a _ _ _ _ _ hp _ _ =>
    simp only [stage] at hp
    cases hr : rank? a with
    | none => simp [hr] at hp
    | some r => simp only [hr,Option.bind_some] at hp; split at hp <;> cases hp
  | deliver outstanding _ _ _ _ _ _ =>
    have bad := congrArg List.length outstanding
    simp [stage,drained] at bad
  | @segment a pc seg mem hp hs ho ha he =>
    cases hr : rank? a with
    | none => simp [stage,hr] at hp
    | some r =>
      obtain rfl := of_rank hr
      have fresh : r ∉ done := fun h => by simp [stage,hr,h] at hp
      have pceq : pc = 0 := by simpa [stage,hr,fresh] using hp.symm
      subst pc
      have es : seg = segment tma r := by simpa [launch,hr] using hs
      have localClear (p : Addr) (h : p ∈ reads r ∪ writes r) : ¬ InFlight s.trace p := by
        have ok := (ha p (by simpa [es,segment] using h)).2
        rwa [trace_same] at ok
      have canonical := advance (w := w) ready done r fresh localClear
      refine ⟨r,fresh,rfl,?_⟩
      exact ready_det hp (.segment hp hs ho ha he) canonical


private theorem reached_stage {tma : Bool} {w : CellWrites} {s : Config Nat} {v : Fin 4 → Word}
    (drained : s.pending = []) (ready : ∀ r, payload tma r s.mem = some (v r)) {start f cs}
    (run : Run (launch tma w) start cs f) (done : List (Fin 4)) (hs : start = stage s v done)
    (unique : done.Nodup) : ∃ rest, cs = rest.map (fun r => .agent (actor r)) ∧
      (done++rest).Nodup ∧ f = stage s v (done++rest) := by
  induction run generalizing done with
  | nil => exact ⟨[],rfl,by simpa,by simpa⟩
  | cons st next ih =>
    subst_vars
    obtain ⟨r,fresh,rfl,eq⟩ := next_rank drained ready done st
    have ext : (done++[r]).Nodup := by
      apply List.nodup_append.mpr
      refine ⟨unique,by simp,?_⟩
      intro a ha b hb
      obtain rfl : b = r := by simpa using hb
      exact fun same => fresh (same ▸ ha)
    obtain ⟨rs,schedule,nodup,final⟩ := ih _ eq ext
    exact ⟨r::rs,by simp [schedule],by simpa [List.append_assoc] using nodup,
      by simpa [List.append_assoc] using final⟩

/-- Every completed successor schedule is a permutation of the four PID-0
CTAs. Its physical history has exactly those occurrences, its four outputs
contain the actual source values, and all other cells retain their contents.
Only pending-queue emptiness and successful source values are required. -/
theorem all_completed {tma : Bool} {w : CellWrites} {s : Config Nat} {v : Fin 4 → Word}
    (drained : s.pending = []) (ready : ∀ r, payload tma r s.mem = some (v r)) {cs f}
    (run : Run (launch tma w) (restart s) cs f) (done : Complete f) :
    ∃ order : List (Fin 4), order.Perm allRanks ∧ cs = order.map (fun r => .agent (actor r)) ∧
      f.history = s.history ++ order.map occurrence ∧
      (∀ r, readBF16 (f.mem.cell (output r)) = some (v r)) ∧
      (∀ p, (∀ r, p ≠ output r) → f.mem.cell p = s.mem.cell p) := by
  obtain ⟨order,schedule,nodup,final⟩ := reached_stage drained ready run [] (empty_stage s v).symm (by simp)
  simp only [List.nil_append] at nodup final
  subst f
  have every (r : Fin 4) : r ∈ order := by
    by_contra h
    have finished := done.1 (actor r)
    simp [stage,at_actor,h] at finished
  have perm : order.Perm allRanks := (List.perm_ext_iff_of_nodup nodup (by decide)).2
    (fun r => ⟨fun _ => by fin_cases r <;> decide, fun _ => every r⟩)
  exact ⟨order,perm,schedule,rfl,fun r =>
    (congrArg readBF16 (seen_word v s.mem order r (every r))).trans (read_written_word _),
    fun p hp => frame _ _ (fun r _ => hp r)⟩

#axiomsClean all_completed
#print_trust_assumptions all_completed

end VeriTile.Bench.T06.FinalFour
