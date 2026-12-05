import bench.dist.tutorials.T04.Proofs.Completed
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.T04.HostReadPoint
open VeriTile.Dist VeriTile.Triton SignalBeforeDelivery
open private cellAt packet parts flagSep position Position programEvents Values.tickets everyValues Values.copied from bench.dist.tutorials.T04.Proofs.Completed

open private code append from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
open private runBalance balanced from bench.dist.tutorials.T06.CounterRuns
open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-- One physical read in the host proxy. The destination is a private observation slot.
The input address is declared in the segment footprint and is copied to the observation. -/
def observation := addr 1 "host_observation" 0
def proxy := readerLane
def hostSegment (w : CellWrites) (p : Addr) : Segment :=
  ⟨proxy, fun s => some (w.put s observation (s.cell p)), fun _ => {p}, fun _ => {observation}⟩

def hostLaunch (w : CellWrites) (p : Addr) : Launch Nat :=
  {launch Bool.false w with
    program := fun _ => ⟨fun _ => hostSegment w p, fun _ _ => .finish⟩
    start := fun a => if a = proxy then some 0 else none}

/-- Preserve the actual communication history, live tickets and memory at the read point. -/
def attach (w : CellWrites) (p : Addr) (m : Machine) : Config Nat :=
  { m with pc := ((hostLaunch w p).initial m.mem).pc }

private theorem pc (w : CellWrites) (p : Addr) (m : Machine) :
    (attach w p m).pc proxy = some (.ready 0) := by simp [attach,Launch.initial,hostLaunch]

/-- A successful physical proxy read implies that the word was available and records its value. -/
theorem observed {w p m f}
    (one : step (hostLaunch w p) (attach w p m) (.agent proxy) f) :
    ¬ InFlight m.trace p ∧ f.mem.cell observation = m.mem.cell p := by
  cases one with
  | segment atPC code _ access success =>
    subst code
    have ok := access p (by simp [hostLaunch,hostSegment])
    simp only [hostLaunch,hostSegment,Option.some.injEq] at success
    subst success
    exact ⟨ok.2,w.read_same ..⟩
  | fire atPC _ _ => rw [pc] at atPC; cases atPC

/-- Signed S4 forbids a successful access to a just-initiated, still-undelivered word.
Consequently a legal read after issue forces a matching completion in the actual history. -/
theorem completion_before_read {w p m f t a}
    (source : (a, Event.initiate t) ∈ m.trace) (target : p ∈ t.dst)
    (one : step (hostLaunch w p) (attach w p m) (.agent proxy) f) :
    ∃ b, (b,Event.complete t) ∈ m.trace := by
  by_contra absence
  apply (observed one).1
  apply inFlight_of_initiate source _ target
  rintro ⟨b,e⟩ mem eq
  exact absence ⟨b,eq ▸ mem⟩

/-- For either program mode, any schedule prefix that issued this packet and any successful
proxy read of one of its two physical destinations returns its matching source value.
This uses the signed in-flight guard, even on the launch without issuer quiet. -/
theorem after_issue {d w init cs s f} (h : Bool) (i : Fin 2)
    (_reach : (launch d w).reach = .global)
    (run : Run (launch d w) ((launch d w).initial init) cs s)
    (sent : (writer,.initiate (packet d h)) ∈ s.trace)
    (one : step (hostLaunch w (cellAt d h Bool.true i))
      (attach w (cellAt d h Bool.true i) s.toMachine) (.agent proxy) f) :
    f.mem.cell observation = init.cell (cellAt d h Bool.false i) := by
  have dst : cellAt d h Bool.true i ∈ (packet d h).dst := by
    rw [(parts d h).2.1]
    fin_cases i <;> simp
  obtain ⟨b,ready⟩ := completion_before_read sent dst one
  exact (observed one).2.trans (Values.copied (everyValues run) h i b ready)

/-- In the fixed nonzero BF16 example EQ2 really fired, and the memory still contains seven.
The host proxy cannot read this value. The next actual delivery makes nine visible there. -/
theorem early_read_rejected (d : Bool) (w : CellWrites) :
    (launch d w).reach = .global ∧
    ∃ cs mid delivered, Run (launch d w) ((launch d w).initial fixture) cs mid ∧
      mid.history.getLast? = some (.issued reader poll) ∧
      mid.mem.cell (firstDst d) = bf16Cell 7 ∧
      (∀ f, ¬ step (hostLaunch w (firstDst d)) (attach w (firstDst d) mid.toMachine) (.agent proxy) f) ∧
      step (launch d w) mid (.delivery 5) delivered ∧ delivered.mem.cell (firstDst d) = bf16Cell 9 := by
  obtain ⟨cs,mid,delivered,run,eq,_,_,old,flight,delivery,new_⟩ := stale_seven_then_nine d w
  exact ⟨rfl,cs,mid,delivered,run,eq,old,fun _ hit => (observed hit).1 flight,delivery,new_⟩


/-- At the reachable early-return cut, attaching the honest reader yields a ready-cursor
fault under the signed definition. The NBI engine can subsequently deliver the value. -/
theorem early_proxy_fault (d : Bool) (w : CellWrites) :
    ∃ cs mid, Run (launch d w) ((launch d w).initial fixture) cs mid ∧
      mid.history.getLast? = some (.issued reader poll) ∧ mid.mem.cell (firstDst d) = bf16Cell 7 ∧
      Fault (hostLaunch w (firstDst d)) (attach w (firstDst d) mid.toMachine) := by
  obtain ⟨_,cs,mid,_,run,eq,old,impossible,_,_⟩ := early_read_rejected d w
  exact ⟨cs,mid,run,eq,old,Or.inl ⟨proxy,.ready 0,pc ..,fun ⟨f,step_⟩ => impossible f step_,trivial⟩⟩

private def SignalOrder (init : DistState) (s : Machine) : Prop :=
  (s.mem.cell flag = init.cell flag ∨ Occurrence.issued writer notify ∈ s.history) ∧
  (Occurrence.issued reader poll ∈ s.history → Occurrence.issued writer notify ∈ s.history)

private theorem signal_step {d w init cs ch s f}
    (fresh : (init.cell flag).readAs .nat ≠ some 2)
    (past : Run (launch d w) ((launch d w).initial init) cs s)
    (h : SignalOrder init s.toMachine) (one : step (launch d w) s ch f) :
    SignalOrder init f.toMachine := by
  have copy {mem : DistState} {o : Occurrence} {os : List Outstanding}
      (same : mem.cell flag = s.mem.cell flag)
      (np : o ≠ .issued reader poll) :
      SignalOrder init ⟨mem,s.history ++ [o],os⟩ := by
    constructor
    · rcases h.1 with eq|seen
      · exact Or.inl (same.trans eq)
      · exact Or.inr (by simp [seen])
    · intro hp
      have old : Occurrence.issued reader poll ∈ s.history := by simpa [Ne.symm np] using hp
      exact List.mem_append_left _ (h.2 old)
  cases one with
  | @segment a pc seg mem atPC op owner access success =>
    subst op
    have eq : s.mem = mem := Option.some.inj success
    exact copy (eq ▸ rfl) (by intro e; cases e)
  | @fire a x xs k m vs atPC own group =>
    have pos := position past a; rw [atPC] at pos
    obtain ⟨n,e,atCode,rfl,rfl,_,_⟩ := pos
    have member := List.mem_of_getElem? atCode
    have which : (a = writer ∧ (x = arrive ∨ x = atPhase 1 ∨ x = issue (dataPut d) ∨
        x = issue headerPut ∨ x = fence ∨ x = atPhase 2 ∨ x = notify)) ∨ (a = reader ∧ x = poll) := by
      by_cases wr : a = writer <;> by_cases rd : a = reader <;> cases d <;>
        simp [code,wr,rd,show reader ≠ writer by decide] at member ⊢ <;> tauto
    cases group with
    | cons _ _ _ fire rest =>
      cases rest
      rcases which with ⟨rfl,hx⟩ | ⟨rfl,rfl⟩
      · rcases hx with rfl|rfl|rfl|rfl|rfl|rfl|rfl
        any_goals cases fire; exact copy rfl (by intro e; cases e)
        exact ⟨Or.inr (by simp),fun _ => by simp⟩
      · cases fire with
        | wait _ _ _ _ _ old atFlag ok =>
          change old = 2 at ok
          have seen : Occurrence.issued writer notify ∈ s.history := h.1.resolve_left (by
            intro untouched; apply fresh
            change (s.mem.cell flag).readAs .nat = some old at atFlag
            rwa [untouched,ok] at atFlag)
          exact ⟨Or.inr (by simp [seen]),fun _ => by simp [seen]⟩
  | @deliver pre post o b old queue bind counter ordered dis acc free =>
    obtain ⟨k,tr,vals⟩ := Values.tickets (everyValues past) o (by simp [queue])
    rw [tr,(parts d k).2.2.1] at bind; cases bind
    apply copy _ (by intro e; cases e)
    simp only [deliverMemory,vals,Option.getD_none,tr,(parts d k).1,(parts d k).2.1,
      List.map_cons,List.map_nil,List.zip_cons_cons,List.zip_nil_left,List.foldl_cons,List.foldl_nil,bumpMem]
    change (w.put (w.put _ _ _) _ _).cell flag = _
    rw [w.read_other _ _ _ _ (Ne.symm (flagSep d k Bool.true 1)),
      w.read_other _ _ _ _ (Ne.symm (flagSep d k Bool.true 0))]

private theorem signal_order {d w init cs s}
    (fresh : (init.cell flag).readAs .nat ≠ some 2)
    (run : Run (launch d w) ((launch d w).initial init) cs s) : SignalOrder init s.toMachine := by
  have go {m f : Config Nat} {pre sched} (past : Run (launch d w) ((launch d w).initial init) pre m)
      (r : Run (launch d w) m sched f) (h : SignalOrder init m.toMachine) : SignalOrder init f.toMachine := by
    induction r generalizing pre with
    | nil => exact h
    | cons one _ ih =>
      exact ih (append past (.cons one (.nil _))) (signal_step fresh past h one)
  exact go (.nil _) run ⟨Or.inl rfl,fun h => by cases h⟩


private theorem all_before_notify (d : Bool) (n : Nat)
    (seen : notify ∈ (code d writer).take n) : (code d writer).take n = code d writer := by
  by_cases fin : (code d writer).length ≤ n
  · exact List.take_of_length_le fin
  · cases d <;> simp [code] at fin <;> interval_cases n <;>
      simp [code,notify,atPhase,arrive,issue,fence] at seen

private theorem issued_after_eq {d w init cs s}
    (fresh : (init.cell flag).readAs .nat ≠ some 2)
    (run : Run (launch d w) ((launch d w).initial init) cs s)
    (eq2 : Occurrence.issued reader poll ∈ s.history)
    (h : Bool) (active : h = Bool.true → d = Bool.true) :
    (writer,Event.initiate (packet d h)) ∈ s.trace := by
  have notify_ := (signal_order fresh run).2 eq2
  have inSeen : notify ∈ programEvents s.history writer :=
    List.mem_filterMap.mpr ⟨_,notify_,by simp⟩
  have pos := position run writer
  have all : programEvents s.history writer = code d writer := by
    cases ep : s.pc writer with
    | none => simpa [ep, Position] using pos
    | some cur =>
      cases cur with
      | ready n =>
        have ⟨_,take⟩ := (show Position _ _ (some (.ready n)) from ep ▸ pos)
        exact take.trans (all_before_notify d n (take ▸ inSeen))
      | waiting x xs k =>
        obtain ⟨n,e,_,_,_,_,take⟩ := (show Position _ _ (some (.waiting x xs k)) from ep ▸ pos)
        exact take.trans (all_before_notify d n (take ▸ inSeen))
  have issued : issue (packet d h) ∈ programEvents s.history writer := by
    rw [all]; cases h <;> cases d <;> simp_all [code,packet]
  obtain ⟨o,mem,id⟩ := List.mem_filterMap.mp issued
  apply List.mem_filterMap.mpr
  refine ⟨o,mem,?_⟩
  cases o with
  | issued a x =>
    by_cases owner : a = writer <;> simp [owner] at id
    cases id; rfl
  | _ => cases id

/-- With the required fresh signal, a genuine peer EQ2 excludes both an earlier epoch's SET
and execution before the selected writer has used its actual data (and dispatch header) put. -/
theorem after_peer_eq {d w init cs s f} (h : Bool) (i : Fin 2)
    (reach : (launch d w).reach = .global)
    (fresh : (init.cell flag).readAs .nat ≠ some 2)
    (active : h = Bool.true → d = Bool.true)
    (run : Run (launch d w) ((launch d w).initial init) cs s)
    (eq2 : Occurrence.issued reader poll ∈ s.history)
    (read_ : step (hostLaunch w (cellAt d h Bool.true i))
      (attach w (cellAt d h Bool.true i) s.toMachine) (.agent proxy) f) :
    f.mem.cell observation = init.cell (cellAt d h Bool.false i) :=
  after_issue h i reach run (issued_after_eq fresh run eq2 h active) read_


private theorem can_observe (w : CellWrites) (p : Addr) (m : Machine)
    (visible : AccessibleAt (hostLaunch w p).symm proxy p)
    (ready_ : ¬ InFlight m.trace p) (slot_ : ¬ InFlight m.trace observation) :
    ∃ f, step (hostLaunch w p) (attach w p m) (.agent proxy) f ∧
         f.mem.cell observation = m.mem.cell p := by
  have one := step.segment (l := hostLaunch w p) (s := attach w p m) (pc (w := w) p m)
    (seg := hostSegment w p) rfl rfl (by
      intro q visit
      rcases visit with v|v
      · have : q = p := v; subst q; exact ⟨visible,ready_⟩
      · have : q = observation := v; subst q; exact ⟨⟨trivial,Or.inl rfl⟩,slot_⟩) rfl
  exact ⟨_,one,(observed one).2⟩

private theorem empty_available {d w init cs s}
    (run : Run (launch d w) ((launch d w).initial init) cs s) (drained : s.pending = []) (p : Addr) :
    ¬ InFlight s.trace p := by
  rintro ⟨t,h,_⟩
  have balance := runBalance run t (by simp [balanced,Launch.initial,Machine.trace])
  change _ < _ - _ at h
  simp only [balanced,drained,List.countP_nil,Nat.add_zero] at balance
  omega

/-- On any reachable communication cut with a fresh-at-launch signal, the peer's actual EQ2
and an empty ticket queue suffice for a *successful* observing step on either BF16 word or
either active dispatch header. No terminal scheduling assumption is needed. -/
theorem observe_drained {d w init cs s} (h : Bool) (i : Fin 2)
    (reach : (launch d w).reach = .global)
    (fresh : (init.cell flag).readAs .nat ≠ some 2)
    (active : h = Bool.true → d = Bool.true)
    (run : Run (launch d w) ((launch d w).initial init) cs s)
    (eq2 : Occurrence.issued reader poll ∈ s.history) (drained : s.pending = []) :
    ∃ f, step (hostLaunch w (cellAt d h Bool.true i))
      (attach w (cellAt d h Bool.true i) s.toMachine) (.agent proxy) f ∧
      f.mem.cell observation = init.cell (cellAt d h Bool.false i) := by
  have visible : AccessibleAt (hostLaunch w (cellAt d h Bool.true i)).symm proxy (cellAt d h Bool.true i) := by
    cases h <;> exact ⟨trivial,Or.inl rfl⟩
  obtain ⟨f,read_,_⟩ := can_observe w _ s.toMachine visible (empty_available run drained _) (empty_available run drained _)
  exact ⟨f,read_,after_peer_eq h i reach fresh active run eq2 read_⟩

/-- A physical emitted access is subject to the same exclusion as the host segment. -/
theorem event_read_rejected {P} (l : Launch P) (a : Agent) (p : Addr) (m : Machine) (mode : Mode)
    (flight : InFlight m.trace p) (es : List Emission) (last : Machine) (values : List (Option MemCell)) :
    ¬ FireGroup l a m (⟨a,.access .load p mode,.noValue⟩ :: es) last values := by
  intro group
  cases group with
  | cons _ available _ _ _ => exact available .load p mode (by simp [Event.accesses]) flight

#axiomsClean early_proxy_fault
#axiomsClean observe_drained
#axiomsClean event_read_rejected
#axiomsClean after_peer_eq
#axiomsClean observed
#axiomsClean completion_before_read
#axiomsClean after_issue
#axiomsClean early_read_rejected
end VeriTile.Bench.T04.HostReadPoint
