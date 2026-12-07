import bench.dist.tutorials.T04.Proofs.HostRow
import VeriTile.Staging.Dist.TritonDistProgram
import bench.dist.tutorials.T04.Proofs.QuietHost

namespace VeriTile.Bench.T04.HostRowQuiet
open VeriTile.Triton VeriTile.Dist
open SignalBeforeDelivery (writer)
open QuietHost (issuerQuiet quiets)
open private makeQuiets from bench.dist.tutorials.T04.Proofs.QuietHost
open private fireHistory from bench.dist.tutorials.T04.Proofs.Completed
open private deliverMemory from VeriTile.Dist.Exec
noncomputable section

local notation "combineMode" => Bool.true
local notation "forwardRoute" => Bool.false
local notation "send" => HostRow.packet combineMode forwardRoute
private def submit : Emission := ⟨writer,.initiate send,.noValue⟩
private abbrev first := issuerQuiet Bool.false 0
private def rest := (List.range 511).map fun i => issuerQuiet Bool.false (i+1)
local notation "roster" => quiets Bool.false

/-- The two projected operations of the first combine on PE0/PID1: its host-width
block NBI, then the b1 quiet group. All other source sites are outside this projection. -/
def launch (w : CellWrites) : Launch Nat :=
  {SignalBeforeDelivery.launch Bool.false w with
    start := fun a => if a = writer then some 0 else none
    program := fun a => ⟨fun _ => ⟨a,some,fun _ => ∅,fun _ => ∅⟩, fun pc _ =>
      match pc with
      | 0 => .emitGroup submit [] (fun _ => 1)
      | 1 => .emitGroup first rest (fun _ => 2)
      | _ => .finish⟩}

private def park (s : Config Nat) (x : Emission) (xs : List Emission) (n : Nat) : Config Nat :=
  {s with
    history := s.history ++ [.segment writer ∅ ∅]
    pc := Function.update s.pc writer (some (.waiting x xs (fun _ => n)))}
private def ticket : Outstanding := ⟨writer,send,1,none⟩
private def issued (w : CellWrites) (m : DistState) : Config Nat :=
  let s := park ((launch w).initial m) submit [] 1
  {s with
    history := s.history ++ [.issued writer submit]
    pending := [ticket]
    pc := Function.update s.pc writer (some (.ready 1))}
private def before (w : CellWrites) (m : DistState) := park (issued w m) first rest 2
private def delivered (w : CellWrites) (m : DistState) : Config Nat :=
  let s := before w m
  {s with
    history := s.history ++ [.delivered writer send 1]
    pending := []
    mem := deliverMemory w s.toMachine ticket ⟨.delivered writer,.add,1,.shmem .release⟩ 0}

private theorem toQuiet (w : CellWrites) (m : DistState) :
    Run (launch w) ((launch w).initial m) [.agent writer,.agent writer,.agent writer] (before w m) := by
  refine .cons (t := park ((launch w).initial m) submit [] 1) ?_ (.cons (t := issued w m) ?_ (.cons ?_ (.nil _)))
  · have h := step.segment (l := launch w) (s := (launch w).initial m) (a := writer) (pc := 0)
      (by simp [Launch.initial,launch]) rfl rfl (by simp [launch]) rfl
    simpa [park,launch,Next.cursor] using h
  · apply step.fire (l := launch w) (a := writer) (s := park ((launch w).initial m) submit [] 1) (h := submit) (t := []) (k := fun _ => 1) (values := [none])
      (by simp [park]) (by simp [submit,Agent.within,Agent.cta?,writer])
    apply FireGroup.cons
    · intro k p a h; simp [submit,HostRow.packet,Repaired.dataPut,Event.accesses] at h
    · intro k p a h; simp [submit,HostRow.packet,Repaired.dataPut,Event.accesses] at h
    · rintro (⟨_,bad,_⟩ | ⟨_,_,bad,_⟩) <;> exact List.not_mem_nil bad
    · exact .initiate _ _ (by simp [HostRow.packet,Repaired.dataPut])
    · exact .nil _
  · have h := step.segment (l := launch w) (s := issued w m) (a := writer) (pc := 1)
      (by simp [issued]) rfl rfl (by simp [launch]) rfl
    simpa [before,park,launch,Next.cursor] using h

private theorem deliver (w : CellWrites) (m : DistState) :
    step (launch w) (before w m) (.delivery 1) (delivered w m) := by
  apply step.deliver (l := launch w) (s := before w m) (pre:=[]) (post:=[]) (o:=ticket) (old:=0)
    (b:=⟨.delivered writer,.add,1,.shmem .release⟩) rfl rfl
  · intro _; rfl
  · simp
  · rintro p bad; cases bad
  · intro k p accessMode access
    simp [ticket,HostRow.packet,Repaired.dataPut,Event.accesses,Bump.accesses,List.mem_map] at access
    rcases access with ⟨i,_,_,rfl,_⟩ | ⟨i,_,_,rfl,_⟩ <;> exact ⟨trivial,Or.inr rfl⟩
  · simp

private theorem blocked (w : CellWrites) (m : DistState) : ¬ ∃ f, step (launch w) (before w m) (.agent writer) f := by
  rintro ⟨f,moved⟩
  have atPC : (before w m).pc writer = some (.waiting first rest (fun _ => 2)) := by simp [before,park]
  cases moved with
  | segment ready _ _ _ _ => simp [atPC] at ready
  | fire wait_ _ group =>
    rw [atPC] at wait_; cases wait_
    cases group with | cons _ _ _ event _ =>
      cases event with | wait _ _ _ _ _ old read enabled =>
        change some 0 = some old at read
        cases read
        exact Nat.not_succ_le_zero 0 enabled

set_option maxRecDepth 4096 in
/-- Both projected operations come from the b1 first-round host-width combine.
Every one of the 512 physical thread waits has the quoted caller, counter and threshold. -/
theorem quoted (i : Fin 512) :
    ((HostGeometry.visits combineMode forwardRoute).bind (·[2]?)).map (·.emission writer) = some submit ∧
    ∃ cut, (HostGeometry.visits combineMode forwardRoute >>= IssuerQuiet.lower (HostGeometry.sample combineMode forwardRoute)) = some cut ∧
      (roster).length = 512 ∧ roster[i.val]? = cut.threadWaits[i.val]? := by
  constructor
  · rw [HostGeometry.source_round]; rfl
  obtain ⟨cut,got,threads,_⟩ := HostGeometry.quiet_cut combineMode forwardRoute
  obtain ⟨len,ix⟩ := QuietHost.source_roster Bool.false i
  refine ⟨cut,got,len,?_⟩
  rw [threads]
  exact ix

private theorem quiet_memory {P} {l : Launch P} {m f vs xs}
    (group : FireGroup l writer m xs f vs)
    (members : ∀ x ∈ xs, ∃ tid, x = issuerQuiet Bool.false tid) : f.mem = m.mem := by
  induction group with
  | nil => rfl
  | @cons _ x _ _ _ xs _ _ _ _ _ event _ ih =>
    obtain ⟨_,rfl⟩ := members x List.mem_cons_self
    cases event
    exact ih (fun x hx => members x (by simp [hx]))

/-- For a signed delivery step of the matching first combine followed directly by
the 512-wait fire group, the entire row after those waits is the row
sampled at delivery. Other tickets may still be pending in the enclosing launch. -/
theorem after_delivery {P} {l : Launch P} {s t : Config P} {q vs} (id : Nat)
    (belongs : ∀ o ∈ s.pending, o.start = id → o.transfer = send ∧ o.values = none)
    (copy : step l s (.delivery id) t)
    (waits : FireGroup l writer t.toMachine roster q vs) :
    (∀ j : Fin 128, q.mem.cell (HostRow.dst combineMode forwardRoute j) =
      s.mem.cell (HostRow.src combineMode forwardRoute j)) ∧
    ∀ p, (∀ j : Fin 128, p ≠ HostRow.dst combineMode forwardRoute j) → q.mem.cell p = s.mem.cell p := by
  have same := quiet_memory waits (by
    intro x hx; rcases List.mem_cons.mp hx with rfl|xs
    · exact ⟨0,rfl⟩
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp xs; exact ⟨_,rfl⟩)
  rw [same]
  exact HostRow.delivery_values combineMode forwardRoute l id belongs copy

/-- The issuer parks while its 128 BF16 words are pending. No quiet step is then
enabled. Delivering that packet raises the same CTA's completion count to one, all
512 source quiets fire, and every column still contains the value sampled at delivery. -/
theorem row_quiets (w : CellWrites) (m : DistState) :
    ∃ s t f, Run (launch w) ((launch w).initial m) [.agent writer,.agent writer,.agent writer] s ∧
      s.pending.map Outstanding.transfer = [send] ∧ (¬ ∃ early, step (launch w) s (.agent writer) early) ∧
      step (launch w) s (.delivery 1) t ∧ t.count? (launch w).initialCount (.delivered writer) = some 1 ∧
      step (launch w) t (.agent writer) f ∧ f.history = t.history ++ (roster).map (.issued writer) ∧
      f.pending = [] ∧ (∀ j : Fin 128, f.mem.cell (HostRow.dst combineMode forwardRoute j) = m.cell (HostRow.src combineMode forwardRoute j)) ∧
      ∀ p, (∀ j : Fin 128, p ≠ HostRow.dst combineMode forwardRoute j) → f.mem.cell p = m.cell p := by
  let s := before w m
  let t := delivered w m
  have one : t.count? (launch w).initialCount (.delivered writer) = some 1 := rfl
  obtain ⟨q,vs,group,_,pending,_⟩ := makeQuiets (d := Bool.false) (l := launch w) (m := t.toMachine) roster (by
    intro x hx
    rcases List.mem_cons.mp hx with rfl|xs
    · exact ⟨0,rfl⟩
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp xs; exact ⟨_,rfl⟩) one
  have turn := step.fire (l := launch w) (s := t) (a := writer) (k := fun _ => 2)
    (by simp [t,delivered,before,park,rest]) (by
      intro x hx; rcases List.mem_cons.mp hx with rfl|xs
      · rfl
      · obtain ⟨i,_,rfl⟩ := List.mem_map.mp xs; rfl) group
  have belongs : ∀ o ∈ s.pending, o.start = 1 → o.transfer = send ∧ o.values = none := by
    intro o member _; change o ∈ [ticket] at member; simp only [List.mem_singleton] at member
    subst o; exact ⟨rfl,rfl⟩
  obtain ⟨cells,frame⟩ := after_delivery 1 belongs (deliver w m) group
  exact ⟨s,t,_,toQuiet w m,rfl,blocked w m,deliver w m,one,turn,fireHistory group,pending,cells,frame⟩

#axiomsClean after_delivery
#axiomsClean quoted
#axiomsClean row_quiets
#print_trust_assumptions row_quiets
end
end VeriTile.Bench.T04.HostRowQuiet
