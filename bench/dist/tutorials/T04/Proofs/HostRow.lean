import bench.dist.tutorials.T04.Proofs.HostGeometry
import bench.dist.tutorials.T04.Proofs.Delivered

namespace VeriTile.Bench.T04.HostRow
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private writes_hit writes_frame zipKeys from bench.dist.tutorials.T04.Proofs.Delivered
noncomputable section
set_option maxRecDepth 100000
set_option maxHeartbeats 5500000
open private first_cut staged body from bench.dist.tutorials.T04.Proofs.HostGeometry

/-- The source and destination of one BF16 column in the first 128-wide
dispatch or combine call, for either reciprocal non-self CTA. -/
def src (c r : Bool) (i : Nat) : Addr :=
  let x := HostGeometry.sample c r
  ⟨.global (Repaired.rank x),"src",Repaired.srcBase x + i⟩
def dst (c r : Bool) (i : Nat) : Addr :=
  let x := HostGeometry.sample c r
  ⟨.global (Repaired.peer x),"dst",Repaired.dstBase x + i⟩

def actor (c r : Bool) := Agent.cta (Repaired.cta (HostGeometry.sample c r))
def packet (c r : Bool) := Repaired.dataPut (HostGeometry.sample c r)
/-- Memory of a selected source word after the actual first-round K6 prefix. -/
def stagedCell (c r : Bool) (off : Nat) : Option MemCell := do
  let cut ← (HostGeometry.program c).withoutQuiet.start.prepare (Repaired.args (HostGeometry.sample c r)) (HostGeometry.entry c r)
  return cut.evaluated.state.mem "src" off

/-- Check the first, second, and last BF16 cells of the host-aligned copy.
The untouched cell immediately after the source row still contains seven. -/
theorem source_words (c r : Bool) :
    let x := HostGeometry.sample c r
    let atColumn (i : Nat) := stagedCell c r (Repaired.srcBase x + i) =
      some ((Repaired.init x).mem "send" (Repaired.peer x * 128 + i))
    atColumn 0 ∧ atColumn 1 ∧ atColumn 127 ∧
      stagedCell c r (Repaired.srcBase x + 128) = some (.of .bf16 (some (7 : ℝ))) := by
  dsimp only
  unfold stagedCell
  have first := first_cut c r (staged c r) (Option.some_get _).symm
  unfold body at first
  rw [first]
  cases c <;> cases r <;> exact ⟨by rfl',by rfl',by rfl',by rfl'⟩

private def issue (c r : Bool) : Emission := ⟨actor c r,.initiate (packet c r),.noValue⟩

theorem source_packet (c r : Bool) :
    ((HostGeometry.visits c r).bind (·[2]?)).map SiteEvent.event = some (.initiate (packet c r)) := by
  rw [HostGeometry.source_round]
  cases c <;> cases r <;> rfl

def phase (c r : Bool) (w : CellWrites) : Launch Bool :=
  { SignalBeforeDelivery.launch Bool.true w with
    program := fun a => ⟨fun _ => ⟨a,some,fun _ => ∅,fun _ => ∅⟩,
      fun done_ _ => if done_ then .finish else .emitGroup (issue c r) [] (fun _ => Bool.true)⟩
    start := fun a => if a = actor c r then some Bool.false else none }

private def park (c r : Bool) (w : CellWrites) (initial : DistState) : Config Bool :=
  let s := (phase c r w).initial initial
  {s with
    history := [.segment (actor c r) ∅ ∅]
    pc := Function.update s.pc (actor c r) (some (.waiting (issue c r) [] (fun _ => Bool.true)))}
private def ticket (c r : Bool) : Outstanding := ⟨actor c r,packet c r,1,none⟩
private def submitted (c r : Bool) (w : CellWrites) (initial : DistState) : Config Bool :=
  let s := park c r w initial
  {s with
    history := s.history ++ [.issued (actor c r) (issue c r)]
    pending := [ticket c r]
    pc := Function.update s.pc (actor c r) (some (.ready Bool.true))}
private def released (c r : Bool) (w : CellWrites) (initial : DistState) : Config Bool :=
  let s := submitted c r w initial
  {s with
    pending := []
    mem := deliverMemory w s.toMachine (ticket c r) ⟨.delivered (actor c r),.add,1,.shmem .release⟩ 0
    history := s.history ++ [.delivered (actor c r) (packet c r) 1]}

private theorem execution (c r : Bool) (w : CellWrites) (initial : DistState) :
    Run (phase c r w) ((phase c r w).initial initial)
      [.agent (actor c r),.agent (actor c r),.delivery 1] (released c r w initial) := by
  refine .cons (t := park c r w initial) ?_ (.cons (t := submitted c r w initial) ?_ (.cons ?_ (.nil _)))
  · have h := step.segment (l:=phase c r w) (s:=(phase c r w).initial initial) (a:=actor c r) (pc:=Bool.false)
      (by simp [Launch.initial,phase]) rfl rfl (by simp [phase]) rfl
    simpa [park,phase,Next.cursor] using h
  · apply step.fire (h:=issue c r) (t:=[]) (k:=fun _ => Bool.true) (values:=[none])
      (by simp [park]) (by simp [issue,actor,Agent.within,Agent.cta?])
    apply FireGroup.cons
    · intro k p m h; simp [issue,packet,Repaired.dataPut,Event.accesses] at h
    · intro k p m h; simp [issue,packet,Repaired.dataPut,Event.accesses] at h
    · rintro (⟨_,impossible,_⟩ | ⟨_,_,impossible,_⟩) <;> exact List.not_mem_nil impossible
    · exact Fire.initiate _ _ (by simp [packet,Repaired.dataPut])
    · exact .nil _
  · apply step.deliver (pre:=[]) (post:=[]) (o:=ticket c r) (old:=0)
      (b:=⟨.delivered (actor c r),.add,1,.shmem .release⟩) rfl rfl
    · intro _; rfl
    · simp
    · rintro p impossible; cases impossible
    · intro k p m access
      simp [ticket,packet,Repaired.dataPut,Event.accesses,Bump.accesses,List.mem_map] at access
      rcases access with ⟨i,_,_,rfl,_⟩ | ⟨i,_,_,rfl,_⟩
      · exact ⟨trivial,Or.inr rfl⟩
      · exact ⟨trivial,Or.inr rfl⟩
    · simp

private def copyRow (c r : Bool) (w : CellWrites) (s : DistState) :=
  (List.range 128).foldl (fun acc i => w.put acc (dst c r i) (s.cell (src c r i))) s

private theorem copy_values (c r : Bool) (w : CellWrites) (initial : DistState) :
    (∀ j : Fin 128, (copyRow c r w initial).cell (dst c r j.val) = initial.cell (src c r j.val)) ∧
     ∀ p, (∀ j : Fin 128, p ≠ dst c r j.val) → (copyRow c r w initial).cell p = initial.cell p := by
  unfold copyRow
  constructor
  · intro j
    apply writes_hit
    · intro k _ same
      have h := congrArg Addr.offset same
      change Repaired.dstBase _ + k = Repaired.dstBase _ + j.val at h
      rw [Nat.add_left_cancel h]
    · exact Or.inl ⟨j.val,List.mem_range.mpr j.isLt,rfl⟩
  · intro p away
    exact writes_frame _ _ _ _ _ _ (fun k hk => away ⟨k,List.mem_range.mp hk⟩)


/-- In any signed S4 launch, a delivery of this K6 row samples all 128 current
source cells and frames every other address. The pending ticket identifies the
source packet and records its NBI form (no issue-time snapshot). Other transfers
can be pending and the preceding history is unrestricted. -/
theorem delivery_values {P} (c r : Bool) (l : Launch P) {s f : Config P} (id : Nat)
    (belongs : ∀ o ∈ s.pending, o.start = id → o.transfer = packet c r ∧ o.values = none)
    (step_ : step l s (.delivery id) f) :
    (∀ j : Fin 128, f.mem.cell (dst c r j.val) = s.mem.cell (src c r j.val)) ∧
     ∀ p, (∀ j : Fin 128, p ≠ dst c r j.val) → f.mem.cell p = s.mem.cell p := by
  cases step_ with
  | @deliver pre post o bump old pending binding count ordered disjoint access free =>
    obtain ⟨source, nbi⟩ := belongs o (by simp [pending]) rfl
    rw [source] at binding
    have expected : (packet c r).completion = some ⟨.delivered (actor c r),.add,1,.shmem .release⟩ := rfl
    rw [expected] at binding
    cases binding
    have copy : deliverMemory l.cells s.toMachine o ⟨.delivered (actor c r),.add,1,.shmem .release⟩ old
        = copyRow c r l.cells s.mem := by
      simp only [deliverMemory,nbi,source,packet,Repaired.dataPut,HostGeometry.sample,Repaired.sample,
        bumpMem,Option.getD_none,List.map_map,zipKeys,List.foldl_map,Function.comp_def,copyRow,src,dst]
      rfl
    exact copy ▸ copy_values c r l.cells s.mem

/-- Issue the source-selected NBI and deliver it in the one-packet S4 projection.
Every column samples the physical source at delivery. Cells outside that destination
row retain their input, including the next row's first word. -/
theorem full_row (c r : Bool) (w : CellWrites) (initial : DistState) :
    ∃ f, Run (phase c r w) ((phase c r w).initial initial)
        [.agent (actor c r),.agent (actor c r),.delivery 1] f ∧
      f.history.getLast? = some (.delivered (actor c r) (packet c r) 1) ∧
      (∀ j : Fin 128, f.mem.cell (dst c r j.val) = initial.cell (src c r j.val)) ∧
      ∀ p, (∀ j : Fin 128, p ≠ dst c r j.val) → f.mem.cell p = initial.cell p := by
  refine ⟨_,execution c r w initial,rfl,?_⟩
  have effect := copy_values c r w initial
  change (∀ j : Fin 128, (released c r w initial).mem.cell _ = _) ∧ _
  have copied : (released c r w initial).mem = copyRow c r w initial := by
    simp only [released,submitted,park,ticket,packet,Repaired.dataPut,HostGeometry.sample,
      Repaired.sample,deliverMemory,bumpMem,Option.getD_none,List.map_map,zipKeys,List.foldl_map,
      Function.comp_def,src,dst,Launch.initial,copyRow]
    rfl
  simpa only [copied] using effect

#axiomsClean source_words
#axiomsClean source_packet
#axiomsClean delivery_values
#axiomsClean full_row
#print_trust_assumptions full_row
end
end VeriTile.Bench.T04.HostRow
