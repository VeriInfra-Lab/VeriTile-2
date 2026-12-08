import bench.dist.tutorials.T06.Contract
import bench.dist.tutorials.T04.Proofs.Delivered
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.T06.Shard
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open private args set from bench.dist.tutorials.T06.TransferHandoff
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private zipKeys writes_frame writes_hit from bench.dist.tutorials.T04.Proofs.Delivered

def sender (r : Fin 4) : Agent := .cta ⟨r,[0]⟩
def source (r : Fin 4) (size j : Nat) : Addr :=
  ⟨.global r,"rs_per_node",((1+r.val/2)%2)*size+j⟩
def dest (r : Fin 4) (size j : Nat) : Addr :=
  ⟨.global (r.val%2+((1+r.val/2)%2)*2),"p2p",r.val/2*size+j⟩
abbrev packet (r : Fin 4) (size : Nat) := Tests.T06Put.k12 r 4 2 0 size
def finished (r : Fin 4) : Bump := ⟨.delivered (sender r),.add,1,.shmem .release⟩

/-- The two BF16 slices in each symmetric allocation each hold rows*cols words. -/
def elements (size : Nat) (addr : Addr) (extra : Option Nat) (bytes : Nat) : Option (List Addr) := do
  guard (extra.isNone && bytes%2 == 0 && addr.offset+bytes/2 ≤ 2*size)
  return (List.range (bytes/2)).map fun j => {addr with offset := addr.offset+j}

/-- Both BF16 byte ranges resolve to the corresponding contiguous physical slice at every size. -/
theorem byte_slices (r : Fin 4) (size : Nat) :
    elements size (source r size 0) none (2*size) = some (List.range size |>.map (source r size)) ∧
    elements size (dest r size 0) none (2*size) = some (List.range size |>.map (dest r size)) := by
  have div : 2*size/2 = size := by omega
  have rem_ : 2*size%2 = 0 := by omega
  fin_cases r <;> simp [elements,source,dest,guard,div,rem_,show size+size ≤ 2*size by omega,
    show size ≤ 2*size by omega]

/-- First body event from the pinned K12 quotation under the bounded BF16 layout. -/
noncomputable def sourceCut (r : Fin 4) (rows cols : Nat) : Option (Option Event) := do
  let k := kernel_inter_node_p2p_for_same_local_rank "rs_per_node" "p2p"
  let b := set (set (set (set default "offset" 0) "local_world_size" 2) "M_per_rank" rows) "N" cols
  let cut ← k.start.prepare {args 4 with
    agent := sender r
    byteRange := fun _ addr off bytes => elements (rows*cols) addr off bytes} b
  return cut.next.map fun g => g.1.head.event

theorem emitted (r : Fin 4) : sourceCut r 2 3 = some (some (.initiate (packet r 6))) ∧
    sourceCut r 1 5 = some (some (.initiate (packet r 5))) := by
  fin_cases r <;> constructor <;> rfl'

/-- Snapshot all the cells in the signed blocking K12 event at issue time. -/
theorem snapshot (l : Launch P) (m : Machine) (r : Fin 4) (size : Nat) :
    Fire l m ⟨sender r,.initiate (packet r size),.noValue⟩ m.mem
        (⟨sender r,packet r size,m.history.length,
            some ((List.range size).map (fun j => m.mem.cell (source r size j)))⟩::m.pending) none := by
  have h := @Fire.initiate _ l m (sender r) (packet r size) (by simp [packet, Tests.T06Put.k12])
  simpa [packet,Tests.T06Put.k12,source,List.map_map,Function.comp_def] using h

/-- The pending put carries its *own* pre-issue snapshot, even if the current
source has changed by the time of its signed delivery. -/
def outstanding (r : Fin 4) (size ticket : Nat) (before : DistState) : Outstanding :=
  ⟨sender r,packet r size,ticket,some ((List.range size).map (fun i => before.cell (source r size i)))⟩

/-- Every payload word goes to the peer's correct node slice and the
delivered counter has no heap side effect outside that slice. -/
theorem delivery_cells (w : CellWrites) (m : Machine) (before : DistState) (r : Fin 4)
    (size ticket old : Nat) :
    let after := deliverMemory w m (outstanding r size ticket before) (finished r) old
    (∀ j : Fin size, after.cell (dest r size j) = before.cell (source r size j)) ∧
      ∀ p, (∀ j : Fin size, p ≠ dest r size j) → after.cell p = m.mem.cell p := by
  dsimp only
  have fold : deliverMemory w m (outstanding r size ticket before) (finished r) old =
      (List.range size).foldl (fun acc j => w.put acc (dest r size j) (before.cell (source r size j))) m.mem := by
    simp [deliverMemory,bumpMem,outstanding,finished,packet,Tests.T06Put.k12,dest,zipKeys,List.foldl_map,Function.comp_def]
  rw [fold]
  constructor
  · intro j; apply writes_hit
    · intro k _ eqn
      have same := congrArg Addr.offset eqn
      change _ + k = _ + j.val at same
      rw [Nat.add_left_cancel same]
    · exact Or.inl ⟨j,List.mem_range.mpr j.isLt,rfl⟩
  · intro p away; exact writes_frame _ _ _ _ _ _ (fun k hk => away ⟨k,List.mem_range.mp hk⟩)

private def transferEvent (r : Fin 4) (size : Nat) : Emission :=
  ⟨sender r, .initiate (packet r size), .noValue⟩

/-- Isolated K12 blocking put after successful host context construction. -/
def launch (w : CellWrites) (r : Fin 4) (size : Nat) : Launch Bool :=
  { Tests.T06Put.launch w with
    program := fun a => ⟨fun _ => ⟨a,some,fun _ => ∅,fun _ => ∅⟩,
      fun done _ => if done then .finish else .emitGroup (transferEvent r size) [] (fun _ => Bool.true)⟩
    start := fun a => if a = sender r then some Bool.false else none }

private def opening (w : CellWrites) (s : DistState) (r : Fin 4) (size : Nat) : Config Bool :=
  { (launch w r size).initial s with
    history := [.segment (sender r) ∅ ∅]
    pc := Function.update ((launch w r size).initial s).pc (sender r)
      (some (.waiting (transferEvent r size) [] (fun _ => Bool.true))) }

private def issued (w : CellWrites) (s : DistState) (r : Fin 4) (size : Nat) : Config Bool :=
  { opening w s r size with
    history := [.segment (sender r) ∅ ∅,.issued (sender r) (transferEvent r size)]
    pending := [outstanding r size 1 s]
    pc := Function.update (opening w s r size).pc (sender r) (some (.ready Bool.true)) }

private theorem issue (w : CellWrites) (s : DistState) (r : Fin 4) (size : Nat) :
    Run (launch w r size) ((launch w r size).initial s)
      [.agent (sender r),.agent (sender r)] (issued w s r size) := by
  apply Run.cons (t := opening w s r size)
  · exact .segment (pc := Bool.false) (by simp [Launch.initial,launch]) rfl rfl (by simp [launch]) rfl
  apply Run.cons (t := issued w s r size) _ (.nil _)
  apply step.fire (a := sender r) (h := transferEvent r size) (t := []) (k := fun _ => Bool.true)
    (final := (issued w s r size).toMachine) (values := [none]) (by simp [opening])
  · intro y h; simp at h; subst y; rfl
  apply FireGroup.cons
  · intro kind p mode h
    change (kind,p,mode) ∈ ((List.range size).map (source r size)).map _ at h
    rw [List.map_map] at h
    obtain ⟨j, _, eqn⟩ := List.mem_map.mp h
    cases eqn
    exact ⟨trivial,Or.inl rfl⟩
  · intro _ p _ _
    simp [opening, Machine.trace, Occurrence.event?, InFlight, Transfer.pending]
  · rintro (⟨o,mem,_⟩ | ⟨_,o,mem,_⟩) <;> simp [opening,Launch.initial] at mem
  · exact snapshot _ _ r size
  · exact .nil _

/-- The two source-CTA choices and the matching engine delivery are reachable.
Every word and every framed address are measured on this same signed run. -/
theorem run_cells (w : CellWrites) (s : DistState) (r : Fin 4) (size : Nat) :
    ∃ mid final, Run (launch w r size) ((launch w r size).initial s)
      [.agent (sender r),.agent (sender r)] mid ∧ mid.mem = s ∧
      step (launch w r size) mid (.delivery 1) final ∧
      (∀ j : Fin size, final.mem.cell (dest r size j) = s.cell (source r size j)) ∧
      (∀ p, (∀ j : Fin size, p ≠ dest r size j) → final.mem.cell p = s.cell p) ∧
      final.history = mid.history ++ [.delivered (sender r) (packet r size) 1] ∧ final.pending = [] := by
  refine ⟨_,_,issue w s r size,rfl,step.deliver (s := issued w s r size)
    (pre := []) (post := []) (o := outstanding r size 1 s) (b := finished r) (old := 0)
    rfl rfl ?_ ?_ ?_ ?_ ?_,(delivery_cells w _ s r size 1 0).1,
    (delivery_cells w _ s r size 1 0).2,rfl,rfl⟩
  · intro _; rfl
  · simp
  · intro p impossible; cases impossible
  · intro kind p mode h
    simp only [Event.accesses, outstanding, packet, Tests.T06Put.k12, Bool.false_eq_true,
      ↓reduceIte, Option.map_some, Bump.accesses, Option.getD_some, List.append_nil,
      List.map_map] at h
    obtain ⟨j, _, eqn⟩ := List.mem_map.mp h
    cases eqn
    exact ⟨trivial,Or.inr rfl⟩
  · simp

#axiomsClean run_cells
#print_trust_assumptions run_cells

#axiomsClean byte_slices
#axiomsClean emitted
#axiomsClean snapshot
#axiomsClean delivery_cells
end VeriTile.Bench.T06.Shard
