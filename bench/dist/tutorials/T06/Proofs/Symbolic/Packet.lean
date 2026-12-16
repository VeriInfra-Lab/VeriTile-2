import bench.dist.tutorials.T06.Proofs.Symbolic.Geometry
import bench.dist.tutorials.T06.Proofs.Shard

namespace VeriTile.Bench.T06.Symbolic
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open Shard (elements)
open private args set from bench.dist.tutorials.T06.TransferHandoff
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private zipKeys writes_frame writes_hit from bench.dist.tutorials.T04.Proofs.Delivered
variable {L : Nat}

def sender (r : Fin (2*L)) : Agent := .cta ⟨r,[0]⟩
def source (r : Fin (2*L)) (size j : Nat) : Addr :=
  ⟨.global r,"rs_per_node",(other (node r)).val*size+j⟩
def dest (r : Fin (2*L)) (size j : Nat) : Addr :=
  ⟨.global (peer r),"p2p",(node r).val*size+j⟩
def finished (r : Fin (2*L)) : Bump := ⟨.delivered (sender r),.add,1,.shmem .release⟩
def packet (r : Fin (2*L)) (size : Nat) : Transfer :=
  ⟨(List.range size).map (source r size), (List.range size).map (dest r size),
   Bool.false, some (finished r)⟩

theorem node_count (r : Fin (2*L)) : 2*L / L = 2 := by
  have := (localRank r).isLt
  exact Nat.mul_div_cancel _ (by omega)

theorem packet_eq_k12 (r : Fin (2*L)) (size : Nat) :
    packet r size = Tests.T06Put.k12 r (2*L) L 0 size := by
  unfold Tests.T06Put.k12
  rw [node_count r]
  unfold packet source dest
  rw [peer_val]
  rfl

/-- A slice indexed by either node fits in the two-node BF16 allocation. -/
theorem slice_bound (n : Fin 2) (size : Nat) : n.val * size + size ≤ 2*size := by
  rw [← Nat.succ_mul]
  exact Nat.mul_le_mul_right _ n.isLt

/-- Both BF16 byte ranges resolve to the corresponding contiguous physical slice at every size. -/
theorem byte_slices (r : Fin (2*L)) (size : Nat) :
    elements size (source r size 0) none (2*size) = some (List.range size |>.map (source r size)) ∧
    elements size (dest r size 0) none (2*size) = some (List.range size |>.map (dest r size)) := by
  have div : 2*size/2 = size := by omega
  have rem_ : 2*size%2 = 0 := by omega
  simp [elements,source,dest,guard,div,rem_,slice_bound]

/-- First body event from the pinned K12 quotation under the bounded BF16 layout. -/
noncomputable def sourceCut (r : Fin (2*L)) (rows cols : Nat) : Option (Option Event) := do
  let k := kernel_inter_node_p2p_for_same_local_rank "rs_per_node" "p2p"
  let b := set (set (set (set default "offset" 0) "local_world_size" L) "M_per_rank" rows) "N" cols
  let cut ← k.start.prepare {args (2*L) with
    agent := sender r
    byteRange := fun _ addr off bytes => elements (rows*cols) addr off bytes} b
  return cut.next.map fun g => g.1.head.event

/-- Snapshot all the cells in the signed blocking K12 event at issue time. -/
theorem snapshot (l : Launch P) (m : Machine) (r : Fin (2*L)) (size : Nat) :
    Fire l m ⟨sender r,.initiate (packet r size),.noValue⟩ m.mem
        (⟨sender r,packet r size,m.history.length,
            some ((List.range size).map (fun j => m.mem.cell (source r size j)))⟩::m.pending) none := by
  have h := @Fire.initiate _ l m (sender r) (packet r size) (by simp [packet])
  simpa [packet,List.map_map,Function.comp_def] using h

/-- The pending put carries its *own* pre-issue snapshot, even if the current
source has changed by the time of its signed delivery. -/
def outstanding (r : Fin (2*L)) (size ticket : Nat) (before : DistState) : Outstanding :=
  ⟨sender r,packet r size,ticket,some ((List.range size).map (fun i => before.cell (source r size i)))⟩

/-- Every payload word goes to the peer's correct node slice and the
delivered counter has no heap side effect outside that slice. -/
theorem delivery_cells (w : CellWrites) (m : Machine) (before : DistState) (r : Fin (2*L))
    (size ticket old : Nat) :
    let after := deliverMemory w m (outstanding r size ticket before) (finished r) old
    (∀ j : Fin size, after.cell (dest r size j) = before.cell (source r size j)) ∧
      ∀ p, (∀ j : Fin size, p ≠ dest r size j) → after.cell p = m.mem.cell p := by
  dsimp only
  have fold : deliverMemory w m (outstanding r size ticket before) (finished r) old =
      (List.range size).foldl (fun acc j => w.put acc (dest r size j) (before.cell (source r size j))) m.mem := by
    simp [deliverMemory,bumpMem,outstanding,finished,packet,zipKeys,List.foldl_map,Function.comp_def]
  rw [fold]
  constructor
  · intro j; apply writes_hit
    · intro k _ eqn
      have same := congrArg Addr.offset eqn
      change _ + k = _ + j.val at same
      rw [Nat.add_left_cancel same]
    · exact Or.inl ⟨j,List.mem_range.mpr j.isLt,rfl⟩
  · intro p away; exact writes_frame _ _ _ _ _ _ (fun k hk => away ⟨k,List.mem_range.mp hk⟩)

#axiomsClean node_count
/--
info: Trust assumptions used by node_count:
  none
-/
#guard_msgs in
#print_trust_assumptions node_count
#axiomsClean packet_eq_k12
/--
info: Trust assumptions used by packet_eq_k12:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_eq_k12
#axiomsClean slice_bound
/--
info: Trust assumptions used by slice_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions slice_bound
#axiomsClean byte_slices
/--
info: Trust assumptions used by byte_slices:
  none
-/
#guard_msgs in
#print_trust_assumptions byte_slices
#axiomsClean snapshot
/--
info: Trust assumptions used by snapshot:
  none
-/
#guard_msgs in
#print_trust_assumptions snapshot
#axiomsClean delivery_cells
/--
info: Trust assumptions used by delivery_cells:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_cells

end VeriTile.Bench.T06.Symbolic
