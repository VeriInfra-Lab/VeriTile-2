import bench.dist.moe.all_to_all_single_2d.Proofs.MixedProjection

/-! #1472. Once all staging agents have retired and sender acquires
have fired, keep only the information needed to extend a run. A delivery
cannot modify the middle markers. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

def Marked (m n : DistState) : Prop :=
  ∀ q : Addr, q.region = "D1.mid.stream" → m.cell q = n.cell q

structure Sync (W : Nat) (f g : Config PC) : Prop where
  same : Marked f.mem g.mem
  pending : f.pending.map packet = g.pending.map packet
  log : Log W f.history g.history
  pc : f.pc = g.pc

theorem Sync.of_rel {base : Launch PC} (rel : Rel p base f g) (pc : f.pc = g.pc) :
    Sync p.W f g := by
  refine ⟨?_,rel.pending,rel.log,pc⟩
  intro q region
  exact rel.same q (by rw [region]; decide) (by rw [region]; decide)

theorem Marked.put {m n : DistState} (same : Marked m n) (w : CellWrites) (q : Addr)
    (v : MemCell) : Marked (w.put m q v) (w.put n q v) := by
  intro r hr
  by_cases h : r = q
  · subst r
    rw [w.read_same,w.read_same]
  · rw [w.read_other _ _ _ _ h,w.read_other _ _ _ _ h,same r hr]

theorem Sync.complete {W : Nat} (syn : Sync W f g) (done : Complete g) : Complete f := by
  refine ⟨fun a => by rw [syn.pc]; exact done.1 a,?_⟩
  intro o ho
  have mem := List.mem_map_of_mem (f := packet) ho
  rw [syn.pending] at mem
  obtain ⟨x,hx,eq⟩ := List.mem_map.mp mem
  have tr : x.transfer = o.transfer := congrArg (fun t => t.2.1) eq
  rw [← tr]
  exact done.2 x hx


#axiomsClean Sync.of_rel
/--
info: Trust assumptions used by Sync.of_rel:
  none
-/
#guard_msgs in
#print_trust_assumptions Sync.of_rel

#axiomsClean Marked.put
/--
info: Trust assumptions used by Marked.put:
  none
-/
#guard_msgs in
#print_trust_assumptions Marked.put

#axiomsClean Sync.complete
/--
info: Trust assumptions used by Sync.complete:
  none
-/
#guard_msgs in
#print_trust_assumptions Sync.complete

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
