import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadow

/-! D1 #1472. Match a delivery by its position in the pending list.
Dropping worker events changes the initiation index, but preserves the
route, the cell values copied from send_buf and the delivery counter. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open private deliverMemory bumpMem from VeriTile.Dist.Exec

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

/-- Replay a single delivery with the base grid's own ticket. The
disjointness check comes from the concrete step, even if a sender has
multiple outstanding transfers. -/
theorem deliver {i : Nat} {u : Config PC}
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g)
    (st : step (plug p rows cols (Grid.launch p sms w)) f (.delivery i) u) :
    ∃ j z, step (Grid.launch p sms w) g (.delivery j) z ∧ Rel p.W u z := by
  cases st with
  | @deliver pre post o b old split bound read _ _ access free =>
    have packets := rel.pending.symm
    rw [split,List.map_append,List.map_cons] at packets
    obtain ⟨left,tail,atLeft,before,after⟩ := List.map_eq_append_iff.mp packets
    obtain ⟨x,right,rfl,hit,rest⟩ := List.map_eq_cons_iff.mp after
    have remaining : (pre ++ post).map packet = (left ++ right).map packet := by
      rw [List.map_append,List.map_append,before,rest]
    have here : x ∈ g.pending := by rw [atLeft]; simp
    obtain ⟨s,pid,d,_,_,route⟩ := Grid.pending_route reach x here
    simp only [packet,Prod.mk.injEq] at hit
    obtain ⟨owner,tr,payload⟩ := hit
    let signal : Bump := ⟨.delivered (sendAgentOf s pid), .add, 1, .shmem .release⟩
    have signalEq : b = signal := by
      apply Option.some.inj
      rw [← bound, ← tr, route]
      rfl
    subst b
    have counter : g.count? (Grid.launch p sms w).initialCount signal.counter = some old := by
      have eq := Match.counter (x := f.toMachine) (y := g.toMachine) rel.log
        (Grid.launch p sms w).initialCount signal.counter
      exact (congrArg some eq.symm).trans (read rfl)
    have available : ∀ k q m, (k,q,m) ∈ (Event.complete x.transfer).accesses →
        ∀ other ∈ left ++ right, q ∉ other.transfer.dst := by
      intro k q m use other mem
      have inList := List.mem_map_of_mem (f := packet) mem
      rw [← remaining] at inList
      obtain ⟨y,hy,eq⟩ := List.mem_map.mp inList
      have same : y.transfer = other.transfer := congrArg (fun a => a.2.1) eq
      rw [← same]
      exact free k q m (tr ▸ use) y hy
    refine ⟨x.start, _, step.deliver (pre := left) (post := right) (o := x)
      (b := signal) (old := old) atLeft (by rw [route]; rfl) (fun _ => counter) ?_
      (fun _ h => by cases h) ?_ available, ?_⟩
    · rintro prior _ ⟨_,blocking,_⟩
      rw [route] at blocking
      cases blocking
    · rw [owner,tr]
      exact access
    · refine ⟨?_,remaining,?_,rel.pc⟩
      · have source : x.transfer.src.map f.mem.cell = x.transfer.src.map g.mem.cell := by
          apply List.map_congr_left
          intro q hq
          rw [route] at hq
          obtain ⟨k,_,rfl⟩ := List.mem_map.mp hq
          exact rel.same _ (show ("send_buf" : RegionName) ≠ "output" by decide)
        have fold (ps : List (Addr × MemCell)) {m n : DistState} (same : Same m n) :
            Same (ps.foldl (fun acc z => w.put acc z.1 z.2) m)
              (ps.foldl (fun acc z => w.put acc z.1 z.2) n) := by
          induction ps generalizing m n with
          | nil => exact same
          | cons z _ ih => exact ih (same.put w z.1 z.2)
        change Same (deliverMemory w f.toMachine o signal old)
          (deliverMemory w g.toMachine x signal old)
        simp only [deliverMemory, ← tr, ← payload, source, signal, bumpMem]
        exact fold _ rel.same
      · dsimp only
        rw [owner,tr]
        exact rel.log.deliver _ _ _ _

#axiomsClean deliver
/--
info: Trust assumptions used by deliver:
  none
-/
#guard_msgs in
#print_trust_assumptions deliver

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
