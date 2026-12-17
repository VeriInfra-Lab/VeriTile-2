import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFrame

/-! #1472. An outstanding transfer reads the staged source at delivery.
Only senders with a live packet need a staged source in the mixed prefix. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Shadow (packet)
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private Grid.delivery_copy from bench.dist.moe.all_to_all_single_2d.Proofs.GridReceive

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

private theorem routed (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (x : Outstanding) (hx : x ∈ g.pending) :
    ∃ s pid d : Fin p.W, x.owner = sendAgentOf s pid ∧
      x.transfer = Grid.transfer p s pid d ∧ x.values = none := by
  obtain ⟨ys,z,base,rel⟩ := Shadow.project safe reach
  have mem := List.mem_map_of_mem (f := packet) hx
  rw [rel.pending] at mem
  obtain ⟨a,ha,eq⟩ := List.mem_map.mp mem
  obtain ⟨s,pid,d,actor,_,route⟩ := Grid.pending_route base a ha
  simp only [packet,Prod.mk.injEq] at eq
  exact ⟨s,pid,d,eq.1.symm.trans actor,eq.2.1.symm.trans route,
    eq.2.2.symm.trans (Grid.pending_values base a ha)⟩

private theorem stable_delivery {x : Outstanding} {s pid d : Fin p.W} {b : Bump}
    (route : x.transfer = Grid.transfer p s pid d) (live : x.values = none)
    (bound : x.transfer.completion = some b) (m : Machine) (old : Nat) :
    Stable (deliverMemory w m x b old) m.mem := by
  rw [Grid.delivery_copy route live bound]
  intro q region
  apply deliverMemory_sendTransfer_frame
  rintro k _ rfl
  simp [Params.recvCell,recvAddr] at region

private theorem same_source {m n : DistState} {s d : Fin p.W} {pid : Nat}
    (copied : Copied p s m n) :
    (Grid.transfer p s pid d).src.map m.cell = (Grid.transfer p s pid d).src.map n.cell := by
  apply List.map_congr_left
  intro q hq
  obtain ⟨k,hk,rfl⟩ := List.mem_map.mp hq
  apply copied
  apply lt_of_lt_of_le _ (Nat.mul_le_mul_right p.H (p.sendOffset_add_le_totalSend s d))
  rw [Nat.add_mul]
  exact Nat.add_lt_add_left (List.mem_range.mp hk) _

/-- Match the same queue position in the pre-staged launch. Its
initiation index may differ. No order between different ranks'
staging segments is needed. -/
theorem deliver {i : Nat} {u : Config PC}
    (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g)
    (st : step (Combined.launch p rows cols (Grid.launch p sms w)) f (.delivery i) u) :
    ∃ j z, step (plug p rows cols (Grid.launch p sms w)) g (.delivery j) z ∧
      Rel p (Grid.launch p sms w) u z := by
  cases st with
  | @deliver pre post o b old split bound read _ _ access free =>
    have packets := rel.pending.symm
    rw [split,List.map_append,List.map_cons] at packets
    obtain ⟨left,tail,atLeft,before,after⟩ := List.map_eq_append_iff.mp packets
    obtain ⟨x,right,rfl,hit,rest⟩ := List.map_eq_cons_iff.mp after
    have remaining : (pre ++ post).map packet = (left ++ right).map packet := by
      rw [List.map_append,List.map_append,before,rest]
    obtain ⟨s,pid,d,actor,route,live⟩ := routed safe reach x (by rw [atLeft]; simp)
    simp only [packet,Prod.mk.injEq] at hit
    obtain ⟨owner,tr,payload⟩ := hit
    have ready := rel.live o (by rw [split]; simp) s pid (owner.symm.trans actor)
    let signal : Bump := ⟨.delivered (sendAgentOf s pid), .add, 1, .shmem .release⟩
    have signalEq : b = signal := by
      apply Option.some.inj
      rw [← bound,← tr,route]
      rfl
    subst b
    have counter : g.count? (Grid.launch p sms w).initialCount signal.counter = some old := by
      have eq := Log.counter (x := f.toMachine) (y := g.toMachine) rel.log
        (Grid.launch p sms w).initialCount signal.counter (by intro q eq; cases eq)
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
    have bound' : x.transfer.completion = some signal := by rw [route]; rfl
    have keep := stable_delivery (w := w) (tr.symm.trans route)
      (payload.symm.trans live) bound f.toMachine old
    have keep' := stable_delivery (w := w) route live bound' g.toMachine old
    refine ⟨x.start,_,step.deliver (pre := left) (post := right) (o := x)
      (b := signal) (old := old) atLeft bound' (fun _ => counter) ?_
      (fun _ h => by cases h) ?_ available, ?_⟩
    · rintro prior _ ⟨_,blocking,_⟩
      rw [route] at blocking
      cases blocking
    · rw [owner,tr]
      exact access
    · refine ⟨?_,rel.source.stable keep keep',remaining,?_,?_,
        fun a => (rel.pc a).stable keep keep'⟩
      · have source : x.transfer.src.map f.mem.cell = x.transfer.src.map g.mem.cell := by
          rw [route]
          exact same_source ready.2
        have fold (ps : List (Addr × MemCell)) {m n : DistState} (same : Same m n) :
            Same (ps.foldl (fun acc z => w.put acc z.1 z.2) m)
              (ps.foldl (fun acc z => w.put acc z.1 z.2) n) := by
          induction ps generalizing m n with
          | nil => exact same
          | cons z _ ih => exact ih (same.put w z.1 z.2)
        change Same (deliverMemory w f.toMachine o signal old)
          (deliverMemory w g.toMachine x signal old)
        simp only [deliverMemory,← tr,← payload,source,signal,bumpMem]
        exact fold _ rel.same
      · intro other mem r j who
        have prior : other ∈ f.pending := by
          rw [split]
          rcases List.mem_append.mp mem with h | h
          · exact List.mem_append_left _ h
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h)
        exact (rel.live other prior r j who).stable keep keep'
      · dsimp only
        rw [owner,tr]
        exact rel.log.deliver _ _ _ _

#axiomsClean routed
/--
info: Trust assumptions used by routed:
  none
-/
#guard_msgs in
#print_trust_assumptions routed

#axiomsClean stable_delivery
/--
info: Trust assumptions used by stable_delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions stable_delivery

#axiomsClean same_source
/--
info: Trust assumptions used by same_source:
  none
-/
#guard_msgs in
#print_trust_assumptions same_source

#axiomsClean deliver
/--
info: Trust assumptions used by deliver:
  none
-/
#guard_msgs in
#print_trust_assumptions deliver

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
