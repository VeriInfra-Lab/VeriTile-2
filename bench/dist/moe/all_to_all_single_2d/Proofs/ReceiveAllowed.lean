import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadow

/-! #1472. Network wait and signal words cannot alias receiver output.
All initiations are NBI and the proxies emit no memory loads or stores. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open Grid
open private PendingInv PendingInv.step from VeriTile.Dist.Judgment
open private Issuing.plan issuing from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue
open private Sending.waiting from bench.dist.moe.all_to_all_single_2d.Proofs.GridSenderPrefix

def Separate (c : Counter) : Prop := ∀ q, c = .word q → q.region ≠ "output"

def Allowed : Event → Prop
  | .wait c .. => Separate c
  | .bump b => Separate b.counter
  | .initiate t => t.nbi = true
  | _ => False

theorem emitted {l : Launch PC} (run : Run l (l.initial init) cs f) {a h t k}
    (pc : f.pc a = some (.waiting h t k)) :
    ∃ i m, (l.program a).next i m = .emitGroup h t k := by
  have go {x y : Config PC} {xs} (r : Run l x xs y) : PendingInv l x → PendingInv l y := by
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (PendingInv.step inv first)
  have start : PendingInv l (l.initial init) := by
    refine ⟨by simp [Launch.initial],?_⟩
    intro b
    cases e : l.start b <;> simp [Launch.initial,e]
  exact (go run start).2 a h t k pc

private theorem proxy {trail : Bool} {n r : Nat} {e : Event}
    (hit : e ∈ eventsOf trail n sms r) : Allowed e := by
  rcases List.mem_append.mp hit with first | last
  · rcases List.mem_append.mp first with wait | arr
    · obtain ⟨s,i,rfl⟩ := obligation_issuer wait
      exact fun _ eq => nomatch eq
    · obtain rfl := List.mem_singleton.mp arr
      cases trail <;> exact fun _ eq => nomatch eq
  · rcases List.mem_cons.mp last with rfl | rel
    · cases trail <;> exact fun _ eq => nomatch eq
    · cases trail
      · obtain rfl := List.mem_singleton.mp rel
        simp [Allowed,Separate,midBook,midMarker,CurrentStreamOrder.Bookkeeping.release]
      · contradiction

theorem allowed (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs f)
    {a h t k} (ok : control p.W a = true) (pc : f.pc a = some (.waiting h t k)) :
    Allowed h.event := by
  have plan (trail : Bool) (r : Fin p.W)
      (atPC : f.pc (observer trail r) = some (.waiting h t k)) : Allowed h.event := by
    obtain ⟨start,prog,noPut⟩ := observer_plan p sms w trail r
    obtain ⟨_,_,_,atPlan,_⟩ := (proxy_state run start prog noPut).waiting h t k atPC
    exact proxy (List.mem_of_getElem? atPlan)
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · have atPlan := (Sending.waiting (Issuing.plan (issuing run s i)) _ _ _ _ pc).2 rfl
    obtain ⟨tr,htr,eq⟩ := List.mem_map.mp (List.mem_of_getElem? atPlan.1)
    obtain ⟨d,_,rfl⟩ := List.mem_map.mp htr
    rw [← eq]
    rfl
  · exact plan false r pc
  · simp [control,roleOf_copy] at ok
  · exact plan true r pc
  · simp [control,hn] at ok

theorem Rel.count {W : Nat} (rel : Rel W f g) (initial : Counter → Nat)
    (c : Counter) (ok : Separate c) : f.count? initial c = g.count? initial c := by
  have eq := rel.log.counter (x := f.toMachine) (y := g.toMachine) initial c
  cases c with
  | word q => simp only [Machine.count?,rel.same q (ok q rfl)]
  | _ => simp only [Machine.count?,eq]

theorem ordered (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (x : Emission) (ok : ¬ PendingFence f.toMachine x) :
    ¬ PendingFence g.toMachine x := by
  rintro (⟨o,ho,_,_,_,_,_,blocking,_⟩ | ⟨arrive,o,ho,own,bound⟩)
  · obtain ⟨s,i,d,_,_,eq⟩ := pending_route run o ho
    rw [eq] at blocking
    contradiction
  · have h := List.mem_map_of_mem (f := packet) ho
    rw [← rel.pending] at h
    obtain ⟨a,ha,eq⟩ := List.mem_map.mp h
    simp only [packet,Prod.mk.injEq] at eq
    exact ok (.inr ⟨arrive,a,ha,eq.1.trans own,eq.2.1.symm ▸ bound⟩)


#axiomsClean emitted
/--
info: Trust assumptions used by emitted:
  none
-/
#guard_msgs in
#print_trust_assumptions emitted

#axiomsClean proxy
/--
info: Trust assumptions used by proxy:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy

#axiomsClean allowed
/--
info: Trust assumptions used by allowed:
  none
-/
#guard_msgs in
#print_trust_assumptions allowed

#axiomsClean Rel.count
/--
info: Trust assumptions used by Rel.count:
  none
-/
#guard_msgs in
#print_trust_assumptions Rel.count

#axiomsClean ordered
/--
info: Trust assumptions used by ordered:
  none
-/
#guard_msgs in
#print_trust_assumptions ordered

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
