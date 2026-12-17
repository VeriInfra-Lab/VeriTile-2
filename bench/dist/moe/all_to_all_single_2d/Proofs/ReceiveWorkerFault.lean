import bench.dist.moe.all_to_all_single_2d.Proofs.ReceivePendingFault

/-! D1 #1472. In any reachable state a disabled receive CTA is at a
well-formed blocked wait. The compiled copy's accesses are clear once
the rank's mid-marker acquire has fired. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

theorem worker_ok {cur : Cursor PC} (pos : 0 < sms)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (safe : ∀ d s, Shape p d s rows cols) (fresh : FreshMidMarkers p.W init)
    (d s : Fin p.W) (pc : f.pc (worker d s) = some cur)
    (disabled : ¬ ∃ z, step (plug p rows cols (Grid.launch p sms w)) f (.agent (worker d s)) z) :
    match cur with
    | .ready _ => False
    | .waiting h t _ => (∀ x ∈ h :: t, x.actor.within (worker d s)) ∧
        BlockedGroup (plug p rows cols (Grid.launch p sms w)) (worker d s) f.toMachine (h :: t) := by
  obtain ⟨_,g,reach,rel⟩ := project safe run
  cases cur with
  | ready q =>
    rcases worker_ready run d s pc with rfl | ⟨rfl,_,_,_,pre,rest,_,val,one⟩
    · exact disabled ⟨_,step.segment (seg := idleSeg (worker d s)) (mem := f.mem)
        pc (by rw [program_worker]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
    have hit : (midBook d).release ∈ agentEvents (midProxyOf d) g.history := by
      have ctrl : control p.W (midProxyOf d) = true := by simp [control,roleOf_mid]
      obtain ⟨tail,hist⟩ := rest.history_ext
      rw [← rel.log.events ctrl,hist]
      unfold agentEvents
      rw [List.filterMap_append]
      exact List.mem_append_left _ (marker safe pre fresh d val one)
    obtain ⟨m,ran,_⟩ := segment_result (safe d s) f.mem
    refine disabled ⟨_,step.segment (seg := segment p rows cols d s) (mem := m)
      pc (by rw [program_worker]; rfl) rfl ?_ ran⟩
    intro q hq
    refine ⟨?_,clear_slot reach rel d hit pos q⟩
    rcases hq with ⟨_,_,_,_,rfl⟩ | ⟨_,_,_,_,rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
  | waiting h t k =>
    obtain ⟨q,σ,emit⟩ := emitted run pc
    rw [program_worker] at emit
    cases q <;> cases emit
    let x : Emission := ⟨worker d s,(midBook d).acquire,.noValue⟩
    have own : ∀ y ∈ [x], y.actor.within (worker d s) := by
      intro y hy
      obtain rfl := List.mem_singleton.mp hy
      rfl
    have access : x.event.AccessibleBy (plug p rows cols (Grid.launch p sms w)).symm x.actor := by
      intro k q m h
      simp [x,midBook,CurrentStreamOrder.Bookkeeping.acquire,Event.accesses] at h
      obtain ⟨_,rfl,_⟩ := h
      exact ⟨trivial, Or.inl rfl⟩
    have free : ∀ k q m, (k,q,m) ∈ x.event.accesses → ¬ InFlight f.trace q := by
      intro k q m h
      simp [x,midBook,CurrentStreamOrder.Bookkeeping.acquire,Event.accesses] at h
      obtain ⟨_,rfl,_⟩ := h
      exact clear_marker reach rel d
    refine ⟨own,[],x,[],f.toMachine,[],rfl,.nil _,access,free,?_⟩
    have read := rel.same (midMarker d) (by simp [midMarker])
    by_cases hit : (midBook d).release ∈ agentEvents (midProxyOf d) g.history
    · have one : (f.mem.cell (midMarker d)).readAs .nat = some 1 := by
        rw [read,Grid.marker_released reach fresh d hit]
      have order : ¬ PendingFence f.toMachine x := by
        simp [x,PendingFence,CurrentStreamOrder.Bookkeeping.acquire]
      exact (disabled ⟨_,step.fire pc own (.cons access free order
        (.wait _ (.word (midMarker d)) .ge 1 (.atomic .gpu .acquire) 1 one le_rfl) (.nil _))⟩).elim
    · have zero : (f.mem.cell (midMarker d)).readAs .nat = some 0 := by
        rw [read,Grid.marker_fresh reach fresh d hit]
      exact .inr ⟨.word (midMarker d),.ge,1,.atomic .gpu .acquire,0,rfl,rfl,
        zero,Nat.not_succ_le_zero 0⟩

#axiomsClean worker_ok
/--
info: Trust assumptions used by worker_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_ok

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
