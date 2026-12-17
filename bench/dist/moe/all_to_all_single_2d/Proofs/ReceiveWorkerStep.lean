import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorker

/-! #1472. Steps of a single D1 receive worker. The acquire reads the
current rank's marker before the compiled copy can run. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {f : Config PC}
  {d s : Fin p.W}

set_option maxHeartbeats 800000 in
/-- Execute the idle segment, the actual acquire and the receiver's CTA
segment in one run. Only this worker retires. The caller supplies success
of the compiled segment on the original input memory. -/
theorem worker_step
    (pc : f.pc (worker d s) = some (.ready .copyAcquire))
    (one : (f.mem.cell (midMarker d)).readAs .nat = some 1)
    (clear : ∀ q, ¬ InFlight f.trace q)
    (total : ∃ m, (segment p rows cols d s).run f.mem = some m) :
    ∃ g, Run (plug p rows cols (Grid.launch p sms w)) f
        [.agent (worker d s), .agent (worker d s), .agent (worker d s)] g ∧
      g.pc = Function.update f.pc (worker d s) none ∧ g.pending = f.pending ∧
      g.history = f.history ++ [.segment (worker d s) ∅ ∅,
        .issued (worker d s) ⟨worker d s,(midBook d).acquire,.noValue⟩,
        .segment (worker d s) (reads p d s) (writes p d s)] ∧
      (segment p rows cols d s).run f.mem = some g.mem ∧
      (∀ q, ¬ InFlight g.trace q) := by
  obtain ⟨m,ran⟩ := total
  let a := worker d s
  let l := plug p rows cols (Grid.launch p sms w)
  let e : Emission := ⟨a,(midBook d).acquire,.noValue⟩
  have prog : l.program a = program p rows cols d s := program_worker _
  let u : Config PC := { f with
    history := f.history ++ [.segment a ∅ ∅]
    pc := Function.update f.pc a (((l.program a).next .copyAcquire f.mem).cursor) }
  have idle : step l f (.agent a) u :=
    step.segment (a := a) (seg := idleSeg a) (mem := f.mem) pc (by rw [prog]; rfl) rfl
      (fun _ h => by simp [idleSeg] at h) rfl
  have waiting : u.pc a = some (.waiting e [] (fun _ => .copyAll)) := by
    simp only [u, Function.update_self, prog]
    rfl
  have before : u.trace = f.trace := by simp [u, Machine.trace, Occurrence.event?]
  let v : Config PC := { u with
    history := u.history ++ [.issued a e]
    pc := Function.update u.pc a (some (.ready .copyAll)) }
  have acquire : step l u (.agent a) v := by
    refine step.fire waiting (fun x hx => by obtain rfl := List.mem_singleton.mp hx; rfl)
      (.cons ?_ (fun _ q _ _ => by rw [before]; exact clear q) ?_
        (.wait a (.word (midMarker d)) .ge 1 (.atomic .gpu .acquire) 1 one le_rfl) (.nil _))
    · intro k q mode h
      simp [e, midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
      obtain ⟨_,rfl,_⟩ := h
      exact ⟨trivial, Or.inl rfl⟩
    · simp [e, PendingFence, CurrentStreamOrder.Bookkeeping.acquire]
  have after : ∀ q, ¬ InFlight v.trace q := by
    have tr : v.trace = f.trace ++ [(a,(midBook d).acquire)] := by
      rw [← before]
      simp [v, e, Machine.trace, Occurrence.event?]
    intro q hit
    rw [tr] at hit
    obtain ⟨t, pending, dst⟩ := hit
    apply clear q
    refine ⟨t, ?_, dst⟩
    simpa [Transfer.pending, List.countP_append, CurrentStreamOrder.Bookkeeping.acquire] using pending
  let g : Config PC := { v with
    mem := m
    history := v.history ++ [.segment a (reads p d s) (writes p d s)]
    pc := Function.update v.pc a (((l.program a).next .copyAll v.mem).cursor) }
  have copy : step l v (.agent a) g := by
    refine step.segment (l := l) (s := v) (a := a) (pc := .copyAll)
      (seg := segment p rows cols d s) (mem := m) (by simp [v]) (by rw [prog]; rfl) rfl ?_ ran
    intro q hq
    refine ⟨?_,after q⟩
    rcases hq with ⟨_,_,_,_,rfl⟩ | ⟨_,_,_,_,rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
  refine ⟨g,.cons idle (.cons acquire (.cons copy (.nil _))),?_,rfl,?_,ran,?_⟩
  · simp only [g, v, u, prog, Function.update_idem]
    rfl
  · simp [g, v, u, a, e]
  · have same : g.trace = v.trace := by simp [g, Machine.trace, Occurrence.event?]
    rw [same]
    exact after

#axiomsClean worker_step
/--
info: Trust assumptions used by worker_step:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_step

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
