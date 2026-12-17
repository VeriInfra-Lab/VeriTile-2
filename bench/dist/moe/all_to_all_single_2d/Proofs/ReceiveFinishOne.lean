import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowPost

/-! D1 #1472. Resume one distributed receive CTA at its actual cursor
after the mid marker has been released and no address is in flight. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

/-- Only this worker is scheduled. An already issued acquire is not
repeated, and an already retired worker needs no further choices. -/
theorem finish_one
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (safe : ∀ d s, Shape p d s rows cols) (d s : Fin p.W)
    (one : (f.mem.cell (midMarker d)).readAs .nat = some 1)
    (clear : ∀ q, ¬ InFlight f.trace q) :
    ∃ ys z, Run (plug p rows cols (Grid.launch p sms w)) f ys z ∧
      (∀ c ∈ ys, c = .agent (worker d s)) ∧ z.pc (worker d s) = none := by
  let l := plug p rows cols (Grid.launch p sms w)
  let a := worker d s
  have prog : l.program a = program p rows cols d s := program_worker _
  obtain ⟨m,ran,_⟩ := segment_result (safe d s) f.mem
  have copy {x : Config PC} (pc : x.pc a = some (.ready .copyAll))
      (mem : x.mem = f.mem) (free : ∀ q, ¬ InFlight x.trace q) :
      ∃ z, step l x (.agent a) z ∧ z.pc a = none := by
    refine ⟨_,step.segment (seg := segment p rows cols d s) (mem := m) pc
      (by rw [prog]; rfl) rfl ?_ (by rw [mem]; exact ran),?_⟩
    · intro q hq
      refine ⟨?_,free q⟩
      rcases hq with ⟨_,_,_,_,rfl⟩ | ⟨_,_,_,_,rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
    · simp only [Function.update_self,prog]
      rfl
  cases pc : f.pc (worker d s) with
  | none => exact ⟨[],f,.nil _,by simp,pc⟩
  | some cur =>
    cases cur with
    | ready q =>
      rcases worker_ready run d s pc with rfl | ⟨rfl,_⟩
      · obtain ⟨z,path,off,_⟩ :=
          worker_step (sms := sms) (w := w) pc one clear ⟨m,ran⟩
        exact ⟨_,z,path,by simp,by rw [off,Function.update_self]⟩
      · obtain ⟨z,st,off⟩ := copy pc rfl clear
        exact ⟨_,z,.cons st (.nil _),by simp [a],off⟩
    | waiting h t k =>
      obtain ⟨q,σ,emit⟩ := emitted run pc
      rw [program_worker] at emit
      cases q <;> cases emit
      let e : Emission := ⟨a,(midBook d).acquire,.noValue⟩
      let x : Config PC := { f with
        history := f.history ++ [.issued a e]
        pc := Function.update f.pc a (some (.ready .copyAll)) }
      have wait : step l f (.agent a) x := by
        refine step.fire pc (fun y hy => by obtain rfl := List.mem_singleton.mp hy; rfl)
          (.cons ?_ (fun _ q _ _ => clear q) ?_
            (.wait a (.word (midMarker d)) .ge 1 (.atomic .gpu .acquire) 1 one le_rfl) (.nil _))
        · intro kind q mode hit
          simp [midBook,CurrentStreamOrder.Bookkeeping.acquire,Event.accesses] at hit
          obtain ⟨_,rfl,_⟩ := hit
          exact ⟨trivial, Or.inl rfl⟩
        · simp [PendingFence,midBook,CurrentStreamOrder.Bookkeeping.acquire]
      have free : ∀ q, ¬ InFlight x.trace q := by
        have tr : x.trace = f.trace ++ [(a,(midBook d).acquire)] := by
          simp [x,e,Machine.trace,Occurrence.event?]
        intro q hit
        rw [tr] at hit
        obtain ⟨t,pending,dst⟩ := hit
        apply clear q
        refine ⟨t,?_,dst⟩
        simpa [Transfer.pending,List.countP_append,CurrentStreamOrder.Bookkeeping.acquire] using pending
      obtain ⟨z,st,off⟩ := copy (x := x) (by simp [x]) rfl free
      exact ⟨_,z,.cons wait (.cons st (.nil _)),by simp [a],off⟩

#axiomsClean finish_one
/--
info: Trust assumptions used by finish_one:
  none
-/
#guard_msgs in
#print_trust_assumptions finish_one

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
