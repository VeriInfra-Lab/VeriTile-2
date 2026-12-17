import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowRelease
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowFrame
import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowCursor

/-! #1472. After a receiver retires, all of its active compact cells
have the correct payload. Later steps cannot change them. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

private theorem same_pc {a : Agent} {c : Choice} {l : Launch PC}
    (mv : step l f c g) (ne : c ≠ .agent a) : g.pc a = f.pc a := by
  cases mv with
  | deliver => rfl
  | segment | fire =>
    exact Function.update_of_ne (fun e => ne (congrArg Choice.agent e.symm)) _ _

private theorem retired (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < sms)
    (safe : ∀ d s, Shape p d s rows cols) (fresh : FreshMidMarkers p.W init)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (st : step (plug p rows cols (Grid.launch p sms w)) f (.agent (worker d s)) g)
    (done : g.pc (worker d s) = none) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
    g.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val)) =
      CopyGrid.copied (init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))) := by
  cases st with
  | fire => simp at done
  | @segment _ pc seg mem atPC code own access success =>
    rcases worker_ready run d s atPC with rfl | ⟨rfl,ys,z,us,pre,rest,n,val,one⟩
    · simp [program_worker,program,Next.cursor] at done
    have rel := marker safe pre fresh d val one
    have hit : (midBook d).release ∈ agentEvents (midProxyOf d) f.history := by
      obtain ⟨tail,hist⟩ := rest.history_ext
      rw [hist]
      unfold agentEvents
      rw [List.filterMap_append]
      exact List.mem_append_left _ rel
    rw [code,program_worker] at success
    obtain ⟨m,ok,read⟩ := segment_result (safe d s) f.mem
    have eq : mem = m := Option.some.inj (success.symm.trans ok)
    subst m
    exact (read i j.val hi j.isLt).trans (congrArg CopyGrid.copied
      (released cap width pos safe run d hit s d i hi j))

theorem worker_value (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < sms)
    (safe : ∀ d s, Shape p d s rows cols) (fresh : FreshMidMarkers p.W init)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (done : f.pc (worker d s) = none) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
    f.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val)) =
      CopyGrid.copied (init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))) := by
  let q := outAddr d ((p.recvOffset d s + i) * p.H + j.val)
  let l := plug p rows cols (Grid.launch p sms w)
  let ok := fun z : Config PC => z.pc (worker d s) = none → z.mem.cell q =
    CopyGrid.copied (init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val)))
  have go {x y xs} (path : Run l x xs y) :
      ∀ {pre}, Run l (l.initial init) pre x → ok x → ok y := by
    induction path with
    | nil => exact fun _ h => h
    | @cons x z y c xs st _ ih =>
      intro pre prior old
      apply ih (chain prior (.cons st (.nil _)))
      intro stopped
      by_cases eq : c = .agent (worker d s)
      · subst c
        exact retired cap width pos safe fresh prior st stopped i hi j
      have off (r t : Fin p.W) (choice : c = .agent (worker r t)) : q ∉ writes p r t := by
        intro mem
        have unique := writes_unique (x := (d,s)) (y := (r,t)) (q := q)
          ⟨i,j.val,hi,j.isLt,rfl⟩ mem
        obtain ⟨rfl,rfl⟩ := Prod.mk.inj unique
        exact eq choice
      exact (output_step prior safe st q rfl off).trans (old ((same_pc st eq).symm.trans stopped))
  exact go run (.nil _) (by simp [ok,Launch.initial,start_worker]) done


#axiomsClean same_pc
/--
info: Trust assumptions used by same_pc:
  none
-/
#guard_msgs in
#print_trust_assumptions same_pc

#axiomsClean retired
/--
info: Trust assumptions used by retired:
  none
-/
#guard_msgs in
#print_trust_assumptions retired

#axiomsClean worker_value
/--
info: Trust assumptions used by worker_value:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_value

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
