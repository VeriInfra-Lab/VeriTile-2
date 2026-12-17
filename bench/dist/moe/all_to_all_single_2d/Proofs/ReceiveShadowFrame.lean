import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProjection

/-! D1 #1472. The projected network and worker acquires leave the
output alone. A copy segment writes only the slice of its own CTA. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open private original idle from bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProjection
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private bumpMem from VeriTile.Dist.Exec

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

/-- One choice preserves an output cell outside the selected worker's
write footprint. For a network choice there is no worker to exclude. -/
theorem output_step {c : Choice}
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (safe : ∀ d s, Shape p d s rows cols)
    (st : step (plug p rows cols (Grid.launch p sms w)) f c g)
    (q : Addr) (out : q.region = "output")
    (off : ∀ d s : Fin p.W, c = .agent (worker d s) → q ∉ writes p d s) :
    g.mem.cell q = f.mem.cell q := by
  obtain ⟨ys,z,reach,rel⟩ := project safe run
  cases st with
  | @segment a pc seg m atPC code _ _ ok =>
    rcases active run atPC with ctrl | ⟨d,s,rfl⟩
    · have prog := (original (rows := rows) (cols := cols) (sms := sms) (w := w) ctrl).1
      rw [code,prog,(idle ctrl pc f.mem f.mem).1] at ok
      cases ok
      rfl
    · rw [code,program_worker] at ok
      cases pc with
      | copyAll => exact (segment_sound (safe d s)).frame _ _ ok q (off d s rfl)
      | _ => cases ok; rfl
  | @fire a h t k final vs pc _ group =>
    rcases active run pc with ctrl | ⟨d,s,rfl⟩
    · have projected := (rel.pc _ ctrl).symm.trans pc
      have ok := allowed reach ctrl projected
      obtain ⟨_,_,rfl,_⟩ := Grid.waiting_kind reach projected
      cases group with
      | cons _ _ _ action rest =>
        cases rest
        cases action with
        | load | store | update | fence => contradiction
        | wait | initiate => rfl
        | bump _ b old _ =>
          change (bumpMem w f.mem b old).cell q = f.mem.cell q
          unfold bumpMem
          split
          · rename_i addr hit
            exact w.read_other _ _ _ _ (fun eq => ok q (eq.symm ▸ hit) out)
          · rfl
        | discardAdd _ addr _ _ _ _ =>
          exact w.read_other _ _ _ _ (fun eq => ok q (by rw [eq]) out)
    · obtain ⟨i,m,emit⟩ := emitted run pc
      rw [program_worker] at emit
      cases i <;> cases emit
      cases group with
      | cons _ _ _ action rest =>
        cases rest
        cases action
        rfl
  | @deliver pre post o b old split bound =>
    have present : packet o ∈ z.pending.map packet := by
      rw [← rel.pending,split]
      exact List.mem_map_of_mem (by simp)
    obtain ⟨x,hx,hit⟩ := List.mem_map.mp present
    obtain ⟨src,pid,d,_,_,route⟩ := Grid.pending_route reach x hx
    simp only [packet,Prod.mk.injEq] at hit
    have tr := hit.2.1.symm.trans route
    have vals := hit.2.2.symm.trans (Grid.pending_values reach x hx)
    rcases o with ⟨owner,t,ticket,values⟩
    dsimp only at tr vals bound
    subst t values
    cases bound
    apply deliverMemory_sendTransfer_frame p w f.toMachine src d ticket old
    intro j hj eq
    rw [eq] at out
    exact (show ("recv_buf" : RegionName) ≠ "output" by decide) out

/-- Every prefix preserves output cells outside all receiver slices. -/
theorem frame
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (safe : ∀ d s, Shape p d s rows cols)
    (q : Addr) (out : q.region = "output")
    (off : ∀ d s : Fin p.W, q ∉ writes p d s) :
    f.mem.cell q = init.cell q := by
  let l := plug p rows cols (Grid.launch p sms w)
  have go {x y xs ys} (tail : Run l x ys y) (pre : Run l (l.initial init) xs x) :
      y.mem.cell q = x.mem.cell q := by
    induction tail generalizing xs with
    | nil => rfl
    | cons st _ ih =>
      exact (ih (append_step pre st)).trans (output_step pre safe st q out (fun d s _ => off d s))
  exact go run (.nil _)

#axiomsClean output_step
/--
info: Trust assumptions used by output_step:
  none
-/
#guard_msgs in
#print_trust_assumptions output_step

#axiomsClean frame
/--
info: Trust assumptions used by frame:
  none
-/
#guard_msgs in
#print_trust_assumptions frame

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
