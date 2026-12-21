import bench.dist.tutorials.T02.Proofs.Race
import bench.dist.tutorials.T02.Proofs.StepBound

/-! #1735. Prefix completion for K2's repaired device launch. -/

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton
open private HInv HInv.waiting HInv.pend HInv.shape HInv.nodup initial_hinv run_hinv
  unique_writer delivered_shape from bench.dist.tutorials.T02.Proofs.Race

/-- A pending put can deliver even if its issuer has retired. K2 emits no
fences and distinct outstanding jobs have disjoint destination chunks. -/
private theorem pending_step (w : CellWrites) {f : Config (Option (Job n))}
    (inv : HInv width f) {o rest} (queue : f.pending = o :: rest) :
    ∃ g, step (launch n width w) f (.delivery o.start) g := by
  obtain ⟨j, owner, tr⟩ := HInv.pend inv o (by simp [queue])
  refine ⟨_, @step.deliver _ (launch n width w) f [] rest o
    ⟨.word (flag j.dst j.src),.set,1,.shmem .release⟩ 0 queue (by rw [tr]; rfl)
    (by intro eq; cases eq) ?_ ?_ ?_ ?_⟩
  · rintro prior _ ⟨_,_,⟨a,i,m,_,_,_,_,ev⟩,_⟩
    obtain ⟨x,hx,h⟩ := Option.bind_eq_some_iff.mp ev
    rcases HInv.shape inv x (List.mem_of_getElem? hx) with ⟨_,rfl⟩ | ⟨_,rfl⟩ | ⟨_,_,rfl⟩ <;>
      simp [Occurrence.event?, Job.emission] at h
  · intro p eq; cases eq
    simp [tr, transfer, chunk, flag, payload]
  · rw [owner, tr]
    intro k p m h
    simp [transfer, Event.accesses, Bump.accesses, chunk] at h
    rcases h with ⟨_,_,_,rfl,_⟩ | ⟨_,rfl,_⟩ <;> exact ⟨trivial, Or.inr rfl⟩
  · intro k p m access other member hit
    change other ∈ rest at member
    obtain ⟨q, _, tq⟩ := HInv.pend inv other (by rw [queue]; exact List.mem_cons_of_mem _ member)
    rw [tr] at access
    rw [tq] at hit
    have same := unique_writer (delivered_shape j o.start (p := p) (k := k) (m := m) access).2
      (k := q) (Or.inl hit)
    subst q
    have nd := HInv.nodup inv
    rw [queue, List.map_cons, List.nodup_cons] at nd
    exact nd.1 (List.mem_map.mpr ⟨other,member,tq.trans tr.symm⟩)

/-- Signed (#1735, owner list 56 item 4 (a), 2026-12-19; FrozenStatements row 452).
Every finite prefix of the repaired K2 device phase
admits a completing continuation, without a fairness or input premise. -/
theorem launch_canCompleteFromEveryPrefix (w : CellWrites) (s : DistState) (n width : Nat) :
    CanCompleteFromEveryPrefix (launch n width w) s := by
  apply canComplete_of_bounded (n * (n - 1) * 4) (fun _ _ run => run_length_le n width w s run)
  intro cs f run terminal
  have inv := run_hinv w (initial_hinv s w) run
  constructor
  · intro a
    cases hp : f.pc a with
    | none => rfl
    | some cursor =>
      exfalso
      apply launch_no_fault w s run
      refine Or.inl ⟨a,cursor,hp,fun ⟨g,st⟩ => terminal _ g st,?_⟩
      cases cursor with
      | ready => trivial
      | waiting h t k =>
        obtain ⟨j,rfl,rfl,rfl,rfl⟩ := HInv.waiting inv _ _ _ _ hp
        rintro ⟨_,pre,x,post,mid,vs,eq,_,_,_,blocked⟩
        have member : x ∈ [j.emission width] := by rw [eq]; simp
        obtain rfl := List.mem_singleton.mp member
        rcases blocked with (⟨_,_,_,_,_,_,_,_,_,_,_,bad,_⟩ | ⟨⟨_,_,bad⟩,_⟩) | ⟨_,_,_,_,_,_,bad,_⟩ <;>
          simp [Job.emission] at bad
  · cases queue : f.pending with
    | nil => simp
    | cons o rest =>
      obtain ⟨g,st⟩ := pending_step w inv queue
      exact (terminal _ g st).elim

#axiomsClean launch_canCompleteFromEveryPrefix
#print_trust_assumptions launch_canCompleteFromEveryPrefix

end VeriTile.Bench.T02.RouteB

#stmtSurfaceSubset VeriTile.Bench.T02.RouteB.launch_canCompleteFromEveryPrefix ⊆
  [VeriTile.Bench.T02.RouteB.Job, VeriTile.Bench.T02.RouteB.launch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState]
