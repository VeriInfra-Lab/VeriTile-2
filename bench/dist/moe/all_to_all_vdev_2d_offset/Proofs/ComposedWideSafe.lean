import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWideBase
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWideHB
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWideRun
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedScratch

/-! Transfer the D2 result to the outer launch with explicit scratch.
Program order covers the extra component writes. All other cells retain
the original per-address happens-before proof. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

variable {l : Launch Nat} {P : Params} {T : Nat} {hT : 2 ≤ T}
  {reach : ShmemReach} {w : CellWrites} {init : DistState}
  {sc : Schedule} {f : Config Nat} {r : Fin 2}

theorem project (run : Run (wide l) ((wide l).initial init) sc f) :
    ∃ t, Run l (l.initial init) sc t ∧ f = liftCfg t :=
  thin_run (s := l.initial init) run

theorem flight (port : ScanPort P) : FlightFree (launch port T hT reach w) := by
  intro s xs g path
  exact base_flight s xs g (old_run (cuts port) path)

theorem scratch_free {port : ScanPort P}
    (run : Run (launch port T hT reach w) ((launch port T hT reach w).initial init) sc f) :
    ScratchFree f.history :=
  base_free (old_run (cuts port) run)

private theorem write_cases {o : Occurrence} {q : Addr} (h : OccWrites (widen o) q) :
    OccWrites o q ∨ (q ∈ reserve o.owner ∧ o.program? = some o.owner) := by
  rcases h with ⟨a,rs,ws,eq,mem⟩ | ⟨x,k,m,eq,acc,ne⟩
  · cases o <;> cases eq
    rcases mem with old | extra
    · exact .inl (.inl ⟨_,_,_,rfl,old⟩)
    · exact .inr ⟨extra,rfl⟩
  · rw [widen_event] at eq
    exact .inl (.inr ⟨x,k,m,eq,acc,ne⟩)

private theorem arrival_program {h : History} {j : Nat}
    (first : FirstArrival h r j)
    (owned : ∀ o ∈ h, ∀ a, o.program? = some a → o.owner = a) :
    ∃ y, h[j]? = some y ∧ y.program? = some (cta r 0) := by
  have e := first.1
  cases eq : h[j]? with
  | none => rw [eq] at e; cases e
  | some o =>
    rw [eq] at e
    have mem := List.mem_of_getElem? eq
    refine ⟨o,rfl,?_⟩
    cases o with
    | segment => cases e
    | delivered => cases e
    | issued a x =>
      have own : x.actor = a := owned _ mem a rfl
      have act := congrArg Prod.fst (Option.some.inj e)
      exact congrArg some (own.symm.trans act)

theorem wide_contract (port : ScanPort P) (hp : D2Pre P init) :
    DataContract (wide (launch port T hT reach w)) P init := by
  intro xs u path d j first
  obtain ⟨v,run,rfl⟩ := project path
  have fst := (widen_arrival v.history j (r := d)).mp first
  obtain ⟨hb,tabs⟩ := (launch_correct port T hT reach w init hp).2.2.2 xs v run d j fst
  refine ⟨?_, fun eq => tabs (by simpa only [liftCfg,List.length_map] using eq)⟩
  rintro i q space ⟨o,pos,writes,who⟩
  change (v.history.map widen)[i]? = _ at pos
  rw [List.getElem?_map] at pos
  obtain ⟨x,hx,rfl⟩ := Option.map_eq_some_iff.mp pos
  simp only [liftCfg,widen_owner,widen_arrival] at who
  apply wide_hb (scratch_free run)
  rcases write_cases writes with prev | ⟨⟨_,rank,owner,addr⟩,prog⟩
  · exact hb i q space ⟨x,hx,prev,who⟩
  · have eq : rank = d.val := by rw [space] at addr; cases addr; rfl
    subst rank
    change x.owner = cta d 0 at owner
    rw [owner,ctaOf_cta] at who
    rcases who with bad | ⟨d',same,before⟩
    · cases bad
    have eq := congrArg ctaOf same
    simp only [ctaOf_cta,Option.some.injEq,Prod.mk.injEq] at eq
    obtain rfl := eq.1
    have lt : i < j := lt_of_not_ge (fun ge => before _ ge fst)
    have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P))
      (old_run (cuts port) run)
    obtain ⟨y,hy,py⟩ := arrival_program fst inv.owner
    exact .single ⟨x,y,hx,hy,lt,.inl ⟨_,prog.trans (congrArg some owner),py⟩⟩

theorem wide_correct (port : ScanPort P) (T : Nat) (hT : 2 ≤ T) (reach : ShmemReach)
    (w : CellWrites) (init : DistState) (hp : D2Pre P init) :
    let l := wide (launch port T hT reach w)
    ImplementsAll l init (Postcondition P init) ∧ Completes l init ∧
    CanCompleteFromEveryPrefix l init ∧ DataContract l P init := by
  obtain ⟨⟨⟨sound,drf,noFault⟩,post⟩,⟨sc,f,rn,co,safe⟩,live,-⟩ :=
    launch_correct port T hT reach w init hp
  have fr := flight port (T := T) (hT := hT) (reach := reach) (w := w)
  refine ⟨⟨⟨sound_wide sound (fun _ _ _ => project),?_,?_⟩,?_⟩,
    ⟨sc,liftCfg f,wide_run fr (.nil _) rn,co,wide_drf (scratch_free rn) safe⟩,
    ?_,wide_contract port hp⟩
  · intro xs u path
    obtain ⟨v,run,rfl⟩ := project path
    exact wide_drf (scratch_free run) (drf xs v run)
  · intro xs u path
    obtain ⟨v,run,rfl⟩ := project path
    exact wide_noFault fr run (noFault xs v run)
  · intro xs u path
    obtain ⟨v,run,rfl⟩ := project path
    exact post xs v run
  · intro xs u path
    obtain ⟨v,run,rfl⟩ := project path
    obtain ⟨ys,z,rest,done⟩ := live xs v run
    exact ⟨ys,liftCfg z,wide_run fr run rest,done⟩

#axiomsClean wide_contract
#axiomsClean wide_correct
end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
