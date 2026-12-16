import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWide
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedTrace

/-! Reserving the scratch region preserves sound footprints and the
observable event order. Scratch writes before the first arrival are ordered
by their CTA's own program. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

variable {l : Launch Nat} {P : Params} {T : Nat} {hT : 2 ≤ T}
  {reach : ShmemReach} {w : CellWrites} {init : DistState}
  {sc : Schedule} {f : Config Nat} {r : Fin 2}

theorem wide_footprint (h : SoundLaunch l) (a : Agent) (i : Nat) :
    (((wide l).program a).segment i).FootprintSound := by
  let sg := (l.program a).segment i
  have ok : sg.FootprintSound := h.footprints _ _
  refine ⟨fun s u mv p hp => ok.frame s u mv p (fun e => hp (.inl e)),ok.confined,?_⟩
  intro s t agree same
  obtain ⟨rs,ws,det⟩ := ok.reads_determine s t (fun q hq => agree q (.inl hq)) same
  refine ⟨congrArg (· ∪ reserve a) rs,congrArg (· ∪ reserve a) ws,?_⟩
  intro u mv
  obtain ⟨v,mv',cells,loc⟩ := det u mv
  refine ⟨v,mv',?_,loc⟩
  intro q hq
  by_cases hit : q ∈ sg.writes s
  · exact cells q hit
  · have keep := (show q ∈ sg.writes s ∨ q ∈ reserve a from hq).resolve_left hit
    exact (ok.frame s u mv q hit).trans ((agree q (.inr keep)).trans
      (ok.frame t v mv' q (by rw [ws]; exact hit)).symm)

theorem sound_wide (h : SoundLaunch l)
    (back : ∀ s xs u, Run (wide l) ((wide l).initial s) xs u →
      ∃ t, Run l (l.initial s) xs t ∧ u = liftCfg t) : SoundLaunch (wide l) where
  localNext a i s t eq := h.localNext a i s t (fun q hq => eq q (.inl hq))
  footprints := wide_footprint h
  pidLength := h.pidLength
  groups := h.groups
  nestedPath := by
    intro s xs u run x hx y hy a px py
    obtain ⟨v,path,rfl⟩ := back _ _ _ run
    obtain ⟨x,hx0,rfl⟩ := List.mem_map.mp hx
    obtain ⟨y,hy0,rfl⟩ := List.mem_map.mp hy
    rw [widen_prog] at px py
    rw [widen_owner,widen_owner]
    exact h.nestedPath _ _ _ path x hx0 y hy0 a px py
  uniqueThreadPath := by
    intro s xs u run x hx y hy c g t ox oy a b px py
    obtain ⟨v,path,rfl⟩ := back _ _ _ run
    obtain ⟨x,hx0,rfl⟩ := List.mem_map.mp hx
    obtain ⟨y,hy0,rfl⟩ := List.mem_map.mp hy
    rw [widen_prog] at px py
    rw [widen_owner] at ox oy
    exact h.uniqueThreadPath _ _ _ path x hx0 y hy0 c g t ox oy a b px py
  rosters := by
    intro s xs u run
    obtain ⟨v,path,rfl⟩ := back _ _ _ run
    change RosterDiscipline l (liftMachine v.toMachine).trace
    rw [lift_trace]
    exact h.rosters _ _ _ path

@[simp] theorem widen_emits (h : History) (a : Agent) :
    progEmits (h.map widen) a = progEmits h a := by
  induction h with
  | nil => rfl
  | cons o tail ih =>
    rw [List.map_cons, ← List.singleton_append, progEmits_append, ih,
        ← List.singleton_append (x := o), progEmits_append]
    cases o <;> rfl

@[simp] theorem widen_arrival (h : History) (i : Nat) :
    FirstArrival (h.map widen) r i ↔ FirstArrival h r i := by
  have e (j : Nat) : ((h.map widen)[j]? >>= Occurrence.event?) =
      (h[j]? >>= Occurrence.event?) := by
    rw [List.getElem?_map]; cases h[j]? <;> simp
  simp only [FirstArrival,e]

theorem scan_footprint (port : ScanPort P) (r : Fin 2) (s : DistState) :
    let l := wide (launch port T hT reach w)
    let seg := (l.program (cta r 0)).segment 6
    seg.reads s = scanR P r ∪ reserve (cta r 0) ∧
    seg.writes s = scanW P r ∪ reserve (cta r 0) := by
  dsimp only [wide, launch, install]
  rw [scan_site]
  exact ⟨rfl,rfl⟩

#axiomsClean sound_wide
#axiomsClean scan_footprint
end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
