import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedGet

/-! Install the scan and the table-driven gets in the per-thread D2
launch. This module separates the scheduling proof from the implementation
of the scan segment. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

attribute [local instance] Classical.propDecidable

/-- A segment implementation of the flat scan. The readiness obligation
will be proved from the actual exchange, not added to the launch input. -/
structure ScanPort (P : Params) where
  exec : Fin 2 → DistState → Option DistState
  valid : Fin 2 → DistState → Prop
  ready : ∀ r s, Produced P r s → valid r s
  reads : ∀ r s t, DistState.AgreesOn (scanR P r) s t → (valid r s ↔ valid r t)
  spec : ∀ r s, exec r s = if valid r s then (scanSeg P r).run s else none

variable {P : Params} {T : Nat} {hT : 2 ≤ T} {reach : ShmemReach} {w : CellWrites}
  {r pid : Fin 2} {pc k : Nat} (port : ScanPort P)

def unchanged {l : Launch Nat} (h : SoundLaunch l) (a : Agent) (pc : Nat) :
    Cut a (l.program a) pc where
  exec := ((l.program a).segment pc).run
  next := (l.program a).next pc
  footprint := h.footprints a pc
  localNext := h.localNext a pc
  groups := h.groups a pc
  realize _ _ ok := ⟨ok, rfl⟩

theorem scan_site (r : Fin 2) :
    ((base T hT P reach w).program (cta r 0)).segment 6 = scanSeg P r := by
  rw [base, pt_seg_cta]
  rfl

theorem base_sound (T : Nat) (hT : 2 ≤ T) (P : Params) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (base T hT P reach w) :=
  d2_sound P _ (perThread_sound T hT P) reach w

def scanCut (r : Fin 2) :
    Cut (cta r 0) ((base T hT P reach w).program (cta r 0)) 6 where
  exec := port.exec r
  next := ((base T hT P reach w).program (cta r 0)).next 6
  groups := (base_sound T hT P reach w).groups _ _
  localNext := (base_sound T hT P reach w).localNext _ _
  footprint := by
    rw [scan_site]
    exact checked_sound _ (scanSeg_sound P r) (port.valid r) _ (port.reads r) (port.spec r)
  realize := by
    intro s t ok
    rw [port.spec] at ok
    split at ok
    · rw [scan_site]; exact ⟨ok, rfl⟩
    · cases ok

def ctaCut (r pid : Fin 2) (pc : Nat) :
    Cut (cta r pid) ((base T hT P reach w).program (cta r pid)) pc :=
  if hg : ∃ k, GetAt P r pid pc k then getCut hg.choose_spec
  else if hs : pid = 0 ∧ pc = 6 then
    by obtain ⟨rfl,rfl⟩ := hs; exact scanCut port r
  else unchanged (base_sound T hT P reach w) _ _

def cuts : Cuts (base T hT P reach w) := fun a pc =>
  if h : ∃ rp : Fin 2 × Fin 2, a = cta rp.1 rp.2 then
    by rw [h.choose_spec]; exact ctaCut port h.choose.1 h.choose.2 pc
  else unchanged (base_sound T hT P reach w) _ _

theorem cut_cta :
    cuts (T := T) (hT := hT) (reach := reach) (w := w) port (cta r pid) pc =
      ctaCut port r pid pc := by
  have h : ∃ rp : Fin 2 × Fin 2, cta r pid = cta rp.1 rp.2 := ⟨(r,pid),rfl⟩
  unfold cuts
  rw [dif_pos h]
  have e := congrArg ctaOf h.choose_spec
  simp only [ctaOf_cta, Option.some.injEq, Prod.mk.eta] at e
  generalize_proofs hcast
  revert hcast
  rw [← e]
  intro
  rfl

theorem enabled {init} (precondition : D2Pre P init) :
    Enabled (cuts (T := T) (hT := hT) (reach := reach) (w := w) port) init := by
  intro sc f run a i atPC
  by_cases active : ∃ rp : Fin 2 × Fin 2, a = cta rp.1 rp.2
  · obtain ⟨⟨d,p⟩,rfl⟩ := active
    rw [cut_cta]
    unfold ctaCut
    split
    · rename_i hg
      have ok := before_get precondition run atPC hg.choose_spec
      change (if Cells P d hg.choose f.mem then some f.mem else none) = _
      rw [if_pos ok, get_seg hg.choose_spec]
      rfl
    · split
      · rename_i hs
        have pe : p = 0 := hs.1
        have ie : i = 6 := hs.2
        subst p i
        cases hs
        have ready := port.ready d _ (before_scan precondition run atPC).2
        change port.exec d f.mem = _
        rw [port.spec, if_pos ready, scan_site]
      · rfl
  · rw [cuts, dif_neg active]; rfl

def launch (T : Nat) (hT : 2 ≤ T) (reach : ShmemReach) (w : CellWrites) :=
  install (base T hT P reach w) (cuts port)

theorem at_scan (s : DistState) :
    (((launch port T hT reach w).program (cta r 0)).segment 6).run s = port.exec r s := by
  have hn : ¬ ∃ k, GetAt P r 0 6 k := by
    rintro ⟨_,_,h,_⟩
    simp at h
    omega
  change (cuts port (T := T) (hT := hT) (reach := reach) (w := w) (cta r 0) 6).exec s = _
  rw [cut_cta, ctaCut, dif_neg hn, dif_pos (show (0 : Fin 2) = 0 ∧ (6 : Nat) = 6 from ⟨rfl,rfl⟩)]
  rfl

theorem at_get (site : GetAt P r pid pc k) (s : DistState) :
    ((launch port T hT reach w).program (cta r pid)).next pc s =
      .emitGroup (emitE (cta r pid) (.initiate (fromCells (P.route.taskPeer k) r pid k s)))
        [] (fun _ => pc + 1) := by
  have h : ∃ j, GetAt P r pid pc j := ⟨k,site⟩
  change (cuts port (T := T) (hT := hT) (reach := reach) (w := w) (cta r pid) pc).next s = _
  rw [cut_cta, ctaCut, dif_pos h]
  have same : h.choose = k := by
    obtain ⟨i,hi,ei⟩ := h.choose_spec
    obtain ⟨j,hj,ej⟩ := site
    obtain rfl : i = j := by omega
    exact Option.some.inj (ei.symm.trans ej)
  change Next.emitGroup (emitE (cta r pid)
    (.initiate (fromCells (P.route.taskPeer h.choose) r pid h.choose s))) [] (fun _ => pc + 1) = _
  rw [same]

/-- The two runs use the same choices, configurations and histories. -/
theorem runs_iff {init} (precondition : D2Pre P init) (sc : Schedule) (f : Config Nat) :
    Run (launch port T hT reach w) ((launch port T hT reach w).initial init) sc f ↔
    Run (base T hT P reach w) ((base T hT P reach w).initial init) sc f :=
  ⟨old_run (cuts port), new_run (cuts port) (enabled port precondition) (.nil _)⟩

theorem launch_correct (T : Nat) (hT : 2 ≤ T) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hp : D2Pre P init) :
    let l := launch port T hT reach w
    ImplementsAll l init (Postcondition P init) ∧ Completes l init ∧
    CanCompleteFromEveryPrefix l init ∧ DataContract l P init := by
  obtain ⟨⟨hs,post⟩,⟨sc,f,run,done,drf⟩,live,contract⟩ :=
    perThread_headline T hT P reach w init hp
  have dom := enabled (T := T) (hT := hT) (reach := reach) (w := w) port hp
  refine ⟨⟨safe _ dom hs,fun xs g path => post xs g (old_run _ path)⟩,
    ⟨sc,f,new_run _ dom (.nil _) run,done,drf⟩,?_,fun xs g path => contract xs g (old_run _ path)⟩
  intro xs g path
  have prior := old_run (cuts port) path
  obtain ⟨ys,z,steps,complete⟩ := live xs g prior
  exact ⟨ys,z,new_run _ dom prior steps,complete⟩

#axiomsClean at_get
#axiomsClean at_scan
#axiomsClean launch_correct
end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
