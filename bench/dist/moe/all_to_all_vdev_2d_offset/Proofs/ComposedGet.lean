import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedStep
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedTables

/-! D2:286–291. Evaluate the three loads at the get cut, before the
emission becomes pending. Only the task's source rank comes from the route.
The segment checks consistency with the original plan. The before_get
theorem discharges that check on every reachable prefix. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

attribute [local instance] Classical.propDecidable

theorem checked_sound (sg : Segment) (hs : sg.FootprintSound)
    (ok : DistState → Prop) (exec : DistState → Option DistState)
    (congr : ∀ s t, DistState.AgreesOn (sg.reads s) s t → (ok s ↔ ok t))
    (eq : ∀ s, exec s = if ok s then sg.run s else none) :
    {sg with run := exec}.FootprintSound := by
  have good : ∀ s t, exec s = some t → ok s ∧ sg.run s = some t := by
    intro s t he
    rw [eq] at he
    split at he
    · exact ⟨by assumption, he⟩
    · cases he
  refine ⟨fun s t h => hs.frame s t (good s t h).2,
    fun s t h => hs.confined s t (good s t h).2, ?_⟩
  intro s t he hl
  obtain ⟨hR,hW,h⟩ := hs.reads_determine s t he hl
  refine ⟨hR,hW,?_⟩
  intro s' run
  obtain ⟨valid,old⟩ := good s s' run
  obtain ⟨t',e,a,b⟩ := h s' old
  exact ⟨t', (eq t).trans ((if_pos ((congr s t he).mp valid)).trans e), a, b⟩

def getReads (r : Fin 2) (k : Nat) : Set Addr :=
  {outSplitsCell r.val k, srcOffCell r.val k, localOffCell r.val k}

def loadNat (s : DistState) (q : Addr) : Nat := ((s.cell q).readAs .nat).getD 0

def fromCells (peer : Nat) (r pid : Fin 2) (k : Nat) (s : DistState) : Transfer :=
  let rows := List.range (loadNat s (outSplitsCell r.val k))
  let src := loadNat s (srcOffCell r.val k)
  let dst := loadNat s (localOffCell r.val k)
  ⟨rows.map (fun i => sendCell peer (src + i)),
   rows.map (fun i => recvCell r.val (dst + i)), Bool.true,
   some ⟨.delivered (cta r pid), .add, 1, .shmem .release⟩⟩

variable {P : Params} {r pid : Fin 2} {pc k : Nat}

theorem fromCells_eq {s} (h : Cells P r k s) :
    fromCells (P.route.taskPeer k) r pid k s = getT P r pid k := by
  obtain ⟨a,b,c⟩ := h
  unfold ReadsNat at a b c
  simp only [fromCells, loadNat, a, b, c, Option.getD_some, getT]

theorem cells_congr {s t : DistState} (h : DistState.AgreesOn (getReads r k) s t) :
    (Cells P r k s ↔ Cells P r k t) ∧
    ∀ peer pid, fromCells peer r pid k s = fromCells peer r pid k t := by
  have a := h (outSplitsCell r.val k) (by simp [getReads])
  have b := h (srcOffCell r.val k) (by simp [getReads])
  have c := h (localOffCell r.val k) (by simp [getReads])
  simp only [Cells, ReadsNat, fromCells, loadNat, a, b, c, iff_self, forall_const, and_self]

variable {T : Nat} {hT : 2 ≤ T} {reach : ShmemReach} {w : CellWrites}

theorem get_site (site : GetAt P r pid pc k) :
    (ctaSteps P (perThreadComp T hT P) r pid)[pc]? =
      some ⟨readOnlySeg (cta r pid) (getReads r k),
        emitE (cta r pid) (.initiate (getT P r pid k)), []⟩ := by
  obtain ⟨i,index,lookup⟩ := site
  have len : (pre (perThreadComp T hT P) r pid).length = (if pid = 0 then 6 else 0) := by
    by_cases h : pid = 0 <;> simp [pre,h,perThreadComp,len_perThreadCta0]
  rw [ctaSteps, List.getElem?_append_right (by omega),
      show pc - (pre (perThreadComp T hT P) r pid).length = i+2 by omega]
  have lt := (List.getElem?_eq_some_iff.mp lookup).1
  simp only [mainSteps, List.getElem?_cons_succ]
  rw [List.getElem?_append_left (show i < (getSteps P r pid).length by simpa [getSteps])]
  simp only [getSteps, List.getElem?_map, lookup, Option.map_some, getReads]

theorem get_seg (site : GetAt P r pid pc k) :
    ((base T hT P reach w).program (cta r pid)).segment pc =
      readOnlySeg (cta r pid) (getReads r k) := by
  rw [base, pt_seg_cta]
  simp only [segAt, get_site site]

theorem get_next (site : GetAt P r pid pc k) (s : DistState) :
    ((base T hT P reach w).program (cta r pid)).next pc s =
      .emitGroup (emitE (cta r pid) (.initiate (getT P r pid k))) [] (fun _ => pc + 1) := by
  simp only [base, d2Launch, planLaunch, plan_cta]
  change (match (ctaSteps P (perThreadComp T hT P) r pid)[pc]? with
    | some st => Next.emitGroup st.head st.tail (fun _ => pc + 1)
    | none => Next.finish) = _
  rw [get_site site]

def getCut (site : GetAt P r pid pc k) :
    Cut (cta r pid) ((base T hT P reach w).program (cta r pid)) pc where
  exec s := if Cells P r k s then some s else none
  next s := .emitGroup (emitE (cta r pid)
    (.initiate (fromCells (P.route.taskPeer k) r pid k s))) [] (fun _ => pc + 1)
  footprint := by
    apply checked_sound _ (d2_sound P _ (perThread_sound T hT P) reach w |>.footprints _ _)
      (Cells P r k)
    · intro s t h
      rw [get_seg site] at h
      exact (cells_congr h).1
    · intro s; rw [get_seg site]; rfl
  localNext := by
    intro s t h _
    rw [get_seg site] at h
    rw [(cells_congr (P := P) h).2]
  groups := by
    intro s h t cont eq
    cases eq
    refine ⟨.inl rfl, ?_⟩
    intro x hx
    simp only [List.mem_singleton] at hx
    subst x
    simp [emitE, cta, Agent.within, Agent.cta?]
  realize := by
    intro s t e
    split at e
    · rename_i h
      rw [get_seg site, get_next site, fromCells_eq h]
      exact ⟨e,rfl⟩
    · cases e

#axiomsClean get_site
#axiomsClean fromCells_eq
end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
