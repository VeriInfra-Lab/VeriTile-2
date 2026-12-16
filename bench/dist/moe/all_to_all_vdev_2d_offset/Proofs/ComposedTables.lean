import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadHeadline

/-! Reads at the actual D2 scan and get cursors. No hypothesis on the initial
contents of out_splits, source_offset or local_split_offset. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

abbrev base (T : Nat) (hT : 2 ≤ T) (P : Params) (reach : ShmemReach) (w : CellWrites) :=
  d2Launch P (perThreadComp T hT P) reach w

variable {T : Nat} {hT : 2 ≤ T} {P : Params} {reach : ShmemReach} {w : CellWrites}
  {init : DistState} {sc : Schedule} {f : Config Nat} {r pid : Fin 2} {pc k : Nat}

def Cells (P : Params) (r : Fin 2) (k : Nat) (s : DistState) : Prop :=
  ReadsNat s (outSplitsCell r.val k) (P.route.outSplits P.inSplits r.val k) ∧
  ReadsNat s (srcOffCell r.val k) (P.route.srcOff P.inOff r.val k) ∧
  ReadsNat s (localOffCell r.val k) (P.localOff r.val k)

def Produced (P : Params) (r : Fin 2) (s : DistState) : Prop :=
  ∀ k < P.nsplits, ReadsNat s (outSplitsCell r.val k) (P.route.outSplits P.inSplits r.val k)

theorem ready_history
    (run : Run (base T hT P reach w) ((base T hT P reach w).initial init) sc f)
    (atPC : f.pc (cta r pid) = some (.ready pc)) :
    progEmits f.history (cta r pid) = flat ((ctaSteps P (perThreadComp T hT P) r pid).take pc) := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have hc := inv.cursor (cta r pid)
  rw [atPC] at hc
  obtain ⟨pl, hpl, -, h⟩ := hc
  rw [plan_cta] at hpl
  cases hpl
  exact h

/-- At the input of CTA 0's scan, every strided owner has finished the
exchange. This uses the derived second K11 order on both ranks. -/
theorem before_scan (precondition : D2Pre P init)
    (run : Run (base T hT P reach w) ((base T hT P reach w).initial init) sc f)
    (atPC : f.pc (cta r 0) = some (.ready 6)) :
    (∀ d (t : Fin T), ExDoneThr f d t) ∧ Produced P r f.mem := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have h6 : 6 ≤ (progEmits f.history (cta r 0)).length := by
    rw [ready_history run atPC, flat_perThread_take6]
  have done : ∀ d (t : Fin T), ExDoneThr f d t :=
    fun d t => exDoneThr_of_emits inv (k11_order_perThread precondition run h6 d t)
  refine ⟨done, ?_⟩
  intro j hj
  obtain ⟨d,t,-,owns⟩ := exWThread_owner_out (T := T) (by omega) (d := r) hj
  exact (perThread_memInv_run precondition run).tab.outs d t (done d t) r j hj owns

/-- A get cut follows CTA 0's six control emissions (none on CTA 1), its
first grid arrival and the acquire wait. -/
def GetAt (P : Params) (r pid : Fin 2) (pc k : Nat) : Prop :=
  ∃ i, pc = (if pid = 0 then 6 else 0) + 2 + i ∧ (P.tasks r pid)[i]? = some k

theorem before_get (precondition : D2Pre P init)
    (run : Run (base T hT P reach w) ((base T hT P reach w).initial init) sc f)
    (atPC : f.pc (cta r pid) = some (.ready pc)) (site : GetAt P r pid pc k) :
    Cells P r k f.mem := by
  obtain ⟨i, index, lookup⟩ := site
  have task := List.mem_of_getElem? lookup
  have hk := mem_tasks_lt task
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have tab := (perThread_memInv_run precondition run).tab
  have issued : (flat (pre (perThreadComp T hT P) r pid)).length + 2 ≤
      (progEmits f.history (cta r pid)).length := by
    rw [ready_history run atPC]
    refine le_trans ?_ (flat_take_mono (ctaSteps P (perThreadComp T hT P) r pid)
      (a := (if pid = 0 then 6 else 0) + 2) (b := pc) (by omega))
    by_cases h : pid = 0
    · subst pid; rfl
    · simp [ctaSteps, pre, h, mainSteps, flat, Step.emits, ev]
  obtain ⟨-, -, -, -, -, -, h7⟩ := arrived_of_wait_pt run issued
  obtain ⟨d,t,-,ho⟩ := exWThread_owner_out (T := T) (by omega) (d := r) hk
  obtain ⟨e,u,-,hs⟩ := exWThread_owner_src (T := T) (by omega) (d := r) hk
  have done : ∀ a (v : Fin T), ExDoneThr f a v :=
    fun a v => exDoneThr_of_emits inv (k11_order_perThread precondition run (d := r) (by omega) a v)
  refine ⟨tab.outs d t (done d t) r k hk ho,
    tab.srcs e u (done e u) r k hk hs ?_, tab.locs r ?_ k hk⟩
  · intro other hother
    have he := FixedPart.tasks_ne task hother
    subst other
    unfold WbDone
    rw [atPC]
    simp
  · unfold ScDonePT
    have := pos_ge inv r 0
    omega

def splits (r : Fin 2) (s : DistState) : Nat → Nat :=
  fun j => ((s.cell (outSplitsCell r.val j)).readAs .nat).getD 0

def Fits (P : Params) : Prop :=
  ∀ r : Fin 2, Route.exclScan (P.route.outSplits P.inSplits r.val) P.nsplits < 2 ^ 31

def InRange (P : Params) (r : Fin 2) (s : DistState) : Prop :=
  Route.exclScan (splits r s) P.nsplits < 2 ^ 31

theorem inRange_of_produced {P : Params} {r : Fin 2} {s : DistState}
    (fit : Fits P) (ready : Produced P r s) : InRange P r s := by
  unfold InRange
  rw [exclScan_congr (y := P.route.outSplits P.inSplits r.val)]
  · exact fit r
  · intro j hj
    unfold splits
    rw [show (s.cell _).readAs .nat = _ from ready j hj]
    rfl

theorem inRange_congr {P : Params} {r : Fin 2} {s t : DistState}
    (eq : DistState.AgreesOn (scanR P r) s t) : InRange P r s ↔ InRange P r t := by
  unfold InRange
  rw [exclScan_congr (x := splits r s) (y := splits r t) (k := P.nsplits) (fun j hj => by
    unfold splits
    rw [eq _ ⟨j,hj,rfl⟩])]

/-- Install only the scan outputs in the outer state's visible cells. -/
def copyOffsets (P : Params) (r : Fin 2) (s : DistState) (out : Nat → Nat) :=
  (calcSeg ⟨r.val,[0]⟩ (scanR P r) (scanW P r) (fun _ q => .of .nat (out q.offset))).run s

theorem copyOffsets_cell {s u : DistState} {out : Nat → Nat}
    (copied : copyOffsets P r s out = some u) (j : Nat) (hj : j < P.nsplits) :
    ReadsNat u (localOffCell r.val j) (out j) := by
  unfold copyOffsets calcSeg at copied
  cases copied
  have vis : ∀ q ∈ scanW P r, ViewName.Visible (.cta ⟨r.val,[0]⟩) q := by
    rintro q ⟨_,_,rfl⟩
    exact ViewName.visible_global _ _ _ _
  unfold ReadsNat
  rw [calcSeg_cell _ _ _ _ _ vis, if_pos (show localOffCell r.val j ∈ scanW P r from ⟨j,hj,rfl⟩)]
  rfl

theorem copyOffsets_eq {s : DistState} {out : Nat → Nat}
    (tab : ∀ j < P.nsplits, out j = Route.exclScan (splits r s) j) :
    copyOffsets P r s out = (scanSeg P r).run s := by
  have hm : calcMem ⟨r.val,[0]⟩ (scanW P r) (fun _ q => .of .nat (out q.offset)) s =
      calcMem ⟨r.val,[0]⟩ (scanW P r) (scanVal r) s := by
    funext name i
    unfold calcMem
    split
    · rename_i hw
      obtain ⟨j,hj,eq⟩ := hw
      rw [eq]
      simp only [localOffCell, tab j hj]
      rfl
    · rfl
  simp only [copyOffsets, scanSeg, calcSeg, hm]

#axiomsClean copyOffsets_cell
#axiomsClean copyOffsets_eq

#axiomsClean before_scan
#axiomsClean before_get

end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
