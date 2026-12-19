import bench.tilelang.moe.all_to_all_vdev_2d_offset_proof.Model

/-!
# K-M.20 (#285): TileScale `all_to_all_vdev_2d_offset` — Ghost-PC Invariant & Exact Step Budget

Defines the reachable-state invariant `RunInv P init c` for `tsLaunch P w` (`normalCfg`),
using a ghost PC map `g : Fin W → Fin 2 → Option (TSPC × Bool)` so that:
1. Every memory milestone (`exSplitCount`, `exOffCount`, `metaRelCount`, `metaWaitCount`,
   `scanCount`, `gridArr0Done`, `gridWait0Done`, `pullDone`, `gridArr1Done`, `gridWait1Done`,
   `wbCount`, `compRelCount`, `compWaitCount`) is a pure function of `Option (TSPC × Bool)`
   invariant under `segment` transitions (`(pc, false) ↦ (pc, true)` and `(.done, false) ↦ none`).
2. `totalBudget P g` is an exact step-count measure that decreases by 1 on every S4 `step` and
   reaches `0` iff `Complete c`, giving a closed-form step bound `tsStepBound P`.
3. `AccessTag` classifies every recorded memory access in `c.history`, supplying pure
   `po` + `SyncEdge.hb_of_readsFrom` chains (zero `CountingEdge`s) for `DRF`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart

/-! ## 1. Ghost PC map, cursor decoding, and phase ranks -/

/-- Ghost state per CTA: `some (pc, false)` = `.ready pc`, `some (pc, true)` = `.waiting` on
`tsStepNext`'s emission for `pc`, `none` = finished (`c.pc = none`). -/
abbrev GhostMap (W : Nat) := Fin W → Fin 2 → Option (TSPC × Bool)

/-- Decode a ghost entry into its concrete `Option (Cursor TSPC)`. -/
def ghostCursor {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) :
    Option (TSPC × Bool) → Option (Cursor TSPC)
  | some (pc, Bool.false) => some (.ready pc)
  | some (pc, Bool.true) => (tsStepNext P normalCfg r pid pc).cursor
  | none => none

/-- Coarse monotonic phase rank (0..12) of each `TSPC` state. -/
def pcPhaseRank : TSPC → Nat
  | .exLoadSplit _ | .exLoadOff _ _ | .exStoreSplit _ _ _ | .exStoreOff _ _ => 0
  | .metaRel _ => 1
  | .metaWait _ => 2
  | .scanLoad _ _ | .scanStore _ _ _ => 3
  | .gridArr0 => 4
  | .gridWait0 => 5
  | .pullLoadSplit _ | .pullLoadSrcOff _ _ | .pullLoadLocalOff _ _ _
  | .pullRowLoad _ _ _ _ _ | .pullRowStore _ _ _ _ _ _ => 6
  | .gridArr1 => 7
  | .gridWait1 => 8
  | .wbLoad _ | .wbStore _ _ => 9
  | .compRel _ => 10
  | .compWait _ => 11
  | .done => 12

def ghostRank : Option (TSPC × Bool) → Nat
  | some (pc, _) => pcPhaseRank pc
  | none => 12

/-! ## 2. Named milestone emissions -/

def metaRelEmit {W : Nat} (s d : Fin W) : Emission :=
  ⟨cta s 0, .access .store (metaFlagCell d.val s.val) (.atomic .sys .release), .store (.of .nat 1)⟩

def metaWaitEmit {W : Nat} (d s : Fin W) : Emission :=
  ⟨cta d 0, .wait (.word (metaFlagCell d.val s.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩

def gridArrEmit {W : Nat} (r : Fin W) (pid : Fin 2) (b : Nat) : Emission :=
  ⟨cta r pid, .access .update (gridBarCell r.val b) (.atomic .gpu .release), .update addOne⟩

def gridWaitEmit {W : Nat} (r : Fin W) (pid : Fin 2) (b : Nat) : Emission :=
  ⟨cta r pid, .wait (.word (gridBarCell r.val b)) .eq 2 (.atomic .gpu .acquire), .noValue⟩

def compRelEmit {W : Nat} (s d : Fin W) : Emission :=
  ⟨cta s 0, .access .store (compFlagCell d.val s.val) (.atomic .sys .release), .store (.of .nat 1)⟩

def compWaitEmit {W : Nat} (d s : Fin W) : Emission :=
  ⟨cta d 0, .wait (.word (compFlagCell d.val s.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩

/-! ## 3. Pure milestone progress predicates (invariant under `segment` steps) -/

def exSplitCount {W : Nat} (P : Params W) : Option (TSPC × Bool) → Nat
  | some (.exLoadSplit idx, _) | some (.exLoadOff idx _, _) | some (.exStoreSplit idx _ _, _) => idx
  | some (.exStoreOff idx _, _) => idx + 1
  | _ => P.nsplits

def exOffCount {W : Nat} (P : Params W) : Option (TSPC × Bool) → Nat
  | some (.exLoadSplit idx, _) | some (.exLoadOff idx _, _)
  | some (.exStoreSplit idx _ _, _) | some (.exStoreOff idx _, _) => idx
  | _ => P.nsplits

def metaRelCount (W : Nat) : Option (TSPC × Bool) → Nat
  | some (.metaRel peer, _) => peer
  | g => if ghostRank g < 1 then 0 else W

def metaWaitCount (W : Nat) : Option (TSPC × Bool) → Nat
  | some (.metaWait peer, _) => peer
  | g => if ghostRank g < 2 then 0 else W

def scanCount {W : Nat} (P : Params W) : Option (TSPC × Bool) → Nat
  | some (.scanLoad k _, _) | some (.scanStore k _ _, _) => k
  | g => if ghostRank g < 3 then 0 else P.nsplits

def gridArr0Done (g : Option (TSPC × Bool)) : Bool := decide (5 ≤ ghostRank g)
def gridWait0Done (g : Option (TSPC × Bool)) : Bool := decide (6 ≤ ghostRank g)

def pullRowDone (tIdx i : Nat) : Option (TSPC × Bool) → Prop
  | some (.pullLoadSplit t, _) | some (.pullLoadSrcOff t _, _) | some (.pullLoadLocalOff t _ _, _) =>
      tIdx < t
  | some (.pullRowLoad t _ _ _ j, _) | some (.pullRowStore t _ _ _ j _, _) =>
      tIdx < t ∨ (tIdx = t ∧ i < j)
  | g => 7 ≤ ghostRank g

def gridArr1Done (g : Option (TSPC × Bool)) : Bool := decide (8 ≤ ghostRank g)
def gridWait1Done (g : Option (TSPC × Bool)) : Bool := decide (9 ≤ ghostRank g)

def wbCount {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) : Option (TSPC × Bool) → Nat
  | some (.wbLoad t, _) | some (.wbStore t _, _) => t
  | g => if ghostRank g < 9 then 0 else (P.tasks r pid).length

def compRelCount (W : Nat) : Option (TSPC × Bool) → Nat
  | some (.compRel peer, _) => peer
  | g => if ghostRank g < 10 then 0 else W

def compWaitCount (W : Nat) : Option (TSPC × Bool) → Nat
  | some (.compWait peer, _) => peer
  | g => if ghostRank g < 11 then 0 else W

/-! ## 4. Well-typedness of `TSPC` payloads (`ValidPC`) -/

def ValidPC {W : Nat} (P : Params W) (init : DistState) (r : Fin W) (pid : Fin 2) : TSPC → Prop
  | .exLoadSplit idx => pid.val = 0 ∧ idx < P.nsplits
  | .exLoadOff idx sVal =>
      pid.val = 0 ∧ idx < P.nsplits ∧ sVal = P.inSplits r.val (P.route.exLd r.val idx)
  | .exStoreSplit idx sVal oVal =>
      pid.val = 0 ∧ idx < P.nsplits ∧
      sVal = P.inSplits r.val (P.route.exLd r.val idx) ∧
      oVal = P.inOff r.val (P.route.exLd r.val idx)
  | .exStoreOff idx oVal =>
      pid.val = 0 ∧ idx < P.nsplits ∧ oVal = P.inOff r.val (P.route.exLd r.val idx)
  | .metaRel peer => pid.val = 0 ∧ peer < W
  | .metaWait peer => pid.val = 0 ∧ peer < W
  | .scanLoad k acc => pid.val = 0 ∧ k < P.nsplits ∧ acc = P.localOff r.val k
  | .scanStore k acc nextAcc =>
      pid.val = 0 ∧ k < P.nsplits ∧ acc = P.localOff r.val k ∧ nextAcc = P.localOff r.val (k + 1)
  | .gridArr0 => True
  | .gridWait0 => True
  | .pullLoadSplit tIdx => tIdx < (P.tasks r pid).length
  | .pullLoadSrcOff tIdx cnt =>
      tIdx < (P.tasks r pid).length ∧
      cnt = P.route.outSplits P.inSplits r.val ((P.tasks r pid).getD tIdx 0)
  | .pullLoadLocalOff tIdx cnt srcOff =>
      tIdx < (P.tasks r pid).length ∧
      cnt = P.route.outSplits P.inSplits r.val ((P.tasks r pid).getD tIdx 0) ∧
      srcOff = P.route.srcOff P.inOff r.val ((P.tasks r pid).getD tIdx 0)
  | .pullRowLoad tIdx cnt srcOff localOff i =>
      tIdx < (P.tasks r pid).length ∧
      let k := (P.tasks r pid).getD tIdx 0
      cnt = P.route.outSplits P.inSplits r.val k ∧
      srcOff = P.route.srcOff P.inOff r.val k ∧
      localOff = P.localOff r.val k ∧
      i < cnt
  | .pullRowStore tIdx cnt srcOff localOff i val =>
      tIdx < (P.tasks r pid).length ∧
      let k := (P.tasks r pid).getD tIdx 0
      cnt = P.route.outSplits P.inSplits r.val k ∧
      srcOff = P.route.srcOff P.inOff r.val k ∧
      localOff = P.localOff r.val k ∧
      i < cnt ∧
      val = init.cell (sendCell (P.route.taskPeer k) (srcOff + i))
  | .gridArr1 => True
  | .gridWait1 => True
  | .wbLoad tIdx => tIdx < (P.tasks r pid).length
  | .wbStore tIdx val =>
      tIdx < (P.tasks r pid).length ∧
      val = .of .nat (P.localOff r.val ((P.tasks r pid).getD tIdx 0))
  | .compRel peer => pid.val = 0 ∧ peer < W
  | .compWait peer => pid.val = 0 ∧ peer < W
  | .done => True

def ValidGhost {W : Nat} (P : Params W) (init : DistState) (r : Fin W) (pid : Fin 2) :
    Option (TSPC × Bool) → Prop
  | some (pc, Bool.false) => ValidPC P init r pid pc
  | some (pc, Bool.true) => ValidPC P init r pid pc ∧ pc ≠ .done
  | none => True

/-! ## 5. Exact remaining step budget (`totalBudget`) -/

/-- Remaining steps for Phase 4 Loop 1 tasks starting at index `tIdx`. -/
def restPullSteps {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) (tIdx : Nat) : Nat :=
  ((P.tasks r pid).drop tIdx).foldl
    (fun acc k => acc + (6 + 4 * P.route.outSplits P.inSplits r.val k)) 0

theorem restPullSteps_eq_zero {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) {tIdx : Nat}
    (h : (P.tasks r pid).length ≤ tIdx) : restPullSteps P r pid tIdx = 0 := by
  unfold restPullSteps
  rw [List.drop_eq_nil_of_le h]; rfl

private theorem foldl_add_shift {α : Type} (f : α → Nat) (l : List α) (a : Nat) :
    l.foldl (fun acc x => acc + f x) a = a + l.foldl (fun acc x => acc + f x) 0 := by
  induction l generalizing a with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [ih (a + f x), ih (f x), Nat.add_assoc]

theorem restPullSteps_cons {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) {tIdx : Nat}
    (hlt : tIdx < (P.tasks r pid).length) :
    restPullSteps P r pid tIdx =
      (6 + 4 * P.route.outSplits P.inSplits r.val ((P.tasks r pid).getD tIdx 0)) +
      restPullSteps P r pid (tIdx + 1) := by
  unfold restPullSteps
  have hdrop : (P.tasks r pid).drop tIdx =
      ((P.tasks r pid).getD tIdx 0) :: (P.tasks r pid).drop (tIdx + 1) := by
    have hget : (P.tasks r pid).getD tIdx 0 = (P.tasks r pid)[tIdx] := by
      simp [List.getD_eq_getElem?_getD, hlt]
    rw [hget]
    exact List.drop_eq_getElem_cons hlt
  rw [hdrop, List.foldl_cons, Nat.zero_add]
  exact foldl_add_shift _ _ _

/-- Remaining steps after Loop 1 (`gridArr1`, `gridWait1`, Loop 2 `cw`, `comp_flags`, `done`). -/
def tailAfterPull {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) : Nat :=
  4 + 4 * (P.tasks r pid).length + (if pid.val = 0 then 4 * W + 1 else 1)

/-- Remaining steps starting at `.ready pc`. -/
def pcRem {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) : TSPC → Nat
  | .done => 1
  | .compWait peer => 2 * (W - peer) + 1
  | .compRel peer => 2 * (W - peer) + 2 * W + 1
  | .wbStore tIdx _ =>
      2 + 4 * ((P.tasks r pid).length - (tIdx + 1)) + (if pid.val = 0 then 4 * W + 1 else 1)
  | .wbLoad tIdx =>
      4 + 4 * ((P.tasks r pid).length - (tIdx + 1)) + (if pid.val = 0 then 4 * W + 1 else 1)
  | .gridWait1 =>
      2 + 4 * (P.tasks r pid).length + (if pid.val = 0 then 4 * W + 1 else 1)
  | .gridArr1 => tailAfterPull P r pid
  | .pullRowStore tIdx cnt _ _ i _ =>
      2 + 4 * (cnt - (i + 1)) + restPullSteps P r pid (tIdx + 1) + tailAfterPull P r pid
  | .pullRowLoad tIdx cnt _ _ i =>
      4 + 4 * (cnt - (i + 1)) + restPullSteps P r pid (tIdx + 1) + tailAfterPull P r pid
  | .pullLoadLocalOff tIdx cnt _ =>
      2 + 4 * cnt + restPullSteps P r pid (tIdx + 1) + tailAfterPull P r pid
  | .pullLoadSrcOff tIdx cnt =>
      4 + 4 * cnt + restPullSteps P r pid (tIdx + 1) + tailAfterPull P r pid
  | .pullLoadSplit tIdx =>
      6 + 4 * P.route.outSplits P.inSplits r.val ((P.tasks r pid).getD tIdx 0) +
      restPullSteps P r pid (tIdx + 1) + tailAfterPull P r pid
  | .gridWait0 => 2 + restPullSteps P r pid 0 + tailAfterPull P r pid
  | .gridArr0 => 4 + restPullSteps P r pid 0 + tailAfterPull P r pid
  | .scanStore k _ _ =>
      2 + 4 * (P.nsplits - (k + 1)) + 4 + restPullSteps P r pid 0 + tailAfterPull P r pid
  | .scanLoad k _ =>
      4 + 4 * (P.nsplits - (k + 1)) + 4 + restPullSteps P r pid 0 + tailAfterPull P r pid
  | .metaWait peer =>
      2 * (W - peer) + 4 * P.nsplits + 4 + restPullSteps P r pid 0 + tailAfterPull P r pid
  | .metaRel peer =>
      2 * (W - peer) + 2 * W + 4 * P.nsplits + 4 + restPullSteps P r pid 0 + tailAfterPull P r pid
  | .exStoreOff idx _ =>
      2 + 8 * (P.nsplits - (idx + 1)) + 4 * W + 4 * P.nsplits + 4 +
      restPullSteps P r pid 0 + tailAfterPull P r pid
  | .exStoreSplit idx _ _ =>
      4 + 8 * (P.nsplits - (idx + 1)) + 4 * W + 4 * P.nsplits + 4 +
      restPullSteps P r pid 0 + tailAfterPull P r pid
  | .exLoadOff idx _ =>
      6 + 8 * (P.nsplits - (idx + 1)) + 4 * W + 4 * P.nsplits + 4 +
      restPullSteps P r pid 0 + tailAfterPull P r pid
  | .exLoadSplit idx =>
      8 + 8 * (P.nsplits - (idx + 1)) + 4 * W + 4 * P.nsplits + 4 +
      restPullSteps P r pid 0 + tailAfterPull P r pid

theorem pcRem_ge_two {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2)
    {pc : TSPC} {init : DistState} (hv : ValidPC P init r pid pc) (hne : pc ≠ .done) :
    2 ≤ pcRem P r pid pc := by
  cases pc with
  | done => exact (hne rfl).elim
  | compWait peer => simp only [ValidPC] at hv; simp only [pcRem]; omega
  | compRel peer => simp only [ValidPC] at hv; simp only [pcRem]; omega
  | metaWait peer => simp only [ValidPC] at hv; simp only [pcRem]; omega
  | metaRel peer => simp only [ValidPC] at hv; simp only [pcRem]; omega
  | _ => simp only [pcRem, tailAfterPull]; omega

def ghostBudget {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2) : Option (TSPC × Bool) → Nat
  | none => 0
  | some (pc, Bool.false) => pcRem P r pid pc
  | some (pc, Bool.true) => pcRem P r pid pc - 1

def totalBudget {W : Nat} (P : Params W) (g : GhostMap W) : Nat :=
  Finset.univ.sum fun r : Fin W =>
    ghostBudget P r 0 (g r 0) + ghostBudget P r 1 (g r 1)

/-- Exact closed-form total step count of any complete run of `tsLaunch P w`. -/
def tsStepBound {W : Nat} (P : Params W) : Nat :=
  totalBudget P (fun r pid => some (tsStartPC P r pid, Bool.false))

/-! ## 6. Access classification for `DRF` (`AccessTag`) -/

/-- Classification of every memory access recorded in `c.history` of `tsLaunch P w`. -/
inductive AccessTag {W : Nat} (P : Params W) (h : History) (i : Nat) (occ : Occurrence)
    (addr : Addr) (ak : AccessKind) (m : Mode) : Prop where
  | inRead (r : Fin W) (k : Nat) (ha : addr = inSplitsCell r.val k ∨ addr = inOffCell r.val k)
      (hak : ak = .load) (hm : m = .plain)
  | sendRead (r idx : Nat) (ha : addr = sendCell r idx) (hak : ak = .load) (hm : m = .plain)
  | metaFlag (d s : Fin W) (ha : addr = metaFlagCell d.val s.val)
      (hm : m = .atomic .sys (if ak.writes then .release else .acquire))
  | compFlag (d s : Fin W) (ha : addr = compFlagCell d.val s.val)
      (hm : m = .atomic .sys (if ak.writes then .release else .acquire))
  | gridBar (r : Fin W) (b : Nat) (ha : addr = gridBarCell r.val b)
      (hown : occ.owner.rankOf = r.val)
      (hm : m = .atomic .gpu (if ak.writes then .release else .acquire))
      (hupd : ak.writes = Bool.true → ak = .update)
  | exOutWrite (d s : Fin W) (k : Nat) (hk : k < P.nsplits) (hp : P.route.taskPeer k = s.val)
      (ha : addr = outSplitsCell d.val k) (hprog : occ.program? = some (cta s 0))
      (hak : ak = .store) (hm : m = .plain)
      (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (cta s 0) (metaRelEmit s d)))
  | exSrcWrite (d s : Fin W) (k : Nat) (hk : k < P.nsplits) (hp : P.route.taskPeer k = s.val)
      (ha : addr = srcOffCell d.val k) (hprog : occ.program? = some (cta s 0))
      (hak : ak = .store) (hm : m = .plain)
      (hnoRel : ∀ j < i, h[j]? ≠ some (.issued (cta s 0) (metaRelEmit s d)))
  | scanOutRead (d s : Fin W) (k : Nat) (hk : k < P.nsplits) (hp : P.route.taskPeer k = s.val)
      (ha : addr = outSplitsCell d.val k) (hprog : occ.program? = some (cta d 0))
      (hak : ak = .load) (hm : m = .plain)
      (iRel iWait : Nat) (hRW : iRel < iWait) (hWi : iWait < i)
      (hR : h[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)))
      (hW : h[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s)))
  | scanLocalWrite (d : Fin W) (k : Nat) (hk : k < P.nsplits)
      (ha : addr = localOffCell d.val k) (hprog : occ.program? = some (cta d 0))
      (hak : ak = .store) (hm : m = .plain)
  | pullOutRead (d s : Fin W) (pid : Fin 2) (k : Nat) (hk : k ∈ P.tasks d pid)
      (hp : P.route.taskPeer k = s.val) (ha : addr = outSplitsCell d.val k)
      (hprog : occ.program? = some (cta d pid)) (hak : ak = .load) (hm : m = .plain)
      (iRel iWait iArr0 iW0 : Nat) (hRW : iRel < iWait) (hWA : iWait < iArr0)
      (hAW : iArr0 < iW0) (hWi : iW0 < i)
      (hR : h[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)))
      (hW : h[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s)))
      (hA : h[iArr0]? = some (.issued (cta d 0) (gridArrEmit d 0 0)))
      (hG : h[iW0]? = some (.issued (cta d pid) (gridWaitEmit d pid 0)))
  | pullSrcRead (d s : Fin W) (pid : Fin 2) (k : Nat) (hk : k ∈ P.tasks d pid)
      (hp : P.route.taskPeer k = s.val) (ha : addr = srcOffCell d.val k)
      (hprog : occ.program? = some (cta d pid)) (hak : ak = .load) (hm : m = .plain)
      (iRel iWait iArr0 iW0 : Nat) (hRW : iRel < iWait) (hWA : iWait < iArr0)
      (hAW : iArr0 < iW0) (hWi : iW0 < i)
      (hR : h[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)))
      (hW : h[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s)))
      (hA : h[iArr0]? = some (.issued (cta d 0) (gridArrEmit d 0 0)))
      (hG : h[iW0]? = some (.issued (cta d pid) (gridWaitEmit d pid 0)))
  | pullLocalRead (d : Fin W) (pid : Fin 2) (k : Nat) (hk : k ∈ P.tasks d pid)
      (ha : addr = localOffCell d.val k) (hprog : occ.program? = some (cta d pid))
      (hak : ak = .load) (hm : m = .plain)
      (iArr0 iW0 : Nat) (hAW : iArr0 < iW0) (hWi : iW0 < i)
      (hA : h[iArr0]? = some (.issued (cta d 0) (gridArrEmit d 0 0)))
      (hG : h[iW0]? = some (.issued (cta d pid) (gridWaitEmit d pid 0)))
  | pullRecvWrite (d : Fin W) (pid : Fin 2) (k j : Nat) (hk : k ∈ P.tasks d pid)
      (hj : j < P.route.outSplits P.inSplits d.val k)
      (ha : addr = recvCell d.val (P.localOff d.val k + j))
      (hprog : occ.program? = some (cta d pid)) (hak : ak = .store) (hm : m = .plain)
  | wbSrcWrite (d s : Fin W) (pid : Fin 2) (k : Nat) (hk : k ∈ P.tasks d pid)
      (hp : P.route.taskPeer k = s.val) (ha : addr = srcOffCell d.val k)
      (hprog : occ.program? = some (cta d pid)) (hak : ak = .store) (hm : m = .plain)
      (iRel iWait iArr0 iW0 : Nat) (hRW : iRel < iWait) (hWA : iWait < iArr0)
      (hAW : iArr0 < iW0) (hWi : iW0 < i)
      (hR : h[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)))
      (hW : h[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s)))
      (hA : h[iArr0]? = some (.issued (cta d 0) (gridArrEmit d 0 0)))
      (hG : h[iW0]? = some (.issued (cta d pid) (gridWaitEmit d pid 0)))

theorem AccessTag.append {W : Nat} {P : Params W} {h : History} {x : Occurrence}
    {i : Nat} {occ : Occurrence} {addr : Addr} {ak : AccessKind} {m : Mode}
    (hlt : i < h.length) (tag : AccessTag P h i occ addr ak m) :
    AccessTag P (h ++ [x]) i occ addr ak m := by
  cases tag with
  | inRead r k ha hak hm => exact .inRead r k ha hak hm
  | sendRead r idx ha hak hm => exact .sendRead r idx ha hak hm
  | metaFlag d s ha hm => exact .metaFlag d s ha hm
  | compFlag d s ha hm => exact .compFlag d s ha hm
  | gridBar r b ha hown hm hupd => exact .gridBar r b ha hown hm hupd
  | exOutWrite d s k hk hp ha hprog hak hm hnoRel =>
    exact .exOutWrite d s k hk hp ha hprog hak hm (fun j hj => by
      rw [List.getElem?_append_left (by omega)]; exact hnoRel j hj)
  | exSrcWrite d s k hk hp ha hprog hak hm hnoRel =>
    exact .exSrcWrite d s k hk hp ha hprog hak hm (fun j hj => by
      rw [List.getElem?_append_left (by omega)]; exact hnoRel j hj)
  | scanOutRead d s k hk hp ha hprog hak hm iRel iWait hRW hWi hR hW =>
    exact .scanOutRead d s k hk hp ha hprog hak hm iRel iWait hRW hWi
      (by rw [List.getElem?_append_left (by omega)]; exact hR)
      (by rw [List.getElem?_append_left (by omega)]; exact hW)
  | scanLocalWrite d k hk ha hprog hak hm => exact .scanLocalWrite d k hk ha hprog hak hm
  | pullOutRead d s pid k hk hp ha hprog hak hm iRel iWait iArr0 iW0 h1 h2 h3 h4 hR hW hA hG =>
    exact .pullOutRead d s pid k hk hp ha hprog hak hm iRel iWait iArr0 iW0 h1 h2 h3 h4
      (by rw [List.getElem?_append_left (by omega)]; exact hR)
      (by rw [List.getElem?_append_left (by omega)]; exact hW)
      (by rw [List.getElem?_append_left (by omega)]; exact hA)
      (by rw [List.getElem?_append_left (by omega)]; exact hG)
  | pullSrcRead d s pid k hk hp ha hprog hak hm iRel iWait iArr0 iW0 h1 h2 h3 h4 hR hW hA hG =>
    exact .pullSrcRead d s pid k hk hp ha hprog hak hm iRel iWait iArr0 iW0 h1 h2 h3 h4
      (by rw [List.getElem?_append_left (by omega)]; exact hR)
      (by rw [List.getElem?_append_left (by omega)]; exact hW)
      (by rw [List.getElem?_append_left (by omega)]; exact hA)
      (by rw [List.getElem?_append_left (by omega)]; exact hG)
  | pullLocalRead d pid k hk ha hprog hak hm iArr0 iW0 hAW hWi hA hG =>
    exact .pullLocalRead d pid k hk ha hprog hak hm iArr0 iW0 hAW hWi
      (by rw [List.getElem?_append_left (by omega)]; exact hA)
      (by rw [List.getElem?_append_left (by omega)]; exact hG)
  | pullRecvWrite d pid k j hk hj ha hprog hak hm =>
    exact .pullRecvWrite d pid k j hk hj ha hprog hak hm
  | wbSrcWrite d s pid k hk hp ha hprog hak hm iRel iWait iArr0 iW0 h1 h2 h3 h4 hR hW hA hG =>
    exact .wbSrcWrite d s pid k hk hp ha hprog hak hm iRel iWait iArr0 iW0 h1 h2 h3 h4
      (by rw [List.getElem?_append_left (by omega)]; exact hR)
      (by rw [List.getElem?_append_left (by omega)]; exact hW)
      (by rw [List.getElem?_append_left (by omega)]; exact hA)
      (by rw [List.getElem?_append_left (by omega)]; exact hG)

/-! ## 7. Full reachable-state invariant (`InvAt` / `RunInv`) -/

/-- No occurrence in `h` is a transfer initiation. -/
def NoInitiates (h : History) : Prop :=
  ∀ x ∈ h, ∀ b t, x.event? ≠ some (b, .initiate t)

/-- Full reachable-state invariant for `tsLaunch P w` tied to ghost PC map `g`. -/
structure InvAt {W : Nat} (P : Params W) (init : DistState) (c : Config TSPC) (g : GhostMap W) :
    Prop where
  pending_empty : c.pending = []
  no_init : NoInitiates c.history
  pc_cta : ∀ r : Fin W, ∀ pid : Fin 2, c.pc (cta r pid) = ghostCursor P r pid (g r pid)
  pc_other : ∀ a, ctaOf W a = none → c.pc a = none
  valid_ghost : ∀ r : Fin W, ∀ pid : Fin 2, ValidGhost P init r pid (g r pid)
  cta1_ge4 : ∀ r : Fin W, 4 ≤ ghostRank (g r 1)
  -- Frame on untouched cells
  frame : ∀ q, ¬ TSTouched P q → c.mem.cell q = init.cell q
  -- Phase 2 exchanged metadata memory
  outSplits_mem : ∀ s : Fin W, ∀ idx < exSplitCount P (g s 0), idx < P.nsplits →
    c.mem.cell (outSplitsCell (P.route.exPeer s.val idx) (P.route.exDst s.val idx)) =
      .of .nat (P.inSplits s.val (P.route.exLd s.val idx))
  srcOff_pre_mem : ∀ s : Fin W, ∀ idx < exOffCount P (g s 0), idx < P.nsplits →
    (∀ d : Fin W, d.val = P.route.exPeer s.val idx →
      ∀ pid : Fin 2, ∀ tIdx < (P.tasks d pid).length,
        (P.tasks d pid).getD tIdx 0 = P.route.exDst s.val idx →
        wbCount P d pid (g d pid) ≤ tIdx) →
    c.mem.cell (srcOffCell (P.route.exPeer s.val idx) (P.route.exDst s.val idx)) =
      .of .nat (P.inOff s.val (P.route.exLd s.val idx))
  -- Phase 3 local_split_offset memory
  localOff_mem : ∀ d : Fin W, ∀ k < scanCount P (g d 0), k < P.nsplits →
    c.mem.cell (localOffCell d.val k) = .of .nat (P.localOff d.val k)
  -- Phase 4 Loop 1 recv_data memory
  recv_mem : ∀ d : Fin W, ∀ pid : Fin 2, ∀ tIdx < (P.tasks d pid).length,
    let k := (P.tasks d pid).getD tIdx 0
    ∀ i < P.route.outSplits P.inSplits d.val k,
    pullRowDone tIdx i (g d pid) →
    c.mem.cell (recvCell d.val (P.localOff d.val k + i)) =
      init.cell (sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i))
  -- Phase 4 Loop 2 (cw) source_offset writeback memory
  wb_mem : ∀ d : Fin W, ∀ pid : Fin 2, ∀ tIdx < wbCount P d pid (g d pid),
    tIdx < (P.tasks d pid).length →
    let k := (P.tasks d pid).getD tIdx 0
    c.mem.cell (srcOffCell d.val k) = .of .nat (P.localOff d.val k)
  -- Synchronization flag cell values
  metaFlag_mem : ∀ d s : Fin W,
    c.mem.cell (metaFlagCell d.val s.val) =
      .of .nat (if d.val < metaRelCount W (g s 0) then 1 else 0)
  compFlag_mem : ∀ d s : Fin W,
    c.mem.cell (compFlagCell d.val s.val) =
      .of .nat (if d.val < compRelCount W (g s 0) then 1 else 0)
  gridBar0_mem : ∀ r : Fin W,
    c.mem.cell (gridBarCell r.val 0) =
      .of .nat ((if gridArr0Done (g r 0) then 1 else 0) + (if gridArr0Done (g r 1) then 1 else 0))
  gridBar1_mem : ∀ r : Fin W,
    c.mem.cell (gridBarCell r.val 1) =
      .of .nat ((if gridArr1Done (g r 0) then 1 else 0) + (if gridArr1Done (g r 1) then 1 else 0))
  -- Synchronization causal & history invariants
  metaRel_hist : ∀ s d : Fin W, d.val < metaRelCount W (g s 0) →
    ∃ iRel < c.history.length,
      c.history[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)) ∧
      (∀ (i : Nat) (occ : Occurrence) (ak : AccessKind) (m : Mode),
        c.history[i]? = some occ → i ≠ iRel →
        occ.access (metaFlagCell d.val s.val) ak m → ak.writes = Bool.false)
  metaFlag_unwritten : ∀ s d : Fin W, ¬ (d.val < metaRelCount W (g s 0)) →
    ∀ (i : Nat) (occ : Occurrence) (ak : AccessKind) (m : Mode), c.history[i]? = some occ →
      occ.access (metaFlagCell d.val s.val) ak m → ak.writes = Bool.false
  metaWait_synced : ∀ d s : Fin W, s.val < metaWaitCount W (g d 0) →
    d.val < metaRelCount W (g s 0) ∧
    ∃ iRel iWait, iRel < iWait ∧ iWait < c.history.length ∧
      c.history[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)) ∧
      c.history[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s))
  gridArr0_hist : ∀ d : Fin W, gridArr0Done (g d 0) = Bool.true →
    ∃ iArr0 < c.history.length,
      c.history[iArr0]? = some (.issued (cta d 0) (gridArrEmit d 0 0)) ∧
      (∀ i occ k, c.history[i]? = some occ →
        occ.access (localOffCell d.val k) .store .plain → i < iArr0) ∧
      (∀ s : Fin W, ∃ iRel iWait, iRel < iWait ∧ iWait < iArr0 ∧
        c.history[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)) ∧
        c.history[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s)))
  gridWait0_synced : ∀ d : Fin W, ∀ pid : Fin 2, gridWait0Done (g d pid) = Bool.true →
    gridArr0Done (g d 0) = Bool.true ∧ gridArr0Done (g d 1) = Bool.true ∧
    ∃ iArr0 iW0, iArr0 < iW0 ∧ iW0 < c.history.length ∧
      c.history[iArr0]? = some (.issued (cta d 0) (gridArrEmit d 0 0)) ∧
      c.history[iW0]? = some (.issued (cta d pid) (gridWaitEmit d pid 0)) ∧
      (∀ s : Fin W, ∃ iRel iWait, iRel < iWait ∧ iWait < iArr0 ∧
        c.history[iRel]? = some (.issued (cta s 0) (metaRelEmit s d)) ∧
        c.history[iWait]? = some (.issued (cta d 0) (metaWaitEmit d s)))
  gridWait1_synced : ∀ d : Fin W, ∀ pid : Fin 2, gridWait1Done (g d pid) = Bool.true →
    gridArr1Done (g d 0) = Bool.true ∧ gridArr1Done (g d 1) = Bool.true
  compWait_synced : ∀ d s : Fin W, s.val < compWaitCount W (g d 0) →
    d.val < compRelCount W (g s 0)
  hist_access : ∀ i occ addr ak m, c.history[i]? = some occ → occ.access addr ak m →
    AccessTag P c.history i occ addr ak m

/-- Existential wrapper hiding the ghost map. -/
def RunInv {W : Nat} (P : Params W) (init : DistState) (c : Config TSPC) : Prop :=
  ∃ g : GhostMap W, InvAt P init c g

/-! ## 8. Derived memory readback helpers from `InvAt` -/

theorem InvAt.outSplits_ready {W : Nat} {P : Params W} {init : DistState} {c : Config TSPC}
    {g : GhostMap W} (inv : InvAt P init c g) {d : Fin W}
    (hwait : ∀ s : Fin W, d.val < metaRelCount W (g s 0)) {k : Nat} (hk : k < P.nsplits) :
    c.mem.cell (outSplitsCell d.val k) = .of .nat (P.route.outSplits P.inSplits d.val k) := by
  obtain ⟨⟨⟨s, idx⟩, ⟨hs, hidx, hp, hdst⟩, _⟩, huniq⟩ :=
    P.route.exchange_writes_exactly_once d.isLt hk
  obtain ⟨hsEq, hldEq⟩ := huniq s idx hs hidx hp hdst
  have hrel := hwait ⟨s, hs⟩
  have hge1 : 1 ≤ ghostRank (g ⟨s, hs⟩ 0) := by
    by_contra hlt
    have h0 : ghostRank (g ⟨s, hs⟩ 0) < 1 := by omega
    cases hg : g ⟨s, hs⟩ 0 with
    | none => simp [hg, ghostRank] at h0
    | some p =>
      rcases p with ⟨pc, b⟩
      cases pc <;> simp [hg, metaRelCount, ghostRank, pcPhaseRank] at h0 hrel
  have hex : exSplitCount P (g ⟨s, hs⟩ 0) = P.nsplits := by
    cases hg : g ⟨s, hs⟩ 0 with
    | none => rfl
    | some p =>
      rcases p with ⟨pc, b⟩
      cases pc <;> simp [hg, ghostRank, pcPhaseRank] at hge1 <;> rfl
  have hcell := inv.outSplits_mem ⟨s, hs⟩ idx (by rw [hex]; exact hidx) hidx
  have hcell' : c.mem.cell (outSplitsCell d.val k) = .of .nat (P.inSplits s (P.route.exLd s idx)) := by
    simpa [hp, hdst] using hcell
  rw [hldEq, hsEq] at hcell'
  exact hcell'

theorem InvAt.srcOff_pre_ready {W : Nat} {P : Params W} {init : DistState} {c : Config TSPC}
    {g : GhostMap W} (inv : InvAt P init c g) {d : Fin W} {pid : Fin 2} {tIdx : Nat}
    (ht : tIdx < (P.tasks d pid).length)
    (hwait : ∀ s : Fin W, d.val < metaRelCount W (g s 0))
    (hnowb : wbCount P d pid (g d pid) ≤ tIdx) :
    let k := (P.tasks d pid).getD tIdx 0
    c.mem.cell (srcOffCell d.val k) = .of .nat (P.route.srcOff P.inOff d.val k) := by
  intro k
  have hkMem : k ∈ P.tasks d pid := by
    have hget : k = (P.tasks d pid)[tIdx] := by simp [k, List.getD_eq_getElem?_getD, ht]
    rw [hget]; exact List.getElem_mem ht
  have hk : k < P.nsplits := mem_tasks_lt hkMem
  obtain ⟨⟨⟨s, idx⟩, ⟨hs, hidx, hp, hdst⟩, _⟩, huniq⟩ :=
    P.route.exchange_writes_exactly_once d.isLt hk
  obtain ⟨hsEq, hldEq⟩ := huniq s idx hs hidx hp hdst
  have hrel := hwait ⟨s, hs⟩
  have hge1 : 1 ≤ ghostRank (g ⟨s, hs⟩ 0) := by
    by_contra hlt
    have h0 : ghostRank (g ⟨s, hs⟩ 0) < 1 := by omega
    cases hg : g ⟨s, hs⟩ 0 with
    | none => simp [hg, ghostRank] at h0
    | some p =>
      rcases p with ⟨pc, b⟩
      cases pc <;> simp [hg, metaRelCount, ghostRank, pcPhaseRank] at h0 hrel
  have hex : exOffCount P (g ⟨s, hs⟩ 0) = P.nsplits := by
    cases hg : g ⟨s, hs⟩ 0 with
    | none => rfl
    | some p =>
      rcases p with ⟨pc, b⟩
      cases pc <;> simp [hg, ghostRank, pcPhaseRank] at hge1 <;> rfl
  have hcell := inv.srcOff_pre_mem ⟨s, hs⟩ idx (by rw [hex]; exact hidx) hidx (by
    intro d' hd' pid' tIdx' ht' hk'
    have hdEq : d' = d := Fin.ext (hd'.trans hp)
    subst d'
    have hkEq : (P.tasks d pid').getD tIdx' 0 = k := hk'.trans hdst
    have hkMem' : k ∈ P.tasks d pid' := by
      rw [← hkEq]
      have hget' : (P.tasks d pid').getD tIdx' 0 = (P.tasks d pid')[tIdx'] := by
        simp [List.getD_eq_getElem?_getD, ht']
      rw [hget']; exact List.getElem_mem ht'
    have hpidEq : pid' = pid := tasks_ne hkMem' hkMem
    subst pid'
    have hnd := tasks_nodup P d pid
    have htEq : tIdx' = tIdx := by
      have hget1 : (P.tasks d pid)[tIdx'] = (P.tasks d pid)[tIdx] := by
        have g1 : (P.tasks d pid).getD tIdx' 0 = (P.tasks d pid)[tIdx'] := by
          simp [List.getD_eq_getElem?_getD, ht']
        have g2 : (P.tasks d pid).getD tIdx 0 = (P.tasks d pid)[tIdx] := by
          simp [List.getD_eq_getElem?_getD, ht]
        rw [← g1, ← g2]; exact hkEq
      exact (List.Nodup.getElem_inj_iff hnd).mp hget1
    subst tIdx'; exact hnowb)
  have hcell' : c.mem.cell (srcOffCell d.val k) = .of .nat (P.inOff s (P.route.exLd s idx)) := by
    simpa [hp, hdst] using hcell
  rw [hldEq, hsEq] at hcell'
  exact hcell'

theorem InvAt.localOff_ready {W : Nat} {P : Params W} {init : DistState} {c : Config TSPC}
    {g : GhostMap W} (inv : InvAt P init c g) {d : Fin W}
    (harr : gridArr0Done (g d 0) = Bool.true) {k : Nat} (hk : k < P.nsplits) :
    c.mem.cell (localOffCell d.val k) = .of .nat (P.localOff d.val k) := by
  have hge5 : 5 ≤ ghostRank (g d 0) := by simpa [gridArr0Done] using harr
  have hsc : scanCount P (g d 0) = P.nsplits := by
    cases hg : g d 0 with
    | none => simp [scanCount, ghostRank]
    | some p =>
      rcases p with ⟨pc, b⟩
      cases pc <;> simp [hg, ghostRank, pcPhaseRank] at hge5 <;> simp [scanCount, ghostRank, pcPhaseRank]
  exact inv.localOff_mem d k (by rw [hsc]; exact hk) hk

theorem InvAt.all_metaRel_of_gridArr0 {W : Nat} {P : Params W} {init : DistState} {c : Config TSPC}
    {g : GhostMap W} (inv : InvAt P init c g) {d : Fin W}
    (harr : gridArr0Done (g d 0) = Bool.true) :
    ∀ s : Fin W, d.val < metaRelCount W (g s 0) := by
  intro s
  have hge5 : 5 ≤ ghostRank (g d 0) := by simpa [gridArr0Done] using harr
  have hmw : metaWaitCount W (g d 0) = W := by
    cases hg : g d 0 with
    | none => simp [metaWaitCount, ghostRank]
    | some p =>
      rcases p with ⟨pc, b⟩
      cases pc <;> simp [hg, ghostRank, pcPhaseRank] at hge5 <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
  exact (inv.metaWait_synced d s (by rw [hmw]; exact s.isLt)).1

theorem InvAt.all_metaRel_of_scan {W : Nat} {P : Params W} {init : DistState} {c : Config TSPC}
    {g : GhostMap W} (inv : InvAt P init c g) {d : Fin W}
    (hge3 : 3 ≤ ghostRank (g d 0)) :
    ∀ s : Fin W, d.val < metaRelCount W (g s 0) := by
  intro s
  have hmw : metaWaitCount W (g d 0) = W := by
    cases hg : g d 0 with
    | none => simp [metaWaitCount, ghostRank]
    | some p =>
      rcases p with ⟨pc, b⟩
      cases pc <;> simp [hg, ghostRank, pcPhaseRank] at hge3 <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
  exact (inv.metaWait_synced d s (by rw [hmw]; exact s.isLt)).1

/-! ## 9. Initial invariant (`InvAt.init`) -/

def initGhost {W : Nat} (P : Params W) : GhostMap W :=
  fun r pid => some (tsStartPC P r pid, Bool.false)

theorem InvAt.init {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    (hpre : TSPre P init) :
    InvAt P init ((tsLaunch P w).initial init) (initGhost P) where
  pending_empty := rfl
  no_init := by simp [NoInitiates, Launch.initial]
  pc_cta r pid := by
    simp [Launch.initial, tsLaunch, tsLaunchCfg, initGhost, ghostCursor]
  pc_other a hnone := by
    simp [Launch.initial, tsLaunch, tsLaunchCfg, hnone]
  valid_ghost r pid := by
    fin_cases pid
    · simp only [initGhost, ValidGhost, tsStartPC, ↓reduceIte]
      split
      · rename_i hpos; exact ⟨rfl, hpos⟩
      · exact ⟨rfl, Nat.zero_lt_of_lt r.isLt⟩
    · simp [initGhost, ValidGhost, tsStartPC, ValidPC]
  cta1_ge4 r := by simp [initGhost, tsStartPC, ghostRank, pcPhaseRank]
  frame _ _ := rfl
  outSplits_mem s idx hlt _ := by
    simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte] at hlt
    split at hlt <;> (simp [exSplitCount] at hlt; try omega)
  srcOff_pre_mem s idx hlt _ _ := by
    simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte] at hlt
    split at hlt <;> (simp [exOffCount] at hlt; try omega)
  localOff_mem d k hlt _ := by
    simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte] at hlt
    split at hlt <;> simp [scanCount, ghostRank, pcPhaseRank] at hlt
  recv_mem d pid tIdx _ i _ hdone := by
    fin_cases pid
    · simp only [initGhost, tsStartPC, ↓reduceIte] at hdone
      split at hdone <;> simp [pullRowDone, ghostRank, pcPhaseRank] at hdone
    · simp [initGhost, tsStartPC, pullRowDone, ghostRank, pcPhaseRank] at hdone
  wb_mem d pid tIdx hlt _ := by
    fin_cases pid
    · simp only [initGhost, tsStartPC, ↓reduceIte] at hlt
      split at hlt <;> simp [wbCount, ghostRank, pcPhaseRank] at hlt
    · simp [initGhost, tsStartPC, wbCount, ghostRank, pcPhaseRank] at hlt
  metaFlag_mem d s := by
    have h0 : metaRelCount W (initGhost P s 0) = 0 := by
      simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte]
      split <;> simp [metaRelCount, ghostRank, pcPhaseRank]
    rw [h0]; simp [Launch.initial, readsNat_iff.mp (hpre.2.1 d s).1]
  compFlag_mem d s := by
    have h0 : compRelCount W (initGhost P s 0) = 0 := by
      simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte]
      split <;> simp [compRelCount, ghostRank, pcPhaseRank]
    rw [h0]; simp [Launch.initial, readsNat_iff.mp (hpre.2.1 d s).2]
  gridBar0_mem r := by
    have h0 : gridArr0Done (initGhost P r 0) = Bool.false := by
      simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte]
      split <;> simp [gridArr0Done, ghostRank, pcPhaseRank]
    have h1 : gridArr0Done (initGhost P r 1) = Bool.false := by
      simp [initGhost, tsStartPC, gridArr0Done, ghostRank, pcPhaseRank]
    rw [h0, h1]; simp [Launch.initial, readsNat_iff.mp (hpre.2.2 r).1]
  gridBar1_mem r := by
    have h0 : gridArr1Done (initGhost P r 0) = Bool.false := by
      simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte]
      split <;> simp [gridArr1Done, ghostRank, pcPhaseRank]
    have h1 : gridArr1Done (initGhost P r 1) = Bool.false := by
      simp [initGhost, tsStartPC, gridArr1Done, ghostRank, pcPhaseRank]
    rw [h0, h1]; simp [Launch.initial, readsNat_iff.mp (hpre.2.2 r).2]
  metaRel_hist s d hlt := by
    have h0 : metaRelCount W (initGhost P s 0) = 0 := by
      simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte]
      split <;> simp [metaRelCount, ghostRank, pcPhaseRank]
    rw [h0] at hlt; omega
  metaFlag_unwritten _ _ _ _ _ _ _ h := by simp [Launch.initial] at h
  metaWait_synced d s hlt := by
    have h0 : metaWaitCount W (initGhost P d 0) = 0 := by
      simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte]
      split <;> simp [metaWaitCount, ghostRank, pcPhaseRank]
    rw [h0] at hlt; omega
  gridArr0_hist d h := by
    simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte] at h
    split at h <;> simp [gridArr0Done, ghostRank, pcPhaseRank] at h
  gridWait0_synced d pid h := by
    fin_cases pid
    · simp only [initGhost, tsStartPC, ↓reduceIte] at h
      split at h <;> simp [gridWait0Done, ghostRank, pcPhaseRank] at h
    · simp [initGhost, tsStartPC, gridWait0Done, ghostRank, pcPhaseRank] at h
  gridWait1_synced d pid h := by
    fin_cases pid
    · simp only [initGhost, tsStartPC, ↓reduceIte] at h
      split at h <;> simp [gridWait1Done, ghostRank, pcPhaseRank] at h
    · simp [initGhost, tsStartPC, gridWait1Done, ghostRank, pcPhaseRank] at h
  compWait_synced d s hlt := by
    have h0 : compWaitCount W (initGhost P d 0) = 0 := by
      simp only [initGhost, tsStartPC, Fin.val_zero, ↓reduceIte]
      split <;> simp [compWaitCount, ghostRank, pcPhaseRank]
    rw [h0] at hlt; omega
  hist_access _ _ _ _ _ h := by simp [Launch.initial] at h

/-! ## 10. Generic ghost-update and `step.segment` preservation -/

/-- Update a single CTA's ghost entry in `g`. -/
def updateGhost {W : Nat} (g : GhostMap W) (r : Fin W) (pid : Fin 2)
    (v : Option (TSPC × Bool)) : GhostMap W :=
  fun r' pid' => if r' = r ∧ pid' = pid then v else g r' pid'

@[simp] theorem updateGhost_self {W : Nat} (g : GhostMap W) (r : Fin W) (pid : Fin 2)
    (v : Option (TSPC × Bool)) : updateGhost g r pid v r pid = v := by
  simp [updateGhost]

theorem updateGhost_ne {W : Nat} (g : GhostMap W) {r r' : Fin W} {pid pid' : Fin 2}
    (hne : r' ≠ r ∨ pid' ≠ pid) (v : Option (TSPC × Bool)) :
    updateGhost g r pid v r' pid' = g r' pid' := by
  have h : ¬ (r' = r ∧ pid' = pid) := by rintro ⟨h1, h2⟩; rcases hne with hne | hne <;> exact hne ‹_›
  simp [updateGhost, h]

theorem totalBudget_updateGhost_lt {W : Nat} (P : Params W) (g : GhostMap W)
    (r : Fin W) (pid : Fin 2) (v : Option (TSPC × Bool))
    (hlt : ghostBudget P r pid v < ghostBudget P r pid (g r pid)) :
    totalBudget P (updateGhost g r pid v) < totalBudget P g := by
  unfold totalBudget
  have h01 : (0 : Fin 2) ≠ 1 := by decide
  have h10 : (1 : Fin 2) ≠ 0 := by decide
  have hpid2 : pid = 0 ∨ pid = 1 := by
    rcases pid with ⟨v, hv⟩
    have : v = 0 ∨ v = 1 := by omega
    rcases this with rfl | rfl
    · exact Or.inl rfl
    · exact Or.inr rfl
  apply Finset.sum_lt_sum
  · intro r' _
    by_cases hr : r' = r
    · subst hr
      rcases hpid2 with rfl | rfl
      · simp only [updateGhost_self, updateGhost_ne g (Or.inr h10)]
        exact Nat.add_le_add_right (Nat.le_of_lt hlt) _
      · simp only [updateGhost_self, updateGhost_ne g (Or.inr h01)]
        exact Nat.add_le_add_left (Nat.le_of_lt hlt) _
    · simp only [updateGhost_ne g (Or.inl hr)]
      exact Nat.le_refl _
  · refine ⟨r, Finset.mem_univ r, ?_⟩
    rcases hpid2 with rfl | rfl
    · simp only [updateGhost_self, updateGhost_ne g (Or.inr h10)]
      exact Nat.add_lt_add_right hlt _
    · simp only [updateGhost_self, updateGhost_ne g (Or.inr h01)]
      exact Nat.add_lt_add_left hlt _

theorem getElem?_append_cases {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : (l ++ [x])[i]? = some y) :
    (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hi : i < l.length
  · rw [List.getElem?_append_left hi] at h; exact Or.inl ⟨hi, h⟩
  · by_cases heq : i = l.length
    · subst heq; simp at h; exact Or.inr ⟨rfl, h.symm⟩
    · have : (l ++ [x]).length ≤ i := by simp; omega
      rw [List.getElem?_eq_none this] at h; cases h

theorem ghostCursor_eq_ready_iff {W : Nat} {P : Params W} {r : Fin W} {pid : Fin 2}
    {entry : Option (TSPC × Bool)} {pc : TSPC} :
    ghostCursor P r pid entry = some (.ready pc) ↔ entry = some (pc, Bool.false) := by
  cases entry with
  | none => simp [ghostCursor]
  | some p =>
    rcases p with ⟨pc', b⟩
    cases b
    · simp [ghostCursor]
    · simp only [ghostCursor]
      cases pc' <;> simp [tsStepNext, Next.cursor]

theorem ghostCursor_eq_waiting_iff {W : Nat} {P : Params W} {r : Fin W} {pid : Fin 2}
    {entry : Option (TSPC × Bool)} {e : Emission} {es : List Emission}
    {k : List (Option MemCell) → TSPC} :
    ghostCursor P r pid entry = some (.waiting e es k) ↔
      ∃ pc, entry = some (pc, Bool.true) ∧ pc ≠ .done ∧
        tsStepNext P normalCfg r pid pc = .emitGroup e es k := by
  cases entry with
  | none => simp [ghostCursor]
  | some p =>
    rcases p with ⟨pc', b⟩
    cases b
    · simp [ghostCursor]
    · simp only [ghostCursor]
      cases hne : tsStepNext P normalCfg r pid pc' with
      | finish =>
        have hdone : pc' = .done := by cases pc' <;> simp [tsStepNext] at hne; rfl
        simp [Next.cursor, hdone]
      | emitGroup h0 t0 k0 =>
        have hnotDone : pc' ≠ .done := by intro hd; subst hd; simp [tsStepNext] at hne
        simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq, Option.some.injEq,
          Prod.mk.injEq, and_true]
        constructor
        · rintro ⟨rfl, rfl, rfl⟩; exact ⟨pc', rfl, hnotDone, hne⟩
        · rintro ⟨pc0, h1, _, h3⟩
          cases h1; rw [hne] at h3; cases h3; exact ⟨rfl, rfl, rfl⟩

/-- Uniform preservation of `InvAt` and strict budget drop on ANY `step.segment`! -/
theorem InvAt.step_segment {W : Nat} {P : Params W} {w : CellWrites} {init : DistState}
    {c : Config TSPC} {g : GhostMap W} (inv : InvAt P init c g)
    {a : Agent} {pc : TSPC} {seg : Segment} {mem : DistState}
    (atPC : c.pc a = some (.ready pc))
    (segEq : ((tsLaunch P w).program a).segment pc = seg)
    (hrun : seg.run c.mem = some mem) :
    let c' : Config TSPC := {
      mem := mem
      history := c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)]
      pending := c.pending
      pc := Function.update c.pc a (((tsLaunch P w).program a).next pc c.mem).cursor
    }
    ∃ g', InvAt P init c' g' ∧ totalBudget P g' < totalBudget P g := by
  have hcta : ∃ r pid, ctaOf W a = some (r, pid) := by
    cases h : ctaOf W a with
    | none => rw [inv.pc_other a h] at atPC; cases atPC
    | some rp => exact ⟨rp.1, rp.2, rfl⟩
  obtain ⟨r, pid, hrole⟩ := hcta
  have haEq := ctaOf_eq_some hrole; subst haEq
  have hseg : seg = idleSegment (cta r pid) := by
    rw [← segEq]; simp [tsLaunch, tsLaunchCfg]
  subst hseg
  simp only [idleSegment, Option.some.injEq] at hrun; subst hrun
  have hcur := inv.pc_cta r pid
  rw [atPC] at hcur
  have hgEq : g r pid = some (pc, Bool.false) := ghostCursor_eq_ready_iff.mp hcur.symm
  have hvalid : ValidPC P init r pid pc := by
    have hv := inv.valid_ghost r pid; rw [hgEq] at hv; exact hv
  haveI : Decidable (pc = .done) := by
    cases pc <;> first | exact isTrue rfl | exact isFalse (by intro h; cases h)
  let v' : Option (TSPC × Bool) := if pc = .done then none else some (pc, Bool.true)
  let g' := updateGhost g r pid v'
  -- All pure milestone functions are identical on `v'` and `g r pid = some (pc, false)`!
  have hRank : ghostRank v' = ghostRank (g r pid) := by
    rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · rfl
  have hExS : exSplitCount P v' = exSplitCount P (g r pid) := by
    rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · cases pc <;> rfl
  have hExO : exOffCount P v' = exOffCount P (g r pid) := by
    rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · cases pc <;> rfl
  have hMR : metaRelCount W v' = metaRelCount W (g r pid) := by
    rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · cases pc <;> rfl
  have hMW : metaWaitCount W v' = metaWaitCount W (g r pid) := by
    rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · cases pc <;> rfl
  have hSc : scanCount P v' = scanCount P (g r pid) := by
    rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · cases pc <;> rfl
  have hGA0 : gridArr0Done v' = gridArr0Done (g r pid) := by simp [gridArr0Done, hRank]
  have hGW0 : gridWait0Done v' = gridWait0Done (g r pid) := by simp [gridWait0Done, hRank]
  have hPull : ∀ tIdx i, pullRowDone tIdx i v' ↔ pullRowDone tIdx i (g r pid) := by
    intro tIdx i; rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · cases pc <;> rfl
  have hGA1 : gridArr1Done v' = gridArr1Done (g r pid) := by simp [gridArr1Done, hRank]
  have hGW1 : gridWait1Done v' = gridWait1Done (g r pid) := by simp [gridWait1Done, hRank]
  have hWb : wbCount P r pid v' = wbCount P r pid (g r pid) := by
    rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · cases pc <;> rfl
  have hCR : compRelCount W v' = compRelCount W (g r pid) := by
    rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · cases pc <;> rfl
  have hCW : compWaitCount W v' = compWaitCount W (g r pid) := by
    rw [hgEq]; dsimp only [v']; split_ifs with hd
    · subst hd; rfl
    · cases pc <;> rfl
  have hRankAll : ∀ r' pid', ghostRank (g' r' pid') = ghostRank (g r' pid') := fun r' pid' => by
    by_cases h : r' = r ∧ pid' = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hRank]
    · simp [g', updateGhost, h]
  have hExSAll : ∀ s, exSplitCount P (g' s 0) = exSplitCount P (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hExS]
    · simp [g', updateGhost, h]
  have hExOAll : ∀ s, exOffCount P (g' s 0) = exOffCount P (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hExO]
    · simp [g', updateGhost, h]
  have hMRAll : ∀ s, metaRelCount W (g' s 0) = metaRelCount W (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hMR]
    · simp [g', updateGhost, h]
  have hMWAll : ∀ d, metaWaitCount W (g' d 0) = metaWaitCount W (g d 0) := fun d => by
    by_cases h : d = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hMW]
    · simp [g', updateGhost, h]
  have hScAll : ∀ d, scanCount P (g' d 0) = scanCount P (g d 0) := fun d => by
    by_cases h : d = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hSc]
    · simp [g', updateGhost, h]
  have hGA0All : ∀ d p, gridArr0Done (g' d p) = gridArr0Done (g d p) := fun d p => by
    simp [gridArr0Done, hRankAll]
  have hGW0All : ∀ d p, gridWait0Done (g' d p) = gridWait0Done (g d p) := fun d p => by
    simp [gridWait0Done, hRankAll]
  have hGA1All : ∀ d p, gridArr1Done (g' d p) = gridArr1Done (g d p) := fun d p => by
    simp [gridArr1Done, hRankAll]
  have hGW1All : ∀ d p, gridWait1Done (g' d p) = gridWait1Done (g d p) := fun d p => by
    simp [gridWait1Done, hRankAll]
  have hWbAll : ∀ d p, wbCount P d p (g' d p) = wbCount P d p (g d p) := fun d p => by
    by_cases h : d = r ∧ p = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hWb]
    · simp [g', updateGhost, h]
  have hCRAll : ∀ s, compRelCount W (g' s 0) = compRelCount W (g s 0) := fun s => by
    by_cases h : s = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hCR]
    · simp [g', updateGhost, h]
  have hCWAll : ∀ d, compWaitCount W (g' d 0) = compWaitCount W (g d 0) := fun d => by
    by_cases h : d = r ∧ (0 : Fin 2) = pid
    · rcases h with ⟨rfl, h0⟩; subst h0; simp [g', hCW]
    · simp [g', updateGhost, h]
  have hPullAll : ∀ d p t i, pullRowDone t i (g' d p) ↔ pullRowDone t i (g d p) := fun d p t i => by
    by_cases h : d = r ∧ p = pid
    · rcases h with ⟨rfl, rfl⟩; simp [g', hPull]
    · simp [g', updateGhost, h]
  have hAccSeg : ∀ i occ addr ak m,
      (c.history ++ [.segment (cta r pid) ∅ ∅])[i]? = some occ → occ.access addr ak m →
      i < c.history.length ∧ c.history[i]? = some occ := by
    intro i occ addr ak m hi hacc
    rcases getElem?_append_cases hi with ⟨hlt, hget⟩ | ⟨_, rfl⟩
    · exact ⟨hlt, hget⟩
    · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
  refine ⟨g', {
    pending_empty := inv.pending_empty
    no_init := by
      intro x hx b t hev
      rcases List.mem_append.mp hx with hx | hx
      · exact inv.no_init x hx b t hev
      · rw [List.mem_singleton.mp hx] at hev; simp [Occurrence.event?] at hev
    pc_cta := fun r' pid' => by
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩
        simp only [Function.update_self, g', updateGhost_self, tsLaunch, tsLaunchCfg, ctaOf_cta]
        dsimp only [v']; split_ifs with hd
        · subst hd; simp [tsStepNext, Next.cursor, ghostCursor]
        · rfl
      · have hne : cta r' pid' ≠ cta r pid := fun heq => h (cta_inj heq)
        simp only [Function.update_of_ne hne, g', updateGhost, h, ↓reduceIte]
        exact inv.pc_cta r' pid'
    pc_other := fun b hnone => by
      have hne : b ≠ cta r pid := by intro heq; subst heq; simp at hnone
      simp only [Function.update_of_ne hne]; exact inv.pc_other b hnone
    valid_ghost := fun r' pid' => by
      by_cases h : r' = r ∧ pid' = pid
      · rcases h with ⟨rfl, rfl⟩
        simp only [g', updateGhost_self]; dsimp only [v']; split_ifs with hd
        · trivial
        · exact ⟨hvalid, hd⟩
      · simp only [g', updateGhost, h, ↓reduceIte]; exact inv.valid_ghost r' pid'
    cta1_ge4 := fun r' => by rw [hRankAll]; exact inv.cta1_ge4 r'
    frame := inv.frame
    outSplits_mem := fun s idx hlt => inv.outSplits_mem s idx (by rwa [← hExSAll])
    srcOff_pre_mem := fun s idx hlt hns hnowb =>
      inv.srcOff_pre_mem s idx (by rwa [← hExOAll]) hns
        (fun d hd pid' t ht hk => by rw [← hWbAll]; exact hnowb d hd pid' t ht hk)
    localOff_mem := fun d k hlt => inv.localOff_mem d k (by rwa [← hScAll])
    recv_mem := fun d p t ht i hi hd => inv.recv_mem d p t ht i hi ((hPullAll d p t i).mp hd)
    wb_mem := fun d p t hlt => inv.wb_mem d p t (by rwa [← hWbAll])
    metaFlag_mem := fun d s => by rw [hMRAll]; exact inv.metaFlag_mem d s
    compFlag_mem := fun d s => by rw [hCRAll]; exact inv.compFlag_mem d s
    gridBar0_mem := fun r' => by rw [hGA0All, hGA0All]; exact inv.gridBar0_mem r'
    gridBar1_mem := fun r' => by rw [hGA1All, hGA1All]; exact inv.gridBar1_mem r'
    metaRel_hist := fun s d hrel => by
      rw [hMRAll] at hrel
      obtain ⟨iRel, hlt, hget, huniq⟩ := inv.metaRel_hist s d hrel
      exact ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
        fun i occ ak m hi hne hacc => huniq i occ ak m (hAccSeg i occ _ _ _ hi hacc).2 hne hacc⟩
    metaFlag_unwritten := fun s d hnr i occ ak m hi hacc => by
      rw [hMRAll] at hnr
      exact inv.metaFlag_unwritten s d hnr i occ ak m (hAccSeg i occ _ _ _ hi hacc).2 hacc
    metaWait_synced := fun d s hlt => by
      rw [hMWAll] at hlt
      obtain ⟨hrel, iRel, iWait, h1, h2, hR, hW⟩ := inv.metaWait_synced d s hlt
      exact ⟨by rw [hMRAll]; exact hrel, iRel, iWait, h1, by simp; omega,
        by rw [List.getElem?_append_left (by omega)]; exact hR,
        by rw [List.getElem?_append_left h2]; exact hW⟩
    gridArr0_hist := fun d harr => by
      rw [hGA0All] at harr
      obtain ⟨iArr0, hlt, hget, hbef, hmw⟩ := inv.gridArr0_hist d harr
      refine ⟨iArr0, by simp; omega, by rw [List.getElem?_append_left hlt]; exact hget,
        fun i occ k hi hacc => hbef i occ k (hAccSeg i occ _ _ _ hi hacc).2 hacc,
        fun s => ?_⟩
      obtain ⟨iRel, iWait, h1, h2, hR, hW⟩ := hmw s
      exact ⟨iRel, iWait, h1, h2,
        by rw [List.getElem?_append_left (by omega)]; exact hR,
        by rw [List.getElem?_append_left (by omega)]; exact hW⟩
    gridWait0_synced := fun d p hw => by
      rw [hGW0All] at hw
      obtain ⟨h0, h1, iArr0, iW0, hlt1, hlt2, hA, hG, hmw⟩ := inv.gridWait0_synced d p hw
      refine ⟨by rw [hGA0All]; exact h0, by rw [hGA0All]; exact h1, iArr0, iW0, hlt1, by simp; omega,
        by rw [List.getElem?_append_left (by omega)]; exact hA,
        by rw [List.getElem?_append_left hlt2]; exact hG, fun s => ?_⟩
      obtain ⟨iRel, iWait, h1', h2', hR, hW⟩ := hmw s
      exact ⟨iRel, iWait, h1', h2',
        by rw [List.getElem?_append_left (by omega)]; exact hR,
        by rw [List.getElem?_append_left (by omega)]; exact hW⟩
    gridWait1_synced := fun d p hw => by
      rw [hGW1All] at hw
      obtain ⟨h0, h1⟩ := inv.gridWait1_synced d p hw
      exact ⟨by rw [hGA1All]; exact h0, by rw [hGA1All]; exact h1⟩
    compWait_synced := fun d s hlt => by
      rw [hCWAll] at hlt; rw [hCRAll]; exact inv.compWait_synced d s hlt
    hist_access := fun i occ addr ak m hi hacc => by
      obtain ⟨hlt, hget⟩ := hAccSeg i occ addr ak m hi hacc
      exact (inv.hist_access i occ addr ak m hget hacc).append hlt
  }, ?_⟩
  apply totalBudget_updateGhost_lt
  rw [hgEq]
  dsimp only [v']; split_ifs with hd
  · subst hd; simp [ghostBudget, pcRem]
  · have hge2 := pcRem_ge_two P r pid hvalid hd
    simp only [ghostBudget]; omega

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof
