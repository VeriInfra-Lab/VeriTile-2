import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#1468), part 4d: full per-iteration `Cursor.prepare`/`Cursor.resume` state machine

Executes the entire compiled V1 flat scan `cfg.compiledNodes` (`= v1CompiledScanNodes`
extracted from `Kernels.all_to_all_v_2d_kernel` for all 15 `SourceDType`s, both routes,
both `hasInputOff`, and all symbolic region names and constexprs with `MAJOR_ALIGN <= 1`)
cut-by-cut via `Cursor.prepare` and `Cursor.resume` across all `cfg.numIters` iterations
for every lane `t = w * 32 + l` (`w < cfg.numWarps`, `l < 32`).

Main theorem **`lane_prepare_cut`**: from every reachable `LanePhase` satisfying
`LaneStateInv`, `Cursor.prepare` succeeds with pure register code (`stmtsNoMem = true`)
and emits the exact compiled `SiteGroup` (load, store, or CTA barrier arrival/wait)
predicted by `nextCut`, with `Cursor.resume` preserving `LaneStateInv` at the strictly
advancing `nextPh` (`ph.rank < nextPh.rank`). -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.ScanIter
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.ScanBridge
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExtract
open VeriTile.Bench.AllToAllVdev2DOffset.ScanI32
open VeriTile.Bench.AllToAllVdev2DOffset.ScanExec
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open scoped BigOperators

open private
  visitWork visitNodes visitNode visitSite visitIterations
  lowerSite lowerDL lowerShmem shmemEventWork lowerExtra lowerWarpPremise lowerW4
  Prefix.run stepPrefixCode stepPrefixStmt iterationBindings natBindings intBindings
  singleton writeCode scalarResult intOrNatResult copyResult pointerResult projectAccess seedInactive
  operandName CallSite.operandType readOperand operandValue operandAddress
  pointerAddr threadCoord CallSite.checkedReading reordered validResultWord
  natReg intReg Advance Advance.more Advance.cut startsWith_iff_append
  from VeriTile.Dist.Frontend.TritonDist.Segments

private theorem opt_bind_some {α β : Type _} (a : α) (f : α → Option β) :
    (some a >>= f) = f a := rfl

private theorem opt_bind_some' {α β : Type _} (a : α) (f : α → Option β) :
    Option.bind (some a) f = f a := rfl

private theorem opt_pure_bind {α β : Type _} (a : α) (f : α → Option β) :
    (pure a >>= f) = f a := rfl

private theorem opt_pure_bind' {α β : Type _} (a : α) (f : α → Option β) :
    Option.bind (pure a) f = f a := rfl

private theorem tile_scalar_true : (Tile.scalar Bool.true : Tile .bool []).data PUnit.unit = Bool.true := rfl
private theorem tile_scalar_false : (Tile.scalar Bool.false : Tile .bool []).data PUnit.unit = Bool.false := rfl

private theorem ctrl_0_2_start (c : String) : (c ++ "_0_2") ++ "_start" = c ++ "_0_2_start" := by
  rw [String.append_assoc]; rfl
private theorem ctrl_0_2_stop (c : String) : (c ++ "_0_2") ++ "_stop" = c ++ "_0_2_stop" := by
  rw [String.append_assoc]; rfl
private theorem ctrl_0_2_step (c : String) : (c ++ "_0_2") ++ "_step" = c ++ "_0_2_step" := by
  rw [String.append_assoc]; rfl
private theorem ctrl_0_2_0_3 (c : String) : (c ++ "_0_2") ++ "_0_3" = c ++ "_0_2_0_3" := by
  rw [String.append_assoc]; rfl
private theorem ctrl_0_2_0_6 (c : String) : (c ++ "_0_2") ++ "_0_6" = c ++ "_0_2_0_6" := by
  rw [String.append_assoc]; rfl
private theorem ctrl_0_2_0_8 (c : String) : (c ++ "_0_2") ++ "_0_8" = c ++ "_0_2_0_8" := by
  rw [String.append_assoc]; rfl

private theorem tile_ptrAdd_scalar (r : RegionName) (o1 o2 : Nat) :
    Tile.ptrAdd .nil (Tile.scalar (r, o1)) (Tile.scalar o2) = Tile.scalar (r, o1 + o2) := rfl

private theorem tile_ptrAdd_raw (r : RegionName) (o1 o2 : Nat) :
    Tile.ptrAdd .nil ⟨fun _ => (r, o1)⟩ ⟨fun _ => o2⟩ = Tile.scalar (r, o1 + o2) := rfl

private theorem tile_ptrAdd_raw0 (r : RegionName) (o : Nat) :
    Tile.ptrAdd .nil ⟨fun _ => (r, 0)⟩ ⟨fun _ => o⟩ = Tile.scalar (r, o) := by
  unfold Tile.ptrAdd Tile.scalar
  congr 1; funext _
  exact congrArg (Prod.mk r) (Nat.zero_add o)

/-! ## Cumulative tile prefix arithmetic -/

/-- Cumulative prefix sum through tile `tileIdx` (stored in `partial_sum_ptr[tileIdx]`
in phase 2 and loaded as carry in phase 3 and the next iteration's phase 2). -/
def cumTilePrefix (nsplits : Nat) (x : Nat → Nat) (tileIdx : Nat) : Int :=
  ∑ m ∈ Finset.range (min nsplits ((tileIdx + 1) * 32)), (x m : Int)

theorem cumTilePrefix_fits_i32 (nsplits : Nat) (x : Nat → Nat)
    (hfit : Route.exclScan x nsplits < 2 ^ 31) (tileIdx : Nat) :
    0 ≤ cumTilePrefix nsplits x tileIdx ∧ cumTilePrefix nsplits x tileIdx < (2 ^ 31 : Int) ∧
      FitsI32 (cumTilePrefix nsplits x tileIdx) := by
  unfold cumTilePrefix
  have h0 : (0 : Int) ≤ ∑ m ∈ Finset.range (min nsplits ((tileIdx + 1) * 32)), (x m : Int) :=
    Finset.sum_nonneg fun _ _ => Int.natCast_nonneg _
  have hle : ∑ m ∈ Finset.range (min nsplits ((tileIdx + 1) * 32)), (x m : Int) ≤
      (Route.exclScan x nsplits : Int) := by
    rw [exclScan_eq_sum]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.min_le_left _ _))
      (fun _ _ _ => Int.natCast_nonneg _)
  have hlt : ∑ m ∈ Finset.range (min nsplits ((tileIdx + 1) * 32)), (x m : Int) < (2 ^ 31 : Int) := by
    omega
  exact ⟨h0, hlt, fitsI32_of_nonneg_lt h0 hlt⟩

private theorem sum_range_split_int' (f : Nat → Int) (a b : Nat) :
    ∑ m ∈ Finset.range (a + b), f m =
      (∑ m ∈ Finset.range a, f m) + ∑ j ∈ Finset.range b, f (a + j) := by
  induction b with
  | zero => simp
  | succ b ih =>
    rw [← Nat.add_assoc, Finset.sum_range_succ, Finset.sum_range_succ, ih, add_assoc]

/-- Phase-1 terminal lane value equals `tileSum`. -/
theorem phase1_last_eq_tileSum (nsplits : Nat) (x : Nat → Nat) (warpTaskId : Nat)
    (hpos : 0 < min 32 (nsplits - warpTaskId * 32)) :
    let validLen := min 32 (nsplits - warpTaskId * 32)
    windowSumInt (warpPrefixStages validLen) (phase1InitVec nsplits x (warpTaskId * 32))
      ⟨validLen - 1, by have := Nat.min_le_left 32 (nsplits - warpTaskId * 32); omega⟩ = tileSum nsplits x warpTaskId := by
  intro validLen
  rw [warpPrefixStages_eq_inclusivePrefix validLen (Nat.min_le_left _ _) _ _ (by dsimp; omega)]
  unfold warpInclusivePrefix phase1InitVec tileSum
  have hadd : validLen - 1 + 1 = validLen := by omega
  dsimp only
  rw [hadd]
  apply Finset.sum_congr rfl
  intro j hj
  rw [Finset.mem_range] at hj
  have hj32 : j < 32 := by omega
  simp [hj32]; intro h; omega

/-- Phase-1 exclusive local prefix for lane `l < validLen`. -/
theorem phase1_excl_eq_localSum (nsplits : Nat) (x : Nat → Nat) (tileStart : Nat)
    (l : Fin 32) (hl : l.val < min 32 (nsplits - tileStart)) :
    let validLen := min 32 (nsplits - tileStart)
    windowSumInt (warpPrefixStages validLen) (phase1InitVec nsplits x tileStart) l -
      (x (tileStart + l.val) : Int) =
      ∑ j ∈ Finset.range l.val, (x (tileStart + j) : Int) := by
  intro validLen
  rw [warpPrefixStages_eq_inclusivePrefix validLen (Nat.min_le_left _ _) _ l hl]
  unfold warpInclusivePrefix phase1InitVec
  have hsum : ∑ j ∈ Finset.range (l.val + 1),
      (if h : j < 32 then if j < validLen then (x (tileStart + j) : Int) else 0 else 0) =
      ∑ j ∈ Finset.range (l.val + 1), (x (tileStart + j) : Int) := by
    apply Finset.sum_congr rfl
    intro j hj
    rw [Finset.mem_range] at hj
    have hj32 : j < 32 := by omega
    have hjv : j < validLen := by omega
    simp [hj32, hjv]
  rw [hsum, Finset.sum_range_succ]
  omega

/-- Phase-2 value (plus previous iteration's carry when `0 < iter`) equals `cumTilePrefix`. -/
theorem phase2_eq_cumTilePrefix (nsplits numWarps iter : Nat)
    (hWpos : 0 < numWarps) (hWle : numWarps ≤ 32) (x : Nat → Nat)
    (l : Fin 32) (hl : l.val < min numWarps (cdiv nsplits 32 - iter * numWarps)) :
    let nt := min numWarps (cdiv nsplits 32 - iter * numWarps)
    let p2 := windowSumInt (warpPrefixStages nt) (phase2InitVec nsplits numWarps iter x) l
    (if 0 < iter then p2 + cumTilePrefix nsplits x (iter * numWarps - 1) else p2) =
      cumTilePrefix nsplits x (iter * numWarps + l.val) := by
  intro nt p2
  have hnt32 : nt ≤ 32 := le_trans (Nat.min_le_left _ _) hWle
  have hp2 : p2 = ∑ t ∈ Finset.range (l.val + 1), tileSum nsplits x (iter * numWarps + t) := by
    dsimp only [p2]
    rw [warpPrefixStages_eq_inclusivePrefix nt hnt32 _ l hl]
    unfold warpInclusivePrefix phase2InitVec
    apply Finset.sum_congr rfl
    intro j hj
    rw [Finset.mem_range] at hj
    have hj32 : j < 32 := by omega
    have hj1 : j < numWarps := by omega
    have hj2 : iter * numWarps + j < cdiv nsplits 32 := by omega
    simp [hj32, hj1]; intro h; omega
  rw [hp2]
  have hbound : iter * numWarps + (l.val + 1) ≤ cdiv nsplits 32 := by omega
  rw [sum_tileSums_eq nsplits x (iter * numWarps) (l.val + 1) hbound]
  have haddEq : iter * numWarps + (l.val + 1) = iter * numWarps + l.val + 1 := by omega
  rw [haddEq]
  have hlastStartLt : (iter * numWarps + l.val) * 32 < nsplits := by
    have hltTiles : iter * numWarps + l.val < cdiv nsplits 32 := by omega
    unfold cdiv at hltTiles
    have : iter * numWarps + l.val + 1 ≤ (nsplits + 32 - 1) / 32 := hltTiles
    have hmul := (Nat.le_div_iff_mul_le (by decide : 0 < 32)).mp this
    omega
  unfold cumTilePrefix
  split_ifs with hiterPos
  · have hmulPos : 1 ≤ iter * numWarps := Nat.mul_pos hiterPos hWpos
    have hsub : iter * numWarps - 1 + 1 = iter * numWarps := by omega
    have hprevEnd : min nsplits ((iter * numWarps - 1 + 1) * 32) = iter * numWarps * 32 := by
      rw [hsub]; omega
    rw [hprevEnd, add_comm, ← sum_range_split_int']
    congr 1
    have hleEnd : iter * numWarps * 32 ≤ min nsplits ((iter * numWarps + l.val + 1) * 32) := by
      have : iter * numWarps * 32 ≤ (iter * numWarps + l.val) * 32 :=
        Nat.mul_le_mul_right 32 (Nat.le_add_right _ _)
      have : iter * numWarps * 32 ≤ (iter * numWarps + l.val + 1) * 32 :=
        Nat.mul_le_mul_right 32 (by omega)
      omega
    exact congrArg Finset.range (Nat.add_sub_cancel' hleEnd)
  · have hiter0 : iter = 0 := by omega
    subst hiter0
    simp

/-- Phase-3 value equals `Route.exclScan x (warpTaskId * 32 + l.val)`. -/
theorem phase3_eq_exclScan (nsplits : Nat) (x : Nat → Nat) (warpTaskId : Nat)
    (l : Fin 32) (hl : l.val < min 32 (nsplits - warpTaskId * 32)) :
    let localExcl := ∑ j ∈ Finset.range l.val, (x (warpTaskId * 32 + j) : Int)
    (if 0 < warpTaskId then localExcl + cumTilePrefix nsplits x (warpTaskId - 1) else localExcl) =
      (Route.exclScan x (warpTaskId * 32 + l.val) : Int) := by
  intro localExcl
  rw [exclScan_eq_sum]
  split_ifs with hpos
  · unfold cumTilePrefix
    have hsub : warpTaskId - 1 + 1 = warpTaskId := by omega
    have hlt : warpTaskId * 32 < nsplits := by omega
    have hmin : min nsplits ((warpTaskId - 1 + 1) * 32) = warpTaskId * 32 := by rw [hsub]; omega
    rw [hmin, add_comm, ← sum_range_split_int']
  · have h0 : warpTaskId = 0 := by omega
    subst h0; simp [localExcl]

/-! ## Empty-code normalization for `visitWork` -/

/-- A `Work` item that is an empty `.code []` (a no-op in `visitWork`). -/
def isEmptyCode : Work → Bool
  | .code [] => Bool.true
  | _ => Bool.false

/-- Strip all no-op `.code []` entries from a cursor's work stack. -/
def stripEmptyCodes (ws : List Work) : List Work :=
  ws.filter (fun w => !isEmptyCode w)

theorem stripEmptyCodes_append (a b : List Work) :
    stripEmptyCodes (a ++ b) = stripEmptyCodes a ++ stripEmptyCodes b := by
  simp [stripEmptyCodes, List.filter_append]

private theorem stripEmptyCodes_code_nil : stripEmptyCodes [.code []] = [] := rfl

private theorem stripEmptyCodes_nil : stripEmptyCodes [] = [] := rfl

private theorem visitWork_cons_emptyCode (args : LaunchArgs) (rest : List Work)
    (ev : Prefix) (pc : Cursor) :
    visitWork args (.code [] :: rest) ev pc = visitWork args rest ev pc := by
  simp [visitWork, visitNodes]

theorem stripEmptyCodes_idem (ws : List Work) :
    stripEmptyCodes (stripEmptyCodes ws) = stripEmptyCodes ws := by
  induction ws with
  | nil => rfl
  | cons w rest ih =>
    unfold stripEmptyCodes at ih ⊢
    by_cases h : isEmptyCode w = Bool.true
    · simp [h, ih]
    · have hf : isEmptyCode w = Bool.false := by cases hm : isEmptyCode w; rfl; exact (h hm).elim
      simp [hf, ih]

/-- `visitWork` depends on `ws` only through `stripEmptyCodes ws`. -/
theorem visitWork_stripEmptyCodes (args : LaunchArgs) (ws : List Work) (ev : Prefix) (pc : Cursor) :
    match visitWork args ws ev pc, visitWork args (stripEmptyCodes ws) ev pc with
    | none, none => True
    | some ⟨e1, none⟩, some ⟨e2, none⟩ => e1 = e2
    | some ⟨e1, some (g1, k1)⟩, some ⟨e2, some (g2, k2)⟩ =>
      e1 = e2 ∧ g1 = g2 ∧ stripEmptyCodes k1.work = stripEmptyCodes k2.work ∧
      { k1 with work := [] } = { k2 with work := [] }
    | _, _ => False := by
  induction ws generalizing ev pc with
  | nil => simp [stripEmptyCodes, visitWork]
  | cons w rest ih =>
    by_cases hw : isEmptyCode w = Bool.true
    · cases w with
      | code body =>
        cases body with
        | nil =>
          simp only [stripEmptyCodes, List.filter_cons, isEmptyCode, Bool.not_true,
            Bool.false_eq_true, ↓reduceIte, visitWork_cons_emptyCode]
          exact ih ev pc
        | cons _ _ => simp [isEmptyCode] at hw
      | _ => simp [isEmptyCode] at hw
    · have hwF : isEmptyCode w = Bool.false := by
        cases h : isEmptyCode w
        · rfl
        · exact (hw h).elim
      have hfilt : stripEmptyCodes (w :: rest) = w :: stripEmptyCodes rest := by
        simp [stripEmptyCodes, hwF]
      rw [hfilt]
      cases w with
      | code body =>
        simp only [visitWork]
        cases hvn : visitNodes args body ev pc with
        | none => simp
        | some adv =>
          cases adv with
          | more p k => exact ih p k
          | cut p evt k =>
            simp [stripEmptyCodes_append, stripEmptyCodes_idem]
      | iterations bs body =>
        simp only [visitWork]
        cases hvi : visitIterations (visitNodes args body) body bs ev pc with
        | none => simp
        | some adv =>
          cases adv with
          | more p k => exact ih p k
          | cut p evt k =>
            simp [stripEmptyCodes_append, stripEmptyCodes_idem]
      | emit g =>
        simp [visitWork, stripEmptyCodes_idem]
      | finishWait site =>
        simp only [visitWork]
        have h := ih ev { pc with waits := site :: pc.waits }
        simpa [visitWork] using h

/-- Transport a `visitWork` cut result across any two work stacks with equal `stripEmptyCodes`. -/
theorem visitWork_of_strip {args : LaunchArgs} {ws₁ ws₂ : List Work} {ev : Prefix} {pc : Cursor}
    (heq : stripEmptyCodes ws₁ = stripEmptyCodes ws₂) :
    (∀ e, visitWork args ws₂ ev pc = some ⟨e, none⟩ →
      visitWork args ws₁ ev pc = some ⟨e, none⟩) ∧
    (∀ e g k₂, visitWork args ws₂ ev pc = some ⟨e, some (g, k₂)⟩ →
      ∃ k₁, visitWork args ws₁ ev pc = some ⟨e, some (g, k₁)⟩ ∧
        stripEmptyCodes k₁.work = stripEmptyCodes k₂.work ∧
        { k₁ with work := [] } = { k₂ with work := [] }) := by
  have h1 := visitWork_stripEmptyCodes args ws₁ ev pc
  have h2 := visitWork_stripEmptyCodes args ws₂ ev pc
  rw [heq] at h1
  constructor
  · intro e h
    rw [h] at h2
    cases hmid : visitWork args (stripEmptyCodes ws₂) ev pc with
    | none => rw [hmid] at h2; exact h2.elim
    | some rmid =>
      cases rmid with
      | mk evm nm =>
        cases nm with
        | some p => rw [hmid] at h2; exact h2.elim
        | none =>
          rw [hmid] at h2 h1
          cases hres : visitWork args ws₁ ev pc with
          | none => rw [hres] at h1; exact h1.elim
          | some r1 =>
            cases r1 with
            | mk ev1 n1 =>
              cases n1 with
              | some _ => rw [hres] at h1; exact h1.elim
              | none =>
                rw [hres] at h1
                have : ev1 = e := h1.trans h2.symm
                subst this; rfl
  · intro e g k₂ h
    rw [h] at h2
    cases hmid : visitWork args (stripEmptyCodes ws₂) ev pc with
    | none => rw [hmid] at h2; exact h2.elim
    | some rmid =>
      cases rmid with
      | mk evm nm =>
        cases nm with
        | none => rw [hmid] at h2; exact h2.elim
        | some pmid =>
          cases pmid with
          | mk gm km =>
            rw [hmid] at h2 h1
            obtain ⟨he2, hg2, hw2, hk2⟩ := h2
            cases hres : visitWork args ws₁ ev pc with
            | none => rw [hres] at h1; exact h1.elim
            | some r1 =>
              cases r1 with
              | mk ev1 n1 =>
                cases n1 with
                | none => rw [hres] at h1; exact h1.elim
                | some p1 =>
                  cases p1 with
                  | mk g1 k1 =>
                    rw [hres] at h1
                    obtain ⟨he1, hg1, hw1, hk1⟩ := h1
                    refine ⟨k1, ?_, hw1.trans hw2.symm, hk1.trans hk2.symm⟩
                    have heqE : ev1 = e := he1.trans he2.symm
                    have heqG : g1 = g := hg1.trans hg2.symm
                    subst heqE; subst heqG; rfl

/-! ## Canonical per-lane cut phases (`LanePhase`) and register invariants -/

/-- Exact cut checkpoints of a lane executing `cfg.compiledNodes`. -/
inductive LanePhase where
  | beforePrelude
  | afterP1Load (iter : Nat)
  | afterP1Store (iter : Nat)
  | beforeB1Wait (iter : Nat)
  | afterB1Wait (iter : Nat)
  | afterP2Load (iter : Nat)
  | afterP2Carry (iter : Nat)
  | afterP2Store (iter : Nat)
  | beforeB2Wait (iter : Nat)
  | afterB2Wait (iter : Nat)
  | afterP3Carry (iter : Nat)
  | afterP3Store (iter : Nat)
  deriving DecidableEq, Repr

/-- Strictly increasing linear rank of each checkpoint (for liveness/progress measures). -/
def LanePhase.rank : LanePhase → Nat
  | .beforePrelude => 0
  | .afterP1Load i => 11 * i + 1
  | .afterP1Store i => 11 * i + 2
  | .beforeB1Wait i => 11 * i + 3
  | .afterB1Wait i => 11 * i + 4
  | .afterP2Load i => 11 * i + 5
  | .afterP2Carry i => 11 * i + 6
  | .afterP2Store i => 11 * i + 7
  | .beforeB2Wait i => 11 * i + 8
  | .afterB2Wait i => 11 * i + 9
  | .afterP3Carry i => 11 * i + 10
  | .afterP3Store i => 11 * i + 11

/-- Number of CTA barrier arrivals already issued at checkpoint `ph`. -/
def LanePhase.arrivals : LanePhase → Nat
  | .beforePrelude => 0
  | .afterP1Load i | .afterP1Store i => 2 * i
  | .beforeB1Wait i | .afterB1Wait i | .afterP2Load i | .afterP2Carry i | .afterP2Store i => 2 * i + 1
  | .beforeB2Wait i | .afterB2Wait i | .afterP3Carry i | .afterP3Store i => 2 * i + 2

/-- Remaining loop iteration bindings from `nextIter` to `cfg.numIters - 1`. -/
def iterBindingsFrom (cfg : ScanConfig) (nextIter : Nat) : List Stmt :=
  ((List.range cfg.numIters).drop nextIter).map fun i =>
    .assign .int [] (cfg.layout.proc ++ "i") (.constInt (Int.ofNat i))

theorem iterBindingsFrom_eq_cons (cfg : ScanConfig) {i : Nat} (hi : i < cfg.numIters) :
    iterBindingsFrom cfg i =
      .assign .int [] (cfg.layout.proc ++ "i") (.constInt (Int.ofNat i)) ::
        iterBindingsFrom cfg (i + 1) := by
  unfold iterBindingsFrom
  have hdrop : (List.range cfg.numIters).drop i = i :: (List.range cfg.numIters).drop (i + 1) := by
    rw [List.drop_eq_getElem_cons (by simp [hi])]
    simp [hi]
  rw [hdrop]; rfl

theorem iterBindingsFrom_ge (cfg : ScanConfig) {i : Nat} (hi : cfg.numIters ≤ i) :
    iterBindingsFrom cfg i = [] := by
  unfold iterBindingsFrom
  rw [List.drop_eq_nil_of_le (by simp [hi])]; rfl

/-- Exact normalized `Work` tail of `scanSpecLoopBody` at each `LanePhase`. -/
def phaseWork (cfg : ScanConfig) (ph : LanePhase) : List Work :=
  let L := cfg.layout
  let s := L.siteBase
  let h := L.helperBase
  let loopCtrl := L.ctrl ++ "_0_2"
  let p1Ctrl := loopCtrl ++ "_0_3"
  let p2Ctrl := loopCtrl ++ "_0_6"
  let p3Ctrl := loopCtrl ++ "_0_8"
  let p1ShflCond := p1Ctrl ++ "_0_5"
  let p2ShflCond := p2Ctrl ++ "_0_5"
  let rI : Op .int [] := .ref .int [] (L.proc ++ "i")
  let rW : Op .nat [] := .ref .nat [] (L.proc ++ "warp_id")
  let rL : Op .nat [] := .ref .nat [] (L.proc ++ "lane_id")
  let rTot : Op .int [] := .ref .int [] (L.proc ++ "total_tiles")
  let rWtid : Op .int [] := .ref .int [] (L.proc ++ "warp_task_id")
  let rTstart : Op .int [] := .ref .int [] (L.proc ++ "tile_start")
  let rVlen : Op .int [] := .ref .int [] (L.proc ++ "valid_len")
  let rVal : Op .int [] := .ref .int [] (L.proc ++ "val")
  let rPinc : Op .int [] := .ref .int [] (L.proc ++ "prefix_inclusive")
  let rPtgt : Op .int [] := .ref .int [] (L.proc ++ "prefix_target")
  let rNti : Op .int [] := .ref .int [] (L.proc ++ "num_tiles_this_iter")
  let cWarps : Op .int [] := .castNatToInt (.constNat cfg.numWarps)
  let body := cfg.bodyNodes
  let tailAfterP1 := body.drop 2
  let tailAfterB1 := body.drop 3
  let tailAfterP2 := body.drop 5
  let tailAfterB2 := body.drop 6
  let p1AfterLd : List Node :=
    [.code [.assign .int [] (helper h) rVal,
            .assign .nat [] (helper (h + 1)) rL,
            .assign .int [] (helper (h + 2)) rVlen,
            .assign .int [] (helper (h + 3)) (.constInt 1),
            .assign .bool [] (p1ShflCond ++ "_condition") (guardOp (helper (h + 2)) (helper (h + 3)))],
     .branch (p1ShflCond ++ "_condition")
       (warpPrefixArmNodes cfg.storage (helper h) (helper (h + 1)) (helper (h + 2))
         (helper (h + 3)) (helper (h + 4)) p1ShflCond [s + 5, s + 6, s + 7, s + 8, s + 9]) [],
     .code [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper h)),
            .assign .int [] (L.proc ++ "prefix_target") (.sub .int .nil rPinc rVal),
            .assign .bool [] (p1Ctrl ++ "_0_8_condition")
              (.eq .int .nil (.castNatToInt rL) (.sub .int .nil rVlen (.constInt 1)))],
     .branch (p1Ctrl ++ "_0_8_condition")
       [.code [.assign .ptr [] (siteReg (s + 10) "_arg0")
                 (.ptrAdd .nil (.ptrBase cfg.psum) (.castIntToNat rWtid)),
               .assign .int [] (siteReg (s + 10) "_arg1") rPinc],
        .site (mkStoreSite (s + 10) cfg.storage)] []]
  let p2AfterCarry : List Node :=
    [.code [.assign .bool [] (p2Ctrl ++ "_0_8_condition") (.lt .int .nil (.castNatToInt rL) rNti)],
     .branch (p2Ctrl ++ "_0_8_condition")
       [.code [.assign .ptr [] (siteReg (s + 19) "_arg0")
                 (.ptrAdd .nil (.ptrBase cfg.psum)
                   (.castIntToNat (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rL)))),
               .assign .int [] (siteReg (s + 19) "_arg1") rPinc],
        .site (mkStoreSite (s + 19) cfg.storage)] []]
  let p2AfterLd : List Node :=
    [.code [.assign .int [] (helper (h + 5)) rVal,
            .assign .nat [] (helper (h + 6)) rL,
            .assign .int [] (helper (h + 7)) rNti,
            .assign .int [] (helper (h + 8)) (.constInt 1),
            .assign .bool [] (p2ShflCond ++ "_condition") (guardOp (helper (h + 7)) (helper (h + 8)))],
     .branch (p2ShflCond ++ "_condition")
       (warpPrefixArmNodes cfg.storage (helper (h + 5)) (helper (h + 6)) (helper (h + 7))
         (helper (h + 8)) (helper (h + 9)) p2ShflCond [s + 13, s + 14, s + 15, s + 16, s + 17]) [],
     .code [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper (h + 5))),
            .assign .bool [] (p2Ctrl ++ "_0_7_condition") (.gt .int .nil rI (.constInt 0))],
     .branch (p2Ctrl ++ "_0_7_condition")
       [.code [.assign .ptr [] (siteReg (s + 18) "_arg0")
                 (.ptrAdd .nil (.ptrBase cfg.psum)
                   (.castIntToNat (.sub .int .nil (.mul .int .nil rI cWarps) (.constInt 1))))],
        .site (mkLoadSite (s + 18) cfg.storage),
        .code [.assign .int [] (L.proc ++ "prefix_inclusive")
                 (.add .int .nil rPinc (.ref .int [] (siteReg (s + 18) "_result")))]] []] ++ p2AfterCarry
  let p3StoreNodes : List Node :=
    [.code [.assign .ptr [] (siteReg (s + 22) "_arg0")
              (.ptrAdd .nil (.ptrBase cfg.loc) (.castIntToNat (.add .int .nil rTstart (.castNatToInt rL)))),
            .assign .int [] (siteReg (s + 22) "_arg1") rPtgt],
     .site (mkStoreSite (s + 22) cfg.storage)]
  match ph with
  | .beforePrelude => [.code cfg.compiledNodes]
  | .afterP1Load i =>
    [.code [.code [.assign .int [] (L.proc ++ "val") (.ref .int [] (siteReg (s + 4) "_result"))]],
     .code p1AfterLd, .code tailAfterP1, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .afterP1Store i =>
    [.code tailAfterP1, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .beforeB1Wait i =>
    [.emit (syncWaitGroup cfg (2 * i + 1)), .code tailAfterB1, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .afterB1Wait i =>
    [.code tailAfterB1, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .afterP2Load i =>
    [.code [.code [.assign .int [] (L.proc ++ "val") (.ref .int [] (siteReg (s + 12) "_result"))]],
     .code p2AfterLd, .code tailAfterP2, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .afterP2Carry i =>
    [.code [.code [.assign .int [] (L.proc ++ "prefix_inclusive")
                     (.add .int .nil rPinc (.ref .int [] (siteReg (s + 18) "_result")))]],
     .code p2AfterCarry, .code tailAfterP2, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .afterP2Store i =>
    [.code tailAfterP2, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .beforeB2Wait i =>
    [.emit (syncWaitGroup cfg (2 * i + 2)), .code tailAfterB2, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .afterB2Wait i =>
    [.code tailAfterB2, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .afterP3Carry i =>
    [.code [.code [.assign .int [] (L.proc ++ "prefix_target")
                     (.add .int .nil rPtgt (.ref .int [] (siteReg (s + 21) "_result")))]],
     .code p3StoreNodes, .iterations (iterBindingsFrom cfg (i + 1)) body]
  | .afterP3Store i =>
    [.iterations (iterBindingsFrom cfg (i + 1)) body]

/-- Expected `Cursor.warpStep` at checkpoint `ph` for lane `t`. -/
def phaseWarpStep (cfg : ScanConfig) (t : Nat) : LanePhase → Nat
  | .beforePrelude => 0
  | .afterP1Load i => warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i
  | .afterP1Store i | .beforeB1Wait i | .afterB1Wait i | .afterP2Load i =>
    warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i +
      phase1Stages cfg.nsplits cfg.numWarps (t / 32) i
  | .afterP2Carry i | .afterP2Store i | .beforeB2Wait i | .afterB2Wait i
  | .afterP3Carry i | .afterP3Store i =>
    warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) (i + 1)

/-- Expected `Cursor.returned` at checkpoint `ph` for lane `t`. -/
def phaseReturned (cfg : ScanConfig) (x : Nat → Nat) (t : Nat) :
    LanePhase → Option (ResultRegister × List (Nat × MemCell))
  | .afterP1Load i =>
    let tileStart := (i * cfg.numWarps + t / 32) * 32
    some (⟨siteReg (cfg.layout.siteBase + 4) "_result", .int, []⟩,
      [(0, .of .int (x (tileStart + t % 32) : Int))])
  | .afterP2Load i =>
    some (⟨siteReg (cfg.layout.siteBase + 12) "_result", .int, []⟩,
      [(0, .of .int (tileSum cfg.nsplits x (i * cfg.numWarps + t % 32)))])
  | .afterP2Carry i =>
    some (⟨siteReg (cfg.layout.siteBase + 18) "_result", .int, []⟩,
      [(0, .of .int (cumTilePrefix cfg.nsplits x (i * cfg.numWarps - 1)))])
  | .afterP3Carry i =>
    some (⟨siteReg (cfg.layout.siteBase + 21) "_result", .int, []⟩,
      [(0, .of .int (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + t / 32 - 1)))])
  | _ => none

/-- Initial registers supplied by V1's `pid == 0` prologue right before the output scan:
`M = cfg.M`, `N = cfg.N`, `out_splits = (cfg.outs, 0)`. -/
def LaneInitRegs (cfg : ScanConfig) (s : BlockState) : Prop :=
  s.regs .nat [] "M" = some (Tile.scalar cfg.M) ∧
  s.regs .nat [] "N" = some (Tile.scalar cfg.N) ∧
  s.regs .ptr [] "out_splits" = some (Tile.scalar (cfg.outs, 0))

/-- Persistent post-prelude registers preserved across every iteration of the scan loop. -/
def BaseRegs (cfg : ScanConfig) (t : Nat) (s : BlockState) : Prop :=
  let L := cfg.layout
  s.regs .ptr [] "out_splits" = some (Tile.scalar (cfg.outs, 0)) ∧
  s.regs .int [] (L.procNext ++ "nsplits") = some (Tile.scalar (cfg.nsplits : Int)) ∧
  s.regs .nat [] (L.proc ++ "lane_id") = some (Tile.scalar (t % 32)) ∧
  s.regs .nat [] (L.proc ++ "warp_id") = some (Tile.scalar (t / 32)) ∧
  s.regs .int [] (L.proc ++ "total_tiles") = some (Tile.scalar (cfg.totalTiles : Int)) ∧
  s.regs .int [] (L.proc ++ "iters") = some (Tile.scalar (cfg.numIters : Int))

/-- Per-iteration header registers (`i`, `warp_task_id`, `tile_start`, `valid_len`). -/
def IterRegs (cfg : ScanConfig) (t iter : Nat) (s : BlockState) : Prop :=
  let L := cfg.layout
  let wtid := iter * cfg.numWarps + t / 32
  let tstart := wtid * 32
  BaseRegs cfg t s ∧
  s.regs .int [] (L.proc ++ "i") = some (Tile.scalar (iter : Int)) ∧
  s.regs .int [] (L.proc ++ "warp_task_id") = some (Tile.scalar (wtid : Int)) ∧
  s.regs .int [] (L.proc ++ "tile_start") = some (Tile.scalar (tstart : Int)) ∧
  s.regs .int [] (L.proc ++ "valid_len") = some (Tile.scalar (min 32 ((cfg.nsplits : Int) - (tstart : Int))))

/-- Phase-specific register invariant at checkpoint `ph`. -/
def PhaseRegs (cfg : ScanConfig) (x : Nat → Nat) (t : Nat) (ph : LanePhase) (s : BlockState) : Prop :=
  let L := cfg.layout
  let w := t / 32
  let l := t % 32
  match ph with
  | .beforePrelude => LaneInitRegs cfg s
  | .afterP1Load i =>
    let tstart := (i * cfg.numWarps + w) * 32
    i < cfg.numIters ∧ l < min 32 (cfg.nsplits - tstart) ∧ IterRegs cfg t i s
  | .afterP1Store i =>
    let tstart := (i * cfg.numWarps + w) * 32
    let vl := min 32 (cfg.nsplits - tstart)
    i < cfg.numIters ∧ 0 < vl ∧ l = vl - 1 ∧ IterRegs cfg t i s ∧
    s.regs .int [] (L.proc ++ "prefix_target") =
      some (Tile.scalar (∑ j ∈ Finset.range l, (x (tstart + j) : Int)))
  | .beforeB1Wait i | .afterB1Wait i =>
    let tstart := (i * cfg.numWarps + w) * 32
    let vl := min 32 (cfg.nsplits - tstart)
    i < cfg.numIters ∧ IterRegs cfg t i s ∧
    (l < vl → s.regs .int [] (L.proc ++ "prefix_target") =
      some (Tile.scalar (∑ j ∈ Finset.range l, (x (tstart + j) : Int))))
  | .afterP2Load i =>
    let tstart := (i * cfg.numWarps + w) * 32
    let vl := min 32 (cfg.nsplits - tstart)
    let nt := min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps)
    i < cfg.numIters ∧ w = 0 ∧ l < nt ∧ IterRegs cfg t i s ∧
    s.regs .int [] (L.proc ++ "num_tiles_this_iter") = some (Tile.scalar (nt : Int)) ∧
    (l < vl → s.regs .int [] (L.proc ++ "prefix_target") =
      some (Tile.scalar (∑ j ∈ Finset.range l, (x (tstart + j) : Int))))
  | .afterP2Carry i =>
    let tstart := (i * cfg.numWarps + w) * 32
    let vl := min 32 (cfg.nsplits - tstart)
    let nt := min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps)
    i < cfg.numIters ∧ 0 < i ∧ w = 0 ∧ IterRegs cfg t i s ∧
    s.regs .int [] (L.proc ++ "num_tiles_this_iter") = some (Tile.scalar (nt : Int)) ∧
    s.regs .int [] (L.proc ++ "prefix_inclusive") =
      some (Tile.scalar (windowSumInt (warpPrefixStages nt)
        (phase2InitVec cfg.nsplits cfg.numWarps i x) ⟨l, Nat.mod_lt t (by decide)⟩)) ∧
    (l < vl → s.regs .int [] (L.proc ++ "prefix_target") =
      some (Tile.scalar (∑ j ∈ Finset.range l, (x (tstart + j) : Int))))
  | .afterP2Store i | .beforeB2Wait i | .afterB2Wait i =>
    let tstart := (i * cfg.numWarps + w) * 32
    let vl := min 32 (cfg.nsplits - tstart)
    i < cfg.numIters ∧ IterRegs cfg t i s ∧
    (l < vl → s.regs .int [] (L.proc ++ "prefix_target") =
      some (Tile.scalar (∑ j ∈ Finset.range l, (x (tstart + j) : Int))))
  | .afterP3Carry i =>
    let wtid := i * cfg.numWarps + w
    let tstart := wtid * 32
    let vl := min 32 (cfg.nsplits - tstart)
    i < cfg.numIters ∧ l < vl ∧ 0 < wtid ∧ IterRegs cfg t i s ∧
    s.regs .int [] (L.proc ++ "prefix_target") =
      some (Tile.scalar (∑ j ∈ Finset.range l, (x (tstart + j) : Int)))
  | .afterP3Store i =>
    i < cfg.numIters ∧ BaseRegs cfg t s

/-- Full per-lane cursor + register invariant at checkpoint `ph`. -/
structure LaneStateInv (cfg : ScanConfig) (x : Nat → Nat) (t : Nat)
    (ph : LanePhase) (pc : Cursor) (s : BlockState) : Prop where
  work : stripEmptyCodes pc.work = phaseWork cfg ph
  wholeSimt : pc.wholeSimt = Bool.true
  notInvalid : pc.invalid = Bool.false
  readLanes : pc.readLanes = []
  ctaPhase : pc.ctaPhase = ph.arrivals
  warpStep : pc.warpStep = phaseWarpStep cfg t ph
  returned : pc.returned = phaseReturned cfg x t ph
  regs : PhaseRegs cfg x t ph s

private theorem laneStateInv_of_strip {cfg : ScanConfig} {x : Nat → Nat} {t : Nat}
    {ph : LanePhase} {k1 k2 : Cursor} {grp : SiteGroup} {vs : List (Option MemCell)} {st : BlockState}
    (h : LaneStateInv cfg x t ph (k2.resume grp vs) st)
    (hstrip : stripEmptyCodes k1.work = stripEmptyCodes k2.work)
    (hfields : ({ k1 with work := [] } : Cursor) = { k2 with work := [] }) :
    LaneStateInv cfg x t ph (k1.resume grp vs) st := by
  have h1 : k1.regionRound = k2.regionRound ∧ k1.ctaPhase = k2.ctaPhase ∧
      k1.gridPhase = k2.gridPhase ∧ k1.teamPhase = k2.teamPhase ∧
      k1.waits = k2.waits ∧ k1.readLanes = k2.readLanes ∧
      k1.returned = k2.returned ∧ k1.invalid = k2.invalid ∧
      k1.wholeSimt = k2.wholeSimt ∧ k1.warpStep = k2.warpStep ∧
      k1.gridPoll = k2.gridPoll ∧ k1.deliveredCount = k2.deliveredCount := by
    cases k1; cases k2; simp only [Cursor.mk.injEq] at hfields
    rcases hfields with ⟨_, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩
    exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩
  have hresW : (k1.resume grp vs).work = k1.work ∧ (k2.resume grp vs).work = k2.work := by
    unfold Cursor.resume
    cases grp.readLane with
    | none => exact ⟨rfl, rfl⟩
    | some r =>
      cases vs with
      | nil => exact ⟨rfl, rfl⟩
      | cons v rest =>
        cases v with
        | none => exact ⟨rfl, rfl⟩
        | some value =>
          cases rest with
          | cons _ _ => exact ⟨rfl, rfl⟩
          | nil =>
            dsimp only
            split <;> first | exact ⟨rfl, rfl⟩ | (split <;> exact ⟨rfl, rfl⟩)
  have hresEq : ({ k1.resume grp vs with work := [] } : Cursor) = { k2.resume grp vs with work := [] } := by
    cases k1; cases k2
    rcases h1 with ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    unfold Cursor.resume
    cases grp.readLane with
    | none => rfl
    | some r =>
      cases vs with
      | nil => rfl
      | cons v rest =>
        cases v with
        | none => rfl
        | some value =>
          cases rest with
          | cons _ _ => rfl
          | nil =>
            dsimp only
            split <;> first | rfl | (split <;> rfl)
  have hrf : (k1.resume grp vs).wholeSimt = (k2.resume grp vs).wholeSimt ∧
      (k1.resume grp vs).invalid = (k2.resume grp vs).invalid ∧
      (k1.resume grp vs).readLanes = (k2.resume grp vs).readLanes ∧
      (k1.resume grp vs).ctaPhase = (k2.resume grp vs).ctaPhase ∧
      (k1.resume grp vs).warpStep = (k2.resume grp vs).warpStep ∧
      (k1.resume grp vs).returned = (k2.resume grp vs).returned := by
    have := congrArg Cursor.wholeSimt hresEq
    have := congrArg Cursor.invalid hresEq
    have := congrArg Cursor.readLanes hresEq
    have := congrArg Cursor.ctaPhase hresEq
    have := congrArg Cursor.warpStep hresEq
    have := congrArg Cursor.returned hresEq
    exact ⟨‹_›, ‹_›, ‹_›, ‹_›, ‹_›, ‹_›⟩
  exact ⟨by rw [hresW.1, hstrip, ← hresW.2]; exact h.work,
    hrf.1.trans h.wholeSimt, hrf.2.1.trans h.notInvalid, hrf.2.2.1.trans h.readLanes,
    hrf.2.2.2.1.trans h.ctaPhase, hrf.2.2.2.2.1.trans h.warpStep, hrf.2.2.2.2.2.trans h.returned, h.regs⟩

/-- Initial state satisfies `LaneStateInv` at `.beforePrelude`. -/
theorem start_laneStateInv (cfg : ScanConfig) (x : Nat → Nat) (t : Nat) (s : BlockState)
    (hinit : LaneInitRegs cfg s) :
    LaneStateInv cfg x t .beforePrelude cfg.startCursor s where
  work := by simp [ScanConfig.startCursor, phaseWork, stripEmptyCodes, isEmptyCode,
    ScanConfig.compiledNodes, scanSpecNodes, scanSpecPrelude]
  wholeSimt := rfl
  notInvalid := rfl
  readLanes := rfl
  ctaPhase := rfl
  warpStep := rfl
  returned := rfl
  regs := hinit

/-! ## Exact deterministic cut descriptor (`LaneCut` and `nextCut`) -/

/-- Exact cut emitted by `Cursor.prepare` at a `LanePhase`.
For load events, `loadSpec?` names the exact `(addr, expectedVal)` read from memory;
for store and barrier events, `loadSpec? = none`. -/
inductive LaneCut where
  | finish
  | emit (grp : SiteGroup) (nextPh : LanePhase) (loadSpec? : Option (Addr × Int))

/-- Exact next cut entering iteration `i` (or `.finish` if `i ≥ cfg.numIters`). -/
def firstCutOfIter (cfg : ScanConfig) (x : Nat → Nat) (t i : Nat) : LaneCut :=
  if _hi : i < cfg.numIters then
    let w := t / 32
    let l := t % 32
    let wtid := i * cfg.numWarps + w
    let tstart := wtid * 32
    let vl := min 32 (cfg.nsplits - tstart)
    if l < vl then
      .emit (loadSiteGroup (cfg.layout.siteBase + 4) (cfg.outsAddr (tstart + l)))
        (.afterP1Load i) (some (cfg.outsAddr (tstart + l), (x (tstart + l) : Int)))
    else
      .emit (syncArrGroup cfg) (.beforeB1Wait i) none
  else
    .finish

/-- Exact next cut from any `LanePhase` `ph`. -/
def nextCut (cfg : ScanConfig) (x : Nat → Nat) (t : Nat) (ph : LanePhase) : LaneCut :=
  let s := cfg.layout.siteBase
  let w := t / 32
  let l := t % 32
  match ph with
  | .beforePrelude => firstCutOfIter cfg x t 0
  | .afterP1Load i =>
    let wtid := i * cfg.numWarps + w
    let vl := min 32 (cfg.nsplits - wtid * 32)
    if l = vl - 1 then
      .emit (storeSiteGroup (s + 10) (cfg.psumAddr wtid) (tileSum cfg.nsplits x wtid))
        (.afterP1Store i) none
    else
      .emit (syncArrGroup cfg) (.beforeB1Wait i) none
  | .afterP1Store i => .emit (syncArrGroup cfg) (.beforeB1Wait i) none
  | .beforeB1Wait i => .emit (syncWaitGroup cfg (2 * i + 1)) (.afterB1Wait i) none
  | .afterB1Wait i =>
    let nt := min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps)
    if w = 0 then
      if l < nt then
        .emit (loadSiteGroup (s + 12) (cfg.psumAddr (i * cfg.numWarps + l)))
          (.afterP2Load i) (some (cfg.psumAddr (i * cfg.numWarps + l), tileSum cfg.nsplits x (i * cfg.numWarps + l)))
      else if 0 < i then
        .emit (loadSiteGroup (s + 18) (cfg.psumAddr (i * cfg.numWarps - 1)))
          (.afterP2Carry i) (some (cfg.psumAddr (i * cfg.numWarps - 1), cumTilePrefix cfg.nsplits x (i * cfg.numWarps - 1)))
      else
        .emit (syncArrGroup cfg) (.beforeB2Wait i) none
    else
      .emit (syncArrGroup cfg) (.beforeB2Wait i) none
  | .afterP2Load i =>
    if 0 < i then
      .emit (loadSiteGroup (s + 18) (cfg.psumAddr (i * cfg.numWarps - 1)))
        (.afterP2Carry i) (some (cfg.psumAddr (i * cfg.numWarps - 1), cumTilePrefix cfg.nsplits x (i * cfg.numWarps - 1)))
    else
      .emit (storeSiteGroup (s + 19) (cfg.psumAddr (i * cfg.numWarps + l))
        (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + l)))
        (.afterP2Store i) none
  | .afterP2Carry i =>
    let nt := min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps)
    if l < nt then
      .emit (storeSiteGroup (s + 19) (cfg.psumAddr (i * cfg.numWarps + l))
        (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + l)))
        (.afterP2Store i) none
    else
      .emit (syncArrGroup cfg) (.beforeB2Wait i) none
  | .afterP2Store i => .emit (syncArrGroup cfg) (.beforeB2Wait i) none
  | .beforeB2Wait i => .emit (syncWaitGroup cfg (2 * i + 2)) (.afterB2Wait i) none
  | .afterB2Wait i =>
    let wtid := i * cfg.numWarps + w
    let tstart := wtid * 32
    let vl := min 32 (cfg.nsplits - tstart)
    if l < vl then
      if 0 < wtid then
        .emit (loadSiteGroup (s + 21) (cfg.psumAddr (wtid - 1)))
          (.afterP3Carry i) (some (cfg.psumAddr (wtid - 1), cumTilePrefix cfg.nsplits x (wtid - 1)))
      else
        .emit (storeSiteGroup (s + 22) (cfg.locAddr (tstart + l)) (Route.exclScan x (tstart + l) : Int))
          (.afterP3Store i) none
    else
      firstCutOfIter cfg x t (i + 1)
  | .afterP3Carry i =>
    let tstart := (i * cfg.numWarps + w) * 32
    .emit (storeSiteGroup (s + 22) (cfg.locAddr (tstart + l)) (Route.exclScan x (tstart + l) : Int))
      (.afterP3Store i) none
  | .afterP3Store i => firstCutOfIter cfg x t (i + 1)

theorem nextCut_rank_lt (cfg : ScanConfig) (x : Nat → Nat) (t : Nat) (ph : LanePhase)
    (grp : SiteGroup) (nextPh : LanePhase) (ls? : Option (Addr × Int))
    (h : nextCut cfg x t ph = .emit grp nextPh ls?) :
    ph.rank < nextPh.rank := by
  cases ph with
  | beforePrelude =>
    simp only [nextCut, firstCutOfIter] at h
    split_ifs at h <;> cases h <;> simp [LanePhase.rank]
  | afterP1Load i =>
    simp only [nextCut] at h; split_ifs at h <;> cases h <;> simp [LanePhase.rank]
  | afterP1Store i => simp only [nextCut] at h; cases h; simp [LanePhase.rank]
  | beforeB1Wait i => simp only [nextCut] at h; cases h; simp [LanePhase.rank]
  | afterB1Wait i =>
    simp only [nextCut] at h; split_ifs at h <;> cases h <;> simp [LanePhase.rank] <;> omega
  | afterP2Load i =>
    simp only [nextCut] at h; split_ifs at h <;> cases h <;> simp [LanePhase.rank] <;> omega
  | afterP2Carry i =>
    simp only [nextCut] at h; split_ifs at h <;> cases h <;> simp [LanePhase.rank] <;> omega
  | afterP2Store i => simp only [nextCut] at h; cases h; simp [LanePhase.rank]
  | beforeB2Wait i => simp only [nextCut] at h; cases h; simp [LanePhase.rank]
  | afterB2Wait i =>
    simp only [nextCut, firstCutOfIter] at h
    split_ifs at h <;> cases h <;> simp [LanePhase.rank] <;> omega
  | afterP3Carry i => simp only [nextCut] at h; cases h; simp [LanePhase.rank]
  | afterP3Store i =>
    simp only [nextCut, firstCutOfIter] at h
    split_ifs at h <;> cases h <;> simp [LanePhase.rank] <;> omega

/-! ## Register-name disjointness helpers -/

private theorem scanLayout_disj_helpers (cfg : ScanConfig) :
    let L := cfg.layout
    let s := L.siteBase
    let h := L.helperBase
    let p1ShflCond := (L.ctrl ++ "_0_2_0_3") ++ "_0_5"
    let p2ShflCond := (L.ctrl ++ "_0_2_0_6") ++ "_0_5"
    (helper h ≠ helper (h + 1) ∧ helper h ≠ helper (h + 2) ∧ helper h ≠ helper (h + 3) ∧ helper h ≠ helper (h + 4) ∧
     helper (h + 1) ≠ helper (h + 2) ∧ helper (h + 1) ≠ helper (h + 3) ∧ helper (h + 1) ≠ helper (h + 4) ∧
     helper (h + 2) ≠ helper (h + 3) ∧ helper (h + 2) ≠ helper (h + 4) ∧ helper (h + 3) ≠ helper (h + 4)) ∧
    (helper (h + 5) ≠ helper (h + 6) ∧ helper (h + 5) ≠ helper (h + 7) ∧ helper (h + 5) ≠ helper (h + 8) ∧ helper (h + 5) ≠ helper (h + 9) ∧
     helper (h + 6) ≠ helper (h + 7) ∧ helper (h + 6) ≠ helper (h + 8) ∧ helper (h + 6) ≠ helper (h + 9) ∧
     helper (h + 7) ≠ helper (h + 8) ∧ helper (h + 7) ≠ helper (h + 9) ∧ helper (h + 8) ≠ helper (h + 9)) ∧
    (∀ j < 5, ∀ suf,
      siteReg (s + 5 + j) suf ≠ helper h ∧ siteReg (s + 5 + j) suf ≠ helper (h + 1) ∧
      siteReg (s + 5 + j) suf ≠ helper (h + 2) ∧ siteReg (s + 5 + j) suf ≠ helper (h + 3) ∧
      siteReg (s + 5 + j) suf ≠ helper (h + 4)) ∧
    (∀ j < 5, ∀ suf,
      siteReg (s + 13 + j) suf ≠ helper (h + 5) ∧ siteReg (s + 13 + j) suf ≠ helper (h + 6) ∧
      siteReg (s + 13 + j) suf ≠ helper (h + 7) ∧ siteReg (s + 13 + j) suf ≠ helper (h + 8) ∧
      siteReg (s + 13 + j) suf ≠ helper (h + 9)) ∧
    (∀ c : String, c.startsWith p1ShflCond →
      c ≠ helper h ∧ c ≠ helper (h + 1) ∧ c ≠ helper (h + 2) ∧ c ≠ helper (h + 3) ∧ c ≠ helper (h + 4)) ∧
    (∀ c : String, c.startsWith p2ShflCond →
      c ≠ helper (h + 5) ∧ c ≠ helper (h + 6) ∧ c ≠ helper (h + 7) ∧ c ≠ helper (h + 8) ∧ c ≠ helper (h + 9)) := by
  dsimp only [ScanConfig.layout]; cases hcfg : cfg.hasInputOff <;> refine ⟨by decide, by decide, ?_, ?_, ?_, ?_⟩
  all_goals
    first
    | (intro j hj suf
       interval_cases j <;>
         refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
         (intro heq; have := congrArg String.toList heq;
          simp [siteReg, helper, String.toList_append] at this))
    | (intro c hc
       obtain ⟨rest, rfl⟩ := (startsWith_iff_append c _ (by decide)).mp hc
       refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
         (intro heq; have := congrArg String.toList heq;
          simp [scanLayout, helper, String.toList_append] at this))

private theorem ne_of_prefix {a b : String} (p : String)
    (ha : a.startsWith p = Bool.true) (hb : b.startsWith p = Bool.false) : a ≠ b :=
  fun h => by subst h; rw [ha] at hb; cases hb

/-! ## Helper: `stmtsNoMem` for `Prefix.run` / `visitSite` / `visitWork` -/

private theorem stmtsNoMem_append {a b : List Stmt}
    (ha : stmtsNoMem a = Bool.true) (hb : stmtsNoMem b = Bool.true) :
    stmtsNoMem (a ++ b) = Bool.true := by
  induction a with
  | nil => exact hb
  | cons x xs ih =>
    simp only [List.cons_append, stmtsNoMem, Bool.and_eq_true] at ha ⊢
    exact ⟨ha.1, ih ha.2⟩

/-- Every `Work` item in `workNoMem` has `nodesNoMem = true` on all `.code`/`.iterations` items. -/
def workNoMem : Work → Bool
  | .code body => nodesNoMem body
  | .iterations bs body => stmtsNoMem bs && nodesNoMem body
  | .emit _ => Bool.true
  | .finishWait _ => Bool.true

def worksNoMem : List Work → Bool
  | [] => Bool.true
  | w :: rest => workNoMem w && worksNoMem rest

private theorem worksNoMem_append (a b : List Work) :
    worksNoMem (a ++ b) = (worksNoMem a && worksNoMem b) := by
  induction a with
  | nil => simp [worksNoMem]
  | cons x xs ih => simp [worksNoMem, ih, Bool.and_assoc]

private theorem prefixRun_noMem {ev : Prefix} {ss : List Stmt} {ev' : Prefix}
    (h1 : stmtsNoMem ev.code = Bool.true) (h2 : stmtsNoMem ss = Bool.true)
    (hrun : Prefix.run ev ss = some ev') : stmtsNoMem ev'.code = Bool.true := by
  unfold Prefix.run at hrun
  cases hst : stepPrefixCode ss ev.state with
  | none => simp [hst] at hrun
  | some s' =>
    simp only [hst, Option.bind_some] at hrun
    by_cases hga : noAtomicStmts ss = Bool.true
    · simp [hga, guard] at hrun
      cases hrun
      exact stmtsNoMem_append h1 h2
    · have hgaF : noAtomicStmts ss = Bool.false := by
        cases h : noAtomicStmts ss
        · rfl
        · exact (hga h).elim
      simp [hgaF, guard] at hrun

private theorem lowerWarpPremise_noMem {args : LaunchArgs} {pc k : Cursor} {site : CallSite}
    {call : LanguageExtra.Call} {work : List Work}
    (hl : lowerWarpPremise args pc site call = some (k, work)) :
    worksNoMem work = Bool.true := by
  have hir : ∀ s v st, intOrNatResult s v = some st → stmtNoMem st = Bool.true := by
    intro s v st h
    unfold intOrNatResult at h
    obtain ⟨dest, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases hdt : dest.dtype with
    | int => simp [hdt] at h; cases h; rfl
    | nat => simp [hdt] at h; rcases h with ⟨_, rfl⟩; rfl
    | _ => simp [hdt] at h
  unfold lowerWarpPremise at hl
  obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
  cases hca : args.agent <;> simp only [hca] at hl
  · cases hl
  · cases hl
  · cases hl
  · rename_i c g t
    cases g with
    | succ _ => cases hl
    | zero =>
      obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
      cases call with
      | laneid =>
        obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        obtain ⟨st, hst, hl⟩ := Option.bind_eq_some_iff.mp hl
        cases hl; simp [worksNoMem, workNoMem, writeCode, nodesNoMem, nodeNoMem, stmtsNoMem, hir _ _ _ hst]
      | shuffle _ _ _ _ =>
        obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        obtain ⟨st, hst, hl⟩ := Option.bind_eq_some_iff.mp hl
        cases hl; simp [worksNoMem, workNoMem, writeCode, nodesNoMem, nodeNoMem, stmtsNoMem, hir _ _ _ hst]
      | _ => simp at hl

private theorem lowerSite_noMem {args : LaunchArgs} {pc k : Cursor} {state : BlockState}
    {site : CallSite} {work : List Work}
    (hl : lowerSite args pc state site = some (k, work)) :
    worksNoMem work = Bool.true := by
  -- Every `writeCode st` created by `lowerSite` is a `.assign` of `.constNat`/`.constInt`/`.constBool`/`.ref`/`.ptrAdd`
  -- and every `.emit` / `.finishWait` has `workNoMem = true`.
  unfold lowerSite at hl
  have hwc : ∀ st, stmtNoMem st = Bool.true → workNoMem (writeCode st) = Bool.true := by
    intro st hst; simp [writeCode, workNoMem, nodesNoMem, nodeNoMem, stmtsNoMem, hst]
  have hsr : ∀ s n st, scalarResult s n = some st → stmtNoMem st = Bool.true := by
    intro s n st h
    unfold scalarResult at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h; rfl
  have hir : ∀ s v st, intOrNatResult s v = some st → stmtNoMem st = Bool.true := by
    intro s v st h
    unfold intOrNatResult at h
    obtain ⟨dest, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases hdt : dest.dtype with
    | int => simp [hdt] at h; cases h; rfl
    | nat => simp [hdt] at h; rcases h with ⟨_, rfl⟩; rfl
    | _ => simp [hdt] at h
  have hcr : ∀ s src st, copyResult s src = some st → stmtNoMem st = Bool.true := by
    intro s src st h
    unfold copyResult at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h; rfl
  have hpr : ∀ a s p st, pointerResult a s p = some st → stmtNoMem st = Bool.true := by
    intro a s p st h
    unfold pointerResult at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h; rfl
  have hsing_nm : ∀ e : Event, workNoMem (singleton e) = Bool.true := fun _ => rfl
  have hmap_sing : ∀ {α : Type} (xs : List α) (f : α → Event),
      worksNoMem (xs.map fun e => (singleton (f e) : Work)) = Bool.true := by
    intro α xs f
    induction xs with
    | nil => rfl
    | cons _ _ ih => simpa [worksNoMem, hsing_nm] using ih
  split at hl
  · -- dl
    unfold lowerDL at hl
    obtain ⟨plan, _, hl⟩ := Option.bind_eq_some_iff.mp hl
    cases plan with
    | scalar n =>
      obtain ⟨st, hst, hl⟩ := Option.bind_eq_some_iff.mp hl
      cases hl; simp only [worksNoMem, hwc st (hsr _ _ _ hst)]; rfl
    | address p =>
      obtain ⟨st, hst, hl⟩ := Option.bind_eq_some_iff.mp hl
      cases hl; simp only [worksNoMem, hwc st (hpr _ _ _ _ hst)]; rfl
    | event e => cases hl; rfl
    | wait req =>
      obtain ⟨st, hst, hl⟩ := Option.bind_eq_some_iff.mp hl
      cases hl
      rw [worksNoMem_append, hmap_sing]
      simp only [worksNoMem, hwc st (hsr _ _ _ hst)]; rfl
    | afterWait src _ =>
      obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
      obtain ⟨st, hst, hl⟩ := Option.bind_eq_some_iff.mp hl
      cases hl; simp only [worksNoMem, hwc st (hcr _ _ _ hst)]; rfl
    | simt _ => cases hl
  · -- shmem
    unfold lowerShmem at hl
    obtain ⟨plan, _, hl⟩ := Option.bind_eq_some_iff.mp hl
    cases plan with
    | event e =>
      obtain ⟨w, hw, hl⟩ := Option.bind_eq_some_iff.mp hl
      cases hl
      unfold shmemEventWork at hw
      cases hsd : site.dest with
      | none => simp [hsd] at hw; cases hw; rfl
      | some d =>
        simp only [hsd] at hw
        split at hw
        · obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
          split at hw
          · obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
            cases hw; rfl
          · cases hw
        · cases hw
    | transfer t =>
      obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
      cases hl; rfl
    | barrier b =>
      cases hl; exact hmap_sing _ id
  · -- shmemThreadZero
    obtain ⟨w, hw, hl⟩ := Option.map_eq_some_iff.mp hl
    cases hl
    cases hca : args.agent <;> simp only [hca] at hw
    · cases hw
    · obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
      have hstz_arm : ∀ {cta : Cta} {w : List Work} {o : Option (Cursor × List Work)},
          (o.bind fun p => match p with
            | (_, [.emit ⟨.mk event none, [], none⟩]) => some [Work.emit { head := .threadZero cta event }]
            | _ => none) = some w → worksNoMem w = Bool.true := by
        intro cta w o ho
        obtain ⟨⟨_, ws⟩, _, ho⟩ := Option.bind_eq_some_iff.mp ho
        cases ws with
        | nil => cases ho
        | cons w1 ws1 =>
          cases w1 with
          | emit g =>
            rcases g with ⟨hd, tl, rl⟩
            cases hd with
            | atomic _ _ _ => cases ho
            | ldAcquire _ => cases ho
            | threadZero _ _ => cases ho
            | mk ev v =>
              cases v with
              | some _ => cases ho
              | none =>
                cases tl with
                | cons _ _ => cases ho
                | nil =>
                  cases rl with
                  | some _ => cases ho
                  | none =>
                    cases ws1 with
                    | cons _ _ => cases ho
                    | nil => simp only at ho; cases ho; rfl
          | code _ => cases ho
          | iterations _ _ => cases ho
          | finishWait _ => cases ho
      split at hw
      · exact hstz_arm hw
      · exact hstz_arm hw
      · cases hw
    · cases hw
    · cases hw
  · -- extra
    unfold lowerExtra at hl
    split at hl
    · obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
      cases hl; exact hmap_sing _ id
    · dsimp only at hl
      split at hl
      · obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        cases hl; rfl
      · simp only [pure_bind] at hl
        obtain ⟨res, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        cases res with
        | scalar n =>
          obtain ⟨st, hst, hl⟩ := Option.bind_eq_some_iff.mp hl
          cases hl; simp only [worksNoMem, hwc st (hsr _ _ _ hst)]; rfl
        | unspecified => exact lowerWarpPremise_noMem hl
        | barrier b => cases hl; exact hmap_sing _ id
        | step es =>
          cases es <;> cases hl <;> rfl
        | accesses accs =>
          obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
          obtain ⟨ws, hws, hl⟩ := Option.bind_eq_some_iff.mp hl
          cases hl
          -- Every item produced by `projectAccess` is `.emit _`
          have hpa : ∀ {xs : List (Fin accs.toArray.size × Nat)} {ys : List Work},
              xs.mapM (fun p => projectAccess args site (p.2 + 1 == accs.toArray.size) accs.toArray[p.1]) = some ys →
              worksNoMem ys = Bool.true := by
            intro xs
            induction xs with
            | nil => intro ys h; cases h; rfl
            | cons x xs ih =>
              intro ys h
              rw [List.mapM_cons] at h
              obtain ⟨y, hy, h⟩ := Option.bind_eq_some_iff.mp h
              obtain ⟨ys', hys', h⟩ := Option.bind_eq_some_iff.mp h
              cases h
              have hyOk : workNoMem y = Bool.true := by
                unfold projectAccess at hy
                obtain ⟨reading, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                cases hacc : accs.toArray[x.1].op with
                | load =>
                  simp only [hacc] at hy
                  obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                  cases reading with
                  | none => simp at hy; cases hy; rfl
                  | some r =>
                    cases r with
                    | nvshmem _ => simp at hy
                    | int32 => simp [guard, Option.bind_eq_some_iff] at hy; cases hy.2; rfl
                    | int64 => simp [guard, Option.bind_eq_some_iff] at hy; cases hy.2; rfl
                | store _ =>
                  simp only [hacc] at hy
                  cases reading with
                  | none => simp at hy; cases hy; rfl
                  | some r =>
                    cases r with
                    | nvshmem _ => simp at hy
                    | int32 => simp [Option.bind_eq_some_iff] at hy; rcases hy with ⟨_, _, rfl⟩; rfl
                    | int64 => simp [Option.bind_eq_some_iff] at hy; rcases hy with ⟨_, _, rfl⟩; rfl
                | add _ =>
                  simp only [hacc] at hy
                  obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                  cases hio : site.intElementOnly
                  · simp only [hio, Bool.false_eq_true, ↓reduceIte] at hy
                    cases reading with
                    | none =>
                      obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                      obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                      cases hy; rfl
                    | some sr =>
                      cases sr with
                      | nvshmem _ => cases hy
                      | int32 =>
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        cases hy; rfl
                      | int64 =>
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        cases hy; rfl
                  · simp only [hio, ↓reduceIte] at hy
                    obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                    cases reading with
                    | none =>
                      obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                      cases hy; rfl
                    | some sr =>
                      cases sr with
                      | nvshmem _ => cases hy
                      | int32 =>
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        cases hy; rfl
                      | int64 =>
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        obtain ⟨_, _, hy⟩ := Option.bind_eq_some_iff.mp hy
                        cases hy; rfl
                | compareExchange _ _ => simp only [hacc] at hy; cases hy
              simp [worksNoMem, hyOk, ih hys']
          exact hpa hws
  · -- simtParam
    obtain ⟨w, hw, hl⟩ := Option.map_eq_some_iff.mp hl
    cases hl
    obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
    cases hca : args.agent <;> simp only [hca] at hw
    · cases hw
    · cases hw
    · cases hw
    · rename_i c g t
      cases g with
      | succ _ => cases hw
      | zero =>
        obtain ⟨st, hst, hw⟩ := Option.bind_eq_some_iff.mp hw
        cases hw; simp [worksNoMem, hwc st (hsr _ _ _ hst)]
  · -- gridBarrier
    split at hl
    · unfold lowerW4 at hl
      split at hl
      · obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
        split at hl
        · obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
          obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
          split at hl <;> cases hl <;> rfl
        · obtain ⟨_, _, hl⟩ := Option.bind_eq_some_iff.mp hl
          cases hl; rfl
      · cases hl
    · obtain ⟨w, hw, hl⟩ := Option.map_eq_some_iff.mp hl
      cases hl
      obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
      obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
      obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
      cases hca : args.agent <;> simp only [hca] at hw
      · cases hw
      · obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
        obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
        obtain ⟨_, _, hw⟩ := Option.bind_eq_some_iff.mp hw
        cases hw; rfl
      · cases hw
      · cases hw
  · -- selectRole
    obtain ⟨w, hw, hl⟩ := Option.map_eq_some_iff.mp hl
    cases hl; rfl
  · -- handoff
    obtain ⟨w, hw, hl⟩ := Option.map_eq_some_iff.mp hl
    cases hl; rfl

private def advanceNoMem : Advance → Prop
  | Advance.more ev' _ => stmtsNoMem ev'.code = Bool.true
  | Advance.cut ev' _ k => stmtsNoMem ev'.code = Bool.true ∧ worksNoMem k.work = Bool.true

private theorem visitSite_noMem {ev : Prefix} {pc : Cursor} {ws : List Work} {adv : Advance}
    (hev : stmtsNoMem ev.code = Bool.true) (hws : worksNoMem ws = Bool.true)
    (h : visitSite ev pc ws = some adv) : advanceNoMem adv := by
  induction ws generalizing ev pc with
  | nil => simp [visitSite] at h; cases h; exact hev
  | cons w rest ih =>
    simp only [worksNoMem, Bool.and_eq_true] at hws
    cases w with
    | code body =>
      cases body with
      | nil => simp [visitSite] at h
      | cons n ns =>
        cases n with
        | code ss =>
          cases ns with
          | nil =>
            simp only [visitSite] at h
            obtain ⟨ev1, hrun, hrest⟩ := Option.bind_eq_some_iff.mp h
            simp only [workNoMem, nodesNoMem, nodeNoMem, Bool.and_true] at hws
            exact ih (prefixRun_noMem hev hws.1 hrun) hws.2 hrest
          | cons _ _ => simp [visitSite] at h
        | _ => simp [visitSite] at h
    | finishWait id =>
      simp only [visitSite] at h
      exact ih hev hws.2 h
    | emit e =>
      simp only [visitSite, Option.some.injEq] at h
      cases h
      exact ⟨hev, hws.2⟩
    | iterations _ _ => simp [visitSite] at h

private theorem iterationBindings_noMem {s : BlockState} {idx : RegName} {b : LoopBounds}
    {bs : List Stmt} (h : iterationBindings s idx b = some bs) : stmtsNoMem bs = Bool.true := by
  have hmap : ∀ {α : Type} (xs : List α) (f : α → Stmt),
      (∀ x, stmtNoMem (f x) = Bool.true) → stmtsNoMem (xs.map f) = Bool.true := by
    intro α xs f hf; induction xs with | nil => rfl | cons x xs ih => simp [stmtsNoMem, hf x, ih]
  cases b with
  | counted _ =>
    unfold iterationBindings at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h; exact hmap _ _ (fun _ => rfl)
  | natRange _ _ _ =>
    unfold iterationBindings at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h; unfold natBindings; exact hmap _ _ (fun _ => rfl)
  | intRange _ _ _ =>
    unfold iterationBindings at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    cases h; unfold intBindings; exact hmap _ _ (fun _ => rfl)

private theorem visitIterations_noMem {args : LaunchArgs}
    {visit : Prefix → Cursor → Option Advance}
    (hvisit : ∀ ev pc adv, stmtsNoMem ev.code = Bool.true → visit ev pc = some adv → advanceNoMem adv)
    {body : List Node} (hbody : nodesNoMem body = Bool.true)
    {bs : List Stmt} (hbs : stmtsNoMem bs = Bool.true)
    {ev : Prefix} (hev : stmtsNoMem ev.code = Bool.true) {pc : Cursor} {adv : Advance}
    (h : visitIterations visit body bs ev pc = some adv) : advanceNoMem adv := by
  induction bs generalizing ev pc with
  | nil => simp [visitIterations] at h; cases h; exact hev
  | cons b rest ih =>
    simp only [stmtsNoMem, Bool.and_eq_true] at hbs
    simp only [visitIterations] at h
    obtain ⟨ev1, hrun, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨a1, ha1, h⟩ := Option.bind_eq_some_iff.mp h
    have hev1 := prefixRun_noMem hev (by simp [stmtsNoMem, hbs.1]) hrun
    have h1 := hvisit ev1 pc a1 hev1 ha1
    cases a1 with
    | more p k => exact ih hbs.2 h1 h
    | cut p evt k =>
      simp only [Option.some.injEq] at h; cases h
      refine ⟨h1.1, ?_⟩
      rw [worksNoMem_append]; simp [h1.2, worksNoMem, workNoMem, hbs.2, hbody]

mutual
private theorem visitNodes_noMem (args : LaunchArgs) (body : List Node)
    (hbody : nodesNoMem body = Bool.true) (ev : Prefix) (hev : stmtsNoMem ev.code = Bool.true)
    (pc : Cursor) (adv : Advance) (h : visitNodes args body ev pc = some adv) :
    advanceNoMem adv := by
  cases body with
  | nil => simp [visitNodes] at h; cases h; exact hev
  | cons n rest =>
    simp only [nodesNoMem, Bool.and_eq_true] at hbody
    simp only [visitNodes] at h
    obtain ⟨a1, ha1, h⟩ := Option.bind_eq_some_iff.mp h
    have h1 := visitNode_noMem args n hbody.1 ev hev pc a1 ha1
    cases a1 with
    | more p k => exact visitNodes_noMem args rest hbody.2 p h1 k adv h
    | cut p evt k =>
      simp only [Option.some.injEq] at h; cases h
      refine ⟨h1.1, ?_⟩
      rw [worksNoMem_append]; simp [h1.2, worksNoMem, workNoMem, hbody.2]
termination_by structural body

private theorem visitNode_noMem (args : LaunchArgs) (n : Node)
    (hn : nodeNoMem n = Bool.true) (ev : Prefix) (hev : stmtsNoMem ev.code = Bool.true)
    (pc : Cursor) (adv : Advance) (h : visitNode args n ev pc = some adv) :
    advanceNoMem adv := by
  cases n with
  | code ss =>
    simp only [visitNode] at h
    obtain ⟨ev', hrun, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    exact prefixRun_noMem hev hn hrun
  | site s =>
    simp only [visitNode] at h
    obtain ⟨⟨next, work⟩, hl, hvs⟩ := Option.bind_eq_some_iff.mp h
    exact visitSite_noMem hev (lowerSite_noMem hl) hvs
  | branch c y no =>
    simp only [nodeNoMem, Bool.and_eq_true] at hn
    simp only [visitNode] at h
    obtain ⟨v, _, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · exact visitNodes_noMem args y hn.1 ev hev pc adv h
    · exact visitNodes_noMem args no hn.2 ev hev pc adv h
  | atomic _ _ _ _ _ _ => simp [nodeNoMem] at hn
  | loop idx bounds body =>
    simp only [visitNode] at h
    obtain ⟨bs, hbs, hvi⟩ := Option.bind_eq_some_iff.mp h
    exact visitIterations_noMem (args := args)
      (fun ev' pc' adv' hev' h' => visitNodes_noMem args body hn ev' hev' pc' adv' h')
      hn (iterationBindings_noMem hbs) hev hvi
termination_by structural n
end

/-- `Cursor.prepare` preserves `worksNoMem` and produces pure register code (`stmtsNoMem = true`)! -/
theorem prepare_noMem {args : LaunchArgs} {pc : Cursor} {state : BlockState} {cut : CutResult}
    (hw : worksNoMem pc.work = Bool.true)
    (hprep : pc.prepare args state = some cut) :
    stmtsNoMem cut.evaluated.code = Bool.true ∧
    ∀ g rest, cut.next = some (g, rest) → worksNoMem rest.work = Bool.true := by
  unfold Cursor.prepare at hprep
  obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
  obtain ⟨entered, _, hvw⟩ := Option.bind_eq_some_iff.mp hprep
  have go : ∀ (ws : List Work) (ev : Prefix) (c : Cursor),
      worksNoMem ws = Bool.true → stmtsNoMem ev.code = Bool.true →
      visitWork args ws ev c = some cut →
      stmtsNoMem cut.evaluated.code = Bool.true ∧
      ∀ g rest, cut.next = some (g, rest) → worksNoMem rest.work = Bool.true := by
    intro ws
    induction ws with
    | nil =>
      intro ev c _ hev h
      simp only [visitWork, Option.some.injEq] at h; cases h
      exact ⟨hev, fun _ _ hn => by cases hn⟩
    | cons w rest ih =>
      intro ev c hws hev h
      simp only [worksNoMem, Bool.and_eq_true] at hws
      cases w with
      | code body =>
        simp only [visitWork] at h
        obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
        have h1 := visitNodes_noMem args body hws.1 ev hev c adv hadv
        cases adv with
        | more p k => exact ih p k hws.2 h1 h
        | cut p evt k =>
          simp only [Option.some.injEq] at h; cases h
          refine ⟨h1.1, fun g r hn => ?_⟩
          simp only [Option.some.injEq, Prod.mk.injEq] at hn
          obtain ⟨_, rfl⟩ := hn
          rw [worksNoMem_append]; simp [h1.2, hws.2]
      | iterations bs body =>
        simp only [workNoMem, Bool.and_eq_true] at hws
        simp only [visitWork] at h
        obtain ⟨adv, hadv, h⟩ := Option.bind_eq_some_iff.mp h
        have h1 := visitIterations_noMem (args := args)
          (fun ev' pc' adv' hev' h' => visitNodes_noMem args body hws.1.2 ev' hev' pc' adv' h')
          hws.1.2 hws.1.1 hev hadv
        cases adv with
        | more p k => exact ih p k hws.2 h1 h
        | cut p evt k =>
          simp only [Option.some.injEq] at h; cases h
          refine ⟨h1.1, fun g r hn => ?_⟩
          simp only [Option.some.injEq, Prod.mk.injEq] at hn
          obtain ⟨_, rfl⟩ := hn
          rw [worksNoMem_append]; simp [h1.2, hws.2]
      | emit grp =>
        simp only [visitWork, Option.some.injEq] at h; cases h
        refine ⟨hev, fun g r hn => ?_⟩
        simp only [Option.some.injEq, Prod.mk.injEq] at hn
        obtain ⟨_, rfl⟩ := hn; exact hws.2
      | finishWait site =>
        simp only [visitWork] at h
        exact ih ev { c with waits := site :: c.waits } hws.2 hev (by simpa [visitWork] using h)
  exact go pc.work ⟨entered, []⟩ { pc with work := [], returned := none } hw rfl hvw

/-- `Cursor.resume` preserves `worksNoMem` even when `g.readLane = some _` (load events!). -/
theorem resume_worksNoMem (pc : Cursor) (g : SiteGroup) (vs : List (Option MemCell)) :
    worksNoMem (pc.resume g vs).work = worksNoMem pc.work := by
  unfold Cursor.resume
  cases g.readLane with
  | none => rfl
  | some r =>
    cases vs with
    | nil => rfl
    | cons v rest =>
      cases v with
      | none => rfl
      | some cell =>
        cases rest with
        | nil => dsimp only; split <;> (try split) <;> rfl
        | cons _ _ => rfl

/-! ## Pure `stmtsNoMem` implies zero memory reads and zero memory writes! -/

private theorem opReads_empty_of_noMem :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh),
      opNoMem e = Bool.true → ∀ s, opReads e s = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _ | _, _, .ref _ _ _, _, _
  | _, _, .ptrBase _, _, _ => by simp [opReads]
  | _, _, .full _ e, h, s | _, _, .broadcast e _, h, s
  | _, _, .castNatToInt e, h, s | _, _, .castIntToNat e, h, s => by
    simp only [opReads]; exact opReads_empty_of_noMem e h s
  | _, _, .add _ _ a b, h, s | _, _, .sub _ _ a b, h, s | _, _, .mul _ _ a b, h, s
  | _, _, .floorDiv _ _ a b, h, s | _, _, .mod _ _ a b, h, s
  | _, _, .lt _ _ a b, h, s | _, _, .le _ _ a b, h, s | _, _, .eq _ _ a b, h, s
  | _, _, .gt _ _ a b, h, s | _, _, .ge _ _ a b, h, s | _, _, .ne _ _ a b, h, s
  | _, _, .natRequire a b, h, s | _, _, .intRequire a b, h, s
  | _, _, .ptrAdd _ a b, h, s | _, _, .ptrSub _ a b, h, s => by
    have ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
    simp only [opReads, opReads_empty_of_noMem a ha s, opReads_empty_of_noMem b hb s, Set.union_empty]
  | _, _, .where c a b, h, s | _, _, .ite c a b, h, s => by
    have ⟨hca, hb⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, ha⟩ := Bool.and_eq_true_iff.mp hca
    simp only [opReads, opReads_empty_of_noMem c hc s, opReads_empty_of_noMem a ha s,
      opReads_empty_of_noMem b hb s, Set.union_empty]
  | _, _, .sqrtRN _, h, _ | _, _, .reduceSumInt _ _ _, h, _
  | _, _, .negInf, h, _ | _, _, .programId _, h, _ | _, _, .numPrograms _, h, _
  | _, _, .arange _, h, _ | _, _, .philox4x32 _ _ _ _ _ _ _ _, h, _ | _, _, .uniform32 _, h, _
  | _, _, .rand _ _ _, h, _ | _, _, .randTensor _ _ _, h, _ | _, _, .withPrecision _ _ _, h, _
  | _, _, .castFloat _ _ _, h, _ | _, _, .negFloat _ _, h, _ | _, _, .absFloat _ _, h, _
  | _, _, .floatToInt _ _ _ _, h, _ | _, _, .floatToNat _ _ _ _, h, _
  | _, _, .castRealToInt8 _, h, _ | _, _, .decodeFloat8E5 _ _, h, _
  | _, _, .div _ _ _ _, h, _ | _, _, .divRN _ _ _, h, _
  | _, _, .bitAnd _ _ _, h, _ | _, _, .bitOr _ _ _, h, _ | _, _, .bitXor _ _ _, h, _
  | _, _, .shiftLeft _ _ _, h, _ | _, _, .shiftRight _ _ _, h, _
  | _, _, .exp _, h, _ | _, _, .libdeviceExp _, h, _ | _, _, .libdeviceLog _, h, _
  | _, _, .libdeviceExpm1 _, h, _ | _, _, .libdeviceTanh _, h, _ | _, _, .libdeviceLog1p _, h, _
  | _, _, .exp2 _, h, _ | _, _, .log _, h, _ | _, _, .log2 _, h, _
  | _, _, .sigmoid _, h, _ | _, _, .sqrt _, h, _ | _, _, .rsqrt _, h, _
  | _, _, .libdeviceRsqrt _, h, _ | _, _, .tanh _, h, _ | _, _, .sin _, h, _ | _, _, .cos _, h, _
  | _, _, .tan _, h, _ | _, _, .atan _, h, _ | _, _, .cosh _, h, _ | _, _, .sinh _, h, _
  | _, _, .erf _, h, _ | _, _, .minPosInf _, h, _
  | _, _, .boolAnd _ _ _, h, _ | _, _, .boolOr _ _ _, h, _ | _, _, .boolNot _, h, _
  | _, _, .max2 _ _ _, h, _ | _, _, .maximumFloat _ _ _ _, h, _ | _, _, .minimumFloat _ _ _ _, h, _
  | _, _, .pow _ _ _, h, _ | _, _, .libdevicePowi _ _ _, h, _
  | _, _, .reduceMin _ _ _, h, _ | _, _, .reduceMax _ _ _, h, _
  | _, _, .reduceMaxNat _ _ _, h, _ | _, _, .reduceMaxInt _ _ _, h, _
  | _, _, .reduceSum _ _ _, h, _ | _, _, .reduceSumBool _ _ _, h, _
  | _, _, .reduceSumTyped _ _ _ _, h, _ | _, _, .reduceMaxTyped _ _ _ _, h, _
  | _, _, .scan _ _ _ _, h, _ | _, _, .argMax _ _, h, _ | _, _, .argMaxInt _ _, h, _
  | _, _, .argMaxTyped _ _ _ _, h, _ | _, _, .indexedMaxValue _ _ _, h, _
  | _, _, .argMin _ _, h, _ | _, _, .sort _ _, h, _
  | _, _, .dot _ _ _, h, _ | _, _, .dotAcc _ _ _ _ _ _ _, h, _
  | _, _, .dotTyped _ _ _ _ _ _, h, _ | _, _, .dotInt _ _ _, h, _
  | _, _, .transpose _, h, _ | _, _, .reshape _ _, h, _ | _, _, .remap _ _ _, h, _
  | _, _, .join _ _, h, _ | _, _, .split _ _, h, _ | _, _, .expandDim _ _, h, _
  | _, _, .makeBlockPtr _ _ _ _ _ _, h, _ | _, _, .makeBlockPtrDyn _ _ _ _ _ _, h, _
  | _, _, .makeBlockPtrDynOffsets _ _ _ _ _ _, h, _
  | _, _, .makeBlockPtrDynMetadata _ _ _ _ _ _, h, _
  | _, _, .advanceBlockPtr _ _, h, _ | _, _, .advanceBlockPtrDyn _ _, h, _
  | _, _, .load _ _ _ _, h, _ | _, _, .natToReal _, h, _ | _, _, .intToReal _, h, _ => by cases h

mutual
theorem stmtFoot_empty_of_noMem (st : Stmt) (h : stmtNoMem st = Bool.true) (s : BlockState) :
    stmtFoot st s = (∅, ∅) := by
  cases st with
  | assign d sh r e =>
    simp [stmtFoot, opReads_empty_of_noMem e h s]
  | ifThen c bs =>
    simp only [stmtNoMem, Bool.and_eq_true] at h
    simp only [stmtFoot, opReads_empty_of_noMem c h.1 s]
    cases evalOp c s with
    | none => simp [Foot.seq]
    | some v =>
      split
      · simp [stmtsFoot_empty_of_noMem bs h.2 s, Foot.seq]
      · simp [Foot.seq]
  | _ => simp [stmtNoMem] at h
termination_by structural st

theorem stmtsFoot_empty_of_noMem (ss : List Stmt) (h : stmtsNoMem ss = Bool.true) (s : BlockState) :
    stmtsFoot ss s = (∅, ∅) := by
  cases ss with
  | nil => simp [stmtsFoot]
  | cons st rest =>
    simp only [stmtsNoMem, Bool.and_eq_true] at h
    simp only [stmtsFoot, stmtFoot_empty_of_noMem st h.1 s]
    cases stepStmt st s with
    | none => simp [Foot.seq]
    | some s' => simp [stmtsFoot_empty_of_noMem rest h.2 s', Foot.seq]
termination_by structural ss
end

/-! ## `Cursor.enter`, `Cursor.resume`, and compiled-node execution lemmas -/

theorem cursor_enter_none {pc : Cursor} {s : BlockState}
    (hinv : pc.invalid = Bool.false) (hret : pc.returned = none) :
    pc.enter s = some s := by
  simp [Cursor.enter, hinv, hret]

theorem cursor_enter_int_scalar {pc : Cursor} {s : BlockState} {r : RegName} {v : Int}
    (hinv : pc.invalid = Bool.false)
    (hret : pc.returned = some (⟨r, .int, []⟩, [(0, .of .int v)])) :
    pc.enter s = some (s.setReg r .int [] (Tile.scalar v)) := by
  simp only [Cursor.enter, hinv, Bool.not_false, guard_true, hret, TileShape.product,
    List.range_succ, List.range_zero, List.nil_append, List.mapM_cons, List.mapM_nil,
    List.lookup, beq_self_eq_true, MemCell.readAs, Option.bind_some, pure, Option.pure_def]
  congr 1

theorem cursor_resume_readLane_none {pc : Cursor} {g : SiteGroup} {vs : List (Option MemCell)}
    (h : g.readLane = none) : pc.resume g vs = pc := by
  simp [Cursor.resume, h]

theorem cursor_resume_loadSiteGroup {pc : Cursor} {id : Nat} {addr : Addr} {v : Int}
    (hrl : pc.readLanes = []) :
    pc.resume (loadSiteGroup id addr) [some (.of .int v)] =
      { pc with
        readLanes := [],
        returned := some (⟨siteReg id "_result", .int, []⟩, [(0, .of .int v)]) } := by
  simp [Cursor.resume, loadSiteGroup, validResultWord, hrl, Option.filter]

private theorem intBindings_eq_iterBindingsFrom (cfg : ScanConfig) :
    intBindings (cfg.layout.proc ++ "i") 0 (cfg.numIters : Int) 1 = iterBindingsFrom cfg 0 := by
  unfold intBindings iterBindingsFrom
  simp only [List.drop_zero]
  have hc : (if (1 : Nat) = 0 then 0 else (((cfg.numIters : Int) - 0).toNat + 1 - 1) / 1) = cfg.numIters := by simp
  rw [hc]
  have hmap : ∀ xs : List Nat,
      List.map (fun i : Int => Stmt.assign .int [] (cfg.layout.proc ++ "i") (.constInt (0 + i * 1)))
        (List.flatMap (fun a : Nat => [(a : Int)]) xs) =
      List.map (fun i : Nat => Stmt.assign .int [] (cfg.layout.proc ++ "i") (.constInt (i : Int))) xs := by
    intro xs
    induction xs with
    | nil => rfl
    | cons a xs ih =>
      simp only [List.flatMap_cons, List.map_append, List.map_cons, List.map_nil,
        List.cons_append, List.nil_append, ih]
      congr 1; simp
  exact hmap (List.range cfg.numIters)

private theorem iter_mul_lt_totalTiles {cfg : ScanConfig} {i : Nat} (hi : i < cfg.numIters) :
    i * cfg.numWarps < cfg.totalTiles := by
  have hW := cfg.warpsPos
  have h1 : i + 1 ≤ (cfg.totalTiles + cfg.numWarps - 1) / cfg.numWarps := hi
  have hmul := (Nat.le_div_iff_mul_le hW).mp h1
  have hexp : (i + 1) * cfg.numWarps = i * cfg.numWarps + cfg.numWarps := Nat.succ_mul i cfg.numWarps
  omega

private theorem reg_ne_of_bool_decide {b : Bool} {r1 r2 : Bool → String}
    (h1 : r1 Bool.true ≠ r2 Bool.true) (h2 : r1 Bool.false ≠ r2 Bool.false) : r1 b ≠ r2 b := by
  cases b <;> assumption

private theorem ctrl_startsWith (cfg : ScanConfig) (suf : String) :
    (cfg.layout.ctrl ++ suf).startsWith cfg.layout.ctrl = Bool.true :=
  string_startsWith_of_eq_append (by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide) rfl

private theorem ctrl_startsWith2 (cfg : ScanConfig) (s1 s2 : String) :
    ((cfg.layout.ctrl ++ s1) ++ s2).startsWith cfg.layout.ctrl = Bool.true := by
  rw [String.append_assoc]; exact ctrl_startsWith cfg (s1 ++ s2)

private theorem siteReg_ne_proc (cfg : ScanConfig) (id : Nat) (suf reg : String) :
    siteReg id suf ≠ cfg.layout.proc ++ reg := by
  intro h; have := congrArg String.toList h
  dsimp [ScanConfig.layout] at this
  cases hcfg : cfg.hasInputOff <;> simp [hcfg, siteReg, scanLayout, String.toList_append] at this

private theorem siteReg_ne_procNext (cfg : ScanConfig) (id : Nat) (suf reg : String) :
    siteReg id suf ≠ cfg.layout.procNext ++ reg := by
  intro h; have := congrArg String.toList h
  dsimp [ScanConfig.layout] at this
  cases hcfg : cfg.hasInputOff <;> simp [hcfg, siteReg, scanLayout, String.toList_append] at this

private theorem siteReg_ne_outSplits (id : Nat) (suf : String) :
    siteReg id suf ≠ "out_splits" := by
  intro h; have := congrArg String.toList h
  simp [siteReg, String.toList_append] at this

private theorem helper_ne_proc (cfg : ScanConfig) (k : Nat) (reg : String) :
    helper k ≠ cfg.layout.proc ++ reg := by
  intro h; have := congrArg String.toList h
  dsimp [ScanConfig.layout] at this
  cases hcfg : cfg.hasInputOff <;> simp [hcfg, helper, scanLayout, String.toList_append] at this

private theorem helper_ne_procNext (cfg : ScanConfig) (k : Nat) (reg : String) :
    helper k ≠ cfg.layout.procNext ++ reg := by
  intro h; have := congrArg String.toList h
  dsimp [ScanConfig.layout] at this
  cases hcfg : cfg.hasInputOff <;> simp [hcfg, helper, scanLayout, String.toList_append] at this

private theorem helper_ne_outSplits (k : Nat) : helper k ≠ "out_splits" := by
  intro h; have := congrArg String.toList h
  simp [helper, String.toList_append] at this

private theorem ctrl_ne_proc (cfg : ScanConfig) (c : String) (hc : c.startsWith cfg.layout.ctrl) (reg : String) :
    c ≠ cfg.layout.proc ++ reg := by
  have hne : cfg.layout.ctrl ≠ "" := by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide
  obtain ⟨rest, rfl⟩ := (startsWith_iff_append c _ hne).mp hc
  intro h; have := congrArg String.toList h
  dsimp [ScanConfig.layout] at this
  cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this

private theorem ctrl_ne_procNext (cfg : ScanConfig) (c : String) (hc : c.startsWith cfg.layout.ctrl) (reg : String) :
    c ≠ cfg.layout.procNext ++ reg := by
  have hne : cfg.layout.ctrl ≠ "" := by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide
  obtain ⟨rest, rfl⟩ := (startsWith_iff_append c _ hne).mp hc
  intro h; have := congrArg String.toList h
  dsimp [ScanConfig.layout] at this
  cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this

private theorem ctrl_ne_outSplits (cfg : ScanConfig) (c : String) (hc : c.startsWith cfg.layout.ctrl) :
    c ≠ "out_splits" := by
  have hne : cfg.layout.ctrl ≠ "" := by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide
  obtain ⟨rest, rfl⟩ := (startsWith_iff_append c _ hne).mp hc
  intro h; have := congrArg String.toList h
  dsimp [ScanConfig.layout] at this
  cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this

private theorem proc_ne_outSplits (cfg : ScanConfig) (reg : String) :
    cfg.layout.proc ++ reg ≠ "out_splits" := by
  intro h; have := congrArg String.toList h
  dsimp [ScanConfig.layout] at this
  cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this

private theorem proc_ne_procNext (cfg : ScanConfig) (r1 r2 : String) :
    cfg.layout.proc ++ r1 ≠ cfg.layout.procNext ++ r2 := by
  intro h; have := congrArg String.toList h
  dsimp [ScanConfig.layout] at this
  cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this

private theorem proc_ne_of_ne (cfg : ScanConfig) {r1 r2 : String} (hne : r1 ≠ r2) :
    cfg.layout.proc ++ r1 ≠ cfg.layout.proc ++ r2 := by
  intro h
  have hl := congrArg String.toList h
  simp only [String.toList_append, List.append_cancel_left_eq] at hl
  exact hne (String.toList_inj.mp hl)

private theorem procNext_ne_of_ne (cfg : ScanConfig) {r1 r2 : String} (hne : r1 ≠ r2) :
    cfg.layout.procNext ++ r1 ≠ cfg.layout.procNext ++ r2 := by
  intro h
  have hl := congrArg String.toList h
  simp only [String.toList_append, List.append_cancel_left_eq] at hl
  exact hne (String.toList_inj.mp hl)

private theorem ctrl_ne_of_ne (cfg : ScanConfig) {r1 r2 : String} (hne : r1 ≠ r2) :
    cfg.layout.ctrl ++ r1 ≠ cfg.layout.ctrl ++ r2 := by
  intro h
  have hl := congrArg String.toList h
  simp only [String.toList_append, List.append_cancel_left_eq] at hl
  exact hne (String.toList_inj.mp hl)

private theorem startsWith_of_startsWith_append {s a b : String}
    (ha : a ≠ "") (h : s.startsWith (a ++ b) = Bool.true) : s.startsWith a = Bool.true := by
  have hab : a ++ b ≠ "" := by
    intro he; have := congrArg String.toList he
    simp [String.toList_append] at this
    exact ha this.1
  obtain ⟨suf, rfl⟩ := (startsWith_iff_append s (a ++ b) hab).mp h
  exact (startsWith_iff_append _ a ha).mpr ⟨b ++ suf, by rw [String.append_assoc]⟩

private theorem startsWith_ctrl_of_p1Shfl (cfg : ScanConfig) {r : String}
    (hc : r.startsWith ((cfg.layout.ctrl ++ "_0_2_0_3") ++ "_0_5") = Bool.true) :
    r.startsWith cfg.layout.ctrl = Bool.true := by
  have h1 : cfg.layout.ctrl ++ "_0_2_0_3" ≠ "" := by
    dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide
  have h2 : cfg.layout.ctrl ≠ "" := by
    dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide
  exact startsWith_of_startsWith_append h2 (startsWith_of_startsWith_append h1 hc)

private theorem startsWith_ctrl_of_p2Shfl (cfg : ScanConfig) {r : String}
    (hc : r.startsWith ((cfg.layout.ctrl ++ "_0_2_0_6") ++ "_0_5") = Bool.true) :
    r.startsWith cfg.layout.ctrl = Bool.true := by
  have h1 : cfg.layout.ctrl ++ "_0_2_0_6" ≠ "" := by
    dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide
  have h2 : cfg.layout.ctrl ≠ "" := by
    dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide
  exact startsWith_of_startsWith_append h2 (startsWith_of_startsWith_append h1 hc)

private theorem baseRegs_preserved {cfg : ScanConfig} {t : Nat} {s1 s2 : BlockState}
    (hb : BaseRegs cfg t s1)
    (h0 : s2.regs .ptr [] "out_splits" = s1.regs .ptr [] "out_splits")
    (h1 : s2.regs .int [] (cfg.layout.procNext ++ "nsplits") = s1.regs .int [] (cfg.layout.procNext ++ "nsplits"))
    (h2 : s2.regs .nat [] (cfg.layout.proc ++ "lane_id") = s1.regs .nat [] (cfg.layout.proc ++ "lane_id"))
    (h3 : s2.regs .nat [] (cfg.layout.proc ++ "warp_id") = s1.regs .nat [] (cfg.layout.proc ++ "warp_id"))
    (h4 : s2.regs .int [] (cfg.layout.proc ++ "total_tiles") = s1.regs .int [] (cfg.layout.proc ++ "total_tiles"))
    (h5 : s2.regs .int [] (cfg.layout.proc ++ "iters") = s1.regs .int [] (cfg.layout.proc ++ "iters")) :
    BaseRegs cfg t s2 :=
  ⟨h0.trans hb.1, h1.trans hb.2.1, h2.trans hb.2.2.1, h3.trans hb.2.2.2.1,
   h4.trans hb.2.2.2.2.1, h5.trans hb.2.2.2.2.2⟩

private theorem iterRegs_preserved {cfg : ScanConfig} {t iter : Nat} {s1 s2 : BlockState}
    (hi : IterRegs cfg t iter s1)
    (hb : BaseRegs cfg t s2)
    (h1 : s2.regs .int [] (cfg.layout.proc ++ "i") = s1.regs .int [] (cfg.layout.proc ++ "i"))
    (h2 : s2.regs .int [] (cfg.layout.proc ++ "warp_task_id") = s1.regs .int [] (cfg.layout.proc ++ "warp_task_id"))
    (h3 : s2.regs .int [] (cfg.layout.proc ++ "tile_start") = s1.regs .int [] (cfg.layout.proc ++ "tile_start"))
    (h4 : s2.regs .int [] (cfg.layout.proc ++ "valid_len") = s1.regs .int [] (cfg.layout.proc ++ "valid_len")) :
    IterRegs cfg t iter s2 :=
  ⟨hb, h1.trans hi.2.1, h2.trans hi.2.2.1, h3.trans hi.2.2.2.1, h4.trans hi.2.2.2.2⟩

private theorem iterRegs_setReg_of_ne {cfg : ScanConfig} {t iter : Nat} {s : BlockState}
    {d sh} {r : RegName} {v : Tile d sh}
    (hi : IterRegs cfg t iter s)
    (h0 : r ≠ "out_splits")
    (h1 : r ≠ cfg.layout.procNext ++ "nsplits")
    (h2 : r ≠ cfg.layout.proc ++ "lane_id")
    (h3 : r ≠ cfg.layout.proc ++ "warp_id")
    (h4 : r ≠ cfg.layout.proc ++ "total_tiles")
    (h5 : r ≠ cfg.layout.proc ++ "iters")
    (h6 : r ≠ cfg.layout.proc ++ "i")
    (h7 : r ≠ cfg.layout.proc ++ "warp_task_id")
    (h8 : r ≠ cfg.layout.proc ++ "tile_start")
    (h9 : r ≠ cfg.layout.proc ++ "valid_len") :
    IterRegs cfg t iter (s.setReg r d sh v) := by
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩
  · simpa [BlockState.setReg, Ne.symm h0] using hi.1.1
  · simpa [BlockState.setReg, Ne.symm h1] using hi.1.2.1
  · simpa [BlockState.setReg, Ne.symm h2] using hi.1.2.2.1
  · simpa [BlockState.setReg, Ne.symm h3] using hi.1.2.2.2.1
  · simpa [BlockState.setReg, Ne.symm h4] using hi.1.2.2.2.2.1
  · simpa [BlockState.setReg, Ne.symm h5] using hi.1.2.2.2.2.2
  · simpa [BlockState.setReg, Ne.symm h6] using hi.2.1
  · simpa [BlockState.setReg, Ne.symm h7] using hi.2.2.1
  · simpa [BlockState.setReg, Ne.symm h8] using hi.2.2.2.1
  · simpa [BlockState.setReg, Ne.symm h9] using hi.2.2.2.2

/-- Execute `tailAfterP1` (starting at `mkSyncSite (s + 11)`) -> cuts at `syncArrGroup cfg`
with `.beforeB1Wait i`. -/
private theorem visitWork_b1Sync {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {t i : Nat} (ht : t < cfg.threadCount) (hi : i < cfg.numIters)
    {ev : Prefix} {pc : Cursor}
    (hws : pc.wholeSimt = Bool.true) (hinv : pc.invalid = Bool.false)
    (hrl : pc.readLanes = []) (hcta : pc.ctaPhase = 2 * i)
    (hwstep : pc.warpStep = warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i +
      phase1Stages cfg.nsplits cfg.numWarps (t / 32) i)
    (hret : pc.returned = none)
    (hiter : IterRegs cfg t i ev.state)
    (hptgt : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
      ev.state.regs .int [] (cfg.layout.proc ++ "prefix_target") =
        some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int)))) :
    ∃ cut rest,
      visitWork (cfg.laneArgs oracle t)
        [.code (cfg.bodyNodes.drop 2), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]
        ev pc = some cut ∧
      cut.next = some (syncArrGroup cfg, rest) ∧
      ∀ vs, LaneStateInv cfg x t (.beforeB1Wait i) (rest.resume (syncArrGroup cfg) vs) cut.evaluated.state := by
  have hls := lowerSite_sync (cfg := cfg) (oracle := oracle) ht hws
    (state := ev.state) (id := cfg.layout.siteBase + 11) (st := cfg.storage)
  have hbody2 : cfg.bodyNodes.drop 2 =
      .site (mkSyncSite (cfg.layout.siteBase + 11) cfg.storage) :: cfg.bodyNodes.drop 3 := rfl
  refine ⟨⟨ev, some (syncArrGroup cfg,
      { pc with
        ctaPhase := pc.ctaPhase + 1,
        work := [.emit (syncWaitGroup cfg (pc.ctaPhase + 1))] ++
          [.code (cfg.bodyNodes.drop 3)] ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] })⟩,
    { pc with
      ctaPhase := pc.ctaPhase + 1,
      work := [.emit (syncWaitGroup cfg (pc.ctaPhase + 1))] ++
        [.code (cfg.bodyNodes.drop 3)] ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] },
    ?_, rfl, ?_⟩
  · rw [hbody2]
    simp [visitWork, visitNodes, visitNode, hls, Option.bind_some, visitSite, List.append_assoc]
  · intro vs
    rw [cursor_resume_readLane_none rfl]
    refine ⟨?_, hws, hinv, hrl, ?_, hwstep, hret, ⟨hi, hiter, hptgt⟩⟩
    · simp only [stripEmptyCodes, isEmptyCode, phaseWork, List.cons_append, List.nil_append,
        hcta, syncWaitGroup]
      rfl
    · simp [LanePhase.arrivals, hcta]

/-- Execute `tailAfterP2` (starting at `mkSyncSite (s + 20)`) -> cuts at `syncArrGroup cfg`
with `.beforeB2Wait i`. -/
private theorem visitWork_b2Sync {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {t i : Nat} (ht : t < cfg.threadCount) (hi : i < cfg.numIters)
    {ev : Prefix} {pc : Cursor}
    (hws : pc.wholeSimt = Bool.true) (hinv : pc.invalid = Bool.false)
    (hrl : pc.readLanes = []) (hcta : pc.ctaPhase = 2 * i + 1)
    (hwstep : pc.warpStep = warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) (i + 1))
    (hret : pc.returned = none)
    (hiter : IterRegs cfg t i ev.state)
    (hptgt : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
      ev.state.regs .int [] (cfg.layout.proc ++ "prefix_target") =
        some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int)))) :
    ∃ cut rest,
      visitWork (cfg.laneArgs oracle t)
        [.code (cfg.bodyNodes.drop 5), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]
        ev pc = some cut ∧
      cut.next = some (syncArrGroup cfg, rest) ∧
      ∀ vs, LaneStateInv cfg x t (.beforeB2Wait i) (rest.resume (syncArrGroup cfg) vs) cut.evaluated.state := by
  have hls := lowerSite_sync (cfg := cfg) (oracle := oracle) ht hws
    (state := ev.state) (id := cfg.layout.siteBase + 20) (st := cfg.storage)
  have hbody5 : cfg.bodyNodes.drop 5 =
      .site (mkSyncSite (cfg.layout.siteBase + 20) cfg.storage) :: cfg.bodyNodes.drop 6 := rfl
  refine ⟨⟨ev, some (syncArrGroup cfg,
      { pc with
        ctaPhase := pc.ctaPhase + 1,
        work := [.emit (syncWaitGroup cfg (pc.ctaPhase + 1))] ++
          [.code (cfg.bodyNodes.drop 6)] ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] })⟩,
    { pc with
      ctaPhase := pc.ctaPhase + 1,
      work := [.emit (syncWaitGroup cfg (pc.ctaPhase + 1))] ++
        [.code (cfg.bodyNodes.drop 6)] ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] },
    ?_, rfl, ?_⟩
  · rw [hbody5]
    simp [visitWork, visitNodes, visitNode, hls, Option.bind_some, visitSite, List.append_assoc]
  · intro vs
    rw [cursor_resume_readLane_none rfl]
    refine ⟨?_, hws, hinv, hrl, ?_, hwstep, hret, ⟨hi, hiter, hptgt⟩⟩
    · simp only [stripEmptyCodes, isEmptyCode, phaseWork, List.cons_append, List.nil_append,
        hcta, syncWaitGroup]
      rfl
    · simp [LanePhase.arrivals, hcta]

/-- Execute `p1AfterLd` once `val` holds `phase1InitVec` at lane `t % 32` (`0 < vl`).
Handles both `.afterP1Load i` (`l < vl`) and the `l ≥ vl` arm of `firstCutOfIter` (`0 < vl`). -/
private theorem visitWork_p1AfterLd {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {t i : Nat} (ht : t < cfg.threadCount) (hi : i < cfg.numIters)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    {ev : Prefix} {pc : Cursor}
    (hws : pc.wholeSimt = Bool.true) (hinv : pc.invalid = Bool.false)
    (hrl : pc.readLanes = []) (hcta : pc.ctaPhase = 2 * i)
    (hwstep : pc.warpStep = warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i)
    (hret : pc.returned = none)
    (hiter : IterRegs cfg t i ev.state)
    (hvlPos : 0 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32))
    (hval : ev.state.regs .int [] (cfg.layout.proc ++ "val") =
      some (Tile.scalar (phase1InitVec cfg.nsplits x ((i * cfg.numWarps + t / 32) * 32)
        ⟨t % 32, Nat.mod_lt t (by decide)⟩))) :
    let L := cfg.layout
    let s := L.siteBase
    let h := L.helperBase
    let p1Ctrl := L.ctrl ++ "_0_2_0_3"
    let p1ShflCond := p1Ctrl ++ "_0_5"
    let rL : Op .nat [] := .ref .nat [] (L.proc ++ "lane_id")
    let rWtid : Op .int [] := .ref .int [] (L.proc ++ "warp_task_id")
    let rVlen : Op .int [] := .ref .int [] (L.proc ++ "valid_len")
    let rVal : Op .int [] := .ref .int [] (L.proc ++ "val")
    let rPinc : Op .int [] := .ref .int [] (L.proc ++ "prefix_inclusive")
    let p1AfterLd : List Node :=
      [.code [.assign .int [] (helper h) rVal,
              .assign .nat [] (helper (h + 1)) rL,
              .assign .int [] (helper (h + 2)) rVlen,
              .assign .int [] (helper (h + 3)) (.constInt 1),
              .assign .bool [] (p1ShflCond ++ "_condition") (guardOp (helper (h + 2)) (helper (h + 3)))],
       .branch (p1ShflCond ++ "_condition")
         (warpPrefixArmNodes cfg.storage (helper h) (helper (h + 1)) (helper (h + 2))
           (helper (h + 3)) (helper (h + 4)) p1ShflCond [s + 5, s + 6, s + 7, s + 8, s + 9]) [],
       .code [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper h)),
              .assign .int [] (L.proc ++ "prefix_target") (.sub .int .nil rPinc rVal),
              .assign .bool [] (p1Ctrl ++ "_0_8_condition")
                (.eq .int .nil (.castNatToInt rL) (.sub .int .nil rVlen (.constInt 1)))],
       .branch (p1Ctrl ++ "_0_8_condition")
         [.code [.assign .ptr [] (siteReg (s + 10) "_arg0")
                   (.ptrAdd .nil (.ptrBase cfg.psum) (.castIntToNat rWtid)),
                 .assign .int [] (siteReg (s + 10) "_arg1") rPinc],
          .site (mkStoreSite (s + 10) cfg.storage)] []]
    let wtid := i * cfg.numWarps + t / 32
    let vl := min 32 (cfg.nsplits - wtid * 32)
    ∃ cut rest,
      visitWork (cfg.laneArgs oracle t)
        [.code p1AfterLd, .code (cfg.bodyNodes.drop 2), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]
        ev pc = some cut ∧
      (if t % 32 = vl - 1 then
         cut.next = some (storeSiteGroup (s + 10) (cfg.psumAddr wtid) (tileSum cfg.nsplits x wtid), rest) ∧
         ∀ vs, LaneStateInv cfg x t (.afterP1Store i)
           (rest.resume (storeSiteGroup (s + 10) (cfg.psumAddr wtid) (tileSum cfg.nsplits x wtid)) vs)
           cut.evaluated.state
       else
         cut.next = some (syncArrGroup cfg, rest) ∧
         ∀ vs, LaneStateInv cfg x t (.beforeB1Wait i)
           (rest.resume (syncArrGroup cfg) vs) cut.evaluated.state) := by
  intro L s h p1Ctrl p1ShflCond rL rWtid rVlen rVal rPinc p1AfterLd wtid vl
  have hw : t / 32 < cfg.numWarps := by
    have : t < cfg.numWarps * 32 := ht; omega
  have hlLt : t % 32 < 32 := Nat.mod_lt t (by decide)
  have htEq : (t / 32) * 32 + t % 32 = t := by omega
  have htsLt : wtid * 32 < cfg.nsplits := by omega
  have hvlInt : min 32 ((cfg.nsplits : Int) - ((wtid * 32 : Nat) : Int)) = (vl : Int) := by
    change min 32 ((cfg.nsplits : Int) - ((wtid * 32 : Nat) : Int)) = ((min 32 (cfg.nsplits - wtid * 32) : Nat) : Int)
    omega
  have hdisj := (scanLayout_disj_helpers cfg)
  have hguard0 : (1 : Int) < min ((vl : Int) * 2) 32 := by omega
  -- Step 1: run the 5-stmt setup code before the shuffle branch
  have hsetup_no : noAtomicStmts
      [.assign .int [] (helper h) rVal,
       .assign .nat [] (helper (h + 1)) rL,
       .assign .int [] (helper (h + 2)) rVlen,
       .assign .int [] (helper (h + 3)) (.constInt 1),
       .assign .bool [] (p1ShflCond ++ "_condition") (guardOp (helper (h + 2)) (helper (h + 3)))] = Bool.true := rfl
  let s1 := (((((ev.state.setReg (helper h) .int []
      (Tile.scalar (phase1InitVec cfg.nsplits x (wtid * 32) ⟨t % 32, hlLt⟩))).setReg
      (helper (h + 1)) .nat [] (Tile.scalar (t % 32))).setReg
      (helper (h + 2)) .int [] (Tile.scalar (vl : Int))).setReg
      (helper (h + 3)) .int [] (Tile.scalar (1 : Int))).setReg
      (p1ShflCond ++ "_condition") .bool [] (Tile.scalar Bool.true))
  have hstep1 : stepPrefixCode
      [.assign .int [] (helper h) rVal,
       .assign .nat [] (helper (h + 1)) rL,
       .assign .int [] (helper (h + 2)) rVlen,
       .assign .int [] (helper (h + 3)) (.constInt 1),
       .assign .bool [] (p1ShflCond ++ "_condition") (guardOp (helper (h + 2)) (helper (h + 3)))] ev.state = some s1 := by
    rw [stepPrefixCode_assign (by simp [evalOp, rVal, L, hval]; rfl)]
    rw [stepPrefixCode_assign (by
      simp [evalOp, rL, L, BlockState.setReg, Ne.symm (helper_ne_proc cfg h "lane_id"), hiter.1.2.2.1]; rfl)]
    rw [stepPrefixCode_assign (v := Tile.scalar (vl : Int)) (by
      have hvlEq' : min 32 ((cfg.nsplits : Int) - ((i : Int) * (cfg.numWarps : Int) + (t / 32 : Int)) * 32) = (vl : Int) := by
        dsimp [vl, wtid]; omega
      simp [evalOp, rVlen, L, BlockState.setReg,
        Ne.symm (helper_ne_proc cfg (h + 1) "valid_len"),
        Ne.symm (helper_ne_proc cfg h "valid_len"), hiter.2.2.2.2, hvlEq'])]
    rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
      rw [evalOp_guardOp (vl := (vl : Int)) (vc := 1)
        (by simp [L, h, BlockState.setReg, hdisj.1.2.2.2.2.2.2.2.1])
        (by simp [BlockState.setReg])]
      rw [decide_eq_true hguard0])]
    rfl
  let ev1 : Prefix := ⟨s1, ev.code ++
    [.assign .int [] (helper h) rVal,
     .assign .nat [] (helper (h + 1)) rL,
     .assign .int [] (helper (h + 2)) rVlen,
     .assign .int [] (helper (h + 3)) (.constInt 1),
     .assign .bool [] (p1ShflCond ++ "_condition") (guardOp (helper (h + 2)) (helper (h + 3)))]⟩
  have hrun1 : Prefix.run ev _ = some ev1 := prefixRun_eq hsetup_no hstep1
  -- Step 2: run `warpPrefixArmNodes` via `visitNodes_warpPrefixArm`
  have hnn1 : ∀ j : Fin 32, 0 ≤ phase1InitVec cfg.nsplits x (wtid * 32) j := fun j => by
    unfold phase1InitVec; split_ifs <;> omega
  have htot1 : warpTotalInt (phase1InitVec cfg.nsplits x (wtid * 32)) < (2 ^ 31 : Int) := by
    have hle := phase1InitVec_total_le cfg.nsplits x (wtid * 32)
    omega
  have hor1 : ∀ j < 5, ((2 ^ j : Nat) : Int) < min ((vl : Int) * 2) 32 →
      CudaShflUpWarpStepI32 (t / 32) (s + 5 + j) (warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i + j)
        (2 ^ j) (windowSumInt j (phase1InitVec cfg.nsplits x (wtid * 32))) oracle := by
    intro j hj hjb
    exact horacle.phase1 i hi (t / 32) hw hvlPos j hj hjb
  have hcond1 : s1.regs .bool [] (p1ShflCond ++ "_condition") = some (Tile.scalar Bool.true) := by
    simp [s1, BlockState.setReg]
  have hp1_arm := visitNodes_warpPrefixArm (cfg := cfg) (oracle := oracle)
    (w := t / 32) hw (l := ⟨t % 32, hlLt⟩) (sBase := s + 5)
    (v := helper h) (lane := helper (h + 1)) (len := helper (h + 2))
    (ctr := helper (h + 3)) (res := helper (h + 4)) (cond := p1ShflCond)
    hdisj.1 hdisj.2.2.1 (by cases hcfg : cfg.hasInputOff <;> simp [p1ShflCond, p1Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) hdisj.2.2.2.2.1 (by omega : vl ≤ 32) hnn1 htot1
    (ws0 := warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i) hor1
    (ev := ev1) (pc := pc)
    (by simp [ev1, s1, L, h, p1ShflCond, p1Ctrl, BlockState.setReg, hdisj.1.1, hdisj.1.2.1, hdisj.1.2.2.1,
          (hdisj.2.2.2.2.1 _ (string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p1ShflCond, p1Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)).1.symm, windowSumInt_zero])
    (by simp [ev1, s1, L, h, p1ShflCond, p1Ctrl, BlockState.setReg, hdisj.1.2.2.2.2.1, hdisj.1.2.2.2.2.2.1,
          (hdisj.2.2.2.2.1 _ (string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p1ShflCond, p1Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)).2.1.symm])
    (by simp [ev1, s1, L, h, p1ShflCond, p1Ctrl, BlockState.setReg, hdisj.1.2.2.2.2.2.2.2.1,
          (hdisj.2.2.2.2.1 _ (string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p1ShflCond, p1Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)).2.2.1.symm])
    (by simp [ev1, s1, L, h, p1ShflCond, p1Ctrl, BlockState.setReg,
          (hdisj.2.2.2.2.1 _ (string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p1ShflCond, p1Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)).2.2.2.1.symm])
    hwstep hguard0
  rw [htEq] at hp1_arm
  obtain ⟨ev2, hvisitArm, hv2, hpresArm⟩ := hp1_arm
  have hstages : warpPrefixStages vl = phase1Stages cfg.nsplits cfg.numWarps (t / 32) i := by
    unfold phase1Stages; rw [if_pos htsLt]
  -- Helpers showing `ev2` preserves `IterRegs` and `val`
  have hpres_not_arm : ∀ {d sh} (r : RegName),
      r ≠ helper h → r ≠ helper (h + 1) → r ≠ helper (h + 2) → r ≠ helper (h + 3) → r ≠ helper (h + 4) →
      (∀ j < 5, ∀ suf, r ≠ siteReg (s + 5 + j) suf) → (¬ r.startsWith p1ShflCond) →
      ev2.state.regs d sh r = ev.state.regs d sh r := by
    intro d sh r hr0 hr1 hr2 hr3 hr4 hrs hrc
    have h1 := hpresArm d sh r hr0 hr3 hr4 hrs hrc
    have hneC : r ≠ p1ShflCond ++ "_condition" := fun heq => hrc (by subst heq; exact string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p1ShflCond, p1Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)
    simpa [ev1, s1, BlockState.setReg, hr0, hr1, hr2, hr3, hneC] using h1
  have hpres_proc : ∀ {d sh} (reg : String),
      ev2.state.regs d sh (L.proc ++ reg) = ev.state.regs d sh (L.proc ++ reg) := by
    intro d sh reg
    apply hpres_not_arm
    · exact Ne.symm (helper_ne_proc cfg h reg)
    · exact Ne.symm (helper_ne_proc cfg (h + 1) reg)
    · exact Ne.symm (helper_ne_proc cfg (h + 2) reg)
    · exact Ne.symm (helper_ne_proc cfg (h + 3) reg)
    · exact Ne.symm (helper_ne_proc cfg (h + 4) reg)
    · intro j _ suf; exact Ne.symm (siteReg_ne_proc cfg (s + 5 + j) suf reg)
    · intro hc; exact ctrl_ne_proc cfg _ (startsWith_of_startsWith_append (by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide) (startsWith_of_startsWith_append (by dsimp [L, ScanConfig.layout]; cases cfg.hasInputOff <;> decide) hc)) reg rfl
  have hiter2 : IterRegs cfg t i ev2.state := by
    refine iterRegs_preserved hiter (baseRegs_preserved hiter.1 ?_ ?_ (hpres_proc "lane_id")
      (hpres_proc "warp_id") (hpres_proc "total_tiles") (hpres_proc "iters"))
      (hpres_proc "i") (hpres_proc "warp_task_id") (hpres_proc "tile_start") (hpres_proc "valid_len")
    · apply hpres_not_arm
      · exact Ne.symm (helper_ne_outSplits h)
      · exact Ne.symm (helper_ne_outSplits (h + 1))
      · exact Ne.symm (helper_ne_outSplits (h + 2))
      · exact Ne.symm (helper_ne_outSplits (h + 3))
      · exact Ne.symm (helper_ne_outSplits (h + 4))
      · intro j _ suf; exact Ne.symm (siteReg_ne_outSplits (s + 5 + j) suf)
      · intro hc; exact ctrl_ne_outSplits cfg _ (startsWith_of_startsWith_append (by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide) (startsWith_of_startsWith_append (by dsimp [L, ScanConfig.layout]; cases cfg.hasInputOff <;> decide) hc)) rfl
    · apply hpres_not_arm
      · exact Ne.symm (helper_ne_procNext cfg h "nsplits")
      · exact Ne.symm (helper_ne_procNext cfg (h + 1) "nsplits")
      · exact Ne.symm (helper_ne_procNext cfg (h + 2) "nsplits")
      · exact Ne.symm (helper_ne_procNext cfg (h + 3) "nsplits")
      · exact Ne.symm (helper_ne_procNext cfg (h + 4) "nsplits")
      · intro j _ suf; exact Ne.symm (siteReg_ne_procNext cfg (s + 5 + j) suf "nsplits")
      · intro hc; exact ctrl_ne_procNext cfg _ (startsWith_of_startsWith_append (by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide) (startsWith_of_startsWith_append (by dsimp [L, ScanConfig.layout]; cases cfg.hasInputOff <;> decide) hc)) "nsplits" rfl
  have hval2 : ev2.state.regs .int [] (L.proc ++ "val") =
      some (Tile.scalar (phase1InitVec cfg.nsplits x (wtid * 32) ⟨t % 32, hlLt⟩)) := by
    rw [hpres_proc "val"]; exact hval
  -- Step 3: post-shuffle 3-stmt code (`prefix_inclusive`, `prefix_target`, `p1Ctrl_0_8_condition`)
  let pincVal : Int := windowSumInt (warpPrefixStages vl) (phase1InitVec cfg.nsplits x (wtid * 32)) ⟨t % 32, hlLt⟩
  let ptgtVal : Int := pincVal - phase1InitVec cfg.nsplits x (wtid * 32) ⟨t % 32, hlLt⟩
  let isLast : Bool := decide (((t % 32 : Nat) : Int) = (vl : Int) - 1)
  let s3 := (((ev2.state.setReg (L.proc ++ "prefix_inclusive") .int [] (Tile.scalar pincVal)).setReg
      (L.proc ++ "prefix_target") .int [] (Tile.scalar ptgtVal)).setReg
      (p1Ctrl ++ "_0_8_condition") .bool [] (Tile.scalar isLast))
  have hstep3 : stepPrefixCode
      [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper h)),
       .assign .int [] (L.proc ++ "prefix_target") (.sub .int .nil rPinc rVal),
       .assign .bool [] (p1Ctrl ++ "_0_8_condition")
         (.eq .int .nil (.castNatToInt rL) (.sub .int .nil rVlen (.constInt 1)))] ev2.state = some s3 := by
    rw [stepPrefixCode_assign (by simp [evalOp, hv2]; rfl)]
    rw [stepPrefixCode_assign (by
      simp [evalOp, rPinc, L, rVal, BlockState.setReg,
        proc_ne_of_ne cfg (by decide : "val" ≠ "prefix_inclusive"), hval2,
        Tile.bop, NumericDType.sub, -Tile.scalar_eta, Tile.scalar]; rfl)]
    rw [stepPrefixCode_assign (v := Tile.scalar isLast) (by
      have hisEq : decide (((t : Int) % 32) = min 32 ((cfg.nsplits : Int) - ((i : Int) * (cfg.numWarps : Int) + (t : Int) / 32) * 32) - 1) = isLast := by
        simp only [isLast, vl, wtid]; apply decide_eq_decide.mpr; omega
      simp [evalOp, rL, L, rVlen, BlockState.setReg,
        proc_ne_of_ne cfg (by decide : "lane_id" ≠ "prefix_target"),
        proc_ne_of_ne cfg (by decide : "lane_id" ≠ "prefix_inclusive"),
        proc_ne_of_ne cfg (by decide : "valid_len" ≠ "prefix_target"),
        proc_ne_of_ne cfg (by decide : "valid_len" ≠ "prefix_inclusive"),
        hiter2.1.2.2.1, hiter2.2.2.2.2,
        Tile.bop, Tile.cop, NumericDType.sub, ComparableDType.eq, -Tile.scalar_eta, Tile.scalar, hisEq])]
    rfl
  let ev3 : Prefix := ⟨s3, ev2.code ++
    [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper h)),
     .assign .int [] (L.proc ++ "prefix_target") (.sub .int .nil rPinc rVal),
     .assign .bool [] (p1Ctrl ++ "_0_8_condition")
       (.eq .int .nil (.castNatToInt rL) (.sub .int .nil rVlen (.constInt 1)))]⟩
  have hrun3 : Prefix.run ev2 _ = some ev3 := prefixRun_eq rfl hstep3
  have hiter3 : IterRegs cfg t i s3 := by
    apply iterRegs_setReg_of_ne
    · apply iterRegs_setReg_of_ne
      · apply iterRegs_setReg_of_ne hiter2
        · exact proc_ne_outSplits _ _
        · exact proc_ne_procNext _ _ _
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_outSplits _ _
      · exact proc_ne_procNext _ _ _
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
    · exact ctrl_ne_outSplits cfg _ (ctrl_startsWith2 cfg _ _)
    · exact ctrl_ne_procNext cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
  have hptgt3 : t % 32 < vl →
      s3.regs .int [] (L.proc ++ "prefix_target") =
        some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x (wtid * 32 + j) : Int))) := by
    intro hlvl
    have hneq : L.proc ++ "prefix_target" ≠ p1Ctrl ++ "_0_8_condition" :=
      Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _)
    have heq := phase1_excl_eq_localSum cfg.nsplits x (wtid * 32) ⟨t % 32, hlLt⟩ hlvl
    dsimp only at heq
    have hvalEq : phase1InitVec cfg.nsplits x (wtid * 32) ⟨t % 32, hlLt⟩ = (x (wtid * 32 + t % 32) : Int) := by
      simp [phase1InitVec]; intro h; omega
    simp only [s3, BlockState.setReg, hneq, ↓reduceDIte, castTile, ptgtVal, pincVal, hvalEq]
    exact congrArg (fun v => some (Tile.scalar v)) heq
  -- Now branch on `t % 32 = vl - 1`
  by_cases hlast : t % 32 = vl - 1
  · have hisLast : isLast = Bool.true := by simp [isLast]; omega
    have hpincLast : pincVal = tileSum cfg.nsplits x wtid := by
      have h1 := phase1_last_eq_tileSum cfg.nsplits x wtid hvlPos
      have hfin : (⟨t % 32, hlLt⟩ : Fin 32) = ⟨vl - 1, by omega⟩ := Fin.ext hlast
      simpa [pincVal, hfin] using h1
    let s4 := (s3.setReg (siteReg (s + 10) "_arg0") .ptr [] (Tile.scalar (cfg.psum, wtid))).setReg
        (siteReg (s + 10) "_arg1") .int [] (Tile.scalar (tileSum cfg.nsplits x wtid))
    have hstep4 : stepPrefixCode
        [.assign .ptr [] (siteReg (s + 10) "_arg0")
           (.ptrAdd .nil (.ptrBase cfg.psum) (.castIntToNat rWtid)),
         .assign .int [] (siteReg (s + 10) "_arg1") rPinc] s3 = some s4 := by
      rw [stepPrefixCode_assign (v := Tile.scalar (cfg.psum, wtid)) (by
        have hwn : (((i : Int) * (cfg.numWarps : Int) + (t / 32 : Int)).toNat) = wtid := by omega
        simp [evalOp, rWtid, L, hiter3.2.2.1, tile_ptrAdd_scalar, hwn])]
      rw [stepPrefixCode_assign (by
        have hne1 : L.proc ++ "prefix_inclusive" ≠ siteReg (s + 10) "_arg0" :=
          Ne.symm (siteReg_ne_proc _ _ _ _)
        have hne2 : L.proc ++ "prefix_inclusive" ≠ p1Ctrl ++ "_0_8_condition" :=
          Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
        have hne3 : L.proc ++ "prefix_inclusive" ≠ L.proc ++ "prefix_target" :=
          proc_ne_of_ne _ (by decide)
        simp [evalOp, rPinc, L, s3, BlockState.setReg, hne1, hne2, hne3, hpincLast]; rfl)]
      rfl
    let ev4 : Prefix := ⟨s4, ev3.code ++
      [.assign .ptr [] (siteReg (s + 10) "_arg0")
         (.ptrAdd .nil (.ptrBase cfg.psum) (.castIntToNat rWtid)),
       .assign .int [] (siteReg (s + 10) "_arg1") rPinc]⟩
    have hrun4 : Prefix.run ev3 _ = some ev4 := prefixRun_eq rfl hstep4
    have hlsSt := lowerSite_store (cfg := cfg) (oracle := oracle) (t := t)
      (pc := { pc with warpStep := warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i + warpPrefixStages vl })
      (state := s4) (id := s + 10) (st := cfg.storage) (r := cfg.psum) (off := wtid)
      (v := tileSum cfg.nsplits x wtid)
      (by simp [s4, BlockState.setReg, siteReg])
      (by simp [s4, BlockState.setReg])
    rw [cfg.psumGlobal] at hlsSt
    change lowerSite (cfg.laneArgs oracle t) _ s4 (mkStoreSite (s + 10) cfg.storage) =
      some (_, [.emit (storeSiteGroup (s + 10) (cfg.psumAddr wtid) (tileSum cfg.nsplits x wtid))]) at hlsSt
    have hiter4 : IterRegs cfg t i s4 := by
      apply iterRegs_setReg_of_ne
      · apply iterRegs_setReg_of_ne hiter3
        · exact siteReg_ne_outSplits _ _
        · exact siteReg_ne_procNext _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_outSplits _ _
      · exact siteReg_ne_procNext _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
    have hptgt4 : s4.regs .int [] (L.proc ++ "prefix_target") =
        some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x (wtid * 32 + j) : Int))) := by
      have hne1 : L.proc ++ "prefix_target" ≠ siteReg (s + 10) "_arg1" := Ne.symm (siteReg_ne_proc _ _ _ _)
      have hne2 : L.proc ++ "prefix_target" ≠ siteReg (s + 10) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
      simp only [s4, BlockState.setReg, hne1, hne2, ↓reduceIte]
      exact hptgt3 (by omega)
    let rest : Cursor :=
      { pc with
        warpStep := warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i + warpPrefixStages vl,
        work := ([] ++ [.code []]) ++ [.code []] ++
          [.code (cfg.bodyNodes.drop 2), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
    refine ⟨⟨ev4, some (storeSiteGroup (s + 10) (cfg.psumAddr wtid) (tileSum cfg.nsplits x wtid), rest)⟩,
      rest, ?_, ?_⟩
    · have hcond3 : ev3.state.regs .bool [] (p1Ctrl ++ "_0_8_condition") = some (Tile.scalar Bool.true) := by
        simp [ev3, s3, BlockState.setReg, hisLast]
      simp [visitWork, visitNodes, visitNode, p1AfterLd, hrun1, ev1, hcond1, -Tile.scalar_eta, Tile.scalar, ↓reduceIte,
        hvisitArm, hrun3, hcond3, hrun4, ev4, hlsSt, visitSite, Option.bind_some, rest]
    · rw [if_pos hlast]
      refine ⟨rfl, fun vs => ?_⟩
      rw [cursor_resume_readLane_none rfl]
      refine ⟨?_, hws, hinv, hrl, hcta, ?_, hret, ⟨hi, hvlPos, hlast, hiter4, hptgt4⟩⟩
      · dsimp only [rest, stripEmptyCodes, phaseWork, ScanConfig.bodyNodes, ScanConfig.layout]; cases hcfg : cfg.hasInputOff <;> simp [scanSpecLoopBody, isEmptyCode, hcfg]
      · simp [rest, phaseWarpStep, hstages]
  · have hisLast : isLast = Bool.false := by simp [isLast]; omega
    have hpc3 : ({ pc with warpStep := warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i + warpPrefixStages vl } : Cursor).warpStep =
        warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i + phase1Stages cfg.nsplits cfg.numWarps (t / 32) i := by
      simp [hstages]
    obtain ⟨cut, rest, hvw, hnext, hinvB⟩ := visitWork_b1Sync (cfg := cfg) (x := x) (oracle := oracle)
      (ev := ev3) (pc := { pc with warpStep := warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i + warpPrefixStages vl })
      ht hi hws hinv hrl hcta hpc3 hret hiter3 hptgt3
    refine ⟨cut, rest, ?_, ?_⟩
    · have hcond3 : ev3.state.regs .bool [] (p1Ctrl ++ "_0_8_condition") = some (Tile.scalar Bool.false) := by
        simp [ev3, s3, BlockState.setReg, hisLast]
      simpa [visitWork, visitNodes, visitNode, p1AfterLd, hrun1, ev1, hcond1, -Tile.scalar_eta, Tile.scalar, ↓reduceIte,
        hvisitArm, hrun3, hcond3, Option.bind_some] using hvw
    · rw [if_neg hlast]
      exact ⟨hnext, hinvB⟩

/-- Execute `p2AfterCarry` when `w = 0` and `prefix_inclusive` holds `cumTilePrefix (i * numWarps + l)`
whenever `l < nt`. -/
private theorem visitWork_p2AfterCarry {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {t i : Nat} (ht : t < cfg.threadCount) (hi : i < cfg.numIters) (hw0 : t / 32 = 0)
    {ev : Prefix} {pc : Cursor}
    (hws : pc.wholeSimt = Bool.true) (hinv : pc.invalid = Bool.false)
    (hrl : pc.readLanes = []) (hcta : pc.ctaPhase = 2 * i + 1)
    (hwstep : pc.warpStep = warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) (i + 1))
    (hret : pc.returned = none)
    (hiter : IterRegs cfg t i ev.state)
    (hnti : ev.state.regs .int [] (cfg.layout.proc ++ "num_tiles_this_iter") =
      some (Tile.scalar ((min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps) : Nat) : Int)))
    (hpinc : t % 32 < min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps) →
      ev.state.regs .int [] (cfg.layout.proc ++ "prefix_inclusive") =
        some (Tile.scalar (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + t % 32))))
    (hptgt : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
      ev.state.regs .int [] (cfg.layout.proc ++ "prefix_target") =
        some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int)))) :
    let L := cfg.layout
    let s := L.siteBase
    let p2Ctrl := L.ctrl ++ "_0_2_0_6"
    let rI : Op .int [] := .ref .int [] (L.proc ++ "i")
    let rL : Op .nat [] := .ref .nat [] (L.proc ++ "lane_id")
    let rPinc : Op .int [] := .ref .int [] (L.proc ++ "prefix_inclusive")
    let rNti : Op .int [] := .ref .int [] (L.proc ++ "num_tiles_this_iter")
    let cWarps : Op .int [] := .castNatToInt (.constNat cfg.numWarps)
    let p2AfterCarry : List Node :=
      [.code [.assign .bool [] (p2Ctrl ++ "_0_8_condition") (.lt .int .nil (.castNatToInt rL) rNti)],
       .branch (p2Ctrl ++ "_0_8_condition")
         [.code [.assign .ptr [] (siteReg (s + 19) "_arg0")
                   (.ptrAdd .nil (.ptrBase cfg.psum)
                     (.castIntToNat (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rL)))),
                 .assign .int [] (siteReg (s + 19) "_arg1") rPinc],
          .site (mkStoreSite (s + 19) cfg.storage)] []]
    let nt := min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps)
    ∃ cut rest,
      visitWork (cfg.laneArgs oracle t)
        [.code p2AfterCarry, .code (cfg.bodyNodes.drop 5), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]
        ev pc = some cut ∧
      (if t % 32 < nt then
         cut.next = some (storeSiteGroup (s + 19) (cfg.psumAddr (i * cfg.numWarps + t % 32))
           (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + t % 32)), rest) ∧
         ∀ vs, LaneStateInv cfg x t (.afterP2Store i)
           (rest.resume (storeSiteGroup (s + 19) (cfg.psumAddr (i * cfg.numWarps + t % 32))
             (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + t % 32))) vs)
           cut.evaluated.state
       else
         cut.next = some (syncArrGroup cfg, rest) ∧
         ∀ vs, LaneStateInv cfg x t (.beforeB2Wait i)
           (rest.resume (syncArrGroup cfg) vs) cut.evaluated.state) := by
  intro L s p2Ctrl rI rL rPinc rNti cWarps p2AfterCarry nt
  let condVal : Bool := decide (((t % 32 : Nat) : Int) < (nt : Int))
  let s1 := ev.state.setReg (p2Ctrl ++ "_0_8_condition") .bool [] (Tile.scalar condVal)
  have hstep1 : stepPrefixCode
      [.assign .bool [] (p2Ctrl ++ "_0_8_condition") (.lt .int .nil (.castNatToInt rL) rNti)] ev.state = some s1 := by
    rw [stepPrefixCode_assign (v := Tile.scalar condVal) (by
      have hcEq : decide ((t : Int) % 32 < (nt : Int)) = condVal := by
        simp only [condVal]; apply decide_eq_decide.mpr; omega
      have hntEq : ((min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps) : Nat) : Int) = (nt : Int) := rfl
      simp [evalOp, rL, L, rNti, hiter.1.2.2.1, hnti, hntEq, Tile.bop,
        Tile.cop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, hcEq])]
    rfl
  let ev1 : Prefix := ⟨s1, ev.code ++
    [.assign .bool [] (p2Ctrl ++ "_0_8_condition") (.lt .int .nil (.castNatToInt rL) rNti)]⟩
  have hrun1 : Prefix.run ev _ = some ev1 := prefixRun_eq rfl hstep1
  have hiter1 : IterRegs cfg t i s1 := by
    apply iterRegs_setReg_of_ne hiter
    · exact ctrl_ne_outSplits cfg _ (ctrl_startsWith2 cfg _ _)
    · exact ctrl_ne_procNext cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _
  have hptgt1 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
      s1.regs .int [] (L.proc ++ "prefix_target") =
        some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int))) := by
    intro hlt
    have hne : L.proc ++ "prefix_target" ≠ p2Ctrl ++ "_0_8_condition" :=
      Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _)
    simp only [s1, BlockState.setReg, hne, ↓reduceIte]
    exact hptgt hlt
  by_cases hlnt : t % 32 < nt
  · have hcv : condVal = Bool.true := by simp [condVal]; omega
    let offNat := i * cfg.numWarps + t % 32
    let stVal := cumTilePrefix cfg.nsplits x offNat
    let s2 := (s1.setReg (siteReg (s + 19) "_arg0") .ptr [] (Tile.scalar (cfg.psum, offNat))).setReg
        (siteReg (s + 19) "_arg1") .int [] (Tile.scalar stVal)
    have hstep2 : stepPrefixCode
        [.assign .ptr [] (siteReg (s + 19) "_arg0")
           (.ptrAdd .nil (.ptrBase cfg.psum)
             (.castIntToNat (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rL)))),
         .assign .int [] (siteReg (s + 19) "_arg1") rPinc] s1 = some s2 := by
      rw [stepPrefixCode_assign (v := Tile.scalar (cfg.psum, offNat)) (by
        have hcast : ((i : Int) * (cfg.numWarps : Int) + (t % 32 : Int)).toNat = offNat := by omega
        simp [evalOp, rI, L, cWarps, rL, hiter1.2.1, hiter1.1.2.2.1,
          Tile.bop, NumericDType.mul, NumericDType.add,
          -Tile.scalar_eta, Tile.scalar, hcast, tile_ptrAdd_raw])]
      rw [stepPrefixCode_assign (v := Tile.scalar stVal) (by
        have hne1 : L.proc ++ "prefix_inclusive" ≠ siteReg (s + 19) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
        have hne2 : L.proc ++ "prefix_inclusive" ≠ p2Ctrl ++ "_0_8_condition" :=
          Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
        simp [evalOp, rPinc, L, s1, BlockState.setReg, hne1, hne2, hpinc hlnt, stVal, offNat])]
      rfl
    let ev2 : Prefix := ⟨s2, ev1.code ++
      [.assign .ptr [] (siteReg (s + 19) "_arg0")
         (.ptrAdd .nil (.ptrBase cfg.psum)
           (.castIntToNat (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rL)))),
       .assign .int [] (siteReg (s + 19) "_arg1") rPinc]⟩
    have hrun2 : Prefix.run ev1 _ = some ev2 := prefixRun_eq rfl hstep2
    have hlsSt := lowerSite_store (cfg := cfg) (oracle := oracle) (t := t) (pc := pc)
      (state := s2) (id := s + 19) (st := cfg.storage) (r := cfg.psum) (off := offNat) (v := stVal)
      (by simp [s2, BlockState.setReg, siteReg])
      (by simp [s2, BlockState.setReg])
    rw [cfg.psumGlobal] at hlsSt
    change lowerSite (cfg.laneArgs oracle t) pc s2 (mkStoreSite (s + 19) cfg.storage) =
      some (pc, [.emit (storeSiteGroup (s + 19) (cfg.psumAddr offNat) stVal)]) at hlsSt
    have hiter2 : IterRegs cfg t i s2 := by
      apply iterRegs_setReg_of_ne
      · apply iterRegs_setReg_of_ne hiter1
        · exact siteReg_ne_outSplits _ _
        · exact siteReg_ne_procNext _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_outSplits _ _
      · exact siteReg_ne_procNext _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
    have hptgt2 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
        s2.regs .int [] (L.proc ++ "prefix_target") =
          some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int))) := by
      intro hlt
      have hne1 : L.proc ++ "prefix_target" ≠ siteReg (s + 19) "_arg1" := Ne.symm (siteReg_ne_proc _ _ _ _)
      have hne2 : L.proc ++ "prefix_target" ≠ siteReg (s + 19) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
      simp only [s2, BlockState.setReg, hne1, hne2, ↓reduceIte]
      exact hptgt1 hlt
    let rest : Cursor :=
      { pc with work := ([] ++ [.code []]) ++ [.code []] ++
          [.code (cfg.bodyNodes.drop 5), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
    refine ⟨⟨ev2, some (storeSiteGroup (s + 19) (cfg.psumAddr offNat) stVal, rest)⟩, rest, ?_, ?_⟩
    · have hcond1 : ev1.state.regs .bool [] (p2Ctrl ++ "_0_8_condition") = some (Tile.scalar Bool.true) := by
        simp [ev1, s1, BlockState.setReg, hcv]
      simp [visitWork, visitNodes, visitNode, p2AfterCarry, hrun1, hcond1, hrun2, ev2, hlsSt, visitSite, rest]
    · rw [if_pos hlnt]
      refine ⟨rfl, fun vs => ?_⟩
      rw [cursor_resume_readLane_none rfl]
      refine ⟨?_, hws, hinv, hrl, hcta, hwstep, hret, ⟨hi, hiter2, hptgt2⟩⟩
      · dsimp only [rest, stripEmptyCodes, phaseWork, ScanConfig.bodyNodes, ScanConfig.layout]; cases hcfg : cfg.hasInputOff <;> simp [scanSpecLoopBody, isEmptyCode, hcfg]
  · have hcv : condVal = Bool.false := by simp [condVal]; omega
    obtain ⟨cut, rest, hvw, hnext, hinvB⟩ := visitWork_b2Sync (cfg := cfg) (x := x) (oracle := oracle)
      (ev := ev1) ht hi hws hinv hrl hcta hwstep hret hiter1 hptgt1
    refine ⟨cut, rest, ?_, ?_⟩
    · have hcond1 : ev1.state.regs .bool [] (p2Ctrl ++ "_0_8_condition") = some (Tile.scalar Bool.false) := by
        simp [ev1, s1, BlockState.setReg, hcv]
      simpa [visitWork, visitNodes, visitNode, p2AfterCarry, hrun1, hcond1] using hvw
    · rw [if_neg hlnt]
      exact ⟨hnext, hinvB⟩

/-- Execute `p2AfterLd` once `w = 0` and `val` holds `phase2InitVec` at lane `t % 32`. -/
private theorem visitWork_p2AfterLd {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {t i : Nat} (ht : t < cfg.threadCount) (hi : i < cfg.numIters) (hw0 : t / 32 = 0)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    {ev : Prefix} {pc : Cursor}
    (hws : pc.wholeSimt = Bool.true) (hinv : pc.invalid = Bool.false)
    (hrl : pc.readLanes = []) (hcta : pc.ctaPhase = 2 * i + 1)
    (hwstep : pc.warpStep = warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i +
      phase1Stages cfg.nsplits cfg.numWarps (t / 32) i)
    (hret : pc.returned = none)
    (hiter : IterRegs cfg t i ev.state)
    (hnti : ev.state.regs .int [] (cfg.layout.proc ++ "num_tiles_this_iter") =
      some (Tile.scalar ((min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps) : Nat) : Int)))
    (hval : ev.state.regs .int [] (cfg.layout.proc ++ "val") =
      some (Tile.scalar (phase2InitVec cfg.nsplits cfg.numWarps i x
        ⟨t % 32, Nat.mod_lt t (by decide)⟩)))
    (hptgt : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
      ev.state.regs .int [] (cfg.layout.proc ++ "prefix_target") =
        some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int)))) :
    let L := cfg.layout
    let s := L.siteBase
    let h := L.helperBase
    let p2Ctrl := L.ctrl ++ "_0_2_0_6"
    let p2ShflCond := p2Ctrl ++ "_0_5"
    let rI : Op .int [] := .ref .int [] (L.proc ++ "i")
    let rL : Op .nat [] := .ref .nat [] (L.proc ++ "lane_id")
    let rVal : Op .int [] := .ref .int [] (L.proc ++ "val")
    let rPinc : Op .int [] := .ref .int [] (L.proc ++ "prefix_inclusive")
    let rNti : Op .int [] := .ref .int [] (L.proc ++ "num_tiles_this_iter")
    let cWarps : Op .int [] := .castNatToInt (.constNat cfg.numWarps)
    let p2AfterCarry : List Node :=
      [.code [.assign .bool [] (p2Ctrl ++ "_0_8_condition") (.lt .int .nil (.castNatToInt rL) rNti)],
       .branch (p2Ctrl ++ "_0_8_condition")
         [.code [.assign .ptr [] (siteReg (s + 19) "_arg0")
                   (.ptrAdd .nil (.ptrBase cfg.psum)
                     (.castIntToNat (.add .int .nil (.mul .int .nil rI cWarps) (.castNatToInt rL)))),
                 .assign .int [] (siteReg (s + 19) "_arg1") rPinc],
          .site (mkStoreSite (s + 19) cfg.storage)] []]
    let p2AfterLd : List Node :=
      [.code [.assign .int [] (helper (h + 5)) rVal,
              .assign .nat [] (helper (h + 6)) rL,
              .assign .int [] (helper (h + 7)) rNti,
              .assign .int [] (helper (h + 8)) (.constInt 1),
              .assign .bool [] (p2ShflCond ++ "_condition") (guardOp (helper (h + 7)) (helper (h + 8)))],
       .branch (p2ShflCond ++ "_condition")
         (warpPrefixArmNodes cfg.storage (helper (h + 5)) (helper (h + 6)) (helper (h + 7))
           (helper (h + 8)) (helper (h + 9)) p2ShflCond [s + 13, s + 14, s + 15, s + 16, s + 17]) [],
       .code [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper (h + 5))),
              .assign .bool [] (p2Ctrl ++ "_0_7_condition") (.gt .int .nil rI (.constInt 0))],
       .branch (p2Ctrl ++ "_0_7_condition")
         [.code [.assign .ptr [] (siteReg (s + 18) "_arg0")
                   (.ptrAdd .nil (.ptrBase cfg.psum)
                     (.castIntToNat (.sub .int .nil (.mul .int .nil rI cWarps) (.constInt 1))))],
          .site (mkLoadSite (s + 18) cfg.storage),
          .code [.assign .int [] (L.proc ++ "prefix_inclusive")
                   (.add .int .nil rPinc (.ref .int [] (siteReg (s + 18) "_result")))]] []] ++ p2AfterCarry
    let nt := min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps)
    ∃ cut rest,
      visitWork (cfg.laneArgs oracle t)
        [.code p2AfterLd, .code (cfg.bodyNodes.drop 5), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]
        ev pc = some cut ∧
      (if 0 < i then
         cut.next = some (loadSiteGroup (s + 18) (cfg.psumAddr (i * cfg.numWarps - 1)), rest) ∧
         LaneStateInv cfg x t (.afterP2Carry i)
           (rest.resume (loadSiteGroup (s + 18) (cfg.psumAddr (i * cfg.numWarps - 1)))
             [some (.of .int (cumTilePrefix cfg.nsplits x (i * cfg.numWarps - 1)))])
           cut.evaluated.state
       else if t % 32 < nt then
         cut.next = some (storeSiteGroup (s + 19) (cfg.psumAddr (i * cfg.numWarps + t % 32))
           (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + t % 32)), rest) ∧
         ∀ vs, LaneStateInv cfg x t (.afterP2Store i)
           (rest.resume (storeSiteGroup (s + 19) (cfg.psumAddr (i * cfg.numWarps + t % 32))
             (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + t % 32))) vs)
           cut.evaluated.state
       else
         cut.next = some (syncArrGroup cfg, rest) ∧
         ∀ vs, LaneStateInv cfg x t (.beforeB2Wait i)
           (rest.resume (syncArrGroup cfg) vs) cut.evaluated.state) := by
  intro L s h p2Ctrl p2ShflCond rI rL rVal rPinc rNti cWarps p2AfterCarry p2AfterLd nt
  have hWpos := cfg.warpsPos
  have hWle := cfg.warpsLe
  have hlLt : t % 32 < 32 := Nat.mod_lt t (by decide)
  have htEq : 0 * 32 + t % 32 = t := by omega
  have hiMul : i * cfg.numWarps < cfg.totalTiles := iter_mul_lt_totalTiles hi
  have hntPos : 0 < nt := by omega
  have hntLe : nt ≤ 32 := by omega
  have hguard0 : (1 : Int) < min ((nt : Int) * 2) 32 := by omega
  have hdisj := scanLayout_disj_helpers cfg
  -- Step 1: 5-stmt setup code before shuffle branch
  let s1 := (((((ev.state.setReg (helper (h + 5)) .int []
      (Tile.scalar (phase2InitVec cfg.nsplits cfg.numWarps i x ⟨t % 32, hlLt⟩))).setReg
      (helper (h + 6)) .nat [] (Tile.scalar (t % 32))).setReg
      (helper (h + 7)) .int [] (Tile.scalar (nt : Int))).setReg
      (helper (h + 8)) .int [] (Tile.scalar (1 : Int))).setReg
      (p2ShflCond ++ "_condition") .bool [] (Tile.scalar Bool.true))
  have hstep1 : stepPrefixCode
      [.assign .int [] (helper (h + 5)) rVal,
       .assign .nat [] (helper (h + 6)) rL,
       .assign .int [] (helper (h + 7)) rNti,
       .assign .int [] (helper (h + 8)) (.constInt 1),
       .assign .bool [] (p2ShflCond ++ "_condition") (guardOp (helper (h + 7)) (helper (h + 8)))] ev.state = some s1 := by
    rw [stepPrefixCode_assign (by simp [evalOp, rVal, L, hval]; rfl)]
    rw [stepPrefixCode_assign (by
      simp [evalOp, rL, L, BlockState.setReg, Ne.symm (helper_ne_proc cfg (h + 5) "lane_id"), hiter.1.2.2.1]; rfl)]
    rw [stepPrefixCode_assign (v := Tile.scalar (nt : Int)) (by
      have hntEq : min (cfg.numWarps : Int) ((cfg.totalTiles - i * cfg.numWarps : Nat) : Int) = (nt : Int) := by
        dsimp [nt]; omega
      simp [evalOp, rNti, L, BlockState.setReg,
        Ne.symm (helper_ne_proc cfg (h + 6) "num_tiles_this_iter"),
        Ne.symm (helper_ne_proc cfg (h + 5) "num_tiles_this_iter"), hnti, hntEq])]
    rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
      rw [evalOp_guardOp (vl := (nt : Int)) (vc := 1)
        (by simp [L, h, BlockState.setReg, hdisj.2.1.2.2.2.2.2.2.2.1])
        (by simp [BlockState.setReg])]
      rw [decide_eq_true hguard0])]
    rfl
  let ev1 : Prefix := ⟨s1, ev.code ++
    [.assign .int [] (helper (h + 5)) rVal,
     .assign .nat [] (helper (h + 6)) rL,
     .assign .int [] (helper (h + 7)) rNti,
     .assign .int [] (helper (h + 8)) (.constInt 1),
     .assign .bool [] (p2ShflCond ++ "_condition") (guardOp (helper (h + 7)) (helper (h + 8)))]⟩
  have hrun1 : Prefix.run ev _ = some ev1 := prefixRun_eq rfl hstep1
  -- Step 2: run `warpPrefixArmNodes` via `visitNodes_warpPrefixArm`
  have hnn2 : ∀ j : Fin 32, 0 ≤ phase2InitVec cfg.nsplits cfg.numWarps i x j := fun j => by
    unfold phase2InitVec; split_ifs
    · unfold tileSum; exact Finset.sum_nonneg (fun _ _ => Int.natCast_nonneg _)
    · omega
  have htot2 : warpTotalInt (phase2InitVec cfg.nsplits cfg.numWarps i x) < (2 ^ 31 : Int) := by
    have hle := phase2InitVec_total_le cfg.nsplits cfg.numWarps i hWle x
    omega
  have hor2 : ∀ j < 5, ((2 ^ j : Nat) : Int) < min ((nt : Int) * 2) 32 →
      CudaShflUpWarpStepI32 0 (s + 13 + j)
        (warpStepBeforeIter cfg.nsplits cfg.numWarps 0 i + phase1Stages cfg.nsplits cfg.numWarps 0 i + j)
        (2 ^ j) (windowSumInt j (phase2InitVec cfg.nsplits cfg.numWarps i x)) oracle := by
    intro j hj hjb
    exact horacle.phase2 i hi j hj hjb
  have hcond1 : s1.regs .bool [] (p2ShflCond ++ "_condition") = some (Tile.scalar Bool.true) := by
    simp [s1, BlockState.setReg]
  have hp2_arm := visitNodes_warpPrefixArm (cfg := cfg) (oracle := oracle)
    (w := 0) hWpos (l := ⟨t % 32, hlLt⟩) (sBase := s + 13)
    (v := helper (h + 5)) (lane := helper (h + 6)) (len := helper (h + 7))
    (ctr := helper (h + 8)) (res := helper (h + 9)) (cond := p2ShflCond)
    hdisj.2.1 hdisj.2.2.2.1 (by cases hcfg : cfg.hasInputOff <;> simp [p2ShflCond, p2Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) hdisj.2.2.2.2.2 hntLe hnn2 htot2
    (ws0 := warpStepBeforeIter cfg.nsplits cfg.numWarps 0 i + phase1Stages cfg.nsplits cfg.numWarps 0 i) hor2
    (ev := ev1) (pc := pc)
    (by simp [ev1, s1, L, h, p2ShflCond, p2Ctrl, BlockState.setReg, hdisj.2.1.1, hdisj.2.1.2.1, hdisj.2.1.2.2.1,
          (hdisj.2.2.2.2.2 _ (string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p2ShflCond, p2Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)).1.symm, windowSumInt_zero])
    (by simp [ev1, s1, L, h, p2ShflCond, p2Ctrl, BlockState.setReg, hdisj.2.1.2.2.2.2.1, hdisj.2.1.2.2.2.2.2.1,
          (hdisj.2.2.2.2.2 _ (string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p2ShflCond, p2Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)).2.1.symm])
    (by simp [ev1, s1, L, h, p2ShflCond, p2Ctrl, BlockState.setReg, hdisj.2.1.2.2.2.2.2.2.2.1,
          (hdisj.2.2.2.2.2 _ (string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p2ShflCond, p2Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)).2.2.1.symm])
    (by simp [ev1, s1, L, h, p2ShflCond, p2Ctrl, BlockState.setReg,
          (hdisj.2.2.2.2.2 _ (string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p2ShflCond, p2Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)).2.2.2.1.symm])
    (by simpa [hw0] using hwstep) hguard0
  rw [htEq] at hp2_arm
  obtain ⟨ev2, hvisitArm, hv2, hpresArm⟩ := hp2_arm
  have hstages2 : warpStepBeforeIter cfg.nsplits cfg.numWarps 0 i +
      phase1Stages cfg.nsplits cfg.numWarps 0 i + warpPrefixStages nt =
      warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) (i + 1) := by
    rw [hw0]; simp [warpStepBeforeIter, phase2Stages, nt, ScanConfig.totalTiles]
  have hpres_not_arm : ∀ {d sh} (r : RegName),
      r ≠ helper (h + 5) → r ≠ helper (h + 6) → r ≠ helper (h + 7) → r ≠ helper (h + 8) → r ≠ helper (h + 9) →
      (∀ j < 5, ∀ suf, r ≠ siteReg (s + 13 + j) suf) → (¬ r.startsWith p2ShflCond) →
      ev2.state.regs d sh r = ev.state.regs d sh r := by
    intro d sh r hr0 hr1 hr2 hr3 hr4 hrs hrc
    have h1 := hpresArm d sh r hr0 hr3 hr4 hrs hrc
    have hneC : r ≠ p2ShflCond ++ "_condition" := fun heq => hrc (by subst heq; exact string_startsWith_of_eq_append (by cases hcfg : cfg.hasInputOff <;> simp [p2ShflCond, p2Ctrl, L, ScanConfig.layout, scanLayout, hcfg]) rfl)
    simpa [ev1, s1, BlockState.setReg, hr0, hr1, hr2, hr3, hneC] using h1
  have hpres_proc : ∀ {d sh} (reg : String),
      ev2.state.regs d sh (L.proc ++ reg) = ev.state.regs d sh (L.proc ++ reg) := by
    intro d sh reg
    apply hpres_not_arm
    · exact Ne.symm (helper_ne_proc cfg (h + 5) reg)
    · exact Ne.symm (helper_ne_proc cfg (h + 6) reg)
    · exact Ne.symm (helper_ne_proc cfg (h + 7) reg)
    · exact Ne.symm (helper_ne_proc cfg (h + 8) reg)
    · exact Ne.symm (helper_ne_proc cfg (h + 9) reg)
    · intro j _ suf; exact Ne.symm (siteReg_ne_proc cfg (s + 13 + j) suf reg)
    · intro hc; exact ctrl_ne_proc cfg _ (startsWith_of_startsWith_append (by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide) (startsWith_of_startsWith_append (by dsimp [L, ScanConfig.layout]; cases cfg.hasInputOff <;> decide) hc)) reg rfl
  have hiter2 : IterRegs cfg t i ev2.state := by
    refine iterRegs_preserved hiter (baseRegs_preserved hiter.1 ?_ ?_ (hpres_proc "lane_id")
      (hpres_proc "warp_id") (hpres_proc "total_tiles") (hpres_proc "iters"))
      (hpres_proc "i") (hpres_proc "warp_task_id") (hpres_proc "tile_start") (hpres_proc "valid_len")
    · apply hpres_not_arm
      · exact Ne.symm (helper_ne_outSplits (h + 5))
      · exact Ne.symm (helper_ne_outSplits (h + 6))
      · exact Ne.symm (helper_ne_outSplits (h + 7))
      · exact Ne.symm (helper_ne_outSplits (h + 8))
      · exact Ne.symm (helper_ne_outSplits (h + 9))
      · intro j _ suf; exact Ne.symm (siteReg_ne_outSplits (s + 13 + j) suf)
      · intro hc; exact ctrl_ne_outSplits cfg _ (startsWith_of_startsWith_append (by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide) (startsWith_of_startsWith_append (by dsimp [L, ScanConfig.layout]; cases cfg.hasInputOff <;> decide) hc)) rfl
    · apply hpres_not_arm
      · exact Ne.symm (helper_ne_procNext cfg (h + 5) "nsplits")
      · exact Ne.symm (helper_ne_procNext cfg (h + 6) "nsplits")
      · exact Ne.symm (helper_ne_procNext cfg (h + 7) "nsplits")
      · exact Ne.symm (helper_ne_procNext cfg (h + 8) "nsplits")
      · exact Ne.symm (helper_ne_procNext cfg (h + 9) "nsplits")
      · intro j _ suf; exact Ne.symm (siteReg_ne_procNext cfg (s + 13 + j) suf "nsplits")
      · intro hc; exact ctrl_ne_procNext cfg _ (startsWith_of_startsWith_append (by dsimp [ScanConfig.layout]; cases cfg.hasInputOff <;> decide) (startsWith_of_startsWith_append (by dsimp [L, ScanConfig.layout]; cases cfg.hasInputOff <;> decide) hc)) "nsplits" rfl
  have hnti2 : ev2.state.regs .int [] (L.proc ++ "num_tiles_this_iter") = some (Tile.scalar (nt : Int)) := by
    rw [hpres_proc "num_tiles_this_iter"]; exact hnti
  have hptgt2 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
      ev2.state.regs .int [] (L.proc ++ "prefix_target") =
        some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int))) := by
    intro hlt; rw [hpres_proc "prefix_target"]; exact hptgt hlt
  -- Step 3: `prefix_inclusive := helper (h+5)`, `p2Ctrl_0_7_condition := i > 0`
  let pincVal : Int := windowSumInt (warpPrefixStages nt) (phase2InitVec cfg.nsplits cfg.numWarps i x) ⟨t % 32, hlLt⟩
  let iPos : Bool := decide ((i : Int) > 0)
  let s3 := (ev2.state.setReg (L.proc ++ "prefix_inclusive") .int [] (Tile.scalar pincVal)).setReg
      (p2Ctrl ++ "_0_7_condition") .bool [] (Tile.scalar iPos)
  have hstep3 : stepPrefixCode
      [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper (h + 5))),
       .assign .bool [] (p2Ctrl ++ "_0_7_condition") (.gt .int .nil rI (.constInt 0))] ev2.state = some s3 := by
    rw [stepPrefixCode_assign (by simp [evalOp, hv2]; rfl)]
    rw [stepPrefixCode_assign (v := Tile.scalar iPos) (by
      have hiPosEq : decide (0 < i) = iPos := by simp [iPos]
      simp [evalOp, rI, L, BlockState.setReg, proc_ne_of_ne cfg (by decide : "i" ≠ "prefix_inclusive"),
        hiter2.2.1, Tile.bop, Tile.cop, ComparableDType.gt, -Tile.scalar_eta, Tile.scalar, hiPosEq])]
    rfl
  let ev3 : Prefix := ⟨s3, ev2.code ++
    [.assign .int [] (L.proc ++ "prefix_inclusive") (.ref .int [] (helper (h + 5))),
     .assign .bool [] (p2Ctrl ++ "_0_7_condition") (.gt .int .nil rI (.constInt 0))]⟩
  have hrun3 : Prefix.run ev2 _ = some ev3 := prefixRun_eq rfl hstep3
  have hiter3 : IterRegs cfg t i s3 := by
    apply iterRegs_setReg_of_ne
    · apply iterRegs_setReg_of_ne hiter2
      · exact proc_ne_outSplits _ _
      · exact proc_ne_procNext _ _ _
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
    · exact ctrl_ne_outSplits _ _ (ctrl_startsWith2 cfg _ _)
    · exact ctrl_ne_procNext _ _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
    · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
  have hnti3 : s3.regs .int [] (L.proc ++ "num_tiles_this_iter") = some (Tile.scalar (nt : Int)) := by
    have hne1 : L.proc ++ "num_tiles_this_iter" ≠ p2Ctrl ++ "_0_7_condition" :=
      Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
    have hne2 : L.proc ++ "num_tiles_this_iter" ≠ L.proc ++ "prefix_inclusive" := proc_ne_of_ne _ (by decide)
    simp [s3, BlockState.setReg, hne1, hne2, hnti2]
  have hptgt3 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
      s3.regs .int [] (L.proc ++ "prefix_target") =
        some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int))) := by
    intro hlt
    have hne1 : L.proc ++ "prefix_target" ≠ p2Ctrl ++ "_0_7_condition" :=
      Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
    have hne2 : L.proc ++ "prefix_target" ≠ L.proc ++ "prefix_inclusive" := proc_ne_of_ne _ (by decide)
    simp only [s3, BlockState.setReg, hne1, hne2, ↓reduceIte]
    exact hptgt2 hlt
  have hpinc3 : s3.regs .int [] (L.proc ++ "prefix_inclusive") = some (Tile.scalar pincVal) := by
    have hne1 : L.proc ++ "prefix_inclusive" ≠ p2Ctrl ++ "_0_7_condition" :=
      Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
    simp [s3, BlockState.setReg, hne1]
  by_cases hiPos : 0 < i
  · have hiPosB : iPos = Bool.true := by simp [iPos]; omega
    let offC := i * cfg.numWarps - 1
    let s4 := s3.setReg (siteReg (s + 18) "_arg0") .ptr [] (Tile.scalar (cfg.psum, offC))
    have hstep4 : stepPrefixCode
        [.assign .ptr [] (siteReg (s + 18) "_arg0")
           (.ptrAdd .nil (.ptrBase cfg.psum)
             (.castIntToNat (.sub .int .nil (.mul .int .nil rI cWarps) (.constInt 1))))] s3 = some s4 := by
      rw [stepPrefixCode_assign (v := Tile.scalar (cfg.psum, offC)) (by
        have hcast : ((i : Int) * (cfg.numWarps : Int) - 1).toNat = offC := by
          have : 1 ≤ i * cfg.numWarps := Nat.mul_pos hiPos hWpos
          omega
        simp [evalOp, rI, L, cWarps, hiter3.2.1, Tile.bop, tile_ptrAdd_raw0,
          NumericDType.mul, NumericDType.sub, -Tile.scalar_eta, Tile.scalar, hcast])]
      rfl
    let ev4 : Prefix := ⟨s4, ev3.code ++
      [.assign .ptr [] (siteReg (s + 18) "_arg0")
         (.ptrAdd .nil (.ptrBase cfg.psum)
           (.castIntToNat (.sub .int .nil (.mul .int .nil rI cWarps) (.constInt 1))))]⟩
    have hrun4 : Prefix.run ev3 _ = some ev4 := prefixRun_eq rfl hstep4
    let pc2 : Cursor :=
      { pc with
        warpStep := warpStepBeforeIter cfg.nsplits cfg.numWarps 0 i +
          phase1Stages cfg.nsplits cfg.numWarps 0 i + warpPrefixStages nt }
    have hlsLd := lowerSite_load (cfg := cfg) (oracle := oracle) (t := t) (pc := pc2)
      (state := s4) (id := s + 18) (st := cfg.storage) (r := cfg.psum) (off := offC)
      (by simp [s4, BlockState.setReg])
    rw [cfg.psumGlobal] at hlsLd
    change lowerSite (cfg.laneArgs oracle t) pc2 s4 (mkLoadSite (s + 18) cfg.storage) =
      some (pc2, [.emit (loadSiteGroup (s + 18) (cfg.psumAddr offC))]) at hlsLd
    have hiter4 : IterRegs cfg t i s4 := by
      apply iterRegs_setReg_of_ne hiter3
      · exact siteReg_ne_outSplits _ _
      · exact siteReg_ne_procNext _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
    let rest : Cursor :=
      { pc2 with work :=
        ([] ++ [.code [.code [.assign .int [] (L.proc ++ "prefix_inclusive")
            (.add .int .nil rPinc (.ref .int [] (siteReg (s + 18) "_result")))]]]) ++
          [.code p2AfterCarry] ++
          [.code (cfg.bodyNodes.drop 5), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
    refine ⟨⟨ev4, some (loadSiteGroup (s + 18) (cfg.psumAddr offC), rest)⟩, rest, ?_, ?_⟩
    · have hcond3 : ev3.state.regs .bool [] (p2Ctrl ++ "_0_7_condition") = some (Tile.scalar Bool.true) := by
        simp [ev3, s3, BlockState.setReg, hiPosB]
      simp [visitWork, visitNodes, visitNode, p2AfterLd, List.cons_append, List.nil_append,
        hrun1, ev1, hcond1, -Tile.scalar_eta, Tile.scalar, ↓reduceIte, hvisitArm, hrun3, hcond3,
        hrun4, ev4, hlsLd, visitSite, Option.bind_some, rest, pc2]
    · rw [if_pos hiPos]
      refine ⟨rfl, ?_⟩
      have hrlR : rest.readLanes = [] := hrl
      rw [cursor_resume_loadSiteGroup hrlR]
      refine ⟨?_, hws, hinv, rfl, hcta, ?_, rfl, ⟨hi, hiPos, hw0, hiter4, ?_, ?_, ?_⟩⟩
      · dsimp only [rest, stripEmptyCodes, phaseWork, p2AfterCarry, p2Ctrl, L, s, rI, rL, rPinc, rNti, cWarps,
          ScanConfig.bodyNodes, ScanConfig.layout]
        cases hcfg : cfg.hasInputOff <;> simp [scanSpecLoopBody, isEmptyCode, hcfg, String.append_assoc]
      · simp [rest, pc2, phaseWarpStep, hstages2]
      · have hne : cfg.layout.proc ++ "num_tiles_this_iter" ≠ siteReg (s + 18) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
        have hntEq : (nt : Int) = min (cfg.numWarps : Int) ((cfg.totalTiles - i * cfg.numWarps : Nat) : Int) := by
          dsimp [nt]; omega
        simpa [ev4, s4, L, BlockState.setReg, hne, hntEq] using hnti3
      · have hne : cfg.layout.proc ++ "prefix_inclusive" ≠ siteReg (s + 18) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
        simpa [ev4, s4, L, BlockState.setReg, hne, pincVal, nt, ScanConfig.totalTiles] using hpinc3
      · intro hlt
        have hne : cfg.layout.proc ++ "prefix_target" ≠ siteReg (s + 18) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
        simpa [ev4, s4, L, BlockState.setReg, hne] using hptgt3 hlt
  · have hiZero : i = 0 := by omega
    have hiPosB : iPos = Bool.false := by simp [iPos, hiZero]
    let pc2 : Cursor :=
      { pc with
        warpStep := warpStepBeforeIter cfg.nsplits cfg.numWarps 0 i +
          phase1Stages cfg.nsplits cfg.numWarps 0 i + warpPrefixStages nt }
    have hpincCum : t % 32 < nt →
        s3.regs .int [] (L.proc ++ "prefix_inclusive") =
          some (Tile.scalar (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + t % 32))) := by
      intro hlnt
      rw [hpinc3]
      congr 1; congr 1
      have h2 := phase2_eq_cumTilePrefix cfg.nsplits cfg.numWarps i cfg.warpsPos cfg.warpsLe x ⟨t % 32, hlLt⟩ hlnt
      simpa [pincVal, hiZero, nt, ScanConfig.totalTiles] using h2
    obtain ⟨cut, rest, hvw, hpost⟩ := visitWork_p2AfterCarry (cfg := cfg) (x := x) (oracle := oracle)
      (ev := ev3) (pc := pc2) ht hi hw0 hws hinv hrl hcta hstages2 hret hiter3 hnti3 hpincCum hptgt3
    have hcond3 : ev3.state.regs .bool [] (p2Ctrl ++ "_0_7_condition") = some (Tile.scalar Bool.false) := by
      simp [ev3, s3, BlockState.setReg, hiPosB]
    refine ⟨cut, rest, ?_, ?_⟩
    · simp only [visitWork, visitNodes, visitNode, p2AfterLd, List.cons_append, List.nil_append,
        hrun1, ev1, hcond1, tile_scalar_true, tile_scalar_false, Bool.false_eq_true, ↓reduceIte,
        hvisitArm, hrun3, hcond3, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
      simpa only [visitWork, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind'] using hvw
    · rw [if_neg hiPos]; exact hpost

/-- Execute `p3StoreNodes` when `l < vl` and `prefix_target = Route.exclScan x (tstart + l)` ->
cuts at `storeSiteGroup (s + 22) (cfg.locAddr (tstart + l)) (Route.exclScan x (tstart + l))`. -/
private theorem visitWork_p3Store {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {t i : Nat} (ht : t < cfg.threadCount) (hi : i < cfg.numIters)
    {ev : Prefix} {pc : Cursor}
    (hws : pc.wholeSimt = Bool.true) (hinv : pc.invalid = Bool.false)
    (hrl : pc.readLanes = []) (hcta : pc.ctaPhase = 2 * i + 2)
    (hwstep : pc.warpStep = warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) (i + 1))
    (hret : pc.returned = none)
    (hiter : IterRegs cfg t i ev.state)
    (hptgt : ev.state.regs .int [] (cfg.layout.proc ++ "prefix_target") =
      some (Tile.scalar (Route.exclScan x ((i * cfg.numWarps + t / 32) * 32 + t % 32) : Int))) :
    let L := cfg.layout
    let s := L.siteBase
    let rTstart : Op .int [] := .ref .int [] (L.proc ++ "tile_start")
    let rL : Op .nat [] := .ref .nat [] (L.proc ++ "lane_id")
    let rPtgt : Op .int [] := .ref .int [] (L.proc ++ "prefix_target")
    let p3StoreNodes : List Node :=
      [.code [.assign .ptr [] (siteReg (s + 22) "_arg0")
                (.ptrAdd .nil (.ptrBase cfg.loc) (.castIntToNat (.add .int .nil rTstart (.castNatToInt rL)))),
              .assign .int [] (siteReg (s + 22) "_arg1") rPtgt],
       .site (mkStoreSite (s + 22) cfg.storage)]
    let j := (i * cfg.numWarps + t / 32) * 32 + t % 32
    ∃ cut rest,
      visitWork (cfg.laneArgs oracle t)
        [.code p3StoreNodes, .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]
        ev pc = some cut ∧
      cut.next = some (storeSiteGroup (s + 22) (cfg.locAddr j) (Route.exclScan x j : Int), rest) ∧
      ∀ vs, LaneStateInv cfg x t (.afterP3Store i)
        (rest.resume (storeSiteGroup (s + 22) (cfg.locAddr j) (Route.exclScan x j : Int)) vs)
        cut.evaluated.state := by
  intro L s rTstart rL rPtgt p3StoreNodes j
  let s1 := (ev.state.setReg (siteReg (s + 22) "_arg0") .ptr [] (Tile.scalar (cfg.loc, j))).setReg
      (siteReg (s + 22) "_arg1") .int [] (Tile.scalar (Route.exclScan x j : Int))
  have hstep1 : stepPrefixCode
      [.assign .ptr [] (siteReg (s + 22) "_arg0")
         (.ptrAdd .nil (.ptrBase cfg.loc) (.castIntToNat (.add .int .nil rTstart (.castNatToInt rL)))),
       .assign .int [] (siteReg (s + 22) "_arg1") rPtgt] ev.state = some s1 := by
    rw [stepPrefixCode_assign (v := Tile.scalar (cfg.loc, j)) (by
      have hcast : (((i : Int) * (cfg.numWarps : Int) + (t : Int) / 32) * 32 + (t : Int) % 32).toNat = j := by
        dsimp [j]; omega
      simp [evalOp, rTstart, rL, L, hiter.2.2.2.1, hiter.1.2.2.1, Tile.bop, tile_ptrAdd_raw0,
        NumericDType.add, -Tile.scalar_eta, Tile.scalar, hcast])]
    rw [stepPrefixCode_assign (by
      have hne : L.proc ++ "prefix_target" ≠ siteReg (s + 22) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
      simp [evalOp, rPtgt, L, BlockState.setReg, hne, hptgt, j]; rfl)]
    rfl
  let ev1 : Prefix := ⟨s1, ev.code ++
    [.assign .ptr [] (siteReg (s + 22) "_arg0")
       (.ptrAdd .nil (.ptrBase cfg.loc) (.castIntToNat (.add .int .nil rTstart (.castNatToInt rL)))),
     .assign .int [] (siteReg (s + 22) "_arg1") rPtgt]⟩
  have hrun1 : Prefix.run ev _ = some ev1 := prefixRun_eq rfl hstep1
  have hlsSt := lowerSite_store (cfg := cfg) (oracle := oracle) (t := t) (pc := pc)
    (state := s1) (id := s + 22) (st := cfg.storage) (r := cfg.loc) (off := j)
    (v := (Route.exclScan x j : Int))
    (by simp [s1, BlockState.setReg, siteReg])
    (by simp [s1, BlockState.setReg])
  rw [cfg.locGlobal] at hlsSt
  change lowerSite (cfg.laneArgs oracle t) pc s1 (mkStoreSite (s + 22) cfg.storage) =
    some (pc, [.emit (storeSiteGroup (s + 22) (cfg.locAddr j) (Route.exclScan x j : Int))]) at hlsSt
  have hiter1 : IterRegs cfg t i s1 := by
    apply iterRegs_setReg_of_ne
    · apply iterRegs_setReg_of_ne hiter
      · exact siteReg_ne_outSplits _ _
      · exact siteReg_ne_procNext _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
      · exact siteReg_ne_proc _ _ _ _
    · exact siteReg_ne_outSplits _ _
    · exact siteReg_ne_procNext _ _ _ _
    · exact siteReg_ne_proc _ _ _ _
    · exact siteReg_ne_proc _ _ _ _
    · exact siteReg_ne_proc _ _ _ _
    · exact siteReg_ne_proc _ _ _ _
    · exact siteReg_ne_proc _ _ _ _
    · exact siteReg_ne_proc _ _ _ _
    · exact siteReg_ne_proc _ _ _ _
    · exact siteReg_ne_proc _ _ _ _
  let rest : Cursor :=
    { pc with work := ([] ++ [.code []]) ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
  refine ⟨⟨ev1, some (storeSiteGroup (s + 22) (cfg.locAddr j) (Route.exclScan x j : Int), rest)⟩, rest, ?_, rfl, ?_⟩
  · simp [visitWork, visitNodes, visitNode, p3StoreNodes, hrun1, ev1, hlsSt, visitSite, Option.bind_some, rest]
  · intro vs
    rw [cursor_resume_readLane_none rfl]
    refine ⟨?_, hws, hinv, hrl, ?_, hwstep, hret, ⟨hi, hiter1.1⟩⟩
    · dsimp only [rest, stripEmptyCodes, phaseWork, ScanConfig.bodyNodes, ScanConfig.layout]; cases hcfg : cfg.hasInputOff <;> simp [scanSpecLoopBody, isEmptyCode, hcfg]
    · simp [rest, LanePhase.arrivals, hcta]

/-- Enter iteration `i` from `[.iterations (iterBindingsFrom cfg i) cfg.bodyNodes]` with `BaseRegs`.
Produces exact `firstCutOfIter cfg x t i`. -/
private theorem visitWork_enterIter {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {t i : Nat} (ht : t < cfg.threadCount)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    {ev : Prefix} {pc : Cursor}
    (hws : pc.wholeSimt = Bool.true) (hinv : pc.invalid = Bool.false)
    (hrl : pc.readLanes = []) (hcta : pc.ctaPhase = 2 * i)
    (hwstep : pc.warpStep = warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) i)
    (hret : pc.returned = none)
    (hbase : BaseRegs cfg t ev.state) :
    ∃ cut : CutResult,
      visitWork (cfg.laneArgs oracle t)
        [.iterations (iterBindingsFrom cfg i) cfg.bodyNodes] ev pc = some cut ∧
      match firstCutOfIter cfg x t i with
      | .finish => cut.next = none
      | .emit grp nextPh loadSpec? =>
        ∃ rest : Cursor,
          cut.next = some (grp, rest) ∧
          match loadSpec? with
          | none => ∀ vs, LaneStateInv cfg x t nextPh (rest.resume grp vs) cut.evaluated.state
          | some (_, val) =>
            LaneStateInv cfg x t nextPh (rest.resume grp [some (.of .int val)]) cut.evaluated.state := by
  by_cases hi : i < cfg.numIters
  · let L := cfg.layout
    let s := L.siteBase
    let p1Ctrl := L.ctrl ++ "_0_2_0_3"
    let w := t / 32
    let l := t % 32
    let wtid := i * cfg.numWarps + w
    let tstart := wtid * 32
    let vl := min 32 (cfg.nsplits - tstart)
    have hbind := iterBindingsFrom_eq_cons cfg hi
    -- Bind `i`
    let sI := ev.state.setReg (L.proc ++ "i") .int [] (Tile.scalar (i : Int))
    let evI : Prefix := ⟨sI, ev.code ++ [.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i))]⟩
    have hrunI : Prefix.run ev [.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i))] = some evI :=
      prefixRun_eq rfl (by rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]; rfl)
    -- Header code: `warp_task_id`, `tile_start`, `valid_len`, `p1Ctrl_condition`
    let vlInt : Int := min 32 ((cfg.nsplits : Int) - (tstart : Int))
    let vlPosB : Bool := decide (vlInt > 0)
    let sHdr := ((((sI.setReg (L.proc ++ "warp_task_id") .int [] (Tile.scalar (wtid : Int))).setReg
        (L.proc ++ "tile_start") .int [] (Tile.scalar (tstart : Int))).setReg
        (L.proc ++ "valid_len") .int [] (Tile.scalar vlInt)).setReg
        (p1Ctrl ++ "_condition") .bool [] (Tile.scalar vlPosB))
    have hstepHdr : stepPrefixCode
        [.assign .int [] (L.proc ++ "warp_task_id")
           (.add .int .nil (.mul .int .nil (.ref .int [] (L.proc ++ "i")) (.castNatToInt (.constNat cfg.numWarps)))
             (.castNatToInt (.ref .nat [] (L.proc ++ "warp_id")))),
         .assign .int [] (L.proc ++ "tile_start")
           (.mul .int .nil (.ref .int [] (L.proc ++ "warp_task_id")) (.castNatToInt (.constNat 32))),
         .assign .int [] (L.proc ++ "valid_len")
           (minIntOp (.castNatToInt (.constNat 32))
             (.sub .int .nil (.ref .int [] (L.procNext ++ "nsplits")) (.ref .int [] (L.proc ++ "tile_start")))),
         .assign .bool [] (p1Ctrl ++ "_condition")
           (.gt .int .nil (.ref .int [] (L.proc ++ "valid_len")) (.constInt 0))] sI = some sHdr := by
      rw [stepPrefixCode_assign (v := Tile.scalar (wtid : Int)) (by
        have hwt : (i : Int) * (cfg.numWarps : Int) + (t : Int) / 32 = (wtid : Int) := by omega
        simp [evalOp, sI, L, w, BlockState.setReg, proc_ne_of_ne cfg (by decide : "warp_id" ≠ "i"),
          hbase.2.2.2.1, Tile.bop, NumericDType.mul, NumericDType.add, -Tile.scalar_eta, Tile.scalar, hwt])]
      rw [stepPrefixCode_assign (v := Tile.scalar (tstart : Int)) (by
        have hts : (wtid : Int) * 32 = (tstart : Int) := by omega
        simp [evalOp, BlockState.setReg, Tile.bop,
          NumericDType.mul, -Tile.scalar_eta, Tile.scalar, hts])]
      rw [stepPrefixCode_assign (v := Tile.scalar vlInt) (by
        have hns : ((sI.setReg (L.proc ++ "warp_task_id") .int [] (Tile.scalar (wtid : Int))).setReg
              (L.proc ++ "tile_start") .int [] (Tile.scalar (tstart : Int))).regs
              .int [] (L.procNext ++ "nsplits") = some (Tile.scalar (cfg.nsplits : Int)) := by
          simp [sI, L, BlockState.setReg, Ne.symm (proc_ne_procNext cfg _ _), hbase.2.1]
        have htsR : ((sI.setReg (L.proc ++ "warp_task_id") .int [] (Tile.scalar (wtid : Int))).setReg
              (L.proc ++ "tile_start") .int [] (Tile.scalar (tstart : Int))).regs
              .int [] (L.proc ++ "tile_start") = some (Tile.scalar (tstart : Int)) := by
          simp [BlockState.setReg]
        rw [evalOp_minIntOp (va := 32) (vb := (cfg.nsplits : Int) - (tstart : Int))
          (by simp [evalOp, -Tile.scalar_eta, Tile.scalar])
          (by simp only [evalOp, hns, htsR, opt_bind_some, opt_bind_some']; simp [Tile.bop, NumericDType.sub, -Tile.scalar_eta, Tile.scalar])])]
      rw [stepPrefixCode_assign (v := Tile.scalar vlPosB) (by
        have hgt : decide (0 < vlInt) = vlPosB := by simp [vlPosB]
        simp [evalOp, BlockState.setReg, Tile.bop,
          Tile.cop, ComparableDType.gt, -Tile.scalar_eta, Tile.scalar, hgt])]
      rfl
    let evHdr : Prefix := ⟨sHdr, evI.code ++
      [.assign .int [] (L.proc ++ "warp_task_id")
         (.add .int .nil (.mul .int .nil (.ref .int [] (L.proc ++ "i")) (.castNatToInt (.constNat cfg.numWarps)))
           (.castNatToInt (.ref .nat [] (L.proc ++ "warp_id")))),
       .assign .int [] (L.proc ++ "tile_start")
         (.mul .int .nil (.ref .int [] (L.proc ++ "warp_task_id")) (.castNatToInt (.constNat 32))),
       .assign .int [] (L.proc ++ "valid_len")
         (minIntOp (.castNatToInt (.constNat 32))
           (.sub .int .nil (.ref .int [] (L.procNext ++ "nsplits")) (.ref .int [] (L.proc ++ "tile_start")))),
       .assign .bool [] (p1Ctrl ++ "_condition")
         (.gt .int .nil (.ref .int [] (L.proc ++ "valid_len")) (.constInt 0))]⟩
    have hrunHdr : Prefix.run evI _ = some evHdr := prefixRun_eq rfl hstepHdr
    have hiterHdr : IterRegs cfg t i sHdr := by
      refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_⟩
      · simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_outSplits cfg _ (ctrl_startsWith2 cfg _ _)),
          Ne.symm (proc_ne_outSplits cfg _), hbase.1]
      · simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_procNext cfg _ (ctrl_startsWith2 cfg _ _) _),
          Ne.symm (proc_ne_procNext cfg _ _), hbase.2.1]
      · simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _),
          proc_ne_of_ne cfg (by decide : "lane_id" ≠ "valid_len"),
          proc_ne_of_ne cfg (by decide : "lane_id" ≠ "tile_start"),
          proc_ne_of_ne cfg (by decide : "lane_id" ≠ "warp_task_id"),
          proc_ne_of_ne cfg (by decide : "lane_id" ≠ "i"), hbase.2.2.1]
      · simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _),
          proc_ne_of_ne cfg (by decide : "warp_id" ≠ "valid_len"),
          proc_ne_of_ne cfg (by decide : "warp_id" ≠ "tile_start"),
          proc_ne_of_ne cfg (by decide : "warp_id" ≠ "warp_task_id"),
          proc_ne_of_ne cfg (by decide : "warp_id" ≠ "i"), hbase.2.2.2.1]
      · simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _),
          proc_ne_of_ne cfg (by decide : "total_tiles" ≠ "valid_len"),
          proc_ne_of_ne cfg (by decide : "total_tiles" ≠ "tile_start"),
          proc_ne_of_ne cfg (by decide : "total_tiles" ≠ "warp_task_id"),
          proc_ne_of_ne cfg (by decide : "total_tiles" ≠ "i"), hbase.2.2.2.2.1]
      · simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _),
          proc_ne_of_ne cfg (by decide : "iters" ≠ "valid_len"),
          proc_ne_of_ne cfg (by decide : "iters" ≠ "tile_start"),
          proc_ne_of_ne cfg (by decide : "iters" ≠ "warp_task_id"),
          proc_ne_of_ne cfg (by decide : "iters" ≠ "i"), hbase.2.2.2.2.2]
      · simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _),
          proc_ne_of_ne cfg (by decide : "i" ≠ "valid_len"),
          proc_ne_of_ne cfg (by decide : "i" ≠ "tile_start"),
          proc_ne_of_ne cfg (by decide : "i" ≠ "warp_task_id")]
      · have hwtE : (wtid : Int) = (i : Int) * (cfg.numWarps : Int) + (t / 32 : Int) := by omega
        simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _),
          proc_ne_of_ne cfg (by decide : "warp_task_id" ≠ "valid_len"),
          proc_ne_of_ne cfg (by decide : "warp_task_id" ≠ "tile_start"), hwtE]
      · have htsE : (tstart : Int) = ((i : Int) * (cfg.numWarps : Int) + (t / 32 : Int)) * 32 := by omega
        simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _),
          proc_ne_of_ne cfg (by decide : "tile_start" ≠ "valid_len"), htsE]
      · have htsE : (tstart : Int) = ((i : Int) * (cfg.numWarps : Int) + (t / 32 : Int)) * 32 := by omega
        simp [sHdr, sI, L, p1Ctrl, BlockState.setReg, Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith2 cfg _ _) _), vlInt, htsE]
    -- Split on `tstart < cfg.nsplits` (i.e. `valid_len > 0`)
    by_cases hts : tstart < cfg.nsplits
    · have hvlPos : 0 < vl := by omega
      have hvlEq : vlInt = (vl : Int) := by simp [vlInt, vl]; omega
      have hvlPosB : vlPosB = Bool.true := by simp [vlPosB, hvlEq]; omega
      -- Compute `p1Ctrl_0_0_condition := lane_id < valid_len`
      let lLtB : Bool := decide ((l : Int) < (vl : Int))
      let sC0 := sHdr.setReg (p1Ctrl ++ "_0_0_condition") .bool [] (Tile.scalar lLtB)
      have hstepC0 : stepPrefixCode
          [.assign .bool [] (p1Ctrl ++ "_0_0_condition")
             (.lt .int .nil (.castNatToInt (.ref .nat [] (L.proc ++ "lane_id"))) (.ref .int [] (L.proc ++ "valid_len")))]
          sHdr = some sC0 := by
        rw [stepPrefixCode_assign (v := Tile.scalar lLtB) (by
          have hlEq : (decide ((t : Int) % 32 < 32) &&
              decide ((t : Int) % 32 < (cfg.nsplits : Int) - ((i : Int) * (cfg.numWarps : Int) + (t : Int) / 32) * 32)) = lLtB := by
            simp only [lLtB, l, vl, tstart, wtid, w]
            by_cases h1 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32)
            · rw [decide_eq_true (by omega), decide_eq_true (by omega), decide_eq_true (by omega)]; rfl
            · rw [decide_eq_true (by omega), decide_eq_false (by omega), decide_eq_false (by omega)]; rfl
          simp [evalOp, L, hiterHdr.1.2.2.1, hiterHdr.2.2.2.2, Tile.bop,
            Tile.cop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, hlEq])]
        rfl
      let evC0 : Prefix := ⟨sC0, evHdr.code ++
        [.assign .bool [] (p1Ctrl ++ "_0_0_condition")
           (.lt .int .nil (.castNatToInt (.ref .nat [] (L.proc ++ "lane_id"))) (.ref .int [] (L.proc ++ "valid_len")))]⟩
      have hrunC0 : Prefix.run evHdr _ = some evC0 := prefixRun_eq rfl hstepC0
      have hiterC0 : IterRegs cfg t i sC0 := by
        apply iterRegs_setReg_of_ne hiterHdr
        · exact ctrl_ne_outSplits _ _ (ctrl_startsWith2 cfg _ _)
        · exact ctrl_ne_procNext _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      by_cases hlvl : l < vl
      · have hlLtB : lLtB = Bool.true := by simp [lLtB]; omega
        let sLd := sC0.setReg (siteReg (s + 4) "_arg0") .ptr [] (Tile.scalar (cfg.outs, tstart + l))
        have hstepLd : stepPrefixCode
            [.assign .ptr [] (siteReg (s + 4) "_arg0")
               (.ptrAdd .nil (.ptrAdd .nil (.ref .ptr [] "out_splits") (.castIntToNat (.ref .int [] (L.proc ++ "tile_start"))))
                 (.ref .nat [] (L.proc ++ "lane_id")))] sC0 = some sLd := by
          rw [stepPrefixCode_assign (v := Tile.scalar (cfg.outs, tstart + l)) (by
            have htsNat : (((i : Int) * (cfg.numWarps : Int) + (t / 32 : Int)) * 32).toNat = tstart := by omega
            simp [evalOp, L, hiterC0.1.1, hiterC0.2.2.2.1, hiterC0.1.2.2.1,
              Tile.bop, tile_ptrAdd_raw, htsNat, l, -Tile.scalar_eta, Tile.scalar])]
          rfl
        let evLd : Prefix := ⟨sLd, evC0.code ++
          [.assign .ptr [] (siteReg (s + 4) "_arg0")
             (.ptrAdd .nil (.ptrAdd .nil (.ref .ptr [] "out_splits") (.castIntToNat (.ref .int [] (L.proc ++ "tile_start"))))
               (.ref .nat [] (L.proc ++ "lane_id")))]⟩
        have hrunLd : Prefix.run evC0 _ = some evLd := prefixRun_eq rfl hstepLd
        have hlsLd := lowerSite_load (cfg := cfg) (oracle := oracle) (t := t) (pc := pc)
          (state := sLd) (id := s + 4) (st := cfg.storage) (r := cfg.outs) (off := tstart + l)
          (by simp [sLd, BlockState.setReg])
        rw [cfg.outsGlobal] at hlsLd
        change lowerSite (cfg.laneArgs oracle t) pc sLd (mkLoadSite (s + 4) cfg.storage) =
          some (pc, [.emit (loadSiteGroup (s + 4) (cfg.outsAddr (tstart + l)))]) at hlsLd
        have hiterLd : IterRegs cfg t i sLd := by
          apply iterRegs_setReg_of_ne hiterC0
          · exact siteReg_ne_outSplits _ _
          · exact siteReg_ne_procNext _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
        let rest : Cursor :=
          { pc with work :=
            (((([] ++ [.code [.code [.assign .int [] (L.proc ++ "val") (.ref .int [] (siteReg (s + 4) "_result"))]]]) ++
              [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).getD 1 (.code []) |> fun _ =>
                match cfg.bodyNodes with
                | _ :: .branch _ y _ :: _ => y.drop 2
                | _ => [])]) ++
              [.code (cfg.bodyNodes.drop 2)]) ++
              [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) ++ [] }
        refine ⟨⟨evLd, some (loadSiteGroup (s + 4) (cfg.outsAddr (tstart + l)), rest)⟩, ?_, ?_⟩
        · rw [hbind]
          change (visitIterations (visitNodes (cfg.laneArgs oracle t) cfg.bodyNodes) cfg.bodyNodes
            (.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i)) :: iterBindingsFrom cfg (i + 1)) ev pc).bind _ = _
          have hcondH : evHdr.state.regs .bool [] (p1Ctrl ++ "_condition") = some (Tile.scalar Bool.true) := by
            simp [evHdr, sHdr, BlockState.setReg, hvlPosB]
          have hcondC0 : evC0.state.regs .bool [] (p1Ctrl ++ "_0_0_condition") = some (Tile.scalar Bool.true) := by
            simp [evC0, sC0, BlockState.setReg, hlLtB]
          have hrunI' : Prefix.run ev [.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i))] = some evI := hrunI
          simp only [visitIterations, hrunI', opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
          have hbodyEq : cfg.bodyNodes = scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage := rfl
          conv_lhs => arg 1; arg 1; rw [hbodyEq]
          dsimp only [p1Ctrl, s] at hrunHdr hcondH hrunC0 hcondC0 hrunLd hlsLd
          simp [scanSpecLoopBody, ctrl_0_2_0_3, visitNodes, visitNode,
            hrunHdr, hcondH, hrunC0, hcondC0, hrunLd, evLd, hlsLd, visitSite, rest]
          dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop]
          simp [ctrl_0_2_0_3, s, L]
        · have h1 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) := hlvl
          simp only [firstCutOfIter, hi, ↓reduceDIte, h1, ↓reduceIte]
          refine ⟨rest, rfl, ?_⟩
          have hrlR : rest.readLanes = [] := hrl
          rw [cursor_resume_loadSiteGroup hrlR]
          refine ⟨?_, hws, hinv, rfl, hcta, hwstep, rfl, ⟨hi, hlvl, hiterLd⟩⟩
          · simp [rest, stripEmptyCodes, isEmptyCode, phaseWork, ScanConfig.bodyNodes, scanSpecLoopBody, L, s, p1Ctrl]
      · -- `0 < vl` and `vl ≤ l`: takes else branch `val := 0`, runs `p1AfterLd` via `visitWork_p1AfterLd`,
        -- since `l ≥ vl`, `l ≠ vl - 1`, so cuts at `syncArrGroup cfg` -> `.beforeB1Wait i`!
        have hlLtB : lLtB = Bool.false := by simp [lLtB]; omega
        let sZ := sC0.setReg (L.proc ++ "val") .int [] (Tile.scalar (0 : Int))
        have hstepZ : stepPrefixCode [.assign .int [] (L.proc ++ "val") cast0Int32Op] sC0 = some sZ := by
          rw [stepPrefixCode_assign (evalOp_cast0Int32Op sC0)]; rfl
        let evZ : Prefix := ⟨sZ, evC0.code ++ [.assign .int [] (L.proc ++ "val") cast0Int32Op]⟩
        have hrunZ : Prefix.run evC0 _ = some evZ := prefixRun_eq rfl hstepZ
        have hiterZ : IterRegs cfg t i sZ := by
          apply iterRegs_setReg_of_ne hiterC0
          · exact proc_ne_outSplits _ _
          · exact proc_ne_procNext _ _ _
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
        have hvalZ : sZ.regs .int [] (L.proc ++ "val") =
            some (Tile.scalar (phase1InitVec cfg.nsplits x tstart ⟨l, Nat.mod_lt t (by decide)⟩)) := by
          have hge : ¬ (l < cfg.nsplits - tstart) := by omega
          simp [sZ, BlockState.setReg, phase1InitVec, hge]
        have hnotLast : l ≠ vl - 1 := by omega
        obtain ⟨cut, rest, hvw, hpost⟩ := visitWork_p1AfterLd (cfg := cfg) (x := x) (oracle := oracle)
          (ev := evZ) ht hi hfit horacle hws hinv hrl hcta hwstep hret hiterZ hvlPos hvalZ
        rw [if_neg hnotLast] at hpost
        have hcondH : evHdr.state.regs .bool [] (p1Ctrl ++ "_condition") = some (Tile.scalar Bool.true) := by
          simp [evHdr, sHdr, BlockState.setReg, hvlPosB]
        have hcondC0 : evC0.state.regs .bool [] (p1Ctrl ++ "_0_0_condition") = some (Tile.scalar Bool.false) := by
          simp [evC0, sC0, BlockState.setReg, hlLtB]
        have hnotL : ¬ (t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32)) := hlvl
        have hbodyEq : cfg.bodyNodes = scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage := rfl
        have hvw' := hvw
        simp only [visitWork, List.append_nil] at hvw'
        rcases Option.bind_eq_some_iff.mp hvw' with ⟨a1, h1, hvw'⟩
        cases a1 with
        | cut p evt k =>
          simp only [pure, Option.pure_def, Option.some.injEq] at hvw'
          let k' : Cursor := { k with work := ((k.work ++ [.code (cfg.bodyNodes.drop 2)]) ++
            [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) ++ [] }
          refine ⟨⟨p, some (evt, k')⟩, ?_, ?_⟩
          · rw [hbind]
            change (visitIterations (visitNodes (cfg.laneArgs oracle t) cfg.bodyNodes) cfg.bodyNodes
              (.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i)) :: iterBindingsFrom cfg (i + 1)) ev pc).bind _ = _
            have hrunI' : Prefix.run ev [.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i))] = some evI := hrunI
            simp only [visitIterations, hrunI', opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            conv_lhs => arg 1; arg 1; rw [hbodyEq]
            dsimp only [p1Ctrl, s] at hrunHdr hcondH hrunC0 hcondC0 hrunZ
            dsimp only [scanSpecLoopBody]
            simp only [ctrl_0_2_0_3]
            rw [visitNodes, visitNode]; simp only [hrunHdr, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcondH, tile_scalar_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hrunC0, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcondC0, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hrunZ, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            have h1'' : visitNodes (cfg.laneArgs oracle t) _ evZ pc = some (Advance.cut p evt k) := h1
            rw [h1'']
            simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind', pure, Option.pure_def, k']
            rfl
          · simp only [firstCutOfIter, hi, ↓reduceDIte, hnotL, ↓reduceIte]
            rw [← hvw'] at hpost
            rcases hpost with ⟨hnext, hinvP⟩
            simp only [Option.some.injEq, Prod.mk.injEq] at hnext
            rcases hnext with ⟨rfl, rfl⟩
            have hst : stripEmptyCodes k'.work =
                stripEmptyCodes (k.work ++ [.code (cfg.bodyNodes.drop 2), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) := by
              simp [k', stripEmptyCodes_append, stripEmptyCodes_nil]
            exact ⟨k', rfl, fun vs => laneStateInv_of_strip (hinvP vs) hst rfl⟩
        | more p1 k1 =>
          simp only [visitWork] at hvw'
          rcases Option.bind_eq_some_iff.mp hvw' with ⟨a2, h2, hvw'⟩
          cases a2 with
          | cut p evt k =>
            simp only [pure, Option.pure_def, Option.some.injEq] at hvw'
            let k' : Cursor := { k with work := (k.work ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) ++ [] }
            refine ⟨⟨p, some (evt, k')⟩, ?_, ?_⟩
            · rw [hbind]
              change (visitIterations (visitNodes (cfg.laneArgs oracle t) cfg.bodyNodes) cfg.bodyNodes
                (.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i)) :: iterBindingsFrom cfg (i + 1)) ev pc).bind _ = _
              have hrunI' : Prefix.run ev [.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i))] = some evI := hrunI
              simp only [visitIterations, hrunI', opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              conv_lhs => arg 1; arg 1; rw [hbodyEq]
              dsimp only [p1Ctrl, s] at hrunHdr hcondH hrunC0 hcondC0 hrunZ
              dsimp only [scanSpecLoopBody]
              simp only [ctrl_0_2_0_3]
              rw [visitNodes, visitNode]; simp only [hrunHdr, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hcondH, tile_scalar_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hrunC0, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hcondC0, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hrunZ, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              have h1'' : visitNodes (cfg.laneArgs oracle t) _ evZ pc = some (Advance.more p1 k1) := h1
              rw [h1'']; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              have h2'' : visitNodes (cfg.laneArgs oracle t) (cfg.bodyNodes.drop 2) p1 k1 = some (Advance.cut p evt k) := h2
              dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop] at h2''
              rw [h2'']
              simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind', pure, Option.pure_def, k']
            · simp only [firstCutOfIter, hi, ↓reduceDIte, hnotL, ↓reduceIte]
              rw [← hvw'] at hpost
              rcases hpost with ⟨hnext, hinvP⟩
              simp only [Option.some.injEq, Prod.mk.injEq] at hnext
              rcases hnext with ⟨rfl, rfl⟩
              have hst : stripEmptyCodes k'.work =
                  stripEmptyCodes (k.work ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) := by
                simp [k', stripEmptyCodes_append, stripEmptyCodes_nil]
              exact ⟨k', rfl, fun vs => laneStateInv_of_strip (hinvP vs) hst rfl⟩
          | more p2 k2 =>
            refine ⟨cut, ?_, ?_⟩
            · rw [hbind]
              change (visitIterations (visitNodes (cfg.laneArgs oracle t) cfg.bodyNodes) cfg.bodyNodes
                (.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i)) :: iterBindingsFrom cfg (i + 1)) ev pc).bind _ = _
              have hrunI' : Prefix.run ev [.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i))] = some evI := hrunI
              simp only [visitIterations, hrunI', opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              conv_lhs => arg 1; arg 1; rw [hbodyEq]
              dsimp only [p1Ctrl, s] at hrunHdr hcondH hrunC0 hcondC0 hrunZ
              dsimp only [scanSpecLoopBody]
              simp only [ctrl_0_2_0_3]
              rw [visitNodes, visitNode]; simp only [hrunHdr, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hcondH, tile_scalar_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hrunC0, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hcondC0, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hrunZ, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              have h1'' : visitNodes (cfg.laneArgs oracle t) _ evZ pc = some (Advance.more p1 k1) := h1
              rw [h1'']; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              have h2'' : visitNodes (cfg.laneArgs oracle t) (cfg.bodyNodes.drop 2) p1 k1 = some (Advance.more p2 k2) := h2
              dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop] at h2''
              rw [h2'']
              simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              simpa only [visitWork, List.append_nil] using hvw'
            · simp only [firstCutOfIter, hi, ↓reduceDIte, hnotL, ↓reduceIte]
              exact ⟨rest, hpost.1, hpost.2⟩
    · -- `cfg.nsplits ≤ tstart`: `valid_len ≤ 0`, `vl = 0`, skips `p1Branch`, cuts at `mkSyncSite (s + 11)`!
      have hvl0 : vl = 0 := by omega
      have hvlPosB : vlPosB = Bool.false := by simp [vlPosB, vlInt]; omega
      have hnotL : ¬ (l < vl) := by omega
      have hp1Zero : phase1Stages cfg.nsplits cfg.numWarps w i = 0 := by
        unfold phase1Stages; rw [if_neg hts]
      have hwstep' : pc.warpStep = warpStepBeforeIter cfg.nsplits cfg.numWarps w i +
          phase1Stages cfg.nsplits cfg.numWarps w i := by rw [hp1Zero, Nat.add_zero]; exact hwstep
      have hptgtVac : l < vl → sHdr.regs .int [] (L.proc ++ "prefix_target") =
          some (Tile.scalar (∑ j ∈ Finset.range l, (x (tstart + j) : Int))) := fun h => absurd h hnotL
      obtain ⟨cut, rest, hvw, hnext, hinvB⟩ := visitWork_b1Sync (cfg := cfg) (x := x) (oracle := oracle)
        (ev := evHdr) ht hi hws hinv hrl hcta hwstep' hret hiterHdr hptgtVac
      have hcondH : evHdr.state.regs .bool [] (p1Ctrl ++ "_condition") = some (Tile.scalar Bool.false) := by
        simp [evHdr, sHdr, BlockState.setReg, hvlPosB]
      have hnotL' : ¬ (t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32)) := hnotL
      have hbodyEq : cfg.bodyNodes = scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage := rfl
      have hvw' := hvw
      simp only [visitWork, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind', List.append_nil] at hvw'
      cases h2 : visitNodes (cfg.laneArgs oracle t) (cfg.bodyNodes.drop 2) evHdr pc with
      | none => simp [h2] at hvw'
      | some a2 =>
        simp only [h2, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind'] at hvw'
        cases a2 with
        | cut p evt k =>
          simp only [pure, Option.pure_def, Option.some.injEq] at hvw'
          let k' : Cursor := { k with work := (k.work ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) ++ [] }
          refine ⟨⟨p, some (evt, k')⟩, ?_, ?_⟩
          · rw [hbind]
            change (visitIterations (visitNodes (cfg.laneArgs oracle t) cfg.bodyNodes) cfg.bodyNodes
              (.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i)) :: iterBindingsFrom cfg (i + 1)) ev pc).bind _ = _
            have hrunI' : Prefix.run ev [.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i))] = some evI := hrunI
            simp only [visitIterations, hrunI', opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            conv_lhs => arg 1; arg 1; rw [hbodyEq]
            dsimp only [p1Ctrl, s] at hrunHdr hcondH
            dsimp only [scanSpecLoopBody]
            simp only [ctrl_0_2_0_3]
            rw [visitNodes, visitNode]; simp only [hrunHdr, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcondH, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            have h2'' : visitNodes (cfg.laneArgs oracle t) (cfg.bodyNodes.drop 2) evHdr pc = some (Advance.cut p evt k) := h2
            dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop] at h2''
            rw [h2'']
            simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind', pure, Option.pure_def, k']
          · simp only [firstCutOfIter, hi, ↓reduceDIte, hnotL', ↓reduceIte]
            rw [← hvw'] at hnext hinvB
            simp only [Option.some.injEq, Prod.mk.injEq] at hnext
            rcases hnext with ⟨rfl, rfl⟩
            have hst : stripEmptyCodes k'.work =
                stripEmptyCodes (k.work ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) := by
              simp [k', stripEmptyCodes_append, stripEmptyCodes_nil]
            exact ⟨k', rfl, fun vs => laneStateInv_of_strip (hinvB vs) hst rfl⟩
        | more p2 k2 =>
          refine ⟨cut, ?_, ?_⟩
          · rw [hbind]
            change (visitIterations (visitNodes (cfg.laneArgs oracle t) cfg.bodyNodes) cfg.bodyNodes
              (.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i)) :: iterBindingsFrom cfg (i + 1)) ev pc).bind _ = _
            have hrunI' : Prefix.run ev [.assign .int [] (L.proc ++ "i") (.constInt (Int.ofNat i))] = some evI := hrunI
            simp only [visitIterations, hrunI', opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            conv_lhs => arg 1; arg 1; rw [hbodyEq]
            dsimp only [p1Ctrl, s] at hrunHdr hcondH
            dsimp only [scanSpecLoopBody]
            simp only [ctrl_0_2_0_3]
            rw [visitNodes, visitNode]; simp only [hrunHdr, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcondH, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            have h2'' : visitNodes (cfg.laneArgs oracle t) (cfg.bodyNodes.drop 2) evHdr pc = some (Advance.more p2 k2) := h2
            dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop] at h2''
            rw [h2'']
            simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            simpa only [visitWork, List.append_nil] using hvw'
          · simp only [firstCutOfIter, hi, ↓reduceDIte, hnotL', ↓reduceIte]
            exact ⟨rest, hnext, hinvB⟩
  · -- `cfg.numIters ≤ i`: loop finishes!
    have hge : cfg.numIters ≤ i := Nat.le_of_not_lt hi
    have hnil := iterBindingsFrom_ge cfg hge
    refine ⟨⟨ev, none⟩, ?_, ?_⟩
    · simp [visitWork, hnil, visitIterations]
    · simp [firstCutOfIter, hi]

set_option maxHeartbeats 800000 in
/-- Complete deterministic per-lane execution theorem for the compiled V1 flat scan (`all_to_all_v_2d_kernel`).
At EVERY checkpoint `ph : LanePhase` satisfying `LaneStateInv cfg x t ph pc s`, `Cursor.prepare` succeeds,
produces pure register code (`stmtsNoMem = true`), and emits the exact `nextCut cfg x t ph` event (load, store,
barrier arrival/wait, or `.finish`), preserving `LaneStateInv` across `Cursor.resume`. -/
theorem lane_prepare_cut {cfg : ScanConfig} {x : Nat → Nat} {oracle : WarpPremiseOracle}
    {t : Nat} (ht : t < cfg.threadCount)
    (hfit : Route.exclScan x cfg.nsplits < 2 ^ 31)
    (horacle : ScanOraclePremiseI32 cfg.hasInputOff cfg.nsplits cfg.numWarps x oracle)
    {ph : LanePhase} {pc : Cursor} {s : BlockState}
    (hinv : LaneStateInv cfg x t ph pc s) :
    ∃ cut : CutResult,
      pc.prepare (cfg.laneArgs oracle t) s = some cut ∧
      stmtsNoMem cut.evaluated.code = Bool.true ∧
      match nextCut cfg x t ph with
      | .finish => cut.next = none
      | .emit grp nextPh loadSpec? =>
        ∃ rest : Cursor,
          cut.next = some (grp, rest) ∧
          match loadSpec? with
          | none => ∀ vs, LaneStateInv cfg x t nextPh (rest.resume grp vs) cut.evaluated.state
          | some (_, val) =>
            LaneStateInv cfg x t nextPh (rest.resume grp [some (.of .int val)]) cut.evaluated.state := by
  have hguard : (((cfg.laneArgs oracle t).agent.cta?.isSome &&
      (cfg.laneArgs oracle t).agent.rankOf < (cfg.laneArgs oracle t).numRanks) &&
      (!pc.wholeSimt || decide (t < (cfg.laneArgs oracle t).threadCount))) = Bool.true := by
    simp [ScanConfig.laneArgs, Agent.cta?, Agent.rankOf, cfg.rankLt, ht]
  have hworkNoMem : worksNoMem pc.work = Bool.true := by
    have hstrip : ∀ ws, worksNoMem (stripEmptyCodes ws) = worksNoMem ws := by
      intro ws
      induction ws with
      | nil => rfl
      | cons w rest ih =>
        cases w with
        | code b =>
          cases b with
          | nil =>
            change worksNoMem (stripEmptyCodes rest) = (workNoMem (.code []) && worksNoMem rest)
            rw [ih]; rfl
          | cons n ns =>
            change (workNoMem (.code (n :: ns)) && worksNoMem (stripEmptyCodes rest)) =
              (workNoMem (.code (n :: ns)) && worksNoMem rest)
            rw [ih]
        | iterations bs bd =>
          change (workNoMem (.iterations bs bd) && worksNoMem (stripEmptyCodes rest)) =
            (workNoMem (.iterations bs bd) && worksNoMem rest)
          rw [ih]
        | emit g =>
          change (workNoMem (.emit g) && worksNoMem (stripEmptyCodes rest)) =
            (workNoMem (.emit g) && worksNoMem rest)
          rw [ih]
        | finishWait sid =>
          change (workNoMem (.finishWait sid) && worksNoMem (stripEmptyCodes rest)) =
            (workNoMem (.finishWait sid) && worksNoMem rest)
          rw [ih]
    rw [← hstrip, hinv.work]
    have hbodyNM : nodesNoMem cfg.bodyNodes = Bool.true := by
      dsimp only [ScanConfig.bodyNodes]
      cases cfg.hasInputOff <;> rfl
    have hiterNM : ∀ k, stmtsNoMem (iterBindingsFrom cfg k) = Bool.true := by
      intro k
      unfold iterBindingsFrom
      induction ((List.range cfg.numIters).drop k) with
      | nil => rfl
      | cons a rest ih =>
        have hst : stmtNoMem (.assign .int [] (cfg.layout.proc ++ "i") (.constInt (a : Int))) = Bool.true := rfl
        simpa [stmtsNoMem, hst] using ih
    have hdropNM : ∀ k, nodesNoMem (cfg.bodyNodes.drop k) = Bool.true := by
      intro k
      have hsub : ∀ (xs : List Node) (n : Nat), nodesNoMem xs = Bool.true → nodesNoMem (xs.drop n) = Bool.true := by
        intro xs; induction xs with
        | nil => intro _ _; simp [nodesNoMem]
        | cons x xs ih =>
          intro n hx
          cases n with
          | zero => exact hx
          | succ n =>
            simp only [nodesNoMem, Bool.and_eq_true] at hx
            exact ih n hx.2
      exact hsub cfg.bodyNodes k hbodyNM
    cases ph with
    | beforePrelude =>
      simp only [phaseWork, worksNoMem, workNoMem, Bool.and_true]
      exact scanSpecNodes_noMem cfg.hasInputOff cfg.loc cfg.psum cfg.align cfg.numWarps cfg.storage
    | afterP1Load i =>
      simp only [phaseWork, worksNoMem, workNoMem, hdropNM, hiterNM, hbodyNM, Bool.and_true]
      dsimp only [ScanConfig.layout]; cases cfg.hasInputOff <;> rfl
    | afterP1Store i | beforeB1Wait i | afterB1Wait i | afterP2Store i | beforeB2Wait i | afterB2Wait i =>
      simp [phaseWork, worksNoMem, workNoMem, hdropNM, hiterNM, hbodyNM]
    | afterP2Load i =>
      simp only [phaseWork, worksNoMem, workNoMem, hdropNM, hiterNM, hbodyNM, Bool.and_true]
      dsimp only [ScanConfig.layout]; cases cfg.hasInputOff <;> rfl
    | afterP2Carry i | afterP3Carry i =>
      simp only [phaseWork, worksNoMem, workNoMem, hdropNM, hiterNM, hbodyNM, Bool.and_true]
      dsimp only [ScanConfig.layout]; cases cfg.hasInputOff <;> rfl
    | afterP3Store i =>
      simp [phaseWork, worksNoMem, workNoMem, hiterNM, hbodyNM]
  have hstrip_phase : stripEmptyCodes (phaseWork cfg ph) = phaseWork cfg ph := by
    cases ph <;>
    · dsimp only [phaseWork, stripEmptyCodes, isEmptyCode, ScanConfig.compiledNodes,
        ScanConfig.bodyNodes, ScanConfig.layout, scanSpecNodes, scanSpecPrelude, scanSpecLoopBody]
      cases cfg.hasInputOff <;> rfl
  have hinv_transport : ∀ {nextPh : LanePhase} {k1 k2 : Cursor} {grp : SiteGroup} {vs : List (Option MemCell)} {st : BlockState},
      stripEmptyCodes k1.work = stripEmptyCodes k2.work →
      { k1 with work := [] } = { k2 with work := [] } →
      LaneStateInv cfg x t nextPh (k2.resume grp vs) st →
      LaneStateInv cfg x t nextPh (k1.resume grp vs) st := by
    intro nextPh k1 k2 grp vs st hw hk h2
    rcases k1 with ⟨w1, rr1, cp1, gp1, tp1, wa1, rl1, ret1, inv1, ws1, wst1, gpo1, dc1⟩
    rcases k2 with ⟨w2, rr2, cp2, gp2, tp2, wa2, rl2, ret2, inv2, ws2, wst2, gpo2, dc2⟩
    simp only [Cursor.mk.injEq, true_and] at hk
    rcases hk with ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
    let c1 : Cursor := Cursor.mk w1 rr1 cp1 gp1 tp1 wa1 rl1 ret1 inv1 ws1 wst1 gpo1 dc1
    let c2 : Cursor := Cursor.mk w2 rr1 cp1 gp1 tp1 wa1 rl1 ret1 inv1 ws1 wst1 gpo1 dc1
    have hresEq : stripEmptyCodes (c1.resume grp vs).work = stripEmptyCodes (c2.resume grp vs).work ∧
        { c1.resume grp vs with work := [] } = { c2.resume grp vs with work := [] } := by
      unfold Cursor.resume
      cases grp.readLane with
      | none => exact ⟨hw, rfl⟩
      | some _ =>
        cases vs with
        | nil => exact ⟨hw, rfl⟩
        | cons v rest =>
          cases v with
          | none => exact ⟨hw, rfl⟩
          | some cell =>
            cases rest with
            | nil => dsimp only; split <;> (try split) <;> exact ⟨hw, rfl⟩
            | cons _ _ => exact ⟨hw, rfl⟩
    exact {
      work := hresEq.1.trans h2.work
      wholeSimt := (congrArg Cursor.wholeSimt hresEq.2).trans h2.wholeSimt
      notInvalid := (congrArg Cursor.invalid hresEq.2).trans h2.notInvalid
      readLanes := (congrArg Cursor.readLanes hresEq.2).trans h2.readLanes
      ctaPhase := (congrArg Cursor.ctaPhase hresEq.2).trans h2.ctaPhase
      warpStep := (congrArg Cursor.warpStep hresEq.2).trans h2.warpStep
      returned := (congrArg Cursor.returned hresEq.2).trans h2.returned
      regs := h2.regs
    }
  have hprep_of_vw : ∀ (entered : BlockState) (cut : CutResult),
      pc.enter s = some entered →
      visitWork (cfg.laneArgs oracle t) (phaseWork cfg ph) ⟨entered, []⟩
        { pc with work := [], returned := none } = some cut →
      (match nextCut cfg x t ph with
       | .finish => cut.next = none
       | .emit grp nextPh loadSpec? =>
         ∃ rest, cut.next = some (grp, rest) ∧
           match loadSpec? with
           | none => ∀ vs, LaneStateInv cfg x t nextPh (rest.resume grp vs) cut.evaluated.state
           | some (_, val) =>
             LaneStateInv cfg x t nextPh (rest.resume grp [some (.of .int val)]) cut.evaluated.state) →
      ∃ cut', pc.prepare (cfg.laneArgs oracle t) s = some cut' ∧
        stmtsNoMem cut'.evaluated.code = Bool.true ∧
        match nextCut cfg x t ph with
        | .finish => cut'.next = none
        | .emit grp nextPh loadSpec? =>
          ∃ rest, cut'.next = some (grp, rest) ∧
            match loadSpec? with
            | none => ∀ vs, LaneStateInv cfg x t nextPh (rest.resume grp vs) cut'.evaluated.state
            | some (_, val) =>
              LaneStateInv cfg x t nextPh (rest.resume grp [some (.of .int val)]) cut'.evaluated.state := by
    intro entered cut hent hvw hpost
    have hstripEq : stripEmptyCodes pc.work = stripEmptyCodes (phaseWork cfg ph) :=
      hinv.work.trans hstrip_phase.symm
    have htr := visitWork_of_strip (args := cfg.laneArgs oracle t) (ev := ⟨entered, []⟩)
      (pc := { pc with work := [], returned := none }) hstripEq
    have hprepEq : ∀ c, visitWork (cfg.laneArgs oracle t) pc.work ⟨entered, []⟩
        { pc with work := [], returned := none } = some c →
        pc.prepare (cfg.laneArgs oracle t) s = some c := by
      intro c hc
      simpa [Cursor.prepare, ScanConfig.laneArgs, Agent.cta?, Agent.rankOf, cfg.rankLt, ht, hent] using hc
    cases hnc : nextCut cfg x t ph with
    | finish =>
      simp only [hnc] at hpost ⊢
      cases cut with | mk evc nxt =>
      simp only at hpost; subst hpost
      have hvw1 := htr.1 evc hvw
      have hprep1 := hprepEq _ hvw1
      exact ⟨⟨evc, none⟩, hprep1, (prepare_noMem hworkNoMem hprep1).1, rfl⟩
    | emit grp nextPh loadSpec? =>
      simp only [hnc] at hpost ⊢
      obtain ⟨rest, hnext, hrestInv⟩ := hpost
      cases cut with | mk evc nxt =>
      simp only at hnext; subst hnext
      obtain ⟨k1, hvw1, hw1, hk1⟩ := htr.2 evc grp rest hvw
      have hprep1 := hprepEq _ hvw1
      refine ⟨⟨evc, some (grp, k1)⟩, hprep1, (prepare_noMem hworkNoMem hprep1).1, ⟨k1, rfl, ?_⟩⟩
      cases loadSpec? with
      | none => intro vs; exact hinv_transport hw1 hk1 (hrestInv vs)
      | some p => exact hinv_transport hw1 hk1 hrestInv
  -- Dispatch on all 12 `LanePhase` cases!
  cases ph with
  | beforePrelude =>
    have hent := cursor_enter_none (s := s) hinv.notInvalid hinv.returned
    let L := cfg.layout
    let s0 := L.siteBase
    have hinit : LaneInitRegs cfg s := hinv.regs
    have hlaneId := horacle.laneId t ht
    -- Execute 8-node prelude + `align <= 1` branch + `total_tiles`/`iters`/loop bounds
    have hs0 := lowerSite_simtParam (cfg := cfg) (oracle := oracle) ht hinv.wholeSimt
      (state := s) (id := s0) (width := Bool.false) (st := cfg.storage)
    let pc0 : Cursor := { pc with work := [], returned := none }
    have hws0 : pc0.wholeSimt = Bool.true := hinv.wholeSimt
    have hinv0 : pc0.invalid = Bool.false := hinv.notInvalid
    have hrl0 : pc0.readLanes = [] := hinv.readLanes
    have hcta0 : pc0.ctaPhase = 0 := hinv.ctaPhase
    have hwstep0 : pc0.warpStep = 0 := hinv.warpStep
    let st1 := (s.setReg (siteReg s0 "_result") .nat [] (Tile.scalar t)).setReg
        (L.proc ++ "lane") .nat [] (Tile.scalar t)
    let st2 := (((((st1.setReg (siteReg (s0 + 1) "_result") .nat [] (Tile.scalar cfg.threadCount)).setReg
        (L.proc ++ "width") .nat [] (Tile.scalar cfg.threadCount)).setReg
        (L.proc ++ "M") .int [] (Tile.scalar (cfg.N : Int))).setReg
        (L.proc ++ "N") .int [] (Tile.scalar (cfg.M : Int))).setReg
        (L.procNext ++ "nsplits") .int [] (Tile.scalar (cfg.nsplits : Int)))
    let st3 := (st2.setReg (siteReg (s0 + 2) "_result") .nat [] (Tile.scalar t)).setReg
        (L.procNext ++ "thread_idx") .nat [] (Tile.scalar t)
    let st4 := (((((st3.setReg (siteReg (s0 + 3) "_result") .nat [] (Tile.scalar (t % 32))).setReg
        (L.proc ++ "lane_id") .nat [] (Tile.scalar (t % 32))).setReg
        (L.proc ++ "warp_id") .nat [] (Tile.scalar (t / 32))).setReg
        (L.proc ++ "prefix_target") .int [] (Tile.scalar (0 : Int))).setReg
        (L.ctrl ++ "_condition") .bool [] (Tile.scalar Bool.true))
    let st5 := (((((st4.setReg (L.proc ++ "total_tiles") .int [] (Tile.scalar (cfg.totalTiles : Int))).setReg
        (L.proc ++ "iters") .int [] (Tile.scalar (cfg.numIters : Int))).setReg
        (L.ctrl ++ "_0_2_start") .int [] (Tile.scalar (0 : Int))).setReg
        (L.ctrl ++ "_0_2_stop") .int [] (Tile.scalar (cfg.numIters : Int))).setReg
        (L.ctrl ++ "_0_2_step") .nat [] (Tile.scalar 1))
    have hbase5 : BaseRegs cfg t st5 := by
      have hneCtrlProc : ∀ suf reg, L.ctrl ++ suf ≠ L.proc ++ reg := fun suf reg =>
        ctrl_ne_proc cfg _ (ctrl_startsWith cfg _) reg
      have hneCtrlPN : ∀ suf reg, L.ctrl ++ suf ≠ L.procNext ++ reg := fun suf reg =>
        ctrl_ne_procNext cfg _ (ctrl_startsWith cfg _) reg
      have hneCtrlOut : ∀ suf, L.ctrl ++ suf ≠ "out_splits" := fun suf =>
        ctrl_ne_outSplits cfg _ (ctrl_startsWith cfg _)
      have hnePNOut : ∀ reg, L.procNext ++ reg ≠ "out_splits" := fun reg h => by
        have := congrArg String.toList h
        dsimp [L, ScanConfig.layout] at this
        cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
      · simp [st5, st4, st3, st2, st1, L, BlockState.setReg,
          Ne.symm (hneCtrlOut _), Ne.symm (proc_ne_outSplits cfg _),
          Ne.symm (hnePNOut _), Ne.symm (siteReg_ne_outSplits _ _), hinit.2.2]
      · simp [st5, st4, st3, st2, st1, L, BlockState.setReg,
          Ne.symm (hneCtrlPN _ _), Ne.symm (proc_ne_procNext cfg _ _),
          Ne.symm (siteReg_ne_procNext cfg _ _ _),
          procNext_ne_of_ne cfg (by decide : "nsplits" ≠ "thread_idx")]
      · simp [st5, st4, L, BlockState.setReg,
          Ne.symm (hneCtrlProc _ _),
          proc_ne_of_ne cfg (by decide : "lane_id" ≠ "iters"),
          proc_ne_of_ne cfg (by decide : "lane_id" ≠ "total_tiles"),
          proc_ne_of_ne cfg (by decide : "lane_id" ≠ "prefix_target"),
          proc_ne_of_ne cfg (by decide : "lane_id" ≠ "warp_id")]
      · simp [st5, st4, L, BlockState.setReg,
          Ne.symm (hneCtrlProc _ _),
          proc_ne_of_ne cfg (by decide : "warp_id" ≠ "iters"),
          proc_ne_of_ne cfg (by decide : "warp_id" ≠ "total_tiles"),
          proc_ne_of_ne cfg (by decide : "warp_id" ≠ "prefix_target")]
      · simp [st5, L, BlockState.setReg,
          Ne.symm (hneCtrlProc _ _),
          proc_ne_of_ne cfg (by decide : "total_tiles" ≠ "iters")]
      · simp [st5, L, BlockState.setReg, Ne.symm (hneCtrlProc _ _)]
    have hpre_visit : ∃ code5,
        visitNodes (cfg.laneArgs oracle t) (scanSpecPrelude L cfg.align cfg.storage) ⟨s, []⟩ pc0 =
          some (Advance.more ⟨st4, code5⟩ { pc0 with warpStep := 1 }) := by
      have halignB : decide (cfg.align ≤ 1) = Bool.true := by simp [cfg.alignLe]
      have hmul : (cfg.N : Int) * (cfg.M : Int) = (cfg.nsplits : Int) := by
        simp [ScanConfig.nsplits]
      have hst1N : st1.regs .nat [] "N" = some (Tile.scalar cfg.N) := by
        have h1 : "N" ≠ L.proc ++ "lane" := fun h => by
          have := congrArg String.toList h
          dsimp [L, ScanConfig.layout] at this
          cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this
        have h2 : "N" ≠ siteReg s0 "_result" := fun h => by
          have := congrArg String.toList h; simp [siteReg, String.toList_append] at this
        simp [st1, BlockState.setReg, h1, h2, hinit.2.1]
      have hst1M : st1.regs .nat [] "M" = some (Tile.scalar cfg.M) := by
        have h1 : "M" ≠ L.proc ++ "lane" := fun h => by
          have := congrArg String.toList h
          dsimp [L, ScanConfig.layout] at this
          cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this
        have h2 : "M" ≠ siteReg s0 "_result" := fun h => by
          have := congrArg String.toList h; simp [siteReg, String.toList_append] at this
        simp [st1, BlockState.setReg, h1, h2, hinit.1]
      have hneN_s1 : "N" ≠ siteReg (s0 + 1) "_result" := fun h => by
        have := congrArg String.toList h; simp [siteReg, String.toList_append] at this
      have hneN_pw : "N" ≠ L.proc ++ "width" := fun h => by
        have := congrArg String.toList h
        dsimp [L, ScanConfig.layout] at this
        cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this
      have hneM_s1 : "M" ≠ siteReg (s0 + 1) "_result" := fun h => by
        have := congrArg String.toList h; simp [siteReg, String.toList_append] at this
      have hneM_pw : "M" ≠ L.proc ++ "width" := fun h => by
        have := congrArg String.toList h
        dsimp [L, ScanConfig.layout] at this
        cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this
      have hneM_pM : "M" ≠ L.proc ++ "M" := fun h => by
        have := congrArg String.toList h
        dsimp [L, ScanConfig.layout] at this
        cases hcfg : cfg.hasInputOff <;> simp [hcfg, scanLayout, String.toList_append] at this
      have hstep_c1 : stepPrefixCode [.assign .nat [] (L.proc ++ "lane") (.ref .nat [] (siteReg s0 "_result"))]
          (s.setReg (siteReg s0 "_result") .nat [] (Tile.scalar t)) = some st1 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]; rfl
      have hstep_c2 : stepPrefixCode
          [.assign .nat [] (L.proc ++ "width") (.ref .nat [] (siteReg (s0 + 1) "_result")),
           .assign .int [] (L.proc ++ "M") (.castNatToInt (.ref .nat [] "N")),
           .assign .int [] (L.proc ++ "N") (.castNatToInt (.ref .nat [] "M")),
           .assign .int [] (L.procNext ++ "nsplits")
             (.mul .int .nil (.ref .int [] (L.proc ++ "M")) (.ref .int [] (L.proc ++ "N")))]
          (st1.setReg (siteReg (s0 + 1) "_result") .nat [] (Tile.scalar cfg.threadCount)) = some st2 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg, hneN_pw, hneN_s1, hst1N, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg, hneM_pM, hneM_pw, hneM_s1, hst1M, -Tile.scalar_eta, Tile.scalar]; rfl)]
        rw [stepPrefixCode_assign (by
          simp [evalOp, BlockState.setReg, proc_ne_of_ne cfg (by decide : "M" ≠ "N"),
            Tile.bop, NumericDType.mul, -Tile.scalar_eta, Tile.scalar, hmul]; rfl)]
        rfl
      have hstep_c3 : stepPrefixCode
          [.assign .nat [] (L.procNext ++ "thread_idx") (.ref .nat [] (siteReg (s0 + 2) "_result"))]
          (st2.setReg (siteReg (s0 + 2) "_result") .nat [] (Tile.scalar t)) = some st3 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]; rfl
      have hstep_c4 : stepPrefixCode
          [.assign .nat [] (L.proc ++ "lane_id") (.ref .nat [] (siteReg (s0 + 3) "_result")),
           .assign .nat [] (L.proc ++ "warp_id")
             (.floorDiv .nat .nil (.ref .nat [] (L.procNext ++ "thread_idx"))
              (.natRequire (.ne .nat .nil (.constNat 32) (.constNat 0)) (.constNat 32))),
           .assign .int [] (L.proc ++ "prefix_target") cast0Int32Op,
           .assign .bool [] (L.ctrl ++ "_condition") (.le .nat .nil (.constNat cfg.align) (.constNat 1))]
          (st3.setReg (siteReg (s0 + 3) "_result") .nat [] (Tile.scalar (t % 32))) = some st4 := by
        rw [stepPrefixCode_assign (by simp [evalOp, BlockState.setReg]; rfl)]
        rw [stepPrefixCode_assign (v := Tile.scalar (t / 32)) (by
          simp [evalOp, st3, L, BlockState.setReg,
            Ne.symm (proc_ne_procNext cfg "lane_id" "thread_idx"),
            Ne.symm (siteReg_ne_procNext cfg (s0 + 3) "_result" "thread_idx"),
            Tile.bop, IntegralDType.floorDiv, -Tile.scalar_eta, Tile.scalar])]
        rw [stepPrefixCode_assign (evalOp_cast0Int32Op _)]
        rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
          simp [evalOp, Tile.bop, Tile.cop, ComparableDType.le, -Tile.scalar_eta, Tile.scalar, halignB])]
        rfl
      have hrun_s0 : Prefix.run (⟨s, []⟩ : Prefix) [.assign .nat [] (siteReg s0 "_result") (.constNat t)] =
          some ⟨s.setReg (siteReg s0 "_result") .nat [] (Tile.scalar t), [.assign .nat [] (siteReg s0 "_result") (.constNat t)]⟩ :=
        prefixRun_eq rfl (by rw [stepPrefixCode_assign (v := Tile.scalar t) (by simp [evalOp])]; rfl)
      have hrun_c1 : Prefix.run (⟨s.setReg (siteReg s0 "_result") .nat [] (Tile.scalar t),
            [.assign .nat [] (siteReg s0 "_result") (.constNat t)]⟩ : Prefix)
          [.assign .nat [] (L.proc ++ "lane") (.ref .nat [] (siteReg s0 "_result"))] =
          some ⟨st1, [.assign .nat [] (siteReg s0 "_result") (.constNat t)] ++
            [.assign .nat [] (L.proc ++ "lane") (.ref .nat [] (siteReg s0 "_result"))]⟩ :=
        prefixRun_eq rfl hstep_c1
      have hrun_s1 : ∀ c, Prefix.run (⟨st1, c⟩ : Prefix)
          [.assign .nat [] (siteReg (s0 + 1) "_result") (.constNat cfg.threadCount)] =
          some ⟨st1.setReg (siteReg (s0 + 1) "_result") .nat [] (Tile.scalar cfg.threadCount),
            c ++ [.assign .nat [] (siteReg (s0 + 1) "_result") (.constNat cfg.threadCount)]⟩ := fun c =>
        prefixRun_eq rfl (by rw [stepPrefixCode_assign (v := Tile.scalar cfg.threadCount) (by simp [evalOp])]; rfl)
      have hrun_c2 : ∀ c, Prefix.run (⟨st1.setReg (siteReg (s0 + 1) "_result") .nat [] (Tile.scalar cfg.threadCount), c⟩ : Prefix)
          [.assign .nat [] (L.proc ++ "width") (.ref .nat [] (siteReg (s0 + 1) "_result")),
           .assign .int [] (L.proc ++ "M") (.castNatToInt (.ref .nat [] "N")),
           .assign .int [] (L.proc ++ "N") (.castNatToInt (.ref .nat [] "M")),
           .assign .int [] (L.procNext ++ "nsplits")
             (.mul .int .nil (.ref .int [] (L.proc ++ "M")) (.ref .int [] (L.proc ++ "N")))] =
          some ⟨st2, c ++
            [.assign .nat [] (L.proc ++ "width") (.ref .nat [] (siteReg (s0 + 1) "_result")),
             .assign .int [] (L.proc ++ "M") (.castNatToInt (.ref .nat [] "N")),
             .assign .int [] (L.proc ++ "N") (.castNatToInt (.ref .nat [] "M")),
             .assign .int [] (L.procNext ++ "nsplits")
               (.mul .int .nil (.ref .int [] (L.proc ++ "M")) (.ref .int [] (L.proc ++ "N")))]⟩ := fun c =>
        prefixRun_eq rfl hstep_c2
      have hrun_s2 : ∀ c, Prefix.run (⟨st2, c⟩ : Prefix)
          [.assign .nat [] (siteReg (s0 + 2) "_result") (.constNat t)] =
          some ⟨st2.setReg (siteReg (s0 + 2) "_result") .nat [] (Tile.scalar t),
            c ++ [.assign .nat [] (siteReg (s0 + 2) "_result") (.constNat t)]⟩ := fun c =>
        prefixRun_eq rfl (by rw [stepPrefixCode_assign (v := Tile.scalar t) (by simp [evalOp])]; rfl)
      have hrun_c3 : ∀ c, Prefix.run (⟨st2.setReg (siteReg (s0 + 2) "_result") .nat [] (Tile.scalar t), c⟩ : Prefix)
          [.assign .nat [] (L.procNext ++ "thread_idx") (.ref .nat [] (siteReg (s0 + 2) "_result"))] =
          some ⟨st3, c ++ [.assign .nat [] (L.procNext ++ "thread_idx") (.ref .nat [] (siteReg (s0 + 2) "_result"))]⟩ := fun c =>
        prefixRun_eq rfl hstep_c3
      have hrun_s3 : ∀ c, Prefix.run (⟨st3, c⟩ : Prefix)
          [.assign .nat [] (siteReg (s0 + 3) "_result") (.constNat (t % 32))] =
          some ⟨st3.setReg (siteReg (s0 + 3) "_result") .nat [] (Tile.scalar (t % 32)),
            c ++ [.assign .nat [] (siteReg (s0 + 3) "_result") (.constNat (t % 32))]⟩ := fun c =>
        prefixRun_eq rfl (by rw [stepPrefixCode_assign (v := Tile.scalar (t % 32)) (by simp [evalOp])]; rfl)
      have hrun_c4 : ∀ c, Prefix.run (⟨st3.setReg (siteReg (s0 + 3) "_result") .nat [] (Tile.scalar (t % 32)), c⟩ : Prefix)
          [.assign .nat [] (L.proc ++ "lane_id") (.ref .nat [] (siteReg (s0 + 3) "_result")),
           .assign .nat [] (L.proc ++ "warp_id")
             (.floorDiv .nat .nil (.ref .nat [] (L.procNext ++ "thread_idx"))
              (.natRequire (.ne .nat .nil (.constNat 32) (.constNat 0)) (.constNat 32))),
           .assign .int [] (L.proc ++ "prefix_target") cast0Int32Op,
           .assign .bool [] (L.ctrl ++ "_condition") (.le .nat .nil (.constNat cfg.align) (.constNat 1))] =
          some ⟨st4, c ++
            [.assign .nat [] (L.proc ++ "lane_id") (.ref .nat [] (siteReg (s0 + 3) "_result")),
             .assign .nat [] (L.proc ++ "warp_id")
               (.floorDiv .nat .nil (.ref .nat [] (L.procNext ++ "thread_idx"))
              (.natRequire (.ne .nat .nil (.constNat 32) (.constNat 0)) (.constNat 32))),
             .assign .int [] (L.proc ++ "prefix_target") cast0Int32Op,
             .assign .bool [] (L.ctrl ++ "_condition") (.le .nat .nil (.constNat cfg.align) (.constNat 1))]⟩ := fun c =>
        prefixRun_eq rfl hstep_c4
      have hlaneId' : oracle.laneId (L.siteBase + 3) t 0 = t % 32 := hlaneId
      dsimp only [s0] at hrun_s0 hrun_c1 hrun_s1 hrun_c2 hrun_s2 hrun_c3 hrun_s3 hrun_c4
      simp [scanSpecPrelude, visitNodes, visitNode,
        lowerSite_simtParam ht hws0, lowerSite_tidX, lowerSite_laneid ht,
        visitSite, writeCode, hwstep0, hlaneId',
        hrun_s0, hrun_c1, hrun_s1, hrun_c2, hrun_s2, hrun_c3, hrun_s3, hrun_c4]
    obtain ⟨code4, hpre4⟩ := hpre_visit
    have hstep5 : stepPrefixCode
        [.assign .int [] (L.proc ++ "total_tiles") (cdivIntOp (.ref .int [] (L.procNext ++ "nsplits")) 32),
         .assign .int [] (L.proc ++ "iters") (cdivIntOp (.ref .int [] (L.proc ++ "total_tiles")) cfg.numWarps),
         .assign .int [] (L.ctrl ++ "_0_2_start") (.constInt 0),
         .assign .int [] (L.ctrl ++ "_0_2_stop") (.ref .int [] (L.proc ++ "iters")),
         .assign .nat [] (L.ctrl ++ "_0_2_step") (.constNat 1)] st4 = some st5 := by
      have hns4 : st4.regs .int [] (L.procNext ++ "nsplits") = some (Tile.scalar (cfg.nsplits : Int)) := by
        have hne1 : L.procNext ++ "nsplits" ≠ L.procNext ++ "thread_idx" :=
          procNext_ne_of_ne cfg (by decide)
        simp [st4, st3, st2, L, BlockState.setReg,
          Ne.symm (ctrl_ne_procNext cfg _ (ctrl_startsWith cfg _) _),
          Ne.symm (proc_ne_procNext cfg _ _),
          Ne.symm (siteReg_ne_procNext cfg _ _ _), hne1]
      rw [stepPrefixCode_assign (v := Tile.scalar (cfg.totalTiles : Int))
        (evalOp_cdivIntOp (n := cfg.nsplits) (d := 32) (by simp [evalOp, hns4]) (by decide))]
      rw [stepPrefixCode_assign (v := Tile.scalar (cfg.numIters : Int))
        (evalOp_cdivIntOp (n := cfg.totalTiles) (d := cfg.numWarps) (by simp [evalOp, BlockState.setReg]) cfg.warpsPos)]
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
      rw [stepPrefixCode_assign (v := Tile.scalar (cfg.numIters : Int)) (by
        simp [evalOp, L, BlockState.setReg,
          Ne.symm (ctrl_ne_proc cfg _ (ctrl_startsWith cfg _) _)])]
      rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
      rfl
    let ev5 : Prefix := ⟨st5, code4 ++
      [.assign .int [] (L.proc ++ "total_tiles") (cdivIntOp (.ref .int [] (L.procNext ++ "nsplits")) 32),
       .assign .int [] (L.proc ++ "iters") (cdivIntOp (.ref .int [] (L.proc ++ "total_tiles")) cfg.numWarps),
       .assign .int [] (L.ctrl ++ "_0_2_start") (.constInt 0),
       .assign .int [] (L.ctrl ++ "_0_2_stop") (.ref .int [] (L.proc ++ "iters")),
       .assign .nat [] (L.ctrl ++ "_0_2_step") (.constNat 1)]⟩
    have hrun5 : Prefix.run (⟨st4, code4⟩ : Prefix) _ = some ev5 := prefixRun_eq rfl hstep5
    have hitBind : iterationBindings st5 (L.proc ++ "i")
        (.intRange (L.ctrl ++ "_0_2_start") (L.ctrl ++ "_0_2_stop") (L.ctrl ++ "_0_2_step")) =
        some (iterBindingsFrom cfg 0) := by
      have hne1 : L.ctrl ++ "_0_2_start" ≠ L.ctrl ++ "_0_2_step" := ctrl_ne_of_ne cfg (by decide)
      have hne2 : L.ctrl ++ "_0_2_start" ≠ L.ctrl ++ "_0_2_stop" := ctrl_ne_of_ne cfg (by decide)
      have hne3 : L.ctrl ++ "_0_2_stop" ≠ L.ctrl ++ "_0_2_step" := ctrl_ne_of_ne cfg (by decide)
      simp [iterationBindings, intReg, natReg, st5, L, BlockState.setReg, hne1, hne2, hne3,
        -Tile.scalar_eta, Tile.scalar, intBindings_eq_iterBindingsFrom]
    obtain ⟨cut, hvw5, hpost5⟩ := visitWork_enterIter (cfg := cfg) (x := x) (oracle := oracle)
      (i := 0) (ev := ev5) (pc := { pc0 with warpStep := 1 }) ht hfit horacle hws0 hinv0 hrl0 hcta0
      (by simp [warpStepBeforeIter]) rfl hbase5
    have hnodesApp : ∀ (a b : List Node) (evA : Prefix) (pcA : Cursor) (evB : Prefix) (pcB : Cursor),
        visitNodes (cfg.laneArgs oracle t) a evA pcA = some (Advance.more evB pcB) →
        visitNodes (cfg.laneArgs oracle t) (a ++ b) evA pcA =
          visitNodes (cfg.laneArgs oracle t) b evB pcB := by
      intro a; induction a with
      | nil => intro _ _ _ _ _ h; simp [visitNodes] at h; rcases h with ⟨rfl, rfl⟩; rfl
      | cons x xs ih =>
        intro b evA pcA evB pcB h
        simp only [List.cons_append, visitNodes] at h ⊢
        obtain ⟨a1, ha1, h⟩ := Option.bind_eq_some_iff.mp h
        simp only [ha1, opt_bind_some, opt_bind_some']
        cases a1 with
        | cut _ _ _ => cases h
        | more p k => exact ih b p k evB pcB h
    have hpre4' : visitNodes (cfg.laneArgs oracle t) (scanSpecPrelude (scanLayout cfg.hasInputOff) cfg.align cfg.storage) ⟨s, []⟩ pc0 =
        some (Advance.more ⟨st4, code4⟩ { pc0 with warpStep := 1 }) := hpre4
    have hcond4 : st4.regs .bool [] ((scanLayout cfg.hasInputOff).ctrl ++ "_condition") = some (Tile.scalar Bool.true) := by
      simp [st4, L, ScanConfig.layout, BlockState.setReg]
    have hrun5' : Prefix.run (⟨st4, code4⟩ : Prefix)
        [.assign .int [] ((scanLayout cfg.hasInputOff).proc ++ "total_tiles")
           (cdivIntOp (.ref .int [] ((scanLayout cfg.hasInputOff).procNext ++ "nsplits")) 32),
         .assign .int [] ((scanLayout cfg.hasInputOff).proc ++ "iters")
           (cdivIntOp (.ref .int [] ((scanLayout cfg.hasInputOff).proc ++ "total_tiles")) cfg.numWarps),
         .assign .int [] ((scanLayout cfg.hasInputOff).ctrl ++ "_0_2_start") (.constInt 0),
         .assign .int [] ((scanLayout cfg.hasInputOff).ctrl ++ "_0_2_stop")
           (.ref .int [] ((scanLayout cfg.hasInputOff).proc ++ "iters")),
         .assign .nat [] ((scanLayout cfg.hasInputOff).ctrl ++ "_0_2_step") (.constNat 1)] = some ev5 := hrun5
    have hitBind' : iterationBindings ev5.state ((scanLayout cfg.hasInputOff).proc ++ "i")
        (.intRange ((scanLayout cfg.hasInputOff).ctrl ++ "_0_2_start")
          ((scanLayout cfg.hasInputOff).ctrl ++ "_0_2_stop")
          ((scanLayout cfg.hasInputOff).ctrl ++ "_0_2_step")) =
        some (iterBindingsFrom cfg 0) := hitBind
    have hvw5' := hvw5
    simp only [visitWork, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind', List.append_nil] at hvw5'
    have hviEq : visitIterations (visitNodes (cfg.laneArgs oracle t)
          (scanSpecLoopBody (scanLayout cfg.hasInputOff) cfg.loc cfg.psum cfg.numWarps cfg.storage))
        (scanSpecLoopBody (scanLayout cfg.hasInputOff) cfg.loc cfg.psum cfg.numWarps cfg.storage)
        (iterBindingsFrom cfg 0) ev5 { pc0 with warpStep := 1 } =
        visitIterations (visitNodes (cfg.laneArgs oracle t) cfg.bodyNodes) cfg.bodyNodes
        (iterBindingsFrom cfg 0) ev5 { pc0 with warpStep := 1 } := rfl
    cases hvi : visitIterations (visitNodes (cfg.laneArgs oracle t) cfg.bodyNodes) cfg.bodyNodes
        (iterBindingsFrom cfg 0) ev5 { pc0 with warpStep := 1 } with
    | none => simp [hvi] at hvw5'
    | some a =>
      simp only [hvi, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind'] at hvw5'
      cases a with
      | more p k =>
        have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg .beforePrelude) ⟨s, []⟩ pc0 = some cut := by
          simp only [phaseWork, visitWork, ScanConfig.compiledNodes, scanSpecNodes]
          rw [hnodesApp _ _ _ _ _ _ hpre4']
          simp only [visitNodes, visitNode, hcond4, tile_scalar_true, ↓reduceIte,
            scanSpecThen, ctrl_0_2_start, ctrl_0_2_stop, ctrl_0_2_step,
            hrun5', hitBind', opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
          rw [hviEq, hvi]
          simpa [visitWork, pure, Option.pure_def] using hvw5'
        exact hprep_of_vw s cut hent hvwFull hpost5
      | cut p evt k =>
        simp only [pure, Option.pure_def, Option.some.injEq] at hvw5'
        let k' : Cursor := { k with work := ((k.work ++ [.code []]) ++ [.code []]) ++ [] }
        let cut' : CutResult := ⟨p, some (evt, k')⟩
        have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg .beforePrelude) ⟨s, []⟩ pc0 = some cut' := by
          simp only [phaseWork, visitWork, ScanConfig.compiledNodes, scanSpecNodes]
          rw [hnodesApp _ _ _ _ _ _ hpre4']
          simp only [visitNodes, visitNode, hcond4, tile_scalar_true, ↓reduceIte,
            scanSpecThen, ctrl_0_2_start, ctrl_0_2_stop, ctrl_0_2_step,
            hrun5', hitBind', opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
          rw [hviEq, hvi]
          simp [cut', k', pure, Option.pure_def]
        refine hprep_of_vw s cut' hent hvwFull ?_
        rw [← hvw5'] at hpost5
        have hst : stripEmptyCodes k'.work = stripEmptyCodes k.work := by
          simp [k', stripEmptyCodes_append, stripEmptyCodes, isEmptyCode]
        cases hcut : firstCutOfIter cfg x t 0 with
        | finish => simp [hcut] at hpost5
        | emit grp nextPh loadSpec? =>
          simp only [nextCut, hcut] at hpost5 ⊢
          rcases hpost5 with ⟨rest, hnext, hinvP⟩
          simp only [Option.some.injEq, Prod.mk.injEq] at hnext
          rcases hnext with ⟨rfl, rfl⟩
          refine ⟨k', rfl, ?_⟩
          cases loadSpec? with
          | none => intro vs; exact laneStateInv_of_strip (hinvP vs) hst rfl
          | some p0 => exact laneStateInv_of_strip hinvP hst rfl
  | afterP1Load i =>
    obtain ⟨hi, hlvl, hiter⟩ := hinv.regs
    let w := t / 32
    let l := t % 32
    let wtid := i * cfg.numWarps + w
    let tstart := wtid * 32
    have htsLt : tstart < cfg.nsplits := by omega
    have hent := cursor_enter_int_scalar (s := s) hinv.notInvalid hinv.returned
    let s1 := s.setReg (siteReg (cfg.layout.siteBase + 4) "_result") .int [] (Tile.scalar (x (tstart + l) : Int))
    let s2 := s1.setReg (cfg.layout.proc ++ "val") .int [] (Tile.scalar (x (tstart + l) : Int))
    have hstep2 : stepPrefixCode
        [.assign .int [] (cfg.layout.proc ++ "val") (.ref .int [] (siteReg (cfg.layout.siteBase + 4) "_result"))]
        s1 = some s2 := by
      rw [stepPrefixCode_assign (by simp [evalOp, s1, BlockState.setReg]; rfl)]; rfl
    let ev2 : Prefix := ⟨s2, [.assign .int [] (cfg.layout.proc ++ "val")
      (.ref .int [] (siteReg (cfg.layout.siteBase + 4) "_result"))]⟩
    have hrun2 : Prefix.run (⟨s1, []⟩ : Prefix) _ = some ev2 := prefixRun_eq rfl hstep2
    have hiter2 : IterRegs cfg t i s2 := by
      apply iterRegs_setReg_of_ne
      · apply iterRegs_setReg_of_ne hiter
        · exact siteReg_ne_outSplits _ _
        · exact siteReg_ne_procNext _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
      · exact proc_ne_outSplits _ _
      · exact proc_ne_procNext _ _ _
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
    have hval2 : s2.regs .int [] (cfg.layout.proc ++ "val") =
        some (Tile.scalar (phase1InitVec cfg.nsplits x tstart ⟨l, Nat.mod_lt t (by decide)⟩)) := by
      have hlt : l < cfg.nsplits - tstart := by omega
      have hlt32 : l < 32 := Nat.mod_lt t (by decide)
      simp [s2, BlockState.setReg, phase1InitVec, hlt, hlt32]
    obtain ⟨cut, rest, hvw, hpost⟩ := visitWork_p1AfterLd (cfg := cfg) (x := x) (oracle := oracle)
      (ev := ev2) (pc := { pc with work := [], returned := none })
      ht hi hfit horacle hinv.wholeSimt hinv.notInvalid hinv.readLanes hinv.ctaPhase
      hinv.warpStep rfl hiter2 (by omega) hval2
    have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterP1Load i)) ⟨s1, []⟩
        { pc with work := [], returned := none } = some cut := by
      dsimp only [phaseWork]
      simp only [ctrl_0_2_0_3]
      rw [visitWork, visitNodes, visitNode]; simp only [hrun2, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
      rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
      exact hvw
    refine hprep_of_vw s1 cut hent hvwFull ?_
    simp only [nextCut]
    split_ifs at hpost ⊢
    · exact ⟨rest, hpost.1, hpost.2⟩
    · exact ⟨rest, hpost.1, hpost.2⟩
  | afterP1Store i =>
    obtain ⟨hi, _, _, hiter, hptgt⟩ := hinv.regs
    have hent := cursor_enter_none (s := s) hinv.notInvalid hinv.returned
    obtain ⟨cut, rest, hvw, hnext, hinvB⟩ := visitWork_b1Sync (cfg := cfg) (x := x) (oracle := oracle)
      (ev := ⟨s, []⟩) (pc := { pc with work := [], returned := none })
      ht hi hinv.wholeSimt hinv.notInvalid hinv.readLanes hinv.ctaPhase hinv.warpStep rfl hiter (fun _ => hptgt)
    exact hprep_of_vw s cut hent hvw ⟨rest, hnext, hinvB⟩
  | beforeB1Wait i =>
    obtain ⟨hi, hiter, hptgt⟩ := hinv.regs
    have hent := cursor_enter_none (s := s) hinv.notInvalid hinv.returned
    let rest : Cursor :=
      { pc with
        returned := none,
        work := [.code (cfg.bodyNodes.drop 3), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
    let cut : CutResult := ⟨⟨s, []⟩, some (syncWaitGroup cfg (2 * i + 1), rest)⟩
    refine hprep_of_vw s cut hent (by simp [phaseWork, visitWork, cut, rest]) ⟨rest, rfl, fun vs => ?_⟩
    rw [cursor_resume_readLane_none rfl]
    exact ⟨by dsimp only [rest, stripEmptyCodes, phaseWork, ScanConfig.bodyNodes, ScanConfig.layout]; cases hcfg : cfg.hasInputOff <;> simp [scanSpecLoopBody, isEmptyCode, hcfg],
      hinv.wholeSimt, hinv.notInvalid, hinv.readLanes, hinv.ctaPhase, hinv.warpStep, rfl, ⟨hi, hiter, hptgt⟩⟩
  | afterB1Wait i =>
    obtain ⟨hi, hiter, hptgt⟩ := hinv.regs
    have hent := cursor_enter_none (s := s) hinv.notInvalid hinv.returned
    let L := cfg.layout
    let s0 := L.siteBase
    let p2Ctrl := L.ctrl ++ "_0_2_0_6"
    let nt := min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps)
    have hiMul : i * cfg.numWarps < cfg.totalTiles := iter_mul_lt_totalTiles hi
    have hntInt : min (cfg.numWarps : Int) ((cfg.totalTiles : Int) - (i : Int) * (cfg.numWarps : Int)) = (nt : Int) := by
      simp only [nt]; omega
    let wZeroB : Bool := decide (t / 32 = 0)
    let s1 := (s.setReg (L.proc ++ "num_tiles_this_iter") .int [] (Tile.scalar (nt : Int))).setReg
        (p2Ctrl ++ "_condition") .bool [] (Tile.scalar wZeroB)
    have hstep1 : stepPrefixCode
        [.assign .int [] (L.proc ++ "num_tiles_this_iter")
           (minIntOp (.castNatToInt (.constNat cfg.numWarps))
             (.sub .int .nil (.ref .int [] (L.proc ++ "total_tiles"))
               (.mul .int .nil (.ref .int [] (L.proc ++ "i")) (.castNatToInt (.constNat cfg.numWarps))))),
         .assign .bool [] (p2Ctrl ++ "_condition")
           (.eq .nat .nil (.ref .nat [] (L.proc ++ "warp_id")) (.constNat 0))] s = some s1 := by
      rw [stepPrefixCode_assign (v := Tile.scalar (nt : Int)) (by
        rw [evalOp_minIntOp (va := (cfg.numWarps : Int))
          (vb := (cfg.totalTiles : Int) - (i : Int) * (cfg.numWarps : Int))
          (by simp [evalOp, -Tile.scalar_eta, Tile.scalar])
          (by simp [evalOp, L, hiter.1.2.2.2.2.1, hiter.2.1, Tile.bop,
                NumericDType.mul, NumericDType.sub, -Tile.scalar_eta, Tile.scalar])]
        rw [hntInt])]
      rw [stepPrefixCode_assign (v := Tile.scalar wZeroB) (by
        simp [evalOp, L, BlockState.setReg, proc_ne_of_ne cfg (by decide : "warp_id" ≠ "num_tiles_this_iter"),
          hiter.1.2.2.2.1, Tile.bop, Tile.cop, ComparableDType.eq, -Tile.scalar_eta, Tile.scalar, wZeroB])]
      rfl
    let ev1 : Prefix := ⟨s1,
      [.assign .int [] (L.proc ++ "num_tiles_this_iter")
         (minIntOp (.castNatToInt (.constNat cfg.numWarps))
           (.sub .int .nil (.ref .int [] (L.proc ++ "total_tiles"))
             (.mul .int .nil (.ref .int [] (L.proc ++ "i")) (.castNatToInt (.constNat cfg.numWarps))))),
       .assign .bool [] (p2Ctrl ++ "_condition")
         (.eq .nat .nil (.ref .nat [] (L.proc ++ "warp_id")) (.constNat 0))]⟩
    have hrun1 : Prefix.run (⟨s, []⟩ : Prefix) _ = some ev1 := prefixRun_eq rfl hstep1
    have hiter1 : IterRegs cfg t i s1 := by
      apply iterRegs_setReg_of_ne
      · apply iterRegs_setReg_of_ne hiter
        · exact proc_ne_outSplits _ _
        · exact proc_ne_procNext _ _ _
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
        · exact proc_ne_of_ne _ (by decide)
      · exact ctrl_ne_outSplits _ _ (ctrl_startsWith2 cfg _ _)
      · exact ctrl_ne_procNext _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
    have hnti1 : s1.regs .int [] (L.proc ++ "num_tiles_this_iter") = some (Tile.scalar (nt : Int)) := by
      have hne : L.proc ++ "num_tiles_this_iter" ≠ p2Ctrl ++ "_condition" :=
        Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
      simp [s1, BlockState.setReg, hne]
    have hptgt1 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
        s1.regs .int [] (L.proc ++ "prefix_target") =
          some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int))) := by
      intro hlt
      have hne1 : L.proc ++ "prefix_target" ≠ p2Ctrl ++ "_condition" :=
        Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
      have hne2 : L.proc ++ "prefix_target" ≠ L.proc ++ "num_tiles_this_iter" := proc_ne_of_ne _ (by decide)
      simp only [s1, BlockState.setReg, hne1, hne2, ↓reduceIte]
      exact hptgt hlt
    by_cases hw0 : t / 32 = 0
    · have hwZeroB : wZeroB = Bool.true := by simp [wZeroB, hw0]
      let lLtB : Bool := decide (((t % 32 : Nat) : Int) < (nt : Int))
      let s2 := s1.setReg (p2Ctrl ++ "_0_0_condition") .bool [] (Tile.scalar lLtB)
      have hstep2 : stepPrefixCode
          [.assign .bool [] (p2Ctrl ++ "_0_0_condition")
             (.lt .int .nil (.castNatToInt (.ref .nat [] (L.proc ++ "lane_id")))
               (.ref .int [] (L.proc ++ "num_tiles_this_iter")))] s1 = some s2 := by
        rw [stepPrefixCode_assign (v := Tile.scalar lLtB) (by
          have hlEq : decide ((t : Int) % 32 < (nt : Int)) = lLtB := by
            simp only [lLtB]; apply decide_eq_decide.mpr; omega
          simp [evalOp, L, hiter1.1.2.2.1, hnti1, Tile.bop,
            Tile.cop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, hlEq])]
        rfl
      let ev2 : Prefix := ⟨s2, ev1.code ++
        [.assign .bool [] (p2Ctrl ++ "_0_0_condition")
           (.lt .int .nil (.castNatToInt (.ref .nat [] (L.proc ++ "lane_id")))
             (.ref .int [] (L.proc ++ "num_tiles_this_iter")))]⟩
      have hrun2 : Prefix.run ev1 _ = some ev2 := prefixRun_eq rfl hstep2
      have hiter2 : IterRegs cfg t i s2 := by
        apply iterRegs_setReg_of_ne hiter1
        · exact ctrl_ne_outSplits _ _ (ctrl_startsWith2 cfg _ _)
        · exact ctrl_ne_procNext _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      have hnti2 : s2.regs .int [] (L.proc ++ "num_tiles_this_iter") = some (Tile.scalar (nt : Int)) := by
        have hne : L.proc ++ "num_tiles_this_iter" ≠ p2Ctrl ++ "_0_0_condition" :=
          Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
        simp [s2, BlockState.setReg, hne, hnti1]
      have hptgt2 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
          s2.regs .int [] (L.proc ++ "prefix_target") =
            some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int))) := by
        intro hlt
        have hne : L.proc ++ "prefix_target" ≠ p2Ctrl ++ "_0_0_condition" :=
          Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
        simp only [s2, BlockState.setReg, hne, ↓reduceIte]
        exact hptgt1 hlt
      by_cases hlnt : t % 32 < nt
      · have hlLtB : lLtB = Bool.true := by simp [lLtB]; omega
        let offP := i * cfg.numWarps + t % 32
        let s3 := s2.setReg (siteReg (s0 + 12) "_arg0") .ptr [] (Tile.scalar (cfg.psum, offP))
        have hstep3 : stepPrefixCode
            [.assign .ptr [] (siteReg (s0 + 12) "_arg0")
               (.ptrAdd .nil (.ptrBase cfg.psum)
                 (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] (L.proc ++ "i"))
                   (.castNatToInt (.constNat cfg.numWarps))) (.castNatToInt (.ref .nat [] (L.proc ++ "lane_id"))))))]
            s2 = some s3 := by
          rw [stepPrefixCode_assign (v := Tile.scalar (cfg.psum, offP)) (by
            have hcast : ((i : Int) * (cfg.numWarps : Int) + (t % 32 : Int)).toNat = offP := by omega
            simp [evalOp, L, hiter2.2.1, hiter2.1.2.2.1, Tile.bop, tile_ptrAdd_raw0,
              NumericDType.mul, NumericDType.add, -Tile.scalar_eta, Tile.scalar, hcast])]
          rfl
        let ev3 : Prefix := ⟨s3, ev2.code ++
          [.assign .ptr [] (siteReg (s0 + 12) "_arg0")
             (.ptrAdd .nil (.ptrBase cfg.psum)
               (.castIntToNat (.add .int .nil (.mul .int .nil (.ref .int [] (L.proc ++ "i"))
                 (.castNatToInt (.constNat cfg.numWarps))) (.castNatToInt (.ref .nat [] (L.proc ++ "lane_id"))))))]⟩
        have hrun3 : Prefix.run ev2 _ = some ev3 := prefixRun_eq rfl hstep3
        let pc0 : Cursor := { pc with work := [], returned := none }
        have hlsLd := lowerSite_load (cfg := cfg) (oracle := oracle) (t := t) (pc := pc0)
          (state := s3) (id := s0 + 12) (st := cfg.storage) (r := cfg.psum) (off := offP)
          (by simp [s3, BlockState.setReg])
        rw [cfg.psumGlobal] at hlsLd
        change lowerSite (cfg.laneArgs oracle t) pc0 s3 (mkLoadSite (s0 + 12) cfg.storage) =
          some (pc0, [.emit (loadSiteGroup (s0 + 12) (cfg.psumAddr offP))]) at hlsLd
        have hiter3 : IterRegs cfg t i s3 := by
          apply iterRegs_setReg_of_ne hiter2
          · exact siteReg_ne_outSplits _ _
          · exact siteReg_ne_procNext _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
        let rest : Cursor :=
          { pc0 with work :=
            ((([] ++ [.code [.code [.assign .int [] (L.proc ++ "val") (.ref .int [] (siteReg (s0 + 12) "_result"))]]]) ++
              [.code (match cfg.bodyNodes.drop 3 with | _ :: .branch _ y _ :: _ => y.drop 2 | _ => [])]) ++
              [.code (cfg.bodyNodes.drop 5)]) ++
              [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
        let cut : CutResult := ⟨ev3, some (loadSiteGroup (s0 + 12) (cfg.psumAddr offP), rest)⟩
        have hvw : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterB1Wait i)) ⟨s, []⟩ pc0 = some cut := by
          have hcond1 : ev1.state.regs .bool [] (p2Ctrl ++ "_condition") = some (Tile.scalar Bool.true) := by
            simp [ev1, s1, BlockState.setReg, hwZeroB]
          have hcond2 : ev2.state.regs .bool [] (p2Ctrl ++ "_0_0_condition") = some (Tile.scalar Bool.true) := by
            simp [ev2, s2, BlockState.setReg, hlLtB]
          change visitWork (cfg.laneArgs oracle t)
            [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).drop 3),
             .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] ⟨s, []⟩ pc0 = some cut
          dsimp [scanSpecLoopBody, List.drop]
          dsimp only [p2Ctrl, s0] at hrun1 hcond1 hrun2 hcond2 hrun3 hlsLd
          simp [ctrl_0_2_0_6, visitWork, visitNodes, visitNode, hrun1, hcond1, hrun2, hcond2, hrun3, ev3, hlsLd, visitSite, cut, rest]
          dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop]
          simp [ctrl_0_2_0_6, s0, L]
        refine hprep_of_vw s cut hent hvw ?_
        have hlnt' : t % 32 < min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps) := hlnt
        simp only [nextCut, hw0, ↓reduceIte, hlnt']
        refine ⟨rest, rfl, ?_⟩
        have hrlR : rest.readLanes = [] := hinv.readLanes
        rw [cursor_resume_loadSiteGroup hrlR]
        refine ⟨?_, hinv.wholeSimt, hinv.notInvalid, rfl, hinv.ctaPhase, hinv.warpStep, rfl,
          ⟨hi, hw0, hlnt, hiter3, ?_, ?_⟩⟩
        · simp [rest, stripEmptyCodes, isEmptyCode, phaseWork, ScanConfig.bodyNodes, scanSpecLoopBody, L, s0, p2Ctrl]
        · have hne : cfg.layout.proc ++ "num_tiles_this_iter" ≠ siteReg (s0 + 12) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
          have hntEq : (nt : Int) = min (cfg.numWarps : Int) ((cfg.totalTiles - i * cfg.numWarps : Nat) : Int) := by
            dsimp [nt]; omega
          simp [cut, ev3, s3, L, BlockState.setReg, hne, hnti2, hntEq]
        · intro hlt
          have hne : cfg.layout.proc ++ "prefix_target" ≠ siteReg (s0 + 12) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
          simpa [cut, ev3, s3, L, BlockState.setReg, hne] using hptgt2 hlt
      · -- `w = 0`, `nt ≤ l`: takes else branch `val := 0`, runs `visitWork_p2AfterLd`!
        have hlLtB : lLtB = Bool.false := by simp [lLtB]; omega
        let sZ := s2.setReg (L.proc ++ "val") .int [] (Tile.scalar (0 : Int))
        have hstepZ : stepPrefixCode [.assign .int [] (L.proc ++ "val") cast0Int32Op] s2 = some sZ := by
          rw [stepPrefixCode_assign (evalOp_cast0Int32Op s2)]; rfl
        let evZ : Prefix := ⟨sZ, ev2.code ++ [.assign .int [] (L.proc ++ "val") cast0Int32Op]⟩
        have hrunZ : Prefix.run ev2 _ = some evZ := prefixRun_eq rfl hstepZ
        have hiterZ : IterRegs cfg t i sZ := by
          apply iterRegs_setReg_of_ne hiter2
          · exact proc_ne_outSplits _ _
          · exact proc_ne_procNext _ _ _
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
          · exact proc_ne_of_ne _ (by decide)
        have hntiZ : sZ.regs .int [] (L.proc ++ "num_tiles_this_iter") = some (Tile.scalar (nt : Int)) := by
          simp [sZ, BlockState.setReg, proc_ne_of_ne cfg (by decide : "num_tiles_this_iter" ≠ "val"), hnti2]
        have hvalZ : sZ.regs .int [] (L.proc ++ "val") =
            some (Tile.scalar (phase2InitVec cfg.nsplits cfg.numWarps i x ⟨t % 32, Nat.mod_lt t (by decide)⟩)) := by
          have hnot : ¬ (t % 32 < cfg.numWarps ∧ t % 32 < cdiv cfg.nsplits 32 - i * cfg.numWarps) := by
            simp [nt, ScanConfig.totalTiles] at hlnt; omega
          simp [sZ, BlockState.setReg, phase2InitVec, hnot]
        have hptgtZ : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
            sZ.regs .int [] (L.proc ++ "prefix_target") =
              some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int))) := by
          intro hlt
          simpa [sZ, L, BlockState.setReg, proc_ne_of_ne cfg (by decide : "prefix_target" ≠ "val")] using hptgt2 hlt
        obtain ⟨cut, rest, hvw, hpost⟩ := visitWork_p2AfterLd (cfg := cfg) (x := x) (oracle := oracle)
          (ev := evZ) (pc := { pc with work := [], returned := none })
          ht hi hw0 hfit horacle hinv.wholeSimt hinv.notInvalid hinv.readLanes hinv.ctaPhase
          hinv.warpStep rfl hiterZ hntiZ hvalZ hptgtZ
        have hcond1 : ev1.state.regs .bool [] (p2Ctrl ++ "_condition") = some (Tile.scalar Bool.true) := by
          simp [ev1, s1, BlockState.setReg, hwZeroB]
        have hcond2 : ev2.state.regs .bool [] (p2Ctrl ++ "_0_0_condition") = some (Tile.scalar Bool.false) := by
          simp [ev2, s2, BlockState.setReg, hlLtB]
        have hlnt' : ¬ (t % 32 < min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps)) := hlnt
        have hvw' := hvw
        simp only [visitWork] at hvw'
        rcases Option.bind_eq_some_iff.mp hvw' with ⟨a1, h1, hvw'⟩
        cases a1 with
        | cut p evt k =>
          simp only [pure, Option.pure_def, Option.some.injEq] at hvw'
          let k' : Cursor := { k with work := ((k.work ++ [.code (cfg.bodyNodes.drop 5)]) ++
            [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) }
          let cut' : CutResult := ⟨p, some (evt, k')⟩
          have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterB1Wait i)) ⟨s, []⟩
              { pc with work := [], returned := none } = some cut' := by
            change visitWork (cfg.laneArgs oracle t)
              [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).drop 3),
               .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] ⟨s, []⟩
              { pc with work := [], returned := none } = some cut'
            dsimp [scanSpecLoopBody, List.drop]
            dsimp only [p2Ctrl, s0] at hrun1 hcond1 hrun2 hcond2 hrunZ
            simp only [ctrl_0_2_0_6]
            rw [visitWork, visitNodes, visitNode]; simp only [hrun1, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcond1, tile_scalar_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hrun2, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcond2, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hrunZ, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            have h1'' : visitNodes (cfg.laneArgs oracle t) _ evZ { pc with work := [], returned := none } =
                some (Advance.cut p evt k) := h1
            simp only [List.cons_append, List.nil_append] at h1''
            rw [h1'']
            simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind', pure, Option.pure_def, cut', k']
            rfl
          refine hprep_of_vw s cut' hent hvwFull ?_
          rw [← hvw'] at hpost
          have hst : stripEmptyCodes k'.work =
              stripEmptyCodes (k.work ++ [.code (cfg.bodyNodes.drop 5), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) := by
            simp [k', stripEmptyCodes_append]
          simp only [nextCut, hw0, ↓reduceIte, hlnt']
          by_cases hiPos : 0 < i
          · rw [if_pos hiPos] at hpost ⊢
            rcases hpost with ⟨hnext, hinvP⟩
            simp only [Option.some.injEq, Prod.mk.injEq] at hnext
            rcases hnext with ⟨rfl, rfl⟩
            exact ⟨k', rfl, laneStateInv_of_strip hinvP hst rfl⟩
          · rw [if_neg hiPos, if_neg hlnt'] at hpost
            rw [if_neg hiPos]
            rcases hpost with ⟨hnext, hinvP⟩
            simp only [Option.some.injEq, Prod.mk.injEq] at hnext
            rcases hnext with ⟨rfl, rfl⟩
            exact ⟨k', rfl, fun vs => laneStateInv_of_strip (hinvP vs) hst rfl⟩
        | more p1 k1 =>
          simp only [visitWork] at hvw'
          rcases Option.bind_eq_some_iff.mp hvw' with ⟨a2, h2, hvw'⟩
          cases a2 with
          | cut p evt k =>
            simp only [pure, Option.pure_def, Option.some.injEq] at hvw'
            let k' : Cursor := { k with work := k.work ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
            let cut' : CutResult := ⟨p, some (evt, k')⟩
            have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterB1Wait i)) ⟨s, []⟩
                { pc with work := [], returned := none } = some cut' := by
              change visitWork (cfg.laneArgs oracle t)
                [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).drop 3),
                 .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] ⟨s, []⟩
                { pc with work := [], returned := none } = some cut'
              dsimp [scanSpecLoopBody, List.drop]
              dsimp only [p2Ctrl, s0] at hrun1 hcond1 hrun2 hcond2 hrunZ
              simp only [ctrl_0_2_0_6]
              rw [visitWork, visitNodes, visitNode]; simp only [hrun1, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hcond1, tile_scalar_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hrun2, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hcond2, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hrunZ, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              have h1'' : visitNodes (cfg.laneArgs oracle t) _ evZ { pc with work := [], returned := none } =
                  some (Advance.more p1 k1) := h1
              simp only [List.cons_append, List.nil_append] at h1''
              rw [h1'']; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              have h2'' : visitNodes (cfg.laneArgs oracle t) (cfg.bodyNodes.drop 5) p1 k1 = some (Advance.cut p evt k) := h2
              dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop] at h2''
              rw [h2'']
              simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind', pure, Option.pure_def, cut', k']
            refine hprep_of_vw s cut' hent hvwFull ?_
            rw [← hvw'] at hpost
            simp only [nextCut, hw0, ↓reduceIte, hlnt']
            by_cases hiPos : 0 < i
            · rw [if_pos hiPos] at hpost ⊢
              rcases hpost with ⟨hnext, hinvP⟩
              simp only [Option.some.injEq, Prod.mk.injEq] at hnext
              rcases hnext with ⟨rfl, rfl⟩
              exact ⟨k', rfl, hinvP⟩
            · rw [if_neg hiPos, if_neg hlnt'] at hpost
              rw [if_neg hiPos]
              rcases hpost with ⟨hnext, hinvP⟩
              simp only [Option.some.injEq, Prod.mk.injEq] at hnext
              rcases hnext with ⟨rfl, rfl⟩
              exact ⟨k', rfl, hinvP⟩
          | more p2 k2 =>
            have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterB1Wait i)) ⟨s, []⟩
                { pc with work := [], returned := none } = some cut := by
              change visitWork (cfg.laneArgs oracle t)
                [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).drop 3),
                 .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] ⟨s, []⟩
                { pc with work := [], returned := none } = some cut
              dsimp [scanSpecLoopBody, List.drop]
              dsimp only [p2Ctrl, s0] at hrun1 hcond1 hrun2 hcond2 hrunZ
              simp only [ctrl_0_2_0_6]
              rw [visitWork, visitNodes, visitNode]; simp only [hrun1, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hcond1, tile_scalar_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hrun2, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hcond2, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes, visitNode]; simp only [hrunZ, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              have h1'' : visitNodes (cfg.laneArgs oracle t) _ evZ { pc with work := [], returned := none } =
                  some (Advance.more p1 k1) := h1
              simp only [List.cons_append, List.nil_append] at h1''
              rw [h1'']; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              have h2'' : visitNodes (cfg.laneArgs oracle t) (cfg.bodyNodes.drop 5) p1 k1 = some (Advance.more p2 k2) := h2
              dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop] at h2''
              rw [h2'']
              simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
              dsimp only at hvw'
              exact hvw'
            refine hprep_of_vw s cut hent hvwFull ?_
            simp only [nextCut, hw0, ↓reduceIte, hlnt']
            by_cases hiPos : 0 < i
            · rw [if_pos hiPos] at hpost ⊢; exact ⟨rest, hpost.1, hpost.2⟩
            · rw [if_neg hiPos, if_neg hlnt'] at hpost; rw [if_neg hiPos]; exact ⟨rest, hpost.1, hpost.2⟩
    · -- `w ≠ 0`: skips Phase 2, `phase2Stages = 0`, hits `mkSyncSite (s + 20)`!
      have hwZeroB : wZeroB = Bool.false := by simp [wZeroB, hw0]
      have hp2Zero : phase2Stages cfg.nsplits cfg.numWarps (t / 32) i = 0 := by
        unfold phase2Stages; rw [if_neg hw0]
      have hwstep' : pc.warpStep = warpStepBeforeIter cfg.nsplits cfg.numWarps (t / 32) (i + 1) := by
        rw [hinv.warpStep]; simp [phaseWarpStep, warpStepBeforeIter, hp2Zero]
      obtain ⟨cut, rest, hvw, hnext, hinvB⟩ := visitWork_b2Sync (cfg := cfg) (x := x) (oracle := oracle)
        (ev := ev1) (pc := { pc with work := [], returned := none })
        ht hi hinv.wholeSimt hinv.notInvalid hinv.readLanes hinv.ctaPhase hwstep' rfl hiter1 hptgt1
      have hcond1 : ev1.state.regs .bool [] (p2Ctrl ++ "_condition") = some (Tile.scalar Bool.false) := by
        simp [ev1, s1, BlockState.setReg, hwZeroB]
      have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterB1Wait i)) ⟨s, []⟩
          { pc with work := [], returned := none } = some cut := by
        change visitWork (cfg.laneArgs oracle t)
          [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).drop 3),
           .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] ⟨s, []⟩
          { pc with work := [], returned := none } = some cut
        dsimp [scanSpecLoopBody, List.drop]
        dsimp only [p2Ctrl, s0] at hrun1 hcond1
        simp only [ctrl_0_2_0_6]
        rw [visitWork, visitNodes, visitNode]; simp only [hrun1, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
        rw [visitNodes, visitNode]; simp only [hcond1, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
        rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
        simp only [visitWork] at hvw
        rcases Option.bind_eq_some_iff.mp hvw with ⟨a2, h2, hvw⟩
        have h2'' : visitNodes (cfg.laneArgs oracle t) (cfg.bodyNodes.drop 5) ev1 { pc with work := [], returned := none } = some a2 := h2
        dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop] at h2''
        rw [h2'']
        simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
        exact hvw
      refine hprep_of_vw s cut hent hvwFull ?_
      simp only [nextCut, hw0, ↓reduceIte]
      exact ⟨rest, hnext, hinvB⟩
  | afterP2Load i =>
    obtain ⟨hi, hw0, hlnt, hiter, hnti, hptgt⟩ := hinv.regs
    have hent := cursor_enter_int_scalar (s := s) hinv.notInvalid hinv.returned
    let offP := i * cfg.numWarps + t % 32
    let s1 := s.setReg (siteReg (cfg.layout.siteBase + 12) "_result") .int [] (Tile.scalar (tileSum cfg.nsplits x offP))
    let s2 := s1.setReg (cfg.layout.proc ++ "val") .int [] (Tile.scalar (tileSum cfg.nsplits x offP))
    have hstep2 : stepPrefixCode
        [.assign .int [] (cfg.layout.proc ++ "val") (.ref .int [] (siteReg (cfg.layout.siteBase + 12) "_result"))]
        s1 = some s2 := by
      rw [stepPrefixCode_assign (by simp [evalOp, s1, BlockState.setReg]; rfl)]; rfl
    let ev2 : Prefix := ⟨s2, [.assign .int [] (cfg.layout.proc ++ "val")
      (.ref .int [] (siteReg (cfg.layout.siteBase + 12) "_result"))]⟩
    have hrun2 : Prefix.run (⟨s1, []⟩ : Prefix) _ = some ev2 := prefixRun_eq rfl hstep2
    have hiter2 : IterRegs cfg t i s2 := by
      apply iterRegs_setReg_of_ne
      · apply iterRegs_setReg_of_ne hiter
        · exact siteReg_ne_outSplits _ _
        · exact siteReg_ne_procNext _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
      · exact proc_ne_outSplits _ _
      · exact proc_ne_procNext _ _ _
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
    have hnti2 : s2.regs .int [] (cfg.layout.proc ++ "num_tiles_this_iter") =
        some (Tile.scalar ((min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps) : Nat) : Int)) := by
      have hne1 : cfg.layout.proc ++ "num_tiles_this_iter" ≠ cfg.layout.proc ++ "val" := proc_ne_of_ne _ (by decide)
      have hne2 : cfg.layout.proc ++ "num_tiles_this_iter" ≠ siteReg (cfg.layout.siteBase + 12) "_result" :=
        Ne.symm (siteReg_ne_proc _ _ _ _)
      simp [s2, s1, BlockState.setReg, hne1, hne2, hnti]
    have hval2 : s2.regs .int [] (cfg.layout.proc ++ "val") =
        some (Tile.scalar (phase2InitVec cfg.nsplits cfg.numWarps i x ⟨t % 32, Nat.mod_lt t (by decide)⟩)) := by
      have hok : t % 32 < cfg.numWarps ∧ t % 32 < cdiv cfg.nsplits 32 - i * cfg.numWarps := by
        have := iter_mul_lt_totalTiles hi; change t % 32 < min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps) at hlnt
        unfold ScanConfig.totalTiles at *; omega
      simp [s2, BlockState.setReg, phase2InitVec, hok.1, hok.2, offP]
    have hptgt2 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
        s2.regs .int [] (cfg.layout.proc ++ "prefix_target") =
          some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int))) := by
      intro hlt
      have hne1 : cfg.layout.proc ++ "prefix_target" ≠ cfg.layout.proc ++ "val" := proc_ne_of_ne _ (by decide)
      have hne2 : cfg.layout.proc ++ "prefix_target" ≠ siteReg (cfg.layout.siteBase + 12) "_result" :=
        Ne.symm (siteReg_ne_proc _ _ _ _)
      simp only [s2, s1, BlockState.setReg, hne1, hne2, ↓reduceIte]
      exact hptgt hlt
    obtain ⟨cut, rest, hvw, hpost⟩ := visitWork_p2AfterLd (cfg := cfg) (x := x) (oracle := oracle)
      (ev := ev2) (pc := { pc with work := [], returned := none })
      ht hi hw0 hfit horacle hinv.wholeSimt hinv.notInvalid hinv.readLanes hinv.ctaPhase
      hinv.warpStep rfl hiter2 hnti2 hval2 hptgt2
    have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterP2Load i)) ⟨s1, []⟩
        { pc with work := [], returned := none } = some cut := by
      dsimp only [phaseWork]
      simp only [ctrl_0_2_0_6]
      rw [visitWork, visitNodes, visitNode]; simp only [hrun2, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
      rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
      exact hvw
    refine hprep_of_vw s1 cut hent hvwFull ?_
    simp only [nextCut]
    by_cases hiPos : 0 < i
    · rw [if_pos hiPos] at hpost ⊢
      exact ⟨rest, hpost.1, hpost.2⟩
    · rw [if_neg hiPos, if_pos hlnt] at hpost
      rw [if_neg hiPos]
      exact ⟨rest, hpost.1, hpost.2⟩
  | afterP2Carry i =>
    obtain ⟨hi, hiPos, hw0, hiter, hnti, hpinc0, hptgt⟩ := hinv.regs
    have hent := cursor_enter_int_scalar (s := s) hinv.notInvalid hinv.returned
    let carryVal := cumTilePrefix cfg.nsplits x (i * cfg.numWarps - 1)
    let nt := min cfg.numWarps (cfg.totalTiles - i * cfg.numWarps)
    let pinc0 := windowSumInt (warpPrefixStages nt) (phase2InitVec cfg.nsplits cfg.numWarps i x)
      ⟨t % 32, Nat.mod_lt t (by decide)⟩
    let s1 := s.setReg (siteReg (cfg.layout.siteBase + 18) "_result") .int [] (Tile.scalar carryVal)
    let s2 := s1.setReg (cfg.layout.proc ++ "prefix_inclusive") .int [] (Tile.scalar (pinc0 + carryVal))
    have hstep2 : stepPrefixCode
        [.assign .int [] (cfg.layout.proc ++ "prefix_inclusive")
           (.add .int .nil (.ref .int [] (cfg.layout.proc ++ "prefix_inclusive"))
             (.ref .int [] (siteReg (cfg.layout.siteBase + 18) "_result")))] s1 = some s2 := by
      rw [stepPrefixCode_assign (v := Tile.scalar (pinc0 + carryVal)) (by
        have hne : cfg.layout.proc ++ "prefix_inclusive" ≠ siteReg (cfg.layout.siteBase + 18) "_result" :=
          Ne.symm (siteReg_ne_proc _ _ _ _)
        simp [evalOp, s1, BlockState.setReg, hne, hpinc0, pinc0, nt, ScanConfig.totalTiles, Tile.bop,
          NumericDType.add, -Tile.scalar_eta, Tile.scalar])]
      rfl
    let ev2 : Prefix := ⟨s2, [.assign .int [] (cfg.layout.proc ++ "prefix_inclusive")
      (.add .int .nil (.ref .int [] (cfg.layout.proc ++ "prefix_inclusive"))
        (.ref .int [] (siteReg (cfg.layout.siteBase + 18) "_result")))]⟩
    have hrun2 : Prefix.run (⟨s1, []⟩ : Prefix) _ = some ev2 := prefixRun_eq rfl hstep2
    have hiter2 : IterRegs cfg t i s2 := by
      apply iterRegs_setReg_of_ne
      · apply iterRegs_setReg_of_ne hiter
        · exact siteReg_ne_outSplits _ _
        · exact siteReg_ne_procNext _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
      · exact proc_ne_outSplits _ _
      · exact proc_ne_procNext _ _ _
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
    have hnti2 : s2.regs .int [] (cfg.layout.proc ++ "num_tiles_this_iter") = some (Tile.scalar (nt : Int)) := by
      have hne1 : cfg.layout.proc ++ "num_tiles_this_iter" ≠ cfg.layout.proc ++ "prefix_inclusive" :=
        proc_ne_of_ne _ (by decide)
      have hne2 : cfg.layout.proc ++ "num_tiles_this_iter" ≠ siteReg (cfg.layout.siteBase + 18) "_result" :=
        Ne.symm (siteReg_ne_proc _ _ _ _)
      simp [s2, s1, BlockState.setReg, hne1, hne2, hnti, nt]
    have hpinc2 : t % 32 < nt →
        s2.regs .int [] (cfg.layout.proc ++ "prefix_inclusive") =
          some (Tile.scalar (cumTilePrefix cfg.nsplits x (i * cfg.numWarps + t % 32))) := by
      intro hlnt
      have h2 := phase2_eq_cumTilePrefix cfg.nsplits cfg.numWarps i cfg.warpsPos cfg.warpsLe x
        ⟨t % 32, Nat.mod_lt t (by decide)⟩ hlnt
      simp only [s2, BlockState.setReg, ↓reduceIte]
      exact congrArg some (congrArg Tile.scalar (by simpa [pinc0, carryVal, hiPos, nt, ScanConfig.totalTiles] using h2))
    have hptgt2 : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) →
        s2.regs .int [] (cfg.layout.proc ++ "prefix_target") =
          some (Tile.scalar (∑ j ∈ Finset.range (t % 32), (x ((i * cfg.numWarps + t / 32) * 32 + j) : Int))) := by
      intro hlt
      have hne1 : cfg.layout.proc ++ "prefix_target" ≠ cfg.layout.proc ++ "prefix_inclusive" :=
        proc_ne_of_ne _ (by decide)
      have hne2 : cfg.layout.proc ++ "prefix_target" ≠ siteReg (cfg.layout.siteBase + 18) "_result" :=
        Ne.symm (siteReg_ne_proc _ _ _ _)
      simp only [s2, s1, BlockState.setReg, hne1, hne2, ↓reduceIte]
      exact hptgt hlt
    obtain ⟨cut, rest, hvw, hpost⟩ := visitWork_p2AfterCarry (cfg := cfg) (x := x) (oracle := oracle)
      (ev := ev2) (pc := { pc with work := [], returned := none })
      ht hi hw0 hinv.wholeSimt hinv.notInvalid hinv.readLanes hinv.ctaPhase
      hinv.warpStep rfl hiter2 hnti2 hpinc2 hptgt2
    have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterP2Carry i)) ⟨s1, []⟩
        { pc with work := [], returned := none } = some cut := by
      dsimp only [phaseWork]
      simp only [ctrl_0_2_0_6]
      rw [visitWork, visitNodes, visitNode]; simp only [hrun2, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
      rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
      exact hvw
    refine hprep_of_vw s1 cut hent hvwFull ?_
    simp only [nextCut]
    split_ifs at hpost ⊢
    · exact ⟨rest, hpost.1, hpost.2⟩
    · exact ⟨rest, hpost.1, hpost.2⟩
  | afterP2Store i =>
    obtain ⟨hi, hiter, hptgt⟩ := hinv.regs
    have hent := cursor_enter_none (s := s) hinv.notInvalid hinv.returned
    obtain ⟨cut, rest, hvw, hnext, hinvB⟩ := visitWork_b2Sync (cfg := cfg) (x := x) (oracle := oracle)
      (ev := ⟨s, []⟩) (pc := { pc with work := [], returned := none })
      ht hi hinv.wholeSimt hinv.notInvalid hinv.readLanes hinv.ctaPhase hinv.warpStep rfl hiter hptgt
    exact hprep_of_vw s cut hent hvw ⟨rest, hnext, hinvB⟩
  | beforeB2Wait i =>
    obtain ⟨hi, hiter, hptgt⟩ := hinv.regs
    have hent := cursor_enter_none (s := s) hinv.notInvalid hinv.returned
    let rest : Cursor :=
      { pc with
        returned := none,
        work := [.code (cfg.bodyNodes.drop 6), .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
    let cut : CutResult := ⟨⟨s, []⟩, some (syncWaitGroup cfg (2 * i + 2), rest)⟩
    refine hprep_of_vw s cut hent (by simp [phaseWork, visitWork, cut, rest]) ⟨rest, rfl, fun vs => ?_⟩
    rw [cursor_resume_readLane_none rfl]
    exact ⟨by dsimp only [rest, stripEmptyCodes, phaseWork, ScanConfig.bodyNodes, ScanConfig.layout]; cases hcfg : cfg.hasInputOff <;> simp [scanSpecLoopBody, isEmptyCode, hcfg],
      hinv.wholeSimt, hinv.notInvalid, hinv.readLanes, hinv.ctaPhase, hinv.warpStep, rfl, ⟨hi, hiter, hptgt⟩⟩
  | afterB2Wait i =>
    obtain ⟨hi, hiter, hptgt⟩ := hinv.regs
    have hent := cursor_enter_none (s := s) hinv.notInvalid hinv.returned
    let L := cfg.layout
    let s0 := L.siteBase
    let p3Ctrl := L.ctrl ++ "_0_2_0_8"
    let w := t / 32
    let l := t % 32
    let wtid := i * cfg.numWarps + w
    let tstart := wtid * 32
    let vl := min 32 (cfg.nsplits - tstart)
    let vlInt : Int := min 32 ((cfg.nsplits : Int) - (tstart : Int))
    let lLtB : Bool := decide ((l : Int) < vlInt)
    let s1 := s.setReg (p3Ctrl ++ "_condition") .bool [] (Tile.scalar lLtB)
    have hstep1 : stepPrefixCode
        [.assign .bool [] (p3Ctrl ++ "_condition")
           (.lt .int .nil (.castNatToInt (.ref .nat [] (L.proc ++ "lane_id")))
             (.ref .int [] (L.proc ++ "valid_len")))] s = some s1 := by
      rw [stepPrefixCode_assign (v := Tile.scalar lLtB) (by
        have hlEq : (decide ((t % 32 : Int) < 32) &&
            decide ((t % 32 : Int) < (cfg.nsplits : Int) - ((i : Int) * (cfg.numWarps : Int) + (t / 32 : Int)) * 32)) = lLtB := by
          simp only [lLtB, l, vlInt, tstart, wtid, w]
          by_cases h1 : (t % 32 : Int) < min 32 ((cfg.nsplits : Int) - ((i * cfg.numWarps + t / 32) * 32 : Nat)) <;> simp at h1 ⊢ <;> omega
        simp [evalOp, L, hiter.1.2.2.1, hiter.2.2.2.2, Tile.bop,
          Tile.cop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, hlEq])]
      rfl
    let ev1 : Prefix := ⟨s1, [.assign .bool [] (p3Ctrl ++ "_condition")
      (.lt .int .nil (.castNatToInt (.ref .nat [] (L.proc ++ "lane_id")))
        (.ref .int [] (L.proc ++ "valid_len")))]⟩
    have hrun1 : Prefix.run (⟨s, []⟩ : Prefix) _ = some ev1 := prefixRun_eq rfl hstep1
    have hiter1 : IterRegs cfg t i s1 := by
      apply iterRegs_setReg_of_ne hiter
      · exact ctrl_ne_outSplits _ _ (ctrl_startsWith2 cfg _ _)
      · exact ctrl_ne_procNext _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
    by_cases hlvl : l < vl
    · have hlLtB : lLtB = Bool.true := by simp [lLtB, vlInt, vl]; omega
      let wtPosB : Bool := decide ((wtid : Int) > 0)
      let s2 := s1.setReg (p3Ctrl ++ "_0_0_condition") .bool [] (Tile.scalar wtPosB)
      have hstep2 : stepPrefixCode
          [.assign .bool [] (p3Ctrl ++ "_0_0_condition")
             (.gt .int .nil (.ref .int [] (L.proc ++ "warp_task_id")) (.constInt 0))] s1 = some s2 := by
        rw [stepPrefixCode_assign (v := Tile.scalar wtPosB) (by
          have hwtEq : decide (0 < (i : Int) * (cfg.numWarps : Int) + (t / 32 : Int)) = wtPosB := by
            simp only [wtPosB, wtid, w]; apply decide_eq_decide.mpr; omega
          simp [evalOp, L, hiter1.2.2.1, Tile.bop,
            Tile.cop, ComparableDType.gt, -Tile.scalar_eta, Tile.scalar, hwtEq])]
        rfl
      let ev2 : Prefix := ⟨s2, ev1.code ++ [.assign .bool [] (p3Ctrl ++ "_0_0_condition")
        (.gt .int .nil (.ref .int [] (L.proc ++ "warp_task_id")) (.constInt 0))]⟩
      have hrun2 : Prefix.run ev1 _ = some ev2 := prefixRun_eq rfl hstep2
      have hiter2 : IterRegs cfg t i s2 := by
        apply iterRegs_setReg_of_ne hiter1
        · exact ctrl_ne_outSplits _ _ (ctrl_startsWith2 cfg _ _)
        · exact ctrl_ne_procNext _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
        · exact ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _
      have hptgt2 : s2.regs .int [] (L.proc ++ "prefix_target") =
          some (Tile.scalar (∑ j ∈ Finset.range l, (x (tstart + j) : Int))) := by
        have hne1 : L.proc ++ "prefix_target" ≠ p3Ctrl ++ "_0_0_condition" :=
          Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
        have hne2 : L.proc ++ "prefix_target" ≠ p3Ctrl ++ "_condition" :=
          Ne.symm (ctrl_ne_proc _ _ (ctrl_startsWith2 cfg _ _) _)
        simp only [s2, s1, BlockState.setReg, hne1, hne2, ↓reduceIte]
        exact hptgt hlvl
      by_cases hwtPos : 0 < wtid
      · have hwtPosB : wtPosB = Bool.true := by simp [wtPosB]; omega
        let s3 := s2.setReg (siteReg (s0 + 21) "_arg0") .ptr [] (Tile.scalar (cfg.psum, wtid - 1))
        have hstep3 : stepPrefixCode
            [.assign .ptr [] (siteReg (s0 + 21) "_arg0")
               (.ptrAdd .nil (.ptrBase cfg.psum)
                 (.castIntToNat (.sub .int .nil (.ref .int [] (L.proc ++ "warp_task_id")) (.constInt 1))))]
            s2 = some s3 := by
          rw [stepPrefixCode_assign (v := Tile.scalar (cfg.psum, wtid - 1)) (by
            have hcast : ((i : Int) * (cfg.numWarps : Int) + (t / 32 : Int) - 1).toNat = wtid - 1 := by
              dsimp [wtid, w]; omega
            simp [evalOp, L, hiter2.2.2.1, Tile.bop, tile_ptrAdd_raw0,
              NumericDType.sub, -Tile.scalar_eta, Tile.scalar, hcast])]
          rfl
        let ev3 : Prefix := ⟨s3, ev2.code ++ [.assign .ptr [] (siteReg (s0 + 21) "_arg0")
          (.ptrAdd .nil (.ptrBase cfg.psum)
            (.castIntToNat (.sub .int .nil (.ref .int [] (L.proc ++ "warp_task_id")) (.constInt 1))))]⟩
        have hrun3 : Prefix.run ev2 _ = some ev3 := prefixRun_eq rfl hstep3
        let pc0 : Cursor := { pc with work := [], returned := none }
        have hlsLd := lowerSite_load (cfg := cfg) (oracle := oracle) (t := t) (pc := pc0)
          (state := s3) (id := s0 + 21) (st := cfg.storage) (r := cfg.psum) (off := wtid - 1)
          (by simp [s3, BlockState.setReg])
        rw [cfg.psumGlobal] at hlsLd
        change lowerSite (cfg.laneArgs oracle t) pc0 s3 (mkLoadSite (s0 + 21) cfg.storage) =
          some (pc0, [.emit (loadSiteGroup (s0 + 21) (cfg.psumAddr (wtid - 1)))]) at hlsLd
        have hiter3 : IterRegs cfg t i s3 := by
          apply iterRegs_setReg_of_ne hiter2
          · exact siteReg_ne_outSplits _ _
          · exact siteReg_ne_procNext _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
          · exact siteReg_ne_proc _ _ _ _
        let rest : Cursor :=
          { pc0 with work :=
            ((([] ++ [.code [.code [.assign .int [] (L.proc ++ "prefix_target")
                (.add .int .nil (.ref .int [] (L.proc ++ "prefix_target")) (.ref .int [] (siteReg (s0 + 21) "_result")))]]]) ++
              [.code (match cfg.bodyNodes.drop 6 with | _ :: .branch _ y _ :: _ => y.drop 2 | _ => [])]) ++
              [.code []]) ++
              [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
        let cut : CutResult := ⟨ev3, some (loadSiteGroup (s0 + 21) (cfg.psumAddr (wtid - 1)), rest)⟩
        have hvw : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterB2Wait i)) ⟨s, []⟩ pc0 = some cut := by
          have hcond1 : ev1.state.regs .bool [] (p3Ctrl ++ "_condition") = some (Tile.scalar Bool.true) := by
            simp [ev1, s1, BlockState.setReg, hlLtB]
          have hcond2 : ev2.state.regs .bool [] (p3Ctrl ++ "_0_0_condition") = some (Tile.scalar Bool.true) := by
            simp [ev2, s2, BlockState.setReg, hwtPosB]
          change visitWork (cfg.laneArgs oracle t)
            [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).drop 6),
             .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] ⟨s, []⟩ pc0 = some cut
          dsimp [scanSpecLoopBody, List.drop]
          dsimp only [p3Ctrl, s0] at hrun1 hcond1 hrun2 hcond2 hrun3 hlsLd
          simp [ctrl_0_2_0_8, visitWork, visitNodes, visitNode, hrun1, hcond1, hrun2, hcond2, hrun3, ev3, hlsLd, visitSite, cut, rest]
          dsimp only [ScanConfig.bodyNodes, scanSpecLoopBody, List.drop]
          simp [ctrl_0_2_0_8, s0, L]
        refine hprep_of_vw s cut hent hvw ?_
        have hlvl' : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) := hlvl
        have hwtPos' : 0 < i * cfg.numWarps + t / 32 := hwtPos
        simp only [nextCut, hlvl', ↓reduceIte, hwtPos']
        refine ⟨rest, rfl, ?_⟩
        have hrlR : rest.readLanes = [] := hinv.readLanes
        rw [cursor_resume_loadSiteGroup hrlR]
        refine ⟨?_, hinv.wholeSimt, hinv.notInvalid, rfl, hinv.ctaPhase, hinv.warpStep, rfl,
          ⟨hi, hlvl, hwtPos, hiter3, ?_⟩⟩
        · simp [rest, stripEmptyCodes, isEmptyCode, phaseWork, ScanConfig.bodyNodes, scanSpecLoopBody, L, s0]
        · have hne : cfg.layout.proc ++ "prefix_target" ≠ siteReg (s0 + 21) "_arg0" := Ne.symm (siteReg_ne_proc _ _ _ _)
          simpa [cut, ev3, s3, L, BlockState.setReg, hne] using hptgt2
      · -- `wtid = 0`: skips carry load, goes straight to `p3StoreNodes`!
        have hwtZero : wtid = 0 := by omega
        have hwtPosB : wtPosB = Bool.false := by simp [wtPosB, hwtZero]
        have hptgtExcl : s2.regs .int [] (L.proc ++ "prefix_target") =
            some (Tile.scalar (Route.exclScan x (tstart + l) : Int)) := by
          rw [hptgt2]; congr 1; congr 1
          have h3 := phase3_eq_exclScan cfg.nsplits x 0 ⟨l, Nat.mod_lt t (by decide)⟩
            (by simpa [vl, tstart, hwtZero] using hlvl)
          simpa [hwtZero, tstart] using h3
        obtain ⟨cut, rest, hvw, hnext, hinvP⟩ := visitWork_p3Store (cfg := cfg) (x := x) (oracle := oracle)
          (ev := ev2) (pc := { pc with work := [], returned := none })
          ht hi hinv.wholeSimt hinv.notInvalid hinv.readLanes hinv.ctaPhase hinv.warpStep rfl hiter2 hptgtExcl
        have hcond1 : ev1.state.regs .bool [] (p3Ctrl ++ "_condition") = some (Tile.scalar Bool.true) := by
          simp [ev1, s1, BlockState.setReg, hlLtB]
        have hcond2 : ev2.state.regs .bool [] (p3Ctrl ++ "_0_0_condition") = some (Tile.scalar Bool.false) := by
          simp [ev2, s2, BlockState.setReg, hwtPosB]
        have hlvl' : t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32) := hlvl
        have hwtPos' : ¬ (0 < i * cfg.numWarps + t / 32) := hwtPos
        have hvw' := hvw
        simp only [visitWork] at hvw'
        rcases Option.bind_eq_some_iff.mp hvw' with ⟨a1, h1, hvw'⟩
        cases a1 with
        | cut p evt k =>
          simp only [pure, Option.pure_def, Option.some.injEq] at hvw'
          let k' : Cursor := { k with work := (k.work ++ [.code []]) ++
            [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] }
          let cut' : CutResult := ⟨p, some (evt, k')⟩
          have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterB2Wait i)) ⟨s, []⟩
              { pc with work := [], returned := none } = some cut' := by
            change visitWork (cfg.laneArgs oracle t)
              [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).drop 6),
               .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] ⟨s, []⟩
              { pc with work := [], returned := none } = some cut'
            dsimp [scanSpecLoopBody, List.drop]
            dsimp only [p3Ctrl, s0] at hrun1 hcond1 hrun2 hcond2
            simp only [ctrl_0_2_0_8]
            rw [visitWork, visitNodes, visitNode]; simp only [hrun1, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcond1, tile_scalar_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hrun2, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcond2, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            have h1'' : visitNodes (cfg.laneArgs oracle t) _ ev2 { pc with work := [], returned := none } =
                some (Advance.cut p evt k) := h1
            rw [h1'']
            simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind', pure, Option.pure_def, cut', k']
          refine hprep_of_vw s cut' hent hvwFull ?_
          rw [← hvw'] at hnext hinvP
          simp only [Option.some.injEq, Prod.mk.injEq] at hnext
          rcases hnext with ⟨rfl, rfl⟩
          have hst : stripEmptyCodes k'.work =
              stripEmptyCodes (k.work ++ [.iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes]) := by
            simp [k', stripEmptyCodes_append, stripEmptyCodes, isEmptyCode]
          simp only [nextCut, hlvl', ↓reduceIte, hwtPos']
          exact ⟨k', rfl, fun vs => laneStateInv_of_strip (hinvP vs) hst rfl⟩
        | more p1 k1 =>
          have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterB2Wait i)) ⟨s, []⟩
              { pc with work := [], returned := none } = some cut := by
            change visitWork (cfg.laneArgs oracle t)
              [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).drop 6),
               .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] ⟨s, []⟩
              { pc with work := [], returned := none } = some cut
            dsimp [scanSpecLoopBody, List.drop]
            dsimp only [p3Ctrl, s0] at hrun1 hcond1 hrun2 hcond2
            simp only [ctrl_0_2_0_8]
            rw [visitWork, visitNodes, visitNode]; simp only [hrun1, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcond1, tile_scalar_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hrun2, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes, visitNode]; simp only [hcond2, tile_scalar_false, Bool.false_eq_true, ↓reduceIte, opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            rw [visitNodes]; simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            have h1'' : visitNodes (cfg.laneArgs oracle t) _ ev2 { pc with work := [], returned := none } =
                some (Advance.more p1 k1) := h1
            rw [h1'']
            simp only [opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
            exact hvw'
          refine hprep_of_vw s cut hent hvwFull ?_
          simp only [nextCut, hlvl', ↓reduceIte, hwtPos']
          exact ⟨rest, hnext, hinvP⟩
    · -- `vl ≤ l`: skips Phase 3 completely, enters iteration `i + 1` via `visitWork_enterIter`!
      have hlLtB : lLtB = Bool.false := by simp [lLtB, vlInt, vl]; omega
      obtain ⟨cut, hvw, hpost⟩ := visitWork_enterIter (cfg := cfg) (x := x) (oracle := oracle)
        (i := i + 1) (ev := ev1) (pc := { pc with work := [], returned := none })
        ht hfit horacle hinv.wholeSimt hinv.notInvalid hinv.readLanes
        (by rw [hinv.ctaPhase]; simp [LanePhase.arrivals]; omega) hinv.warpStep rfl hiter1.1
      have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterB2Wait i)) ⟨s, []⟩
          { pc with work := [], returned := none } = some cut := by
        have hcond1 : ev1.state.regs .bool [] (p3Ctrl ++ "_condition") = some (Tile.scalar Bool.false) := by
          simp [ev1, s1, BlockState.setReg, hlLtB]
        change visitWork (cfg.laneArgs oracle t)
          [.code ((scanSpecLoopBody L cfg.loc cfg.psum cfg.numWarps cfg.storage).drop 6),
           .iterations (iterBindingsFrom cfg (i + 1)) cfg.bodyNodes] ⟨s, []⟩
          { pc with work := [], returned := none } = some cut
        dsimp [scanSpecLoopBody, List.drop]
        dsimp only [p3Ctrl, s0] at hrun1 hcond1
        simp only [ctrl_0_2_0_8, visitWork, visitNodes, visitNode, hrun1, hcond1,
          tile_scalar_false, Bool.false_eq_true, ↓reduceIte,
          opt_bind_some, opt_bind_some', opt_pure_bind, opt_pure_bind']
        simpa only [visitWork, pure, Option.pure_def] using hvw
      refine hprep_of_vw s cut hent hvwFull ?_
      have hlvl' : ¬ (t % 32 < min 32 (cfg.nsplits - (i * cfg.numWarps + t / 32) * 32)) := hlvl
      simp only [nextCut, hlvl', ↓reduceIte]
      exact hpost
  | afterP3Carry i =>
    obtain ⟨hi, hlvl, hwtPos, hiter, hptgt⟩ := hinv.regs
    have hent := cursor_enter_int_scalar (s := s) hinv.notInvalid hinv.returned
    let wtid := i * cfg.numWarps + t / 32
    let tstart := wtid * 32
    let carryVal := cumTilePrefix cfg.nsplits x (wtid - 1)
    let localSum : Int := ∑ j ∈ Finset.range (t % 32), (x (tstart + j) : Int)
    let s1 := s.setReg (siteReg (cfg.layout.siteBase + 21) "_result") .int [] (Tile.scalar carryVal)
    let s2 := s1.setReg (cfg.layout.proc ++ "prefix_target") .int [] (Tile.scalar (localSum + carryVal))
    have hstep2 : stepPrefixCode
        [.assign .int [] (cfg.layout.proc ++ "prefix_target")
           (.add .int .nil (.ref .int [] (cfg.layout.proc ++ "prefix_target"))
             (.ref .int [] (siteReg (cfg.layout.siteBase + 21) "_result")))] s1 = some s2 := by
      rw [stepPrefixCode_assign (v := Tile.scalar (localSum + carryVal)) (by
        have hne : cfg.layout.proc ++ "prefix_target" ≠ siteReg (cfg.layout.siteBase + 21) "_result" :=
          Ne.symm (siteReg_ne_proc _ _ _ _)
        simp [evalOp, s1, BlockState.setReg, hne, hptgt, localSum, tstart, wtid, Tile.bop,
          NumericDType.add, -Tile.scalar_eta, Tile.scalar])]
      rfl
    let ev2 : Prefix := ⟨s2, [.assign .int [] (cfg.layout.proc ++ "prefix_target")
      (.add .int .nil (.ref .int [] (cfg.layout.proc ++ "prefix_target"))
        (.ref .int [] (siteReg (cfg.layout.siteBase + 21) "_result")))]⟩
    have hrun2 : Prefix.run (⟨s1, []⟩ : Prefix) _ = some ev2 := prefixRun_eq rfl hstep2
    have hiter2 : IterRegs cfg t i s2 := by
      apply iterRegs_setReg_of_ne
      · apply iterRegs_setReg_of_ne hiter
        · exact siteReg_ne_outSplits _ _
        · exact siteReg_ne_procNext _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
        · exact siteReg_ne_proc _ _ _ _
      · exact proc_ne_outSplits _ _
      · exact proc_ne_procNext _ _ _
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
      · exact proc_ne_of_ne _ (by decide)
    have hptgt2 : s2.regs .int [] (cfg.layout.proc ++ "prefix_target") =
        some (Tile.scalar (Route.exclScan x (tstart + t % 32) : Int)) := by
      have h3 := phase3_eq_exclScan cfg.nsplits x wtid ⟨t % 32, Nat.mod_lt t (by decide)⟩ (by omega)
      have hwtPos' : 0 < wtid := hwtPos
      simp only [s2, BlockState.setReg, ↓reduceIte]
      exact congrArg some (congrArg Tile.scalar (by simpa [localSum, carryVal, hwtPos', tstart] using h3))
    obtain ⟨cut, rest, hvw, hnext, hinvP⟩ := visitWork_p3Store (cfg := cfg) (x := x) (oracle := oracle)
      (ev := ev2) (pc := { pc with work := [], returned := none })
      ht hi hinv.wholeSimt hinv.notInvalid hinv.readLanes hinv.ctaPhase hinv.warpStep rfl hiter2 hptgt2
    have hvwFull : visitWork (cfg.laneArgs oracle t) (phaseWork cfg (.afterP3Carry i)) ⟨s1, []⟩
        { pc with work := [], returned := none } = some cut := by
      simp only [phaseWork, visitWork, visitNodes, visitNode, hrun2, Option.bind_some]
      exact hvw
    exact hprep_of_vw s1 cut hent hvwFull ⟨rest, hnext, hinvP⟩
  | afterP3Store i =>
    obtain ⟨hi, hbase⟩ := hinv.regs
    have hent := cursor_enter_none (s := s) hinv.notInvalid hinv.returned
    obtain ⟨cut, hvw, hpost⟩ := visitWork_enterIter (cfg := cfg) (x := x) (oracle := oracle)
      (i := i + 1) (ev := ⟨s, []⟩) (pc := { pc with work := [], returned := none })
      ht hfit horacle hinv.wholeSimt hinv.notInvalid hinv.readLanes
      (by rw [hinv.ctaPhase]; simp [LanePhase.arrivals]; omega) hinv.warpStep rfl hbase
    exact hprep_of_vw s cut hent hvw hpost

#axiomsClean lane_prepare_cut
#axiomsClean prepare_noMem
#axiomsClean resume_worksNoMem
#axiomsClean stmtsFoot_empty_of_noMem

end VeriTile.Bench.AllToAllVdev2DOffset.ScanIter
