import bench.tilelang.examples.softmax.RealCorrect
import bench.examples.SoftmaxStable.RealCorrect
import bench.examples.OnlineSoftmax.RealCorrect
import VeriTile.Equiv.CrossFrontend
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # K-L.7 (#234): Cross-Frontend Equivalence — Softmax Pairs (Triton ≡ TileLang)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` on the shared `AlgKernel` /
`BlockState` base for the two K-L.4 softmax pairs (all four forms) between the
unmodified Triton kernels under `bench/examples/{SoftmaxStable,OnlineSoftmax}/`
(projected via public `tritonProjection`) and the unmodified quoted TileLang `Program`s
under `bench/tilelang/examples/softmax/` (evaluated via the pin-guarded `Softmax.runCTA`
model, which accepts only the pinned `Shape.bound` / `Shape.onlineBody` bound form via
`Program.bind`, `Program.tileOps`, and signed A5.5 `reduceLibrary`, rejecting any unpinned
quotation with `none`):

1. **SoftmaxStable:**
   - `(SoftmaxStableCorrect.stableIO B).kernel` ≡ `Softmax.stableKernel` (`softmaxStable_crossFrontend_equiv`)
   - `(SoftmaxStableCorrect.naiveIO B).kernel` ≡ `Softmax.naiveKernel` (`softmaxNaive_crossFrontend_equiv`)
2. **OnlineSoftmax:**
   - `(OnlineSoftmax.batchSoftmaxIO B).kernel` ≡ `Softmax.batchKernel` (`batchSoftmax_crossFrontend_equiv`)
   - `(OnlineSoftmax.onlineSoftmaxIO B).kernel` ≡ `Softmax.onlineKernel` (`onlineSoftmax_crossFrontend_equiv`)

**Pin-guarded model rule (`#2312` B1(a)):** `tilelangSoftmaxFrontend` delegates to the
landed K-L.4 `VeriTile.Bench.TileLang.Examples.Softmax.runCTA` model, which accepts only
the pinned `Shape.bound` (including `Shape.onlineBody`) bound form and then runs the
K-L.4 model over signed A5.5 `reduceLibrary`. Any quotation change that does not match
the pin fails to resolve (`none`); moving the quotation and the pin together changes the
pinned program being modeled.
-/

namespace VeriTile.Bench.Equiv.Examples.Softmax

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton VeriTile.Triton.TiledSoftmax
open VeriTile.Bench.TileLang.Examples.Softmax

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Section 1: Pin-Guarded TileLang Softmax Frontend & Memory Bridge -/

/-- Lift a `BlockState` (`.real` channel) into a rank-0 `DistState` for TileLang softmax.
Global `"X"` holds `.fp32` values from `"x"`; `"Consts"[0]` supplies exact `log₂(e)`;
`"Consts"[1]` supplies the `-∞` seed (`⊥`); `"Out"` holds the non-float sentinel
`.of .nat 0` so projection back to `BlockState` updates only cells written by TileLang. -/
def liftSoftmaxDist (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨"X"⟩ then floatCell .fp32 (some (s.readMem ⟨"x"⟩ p.offset))
        else if p.region = ⟨"Consts"⟩ ∧ p.offset = 0 then floatCell .fp32 (some log2e)
        else if p.region = ⟨"Consts"⟩ ∧ p.offset = 1 then floatCell .fp32 ⊥
        else .of .nat 0
      else .of .nat 0 }

/-- Project rank-0 `Out` cells written by TileLang back onto `"y"` in `BlockState`. -/
def projectSoftmaxDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"y"⟩ then
        match σ'.cell ⟨.global 0, ⟨"Out"⟩, o⟩ with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

private theorem liftSoftmaxDist_numRanks (s : BlockState) :
    0 < (liftSoftmaxDist s).numRanks := by
  simp [liftSoftmaxDist, DistState.single]

private theorem liftSoftmaxDist_input (i B : Nat) (s : BlockState) :
    Input i (liftSoftmaxDist s) (fun j : Fin B => s.readMem ⟨"x"⟩ (i * B + j.val)) where
  row j := by simp [liftSoftmaxDist, globalCell]
  scale := by
    simp [liftSoftmaxDist, constant, show (⟨"Consts"⟩ : RegionName) ≠ ⟨"X"⟩ by decide]

private theorem liftSoftmaxDist_seed (s : BlockState) :
    Seed (liftSoftmaxDist s) := by
  simp [Seed, liftSoftmaxDist, constant, show (⟨"Consts"⟩ : RegionName) ≠ ⟨"X"⟩ by decide]

private theorem liftSoftmaxDist_out (s : BlockState) (o : Nat) :
    (liftSoftmaxDist s).cell ⟨.global 0, ⟨"Out"⟩, o⟩ = .of .nat 0 := by
  simp [liftSoftmaxDist,
    show (⟨"Out"⟩ : RegionName) ≠ ⟨"X"⟩ by decide,
    show (⟨"Out"⟩ : RegionName) ≠ ⟨"Consts"⟩ by decide]

/-- Pin-guarded single-CTA TileLang softmax frontend: delegates to the landed
`Softmax.runCTA f .triv M B` model at CTA `i = s.pids 0`, accepting only the pinned
`Shape.bound` (including `Shape.onlineBody`) bound form and rejecting any unpinned
quotation with `none`. -/
def tilelangSoftmaxFrontend (f : Form) (M B : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩]
  outputs _ := [⟨"y"⟩]
  run p _ s := (runCTA f .triv M B (s.pids 0) (liftSoftmaxDist s) p).map (projectSoftmaxDist s)

private theorem evalOpR_floatToInt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

private def failBody : List Stmt :=
  [.assign .int [] "__oob" (.floatToInt none .real 32 (.const 0))]

private theorem stepStmtsR_failBody (R : RoundingModel) (s : BlockState) :
    stepStmtsR R failBody s = none := by
  simp [failBody, stepStmtsR, stepStmtR, evalOpR_floatToInt_none]

/-- Guarded `.real` `AlgKernel` for TileLang softmax (`pid < M` stores `naiveSoftmaxMath`
into `y[pid*B .. pid*B + B - 1]`; `pid ≥ M` fails unconditionally, matching `Softmax.runCTA`). -/
def tilelangSoftmaxAlg (M B : Nat) : AlgKernel :=
  let offs : Op .nat [B] :=
    .add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat B)) (.arange B)
  let e : Op .real [B] := .exp (.load .real (.region ⟨"x"⟩ offs) .none)
  ⟨[⟨"x"⟩], [⟨"y"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat M))
      [.store .real [B]
        (.region ⟨"y"⟩ offs)
        (.div .real .scalarR e (@Op.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false e))
        .none]
      failBody]⟩

private theorem foldl_writeMem_hit {α : Type} (outReg : RegionName)
    (off : α → Nat) (val : α → ℝ) (hinj : Function.Injective off)
    (l : List α) (s : BlockState) (x : α) (hx : x ∈ l) :
    (l.foldl (fun acc k => acc.writeMem outReg (off k) (val k)) s).mem outReg (off x) =
      MemCell.real (val x) := by
  induction l generalizing s with
  | nil => cases hx
  | cons hd tl ih =>
    rw [List.foldl_cons]
    by_cases hmem : x ∈ tl
    · exact ih _ hmem
    · have heq : x = hd := (List.mem_cons.mp hx).resolve_right hmem
      subst heq
      have hnot : ∀ k ∈ tl, off k ≠ off x := fun k hk hEq => hmem (hinj hEq ▸ hk)
      suffices ∀ (m : List α) (a : BlockState), (∀ k ∈ m, off k ≠ off x) →
          (m.foldl (fun acc k => acc.writeMem outReg (off k) (val k)) a).mem outReg (off x) =
            a.mem outReg (off x) by
        rw [this tl _ hnot, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
      intro m
      induction m with
      | nil => intro a _; rfl
      | cons y ys ihy =>
        intro a hny
        rw [List.foldl_cons, ihy _ (fun k hk => hny k (List.mem_cons_of_mem y hk)),
            BlockState.writeMem_mem, if_neg (fun h => hny y List.mem_cons_self h.2.symm)]

private theorem foldl_writeMem_miss {α : Type} (outReg : RegionName)
    (off : α → Nat) (val : α → ℝ) (l : List α) (s : BlockState)
    (r : RegionName) (o : Nat) (hmiss : ∀ k ∈ l, ¬ (r = outReg ∧ o = off k)) :
    (l.foldl (fun acc k => acc.writeMem outReg (off k) (val k)) s).mem r o = s.mem r o := by
  induction l generalizing s with
  | nil => rfl
  | cons hd tl ih =>
    rw [List.foldl_cons, ih _ (fun k hk => hmiss k (List.mem_cons_of_mem hd hk)),
        BlockState.writeMem_mem, if_neg (hmiss hd List.mem_cons_self)]

private theorem foldl_writeMem_row_eq (s : BlockState) (outReg : RegionName)
    (B : Nat) (base : Nat) (f : Fin B → ℝ) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) => acc.writeMem outReg (base + i.1.val) (f i.1)) s).mem =
      fun r o =>
        if h : r = outReg ∧ base ≤ o ∧ o < base + B then
          MemCell.real (f ⟨o - base, by omega⟩)
        else s.mem r o := by
  have hinj : Function.Injective (fun idx : TileIndex [B] => base + idx.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    exact Prod.ext (Fin.ext (Nat.add_left_cancel hab)) rfl
  funext r o
  by_cases h : r = outReg ∧ base ≤ o ∧ o < base + B
  · rcases h with ⟨rfl, hge, hlt⟩
    rw [dif_pos ⟨rfl, hge, hlt⟩]
    let j : Fin B := ⟨o - base, by omega⟩
    have ho : base + j.val = o := by dsimp [j]; omega
    have hhit := foldl_writeMem_hit r (fun idx : TileIndex [B] => base + idx.1.val)
      (fun idx : TileIndex [B] => f idx.1) hinj _ s (j, PUnit.unit)
      (TileShape.mem_allIndices [B] (j, PUnit.unit))
    simpa [ho, j] using hhit
  · rw [dif_neg h]
    exact foldl_writeMem_miss outReg (fun idx : TileIndex [B] => base + idx.1.val)
      (fun idx : TileIndex [B] => f idx.1) _ s r o
      (fun idx _ ⟨hr, ho⟩ => by
        dsimp only at ho
        exact h ⟨hr, by omega, by omega⟩)

private theorem evalOpR_reduceSum_vec (R : RoundingModel) {B : Nat}
    (e : Op .real [B]) (s : BlockState) :
    @evalOpR .real [] R (@Op.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false e) s =
      (evalOpR R e s).bind (fun v => some (@Tile.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false v)) := by
  conv_lhs => unfold evalOpR
  rfl

theorem tilelangSoftmaxAlg_execR_inBounds (R : RoundingModel) (M B : Nat)
    (s : BlockState) (hpid : s.pids 0 < M) :
    ∃ f, execR R (tilelangSoftmaxAlg M B) s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
            ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
  refine ⟨(TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) => acc.writeMem ⟨"y"⟩ (s.pids 0 * B + i.1.val)
        (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)) i.1)) s, ?_, ?_⟩
  · simp only [tilelangSoftmaxAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div,
      BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, BlockState.writeMem,
      bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte]
    rw [evalOpR_reduceSum_vec]
    simp only [evalOpR, Tile.bop, Tile.uop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.mul, Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      bind, pure, Option.bind]
    simp [Region.cast, FloatDType.storeValue, FloatDType.ofReal,
      WithBot.realExp, WithBot.realDiv, MemCell.real, naiveSoftmaxMath]
    rfl
  · exact foldl_writeMem_row_eq s ⟨"y"⟩ B (s.pids 0 * B)
      (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)))

private theorem tilelangSoftmaxAlg_execR_oob (R : RoundingModel) (M B : Nat)
    (s : BlockState) (hpid : ¬ s.pids 0 < M) :
    execR R (tilelangSoftmaxAlg M B) s = none := by
  simp only [tilelangSoftmaxAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte,
    stepStmtsR_failBody]

private theorem eraseDType_floatCell_triv (d : FloatDType) (v : ℝ) :
    (floatCell d (some v)).eraseDType = MemCell.real v := by
  cases d <;> rfl

private theorem projectSoftmaxDist_of_writes {fm : Form} {M B : Nat} {s : BlockState}
    {ys : Fin B → ℝ} (hw : Writes fm .triv M B (s.pids 0) (liftSoftmaxDist s) ys) :
    ∃ f, (tilelangSoftmaxFrontend fm M B).run fm.source .triv s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (ys ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
  obtain ⟨σ', hrun, hval, hfr⟩ := hw
  refine ⟨projectSoftmaxDist s σ', ?_, ?_⟩
  · change Option.map (projectSoftmaxDist s)
      (runCTA fm .triv M B (s.pids 0) (liftSoftmaxDist s) fm.source) = some (projectSoftmaxDist s σ')
    rw [hrun]
    rfl
  · funext r o
    unfold projectSoftmaxDist
    dsimp only
    by_cases h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B
    · rcases h with ⟨rfl, hge, hlt⟩
      rw [dif_pos ⟨rfl, hge, hlt⟩, if_pos rfl]
      let j : Fin B := ⟨o - s.pids 0 * B, by omega⟩
      have ho : s.pids 0 * B + j.val = o := by dsimp [j]; omega
      have hc := hval j
      simp only [globalCell, ho, RoundingModel.triv_round, id] at hc
      rw [hc]
      cases fm <;> rfl
    · rw [dif_neg h]
      by_cases hr : r = ⟨"y"⟩
      · subst hr
        rw [if_pos rfl]
        have hne : ∀ j : Fin B, (⟨.global 0, ⟨"Out"⟩, o⟩ : Addr) ≠ globalCell "Out" (s.pids 0) B j.val := by
          intro j heq
          have hoff : o = s.pids 0 * B + j.val := congrArg Addr.offset heq
          exact h ⟨rfl, by omega, by omega⟩
        rw [hfr _ rfl hne, liftSoftmaxDist_out]
        rfl
      · rw [if_neg hr]

private theorem runCTA_oob (fm : Form) (M B i : Nat) (s : DistState) (p : Program) (hi : ¬ i < M) :
    runCTA fm .triv M B i s p = none := by
  unfold runCTA
  simp [guard, hi]

/-- Non-vacuous pin-guarded `Projection` for all four K-L.4 TileLang softmax forms
(`.naive`, `.stable`, `.batch`, `.online`). Adequacy is proved against `naive_softmax`,
`stable_softmax`, `batch_softmax`, and `online_softmax` (pin-guarded `Softmax.runCTA` + signed
A5.5 `reduceLibrary`) for every `RoundingModel R` and every `BlockState s`. -/
def tilelangSoftmaxProjection (fm : Form) (M B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hB31 : B < 2 ^ 31) :
    Projection (tilelangSoftmaxFrontend fm M B) where
  lower p :=
    open Classical in
    if p = fm.source then some (tilelangSoftmaxAlg M B) else none
  ports p k h := by
    by_cases hp : p = fm.source
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = fm.source
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; subst hp
      by_cases hpid : s.pids 0 < M
      · obtain ⟨fA, hfA, hfA_mem⟩ := tilelangSoftmaxAlg_execR_inBounds R M B s hpid
        have hv : Valid M B (s.pids 0) (liftSoftmaxDist s) :=
          ⟨hB, hpid, hM, hB31, liftSoftmaxDist_numRanks s⟩
        have hxs := liftSoftmaxDist_input (s.pids 0) B s
        have hw : Writes fm .triv M B (s.pids 0) (liftSoftmaxDist s)
            (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))) := by
          cases fm with
          | naive => exact naive_softmax .triv hv hxs
          | stable => exact stable_softmax .triv hv hxs
          | batch => exact batch_softmax .triv hv hxs
          | online => exact online_softmax .triv hv hxs (liftSoftmaxDist_seed s)
        obtain ⟨fS, hfS, hfS_mem⟩ := projectSoftmaxDist_of_writes hw
        rw [hfA]
        change Option.map BlockState.mem (some fA) =
          Option.map BlockState.mem ((tilelangSoftmaxFrontend fm M B).run fm.source .triv s)
        rw [hfS]
        simp only [Option.map_some, hfA_mem, hfS_mem]
      · rw [tilelangSoftmaxAlg_execR_oob R M B s hpid]
        simp [tilelangSoftmaxFrontend, runCTA_oob fm M B (s.pids 0) (liftSoftmaxDist s) fm.source hpid]
    · simp [hp] at h

/-! ## Section 2: Triton Softmax Execution & Port Lemmas -/

private theorem triton_naiveSoftmax_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveIO B).kernel =
      some (VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveMathKernel "x" "y" B).toAlgKernel := by
  change (VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveIO B).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveIO,
      VeriTile.Bench.Examples.SoftmaxStableCorrect.naive_projection]
  rfl

private theorem triton_stableSoftmax_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO B).kernel =
      some (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel "x" "y" B).toAlgKernel := by
  change (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO B).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO,
      VeriTile.Bench.Examples.SoftmaxStableCorrect.stable_projection]
  rfl

private theorem triton_batchSoftmax_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxIO B).kernel =
      some (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel "x" "y" B).toAlgKernel := by
  change (VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxIO B).kernel.toAlgorithm?.toOption = _
  simp only [VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxIO,
    VeriTile.Bench.Examples.OnlineSoftmax.Kernels.batchSoftmaxKernel,
    VeriTile.Bench.Examples.OnlineSoftmax.RealSource.stable_projection]
  rw [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.stable_projectable "x" "y" B]
  rfl

private theorem triton_onlineSoftmax_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO B).kernel =
      some (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel := by
  change (VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO B).kernel.toAlgorithm?.toOption = _
  simp only [VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO,
    VeriTile.Bench.Examples.OnlineSoftmax.RealSource.online_projection]
  rw [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.online_projectable "x" "y" B]
  rfl

@[simp] private theorem sm_except_ok_bind {α β ε : Type _} (a : α) (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

private theorem triton_naiveSoftmax_execR (B : Nat) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveMathKernel "x" "y" B).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
            ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
  rw [execR_triv]
  simp [VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveMathKernel,
    VeriTile.Bench.Examples.SoftmaxStable.Kernels.naive_softmaxKernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.div,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  simpa [BlockState.setReg_mem, naiveSoftmaxMath] using
    foldl_writeMem_row_eq _ ⟨"y"⟩ B (s.pids 0 * B)
      (fun j : Fin B =>
        Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)) /
          ∑ k : Fin B, Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + k.val)))

private theorem triton_batchSoftmax_execR (B : Nat) (hB : 0 < B) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel "x" "y" B).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
            ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
  rw [execR_triv]
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  let xs : Fin (k + 1) → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * (k + 1) + j.val)
  have hstable : (fun j : Fin (k + 1) =>
      Real.exp (xs j - tileMax hB xs) / ∑ i, Real.exp (xs i - tileMax hB xs)) =
      naiveSoftmaxMath xs := funext fun j =>
    (congrFun (naive_eq_stable xs (tileMax hB xs)) j).symm
  simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel,
    VeriTile.Bench.Examples.OnlineSoftmax.RealSource.stableSoftmaxKernel,
    VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    Tile.reduceMaxDrop, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex]
  have hfold := foldl_writeMem_row_eq
    (((((((s.setReg "pid" .nat [] (Tile.scalar (s.pids 0))).setReg "offs" .nat [k + 1]
      { data := fun i => s.pids 0 * (k + 1) + i.1.val }).setReg "x" .real [k + 1]
      { data := fun i => some (xs i.1) }).setReg "m" .real []
      (Tile.scalar (some (tileMax hB xs)))).setReg "e" .real [k + 1]
      { data := fun i => some (Real.exp (xs i.1 - tileMax hB xs)) }).setReg "s" .real []
      (Tile.scalar (some (∑ i, Real.exp (xs i - tileMax hB xs))))).setReg "y" .real [k + 1]
      { data := fun i => some (Real.exp (xs i.1 - tileMax hB xs) / ∑ i, Real.exp (xs i - tileMax hB xs)) })
    ⟨"y"⟩ (k + 1) (s.pids 0 * (k + 1))
    (fun j : Fin (k + 1) =>
      Real.exp (xs j - tileMax hB xs) / ∑ i, Real.exp (xs i - tileMax hB xs))
  exact hfold.trans (by
    funext r o
    by_cases hc : r = ⟨"y"⟩ ∧ s.pids 0 * (k + 1) ≤ o ∧ o < s.pids 0 * (k + 1) + (k + 1)
    · rcases hc with ⟨rfl, hge, hlt⟩
      rw [dif_pos ⟨rfl, hge, hlt⟩, dif_pos ⟨rfl, hge, hlt⟩]
      exact congrArg MemCell.real (congrFun hstable ⟨o - s.pids 0 * (k + 1), by omega⟩)
    · rw [dif_neg hc, dif_neg hc]
      simp [BlockState.setReg_mem])

private theorem triton_onlineSoftmax_execR (B : Nat) (hB : 0 < B) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
            ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
  rw [execR_triv]
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pid * B + j.val)
  obtain ⟨a, ha, hm, hl, hpid, hmem⟩ :=
    VeriTile.Bench.Examples.OnlineSoftmax.online_normalizer_run "x" "y" B hB s xs (fun _ => rfl)
  rw [(VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_recurrence_eq_batch hB xs).1] at hm
  rw [(VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_recurrence_eq_batch hB xs).2] at hl
  have hbody : (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body =
      (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel "x" "y" B).toAlgKernel.body ++
        (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body.drop 4 := by
    simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel,
      VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel,
      VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel,
      ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
      ComputeKernel.fromKernelBody, ComputeKernel.surfaceBody, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
      NumericDType.eraseDType, ComputeDType.eraseDType]
  have htail : ∃ b, stepStmts
      ((VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body.drop 4) a =
      some b ∧
      b.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
            ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
    simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel,
      VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel,
      ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
      NumericDType.eraseDType, ComputeDType.eraseDType,
      List.drop, stepStmts, stepStmt, evalOp.eq_def,
      hm, hl, Tile.bop, Tile.uop,
      NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div]
    rw [foldl_writeMem_row_eq (f := fun i : Fin B =>
      Real.exp (a.readMem ⟨"x"⟩ (a.pids 0 * B + i.val) -
          VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxM hB xs) /
        VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxL hB xs)]
    have hpid' : a.pids 0 = s.pids 0 := by simpa [BlockState.pid_eq] using hpid
    have hread : ∀ o, a.readMem ⟨"x"⟩ o = s.readMem ⟨"x"⟩ o := fun o => by
      simp [BlockState.readMem, hmem]
    funext r o
    simp only [BlockState.setReg_mem, hmem, hpid', hread]
    by_cases hc : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B
    · rcases hc with ⟨rfl, hge, hlt⟩
      rw [dif_pos ⟨rfl, hge, hlt⟩, dif_pos ⟨rfl, hge, hlt⟩]
      let j : Fin B := ⟨o - s.pids 0 * B, by omega⟩
      have ho : s.pids 0 * B + j.val = o := by dsimp [j]; omega
      have hst : Real.exp (xs j - VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxM hB xs) /
          VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxL hB xs =
          naiveSoftmaxMath xs j := by
        unfold VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxL
        exact (congrFun (naive_eq_stable xs (VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxM hB xs)) j).symm
      simpa [xs, BlockState.pid_eq, j, ho] using congrArg MemCell.real hst
    · rw [dif_neg hc, dif_neg hc]
  obtain ⟨b, hb, hb_mem⟩ := htail
  refine ⟨b, ?_, hb_mem⟩
  change stepStmts (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body s = some b
  rw [hbody]
  exact (stepStmts.append_some ha).trans hb

/-! ## Section 3: K-L.7 Pair 6 & Pair 7 Cross-Frontend Equivalence Theorems -/

private theorem softmax_crossFrontend_mk {fm : Form} {M B : Nat}
    (hB : 0 < B) (hM : M ≤ 2 ^ 31) (hB31 : B < 2 ^ 31)
    {pT : ComputeKernel} {kT : AlgKernel} {s : BlockState} (hpid : s.pids 0 < M)
    (hT_low : tritonProjection.lower pT = some kT)
    (hT_in : kT.inputs = [⟨"x"⟩]) (hT_out : kT.outputs = [⟨"y"⟩])
    {fT : BlockState}
    (hfT : execR .triv kT s = some fT)
    (hfT_mem : fT.mem = fun r o =>
      if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
        MemCell.real (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
          ⟨o - s.pids 0 * B, by omega⟩)
      else s.mem r o) :
    CrossFrontendEquiv tritonProjection (tilelangSoftmaxProjection fm M B hB hM hB31)
      pT fm.source .triv s := by
  have hL_low : (tilelangSoftmaxProjection fm M B hB hM hB31).lower fm.source =
      some (tilelangSoftmaxAlg M B) := by
    simp [tilelangSoftmaxProjection]
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangSoftmaxAlg_execR_inBounds .triv M B s hpid
  have hmemEq : fT.mem = fL.mem := hfT_mem.trans hfL_mem.symm
  have hTp := tritonProjection.ports _ _ hT_low
  refine ⟨kT, tilelangSoftmaxAlg M B, hT_low, hL_low,
    hTp.1.symm.trans hT_in, hTp.2.symm.trans hT_out, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower pT).bind (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangSoftmaxProjection fm M B hB hM hB31).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangSoftmaxFrontend fm M B).run fm.source .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-- **K-L.7 Pair 6A (SoftmaxStable, Triton ≡ TileLang `stable_softmax`):**
For every valid `(M, B)` with `0 < B` and every `BlockState s` with `s.pids 0 < M`,
Triton `(SoftmaxStableCorrect.stableIO B).kernel` and quoted TileLang `stableKernel`
satisfy frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem softmaxStable_crossFrontend_equiv (M B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hB31 : B < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangSoftmaxProjection .stable M B hB hM hB31)
      (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO B).kernel stableKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_batchSoftmax_execR B hB s
  exact softmax_crossFrontend_mk (fm := .stable) hB hM hB31 hpid (triton_stableSoftmax_lower B)
    (by simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.RealSource.stableSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel,
          ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
          Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
          VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType])
    (by simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.RealSource.stableSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel,
          ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
          Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
          VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType])
    hfT hfT_mem

/-- **K-L.7 Pair 6B (SoftmaxNaive, Triton ≡ TileLang `naive_softmax`):** -/
theorem softmaxNaive_crossFrontend_equiv (M B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hB31 : B < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangSoftmaxProjection .naive M B hB hM hB31)
      (VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveIO B).kernel naiveKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_naiveSoftmax_execR B s
  exact softmax_crossFrontend_mk (fm := .naive) hB hM hB31 hpid (triton_naiveSoftmax_lower B)
    (by simp [VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveMathKernel,
          VeriTile.Bench.Examples.SoftmaxStable.Kernels.naive_softmaxKernel,
          ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
          Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
          VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType])
    (by simp [VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveMathKernel,
          VeriTile.Bench.Examples.SoftmaxStable.Kernels.naive_softmaxKernel,
          ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
          Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
          VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType])
    hfT hfT_mem

/-- **K-L.7 Pair 7A (BatchSoftmax, Triton ≡ TileLang `batchKernel`):** -/
theorem batchSoftmax_crossFrontend_equiv (M B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hB31 : B < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangSoftmaxProjection .batch M B hB hM hB31)
      (VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxIO B).kernel batchKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_batchSoftmax_execR B hB s
  exact softmax_crossFrontend_mk (fm := .batch) hB hM hB31 hpid (triton_batchSoftmax_lower B)
    (by simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.RealSource.stableSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel,
          ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
          Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
          VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType])
    (by simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.RealSource.stableSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel,
          ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
          Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
          VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType])
    hfT hfT_mem

/-- **K-L.7 Pair 7B (OnlineSoftmax, Triton ≡ TileLang `onlineKernel`):**
For every valid `(M, B)` with `0 < B` and every `BlockState s` with `s.pids 0 < M`,
Triton `(OnlineSoftmax.onlineSoftmaxIO B).kernel` and quoted TileLang `onlineKernel`
satisfy frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem onlineSoftmax_crossFrontend_equiv (M B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hB31 : B < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangSoftmaxProjection .online M B hB hM hB31)
      (VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO B).kernel onlineKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_onlineSoftmax_execR B hB s
  exact softmax_crossFrontend_mk (fm := .online) hB hM hB31 hpid (triton_onlineSoftmax_lower B)
    (by simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel,
          ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
          Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
          VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType])
    (by simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel,
          VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel,
          ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
          ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
          ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
          Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
          VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType])
    hfT hfT_mem

/-! ## Section 4: Axiom and Trust-Assumption Audits -/

#axiomsClean tilelangSoftmaxProjection
#axiomsClean softmaxStable_crossFrontend_equiv
#axiomsClean softmaxNaive_crossFrontend_equiv
#axiomsClean batchSoftmax_crossFrontend_equiv
#axiomsClean onlineSoftmax_crossFrontend_equiv

#print_trust_assumptions softmaxStable_crossFrontend_equiv
#print_trust_assumptions softmaxNaive_crossFrontend_equiv
#print_trust_assumptions batchSoftmax_crossFrontend_equiv
#print_trust_assumptions onlineSoftmax_crossFrontend_equiv

end
end VeriTile.Bench.Equiv.Examples.Softmax
