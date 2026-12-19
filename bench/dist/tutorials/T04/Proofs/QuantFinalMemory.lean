import bench.dist.tutorials.T04.Proofs.QuantSafety
import VeriTile.Dist.SegmentBridge
import VeriTile.Dist.Judgment
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Every-schedule final-memory correctness of T04's repaired FP8 quantizer K8
(`_quant_kernel_fixed`, `T04:336–372` with K9's row bound added to the scale
mask at `T04:357`) and dequantizer K9 (`_dequant_kernel`, `T04:375–408`) over
their complete elaborated bodies (`bench/dist/tutorials/T04/QuantKernels.lean`),
under the signed distributed execution semantics (`VeriTile.Dist.Launch`, `Run`,
`Complete`, `SoundLaunch`, `DRF`, `Safe`, `ImplementsAll`, `Completes`,
`CanCompleteFromEveryPrefix`).

**No floating-point values claimed (owner decision c2 (a) / Q2 (b)).** No
FP8 E4M3NV, BF16, or FP32 numeric value formula, rounding, overflow, subnormal,
or NaN property is stated in any public definition or theorem. All S3 cell
evaluation witnesses are kept strictly `private`. The public theorems establish:

1. **Exact output placement and uniform input-element dependency** across every
   initial state and every complete schedule of the multi-CTA launch (with the
   uninterpreted output functions existentially quantified *before* `∀ init`):
   - Repaired K8 (`quant_fixed_launch_final_memory`, `quant_fixed_host_launch_final_memory`):
     there exist `qE : (Fin G → MemCell) → Fin G → MemCell` and
     `qS : (Fin G → MemCell) → MemCell` (independent of `init`, row, group, and
     schedule) such that for every `QuantInit` state `init` and every complete
     run, each output cell `(out, r * N + c)` (`r < m`, `c < N`) equals
     `qE (groupInputCells init rank t N G r (c / G)) ⟨c % G, _⟩` and each scale
     cell `(out_scale, r * (N / G) + g)` (`r < m`, `g < N / G`) equals
     `qS (groupInputCells init rank t N G r g)`.
   - K9 as written (`dequant_launch_final_memory`, `dequant_host_launch_final_memory`):
     there exists `dq : MemCell → MemCell → MemCell` (independent of `init`,
     row, column, and schedule) such that for every `DequantInit` state `init`
     and every complete run, each output cell `(out, r * N + c)` (`r < m`,
     `c < N`) equals `dq (init.cell (input, r * N + c)) (init.cell (scales, r * (N / G) + c / G))`.
2. **Exact frame preservation:** every other physical address across all ranks,
   all regions, and all out-of-range offsets keeps its initial cell unchanged.
3. **Full distributed judgment:** unconditional `SoundLaunch` (all 7 fields),
   `DRF`, fault freedom (`Safe`), `ImplementsAll`, `CanCompleteFromEveryPrefix`,
   and `Completes`, parameterized over arbitrary `CellWrites`, `ShmemReach`,
   and `symm`.
4. **Original K8 negative control (`quant_pinned_launch_clobbers_oob`,
   `quant_pinned_launch_state_not_implementsAll`, `quant_pinned_launch_not_implementsAll`):**
   without the row bound at `T04:357`, when `m % BM ≠ 0` and `0 < G ≤ N`, the
   distributed launch of pinned `_quant_kernel` admits a complete run that
   changes the out-of-bounds exterior cell `(out_scale, m * (N / G))`, violating
   frame preservation and refuting `ImplementsAll` against `QuantPost` for every
   choice of `qE, qS`. -/

namespace VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04
open VeriTile.Bench.T04.Proofs.QuantSafety

/-! ## Private S3 cell-evaluation witnesses (not exposed in public theorems) -/

/-- Private S3 real value read from a typed `MemCell` at floating channel `d`,
matching `BlockState.readMemAs` (returns `0` on dtype mismatch or `⊥`). -/
private noncomputable def readCellReal (d : FloatDType) (cell : MemCell) : ℝ :=
  match cell.readAs d.toTileDType with
  | some value => d.storeValue value
  | none => 0

@[simp] private theorem readCellReal_of_same (d : FloatDType) (x : ℝ) :
    readCellReal d (MemCell.of d.toTileDType (d.ofReal x)) = x := by
  cases d <;> simp [readCellReal, MemCell.readAs_of_same, FloatDType.ofReal, FloatDType.storeValue]

private theorem row_col_div {r c n : Nat} (hc : c < n) : (r * n + c) / n = r := by
  rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hc, Nat.add_zero]

private theorem row_col_mod {r c n : Nat} (hc : c < n) : (r * n + c) % n = c := by
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]

private theorem readMemValue_eq_some_readCellReal (d : FloatDType) (s : BlockState)
    (reg : RegionName) (off : Nat) :
    s.readMemValue d.toTileDType reg off = d.ofReal (readCellReal d (s.mem reg off)) := by
  cases d <;> simp [BlockState.readMemValue, BlockState.readMemAs, readCellReal] <;>
    cases (s.mem reg off).readAs _ <;> rfl

/-- Private S3 dequantization witness value for one element. -/
private noncomputable def dequantElemVal (inputCell scaleCell : MemCell) : ℝ :=
  readCellReal .f8e4 inputCell * readCellReal .real scaleCell

/-- Private S3 dequantization witness output cell for one element. -/
private noncomputable def dequantElemCell (inputCell scaleCell : MemCell) : MemCell :=
  MemCell.of .bf16 (some (dequantElemVal inputCell scaleCell))

/-- Private S3 group scale witness value for one `G`-element input group. -/
private noncomputable def quantGroupScale (G : Nat) (hG : 0 < G) (groupCells : Fin G → MemCell) : ℝ :=
  ((Finset.univ : Finset (Fin G)).sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩
    (fun l => |readCellReal .bf16 (groupCells l)|)) * invFP8Max

/-- Private S3 quantized element witness value for lane `l` of one group. -/
private noncomputable def quantElemVal (G : Nat) (hG : 0 < G) (groupCells : Fin G → MemCell)
    (l : Fin G) : ℝ :=
  readCellReal .bf16 (groupCells l) / quantGroupScale G hG groupCells

/-- Private S3 scale witness output cell for one group. -/
private noncomputable def quantScaleCell (G : Nat) (hG : 0 < G) (groupCells : Fin G → MemCell) : MemCell :=
  MemCell.of .real (some (quantGroupScale G hG groupCells))

/-- Private S3 quantized element witness output cell for lane `l` of one group. -/
private noncomputable def quantElemCell (G : Nat) (hG : 0 < G) (groupCells : Fin G → MemCell)
    (l : Fin G) : MemCell :=
  MemCell.of .f8e4 (some (quantElemVal G hG groupCells l))

/-- An ordinary upstream buffer name (no leading `'@'` space-qualification tag),
mapping directly to the executing CTA's home-rank global memory. -/
def PlainRegion (r : RegionName) : Prop :=
  r.name.toList.head? ≠ some '@'

theorem address_plain_cta (c : Cta) {r : RegionName} (hr : PlainRegion r) (o : Nat) :
    ViewName.address (.cta c) r o = ⟨.global c.rank, r, o⟩ := by
  have hvis := ViewName.visible_global (.cta c) c.rank r o
  have hnm : ViewName.name (.cta c) ⟨.global c.rank, r, o⟩ hvis = r := by
    simpa [ViewName.name, Agent.rankOf] using ViewName.plain_home (.cta c) r hr
  calc ViewName.address (.cta c) r o
      = ViewName.address (.cta c) (ViewName.name (.cta c) ⟨.global c.rank, r, o⟩ hvis) o := by
          rw [hnm]
    _ = ⟨.global c.rank, r, o⟩ := ViewName.address_name (.cta c) ⟨.global c.rank, r, o⟩ hvis

/-! ## 2D `allIndices` lookup, masked pointer store fold, and `ExecInv` -/

private theorem flatMap_finRange_getElem? {α : Type} (A B : Nat)
    (f : Fin A → List α) (hlen : ∀ i : Fin A, (f i).length = B)
    (r : Fin A) (c : Fin B) :
    ((List.finRange A).flatMap f)[r.val * B + c.val]? = (f r)[c.val]? := by
  induction A with
  | zero => exact r.elim0
  | succ A ih =>
    rw [List.finRange_succ, List.flatMap_cons]
    cases r using Fin.cases with
    | zero =>
      simp only [Fin.val_zero, Nat.zero_mul, Nat.zero_add]
      rw [List.getElem?_append_left (by rw [hlen]; exact c.isLt)]
    | succ r' =>
      simp only [Fin.val_succ, Nat.succ_mul]
      rw [List.getElem?_append_right (by rw [hlen]; omega)]
      have hsub : r'.val * B + B + c.val - (f 0).length = r'.val * B + c.val := by
        rw [hlen]; omega
      rw [hsub, List.flatMap_map]
      exact ih (fun i => f i.succ) (fun i => hlen i.succ) r'

/-- Row-major lookup into `TileShape.allIndices [A, B]` returns `(r, c, ())`
at linear position `r * B + c`. -/
theorem allIndices_two_getElem? (A B : Nat) (r : Fin A) (c : Fin B) :
    (TileShape.allIndices [A, B])[r.val * B + c.val]? = some (r, c, PUnit.unit) := by
  have h1 : TileShape.allIndices [A, B] =
      (List.finRange A).flatMap (fun i =>
        (List.finRange B).map (fun j => (i, j, PUnit.unit))) := by
    have hinner : ∀ (i : Fin A) (l : List (Fin B)),
        (l.flatMap (fun j => [(j, PUnit.unit)])).map (fun is => (i, is)) =
        l.map (fun j => (i, j, PUnit.unit)) := by
      intro i l
      induction l with
      | nil => rfl
      | cons a rest ih => simp [ih]
    simp only [TileShape.allIndices]
    congr 1
    funext i
    exact hinner i (List.finRange B)
  rw [h1]
  rw [flatMap_finRange_getElem? A B
    (fun i => (List.finRange B).map (fun j => (i, j, PUnit.unit)))
    (fun i => by simp) r c]
  rw [List.getElem?_eq_getElem (by simp [c.isLt])]
  simp

/-- Foldl over masked pointer stores with pairwise-distinct active destinations:
every active element lands at its destination with its stored cell, and every
other cell is preserved. -/
theorem foldl_writeMemTyped_ptr {α : Type} (d : FloatDType)
    (active : α → Bool) (ptr : α → RegionName × Nat) (val : α → TileCarrier d.toTileDType) :
    ∀ (l : List α) (s : BlockState),
      (∀ x ∈ l, ∀ y ∈ l, active x = Bool.true → active y = Bool.true →
        ptr x = ptr y → d.storeValue (val x) = d.storeValue (val y)) →
      (∀ x ∈ l, active x = Bool.true →
        (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped d.toTileDType (ptr i).1 (ptr i).2 (val i) else acc) s).mem
            (ptr x).1 (ptr x).2 = MemCell.of d.toTileDType (d.ofReal (d.storeValue (val x)))) ∧
      (∀ reg off, (∀ x ∈ l, active x = Bool.true → (reg, off) ≠ ptr x) →
        (l.foldl (fun acc i =>
          if active i then acc.writeMemTyped d.toTileDType (ptr i).1 (ptr i).2 (val i) else acc) s).mem
            reg off = s.mem reg off)
  | [], _, _ => ⟨fun _ hx => by simp at hx, fun _ _ _ => rfl⟩
  | a :: rest, s, hagree => by
    let step : BlockState → α → BlockState := fun acc i =>
      if active i then acc.writeMemTyped d.toTileDType (ptr i).1 (ptr i).2 (val i) else acc
    have hagreeRest : ∀ x ∈ rest, ∀ y ∈ rest, active x = Bool.true → active y = Bool.true →
        ptr x = ptr y → d.storeValue (val x) = d.storeValue (val y) :=
      fun x hx y hy => hagree x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy)
    have ih := foldl_writeMemTyped_ptr d active ptr val rest (step s a) hagreeRest
    have hwrite_eq : ∀ (st : BlockState) (reg : RegionName) (off : Nat) (v : TileCarrier d.toTileDType),
        (st.writeMemTyped d.toTileDType reg off v).mem = fun r o =>
          if r = reg ∧ o = off then MemCell.of d.toTileDType (d.ofReal (d.storeValue v))
          else st.mem r o := by
      intro st reg off v
      cases d <;> rfl
    constructor
    · intro x hx hax
      simp only [List.foldl_cons]
      rcases List.mem_cons.mp hx with rfl | hxrest
      · by_cases hhit : ∃ y ∈ rest, active y = Bool.true ∧ ptr y = ptr x
        · obtain ⟨y, hy, hay, hptr⟩ := hhit
          have hval := hagree x (List.mem_cons_self ..) y (List.mem_cons_of_mem _ hy) hax hay hptr.symm
          have hih := ih.1 y hy hay
          rw [hptr] at hih
          exact hih.trans (by rw [hval])
        · push Not at hhit
          rw [ih.2 (ptr x).1 (ptr x).2 (fun y hy hay heq => hhit y hy hay heq.symm)]
          simp [step, hax, hwrite_eq]
      · exact ih.1 x hxrest hax
    · intro reg off hnot
      simp only [List.foldl_cons]
      rw [ih.2 reg off (fun y hy hay => hnot y (List.mem_cons_of_mem a hy) hay)]
      by_cases ha : active a = Bool.true
      · have hne := hnot a (List.mem_cons_self ..) ha
        have hnotand : ¬ (reg = (ptr a).1 ∧ off = (ptr a).2) := by
          intro ⟨h1, h2⟩; exact hne (Prod.ext h1 h2)
        simp [step, ha, hwrite_eq, hnotand]
      · simp [step, ha]

/-- Combined footprint and successful execution invariant for `stepStmts`:
every cell read satisfies `okR`, every cell written satisfies `okW`, and
`stepStmts body s` succeeds in a state satisfying `Q`. -/
def ExecInv (okR okW : BlockCell → Prop) (body : List Stmt) (s : BlockState)
    (Q : BlockState → Prop) : Prop :=
  (∀ c ∈ (stmtsFoot body s).1, okR c) ∧
  (∀ c ∈ (stmtsFoot body s).2, okW c) ∧
  ∃ s', stepStmts body s = some s' ∧ Q s'

theorem execInv_nil {okR okW : BlockCell → Prop} {s : BlockState} {Q : BlockState → Prop}
    (h : Q s) : ExecInv okR okW [] s Q :=
  ⟨fun _ hc => by simp [stmtsFoot] at hc,
   fun _ hc => by simp [stmtsFoot] at hc,
   ⟨s, stepStmts.nil, h⟩⟩

theorem execInv_cons {okR okW : BlockCell → Prop} {st : Stmt} {rest : List Stmt}
    {s s1 : BlockState} {Q : BlockState → Prop}
    (hstep : stepStmt st s = some s1)
    (hR : ∀ c ∈ (stmtFoot st s).1, okR c)
    (hW : ∀ c ∈ (stmtFoot st s).2, okW c)
    (hrest : ExecInv okR okW rest s1 Q) :
    ExecInv okR okW (st :: rest) s Q := by
  refine ⟨?_, ?_, ?_⟩
  · intro c hc
    rw [stmtsFoot] at hc
    simp only [hstep, Foot.seq_fst, Set.mem_union] at hc
    rcases hc with hc | hc
    · exact hR c hc
    · exact hrest.1 c hc
  · intro c hc
    rw [stmtsFoot] at hc
    simp only [hstep, Foot.seq_snd, Set.mem_union] at hc
    rcases hc with hc | hc
    · exact hW c hc
    · exact hrest.2.1 c hc
  · obtain ⟨s', hs', hQ⟩ := hrest.2.2
    exact ⟨s', by rw [stepStmts.cons_some hstep]; exact hs', hQ⟩

theorem execInv_pure {okR okW : BlockCell → Prop} {d : TileDType} {sh : TileShape}
    {n : RegName} {e : Op d sh} {rest : List Stmt} {s : BlockState}
    {v : Tile d sh} {Q : BlockState → Prop}
    (hpure : opReads e s = ∅) (hev : evalOp e s = some v)
    (hrest : ExecInv okR okW rest (s.setReg n d sh v) Q) :
    ExecInv okR okW (.assign d sh n e :: rest) s Q :=
  execInv_cons (by simp [stepStmt, hev])
    (fun _ hc => by simp [stmtFoot, hpure] at hc)
    (fun _ hc => by simp [stmtFoot] at hc)
    hrest

theorem execInv_pure_bind {okR okW : BlockCell → Prop} {d : TileDType} {sh : TileShape}
    {n : RegName} {e : Op d sh} {rest : List Stmt} {s : BlockState} {Q : BlockState → Prop}
    (hpure : opReads e s = ∅) (hsome : (evalOp e s).isSome)
    (hrest : ∀ v, evalOp e s = some v → ExecInv okR okW rest (s.setReg n d sh v) Q) :
    ExecInv okR okW (.assign d sh n e :: rest) s Q := by
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hsome
  exact execInv_pure hpure hv (hrest v hv)

theorem execInv_weaken {okR okW : BlockCell → Prop} {body : List Stmt} {s : BlockState}
    {Q Q' : BlockState → Prop} (h : ExecInv okR okW body s Q) (hw : ∀ t, Q t → Q' t) :
    ExecInv okR okW body s Q' :=
  ⟨h.1, h.2.1, let ⟨t, ht, hQ⟩ := h.2.2; ⟨t, ht, hw t hQ⟩⟩

/-- Loop-invariant induction for both `rangeFoot` and `stepForRangeAux`. -/
theorem execInv_rangeAux {okR okW : BlockCell → Prop}
    (idx : RegName) (stop step : Nat) (hstep : step ≠ 0) (body : List Stmt)
    (P : Nat → BlockState → Prop)
    (hbody : ∀ cur t, cur < stop → P cur t →
      ExecInv okR okW body (t.setReg idx .nat [] (Tile.scalar cur)) (P (cur + step))) :
    ∀ k cur t, stop - cur ≤ k → P cur t →
      (∀ c ∈ (rangeFoot idx cur stop step body t).1, okR c) ∧
      (∀ c ∈ (rangeFoot idx cur stop step body t).2, okW c) ∧
      ∃ t' finalCur, stop ≤ finalCur ∧ stepForRangeAux idx cur stop step body t = some t' ∧
        P finalCur t' := by
  intro k
  induction k with
  | zero =>
    intro cur t hk hP
    have hge : stop ≤ cur := by omega
    have hnotlt : ¬ cur < stop := by omega
    refine ⟨?_, ?_, t, cur, hge, stepForRangeAux.step_ge hstep hge, hP⟩
    · intro c hc; rw [rangeFoot] at hc; simp [hstep, hnotlt] at hc
    · intro c hc; rw [rangeFoot] at hc; simp [hstep, hnotlt] at hc
  | succ k ih =>
    intro cur t hk hP
    by_cases hlt : cur < stop
    · have hb := hbody cur t hlt hP
      obtain ⟨t1, ht1, hP1⟩ := hb.2.2
      have hih := ih (cur + step) t1 (by omega) hP1
      refine ⟨?_, ?_, ?_⟩
      · intro c hc
        rw [rangeFoot] at hc
        simp only [hstep, ↓reduceIte, hlt, ht1, Foot.seq_fst, Set.mem_union] at hc
        rcases hc with hc | hc
        · exact hb.1 c hc
        · exact hih.1 c hc
      · intro c hc
        rw [rangeFoot] at hc
        simp only [hstep, ↓reduceIte, hlt, ht1, Foot.seq_snd, Set.mem_union] at hc
        rcases hc with hc | hc
        · exact hb.2.1 c hc
        · exact hih.2.1 c hc
      · obtain ⟨t', fcur, hfcur, hrun, hPf⟩ := hih.2.2
        refine ⟨t', fcur, hfcur, ?_, hPf⟩
        rw [stepForRangeAux.step_lt hstep hlt, ht1]
        exact hrun
    · have hge : stop ≤ cur := by omega
      refine ⟨?_, ?_, t, cur, hge, stepForRangeAux.step_ge hstep hge, hP⟩
      · intro c hc; rw [rangeFoot] at hc; simp [hstep, hlt] at hc
      · intro c hc; rw [rangeFoot] at hc; simp [hstep, hlt] at hc

theorem execInv_forRangeDyn_const {okR okW : BlockCell → Prop}
    (idx : RegName) (stop step : Nat) (hstep : step ≠ 0) (body : List Stmt)
    (P : Nat → BlockState → Prop) (s : BlockState)
    (hinit : P 0 s)
    (hbody : ∀ cur t, cur < stop → P cur t →
      ExecInv okR okW body (t.setReg idx .nat [] (Tile.scalar cur)) (P (cur + step))) :
    ExecInv okR okW [.forRangeDyn idx (.constNat 0) (.constNat stop) (.constNat step) body] s
      (fun t' => ∃ finalCur, stop ≤ finalCur ∧ P finalCur t') := by
  have hloop := execInv_rangeAux idx stop step hstep body P hbody stop 0 s (Nat.sub_le _ _) hinit
  obtain ⟨t', fcur, hfcur, hrun, hPf⟩ := hloop.2.2
  have hstmt : stepStmt (.forRangeDyn idx (.constNat 0) (.constNat stop) (.constNat step) body) s =
      some t' := by
    rw [stepForRangeAux.forRangeDyn_unfold]
    simpa [evalOp] using hrun
  refine execInv_cons hstmt ?_ ?_ (execInv_nil ⟨fcur, hfcur, hPf⟩)
  · intro c hc
    rw [stmtFoot] at hc
    simp only [opReads, Set.union_empty, evalOp, Tile.scalar_data, Foot.seq_fst,
      Set.empty_union] at hc
    exact hloop.1 c hc
  · intro c hc
    rw [stmtFoot] at hc
    simp only [opReads, Set.union_empty, evalOp, Tile.scalar_data, Foot.seq_snd,
      Set.empty_union] at hc
    exact hloop.2.1 c hc

/-! ## Generic multi-CTA pure-compute distributed launch engine -/

/-- CTA `(rank, [p])` in a 1-D grid launch on `rank`. -/
def gridCta (rank : Rank) (p : Nat) : Cta := ⟨rank, [p]⟩

/-- Agent of CTA `(rank, [p])` in a 1-D grid launch on `rank`. -/
def gridAgent (rank : Rank) (p : Nat) : Agent := .cta (gridCta rank p)

theorem address_plain_gridAgent (rank : Rank) (p : Nat) {r : RegionName} (hr : PlainRegion r) (o : Nat) :
    ViewName.address (gridAgent rank p) r o = ⟨.global rank, r, o⟩ :=
  address_plain_cta (gridCta rank p) hr o

theorem gridAgent_injective (rank : Rank) : Function.Injective (gridAgent rank) := by
  intro p q h
  simp only [gridAgent, gridCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact h.2

/-- A `FootprintSound` no-op segment for a rank agent (which has no upstream block view). -/
def rankNoopSegment (r : Rank) : Segment where
  agent := .rank r
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

theorem rankNoopSegment_footprintSound (r : Rank) : (rankNoopSegment r).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ _ h := by
    cases h
    exact ⟨⟨default, rfl⟩, fun _ _ _ => rfl⟩
  reads_determine _ _ _ hlocal :=
    ⟨rfl, rfl, fun _ h => by cases h; exact ⟨_, rfl, fun _ hp => hp.elim, hlocal⟩⟩

/-- Complete multi-CTA distributed `Launch` executing a pure-compute body
`body : List Stmt` on `gridSize` 1-D CTAs (`pid = 0, …, gridSize - 1`) on `rank`.
Each started CTA executes `Segment.ofStmts (.cta c) body` (matching
`AgentProgram.ofBody (.cta c)` on `body.map Sum.inl`) and finishes. -/
noncomputable def pureGridLaunch (body : List Stmt) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) : Launch Unit where
  program a :=
    match a with
    | .cta c =>
        if c.rank = rank ∧ ∃ p < gridSize, c.pid = [p] then
          { segment := fun () => Segment.ofStmts (.cta c) body
            next := fun () _ => .finish }
        else
          { segment := fun () => Segment.ofStmts (.cta c) []
            next := fun () _ => .finish }
    | .group c g =>
        { segment := fun () => Segment.ofStmts (.group c g) []
          next := fun () _ => .finish }
    | .thread c g t =>
        { segment := fun () => Segment.ofStmts (.thread c g t) []
          next := fun () _ => .finish }
    | .rank r =>
        { segment := fun () => rankNoopSegment r
          next := fun () _ => .finish }
  start a :=
    match a with
    | .cta c => if c.rank = rank ∧ ∃ p < gridSize, c.pid = [p] then some () else none
    | _ => none
  symm := symm
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Each started CTA of `pureGridLaunch` runs the exact same `Segment.ofStmts`
and `.finish` transition as `AgentProgram.ofBody` on `body.map Sum.inl`. -/
theorem pureGridLaunch_started_matches_ofBody (body : List Stmt) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    {p : Nat} (hp : p < gridSize) (σ : DistState) :
    ((pureGridLaunch body rank gridSize symm reach w).program (gridAgent rank p)).segment () =
      (AgentProgram.ofBody (gridAgent rank p)).segment (body.map Sum.inl) ∧
    ((pureGridLaunch body rank gridSize symm reach w).program (gridAgent rank p)).next () σ = .finish ∧
    (AgentProgram.ofBody (gridAgent rank p)).next (body.map Sum.inl) σ = .finish := by
  have hmem : (gridCta rank p).rank = rank ∧ ∃ q < gridSize, (gridCta rank p).pid = [q] :=
    ⟨rfl, p, hp, rfl⟩
  have htake : ∀ (l : List Stmt),
      ((l.map (Sum.inl (β := Emission))).takeWhile Sum.isLeft).filterMap Sum.getLeft? = l := by
    intro l; induction l with
    | nil => rfl
    | cons st rest ih => simp [ih]
  have hdrop : ∀ (l : List Stmt),
      (l.map (Sum.inl (β := Emission))).dropWhile Sum.isLeft = [] := by
    intro l; induction l with
    | nil => rfl
    | cons st rest ih => simp [ih]
  refine ⟨?_, ?_, ?_⟩
  · simp [pureGridLaunch, gridAgent, hmem, AgentProgram.ofBody, htake body, BodySpelling.statements]
  · simp [pureGridLaunch, gridAgent, hmem]
  · simp [AgentProgram.ofBody, hdrop body]

private theorem pureGridLaunch_next_finish (body : List Stmt) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (a : Agent) (pc : Unit) (σ : DistState) :
    ((pureGridLaunch body rank gridSize symm reach w).program a).next pc σ = .finish := by
  cases a with
  | rank _ | group _ _ | thread _ _ _ => rfl
  | cta c => simp only [pureGridLaunch]; split_ifs <;> rfl

/-- In any reachable configuration of `pureGridLaunch`, `pending = []`, every
history entry is a `.segment`, `trace = []`, and no agent is `.waiting`. -/
private def PureStructInv (rank : Rank) (gridSize : Nat)
    (s : Config Unit) : Prop :=
  s.pending = [] ∧
  (∀ x ∈ s.history, ∃ p < gridSize, ∃ r wr, x = Occurrence.segment (gridAgent rank p) r wr) ∧
  (∀ a, s.pc a = none ∨ (∃ p < gridSize, a = gridAgent rank p ∧ s.pc a = some (.ready ())))

private theorem pureStructInv_step {body rank gridSize symm reach w}
    {s u : Config Unit} {ch : Choice}
    (hI : PureStructInv rank gridSize s)
    (mv : step (pureGridLaunch body rank gridSize symm reach w) s ch u) :
    PureStructInv rank gridSize u := by
  obtain ⟨hpend, hhist, hpc⟩ := hI
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    have ha : ∃ p < gridSize, a = gridAgent rank p := by
      rcases hpc a with hnone | ⟨p, hp, rfl, _⟩
      · simp [hnone] at atPC
      · exact ⟨p, hp, rfl⟩
    obtain ⟨p, hp, rfl⟩ := ha
    refine ⟨hpend, ?_, ?_⟩
    · intro x hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hhist x hx
      · exact ⟨p, hp, _, _, rfl⟩
    · intro b
      by_cases hb : b = gridAgent rank p
      · subst hb
        left
        simp [pureGridLaunch_next_finish, Next.cursor]
      · simp only [Function.update_of_ne hb]
        exact hpc b
  | @fire a _ _ _ _ _ atPC _ _ =>
    rcases hpc a with hnone | ⟨_, _, _, hready⟩ <;> simp_all
  | deliver outstanding _ _ _ _ _ _ =>
    simp [hpend] at outstanding

private theorem pureStructInv_run {body rank gridSize symm reach w σ sched f}
    (r : Run (pureGridLaunch body rank gridSize symm reach w)
      ((pureGridLaunch body rank gridSize symm reach w).initial σ) sched f) :
    PureStructInv rank gridSize f := by
  have go : ∀ {s u cs}, Run (pureGridLaunch body rank gridSize symm reach w) s cs u →
      PureStructInv rank gridSize s →
      PureStructInv rank gridSize u := by
    intro s u cs run
    induction run with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (pureStructInv_step inv first)
  refine go r ⟨rfl, by simp [Launch.initial], fun a => ?_⟩
  cases a with
  | rank _ | group _ _ | thread _ _ _ => left; rfl
  | cta c =>
    simp only [Launch.initial, pureGridLaunch]
    by_cases hc : c.rank = rank ∧ ∃ p < gridSize, c.pid = [p]
    · right
      obtain ⟨hr, p, hp, hpid⟩ := hc
      refine ⟨p, hp, ?_, ?_⟩
      · cases c; simp_all [gridAgent, gridCta]
      · simp [hr, hp, hpid]
    · left; simp [hc]

/-- **Unconditional `SoundLaunch`** for `pureGridLaunch` across all 7 fields. -/
theorem pureGridLaunch_soundLaunch (body : List Stmt) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (pureGridLaunch body rank gridSize symm reach w) where
  localNext a pc σ τ _ _ := by
    rw [pureGridLaunch_next_finish, pureGridLaunch_next_finish]
  footprints a pc := by
    cases a with
    | cta c =>
      simp only [pureGridLaunch]
      split_ifs
      · exact Segment.ofStmts_footprintSound c body
      · exact Segment.ofStmts_footprintSound c []
    | group c g => exact Segment.ofStmts_footprintSound_of_cta rfl []
    | thread c g t => exact Segment.ofStmts_footprintSound_of_cta rfl []
    | rank r => exact rankNoopSegment_footprintSound r
  pidLength a c hstart ha := by
    cases a with
    | rank _ | group _ _ | thread _ _ _ => simp [pureGridLaunch] at hstart
    | cta c' =>
      simp only [Agent.cta?, Option.some.injEq] at ha
      subst ha
      simp only [pureGridLaunch] at hstart
      split_ifs at hstart with hc
      · obtain ⟨_, p, _, hpid⟩ := hc
        simp [hpid, pureGridLaunch]
      · simp at hstart
  groups a pc s h t k hnext := by
    rw [pureGridLaunch_next_finish] at hnext
    cases hnext
  nestedPath s sched f r x hx y hy a hpx hpy := by
    have hI := pureStructInv_run r
    obtain ⟨px, _, rx, wx, rfl⟩ := hI.2.1 x hx
    obtain ⟨py, _, ry, wy, rfl⟩ := hI.2.1 y hy
    simp only [Occurrence.program?, Option.some.injEq] at hpx hpy
    subst hpx
    have : gridAgent rank py = gridAgent rank px := hpy
    rw [this]
    exact Or.inl (by simp [Occurrence.owner, Agent.within, gridAgent, Agent.cta?])
  uniqueThreadPath s sched f r x hx _ _ _ _ _ hthr _ _ _ _ _ := by
    have hI := pureStructInv_run r
    obtain ⟨_, _, _, _, rfl⟩ := hI.2.1 x hx
    simp [Occurrence.owner, gridAgent] at hthr
  rosters s sched f r := by
    have hI := pureStructInv_run r
    have htr : f.trace = [] := by
      simp only [Machine.trace]
      rw [List.filterMap_eq_nil_iff]
      intro x hx
      obtain ⟨_, _, _, _, rfl⟩ := hI.2.1 x hx
      rfl
    rw [htr]
    intro pre x post hnil
    cases pre <;> simp at hnil

private theorem evalOp_withPrecision {dt : FloatDType} {prec : IndexComputePrecision} {sh : TileShape}
    (a : Op dt.toTileDType sh) (s : BlockState) :
    evalOp (.withPrecision dt prec a) s = evalOp a s := by
  rw [evalOp]

private theorem evalOp_castFloat {src dst : FloatDType} {sh : TileShape}
    (a : Op src.toTileDType sh) (s : BlockState) :
    evalOp (.castFloat src dst a) s =
      (evalOp a s).bind fun va => some ⟨fun i => src.cast dst (va.data i)⟩ := by
  rw [evalOp]; rfl

private theorem evalOp_absFloat {dt : FloatDType} {sh : TileShape}
    (a : Op dt.toTileDType sh) (s : BlockState) :
    evalOp (.absFloat dt a) s =
      (evalOp a s).bind fun va =>
        some ⟨fun i => dt.ofWithBot ((dt.toWithBot (va.data i)).map (fun x => |x|))⟩ := by
  rw [evalOp]; rfl

private theorem evalOp_reduceMax {sh : TileShape} (ax : Fin sh.length) (keepDims : Bool)
    (a : Op .real sh) (s : BlockState) :
    evalOp (.reduceMax ax keepDims a) s =
      (evalOp a s).bind fun va => Tile.reduceMax ax keepDims va := by
  rw [evalOp]; rfl

private theorem option_bind_congr_left {α β : Type} {a b : Option α} (h : a = b) (f : α → Option β) :
    a.bind f = b.bind f := congrArg (fun x => x.bind f) h

private theorem opReads_broadcast {d : TileDType} {sh : TileShape} (e : Op d []) (s : BlockState) :
    opReads (e.broadcast sh) s = opReads e s := by
  rw [opReads]

private theorem opReads_load_maskOther {d : TileDType} {sh : TileShape}
    (pName mName : String) (other : Op d sh) (s : BlockState)
    (hOther : opReads other s = ∅) :
    opReads (.load d (.ptr (.ref .ptr sh pName)) (.maskOther (.ref .bool sh mName) other)) s =
      accessCells (d := d) (.ptr (.ref .ptr sh pName)) s
        ((MaskOpt.maskOther (.ref .bool sh mName) other).Active s) := by
  rw [opReads]
  simp [opReads, hOther]

private theorem mem_accessCells_ptr_mask {d : TileDType} {sh : TileShape}
    (pName mName : String) (s : BlockState) (vp : Tile .ptr sh) (vm : Tile .bool sh)
    (hp : s.regs .ptr sh pName = some vp) (hm : s.regs .bool sh mName = some vm)
    {c : BlockCell}
    (hc : c ∈ accessCells (d := d) (.ptr (.ref .ptr sh pName)) s
      ((MaskOpt.mask (dtype := d) (.ref .bool sh mName)).Active s)) :
    ∃ i : TileIndex sh, vm.data i = Bool.true ∧ c = vp.data i := by
  rcases hc with ⟨ps, hps, i, hi, rfl⟩
  simp only [evalOp, hp, Option.some.injEq] at hps
  subst hps
  rcases hi with ⟨ms, hms, hact⟩
  simp only [evalOp, hm, Option.some.injEq] at hms
  subst hms
  exact ⟨i, hact, rfl⟩

private theorem mem_accessCells_ptr_maskOther {d : TileDType} {sh : TileShape}
    (pName mName : String) (other : Op d sh) (s : BlockState) (vp : Tile .ptr sh) (vm : Tile .bool sh)
    (hp : s.regs .ptr sh pName = some vp) (hm : s.regs .bool sh mName = some vm)
    {c : BlockCell}
    (hc : c ∈ accessCells (d := d) (.ptr (.ref .ptr sh pName)) s
      ((MaskOpt.maskOther (.ref .bool sh mName) other).Active s)) :
    ∃ i : TileIndex sh, vm.data i = Bool.true ∧ c = vp.data i := by
  rcases hc with ⟨ps, hps, i, hi, rfl⟩
  simp only [evalOp, hp, Option.some.injEq] at hps
  subst hps
  rcases hi with ⟨ms, hms, hact⟩
  simp only [evalOp, hm, Option.some.injEq] at hms
  subst hms
  exact ⟨i, hact, rfl⟩

private theorem mem_accessCells_ptr_maskExpr {d : TileDType} {sh : TileShape}
    (pName : String) (mExpr : Op .bool sh) (s : BlockState) (vp : Tile .ptr sh) (vm : Tile .bool sh)
    (hp : s.regs .ptr sh pName = some vp) (hm : evalOp mExpr s = some vm)
    {c : BlockCell}
    (hc : c ∈ accessCells (d := d) (.ptr (.ref .ptr sh pName)) s
      ((MaskOpt.mask (dtype := d) mExpr).Active s)) :
    ∃ i : TileIndex sh, vm.data i = Bool.true ∧ c = vp.data i := by
  rcases hc with ⟨ps, hps, i, hi, rfl⟩
  simp only [evalOp, hp, Option.some.injEq] at hps
  subst hps
  rcases hi with ⟨ms, hms, hact⟩
  rw [hm] at hms
  injection hms with hms'
  subst hms'
  exact ⟨i, hact, rfl⟩

private theorem tile_bop_nat_mul_scalar (a b : Nat) :
    Tile.bop NumericDType.nat.mul Broadcast.nil (Tile.scalar a) (Tile.scalar b) =
      Tile.scalar (a * b) := by
  apply Tile.ext; rintro ⟨⟩; rfl

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂) (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at h1 h2 ⊢
  rw [← h2, ← h1]

private theorem gridAgent_not_within {rank : Rank} {p q : Nat} (hne : q ≠ p) :
    ¬ (gridAgent rank q).within (gridAgent rank p) := by
  intro h
  simp only [gridAgent, gridCta, Agent.within, Agent.cta?, Option.some.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true, true_and] at h
  exact hne h

/-- Reachable-configuration invariant for a disjoint-write pure-compute grid launch. -/
private def PureGridInv (rank : Rank) (gridSize : Nat)
    (R W : Nat → Set Addr) (expected : Addr → MemCell) (σ₀ : DistState)
    (s : Config Unit) : Prop :=
  s.pending = [] ∧
  (∀ a, s.pc a = none ∨ (∃ p < gridSize, a = gridAgent rank p ∧ s.pc a = some (.ready ()))) ∧
  (∀ p < gridSize, s.pc (gridAgent rank p) = some (.ready ()) →
    DistState.SameLocal (gridAgent rank p) σ₀ s.mem) ∧
  (∀ p < gridSize, s.pc (gridAgent rank p) = none →
    ∀ x ∈ W p, s.mem.cell x = expected x) ∧
  (∀ x, (∀ p < gridSize, s.pc (gridAgent rank p) = none → x ∉ W p) →
    s.mem.cell x = σ₀.cell x) ∧
  (∀ (i : Nat) x, s.history[i]? = some x →
    ∃ p < gridSize, ∃ r wr, x = Occurrence.segment (gridAgent rank p) r wr ∧
      r ⊆ R p ∧ wr ⊆ W p ∧ s.pc (gridAgent rank p) = none) ∧
  (∀ (i j : Nat) p r1 w1 r2 w2,
    s.history[i]? = some (Occurrence.segment (gridAgent rank p) r1 w1) →
    s.history[j]? = some (Occurrence.segment (gridAgent rank p) r2 w2) → i = j)

/-- General multi-CTA schedule-independence theorem for `pureGridLaunch`:
when each CTA `p < gridSize` runs a segment whose reads stay within `R p`,
writes stay within `W p`, produces `expected` on `W p`, and `W p` is disjoint
from every `W q` (`q ≠ p`) and every `R q`, then the distributed launch
satisfies `SoundLaunch`, `DRF`, fault freedom (`Safe`), `ImplementsAll`,
`CanCompleteFromEveryPrefix`, and `Completes`. -/
theorem pureGridLaunch_judgment
    (body : List Stmt) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (σ₀ : DistState)
    (R W : Nat → Set Addr) (expected : Addr → MemCell)
    (hDisjWW : ∀ p < gridSize, ∀ q < gridSize, p ≠ q → ∀ x, x ∈ W p → x ∈ W q → False)
    (hDisjWR : ∀ p < gridSize, ∀ q < gridSize, ∀ x, x ∈ W p → x ∈ R q → False)
    (hAcc : ∀ p < gridSize, ∀ x ∈ R p ∪ W p, AccessibleAt symm (gridAgent rank p) x)
    (hSeg : ∀ p < gridSize, ∀ σ : DistState,
      DistState.AgreesOn (R p) σ₀ σ →
      DistState.SameLocal (gridAgent rank p) σ₀ σ →
      (Segment.ofStmts (gridAgent rank p) body).reads σ ⊆ R p ∧
      (Segment.ofStmts (gridAgent rank p) body).writes σ ⊆ W p ∧
      ∃ σ', (Segment.ofStmts (gridAgent rank p) body).run σ = some σ' ∧
        ∀ x ∈ W p, σ'.cell x = expected x) :
    let l := pureGridLaunch body rank gridSize symm reach w
    SoundLaunch l ∧
    DRF l σ₀ ∧
    (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
    ImplementsAll l σ₀ (fun f =>
      (∀ p < gridSize, ∀ x ∈ W p, f.mem.cell x = expected x) ∧
      (∀ x, (∀ p < gridSize, x ∉ W p) → f.mem.cell x = σ₀.cell x)) ∧
    CanCompleteFromEveryPrefix l σ₀ ∧
    Completes l σ₀ := by
  intro l
  have hSound := pureGridLaunch_soundLaunch body rank gridSize symm reach w
  have hStartSeg : ∀ p < gridSize,
      (l.program (gridAgent rank p)).segment () = Segment.ofStmts (gridAgent rank p) body := by
    intro p hp
    have hmem : (gridCta rank p).rank = rank ∧ ∃ q < gridSize, (gridCta rank p).pid = [q] :=
      ⟨rfl, p, hp, rfl⟩
    simp [l, pureGridLaunch, gridAgent, hmem]
  have hInvInit : PureGridInv rank gridSize R W expected σ₀ (l.initial σ₀) := by
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro a
      cases a with
      | rank _ | group _ _ | thread _ _ _ => left; rfl
      | cta c =>
        simp only [l, Launch.initial, pureGridLaunch]
        by_cases hc : c.rank = rank ∧ ∃ p < gridSize, c.pid = [p]
        · right
          obtain ⟨hr, p, hp, hpid⟩ := hc
          refine ⟨p, hp, ?_, ?_⟩
          · cases c; simp_all [gridAgent, gridCta]
          · simp [hr, hp, hpid]
        · left; simp [hc]
    · intro p _ _; rfl
    · intro p hp hnone
      have hmem : (gridCta rank p).rank = rank ∧ ∃ q < gridSize, (gridCta rank p).pid = [q] :=
        ⟨rfl, p, hp, rfl⟩
      simp [l, Launch.initial, pureGridLaunch, gridAgent, hmem] at hnone
    · intro x _; rfl
    · intro i x hx; simp [Launch.initial] at hx
    · intro i j p r1 w1 r2 w2 hi _; simp [Launch.initial] at hi
  have hInvStep : ∀ {s u : Config Unit} {ch : Choice},
      PureGridInv rank gridSize R W expected σ₀ s → step l s ch u →
      PureGridInv rank gridSize R W expected σ₀ u := by
    intro s u ch hI mv
    obtain ⟨hpend, hpc, hloc, hdone, hframe, hhist, huniq⟩ := hI
    cases mv with
    | @segment a pc seg mem atPC code owner access success =>
      have ha : ∃ p < gridSize, a = gridAgent rank p := by
        rcases hpc a with hnone | ⟨p, hp, rfl, _⟩
        · simp [hnone] at atPC
        · exact ⟨p, hp, rfl⟩
      obtain ⟨p, hp, rfl⟩ := ha
      cases pc
      have hsegEq : seg = Segment.ofStmts (gridAgent rank p) body := by
        rw [code, hStartSeg p hp]
      subst hsegEq
      have hagree : DistState.AgreesOn (R p) σ₀ s.mem := by
        intro x hx
        exact (hframe x (fun q hq _ hW => hDisjWR q hq p hp x hW hx)).symm
      have hlocal : DistState.SameLocal (gridAgent rank p) σ₀ s.mem := hloc p hp atPC
      obtain ⟨hsubR, hsubW, σ', hrun', hexp'⟩ := hSeg p hp s.mem hagree hlocal
      have hmemEq : mem = σ' := Option.some.inj (success.symm.trans hrun')
      subst mem
      have hFS := Segment.ofStmts_footprintSound (gridCta rank p) body
      refine ⟨hpend, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro b
        by_cases hb : b = gridAgent rank p
        · subst hb; left; simp [l, pureGridLaunch_next_finish, Next.cursor]
        · simp only [Function.update_of_ne hb]; exact hpc b
      · intro q hq hqReady
        by_cases hqp : q = p
        · subst hqp; simp [l, pureGridLaunch_next_finish, Next.cursor] at hqReady
        · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp (gridAgent_injective rank h)
          simp only [Function.update_of_ne hne] at hqReady
          have hSL1 : DistState.SameLocal (gridAgent rank q) σ₀ s.mem := hloc q hq hqReady
          have hSL2 : DistState.SameLocal (gridAgent rank q) s.mem σ' :=
            (hFS.confined s.mem σ' hrun').2 (gridAgent rank q)
              (gridAgent_not_within hqp) (gridAgent_not_within (Ne.symm hqp))
          exact sameLocal_trans hSL1 hSL2
      · intro q hq hqNone x hx
        by_cases hqp : q = p
        · subst hqp; exact hexp' x hx
        · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp (gridAgent_injective rank h)
          simp only [Function.update_of_ne hne] at hqNone
          have hnotWp : x ∉ (Segment.ofStmts (gridAgent rank p) body).writes s.mem :=
            fun hmemW => hDisjWW p hp q hq (Ne.symm hqp) x (hsubW hmemW) hx
          rw [hFS.frame s.mem σ' hrun' x hnotWp]
          exact hdone q hq hqNone x hx
      · intro x hnot
        have hnotp : x ∉ W p := hnot p hp (by simp [l, pureGridLaunch_next_finish, Next.cursor])
        have hnotSegW : x ∉ (Segment.ofStmts (gridAgent rank p) body).writes s.mem :=
          fun hm => hnotp (hsubW hm)
        rw [hFS.frame s.mem σ' hrun' x hnotSegW]
        refine hframe x (fun q hq hqNone => ?_)
        by_cases hqp : q = p
        · subst hqp; exact hnotp
        · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp (gridAgent_injective rank h)
          exact hnot q hq (by simpa [Function.update_of_ne hne] using hqNone)
      · intro i x hx
        by_cases hilt : i < s.history.length
        · rw [List.getElem?_append_left hilt] at hx
          obtain ⟨q, hq, r, wr, rfl, hr, hw, hqNone⟩ := hhist i x hx
          refine ⟨q, hq, r, wr, rfl, hr, hw, ?_⟩
          by_cases hqp : q = p
          · subst hqp; simp [atPC] at hqNone
          · have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp (gridAgent_injective rank h)
            simp [Function.update_of_ne hne, hqNone]
        · rw [List.getElem?_append_right (by omega)] at hx
          have hiEq : i = s.history.length := by
            rcases Nat.eq_or_lt_of_le (show s.history.length ≤ i by omega) with h | h
            · exact h.symm
            · have hge1 : [Occurrence.segment (gridAgent rank p)
                  ((Segment.ofStmts (gridAgent rank p) body).reads s.mem)
                  ((Segment.ofStmts (gridAgent rank p) body).writes s.mem)].length ≤ i - s.history.length := by
                simp; omega
              rw [List.getElem?_eq_none hge1] at hx
              cases hx
          subst hiEq
          simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
          subst hx
          exact ⟨p, hp, _, _, rfl, hsubR, hsubW, by simp [l, pureGridLaunch_next_finish, Next.cursor]⟩
      · intro i j q r1 w1 r2 w2 hi hj
        have hnoP : ∀ (k : Nat) rk wk,
            s.history[k]? = some (Occurrence.segment (gridAgent rank p) rk wk) → False := by
          intro k rk wk hk
          obtain ⟨q', _, _, _, heq, _, _, hq'None⟩ := hhist k _ hk
          have hqp' : gridAgent rank p = gridAgent rank q' := by
            injection heq
          have : p = q' := gridAgent_injective rank hqp'
          subst this
          simp [atPC] at hq'None
        by_cases hilt : i < s.history.length <;> by_cases hjlt : j < s.history.length
        · rw [List.getElem?_append_left hilt] at hi
          rw [List.getElem?_append_left hjlt] at hj
          exact huniq i j q r1 w1 r2 w2 hi hj
        · rw [List.getElem?_append_left hilt] at hi
          rw [List.getElem?_append_right (by omega)] at hj
          have hjEq : j = s.history.length := by
            rcases Nat.eq_or_lt_of_le (show s.history.length ≤ j by omega) with h | h
            · exact h.symm
            · have hge1 : [Occurrence.segment (gridAgent rank p)
                  ((Segment.ofStmts (gridAgent rank p) body).reads s.mem)
                  ((Segment.ofStmts (gridAgent rank p) body).writes s.mem)].length ≤ j - s.history.length := by
                simp; omega
              rw [List.getElem?_eq_none hge1] at hj
              cases hj
          subst hjEq
          simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq,
            Occurrence.segment.injEq] at hj
          have hqp : p = q := gridAgent_injective rank hj.1
          subst hqp
          exact absurd hi (hnoP i r1 w1)
        · rw [List.getElem?_append_right (by omega)] at hi
          rw [List.getElem?_append_left hjlt] at hj
          have hiEq : i = s.history.length := by
            rcases Nat.eq_or_lt_of_le (show s.history.length ≤ i by omega) with h | h
            · exact h.symm
            · have hge1 : [Occurrence.segment (gridAgent rank p)
                  ((Segment.ofStmts (gridAgent rank p) body).reads s.mem)
                  ((Segment.ofStmts (gridAgent rank p) body).writes s.mem)].length ≤ i - s.history.length := by
                simp; omega
              rw [List.getElem?_eq_none hge1] at hi
              cases hi
          subst hiEq
          simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq,
            Occurrence.segment.injEq] at hi
          have hqp : p = q := gridAgent_injective rank hi.1
          subst hqp
          exact absurd hj (hnoP j r2 w2)
        · have hiEq : i = s.history.length := by
            rw [List.getElem?_append_right (by omega)] at hi
            rcases Nat.eq_or_lt_of_le (show s.history.length ≤ i by omega) with h | h
            · exact h.symm
            · have hge1 : [Occurrence.segment (gridAgent rank p)
                  ((Segment.ofStmts (gridAgent rank p) body).reads s.mem)
                  ((Segment.ofStmts (gridAgent rank p) body).writes s.mem)].length ≤ i - s.history.length := by
                simp; omega
              rw [List.getElem?_eq_none hge1] at hi
              cases hi
          have hjEq : j = s.history.length := by
            rw [List.getElem?_append_right (by omega)] at hj
            rcases Nat.eq_or_lt_of_le (show s.history.length ≤ j by omega) with h | h
            · exact h.symm
            · have hge1 : [Occurrence.segment (gridAgent rank p)
                  ((Segment.ofStmts (gridAgent rank p) body).reads s.mem)
                  ((Segment.ofStmts (gridAgent rank p) body).writes s.mem)].length ≤ j - s.history.length := by
                simp; omega
              rw [List.getElem?_eq_none hge1] at hj
              cases hj
          exact hiEq.trans hjEq.symm
    | @fire a _ _ _ _ _ atPC _ _ =>
      rcases hpc a with hnone | ⟨_, _, _, hready⟩ <;> simp_all
    | deliver outstanding _ _ _ _ _ _ =>
      simp [hpend] at outstanding
  have hInvRun : ∀ {sched f}, Run l (l.initial σ₀) sched f →
      PureGridInv rank gridSize R W expected σ₀ f := by
    intro sched f r
    have go : ∀ {s u cs}, Run l s cs u →
        PureGridInv rank gridSize R W expected σ₀ s →
        PureGridInv rank gridSize R W expected σ₀ u := by
      intro s u cs run
      induction run with
      | nil => exact id
      | cons first _ ih => exact fun inv => ih (hInvStep inv first)
    exact go r hInvInit
  have hTraceEmpty : ∀ {f : Config Unit},
      PureGridInv rank gridSize R W expected σ₀ f → f.trace = [] := by
    intro f hI
    simp only [Machine.trace]
    rw [List.filterMap_eq_nil_iff]
    intro x hx
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    obtain ⟨_, _, _, _, heq, _, _, _⟩ := hI.2.2.2.2.2.1 i f.history[i] (List.getElem?_eq_getElem hi)
    rw [heq]; rfl
  have hStepEnabled : ∀ {f : Config Unit} {p : Nat},
      PureGridInv rank gridSize R W expected σ₀ f → p < gridSize →
      f.pc (gridAgent rank p) = some (.ready ()) →
      ∃ u, step l f (.agent (gridAgent rank p)) u := by
    intro f p hI hp hready
    have hagree : DistState.AgreesOn (R p) σ₀ f.mem := by
      intro x hx
      exact (hI.2.2.2.2.1 x (fun q hq _ hW => hDisjWR q hq p hp x hW hx)).symm
    have hlocal : DistState.SameLocal (gridAgent rank p) σ₀ f.mem := hI.2.2.1 p hp hready
    obtain ⟨hsubR, hsubW, σ', hrun', _⟩ := hSeg p hp f.mem hagree hlocal
    have htr := hTraceEmpty hI
    refine ⟨_, step.segment (l := l) (s := f) (a := gridAgent rank p) (pc := ())
      (seg := Segment.ofStmts (gridAgent rank p) body) (mem := σ')
      hready (hStartSeg p hp).symm rfl ?_ hrun'⟩
    intro x hx
    refine ⟨hAcc p hp x ?_, by simp [htr, InFlight, Transfer.pending]⟩
    rcases hx with hx | hx
    · exact Or.inl (hsubR hx)
    · exact Or.inr (hsubW hx)
  have hDRF : DRF l σ₀ := by
    intro sched f r hrace
    have hI := hInvRun r
    obtain ⟨i, j, x, y, addr, k, k', m, m', hlt, hi, hj, hax, hay, hwr, _, _⟩ := hrace
    obtain ⟨p, hp, rx, wx, rfl, hrx, hwx, _⟩ := hI.2.2.2.2.2.1 i x hi
    obtain ⟨q, hq, ry, wy, rfl, hry, hwy, _⟩ := hI.2.2.2.2.2.1 j y hj
    have hne : p ≠ q := by
      rintro rfl
      exact Nat.ne_of_lt hlt (hI.2.2.2.2.2.2 i j p rx wx ry wy hi hj)
    cases k <;> cases m <;> cases k' <;> cases m' <;>
      simp [Occurrence.access, AccessKind.writes] at hax hay hwr
    · exact hDisjWR q hq p hp addr (hwy hay) (hrx hax)
    · exact hDisjWR p hp q hq addr (hwx hax) (hry hay)
    · exact hDisjWW p hp q hq hne addr (hwx hax) (hwy hay)
  have hNoFault : ∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f := by
    intro sched f r hfault
    have hI := hInvRun r
    rcases hfault with ⟨a, cursor, hpc, hnostep, _⟩ | ⟨o, ho, _⟩
    · rcases hI.2.1 a with hnone | ⟨p, hp, rfl, hready⟩
      · simp [hnone] at hpc
      · exact hnostep (hStepEnabled hI hp hready)
    · simp [hI.1] at ho
  have hImpl : ImplementsAll l σ₀ (fun f =>
      (∀ p < gridSize, ∀ x ∈ W p, f.mem.cell x = expected x) ∧
      (∀ x, (∀ p < gridSize, x ∉ W p) → f.mem.cell x = σ₀.cell x)) := by
    refine ⟨⟨hSound, hDRF, hNoFault⟩, fun sched f r hcomp => ?_⟩
    have hI := hInvRun r
    exact ⟨fun p hp x hx => hI.2.2.2.1 p hp (hcomp.1 (gridAgent rank p)) x hx,
      fun x hx => hI.2.2.2.2.1 x (fun p hp _ => hx p hp)⟩
  have hCanComplete : CanCompleteFromEveryPrefix l σ₀ := by
    intro sched f r
    have hI := hInvRun r
    -- Finish remaining CTAs in order `k = 0, 1, …, gridSize - 1`.
    have hfinish : ∀ k ≤ gridSize, ∀ s, PureGridInv rank gridSize R W expected σ₀ s →
        (∀ p < gridSize, k ≤ p → s.pc (gridAgent rank p) = none) →
        ∃ rest g, Run l s rest g ∧ Complete g := by
      intro k
      induction k with
      | zero =>
        intro _ s hIs hall
        refine ⟨[], s, .nil s, ?_, fun o ho => by simp [hIs.1] at ho⟩
        intro a
        rcases hIs.2.1 a with hnone | ⟨p, hp, rfl, _⟩
        · exact hnone
        · exact hall p hp (Nat.zero_le _)
      | succ k ih =>
        intro hk s hIs hall
        have hklt : k < gridSize := by omega
        rcases hIs.2.1 (gridAgent rank k) with hnone | ⟨p, hp, heq, hready⟩
        · exact ih (by omega) s hIs (fun q hq hqk => by
            rcases Nat.eq_or_lt_of_le hqk with rfl | hgt
            · exact hnone
            · exact hall q hq hgt)
        · have hpk : p = k := (gridAgent_injective rank heq).symm
          subst p
          obtain ⟨u, hmv⟩ := hStepEnabled hIs hklt hready
          have hIu := hInvStep hIs hmv
          have huPc : ∀ q < gridSize, k ≤ q → u.pc (gridAgent rank q) = none := by
            intro q hq hqk
            cases hmv with
            | segment atPC _ _ _ _ =>
              by_cases hqk' : q = k
              · subst q
                simp [l, pureGridLaunch_next_finish, Next.cursor]
              · have hne : gridAgent rank q ≠ gridAgent rank k :=
                  fun h => hqk' (gridAgent_injective rank h)
                simp [Function.update_of_ne hne, hall q hq (by omega)]
            | fire atPC _ _ => simp [hready] at atPC
          obtain ⟨rest, g, hrun, hcomp⟩ := ih (by omega) u hIu huPc
          exact ⟨.agent (gridAgent rank k) :: rest, g, .cons hmv hrun, hcomp⟩
    exact hfinish gridSize (le_refl _) f hI (fun p hp hge => by omega)
  have hCompletes : Completes l σ₀ := by
    obtain ⟨sched, final, hrun, hcomp⟩ := hCanComplete [] (l.initial σ₀) (.nil _)
    exact ⟨sched, final, hrun, hcomp, hDRF sched final hrun⟩
  exact ⟨hSound, hDRF, hNoFault, hImpl, hCanComplete, hCompletes⟩

/-! ## K9 `_dequant_kernel` (T04:375–408): per-CTA execution and multi-CTA final memory -/

section K9
variable (out input scales : RegionName) (N G BM : Nat)

/-- K9's active read cells for CTA `p` on `m` rows. -/
private def k9CtaRead (m p : Nat) (c : BlockCell) : Prop :=
  (c.1 = input ∧ ∃ r < BM, p * BM + r < m ∧ ∃ col < N, c.2 = (p * BM + r) * N + col) ∨
  (c.1 = scales ∧ ∃ r < BM, p * BM + r < m ∧ ∃ g < N / G, c.2 = (p * BM + r) * (N / G) + g)

/-- K9's active write cells for CTA `p` on `m` rows. -/
private def k9CtaWrite (m p : Nat) (c : BlockCell) : Prop :=
  c.1 = out ∧ ∃ r < BM, p * BM + r < m ∧ ∃ col < N, c.2 = (p * BM + r) * N + col

/-- Loop invariant for K9 execution in CTA `p` before iteration `i = cur`,
tracking both registers (`k9Inv`) and the prefix of columns `< min (cur * G) N`. -/
private def k9ExecInv (m p : Nat) (mem₀ : RegionName → Nat → MemCell) (cur : Nat) (t : BlockState) : Prop :=
  k9Inv out input scales N G BM m p cur t ∧
  (∀ r < BM, p * BM + r < m → ∀ col < min (cur * G) N,
    t.mem out ((p * BM + r) * N + col) =
      dequantElemCell (mem₀ input ((p * BM + r) * N + col))
        (mem₀ scales ((p * BM + r) * (N / G) + col / G))) ∧
  (∀ reg off,
    (∀ r < BM, p * BM + r < m → ∀ col < min (cur * G) N,
      (reg, off) ≠ (out, (p * BM + r) * N + col)) →
    t.mem reg off = mem₀ reg off)

private theorem k9_loop_exec (m p : Nat) (mem₀ : RegionName → Nat → MemCell)
    (hG : 0 < G) (hGN : G ∣ N) (hOI : out ≠ input) (hOS : out ≠ scales)
    (cur : Nat) (t : BlockState)
    (hcur : cur < N / G) (hI : k9ExecInv out input scales N G BM m p mem₀ cur t) :
    ExecInv (k9CtaRead input scales N G BM m p) (k9CtaWrite out N BM m p)
      (k9Loop N G BM) (t.setReg "i" .nat [] (Tile.scalar cur))
      (k9ExecInv out input scales N G BM m p mem₀ (cur + 4)) := by
  have hcols := (Nat.mul_le_mul_right G hcur.le).trans (Nat.div_mul_le_self N G)
  have hNd : (N / G) * G = N := Nat.div_mul_cancel hGN
  obtain ⟨⟨hm, ⟨vr, hvr, hvrd⟩, ⟨vc, hvc, hvcd⟩, ⟨vi, hvi, hvid⟩, ⟨vs, hvs, hvsd⟩, ⟨vo, hvo, hvod⟩⟩,
    hwritten, hframe⟩ := hI
  have hmemInput : ∀ o, t.mem input o = mem₀ input o := fun o =>
    hframe input o (fun _ _ _ _ _ heq => hOI (congrArg Prod.fst heq).symm)
  have hmemScales : ∀ o, t.mem scales o = mem₀ scales o := fun o =>
    hframe scales o (fun _ _ _ _ _ heq => hOS (congrArg Prod.fst heq).symm)
  let t0 := t.setReg "i" .nat [] (Tile.scalar cur)
  let gmFn : TileIndex [BM, 4 * G] → Bool := fun idx =>
    decide (((p * BM + idx.1.val : Nat) : Int) < (m : Int)) && decide (idx.2.1.val < N - cur * G)
  let smFn : TileIndex [BM, 4] → Bool := fun idx =>
    decide (((p * BM + idx.1.val : Nat) : Int) < (m : Int)) && decide (idx.2.1.val < N / G - cur)
  have hgmEv : evalOp
      (.boolAnd Broadcast.nil.consL.consR
        (.lt .int .scalarR (Op.castNatToInt (shape := [BM, 1]) (Op.expandDim 1 (.ref .nat [BM] "off_m"))) (.ref .int [] "m"))
        (.lt .nat .scalarR (Op.expandDim 0 (.ref .nat [4 * G] "off_n"))
          (maskDiff (.constNat N) (.mul .nat .nil (.ref .nat [] "i") (.constNat G)))))
      t0 = some ⟨gmFn⟩ := by
    simp [maskDiff, TileShape.allIndices, Tile.cop, Tile.bop, ComparableDType.ge, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, hcur.le, hcols,
      t0, evalOp, evalOp_col, evalOp_row, hm, hvr, hvc]
    apply funext
    rintro ⟨r, j, ⟨⟩⟩
    simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, hvrd, hvcd, gmFn]
  unfold k9Loop
  refine execInv_pure (by simp [opReads, opReads_col, opReads_row]) hgmEv ?_
  have hsmEv : evalOp
      (.boolAnd Broadcast.nil.consL.consR
        (.lt .int .scalarR (Op.castNatToInt (shape := [BM, 1]) (Op.expandDim 1 (.ref .nat [BM] "off_m"))) (.ref .int [] "m"))
        (.lt .nat .scalarR (Op.expandDim 0 (.arange 4))
          (maskDiff (.constNat (N / G)) (.ref .nat [] "i"))))
      (t0.setReg "group_mask" .bool [BM, 4 * G] ⟨gmFn⟩) = some ⟨smFn⟩ := by
    simp [maskDiff, TileShape.allIndices, Tile.cop, Tile.bop, ComparableDType.ge, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, hcur.le, hcols,
      t0, evalOp, evalOp_col, evalOp_row, hm, hvr]
    apply funext
    rintro ⟨r, u, ⟨⟩⟩
    simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, hvrd, smFn] <;> rfl
  refine execInv_pure (by simp [opReads, opReads_col, opReads_row]) hsmEv ?_
  let t2 := (t0.setReg "group_mask" .bool [BM, 4 * G] ⟨gmFn⟩).setReg "scale_mask" .bool [BM, 4] ⟨smFn⟩
  let l0Fn : TileIndex [BM, 4 * G] → WithBot ℝ := fun idx =>
    if gmFn idx then
      some (readCellReal .f8e4 (mem₀ input ((p * BM + idx.1.val) * N + (idx.2.1.val + cur * G))))
    else some 0
  have hl0Ev : evalOp
      (.load .f8e4 (.ptr (.ref .ptr [BM, 4 * G] "input_ptrs"))
        (.maskOther (.ref .bool [BM, 4 * G] "group_mask")
          ((Op.castFloat .real .f8e4 (.const 0.0)).broadcast [BM, 4 * G])))
      t2 = some ⟨l0Fn⟩ := by
    have hvi2 : t2.regs .ptr [BM, 4 * G] "input_ptrs" = some vi := by simp [t2, t0, hvi]
    have hgm2 : t2.regs .bool [BM, 4 * G] "group_mask" = some ⟨gmFn⟩ := by simp [t2]
    have h0 : (0.0 : ℝ) = 0 := by norm_num
    simp only [evalOp.eq_def]
    simp [hvi2, hgm2, FloatDType.cast, h0]
    funext ⟨r, j, u⟩
    cases u
    simp only [l0Fn, hvid]
    by_cases hact : gmFn (r, j, ()) = Bool.true
    · simp only [hact, ↓reduceIte]
      have hrv := readMemValue_eq_some_readCellReal .f8e4 t2 input ((p * BM + r.val) * N + (j.val + cur * G))
      simpa [FloatDType.ofReal, FloatDType.ofWithBot, t2, t0, hmemInput] using hrv
    · simp [hact]
  let t3 := t2.setReg "__veritile_load_0" .f8e4 [BM, 4 * G] ⟨l0Fn⟩
  refine execInv_cons (by show stepStmt _ t2 = some t3; simp only [stepStmt, hl0Ev]; rfl) ?_ (fun _ hc => by simp [stmtFoot] at hc) ?_
  · intro c hc
    have hvi2 : t2.regs .ptr [BM, 4 * G] "input_ptrs" = some vi := by simp [t2, t0, hvi]
    have hgm2 : t2.regs .bool [BM, 4 * G] "group_mask" = some ⟨gmFn⟩ := by simp [t2]
    rw [stmtFoot] at hc
    dsimp only at hc
    change c ∈ opReads _ t2 at hc
    have hc' := Eq.mp (congrArg (c ∈ ·) (opReads_load_maskOther "input_ptrs" "group_mask" _ t2
      ((opReads_broadcast _ _).trans (opReads_castFloat_const _ _)))) hc
    obtain ⟨⟨r, j, u⟩, hg, rfl⟩ := mem_accessCells_ptr_maskOther _ _ _ t2 vi ⟨gmFn⟩ hvi2 hgm2 hc'
    cases u
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hg
    rw [hvid]
    exact Or.inl ⟨rfl, r.val, r.isLt, by omega, j.val + cur * G, by omega, rfl⟩
  have hgEv : evalOp (.reshape [BM * 4, G] (.ref .f8e4 [BM, 4 * G] "__veritile_load_0")) t3 =
      some (Tile.reshape (outShape := [BM * 4, G]) (⟨l0Fn⟩ : Tile .f8e4 [BM, 4 * G])) := by
    simp [evalOp, t3]
  refine execInv_pure (by simp [opReads]) hgEv ?_
  let t4 := t3.setReg "group" .f8e4 [BM * 4, G] (Tile.reshape (⟨l0Fn⟩ : Tile .f8e4 [BM, 4 * G]))
  let l1Fn : TileIndex [BM, 4] → WithBot ℝ := fun idx =>
    if smFn idx then
      some (readCellReal .real (mem₀ scales ((p * BM + idx.1.val) * (N / G) + (idx.2.1.val + cur))))
    else some 0
  have hl1Ev : evalOp
      (.load .real (.ptr (.ref .ptr [BM, 4] "input_scale_ptrs"))
        (.maskOther (.ref .bool [BM, 4] "scale_mask") ((Op.const 0.0).broadcast [BM, 4])))
      t4 = some ⟨l1Fn⟩ := by
    have hvs4 : t4.regs .ptr [BM, 4] "input_scale_ptrs" = some vs := by simp [t4, t3, t2, t0, hvs]
    have hsm4 : t4.regs .bool [BM, 4] "scale_mask" = some ⟨smFn⟩ := by simp [t4, t3, t2]
    simp [evalOp, hvs4, hsm4]
    funext ⟨r, u, un⟩
    cases un
    simp only [l1Fn, hvsd]
    by_cases hact : smFn (r, u, ()) = Bool.true
    · simp only [hact, ↓reduceIte]
      have hrv := readMemValue_eq_some_readCellReal .real t4 scales ((p * BM + r.val) * (N / G) + (u.val + cur))
      simpa [FloatDType.ofReal, FloatDType.ofWithBot, t4, t3, t2, t0, hmemScales] using hrv
    · have h0 : (0.0 : ℝ) = 0 := by norm_num
      simp [hact, h0]
  let t5 := t4.setReg "__veritile_load_1" .real [BM, 4] ⟨l1Fn⟩
  refine execInv_cons (by
      show stepStmt _ t4 = some t5
      simp only [stepStmt]
      change (evalOp (.load .real (.ptr (.ref .ptr [BM, 4] "input_scale_ptrs"))
        (.maskOther (.ref .bool [BM, 4] "scale_mask") ((Op.const 0.0).broadcast [BM, 4]))) t4).bind _ = some t5
      rw [hl1Ev]; rfl) ?_ (fun _ hc => by simp [stmtFoot] at hc) ?_
  · intro c hc
    have hvs4 : t4.regs .ptr [BM, 4] "input_scale_ptrs" = some vs := by simp [t4, t3, t2, t0, hvs]
    have hsm4 : t4.regs .bool [BM, 4] "scale_mask" = some ⟨smFn⟩ := by simp [t4, t3, t2]
    rw [stmtFoot] at hc
    dsimp only at hc
    change c ∈ opReads (.load .real (.ptr (.ref .ptr [BM, 4] "input_scale_ptrs"))
      (.maskOther (.ref .bool [BM, 4] "scale_mask") ((Op.const 0.0).broadcast [BM, 4]))) t4 at hc
    rw [opReads_load_maskOther _ _ _ _ (by rw [opReads_broadcast, opReads])] at hc
    obtain ⟨⟨r, u, un⟩, hg, rfl⟩ := mem_accessCells_ptr_maskOther _ _ _ t4 vs ⟨smFn⟩ hvs4 hsm4 hc
    cases un
    simp only [smFn, Bool.and_eq_true, decide_eq_true_eq] at hg
    rw [hvsd]
    exact Or.inr ⟨rfl, r.val, r.isLt, by omega, u.val + cur, by omega, rfl⟩
  have hscEv : evalOp (.reshape [BM * 4, 1] (.ref .real [BM, 4] "__veritile_load_1")) t5 =
      some (Tile.reshape (outShape := [BM * 4, 1]) (⟨l1Fn⟩ : Tile .real [BM, 4])) := by
    simp [evalOp, t5]
  refine execInv_pure (by simp [opReads]) hscEv ?_
  let t6 := t5.setReg "scale" .real [BM * 4, 1] (Tile.reshape (⟨l1Fn⟩ : Tile .real [BM, 4]))
  let gTile : Tile .f8e4 [BM * 4, G] := Tile.reshape (⟨l0Fn⟩ : Tile .f8e4 [BM, 4 * G])
  let sTile : Tile .real [BM * 4, 1] := Tile.reshape (⟨l1Fn⟩ : Tile .real [BM, 4])
  let deqTile : Tile .bf16 [BM * 4, G] :=
    ⟨fun i => FloatDType.real.cast .bf16 (WithBot.realMul
      (FloatDType.f8e4.cast .real (gTile.data i))
      (sTile.data (Broadcast.nil.consR.consSame.rightIndex i)))⟩
  have hdeqEv : evalOp
      (.castFloat .real .bf16 (.withPrecision .real .fp32
        (.mul .real Broadcast.nil.consR.consSame
          (.castFloat .f8e4 .real (.ref .f8e4 [BM * 4, G] "group")) (.ref .real [BM * 4, 1] "scale"))))
      t6 = some deqTile := by
    have hg6 : t6.regs .f8e4 [BM * 4, G] "group" = some gTile := by simp [t6, t5, t4, gTile]
    have hs6 : t6.regs .real [BM * 4, 1] "scale" = some sTile := by simp [t6, sTile]
    rw [evalOp_castFloat, evalOp_withPrecision, evalOp, evalOp_castFloat]
    simp [hg6, hs6, deqTile, tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]
  refine execInv_pure (by simp [opReads.eq_def]) hdeqEv ?_
  let t7 := t6.setReg "deq" .bf16 [BM * 4, G] deqTile
  let outTile : Tile .bf16 [BM, 4 * G] := Tile.reshape deqTile
  have houtEv : evalOp (.reshape [BM, 4 * G] (.ref .bf16 [BM * 4, G] "deq")) t7 = some outTile := by
    simp [evalOp, t7, outTile]
  have hvo7 : t7.regs .ptr [BM, 4 * G] "out_ptrs" = some vo := by
    simp [t7, t6, t5, t4, t3, t2, t0, hvo]
  have hgm7 : t7.regs .bool [BM, 4 * G] "group_mask" = some ⟨gmFn⟩ := by
    simp [t7, t6, t5, t4, t3, t2]
  let t8 := (TileShape.allIndices [BM, 4 * G]).foldl
    (fun acc i =>
      let pt := vo.data i
      if gmFn i then acc.writeMemTyped .bf16 pt.1 pt.2 (outTile.data i) else acc) t7
  have hstoreStep : stepStmt
      (.store .bf16 [BM, 4 * G] (.ptr (.ref .ptr [BM, 4 * G] "out_ptrs"))
        (.reshape [BM, 4 * G] (.ref .bf16 [BM * 4, G] "deq")) (.mask (.ref .bool [BM, 4 * G] "group_mask")))
      t7 = some t8 := by
    simp [stepStmt, houtEv, hvo7, hgm7, t8]
  -- Exact value stored by every active lane `(r, j)` of `outTile`:
  have houtActive : ∀ (r : Fin BM) (j : Fin (4 * G)),
      gmFn (r, j, ()) = Bool.true →
      outTile.data (r, j, ()) =
        some (dequantElemVal
          (mem₀ input ((p * BM + r.val) * N + (j.val + cur * G)))
          (mem₀ scales ((p * BM + r.val) * (N / G) + (j.val + cur * G) / G))) := by
    intro r j hact
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hact
    let u : Nat := j.val / G
    let l : Nat := j.val % G
    have hu4 : u < 4 := (Nat.div_lt_iff_lt_mul hG).mpr j.isLt
    have hlG : l < G := Nat.mod_lt j.val hG
    have hjEq : u * G + l = j.val := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod j.val G
    have hrgLt : r.val * 4 + u < BM * 4 := by
      have : r.val * 4 + 4 = (r.val + 1) * 4 := by ring
      have : (r.val + 1) * 4 ≤ BM * 4 := Nat.mul_le_mul_right 4 r.isLt
      omega
    let rg : Fin (BM * 4) := ⟨r.val * 4 + u, hrgLt⟩
    let lf : Fin G := ⟨l, hlG⟩
    let uf : Fin 4 := ⟨u, hu4⟩
    -- Unfold `outTile = reshape deqTile`
    have hlin1 : TileShape.linearIndex [BM, 4 * G] (r, j, ()) = rg.val * G + lf.val := by
      simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, rg, lf]
      calc r.val * (4 * G) + j.val
          = r.val * (4 * G) + (u * G + l) := by rw [hjEq]
        _ = (r.val * 4 + u) * G + l := by ring
    have hout1 : outTile.data (r, j, ()) = deqTile.data (rg, lf, ()) := by
      simp only [outTile, Tile.reshape, hlin1, allIndices_two_getElem? (BM * 4) G rg lf]
    -- Unfold `gTile = reshape l0`
    have hlin2 : TileShape.linearIndex [BM * 4, G] (rg, lf, ()) = r.val * (4 * G) + j.val := by
      simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, rg, lf]
      calc (r.val * 4 + u) * G + l
          = r.val * (4 * G) + (u * G + l) := by ring
        _ = r.val * (4 * G) + j.val := by rw [hjEq]
    have hg1 : gTile.data (rg, lf, ()) = l0Fn (r, j, ()) := by
      simp only [gTile, Tile.reshape, hlin2, allIndices_two_getElem? BM (4 * G) r j]
    -- Unfold `sTile = reshape l1`
    have hlin3 : TileShape.linearIndex [BM * 4, 1] (rg, ⟨0, by decide⟩, ()) = r.val * 4 + uf.val := by
      simp [TileShape.linearIndex, TileShape.product, rg, uf]
    have hs1 : sTile.data (rg, ⟨0, by decide⟩, ()) = l1Fn (r, uf, ()) := by
      simp only [sTile, Tile.reshape, hlin3, allIndices_two_getElem? BM 4 r uf]
    have hsmAct : smFn (r, uf, ()) = Bool.true := by
      simp only [smFn, Bool.and_eq_true, decide_eq_true_eq, uf]
      refine ⟨hact.1, ?_⟩
      have h1 : (cur + u) * G + l < (N / G) * G := by
        calc (cur + u) * G + l = cur * G + (u * G + l) := by ring
          _ = cur * G + j.val := by rw [hjEq]
          _ < N := by omega
          _ = (N / G) * G := hNd.symm
      have h2 : cur + u < N / G := by
        by_contra hge
        have : (N / G) * G ≤ (cur + u) * G := Nat.mul_le_mul_right G (by omega)
        omega
      omega
    have hgmAct : gmFn (r, j, ()) = Bool.true := by
      simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq]; exact hact
    have hdivEq : (j.val + cur * G) / G = u + cur := by
      rw [Nat.add_mul_div_right _ _ hG]
    rw [hout1]
    simp only [deqTile, Broadcast.rightIndex, hg1, hs1, l0Fn, l1Fn, hgmAct, hsmAct, ↓reduceIte,
      FloatDType.cast, FloatDType.f8e4_toWithBot, FloatDType.real_ofWithBot,
      FloatDType.real_toWithBot, FloatDType.bf16_ofWithBot,
      dequantElemVal, uf, hdivEq]
    rfl
  -- Pairwise distinctness of active `vo` destinations:
  have hvoAgree : ∀ x ∈ TileShape.allIndices [BM, 4 * G], ∀ y ∈ TileShape.allIndices [BM, 4 * G],
      gmFn x = Bool.true → gmFn y = Bool.true → vo.data x = vo.data y →
      FloatDType.bf16.storeValue (outTile.data x) = FloatDType.bf16.storeValue (outTile.data y) := by
    intro ⟨rx, jx, ⟨⟩⟩ _ ⟨ry, jy, ⟨⟩⟩ _ hax hay hptr
    simp only [hvod, Prod.mk.injEq, true_and] at hptr
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hax hay
    have hNpos : 0 < N := by omega
    have hrow : p * BM + rx.val = p * BM + ry.val := by
      have hdiv := congrArg (· / N) hptr
      dsimp only at hdiv
      rw [row_col_div (by omega : jx.val + cur * G < N),
        row_col_div (by omega : jy.val + cur * G < N)] at hdiv
      exact hdiv
    have hrxry : rx = ry := Fin.ext (by omega)
    have hjxjy : jx = jy := Fin.ext (by
      rw [hrow] at hptr; omega)
    subst hrxry; subst hjxjy; rfl
  have hfold := foldl_writeMemTyped_ptr .bf16 gmFn vo.data outTile.data
    (TileShape.allIndices [BM, 4 * G]) t7 hvoAgree
  refine execInv_cons hstoreStep ?_ ?_ ?_
  · intro c hc
    simp [stmtFoot, memReads, maskReads, opReads] at hc
  · intro c hc
    simp only [stmtFoot] at hc
    obtain ⟨⟨r, j, un⟩, hg, rfl⟩ := mem_accessCells_ptr_mask _ _ t7 vo ⟨gmFn⟩ hvo7 hgm7 hc
    cases un
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hg
    rw [hvod]
    exact ⟨rfl, r.val, r.isLt, by omega, j.val + cur * G, by omega, rfl⟩
  have hreg8 : t8.regs = t7.regs := step_store_regs hstoreStep
  have hniEv : evalOp (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "input_ptrs")
      (.mul .nat .nil (.constNat 4) (.constNat G))) t8 =
      some (Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G))) := by
    simp [evalOp, hreg8, t7, t6, t5, t4, t3, t2, t0, hvi, tile_bop_nat_mul_scalar]
  refine execInv_pure (by simp [opReads]) hniEv ?_
  have hnsEv : evalOp (.ptrAdd .scalarR (.ref .ptr [BM, 4] "input_scale_ptrs") (.constNat 4))
      (t8.setReg "input_ptrs" .ptr [BM, 4 * G] (Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G)))) =
      some (Tile.ptrAdd .scalarR vs (Tile.scalar 4)) := by
    simp [evalOp, hreg8, t7, t6, t5, t4, t3, t2, t0, hvs]
  refine execInv_pure (by simp [opReads]) hnsEv ?_
  have hnoEv : evalOp (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "out_ptrs")
      (.mul .nat .nil (.constNat 4) (.constNat G)))
      ((t8.setReg "input_ptrs" .ptr [BM, 4 * G] (Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G)))).setReg
        "input_scale_ptrs" .ptr [BM, 4] (Tile.ptrAdd .scalarR vs (Tile.scalar 4))) =
      some (Tile.ptrAdd .scalarR vo (Tile.scalar (4 * G))) := by
    simp [evalOp, hreg8, t7, t6, t5, t4, t3, t2, t0, hvo, tile_bop_nat_mul_scalar]
  refine execInv_pure (by simp [opReads]) hnoEv ?_
  refine execInv_nil ⟨?_, ?_, ?_⟩
  · -- `k9Inv ... (cur + 4)`
    refine ⟨by simp [hreg8, t7, t6, t5, t4, t3, t2, t0, hm],
      ⟨vr, by simp [hreg8, t7, t6, t5, t4, t3, t2, t0, hvr], hvrd⟩,
      ⟨vc, by simp [hreg8, t7, t6, t5, t4, t3, t2, t0, hvc], hvcd⟩,
      ⟨Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G)), by simp,
        fun r j => by simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, hvid]; ring⟩,
      ⟨Tile.ptrAdd .scalarR vs (Tile.scalar 4), by simp,
        fun r u => by simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, hvsd]; ring⟩,
      ⟨Tile.ptrAdd .scalarR vo (Tile.scalar (4 * G)), by simp,
        fun r j => by simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, hvod]; ring⟩⟩
  · -- Written outputs up to `min ((cur + 4) * G) N`
    intro r hr hrm col hcol
    change t8.mem out ((p * BM + r) * N + col) = _
    have hcur4 : (cur + 4) * G = cur * G + 4 * G := by ring
    have hcolN : col < N := lt_of_lt_of_le hcol (Nat.min_le_right _ _)
    have hcolCur4 : col < (cur + 4) * G := lt_of_lt_of_le hcol (Nat.min_le_left _ _)
    by_cases hprev : col < cur * G
    · have hnotNew : ∀ x ∈ TileShape.allIndices [BM, 4 * G], gmFn x = Bool.true →
          (out, (p * BM + r) * N + col) ≠ vo.data x := by
        intro ⟨rx, jx, ⟨⟩⟩ _ hax heq
        simp only [hvod, Prod.mk.injEq, true_and] at heq
        simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hax
        have hNpos : 0 < N := by omega
        have hmod := congrArg (· % N) heq
        dsimp only at hmod
        rw [row_col_mod hcolN, row_col_mod (by omega : jx.val + cur * G < N)] at hmod
        omega
      exact (hfold.2 out ((p * BM + r) * N + col) hnotNew).trans
        (hwritten r hr hrm col (lt_min hprev hcolN))
    · let j : Nat := col - cur * G
      have hjLt : j < 4 * G := by omega
      let rf : Fin BM := ⟨r, hr⟩
      let jf : Fin (4 * G) := ⟨j, hjLt⟩
      have hact : gmFn (rf, jf, ()) = Bool.true := by
        simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq, rf, jf, j]
        omega
      have hptr : vo.data (rf, jf, ()) = (out, (p * BM + r) * N + col) := by
        rw [hvod]; simp only [rf, jf, j, Prod.mk.injEq, true_and]; omega
      have hmem := hfold.1 (rf, jf, ()) (TileShape.mem_allIndices [BM, 4 * G] _) hact
      rw [hptr] at hmem
      refine hmem.trans ?_
      rw [houtActive rf jf hact]
      have hcolEq : jf.val + cur * G = col := by simp only [jf, j]; omega
      simp [rf, hcolEq, dequantElemCell, FloatDType.ofReal, FloatDType.storeValue]
  · -- Frame outside `min ((cur + 4) * G) N`
    intro reg off hnot
    change t8.mem reg off = mem₀ reg off
    have hcur4 : (cur + 4) * G = cur * G + 4 * G := by ring
    have hnotNew : ∀ x ∈ TileShape.allIndices [BM, 4 * G], gmFn x = Bool.true →
        (reg, off) ≠ vo.data x := by
      intro ⟨rx, jx, ⟨⟩⟩ _ hax heq
      rw [hvod] at heq
      simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hax
      exact hnot rx.val rx.isLt (by omega) (jx.val + cur * G)
        (lt_min (by have := jx.isLt; omega) (by omega)) heq
    exact (hfold.2 reg off hnotNew).trans (hframe reg off (fun r hr hrm col hcol =>
      hnot r hr hrm col (lt_of_lt_of_le hcol (min_le_min_right N (Nat.mul_le_mul_right G (by omega))))))

/-- Private single-CTA execution witness theorem for K9 (`_dequant_kernel`, `T04:375–408`). -/
private theorem k9_cta_exec (m : Nat) (s : BlockState)
    (hG : 0 < G) (hGN : G ∣ N) (hOI : out ≠ input) (hOS : out ≠ scales)
    (hm : s.regs .int [] "m" = some (Tile.scalar (m : Int))) :
    ExecInv (k9CtaRead input scales N G BM m (s.pids 0))
      (k9CtaWrite out N BM m (s.pids 0))
      (_dequant_kernel out input scales N G BM).toAlgKernel.body s
      (fun s' =>
        (∀ r < BM, s.pids 0 * BM + r < m → ∀ col < N,
          s'.mem out ((s.pids 0 * BM + r) * N + col) =
            dequantElemCell (s.mem input ((s.pids 0 * BM + r) * N + col))
              (s.mem scales ((s.pids 0 * BM + r) * (N / G) + col / G))) ∧
        (∀ reg off,
          (∀ r < BM, s.pids 0 * BM + r < m → ∀ col < N,
            (reg, off) ≠ (out, (s.pids 0 * BM + r) * N + col)) →
          s'.mem reg off = s.mem reg off)) := by
  rw [k9_body]
  unfold k9Body
  refine execInv_pure_bind (by simp [opReads]) (by simp) (fun vp hvp => ?_)
  refine execInv_pure_bind (by simp [opReads]) (by simp) (fun vr hvr => ?_)
  refine execInv_pure_bind (by simp [opReads]) (by simp) (fun vc hvc => ?_)
  refine execInv_pure_bind (by simp [opReads, opReads_col, opReads_row])
    (by simp [evalOp, evalOp_col, evalOp_row]) (fun vi hvi => ?_)
  refine execInv_pure_bind (by simp [opReads, opReads_col, opReads_row])
    (by simp [evalOp, evalOp_col, evalOp_row]) (fun vs hvs => ?_)
  refine execInv_pure_bind (by simp [opReads, opReads_col, opReads_row])
    (by simp [evalOp, evalOp_col, evalOp_row]) (fun vo hvo => ?_)
  refine execInv_weaken (execInv_forRangeDyn_const "i" (N / G) 4 (by decide) (k9Loop N G BM)
    (k9ExecInv out input scales N G BM m (s.pids 0) s.mem) _
    (by
      simp at hvp; subst hvp
      simp at hvr hvc
      simp [evalOp, evalOp_col, evalOp_row, ← hvr, ← hvc] at hvi hvs hvo
      refine ⟨⟨by simp [hm],
        ⟨vr, by simp, fun r => by rw [← hvr]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩,
        ⟨vc, by simp, fun j => by rw [← hvc]; simp [tile_elementwise]⟩,
        ⟨vi, by simp, fun r j => by rw [← hvi]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩,
        ⟨vs, by simp, fun r u => by rw [← hvs]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩,
        ⟨vo, by simp, fun r j => by rw [← hvo]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩⟩,
        fun _ _ _ col hcol => by simp at hcol,
        fun _ _ _ => rfl⟩)
    (fun cur t hcur hI => k9_loop_exec out input scales N G BM m (s.pids 0) s.mem hG hGN hOI hOS cur t hcur hI)) ?_
  rintro s' ⟨fcur, hfcur, _, hwr, hfr⟩
  have hmin : min (fcur * G) N = N := by
    apply Nat.min_eq_right
    calc N = (N / G) * G := (Nat.div_mul_cancel hGN).symm
      _ ≤ fcur * G := Nat.mul_le_mul_right G hfcur
  rw [hmin] at hwr hfr
  exact ⟨hwr, hfr⟩

/-- Distributed launch of K9 (`_dequant_kernel`, `T04:375–408`) on `rank` with
`gridSize` 1-D CTAs. -/
noncomputable def dequantLaunch (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) : Launch Unit :=
  pureGridLaunch (_dequant_kernel out input scales N G BM).toAlgKernel.body rank gridSize symm reach w

/-- Initialization predicate for K9: every launched CTA's scalar register `"m"`
holds `m`. -/
def DequantInit (rank : Rank) (gridSize m : Nat) (σ : DistState) : Prop :=
  ∀ p < gridSize, (σ.view (gridAgent rank p)).regs .int [] "m" = some (Tile.scalar (m : Int))

/-- Every-schedule final-memory postcondition for K9 (`_dequant_kernel`),
parameterized by an uninterpreted elementwise function `dq : MemCell → MemCell → MemCell`:
every active output cell `(out, r * N + c)` (`r < m`, `c < N`) receives `dq`
applied solely to its single input cell and its single group scale cell, and
every other physical address across all ranks and regions keeps its initial cell
unchanged. No floating-point values are claimed (owner decision c2 (a) / Q2 (b)). -/
def DequantPost (dq : MemCell → MemCell → MemCell) (m : Nat) (rank : Rank)
    (init : DistState) (f : Config Unit) : Prop :=
  (∀ r < m, ∀ c < N,
    f.mem.cell ⟨.global rank, out, r * N + c⟩ =
      dq (init.cell ⟨.global rank, input, r * N + c⟩)
         (init.cell ⟨.global rank, scales, r * (N / G) + c / G⟩)) ∧
  (∀ p : Addr,
    (∀ r < m, ∀ c < N, p ≠ ⟨.global rank, out, r * N + c⟩) →
    f.mem.cell p = init.cell p)

/-- Signed (K-T04 follow-up, #1374). Unconditional `SoundLaunch` for K9 (`_dequant_kernel`). -/
theorem dequant_launch_sound (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (dequantLaunch out input scales N G BM rank gridSize symm reach w) :=
  pureGridLaunch_soundLaunch _ rank gridSize symm reach w

/-- Signed (K-T04 follow-up, #1374). **Every-schedule final-memory correctness of K9 (`_dequant_kernel`, T04:375–408).**
For any rank, covering 1-D grid (`m ≤ gridSize * BM`), `0 < G`, `0 < BM`,
`G ∣ N`, plain distinct output region (`out ≠ input`, `out ≠ scales`), any
`symm`, any `ShmemReach`, and any `CellWrites`, there exists a single
uninterpreted elementwise function `dq : MemCell → MemCell → MemCell`
(independent of initial state, row, column, and schedule) such that for every
initial distributed state satisfying `DequantInit`:
- `ImplementsAll` against `DequantPost dq` (every complete schedule yields exact
  placement, single-element + single-scale input dependency, and full frame
  preservation),
- `Completes` and `CanCompleteFromEveryPrefix` (all-prefix progress).
No floating-point values are claimed (owner decision c2 (a) / Q2 (b)). -/
theorem dequant_launch_final_memory (rank : Rank) (gridSize m : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hG : 0 < G) (hBM : 0 < BM) (hGN : G ∣ N) (hCover : m ≤ gridSize * BM)
    (hOutPlain : PlainRegion out) (hInPlain : PlainRegion input) (hScPlain : PlainRegion scales)
    (hOI : out ≠ input) (hOS : out ≠ scales) :
    let l := dequantLaunch out input scales N G BM rank gridSize symm reach w
    ∃ (dq : MemCell → MemCell → MemCell),
      ∀ init, DequantInit rank gridSize m init →
        ImplementsAll l init (DequantPost out input scales N G dq m rank init) ∧
        Completes l init ∧
        CanCompleteFromEveryPrefix l init := by
  intro l
  refine ⟨dequantElemCell, fun σ₀ hInit => ?_⟩
  let R : Nat → Set Addr := fun p =>
    {a | (∃ r < BM, p * BM + r < m ∧ ∃ c < N, a = ⟨.global rank, input, (p * BM + r) * N + c⟩) ∨
         (∃ r < BM, p * BM + r < m ∧ ∃ g < N / G, a = ⟨.global rank, scales, (p * BM + r) * (N / G) + g⟩)}
  let W : Nat → Set Addr := fun p =>
    {a | ∃ r < BM, p * BM + r < m ∧ ∃ c < N, a = ⟨.global rank, out, (p * BM + r) * N + c⟩}
  let expected : Addr → MemCell := fun a =>
    dequantElemCell
      (σ₀.cell ⟨.global rank, input, a.offset⟩)
      (σ₀.cell ⟨.global rank, scales, (a.offset / N) * (N / G) + (a.offset % N) / G⟩)
  have hDisjWW : ∀ p < gridSize, ∀ q < gridSize, p ≠ q → ∀ x, x ∈ W p → x ∈ W q → False := by
    intro p _ q _ hne x ⟨rp, hrp, _, cp, hcp, hxp⟩ ⟨rq, hrq, _, cq, hcq, hxq⟩
    have hoff : (p * BM + rp) * N + cp = (q * BM + rq) * N + cq := by
      have := hxp.symm.trans hxq
      injection this
    have hrow : p * BM + rp = q * BM + rq := by
      have hdiv := congrArg (· / N) hoff
      dsimp only at hdiv
      rw [row_col_div hcp, row_col_div hcq] at hdiv
      exact hdiv
    have hpq : p = q := by
      have hdiv := congrArg (· / BM) hrow
      dsimp only at hdiv
      rw [row_col_div hrp, row_col_div hrq] at hdiv
      exact hdiv
    exact hne hpq
  have hDisjWR : ∀ p < gridSize, ∀ q < gridSize, ∀ x, x ∈ W p → x ∈ R q → False := by
    rintro p _ q _ x ⟨_, _, _, _, _, rfl⟩ hxR
    rcases hxR with ⟨_, _, _, _, _, heq⟩ | ⟨_, _, _, _, _, heq⟩
    · injection heq with _ hreg _; exact hOI hreg
    · injection heq with _ hreg _; exact hOS hreg
  have hAcc : ∀ p < gridSize, ∀ x ∈ R p ∪ W p, AccessibleAt symm (gridAgent rank p) x := by
    intro p _ x hx
    rcases hx with (⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩) | ⟨_, _, _, _, _, rfl⟩ <;>
      exact ⟨trivial, Or.inl rfl⟩
  have hSeg : ∀ p < gridSize, ∀ σ : DistState,
      DistState.AgreesOn (R p) σ₀ σ →
      DistState.SameLocal (gridAgent rank p) σ₀ σ →
      (Segment.ofStmts (gridAgent rank p) (_dequant_kernel out input scales N G BM).toAlgKernel.body).reads σ ⊆ R p ∧
      (Segment.ofStmts (gridAgent rank p) (_dequant_kernel out input scales N G BM).toAlgKernel.body).writes σ ⊆ W p ∧
      ∃ σ', (Segment.ofStmts (gridAgent rank p) (_dequant_kernel out input scales N G BM).toAlgKernel.body).run σ = some σ' ∧
        ∀ x ∈ W p, σ'.cell x = expected x := by
    intro p hp σ hagree hlocal
    have hpid : (σ.view (gridAgent rank p)).pids 0 = p := rfl
    have hregsEq : (σ.view (gridAgent rank p)).regs = (σ₀.view (gridAgent rank p)).regs :=
      (congrArg BlockState.regs hlocal).symm
    have hm : (σ.view (gridAgent rank p)).regs .int [] "m" = some (Tile.scalar (m : Int)) := by
      rw [hregsEq]; exact hInit p hp
    have hex := k9_cta_exec out input scales N G BM m (σ.view (gridAgent rank p)) hG hGN hOI hOS hm
    rw [hpid] at hex
    refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨q, hq, rfl⟩
      rcases hex.1 q hq with ⟨hreg, r, hr, hrm, c, hc, hoff⟩ | ⟨hreg, r, hr, hrm, g, hg, hoff⟩
      · left; refine ⟨r, hr, hrm, c, hc, ?_⟩
        rw [hreg, hoff, address_plain_gridAgent rank p hInPlain]
      · right; refine ⟨r, hr, hrm, g, hg, ?_⟩
        rw [hreg, hoff, address_plain_gridAgent rank p hScPlain]
    · rintro x ⟨q, hq, rfl⟩
      obtain ⟨hreg, r, hr, hrm, c, hc, hoff⟩ := hex.2.1 q hq
      refine ⟨r, hr, hrm, c, hc, ?_⟩
      rw [hreg, hoff, address_plain_gridAgent rank p hOutPlain]
    · obtain ⟨s', hs', hwr, _⟩ := hex.2.2
      refine ⟨σ.setView (gridAgent rank p) s', ?_, ?_⟩
      · rw [Segment.ofStmts_run_view, hs']; rfl
      · rintro x ⟨r, hr, hrm, c, hc, rfl⟩
        have hvis := ViewName.visible_address (gridAgent rank p) out ((p * BM + r) * N + c)
        have haddr := address_plain_gridAgent rank p hOutPlain ((p * BM + r) * N + c)
        have hset := DistState.cell_setSubView_of_visible σ (a := gridAgent rank p) (c := gridCta rank p)
          rfl s' _ hvis
        rw [DistState.setView_eq_setSubView]
        rw [← haddr, hset, ViewName.name_address]
        change s'.mem out ((p * BM + r) * N + c) = _
        rw [hwr r hr hrm c hc]
        have hmemIn : (σ.view (gridAgent rank p)).mem input ((p * BM + r) * N + c) =
            σ₀.cell ⟨.global rank, input, (p * BM + r) * N + c⟩ := by
          have hv := DistState.subView_mem_visible σ (a := gridAgent rank p) (c := gridCta rank p) rfl
            _ (ViewName.visible_address (gridAgent rank p) input ((p * BM + r) * N + c))
          rw [← DistState.view_eq_subView, ViewName.name_address,
            address_plain_gridAgent rank p hInPlain] at hv
          exact hv.trans (hagree _ (Or.inl ⟨r, hr, hrm, c, hc, rfl⟩)).symm
        have hmemSc : (σ.view (gridAgent rank p)).mem scales ((p * BM + r) * (N / G) + c / G) =
            σ₀.cell ⟨.global rank, scales, (p * BM + r) * (N / G) + c / G⟩ := by
          have hgLt : c / G < N / G := by
            have hNd : (N / G) * G = N := Nat.div_mul_cancel hGN
            exact (Nat.div_lt_iff_lt_mul hG).mpr (by rw [hNd]; exact hc)
          have hv := DistState.subView_mem_visible σ (a := gridAgent rank p) (c := gridCta rank p) rfl
            _ (ViewName.visible_address (gridAgent rank p) scales ((p * BM + r) * (N / G) + c / G))
          rw [← DistState.view_eq_subView, ViewName.name_address,
            address_plain_gridAgent rank p hScPlain] at hv
          exact hv.trans (hagree _ (Or.inr ⟨r, hr, hrm, c / G, hgLt, rfl⟩)).symm
        have hdiv : ((p * BM + r) * N + c) / N = p * BM + r := row_col_div hc
        have hmod : ((p * BM + r) * N + c) % N = c := row_col_mod hc
        rw [hmemIn, hmemSc]
        simp only [expected, haddr, hdiv, hmod]
  obtain ⟨_, _, _, hImpl, hCanComp, hComp⟩ :=
    pureGridLaunch_judgment (_dequant_kernel out input scales N G BM).toAlgKernel.body
      rank gridSize symm reach w σ₀ R W expected hDisjWW hDisjWR hAcc hSeg
  refine ⟨⟨hImpl.1, fun sched f hrun hdone => ?_⟩, hComp, hCanComp⟩
  obtain ⟨hW, hF⟩ := hImpl.2 sched f hrun hdone
  refine ⟨?_, ?_⟩
  · intro row hrow col hcol
    have hpLt : row / BM < gridSize :=
      (Nat.div_lt_iff_lt_mul hBM).mpr (lt_of_lt_of_le hrow hCover)
    have hdecomp : (row / BM) * BM + row % BM = row := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod row BM
    have hmemW : ⟨.global rank, out, row * N + col⟩ ∈ W (row / BM) :=
      ⟨row % BM, Nat.mod_lt row hBM, by omega, col, hcol, by rw [hdecomp]⟩
    have hdiv : (row * N + col) / N = row := row_col_div hcol
    have hmod : (row * N + col) % N = col := row_col_mod hcol
    simpa [expected, hdiv, hmod] using hW (row / BM) hpLt _ hmemW
  · intro a ha
    refine hF a (fun p _ ⟨r, _, hrm, c, hc, heq⟩ => ha (p * BM + r) hrm c hc heq)

/-- Signed (K-T04 follow-up, #1374). Specialization of `dequant_launch_final_memory` to the T04 host launch
(`T04:423–428`: `BM = 16`, `FP8_GSIZE = 128`, `grid = (cdiv(m, 16),)`). -/
theorem dequant_host_launch_final_memory (rank : Rank) (m : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hN : 128 ∣ N)
    (hOutPlain : PlainRegion out) (hInPlain : PlainRegion input) (hScPlain : PlainRegion scales)
    (hOI : out ≠ input) (hOS : out ≠ scales) :
    let l := dequantLaunch out input scales N 128 16 rank ((m + 16 - 1) / 16) symm reach w
    ∃ (dq : MemCell → MemCell → MemCell),
      ∀ init, DequantInit rank ((m + 16 - 1) / 16) m init →
        ImplementsAll l init (DequantPost out input scales N 128 dq m rank init) ∧
        Completes l init ∧
        CanCompleteFromEveryPrefix l init :=
  dequant_launch_final_memory out input scales N 128 16 rank ((m + 16 - 1) / 16) m
    symm reach w (by decide) (by decide) hN (by omega)
    hOutPlain hInPlain hScPlain hOI hOS

end K9

/-! ## Repaired K8 `_quant_kernel_fixed` (T04:336–372 + row bound at T04:357) -/

/-- The `G`-element input group `(t, r * N + g * G + l)` (`l : Fin G`) at row `r`,
group `g` on `rank` in initial state `init`. -/
def groupInputCells (init : DistState) (rank : Rank) (t : RegionName) (N G r g : Nat) :
    Fin G → MemCell :=
  fun l => init.cell ⟨.global rank, t, r * N + g * G + l.val⟩

section K8
variable (out outScale t : RegionName) (N G BM : Nat)

/-- Repaired K8's active read cells for CTA `p` on `m` rows. -/
private def k8CtaRead (m p : Nat) (c : BlockCell) : Prop :=
  c.1 = t ∧ ∃ r < BM, p * BM + r < m ∧ ∃ col < N, c.2 = (p * BM + r) * N + col

/-- Repaired K8's active write cells for CTA `p` on `m` rows. -/
private def k8CtaWrite (m p : Nat) (c : BlockCell) : Prop :=
  (c.1 = out ∧ ∃ r < BM, p * BM + r < m ∧ ∃ col < N, c.2 = (p * BM + r) * N + col) ∨
  (c.1 = outScale ∧ ∃ r < BM, p * BM + r < m ∧ ∃ g < N / G, c.2 = (p * BM + r) * (N / G) + g)

/-- Loop invariant for repaired K8 execution in CTA `p` before iteration `i = cur`. -/
private def k8ExecInv (m p : Nat) (hG : 0 < G) (mem₀ : RegionName → Nat → MemCell)
    (cur : Nat) (s : BlockState) : Prop :=
  k8Inv out outScale t N G BM m p cur s ∧
  s.regs .real [] "FP8_MAX_INV" = some (Tile.scalar (some invFP8Max)) ∧
  (∀ r < BM, p * BM + r < m → ∀ col < min (cur * G) N,
    s.mem out ((p * BM + r) * N + col) =
      quantElemCell G hG
        (fun l : Fin G => mem₀ t ((p * BM + r) * N + (col / G) * G + l.val))
        ⟨col % G, Nat.mod_lt col hG⟩) ∧
  (∀ r < BM, p * BM + r < m → ∀ g < min cur (N / G),
    s.mem outScale ((p * BM + r) * (N / G) + g) =
      quantScaleCell G hG
        (fun l : Fin G => mem₀ t ((p * BM + r) * N + g * G + l.val))) ∧
  (∀ reg off,
    (∀ r < BM, p * BM + r < m → ∀ col < min (cur * G) N,
      (reg, off) ≠ (out, (p * BM + r) * N + col)) →
    (∀ r < BM, p * BM + r < m → ∀ g < min cur (N / G),
      (reg, off) ≠ (outScale, (p * BM + r) * (N / G) + g)) →
    s.mem reg off = mem₀ reg off)

private theorem k8_fixed_loop_exec (m p : Nat) (hG : 0 < G) (hGN : G ∣ N)
    (hOT : out ≠ t) (hST : outScale ≠ t) (hOS : out ≠ outScale)
    (mem₀ : RegionName → Nat → MemCell) (cur : Nat) (s : BlockState)
    (hcur : cur < N / G) (hI : k8ExecInv out outScale t N G BM m p hG mem₀ cur s) :
    ExecInv (k8CtaRead t N BM m p) (k8CtaWrite out outScale N G BM m p)
      (k8FixedLoop N G BM) (s.setReg "i" .nat [] (Tile.scalar cur))
      (k8ExecInv out outScale t N G BM m p hG mem₀ (cur + 4)) := by
  have hcols := (Nat.mul_le_mul_right G hcur.le).trans (Nat.div_mul_le_self N G)
  have hNd : (N / G) * G = N := Nat.div_mul_cancel hGN
  obtain ⟨⟨hm, ⟨vr, hvr, hvrd⟩, ⟨vc, hvc, hvcd⟩, ⟨vi, hvi, hvid⟩, ⟨vo, hvo, hvod⟩, ⟨vs, hvs, hvsd⟩⟩,
    hinv, hwrOut, hwrScale, hframe⟩ := hI
  have hmemT : ∀ o, s.mem t o = mem₀ t o := fun o =>
    hframe t o
      (fun _ _ _ _ _ heq => hOT (congrArg Prod.fst heq).symm)
      (fun _ _ _ _ _ heq => hST (congrArg Prod.fst heq).symm)
  let s0 := s.setReg "i" .nat [] (Tile.scalar cur)
  let gmFn : TileIndex [BM, 4 * G] → Bool := fun idx =>
    decide (((p * BM + idx.1.val : Nat) : Int) < (m : Int)) && decide (idx.2.1.val < N - cur * G)
  let smFn : TileIndex [BM, 4] → Bool := fun idx =>
    decide (((p * BM + idx.1.val : Nat) : Int) < (m : Int)) && decide (idx.2.1.val < N / G - cur)
  have hgmEv : evalOp
      (.boolAnd Broadcast.nil.consL.consR
        (.lt .int .scalarR (Op.castNatToInt (shape := [BM, 1]) (Op.expandDim 1 (.ref .nat [BM] "off_m"))) (.ref .int [] "m"))
        (.lt .nat .scalarR (Op.expandDim 0 (.ref .nat [4 * G] "off_n"))
          (maskDiff (.constNat N) (.mul .nat .nil (.ref .nat [] "i") (.constNat G)))))
      s0 = some ⟨gmFn⟩ := by
    simp [maskDiff, TileShape.allIndices, Tile.cop, Tile.bop, ComparableDType.ge, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, hcur.le, hcols,
      s0, evalOp, evalOp_col, evalOp_row, hm, hvr, hvc]
    apply funext
    rintro ⟨r, j, ⟨⟩⟩
    simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, hvrd, hvcd, gmFn]
  unfold k8FixedLoop k8Loop k8MaskFixed
  refine execInv_pure (by simp [opReads, opReads_col, opReads_row]) hgmEv ?_
  have hsmEv : evalOp
      (.boolAnd Broadcast.nil.consL.consR
        (.lt .int .scalarR (Op.castNatToInt (shape := [BM, 1]) (Op.expandDim 1 (.ref .nat [BM] "off_m"))) (.ref .int [] "m"))
        (.lt .nat .scalarR (Op.expandDim 0 (.arange 4))
          (maskDiff (.constNat (N / G)) (.ref .nat [] "i"))))
      (s0.setReg "group_mask" .bool [BM, 4 * G] ⟨gmFn⟩) = some ⟨smFn⟩ := by
    simp [maskDiff, TileShape.allIndices, Tile.cop, Tile.bop, ComparableDType.ge, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, hcur.le, hcols,
      s0, evalOp, evalOp_col, evalOp_row, hm, hvr]
    apply funext
    rintro ⟨r, u, ⟨⟩⟩
    simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, hvrd, smFn] <;> rfl
  refine execInv_pure (by simp [opReads, opReads_col, opReads_row]) hsmEv ?_
  let s2 := (s0.setReg "group_mask" .bool [BM, 4 * G] ⟨gmFn⟩).setReg "scale_mask" .bool [BM, 4] ⟨smFn⟩
  let l0Fn : TileIndex [BM, 4 * G] → WithBot ℝ := fun idx =>
    if gmFn idx then
      some (readCellReal .bf16 (mem₀ t ((p * BM + idx.1.val) * N + (idx.2.1.val + cur * G))))
    else some 0
  have hl0Ev : evalOp
      (.load .bf16 (.ptr (.ref .ptr [BM, 4 * G] "input_ptrs"))
        (.maskOther (.ref .bool [BM, 4 * G] "group_mask")
          ((Op.castFloat .real .bf16 (.const 0.0)).broadcast [BM, 4 * G])))
      s2 = some ⟨l0Fn⟩ := by
    have hvi2 : s2.regs .ptr [BM, 4 * G] "input_ptrs" = some vi := by simp [s2, s0, hvi]
    have hgm2 : s2.regs .bool [BM, 4 * G] "group_mask" = some ⟨gmFn⟩ := by simp [s2]
    have h0 : (0.0 : ℝ) = 0 := by norm_num
    simp only [evalOp.eq_def]
    simp [hvi2, hgm2, FloatDType.cast, h0]
    funext ⟨r, j, u⟩
    cases u
    simp only [l0Fn, hvid]
    by_cases hact : gmFn (r, j, ()) = Bool.true
    · simp only [hact, ↓reduceIte]
      have hrv := readMemValue_eq_some_readCellReal .bf16 s2 t ((p * BM + r.val) * N + (j.val + cur * G))
      simpa [FloatDType.ofReal, FloatDType.ofWithBot, s2, s0, hmemT] using hrv
    · simp [hact]
  let s3 := s2.setReg "__veritile_load_0" .bf16 [BM, 4 * G] ⟨l0Fn⟩
  refine execInv_cons (by show stepStmt _ s2 = some s3; simp only [stepStmt, hl0Ev]; rfl) ?_ (fun _ hc => by simp [stmtFoot] at hc) ?_
  · intro c hc
    have hvi2 : s2.regs .ptr [BM, 4 * G] "input_ptrs" = some vi := by simp [s2, s0, hvi]
    have hgm2 : s2.regs .bool [BM, 4 * G] "group_mask" = some ⟨gmFn⟩ := by simp [s2]
    rw [stmtFoot] at hc
    dsimp only at hc
    change c ∈ opReads _ s2 at hc
    have hc' := Eq.mp (congrArg (c ∈ ·) (opReads_load_maskOther "input_ptrs" "group_mask" _ s2
      ((opReads_broadcast _ _).trans (opReads_castFloat_const_bf16 _ _)))) hc
    obtain ⟨⟨r, j, un⟩, hg, rfl⟩ := mem_accessCells_ptr_maskOther _ _ _ s2 vi ⟨gmFn⟩ hvi2 hgm2 hc'
    cases un
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hg
    rw [hvid]
    exact ⟨rfl, r.val, r.isLt, by omega, j.val + cur * G, by omega, rfl⟩
  let gTile : Tile .bf16 [BM * 4, G] := Tile.reshape (⟨l0Fn⟩ : Tile .bf16 [BM, 4 * G])
  have hgEv : evalOp (.reshape [BM * 4, G] (.ref .bf16 [BM, 4 * G] "__veritile_load_0")) s3 =
      some gTile := by
    simp [evalOp, s3, gTile]
  refine execInv_pure (by simp [opReads]) hgEv ?_
  let s4 := s3.setReg "group" .bf16 [BM * 4, G] gTile
  let absTile : Tile .real [BM * 4, G] :=
    ⟨fun i => FloatDType.bf16.cast .real
      (FloatDType.bf16.ofWithBot ((FloatDType.bf16.toWithBot (gTile.data i)).map (fun x => |x|)))⟩
  have hax : 0 < TileShape.axisDim [BM * 4, G] 1 := hG
  let maxTile : Tile .real [BM * 4, 1] :=
    ⟨fun outIdx =>
      (Finset.univ : Finset (Fin (TileShape.axisDim [BM * 4, G] 1))).sup'
        ⟨⟨0, hax⟩, Finset.mem_univ _⟩
        (fun k => absTile.data (TileShape.replaceAxisIndex [BM * 4, G] 1 outIdx k))⟩
  let scaleTile : Tile .real [BM * 4, 1] :=
    Tile.bop NumericDType.real.mul .scalarR
      ⟨fun i => FloatDType.real.cast .real (maxTile.data i)⟩
      (Tile.scalar (some invFP8Max))
  have hscEv : evalOp
      (.mul .real .scalarR
        (.castFloat .real .real (.reduceMax 1 Bool.true
          (.castFloat .bf16 .real (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group")))))
        (.ref .real [] "FP8_MAX_INV")) s4 = some scaleTile := by
    have hg4 : s4.regs .bf16 [BM * 4, G] "group" = some gTile := by simp [s4]
    have hf4 : s4.regs .real [] "FP8_MAX_INV" = some (Tile.scalar (some invFP8Max)) := by
      simp [s4, s3, s2, s0, hinv]
    have habs : evalOp (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group")) s4 =
        some ⟨fun i => FloatDType.bf16.ofWithBot ((FloatDType.bf16.toWithBot (gTile.data i)).map (fun x => |x|))⟩ :=
      (evalOp_absFloat _ s4).trans (by simp [hg4])
    have hcast1 : evalOp (.castFloat .bf16 .real (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group"))) s4 =
        some absTile :=
      (evalOp_castFloat _ s4).trans (option_bind_congr_left habs _)
    have hrm : evalOp (.reduceMax 1 Bool.true
        (.castFloat .bf16 .real (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group")))) s4 =
        some maxTile :=
      (evalOp_reduceMax 1 Bool.true _ s4).trans ((option_bind_congr_left hcast1 _).trans (by
        simp [Tile.reduceMax, Tile.reduceMaxKeep, hax, maxTile]; rfl))
    have hcast2 : evalOp (.castFloat .real .real (.reduceMax 1 Bool.true
        (.castFloat .bf16 .real (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group"))))) s4 =
        some ⟨fun i => FloatDType.real.cast .real (maxTile.data i)⟩ :=
      (evalOp_castFloat _ s4).trans (option_bind_congr_left hrm _)
    rw [evalOp]
    exact (option_bind_congr_left hcast2 _).trans (by simp [hf4, scaleTile]; rfl)
  refine execInv_pure (by simp [opReads.eq_def]) hscEv ?_
  let s5 := s4.setReg "scale" .real [BM * 4, 1] scaleTile
  let quantTile : Tile .f8e4 [BM * 4, G] :=
    ⟨fun i => FloatDType.real.cast .f8e4
      (WithBot.realDiv (FloatDType.bf16.cast .real (gTile.data i))
        (scaleTile.data (Broadcast.nil.consR.consSame.rightIndex i)))⟩
  have hqEv : evalOp
      (.castFloat .real .f8e4 (.withPrecision .real .fp32
        (.div .real Broadcast.nil.consR.consSame
          (.castFloat .bf16 .real (.ref .bf16 [BM * 4, G] "group")) (.ref .real [BM * 4, 1] "scale"))))
      s5 = some quantTile := by
    have hg5 : s5.regs .bf16 [BM * 4, G] "group" = some gTile := by simp [s5, s4]
    have hs5 : s5.regs .real [BM * 4, 1] "scale" = some scaleTile := by simp [s5]
    rw [evalOp_castFloat, evalOp_withPrecision, evalOp, evalOp_castFloat]
    simp [hg5, hs5, quantTile, tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]
  refine execInv_pure (by simp [opReads.eq_def]) hqEv ?_
  let s6 := s5.setReg "quant" .f8e4 [BM * 4, G] quantTile
  let outTile : Tile .f8e4 [BM, 4 * G] := Tile.reshape quantTile
  let outScaleTile : Tile .real [BM, 4] := Tile.reshape scaleTile
  -- Helper: evaluate `gTile`, `scaleTile`, `quantTile` at active `(r, u)`!
  have hgActive : ∀ (r : Fin BM) (u : Fin 4) (l : Fin G),
      smFn (r, u, ()) = Bool.true →
      have hrgLt : r.val * 4 + u.val < BM * 4 := by
        have : (r.val + 1) * 4 ≤ BM * 4 := Nat.mul_le_mul_right 4 r.isLt
        omega
      gTile.data (⟨r.val * 4 + u.val, hrgLt⟩, l, ()) =
        some (readCellReal .bf16 (mem₀ t ((p * BM + r.val) * N + (u.val + cur) * G + l.val))) := by
    intro r u l hsm hrgLt
    simp only [smFn, Bool.and_eq_true, decide_eq_true_eq] at hsm
    have hjLt : u.val * G + l.val < 4 * G := by
      have : (u.val + 1) * G ≤ 4 * G := Nat.mul_le_mul_right G u.isLt
      have := l.isLt
      nlinarith
    let jf : Fin (4 * G) := ⟨u.val * G + l.val, hjLt⟩
    have hlin : TileShape.linearIndex [BM * 4, G] (⟨r.val * 4 + u.val, hrgLt⟩, l, ()) =
        r.val * (4 * G) + jf.val := by
      simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, jf]; ring
    have hg1 : gTile.data (⟨r.val * 4 + u.val, hrgLt⟩, l, ()) = l0Fn (r, jf, ()) := by
      simp only [gTile, Tile.reshape, hlin, allIndices_two_getElem? BM (4 * G) r jf]
    have hgmAct : gmFn (r, jf, ()) = Bool.true := by
      simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq, jf]
      refine ⟨hsm.1, ?_⟩
      have h1 : (cur + u.val + 1) * G ≤ (N / G) * G :=
        Nat.mul_le_mul_right G (by omega)
      have h2 : cur * G + (u.val * G + l.val) < (cur + u.val + 1) * G := by
        have := l.isLt; nlinarith
      omega
    rw [hg1]
    simp only [l0Fn, hgmAct, ↓reduceIte, jf]
    congr 2; ring
  have hscActive : ∀ (r : Fin BM) (u : Fin 4),
      smFn (r, u, ()) = Bool.true →
      have hrgLt : r.val * 4 + u.val < BM * 4 := by
        have : (r.val + 1) * 4 ≤ BM * 4 := Nat.mul_le_mul_right 4 r.isLt
        omega
      scaleTile.data (⟨r.val * 4 + u.val, hrgLt⟩, ⟨0, by decide⟩, ()) =
        some (quantGroupScale G hG
          (fun l : Fin G => mem₀ t ((p * BM + r.val) * N + (u.val + cur) * G + l.val))) := by
    intro r u hsm hrgLt
    let rg : Fin (BM * 4) := ⟨r.val * 4 + u.val, hrgLt⟩
    have hsup : maxTile.data (rg, ⟨0, by decide⟩, ()) =
        some ((Finset.univ : Finset (Fin G)).sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩
          (fun l : Fin G => |readCellReal .bf16 (mem₀ t ((p * BM + r.val) * N + (u.val + cur) * G + l.val))|)) := by
      simp only [maxTile]
      have hcongr : (fun k : Fin G => absTile.data (TileShape.replaceAxisIndex [BM * 4, G] 1 (rg, ⟨0, by decide⟩, ()) k)) =
          (fun k : Fin G => (some |readCellReal .bf16 (mem₀ t ((p * BM + r.val) * N + (u.val + cur) * G + k.val))| : WithBot ℝ)) := by
        funext k
        change FloatDType.bf16.cast .real
          (FloatDType.bf16.ofWithBot ((FloatDType.bf16.toWithBot (gTile.data (rg, k, ()))).map (fun x => |x|))) = _
        rw [hgActive r u k hsm]
        rfl
      change (Finset.univ : Finset (Fin G)).sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩
        (fun k : Fin G => absTile.data (TileShape.replaceAxisIndex [BM * 4, G] 1 (rg, ⟨0, by decide⟩, ()) k)) = _
      rw [hcongr]
      exact WithBot.sup'_someTerm_eq_some Finset.univ ⟨⟨0, hG⟩, Finset.mem_univ _⟩ _
    simp only [scaleTile, Tile.bop_data, Broadcast.leftIndex, Broadcast.rightIndex,
      FloatDType.cast, FloatDType.real_toWithBot, FloatDType.real_ofWithBot,
      Tile.scalar_data, NumericDType.mul]
    rw [show (⟨r.val * 4 + u.val, hrgLt⟩ : Fin (BM * 4)) = rg from rfl, hsup]
    rfl
  have houtActive : ∀ (r : Fin BM) (j : Fin (4 * G)),
      gmFn (r, j, ()) = Bool.true →
      outTile.data (r, j, ()) =
        some (quantElemVal G hG
          (fun l : Fin G => mem₀ t ((p * BM + r.val) * N + ((j.val + cur * G) / G) * G + l.val))
          ⟨(j.val + cur * G) % G, Nat.mod_lt _ hG⟩) := by
    intro r j hact
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hact
    let u : Nat := j.val / G
    let l : Nat := j.val % G
    have hu4 : u < 4 := (Nat.div_lt_iff_lt_mul hG).mpr j.isLt
    have hlG : l < G := Nat.mod_lt j.val hG
    have hjEq : u * G + l = j.val := by rw [Nat.mul_comm]; exact Nat.div_add_mod j.val G
    let uf : Fin 4 := ⟨u, hu4⟩
    let lf : Fin G := ⟨l, hlG⟩
    have hrgLt : r.val * 4 + u < BM * 4 := by
      have : (r.val + 1) * 4 ≤ BM * 4 := Nat.mul_le_mul_right 4 r.isLt
      omega
    let rg : Fin (BM * 4) := ⟨r.val * 4 + u, hrgLt⟩
    have hsmAct : smFn (r, uf, ()) = Bool.true := by
      simp only [smFn, Bool.and_eq_true, decide_eq_true_eq, uf]
      refine ⟨hact.1, ?_⟩
      have h1 : (cur + u) * G + l < (N / G) * G := by
        calc (cur + u) * G + l = cur * G + (u * G + l) := by ring
          _ = cur * G + j.val := by rw [hjEq]
          _ < N := by omega
          _ = (N / G) * G := hNd.symm
      by_contra hge
      have : (N / G) * G ≤ (cur + u) * G := Nat.mul_le_mul_right G (by omega)
      omega
    have hlin : TileShape.linearIndex [BM, 4 * G] (r, j, ()) = rg.val * G + lf.val := by
      simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, rg, lf]
      calc r.val * (4 * G) + j.val = r.val * (4 * G) + (u * G + l) := by rw [hjEq]
        _ = (r.val * 4 + u) * G + l := by ring
    have hout1 : outTile.data (r, j, ()) = quantTile.data (rg, lf, ()) := by
      simp only [outTile, Tile.reshape, hlin, allIndices_two_getElem? (BM * 4) G rg lf]
    have hdivEq : (j.val + cur * G) / G = u + cur := Nat.add_mul_div_right _ _ hG
    have hmodEq : (j.val + cur * G) % G = l := Nat.add_mul_mod_self_right _ _ _
    rw [hout1]
    dsimp only [quantTile, Broadcast.rightIndex, FloatDType.cast, FloatDType.bf16_toWithBot,
      FloatDType.real_ofWithBot, FloatDType.real_toWithBot, FloatDType.f8e4_ofWithBot]
    change WithBot.realDiv (gTile.data (rg, lf, ())) (scaleTile.data (rg, ⟨0, by decide⟩, ())) = _
    rw [hgActive r uf lf hsmAct, hscActive r uf hsmAct]
    simp only [quantElemVal, uf, lf, hdivEq, hmodEq]
    rfl
  have houtScaleActive : ∀ (r : Fin BM) (u : Fin 4),
      smFn (r, u, ()) = Bool.true →
      outScaleTile.data (r, u, ()) =
        some (quantGroupScale G hG
          (fun l : Fin G => mem₀ t ((p * BM + r.val) * N + (u.val + cur) * G + l.val))) := by
    intro r u hsm
    have hrgLt : r.val * 4 + u.val < BM * 4 := by
      have : (r.val + 1) * 4 ≤ BM * 4 := Nat.mul_le_mul_right 4 r.isLt
      omega
    let rg : Fin (BM * 4) := ⟨r.val * 4 + u.val, hrgLt⟩
    have hlin : TileShape.linearIndex [BM, 4] (r, u, ()) = rg.val * 1 + 0 := by
      simp [TileShape.linearIndex, TileShape.product, rg]
    have h1 : outScaleTile.data (r, u, ()) = scaleTile.data (rg, ⟨0, by decide⟩, ()) := by
      simp only [outScaleTile, Tile.reshape, hlin, allIndices_two_getElem? (BM * 4) 1 rg ⟨0, by decide⟩]
    rw [h1]
    exact hscActive r u hsm
  -- Store 1: `out_ptrs`
  have hvo6 : s6.regs .ptr [BM, 4 * G] "out_ptrs" = some vo := by
    simp [s6, s5, s4, s3, s2, s0, hvo]
  have hgm6 : s6.regs .bool [BM, 4 * G] "group_mask" = some ⟨gmFn⟩ := by
    simp [s6, s5, s4, s3, s2]
  have hq6 : s6.regs .f8e4 [BM * 4, G] "quant" = some quantTile := by
    simp [s6]
  let s7 := (TileShape.allIndices [BM, 4 * G]).foldl
    (fun acc i =>
      let pt := vo.data i
      if gmFn i then acc.writeMemTyped .f8e4 pt.1 pt.2 (outTile.data i) else acc) s6
  have hstore1 : stepStmt
      (.store .f8e4 [BM, 4 * G] (.ptr (.ref .ptr [BM, 4 * G] "out_ptrs"))
        (.reshape [BM, 4 * G] (.ref .f8e4 [BM * 4, G] "quant")) (.mask (.ref .bool [BM, 4 * G] "group_mask")))
      s6 = some s7 := by
    simp [stepStmt, evalOp, hvo6, hgm6, hq6, outTile, s7]
  have hvoAgree : ∀ x ∈ TileShape.allIndices [BM, 4 * G], ∀ y ∈ TileShape.allIndices [BM, 4 * G],
      gmFn x = Bool.true → gmFn y = Bool.true → vo.data x = vo.data y →
      FloatDType.f8e4.storeValue (outTile.data x) = FloatDType.f8e4.storeValue (outTile.data y) := by
    intro ⟨rx, jx, ⟨⟩⟩ _ ⟨ry, jy, ⟨⟩⟩ _ hax hay hptr
    simp only [hvod, Prod.mk.injEq, true_and] at hptr
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hax hay
    have hNpos : 0 < N := by omega
    have hrow : p * BM + rx.val = p * BM + ry.val := by
      have hdiv := congrArg (· / N) hptr
      dsimp only at hdiv
      rw [row_col_div (by omega : jx.val + cur * G < N),
        row_col_div (by omega : jy.val + cur * G < N)] at hdiv
      exact hdiv
    have hrxry : rx = ry := Fin.ext (by omega)
    have hjxjy : jx = jy := Fin.ext (by rw [hrow] at hptr; omega)
    subst hrxry; subst hjxjy; rfl
  have hfold1 := foldl_writeMemTyped_ptr .f8e4 gmFn vo.data outTile.data
    (TileShape.allIndices [BM, 4 * G]) s6 hvoAgree
  refine execInv_cons hstore1 ?_ ?_ ?_
  · intro c hc; simp [stmtFoot, memReads, maskReads, opReads] at hc
  · intro c hc
    simp only [stmtFoot] at hc
    obtain ⟨⟨r, j, un⟩, hg, rfl⟩ := mem_accessCells_ptr_mask _ _ s6 vo ⟨gmFn⟩ hvo6 hgm6 hc
    cases un
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hg
    rw [hvod]
    exact Or.inl ⟨rfl, r.val, r.isLt, by omega, j.val + cur * G, by omega, rfl⟩
  -- Store 2: `out_scale_ptrs`
  have hreg7 : s7.regs = s6.regs := step_store_regs hstore1
  have hvs7 : s7.regs .ptr [BM, 4] "out_scale_ptrs" = some vs := by
    simp [hreg7, s6, s5, s4, s3, s2, s0, hvs]
  have hsm7 : s7.regs .bool [BM, 4] "scale_mask" = some ⟨smFn⟩ := by
    simp [hreg7, s6, s5, s4, s3, s2]
  have hsc7 : s7.regs .real [BM * 4, 1] "scale" = some scaleTile := by
    simp [hreg7, s6, s5]
  let s8 := (TileShape.allIndices [BM, 4]).foldl
    (fun acc i =>
      let pt := vs.data i
      if smFn i then acc.writeMemTyped .real pt.1 pt.2 (outScaleTile.data i) else acc) s7
  have hstore2 : stepStmt
      (.store .real [BM, 4] (.ptr (.ref .ptr [BM, 4] "out_scale_ptrs"))
        (.reshape [BM, 4] (.ref .real [BM * 4, 1] "scale")) (.mask (.ref .bool [BM, 4] "scale_mask")))
      s7 = some s8 := by
    simp [stepStmt, evalOp, hvs7, hsm7, hsc7, outScaleTile, s8]
  have hvsAgree : ∀ x ∈ TileShape.allIndices [BM, 4], ∀ y ∈ TileShape.allIndices [BM, 4],
      smFn x = Bool.true → smFn y = Bool.true → vs.data x = vs.data y →
      FloatDType.real.storeValue (outScaleTile.data x) = FloatDType.real.storeValue (outScaleTile.data y) := by
    intro ⟨rx, ux, ⟨⟩⟩ _ ⟨ry, uy, ⟨⟩⟩ _ hax hay hptr
    simp only [hvsd, Prod.mk.injEq, true_and] at hptr
    simp only [smFn, Bool.and_eq_true, decide_eq_true_eq] at hax hay
    have hNGpos : 0 < N / G := by omega
    have hrow : p * BM + rx.val = p * BM + ry.val := by
      have hdiv := congrArg (· / (N / G)) hptr
      dsimp only at hdiv
      rw [row_col_div (by omega : ux.val + cur < N / G),
        row_col_div (by omega : uy.val + cur < N / G)] at hdiv
      exact hdiv
    have hrxry : rx = ry := Fin.ext (by omega)
    have huxuy : ux = uy := Fin.ext (by rw [hrow] at hptr; omega)
    subst hrxry; subst huxuy; rfl
  have hfold2 := foldl_writeMemTyped_ptr .real smFn vs.data outScaleTile.data
    (TileShape.allIndices [BM, 4]) s7 hvsAgree
  refine execInv_cons hstore2 ?_ ?_ ?_
  · intro c hc; simp [stmtFoot, memReads, maskReads, opReads] at hc
  · intro c hc
    simp only [stmtFoot] at hc
    obtain ⟨⟨r, u, un⟩, hg, rfl⟩ := mem_accessCells_ptr_mask _ _ s7 vs ⟨smFn⟩ hvs7 hsm7 hc
    cases un
    simp only [smFn, Bool.and_eq_true, decide_eq_true_eq] at hg
    rw [hvsd]
    exact Or.inr ⟨rfl, r.val, r.isLt, by omega, u.val + cur, by omega, rfl⟩
  -- Pointer increments
  have hreg8 : s8.regs = s7.regs := step_store_regs hstore2
  have hniEv : evalOp (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "input_ptrs")
      (.mul .nat .nil (.constNat 4) (.constNat G))) s8 =
      some (Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G))) := by
    simp [evalOp, hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvi, tile_bop_nat_mul_scalar]
  refine execInv_pure (by simp [opReads]) hniEv ?_
  have hnoEv : evalOp (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "out_ptrs")
      (.mul .nat .nil (.constNat 4) (.constNat G)))
      (s8.setReg "input_ptrs" .ptr [BM, 4 * G] (Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G)))) =
      some (Tile.ptrAdd .scalarR vo (Tile.scalar (4 * G))) := by
    simp [evalOp, hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvo, tile_bop_nat_mul_scalar]
  refine execInv_pure (by simp [opReads]) hnoEv ?_
  have hnsEv : evalOp (.ptrAdd .scalarR (.ref .ptr [BM, 4] "out_scale_ptrs") (.constNat 4))
      ((s8.setReg "input_ptrs" .ptr [BM, 4 * G] (Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G)))).setReg
        "out_ptrs" .ptr [BM, 4 * G] (Tile.ptrAdd .scalarR vo (Tile.scalar (4 * G)))) =
      some (Tile.ptrAdd .scalarR vs (Tile.scalar 4)) := by
    simp [evalOp, hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvs]
  refine execInv_pure (by simp [opReads]) hnsEv ?_
  refine execInv_nil ⟨?_, ?_, ?_, ?_, ?_⟩
  · -- `k8Inv ... (cur + 4)`
    refine ⟨by simp [hreg8, hreg7, s6, s5, s4, s3, s2, s0, hm],
      ⟨vr, by simp [hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvr], hvrd⟩,
      ⟨vc, by simp [hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvc], hvcd⟩,
      ⟨Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G)), by simp,
        fun r j => by simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, hvid]; ring⟩,
      ⟨Tile.ptrAdd .scalarR vo (Tile.scalar (4 * G)), by simp,
        fun r j => by simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, hvod]; ring⟩,
      ⟨Tile.ptrAdd .scalarR vs (Tile.scalar 4), by simp,
        fun r u => by simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, hvsd]; ring⟩⟩
  · -- `FP8_MAX_INV` preserved
    simp [hreg8, hreg7, s6, s5, s4, s3, s2, s0, hinv]
  · -- `out` cells written up to `min ((cur + 4) * G) N`
    intro r hr hrm col hcol
    change s8.mem out ((p * BM + r) * N + col) = _
    have hcur4 : (cur + 4) * G = cur * G + 4 * G := by ring
    have hnotS2 : ∀ x ∈ TileShape.allIndices [BM, 4], smFn x = Bool.true →
        (out, (p * BM + r) * N + col) ≠ vs.data x := by
      intro ⟨rx, ux, ⟨⟩⟩ _ _ heq
      rw [hvsd] at heq
      exact hOS (congrArg Prod.fst heq)
    refine (hfold2.2 out ((p * BM + r) * N + col) hnotS2).trans ?_
    have hcolN : col < N := lt_of_lt_of_le hcol (Nat.min_le_right _ _)
    have hcolCur4 : col < (cur + 4) * G := lt_of_lt_of_le hcol (Nat.min_le_left _ _)
    by_cases hprev : col < cur * G
    · have hnotNew : ∀ x ∈ TileShape.allIndices [BM, 4 * G], gmFn x = Bool.true →
          (out, (p * BM + r) * N + col) ≠ vo.data x := by
        intro ⟨rx, jx, ⟨⟩⟩ _ hax heq
        simp only [hvod, Prod.mk.injEq, true_and] at heq
        simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hax
        have hNpos : 0 < N := by omega
        have hmod := congrArg (· % N) heq
        dsimp only at hmod
        rw [row_col_mod hcolN, row_col_mod (by omega : jx.val + cur * G < N)] at hmod
        omega
      exact (hfold1.2 out ((p * BM + r) * N + col) hnotNew).trans
        (hwrOut r hr hrm col (lt_min hprev hcolN))
    · let j : Nat := col - cur * G
      have hjLt : j < 4 * G := by omega
      let rf : Fin BM := ⟨r, hr⟩
      let jf : Fin (4 * G) := ⟨j, hjLt⟩
      have hact : gmFn (rf, jf, ()) = Bool.true := by
        simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq, rf, jf, j]; omega
      have hptr : vo.data (rf, jf, ()) = (out, (p * BM + r) * N + col) := by
        rw [hvod]; simp only [rf, jf, j, Prod.mk.injEq, true_and]; omega
      have hmem := hfold1.1 (rf, jf, ()) (TileShape.mem_allIndices [BM, 4 * G] _) hact
      rw [hptr] at hmem
      refine hmem.trans ?_
      rw [houtActive rf jf hact]
      have hcolEq : jf.val + cur * G = col := by simp only [jf, j]; omega
      simp [rf, hcolEq, quantElemCell, FloatDType.ofReal, FloatDType.storeValue]
  · -- `outScale` cells written up to `min (cur + 4) (N / G)`
    intro r hr hrm g hg
    change s8.mem outScale ((p * BM + r) * (N / G) + g) = _
    have hgNG : g < N / G := lt_of_lt_of_le hg (Nat.min_le_right _ _)
    have hgCur4 : g < cur + 4 := lt_of_lt_of_le hg (Nat.min_le_left _ _)
    by_cases hprev : g < cur
    · have hnotNew2 : ∀ x ∈ TileShape.allIndices [BM, 4], smFn x = Bool.true →
          (outScale, (p * BM + r) * (N / G) + g) ≠ vs.data x := by
        intro ⟨rx, ux, ⟨⟩⟩ _ hax heq
        simp only [hvsd, Prod.mk.injEq, true_and] at heq
        simp only [smFn, Bool.and_eq_true, decide_eq_true_eq] at hax
        have hNGpos : 0 < N / G := by omega
        have hmod := congrArg (· % (N / G)) heq
        dsimp only at hmod
        rw [row_col_mod hgNG, row_col_mod (by omega : ux.val + cur < N / G)] at hmod
        omega
      have hnotNew1 : ∀ x ∈ TileShape.allIndices [BM, 4 * G], gmFn x = Bool.true →
          (outScale, (p * BM + r) * (N / G) + g) ≠ vo.data x := by
        intro ⟨rx, jx, ⟨⟩⟩ _ _ heq
        rw [hvod] at heq
        exact hOS (congrArg Prod.fst heq).symm
      exact (hfold2.2 outScale ((p * BM + r) * (N / G) + g) hnotNew2).trans
        ((hfold1.2 outScale ((p * BM + r) * (N / G) + g) hnotNew1).trans
          (hwrScale r hr hrm g (lt_min hprev hgNG)))
    · let u : Nat := g - cur
      have huLt : u < 4 := by omega
      let rf : Fin BM := ⟨r, hr⟩
      let uf : Fin 4 := ⟨u, huLt⟩
      have hact : smFn (rf, uf, ()) = Bool.true := by
        simp only [smFn, Bool.and_eq_true, decide_eq_true_eq, rf, uf, u]; omega
      have hptr : vs.data (rf, uf, ()) = (outScale, (p * BM + r) * (N / G) + g) := by
        rw [hvsd]; simp only [rf, uf, u, Prod.mk.injEq, true_and]; omega
      have hmem := hfold2.1 (rf, uf, ()) (TileShape.mem_allIndices [BM, 4] _) hact
      rw [hptr] at hmem
      refine hmem.trans ?_
      rw [houtScaleActive rf uf hact]
      have hgEq : uf.val + cur = g := by simp only [uf, u]; omega
      simp [rf, hgEq, quantScaleCell, FloatDType.ofReal, FloatDType.storeValue]
  · -- Frame outside both output regions
    intro reg off hnotOut hnotScale
    change s8.mem reg off = mem₀ reg off
    have hcur4 : (cur + 4) * G = cur * G + 4 * G := by ring
    have hnot2 : ∀ x ∈ TileShape.allIndices [BM, 4], smFn x = Bool.true → (reg, off) ≠ vs.data x := by
      intro ⟨rx, ux, ⟨⟩⟩ _ hax heq
      rw [hvsd] at heq
      simp only [smFn, Bool.and_eq_true, decide_eq_true_eq] at hax
      exact hnotScale rx.val rx.isLt (by omega) (ux.val + cur)
        (lt_min (by have := ux.isLt; omega) (by omega)) heq
    have hnot1 : ∀ x ∈ TileShape.allIndices [BM, 4 * G], gmFn x = Bool.true → (reg, off) ≠ vo.data x := by
      intro ⟨rx, jx, ⟨⟩⟩ _ hax heq
      rw [hvod] at heq
      simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hax
      exact hnotOut rx.val rx.isLt (by omega) (jx.val + cur * G)
        (lt_min (by have := jx.isLt; omega) (by omega)) heq
    exact (hfold2.2 reg off hnot2).trans ((hfold1.2 reg off hnot1).trans (hframe reg off
      (fun r hr hrm col hcol =>
        hnotOut r hr hrm col (lt_of_lt_of_le hcol (min_le_min_right N (Nat.mul_le_mul_right G (by omega)))))
      (fun r hr hrm g hg =>
        hnotScale r hr hrm g (lt_of_lt_of_le hg (min_le_min_right (N / G) (by omega))))))

/-- Private single-CTA execution witness theorem for repaired K8 (`_quant_kernel_fixed`). -/
private theorem k8_fixed_cta_exec (m : Nat) (s : BlockState)
    (hG : 0 < G) (hGN : G ∣ N) (hOT : out ≠ t) (hST : outScale ≠ t) (hOS : out ≠ outScale)
    (hm : s.regs .int [] "m" = some (Tile.scalar (m : Int))) :
    ExecInv (k8CtaRead t N BM m (s.pids 0))
      (k8CtaWrite out outScale N G BM m (s.pids 0))
      (_quant_kernel_fixed out outScale t N G BM).toAlgKernel.body s
      (fun s' =>
        (∀ r < BM, s.pids 0 * BM + r < m → ∀ col < N,
          s'.mem out ((s.pids 0 * BM + r) * N + col) =
            quantElemCell G hG
              (fun l : Fin G => s.mem t ((s.pids 0 * BM + r) * N + (col / G) * G + l.val))
              ⟨col % G, Nat.mod_lt col hG⟩) ∧
        (∀ r < BM, s.pids 0 * BM + r < m → ∀ g < N / G,
          s'.mem outScale ((s.pids 0 * BM + r) * (N / G) + g) =
            quantScaleCell G hG
              (fun l : Fin G => s.mem t ((s.pids 0 * BM + r) * N + g * G + l.val))) ∧
        (∀ reg off,
          (∀ r < BM, s.pids 0 * BM + r < m → ∀ col < N,
            (reg, off) ≠ (out, (s.pids 0 * BM + r) * N + col)) →
          (∀ r < BM, s.pids 0 * BM + r < m → ∀ g < N / G,
            (reg, off) ≠ (outScale, (s.pids 0 * BM + r) * (N / G) + g)) →
          s'.mem reg off = s.mem reg off)) := by
  rw [k8_fixed_body]
  unfold k8Body
  refine execInv_pure_bind (by simp [opReads]) (by simp) (fun vp hvp => ?_)
  have hfp8Inv : evalOp (.const invFP8Max)
      (s.setReg "pid" .nat [] vp) =
      some (Tile.scalar (some invFP8Max)) := by
    rw [evalOp_const]
  refine execInv_pure (by simp [opReads]) hfp8Inv ?_
  refine execInv_pure_bind (by simp [opReads]) (by simp) (fun vr hvr => ?_)
  refine execInv_pure_bind (by simp [opReads]) (by simp) (fun vc hvc => ?_)
  refine execInv_pure_bind (by simp [opReads, opReads_col, opReads_row])
    (by simp [evalOp, evalOp_col, evalOp_row]) (fun vi hvi => ?_)
  refine execInv_pure_bind (by simp [opReads, opReads_col, opReads_row])
    (by simp [evalOp, evalOp_col, evalOp_row]) (fun vo hvo => ?_)
  refine execInv_pure_bind (by simp [opReads, opReads_col, opReads_row])
    (by simp [evalOp, evalOp_col, evalOp_row]) (fun vs hvs => ?_)
  refine execInv_weaken (execInv_forRangeDyn_const "i" (N / G) 4 (by decide) (k8FixedLoop N G BM)
    (k8ExecInv out outScale t N G BM m (s.pids 0) hG s.mem) _
    (by
      simp at hvp; subst hvp
      simp at hvr hvc
      simp [evalOp, evalOp_col, evalOp_row, ← hvr, ← hvc] at hvi hvo hvs
      refine ⟨⟨by simp [hm],
        ⟨vr, by simp, fun r => by rw [← hvr]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩,
        ⟨vc, by simp, fun j => by rw [← hvc]; simp [tile_elementwise]⟩,
        ⟨vi, by simp, fun r j => by rw [← hvi]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩,
        ⟨vo, by simp, fun r j => by rw [← hvo]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩,
        ⟨vs, by simp, fun r u => by rw [← hvs]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩⟩,
        by simp,
        fun _ _ _ col hcol => by simp at hcol,
        fun _ _ _ g hg => by simp at hg,
        fun _ _ _ _ => rfl⟩)
    (fun cur u hcur hI => k8_fixed_loop_exec out outScale t N G BM m (s.pids 0) hG hGN hOT hST hOS s.mem cur u hcur hI)) ?_
  rintro s' ⟨fcur, hfcur, _, _, hwrOut, hwrSc, hfr⟩
  have hmin1 : min (fcur * G) N = N := by
    apply Nat.min_eq_right
    calc N = (N / G) * G := (Nat.div_mul_cancel hGN).symm
      _ ≤ fcur * G := Nat.mul_le_mul_right G hfcur
  have hmin2 : min fcur (N / G) = N / G := Nat.min_eq_right hfcur
  rw [hmin1] at hwrOut hfr
  rw [hmin2] at hwrSc hfr
  exact ⟨hwrOut, hwrSc, hfr⟩

/-- Distributed launch of repaired K8 (`_quant_kernel_fixed`) on `rank` with
`gridSize` 1-D CTAs. -/
noncomputable def quantFixedLaunch (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) : Launch Unit :=
  pureGridLaunch (_quant_kernel_fixed out outScale t N G BM).toAlgKernel.body rank gridSize symm reach w

/-- Initialization predicate for K8: every launched CTA's scalar register `"m"`
holds `m`. -/
def QuantInit (rank : Rank) (gridSize m : Nat) (σ : DistState) : Prop :=
  ∀ p < gridSize, (σ.view (gridAgent rank p)).regs .int [] "m" = some (Tile.scalar (m : Int))

/-- Every-schedule final-memory postcondition for repaired K8 (`_quant_kernel_fixed`),
parameterized by uninterpreted per-group functions `qE` and `qS`:
- every active output cell `(out, r * N + c)` (`r < m`, `c < N`) receives `qE`
  applied solely to its `G`-element input group `(t, r * N + (c / G) * G + l)`
  and lane `c % G`;
- every active scale cell `(out_scale, r * (N / G) + g)` (`r < m`, `g < N / G`)
  receives `qS` applied solely to that same `G`-element input group;
- every other physical address across all ranks and regions keeps its initial
  cell unchanged.
No floating-point values are claimed (owner decision c2 (a) / Q2 (b)). -/
def QuantPost
    (qE : (Fin G → MemCell) → Fin G → MemCell)
    (qS : (Fin G → MemCell) → MemCell)
    (m : Nat) (hG : 0 < G) (rank : Rank) (init : DistState) (f : Config Unit) : Prop :=
  (∀ r < m, ∀ c < N,
    f.mem.cell ⟨.global rank, out, r * N + c⟩ =
      qE (groupInputCells init rank t N G r (c / G)) ⟨c % G, Nat.mod_lt c hG⟩) ∧
  (∀ r < m, ∀ g < N / G,
    f.mem.cell ⟨.global rank, outScale, r * (N / G) + g⟩ =
      qS (groupInputCells init rank t N G r g)) ∧
  (∀ p : Addr,
    (∀ r < m, ∀ c < N, p ≠ ⟨.global rank, out, r * N + c⟩) →
    (∀ r < m, ∀ g < N / G, p ≠ ⟨.global rank, outScale, r * (N / G) + g⟩) →
    f.mem.cell p = init.cell p)

/-- Signed (K-T04 follow-up, #1374). Unconditional `SoundLaunch` for repaired K8 (`_quant_kernel_fixed`). -/
theorem quant_fixed_launch_sound (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (quantFixedLaunch out outScale t N G BM rank gridSize symm reach w) :=
  pureGridLaunch_soundLaunch _ rank gridSize symm reach w

/-- Signed (K-T04 follow-up, #1374). **Every-schedule final-memory correctness of repaired K8
(`_quant_kernel_fixed`, T04:336–372 + row bound at T04:357).**
For any rank, covering 1-D grid (`m ≤ gridSize * BM`), `0 < G`, `0 < BM`,
`G ∣ N`, plain pairwise-distinct regions (`out ≠ t`, `outScale ≠ t`,
`out ≠ outScale`), any `symm`, any `ShmemReach`, and any `CellWrites`, there
exist uninterpreted group functions `qE : (Fin G → MemCell) → Fin G → MemCell`
and `qS : (Fin G → MemCell) → MemCell` (independent of initial state, row,
group, and schedule) such that for every initial distributed state satisfying
`QuantInit`:
- `ImplementsAll` against `QuantPost qE qS` (every complete schedule yields
  exact placement of both quantized elements and scales, pure per-group input
  dependency, and full frame preservation),
- `Completes` and `CanCompleteFromEveryPrefix` (all-prefix progress).
No floating-point values are claimed (owner decision c2 (a) / Q2 (b)). -/
theorem quant_fixed_launch_final_memory (rank : Rank) (gridSize m : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hG : 0 < G) (hBM : 0 < BM) (hGN : G ∣ N) (hCover : m ≤ gridSize * BM)
    (hOutPlain : PlainRegion out) (hScPlain : PlainRegion outScale) (hTPlain : PlainRegion t)
    (hOT : out ≠ t) (hST : outScale ≠ t) (hOS : out ≠ outScale) :
    let l := quantFixedLaunch out outScale t N G BM rank gridSize symm reach w
    ∃ (qE : (Fin G → MemCell) → Fin G → MemCell) (qS : (Fin G → MemCell) → MemCell),
      ∀ init, QuantInit rank gridSize m init →
        ImplementsAll l init (QuantPost out outScale t N G qE qS m hG rank init) ∧
        Completes l init ∧
        CanCompleteFromEveryPrefix l init := by
  intro l
  refine ⟨quantElemCell G hG, quantScaleCell G hG, fun σ₀ hInit => ?_⟩
  let R : Nat → Set Addr := fun p =>
    {a | ∃ r < BM, p * BM + r < m ∧ ∃ c < N, a = ⟨.global rank, t, (p * BM + r) * N + c⟩}
  let W : Nat → Set Addr := fun p =>
    {a | (∃ r < BM, p * BM + r < m ∧ ∃ c < N, a = ⟨.global rank, out, (p * BM + r) * N + c⟩) ∨
         (∃ r < BM, p * BM + r < m ∧ ∃ g < N / G, a = ⟨.global rank, outScale, (p * BM + r) * (N / G) + g⟩)}
  let expected : Addr → MemCell := fun a =>
    if a.region = out then
      quantElemCell G hG
        (fun l : Fin G => σ₀.cell ⟨.global rank, t, (a.offset / N) * N + ((a.offset % N) / G) * G + l.val⟩)
        ⟨(a.offset % N) % G, Nat.mod_lt _ hG⟩
    else
      quantScaleCell G hG
        (fun l : Fin G => σ₀.cell ⟨.global rank, t, (a.offset / (N / G)) * N + (a.offset % (N / G)) * G + l.val⟩)
  have hDisjWW : ∀ p < gridSize, ∀ q < gridSize, p ≠ q → ∀ x, x ∈ W p → x ∈ W q → False := by
    intro p _ q _ hne x hxp hxq
    rcases hxp with ⟨rp, hrp, _, cp, hcp, hxp⟩ | ⟨rp, hrp, _, gp, hgp, hxp⟩
    · rcases hxq with ⟨rq, hrq, _, cq, hcq, hxq⟩ | ⟨_, _, _, _, _, hxq⟩
      · have hoff : (p * BM + rp) * N + cp = (q * BM + rq) * N + cq := by
          have := hxp.symm.trans hxq; injection this
        have hrow : p * BM + rp = q * BM + rq := by
          have hdiv := congrArg (· / N) hoff
          dsimp only at hdiv
          rw [row_col_div hcp, row_col_div hcq] at hdiv
          exact hdiv
        have hpq : p = q := by
          have hdiv := congrArg (· / BM) hrow
          dsimp only at hdiv
          rw [row_col_div hrp, row_col_div hrq] at hdiv
          exact hdiv
        exact hne hpq
      · have := hxp.symm.trans hxq; injection this with _ hreg _; exact hOS hreg
    · rcases hxq with ⟨_, _, _, _, _, hxq⟩ | ⟨rq, hrq, _, gq, hgq, hxq⟩
      · have := hxp.symm.trans hxq; injection this with _ hreg _; exact hOS hreg.symm
      · have hoff : (p * BM + rp) * (N / G) + gp = (q * BM + rq) * (N / G) + gq := by
          have := hxp.symm.trans hxq; injection this
        have hrow : p * BM + rp = q * BM + rq := by
          have hdiv := congrArg (· / (N / G)) hoff
          dsimp only at hdiv
          rw [row_col_div hgp, row_col_div hgq] at hdiv
          exact hdiv
        have hpq : p = q := by
          have hdiv := congrArg (· / BM) hrow
          dsimp only at hdiv
          rw [row_col_div hrp, row_col_div hrq] at hdiv
          exact hdiv
        exact hne hpq
  have hDisjWR : ∀ p < gridSize, ∀ q < gridSize, ∀ x, x ∈ W p → x ∈ R q → False := by
    intro p _ q _ x hxp ⟨_, _, _, _, _, hxq⟩
    rcases hxp with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩
    · injection hxq with _ hreg _; exact hOT hreg
    · injection hxq with _ hreg _; exact hST hreg
  have hAcc : ∀ p < gridSize, ∀ x ∈ R p ∪ W p, AccessibleAt symm (gridAgent rank p) x := by
    intro p _ x hx
    rcases hx with ⟨_, _, _, _, _, rfl⟩ | (⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩) <;>
      exact ⟨trivial, Or.inl rfl⟩
  have hSeg : ∀ p < gridSize, ∀ σ : DistState,
      DistState.AgreesOn (R p) σ₀ σ →
      DistState.SameLocal (gridAgent rank p) σ₀ σ →
      (Segment.ofStmts (gridAgent rank p) (_quant_kernel_fixed out outScale t N G BM).toAlgKernel.body).reads σ ⊆ R p ∧
      (Segment.ofStmts (gridAgent rank p) (_quant_kernel_fixed out outScale t N G BM).toAlgKernel.body).writes σ ⊆ W p ∧
      ∃ σ', (Segment.ofStmts (gridAgent rank p) (_quant_kernel_fixed out outScale t N G BM).toAlgKernel.body).run σ = some σ' ∧
        ∀ x ∈ W p, σ'.cell x = expected x := by
    intro p hp σ hagree hlocal
    have hpid : (σ.view (gridAgent rank p)).pids 0 = p := rfl
    have hregsEq : (σ.view (gridAgent rank p)).regs = (σ₀.view (gridAgent rank p)).regs :=
      (congrArg BlockState.regs hlocal).symm
    have hm : (σ.view (gridAgent rank p)).regs .int [] "m" = some (Tile.scalar (m : Int)) := by
      rw [hregsEq]; exact hInit p hp
    have hex := k8_fixed_cta_exec out outScale t N G BM m (σ.view (gridAgent rank p))
      hG hGN hOT hST hOS hm
    rw [hpid] at hex
    refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨q, hq, rfl⟩
      obtain ⟨hreg, r, hr, hrm, c, hc, hoff⟩ := hex.1 q hq
      refine ⟨r, hr, hrm, c, hc, ?_⟩
      rw [hreg, hoff, address_plain_gridAgent rank p hTPlain]
    · rintro x ⟨q, hq, rfl⟩
      rcases hex.2.1 q hq with ⟨hreg, r, hr, hrm, c, hc, hoff⟩ | ⟨hreg, r, hr, hrm, g, hg, hoff⟩
      · left; refine ⟨r, hr, hrm, c, hc, ?_⟩
        rw [hreg, hoff, address_plain_gridAgent rank p hOutPlain]
      · right; refine ⟨r, hr, hrm, g, hg, ?_⟩
        rw [hreg, hoff, address_plain_gridAgent rank p hScPlain]
    · obtain ⟨s', hs', hwrOut, hwrSc, _⟩ := hex.2.2
      have hmemT : ∀ r < BM, p * BM + r < m → ∀ c < N,
          (σ.view (gridAgent rank p)).mem t ((p * BM + r) * N + c) =
            σ₀.cell ⟨.global rank, t, (p * BM + r) * N + c⟩ := by
        intro r hr hrm c hc
        have hv := DistState.subView_mem_visible σ (a := gridAgent rank p) (c := gridCta rank p) rfl
          _ (ViewName.visible_address (gridAgent rank p) t ((p * BM + r) * N + c))
        rw [← DistState.view_eq_subView, ViewName.name_address,
          address_plain_gridAgent rank p hTPlain] at hv
        exact hv.trans (hagree _ ⟨r, hr, hrm, c, hc, rfl⟩).symm
      refine ⟨σ.setView (gridAgent rank p) s', ?_, ?_⟩
      · rw [Segment.ofStmts_run_view, hs']; rfl
      · intro x hx
        rcases hx with ⟨r, hr, hrm, c, hc, rfl⟩ | ⟨r, hr, hrm, g, hg, rfl⟩
        · have hvis := ViewName.visible_address (gridAgent rank p) out ((p * BM + r) * N + c)
          have haddr := address_plain_gridAgent rank p hOutPlain ((p * BM + r) * N + c)
          have hset := DistState.cell_setSubView_of_visible σ (a := gridAgent rank p) (c := gridCta rank p)
            rfl s' _ hvis
          rw [DistState.setView_eq_setSubView, ← haddr, hset, ViewName.name_address]
          change s'.mem out ((p * BM + r) * N + c) = _
          rw [hwrOut r hr hrm c hc]
          have hdiv : ((p * BM + r) * N + c) / N = p * BM + r := row_col_div hc
          have hmod : ((p * BM + r) * N + c) % N = c := row_col_mod hc
          have hNd : (N / G) * G = N := Nat.div_mul_cancel hGN
          have hcellEq : (fun l : Fin G => (σ.view (gridAgent rank p)).mem t
              ((p * BM + r) * N + (c / G) * G + l.val)) =
              (fun l : Fin G => σ₀.cell ⟨.global rank, t, (p * BM + r) * N + (c / G) * G + l.val⟩) := by
            funext l
            have hlt : (c / G) * G + l.val < N := by
              have hcg : c / G < N / G := (Nat.div_lt_iff_lt_mul hG).mpr (by rw [hNd]; exact hc)
              have h1 : (c / G + 1) * G ≤ (N / G) * G := Nat.mul_le_mul_right G hcg
              have := l.isLt; nlinarith
            rw [Nat.add_assoc]
            exact hmemT r hr hrm ((c / G) * G + l.val) hlt
          simp only [expected, haddr, ↓reduceIte, hdiv, hmod, hcellEq]
        · have hvis := ViewName.visible_address (gridAgent rank p) outScale ((p * BM + r) * (N / G) + g)
          have haddr := address_plain_gridAgent rank p hScPlain ((p * BM + r) * (N / G) + g)
          have hset := DistState.cell_setSubView_of_visible σ (a := gridAgent rank p) (c := gridCta rank p)
            rfl s' _ hvis
          rw [DistState.setView_eq_setSubView, ← haddr, hset, ViewName.name_address]
          change s'.mem outScale ((p * BM + r) * (N / G) + g) = _
          rw [hwrSc r hr hrm g hg]
          have hdiv : ((p * BM + r) * (N / G) + g) / (N / G) = p * BM + r := row_col_div hg
          have hmod : ((p * BM + r) * (N / G) + g) % (N / G) = g := row_col_mod hg
          have hNd : (N / G) * G = N := Nat.div_mul_cancel hGN
          have hcellEq : (fun l : Fin G => (σ.view (gridAgent rank p)).mem t
              ((p * BM + r) * N + g * G + l.val)) =
              (fun l : Fin G => σ₀.cell ⟨.global rank, t, (p * BM + r) * N + g * G + l.val⟩) := by
            funext l
            have hlt : g * G + l.val < N := by
              have h1 : (g + 1) * G ≤ (N / G) * G := Nat.mul_le_mul_right G hg
              have := l.isLt; nlinarith
            rw [Nat.add_assoc]
            exact hmemT r hr hrm (g * G + l.val) hlt
          simp only [expected, haddr, Ne.symm hOS, ↓reduceIte, hdiv, hmod, hcellEq]
  obtain ⟨_, _, _, hImpl, hCanComp, hComp⟩ :=
    pureGridLaunch_judgment (_quant_kernel_fixed out outScale t N G BM).toAlgKernel.body
      rank gridSize symm reach w σ₀ R W expected hDisjWW hDisjWR hAcc hSeg
  refine ⟨⟨hImpl.1, fun sched f hrun hdone => ?_⟩, hComp, hCanComp⟩
  obtain ⟨hW, hF⟩ := hImpl.2 sched f hrun hdone
  refine ⟨?_, ?_, ?_⟩
  · intro row hrow col hcol
    have hpLt : row / BM < gridSize :=
      (Nat.div_lt_iff_lt_mul hBM).mpr (lt_of_lt_of_le hrow hCover)
    have hdecomp : (row / BM) * BM + row % BM = row := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod row BM
    have hmemW : ⟨.global rank, out, row * N + col⟩ ∈ W (row / BM) :=
      Or.inl ⟨row % BM, Nat.mod_lt row hBM, by omega, col, hcol, by rw [hdecomp]⟩
    have hdiv : (row * N + col) / N = row := row_col_div hcol
    have hmod : (row * N + col) % N = col := row_col_mod hcol
    simpa [expected, groupInputCells, hdiv, hmod] using hW (row / BM) hpLt _ hmemW
  · intro row hrow g hg
    have hpLt : row / BM < gridSize :=
      (Nat.div_lt_iff_lt_mul hBM).mpr (lt_of_lt_of_le hrow hCover)
    have hdecomp : (row / BM) * BM + row % BM = row := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod row BM
    have hmemW : ⟨.global rank, outScale, row * (N / G) + g⟩ ∈ W (row / BM) :=
      Or.inr ⟨row % BM, Nat.mod_lt row hBM, by omega, g, hg, by rw [hdecomp]⟩
    have hdiv : (row * (N / G) + g) / (N / G) = row := row_col_div hg
    have hmod : (row * (N / G) + g) % (N / G) = g := row_col_mod hg
    simpa [expected, groupInputCells, Ne.symm hOS, hdiv, hmod] using hW (row / BM) hpLt _ hmemW
  · intro a haOut haSc
    refine hF a (fun p _ hxW => ?_)
    rcases hxW with ⟨r, _, hrm, c, hc, heq⟩ | ⟨r, _, hrm, g, hg, heq⟩
    · exact haOut (p * BM + r) hrm c hc heq
    · exact haSc (p * BM + r) hrm g hg heq

/-- Signed (K-T04 follow-up, #1374). Specialization of `quant_fixed_launch_final_memory` to the T04 host launch
(`T04:410–420`: `BM = 16`, `FP8_GSIZE = 128`, `grid = (cdiv(m, 16),)`). -/
theorem quant_fixed_host_launch_final_memory (rank : Rank) (m : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hN : 128 ∣ N)
    (hOutPlain : PlainRegion out) (hScPlain : PlainRegion outScale) (hTPlain : PlainRegion t)
    (hOT : out ≠ t) (hST : outScale ≠ t) (hOS : out ≠ outScale) :
    let l := quantFixedLaunch out outScale t N 128 16 rank ((m + 16 - 1) / 16) symm reach w
    ∃ (qE : (Fin 128 → MemCell) → Fin 128 → MemCell) (qS : (Fin 128 → MemCell) → MemCell),
      ∀ init, QuantInit rank ((m + 16 - 1) / 16) m init →
        ImplementsAll l init (QuantPost out outScale t N 128 qE qS m (by decide) rank init) ∧
        Completes l init ∧
        CanCompleteFromEveryPrefix l init :=
  quant_fixed_launch_final_memory out outScale t N 128 16 rank ((m + 16 - 1) / 16) m
    symm reach w (by decide) (by decide) hN (by omega)
    hOutPlain hScPlain hTPlain hOT hST hOS

/-! ## Original (unrepaired) K8 `_quant_kernel`: distributed negative control -/

/-- Distributed launch of the pinned unrepaired K8 (`_quant_kernel`, `T04:336–372`)
without the row bound on `scale_mask`. -/
noncomputable def quantPinnedLaunch (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) : Launch Unit :=
  pureGridLaunch (_quant_kernel out outScale t N G BM).toAlgKernel.body rank gridSize symm reach w

/-- Write cells of pinned K8 in CTA `p`: note `out_scale` is written for ALL
`r < BM` (not bounded by `m`!). -/
private def k8PinnedCtaWrite (m p : Nat) (c : BlockCell) : Prop :=
  (c.1 = out ∧ ∃ r < BM, p * BM + r < m ∧ ∃ col < N, c.2 = (p * BM + r) * N + col) ∨
  (c.1 = outScale ∧ ∃ r < BM, ∃ g < N / G, c.2 = (p * BM + r) * (N / G) + g)

/-- Loop invariant for pinned K8 in CTA `p`: tracks `k8Inv`, `FP8_MAX_INV`, and
the out-of-bounds scale overwrite to `MemCell.of .real (some 0)` on rows `≥ m`. -/
private def k8PinnedExecInv (m p : Nat) (cur : Nat) (s : BlockState) : Prop :=
  k8Inv out outScale t N G BM m p cur s ∧
  s.regs .real [] "FP8_MAX_INV" = some (Tile.scalar (some invFP8Max)) ∧
  (∀ r < BM, m ≤ p * BM + r → ∀ g < min cur (N / G),
    s.mem outScale ((p * BM + r) * (N / G) + g) = MemCell.of .real (some 0))

private theorem k8_pinned_loop_exec (m p : Nat) (hG : 0 < G) (hOS : out ≠ outScale)
    (cur : Nat) (s : BlockState)
    (hcur : cur < N / G) (hI : k8PinnedExecInv out outScale t N G BM m p cur s) :
    ExecInv (k8CtaRead t N BM m p) (k8PinnedCtaWrite out outScale N G BM m p)
      (k8PinnedLoop N G BM) (s.setReg "i" .nat [] (Tile.scalar cur))
      (k8PinnedExecInv out outScale t N G BM m p (cur + 4)) := by
  have hcols := (Nat.mul_le_mul_right G hcur.le).trans (Nat.div_mul_le_self N G)
  obtain ⟨⟨hm, ⟨vr, hvr, hvrd⟩, ⟨vc, hvc, hvcd⟩, ⟨vi, hvi, hvid⟩, ⟨vo, hvo, hvod⟩, ⟨vs, hvs, hvsd⟩⟩,
    hinv, hclob⟩ := hI
  let s0 := s.setReg "i" .nat [] (Tile.scalar cur)
  let gmFn : TileIndex [BM, 4 * G] → Bool := fun idx =>
    decide (((p * BM + idx.1.val : Nat) : Int) < (m : Int)) && decide (idx.2.1.val < N - cur * G)
  let smRawFn : TileIndex [1, 4] → Bool := fun idx => decide (idx.2.1.val < N / G - cur)
  let smFn : TileIndex [BM, 4] → Bool := fun idx => decide (idx.2.1.val < N / G - cur)
  have hgmEv : evalOp
      (.boolAnd Broadcast.nil.consL.consR
        (.lt .int .scalarR (Op.castNatToInt (shape := [BM, 1]) (Op.expandDim 1 (.ref .nat [BM] "off_m"))) (.ref .int [] "m"))
        (.lt .nat .scalarR (Op.expandDim 0 (.ref .nat [4 * G] "off_n"))
          (maskDiff (.constNat N) (.mul .nat .nil (.ref .nat [] "i") (.constNat G)))))
      s0 = some ⟨gmFn⟩ := by
    simp [maskDiff, TileShape.allIndices, Tile.cop, Tile.bop, ComparableDType.ge, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, hcur.le, hcols,
      s0, evalOp, evalOp_col, evalOp_row, hm, hvr, hvc]
    apply funext
    rintro ⟨r, j, ⟨⟩⟩
    simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, hvrd, hvcd, gmFn]
  unfold k8PinnedLoop k8Loop k8MaskPinned
  refine execInv_pure (by simp [opReads, opReads_col, opReads_row]) hgmEv ?_
  have hsmEv : evalOp
      (.lt .nat .scalarR (Op.expandDim 0 (.arange 4)) (maskDiff (.constNat (N / G)) (.ref .nat [] "i")))
      (s0.setReg "group_mask" .bool [BM, 4 * G] ⟨gmFn⟩) = some ⟨smRawFn⟩ := by
    simp [maskDiff, TileShape.allIndices, Tile.cop, Tile.bop, ComparableDType.ge, NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, hcur.le, hcols,
      s0, evalOp, evalOp_row]
    apply funext
    rintro ⟨r, u, ⟨⟩⟩
    simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex, smRawFn]
  refine execInv_pure (by simp [opReads, opReads_row]) hsmEv ?_
  let s2 := (s0.setReg "group_mask" .bool [BM, 4 * G] ⟨gmFn⟩).setReg "scale_mask" .bool [1, 4] ⟨smRawFn⟩
  let l0Fn : TileIndex [BM, 4 * G] → WithBot ℝ := fun idx =>
    if gmFn idx then
      s2.readMemValue .bf16 t ((p * BM + idx.1.val) * N + (idx.2.1.val + cur * G))
    else some 0
  have hl0Ev : evalOp
      (.load .bf16 (.ptr (.ref .ptr [BM, 4 * G] "input_ptrs"))
        (.maskOther (.ref .bool [BM, 4 * G] "group_mask")
          ((Op.castFloat .real .bf16 (.const 0.0)).broadcast [BM, 4 * G])))
      s2 = some ⟨l0Fn⟩ := by
    have hvi2 : s2.regs .ptr [BM, 4 * G] "input_ptrs" = some vi := by simp [s2, s0, hvi]
    have hgm2 : s2.regs .bool [BM, 4 * G] "group_mask" = some ⟨gmFn⟩ := by simp [s2]
    have h0 : (0.0 : ℝ) = 0 := by norm_num
    simp only [evalOp.eq_def]
    simp [hvi2, hgm2, FloatDType.cast, h0]
    funext ⟨r, j, u⟩
    cases u
    simp [l0Fn, hvid]
  let s3 := s2.setReg "__veritile_load_0" .bf16 [BM, 4 * G] ⟨l0Fn⟩
  refine execInv_cons (by show stepStmt _ s2 = some s3; simp only [stepStmt, hl0Ev]; rfl) ?_ (fun _ hc => by simp [stmtFoot] at hc) ?_
  · intro c hc
    have hvi2 : s2.regs .ptr [BM, 4 * G] "input_ptrs" = some vi := by simp [s2, s0, hvi]
    have hgm2 : s2.regs .bool [BM, 4 * G] "group_mask" = some ⟨gmFn⟩ := by simp [s2]
    rw [stmtFoot] at hc
    dsimp only at hc
    change c ∈ opReads _ s2 at hc
    have hc' := Eq.mp (congrArg (c ∈ ·) (opReads_load_maskOther "input_ptrs" "group_mask" _ s2
      ((opReads_broadcast _ _).trans (opReads_castFloat_const_bf16 _ _)))) hc
    obtain ⟨⟨r, j, un⟩, hg, rfl⟩ := mem_accessCells_ptr_maskOther _ _ _ s2 vi ⟨gmFn⟩ hvi2 hgm2 hc'
    cases un
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hg
    rw [hvid]
    exact ⟨rfl, r.val, r.isLt, by omega, j.val + cur * G, by omega, rfl⟩
  let gTile : Tile .bf16 [BM * 4, G] := Tile.reshape (⟨l0Fn⟩ : Tile .bf16 [BM, 4 * G])
  have hgEv : evalOp (.reshape [BM * 4, G] (.ref .bf16 [BM, 4 * G] "__veritile_load_0")) s3 =
      some gTile := by
    simp [evalOp, s3, gTile]
  refine execInv_pure (by simp [opReads]) hgEv ?_
  let s4 := s3.setReg "group" .bf16 [BM * 4, G] gTile
  let absTile : Tile .real [BM * 4, G] :=
    ⟨fun i => FloatDType.bf16.cast .real
      (FloatDType.bf16.ofWithBot ((FloatDType.bf16.toWithBot (gTile.data i)).map (fun x => |x|)))⟩
  have hax : 0 < TileShape.axisDim [BM * 4, G] 1 := hG
  let maxTile : Tile .real [BM * 4, 1] :=
    ⟨fun outIdx =>
      (Finset.univ : Finset (Fin (TileShape.axisDim [BM * 4, G] 1))).sup'
        ⟨⟨0, hax⟩, Finset.mem_univ _⟩
        (fun k => absTile.data (TileShape.replaceAxisIndex [BM * 4, G] 1 outIdx k))⟩
  let scaleTile : Tile .real [BM * 4, 1] :=
    Tile.bop NumericDType.real.mul .scalarR
      ⟨fun i => FloatDType.real.cast .real (maxTile.data i)⟩
      (Tile.scalar (some invFP8Max))
  have hscEv : evalOp
      (.mul .real .scalarR
        (.castFloat .real .real (.reduceMax 1 Bool.true
          (.castFloat .bf16 .real (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group")))))
        (.ref .real [] "FP8_MAX_INV")) s4 = some scaleTile := by
    have hg4 : s4.regs .bf16 [BM * 4, G] "group" = some gTile := by simp [s4]
    have hf4 : s4.regs .real [] "FP8_MAX_INV" = some (Tile.scalar (some invFP8Max)) := by
      simp [s4, s3, s2, s0, hinv]
    have habs : evalOp (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group")) s4 =
        some ⟨fun i => FloatDType.bf16.ofWithBot ((FloatDType.bf16.toWithBot (gTile.data i)).map (fun x => |x|))⟩ :=
      (evalOp_absFloat _ s4).trans (by simp [hg4])
    have hcast1 : evalOp (.castFloat .bf16 .real (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group"))) s4 =
        some absTile :=
      (evalOp_castFloat _ s4).trans (option_bind_congr_left habs _)
    have hrm : evalOp (.reduceMax 1 Bool.true
        (.castFloat .bf16 .real (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group")))) s4 =
        some maxTile :=
      (evalOp_reduceMax 1 Bool.true _ s4).trans ((option_bind_congr_left hcast1 _).trans (by
        simp [Tile.reduceMax, Tile.reduceMaxKeep, hax, maxTile]; rfl))
    have hcast2 : evalOp (.castFloat .real .real (.reduceMax 1 Bool.true
        (.castFloat .bf16 .real (.absFloat .bf16 (.ref .bf16 [BM * 4, G] "group"))))) s4 =
        some ⟨fun i => FloatDType.real.cast .real (maxTile.data i)⟩ :=
      (evalOp_castFloat _ s4).trans (option_bind_congr_left hrm _)
    rw [evalOp]
    exact (option_bind_congr_left hcast2 _).trans (by simp [hf4, scaleTile]; rfl)
  refine execInv_pure (by simp [opReads.eq_def]) hscEv ?_
  let s5 := s4.setReg "scale" .real [BM * 4, 1] scaleTile
  let quantTile : Tile .f8e4 [BM * 4, G] :=
    ⟨fun i => FloatDType.real.cast .f8e4
      (WithBot.realDiv (FloatDType.bf16.cast .real (gTile.data i))
        (scaleTile.data (Broadcast.nil.consR.consSame.rightIndex i)))⟩
  have hqEv : evalOp
      (.castFloat .real .f8e4 (.withPrecision .real .fp32
        (.div .real Broadcast.nil.consR.consSame
          (.castFloat .bf16 .real (.ref .bf16 [BM * 4, G] "group")) (.ref .real [BM * 4, 1] "scale"))))
      s5 = some quantTile := by
    have hg5 : s5.regs .bf16 [BM * 4, G] "group" = some gTile := by simp [s5, s4]
    have hs5 : s5.regs .real [BM * 4, 1] "scale" = some scaleTile := by simp [s5]
    rw [evalOp_castFloat, evalOp_withPrecision, evalOp, evalOp_castFloat]
    simp [hg5, hs5, quantTile, tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]
  refine execInv_pure (by simp [opReads.eq_def]) hqEv ?_
  let s6 := s5.setReg "quant" .f8e4 [BM * 4, G] quantTile
  let outTile : Tile .f8e4 [BM, 4 * G] := Tile.reshape quantTile
  let outScaleTile : Tile .real [BM, 4] := Tile.reshape scaleTile
  -- For any out-of-bounds row `m ≤ p * BM + r`, `outScaleTile (r, u) = some 0`!
  have houtScaleZero : ∀ (r : Fin BM) (u : Fin 4), m ≤ p * BM + r.val →
      outScaleTile.data (r, u, ()) = some (0 : ℝ) := by
    intro r u hge
    have hrgLt : r.val * 4 + u.val < BM * 4 := by
      have : (r.val + 1) * 4 ≤ BM * 4 := Nat.mul_le_mul_right 4 r.isLt
      omega
    let rg : Fin (BM * 4) := ⟨r.val * 4 + u.val, hrgLt⟩
    have hlin : TileShape.linearIndex [BM, 4] (r, u, ()) = rg.val * 1 + 0 := by
      simp [TileShape.linearIndex, TileShape.product, rg]
    have h1 : outScaleTile.data (r, u, ()) = scaleTile.data (rg, ⟨0, by decide⟩, ()) := by
      simp only [outScaleTile, Tile.reshape, hlin, allIndices_two_getElem? (BM * 4) 1 rg ⟨0, by decide⟩]
    have hsup : maxTile.data (rg, ⟨0, by decide⟩, ()) = some (0 : ℝ) := by
      have hcongr : (fun k : Fin G => absTile.data (TileShape.replaceAxisIndex [BM * 4, G] 1 (rg, ⟨0, by decide⟩, ()) k)) =
          (fun _ : Fin G => (some (0 : ℝ) : WithBot ℝ)) := by
        funext k
        have hjLt : u.val * G + k.val < 4 * G := by
          have : (u.val + 1) * G ≤ 4 * G := Nat.mul_le_mul_right G u.isLt
          have := k.isLt
          nlinarith
        let jf : Fin (4 * G) := ⟨u.val * G + k.val, hjLt⟩
        have hlin2 : TileShape.linearIndex [BM * 4, G] (rg, k, ()) = r.val * (4 * G) + jf.val := by
          simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, rg, jf]; ring
        have hg0 : gTile.data (rg, k, ()) = some (0 : ℝ) := by
          simp only [gTile, Tile.reshape, hlin2, allIndices_two_getElem? BM (4 * G) r jf, l0Fn]
          have hgmFalse : gmFn (r, jf, ()) = Bool.false := by
            simp only [gmFn, Bool.and_eq_false_iff, decide_eq_false_iff_not]
            left; omega
          simp [hgmFalse]
        change FloatDType.bf16.cast .real
          (FloatDType.bf16.ofWithBot ((FloatDType.bf16.toWithBot (gTile.data (rg, k, ()))).map (fun x => |x|))) = _
        rw [hg0]
        show some |(0 : ℝ)| = some 0
        simp
      change (Finset.univ : Finset (Fin G)).sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩
        (fun k : Fin G => absTile.data (TileShape.replaceAxisIndex [BM * 4, G] 1 (rg, ⟨0, by decide⟩, ()) k)) = _
      rw [hcongr]
      exact Finset.sup'_const _ _
    rw [h1]
    simp only [scaleTile, Tile.bop_data, Broadcast.leftIndex, Broadcast.rightIndex,
      FloatDType.cast, FloatDType.real_toWithBot, FloatDType.real_ofWithBot,
      Tile.scalar_data, NumericDType.mul]
    rw [hsup]
    show some ((0 : ℝ) * invFP8Max) = some 0
    simp
  -- Store 1 (`out_ptrs`)
  have hvo6 : s6.regs .ptr [BM, 4 * G] "out_ptrs" = some vo := by simp [s6, s5, s4, s3, s2, s0, hvo]
  have hgm6 : s6.regs .bool [BM, 4 * G] "group_mask" = some ⟨gmFn⟩ := by simp [s6, s5, s4, s3, s2]
  have hq6 : s6.regs .f8e4 [BM * 4, G] "quant" = some quantTile := by simp [s6]
  let s7 := (TileShape.allIndices [BM, 4 * G]).foldl
    (fun acc i =>
      let pt := vo.data i
      if gmFn i then acc.writeMemTyped .f8e4 pt.1 pt.2 (outTile.data i) else acc) s6
  have hstore1 : stepStmt
      (.store .f8e4 [BM, 4 * G] (.ptr (.ref .ptr [BM, 4 * G] "out_ptrs"))
        (.reshape [BM, 4 * G] (.ref .f8e4 [BM * 4, G] "quant")) (.mask (.ref .bool [BM, 4 * G] "group_mask")))
      s6 = some s7 := by
    simp [stepStmt, evalOp, hvo6, hgm6, hq6, outTile, s7]
  have hfold1_pres_scale : ∀ o, s7.mem outScale o = s6.mem outScale o := by
    intro o
    have hpres : ∀ (l : List (TileIndex [BM, 4 * G])) (st : BlockState),
        (l.foldl (fun acc i =>
          let pt := vo.data i
          if gmFn i then acc.writeMemTyped .f8e4 pt.1 pt.2 (outTile.data i) else acc) st).mem outScale o =
        st.mem outScale o := by
      intro l
      induction l with
      | nil => intro _; rfl
      | cons a rest ih =>
        intro st
        rw [List.foldl_cons, ih]
        by_cases ha : gmFn a = Bool.true
        · rcases a with ⟨ra, ja, ⟨⟩⟩
          simp [ha, hvod, BlockState.writeMemTyped, BlockState.writeMemAs, Ne.symm hOS]
        · simp [ha]
    exact hpres _ s6
  refine execInv_cons hstore1 ?_ ?_ ?_
  · intro c hc; simp [stmtFoot, memReads, maskReads, opReads] at hc
  · intro c hc
    simp only [stmtFoot] at hc
    obtain ⟨⟨r, j, un⟩, hg, rfl⟩ := mem_accessCells_ptr_mask _ _ s6 vo ⟨gmFn⟩ hvo6 hgm6 hc
    cases un
    simp only [gmFn, Bool.and_eq_true, decide_eq_true_eq] at hg
    rw [hvod]
    exact Or.inl ⟨rfl, r.val, r.isLt, by omega, j.val + cur * G, by omega, rfl⟩
  -- Store 2 (`out_scale_ptrs`, remapped `[1, 4]` mask without row bound)
  have hreg7 : s7.regs = s6.regs := step_store_regs hstore1
  have hvs7 : s7.regs .ptr [BM, 4] "out_scale_ptrs" = some vs := by
    simp [hreg7, s6, s5, s4, s3, s2, s0, hvs]
  have hsm7 : s7.regs .bool [1, 4] "scale_mask" = some ⟨smRawFn⟩ := by
    simp [hreg7, s6, s5, s4, s3, s2]
  have hsc7 : s7.regs .real [BM * 4, 1] "scale" = some scaleTile := by
    simp [hreg7, s6, s5]
  have hremapEv : evalOp (.remap [BM, 4] Broadcast.nil.consSame.consL.leftIndex (.ref .bool [1, 4] "scale_mask")) s7 =
      some ⟨smFn⟩ := by
    simp [evalOp, hsm7]
    apply Tile.ext
    rintro ⟨r, u, ⟨⟩⟩
    rfl
  let s8 := (TileShape.allIndices [BM, 4]).foldl
    (fun acc i =>
      let pt := vs.data i
      if smFn i then acc.writeMemTyped .real pt.1 pt.2 (outScaleTile.data i) else acc) s7
  have hstore2 : stepStmt
      (.store .real [BM, 4] (.ptr (.ref .ptr [BM, 4] "out_scale_ptrs"))
        (.reshape [BM, 4] (.ref .real [BM * 4, 1] "scale"))
        (.mask (.remap [BM, 4] Broadcast.nil.consSame.consL.leftIndex (.ref .bool [1, 4] "scale_mask"))))
      s7 = some s8 := by
    simp [stepStmt, evalOp, hvs7, hsc7, hremapEv, outScaleTile, s8]
  have hvsAgree : ∀ x ∈ TileShape.allIndices [BM, 4], ∀ y ∈ TileShape.allIndices [BM, 4],
      smFn x = Bool.true → smFn y = Bool.true → vs.data x = vs.data y →
      FloatDType.real.storeValue (outScaleTile.data x) = FloatDType.real.storeValue (outScaleTile.data y) := by
    intro ⟨rx, ux, ⟨⟩⟩ _ ⟨ry, uy, ⟨⟩⟩ _ hax hay hptr
    simp only [hvsd, Prod.mk.injEq, true_and] at hptr
    simp only [smFn, decide_eq_true_eq] at hax hay
    have hNGpos : 0 < N / G := by omega
    have hrow : p * BM + rx.val = p * BM + ry.val := by
      have hdiv := congrArg (· / (N / G)) hptr
      dsimp only at hdiv
      rw [row_col_div (by omega : ux.val + cur < N / G),
        row_col_div (by omega : uy.val + cur < N / G)] at hdiv
      exact hdiv
    have hrxry : rx = ry := Fin.ext (by omega)
    have huxuy : ux = uy := Fin.ext (by rw [hrow] at hptr; omega)
    subst hrxry; subst huxuy; rfl
  have hfold2 := foldl_writeMemTyped_ptr .real smFn vs.data outScaleTile.data
    (TileShape.allIndices [BM, 4]) s7 hvsAgree
  refine execInv_cons hstore2 ?_ ?_ ?_
  · intro c hc; simp [stmtFoot, memReads, maskReads, opReads] at hc
  · intro c hc
    simp only [stmtFoot] at hc
    obtain ⟨⟨r, u, un⟩, hg, rfl⟩ := mem_accessCells_ptr_maskExpr _ _ s7 vs ⟨smFn⟩ hvs7 hremapEv hc
    cases un
    simp only [smFn, decide_eq_true_eq] at hg
    rw [hvsd]
    exact Or.inr ⟨rfl, r.val, r.isLt, u.val + cur, by omega, rfl⟩
  have hreg8 : s8.regs = s7.regs := step_store_regs hstore2
  have hniEv : evalOp (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "input_ptrs")
      (.mul .nat .nil (.constNat 4) (.constNat G))) s8 =
      some (Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G))) := by
    simp [evalOp, hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvi, tile_bop_nat_mul_scalar]
  refine execInv_pure (by simp [opReads]) hniEv ?_
  have hnoEv : evalOp (.ptrAdd .scalarR (.ref .ptr [BM, 4 * G] "out_ptrs")
      (.mul .nat .nil (.constNat 4) (.constNat G)))
      (s8.setReg "input_ptrs" .ptr [BM, 4 * G] (Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G)))) =
      some (Tile.ptrAdd .scalarR vo (Tile.scalar (4 * G))) := by
    simp [evalOp, hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvo, tile_bop_nat_mul_scalar]
  refine execInv_pure (by simp [opReads]) hnoEv ?_
  have hnsEv : evalOp (.ptrAdd .scalarR (.ref .ptr [BM, 4] "out_scale_ptrs") (.constNat 4))
      ((s8.setReg "input_ptrs" .ptr [BM, 4 * G] (Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G)))).setReg
        "out_ptrs" .ptr [BM, 4 * G] (Tile.ptrAdd .scalarR vo (Tile.scalar (4 * G)))) =
      some (Tile.ptrAdd .scalarR vs (Tile.scalar 4)) := by
    simp [evalOp, hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvs]
  refine execInv_pure (by simp [opReads]) hnsEv ?_
  refine execInv_nil ⟨?_, ?_, ?_⟩
  · refine ⟨by simp [hreg8, hreg7, s6, s5, s4, s3, s2, s0, hm],
      ⟨vr, by simp [hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvr], hvrd⟩,
      ⟨vc, by simp [hreg8, hreg7, s6, s5, s4, s3, s2, s0, hvc], hvcd⟩,
      ⟨Tile.ptrAdd .scalarR vi (Tile.scalar (4 * G)), by simp,
        fun r j => by simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, hvid]; ring⟩,
      ⟨Tile.ptrAdd .scalarR vo (Tile.scalar (4 * G)), by simp,
        fun r j => by simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, hvod]; ring⟩,
      ⟨Tile.ptrAdd .scalarR vs (Tile.scalar 4), by simp,
        fun r u => by simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex, hvsd]; ring⟩⟩
  · simp [hreg8, hreg7, s6, s5, s4, s3, s2, s0, hinv]
  · intro r hr hge g hg
    change s8.mem outScale ((p * BM + r) * (N / G) + g) = MemCell.of .real (some 0)
    have hgNG : g < N / G := lt_of_lt_of_le hg (Nat.min_le_right _ _)
    have hgCur4 : g < cur + 4 := lt_of_lt_of_le hg (Nat.min_le_left _ _)
    by_cases hprev : g < cur
    · have hnotNew : ∀ x ∈ TileShape.allIndices [BM, 4], smFn x = Bool.true →
          (outScale, (p * BM + r) * (N / G) + g) ≠ vs.data x := by
        intro ⟨rx, ux, ⟨⟩⟩ _ hax heq
        simp only [hvsd, Prod.mk.injEq, true_and] at heq
        simp only [smFn, decide_eq_true_eq] at hax
        have hNGpos : 0 < N / G := by omega
        have hmod := congrArg (· % (N / G)) heq
        dsimp only at hmod
        rw [row_col_mod hgNG, row_col_mod (by omega : ux.val + cur < N / G)] at hmod
        omega
      exact (hfold2.2 outScale ((p * BM + r) * (N / G) + g) hnotNew).trans
        ((hfold1_pres_scale _).trans (hclob r hr hge g (lt_min hprev hgNG)))
    · let u : Nat := g - cur
      have huLt : u < 4 := by omega
      let rf : Fin BM := ⟨r, hr⟩
      let uf : Fin 4 := ⟨u, huLt⟩
      have hact : smFn (rf, uf, ()) = Bool.true := by
        simp only [smFn, decide_eq_true_eq, uf, u]; omega
      have hptr : vs.data (rf, uf, ()) = (outScale, (p * BM + r) * (N / G) + g) := by
        rw [hvsd]; simp only [rf, uf, u, Prod.mk.injEq, true_and]; omega
      have hmem := hfold2.1 (rf, uf, ()) (TileShape.mem_allIndices [BM, 4] _) hact
      rw [hptr] at hmem
      refine hmem.trans ?_
      rw [houtScaleZero rf uf hge]
      rfl

/-- Private single-CTA execution witness of pinned K8 (`_quant_kernel`). -/
private theorem k8_pinned_cta_exec (m : Nat) (s : BlockState)
    (hG : 0 < G) (hOS : out ≠ outScale)
    (hm : s.regs .int [] "m" = some (Tile.scalar (m : Int))) :
    ExecInv (k8CtaRead t N BM m (s.pids 0))
      (k8PinnedCtaWrite out outScale N G BM m (s.pids 0))
      (_quant_kernel out outScale t N G BM).toAlgKernel.body s
      (fun s' =>
        ∀ r < BM, m ≤ s.pids 0 * BM + r → ∀ g < N / G,
          s'.mem outScale ((s.pids 0 * BM + r) * (N / G) + g) = MemCell.of .real (some 0)) := by
  rw [k8_pinned_body]
  unfold k8Body
  refine execInv_pure_bind (by simp [opReads]) (by simp) (fun vp hvp => ?_)
  have hfp8Inv : evalOp (.const invFP8Max)
      (s.setReg "pid" .nat [] vp) =
      some (Tile.scalar (some invFP8Max)) := by
    rw [evalOp_const]
  refine execInv_pure (by simp [opReads]) hfp8Inv ?_
  refine execInv_pure_bind (by simp [opReads]) (by simp) (fun vr hvr => ?_)
  refine execInv_pure_bind (by simp [opReads]) (by simp) (fun vc hvc => ?_)
  refine execInv_pure_bind (by simp [opReads, opReads_col, opReads_row])
    (by simp [evalOp, evalOp_col, evalOp_row]) (fun vi hvi => ?_)
  refine execInv_pure_bind (by simp [opReads, opReads_col, opReads_row])
    (by simp [evalOp, evalOp_col, evalOp_row]) (fun vo hvo => ?_)
  refine execInv_pure_bind (by simp [opReads, opReads_col, opReads_row])
    (by simp [evalOp, evalOp_col, evalOp_row]) (fun vs hvs => ?_)
  refine execInv_weaken (execInv_forRangeDyn_const "i" (N / G) 4 (by decide) (k8PinnedLoop N G BM)
    (k8PinnedExecInv out outScale t N G BM m (s.pids 0)) _
    (by
      simp at hvp; subst hvp
      simp at hvr hvc
      simp [evalOp, evalOp_col, evalOp_row, ← hvr, ← hvc] at hvi hvo hvs
      refine ⟨⟨by simp [hm],
        ⟨vr, by simp, fun r => by rw [← hvr]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩,
        ⟨vc, by simp, fun j => by rw [← hvc]; simp [tile_elementwise]⟩,
        ⟨vi, by simp, fun r j => by rw [← hvi]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩,
        ⟨vo, by simp, fun r j => by rw [← hvo]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩,
        ⟨vs, by simp, fun r u => by rw [← hvs]; simp [tile_elementwise, Broadcast.leftIndex, Broadcast.rightIndex]⟩⟩,
        by simp,
        fun _ _ _ g hg => by simp at hg⟩)
    (fun cur u hcur hI => k8_pinned_loop_exec out outScale t N G BM m (s.pids 0) hG hOS cur u hcur hI)) ?_
  rintro s' ⟨fcur, hfcur, _, _, hclob⟩
  rw [Nat.min_eq_right hfcur] at hclob
  exact hclob

/-- Private witness: pinned `_quant_kernel` completes and writes a `.real`
cell to the out-of-bounds exterior address `⟨.global rank, outScale, m * (N / G)⟩`. -/
private theorem quant_pinned_launch_writes_oob_zero (rank : Rank) (gridSize m : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (σ₀ : DistState)
    (hG : 0 < G) (hBM : 0 < BM) (hGN : G ≤ N) (hMod : m % BM ≠ 0) (hCover : m ≤ gridSize * BM)
    (hOutPlain : PlainRegion out) (hScPlain : PlainRegion outScale) (hTPlain : PlainRegion t)
    (_hOT : out ≠ t) (_hST : outScale ≠ t) (hOS : out ≠ outScale)
    (hInit : QuantInit rank gridSize m σ₀) :
    let l := quantPinnedLaunch out outScale t N G BM rank gridSize symm reach w
    ∃ sched final, Run l (l.initial σ₀) sched final ∧ Complete final ∧
      final.mem.cell ⟨.global rank, outScale, m * (N / G)⟩ = MemCell.of .real (some 0) := by
  let R : Nat → Set Addr := fun p =>
    {a | ∃ r < BM, p * BM + r < m ∧ ∃ c < N, a = ⟨.global rank, t, (p * BM + r) * N + c⟩}
  let W : Nat → Set Addr := fun p =>
    {a | (∃ r < BM, p * BM + r < m ∧ ∃ c < N, a = ⟨.global rank, out, (p * BM + r) * N + c⟩) ∨
         (∃ r < BM, ∃ g < N / G, a = ⟨.global rank, outScale, (p * BM + r) * (N / G) + g⟩)}
  -- `expected` only needs to pin the OOB cell `outScale[m * (N / G)]`; we pick `0` on OOB scale cells
  -- and let `pureGridLaunch_judgment` run with `W'` restricted to the exact OOB cell?
  -- Even simpler: pick `expected a` to match `stepStmts` by running `pureGridLaunch_judgment`
  -- on the single OOB witness cell using `k8_pinned_cta_exec` directly on `m / BM` and every other CTA!
  -- Actually, `W p` is pairwise disjoint across `p` and disjoint from `R q`, so we just define
  -- `expected` to pick each CTA's actual output on `W p` (and `MemCell.of .real (some 0)` on OOB scale cells)!
  let l := quantPinnedLaunch out outScale t N G BM rank gridSize symm reach w
  have hNG : 0 < N / G := Nat.div_pos hGN hG
  have hpLt : m / BM < gridSize := by
    have hmLt : m < gridSize * BM := by
      rcases Nat.eq_or_lt_of_le hCover with hEq | hLt
      · exfalso
        rw [hEq, Nat.mul_mod_left] at hMod
        exact hMod rfl
      · exact hLt
    exact (Nat.div_lt_iff_lt_mul hBM).mpr hmLt
  have hExec : ∀ p < gridSize, ∀ σ : DistState,
      DistState.SameLocal (gridAgent rank p) σ₀ σ →
      (Segment.ofStmts (gridAgent rank p) (_quant_kernel out outScale t N G BM).toAlgKernel.body).reads σ ⊆ R p ∧
      (Segment.ofStmts (gridAgent rank p) (_quant_kernel out outScale t N G BM).toAlgKernel.body).writes σ ⊆ W p ∧
      ∃ σ', (Segment.ofStmts (gridAgent rank p) (_quant_kernel out outScale t N G BM).toAlgKernel.body).run σ = some σ' ∧
        (p = m / BM → σ'.cell ⟨.global rank, outScale, m * (N / G)⟩ = MemCell.of .real (some 0)) := by
    intro p hp σ hlocal
    have hpid : (σ.view (gridAgent rank p)).pids 0 = p := rfl
    have hregsEq : (σ.view (gridAgent rank p)).regs = (σ₀.view (gridAgent rank p)).regs :=
      (congrArg BlockState.regs hlocal).symm
    have hm : (σ.view (gridAgent rank p)).regs .int [] "m" = some (Tile.scalar (m : Int)) := by
      rw [hregsEq]; exact hInit p hp
    have hex := k8_pinned_cta_exec out outScale t N G BM m (σ.view (gridAgent rank p)) hG hOS hm
    rw [hpid] at hex
    refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨q, hq, rfl⟩
      obtain ⟨hreg, r, hr, hrm, c, hc, hoff⟩ := hex.1 q hq
      refine ⟨r, hr, hrm, c, hc, ?_⟩
      rw [hreg, hoff, address_plain_gridAgent rank p hTPlain]
    · rintro x ⟨q, hq, rfl⟩
      rcases hex.2.1 q hq with ⟨hreg, r, hr, hrm, c, hc, hoff⟩ | ⟨hreg, r, hr, g, hg, hoff⟩
      · left; refine ⟨r, hr, hrm, c, hc, ?_⟩
        rw [hreg, hoff, address_plain_gridAgent rank p hOutPlain]
      · right; refine ⟨r, hr, g, hg, ?_⟩
        rw [hreg, hoff, address_plain_gridAgent rank p hScPlain]
    · obtain ⟨s', hs', hclob⟩ := hex.2.2
      refine ⟨σ.setView (gridAgent rank p) s', by rw [Segment.ofStmts_run_view, hs']; rfl, ?_⟩
      rintro rfl
      have hdecomp : (m / BM) * BM + m % BM = m := by
        rw [Nat.mul_comm]; exact Nat.div_add_mod m BM
      have hvis := ViewName.visible_address (gridAgent rank (m / BM)) outScale (m * (N / G))
      have haddr := address_plain_gridAgent rank (m / BM) hScPlain (m * (N / G))
      have hset := DistState.cell_setSubView_of_visible σ
        (a := gridAgent rank (m / BM)) (c := gridCta rank (m / BM)) rfl s' _ hvis
      rw [DistState.setView_eq_setSubView, ← haddr, hset, ViewName.name_address]
      have hc := hclob (m % BM) (Nat.mod_lt m hBM) (by omega) 0 hNG
      rw [hdecomp, Nat.add_zero] at hc
      exact hc
  -- Run CTAs `0, 1, …, gridSize - 1` sequentially to construct a complete run where
  -- `⟨.global rank, outScale, m * (N / G)⟩` is clobbered by CTA `m / BM` and untouched by later CTAs.
  have hStartSeg : ∀ p < gridSize,
      (l.program (gridAgent rank p)).segment () =
        Segment.ofStmts (gridAgent rank p) (_quant_kernel out outScale t N G BM).toAlgKernel.body := by
    intro p hp
    have hmem : (gridCta rank p).rank = rank ∧ ∃ q < gridSize, (gridCta rank p).pid = [q] :=
      ⟨rfl, p, hp, rfl⟩
    simp [l, quantPinnedLaunch, pureGridLaunch, gridAgent, hmem]
  have hBuild : ∀ k ≤ gridSize, ∃ sched, ∃ f : Config Unit,
      Run l (l.initial σ₀) sched f ∧
      f.pending = [] ∧
      f.trace = [] ∧
      (∀ a, f.pc a = if ∃ p < gridSize, k ≤ p ∧ a = gridAgent rank p then some (.ready ()) else none) ∧
      (∀ p < gridSize, k ≤ p → DistState.SameLocal (gridAgent rank p) σ₀ f.mem) ∧
      (m / BM < k → f.mem.cell ⟨.global rank, outScale, m * (N / G)⟩ = MemCell.of .real (some 0)) := by
    intro k
    induction k with
    | zero =>
      intro _
      refine ⟨[], l.initial σ₀, .nil _, rfl, rfl, ?_, fun _ _ _ => rfl, fun h => (Nat.not_lt_zero _ h).elim⟩
      intro a
      cases a with
      | rank _ | group _ _ | thread _ _ _ => simp [l, quantPinnedLaunch, pureGridLaunch, Launch.initial, gridAgent]
      | cta c =>
        simp only [l, quantPinnedLaunch, pureGridLaunch, Launch.initial, gridAgent, gridCta]
        by_cases hc : c.rank = rank ∧ ∃ p < gridSize, c.pid = [p]
        · obtain ⟨hr, p, hp, hpid⟩ := hc
          have h1 : ∃ q < gridSize, 0 ≤ q ∧ Agent.cta c = Agent.cta ⟨rank, [q]⟩ :=
            ⟨p, hp, Nat.zero_le _, by cases c; simp_all⟩
          rw [if_pos ⟨hr, p, hp, hpid⟩, if_pos h1]; rfl
        · have h1 : ¬ ∃ q < gridSize, 0 ≤ q ∧ Agent.cta c = Agent.cta ⟨rank, [q]⟩ := by
            rintro ⟨q, hq, _, heq⟩
            injection heq with hcEq
            exact hc ⟨by rw [hcEq], q, hq, by rw [hcEq]⟩
          rw [if_neg hc, if_neg h1]; rfl
    | succ k ih =>
      intro hk
      obtain ⟨sched, f, hrun, hpend, htr, hpc, hloc, hclob⟩ := ih (by omega)
      have hklt : k < gridSize := by omega
      have hready : f.pc (gridAgent rank k) = some (.ready ()) := by
        rw [hpc]; rw [if_pos ⟨k, hklt, le_refl _, rfl⟩]
      obtain ⟨hsubR, hsubW, σ', hrun', hclob'⟩ := hExec k hklt f.mem (hloc k hklt (le_refl _))
      have hAcc : ∀ x ∈ (Segment.ofStmts (gridAgent rank k)
            (_quant_kernel out outScale t N G BM).toAlgKernel.body).reads f.mem ∪
            (Segment.ofStmts (gridAgent rank k)
            (_quant_kernel out outScale t N G BM).toAlgKernel.body).writes f.mem,
          AccessibleAt symm (gridAgent rank k) x ∧ ¬ InFlight f.trace x := by
        intro x hx
        refine ⟨?_, by simp [htr, InFlight, Transfer.pending]⟩
        rcases hx with hx | hx
        · obtain ⟨_, _, _, _, _, rfl⟩ := hsubR hx; exact ⟨trivial, Or.inl rfl⟩
        · rcases hsubW hx with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩ <;>
            exact ⟨trivial, Or.inl rfl⟩
      let f2 : Config Unit :=
        { f with
          mem := σ'
          history := f.history ++ [.segment (gridAgent rank k)
            ((Segment.ofStmts (gridAgent rank k) (_quant_kernel out outScale t N G BM).toAlgKernel.body).reads f.mem)
            ((Segment.ofStmts (gridAgent rank k) (_quant_kernel out outScale t N G BM).toAlgKernel.body).writes f.mem)]
          pc := Function.update f.pc (gridAgent rank k)
            (((l.program (gridAgent rank k)).next () f.mem).cursor) }
      have hstep : step l f (.agent (gridAgent rank k)) f2 :=
        step.segment hready (hStartSeg k hklt).symm rfl hAcc hrun'
      have hrun2 : Run l (l.initial σ₀) (sched ++ [.agent (gridAgent rank k)]) f2 := by
        have hcat : ∀ {s1 s2 s3 cs1 cs2}, Run l s1 cs1 s2 → Run l s2 cs2 s3 → Run l s1 (cs1 ++ cs2) s3 := by
          intro s1 s2 s3 cs1 cs2 r1 r2
          induction r1 with
          | nil => exact r2
          | cons mv _ ih => exact .cons mv (ih r2)
        exact hcat hrun (.cons hstep (.nil _))
      have hFS := Segment.ofStmts_footprintSound (gridCta rank k)
        (_quant_kernel out outScale t N G BM).toAlgKernel.body
      refine ⟨sched ++ [.agent (gridAgent rank k)], f2, hrun2, hpend, ?_, ?_, ?_, ?_⟩
      · change (f.history ++ [_]).filterMap Occurrence.event? = []
        rw [List.filterMap_append, show f.history.filterMap Occurrence.event? = [] from htr]
        rfl
      · intro a
        dsimp only [f2]
        by_cases ha : a = gridAgent rank k
        · subst ha
          simp [l, quantPinnedLaunch, pureGridLaunch_next_finish, Next.cursor]
          intro x _ hx heq
          have := gridAgent_injective rank heq
          omega
        · rw [Function.update_of_ne ha, hpc a]
          have hiff : (∃ p < gridSize, k ≤ p ∧ a = gridAgent rank p) ↔
              (∃ p < gridSize, k + 1 ≤ p ∧ a = gridAgent rank p) := by
            constructor
            · rintro ⟨p, hp, hkp, rfl⟩
              exact ⟨p, hp, by
                have : p ≠ k := fun h => ha (by rw [h])
                omega, rfl⟩
            · rintro ⟨p, hp, hkp, rfl⟩
              exact ⟨p, hp, by omega, rfl⟩
          simp [hiff]
      · intro p hp hpk
        dsimp only [f2]
        have hne : p ≠ k := by omega
        have hSL1 := hloc p hp (by omega)
        have hSL2 := (hFS.confined f.mem σ' hrun').2 (gridAgent rank p)
          (gridAgent_not_within hne) (gridAgent_not_within (Ne.symm hne))
        exact sameLocal_trans hSL1 hSL2
      · intro hlt
        rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hlt) with hEq | hPrev
        · exact hclob' hEq.symm
        · have hnotWk : ⟨.global rank, outScale, m * (N / G)⟩ ∉
              (Segment.ofStmts (gridAgent rank k) (_quant_kernel out outScale t N G BM).toAlgKernel.body).writes f.mem := by
            intro hmW
            rcases hsubW hmW with ⟨_, _, _, _, _, heq⟩ | ⟨r, hr, g, hg, heq⟩
            · injection heq with _ hreg _; exact hOS hreg.symm
            · have hoff : m * (N / G) = (k * BM + r) * (N / G) + g := by injection heq
              have hrow : m = k * BM + r := by
                have hdiv := congrArg (· / (N / G)) hoff
                dsimp only at hdiv
                rw [Nat.mul_div_cancel m hNG, row_col_div hg] at hdiv
                exact hdiv
              have hkEq : m / BM = k := by
                rw [hrow, row_col_div hr]
              omega
          rw [hFS.frame f.mem σ' hrun' _ hnotWk]
          exact hclob hPrev
  obtain ⟨sched, final, hrun, hpend, _, hpc, _, hclob⟩ := hBuild gridSize (le_refl _)
  refine ⟨sched, final, hrun, ⟨fun a => ?_, fun o ho => by simp [hpend] at ho⟩, hclob hpLt⟩
  rw [hpc]
  have hnot : ¬ ∃ p < gridSize, gridSize ≤ p ∧ a = gridAgent rank p := by
    rintro ⟨p, hp, hge, _⟩; omega
  simp [hnot]

/-- **Original K8 negative control (distributed launch):** when `m % BM ≠ 0`
and `0 < G ≤ N`, for any `QuantInit` state whose out-of-bounds exterior cell
`⟨.global rank, outScale, m * (N / G)⟩` does not hold a `.real` channel value
(for instance, a sentinel cell of another channel), the distributed launch of
pinned `_quant_kernel` (without the row bound at `T04:357`) admits a complete
run that changes that exterior cell (`final.mem.cell oob ≠ σ₀.cell oob`),
violating frame preservation. No floating-point value is named. -/
theorem quant_pinned_launch_clobbers_oob (rank : Rank) (gridSize m : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (σ₀ : DistState)
    (hG : 0 < G) (hBM : 0 < BM) (hGN : G ≤ N) (hMod : m % BM ≠ 0) (hCover : m ≤ gridSize * BM)
    (hOutPlain : PlainRegion out) (hScPlain : PlainRegion outScale) (hTPlain : PlainRegion t)
    (hOT : out ≠ t) (hST : outScale ≠ t) (hOS : out ≠ outScale)
    (hInit : QuantInit rank gridSize m σ₀)
    (hExterior : (σ₀.cell ⟨.global rank, outScale, m * (N / G)⟩).readAs .real = none) :
    let l := quantPinnedLaunch out outScale t N G BM rank gridSize symm reach w
    ∃ sched final, Run l (l.initial σ₀) sched final ∧ Complete final ∧
      final.mem.cell ⟨.global rank, outScale, m * (N / G)⟩ ≠
        σ₀.cell ⟨.global rank, outScale, m * (N / G)⟩ := by
  obtain ⟨sched, final, hrun, hcomp, hclob⟩ :=
    quant_pinned_launch_writes_oob_zero out outScale t N G BM rank gridSize m
      symm reach w σ₀ hG hBM hGN hMod hCover hOutPlain hScPlain hTPlain hOT hST hOS hInit
  refine ⟨sched, final, hrun, hcomp, fun heq => ?_⟩
  have h1 := congrArg (fun c : MemCell => c.readAs .real) (hclob.symm.trans heq)
  simp [MemCell.readAs_of_same, hExterior] at h1

/-- On any `QuantInit` state whose exterior cell `out_scale[m * (N / G)]` does
not hold a `.real` channel value (with `m % BM ≠ 0` and `0 < G ≤ N`), the pinned
unrepaired K8 launch fails `ImplementsAll` against `QuantPost qE qS` for every
choice of `qE, qS`. -/
theorem quant_pinned_launch_state_not_implementsAll (rank : Rank) (gridSize m : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (σ₀ : DistState)
    (hG : 0 < G) (hBM : 0 < BM) (hGN : G ≤ N) (hMod : m % BM ≠ 0) (hCover : m ≤ gridSize * BM)
    (hOutPlain : PlainRegion out) (hScPlain : PlainRegion outScale) (hTPlain : PlainRegion t)
    (hOT : out ≠ t) (hST : outScale ≠ t) (hOS : out ≠ outScale)
    (hInit : QuantInit rank gridSize m σ₀)
    (hExterior : (σ₀.cell ⟨.global rank, outScale, m * (N / G)⟩).readAs .real = none) :
    let l := quantPinnedLaunch out outScale t N G BM rank gridSize symm reach w
    ∀ (qE : (Fin G → MemCell) → Fin G → MemCell) (qS : (Fin G → MemCell) → MemCell),
      ¬ ImplementsAll l σ₀ (QuantPost out outScale t N G qE qS m hG rank σ₀) := by
  intro l qE qS hImpl
  obtain ⟨sched, final, hrun, hcomp, hne⟩ :=
    quant_pinned_launch_clobbers_oob out outScale t N G BM rank gridSize m symm reach w σ₀
      hG hBM hGN hMod hCover hOutPlain hScPlain hTPlain hOT hST hOS hInit hExterior
  have hPost := hImpl.2 sched final hrun hcomp
  have hFrame := hPost.2.2 ⟨.global rank, outScale, m * (N / G)⟩
    (fun _ _ _ _ heq => by injection heq with _ hreg _; exact hOS hreg.symm)
    (fun r hr g hg heq => by
      have hoff : m * (N / G) = r * (N / G) + g := by injection heq
      have hNG : 0 < N / G := Nat.div_pos hGN hG
      have hlt : r * (N / G) + g < m * (N / G) := row_major_lt hr hg
      omega)
  exact hne hFrame

/-- **Original K8 negative control (refutation of the headline specification):**
whenever `m % BM ≠ 0` and `0 < G ≤ N`, there exist NO group functions `qE, qS`
for which the distributed launch of pinned `_quant_kernel` satisfies
`ImplementsAll` against `QuantPost` across all `QuantInit` states. -/
theorem quant_pinned_launch_not_implementsAll (rank : Rank) (gridSize m : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (hG : 0 < G) (hBM : 0 < BM) (hGN : G ≤ N) (hMod : m % BM ≠ 0) (hCover : m ≤ gridSize * BM)
    (hOutPlain : PlainRegion out) (hScPlain : PlainRegion outScale) (hTPlain : PlainRegion t)
    (hOT : out ≠ t) (hST : outScale ≠ t) (hOS : out ≠ outScale) :
    let l := quantPinnedLaunch out outScale t N G BM rank gridSize symm reach w
    ¬ ∃ (qE : (Fin G → MemCell) → Fin G → MemCell) (qS : (Fin G → MemCell) → MemCell),
      ∀ init, QuantInit rank gridSize m init →
        ImplementsAll l init (QuantPost out outScale t N G qE qS m hG rank init) := by
  intro l
  rintro ⟨qE, qS, hAll⟩
  let σ₀ : DistState :=
    { numRanks := rank + 1
      cell := fun _ => MemCell.of .nat 1
      context := fun _ =>
        { regs := fun d sh n =>
            match d, sh, n with
            | .int, [], "m" => some (Tile.scalar (m : Int))
            | _, _, _ => none
          undef := fun _ _ => 0
          numPids := fun _ => 0 } }
  have hInit : QuantInit rank gridSize m σ₀ := fun _ _ => rfl
  have hExt : (σ₀.cell ⟨.global rank, outScale, m * (N / G)⟩).readAs .real = none := rfl
  exact quant_pinned_launch_state_not_implementsAll out outScale t N G BM rank gridSize m
    symm reach w σ₀ hG hBM hGN hMod hCover hOutPlain hScPlain hTPlain hOT hST hOS
    hInit hExt qE qS (hAll σ₀ hInit)

end K8

/-! ## Trust & Axiom Audits -/

#axiomsClean pureGridLaunch_soundLaunch
#axiomsClean pureGridLaunch_started_matches_ofBody
#axiomsClean pureGridLaunch_judgment
#axiomsClean dequant_launch_sound
#axiomsClean dequant_launch_final_memory
#axiomsClean dequant_host_launch_final_memory
#axiomsClean quant_fixed_launch_sound
#axiomsClean quant_fixed_launch_final_memory
#axiomsClean quant_fixed_host_launch_final_memory
#axiomsClean quant_pinned_launch_clobbers_oob
#axiomsClean quant_pinned_launch_state_not_implementsAll
#axiomsClean quant_pinned_launch_not_implementsAll

#print_trust_assumptions pureGridLaunch_soundLaunch
#print_trust_assumptions dequant_launch_sound
#print_trust_assumptions dequant_launch_final_memory
#print_trust_assumptions dequant_host_launch_final_memory
#print_trust_assumptions quant_fixed_launch_sound
#print_trust_assumptions quant_fixed_launch_final_memory
#print_trust_assumptions quant_fixed_host_launch_final_memory
#print_trust_assumptions quant_pinned_launch_clobbers_oob
#print_trust_assumptions quant_pinned_launch_state_not_implementsAll
#print_trust_assumptions quant_pinned_launch_not_implementsAll

end VeriTile.Bench.T04.Proofs.QuantFinalMemory

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.QuantFinalMemory.quant_fixed_launch_final_memory ⊆
  [VeriTile.Bench.T04.Proofs.QuantFinalMemory.PlainRegion,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.QuantInit,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.QuantPost,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.quantFixedLaunch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch, VeriTile.Dist.Rank,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.MemCell, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.QuantFinalMemory.quant_fixed_host_launch_final_memory ⊆
  [VeriTile.Bench.T04.Proofs.QuantFinalMemory.PlainRegion,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.QuantInit,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.QuantPost,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.quantFixedLaunch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch, VeriTile.Dist.Rank,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.MemCell, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.QuantFinalMemory.quant_fixed_launch_sound ⊆
  [VeriTile.Bench.T04.Proofs.QuantFinalMemory.quantFixedLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Rank, VeriTile.Dist.ShmemReach, VeriTile.Dist.SoundLaunch,
   VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.QuantFinalMemory.dequant_launch_final_memory ⊆
  [VeriTile.Bench.T04.Proofs.QuantFinalMemory.DequantInit,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.DequantPost,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.PlainRegion,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.dequantLaunch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch, VeriTile.Dist.Rank,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.MemCell, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.QuantFinalMemory.dequant_host_launch_final_memory ⊆
  [VeriTile.Bench.T04.Proofs.QuantFinalMemory.DequantInit,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.DequantPost,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.PlainRegion,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.dequantLaunch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch, VeriTile.Dist.Rank,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.MemCell, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.T04.Proofs.QuantFinalMemory.dequant_launch_sound ⊆
  [VeriTile.Bench.T04.Proofs.QuantFinalMemory.dequantLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Rank, VeriTile.Dist.ShmemReach, VeriTile.Dist.SoundLaunch,
   VeriTile.Triton.RegionName]
