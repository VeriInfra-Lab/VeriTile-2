import VeriTile.Triton.Memory.Locality

/-! # Read locality on an arbitrary cell set (#2693)

`VeriTile.Triton.Memory.Locality` proves `exec_agreeOn`: a kernel whose
accesses stay inside the window `o < bounds r` gives agreeing results from
start states that agree inside that window. That window is a prefix of each
region, so it cannot express a per-program read footprint.

This module repeats the same development with the window replaced by an
arbitrary cell predicate `W : RegionName → Nat → Prop`. The definitions and
proofs are copies of `Op.SafeAt`, `MemAccess.ActiveAddressSafe`,
`Stmt.TraceSafe` and the `Locality` walk, with every bound `o < bounds r`
replaced by `W r o`; the `∀`-state `MemorySafe` conjuncts of pointer and
block-pointer accesses, which the locality proofs never use, become `True`.
The main result is `exec_agreeIn`: if every load, store and atomic access of
the actual run from `s₁` touches a cell in `W`, then from any `s₂` that agrees with
`s₁` on `W` (and on registers, program ids, grid sizes and the undefined
channel) both runs get stuck together or end in states that again agree on
`W`.

Nothing here is a signed statement; it adds new definitions and theorems only.
-/

namespace VeriTile.Triton

/-! ## Definitions (copied from `Bounds`/`Flatten`, bound `o < bounds r` replaced by `W r o`) -/

/-- Dynamic pointer addresses are safe for active lanes in state `s`. -/
def Op.PointerAddressesIn (W : RegionName → Nat → Prop) (ptr : Op .ptr shape)
    (s : BlockState) (active : TileIndex shape → Prop) : Prop :=
  True ∧
    ∀ ptrs, evalOp ptr s = some ptrs →
      ∀ i : TileIndex shape,
        active i → W (ptrs.data i).1 (ptrs.data i).2

/-- Active memory addresses produced by a memory address form are in W.

For checked block pointers, only lanes whose `BlockPtr.inBounds` predicate is
true need an address bound: checked OOB lanes are inactive at the memory layer
and are handled by padding/no-op semantics. -/
def memAccessActiveIn {dtype : TileDType} (W : RegionName → Nat → Prop)
    (mem : MemAccess dtype shape) (s : BlockState)
    (active : TileIndex shape → Prop) : Prop :=
  match mem with
  | .region region off =>
      ∀ offsets, evalOp off s = some offsets →
        ∀ i : TileIndex shape, active i → W (Region.cast region) (offsets.data i)
  | .ptr ptr =>
      Op.PointerAddressesIn W ptr s active
  | .blockPtr ptr boundaryCheck =>
      True ∧
        ∀ ptrs, evalOp ptr s = some ptrs →
          ∀ i : TileIndex shape,
            active i →
            let bp := ptrs.data i
            let idx := TileShape.indexToList shape i
            bp.inBounds idx boundaryCheck = true →
              W bp.region (bp.address idx)

/-- Namespace-facing wrapper for active-address membership in `W`. -/
abbrev MemAccess.ActiveIn {dtype : TileDType} (W : RegionName → Nat → Prop)
    (mem : MemAccess dtype shape) (s : BlockState)
    (active : TileIndex shape → Prop) : Prop :=
  memAccessActiveIn W mem s active

set_option maxHeartbeats 1600000 in
/-- Single-state analogue of `Op.MemorySafe`: every load's active lanes are
in W **in the given state** (subterms recurse at the same state, since
expression evaluation never changes it). -/
def Op.SafeIn (W : RegionName → Nat → Prop) (s : BlockState) : Op dtype shape → Prop
  | .const _ => True
  | .constFloat _ _ => True
  | .constNat _ => True
  | .constInt _ => True
  | .constBool _ => True
  | .negInf => True
  | .programId _ => True
  | .numPrograms _ => True
  | .ref _ _ _ => True
  | .arange _ => True
  | .philox4x32 _ _ _ seed c0 c1 c2 c3 =>
      seed.SafeIn W s ∧ c0.SafeIn W s ∧ c1.SafeIn W s ∧ c2.SafeIn W s ∧ c3.SafeIn W s
  | .uniform32 word => word.SafeIn W s
  | .rand _ seed offsets => seed.SafeIn W s ∧ offsets.SafeIn W s
  | .randTensor _ seed offsets => seed.SafeIn W s ∧ offsets.SafeIn W s
  | .broadcast e _ => e.SafeIn W s
  | .full _ e => e.SafeIn W s
  | .withPrecision _ _ e => e.SafeIn W s
  | .castFloat _ _ e => e.SafeIn W s
  | .castNatToInt e => e.SafeIn W s
  | .negFloat _ e => e.SafeIn W s
  | .absFloat _ e => e.SafeIn W s
  | .floatToInt _ _ _ e => e.SafeIn W s
  | .floatToNat _ _ _ e => e.SafeIn W s
  | .castIntToNat e => e.SafeIn W s
  | .castRealToInt8 e => e.SafeIn W s
  | .decodeFloat8E5 _ e => e.SafeIn W s
  | .add _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .sub _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .mul _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .div _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .divRN _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .floorDiv _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .mod _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .bitAnd _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .bitOr _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .bitXor _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .shiftLeft _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .shiftRight _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .exp a => a.SafeIn W s
  | .libdeviceExp a => a.SafeIn W s
  | .libdeviceLog a => a.SafeIn W s
  | .libdeviceExpm1 a => a.SafeIn W s
  | .libdeviceTanh a => a.SafeIn W s
  | .libdeviceLog1p a => a.SafeIn W s
  | .exp2 a => a.SafeIn W s
  | .log a => a.SafeIn W s
  | .log2 a => a.SafeIn W s
  | .sigmoid a => a.SafeIn W s
  | .sqrt a => a.SafeIn W s
  | .sqrtRN a => a.SafeIn W s
  | .rsqrt a => a.SafeIn W s
  | .libdeviceRsqrt a => a.SafeIn W s
  | .tanh a => a.SafeIn W s
  | .sin a => a.SafeIn W s
  | .cos a => a.SafeIn W s
  | .tan a => a.SafeIn W s
  | .atan a => a.SafeIn W s
  | .cosh a => a.SafeIn W s
  | .sinh a => a.SafeIn W s
  | .erf a => a.SafeIn W s
  | .minPosInf a => a.SafeIn W s
  | .lt _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .le _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .eq _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .gt _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .ge _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .ne _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .boolAnd _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .boolOr _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .boolNot a => a.SafeIn W s
  | .max2 _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .maximumFloat _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .minimumFloat _ _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .pow _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .libdevicePowi _ a b => a.SafeIn W s ∧ b.SafeIn W s
  | .where c a b => c.SafeIn W s ∧ a.SafeIn W s ∧ b.SafeIn W s
  | .ite c a b => c.SafeIn W s ∧ a.SafeIn W s ∧ b.SafeIn W s
  | .natRequire c a => c.SafeIn W s ∧ a.SafeIn W s
  | .intRequire c a => c.SafeIn W s ∧ a.SafeIn W s
  | .reduceMin _ _ a => a.SafeIn W s
  | .reduceMax _ _ a => a.SafeIn W s
  | .reduceMaxNat _ _ a => a.SafeIn W s
  | .reduceMaxInt _ _ a => a.SafeIn W s
  | .reduceSumInt _ _ a => a.SafeIn W s
  | .reduceSum _ _ a => a.SafeIn W s
  | .reduceSumBool _ _ a => a.SafeIn W s
  | .reduceSumTyped _ _ _ a => a.SafeIn W s
  | .reduceMaxTyped _ _ _ a => a.SafeIn W s
  | .scan _ _ _ a => a.SafeIn W s
  | .argMax _ a => a.SafeIn W s
  | .argMaxInt _ a => a.SafeIn W s
  | .argMaxTyped _ _ a _ => a.SafeIn W s
  | .indexedMaxValue _ _ a => a.SafeIn W s
  | .argMin _ a => a.SafeIn W s
  | .sort _ a => a.SafeIn W s
  | .dot a b _ => a.SafeIn W s ∧ b.SafeIn W s
  | .dotAcc _ _ _ a b acc _ => a.SafeIn W s ∧ b.SafeIn W s ∧ acc.SafeIn W s
  | .dotTyped _ _ _ a b _ => a.SafeIn W s ∧ b.SafeIn W s
  | .dotInt a b _ => a.SafeIn W s ∧ b.SafeIn W s
  | .transpose a => a.SafeIn W s
  | .reshape _ a => a.SafeIn W s
  | .remap _ _ a => a.SafeIn W s
  | .join a b => a.SafeIn W s ∧ b.SafeIn W s
  | .split _ a => a.SafeIn W s
  | .expandDim _ a => a.SafeIn W s
  | .ptrBase _ => True
  | .ptrAdd _ ptr off => ptr.SafeIn W s ∧ off.SafeIn W s
  | .ptrSub _ ptr off => ptr.SafeIn W s ∧ off.SafeIn W s
  | .makeBlockPtr _ _ _ _ _ _ => True
  | .makeBlockPtrDyn _ base _ _ _ _ => base.SafeIn W s
  | .makeBlockPtrDynOffsets _ base _ _ _ offsets =>
      base.SafeIn W s ∧ ∀ off ∈ offsets, off.SafeIn W s
  | .makeBlockPtrDynMetadata _ base _ _ strides offsets =>
      base.SafeIn W s ∧ (∀ stride ∈ strides,stride.SafeIn W s) ∧
        ∀ off ∈ offsets,off.SafeIn W s
  | .advanceBlockPtr ptr _ => ptr.SafeIn W s
  | .advanceBlockPtrDyn ptr deltas =>
      ptr.SafeIn W s ∧ ∀ delta ∈ deltas, delta.SafeIn W s
  | .load _ mem mask padding =>
      (match mem with
        | .region _ off => off.SafeIn W s
        | .ptr ptr => ptr.SafeIn W s
        | .blockPtr ptr _ => ptr.SafeIn W s) ∧
      (match mask with
        | .none => True
        | .mask m => m.SafeIn W s
        | .maskOther m other => m.SafeIn W s ∧ other.SafeIn W s) ∧
      mem.ActiveIn W s (mask.Active s)
  | .natToReal a => a.SafeIn W s
  | .intToReal a => a.SafeIn W s

/-- Address-form children are safe at `s`. -/
def MemAccess.SafeIn (W : RegionName → Nat → Prop) (s : BlockState) :
    {d : TileDType} → {sh : TileShape} → MemAccess d sh → Prop
  | _, _, .region _ off => off.SafeIn W s
  | _, _, .ptr p => p.SafeIn W s
  | _, _, .blockPtr p _ => p.SafeIn W s

/-- Mask children are safe at `s`. -/
def MaskOpt.SafeIn (W : RegionName → Nat → Prop) (s : BlockState) :
    {d : TileDType} → {sh : TileShape} → MaskOpt d sh → Prop
  | _, _, .none => True
  | _, _, .mask m => m.SafeIn W s
  | _, _, .maskOther m o => m.SafeIn W s ∧ o.SafeIn W s

mutual

/-- Per-execution safety: the statement's own accesses are in W in the
state it runs in, and every successor state reached by the actual execution
is recursively safe. A failing step has no successors to constrain. -/
def Stmt.TraceIn (W : RegionName → Nat → Prop) : Stmt → BlockState → Prop
  | .assign _ _ _ e, s => e.SafeIn W s
  | .store _ _ mem val mask, s =>
      mem.SafeIn W s ∧ val.SafeIn W s ∧ mask.SafeIn W s ∧
      mem.ActiveIn W s (mask.Active s)
  | .atomicAdd _ _ mem val mask, s =>
      mem.SafeIn W s ∧ val.SafeIn W s ∧ mask.SafeIn W s ∧
      mem.ActiveIn W s (mask.Active s)
  | .atomicRMW _ _ _ mem input extra mask _, s =>
      mem.SafeIn W s ∧ input.SafeIn W s ∧
      extra.elim True (·.SafeIn W s) ∧ mask.SafeIn W s ∧
      mem.ActiveIn W s (mask.Active s)
  | .forLoop idx n body, s => Stmt.forLoopTraceIn W idx 0 n body s
  | .forRange idx start stop step body, s =>
      Stmt.forRangeTraceIn W idx start stop step body s
  | .forRangeDyn idx start stop step body, s =>
      start.SafeIn W s ∧ stop.SafeIn W s ∧ step.SafeIn W s ∧
      (match evalOp start s, evalOp stop s, evalOp step s with
        | some a, some b, some c =>
            Stmt.forRangeTraceIn W idx (a.data PUnit.unit)
              (b.data PUnit.unit) (c.data PUnit.unit) body s
        | _, _, _ => True)
  | .forRangeInt idx start stop step body, s =>
      start.SafeIn W s ∧ stop.SafeIn W s ∧ step.SafeIn W s ∧
      (match evalOp start s, evalOp stop s, evalOp step s with
        | some a, some b, some c =>
            Stmt.forRangeIntTraceIn W idx (a.data PUnit.unit)
              (b.data PUnit.unit) (c.data PUnit.unit) body s
        | _, _, _ => True)
  | .ifThen c body, s =>
      c.SafeIn W s ∧
      (match evalOp c s with
        | some vc => if vc.data PUnit.unit then Stmt.TraceInList W body s
                     else True
        | none => True)
  | .ifThenElse c tb eb, s =>
      c.SafeIn W s ∧
      (match evalOp c s with
        | some vc => if vc.data PUnit.unit then Stmt.TraceInList W tb s
                     else Stmt.TraceInList W eb s
        | none => True)
  termination_by st _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

/-- Per-execution safety for a statement list. -/
def Stmt.TraceInList (W : RegionName → Nat → Prop) : List Stmt → BlockState → Prop
  | [], _ => True
  | st :: rest, s =>
      st.TraceIn W s ∧
      (match stepStmt st s with
        | some s' => Stmt.TraceInList W rest s'
        | none => True)
  termination_by l _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

/-- Per-execution safety through a `forLoop` unrolling. -/
def Stmt.forLoopTraceIn (W : RegionName → Nat → Prop) (idx : RegName)
    (start n : Nat) (body : List Stmt) (s : BlockState) : Prop :=
  if start < n then
    Stmt.TraceInList W body (s.setReg idx .nat [] (Tile.scalar start)) ∧
    (match stepStmts body (s.setReg idx .nat [] (Tile.scalar start)) with
      | some s' => Stmt.forLoopTraceIn W idx (start + 1) n body s'
      | none => True)
  else True
  termination_by (sizeOf body + 1, n - start)
  decreasing_by all_goals (simp_wf; omega)

/-- Per-execution safety through a `forRange` unrolling. -/
def Stmt.forRangeTraceIn (W : RegionName → Nat → Prop) (idx : RegName)
    (cur stop step : Nat) (body : List Stmt) (s : BlockState) : Prop :=
  if step = 0 then True
  else if cur < stop then
    Stmt.TraceInList W body (s.setReg idx .nat [] (Tile.scalar cur)) ∧
    (match stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | some s' =>
          Stmt.forRangeTraceIn W idx (cur + step) stop step body s'
      | none => True)
  else True
  termination_by (sizeOf body + 1, stop - cur)
  decreasing_by all_goals (simp_wf; omega)

def Stmt.forRangeIntTraceIn (W : RegionName → Nat → Prop) (idx : RegName)
    (cur stop : Int) (step : Nat) (body : List Stmt) (s : BlockState) : Prop :=
  if step = 0 then True
  else if cur < stop then
    Stmt.TraceInList W body (s.setReg idx .int [] (Tile.scalar cur)) ∧
    (match stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
      | some s' =>
          Stmt.forRangeIntTraceIn W idx (cur + step) stop step body s'
      | none => True)
  else True
  termination_by (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals (simp_wf; omega)

end


/-- Introduction form for `TraceInList` at a cons: prove the head safe and
the tail safe for whatever successor the step actually produces. -/
theorem Stmt.TraceInList.cons_intro {W : RegionName → Nat → Prop} {st : Stmt}
    {rest : List Stmt} {s : BlockState}
    (h1 : st.TraceIn W s)
    (h2 : ∀ s', stepStmt st s = some s' →
      Stmt.TraceInList W rest s') :
    Stmt.TraceInList W (st :: rest) s := by
  rw [Stmt.TraceInList]
  refine ⟨h1, ?_⟩
  cases h : stepStmt st s with
  | none => trivial
  | some s' => exact h2 s' h

/-- `TraceInList` of `[]` is trivial (registered for terminal steps). -/
theorem Stmt.TraceInList.nil_intro {W : RegionName → Nat → Prop}
    {s : BlockState} : Stmt.TraceInList W [] s := by
  rw [Stmt.TraceInList]
  trivial

/-- Kernel-level per-execution safety. -/
def Kernel.TraceIn (W : RegionName → Nat → Prop) (k : Kernel)
    (s : BlockState) : Prop :=
  Stmt.TraceInList W k.body s

/-! ## Locality (copied from `Locality`, window `bounds.Window` replaced by `W`) -/

/-- `mapM`-level congruence for dynamic block-pointer offset lists. -/
private theorem mapM_data_agreeIn {dtype : TileDType} (s₁ s₂ : BlockState) :
    ∀ (l : List (Op dtype [])),
      (∀ off ∈ l, evalOp off s₁ = evalOp off s₂) →
      l.mapM (fun off => do
          let v ← evalOp off s₁
          some (v.data PUnit.unit))
        = l.mapM (fun off => do
            let v ← evalOp off s₂
            some (v.data PUnit.unit))
  | [], _ => rfl
  | o :: rest, h => by
      simp only [List.mapM_cons]
      rw [h o (List.mem_cons_self ..)]
      cases evalOp o s₂ with
      | none => rfl
      | some v =>
          rw [mapM_data_agreeIn s₁ s₂ rest
            (fun off hoff => h off (List.mem_cons_of_mem _ hoff))]

set_option maxHeartbeats 3200000 in
/-- **Op-level locality**: on states agreeing inside the window of `W`
(and on every non-mem component), an op that is safe at the first state
evaluates identically at both. -/
theorem evalOp_agreeIn (W : RegionName → Nat → Prop) :
    ∀ {d : TileDType} {sh : TileShape} (e : Op d sh) (s₁ s₂ : BlockState),
      s₁.AgreeOn W s₂ → e.SafeIn W s₁ →
      evalOp e s₁ = evalOp e s₂
  | _, _, .const _, _, _, _, _ => by simp only [evalOp]
  | _, _, .constFloat _ _, _, _, _, _ => by simp only [evalOp]
  | _, _, .constNat _, _, _, _, _ => by simp only [evalOp]
  | _, _, .constInt _, _, _, _, _ => by simp only [evalOp]
  | _, _, .constBool _, _, _, _, _ => by simp only [evalOp]
  | _, _, .negInf, _, _, _, _ => by simp only [evalOp]
  | _, _, .arange _, _, _, _, _ => by simp only [evalOp]
  | _, _, .ptrBase _, _, _, _, _ => by simp only [evalOp]
  | _, _, .makeBlockPtr _ _ _ _ _ _, _, _, _, _ => by simp only [evalOp]
  | _, _, .programId ax, s₁, s₂, hag, _ => by
      simp only [evalOp, hag.pids]
  | _, _, .numPrograms ax, s₁, s₂, hag, _ => by
      simp only [evalOp, hag.numPids]
  | _, _, .ref d sh n, s₁, s₂, hag, _ => by
      simp only [evalOp, hag.regs]
  | _, _, .philox4x32 cfg plan field seed c0 c1 c2 c3, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp,
        evalOp_agreeIn W seed s₁ s₂ hag hms.1,
        evalOp_agreeIn W c0 s₁ s₂ hag hms.2.1,
        evalOp_agreeIn W c1 s₁ s₂ hag hms.2.2.1,
        evalOp_agreeIn W c2 s₁ s₂ hag hms.2.2.2.1,
        evalOp_agreeIn W c3 s₁ s₂ hag hms.2.2.2.2]
  | _, _, .uniform32 word, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W word s₁ s₂ hag hms]
  | _, _, .rand cfg seed offsets, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W seed s₁ s₂ hag hms.1,
        evalOp_agreeIn W offsets s₁ s₂ hag hms.2]
  | _, _, .randTensor cfg seed offsets, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W seed s₁ s₂ hag hms.1,
        evalOp_agreeIn W offsets s₁ s₂ hag hms.2]
  | _, _, .broadcast e sh, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W e s₁ s₂ hag hms]
  | _, _, .full sh e, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W e s₁ s₂ hag hms]
  | _, _, .withPrecision _ _ a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simpa only [evalOp] using evalOp_agreeIn W a s₁ s₂ hag hms
  | _, _, .castFloat src dst a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .negFloat dtype a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .absFloat dtype a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .floatToInt .., s₁, s₂, hag, hms => by simp only [evalOp]
  | _, _, .floatToNat .., s₁, s₂, hag, hms => by simp only [evalOp]
  | _, _, .castNatToInt a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .castIntToNat a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .castRealToInt8 a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .decodeFloat8E5 dst a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .add nd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .sub nd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .mul nd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .div nd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .floorDiv nd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .mod nd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .bitAnd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .bitOr bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .bitXor bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .shiftLeft bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .shiftRight bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .exp a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .libdeviceExp a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .libdeviceLog a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .libdeviceExpm1 a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .libdeviceTanh a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .libdeviceLog1p a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .exp2 a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .log a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .log2 a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .sigmoid a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .sqrt a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .sqrtRN a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .rsqrt a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .libdeviceRsqrt a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .tanh a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .sin a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .cos a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .tan a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .atan a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .cosh a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .sinh a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .erf a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .minPosInf a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .lt cd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .le cd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .eq cd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .gt cd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .ge cd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .ne cd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .boolAnd bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .boolOr bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .boolNot a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .max2 bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .maximumFloat dtype bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .minimumFloat dtype bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .pow bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .divRN bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .libdevicePowi bc a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .where c a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W c s₁ s₂ hag hms.1,
        evalOp_agreeIn W a s₁ s₂ hag hms.2.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2.2]
  | _, _, .ite c a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W c s₁ s₂ hag hms.1,
        evalOp_agreeIn W a s₁ s₂ hag hms.2.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2.2]
  | _, _, .natRequire c a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W c s₁ s₂ hag hms.1,
        evalOp_agreeIn W a s₁ s₂ hag hms.2]
  | _, _, .intRequire c a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W c s₁ s₂ hag hms.1,
        evalOp_agreeIn W a s₁ s₂ hag hms.2]
  | _, _, .reduceMin ax kd a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .reduceMax ax kd a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .reduceMaxNat ax kd a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .reduceMaxInt ax kd a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .reduceSumInt ax kd a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .reduceSum ax kd a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .reduceSumBool ax kd a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .reduceSumTyped _ ax kd a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .reduceMaxTyped _ ax kd a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .indexedMaxValue _ ax a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .scan op ax dir a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .argMax ax a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .argMaxInt ax a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .argMaxTyped dtype ax a _, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .argMin ax a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .sort ax a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .dot a b _, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .dotTyped _ _ _ a b _, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .dotAcc _ _ _ a b acc _, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2.1,
        evalOp_agreeIn W acc s₁ s₂ hag hms.2.2]
  | _, _, .dotInt a b _, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .transpose a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .reshape outSh a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .remap outSh f a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .join a b, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms.1,
        evalOp_agreeIn W b s₁ s₂ hag hms.2]
  | _, _, .split side a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .expandDim ax a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .ptrAdd bc p o, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W p s₁ s₂ hag hms.1,
        evalOp_agreeIn W o s₁ s₂ hag hms.2]
  | _, _, .ptrSub bc p o, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W p s₁ s₂ hag hms.1,
        evalOp_agreeIn W o s₁ s₂ hag hms.2]
  | _, _, .makeBlockPtrDyn r bo ps bs strides offs, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W bo s₁ s₂ hag hms]
  | _, _, .makeBlockPtrDynOffsets r bo ps bs strides offs, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      obtain ⟨hmb, hmoffs⟩ := hms
      have hmem : ∀ off ∈ offs, evalOp off s₁ = evalOp off s₂ :=
        fun off hoff => evalOp_agreeIn W off s₁ s₂ hag (hmoffs off hoff)
      simp only [evalOp, evalOp_agreeIn W bo s₁ s₂ hag hmb,
        mapM_data_agreeIn s₁ s₂ offs hmem]
  | _, _, .makeBlockPtrDynMetadata r bo ps bs strides offs, s₁,s₂,hag,hms => by
      simp only [Op.SafeIn] at hms
      obtain ⟨hmb,hmstrides,hmoffs⟩ := hms
      have hstrides : ∀ stride ∈ strides,evalOp stride s₁=evalOp stride s₂ :=
        fun stride member => evalOp_agreeIn W stride s₁ s₂ hag (hmstrides stride member)
      have hoffsets : ∀ off ∈ offs,evalOp off s₁=evalOp off s₂ :=
        fun off member => evalOp_agreeIn W off s₁ s₂ hag (hmoffs off member)
      simp only [evalOp,evalOp_agreeIn W bo s₁ s₂ hag hmb,
        mapM_data_agreeIn s₁ s₂ strides hstrides,mapM_data_agreeIn s₁ s₂ offs hoffsets]
  | _, _, .advanceBlockPtr p ds, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W p s₁ s₂ hag hms]
  | _, _, .advanceBlockPtrDyn p ds, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      obtain ⟨hmp, hmd⟩ := hms
      have hmem : ∀ d ∈ ds, evalOp d s₁ = evalOp d s₂ :=
        fun d hd => evalOp_agreeIn W d s₁ s₂ hag (hmd d hd)
      simp only [evalOp, evalOp_agreeIn W p s₁ s₂ hag hmp,
        mapM_data_agreeIn s₁ s₂ ds hmem]
  | _, _, .natToReal a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .intToReal a, s₁, s₂, hag, hms => by
      simp only [Op.SafeIn] at hms
      simp only [evalOp, evalOp_agreeIn W a s₁ s₂ hag hms]
  | _, _, .load d mem mask padding, s₁, s₂, hag, hms => by
      have hpv (dt : TileDType) (r : RegionName) (o : Nat) :
          s₁.paddingValue dt padding r o = s₂.paddingValue dt padding r o :=
        BlockState.paddingValue_congr s₁ s₂ dt padding r o hag.undef
      cases mem with
      | region r off =>
          cases mask with
          | none =>
              simp only [Op.SafeIn] at hms
              obtain ⟨hmsmem, -, haddr⟩ := hms
              simp only [MemAccess.ActiveIn,
                memAccessActiveIn] at haddr
              have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmsmem
              cases hoffs : evalOp off s₂ with
              | none => simp [evalOp, IHoff, hoffs]
              | some offs =>
                  simp only [evalOp, IHoff, hoffs]
                  refine congrArg some (Tile.ext fun i => ?_)
                  simp only [reduceIte]
                  exact BlockState.readMemValue_congr d
                    (hag.mem (haddr offs (IHoff.trans hoffs) i trivial))
          | mask m =>
              simp only [Op.SafeIn] at hms
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveIn,
                memAccessActiveIn] at haddr
              have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmsmem
              have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask
              cases hoffs : evalOp off s₂ with
              | none => simp [evalOp, IHoff, hoffs]
              | some offs =>
                  cases hm : evalOp m s₂ with
                  | none => simp [evalOp, IHoff, hoffs, IHm, hm]
                  | some ms =>
                      simp only [evalOp, IHoff, hoffs, IHm, hm]
                      refine congrArg some (Tile.ext fun i => ?_)
                      simp only [reduceIte]
                      by_cases hact : ms.data i = true
                      · simp only [hact, if_true]
                        exact BlockState.readMemValue_congr d
                          (hag.mem (haddr offs (IHoff.trans hoffs) i
                            ⟨ms, IHm.trans hm, hact⟩))
                      · simp only [Bool.not_eq_true] at hact
                        simp only [hact, Bool.false_eq_true, if_false]
                        cases d <;> simp [hag.undef]
          | maskOther m other =>
              simp only [Op.SafeIn] at hms
              obtain ⟨hmsmem, ⟨hmm, hmo⟩, haddr⟩ := hms
              simp only [MemAccess.ActiveIn,
                memAccessActiveIn] at haddr
              have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmsmem
              have IHm := evalOp_agreeIn W m s₁ s₂ hag hmm
              have IHo := evalOp_agreeIn W other s₁ s₂ hag hmo
              cases hoffs : evalOp off s₂ with
              | none => simp [evalOp, IHoff, hoffs]
              | some offs =>
                  cases hm : evalOp m s₂ with
                  | none => simp [evalOp, IHoff, hoffs, IHm, hm]
                  | some ms =>
                      cases ho : evalOp other s₂ with
                      | none =>
                          simp [evalOp, IHoff, hoffs, IHm, hm, IHo, ho]
                      | some os =>
                          simp [evalOp, IHoff, hoffs, IHm, hm, IHo, ho]
                          funext i
                          by_cases hact : ms.data i = true
                          · simp only [hact, if_true]
                            exact BlockState.readMemValue_congr d
                              (hag.mem (haddr offs (IHoff.trans hoffs) i
                                ⟨ms, IHm.trans hm, hact⟩))
                          · simp only [Bool.not_eq_true] at hact
                            simp only [hact, Bool.false_eq_true, if_false]
      | ptr p =>
          cases mask with
          | none =>
              simp only [Op.SafeIn] at hms
              obtain ⟨hmsmem, -, haddr⟩ := hms
              simp only [MemAccess.ActiveIn,
                memAccessActiveIn, Op.PointerAddressesIn] at haddr
              have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
              cases hps : evalOp p s₂ with
              | none => simp [evalOp, IHp, hps]
              | some ps =>
                  simp only [evalOp, IHp, hps]
                  refine congrArg some (Tile.ext fun i => ?_)
                  simp only [reduceIte]
                  exact BlockState.readMemValue_congr d
                    (hag.mem (haddr.2 ps (IHp.trans hps) i trivial))
          | mask m =>
              simp only [Op.SafeIn] at hms
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveIn,
                memAccessActiveIn, Op.PointerAddressesIn] at haddr
              have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
              have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask
              cases hps : evalOp p s₂ with
              | none => simp [evalOp, IHp, hps]
              | some ps =>
                  cases hm : evalOp m s₂ with
                  | none => simp [evalOp, IHp, hps, IHm, hm]
                  | some ms =>
                      simp only [evalOp, IHp, hps, IHm, hm]
                      refine congrArg some (Tile.ext fun i => ?_)
                      simp only [reduceIte]
                      by_cases hact : ms.data i = true
                      · simp only [hact, if_true]
                        exact BlockState.readMemValue_congr d
                          (hag.mem (haddr.2 ps (IHp.trans hps) i
                            ⟨ms, IHm.trans hm, hact⟩))
                      · simp only [Bool.not_eq_true] at hact
                        simp only [hact, Bool.false_eq_true, if_false]
                        cases d <;> simp [hag.undef]
          | maskOther m other =>
              simp only [Op.SafeIn] at hms
              obtain ⟨hmsmem, ⟨hmm, hmo⟩, haddr⟩ := hms
              simp only [MemAccess.ActiveIn,
                memAccessActiveIn, Op.PointerAddressesIn] at haddr
              have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
              have IHm := evalOp_agreeIn W m s₁ s₂ hag hmm
              have IHo := evalOp_agreeIn W other s₁ s₂ hag hmo
              cases hps : evalOp p s₂ with
              | none => simp [evalOp, IHp, hps]
              | some ps =>
                  cases hm : evalOp m s₂ with
                  | none => simp [evalOp, IHp, hps, IHm, hm]
                  | some ms =>
                      cases ho : evalOp other s₂ with
                      | none =>
                          simp [evalOp, IHp, hps, IHm, hm, IHo, ho]
                      | some os =>
                          simp [evalOp, IHp, hps, IHm, hm, IHo, ho]
                          funext i
                          by_cases hact : ms.data i = true
                          · simp only [hact, if_true]
                            exact BlockState.readMemValue_congr d
                              (hag.mem (haddr.2 ps (IHp.trans hps) i
                                ⟨ms, IHm.trans hm, hact⟩))
                          · simp only [Bool.not_eq_true] at hact
                            simp only [hact, Bool.false_eq_true, if_false]
      | blockPtr p bc =>
          cases mask with
          | none =>
              simp only [Op.SafeIn] at hms
              obtain ⟨hmsmem, -, haddr⟩ := hms
              simp only [MemAccess.ActiveIn,
                memAccessActiveIn] at haddr
              have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
              cases hps : evalOp p s₂ with
              | none => simp [evalOp, hpv, IHp, hps]
              | some ps =>
                  simp only [evalOp, hpv, IHp, hps]
                  refine congrArg some (Tile.ext fun i => ?_)
                  by_cases hib : (ps.data i).inBounds
                      (TileShape.indexToList _ i) bc = true
                  · simp only [hib, if_true]
                    exact BlockState.readMemValue_congr d
                      (hag.mem (haddr.2 ps (IHp.trans hps) i trivial hib))
                  · simp only [Bool.not_eq_true] at hib
                    simp only [hib, Bool.false_eq_true, if_false]
          | mask m =>
              simp only [Op.SafeIn] at hms
              obtain ⟨hmsmem, hmsmask, haddr⟩ := hms
              simp only [MemAccess.ActiveIn,
                memAccessActiveIn] at haddr
              have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
              have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask
              cases hps : evalOp p s₂ with
              | none => simp [evalOp, hpv, IHp, hps]
              | some ps =>
                  cases hm : evalOp m s₂ with
                  | none => simp [evalOp, hpv, IHp, hps, IHm, hm]
                  | some ms =>
                      simp only [evalOp, hpv, IHp, hps, IHm, hm]
                      refine congrArg some (Tile.ext fun i => ?_)
                      by_cases hact : ms.data i = true
                      · simp only [hact, if_true]
                        by_cases hib : (ps.data i).inBounds
                            (TileShape.indexToList _ i) bc = true
                        · simp only [hib, if_true]
                          exact BlockState.readMemValue_congr d
                            (hag.mem (haddr.2 ps (IHp.trans hps) i
                              ⟨ms, IHm.trans hm, hact⟩ hib))
                        · simp only [Bool.not_eq_true] at hib
                          simp only [hib, Bool.false_eq_true, if_false]
                      · simp only [Bool.not_eq_true] at hact
                        simp only [hact, Bool.false_eq_true, if_false]
                        cases d <;> simp [hag.undef]
          | maskOther m other =>
              simp only [Op.SafeIn] at hms
              obtain ⟨hmsmem, ⟨hmm, hmo⟩, haddr⟩ := hms
              simp only [MemAccess.ActiveIn,
                memAccessActiveIn] at haddr
              have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
              have IHm := evalOp_agreeIn W m s₁ s₂ hag hmm
              have IHo := evalOp_agreeIn W other s₁ s₂ hag hmo
              cases hps : evalOp p s₂ with
              | none => simp [evalOp, hpv, IHp, hps]
              | some ps =>
                  cases hm : evalOp m s₂ with
                  | none => simp [evalOp, hpv, IHp, hps, IHm, hm]
                  | some ms =>
                      cases ho : evalOp other s₂ with
                      | none =>
                          simp [evalOp, hpv, IHp, hps, IHm, hm, IHo, ho]
                      | some os =>
                          simp [evalOp, hpv, IHp, hps, IHm, hm, IHo, ho]
                          funext i
                          by_cases hact : ms.data i = true
                          · simp only [hact, if_true]
                            by_cases hib : (ps.data i).inBounds
                                (TileShape.indexToList _ i) bc = true
                            · simp only [hib, if_true]
                              exact BlockState.readMemValue_congr d
                                (hag.mem (haddr.2 ps (IHp.trans hps) i
                                  ⟨ms, IHm.trans hm, hact⟩ hib))
                            · simp only [Bool.not_eq_true] at hib
                              simp only [hib, Bool.false_eq_true, if_false]
                          · simp only [Bool.not_eq_true] at hact
                            simp only [hact, Bool.false_eq_true, if_false]

/-! ## The atomicRMW statement

Mirrors the `stepAtomicRMW` decomposition: `rmwExtras`/`rmwActive` are
plain expression evaluations (equal on agreeing states), the
`foldAtomicRMWIndices` fold reads and rewrites only active in-window cells,
and `rmwCommit` is a register write of the equal returned tile. -/

/-- Active-lane monotonicity of the address-safety contract. -/
theorem MemAccess.ActiveIn.mono {dtype : TileDType}
    {shape : TileShape} {W : RegionName → Nat → Prop} {mem : MemAccess dtype shape}
    {s : BlockState} {active active' : TileIndex shape → Prop}
    (hsub : ∀ i, active' i → active i)
    (h : mem.ActiveIn W s active) :
    mem.ActiveIn W s active' := by
  cases mem with
  | region r off =>
      exact fun offsets hoffs i hi => h offsets hoffs i (hsub i hi)
  | ptr p =>
      exact ⟨h.1, fun ptrs hps i hi => h.2 ptrs hps i (hsub i hi)⟩
  | blockPtr p bc =>
      exact ⟨h.1, fun ptrs hps i hi => h.2 ptrs hps i (hsub i hi)⟩


/-- The optional CAS replacement operand evaluates identically. -/
theorem rmwExtras_agreeIn (W : RegionName → Nat → Prop) {dtype : TileDType}
    {shape : TileShape} (extraInput : Option (Op dtype shape))
    (s₁ s₂ : BlockState) (hag : s₁.AgreeOn W s₂)
    (hms : extraInput.elim True (·.SafeIn W s₁)) :
    rmwExtras extraInput s₁ = rmwExtras extraInput s₂ := by
  cases extraInput with
  | none => rfl
  | some extra =>
      simp only [rmwExtras, evalOp_agreeIn W extra s₁ s₂ hag hms]

/-- The RMW activity map evaluates identically. -/
theorem rmwActive_agreeIn (W : RegionName → Nat → Prop) {dtype : TileDType}
    {shape : TileShape} (mask : MaskOpt dtype shape) (s₁ s₂ : BlockState)
    (hag : s₁.AgreeOn W s₂) (hms : mask.SafeIn W s₁) :
    rmwActive mask s₁ = rmwActive mask s₂ := by
  cases mask with
  | none => rfl
  | mask m =>
      simp only [MaskOpt.SafeIn] at hms
      simp only [rmwActive, evalOp_agreeIn W m s₁ s₂ hag hms]
  | maskOther m other =>
      simp only [MaskOpt.SafeIn] at hms
      simp only [rmwActive, evalOp_agreeIn W m s₁ s₂ hag hms.1]


/-- The RMW address-form dispatch from agreeing states. -/
theorem rmwDispatch_agreeIn (W : RegionName → Nat → Prop) (op : RMWOp)
    {dtype : TileDType} {shape : TileShape} (mem : MemAccess dtype shape)
    (inputs : Tile dtype shape)
    (extraFn : Option (TileIndex shape → TileCarrier dtype))
    (active : TileIndex shape → Bool) (s₁ s₂ : BlockState)
    (hag : s₁.AgreeOn W s₂) (hmem : mem.SafeIn W s₁)
    (haddr : mem.ActiveIn W s₁ (fun i => active i = true)) :
    OptionRel (fun p₁ p₂ : BlockState × Tile dtype shape =>
        p₁.1.AgreeOn W p₂.1 ∧ p₁.2 = p₂.2)
      (rmwDispatch op mem inputs extraFn active s₁)
      (rmwDispatch op mem inputs extraFn active s₂) := by
  cases mem with
  | region r off =>
      simp only [MemAccess.SafeIn] at hmem
      simp only [MemAccess.ActiveIn, memAccessActiveIn]
        at haddr
      have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmem
      simp only [rmwDispatch, IHoff]
      cases hoffs : evalOp off s₂ with
      | none => exact .none
      | some offs =>
          exact foldAtomicRMWIndices_agreeOn op _ _ _ _ _ _
            (TileShape.allIndices shape) s₁ s₂ _ hag
            (fun i _ hact => haddr offs (IHoff.trans hoffs) i hact)
  | ptr p =>
      simp only [MemAccess.SafeIn] at hmem
      simp only [MemAccess.ActiveIn, memAccessActiveIn,
        Op.PointerAddressesIn] at haddr
      have IHp := evalOp_agreeIn W p s₁ s₂ hag hmem
      simp only [rmwDispatch, IHp]
      cases hps : evalOp p s₂ with
      | none => exact .none
      | some ps =>
          exact foldAtomicRMWIndices_agreeOn op _ _ _ _ _ _
            (TileShape.allIndices shape) s₁ s₂ _ hag
            (fun i _ hact => haddr.2 ps (IHp.trans hps) i hact)
  | blockPtr p bc =>
      simp only [MemAccess.SafeIn] at hmem
      simp only [MemAccess.ActiveIn, memAccessActiveIn]
        at haddr
      have IHp := evalOp_agreeIn W p s₁ s₂ hag hmem
      simp only [rmwDispatch, IHp]
      cases hps : evalOp p s₂ with
      | none => exact .none
      | some ps =>
          refine foldAtomicRMWIndices_agreeOn op _ _ _ _ _ _
            (TileShape.allIndices shape) s₁ s₂ _ hag
            (fun i _ hact => ?_)
          simp only [Bool.and_eq_true] at hact
          exact haddr.2 ps (IHp.trans hps) i hact.1 hact.2

/-- The raw atomicRMW step from agreeing states. -/
theorem stepAtomicRMWRaw_agreeIn (W : RegionName → Nat → Prop) (op : RMWOp)
    {dtype : TileDType} {shape : TileShape} (mem : MemAccess dtype shape)
    (input : Op dtype shape) (extraInput : Option (Op dtype shape))
    (mask : MaskOpt dtype shape) (dest : Option RegName)
    (s₁ s₂ : BlockState) (hag : s₁.AgreeOn W s₂)
    (hmem : mem.SafeIn W s₁) (hin : input.SafeIn W s₁)
    (hextra : extraInput.elim True (·.SafeIn W s₁))
    (hmask : mask.SafeIn W s₁)
    (haddr : mem.ActiveIn W s₁ (mask.Active s₁)) :
    OptionRel (BlockState.AgreeOn W)
      (stepAtomicRMWRaw op dtype shape mem input extraInput mask dest s₁)
      (stepAtomicRMWRaw op dtype shape mem input extraInput mask dest s₂) := by
  have IHin := evalOp_agreeIn W input s₁ s₂ hag hin
  have hex := rmwExtras_agreeIn W extraInput s₁ s₂ hag hextra
  have hac := rmwActive_agreeIn W mask s₁ s₂ hag hmask
  simp only [stepAtomicRMWRaw, IHin, hex, hac]
  cases hinv : evalOp input s₂ with
  | none => exact .none
  | some inputs =>
      cases hexv : rmwExtras extraInput s₂ with
      | none => exact .none
      | some extraFn =>
          cases hacv : rmwActive mask s₂ with
          | none => exact .none
          | some active =>
              have hdisp := rmwDispatch_agreeIn W op mem inputs extraFn
                active s₁ s₂ hag hmem
                (haddr.mono fun i hi =>
                  rmwActive_active (hac.trans hacv) hi)
              show OptionRel (BlockState.AgreeOn W)
                ((rmwDispatch op mem inputs extraFn active s₁).bind
                  fun p => rmwCommit dest p.1 p.2)
                ((rmwDispatch op mem inputs extraFn active s₂).bind
                  fun p => rmwCommit dest p.1 p.2)
              cases h1 : rmwDispatch op mem inputs extraFn active s₁ with
              | none =>
                  cases h2 : rmwDispatch op mem inputs extraFn active s₂ with
                  | none => exact .none
                  | some p2 => rw [h1, h2] at hdisp; cases hdisp
              | some p1 =>
                  obtain ⟨s₁', returns₁⟩ := p1
                  cases h2 : rmwDispatch op mem inputs extraFn active s₂ with
                  | none => rw [h1, h2] at hdisp; cases hdisp
                  | some p2 =>
                      obtain ⟨s₂', returns₂⟩ := p2
                      rw [h1, h2] at hdisp
                      cases hdisp with
                      | some hrel =>
                          obtain ⟨hag', hret⟩ := hrel
                          replace hret : returns₁ = returns₂ := hret
                          subst hret
                          cases dest with
                          | none => exact .some hag'
                          | some name =>
                              exact .some (hag'.setReg name dtype shape
                                returns₁)

/-- The atomicRMW statement step from agreeing states (the raw step plus
the `pids` restore, which both sides perform with the equal original
maps). -/
theorem stepAtomicRMW_agreeIn (W : RegionName → Nat → Prop) (op : RMWOp)
    {dtype : TileDType} {shape : TileShape} (mem : MemAccess dtype shape)
    (input : Op dtype shape) (extraInput : Option (Op dtype shape))
    (mask : MaskOpt dtype shape) (dest : Option RegName)
    (s₁ s₂ : BlockState) (hag : s₁.AgreeOn W s₂)
    (hmem : mem.SafeIn W s₁) (hin : input.SafeIn W s₁)
    (hextra : extraInput.elim True (·.SafeIn W s₁))
    (hmask : mask.SafeIn W s₁)
    (haddr : mem.ActiveIn W s₁ (mask.Active s₁)) :
    OptionRel (BlockState.AgreeOn W)
      (stepAtomicRMW op dtype shape mem input extraInput mask dest s₁)
      (stepAtomicRMW op dtype shape mem input extraInput mask dest s₂) := by
  have hraw := stepAtomicRMWRaw_agreeIn W op mem input extraInput mask
    dest s₁ s₂ hag hmem hin hextra hmask haddr
  unfold stepAtomicRMW
  cases h1 : stepAtomicRMWRaw op dtype shape mem input extraInput mask
      dest s₁ with
  | none =>
      cases h2 : stepAtomicRMWRaw op dtype shape mem input extraInput mask
          dest s₂ with
      | none => exact .none
      | some t2 => rw [h1, h2] at hraw; cases hraw
  | some t1 =>
      cases h2 : stepAtomicRMWRaw op dtype shape mem input extraInput mask
          dest s₂ with
      | none => rw [h1, h2] at hraw; cases hraw
      | some t2 =>
          rw [h1, h2] at hraw
          cases hraw with
          | some hrel =>
              exact .some (hrel.withPids hag.pids)


/-! ## The statement walk -/

set_option maxHeartbeats 1600000 in
mutual

/-- **Statement-level locality**: a statement that is trace-safe from `s₁`
steps from agreeing states to agreeing states (or gets stuck in both). -/
theorem stepStmt_agreeIn (W : RegionName → Nat → Prop) :
    ∀ (st : Stmt) (s₁ s₂ : BlockState),
      st.TraceIn W s₁ → s₁.AgreeOn W s₂ →
      OptionRel (BlockState.AgreeOn W)
        (stepStmt st s₁) (stepStmt st s₂)
  | .assign d sh n e, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      have IH := evalOp_agreeIn W e s₁ s₂ hag hms
      simp only [stepStmt, IH]
      cases hv : evalOp e s₂ with
      | none => exact .none
      | some v => exact .some (hag.setReg n d sh v)
  | .store d sh mem val mask, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHoff]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hoffs : evalOp off s₂ with
            | none => exact .none
            | some offs =>
                exact .some (foldl_writeMemTyped_agreeOn d
                  (fun _ => Region.cast r) (fun i => offs.data i)
                  (fun i => values.data i) (fun _ => true)
                  W (TileShape.allIndices sh) s₁ s₂ hag)
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hps : evalOp p s₂ with
            | none => exact .none
            | some ps =>
                exact .some (foldl_writeMemTyped_agreeOn d
                  (fun i => (ps.data i).1) (fun i => (ps.data i).2)
                  (fun i => values.data i) (fun _ => true)
                  W (TileShape.allIndices sh) s₁ s₂ hag)
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hps : evalOp p s₂ with
            | none => exact .none
            | some ps =>
                exact .some (foldl_writeMemTyped_agreeOn d
                  (fun i => (ps.data i).region) (fun i => (ps.data i).address (TileShape.indexToList sh i))
                  (fun i => values.data i) (fun i => true && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                  W (TileShape.allIndices sh) s₁ s₂ hag)
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask
        have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHoff]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hoffs : evalOp off s₂ with
                | none => exact .none
                | some offs =>
                    exact .some (foldl_writeMemTyped_agreeOn d
                      (fun _ => Region.cast r) (fun i => offs.data i)
                      (fun i => values.data i) (fun i => ms.data i)
                      W (TileShape.allIndices sh) s₁ s₂ hag)
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hps : evalOp p s₂ with
                | none => exact .none
                | some ps =>
                    exact .some (foldl_writeMemTyped_agreeOn d
                      (fun i => (ps.data i).1) (fun i => (ps.data i).2)
                      (fun i => values.data i) (fun i => ms.data i)
                      W (TileShape.allIndices sh) s₁ s₂ hag)
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hps : evalOp p s₂ with
                | none => exact .none
                | some ps =>
                    exact .some (foldl_writeMemTyped_agreeOn d
                      (fun i => (ps.data i).region) (fun i => (ps.data i).address (TileShape.indexToList sh i))
                      (fun i => values.data i) (fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                      W (TileShape.allIndices sh) s₁ s₂ hag)
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask.1
        have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHoff]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hoffs : evalOp off s₂ with
                | none => exact .none
                | some offs =>
                    exact .some (foldl_writeMemTyped_agreeOn d
                      (fun _ => Region.cast r) (fun i => offs.data i)
                      (fun i => values.data i) (fun i => ms.data i)
                      W (TileShape.allIndices sh) s₁ s₂ hag)
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask.1
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hps : evalOp p s₂ with
                | none => exact .none
                | some ps =>
                    exact .some (foldl_writeMemTyped_agreeOn d
                      (fun i => (ps.data i).1) (fun i => (ps.data i).2)
                      (fun i => values.data i) (fun i => ms.data i)
                      W (TileShape.allIndices sh) s₁ s₂ hag)
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask.1
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hps : evalOp p s₂ with
                | none => exact .none
                | some ps =>
                    exact .some (foldl_writeMemTyped_agreeOn d
                      (fun i => (ps.data i).region) (fun i => (ps.data i).address (TileShape.indexToList sh i))
                      (fun i => values.data i) (fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                      W (TileShape.allIndices sh) s₁ s₂ hag)
  | .atomicAdd hnum sh mem val mask, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      rcases mask with _ | m | ⟨m, o⟩ <;> rcases mem with ⟨r, off⟩ | p | ⟨p, bc⟩
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MemAccess.ActiveIn,
          memAccessActiveIn] at haddr
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHoff]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hoffs : evalOp off s₂ with
            | none => exact .none
            | some offs =>
                refine .some (foldl_atomicAdd_agreeOn hnum
                  (fun _ => Region.cast r) (fun i => offs.data i)
                  (fun i => values.data i) (fun _ => true)
                  W (TileShape.allIndices sh) s₁ s₂ hag
                  (fun i _ hact => haddr offs (IHoff.trans hoffs) i trivial))
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MemAccess.ActiveIn,
          memAccessActiveIn, Op.PointerAddressesIn] at haddr
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hps : evalOp p s₂ with
            | none => exact .none
            | some ps =>
                refine .some (foldl_atomicAdd_agreeOn hnum
                  (fun i => (ps.data i).1) (fun i => (ps.data i).2)
                  (fun i => values.data i) (fun _ => true)
                  W (TileShape.allIndices sh) s₁ s₂ hag
                  (fun i _ hact => haddr.2 ps (IHp.trans hps) i trivial))
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MemAccess.ActiveIn,
          memAccessActiveIn] at haddr
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hps : evalOp p s₂ with
            | none => exact .none
            | some ps =>
                refine .some (foldl_atomicAdd_agreeOn hnum
                  (fun i => (ps.data i).region) (fun i => (ps.data i).address (TileShape.indexToList sh i))
                  (fun i => values.data i) (fun i => true && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                  W (TileShape.allIndices sh) s₁ s₂ hag
                  (fun i _ hact => by
                    simp only [Bool.and_eq_true] at hact
                    exact haddr.2 ps (IHp.trans hps) i trivial hact.2))
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        simp only [MemAccess.ActiveIn,
          memAccessActiveIn] at haddr
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask
        have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHoff]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hoffs : evalOp off s₂ with
                | none => exact .none
                | some offs =>
                    refine .some (foldl_atomicAdd_agreeOn hnum
                      (fun _ => Region.cast r) (fun i => offs.data i)
                      (fun i => values.data i) (fun i => ms.data i)
                      W (TileShape.allIndices sh) s₁ s₂ hag
                      (fun i _ hact => haddr offs (IHoff.trans hoffs) i ⟨ms, IHm.trans hm, hact⟩))
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        simp only [MemAccess.ActiveIn,
          memAccessActiveIn, Op.PointerAddressesIn] at haddr
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hps : evalOp p s₂ with
                | none => exact .none
                | some ps =>
                    refine .some (foldl_atomicAdd_agreeOn hnum
                      (fun i => (ps.data i).1) (fun i => (ps.data i).2)
                      (fun i => values.data i) (fun i => ms.data i)
                      W (TileShape.allIndices sh) s₁ s₂ hag
                      (fun i _ hact => haddr.2 ps (IHp.trans hps) i ⟨ms, IHm.trans hm, hact⟩))
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        simp only [MemAccess.ActiveIn,
          memAccessActiveIn] at haddr
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hps : evalOp p s₂ with
                | none => exact .none
                | some ps =>
                    refine .some (foldl_atomicAdd_agreeOn hnum
                      (fun i => (ps.data i).region) (fun i => (ps.data i).address (TileShape.indexToList sh i))
                      (fun i => values.data i) (fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                      W (TileShape.allIndices sh) s₁ s₂ hag
                      (fun i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        exact haddr.2 ps (IHp.trans hps) i ⟨ms, IHm.trans hm, hact.1⟩ hact.2))
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        simp only [MemAccess.ActiveIn,
          memAccessActiveIn] at haddr
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask.1
        have IHoff := evalOp_agreeIn W off s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHoff]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hoffs : evalOp off s₂ with
                | none => exact .none
                | some offs =>
                    refine .some (foldl_atomicAdd_agreeOn hnum
                      (fun _ => Region.cast r) (fun i => offs.data i)
                      (fun i => values.data i) (fun i => ms.data i)
                      W (TileShape.allIndices sh) s₁ s₂ hag
                      (fun i _ hact => haddr offs (IHoff.trans hoffs) i ⟨ms, IHm.trans hm, hact⟩))
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        simp only [MemAccess.ActiveIn,
          memAccessActiveIn, Op.PointerAddressesIn] at haddr
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask.1
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hps : evalOp p s₂ with
                | none => exact .none
                | some ps =>
                    refine .some (foldl_atomicAdd_agreeOn hnum
                      (fun i => (ps.data i).1) (fun i => (ps.data i).2)
                      (fun i => values.data i) (fun i => ms.data i)
                      W (TileShape.allIndices sh) s₁ s₂ hag
                      (fun i _ hact => haddr.2 ps (IHp.trans hps) i ⟨ms, IHm.trans hm, hact⟩))
      · obtain ⟨hmsmem, hmsval, hmsmask, haddr⟩ := hms
        simp only [MemAccess.SafeIn] at hmsmem
        simp only [MaskOpt.SafeIn] at hmsmask
        simp only [MemAccess.ActiveIn,
          memAccessActiveIn] at haddr
        have IHval := evalOp_agreeIn W val s₁ s₂ hag hmsval
        have IHm := evalOp_agreeIn W m s₁ s₂ hag hmsmask.1
        have IHp := evalOp_agreeIn W p s₁ s₂ hag hmsmem
        simp only [stepStmt, IHval, IHm, IHp]
        cases hv : evalOp val s₂ with
        | none => exact .none
        | some values =>
            cases hm : evalOp m s₂ with
            | none => exact .none
            | some ms =>
                cases hps : evalOp p s₂ with
                | none => exact .none
                | some ps =>
                    refine .some (foldl_atomicAdd_agreeOn hnum
                      (fun i => (ps.data i).region) (fun i => (ps.data i).address (TileShape.indexToList sh i))
                      (fun i => values.data i) (fun i => ms.data i && (ps.data i).inBounds (TileShape.indexToList sh i) bc)
                      W (TileShape.allIndices sh) s₁ s₂ hag
                      (fun i _ hact => by
                        simp only [Bool.and_eq_true] at hact
                        exact haddr.2 ps (IHp.trans hps) i ⟨ms, IHm.trans hm, hact.1⟩ hact.2))
  | .atomicRMW op d sh mem input extra mask dest, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      obtain ⟨hmem, hin, hextra, hmask, haddr⟩ := hms
      simp only [stepStmt]
      exact stepAtomicRMW_agreeIn W op mem input extra mask dest s₁ s₂
        hag hmem hin hextra hmask haddr
  | .forLoop idx n body, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      simp only [stepForLoopAux.forLoop_unfold]
      exact stepForLoopAux_agreeIn W idx 0 n body s₁ s₂ hms hag
  | .forRange idx start stop step body, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      simp only [stepForRangeAux.forRange_unfold]
      exact stepForRangeAux_agreeIn W idx start stop step body s₁ s₂
        hms hag
  | .forRangeDyn idx start stop step body, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      obtain ⟨hmstart, hmstop, hmstep, hnext⟩ := hms
      have IHstart := evalOp_agreeIn W start s₁ s₂ hag hmstart
      have IHstop := evalOp_agreeIn W stop s₁ s₂ hag hmstop
      have IHstep := evalOp_agreeIn W step s₁ s₂ hag hmstep
      simp only [stepForRangeAux.forRangeDyn_unfold, IHstart, IHstop, IHstep]
      cases hstart : evalOp start s₂ with
      | none => exact .none
      | some a =>
          cases hstop : evalOp stop s₂ with
          | none => exact .none
          | some b =>
              cases hstep : evalOp step s₂ with
              | none => exact .none
              | some c =>
                  rw [IHstart.trans hstart, IHstop.trans hstop,
                    IHstep.trans hstep] at hnext
                  replace hnext : Stmt.forRangeTraceIn W idx
                      (a.data PUnit.unit) (b.data PUnit.unit)
                      (c.data PUnit.unit) body s₁ := hnext
                  exact stepForRangeAux_agreeIn W idx _ _ _ body s₁ s₂
                    hnext hag
  | .forRangeInt idx start stop step body, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      obtain ⟨hmstart, hmstop, hmstep, hnext⟩ := hms
      have IHstart := evalOp_agreeIn W start s₁ s₂ hag hmstart
      have IHstop := evalOp_agreeIn W stop s₁ s₂ hag hmstop
      have IHstep := evalOp_agreeIn W step s₁ s₂ hag hmstep
      simp only [stepForRangeIntAux.forRangeInt_unfold, IHstart, IHstop, IHstep]
      cases hstart : evalOp start s₂ with
      | none => exact .none
      | some a =>
          cases hstop : evalOp stop s₂ with
          | none => exact .none
          | some b =>
              cases hstep : evalOp step s₂ with
              | none => exact .none
              | some c =>
                  rw [IHstart.trans hstart, IHstop.trans hstop,
                    IHstep.trans hstep] at hnext
                  replace hnext : Stmt.forRangeIntTraceIn W idx
                      (a.data PUnit.unit) (b.data PUnit.unit)
                      (c.data PUnit.unit) body s₁ := hnext
                  exact stepForRangeIntAux_agreeIn W idx _ _ _ body s₁ s₂
                    hnext hag
  | .ifThen c body, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      have IHc := evalOp_agreeIn W c s₁ s₂ hag hms.1
      have hbody := hms.2
      simp only [stepStmt, IHc]
      cases hc : evalOp c s₂ with
      | none => exact .none
      | some vc =>
          rw [IHc.trans hc] at hbody
          replace hbody : (if vc.data PUnit.unit = true
              then Stmt.TraceInList W body s₁ else True) := hbody
          show OptionRel (BlockState.AgreeOn W)
            (if vc.data PUnit.unit = true then stepStmts body s₁ else some s₁)
            (if vc.data PUnit.unit = true then stepStmts body s₂ else some s₂)
          by_cases hb : vc.data PUnit.unit = true
          · rw [if_pos hb, if_pos hb]
            rw [if_pos hb] at hbody
            exact stepStmts_agreeIn W body s₁ s₂ hbody hag
          · rw [if_neg hb, if_neg hb]
            exact .some hag
  | .ifThenElse c tb eb, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceIn] at hms
      have IHc := evalOp_agreeIn W c s₁ s₂ hag hms.1
      have hbody := hms.2
      simp only [stepStmt, IHc]
      cases hc : evalOp c s₂ with
      | none => exact .none
      | some vc =>
          rw [IHc.trans hc] at hbody
          replace hbody : (if vc.data PUnit.unit = true
              then Stmt.TraceInList W tb s₁
              else Stmt.TraceInList W eb s₁) := hbody
          show OptionRel (BlockState.AgreeOn W)
            (if vc.data PUnit.unit = true then stepStmts tb s₁
              else stepStmts eb s₁)
            (if vc.data PUnit.unit = true then stepStmts tb s₂
              else stepStmts eb s₂)
          by_cases hb : vc.data PUnit.unit = true
          · rw [if_pos hb, if_pos hb]
            rw [if_pos hb] at hbody
            exact stepStmts_agreeIn W tb s₁ s₂ hbody hag
          · rw [if_neg hb, if_neg hb]
            rw [if_neg hb] at hbody
            exact stepStmts_agreeIn W eb s₁ s₂ hbody hag
  termination_by st _ _ _ _ => (sizeOf st, 0)
  decreasing_by
    all_goals simp_wf
    all_goals (try omega)
    all_goals (have : 0 < sizeOf idx := by cases idx; simp)
    all_goals omega

/-- List version of the statement walk. -/
theorem stepStmts_agreeIn (W : RegionName → Nat → Prop) :
    ∀ (l : List Stmt) (s₁ s₂ : BlockState),
      Stmt.TraceInList W l s₁ → s₁.AgreeOn W s₂ →
      OptionRel (BlockState.AgreeOn W)
        (stepStmts l s₁) (stepStmts l s₂)
  | [], s₁, s₂, _, hag => by
      simp only [stepStmts.nil]
      exact .some hag
  | st :: rest, s₁, s₂, hms, hag => by
      simp only [Stmt.TraceInList] at hms
      have hstep := stepStmt_agreeIn W st s₁ s₂ hms.1 hag
      have hrest := hms.2
      cases h1 : stepStmt st s₁ with
      | none =>
          cases h2 : stepStmt st s₂ with
          | none =>
              rw [stepStmts.cons_none h1, stepStmts.cons_none h2]
              exact .none
          | some t2 => rw [h1, h2] at hstep; cases hstep
      | some t1 =>
          cases h2 : stepStmt st s₂ with
          | none => rw [h1, h2] at hstep; cases hstep
          | some t2 =>
              rw [h1, h2] at hstep
              cases hstep with
              | some hrel =>
                  rw [stepStmts.cons_some h1, stepStmts.cons_some h2]
                  rw [h1] at hrest
                  replace hrest : Stmt.TraceInList W rest t1 := hrest
                  exact stepStmts_agreeIn W rest t1 t2 hrest hrel
  termination_by l _ _ _ _ => (sizeOf l, 0)
  decreasing_by all_goals (simp_wf; omega)

/-- `forLoop` auxiliary walk. -/
theorem stepForLoopAux_agreeIn (W : RegionName → Nat → Prop) :
    ∀ (idx : RegName) (start n : Nat) (body : List Stmt)
      (s₁ s₂ : BlockState),
      Stmt.forLoopTraceIn W idx start n body s₁ →
      s₁.AgreeOn W s₂ →
      OptionRel (BlockState.AgreeOn W)
        (stepForLoopAux idx start n body s₁)
        (stepForLoopAux idx start n body s₂)
  | idx, start, n, body, s₁, s₂, hms, hag => by
      rw [stepForLoopAux, stepForLoopAux]
      rw [Stmt.forLoopTraceIn] at hms
      by_cases hlt : start < n
      · rw [if_pos hlt, if_pos hlt]
        rw [if_pos hlt] at hms
        obtain ⟨hbody, hnext⟩ := hms
        have hstep := stepStmts_agreeIn W body _ _ hbody
          (hag.setReg idx .nat [] (Tile.scalar start))
        cases h1 : stepStmts body (s₁.setReg idx .nat [] (Tile.scalar start)) with
        | none =>
            cases h2 : stepStmts body
                (s₂.setReg idx .nat [] (Tile.scalar start)) with
            | none => exact .none
            | some t2 => rw [h1, h2] at hstep; cases hstep
        | some t1 =>
            cases h2 : stepStmts body
                (s₂.setReg idx .nat [] (Tile.scalar start)) with
            | none => rw [h1, h2] at hstep; cases hstep
            | some t2 =>
                rw [h1, h2] at hstep
                cases hstep with
                | some hrel =>
                    rw [h1] at hnext
                    replace hnext : Stmt.forLoopTraceIn W idx
                        (start + 1) n body t1 := hnext
                    exact stepForLoopAux_agreeIn W idx (start + 1) n
                      body t1 t2 hnext hrel
      · rw [if_neg hlt, if_neg hlt]
        exact .some hag
  termination_by idx start n body _ _ _ _ => (sizeOf body + 1, n - start)
  decreasing_by all_goals omega

/-- `forRange` auxiliary walk. -/
theorem stepForRangeAux_agreeIn (W : RegionName → Nat → Prop) :
    ∀ (idx : RegName) (cur stop step : Nat) (body : List Stmt)
      (s₁ s₂ : BlockState),
      Stmt.forRangeTraceIn W idx cur stop step body s₁ →
      s₁.AgreeOn W s₂ →
      OptionRel (BlockState.AgreeOn W)
        (stepForRangeAux idx cur stop step body s₁)
        (stepForRangeAux idx cur stop step body s₂)
  | idx, cur, stop, step, body, s₁, s₂, hms, hag => by
      rw [stepForRangeAux, stepForRangeAux]
      rw [Stmt.forRangeTraceIn] at hms
      by_cases hz : step = 0
      · rw [if_pos hz, if_pos hz]
        exact .none
      · rw [if_neg hz, if_neg hz]
        rw [if_neg hz] at hms
        by_cases hlt : cur < stop
        · rw [if_pos hlt, if_pos hlt]
          rw [if_pos hlt] at hms
          obtain ⟨hbody, hnext⟩ := hms
          have hstep := stepStmts_agreeIn W body _ _ hbody
            (hag.setReg idx .nat [] (Tile.scalar cur))
          cases h1 : stepStmts body
              (s₁.setReg idx .nat [] (Tile.scalar cur)) with
          | none =>
              cases h2 : stepStmts body
                  (s₂.setReg idx .nat [] (Tile.scalar cur)) with
              | none => exact .none
              | some t2 => rw [h1, h2] at hstep; cases hstep
          | some t1 =>
              cases h2 : stepStmts body
                  (s₂.setReg idx .nat [] (Tile.scalar cur)) with
              | none => rw [h1, h2] at hstep; cases hstep
              | some t2 =>
                  rw [h1, h2] at hstep
                  cases hstep with
                  | some hrel =>
                      rw [h1] at hnext
                      replace hnext : Stmt.forRangeTraceIn W idx
                          (cur + step) stop step body t1 := hnext
                      exact stepForRangeAux_agreeIn W idx (cur + step)
                        stop step body t1 t2 hnext hrel
        · rw [if_neg hlt, if_neg hlt]
          exact .some hag
  termination_by idx cur stop step body _ _ _ _ =>
    (sizeOf body + 1, stop - cur)
  decreasing_by all_goals omega

theorem stepForRangeIntAux_agreeIn (W : RegionName → Nat → Prop) :
    ∀ (idx : RegName) (cur stop : Int) (step : Nat) (body : List Stmt)
      (s₁ s₂ : BlockState),
      Stmt.forRangeIntTraceIn W idx cur stop step body s₁ →
      s₁.AgreeOn W s₂ →
      OptionRel (BlockState.AgreeOn W)
        (stepForRangeIntAux idx cur stop step body s₁)
        (stepForRangeIntAux idx cur stop step body s₂)
  | idx, cur, stop, step, body, s₁, s₂, hms, hag => by
      rw [stepForRangeIntAux, stepForRangeIntAux]
      rw [Stmt.forRangeIntTraceIn] at hms
      by_cases hz : step = 0
      · rw [if_pos hz, if_pos hz]
        exact .none
      · rw [if_neg hz, if_neg hz]
        rw [if_neg hz] at hms
        by_cases hlt : cur < stop
        · rw [if_pos hlt, if_pos hlt]
          rw [if_pos hlt] at hms
          obtain ⟨hbody, hnext⟩ := hms
          have hstep := stepStmts_agreeIn W body _ _ hbody
            (hag.setReg idx .int [] (Tile.scalar cur))
          cases h1 : stepStmts body
              (s₁.setReg idx .int [] (Tile.scalar cur)) with
          | none =>
              cases h2 : stepStmts body
                  (s₂.setReg idx .int [] (Tile.scalar cur)) with
              | none => exact .none
              | some t2 => rw [h1, h2] at hstep; cases hstep
          | some t1 =>
              cases h2 : stepStmts body
                  (s₂.setReg idx .int [] (Tile.scalar cur)) with
              | none => rw [h1, h2] at hstep; cases hstep
              | some t2 =>
                  rw [h1, h2] at hstep
                  cases hstep with
                  | some hrel =>
                      rw [h1] at hnext
                      replace hnext : Stmt.forRangeIntTraceIn W idx
                          (cur + step) stop step body t1 := hnext
                      exact stepForRangeIntAux_agreeIn W idx (cur + step)
                        stop step body t1 t2 hnext hrel
        · rw [if_neg hlt, if_neg hlt]
          exact .some hag
  termination_by idx cur stop step body _ _ _ _ =>
    (sizeOf body + 1, (stop - cur).toNat)
  decreasing_by all_goals omega

end

/-- **Execution locality**: a kernel that is trace-safe from `s₁` (all its
memory traffic stays inside the window of `W`) computes, from any state
`s₂` agreeing with `s₁` inside that window, the same in-window results —
both runs get stuck together, or both succeed with final states again
agreeing inside the window. Junk outside the window cannot change the
answer. -/
theorem exec_agreeIn (W : RegionName → Nat → Prop) (k : Kernel)
    (s₁ s₂ : BlockState) (hms : k.TraceIn W s₁)
    (hag : s₁.AgreeOn W s₂) :
    OptionRel (BlockState.AgreeOn W) (exec k s₁) (exec k s₂) :=
  stepStmts_agreeIn W k.body s₁ s₂ hms hag

end VeriTile.Triton
