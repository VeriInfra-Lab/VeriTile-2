import VeriTile.Dist.Segment

/-! Agent-relative region names and view laws for sliced segments (#45, #48). -/

namespace VeriTile.Dist.ViewName

/-- Translate an already-encoded CTA operand into the receiving agent's spelling
when building a sliced statement. The region and physical space come from the
source operand, including for names with leading tag characters. -/
def respellRegion (source target : Agent) (region : VeriTile.Triton.RegionName) :=
  let p := address source region 0
  ofSpace target p.space p.region

theorem address_respellRegion (source target : Agent) (region : VeriTile.Triton.RegionName)
    (i : Nat) (visible : Visible target (address source region i)) :
    address target (respellRegion source target region) i = address source region i := by
  simpa [respellRegion, name, address] using
    address_name target (address source region i) visible

end VeriTile.Dist.ViewName

namespace VeriTile.Dist.DistState

open VeriTile.Triton (BlockState)

theorem view_eq_subView (σ : DistState) (a : Agent) : σ.view a = σ.subView a := by
  cases a <;> rfl

theorem setView_eq_setSubView (σ : DistState) (a : Agent) (b : BlockState) :
    σ.setView a b = σ.setSubView a b := by cases a <;> rfl

theorem setView_view (σ : DistState) (a : Agent) : σ.setView a (σ.view a) = σ := by
  simpa [setView_eq_setSubView, view_eq_subView] using σ.setSubView_subView a

theorem view_setView {a : Agent} {c : Cta} (ha : a.cta? = some c) (σ : DistState) (b : BlockState)
    (hp : b.pids = DistState.programIds c.pid) (hu : b.undef = (σ.context a).undef)
    (hg : b.numPids = (σ.context a).numPids) : (σ.setView a b).view a = b := by
  rw [setView_eq_setSubView, view_eq_subView, DistState.subView_setSubView _ ha]
  rw [← hp, ← hu, ← hg]

/-- A write leaves another agent's local part unchanged, including child
and enclosing agents when the caller and reader differ. -/
theorem sameLocal_setView_ne (σ : DistState) {w r : Agent} (hne : r ≠ w) (b : BlockState) :
    DistState.SameLocal r σ (σ.setView w b) := by
  rw [setView_eq_setSubView]
  unfold DistState.SameLocal
  simp only [view_eq_subView]
  cases r with
  | rank => rfl
  | _ =>
    apply BlockState.ext
    · intros; rfl
    · intros; change (σ.context _).regs _ _ _ = ((σ.setSubView w b).context _).regs _ _ _
      rw [DistState.context_setSubView_ne _ hne]
    · intros; rfl
    · intros; change (σ.context _).undef _ _ = ((σ.setSubView w b).context _).undef _ _
      rw [DistState.context_setSubView_ne _ hne]
    · intros; change (σ.context _).numPids _ = ((σ.setSubView w b).context _).numPids _
      rw [DistState.context_setSubView_ne _ hne]

theorem sameLocal_putCell (σ : DistState) (p : Addr) (v : VeriTile.Triton.MemCell) (a : Agent) :
    SameLocal a σ (σ.putCell p v) := by cases a <;> rfl

/-- A real upstream segment result automatically meets the metadata conditions of
view readback, for a CTA, group or thread. -/
theorem view_setView_after_stepStmts {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) (code : List VeriTile.Triton.Stmt) {b : BlockState}
    (hrun : VeriTile.Triton.stepStmts code (σ.view a) = some b) : (σ.setView a b).view a = b := by
  have hm := stepStmts_metadata code hrun
  rw [view_eq_subView] at hm
  have he : metadata (σ.subView a) = (programIds c.pid,(σ.context a).undef,(σ.context a).numPids) := by
    cases a <;> simp_all [Agent.cta?,subView,metadata]
    all_goals exact ⟨rfl,rfl,rfl⟩
  obtain ⟨hp,hrest⟩ := Prod.mk.inj (hm.trans he)
  obtain ⟨hu,hg⟩ := Prod.mk.inj hrest
  exact view_setView ha σ b hp hu hg

end VeriTile.Dist.DistState

namespace VeriTile.Dist.ViewName
open VeriTile.Triton

private def mapRegion (rename : RegionName → RegionName) (r : Region d) : Region d :=
  (rename r.cast).cast

set_option maxHeartbeats 2400000 in
mutual
/-- Substitute literal region operands at every depth. A register already holds
a value in the executing agent’s view; its name is a different namespace. -/
def mapOp (rename : RegionName → RegionName) : Op d sh → Op d sh
  | .const value => .const value
  | .constFloat dtype value => .constFloat dtype value
  | .constNat value => .constNat value
  | .constInt value => .constInt value
  | .constBool value => .constBool value
  | .negInf => .negInf
  | .programId axis => .programId axis
  | .numPrograms axis => .numPrograms axis
  | .ref dtype shape name => .ref dtype shape name
  | .arange n => .arange n
  | .philox4x32 profile plan field seed c0 c1 c2 c3 =>
    .philox4x32 profile plan field (mapOp rename seed) (mapOp rename c0) (mapOp rename c1) (mapOp rename c2) (mapOp rename c3)
  | .uniform32 word => .uniform32 (mapOp rename word)
  | .rand profile seed offsets => .rand profile (mapOp rename seed) (mapOp rename offsets)
  | .randTensor profile seed offsets => .randTensor profile (mapOp rename seed) (mapOp rename offsets)
  | .broadcast e shape => .broadcast (mapOp rename e) shape
  | .full shape e => .full shape (mapOp rename e)
  | .withPrecision dtype precision e => .withPrecision dtype precision (mapOp rename e)
  | .castFloat src dst e => .castFloat src dst (mapOp rename e)
  | .castNatToInt e => .castNatToInt (mapOp rename e)
  | .negFloat dtype e => .negFloat dtype (mapOp rename e)
  | .absFloat dtype e => .absFloat dtype (mapOp rename e)
  | .floatToInt precision dtype width e => .floatToInt precision dtype width (mapOp rename e)
  | .floatToNat precision dtype width e => .floatToNat precision dtype width (mapOp rename e)
  | .castIntToNat e => .castIntToNat (mapOp rename e)
  | .castRealToInt8 e => .castRealToInt8 (mapOp rename e)
  | .decodeFloat8E5 dtype e => .decodeFloat8E5 dtype (mapOp rename e)
  | .add dtype broadcast a b => .add dtype broadcast (mapOp rename a) (mapOp rename b)
  | .sub dtype broadcast a b => .sub dtype broadcast (mapOp rename a) (mapOp rename b)
  | .mul dtype broadcast a b => .mul dtype broadcast (mapOp rename a) (mapOp rename b)
  | .div dtype broadcast a b => .div dtype broadcast (mapOp rename a) (mapOp rename b)
  | .divRN broadcast a b => .divRN broadcast (mapOp rename a) (mapOp rename b)
  | .floorDiv dtype broadcast a b => .floorDiv dtype broadcast (mapOp rename a) (mapOp rename b)
  | .mod dtype broadcast a b => .mod dtype broadcast (mapOp rename a) (mapOp rename b)
  | .bitAnd broadcast a b => .bitAnd broadcast (mapOp rename a) (mapOp rename b)
  | .bitOr broadcast a b => .bitOr broadcast (mapOp rename a) (mapOp rename b)
  | .bitXor broadcast a b => .bitXor broadcast (mapOp rename a) (mapOp rename b)
  | .shiftLeft broadcast a b => .shiftLeft broadcast (mapOp rename a) (mapOp rename b)
  | .shiftRight broadcast a b => .shiftRight broadcast (mapOp rename a) (mapOp rename b)
  | .exp a => .exp (mapOp rename a)
  | .libdeviceExp a => .libdeviceExp (mapOp rename a)
  | .libdeviceLog a => .libdeviceLog (mapOp rename a)
  | .libdeviceExpm1 a => .libdeviceExpm1 (mapOp rename a)
  | .libdeviceTanh a => .libdeviceTanh (mapOp rename a)
  | .libdeviceLog1p a => .libdeviceLog1p (mapOp rename a)
  | .exp2 a => .exp2 (mapOp rename a)
  | .log a => .log (mapOp rename a)
  | .log2 a => .log2 (mapOp rename a)
  | .sigmoid a => .sigmoid (mapOp rename a)
  | .sqrt a => .sqrt (mapOp rename a)
  | .sqrtRN a => .sqrtRN (mapOp rename a)
  | .rsqrt a => .rsqrt (mapOp rename a)
  | .libdeviceRsqrt a => .libdeviceRsqrt (mapOp rename a)
  | .tanh a => .tanh (mapOp rename a)
  | .sin a => .sin (mapOp rename a)
  | .cos a => .cos (mapOp rename a)
  | .tan a => .tan (mapOp rename a)
  | .atan a => .atan (mapOp rename a)
  | .cosh a => .cosh (mapOp rename a)
  | .sinh a => .sinh (mapOp rename a)
  | .erf a => .erf (mapOp rename a)
  | .minPosInf a => .minPosInf (mapOp rename a)
  | .lt dtype broadcast a b => .lt dtype broadcast (mapOp rename a) (mapOp rename b)
  | .le dtype broadcast a b => .le dtype broadcast (mapOp rename a) (mapOp rename b)
  | .eq dtype broadcast a b => .eq dtype broadcast (mapOp rename a) (mapOp rename b)
  | .gt dtype broadcast a b => .gt dtype broadcast (mapOp rename a) (mapOp rename b)
  | .ge dtype broadcast a b => .ge dtype broadcast (mapOp rename a) (mapOp rename b)
  | .ne dtype broadcast a b => .ne dtype broadcast (mapOp rename a) (mapOp rename b)
  | .boolAnd broadcast a b => .boolAnd broadcast (mapOp rename a) (mapOp rename b)
  | .boolOr broadcast a b => .boolOr broadcast (mapOp rename a) (mapOp rename b)
  | .boolNot a => .boolNot (mapOp rename a)
  | .max2 broadcast a b => .max2 broadcast (mapOp rename a) (mapOp rename b)
  | .maximumFloat dtype broadcast a b => .maximumFloat dtype broadcast (mapOp rename a) (mapOp rename b)
  | .minimumFloat dtype broadcast a b => .minimumFloat dtype broadcast (mapOp rename a) (mapOp rename b)
  | .pow broadcast a b => .pow broadcast (mapOp rename a) (mapOp rename b)
  | .libdevicePowi broadcast a b => .libdevicePowi broadcast (mapOp rename a) (mapOp rename b)
  | .where c a b => .where (mapOp rename c) (mapOp rename a) (mapOp rename b)
  | .ite c a b => .ite (mapOp rename c) (mapOp rename a) (mapOp rename b)
  | .natRequire c a => .natRequire (mapOp rename c) (mapOp rename a)
  | .intRequire c a => .intRequire (mapOp rename c) (mapOp rename a)
  | .reduceMin axis keep a => .reduceMin axis keep (mapOp rename a)
  | .reduceMax axis keep a => .reduceMax axis keep (mapOp rename a)
  | .reduceMaxNat axis keep a => .reduceMaxNat axis keep (mapOp rename a)
  | .reduceMaxInt axis keep a => .reduceMaxInt axis keep (mapOp rename a)
  | .reduceSumInt axis keep a => .reduceSumInt axis keep (mapOp rename a)
  | .reduceSum axis keep a => .reduceSum axis keep (mapOp rename a)
  | .reduceSumBool axis keep a => .reduceSumBool axis keep (mapOp rename a)
  | .reduceSumTyped dtype axis keep a => .reduceSumTyped dtype axis keep (mapOp rename a)
  | .reduceMaxTyped dtype axis keep a => .reduceMaxTyped dtype axis keep (mapOp rename a)
  | .scan op axis direction a => .scan op axis direction (mapOp rename a)
  | .argMax axis a => .argMax axis (mapOp rename a)
  | .argMaxInt axis a => .argMaxInt axis (mapOp rename a)
  | .argMaxTyped dtype axis a policy => .argMaxTyped dtype axis (mapOp rename a) policy
  | .indexedMaxValue dtype axis a => .indexedMaxValue dtype axis (mapOp rename a)
  | .argMin axis a => .argMin axis (mapOp rename a)
  | .sort axis a => .sort axis (mapOp rename a)
  | .dot a b options => .dot (mapOp rename a) (mapOp rename b) options
  | .dotAcc left right out a b acc options =>
    .dotAcc left right out (mapOp rename a) (mapOp rename b) (mapOp rename acc) options
  | .dotTyped left right out a b options => .dotTyped left right out (mapOp rename a) (mapOp rename b) options
  | .dotInt a b options => .dotInt (mapOp rename a) (mapOp rename b) options
  | .transpose a => .transpose (mapOp rename a)
  | .reshape shape a => .reshape shape (mapOp rename a)
  | .remap shape indices a => .remap shape indices (mapOp rename a)
  | .join a b => .join (mapOp rename a) (mapOp rename b)
  | .split side a => .split side (mapOp rename a)
  | .expandDim axis a => .expandDim axis (mapOp rename a)
  | .ptrBase region => .ptrBase (mapRegion rename region)
  | .ptrAdd broadcast ptr off => .ptrAdd broadcast (mapOp rename ptr) (mapOp rename off)
  | .ptrSub broadcast ptr off => .ptrSub broadcast (mapOp rename ptr) (mapOp rename off)
  | .makeBlockPtr region base parent block strides offsets =>
    .makeBlockPtr (mapRegion rename region) base parent block strides offsets
  | .makeBlockPtrDyn region base parent block strides offsets =>
    .makeBlockPtrDyn (rename region) (mapOp rename base) parent block strides offsets
  | .makeBlockPtrDynOffsets region base parent block strides offsets =>
    .makeBlockPtrDynOffsets (rename region) (mapOp rename base) parent block strides (offsets.map (mapOp rename))
  | .makeBlockPtrDynMetadata region base parent block strides offsets =>
    .makeBlockPtrDynMetadata (rename region) (mapOp rename base) parent block
      (strides.map (mapOp rename)) (offsets.map (mapOp rename))
  | .advanceBlockPtr ptr deltas => .advanceBlockPtr (mapOp rename ptr) deltas
  | .advanceBlockPtrDyn ptr deltas => .advanceBlockPtrDyn (mapOp rename ptr) (deltas.map (mapOp rename))
  | .load dtype mem mask padding => .load dtype (mapAccess rename mem) (mapMask rename mask) padding
  | .natToReal a => .natToReal (mapOp rename a)
  | .intToReal a => .intToReal (mapOp rename a)

def mapAccess (rename : RegionName → RegionName) : MemAccess d sh → MemAccess d sh
  | .region r off => .region (mapRegion rename r) (mapOp rename off)
  | .ptr p => .ptr (mapOp rename p)
  | .blockPtr p bounds => .blockPtr (mapOp rename p) bounds

def mapMask (rename : RegionName → RegionName) : MaskOpt d sh → MaskOpt d sh
  | .none => .none
  | .mask m => .mask (mapOp rename m)
  | .maskOther m other => .maskOther (mapOp rename m) (mapOp rename other)
end

def mapStmt (rename : RegionName → RegionName) : Stmt → Stmt
  | .assign d sh name value => .assign d sh name (mapOp rename value)
  | .store d sh mem value mask =>
    .store d sh (mapAccess rename mem) (mapOp rename value) (mapMask rename mask)
  | .atomicAdd d sh mem value mask =>
    .atomicAdd d sh (mapAccess rename mem) (mapOp rename value) (mapMask rename mask)
  | .atomicRMW op d sh mem input extra mask dest =>
    .atomicRMW op d sh (mapAccess rename mem) (mapOp rename input)
      (extra.map (mapOp rename)) (mapMask rename mask) dest
  | .forLoop i n body => .forLoop i n (body.map (mapStmt rename))
  | .forRange i start stop step body =>
    .forRange i start stop step (body.map (mapStmt rename))
  | .forRangeDyn i start stop step body =>
    .forRangeDyn i (mapOp rename start) (mapOp rename stop) (mapOp rename step) (body.map (mapStmt rename))
  | .forRangeInt i start stop step body =>
    .forRangeInt i (mapOp rename start) (mapOp rename stop) (mapOp rename step) (body.map (mapStmt rename))
  | .ifThen cond yes => .ifThen (mapOp rename cond) (yes.map (mapStmt rename))
  | .ifThenElse cond yes no =>
    .ifThenElse (mapOp rename cond) (yes.map (mapStmt rename)) (no.map (mapStmt rename))

end VeriTile.Dist.ViewName

namespace VeriTile.Dist

/-- Flat algorithm statements normally come from the enclosing CTA. Some
frontend projections have already resolved their operands in the agent's view. -/
inductive BodySpelling where
  | enclosingCTA
  | executingAgent

/-- A CTA and its thread encode globals differently. Slicing an enclosing
CTA body translates its literal region operands once, before both the upstream
execution and the footprint calculation. Registers and emitted events are
already relative to the executing agent or specify physical addresses. -/
def BodySpelling.statements (spelling : BodySpelling) (a : Agent) (code : List VeriTile.Triton.Stmt) :=
  match spelling with
  | .executingAgent => code
  | .enclosingCTA =>
    match a with
    | .thread c g t => code.map (ViewName.mapStmt (ViewName.respellRegion (.cta c) (.thread c g t)))
    | _ => code

/-- A CTA's own flat body already uses its canonical region names. -/
@[simp] theorem BodySpelling.statements_cta (c : Cta) (code : List VeriTile.Triton.Stmt) :
    BodySpelling.enclosingCTA.statements (.cta c) code = code := rfl

end VeriTile.Dist
