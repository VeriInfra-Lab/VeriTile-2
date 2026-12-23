import VeriTile.Triton
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tritonbench_g.triton_attention.Kernels
import bench.tritonbench_g.parallel_attention.Kernels
import bench.tritonbench_g.parallel_retention_attention.Kernels
import bench.tritonbench_g.mixed_sparse_attention.Kernels

/-! # Structural region frames for multi-kernel Triton attention rows (#2693, coordinator batch 6)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque: no theorem here says anything about the value that a
program stores. The final floating-point value waits for upstream.

This file gives a region-level write frame for every kernel of a row. A
syntactic pass (`stmtsRes`) records, for each store of the erased kernel, the
region that its address expression points into. Pointer and block-pointer
registers are tracked by name through assignments, loops and branches, so the
stores inside loops and the pointers advanced inside loops are covered as
well. The soundness theorem (`regionFrame_of`) says that a successful execution
of a kernel whose pass succeeds changes memory only in the recorded regions:
every cell of every other region keeps its value, whatever the strides, sizes
and loop bounds. The pass result of each quoted kernel is evaluated by `rfl`.

The frame is per region. Per-cell footprints inside an output region and
cross-program disjointness inside one launch are not claimed here.

The register environment `Γ` of each kernel lists only the pointer registers
that its stores use. A register outside `Γ` is not tracked, and a store through
it would make the pass fail (`ok = false`).
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttnMulti

open VeriTile.Triton VeriTile.Bench.Repairs

set_option maxRecDepth 32000

/-! ### The pointer-region pass -/

/-- The region that a pointer or block-pointer expression points into, when it
is determined syntactically. `Γ` gives the region of each pointer register. -/
def opRegion (Γ : RegName → Option RegionName) : {d : TileDType} → {sh : TileShape} →
    Op d sh → Option RegionName
  | _, _, .ref _ _ n => Γ n
  | _, _, .ptrBase r => some (Region.cast r)
  | _, _, .ptrAdd _ p _ => opRegion Γ p
  | _, _, .ptrSub _ p _ => opRegion Γ p
  | _, _, .broadcast e _ => opRegion Γ e
  | _, _, .full _ e => opRegion Γ e
  | _, _, .expandDim _ e => opRegion Γ e
  | _, _, .makeBlockPtr r .. => some (Region.cast r)
  | _, _, .makeBlockPtrDyn r .. => some r
  | _, _, .makeBlockPtrDynOffsets r .. => some r
  | _, _, .makeBlockPtrDynMetadata r .. => some r
  | _, _, .advanceBlockPtr p _ => opRegion Γ p
  | _, _, .advanceBlockPtrDyn p _ => opRegion Γ p
  | _, _, _ => none

/-- Every lane of a pointer (or block-pointer) tile points into region `r`.
Other dtypes carry no pointer and impose nothing. -/
def PtrLanes : (d : TileDType) → {sh : TileShape} → Tile d sh → RegionName → Prop
  | .ptr, _, v, r => ∀ i, (v.data i).1 = r
  | .blockPtr, _, v, r => ∀ i, (v.data i).region = r
  | _, _, _, _ => True

/-- Every register named in `Γ` holds, at every dtype and shape, a tile whose
pointer lanes point into the region `Γ` gives it. -/
def PtrInv (Γ : RegName → Option RegionName) (s : BlockState) : Prop :=
  ∀ n r, Γ n = some r → ∀ d sh (v : Tile d sh), s.regs d sh n = some v → PtrLanes d v r

/-- No pointer or block-pointer register is set: the register file of a fresh
program. -/
def NoPtrRegs (s : BlockState) : Prop :=
  ∀ sh n, s.regs .ptr sh n = none ∧ s.regs .blockPtr sh n = none

theorem ptrInv_of_noPtrRegs (Γ : RegName → Option RegionName) {s : BlockState}
    (h : NoPtrRegs s) : PtrInv Γ s := by
  intro n r _ d sh v hv
  cases d <;> simp_all [PtrLanes, NoPtrRegs]

theorem ptrInv_setReg {Γ : RegName → Option RegionName} {s : BlockState} (hs : PtrInv Γ s)
    {n : RegName} {d : TileDType} {sh : TileShape} {v : Tile d sh}
    (hv : ∀ r, Γ n = some r → PtrLanes d v r) : PtrInv Γ (s.setReg n d sh v) := by
  intro m r hm d' sh' w hw
  by_cases hmn : m = n
  · subst hmn
    by_cases hd : d' = d
    · subst hd
      by_cases hsh : sh' = sh
      · subst hsh
        rw [BlockState.setReg_same] at hw
        cases hw
        exact hv r hm
      · rw [BlockState.setReg_ne_shape s m m d' d' sh sh' v rfl rfl hsh] at hw
        cases hw
    · rw [BlockState.setReg_ne_dtype s m m d d' sh sh' v rfl hd] at hw
      cases hw
  · rw [BlockState.setReg_ne_name s n m d d' sh sh' v hmn] at hw
    exact hs m r hm d' sh' w hw

theorem opRegion_sound_aux {Γ : RegName → Option RegionName} {s : BlockState} (hs : PtrInv Γ s)
    (n : Nat) : ∀ {d : TileDType} {sh : TileShape} (op : Op d sh), sizeOf op < n →
    ∀ {r : RegionName} {v : Tile d sh},
    opRegion Γ op = some r → evalOp op s = some v → PtrLanes d v r := by
  induction n with
  | zero => intro _ _ _ hlt; omega
  | succ n ih =>
  intro d sh op hlt r v h he
  cases op
  case ref n =>
    simp only [evalOp] at he
    exact hs n r h d sh v he
  case ptrBase reg =>
    simp only [opRegion, Option.some.injEq] at h
    simp only [evalOp, Option.some.injEq] at he
    subst he h
    intro i
    rfl
  case ptrAdd =>
    simp only [opRegion] at h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨pv, hp, ov, ho, rfl⟩ := he
    intro i
    exact ih _ (by simp at hlt; omega) h hp _
  case ptrSub =>
    simp only [opRegion] at h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨pv, hp, ov, ho, rfl⟩ := he
    intro i
    exact ih _ (by simp at hlt; omega) h hp _
  case broadcast =>
    simp only [opRegion] at h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨ev, he', rfl⟩ := he
    have := ih _ (by simp at hlt; omega) h he'
    cases d <;> first | trivial | exact fun _ => this _
  case «full» =>
    simp only [opRegion] at h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨ev, he', rfl⟩ := he
    have := ih _ (by simp at hlt; omega) h he'
    cases d <;> first | trivial | exact fun _ => this _
  case expandDim =>
    simp only [opRegion] at h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at he
    obtain ⟨ev, he', rfl⟩ := he
    have := ih _ (by simp at hlt; omega) h he'
    cases d <;> first | trivial | exact fun _ => this _
  case makeBlockPtr =>
    simp only [opRegion, Option.some.injEq] at h
    subst h
    simp only [evalOp, Option.some.injEq] at he
    subst he
    intro i
    rfl
  case makeBlockPtrDyn =>
    simp only [opRegion, Option.some.injEq] at h
    subst h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨_, _, rfl⟩ := he
    intro i
    rfl
  case makeBlockPtrDynOffsets =>
    simp only [opRegion, Option.some.injEq] at h
    subst h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨_, _, _, _, rfl⟩ := he
    intro i
    rfl
  case makeBlockPtrDynMetadata =>
    simp only [opRegion, Option.some.injEq] at h
    subst h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨_, _, _, _, _, _, rfl⟩ := he
    intro i
    rfl
  case advanceBlockPtr =>
    simp only [opRegion] at h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨pv, hp, rfl⟩ := he
    intro i
    exact ih _ (by simp at hlt; omega) h hp i
  case advanceBlockPtrDyn =>
    simp only [opRegion] at h
    simp only [evalOp, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨pv, hp, _, _, rfl⟩ := he
    intro i
    exact ih _ (by simp at hlt; omega) h hp i
  all_goals simp [opRegion] at h

/-- `opRegion` is sound: an expression whose region is `r` evaluates, under
`PtrInv`, to a tile whose pointer lanes all point into `r`. -/
theorem opRegion_sound {Γ : RegName → Option RegionName} {s : BlockState} (hs : PtrInv Γ s)
    {d : TileDType} {sh : TileShape} (op : Op d sh) {r : RegionName} {v : Tile d sh}
    (h : opRegion Γ op = some r) (he : evalOp op s = some v) : PtrLanes d v r :=
  opRegion_sound_aux hs (sizeOf op + 1) op (Nat.lt_succ_self _) h he

/-! ### The statement pass -/

/-- Result of the statement pass: `ok` is false when a store's region is not
determined (or the body has an atomic); `stores` lists the regions of the
stores; `obl` lists, for each assignment to a register in `Γ`, the region of
the assigned expression next to the region `Γ` gives the register. The pass is
sound when `ok` holds and the two columns of `obl` agree. -/
structure Res where
  ok : Bool
  stores : List RegionName
  obl : List (Option RegionName × Option RegionName)

def Res.nil : Res := ⟨Bool.true, [], []⟩
def Res.fail : Res := ⟨Bool.false, [], []⟩
def Res.app (a b : Res) : Res := ⟨a.ok && b.ok, a.stores ++ b.stores, a.obl ++ b.obl⟩

/-- The pass result is usable: every store region is known, there is no
atomic, and every assignment to a tracked register keeps its region. -/
def Res.Good (R : Res) : Prop := R.ok = Bool.true ∧ R.obl.map Prod.fst = R.obl.map Prod.snd

theorem Res.good_app {a b : Res} (h : (a.app b).Good) : a.Good ∧ b.Good := by
  obtain ⟨hok, hobl⟩ := h
  simp only [Res.app, Bool.and_eq_true] at hok
  simp only [Res.app, List.map_append] at hobl
  obtain ⟨h1, h2⟩ := List.append_inj hobl (by simp)
  exact ⟨⟨hok.1, h1⟩, ⟨hok.2, h2⟩⟩

/-- Region of a store address. -/
def memRes (Γ : RegName → Option RegionName) {d : TileDType} {sh : TileShape} :
    MemAccess d sh → Res
  | .region r _ => ⟨Bool.true, [Region.cast r], []⟩
  | .ptr p =>
    match opRegion Γ p with
    | some r => ⟨Bool.true, [r], []⟩
    | none => Res.fail
  | .blockPtr p _ =>
    match opRegion Γ p with
    | some r => ⟨Bool.true, [r], []⟩
    | none => Res.fail

mutual
/-- The statement pass. -/
def stmtRes (Γ : RegName → Option RegionName) : Stmt → Res
  | .assign _ _ n e =>
    match Γ n with
    | some r => ⟨Bool.true, [], [(opRegion Γ e, some r)]⟩
    | none => Res.nil
  | .store _ _ mem _ _ => memRes Γ mem
  | .atomicAdd .. => Res.fail
  | .atomicRMW .. => Res.fail
  | .forLoop _ _ b => stmtsRes Γ b
  | .forRange _ _ _ _ b => stmtsRes Γ b
  | .forRangeDyn _ _ _ _ b => stmtsRes Γ b
  | .forRangeInt _ _ _ _ b => stmtsRes Γ b
  | .ifThen _ b => stmtsRes Γ b
  | .ifThenElse _ b e => (stmtsRes Γ b).app (stmtsRes Γ e)
/-- List version of `stmtRes`. -/
def stmtsRes (Γ : RegName → Option RegionName) : List Stmt → Res
  | [] => Res.nil
  | st :: rest => (stmtRes Γ st).app (stmtsRes Γ rest)
end

/-- Look up a register in an environment. -/
def lookup (env : List (RegName × RegionName)) (n : RegName) : Option RegionName :=
  (env.find? (fun p => p.1 == n)).map Prod.snd

/-! ### Soundness of the statement pass -/

/-- `t` keeps the pointer invariant and agrees with `s` outside the regions `S`. -/
def Frm (Γ : RegName → Option RegionName) (S : List RegionName) (s t : BlockState) : Prop :=
  PtrInv Γ t ∧ ∀ r o, r ∉ S → t.mem r o = s.mem r o

theorem Frm.refl {Γ : RegName → Option RegionName} {S : List RegionName} {s : BlockState}
    (hs : PtrInv Γ s) : Frm Γ S s s := ⟨hs, fun _ _ _ => rfl⟩

theorem Frm.trans {Γ : RegName → Option RegionName} {S : List RegionName} {a b c : BlockState}
    (h₁ : Frm Γ S a b) (h₂ : Frm Γ S b c) : Frm Γ S a c :=
  ⟨h₂.1, fun r o hr => (h₂.2 r o hr).trans (h₁.2 r o hr)⟩

theorem Frm.mono {Γ : RegName → Option RegionName} {S T : List RegionName} {s t : BlockState}
    (h : Frm Γ S s t) (hST : ∀ r, r ∈ S → r ∈ T) : Frm Γ T s t :=
  ⟨h.1, fun r o hr => h.2 r o (fun hs => hr (hST r hs))⟩

theorem ptrInv_setIdx {Γ : RegName → Option RegionName} {s : BlockState} (hs : PtrInv Γ s)
    (idx : RegName) (d : TileDType) (hd : d = .nat ∨ d = .int) (v : Tile d []) :
    PtrInv Γ (s.setReg idx d [] v) :=
  ptrInv_setReg hs (fun _ _ => by rcases hd with rfl | rfl <;> trivial)

theorem foldl_regs {α : Type} (F : BlockState → α → BlockState)
    (hF : ∀ acc i, (F acc i).regs = acc.regs) :
    ∀ (l : List α) (s : BlockState), (l.foldl F s).regs = s.regs
  | [], _ => rfl
  | i :: l, s => by
    rw [List.foldl_cons, foldl_regs F hF l (F s i), hF]

theorem store_regs {d : TileDType} {sh : TileShape} {mem : MemAccess d sh} {val : Op d sh}
    {mask : MaskOpt d sh} {s t : BlockState}
    (h : stepStmt (.store d sh mem val mask) s = some t) : t.regs = s.regs := by
  cases hv : evalOp val s with
  | none => unfold stepStmt at h; simp [hv] at h
  | some values =>
    cases mask <;> cases mem <;> unfold stepStmt at h <;>
      simp only [hv, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq,
        Option.map_eq_some_iff] at h
    all_goals
      obtain ⟨_, -, _, -, _, -, rfl⟩ := h
      refine foldl_regs _ (fun acc i => ?_) _ s
      split
      · funext d' sh' n'
        simp
      · rfl

theorem memRes_addrs {Γ : RegName → Option RegionName} {s : BlockState} (hs : PtrInv Γ s)
    {d : TileDType} {sh : TileShape} (mem : MemAccess d sh) (mask : MaskOpt d sh)
    (hok : (memRes Γ mem).ok = Bool.true) :
    Stmt.StoreAddressesWithin (fun a => a.1 ∈ (memRes Γ mem).stores) s mem mask := by
  cases mem with
  | region r off =>
    cases mask <;> simp [Stmt.StoreAddressesWithin, memRes]
  | ptr p =>
    cases hr : opRegion Γ p with
    | none => simp [memRes, hr, Res.fail] at hok
    | some r =>
      have key : ∀ ptrs, evalOp p s = some ptrs →
          ∀ i, (ptrs.data i).1 ∈ (memRes Γ (.ptr p : MemAccess d sh)).stores := by
        intro ptrs hp i
        simp only [memRes, hr, List.mem_singleton]
        exact opRegion_sound hs p hr hp i
      cases mask <;> simp only [Stmt.StoreAddressesWithin] <;> intros <;> apply key <;> assumption
  | blockPtr p bc =>
    cases hr : opRegion Γ p with
    | none => simp [memRes, hr, Res.fail] at hok
    | some r =>
      have key : ∀ ptrs, evalOp p s = some ptrs →
          ∀ i, (ptrs.data i).region ∈ (memRes Γ (.blockPtr p bc : MemAccess d sh)).stores := by
        intro ptrs hp i
        simp only [memRes, hr, List.mem_singleton]
        exact opRegion_sound hs p hr hp i
      cases mask <;> simp only [Stmt.StoreAddressesWithin] <;> intros <;> apply key <;> assumption

section Loops

variable {Γ : RegName → Option RegionName} {S : List RegionName} {body : List Stmt}
  (hbody : ∀ s t, PtrInv Γ s → stepStmts body s = some t → Frm Γ S s t)

include hbody in
theorem frm_forLoopAux (idx : RegName) {n : Nat} :
    ∀ (start : Nat) (s t : BlockState), PtrInv Γ s →
      stepForLoopAux idx start n body s = some t → Frm Γ S s t := by
  intro start s t hs h
  by_cases hlt : start < n
  · rw [stepForLoopAux.step_lt hlt] at h
    cases hb : stepStmts body (s.setReg idx .nat [] (Tile.scalar start)) with
    | none => simp [hb] at h
    | some u =>
      simp only [hb] at h
      have h1 := hbody _ _ (ptrInv_setIdx hs idx .nat (Or.inl rfl) _) hb
      have h0 : Frm Γ S s (s.setReg idx .nat [] (Tile.scalar start)) :=
        ⟨ptrInv_setIdx hs idx .nat (Or.inl rfl) _, fun _ _ _ => rfl⟩
      exact (h0.trans h1).trans (frm_forLoopAux idx (start + 1) u t h1.1 h)
  · rw [stepForLoopAux.step_ge (by omega)] at h
    cases h
    exact Frm.refl hs
termination_by start => n - start

include hbody in
theorem frm_forRangeAux (idx : RegName) {stop step : Nat} :
    ∀ (cur : Nat) (s t : BlockState), PtrInv Γ s →
      stepForRangeAux idx cur stop step body s = some t → Frm Γ S s t := by
  intro cur s t hs h
  by_cases hz : step = 0
  · subst hz
    simp at h
  · by_cases hlt : cur < stop
    · rw [stepForRangeAux.step_lt hz hlt] at h
      cases hb : stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | none => simp [hb] at h
      | some u =>
        simp only [hb] at h
        have h1 := hbody _ _ (ptrInv_setIdx hs idx .nat (Or.inl rfl) _) hb
        have h0 : Frm Γ S s (s.setReg idx .nat [] (Tile.scalar cur)) :=
          ⟨ptrInv_setIdx hs idx .nat (Or.inl rfl) _, fun _ _ _ => rfl⟩
        exact (h0.trans h1).trans (frm_forRangeAux idx (cur + step) u t h1.1 h)
    · rw [stepForRangeAux.step_ge hz (by omega)] at h
      cases h
      exact Frm.refl hs
termination_by cur => stop - cur

include hbody in
theorem frm_forRangeIntAux (idx : RegName) {stop : Int} {step : Nat} :
    ∀ (cur : Int) (s t : BlockState), PtrInv Γ s →
      stepForRangeIntAux idx cur stop step body s = some t → Frm Γ S s t := by
  intro cur s t hs h
  by_cases hz : step = 0
  · subst hz
    simp at h
  · by_cases hlt : cur < stop
    · rw [stepForRangeIntAux.step_lt hz hlt] at h
      cases hb : stepStmts body (s.setReg idx .int [] (Tile.scalar cur)) with
      | none => simp [hb] at h
      | some u =>
        simp only [hb] at h
        have h1 := hbody _ _ (ptrInv_setIdx hs idx .int (Or.inr rfl) _) hb
        have h0 : Frm Γ S s (s.setReg idx .int [] (Tile.scalar cur)) :=
          ⟨ptrInv_setIdx hs idx .int (Or.inr rfl) _, fun _ _ _ => rfl⟩
        exact (h0.trans h1).trans (frm_forRangeIntAux idx (cur + step) u t h1.1 h)
    · rw [stepForRangeIntAux.step_ge hz (by omega)] at h
      cases h
      exact Frm.refl hs
termination_by cur => (stop - cur).toNat

end Loops

mutual
theorem stmt_sound (Γ : RegName → Option RegionName) :
    ∀ (st : Stmt) (s t : BlockState), (stmtRes Γ st).Good → PtrInv Γ s →
      stepStmt st s = some t → Frm Γ (stmtRes Γ st).stores s t
  | .assign d sh n e, s, t, hg, hs, h => by
    simp only [stepStmt] at h
    cases hv : evalOp e s with
    | none => simp [hv] at h
    | some v =>
      simp only [hv, Option.bind_eq_bind, Option.bind_some, Option.some.injEq] at h
      subst h
      refine ⟨ptrInv_setReg hs ?_, fun _ _ _ => rfl⟩
      intro r hr
      simp only [stmtRes, hr] at hg
      obtain ⟨-, hobl⟩ := hg
      simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hobl
      exact opRegion_sound hs e hobl hv
  | .store d sh mem val mask, s, t, hg, hs, h => by
    refine ⟨?_, ?_⟩
    · intro n r hn d' sh' v hv
      rw [congrFun (congrFun (congrFun (store_regs h) d') sh') n] at hv
      exact hs n r hn d' sh' v hv
    · have hw := stepStmt_store_writeWithin h (memRes_addrs hs mem mask hg.1)
      intro r o hr
      exact (hw r o hr).symm
  | .atomicAdd .., _, _, hg, _, _ => by simp [stmtRes, Res.Good, Res.fail] at hg
  | .atomicRMW .., _, _, hg, _, _ => by simp [stmtRes, Res.Good, Res.fail] at hg
  | .forLoop i n b, s, t, hg, hs, h => by
    rw [stepForLoopAux.forLoop_unfold] at h
    exact frm_forLoopAux (fun s t => stmts_sound Γ b s t hg) i 0 s t hs h
  | .forRange i a z c b, s, t, hg, hs, h => by
    rw [stepForRangeAux.forRange_unfold] at h
    exact frm_forRangeAux (fun s t => stmts_sound Γ b s t hg) i a s t hs h
  | .forRangeDyn i a z c b, s, t, hg, hs, h => by
    rw [stepForRangeAux.forRangeDyn_unfold] at h
    cases ha : evalOp a s <;> cases hz : evalOp z s <;> cases hc : evalOp c s <;>
      simp [ha, hz, hc] at h
    exact frm_forRangeAux (fun s t => stmts_sound Γ b s t hg) i _ s t hs h
  | .forRangeInt i a z c b, s, t, hg, hs, h => by
    rw [stepForRangeIntAux.forRangeInt_unfold] at h
    cases ha : evalOp a s <;> cases hz : evalOp z s <;> cases hc : evalOp c s <;>
      simp [ha, hz, hc] at h
    exact frm_forRangeIntAux (fun s t => stmts_sound Γ b s t hg) i _ s t hs h
  | .ifThen c b, s, t, hg, hs, h => by
    cases hc : evalOp c s with
    | none => simp [stepStmt, hc] at h
    | some cv =>
      simp [stepStmt, hc] at h
      by_cases hb : cv.data PUnit.unit
      · simp [hb] at h
        exact stmts_sound Γ b s t hg hs h
      · simp [hb] at h
        subst h
        exact Frm.refl hs
  | .ifThenElse c b e, s, t, hg, hs, h => by
    have hg' := Res.good_app hg
    cases hc : evalOp c s with
    | none => simp [stepStmt, hc] at h
    | some cv =>
      simp [stepStmt, hc] at h
      by_cases hb : cv.data PUnit.unit
      · simp [hb] at h
        show Frm Γ ((stmtsRes Γ b).stores ++ (stmtsRes Γ e).stores) s t
        exact (stmts_sound Γ b s t hg'.1 hs h).mono (fun r hr => List.mem_append_left _ hr)
      · simp [hb] at h
        show Frm Γ ((stmtsRes Γ b).stores ++ (stmtsRes Γ e).stores) s t
        exact (stmts_sound Γ e s t hg'.2 hs h).mono (fun r hr => List.mem_append_right _ hr)

theorem stmts_sound (Γ : RegName → Option RegionName) :
    ∀ (body : List Stmt) (s t : BlockState), (stmtsRes Γ body).Good → PtrInv Γ s →
      stepStmts body s = some t → Frm Γ (stmtsRes Γ body).stores s t
  | [], s, t, _, hs, h => by
    simp at h
    subst h
    exact Frm.refl hs
  | st :: rest, s, t, hg, hs, h => by
    have hg' := Res.good_app hg
    cases hst : stepStmt st s with
    | none =>
      rw [stepStmts] at h
      simp [hst] at h
    | some u =>
      rw [stepStmts.cons_some hst] at h
      show Frm Γ ((stmtRes Γ st).stores ++ (stmtsRes Γ rest).stores) s t
      have h1 := stmt_sound Γ st s u hg'.1 hs hst
      have h2 := stmts_sound Γ rest u t hg'.2 h1.1 h
      exact (h1.mono (fun r hr => List.mem_append_left _ hr)).trans
        (h2.mono (fun r hr => List.mem_append_right _ hr))
end

/-- A launch state built with `withGridIndex` keeps the register file. -/
theorem noPtrRegs_withGridIndex {g : Grid} {s : BlockState} (hs : NoPtrRegs s)
    (idx : GridIndex g) : NoPtrRegs (s.withGridIndex idx) := hs

/-- The register file of the default state is empty, so `NoPtrRegs` holds. -/
theorem noPtrRegs_default : NoPtrRegs (default : BlockState) := fun _ _ => ⟨rfl, rfl⟩

/-- **Region frame of a kernel.** Every successful program execution, and every
ordinary whole-grid launch, from a state without pointer registers leaves every
cell of every region outside `S` unchanged. -/
def RegionFrame (k : Kernel) (S : List RegionName) : Prop :=
  (∀ s t, NoPtrRegs s → exec k s = some t → ∀ r o, r ∉ S → t.mem r o = s.mem r o) ∧
  (∀ (g : Grid) s F, NoPtrRegs s → Kernel.GridLaunchedOrdinary k g s F →
    ∀ r o, r ∉ S → F.mem r o = s.mem r o)

/-- The pass gives the region frame. The three premises are evaluated by `rfl`
on each quoted kernel. -/
theorem regionFrame_of (Γ : RegName → Option RegionName) (k : Kernel) (S : List RegionName)
    (hok : (stmtsRes Γ k.body).ok = Bool.true)
    (hobl : (stmtsRes Γ k.body).obl.map Prod.fst = (stmtsRes Γ k.body).obl.map Prod.snd)
    (hS : (stmtsRes Γ k.body).stores = S) : RegionFrame k S := by
  have hexec : ∀ s t, NoPtrRegs s → exec k s = some t →
      ∀ r o, r ∉ S → t.mem r o = s.mem r o := by
    intro s t hs h r o hr
    subst hS
    exact (stmts_sound Γ k.body s t ⟨hok, hobl⟩ (ptrInv_of_noPtrRegs Γ hs) h).2 r o hr
  refine ⟨hexec, ?_⟩
  intro g s F hs hL r o hr
  classical
  by_cases hw : ∃ idx, (hL.frames idx).writes (r, o)
  · obtain ⟨idx, hidx⟩ := hw
    rw [hL.observeOrdinaryCell idx r o hidx]
    exact hexec _ _ (noPtrRegs_withGridIndex hs idx) (hL.frames idx).h_exec r o hr
  · exact hL.observeUnwrittenCell r o (fun ⟨idx, h⟩ => hw ⟨idx, h⟩)

/-- A kernel whose region frame misses the regions `T` leaves every cell of `T`
unchanged in every ordinary launch. -/
theorem preserves_outputs {k : Kernel} {S T : List RegionName} (hk : RegionFrame k S)
    (hST : ∀ r, r ∈ T → r ∉ S) {g : Grid} {s F : BlockState} (hs : NoPtrRegs s)
    (hL : Kernel.GridLaunchedOrdinary k g s F) : ∀ r, r ∈ T → ∀ o, F.mem r o = s.mem r o :=
  fun r hr o => hk.2 g s F hs hL r o (hST r hr)

/-! ## Row `triton_attention` (Triton)

Kernels `_fwd_kernel`, `_bwd_preprocess`, `_bwd_preprocess_shifted` and
`_bwd_kernel`, quoted from the pinned source. Structural only; FP value waits
for upstream. -/

section TritonAttention

open TritonAttentionScalarABI.Source

/-- `_fwd_kernel` writes only `L`, `M` and `Out` (three stores, one through a
block pointer with `boundary_check`). -/
theorem triton_attention_fwd_frame (dtype out_dtype : FloatDType) (Q K V L M Out : RegionName)
    (sm_scale : ℝ)
    (stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vk stride_vn stride_oz stride_oh stride_om stride_on
      Z H N_CTX D0 BLOCK_M BLOCK_DMODEL BLOCK_N : Nat) :
    RegionFrame (forwardTypedKernel dtype out_dtype Q K V L M Out sm_scale
      stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vk stride_vn stride_oz stride_oh stride_om stride_on
      Z H N_CTX D0 BLOCK_M BLOCK_DMODEL BLOCK_N).toAlgKernel [L, M, Out] :=
  regionFrame_of (lookup [("l_ptrs", L), ("m_ptrs", M), ("out_tile_ptr", Out)]) _ _ rfl rfl rfl

/-- `_bwd_preprocess` writes only `NewDO` and `Delta`. -/
theorem triton_attention_preprocess_frame (dtype out_dtype : FloatDType)
    (Out DO L NewDO Delta : RegionName) (BLOCK_M D_HEAD : Nat) :
    RegionFrame (preprocessTypedKernel dtype out_dtype Out DO L NewDO Delta BLOCK_M D_HEAD).toAlgKernel
      [NewDO, Delta] :=
  regionFrame_of (fun _ => none) _ _ rfl rfl rfl

/-- `_bwd_preprocess_shifted` writes only `NewDO` and `Delta`. -/
theorem triton_attention_preprocess_shifted_frame (dtype out_dtype : FloatDType)
    (Out DO L NewDO Delta : RegionName) (D_HEAD : Nat) :
    RegionFrame (preprocessShiftedTypedKernel dtype out_dtype Out DO L NewDO Delta D_HEAD).toAlgKernel
      [NewDO, Delta] :=
  regionFrame_of (fun _ => none) _ _ rfl rfl rfl

/-- `_bwd_kernel` writes only `DQ`, `DV` and `DK`. Its `DQ` store sits inside the
inner loop and its `DV` and `DK` stores inside the outer loop; the three block
pointers are advanced inside the loops. -/
theorem triton_attention_bwd_frame (dtype : FloatDType) (Q K V Out DO DQ DK DV L M D : RegionName)
    (sm_scale : ℝ)
    (stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vk stride_vn Z H N_CTX D0 num_block BLOCK_M BLOCK_DMODEL : Nat) :
    RegionFrame (backwardTypedKernel dtype Q K V Out DO DQ DK DV L M D sm_scale
      stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vk stride_vn Z H N_CTX D0 num_block BLOCK_M BLOCK_DMODEL).toAlgKernel
      [DQ, DV, DK] :=
  regionFrame_of (lookup [("dq_tile_ptr", DQ), ("dv_tile_ptr", DV), ("dk_tile_ptr", DK)])
    _ _ rfl rfl rfl

/-- Row `triton_attention`, across kernels. In the host's backward pass the
preprocess kernel reads the forward outputs `Out` and `L`, and the backward
kernel reads `L`, `M`, the rescaled `NewDO` and `Delta`. When the eight output
buffers are distinct, a preprocess launch (plain or shifted) leaves `L`, `M`
and `Out` unchanged, and a backward launch leaves `L`, `M`, `Out`, `NewDO` and
`Delta` unchanged. Structural only; FP value waits for upstream. -/
theorem triton_attention_kernels_disjoint (dtype out_dtype : FloatDType)
    (Q K V L M Out DO NewDO Delta DQ DK DV : RegionName) (sm_scale : ℝ)
    (stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vk stride_vn Z H N_CTX D0 num_block BLOCK_M BLOCK_DMODEL
      D_HEAD : Nat)
    (hdist : [L, M, Out, NewDO, Delta, DQ, DK, DV].Nodup) :
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary
        (preprocessTypedKernel dtype out_dtype Out DO L NewDO Delta BLOCK_M D_HEAD).toAlgKernel g s F →
      ∀ r, r ∈ [L, M, Out] → ∀ o, F.mem r o = s.mem r o) ∧
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary
        (preprocessShiftedTypedKernel dtype out_dtype Out DO L NewDO Delta D_HEAD).toAlgKernel g s F →
      ∀ r, r ∈ [L, M, Out] → ∀ o, F.mem r o = s.mem r o) ∧
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary (backwardTypedKernel dtype Q K V Out NewDO DQ DK DV L M Delta
        sm_scale stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
        stride_vz stride_vh stride_vk stride_vn Z H N_CTX D0 num_block BLOCK_M
        BLOCK_DMODEL).toAlgKernel g s F →
      ∀ r, r ∈ [L, M, Out, NewDO, Delta] → ∀ o, F.mem r o = s.mem r o) := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or] at hdist
  have h1 : ∀ r, r ∈ [L, M, Out] → r ∉ [NewDO, Delta] := by
    intro r hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr ⊢
    rcases hr with rfl | rfl | rfl <;> simp_all [eq_comm]
  have h2 : ∀ r, r ∈ [L, M, Out, NewDO, Delta] → r ∉ [DQ, DV, DK] := by
    intro r hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr ⊢
    rcases hr with rfl | rfl | rfl | rfl | rfl <;> simp_all [eq_comm]
  exact ⟨fun g s F hs hL => preserves_outputs
      (triton_attention_preprocess_frame dtype out_dtype Out DO L NewDO Delta BLOCK_M D_HEAD) h1 hs hL,
    fun g s F hs hL => preserves_outputs
      (triton_attention_preprocess_shifted_frame dtype out_dtype Out DO L NewDO Delta D_HEAD) h1 hs hL,
    fun g s F hs hL => preserves_outputs (triton_attention_bwd_frame dtype Q K V Out NewDO DQ DK DV L M
      Delta sm_scale stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vk stride_vn Z H N_CTX D0 num_block BLOCK_M BLOCK_DMODEL) h2 hs hL⟩

end TritonAttention

/-! ## Row `parallel_attention`

Kernels `parallel_rebased_fwd_kernel`, `parallel_rebased_bwd_kernel` (which
inlines `_parallel_rebased_bwd_dq` and `_parallel_rebased_bwd_dkv`), and their
fused variants. Structural only; FP value waits for upstream. -/

section ParallelAttention

open ParallelAttentionKernel

/-- `parallel_rebased_fwd_kernel` writes only `o` and `z` (the `z` store is
guarded by `i_v == 0` and masked). -/
theorem parallel_attention_fwd_frame (q k v o z : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (K V BTL BTS BK BV : Nat) :
    RegionFrame (forwardPastedKernel q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
      K V BTL BTS BK BV).toAlgKernel [o, z] :=
  regionFrame_of (lookup [("p_o", o), ("p_z", z)]) _ _ rfl rfl rfl

/-- `parallel_rebased_bwd_kernel` writes only `dq`, `dk` and `dv`. -/
theorem parallel_attention_bwd_frame (q k v «do» dz dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d : Nat) (scale : ℝ)
    (B H T K V BTL BTS BK BV : Nat) :
    RegionFrame (backwardPastedKernel q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      scale B H T K V BTL BTS BK BV).toAlgKernel [dq, dk, dv] :=
  regionFrame_of (lookup [("query_p_dq", dq), ("p_dk", dk), ("p_dv", dv)]) _ _ rfl rfl rfl

/-- `parallel_rebased_fwd_fused_kernel` writes only `o` and `z`. -/
theorem parallel_attention_fused_fwd_frame (q k v o z : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (K V BTL BTS BK BV : Nat) :
    RegionFrame (fusedForwardKernel q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
      K V BTL BTS BK BV).toAlgKernel [o, z] :=
  regionFrame_of (lookup [("p_o", o), ("p_z", z)]) _ _ rfl rfl rfl

/-- `parallel_rebased_bwd_fused_kernel` writes only `dq`, `dk` and `dv`. -/
theorem parallel_attention_fused_bwd_frame (q k v «do» dz dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d : Nat) (scale : ℝ)
    (B H T K V BTL BTS BK BV : Nat) :
    RegionFrame (fusedBackwardKernel q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      scale B H T K V BTL BTS BK BV).toAlgKernel [dq, dk, dv] :=
  regionFrame_of (lookup [("query_p_dq", dq), ("p_dk", dk), ("p_dv", dv)]) _ _ rfl rfl rfl

/-- Row `parallel_attention`, across kernels: the forward and backward kernels
share the inputs `q`, `k` and `v`. When `q`, `k`, `v`, `o`, `z`, `dq`, `dk` and
`dv` are distinct, a forward launch (plain or fused) leaves `q`, `k`, `v`,
`dq`, `dk` and `dv` unchanged, and a backward launch (plain or fused) leaves
`q`, `k`, `v`, `o` and `z` unchanged. Structural only; FP value waits for
upstream. -/
theorem parallel_attention_kernels_disjoint (q k v o z «do» dz dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (K V BTL BTS BK BV : Nat) (hdist : [q, k, v, o, z, dq, dk, dv].Nodup) :
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary (forwardPastedKernel q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t
        s_vo_d B H T scale K V BTL BTS BK BV).toAlgKernel g s F →
      ∀ r, r ∈ [q, k, v, dq, dk, dv] → ∀ o', F.mem r o' = s.mem r o') ∧
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary (fusedForwardKernel q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t
        s_vo_d B H T scale K V BTL BTS BK BV).toAlgKernel g s F →
      ∀ r, r ∈ [q, k, v, dq, dk, dv] → ∀ o', F.mem r o' = s.mem r o') ∧
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary (backwardPastedKernel q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d
        s_vo_h s_vo_t s_vo_d scale B H T K V BTL BTS BK BV).toAlgKernel g s F →
      ∀ r, r ∈ [q, k, v, o, z] → ∀ o', F.mem r o' = s.mem r o') ∧
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary (fusedBackwardKernel q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d
        s_vo_h s_vo_t s_vo_d scale B H T K V BTL BTS BK BV).toAlgKernel g s F →
      ∀ r, r ∈ [q, k, v, o, z] → ∀ o', F.mem r o' = s.mem r o') := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or] at hdist
  have h1 : ∀ r, r ∈ [q, k, v, dq, dk, dv] → r ∉ [o, z] := by
    intro r hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr ⊢
    rcases hr with rfl | rfl | rfl | rfl | rfl | rfl <;> simp_all [eq_comm]
  have h2 : ∀ r, r ∈ [q, k, v, o, z] → r ∉ [dq, dk, dv] := by
    intro r hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr ⊢
    rcases hr with rfl | rfl | rfl | rfl | rfl <;> simp_all [eq_comm]
  exact ⟨fun g s F hs hL => preserves_outputs (parallel_attention_fwd_frame q k v o z s_qk_h s_qk_t
      s_qk_d s_vo_h s_vo_t s_vo_d B H T scale K V BTL BTS BK BV) h1 hs hL,
    fun g s F hs hL => preserves_outputs (parallel_attention_fused_fwd_frame q k v o z s_qk_h s_qk_t
      s_qk_d s_vo_h s_vo_t s_vo_d B H T scale K V BTL BTS BK BV) h1 hs hL,
    fun g s F hs hL => preserves_outputs (parallel_attention_bwd_frame q k v «do» dz dq dk dv s_qk_h
      s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d scale B H T K V BTL BTS BK BV) h2 hs hL,
    fun g s F hs hL => preserves_outputs (parallel_attention_fused_bwd_frame q k v «do» dz dq dk dv
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d scale B H T K V BTL BTS BK BV) h2 hs hL⟩

end ParallelAttention

/-! ## Row `parallel_retention_attention`

Kernels `parallel_retention_fwd_kernel`, `parallel_retention_bwd_kernel` (which
inlines `_parallel_retention_bwd_dq` and `_parallel_retention_bwd_dkv`), and
their fused variants. Structural only; FP value waits for upstream. -/

section ParallelRetention

open ParallelRetentionAttention.Kernel

/-- `parallel_retention_fwd_kernel` writes only `o`. -/
theorem parallel_retention_attention_fwd_frame (q k v o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV : Nat) :
    RegionFrame (forwardPastedKernel q k v o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
      BTL BTS BK BV DK DV).toAlgKernel [o] :=
  regionFrame_of (lookup [("p_o", o)]) _ _ rfl rfl rfl

/-- `parallel_retention_bwd_kernel` writes only `dq`, `dk` and `dv`. -/
theorem parallel_retention_attention_bwd_frame (q k v «do» dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV : Nat) :
    RegionFrame (backwardPastedKernel q k v «do» dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      B H T scale BTL BTS BK BV DK DV).toAlgKernel [dq, dk, dv] :=
  regionFrame_of (lookup [("query_p_dq", dq), ("p_dk", dk), ("p_dv", dv)]) _ _ rfl rfl rfl

/-- `parallel_retention_fwd_fused_kernel` writes only `o`. -/
theorem parallel_retention_attention_fused_fwd_frame (q k v o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV : Nat) :
    RegionFrame (fusedForwardPastedKernel q k v o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T
      scale BTL BTS BK BV DK DV).toAlgKernel [o] :=
  regionFrame_of (lookup [("p_o", o)]) _ _ rfl rfl rfl

/-- `parallel_retention_bwd_fused_kernel` writes only `dq`, `dk` and `dv`. -/
theorem parallel_retention_attention_fused_bwd_frame (q k v «do» dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV : Nat) :
    RegionFrame (fusedBackwardPastedKernel q k v «do» dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t
      s_vo_d B H T scale BTL BTS BK BV DK DV).toAlgKernel [dq, dk, dv] :=
  regionFrame_of (lookup [("query_p_dq", dq), ("p_dk", dk), ("p_dv", dv)]) _ _ rfl rfl rfl

/-- Row `parallel_retention_attention`, across kernels: when `q`, `k`, `v`, `o`,
`dq`, `dk` and `dv` are distinct, a forward launch (plain or fused) leaves `q`,
`k`, `v`, `dq`, `dk` and `dv` unchanged, and a backward launch (plain or
fused) leaves `q`, `k`, `v` and `o` unchanged. Structural only; FP value waits
for upstream. -/
theorem parallel_retention_attention_kernels_disjoint (q k v o «do» dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV : Nat) (hdist : [q, k, v, o, dq, dk, dv].Nodup) :
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary (forwardPastedKernel q k v o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t
        s_vo_d B H T scale BTL BTS BK BV DK DV).toAlgKernel g s F →
      ∀ r, r ∈ [q, k, v, dq, dk, dv] → ∀ o', F.mem r o' = s.mem r o') ∧
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary (fusedForwardPastedKernel q k v o s_qk_h s_qk_t s_qk_d s_vo_h
        s_vo_t s_vo_d B H T scale BTL BTS BK BV DK DV).toAlgKernel g s F →
      ∀ r, r ∈ [q, k, v, dq, dk, dv] → ∀ o', F.mem r o' = s.mem r o') ∧
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary (backwardPastedKernel q k v «do» dq dk dv s_qk_h s_qk_t s_qk_d
        s_vo_h s_vo_t s_vo_d B H T scale BTL BTS BK BV DK DV).toAlgKernel g s F →
      ∀ r, r ∈ [q, k, v, o] → ∀ o', F.mem r o' = s.mem r o') ∧
    (∀ (g : Grid) s F, NoPtrRegs s →
      Kernel.GridLaunchedOrdinary (fusedBackwardPastedKernel q k v «do» dq dk dv s_qk_h s_qk_t
        s_qk_d s_vo_h s_vo_t s_vo_d B H T scale BTL BTS BK BV DK DV).toAlgKernel g s F →
      ∀ r, r ∈ [q, k, v, o] → ∀ o', F.mem r o' = s.mem r o') := by
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or] at hdist
  have h1 : ∀ r, r ∈ [q, k, v, dq, dk, dv] → r ∉ [o] := by
    intro r hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr ⊢
    rcases hr with rfl | rfl | rfl | rfl | rfl | rfl <;> simp_all [eq_comm]
  have h2 : ∀ r, r ∈ [q, k, v, o] → r ∉ [dq, dk, dv] := by
    intro r hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr ⊢
    rcases hr with rfl | rfl | rfl | rfl <;> simp_all [eq_comm]
  exact ⟨fun g s F hs hL => preserves_outputs (parallel_retention_attention_fwd_frame q k v o s_qk_h
      s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale BTL BTS BK BV DK DV) h1 hs hL,
    fun g s F hs hL => preserves_outputs (parallel_retention_attention_fused_fwd_frame q k v o s_qk_h
      s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale BTL BTS BK BV DK DV) h1 hs hL,
    fun g s F hs hL => preserves_outputs (parallel_retention_attention_bwd_frame q k v «do» dq dk dv
      s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale BTL BTS BK BV DK DV) h2 hs hL,
    fun g s F hs hL => preserves_outputs (parallel_retention_attention_fused_bwd_frame q k v «do» dq
      dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale BTL BTS BK BV DK DV) h2 hs hL⟩

end ParallelRetention

/-! ## Row `mixed_sparse_attention` (Triton)

Kernels `_triton_mixed_sparse_attn_fwd_kernel` and
`_triton_mixed_sparse_attn_fused_mask_kernel`, each at FP16 and BF16 storage.
Each has one masked output store. Structural only; FP value waits for
upstream. -/

section MixedSparse

open MixedSparseAttention.Whole002.TypedSource

/-- `_triton_mixed_sparse_attn_fwd_kernel` (FP16 storage) writes only `Out`;
the loaded index tables and `Q`, `K`, `V` are untouched when distinct from
`Out`. -/
theorem mixed_sparse_attention_fp16_fwd_frame (Q K V : RegionName) (seqlens : Region .nat)
    (sm_scale : ℝ) (block_count block_offset column_count column_index : Region .nat)
    (Out : RegionName)
    (stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vn stride_vk stride_oz stride_oh stride_om stride_ok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL : Nat) :
    RegionFrame (FP16.sourceKernel Q K V seqlens sm_scale block_count block_offset column_count
      column_index Out stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn
      stride_kk stride_vz stride_vh stride_vn stride_vk stride_oz stride_oh stride_om stride_ok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL).toAlgKernel [Out] :=
  regionFrame_of (lookup [("o_ptrs", Out)]) _ _ rfl rfl rfl

/-- `_triton_mixed_sparse_attn_fused_mask_kernel` (FP16 storage) writes only `Out`. -/
theorem mixed_sparse_attention_fp16_fused_mask_frame (Q K V : RegionName) (seqlens : Region .nat)
    (sm_scale : ℝ) (block_count block_offset column_count column_index : Region .nat)
    (Out : RegionName)
    (stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vn stride_vk stride_oz stride_oh stride_om stride_ok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL : Nat) :
    RegionFrame (FP16.fusedMaskKernel Q K V seqlens sm_scale block_count block_offset column_count
      column_index Out stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn
      stride_kk stride_vz stride_vh stride_vn stride_vk stride_oz stride_oh stride_om stride_ok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL).toAlgKernel [Out] :=
  regionFrame_of (lookup [("o_ptrs", Out)]) _ _ rfl rfl rfl

/-- `_triton_mixed_sparse_attn_fwd_kernel` (BF16 storage) writes only `Out`. -/
theorem mixed_sparse_attention_bf16_fwd_frame (Q K V : RegionName) (seqlens : Region .nat)
    (sm_scale : ℝ) (block_count block_offset column_count column_index : Region .nat)
    (Out : RegionName)
    (stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vn stride_vk stride_oz stride_oh stride_om stride_ok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL : Nat) :
    RegionFrame (BF16.sourceKernel Q K V seqlens sm_scale block_count block_offset column_count
      column_index Out stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn
      stride_kk stride_vz stride_vh stride_vn stride_vk stride_oz stride_oh stride_om stride_ok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL).toAlgKernel [Out] :=
  regionFrame_of (lookup [("o_ptrs", Out)]) _ _ rfl rfl rfl

/-- `_triton_mixed_sparse_attn_fused_mask_kernel` (BF16 storage) writes only `Out`. -/
theorem mixed_sparse_attention_bf16_fused_mask_frame (Q K V : RegionName) (seqlens : Region .nat)
    (sm_scale : ℝ) (block_count block_offset column_count column_index : Region .nat)
    (Out : RegionName)
    (stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn stride_kk
      stride_vz stride_vh stride_vn stride_vk stride_oz stride_oh stride_om stride_ok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL : Nat) :
    RegionFrame (BF16.fusedMaskKernel Q K V seqlens sm_scale block_count block_offset column_count
      column_index Out stride_qz stride_qh stride_qm stride_qk stride_kz stride_kh stride_kn
      stride_kk stride_vz stride_vh stride_vn stride_vk stride_oz stride_oh stride_om stride_ok
      Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL).toAlgKernel [Out] :=
  regionFrame_of (lookup [("o_ptrs", Out)]) _ _ rfl rfl rfl

end MixedSparse

/-! ## Premise witnesses

The frames assume a launch state without pointer registers; the default state
is one. Each quoted kernel erases to an algorithm kernel (the `toAlgorithm?`
projection succeeds), so the frames speak about the quoted body and not about
the empty fallback kernel. The distinctness premises of the cross-kernel
theorems hold for the host's buffer names. -/

/-- The `toAlgorithm?` projection of each of the 16 quoted kernels succeeds. -/
theorem witness_erasure :
    (∀ dtype out_dtype (Q K V L M Out : RegionName) sm_scale (a b c d e f g h i j k l m n o p
        Z H N_CTX D0 BLOCK_M BLOCK_DMODEL BLOCK_N : Nat),
      (TritonAttentionScalarABI.Source.forwardTypedKernel dtype out_dtype Q K V L M Out sm_scale
        a b c d e f g h i j k l m n o p Z H N_CTX D0 BLOCK_M BLOCK_DMODEL BLOCK_N).toAlgorithm?.toBool
        = Bool.true) ∧
    (∀ dtype out_dtype (Out DO L NewDO Delta : RegionName) BLOCK_M D_HEAD,
      (TritonAttentionScalarABI.Source.preprocessTypedKernel dtype out_dtype Out DO L NewDO Delta
        BLOCK_M D_HEAD).toAlgorithm?.toBool = Bool.true) ∧
    (∀ dtype out_dtype (Out DO L NewDO Delta : RegionName) D_HEAD,
      (TritonAttentionScalarABI.Source.preprocessShiftedTypedKernel dtype out_dtype Out DO L NewDO
        Delta D_HEAD).toAlgorithm?.toBool = Bool.true) ∧
    (∀ dtype (Q K V Out DO DQ DK DV L M D : RegionName) sm_scale (a b c d e f g h i j k l
        Z H N_CTX D0 num_block BLOCK_M BLOCK_DMODEL : Nat),
      (TritonAttentionScalarABI.Source.backwardTypedKernel dtype Q K V Out DO DQ DK DV L M D sm_scale
        a b c d e f g h i j k l Z H N_CTX D0 num_block BLOCK_M BLOCK_DMODEL).toAlgorithm?.toBool
        = Bool.true) ∧
    (∀ (q k v o z : RegionName) a b c d e f B H T scale K V BTL BTS BK BV,
      (ParallelAttentionKernel.forwardPastedKernel q k v o z a b c d e f B H T scale
        K V BTL BTS BK BV).toAlgorithm?.toBool = Bool.true) ∧
    (∀ (q k v «do» dz dq dk dv : RegionName) a b c d e f scale B H T K V BTL BTS BK BV,
      (ParallelAttentionKernel.backwardPastedKernel q k v «do» dz dq dk dv a b c d e f scale
        B H T K V BTL BTS BK BV).toAlgorithm?.toBool = Bool.true) ∧
    (∀ (q k v o z : RegionName) a b c d e f B H T scale K V BTL BTS BK BV,
      (ParallelAttentionKernel.fusedForwardKernel q k v o z a b c d e f B H T scale
        K V BTL BTS BK BV).toAlgorithm?.toBool = Bool.true) ∧
    (∀ (q k v «do» dz dq dk dv : RegionName) a b c d e f scale B H T K V BTL BTS BK BV,
      (ParallelAttentionKernel.fusedBackwardKernel q k v «do» dz dq dk dv a b c d e f scale
        B H T K V BTL BTS BK BV).toAlgorithm?.toBool = Bool.true) ∧
    (∀ (q k v o : RegionName) a b c d e f B H T scale BTL BTS BK BV DK DV,
      (ParallelRetentionAttention.Kernel.forwardPastedKernel q k v o a b c d e f B H T scale
        BTL BTS BK BV DK DV).toAlgorithm?.toBool = Bool.true) ∧
    (∀ (q k v «do» dq dk dv : RegionName) a b c d e f B H T scale BTL BTS BK BV DK DV,
      (ParallelRetentionAttention.Kernel.backwardPastedKernel q k v «do» dq dk dv a b c d e f
        B H T scale BTL BTS BK BV DK DV).toAlgorithm?.toBool = Bool.true) ∧
    (∀ (q k v o : RegionName) a b c d e f B H T scale BTL BTS BK BV DK DV,
      (ParallelRetentionAttention.Kernel.fusedForwardPastedKernel q k v o a b c d e f B H T scale
        BTL BTS BK BV DK DV).toAlgorithm?.toBool = Bool.true) ∧
    (∀ (q k v «do» dq dk dv : RegionName) a b c d e f B H T scale BTL BTS BK BV DK DV,
      (ParallelRetentionAttention.Kernel.fusedBackwardPastedKernel q k v «do» dq dk dv a b c d e f
        B H T scale BTL BTS BK BV DK DV).toAlgorithm?.toBool = Bool.true) ∧
    (∀ (Q K V : RegionName) seqlens sm_scale block_count block_offset column_count column_index
        (Out : RegionName) (a b c d e f g h i j k l m n o p Z H N_CTX NUM_ROWS NNZ_S NNZ_V
        BLOCK_M BLOCK_N BLOCK_DMODEL : Nat),
      (MixedSparseAttention.Whole002.TypedSource.FP16.sourceKernel Q K V seqlens sm_scale
        block_count block_offset column_count column_index Out a b c d e f g h i j k l m n o p
        Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL).toAlgorithm?.toBool
        = Bool.true ∧
      (MixedSparseAttention.Whole002.TypedSource.FP16.fusedMaskKernel Q K V seqlens sm_scale
        block_count block_offset column_count column_index Out a b c d e f g h i j k l m n o p
        Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL).toAlgorithm?.toBool
        = Bool.true ∧
      (MixedSparseAttention.Whole002.TypedSource.BF16.sourceKernel Q K V seqlens sm_scale
        block_count block_offset column_count column_index Out a b c d e f g h i j k l m n o p
        Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL).toAlgorithm?.toBool
        = Bool.true ∧
      (MixedSparseAttention.Whole002.TypedSource.BF16.fusedMaskKernel Q K V seqlens sm_scale
        block_count block_offset column_count column_index Out a b c d e f g h i j k l m n o p
        Z H N_CTX NUM_ROWS NNZ_S NNZ_V BLOCK_M BLOCK_N BLOCK_DMODEL).toAlgorithm?.toBool
        = Bool.true) :=
  ⟨by intros; rfl, by intros; rfl, by intros; rfl, by intros; rfl, by intros; rfl,
    by intros; rfl, by intros; rfl, by intros; rfl, by intros; rfl, by intros; rfl,
    by intros; rfl, by intros; rfl, by intros; exact ⟨rfl, rfl, rfl, rfl⟩⟩

/-- The distinctness premises hold for the host's buffer names, and the default
state has no pointer registers. -/
theorem witness_premises :
    ([(⟨"L"⟩ : RegionName), ⟨"M"⟩, ⟨"Out"⟩, ⟨"NewDO"⟩, ⟨"Delta"⟩, ⟨"DQ"⟩, ⟨"DK"⟩, ⟨"DV"⟩].Nodup) ∧
    ([(⟨"q"⟩ : RegionName), ⟨"k"⟩, ⟨"v"⟩, ⟨"o"⟩, ⟨"z"⟩, ⟨"dq"⟩, ⟨"dk"⟩, ⟨"dv"⟩].Nodup) ∧
    ([(⟨"q"⟩ : RegionName), ⟨"k"⟩, ⟨"v"⟩, ⟨"o"⟩, ⟨"dq"⟩, ⟨"dk"⟩, ⟨"dv"⟩].Nodup) ∧
    NoPtrRegs (default : BlockState) :=
  ⟨by decide, by decide, by decide, noPtrRegs_default⟩

end VeriTile.Bench.Equiv.Examples.StructuralAttnMulti
