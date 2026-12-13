-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,623-727
-- Licence: MIT
-- Changes: stage guards and register invariants along every run of the 2-CTA/rank D4 ring consumer launch (using `moe_utils.py:396-435` at the same pin)
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerSound
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerGuards

/-! Step 2 of the D4 ring consumer (#187, Option A2): stage invariants (`Inv`) and
reachability invariant (`GInv`) along every run of `RingConsumerSound.launch`.

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

- `ringInv`: every ring consumer CTA `(r, pid)` maintains `RingRegsAt r pid (peerOf r)`
  through round 0 (`ready`, `r0ComputePub`, `r0Branch _`, `r1Wait`) and
  `RingRegsAt r pid r` through round 1 (`r1PhaseArr`, `r1PhaseWait`, `r1ComputePub`,
  `r1Branch _`).
- `Inv`: combines `ringInv` for the 4 ring consumer CTAs and `prodGuard` (reused from
  `A2AConsumerProducer`) for the 4 repaired producers.
- `ginv_run`: on every reachable configuration from `hstart`, every ready agent satisfies
  `Inv` (unless it hit a `stuck` stage from an unexpected RMW read; excluded in
  `RingConsumerCounter`), and every waiting agent satisfies `Inv` for every non-`stuck`
  continuation. -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerGuards
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts
open VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
open VeriTile.Bench.MoeReduceRS.RingConsumerSound
open private bumpMem from VeriTile.Dist.Exec
noncomputable section

/-! ### Pure operations and statements -/

/-- Pure Triton operations (read no memory cell). -/
def pureOp {d : TileDType} {sh : TileShape} : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .ref .. | .programId _ | .numPrograms _ | .ptrBase _ | .arange _ => Bool.true
  | .boolNot a | .full _ a | .broadcast a _ | .castNatToInt a | .castIntToNat a
  | .castFloat _ _ a | .withPrecision _ _ a | .expandDim _ a => pureOp a
  | .eq _ _ a b | .ne _ _ a b | .le _ _ a b | .ge _ _ a b | .gt _ _ a b | .lt _ _ a b
  | .boolAnd _ a b | .boolOr _ a b | .ptrAdd _ a b
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b | .floorDiv _ _ a b | .mod _ _ a b => pureOp a && pureOp b
  | .where c a b => pureOp c && pureOp a && pureOp b
  | _ => Bool.false

def pureStmt : Stmt → Bool
  | .assign _ _ _ op => pureOp op
  | _ => Bool.false

theorem opReads_of_pureOp :
    ∀ {d : TileDType} {sh : TileShape} (o : Op d sh),
      pureOp o = Bool.true → ∀ b, opReads o b = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _
  | _, _, .ref .., _, _ | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _
  | _, _, .ptrBase _, _, _ | _, _, .arange _, _, _ => by rw [opReads]
  | _, _, .boolNot a, h, b | _, _, .full _ a, h, b | _, _, .broadcast a _, h, b
  | _, _, .castNatToInt a, h, b | _, _, .castIntToNat a, h, b
  | _, _, .castFloat _ _ a, h, b | _, _, .withPrecision _ _ a, h, b
  | _, _, .expandDim _ a, h, b => by
    rw [opReads]; exact opReads_of_pureOp a h b
  | _, _, .eq _ _ a c, h, b | _, _, .ne _ _ a c, h, b | _, _, .le _ _ a c, h, b
  | _, _, .ge _ _ a c, h, b | _, _, .gt _ _ a c, h, b | _, _, .lt _ _ a c, h, b
  | _, _, .boolAnd _ a c, h, b | _, _, .boolOr _ a c, h, b | _, _, .ptrAdd _ a c, h, b
  | _, _, .add _ _ a c, h, b | _, _, .sub _ _ a c, h, b | _, _, .mul _ _ a c, h, b
  | _, _, .floorDiv _ _ a c, h, b | _, _, .mod _ _ a c, h, b => by
    have ⟨ha, hc⟩ := Bool.and_eq_true_iff.mp h
    rw [opReads, opReads_of_pureOp a ha b, opReads_of_pureOp c hc b, Set.empty_union]
  | _, _, .where c x y, h, b => by
    have ⟨h1, hy⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, hx⟩ := Bool.and_eq_true_iff.mp h1
    rw [opReads, opReads_of_pureOp c hc b, opReads_of_pureOp x hx b, opReads_of_pureOp y hy b,
      Set.empty_union, Set.empty_union]
  | _, _, .negInf, h, _ | _, _, .rand .., h, _ | _, _, .randTensor .., h, _ | _, _, .philox4x32 .., h, _ | _, _, .uniform32 .., h, _ | _, _, .negFloat .., h, _
  | _, _, .absFloat .., h, _ | _, _, .floatToInt .., h, _ | _, _, .floatToNat .., h, _ | _, _, .castRealToInt8 .., h, _ | _, _, .decodeFloat8E5 .., h, _ | _, _, .div .., h, _
  | _, _, .divRN .., h, _ | _, _, .bitAnd .., h, _ | _, _, .bitOr .., h, _ | _, _, .bitXor .., h, _ | _, _, .shiftLeft .., h, _ | _, _, .shiftRight .., h, _
  | _, _, .exp .., h, _ | _, _, .libdeviceExp .., h, _ | _, _, .libdeviceLog .., h, _ | _, _, .libdeviceExpm1 .., h, _ | _, _, .libdeviceLog1p .., h, _ | _, _, .libdeviceTanh .., h, _
  | _, _, .exp2 .., h, _ | _, _, .log .., h, _ | _, _, .log2 .., h, _ | _, _, .sigmoid .., h, _ | _, _, .sqrt .., h, _ | _, _, .rsqrt .., h, _
  | _, _, .libdeviceRsqrt .., h, _ | _, _, .tanh .., h, _ | _, _, .sin .., h, _ | _, _, .cos .., h, _ | _, _, .tan .., h, _ | _, _, .atan .., h, _
  | _, _, .cosh .., h, _ | _, _, .sinh .., h, _ | _, _, .erf .., h, _ | _, _, .minPosInf .., h, _ | _, _, .max2 .., h, _ | _, _, .maximumFloat .., h, _
  | _, _, .pow .., h, _ | _, _, .libdevicePowi .., h, _ | _, _, .ite .., h, _ | _, _, .reduceMin .., h, _ | _, _, .reduceMax .., h, _ | _, _, .reduceMaxNat .., h, _
  | _, _, .reduceMaxInt .., h, _ | _, _, .reduceSum .., h, _ | _, _, .reduceSumBool .., h, _ | _, _, .reduceSumTyped .., h, _ | _, _, .reduceMaxTyped .., h, _ | _, _, .scan .., h, _
  | _, _, .argMax .., h, _ | _, _, .argMaxInt .., h, _ | _, _, .indexedMaxValue .., h, _ | _, _, .argMaxTyped .., h, _ | _, _, .argMin .., h, _ | _, _, .sort .., h, _
  | _, _, .dot .., h, _ | _, _, .dotTyped .., h, _ | _, _, .dotAcc .., h, _ | _, _, .dotInt .., h, _ | _, _, .transpose .., h, _ | _, _, .reshape .., h, _
  | _, _, .remap .., h, _ | _, _, .join .., h, _ | _, _, .split .., h, _ | _, _, .ptrSub .., h, _ | _, _, .makeBlockPtr .., h, _ | _, _, .makeBlockPtrDyn .., h, _
  | _, _, .makeBlockPtrDynOffsets .., h, _ | _, _, .makeBlockPtrDynMetadata .., h, _ | _, _, .advanceBlockPtr .., h, _ | _, _, .advanceBlockPtrDyn .., h, _ | _, _, .load .., h, _ | _, _, .natToReal .., h, _
  | _, _, .intToReal .., h, _ | _, _, .minimumFloat .., h, _ => Bool.noConfusion h

theorem stmtsFoot_of_pure (code : List Stmt) (h : code.all pureStmt = Bool.true) :
    ∀ b, stmtsFoot code b = (∅, ∅) := by
  induction code with
  | nil => simp [stmtsFoot]
  | cons hd tl ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    have hhd (s : BlockState) : stmtFoot hd s = (∅, ∅) := by
      cases hd <;> simp_all [pureStmt, stmtFoot, opReads_of_pureOp]
    intro b
    rw [stmtsFoot, hhd]
    cases stepStmt hd b <;> simp [ih h.2, Foot.seq]

/-! ### Structural preservation of `RingRegsAt` -/

/-- The 11 ring-consumer scalar arguments fixed by `setRingRegs`. -/
def ringRegNames : List RegName :=
  ["n_chunk", "num_ranks", "N_per_chunk", "stride_n", "stride_m", "M", "N",
   "segment", "thread_idx", "npid", "peer"]

/-- The 10 ring-consumer scalar arguments other than `npid` (preserved across
`reduce_topk_non_tma_kernel`, whose local `npid = tl.num_programs(0)` is restored by
`restoreNpidStmt`). -/
def ringRegNamesNoNpid : List RegName :=
  ["n_chunk", "num_ranks", "N_per_chunk", "stride_n", "stride_m", "M", "N",
   "segment", "thread_idx", "peer"]

private theorem setReg_ne {b : BlockState} {n : RegName} {dt : TileDType} {sh : TileShape}
    {v : Tile dt sh} {dt' : TileDType} {sh' : TileShape} {n' : RegName} (h : n' ≠ n) :
    (b.setReg n dt sh v).regs dt' sh' n' = b.regs dt' sh' n' := by
  simp [BlockState.setReg, h]

private theorem setReg_eq_none {b : BlockState} {n : RegName} {dt : TileDType} {sh : TileShape}
    {v : Tile dt sh} {dt' : TileDType} {sh' : TileShape} (h : dt' ≠ dt ∨ sh' ≠ sh) :
    (b.setReg n dt sh v).regs dt' sh' n = none := by
  unfold BlockState.setReg
  dsimp only
  rw [dif_pos rfl]
  rcases h with hd | hs
  · rw [dif_neg hd]
  · by_cases hd : dt' = dt
    · rw [dif_pos hd, dif_neg hs]
    · rw [dif_neg hd]

private theorem setRingRegs_none (r pid seg : Nat) (b : BlockState) {dt : TileDType} {sh : TileShape}
    (hds : dt ≠ .int ∨ sh ≠ []) {m : RegName} (hm : m ∈ ringRegNames) :
    (setRingRegs r pid seg b).regs dt sh m = none := by
  simp only [ringRegNames, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    unfold setRingRegs
    dsimp only
    repeat (first | exact setReg_eq_none hds | rw [setReg_ne (by decide)])

theorem ringRegsAt_of_fields {r pid seg : Nat} {b : BlockState}
    (hnone : ∀ dt sh, (dt ≠ .int ∨ sh ≠ []) → ∀ n ∈ ringRegNames, b.regs dt sh n = none)
    (h1 : b.regs .int [] "n_chunk" = some (Tile.scalar 0))
    (h2 : b.regs .int [] "num_ranks" = some (Tile.scalar 2))
    (h3 : b.regs .int [] "N_per_chunk" = some (Tile.scalar 1))
    (h4 : b.regs .int [] "stride_n" = some (Tile.scalar 1))
    (h5 : b.regs .int [] "stride_m" = some (Tile.scalar 1))
    (h6 : b.regs .int [] "M" = some (Tile.scalar 1))
    (h7 : b.regs .int [] "N" = some (Tile.scalar 1))
    (h8 : b.regs .int [] "segment" = some (Tile.scalar (seg : Int)))
    (h9 : b.regs .int [] "thread_idx" = some (Tile.scalar 0))
    (h10 : b.regs .int [] "npid" = some (Tile.scalar 2))
    (h11 : b.regs .int [] "peer" = some (Tile.scalar (peerOf r : Int)))
    (hp : b.pids = DistState.programIds [pid])
    (hn : b.numPids = fun _ => 2) : RingRegsAt r pid seg b := by
  apply BlockState.ext
  · intro _ _; rfl
  · intro dt sh name
    by_cases hmem : name ∈ ringRegNames
    · by_cases hds : dt = .int ∧ sh = []
      · rcases hds with ⟨rfl, rfl⟩
        simp only [ringRegNames, List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · simpa [setRingRegs, BlockState.setReg] using h1
        · simpa [setRingRegs, BlockState.setReg] using h2
        · simpa [setRingRegs, BlockState.setReg] using h3
        · simpa [setRingRegs, BlockState.setReg] using h4
        · simpa [setRingRegs, BlockState.setReg] using h5
        · simpa [setRingRegs, BlockState.setReg] using h6
        · simpa [setRingRegs, BlockState.setReg] using h7
        · simpa [setRingRegs, BlockState.setReg] using h8
        · simpa [setRingRegs, BlockState.setReg] using h9
        · simpa [setRingRegs, BlockState.setReg] using h10
        · simpa [setRingRegs, BlockState.setReg] using h11
      · have hne : dt ≠ .int ∨ sh ≠ [] := by
          by_cases hd : dt = .int
          · exact .inr (fun hs => hds ⟨hd, hs⟩)
          · exact .inl hd
        rw [hnone dt sh hne name hmem, setRingRegs_none r pid seg b hne hmem]
    · simp only [ringRegNames, List.mem_cons, List.not_mem_nil, or_false, not_or] at hmem
      obtain ⟨e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11⟩ := hmem
      simp [setRingRegs, BlockState.setReg, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11]
  · intro ax; rw [hp]; rfl
  · intro _ _; rfl
  · intro ax; rw [hn]; rfl

theorem ringRegsAt_setRingRegs (r pid seg : Nat) (b : BlockState) :
    RingRegsAt r pid seg (setRingRegs r pid seg b) :=
  ringRegsAt_of_fields (fun _ _ hds _ hm => setRingRegs_none r pid seg b hds hm)
    rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl

theorem ringRegsAt_setReg_other {r pid seg : Nat} {b : BlockState} (h : RingRegsAt r pid seg b)
    {n : RegName} (hn : n ∉ ringRegNames) {dt : TileDType} {sh : TileShape} (v : Tile dt sh) :
    RingRegsAt r pid seg (b.setReg n dt sh v) := by
  have hne : ∀ m ∈ ringRegNames, m ≠ n := fun m hm e => hn (e ▸ hm)
  refine ringRegsAt_of_fields (fun dt' sh' hds m hm => ?_) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · rw [setReg_ne (hne m hm), h]; exact setRingRegs_none r pid seg b hds hm
  all_goals try (rw [setReg_ne (hne _ (by decide)), h]; rfl)
  · rw [h]; rfl
  · rw [h]; rfl

theorem ringRegsAt_setSegment {r pid seg seg' : Nat} {b : BlockState} (h : RingRegsAt r pid seg b) :
    RingRegsAt r pid seg' (b.setReg "segment" .int [] (Tile.scalar (seg' : Int))) := by
  refine ringRegsAt_of_fields (fun dt' sh' hds m hm => ?_) ?_ ?_ ?_ ?_ ?_ ?_ ?_ rfl ?_ ?_ ?_ ?_ ?_
  · by_cases e : m = "segment"
    · subst e; exact setReg_eq_none hds
    · rw [setReg_ne e, h]; exact setRingRegs_none r pid seg b hds hm
  all_goals try (rw [setReg_ne (by decide), h]; rfl)
  · rw [h]; rfl
  · rw [h]; rfl

/-- `b` agrees with `setRingRegs r pid seg` on all 10 registers other than `npid`, plus
`pids` and `numPids`. -/
def RingRegsNoNpid (r pid seg : Nat) (b : BlockState) : Prop :=
  (∀ dt sh, (dt ≠ .int ∨ sh ≠ []) → ∀ n ∈ ringRegNamesNoNpid, b.regs dt sh n = none) ∧
  b.regs .int [] "n_chunk" = some (Tile.scalar 0) ∧
  b.regs .int [] "num_ranks" = some (Tile.scalar 2) ∧
  b.regs .int [] "N_per_chunk" = some (Tile.scalar 1) ∧
  b.regs .int [] "stride_n" = some (Tile.scalar 1) ∧
  b.regs .int [] "stride_m" = some (Tile.scalar 1) ∧
  b.regs .int [] "M" = some (Tile.scalar 1) ∧
  b.regs .int [] "N" = some (Tile.scalar 1) ∧
  b.regs .int [] "segment" = some (Tile.scalar (seg : Int)) ∧
  b.regs .int [] "thread_idx" = some (Tile.scalar 0) ∧
  b.regs .int [] "peer" = some (Tile.scalar (peerOf r : Int)) ∧
  b.pids = DistState.programIds [pid] ∧
  b.numPids = fun _ => 2

theorem ringRegsNoNpid_of_at {r pid seg : Nat} {b : BlockState} (h : RingRegsAt r pid seg b) :
    RingRegsNoNpid r pid seg b := by
  rw [h]
  refine ⟨fun dt sh hds m hm => setRingRegs_none r pid seg b hds (by
    simp only [ringRegNamesNoNpid, ringRegNames, List.mem_cons, List.not_mem_nil, or_false] at hm ⊢
    tauto), rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem ringRegsAt_of_noNpid_setNpid {r pid seg : Nat} {b : BlockState} (h : RingRegsNoNpid r pid seg b) :
    RingRegsAt r pid seg (b.setReg "npid" .int [] (Tile.scalar 2)) := by
  obtain ⟨hnone, h1, h2, h3, h4, h5, h6, h7, h8, h9, h11, hp, hn⟩ := h
  refine ringRegsAt_of_fields ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ rfl ?_ hp hn
  · intro dt sh hds m hm
    by_cases e : m = "npid"
    · subst e; exact setReg_eq_none hds
    · rw [setReg_ne e]
      exact hnone dt sh hds m (by
        simp only [ringRegNames, ringRegNamesNoNpid, List.mem_cons, List.not_mem_nil, or_false] at hm ⊢
        tauto)
  all_goals rw [setReg_ne (by decide)]; assumption

private theorem ringRegsNoNpid_setReg {r pid seg : Nat} {b : BlockState} (h : RingRegsNoNpid r pid seg b)
    {n : RegName} (hn : n ∉ ringRegNamesNoNpid) {dt : TileDType} {sh : TileShape} (v : Tile dt sh) :
    RingRegsNoNpid r pid seg (b.setReg n dt sh v) := by
  have hne : ∀ m ∈ ringRegNamesNoNpid, m ≠ n := fun m hm e => hn (e ▸ hm)
  obtain ⟨hnone, h1, h2, h3, h4, h5, h6, h7, h8, h9, h11, hp, hn'⟩ := h
  refine ⟨fun dt' sh' hds m hm => by rw [setReg_ne (hne m hm)]; exact hnone dt' sh' hds m hm,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hp, hn'⟩
  all_goals rw [setReg_ne (hne _ (by decide))]; assumption

private theorem ringRegsNoNpid_writeMem {r pid seg : Nat} {b : BlockState} (h : RingRegsNoNpid r pid seg b)
    (d : TileDType) (reg : RegionName) (off : Nat) (v : TileCarrier d) :
    RingRegsNoNpid r pid seg (b.writeMemTyped d reg off v) := by
  unfold BlockState.writeMemTyped
  cases d <;> exact h

private theorem not_mem_of_not_contains {l : List RegName} {n : RegName}
    (h : (!l.contains n) = Bool.true) : n ∉ l := by
  intro hm
  have hc : l.contains n = Bool.true := List.contains_iff_mem.mpr hm
  rw [hc] at h; cases h

/-- Pure assignment to a register outside `ringRegNames`. -/
def isPureOther : Stmt → Bool
  | .assign _ _ n e => !(ringRegNames.contains n) && pureOp e
  | _ => Bool.false

/-- Either `setSegmentStmt seg` or a pure assignment outside `ringRegNames`. -/
def isPureOrSeg (seg : Nat) : Stmt → Bool
  | .assign .int [] "segment" (.constInt k) => k == (seg : Int)
  | st => isPureOther st

def isSetSeg (seg : Nat) : Stmt → Bool
  | .assign .int [] "segment" (.constInt k) => k == (seg : Int)
  | _ => Bool.false

theorem pureStmt_of_isPureOther {st : Stmt} (h : isPureOther st = Bool.true) : pureStmt st = Bool.true := by
  cases st with
  | assign _ _ _ e => exact (Bool.and_eq_true_iff.mp h).2
  | _ => cases h

theorem pureStmt_of_isPureOrSeg {seg : Nat} {st : Stmt} (h : isPureOrSeg seg st = Bool.true) :
    pureStmt st = Bool.true := by
  unfold isPureOrSeg at h
  split at h
  · rfl
  · exact pureStmt_of_isPureOther h

theorem stepStmt_pureOther {r pid seg : Nat} {st : Stmt} {b b' : BlockState}
    (hs : isPureOther st = Bool.true) (hb : RingRegsAt r pid seg b) (h : stepStmt st b = some b') :
    RingRegsAt r pid seg b' := by
  cases st with
  | assign d sh n e =>
    obtain ⟨hn, -⟩ := Bool.and_eq_true_iff.mp hs
    rw [stepStmt] at h
    simp only [bind, Option.bind_eq_some_iff, Option.some.injEq] at h
    obtain ⟨v, -, rfl⟩ := h
    exact ringRegsAt_setReg_other hb (not_mem_of_not_contains hn) v
  | _ => simp [isPureOther] at hs

theorem stepStmts_pureOther {r pid seg : Nat} {code : List Stmt} {b b' : BlockState}
    (hs : code.all isPureOther = Bool.true) (hb : RingRegsAt r pid seg b) (h : stepStmts code b = some b') :
    RingRegsAt r pid seg b' := by
  induction code generalizing b with
  | nil => rw [stepStmts.nil] at h; cases h; exact hb
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hs
    cases hst : stepStmt st b with
    | none => rw [stepStmts.cons_none hst] at h; cases h
    | some t =>
      rw [stepStmts.cons_some hst] at h
      exact ih hs.2 (stepStmt_pureOther hs.1 hb hst) h

theorem stepStmt_pureOrSeg {r pid seg seg' : Nat} {st : Stmt} {b b' : BlockState}
    (hs : isPureOrSeg seg' st = Bool.true) (hb : RingRegsAt r pid seg b) (h : stepStmt st b = some b') :
    (isSetSeg seg' st = Bool.true ∧ RingRegsAt r pid seg' b') ∨
    (isSetSeg seg' st = Bool.false ∧ RingRegsAt r pid seg b') := by
  cases hseg : isSetSeg seg' st
  · right; refine ⟨rfl, ?_⟩
    have ho : isPureOther st = Bool.true := by
      unfold isPureOrSeg at hs
      split at hs
      · rename_i k
        simp [isSetSeg] at hseg
        simp [hseg] at hs
      · exact hs
    exact stepStmt_pureOther ho hb h
  · left; refine ⟨rfl, ?_⟩
    unfold isSetSeg at hseg
    split at hseg
    · rename_i k
      have hk : k = (seg' : Int) := beq_iff_eq.mp hseg
      subst hk
      rw [stepStmt] at h
      simp only [evalOp, bind, Option.bind, Option.some.injEq] at h
      subst h
      exact ringRegsAt_setSegment hb
    · cases hseg

theorem stepStmts_pureOrSeg {r pid seg seg' : Nat} {code : List Stmt} {b b' : BlockState}
    (hs : code.all (isPureOrSeg seg') = Bool.true) (hany : code.any (isSetSeg seg') = Bool.true)
    (hb : RingRegsAt r pid seg b) (h : stepStmts code b = some b') :
    RingRegsAt r pid seg' b' := by
  induction code generalizing b seg with
  | nil => cases hany
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hs
    simp only [List.any_cons, Bool.or_eq_true] at hany
    cases hst : stepStmt st b with
    | none => rw [stepStmts.cons_none hst] at h; cases h
    | some t =>
      rw [stepStmts.cons_some hst] at h
      rcases stepStmt_pureOrSeg hs.1 hb hst with ⟨-, ht⟩ | ⟨hf, ht⟩
      · -- already at seg', rest preserves seg'
        have keep : ∀ (l : List Stmt) (x y : BlockState), l.all (isPureOrSeg seg') = Bool.true →
            RingRegsAt r pid seg' x → stepStmts l x = some y → RingRegsAt r pid seg' y := by
          intro l
          induction l with
          | nil => intro x y _ hx he; rw [stepStmts.nil] at he; cases he; exact hx
          | cons s0 rs ihr =>
            intro x y hall hx he
            simp only [List.all_cons, Bool.and_eq_true] at hall
            cases hs0 : stepStmt s0 x with
            | none => rw [stepStmts.cons_none hs0] at he; cases he
            | some u =>
              rw [stepStmts.cons_some hs0] at he
              rcases stepStmt_pureOrSeg hall.1 hx hs0 with ⟨-, hu⟩ | ⟨-, hu⟩ <;> exact ihr u y hall.2 hu he
        exact keep rest t b' hs.2 ht h
      · rcases hany with h1 | h2
        · rw [hf] at h1; cases h1
        · exact ih hs.2 h2 ht h

/-- `Cursor.enter` preserves `RingRegsAt` whenever any bound return register is outside
`ringRegNames`. -/
theorem cursor_enter_ringRegsAt {pc : Cursor} {b e : BlockState} {r pid seg : Nat}
    (hret : (pc.returned.map (fun rl => !(ringRegNames.contains rl.1.name))).getD Bool.true = Bool.true)
    (hb : RingRegsAt r pid seg b) (he : pc.enter b = some e) : RingRegsAt r pid seg e := by
  unfold Cursor.enter at he
  by_cases hinv : pc.invalid
  · simp [hinv] at he
  · simp only [hinv, Bool.not_false, guard, pure, ite_true] at he
    cases hr : pc.returned with
    | none => simp [hr] at he; cases he; exact hb
    | some rl =>
      rw [hr] at he hret
      simp only [Option.map_some, Option.getD_some] at hret
      dsimp only [bind, Option.bind] at he
      split at he
      · cases he
      · cases he
        exact ringRegsAt_setReg_other hb (not_mem_of_not_contains hret) _

/-- `r0ComputeBody` and `r1ComputeBody` preserve the 10 protected registers other than `npid`. -/
def safeLeafStmt : Stmt → Bool
  | .assign _ _ n _ => !(ringRegNamesNoNpid.contains n)
  | .store .. => Bool.true
  | _ => Bool.false

def safeMidStmt : Stmt → Bool
  | .forRange idx _ _ _ body => !(ringRegNamesNoNpid.contains idx) && body.all safeLeafStmt
  | st => safeLeafStmt st

def safeTopStmt : Stmt → Bool
  | .forRangeInt idx _ _ _ body => !(ringRegNamesNoNpid.contains idx) && body.all safeMidStmt
  | st => safeMidStmt st

private theorem rLeafStmt_noNpid {r pid seg : Nat} {st : Stmt} {b b' : BlockState}
    (hs : safeLeafStmt st = Bool.true) (hb : RingRegsNoNpid r pid seg b)
    (h : rLeafStmt st b = some b') : RingRegsNoNpid r pid seg b' := by
  cases st with
  | assign d sh n e =>
    simp only [rLeafStmt, rAssign, Option.bind_eq_some_iff, Option.some.injEq] at h
    obtain ⟨v, -, rfl⟩ := h
    exact ringRegsNoNpid_setReg hb (not_mem_of_not_contains hs) v
  | store d sh mem v mask =>
    cases mem with
    | region reg off =>
      cases mask with
      | mask m =>
        simp only [rLeafStmt, Option.bind_eq_some_iff, Option.some.injEq] at h
        obtain ⟨vals, -, act, -, offs, -, rfl⟩ := h
        have fold_pres : ∀ (l : List (TileIndex sh)) (acc : BlockState),
            RingRegsNoNpid r pid seg acc →
            RingRegsNoNpid r pid seg (l.foldl
              (fun acc i => if act i then acc.writeMemTyped d reg (offs.data i) (vals.data i) else acc) acc) := by
          intro l
          induction l with
          | nil => exact fun _ ha => ha
          | cons hd tl ih =>
            intro acc ha
            apply ih
            dsimp only
            by_cases ha' : act hd = Bool.true
            · rw [if_pos ha']; exact ringRegsNoNpid_writeMem ha _ _ _ _
            · rw [if_neg ha']; exact ha
        exact fold_pres _ b hb
      | _ => cases h
    | _ => cases h
  | _ => cases h

private theorem rLeafStmts_noNpid {r pid seg : Nat} {code : List Stmt} {b b' : BlockState}
    (hs : code.all safeLeafStmt = Bool.true) (hb : RingRegsNoNpid r pid seg b)
    (h : rLeafStmts code b = some b') : RingRegsNoNpid r pid seg b' := by
  induction code generalizing b with
  | nil => cases h; exact hb
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hs
    simp only [rLeafStmts, Option.bind_eq_some_iff] at h
    obtain ⟨t, ht, hr⟩ := h
    exact ih hs.2 (rLeafStmt_noNpid hs.1 hb ht) hr

private theorem rMidStmt_noNpid {r pid seg : Nat} {st : Stmt} {b b' : BlockState}
    (hs : safeMidStmt st = Bool.true) (hb : RingRegsNoNpid r pid seg b)
    (h : rMidStmt st b = some b') : RingRegsNoNpid r pid seg b' := by
  cases st with
  | forRange idx a bnd c body =>
    simp only [safeMidStmt, Bool.and_eq_true] at hs
    simp only [rMidStmt] at h
    split at h
    · exact rLeafStmts_noNpid hs.2 (ringRegsNoNpid_setReg hb (not_mem_of_not_contains hs.1) (dt := .nat) (Tile.scalar a)) h
    · cases h
  | _ => exact rLeafStmt_noNpid (by simpa [safeMidStmt] using hs) hb (by simpa [rMidStmt] using h)

private theorem rMidStmts_noNpid {r pid seg : Nat} {code : List Stmt} {b b' : BlockState}
    (hs : code.all safeMidStmt = Bool.true) (hb : RingRegsNoNpid r pid seg b)
    (h : rMidStmts code b = some b') : RingRegsNoNpid r pid seg b' := by
  induction code generalizing b with
  | nil => cases h; exact hb
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hs
    simp only [rMidStmts, Option.bind_eq_some_iff] at h
    obtain ⟨t, ht, hr⟩ := h
    exact ih hs.2 (rMidStmt_noNpid hs.1 hb ht) hr

private theorem rTopStmt_noNpid {r pid seg : Nat} {st : Stmt} {b b' : BlockState}
    (hs : safeTopStmt st = Bool.true) (hb : RingRegsNoNpid r pid seg b)
    (h : rTopStmt st b = some b') : RingRegsNoNpid r pid seg b' := by
  cases st with
  | forRangeInt idx start stop step body =>
    simp only [safeTopStmt, Bool.and_eq_true] at hs
    simp only [rTopStmt, Option.bind_eq_some_iff] at h
    obtain ⟨a, -, bnd, -, c, -, hif⟩ := h
    split at hif
    · cases hif; exact hb
    · split at hif
      · cases hif; exact hb
      · split at hif
        · exact rMidStmts_noNpid hs.2
            (ringRegsNoNpid_setReg hb (not_mem_of_not_contains hs.1) (dt := .int) (Tile.scalar (a.data PUnit.unit))) hif
        · cases hif
  | _ => exact rMidStmt_noNpid (by simpa [safeTopStmt] using hs) hb (by simpa [rTopStmt] using h)

private theorem rStmts_noNpid {r pid seg : Nat} {code : List Stmt} {b b' : BlockState}
    (hs : code.all safeTopStmt = Bool.true) (hb : RingRegsNoNpid r pid seg b)
    (h : rStmts code b = some b') : RingRegsNoNpid r pid seg b' := by
  induction code generalizing b with
  | nil => cases h; exact hb
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hs
    simp only [rStmts, Option.bind_eq_some_iff] at h
    obtain ⟨t, ht, hr⟩ := h
    exact ih hs.2 (rTopStmt_noNpid hs.1 hb ht) hr

theorem r0Compute_safe (r pid : Fin 2) : (bodyCode (r0ComputeBody r pid)).all safeTopStmt = Bool.true := by
  fin_cases r <;> fin_cases pid <;> decide

theorem r1Compute_safe (r : Fin 2) : (bodyCode (r1ComputeBody r)).all safeTopStmt = Bool.true := by
  fin_cases r <;> decide

theorem r0PostState_regs (r pid : Fin 2) (b : BlockState) :
    RingRegsAt r pid (peerOf r) (r0PostState r pid b) := by
  have hok : (rStmts (bodyCode (r0ComputeBody r pid)) (setRingRegs r pid (peerOf r) b)).isSome = Bool.true := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp hok
  have heq : rStmtsT (bodyCode (r0ComputeBody r pid)) (setRingRegs r pid (peerOf r) b) = t :=
    Option.some.inj ((r0Compute_step r pid b).symm.trans (rStmts_sound ht))
  unfold r0PostState
  rw [heq]
  exact ringRegsAt_of_noNpid_setNpid
    (rStmts_noNpid (r0Compute_safe r pid) (ringRegsNoNpid_of_at (ringRegsAt_setRingRegs r pid (peerOf r) b)) ht)

theorem r1PostState_regs (r pid : Fin 2) (b : BlockState) :
    RingRegsAt r pid r (r1PostState r pid b) := by
  have hok : (rStmts (bodyCode (r1ComputeBody r)) (setRingRegs r pid r b)).isSome = Bool.true := by
    fin_cases r <;> fin_cases pid <;> ring_kernel_rfl
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp hok
  have heq : rStmtsT (bodyCode (r1ComputeBody r)) (setRingRegs r pid r b) = t :=
    Option.some.inj ((r1Compute_step r pid b).symm.trans (rStmts_sound ht))
  unfold r1PostState
  rw [heq]
  exact ringRegsAt_of_noNpid_setNpid
    (rStmts_noNpid (r1Compute_safe r) (ringRegsNoNpid_of_at (ringRegsAt_setRingRegs r pid r b)) ht)

/-! ### Kernel-checked purity and return-register safety of all non-compute stages -/

def cutCode (o : Option CutResult) : List Stmt := (o.map (·.evaluated.code)).getD []

theorem ringCursor_ret_safe (r pid : Fin 2) (s : RPC) :
    ((ringCursor r pid s).returned.map (fun rl => !(ringRegNames.contains rl.1.name))).getD Bool.true = Bool.true := by
  fin_cases r <;> fin_cases pid <;> cases s <;> (try rename_i last; cases last) <;> ring_kernel_rfl

theorem code_ready (r pid : Fin 2) (b : BlockState) :
    (cutCode ((ringCursor r pid .ready).prepare (ringArgs r pid) (setRingRegs r pid (peerOf r) b))).all
      isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem code_r0Tail (r pid : Fin 2) (b : BlockState) :
    (cutCode ((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b))).all isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem code_r1Elected (r pid : Fin 2) (b : BlockState) :
    (cutCode (ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b))).all
      isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem code_r0Fence (r pid : Fin 2) (b : BlockState) :
    (cutCode ((ringCursor r pid .r0Fence).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b))).all isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem code_r0Branch_t (r pid : Fin 2) (b : BlockState) :
    (cutCode ((ringCursor r pid (.r0Branch Bool.true)).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b))).all isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem code_r0Branch_f (r pid : Fin 2) (b : BlockState) :
    (cutCode ((ringCursor r pid (.r0Branch Bool.false)).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b))).all (isPureOrSeg r) = Bool.true ∧
    (cutCode ((ringCursor r pid (.r0Branch Bool.false)).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b))).any (isSetSeg r) = Bool.true := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

theorem code_r1Wait (r pid : Fin 2) (b : BlockState) :
    (cutCode ((ringCursor r pid .r1Wait).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b))).all (isPureOrSeg r) = Bool.true ∧
    (cutCode ((ringCursor r pid .r1Wait).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b))).any (isSetSeg r) = Bool.true := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

theorem code_r1PhaseArr (r pid : Fin 2) (b : BlockState) :
    (cutCode ((ringCursor r pid .r1PhaseArr).prepare (ringArgs r pid) b)).all isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem code_r1PhaseWait (r pid : Fin 2) (b : BlockState) :
    (cutCode ((ringCursor r pid .r1PhaseWait).prepare (ringArgs r pid) b)).all isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem code_r1Fence (r pid : Fin 2) (b : BlockState) :
    (cutCode ((ringCursor r pid .r1Fence).prepare (ringArgs r pid)
      (setRingRegs r pid r b))).all isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem code_r1Branch (r pid : Fin 2) (last : Bool) (b : BlockState) :
    (cutCode ((ringCursor r pid (.r1Branch last)).prepare (ringArgs r pid)
      (setRingRegs r pid r b))).all isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> cases last <;> ring_kernel_rfl

theorem code_done (r pid : Fin 2) (b : BlockState) :
    (cutCode ((ringCursor r pid .done).prepare (ringArgs r pid) b)).all isPureOther = Bool.true := by
  fin_cases r <;> fin_cases pid <;> ring_kernel_rfl

theorem tail_enter_id (r pid : Fin 2) (b : BlockState) :
    (r0Tail r).enter b = some b ∧ ringElectedBody.start.enter b = some b := by
  fin_cases r <;> fin_cases pid <;> exact ⟨by ring_kernel_rfl, by ring_kernel_rfl⟩

/-- Pure-other cut preserves `RingRegsAt`. -/
private theorem cut_pres_ringRegsAt {r pid seg : Nat} {pc : Cursor} {b : BlockState} {cut : CutResult}
    (hp : pc.prepare (ringArgs r pid) b = some cut)
    (hret : (pc.returned.map (fun rl => !(ringRegNames.contains rl.1.name))).getD Bool.true = Bool.true)
    (hcode : cut.evaluated.code.all isPureOther = Bool.true)
    (hb : RingRegsAt r pid seg b) : RingRegsAt r pid seg cut.evaluated.state := by
  obtain ⟨e, he⟩ := A2AConsumerGuards.enter_of_prepare hp
  exact stepStmts_pureOther hcode (cursor_enter_ringRegsAt hret hb he) (Cursor.prepare_code_runs hp he)

/-- Pure-or-segment cut transitions `RingRegsAt` from `seg` to `seg'`. -/
private theorem cut_seg_ringRegsAt {r pid seg seg' : Nat} {pc : Cursor} {b : BlockState} {cut : CutResult}
    (hp : pc.prepare (ringArgs r pid) b = some cut)
    (hret : (pc.returned.map (fun rl => !(ringRegNames.contains rl.1.name))).getD Bool.true = Bool.true)
    (hcode : cut.evaluated.code.all (isPureOrSeg seg') = Bool.true)
    (hany : cut.evaluated.code.any (isSetSeg seg') = Bool.true)
    (hb : RingRegsAt r pid seg b) : RingRegsAt r pid seg' cut.evaluated.state := by
  obtain ⟨e, he⟩ := A2AConsumerGuards.enter_of_prepare hp
  exact stepStmts_pureOrSeg hcode hany (cursor_enter_ringRegsAt hret hb he) (Cursor.prepare_code_runs hp he)

/-! ### Stage invariant `Inv` and run invariant `GInv` -/

/-- Stage invariant for ring consumer CTA `(r, pid)`: holds `RingRegsAt r pid (peerOf r)`
throughout round 0 and `RingRegsAt r pid r` throughout round 1. -/
def ringInv (r pid : Nat) : RPC → BlockState → Prop
  | .ready, b => RingRegsAt r pid (peerOf r) b
  | .r0ComputePub, b => RingRegsAt r pid (peerOf r) b
  | .r0Fence, b => RingRegsAt r pid (peerOf r) b
  | .r0Branch _, b => RingRegsAt r pid (peerOf r) b
  | .r1Wait, b => RingRegsAt r pid (peerOf r) b
  | .r1PhaseArr, b => RingRegsAt r pid r b
  | .r1PhaseWait, b => RingRegsAt r pid r b
  | .r1ComputePub, b => RingRegsAt r pid r b
  | .r1Fence, b => RingRegsAt r pid r b
  | .r1Branch _, b => RingRegsAt r pid r b
  | .done, _ => True
  | .stuck, _ => False

theorem ringInv_memFree (r pid : Nat) (s : RPC) : MemFree (ringInv r pid s) := by
  intro b m g
  cases s with
  | ready | r0ComputePub | r0Fence | r0Branch _ | r1Wait => exact ringRegsAt_memFree r pid (peerOf r) b m g
  | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ => exact ringRegsAt_memFree r pid r b m g
  | done => trivial
  | stuck => exact g

theorem ringInv_guard {r pid : Nat} {s : RPC} {b : BlockState} (h : ringInv r pid s b) :
    ringGuard r pid s b := by
  cases s with
  | ready | r0ComputePub | r0Fence | r0Branch _ | r1Wait | r1ComputePub | r1Fence | r1Branch _ => exact h
  | r1PhaseArr | r1PhaseWait | done => trivial
  | stuck => exact h

/-- Combined stage invariant for all 8 launched agents. -/
def Inv (keep : Bool) : Who → PC → BlockState → Prop
  | .ring r pid, .ring s, b => ringInv r pid s b
  | .prod r j, .prod s, b => prodGuard keep r j s b
  | _, _, _ => False

theorem inv_memFree (keep : Bool) (x : Who) (p : PC) : MemFree (Inv keep x p) := by
  cases x <;> cases p
  · exact ringInv_memFree _ _ _
  · exact fun _ _ g => g
  · exact fun _ _ g => g
  · exact prodGuard_memFree _ _ _ _

theorem inv_guard {keep : Bool} {x : Who} {p : PC} {b : BlockState} (g : Inv keep x p b) :
    (stagesOf keep x).guard p b := by
  cases x <;> cases p
  · exact ringInv_guard g
  · exact g.elim
  · exact g.elim
  · exact g

/-- Whether a `PC` is one of the two unexpected-RMW `stuck` stages (excluded in
`RingConsumerCounter`). -/
def IsStuck : PC → Prop
  | .ring .stuck => True
  | .prod .stuck => True
  | _ => False

theorem not_guard_of_stuck (keep : Bool) (x : Who) {p : PC} (hs : IsStuck p) (b : BlockState) :
    ¬ (stagesOf keep x).guard p b := by
  cases x <;> cases p
  · rename_i s; cases s <;> simp [IsStuck, stagesOf, ringPC, localStages, ringGuard] at hs ⊢
  · simp [stagesOf, ringPC, localStages]
  · simp [stagesOf, prodPC, localStages]
  · rename_i s; cases s <;> simp [IsStuck, stagesOf, prodPC, localStages, prodGuard] at hs ⊢

/-- After the segment of stage `p`, the agent satisfies `Inv` for every non-`stuck`
continuation `cont p vs`. -/
theorem inv_next (keep : Bool) (x : Who) (p : PC) {σ σ' : DistState}
    (hI : Inv keep x p (σ.view x.agent))
    (hrun : ((stagesOf keep x).program.segment p).run σ = some σ')
    (hg : (grpOf keep x p).isSome) (vs : List (Option MemCell))
    (hns : ¬ IsStuck ((stagesOf keep x).cont p vs)) :
    Inv keep x ((stagesOf keep x).cont p vs) (σ'.view x.agent) := by
  have hb : ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).run σ = some σ' := by
    have hgd := inv_guard hI
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    rw [← hag] at hgd
    simpa [Stages.program, hgd] using hrun
  cases x <;> cases p <;> try exact hI.elim
  case ring.ring r pid s =>
    obtain ⟨cut, hp, hv⟩ := A2AConsumerGuards.run_view (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl hb
    change (ringCursor r pid s).prepare (ringArgs r pid) (σ.view (ringAgent r pid)) = some cut at hp
    change σ'.view (ringAgent r pid) = _ at hv
    change ringInv r pid (ringCont s vs) (σ'.view (ringAgent r pid))
    change ringInv r pid s (σ.view (ringAgent r pid)) at hI
    have hns' : ringCont s vs ≠ .stuck := fun h => hns (by simp [stagesOf, ringPC, localStages, h, IsStuck])
    generalize σ.view (ringAgent r pid) = b at hI hp
    rw [hv]
    cases s with
    | ready =>
      have hc := code_ready r pid b
      rw [hI] at hp
      rw [hp] at hc
      exact cut_pres_ringRegsAt hp (ringCursor_ret_safe r pid .ready) hc (ringRegsAt_setRingRegs r pid (peerOf r) b)
    | r0ComputePub =>
      rw [hI] at hp
      have hfull := r0Cursor_prepare_full r pid b
      rw [show r0Cursor r pid = ringCursor r pid .r0ComputePub from rfl, hp] at hfull
      cases ht : (r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b) with
      | none => rw [ht] at hfull; simp at hfull
      | some cut2 =>
        rw [ht] at hfull
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hfull
        have hst : cut.evaluated.state = cut2.evaluated.state := hfull.1
        have hc2 := code_r0Tail r pid b
        rw [ht] at hc2
        have hregs : RingRegsAt r pid (peerOf r) cut.evaluated.state := by
          rw [hst]
          exact stepStmts_pureOther hc2 (r0PostState_regs r pid b)
            (Cursor.prepare_code_runs ht (tail_enter_id r pid _).1)
        have hc : ringCont .r0ComputePub vs = .r0Branch Bool.false ∨
            ringCont .r0ComputePub vs = .r0Fence := by
          by_cases h0 : vs = [some (lastVal Bool.false)]
          · exact .inl (by simp [ringCont, h0])
          by_cases h1 : vs = [some (lastVal Bool.true)]
          · exact .inr (by simp [ringCont, h1, lastVal_ne])
          exact (hns' (by simp [ringCont, h0, h1])).elim
        rcases hc with hc | hc <;> rw [hc] <;> exact hregs
    | r0Fence =>
      have hc := code_r0Fence r pid b
      rw [hI] at hp
      rw [hp] at hc
      exact cut_pres_ringRegsAt hp (ringCursor_ret_safe r pid .r0Fence) hc
        (ringRegsAt_setRingRegs r pid (peerOf r) b)
    | r0Branch last =>
      cases last
      · have ⟨hc, ha⟩ := code_r0Branch_f r pid b
        rw [hI] at hp
        rw [hp] at hc ha
        exact cut_seg_ringRegsAt hp (ringCursor_ret_safe r pid (.r0Branch Bool.false)) hc ha
          (ringRegsAt_setRingRegs r pid (peerOf r) b)
      · have hc := code_r0Branch_t r pid b
        rw [hI] at hp
        rw [hp] at hc
        exact cut_pres_ringRegsAt hp (ringCursor_ret_safe r pid (.r0Branch Bool.true)) hc
          (ringRegsAt_setRingRegs r pid (peerOf r) b)
    | r1Wait =>
      have ⟨hc, ha⟩ := code_r1Wait r pid b
      rw [hI] at hp
      rw [hp] at hc ha
      exact cut_seg_ringRegsAt hp (ringCursor_ret_safe r pid .r1Wait) hc ha
        (ringRegsAt_setRingRegs r pid (peerOf r) b)
    | r1PhaseArr =>
      have hc := code_r1PhaseArr r pid b
      rw [hp] at hc
      exact cut_pres_ringRegsAt hp (ringCursor_ret_safe r pid .r1PhaseArr) hc hI
    | r1PhaseWait =>
      have hc := code_r1PhaseWait r pid b
      rw [hp] at hc
      exact cut_pres_ringRegsAt hp (ringCursor_ret_safe r pid .r1PhaseWait) hc hI
    | r1ComputePub =>
      rw [hI] at hp
      have hfull := r1Cursor_prepare_full r pid b
      rw [show r1Cursor r = ringCursor r pid .r1ComputePub from rfl, hp] at hfull
      cases ht : ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b) with
      | none => rw [ht] at hfull; simp at hfull
      | some cut2 =>
        rw [ht] at hfull
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hfull
        have hst : cut.evaluated.state = cut2.evaluated.state := hfull.1
        have hc2 := code_r1Elected r pid b
        rw [ht] at hc2
        have hregs : RingRegsAt r pid r cut.evaluated.state := by
          rw [hst]
          exact stepStmts_pureOther hc2 (r1PostState_regs r pid b)
            (Cursor.prepare_code_runs ht (tail_enter_id r pid _).2)
        have hc : ringCont .r1ComputePub vs = .r1Branch Bool.false ∨
            ringCont .r1ComputePub vs = .r1Fence := by
          by_cases h0 : vs = [some (lastVal Bool.false)]
          · exact .inl (by simp [ringCont, h0])
          by_cases h1 : vs = [some (lastVal Bool.true)]
          · exact .inr (by simp [ringCont, h1, lastVal_ne])
          exact (hns' (by simp [ringCont, h0, h1])).elim
        rcases hc with hc | hc <;> rw [hc] <;> exact hregs
    | r1Fence =>
      have hc := code_r1Fence r pid b
      rw [hI] at hp
      rw [hp] at hc
      exact cut_pres_ringRegsAt hp (ringCursor_ret_safe r pid .r1Fence) hc
        (ringRegsAt_setRingRegs r pid r b)
    | r1Branch last =>
      cases last
      · simp [grpOf, ringGroup] at hg
      · trivial
    | done => simp [grpOf, ringGroup] at hg
    | stuck => exact hI.elim
  case prod.prod r j s =>
    obtain ⟨cut, hp, hv⟩ := A2AConsumerGuards.run_view (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl hb
    change (prodCursor keep r j s).prepare (prodArgs r j) (σ.view (prodAgent r j)) = some cut at hp
    change σ'.view (prodAgent r j) = _ at hv
    change prodGuard keep r j (prodCont s vs) (σ'.view (prodAgent r j))
    change prodGuard keep r j s (σ.view (prodAgent r j)) at hI
    have hns' : prodCont s vs ≠ .stuck := fun h => hns (by simp [stagesOf, prodPC, localStages, h, IsStuck])
    generalize σ.view (prodAgent r j) = b at hI hp
    rw [hv]
    have G := prod_groups keep r j
    cases s with
    | start =>
      change b = _ at hI
      have hc : prodCont .start vs = .rmw Bool.false ∨ prodCont .start vs = .rmw Bool.true := by
        by_cases h0 : vs = [some (lastVal Bool.false)]
        · exact .inl (by simp [prodCont, h0])
        by_cases h1 : vs = [some (lastVal Bool.true)]
        · exact .inr (by simp [prodCont, h1, lastVal_ne])
        exact (hns' (by simp [prodCont, h0, h1])).elim
      have e0 : st0 keep r j b.mem = cut.evaluated.state := by
        rw [A2AConsumerGuards.state_of_prepare hp]; unfold st0; rw [← hI]; rfl
      rcases hc with hc | hc <;> rw [hc] <;> exact ⟨b.mem, by rw [e0]⟩
    | rmw last =>
      cases last
      · simp [grpOf, G.2.2.1] at hg
      · obtain ⟨m₀, hI⟩ := hI
        rw [hI] at hp
        have h := prodFacts_all keep r j m₀ b.mem
        unfold ProdFacts at h
        refine ⟨m₀, ?_⟩
        rw [A2AConsumerGuards.state_of_prepare hp]
        exact h.2.2.1
    | ready => simp [grpOf, G.2.2.2.1] at hg
    | stuck => exact hI.elim

/-- Reachability invariant for stage guards on `RingConsumerSound.launch`. -/
def GInv (keep : Bool) (s : Config PC) : Prop :=
  ∀ x : Who, match s.pc x.agent with
    | none => True
    | some (.ready p) => Inv keep x p (s.mem.view x.agent) ∨ IsStuck p
    | some (.waiting h t k) => ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ vs, ¬ IsStuck ((stagesOf keep x).cont p vs) → Inv keep x ((stagesOf keep x).cont p vs) (s.mem.view x.agent)

private theorem clause_sameLocal (keep : Bool) (x : Who) (c : Option (Cursor PC)) {σ τ : DistState}
    (h : DistState.SameLocal x.agent σ τ) :
    (match c with
      | none => True
      | some (.ready p) => Inv keep x p (σ.view x.agent) ∨ IsStuck p
      | some (.waiting h t k) => ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
          ∀ vs, ¬ IsStuck ((stagesOf keep x).cont p vs) → Inv keep x ((stagesOf keep x).cont p vs) (σ.view x.agent)) →
    (match c with
      | none => True
      | some (.ready p) => Inv keep x p (τ.view x.agent) ∨ IsStuck p
      | some (.waiting h t k) => ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
          ∀ vs, ¬ IsStuck ((stagesOf keep x).cont p vs) → Inv keep x ((stagesOf keep x).cont p vs) (τ.view x.agent)) := by
  rcases c with _ | _ | ⟨h', t', k'⟩
  · exact id
  · rintro (g | g)
    · exact .inl ((inv_memFree keep x _).sameLocal h g)
    · exact .inr g
  · rintro ⟨p, hg, hk, hI⟩
    exact ⟨p, hg, hk, fun vs hs => (inv_memFree keep x _).sameLocal h (hI vs hs)⟩

theorem fireGroup_sameLocal {l : Launch PC} {a : Agent} {m final : Machine} {xs : List Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a m xs final vs) (y : Agent)
    {G : BlockState → Prop} (hG : MemFree G) (h0 : G (m.mem.view y)) : G (final.mem.view y) := by
  induction g with
  | nil => exact h0
  | cons _ _ _ fire _ ih =>
    apply ih
    cases fire with
    | load => exact h0
    | store => exact hG.sameLocal (l.cells.local_frame _ _ _ _) h0
    | update => exact hG.sameLocal (l.cells.local_frame _ _ _ _) h0
    | fence => exact h0
    | wait => exact h0
    | bump a b old _ =>
      unfold bumpMem
      split
      · exact hG.sameLocal (l.cells.local_frame _ _ _ _) h0
      · exact h0
    | discardAdd => exact hG.sameLocal (l.cells.local_frame _ _ _ _) h0
    | initiate => exact h0

theorem ginv_init (keep : Bool) (w : CellWrites) (init : DistState)
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) :
    GInv keep ((launch keep w).initial init) := by
  intro x
  simp only [Launch.initial, launch, who?_agent, Option.map_some]
  exact .inl (hstart x)

theorem ginv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice} (hu : UInv keep w s)
    (hi : GInv keep s) (st : step (launch keep w) s ch u) : GInv keep u := by
  obtain ⟨_, hdom, hpend, _, _⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hi x
    rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := by
      rcases hx with hx | hs
      · exact hx
      · have ng := not_guard_of_stuck keep x hs (s.mem.view (stagesOf keep x).agent)
        rw [launch_program, (Stages.Exact.not_guard ng).1] at success
        cases success
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have g : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by
      rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem g
    rw [launch_program] at success
    have hfp := ((stagesOf_good keep x).footprints p).confined _ _ success
    obtain ⟨B, hB⟩ := hfp.1
    intro y
    by_cases hyx : y = x
    · subst hyx
      dsimp only; rw [Function.update_self, hnx]
      cases hg : grpOf keep y p with
      | none => simp [fixedNext, Next.cursor]
      | some ht =>
        obtain ⟨h, t⟩ := ht
        simp only [fixedNext, Next.cursor]
        exact ⟨p, hg, rfl, fun vs hs => inv_next keep y p hI success (by simp [hg]) vs hs⟩
    · have hne : y.agent ≠ x.agent := fun h => hyx (Who.agent_inj h)
      dsimp only; rw [Function.update_of_ne hne]
      have hsl : DistState.SameLocal y.agent s.mem mem := by
        rw [hB]; exact DistState.sameLocal_setView_ne _
          (by rw [show ((stagesOf keep x).program.segment p).agent = x.agent from hag]; exact hne) B
      exact clause_sameLocal keep y _ hsl (hi y)
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hi x
    rw [atPC] at hx
    obtain ⟨p, _, rfl, hI⟩ := hx
    intro y
    by_cases hyx : y = x
    · subst hyx
      change match Function.update s.pc y.agent _ y.agent with
        | none => True
        | some (.ready p) => _ | some (.waiting h t k) => _
      rw [Function.update_self]
      by_cases hs : IsStuck ((stagesOf keep y).cont p vs)
      · exact .inr hs
      · exact .inl (fireGroup_sameLocal events y.agent (inv_memFree keep y _) (hI vs hs))
    · have hne : y.agent ≠ x.agent := fun h => hyx (Who.agent_inj h)
      change match Function.update s.pc x.agent _ y.agent with
        | none => True
        | some (.ready p) => _ | some (.waiting h t k) => _
      rw [Function.update_of_ne hne]
      have hy := hi y
      revert hy
      rcases s.pc y.agent with _ | ⟨q⟩ | ⟨h', t', k'⟩
      · exact id
      · rintro (g | g)
        · exact .inl (fireGroup_sameLocal events y.agent (inv_memFree keep y _) g)
        · exact .inr g
      · rintro ⟨q, hg, hk, hq⟩
        exact ⟨q, hg, hk, fun vs hs => fireGroup_sameLocal events y.agent (inv_memFree keep y _) (hq vs hs)⟩
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

theorem ginv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : GInv keep f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → GInv keep s → GInv keep f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ h => h
    | cons st _ ih => exact fun hu hg => ih (uinv_step hu st) (ginv_step hu hg st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart)

#axiomsClean r0PostState_regs
#axiomsClean r1PostState_regs
#axiomsClean inv_next
#axiomsClean ginv_run
#print_trust_assumptions ginv_run

end
end VeriTile.Bench.MoeReduceRS.RingConsumerGuards
