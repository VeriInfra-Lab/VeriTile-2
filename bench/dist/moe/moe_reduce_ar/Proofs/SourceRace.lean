import bench.dist.moe.moe_reduce_ar.Kernels
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Transcription-derived negative example for `reduce_topk_allreduce_kernel`
(`moe_reduce_ar.py:563-642`, `#188`).

Unlike `OriginalRace.lean` (which uses a hand-written synchronization protocol),
this module launches the compiled `reduceTopkAllreduceBody` directly through
`agentProgram` on 2 ranks × 2 CTAs (`pid ∈ {0, 1}`), 1 chunk (`N_CHUNKS = 1`,
`ntokens = 1`, `N = 2`, `TOPK = 1`, `BLOCK_SIZE_M = 1`, `BLOCK_SIZE_N = 1`,
`use_cooperative = True`), and derives:
- `source_missing_grid_barrier_race`: a reachable `Run` of the compiled body
  exhibiting a `DataRace` on `⟨.global 0, "symm_reduce_buffer", 1⟩` between
  rank 1 CTA 1's cross-PE allreduce `tl.load` (`D5:640`) and rank 0 CTA 1's
  local top-k reduction `tl.store` (`D5:614`);
- `source_not_drf`: `¬ DRF sourceLaunch initState`.

This fulfills the `#188` coordinator decision (2026-12-05) connecting the
missing-grid-barrier negative example directly to the compiled `Body`. -/

namespace VeriTile.Bench.MoeReduceAR.SourceRace
section
open VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open private evalAddr evalOp scalarAddr from VeriTile.Dist.Frontend.TritonDist.LanguageExtra

private theorem le_call_lower_congr {α : Type} {c1 c2 : LanguageExtra.Context α}
    (h1 : c1.agent = c2.agent) (h2 : c1.symmetric = c2.symmetric)
    (h3 : c1.laneCount = c2.laneCount) (h4 : c1.evalAddr = c2.evalAddr)
    (h5 : c1.evalValue = c2.evalValue) (h6 : c1.evalWordValue = c2.evalWordValue)
    (h7 : c1.threadCoord = c2.threadCoord) (h8 : c1.signalRegion = c2.signalRegion)
    (h9 : c1.round = c2.round)
    {call : LanguageExtra.Call}
    (hnoMask : match call with | .memory _ none _ _ => True | .ldAcquireSpin .. => True | .wait .. => True | _ => False) :
    call.lower c1 = call.lower c2 ∧
    (∀ ptr thr cmp, LanguageExtra.lowerLdAcquireSpin c1 ptr thr cmp =
      LanguageExtra.lowerLdAcquireSpin c2 ptr thr cmp) := by
  constructor
  · cases call with
    | memory ptr mask mode op =>
      cases mask with
      | some _ => exact False.elim hnoMask
      | none =>
        have haddr : ∀ p l, evalAddr c1 p l = evalAddr c2 p l := fun p l => by
          unfold evalAddr; rw [h1, h2, h4]
        have hop : ∀ l o, evalOp c1 l o = evalOp c2 l o := fun l o => by
          cases o <;> simp [evalOp, h5, h6]
        simp only [LanguageExtra.Call.lower, h3, haddr, hop]
    | ldAcquireSpin ptr thr cmp =>
      have hsc : ∀ p, scalarAddr c1 p = scalarAddr c2 p := fun p => by
        unfold scalarAddr evalAddr; rw [h1, h2, h3, h4]
      simp only [LanguageExtra.Call.lower, LanguageExtra.lowerLdAcquireSpin, hsc, h6, h8]
    | wait ptr thr cmp mode =>
      have hsc : ∀ p, scalarAddr c1 p = scalarAddr c2 p := fun p => by
        unfold scalarAddr evalAddr; rw [h1, h2, h3, h4]
      simp only [LanguageExtra.Call.lower, hsc, h6, h8]
    | _ => exact False.elim hnoMask
  · intro ptr thr cmp
    have hsc : ∀ p, scalarAddr c1 p = scalarAddr c2 p := fun p => by
      unfold scalarAddr evalAddr; rw [h1, h2, h3, h4]
    simp only [LanguageExtra.lowerLdAcquireSpin, hsc, h6, h8]
end

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open private bumpMem from VeriTile.Dist.Exec

local instance : Inhabited Node := ⟨.code []⟩

/-- Compiled `reduce_topk_allreduce_kernel` body (`D5:563-642`) instantiated at
`TOPK = 1`, `BLOCK_SIZE_M = 1`, `BLOCK_SIZE_N = 1`, `dtype = tl.bfloat16`,
`use_cooperative = True`. -/
def arBody : Body :=
  reduceTopkAllreduceBody
    "grouped_gemm_out_ptr" "symm_reduce_buffer" "symm_output_buffer"
    "gemm_done_flag_ptr" "topk_done_ptr" "grid_barrier_ptr"
    1 1 1

/-- CTA `p` on rank `r`. -/
def cta (r p : Fin 2) : Agent := .cta ⟨r.val, [p.val]⟩

/-- Symmetric regions matching `MoEReduceARContext.__post_init__` (`D5:297-301`). -/
def isSymm : RegionName → Bool
  | "symm_reduce_buffer" | "topk_done_ptr" | "symm_output_buffer" => Bool.true
  | _ => Bool.false

/-- Launch arguments for CTA `p` on rank `r` with 2 ranks and a 2-CTA cooperative
grid per rank (`cooperativeGrid := some (r.val, 2)`). -/
def arArgs (r p : Fin 2) : LaunchArgs where
  agent := cta r p
  numRanks := 2
  symmetric := isSymm
  signalRegion := fun addr =>
    if addr.region == "gemm_done_flag_ptr" then some .int32
    else if addr.region == "topk_done_ptr" then some .int64
    else if addr.region == "grid_barrier_ptr" then some .int32
    else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  cooperativeGrid := some (r.val, 2)

/-- Launch arguments for an arbitrary agent (used by `Launch.program`). -/
def agentArgs (a : Agent) : LaunchArgs where
  agent := a
  numRanks := 2
  symmetric := isSymm
  signalRegion := fun addr =>
    if addr.region == "gemm_done_flag_ptr" then some .int32
    else if addr.region == "topk_done_ptr" then some .int64
    else if addr.region == "grid_barrier_ptr" then some .int32
    else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  cooperativeGrid := some (a.rankOf, 2)

theorem agentArgs_cta (r p : Fin 2) : agentArgs (cta r p) = arArgs r p := rfl

/-- Physical cell writer. -/
def physWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := s.cell_putCell_ne h v
  local_frame _ _ _ a := by cases a <;> rfl
  commute s _ _ u v h := s.putCell_commute h u v

/-- Direct `agentProgram` launch of `arBody` on 2 ranks × 2 CTAs. -/
noncomputable def sourceLaunch : Launch Cursor where
  program a := agentProgram (agentArgs a)
  start
    | .cta ⟨r, [p]⟩ => if r < 2 ∧ p < 2 then some arBody.start else none
    | _ => none
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster
    | .rendezvous 0 => some [cta 0 0, cta 0 1]
    | .rendezvous 2 => some [cta 1 0, cta 1 1]
    | _ => none
  cells := physWrites

/-- Scalar argument registers supplied by `run_moe_reduce_ar` for the 2-rank,
2-CTA, 1-chunk (`ntokens = 1`, `N = 2`) launch. -/
def initRegs (r : Nat) : RegFile :=
  let s : BlockState := default
  let s := s.setReg "ntokens" .int [] (Tile.scalar 1)
  let s := s.setReg "N" .int [] (Tile.scalar 2)
  let s := s.setReg "stride_m" .int [] (Tile.scalar 2)
  let s := s.setReg "stride_n" .int [] (Tile.scalar 1)
  let s := s.setReg "rank" .int [] (Tile.scalar (r : Int))
  let s := s.setReg "num_ranks" .int [] (Tile.scalar 2)
  let s := s.setReg "N_CHUNKS" .int [] (Tile.scalar 1)
  s.regs

/-- Initial distributed state: GEMM chunk 0 is already signaled done
(`gemm_done_flag_ptr[0] = 1` on both ranks), `topk_done_ptr[0] = 0`,
`grid_barrier_ptr[0] = 0`, and payload buffers hold typed BF16 values. -/
noncomputable def initState : DistState where
  numRanks := 2
  cell addr :=
    if addr.region = "gemm_done_flag_ptr" ∧ addr.offset = 0 then .of .nat 1
    else if addr.region = "topk_done_ptr" ∧ addr.offset = 0 then .of .nat 0
    else if addr.region = "grid_barrier_ptr" ∧ addr.offset = 0 then .of .nat 0
    else .of .bf16 (some 0)
  context a := ⟨initRegs a.rankOf, fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩

/-- The racing cell: tile 1 of rank 0's `symm_reduce_buffer`. -/
def raceCell : Addr := ⟨.global 0, "symm_reduce_buffer", 1⟩

/-! ### AST slices extracted from compiled `arBody` -/

private def loopBody : List Node :=
  match (arBody.nodes[1]? : Option Node) with
  | some (.loop _ _ b) => b
  | _ => []

private def localStmts : List Stmt :=
  match (loopBody[6]? : Option Node) with
  | some (.code ss) => ss
  | _ => []

private def arLoopNodes : List Node :=
  match (loopBody[11]? : Option Node) with
  | some (.loop _ _ b) => b
  | _ => []

private def arCode0 : List Stmt :=
  match (arLoopNodes[0]? : Option Node) with
  | some (.code ss) => ss
  | _ => []

private def arInnerCode : List Stmt :=
  match (arLoopNodes[1]? : Option Node) with
  | some (.loop _ _ [_, _, .code ss]) => ss
  | _ => []

private def arStoreCode : List Stmt :=
  match (arLoopNodes[2]? : Option Node) with
  | some (.code ss) => ss
  | _ => []

/-! ### Symbolic execution of the local top-k reduction block (`localStmts`) -/

private structure LocalRegs (p : Fin 2) (s : BlockState) : Prop where
  r_site2 : s.regs .ptr [] "__triton_dist_site2_result" =
    some (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat)))
  r_in : s.regs .ptr [] "input_this_chunk_ptr" =
    some (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat)))
  r_pid : s.regs .nat [] "pid" = some (Tile.scalar p.val)
  r_npid : s.regs .nat [] "npid" = some (Tile.scalar (2 : Nat))
  r_bm : s.regs .int [] "blocks_m" = some (Tile.scalar (1 : Int))
  r_bn : s.regs .int [] "blocks_n_per_chunk" = some (Tile.scalar (2 : Int))
  r_nt : s.regs .int [] "ntokens" = some (Tile.scalar (1 : Int))
  r_npc : s.regs .int [] "N_per_chunk" = some (Tile.scalar (2 : Int))
  r_N : s.regs .int [] "N" = some (Tile.scalar (2 : Int))

private def sLocalPtr : Stmt :=
  .assign .ptr [] "reduced_topk_this_chunk_ptr" (.ref .ptr [] "__triton_dist_site2_result")

private abbrev ax0 : Fin ([1].length + 1) := ⟨0, by decide⟩
private abbrev ax1 : Fin ([1].length + 1) := ⟨1, by decide⟩

private def sLocalKBody : List Stmt :=
  [ .assign .int [1] "expert_offset"
      (.add .int .scalarR
        (.mul .int .scalarR (.ref .int [1] "offs_m") (Op.constNat 1).castNatToInt)
        (Op.ref .nat [] "k").castNatToInt),
    .assign .bf16 [1, 1] "expert_vals"
      (.load .bf16
        (.ptr (.ptrAdd (Broadcast.consR (Broadcast.consL Broadcast.nil))
          (.ptrAdd .scalarL (.ref .ptr [] "input_this_chunk_ptr")
            (Op.mul .int .scalarR
              (.expandDim ax1 (.ref .int [1] "expert_offset"))
              (.ref .int [] "N")).castIntToNat)
          (Op.expandDim ax0 (.ref .int [1] "offs_n")).castIntToNat))
        (.mask (.boolAnd (Broadcast.consR (Broadcast.consL Broadcast.nil))
          (.expandDim ax1 (.ref .bool [1] "mask_m"))
          (.expandDim ax0 (.ref .bool [1] "mask_n"))))),
    .assign .real [1, 1] "reduced_vals"
      (.add .real (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (.ref .real [1, 1] "reduced_vals")
        (.castFloat .bf16 .real (.ref .bf16 [1, 1] "expert_vals"))) ]

private def sLocalInner : List Stmt :=
  [ .assign .int [] "tid_m"
      (.tritonDiv .int .nil (.ref .int [] "tile_id")
        (.intRequire (.ne .int .nil (.ref .int [] "blocks_n_per_chunk") (.constInt 0))
          (.ref .int [] "blocks_n_per_chunk"))),
    .assign .int [] "tid_n"
      (.tritonMod .int .nil (.ref .int [] "tile_id")
        (.intRequire (.ne .int .nil (.ref .int [] "blocks_n_per_chunk") (.constInt 0))
          (.ref .int [] "blocks_n_per_chunk"))),
    .assign .int [1] "offs_m"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "tid_m") (Op.constNat 1).castNatToInt)
        (Op.arange 1).castNatToInt),
    .assign .int [1] "offs_n"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "tid_n") (Op.constNat 1).castNatToInt)
        (Op.arange 1).castNatToInt),
    .assign .bool [1] "mask_m"
      (.lt .int .scalarR (.ref .int [1] "offs_m") (.ref .int [] "ntokens")),
    .assign .bool [1] "mask_n"
      (.lt .int .scalarR (.ref .int [1] "offs_n") (.ref .int [] "N_per_chunk")),
    .assign .real [1, 1] "reduced_vals" (.full [1, 1] (.const 0)),
    .forLoop "k" 1 sLocalKBody,
    .assign .int [1, 1] "local_offset"
      (.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (.mul .int .scalarR (.expandDim ax1 (.ref .int [1] "offs_m")) (.ref .int [] "N"))
        (.expandDim ax0 (.ref .int [1] "offs_n"))),
    .store .bf16 [1, 1]
      (.ptr (.ptrAdd .scalarL (.ref .ptr [] "reduced_topk_this_chunk_ptr")
        (Op.ref .int [1, 1] "local_offset").castIntToNat))
      (.castFloat .real .bf16 (.withPrecision .real .fp32 (.ref .real [1, 1] "reduced_vals")))
      (.mask (.boolAnd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (.expandDim ax1 (.ref .bool [1] "mask_m"))
        (.expandDim ax0 (.ref .bool [1] "mask_n")))) ]

private def sLocalLoop : Stmt :=
  .forRangeInt "tile_id" (Op.ref .nat [] "pid").castNatToInt
    (.mul .int .nil (.ref .int [] "blocks_m") (.ref .int [] "blocks_n_per_chunk"))
    (.ref .nat [] "npid")
    sLocalInner

private def sLocalCond : Stmt :=
  .assign .bool [] "__triton_dist_control_6_0_13_condition"
    (.eq .nat .nil (.ref .nat [] "pid") (.constNat 0))

private theorem localStmts_eq : localStmts = [sLocalPtr, sLocalLoop, sLocalCond] := by rfl'

private theorem stepStmts_cons_eq {st : Stmt} {rest : List Stmt} {s s₁ s₂ : BlockState}
    (h1 : stepStmt st s = some s₁) (h2 : stepStmts rest s₁ = some s₂) :
    stepStmts (st :: rest) s = some s₂ := by
  conv_lhs => unfold stepStmts
  simp only [h1]
  exact h2

private theorem mem_stmtsFoot_write_tail {st : Stmt} {rest : List Stmt} {s s₁ : BlockState} {q : RegionName × Nat}
    (h1 : stepStmt st s = some s₁) (hq : q ∈ (stmtsFoot rest s₁).2) :
    q ∈ (stmtsFoot (st :: rest) s).2 := by
  rw [stmtsFoot]
  simp only [Foot.seq, h1, Set.mem_union]
  exact Or.inr hq

private theorem mem_stmtsFoot_write_head {st : Stmt} {rest : List Stmt} {s : BlockState} {q : RegionName × Nat}
    (hq : q ∈ (stmtFoot st s).2) :
    q ∈ (stmtsFoot (st :: rest) s).2 := by
  rw [stmtsFoot]
  simp only [Foot.seq, Set.mem_union]
  exact Or.inl hq

private theorem mem_stmtsFoot_read_tail {st : Stmt} {rest : List Stmt} {s s₁ : BlockState} {q : RegionName × Nat}
    (h1 : stepStmt st s = some s₁) (hq : q ∈ (stmtsFoot rest s₁).1) :
    q ∈ (stmtsFoot (st :: rest) s).1 := by
  rw [stmtsFoot]
  simp only [Foot.seq, h1, Set.mem_union]
  exact Or.inr hq

private theorem mem_stmtsFoot_read_head {st : Stmt} {rest : List Stmt} {s : BlockState} {q : RegionName × Nat}
    (hq : q ∈ (stmtFoot st s).1) :
    q ∈ (stmtsFoot (st :: rest) s).1 := by
  rw [stmtsFoot]
  simp only [Foot.seq, Set.mem_union]
  exact Or.inl hq

private theorem setReg_same (s : BlockState) (nm : RegName) (dt : TileDType) (sh : TileShape) (v : Tile dt sh) :
    (s.setReg nm dt sh v).regs dt sh nm = some v := by
  simp [BlockState.setReg]

private theorem setReg_ne (s : BlockState) {nm nm' : RegName} {dt dt' : TileDType} {sh sh' : TileShape}
    (v : Tile dt sh) (hne : nm' ≠ nm) :
    (s.setReg nm dt sh v).regs dt' sh' nm' = s.regs dt' sh' nm' := by
  simp [BlockState.setReg, hne]

private theorem evalOp_ref (dt : TileDType) (sh : TileShape) (nm : RegName) (s : BlockState) :
    evalOp (.ref dt sh nm) s = s.regs dt sh nm := by
  simp

private theorem evalOp_expandDim_ax0 {dt : TileDType}
    (e : Op dt [1]) (s : BlockState) :
    evalOp (.expandDim ax0 e) s = (evalOp e s).map (Tile.expandDim ax0) := by
  conv_lhs => unfold evalOp
  cases h : evalOp e s <;> simp

private theorem evalOp_expandDim_ax1 {dt : TileDType}
    (e : Op dt [1]) (s : BlockState) :
    evalOp (.expandDim ax1 e) s = (evalOp e s).map (Tile.expandDim ax1) := by
  conv_lhs => unfold evalOp
  cases h : evalOp e s <;> simp

private theorem opReads_expandDim_ax0 {dt : TileDType} (e : Op dt [1]) (s : BlockState) :
    opReads (.expandDim ax0 e) s = opReads e s := by
  rw [opReads]

private theorem opReads_expandDim_ax1 {dt : TileDType} (e : Op dt [1]) (s : BlockState) :
    opReads (.expandDim ax1 e) s = opReads e s := by
  rw [opReads]

private theorem evalOp_castIntToNat {sh : TileShape}
    (e : Op .int sh) (s : BlockState) :
    evalOp (dtype := .nat) (.castIntToNat e) s = (evalOp e s).map fun v => ⟨fun i => (v.data i).toNat⟩ := by
  conv_lhs => unfold evalOp
  cases h : evalOp e s <;> simp

private theorem evalOp_castFloat_bf16_real {sh : TileShape}
    (e : Op .bf16 sh) (s : BlockState) :
    evalOp (.castFloat .bf16 .real e) s =
      (evalOp e s).map fun v => ⟨fun i => FloatDType.bf16.cast .real (v.data i)⟩ := by
  conv_lhs => unfold evalOp
  cases h : evalOp e s <;> simp [h]

private theorem evalOp_castFloat_real_bf16 {sh : TileShape}
    (e : Op .real sh) (s : BlockState) :
    evalOp (.castFloat .real .bf16 e) s =
      (evalOp e s).map fun v => ⟨fun i => FloatDType.real.cast .bf16 (v.data i)⟩ := by
  conv_lhs => unfold evalOp
  cases h : evalOp e s <;> simp [h]

private theorem evalOp_withPrecision_real (prec : IndexComputePrecision) {sh : TileShape}
    (e : Op .real sh) (s : BlockState) :
    evalOp (dtype := .real) (.withPrecision .real prec e) s = evalOp e s := by
  conv_lhs => unfold evalOp
  rfl

private theorem stmtsFoot_cons_empty {st : Stmt} {rest : List Stmt} {s s₁ : BlockState}
    (h1 : stepStmt st s = some s₁) (hf : stmtFoot st s = (∅, ∅)) :
    stmtsFoot (st :: rest) s = stmtsFoot rest s₁ := by
  rw [stmtsFoot]
  simp [Foot.seq, h1, hf]

private theorem stmtFoot_assign_pure {dt : TileDType} {sh : TileShape} {nm : RegName}
    {e : Op dt sh} {s : BlockState} (h : opReads e s = ∅) :
    stmtFoot (.assign dt sh nm e) s = (∅, ∅) := by
  simp [stmtFoot, h]

private def pureOp {d : TileDType} {sh : TileShape} : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .ref .. | .programId _ | .numPrograms _ | .ptrBase _ | .arange _ => Bool.true
  | .boolNot a | .full _ a | .broadcast a _ | .castNatToInt a | .castIntToNat a
  | .castFloat _ _ a | .withPrecision _ _ a | .expandDim _ a => pureOp a
  | .eq _ _ a b | .ne _ _ a b | .le _ _ a b | .ge _ _ a b | .gt _ _ a b | .lt _ _ a b
  | .boolAnd _ a b | .boolOr _ a b | .ptrAdd _ a b
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .intRequire a b | .natRequire a b
  | .floorDiv _ _ a b | .mod _ _ a b => pureOp a && pureOp b
  | .where c a b => pureOp c && pureOp a && pureOp b
  | _ => Bool.false

private def pureStmt : Stmt → Bool
  | .assign _ _ _ op => pureOp op
  | _ => Bool.false

private theorem pureStmt_ptrBase_assign (nm : RegName) (reg : RegionName) :
    pureStmt (.assign .ptr [] nm (.ptrAdd .nil (.ptrBase reg) (.constNat 0))) = Bool.true := rfl

private theorem opReads_of_pureOp :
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
  | _, _, .intRequire a c, h, b | _, _, .natRequire a c, h, b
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

private theorem stmtsFoot_of_pure (code : List Stmt) (h : code.all pureStmt = Bool.true) :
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

set_option maxHeartbeats 400000 in
private theorem localInner_exec (p : Fin 2) (s : BlockState)
    (h_ptr : s.regs .ptr [] "reduced_topk_this_chunk_ptr" =
      some (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat))))
    (h_in : s.regs .ptr [] "input_this_chunk_ptr" =
      some (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat))))
    (h_tid : s.regs .int [] "tile_id" = some (Tile.scalar (p.val : Int)))
    (h_bn : s.regs .int [] "blocks_n_per_chunk" = some (Tile.scalar (2 : Int)))
    (h_nt : s.regs .int [] "ntokens" = some (Tile.scalar (1 : Int)))
    (h_npc : s.regs .int [] "N_per_chunk" = some (Tile.scalar (2 : Int)))
    (h_N : s.regs .int [] "N" = some (Tile.scalar (2 : Int))) :
    ∃ s',
      stepStmts sLocalInner s = some s' ∧
      (stmtsFoot sLocalInner s).1 ⊆ {(("grouped_gemm_out_ptr" : RegionName), p.val)} ∧
      (stmtsFoot sLocalInner s).2 = {(("symm_reduce_buffer" : RegionName), p.val)} ∧
      (∀ dt sh nm,
        nm ∉ (["tid_m", "tid_n", "offs_m", "offs_n", "mask_m", "mask_n",
               "reduced_vals", "k", "expert_offset", "expert_vals",
               "local_offset"] : List RegName) →
        s'.regs dt sh nm = s.regs dt sh nm) := by
  -- 0: tid_m = tile_id // blocks_n_per_chunk = 0
  let a0 := s.setReg "tid_m" .int [] (Tile.scalar (0 : Int))
  have ha0 : stepStmt sLocalInner[0] s = some a0 := by
    fin_cases p <;>
    · simp [-Tile.scalar_eta, sLocalInner, a0, stepStmt, evalOp, h_tid, h_bn,
        Tile.bop, Tile.scalar, Op.tritonDiv, Op.truncDiv, Broadcast.leftIndex, Broadcast.rightIndex]
      rfl
  -- 1: tid_n = tile_id % blocks_n_per_chunk = p
  let a1 := a0.setReg "tid_n" .int [] (Tile.scalar (p.val : Int))
  have ha1 : stepStmt sLocalInner[1] a0 = some a1 := by
    have h1 : a0.regs .int [] "tile_id" = some (Tile.scalar (p.val : Int)) := by
      rw [setReg_ne _ _ (by decide), h_tid]
    have h2 : a0.regs .int [] "blocks_n_per_chunk" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide), h_bn]
    fin_cases p <;>
    · simp [-Tile.scalar_eta, sLocalInner, a1, stepStmt, evalOp, h1, h2,
        Tile.bop, Tile.scalar, Op.tritonMod, Op.truncMod, Broadcast.leftIndex, Broadcast.rightIndex]
      rfl
  -- 2: offs_m = [0]
  let a2 := a1.setReg "offs_m" .int [1] ⟨fun _ => (0 : Int)⟩
  have ha2 : stepStmt sLocalInner[2] a1 = some a2 := by
    have h1 : a1.regs .int [] "tid_m" = some (Tile.scalar (0 : Int)) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    simp [-Tile.scalar_eta, sLocalInner, a2, stepStmt, evalOp, h1,
      Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
      Broadcast.leftIndex, Broadcast.rightIndex]
  -- 3: offs_n = [p]
  let a3 := a2.setReg "offs_n" .int [1] ⟨fun _ => (p.val : Int)⟩
  have ha3 : stepStmt sLocalInner[3] a2 = some a3 := by
    have h1 : a2.regs .int [] "tid_n" = some (Tile.scalar (p.val : Int)) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    fin_cases p <;>
    simp [-Tile.scalar_eta, sLocalInner, a3, stepStmt, evalOp, h1,
      Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
      Broadcast.leftIndex, Broadcast.rightIndex]
  -- 4: mask_m = [true]
  let a4 := a3.setReg "mask_m" .bool [1] ⟨fun _ => Bool.true⟩
  have ha4 : stepStmt sLocalInner[4] a3 = some a4 := by
    have h1 : a3.regs .int [1] "offs_m" = some ⟨fun _ => (0 : Int)⟩ := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : a3.regs .int [] "ntokens" = some (Tile.scalar (1 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), h_nt]
    simp [-Tile.scalar_eta, sLocalInner, a4, stepStmt, evalOp, h1, h2,
      Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
  -- 5: mask_n = [true]
  let a5 := a4.setReg "mask_n" .bool [1] ⟨fun _ => Bool.true⟩
  have ha5 : stepStmt sLocalInner[5] a4 = some a5 := by
    have h1 : a4.regs .int [1] "offs_n" = some ⟨fun _ => (p.val : Int)⟩ := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : a4.regs .int [] "N_per_chunk" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_npc]
    fin_cases p <;>
    simp [-Tile.scalar_eta, sLocalInner, a5, stepStmt, evalOp, h1, h2,
      Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
  -- 6: reduced_vals = [[0]]
  let a6 := a5.setReg "reduced_vals" .real [1, 1] ⟨fun _ => some (0 : ℝ)⟩
  have ha6 : stepStmt sLocalInner[6] a5 = some a6 := by
    simp [-Tile.scalar_eta, sLocalInner, a6, stepStmt, evalOp, Tile.scalar]
  -- 7: forLoop "k" 1
  let k0 := a6.setReg "k" .nat [] (Tile.scalar (0 : Nat))
  let k1 := k0.setReg "expert_offset" .int [1] ⟨fun _ => (0 : Int)⟩
  have hk1 : stepStmt sLocalKBody[0] k0 = some k1 := by
    have h1 : k0.regs .int [1] "offs_m" = some ⟨fun _ => (0 : Int)⟩ := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : k0.regs .nat [] "k" = some (Tile.scalar (0 : Nat)) := setReg_same ..
    simp [-Tile.scalar_eta, sLocalKBody, k1, stepStmt, evalOp, h1, h2,
      Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
      Broadcast.leftIndex, Broadcast.rightIndex]
  let vLoad : Tile .bf16 [1, 1] := ⟨fun _ => k1.readMemValue .bf16 "grouped_gemm_out_ptr" p.val⟩
  let k2 := k1.setReg "expert_vals" .bf16 [1, 1] vLoad
  have hk2 : stepStmt sLocalKBody[1] k1 = some k2 := by
    have h1 : k1.regs .ptr [] "input_this_chunk_ptr" = some (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat))) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_in]
    have h2 : k1.regs .int [1] "expert_offset" = some ⟨fun _ => (0 : Int)⟩ := setReg_same ..
    have h3 : k1.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_N]
    have h4 : k1.regs .int [1] "offs_n" = some ⟨fun _ => (p.val : Int)⟩ := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h5 : k1.regs .bool [1] "mask_m" = some ⟨fun _ => Bool.true⟩ := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h6 : k1.regs .bool [1] "mask_n" = some ⟨fun _ => Bool.true⟩ := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
    have hmul : evalOp (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) (Op.ref .int [] "N")) k1 =
        some ⟨fun _ => (0 : Int)⟩ := by
      have hexp : evalOp (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) k1 =
          some ⟨fun _ => (0 : Int)⟩ := by
        rw [evalOp_expandDim_ax1, evalOp_ref, h2]; rfl
      conv_lhs => unfold evalOp
      erw [hexp, evalOp_ref, h3]
      simp [-Tile.scalar_eta, Tile.bop, Tile.scalar, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex]
    have hcast1 : evalOp (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) (Op.ref .int [] "N")).castIntToNat k1 =
        some ⟨fun _ => (0 : Nat)⟩ := by
      rw [evalOp_castIntToNat, hmul]; rfl
    have hcast2 : evalOp (Op.expandDim ax0 (Op.ref .int [1] "offs_n")).castIntToNat k1 =
        some ⟨fun _ => p.val⟩ := by
      simp only [evalOp_castIntToNat, evalOp_expandDim_ax0, evalOp_ref, h4]
      fin_cases p <;> rfl
    have hptrs : evalOp (Op.ptrAdd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.ptrAdd .scalarL (Op.ref .ptr [] "input_this_chunk_ptr")
          (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) (Op.ref .int [] "N")).castIntToNat)
        (Op.expandDim ax0 (Op.ref .int [1] "offs_n")).castIntToNat) k1 =
        some ⟨fun _ => (("grouped_gemm_out_ptr" : RegionName), p.val)⟩ := by
      have hinner : evalOp (Op.ptrAdd .scalarL (Op.ref .ptr [] "input_this_chunk_ptr")
          (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) (Op.ref .int [] "N")).castIntToNat) k1 =
          some ⟨fun _ => (("grouped_gemm_out_ptr" : RegionName), (0 : Nat))⟩ := by
        conv_lhs => unfold evalOp
        erw [evalOp_ref, h1, hcast1]
        rfl
      conv_lhs => unfold evalOp
      erw [hinner, hcast2]
      fin_cases p <;> rfl
    have hmask : evalOp (Op.boolAnd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.expandDim ax1 (Op.ref .bool [1] "mask_m"))
        (Op.expandDim ax0 (Op.ref .bool [1] "mask_n"))) k1 =
        some ⟨fun _ => Bool.true⟩ := by
      conv_lhs => unfold evalOp
      have hexp1 : evalOp (Op.expandDim ax1 (Op.ref .bool [1] "mask_m")) k1 = some ⟨fun _ => Bool.true⟩ := by
        rw [evalOp_expandDim_ax1, evalOp_ref, h5]; rfl
      have hexp2 : evalOp (Op.expandDim ax0 (Op.ref .bool [1] "mask_n")) k1 = some ⟨fun _ => Bool.true⟩ := by
        rw [evalOp_expandDim_ax0, evalOp_ref, h6]; rfl
      erw [hexp1, hexp2]; rfl
    conv_lhs => simp only [sLocalKBody, List.getElem_cons_succ, List.getElem_cons_zero, stepStmt]
    conv_lhs => arg 1; unfold evalOp; dsimp only
    simp only [hptrs, hmask, Option.bind_eq_bind, Option.bind_some]
    rfl
  have hk2_foot : stmtFoot sLocalKBody[1] k1 = ({(("grouped_gemm_out_ptr" : RegionName), p.val)}, ∅) := by
    have hptrs : evalOp (Op.ptrAdd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.ptrAdd .scalarL (Op.ref .ptr [] "input_this_chunk_ptr")
          (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) (Op.ref .int [] "N")).castIntToNat)
        (Op.expandDim ax0 (Op.ref .int [1] "offs_n")).castIntToNat) k1 =
        some ⟨fun _ => (("grouped_gemm_out_ptr" : RegionName), p.val)⟩ := by
      have h1 : k1.regs .ptr [] "input_this_chunk_ptr" = some (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat))) := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
          setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
          setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_in]
      have h2 : k1.regs .int [1] "expert_offset" = some ⟨fun _ => (0 : Int)⟩ := setReg_same ..
      have h3 : k1.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
          setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
          setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_N]
      have h4 : k1.regs .int [1] "offs_n" = some ⟨fun _ => (p.val : Int)⟩ := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
          setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
      have hmul : evalOp (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) (Op.ref .int [] "N")) k1 =
          some ⟨fun _ => (0 : Int)⟩ := by
        have hexp : evalOp (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) k1 =
            some ⟨fun _ => (0 : Int)⟩ := by
          rw [evalOp_expandDim_ax1, evalOp_ref, h2]; rfl
        conv_lhs => unfold evalOp
        erw [hexp, evalOp_ref, h3]
        simp [-Tile.scalar_eta, Tile.bop, Tile.scalar, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex]
      have hcast1 : evalOp (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) (Op.ref .int [] "N")).castIntToNat k1 =
          some ⟨fun _ => (0 : Nat)⟩ := by
        rw [evalOp_castIntToNat, hmul]; rfl
      have hcast2 : evalOp (Op.expandDim ax0 (Op.ref .int [1] "offs_n")).castIntToNat k1 =
          some ⟨fun _ => p.val⟩ := by
        simp only [evalOp_castIntToNat, evalOp_expandDim_ax0, evalOp_ref, h4]
        fin_cases p <;> rfl
      have hinner : evalOp (Op.ptrAdd .scalarL (Op.ref .ptr [] "input_this_chunk_ptr")
          (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) (Op.ref .int [] "N")).castIntToNat) k1 =
          some ⟨fun _ => (("grouped_gemm_out_ptr" : RegionName), (0 : Nat))⟩ := by
        conv_lhs => unfold evalOp
        erw [evalOp_ref, h1, hcast1]
        rfl
      conv_lhs => unfold evalOp
      erw [hinner, hcast2]
      fin_cases p <;> rfl
    have hmask : evalOp (Op.boolAnd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.expandDim ax1 (Op.ref .bool [1] "mask_m"))
        (Op.expandDim ax0 (Op.ref .bool [1] "mask_n"))) k1 =
        some ⟨fun _ => Bool.true⟩ := by
      have h5 : k1.regs .bool [1] "mask_m" = some ⟨fun _ => Bool.true⟩ := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
          setReg_ne _ _ (by decide)]; exact setReg_same ..
      have h6 : k1.regs .bool [1] "mask_n" = some ⟨fun _ => Bool.true⟩ := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
      conv_lhs => unfold evalOp
      have hexp1 : evalOp (Op.expandDim ax1 (Op.ref .bool [1] "mask_m")) k1 = some ⟨fun _ => Bool.true⟩ := by
        rw [evalOp_expandDim_ax1, evalOp_ref, h5]; rfl
      have hexp2 : evalOp (Op.expandDim ax0 (Op.ref .bool [1] "mask_n")) k1 = some ⟨fun _ => Bool.true⟩ := by
        rw [evalOp_expandDim_ax0, evalOp_ref, h6]; rfl
      erw [hexp1, hexp2]; rfl
    simp only [sLocalKBody, List.getElem_cons_succ, List.getElem_cons_zero, stmtFoot]
    have hpure_p : opReads (Op.ptrAdd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.ptrAdd .scalarL (Op.ref .ptr [] "input_this_chunk_ptr")
          (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "expert_offset")) (Op.ref .int [] "N")).castIntToNat)
        (Op.expandDim ax0 (Op.ref .int [1] "offs_n")).castIntToNat) k1 = ∅ :=
      opReads_of_pureOp _ (by decide) k1
    have hpure_m : opReads (Op.boolAnd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.expandDim ax1 (Op.ref .bool [1] "mask_m"))
        (Op.expandDim ax0 (Op.ref .bool [1] "mask_n"))) k1 = ∅ :=
      opReads_of_pureOp _ (by decide) k1
    ext q
    · simp only [opReads, memReads, accessCells, hptrs, MaskOpt.Active, hmask, hpure_p, hpure_m,
        Set.empty_union, Set.union_empty, Set.mem_singleton_iff]
      constructor
      · rintro ⟨_, hq, _, _, rfl⟩
        cases hq; rfl
      · rintro rfl
        exact ⟨_, rfl, (0, (0, PUnit.unit)), by simp, rfl⟩
    · simp
  let vSum : Tile .real [1, 1] := ⟨fun i => NumericDType.add .real (some 0) (FloatDType.bf16.cast .real (vLoad.data i))⟩
  let a7 := k2.setReg "reduced_vals" .real [1, 1] vSum
  have hk3 : stepStmt sLocalKBody[2] k2 = some a7 := by
    have h1 : k2.regs .real [1, 1] "reduced_vals" = some ⟨fun _ => some (0 : ℝ)⟩ := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : k2.regs .bf16 [1, 1] "expert_vals" = some vLoad := setReg_same ..
    have hc : evalOp (Op.castFloat .bf16 .real (Op.ref .bf16 [1, 1] "expert_vals")) k2 =
        some ⟨fun i => FloatDType.bf16.cast .real (vLoad.data i)⟩ := by
      rw [evalOp_castFloat_bf16_real, evalOp_ref, h2]; rfl
    conv_lhs => simp only [sLocalKBody, List.getElem_cons_succ, List.getElem_cons_zero, stepStmt]
    have hadd : evalOp (Op.add .real (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (Op.ref .real [1, 1] "reduced_vals") (Op.castFloat .bf16 .real (Op.ref .bf16 [1, 1] "expert_vals"))) k2 =
        some vSum := by
      conv_lhs => unfold evalOp
      simp only [evalOp_ref, h1, Option.bind_eq_bind, Option.bind]
      erw [hc]
      rfl
    rw [hadd]; rfl
  have ha7 : stepStmt sLocalInner[7] a6 = some a7 := by
    simp only [sLocalInner, List.getElem_cons_succ, List.getElem_cons_zero, stepStmt]
    unfold stepForLoopAux
    simp only [Nat.zero_lt_one, ↓reduceIte]
    have hbody : stepStmts sLocalKBody k0 = some a7 :=
      stepStmts_cons_eq hk1 (stepStmts_cons_eq hk2 (stepStmts_cons_eq hk3 stepStmts.nil))
    rw [hbody]
    unfold stepForLoopAux
    simp
  -- 8: local_offset = [[p]]
  let a8 := a7.setReg "local_offset" .int [1, 1] ⟨fun _ => (p.val : Int)⟩
  have ha8 : stepStmt sLocalInner[8] a7 = some a8 := by
    have h1 : a7.regs .int [1] "offs_m" = some ⟨fun _ => (0 : Int)⟩ := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : a7.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_N]
    have h3 : a7.regs .int [1] "offs_n" = some ⟨fun _ => (p.val : Int)⟩ := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide)]; exact setReg_same ..
    conv_lhs => simp only [sLocalInner, List.getElem_cons_succ, List.getElem_cons_zero, stepStmt]
    have hev : evalOp (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "offs_m")) (Op.ref .int [] "N"))
        (Op.expandDim ax0 (Op.ref .int [1] "offs_n"))) a7 =
        some ⟨fun _ => (p.val : Int)⟩ := by
      have hexp1 : evalOp (Op.expandDim ax1 (Op.ref .int [1] "offs_m")) a7 = some ⟨fun _ => (0 : Int)⟩ := by
        rw [evalOp_expandDim_ax1, evalOp_ref, h1]; rfl
      have hexp2 : evalOp (Op.expandDim ax0 (Op.ref .int [1] "offs_n")) a7 = some ⟨fun _ => (p.val : Int)⟩ := by
        rw [evalOp_expandDim_ax0, evalOp_ref, h3]; rfl
      have hmul : evalOp (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "offs_m")) (Op.ref .int [] "N")) a7 =
          some ⟨fun _ => (0 : Int)⟩ := by
        conv_lhs => unfold evalOp
        erw [hexp1, evalOp_ref, h2]
        simp [-Tile.scalar_eta, Tile.bop, Tile.scalar, NumericDType.mul,
          Broadcast.leftIndex, Broadcast.rightIndex]
      conv_lhs => unfold evalOp
      erw [hmul, hexp2]
      fin_cases p <;> rfl
    rw [hev]; rfl
  -- 9: tl.store(reduced_topk_this_chunk_ptr + local_offset, reduced_vals, mask)
  have ha8_ptr : a8.regs .ptr [] "reduced_topk_this_chunk_ptr" =
      some (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat))) := by
    rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
      setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
      setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
      setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_ptr]
  have ha8_off : a8.regs .int [1, 1] "local_offset" = some ⟨fun _ => (p.val : Int)⟩ := setReg_same ..
  have ha8_rv : a8.regs .real [1, 1] "reduced_vals" = some vSum := by
    rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
  have ha8_mm : a8.regs .bool [1] "mask_m" = some ⟨fun _ => Bool.true⟩ := by
    rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
      setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
      setReg_ne _ _ (by decide)]; exact setReg_same ..
  have ha8_mn : a8.regs .bool [1] "mask_n" = some ⟨fun _ => Bool.true⟩ := by
    rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
      setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
  have ha8_val : evalOp (Op.castFloat .real .bf16 (Op.withPrecision .real .fp32 (Op.ref .real [1, 1] "reduced_vals"))) a8 =
      some ⟨fun i => FloatDType.real.cast .bf16 (vSum.data i)⟩ := by
    rw [evalOp_castFloat_real_bf16, evalOp_withPrecision_real, evalOp_ref, ha8_rv]; rfl
  have ha8_ptrs : evalOp (Op.ptrAdd .scalarL (Op.ref .ptr [] "reduced_topk_this_chunk_ptr")
      (Op.ref .int [1, 1] "local_offset").castIntToNat) a8 =
      some ⟨fun _ => (("symm_reduce_buffer" : RegionName), p.val)⟩ := by
    fin_cases p <;>
    simp [-Tile.scalar_eta, evalOp, ha8_ptr, ha8_off, Tile.ptrAdd, Tile.scalar,
      Broadcast.leftIndex, Broadcast.rightIndex]
  have ha8_mask : evalOp (Op.boolAnd (Broadcast.consR (Broadcast.consL Broadcast.nil))
      (Op.expandDim ax1 (Op.ref .bool [1] "mask_m"))
      (Op.expandDim ax0 (Op.ref .bool [1] "mask_n"))) a8 =
      some ⟨fun _ => Bool.true⟩ := by
    have hexp1 : evalOp (Op.expandDim ax1 (Op.ref .bool [1] "mask_m")) a8 = some ⟨fun _ => Bool.true⟩ := by
      rw [evalOp_expandDim_ax1, evalOp_ref, ha8_mm]; rfl
    have hexp2 : evalOp (Op.expandDim ax0 (Op.ref .bool [1] "mask_n")) a8 = some ⟨fun _ => Bool.true⟩ := by
      rw [evalOp_expandDim_ax0, evalOp_ref, ha8_mn]; rfl
    conv_lhs => unfold evalOp
    erw [hexp1, hexp2]; rfl
  let a9 := a8.writeMemTyped .bf16 "symm_reduce_buffer" p.val
    (FloatDType.real.cast .bf16 (vSum.data (0, (0, PUnit.unit))))
  have ha9 : stepStmt sLocalInner[9] a8 = some a9 := by
    conv_lhs => simp only [sLocalInner, List.getElem_cons_succ, List.getElem_cons_zero, stepStmt]
    erw [ha8_val, ha8_mask, ha8_ptrs]
    rfl
  have ha9_foot : stmtFoot sLocalInner[9] a8 = (∅, {(("symm_reduce_buffer" : RegionName), p.val)}) := by
    simp only [sLocalInner, List.getElem_cons_succ, List.getElem_cons_zero, stmtFoot]
    have hpr : opReads (Op.ptrAdd .scalarL (Op.ref .ptr [] "reduced_topk_this_chunk_ptr")
        (Op.ref .int [1, 1] "local_offset").castIntToNat) a8 = ∅ := opReads_of_pureOp _ (by decide) a8
    have hmr : opReads (Op.boolAnd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.expandDim ax1 (Op.ref .bool [1] "mask_m"))
        (Op.expandDim ax0 (Op.ref .bool [1] "mask_n"))) a8 = ∅ := opReads_of_pureOp _ (by decide) a8
    ext q
    · simp only [memReads, maskReads, hpr, hmr, Set.empty_union, Set.union_empty]
      rw [opReads_of_pureOp _ (by decide) a8]
    · simp only [accessCells, ha8_ptrs, MaskOpt.Active, ha8_mask, Set.mem_setOf_eq,
        Set.mem_singleton_iff]
      constructor
      · rintro ⟨_, hq, _, _, rfl⟩
        cases hq; rfl
      · rintro rfl
        exact ⟨_, rfl, (0, (0, PUnit.unit)), by simp, rfl⟩
  have ha7_foot : stmtFoot sLocalInner[7] a6 = ({(("grouped_gemm_out_ptr" : RegionName), p.val)}, ∅) := by
    simp only [sLocalInner, List.getElem_cons_succ, List.getElem_cons_zero, stmtFoot]
    unfold loopFoot
    simp only [Nat.zero_lt_one, ↓reduceIte]
    have hkb : stmtsFoot sLocalKBody k0 = ({(("grouped_gemm_out_ptr" : RegionName), p.val)}, ∅) := by
      change stmtsFoot [sLocalKBody[0], sLocalKBody[1], sLocalKBody[2]] k0 = _
      rw [stmtsFoot_cons_empty hk1 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _))]
      rw [stmtsFoot]
      simp only [hk2, hk2_foot, Foot.seq]
      rw [stmtsFoot_cons_empty hk3 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _)), stmtsFoot]
      simp
    have hbody : stepStmts sLocalKBody k0 = some a7 :=
      stepStmts_cons_eq hk1 (stepStmts_cons_eq hk2 (stepStmts_cons_eq hk3 stepStmts.nil))
    change Foot.seq (stmtsFoot sLocalKBody k0) (match stepStmts sLocalKBody k0 with
      | some s' => loopFoot "k" 1 1 sLocalKBody s' | none => (∅, ∅)) = _
    rw [hkb, hbody]
    unfold loopFoot
    simp [Foot.seq]
  have hfoot_all : stmtsFoot sLocalInner s =
      ({(("grouped_gemm_out_ptr" : RegionName), p.val)}, {(("symm_reduce_buffer" : RegionName), p.val)}) := by
    change stmtsFoot [sLocalInner[0], sLocalInner[1], sLocalInner[2], sLocalInner[3], sLocalInner[4],
      sLocalInner[5], sLocalInner[6], sLocalInner[7], sLocalInner[8], sLocalInner[9]] s = _
    rw [stmtsFoot_cons_empty ha0 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _))]
    rw [stmtsFoot_cons_empty ha1 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _))]
    rw [stmtsFoot_cons_empty ha2 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _))]
    rw [stmtsFoot_cons_empty ha3 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _))]
    rw [stmtsFoot_cons_empty ha4 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _))]
    rw [stmtsFoot_cons_empty ha5 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _))]
    rw [stmtsFoot_cons_empty ha6 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _))]
    rw [stmtsFoot]
    simp only [ha7, ha7_foot, Foot.seq]
    rw [stmtsFoot_cons_empty ha8 (stmtFoot_assign_pure (opReads_of_pureOp _ (by decide) _))]
    rw [stmtsFoot]
    simp only [ha9, ha9_foot, Foot.seq, stmtsFoot]
    simp
  refine ⟨a9, ?_, by rw [hfoot_all], by rw [hfoot_all], ?_⟩
  · exact stepStmts_cons_eq ha0 (stepStmts_cons_eq ha1 (stepStmts_cons_eq ha2
      (stepStmts_cons_eq ha3 (stepStmts_cons_eq ha4 (stepStmts_cons_eq ha5
      (stepStmts_cons_eq ha6 (stepStmts_cons_eq ha7 (stepStmts_cons_eq ha8
      (stepStmts_cons_eq ha9 stepStmts.nil)))))))))
  · intro dt sh nm hnm
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnm
    rcases hnm with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11⟩
    change a8.regs dt sh nm = s.regs dt sh nm
    rw [setReg_ne _ _ h11, setReg_ne _ _ h7, setReg_ne _ _ h10, setReg_ne _ _ h9,
      setReg_ne _ _ h8, setReg_ne _ _ h7, setReg_ne _ _ h6, setReg_ne _ _ h5,
      setReg_ne _ _ h4, setReg_ne _ _ h3, setReg_ne _ _ h2, setReg_ne _ _ h1]

set_option maxHeartbeats 800000 in
private theorem localStmts_exec (p : Fin 2) (s : BlockState) (h : LocalRegs p s) :
    ∃ s',
      stepStmts localStmts s = some s' ∧
      (stmtsFoot localStmts s).1 ⊆ {(("grouped_gemm_out_ptr" : RegionName), p.val)} ∧
      (stmtsFoot localStmts s).2 = {(("symm_reduce_buffer" : RegionName), p.val)} ∧
      s'.regs .bool [] "__triton_dist_control_6_0_13_condition" = some (Tile.scalar (decide (p.val = 0))) ∧
      (∀ dt sh nm,
        nm ∉ (["reduced_topk_this_chunk_ptr", "tile_id", "tid_m", "tid_n",
               "offs_m", "offs_n", "mask_m", "mask_n", "reduced_vals", "k",
               "expert_offset", "expert_vals", "local_offset",
               "__triton_dist_control_6_0_13_condition"] : List RegName) →
        s'.regs dt sh nm = s.regs dt sh nm) := by
  rw [localStmts_eq]
  let s1 := s.setReg "reduced_topk_this_chunk_ptr" .ptr []
    (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat)))
  have hstep0 : stepStmt sLocalPtr s = some s1 := by
    simp [-Tile.scalar_eta, sLocalPtr, s1, stepStmt, h.r_site2]
  let s1t := s1.setReg "tile_id" .int [] (Tile.scalar (p.val : Int))
  obtain ⟨s2, hs2_run, hs2_rd, hs2_wr, hs2_frame⟩ := localInner_exec p s1t
    (by simp [s1t, s1, BlockState.setReg])
    (by simp [s1t, s1, BlockState.setReg, h.r_in])
    (by simp [s1t, BlockState.setReg])
    (by simp [s1t, s1, BlockState.setReg, h.r_bn])
    (by simp [s1t, s1, BlockState.setReg, h.r_nt])
    (by simp [s1t, s1, BlockState.setReg, h.r_npc])
    (by simp [s1t, s1, BlockState.setReg, h.r_N])
  have hs2_pid : s2.regs .nat [] "pid" = some (Tile.scalar p.val) := by
    rw [hs2_frame _ _ "pid" (by decide)]
    simp [s1t, s1, BlockState.setReg, h.r_pid]
  have hev_start : evalOp (Op.ref .nat [] "pid").castNatToInt s1 = some (Tile.scalar (p.val : Int)) := by
    have hpid1 : s1.regs .nat [] "pid" = some (Tile.scalar p.val) := by
      rw [setReg_ne _ _ (by decide)]; exact h.r_pid
    simp [-Tile.scalar_eta, evalOp, hpid1, Tile.scalar]
  have hev_stop : evalOp (Op.mul .int .nil (.ref .int [] "blocks_m") (.ref .int [] "blocks_n_per_chunk")) s1 =
      some (Tile.scalar (2 : Int)) := by
    have hbm1 : s1.regs .int [] "blocks_m" = some (Tile.scalar (1 : Int)) := by
      rw [setReg_ne _ _ (by decide)]; exact h.r_bm
    have hbn1 : s1.regs .int [] "blocks_n_per_chunk" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide)]; exact h.r_bn
    simp [-Tile.scalar_eta, hbm1, hbn1, Tile.bop, Tile.scalar, NumericDType.mul,
      Broadcast.leftIndex, Broadcast.rightIndex]
  have hev_step : evalOp (Op.ref .nat [] "npid") s1 = some (Tile.scalar (2 : Nat)) := by
    rw [evalOp_ref, setReg_ne _ _ (by decide)]; exact h.r_npid
  have hloop_run : stepStmt sLocalLoop s1 = some s2 := by
    simp only [sLocalLoop, stepStmt, hev_start, hev_stop, hev_step, Option.bind_eq_bind, Option.bind_some]
    unfold stepForRangeIntAux
    have hlt : (p.val : Int) < 2 := by omega
    simp only [Tile.scalar, show (2 : Nat) ≠ 0 by decide, ↓reduceIte, hlt]
    change (match stepStmts sLocalInner s1t with | some s' => _ | none => none) = some s2
    rw [hs2_run]
    unfold stepForRangeIntAux
    have hge : ¬ ((p.val : Int) + (2 : Nat) < 2) := by omega
    simp only [show (2 : Nat) ≠ 0 by decide, ↓reduceIte, hge]
  have hloop_foot : stmtFoot sLocalLoop s1 = stmtsFoot sLocalInner s1t := by
    simp only [stmtFoot, sLocalLoop, hev_start, hev_stop, hev_step, opReads, Set.union_empty]
    unfold rangeIntFoot
    have hlt : (p.val : Int) < 2 := by omega
    simp only [Tile.scalar, show (2 : Nat) ≠ 0 by decide, ↓reduceIte, hlt]
    change Foot.seq (∅, ∅) (Foot.seq (stmtsFoot sLocalInner s1t)
      (match stepStmts sLocalInner s1t with
       | some s' => rangeIntFoot "tile_id" ((p.val : Int) + (2 : Nat)) 2 2 sLocalInner s'
       | none => (∅, ∅))) = _
    rw [hs2_run]
    unfold rangeIntFoot
    have hge : ¬ ((p.val : Int) + (2 : Nat) < 2) := by omega
    simp only [show (2 : Nat) ≠ 0 by decide, ↓reduceIte, hge, Foot.seq, Set.union_empty,
      Set.empty_union]
  let s3 := s2.setReg "__triton_dist_control_6_0_13_condition" .bool []
    (Tile.scalar (decide (p.val = 0)))
  have hcond_run : stepStmt sLocalCond s2 = some s3 := by
    fin_cases p <;>
    simp [-Tile.scalar_eta, sLocalCond, s3, stepStmt, evalOp, hs2_pid, Tile.cop, Tile.scalar,
      ComparableDType.eq, Broadcast.leftIndex, Broadcast.rightIndex]
  have hfoot_top : stmtsFoot [sLocalPtr, sLocalLoop, sLocalCond] s = stmtsFoot sLocalInner s1t := by
    rw [stmtsFoot_cons_empty hstep0 (stmtFoot_assign_pure (by simp [opReads]))]
    rw [stmtsFoot]
    simp only [hloop_run, hloop_foot]
    rw [stmtsFoot_cons_empty hcond_run (stmtFoot_assign_pure (by simp [opReads])), stmtsFoot]
    simp [Foot.seq]
  refine ⟨s3, stepStmts_cons_eq hstep0 (stepStmts_cons_eq hloop_run (stepStmts_cons_eq hcond_run stepStmts.nil)),
    by rw [hfoot_top]; exact hs2_rd, by rw [hfoot_top]; exact hs2_wr,
    by simp [s3, BlockState.setReg], ?_⟩
  intro dt sh nm hnm
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnm
  rcases hnm with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩
  have hf := hs2_frame dt sh nm (by simp [h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13])
  rw [setReg_ne _ _ h14, hf]
  simp [s1t, s1, BlockState.setReg, h1, h2]

/-! ### Append composition for `stepStmts` and `stmtsFoot` -/

private theorem stepStmts_append {c1 c2 : List Stmt} {s s1 s2 : BlockState}
    (h1 : stepStmts c1 s = some s1) (h2 : stepStmts c2 s1 = some s2) :
    stepStmts (c1 ++ c2) s = some s2 := by
  induction c1 generalizing s with
  | nil =>
    rw [stepStmts] at h1; cases h1; exact h2
  | cons st rest ih =>
    rw [List.cons_append, stepStmts]
    rw [stepStmts] at h1
    cases hst : stepStmt st s with
    | none => simp [hst] at h1
    | some s' =>
      simp only [hst] at h1 ⊢
      exact ih h1

private theorem stmtsFoot_append {c1 c2 : List Stmt} {s s1 : BlockState}
    (h1 : stepStmts c1 s = some s1) :
    stmtsFoot (c1 ++ c2) s = Foot.seq (stmtsFoot c1 s) (stmtsFoot c2 s1) := by
  induction c1 generalizing s with
  | nil =>
    rw [stepStmts] at h1; cases h1
    simp [stmtsFoot, Foot.seq]
  | cons st rest ih =>
    rw [List.cons_append, stmtsFoot]
    rw [stepStmts] at h1
    cases hst : stepStmt st s with
    | none => simp [hst] at h1
    | some s' =>
      simp only [hst] at h1 ⊢
      rw [stmtsFoot, hst, ih h1]
      simp [Foot.seq, Set.union_assoc]

/-! ### Symbolic execution of the allreduce loop (`arLoopNodes`, for `cta 1 1`, `tile_id = 1`) -/

private def sArCode0 : List Stmt :=
  [ .assign .int [] "tid_m"
      (.tritonDiv .int .nil (.ref .int [] "tile_id")
        (.intRequire (.ne .int .nil (.ref .int [] "blocks_n_per_chunk") (.constInt 0))
          (.ref .int [] "blocks_n_per_chunk"))),
    .assign .int [] "tid_n"
      (.tritonMod .int .nil (.ref .int [] "tile_id")
        (.intRequire (.ne .int .nil (.ref .int [] "blocks_n_per_chunk") (.constInt 0))
          (.ref .int [] "blocks_n_per_chunk"))),
    .assign .int [1] "offs_m"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "tid_m") (Op.constNat 1).castNatToInt)
        (Op.arange 1).castNatToInt),
    .assign .int [1] "offs_n"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "tid_n") (Op.constNat 1).castNatToInt)
        (Op.arange 1).castNatToInt),
    .assign .bool [1] "mask_m"
      (.lt .int .scalarR (.ref .int [1] "offs_m") (.ref .int [] "ntokens")),
    .assign .bool [1] "mask_n"
      (.lt .int .scalarR (.ref .int [1] "offs_n") (.ref .int [] "N_per_chunk")),
    .assign .bool [1, 1] "mask"
      (.boolAnd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (.expandDim ax1 (.ref .bool [1] "mask_m"))
        (.expandDim ax0 (.ref .bool [1] "mask_n"))),
    .assign .int [1, 1] "offset"
      (.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (.add .int .scalarR
          (.mul .int .scalarR (.expandDim ax1 (.ref .int [1] "offs_m")) (.ref .int [] "N"))
          (.mul .int .nil (.ref .int [] "n_chunk") (.ref .int [] "N_per_chunk")))
        (.expandDim ax0 (.ref .int [1] "offs_n"))),
    .assign .bf16 [1, 1] "final_vals"
      (.full [1, 1] (.castFloat .real .bf16 (.const 0))),
    .assign .int [] "__triton_dist_control_6_0_17_0_9_start" (.constInt 0),
    .assign .int [] "__triton_dist_control_6_0_17_0_9_stop" (.ref .int [] "num_ranks"),
    .assign .nat [] "__triton_dist_control_6_0_17_0_9_step" (.constNat 1) ]

private def sArInner : List Stmt :=
  [ .assign .ptr [] "peer_ptr" (.ref .ptr [] "__triton_dist_site7_result"),
    .assign .bf16 [1, 1] "peer_vals"
      (.load .bf16
        (.ptr (.ptrAdd .scalarL (.ref .ptr [] "peer_ptr")
          (Op.ref .int [1, 1] "offset").castIntToNat))
        (.maskOther (.ref .bool [1, 1] "mask")
          (Op.broadcast (.castFloat .real .bf16 (.const (0.0 : ℝ))) [1, 1]))),
    .assign .bf16 [1, 1] "final_vals"
      (.add .bf16 (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (.ref .bf16 [1, 1] "final_vals") (.ref .bf16 [1, 1] "peer_vals")) ]

private def sArStore : List Stmt :=
  [ .store .bf16 [1, 1]
      (.region "symm_output_buffer" (Op.ref .int [1, 1] "offset").castIntToNat)
      (.ref .bf16 [1, 1] "final_vals")
      (.mask (.ref .bool [1, 1] "mask")) ]

private theorem arCode0_eq : arCode0 = sArCode0 := by rfl'
private theorem arInnerCode_eq : arInnerCode = sArInner := by rfl'
private theorem arStoreCode_eq : arStoreCode = sArStore := by rfl'

set_option maxHeartbeats 400000 in
private theorem arCode0_exec (s : BlockState)
    (h_tid : s.regs .int [] "tile_id" = some (Tile.scalar (1 : Int)))
    (h_bn : s.regs .int [] "blocks_n_per_chunk" = some (Tile.scalar (2 : Int)))
    (h_nt : s.regs .int [] "ntokens" = some (Tile.scalar (1 : Int)))
    (h_npc : s.regs .int [] "N_per_chunk" = some (Tile.scalar (2 : Int)))
    (h_N : s.regs .int [] "N" = some (Tile.scalar (2 : Int)))
    (h_nc : s.regs .int [] "n_chunk" = some (Tile.scalar (0 : Int)))
    (h_nr : s.regs .int [] "num_ranks" = some (Tile.scalar (2 : Int))) :
    ∃ s',
      stepStmts arCode0 s = some s' ∧
      stmtsFoot arCode0 s = (∅, ∅) ∧
      s'.regs .bool [1, 1] "mask" = some ⟨fun _ => Bool.true⟩ ∧
      s'.regs .int [1, 1] "offset" = some ⟨fun _ => (1 : Int)⟩ ∧
      s'.regs .bf16 [1, 1] "final_vals" = some ⟨fun _ => FloatDType.real.cast .bf16 (some 0)⟩ ∧
      s'.regs .int [] "__triton_dist_control_6_0_17_0_9_start" = some (Tile.scalar (0 : Int)) ∧
      s'.regs .int [] "__triton_dist_control_6_0_17_0_9_stop" = some (Tile.scalar (2 : Int)) ∧
      s'.regs .nat [] "__triton_dist_control_6_0_17_0_9_step" = some (Tile.scalar (1 : Nat)) := by
  rw [arCode0_eq]
  let a0 := s.setReg "tid_m" .int [] (Tile.scalar (0 : Int))
  have ha0 : stepStmt sArCode0[0] s = some a0 := by
    simp [-Tile.scalar_eta, sArCode0, a0, stepStmt, evalOp, h_tid, h_bn,
      Tile.bop, Tile.scalar, Op.tritonDiv, Op.truncDiv, Broadcast.leftIndex, Broadcast.rightIndex]
    rfl
  let a1 := a0.setReg "tid_n" .int [] (Tile.scalar (1 : Int))
  have ha1 : stepStmt sArCode0[1] a0 = some a1 := by
    have h1 : a0.regs .int [] "tile_id" = some (Tile.scalar (1 : Int)) := by
      rw [setReg_ne _ _ (by decide), h_tid]
    have h2 : a0.regs .int [] "blocks_n_per_chunk" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide), h_bn]
    simp [-Tile.scalar_eta, sArCode0, a1, stepStmt, evalOp, h1, h2,
      Tile.bop, Tile.scalar, Op.tritonMod, Op.truncMod, Broadcast.leftIndex, Broadcast.rightIndex]
    rfl
  let a2 := a1.setReg "offs_m" .int [1] ⟨fun _ => (0 : Int)⟩
  have ha2 : stepStmt sArCode0[2] a1 = some a2 := by
    have h1 : a1.regs .int [] "tid_m" = some (Tile.scalar (0 : Int)) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    simp [-Tile.scalar_eta, sArCode0, a2, stepStmt, evalOp, h1,
      Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
      Broadcast.leftIndex, Broadcast.rightIndex]
  let a3 := a2.setReg "offs_n" .int [1] ⟨fun _ => (1 : Int)⟩
  have ha3 : stepStmt sArCode0[3] a2 = some a3 := by
    have h1 : a2.regs .int [] "tid_n" = some (Tile.scalar (1 : Int)) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    simp [-Tile.scalar_eta, sArCode0, a3, stepStmt, evalOp, h1,
      Tile.bop, Tile.scalar, NumericDType.add, NumericDType.mul,
      Broadcast.leftIndex, Broadcast.rightIndex]
  let a4 := a3.setReg "mask_m" .bool [1] ⟨fun _ => Bool.true⟩
  have ha4 : stepStmt sArCode0[4] a3 = some a4 := by
    have h1 : a3.regs .int [1] "offs_m" = some ⟨fun _ => (0 : Int)⟩ := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : a3.regs .int [] "ntokens" = some (Tile.scalar (1 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), h_nt]
    simp [-Tile.scalar_eta, sArCode0, a4, stepStmt, evalOp, h1, h2,
      Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
  let a5 := a4.setReg "mask_n" .bool [1] ⟨fun _ => Bool.true⟩
  have ha5 : stepStmt sArCode0[5] a4 = some a5 := by
    have h1 : a4.regs .int [1] "offs_n" = some ⟨fun _ => (1 : Int)⟩ := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : a4.regs .int [] "N_per_chunk" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_npc]
    simp [-Tile.scalar_eta, sArCode0, a5, stepStmt, evalOp, h1, h2,
      Tile.cop, Tile.scalar, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex]
  let a6 := a5.setReg "mask" .bool [1, 1] ⟨fun _ => Bool.true⟩
  have ha6 : stepStmt sArCode0[6] a5 = some a6 := by
    have h1 : a5.regs .bool [1] "mask_m" = some ⟨fun _ => Bool.true⟩ := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : a5.regs .bool [1] "mask_n" = some ⟨fun _ => Bool.true⟩ := setReg_same ..
    conv_lhs => simp only [sArCode0, List.getElem_cons_succ, List.getElem_cons_zero, stepStmt]
    have hev : evalOp (Op.boolAnd (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.expandDim ax1 (Op.ref .bool [1] "mask_m"))
        (Op.expandDim ax0 (Op.ref .bool [1] "mask_n"))) a5 = some ⟨fun _ => Bool.true⟩ := by
      have hexp1 : evalOp (Op.expandDim ax1 (Op.ref .bool [1] "mask_m")) a5 = some ⟨fun _ => Bool.true⟩ := by
        rw [evalOp_expandDim_ax1, evalOp_ref, h1]; rfl
      have hexp2 : evalOp (Op.expandDim ax0 (Op.ref .bool [1] "mask_n")) a5 = some ⟨fun _ => Bool.true⟩ := by
        rw [evalOp_expandDim_ax0, evalOp_ref, h2]; rfl
      conv_lhs => unfold evalOp
      erw [hexp1, hexp2]; rfl
    rw [hev]; rfl
  let a7 := a6.setReg "offset" .int [1, 1] ⟨fun _ => (1 : Int)⟩
  have ha7 : stepStmt sArCode0[7] a6 = some a7 := by
    have h1 : a6.regs .int [1] "offs_m" = some ⟨fun _ => (0 : Int)⟩ := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : a6.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), h_N]
    have h3 : a6.regs .int [] "n_chunk" = some (Tile.scalar (0 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), h_nc]
    have h4 : a6.regs .int [] "N_per_chunk" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), h_npc]
    have h5 : a6.regs .int [1] "offs_n" = some ⟨fun _ => (1 : Int)⟩ := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
    conv_lhs => simp only [sArCode0, List.getElem_cons_succ, List.getElem_cons_zero, stepStmt]
    have hmul1 : evalOp (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "offs_m")) (Op.ref .int [] "N")) a6 =
        some ⟨fun _ => (0 : Int)⟩ := by
      have hexp : evalOp (Op.expandDim ax1 (Op.ref .int [1] "offs_m")) a6 = some ⟨fun _ => (0 : Int)⟩ := by
        rw [evalOp_expandDim_ax1, evalOp_ref, h1]; rfl
      conv_lhs => unfold evalOp
      erw [hexp, evalOp_ref, h2]
      simp [-Tile.scalar_eta, Tile.bop, Tile.scalar, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex]
    have hmul2 : evalOp (Op.mul .int .nil (Op.ref .int [] "n_chunk") (Op.ref .int [] "N_per_chunk")) a6 =
        some (Tile.scalar (0 : Int)) := by
      simp [-Tile.scalar_eta, h3, h4, Tile.bop, Tile.scalar, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex]
    have hev : evalOp (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.add .int .scalarR
          (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "offs_m")) (Op.ref .int [] "N"))
          (Op.mul .int .nil (Op.ref .int [] "n_chunk") (Op.ref .int [] "N_per_chunk")))
        (Op.expandDim ax0 (Op.ref .int [1] "offs_n"))) a6 = some ⟨fun _ => (1 : Int)⟩ := by
      have hexp2 : evalOp (Op.expandDim ax0 (Op.ref .int [1] "offs_n")) a6 = some ⟨fun _ => (1 : Int)⟩ := by
        rw [evalOp_expandDim_ax0, evalOp_ref, h5]; rfl
      have hadd1 : evalOp (Op.add .int .scalarR
          (Op.mul .int .scalarR (Op.expandDim ax1 (Op.ref .int [1] "offs_m")) (Op.ref .int [] "N"))
          (Op.mul .int .nil (Op.ref .int [] "n_chunk") (Op.ref .int [] "N_per_chunk"))) a6 =
          some ⟨fun _ => (0 : Int)⟩ := by
        conv_lhs => unfold evalOp
        erw [hmul1, hmul2]
        simp [-Tile.scalar_eta, Tile.bop, Tile.scalar, NumericDType.add,
          Broadcast.leftIndex, Broadcast.rightIndex]
      conv_lhs => unfold evalOp
      erw [hadd1, hexp2]
      rfl
    rw [hev]; rfl
  let a8 := a7.setReg "final_vals" .bf16 [1, 1] ⟨fun _ => FloatDType.real.cast .bf16 (some 0)⟩
  have ha8 : stepStmt sArCode0[8] a7 = some a8 := by
    have hc : evalOp (Op.castFloat .real .bf16 (Op.const 0)) a7 =
        some (Tile.scalar (FloatDType.real.cast .bf16 (some 0))) := by
      rw [evalOp_castFloat_real_bf16]; simp [-Tile.scalar_eta, evalOp, Tile.scalar]
    have hfull : evalOp (Op.full [1, 1] (Op.castFloat .real .bf16 (Op.const 0))) a7 =
        some ⟨fun _ => FloatDType.real.cast .bf16 (some 0)⟩ := by
      conv_lhs => unfold evalOp
      rw [hc]; rfl
    conv_lhs => simp only [sArCode0, List.getElem_cons_succ, List.getElem_cons_zero, stepStmt]
    erw [hfull]; rfl
  let a9 := a8.setReg "__triton_dist_control_6_0_17_0_9_start" .int [] (Tile.scalar (0 : Int))
  have ha9 : stepStmt sArCode0[9] a8 = some a9 := by
    simp [-Tile.scalar_eta, sArCode0, a9, stepStmt, evalOp, Tile.scalar]
  let a10 := a9.setReg "__triton_dist_control_6_0_17_0_9_stop" .int [] (Tile.scalar (2 : Int))
  have ha10 : stepStmt sArCode0[10] a9 = some a10 := by
    have h1 : a9.regs .int [] "num_ranks" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
        setReg_ne _ _ (by decide), h_nr]
    simp [-Tile.scalar_eta, sArCode0, a10, stepStmt, h1]
  let a11 := a10.setReg "__triton_dist_control_6_0_17_0_9_step" .nat [] (Tile.scalar (1 : Nat))
  have ha11 : stepStmt sArCode0[11] a10 = some a11 := by
    simp [-Tile.scalar_eta, sArCode0, a11, stepStmt, Tile.scalar]
  refine ⟨a11, ?_, stmtsFoot_of_pure sArCode0 (by decide) s, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact stepStmts_cons_eq ha0 (stepStmts_cons_eq ha1 (stepStmts_cons_eq ha2
      (stepStmts_cons_eq ha3 (stepStmts_cons_eq ha4 (stepStmts_cons_eq ha5
      (stepStmts_cons_eq ha6 (stepStmts_cons_eq ha7 (stepStmts_cons_eq ha8
      (stepStmts_cons_eq ha9 (stepStmts_cons_eq ha10 (stepStmts_cons_eq ha11 stepStmts.nil)))))))))))
  · rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
      setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
  · rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
      setReg_ne _ _ (by decide)]; exact setReg_same ..
  · rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
  · rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
  · rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
  · exact setReg_same ..

private theorem arInner_exec (reg : RegionName) (vFinal : Tile .bf16 [1, 1]) (s : BlockState)
    (h_site7 : s.regs .ptr [] "__triton_dist_site7_result" = some (Tile.scalar (reg, (0 : Nat))))
    (h_off : s.regs .int [1, 1] "offset" = some ⟨fun _ => (1 : Int)⟩)
    (h_mask : s.regs .bool [1, 1] "mask" = some ⟨fun _ => Bool.true⟩)
    (h_fv : s.regs .bf16 [1, 1] "final_vals" = some vFinal) :
    ∃ s' vFinal',
      stepStmts arInnerCode s = some s' ∧
      stmtsFoot arInnerCode s = ({(reg, (1 : Nat))}, ∅) ∧
      s'.regs .int [1, 1] "offset" = some ⟨fun _ => (1 : Int)⟩ ∧
      s'.regs .bool [1, 1] "mask" = some ⟨fun _ => Bool.true⟩ ∧
      s'.regs .bf16 [1, 1] "final_vals" = some vFinal' := by
  rw [arInnerCode_eq]
  let a0 := s.setReg "peer_ptr" .ptr [] (Tile.scalar (reg, (0 : Nat)))
  have ha0 : stepStmt sArInner[0] s = some a0 := by
    simp [-Tile.scalar_eta, sArInner, a0, stepStmt, h_site7]
  have hptrs : evalOp (Op.ptrAdd .scalarL (Op.ref .ptr [] "peer_ptr")
      (Op.ref .int [1, 1] "offset").castIntToNat) a0 = some ⟨fun _ => (reg, (1 : Nat))⟩ := by
    have h1 : a0.regs .ptr [] "peer_ptr" = some (Tile.scalar (reg, (0 : Nat))) := setReg_same ..
    have h2 : a0.regs .int [1, 1] "offset" = some ⟨fun _ => (1 : Int)⟩ := by
      rw [setReg_ne _ _ (by decide), h_off]
    simp [-Tile.scalar_eta, evalOp, h1, h2, Tile.ptrAdd, Tile.scalar,
      Broadcast.leftIndex, Broadcast.rightIndex]
  have hmask : evalOp (Op.ref .bool [1, 1] "mask") a0 = some ⟨fun _ => Bool.true⟩ := by
    rw [evalOp_ref, setReg_ne _ _ (by decide), h_mask]
  have hother : evalOp (Op.broadcast (Op.castFloat .real .bf16 (Op.const (0.0 : ℝ))) [1, 1]) a0 =
      some ⟨fun _ => FloatDType.real.cast .bf16 (some (0.0 : ℝ))⟩ := by
    have hc : evalOp (Op.castFloat .real .bf16 (Op.const (0.0 : ℝ))) a0 =
        some (Tile.scalar (FloatDType.real.cast .bf16 (some (0.0 : ℝ)))) := by
      rw [evalOp_castFloat_real_bf16]; simp [-Tile.scalar_eta, evalOp, Tile.scalar]
    conv_lhs => unfold evalOp
    rw [hc]; simp [-Tile.scalar_eta, Tile.scalar]
  let vPeer : Tile .bf16 [1, 1] := ⟨fun _ => a0.readMemValue .bf16 reg 1⟩
  let a1 := a0.setReg "peer_vals" .bf16 [1, 1] vPeer
  have ha1 : stepStmt sArInner[1] a0 = some a1 := by
    have hld : evalOp (.load .bf16
        (.ptr (.ptrAdd .scalarL (.ref .ptr [] "peer_ptr")
          (Op.ref .int [1, 1] "offset").castIntToNat))
        (.maskOther (.ref .bool [1, 1] "mask")
          (Op.broadcast (.castFloat .real .bf16 (.const (0.0 : ℝ))) [1, 1]))) a0 = some vPeer := by
      conv_lhs => unfold evalOp
      simp only [hptrs, hmask, Option.bind_eq_bind, Option.bind]
      erw [hother]
      rfl
    conv_lhs => simp only [sArInner, List.getElem_cons_succ, List.getElem_cons_zero, stepStmt]
    rw [hld]; rfl
  have ha1_foot : stmtFoot sArInner[1] a0 = ({(reg, (1 : Nat))}, ∅) := by
    simp only [sArInner, List.getElem_cons_succ, List.getElem_cons_zero, stmtFoot]
    have hpr : opReads (Op.ptrAdd .scalarL (Op.ref .ptr [] "peer_ptr")
        (Op.ref .int [1, 1] "offset").castIntToNat) a0 = ∅ := opReads_of_pureOp _ (by decide) a0
    have hmr : opReads (Op.ref .bool [1, 1] "mask") a0 = ∅ := opReads_of_pureOp _ (by decide) a0
    ext q
    · rw [opReads, hpr, hmr]
      rw [opReads_of_pureOp _ (by decide) a0]
      simp only [accessCells, hptrs, MaskOpt.Active, hmask,
        Set.empty_union, Set.union_empty, Set.mem_singleton_iff]
      constructor
      · rintro ⟨_, hq, _, _, rfl⟩; cases hq; rfl
      · rintro rfl; exact ⟨_, rfl, (0, (0, PUnit.unit)), by simp, rfl⟩
    · simp
  let vNext : Tile .bf16 [1, 1] := ⟨fun i => NumericDType.add .bf16 (vFinal.data i) (vPeer.data i)⟩
  let a2 := a1.setReg "final_vals" .bf16 [1, 1] vNext
  have ha2 : stepStmt sArInner[2] a1 = some a2 := by
    have h1 : a1.regs .bf16 [1, 1] "final_vals" = some vFinal := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_fv]
    have h2 : a1.regs .bf16 [1, 1] "peer_vals" = some vPeer := setReg_same ..
    simp [-Tile.scalar_eta, sArInner, a2, vNext, stepStmt, h1, h2,
      Tile.bop, Broadcast.leftIndex, Broadcast.rightIndex]
  refine ⟨a2, vNext, stepStmts_cons_eq ha0 (stepStmts_cons_eq ha1 (stepStmts_cons_eq ha2 stepStmts.nil)),
    ?_, ?_, ?_, setReg_same ..⟩
  · change stmtsFoot [sArInner[0], sArInner[1], sArInner[2]] s = _
    rw [stmtsFoot_cons_empty ha0 (stmtFoot_assign_pure (by simp [opReads]))]
    rw [stmtsFoot]
    simp only [ha1, ha1_foot, Foot.seq]
    rw [stmtsFoot_cons_empty ha2 (stmtFoot_assign_pure (by simp [opReads])), stmtsFoot]
    simp
  · rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_off]
  · rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), h_mask]

private theorem arStore_exec (vFinal : Tile .bf16 [1, 1]) (s : BlockState)
    (h_off : s.regs .int [1, 1] "offset" = some ⟨fun _ => (1 : Int)⟩)
    (h_mask : s.regs .bool [1, 1] "mask" = some ⟨fun _ => Bool.true⟩)
    (h_fv : s.regs .bf16 [1, 1] "final_vals" = some vFinal) :
    ∃ s',
      stepStmts arStoreCode s = some s' ∧
      stmtsFoot arStoreCode s = (∅, {(("symm_output_buffer" : RegionName), (1 : Nat))}) := by
  rw [arStoreCode_eq]
  have hoff : evalOp (Op.ref .int [1, 1] "offset").castIntToNat s = some ⟨fun _ => (1 : Nat)⟩ := by
    rw [evalOp_castIntToNat, evalOp_ref, h_off]; rfl
  have hfv : evalOp (Op.ref .bf16 [1, 1] "final_vals") s = some vFinal := by
    rw [evalOp_ref, h_fv]
  have hmask : evalOp (Op.ref .bool [1, 1] "mask") s = some ⟨fun _ => Bool.true⟩ := by
    rw [evalOp_ref, h_mask]
  let a0 := s.writeMemTyped .bf16 "symm_output_buffer" 1 (vFinal.data (0, (0, PUnit.unit)))
  have ha0 : stepStmt sArStore[0] s = some a0 := by
    conv_lhs => simp only [sArStore, List.getElem_cons_zero, stepStmt]
    rw [hfv, hmask, hoff]; rfl
  have ha0_foot : stmtFoot sArStore[0] s = (∅, {(("symm_output_buffer" : RegionName), (1 : Nat))}) := by
    simp only [sArStore, List.getElem_cons_zero, stmtFoot]
    ext q
    · simp [memReads, maskReads, opReads]
    · simp only [accessCells, hoff, MaskOpt.Active, hmask, Set.mem_singleton_iff]
      constructor
      · rintro ⟨_, hq, _, _, rfl⟩; cases hq; rfl
      · rintro rfl; exact ⟨_, rfl, (0, (0, PUnit.unit)), by simp, rfl⟩
  refine ⟨a0, stepStmts_cons_eq ha0 stepStmts.nil, ?_⟩
  change stmtsFoot [sArStore[0]] s = _
  rw [stmtsFoot]
  simp [ha0, ha0_foot, stmtsFoot, Foot.seq]

/-! ### `Cursor.prepare` cuts on compiled `arBody` -/

open private DistState.write DistState.project ViewName.unpack ViewName.spaceAt ViewName.ctaSpace ViewName.splitPrefix ViewName.joinPrefix from VeriTile.Dist.State
open private Advance Advance.more Advance.cut visitWork visitNodes visitNode visitSite visitIterations Prefix.run lowerSite
  lowerDL lowerExtra threadCoord CallSite.operandType CallSite.checkedReading operandName readOperand pointerAddr operandAddress operandValue
  operandNat scalarAddress iterationBindings intReg natReg noAtomicStmt gridFlag from VeriTile.Dist.Frontend.TritonDist.Segments
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram

private theorem prepare_enter_eq (r p : Fin 2) (k : Cursor)
    (hk : k.wholeSimt = Bool.false) (hinv : k.invalid = Bool.false) (hret : k.returned = none) (s : BlockState) :
    k.prepare (arArgs r p) s = visitWork (arArgs r p) k.work ⟨s, []⟩ { k with work := [] } := by
  fin_cases r <;> fin_cases p <;>
  simp [Cursor.prepare, Cursor.enter, arArgs, cta, Agent.cta?, Agent.rankOf, hk, hinv, hret, guard, bind, pure]

private theorem operandType_mem {site : CallSite} {src : Lean.Syntax} {r : ResultRegister}
    (ho : CallSite.operandType site src = some r) : r ∈ site.operandTypes := by
  unfold CallSite.operandType at ho
  cases hnm : operandName src with
  | none => simp [hnm] at ho
  | some nm => simp [hnm] at ho; exact List.mem_of_find?_eq_some ho

private theorem operandValue_congr {s t : BlockState} {site : CallSite} {src : Lean.Syntax} {l : Nat}
    (h : ∀ r ∈ site.operandTypes, s.regs r.dtype r.shape r.name = t.regs r.dtype r.shape r.name) :
    operandValue s site src l = operandValue t site src l := by
  unfold operandValue
  cases ho : CallSite.operandType site src with
  | none => rfl
  | some r => simp [readOperand, h r (operandType_mem ho)]

private theorem operandAddress_congr {s t : BlockState} {site : CallSite} {args : LaunchArgs} {src : Lean.Syntax}
    (h : ∀ r ∈ site.operandTypes, s.regs r.dtype r.shape r.name = t.regs r.dtype r.shape r.name) :
    operandAddress s site args src = operandAddress t site args src := by
  funext l; unfold operandAddress; rw [operandValue_congr h]

private theorem scalarAddress_congr {s t : BlockState} {site : CallSite} {args : LaunchArgs} {src : Lean.Syntax}
    (h : ∀ r ∈ site.operandTypes, s.regs r.dtype r.shape r.name = t.regs r.dtype r.shape r.name) :
    scalarAddress s site args src = scalarAddress t site args src := by
  unfold scalarAddress; rw [operandAddress_congr h]

private theorem operandNat_congr {s t : BlockState} {site : CallSite} {src : Lean.Syntax}
    (h : ∀ r ∈ site.operandTypes, s.regs r.dtype r.shape r.name = t.regs r.dtype r.shape r.name) :
    operandNat s site src = operandNat t site src := by
  unfold operandNat
  cases ho : CallSite.operandType site src with
  | none => rfl
  | some r => simp [readOperand, h r (operandType_mem ho)]

private theorem lowerSite_dl_congr {args : LaunchArgs} {pc : Cursor} {s t : BlockState} {site : CallSite}
    {c : DL.Call} (hc : site.call = .dl c)
    (h : ∀ r ∈ site.operandTypes, s.regs r.dtype r.shape r.name = t.regs r.dtype r.shape r.name) :
    lowerSite args pc s site = lowerSite args pc t site := by
  unfold lowerSite; rw [hc]; dsimp only; unfold lowerDL
  have h1 : scalarAddress s site args = scalarAddress t site args := funext fun _ => scalarAddress_congr h
  have h2 : operandNat s site = operandNat t site := funext fun _ => operandNat_congr h
  rw [h1, h2]

private theorem lowerSite_gridBarrier_congr {args : LaunchArgs} {pc : Cursor} {s t : BlockState}
    {site : CallSite} {flag : Lean.Syntax} (hc : site.call = .gridBarrier flag)
    (hpoll : pc.gridPoll = Bool.false)
    (htrue : ∀ r, CallSite.operandType site flag = some r → s.regs .bool [] r.name = some (Tile.scalar Bool.true))
    (h : ∀ r, CallSite.operandType site flag = some r → s.regs .bool [] r.name = t.regs .bool [] r.name) :
    lowerSite args pc s site = lowerSite args pc t site := by
  unfold lowerSite; rw [hc]; dsimp only
  cases ho : CallSite.operandType site flag with
  | none => simp [gridFlag, ho, hpoll]
  | some r =>
    have hs := htrue r ho
    have ht := (h r ho).symm.trans hs
    simp [gridFlag, ho, hpoll, hs, ht]

private theorem lowerSite_extra_congr {args : LaunchArgs} {pc : Cursor} {s t : BlockState}
    {site : CallSite} {c : LanguageExtra.Call}
    (hnoMask : (match c with | .memory _ none _ _ => True | .ldAcquireSpin .. => True | .wait .. => True | _ => False))
    (hc : site.call = .extra c)
    (h : ∀ r ∈ site.operandTypes, s.regs r.dtype r.shape r.name = t.regs r.dtype r.shape r.name) :
    lowerSite args pc s site = lowerSite args pc t site := by
  unfold lowerSite; rw [hc]; dsimp only; unfold lowerExtra
  have h1 : operandAddress s site args = operandAddress t site args := funext fun _ => operandAddress_congr h
  have h2 : operandValue s site = operandValue t site := funext fun _ => funext fun _ => operandValue_congr h
  have h3 : operandNat s site = operandNat t site := funext fun _ => operandNat_congr h
  let c1 : LanguageExtra.Context MemCell :=
    { agent := args.agent
      symmetric := args.symmetric
      laneCount := fun src => (CallSite.operandType site src).map (·.shape.allIndices.length)
      evalAddr := operandAddress s site args
      evalValue := operandValue s site
      evalMask := fun src => (do let r ← CallSite.operandType site src; let t' ← s.regs .bool r.shape r.name; return r.shape.allIndices.map t'.data)
      evalWordValue := operandNat s site
      threadCoord := threadCoord args.agent
      signalRegion := fun p => (CallSite.checkedReading site args.signalRegion p).join
      round := if pc.wholeSimt then some ⟨pc.ctaPhase + 1, args.threadCount⟩ else none }
  let c2 : LanguageExtra.Context MemCell :=
    { agent := args.agent
      symmetric := args.symmetric
      laneCount := fun src => (CallSite.operandType site src).map (·.shape.allIndices.length)
      evalAddr := operandAddress t site args
      evalValue := operandValue t site
      evalMask := fun src => (do let r ← CallSite.operandType site src; let t' ← t.regs .bool r.shape r.name; return r.shape.allIndices.map t'.data)
      evalWordValue := operandNat t site
      threadCoord := threadCoord args.agent
      signalRegion := fun p => (CallSite.checkedReading site args.signalRegion p).join
      round := if pc.wholeSimt then some ⟨pc.ctaPhase + 1, args.threadCount⟩ else none }
  have hcongr := le_call_lower_congr (α := MemCell) (c1 := c1) (c2 := c2) (call := c)
    rfl rfl rfl h1 h2 h3 rfl rfl rfl hnoMask
  cases c with
  | memory ptr mask mode op =>
    dsimp only
    rw [hcongr.1]
  | ldAcquireSpin ptr thr cmp =>
    dsimp only
    rw [hcongr.2]
  | wait ptr thr cmp mode =>
    dsimp only
    rw [hcongr.1]
  | _ => exact False.elim hnoMask

private theorem lowerSite_extra_wait_eq {args : LaunchArgs} {pc : Cursor} {s : BlockState}
    {site : CallSite} {ptr thr : Lean.Syntax} {cmp : Cmp} {mode : Mode} {e : Event}
    (hc : site.call = .extra (.wait ptr thr cmp mode))
    (fAddr : Lean.Syntax → Nat → Option Addr) (fVal : Lean.Syntax → Option Nat)
    (h1 : operandAddress s site args = fAddr)
    (h3 : operandNat s site = fVal)
    (hlow : (LanguageExtra.Call.wait ptr thr cmp mode).lower
        { agent := args.agent
          symmetric := args.symmetric
          laneCount := fun src => (CallSite.operandType site src).map (·.shape.allIndices.length)
          evalAddr := fAddr
          evalValue := operandValue s site
          evalMask := fun _ => none
          evalWordValue := fVal
          threadCoord := threadCoord args.agent
          signalRegion := fun p => (CallSite.checkedReading site args.signalRegion p).join
          round := if pc.wholeSimt then some ⟨pc.ctaPhase + 1, args.threadCount⟩ else none } =
        some (.step [e])) :
    lowerSite args pc s site = some (pc, [.emit { head := .mk e none }]) := by
  unfold lowerSite; rw [hc]; dsimp only; unfold lowerExtra
  have hcongr := le_call_lower_congr (α := MemCell)
    (c1 := { agent := args.agent
             symmetric := args.symmetric
             laneCount := fun src => (CallSite.operandType site src).map (·.shape.allIndices.length)
             evalAddr := operandAddress s site args
             evalValue := operandValue s site
             evalMask := fun src => (do let r ← CallSite.operandType site src; let t' ← s.regs .bool r.shape r.name; return r.shape.allIndices.map t'.data)
             evalWordValue := operandNat s site
             threadCoord := threadCoord args.agent
             signalRegion := fun p => (CallSite.checkedReading site args.signalRegion p).join
             round := if pc.wholeSimt then some ⟨pc.ctaPhase + 1, args.threadCount⟩ else none })
    (c2 := { agent := args.agent
             symmetric := args.symmetric
             laneCount := fun src => (CallSite.operandType site src).map (·.shape.allIndices.length)
             evalAddr := fAddr
             evalValue := operandValue s site
             evalMask := fun _ => none
             evalWordValue := fVal
             threadCoord := threadCoord args.agent
             signalRegion := fun p => (CallSite.checkedReading site args.signalRegion p).join
             round := if pc.wholeSimt then some ⟨pc.ctaPhase + 1, args.threadCount⟩ else none })
    rfl rfl rfl h1 rfl h3 rfl rfl rfl (call := .wait ptr thr cmp mode) trivial
  dsimp only
  rw [hcongr.1, hlow]; rfl

/-- Pure dummy view agreeing with `initState.view (cta r p)` on all registers
and launch coordinates (zero memory reads on Cut 0). -/
private noncomputable def pureView (r p : Fin 2) : BlockState where
  regs := initRegs r.val
  pids := DistState.programIds [p.val]
  numPids := fun ax => if ax = 0 then 2 else 1
  mem _ _ := .of .nat 0
  undef _ _ := 0

/-- Core scalar registers invariant across every cut of `arBody` after Cut 0. -/
private structure CoreRegs (p : Fin 2) (s : BlockState) : Prop where
  r_pid : s.regs .nat [] "pid" = some (Tile.scalar p.val)
  r_npid : s.regs .nat [] "npid" = some (Tile.scalar (2 : Nat))
  r_nt : s.regs .int [] "ntokens" = some (Tile.scalar (1 : Int))
  r_N : s.regs .int [] "N" = some (Tile.scalar (2 : Int))
  r_npc : s.regs .int [] "N_per_chunk" = some (Tile.scalar (2 : Int))
  r_sn : s.regs .int [] "stride_n" = some (Tile.scalar (1 : Int))
  r_bm : s.regs .int [] "blocks_m" = some (Tile.scalar (1 : Int))
  r_bn : s.regs .int [] "blocks_n_per_chunk" = some (Tile.scalar (2 : Int))
  r_nc : s.regs .int [] "n_chunk" = some (Tile.scalar (0 : Int))
  r_nr : s.regs .int [] "num_ranks" = some (Tile.scalar (2 : Int))

private def gWaitGemm (r : Fin 2) : SiteGroup :=
  { head := .mk (.wait (.word ⟨.global r.val, "gemm_done_flag_ptr", 0⟩) .eq 1 (.atomic .gpu .acquire)) none }

private def gStoreTopk (r : Fin 2) : SiteGroup :=
  { head := .mk (.access .store ⟨.global r.val, "topk_done_ptr", 0⟩ (.atomic .sys .release)) (some (.of .nat 1)) }

private def gPollTopk (peer : Fin 2) : SiteGroup :=
  { head := .mk (.wait (.word ⟨.global peer.val, "topk_done_ptr", 0⟩) .eq 1 (.atomic .sys .acquire)) none }

private def gBumpGrid (r : Fin 2) : SiteGroup :=
  { head := .mk (.bump ⟨.rendezvous (2 * r.val), .add, 1, .atomic .gpu .release⟩) none }

private def gWaitGrid (r : Fin 2) : SiteGroup :=
  { head := .mk (.wait (.rendezvous (2 * r.val)) .ge 2 (.atomic .gpu .acquire)) none }

private def bind0Stmt : Stmt :=
  .assign .nat [] "__triton_dist_site0_result" (.constNat 0)

private def branchYes : List Node :=
  match (loopBody[7]? : Option Node) with | some (.branch _ y _) => y | _ => []

private def peerLoopBody : List Node :=
  match (branchYes[3]? : Option Node) with | some (.loop _ _ b) => b | _ => []

private def arInnerNodes : List Node :=
  match (arLoopNodes[1]? : Option Node) with | some (.loop _ _ b) => b | _ => []

private def k0 : Cursor :=
  { work := [.finishWait 0, .code [.code [bind0Stmt]], .code (loopBody.drop 2),
             .iterations [] loopBody, .code []] }

private def k1_p0 : Cursor :=
  { waits := [0]
    work := [.code (branchYes.drop 2), .code (loopBody.drop 8),
             .iterations [] loopBody, .code []] }

private def k1_p1 (r : Fin 2) : Cursor :=
  { waits := [0]
    gridPhase := 1
    work := [.emit (gWaitGrid r), .code (loopBody.drop 10),
             .iterations [] loopBody, .code []] }

private def k2_10 : Cursor :=
  { waits := [0]
    work := [.code [], .iterations [.assign .int [] "peer" (.constInt 1)] peerLoopBody,
             .code [], .code (loopBody.drop 8), .iterations [] loopBody, .code []] }

private def k3_10 : Cursor :=
  { waits := [0]
    work := [.code [], .iterations [] peerLoopBody,
             .code [], .code (loopBody.drop 8), .iterations [] loopBody, .code []] }

private def k4_10 : Cursor :=
  { waits := [0]
    gridPhase := 1
    work := [.emit (gWaitGrid 1), .code (loopBody.drop 10),
             .iterations [] loopBody, .code []] }

private def k2_11 : Cursor :=
  { waits := [0]
    gridPhase := 1
    work := [.code (loopBody.drop 10), .iterations [] loopBody, .code []] }

private theorem prefixRun_eq {p : Prefix} {code : List Stmt} {s' : BlockState}
    (hno : noAtomicStmts code = Bool.true) (hrun : stepStmts code p.state = some s') :
    Prefix.run p code = some ⟨s', p.code ++ code⟩ := by
  unfold Prefix.run
  simp only [hno, stepPrefixCode_eq, hrun, guard, ite_true, bind, pure, Option.bind_some]

private theorem arArgs_byteRange (r p : Fin 2) : (arArgs r p).ByteRangeRespects ∅ := by
  intro _ _ _ _ _ _; rfl

/-- Cut 0 for all 4 CTAs: pure scalar prologue + `n_chunk = 0` header up to `dl.wait` (`site 0`). -/
private theorem cut0_prepare (r p : Fin 2) (s : BlockState)
    (hagree : BlockAgree ∅ (pureView r p) s) :
    ∃ cut,
      arBody.start.prepare (arArgs r p) s = some cut ∧
      cut.next = some (gWaitGemm r, k0) ∧
      cut.evaluated.code.all pureStmt = Bool.true ∧
      CoreRegs p cut.evaluated.state := by
  have hpure : ∃ c0, arBody.start.prepare (arArgs r p) (pureView r p) = some c0 ∧
      c0.next = some (gWaitGemm r, k0) ∧
      c0.evaluated.code.all pureStmt = Bool.true ∧
      CoreRegs p c0.evaluated.state := by
    have hnext_all : (arBody.start.prepare (arArgs r p) (pureView r p)).map (·.next) =
        some (some (gWaitGemm r, k0)) := by fin_cases r <;> fin_cases p <;> rfl'
    have hcode_all : (arBody.start.prepare (arArgs r p) (pureView r p)).map
        (fun c => c.evaluated.code.all pureStmt) = some Bool.true := by fin_cases r <;> fin_cases p <;> rfl'
    have hpid : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .nat [] "pid") = some (Tile.scalar p.val) := by fin_cases r <;> fin_cases p <;> rfl'
    have hnpid : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .nat [] "npid") = some (Tile.scalar (2 : Nat)) := by fin_cases r <;> fin_cases p <;> rfl'
    have hnt : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .int [] "ntokens") = some (Tile.scalar (1 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
    have hN : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .int [] "N") = some (Tile.scalar (2 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
    have hnpc : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .int [] "N_per_chunk") = some (Tile.scalar (2 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
    have hsn : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .int [] "stride_n") = some (Tile.scalar (1 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
    have hbm : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .int [] "blocks_m") = some (Tile.scalar (1 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
    have hbn : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .int [] "blocks_n_per_chunk") = some (Tile.scalar (2 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
    have hnc : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .int [] "n_chunk") = some (Tile.scalar (0 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
    have hnr : (arBody.start.prepare (arArgs r p) (pureView r p)).bind
        (fun c => c.evaluated.state.regs .int [] "num_ranks") = some (Tile.scalar (2 : Int)) := by fin_cases r <;> fin_cases p <;> rfl'
    cases h : arBody.start.prepare (arArgs r p) (pureView r p) with
    | none => simp [h] at hnext_all
    | some c0 =>
      simp only [h, Option.map_some, Option.bind_some, Option.some.injEq] at hnext_all hcode_all hpid hnpid hnt hN hnpc hsn hbm hbn hnc hnr
      exact ⟨c0, rfl, hnext_all, hcode_all, ⟨hpid, hnpid, hnt, hN, hnpc, hsn, hbm, hbn, hnc, hnr⟩⟩
  obtain ⟨c0, hc0, hnext, hcode, hcore⟩ := hpure
  have hent : arBody.start.enter (pureView r p) = some (pureView r p) := rfl
  have hfoot : (stmtsFoot c0.evaluated.code (pureView r p)).1 ⊆ ∅ := by
    rw [stmtsFoot_of_pure _ hcode]
  obtain ⟨cut, hcut, hcut_next, hcut_code, hcut_ag⟩ :=
    Cursor.prepare_frame (arArgs_byteRange r p) hc0 hent hagree hfoot
  refine ⟨cut, hcut, hcut_next.trans hnext, hcut_code ▸ hcode, ?_⟩
  have hregs : cut.evaluated.state.regs = c0.evaluated.state.regs := hcut_ag.2.1.symm
  exact
    { r_pid := by rw [hregs]; exact hcore.r_pid
      r_npid := by rw [hregs]; exact hcore.r_npid
      r_nt := by rw [hregs]; exact hcore.r_nt
      r_N := by rw [hregs]; exact hcore.r_N
      r_npc := by rw [hregs]; exact hcore.r_npc
      r_sn := by rw [hregs]; exact hcore.r_sn
      r_bm := by rw [hregs]; exact hcore.r_bm
      r_bn := by rw [hregs]; exact hcore.r_bn
      r_nc := by rw [hregs]; exact hcore.r_nc
      r_nr := by rw [hregs]; exact hcore.r_nr }

private def cut1PreCode : List Stmt :=
  [bind0Stmt] ++
  (match (loopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []) ++
  [.assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")] ++
  (match (loopBody[4]? : Option Node) with | some (.code ss) => ss | _ => []) ++
  [.assign .ptr [] "__triton_dist_site2_result" (.ref .ptr [] "__triton_dist_site2_arg0")]

private theorem k0_to_local (r p : Fin 2) (s : BlockState) (hc : CoreRegs p s) :
    ∃ sMid preCode,
      k0.prepare (arArgs r p) s =
        (do
          let adv ← visitNodes (arArgs r p) (loopBody.drop 6) ⟨sMid, preCode⟩ { waits := [0], work := [] }
          match adv with
          | Advance.more p' k' => visitWork (arArgs r p) [.iterations [] loopBody, .code []] p' k'
          | Advance.cut p' evt k' => some ⟨p', some (evt, { k' with work := k'.work ++ [.iterations [] loopBody, .code []] })⟩) ∧
      stepStmts preCode s = some sMid ∧
      preCode.all pureStmt = Bool.true ∧
      LocalRegs p sMid ∧
      CoreRegs p sMid := by
  let b0 := s.setReg "__triton_dist_site0_result" .nat [] (Tile.scalar (0 : Nat))
  let b1 := b0.setReg "token" .nat [] (Tile.scalar (0 : Nat))
  let b2 := b1.setReg "offs_n_chunk" .int [] (Tile.scalar (0 : Int))
  let b3 := b2.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat)))
  let b4 := b3.setReg "__triton_dist_site1_result" .ptr [] (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat)))
  let b5 := b4.setReg "input_this_chunk_ptr" .ptr [] (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat)))
  let b6 := b5.setReg "__triton_dist_site2_arg0" .ptr [] (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat)))
  let b7 := b6.setReg "__triton_dist_site2_result" .ptr [] (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat)))
  have h0 : stepStmt bind0Stmt s = some b0 := by simp [-Tile.scalar_eta, bind0Stmt, b0, stepStmt, Tile.scalar]
  have hlb2_code : (match (loopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []) =
      [ .assign .nat [] "token" (.ref .nat [] "__triton_dist_site0_result"),
        .assign .int [] "offs_n_chunk"
          (.mul .int .nil (.mul .int .nil (.ref .int [] "n_chunk") (.ref .int [] "N_per_chunk")) (.ref .int [] "stride_n")),
        .assign .ptr [] "__triton_dist_site1_arg0"
          (.ptrAdd .nil (.ptrBase ("grouped_gemm_out_ptr" : RegionName)) (Op.ref .int [] "offs_n_chunk").castIntToNat) ] := by rfl'
  have hlb4_code : (match (loopBody[4]? : Option Node) with | some (.code ss) => ss | _ => []) =
      [ .assign .ptr [] "input_this_chunk_ptr" (.ref .ptr [] "__triton_dist_site1_result"),
        .assign .ptr [] "__triton_dist_site2_arg0"
          (.ptrAdd .nil (.ptrBase ("symm_reduce_buffer" : RegionName)) (Op.ref .int [] "offs_n_chunk").castIntToNat) ] := by rfl'
  have hs1 : stepStmts (match (loopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []) b0 = some b3 := by
    rw [hlb2_code]
    have ha : stepStmt (.assign .nat [] "token" (.ref .nat [] "__triton_dist_site0_result")) b0 = some b1 := by
      simp [-Tile.scalar_eta, b1, b0, stepStmt, BlockState.setReg]
    have hb : stepStmt (.assign .int [] "offs_n_chunk"
        (.mul .int .nil (.mul .int .nil (.ref .int [] "n_chunk") (.ref .int [] "N_per_chunk")) (.ref .int [] "stride_n"))) b1 = some b2 := by
      have hnc : b1.regs .int [] "n_chunk" = some (Tile.scalar (0 : Int)) := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hc.r_nc]
      have hnpc : b1.regs .int [] "N_per_chunk" = some (Tile.scalar (2 : Int)) := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hc.r_npc]
      have hsn : b1.regs .int [] "stride_n" = some (Tile.scalar (1 : Int)) := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hc.r_sn]
      simp [-Tile.scalar_eta, b2, stepStmt, hnc, hnpc, hsn, Tile.bop, Tile.scalar,
        NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex]
    have hc' : stepStmt (.assign .ptr [] "__triton_dist_site1_arg0"
        (.ptrAdd .nil (.ptrBase ("grouped_gemm_out_ptr" : RegionName)) (Op.ref .int [] "offs_n_chunk").castIntToNat)) b2 = some b3 := by
      have hoff : b2.regs .int [] "offs_n_chunk" = some (Tile.scalar (0 : Int)) := setReg_same ..
      simp [-Tile.scalar_eta, b3, stepStmt, evalOp, hoff, Tile.ptrAdd, Tile.scalar,
        Broadcast.leftIndex, Broadcast.rightIndex]
    exact stepStmts_cons_eq ha (stepStmts_cons_eq hb (stepStmts_cons_eq hc' stepStmts.nil))
  have hs1_res : stepStmt (.assign .ptr [] "__triton_dist_site1_result"
      (.ref .ptr [] "__triton_dist_site1_arg0")) b3 = some b4 := by
    have harg : b3.regs .ptr [] "__triton_dist_site1_arg0" =
        some (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat))) := setReg_same ..
    simp [-Tile.scalar_eta, b4, stepStmt, evalOp, harg]
  have hs2 : stepStmts (match (loopBody[4]? : Option Node) with | some (.code ss) => ss | _ => []) b4 = some b6 := by
    rw [hlb4_code]
    have ha : stepStmt (.assign .ptr [] "input_this_chunk_ptr" (.ref .ptr [] "__triton_dist_site1_result")) b4 = some b5 := by
      have harg : b4.regs .ptr [] "__triton_dist_site1_result" =
          some (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat))) := setReg_same ..
      simp [-Tile.scalar_eta, b5, stepStmt, evalOp, harg]
    have hb : stepStmt (.assign .ptr [] "__triton_dist_site2_arg0"
        (.ptrAdd .nil (.ptrBase ("symm_reduce_buffer" : RegionName)) (Op.ref .int [] "offs_n_chunk").castIntToNat)) b5 = some b6 := by
      have hoff : b5.regs .int [] "offs_n_chunk" = some (Tile.scalar (0 : Int)) := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
      simp [-Tile.scalar_eta, b6, stepStmt, evalOp, hoff, Tile.ptrAdd, Tile.scalar,
        Broadcast.leftIndex, Broadcast.rightIndex]
    exact stepStmts_cons_eq ha (stepStmts_cons_eq hb stepStmts.nil)
  have hs2_res : stepStmt (.assign .ptr [] "__triton_dist_site2_result"
      (.ref .ptr [] "__triton_dist_site2_arg0")) b6 = some b7 := by
    have harg : b6.regs .ptr [] "__triton_dist_site2_arg0" =
        some (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat))) := setReg_same ..
    simp [-Tile.scalar_eta, b7, stepStmt, evalOp, harg]
  have hsite1_low : ∃ s1, loopBody[3]! = .site s1 ∧
      lowerSite (arArgs r p) { waits := [0], work := [] } b3 s1 =
        some ({ waits := [0], work := [] },
          [.code [.code [.assign .ptr [] "__triton_dist_site1_result"
            (.ref .ptr [] "__triton_dist_site1_arg0")]]]) := by
    have harg : b3.regs .ptr [] "__triton_dist_site1_arg0" =
        some (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat))) := setReg_same ..
    let t : BlockState := (default : BlockState).setReg "__triton_dist_site1_arg0" .ptr []
      (Tile.scalar (("grouped_gemm_out_ptr" : RegionName), (0 : Nat)))
    have hnd : (match (loopBody[3]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (loopBody[3]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s1 =>
        refine ⟨s1, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs1 : s1 = (match (loopBody[3]? : Option Node) with | some (.site x) => x | _ => s1) := by simp [hn]
        rw [lowerSite_dl_congr (t := t) (c := match s1.call with | .dl c => c | _ => .rank)
          (by rw [hs1]; rfl')
          (fun reg hreg => by
            have hmem : reg ∈ (match (loopBody[3]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) := by
              rw [hn]; exact hreg
            have hots : (match (loopBody[3]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) =
                [⟨"__triton_dist_site1_arg0", .ptr, []⟩] := by rfl'
            rw [hots] at hmem; simp at hmem; subst hmem; exact harg)]
        rw [hs1]; fin_cases r <;> fin_cases p <;> rfl'
      | _ => simp [hn] at hnd
  have hsite2_low : ∃ s2, loopBody[5]! = .site s2 ∧
      lowerSite (arArgs r p) { waits := [0], work := [] } b6 s2 =
        some ({ waits := [0], work := [] },
          [.code [.code [.assign .ptr [] "__triton_dist_site2_result"
            (.ref .ptr [] "__triton_dist_site2_arg0")]]]) := by
    have harg : b6.regs .ptr [] "__triton_dist_site2_arg0" =
        some (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat))) := setReg_same ..
    let t : BlockState := (default : BlockState).setReg "__triton_dist_site2_arg0" .ptr []
      (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat)))
    have hnd : (match (loopBody[5]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (loopBody[5]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s2 =>
        refine ⟨s2, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs2 : s2 = (match (loopBody[5]? : Option Node) with | some (.site x) => x | _ => s2) := by simp [hn]
        rw [lowerSite_dl_congr (t := t) (c := match s2.call with | .dl c => c | _ => .rank)
          (by rw [hs2]; rfl')
          (fun reg hreg => by
            have hmem : reg ∈ (match (loopBody[5]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) := by
              rw [hn]; exact hreg
            have hots : (match (loopBody[5]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) =
                [⟨"__triton_dist_site2_arg0", .ptr, []⟩] := by rfl'
            rw [hots] at hmem; simp at hmem; subst hmem; exact harg)]
        rw [hs2]; fin_cases r <;> fin_cases p <;> rfl'
      | _ => simp [hn] at hnd
  have hdrop : loopBody.drop 2 =
      [.code (match (loopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []),
       loopBody[3]!,
       .code (match (loopBody[4]? : Option Node) with | some (.code ss) => ss | _ => []),
       loopBody[5]!] ++ loopBody.drop 6 := by rfl'
  have hkeep : ∀ dt sh nm,
      nm ∉ (["__triton_dist_site0_result", "token", "offs_n_chunk", "__triton_dist_site1_arg0",
             "__triton_dist_site1_result", "input_this_chunk_ptr", "__triton_dist_site2_arg0",
             "__triton_dist_site2_result"] : List RegName) →
      b7.regs dt sh nm = s.regs dt sh nm := by
    intro dt sh nm hnm
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnm
    rcases hnm with ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩
    rw [setReg_ne _ _ h8, setReg_ne _ _ h7, setReg_ne _ _ h6, setReg_ne _ _ h5,
        setReg_ne _ _ h4, setReg_ne _ _ h3, setReg_ne _ _ h2, setReg_ne _ _ h1]
  have hpre_run : stepStmts cut1PreCode s = some b7 := by
    simp only [cut1PreCode, List.append_assoc]
    exact stepStmts_append (stepStmts_cons_eq h0 stepStmts.nil)
      (stepStmts_append hs1 (stepStmts_append (stepStmts_cons_eq hs1_res stepStmts.nil)
        (stepStmts_append hs2 (stepStmts_cons_eq hs2_res stepStmts.nil))))
  refine ⟨b7, cut1PreCode, ?_, hpre_run, by decide, ?_, ?_⟩
  · obtain ⟨s1, hs1_node, hs1_low⟩ := hsite1_low
    obtain ⟨s2, hs2_node, hs2_low⟩ := hsite2_low
    conv_lhs =>
      rw [prepare_enter_eq r p k0 rfl rfl rfl s]
      dsimp only [k0]
      unfold visitWork
      dsimp only
      unfold visitWork
      dsimp only
      unfold visitNodes visitNode
      rw [prefixRun_eq (by decide) (stepStmts_cons_eq h0 stepStmts.nil)]
      simp only [List.nil_append, Option.bind_eq_bind, Option.bind]
      unfold visitNodes
      simp only [Option.bind_eq_bind, Option.bind]
      unfold visitWork
      dsimp only
      rw [hdrop, hs1_node, hs2_node]
      simp only [List.cons_append, List.nil_append]
      unfold visitNodes visitNode
      rw [prefixRun_eq (by decide) hs1]
      simp only [Option.bind_eq_bind, Option.bind]
      unfold visitNodes visitNode
      rw [hs1_low]
      simp only [Option.bind_eq_bind, Option.bind]
      unfold visitSite
      rw [prefixRun_eq (by decide) (stepStmts_cons_eq hs1_res stepStmts.nil)]
      simp only [Option.bind_eq_bind, Option.bind]
      unfold visitSite
      simp only [Option.bind_eq_bind, Option.bind]
      unfold visitNodes visitNode
      rw [prefixRun_eq (by decide) hs2]
      simp only [Option.bind_eq_bind, Option.bind]
      unfold visitNodes visitNode
      rw [hs2_low]
      simp only [Option.bind_eq_bind, Option.bind]
      unfold visitSite
      rw [prefixRun_eq (by decide) (stepStmts_cons_eq hs2_res stepStmts.nil)]
      simp only [Option.bind_eq_bind, Option.bind]
      unfold visitSite
      simp only [Option.bind_eq_bind, Option.bind, pure]
    simp only [cut1PreCode, List.append_assoc]
    cases hvn : visitNodes (arArgs r p) (loopBody.drop 6)
        { state := b7,
          code := [bind0Stmt] ++
            ((match (loopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []) ++
              ([Stmt.assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")] ++
                ((match (loopBody[4]? : Option Node) with | some (.code ss) => ss | _ => []) ++
                  [Stmt.assign .ptr [] "__triton_dist_site2_result" (.ref .ptr [] "__triton_dist_site2_arg0")]))) }
        { work := [], waits := [0] } with
    | none => rfl
    | some adv =>
      cases adv with
      | more p' k' =>
        simp only [Option.bind_eq_bind, Option.bind]
        cases visitWork (arArgs r p) [Work.iterations [] loopBody, Work.code []] p' k' <;> rfl
      | cut p' evt k' => rfl
  · exact
      { r_site2 := setReg_same ..
        r_in := by rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
        r_pid := by rw [hkeep _ _ "pid" (by decide)]; exact hc.r_pid
        r_npid := by rw [hkeep _ _ "npid" (by decide)]; exact hc.r_npid
        r_bm := by rw [hkeep _ _ "blocks_m" (by decide)]; exact hc.r_bm
        r_bn := by rw [hkeep _ _ "blocks_n_per_chunk" (by decide)]; exact hc.r_bn
        r_nt := by rw [hkeep _ _ "ntokens" (by decide)]; exact hc.r_nt
        r_npc := by rw [hkeep _ _ "N_per_chunk" (by decide)]; exact hc.r_npc
        r_N := by rw [hkeep _ _ "N" (by decide)]; exact hc.r_N }
  · exact
      { r_pid := by rw [hkeep _ _ "pid" (by decide)]; exact hc.r_pid
        r_npid := by rw [hkeep _ _ "npid" (by decide)]; exact hc.r_npid
        r_nt := by rw [hkeep _ _ "ntokens" (by decide)]; exact hc.r_nt
        r_N := by rw [hkeep _ _ "N" (by decide)]; exact hc.r_N
        r_npc := by rw [hkeep _ _ "N_per_chunk" (by decide)]; exact hc.r_npc
        r_sn := by rw [hkeep _ _ "stride_n" (by decide)]; exact hc.r_sn
        r_bm := by rw [hkeep _ _ "blocks_m" (by decide)]; exact hc.r_bm
        r_bn := by rw [hkeep _ _ "blocks_n_per_chunk" (by decide)]; exact hc.r_bn
        r_nc := by rw [hkeep _ _ "n_chunk" (by decide)]; exact hc.r_nc
        r_nr := by rw [hkeep _ _ "num_ranks" (by decide)]; exact hc.r_nr }

private theorem coreRegs_of_frame {p : Fin 2} {s s' : BlockState} (hc : CoreRegs p s)
    (hframe : ∀ dt sh nm,
      nm ∉ (["reduced_topk_this_chunk_ptr", "tile_id", "tid_m", "tid_n",
             "offs_m", "offs_n", "mask_m", "mask_n", "reduced_vals", "k",
             "expert_offset", "expert_vals", "local_offset",
             "__triton_dist_control_6_0_13_condition"] : List RegName) →
      s'.regs dt sh nm = s.regs dt sh nm) :
    CoreRegs p s' :=
  { r_pid := by rw [hframe _ _ "pid" (by decide)]; exact hc.r_pid
    r_npid := by rw [hframe _ _ "npid" (by decide)]; exact hc.r_npid
    r_nt := by rw [hframe _ _ "ntokens" (by decide)]; exact hc.r_nt
    r_N := by rw [hframe _ _ "N" (by decide)]; exact hc.r_N
    r_npc := by rw [hframe _ _ "N_per_chunk" (by decide)]; exact hc.r_npc
    r_sn := by rw [hframe _ _ "stride_n" (by decide)]; exact hc.r_sn
    r_bm := by rw [hframe _ _ "blocks_m" (by decide)]; exact hc.r_bm
    r_bn := by rw [hframe _ _ "blocks_n_per_chunk" (by decide)]; exact hc.r_bn
    r_nc := by rw [hframe _ _ "n_chunk" (by decide)]; exact hc.r_nc
    r_nr := by rw [hframe _ _ "num_ranks" (by decide)]; exact hc.r_nr }

/-- Cut 1 for CTA `0` on rank `r`: consumes tokens, executes `localStmts`
(writing `("symm_reduce_buffer", 0)`), enters `if pid == 0:`, and cuts at
`st(topk_done_ptr + 0, 1, scope="sys", semantic="release")`. -/
private theorem cut1_prepare_p0 (r : Fin 2) (s : BlockState) (hc : CoreRegs 0 s) :
    ∃ cut,
      k0.prepare (arArgs r 0) s = some cut ∧
      cut.next = some (gStoreTopk r, k1_p0) ∧
      (stmtsFoot cut.evaluated.code s).1 ⊆ {(("grouped_gemm_out_ptr" : RegionName), (0 : Nat))} ∧
      (stmtsFoot cut.evaluated.code s).2 = {(("symm_reduce_buffer" : RegionName), (0 : Nat))} ∧
      CoreRegs 0 cut.evaluated.state := by
  obtain ⟨sMid, preCode, hprep, hpre_run, hpre_pure, hloc, hcMid⟩ := k0_to_local r 0 s hc
  obtain ⟨s3, hs3_run, hs3_rd, hs3_wr, hs3_cond, hs3_frame⟩ := localStmts_exec 0 sMid hloc
  have hc3 : CoreRegs 0 s3 := coreRegs_of_frame hcMid hs3_frame
  let by0Code : List Stmt := match (branchYes[0]? : Option Node) with | some (.code ss) => ss | _ => []
  have hby0_eq : by0Code =
      [ .assign .ptr [] "__triton_dist_site3_arg0"
          (.ptrAdd .nil (.ptrBase ("topk_done_ptr" : RegionName)) (Op.ref .int [] "n_chunk").castIntToNat),
        .assign .int [] "__triton_dist_site3_arg1" (.constInt 1) ] := by rfl'
  let s4a := s3.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat)))
  let s4 := s4a.setReg "__triton_dist_site3_arg1" .int [] (Tile.scalar (1 : Int))
  have hby0_run : stepStmts by0Code s3 = some s4 := by
    rw [hby0_eq]
    have ha : stepStmt (.assign .ptr [] "__triton_dist_site3_arg0"
        (.ptrAdd .nil (.ptrBase ("topk_done_ptr" : RegionName)) (Op.ref .int [] "n_chunk").castIntToNat)) s3 = some s4a := by
      simp [-Tile.scalar_eta, s4a, stepStmt, evalOp, hc3.r_nc, Tile.ptrAdd, Tile.scalar,
        Broadcast.leftIndex, Broadcast.rightIndex]
    have hb : stepStmt (.assign .int [] "__triton_dist_site3_arg1" (.constInt 1)) s4a = some s4 := by
      simp [-Tile.scalar_eta, s4, stepStmt, evalOp, Tile.scalar]
    exact stepStmts_cons_eq ha (stepStmts_cons_eq hb stepStmts.nil)
  have hsite3_low : ∃ s3site, branchYes[1]! = .site s3site ∧
      lowerSite (arArgs r 0) { waits := [0], work := [] } s4 s3site =
        some ({ waits := [0], work := [] }, [.emit (gStoreTopk r)]) := by
    have ha0 : s4.regs .ptr [] "__triton_dist_site3_arg0" =
        some (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have ha1 : s4.regs .int [] "__triton_dist_site3_arg1" = some (Tile.scalar (1 : Int)) := setReg_same ..
    let t : BlockState := ((default : BlockState)
      |>.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))))
      |>.setReg "__triton_dist_site3_arg1" .int [] (Tile.scalar (1 : Int))
    have hnd : (match (branchYes[1]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (branchYes[1]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s3site =>
        refine ⟨s3site, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs : s3site = (match (branchYes[1]? : Option Node) with | some (.site x) => x | _ => s3site) := by simp [hn]
        let c3 : LanguageExtra.Call := match (match (branchYes[1]? : Option Node) with | some (.site x) => x.call | _ => .extra .barrier) with
          | .extra c => c | _ => .barrier
        rw [lowerSite_extra_congr (t := t) (c := c3)
          (by trivial) (by rw [hs]; rfl')
          (fun reg hreg => by
            have hmem : reg ∈ (match (branchYes[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) := by
              rw [hn]; exact hreg
            have hots : (match (branchYes[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) =
                [⟨"__triton_dist_site3_arg0", .ptr, []⟩, ⟨"__triton_dist_site3_arg1", .int, []⟩] := by rfl'
            rw [hots] at hmem; simp at hmem
            rcases hmem with rfl | rfl
            · rw [ha0]; rw [setReg_ne _ _ (by decide)]; exact (setReg_same ..).symm
            · rw [ha1]; exact (setReg_same ..).symm)]
        rw [hs]; fin_cases r <;> rfl'
      | _ => simp [hn] at hnd
  have hdrop6 : loopBody.drop 6 = [.code localStmts, loopBody[7]!] ++ loopBody.drop 8 := by rfl'
  have hby_split : branchYes = [.code by0Code, branchYes[1]!] ++ branchYes.drop 2 := by rfl'
  have hcut : k0.prepare (arArgs r 0) s =
      some ⟨⟨s4, preCode ++ localStmts ++ by0Code⟩, some (gStoreTopk r, k1_p0)⟩ := by
    obtain ⟨s3site, hs3_node, hs3_low⟩ := hsite3_low
    rw [hprep, hdrop6]
    simp only [List.cons_append, List.nil_append]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hs3_run]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    change (do
      let adv ← (do
        let v ← s3.regs .bool [] "__triton_dist_control_6_0_13_condition"
        if v.data PUnit.unit then visitNodes (arArgs r 0) branchYes ⟨s3, preCode ++ localStmts⟩ { waits := [0], work := [] }
        else visitNodes (arArgs r 0) [] ⟨s3, preCode ++ localStmts⟩ { waits := [0], work := [] })
      match adv with
      | Advance.more p' k' => _
      | Advance.cut p' evt k' => _) >>= _ = _
    rw [hs3_cond]
    simp only [Tile.scalar, Fin.val_zero, decide_true, ↓reduceIte, Option.bind_eq_bind, Option.bind]
    rw [hby_split, hs3_node]
    simp only [List.cons_append, List.nil_append]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hby0_run]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hs3_low]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    simp only [Option.bind_eq_bind, Option.bind, List.nil_append, List.append_assoc, k1_p0]
    rfl
  have hfoot : stmtsFoot (preCode ++ localStmts ++ by0Code) s = stmtsFoot localStmts sMid := by
    rw [List.append_assoc, stmtsFoot_append hpre_run, stmtsFoot_of_pure _ hpre_pure,
        stmtsFoot_append hs3_run, stmtsFoot_of_pure by0Code (by rw [hby0_eq]; decide)]
    simp [Foot.seq]
  have hkeep4 : ∀ dt sh nm,
      nm ∉ (["__triton_dist_site3_arg0", "__triton_dist_site3_arg1"] : List RegName) →
      s4.regs dt sh nm = s3.regs dt sh nm := by
    intro dt sh nm hnm
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnm
    rw [setReg_ne _ _ hnm.2, setReg_ne _ _ hnm.1]
  refine ⟨⟨⟨s4, preCode ++ localStmts ++ by0Code⟩, some (gStoreTopk r, k1_p0)⟩, hcut, rfl,
    by rw [hfoot]; exact hs3_rd, by rw [hfoot]; exact hs3_wr, ?_⟩
  exact
    { r_pid := by rw [hkeep4 _ _ "pid" (by decide)]; exact hc3.r_pid
      r_npid := by rw [hkeep4 _ _ "npid" (by decide)]; exact hc3.r_npid
      r_nt := by rw [hkeep4 _ _ "ntokens" (by decide)]; exact hc3.r_nt
      r_N := by rw [hkeep4 _ _ "N" (by decide)]; exact hc3.r_N
      r_npc := by rw [hkeep4 _ _ "N_per_chunk" (by decide)]; exact hc3.r_npc
      r_sn := by rw [hkeep4 _ _ "stride_n" (by decide)]; exact hc3.r_sn
      r_bm := by rw [hkeep4 _ _ "blocks_m" (by decide)]; exact hc3.r_bm
      r_bn := by rw [hkeep4 _ _ "blocks_n_per_chunk" (by decide)]; exact hc3.r_bn
      r_nc := by rw [hkeep4 _ _ "n_chunk" (by decide)]; exact hc3.r_nc
      r_nr := by rw [hkeep4 _ _ "num_ranks" (by decide)]; exact hc3.r_nr }

/-- Cut 1 for CTA `1` on rank `r`: consumes tokens, executes `localStmts`
(writing `("symm_reduce_buffer", 1)`), skips `if pid == 0:`, and cuts at
`barrier_on_this_grid`'s arrival bump `gBumpGrid r`. -/
private theorem cut1_prepare_p1 (r : Fin 2) (s : BlockState) (hc : CoreRegs 1 s) :
    ∃ cut,
      k0.prepare (arArgs r 1) s = some cut ∧
      cut.next = some (gBumpGrid r, k1_p1 r) ∧
      (stmtsFoot cut.evaluated.code s).1 ⊆ {(("grouped_gemm_out_ptr" : RegionName), (1 : Nat))} ∧
      (stmtsFoot cut.evaluated.code s).2 = {(("symm_reduce_buffer" : RegionName), (1 : Nat))} ∧
      CoreRegs 1 cut.evaluated.state := by
  obtain ⟨sMid, preCode, hprep, hpre_run, hpre_pure, hloc, hcMid⟩ := k0_to_local r 1 s hc
  obtain ⟨s3, hs3_run, hs3_rd, hs3_wr, hs3_cond, hs3_frame⟩ := localStmts_exec 1 sMid hloc
  have hc3 : CoreRegs 1 s3 := coreRegs_of_frame hcMid hs3_frame
  let lb8Code : List Stmt := match (loopBody[8]? : Option Node) with | some (.code ss) => ss | _ => []
  have hlb8_eq : lb8Code =
      [ .assign .ptr [] "__triton_dist_site6_arg0" (.ptrAdd .nil (.ptrBase ("grid_barrier_ptr" : RegionName)) (.constNat 0)),
        .assign .bool [] "__triton_dist_site6_arg1" (.constBool Bool.true) ] := by rfl'
  let s4a := s3.setReg "__triton_dist_site6_arg0" .ptr [] (Tile.scalar (("grid_barrier_ptr" : RegionName), (0 : Nat)))
  let s4 := s4a.setReg "__triton_dist_site6_arg1" .bool [] (Tile.scalar Bool.true)
  have hlb8_run : stepStmts lb8Code s3 = some s4 := by
    rw [hlb8_eq]
    have ha : stepStmt (.assign .ptr [] "__triton_dist_site6_arg0"
        (.ptrAdd .nil (.ptrBase ("grid_barrier_ptr" : RegionName)) (.constNat 0))) s3 = some s4a := by
      simp [-Tile.scalar_eta, s4a, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar,
        Broadcast.leftIndex, Broadcast.rightIndex]
    have hb : stepStmt (.assign .bool [] "__triton_dist_site6_arg1" (.constBool Bool.true)) s4a = some s4 := by
      simp [-Tile.scalar_eta, s4, stepStmt, evalOp, Tile.scalar]
    exact stepStmts_cons_eq ha (stepStmts_cons_eq hb stepStmts.nil)
  have hsite6_low : ∃ s6, loopBody[9]! = .site s6 ∧
      lowerSite (arArgs r 1) { waits := [0], work := [] } s4 s6 =
        some ({ waits := [0], gridPhase := 1, work := [] }, [.emit (gBumpGrid r), .emit (gWaitGrid r)]) := by
    have ha1 : s4.regs .bool [] "__triton_dist_site6_arg1" = some (Tile.scalar Bool.true) := setReg_same ..
    let t : BlockState := (default : BlockState).setReg "__triton_dist_site6_arg1" .bool [] (Tile.scalar Bool.true)
    have hnd : (match (loopBody[9]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (loopBody[9]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s6 =>
        refine ⟨s6, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs : s6 = (match (loopBody[9]? : Option Node) with | some (.site x) => x | _ => s6) := by simp [hn]
        rw [lowerSite_gridBarrier_congr (t := t) (flag := match s6.call with | .gridBarrier f => f | _ => .missing)
          (by rw [hs]; rfl') rfl
          (fun reg hreg => by
            have hflag : CallSite.operandType s6 (match s6.call with | .gridBarrier f => f | _ => .missing) =
                some ⟨"__triton_dist_site6_arg1", .bool, []⟩ := by rw [hs]; rfl'
            rw [hflag] at hreg; injection hreg with hr; subst hr
            exact ha1)
          (fun reg hreg => by
            have hflag : CallSite.operandType s6 (match s6.call with | .gridBarrier f => f | _ => .missing) =
                some ⟨"__triton_dist_site6_arg1", .bool, []⟩ := by rw [hs]; rfl'
            rw [hflag] at hreg; injection hreg with hr; subst hr
            rw [ha1]; exact (setReg_same ..).symm)]
        rw [hs]; fin_cases r <;> rfl'
      | _ => simp [hn] at hnd
  have hdrop6 : loopBody.drop 6 = [.code localStmts, loopBody[7]!, .code lb8Code, loopBody[9]!] ++ loopBody.drop 10 := by rfl'
  have hcut : k0.prepare (arArgs r 1) s =
      some ⟨⟨s4, preCode ++ localStmts ++ lb8Code⟩, some (gBumpGrid r, k1_p1 r)⟩ := by
    obtain ⟨s6, hs6_node, hs6_low⟩ := hsite6_low
    rw [hprep, hdrop6, hs6_node]
    simp only [List.cons_append, List.nil_append]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hs3_run]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    change (do
      let adv ← (do
        let v ← s3.regs .bool [] "__triton_dist_control_6_0_13_condition"
        if v.data PUnit.unit then visitNodes (arArgs r 1) branchYes ⟨s3, preCode ++ localStmts⟩ { waits := [0], work := [] }
        else visitNodes (arArgs r 1) [] ⟨s3, preCode ++ localStmts⟩ { waits := [0], work := [] })
      match adv with
      | Advance.more p' k' => _
      | Advance.cut p' evt k' => _) >>= _ = _
    rw [hs3_cond]
    simp only [Tile.scalar, show decide ((1 : Fin 2).val = 0) = Bool.false by decide, Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind, Option.bind]
    unfold visitNodes
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hlb8_run]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hs6_low]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    simp only [Option.bind_eq_bind, Option.bind, List.append_assoc, k1_p1]
    rfl
  have hfoot : stmtsFoot (preCode ++ localStmts ++ lb8Code) s = stmtsFoot localStmts sMid := by
    rw [List.append_assoc, stmtsFoot_append hpre_run, stmtsFoot_of_pure _ hpre_pure,
        stmtsFoot_append hs3_run, stmtsFoot_of_pure lb8Code (by rw [hlb8_eq]; decide)]
    simp [Foot.seq]
  have hkeep4 : ∀ dt sh nm,
      nm ∉ (["__triton_dist_site6_arg0", "__triton_dist_site6_arg1"] : List RegName) →
      s4.regs dt sh nm = s3.regs dt sh nm := by
    intro dt sh nm hnm
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnm
    rw [setReg_ne _ _ hnm.2, setReg_ne _ _ hnm.1]
  refine ⟨⟨⟨s4, preCode ++ localStmts ++ lb8Code⟩, some (gBumpGrid r, k1_p1 r)⟩, hcut, rfl,
    by rw [hfoot]; exact hs3_rd, by rw [hfoot]; exact hs3_wr, ?_⟩
  exact
    { r_pid := by rw [hkeep4 _ _ "pid" (by decide)]; exact hc3.r_pid
      r_npid := by rw [hkeep4 _ _ "npid" (by decide)]; exact hc3.r_npid
      r_nt := by rw [hkeep4 _ _ "ntokens" (by decide)]; exact hc3.r_nt
      r_N := by rw [hkeep4 _ _ "N" (by decide)]; exact hc3.r_N
      r_npc := by rw [hkeep4 _ _ "N_per_chunk" (by decide)]; exact hc3.r_npc
      r_sn := by rw [hkeep4 _ _ "stride_n" (by decide)]; exact hc3.r_sn
      r_bm := by rw [hkeep4 _ _ "blocks_m" (by decide)]; exact hc3.r_bm
      r_bn := by rw [hkeep4 _ _ "blocks_n_per_chunk" (by decide)]; exact hc3.r_bn
      r_nc := by rw [hkeep4 _ _ "n_chunk" (by decide)]; exact hc3.r_nc
      r_nr := by rw [hkeep4 _ _ "num_ranks" (by decide)]; exact hc3.r_nr }

/-- Cut 2 for `cta 1 0`: enters `for peer in range(num_ranks)` at `peer = 0` and
cuts at `while ld(peer_topk_done_ptr[rank 0] + 0) != 1`. -/
private theorem cut2_prepare_10 (s : BlockState) (hc : CoreRegs 0 s) :
    ∃ cut,
      k1_p0.prepare (arArgs 1 0) s = some cut ∧
      cut.next = some (gPollTopk 0, k2_10) ∧
      cut.evaluated.code.all pureStmt = Bool.true ∧
      CoreRegs 0 cut.evaluated.state := by
  let by2Code : List Stmt := match (branchYes[2]? : Option Node) with | some (.code ss) => ss | _ => []
  have hby2_eq : by2Code =
      [ .assign .int [] "__triton_dist_control_6_0_13_0_3_start" (.constInt 0),
        .assign .int [] "__triton_dist_control_6_0_13_0_3_stop" (.ref .int [] "num_ranks"),
        .assign .nat [] "__triton_dist_control_6_0_13_0_3_step" (.constNat 1) ] := by rfl'
  let b0 := s.setReg "__triton_dist_control_6_0_13_0_3_start" .int [] (Tile.scalar (0 : Int))
  let b1 := b0.setReg "__triton_dist_control_6_0_13_0_3_stop" .int [] (Tile.scalar (2 : Int))
  let b2 := b1.setReg "__triton_dist_control_6_0_13_0_3_step" .nat [] (Tile.scalar (1 : Nat))
  let b3 := b2.setReg "peer" .int [] (Tile.scalar (0 : Int))
  have hby2_run : stepStmts by2Code s = some b2 := by
    rw [hby2_eq]
    have h0 : stepStmt (.assign .int [] "__triton_dist_control_6_0_13_0_3_start" (.constInt 0)) s = some b0 := by
      simp [-Tile.scalar_eta, b0, stepStmt, evalOp, Tile.scalar]
    have h1 : stepStmt (.assign .int [] "__triton_dist_control_6_0_13_0_3_stop" (.ref .int [] "num_ranks")) b0 = some b1 := by
      have hnr : b0.regs .int [] "num_ranks" = some (Tile.scalar (2 : Int)) := by
        rw [setReg_ne _ _ (by decide), hc.r_nr]
      simp [-Tile.scalar_eta, b1, stepStmt, evalOp, hnr]
    have h2 : stepStmt (.assign .nat [] "__triton_dist_control_6_0_13_0_3_step" (.constNat 1)) b1 = some b2 := by
      simp [-Tile.scalar_eta, b2, stepStmt, evalOp, Tile.scalar]
    exact stepStmts_cons_eq h0 (stepStmts_cons_eq h1 (stepStmts_cons_eq h2 stepStmts.nil))
  have hpeer0 : stepStmt (.assign .int [] "peer" (.constInt 0)) b2 = some b3 := by
    simp [-Tile.scalar_eta, b3, stepStmt, evalOp, Tile.scalar]
  have hkeep3 : ∀ dt sh nm,
      nm ∉ (["__triton_dist_control_6_0_13_0_3_start", "__triton_dist_control_6_0_13_0_3_stop",
             "__triton_dist_control_6_0_13_0_3_step", "peer"] : List RegName) →
      b3.regs dt sh nm = s.regs dt sh nm := by
    intro dt sh nm hnm
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnm
    rcases hnm with ⟨h1, h2, h3, h4⟩
    rw [setReg_ne _ _ h4, setReg_ne _ _ h3, setReg_ne _ _ h2, setReg_ne _ _ h1]
  have hc3 : CoreRegs 0 b3 :=
    { r_pid := by rw [hkeep3 _ _ "pid" (by decide)]; exact hc.r_pid
      r_npid := by rw [hkeep3 _ _ "npid" (by decide)]; exact hc.r_npid
      r_nt := by rw [hkeep3 _ _ "ntokens" (by decide)]; exact hc.r_nt
      r_N := by rw [hkeep3 _ _ "N" (by decide)]; exact hc.r_N
      r_npc := by rw [hkeep3 _ _ "N_per_chunk" (by decide)]; exact hc.r_npc
      r_sn := by rw [hkeep3 _ _ "stride_n" (by decide)]; exact hc.r_sn
      r_bm := by rw [hkeep3 _ _ "blocks_m" (by decide)]; exact hc.r_bm
      r_bn := by rw [hkeep3 _ _ "blocks_n_per_chunk" (by decide)]; exact hc.r_bn
      r_nc := by rw [hkeep3 _ _ "n_chunk" (by decide)]; exact hc.r_nc
      r_nr := by rw [hkeep3 _ _ "num_ranks" (by decide)]; exact hc.r_nr }
  -- Unfold `peerLoopBody` directly on `⟨b3, by2Code ++ [peer := 0]⟩`
  let p0Code : List Stmt := match (peerLoopBody[0]? : Option Node) with | some (.code ss) => ss | _ => []
  let p2Code : List Stmt := match (peerLoopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []
  have hp0_eq : p0Code =
      [ .assign .ptr [] "__triton_dist_site4_arg0" (.ptrAdd .nil (.ptrBase ("topk_done_ptr" : RegionName)) (.constNat 0)),
        .assign .int [] "__triton_dist_site4_arg1" (.ref .int [] "peer") ] := by rfl'
  have hp2_eq : p2Code =
      [ .assign .ptr [] "peer_topk_done_ptr" (.ref .ptr [] "__triton_dist_site4_result"),
        .assign .ptr [] "__triton_dist_site5_arg0"
          (.ptrAdd .nil (.ref .ptr [] "peer_topk_done_ptr") (Op.ref .int [] "n_chunk").castIntToNat),
        .assign .nat [] "__triton_dist_site5_arg1" (.constNat 1) ] := by rfl'
  let peerReg : RegionName := ViewName.ofSpace (cta 1 0) (.global 0) "topk_done_ptr"
  let a0 := b3.setReg "__triton_dist_site4_arg0" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat)))
  let a1 := a0.setReg "__triton_dist_site4_arg1" .int [] (Tile.scalar (0 : Int))
  let a2 := a1.setReg "__triton_dist_site4_result" .ptr [] (Tile.scalar (peerReg, (0 : Nat)))
  let a3 := a2.setReg "peer_topk_done_ptr" .ptr [] (Tile.scalar (peerReg, (0 : Nat)))
  let a4 := a3.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar (peerReg, (0 : Nat)))
  let a5 := a4.setReg "__triton_dist_site5_arg1" .nat [] (Tile.scalar (1 : Nat))
  let s4Stmt : Stmt := .assign .ptr [] "__triton_dist_site4_result" (.ptrAdd .nil (.ptrBase peerReg) (.constNat 0))
  have hp0_run : stepStmts p0Code b3 = some a1 := by
    rw [hp0_eq]
    have h0 : stepStmt (.assign .ptr [] "__triton_dist_site4_arg0"
        (.ptrAdd .nil (.ptrBase ("topk_done_ptr" : RegionName)) (.constNat 0))) b3 = some a0 := by
      simp [-Tile.scalar_eta, a0, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
    have h1 : stepStmt (.assign .int [] "__triton_dist_site4_arg1" (.ref .int [] "peer")) a0 = some a1 := by
      have hp : a0.regs .int [] "peer" = some (Tile.scalar (0 : Int)) := by
        rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
      simp [-Tile.scalar_eta, a1, stepStmt, evalOp, hp]
    exact stepStmts_cons_eq h0 (stepStmts_cons_eq h1 stepStmts.nil)
  have hsite4_low : ∃ s4, peerLoopBody[1]! = .site s4 ∧
      lowerSite (arArgs 1 0) { waits := [0], work := [] } a1 s4 =
        some ({ waits := [0], work := [] }, [.code [.code [s4Stmt]]]) := by
    have ha0 : a1.regs .ptr [] "__triton_dist_site4_arg0" =
        some (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have ha1 : a1.regs .int [] "__triton_dist_site4_arg1" = some (Tile.scalar (0 : Int)) := setReg_same ..
    let t : BlockState := ((default : BlockState)
      |>.setReg "__triton_dist_site4_arg0" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))))
      |>.setReg "__triton_dist_site4_arg1" .int [] (Tile.scalar (0 : Int))
    have hnd : (match (peerLoopBody[1]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (peerLoopBody[1]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s4 =>
        refine ⟨s4, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs : s4 = (match (peerLoopBody[1]? : Option Node) with | some (.site x) => x | _ => s4) := by simp [hn]
        rw [lowerSite_dl_congr (t := t) (c := match s4.call with | .dl c => c | _ => .rank)
          (by rw [hs]; rfl')
          (fun reg hreg => by
            have hmem : reg ∈ (match (peerLoopBody[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) := by rw [hn]; exact hreg
            have hots : (match (peerLoopBody[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) =
                [⟨"__triton_dist_site4_arg0", .ptr, []⟩, ⟨"__triton_dist_site4_arg1", .int, []⟩] := by rfl'
            rw [hots] at hmem; simp at hmem
            rcases hmem with rfl | rfl
            · rw [ha0]; rw [setReg_ne _ _ (by decide)]; exact (setReg_same ..).symm
            · rw [ha1]; exact (setReg_same ..).symm)]
        rw [hs]; rfl'
      | _ => simp [hn] at hnd
  have hs4_run : stepStmt s4Stmt a1 = some a2 := by
    simp [-Tile.scalar_eta, s4Stmt, a2, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
  have hp2_run : stepStmts p2Code a2 = some a5 := by
    rw [hp2_eq]
    have h0 : stepStmt (.assign .ptr [] "peer_topk_done_ptr" (.ref .ptr [] "__triton_dist_site4_result")) a2 = some a3 := by
      have hres : a2.regs .ptr [] "__triton_dist_site4_result" = some (Tile.scalar (peerReg, (0 : Nat))) := setReg_same ..
      simp [-Tile.scalar_eta, a3, stepStmt, evalOp, hres]
    have h1 : stepStmt (.assign .ptr [] "__triton_dist_site5_arg0"
        (.ptrAdd .nil (.ref .ptr [] "peer_topk_done_ptr") (Op.ref .int [] "n_chunk").castIntToNat)) a3 = some a4 := by
      have hp : a3.regs .ptr [] "peer_topk_done_ptr" = some (Tile.scalar (peerReg, (0 : Nat))) := setReg_same ..
      have hnc : a3.regs .int [] "n_chunk" = some (Tile.scalar (0 : Int)) := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
          setReg_ne _ _ (by decide), hc3.r_nc]
      simp [-Tile.scalar_eta, a4, stepStmt, evalOp, hp, hnc, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
    have h2 : stepStmt (.assign .nat [] "__triton_dist_site5_arg1" (.constNat 1)) a4 = some a5 := by
      simp [-Tile.scalar_eta, a5, stepStmt, evalOp, Tile.scalar]
    exact stepStmts_cons_eq h0 (stepStmts_cons_eq h1 (stepStmts_cons_eq h2 stepStmts.nil))
  have hsite5_low : ∃ s5, peerLoopBody[3]! = .site s5 ∧
      lowerSite (arArgs 1 0) { waits := [0], work := [] } a5 s5 =
        some ({ waits := [0], work := [] }, [.emit (gPollTopk 0)]) := by
    have ha0 : a5.regs .ptr [] "__triton_dist_site5_arg0" = some (Tile.scalar (peerReg, (0 : Nat))) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have ha1 : a5.regs .nat [] "__triton_dist_site5_arg1" = some (Tile.scalar (1 : Nat)) := setReg_same ..
    have hnd : (match (peerLoopBody[3]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (peerLoopBody[3]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s5 =>
        refine ⟨s5, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs : s5 = (match (peerLoopBody[3]? : Option Node) with | some (.site x) => x | _ => s5) := by simp [hn]
        have hots : s5.operandTypes = [⟨"__triton_dist_site5_arg0", .ptr, []⟩, ⟨"__triton_dist_site5_arg1", .nat, []⟩] := by
          rw [hs]; rfl'
        have hcall : s5.call = .extra (.wait
            (match (match (peerLoopBody[3]? : Option Node) with | some (.site x) => x.call | _ => .extra .barrier) with
              | .extra (.wait p _ _ _) => p | _ => .missing)
            (match (match (peerLoopBody[3]? : Option Node) with | some (.site x) => x.call | _ => .extra .barrier) with
              | .extra (.wait _ th _ _) => th | _ => .missing)
            .eq (.atomic .sys .acquire)) := by rw [hs]; rfl'
        have hfAddr : operandAddress a5 s5 (arArgs 1 0) =
            fun src _ => if operandName src == some "__triton_dist_site5_arg0"
              then some ⟨.global 0, "topk_done_ptr", 0⟩ else none := by
          funext src l
          unfold operandAddress operandValue CallSite.operandType
          rw [hots]
          cases hnm : operandName src with
          | none => rfl
          | some nm =>
            by_cases h1 : nm = "__triton_dist_site5_arg0"
            · subst h1
              have hv : ViewName.address (cta 1 0) peerReg 0 = ⟨.global 0, "topk_done_ptr", 0⟩ :=
                ViewName.address_name (cta 1 0) ⟨.global 0, "topk_done_ptr", 0⟩ (by decide)
              have hacc : AccessibleAt isSymm (cta 1 0) ⟨.global 0, "topk_done_ptr", 0⟩ :=
                ⟨accessible_global _ _, Or.inr (by decide)⟩
              simp only [List.find?, beq_self_eq_true, bind, Option.bind, pure,
                readOperand, List.isEmpty, List.head?, TileShape.allIndices, ha0, Tile.scalar,
                pointerAddr, MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq, arArgs, hv,
                guard, hacc, decide_true, ↓reduceIte]
            · by_cases h2 : nm = "__triton_dist_site5_arg1"
              · subst h2
                simp only [List.find?, show ("__triton_dist_site5_arg0" == "__triton_dist_site5_arg1") = Bool.false by decide,
                  beq_self_eq_true, bind, Option.bind, pure,
                  readOperand, List.isEmpty, List.head?, TileShape.allIndices, ha1, Tile.scalar,
                  pointerAddr, MemCell.readAs, MemCell.of, reduceCtorEq, ↓reduceDIte,
                  show (some "__triton_dist_site5_arg1" == some "__triton_dist_site5_arg0") = Bool.false by decide,
                  Bool.false_eq_true, ↓reduceIte]
              · have h1' : ("__triton_dist_site5_arg0" == nm) = Bool.false := beq_false_of_ne (Ne.symm h1)
                have h2' : ("__triton_dist_site5_arg1" == nm) = Bool.false := beq_false_of_ne (Ne.symm h2)
                have h1'' : (some nm == some "__triton_dist_site5_arg0") = Bool.false := by simp [h1]
                simp only [List.find?, h1', h2', bind, Option.bind, h1'', Bool.false_eq_true, ↓reduceIte]
        have hfVal : operandNat a5 s5 =
            fun src => if operandName src == some "__triton_dist_site5_arg1" then some 1 else none := by
          funext src
          unfold operandNat CallSite.operandType
          rw [hots]
          cases hnm : operandName src with
          | none => rfl
          | some nm =>
            by_cases h1 : nm = "__triton_dist_site5_arg0"
            · subst h1
              simp only [List.find?, beq_self_eq_true, bind, Option.bind,
                readOperand, TileShape.allIndices, List.getElem?_cons_zero, ha0, Tile.scalar,
                show (some "__triton_dist_site5_arg0" == some "__triton_dist_site5_arg1") = Bool.false by decide,
                Bool.false_eq_true, ↓reduceIte]
              rfl
            · by_cases h2 : nm = "__triton_dist_site5_arg1"
              · subst h2
                simp only [List.find?, show ("__triton_dist_site5_arg0" == "__triton_dist_site5_arg1") = Bool.false by decide,
                  beq_self_eq_true, bind, Option.bind,
                  readOperand, TileShape.allIndices, List.getElem?_cons_zero, ha1, Tile.scalar, ↓reduceIte]
                rfl
              · have h1' : ("__triton_dist_site5_arg0" == nm) = Bool.false := beq_false_of_ne (Ne.symm h1)
                have h2' : ("__triton_dist_site5_arg1" == nm) = Bool.false := beq_false_of_ne (Ne.symm h2)
                have h2'' : (some nm == some "__triton_dist_site5_arg1") = Bool.false := by simp [h2]
                simp only [List.find?, h1', h2', bind, Option.bind, h2'', Bool.false_eq_true, ↓reduceIte]
        exact lowerSite_extra_wait_eq hcall _ _ hfAddr hfVal (by rw [hs]; rfl')
      | _ => simp [hn] at hnd
  have hdrop2 : branchYes.drop 2 = [.code by2Code, branchYes[3]!] := by rfl'
  have hby3_node : branchYes[3]! = .loop "peer"
      (.intRange "__triton_dist_control_6_0_13_0_3_start" "__triton_dist_control_6_0_13_0_3_stop" "__triton_dist_control_6_0_13_0_3_step")
      peerLoopBody := by rfl'
  have hpl_eq : peerLoopBody = [.code p0Code, peerLoopBody[1]!, .code p2Code, peerLoopBody[3]!] := by rfl'
  have hiter : iterationBindings b2 "peer"
      (.intRange "__triton_dist_control_6_0_13_0_3_start" "__triton_dist_control_6_0_13_0_3_stop" "__triton_dist_control_6_0_13_0_3_step") =
      some [.assign .int [] "peer" (.constInt 0), .assign .int [] "peer" (.constInt 1)] := by
    have h0 : b2.regs .int [] "__triton_dist_control_6_0_13_0_3_start" = some (Tile.scalar (0 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h1 : b2.regs .int [] "__triton_dist_control_6_0_13_0_3_stop" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : b2.regs .nat [] "__triton_dist_control_6_0_13_0_3_step" = some (Tile.scalar (1 : Nat)) := setReg_same ..
    simp only [iterationBindings, intReg, natReg, h0, h1, h2, Tile.scalar, Option.bind_eq_bind, Option.bind]
    rfl
  have hcut : k1_p0.prepare (arArgs 1 0) s =
      some ⟨⟨a5, by2Code ++ [.assign .int [] "peer" (.constInt 0)] ++ p0Code ++ [s4Stmt] ++ p2Code⟩,
        some (gPollTopk 0, k2_10)⟩ := by
    obtain ⟨s4, hs4_node, hs4_low⟩ := hsite4_low
    obtain ⟨s5, hs5_node, hs5_low⟩ := hsite5_low
    rw [prepare_enter_eq 1 0 k1_p0 rfl rfl rfl s]
    dsimp only [k1_p0]
    unfold visitWork
    dsimp only
    rw [hdrop2, hby3_node]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hby2_run]
    simp only [List.nil_append, Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hiter]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitIterations
    rw [prefixRun_eq (by decide) (stepStmts_cons_eq hpeer0 stepStmts.nil)]
    simp only [Option.bind_eq_bind, Option.bind]
    rw [hpl_eq, hs4_node, hs5_node]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hp0_run]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hs4_low]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    rw [prefixRun_eq (by simp [s4Stmt, noAtomicStmts, noAtomicStmt]) (stepStmts_cons_eq hs4_run stepStmts.nil)]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hp2_run]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hs5_low]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    rw [← hs4_node, ← hs5_node, ← hpl_eq]
    simp only [Option.bind_eq_bind, Option.bind, pure, List.nil_append, List.cons_append, List.append_assoc, k2_10]
  have hkeep5 : ∀ dt sh nm,
      nm ∉ (["__triton_dist_site4_arg0", "__triton_dist_site4_arg1", "__triton_dist_site4_result",
             "peer_topk_done_ptr", "__triton_dist_site5_arg0", "__triton_dist_site5_arg1"] : List RegName) →
      a5.regs dt sh nm = b3.regs dt sh nm := by
    intro dt sh nm hnm
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnm
    rcases hnm with ⟨h1, h2, h3, h4, h5, h6⟩
    rw [setReg_ne _ _ h6, setReg_ne _ _ h5, setReg_ne _ _ h4, setReg_ne _ _ h3,
        setReg_ne _ _ h2, setReg_ne _ _ h1]
  refine ⟨⟨⟨a5, by2Code ++ [.assign .int [] "peer" (.constInt 0)] ++ p0Code ++ [s4Stmt] ++ p2Code⟩,
      some (gPollTopk 0, k2_10)⟩, hcut, rfl, ?_, ?_⟩
  · dsimp only; rw [hby2_eq, hp0_eq, hp2_eq]
    simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_true]
    rw [pureStmt_ptrBase_assign]; rfl
  exact
    { r_pid := by rw [hkeep5 _ _ "pid" (by decide)]; exact hc3.r_pid
      r_npid := by rw [hkeep5 _ _ "npid" (by decide)]; exact hc3.r_npid
      r_nt := by rw [hkeep5 _ _ "ntokens" (by decide)]; exact hc3.r_nt
      r_N := by rw [hkeep5 _ _ "N" (by decide)]; exact hc3.r_N
      r_npc := by rw [hkeep5 _ _ "N_per_chunk" (by decide)]; exact hc3.r_npc
      r_sn := by rw [hkeep5 _ _ "stride_n" (by decide)]; exact hc3.r_sn
      r_bm := by rw [hkeep5 _ _ "blocks_m" (by decide)]; exact hc3.r_bm
      r_bn := by rw [hkeep5 _ _ "blocks_n_per_chunk" (by decide)]; exact hc3.r_bn
      r_nc := by rw [hkeep5 _ _ "n_chunk" (by decide)]; exact hc3.r_nc
      r_nr := by rw [hkeep5 _ _ "num_ranks" (by decide)]; exact hc3.r_nr }

/-- Cut 3 for `cta 1 0`: runs `peer = 1` of the poll loop and cuts at
`while ld(peer_topk_done_ptr[rank 1] + 0) != 1`. -/
private theorem cut3_prepare_10 (s : BlockState) (hc : CoreRegs 0 s) :
    ∃ cut,
      k2_10.prepare (arArgs 1 0) s = some cut ∧
      cut.next = some (gPollTopk 1, k3_10) ∧
      cut.evaluated.code.all pureStmt = Bool.true := by
  let b3 := s.setReg "peer" .int [] (Tile.scalar (1 : Int))
  have hpeer1 : stepStmt (.assign .int [] "peer" (.constInt 1)) s = some b3 := by
    simp [-Tile.scalar_eta, b3, stepStmt, evalOp, Tile.scalar]
  let p0Code : List Stmt := match (peerLoopBody[0]? : Option Node) with | some (.code ss) => ss | _ => []
  let p2Code : List Stmt := match (peerLoopBody[2]? : Option Node) with | some (.code ss) => ss | _ => []
  have hp0_eq : p0Code =
      [ .assign .ptr [] "__triton_dist_site4_arg0" (.ptrAdd .nil (.ptrBase ("topk_done_ptr" : RegionName)) (.constNat 0)),
        .assign .int [] "__triton_dist_site4_arg1" (.ref .int [] "peer") ] := by rfl'
  have hp2_eq : p2Code =
      [ .assign .ptr [] "peer_topk_done_ptr" (.ref .ptr [] "__triton_dist_site4_result"),
        .assign .ptr [] "__triton_dist_site5_arg0"
          (.ptrAdd .nil (.ref .ptr [] "peer_topk_done_ptr") (Op.ref .int [] "n_chunk").castIntToNat),
        .assign .nat [] "__triton_dist_site5_arg1" (.constNat 1) ] := by rfl'
  let a0 := b3.setReg "__triton_dist_site4_arg0" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat)))
  let a1 := a0.setReg "__triton_dist_site4_arg1" .int [] (Tile.scalar (1 : Int))
  let a2 := a1.setReg "__triton_dist_site4_result" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat)))
  let a3 := a2.setReg "peer_topk_done_ptr" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat)))
  let a4 := a3.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat)))
  let a5 := a4.setReg "__triton_dist_site5_arg1" .nat [] (Tile.scalar (1 : Nat))
  let s4Stmt : Stmt := .assign .ptr [] "__triton_dist_site4_result" (.ptrAdd .nil (.ptrBase ("topk_done_ptr" : RegionName)) (.constNat 0))
  have hp0_run : stepStmts p0Code b3 = some a1 := by
    rw [hp0_eq]
    have h0 : stepStmt (.assign .ptr [] "__triton_dist_site4_arg0"
        (.ptrAdd .nil (.ptrBase ("topk_done_ptr" : RegionName)) (.constNat 0))) b3 = some a0 := by
      simp [-Tile.scalar_eta, a0, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
    have h1 : stepStmt (.assign .int [] "__triton_dist_site4_arg1" (.ref .int [] "peer")) a0 = some a1 := by
      have hp : a0.regs .int [] "peer" = some (Tile.scalar (1 : Int)) := by
        rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
      simp [-Tile.scalar_eta, a1, stepStmt, evalOp, hp]
    exact stepStmts_cons_eq h0 (stepStmts_cons_eq h1 stepStmts.nil)
  have hsite4_low : ∃ s4, peerLoopBody[1]! = .site s4 ∧
      lowerSite (arArgs 1 0) { waits := [0], work := [] } a1 s4 =
        some ({ waits := [0], work := [] }, [.code [.code [s4Stmt]]]) := by
    have ha0 : a1.regs .ptr [] "__triton_dist_site4_arg0" =
        some (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have ha1 : a1.regs .int [] "__triton_dist_site4_arg1" = some (Tile.scalar (1 : Int)) := setReg_same ..
    let t : BlockState := ((default : BlockState)
      |>.setReg "__triton_dist_site4_arg0" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))))
      |>.setReg "__triton_dist_site4_arg1" .int [] (Tile.scalar (1 : Int))
    have hnd : (match (peerLoopBody[1]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (peerLoopBody[1]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s4 =>
        refine ⟨s4, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs : s4 = (match (peerLoopBody[1]? : Option Node) with | some (.site x) => x | _ => s4) := by simp [hn]
        rw [lowerSite_dl_congr (t := t) (c := match s4.call with | .dl c => c | _ => .rank)
          (by rw [hs]; rfl')
          (fun reg hreg => by
            have hmem : reg ∈ (match (peerLoopBody[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) := by rw [hn]; exact hreg
            have hots : (match (peerLoopBody[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) =
                [⟨"__triton_dist_site4_arg0", .ptr, []⟩, ⟨"__triton_dist_site4_arg1", .int, []⟩] := by rfl'
            rw [hots] at hmem; simp at hmem
            rcases hmem with rfl | rfl
            · rw [ha0]; rw [setReg_ne _ _ (by decide)]; exact (setReg_same ..).symm
            · rw [ha1]; exact (setReg_same ..).symm)]
        rw [hs]; rfl'
      | _ => simp [hn] at hnd
  have hs4_run : stepStmt s4Stmt a1 = some a2 := by
    simp [-Tile.scalar_eta, s4Stmt, a2, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
  have hp2_run : stepStmts p2Code a2 = some a5 := by
    rw [hp2_eq]
    have h0 : stepStmt (.assign .ptr [] "peer_topk_done_ptr" (.ref .ptr [] "__triton_dist_site4_result")) a2 = some a3 := by
      have hres : a2.regs .ptr [] "__triton_dist_site4_result" = some (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))) := setReg_same ..
      simp [-Tile.scalar_eta, a3, stepStmt, evalOp, hres]
    have h1 : stepStmt (.assign .ptr [] "__triton_dist_site5_arg0"
        (.ptrAdd .nil (.ref .ptr [] "peer_topk_done_ptr") (Op.ref .int [] "n_chunk").castIntToNat)) a3 = some a4 := by
      have hp : a3.regs .ptr [] "peer_topk_done_ptr" = some (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))) := setReg_same ..
      have hnc : a3.regs .int [] "n_chunk" = some (Tile.scalar (0 : Int)) := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide),
          setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hc.r_nc]
      simp [-Tile.scalar_eta, a4, stepStmt, evalOp, hp, hnc, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
    have h2 : stepStmt (.assign .nat [] "__triton_dist_site5_arg1" (.constNat 1)) a4 = some a5 := by
      simp [-Tile.scalar_eta, a5, stepStmt, evalOp, Tile.scalar]
    exact stepStmts_cons_eq h0 (stepStmts_cons_eq h1 (stepStmts_cons_eq h2 stepStmts.nil))
  have hsite5_low : ∃ s5, peerLoopBody[3]! = .site s5 ∧
      lowerSite (arArgs 1 0) { waits := [0], work := [] } a5 s5 =
        some ({ waits := [0], work := [] }, [.emit (gPollTopk 1)]) := by
    have ha0 : a5.regs .ptr [] "__triton_dist_site5_arg0" = some (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have ha1 : a5.regs .nat [] "__triton_dist_site5_arg1" = some (Tile.scalar (1 : Nat)) := setReg_same ..
    let t : BlockState := ((default : BlockState)
      |>.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar (("topk_done_ptr" : RegionName), (0 : Nat))))
      |>.setReg "__triton_dist_site5_arg1" .nat [] (Tile.scalar (1 : Nat))
    have hnd : (match (peerLoopBody[3]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (peerLoopBody[3]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s5 =>
        refine ⟨s5, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs : s5 = (match (peerLoopBody[3]? : Option Node) with | some (.site x) => x | _ => s5) := by simp [hn]
        let c5 : LanguageExtra.Call := match (match (peerLoopBody[3]? : Option Node) with | some (.site x) => x.call | _ => .extra .barrier) with
          | .extra c => c | _ => .barrier
        rw [lowerSite_extra_congr (t := t) (c := c5)
          (by trivial) (by rw [hs]; rfl')
          (fun reg hreg => by
            have hmem : reg ∈ (match (peerLoopBody[3]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) := by rw [hn]; exact hreg
            have hots : (match (peerLoopBody[3]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) =
                [⟨"__triton_dist_site5_arg0", .ptr, []⟩, ⟨"__triton_dist_site5_arg1", .nat, []⟩] := by rfl'
            rw [hots] at hmem; simp at hmem
            rcases hmem with rfl | rfl
            · rw [ha0]; rw [setReg_ne _ _ (by decide)]; exact (setReg_same ..).symm
            · rw [ha1]; exact (setReg_same ..).symm)]
        rw [hs]; rfl'
      | _ => simp [hn] at hnd
  have hpl_eq : peerLoopBody = [.code p0Code, peerLoopBody[1]!, .code p2Code, peerLoopBody[3]!] := by rfl'
  have hcut : k2_10.prepare (arArgs 1 0) s =
      some ⟨⟨a5, [.assign .int [] "peer" (.constInt 1)] ++ p0Code ++ [s4Stmt] ++ p2Code⟩,
        some (gPollTopk 1, k3_10)⟩ := by
    obtain ⟨s4, hs4_node, hs4_low⟩ := hsite4_low
    obtain ⟨s5, hs5_node, hs5_low⟩ := hsite5_low
    rw [prepare_enter_eq 1 0 k2_10 rfl rfl rfl s]
    dsimp only [k2_10]
    unfold visitWork visitNodes
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitWork
    dsimp only
    unfold visitIterations
    rw [prefixRun_eq (by decide) (stepStmts_cons_eq hpeer1 stepStmts.nil)]
    simp only [List.nil_append, Option.bind_eq_bind, Option.bind]
    rw [hpl_eq, hs4_node, hs5_node]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hp0_run]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hs4_low]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    rw [prefixRun_eq (by decide) (stepStmts_cons_eq hs4_run stepStmts.nil)]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hp2_run]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hs5_low]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    rw [← hs4_node, ← hs5_node, ← hpl_eq]
    simp only [Option.bind_eq_bind, Option.bind, pure, List.nil_append, List.cons_append, List.append_assoc, k3_10]
  exact ⟨⟨⟨a5, [.assign .int [] "peer" (.constInt 1)] ++ p0Code ++ [s4Stmt] ++ p2Code⟩,
      some (gPollTopk 1, k3_10)⟩, hcut, rfl, by dsimp only; rw [hp0_eq, hp2_eq]; decide⟩

/-- Cut 4 for `cta 1 0`: exits the peer loop and cuts at `barrier_on_this_grid`'s
arrival bump `gBumpGrid 1`. -/
private theorem cut4_prepare_10 (s : BlockState) :
    ∃ cut,
      k3_10.prepare (arArgs 1 0) s = some cut ∧
      cut.next = some (gBumpGrid 1, k4_10) ∧
      cut.evaluated.code.all pureStmt = Bool.true := by
  let lb8Code : List Stmt := match (loopBody[8]? : Option Node) with | some (.code ss) => ss | _ => []
  have hlb8_eq : lb8Code =
      [ .assign .ptr [] "__triton_dist_site6_arg0" (.ptrAdd .nil (.ptrBase ("grid_barrier_ptr" : RegionName)) (.constNat 0)),
        .assign .bool [] "__triton_dist_site6_arg1" (.constBool Bool.true) ] := by rfl'
  let s4a := s.setReg "__triton_dist_site6_arg0" .ptr [] (Tile.scalar (("grid_barrier_ptr" : RegionName), (0 : Nat)))
  let s4 := s4a.setReg "__triton_dist_site6_arg1" .bool [] (Tile.scalar Bool.true)
  have hlb8_run : stepStmts lb8Code s = some s4 := by
    rw [hlb8_eq]
    have ha : stepStmt (.assign .ptr [] "__triton_dist_site6_arg0"
        (.ptrAdd .nil (.ptrBase ("grid_barrier_ptr" : RegionName)) (.constNat 0))) s = some s4a := by
      simp [-Tile.scalar_eta, s4a, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
    have hb : stepStmt (.assign .bool [] "__triton_dist_site6_arg1" (.constBool Bool.true)) s4a = some s4 := by
      simp [-Tile.scalar_eta, s4, stepStmt, evalOp, Tile.scalar]
    exact stepStmts_cons_eq ha (stepStmts_cons_eq hb stepStmts.nil)
  have hsite6_low : ∃ s6, loopBody[9]! = .site s6 ∧
      lowerSite (arArgs 1 0) { waits := [0], work := [] } s4 s6 =
        some ({ waits := [0], gridPhase := 1, work := [] }, [.emit (gBumpGrid 1), .emit (gWaitGrid 1)]) := by
    have ha1 : s4.regs .bool [] "__triton_dist_site6_arg1" = some (Tile.scalar Bool.true) := setReg_same ..
    let t : BlockState := (default : BlockState).setReg "__triton_dist_site6_arg1" .bool [] (Tile.scalar Bool.true)
    have hnd : (match (loopBody[9]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (loopBody[9]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s6 =>
        refine ⟨s6, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs : s6 = (match (loopBody[9]? : Option Node) with | some (.site x) => x | _ => s6) := by simp [hn]
        rw [lowerSite_gridBarrier_congr (t := t) (flag := match s6.call with | .gridBarrier f => f | _ => .missing)
          (by rw [hs]; rfl') rfl
          (fun reg hreg => by
            have hflag : CallSite.operandType s6 (match s6.call with | .gridBarrier f => f | _ => .missing) =
                some ⟨"__triton_dist_site6_arg1", .bool, []⟩ := by rw [hs]; rfl'
            rw [hflag] at hreg; injection hreg with hr; subst hr
            exact ha1)
          (fun reg hreg => by
            have hflag : CallSite.operandType s6 (match s6.call with | .gridBarrier f => f | _ => .missing) =
                some ⟨"__triton_dist_site6_arg1", .bool, []⟩ := by rw [hs]; rfl'
            rw [hflag] at hreg; injection hreg with hr; subst hr
            rw [ha1]; exact (setReg_same ..).symm)]
        rw [hs]; rfl'
      | _ => simp [hn] at hnd
  have hdrop8 : loopBody.drop 8 = [.code lb8Code, loopBody[9]!] ++ loopBody.drop 10 := by rfl'
  have hcut : k3_10.prepare (arArgs 1 0) s = some ⟨⟨s4, lb8Code⟩, some (gBumpGrid 1, k4_10)⟩ := by
    obtain ⟨s6, hs6_node, hs6_low⟩ := hsite6_low
    rw [prepare_enter_eq 1 0 k3_10 rfl rfl rfl s]
    dsimp only [k3_10]
    unfold visitWork visitNodes; simp only [Option.bind_eq_bind, Option.bind]
    unfold visitWork visitIterations; simp only [Option.bind_eq_bind, Option.bind]
    unfold visitWork visitNodes; simp only [Option.bind_eq_bind, Option.bind]
    unfold visitWork; simp only [Option.bind_eq_bind, Option.bind]
    rw [hdrop8, hs6_node]
    simp only [List.cons_append, List.nil_append]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hlb8_run]
    simp only [List.nil_append, Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hs6_low]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    simp only [Option.bind_eq_bind, Option.bind, pure, List.append_assoc, k4_10]
    rfl
  exact ⟨⟨⟨s4, lb8Code⟩, some (gBumpGrid 1, k4_10)⟩, hcut, rfl, by dsimp only; rw [hlb8_eq]; decide⟩

/-- Cut 2 for `cta 1 1`: emits the waiting half of `barrier_on_this_grid`
(`gWaitGrid 1`) with empty statement code. -/
private theorem cut2_prepare_11 (s : BlockState) :
    (k1_p1 1).prepare (arArgs 1 1) s = some ⟨⟨s, []⟩, some (gWaitGrid 1, k2_11)⟩ := by
  rfl

/-- Cut 3 for `cta 1 1`: runs the complete allreduce loop (`D5:625-642`) on tile `1`,
reading `(ViewName.ofSpace (cta 1 1) (.global 0) "symm_reduce_buffer", 1)` (which
resolves to `raceCell = ⟨.global 0, "symm_reduce_buffer", 1⟩`) and `("symm_reduce_buffer", 1)`,
writing `("symm_output_buffer", 1)`, and finishing (`next = none`). -/
private theorem cut3_prepare_11 (s : BlockState) (hc : CoreRegs 1 s) :
    ∃ cut,
      k2_11.prepare (arArgs 1 1) s = some cut ∧
      cut.next = none ∧
      (stmtsFoot cut.evaluated.code s).1 =
        {(ViewName.ofSpace (cta 1 1) (.global 0) "symm_reduce_buffer", (1 : Nat)),
         (("symm_reduce_buffer" : RegionName), (1 : Nat))} ∧
      (stmtsFoot cut.evaluated.code s).2 =
        {(("symm_output_buffer" : RegionName), (1 : Nat))} := by
  let lb10Code : List Stmt := match (loopBody[10]? : Option Node) with | some (.code ss) => ss | _ => []
  have hlb10_eq : lb10Code =
      [ .assign .int [] "__triton_dist_control_6_0_17_start" (Op.ref .nat [] "pid").castNatToInt,
        .assign .int [] "__triton_dist_control_6_0_17_stop"
          (.mul .int .nil (.ref .int [] "blocks_m") (.ref .int [] "blocks_n_per_chunk")),
        .assign .nat [] "__triton_dist_control_6_0_17_step" (.ref .nat [] "npid") ] := by rfl'
  let b0 := s.setReg "__triton_dist_control_6_0_17_start" .int [] (Tile.scalar (1 : Int))
  let b1 := b0.setReg "__triton_dist_control_6_0_17_stop" .int [] (Tile.scalar (2 : Int))
  let b2 := b1.setReg "__triton_dist_control_6_0_17_step" .nat [] (Tile.scalar (2 : Nat))
  let b3 := b2.setReg "tile_id" .int [] (Tile.scalar (1 : Int))
  have hlb10_run : stepStmts lb10Code s = some b2 := by
    rw [hlb10_eq]
    have h0 : stepStmt (.assign .int [] "__triton_dist_control_6_0_17_start" (Op.ref .nat [] "pid").castNatToInt) s = some b0 := by
      simp [-Tile.scalar_eta, b0, stepStmt, evalOp, hc.r_pid, Tile.scalar]
    have h1 : stepStmt (.assign .int [] "__triton_dist_control_6_0_17_stop"
        (.mul .int .nil (.ref .int [] "blocks_m") (.ref .int [] "blocks_n_per_chunk"))) b0 = some b1 := by
      have hbm : b0.regs .int [] "blocks_m" = some (Tile.scalar (1 : Int)) := by
        rw [setReg_ne _ _ (by decide), hc.r_bm]
      have hbn : b0.regs .int [] "blocks_n_per_chunk" = some (Tile.scalar (2 : Int)) := by
        rw [setReg_ne _ _ (by decide), hc.r_bn]
      simp [-Tile.scalar_eta, b1, stepStmt, hbm, hbn, Tile.bop, Tile.scalar, NumericDType.mul,
        Broadcast.leftIndex, Broadcast.rightIndex]
    have h2 : stepStmt (.assign .nat [] "__triton_dist_control_6_0_17_step" (.ref .nat [] "npid")) b1 = some b2 := by
      have hnp : b1.regs .nat [] "npid" = some (Tile.scalar (2 : Nat)) := by
        rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hc.r_npid]
      simp [-Tile.scalar_eta, b2, stepStmt, hnp]
    exact stepStmts_cons_eq h0 (stepStmts_cons_eq h1 (stepStmts_cons_eq h2 stepStmts.nil))
  have htile1 : stepStmt (.assign .int [] "tile_id" (.constInt 1)) b2 = some b3 := by
    simp [-Tile.scalar_eta, b3, stepStmt, evalOp, Tile.scalar]
  have hiter_tile : iterationBindings b2 "tile_id"
      (.intRange "__triton_dist_control_6_0_17_start" "__triton_dist_control_6_0_17_stop" "__triton_dist_control_6_0_17_step") =
      some [.assign .int [] "tile_id" (.constInt 1)] := by
    have h0 : b2.regs .int [] "__triton_dist_control_6_0_17_start" = some (Tile.scalar (1 : Int)) := by
      rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h1 : b2.regs .int [] "__triton_dist_control_6_0_17_stop" = some (Tile.scalar (2 : Int)) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have h2 : b2.regs .nat [] "__triton_dist_control_6_0_17_step" = some (Tile.scalar (2 : Nat)) := setReg_same ..
    simp only [iterationBindings, intReg, natReg, h0, h1, h2, Tile.scalar, Option.bind_eq_bind, Option.bind]; rfl
  have hkeep3 : ∀ dt sh nm,
      nm ∉ (["__triton_dist_control_6_0_17_start", "__triton_dist_control_6_0_17_stop",
             "__triton_dist_control_6_0_17_step", "tile_id"] : List RegName) →
      b3.regs dt sh nm = s.regs dt sh nm := by
    intro dt sh nm hnm
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hnm
    rcases hnm with ⟨h1, h2, h3, h4⟩
    rw [setReg_ne _ _ h4, setReg_ne _ _ h3, setReg_ne _ _ h2, setReg_ne _ _ h1]
  obtain ⟨c0, hc0_run, hc0_foot, hc0_mask, hc0_off, hc0_fv, hc0_st, hc0_sp, hc0_step⟩ := arCode0_exec b3
    (setReg_same ..)
    (by rw [hkeep3 _ _ "blocks_n_per_chunk" (by decide)]; exact hc.r_bn)
    (by rw [hkeep3 _ _ "ntokens" (by decide)]; exact hc.r_nt)
    (by rw [hkeep3 _ _ "N_per_chunk" (by decide)]; exact hc.r_npc)
    (by rw [hkeep3 _ _ "N" (by decide)]; exact hc.r_N)
    (by rw [hkeep3 _ _ "n_chunk" (by decide)]; exact hc.r_nc)
    (by rw [hkeep3 _ _ "num_ranks" (by decide)]; exact hc.r_nr)
  have hiter_r : iterationBindings c0 "r"
      (.intRange "__triton_dist_control_6_0_17_0_9_start" "__triton_dist_control_6_0_17_0_9_stop" "__triton_dist_control_6_0_17_0_9_step") =
      some [.assign .int [] "r" (.constInt 0), .assign .int [] "r" (.constInt 1)] := by
    simp only [iterationBindings, intReg, natReg, hc0_st, hc0_sp, hc0_step, Tile.scalar, Option.bind_eq_bind, Option.bind]; rfl
  let ai0Code : List Stmt := match (arInnerNodes[0]? : Option Node) with | some (.code ss) => ss | _ => []
  have hai0_eq : ai0Code =
      [ .assign .ptr [] "__triton_dist_site7_arg0" (.ptrAdd .nil (.ptrBase ("symm_reduce_buffer" : RegionName)) (.constNat 0)),
        .assign .int [] "__triton_dist_site7_arg1" (.ref .int [] "r") ] := by rfl'
  -- r = 0 iteration
  let peer0Reg : RegionName := ViewName.ofSpace (cta 1 1) (.global 0) "symm_reduce_buffer"
  let s7Stmt0 : Stmt := .assign .ptr [] "__triton_dist_site7_result" (.ptrAdd .nil (.ptrBase peer0Reg) (.constNat 0))
  let r0a := c0.setReg "r" .int [] (Tile.scalar (0 : Int))
  let r0b := r0a.setReg "__triton_dist_site7_arg0" .ptr [] (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat)))
  let r0c := r0b.setReg "__triton_dist_site7_arg1" .int [] (Tile.scalar (0 : Int))
  let r0d := r0c.setReg "__triton_dist_site7_result" .ptr [] (Tile.scalar (peer0Reg, (0 : Nat)))
  have hr0_bind : stepStmt (.assign .int [] "r" (.constInt 0)) c0 = some r0a := by
    simp [-Tile.scalar_eta, r0a, stepStmt, evalOp, Tile.scalar]
  have hr0_ai0 : stepStmts ai0Code r0a = some r0c := by
    rw [hai0_eq]
    have h0 : stepStmt (.assign .ptr [] "__triton_dist_site7_arg0"
        (.ptrAdd .nil (.ptrBase ("symm_reduce_buffer" : RegionName)) (.constNat 0))) r0a = some r0b := by
      simp [-Tile.scalar_eta, r0b, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
    have h1 : stepStmt (.assign .int [] "__triton_dist_site7_arg1" (.ref .int [] "r")) r0b = some r0c := by
      have hr : r0b.regs .int [] "r" = some (Tile.scalar (0 : Int)) := by rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
      simp [-Tile.scalar_eta, r0c, stepStmt, evalOp, hr]
    exact stepStmts_cons_eq h0 (stepStmts_cons_eq h1 stepStmts.nil)
  have hsite7_0 : ∃ s7, arInnerNodes[1]! = .site s7 ∧
      lowerSite (arArgs 1 1) { waits := [0], gridPhase := 1, work := [] } r0c s7 =
        some ({ waits := [0], gridPhase := 1, work := [] }, [.code [.code [s7Stmt0]]]) := by
    have ha0 : r0c.regs .ptr [] "__triton_dist_site7_arg0" =
        some (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat))) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have ha1 : r0c.regs .int [] "__triton_dist_site7_arg1" = some (Tile.scalar (0 : Int)) := setReg_same ..
    let t : BlockState := ((default : BlockState)
      |>.setReg "__triton_dist_site7_arg0" .ptr [] (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat))))
      |>.setReg "__triton_dist_site7_arg1" .int [] (Tile.scalar (0 : Int))
    have hnd : (match (arInnerNodes[1]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (arInnerNodes[1]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s7 =>
        refine ⟨s7, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs : s7 = (match (arInnerNodes[1]? : Option Node) with | some (.site x) => x | _ => s7) := by simp [hn]
        rw [lowerSite_dl_congr (t := t) (c := match s7.call with | .dl c => c | _ => .rank)
          (by rw [hs]; rfl')
          (fun reg hreg => by
            have hmem : reg ∈ (match (arInnerNodes[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) := by rw [hn]; exact hreg
            have hots : (match (arInnerNodes[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) =
                [⟨"__triton_dist_site7_arg0", .ptr, []⟩, ⟨"__triton_dist_site7_arg1", .int, []⟩] := by rfl'
            rw [hots] at hmem; simp at hmem
            rcases hmem with rfl | rfl
            · rw [ha0]; rw [setReg_ne _ _ (by decide)]; exact (setReg_same ..).symm
            · rw [ha1]; exact (setReg_same ..).symm)]
        rw [hs]; rfl'
      | _ => simp [hn] at hnd
  have hs7_0_run : stepStmt s7Stmt0 r0c = some r0d := by
    simp [-Tile.scalar_eta, s7Stmt0, r0d, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
  obtain ⟨r0e, vF1, hr0_in, hr0_foot, hr0_off, hr0_mask, hr0_fv⟩ := arInner_exec peer0Reg
    ⟨fun _ => FloatDType.real.cast .bf16 (some 0)⟩ r0d
    (setReg_same ..)
    (by rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hc0_off])
    (by rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hc0_mask])
    (by rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hc0_fv])
  -- r = 1 iteration
  let s7Stmt1 : Stmt := .assign .ptr [] "__triton_dist_site7_result" (.ptrAdd .nil (.ptrBase ("symm_reduce_buffer" : RegionName)) (.constNat 0))
  let r1a := r0e.setReg "r" .int [] (Tile.scalar (1 : Int))
  let r1b := r1a.setReg "__triton_dist_site7_arg0" .ptr [] (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat)))
  let r1c := r1b.setReg "__triton_dist_site7_arg1" .int [] (Tile.scalar (1 : Int))
  let r1d := r1c.setReg "__triton_dist_site7_result" .ptr [] (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat)))
  have hr1_bind : stepStmt (.assign .int [] "r" (.constInt 1)) r0e = some r1a := by
    simp [-Tile.scalar_eta, r1a, stepStmt, evalOp, Tile.scalar]
  have hr1_ai0 : stepStmts ai0Code r1a = some r1c := by
    rw [hai0_eq]
    have h0 : stepStmt (.assign .ptr [] "__triton_dist_site7_arg0"
        (.ptrAdd .nil (.ptrBase ("symm_reduce_buffer" : RegionName)) (.constNat 0))) r1a = some r1b := by
      simp [-Tile.scalar_eta, r1b, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
    have h1 : stepStmt (.assign .int [] "__triton_dist_site7_arg1" (.ref .int [] "r")) r1b = some r1c := by
      have hr : r1b.regs .int [] "r" = some (Tile.scalar (1 : Int)) := by rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
      simp [-Tile.scalar_eta, r1c, stepStmt, evalOp, hr]
    exact stepStmts_cons_eq h0 (stepStmts_cons_eq h1 stepStmts.nil)
  have hsite7_1 : ∃ s7, arInnerNodes[1]! = .site s7 ∧
      lowerSite (arArgs 1 1) { waits := [0], gridPhase := 1, work := [] } r1c s7 =
        some ({ waits := [0], gridPhase := 1, work := [] }, [.code [.code [s7Stmt1]]]) := by
    have ha0 : r1c.regs .ptr [] "__triton_dist_site7_arg0" =
        some (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat))) := by
      rw [setReg_ne _ _ (by decide)]; exact setReg_same ..
    have ha1 : r1c.regs .int [] "__triton_dist_site7_arg1" = some (Tile.scalar (1 : Int)) := setReg_same ..
    let t : BlockState := ((default : BlockState)
      |>.setReg "__triton_dist_site7_arg0" .ptr [] (Tile.scalar (("symm_reduce_buffer" : RegionName), (0 : Nat))))
      |>.setReg "__triton_dist_site7_arg1" .int [] (Tile.scalar (1 : Int))
    have hnd : (match (arInnerNodes[1]? : Option Node) with | some (.site _) => Bool.true | _ => Bool.false) = Bool.true := by rfl'
    cases hn : (arInnerNodes[1]? : Option Node) with
    | none => simp [hn] at hnd
    | some nd =>
      cases nd with
      | site s7 =>
        refine ⟨s7, by simp [List.getElem!_eq_getElem?_getD, hn], ?_⟩
        have hs : s7 = (match (arInnerNodes[1]? : Option Node) with | some (.site x) => x | _ => s7) := by simp [hn]
        rw [lowerSite_dl_congr (t := t) (c := match s7.call with | .dl c => c | _ => .rank)
          (by rw [hs]; rfl')
          (fun reg hreg => by
            have hmem : reg ∈ (match (arInnerNodes[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) := by rw [hn]; exact hreg
            have hots : (match (arInnerNodes[1]? : Option Node) with | some (.site x) => x.operandTypes | _ => []) =
                [⟨"__triton_dist_site7_arg0", .ptr, []⟩, ⟨"__triton_dist_site7_arg1", .int, []⟩] := by rfl'
            rw [hots] at hmem; simp at hmem
            rcases hmem with rfl | rfl
            · rw [ha0]; rw [setReg_ne _ _ (by decide)]; exact (setReg_same ..).symm
            · rw [ha1]; exact (setReg_same ..).symm)]
        rw [hs]; rfl'
      | _ => simp [hn] at hnd
  have hs7_1_run : stepStmt s7Stmt1 r1c = some r1d := by
    simp [-Tile.scalar_eta, s7Stmt1, r1d, stepStmt, evalOp, Tile.ptrAdd, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex]
  obtain ⟨r1e, vF2, hr1_in, hr1_foot, hr1_off, hr1_mask, hr1_fv⟩ := arInner_exec "symm_reduce_buffer" vF1 r1d
    (setReg_same ..)
    (by rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hr0_off])
    (by rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hr0_mask])
    (by rw [setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), setReg_ne _ _ (by decide), hr0_fv])
  obtain ⟨sEnd, hst_run, hst_foot⟩ := arStore_exec vF2 r1e hr1_off hr1_mask hr1_fv
  let fullCode : List Stmt :=
    lb10Code ++ [.assign .int [] "tile_id" (.constInt 1)] ++ arCode0 ++
    ([.assign .int [] "r" (.constInt 0)] ++ ai0Code ++ [s7Stmt0] ++ arInnerCode) ++
    ([.assign .int [] "r" (.constInt 1)] ++ ai0Code ++ [s7Stmt1] ++ arInnerCode) ++
    arStoreCode
  have hdrop10 : loopBody.drop 10 = [.code lb10Code, loopBody[11]!] := by rfl'
  have hlb11_node : loopBody[11]! = .loop "tile_id"
      (.intRange "__triton_dist_control_6_0_17_start" "__triton_dist_control_6_0_17_stop" "__triton_dist_control_6_0_17_step")
      arLoopNodes := by rfl'
  have har_eq : arLoopNodes = [.code arCode0, arLoopNodes[1]!, .code arStoreCode] := by rfl'
  have har1_node : arLoopNodes[1]! = .loop "r"
      (.intRange "__triton_dist_control_6_0_17_0_9_start" "__triton_dist_control_6_0_17_0_9_stop" "__triton_dist_control_6_0_17_0_9_step")
      arInnerNodes := by rfl'
  have hain_eq : arInnerNodes = [.code ai0Code, arInnerNodes[1]!, .code arInnerCode] := by rfl'
  have hcut : k2_11.prepare (arArgs 1 1) s = some ⟨⟨sEnd, fullCode⟩, none⟩ := by
    obtain ⟨s7a, hs7a_node, hs7a_low⟩ := hsite7_0
    obtain ⟨s7b, hs7b_node, hs7b_low⟩ := hsite7_1
    have hs7_eq : s7a = s7b := by rw [hs7a_node] at hs7b_node; cases hs7b_node; rfl
    subst hs7_eq
    rw [prepare_enter_eq 1 1 k2_11 rfl rfl rfl s]
    dsimp only [k2_11]
    unfold visitWork; dsimp only
    rw [hdrop10, hlb11_node]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hlb10_run]
    simp only [List.nil_append, Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hiter_tile]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitIterations
    rw [prefixRun_eq (by decide) (stepStmts_cons_eq htile1 stepStmts.nil)]
    simp only [Option.bind_eq_bind, Option.bind]
    rw [har_eq, har1_node]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hc0_run]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hiter_r]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitIterations
    rw [prefixRun_eq (by decide) (stepStmts_cons_eq hr0_bind stepStmts.nil)]
    simp only [Option.bind_eq_bind, Option.bind]
    rw [hain_eq, hs7a_node]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hr0_ai0]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hs7a_low]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    rw [prefixRun_eq (by simp [s7Stmt0, noAtomicStmts, noAtomicStmt]) (stepStmts_cons_eq hs7_0_run stepStmts.nil)]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hr0_in]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitIterations
    rw [prefixRun_eq (by decide) (stepStmts_cons_eq hr1_bind stepStmts.nil)]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hr1_ai0]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [hs7b_low]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    rw [prefixRun_eq (by decide) (stepStmts_cons_eq hs7_1_run stepStmts.nil)]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitSite
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes visitNode
    rw [prefixRun_eq (by decide) hr1_in]
    simp only [Option.bind_eq_bind, Option.bind]
    unfold visitNodes
    simp only [Option.bind_eq_bind, Option.bind, pure]
    unfold visitIterations
    simp only [Option.bind_eq_bind, Option.bind, pure]
    rw [prefixRun_eq (by decide) hst_run]
    simp only [Option.bind_eq_bind, Option.bind, pure]
    unfold visitWork visitIterations; simp only [Option.bind_eq_bind, Option.bind, pure]
    unfold visitWork visitNodes; simp only [Option.bind_eq_bind, Option.bind, pure]
    unfold visitWork
    simp only [pure, List.append_assoc, fullCode]
  -- Compute exact footprint of `fullCode`
  have hpre0_run : stepStmts (lb10Code ++ [.assign .int [] "tile_id" (.constInt 1)] ++ arCode0) s = some c0 :=
    stepStmts_append (stepStmts_append hlb10_run (stepStmts_cons_eq htile1 stepStmts.nil)) hc0_run
  have hpre0_foot : stmtsFoot (lb10Code ++ [.assign .int [] "tile_id" (.constInt 1)] ++ arCode0) s = (∅, ∅) := by
    rw [stmtsFoot_append (stepStmts_append hlb10_run (stepStmts_cons_eq htile1 stepStmts.nil)),
        stmtsFoot_append hlb10_run, stmtsFoot_of_pure lb10Code (by rw [hlb10_eq]; decide),
        stmtsFoot_of_pure [.assign .int [] "tile_id" (.constInt 1)] (by decide), hc0_foot]
    simp [Foot.seq]
  have hmid0_pre : stepStmts ([.assign .int [] "r" (.constInt 0)] ++ ai0Code ++ [s7Stmt0]) c0 = some r0d :=
    stepStmts_append (stepStmts_append (stepStmts_cons_eq hr0_bind stepStmts.nil) hr0_ai0) (stepStmts_cons_eq hs7_0_run stepStmts.nil)
  have hmid0_run : stepStmts ([.assign .int [] "r" (.constInt 0)] ++ ai0Code ++ [s7Stmt0] ++ arInnerCode) c0 = some r0e :=
    stepStmts_append hmid0_pre hr0_in
  have hmid0_foot : stmtsFoot ([.assign .int [] "r" (.constInt 0)] ++ ai0Code ++ [s7Stmt0] ++ arInnerCode) c0 =
      ({(peer0Reg, (1 : Nat))}, ∅) := by
    have hp0 : ([Stmt.assign .int [] "r" (.constInt 0)] ++ ai0Code ++ [s7Stmt0]).all pureStmt = Bool.true := by
      rw [hai0_eq]
      simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_true]
      rw [pureStmt_ptrBase_assign]; rfl
    rw [stmtsFoot_append hmid0_pre, stmtsFoot_of_pure _ hp0, hr0_foot]
    simp [Foot.seq]
  have hmid1_pre : stepStmts ([.assign .int [] "r" (.constInt 1)] ++ ai0Code ++ [s7Stmt1]) r0e = some r1d :=
    stepStmts_append (stepStmts_append (stepStmts_cons_eq hr1_bind stepStmts.nil) hr1_ai0) (stepStmts_cons_eq hs7_1_run stepStmts.nil)
  have hmid1_run : stepStmts ([.assign .int [] "r" (.constInt 1)] ++ ai0Code ++ [s7Stmt1] ++ arInnerCode) r0e = some r1e :=
    stepStmts_append hmid1_pre hr1_in
  have hmid1_foot : stmtsFoot ([.assign .int [] "r" (.constInt 1)] ++ ai0Code ++ [s7Stmt1] ++ arInnerCode) r0e =
      ({(("symm_reduce_buffer" : RegionName), (1 : Nat))}, ∅) := by
    have hp1 : ([Stmt.assign .int [] "r" (.constInt 1)] ++ ai0Code ++ [s7Stmt1]).all pureStmt = Bool.true := by
      rw [hai0_eq]
      simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_true]
      rw [pureStmt_ptrBase_assign]; rfl
    rw [stmtsFoot_append hmid1_pre, stmtsFoot_of_pure _ hp1, hr1_foot]
    simp [Foot.seq]
  have hfull_foot : stmtsFoot fullCode s =
      ({(peer0Reg, (1 : Nat)), (("symm_reduce_buffer" : RegionName), (1 : Nat))},
       {(("symm_output_buffer" : RegionName), (1 : Nat))}) := by
    unfold fullCode
    rw [stmtsFoot_append (stepStmts_append (stepStmts_append hpre0_run hmid0_run) hmid1_run),
        stmtsFoot_append (stepStmts_append hpre0_run hmid0_run),
        stmtsFoot_append hpre0_run, hpre0_foot, hmid0_foot, hmid1_foot, hst_foot]
    simp only [Foot.seq, Set.empty_union, Set.union_empty, Set.insert_eq]
  exact ⟨_, hcut, rfl, by rw [hfull_foot], by rw [hfull_foot]⟩

/-! ### Step combinators and the 24-step concrete racing run on `sourceLaunch` -/

private theorem no_inFlight_of_no_init {s : Config Cursor}
    (h : ∀ ae ∈ s.trace, ∀ t, ae.2 ≠ .initiate t) (p : Addr) : ¬ InFlight s.trace p := by
  rintro ⟨t, hpos, _⟩
  change 0 < s.trace.countP _ - s.trace.countP _ at hpos
  have hzero : s.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]; intro ae hae; simp [h ae hae t]
  omega

private theorem segStep_of_cut {s : Config Cursor} {r p : Fin 2} {pc : Cursor} {cut : CutResult}
    (hnum : s.mem.numRanks = 2) (hinv : pc.invalid = Bool.false) (hret : pc.returned = none)
    (hat : s.pc (cta r p) = some (.ready pc))
    (hprep : pc.prepare (arArgs r p) (s.mem.view (cta r p)) = some cut)
    (hacc : ∀ q ∈ (Segment.ofStmts (cta r p) cut.evaluated.code).reads s.mem ∪
        (Segment.ofStmts (cta r p) cut.evaluated.code).writes s.mem,
        AccessibleAt isSymm (cta r p) q ∧ ¬ InFlight s.trace q) :
    let a := cta r p
    let m' := s.mem.setView a cut.evaluated.state
    let rd := (Segment.ofStmts a cut.evaluated.code).reads s.mem
    let wr := (Segment.ofStmts a cut.evaluated.code).writes s.mem
    step sourceLaunch s (.agent a)
      { s with
        mem := m'
        history := s.history ++ [.segment a rd wr]
        pc := Function.update s.pc a (((sourceLaunch.program a).next pc s.mem).cursor) } ∧
    (∀ q ∉ wr, m'.cell q = s.mem.cell q) ∧
    m'.numRanks = 2 ∧
    (∀ a' ≠ a, m'.context a' = s.mem.context a') ∧
    (m'.view a).regs = cut.evaluated.state.regs := by
  have hpp : prepareIn (arArgs r p) pc s.mem = some cut := by
    have hag : (arArgs r p).agent.cta?.isSome = Bool.true := rfl
    have hrn : s.mem.numRanks = (arArgs r p).numRanks := hnum
    simp only [prepareIn, hag, hrn, guard, ite_true, bind, pure, Option.bind_some]
    exact hprep
  have hent : enterDist (arArgs r p) pc s.mem = some s.mem := by simp [enterDist, hret]
  have hin : pc.enter (s.mem.view (cta r p)) = some (s.mem.view (cta r p)) := by
    simp [Cursor.enter, hret, hinv]
  have hcodeRun := Cursor.prepare_code_runs hprep hin
  have hsrcRun : (Segment.ofStmts (cta r p) cut.evaluated.code).run s.mem =
      some (s.mem.setView (cta r p) cut.evaluated.state) := by
    rw [Segment.ofStmts_run_view, hcodeRun]; rfl
  have hrun : ((sourceLaunch.program (cta r p)).segment pc).run s.mem =
      some (s.mem.setView (cta r p) cut.evaluated.state) := by
    change ((agentProgram (agentArgs (cta r p))).segment pc).run s.mem = _
    rw [agentArgs_cta]
    simpa only [agentProgram, hpp, hent, Option.bind_some, bind, pure] using hsrcRun
  have hrd : ((sourceLaunch.program (cta r p)).segment pc).reads s.mem =
      (Segment.ofStmts (cta r p) cut.evaluated.code).reads s.mem := by
    change ((agentProgram (agentArgs (cta r p))).segment pc).reads s.mem = _
    rw [agentArgs_cta]; simp only [agentProgram, hpp, hent]; rfl
  have hwr : ((sourceLaunch.program (cta r p)).segment pc).writes s.mem =
      (Segment.ofStmts (cta r p) cut.evaluated.code).writes s.mem := by
    change ((agentProgram (agentArgs (cta r p))).segment pc).writes s.mem = _
    rw [agentArgs_cta]; simp only [agentProgram, hpp, hent]; rfl
  have hst := step.segment (l := sourceLaunch) (s := s) (a := cta r p) (pc := pc)
    (seg := (sourceLaunch.program (cta r p)).segment pc) hat rfl rfl
    (by rw [hrd, hwr]; exact hacc) hrun
  refine ⟨by simpa only [hrd, hwr] using hst, ?_, ?_, ?_, ?_⟩
  · intro q hq
    exact (Segment.ofStmts_footprintSound_of_cta (a := cta r p) (c := ⟨r.val, [p.val]⟩) rfl
      cut.evaluated.code).frame s.mem _ hsrcRun q hq
  · simpa [DistState.setView, DistState.setBlock, DistState.write] using hnum
  · intro a' hne
    have hne' : a' ≠ Agent.cta ⟨r.val, [p.val]⟩ := hne
    simp [DistState.setView, DistState.setBlock, DistState.write, cta, hne']
  · simp [DistState.view, DistState.setView, DistState.block, DistState.setBlock, DistState.project, DistState.write, cta]

private theorem next_cursor_emit {s : DistState} {r p : Fin 2} {pc : Cursor} {cut : CutResult}
    {g : SiteGroup} {k : Cursor}
    (hnum : s.numRanks = 2)
    (hprep : pc.prepare (arArgs r p) (s.view (cta r p)) = some cut)
    (hnext : cut.next = some (g, k)) (htail : g.tail = []) :
    ((sourceLaunch.program (cta r p)).next pc s).cursor =
      some (.waiting (g.head.emission (cta r p)) [] (k.resume g)) := by
  have hpp : prepareIn (arArgs r p) pc s = some cut := by
    have hag : (arArgs r p).agent.cta?.isSome = Bool.true := rfl
    simp only [prepareIn, hag, hnum, arArgs, guard, ite_true, bind, pure, Option.bind_some]
    exact hprep
  change ((agentProgram (agentArgs (cta r p))).next pc s).cursor = _
  rw [agentArgs_cta]
  simp only [agentProgram, hpp, hnext, htail, Next.cursor, Option.bind_eq_bind, Option.bind, List.map_nil]; rfl

private theorem next_cursor_finish {s : DistState} {r p : Fin 2} {pc : Cursor} {cut : CutResult}
    (hnum : s.numRanks = 2)
    (hprep : pc.prepare (arArgs r p) (s.view (cta r p)) = some cut)
    (hnext : cut.next = none) :
    ((sourceLaunch.program (cta r p)).next pc s).cursor = none := by
  have hpp : prepareIn (arArgs r p) pc s = some cut := by
    have hag : (arArgs r p).agent.cta?.isSome = Bool.true := rfl
    simp only [prepareIn, hag, hnum, arArgs, guard, ite_true, bind, pure, Option.bind_some]
    exact hprep
  change ((agentProgram (agentArgs (cta r p))).next pc s).cursor = _
  rw [agentArgs_cta]
  simp [agentProgram, hpp, hnext, Next.cursor]

private theorem fireOneStep {s : Config Cursor} {r p : Fin 2} {g : SiteGroup} {k : Cursor}
    {mem : DistState} {v : Option MemCell}
    (hat : s.pc (cta r p) = some (.waiting (g.head.emission (cta r p)) [] (k.resume g)))
    (hactor : (g.head.emission (cta r p)).actor = cta r p)
    (hacc : (g.head.emission (cta r p)).event.AccessibleBy isSymm (cta r p))
    (hnoInit : ∀ ae ∈ s.trace, ∀ t, ae.2 ≠ .initiate t)
    (hpend : s.pending = [])
    (hread : g.readLane = none)
    (hfire : Fire sourceLaunch s.toMachine (g.head.emission (cta r p)) mem s.pending v) :
    step sourceLaunch s (.agent (cta r p))
      { mem := mem
        history := s.history ++ [.issued (cta r p) (g.head.emission (cta r p))]
        pending := []
        pc := Function.update s.pc (cta r p) (some (.ready k)) } := by
  have hst := step.fire (l := sourceLaunch) (s := s) (a := cta r p) hat
    (fun y hy => by simp at hy; subst hy; rw [hactor]; simp [cta, Agent.within, Agent.cta?, Agent.rankOf])
    (FireGroup.cons (by rw [hactor]; exact hacc)
      (fun _ q _ _ => no_inFlight_of_no_init hnoInit q)
      (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hpend] at ho; cases ho))
      hfire (FireGroup.nil _))
  simpa [hpend, Cursor.resume, hread] using hst

private theorem blockAgree_empty_of_context {r p : Fin 2} {σ : DistState}
    (hctx : σ.context (cta r p) = initState.context (cta r p)) :
    BlockAgree ∅ (pureView r p) (σ.view (cta r p)) := by
  refine ⟨fun _ _ h => False.elim h, ?_, ?_, ?_, ?_⟩
  · change initRegs r.val = (σ.context (cta r p)).regs
    rw [hctx]; rfl
  · rfl
  · change (fun _ _ => 0) = (σ.context (cta r p)).undef
    rw [hctx]; rfl
  · change (fun ax => if ax = 0 then 2 else 1) = (σ.context (cta r p)).numPids
    rw [hctx]; rfl

private theorem coreRegs_of_regs_eq {p : Fin 2} {s1 s2 : BlockState}
    (h : s1.regs = s2.regs) (hc : CoreRegs p s2) : CoreRegs p s1 :=
  { r_pid := h ▸ hc.r_pid, r_npid := h ▸ hc.r_npid, r_nt := h ▸ hc.r_nt, r_N := h ▸ hc.r_N,
    r_npc := h ▸ hc.r_npc, r_sn := h ▸ hc.r_sn, r_bm := h ▸ hc.r_bm, r_bn := h ▸ hc.r_bn,
    r_nc := h ▸ hc.r_nc, r_nr := h ▸ hc.r_nr }

private theorem acc_local (r p : Fin 2) (reg : RegionName) (off : Nat) :
    AccessibleAt isSymm (cta r p) ⟨.global r.val, reg, off⟩ :=
  ⟨accessible_global _ _, Or.inl rfl⟩

private theorem acc_symm (a : Agent) (r : Nat) (reg : RegionName) (off : Nat)
    (hs : isSymm reg = Bool.true) :
    AccessibleAt isSymm a ⟨.global r, reg, off⟩ :=
  ⟨accessible_global _ _, Or.inr hs⟩

private theorem viewName_address_local (r p : Fin 2) (reg : RegionName) (off : Nat)
    (hnot : reg.name.toList.head? ≠ some '@') :
    ViewName.address (cta r p) reg off = ⟨.global r.val, reg, off⟩ := by
  have hsp : ∀ (cs : List Char) (h : cs.head? ≠ some '@'),
      ViewName.splitPrefix cs = (0, ⟨cs, by cases cs with | nil => simp | cons c t => simp at h; simp [h]⟩) := by
    intro cs h
    cases cs with
    | nil => rfl
    | cons c t => simp at h; simp [ViewName.splitPrefix, h]
  cases reg with | mk s =>
  have hs := hsp s.toList hnot
  simp only [ViewName.address, ViewName.unpack, hs, Nat.unpair_zero, Prod.fst_zero, Prod.snd_zero,
    ViewName.joinPrefix, List.replicate_zero, List.nil_append, String.ofList_toList,
    ViewName.spaceAt, ViewName.ctaSpace, cta]

private theorem count?_word_nat (s : Config Cursor) (q : Addr) (n : Nat)
    (h : s.mem.cell q = .of .nat n) :
    s.toMachine.count? sourceLaunch.initialCount (.word q) = some n := by
  simp only [Machine.count?, Config.toMachine, h]
  rfl

private theorem trace_no_init_append_seg {h : History} {a : Agent} {rd wr : Set Addr}
    (hn : ∀ ae ∈ h.filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t) :
    ∀ ae ∈ (h ++ [Occurrence.segment a rd wr]).filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t := by
  intro ae hae t
  simp only [List.filterMap_append, List.mem_append, List.filterMap_cons, List.filterMap_nil,
    Occurrence.event?, List.not_mem_nil, or_false] at hae
  exact hn ae hae t

private theorem trace_no_init_append_iss {h : History} {a : Agent} {e : Emission}
    (hn : ∀ ae ∈ h.filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t)
    (he : ∀ t, e.event ≠ .initiate t) :
    ∀ ae ∈ (h ++ [Occurrence.issued a e]).filterMap Occurrence.event?, ∀ t, ae.2 ≠ .initiate t := by
  intro ae hae t
  simp only [List.filterMap_append, List.mem_append, List.filterMap_cons, List.filterMap_nil,
    Occurrence.event?, List.mem_singleton] at hae
  rcases hae with hae | rfl
  · exact hn ae hae t
  · exact he t

/-- Concrete 24-step execution of compiled `reduceTopkAllreduceBody` (`sourceLaunch`)
exhibiting the missing-grid-barrier `DataRace` on `raceCell = ⟨.global 0, "symm_reduce_buffer", 1⟩`. -/
theorem source_missing_grid_barrier_race :
    ∃ sched final,
      Run sourceLaunch (sourceLaunch.initial initState) sched final ∧
      DataRace sourceLaunch final.history := by
  let s0 := sourceLaunch.initial initState
  -- Helper: run Cut 0 + fire `dl.wait(gemm_done_flag_ptr[0] == 1)` for any CTA `(r, p)`
  have doCut0 : ∀ (s : Config Cursor) (r p : Fin 2),
      s.mem.numRanks = 2 → s.pending = [] →
      s.pc (cta r p) = some (.ready arBody.start) →
      s.mem.context (cta r p) = initState.context (cta r p) →
      s.mem.cell ⟨.global r.val, "gemm_done_flag_ptr", 0⟩ = .of .nat 1 →
      (∀ ae ∈ s.trace, ∀ t, ae.2 ≠ .initiate t) →
      ∃ s' c1 c2,
        Run sourceLaunch s [c1, c2] s' ∧
        s'.mem.numRanks = 2 ∧ s'.pending = [] ∧
        s'.pc = Function.update s.pc (cta r p) (some (.ready k0)) ∧
        CoreRegs p (s'.mem.view (cta r p)) ∧
        (∀ a' ≠ cta r p, s'.mem.context a' = s.mem.context a') ∧
        (∀ q, s'.mem.cell q = s.mem.cell q) ∧
        s'.history = s.history ++ [.segment (cta r p) ∅ ∅, .issued (cta r p) ((gWaitGemm r).head.emission (cta r p))] ∧
        (∀ ae ∈ s'.trace, ∀ t, ae.2 ≠ .initiate t) := by
    intro s r p hnum hpend hpc hctx hgemm hnoInit
    obtain ⟨cut, hprep, hnext, hpure, hcore⟩ := cut0_prepare r p (s.mem.view (cta r p)) (blockAgree_empty_of_context hctx)
    have hrd0 : (Segment.ofStmts (cta r p) cut.evaluated.code).reads s.mem = ∅ := by
      ext q; simp [Segment.ofStmts, stmtsFoot_of_pure _ hpure]
    have hwr0 : (Segment.ofStmts (cta r p) cut.evaluated.code).writes s.mem = ∅ := by
      ext q; simp [Segment.ofStmts, stmtsFoot_of_pure _ hpure]
    obtain ⟨hst1, hcell1, hnum1, hctx1, hregs1⟩ :=
      segStep_of_cut hnum rfl rfl hpc hprep (by rw [hrd0, hwr0]; simp)
    have hcur1 := next_cursor_emit hnum hprep hnext rfl
    let s1 : Config Cursor :=
      { s with
        mem := s.mem.setView (cta r p) cut.evaluated.state
        history := s.history ++ [.segment (cta r p) ∅ ∅]
        pc := Function.update s.pc (cta r p) (some (.waiting ((gWaitGemm r).head.emission (cta r p)) [] (k0.resume (gWaitGemm r)))) }
    have hst1' : step sourceLaunch s (.agent (cta r p)) s1 := by
      simpa only [s1, hrd0, hwr0, hcur1] using hst1
    have hnoInit1 : ∀ ae ∈ s1.trace, ∀ t, ae.2 ≠ .initiate t := trace_no_init_append_seg hnoInit
    have hgemm1 : s1.mem.cell ⟨.global r.val, "gemm_done_flag_ptr", 0⟩ = .of .nat 1 := by
      rw [hcell1 _ (by simp [hwr0]), hgemm]
    have hf1 : Fire sourceLaunch s1.toMachine ((gWaitGemm r).head.emission (cta r p)) s1.mem s1.pending (some (.of .nat 1)) :=
      Fire.wait (cta r p) (.word ⟨.global r.val, "gemm_done_flag_ptr", 0⟩) .eq 1 (.atomic .gpu .acquire) 1
        (count?_word_nat s1 _ 1 hgemm1) rfl
    have hst2 := fireOneStep (s := s1) (r := r) (p := p) (g := gWaitGemm r) (k := k0)
      (by simp [s1, Function.update_self]) rfl
      (by intro _ q _ hq; simp [gWaitGemm, SiteEvent.emission, Event.accesses] at hq
          rw [hq.2.1]; exact acc_local r p "gemm_done_flag_ptr" 0)
      hnoInit1 hpend rfl hf1
    refine ⟨_, .agent (cta r p), .agent (cta r p), Run.cons hst1' (Run.cons hst2 (Run.nil _)),
      hnum1, rfl, by simp [s1, Function.update_idem], coreRegs_of_regs_eq hregs1 hcore, hctx1,
      fun q => hcell1 q (by simp [hwr0]), by simp [s1, List.append_assoc],
      trace_no_init_append_iss hnoInit1 (fun _ h => by simp [gWaitGemm, SiteEvent.emission] at h)⟩
  -- Helper: run Cut 1 + fire `st(topk_done_ptr[0], 1)` for CTA `(r, 0)`
  have doCut1_p0 : ∀ (s : Config Cursor) (r : Fin 2),
      s.mem.numRanks = 2 → s.pending = [] →
      s.pc (cta r 0) = some (.ready k0) →
      CoreRegs 0 (s.mem.view (cta r 0)) →
      (∀ ae ∈ s.trace, ∀ t, ae.2 ≠ .initiate t) →
      ∃ s' rd1 c1 c2,
        Run sourceLaunch s [c1, c2] s' ∧
        s'.mem.numRanks = 2 ∧ s'.pending = [] ∧
        s'.pc = Function.update s.pc (cta r 0) (some (.ready k1_p0)) ∧
        CoreRegs 0 (s'.mem.view (cta r 0)) ∧
        (∀ a' ≠ cta r 0, s'.mem.context a' = s.mem.context a') ∧
        s'.mem.cell ⟨.global r.val, "topk_done_ptr", 0⟩ = .of .nat 1 ∧
        (∀ q, q ≠ ⟨.global r.val, "symm_reduce_buffer", 0⟩ → q ≠ ⟨.global r.val, "topk_done_ptr", 0⟩ →
          s'.mem.cell q = s.mem.cell q) ∧
        s'.history = s.history ++
          [.segment (cta r 0) rd1 {⟨.global r.val, "symm_reduce_buffer", 0⟩},
           .issued (cta r 0) ((gStoreTopk r).head.emission (cta r 0))] ∧
        (∀ ae ∈ s'.trace, ∀ t, ae.2 ≠ .initiate t) := by
    intro s r hnum hpend hpc hcore hnoInit
    obtain ⟨cut, hprep, hnext, hrd_sub, hwr_eq, hcore1⟩ := cut1_prepare_p0 r (s.mem.view (cta r 0)) hcore
    have hwr1 : (Segment.ofStmts (cta r 0) cut.evaluated.code).writes s.mem =
        {⟨.global r.val, "symm_reduce_buffer", 0⟩} := by
      ext q; simp only [Segment.ofStmts, hwr_eq, Set.mem_setOf_eq, Set.mem_singleton_iff]
      constructor
      · rintro ⟨x, rfl, rfl⟩; exact viewName_address_local r 0 "symm_reduce_buffer" 0 (by decide)
      · rintro rfl; exact ⟨("symm_reduce_buffer", 0), rfl, viewName_address_local r 0 "symm_reduce_buffer" 0 (by decide)⟩
    have hacc1 : ∀ q ∈ (Segment.ofStmts (cta r 0) cut.evaluated.code).reads s.mem ∪
        (Segment.ofStmts (cta r 0) cut.evaluated.code).writes s.mem,
        AccessibleAt isSymm (cta r 0) q ∧ ¬ InFlight s.trace q := by
      intro q hq
      refine ⟨?_, no_inFlight_of_no_init hnoInit q⟩
      rw [hwr1] at hq
      rcases hq with ⟨x, hx, rfl⟩ | rfl
      · have hx' := hrd_sub hx; simp only [Set.mem_singleton_iff] at hx'; subst hx'
        rw [viewName_address_local r 0 "grouped_gemm_out_ptr" 0 (by decide)]
        exact acc_local r 0 "grouped_gemm_out_ptr" 0
      · exact acc_local r 0 "symm_reduce_buffer" 0
    obtain ⟨hst1, hcell1, hnum1, hctx1, hregs1⟩ := segStep_of_cut hnum rfl rfl hpc hprep hacc1
    have hcur1 := next_cursor_emit hnum hprep hnext rfl
    let rd1 := (Segment.ofStmts (cta r 0) cut.evaluated.code).reads s.mem
    let s1 : Config Cursor :=
      { s with
        mem := s.mem.setView (cta r 0) cut.evaluated.state
        history := s.history ++ [.segment (cta r 0) rd1 {⟨.global r.val, "symm_reduce_buffer", 0⟩}]
        pc := Function.update s.pc (cta r 0) (some (.waiting ((gStoreTopk r).head.emission (cta r 0)) [] (k1_p0.resume (gStoreTopk r)))) }
    have hst1' : step sourceLaunch s (.agent (cta r 0)) s1 := by
      simpa only [s1, rd1, hwr1, hcur1] using hst1
    have hnoInit1 := trace_no_init_append_seg (a := cta r 0) (rd := rd1) (wr := {⟨.global r.val, "symm_reduce_buffer", 0⟩}) hnoInit
    have hf1 : Fire sourceLaunch s1.toMachine ((gStoreTopk r).head.emission (cta r 0))
        (physWrites.put s1.mem ⟨.global r.val, "topk_done_ptr", 0⟩ (.of .nat 1)) s1.pending none :=
      Fire.store (cta r 0) ⟨.global r.val, "topk_done_ptr", 0⟩ (.atomic .sys .release) (.of .nat 1)
    have hst2 := fireOneStep (s := s1) (r := r) (p := 0) (g := gStoreTopk r) (k := k1_p0)
      (by simp [s1, Function.update_self]) rfl
      (by intro _ q _ hq; simp [gStoreTopk, SiteEvent.emission, Event.accesses] at hq
          rw [hq.2.1]; exact acc_symm _ _ _ _ (by decide))
      hnoInit1 hpend rfl hf1
    have hput_num : (physWrites.put s1.mem ⟨.global r.val, "topk_done_ptr", 0⟩ (.of .nat 1)).numRanks = 2 := by
      simpa [physWrites, DistState.putCell] using hnum1
    have hput_ctx : ∀ a', (physWrites.put s1.mem ⟨.global r.val, "topk_done_ptr", 0⟩ (.of .nat 1)).context a' = s1.mem.context a' := by
      intro a'; rfl
    have hput_regs : ((physWrites.put s1.mem ⟨.global r.val, "topk_done_ptr", 0⟩ (.of .nat 1)).view (cta r 0)).regs =
        cut.evaluated.state.regs := by
      change (s1.mem.view (cta r 0)).regs = _; exact hregs1
    refine ⟨_, rd1, .agent (cta r 0), .agent (cta r 0), Run.cons hst1' (Run.cons hst2 (Run.nil _)),
      hput_num, rfl, by simp [s1, Function.update_idem], coreRegs_of_regs_eq hput_regs hcore1,
      fun a' hne => by rw [hput_ctx]; exact hctx1 a' hne,
      physWrites.read_same _ _ _,
      fun q hq1 hq2 => by rw [physWrites.read_other _ _ _ _ hq2]; exact hcell1 q (by simp [hwr1, hq1]),
      by simp [s1, List.append_assoc],
      trace_no_init_append_iss hnoInit1 (fun _ h => by simp [gStoreTopk, SiteEvent.emission] at h)⟩
  -- Now chain the concrete 24-step schedule!
  have hnoInit0 : ∀ ae ∈ s0.trace, ∀ t, ae.2 ≠ .initiate t := by intro _ h; simp [s0, Launch.initial, Machine.trace] at h
  -- 1. CTA (0, 0): Cut 0 (steps 0-1) + Cut 1 (steps 2-3, publishes topk_done[rank 0] = 1)
  obtain ⟨s1, _, _, hr1, hnum1, hpend1, hpc1, hcore1, hctx1, hcell1, hhist1, hni1⟩ :=
    doCut0 s0 0 0 rfl rfl (by rfl) rfl (by simp [s0, Launch.initial, initState]) hnoInit0
  obtain ⟨s2, rd00, _, _, hr2, hnum2, hpend2, hpc2, _, hctx2, htopk0_2, hcell2, hhist2, hni2⟩ :=
    doCut1_p0 s1 0 hnum1 hpend1 (by rw [hpc1, Function.update_self]) hcore1 hni1
  -- 2. CTA (1, 0): Cut 0 (steps 4-5) + Cut 1 (steps 6-7, publishes topk_done[rank 1] = 1)
  obtain ⟨s3, _, _, hr3, hnum3, hpend3, hpc3, hcore3, hctx3, hcell3, hhist3, hni3⟩ :=
    doCut0 s2 1 0 hnum2 hpend2
      (by rw [hpc2, Function.update_of_ne (by decide), hpc1, Function.update_of_ne (by decide)]; rfl)
      (by rw [hctx2 _ (by decide), hctx1 _ (by decide)]; rfl)
      (by rw [hcell2 _ (by decide) (by decide), hcell1]; simp [s0, Launch.initial, initState]) hni2
  obtain ⟨s4, rd10, _, _, hr4, hnum4, hpend4, hpc4, hcore4, hctx4, htopk1_4, hcell4, hhist4, hni4⟩ :=
    doCut1_p0 s3 1 hnum3 hpend3 (by rw [hpc3, Function.update_self]) hcore3 hni3
  have htopk0_4 : s4.mem.cell ⟨.global 0, "topk_done_ptr", 0⟩ = .of .nat 1 := by
    erw [hcell4 _ (by decide) (by decide), hcell3, htopk0_2]
  -- 3. CTA (1, 0): Cut 2 (steps 8-9, polls rank 0 topk_done == 1)
  obtain ⟨cut2_10, hprep2_10, hnext2_10, hpure2_10, hcore2_10⟩ := cut2_prepare_10 (s4.mem.view (cta 1 0)) hcore4
  have hrd2_10 : (Segment.ofStmts (cta 1 0) cut2_10.evaluated.code).reads s4.mem = ∅ := by
    ext q; simp [Segment.ofStmts, stmtsFoot_of_pure _ hpure2_10]
  have hwr2_10 : (Segment.ofStmts (cta 1 0) cut2_10.evaluated.code).writes s4.mem = ∅ := by
    ext q; simp [Segment.ofStmts, stmtsFoot_of_pure _ hpure2_10]
  obtain ⟨hst5a, hcell5a, hnum5a, hctx5a, hregs5a⟩ :=
    segStep_of_cut hnum4 rfl rfl (by rw [hpc4, Function.update_self]) hprep2_10 (by rw [hrd2_10, hwr2_10]; simp)
  have hcur5a := next_cursor_emit hnum4 hprep2_10 hnext2_10 rfl
  let s5a : Config Cursor :=
    { s4 with
      mem := s4.mem.setView (cta 1 0) cut2_10.evaluated.state
      history := s4.history ++ [.segment (cta 1 0) ∅ ∅]
      pc := Function.update s4.pc (cta 1 0) (some (.waiting ((gPollTopk 0).head.emission (cta 1 0)) [] (k2_10.resume (gPollTopk 0)))) }
  have hst5a' : step sourceLaunch s4 (.agent (cta 1 0)) s5a := by simpa only [s5a, hrd2_10, hwr2_10, hcur5a] using hst5a
  have hni5a := trace_no_init_append_seg (a := cta 1 0) (rd := ∅) (wr := ∅) hni4
  have hf5b : Fire sourceLaunch s5a.toMachine ((gPollTopk 0).head.emission (cta 1 0)) s5a.mem s5a.pending (some (.of .nat 1)) :=
    Fire.wait (cta 1 0) (.word ⟨.global 0, "topk_done_ptr", 0⟩) .eq 1 (.atomic .sys .acquire) 1
      (count?_word_nat s5a _ 1 (by dsimp only [s5a]; rw [hcell5a _ (by simp [hwr2_10]), htopk0_4])) rfl
  have hst5b := fireOneStep (s := s5a) (r := 1) (p := 0) (g := gPollTopk 0) (k := k2_10)
    (by simp [s5a, Function.update_self]) rfl
    (by intro _ q _ hq; simp [gPollTopk, SiteEvent.emission, Event.accesses] at hq; rw [hq.2.1]; exact acc_symm _ _ _ _ (by decide))
    hni5a hpend4 rfl hf5b
  let s5 : Config Cursor :=
    { mem := s5a.mem
      history := s5a.history ++ [.issued (cta 1 0) ((gPollTopk 0).head.emission (cta 1 0))]
      pending := []
      pc := Function.update s5a.pc (cta 1 0) (some (.ready k2_10)) }
  have hr5 : Run sourceLaunch s4 [.agent (cta 1 0), .agent (cta 1 0)] s5 := Run.cons hst5a' (Run.cons hst5b (Run.nil _))
  have hni5 : ∀ ae ∈ s5.trace, ∀ t, ae.2 ≠ .initiate t :=
    trace_no_init_append_iss hni5a (fun _ h => by unfold gPollTopk SiteEvent.emission at h; cases h)
  -- 4. CTA (1, 0): Cut 3 (steps 10-11, polls rank 1 topk_done == 1)
  obtain ⟨cut3_10, hprep3_10, hnext3_10, hpure3_10⟩ := cut3_prepare_10 (s5.mem.view (cta 1 0)) (coreRegs_of_regs_eq hregs5a hcore2_10)
  have hrd3_10 : (Segment.ofStmts (cta 1 0) cut3_10.evaluated.code).reads s5.mem = ∅ := by
    ext q; simp [Segment.ofStmts, stmtsFoot_of_pure _ hpure3_10]
  have hwr3_10 : (Segment.ofStmts (cta 1 0) cut3_10.evaluated.code).writes s5.mem = ∅ := by
    ext q; simp [Segment.ofStmts, stmtsFoot_of_pure _ hpure3_10]
  obtain ⟨hst6a, hcell6a, hnum6a, hctx6a, _⟩ :=
    segStep_of_cut (s := s5) hnum5a rfl rfl (by simp [s5, Function.update_self]) hprep3_10 (by rw [hrd3_10, hwr3_10]; simp)
  have hcur6a := next_cursor_emit (s := s5.mem) hnum5a hprep3_10 hnext3_10 rfl
  let s6a : Config Cursor :=
    { s5 with
      mem := s5.mem.setView (cta 1 0) cut3_10.evaluated.state
      history := s5.history ++ [.segment (cta 1 0) ∅ ∅]
      pc := Function.update s5.pc (cta 1 0) (some (.waiting ((gPollTopk 1).head.emission (cta 1 0)) [] (k3_10.resume (gPollTopk 1)))) }
  have hst6a' : step sourceLaunch s5 (.agent (cta 1 0)) s6a := by simpa only [s6a, hrd3_10, hwr3_10, hcur6a] using hst6a
  have hni6a := trace_no_init_append_seg (a := cta 1 0) (rd := ∅) (wr := ∅) hni5
  have hf6b : Fire sourceLaunch s6a.toMachine ((gPollTopk 1).head.emission (cta 1 0)) s6a.mem s6a.pending (some (.of .nat 1)) :=
    Fire.wait (cta 1 0) (.word ⟨.global 1, "topk_done_ptr", 0⟩) .eq 1 (.atomic .sys .acquire) 1
      (count?_word_nat s6a _ 1 (by
        dsimp only [s6a, s5, s5a]
        erw [hcell6a _ (by simp [hwr3_10]), hcell5a _ (by simp [hwr2_10]), htopk1_4])) rfl
  have hst6b := fireOneStep (s := s6a) (r := 1) (p := 0) (g := gPollTopk 1) (k := k3_10)
    (by simp [s6a, Function.update_self]) rfl
    (by intro _ q _ hq; simp [gPollTopk, SiteEvent.emission, Event.accesses] at hq; rw [hq.2.1]; exact acc_symm _ _ _ _ (by decide))
    hni6a rfl rfl hf6b
  let s6 : Config Cursor :=
    { mem := s6a.mem
      history := s6a.history ++ [.issued (cta 1 0) ((gPollTopk 1).head.emission (cta 1 0))]
      pending := []
      pc := Function.update s6a.pc (cta 1 0) (some (.ready k3_10)) }
  have hr6 : Run sourceLaunch s5 [.agent (cta 1 0), .agent (cta 1 0)] s6 := Run.cons hst6a' (Run.cons hst6b (Run.nil _))
  have hni6 : ∀ ae ∈ s6.trace, ∀ t, ae.2 ≠ .initiate t :=
    trace_no_init_append_iss hni6a (fun _ h => by unfold gPollTopk SiteEvent.emission at h; cases h)
  -- 5. CTA (1, 0): Cut 4 (steps 12-13, bumps rendezvous 2 to 1)
  obtain ⟨cut4_10, hprep4_10, hnext4_10, hpure4_10⟩ := cut4_prepare_10 (s6.mem.view (cta 1 0))
  have hrd4_10 : (Segment.ofStmts (cta 1 0) cut4_10.evaluated.code).reads s6.mem = ∅ := by
    ext q; simp [Segment.ofStmts, stmtsFoot_of_pure _ hpure4_10]
  have hwr4_10 : (Segment.ofStmts (cta 1 0) cut4_10.evaluated.code).writes s6.mem = ∅ := by
    ext q; simp [Segment.ofStmts, stmtsFoot_of_pure _ hpure4_10]
  obtain ⟨hst7a, hcell7a, hnum7a, hctx7a, _⟩ :=
    segStep_of_cut (s := s6) hnum6a rfl rfl (by simp [s6, Function.update_self]) hprep4_10 (by rw [hrd4_10, hwr4_10]; simp)
  have hcur7a := next_cursor_emit (s := s6.mem) hnum6a hprep4_10 hnext4_10 rfl
  let s7a : Config Cursor :=
    { s6 with
      mem := s6.mem.setView (cta 1 0) cut4_10.evaluated.state
      history := s6.history ++ [.segment (cta 1 0) ∅ ∅]
      pc := Function.update s6.pc (cta 1 0) (some (.waiting ((gBumpGrid 1).head.emission (cta 1 0)) [] (k4_10.resume (gBumpGrid 1)))) }
  have hst7a' : step sourceLaunch s6 (.agent (cta 1 0)) s7a := by simpa only [s7a, hrd4_10, hwr4_10, hcur7a] using hst7a
  have hni7a := trace_no_init_append_seg (a := cta 1 0) (rd := ∅) (wr := ∅) hni6
  have hf7b : Fire sourceLaunch s7a.toMachine ((gBumpGrid 1).head.emission (cta 1 0)) s7a.mem s7a.pending none := by
    simpa [gBumpGrid, SiteEvent.emission, bumpMem] using
      Fire.bump (l := sourceLaunch) (s := s7a.toMachine) (cta 1 0)
        ⟨.rendezvous 2, .add, 1, .atomic .gpu .release⟩
        (Counter.value sourceLaunch.initialCount s7a.trace (.rendezvous 2)) (fun _ => rfl)
  have hst7b := fireOneStep (s := s7a) (r := 1) (p := 0) (g := gBumpGrid 1) (k := k4_10)
    (by simp [s7a, Function.update_self]) rfl
    (by intro _ _ _ hq; simp [gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hq)
    hni7a rfl rfl hf7b
  let s7 : Config Cursor :=
    { mem := s7a.mem
      history := s7a.history ++ [.issued (cta 1 0) ((gBumpGrid 1).head.emission (cta 1 0))]
      pending := []
      pc := Function.update s7a.pc (cta 1 0) (some (.ready k4_10)) }
  have hr7 : Run sourceLaunch s6 [.agent (cta 1 0), .agent (cta 1 0)] s7 := Run.cons hst7a' (Run.cons hst7b (Run.nil _))
  have hni7 : ∀ ae ∈ s7.trace, ∀ t, ae.2 ≠ .initiate t :=
    trace_no_init_append_iss hni7a (fun _ h => by unfold gBumpGrid SiteEvent.emission at h; cases h)
  -- 6. CTA (1, 1): Cut 0 (steps 14-15)
  have hpc7_11 : s7.pc (cta 1 1) = some (.ready arBody.start) := by
    simp only [s7, s7a, s6, s6a, s5, s5a, Function.update_of_ne (show cta 1 1 ≠ cta 1 0 by decide)]
    rw [hpc4, Function.update_of_ne (by decide), hpc3, Function.update_of_ne (by decide),
      hpc2, Function.update_of_ne (by decide), hpc1, Function.update_of_ne (by decide)]; rfl
  have hctx7_11 : s7.mem.context (cta 1 1) = initState.context (cta 1 1) := by
    change s7a.mem.context (cta 1 1) = _
    rw [hctx7a _ (by decide), hctx6a _ (by decide), hctx5a _ (by decide),
      hctx4 _ (by decide), hctx3 _ (by decide), hctx2 _ (by decide), hctx1 _ (by decide)]; rfl
  have hgemm7_1 : s7.mem.cell ⟨.global 1, "gemm_done_flag_ptr", 0⟩ = .of .nat 1 := by
    change s7a.mem.cell _ = _
    rw [hcell7a _ (by simp [hwr4_10]), hcell6a _ (by simp [hwr3_10]), hcell5a _ (by simp [hwr2_10]),
      hcell4 _ (by decide) (by decide), hcell3, hcell2 _ (by decide) (by decide), hcell1]
    simp [s0, Launch.initial, initState]
  obtain ⟨s8, _, _, hr8, hnum8, hpend8, hpc8, hcore8, hctx8, hcell8, hhist8, hni8⟩ :=
    doCut0 s7 1 1 hnum7a rfl hpc7_11 hctx7_11 hgemm7_1 hni7
  -- 7. CTA (1, 1): Cut 1 (steps 16-17, localStmts + bumps rendezvous 2 to 2)
  obtain ⟨cut1_11, hprep1_11, hnext1_11, hrd1_11_sub, hwr1_11_eq, hcore1_11⟩ :=
    cut1_prepare_p1 1 (s8.mem.view (cta 1 1)) hcore8
  have hwr1_11 : (Segment.ofStmts (cta 1 1) cut1_11.evaluated.code).writes s8.mem =
      {⟨.global 1, "symm_reduce_buffer", 1⟩} := by
    ext q; simp only [Segment.ofStmts, hwr1_11_eq, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨x, rfl, rfl⟩; exact viewName_address_local 1 1 "symm_reduce_buffer" 1 (by decide)
    · rintro rfl; exact ⟨("symm_reduce_buffer", 1), rfl, viewName_address_local 1 1 "symm_reduce_buffer" 1 (by decide)⟩
  have hacc1_11 : ∀ q ∈ (Segment.ofStmts (cta 1 1) cut1_11.evaluated.code).reads s8.mem ∪
      (Segment.ofStmts (cta 1 1) cut1_11.evaluated.code).writes s8.mem,
      AccessibleAt isSymm (cta 1 1) q ∧ ¬ InFlight s8.trace q := by
    intro q hq
    refine ⟨?_, no_inFlight_of_no_init hni8 q⟩
    rw [hwr1_11] at hq
    rcases hq with ⟨x, hx, rfl⟩ | rfl
    · have hx' := hrd1_11_sub hx; simp only [Set.mem_singleton_iff] at hx'; subst hx'
      rw [viewName_address_local 1 1 "grouped_gemm_out_ptr" 1 (by decide)]
      exact acc_local 1 1 "grouped_gemm_out_ptr" 1
    · exact acc_local 1 1 "symm_reduce_buffer" 1
  obtain ⟨hst9a, hcell9a, hnum9a, hctx9a, hregs9a⟩ :=
    segStep_of_cut hnum8 rfl rfl (by rw [hpc8, Function.update_self]) hprep1_11 hacc1_11
  have hcur9a := next_cursor_emit hnum8 hprep1_11 hnext1_11 rfl
  let rd11 := (Segment.ofStmts (cta 1 1) cut1_11.evaluated.code).reads s8.mem
  let s9a : Config Cursor :=
    { s8 with
      mem := s8.mem.setView (cta 1 1) cut1_11.evaluated.state
      history := s8.history ++ [.segment (cta 1 1) rd11 {⟨.global 1, "symm_reduce_buffer", 1⟩}]
      pc := Function.update s8.pc (cta 1 1) (some (.waiting ((gBumpGrid 1).head.emission (cta 1 1)) [] ((k1_p1 1).resume (gBumpGrid 1)))) }
  have hst9a' : step sourceLaunch s8 (.agent (cta 1 1)) s9a := by simpa only [s9a, rd11, hwr1_11, hcur9a] using hst9a
  have hni9a := trace_no_init_append_seg (a := cta 1 1) (rd := rd11) (wr := {⟨.global 1, "symm_reduce_buffer", 1⟩}) hni8
  have hf9b : Fire sourceLaunch s9a.toMachine ((gBumpGrid 1).head.emission (cta 1 1)) s9a.mem s9a.pending none := by
    simpa [gBumpGrid, SiteEvent.emission, bumpMem] using
      Fire.bump (l := sourceLaunch) (s := s9a.toMachine) (cta 1 1)
        ⟨.rendezvous 2, .add, 1, .atomic .gpu .release⟩
        (Counter.value sourceLaunch.initialCount s9a.trace (.rendezvous 2)) (fun _ => rfl)
  have hst9b := fireOneStep (s := s9a) (r := 1) (p := 1) (g := gBumpGrid 1) (k := k1_p1 1)
    (by simp [s9a, Function.update_self]) rfl
    (by intro _ _ _ hq; simp [gBumpGrid, SiteEvent.emission, Event.accesses, Bump.accesses] at hq)
    hni9a hpend8 rfl hf9b
  let s9 : Config Cursor :=
    { mem := s9a.mem
      history := s9a.history ++ [.issued (cta 1 1) ((gBumpGrid 1).head.emission (cta 1 1))]
      pending := []
      pc := Function.update s9a.pc (cta 1 1) (some (.ready (k1_p1 1))) }
  have hr9 : Run sourceLaunch s8 [.agent (cta 1 1), .agent (cta 1 1)] s9 := Run.cons hst9a' (Run.cons hst9b (Run.nil _))
  have hni9 : ∀ ae ∈ s9.trace, ∀ t, ae.2 ≠ .initiate t :=
    trace_no_init_append_iss hni9a (fun _ h => by unfold gBumpGrid SiteEvent.emission at h; cases h)
  -- 8. CTA (1, 1): Cut 2 (steps 18-19, passes `wait(rendezvous 2 >= 2)`)
  have hprep2_11 := cut2_prepare_11 (s9.mem.view (cta 1 1))
  have hrd2_11 : (Segment.ofStmts (cta 1 1) []).reads s9.mem = ∅ := by ext q; simp [Segment.ofStmts, stmtsFoot]
  have hwr2_11 : (Segment.ofStmts (cta 1 1) []).writes s9.mem = ∅ := by ext q; simp [Segment.ofStmts, stmtsFoot]
  obtain ⟨hst10a, hcell10a, hnum10a, hctx10a, hregs10a⟩ :=
    segStep_of_cut (s := s9) hnum9a rfl rfl (by simp [s9, Function.update_self]) hprep2_11 (by rw [hrd2_11, hwr2_11]; simp)
  have hcur10a := next_cursor_emit (s := s9.mem) hnum9a hprep2_11 rfl rfl
  let s10a : Config Cursor :=
    { s9 with
      mem := s9.mem.setView (cta 1 1) (s9.mem.view (cta 1 1))
      history := s9.history ++ [.segment (cta 1 1) ∅ ∅]
      pc := Function.update s9.pc (cta 1 1) (some (.waiting ((gWaitGrid 1).head.emission (cta 1 1)) [] (k2_11.resume (gWaitGrid 1)))) }
  have hst10a' : step sourceLaunch s9 (.agent (cta 1 1)) s10a := by simpa only [s10a, hrd2_11, hwr2_11, hcur10a] using hst10a
  have hni10a := trace_no_init_append_seg (a := cta 1 1) (rd := ∅) (wr := ∅) hni9
  have hcnt10a : Counter.value sourceLaunch.initialCount s10a.trace (.rendezvous 2) = 2 := by
    simp only [s10a, s9, s9a, hhist8, s7, s7a, s6, s6a, s5, s5a, hhist4, hhist3, hhist2, hhist1,
      s0, Launch.initial, Machine.trace, List.nil_append, List.append_assoc, List.filterMap_append,
      List.filterMap_cons, List.filterMap_nil, Occurrence.event?]
    rfl
  have hf10b : Fire sourceLaunch s10a.toMachine ((gWaitGrid 1).head.emission (cta 1 1)) s10a.mem s10a.pending none := by
    simpa [gWaitGrid, SiteEvent.emission] using
      Fire.wait (l := sourceLaunch) (s := s10a.toMachine) (cta 1 1) (.rendezvous 2) .ge 2
        (.atomic .gpu .acquire) 2 (by simp [Machine.count?, hcnt10a]) (Nat.le_refl 2)
  have hst10b := fireOneStep (s := s10a) (r := 1) (p := 1) (g := gWaitGrid 1) (k := k2_11)
    (by simp [s10a, Function.update_self]) rfl
    (by intro _ _ _ hq; simp [gWaitGrid, SiteEvent.emission, Event.accesses] at hq)
    hni10a rfl rfl hf10b
  let s10 : Config Cursor :=
    { mem := s10a.mem
      history := s10a.history ++ [.issued (cta 1 1) ((gWaitGrid 1).head.emission (cta 1 1))]
      pending := []
      pc := Function.update s10a.pc (cta 1 1) (some (.ready k2_11)) }
  have hr10 : Run sourceLaunch s9 [.agent (cta 1 1), .agent (cta 1 1)] s10 := Run.cons hst10a' (Run.cons hst10b (Run.nil _))
  have hni10 : ∀ ae ∈ s10.trace, ∀ t, ae.2 ≠ .initiate t :=
    trace_no_init_append_iss hni10a (fun _ h => by unfold gWaitGrid SiteEvent.emission at h; cases h)
  -- 9. CTA (1, 1): Cut 3 (step 20, allreduce loop reads `raceCell = ⟨.global 0, "symm_reduce_buffer", 1⟩`!)
  have hcore10 : CoreRegs 1 (s10.mem.view (cta 1 1)) :=
    coreRegs_of_regs_eq (by change (s10a.mem.view (cta 1 1)).regs = _; rw [hregs10a]; exact hregs9a) hcore1_11
  obtain ⟨cut3_11, hprep3_11, hnext3_11, hrd3_11_eq, hwr3_11_eq⟩ :=
    cut3_prepare_11 (s10.mem.view (cta 1 1)) hcore10
  have hrd3_11 : (Segment.ofStmts (cta 1 1) cut3_11.evaluated.code).reads s10.mem =
      {raceCell, ⟨.global 1, "symm_reduce_buffer", 1⟩} := by
    ext q; simp only [Segment.ofStmts, hrd3_11_eq, Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
    have haddr0 : ViewName.address (cta 1 1) (ViewName.ofSpace (cta 1 1) (.global 0) "symm_reduce_buffer") 1 = raceCell :=
      ViewName.address_name (cta 1 1) raceCell (by decide)
    have haddr1 : ViewName.address (cta 1 1) "symm_reduce_buffer" 1 = ⟨.global 1, "symm_reduce_buffer", 1⟩ :=
      viewName_address_local 1 1 "symm_reduce_buffer" 1 (by decide)
    constructor
    · rintro ⟨x, rfl | rfl, rfl⟩
      · exact Or.inl haddr0
      · exact Or.inr haddr1
    · rintro (rfl | rfl)
      · exact ⟨_, Or.inl rfl, haddr0⟩
      · exact ⟨_, Or.inr rfl, haddr1⟩
  have hwr3_11 : (Segment.ofStmts (cta 1 1) cut3_11.evaluated.code).writes s10.mem =
      {⟨.global 1, "symm_output_buffer", 1⟩} := by
    ext q; simp only [Segment.ofStmts, hwr3_11_eq, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨x, rfl, rfl⟩; exact viewName_address_local 1 1 "symm_output_buffer" 1 (by decide)
    · rintro rfl; exact ⟨("symm_output_buffer", 1), rfl, viewName_address_local 1 1 "symm_output_buffer" 1 (by decide)⟩
  have hacc3_11 : ∀ q ∈ (Segment.ofStmts (cta 1 1) cut3_11.evaluated.code).reads s10.mem ∪
      (Segment.ofStmts (cta 1 1) cut3_11.evaluated.code).writes s10.mem,
      AccessibleAt isSymm (cta 1 1) q ∧ ¬ InFlight s10.trace q := by
    intro q hq
    refine ⟨?_, no_inFlight_of_no_init hni10 q⟩
    rw [hrd3_11, hwr3_11] at hq
    rcases hq with (rfl | rfl) | rfl
    · exact acc_symm _ 0 "symm_reduce_buffer" 1 (by decide)
    · exact acc_symm _ 1 "symm_reduce_buffer" 1 (by decide)
    · exact acc_symm _ 1 "symm_output_buffer" 1 (by decide)
  obtain ⟨hst11, hcell11, hnum11, hctx11, _⟩ :=
    segStep_of_cut (s := s10) hnum10a rfl rfl (by simp [s10, Function.update_self]) hprep3_11 hacc3_11
  have hcur11 := next_cursor_finish (s := s10.mem) hnum10a hprep3_11 hnext3_11
  let s11 : Config Cursor :=
    { s10 with
      mem := s10.mem.setView (cta 1 1) cut3_11.evaluated.state
      history := s10.history ++ [.segment (cta 1 1) {raceCell, ⟨.global 1, "symm_reduce_buffer", 1⟩} {⟨.global 1, "symm_output_buffer", 1⟩}]
      pc := Function.update s10.pc (cta 1 1) none }
  have hst11' : step sourceLaunch s10 (.agent (cta 1 1)) s11 := by simpa only [s11, hrd3_11, hwr3_11, hcur11] using hst11
  have hr11 : Run sourceLaunch s10 [.agent (cta 1 1)] s11 := Run.cons hst11' (Run.nil _)
  have hni11 := trace_no_init_append_seg (a := cta 1 1)
    (rd := {raceCell, ⟨.global 1, "symm_reduce_buffer", 1⟩}) (wr := {⟨.global 1, "symm_output_buffer", 1⟩}) hni10
  -- 10. CTA (0, 1): Cut 0 (steps 21-22) + Cut 1 (step 23, writes `raceCell`!)
  have hpc11_01 : s11.pc (cta 0 1) = some (.ready arBody.start) := by
    simp only [s11, s10, s10a, s9, s9a, Function.update_of_ne (show cta 0 1 ≠ cta 1 1 by decide)]
    rw [hpc8, Function.update_of_ne (by decide)]
    simp only [s7, s7a, s6, s6a, s5, s5a, Function.update_of_ne (show cta 0 1 ≠ cta 1 0 by decide)]
    rw [hpc4, Function.update_of_ne (by decide), hpc3, Function.update_of_ne (by decide),
      hpc2, Function.update_of_ne (by decide), hpc1, Function.update_of_ne (by decide)]; rfl
  have hctx11_01 : s11.mem.context (cta 0 1) = initState.context (cta 0 1) := by
    rw [hctx11 _ (by decide)]
    change s10a.mem.context (cta 0 1) = _
    rw [hctx10a _ (by decide), hctx9a _ (by decide), hctx8 _ (by decide)]
    change s7a.mem.context (cta 0 1) = _
    rw [hctx7a _ (by decide), hctx6a _ (by decide), hctx5a _ (by decide),
      hctx4 _ (by decide), hctx3 _ (by decide), hctx2 _ (by decide), hctx1 _ (by decide)]; rfl
  have hgemm11_0 : s11.mem.cell ⟨.global 0, "gemm_done_flag_ptr", 0⟩ = .of .nat 1 := by
    rw [hcell11 _ (by simp [hwr3_11])]
    change s10a.mem.cell _ = _
    rw [hcell10a _ (by simp [hwr2_11]), hcell9a _ (by simp [hwr1_11]), hcell8]
    change s7a.mem.cell _ = _
    rw [hcell7a _ (by simp [hwr4_10]), hcell6a _ (by simp [hwr3_10]), hcell5a _ (by simp [hwr2_10]),
      hcell4 _ (by decide) (by decide), hcell3, hcell2 _ (by decide) (by decide), hcell1]
    simp [s0, Launch.initial, initState]
  obtain ⟨s12, _, _, hr12, hnum12, hpend12, hpc12, hcore12, _, _, hhist12, hni12⟩ :=
    doCut0 s11 0 1 hnum11 rfl hpc11_01 hctx11_01 hgemm11_0 hni11
  obtain ⟨cut1_01, hprep1_01, hnext1_01, hrd1_01_sub, hwr1_01_eq, _⟩ :=
    cut1_prepare_p1 0 (s12.mem.view (cta 0 1)) hcore12
  have hwr1_01 : (Segment.ofStmts (cta 0 1) cut1_01.evaluated.code).writes s12.mem = {raceCell} := by
    ext q; simp only [Segment.ofStmts, hwr1_01_eq, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨x, rfl, rfl⟩; exact viewName_address_local 0 1 "symm_reduce_buffer" 1 (by decide)
    · rintro rfl; exact ⟨("symm_reduce_buffer", 1), rfl, viewName_address_local 0 1 "symm_reduce_buffer" 1 (by decide)⟩
  have hacc1_01 : ∀ q ∈ (Segment.ofStmts (cta 0 1) cut1_01.evaluated.code).reads s12.mem ∪
      (Segment.ofStmts (cta 0 1) cut1_01.evaluated.code).writes s12.mem,
      AccessibleAt isSymm (cta 0 1) q ∧ ¬ InFlight s12.trace q := by
    intro q hq
    refine ⟨?_, no_inFlight_of_no_init hni12 q⟩
    rw [hwr1_01] at hq
    rcases hq with ⟨x, hx, rfl⟩ | rfl
    · have hx' := hrd1_01_sub hx; simp only [Set.mem_singleton_iff] at hx'; subst hx'
      rw [viewName_address_local 0 1 "grouped_gemm_out_ptr" 1 (by decide)]
      exact acc_local 0 1 "grouped_gemm_out_ptr" 1
    · exact acc_local 0 1 "symm_reduce_buffer" 1
  obtain ⟨hst13, _, _, _, _⟩ :=
    segStep_of_cut hnum12 rfl rfl (by rw [hpc12, Function.update_self]) hprep1_01 hacc1_01
  let rd01 := (Segment.ofStmts (cta 0 1) cut1_01.evaluated.code).reads s12.mem
  let sFinal : Config Cursor :=
    { s12 with
      mem := s12.mem.setView (cta 0 1) cut1_01.evaluated.state
      history := s12.history ++ [.segment (cta 0 1) rd01 {raceCell}]
      pc := Function.update s12.pc (cta 0 1) (((sourceLaunch.program (cta 0 1)).next k0 s12.mem).cursor) }
  have hst13' : step sourceLaunch s12 (.agent (cta 0 1)) sFinal := by
    simpa only [sFinal, rd01, hwr1_01] using hst13
  have hr13 : Run sourceLaunch s12 [.agent (cta 0 1)] sFinal := Run.cons hst13' (Run.nil _)
  -- Concatenate all 24 steps
  have run_append : ∀ {a b c : Config Cursor} {l1 l2 : Schedule},
      Run sourceLaunch a l1 b → Run sourceLaunch b l2 c → Run sourceLaunch a (l1 ++ l2) c := by
    intro a b c l1 l2 h1 h2
    induction h1 with
    | nil => exact h2
    | cons st _ ih => exact Run.cons st (ih h2)
  have hfull : Run sourceLaunch s0 _ sFinal :=
    run_append hr1 (run_append hr2 (run_append hr3 (run_append hr4
    (run_append hr5 (run_append hr6 (run_append hr7 (run_append hr8
    (run_append hr9 (run_append hr10 (run_append hr11 (run_append hr12 hr13)))))))))))
  -- Compute exact shape of `sFinal.history` (length 24: `hpre` of length 21, followed by 3 occurrences of `cta 0 1`)
  let hpre : History := s11.history
  have hpre_len : hpre.length = 21 := by
    simp [hpre, s11, s10, s10a, s9, s9a, hhist8, s7, s7a, s6, s6a, s5, s5a, hhist4, hhist3,
      hhist2, hhist1, s0, Launch.initial]
  have hfin_hist : sFinal.history =
      hpre ++ [.segment (cta 0 1) ∅ ∅,
               .issued (cta 0 1) ((gWaitGemm 0).head.emission (cta 0 1)),
               .segment (cta 0 1) rd01 {raceCell}] := by
    simp [sFinal, hhist12, hpre, List.append_assoc]
  have h20 : sFinal.history[20]? =
      some (.segment (cta 1 1) {raceCell, ⟨.global 1, "symm_reduce_buffer", 1⟩} {⟨.global 1, "symm_output_buffer", 1⟩}) := by
    rw [hfin_hist, List.getElem?_append_left (by omega)]
    simp [hpre, s11, s10, s10a, s9, s9a, hhist8, s7, s7a, s6, s6a, s5, s5a, hhist4, hhist3,
      hhist2, hhist1, s0, Launch.initial]
  have h23 : sFinal.history[23]? = some (.segment (cta 0 1) rd01 {raceCell}) := by
    rw [hfin_hist, List.getElem?_append_right (by omega)]
    simp [hpre_len]
  -- Prove NO `DirectHB` edge crosses from `< 21` into `≥ 21`!
  have hpre_props : ∀ o ∈ hpre,
      o.program? ≠ some (cta 0 1) ∧
      (∀ ae ∈ o.event?, ae.2.releaseOf?.map Prod.fst ≠ some (.word ⟨.global 0, "gemm_done_flag_ptr", 0⟩)) ∧
      (∀ ae ∈ o.event?, ae.2.bump?.map Bump.counter ≠ some (.word ⟨.global 0, "gemm_done_flag_ptr", 0⟩)) ∧
      o.program?.isSome := by
    intro o ho
    simp only [hpre, s11, s10, s10a, s9, s9a, hhist8, s7, s7a, s6, s6a, s5, s5a, hhist4, hhist3,
      hhist2, hhist1, s0, Launch.initial, List.nil_append, List.append_assoc, List.mem_append,
      List.mem_cons, List.not_mem_nil, or_false, or_assoc] at ho
    rcases ho with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      refine ⟨by simp [Occurrence.program?]; decide, fun ae hae => ?_, fun ae hae => ?_,
        by simp [Occurrence.program?]⟩ <;>
      simp [Occurrence.event?, gWaitGemm, gStoreTopk, gPollTopk, gBumpGrid, gWaitGrid,
        SiteEvent.emission] at hae <;>
      subst hae <;> decide
  have hno_cross : ∀ a b, DirectHB sourceLaunch sFinal.history raceCell a b → 21 ≤ b → 21 ≤ a := by
    intro a b hdir hb
    obtain ⟨x, y, hx, hy, hab, hkind⟩ := hdir
    by_contra ha_lt
    push Not at ha_lt
    have hx_pre : x ∈ hpre := by
      rw [hfin_hist, List.getElem?_append_left (by omega)] at hx
      exact List.mem_of_getElem? hx
    have ⟨hx_prog, hx_rel, hx_bump, hx_some⟩ := hpre_props x hx_pre
    have hy_tail : y = .segment (cta 0 1) ∅ ∅ ∨
        y = .issued (cta 0 1) ((gWaitGemm 0).head.emission (cta 0 1)) ∨
        y = .segment (cta 0 1) rd01 {raceCell} := by
      rw [hfin_hist, List.getElem?_append_right (by omega)] at hy
      have hidx : b - hpre.length = 0 ∨ b - hpre.length = 1 ∨ b - hpre.length = 2 := by
        have hlt := (List.getElem?_eq_some_iff.mp hy).1; simp at hlt; omega
      rcases hidx with h0 | h1 | h2
      · rw [h0] at hy; simp at hy; exact Or.inl hy.symm
      · rw [h1] at hy; simp at hy; exact Or.inr (Or.inl hy.symm)
      · rw [h2] at hy; simp at hy; exact Or.inr (Or.inr hy.symm)
    rcases hkind with ⟨ag, hpx, hpy⟩ | hround | ⟨ag, t, _, hyd⟩ | ⟨ex, ey, c, m, hex, hey, hrel, _, hsync⟩ | hcnt | hm6 | hquiet
    · rcases hy_tail with rfl | rfl | rfl <;>
        (simp [Occurrence.program?] at hpy; subst hpy; exact hx_prog hpx)
    · obtain ⟨c, _, _, _, _, _, _, hbar, _, _, _, _, _, _, _, _, hwait, _⟩ := hround
      rw [hy] at hwait
      rcases hy_tail with rfl | rfl | rfl <;>
        simp [Occurrence.event?, gWaitGemm, SiteEvent.emission] at hwait
    · rcases hy_tail with rfl | rfl | rfl <;> cases hyd
    · rcases hy_tail with rfl | rfl | rfl <;>
        simp [Occurrence.event?, gWaitGemm, SiteEvent.emission] at hey
      subst hey
      obtain ⟨c', m1, m2, hrel', hacq', _⟩ := hsync
      simp [Event.acquireOf?] at hacq'
      rcases hacq' with ⟨rfl, _⟩
      rw [hrel] at hrel'; injection hrel' with hcm; injection hcm with hc _
      subst hc
      exact hx_rel ex hex (by simp [hrel])
    · obtain ⟨_, _, _, c, _, _, _, _, _, _, hsrc, hbump, hwait, _⟩ := hcnt
      rw [hx] at hsrc; rw [hy] at hwait
      rcases hy_tail with rfl | rfl | rfl <;>
        simp [Occurrence.event?, gWaitGemm, SiteEvent.emission] at hwait
      obtain ⟨rfl, rfl, _, _, _⟩ := hwait
      obtain ⟨ae, hae, hEq⟩ := Option.bind_eq_some_iff.mp hsrc
      injection hae with hae'
      rw [← hae'] at hEq
      exact hx_bump _ hEq (by simp [hbump])
    -- M6 (#1091): both new edges start at a delivery, and every occurrence before 21 is a program occurrence.
    · obtain ⟨_, _, _, hd⟩ := hm6.delivered
      rw [hx] at hd; cases hd; simp [Occurrence.program?] at hx_some
    · obtain ⟨_, _, _, hd⟩ := hquiet.delivered
      rw [hx] at hd; cases hd; simp [Occurrence.program?] at hx_some
  have hno_hb : ¬ HB sourceLaunch sFinal.history raceCell 20 23 := by
    have hmono : ∀ a b, HB sourceLaunch sFinal.history raceCell a b → 21 ≤ b → 21 ≤ a := by
      intro a b h
      induction h with
      | single e => exact hno_cross _ _ e
      | tail _ e ih => intro hb; exact ih (hno_cross _ _ e hb)
    intro hhb
    have := hmono 20 23 hhb (by omega)
    omega
  refine ⟨_, sFinal, hfull, 20, 23, _, _, raceCell, .load, .store, .plain, .plain,
    by omega, h20, h23, ?_, ?_, Or.inr rfl, ?_, hno_hb⟩
  · simp [Occurrence.access]
  · simp [Occurrence.access]
  · simp [Mode.AtomicFor]

/-- The compiled `reduce_topk_allreduce_kernel` body (`D5:563-642`) is not DRF
under `sourceLaunch` from `initState`. -/
theorem source_not_drf : ¬ DRF sourceLaunch initState := by
  intro hdrf
  obtain ⟨sched, final, hrun, hrace⟩ := source_missing_grid_barrier_race
  exact hdrf sched final hrun hrace

#axiomsClean source_missing_grid_barrier_race
#axiomsClean source_not_drf
#print_trust_assumptions source_missing_grid_barrier_race
#print_trust_assumptions source_not_drf

end VeriTile.Bench.MoeReduceAR.SourceRace
