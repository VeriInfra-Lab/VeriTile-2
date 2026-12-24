import bench.equiv.examples.StructuralAttnReads
import bench.equiv.examples.StructuralAttn4

/-! # Read footprint and index map for the `flash_attn` row (#2693, batch 3)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque: no theorem here says anything about the value that a
program stores. The final floating-point value waits for upstream.

For the row `flash_attn`, on the quoted original kernel (`faK` of
`StructuralAttn4`, the lowered `bodyKernel`) and for every program
`idx = (m, bh, _)` of the launch grid, this module proves:
1. trace safety (`flash_attn_traceIn`): every load and store of every run of
   program `idx` touches only cells of `faCells idx`, which is the read
   footprint `faReads … m bh` together with the write footprint
   `faFoot … m bh` of `StructuralAttn4`;
2. the index map (`flash_attn_indexMap`): two start states that agree on
   `faCells idx` (and on registers, program ids, grid sizes and the undefined
   channel) make program `idx` either fail in both or end in states that again
   agree on `faCells idx`.

The kernel reads only through block pointers, and the footprint is the
in-bounds part of each one, at batch `bh / HEAD` and head `bh % HEAD`:
* `Q`: rows `m * BLOCK_M + i < SEQLEN` (the `boundary_check=(0,)`) of query
  block `m`, lanes `c < DIM`;
* `K`: lanes `d < DIM` of every key column `n < SEQLEN` (the
  `boundary_check=(1,)` on the advanced column offset);
* `V`: every row `n < SEQLEN` (the `boundary_check=(0,)` on the advanced row
  offset), lanes `c < DIM`.
The `K` and `V` footprints are the whole `(batch, head)` slab, for every
`BLOCK_N` and both values of `IS_CAUSAL`: the loop invariant keeps the base,
shape and strides of both block pointers and leaves the advanced offset free.
With `IS_CAUSAL` the loop stops at `min((m + 1) * BLOCK_M, SEQLEN)`, so the
footprint over-approximates the causal reads. The index map keeps the
program's own output cells among the cells it depends on, as in DL-100 and
DL-101.

The proofs use `exec_agreeIn` of `ReadLocality`.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttnReads3

open VeriTile.Triton
open VeriTile.Bench.Equiv.Examples.StructuralAttn2
open VeriTile.Bench.Equiv.Examples.StructuralAttn4
open VeriTile.Bench.Equiv.Examples.StructuralAttnReads

/-! ### Generic helpers -/

/-- A `forRange` loop is trace-safe from every state satisfying an invariant
that the body preserves, when the body is trace-safe from every such state at
every counter value. -/
theorem forRangeTraceIn_inv {W : RegionName → Nat → Prop} {idx : RegName}
    {body : List Stmt} {stop step : Nat} (Inv : BlockState → Prop)
    (hsafe : ∀ (cur : Nat) u, Inv u →
      Stmt.TraceInList W body (u.setReg idx .nat [] (Tile.scalar cur)))
    (hpres : ∀ (cur : Nat) u u', Inv u →
      stepStmts body (u.setReg idx .nat [] (Tile.scalar cur)) = some u' → Inv u') :
    ∀ (cur : Nat) u, Inv u → Stmt.forRangeTraceIn W idx cur stop step body u := by
  intro cur u hu
  rw [Stmt.forRangeTraceIn]
  by_cases hz : step = 0
  · rw [if_pos hz]; trivial
  · rw [if_neg hz]
    by_cases hlt : cur < stop
    · rw [if_pos hlt]
      refine ⟨hsafe cur u hu, ?_⟩
      cases hb : stepStmts body (u.setReg idx .nat [] (Tile.scalar cur)) with
      | none => trivial
      | some u' => exact forRangeTraceIn_inv Inv hsafe hpres (cur + step) u' (hpres cur u u' hu hb)
    · rw [if_neg hlt]; trivial
termination_by cur => stop - cur
decreasing_by omega

/-- `boundary_check=(0,)` on a 2D block pointer checks the row only. -/
theorem inBounds_2d_axis0 (region : RegionName)
    (base rows cols BT BS strideT strideS a b i j : Nat) :
    BlockPtr.inBounds
      { region := region, baseOffset := base, parentShape := [rows, cols],
        blockShape := [BT, BS], strides := [strideT, strideS], offsets := [a, b] }
      [i, j] [0] = decide (a + i < rows) := by
  simp [BlockPtr.inBounds]
  rfl

/-- `boundary_check=(1,)` on a 2D block pointer checks the column only. -/
theorem inBounds_2d_axis1 (region : RegionName)
    (base rows cols BT BS strideT strideS a b i j : Nat) :
    BlockPtr.inBounds
      { region := region, baseOffset := base, parentShape := [rows, cols],
        blockShape := [BT, BS], strides := [strideT, strideS], offsets := [a, b] }
      [i, j] [1] = decide (b + j < cols) := by
  simp [BlockPtr.inBounds]
  rfl

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.bind bind

/-! ## Row `flash_attn` -/

section FlashAttn

open VeriTile.Bench.Repairs.FlashAttn.ActualSource

/-- Read footprint of program `(m, bh)`: the in-bounds cells of the `Q`, `K`
and `V` block pointers at batch `bh / HEAD` and head `bh % HEAD` (see the
module docstring). -/
def faReads (Q K V : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd HEAD SEQLEN BM DIM m bh : Nat) : RegionName → Nat → Prop := fun r o =>
  (r = Q ∧ ∃ i c, i < BM ∧ c < DIM ∧ m * BM + i < SEQLEN ∧
    o = bh / HEAD * sqb + bh % HEAD * sqh + (m * BM + i) * sqs + c * sqd) ∨
  (r = K ∧ ∃ d n, d < DIM ∧ n < SEQLEN ∧
    o = bh / HEAD * skb + bh % HEAD * skh + d * skd + n * sks) ∨
  (r = V ∧ ∃ n c, n < SEQLEN ∧ c < DIM ∧
    o = bh / HEAD * svb + bh % HEAD * svh + n * svs + c * svd)

/-- Cells of program `idx`: its read footprint and its write footprint. -/
def faCells (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod HEAD SEQLEN BM DIM : Nat)
    {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) :
    RegionName → Nat → Prop := fun r o =>
  faReads Q K V sqb sqh sqs sqd skb skh sks skd svb svh svs svd HEAD SEQLEN BM DIM
      (idx.toPids 0) (idx.toPids 1) r o ∨
    faFoot L O sob soh sos sod HEAD SEQLEN BM DIM (idx.toPids 0) (idx.toPids 1) (r, o)

/-- The `K` block pointer after `c` columns of advance. -/
def bpK (K : RegionName) (skb skh skd sks HEAD SEQLEN DIM BN bh c : Nat) : BlockPtr :=
  { region := K, baseOffset := bh / HEAD * skb + bh % HEAD * skh, parentShape := [DIM, SEQLEN],
    blockShape := [DIM, BN], strides := [skd, sks], offsets := [0, c] }

/-- The `V` block pointer after `r` rows of advance. -/
def bpV (V : RegionName) (svb svh svs svd HEAD SEQLEN DIM BN bh r : Nat) : BlockPtr :=
  { region := V, baseOffset := bh / HEAD * svb + bh % HEAD * svh, parentShape := [SEQLEN, DIM],
    blockShape := [BN, DIM], strides := [svs, svd], offsets := [r, 0] }

/-- The loop body of the kernel. -/
noncomputable def faLoop (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) : List Stmt :=
  match ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD
      SEQLEN BM DIM BN IC).body.drop 21).head? with
  | some (.forRangeDyn _ _ _ _ b) => b
  | _ => []

theorem fa_loop_eq (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) :
    ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
      BM DIM BN IC).body.drop 21).take 1 =
    [.forRangeDyn "start_n" (Op.ref .nat [] "lo") (Op.ref .nat [] "hi") (Op.constNat BN)
      (faLoop Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
        BM DIM BN IC)] := rfl

theorem fa_loop_split (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) :
    faLoop Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
        BM DIM BN IC =
      ([.assign .real [DIM, BN] "k"
          (Op.load .real (.blockPtr (Op.ref .blockPtr [DIM, BN] "K_block_ptr") [1]) .none),
        .assign .real [BN, DIM] "v"
          (Op.load .real (.blockPtr (Op.ref .blockPtr [BN, DIM] "V_block_ptr") [0]) .none)] ++
       ((faLoop Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD
          SEQLEN BM DIM BN IC).drop 2).take 12) ++
      [.assign .blockPtr [DIM, BN] "K_block_ptr"
          ((Op.ref .blockPtr [DIM, BN] "K_block_ptr").advanceBlockPtr [0, (BN : Int)])] ++
      [.assign .blockPtr [BN, DIM] "V_block_ptr"
          ((Op.ref .blockPtr [BN, DIM] "V_block_ptr").advanceBlockPtr [(BN : Int), 0])] := rfl

theorem fa_loop_keeps (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) :
    keepsStmts ["K_block_ptr", "V_block_ptr"]
      ([.assign .real [DIM, BN] "k"
          (Op.load .real (.blockPtr (Op.ref .blockPtr [DIM, BN] "K_block_ptr") [1]) .none),
        .assign .real [BN, DIM] "v"
          (Op.load .real (.blockPtr (Op.ref .blockPtr [BN, DIM] "V_block_ptr") [0]) .none)] ++
       ((faLoop Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD
          SEQLEN BM DIM BN IC).drop 2).take 12) = Bool.true := rfl

/-- The loop invariant: both block pointers keep their base, shape and
strides; only the advanced offset changes. -/
def faInv (K V : RegionName) (skb skh skd sks svb svh svs svd HEAD SEQLEN DIM BN bh : Nat) (u : BlockState) : Prop :=
  (∃ c, u.regs .blockPtr [DIM, BN] "K_block_ptr" =
    some ⟨fun _ => bpK K skb skh skd sks HEAD SEQLEN DIM BN bh c⟩) ∧
  (∃ r, u.regs .blockPtr [BN, DIM] "V_block_ptr" =
    some ⟨fun _ => bpV V svb svh svs svd HEAD SEQLEN DIM BN bh r⟩)

theorem fa_inv_pres (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) {bh : Nat} (cur : Nat) (u u' : BlockState)
    (hu : faInv K V skb skh skd sks svb svh svs svd HEAD SEQLEN DIM BN bh u)
    (h : stepStmts (faLoop Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod
      BS HEAD SEQLEN BM DIM BN IC) (u.setReg "start_n" .nat [] (Tile.scalar cur)) = some u') :
    faInv K V skb skh skd sks svb svh svs svd HEAD SEQLEN DIM BN bh u' := by
  rw [fa_loop_split] at h
  obtain ⟨w, hw, hrest⟩ := stepStmts.append_some_iff.mp h
  obtain ⟨w1, hw1, hrest2⟩ := stepStmts.append_some_iff.mp hw
  have hk := keeps_stmts _ _ _ _ (fa_loop_keeps Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh
    svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC) hw1
  obtain ⟨⟨c, hc⟩, ⟨r, hr⟩⟩ := hu
  have hK := (hk.2.2.2.2 "K_block_ptr" (by simp) .blockPtr [DIM, BN]).trans
    ((BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)).trans hc)
  have hV := (hk.2.2.2.2 "V_block_ptr" (by simp) .blockPtr [BN, DIM]).trans
    ((BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)).trans hr)
  obtain ⟨v1, hv1, rfl⟩ := assign_inv (single_run hrest2)
  obtain ⟨v2, hv2, rfl⟩ := assign_inv (single_run hrest)
  simp [hK] at hv1
  subst hv1
  simp [hV] at hv2
  subst hv2
  refine ⟨⟨c + BN, ?_⟩, ⟨r + BN, ?_⟩⟩
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    simp [BlockState.setReg, bpK, BlockPtr.advance_2d_offsets_int]
  · simp [BlockState.setReg, bpV, BlockPtr.advance_2d_offsets_int]

/-- The `Q` block pointer of query block `m`. -/
def bpQ (Q : RegionName) (sqb sqh sqs sqd HEAD SEQLEN BM DIM m bh : Nat) : BlockPtr :=
  { region := Q, baseOffset := bh / HEAD * sqb + bh % HEAD * sqh, parentShape := [SEQLEN, DIM],
    blockShape := [BM, DIM], strides := [sqs, sqd], offsets := [m * BM, 0] }

/-- Registers after the first twelve statements (index arithmetic, the three
block pointers and `off_m`). -/
theorem fa_pre12 (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) {G0 G1 G2 : Nat}
    (idx : GridIndex (grid3D G0 G1 G2)) (s t : BlockState)
    (h : stepStmts ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
      BM DIM BN IC).body.take 12) (s.withGridIndex idx) = some t) :
    t.regs .nat [] "start_m" = some (Tile.scalar (idx.toPids 0)) ∧
    t.regs .nat [] "off_bs_head" = some (Tile.scalar (idx.toPids 1)) ∧
    t.regs .nat [] "o_base_offset" =
      some (Tile.scalar (idx.toPids 1 / HEAD * sob + idx.toPids 1 % HEAD * soh)) ∧
    t.regs .nat [BM] "off_m" = some (Tile.vec fun r => idx.toPids 0 * BM + (r : Nat)) ∧
    t.regs .blockPtr [BM, DIM] "Q_block_ptr" =
      some ⟨fun _ => bpQ Q sqb sqh sqs sqd HEAD SEQLEN BM DIM (idx.toPids 0) (idx.toPids 1)⟩ ∧
    faInv K V skb skh skd sks svb svh svs svd HEAD SEQLEN DIM BN (idx.toPids 1) t := by
  by_cases hH : HEAD = 0
  · simp [bodyKernel, stepStmts, stepStmt, evalOp, hH] at h
  simp [bodyKernel, stepStmts, stepStmt, evalOp, hH] at h
  subst h
  refine ⟨?_, ?_, ?_, ?_, ?_, ⟨0, ?_⟩, ⟨0, ?_⟩⟩ <;> simp [BlockState.setReg, bpQ, bpK, bpV] <;> try rfl

/-- The loop body is trace-safe from every state satisfying the invariant. -/
theorem fa_loop_safe (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) {G0 G1 G2 : Nat}
    (idx : GridIndex (grid3D G0 G1 G2)) (cur : Nat) (u : BlockState)
    (hu : faInv K V skb skh skd sks svb svh svs svd HEAD SEQLEN DIM BN (idx.toPids 1) u) :
    Stmt.TraceInList (faCells Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod HEAD SEQLEN BM DIM idx)
      (faLoop Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC) (u.setReg "start_n" .nat [] (Tile.scalar cur)) := by
  obtain ⟨⟨c, hc⟩, ⟨r, hr⟩⟩ := hu
  rw [fa_loop_split]
  apply traceInList_append
  · apply traceInList_append
    · apply traceInList_append
      · apply Stmt.TraceInList.cons_intro
        · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hc, bpK,
            inBounds_2d_axis1, TileShape.indexToList, faCells, faReads]
          intro a b _ _ hin
          exact Or.inl (Or.inr (Or.inl ⟨a.val, a.isLt, c + b.val, hin, rfl⟩))
        intro s1 hs1
        obtain ⟨w, -, rfl⟩ := assign_inv hs1
        apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
        simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hr, bpV,
          inBounds_2d_axis0, TileShape.indexToList, faCells, faReads]
        intro a b _ _ hin
        exact Or.inl (Or.inr (Or.inr ⟨r + a.val, hin, b.val, b.isLt, rfl⟩))
      · intro _ _
        apply traceInList_of_forall
        intro st hst s'
        simp [faLoop, bodyKernel] at hst
        rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          simp [Stmt.TraceIn, Op.SafeIn, evalOp]
        all_goals try intro _
        all_goals try apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
        all_goals try simp [Stmt.TraceIn, Op.SafeIn]
        all_goals repeat (rw [Op.SafeIn.eq_def]; simp [Op.SafeIn])
    · intro _ _
      apply traceInList_of_forall
      intro st hst s'
      simp at hst
      subst hst
      simp [Stmt.TraceIn, Op.SafeIn]
  · intro _ _
    apply traceInList_of_forall
    intro st hst s'
    simp at hst
    subst hst
    simp [Stmt.TraceIn, Op.SafeIn]

theorem fa_dec (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) : (faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body =
    (((((((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.take 12 ++ ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 12).take 5) ++
      ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 17).take 1) ++ ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 18).take 3) ++
      ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 21).take 1) ++ ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 22).take 1) ++ (faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 23) := rfl

/-- Registers that statements 12 to 20 do not write. -/
def faX7 : List RegName :=
  ["start_m", "off_bs_head", "o_base_offset", "off_m", "Q_block_ptr", "K_block_ptr", "V_block_ptr"]

theorem fa_mid_keeps (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) :
    keepsStmts faX7 (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 12).take 5) = Bool.true ∧
    keepsStmts faX7 (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 12).take 5 ++ (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 17).take 1 ++
      ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 18).take 3)) = Bool.true ∧
    keepsStmts faX (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 12).take 5 ++ (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 17).take 1 ++
      (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 18).take 3 ++ (((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 21).take 1 ++
      ((faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC).body.drop 22).take 1)))) = Bool.true :=
  ⟨rfl, rfl, rfl⟩

/-- Row `flash_attn`: every load and store of program `idx` touches only
`faCells idx`. -/
theorem flash_attn_traceIn (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) {G0 G1 G2 : Nat}
    (idx : GridIndex (grid3D G0 G1 G2)) (s : BlockState) :
    (faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
      BM DIM BN IC).TraceIn (faCells Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod HEAD SEQLEN BM DIM idx)
      (s.withGridIndex idx) := by
  obtain ⟨km1, km2, km3⟩ := fa_mid_keeps Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC
  unfold Kernel.TraceIn
  rw [fa_dec]
  apply traceInList_append
  · apply traceInList_append
    · apply traceInList_append
      · apply traceInList_append
        · apply traceInList_append
          · apply traceInList_append
            · apply traceInList_of_forall
              intro st hst s'
              simp [bodyKernel] at hst
              rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
                simp [Stmt.TraceIn, Op.SafeIn]
            · intro _ _
              apply traceInList_of_forall
              intro st hst s'
              simp [bodyKernel] at hst
              rcases hst with rfl | rfl | rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
          · -- the `Q` load
            intro t ht
            obtain ⟨t1, h1, h2⟩ := stepStmts.append_some_iff.mp ht
            obtain ⟨-, -, -, -, hq, -⟩ := fa_pre12 Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC idx s t1 h1
            have hk := keeps_stmts faX7 _ t1 t km1 h2
            have hq' := (hk.2.2.2.2 "Q_block_ptr" (by simp [faX7]) _ _).trans hq
            apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
            simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hq', bpQ,
              inBounds_2d_axis0, TileShape.indexToList, faCells, faReads]
            intro a b _ _ hin
            exact Or.inl (Or.inl ⟨a.val, a.isLt, b.val, b.isLt, hin, rfl⟩)
        · intro _ _
          apply traceInList_of_forall
          intro st hst s'
          simp [bodyKernel] at hst
          rcases hst with rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
          all_goals repeat (rw [Op.SafeIn.eq_def]; simp [Op.SafeIn])
      · -- the loop
        intro t ht
        simp only [List.append_assoc] at ht
        obtain ⟨t1, h1, h2⟩ := stepStmts.append_some_iff.mp ht
        obtain ⟨-, -, -, -, -, ⟨c, hc⟩, ⟨r, hr⟩⟩ := fa_pre12 Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC idx s t1 h1
        have hk := keeps_stmts faX7 _ t1 t km2 h2
        have hinv : faInv K V skb skh skd sks svb svh svs svd HEAD SEQLEN DIM BN (idx.toPids 1) t :=
          ⟨⟨c, (hk.2.2.2.2 "K_block_ptr" (by simp [faX7]) _ _).trans hc⟩,
            ⟨r, (hk.2.2.2.2 "V_block_ptr" (by simp [faX7]) _ _).trans hr⟩⟩
        rw [fa_loop_eq]
        apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
        rw [Stmt.TraceIn]
        refine ⟨by simp [Op.SafeIn], by simp [Op.SafeIn], by simp [Op.SafeIn], ?_⟩
        split
        · exact forRangeTraceIn_inv _ (fa_loop_safe Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC idx)
            (fa_inv_pres Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC) _ _ hinv
        · trivial
    · intro _ _
      apply traceInList_of_forall
      intro st hst s'
      simp [bodyKernel] at hst
      subst hst
      simp [Stmt.TraceIn, Op.SafeIn]
      all_goals repeat (rw [Op.SafeIn.eq_def]; simp [Op.SafeIn])
  · -- the two stores
    intro t ht
    simp only [List.append_assoc] at ht
    obtain ⟨t1, h1, h2⟩ := stepStmts.append_some_iff.mp ht
    obtain ⟨hm, hb, ho, hr, -, -⟩ := fa_pre12 Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC idx s t1 h1
    have hk := (keeps_stmts faX _ t1 t km3 h2).2.2.2.2
    have hm' := (hk "start_m" (by simp [faX]) _ _).trans hm
    have hb' := (hk "off_bs_head" (by simp [faX]) _ _).trans hb
    have ho' := (hk "o_base_offset" (by simp [faX]) _ _).trans ho
    have hr' := (hk "off_m" (by simp [faX]) _ _).trans hr
    apply Stmt.TraceInList.cons_intro
    · simp [Stmt.TraceIn, Op.SafeIn]
    intro s1 hs1
    obtain ⟨v1, hv1, rfl⟩ := assign_inv hs1
    simp [evalOp, hb', hr'] at hv1
    subst hv1
    apply Stmt.TraceInList.cons_intro
    · simp [Stmt.TraceIn, MemAccess.SafeIn, MaskOpt.SafeIn, Op.SafeIn, MemAccess.ActiveIn,
        memAccessActiveIn, Op.PointerAddressesIn, faCells, faFoot,
        NumericDType.add, NumericDType.mul]
      intro a _ ha
      simp [MaskOpt.Active, hr', ComparableDType.lt] at ha
      simp [ha]
    intro s2 hs2
    have hreg2 := store_ptr_regs _ _ _ hs2
    have hm2 : s2.regs .nat [] "start_m" = some (Tile.scalar (idx.toPids 0)) := by
      rw [hreg2]; simpa [BlockState.setReg] using hm'
    have ho2 : s2.regs .nat [] "o_base_offset" =
        some (Tile.scalar (idx.toPids 1 / HEAD * sob + idx.toPids 1 % HEAD * soh)) := by
      rw [hreg2]; simpa [BlockState.setReg] using ho'
    apply Stmt.TraceInList.cons_intro
    · simp [Stmt.TraceIn, Op.SafeIn]
    intro s3 hs3
    obtain ⟨v3, hv3, rfl⟩ := assign_inv hs3
    simp [evalOp, hm2, ho2] at hv3
    subst hv3
    apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
    simp [Stmt.TraceIn, MemAccess.SafeIn, MaskOpt.SafeIn, Op.SafeIn, MemAccess.ActiveIn,
      memAccessActiveIn, inBounds_2d_row_offset_axis0, TileShape.indexToList, faCells,
      faFoot, NumericDType.mul]
    refine ⟨?_, ?_⟩
    · repeat (rw [Op.SafeIn.eq_def]; simp [Op.SafeIn])
    · intro a b _ _ hin
      exact Or.inr (Or.inr ⟨a.val, a.isLt, b.val, b.isLt, hin, rfl⟩)

/-- Row `flash_attn`, index map: two start states that agree on the cells of
program `idx` (its read footprint `faReads` and its write footprint `faFoot`)
and on registers, the undefined channel and grid sizes make program `idx` fail
in both or end in states that again agree on these cells. Holds for every
`BLOCK_M`, `BLOCK_N` and `IS_CAUSAL`, with no stride premise. Structural only;
no floating-point value is claimed. -/
theorem flash_attn_indexMap (Q K V L O : RegionName)
    (sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN : Nat)
    (IC : Bool) {G0 G1 G2 : Nat}
    (idx : GridIndex (grid3D G0 G1 G2)) (s₁ s₂ : BlockState)
    (hag : s₁.AgreeOn (faCells Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod HEAD SEQLEN BM DIM idx) s₂) :
    OptionRel (BlockState.AgreeOn (faCells Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod HEAD SEQLEN BM DIM idx))
      (exec (faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
      BM DIM BN IC) (s₁.withGridIndex idx))
      (exec (faK Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN
      BM DIM BN IC) (s₂.withGridIndex idx)) :=
  exec_agreeIn _ _ _ _ (flash_attn_traceIn Q K V L O sqb sqh sqs sqd skb skh sks skd svb svh svs svd sob soh sos sod BS HEAD SEQLEN BM DIM BN IC idx s₁)
    (agreeOn_withGridIndex hag idx)

end FlashAttn

/-! ## Witness

The footprint is not empty and separates programs. At contiguous strides
(`HEAD = 2`, `SEQLEN = 4`, `BLOCK_M = 2`, `DIM = 2`; batch, head, sequence and
lane strides `16, 8, 2, 1` for `Q` and `V`, and `16, 8, 1, 2` as `(dim, seq)`
strides for `K`), program `(0, 1)` reads `Q` offset 8 and `K` offset 8 but
neither `Q` offset 0 nor `K` offset 0, which program `(0, 0)` reads; program
`(0, 0)` does not read `Q` offset 4 (row 2, query block 1), which program
`(1, 0)` reads. -/

theorem witness_reads :
    faReads "Q" "K" "V" 16 8 2 1 16 8 2 1 16 8 2 1 2 4 2 2 0 1 "Q" 8 ∧
      faReads "Q" "K" "V" 16 8 2 1 16 8 2 1 16 8 2 1 2 4 2 2 0 1 "K" 8 ∧
      ¬ faReads "Q" "K" "V" 16 8 2 1 16 8 2 1 16 8 2 1 2 4 2 2 0 1 "Q" 0 ∧
      ¬ faReads "Q" "K" "V" 16 8 2 1 16 8 2 1 16 8 2 1 2 4 2 2 0 1 "K" 0 ∧
      faReads "Q" "K" "V" 16 8 2 1 16 8 2 1 16 8 2 1 2 4 2 2 0 0 "Q" 0 ∧
      faReads "Q" "K" "V" 16 8 2 1 16 8 2 1 16 8 2 1 2 4 2 2 0 0 "K" 0 ∧
      ¬ faReads "Q" "K" "V" 16 8 2 1 16 8 2 1 16 8 2 1 2 4 2 2 0 0 "Q" 4 ∧
      faReads "Q" "K" "V" 16 8 2 1 16 8 2 1 16 8 2 1 2 4 2 2 1 0 "Q" 4 := by
  refine ⟨Or.inl ⟨rfl, 0, 0, by decide, by decide, by decide, rfl⟩,
    Or.inr (Or.inl ⟨rfl, 0, 0, by decide, by decide, rfl⟩), ?_, ?_,
    Or.inl ⟨rfl, 0, 0, by decide, by decide, by decide, rfl⟩,
    Or.inr (Or.inl ⟨rfl, 0, 0, by decide, by decide, rfl⟩), ?_,
    Or.inl ⟨rfl, 0, 0, by decide, by decide, by decide, rfl⟩⟩
  · rintro (⟨-, i, c, -, -, -, he⟩ | ⟨h, -⟩ | ⟨h, -⟩)
    · omega
    · simp at h
    · simp at h
  · rintro (⟨h, -⟩ | ⟨-, d, n, -, -, he⟩ | ⟨h, -⟩)
    · simp at h
    · omega
    · simp at h
  · rintro (⟨-, i, c, hi, hc, -, he⟩ | ⟨h, -⟩ | ⟨h, -⟩)
    · omega
    · simp at h
    · simp at h

/-! ## Audits -/

#axiomsClean forRangeTraceIn_inv

#axiomsClean fa_inv_pres

#axiomsClean fa_loop_safe

#axiomsClean flash_attn_traceIn

#axiomsClean flash_attn_indexMap

#axiomsClean witness_reads

/--
info: Trust assumptions used by forRangeTraceIn_inv:
  none
-/
#guard_msgs in
#print_trust_assumptions forRangeTraceIn_inv

/--
info: Trust assumptions used by flash_attn_traceIn:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_attn_traceIn

/--
info: Trust assumptions used by flash_attn_indexMap:
  none
-/
#guard_msgs in
#print_trust_assumptions flash_attn_indexMap

/--
info: Trust assumptions used by witness_reads:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_reads

#print axioms forRangeTraceIn_inv
#print axioms flash_attn_traceIn
#print axioms flash_attn_indexMap
#print axioms witness_reads

end VeriTile.Bench.Equiv.Examples.StructuralAttnReads3
