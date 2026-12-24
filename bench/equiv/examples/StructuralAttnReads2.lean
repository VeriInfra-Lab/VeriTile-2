import bench.equiv.examples.StructuralAttnReads

/-! # Read footprints and index maps for the token-attention rows (#2693, batch 2)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque: no theorem here says anything about the value that a
program stores. The final floating-point value waits for upstream.

For the rows `token_attn_reduceV` and `token_attn_mistral`, on the quoted
original `sourceKernel … |>.toAlgKernel` and for every program `idx` of the
launch grid, this module proves:
1. trace safety (`…_traceIn`): every load and store of every run of program
   `idx` touches only cells of `…Cells idx`, which is the read footprint
   `…Reads idx` together with the write footprint `tokFoot … idx` of
   `StructuralAttn2`;
2. the index map (`…_indexMap`): two start states that agree on `…Cells idx`
   (and on registers, program ids, grid sizes and the undefined channel) make
   program `idx` either fail in both or end in states that again agree on
   `…Cells idx`.

The read footprints quantify over loaded values. The loop loads go through
loaded scalars (the start location, the request index, the window start) and
through the loaded token index `v_loc`, so their offsets are given for every
integer value of these loads:
* `Prob`: `(h·stride_ph + m·stride_pbs).toNat` for every integer `m`;
* `Req_to_tokens`: `(q·stride_req_b + m·stride_req_s).toNat` for all integers
  `q`, `m`;
* `V`: `((h / kv_group_num)·stride_vh + j·stride_vd + v·stride_vbs).toNat` for
  every lane `j < BLOCK_DMODEL` and every integer `v`.
So the `V` footprint keeps the kv-head and lane coordinates and leaves only
the token index free, while the `Prob` and `Req_to_tokens` footprints are the
whole residue class of the head offset (the whole region when the token
stride is 1). Negative integer offsets read cell 0, as `castIntToNat` does.
The footprints are not bounded by the loaded sequence length, and the index
map keeps the program's own output cells among the cells it depends on
(DL-101).

The proofs use `exec_agreeIn` of `ReadLocality`.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttnReads2

open VeriTile.Triton
open VeriTile.Bench.Equiv.Examples.StructuralAttn2
open VeriTile.Bench.Equiv.Examples.StructuralAttnReads

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.bind bind

/-- `expandDim` of a register at the front axis, with the axis literal typed
`Fin (1 + 1)` as the front end writes it (the library lemma's axis type
`Fin ([n].length + 1)` does not match it syntactically). -/
@[local simp] theorem evalOp_expandDim0_ref (d : TileDType) (n : Nat) (name : RegName)
    (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim (shape := [n]) ((0 : Fin (1 + 1))) (Op.ref d [n] name)) s =
      (s.regs d [n] name).bind (fun v => @some (Tile d [1, n]) (Tile.expandDim 0 v)) :=
  evalOp_expandDim_ref d [n] 0 name s

/-- `expandDim` of a register at the back axis, axis literal typed `Fin (0 + 2)`. -/
@[local simp] theorem evalOp_expandDim1_ref (d : TileDType) (n : Nat) (name : RegName)
    (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim (shape := [n]) ((1 : Fin (0 + 2))) (Op.ref d [n] name)) s =
      (s.regs d [n] name).bind (fun v => @some (Tile d [n, 1]) (Tile.expandDim 1 v)) :=
  evalOp_expandDim_ref d [n] 1 name s

/-- Loop reads of program `(·, h)` shared by the two token-attention rows,
quantified over the loaded values (see the module docstring): `Prob` at
`(h·sph + m·spb).toNat`, `Req_to_tokens` at `(q·srb + m·srs).toNat`, and `V` at
`((h / kv)·svh + j·svd + v·svb).toNat` for lanes `j < BD`. -/
def tokLoopReads (Prob Req V : RegionName) (sph spb srb srs svb svh svd kv BD h : Nat) :
    RegionName → Nat → Prop := fun r o =>
  (r = Prob ∧ ∃ m : Int, o = (((h * sph : Nat) : Int) + m * spb).toNat) ∨
  (r = Req ∧ ∃ q m : Int, o = (q * srb + m * srs).toNat) ∨
  (r = V ∧ ∃ (j : Nat) (v : Int), j < BD ∧
    o = ((((h / kv) * svh + j * svd : Nat) : Int) + v * svb).toNat)

/-- Shared prefix: the five address statements set the program ids, the kv
head and the two lane ranges. -/
theorem tok_prefix2 {G0 G1 kv BN BD : Nat} (idx : GridIndex (grid2D G0 G1)) (s s1 : BlockState)
    (h : stepStmts
      [.assign .nat [] "cur_batch" (Op.programId 0), .assign .nat [] "cur_head" (Op.programId 1),
       .assign .nat [] "cur_kv_head" (Op.floorDiv .nat .nil (Op.ref .nat [] "cur_head")
         ((Op.ne .nat .nil (Op.constNat kv) (Op.constNat 0)).natRequire (Op.constNat kv))),
       .assign .nat [BN] "offs_n" (Op.arange BN), .assign .nat [BD] "offs_d" (Op.arange BD)]
      (s.withGridIndex idx) = some s1) :
    s1.mem = s.mem ∧ s1.pids = idx.toPids ∧
    s1.regs .nat [] "cur_batch" = some (Tile.scalar (idx.toPids 0)) ∧
    s1.regs .nat [] "cur_head" = some (Tile.scalar (idx.toPids 1)) ∧
    s1.regs .nat [] "cur_kv_head" = some (Tile.scalar (idx.toPids 1 / kv)) ∧
    s1.regs .nat [BN] "offs_n" = some (Tile.vec fun i => (i : Nat)) ∧
    s1.regs .nat [BD] "offs_d" = some (Tile.vec fun i => (i : Nat)) := by
  obtain ⟨u1, hu1, h1⟩ := cons_inv h
  obtain ⟨v1, hv1, rfl⟩ := assign_inv hu1
  obtain ⟨u2, hu2, h2⟩ := cons_inv h1
  obtain ⟨v2, hv2, rfl⟩ := assign_inv hu2
  obtain ⟨u3, hu3, h3⟩ := cons_inv h2
  obtain ⟨v3, hv3, rfl⟩ := assign_inv hu3
  obtain ⟨u4, hu4, h4⟩ := cons_inv h3
  obtain ⟨v4, hv4, rfl⟩ := assign_inv hu4
  obtain ⟨u5, hu5, h5⟩ := cons_inv h4
  obtain ⟨v5, hv5, rfl⟩ := assign_inv hu5
  simp at h5
  subst h5
  simp at hv1 hv2 hv4 hv5
  subst hv1 hv2 hv4 hv5
  simp [evalOp] at hv3
  refine ⟨rfl, rfl, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [BlockState.withGridIndex]
  by_cases hkv : kv = 0
  · simp [hkv] at hv3
  · simp [hkv] at hv3
    rw [← hv3]
    rfl

section ReduceV
open VeriTile.Bench.Repairs.TokenAttnReduceV

/-- Read footprint of program `(b, h)` of `token_attn_reduceV`: the three
scalar loads `B_Seqlen[b·sbl]`, `B_Start_Loc[b·sbs]`, `B_req_idx[b·sbr]`, and
the loop reads `tokLoopReads`. -/
def rvReads (Prob V Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd kv BD b h : Nat) : RegionName → Nat → Prop :=
  fun r o =>
    (r = B_Seqlen ∧ o = b * sbl) ∨ (r = B_Start_Loc ∧ o = b * sbs) ∨
    (r = B_req_idx ∧ o = b * sbr) ∨
    tokLoopReads Prob Req_to_tokens V sph spb srb srs svb svh svd kv BD h r o

/-- Cells of program `idx` of `token_attn_reduceV`: its read footprint and its
write footprint. -/
def rvCells (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD : Nat) {G0 G1 : Nat}
    (idx : GridIndex (grid2D G0 G1)) : RegionName → Nat → Prop := fun r o =>
  rvReads Prob V Req_to_tokens B_req_idx B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb
    svb svh svd kv BD (idx.toPids 0) (idx.toPids 1) r o ∨ tokFoot Out so sh sd BD idx (r, o)

section Mem
variable {Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName}
  {sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD G0 G1 : Nat}
  {idx : GridIndex (grid2D G0 G1)}

theorem rv_prob_mem (m : Int) :
    rvCells Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb
      svb svh svd so sh sd kv BD idx Prob
      ((((idx.toPids 1 * sph : Nat) : Int) + m * spb).toNat) :=
  Or.inl (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, m, rfl⟩))))

theorem rv_req_mem (q m : Int) :
    rvCells Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb
      svb svh svd so sh sd kv BD idx Req_to_tokens ((q * srb + m * srs).toNat) :=
  Or.inl (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, q, m, rfl⟩)))))

theorem rv_v_mem (j : Nat) (hj : j < BD) (v : Int) :
    rvCells Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb
      svb svh svd so sh sd kv BD idx V
      (((((idx.toPids 1 / kv) * svh + j * svd : Nat) : Int) + v * svb).toNat) :=
  Or.inl (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, j, v, hj, rfl⟩)))))

end Mem

/-- The nine statements after the prefix (scalar loads, address registers and
the reduction loop) are trace-safe from any state with the prefix registers. -/
theorem rv_mid (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (t1 : BlockState)
    (hp : t1.pids = idx.toPids)
    (hb : t1.regs .nat [] "cur_batch" = some (Tile.scalar (idx.toPids 0)))
    (hh : t1.regs .nat [] "cur_head" = some (Tile.scalar (idx.toPids 1)))
    (hk : t1.regs .nat [] "cur_kv_head" = some (Tile.scalar (idx.toPids 1 / kv)))
    (hn : t1.regs .nat [BN] "offs_n" = some (Tile.vec fun i => (i : Nat)))
    (hd : t1.regs .nat [BD] "offs_d" = some (Tile.vec fun i => (i : Nat))) :
    Stmt.TraceInList (rvCells Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
        sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD idx)
      (((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
        sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.body.drop 5).take 9)
      t1 := by
  conv => arg 2; simp [sourceKernel]
  -- cur_batch_seq_len
  refine Stmt.TraceInList.cons_intro ?_ fun s1 hs1 => ?_
  · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hb,
      NumericDType.mul, rvCells, rvReads, Region.cast]
  obtain ⟨w1, -, rfl⟩ := assign_inv hs1
  refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun s2 hs2 => ?_
  obtain ⟨w2, hw2, rfl⟩ := assign_inv hs2
  -- cur_batch_in_all_start_index
  refine Stmt.TraceInList.cons_intro ?_ fun s3 hs3 => ?_
  · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hb,
      NumericDType.mul, rvCells, rvReads, Region.cast]
  obtain ⟨w3, -, rfl⟩ := assign_inv hs3
  -- cur_batch_req_idx
  refine Stmt.TraceInList.cons_intro ?_ fun s4 hs4 => ?_
  · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hb,
      NumericDType.mul, rvCells, rvReads, Region.cast]
  obtain ⟨w4, -, rfl⟩ := assign_inv hs4
  refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun s5 hs5 => ?_
  obtain ⟨w5, hw5, rfl⟩ := assign_inv hs5
  refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun s6 hs6 => ?_
  obtain ⟨w6, hw6, rfl⟩ := assign_inv hs6
  refine Stmt.TraceInList.cons_intro
    (by simp [Stmt.TraceIn, Op.SafeIn.eq_def]) fun s7 hs7 => ?_
  obtain ⟨w7, hw7, rfl⟩ := assign_inv hs7
  refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun s8 hs8 => ?_
  obtain ⟨w8, -, rfl⟩ := assign_inv hs8
  simp [evalOp, hh, hk, hn, hd] at hw2 hw5 hw6 hw7
  subst hw2 hw5 hw6 hw7
  -- the loop
  apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
  rw [Stmt.TraceIn]
  refine ⟨by simp [Op.SafeIn], by simp [Op.SafeIn], by simp [Op.SafeIn], ?_⟩
  split
  · next a b c ha hb' hc =>
    have ha0 : a.data PUnit.unit = 0 := by
      simp [evalOp] at ha; rw [← ha]; rfl
    rw [ha0]
    refine forRangeIntTraceIn_keeps (X := ["p_offs", "v_loc_off", "v_offs"]) rfl
      (fun s u h => keeps_stmts _ _ s u (by rfl) h) ?_ 0 _ le_rfl (Keeps.refl _ _)
    intro cur u hc hku
    have q1 := hku.2.2.2.2 "p_offs" (by simp) .int [BN]
    have q2 := hku.2.2.2.2 "v_loc_off" (by simp) .int [BN]
    have q3 := hku.2.2.2.2 "v_offs" (by simp) .nat [1, BD]
    simp at q1 q2 q3
    refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun u1 hu1 => ?_
    obtain ⟨x1, hx1, rfl⟩ := assign_inv hu1
    simp at hx1
    subst hx1
    -- p_value
    refine Stmt.TraceInList.cons_intro ?_ fun u2 hu2 => ?_
    · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn,
        evalOp, q1, NumericDType.add, NumericDType.mul]
      intro a _ _
      convert rv_prob_mem (w3.data PUnit.unit + ((a : Nat) : Int) + cur) using 2
      push_cast; ring
    obtain ⟨x2, -, rfl⟩ := assign_inv hu2
    -- v_loc
    refine Stmt.TraceInList.cons_intro ?_ fun u3 hu3 => ?_
    · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn,
        evalOp, q2, NumericDType.add, NumericDType.mul]
      intro a _ _
      convert rv_req_mem (w4.data PUnit.unit) (((a : Nat) : Int) + cur) using 2
      ring
    obtain ⟨x3, -, rfl⟩ := assign_inv hu3
    -- v_value
    refine Stmt.TraceInList.cons_intro ?_ fun u4 hu4 => ?_
    · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn,
        evalOp, q3, NumericDType.add, NumericDType.mul]
      refine ⟨by simp [Op.SafeIn.eq_def], by simp [Op.SafeIn.eq_def], ?_⟩
      intro a j _ _
      convert rv_v_mem _ (TileShape.dropInsertedIndex [BD] 0 1 (0, j, PUnit.unit)).1.isLt
        (x3.data (TileShape.dropInsertedIndex [BN] 1 1 (a, 0, PUnit.unit))) using 2
    obtain ⟨x4, -, rfl⟩ := assign_inv hu4
    apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
    simp [Stmt.TraceIn, Op.SafeIn.eq_def]
  · trivial

theorem rv_dec (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN : Nat) :
    (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.body =
    (((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.body.take 5 ++
     ((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.body.drop 5).take 9) ++
     ((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.body.drop 14).take 1) ++
     (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.body.drop 15 := rfl

/-- Row `token_attn_reduceV`: every load and store of every run of program `idx`
touches only `rvCells idx`. -/
theorem token_attn_reduceV_traceIn (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s : BlockState) :
    (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel.TraceIn
      (rvCells Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
        sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD idx) (s.withGridIndex idx) := by
  unfold Kernel.TraceIn
  rw [rv_dec]
  apply traceInList_append
  · apply traceInList_append
    · apply traceInList_append
      · apply traceInList_of_forall
        intro st hst s'
        simp [sourceKernel] at hst
        rcases hst with rfl | rfl | rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
      · intro t1 h1
        obtain ⟨-, hp, hb, hh, hk, hn, hd⟩ := tok_prefix2 idx s t1 h1
        exact rv_mid dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
          sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN G0 G1 idx t1 hp hb hh hk hn hd
    · intro _ _
      apply traceInList_of_forall
      intro st hst s'
      simp [sourceKernel] at hst
      subst hst
      simp [Stmt.TraceIn, Op.SafeIn.eq_def]
  · -- the output tail
    intro t ht
    rw [List.append_assoc] at ht
    obtain ⟨t1, h1, hrest⟩ := stepStmts.append_some_iff.mp ht
    have hk := keeps_stmts tokX _ t1 t (by rfl) hrest
    obtain ⟨-, -, hb, hh, -, -, hd⟩ := tok_prefix2 idx s t1 h1
    have r1 := (hk.2.2.2.2 "cur_batch" (by simp [tokX]) .nat []).trans hb
    have r2 := (hk.2.2.2.2 "cur_head" (by simp [tokX]) .nat []).trans hh
    have r3 := (hk.2.2.2.2 "offs_d" (by simp [tokX]) .nat [BD]).trans hd
    conv => arg 2; simp [sourceKernel]
    refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun u1 hu1 => ?_
    obtain ⟨v1, hv1, rfl⟩ := assign_inv hu1
    refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun u2 hu2 => ?_
    obtain ⟨v2, hv2, rfl⟩ := assign_inv hu2
    simp [evalOp, r1, r2, r3] at hv1
    subst hv1
    simp [evalOp] at hv2
    subst hv2
    apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
    simp [Stmt.TraceIn, MemAccess.SafeIn, MaskOpt.SafeIn, Op.SafeIn, MemAccess.ActiveIn,
      memAccessActiveIn, Op.PointerAddressesIn, evalOp, Tile.ptrAdd, NumericDType.add,
      NumericDType.mul]
    intro a _ _
    exact Or.inr ⟨rfl, a.val, a.isLt, rfl⟩

/-- Row `token_attn_reduceV`, index map: two start states that agree on the
cells `rvCells idx` (the read footprint `rvReads` and the output footprint
`tokFoot`) and on registers, program ids, grid sizes and the undefined channel
make program `idx` fail in both or end in states that again agree on these
cells. Structural only; no floating-point value is claimed. -/
theorem token_attn_reduceV_indexMap (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen : RegionName)
    (sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s₁ s₂ : BlockState)
    (hag : s₁.AgreeOn (rvCells Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
      sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD idx) s₂) :
    OptionRel (BlockState.AgreeOn (rvCells Prob V Out Req_to_tokens B_req_idx B_Start_Loc
        B_Seqlen sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD idx))
      (exec (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
        sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel (s₁.withGridIndex idx))
      (exec (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen
        sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN).toAlgKernel (s₂.withGridIndex idx)) :=
  exec_agreeIn _ _ _ _ (token_attn_reduceV_traceIn dtype Prob V Out Req_to_tokens B_req_idx
    B_Start_Loc B_Seqlen sbr sbs sbl srb srs sph spb svb svh svd so sh sd kv BD BN G0 G1 idx s₁)
    (agreeOn_withGridIndex hag idx)

end ReduceV

section Mistral
open VeriTile.Bench.Repairs.TokenAttnMistral

/-- Read footprint of program `(b, h)` of `token_attn_mistral`: the four scalar
loads `B_Seqlen[b·sbl]`, `B_Att_Start_Loc[b·sbas]`, `B_req_idx[b·sbr]`,
`B_Att_Seqlen[b·sbal]`, and the loop reads `tokLoopReads`. -/
def msReads (Prob V Req_to_tokens B_req_idx B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd kv BD b h : Nat) : RegionName → Nat → Prop :=
  fun r o =>
    (r = B_Seqlen ∧ o = b * sbl) ∨ (r = B_Att_Start_Loc ∧ o = b * sbas) ∨
    (r = B_req_idx ∧ o = b * sbr) ∨ (r = B_Att_Seqlen ∧ o = b * sbal) ∨
    tokLoopReads Prob Req_to_tokens V sph spb srb srs svb svh svd kv BD h r o

/-- Cells of program `idx` of `token_attn_mistral`: its read footprint and its
write footprint. -/
def msCells (Prob V Out Req_to_tokens B_req_idx B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv BD : Nat) {G0 G1 : Nat}
    (idx : GridIndex (grid2D G0 G1)) : RegionName → Nat → Prop := fun r o =>
  msReads Prob V Req_to_tokens B_req_idx B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb
    svb svh svd kv BD (idx.toPids 0) (idx.toPids 1) r o ∨ tokFoot Out so sh sd BD idx (r, o)

section Mem
variable {Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName}
  {sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv BD G0 G1 : Nat}
  {idx : GridIndex (grid2D G0 G1)}

theorem ms_prob_mem (m : Int) :
    msCells Prob V Out Req_to_tokens B_req_idx B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb
      svb svh svd so sh sd kv BD idx Prob
      ((((idx.toPids 1 * sph : Nat) : Int) + m * spb).toNat) :=
  Or.inl (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, m, rfl⟩)))))

theorem ms_req_mem (q m : Int) :
    msCells Prob V Out Req_to_tokens B_req_idx B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb
      svb svh svd so sh sd kv BD idx Req_to_tokens ((q * srb + m * srs).toNat) :=
  Or.inl (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, q, m, rfl⟩))))))

theorem ms_v_mem (j : Nat) (hj : j < BD) (v : Int) :
    msCells Prob V Out Req_to_tokens B_req_idx B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb
      svb svh svd so sh sd kv BD idx V
      (((((idx.toPids 1 / kv) * svh + j * svd : Nat) : Int) + v * svb).toNat) :=
  Or.inl (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, j, v, hj, rfl⟩))))))

end Mem

/-- The ten statements after the prefix (scalar loads, window start, address
registers and the reduction loop) are trace-safe from any state with the
prefix registers. -/
theorem ms_mid (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (t1 : BlockState)
    (hp : t1.pids = idx.toPids)
    (hb : t1.regs .nat [] "cur_batch" = some (Tile.scalar (idx.toPids 0)))
    (hh : t1.regs .nat [] "cur_head" = some (Tile.scalar (idx.toPids 1)))
    (hk : t1.regs .nat [] "cur_kv_head" = some (Tile.scalar (idx.toPids 1 / kv)))
    (hn : t1.regs .nat [BN] "offs_n" = some (Tile.vec fun i => (i : Nat)))
    (hd : t1.regs .nat [BD] "offs_d" = some (Tile.vec fun i => (i : Nat))) :
    Stmt.TraceInList (msCells Prob V Out Req_to_tokens B_req_idx B_Seqlen B_Att_Start_Loc B_Att_Seqlen
        sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv BD idx)
      (((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
        sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.body.drop 5).take 10)
      t1 := by
  conv => arg 2; simp [sourceKernel]
  -- cur_batch_seq_len
  refine Stmt.TraceInList.cons_intro ?_ fun s1 hs1 => ?_
  · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hb,
      NumericDType.mul, msCells, msReads, Region.cast]
  obtain ⟨w1, -, rfl⟩ := assign_inv hs1
  -- cur_batch_start_index
  refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn.eq_def]) fun s2 hs2 => ?_
  obtain ⟨w2, -, rfl⟩ := assign_inv hs2
  -- cur_batch_in_all_start_index
  refine Stmt.TraceInList.cons_intro ?_ fun s3 hs3 => ?_
  · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hb,
      NumericDType.mul, msCells, msReads, Region.cast]
  obtain ⟨w3, -, rfl⟩ := assign_inv hs3
  -- cur_batch_req_idx
  refine Stmt.TraceInList.cons_intro ?_ fun s4 hs4 => ?_
  · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hb,
      NumericDType.mul, msCells, msReads, Region.cast]
  obtain ⟨w4, -, rfl⟩ := assign_inv hs4
  -- cur_att_seq_len
  refine Stmt.TraceInList.cons_intro ?_ fun s5 hs5 => ?_
  · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn, hb,
      NumericDType.mul, msCells, msReads, Region.cast]
  obtain ⟨w5, -, rfl⟩ := assign_inv hs5
  refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun s6 hs6 => ?_
  obtain ⟨w6, hw6, rfl⟩ := assign_inv hs6
  refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun s7 hs7 => ?_
  obtain ⟨w7, hw7, rfl⟩ := assign_inv hs7
  refine Stmt.TraceInList.cons_intro
    (by simp [Stmt.TraceIn, Op.SafeIn.eq_def]) fun s8 hs8 => ?_
  obtain ⟨w8, hw8, rfl⟩ := assign_inv hs8
  refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun s9 hs9 => ?_
  obtain ⟨w9, -, rfl⟩ := assign_inv hs9
  simp [evalOp, hh, hk, hn, hd] at hw6 hw7 hw8
  subst hw6 hw7 hw8
  -- the loop
  apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
  rw [Stmt.TraceIn]
  refine ⟨by simp [Op.SafeIn], by simp [Op.SafeIn], by simp [Op.SafeIn], ?_⟩
  split
  · next a b c ha hb' hc =>
    have ha0 : a.data PUnit.unit = 0 := by
      simp [evalOp] at ha; rw [← ha]; rfl
    rw [ha0]
    refine forRangeIntTraceIn_keeps (X := ["p_offs", "v_loc_off", "v_offs"]) rfl
      (fun s u h => keeps_stmts _ _ s u (by rfl) h) ?_ 0 _ le_rfl (Keeps.refl _ _)
    intro cur u hc hku
    have q1 := hku.2.2.2.2 "p_offs" (by simp) .int [BN]
    have q2 := hku.2.2.2.2 "v_loc_off" (by simp) .int [BN]
    have q3 := hku.2.2.2.2 "v_offs" (by simp) .nat [1, BD]
    simp at q1 q2 q3
    refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun u1 hu1 => ?_
    obtain ⟨x1, hx1, rfl⟩ := assign_inv hu1
    simp at hx1
    subst hx1
    -- p_value
    refine Stmt.TraceInList.cons_intro ?_ fun u2 hu2 => ?_
    · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn,
        evalOp, q1, NumericDType.add, NumericDType.mul]
      intro a _ _
      convert ms_prob_mem (w3.data PUnit.unit + ((a : Nat) : Int) + cur) using 2
      push_cast; ring
    obtain ⟨x2, -, rfl⟩ := assign_inv hu2
    -- v_loc
    refine Stmt.TraceInList.cons_intro ?_ fun u3 hu3 => ?_
    · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn,
        evalOp, q2, NumericDType.add, NumericDType.mul]
      intro a _ _
      convert ms_req_mem (w4.data PUnit.unit) (w2.data PUnit.unit + ((a : Nat) : Int) + cur) using 2
      ring
    obtain ⟨x3, -, rfl⟩ := assign_inv hu3
    -- v_value
    refine Stmt.TraceInList.cons_intro ?_ fun u4 hu4 => ?_
    · simp [Stmt.TraceIn, Op.SafeIn, MemAccess.ActiveIn, memAccessActiveIn,
        evalOp, q3, NumericDType.add, NumericDType.mul]
      refine ⟨by simp [Op.SafeIn.eq_def], by simp [Op.SafeIn.eq_def], ?_⟩
      intro a j _ _
      convert ms_v_mem _ (TileShape.dropInsertedIndex [BD] 0 1 (0, j, PUnit.unit)).1.isLt
        (x3.data (TileShape.dropInsertedIndex [BN] 1 1 (a, 0, PUnit.unit))) using 2
    obtain ⟨x4, -, rfl⟩ := assign_inv hu4
    apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
    simp [Stmt.TraceIn, Op.SafeIn.eq_def]
  · trivial

theorem ms_dec (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN : Nat) :
    (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.body =
    (((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.body.take 5 ++
     ((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.body.drop 5).take 10) ++
     ((sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.body.drop 15).take 1) ++
     (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.body.drop 16 := rfl

/-- Row `token_attn_mistral`: every load and store of every run of program `idx`
touches only `msCells idx`. -/
theorem token_attn_mistral_traceIn (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s : BlockState) :
    (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel.TraceIn
      (msCells Prob V Out Req_to_tokens B_req_idx B_Seqlen B_Att_Start_Loc B_Att_Seqlen
        sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv BD idx) (s.withGridIndex idx) := by
  unfold Kernel.TraceIn
  rw [ms_dec]
  apply traceInList_append
  · apply traceInList_append
    · apply traceInList_append
      · apply traceInList_of_forall
        intro st hst s'
        simp [sourceKernel] at hst
        rcases hst with rfl | rfl | rfl | rfl | rfl <;> simp [Stmt.TraceIn, Op.SafeIn]
      · intro t1 h1
        obtain ⟨-, hp, hb, hh, hk, hn, hd⟩ := tok_prefix2 idx s t1 h1
        exact ms_mid dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
          sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN G0 G1 idx t1 hp hb hh hk hn hd
    · intro _ _
      apply traceInList_of_forall
      intro st hst s'
      simp [sourceKernel] at hst
      subst hst
      simp [Stmt.TraceIn, Op.SafeIn.eq_def]
  · -- the output tail
    intro t ht
    rw [List.append_assoc] at ht
    obtain ⟨t1, h1, hrest⟩ := stepStmts.append_some_iff.mp ht
    have hk := keeps_stmts tokX _ t1 t (by rfl) hrest
    obtain ⟨-, -, hb, hh, -, -, hd⟩ := tok_prefix2 idx s t1 h1
    have r1 := (hk.2.2.2.2 "cur_batch" (by simp [tokX]) .nat []).trans hb
    have r2 := (hk.2.2.2.2 "cur_head" (by simp [tokX]) .nat []).trans hh
    have r3 := (hk.2.2.2.2 "offs_d" (by simp [tokX]) .nat [BD]).trans hd
    conv => arg 2; simp [sourceKernel]
    refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun u1 hu1 => ?_
    obtain ⟨v1, hv1, rfl⟩ := assign_inv hu1
    refine Stmt.TraceInList.cons_intro (by simp [Stmt.TraceIn, Op.SafeIn]) fun u2 hu2 => ?_
    obtain ⟨v2, hv2, rfl⟩ := assign_inv hu2
    simp [evalOp, r1, r2, r3] at hv1
    subst hv1
    simp [evalOp] at hv2
    subst hv2
    apply Stmt.TraceInList.cons_intro _ (fun _ _ => Stmt.TraceInList.nil_intro)
    simp [Stmt.TraceIn, MemAccess.SafeIn, MaskOpt.SafeIn, Op.SafeIn, MemAccess.ActiveIn,
      memAccessActiveIn, Op.PointerAddressesIn, evalOp, Tile.ptrAdd, NumericDType.add,
      NumericDType.mul]
    intro a _ _
    exact Or.inr ⟨rfl, a.val, a.isLt, rfl⟩

/-- Row `token_attn_mistral`, index map: two start states that agree on the
cells `msCells idx` (the read footprint `msReads` and the output footprint
`tokFoot`) and on registers, program ids, grid sizes and the undefined channel
make program `idx` fail in both or end in states that again agree on these
cells. Structural only; no floating-point value is claimed. -/
theorem token_attn_mistral_indexMap (dtype : FloatDType)
    (Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen : RegionName)
    (sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN G0 G1 : Nat)
    (idx : GridIndex (grid2D G0 G1)) (s₁ s₂ : BlockState)
    (hag : s₁.AgreeOn (msCells Prob V Out Req_to_tokens B_req_idx B_Seqlen B_Att_Start_Loc B_Att_Seqlen
      sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv BD idx) s₂) :
    OptionRel (BlockState.AgreeOn (msCells Prob V Out Req_to_tokens B_req_idx
        B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv BD idx))
      (exec (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
        sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel (s₁.withGridIndex idx))
      (exec (sourceKernel dtype Prob V Out Req_to_tokens B_req_idx B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen
        sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN).toAlgKernel (s₂.withGridIndex idx)) :=
  exec_agreeIn _ _ _ _ (token_attn_mistral_traceIn dtype Prob V Out Req_to_tokens B_req_idx
    B_Start_Loc B_Seqlen B_Att_Start_Loc B_Att_Seqlen sbr sbl sbas sbal srb srs sph spb svb svh svd so sh sd kv sw BD BN G0 G1
    idx s₁)
    (agreeOn_withGridIndex hag idx)

end Mistral

/-! ## Witnesses

The footprints are not empty and separate programs where the kernel does: at
`sbl = sbal = 1`, program `(1, ·)` reads `B_Seqlen` and `B_Att_Seqlen` cell 1
and program `(0, ·)` does not; at `kv = 1`, `stride_vh = 4`, `stride_vd = 1`,
`BLOCK_DMODEL = 4`, `stride_vbs = 8`, head 1 reads `V` cell 4 but not `V`
cell 1, which head 0 reads. -/

theorem witness_reads :
    rvReads "P" "V" "R" "Rq" "St" "L" 1 1 1 8 1 16 1 8 4 1 1 4 1 1 "L" 1 ∧
      ¬ rvReads "P" "V" "R" "Rq" "St" "L" 1 1 1 8 1 16 1 8 4 1 1 4 0 1 "L" 1 ∧
      rvReads "P" "V" "R" "Rq" "St" "L" 1 1 1 8 1 16 1 8 4 1 1 4 0 1 "V" 4 ∧
      ¬ rvReads "P" "V" "R" "Rq" "St" "L" 1 1 1 8 1 16 1 8 4 1 1 4 0 1 "V" 1 ∧
      rvReads "P" "V" "R" "Rq" "St" "L" 1 1 1 8 1 16 1 8 4 1 1 4 0 0 "V" 1 ∧
      msReads "P" "V" "R" "Rq" "L" "As" "Al" 1 1 1 1 8 1 16 1 8 4 1 1 4 1 1 "Al" 1 ∧
      ¬ msReads "P" "V" "R" "Rq" "L" "As" "Al" 1 1 1 1 8 1 16 1 8 4 1 1 4 0 1 "Al" 1 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [rvReads]
  · simp [rvReads, tokLoopReads]
  · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 0, 0, by decide, rfl⟩))))
  · simp [rvReads, tokLoopReads]
    intro j hj v
    omega
  · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, 1, 0, by decide, rfl⟩))))
  · simp [msReads]
  · simp [msReads, tokLoopReads]

/-! ## Audits -/

#axiomsClean tok_prefix2

#axiomsClean rv_mid

#axiomsClean token_attn_reduceV_traceIn

#axiomsClean token_attn_reduceV_indexMap

#axiomsClean ms_mid

#axiomsClean token_attn_mistral_traceIn

#axiomsClean token_attn_mistral_indexMap

#axiomsClean witness_reads

/--
info: Trust assumptions used by tok_prefix2:
  none
-/
#guard_msgs in
#print_trust_assumptions tok_prefix2

/--
info: Trust assumptions used by rv_mid:
  none
-/
#guard_msgs in
#print_trust_assumptions rv_mid

/--
info: Trust assumptions used by token_attn_reduceV_traceIn:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_reduceV_traceIn

/--
info: Trust assumptions used by token_attn_reduceV_indexMap:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_reduceV_indexMap

/--
info: Trust assumptions used by ms_mid:
  none
-/
#guard_msgs in
#print_trust_assumptions ms_mid

/--
info: Trust assumptions used by token_attn_mistral_traceIn:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_mistral_traceIn

/--
info: Trust assumptions used by token_attn_mistral_indexMap:
  none
-/
#guard_msgs in
#print_trust_assumptions token_attn_mistral_indexMap

/--
info: Trust assumptions used by witness_reads:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_reads

#print axioms token_attn_reduceV_indexMap
#print axioms token_attn_mistral_indexMap

end VeriTile.Bench.Equiv.Examples.StructuralAttnReads2
