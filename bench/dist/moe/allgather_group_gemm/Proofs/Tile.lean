import bench.dist.moe.allgather_group_gemm.Proofs.Consumer

/-! One CTA tile of the quoted fixed `allgather_group_gemm` consumer (K-M.11, #190, step 1c
and step 2 as named premises): the code before the barrier (fixed listing 571–580) loads the
routing tables and sets the registers that `post_run` assumes, and the two code segments of
the CTA together store `expected` into the C cell of every slot of the CTA's tile.

Owner decisions of 2026-12-10 on questions 1–3, as the statement carries them:
* `Gathered` (question 1, option (a)): a named premise, drafted as a registry row like A15
  for the D6 sign package.
* `KTileDivides` (question 2, option (b1)): the fixed dispatcher's host check establishes it
  (`KTileDivides.of_hostCheck`); it stays a hypothesis here until the host launch is modelled.
* `RoutingTables` (question 3, option (a)): a named premise. Only the consumer is proved; the
  routing kernels `calc_sorted_gather_index_kernel` and `threadblock_swizzle_ag_moe_kernel`
  are unproved (follow-up #1446). `tile_instance` is the non-vacuous instance.

The composition across the barrier site itself is left to a later step (after #1411). -/

namespace VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-- An int32 table entry as the consumer's unmasked loads read it. -/
def tbl (s : BlockState) (r : RegionName) (o : Nat) : Int := s.readMemValue .int r o

/-- The code before the barrier (fixed listing 571–580). -/
def preStmts (a sorted experts tiled : RegionName) (BM BN BK TOPK : Nat) (M N sam sak : Int) :
    List Stmt :=
  [.assign .int [] "tiled_m"
     (.load .int (.region (Region.cast tiled) (Op.ref .int [] "pid_m").castIntToNat) .none),
   .assign .int [BM] "offs_token_id"
     (.add .int .scalarL (.mul .int .nil (.ref .int [] "tiled_m") (Op.constNat BM).castNatToInt)
       (Op.arange BM).castNatToInt),
   .assign .int [BM] "offs_token"
     (.load .int (.region (Region.cast sorted) (Op.ref .int [BM] "offs_token_id").castIntToNat) .none),
   .assign .bool [BM] "token_mask"
     (.boolAnd Broadcast.nil.consSame (.lt .int .scalarR (.ref .int [BM] "offs_token") (.constInt M))
       (.ge .int .scalarR (.ref .int [BM] "offs_token") (.constInt 0))),
   .assign .nat [BK] "offs_k" (.arange BK),
   .assign .ptr [BM, BK] "a_ptrs"
     (.ptrAdd .scalarL (.ptrBase a)
       (Op.add .int Broadcast.nil.consL.consR
         (.mul .int .scalarR
           (Op.truncDiv .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token"))
             (.intRequire (.ne .int .nil (Op.constNat TOPK).castNatToInt (.constInt 0)) (Op.constNat TOPK).castNatToInt)) (.constInt sam))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
           (.constInt sak))).castIntToNat),
   .assign .int [BN] "offs_bn"
     (Op.truncMod .scalarR
       (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (.constInt (BN : Int)))
         (Op.arange BN).castNatToInt) (.intRequire (.ne .int .nil (.constInt N) (.constInt 0)) (.constInt N))),
   .assign .int [] "offs_be"
     (.load .int (.region (Region.cast experts) (Op.ref .int [] "pid_m").castIntToNat) .none)]

/-- The quoted consumer's code before the barrier is `preStmts`. -/
theorem source_pre (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK GSM TOPK : Nat) (M N K sam sak sbe sbk sbn scm scn : Int) :
    guarded (Fixed.kernel a b c bar sorted experts tiled segS segE ntiles BM BN BK GSM TOPK
      M N K sam sak sbe sbk sbn scm scn) 0 = preStmts a sorted experts tiled BM BN BK TOPK M N sam sak := by
  rfl


/-- The registers the code before the barrier writes. -/
def preRegs : List RegName :=
  ["tiled_m", "offs_token_id", "offs_token", "token_mask", "offs_k", "a_ptrs", "offs_bn", "offs_be"]

/-- `offs_token` of tile `pm`: lane `i` holds `sorted_token_ids[tiled_m[pm] * BLOCK_SIZE_M + i]`. -/
def tokTile (s : BlockState) (sorted tiled : RegionName) (BM pm : Nat) : Tile .int [BM] :=
  ⟨fun x => tbl s sorted ((tbl s tiled pm).toNat * BM + x.1.val)⟩

/-- `token_mask = (offs_token < M) & (offs_token >= 0)` (fixed listing 574). -/
noncomputable def maskTile {BM : Nat} (M : Nat) (tok : Tile .int [BM]) : Tile .bool [BM] :=
  ⟨fun x => decide (tok.data x < (M : Int)) && decide (tok.data x ≥ 0)⟩

theorem maskTile_true {BM M : Nat} (tok : Tile .int [BM]) (i : Fin BM) :
    (maskTile M tok).data (i, PUnit.unit) = Bool.true ↔
      0 ≤ tok.data (i, PUnit.unit) ∧ tok.data (i, PUnit.unit) < M := by
  simp only [maskTile, Bool.and_eq_true, decide_eq_true_eq, ge_iff_le]
  exact And.comm

theorem intCast_tdiv (m n : Nat) : Int.tdiv (m : Int) (n : Int) = ((m / n : Nat) : Int) := rfl

theorem intCast_tmod (m n : Nat) : Int.tmod (m : Int) (n : Int) = ((m % n : Nat) : Int) := rfl

/-- Running the code before the barrier (fixed listing 571–580) from a CTA view whose
`pid_m` and `pid_n` registers hold `pm` and `pn`: it loads the routing tables and sets
exactly the registers `post_run` assumes. The table entry is nonnegative and both divisors are positive. Memory and the
undefined values are unchanged. -/
theorem pre_run (sp : BlockState) (a sorted experts tiled : RegionName)
    (BM BN BK TOPK M N sam sak pm pn : Nat)
    (hpm : sp.regs .int [] "pid_m" = some (Tile.scalar (pm : Int)))
    (hpn : sp.regs .int [] "pid_n" = some (Tile.scalar (pn : Int)))
    (htile : 0 ≤ tbl sp tiled pm) (hTop : 0 < TOPK) (hN : 0 < N) :
    ∃ s', stepStmts (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) sp = some s' ∧
      s'.mem = sp.mem ∧ s'.undef = sp.undef ∧
      (∀ d sh nm, nm ∉ preRegs → s'.regs d sh nm = sp.regs d sh nm) ∧
      s'.regs .int [] "offs_be" = some (Tile.scalar (tbl sp experts pm)) ∧
      s'.regs .nat [BK] "offs_k" = some (Tile.vec fun i => i.val) ∧
      s'.regs .int [BN] "offs_bn" = some ⟨fun x => (((pn * BN + x.1.val) % N : Nat) : Int)⟩ ∧
      s'.regs .int [BM] "offs_token" = some (tokTile sp sorted tiled BM pm) ∧
      s'.regs .bool [BM] "token_mask" = some (maskTile M (tokTile sp sorted tiled BM pm)) ∧
      ∃ aP : Tile .ptr [BM, BK], s'.regs .ptr [BM, BK] "a_ptrs" = some aP ∧ (∀ x, (aP.data x).1 = a) ∧
        ∀ i (k : Fin BK), 0 ≤ (tokTile sp sorted tiled BM pm).data (i, PUnit.unit) →
          aP.data (i, k, PUnit.unit) =
            (a, ((tokTile sp sorted tiled BM pm).data (i, PUnit.unit)).toNat / TOPK * sam + k.val * sak) := by
  let tok := tokTile sp sorted tiled BM pm
  -- tiled_m (fixed listing 571)
  let s1 := sp.setReg "tiled_m" .int [] (Tile.scalar (tbl sp tiled pm))
  have h1 : stepStmt (.assign .int [] "tiled_m"
      (.load .int (.region (Region.cast tiled) (Op.ref .int [] "pid_m").castIntToNat) .none)) sp = some s1 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_load_region_none, ev_castIntToNat, evalOp_ref, hpm]
    rfl
  -- offs_token_id (fixed listing 572)
  let tid : Tile .int [BM] := ⟨fun x => tbl sp tiled pm * (BM : Int) + ((x.1 : Nat) : Int)⟩
  let s2 := s1.setReg "offs_token_id" .int [BM] tid
  have h2 : stepStmt (.assign .int [BM] "offs_token_id"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "tiled_m") (Op.constNat BM).castNatToInt)
        (Op.arange BM).castNatToInt)) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    simp only [evalOp_add, evalOp_mul, evalOp_ref, s1, BlockState.setReg_same, ev_castNatToInt,
      evalOp_constNat, evalOp_arange, Option.bind_eq_bind, Option.bind_some]
    rfl
  -- offs_token (fixed listing 573)
  let s3 := s2.setReg "offs_token" .int [BM] tok
  have h3 : stepStmt (.assign .int [BM] "offs_token"
      (.load .int (.region (Region.cast sorted) (Op.ref .int [BM] "offs_token_id").castIntToNat) .none)) s2 =
      some s3 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_load_region_none, ev_castIntToNat, evalOp_ref, BlockState.setReg_same]
    simp only [Option.bind_some]
    apply congrArg some
    apply Tile.ext
    intro x
    show s2.readMemValue .int _ ((tbl sp tiled pm * (BM : Int) + ((x.1 : Nat) : Int)).toNat) = tok.data x
    rw [toNat_eq (y := (tbl sp tiled pm).toNat * BM + x.1.val)
      (by push_cast; rw [Int.toNat_of_nonneg htile])]
    rfl
  -- token_mask (fixed listing 574)
  let s4 := s3.setReg "token_mask" .bool [BM] (maskTile M tok)
  have h4 : stepStmt (.assign .bool [BM] "token_mask"
      (.boolAnd Broadcast.nil.consSame (.lt .int .scalarR (.ref .int [BM] "offs_token") (.constInt M))
        (.ge .int .scalarR (.ref .int [BM] "offs_token") (.constInt 0)))) s3 = some s4 := by
    apply stepStmt_assign_eq_some
    simp only [ev_boolAnd, ev_lt, ev_ge, evalOp_ref, s3, BlockState.setReg_same, ev_constInt,
      Option.bind_eq_bind, Option.bind_some]
    rfl
  -- offs_k (fixed listing 576)
  let s5 := s4.setReg "offs_k" .nat [BK] (Tile.vec fun i => i.val)
  have h5 : stepStmt (.assign .nat [BK] "offs_k" (.arange BK)) s4 = some s5 :=
    stepStmt_assign_eq_some (evalOp_arange BK s4)
  -- a_ptrs (fixed listing 577)
  have htok5 : s5.regs .int [BM] "offs_token" = some tok := by
    simp (disch := decide) only [s5, s4, BlockState.setReg_ne_name, s3, BlockState.setReg_same]
  have hok5 : s5.regs .nat [BK] "offs_k" = some (Tile.vec fun i => i.val) := BlockState.setReg_same _ _ _ _ _
  let aP : Tile .ptr [BM, BK] := ⟨fun x =>
    (a, ((Int.tdiv (tok.data (x.1, PUnit.unit)) (TOPK : Int)) * (sam : Int) +
      ((x.2.1 : Nat) : Int) * (sak : Int)).toNat)⟩
  let s6 := s5.setReg "a_ptrs" .ptr [BM, BK] aP
  have hdiv := eval_truncDiv_of_eq (Broadcast.scalarR (n := BM) (r := [1]))
    (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) (.intRequire (.ne .int .nil (Op.constNat TOPK).castNatToInt (.constInt 0)) (Op.constNat TOPK).castNatToInt) s5
    _ _ ((ev_expand_col (.ref .int [BM] "offs_token") s5).trans (by rw [evalOp_ref, htok5]; rfl))
    (eval_checked_divisor hTop (by rw [ev_castNatToInt, evalOp_constNat]; rfl))
  have h6 : stepStmt (.assign .ptr [BM, BK] "a_ptrs"
      (.ptrAdd .scalarL (.ptrBase a)
        (Op.add .int Broadcast.nil.consL.consR
          (.mul .int .scalarR
            (Op.truncDiv .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token"))
              (.intRequire (.ne .int .nil (Op.constNat TOPK).castNatToInt (.constInt 0)) (Op.constNat TOPK).castNatToInt)) (.constInt sam))
          (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
            (.constInt sak))).castIntToNat)) s5 = some s6 := by
    apply stepStmt_assign_eq_some
    simp only [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, hdiv,
      ev_cni_row, ev_expand_row, evalOp_expandDim, evalOp_ref, hok5, ev_constInt, Option.bind_eq_bind,
      Option.bind_some]
    apply congrArg some
    apply Tile.ext
    intro x
    show (Region.cast a, 0 + _) = _
    rw [Nat.zero_add]
    rfl
  -- offs_bn (fixed listing 579)
  let bn : Tile .int [BN] := ⟨fun x => (((pn * BN + x.1.val) % N : Nat) : Int)⟩
  let s7 := s6.setReg "offs_bn" .int [BN] bn
  have hpn6 : s6.regs .int [] "pid_n" = some (Tile.scalar (pn : Int)) := by
    simp (disch := decide) only [s6, s5, s4, s3, s2, s1, BlockState.setReg_ne_name, hpn]
  have hmod := eval_truncMod_of_eq (Broadcast.scalarR (n := BN) (r := []))
    (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (.constInt (BN : Int)))
      (Op.arange BN).castNatToInt) (.intRequire (.ne .int .nil (.constInt (N : Int)) (.constInt 0)) (.constInt (N : Int))) s6
    ⟨fun x => (pn : Int) * (BN : Int) + ((x.1 : Nat) : Int)⟩ (Tile.scalar (N : Int))
    (by simp only [evalOp_add, evalOp_mul, evalOp_ref, hpn6, ev_castNatToInt, ev_constInt,
          evalOp_arange, Option.bind_eq_bind, Option.bind_some]; rfl)
    (eval_checked_divisor hN (ev_constInt _ _))
  have h7 : stepStmt (.assign .int [BN] "offs_bn"
      (Op.truncMod .scalarR
        (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (.constInt (BN : Int)))
          (Op.arange BN).castNatToInt) (.intRequire (.ne .int .nil (.constInt N) (.constInt 0)) (.constInt N)))) s6 = some s7 := by
    apply stepStmt_assign_eq_some
    rw [hmod]
    apply congrArg some
    apply Tile.ext
    intro x
    show Int.tmod ((pn : Int) * (BN : Int) + ((x.1 : Nat) : Int)) (N : Int) = bn.data x
    rw [show (pn : Int) * (BN : Int) + ((x.1 : Nat) : Int) = ((pn * BN + x.1.val : Nat) : Int) by push_cast; rfl]
    rfl
  -- offs_be (fixed listing 580)
  let s8 := s7.setReg "offs_be" .int [] (Tile.scalar (tbl sp experts pm))
  have hpm7 : s7.regs .int [] "pid_m" = some (Tile.scalar (pm : Int)) := by
    simp (disch := decide) only [s7, s6, s5, s4, s3, s2, s1, BlockState.setReg_ne_name, hpm]
  have h8 : stepStmt (.assign .int [] "offs_be"
      (.load .int (.region (Region.cast experts) (Op.ref .int [] "pid_m").castIntToNat) .none)) s7 = some s8 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_load_region_none, ev_castIntToNat, evalOp_ref, hpm7]
    rfl
  refine ⟨s8, ?_, rfl, rfl, ?_, BlockState.setReg_same _ _ _ _ _, ?_, ?_, ?_, ?_, ⟨aP, ?_, fun _ => rfl, ?_⟩⟩
  · exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans ((stepStmts.cons_some h3).trans
      ((stepStmts.cons_some h4).trans ((stepStmts.cons_some h5).trans ((stepStmts.cons_some h6).trans
      ((stepStmts.cons_some h7).trans ((stepStmts.cons_some h8).trans stepStmts.nil)))))))
  · intro d sh nm hnm
    have ne : ∀ x ∈ preRegs, nm ≠ x := fun x hx h => hnm (h ▸ hx)
    simp (disch := exact ne _ (by simp [preRegs])) only [s8, s7, s6, s5, s4, s3, s2, s1,
      BlockState.setReg_ne_name]
  · simp (disch := decide) only [s8, s7, s6, s5, BlockState.setReg_ne_name, BlockState.setReg_same]
  · simp (disch := decide) only [s8, s7, BlockState.setReg_ne_name, BlockState.setReg_same] <;> rfl
  · simp (disch := decide) only [s8, s7, s6, s5, s4, s3, BlockState.setReg_ne_name, BlockState.setReg_same] <;> rfl
  · simp (disch := decide) only [s8, s7, s6, s5, s4, BlockState.setReg_ne_name, BlockState.setReg_same] <;> rfl
  · simp (disch := decide) only [s8, s7, s6, BlockState.setReg_ne_name, BlockState.setReg_same]
  · intro i k hi
    obtain ⟨n, hn⟩ := Int.eq_ofNat_of_zero_le hi
    show (a, ((Int.tdiv (tok.data (i, PUnit.unit)) (TOPK : Int)) * (sam : Int) +
      ((k : Nat) : Int) * (sak : Int)).toNat) = _
    simp only [tok] at hn ⊢
    rw [hn, Int.toNat_natCast, intCast_tdiv,
      toNat_eq (y := n / TOPK * sam + k.val * sak) (by push_cast; rfl)]


/-! ## Distinct cells within the tile -/

/-- Distinct (slot, column) pairs with columns `< N` have distinct C offsets under the named
host premise `COutLayout`. -/
theorem cell_inj {N scm scn t t' n n' : Nat} (hl : COutLayout N scm scn) (hn : n < N) (hn' : n' < N)
    (h : t' * scm + n' * scn = t * scm + n * scn) : t' = t ∧ n' = n := by
  obtain ⟨hpos, hle⟩ := hl
  have hlt : ∀ m, m < N → m * scn < scm := fun m hm =>
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hm hpos) hle
  have hd : ∀ u v, v < scm → (u * scm + v) / scm = u ∧ (u * scm + v) % scm = v := by
    intro u v hv
    have hs : 0 < scm := by omega
    refine ⟨?_, ?_⟩
    · rw [Nat.add_comm, Nat.add_mul_div_right _ _ hs, Nat.div_eq_of_lt hv, Nat.zero_add]
    · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hv]
  obtain ⟨a1, a2⟩ := hd t' (n' * scn) (hlt n' hn')
  obtain ⟨b1, b2⟩ := hd t (n * scn) (hlt n hn)
  rw [h] at a1 a2
  exact ⟨a1.symm.trans b1, Nat.eq_of_mul_eq_mul_right hpos (a2.symm.trans b2)⟩

/-- Under `RoutingTables`, two lanes of one running tile that hold the same valid slot are
the same lane. -/
theorem routing_lane_unique {M BM ntp nbm : Nat} {tiledM sortedIds expertIds : Nat → Int}
    {expertOf : Nat → Nat} (h : RoutingTables M BM ntp nbm tiledM sortedIds expertIds expertOf)
    {pm i i' t : Nat} (hpm : pm < ntp) (hi : i < BM) (hi' : i' < BM) (ht : t < M)
    (h1 : sortedIds ((tiledM pm).toNat * BM + i) = t) (h2 : sortedIds ((tiledM pm).toNat * BM + i') = t) :
    i' = i := by
  obtain ⟨p, _, hu⟩ := h.cover t ht
  exact congrArg Prod.snd ((hu (pm, i') ⟨hpm, hi', h2⟩).trans (hu (pm, i) ⟨hpm, hi, h1⟩).symm)

/-! ## One CTA tile -/

/-- Steps 1c and 2 (named premises). For every CTA whose `pid_m`, `pid_n` registers hold a
running tile `pm < ntiles_pad` and a column block `pn`, and all block sizes: the code before
the barrier (fixed listing 571–580) and the code after it (583–599), run as the CTA's two
segments, store `expected` into the C cell `t * stride_cm + n * stride_cn` of every slot `t`
that a lane of tile `pm` holds and every column `n = pn * BLOCK_SIZE_N + j < N`, and change no
other cell. The named premises are `Gathered` (owner question 1 (a)), `KTileDivides`
(question 2 (b1), established by the dispatcher's host check), `RoutingTables` (question 3 (a);
the two routing kernels are unproved, #1446) and the host premise `COutLayout`. The
composition across the CTA barrier site between the two segments is a later step. -/
theorem consumer_tile (σ : DistState) (cta : Cta) (g : Shape)
    (a b c sorted experts tiled : RegionName)
    (BM BN N sam sak sbe sbk sbn scm scn pm pn ntilesPad numBlockM : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (hpm : (σ.view (.cta cta)).regs .int [] "pid_m" = some (Tile.scalar (pm : Int)))
    (hpn : (σ.view (.cta cta)).regs .int [] "pid_n" = some (Tile.scalar (pn : Int)))
    (hrun : pm < ntilesPad)
    (hroute : RoutingTables g.M BM ntilesPad numBlockM (tbl (σ.view (.cta cta)) tiled)
      (tbl (σ.view (.cta cta)) sorted) (tbl (σ.view (.cta cta)) experts) expertOf)
    (hlayout : COutLayout N scm scn) (hK : g.K + g.bk ≤ 2147483648)
    (hgather : Gathered g x r (bufOf (σ.view (.cta cta)) a sam sak)) (hdiv : KTileDivides g) (hN : 0 < N) :
    ∃ σ1 σ2,
      (Segment.ofStmts (.cta cta)
        (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σ = some σ1 ∧
      (Segment.ofStmts (.cta cta)
        (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).run σ1 = some σ2 ∧
      (∀ r' o, (∀ (i : Fin BM) (j : Fin BN) (t : Fin g.M),
          tbl (σ.view (.cta cta)) sorted ((tbl (σ.view (.cta cta)) tiled pm).toNat * BM + i.val) = t.val →
          pn * BN + j.val < N → ¬ (r' = c ∧ o = t.val * scm + (pn * BN + j.val) * scn)) →
        (σ2.view (.cta cta)).mem r' o = (σ.view (.cta cta)).mem r' o) ∧
      (∀ (i : Fin BM) (j : Fin BN) (t : Fin g.M),
        tbl (σ.view (.cta cta)) sorted ((tbl (σ.view (.cta cta)) tiled pm).toNat * BM + i.val) = t.val →
        pn * BN + j.val < N →
        (σ2.view (.cta cta)).mem c (t.val * scm + (pn * BN + j.val) * scn) =
          MemCell.of .fp16 (some (expected g x r (wOf (σ.view (.cta cta)) b sbe sbk sbn) expertOf t
            (pn * BN + j.val)))) := by
  obtain ⟨s1, hpre, hmem1, -, hfr1, hbe1, hok1, hbn1, htok1, htm1, aP, haPr1, -, haP1⟩ :=
    pre_run (σ.view (.cta cta)) a sorted experts tiled BM BN g.bk g.topk g.M N sam sak pm pn hpm hpn
      (hroute.tiled_nonneg pm hrun) g.posTopk hN
  have hv1 := DistState.view_setView_after_stepStmts (c := cta) rfl σ _ hpre
  have hbe : s1.regs .int [] "offs_be" =
      some (Tile.scalar (((tbl (σ.view (.cta cta)) experts pm).toNat : Nat) : Int)) := by
    rw [hbe1, Int.toNat_of_nonneg (hroute.expert_nonneg pm hrun)]
  obtain ⟨s2, hpost, hframe, hlane, -, -⟩ := post_run s1 a b c BM BN g.bk g.K N sam sak sbe sbk sbn scm scn
    (tbl (σ.view (.cta cta)) experts pm).toNat pn
    (fun i => ((tokTile (σ.view (.cta cta)) sorted tiled BM pm).data (i, PUnit.unit)).toNat / g.topk)
    (fun j => (pn * BN + j.val) % N) (maskTile g.M (tokTile (σ.view (.cta cta)) sorted tiled BM pm))
    (tokTile (σ.view (.cta cta)) sorted tiled BM pm) aP hbe hok1 hbn1 haPr1
    (fun i k hi => haP1 i k ((maskTile_true _ i).mp hi).1) htm1 htok1
    ((hfr1 _ _ _ (by simp [preRegs])).trans hpn) hK g.posBk
  have hv2 := DistState.view_setView_after_stepStmts (c := cta) rfl (σ.setView (.cta cta) s1) _
    (by rw [hv1]; exact hpost)
  have hmv : memVal s1 = memVal (σ.view (.cta cta)) := memVal_congr hmem1
  refine ⟨σ.setView (.cta cta) s1, (σ.setView (.cta cta) s1).setView (.cta cta) s2,
    by rw [Segment.ofStmts_run_view, hpre]; rfl, by rw [Segment.ofStmts_run_view, hv1, hpost]; rfl, ?_, ?_⟩
  · intro r' o hno
    rw [hv2]
    refine (hframe r' o fun i j hi hj => ?_).trans (by rw [hmem1])
    obtain ⟨h0, hM⟩ := (maskTile_true _ i).mp hi
    obtain ⟨t, ht⟩ := Int.eq_ofNat_of_zero_le h0
    have htM : t < g.M := by rw [ht] at hM; exact Int.ofNat_lt.mp hM
    rintro ⟨hr, ho⟩
    refine hno i j ⟨t, htM⟩ ht hj ⟨hr, ho.trans ?_⟩
    simp only [cOff, ht]
    exact toNat_eq (by push_cast; ring)
  · intro i j t ht hj
    have hti : (tokTile (σ.view (.cta cta)) sorted tiled BM pm).data (i, PUnit.unit) = (t.val : Int) := ht
    have hvalid : (maskTile g.M (tokTile (σ.view (.cta cta)) sorted tiled BM pm)).data (i, PUnit.unit) =
        Bool.true :=
      (maskTile_true _ i).mpr ⟨by rw [hti]; exact Int.natCast_nonneg _, by rw [hti]; exact Int.ofNat_lt.mpr t.isLt⟩
    have hcell : cOff (tokTile (σ.view (.cta cta)) sorted tiled BM pm) scm scn pn i j =
        t.val * scm + (pn * BN + j.val) * scn := by
      simp only [cOff, hti]
      exact toNat_eq (by push_cast; ring)
    have huniq : ∀ (i' : Fin BM) (j' : Fin BN),
        (maskTile g.M (tokTile (σ.view (.cta cta)) sorted tiled BM pm)).data (i', PUnit.unit) = Bool.true →
        pn * BN + j'.val < N →
        cOff (tokTile (σ.view (.cta cta)) sorted tiled BM pm) scm scn pn i' j' =
          cOff (tokTile (σ.view (.cta cta)) sorted tiled BM pm) scm scn pn i j → i' = i ∧ j' = j := by
      intro i' j' hi' hj' heq
      obtain ⟨h0, _⟩ := (maskTile_true _ i').mp hi'
      obtain ⟨t', ht'⟩ := Int.eq_ofNat_of_zero_le h0
      have hcell' : cOff (tokTile (σ.view (.cta cta)) sorted tiled BM pm) scm scn pn i' j' =
          t' * scm + (pn * BN + j'.val) * scn := by
        simp only [cOff, ht']
        exact toNat_eq (by push_cast; ring)
      rw [hcell, hcell'] at heq
      obtain ⟨htt, hnn⟩ := cell_inj hlayout hj hj' heq
      subst htt
      exact ⟨Fin.ext (routing_lane_unique hroute hrun i.isLt i'.isLt t.isLt ht ht'), Fin.ext (by omega)⟩
    have hrow : ((tokTile (σ.view (.cta cta)) sorted tiled BM pm).data (i, PUnit.unit)).toNat = t.val := by
      rw [hti, Int.toNat_natCast]
    have hexp : expertOf t.val = (tbl (σ.view (.cta cta)) experts pm).toNat :=
      hroute.expert pm hrun i.val i.isLt t.val t.isLt ht
    have hbuf : bufOf s1 a sam sak = bufOf (σ.view (.cta cta)) a sam sak := by
      unfold bufOf; rw [hmv]
    have hw : wOf s1 b sbe sbk sbn = wOf (σ.view (.cta cta)) b sbe sbk sbn := by
      unfold wOf; rw [hmv]
    rw [hv2, ← hcell, hlane i j hvalid hj huniq]
    simp only [hrow, Nat.mod_eq_of_lt hj]
    rw [laneSum_eq_laneValue s1 g a b sam sak sbe sbk sbn _ t.val (pn * BN + j.val), hbuf, hw, ← hexp,
      laneValue_eq_expected g x r _ expertOf _ _ hgather hdiv t _]

#axiomsClean pre_run
#axiomsClean consumer_tile
#print_trust_assumptions consumer_tile

/-! ## Non-vacuous instance: two tiles routed through the tables -/

/-- Every buffer is the allgather of the shards it is cut into. -/
theorem gathered_of_buf (g : Shape) (r : Fin g.w) (buf : Nat → Nat → ℝ) :
    Gathered g (fun q ik => buf (finProdFinEquiv (q, ik.1)).val ik.2.val) r buf := by
  intro row k
  obtain ⟨⟨q, i⟩, rfl⟩ := finProdFinEquiv.surjective row
  rw [allGather_apply]

def tiledR : RegionName := ⟨"tiled_m"⟩
def sortedR : RegionName := ⟨"sorted_token_ids"⟩
def expertsR : RegionName := ⟨"expert_ids"⟩

/-- CTA state for tile 1 of the Lane fixture's geometry (`BLOCK_SIZE_M = 1`, two tiles):
`tiled_m = [0, 1]`, `sorted_token_ids = [0, 1]`, `expert_ids = [0, 0]`, `pid_m = 1`,
`pid_n = 0`. All other cells keep the default contents. -/
def tileState : BlockState :=
  (({ (default : BlockState) with
      mem := fun r o => if (r = tiledR ∨ r = sortedR) ∧ o = 1 then MemCell.of .int 1 else MemCell.real 0 }
    : BlockState).setReg "pid_m" .int [] (Tile.scalar 1)).setReg "pid_n" .int [] (Tile.scalar 0)

theorem tbl_tileState (r : RegionName) (o : Nat) :
    tbl tileState r o = if (r = tiledR ∨ r = sortedR) ∧ o = 1 then 1 else 0 := by
  unfold tbl
  by_cases h : (r = tiledR ∨ r = sortedR) ∧ o = 1
  · rw [if_pos h]
    show (match (if (r = tiledR ∨ r = sortedR) ∧ o = 1 then MemCell.of .int 1 else MemCell.real 0).readAs .int with
      | some v => v | none => 0) = 1
    rw [if_pos h, MemCell.readAs_of_same]
  · rw [if_neg h]
    show (match (if (r = tiledR ∨ r = sortedR) ∧ o = 1 then MemCell.of .int 1 else MemCell.real 0).readAs .int with
      | some v => v | none => 0) = 0
    rw [if_neg h]
    rfl

theorem view_tileState : (DistState.single tileState).view (.cta ⟨0, []⟩) = tileState := by
  rw [DistState.view_eq_subView]
  exact DistState.block_single tileState [] (by funext n; cases n <;> rfl)

theorem tileState_routing :
    RoutingTables fixture.M 1 2 2 (tbl tileState tiledR) (tbl tileState sortedR) (tbl tileState expertsR)
      (fun _ => 0) := by
  have hts : tiledR ≠ sortedR := by decide
  have hte : expertsR ≠ tiledR ∧ expertsR ≠ sortedR := by decide
  refine ⟨le_rfl, fun pm _ => ?_, fun pm _ => ?_, fun pm _ i _ t _ _ => ?_, fun t ht => ?_⟩
  · rw [tbl_tileState]; split_ifs <;> decide
  · rw [tbl_tileState]; split_ifs <;> decide
  · rw [tbl_tileState, if_neg (by simp [hte.1, hte.2])]; rfl
  · have hM : fixture.M = 2 := rfl
    rw [hM] at ht
    refine ⟨(t, 0), ⟨by simp; omega, by simp, ?_⟩, ?_⟩
    · simp only [tbl_tileState]
      interval_cases t <;> simp [hts]
    · rintro ⟨p1, p2⟩ ⟨h1, h2, h3⟩
      simp only at h1 h2 h3
      have hp2 : p2 = 0 := by omega
      subst hp2
      simp only [tbl_tileState] at h3
      interval_cases p1 <;> interval_cases t <;> simp_all [hts]

/-- Non-vacuous instance of `consumer_tile`: tile 1 of two holds slot 1, the peer PE's token.
All premises are discharged; the C cell of slot 1 (offset 1) stores `expected` for slot 1. -/
theorem tile_instance :
    ∃ σ1 σ2,
      (Segment.ofStmts (.cta ⟨0, []⟩)
        (preStmts ⟨"a"⟩ sortedR expertsR tiledR 1 1 1 1 2 1 1 1)).run (DistState.single tileState) = some σ1 ∧
      (Segment.ofStmts (.cta ⟨0, []⟩) (postStmts ⟨"b"⟩ ⟨"c"⟩ 1 1 1 1 1 1 1 1 1 1 1)).run σ1 = some σ2 ∧
      (σ2.view (.cta ⟨0, []⟩)).mem ⟨"c"⟩ 1 =
        MemCell.of .fp16 (some (expected fixture
          (fun q ik => bufOf tileState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0
          (wOf tileState ⟨"b"⟩ 1 1 1) (fun _ => 0) peerSlot 0)) := by
  have hv := view_tileState
  obtain ⟨σ1, σ2, h1, h2, -, hlane⟩ := consumer_tile (DistState.single tileState) ⟨0, []⟩ fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR 1 1 1 1 1 1 1 1 1 1 1 0 2 2
    (fun q ik => bufOf tileState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0 (fun _ => 0)
    (by rw [hv]; simp [tileState]) (by rw [hv]; simp [tileState]) (by decide) (by rw [hv]; exact tileState_routing)
    ⟨by decide, by decide⟩ (by decide) (by rw [hv]; exact gathered_of_buf _ _ _)
    (show fixture.bk ∣ fixture.K by decide) (by decide)
  refine ⟨σ1, σ2, h1, h2, ?_⟩
  have := hlane 0 0 peerSlot (by rw [hv, tbl_tileState, tbl_tileState]; rfl) (by decide)
  rw [hv] at this
  exact this

#axiomsClean tile_instance
#axiomsClean KTileDivides.of_hostCheck

end VeriTile.Bench.MoeAGGroupGemm.Consumer
