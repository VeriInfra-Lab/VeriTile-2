import bench.dist.moe.allgather_group_gemm.Proofs.Tile
import bench.dist.tutorials.T07.Proofs.GroupedIndex

/-! The grid of the quoted fixed `allgather_group_gemm` consumer (K-M.11, #190, step 3):
`swizzle_2d` (fixed listing 521–528, called at 566) is a bijection from the launched program
ids onto the tile grid, a CTA whose `pid_m` is not a running tile returns early (568–569), and
the stores of distinct CTAs are disjoint and together cover every output cell. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## `swizzle_2d` -/

/-- `swizzle_2d(tile_id, num_pid_m, num_pid_n, GROUP_SIZE_M)` (fixed listing 521–528) in
natural numbers. It is the grouped ordering `T07.Grouped.coords` that T07 proves bijective. -/
def swizzle (nbm nbn G pid : Nat) : Nat × Nat :=
  let group := pid / (G * nbn)
  let size := min (nbm - group * G) G
  (group * G + pid % size, pid % (G * nbn) / size)

theorem swizzle_eq_coords (nbm nbn G pid : Nat) :
    swizzle nbm nbn G pid = T07.Grouped.coords nbm nbn G pid := rfl

/-- `swizzle_2d` maps the `num_block_m * num_block_n` program ids bijectively onto the tile
grid `Fin num_block_m × Fin num_block_n`, for `GROUP_SIZE_M > 0` and `num_block_n > 0`
(including a shortened last group). -/
theorem swizzle_perm {nbm nbn G : Nat} (hn : 0 < nbn) (hg : 0 < G) :
    ∃ perm : Fin (nbm * nbn) ≃ Fin nbm × Fin nbn, ∀ pid,
      ((perm pid).1.val, (perm pid).2.val) = swizzle nbm nbn G pid :=
  T07.Grouped.permutation hn hg

/-! ## The top code (fixed listing 559–569) -/

/-- The register the lowered early return branches on: `not (pid_m >= ntiles_pad)`. -/
def topCond : RegName := "__triton_dist_control_16_condition"

/-- The code before the early return (fixed listing 559–566), as the frontend lowers it: the
helper `swizzle_2d` is inlined with fresh `vt_helper_*` registers, `//` and `%` on integers are
the truncating `Op.truncDiv` and `Op.truncMod`, and `min` is a `where`. The last statement
computes the branch condition of the early return (568–569). -/
def topStmts (ntiles : RegionName) (BN G : Nat) (N : Int) : List Stmt :=
  [.assign .nat [] "pid" (.programId 0),
   .assign .int [] "ntiles_pad" (.load .int (.region (Region.cast ntiles) (.constNat 0)) .none),
   .assign .int [] "num_block_n" (Op.truncDiv .nil
      (.add .int .nil (.constInt N) (.sub .int .nil (Op.constNat BN).castNatToInt (.constInt 1)))
      (Op.constNat BN).castNatToInt),
   .assign .nat [] "npid" (.numPrograms 0),
   .assign .int [] "num_block_m"
     (Op.truncDiv .nil (Op.ref .nat [] "npid").castNatToInt
        (.intRequire (.ne .int .nil (.ref .int [] "num_block_n") (.constInt 0)) (.ref .int [] "num_block_n"))),
   .assign .nat [] "vt_helper_0" (.ref .nat [] "pid"),
   .assign .int [] "vt_helper_1" (.ref .int [] "num_block_m"),
   .assign .int [] "vt_helper_2" (.ref .int [] "num_block_n"),
   .assign .int [] "vt_helper_3" (.mul .int .nil (Op.constNat G).castNatToInt (.ref .int [] "vt_helper_2")),
   .assign .int [] "vt_helper_4"
     (Op.truncDiv .nil (Op.ref .nat [] "vt_helper_0").castNatToInt
        (.intRequire (.ne .int .nil (.ref .int [] "vt_helper_3") (.constInt 0)) (.ref .int [] "vt_helper_3"))),
   .assign .int [] "vt_helper_5" (.mul .int .nil (.ref .int [] "vt_helper_4") (Op.constNat G).castNatToInt),
   .assign .int [] "vt_helper_6" (.where
      (.lt .int .nil (.sub .int .nil (.ref .int [] "vt_helper_1") (.ref .int [] "vt_helper_5"))
        (Op.constNat G).castNatToInt)
      (.sub .int .nil (.ref .int [] "vt_helper_1") (.ref .int [] "vt_helper_5")) (Op.constNat G).castNatToInt),
   .assign .int [] "vt_helper_7" (.add .int .nil (.ref .int [] "vt_helper_5")
      (Op.truncMod .nil (Op.ref .nat [] "vt_helper_0").castNatToInt
        (.intRequire (.ne .int .nil (.ref .int [] "vt_helper_6") (.constInt 0)) (.ref .int [] "vt_helper_6")))),
   .assign .int [] "vt_helper_8" (Op.truncDiv .nil
      (Op.truncMod .nil (Op.ref .nat [] "vt_helper_0").castNatToInt
        (.intRequire (.ne .int .nil (.ref .int [] "vt_helper_3") (.constInt 0)) (.ref .int [] "vt_helper_3")))
      (.intRequire (.ne .int .nil (.ref .int [] "vt_helper_6") (.constInt 0)) (.ref .int [] "vt_helper_6"))),
   .assign .int [] "pid_m" (.ref .int [] "vt_helper_7"),
   .assign .int [] "pid_n" (.ref .int [] "vt_helper_8"),
   .assign .bool [] topCond (.boolNot (.ge .int .nil (.ref .int [] "pid_m") (.ref .int [] "ntiles_pad")))]

/-- The quoted consumer lowers to the top code followed by one branch on `topCond` whose
else branch is empty: a CTA whose condition is false runs nothing more (the early return,
fixed listing 568–569). The then branch is the guarded code that `source_pre` and
`source_post` read. -/
theorem source_top (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK GSM TOPK : Nat) (M N K sam sak sbe sbk sbn scm scn : Int) :
    ∃ nodes, (Fixed.kernel a b c bar sorted experts tiled segS segE ntiles BM BN BK GSM TOPK
      M N K sam sak sbe sbk sbn scm scn).nodes = [.code (topStmts ntiles BN GSM N), .branch topCond nodes []] :=
  ⟨_, rfl⟩

theorem ev_boolNot {sh : TileShape} (x : Op .bool sh) (s : BlockState) :
    evalOp (.boolNot x) s = (evalOp x s).bind fun v => some (Tile.uop (fun b : Bool => !b) v) := by
  rw [evalOp] <;> rfl

/-- The lowered `min(num_pid_m - first_pid_m, GROUP_SIZE_M)` (a `where`) on naturals. -/
theorem where_min (a f G : Nat) (hf : f ≤ a) :
    (if decide ((a : Int) - (f : Int) < (G : Int)) = Bool.true then (a : Int) - (f : Int) else (G : Int)) =
      ((min (a - f) G : Nat) : Int) := by
  by_cases hc : (a : Int) - (f : Int) < (G : Int)
  · have h1 : a - f ≤ G := by omega
    rw [decide_eq_true hc, if_pos rfl, Nat.min_eq_left h1]
    omega
  · have h1 : G ≤ a - f := by omega
    rw [decide_eq_false hc, if_neg (by simp), Nat.min_eq_right h1]

theorem not_ge_int (a b : Int) : (!ComparableDType.int.ge a b) = decide (a < b) := by
  show (!decide (a ≥ b)) = decide (a < b)
  by_cases h : a < b
  · rw [decide_eq_true h, decide_eq_false (by omega)]; rfl
  · rw [decide_eq_false h, decide_eq_true (by omega)]; rfl

/-- Running the top code (fixed listing 559–569) from a CTA view with program id `pid` in a
grid of `num_block_m * cdiv(N, BLOCK_SIZE_N)` programs: `pid_m`, `pid_n` hold
`swizzle_2d(pid, …)`, and the early-return condition holds exactly when `pid_m` is below the
`ntiles_pad` the CTA loads. Memory and undefined values are unchanged. -/
theorem top_run (sp : BlockState) (ntiles : RegionName) (BN G N nbm pid : Nat)
    (hN : 0 < N) (hBN : 0 < BN) (hG : 0 < G)
    (hpid : sp.pids 0 = pid) (hnp : sp.numPids 0 = nbm * ((N + BN - 1) / BN))
    (hlt : pid < nbm * ((N + BN - 1) / BN)) :
    ∃ s', stepStmts (topStmts ntiles BN G N) sp = some s' ∧ s'.mem = sp.mem ∧ s'.undef = sp.undef ∧
      s'.regs .int [] "pid_m" = some (Tile.scalar ((swizzle nbm ((N + BN - 1) / BN) G pid).1 : Int)) ∧
      s'.regs .int [] "pid_n" = some (Tile.scalar ((swizzle nbm ((N + BN - 1) / BN) G pid).2 : Int)) ∧
      s'.regs .bool [] topCond =
        some (Tile.scalar (decide (((swizzle nbm ((N + BN - 1) / BN) G pid).1 : Int) < tbl sp ntiles 0))) := by
  have hnbn : 0 < (N + BN - 1) / BN := Nat.div_pos (by omega) hBN
  have hb := T07.Grouped.bounds (rows := nbm) hnbn hG hlt
  dsimp only [T07.Grouped.firstRow] at hb
  have hfirst := hb.1
  obtain ⟨nbn, hn⟩ : ∃ k, (N + BN - 1) / BN = k := ⟨_, rfl⟩
  rw [hn] at hnp hlt hfirst hnbn ⊢
  have hnbm : nbm * nbn / nbn = nbm := Nat.mul_div_cancel _ hnbn
  let span := G * nbn
  let first := pid / span * G
  let size := min (nbm - first) G
  have spanPos : 0 < span := Nat.mul_pos hG hnbn
  have sizePos : 0 < size := lt_min (Nat.sub_pos_of_lt hfirst) hG
  let ntp := tbl sp ntiles 0
  let s1 := sp.setReg "pid" .nat [] (Tile.scalar pid)
  let s2 := s1.setReg "ntiles_pad" .int [] (Tile.scalar ntp)
  let s3 := s2.setReg "num_block_n" .int [] (Tile.scalar (nbn : Int))
  let s4 := s3.setReg "npid" .nat [] (Tile.scalar (nbm * nbn))
  let s5 := s4.setReg "num_block_m" .int [] (Tile.scalar (nbm : Int))
  let s6 := s5.setReg "vt_helper_0" .nat [] (Tile.scalar pid)
  let s7 := s6.setReg "vt_helper_1" .int [] (Tile.scalar (nbm : Int))
  let s8 := s7.setReg "vt_helper_2" .int [] (Tile.scalar (nbn : Int))
  let s9 := s8.setReg "vt_helper_3" .int [] (Tile.scalar (span : Int))
  let s10 := s9.setReg "vt_helper_4" .int [] (Tile.scalar ((pid / span : Nat) : Int))
  let s11 := s10.setReg "vt_helper_5" .int [] (Tile.scalar (first : Int))
  let s12 := s11.setReg "vt_helper_6" .int [] (Tile.scalar (size : Int))
  let s13 := s12.setReg "vt_helper_7" .int [] (Tile.scalar ((first + pid % size : Nat) : Int))
  let s14 := s13.setReg "vt_helper_8" .int [] (Tile.scalar ((pid % span / size : Nat) : Int))
  let s15 := s14.setReg "pid_m" .int [] (Tile.scalar ((first + pid % size : Nat) : Int))
  let s16 := s15.setReg "pid_n" .int [] (Tile.scalar ((pid % span / size : Nat) : Int))
  let s17 := s16.setReg topCond .bool [] (Tile.scalar (!ComparableDType.int.ge ((first + pid % size : Nat) : Int) ntp))
  have h1 : stepStmt (.assign .nat [] "pid" (.programId 0)) sp = some s1 :=
    stepStmt_assign_eq_some (by rw [evalOp_programId, hpid])
  have h2 : stepStmt (.assign .int [] "ntiles_pad"
      (.load .int (.region (Region.cast ntiles) (.constNat 0)) .none)) s1 = some s2 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_load_region_none, evalOp_constNat]
    rfl
  have h3 : stepStmt (.assign .int [] "num_block_n" (Op.truncDiv .nil
      (.add .int .nil (.constInt (N : Int)) (.sub .int .nil (Op.constNat BN).castNatToInt (.constInt 1)))
      (Op.constNat BN).castNatToInt)) s2 = some s3 := by
    apply stepStmt_assign_eq_some
    rw [eval_truncDiv_of_eq .nil _ _ s2 (Tile.scalar ((N + BN - 1 : Nat) : Int)) (Tile.scalar (BN : Int))
      (by
        simp only [evalOp_add, evalOp_sub, ev_constInt, ev_castNatToInt, evalOp_constNat,
          Option.bind_eq_bind, Option.bind_some]
        apply congrArg some
        apply Tile.ext
        intro i
        show (N : Int) + ((BN : Int) - 1) = ((N + BN - 1 : Nat) : Int)
        omega)
      (by rw [ev_castNatToInt, evalOp_constNat]; rfl)]
    show some (Tile.scalar (dtype := .int) (((N + BN - 1) / BN : Nat) : Int)) = _
    rw [hn]
  have h4 : stepStmt (.assign .nat [] "npid" (.numPrograms 0)) s3 = some s4 :=
    stepStmt_assign_eq_some (by rw [evalOp_numPrograms]; exact congrArg (some ∘ Tile.scalar) hnp)
  have h5 : stepStmt (.assign .int [] "num_block_m"
      (Op.truncDiv .nil (Op.ref .nat [] "npid").castNatToInt
        (.intRequire (.ne .int .nil (.ref .int [] "num_block_n") (.constInt 0)) (.ref .int [] "num_block_n")))) s4 = some s5 := by
    apply stepStmt_assign_eq_some
    rw [eval_truncDiv_of_eq .nil _ _ s4 (Tile.scalar ((nbm * nbn : Nat) : Int)) (Tile.scalar (nbn : Int))
      (by
        rw [ev_castNatToInt, evalOp_ref]
        simp (disch := decide) only [s4, BlockState.setReg_same, Option.bind_some] <;> rfl)
      (eval_checked_divisor hnbn (by
        rw [evalOp_ref]
        simp (disch := decide) only [s4, s3, BlockState.setReg_ne_name, BlockState.setReg_same]))]
    show some (Tile.scalar (dtype := .int) ((nbm * nbn / nbn : Nat) : Int)) = _
    rw [hnbm]
  have h6 : stepStmt (.assign .nat [] "vt_helper_0" (.ref .nat [] "pid")) s5 = some s6 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref]
    simp (disch := decide) only [s5, s4, s3, s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
  have h7 : stepStmt (.assign .int [] "vt_helper_1" (.ref .int [] "num_block_m")) s6 = some s7 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref]
    simp (disch := decide) only [s6, s5, BlockState.setReg_ne_name, BlockState.setReg_same]
  have h8 : stepStmt (.assign .int [] "vt_helper_2" (.ref .int [] "num_block_n")) s7 = some s8 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref]
    simp (disch := decide) only [s7, s6, s5, s4, s3, BlockState.setReg_ne_name, BlockState.setReg_same]
  have h9 : stepStmt (.assign .int [] "vt_helper_3"
      (.mul .int .nil (Op.constNat G).castNatToInt (.ref .int [] "vt_helper_2"))) s8 = some s9 := by
    apply stepStmt_assign_eq_some
    simp (disch := decide) only [evalOp_mul, ev_castNatToInt, evalOp_constNat, evalOp_ref, s8,
      BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
    rfl
  have h0_9 : s9.regs .nat [] "vt_helper_0" = some (Tile.scalar pid) := by
    simp (disch := decide) only [s9, s8, s7, s6, BlockState.setReg_ne_name, BlockState.setReg_same]
  have h3_9 : s9.regs .int [] "vt_helper_3" = some (Tile.scalar (span : Int)) := BlockState.setReg_same _ _ _ _ _
  have h10 : stepStmt (.assign .int [] "vt_helper_4"
      (Op.truncDiv .nil (Op.ref .nat [] "vt_helper_0").castNatToInt
        (.intRequire (.ne .int .nil (.ref .int [] "vt_helper_3") (.constInt 0)) (.ref .int [] "vt_helper_3")))) s9 = some s10 := by
    apply stepStmt_assign_eq_some
    rw [eval_truncDiv_of_eq .nil _ _ s9 (Tile.scalar (pid : Int)) (Tile.scalar (span : Int))
      (by rw [ev_castNatToInt, evalOp_ref, h0_9]; rfl) (eval_checked_divisor spanPos (by rw [evalOp_ref, h3_9]))]
    rfl
  have h11 : stepStmt (.assign .int [] "vt_helper_5"
      (.mul .int .nil (.ref .int [] "vt_helper_4") (Op.constNat G).castNatToInt)) s10 = some s11 := by
    apply stepStmt_assign_eq_some
    simp (disch := decide) only [evalOp_mul, ev_castNatToInt, evalOp_constNat, evalOp_ref, s10,
      BlockState.setReg_same, Option.bind_eq_bind, Option.bind_some]
    rfl
  have h12 : stepStmt (.assign .int [] "vt_helper_6" (.where
      (.lt .int .nil (.sub .int .nil (.ref .int [] "vt_helper_1") (.ref .int [] "vt_helper_5"))
        (Op.constNat G).castNatToInt)
      (.sub .int .nil (.ref .int [] "vt_helper_1") (.ref .int [] "vt_helper_5")) (Op.constNat G).castNatToInt))
      s11 = some s12 := by
    apply stepStmt_assign_eq_some
    simp (disch := decide) only [evalOp_where, ev_lt, evalOp_sub, ev_castNatToInt, evalOp_constNat, evalOp_ref,
      s11, s10, s9, s8, s7, BlockState.setReg_ne_name, BlockState.setReg_same, Option.bind_eq_bind,
      Option.bind_some]
    apply congrArg some
    apply Tile.ext
    intro i
    show (if ComparableDType.int.lt ((nbm : Int) - (first : Int)) (G : Int) = Bool.true then
      (nbm : Int) - (first : Int) else (G : Int)) = ((min (nbm - first) G : Nat) : Int)
    exact where_min nbm first G (Nat.le_of_lt hfirst)
  have h0_12 : s12.regs .nat [] "vt_helper_0" = some (Tile.scalar pid) := by
    simp (disch := decide) only [s12, s11, s10, h0_9, BlockState.setReg_ne_name]
  have h6_12 : s12.regs .int [] "vt_helper_6" = some (Tile.scalar (size : Int)) := BlockState.setReg_same _ _ _ _ _
  have h13 : stepStmt (.assign .int [] "vt_helper_7" (.add .int .nil (.ref .int [] "vt_helper_5")
      (Op.truncMod .nil (Op.ref .nat [] "vt_helper_0").castNatToInt
        (.intRequire (.ne .int .nil (.ref .int [] "vt_helper_6") (.constInt 0)) (.ref .int [] "vt_helper_6"))))) s12 = some s13 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_add, eval_truncMod_of_eq .nil _ _ s12 (Tile.scalar (pid : Int)) (Tile.scalar (size : Int))
      (by rw [ev_castNatToInt, evalOp_ref, h0_12]; rfl) (eval_checked_divisor sizePos (by rw [evalOp_ref, h6_12])), evalOp_ref]
    simp (disch := decide) only [s12, s11, BlockState.setReg_ne_name, BlockState.setReg_same,
      Option.bind_eq_bind, Option.bind_some]
    rfl
  have h0_13 : s13.regs .nat [] "vt_helper_0" = some (Tile.scalar pid) := by
    simp (disch := decide) only [s13, h0_12, BlockState.setReg_ne_name]
  have h3_13 : s13.regs .int [] "vt_helper_3" = some (Tile.scalar (span : Int)) := by
    simp (disch := decide) only [s13, s12, s11, s10, h3_9, BlockState.setReg_ne_name]
  have h6_13 : s13.regs .int [] "vt_helper_6" = some (Tile.scalar (size : Int)) := by
    simp (disch := decide) only [s13, h6_12, BlockState.setReg_ne_name]
  have h14 : stepStmt (.assign .int [] "vt_helper_8" (Op.truncDiv .nil
      (Op.truncMod .nil (Op.ref .nat [] "vt_helper_0").castNatToInt
        (.intRequire (.ne .int .nil (.ref .int [] "vt_helper_3") (.constInt 0)) (.ref .int [] "vt_helper_3")))
      (.intRequire (.ne .int .nil (.ref .int [] "vt_helper_6") (.constInt 0)) (.ref .int [] "vt_helper_6")))) s13 = some s14 := by
    apply stepStmt_assign_eq_some
    rw [eval_truncDiv_of_eq .nil _ _ s13 (Tile.scalar ((pid % span : Nat) : Int)) (Tile.scalar (size : Int))
      (by
        rw [eval_truncMod_of_eq .nil _ _ s13 (Tile.scalar (pid : Int)) (Tile.scalar (span : Int))
          (by rw [ev_castNatToInt, evalOp_ref, h0_13]; rfl) (eval_checked_divisor spanPos (by rw [evalOp_ref, h3_13]))]
        rfl)
      (eval_checked_divisor sizePos (by rw [evalOp_ref, h6_13]))]
    rfl
  have h15 : stepStmt (.assign .int [] "pid_m" (.ref .int [] "vt_helper_7")) s14 = some s15 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref]
    simp (disch := decide) only [s14, s13, BlockState.setReg_ne_name, BlockState.setReg_same]
  have h16 : stepStmt (.assign .int [] "pid_n" (.ref .int [] "vt_helper_8")) s15 = some s16 := by
    apply stepStmt_assign_eq_some
    rw [evalOp_ref]
    simp (disch := decide) only [s15, s14, BlockState.setReg_ne_name, BlockState.setReg_same]
  have h17 : stepStmt (.assign .bool [] topCond
      (.boolNot (.ge .int .nil (.ref .int [] "pid_m") (.ref .int [] "ntiles_pad")))) s16 = some s17 := by
    apply stepStmt_assign_eq_some
    simp (disch := decide) only [ev_boolNot, ev_ge, evalOp_ref, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7,
      s6, s5, s4, s3, s2, BlockState.setReg_ne_name, BlockState.setReg_same, Option.bind_eq_bind,
      Option.bind_some]
    rfl
  refine ⟨s17, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans ((stepStmts.cons_some h3).trans
      ((stepStmts.cons_some h4).trans ((stepStmts.cons_some h5).trans ((stepStmts.cons_some h6).trans
      ((stepStmts.cons_some h7).trans ((stepStmts.cons_some h8).trans ((stepStmts.cons_some h9).trans
      ((stepStmts.cons_some h10).trans ((stepStmts.cons_some h11).trans ((stepStmts.cons_some h12).trans
      ((stepStmts.cons_some h13).trans ((stepStmts.cons_some h14).trans ((stepStmts.cons_some h15).trans
      ((stepStmts.cons_some h16).trans ((stepStmts.cons_some h17).trans stepStmts.nil))))))))))))))))
  · funext r o
    simp only [s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg_mem]
  · funext r o
    simp only [s17, s16, s15, s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, BlockState.setReg_undef]
  · simp (disch := decide) only [s17, s16, BlockState.setReg_ne_name, BlockState.setReg_same]
    rfl
  · simp (disch := decide) only [s17, BlockState.setReg_ne_name, BlockState.setReg_same]
    rfl
  · simp (disch := decide) only [s17, BlockState.setReg_same]
    rw [not_ge_int]
    rfl

/-! ## Stores of one CTA -/

/-- The C cells that the CTA at tile `pm` and column block `pn` stores, read off the routing
tables: none if `pm` is not a running tile (the early return, fixed listing 568–569), else
`t * stride_cm + (pn * BLOCK_SIZE_N + j) * stride_cn` for every slot `t < M` that a lane of
tile `pm` holds and every column `pn * BLOCK_SIZE_N + j < N` (`c_mask`, 597–599). These are
exactly the cells `consumer_tile` writes. -/
def Stores (M BM BN N scm scn ntp : Nat) (tiledM sortedIds : Nat → Int) (pm pn o : Nat) : Prop :=
  pm < ntp ∧ ∃ i < BM, ∃ j < BN, ∃ t < M,
    sortedIds ((tiledM pm).toNat * BM + i) = t ∧ pn * BN + j < N ∧ o = t * scm + (pn * BN + j) * scn

theorem block_inj {B p p' j j' : Nat} (hj : j < B) (hj' : j' < B) (h : p' * B + j' = p * B + j) :
    p' = p := by
  have hB : 0 < B := by omega
  have e : ∀ q i, i < B → (q * B + i) / B = q := fun q i hi => by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hi, Nat.zero_add]
  rw [← e p' j' hj', h, e p j hj]

/-- Distinct CTAs store disjoint cells: a cell stored by the CTAs at `(pm, pn)` and
`(pm', pn')` determines its slot and column (`COutLayout`), the slot determines its tile
(`RoutingTables.cover`) and the column its column block. -/
theorem stores_disjoint {M BM BN N scm scn ntp nbm : Nat} {tiledM sortedIds expertIds : Nat → Int}
    {expertOf : Nat → Nat} (hr : RoutingTables M BM ntp nbm tiledM sortedIds expertIds expertOf)
    (hl : COutLayout N scm scn) {pm pn pm' pn' o : Nat}
    (h : Stores M BM BN N scm scn ntp tiledM sortedIds pm pn o)
    (h' : Stores M BM BN N scm scn ntp tiledM sortedIds pm' pn' o) : pm' = pm ∧ pn' = pn := by
  obtain ⟨hpm, i, hi, j, hj, t, ht, hs, hn, rfl⟩ := h
  obtain ⟨hpm', i', hi', j', hj', t', -, hs', hn', ho⟩ := h'
  obtain ⟨rfl, hnn⟩ := cell_inj hl hn hn' ho.symm
  obtain ⟨_, _, hu⟩ := hr.cover t' ht
  exact ⟨congrArg Prod.fst ((hu (pm', i') ⟨hpm', hi', hs'⟩).trans (hu (pm, i) ⟨hpm, hi, hs⟩).symm),
    block_inj hj hj' hnn⟩

/-- Every in-bounds output cell is stored by some CTA of the tile grid
`ntiles_pad ≤ num_block_m` by `cdiv(N, BLOCK_SIZE_N)`. -/
theorem stores_cover {M BM BN N scm scn ntp nbm : Nat} {tiledM sortedIds expertIds : Nat → Int}
    {expertOf : Nat → Nat} (hr : RoutingTables M BM ntp nbm tiledM sortedIds expertIds expertOf)
    (hBN : 0 < BN) {t n : Nat} (ht : t < M) (hn : n < N) :
    ∃ pm pn, pm < nbm ∧ pn < (N + BN - 1) / BN ∧
      Stores M BM BN N scm scn ntp tiledM sortedIds pm pn (t * scm + n * scn) := by
  obtain ⟨⟨pm, i⟩, ⟨hpm, hi, hs⟩, -⟩ := hr.cover t ht
  refine ⟨pm, n / BN, lt_of_lt_of_le hpm hr.pad_le, ?_, hpm, i, hi, n % BN, Nat.mod_lt _ hBN, t, ht,
    hs, by rw [Nat.div_add_mod']; exact hn, by rw [Nat.div_add_mod']⟩
  apply Nat.lt_of_lt_of_le (Nat.lt_succ_self _)
  rw [Nat.le_div_iff_mul_le hBN, Nat.succ_mul]
  have := Nat.div_mul_le_self n BN
  omega

/-- Step 3, grid level. Launch `num_block_m * cdiv(N, BLOCK_SIZE_N)` programs (the fixed
dispatcher's grid, listing 454–455, with `num_block_m = cdiv(M, BLOCK_SIZE_M) +
num_experts - 1`) and give program `pid` the tile `swizzle_2d(pid, …)`. Under
`RoutingTables` and `COutLayout`, every in-bounds output cell `(t, n)` is stored by exactly
one program. Programs whose tile is not running store nothing (`Stores` requires
`pm < ntiles_pad`). -/
theorem grid_cell_unique {M BM BN N G scm scn ntp nbm : Nat} {tiledM sortedIds expertIds : Nat → Int}
    {expertOf : Nat → Nat} (hr : RoutingTables M BM ntp nbm tiledM sortedIds expertIds expertOf)
    (hl : COutLayout N scm scn) (hBN : 0 < BN) (hG : 0 < G) {t n : Nat} (ht : t < M) (hn : n < N) :
    ∃! pid : Fin (nbm * ((N + BN - 1) / BN)),
      Stores M BM BN N scm scn ntp tiledM sortedIds (swizzle nbm ((N + BN - 1) / BN) G pid).1
        (swizzle nbm ((N + BN - 1) / BN) G pid).2 (t * scm + n * scn) := by
  obtain ⟨pm, pn, hpm, hpn, hst⟩ := stores_cover (scm := scm) (scn := scn) hr hBN ht hn
  obtain ⟨perm, hperm⟩ := swizzle_perm (nbm := nbm) (lt_of_le_of_lt (Nat.zero_le _) hpn) hG
  have hco : ∀ pid : Fin (nbm * ((N + BN - 1) / BN)),
      swizzle nbm ((N + BN - 1) / BN) G pid = ((perm pid).1.val, (perm pid).2.val) :=
    fun pid => (hperm pid).symm
  refine ⟨perm.symm (⟨pm, hpm⟩, ⟨pn, hpn⟩), ?_, fun pid hpid => ?_⟩
  · simp only [hco, Equiv.apply_symm_apply]
    exact hst
  · dsimp only at hpid
    rw [hco] at hpid
    obtain ⟨h1, h2⟩ := stores_disjoint hr hl hst hpid
    rw [Equiv.eq_symm_apply]
    exact Prod.ext (Fin.ext h1) (Fin.ext h2)

#axiomsClean swizzle_perm
#axiomsClean top_run
#axiomsClean stores_disjoint
#axiomsClean stores_cover
#axiomsClean grid_cell_unique

/-! ## One CTA of the launch: top code, early return, tile -/

theorem tbl_congr {s t : BlockState} (h : s.mem = t.mem) : tbl s = tbl t := by
  cases s
  cases t
  simp only at h
  subst h
  rfl

theorem bufOf_congr {s t : BlockState} (h : s.mem = t.mem) (a : RegionName) (sam sak : Nat) :
    bufOf s a sam sak = bufOf t a sam sak := by
  unfold bufOf; rw [memVal_congr h]

theorem wOf_congr {s t : BlockState} (h : s.mem = t.mem) (b : RegionName) (sbe sbk sbn : Nat) :
    wOf s b sbe sbk sbn = wOf t b sbe sbk sbn := by
  unfold wOf; rw [memVal_congr h]

/-- Step 3, one CTA. Program `pid` of a grid of `num_block_m * cdiv(N, BLOCK_SIZE_N)`
programs runs the top code (fixed listing 559–569). Its tile is `(pm, pn) = swizzle_2d(pid, …)`.
The early-return condition is `pm < ntiles_pad`: if it fails, the lowered branch has an empty
else body (`source_top`) and the top code changes no memory; the memory statement for this case
follows when step 4 composes the branch. If it holds, the two code segments of `consumer_tile`
store `expected` into exactly the cells `Stores … pm pn` (tables read from the CTA's memory
before the launch, which the top code does not change) and leave every other cell unchanged.
The named premises are those of `consumer_tile`. -/
theorem consumer_cta (σ : DistState) (cta : Cta) (g : Shape)
    (a b c sorted experts tiled ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm pid ntp : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (hN : 0 < N) (hBN : 0 < BN) (hG : 0 < G)
    (hpid : (σ.view (.cta cta)).pids 0 = pid)
    (hnp : (σ.view (.cta cta)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hlt : pid < nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ.view (.cta cta)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ.view (.cta cta)) tiled)
      (tbl (σ.view (.cta cta)) sorted) (tbl (σ.view (.cta cta)) experts) expertOf)
    (hlayout : COutLayout N scm scn) (hK : g.K + g.bk ≤ 2147483648)
    (hgather : Gathered g x r (bufOf (σ.view (.cta cta)) a sam sak)) (hdiv : KTileDivides g) :
    ∃ σ0, (Segment.ofStmts (.cta cta) (topStmts ntiles BN G N)).run σ = some σ0 ∧
      (σ0.view (.cta cta)).mem = (σ.view (.cta cta)).mem ∧
      (σ0.view (.cta cta)).regs .bool [] topCond =
        some (Tile.scalar (decide ((swizzle nbm ((N + BN - 1) / BN) G pid).1 < ntp))) ∧
      ((swizzle nbm ((N + BN - 1) / BN) G pid).1 < ntp →
        ∃ σ1 σ2,
          (Segment.ofStmts (.cta cta)
            (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σ0 = some σ1 ∧
          (Segment.ofStmts (.cta cta)
            (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).run σ1 = some σ2 ∧
          (∀ r' o, ¬ (r' = c ∧ Stores g.M BM BN N scm scn ntp (tbl (σ.view (.cta cta)) tiled)
              (tbl (σ.view (.cta cta)) sorted) (swizzle nbm ((N + BN - 1) / BN) G pid).1
              (swizzle nbm ((N + BN - 1) / BN) G pid).2 o) →
            (σ2.view (.cta cta)).mem r' o = (σ.view (.cta cta)).mem r' o) ∧
          (∀ (i : Fin BM) (j : Fin BN) (t : Fin g.M),
            tbl (σ.view (.cta cta)) sorted
              ((tbl (σ.view (.cta cta)) tiled (swizzle nbm ((N + BN - 1) / BN) G pid).1).toNat * BM + i.val) = t.val →
            (swizzle nbm ((N + BN - 1) / BN) G pid).2 * BN + j.val < N →
            (σ2.view (.cta cta)).mem c (t.val * scm + ((swizzle nbm ((N + BN - 1) / BN) G pid).2 * BN + j.val) * scn) =
              MemCell.of .fp16 (some (expected g x r (wOf (σ.view (.cta cta)) b sbe sbk sbn) expertOf t
                ((swizzle nbm ((N + BN - 1) / BN) G pid).2 * BN + j.val))))) := by
  obtain ⟨s0, hrun0, hmem0, -, hpm0, hpn0, hcond0⟩ :=
    top_run (σ.view (.cta cta)) ntiles BN G N nbm pid hN hBN hG hpid hnp hlt
  have hv0 := DistState.view_setView_after_stepStmts (c := cta) rfl σ _ hrun0
  have hm : ((σ.setView (.cta cta) s0).view (.cta cta)).mem = (σ.view (.cta cta)).mem := by rw [hv0, hmem0]
  have htbl := tbl_congr hm
  refine ⟨σ.setView (.cta cta) s0, by rw [Segment.ofStmts_run_view, hrun0]; rfl, hm, ?_, fun hrunning => ?_⟩
  · rw [hv0, hcond0, hntp]
    simp only [Nat.cast_lt]
  · obtain ⟨σ1, σ2, h1, h2, hfr, hst⟩ := consumer_tile (σ.setView (.cta cta) s0) cta g a b c sorted experts
      tiled BM BN N sam sak sbe sbk sbn scm scn _ _ ntp nbm x r expertOf (by rw [hv0]; exact hpm0)
      (by rw [hv0]; exact hpn0) hrunning (by rw [htbl]; exact hroute) hlayout hK
      (by rw [bufOf_congr hm]; exact hgather) hdiv hN
    refine ⟨σ1, σ2, h1, h2, fun r' o hno => ?_, fun i j t ht hj => ?_⟩
    · refine (hfr r' o fun i j t ht hj hc => hno ⟨hc.1, hrunning, i, i.isLt, j, j.isLt, t, t.isLt, ?_, hj, hc.2⟩).trans
        (congrFun (congrFun hm r') o)
      rw [← htbl]; exact ht
    · have := hst i j t (by rw [htbl]; exact ht) hj
      rwa [wOf_congr hm] at this

/-! ## The launch's host premise (#190, step 4, first part) -/

/-- Named host premise of one fixed launch: what the statement needs from the fixed
dispatcher (fixed listing 436–486) beyond `Gathered` and `RoutingTables`.

Of `HostLaunch`'s fields, the host checks only `hostCheck`.

* `hostCheck` is checked by the host: `ctx.K % ctx.BLOCK_K != 0` raises before the launch
  (fixed listing 441, owner answer 2 (b1)). `KTileDivides.of_hostCheck` discharges
  `KTileDivides` from it.
* The other fields are not checked by the host. `posN`: `N_per_rank > 0`. `posBN`, `posG`:
  positive constexprs. `sizeBound`: `K + BLOCK_SIZE_K ≤ 2^31`, so the int32 loop bound and
  `K - k * BLOCK_SIZE_K` do not wrap. `layout`: `COutLayout` for `c`'s strides. It holds on
  the public entry `ag_group_gemm`, which allocates `c` with `torch.empty` (fixed listing
  418–422), so `c` is contiguous; only a caller-supplied `c` passed to the dispatcher directly
  is unchecked. The `repr` callback (fixed listing 489–516) raises unless one stride of each of
  `a`, `b`, `c` equals 1, when Triton calls it; that does not imply `COutLayout`.

Tensor shapes (`a.shape[1] == K`, `b.shape[1] == K`, `b.shape[2] == N`) enter through
`Gathered` and the buffer views `bufOf`, `wOf`; nonnegative strides enter as the natural-number
stride parameters.

Scope limit (int32 index arithmetic): the frontend lowers the pointer offsets (`offs_token //
TOP_K * stride_am`, `offs_be * stride_be`, `offs_token * stride_cm`, …) and the other integer
index arithmetic (`tiled_m * BLOCK_SIZE_M + arange`, `pid_n * BLOCK_SIZE_N`, the swizzle
helpers) as unbounded `Int`, while the compiled kernel computes them in int32. The statement
holds for the model; it says nothing about launches where any of these values exceeds
`2^31 - 1`. -/
structure HostLaunch (g : Shape) (BN G N scm scn : Nat) : Prop where
  hostCheck : ¬ g.K % g.bk ≠ 0
  posN : 0 < N
  posBN : 0 < BN
  posG : 0 < G
  sizeBound : g.K + g.bk ≤ 2147483648
  layout : COutLayout N scm scn

/-- Step 4, first part: `consumer_cta` for every program `pid` of the launch under the host
premise, with `KTileDivides` discharged by the host check (`KTileDivides.of_hostCheck`). The
remaining named premises are `Gathered` (owner answer 1 (a)) and `RoutingTables` (owner
answer 3 (a)). Together with `grid_cell_unique` (every in-bounds output cell is stored by
exactly one program), this is the launch's postcondition program by program. The all-schedules
argument (`SoundLaunch`, `DRF`, `ImplementsAll`, `Completes`) is `consumer_launch` in
`Launch.lean`, on the `pureGridLaunch` model with the barrier site erased; the composition
across the barrier site waits for #1411. -/
theorem launch_cta (σ : DistState) (cta : Cta) (g : Shape)
    (a b c sorted experts tiled ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm pid ntp : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (host : HostLaunch g BN G N scm scn)
    (hpid : (σ.view (.cta cta)).pids 0 = pid)
    (hnp : (σ.view (.cta cta)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hlt : pid < nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ.view (.cta cta)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ.view (.cta cta)) tiled)
      (tbl (σ.view (.cta cta)) sorted) (tbl (σ.view (.cta cta)) experts) expertOf)
    (hgather : Gathered g x r (bufOf (σ.view (.cta cta)) a sam sak)) :
    ∃ σ0, (Segment.ofStmts (.cta cta) (topStmts ntiles BN G N)).run σ = some σ0 ∧
      (σ0.view (.cta cta)).mem = (σ.view (.cta cta)).mem ∧
      (σ0.view (.cta cta)).regs .bool [] topCond =
        some (Tile.scalar (decide ((swizzle nbm ((N + BN - 1) / BN) G pid).1 < ntp))) ∧
      ((swizzle nbm ((N + BN - 1) / BN) G pid).1 < ntp →
        ∃ σ1 σ2,
          (Segment.ofStmts (.cta cta)
            (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run σ0 = some σ1 ∧
          (Segment.ofStmts (.cta cta)
            (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).run σ1 = some σ2 ∧
          (∀ r' o, ¬ (r' = c ∧ Stores g.M BM BN N scm scn ntp (tbl (σ.view (.cta cta)) tiled)
              (tbl (σ.view (.cta cta)) sorted) (swizzle nbm ((N + BN - 1) / BN) G pid).1
              (swizzle nbm ((N + BN - 1) / BN) G pid).2 o) →
            (σ2.view (.cta cta)).mem r' o = (σ.view (.cta cta)).mem r' o) ∧
          (∀ (i : Fin BM) (j : Fin BN) (t : Fin g.M),
            tbl (σ.view (.cta cta)) sorted
              ((tbl (σ.view (.cta cta)) tiled (swizzle nbm ((N + BN - 1) / BN) G pid).1).toNat * BM + i.val) = t.val →
            (swizzle nbm ((N + BN - 1) / BN) G pid).2 * BN + j.val < N →
            (σ2.view (.cta cta)).mem c (t.val * scm + ((swizzle nbm ((N + BN - 1) / BN) G pid).2 * BN + j.val) * scn) =
              MemCell.of .fp16 (some (expected g x r (wOf (σ.view (.cta cta)) b sbe sbk sbn) expertOf t
                ((swizzle nbm ((N + BN - 1) / BN) G pid).2 * BN + j.val))))) :=
  consumer_cta σ cta g a b c sorted experts tiled ntiles BM BN G N sam sak sbe sbk sbn scm scn nbm pid ntp
    x r expertOf host.posN host.posBN host.posG hpid hnp hlt hntp hroute host.layout host.sizeBound hgather
    (KTileDivides.of_hostCheck g host.hostCheck)

#axiomsClean consumer_cta
#axiomsClean launch_cta
#print_trust_assumptions launch_cta

/-! ## Non-vacuous instances -/

def ntilesR : RegionName := ⟨"ntiles_pad"⟩

/-- `tileState`'s tables with `ntiles_pad = 2` at offset 0. -/
def gridMem (r : RegionName) (o : Nat) : MemCell :=
  if r = ntilesR ∧ o = 0 then MemCell.of .int 2
  else if (r = tiledR ∨ r = sortedR) ∧ o = 1 then MemCell.of .int 1 else MemCell.real 0

/-- Program 1 of a grid of two programs (`num_block_m = 2`, `N = BLOCK_SIZE_N = 1`,
`GROUP_SIZE_M = 1`), on the Lane fixture's tables. No register is set: the top code computes
`pid_m = 1`, `pid_n = 0`. -/
def gridState : BlockState :=
  { (default : BlockState) with mem := gridMem, pids := DistState.programIds [1], numPids := fun _ => 2 }

theorem tbl_gridState (r : RegionName) (o : Nat) :
    tbl gridState r o = if r = ntilesR ∧ o = 0 then 2 else tbl tileState r o := by
  unfold tbl
  by_cases h : r = ntilesR ∧ o = 0
  · rw [if_pos h]
    show (match (gridMem r o).readAs .int with | some v => v | none => 0) = 2
    rw [gridMem, if_pos h, MemCell.readAs_of_same]
  · rw [if_neg h]
    show (match (gridMem r o).readAs .int with | some v => v | none => 0) =
      (match (if (r = tiledR ∨ r = sortedR) ∧ o = 1 then MemCell.of .int 1 else MemCell.real 0).readAs .int with
        | some v => v | none => 0)
    rw [gridMem, if_neg h]

theorem tbl_gridState_ne {r : RegionName} (h : r ≠ ntilesR) : tbl gridState r = tbl tileState r := by
  funext o
  rw [tbl_gridState, if_neg (fun hc => h hc.1)]

theorem view_gridState : (DistState.single gridState).view (.cta ⟨0, [1]⟩) = gridState := by
  rw [DistState.view_eq_subView]
  exact DistState.block_single gridState [1] rfl

/-- Non-vacuous instance of `launch_cta`: program 1 of two runs the top code, passes the early
return (`pid_m = 1 < ntiles_pad = 2`), and its tile stores `expected` for slot 1, the peer PE's
token, into C offset 1. Every premise is discharged, including the host check. `gridMem` holds
zeros in `a` and `b`, so `expected` is 0 here; the stored values are checked by `fixture_lane`. -/
theorem cta_instance :
    ∃ σ0, (Segment.ofStmts (.cta ⟨0, [1]⟩) (topStmts ntilesR 1 1 1)).run (DistState.single gridState) = some σ0 ∧
      (σ0.view (.cta ⟨0, [1]⟩)).regs .bool [] topCond = some (Tile.scalar Bool.true) ∧
      ∃ σ1 σ2,
        (Segment.ofStmts (.cta ⟨0, [1]⟩) (preStmts ⟨"a"⟩ sortedR expertsR tiledR 1 1 1 1 2 1 1 1)).run σ0 = some σ1 ∧
        (Segment.ofStmts (.cta ⟨0, [1]⟩) (postStmts ⟨"b"⟩ ⟨"c"⟩ 1 1 1 1 1 1 1 1 1 1 1)).run σ1 = some σ2 ∧
        (σ2.view (.cta ⟨0, [1]⟩)).mem ⟨"c"⟩ 1 =
          MemCell.of .fp16 (some (expected fixture
            (fun q ik => bufOf gridState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0
            (wOf gridState ⟨"b"⟩ 1 1 1) (fun _ => 0) peerSlot 0)) := by
  have hv := view_gridState
  have hs : tbl gridState sortedR = tbl tileState sortedR := tbl_gridState_ne (by decide)
  have ht : tbl gridState tiledR = tbl tileState tiledR := tbl_gridState_ne (by decide)
  have he : tbl gridState expertsR = tbl tileState expertsR := tbl_gridState_ne (by decide)
  obtain ⟨σ0, h0, -, hc, hrun⟩ := launch_cta (DistState.single gridState) ⟨0, [1]⟩ fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1 1 2 1 2
    (fun q ik => bufOf gridState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0 (fun _ => 0)
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
    (by rw [hv]; rfl) (by rw [hv]; rfl) (by decide)
    (by rw [hv, tbl_gridState, if_pos (⟨rfl, rfl⟩ : ntilesR = ntilesR ∧ 0 = 0)] <;> rfl)
    (by rw [hv, hs, ht, he]; exact tileState_routing)
    (by rw [hv]; exact gathered_of_buf _ _ _)
  refine ⟨σ0, h0, by rw [hc]; rfl, ?_⟩
  obtain ⟨σ1, σ2, h1, h2, -, hlane⟩ := hrun (by decide)
  refine ⟨σ1, σ2, h1, h2, ?_⟩
  have := hlane 0 0 peerSlot (by rw [hv, hs, ht, tbl_tileState, tbl_tileState]; rfl) (by decide)
  rw [hv] at this
  exact this

/-- Non-vacuous instance of `grid_cell_unique` on the same tables: slot 1, column 0 is stored by
exactly one of the two programs. -/
theorem grid_instance :
    ∃! pid : Fin (2 * ((1 + 1 - 1) / 1)),
      Stores fixture.M 1 1 1 1 1 2 (tbl tileState tiledR) (tbl tileState sortedR)
        (swizzle 2 ((1 + 1 - 1) / 1) 1 pid).1 (swizzle 2 ((1 + 1 - 1) / 1) 1 pid).2 (1 * 1 + 0 * 1) :=
  grid_cell_unique tileState_routing ⟨by decide, by decide⟩ (by decide) (by decide) (by decide) (by decide)

#axiomsClean cta_instance
#axiomsClean grid_instance

end VeriTile.Bench.MoeAGGroupGemm.Consumer
