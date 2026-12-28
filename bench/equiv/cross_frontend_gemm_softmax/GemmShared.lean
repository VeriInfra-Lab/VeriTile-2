import bench.equiv.cross_frontend_gemm_softmax.GemmEquiv
import VeriTile.TileLang.Exec.Gemm

/-! Unsigned (#2594). The quoted TileLang GEMM uses an indexed origin
opposite a whole tile for both loads and the final store. Compare its
shared-executor output with the existing A5.8 scheduled specification. -/
namespace VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.EraseGemm VeriTile.TileLang.Ops
open VeriTile.TileLang.Expr VeriTile.Triton VeriTile.Bench.Equiv.GemmParams
open VeriTile.TileLang.Exec.Gemm VeriTile.TileLang.EraseGemm.GemmTileConfig
open private tensorsAt runCta from VeriTile.TileLang.Exec.Cta
open private copyOperand originRanges from VeriTile.TileLang.Exec.Library
noncomputable section
set_option maxRecDepth 8000

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK
  from VeriTile.TileLang.DSL.Accepted in
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem specialized_accepted (m n k bm bn bk stages : Nat) :
    (tilelangGemmProgram m n k bm bn bk stages).accepted = Bool.true := by
  have ht : (tilelangGemmProgram m n k bm bn bk stages).tmaSourcesAccepted = Bool.true := by
    simp [Program.tmaSourcesAccepted, tilelangGemmProgram, tilelangGemmTemplate, checkProcedure, hasCopy]
  have hn := noncoherentLoadsAccepted_tileLang (tilelangGemmProgram m n k bm bn bk stages) rfl
  unfold Program.accepted
  rw [ht, hn]
  have a : staticOK .tileLang (.annotate `A (.list [.integer m,.integer k]) (.ident `T.float16)) = Bool.true := by
    simp [staticOK, valueOK]; exact ⟨rfl, rfl⟩
  have b : staticOK .tileLang (.annotate `B (.list [.integer k,.integer n]) (.ident `T.float16)) = Bool.true := by
    simp [staticOK, valueOK]; exact ⟨rfl, rfl⟩
  have c : staticOK .tileLang (.assign (.variable `C) (.call `T.empty
      [.pos (.list [.integer m,.integer n]), .pos (.ident `T.float16)])) = Bool.true := by
    simp [staticOK, valueOK, argOK]; exact ⟨rfl, rfl, rfl⟩
  have stop (as bs body) : staticOK .tileLang (.kernel as bs body) = Bool.false := by simp [staticOK]
  simp only [tilelangGemmProgram, tilelangGemmTemplate, directOK, Id.run, pure, bind,
    Option.bind, List.mapM, List.mapM.loop, List.reverse, List.reverseAux, a, b, c, stop,
    launchOK, statementOK, topAllocationOK, valueOK, argOK, indexOK, List.takeWhile,
    List.drop, List.length, List.filterMap, List.all, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, indexCallsEmpty, List.attach, List.attachWith, List.pmap, List.any,
    List.flatMap, List.map, assignedNames, Bool.and_true, Bool.true_and,
    Bool.or_false, Bool.not_false]
  with_unfolding_all rfl

private def matrix (name : String) (m n : Nat) : Region :=
  ⟨⟨.global 0, ⟨name⟩, 0⟩, denseAxes [m,n], .fp16, Bool.false⟩

private def point (n row col : Name) (bm bn : Nat) : Value :=
  .index n [.atIndex (.binary .mul (.ident row) (.integer bm)),
    .atIndex (.binary .mul (.ident col) (.integer bn))]

private theorem blockOrigin (names : List (Name × Scalar)) (n row col other : Name)
    (name : String) (m k bm bk i j : Nat) (tile : Region)
    (global : names.lookup n = some (.region (matrix name m k)))
    (hi : names.lookup row = some (.integer i)) (hj : names.lookup col = some (.integer j))
    (ht : names.lookup other = some (.region tile)) (hs : tile.extents = [bm,bk])
    (hr : (i+1)*bm ≤ m) (hc : (j+1)*bk ≤ k) :
    copySide .tileLang names (some (point n row col bm bk)) (some (.ident other)) =
      .ok ⟨⟨.global 0, ⟨name⟩, i*bm*k+j*bk⟩, [⟨bm,k⟩,⟨bk,1⟩], .fp16, Bool.false⟩ := by
  have h₁ : (i : Int)*bm + bm ≤ m := by
    rw [Nat.add_mul, Nat.one_mul] at hr
    exact_mod_cast hr
  have h₂ : (j : Int)*bk + bk ≤ k := by
    rw [Nat.add_mul, Nat.one_mul] at hc
    exact_mod_cast hc
  have hn₁ : 0 ≤ (i : Int)*bm := by positivity
  have hn₂ : 0 ≤ (j : Int)*bk := by positivity
  have hle₁ : (i : Int)*bm ≤ i*bm + (bm : Int) := by omega
  have hle₂ : (j : Int)*bk ≤ j*bk + (bk : Int) := by omega
  simp [show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl, point, copySide, copyOperand, originRanges,
    evalIndexInt, hi, hj, ht, global, hs,
    matrix, Region.select, denseAxes, List.forIn_cons, List.forIn_nil, h₁, h₂, hn₁, hn₂, hle₁, hle₂,
    pure, Except.pure, bind, Except.bind, Int.toNat_mul]

/-- The cross-front-end benchmark names the three globals and accumulator
by literal strings. The CTA scratch buffers keep the source binder names. -/
def gemmStorage : Name → String
  | `A => "A"
  | `B => "B"
  | `C => "C"
  | `C_local => "C_local"
  | n => n.toString

private def body (bm bn bk : Nat) : List Statement :=
  [.invoke `T.copy [.pos (point `A `by `k bm bk), .pos (.ident `A_shared)],
   .invoke `T.copy [.pos (point `B `k `bx bk bn), .pos (.ident `B_shared)],
   .invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]]

private def frame (R : RoundingModel) (m n k x y : Nat) (cfg : GemmTileConfig)
    (σ : DistState) : Frame :=
  ⟨σ, [(`C_local, .region cfg.accumC), (`B_shared, .region (cfg.namedB bName)),
       (`A_shared, .region (cfg.namedA aName)), (`bx, .integer x), (`by, .integer y),
       (`A, .region (matrix "A" m k)), (`B, .region (matrix "B" k n)), (`C, .region (matrix "C" m n))],
      [`C_local, `B_shared, `A_shared, `A, `B, `C, `bx, `by], some (.real R)⟩

private def allocs (bm bn bk : Nat) : List Allocation :=
  [⟨`A_shared, .shared (.list [.integer bm,.integer bk]) (.ident `T.float16)⟩,
   ⟨`B_shared, .shared (.list [.integer bk,.integer bn]) (.ident `T.float16)⟩,
   ⟨`C_local, .fragment (.list [.integer bm,.integer bn]) (.ident `T.float32)⟩]

set_option maxHeartbeats 2500000 in
/-- The shared CTA executor, using the benchmark's memory names, and the original
scheduled GEMM both succeed for any in-grid CTA on rank 0. The states agree
outside shared scratch and every output cell of this CTA has the specified value.
GemmConfig requires exact tiles, positive blocks and positive shapes. The static
ceildiv intermediates and stage count fit int32. -/
theorem gemm_execCta {sh : GemmShape} (cfg : GemmConfig sh) (R : RoundingModel)
    (x : Fin cfg.gridN) (y : Fin cfg.gridM)
    (sm : sh.M + cfg.blockM < 2^31) (sn : sh.N + cfg.blockN < 2^31)
    (sk : sh.K + cfg.blockK < 2^31) (ht : cfg.numStages < 2^31)
    (σ : DistState) (hr : 0 < σ.numRanks) :
    ∃ sched actual,
      execTileLangGemmCta R (tilelangGemmAt sh.M sh.N sh.K cfg.blockM cfg.blockN cfg.blockK
        cfg.numStages) x.val y.val σ = some sched ∧
      (tilelangGemmProgram sh.M sh.N sh.K cfg.blockM cfg.blockN cfg.blockK cfg.numStages).execCta
        R supportConservative ⟨0,[x.val,y.val]⟩ σ gemmStorage = .ok actual ∧
      AgreesOutsideShared ⟨0,[x.val,y.val]⟩ sched actual ∧
      ∀ i < cfg.blockM, ∀ j < cfg.blockN,
        actual.cell (addrC sh (y.val * cfg.blockM + i) (x.val * cfg.blockN + j)) =
          gemmSpecCell R sh σ (y.val * cfg.blockM + i) (x.val * cfg.blockN + j) := by
  let tc := cfg.tileConfig x.val y.val
  obtain ⟨sched, hp, _, _, _, read⟩ := cta_pipelined_spec cfg R x.val y.val σ
  have agree := tc.pipelinedGemmKernel_eq_serialGemmKernel R supportConservative
    supportConservative_versionInvariant cfg.numKTiles cfg.numStages σ
  change tc.runPipelinedKernel R supportConservative cfg.numKTiles cfg.numStages σ = some sched at hp
  rw [hp] at agree
  obtain ⟨actual, run, eq⟩ := source_result tc R cfg.numKTiles σ sched agree
  refine ⟨sched, actual, ?_, ?_, eq, ?_⟩
  · obtain ⟨g, parsed, _, _, _, _, _, _, _, hK, hs, _, _, link⟩ := parseTileLangGemm_gemmAt cfg
    unfold execTileLangGemmCta
    simp only [parsed, bind, Option.bind, link, hK, hs]
    exact hp
  case refine_3 =>
    intro i hi j hj
    rw [← eq.2.2 _ (by intro h; cases h)]
    exact read i hi j hj
  let bm := cfg.blockM
  let bn := cfg.blockN
  let bk := cfg.blockK
  let p := tilelangGemmProgram sh.M sh.N sh.K bm bn bk cfg.numStages
  let ctx : Exec.Context := ⟨.tileLang, R, supportConservative, allocs bm bn bk, tc.cta, gemmStorage, []⟩
  let f := frame R sh.M sh.N sh.K x.val y.val tc σ
  have hx : (x.val + 1)*bn ≤ sh.N :=
    (Nat.mul_le_mul_right bn x.isLt).trans_eq cfg.gridN_mul_blockN
  have hy : (y.val + 1)*bm ≤ sh.M :=
    (Nat.mul_le_mul_right bm y.isLt).trans_eq cfg.gridM_mul_blockM
  have tail := gemm_tail ctx tc f `k cfg.numKTiles cfg.blockK cfg.numStages (body bm bn bk)
    (point `C `by `bx bm bn) cfg.hBK_pos (by rw [cfg.numKTiles_mul_blockK]; exact sk) ht
    (by change `k ∉ [`C_local, `B_shared, `A_shared, `A, `B, `C, `bx, `by]; decide)
    rfl rfl (by rfl) (by
      intro i hi mem mem' step
      let names := (`k, Scalar.integer i) :: f.names
      have hk : (i+1)*bk ≤ sh.K :=
        (Nat.mul_le_mul_right bk hi).trans_eq cfg.numKTiles_mul_blockK
      exact gemm_iteration R tc ctx {f with memory := mem} i `k
        (point `A `by `k bm bk) (point `B `k `bx bk bn)
        [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]
        mem' rfl rfl rfl names rfl
        (blockOrigin names `A `by `k `A_shared "A" sh.M sh.K bm bk y.val i
          (tc.namedA aName) rfl rfl rfl rfl rfl hy hk)
        (blockOrigin names `B `k `bx `B_shared "B" sh.K sh.N bk bn i x.val
          (tc.namedB bName) rfl rfl rfl rfl rfl hk hx)
        (by rfl) (by rfl) (by intro mem; rfl) step)
    (by rfl) (blockOrigin f.names `C `by `bx `C_local "C" sh.M sh.N bm bn y.val x.val
      tc.accumC rfl rfl rfl rfl rfl hy hx) actual run
  unfold tiles at tail
  rw [cfg.numKTiles_mul_blockK] at tail
  have context : p.kernelContext =
      .ok ⟨[.call `T.ceildiv [.pos (.integer sh.N), .pos (.integer bn)],
            .call `T.ceildiv [.pos (.integer sh.M), .pos (.integer bm)]],
           [`bx,`by], [.integer 128,.integer 1,.integer 1]⟩ := by rfl
  have ha : p.allocations = .ok (allocs bm bn bk) := by rfl
  have gx := exact_tiles (g := cfg.gridN) cfg.hBN_pos (by rw [cfg.gridN_mul_blockN]; exact sn)
  have gy := exact_tiles (g := cfg.gridM) cfg.hBM_pos (by rw [cfg.gridM_mul_blockM]; exact sm)
  unfold tiles at gx gy
  rw [cfg.gridN_mul_blockN] at gx
  rw [cfg.gridM_mul_blockM] at gy
  have xhi : cfg.gridN ≤ 2147483648 := by
    have : cfg.gridN ≤ sh.N := Nat.div_le_self _ _
    omega
  have yhi : cfg.gridM ≤ 2147483648 := by
    have : cfg.gridM ≤ sh.M := Nat.div_le_self _ _
    omega
  unfold Program.execCta Exec.prepare
  rw [specialized_accepted, context, ha]
  have hcb : ∀ (outer : List Name), Scale.checkArmBindings outer
      [.assign (.variable `A_shared) (.call `T.alloc_shared [.pos (.list [.integer bm, .integer bk]), .pos (.ident `T.float16)]),
       .assign (.variable `B_shared) (.call `T.alloc_shared [.pos (.list [.integer bk, .integer bn]), .pos (.ident `T.float16)]),
       .assign (.variable `C_local) (.call `T.alloc_fragment [.pos (.list [.integer bm, .integer bn]), .pos (.ident `T.float32)]),
       .invoke `T.clear [.pos (.ident `C_local)],
       .loop [`k] `T.Pipelined
         [.pos (.call `T.ceildiv [.pos (.integer sh.K), .pos (.integer bk)]),
          .keyword `num_stages (.integer cfg.numStages)] (body bm bn bk),
       .invoke `T.copy [.pos (.ident `C_local), .pos (point `C `by `bx bm bn)]] = .ok () :=
    fun outer => Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  suffices go : (do
      let after ← Exec.execStmts ctx f
        [.invoke `T.clear [.pos (.ident `C_local)],
         .loop [`k] `T.Pipelined
           [.pos (.call `T.ceildiv [.pos (.integer sh.K),.pos (.integer bk)]),
            .keyword `num_stages (.integer cfg.numStages)] (body bm bn bk),
         .invoke `T.copy [.pos (.ident `C_local),.pos (point `C `by `bx bm bn)]]
      pure after.memory) = Except.ok actual by
    simp only [bm, bn, bk, body, point] at hcb
    simp only [bm, bn, bk, tilelangGemmProgram, tilelangGemmTemplate, Params.preludeOf,
      Params.readPrelude, tensorsAt, runCta, List.all, List.filterMap, List.drop, List.length,
      List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.zip, List.nil_append,
      gx, gy, beq_self_eq_true, Bool.and_true, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    simp only [hcb, bind, Except.bind, pure, Except.pure]
    simp [hr, show (`B == `A) = Bool.false from rfl, cfg.gridN_pos, xhi, cfg.gridM_pos, yhi, List.lookup,
      List.mapM.loop, List.reverse, List.reverseAux, Exec.region, bind, Except.bind, pure, Except.pure]
    exact go
  rw [tail]
  rfl

#axiomsClean gemm_execCta
#print_trust_assumptions gemm_execCta

private def ones : DistState :=
  {DistState.single default with cell := fun _ => ⟨.fp16, some 1⟩}

/-- Two reduction tiles contribute at the same output address. The initial
cell holds one. A single tile would give two. -/
theorem two_tiles_write_four :
    ∃ out, (tilelangGemmProgram 2 2 4 2 2 2 1).execCta .triv supportConservative
      ⟨0,[0,0]⟩ ones gemmStorage = .ok out ∧
      out.cell ⟨.global 0, ⟨"C"⟩, 0⟩ = ⟨.fp16, some 4⟩ := by
  obtain ⟨_, out, _, run, _, read⟩ := gemm_execCta negGemmCfg2x2x4 .triv
    ⟨0, by decide⟩ ⟨0, by decide⟩ (by decide) (by decide) (by decide)
    (by decide) ones (by decide)
  refine ⟨out, run, ?_⟩
  have h := read 0 (by decide) 0 (by decide)
  change out.cell ⟨.global 0, ⟨"C"⟩, 0⟩ = gemmSpecCell .triv negGemmShape2x2x4 ones 0 0 at h
  rw [h]
  have ha (i : Nat) : aVal .triv negGemmShape2x2x4 ones 0 i = 1 := rfl
  have hb (i : Nat) : bVal .triv negGemmShape2x2x4 ones i 0 = 1 := rfl
  simp only [gemmSpecCell, gemmSpecReal, ha, hb, RoundingModel.triv_round]
  norm_num [negGemmShape2x2x4]

#axiomsClean two_tiles_write_four
#print_trust_assumptions two_tiles_write_four
end
end VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax
