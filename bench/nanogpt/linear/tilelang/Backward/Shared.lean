import bench.nanogpt.linear.tilelang.Backward.Correct
import VeriTile.TileLang.Exec.Gemm

/-! Shared local execution of the quoted Linear backward kernels (#2594).
The CTA must be in the actual grid and TileLang's static dimension arithmetic
must fit int32. Pipelined scratch names are observable only on the scheduled side. -/

namespace VeriTile.Bench.NanoGPT.Linear.TileLang.Backward
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.TileLang.EraseGemm VeriTile.TileLang.EraseGemm.GemmTileConfig VeriTile.Triton
open VeriTile.NanoGPT.Linear VeriTile.TileLang.Exec.Gemm
open private copyOperand from VeriTile.TileLang.Exec.Library
open private tensorsAt runCta from VeriTile.TileLang.Exec.Cta
open private intBound runSerial from VeriTile.TileLang.Exec.Stmt

noncomputable section

private theorem slice2D (s : SliceSpec2D) (names : List (Name × Scalar)) (i j : Nat)
    (buf : names.lookup s.buf = some (.region s.globalRegion))
    (row : names.lookup s.rowVar = some (.integer i))
    (col : names.lookup s.colVar = some (.integer j))
    (hi : (i + 1) * s.rowBlk ≤ s.rows) (hj : (j + 1) * s.colBlk ≤ s.cols) :
    copyOperand names (some (tileSlice2D s.buf s.rowVar s.rowBlk s.colVar s.colBlk)) =
      .ok (s.tileAt i j) := by
  simp only [tileSlice2D, copyOperand, buf, evalSubscripts, evalIndexInt, row, col,
    pure, Except.pure, bind, Except.bind]
  simpa only [Int.ofNat_eq_natCast, Nat.cast_add, Nat.cast_one, Nat.cast_mul] using
    s.select_eq_tileAt hi hj

private theorem slice1D (s : SliceSpec1D) (names : List (Name × Scalar)) (i : Nat)
    (buf : names.lookup s.buf = some (.region s.globalRegion))
    (idx : names.lookup s.idxVar = some (.integer i))
    (hi : (i + 1) * s.idxBlk ≤ s.len) :
    copyOperand names (some (tileSlice1D s.buf s.idxVar s.idxBlk)) = .ok (s.tileAt i) := by
  simp only [tileSlice1D, copyOperand, buf, evalSubscripts, evalIndexInt, idx,
    pure, Except.pure, bind, Except.bind]
  simpa only [Int.ofNat_eq_natCast, Nat.cast_add, Nat.cast_one, Nat.cast_mul] using
    s.select_eq_tileAt hi

private def dbInput (m n bm bn : Nat) (d : LinearDType) : SliceSpec2D :=
  ⟨`dY, m, n, d.toTileDType, `km, bm, `bx, bn⟩

private def dbOutput (n bn : Nat) (d : LinearDType) : SliceSpec1D :=
  ⟨`dB, n, d.toTileDType, `bx, bn⟩

private def dbShared (cta : Cta) (bm bn : Nat) (d : LinearDType) : Region :=
  ⟨sharedAddr cta `dY_shared, denseAxes [bm,bn], d.toTileDType, false⟩

private def dbFrag (cta : Cta) (bn : Nat) : Region :=
  ⟨fragAddr cta `db_local, denseAxes [bn], .fp32, false⟩

private def dbFrame (R : RoundingModel) (m n bm bn : Nat) (d : LinearDType) (bx : Nat)
    (σ : DistState) : Frame :=
  let cta : Cta := ⟨0,[bx]⟩
  ⟨σ, [(`db_local, .region (dbFrag cta bn)), (`dY_shared, .region (dbShared cta bm bn d)),
       (`bx, .integer bx), (`dY, .region (dbInput m n bm bn d).globalRegion),
       (`dB, .region (dbOutput n bn d).globalRegion)],
    [`db_local, `dY_shared, `dY, `dB, `bx], some (.real R)⟩

private def dbCtx (R : RoundingModel) (bm bn : Nat) (d : LinearDType) (bx : Nat) : Exec.Context :=
  ⟨.tileLang, R, supportConservative,
    [⟨`dY_shared, .shared (.list [.integer bm, .integer bn]) d.toValue⟩,
     ⟨`db_local, .fragment (.list [.integer bn]) (.ident `T.float32)⟩], ⟨0,[bx]⟩, (·.toString), []⟩

private def dbStep (R : RoundingModel) (m n bm bn : Nat) (d : LinearDType) (bx i : Nat)
    (σ : DistState) : Option DistState :=
  let cta : Cta := ⟨0,[bx]⟩
  let sh := dbShared cta bm bn d
  let fr := dbFrag cta bn
  let tile := (dbInput m n bm bn d).tileAt i bx
  ((copyContract R (.cta cta) tile sh).run σ).bind
    (reduceContract .sum (.cta cta) sh fr 0 false).run

private theorem db_iteration (R : RoundingModel) (m n bm bn : Nat) (d : LinearDType)
    (bx i : Nat) (hi : (i+1)*bm ≤ m) (hb : (bx+1)*bn ≤ n) (σ out : DistState)
    (run : dbStep R m n bm bn d bx i σ = some out) :
    Exec.iteration (fun f => Exec.execStmts (dbCtx R bm bn d bx) f (dbLoopBody bm bn))
      (dbFrame R m n bm bn d bx σ) [(`km, .integer i)] =
      .ok (dbFrame R m n bm bn d bx out) := by
  let ctx := dbCtx R bm bn d bx
  let f := dbFrame R m n bm bn d bx σ
  let fi := {f with names := (`km, Scalar.integer i) :: f.names, fixed := `km :: f.fixed}
  let sh := dbShared ctx.cta bm bn d
  let fr := dbFrag ctx.cta bn
  let src := dbInput m n bm bn d
  obtain ⟨mid, hc, hr⟩ := Option.bind_eq_some_iff.mp run
  have cp := copy_ok ctx rfl fi (tileSlice2D `dY `km bm `bx bn) (.ident `dY_shared)
    (src.tileAt i bx) sh mid (slice2D src fi.names i bx rfl rfl rfl hi hb) (by rfl) hc
  have red : Exec.execStmt ctx {fi with memory := mid}
      (.invoke `T.reduce_sum [.pos (.ident `dY_shared), .pos (.ident `db_local),
        .keyword `dim (.integer 0), .keyword `clear (.boolean false)]) =
      .ok {fi with memory := out} :=
    invoke_ok (reduceContract .sum (.cta ctx.cta) sh fr 0 false) (by rfl) hr
  change (do
    let after ← Exec.execStmts ctx fi (dbLoopBody bm bn)
    pure {f with memory := after.memory}) = _
  simp only [dbLoopBody, Exec.execStmts_nil, Exec.execStmts_cons, cp, red, bind, Except.bind]
  rfl

private theorem db_loop (R : RoundingModel) (g n bm bn : Nat) (d : LinearDType)
    (bx : Nat) (hb : (bx+1)*bn ≤ n) (hm : 0 < bm) (hs : g*bm+bm < 2^31)
    (σ out : DistState)
    (run : (List.range g).foldl (fun acc i => acc.bind (dbStep R (g*bm) n bm bn d bx i))
        (some σ) = some out) :
    Exec.execStmt (dbCtx R bm bn d bx) (dbFrame R (g*bm) n bm bn d bx σ)
      (.loop [`km] `T.Serial [.pos (tiles g bm)] (dbLoopBody bm bn)) =
      .ok (dbFrame R (g*bm) n bm bn d bx out) := by
  let f := dbFrame R (g*bm) n bm bn d bx σ
  let body := fun x => Exec.execStmts (dbCtx R bm bn d bx) x (dbLoopBody bm bn)
  have fold := fold_iterations f body `km (dbStep R (g*bm) n bm bn d bx) g
    (fun i hi => db_iteration R (g*bm) n bm bn d bx i (Nat.mul_le_mul_right bm hi) hb) out run
  have hi : intBound f (tiles g bm) = .ok g := by
    change (do let k ← Exec.staticDim (tiles g bm); pure (Int.ofNat k)) = _
    rw [exact_tiles hm hs]
    rfl
  rw [Exec.execStmt_loop _ _ _ _ _ _ (dbLoopForm (g*bm) bm bn) rfl]
  change Exec.runLoop body f ⟨.serial, [⟨`km, .integer 0, tiles g bm, .integer 1⟩], _⟩ = _
  have fresh : `km ∉ f.fixed := by change `km ∉ [`db_local, `dY_shared, `dY, `dB, `bx]; decide
  have lo : intBound f (.integer 0) = .ok 0 := by simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have step : intBound f (.integer 1) = .ok 1 := by simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  simp [Exec.runLoop, runSerial, fresh, hi, lo, step, bind, Except.bind, pure, Except.pure]
  exact fold

private def dbTail (m bm bn : Nat) : List Statement :=
  [.invoke `T.clear [.pos (.ident `db_local)],
   .loop [`km] `T.Serial [.pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer bm)])]
     (dbLoopBody bm bn),
   .invoke `T.copy [.pos (.ident `db_local), .pos (tileSlice1D `dB `bx bn)]]

set_option maxHeartbeats 1200000 in
private theorem db_launch (R : RoundingModel) (m gn bm bn : Nat) (d : LinearDType)
    (bx : Fin gn) (hb : 0 < bn) (hs : gn*bn+bn < 2^31) (σ : DistState) (hr : 0 < σ.numRanks) :
    (dbKernel m (gn*bn) bm bn d).execCta R supportConservative ⟨0,[bx.val]⟩ σ =
      (do
        let last ← Exec.execStmts (dbCtx R bm bn d bx.val)
          (dbFrame R m (gn*bn) bm bn d bx.val σ) (dbTail m bm bn)
        pure last.memory) := by
  have ctx : (dbKernel m (gn*bn) bm bn d).kernelContext =
      .ok ⟨[tiles gn bn], [`bx], [.integer 128,.integer 1,.integer 1]⟩ := by rfl
  have grid := exact_tiles hb hs
  unfold tiles at grid
  have hg : gn ≤ 2147483648 := by
    have : gn ≤ gn*bn := Nat.le_mul_of_pos_right _ hb
    omega
  have hp := Nat.zero_lt_of_lt bx.isLt
  unfold Program.execCta Exec.prepare
  rw [dbKernel_accepted, ctx, dbKernel_allocations]
  have hcb : ∀ (d' : LinearDType) (outer : List Name),
      Scale.checkArmBindings outer (dbBody m bm bn d' false) = .ok () := by
    intro d' outer; cases d' <;> exact Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  cases d <;> (
    simp only [tiles, dbKernel, dbTemplate, Params.preludeOf, Params.readPrelude, tensorsAt, runCta,
      List.all, List.filterMap, List.drop, List.length, List.mapM, List.mapM.loop,
      List.reverse, List.reverseAux, List.zip, List.nil_append,
      grid, beq_self_eq_true, Bool.and_true,
      ↓reduceIte, hcb, bind, Except.bind, pure, Except.pure]
    simp [hr, hp, hg, List.mapM.loop, List.reverse, List.reverseAux, Exec.region,
      LinearDType.toValue, hcb, bind, Except.bind, pure, Except.pure]
    rfl)

/-- The db plan already proved against gradB also runs directly through
the shared executor, with identical memory including the CTA's locals. -/
theorem db_execCta (R : RoundingModel) (gm gn bm bn : Nat) (d : LinearDType) (bx : Fin gn)
    (hm : 0 < bm) (hn : 0 < bn) (sm : gm*bm+bm < 2^31) (sn : gn*bn+bn < 2^31)
    (σ out : DistState) (hr : 0 < σ.numRanks)
    (ok : runReduceProgramCta R (dbKernel (gm*bm) (gn*bn) bm bn d) bx.val σ = some out) :
    (dbKernel (gm*bm) (gn*bn) bm bn d).execCta R supportConservative ⟨0,[bx.val]⟩ σ =
      .ok out := by
  let ctx := dbCtx R bm bn d bx.val
  let frame := dbFrame R (gm*bm) (gn*bn) bm bn d bx.val
  let fr := dbFrag ctx.cta bn
  let dst := dbOutput (gn*bn) bn d
  let step := dbStep R (gm*bm) (gn*bn) bm bn d bx.val
  let clr := clearContract (.cta ctx.cta) fr
  let store := copyContract R (.cta ctx.cta) fr (dst.tileAt bx.val)
  unfold runReduceProgramCta at ok
  rw [compile_dbKernel_eq] at ok
  simp only [runCompiledReduceCta, expectedDbPlan, ceildiv_mul_eq gm bm hm, runContractOpt, Option.bind_assoc] at ok
  change ((List.range gm).foldl (fun acc i => acc.bind (step i)) (clr.run σ)).bind store.run =
    some out at ok
  obtain ⟨last, loop, finish⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨first, start, mid⟩ : ∃ first, clr.run σ = some first ∧
      (List.range gm).foldl (fun acc i => acc.bind (step i)) (some first) = some last := by
    cases ha : clr.run σ with
    | none =>
      rw [ha] at loop
      have drop (is : List Nat) :
          is.foldl (fun acc i => acc.bind (step i)) none = none := by
        induction is with
        | nil => rfl
        | cons i is ih => exact ih
      rw [drop] at loop
      contradiction
    | some first => exact ⟨first, rfl, ha ▸ loop⟩
  have hclear : Exec.execStmt ctx (frame σ) (.invoke `T.clear [.pos (.ident `db_local)]) =
      .ok (frame first) := invoke_ok clr (by rfl) start
  have bound : (bx.val+1)*bn ≤ gn*bn := Nat.mul_le_mul_right bn bx.isLt
  have hloop := db_loop R gm (gn*bn) bm bn d bx.val bound hm sm first last mid
  have hstore := copy_ok ctx rfl (frame last) (.ident `db_local) (tileSlice1D `dB `bx bn)
    fr (dst.tileAt bx.val) out (by rfl) (slice1D dst (frame last).names bx.val rfl rfl bound) finish
  rw [db_launch R (gm*bm) gn bm bn d bx hn sn σ hr]
  change (do let r ← Exec.execStmts ctx (frame σ) (dbTail (gm*bm) bm bn); pure r.memory) = _
  change Exec.execStmt ctx (frame first)
    (.loop [`km] `T.Serial [.pos (.call `T.ceildiv [.pos (.integer (gm*bm)), .pos (.integer bm)])]
      (dbLoopBody bm bn)) = .ok (frame last) at hloop
  simp only [dbTail, Exec.execStmts_nil, Exec.execStmts_cons, hclear, hloop, hstore, bind, Except.bind]
  rfl

#axiomsClean db_execCta
#print_trust_assumptions db_execCta

private def gemmFrame (R : RoundingModel) (cfg : GemmTileConfig) (a b c : SliceSpec2D)
    (x y : Nat) (σ : DistState) : Frame :=
  ⟨σ, [(`C_local, .region cfg.accumC), (`B_shared, .region (cfg.namedB bName)),
       (`A_shared, .region (cfg.namedA aName)), (`bx, .integer x), (`by, .integer y),
       (a.buf, .region a.globalRegion), (b.buf, .region b.globalRegion), (c.buf, .region c.globalRegion)],
      [`C_local, `B_shared, `A_shared, a.buf, b.buf, c.buf, `bx, `by], some (.real R)⟩

private def gemmCtx (R : RoundingModel) (cfg : GemmTileConfig) (bm bn reduction output : Nat)
    (d : LinearDType) : Exec.Context :=
  ⟨.tileLang, R, supportConservative,
    [⟨`A_shared, .shared (.list [.integer bm, .integer bn]) d.toValue⟩,
     ⟨`B_shared, .shared (.list [.integer reduction, .integer cfg.blockN]) d.toValue⟩,
     ⟨`C_local, .fragment (.list [.integer output, .integer cfg.blockN]) (.ident `T.float32)⟩],
    cfg.cta, (·.toString), []⟩
set_option maxHeartbeats 2000000 in
/-- The common executor runs the quoted dx program on every in-bounds CTA.
A5.8 relates it to the specialized scheduled run outside shared memory. -/
theorem dx_execCta (R : RoundingModel) (gm gn gk bm bn bk stages : Nat) (d : LinearDType)
    (x : Fin gk) (y : Fin gm) (hm : 0 < bm) (hn : 0 < bn) (hk : 0 < bk)
    (sm : gm*bm+bm < 2^31) (sn : gn*bn+bn < 2^31) (sk : gk*bk+bk < 2^31)
    (ht : stages < 2^31) (σ out : DistState) (hr : 0 < σ.numRanks)
    (ok : runGemmProgramCta R (dxKernel (gm*bm) (gn*bn) (gk*bk) bm bn bk stages d)
      x.val y.val σ = some out) :
    ∃ actual, (dxKernel (gm*bm) (gn*bn) (gk*bk) bm bn bk stages d).execCta R supportConservative
      ⟨0,[x.val,y.val]⟩ σ = .ok actual ∧ AgreesOutsideShared ⟨0,[x.val,y.val]⟩ out actual := by
  let cfg := dxGemmCfg gm gn gk bm bn bk d x.val y.val
  have agree := dx_cta_pipelined_eq_serial R gm gn gk bm bn bk stages d hn x.val y.val σ
  rw [ok] at agree
  obtain ⟨actual, run, eq⟩ := source_result cfg R gn σ out agree
  refine ⟨actual, ?_, eq⟩
  let a : SliceSpec2D := ⟨`dY, gm*bm, gn*bn, d.toTileDType, `by, bm, `ko, bn⟩
  let b : SliceSpec2D := ⟨`W, gn*bn, gk*bk, d.toTileDType, `ko, bn, `bx, bk⟩
  let c : SliceSpec2D := ⟨`dX, gm*bm, gk*bk, d.toTileDType, `by, bm, `bx, bk⟩
  let ctx := gemmCtx R cfg bm bn bn bm d
  let f := gemmFrame R cfg a b c x.val y.val σ
  have tail := gemm_tail ctx cfg f `ko gn bn stages (dxLoopBody bm bn bk)
    (tileSlice2D `dX `by bm `bx bk) hn sn ht
    (by change `ko ∉ [`C_local, `B_shared, `A_shared, `dY, `W, `dX, `bx, `by]; decide)
    rfl rfl (by rfl) (by
      intro i hi mem mem' step
      let names := (`ko, Scalar.integer i) :: f.names
      exact gemm_iteration R cfg ctx {f with memory := mem} i `ko
        (tileSlice2D `dY `by bm `ko bn) (tileSlice2D `W `ko bn `bx bk)
        [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]
        mem' rfl rfl rfl names rfl
        (slice2D a names y.val i rfl rfl rfl (Nat.mul_le_mul_right bm y.isLt)
          (Nat.mul_le_mul_right bn hi))
        (slice2D b names i x.val rfl rfl rfl (Nat.mul_le_mul_right bn hi)
          (Nat.mul_le_mul_right bk x.isLt)) (by rfl) (by rfl) (by intro mem; rfl) step)
    (by rfl) (slice2D c f.names y.val x.val rfl rfl rfl (Nat.mul_le_mul_right bm y.isLt)
      (Nat.mul_le_mul_right bk x.isLt)) actual run
  have context : (dxKernel (gm*bm) (gn*bn) (gk*bk) bm bn bk stages d).kernelContext =
      .ok ⟨[tiles gk bk, tiles gm bm], [`bx,`by], [.integer 128,.integer 1,.integer 1]⟩ := by rfl
  have gx := exact_tiles hk sk
  have gy := exact_tiles hm sm
  unfold tiles at gx gy
  have xlo := Nat.zero_lt_of_lt x.isLt
  have ylo := Nat.zero_lt_of_lt y.isLt
  have xhi : gk ≤ 2147483648 := by
    have : gk ≤ gk*bk := Nat.le_mul_of_pos_right _ hk
    omega
  have yhi : gm ≤ 2147483648 := by
    have : gm ≤ gm*bm := Nat.le_mul_of_pos_right _ hm
    omega
  unfold Program.execCta Exec.prepare
  rw [dxKernel_accepted, context, dxKernel_allocations]
  suffices go : (do
      let after ← Exec.execStmts ctx f
        [.invoke `T.clear [.pos (.ident `C_local)],
         .loop [`ko] `T.Pipelined [.pos (tiles gn bn), .keyword `num_stages (.integer stages)]
           (dxLoopBody bm bn bk),
         .invoke `T.copy [.pos (.ident `C_local),.pos (tileSlice2D `dX `by bm `bx bk)]]
      pure after.memory) = Except.ok actual by
    have hcb : ∀ (d' : LinearDType) (outer : List Name),
        Scale.checkArmBindings outer (dxBody (gn*bn) bm bn bk stages d' false) = .ok () := by
      intro d' outer; cases d' <;> exact Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
    cases d <;> (
      simp only [tiles, dxKernel, dxTemplate, Params.preludeOf, Params.readPrelude, tensorsAt, runCta,
        List.all, List.filterMap, List.drop, List.length, List.mapM, List.mapM.loop,
        List.reverse, List.reverseAux, List.zip, List.nil_append, gx, gy, beq_self_eq_true,
        Bool.and_true, ↓reduceIte, hcb, bind, Except.bind, pure, Except.pure]
      simp [hr, xlo, xhi, ylo, yhi, show (`W == `dY) = false from rfl, List.lookup,
        List.mapM.loop, List.reverse, List.reverseAux,
        Exec.region, LinearDType.toValue, hcb, bind, Except.bind, pure, Except.pure]
      exact go)
  rw [tail]
  rfl

#axiomsClean dx_execCta
#print_trust_assumptions dx_execCta

set_option maxHeartbeats 2000000 in
/-- The common executor runs the quoted dw program on every in-bounds CTA.
A5.8 relates it to the specialized scheduled run outside shared memory. -/
theorem dw_execCta (R : RoundingModel) (gm gn gk bm bn bk stages : Nat) (d : LinearDType)
    (x : Fin gk) (y : Fin gn) (hm : 0 < bm) (hn : 0 < bn) (hk : 0 < bk)
    (sm : gm*bm+bm < 2^31) (sn : gn*bn+bn < 2^31) (sk : gk*bk+bk < 2^31)
    (ht : stages < 2^31) (σ out : DistState) (hr : 0 < σ.numRanks)
    (ok : runGemmProgramCta R (dwKernel (gm*bm) (gn*bn) (gk*bk) bm bn bk stages d)
      x.val y.val σ = some out) :
    ∃ actual, (dwKernel (gm*bm) (gn*bn) (gk*bk) bm bn bk stages d).execCta R supportConservative
      ⟨0,[x.val,y.val]⟩ σ = .ok actual ∧ AgreesOutsideShared ⟨0,[x.val,y.val]⟩ out actual := by
  let cfg := dwGemmCfg gm gn gk bm bn bk d x.val y.val
  have agree := dw_cta_pipelined_eq_serial R gm gn gk bm bn bk stages d hm x.val y.val σ
  rw [ok] at agree
  obtain ⟨actual, run, eq⟩ := source_result cfg R gm σ out agree
  refine ⟨actual, ?_, eq⟩
  let a : SliceSpec2D := ⟨`dY, gm*bm, gn*bn, d.toTileDType, `km, bm, `by, bn⟩
  let b : SliceSpec2D := ⟨`X, gm*bm, gk*bk, d.toTileDType, `km, bm, `bx, bk⟩
  let c : SliceSpec2D := ⟨`dW, gn*bn, gk*bk, d.toTileDType, `by, bn, `bx, bk⟩
  let ctx := gemmCtx R cfg bm bn bm bn d
  let f := gemmFrame R cfg a b c x.val y.val σ
  have tail := gemm_tail ctx cfg f `km gm bm stages (dwLoopBody bm bn bk)
    (tileSlice2D `dW `by bn `bx bk) hm sm ht
    (by change `km ∉ [`C_local, `B_shared, `A_shared, `dY, `X, `dW, `bx, `by]; decide)
    rfl rfl (by rfl) (by
      intro i hi mem mem' step
      let names := (`km, Scalar.integer i) :: f.names
      exact gemm_iteration R cfg ctx {f with memory := mem} i `km
        (tileSlice2D `dY `km bm `by bn) (tileSlice2D `X `km bm `bx bk)
        [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local), .keyword `transpose_A (.boolean true)]
        mem' rfl rfl rfl names rfl
        (slice2D a names i y.val rfl rfl rfl (Nat.mul_le_mul_right bm hi)
          (Nat.mul_le_mul_right bn y.isLt))
        (slice2D b names i x.val rfl rfl rfl (Nat.mul_le_mul_right bm hi)
          (Nat.mul_le_mul_right bk x.isLt)) (by rfl) (by rfl) (by intro mem; rfl) step)
    (by rfl) (slice2D c f.names y.val x.val rfl rfl rfl (Nat.mul_le_mul_right bn y.isLt)
      (Nat.mul_le_mul_right bk x.isLt)) actual run
  have context : (dwKernel (gm*bm) (gn*bn) (gk*bk) bm bn bk stages d).kernelContext =
      .ok ⟨[tiles gk bk, tiles gn bn], [`bx,`by], [.integer 128,.integer 1,.integer 1]⟩ := by rfl
  have gx := exact_tiles hk sk
  have gy := exact_tiles hn sn
  unfold tiles at gx gy
  have xlo := Nat.zero_lt_of_lt x.isLt
  have ylo := Nat.zero_lt_of_lt y.isLt
  have xhi : gk ≤ 2147483648 := by
    have : gk ≤ gk*bk := Nat.le_mul_of_pos_right _ hk
    omega
  have yhi : gn ≤ 2147483648 := by
    have : gn ≤ gn*bn := Nat.le_mul_of_pos_right _ hn
    omega
  unfold Program.execCta Exec.prepare
  rw [dwKernel_accepted, context, dwKernel_allocations]
  suffices go : (do
      let after ← Exec.execStmts ctx f
        [.invoke `T.clear [.pos (.ident `C_local)],
         .loop [`km] `T.Pipelined [.pos (tiles gm bm), .keyword `num_stages (.integer stages)]
           (dwLoopBody bm bn bk),
         .invoke `T.copy [.pos (.ident `C_local),.pos (tileSlice2D `dW `by bn `bx bk)]]
      pure after.memory) = Except.ok actual by
    have hcb : ∀ (d' : LinearDType) (outer : List Name),
        Scale.checkArmBindings outer (dwBody (gm*bm) bm bn bk stages d' true) = .ok () := by
      intro d' outer; cases d' <;> exact Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
    cases d <;> (
      simp only [tiles, dwKernel, dwTemplate, Params.preludeOf, Params.readPrelude, tensorsAt, runCta,
        List.all, List.filterMap, List.drop, List.length, List.mapM, List.mapM.loop,
        List.reverse, List.reverseAux, List.zip, List.nil_append, gx, gy, beq_self_eq_true,
        Bool.and_true, ↓reduceIte, hcb, bind, Except.bind, pure, Except.pure]
      simp [hr, xlo, xhi, ylo, yhi, show (`X == `dY) = false from rfl, List.lookup,
        List.mapM.loop, List.reverse, List.reverseAux,
        Exec.region, LinearDType.toValue, hcb, bind, Except.bind, pure, Except.pure]
      exact go)
  rw [tail]
  rfl

#axiomsClean dw_execCta
#print_trust_assumptions dw_execCta

end
end VeriTile.Bench.NanoGPT.Linear.TileLang.Backward
