import VeriTile.TileLang.Exec.Bridge
import VeriTile.TileLang.EraseGemm
import VeriTile.TileLang.DSL.RegionName

/-! Unsigned. Connect a serial T.Pipelined body read by the shared executor
to A5.8 GEMM, including the change of shared buffer names (#2594). -/

namespace VeriTile.TileLang.Exec.Gemm
open Lean VeriTile.Dist VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.TileLang.EraseGemm VeriTile.TileLang.EraseGemm.GemmTileConfig VeriTile.Triton
open private copyOperand from VeriTile.TileLang.Exec.Library
open private intBound runSerial from VeriTile.TileLang.Exec.Stmt

noncomputable section

def tiles (g b : Nat) : Value :=
  .call `T.ceildiv [.pos (.integer (g*b)), .pos (.integer b)]

theorem exact_tiles {g b : Nat} (hb : 0 < b) (h : g*b+b < 2^31) :
    Exec.staticDim (tiles g b) = .ok g := by
  have hgb : g*b < 2147483648 := by omega
  have hb' : b < 2147483648 := by omega
  have hg : g < 2147483648 := lt_of_le_of_lt (Nat.le_mul_of_pos_right g hb) hgb
  have hh : g*b+b-1 < 2147483648 := by omega
  have nz : (Dim.static b == Dim.static 0) = false := by
    change (b == 0) = false
    simp [hb.ne']
  have div : Params.ceilDiv (g*b) b = g := by
    unfold Params.ceilDiv
    have eq : g*b+b-1 = b*g+(b-1) := by rw [Nat.mul_comm]; omega
    rw [eq, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega), Nat.add_zero]
  simp [Exec.staticDim, tiles, Params.dim, Params.arith, nz, hb', hgb, hg, hh,
    div, bind, Except.bind, pure, Except.pure]

theorem invoke_ok {ctx : Exec.Context} {f : Frame} {op : Name} {args : List Argument}
    (k : Contract) {out : DistState}
    (build : Exec.contractFor ctx f (.invoke op args) = .ok k)
    (run : k.run f.memory = some out) :
    Exec.execStmt ctx f (.invoke op args) = .ok {f with memory := out} := by
  rw [Exec.execStmt]
  simp only [build, bind, Except.bind, run]
  rfl

theorem copy_ok (ctx : Exec.Context) (mode : ctx.mode = .tileLang) (f : Frame)
    (x y : Value) (src dst : Region) (out : DistState)
    (hx : copySide .tileLang f.names (some x) (some y) = .ok src)
    (hy : copySide .tileLang f.names (some y) (some x) = .ok dst)
    (run : (copyContract ctx.rounding (.cta ctx.cta) src dst).run f.memory = some out) :
    Exec.execStmt ctx f (.invoke `T.copy [.pos x, .pos y]) = .ok {f with memory := out} := by
  refine invoke_ok _ ?_ run
  unfold Exec.contractFor
  rw [mode]
  change (do
    let a ← copySide .tileLang f.names (some x) (some y)
    let b ← copySide .tileLang f.names (some y) (some x)
    pure (copyContract ctx.rounding (.cta ctx.cta) a b)) = _
  rw [hx, hy]
  rfl

/-- Each iteration receives its own binder. A successful fold of the signed
contracts determines a successful frame fold, including intermediate writes. -/
theorem fold_iterations (f : Frame) (body : Frame → Except String Frame)
    (var : Name) (step : Nat → DistState → Option DistState) (n : Nat)
    (one : ∀ i < n, ∀ σ σ', step i σ = some σ' →
      Exec.iteration body {f with memory := σ} [(var, .integer i)] =
        .ok {f with memory := σ'}) (out : DistState)
    (run : (List.range n).foldl (fun acc i => acc.bind (step i)) (some f.memory) = some out) :
    (List.range n).foldlM (fun acc (i : Nat) => Exec.iteration body acc [(var, .integer i)]) f =
      .ok {f with memory := out} := by
  induction n generalizing out with
  | zero =>
    simp only [List.range_zero, List.foldl_nil, Option.some.injEq] at run
    subst out
    rfl
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil] at run
    obtain ⟨prev, hprev, hlast⟩ := Option.bind_eq_some_iff.mp run
    rw [List.range_succ, List.foldlM_append, ih (fun i hi => one i (by omega)) prev hprev]
    simp only [bind, Except.bind, List.foldlM_cons, List.foldlM_nil,
      one n (by omega) prev out hlast]
    rfl

/-! The two Linear GEMMs use A5.8 to pass from the scheduled, versioned shared buffers to
a serial CTA, then execute that CTA through the common statement evaluator. -/

-- The quoted allocations use Name.toString, whose escape test is opaque
-- in the kernel. Distinctness suffices. Neither name has to reduce to a literal.
def aName : RegionName := ⟨(`A_shared).toString⟩
def bName : RegionName := ⟨(`B_shared).toString⟩

private theorem separate : aName ≠ bName := by
  intro h
  have ne : (`A_shared).toString ≠ (`B_shared).toString := DSL.atomicName_toString_ne
  exact ne (congrArg VeriTile.Triton.Region.name h)

def product (cfg : GemmTileConfig) : Contract :=
  let a := cfg.namedA aName
  let b := cfg.namedB bName
  gemmContract supportConservative (.cta cfg.cta) a b cfg.accumC
    a.extents b.extents cfg.accumC.extents cfg.transA cfg.transB false

def gemmStep (cfg : GemmTileConfig) (R : RoundingModel) (i : Nat)
    (σ : DistState) : Option DistState := do
  let a ← (copyContract R (.cta cfg.cta) (cfg.tileA i) (cfg.namedA aName)).run σ
  let b ← (copyContract R (.cta cfg.cta) (cfg.tileB i) (cfg.namedB bName)).run a
  (product cfg).run b

private def sourceLoop (cfg : GemmTileConfig) (R : RoundingModel) (n : Nat)
    (s : Option DistState) : Option DistState :=
  (List.range n).foldl (fun acc i => acc.bind (gemmStep cfg R i)) s

private theorem source_loop_agrees (cfg : GemmTileConfig) (R : RoundingModel) (n : Nat)
    (σ : Option DistState) : OptAgreesOutsideShared cfg.cta (sourceLoop cfg R n σ)
      (cfg.runSerialLoop R supportConservative n σ) := by
  induction n with
  | zero => exact optAgreesOutsideShared_refl _ σ
  | succ n ih =>
    have steps : Erase.serialSteps (n+1) 3 =
        Erase.serialSteps n 3 ++ [(n,0),(n,1),(n,2)] := by
      simp [Erase.serialSteps, List.range_succ, List.flatMap_append]
    have h := namedStep_agrees cfg R supportConservative supportConservative_versionInvariant
      aName bName separate n ih
    unfold runSerialLoop Erase.runSteps sourceLoop at *
    rw [steps, List.foldl_append, List.range_succ, List.foldl_append]
    simp only [namedStep, runContractOpt, Option.bind_assoc] at h
    exact h

open private epilogue_copy_agrees from VeriTile.TileLang.EraseGemm

def sourceKernel (cfg : GemmTileConfig) (R : RoundingModel) (n : Nat)
    (σ : DistState) : Option DistState :=
  let init := (clearContract (.cta cfg.cta) cfg.accumC).run σ
  runContractOpt (copyContract R (.cta cfg.cta) cfg.accumC cfg.tileC) (sourceLoop cfg R n init)

theorem source_result (cfg : GemmTileConfig) (R : RoundingModel) (n : Nat)
    (σ out : DistState) (h : OptAgreesOutsideShared cfg.cta (some out)
      (cfg.runSerialKernel R supportConservative n σ)) :
    ∃ actual, sourceKernel cfg R n σ = some actual ∧ AgreesOutsideShared cfg.cta out actual := by
  have link : OptAgreesOutsideShared cfg.cta (sourceKernel cfg R n σ)
      (cfg.runSerialKernel R supportConservative n σ) :=
    epilogue_copy_agrees cfg R (source_loop_agrees cfg R n _)
  cases he : cfg.runSerialKernel R supportConservative n σ with
  | none => rw [he] at h; contradiction
  | some serial =>
    rw [he] at h link
    cases hs : sourceKernel cfg R n σ with
    | none => rw [hs] at link; contradiction
    | some actual =>
      rw [hs] at link
      exact ⟨actual, rfl, h.1.trans link.1.symm, h.2.1.trans link.2.1.symm,
        fun p hp => (h.2.2 p hp).trans (link.2.2 p hp).symm⟩

private theorem pipe_fold (ctx : Exec.Context) (f : Frame) (var : Name)
    (g b stages : Nat) (code : List Statement) (cfg : GemmTileConfig)
    (hb : 0 < b) (hs : g*b+b < 2^31) (ht : stages < 2^31)
    (fresh : var ∉ f.fixed)
    (one : ∀ i < g, ∀ σ σ', gemmStep cfg ctx.rounding i σ = some σ' →
      Exec.iteration (fun x => Exec.execStmts ctx x code) {f with memory := σ} [(var, .integer i)] =
        .ok {f with memory := σ'}) (out : DistState)
    (run : sourceLoop cfg ctx.rounding g (some f.memory) = some out) :
    Exec.execStmt ctx f (.loop [var] `T.Pipelined
        [.pos (tiles g b), .keyword `num_stages (.integer stages)] code) =
      .ok {f with memory := out} := by
  unfold sourceLoop at run
  have fold := fold_iterations f (fun x => Exec.execStmts ctx x code) var (gemmStep cfg ctx.rounding)
    g one out run
  have hi : intBound f (tiles g b) = .ok g := by
    change (do let k ← Exec.staticDim (tiles g b); pure (Int.ofNat k)) = _
    rw [exact_tiles hb hs]
    rfl
  let loop : LoopForm := ⟨.pipelined (.integer stages),
    [⟨var,.integer 0,tiles g b,.integer 1⟩],code⟩
  rw [Exec.execStmt_loop _ _ _ _ _ _ loop rfl]
  have lit (i : Nat) (h : i < 2147483648) : intBound f (.integer i) = .ok i := by
    simp [intBound, Expr.eval, h, bind, Except.bind, pure, Except.pure]
  have st := lit stages ht
  have lo : intBound f (.integer 0) = .ok 0 := lit 0 (by decide)
  have step : intBound f (.integer 1) = .ok 1 := lit 1 (by decide)
  simp [loop, Exec.runLoop, runSerial, fresh, st, hi, lo, step, bind, Except.bind, pure, Except.pure]
  exact fold

theorem gemm_iteration (R : RoundingModel) (cfg : GemmTileConfig)
    (ctx : Exec.Context) (f : Frame) (i : Nat) (var : Name)
    (a b : Value) (args : List Argument) (out : DistState)
    (mode : ctx.mode = .tileLang) (round : ctx.rounding = R) (cta : ctx.cta = cfg.cta)
    (names : List (Name × Scalar)) (eq : names = (var, .integer i) :: f.names)
    (ha : copySide .tileLang names (some a) (some (.ident `A_shared)) = .ok (cfg.tileA i))
    (hb : copySide .tileLang names (some b) (some (.ident `B_shared)) = .ok (cfg.tileB i))
    (da : copyOperand names (some (.ident `A_shared)) = .ok (cfg.namedA aName))
    (db : copyOperand names (some (.ident `B_shared)) = .ok (cfg.namedB bName))
    (hg : ∀ σ, Exec.contractFor ctx {f with names, memory := σ, fixed := var :: f.fixed}
        (.invoke `T.gemm args) = .ok (product cfg))
    (run : gemmStep cfg R i f.memory = some out) :
    Exec.iteration (fun x => Exec.execStmts ctx x
      [.invoke `T.copy [.pos a,.pos (.ident `A_shared)],
       .invoke `T.copy [.pos b,.pos (.ident `B_shared)], .invoke `T.gemm args])
      f [(var, .integer i)] = .ok {f with memory := out} := by
  subst names R
  let fi := {f with names := (var, Scalar.integer i) :: f.names, fixed := var :: f.fixed}
  obtain ⟨s₁, ra, rest⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨s₂, rb, rg⟩ := Option.bind_eq_some_iff.mp rest
  have ca := copy_ok ctx mode fi a (.ident `A_shared) (cfg.tileA i) (cfg.namedA aName) s₁ ha da
    (by rw [cta]; exact ra)
  have cb := copy_ok ctx mode {fi with memory := s₁} b (.ident `B_shared)
    (cfg.tileB i) (cfg.namedB bName) s₂ hb db (by rw [cta]; exact rb)
  have cg := invoke_ok _ (hg s₂) rg
  change (do
    let after ← Exec.execStmts ctx fi _
    pure {f with memory := after.memory}) = _
  simp only [Exec.execStmts_nil, Exec.execStmts_cons, ca, cb, bind, Except.bind]
  rw [cg]
  rfl

/-- Common last three AST statements after allocation. The scheduled GEMM
may keep multiple versions of A and B. Only the serial state is copied out. -/
theorem gemm_tail (ctx : Exec.Context) (cfg : GemmTileConfig) (f : Frame)
    (var : Name) (g b stages : Nat) (code : List Statement) (dest : Value)
    (hb : 0 < b) (hs : g*b+b < 2^31) (ht : stages < 2^31) (fresh : var ∉ f.fixed)
    (mode : ctx.mode = .tileLang) (cta : ctx.cta = cfg.cta)
    (clear : Exec.contractFor ctx f (.invoke `T.clear [.pos (.ident `C_local)]) =
      .ok (clearContract (.cta cfg.cta) cfg.accumC))
    (one : ∀ i < g, ∀ σ σ', gemmStep cfg ctx.rounding i σ = some σ' →
      Exec.iteration (fun x => Exec.execStmts ctx x code) {f with memory := σ} [(var,.integer i)] =
        .ok {f with memory := σ'})
    (src : copyOperand f.names (some (.ident `C_local)) = .ok cfg.accumC)
    (dst : copySide .tileLang f.names (some dest) (some (.ident `C_local)) = .ok cfg.tileC)
    (out : DistState)
    (run : sourceKernel cfg ctx.rounding g f.memory = some out) :
    Exec.execStmts ctx f
      [.invoke `T.clear [.pos (.ident `C_local)],
       .loop [var] `T.Pipelined [.pos (tiles g b), .keyword `num_stages (.integer stages)] code,
       .invoke `T.copy [.pos (.ident `C_local),.pos dest]] = .ok {f with memory := out} := by
  unfold sourceKernel runContractOpt at run
  obtain ⟨last, loop, finish⟩ := Option.bind_eq_some_iff.mp run
  cases start : (clearContract (.cta cfg.cta) cfg.accumC).run f.memory with
  | none =>
    rw [start, sourceLoop] at loop
    have drop (is : List Nat) :
        is.foldl (fun acc i => acc.bind (gemmStep cfg ctx.rounding i)) none = none := by
      induction is with
      | nil => rfl
      | cons i is ih => exact ih
    rw [drop] at loop
    contradiction
  | some first =>
    rw [start] at loop
    have clr := invoke_ok _ clear start
    have body := pipe_fold ctx {f with memory := first} var g b stages code cfg hb hs ht fresh one last loop
    have store := copy_ok ctx mode {f with memory := last} (.ident `C_local) dest
      cfg.accumC cfg.tileC out src dst (by rw [cta]; exact finish)
    simp only [Exec.execStmts_nil, Exec.execStmts_cons, clr, body, store, bind, Except.bind]

end
end VeriTile.TileLang.Exec.Gemm
