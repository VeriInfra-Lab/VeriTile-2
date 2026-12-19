import bench.nanogpt.embedding.tilelang.Kernels
import bench.nanogpt.embedding.Spec
import VeriTile.TileLang.Ops.Atomic
import VeriTile.Dist.Exec
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Real-semantics correctness and negative controls for TileLang nanoGPT embedding
forward and backward (K-N.3, #200) against the shared signed specification
`bench/nanogpt/embedding/Spec.lean`:

1. **In-kernel region disjointness (zero `#guard`-only premises):**
   `simpleName_toString_cases` discharges every `` (`A).toString ≠ (`B).toString ``
   inequality inside Lean's kernel using only standard axioms.
2. **Forward (`forward_cta`, `forward_grid`, `forward_grid_canonical`):**
   Direct execution of `forwardKernel N T_seq V C` through `Program.evalFloatThread`
   for any `RoundingModel R` and any duplicate-free CTA schedule covering `Fin N × Fin C`,
   proving exact agreement with `Spec.forward` under `Spec.IdsInRange` and full frame
   preservation on all cells outside `Out[0 .. N*C)`.
3. **Backward (`backward_cta_emissions`, `backward_run_exists`, `backward_correct`,
   `backward_correct_untied`, `atomicAdd_fp32_comm`, `atomicAdd_no_conflict`):**
   Executes the scalar prefix of `backwardKernel N T_seq V C` via `Expr.step`,
   elaborates both `T.atomic_add` calls via A3.6 `Statement.tileOp`, emits signed A5.6
   `VeriTile.TileLang.Ops.atomicRMW .add` events, and proves **for every complete
   concurrent S3 interleaving** (`VeriTile.Dist.Exec.Run` + `Complete`) of all `N * C`
   CTAs that `dWte` converges to `Spec.wteGradTied` (and `Spec.wteGrad` when untied),
   `dWpe` gains `Spec.wpeGrad`, and every address outside `dWte`/`dWpe` is preserved,
   explicitly handling repeated token IDs and position wrap-around `n % T_seq`.
4. **Negative controls:**
   - `storeScatter_backward_fails`: replacing `T.atomic_add` with plain global stores
     emits zero atomic ops, introduces a plain-write `Conflict` on repeated token IDs,
     is schedule-order-dependent, and overwrites rather than summing, disagreeing with
     `Spec.wteGrad` and `Spec.wteGradTied`.
   - `noPos_forward_fails`: omitting `+ Wpe[pos, c]` in `noPosForwardKernel` disagrees
     with `Spec.forward` whenever `wpe[n % T_seq, c] ≠ 0`.
   - `outOfRange_id_fails`: an out-of-range token ID violates `Spec.IdsInRange` and causes
     `forwardKernel.evalFloatThread` to fail with `"element index outside region"`.

Claim boundary: real-arithmetic semantics (store rounding abstracted via `RoundingModel R`
on forward; exact real atomic addition on `.fp32` cells via A5.6 `AtomicKind.add.apply`
on backward); no claim about IEEE-754 rounding error or GPU runtime execution. -/
namespace VeriTile.Bench.NanoGPT.Embedding.Tile

open scoped BigOperators
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.NanoGPT.Embedding

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 4000000

/-! ### 1. In-kernel region-name disjointness & basic arithmetic helpers -/

/-- Global memory address for buffer `name` at linear offset `off` on rank 0. -/
def addr (name : Lean.Name) (off : Nat := 0) : Addr :=
  ⟨.global 0, ⟨name.toString⟩, off⟩

/-- In-kernel case split for `(Lean.Name.str .anonymous s).toString`: either unescaped `s`
or guillemet-escaped `«s»`, without invoking opaque string-scan predicates in the kernel. -/
private theorem simpleName_toString_cases (s : String) :
    (Lean.Name.str .anonymous s).toString = s ∨
      (Lean.Name.str .anonymous s).toString =
        Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString := by
  unfold Lean.Name.toString Lean.Name.toStringWithToken
  suffices h : ∀ esc : Bool,
      Lean.Name.toStringWithSep "." esc (.str .anonymous s) = s ∨
        Lean.Name.toStringWithSep "." esc (.str .anonymous s) =
          Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString from h _
  intro esc
  cases esc with
  | false => exact Or.inl rfl
  | true =>
    change (Lean.Name.escapePart s false).getD s = s ∨
      (Lean.Name.escapePart s false).getD s =
        Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString
    unfold Lean.Name.escapePart
    split
    · split
      · exact Or.inl rfl
      · split
        · exact Or.inl rfl
        · exact Or.inr rfl
    · exact Or.inr rfl

private theorem simpleName_toString_ne {s₁ s₂ : String}
    (h1 : s₁ ≠ s₂)
    (h2 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂)
    (h4 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
          Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) :
    (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString := by
  rcases simpleName_toString_cases s₁ with ha | ha <;>
    rcases simpleName_toString_cases s₂ with hb | hb <;>
    rw [ha, hb]
  · exact h1
  · exact h2
  · exact h3
  · exact h4

/-- In-kernel address inequality for any two distinct simple buffer names, with zero
external premises. -/
theorem addr_ne_of_simple {s₁ s₂ : String} {i j : Nat}
    (h1 : s₁ ≠ s₂)
    (h2 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂)
    (h4 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
          Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) :
    addr (Lean.Name.str .anonymous s₁) i ≠ addr (Lean.Name.str .anonymous s₂) j :=
  fun h => simpleName_toString_ne h1 h2 h3 h4 (congrArg (fun a => a.region.name) h)

theorem addr_ne_of_offset {a : Lean.Name} {i j : Nat} (h : i ≠ j) :
    addr a i ≠ addr a j :=
  fun heq => h (congrArg Addr.offset heq)

private theorem row_off_inj {r₁ r₂ c₁ c₂ C : Nat}
    (hc₁ : c₁ < C) (hc₂ : c₂ < C) (h : r₁ * C + c₁ = r₂ * C + c₂) :
    r₁ = r₂ ∧ c₁ = c₂ := by
  have hm := congrArg (· % C) h
  simp only [add_comm (r₁ * C), add_comm (r₂ * C), Nat.add_mul_mod_self_right,
    Nat.mod_eq_of_lt hc₁, Nat.mod_eq_of_lt hc₂] at hm
  subst hm
  exact ⟨Nat.eq_of_mul_eq_mul_right (by omega) (Nat.add_right_cancel h), rfl⟩

private theorem int64_toInt_ofInt_eq {z : Int} (h0 : 0 ≤ z) (hlt : z < 2 ^ 63) :
    (Int64.ofInt z).toInt = z := by
  rw [Int64.toInt_ofInt]
  have hsize : Int64.size = 2 ^ 64 := by decide
  rw [hsize]
  unfold Int.bmod
  have hmod : z % ((2 ^ 64 : Nat) : Int) = z := Int.emod_eq_of_lt h0 (by omega)
  rw [hmod]
  dsimp only
  rw [if_pos (by omega)]

private theorem select1D_int64 (name : Lean.Name) (N : Nat) (n : Fin N) :
    Expr.Region.select { base := addr name 0, axes := [⟨N, 1⟩], dtype := .int, int64 := true }
      [.point (n.val : Int)] =
      .ok { base := addr name n.val, axes := [], dtype := .int, int64 := true } := by
  have h0 : decide ((0 : Int) ≤ (n.val : Int)) = true := decide_eq_true (Int.natCast_nonneg n.val)
  have hN : decide ((n.val : Int) < (N : Int)) = true := decide_eq_true (Int.ofNat_lt.mpr n.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    h0, hN, Bool.and_self, Int.toNat_natCast, Nat.mul_one, Nat.zero_add,
    addr, beq_self_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]

private theorem select2D_fp32 (name : Lean.Name) (R C : Nat) (r : Int) (hr0 : 0 ≤ r)
    (hrR : r < R) (c : Fin C) :
    Expr.Region.select { base := addr name 0, axes := [⟨R, C⟩, ⟨C, 1⟩], dtype := .fp32 }
      [.point r, .point (c.val : Int)] =
      .ok { base := addr name (r.toNat * C + c.val), axes := [], dtype := .fp32 } := by
  have h1 : decide ((0 : Int) ≤ r) = true := decide_eq_true hr0
  have h2 : decide (r < (R : Int)) = true := decide_eq_true hrR
  have h3 : decide ((0 : Int) ≤ (c.val : Int)) = true := decide_eq_true (Int.natCast_nonneg c.val)
  have h4 : decide ((c.val : Int) < (C : Int)) = true := decide_eq_true (Int.ofNat_lt.mpr c.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    h1, h2, h3, h4, Bool.and_self, Int.toNat_natCast, Nat.mul_one, Nat.zero_add,
    addr, beq_self_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]

private theorem select2D_fp32_oob (name : Lean.Name) (R C : Nat) (r : Int)
    (hoob : r < 0 ∨ (R : Int) ≤ r) (c : Fin C) :
    Expr.Region.select { base := addr name 0, axes := [⟨R, C⟩, ⟨C, 1⟩], dtype := .fp32 }
      [.point r, .point (c.val : Int)] =
      .error "element index outside region" := by
  have hcond : (decide ((0 : Int) ≤ r) && decide (r < (R : Int))) = false := by
    cases hoob with
    | inl hlt =>
      have h1 : decide ((0 : Int) ≤ r) = false := decide_eq_false (by omega)
      simp [h1]
    | inr hge =>
      have h2 : decide (r < (R : Int)) = false := decide_eq_false (by omega)
      simp [h2]
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons,
    hcond, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]

/-! ### 2. Forward kernel (`forwardKernel`) -/

private def idxView (N : Nat) : Expr.Scalar :=
  .region { base := addr `Idx 0, axes := [⟨N, 1⟩], dtype := .int, int64 := true }

private def matView (name : Lean.Name) (R C : Nat) : Expr.Scalar :=
  .region { base := addr name 0, axes := [⟨R, C⟩, ⟨C, 1⟩], dtype := .fp32 }

private def fwdFrame (R : RoundingModel) (N T_seq V C : Nat) (n : Fin N) (c : Fin C)
    (s : DistState) : Expr.Frame :=
  { memory := s
    names := [ (`c, .integer c.val), (`n, .integer n.val)
             , (`Idx, idxView N), (`Wte, matView `Wte V C)
             , (`Wpe, matView `Wpe T_seq C), (`Out, matView `Out N C) ]
    fixed := [`Idx, `Wte, `Wpe, `Out, `n, `c]
    floats := some (.real R) }

private theorem forwardKernel_context (N T_seq V C : Nat) :
    (forwardKernel N T_seq V C).kernelContext =
      .ok ⟨[.integer N, .integer C], [`n, `c], [.integer 1, .integer 1, .integer 1]⟩ := by
  with_unfolding_all rfl

private theorem forwardKernel_allocations (N T_seq V C : Nat) :
    (forwardKernel N T_seq V C).allocations = .ok [] := by
  with_unfolding_all rfl

open private deviceStep parameter globalTensor region dims from VeriTile.TileLang.DSL.Expr in
private theorem evalDirectForwardCommon (R : RoundingModel) (N T_seq V C : Nat)
    (hN : N ≤ 2 ^ 31) (hC : C ≤ 2 ^ 31)
    (n : Fin N) (c : Fin C) (s : DistState) (hr : 0 < s.numRanks)
    (name : Lean.Name) (body : List Statement)
    (p : Program)
    (hmode : p.mode = .tileLang)
    (hacc : p.accepted = true)
    (hdef : p.definition = .direct ⟨name, [.required `Idx, .required `Wte, .required `Wpe], [
      .annotate `Idx (.list [.integer N]) (.ident `T.int64),
      .annotate `Wte (.list [.integer V, .integer C]) (.ident `T.float32),
      .annotate `Wpe (.list [.integer T_seq, .integer C]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer N, .integer C]), .pos (.ident `T.float32)]),
      .kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c] body,
      .ret (.ident `Out)
    ]⟩)
    (hctx : p.kernelContext = .ok ⟨[.integer N, .integer C], [`n, `c], [.integer 1, .integer 1, .integer 1]⟩)
    (halloc : p.allocations = .ok []) :
    p.evalFloatThread R ⟨0, [n.val, c.val]⟩ 0 s =
      (do
        let f ← body.foldlM Expr.step (fwdFrame R N T_seq V C n c s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  rw [hmode, hacc, hdef, hctx, halloc]
  have h1 : decide (0 < s.numRanks) = true := decide_eq_true hr
  have h2 : decide (n.val < N) = true := decide_eq_true n.isLt
  have h3 : decide (N ≤ 2 ^ 31) = true := decide_eq_true hN
  have h4 : decide (c.val < C) = true := decide_eq_true c.isLt
  have h5 : decide (C ≤ 2 ^ 31) = true := decide_eq_true hC
  have hpre : Params.readPrelude {} [
      .annotate `Idx (.list [.integer N]) (.ident `T.int64),
      .annotate `Wte (.list [.integer V, .integer C]) (.ident `T.float32),
      .annotate `Wpe (.list [.integer T_seq, .integer C]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer N, .integer C]), .pos (.ident `T.float32)])] =
      .ok { dims := [],
            annotations := [ (`Idx, .list [.integer N], .ident `T.int64)
                           , (`Wte, .list [.integer V, .integer C], .ident `T.float32)
                           , (`Wpe, .list [.integer T_seq, .integer C], .ident `T.float32) ],
            created := [(`Out, .list [.integer N, .integer C], .ident `T.float32)] } := by
    with_unfolding_all rfl
  have hdecls : [Parameter.required `Idx, Parameter.required `Wte, Parameter.required `Wpe].mapM
      (parameter 0 [ (`Idx, .list [.integer N], .ident `T.int64)
                   , (`Wte, .list [.integer V, .integer C], .ident `T.float32)
                   , (`Wpe, .list [.integer T_seq, .integer C], .ident `T.float32) ]) =
      .ok [(`Idx, idxView N), (`Wte, matView `Wte V C), (`Wpe, matView `Wpe T_seq C)] := by
    have h1' : parameter 0 [ (`Idx, .list [.integer N], .ident `T.int64)
                           , (`Wte, .list [.integer V, .integer C], .ident `T.float32)
                           , (`Wpe, .list [.integer T_seq, .integer C], .ident `T.float32) ]
        (.required `Idx) = .ok (`Idx, idxView N) := by
      simp [parameter, globalTensor, region, dims, Expr.denseAxes, idxView, addr,
        bind, pure, Except.bind, Except.pure]
    have h2' : parameter 0 [ (`Idx, .list [.integer N], .ident `T.int64)
                           , (`Wte, .list [.integer V, .integer C], .ident `T.float32)
                           , (`Wpe, .list [.integer T_seq, .integer C], .ident `T.float32) ]
        (.required `Wte) = .ok (`Wte, matView `Wte V C) := by
      have hlk : List.lookup `Wte [ (`Idx, Value.list [.integer N], Value.ident `T.int64)
                                  , (`Wte, Value.list [.integer V, .integer C], Value.ident `T.float32)
                                  , (`Wpe, Value.list [.integer T_seq, .integer C], Value.ident `T.float32) ] =
          some (Value.list [.integer V, .integer C], Value.ident `T.float32) := by
        with_unfolding_all rfl
      simp only [parameter, hlk, globalTensor, region, dims,
        List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
        Expr.denseAxes, List.prod_cons, List.prod_nil, Nat.mul_one, matView, addr,
        bind, pure, Except.bind, Except.pure]
    have h3' : parameter 0 [ (`Idx, .list [.integer N], .ident `T.int64)
                           , (`Wte, .list [.integer V, .integer C], .ident `T.float32)
                           , (`Wpe, .list [.integer T_seq, .integer C], .ident `T.float32) ]
        (.required `Wpe) = .ok (`Wpe, matView `Wpe T_seq C) := by
      have hlk : List.lookup `Wpe [ (`Idx, Value.list [.integer N], Value.ident `T.int64)
                                  , (`Wte, Value.list [.integer V, .integer C], Value.ident `T.float32)
                                  , (`Wpe, Value.list [.integer T_seq, .integer C], Value.ident `T.float32) ] =
          some (Value.list [.integer T_seq, .integer C], Value.ident `T.float32) := by
        with_unfolding_all rfl
      simp only [parameter, hlk, globalTensor, region, dims,
        List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
        Expr.denseAxes, List.prod_cons, List.prod_nil, Nat.mul_one, matView, addr,
        bind, pure, Except.bind, Except.pure]
    simp only [List.mapM, List.mapM.loop, h1', h2', h3', List.reverse, List.reverseAux,
      bind, pure, Except.bind, Except.pure]
  have houts : [(`Out, Value.list [.integer N, .integer C], Value.ident `T.float32)].mapM
      (globalTensor 0) = .ok [(`Out, matView `Out N C)] := by
    simp only [List.mapM, List.mapM.loop, globalTensor, region, dims,
      Expr.denseAxes, List.prod_cons, List.prod_nil, Nat.mul_one,
      List.reverse, List.reverseAux, matView, addr,
      bind, pure, Except.bind, Except.pure]
  have hpreOf : Params.preludeOf [
      .annotate `Idx (.list [.integer N]) (.ident `T.int64),
      .annotate `Wte (.list [.integer V, .integer C]) (.ident `T.float32),
      .annotate `Wpe (.list [.integer T_seq, .integer C]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer N, .integer C]), .pos (.ident `T.float32)]),
      .kernel [.pos (.integer N), .pos (.integer C), .keyword `threads (.integer 1)] [`n, `c] body,
      .ret (.ident `Out)] =
      [ .annotate `Idx (.list [.integer N]) (.ident `T.int64),
        .annotate `Wte (.list [.integer V, .integer C]) (.ident `T.float32),
        .annotate `Wpe (.list [.integer T_seq, .integer C]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer N, .integer C]), .pos (.ident `T.float32)]) ] := rfl
  simp only [hpreOf, hpre, hdecls, houts, h1, h2, h3, h4, h5, Bool.and_true,
    List.zip, List.zipWith, List.forIn_cons, List.forIn_nil, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]
  have hbody : body.foldlM (deviceStep [] ⟨0, [n.val, c.val]⟩ 0) (fwdFrame R N T_seq V C n c s) =
      body.foldlM Expr.step (fwdFrame R N T_seq V C n c s) := by
    have hstepEq : deviceStep [] ⟨0, [n.val, c.val]⟩ 0 = Expr.step := by
      funext f st; unfold deviceStep
      cases st with
      | assign p v => cases p <;> cases v <;> simp [List.find?]
      | _ => rfl
    rw [hstepEq]
  have hcond : (Mode.tileLang == Mode.tileLang) = true := rfl
  simp only [hcond, List.length, List.drop, List.all, List.filterMap, List.lookup,
    List.map, List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.prod_cons, List.prod_nil,
    List.cons_append, List.nil_append, Option.isSome, Bool.and_true, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]
  change (if ([`Idx, `Wte, `Wpe, `Out, `n, `c] : List Lean.Name).Nodup then
      (do
        let f ← body.foldlM (deviceStep [] ⟨0, [n.val, c.val]⟩ 0) (fwdFrame R N T_seq V C n c s)
        pure f.memory : Except String DistState)
    else throw "duplicate buffer or grid binder") = _
  rw [if_pos (by decide), hbody]
  rfl

private theorem runForwardBody (R : RoundingModel) (N T_seq V C : Nat)
    (hN : N ≤ 2 ^ 31) (hC : C ≤ 2 ^ 31)
    (n : Fin N) (c : Fin C) (s : DistState) (hr : 0 < s.numRanks) :
    (forwardKernel N T_seq V C).evalFloatThread R ⟨0, [n.val, c.val]⟩ 0 s =
      (do
        let f ← (forwardBody T_seq).foldlM Expr.step (fwdFrame R N T_seq V C n c s)
        pure f.memory : Except String DistState) :=
  evalDirectForwardCommon R N T_seq V C hN hC n c s hr `embedding_forward (forwardBody T_seq)
    (forwardKernel N T_seq V C) rfl (forwardKernel_accepted N T_seq V C) rfl
    (forwardKernel_context N T_seq V C) (forwardKernel_allocations N T_seq V C)

open private read from VeriTile.TileLang.DSL.Expr in
private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read (fwdFrame R 1 1 1 1 ⟨0, Nat.zero_lt_one⟩ ⟨0, Nat.zero_lt_one⟩
      { DistState.single default with cell := fun _ => v })
    { base := addr `Wte 0, axes := [], dtype := .fp32 }

open private read from VeriTile.TileLang.DSL.Expr in
private def readInt64Cell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read (fwdFrame R 1 1 1 1 ⟨0, Nat.zero_lt_one⟩ ⟨0, Nat.zero_lt_one⟩
      { DistState.single default with cell := fun _ => v })
    { base := addr `Idx 0, axes := [], dtype := .int, int64 := true }

open private lookupView assign from VeriTile.TileLang.DSL.Expr in
private theorem stepTok (R : RoundingModel) (N T_seq V C : Nat) (n : Fin N) (c : Fin C)
    (s : DistState) (z : Int) (hz0 : 0 ≤ z) (hz63 : z < 2 ^ 63)
    (hIdx : s.cell (addr `Idx n.val) = .of .int z) :
    Expr.step (fwdFrame R N T_seq V C n c s)
      (.assign (.variable `tok) (.index `Idx [.atIndex (.ident `n)])) =
      .ok { fwdFrame R N T_seq V C n c s with
            names := (`tok, .int64 z) :: (fwdFrame R N T_seq V C n c s).names } := by
  have hlk : lookupView (fwdFrame R N T_seq V C n c s) `Idx =
      .ok { base := addr `Idx 0, axes := [⟨N, 1⟩], dtype := .int, int64 := true } := by
    with_unfolding_all rfl
  have hsub : Expr.subscripts (fwdFrame R N T_seq V C n c s) [.atIndex (.ident `n)] =
      .ok [.point (n.val : Int)] := by
    with_unfolding_all rfl
  have heval : Expr.eval (fwdFrame R N T_seq V C n c s) (.index `Idx [.atIndex (.ident `n)]) =
      .ok (.int64 z) := by
    have hread : Expr.eval (fwdFrame R N T_seq V C n c s) (.index `Idx [.atIndex (.ident `n)]) =
        readInt64Cell R (s.cell (addr `Idx n.val)) := by
      rw [Expr.eval, hlk, hsub]
      simp only [bind, Except.bind, select1D_int64 `Idx N n]
      with_unfolding_all rfl
    rw [hread, hIdx]
    change Except.ok (Expr.Scalar.int64 (Int64.ofInt z).toInt) = .ok (.int64 z)
    rw [int64_toInt_ofInt_eq hz0 hz63]
  rw [Expr.step]
  simp only [heval, bind, Except.bind]
  with_unfolding_all rfl

open private intOf signed int32 binary from VeriTile.TileLang.DSL.Expr in
private theorem evalModInt32 (nVal T_seq : Nat) (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (fl : Option Expr.Floats) :
    binary fl .mod (.integer (nVal : Int)) (.integer (T_seq : Int)) =
      .ok (.integer ((nVal % T_seq : Nat) : Int)) := by
  have hb0 : ((T_seq : Int) == 0) = false := beq_false_of_ne (by omega)
  have hbpos : (T_seq : Int) > 0 := by omega
  have hnotfd : (Binary.mod == Binary.floorDiv) = false := rfl
  have hrem : (nVal : Int) - (T_seq : Int) * ((nVal : Int) / (T_seq : Int)) =
      ((nVal % T_seq : Nat) : Int) := by
    have hdiv : (nVal : Int) / (T_seq : Int) = ((nVal / T_seq : Nat) : Int) := rfl
    rw [hdiv]
    have hnat := Nat.div_add_mod nVal T_seq
    omega
  have hlt : nVal % T_seq < T_seq := Nat.mod_lt nVal hT
  have hlo : decide ((-(2 ^ 31 : Int)) ≤ ((nVal % T_seq : Nat) : Int)) = true :=
    decide_eq_true (by omega)
  have hhi : decide (((nVal % T_seq : Nat) : Int) < (2 ^ 31 : Int)) = true :=
    decide_eq_true (by omega)
  unfold binary
  simp only [intOf, hb0, hbpos, hnotfd, hrem, signed, int32, hlo, hhi, Bool.and_self,
    Bool.or_false, Bool.false_eq_true, ↓reduceIte, pure, Except.pure, bind, Except.bind]

open private assign from VeriTile.TileLang.DSL.Expr in
private theorem stepPos (f : Expr.Frame) (nVal T_seq : Nat) (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (hn : f.names.lookup `n = some (.integer (nVal : Int)))
    (hnotFixed : `pos ∉ f.fixed)
    (hnotBound : f.names.lookup `pos = none) :
    Expr.step f (.assign (.variable `pos) (.binary .mod (.ident `n) (.integer T_seq))) =
      .ok { f with names := (`pos, .integer ((nVal % T_seq : Nat) : Int)) :: f.names } := by
  have hevalN : Expr.eval f (.ident `n) = .ok (.integer (nVal : Int)) := by
    simp [Expr.eval, hn, pure, Except.pure]
  have hevalT : Expr.eval f (.integer T_seq) = .ok (.integer (T_seq : Int)) := by
    have hlt : T_seq < 2147483648 := by omega
    simp [Expr.eval, hlt, bind, Except.bind, pure, Except.pure]
  have hevalMod : Expr.eval f (.binary .mod (.ident `n) (.integer T_seq)) =
      .ok (.integer ((nVal % T_seq : Nat) : Int)) := by
    rw [Expr.eval, hevalN, hevalT]
    · simp only [bind, Except.bind]
      exact evalModInt32 nVal T_seq hT hT31 f.floats
    all_goals intro h; cases h
  rw [Expr.step]
  simp only [hevalMod, bind, Except.bind]
  unfold assign
  simp [hnotFixed, hnotBound, bind, Except.bind, pure, Except.pure]

private def fwdAfterPos (R : RoundingModel) (N T_seq V C : Nat) (n : Fin N) (c : Fin C)
    (s : DistState) (z : Int) : Expr.Frame :=
  { fwdFrame R N T_seq V C n c s with
    names := (`pos, .integer ((n.val % T_seq : Nat) : Int)) ::
             (`tok, .int64 z) :: (fwdFrame R N T_seq V C n c s).names }

open private lookupView from VeriTile.TileLang.DSL.Expr in
private theorem evalWteCell (R : RoundingModel) (N T_seq V C : Nat) (n : Fin N) (c : Fin C)
    (s : DistState) (z : Int) (hz0 : 0 ≤ z) (hzV : z < V) (w : ℝ)
    (hw : s.cell (addr `Wte (z.toNat * C + c.val)) = .of .fp32 (some w)) :
    Expr.eval (fwdAfterPos R N T_seq V C n c s z)
      (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)]) =
      .ok (.float .fp32 (some w)) := by
  have hlk : lookupView (fwdAfterPos R N T_seq V C n c s z) `Wte =
      .ok { base := addr `Wte 0, axes := [⟨V, C⟩, ⟨C, 1⟩], dtype := .fp32 } := by
    with_unfolding_all rfl
  have hsub : Expr.subscripts (fwdAfterPos R N T_seq V C n c s z)
      [.atIndex (.ident `tok), .atIndex (.ident `c)] =
      .ok [.point z, .point (c.val : Int)] := by
    with_unfolding_all rfl
  have hread : Expr.eval (fwdAfterPos R N T_seq V C n c s z)
      (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)]) =
      readFpCell R (s.cell (addr `Wte (z.toNat * C + c.val))) := by
    rw [Expr.eval, hlk, hsub]
    simp only [bind, Except.bind, select2D_fp32 `Wte V C z hz0 hzV c]
    with_unfolding_all rfl
  rw [hread, hw]
  with_unfolding_all rfl

open private lookupView from VeriTile.TileLang.DSL.Expr in
private theorem evalWpeCell (R : RoundingModel) (N T_seq V C : Nat) (hT : 0 < T_seq)
    (n : Fin N) (c : Fin C) (s : DistState) (z : Int) (p : ℝ)
    (hp : s.cell (addr `Wpe ((n.val % T_seq) * C + c.val)) = .of .fp32 (some p)) :
    Expr.eval (fwdAfterPos R N T_seq V C n c s z)
      (.index `Wpe [.atIndex (.ident `pos), .atIndex (.ident `c)]) =
      .ok (.float .fp32 (some p)) := by
  have hlk : lookupView (fwdAfterPos R N T_seq V C n c s z) `Wpe =
      .ok { base := addr `Wpe 0, axes := [⟨T_seq, C⟩, ⟨C, 1⟩], dtype := .fp32 } := by
    with_unfolding_all rfl
  have hsub : Expr.subscripts (fwdAfterPos R N T_seq V C n c s z)
      [.atIndex (.ident `pos), .atIndex (.ident `c)] =
      .ok [.point ((n.val % T_seq : Nat) : Int), .point (c.val : Int)] := by
    with_unfolding_all rfl
  have hread : Expr.eval (fwdAfterPos R N T_seq V C n c s z)
      (.index `Wpe [.atIndex (.ident `pos), .atIndex (.ident `c)]) =
      readFpCell R (s.cell (addr `Wpe ((n.val % T_seq) * C + c.val))) := by
    rw [Expr.eval, hlk, hsub]
    have hsel := select2D_fp32 `Wpe T_seq C ((n.val % T_seq : Nat) : Int)
      (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (Nat.mod_lt n.val hT)) c
    simp only [Int.toNat_natCast] at hsel
    simp only [bind, Except.bind, hsel]
    with_unfolding_all rfl
  rw [hread, hp]
  with_unfolding_all rfl

open private lookupView assign from VeriTile.TileLang.DSL.Expr in
/-- **Per-CTA forward correctness (TileLang).** For any dimensions `0 < T_seq < 2^31`,
`N ≤ 2^31`, `V ≤ 2^63`, `C ≤ 2^31`, any `RoundingModel R`, any in-range token IDs
`Spec.IdsInRange V raw`, and any CTA `(n, c) : Fin N × Fin C`, executing
`forwardKernel N T_seq V C` (which has `TL_ENABLE_FAST_MATH: False` by
`forwardKernel_fastMath`) via `Program.evalFloatThread` succeeds and updates only
`Out[n * C + c]` with `Expr.storeCell R (.global 0) .fp32 .fp32 (some (Spec.forward ...))`. -/
theorem forward_cta (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hN : N ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) (hC : C ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (wte : Fin V → Fin C → ℝ) (wpe : Fin T_seq → Fin C → ℝ)
    (n : Fin N) (c : Fin C)
    (hIdx : s.cell (addr `Idx n.val) = .of .int (raw n))
    (hWte : s.cell (addr `Wte ((Spec.ids raw hRange n).val * C + c.val)) =
      .of .fp32 (some (wte (Spec.ids raw hRange n) c)))
    (hWpe : s.cell (addr `Wpe ((n.val % T_seq) * C + c.val)) =
      .of .fp32 (some (wpe ⟨n.val % T_seq, Nat.mod_lt _ hT⟩ c))) :
    (forwardKernel N T_seq V C).evalFloatThread R ⟨0, [n.val, c.val]⟩ 0 s =
      .ok (s.putCell (addr `Out (n.val * C + c.val))
        (Expr.storeCell R (.global 0) .fp32 .fp32
          (some (Spec.forward hT (Spec.ids raw hRange) wte wpe n c)))) := by
  have _ := forwardKernel_fastMath N T_seq V C
  have hrn := hRange n
  have hz63 : raw n < 2 ^ 63 := by omega
  rw [runForwardBody R N T_seq V C hN hC n c s hr]
  unfold forwardBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  rw [stepTok R N T_seq V C n c s (raw n) hrn.1 hz63 hIdx]
  simp only [bind, Except.bind]
  have hpos := stepPos
    { fwdFrame R N T_seq V C n c s with
      names := (`tok, .int64 (raw n)) :: (fwdFrame R N T_seq V C n c s).names }
    n.val T_seq hT hT31 (by rfl) (by simp [fwdFrame]) (by rfl)
  rw [hpos]
  simp only [pure, Except.pure]
  have hWteEval := evalWteCell R N T_seq V C n c s (raw n) hrn.1 hrn.2
    (wte (Spec.ids raw hRange n) c) hWte
  have hWpeEval := evalWpeCell R N T_seq V C hT n c s (raw n)
    (wpe ⟨n.val % T_seq, Nat.mod_lt _ hT⟩ c) hWpe
  have hSum : Expr.eval (fwdAfterPos R N T_seq V C n c s (raw n))
      (.binary .add
        (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)])
        (.index `Wpe [.atIndex (.ident `pos), .atIndex (.ident `c)])) =
      .ok (.float .fp32 (some (Spec.forward hT (Spec.ids raw hRange) wte wpe n c))) := by
    rw [Expr.eval, hWteEval, hWpeEval]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  have hlkOut : lookupView (fwdAfterPos R N T_seq V C n c s (raw n)) `Out =
      .ok { base := addr `Out 0, axes := [⟨N, C⟩, ⟨C, 1⟩], dtype := .fp32 } := by
    with_unfolding_all rfl
  have hsubOut : Expr.subscripts (fwdAfterPos R N T_seq V C n c s (raw n))
      [.atIndex (.ident `n), .atIndex (.ident `c)] =
      .ok [.point (n.val : Int), .point (c.val : Int)] := by
    with_unfolding_all rfl
  have hselOut := select2D_fp32 `Out N C (n.val : Int) (Int.natCast_nonneg _)
    (Int.ofNat_lt.mpr n.isLt) c
  simp only [Int.toNat_natCast] at hselOut
  have hst3 : Expr.step
      { memory := (fwdFrame R N T_seq V C n c s).memory
        names := (`pos, .integer ((n.val % T_seq : Nat) : Int)) ::
                 (`tok, .int64 (raw n)) :: (fwdFrame R N T_seq V C n c s).names
        fixed := (fwdFrame R N T_seq V C n c s).fixed
        floats := (fwdFrame R N T_seq V C n c s).floats }
      (.assign (.index `Out [.atIndex (.ident `n), .atIndex (.ident `c)])
        (.binary .add
          (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)])
          (.index `Wpe [.atIndex (.ident `pos), .atIndex (.ident `c)]))) =
      .ok { fwdAfterPos R N T_seq V C n c s (raw n) with
            memory := s.putCell (addr `Out (n.val * C + c.val))
              (Expr.storeCell R (.global 0) .fp32 .fp32
                (some (Spec.forward hT (Spec.ids raw hRange) wte wpe n c))) } := by
    change Expr.step (fwdAfterPos R N T_seq V C n c s (raw n)) _ = _
    simp only [Expr.step, bind, Except.bind, pure, Except.pure, hSum, assign, hlkOut, hsubOut, hselOut]
    with_unfolding_all rfl
  rw [hst3]

/-- Sequential execution of a list of 2D CTAs of `forwardKernel N T_seq V C` on `DistState`. -/
def runForwardGrid (R : RoundingModel) (N T_seq V C : Nat) :
    List (Fin N × Fin C) → DistState → Except String DistState
  | [], s => .ok s
  | (n, c) :: rest, s => do
      let s' ← (forwardKernel N T_seq V C).evalFloatThread R ⟨0, [n.val, c.val]⟩ 0 s
      runForwardGrid R N T_seq V C rest s'

private theorem out_ne_idx (i j : Nat) : addr `Out i ≠ addr `Idx j :=
  addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)

private theorem out_ne_wte (i j : Nat) : addr `Out i ≠ addr `Wte j :=
  addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)

private theorem out_ne_wpe (i j : Nat) : addr `Out i ≠ addr `Wpe j :=
  addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)

private theorem runForwardGrid_prefix (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hN : N ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) (hC : C ≤ 2 ^ 31)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (wte : Fin V → Fin C → ℝ) (wpe : Fin T_seq → Fin C → ℝ)
    (order : List (Fin N × Fin C)) (hnodup : order.Nodup)
    (s : DistState) (hr : 0 < s.numRanks)
    (hIdx : ∀ p ∈ order, s.cell (addr `Idx p.1.val) = .of .int (raw p.1))
    (hWte : ∀ p ∈ order,
      s.cell (addr `Wte ((Spec.ids raw hRange p.1).val * C + p.2.val)) =
        .of .fp32 (some (wte (Spec.ids raw hRange p.1) p.2)))
    (hWpe : ∀ p ∈ order,
      s.cell (addr `Wpe ((p.1.val % T_seq) * C + p.2.val)) =
        .of .fp32 (some (wpe ⟨p.1.val % T_seq, Nat.mod_lt _ hT⟩ p.2))) :
    ∃ sFinal, runForwardGrid R N T_seq V C order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ p ∈ order, sFinal.cell (addr `Out (p.1.val * C + p.2.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32
          (some (Spec.forward hT (Spec.ids raw hRange) wte wpe p.1 p.2))) ∧
      (∀ a : Addr, (∀ p ∈ order, a ≠ addr `Out (p.1.val * C + p.2.val)) → sFinal.cell a = s.cell a) := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, rfl, by simp, by simp⟩
  | cons p rest ih =>
      rcases p with ⟨n, c⟩
      rcases List.nodup_cons.mp hnodup with ⟨hpnot, hnodup_rest⟩
      have hstep := forward_cta R hT hT31 hN hV hC s hr raw hRange wte wpe n c
        (hIdx (n, c) List.mem_cons_self)
        (hWte (n, c) List.mem_cons_self)
        (hWpe (n, c) List.mem_cons_self)
      let s' := s.putCell (addr `Out (n.val * C + c.val))
        (Expr.storeCell R (.global 0) .fp32 .fp32
          (some (Spec.forward hT (Spec.ids raw hRange) wte wpe n c)))
      have hr' : 0 < s'.numRanks := hr
      have hIdx' : ∀ q ∈ rest, s'.cell (addr `Idx q.1.val) = .of .int (raw q.1) := by
        intro q hq
        simp [s', DistState.putCell, (out_ne_idx _ _).symm, hIdx q (List.mem_cons_of_mem _ hq)]
      have hWte' : ∀ q ∈ rest,
          s'.cell (addr `Wte ((Spec.ids raw hRange q.1).val * C + q.2.val)) =
            .of .fp32 (some (wte (Spec.ids raw hRange q.1) q.2)) := by
        intro q hq
        simp [s', DistState.putCell, (out_ne_wte _ _).symm, hWte q (List.mem_cons_of_mem _ hq)]
      have hWpe' : ∀ q ∈ rest,
          s'.cell (addr `Wpe ((q.1.val % T_seq) * C + q.2.val)) =
            .of .fp32 (some (wpe ⟨q.1.val % T_seq, Nat.mod_lt _ hT⟩ q.2)) := by
        intro q hq
        simp [s', DistState.putCell, (out_ne_wpe _ _).symm, hWpe q (List.mem_cons_of_mem _ hq)]
      obtain ⟨sFinal, hRun, hRanks, hOut, hFrame⟩ := ih hnodup_rest s' hr' hIdx' hWte' hWpe'
      refine ⟨sFinal, ?_, hRanks, ?_, ?_⟩
      · simp only [runForwardGrid, hstep, bind, Except.bind]
        exact hRun
      · intro q hq
        by_cases hmem : q ∈ rest
        · exact hOut q hmem
        · have hEq : q = (n, c) := (List.mem_cons.mp hq).resolve_right hmem
          subst hEq
          have hno : ∀ r ∈ rest, addr `Out (n.val * C + c.val) ≠ addr `Out (r.1.val * C + r.2.val) := by
            intro r hr_mem heq
            have hoff := congrArg Addr.offset heq
            obtain ⟨hnEq, hcEq⟩ := row_off_inj c.isLt r.2.isLt hoff
            have hpair : (n, c) = r := Prod.ext (Fin.ext hnEq) (Fin.ext hcEq)
            exact hpnot (hpair ▸ hr_mem)
          rw [hFrame _ hno]
          simp [s', DistState.putCell]
      · intro a ha
        have hrest : ∀ r ∈ rest, a ≠ addr `Out (r.1.val * C + r.2.val) :=
          fun r hr_mem => ha r (List.mem_cons_of_mem _ hr_mem)
        have hpne : a ≠ addr `Out (n.val * C + c.val) := ha (n, c) List.mem_cons_self
        rw [hFrame a hrest]
        simp [s', DistState.putCell, hpne]

/-- **Headline (TileLang forward, whole-grid, arbitrary permutation schedule).**
For any dimensions `0 < T_seq < 2^31`, `N ≤ 2^31`, `V ≤ 2^63`, `C ≤ 2^31`, any
`RoundingModel R`, any duplicate-free CTA schedule `order : List (Fin N × Fin C)` covering
the entire 2D launch grid, and any in-range token IDs `Spec.IdsInRange V raw`,
`runForwardGrid` succeeds, writes `Out[n * C + c] = Expr.storeCell R ... (Spec.forward ...)`
for every `(n, c)`, and preserves every address outside `Out[0 .. N*C)` (zero region-name
premises). -/
theorem forward_grid (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hN : N ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) (hC : C ≤ 2 ^ 31)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (wte : Fin V → Fin C → ℝ) (wpe : Fin T_seq → Fin C → ℝ)
    (order : List (Fin N × Fin C)) (hnodup : order.Nodup)
    (hcovers : ∀ (n : Fin N) (c : Fin C), (n, c) ∈ order)
    (s : DistState) (hr : 0 < s.numRanks)
    (hIdx : ∀ n : Fin N, s.cell (addr `Idx n.val) = .of .int (raw n))
    (hWte : ∀ (v : Fin V) (c : Fin C), s.cell (addr `Wte (v.val * C + c.val)) = .of .fp32 (some (wte v c)))
    (hWpe : ∀ (t : Fin T_seq) (c : Fin C), s.cell (addr `Wpe (t.val * C + c.val)) = .of .fp32 (some (wpe t c))) :
    ∃ sFinal, runForwardGrid R N T_seq V C order s = .ok sFinal ∧
      (∀ (n : Fin N) (c : Fin C), sFinal.cell (addr `Out (n.val * C + c.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32
          (some (Spec.forward hT (Spec.ids raw hRange) wte wpe n c))) ∧
      (∀ a : Addr, (∀ (n : Fin N) (c : Fin C), a ≠ addr `Out (n.val * C + c.val)) →
        sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hRun, _, hOut, hFrame⟩ :=
    runForwardGrid_prefix R hT hT31 hN hV hC raw hRange wte wpe order hnodup s hr
      (fun p _ => hIdx p.1)
      (fun p _ => hWte (Spec.ids raw hRange p.1) p.2)
      (fun p _ => hWpe ⟨p.1.val % T_seq, Nat.mod_lt _ hT⟩ p.2)
  exact ⟨sFinal, hRun, fun n c => hOut (n, c) (hcovers n c),
    fun a ha => hFrame a (fun p _ => ha p.1 p.2)⟩

/-- Canonical row-major 2D CTA schedule over `Fin N × Fin C`. -/
def canonicalGridOrder (N C : Nat) : List (Fin N × Fin C) :=
  (List.finRange N).flatMap fun n => (List.finRange C).map (n, ·)

theorem canonicalGridOrder_nodup (N C : Nat) : (canonicalGridOrder N C).Nodup := by
  unfold canonicalGridOrder
  rw [List.nodup_flatMap]
  refine ⟨fun n _ => ?_, ?_⟩
  · exact (List.nodup_finRange C).map (fun c₁ c₂ h => (Prod.mk.inj h).2)
  · refine (List.nodup_finRange N).pairwise_of_forall_ne (fun n₁ _ n₂ _ hne => ?_)
    intro p hp₁ hp₂
    simp only [List.mem_map] at hp₁ hp₂
    rcases hp₁ with ⟨c₁, _, rfl⟩
    rcases hp₂ with ⟨c₂, _, hEq⟩
    exact hne (Prod.mk.inj hEq).1.symm

theorem canonicalGridOrder_covers (N C : Nat) (n : Fin N) (c : Fin C) :
    (n, c) ∈ canonicalGridOrder N C := by
  unfold canonicalGridOrder
  simp only [List.mem_flatMap, List.mem_map]
  exact ⟨n, List.mem_finRange n, c, List.mem_finRange c, rfl⟩

/-- Canonical row-major forward grid theorem. -/
theorem forward_grid_canonical (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hN : N ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) (hC : C ≤ 2 ^ 31)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (wte : Fin V → Fin C → ℝ) (wpe : Fin T_seq → Fin C → ℝ)
    (s : DistState) (hr : 0 < s.numRanks)
    (hIdx : ∀ n : Fin N, s.cell (addr `Idx n.val) = .of .int (raw n))
    (hWte : ∀ (v : Fin V) (c : Fin C), s.cell (addr `Wte (v.val * C + c.val)) = .of .fp32 (some (wte v c)))
    (hWpe : ∀ (t : Fin T_seq) (c : Fin C), s.cell (addr `Wpe (t.val * C + c.val)) = .of .fp32 (some (wpe t c))) :
    ∃ sFinal, runForwardGrid R N T_seq V C (canonicalGridOrder N C) s = .ok sFinal ∧
      (∀ (n : Fin N) (c : Fin C), sFinal.cell (addr `Out (n.val * C + c.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32
          (some (Spec.forward hT (Spec.ids raw hRange) wte wpe n c))) ∧
      (∀ a : Addr, (∀ (n : Fin N) (c : Fin C), a ≠ addr `Out (n.val * C + c.val)) →
        sFinal.cell a = s.cell a) :=
  forward_grid R hT hT31 hN hV hC raw hRange wte wpe
    (canonicalGridOrder N C) (canonicalGridOrder_nodup N C) (canonicalGridOrder_covers N C)
    s hr hIdx hWte hWpe

/-! ### 3. Backward kernel (`backwardKernel`) via A3.6 `tileOp` + signed A5.6 `atomicRMW` + S3 `Dist.Exec` -/

/-- CTA agent for 2D grid coordinates `(n, c)` on rank 0. -/
def ctaAgent (n c : Nat) : Agent := .cta ⟨0, [n, c]⟩

/-- Initial `Expr.Frame` for CTA `(n, c)` of `backwardKernel N T_seq V C`, matching its
four `@T.prim_func` tensor parameters (`Idx`, `dOut`, `dWte`, `dWpe`). -/
def bwdInitFrame (R : RoundingModel) (N T_seq V C n c : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [ (`c, .integer c), (`n, .integer n)
             , (`Idx, idxView N), (`dOut, matView `dOut N C)
             , (`dWte, matView `dWte V C), (`dWpe, matView `dWpe T_seq C) ]
    fixed := [`Idx, `dOut, `dWte, `dWpe, `n, `c]
    floats := some (.real R) }

/-- Elaborate and evaluate one `T.atomic_add` statement from a TileLang AST using A3.6
`Statement.tileOp`, `Expr.Region.select`, `Expr.eval`, and signed A5.6
`VeriTile.TileLang.Ops.atomicRMW .add`. -/
def evalAtomicAddStmt (agent : Agent) (f : Expr.Frame) (stmt : Statement) :
    Except String Emission := do
  let call ← stmt.tileOp
  unless call.contract == `T.atomic_add do
    throw s!"expected T.atomic_add, got {call.contract}"
  let some (.index buf coords) := call.operand? `dst
    | throw "T.atomic_add destination must be an indexed buffer element"
  let some valExpr := call.operand? `value
    | throw "T.atomic_add missing value operand"
  let view ← match f.names.lookup buf with
    | some (.region r) => pure r
    | _ => throw s!"unknown buffer {buf}"
  let dst ← view.select (← Expr.subscripts f coords)
  unless dst.axes.isEmpty do
    throw "T.atomic_add destination must resolve to a single cell"
  let .float .fp32 x ← Expr.eval f valExpr
    | throw "T.atomic_add expects an fp32 scalar operand"
  let some em := atomicRMW .add agent dst.base (.of .fp32 x) none
    | throw "atomicRMW rejected operand or memory order"
  return em

/-- Execute the scalar prefix of `backwardKernel N T_seq V C` via `Expr.step` and emit
either its `dWte` (`stepIdx = 0`) or `dWpe` (`stepIdx = 1`) A5.6 `T.atomic_add` event. -/
def evalBackwardEmission (R : RoundingModel) (N T_seq V C n c stepIdx : Nat) (s : DistState) :
    Except String Emission := do
  let f ← (backwardPrefix T_seq).foldlM Expr.step (bwdInitFrame R N T_seq V C n c s)
  match stepIdx with
  | 0 => evalAtomicAddStmt (ctaAgent n c) f wteAtomicStmt
  | 1 => evalAtomicAddStmt (ctaAgent n c) f wpeAtomicStmt
  | _ => throw "no further atomic statement"

/-- Exact `.fp32` cell update of signed A5.6 `AtomicKind.add.apply`. -/
theorem atomicAdd_fp32_apply (x old : ℝ) :
    AtomicKind.add.apply (.of .fp32 (some x)) (.of .fp32 (some old)) =
      .of .fp32 (some (old + x)) := by
  rfl

/-- Commutativity of A5.6 `AtomicKind.add.apply` on `.fp32` cells (real companion to
signed `AtomicKind.add_comm_nat`): final cell value is independent of firing order. -/
theorem atomicAdd_fp32_comm (a b : ℝ) (old : MemCell) :
    AtomicKind.add.apply (.of .fp32 (some b)) (AtomicKind.add.apply (.of .fp32 (some a)) old) =
      AtomicKind.add.apply (.of .fp32 (some a)) (AtomicKind.add.apply (.of .fp32 (some b)) old) := by
  unfold AtomicKind.apply
  change floatCell .fp32 (lift₂ (· + ·)
      (readFloat .fp32 (floatCell .fp32 (lift₂ (· + ·) (readFloat .fp32 old) (some a)))) (some b)) =
    floatCell .fp32 (lift₂ (· + ·)
      (readFloat .fp32 (floatCell .fp32 (lift₂ (· + ·) (readFloat .fp32 old) (some b)))) (some a))
  cases h : readFloat .fp32 old with
  | bot =>
    change MemCell.of .fp32 ⊥ = MemCell.of .fp32 ⊥
    rfl
  | coe r =>
    change MemCell.of .fp32 (some ((r + a) + b)) = MemCell.of .fp32 (some ((r + b) + a))
    congr 1; congr 1; ring

/-- Any two `gpu`-scope `T.atomic_add` emissions from rank-0 CTAs are mutually atomic
(`Mode.AtomicFor`), hence free of S2 `Conflict` even when targeting the exact same cell
(repeated token IDs or shared positions). -/
theorem atomicAdd_no_conflict (n₁ c₁ n₂ c₂ : Nat) (p₁ p₂ : Addr) :
    ¬ Conflict
      (ctaAgent n₁ c₁, .access .update p₁ (.atomic .gpu .relaxed))
      (ctaAgent n₂ c₂, .access .update p₂ (.atomic .gpu .relaxed)) := by
  rintro ⟨k₁, k₂, p, m₁, m₂, hm₁, hm₂, _, hna⟩
  simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm₁ hm₂
  rcases hm₁ with ⟨_, _, rfl⟩
  rcases hm₂ with ⟨_, _, rfl⟩
  exact hna ⟨rfl, rfl⟩

/-- The `dWte` A5.6 atomic-add emission of CTA `(n, c)`. -/
def wteEmission {N V C : Nat} (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (n : Fin N) (c : Fin C) : Emission :=
  ⟨ctaAgent n.val c.val,
    .access .update (addr `dWte ((Spec.ids raw hRange n).val * C + c.val)) (.atomic .gpu .relaxed),
    .update (AtomicKind.add.apply (.of .fp32 (some (dout n c))))⟩

/-- The `dWpe` A5.6 atomic-add emission of CTA `(n, c)`. -/
def wpeEmission {N T_seq C : Nat} (dout : Fin N → Fin C → ℝ) (n : Fin N) (c : Fin C) : Emission :=
  ⟨ctaAgent n.val c.val,
    .access .update (addr `dWpe ((n.val % T_seq) * C + c.val)) (.atomic .gpu .relaxed),
    .update (AtomicKind.add.apply (.of .fp32 (some (dout n c))))⟩

private def bwdAfterPrefix (R : RoundingModel) (N T_seq V C : Nat) (n : Fin N) (c : Fin C)
    (s : DistState) (z : Int) (gVal : ℝ) : Expr.Frame :=
  { bwdInitFrame R N T_seq V C n.val c.val s with
    names := (`g, .float .fp32 (some gVal)) ::
             (`pos, .integer ((n.val % T_seq : Nat) : Int)) ::
             (`tok, .int64 z) :: (bwdInitFrame R N T_seq V C n.val c.val s).names }

open private lookupView read from VeriTile.TileLang.DSL.Expr in
private theorem evalBackwardPrefix (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (s : DistState) (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (n : Fin N) (c : Fin C)
    (hIdx : s.cell (addr `Idx n.val) = .of .int (raw n))
    (hDout : s.cell (addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c))) :
    (backwardPrefix T_seq).foldlM Expr.step (bwdInitFrame R N T_seq V C n.val c.val s) =
      .ok (bwdAfterPrefix R N T_seq V C n c s (raw n) (dout n c)) := by
  have hrn := hRange n
  have hz63 : raw n < 2 ^ 63 := by omega
  unfold backwardPrefix
  simp only [List.foldlM_cons, List.foldlM_nil]
  -- Step 1: tok = Idx[n]
  have h1 : Expr.step (bwdInitFrame R N T_seq V C n.val c.val s)
      (.assign (.variable `tok) (.index `Idx [.atIndex (.ident `n)])) =
      .ok { bwdInitFrame R N T_seq V C n.val c.val s with
            names := (`tok, .int64 (raw n)) :: (bwdInitFrame R N T_seq V C n.val c.val s).names } := by
    have hlk : lookupView (bwdInitFrame R N T_seq V C n.val c.val s) `Idx =
        .ok { base := addr `Idx 0, axes := [⟨N, 1⟩], dtype := .int, int64 := true } := by
      with_unfolding_all rfl
    have hsub : Expr.subscripts (bwdInitFrame R N T_seq V C n.val c.val s) [.atIndex (.ident `n)] =
        .ok [.point (n.val : Int)] := by
      with_unfolding_all rfl
    have heval : Expr.eval (bwdInitFrame R N T_seq V C n.val c.val s)
        (.index `Idx [.atIndex (.ident `n)]) = .ok (.int64 (raw n)) := by
      have hread : Expr.eval (bwdInitFrame R N T_seq V C n.val c.val s)
          (.index `Idx [.atIndex (.ident `n)]) = readInt64Cell R (s.cell (addr `Idx n.val)) := by
        rw [Expr.eval, hlk, hsub]
        simp only [bind, Except.bind, select1D_int64 `Idx N n]
        with_unfolding_all rfl
      rw [hread, hIdx]
      change Except.ok (Expr.Scalar.int64 (Int64.ofInt (raw n)).toInt) = .ok (.int64 (raw n))
      rw [int64_toInt_ofInt_eq hrn.1 hz63]
    rw [Expr.step]
    simp only [heval, bind, Except.bind]
    with_unfolding_all rfl
  rw [h1]
  simp only [bind, Except.bind]
  -- Step 2: pos = n % T_seq
  have h2 := stepPos
    { bwdInitFrame R N T_seq V C n.val c.val s with
      names := (`tok, .int64 (raw n)) :: (bwdInitFrame R N T_seq V C n.val c.val s).names }
    n.val T_seq hT hT31 (by rfl) (by simp [bwdInitFrame]) (by rfl)
  rw [h2]
  dsimp only
  -- Step 3: g = dOut[n, c]
  let f2 : Expr.Frame :=
    { bwdInitFrame R N T_seq V C n.val c.val s with
      names := (`pos, .integer ((n.val % T_seq : Nat) : Int)) ::
               (`tok, .int64 (raw n)) :: (bwdInitFrame R N T_seq V C n.val c.val s).names }
  have hlkD : lookupView f2 `dOut =
      .ok { base := addr `dOut 0, axes := [⟨N, C⟩, ⟨C, 1⟩], dtype := .fp32 } := by
    with_unfolding_all rfl
  have hsubD : Expr.subscripts f2 [.atIndex (.ident `n), .atIndex (.ident `c)] =
      .ok [.point (n.val : Int), .point (c.val : Int)] := by
    with_unfolding_all rfl
  have hselD := select2D_fp32 `dOut N C (n.val : Int) (Int.natCast_nonneg _)
    (Int.ofNat_lt.mpr n.isLt) c
  simp only [Int.toNat_natCast] at hselD
  have hevalD : Expr.eval f2 (.index `dOut [.atIndex (.ident `n), .atIndex (.ident `c)]) =
      .ok (.float .fp32 (some (dout n c))) := by
    have hread : Expr.eval f2 (.index `dOut [.atIndex (.ident `n), .atIndex (.ident `c)]) =
        readFpCell R (s.cell (addr `dOut (n.val * C + c.val))) := by
      rw [Expr.eval, hlkD, hsubD]
      simp only [bind, Except.bind, hselD]
      with_unfolding_all rfl
    rw [hread, hDout]
    with_unfolding_all rfl
  have h3 : Expr.step
      { memory := (bwdInitFrame R N T_seq V C n.val c.val s).memory
        names := (`pos, .integer ((n.val % T_seq : Nat) : Int)) ::
                 (`tok, .int64 (raw n)) :: (bwdInitFrame R N T_seq V C n.val c.val s).names
        fixed := (bwdInitFrame R N T_seq V C n.val c.val s).fixed
        floats := (bwdInitFrame R N T_seq V C n.val c.val s).floats }
      (.assign (.variable `g) (.index `dOut [.atIndex (.ident `n), .atIndex (.ident `c)])) =
      .ok (bwdAfterPrefix R N T_seq V C n c s (raw n) (dout n c)) := by
    change Expr.step f2 _ = _
    rw [Expr.step]
    simp only [hevalD, bind, Except.bind]
    with_unfolding_all rfl
  rw [h3]; rfl

/-- **Per-CTA backward emissions (using signed A5.6 `VeriTile.TileLang.Ops.atomicRMW_eq`).**
Executing the actual AST prefix and both `T.atomic_add` calls of `backwardKernel N T_seq V C`
for CTA `(n, c)` produces the exact `gpu`-scope `relaxed` atomic-add emissions for
`dWte[ids n, c]` and `dWpe[n % T_seq, c]`. -/
theorem backward_cta_emissions (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (s : DistState) (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (n : Fin N) (c : Fin C)
    (hIdx : s.cell (addr `Idx n.val) = .of .int (raw n))
    (hDout : s.cell (addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c))) :
    evalBackwardEmission R N T_seq V C n.val c.val 0 s = .ok (wteEmission raw hRange dout n c) ∧
    evalBackwardEmission R N T_seq V C n.val c.val 1 s = .ok (wpeEmission (T_seq := T_seq) dout n c) := by
  have hrn := hRange n
  have hpre := evalBackwardPrefix R hT hT31 hV s raw hRange dout n c hIdx hDout
  have hrmw_wte :
      atomicRMW .add (ctaAgent n.val c.val)
        (addr `dWte ((Spec.ids raw hRange n).val * C + c.val))
        (.of .fp32 (some (dout n c))) none =
      some (wteEmission raw hRange dout n c) :=
    atomicRMW_eq .add (ctaAgent n.val c.val) _ rfl
  have hrmw_wpe :
      atomicRMW .add (ctaAgent n.val c.val)
        (addr `dWpe ((n.val % T_seq) * C + c.val))
        (.of .fp32 (some (dout n c))) none =
      some (wpeEmission (T_seq := T_seq) dout n c) :=
    atomicRMW_eq .add (ctaAgent n.val c.val) _ rfl
  constructor
  · unfold evalBackwardEmission
    rw [hpre]
    simp only [bind, Except.bind, evalAtomicAddStmt]
    have hto : wteAtomicStmt.tileOp = .ok wteAtomicCall := by
      with_unfolding_all rfl
    have hsub : Expr.subscripts (bwdAfterPrefix R N T_seq V C n c s (raw n) (dout n c))
        [.atIndex (.ident `tok), .atIndex (.ident `c)] =
        .ok [.point (raw n), .point (c.val : Int)] := by
      with_unfolding_all rfl
    have hsel := select2D_fp32 `dWte V C (raw n) hrn.1 hrn.2 c
    have hval : Expr.eval (bwdAfterPrefix R N T_seq V C n c s (raw n) (dout n c)) (.ident `g) =
        .ok (.float .fp32 (some (dout n c))) := by
      with_unfolding_all rfl
    rw [hto]
    have hdst : wteAtomicCall.operand? `dst =
        some (.index `dWte [.atIndex (.ident `tok), .atIndex (.ident `c)]) := rfl
    have hvalOp : wteAtomicCall.operand? `value = some (.ident `g) := rfl
    have hlk : (bwdAfterPrefix R N T_seq V C n c s (raw n) (dout n c)).names.lookup `dWte =
        some (matView `dWte V C) := by with_unfolding_all rfl
    have hcon : (wteAtomicCall.contract == `T.atomic_add) = true := rfl
    simp only [hcon, hdst, hvalOp, hlk, matView, hsub, hsel, hval,
      List.isEmpty, ↓reduceIte, pure, Except.pure]
    change (match atomicRMW .add (ctaAgent n.val c.val)
        (addr `dWte ((Spec.ids raw hRange n).val * C + c.val))
        (.of .fp32 (some (dout n c))) none with
      | some em => Except.ok em
      | none => Except.error "atomicRMW rejected operand or memory order") = _
    rw [hrmw_wte]
  · unfold evalBackwardEmission
    rw [hpre]
    simp only [bind, Except.bind, evalAtomicAddStmt]
    have hto : wpeAtomicStmt.tileOp = .ok wpeAtomicCall := by
      with_unfolding_all rfl
    have hsub : Expr.subscripts (bwdAfterPrefix R N T_seq V C n c s (raw n) (dout n c))
        [.atIndex (.ident `pos), .atIndex (.ident `c)] =
        .ok [.point ((n.val % T_seq : Nat) : Int), .point (c.val : Int)] := by
      with_unfolding_all rfl
    have hsel := select2D_fp32 `dWpe T_seq C ((n.val % T_seq : Nat) : Int)
      (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (Nat.mod_lt n.val hT)) c
    simp only [Int.toNat_natCast] at hsel
    have hval : Expr.eval (bwdAfterPrefix R N T_seq V C n c s (raw n) (dout n c)) (.ident `g) =
        .ok (.float .fp32 (some (dout n c))) := by
      with_unfolding_all rfl
    rw [hto]
    have hdst : wpeAtomicCall.operand? `dst =
        some (.index `dWpe [.atIndex (.ident `pos), .atIndex (.ident `c)]) := rfl
    have hvalOp : wpeAtomicCall.operand? `value = some (.ident `g) := rfl
    have hlk : (bwdAfterPrefix R N T_seq V C n c s (raw n) (dout n c)).names.lookup `dWpe =
        some (matView `dWpe T_seq C) := by with_unfolding_all rfl
    have hcon : (wpeAtomicCall.contract == `T.atomic_add) = true := rfl
    simp only [hcon, hdst, hvalOp, hlk, matView, hsub, hsel, hval,
      List.isEmpty, ↓reduceIte, pure, Except.pure]
    change (match atomicRMW .add (ctaAgent n.val c.val)
        (addr `dWpe ((n.val % T_seq) * C + c.val))
        (.of .fp32 (some (dout n c))) none with
      | some em => Except.ok em
      | none => Except.error "atomicRMW rejected operand or memory order") = _
    rw [hrmw_wpe]

/-! #### S3 Distributed Execution (`VeriTile.Dist.Exec`) for `backwardKernel` -/

/-- Standard `CellWrites` backed by `DistState.putCell` (as in `tests/lean/TileLangAtomic.lean`). -/
def distCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- S3 `AgentProgram` for each CTA of `backwardKernel N T_seq V C`:
- `pc = 0`: emits `evalBackwardEmission ... 0 σ` (`T.atomic_add(dWte[tok, c], g)`), then `pc = 1`.
- `pc = 1`: emits `evalBackwardEmission ... 1 σ` (`T.atomic_add(dWpe[pos, c], g)`), then `pc = 2`.
- `pc = 2`: finishes. -/
def backwardProgram (R : RoundingModel) (N T_seq V C : Nat) (a : Agent) : AgentProgram Nat where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc σ :=
    match a with
    | .cta ⟨0, [n, c]⟩ =>
      if pc < 2 then
        match evalBackwardEmission R N T_seq V C n c pc σ with
        | .ok em => .emitGroup em [] (fun _ => pc + 1)
        | .error _ => .finish
      else .finish
    | _ => .finish

/-- S3 distributed `Launch` for the entire `N × C` CTA grid of `backwardKernel N T_seq V C`. -/
def backwardLaunch (R : RoundingModel) (N T_seq V C : Nat) : Launch Nat where
  program := backwardProgram R N T_seq V C
  start a :=
    match a with
    | .cta ⟨0, [n, c]⟩ => if n < N ∧ c < C then some 0 else none
    | _ => none
  symm _ := true
  reach := .global
  gridRank _ := N * C
  abstractInitial _ := 0
  roster _ := none
  cells := distCellWrites

private theorem dwte_ne_idx (i j : Nat) : addr `dWte i ≠ addr `Idx j :=
  addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)

private theorem dwte_ne_dout (i j : Nat) : addr `dWte i ≠ addr `dOut j :=
  addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)

private theorem dwte_ne_dwpe (i j : Nat) : addr `dWte i ≠ addr `dWpe j :=
  addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)

private theorem dwpe_ne_idx (i j : Nat) : addr `dWpe i ≠ addr `Idx j :=
  addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)

private theorem dwpe_ne_dout (i j : Nat) : addr `dWpe i ≠ addr `dOut j :=
  addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)

private def wteFired (cur : Option (Cursor Nat)) : Bool :=
  match cur with
  | some (.ready 0) => false
  | some (.waiting _ _ k) => decide (2 ≤ k [])
  | _ => true

private def wpeFired (cur : Option (Cursor Nat)) : Bool :=
  match cur with
  | some (.ready pc) => decide (2 ≤ pc)
  | some (.waiting _ _ _) => false
  | none => true

private def isGridAgent (N C : Nat) (a : Agent) : Prop :=
  ∃ (n : Fin N) (c : Fin C), a = ctaAgent n.val c.val

private def ValidAgentCursor {N T_seq V C : Nat}
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw) (dout : Fin N → Fin C → ℝ)
    (n : Fin N) (c : Fin C) (cur : Option (Cursor Nat)) : Prop :=
  cur = some (.ready 0) ∨
  cur = some (.waiting (wteEmission raw hRange dout n c) [] (fun _ => 1)) ∨
  cur = some (.ready 1) ∨
  cur = some (.waiting (wpeEmission (T_seq := T_seq) dout n c) [] (fun _ => 2)) ∨
  cur = some (.ready 2) ∨
  cur = none

/-- Inductive invariant over all reachable S3 configurations of `backwardLaunch`. -/
private structure BwdInv {N T_seq V C : Nat} (s₀ : DistState)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (dLmHead : Fin V → Fin C → ℝ) (initWpe : Fin T_seq → Fin C → ℝ)
    (cfg : Config Nat) : Prop where
  pending_nil : cfg.pending = []
  no_transfers : ∀ o ∈ cfg.history, ¬ (∃ a t, o.event? = some (a, .initiate t))
  outside_none : ∀ a, ¬ isGridAgent N C a → cfg.pc a = none
  valid_pc : ∀ (n : Fin N) (c : Fin C),
    ValidAgentCursor (T_seq := T_seq) raw hRange dout n c (cfg.pc (ctaAgent n.val c.val))
  idx_mem : ∀ n : Fin N, cfg.mem.cell (addr `Idx n.val) = .of .int (raw n)
  dout_mem : ∀ (n : Fin N) (c : Fin C),
    cfg.mem.cell (addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c))
  dwte_mem : ∀ (v : Fin V) (c : Fin C),
    cfg.mem.cell (addr `dWte (v.val * C + c.val)) =
      .of .fp32 (some (dLmHead v c +
        ∑ n : Fin N,
          if wteFired (cfg.pc (ctaAgent n.val c.val)) = true ∧ Spec.ids raw hRange n = v
          then dout n c else 0))
  dwpe_mem : ∀ (t : Fin T_seq) (c : Fin C),
    cfg.mem.cell (addr `dWpe (t.val * C + c.val)) =
      .of .fp32 (some (initWpe t c +
        ∑ n : Fin N,
          if wpeFired (cfg.pc (ctaAgent n.val c.val)) = true ∧ n.val % T_seq = t.val
          then dout n c else 0))
  frame : ∀ a : Addr,
    (∀ (v : Fin V) (c : Fin C), a ≠ addr `dWte (v.val * C + c.val)) →
    (∀ (t : Fin T_seq) (c : Fin C), a ≠ addr `dWpe (t.val * C + c.val)) →
    cfg.mem.cell a = s₀.cell a

private theorem ctaAgent_inj {n₁ c₁ n₂ c₂ : Nat} (h : ctaAgent n₁ c₁ = ctaAgent n₂ c₂) :
    n₁ = n₂ ∧ c₁ = c₂ := by
  unfold ctaAgent at h
  injection h with hcta
  injection hcta with _ hpid
  injection hpid with hn htail
  injection htail with hc _
  exact ⟨hn, hc⟩

private theorem bwdInv_initial (R : RoundingModel) {N T_seq V C : Nat}
    (s₀ : DistState) (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (dLmHead : Fin V → Fin C → ℝ) (initWpe : Fin T_seq → Fin C → ℝ)
    (hIdx : ∀ n : Fin N, s₀.cell (addr `Idx n.val) = .of .int (raw n))
    (hDout : ∀ (n : Fin N) (c : Fin C), s₀.cell (addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c)))
    (hLmHead : ∀ (v : Fin V) (c : Fin C), s₀.cell (addr `dWte (v.val * C + c.val)) = .of .fp32 (some (dLmHead v c)))
    (hInitWpe : ∀ (t : Fin T_seq) (c : Fin C), s₀.cell (addr `dWpe (t.val * C + c.val)) = .of .fp32 (some (initWpe t c))) :
    BwdInv s₀ raw hRange dout dLmHead initWpe ((backwardLaunch R N T_seq V C).initial s₀) := by
  refine ⟨rfl, by simp [Launch.initial], ?_, ?_, hIdx, hDout, ?_, ?_, fun _ _ _ => rfl⟩
  · intro a hnot
    simp only [Launch.initial, backwardLaunch]
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases r with
      | zero =>
        cases pid with
        | nil => rfl
        | cons n rest =>
          cases rest with
          | nil => rfl
          | cons c rest2 =>
            cases rest2 with
            | nil =>
              by_cases h : n < N ∧ c < C
              · exact absurd ⟨⟨n, h.1⟩, ⟨c, h.2⟩, rfl⟩ hnot
              · simp [h]
            | cons _ _ => rfl
      | succ _ => rfl
    | _ => rfl
  · intro n c
    left
    simp [Launch.initial, backwardLaunch, ctaAgent, n.isLt, c.isLt]
  · intro v c
    have h0 : ∀ n : Fin N, wteFired (((backwardLaunch R N T_seq V C).initial s₀).pc (ctaAgent n.val c.val)) = false := by
      intro n
      simp [Launch.initial, backwardLaunch, ctaAgent, n.isLt, c.isLt, wteFired]
    simp only [h0, Bool.false_eq_true, false_and, ↓reduceIte, Finset.sum_const_zero, add_zero]
    exact hLmHead v c
  · intro t c
    have h0 : ∀ n : Fin N, wpeFired (((backwardLaunch R N T_seq V C).initial s₀).pc (ctaAgent n.val c.val)) = false := by
      intro n
      simp [Launch.initial, backwardLaunch, ctaAgent, n.isLt, c.isLt, wpeFired]
    simp only [h0, Bool.false_eq_true, false_and, ↓reduceIte, Finset.sum_const_zero, add_zero]
    exact hInitWpe t c

private theorem sum_flip_single {N : Nat} (n₀ : Fin N) (f g : Fin N → ℝ) (d : ℝ)
    (hother : ∀ n : Fin N, n ≠ n₀ → f n = g n)
    (hat : f n₀ = g n₀ + d) :
    (∑ n : Fin N, f n) = (∑ n : Fin N, g n) + d := by
  have h1 := Finset.add_sum_erase Finset.univ f (Finset.mem_univ n₀)
  have h2 := Finset.add_sum_erase Finset.univ g (Finset.mem_univ n₀)
  have heq : ∑ n ∈ Finset.univ.erase n₀, f n = ∑ n ∈ Finset.univ.erase n₀, g n :=
    Finset.sum_congr rfl (fun n hn => hother n (Finset.ne_of_mem_erase hn))
  rw [← h1, ← h2, hat, heq]
  ring

private theorem bwdInv_step (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    {s₀ : DistState} {raw : Fin N → ℤ} {hRange : Spec.IdsInRange V raw}
    {dout : Fin N → Fin C → ℝ} {dLmHead : Fin V → Fin C → ℝ} {initWpe : Fin T_seq → Fin C → ℝ}
    {cfg cfg' : Config Nat} {ch : Choice}
    (hInv : BwdInv s₀ raw hRange dout dLmHead initWpe cfg)
    (hStep : VeriTile.Dist.step (backwardLaunch R N T_seq V C) cfg ch cfg') :
    BwdInv s₀ raw hRange dout dLmHead initWpe cfg' := by
  cases hStep with
  | @deliver pre post o _ _ outstanding =>
    rw [hInv.pending_nil] at outstanding
    exact absurd outstanding (by simp)
  | @segment a pc seg mem atPC code _ _ success =>
    have hgrid : isGridAgent N C a := by
      by_contra hnot
      rw [hInv.outside_none a hnot] at atPC
      cases atPC
    rcases hgrid with ⟨n₀, c₀, rfl⟩
    have hseg_mem : mem = cfg.mem := by
      rw [code] at success
      simp only [backwardLaunch, backwardProgram, Option.some.injEq] at success
      exact success.symm
    subst hseg_mem
    have hcur := hInv.valid_pc n₀ c₀
    rw [atPC] at hcur
    have hEm := backward_cta_emissions R hT hT31 hV cfg.mem raw hRange dout n₀ c₀
      (hInv.idx_mem n₀) (hInv.dout_mem n₀ c₀)
    have hnext_cases :
        (pc = 0 ∧ (((backwardLaunch R N T_seq V C).program (ctaAgent n₀.val c₀.val)).next 0 cfg.mem).cursor =
          some (.waiting (wteEmission raw hRange dout n₀ c₀) [] (fun _ => 1))) ∨
        (pc = 1 ∧ (((backwardLaunch R N T_seq V C).program (ctaAgent n₀.val c₀.val)).next 1 cfg.mem).cursor =
          some (.waiting (wpeEmission (T_seq := T_seq) dout n₀ c₀) [] (fun _ => 2))) ∨
        (pc = 2 ∧ (((backwardLaunch R N T_seq V C).program (ctaAgent n₀.val c₀.val)).next 2 cfg.mem).cursor = none) := by
      rcases hcur with h0 | h1 | h2 | h3 | h4 | h5
      · injection h0 with h0'; injection h0' with hpc; subst hpc
        left; refine ⟨rfl, ?_⟩
        simp [backwardLaunch, backwardProgram, ctaAgent, hEm.1, Next.cursor]
      · cases h1
      · injection h2 with h2'; injection h2' with hpc; subst hpc
        right; left; refine ⟨rfl, ?_⟩
        simp [backwardLaunch, backwardProgram, ctaAgent, hEm.2, Next.cursor]
      · cases h3
      · injection h4 with h4'; injection h4' with hpc; subst hpc
        right; right; refine ⟨rfl, ?_⟩
        simp [backwardLaunch, backwardProgram, ctaAgent, Next.cursor]
      · cases h5
    have hwte_eq : ∀ (n : Fin N) (c : Fin C),
        wteFired (Function.update cfg.pc (ctaAgent n₀.val c₀.val)
          (((backwardLaunch R N T_seq V C).program (ctaAgent n₀.val c₀.val)).next pc cfg.mem).cursor
          (ctaAgent n.val c.val)) = wteFired (cfg.pc (ctaAgent n.val c.val)) := by
      intro n c
      by_cases hEq : ctaAgent n.val c.val = ctaAgent n₀.val c₀.val
      · rw [hEq, Function.update_self, atPC]
        rcases hnext_cases with ⟨rfl, hn⟩ | ⟨rfl, hn⟩ | ⟨rfl, hn⟩ <;> rw [hn] <;> rfl
      · rw [Function.update_of_ne hEq]
    have hwpe_eq : ∀ (n : Fin N) (c : Fin C),
        wpeFired (Function.update cfg.pc (ctaAgent n₀.val c₀.val)
          (((backwardLaunch R N T_seq V C).program (ctaAgent n₀.val c₀.val)).next pc cfg.mem).cursor
          (ctaAgent n.val c.val)) = wpeFired (cfg.pc (ctaAgent n.val c.val)) := by
      intro n c
      by_cases hEq : ctaAgent n.val c.val = ctaAgent n₀.val c₀.val
      · rw [hEq, Function.update_self, atPC]
        rcases hnext_cases with ⟨rfl, hn⟩ | ⟨rfl, hn⟩ | ⟨rfl, hn⟩ <;> rw [hn] <;> rfl
      · rw [Function.update_of_ne hEq]
    refine ⟨hInv.pending_nil, ?_, ?_, ?_, hInv.idx_mem, hInv.dout_mem, ?_, ?_, hInv.frame⟩
    · intro o ho
      simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with hmem | rfl
      · exact hInv.no_transfers o hmem
      · rintro ⟨_, _, h⟩; cases h
    · intro a hnot
      dsimp only
      have hne : a ≠ ctaAgent n₀.val c₀.val := fun h => hnot ⟨n₀, c₀, h⟩
      rw [Function.update_of_ne hne]
      exact hInv.outside_none a hnot
    · intro n c
      dsimp only
      by_cases hEq : ctaAgent n.val c.val = ctaAgent n₀.val c₀.val
      · obtain ⟨hn, hc⟩ := ctaAgent_inj hEq
        have hn' : n = n₀ := Fin.ext hn
        have hc' : c = c₀ := Fin.ext hc
        subst hn'; subst hc'
        rw [Function.update_self]
        rcases hnext_cases with ⟨rfl, hn⟩ | ⟨rfl, hn⟩ | ⟨rfl, hn⟩
        · rw [hn]; right; left; rfl
        · rw [hn]; right; right; right; left; rfl
        · rw [hn]; right; right; right; right; right; rfl
      · rw [Function.update_of_ne hEq]
        exact hInv.valid_pc n c
    · intro v c
      simpa [hwte_eq] using hInv.dwte_mem v c
    · intro t c
      simpa [hwpe_eq] using hInv.dwpe_mem t c
  | @fire a h t k final values atPC _ events =>
    have hgrid : isGridAgent N C a := by
      by_contra hnot
      rw [hInv.outside_none a hnot] at atPC
      cases atPC
    rcases hgrid with ⟨n₀, c₀, rfl⟩
    have hcur := hInv.valid_pc n₀ c₀
    rw [atPC] at hcur
    rcases hcur with h0 | hWaitWte | h2 | hWaitWpe | h4 | h5
    · cases h0
    · -- Firing `wteEmission raw hRange dout n₀ c₀`
      injection hWaitWte with hWaitWte'
      injection hWaitWte' with hh ht hk
      subst hh; subst ht; subst hk
      cases events with
      | cons _ _ _ fire1 rest1 =>
        cases rest1 with
        | nil =>
          cases fire1 with
          | update =>
            let pWte := addr `dWte ((Spec.ids raw hRange n₀).val * C + c₀.val)
            let newMem := cfg.mem.putCell pWte
              (AtomicKind.add.apply (.of .fp32 (some (dout n₀ c₀))) (cfg.mem.cell pWte))
            let newPc := Function.update cfg.pc (ctaAgent n₀.val c₀.val) (some (.ready 1))
            refine ⟨hInv.pending_nil, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro o ho
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with hmem | rfl
              · exact hInv.no_transfers o hmem
              · rintro ⟨_, _, h⟩; simp [Occurrence.event?, wteEmission] at h
            · intro a hnot
              have hne : a ≠ ctaAgent n₀.val c₀.val := fun h => hnot ⟨n₀, c₀, h⟩
              exact (Function.update_of_ne hne _ _).trans (hInv.outside_none a hnot)
            · intro n c
              dsimp only
              by_cases hEq : ctaAgent n.val c.val = ctaAgent n₀.val c₀.val
              · rw [hEq, Function.update_self]
                right; right; left; rfl
              · rw [Function.update_of_ne hEq]
                exact hInv.valid_pc n c
            · intro n
              change newMem.cell (addr `Idx n.val) = _
              simp [newMem, pWte, DistState.putCell, (dwte_ne_idx _ _).symm, hInv.idx_mem n]
            · intro n c
              change newMem.cell (addr `dOut (n.val * C + c.val)) = _
              simp [newMem, pWte, DistState.putCell, (dwte_ne_dout _ _).symm, hInv.dout_mem n c]
            · intro v c
              change newMem.cell (addr `dWte (v.val * C + c.val)) =
                .of .fp32 (some (dLmHead v c +
                  ∑ n : Fin N, if wteFired (newPc (ctaAgent n.val c.val)) = true ∧ Spec.ids raw hRange n = v
                    then dout n c else 0))
              by_cases hTarget : v = Spec.ids raw hRange n₀ ∧ c = c₀
              · rcases hTarget with ⟨hvEq, hcEq⟩
                subst hvEq; subst hcEq
                have hCell : newMem.cell pWte =
                    AtomicKind.add.apply (.of .fp32 (some (dout n₀ c))) (cfg.mem.cell pWte) :=
                  DistState.cell_putCell cfg.mem pWte _
                change newMem.cell pWte = _
                rw [hCell, hInv.dwte_mem (Spec.ids raw hRange n₀) c, atomicAdd_fp32_apply]
                congr 1; congr 1
                rw [add_assoc]
                congr 1
                symm
                refine sum_flip_single n₀ _ _ (dout n₀ c) (fun n hne => ?_) ?_
                · have hneA : ctaAgent n.val c.val ≠ ctaAgent n₀.val c.val :=
                    fun h => hne (Fin.ext (ctaAgent_inj h).1)
                  simp [newPc, Function.update_of_ne hneA]
                · have hnew : wteFired (newPc (ctaAgent n₀.val c.val)) = true := by
                    simp [newPc, wteFired]
                  have hold : wteFired (cfg.pc (ctaAgent n₀.val c.val)) = false := by
                    rw [atPC]; rfl
                  simp [hnew, hold]
              · have hneAddr : addr `dWte (v.val * C + c.val) ≠ pWte := by
                  intro heq
                  obtain ⟨hvEq, hcEq⟩ := row_off_inj c.isLt c₀.isLt (congrArg Addr.offset heq)
                  exact hTarget ⟨Fin.ext hvEq, Fin.ext hcEq⟩
                change newMem.cell (addr `dWte (v.val * C + c.val)) = _
                rw [DistState.cell_putCell_ne cfg.mem hneAddr _, hInv.dwte_mem v c]
                congr 1; congr 1; congr 1
                refine Finset.sum_congr rfl (fun n _ => ?_)
                by_cases hEq : ctaAgent n.val c.val = ctaAgent n₀.val c₀.val
                · obtain ⟨hnEq, hcEq⟩ := ctaAgent_inj hEq
                  have hn' : n = n₀ := Fin.ext hnEq
                  have hc' : c = c₀ := Fin.ext hcEq
                  subst hn'; subst hc'
                  have hvne : Spec.ids raw hRange n ≠ v := fun h => hTarget ⟨h.symm, rfl⟩
                  simp [hvne]
                · simp [newPc, Function.update_of_ne hEq]
            · intro t c
              change newMem.cell (addr `dWpe (t.val * C + c.val)) =
                .of .fp32 (some (initWpe t c +
                  ∑ n : Fin N, if wpeFired (newPc (ctaAgent n.val c.val)) = true ∧ n.val % T_seq = t.val
                    then dout n c else 0))
              rw [DistState.cell_putCell_ne cfg.mem (dwte_ne_dwpe _ _).symm _, hInv.dwpe_mem t c]
              congr 1; congr 1; congr 1
              refine Finset.sum_congr rfl (fun n _ => ?_)
              by_cases hEq : ctaAgent n.val c.val = ctaAgent n₀.val c₀.val
              · rw [hEq]
                have hnew : wpeFired (newPc (ctaAgent n₀.val c₀.val)) = false := by
                  simp [newPc, wpeFired]
                have hold : wpeFired (cfg.pc (ctaAgent n₀.val c₀.val)) = false := by
                  rw [atPC]; rfl
                simp [hnew, hold]
              · simp [newPc, Function.update_of_ne hEq]
            · intro a hNotWte hNotWpe
              change newMem.cell a = s₀.cell a
              rw [DistState.cell_putCell_ne cfg.mem (hNotWte (Spec.ids raw hRange n₀) c₀) _]
              exact hInv.frame a hNotWte hNotWpe
    · cases h2
    · -- Firing `wpeEmission dout n₀ c₀`
      injection hWaitWpe with hWaitWpe'
      injection hWaitWpe' with hh ht hk
      subst hh; subst ht; subst hk
      cases events with
      | cons _ _ _ fire1 rest1 =>
        cases rest1 with
        | nil =>
          cases fire1 with
          | update =>
            let t₀ : Fin T_seq := ⟨n₀.val % T_seq, Nat.mod_lt n₀.val hT⟩
            let pWpe := addr `dWpe (t₀.val * C + c₀.val)
            let newMem := cfg.mem.putCell pWpe
              (AtomicKind.add.apply (.of .fp32 (some (dout n₀ c₀))) (cfg.mem.cell pWpe))
            let newPc := Function.update cfg.pc (ctaAgent n₀.val c₀.val) (some (.ready 2))
            refine ⟨hInv.pending_nil, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro o ho
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with hmem | rfl
              · exact hInv.no_transfers o hmem
              · rintro ⟨_, _, h⟩; simp [Occurrence.event?, wpeEmission] at h
            · intro a hnot
              have hne : a ≠ ctaAgent n₀.val c₀.val := fun h => hnot ⟨n₀, c₀, h⟩
              exact (Function.update_of_ne hne _ _).trans (hInv.outside_none a hnot)
            · intro n c
              dsimp only
              by_cases hEq : ctaAgent n.val c.val = ctaAgent n₀.val c₀.val
              · rw [hEq, Function.update_self]
                right; right; right; right; left; rfl
              · rw [Function.update_of_ne hEq]
                exact hInv.valid_pc n c
            · intro n
              change newMem.cell (addr `Idx n.val) = _
              simp [newMem, pWpe, DistState.putCell, (dwpe_ne_idx _ _).symm, hInv.idx_mem n]
            · intro n c
              change newMem.cell (addr `dOut (n.val * C + c.val)) = _
              simp [newMem, pWpe, DistState.putCell, (dwpe_ne_dout _ _).symm, hInv.dout_mem n c]
            · intro v c
              change newMem.cell (addr `dWte (v.val * C + c.val)) =
                .of .fp32 (some (dLmHead v c +
                  ∑ n : Fin N, if wteFired (newPc (ctaAgent n.val c.val)) = true ∧ Spec.ids raw hRange n = v
                    then dout n c else 0))
              rw [DistState.cell_putCell_ne cfg.mem (dwte_ne_dwpe _ _) _, hInv.dwte_mem v c]
              congr 1; congr 1; congr 1
              refine Finset.sum_congr rfl (fun n _ => ?_)
              by_cases hEq : ctaAgent n.val c.val = ctaAgent n₀.val c₀.val
              · rw [hEq]
                have hnew : wteFired (newPc (ctaAgent n₀.val c₀.val)) = true := by
                  simp [newPc, wteFired]
                have hold : wteFired (cfg.pc (ctaAgent n₀.val c₀.val)) = true := by
                  rw [atPC]; rfl
                simp [hnew, hold]
              · simp [newPc, Function.update_of_ne hEq]
            · intro t c
              change newMem.cell (addr `dWpe (t.val * C + c.val)) =
                .of .fp32 (some (initWpe t c +
                  ∑ n : Fin N, if wpeFired (newPc (ctaAgent n.val c.val)) = true ∧ n.val % T_seq = t.val
                    then dout n c else 0))
              by_cases hTarget : t = t₀ ∧ c = c₀
              · rcases hTarget with ⟨htEq, hcEq⟩
                subst htEq; subst hcEq
                have hCell : newMem.cell pWpe =
                    AtomicKind.add.apply (.of .fp32 (some (dout n₀ c))) (cfg.mem.cell pWpe) :=
                  DistState.cell_putCell cfg.mem pWpe _
                change newMem.cell pWpe = _
                rw [hCell, hInv.dwpe_mem t₀ c, atomicAdd_fp32_apply]
                congr 1; congr 1
                rw [add_assoc]
                congr 1
                symm
                refine sum_flip_single n₀ _ _ (dout n₀ c) (fun n hne => ?_) ?_
                · have hneA : ctaAgent n.val c.val ≠ ctaAgent n₀.val c.val :=
                    fun h => hne (Fin.ext (ctaAgent_inj h).1)
                  simp [newPc, Function.update_of_ne hneA]
                · have hnew : wpeFired (newPc (ctaAgent n₀.val c.val)) = true := by
                    simp [newPc, wpeFired]
                  have hold : wpeFired (cfg.pc (ctaAgent n₀.val c.val)) = false := by
                    rw [atPC]; rfl
                  simp [hnew, hold, t₀]
              · have hneAddr : addr `dWpe (t.val * C + c.val) ≠ pWpe := by
                  intro heq
                  obtain ⟨htEq, hcEq⟩ := row_off_inj c.isLt c₀.isLt (congrArg Addr.offset heq)
                  exact hTarget ⟨Fin.ext htEq, Fin.ext hcEq⟩
                change newMem.cell (addr `dWpe (t.val * C + c.val)) = _
                rw [DistState.cell_putCell_ne cfg.mem hneAddr _, hInv.dwpe_mem t c]
                congr 1; congr 1; congr 1
                refine Finset.sum_congr rfl (fun n _ => ?_)
                by_cases hEq : ctaAgent n.val c.val = ctaAgent n₀.val c₀.val
                · obtain ⟨hnEq, hcEq⟩ := ctaAgent_inj hEq
                  have hn' : n = n₀ := Fin.ext hnEq
                  have hc' : c = c₀ := Fin.ext hcEq
                  subst hn'; subst hc'
                  have htne : n.val % T_seq ≠ t.val := fun h => hTarget ⟨Fin.ext h.symm, rfl⟩
                  simp [htne]
                · simp [newPc, Function.update_of_ne hEq]
            · intro a hNotWte hNotWpe
              change newMem.cell a = s₀.cell a
              rw [DistState.cell_putCell_ne cfg.mem (hNotWpe t₀ c₀) _]
              exact hInv.frame a hNotWte hNotWpe
    · cases h4
    · cases h5

private theorem bwdInv_run (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    {s₀ : DistState} {raw : Fin N → ℤ} {hRange : Spec.IdsInRange V raw}
    {dout : Fin N → Fin C → ℝ} {dLmHead : Fin V → Fin C → ℝ} {initWpe : Fin T_seq → Fin C → ℝ}
    {cfg cfg' : Config Nat} {cs : Schedule}
    (hInv : BwdInv s₀ raw hRange dout dLmHead initWpe cfg)
    (hRun : Run (backwardLaunch R N T_seq V C) cfg cs cfg') :
    BwdInv s₀ raw hRange dout dLmHead initWpe cfg' := by
  induction hRun with
  | nil => exact hInv
  | cons hStep _ ih => exact ih (bwdInv_step R hT hT31 hV hInv hStep)

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (h₁ : Run l s cs₁ t) (h₂ : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction h₁ with
  | nil => exact h₂
  | cons hStep _ ih => exact .cons hStep (ih h₂)

private theorem no_inFlight_of_no_transfers {m : Machine}
    (h : ∀ o ∈ m.history, ¬ (∃ a t, o.event? = some (a, .initiate t))) (p : Addr) :
    ¬ InFlight m.trace p := by
  rintro ⟨t, hpend, _⟩
  unfold Transfer.pending at hpend
  have hpos : 0 < m.trace.countP (fun e => decide (e.2 = .initiate t)) := by omega
  rw [List.countP_pos_iff] at hpos
  rcases hpos with ⟨⟨a, ev⟩, hIn, hEq⟩
  rw [decide_eq_true_eq] at hEq
  subst hEq
  unfold Machine.trace at hIn
  rw [List.mem_filterMap] at hIn
  rcases hIn with ⟨o, ho, hev⟩
  exact h o ho ⟨a, t, hev⟩

private theorem no_pendingFence_of_nil {m : Machine} (h : m.pending = []) (x : Emission) :
    ¬ PendingFence m x := by
  rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> simp [h] at hold

private theorem run_one_cta (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    {s₀ : DistState} {raw : Fin N → ℤ} {hRange : Spec.IdsInRange V raw}
    {dout : Fin N → Fin C → ℝ} {dLmHead : Fin V → Fin C → ℝ} {initWpe : Fin T_seq → Fin C → ℝ}
    {cfg : Config Nat} (n₀ : Fin N) (c₀ : Fin C)
    (hInv : BwdInv s₀ raw hRange dout dLmHead initWpe cfg)
    (hat0 : cfg.pc (ctaAgent n₀.val c₀.val) = some (.ready 0)) :
    ∃ cs cfg', Run (backwardLaunch R N T_seq V C) cfg cs cfg' ∧
      BwdInv s₀ raw hRange dout dLmHead initWpe cfg' ∧
      cfg'.pc (ctaAgent n₀.val c₀.val) = none ∧
      (∀ a, a ≠ ctaAgent n₀.val c₀.val → cfg'.pc a = cfg.pc a) := by
  let l := backwardLaunch R N T_seq V C
  let a₀ := ctaAgent n₀.val c₀.val
  have hEm := backward_cta_emissions R hT hT31 hV cfg.mem raw hRange dout n₀ c₀
    (hInv.idx_mem n₀) (hInv.dout_mem n₀ c₀)
  -- Step 1: segment at pc = 0
  have s1 : VeriTile.Dist.step l cfg (.agent a₀)
      { cfg with
        history := cfg.history ++ [.segment a₀ ∅ ∅]
        pc := Function.update cfg.pc a₀ (some (.waiting (wteEmission raw hRange dout n₀ c₀) [] (fun _ => 1))) } := by
    have hcur : ((l.program a₀).next 0 cfg.mem).cursor =
        some (.waiting (wteEmission raw hRange dout n₀ c₀) [] (fun _ => 1)) := by
      simp [l, backwardLaunch, backwardProgram, a₀, ctaAgent, hEm.1, Next.cursor]
    have hstep := VeriTile.Dist.step.segment (l := l) (s := cfg) (a := a₀) (pc := 0)
      (seg := ⟨a₀, some, fun _ => ∅, fun _ => ∅⟩) (mem := cfg.mem)
      hat0 rfl rfl (by simp) rfl
    simpa [hcur] using hstep
  let cfg1 : Config Nat :=
    { cfg with
      history := cfg.history ++ [.segment a₀ ∅ ∅]
      pc := Function.update cfg.pc a₀ (some (.waiting (wteEmission raw hRange dout n₀ c₀) [] (fun _ => 1))) }
  have hInv1 := bwdInv_step R hT hT31 hV hInv s1
  -- Step 2: fire wteEmission
  have hfg1 : FireGroup l a₀ cfg1.toMachine [wteEmission raw hRange dout n₀ c₀]
      ⟨l.cells.put cfg1.mem (addr `dWte ((Spec.ids raw hRange n₀).val * C + c₀.val))
          (AtomicKind.add.apply (.of .fp32 (some (dout n₀ c₀)))
            (cfg1.mem.cell (addr `dWte ((Spec.ids raw hRange n₀).val * C + c₀.val)))),
        cfg1.history ++ [.issued a₀ (wteEmission raw hRange dout n₀ c₀)],
        cfg1.pending⟩
      [some (cfg1.mem.cell (addr `dWte ((Spec.ids raw hRange n₀).val * C + c₀.val)))] := by
    refine FireGroup.cons ?_ ?_ (no_pendingFence_of_nil hInv1.pending_nil _)
      (Fire.update _ _ _ _) (FireGroup.nil _)
    · rintro _ _ _ hmem
      simp only [wteEmission, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
      rcases hmem with ⟨rfl, rfl, rfl⟩
      exact ⟨trivial, Or.inl rfl⟩
    · intro k p m _
      exact no_inFlight_of_no_transfers hInv1.no_transfers p
  have s2 := VeriTile.Dist.step.fire (l := l) (s := cfg1) (a := a₀)
    (atPC := Function.update_self a₀ _ cfg.pc)
    (owned := fun x hx => by
      simp only [List.mem_singleton] at hx
      subst hx
      simp [wteEmission, a₀, ctaAgent, Agent.within, Agent.cta?])
    (events := hfg1)
  let cfg2 : Config Nat :=
    { mem := l.cells.put cfg1.mem (addr `dWte ((Spec.ids raw hRange n₀).val * C + c₀.val))
        (AtomicKind.add.apply (.of .fp32 (some (dout n₀ c₀)))
          (cfg1.mem.cell (addr `dWte ((Spec.ids raw hRange n₀).val * C + c₀.val))))
      history := cfg1.history ++ [.issued a₀ (wteEmission raw hRange dout n₀ c₀)]
      pending := cfg1.pending
      pc := Function.update cfg1.pc a₀ (some (.ready 1)) }
  have hInv2 := bwdInv_step R hT hT31 hV hInv1 s2
  -- Step 3: segment at pc = 1
  have hEm2 := backward_cta_emissions R hT hT31 hV cfg2.mem raw hRange dout n₀ c₀
    (hInv2.idx_mem n₀) (hInv2.dout_mem n₀ c₀)
  have s3 : VeriTile.Dist.step l cfg2 (.agent a₀)
      { cfg2 with
        history := cfg2.history ++ [.segment a₀ ∅ ∅]
        pc := Function.update cfg2.pc a₀ (some (.waiting (wpeEmission (T_seq := T_seq) dout n₀ c₀) [] (fun _ => 2))) } := by
    have hcur : ((l.program a₀).next 1 cfg2.mem).cursor =
        some (.waiting (wpeEmission (T_seq := T_seq) dout n₀ c₀) [] (fun _ => 2)) := by
      simp [l, backwardLaunch, backwardProgram, a₀, ctaAgent, hEm2.2, Next.cursor]
    have hstep := VeriTile.Dist.step.segment (l := l) (s := cfg2) (a := a₀) (pc := 1)
      (seg := ⟨a₀, some, fun _ => ∅, fun _ => ∅⟩) (mem := cfg2.mem)
      (by simp [cfg2]) rfl rfl (by simp) rfl
    simpa [hcur] using hstep
  let cfg3 : Config Nat :=
    { cfg2 with
      history := cfg2.history ++ [.segment a₀ ∅ ∅]
      pc := Function.update cfg2.pc a₀ (some (.waiting (wpeEmission (T_seq := T_seq) dout n₀ c₀) [] (fun _ => 2))) }
  have hInv3 := bwdInv_step R hT hT31 hV hInv2 s3
  -- Step 4: fire wpeEmission
  have hfg3 : FireGroup l a₀ cfg3.toMachine [wpeEmission (T_seq := T_seq) dout n₀ c₀]
      ⟨l.cells.put cfg3.mem (addr `dWpe ((n₀.val % T_seq) * C + c₀.val))
          (AtomicKind.add.apply (.of .fp32 (some (dout n₀ c₀)))
            (cfg3.mem.cell (addr `dWpe ((n₀.val % T_seq) * C + c₀.val)))),
        cfg3.history ++ [.issued a₀ (wpeEmission (T_seq := T_seq) dout n₀ c₀)],
        cfg3.pending⟩
      [some (cfg3.mem.cell (addr `dWpe ((n₀.val % T_seq) * C + c₀.val)))] := by
    refine FireGroup.cons ?_ ?_ (no_pendingFence_of_nil hInv3.pending_nil _)
      (Fire.update _ _ _ _) (FireGroup.nil _)
    · rintro _ _ _ hmem
      simp only [wpeEmission, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
      rcases hmem with ⟨rfl, rfl, rfl⟩
      exact ⟨trivial, Or.inl rfl⟩
    · intro k p m _
      exact no_inFlight_of_no_transfers hInv3.no_transfers p
  have s4 := VeriTile.Dist.step.fire (l := l) (s := cfg3) (a := a₀)
    (atPC := Function.update_self a₀ _ cfg2.pc)
    (owned := fun x hx => by
      simp only [List.mem_singleton] at hx
      subst hx
      simp [wpeEmission, a₀, ctaAgent, Agent.within, Agent.cta?])
    (events := hfg3)
  let cfg4 : Config Nat :=
    { mem := l.cells.put cfg3.mem (addr `dWpe ((n₀.val % T_seq) * C + c₀.val))
        (AtomicKind.add.apply (.of .fp32 (some (dout n₀ c₀)))
          (cfg3.mem.cell (addr `dWpe ((n₀.val % T_seq) * C + c₀.val))))
      history := cfg3.history ++ [.issued a₀ (wpeEmission (T_seq := T_seq) dout n₀ c₀)]
      pending := cfg3.pending
      pc := Function.update cfg3.pc a₀ (some (.ready 2)) }
  have hInv4 := bwdInv_step R hT hT31 hV hInv3 s4
  -- Step 5: segment at pc = 2 -> finish (none)
  have s5 : VeriTile.Dist.step l cfg4 (.agent a₀)
      { cfg4 with
        history := cfg4.history ++ [.segment a₀ ∅ ∅]
        pc := Function.update cfg4.pc a₀ none } := by
    have hcur : ((l.program a₀).next 2 cfg4.mem).cursor = none := by
      simp [l, backwardLaunch, backwardProgram, a₀, ctaAgent, Next.cursor]
    have hstep := VeriTile.Dist.step.segment (l := l) (s := cfg4) (a := a₀) (pc := 2)
      (seg := ⟨a₀, some, fun _ => ∅, fun _ => ∅⟩) (mem := cfg4.mem)
      (Function.update_self a₀ _ cfg3.pc) rfl rfl (by simp) rfl
    simpa [hcur] using hstep
  let cfg5 : Config Nat :=
    { cfg4 with
      history := cfg4.history ++ [.segment a₀ ∅ ∅]
      pc := Function.update cfg4.pc a₀ none }
  have hInv5 := bwdInv_step R hT hT31 hV hInv4 s5
  refine ⟨[.agent a₀, .agent a₀, .agent a₀, .agent a₀, .agent a₀], cfg5,
    .cons s1 (.cons s2 (.cons s3 (.cons s4 (.cons s5 (.nil _))))),
    hInv5, Function.update_self a₀ none cfg4.pc, fun a hne => ?_⟩
  simp only [cfg5, cfg4, cfg3, cfg2, cfg1]
  exact (Function.update_of_ne hne _ _).trans <|
    (Function.update_of_ne hne _ _).trans <|
    (Function.update_of_ne hne _ _).trans <|
    (Function.update_of_ne hne _ _).trans (Function.update_of_ne hne _ _)

private theorem run_cta_list (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    {s₀ : DistState} {raw : Fin N → ℤ} {hRange : Spec.IdsInRange V raw}
    {dout : Fin N → Fin C → ℝ} {dLmHead : Fin V → Fin C → ℝ} {initWpe : Fin T_seq → Fin C → ℝ}
    (todo : List (Fin N × Fin C)) (hnodup : todo.Nodup)
    (cfg : Config Nat)
    (hInv : BwdInv s₀ raw hRange dout dLmHead initWpe cfg)
    (hReady : ∀ p ∈ todo, cfg.pc (ctaAgent p.1.val p.2.val) = some (.ready 0)) :
    ∃ cs cfg', Run (backwardLaunch R N T_seq V C) cfg cs cfg' ∧
      BwdInv s₀ raw hRange dout dLmHead initWpe cfg' ∧
      (∀ p ∈ todo, cfg'.pc (ctaAgent p.1.val p.2.val) = none) ∧
      (∀ a, (∀ p ∈ todo, a ≠ ctaAgent p.1.val p.2.val) → cfg'.pc a = cfg.pc a) := by
  induction todo generalizing cfg with
  | nil => exact ⟨[], cfg, .nil _, hInv, by simp, fun _ _ => rfl⟩
  | cons p rest ih =>
    rcases p with ⟨n₀, c₀⟩
    rcases List.nodup_cons.mp hnodup with ⟨hpnot, hnodup_rest⟩
    obtain ⟨cs₁, cfg₁, hRun₁, hInv₁, hDone₀, hOther₁⟩ :=
      run_one_cta R hT hT31 hV n₀ c₀ hInv (hReady (n₀, c₀) List.mem_cons_self)
    have hReadyRest : ∀ q ∈ rest, cfg₁.pc (ctaAgent q.1.val q.2.val) = some (.ready 0) := by
      intro q hq
      have hne : ctaAgent q.1.val q.2.val ≠ ctaAgent n₀.val c₀.val := by
        intro h
        obtain ⟨hn, hc⟩ := ctaAgent_inj h
        have hqEq : q = (n₀, c₀) := Prod.ext (Fin.ext hn) (Fin.ext hc)
        exact hpnot (hqEq ▸ hq)
      rw [hOther₁ _ hne]
      exact hReady q (List.mem_cons_of_mem _ hq)
    obtain ⟨cs₂, cfg₂, hRun₂, hInv₂, hDoneRest, hOther₂⟩ :=
      ih hnodup_rest cfg₁ hInv₁ hReadyRest
    refine ⟨cs₁ ++ cs₂, cfg₂, run_append hRun₁ hRun₂, hInv₂, ?_, ?_⟩
    · intro q hq
      rcases List.mem_cons.mp hq with rfl | hmem
      · have hne : ∀ r ∈ rest, ctaAgent n₀.val c₀.val ≠ ctaAgent r.1.val r.2.val := by
          intro r hr h
          obtain ⟨hn, hc⟩ := ctaAgent_inj h
          have hrEq : (n₀, c₀) = r := Prod.ext (Fin.ext hn) (Fin.ext hc)
          exact hpnot (hrEq ▸ hr)
        rw [hOther₂ _ hne, hDone₀]
      · exact hDoneRest q hmem
    · intro a ha
      rw [hOther₂ a (fun r hr => ha r (List.mem_cons_of_mem _ hr)),
          hOther₁ a (ha (n₀, c₀) List.mem_cons_self)]

/-- **Non-vacuity / existence of a complete S3 run (`backwardLaunch`).**
For any valid dimensions and loaded inputs, there exists a finite schedule `cs` and
final configuration `f` such that `Run (backwardLaunch ...) (initial s₀) cs f` and
`Complete f`. -/
theorem backward_run_exists (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (s₀ : DistState) (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (dLmHead : Fin V → Fin C → ℝ) (initWpe : Fin T_seq → Fin C → ℝ)
    (hIdx : ∀ n : Fin N, s₀.cell (addr `Idx n.val) = .of .int (raw n))
    (hDout : ∀ (n : Fin N) (c : Fin C), s₀.cell (addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c)))
    (hLmHead : ∀ (v : Fin V) (c : Fin C), s₀.cell (addr `dWte (v.val * C + c.val)) = .of .fp32 (some (dLmHead v c)))
    (hInitWpe : ∀ (t : Fin T_seq) (c : Fin C), s₀.cell (addr `dWpe (t.val * C + c.val)) = .of .fp32 (some (initWpe t c))) :
    ∃ cs f, Run (backwardLaunch R N T_seq V C) ((backwardLaunch R N T_seq V C).initial s₀) cs f ∧
      Complete f := by
  have hInv0 := bwdInv_initial R s₀ raw hRange dout dLmHead initWpe hIdx hDout hLmHead hInitWpe
  have hReady0 : ∀ p ∈ canonicalGridOrder N C,
      ((backwardLaunch R N T_seq V C).initial s₀).pc (ctaAgent p.1.val p.2.val) = some (.ready 0) := by
    intro p _
    simp [Launch.initial, backwardLaunch, ctaAgent, p.1.isLt, p.2.isLt]
  obtain ⟨cs, f, hRun, hInvF, hDone, _⟩ :=
    run_cta_list R hT hT31 hV (canonicalGridOrder N C) (canonicalGridOrder_nodup N C)
      ((backwardLaunch R N T_seq V C).initial s₀) hInv0 hReady0
  refine ⟨cs, f, hRun, ?_, ?_⟩
  · intro a
    by_cases hgrid : isGridAgent N C a
    · rcases hgrid with ⟨n, c, rfl⟩
      exact hDone (n, c) (canonicalGridOrder_covers N C n c)
    · exact hInvF.outside_none a hgrid
  · intro o ho
    rw [hInvF.pending_nil] at ho
    cases ho

/-- **Headline (TileLang backward, all concurrent S3 interleavings).**
For any dimensions `0 < T_seq < 2^31`, `V ≤ 2^63`, any `RoundingModel R`, any in-range
token IDs `Spec.IdsInRange V raw` (including arbitrary repeated token IDs and position
wrap-around `n % T_seq`), and any initial `dWte = dLmHead` and `dWpe = initWpe`:
for **every** complete S3 distributed run `Run (backwardLaunch R N T_seq V C) (initial s₀) cs f`
with `Complete f` (executing the quoted AST prefix via `Expr.step` and both `T.atomic_add`
statements via signed A5.6 `atomicRMW .add`):
1. `f.mem.cell (addr `dWte (v * C + c)) = .of .fp32 (some (Spec.wteGradTied dLmHead (Spec.ids raw hRange) dout v c))`
2. `f.mem.cell (addr `dWpe (t * C + c)) = .of .fp32 (some (initWpe t c + Spec.wpeGrad dout t c))`
3. Every address outside `dWte[0 .. V*C)` and `dWpe[0 .. T_seq*C)` equals `s₀.cell a`.
Zero region-name premises (`Idx`, `dOut`, `dWte`, `dWpe` disjointness proved in-kernel). -/
theorem backward_correct (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (s₀ : DistState) (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (dLmHead : Fin V → Fin C → ℝ) (initWpe : Fin T_seq → Fin C → ℝ)
    (hIdx : ∀ n : Fin N, s₀.cell (addr `Idx n.val) = .of .int (raw n))
    (hDout : ∀ (n : Fin N) (c : Fin C), s₀.cell (addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c)))
    (hLmHead : ∀ (v : Fin V) (c : Fin C), s₀.cell (addr `dWte (v.val * C + c.val)) = .of .fp32 (some (dLmHead v c)))
    (hInitWpe : ∀ (t : Fin T_seq) (c : Fin C), s₀.cell (addr `dWpe (t.val * C + c.val)) = .of .fp32 (some (initWpe t c)))
    {cs : Schedule} {f : Config Nat}
    (hRun : Run (backwardLaunch R N T_seq V C) ((backwardLaunch R N T_seq V C).initial s₀) cs f)
    (hComp : Complete f) :
    (∀ (v : Fin V) (c : Fin C),
      f.mem.cell (addr `dWte (v.val * C + c.val)) =
        .of .fp32 (some (Spec.wteGradTied dLmHead (Spec.ids raw hRange) dout v c))) ∧
    (∀ (t : Fin T_seq) (c : Fin C),
      f.mem.cell (addr `dWpe (t.val * C + c.val)) =
        .of .fp32 (some (initWpe t c + Spec.wpeGrad dout t c))) ∧
    (∀ a : Addr,
      (∀ (v : Fin V) (c : Fin C), a ≠ addr `dWte (v.val * C + c.val)) →
      (∀ (t : Fin T_seq) (c : Fin C), a ≠ addr `dWpe (t.val * C + c.val)) →
      f.mem.cell a = s₀.cell a) := by
  have _ := backwardKernel_fastMath N T_seq V C
  have _ := backwardKernel_accepted N T_seq V C
  have hInv0 := bwdInv_initial R s₀ raw hRange dout dLmHead initWpe hIdx hDout hLmHead hInitWpe
  have hInvF := bwdInv_run R hT hT31 hV hInv0 hRun
  refine ⟨fun v c => ?_, fun t c => ?_, hInvF.frame⟩
  · have h := hInvF.dwte_mem v c
    have hall : ∀ n : Fin N, wteFired (f.pc (ctaAgent n.val c.val)) = true := fun n => by
      rw [hComp.1 (ctaAgent n.val c.val)]; rfl
    simp only [hall, true_and] at h
    rw [h, Spec.wteGradTied, Spec.wteGrad, Finset.sum_filter]
  · have h := hInvF.dwpe_mem t c
    have hall : ∀ n : Fin N, wpeFired (f.pc (ctaAgent n.val c.val)) = true := fun n => by
      rw [hComp.1 (ctaAgent n.val c.val)]; rfl
    simp only [hall, true_and] at h
    rw [h, Spec.wpeGrad, Finset.sum_filter]

/-- Untied corollary (`dLmHead = 0`, `initWpe = 0`): `dWte` equals `Spec.wteGrad` and
`dWpe` equals `Spec.wpeGrad` for every complete concurrent S3 interleaving. -/
theorem backward_correct_untied (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (s₀ : DistState) (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ)
    (hIdx : ∀ n : Fin N, s₀.cell (addr `Idx n.val) = .of .int (raw n))
    (hDout : ∀ (n : Fin N) (c : Fin C), s₀.cell (addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c)))
    (hZeroWte : ∀ (v : Fin V) (c : Fin C), s₀.cell (addr `dWte (v.val * C + c.val)) = .of .fp32 (some 0))
    (hZeroWpe : ∀ (t : Fin T_seq) (c : Fin C), s₀.cell (addr `dWpe (t.val * C + c.val)) = .of .fp32 (some 0))
    {cs : Schedule} {f : Config Nat}
    (hRun : Run (backwardLaunch R N T_seq V C) ((backwardLaunch R N T_seq V C).initial s₀) cs f)
    (hComp : Complete f) :
    (∀ (v : Fin V) (c : Fin C),
      f.mem.cell (addr `dWte (v.val * C + c.val)) =
        .of .fp32 (some (Spec.wteGrad (Spec.ids raw hRange) dout v c))) ∧
    (∀ (t : Fin T_seq) (c : Fin C),
      f.mem.cell (addr `dWpe (t.val * C + c.val)) =
        .of .fp32 (some (Spec.wpeGrad dout t c))) := by
  obtain ⟨hw, hp, _⟩ := backward_correct R hT hT31 hV s₀ raw hRange dout
    (fun _ _ => 0) (fun _ _ => 0) hIdx hDout hZeroWte hZeroWpe hRun hComp
  exact ⟨fun v c => by simpa [Spec.wteGradTied] using hw v c,
         fun t c => by simpa using hp t c⟩

/-! ### 4. Negative controls -/

/-- Execute one CTA `(n, c)` of the plain-store backward negative control
(`storeScatterBackwardBody T_seq`) via `Expr.step`. -/
def evalStoreScatterCTA (R : RoundingModel) (N T_seq V C n c : Nat) (s : DistState) :
    Except String DistState := do
  let f ← (storeScatterBackwardBody T_seq).foldlM Expr.step (bwdInitFrame R N T_seq V C n c s)
  pure f.memory

open private lookupView assign from VeriTile.TileLang.DSL.Expr in
theorem evalStoreScatterCTA_eq (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (s : DistState) (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (n : Fin N) (c : Fin C)
    (hIdx : s.cell (addr `Idx n.val) = .of .int (raw n))
    (hDout : s.cell (addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c))) :
    evalStoreScatterCTA R N T_seq V C n.val c.val s =
      .ok ((s.putCell (addr `dWte ((Spec.ids raw hRange n).val * C + c.val))
              (Expr.storeCell R (.global 0) .fp32 .fp32 (some (dout n c)))).putCell
            (addr `dWpe ((n.val % T_seq) * C + c.val))
            (Expr.storeCell R (.global 0) .fp32 .fp32 (some (dout n c)))) := by
  have hrn := hRange n
  have hpre := evalBackwardPrefix R hT hT31 hV s raw hRange dout n c hIdx hDout
  unfold evalStoreScatterCTA storeScatterBackwardBody
  rw [List.foldlM_append, hpre]
  simp only [bind, Except.bind, List.foldlM_cons, List.foldlM_nil]
  -- Store 1: dWte[tok, c] = g
  let f3 := bwdAfterPrefix R N T_seq V C n c s (raw n) (dout n c)
  have hval3 : Expr.eval f3 (.ident `g) = .ok (.float .fp32 (some (dout n c))) := by
    with_unfolding_all rfl
  have hlkW : lookupView f3 `dWte =
      .ok { base := addr `dWte 0, axes := [⟨V, C⟩, ⟨C, 1⟩], dtype := .fp32 } := by
    with_unfolding_all rfl
  have hsubW : Expr.subscripts f3 [.atIndex (.ident `tok), .atIndex (.ident `c)] =
      .ok [.point (raw n), .point (c.val : Int)] := by
    with_unfolding_all rfl
  have hselW := select2D_fp32 `dWte V C (raw n) hrn.1 hrn.2 c
  let s1 := s.putCell (addr `dWte ((Spec.ids raw hRange n).val * C + c.val))
    (Expr.storeCell R (.global 0) .fp32 .fp32 (some (dout n c)))
  have hst1 : Expr.step f3
      (.assign (.index `dWte [.atIndex (.ident `tok), .atIndex (.ident `c)]) (.ident `g)) =
      .ok { f3 with memory := s1 } := by
    simp only [Expr.step, bind, Except.bind, hval3, assign, hlkW, hsubW, hselW]
    with_unfolding_all rfl
  rw [hst1]
  -- Store 2: dWpe[pos, c] = g
  have hval4 : Expr.eval { f3 with memory := s1 } (.ident `g) = .ok (.float .fp32 (some (dout n c))) := by
    with_unfolding_all rfl
  have hlkP : lookupView { f3 with memory := s1 } `dWpe =
      .ok { base := addr `dWpe 0, axes := [⟨T_seq, C⟩, ⟨C, 1⟩], dtype := .fp32 } := by
    with_unfolding_all rfl
  have hsubP : Expr.subscripts { f3 with memory := s1 } [.atIndex (.ident `pos), .atIndex (.ident `c)] =
      .ok [.point ((n.val % T_seq : Nat) : Int), .point (c.val : Int)] := by
    with_unfolding_all rfl
  have hselP := select2D_fp32 `dWpe T_seq C ((n.val % T_seq : Nat) : Int)
    (Int.natCast_nonneg _) (Int.ofNat_lt.mpr (Nat.mod_lt n.val hT)) c
  simp only [Int.toNat_natCast] at hselP
  simp only [Expr.step, bind, Except.bind, pure, Except.pure, hval4, assign, hlkP, hsubP, hselP]
  with_unfolding_all rfl

/-- **Negative control 1 (plain-store scatter fails on repeated token IDs).**
Replacing `T.atomic_add` with plain global stores in `storeScatterBackwardKernel`:
1. Emits zero `T.atomic_add` tile ops (`storeScatterBackwardKernel_tileOps = .ok []`).
2. Introduces a plain-write S2 `Conflict` on the shared cell `dWte[ids n₁, c]` when
   `raw n₁ = raw n₂` (whereas `atomicAdd_no_conflict` proves the atomic kernel has none).
3. Overwrites rather than summing: executing CTA `(n₁, c)` then `(n₂, c)` under
   `RoundingModel.triv` leaves `dWte[ids n₁, c] = dout n₂ c`, while the reversed order
   `(n₂, c)` then `(n₁, c)` leaves `dout n₁ c` — proving both schedule-dependence
   (when `dout n₁ c ≠ dout n₂ c`) and disagreement with `Spec.wteGrad` / `Spec.wteGradTied`. -/
theorem storeScatter_backward_fails {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (s : DistState) (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (dLmHead : Fin V → Fin C → ℝ)
    (n₁ n₂ : Fin N) (hSame : raw n₁ = raw n₂) (c : Fin C)
    (hIdx : ∀ n : Fin N, s.cell (addr `Idx n.val) = .of .int (raw n))
    (hDout : ∀ (n : Fin N) (j : Fin C), s.cell (addr `dOut (n.val * C + j.val)) = .of .fp32 (some (dout n j))) :
    (storeScatterBackwardKernel N T_seq V C).tileOps = .ok [] ∧
    Conflict
      (ctaAgent n₁.val c.val, .access .store (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val)) .plain)
      (ctaAgent n₂.val c.val, .access .store (addr `dWte ((Spec.ids raw hRange n₂).val * C + c.val)) .plain) ∧
    (∃ s₁₂ s₂₁,
      (evalStoreScatterCTA RoundingModel.triv N T_seq V C n₁.val c.val s >>=
        evalStoreScatterCTA RoundingModel.triv N T_seq V C n₂.val c.val) = .ok s₁₂ ∧
      (evalStoreScatterCTA RoundingModel.triv N T_seq V C n₂.val c.val s >>=
        evalStoreScatterCTA RoundingModel.triv N T_seq V C n₁.val c.val) = .ok s₂₁ ∧
      s₁₂.cell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val)) = .of .fp32 (some (dout n₂ c)) ∧
      s₂₁.cell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val)) = .of .fp32 (some (dout n₁ c)) ∧
      (dout n₁ c ≠ dout n₂ c →
        s₁₂.cell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val)) ≠
        s₂₁.cell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val))) ∧
      (Spec.wteGradTied dLmHead (Spec.ids raw hRange) dout (Spec.ids raw hRange n₁) c ≠ dout n₂ c →
        s₁₂.cell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val)) ≠
          .of .fp32 (some (Spec.wteGradTied dLmHead (Spec.ids raw hRange) dout (Spec.ids raw hRange n₁) c)))) := by
  have hIdEq : Spec.ids raw hRange n₁ = Spec.ids raw hRange n₂ := by
    apply Fin.ext; simp [Spec.ids, hSame]
  refine ⟨storeScatterBackwardKernel_tileOps N T_seq V C, ?_, ?_⟩
  · rw [hIdEq]
    exact conflict_of_plain (kind := .store) (kind' := .store)
      (p := addr `dWte ((Spec.ids raw hRange n₂).val * C + c.val)) (mode := .plain)
      (by simp [Event.accesses]) (by simp [Event.accesses]) (Or.inl rfl)
  · have h1 := evalStoreScatterCTA_eq RoundingModel.triv hT hT31 hV s raw hRange dout n₁ c
      (hIdx n₁) (hDout n₁ c)
    let s1 := (s.putCell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val))
                (Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some (dout n₁ c)))).putCell
              (addr `dWpe ((n₁.val % T_seq) * C + c.val))
              (Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some (dout n₁ c)))
    have h1_idx : s1.cell (addr `Idx n₂.val) = .of .int (raw n₂) := by
      simp [s1, DistState.putCell, (dwpe_ne_idx _ _).symm, (dwte_ne_idx _ _).symm, hIdx n₂]
    have h1_dout : s1.cell (addr `dOut (n₂.val * C + c.val)) = .of .fp32 (some (dout n₂ c)) := by
      simp [s1, DistState.putCell, (dwpe_ne_dout _ _).symm, (dwte_ne_dout _ _).symm, hDout n₂ c]
    have h12 := evalStoreScatterCTA_eq RoundingModel.triv hT hT31 hV s1 raw hRange dout n₂ c
      h1_idx h1_dout
    have h2 := evalStoreScatterCTA_eq RoundingModel.triv hT hT31 hV s raw hRange dout n₂ c
      (hIdx n₂) (hDout n₂ c)
    let s2 := (s.putCell (addr `dWte ((Spec.ids raw hRange n₂).val * C + c.val))
                (Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some (dout n₂ c)))).putCell
              (addr `dWpe ((n₂.val % T_seq) * C + c.val))
              (Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some (dout n₂ c)))
    have h2_idx : s2.cell (addr `Idx n₁.val) = .of .int (raw n₁) := by
      simp [s2, DistState.putCell, (dwpe_ne_idx _ _).symm, (dwte_ne_idx _ _).symm, hIdx n₁]
    have h2_dout : s2.cell (addr `dOut (n₁.val * C + c.val)) = .of .fp32 (some (dout n₁ c)) := by
      simp [s2, DistState.putCell, (dwpe_ne_dout _ _).symm, (dwte_ne_dout _ _).symm, hDout n₁ c]
    have h21 := evalStoreScatterCTA_eq RoundingModel.triv hT hT31 hV s2 raw hRange dout n₁ c
      h2_idx h2_dout
    let s₁₂ := (s1.putCell (addr `dWte ((Spec.ids raw hRange n₂).val * C + c.val))
                  (Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some (dout n₂ c)))).putCell
                (addr `dWpe ((n₂.val % T_seq) * C + c.val))
                (Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some (dout n₂ c)))
    let s₂₁ := (s2.putCell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val))
                  (Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some (dout n₁ c)))).putCell
                (addr `dWpe ((n₁.val % T_seq) * C + c.val))
                (Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some (dout n₁ c)))
    refine ⟨s₁₂, s₂₁, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp only [bind, Except.bind, h1]; exact h12
    · simp only [bind, Except.bind, h2]; exact h21
    · rw [DistState.cell_putCell_ne _ (dwte_ne_dwpe _ _) _, hIdEq, DistState.cell_putCell]; rfl
    · rw [DistState.cell_putCell_ne _ (dwte_ne_dwpe _ _) _, DistState.cell_putCell]; rfl
    · intro hne heq
      have hL : s₁₂.cell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val)) =
          .of .fp32 (some (dout n₂ c)) := by
        rw [DistState.cell_putCell_ne _ (dwte_ne_dwpe _ _) _, hIdEq, DistState.cell_putCell]; rfl
      have hR : s₂₁.cell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val)) =
          .of .fp32 (some (dout n₁ c)) := by
        rw [DistState.cell_putCell_ne _ (dwte_ne_dwpe _ _) _, DistState.cell_putCell]; rfl
      rw [hL, hR] at heq
      have hthis := congrArg (fun m => m.readAs .fp32) heq
      simp only [MemCell.readAs_of_same, Option.some.injEq] at hthis
      exact hne (Option.some_injective _ hthis).symm
    · intro hne heq
      have hL : s₁₂.cell (addr `dWte ((Spec.ids raw hRange n₁).val * C + c.val)) =
          .of .fp32 (some (dout n₂ c)) := by
        rw [DistState.cell_putCell_ne _ (dwte_ne_dwpe _ _) _, hIdEq, DistState.cell_putCell]; rfl
      rw [hL] at heq
      have hthis := congrArg (fun m => m.readAs .fp32) heq
      simp only [MemCell.readAs_of_same, Option.some.injEq] at hthis
      exact hne (Option.some_injective _ hthis).symm

private theorem noPosForwardKernel_context (N T_seq V C : Nat) :
    (noPosForwardKernel N T_seq V C).kernelContext =
      .ok ⟨[.integer N, .integer C], [`n, `c], [.integer 1, .integer 1, .integer 1]⟩ := by
  with_unfolding_all rfl

private theorem noPosForwardKernel_allocations (N T_seq V C : Nat) :
    (noPosForwardKernel N T_seq V C).allocations = .ok [] := by
  with_unfolding_all rfl

open private lookupView assign from VeriTile.TileLang.DSL.Expr in
/-- **Negative control 2 (omitting position embedding fails `Spec.forward`).**
Executing `noPosForwardKernel N T_seq V C` under `RoundingModel.triv` writes only
`Wte[ids n, c]`, which strictly disagrees with `Spec.forward` whenever
`wpe[n % T_seq, c] ≠ 0`. -/
theorem noPos_forward_fails {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hN : N ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) (hC : C ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (wte : Fin V → Fin C → ℝ) (wpe : Fin T_seq → Fin C → ℝ)
    (n : Fin N) (c : Fin C)
    (hWpeNz : wpe ⟨n.val % T_seq, Nat.mod_lt _ hT⟩ c ≠ 0)
    (hIdx : s.cell (addr `Idx n.val) = .of .int (raw n))
    (hWte : s.cell (addr `Wte ((Spec.ids raw hRange n).val * C + c.val)) =
      .of .fp32 (some (wte (Spec.ids raw hRange n) c))) :
    ∃ sBad,
      (noPosForwardKernel N T_seq V C).evalFloatThread RoundingModel.triv ⟨0, [n.val, c.val]⟩ 0 s =
        .ok sBad ∧
      sBad.cell (addr `Out (n.val * C + c.val)) =
        .of .fp32 (some (wte (Spec.ids raw hRange n) c)) ∧
      sBad.cell (addr `Out (n.val * C + c.val)) ≠
        .of .fp32 (some (Spec.forward hT (Spec.ids raw hRange) wte wpe n c)) := by
  have hrn := hRange n
  have hz63 : raw n < 2 ^ 63 := by omega
  have hrun := evalDirectForwardCommon RoundingModel.triv N T_seq V C hN hC n c s hr
    `embedding_forward_no_pos (noPosForwardBody T_seq) (noPosForwardKernel N T_seq V C) rfl
    (noPosForwardKernel_accepted N T_seq V C) rfl
    (noPosForwardKernel_context N T_seq V C) (noPosForwardKernel_allocations N T_seq V C)
  rw [hrun]
  unfold noPosForwardBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  rw [stepTok RoundingModel.triv N T_seq V C n c s (raw n) hrn.1 hz63 hIdx]
  simp only [bind, Except.bind]
  have hpos := stepPos
    { fwdFrame RoundingModel.triv N T_seq V C n c s with
      names := (`tok, .int64 (raw n)) :: (fwdFrame RoundingModel.triv N T_seq V C n c s).names }
    n.val T_seq hT hT31 (by rfl) (by simp [fwdFrame]) (by rfl)
  rw [hpos]
  simp only [pure, Except.pure]
  have hWteEval := evalWteCell RoundingModel.triv N T_seq V C n c s (raw n) hrn.1 hrn.2
    (wte (Spec.ids raw hRange n) c) hWte
  have hlkOut : lookupView (fwdAfterPos RoundingModel.triv N T_seq V C n c s (raw n)) `Out =
      .ok { base := addr `Out 0, axes := [⟨N, C⟩, ⟨C, 1⟩], dtype := .fp32 } := by
    with_unfolding_all rfl
  have hsubOut : Expr.subscripts (fwdAfterPos RoundingModel.triv N T_seq V C n c s (raw n))
      [.atIndex (.ident `n), .atIndex (.ident `c)] =
      .ok [.point (n.val : Int), .point (c.val : Int)] := by
    with_unfolding_all rfl
  have hselOut := select2D_fp32 `Out N C (n.val : Int) (Int.natCast_nonneg _)
    (Int.ofNat_lt.mpr n.isLt) c
  simp only [Int.toNat_natCast] at hselOut
  let sBad := s.putCell (addr `Out (n.val * C + c.val))
    (.of .fp32 (some (wte (Spec.ids raw hRange n) c)))
  have hst3 : Expr.step
      { memory := (fwdFrame RoundingModel.triv N T_seq V C n c s).memory
        names := (`pos, .integer ((n.val % T_seq : Nat) : Int)) ::
                 (`tok, .int64 (raw n)) :: (fwdFrame RoundingModel.triv N T_seq V C n c s).names
        fixed := (fwdFrame RoundingModel.triv N T_seq V C n c s).fixed
        floats := (fwdFrame RoundingModel.triv N T_seq V C n c s).floats }
      (.assign (.index `Out [.atIndex (.ident `n), .atIndex (.ident `c)])
        (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)])) =
      .ok { fwdAfterPos RoundingModel.triv N T_seq V C n c s (raw n) with memory := sBad } := by
    change Expr.step (fwdAfterPos RoundingModel.triv N T_seq V C n c s (raw n)) _ = _
    simp only [Expr.step, bind, Except.bind, pure, Except.pure, hWteEval, assign, hlkOut, hsubOut, hselOut]
    with_unfolding_all rfl
  rw [hst3]
  refine ⟨sBad, rfl, ?_, ?_⟩
  · rw [DistState.cell_putCell]
  · rw [DistState.cell_putCell]
    intro heq
    have hthis := congrArg (fun m => m.readAs .fp32) heq
    simp only [MemCell.readAs_of_same, Option.some.injEq] at hthis
    have hreal := Option.some_injective _ hthis
    unfold Spec.forward at hreal
    exact hWpeNz (by linarith)

open private lookupView from VeriTile.TileLang.DSL.Expr in
/-- **Negative control 3 (out-of-range token ID fails bounds check).**
When `raw n` lies outside `[0, V)` (still fitting signed `int64`), `Spec.IdsInRange V raw`
is false AND `forwardKernel.evalFloatThread` fails with `"element index outside region"`. -/
theorem outOfRange_id_fails (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hN : N ≤ 2 ^ 31) (hC : C ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks)
    (raw : Fin N → ℤ) (n : Fin N) (c : Fin C)
    (hFit : -(2 ^ 63 : Int) ≤ raw n ∧ raw n < 2 ^ 63)
    (hOob : raw n < 0 ∨ (V : Int) ≤ raw n)
    (hIdx : s.cell (addr `Idx n.val) = .of .int (raw n)) :
    ¬ Spec.IdsInRange V raw ∧
    (forwardKernel N T_seq V C).evalFloatThread R ⟨0, [n.val, c.val]⟩ 0 s =
      .error "element index outside region" := by
  refine ⟨fun hR => by have := hR n; omega, ?_⟩
  have h64 : (Int64.ofInt (raw n)).toInt = raw n := by
    rw [Int64.toInt_ofInt]
    have hsize : Int64.size = 2 ^ 64 := by decide
    rw [hsize]
    unfold Int.bmod
    by_cases h0 : 0 ≤ raw n
    · have hmod : raw n % ((2 ^ 64 : Nat) : Int) = raw n := Int.emod_eq_of_lt h0 (by omega)
      rw [hmod]
      dsimp only
      rw [if_pos (by omega)]
    · have hmod : raw n % ((2 ^ 64 : Nat) : Int) = raw n + ((2 ^ 64 : Nat) : Int) := by
        have h1 : (raw n + ((2 ^ 64 : Nat) : Int)) % ((2 ^ 64 : Nat) : Int) =
            raw n + ((2 ^ 64 : Nat) : Int) :=
          Int.emod_eq_of_lt (by omega) (by omega)
        rw [← Int.add_emod_right (raw n) ((2 ^ 64 : Nat) : Int), h1]
      rw [hmod]
      dsimp only
      rw [if_neg (by omega)]
      omega
  rw [runForwardBody R N T_seq V C hN hC n c s hr]
  unfold forwardBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hstep1 : Expr.step (fwdFrame R N T_seq V C n c s)
      (.assign (.variable `tok) (.index `Idx [.atIndex (.ident `n)])) =
      .ok { fwdFrame R N T_seq V C n c s with
            names := (`tok, .int64 (raw n)) :: (fwdFrame R N T_seq V C n c s).names } := by
    have hlk : lookupView (fwdFrame R N T_seq V C n c s) `Idx =
        .ok { base := addr `Idx 0, axes := [⟨N, 1⟩], dtype := .int, int64 := true } := by
      with_unfolding_all rfl
    have hsub : Expr.subscripts (fwdFrame R N T_seq V C n c s) [.atIndex (.ident `n)] =
        .ok [.point (n.val : Int)] := by
      with_unfolding_all rfl
    have heval : Expr.eval (fwdFrame R N T_seq V C n c s) (.index `Idx [.atIndex (.ident `n)]) =
        .ok (.int64 (raw n)) := by
      have hread : Expr.eval (fwdFrame R N T_seq V C n c s) (.index `Idx [.atIndex (.ident `n)]) =
          readInt64Cell R (s.cell (addr `Idx n.val)) := by
        rw [Expr.eval, hlk, hsub]
        simp only [bind, Except.bind, select1D_int64 `Idx N n]
        with_unfolding_all rfl
      rw [hread, hIdx]
      change Except.ok (Expr.Scalar.int64 (Int64.ofInt (raw n)).toInt) = .ok (.int64 (raw n))
      rw [h64]
    rw [Expr.step]
    simp only [heval, bind, Except.bind]
    with_unfolding_all rfl
  rw [hstep1]
  simp only [bind, Except.bind]
  have hpos := stepPos
    { fwdFrame R N T_seq V C n c s with
      names := (`tok, .int64 (raw n)) :: (fwdFrame R N T_seq V C n c s).names }
    n.val T_seq hT hT31 (by rfl) (by simp [fwdFrame]) (by rfl)
  rw [hpos]
  simp only [pure, Except.pure]
  have hlkW : lookupView (fwdAfterPos R N T_seq V C n c s (raw n)) `Wte =
      .ok { base := addr `Wte 0, axes := [⟨V, C⟩, ⟨C, 1⟩], dtype := .fp32 } := by
    with_unfolding_all rfl
  have hsubW : Expr.subscripts (fwdAfterPos R N T_seq V C n c s (raw n))
      [.atIndex (.ident `tok), .atIndex (.ident `c)] =
      .ok [.point (raw n), .point (c.val : Int)] := by
    with_unfolding_all rfl
  have hWteErr : Expr.eval (fwdAfterPos R N T_seq V C n c s (raw n))
      (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)]) =
      .error "element index outside region" := by
    rw [Expr.eval, hlkW, hsubW]
    simp only [bind, Except.bind, select2D_fp32_oob `Wte V C (raw n) hOob c]
  have hAddErr : Expr.eval (fwdAfterPos R N T_seq V C n c s (raw n))
      (.binary .add
        (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)])
        (.index `Wpe [.atIndex (.ident `pos), .atIndex (.ident `c)])) =
      .error "element index outside region" := by
    rw [Expr.eval, hWteErr]
    · rfl
    all_goals intro h; cases h
  have hst3 : Expr.step
      { memory := (fwdFrame R N T_seq V C n c s).memory
        names := (`pos, .integer ((n.val % T_seq : Nat) : Int)) ::
                 (`tok, .int64 (raw n)) :: (fwdFrame R N T_seq V C n c s).names
        fixed := (fwdFrame R N T_seq V C n c s).fixed
        floats := (fwdFrame R N T_seq V C n c s).floats }
      (.assign (.index `Out [.atIndex (.ident `n), .atIndex (.ident `c)])
        (.binary .add
          (.index `Wte [.atIndex (.ident `tok), .atIndex (.ident `c)])
          (.index `Wpe [.atIndex (.ident `pos), .atIndex (.ident `c)]))) =
      .error "element index outside region" := by
    change Expr.step (fwdAfterPos R N T_seq V C n c s (raw n)) _ = _
    simp only [Expr.step, bind, Except.bind, hAddErr]
  rw [hst3]

/-! ### 5. Axiom and trust-assumption audits -/

#axiomsClean forwardAt_eq
#axiomsClean forwardKernel_accepted
#axiomsClean forwardKernel_fastMath
#axiomsClean backwardAt_eq
#axiomsClean backwardKernel_accepted
#axiomsClean backwardKernel_fastMath
#axiomsClean backwardKernel_tileOps
#axiomsClean storeScatterBackwardKernel_tileOps
#axiomsClean forward_cta
#axiomsClean forward_grid
#axiomsClean forward_grid_canonical
#axiomsClean atomicAdd_fp32_apply
#axiomsClean atomicAdd_fp32_comm
#axiomsClean atomicAdd_no_conflict
#axiomsClean backward_cta_emissions
#axiomsClean backward_run_exists
#axiomsClean backward_correct
#axiomsClean backward_correct_untied
#axiomsClean storeScatter_backward_fails
#axiomsClean noPos_forward_fails
#axiomsClean outOfRange_id_fails

#print_trust_assumptions forward_cta
#print_trust_assumptions forward_grid
#print_trust_assumptions forward_grid_canonical
#print_trust_assumptions backward_cta_emissions
#print_trust_assumptions backward_run_exists
#print_trust_assumptions backward_correct
#print_trust_assumptions backward_correct_untied
#print_trust_assumptions storeScatter_backward_fails
#print_trust_assumptions noPos_forward_fails
#print_trust_assumptions outOfRange_id_fails

end
end VeriTile.Bench.NanoGPT.Embedding.Tile
