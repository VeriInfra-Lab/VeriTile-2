import VeriTile.TileLang
import VeriTile.TileLang.Scale.BoundConsts
import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! # #2880 Option (a): faithful `Parameter.scalar` parsing, admission, and TileScale launch binding

Guards and proves:
1. DeepEP K23 (`NotifyDispatchPatched.program`), K25 (`DispatchPatched.programP2`),
   K26 (`CachedDispatchPatched.program`), and K28 (`CombinePatched.program`) elaborate directly
   with `rank: T.int32` unchanged into `Parameter.scalar `rank (.ident `T.int32)` with zero P1
   rewrite, pass `UnifiedLaunch.hasScalarRank` and `UnifiedLaunch.scalarRankBindings`, and keep
   `UnifiedLaunch.hasRankTensor = false`.
2. A `tilescale { ... }` kernel declaring `rank: T.int32` (and `rank: "int32"`) passes
   `Program.accepted`, `Program.bind`, `Program.signature`, `Program.threadBody`,
   `ScaleArgs.ofProgram`, `ScaleArgs.toExecFrameBound`, and `bindLaunch` + `UnifiedLaunch`,
   faithfully binding `rank` to `a.rank` under the declared host premise (`DB:53`,
   `DD:168`/`799`/`858`/`895`, `DC:398`) without any P1 tensor rewrite.
3. Fail-closed negative controls: non-`rank` scalar parameter names, non-`int32` scalar dtypes,
   duplicate scalar parameters, outer factory scalar parameters, TileLang-mode scalar parameters,
   and malformed scalar annotations are all refused. -/

namespace VeriTile.Tests.TileScaleParameterScalar
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.References

private def supportTriv : Ops.GemmSupport := fun _ _ _ _ _ => Bool.false

/-! ## 1. DeepEP K23 / K25 / K26 / K28 direct `Parameter.scalar` checks -/

private def k23 := NotifyDispatchPatched.program
private def k25 := DispatchPatched.programP2
private def k26 := CachedDispatchPatched.program
private def k28 := CombinePatched.program

theorem k23_param_scalar :
    (UnifiedLaunch.entryParams k23).head? = some (.scalar `rank (.ident `T.int32)) := rfl

theorem k25_param_scalar :
    (UnifiedLaunch.entryParams k25).head? = some (.scalar `rank (.ident `T.int32)) := rfl

theorem k26_param_scalar :
    (UnifiedLaunch.entryParams k26).head? = some (.scalar `rank (.ident `T.int32)) := rfl

theorem k28_param_scalar :
    (UnifiedLaunch.entryParams k28).head? = some (.scalar `rank (.ident `T.int32)) := rfl

theorem deepep_hasScalarRank_noRankTensor :
    UnifiedLaunch.hasScalarRank k23 = Bool.true ∧
    UnifiedLaunch.hasScalarRank k25 = Bool.true ∧
    UnifiedLaunch.hasScalarRank k26 = Bool.true ∧
    UnifiedLaunch.hasScalarRank k28 = Bool.true ∧
    UnifiedLaunch.hasRankTensor k23 = Bool.false ∧
    UnifiedLaunch.hasRankTensor k25 = Bool.false ∧
    UnifiedLaunch.hasRankTensor k26 = Bool.false ∧
    UnifiedLaunch.hasRankTensor k28 = Bool.false := by
  decide +kernel

private def dummyArgs (r : Nat) : ScaleArgs :=
  { rank := r, numRanks := 4, cta := ⟨r, [0]⟩, grid := [1], binders := [`bx],
    threads := [32, 1, 1], threadCoord := [0, 0, 0],
    symmetric := fun _ => Bool.true, support := supportTriv }

private def bindsRankTo (res : Except String (List (Name × Expr.Scalar))) (r : Int) : Bool :=
  match res with
  | .ok [(`rank, .integer v)] => v == r
  | _ => Bool.false

#guard bindsRankTo (UnifiedLaunch.scalarRankBindings k23 (dummyArgs 2)) 2
#guard bindsRankTo (UnifiedLaunch.scalarRankBindings k25 (dummyArgs 3)) 3
#guard bindsRankTo (UnifiedLaunch.scalarRankBindings k26 (dummyArgs 1)) 1
#guard bindsRankTo (UnifiedLaunch.scalarRankBindings k28 (dummyArgs 0)) 0
#guard UnifiedLaunch.dropRankTensor k23 == k23
#guard UnifiedLaunch.dropRankTensor k25 == k25
#guard UnifiedLaunch.dropRankTensor k26 == k26
#guard UnifiedLaunch.dropRankTensor k28 == k28
#guard k23.noncoherentViolations == NotifyDispatchPatched.programP1.noncoherentViolations
#guard k25.noncoherentViolations == DispatchPatched.programP1P2.noncoherentViolations
#guard k26.noncoherentViolations == CachedDispatchPatched.programP1.noncoherentViolations
#guard k28.noncoherentViolations == CombinePatched.programP1.noncoherentViolations

/-! ## 2. Positive end-to-end `tilescale` kernel with `rank: T.int32` and `rank: "int32"` -/

def rankStoreFactory : Program := tilescale {
  def rank_store_kernel(n): {
    @T.prim_func def rank_store_main(rank: T.int32, out: T.Tensor((n,), "int32")): {
      with T.Kernel(1, threads=32) as bx: {
        tmp = T.alloc_var("int32");
        tmp = rank;
        out[0] = tmp
      }
    };
    return rank_store_main
  }
}

def rankStoreBound : Program := tilescale {
  def rank_store_kernel(): {
    @T.prim_func def rank_store_main(rank: T.int32, out: T.Tensor((4,), "int32")): {
      with T.Kernel(1, threads=32) as bx: {
        out[0] = rank
      }
    };
    return rank_store_main
  }
}

def rankStoreStrDType : Program := tilescale {
  def rank_store_kernel(): {
    @T.prim_func def rank_store_main(rank: "int32", out: T.Tensor((4,), "int32")): {
      with T.Kernel(1, threads=32) as bx: {
        out[0] = rank
      }
    };
    return rank_store_main
  }
}

theorem rankStore_accepted :
    rankStoreFactory.accepted = Bool.true ∧
    rankStoreBound.accepted = Bool.true ∧
    rankStoreStrDType.accepted = Bool.true := by
  decide +kernel

theorem rankStoreFactory_bind_signature :
    ((rankStoreFactory.bind [(`n, .integer 4)]).bind Program.signature).map (·.entry) =
      .ok `rank_store_main := by
  decide +kernel

#guard rankStoreFactory.threadBody.isOk
#guard rankStoreBound.threadBody.isOk
#guard rankStoreStrDType.threadBody.isOk

/-- Parametric faithfulness theorem (#2880 Option (a)): for any rank `r`, world size `numRanks`,
grid/thread coordinates, symmetric predicate, and state `σ`, whenever `ScaleArgs.ofProgram` admits
`rankStoreBound` and `toExecFrameBound` constructs the start frame `f`, `f` binds `rank` to
`Int.ofNat r`, fixes `rank` against shadowing, and evaluates `rank` to `.integer (Int.ofNat r)`. -/
theorem rankStoreBound_frame_eval_rank_general
    {r numRanks : Nat} {pid tc : List Nat} {symm : VeriTile.Triton.RegionName → Bool}
    {σ : DistState} {a : ScaleArgs} {f : Expr.Frame}
    (hof : ScaleArgs.ofProgram rankStoreBound r numRanks pid tc symm
      (support := supportTriv) = .ok a)
    (hfb : a.toExecFrameBound σ = .ok f) :
    a.rank = r ∧
    a.consts = [(`rank, .integer (Int.ofNat r))] ∧
    f.names.lookup `rank = some (.integer (Int.ofNat r)) ∧
    `rank ∈ f.fixed ∧
    Expr.eval f (.ident `rank) = .ok (.integer (Int.ofNat r)) := by
  have hex : ScaleArgs.extractLaunchParams rankStoreBound =
      .ok ([.scalar `rank (.ident `T.int32), .tensor `out (.tuple [.integer 4]) (.string "int32")], []) := rfl
  obtain ⟨hrk, hconsts, hnt, hnb⟩ :=
    ScaleArgs.ofProgramCore_scalarRank hex (List.mem_cons_self ..) hof
  have hbc : a.boundConsts = [(`rank, .integer (Int.ofNat r))] := by
    simp [ScaleArgs.boundConsts, hconsts, isBoundConst, isLoweringName]
  have htlk : a.tensors.lookup `rank = none := by
    generalize a.tensors = ts at hnt ⊢
    induction ts with
    | nil => rfl
    | cons p ps ih =>
      rcases p with ⟨k, v⟩
      simp only [List.map_cons, List.mem_cons, not_or] at hnt
      have hne : (`rank == k) = Bool.false := beq_false_of_ne hnt.1
      simp only [List.lookup, hne]
      exact ih hnt.2
  have hclk : a.consts.lookup `rank = some (.integer (Int.ofNat r)) := by
    simp [hconsts]
  have hlk := toExecFrameBound_lookup_const hfb hnb htlk hclk (by decide)
  have hfix : `rank ∈ f.fixed := by
    obtain ⟨f0, -, -, hfx, -⟩ := toExecFrameBound_spec hfb
    rw [hfx, hbc]
    simp
  have hev : Expr.eval f (.ident `rank) = .ok (.integer (Int.ofNat r)) := by
    rw [Expr.eval]
    simp [hlk, pure, Except.pure]
  exact ⟨hrk, hconsts, hlk, hfix, hev⟩

/-- Non-vacuous concrete execution witness for every rank `r ∈ {0, 1, 2, 3}` on both
`rank: T.int32` (`rankStoreBound`) and `rank: "int32"` (`rankStoreStrDType`):
`ScaleArgs.ofProgram`, `toExecFrameBound`, and `Expr.step` succeed with zero P1 rewrite
and store `r` into `out[0]` at `.global r`. -/
private def checkExecRank (p : Program) (r : Nat) : Bool :=
  let σ : DistState := { DistState.single default with numRanks := 4 }
  match ScaleArgs.ofProgram p r 4 [0] [0, 0, 0] (fun _ => Bool.true) (support := supportTriv) with
  | .ok a =>
    match a.toExecFrameBound σ with
    | .ok f =>
      match Expr.step f (.assign (.index `out [.atIndex (.integer 0)]) (.ident `rank)) with
      | .ok g => (g.memory.cell ⟨.global r, ⟨"out"⟩, 0⟩).readAs .int == some (Int.ofNat r)
      | .error _ => Bool.false
    | .error _ => Bool.false
  | .error _ => Bool.false

#guard ([0, 1, 2, 3]).all fun r =>
  checkExecRank rankStoreBound r && checkExecRank rankStoreStrDType r

open private VeriTile.TileLang.Expr.assign VeriTile.TileLang.Expr.lookupView VeriTile.TileLang.Expr.narrow from VeriTile.TileLang.DSL.Expr in
/-- Kernel-proved execution theorem: in `rankStoreBound`'s start frame `f` (from
`ScaleArgs.ofProgram` + `toExecFrameBound`), evaluating `rank` yields `Int.ofNat r` and
stepping `out[0] = rank` writes `Int.ofNat r` to `⟨.global r, ⟨"out"⟩, 0⟩` whenever
`out` is bound to its 4-element global int32 region at rank `r`. -/
theorem rankStoreBound_exec_writes_rank
    {r numRanks : Nat} {pid tc : List Nat} {symm : VeriTile.Triton.RegionName → Bool}
    {σ : DistState} {a : ScaleArgs} {f : Expr.Frame}
    (hr : r < int32Limit)
    (hof : ScaleArgs.ofProgram rankStoreBound r numRanks pid tc symm
      (support := supportTriv) = .ok a)
    (hfb : a.toExecFrameBound σ = .ok f)
    (hout : f.names.lookup `out =
      some (.region ⟨⟨.global r, ⟨"out"⟩, 0⟩, [⟨4, 1⟩], .int, Bool.false⟩)) :
    ∃ g, Expr.step f (.assign (.index `out [.atIndex (.integer 0)]) (.ident `rank)) = .ok g ∧
      (g.memory.cell ⟨.global r, ⟨"out"⟩, 0⟩).readAs .int = some (Int.ofNat r) := by
  obtain ⟨-, -, -, -, hev⟩ := rankStoreBound_frame_eval_rank_general hof hfb
  have hzero : Expr.eval f (.integer 0) = .ok (.integer 0) := by
    rw [Expr.eval]
    decide
  have hsub : Expr.subscripts f [.atIndex (.integer 0)] = .ok [.point 0] := by
    rw [Expr.subscripts]
    simp only [hzero, bind, Except.bind, pure, Except.pure]
    rw [Expr.subscripts]
    rfl
  have hnar : (Int32.ofInt (Int.ofNat r)).toInt = Int.ofNat r := by
    have hr' : r < 2 ^ 31 := hr
    have hsz : (Int32.size : Int) = 2 ^ 32 := rfl
    rw [Int32.toInt_ofInt, Int.ofNat_eq_natCast]
    exact Int.bmod_eq_of_le (by rw [hsz]; omega) (by rw [hsz]; omega)
  have hsel : (Expr.Region.mk ⟨.global r, ⟨"out"⟩, 0⟩ [⟨4, 1⟩] .int Bool.false).select [.point 0] =
      .ok ⟨⟨.global r, ⟨"out"⟩, 0⟩, [], .int, Bool.false⟩ := rfl
  let cellVal := VeriTile.Triton.MemCell.of .int (Int32.ofInt (Int.ofNat r)).toInt
  refine ⟨{ f with memory := f.memory.putCell ⟨.global r, ⟨"out"⟩, 0⟩ cellVal }, ?_, ?_⟩
  · unfold Expr.step
    simp only [hev, bind, Except.bind]
    unfold VeriTile.TileLang.Expr.assign VeriTile.TileLang.Expr.lookupView VeriTile.TileLang.Expr.narrow
    simp [hout, hsub, hsel, cellVal, bind, Except.bind, pure, Except.pure]
  · simp only [DistState.putCell, Function.update_self]
    simp only [cellVal, VeriTile.Triton.MemCell.of, VeriTile.Triton.MemCell.readAs, ↓reduceDIte, hnar]
    rfl

/-- UnifiedLaunch + `bindLaunch` start cursor on `rankStoreBound` at rank `r ∈ {0, 1, 2, 3}`
binds `rank` to `r` with zero `dropRankTensor` and zero `declareRank` rewrite. -/
private def checkUnifiedLaunchRank (p : Program) (r : Nat) : Bool :=
  let σ : DistState := { DistState.single default with numRanks := 4 }
  match ScaleArgs.ofProgram p r 4 [0] [0, 0, 0] (fun _ => Bool.true) (support := supportTriv) with
  | .ok a =>
    let body : List Statement := [.assign (.index `out [.atIndex (.integer 0)]) (.ident `rank)]
    match UnifiedLaunch.generatedStart a σ body [] with
    | .ok c =>
      match (Cursor.bindConsts a.boundConsts c).names.lookup `rank with
      | some (.integer v) => v == Int.ofNat r
      | _ => Bool.false
    | .error _ => Bool.false
  | .error _ => Bool.false

theorem rankStoreBound_unifiedLaunch_binds_rank (r : Fin 4) :
    checkUnifiedLaunchRank rankStoreBound r.val = Bool.true ∧
    checkUnifiedLaunchRank rankStoreStrDType r.val = Bool.true := by
  fin_cases r <;> decide +kernel

/-! ## 3. Negative controls (fail closed) -/

private def badScalarName : Program := tilescale {
  def k(): {
    @T.prim_func def m(other: T.int32, out: T.Tensor((4,), "int32")): {
      with T.Kernel(1, threads=32) as bx: { out[0] = other }
    };
    return m
  }
}

private def badScalarFloat : Program := tilescale {
  def k(): {
    @T.prim_func def m(rank: T.float32, out: T.Tensor((4,), "int32")): {
      with T.Kernel(1, threads=32) as bx: { out[0] = 0 }
    };
    return m
  }
}

private def badScalarFloatStr : Program := tilescale {
  def k(): {
    @T.prim_func def m(rank: "float32", out: T.Tensor((4,), "int32")): {
      with T.Kernel(1, threads=32) as bx: { out[0] = 0 }
    };
    return m
  }
}

private def badScalarBool : Program := tilescale {
  def k(): {
    @T.prim_func def m(rank: T.bool, out: T.Tensor((4,), "int32")): {
      with T.Kernel(1, threads=32) as bx: { out[0] = 0 }
    };
    return m
  }
}

private def badScalarInt64 : Program := tilescale {
  def k(): {
    @T.prim_func def m(rank: T.int64, out: T.Tensor((4,), "int32")): {
      with T.Kernel(1, threads=32) as bx: { out[0] = 0 }
    };
    return m
  }
}

private def badScalarTileLang : Program := tilelang {
  def k(): {
    @T.prim_func def m(rank: T.int32, out: T.Tensor((4,), T.int32)): {
      with T.Kernel(1, threads=1) as bx: { out[0] = 0 }
    };
    return m
  }
}

private def badOuterScalar : Program := tilescale {
  def k(rank: T.int32): {
    @T.prim_func def m(out: T.Tensor((4,), "int32")): {
      with T.Kernel(1, threads=32) as bx: { out[0] = 0 }
    };
    return m
  }
}

private def badDupScalar : Program := tilescale {
  def k(): {
    @T.prim_func def m(rank: T.int32, rank: T.int32, out: T.Tensor((4,), "int32")): {
      with T.Kernel(1, threads=32) as bx: { out[0] = rank }
    };
    return m
  }
}

theorem negative_controls_fail_closed :
    badScalarName.accepted = Bool.false ∧
    badScalarFloat.accepted = Bool.false ∧
    badScalarFloatStr.accepted = Bool.false ∧
    badScalarBool.accepted = Bool.false ∧
    badScalarInt64.accepted = Bool.false ∧
    badScalarTileLang.accepted = Bool.false ∧
    badOuterScalar.accepted = Bool.false ∧
    badDupScalar.accepted = Bool.false ∧
    badScalarName.signature.isOk = Bool.false ∧
    badScalarFloat.signature.isOk = Bool.false ∧
    badScalarInt64.signature.isOk = Bool.false ∧
    badScalarTileLang.lower.isOk = Bool.false ∧
    (UnifiedLaunch.scalarRankBindings badScalarName (dummyArgs 0)).isOk = Bool.false ∧
    (UnifiedLaunch.scalarRankBindings badScalarFloat (dummyArgs 0)).isOk = Bool.false ∧
    (UnifiedLaunch.scalarRankBindings badScalarFloatStr (dummyArgs 0)).isOk = Bool.false ∧
    (UnifiedLaunch.scalarRankBindings badScalarBool (dummyArgs 0)).isOk = Bool.false ∧
    (UnifiedLaunch.scalarRankBindings badScalarInt64 (dummyArgs 0)).isOk = Bool.false ∧
    (UnifiedLaunch.scalarRankBindings badDupScalar (dummyArgs 0)).isOk = Bool.false ∧
    (ScaleArgs.ofProgram badScalarName 0 4 [0] [0, 0, 0] (fun _ => Bool.true) (support := supportTriv)).isOk = Bool.false ∧
    (ScaleArgs.ofProgram badScalarFloat 0 4 [0] [0, 0, 0] (fun _ => Bool.true) (support := supportTriv)).isOk = Bool.false ∧
    (ScaleArgs.ofSpecializedKernel badScalarName 0 4 [0] [0, 0, 0] (fun _ => Bool.true) (support := supportTriv)).isOk = Bool.false ∧
    (ScaleArgs.ofSpecializedKernel badScalarFloat 0 4 [0] [0, 0, 0] (fun _ => Bool.true) (support := supportTriv)).isOk = Bool.false := by
  decide +kernel

-- Malformed scalar annotations must fail at parse time.
run_cmd do
  let env ← Lean.getEnv
  let bads := [
    "tilescale { def k(): { @T.prim_func def m(rank: 42, out: T.Tensor((4,), \"int32\")): { with T.Kernel(1) as bx: { out[0] = 0 } }; return m } }",
    "tilescale { def k(): { @T.prim_func def m(rank: T.Tensor, out: T.Tensor((4,), \"int32\")): { with T.Kernel(1) as bx: { out[0] = 0 } }; return m } }",
    "tilescale { def k(): { @T.prim_func def m(rank: T.int32 + 1, out: T.Tensor((4,), \"int32\")): { with T.Kernel(1) as bx: { out[0] = 0 } }; return m } }",
    "tilescale { def k(): { @T.prim_func def m(rank: T.unregistered, out: T.Tensor((4,), \"int32\")): { with T.Kernel(1) as bx: { out[0] = 0 } }; return m } }",
    "tilelang { def k(): { @T.prim_func def m(rank: T.wgmma_mma, out: T.Tensor((4,), T.int32)): { with T.Kernel(1) as bx: { out[0] = 0 } }; return m } }"
  ]
  for txt in bads do
    if (Lean.Parser.runParserCategory env `term txt).isOk then
      throwError "unexpected parse of malformed scalar annotation: {txt}"

/-! ## 4. Axiom hygiene -/

#axiomsClean k23_param_scalar
#axiomsClean k25_param_scalar
#axiomsClean k26_param_scalar
#axiomsClean k28_param_scalar
#axiomsClean deepep_hasScalarRank_noRankTensor
#axiomsClean rankStore_accepted
#axiomsClean rankStoreFactory_bind_signature
#axiomsClean rankStoreBound_frame_eval_rank_general
#axiomsClean rankStoreBound_exec_writes_rank
#axiomsClean rankStoreBound_unifiedLaunch_binds_rank
#axiomsClean negative_controls_fail_closed
#axiomsClean ScaleArgs.ofProgramCore_valid
#axiomsClean ScaleArgs.ofProgramCore_scalarRank
#axiomsClean UnifiedLaunch.scalarRankBindings_eq_singleton

end VeriTile.Tests.TileScaleParameterScalar
