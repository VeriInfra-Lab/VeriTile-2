import bench.tilelang.k19_gemm_rs.References
import bench.tilelang.k19_gemm_rs.Proofs
import VeriTile.TileLang.Scale.Uint32StoreCut
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Sync-tail generated-program link for TileScale K19
(`gemm_kernel.main`, `gemm_rs_producer.py:63-65`), connecting verbatim
`bench/tilelang/k19_gemm_rs/References.lean` through `VeriTile.TileLang.Scale.Uint32GuardCut` and
`VeriTile.TileLang.Scale.Uint32StoreCut` (`Nested.programWithUint32GuardAndStore` and
`Nested.threadLaunchAtWithUint32GuardAndStore`) to the S4 arrival/release model in
`bench/tilelang/k19_gemm_rs/Proofs.lean`, with both `counter_signal_buf` and `scatter_signal_buf`
bound at their declared `T.uint32` (`.nat`) dtype.

1. **Verbatim AST extraction (`k19SyncSeq`, `k19_sync_seq_extracted`)**:
   Extracts the exact 2-statement producer sync tail
   `val[0] = T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release");`
   `if T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1: T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")`
   directly from `References.program` (`if segment <= segment_end:` body) and proves syntactic
   equality with the verbatim AST sub-statements and `Proofs.expectedThresholdCond`.
2. **Parametric / symbolic execution (`k19_sync_step1_symbolic`, `k19_sync_guard_symbolic`,
   `k19_sync_guard_iff_last_arriver`)**:
   Drives verbatim `k19SyncSeq` through `Nested.programWithUint32GuardAndStore` for arbitrary rank
   `r`, CTA `ctaIdx`, warp/thread `(g, t)`, segment `seg < numSegs`, arbitrary tile count
   `1 ≤ numPidN * tiledMSize < 2^31`, arbitrary returned `old < 2^31`, arbitrary memory `σ`,
   and arbitrary `Ops.Library`, with `counter_signal_buf` and `scatter_signal_buf` both at
   declared `.nat` (`T.uint32`):
   - Step 1 emits `.access .update (counterAddr r seg) (.atomic .gpu .release)` with
     `.update (CursorEvent.addWord 1)` and schedules writeback `val[0] := old`.
   - Step 2 writes back `val[0] := .of .nat old`, evaluates the verbatim K19 guard
     `T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1`, and emits
     `.access .store (scatterAddr r seg) (.atomic .gpu .release)` with `.store (.of .nat 1)`
     if and only if `old = numPidN * tiledMSize - 1` (finishing with no `T.st` otherwise).
3. **S4 event-for-event agreement with `Proofs.lean` (`k19_generated_events_match_proofs_model`,
   `k19_generated_step1_no_sync_across_ctas`)**:
   Proves exact `Event` equality with `Proofs.prodAddEmit r seg ctaIdx .release` (upstream
   release-only model `Proofs.releaseOnlyLaunch`), pointwise agreement of `CursorEvent.addWord 1`
   with `Proofs.addOneCell` on `n + 1 < 2^32`, exact `Event` and `AccessValue` (`.store (.of .nat 1)`)
   equality with `Proofs.prodSignalEmit r seg ctaIdx (.atomic .gpu .release)` (shared by
   `Proofs.releaseOnlyLaunch` and `Proofs.k19Launch`), exact arrival-predicate agreement with
   `Proofs.oldNatOf`, and direct transfer of `Proofs.upstream_release_only_atom_add_no_sync` to
   the verbatim generated Step-1 event on `Proofs.prodAgent` CTA agents (`prodAgent r 0`,
   `prodAgent r 1`).
4. **Concrete sync-tail `Nested.threadLaunchAtWithUint32GuardAndStore` witnesses & `FootprintSound`**:
   Drives `k19LaunchBody` — a 3-statement synthetic prefix (`segment = 0; num_pid_n = 2;
   tiled_m_size = 2`) prepended to verbatim `k19SyncSeq` — with hand-built
   `k19ConcreteArgs.tensors` (all three buffers at `.nat`) for both last-arriver (`old = 3`) and
   non-last-arriver (`old = 2`) sync-tail launch witnesses, plus parametric and concrete
   `FootprintSound` with zero open `Expr.Scoped` premises.
5. **Fail-closed negative controls on the verbatim K19 sync tail**:
   - Upper-half `uint32` `old = 2^31` (`2147483648`) -> `"uint32 value outside signed int32 range"`.
   - Overflowing `num_pid_n * tiled_m_size` RHS -> `"signed int32 overflow"`.
   - Frozen `Nested.program` / `Nested.walk` (without `Uint32GuardCut`) refuses the verbatim K19
     guard fail-closed with `"unsupported scalar expression"` and blocks the segment (`none`).
   - Frozen `Cursor.resolveCut` and `Uint32GuardCut` WITHOUT `Uint32StoreCut` refuse `.nat`
     `scatter_signal_buf` in `k19StStmt` (and block the last-arriver Step-2 segment) with
     `"expected one int32 cell"`.
   - `Uint32StoreCut` refuses out-of-range store values `-1` and `2^32` on `.nat`
     `scatter_signal_buf` with `"uint32 T.st value outside [0, 2^32)"`. -/

namespace VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleK19GemmRS VeriTile.Bench.TileScaleK19GemmRS.Proofs
open VeriTile.Triton (MemCell TileDType)

/-! ## Section 1: Exact Verbatim AST Extraction from `References.program` -/

/-- UNSIGNED (#2596). Extract the body of the `if segment <= segment_end:` branch from
`References.program` (`gemm_rs_producer.py:57-65`). -/
def extractSegmentBranchBody (p : Program) : Option (List Statement) :=
  match extractMainKernelBody p with
  | none => none
  | some body =>
    body.findSome? fun
      | .branch (.binary .le (.ident `segment) (.ident `segment_end)) yes [] => some yes
      | _ => none

/-- UNSIGNED (#2596). Extract the verbatim producer sync tail starting at
`val[0] = T.atom_add(...)` inside `if segment <= segment_end:` (`gemm_rs_producer.py:63-65`). -/
def extractK19SyncSeq (p : Program) : Option (List Statement) :=
  match extractSegmentBranchBody p with
  | none => none
  | some inner =>
    let tail := inner.dropWhile fun
      | .assign (.index `val [.atIndex (.integer 0)]) (.call `T.atom_add _) => Bool.false
      | _ => Bool.true
    if tail.isEmpty then none else some tail

/-- UNSIGNED (#2596). Verbatim 2-statement K19 producer sync sequence extracted directly from
`References.program`. Every generated-program execution and negative control below drives this
verbatim extracted AST list. -/
def k19SyncSeq : List Statement :=
  (extractK19SyncSeq program).getD []

/-- UNSIGNED (#2596). Expected verbatim `val[0] = T.atom_add(counter_signal_buf[segment], 1,
scope="gpu", sem="release")` statement (`gemm_rs_producer.py:63`). -/
def k19AtomStmt : Statement :=
  .assign (.index `val [.atIndex (.integer 0)])
    (.call `T.atom_add
      [.pos (.index `counter_signal_buf [.atIndex (.ident `segment)]),
       .pos (.integer 1),
       .keyword `scope (.string "gpu"),
       .keyword `sem (.string "release")])

/-- UNSIGNED (#2596). Expected verbatim `T.st(scatter_signal_buf[segment], 1, scope="gpu",
sem="release")` statement (`gemm_rs_producer.py:65`). -/
def k19StStmt : Statement :=
  .invoke `T.st
    [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
     .pos (.integer 1),
     .keyword `scope (.string "gpu"),
     .keyword `sem (.string "release")]

/-- UNSIGNED (#2596). Expected verbatim K19 last-arriver conditional branch (`gemm_rs_producer.py:64-65`)
using `Proofs.expectedThresholdCond`. -/
def k19GuardBranch : Statement :=
  .branch expectedThresholdCond [k19StStmt] []

/-- UNSIGNED (#2596). Verbatim AST extraction theorem: `k19SyncSeq` extracted from
`References.program` is syntactically equal to `[k19AtomStmt, k19GuardBranch]`, forms the exact
trailing suffix of `if segment <= segment_end:`, and is matched by `Uint32GuardCut.uint32CastGuard?`. -/
theorem k19_sync_seq_extracted :
    extractK19SyncSeq program = some [k19AtomStmt, k19GuardBranch] ∧
    k19SyncSeq = [k19AtomStmt, k19GuardBranch] ∧
    (∃ pre, extractSegmentBranchBody program = some (pre ++ k19SyncSeq)) ∧
    Uint32GuardCut.uint32CastGuard? expectedThresholdCond =
      some ⟨.eq, `val, [.atIndex (.integer 0)],
        .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ ∧
    Uint32GuardCut.hasUint32GuardList k19SyncSeq = Bool.true :=
  ⟨rfl, rfl, ⟨((extractSegmentBranchBody program).getD []).take 5, rfl⟩, rfl, rfl⟩

/-! ## Section 2: Parametric / Symbolic Execution through `Nested.programWithUint32GuardAndStore` -/

/-- UNSIGNED (#2596). Producer thread worker on rank `r`, CTA `prodCta r ctaIdx`, warp `g`,
thread `t`. -/
def k19Worker (r : Rank) (ctaIdx g t : Nat) : Worker :=
  ⟨{ mode := .tileScale
     rounding := .triv
     support := Ops.supportConservative
     allocs := []
     cta := prodCta r ctaIdx },
   some (g, t)⟩

/-- UNSIGNED (#2596). Thread-private `uint32` result cell `val[0]` on `prodCta r ctaIdx`,
thread `t`. -/
def k19ValAddr (r : Rank) (ctaIdx t : Nat) : Addr :=
  ⟨.local (prodCta r ctaIdx) t, ⟨"val"⟩, 0⟩

/-- UNSIGNED (#2596). Lexical bindings for K19 producer sync on rank `r`, CTA `ctaIdx`, thread `t`,
with `numSegs`-element `T.uint32` (`.nat`) signal buffers `counter_signal_buf` and
`scatter_signal_buf` (matching `References.lean`), thread-private `uint32` cell `val`, segment
`seg`, and threshold dimensions `numPidN`, `tiledMSize`. -/
def k19Names (r : Rank) (ctaIdx t numSegs seg numPidN tiledMSize : Nat) :
    List (Name × Expr.Scalar) :=
  [(`counter_signal_buf, .region ⟨counterAddr r 0, Expr.denseAxes [numSegs], .nat, Bool.false⟩),
   (`scatter_signal_buf, .region ⟨scatterAddr r 0, Expr.denseAxes [numSegs], .nat, Bool.false⟩),
   (`val, .region ⟨k19ValAddr r ctaIdx t, Expr.denseAxes [1], .nat, Bool.false⟩),
   (`segment, .integer seg),
   (`num_pid_n, .integer numPidN),
   (`tiled_m_size, .integer tiledMSize)]

/-- UNSIGNED (#2596). Declared `T.uint32` (`.nat`) signal buffers for K19 producer sync:
`counter_signal_buf` (atomic counter) and `scatter_signal_buf` (release flag, lowered through
`Uint32StoreCut` to store `.of .nat 1`, matching `Proofs.prodSignalEmit`). -/
def k19Signals : List Name :=
  [`counter_signal_buf, `scatter_signal_buf]

/-- UNSIGNED (#2596). Fixed buffer names in the K19 sync frame. -/
def k19Fixed : List Name :=
  [`counter_signal_buf, `scatter_signal_buf, `val]

/-- UNSIGNED (#2596). Signal layout: both `counter_signal_buf` and `scatter_signal_buf` are
declared `T.uint32` (`.nat`) signal buffers with no signed `SignalRegion.Reading` layout. -/
def k19Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

/-- UNSIGNED (#2596). Initial cursor running verbatim `k19SyncSeq` extracted from
`References.program`. -/
def k19SyncCursor (r : Rank) (ctaIdx t numSegs seg numPidN tiledMSize : Nat) : Cursor :=
  Cursor.start ⟨.single default, k19Names r ctaIdx t numSegs seg numPidN tiledMSize, k19Fixed, none⟩
    k19SyncSeq k19Signals

/-- UNSIGNED (#2596). Post-`atom_add` cursor with pending thread-private writeback `val[0] := old`
and remaining verbatim guard branch `[k19GuardBranch]`. -/
def k19PostAtomCursor (r : Rank) (ctaIdx t numSegs seg numPidN tiledMSize old : Nat) : Cursor :=
  { Cursor.start ⟨.single default, k19Names r ctaIdx t numSegs seg numPidN tiledMSize, k19Fixed, none⟩
      [k19GuardBranch] k19Signals with
    pending := some ⟨k19ValAddr r ctaIdx t, BitVec.ofNat 32 old⟩ }

/-- UNSIGNED (#2596). Post-`T.st` terminal cursor (`todo = []`). -/
def k19DoneCursor (r : Rank) (ctaIdx t numSegs seg numPidN tiledMSize : Nat) : Cursor :=
  Cursor.start ⟨.single default, k19Names r ctaIdx t numSegs seg numPidN tiledMSize, k19Fixed, none⟩
    [] k19Signals

/-- UNSIGNED (#2596). Point selection on a dense 1D region of extent `extent`. -/
theorem select_dense1 (base : Addr) (extent : Nat) (dt : TileDType) (i64 : Bool)
    (idx : Nat) (hidx : idx < extent) :
    Expr.Region.select ⟨base, Expr.denseAxes [extent], dt, i64⟩ [.point (idx : Int)] =
      .ok ⟨{ base with offset := base.offset + idx }, [], dt, i64⟩ := by
  have h0 : (0 : Int) ≤ (idx : Int) := Int.natCast_nonneg idx
  have h1 : (idx : Int) < (extent : Int) := Int.ofNat_lt.mpr hidx
  simp [Expr.Region.select, Expr.denseAxes, h0, h1, bind, Except.bind, pure, Except.pure]

/-- UNSIGNED (#2596). Evaluation of signed 32-bit multiplication on integer expressions. -/
theorem eval_mul_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a))
    (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .mul x y) =
      if -(2 ^ 31 : Int) ≤ a * b && a * b < 2 ^ 31 then .ok (.integer (a * b))
      else .error "signed int32 overflow" := by
  rw [Expr.eval]
  · rw [hx, hy]
    with_unfolding_all rfl
  all_goals intro h; cases h

/-- UNSIGNED (#2596). Evaluation of signed 32-bit decrement `x - 1` on an integer expression. -/
theorem eval_sub_one_int {f : Expr.Frame} {x : Value} {a : Int}
    (hx : Expr.eval f x = .ok (.integer a)) :
    Expr.eval f (.binary .sub x (.integer 1)) =
      if -(2 ^ 31 : Int) ≤ a - 1 && a - 1 < 2 ^ 31 then .ok (.integer (a - 1))
      else .error "signed int32 overflow" := by
  rw [Expr.eval]
  · rw [hx]
    with_unfolding_all rfl
  all_goals intro h; cases h

/-- UNSIGNED (#2596). Frame-generic evaluation of `num_pid_n * tiled_m_size - 1` in range. -/
theorem eval_mul_sub_one_ok {f : Expr.Frame} {numPidN tiledMSize : Nat}
    (hn : f.names.lookup `num_pid_n = some (.integer numPidN))
    (ht : f.names.lookup `tiled_m_size = some (.integer tiledMSize))
    (hK1 : 1 ≤ numPidN * tiledMSize) (hK2 : numPidN * tiledMSize < 2 ^ 31) :
    Expr.eval f
      (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)) =
      .ok (.integer ((numPidN * tiledMSize : Int) - 1)) := by
  have h1 : Expr.eval f (.ident `num_pid_n) = .ok (.integer numPidN) := by
    rw [Expr.eval]; simp [hn, pure, Except.pure]
  have h2 : Expr.eval f (.ident `tiled_m_size) = .ok (.integer tiledMSize) := by
    rw [Expr.eval]; simp [ht, pure, Except.pure]
  have hprod : ((numPidN * tiledMSize : Nat) : Int) = (numPidN : Int) * tiledMSize :=
    Nat.cast_mul numPidN tiledMSize
  have hmul : Expr.eval f (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) =
      .ok (.integer ((numPidN : Int) * tiledMSize)) := by
    rw [eval_mul_int h1 h2]
    have hlo : -(2 ^ 31 : Int) ≤ (numPidN : Int) * tiledMSize := by omega
    have hhi : (numPidN : Int) * tiledMSize < 2 ^ 31 := by omega
    rw [if_pos (by simp only [hlo, hhi, decide_true, Bool.and_self])]
  rw [eval_sub_one_int hmul]
  have hlo : -(2 ^ 31 : Int) ≤ (numPidN : Int) * tiledMSize - 1 := by omega
  have hhi : (numPidN : Int) * tiledMSize - 1 < 2 ^ 31 := by omega
  rw [if_pos (by simp only [hlo, hhi, decide_true, Bool.and_self])]

/-- UNSIGNED (#2596). Frame-generic overflow refusal of `num_pid_n * tiled_m_size - 1`. -/
theorem eval_mul_sub_one_overflow {f : Expr.Frame} {numPidN tiledMSize : Nat}
    (hn : f.names.lookup `num_pid_n = some (.integer numPidN))
    (ht : f.names.lookup `tiled_m_size = some (.integer tiledMSize))
    (hov : 2 ^ 31 ≤ numPidN * tiledMSize) :
    Expr.eval f
      (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)) =
      .error "signed int32 overflow" := by
  have h1 : Expr.eval f (.ident `num_pid_n) = .ok (.integer numPidN) := by
    rw [Expr.eval]; simp [hn, pure, Except.pure]
  have h2 : Expr.eval f (.ident `tiled_m_size) = .ok (.integer tiledMSize) := by
    rw [Expr.eval]; simp [ht, pure, Except.pure]
  have hprod : ((numPidN * tiledMSize : Nat) : Int) = (numPidN : Int) * tiledMSize :=
    Nat.cast_mul numPidN tiledMSize
  have hmul : Expr.eval f (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) =
      .error "signed int32 overflow" := by
    rw [eval_mul_int h1 h2]
    have hnot : ¬ ((numPidN : Int) * tiledMSize < 2 ^ 31) := by omega
    rw [if_neg (by simp only [hnot, decide_false, Bool.and_false, Bool.false_eq_true, not_false_eq_true])]
  rw [Expr.eval]
  · rw [hmul]; rfl
  all_goals intro h; cases h

/-- UNSIGNED (#2596). Frame-generic thread-private `val[0]` writeback for any cursor with pending
`val[0] := old`. -/
theorem k19_writeback_symbolic_frame
    (r : Rank) (ctaIdx g t old : Nat) (p1 : Cursor)
    (hpend : p1.pending = some ⟨k19ValAddr r ctaIdx t, BitVec.ofNat 32 old⟩) (σ : DistState) :
    (LocalWord.writeback (k19Worker r ctaIdx g t) p1.pending).run (p1.frame σ) =
      .ok (p1.frame (σ.putCell (k19ValAddr r ctaIdx t) (.of .nat (BitVec.ofNat 32 old).toNat))) := by
  rw [hpend]
  simp only [LocalWord.writeback, k19Worker, k19ValAddr, ↓reduceIte]
  with_unfolding_all rfl

/-- UNSIGNED (#2596). Frame-generic `val[0]` cell resolution for any frame binding `val` at
`k19ValAddr r ctaIdx t`. -/
theorem k19_resolveValCell_frame
    (r : Rank) (ctaIdx t : Nat) (f : Expr.Frame)
    (hval : f.names.lookup `val =
      some (.region ⟨k19ValAddr r ctaIdx t, Expr.denseAxes [1], .nat, Bool.false⟩)) :
    Uint32GuardCut.resolveUint32Cell f `val [.atIndex (.integer 0)] =
      .ok ⟨k19ValAddr r ctaIdx t, [], .nat, Bool.false⟩ := by
  have hlu : Uint32GuardCut.lookupRegion f `val =
      .ok ⟨k19ValAddr r ctaIdx t, Expr.denseAxes [1], .nat, Bool.false⟩ := by
    simp [Uint32GuardCut.lookupRegion, hval]
  have hsub : Expr.subscripts f [.atIndex (.integer 0)] = .ok [.point ((0 : Nat) : Int)] := by
    have h0 : Expr.eval f (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]
      simp [bind, Except.bind, pure, Except.pure]
    rw [Expr.subscripts, h0]
    with_unfolding_all rfl
  unfold Uint32GuardCut.resolveUint32Cell
  rw [hlu]
  dsimp only [bind, Except.bind]
  rw [hsub]
  dsimp only [bind, Except.bind]
  rw [select_dense1 (k19ValAddr r ctaIdx t) 1 .nat Bool.false 0 (by omega)]
  simp [k19ValAddr, pure, Except.pure]

/-- UNSIGNED (#2596). Reading a `uint32` cell in `[0, 2^31)` as signed `int32`. -/
theorem readUint32AsInt32_ok {n : Nat} (hlt : n < 2 ^ 31) :
    Uint32GuardCut.readUint32AsInt32 (.of .nat n) = .ok (n : Int) := by
  have hread : (MemCell.of .nat n).readAs .nat = some n := rfl
  unfold Uint32GuardCut.readUint32AsInt32
  rw [hread]
  dsimp only
  rw [if_pos hlt]
  rfl

/-- UNSIGNED (#2596). Upper-half `uint32` cell refusal (`n ≥ 2^31`) on signed `int32` cast. -/
theorem readUint32AsInt32_err {n : Nat} (hge : 2 ^ 31 ≤ n) :
    Uint32GuardCut.readUint32AsInt32 (.of .nat n) =
      .error "uint32 value outside signed int32 range" := by
  have hread : (MemCell.of .nat n).readAs .nat = some n := rfl
  unfold Uint32GuardCut.readUint32AsInt32
  rw [hread]
  dsimp only
  rw [if_neg (Nat.not_lt.mpr hge)]
  rfl

/-- UNSIGNED (#2596). Frame-generic symbolic resolution of verbatim `k19AtomStmt` on any
continuation cursor `q` with `q.signals = k19Signals` binding `counter_signal_buf`, `segment`,
and `val`. -/
theorem k19_resolveAtom_frame (r : Rank) (ctaIdx g t numSegs seg : Nat) (q : Cursor)
    (hqSig : q.signals = k19Signals)
    (hqCnt : q.names.lookup `counter_signal_buf =
      some (.region ⟨counterAddr r 0, Expr.denseAxes [numSegs], .nat, Bool.false⟩))
    (hqSeg : q.names.lookup `segment = some (.integer seg))
    (hqVal : q.names.lookup `val =
      some (.region ⟨k19ValAddr r ctaIdx t, Expr.denseAxes [1], .nat, Bool.false⟩))
    (hseg : seg < numSegs) :
    ∃ k1,
      q.resolveCutWithUint32GuardAndStore k19AtomStmt (k19Worker r ctaIdx g t).agent k19Layout =
        .ok (.emitGroup
          ⟨(k19Worker r ctaIdx g t).agent,
            .access .update (counterAddr r seg) (.atomic .gpu .release),
            .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩
          [] k1) ∧
      ∀ old : Nat, old < 2 ^ 32 →
        k1 [some (.of .nat old)] =
          .ok { q with pending := some ⟨k19ValAddr r ctaIdx t, BitVec.ofNat 32 old⟩ } := by
  rcases q with ⟨names, fixed, floats, todo, signals, pending, terminal⟩
  dsimp only at hqSig hqCnt hqSeg hqVal
  subst hqSig
  let q : Cursor := ⟨names, fixed, floats, todo, k19Signals, pending, terminal⟩
  let wordStep : Except String Expr.Region := do
    let some (.region view) := names.lookup `counter_signal_buf | throw "unbound signal"
    let reg ← view.select (← Expr.subscripts (q.frame (.single default)) [.atIndex (.ident `segment)])
    unless reg.axes.isEmpty && (reg.dtype == .int || reg.dtype == .nat) do
      throw "expected one integer signal cell"
    return reg
  have hStep : q.resolveCutWithUint32GuardAndStore k19AtomStmt (k19Worker r ctaIdx g t).agent
        k19Layout =
      (do
        let reg ← wordStep
        if reg.int64 then throw "expected a 32-bit atom_add target"
        if reg.dtype == .nat then
          unless (k19Layout reg.base).isNone do
            throw "uint32 conflicts with a signed signal layout"
        else
          unless k19Layout reg.base = some .int32 do
            throw "signal layout mismatch"
        let some (.region dst) := names.lookup `val | throw "unbound atomic result buffer"
        let slot ← dst.select (← Expr.subscripts (q.frame (.single default)) [.atIndex (.integer 0)])
        unless slot.axes.isEmpty && slot.dtype == .nat &&
            slot.base.space == .local (prodCta r ctaIdx) t do
          throw "expected a thread-private uint32 result cell"
        let some cut := CursorEvent.atomAdd (k19Worker r ctaIdx g t).agent reg.base
            "gpu" "release" (BitVec.ofInt 32 1) (fun old =>
              .ok { q with pending := some ⟨slot.base, old⟩ })
          | throw "unsupported atom_add order or scope"
        return cut) := by
    with_unfolding_all rfl
  have hsubSeg : Expr.subscripts (q.frame (.single default)) [.atIndex (.ident `segment)] =
      .ok [.point (seg : Int)] := by
    have hev : Expr.eval (q.frame (.single default)) (.ident `segment) = .ok (.integer seg) := by
      rw [Expr.eval]; simp [q, Cursor.frame, hqSeg, pure, Except.pure]
    rw [Expr.subscripts, hev]
    with_unfolding_all rfl
  have hsubVal : Expr.subscripts (q.frame (.single default)) [.atIndex (.integer 0)] =
      .ok [.point ((0 : Nat) : Int)] := by
    have h0 : Expr.eval (q.frame (.single default)) (.integer 0) = .ok (.integer 0) := by
      rw [Expr.eval]; simp [bind, Except.bind, pure, Except.pure]
    rw [Expr.subscripts, h0]
    with_unfolding_all rfl
  have hsel := select_dense1 (counterAddr r 0) numSegs .nat Bool.false seg hseg
  have hwordOk : wordStep = .ok ⟨counterAddr r seg, [], .nat, Bool.false⟩ := by
    dsimp only [wordStep]
    rw [hqCnt, hsubSeg]
    dsimp only [bind, Except.bind]
    rw [hsel]
    dsimp only [bind, Except.bind]
    simp [counterAddr, pure, Except.pure]
  have hselVal := select_dense1 (k19ValAddr r ctaIdx t) 1 .nat Bool.false 0 (by omega)
  rw [hStep, hwordOk]
  dsimp only [bind, Except.bind]
  simp only [k19Layout, Option.isNone_none, ↓reduceIte, pure, Except.pure]
  rw [hqVal]
  dsimp only [bind, Except.bind]
  rw [hsubVal]
  dsimp only [bind, Except.bind]
  rw [hselVal]
  dsimp only [bind, Except.bind]
  have hsp : (({ k19ValAddr r ctaIdx t with offset := (k19ValAddr r ctaIdx t).offset + 0 }).space ==
      .local (prodCta r ctaIdx) t) = Bool.true := by
    simp [k19ValAddr]
  have haddr0 : { k19ValAddr r ctaIdx t with offset := (k19ValAddr r ctaIdx t).offset + 0 } =
      k19ValAddr r ctaIdx t := by
    simp [k19ValAddr]
  have hatom : CursorEvent.atomAdd (k19Worker r ctaIdx g t).agent (counterAddr r seg)
      "gpu" "release" (BitVec.ofInt 32 1)
      (fun old => .ok { q with pending := some ⟨k19ValAddr r ctaIdx t, old⟩ }) =
      some (.emitGroup
        ⟨(k19Worker r ctaIdx g t).agent,
          .access .update (counterAddr r seg) (.atomic .gpu .release),
          .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩
        []
        (fun
          | [some cell] => do
            let some n := cell.readAs .nat | throw "expected a uint32 atom_add result"
            unless n < 2 ^ 32 do throw "atom_add result outside uint32"
            .ok { q with pending := some ⟨k19ValAddr r ctaIdx t, BitVec.ofNat 32 n⟩ }
          | _ => .error "expected a single event result")) := by
    with_unfolding_all rfl
  simp only [hsp, haddr0]
  rw [hatom]
  refine ⟨_, rfl, fun old hold => ?_⟩
  have hread : (MemCell.of .nat old).readAs .nat = some old := rfl
  dsimp only
  rw [hread]
  dsimp only
  rw [if_pos hold]
  rfl

/-- UNSIGNED (#2596). Frame-generic symbolic resolution of verbatim `k19StStmt` on any continuation
cursor `qDone` binding `scatter_signal_buf` and `segment` with TileScale `71e7145` source. -/
theorem k19_resolveSt_frame (r : Rank) (ctaIdx g t numSegs seg : Nat) (qDone : Cursor)
    (hqSig : qDone.signals.contains `scatter_signal_buf = Bool.true)
    (hqScat : qDone.names.lookup `scatter_signal_buf =
      some (.region ⟨scatterAddr r 0, Expr.denseAxes [numSegs], .nat, Bool.false⟩))
    (hqSeg : qDone.names.lookup `segment = some (.integer seg))
    (hqSrc : MemCut.sourceOf qDone.names = .tileScale71e7145)
    (hseg : seg < numSegs) :
    qDone.resolveCutWithUint32GuardAndStore k19StStmt (k19Worker r ctaIdx g t).agent k19Layout =
      .ok (.emitGroup
        ⟨(k19Worker r ctaIdx g t).agent,
          .access .store (scatterAddr r seg) (.atomic .gpu .release),
          .store (.of .nat 1)⟩
        []
        (fun _ => .ok qDone)) := by
  have hisU32 : Uint32StoreCut.isUint32SignalSt qDone
      [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
       .pos (.integer 1),
       .keyword `scope (.string "gpu"),
       .keyword `sem (.string "release")] = Bool.true := by
    unfold Uint32StoreCut.isUint32SignalSt
    change (if qDone.signals.contains `scatter_signal_buf then
      match qDone.names.lookup `scatter_signal_buf with
      | some (.region view) => view.dtype == .nat
      | _ => Bool.false
      else Bool.false) = Bool.true
    rw [hqSig, hqScat]
    rfl
  have hcell : qDone.uint32SignalCell (.index `scatter_signal_buf [.atIndex (.ident `segment)]) =
      .ok ⟨scatterAddr r seg, [], .nat, Bool.false⟩ := by
    have hsub : Expr.subscripts (qDone.frame (.single default)) [.atIndex (.ident `segment)] =
        .ok [.point (seg : Int)] := by
      have hev : Expr.eval (qDone.frame (.single default)) (.ident `segment) = .ok (.integer seg) := by
        rw [Expr.eval]; simp [Cursor.frame, hqSeg, pure, Except.pure]
      rw [Expr.subscripts, hev]
      with_unfolding_all rfl
    have hcs : (!([Index.atIndex (.ident `segment)]).isEmpty &&
        (Params.indicesNames [Index.atIndex (.ident `segment)]).isEmpty) = Bool.true := rfl
    unfold Cursor.uint32SignalCell
    dsimp only
    rw [if_pos hqSig, if_pos hcs]
    dsimp only [bind, Except.bind, pure, Except.pure]
    rw [hqScat, hsub]
    dsimp only [bind, Except.bind]
    rw [select_dense1 (scatterAddr r 0) numSegs .nat Bool.false seg hseg]
    simp [scatterAddr]
  have hpeer : MemCut.peer (k19Worker r ctaIdx g t).agent qDone.names (scatterAddr r seg) none =
      .ok (scatterAddr r seg) := by
    simp [MemCut.peer, scatterAddr, Worker.agent, k19Worker, Agent.rankOf, prodCta]
  have hval : Uint32StoreCut.uint32StoreCell (.integer 1) = .ok (.of .nat 1) :=
    Uint32StoreCut.uint32StoreCell_ok_nat (n := 1) (by decide)
  have hlower : Mem.lower (MemCut.sourceOf qDone.names) .st "gpu" "release"
      (MemCut.args (k19Worker r ctaIdx g t).agent (scatterAddr r seg)) =
      some (.lanes [[.access .store (scatterAddr r seg) (.atomic .gpu .release)]]) := by
    rw [hqSrc]; rfl
  have hStep : qDone.resolveCutWithUint32GuardAndStore k19StStmt (k19Worker r ctaIdx g t).agent
        k19Layout =
      (do
        let reg ← qDone.uint32SignalCell (.index `scatter_signal_buf [.atIndex (.ident `segment)])
        let p ← MemCut.peer (k19Worker r ctaIdx g t).agent qDone.names reg.base none
        unless (k19Layout p).isNone do throw "uint32 conflicts with a signed signal layout"
        let cell ← Uint32StoreCut.uint32StoreCell (.integer 1)
        let some (.lanes [[e]]) := Mem.lower (MemCut.sourceOf qDone.names) .st "gpu" "release"
            (MemCut.args (k19Worker r ctaIdx g t).agent p)
          | throw "unsupported st order or scope"
        return .emitGroup ⟨(k19Worker r ctaIdx g t).agent, e, .store cell⟩ [] fun _ => .ok qDone) := by
    have hdisp : qDone.resolveCutWithUint32GuardAndStore k19StStmt (k19Worker r ctaIdx g t).agent
          k19Layout =
        if Uint32StoreCut.isUint32SignalSt qDone
            [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
             .pos (.integer 1),
             .keyword `scope (.string "gpu"),
             .keyword `sem (.string "release")] then
          qDone.resolveUint32St (k19Worker r ctaIdx g t).agent
            [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
             .pos (.integer 1),
             .keyword `scope (.string "gpu"),
             .keyword `sem (.string "release")] k19Layout
        else
          qDone.resolveCutWithUint32Guard k19StStmt (k19Worker r ctaIdx g t).agent k19Layout := by
      with_unfolding_all rfl
    rw [hdisp, if_pos hisU32]
    with_unfolding_all rfl
  rw [hStep, hcell]
  dsimp only [bind, Except.bind]
  rw [hpeer]
  dsimp only [bind, Except.bind, k19Layout, Option.isNone_none, ↓reduceIte, pure, Except.pure]
  rw [hval]
  dsimp only [bind, Except.bind]
  rw [hlower]
  rfl

/-- UNSIGNED (#2596). Symbolic Step 1 of verbatim `k19SyncSeq` through
`Nested.programWithUint32GuardAndStore`: for arbitrary `r`, `ctaIdx`, `g`, `t`, `seg < numSegs`,
`numPidN`, `tiledMSize`, `σ`, and `lib`, the segment preserves `σ`, `next` emits
`.access .update (counterAddr r seg) (.atomic .gpu .release)` with
`.update (CursorEvent.addWord 1)`, and feeding any `old < 2^32` returns
`.ok (k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old)`. -/
theorem k19_sync_step1_symbolic (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize : Nat)
    (hseg : seg < numSegs) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt (k19Worker r ctaIdx g t).mode
      (k19Worker r ctaIdx g t).support (k19Worker r ctaIdx g t).rounding) :
    let w := k19Worker r ctaIdx g t
    let p0 := k19SyncCursor r ctaIdx t numSegs seg numPidN tiledMSize
    let prog := Nested.programWithUint32GuardAndStore w k19Layout lib
    (prog.segment (.ok p0)).run σ = some σ ∧
    ∃ k1,
      prog.next (.ok p0) σ =
        .emitGroup
          ⟨w.agent,
            .access .update (counterAddr r seg) (.atomic .gpu .release),
            .update (CursorEvent.addWord (BitVec.ofInt 32 1))⟩
          [] k1 ∧
      ∀ old : Nat, old < 2 ^ 32 →
        k1 [some (.of .nat old)] =
          .ok (k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old) := by
  intro w p0 prog
  obtain ⟨k1, hcut, hk1⟩ :=
    k19_resolveAtom_frame r ctaIdx g t numSegs seg
      (Cursor.start
        ⟨.single default, k19Names r ctaIdx t numSegs seg numPidN tiledMSize, k19Fixed, none⟩
        [k19GuardBranch] k19Signals)
      rfl rfl rfl rfl hseg
  have hwalk : (Nested.walkWithUint32GuardAndStore w k19Layout p0 lib).run (p0.frame σ) =
      .ok (p0.frame σ, k19SyncSeq) := by
    have hflat : (Nested.walkWithUint32GuardAndStore w k19Layout p0 lib).run (p0.frame σ) =
        ((p0.effect w lib).run (p0.frame σ) >>= fun f1 =>
          p0.cutAfterWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout f1 >>= fun _ =>
            .ok f1) >>= fun g => .ok (g, p0.rest) := by
      with_unfolding_all rfl
    have heff : (p0.effect w lib).run (p0.frame σ) = .ok (p0.frame σ) := by
      with_unfolding_all rfl
    have hcut' : p0.cutAfterWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout (p0.frame σ) =
        (Cursor.start
          ⟨.single default, k19Names r ctaIdx t numSegs seg numPidN tiledMSize, k19Fixed, none⟩
          [k19GuardBranch] k19Signals).resolveCutWithUint32GuardAndStore
          k19AtomStmt w.agent k19Layout := by
      with_unfolding_all rfl
    rw [hflat, heff]
    dsimp only [bind, Except.bind]
    rw [hcut', hcut]
    rfl
  refine ⟨?_, k1, ?_, hk1⟩
  · show (Prod.fst <$> (Nested.walkWithUint32GuardAndStore w k19Layout p0 lib).run
        (p0.frame σ)).toOption.map (·.memory) = some σ
    rw [hwalk]; rfl
  · show ((Nested.walkWithUint32GuardAndStore w k19Layout p0 lib).run (p0.frame σ) >>= fun fr =>
        (Nested.resume p0 fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout
          fr.1).toOption.getD .finish = _
    rw [hwalk]
    dsimp only [bind, Except.bind]
    have hres : (Nested.resume p0 k19SyncSeq).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore
          w k19Layout (p0.frame σ) =
        (Cursor.start
          ⟨.single default, k19Names r ctaIdx t numSegs seg numPidN tiledMSize, k19Fixed, none⟩
          [k19GuardBranch] k19Signals).resolveCutWithUint32GuardAndStore
          k19AtomStmt w.agent k19Layout := by
      with_unfolding_all rfl
    rw [hres, hcut]; rfl

/-- UNSIGNED (#2596). Frame-generic walk unfolding for any post-`atom_add` cursor `p1` with
`p1.todo = [k19GuardBranch]` and `p1.signals = k19Signals`. -/
theorem k19_walk_postAtom_eq_frame
    (w : Worker) (p1 : Cursor) (hp1Todo : p1.todo = [k19GuardBranch])
    (hp1Sig : p1.signals = k19Signals) (σ : DistState) (lib : Ops.Library) :
    let g0 : Uint32GuardCut.Uint32CastGuard :=
      ⟨.eq, `val, [.atIndex (.integer 0)],
        .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩
    (Nested.walkWithUint32GuardAndStore w k19Layout p1 lib).run (p1.frame σ) =
      ((LocalWord.writeback w p1.pending).run (p1.frame σ) >>= fun f1 =>
        Uint32GuardCut.evalLocalUint32CastCond w f1 g0 >>= fun
          | Bool.true =>
            (fun _ => (f1, [k19StStmt])) <$>
              Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 [k19StStmt]
                f1
          | Bool.false =>
            (fun _ => (f1, [])) <$>
              Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 [] f1) := by
  intro g0
  have hbranch : (Macro.anyNestedList (Cursor.site p1.signals) p1.code ||
      Uint32GuardCut.hasUint32GuardList p1.code) = Bool.true := by
    simp only [Cursor.code, hp1Todo, hp1Sig]; rfl
  have hsiteB : Cursor.site k19Signals (.branch expectedThresholdCond [k19StStmt] []) =
      Bool.false := rfl
  have hsiteSt : Cursor.site k19Signals
      (.invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
         .pos (.integer 1),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]) = Bool.true := rfl
  have hguard : Uint32GuardCut.uint32CastGuard? expectedThresholdCond = some g0 := rfl
  unfold Nested.walkWithUint32GuardAndStore
  rw [if_pos hbranch, hp1Todo, hp1Sig]
  dsimp only [Walk.seq]
  congr 1
  funext f1
  show (Nested.walkSWithUint32Guard w k19Signals
      (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1)
      k19GuardBranch []
      (.leaf (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 []) [])
      lib).run f1 = _
  unfold Nested.walkSWithUint32Guard
  rw [show k19GuardBranch = .branch expectedThresholdCond [k19StStmt] [] from rfl]
  dsimp only
  rw [if_neg (by rw [hsiteB]; decide), hguard]
  dsimp only [Walk.cond]
  congr 1
  funext b
  cases b
  · rfl
  · show (Nested.walkSWithUint32Guard w k19Signals
        (Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1)
        k19StStmt [] _ lib).run f1 = _
    unfold Nested.walkSWithUint32Guard
    rw [show k19StStmt = .invoke `T.st
      [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
       .pos (.integer 1),
       .keyword `scope (.string "gpu"),
       .keyword `sem (.string "release")] from rfl]
    dsimp only
    unfold Nested.plain
    rw [if_pos hsiteSt]
    rfl

/-- UNSIGNED (#2596). Frame-generic thread-private `val[0]` writeback for `old < 2^32`. -/
theorem k19_writeback_of_lt_frame
    (r : Rank) (ctaIdx g t old : Nat) (p1 : Cursor)
    (hpend : p1.pending = some ⟨k19ValAddr r ctaIdx t, BitVec.ofNat 32 old⟩)
    (hold : old < 2 ^ 32) (σ : DistState) :
    (LocalWord.writeback (k19Worker r ctaIdx g t) p1.pending).run (p1.frame σ) =
      .ok (p1.frame (σ.putCell (k19ValAddr r ctaIdx t) (.of .nat old))) := by
  have hMod : (BitVec.ofNat 32 old).toNat = old := by
    rw [BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt hold
  have h0 := k19_writeback_symbolic_frame r ctaIdx g t old p1 hpend σ
  rw [hMod] at h0
  exact h0

/-- UNSIGNED (#2596). Signed RHS evaluation on an integer expression. -/
theorem evalSignedRhs_of_int {f : Expr.Frame} {rhs : Value} {k : Int}
    (h : Expr.eval f rhs = .ok (.integer k)) :
    Uint32GuardCut.evalSignedRhs f rhs = .ok k := by
  unfold Uint32GuardCut.evalSignedRhs
  rw [h]; rfl

/-- UNSIGNED (#2596). Signed RHS error propagation. -/
theorem evalSignedRhs_of_error {f : Expr.Frame} {rhs : Value} {e : String}
    (h : Expr.eval f rhs = .error e) :
    Uint32GuardCut.evalSignedRhs f rhs = .error e := by
  unfold Uint32GuardCut.evalSignedRhs
  rw [h]; rfl

/-- UNSIGNED (#2596). Frame-generic local `uint32 → int32` guard reduction after cell resolution. -/
theorem evalLocalUint32CastCond_of_resolve
    {ctx : Worker} {f : Expr.Frame} {g : Uint32GuardCut.Uint32CastGuard} {reg : Expr.Region}
    {grp t : Nat}
    (hth : ctx.thread = some (grp, t))
    (hres : Uint32GuardCut.resolveUint32Cell f g.buf g.coords = .ok reg)
    (hsp : reg.base.space = .local ctx.cta t) :
    Uint32GuardCut.evalLocalUint32CastCond ctx f g =
      (Uint32GuardCut.readUint32AsInt32 (f.memory.cell reg.base) >>= fun lhsVal =>
        Uint32GuardCut.evalSignedRhs f g.rhs >>= fun rhsVal =>
          .ok (g.op.eval lhsVal rhsVal)) := by
  unfold Uint32GuardCut.evalLocalUint32CastCond
  rw [hth]
  dsimp only
  rw [hres]
  dsimp only [bind, Except.bind]
  rw [if_pos hsp]
  rfl

/-- UNSIGNED (#2596). Frame-generic local `uint32 → int32` guard evaluation when `old < 2^31` and
`g.rhs` evaluates to `.integer k`. -/
theorem evalLocalUint32CastCond_ok
    {ctx : Worker} {f : Expr.Frame} {g : Uint32GuardCut.Uint32CastGuard} {reg : Expr.Region}
    {grp t old : Nat} {k : Int}
    (hth : ctx.thread = some (grp, t))
    (hres : Uint32GuardCut.resolveUint32Cell f g.buf g.coords = .ok reg)
    (hsp : reg.base.space = .local ctx.cta t)
    (hcell : f.memory.cell reg.base = .of .nat old)
    (hold : old < 2 ^ 31)
    (hrhs : Expr.eval f g.rhs = .ok (.integer k)) :
    Uint32GuardCut.evalLocalUint32CastCond ctx f g = .ok (g.op.eval (old : Int) k) := by
  rw [evalLocalUint32CastCond_of_resolve hth hres hsp, hcell, readUint32AsInt32_ok hold]
  dsimp only [bind, Except.bind]
  rw [evalSignedRhs_of_int hrhs]

/-- UNSIGNED (#2596). Frame-generic local `uint32 → int32` guard error propagation on RHS failure. -/
theorem evalLocalUint32CastCond_rhs_err
    {ctx : Worker} {f : Expr.Frame} {g : Uint32GuardCut.Uint32CastGuard} {reg : Expr.Region}
    {grp t old : Nat} {e : String}
    (hth : ctx.thread = some (grp, t))
    (hres : Uint32GuardCut.resolveUint32Cell f g.buf g.coords = .ok reg)
    (hsp : reg.base.space = .local ctx.cta t)
    (hcell : f.memory.cell reg.base = .of .nat old)
    (hold : old < 2 ^ 31)
    (hrhs : Expr.eval f g.rhs = .error e) :
    Uint32GuardCut.evalLocalUint32CastCond ctx f g = .error e := by
  rw [evalLocalUint32CastCond_of_resolve hth hres hsp, hcell, readUint32AsInt32_ok hold]
  dsimp only [bind, Except.bind]
  rw [evalSignedRhs_of_error hrhs]

private theorem k19Names_lookup_numPidN (r : Rank) (ctaIdx t numSegs seg numPidN tiledMSize : Nat) :
    (k19Names r ctaIdx t numSegs seg numPidN tiledMSize).lookup `num_pid_n =
      some (.integer numPidN) := rfl

private theorem k19Names_lookup_tiledMSize (r : Rank) (ctaIdx t numSegs seg numPidN tiledMSize : Nat) :
    (k19Names r ctaIdx t numSegs seg numPidN tiledMSize).lookup `tiled_m_size =
      some (.integer tiledMSize) := rfl

/-- UNSIGNED (#2596). Frame-generic evaluation of the verbatim K19 last-arriver guard
`T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1` on any frame binding `val`, `num_pid_n`,
and `tiled_m_size`. -/
theorem k19_evalLocalCond_ok_frame
    (r : Rank) (ctaIdx g t numPidN tiledMSize old : Nat) (f : Expr.Frame)
    (hval : f.names.lookup `val =
      some (.region ⟨k19ValAddr r ctaIdx t, Expr.denseAxes [1], .nat, Bool.false⟩))
    (hn : f.names.lookup `num_pid_n = some (.integer numPidN))
    (ht : f.names.lookup `tiled_m_size = some (.integer tiledMSize))
    (hcell : f.memory.cell (k19ValAddr r ctaIdx t) = .of .nat old)
    (hK1 : 1 ≤ numPidN * tiledMSize) (hK2 : numPidN * tiledMSize < 2 ^ 31)
    (hold : old < 2 ^ 31) :
    Uint32GuardCut.evalLocalUint32CastCond (k19Worker r ctaIdx g t) f
      ⟨.eq, `val, [.atIndex (.integer 0)],
        .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ =
      .ok (decide (old = numPidN * tiledMSize - 1)) := by
  have hres := k19_resolveValCell_frame r ctaIdx t f hval
  have hrhs := eval_mul_sub_one_ok (f := f) hn ht hK1 hK2
  rw [evalLocalUint32CastCond_ok (ctx := k19Worker r ctaIdx g t)
    (reg := ⟨k19ValAddr r ctaIdx t, [], .nat, Bool.false⟩)
    rfl hres rfl hcell hold hrhs]
  dsimp only [Uint32GuardCut.CmpOp.eval]
  congr 1
  have hprod : ((numPidN * tiledMSize : Nat) : Int) = (numPidN : Int) * tiledMSize :=
    Nat.cast_mul numPidN tiledMSize
  exact decide_eq_decide.mpr (by omega)

private theorem k19_evalLocalCond_upper_half
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat)
    (hlo : 2 ^ 31 ≤ old) (σ : DistState) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old
    let σ1 := σ.putCell (k19ValAddr r ctaIdx t) (.of .nat old)
    Uint32GuardCut.evalLocalUint32CastCond w (p1.frame σ1)
      ⟨.eq, `val, [.atIndex (.integer 0)],
        .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ =
      .error "uint32 value outside signed int32 range" := by
  intro w p1 σ1
  have hres := k19_resolveValCell_frame r ctaIdx t (p1.frame σ1) rfl
  have hcell : (p1.frame σ1).memory.cell (k19ValAddr r ctaIdx t) = .of .nat old := by
    simp [Cursor.frame, σ1]
  rw [evalLocalUint32CastCond_of_resolve (ctx := w) rfl hres rfl,
    hcell, readUint32AsInt32_err hlo]
  rfl

private theorem k19_evalLocalCond_overflow
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat)
    (hov : 2 ^ 31 ≤ numPidN * tiledMSize) (hold : old < 2 ^ 31) (σ : DistState) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old
    let σ1 := σ.putCell (k19ValAddr r ctaIdx t) (.of .nat old)
    Uint32GuardCut.evalLocalUint32CastCond w (p1.frame σ1)
      ⟨.eq, `val, [.atIndex (.integer 0)],
        .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ =
      .error "signed int32 overflow" := by
  intro w p1 σ1
  have hres := k19_resolveValCell_frame r ctaIdx t (p1.frame σ1) rfl
  have hcell : (p1.frame σ1).memory.cell (k19ValAddr r ctaIdx t) = .of .nat old := by
    simp [Cursor.frame, σ1]
  have hrhs := eval_mul_sub_one_overflow (f := p1.frame σ1)
    (k19Names_lookup_numPidN r ctaIdx t numSegs seg numPidN tiledMSize)
    (k19Names_lookup_tiledMSize r ctaIdx t numSegs seg numPidN tiledMSize) hov
  exact evalLocalUint32CastCond_rhs_err (ctx := w)
    (reg := ⟨k19ValAddr r ctaIdx t, [], .nat, Bool.false⟩)
    rfl hres rfl hcell hold hrhs

private theorem k19_walk_postAtom_symbolic
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat)
    (hseg : seg < numSegs) (hK1 : 1 ≤ numPidN * tiledMSize) (hK2 : numPidN * tiledMSize < 2 ^ 31)
    (hold : old < 2 ^ 31) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt (k19Worker r ctaIdx g t).mode
      (k19Worker r ctaIdx g t).support (k19Worker r ctaIdx g t).rounding) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old
    let σ1 := σ.putCell (k19ValAddr r ctaIdx t) (.of .nat old)
    (Nested.walkWithUint32GuardAndStore w k19Layout p1 lib).run (p1.frame σ) =
      .ok (p1.frame σ1, if old = numPidN * tiledMSize - 1 then [k19StStmt] else []) := by
  intro w p1 σ1
  have hwb := k19_writeback_of_lt_frame r ctaIdx g t old p1 rfl
    (Nat.lt_trans hold (Nat.pow_lt_pow_right (by decide) (by decide))) σ
  have hcond := k19_evalLocalCond_ok_frame r ctaIdx g t numPidN tiledMSize old (p1.frame σ1)
    rfl rfl rfl (by simp [Cursor.frame, σ1]) hK1 hK2 hold
  have hst := k19_resolveSt_frame r ctaIdx g t numSegs seg
    (k19DoneCursor r ctaIdx t numSegs seg numPidN tiledMSize) rfl rfl rfl rfl hseg
  have hchkSt : Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 [k19StStmt]
      (p1.frame σ1) = .ok () := by
    unfold Nested.checkWith
    have hcut : (Nested.resume p1 [k19StStmt]).cutAfterWith
          Cursor.resolveCutWithUint32GuardAndStore w k19Layout (p1.frame σ1) =
        (k19DoneCursor r ctaIdx t numSegs seg numPidN tiledMSize).resolveCutWithUint32GuardAndStore
          k19StStmt w.agent k19Layout := by
      with_unfolding_all rfl
    rw [hcut, hst]; rfl
  have hchkNil : Nested.checkWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout p1 []
      (p1.frame σ1) = .ok () := by
    with_unfolding_all rfl
  rw [k19_walk_postAtom_eq_frame w p1 rfl rfl σ lib, hwb]
  dsimp only [bind, Except.bind]
  rw [hcond]
  dsimp only [bind, Except.bind]
  by_cases heq : old = numPidN * tiledMSize - 1
  · rw [if_pos heq, decide_eq_true heq]; dsimp only; rw [hchkSt]; rfl
  · rw [if_neg heq, decide_eq_false heq]; dsimp only; rw [hchkNil]; rfl

/-- UNSIGNED (#2596). Symbolic Step 2 of verbatim `k19SyncSeq` through
`Nested.programWithUint32GuardAndStore` (with `scatter_signal_buf` at declared `.nat`):
for arbitrary `r`, `ctaIdx`, `g`, `t`, `seg < numSegs`, `1 ≤ numPidN * tiledMSize < 2^31`,
`old < 2^31`, `σ`, and `lib`:
- The segment writes back `val[0] := .of .nat old` into `k19ValAddr r ctaIdx t`.
- If `old = numPidN * tiledMSize - 1` (last arriver), `next` emits
  `.access .store (scatterAddr r seg) (.atomic .gpu .release)` with `.store (.of .nat 1)`, and
  the continuation finishes (`next = .finish` on every state `τ`).
- If `old ≠ numPidN * tiledMSize - 1` (non-last arriver), `next` is `.finish` (no `T.st` emitted). -/
theorem k19_sync_guard_symbolic (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat)
    (hseg : seg < numSegs) (hK1 : 1 ≤ numPidN * tiledMSize) (hK2 : numPidN * tiledMSize < 2 ^ 31)
    (hold : old < 2 ^ 31) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt (k19Worker r ctaIdx g t).mode
      (k19Worker r ctaIdx g t).support (k19Worker r ctaIdx g t).rounding) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old
    let prog := Nested.programWithUint32GuardAndStore w k19Layout lib
    let σ1 := σ.putCell (k19ValAddr r ctaIdx t) (.of .nat old)
    (prog.segment (.ok p1)).run σ = some σ1 ∧
    (old = numPidN * tiledMSize - 1 →
      prog.next (.ok p1) σ =
        .emitGroup
          ⟨w.agent,
            .access .store (scatterAddr r seg) (.atomic .gpu .release),
            .store (.of .nat 1)⟩
          []
          (fun _ => .ok (k19DoneCursor r ctaIdx t numSegs seg numPidN tiledMSize)) ∧
      ∀ τ, prog.next (.ok (k19DoneCursor r ctaIdx t numSegs seg numPidN tiledMSize)) τ =
        .finish) ∧
    (old ≠ numPidN * tiledMSize - 1 →
      prog.next (.ok p1) σ = .finish) := by
  intro w p1 prog σ1
  have hwalk := k19_walk_postAtom_symbolic r ctaIdx g t numSegs seg numPidN tiledMSize old
    hseg hK1 hK2 hold σ lib
  have hst := k19_resolveSt_frame r ctaIdx g t numSegs seg
    (k19DoneCursor r ctaIdx t numSegs seg numPidN tiledMSize) rfl rfl rfl rfl hseg
  refine ⟨?_, ?_, ?_⟩
  · show (Prod.fst <$> (Nested.walkWithUint32GuardAndStore w k19Layout p1 lib).run
        (p1.frame σ)).toOption.map (·.memory) = some σ1
    rw [hwalk]; rfl
  · intro heq
    refine ⟨?_, ?_⟩
    · show ((Nested.walkWithUint32GuardAndStore w k19Layout p1 lib).run (p1.frame σ) >>= fun fr =>
          (Nested.resume p1 fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout
            fr.1).toOption.getD .finish = _
      rw [hwalk, if_pos heq]
      dsimp only [bind, Except.bind]
      have hcut : (Nested.resume p1 [k19StStmt]).cutAfterWith
            Cursor.resolveCutWithUint32GuardAndStore w k19Layout (p1.frame σ1) =
          (k19DoneCursor r ctaIdx t numSegs seg numPidN tiledMSize).resolveCutWithUint32GuardAndStore
            k19StStmt w.agent k19Layout := by
        with_unfolding_all rfl
      rw [hcut, hst]; rfl
    · intro τ
      with_unfolding_all rfl
  · intro hne
    show ((Nested.walkWithUint32GuardAndStore w k19Layout p1 lib).run (p1.frame σ) >>= fun fr =>
        (Nested.resume p1 fr.2).cutAfterWith Cursor.resolveCutWithUint32GuardAndStore w k19Layout
          fr.1).toOption.getD .finish = .finish
    rw [hwalk, if_neg hne]
    with_unfolding_all rfl

/-- UNSIGNED (#2596). Exact `iff` characterization of the verbatim K19 last-arriver guard:
`Nested.programWithUint32GuardAndStore` emits `.access .store (scatterAddr r seg) (.atomic .gpu .release)`
with `.store (.of .nat 1)` if and only if `old = numPidN * tiledMSize - 1`, and finishes with no
`T.st` otherwise. -/
theorem k19_sync_guard_iff_last_arriver
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat)
    (hseg : seg < numSegs) (hK1 : 1 ≤ numPidN * tiledMSize) (hK2 : numPidN * tiledMSize < 2 ^ 31)
    (hold : old < 2 ^ 31) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt (k19Worker r ctaIdx g t).mode
      (k19Worker r ctaIdx g t).support (k19Worker r ctaIdx g t).rounding) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old
    let prog := Nested.programWithUint32GuardAndStore w k19Layout lib
    ((∃ k, prog.next (.ok p1) σ =
        .emitGroup
          ⟨w.agent,
            .access .store (scatterAddr r seg) (.atomic .gpu .release),
            .store (.of .nat 1)⟩ [] k) ↔
      old = numPidN * tiledMSize - 1) ∧
    (prog.next (.ok p1) σ = .finish ↔ old ≠ numPidN * tiledMSize - 1) := by
  intro w p1 prog
  have h := k19_sync_guard_symbolic r ctaIdx g t numSegs seg numPidN tiledMSize old
    hseg hK1 hK2 hold σ lib
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · rintro ⟨k, hk⟩
    by_contra hne
    rw [h.2.2 hne] at hk
    cases hk
  · intro heq
    exact ⟨_, (h.2.1 heq).1⟩
  · intro hfin heq
    rw [(h.2.1 heq).1] at hfin
    cases hfin
  · exact h.2.2

/-! ## Section 3: Event-for-Event Agreement with `Proofs.lean`'s S4 Arrival/Release Model -/

/-- UNSIGNED (#2596). On every non-wrapping `uint32` count (`n + 1 < 2^32`), the generated
`CursorEvent.addWord 1` agrees identically with `Proofs.addOneCell`. -/
theorem addWord_one_eq_addOneCell {n : Nat} (hn : n + 1 < 2 ^ 32) :
    CursorEvent.addWord (BitVec.ofInt 32 1) (.of .nat n) = Proofs.addOneCell (.of .nat n) := by
  have hlt : n < 2 ^ 32 := by omega
  have hread : (MemCell.of .nat n).readAs .nat = some n := rfl
  unfold CursorEvent.addWord Proofs.addOneCell
  rw [hread]
  dsimp only
  rw [if_pos hlt]
  congr 1
  change (BitVec.ofNat 32 n + BitVec.ofNat 32 1).toNat = n + 1
  rw [BitVec.toNat_add, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt (by omega : 1 < 2 ^ 32), Nat.mod_eq_of_lt hn]

/-- UNSIGNED (#2596). Event-for-event agreement between the generated S4 events of verbatim
`References.program` (`k19SyncSeq` under `Nested.programWithUint32GuardAndStore`, with both
`counter_signal_buf` and `scatter_signal_buf` at `.nat`) and
`bench/tilelang/k19_gemm_rs/Proofs.lean`'s producer sync model (`Proofs.prodAddEmit`,
`Proofs.prodSignalEmit`, `Proofs.addOneCell`, `Proofs.oldNatOf`).

Note on abstraction boundary: `Nested.programWithUint32GuardAndStore` executes on thread agent
`.thread (prodCta r ctaIdx) g t` with upstream `sem="release"` on `T.atom_add` (matching
`Proofs.releaseOnlyLaunch`'s release-only `prodAddEmit`), whereas `Proofs.k19Launch` lifts each
producer to CTA agent `.cta (prodCta r ctaIdx)` and upgrades `T.atom_add` to `.acqRel`. -/
theorem k19_generated_events_match_proofs_model
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat)
    (hseg : seg < numSegs) (hK1 : 1 ≤ numPidN * tiledMSize) (hK2 : numPidN * tiledMSize < 2 ^ 31)
    (hold : old < 2 ^ 31) (σ : DistState)
    (lib : Ops.Library := Ops.libraryAt (k19Worker r ctaIdx g t).mode
      (k19Worker r ctaIdx g t).support (k19Worker r ctaIdx g t).rounding) :
    let w := k19Worker r ctaIdx g t
    let prog := Nested.programWithUint32GuardAndStore w k19Layout lib
    let p0 := k19SyncCursor r ctaIdx t numSegs seg numPidN tiledMSize
    ∃ m1 k1 p1,
      prog.next (.ok p0) σ = .emitGroup m1 [] k1 ∧
      m1.actor.cta? = some (prodCta r ctaIdx) ∧
      m1.event = (prodAddEmit r seg ctaIdx .release).event ∧
      (∀ n : Nat, n + 1 < 2 ^ 32 →
        m1.data = .update (CursorEvent.addWord (BitVec.ofInt 32 1)) ∧
        CursorEvent.addWord (BitVec.ofInt 32 1) (.of .nat n) = addOneCell (.of .nat n)) ∧
      k1 [some (.of .nat old)] = .ok p1 ∧
      (oldNatOf [some (.of .nat old)] = numPidN * tiledMSize - 1 →
        ∃ m2 k2,
          prog.next (.ok p1) σ = .emitGroup m2 [] k2 ∧
          m2.actor.cta? = some (prodCta r ctaIdx) ∧
          m2.event = (prodSignalEmit r seg ctaIdx (.atomic .gpu .release)).event ∧
          m2.data = (prodSignalEmit r seg ctaIdx (.atomic .gpu .release)).data) ∧
      (oldNatOf [some (.of .nat old)] ≠ numPidN * tiledMSize - 1 →
        prog.next (.ok p1) σ = .finish) := by
  intro w prog p0
  obtain ⟨-, k1, hstep1, hk1⟩ :=
    k19_sync_step1_symbolic r ctaIdx g t numSegs seg numPidN tiledMSize hseg σ lib
  have hstep2 :=
    k19_sync_guard_symbolic r ctaIdx g t numSegs seg numPidN tiledMSize old
      hseg hK1 hK2 hold σ lib
  have holdNat : oldNatOf [some (.of .nat old)] = old := rfl
  refine ⟨_, k1, k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old,
    hstep1, rfl, rfl, fun n hn => ⟨rfl, addWord_one_eq_addOneCell hn⟩,
    hk1 old (by omega), ?_, ?_⟩
  · intro heq
    rw [holdNat] at heq
    exact ⟨_, _, (hstep2.2.1 heq).1, rfl, rfl, rfl⟩
  · intro hne
    rw [holdNat] at hne
    exact hstep2.2.2 hne

/-- UNSIGNED (#2596). Direct transfer of `Proofs.upstream_release_only_atom_add_no_sync` to the
exact Step-1 S4 `Event` emitted by `Nested.programWithUint32GuardAndStore` on verbatim
`References.program`: for the `Proofs.prodAgent` CTA agents `prodAgent r 0` and `prodAgent r 1`
(`prodAgent r ctaIdx`, not arbitrary thread agents), there is no `SyncEdge` between their
release-only `T.atom_add` counter updates. -/
theorem k19_generated_step1_no_sync_across_ctas
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize : Nat)
    (hseg : seg < numSegs) (σ : DistState) (p : Addr) :
    let w := k19Worker r ctaIdx g t
    let prog := Nested.programWithUint32GuardAndStore w k19Layout
    let p0 := k19SyncCursor r ctaIdx t numSegs seg numPidN tiledMSize
    ∃ m1 k1,
      prog.next (.ok p0) σ = .emitGroup m1 [] k1 ∧
      ¬ SyncEdge .global p (prodAgent r 0, m1.event) (prodAgent r 1, m1.event) := by
  intro w prog p0
  obtain ⟨-, k1, hstep1, -⟩ :=
    k19_sync_step1_symbolic r ctaIdx g t numSegs seg numPidN tiledMSize hseg σ
  exact ⟨_, k1, hstep1, (upstream_release_only_atom_add_no_sync r seg p).2⟩

/-! ## Section 4: Concrete Sync-Tail `Nested.threadLaunchAtWithUint32GuardAndStore` Witnesses & `FootprintSound` -/

/-- UNSIGNED (#2596). Helper to advance a single-event `AgentProgram` step at state `σ` and
supply `res`. -/
noncomputable def stepProgAt (prog : AgentProgram (Except String Cursor))
    (pc : Except String Cursor) (σ : DistState) (res : List (Option MemCell)) :
    Option (Event × AccessValue × Except String Cursor) :=
  match prog.next pc σ with
  | .finish => none
  | .emitGroup m [] k => some (m.event, m.data, k res)
  | .emitGroup _ (_ :: _) _ => none

/-- UNSIGNED (#2596). Helper to run the 2-step `T.atom_add` → conditional `T.st` sequence on `prog`
at initial state `σ0` with `atom_add` returning `oldVal`, returning
`(e1, valAfterWriteback, secondEvent?, doneAfter)`. -/
noncomputable def runTwoStepAt (prog : AgentProgram (Except String Cursor))
    (pc0 : Except String Cursor) (σ0 : DistState) (cellAddr : Addr) (oldVal : Nat) :
    Option (Event × MemCell × Option (Event × AccessValue) × Bool) :=
  match stepProgAt prog pc0 σ0 [some (.of .nat oldVal)] with
  | none => none
  | some (e1, _, pc1) =>
    match (prog.segment pc1).run σ0 with
    | none => none
    | some τ1 =>
      match prog.next pc1 σ0 with
      | .finish => some (e1, τ1.cell cellAddr, none, Bool.true)
      | .emitGroup m [] k =>
        let pc2 := k []
        let doneAfter := match prog.next pc2 τ1 with | .finish => Bool.true | _ => Bool.false
        some (e1, τ1.cell cellAddr, some (m.event, m.data), doneAfter)
      | .emitGroup _ (_ :: _) _ => none

/-- UNSIGNED (#2596). Specialization of `runTwoStepAt` to the default single-rank state. -/
private noncomputable def runTwoStep (prog : AgentProgram (Except String Cursor))
    (pc0 : Except String Cursor) (cellAddr : Addr) (oldVal : Nat) :
    Option (Event × MemCell × Option (Event × AccessValue) × Bool) :=
  runTwoStepAt prog pc0 (DistState.single default) cellAddr oldVal

/-- UNSIGNED (#2596). Hand-built concrete `ScaleArgs` for rank `0`, CTA `0`, thread `0`, matching
`K = 2 * 2` (`concrete_k19_non_vacuity_witness` in `Proofs.lean`), with hand-built `tensors`
binding `counter_signal_buf`, `scatter_signal_buf`, and `val` all at their declared `T.uint32`
(`.nat`) dtype. -/
def k19ConcreteArgs : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := prodCta 0 0
  grid := [1]
  binders := [`bid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  tensors :=
    [(`counter_signal_buf, .region ⟨counterAddr 0 0, Expr.denseAxes [4], .nat, Bool.false⟩),
     (`scatter_signal_buf, .region ⟨scatterAddr 0 0, Expr.denseAxes [4], .nat, Bool.false⟩),
     (`val, .region ⟨k19ValAddr 0 0 0, Expr.denseAxes [1], .nat, Bool.false⟩)]
  signalRegion := k19Layout
  support := Ops.supportConservative

/-- UNSIGNED (#2596). Sync-tail launch body prepending the 3-statement synthetic prefix
(`segment = 0; num_pid_n = 2; tiled_m_size = 2`) directly onto verbatim `k19SyncSeq` extracted
from `References.program`. -/
def k19LaunchBody : List Statement :=
  [.assign (.variable `segment) (.integer 0),
   .assign (.variable `num_pid_n) (.integer 2),
   .assign (.variable `tiled_m_size) (.integer 2)] ++ k19SyncSeq

/-- UNSIGNED (#2596). Single-thread map for the concrete sync-tail
`Nested.threadLaunchAtWithUint32GuardAndStore` witnesses. -/
def k19ConcreteThreads : Agent → Option ScaleArgs
  | a => if a = k19ConcreteArgs.threadAgent then some k19ConcreteArgs else none

/-- UNSIGNED (#2596). Trivial fill plan for `Nested.threadLaunchAtWithUint32GuardAndStore`. -/
def k19ConcretePlan : Ops.FillPlan := fun _ => (0, 1, 1)

/-- UNSIGNED (#2596). Concrete sync-tail launch witness (last arriver, `old = 3 = 2 * 2 - 1`)
driving `k19LaunchBody` (3-statement synthetic prefix `segment = 0; num_pid_n = 2; tiled_m_size = 2`
plus verbatim `k19SyncSeq`) with hand-built `k19ConcreteArgs.tensors` (`.nat` signal buffers)
through `Nested.threadLaunchAtWithUint32GuardAndStore`: emits exact
`(prodAddEmit 0 0 0 .release).event`, writes back `val[0] = .of .nat 3`, emits exact
`((prodSignalEmit 0 0 0 (.atomic .gpu .release)).event, (prodSignalEmit 0 0 0 (.atomic .gpu .release)).data)`,
and terminates. -/
theorem k19_threadLaunchAt_last_arriver_witness (env : Dist.Launch Unit) :
    let L := Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env (.single default)
      k19ConcreteThreads k19LaunchBody k19Signals
    ((L.start k19ConcreteArgs.threadAgent).bind fun pc0 =>
      runTwoStep (L.program k19ConcreteArgs.threadAgent) pc0 (k19ValAddr 0 0 0) 3) =
      some ((prodAddEmit 0 0 0 .release).event,
        .of .nat 3,
        some ((prodSignalEmit 0 0 0 (.atomic .gpu .release)).event,
          (prodSignalEmit 0 0 0 (.atomic .gpu .release)).data),
        Bool.true) := by
  rfl'

/-- UNSIGNED (#2596). Concrete sync-tail launch witness (non-last arriver, `old = 2 ≠ 3`)
driving `k19LaunchBody` (3-statement synthetic prefix `segment = 0; num_pid_n = 2; tiled_m_size = 2`
plus verbatim `k19SyncSeq`) with hand-built `k19ConcreteArgs.tensors` (`.nat` signal buffers)
through `Nested.threadLaunchAtWithUint32GuardAndStore`: emits exact
`(prodAddEmit 0 0 0 .release).event`, writes back `val[0] = .of .nat 2`, and finishes with no
`T.st` emitted. -/
theorem k19_threadLaunchAt_non_last_arriver_witness (env : Dist.Launch Unit) :
    let L := Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env (.single default)
      k19ConcreteThreads k19LaunchBody k19Signals
    ((L.start k19ConcreteArgs.threadAgent).bind fun pc0 =>
      runTwoStep (L.program k19ConcreteArgs.threadAgent) pc0 (k19ValAddr 0 0 0) 2) =
      some ((prodAddEmit 0 0 0 .release).event,
        .of .nat 2,
        none,
        Bool.true) := by
  rfl'

private theorem k19Names_scoped (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize : Nat) :
    Expr.Scoped (k19Worker r ctaIdx g t).agent
      (k19Names r ctaIdx t numSegs seg numPidN tiledMSize) := by
  intro n reg hmem
  simp only [k19Names, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
    Expr.Scalar.region.injEq] at hmem
  rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, Worker.agent, k19Worker, counterAddr]
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, Worker.agent, k19Worker, scatterAddr]
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, Worker.agent, k19Worker, k19ValAddr]
  · cases h
  · cases h
  · cases h

/-- UNSIGNED (#2596). Closed `FootprintSound` (zero open `Expr.Scoped` premise) for both Step 1
(`k19SyncCursor`) and Step 2 (`k19PostAtomCursor`) of `Nested.programWithUint32GuardAndStore` on
verbatim `k19SyncSeq`. -/
theorem k19_program_footprintSound
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat) :
    let w := k19Worker r ctaIdx g t
    ((Nested.programWithUint32GuardAndStore w k19Layout).segment
      (.ok (k19SyncCursor r ctaIdx t numSegs seg numPidN tiledMSize))).FootprintSound ∧
    ((Nested.programWithUint32GuardAndStore w k19Layout).segment
      (.ok (k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old))).FootprintSound := by
  refine ⟨?_, ?_⟩
  · refine Nested.programWithUint32GuardAndStore_sound (thread_allocsScoped _ _ _) k19Layout _ ?_
    intro p hp; cases hp
    exact k19Names_scoped r ctaIdx g t numSegs seg numPidN tiledMSize
  · refine Nested.programWithUint32GuardAndStore_sound (thread_allocsScoped _ _ _) k19Layout _ ?_
    intro p hp; cases hp
    exact k19Names_scoped r ctaIdx g t numSegs seg numPidN tiledMSize

/-- UNSIGNED (#2596). Concrete closed `FootprintSound` (zero open `Expr.Scoped` premise) at the
start cursor produced by `Nested.threadLaunchAtWithUint32GuardAndStore` on `k19LaunchBody`
(3-statement synthetic prefix `segment = 0; num_pid_n = 2; tiled_m_size = 2` plus verbatim
`k19SyncSeq`, with hand-built `k19ConcreteArgs.tensors`). -/
theorem k19_threadLaunchAt_footprintSound (env : Dist.Launch Unit) :
    let L := Nested.threadLaunchAtWithUint32GuardAndStore k19ConcretePlan env (.single default)
      k19ConcreteThreads k19LaunchBody k19Signals
    ∃ pc0, L.start k19ConcreteArgs.threadAgent = some pc0 ∧
      ((L.program k19ConcreteArgs.threadAgent).segment pc0).FootprintSound := by
  intro L
  have hstart : L.start k19ConcreteArgs.threadAgent =
      some (Nested.generatedStart k19ConcreteArgs (.single default) k19LaunchBody k19Signals none) := by
    rfl'
  refine ⟨_, hstart, ?_⟩
  refine Nested.threadLaunchAtWithUint32GuardAndStore_footprints k19ConcreteArgs.threadAgent _ ?_
  intro a p hth hp
  have ha : a = k19ConcreteArgs := by
    simp only [k19ConcreteThreads, ↓reduceIte, Option.some.injEq] at hth
    exact hth.symm
  subst ha
  have hregs : (Nested.generatedStart k19ConcreteArgs (.single default) k19LaunchBody k19Signals
      none).map (fun c => c.names.filterMap fun | (_, .region reg) => some reg | _ => none) =
      .ok [⟨counterAddr 0 0, Expr.denseAxes [4], .nat, Bool.false⟩,
           ⟨scatterAddr 0 0, Expr.denseAxes [4], .nat, Bool.false⟩,
           ⟨k19ValAddr 0 0 0, Expr.denseAxes [1], .nat, Bool.false⟩] := by
    rfl'
  rw [hp] at hregs
  have hlist : (p.names.filterMap fun | (_, .region reg) => some reg | _ => none) =
      [⟨counterAddr 0 0, Expr.denseAxes [4], .nat, Bool.false⟩,
       ⟨scatterAddr 0 0, Expr.denseAxes [4], .nat, Bool.false⟩,
       ⟨k19ValAddr 0 0 0, Expr.denseAxes [1], .nat, Bool.false⟩] :=
    Except.ok.inj hregs
  intro n reg hmem
  have hrmem : reg ∈ p.names.filterMap fun | (_, .region r) => some r | _ => none :=
    List.mem_filterMap.mpr ⟨(n, .region reg), hmem, rfl⟩
  rw [hlist] at hrmem
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hrmem
  rcases hrmem with rfl | rfl | rfl
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, ScaleArgs.threadAgent, k19ConcreteArgs, counterAddr]
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, ScaleArgs.threadAgent, k19ConcreteArgs, scatterAddr]
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, ScaleArgs.threadAgent, k19ConcreteArgs, k19ValAddr]
    rfl

/-! ## Section 5: Fail-Closed Negative Controls on Verbatim K19 Sync Tail -/

/-- UNSIGNED (#2596). Negative control 1 (parametric + concrete `old = 2^31`): upper-half `uint32`
value `2^31 ≤ old < 2^32` returned by `T.atom_add` into verbatim `k19GuardBranch` fails closed with
`"uint32 value outside signed int32 range"` (and blocks the segment in
`Nested.programWithUint32GuardAndStore`). -/
theorem neg_k19_upper_half_uint32
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat)
    (hlo : 2 ^ 31 ≤ old) (hhi : old < 2 ^ 32) (σ : DistState) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old
    (Nested.walkWithUint32GuardAndStore w k19Layout p1).run (p1.frame σ) =
      .error "uint32 value outside signed int32 range" ∧
    ((Nested.programWithUint32GuardAndStore w k19Layout).segment (.ok p1)).run σ = none := by
  intro w p1
  have hwb := k19_writeback_of_lt_frame r ctaIdx g t old p1 rfl hhi σ
  have hcond := k19_evalLocalCond_upper_half r ctaIdx g t numSegs seg numPidN tiledMSize old hlo σ
  have hwalk : (Nested.walkWithUint32GuardAndStore w k19Layout p1).run (p1.frame σ) =
      .error "uint32 value outside signed int32 range" := by
    rw [k19_walk_postAtom_eq_frame w p1 rfl rfl σ _, hwb]
    dsimp only [bind, Except.bind]
    rw [hcond]
  refine ⟨hwalk, ?_⟩
  show (Prod.fst <$> (Nested.walkWithUint32GuardAndStore w k19Layout p1).run
      (p1.frame σ)).toOption.map (·.memory) = none
  rw [hwalk]; rfl

/-- UNSIGNED (#2596). Concrete instantiation of negative control 1 at exact boundary
`old = 2^31` (`2147483648`). -/
theorem neg_k19_upper_half_uint32_concrete :
    let w := k19Worker 0 0 0 0
    let p1 := k19PostAtomCursor 0 0 0 4 0 2 2 2147483648
    (Nested.walkWithUint32GuardAndStore w k19Layout p1).run (p1.frame (.single default)) =
      .error "uint32 value outside signed int32 range" :=
  (neg_k19_upper_half_uint32 0 0 0 0 4 0 2 2 2147483648 (by omega) (by omega) (.single default)).1

/-- UNSIGNED (#2596). Negative control 2 (parametric + concrete): overflowing
`num_pid_n * tiled_m_size` (`2^31 ≤ numPidN * tiledMSize`) on verbatim `k19GuardBranch` fails
closed with `"signed int32 overflow"` (and blocks the segment in
`Nested.programWithUint32GuardAndStore`). -/
theorem neg_k19_rhs_int32_overflow
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat)
    (hov : 2 ^ 31 ≤ numPidN * tiledMSize) (hold : old < 2 ^ 31) (σ : DistState) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old
    (Nested.walkWithUint32GuardAndStore w k19Layout p1).run (p1.frame σ) =
      .error "signed int32 overflow" ∧
    ((Nested.programWithUint32GuardAndStore w k19Layout).segment (.ok p1)).run σ = none := by
  intro w p1
  have hwb := k19_writeback_of_lt_frame r ctaIdx g t old p1 rfl
    (Nat.lt_trans hold (Nat.pow_lt_pow_right (by decide) (by decide))) σ
  have hcond := k19_evalLocalCond_overflow r ctaIdx g t numSegs seg numPidN tiledMSize old hov hold σ
  have hwalk : (Nested.walkWithUint32GuardAndStore w k19Layout p1).run (p1.frame σ) =
      .error "signed int32 overflow" := by
    rw [k19_walk_postAtom_eq_frame w p1 rfl rfl σ _, hwb]
    dsimp only [bind, Except.bind]
    rw [hcond]
  refine ⟨hwalk, ?_⟩
  show (Prod.fst <$> (Nested.walkWithUint32GuardAndStore w k19Layout p1).run
      (p1.frame σ)).toOption.map (·.memory) = none
  rw [hwalk]; rfl

/-- UNSIGNED (#2596). Concrete instantiation of negative control 2 (`num_pid_n = 2`,
`tiled_m_size = 2147483647`). -/
theorem neg_k19_rhs_int32_overflow_concrete :
    let w := k19Worker 0 0 0 0
    let p1 := k19PostAtomCursor 0 0 0 4 0 2 2147483647 3
    (Nested.walkWithUint32GuardAndStore w k19Layout p1).run (p1.frame (.single default)) =
      .error "signed int32 overflow" :=
  (neg_k19_rhs_int32_overflow 0 0 0 0 4 0 2 2147483647 3 (by omega) (by omega) (.single default)).1

/-- UNSIGNED (#2596). Negative control 3: frozen `Nested.walk` and `Nested.program` (without
`Uint32GuardCut`) refuse the verbatim K19 guard `k19GuardBranch` fail-closed with
`"unsupported scalar expression"`, blocking the segment (`none`). -/
theorem neg_k19_frozen_nested_refuses_verbatim_guard
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize old : Nat) (σ : DistState) :
    let w := k19Worker r ctaIdx g t
    let p1 := k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize old
    (Nested.walk w k19Layout p1).run (p1.frame σ) =
      .error "unsupported scalar expression" ∧
    ((Nested.program w k19Layout).segment (.ok p1)).run σ = none := by
  intro w p1
  have hwb := k19_writeback_symbolic_frame r ctaIdx g t old p1 rfl σ
  have heval : ∀ f : Expr.Frame,
      Expr.eval f expectedThresholdCond = .error "unsupported scalar expression" := by
    intro f
    with_unfolding_all rfl
  have hwalkDef : (Nested.walk w k19Layout p1).run (p1.frame σ) =
      ((LocalWord.writeback w p1.pending).run (p1.frame σ) >>= fun f1 =>
        Expr.eval f1 expectedThresholdCond >>= fun
          | .boolean Bool.true =>
            (fun _ => (f1, [k19StStmt])) <$> Nested.check w k19Layout p1 [k19StStmt] f1
          | .boolean Bool.false =>
            (fun _ => (f1, [])) <$> Nested.check w k19Layout p1 [] f1
          | _ => .error "expected a boolean condition") := by
    have hbranch : Macro.anyNestedList (Cursor.site p1.signals) p1.code = Bool.true := rfl
    have hsiteB : Cursor.site p1.signals (.branch expectedThresholdCond [k19StStmt] []) =
        Bool.false := rfl
    have hnestedYes : (Macro.anyNestedList (Cursor.site p1.signals) [k19StStmt] ||
        Macro.anyNestedList (Cursor.site p1.signals) []) = Bool.true := rfl
    have hsiteSt : Cursor.site p1.signals
        (.invoke `T.st
          [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
           .pos (.integer 1),
           .keyword `scope (.string "gpu"),
           .keyword `sem (.string "release")]) = Bool.true := rfl
    unfold Nested.walk
    rw [if_pos hbranch]
    dsimp only [Walk.seq]
    congr 1
    funext f1
    show (Nested.walkS w p1.signals (Nested.check w k19Layout p1)
        k19GuardBranch [] (.leaf (Nested.check w k19Layout p1 []) []) _).run f1 = _
    unfold Nested.walkS
    rw [show k19GuardBranch = .branch expectedThresholdCond [k19StStmt] [] from rfl]
    dsimp only
    rw [if_neg (by rw [hsiteB]; decide), if_pos hnestedYes]
    dsimp only [Walk.cond]
    congr 1
    funext v
    cases v with
    | boolean b =>
      cases b
      · rfl
      · show (Nested.walkS w p1.signals (Nested.check w k19Layout p1)
            k19StStmt [] _ _).run f1 = _
        unfold Nested.walkS
        rw [show k19StStmt = .invoke `T.st
          [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
           .pos (.integer 1),
           .keyword `scope (.string "gpu"),
           .keyword `sem (.string "release")] from rfl]
        dsimp only
        unfold Nested.plain
        rw [if_pos hsiteSt]
        rfl
    | _ => rfl
  have hwalk : (Nested.walk w k19Layout p1).run (p1.frame σ) =
      .error "unsupported scalar expression" := by
    rw [hwalkDef, hwb]
    dsimp only [bind, Except.bind]
    rw [heval]
  refine ⟨hwalk, ?_⟩
  show (Prod.fst <$> (Nested.walk w k19Layout p1).run (p1.frame σ)).toOption.map (·.memory) = none
  rw [hwalk]; rfl

/-- UNSIGNED (#2596). Negative control 4: frozen `Cursor.resolveCut` and `Uint32GuardCut` WITHOUT
`Uint32StoreCut` refuse `k19StStmt` on `.nat` (`T.uint32`) `scatter_signal_buf` with
`"expected one int32 cell"`, and block the last-arriver Step-2 segment in
`Nested.programWithUint32Guard`. -/
theorem neg_k19_without_uint32StoreCut_refuses_uint32_scatter
    (r : Rank) (ctaIdx g t numSegs seg numPidN tiledMSize : Nat)
    (hseg : seg < numSegs) (hK1 : 1 ≤ numPidN * tiledMSize) (hK2 : numPidN * tiledMSize < 2 ^ 31)
    (σ : DistState) :
    let w := k19Worker r ctaIdx g t
    let qDone := k19DoneCursor r ctaIdx t numSegs seg numPidN tiledMSize
    let p1 := k19PostAtomCursor r ctaIdx t numSegs seg numPidN tiledMSize (numPidN * tiledMSize - 1)
    qDone.resolveCut k19StStmt w.agent k19Layout = .error "expected one int32 cell" ∧
    qDone.resolveCutWithUint32Guard k19StStmt w.agent k19Layout = .error "expected one int32 cell" ∧
    (Nested.walkWithUint32Guard w k19Layout p1).run (p1.frame σ) =
      .error "expected one int32 cell" ∧
    ((Nested.programWithUint32Guard w k19Layout).segment (.ok p1)).run σ = none := by
  intro w qDone p1
  have hmemErr : qDone.memCell (.index `scatter_signal_buf [.atIndex (.ident `segment)]) =
      .error "expected one int32 cell" := by
    have hsub : Expr.subscripts (qDone.frame (.single default)) [.atIndex (.ident `segment)] =
        .ok [.point (seg : Int)] := by
      with_unfolding_all rfl
    have hlu : qDone.names.lookup `scatter_signal_buf =
        some (.region ⟨scatterAddr r 0, Expr.denseAxes [numSegs], .nat, Bool.false⟩) := rfl
    have hcs : (!([Index.atIndex (.ident `segment)]).isEmpty &&
        (Params.indicesNames [Index.atIndex (.ident `segment)]).isEmpty) = Bool.true := rfl
    unfold Cursor.memCell
    dsimp only
    rw [if_pos hcs]
    dsimp only [bind, Except.bind, pure, Except.pure]
    rw [hlu, hsub]
    dsimp only [bind, Except.bind]
    rw [select_dense1 (scatterAddr r 0) numSegs .nat Bool.false seg hseg]
    rfl
  have hcutStep : qDone.resolveCut k19StStmt w.agent k19Layout =
      (do
        let reg ← qDone.memCell (.index `scatter_signal_buf [.atIndex (.ident `segment)])
        let p ← MemCut.peer w.agent qDone.names reg.base none
        let cell ← MemCut.signalCell (.integer 1)
        let some (.lanes [[e]]) := Mem.lower (MemCut.sourceOf qDone.names) .st "gpu" "release"
            (MemCut.args w.agent p)
          | throw "unsupported st order or scope"
        return .emitGroup ⟨w.agent, e, .store cell⟩ [] fun _ => .ok qDone) := by
    with_unfolding_all rfl
  have hcutErr : qDone.resolveCut k19StStmt w.agent k19Layout = .error "expected one int32 cell" := by
    rw [hcutStep, hmemErr]; rfl
  have hguardCutErr : qDone.resolveCutWithUint32Guard k19StStmt w.agent k19Layout =
      .error "expected one int32 cell" := hcutErr
  have holdLt31 : numPidN * tiledMSize - 1 < 2 ^ 31 := by omega
  have holdLt32 : numPidN * tiledMSize - 1 < 2 ^ 32 := by omega
  have hwb := k19_writeback_of_lt_frame r ctaIdx g t (numPidN * tiledMSize - 1) p1 rfl holdLt32 σ
  have hcond := k19_evalLocalCond_ok_frame r ctaIdx g t numPidN tiledMSize
    (numPidN * tiledMSize - 1)
    (p1.frame (σ.putCell (k19ValAddr r ctaIdx t) (.of .nat (numPidN * tiledMSize - 1))))
    rfl rfl rfl (by simp [Cursor.frame]) hK1 hK2 holdLt31
  have hwalkDef : (Nested.walkWithUint32Guard w k19Layout p1).run (p1.frame σ) =
      ((LocalWord.writeback w p1.pending).run (p1.frame σ) >>= fun f1 =>
        Uint32GuardCut.evalLocalUint32CastCond w f1
          ⟨.eq, `val, [.atIndex (.integer 0)],
            .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ >>=
          fun
            | Bool.true =>
              (fun _ => (f1, [k19StStmt])) <$>
                Nested.checkWith Cursor.resolveCutWithUint32Guard w k19Layout p1 [k19StStmt] f1
            | Bool.false =>
              (fun _ => (f1, [])) <$>
                Nested.checkWith Cursor.resolveCutWithUint32Guard w k19Layout p1 [] f1) := by
    have hbranch : (Macro.anyNestedList (Cursor.site p1.signals) p1.code ||
        Uint32GuardCut.hasUint32GuardList p1.code) = Bool.true := rfl
    have hsiteB : Cursor.site p1.signals (.branch expectedThresholdCond [k19StStmt] []) =
        Bool.false := rfl
    have hsiteSt : Cursor.site p1.signals
        (.invoke `T.st
          [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
           .pos (.integer 1),
           .keyword `scope (.string "gpu"),
           .keyword `sem (.string "release")]) = Bool.true := rfl
    have hguard : Uint32GuardCut.uint32CastGuard? expectedThresholdCond =
        some ⟨.eq, `val, [.atIndex (.integer 0)],
          .binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)⟩ := rfl
    unfold Nested.walkWithUint32Guard
    rw [if_pos hbranch]
    dsimp only [Walk.seq]
    congr 1
    funext f1
    show (Nested.walkSWithUint32Guard w p1.signals
        (Nested.checkWith Cursor.resolveCutWithUint32Guard w k19Layout p1)
        k19GuardBranch []
        (.leaf (Nested.checkWith Cursor.resolveCutWithUint32Guard w k19Layout p1 []) []) _).run f1 = _
    unfold Nested.walkSWithUint32Guard
    rw [show k19GuardBranch = .branch expectedThresholdCond [k19StStmt] [] from rfl]
    dsimp only
    rw [if_neg (by rw [hsiteB]; decide), hguard]
    dsimp only [Walk.cond]
    congr 1
    funext b
    cases b
    · rfl
    · show (Nested.walkSWithUint32Guard w p1.signals
          (Nested.checkWith Cursor.resolveCutWithUint32Guard w k19Layout p1)
          k19StStmt [] _ _).run f1 = _
      unfold Nested.walkSWithUint32Guard
      rw [show k19StStmt = .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
         .pos (.integer 1),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")] from rfl]
      dsimp only
      unfold Nested.plain
      rw [if_pos hsiteSt]
      rfl
  have hchkErr : Nested.checkWith Cursor.resolveCutWithUint32Guard w k19Layout p1 [k19StStmt]
      (p1.frame (σ.putCell (k19ValAddr r ctaIdx t) (.of .nat (numPidN * tiledMSize - 1)))) =
      .error "expected one int32 cell" := by
    unfold Nested.checkWith
    have hcut : (Nested.resume p1 [k19StStmt]).cutAfterWith Cursor.resolveCutWithUint32Guard
          w k19Layout
          (p1.frame (σ.putCell (k19ValAddr r ctaIdx t) (.of .nat (numPidN * tiledMSize - 1)))) =
        qDone.resolveCutWithUint32Guard k19StStmt w.agent k19Layout := by
      with_unfolding_all rfl
    rw [hcut, hguardCutErr]; rfl
  have hwalkErr : (Nested.walkWithUint32Guard w k19Layout p1).run (p1.frame σ) =
      .error "expected one int32 cell" := by
    rw [hwalkDef, hwb]
    dsimp only [bind, Except.bind]
    rw [hcond]
    dsimp only [bind, Except.bind]
    rw [decide_eq_true rfl]
    dsimp only
    change (fun _ => (_, [k19StStmt])) <$>
        Nested.checkWith Cursor.resolveCutWithUint32Guard w k19Layout p1 [k19StStmt]
          (p1.frame (σ.putCell (k19ValAddr r ctaIdx t) (.of .nat (numPidN * tiledMSize - 1)))) = _
    rw [hchkErr]
    rfl
  refine ⟨hcutErr, hguardCutErr, hwalkErr, ?_⟩
  show (Prod.fst <$> (Nested.walkWithUint32Guard w k19Layout p1).run (p1.frame σ)).toOption.map
      (·.memory) = none
  rw [hwalkErr]; rfl

/-- UNSIGNED (#2596). Negative control 5: `Uint32StoreCut` fails closed on out-of-range store
values (`-1` and `2^32`) into `.nat` (`T.uint32`) `scatter_signal_buf`, returning
`"uint32 T.st value outside [0, 2^32)"`. -/
theorem neg_k19_uint32StoreCut_refuses_out_of_range_values :
    let w := k19Worker 0 0 0 0
    let names := (`over_u32, Expr.Scalar.integer (2 ^ 32)) :: k19Names 0 0 0 4 0 2 2
    let q := Cursor.start ⟨.single default, names, k19Fixed, none⟩ [] k19Signals
    let stNeg : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
         .pos (.neg (.integer 1)),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    let stOver : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
         .pos (.ident `over_u32),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    q.resolveCutWithUint32GuardAndStore stNeg w.agent k19Layout =
      .error "uint32 T.st value outside [0, 2^32)" ∧
    q.resolveCutWithUint32GuardAndStore stOver w.agent k19Layout =
      .error "uint32 T.st value outside [0, 2^32)" := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-! ## Section 6: Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_sync_seq_extracted
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_sync_step1_symbolic
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_sync_guard_symbolic
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_sync_guard_iff_last_arriver
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.addWord_one_eq_addOneCell
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_generated_events_match_proofs_model
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_generated_step1_no_sync_across_ctas
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_threadLaunchAt_last_arriver_witness
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_threadLaunchAt_non_last_arriver_witness
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_program_footprintSound
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_threadLaunchAt_footprintSound
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_upper_half_uint32
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_upper_half_uint32_concrete
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_rhs_int32_overflow
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_rhs_int32_overflow_concrete
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_frozen_nested_refuses_verbatim_guard
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_without_uint32StoreCut_refuses_uint32_scatter
#axiomsClean VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_uint32StoreCut_refuses_out_of_range_values

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_sync_seq_extracted:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_sync_seq_extracted
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_sync_guard_iff_last_arriver:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_sync_guard_iff_last_arriver
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_generated_events_match_proofs_model:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_generated_events_match_proofs_model
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_threadLaunchAt_last_arriver_witness:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_threadLaunchAt_last_arriver_witness
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_threadLaunchAt_footprintSound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.k19_threadLaunchAt_footprintSound
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_frozen_nested_refuses_verbatim_guard:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_frozen_nested_refuses_verbatim_guard
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_without_uint32StoreCut_refuses_uint32_scatter:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_without_uint32StoreCut_refuses_uint32_scatter
/--
info: Trust assumptions used by VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_uint32StoreCut_refuses_out_of_range_values:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink.neg_k19_uint32StoreCut_refuses_out_of_range_values

end VeriTile.Bench.TileScaleK19GemmRS.GeneratedSyncLink
