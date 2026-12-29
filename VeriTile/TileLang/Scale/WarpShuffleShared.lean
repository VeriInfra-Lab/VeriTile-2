import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.TileLang.Scale.WriteFootprint
import VeriTile.Dist.HB

/-! UNSIGNED (#2804 candidate: Option (a) operational shared-memory warp exchange).
**Candidate branch (`agy/2804-shuffle-exchange-a`) — waits on the owner's route; never lands
before the owner picks Option (a).**

Replaces `WarpShuffle`'s unwritten thread-local `.local c t` `[sites, bound]` exchange buffer
(`DL-158`) with a CTA-shared `.shared c` `[numWarps, sites, bound, 32]` exchange buffer where, at
every exchange site `i` and occurrence `occ = #warp_occurrence[i]`:

1. Each lane `l = t % 32` of warp `w = t / 32` writes its own operand into its pairwise-disjoint
   cell `#warp_exchange[w, i, occ, l]` (`sharedExchangeAddr_inj`, zero write-write races).
2. All 32 lanes synchronize at `T.sync_warp()` (`#2916` `WarpSyncCut`), ordering the shared writes
   before any peer read under `A5 (c)` (`tilescale_barrier_orders_memory`).
3. Each lane reads its peer's cell(s):
   - `.idx`: `#warp_exchange[w, i, occ, src % 32]` (constant `src % 32` for literal `src`, else
     `src % 32`).
   - `.up` / `.down`: `#warp_exchange[w, i, occ, srcLane k d l]` (compile-time constant lane).
   - `.sum`: exact `Int` sum `∑_{j=0..31} #warp_exchange[w, i, occ, j]` (`Expr.eval` checks int32
     overflow per addition, matching `DL-172`).
   - `.any` (`while T.warp_any(c): body`): lowers to `while true` writing `(1 if c else 0)`,
     `T.sync_warp()`, checking `!(∨_{j=0..31} #warp_exchange[w, i, occ, j] != 0)` to advance and
     `break` (eliminated by `CursorWhile.elimBreakL 0`), then advancing and running `body`.
4. Each lane advances its thread-local `#warp_occurrence[i] = occ + 1` (monotonic occurrence axis
   avoids WAW hazards across occurrences, so a single `T.sync_warp()` per exchange suffices).

**Phase propagation across `T.serial` loops (`exitAtWithPhase`).** Because `WarpSyncCut` stores
the per-thread warp-barrier phase tally under `WarpSyncCut.phaseName` in `Cursor.names`,
`Unroll.exitAt` (DL-123) refuses a `T.sync_warp()` inside a `T.serial` loop (`Unroll.scopeRefusal`).
`exitAtWithPhase` preserves `Unroll.exitAt` on every non-phase cut and propagates only
`(WarpSyncCut.phaseName, .integer k)` out of `T.serial` iterations (preserving `RegionsIn` /
`Expr.Scoped`, `exitAtWithPhase_regionsIn`), enabling K27's nested `for j` loop inside
`for token_idx_tail` to step across `T.sync_warp()` without losing phase continuity.

**Zero-move:** touches zero frozen definitions or statements (`FrozenDefinitions.tsv`,
`FrozenStatements.tsv`, `#2887 §4`) and leaves `WarpShuffle`, `ShuffleElect`, `CursorLoop`, and
`UnifiedLaunch` untouched.

**Limits row (`DL-158a` in `documents/LimitsRegister.md`):**
- `DL-158a` (Option (a) operational shared-memory warp exchange, `#3024`):
  - **Scope:** TileScale generated launches using `WarpShuffleShared` (`T.tvm_warp_shuffle*`,
    `T.warp_reduce_sum`, `T.warp_any`).
  - **Statement:** Lowering each warp exchange to a per-lane shared write followed by
    `T.sync_warp()` (`WarpSyncCut`) and peer read makes inter-lane shuffle visibility rest on
    registered assumption `A5 (c)` (`tilescale_barrier_orders_memory`) and full-warp convergence
    (`DL-159`, `DL-175`): if any lane of the warp exits early (for example via `T.thread_return()`)
    before reaching a lowered shuffle site, the remaining lanes deadlock at `T.sync_warp()`. The
    `[nx / 32, sites, 2^31, 32]` `#warp_exchange` region in `Space.shared` is a modelling device
    with no hardware shared-memory counterpart (hardware `__shfl_sync` exchanges warp registers). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace WarpShuffleShared

/-! ## 1. CTA-shared `[numWarps, sites, bound, 32]` exchange buffer -/

/-- CTA-shared `[numWarps, sites, bound, 32]` int32 exchange region for CTA `c`. -/
def sharedExchangeRegion (c : Cta) (numWarps sites bound : Nat) : Expr.Region :=
  ⟨⟨.shared c, ⟨"#warp_exchange"⟩, 0⟩, Expr.denseAxes [numWarps, sites, bound, 32], .int, Bool.false⟩

/-- Exact CTA-shared cell address for `(w, i, occ, l)` inside `[numWarps, sites, bound, 32]`. -/
def sharedExchangeAddr (c : Cta) (sites bound w i occ l : Nat) : Addr :=
  ⟨.shared c, ⟨"#warp_exchange"⟩, ((w * sites + i) * bound + occ) * 32 + l⟩

/-- Every lane's write cell `(w, i, occ, l)` is pairwise disjoint across warps, sites, occurrences,
and lanes (zero write-write races). -/
theorem sharedExchangeAddr_inj {c : Cta} {sites bound w₁ w₂ i₁ i₂ occ₁ occ₂ l₁ l₂ : Nat}
    (hi₁ : i₁ < sites) (hi₂ : i₂ < sites)
    (ho₁ : occ₁ < bound) (ho₂ : occ₂ < bound)
    (hl₁ : l₁ < 32) (hl₂ : l₂ < 32)
    (h : sharedExchangeAddr c sites bound w₁ i₁ occ₁ l₁ =
         sharedExchangeAddr c sites bound w₂ i₂ occ₂ l₂) :
    w₁ = w₂ ∧ i₁ = i₂ ∧ occ₁ = occ₂ ∧ l₁ = l₂ := by
  have hoff : ((w₁ * sites + i₁) * bound + occ₁) * 32 + l₁ =
      ((w₂ * sites + i₂) * bound + occ₂) * 32 + l₂ := by
    simpa [sharedExchangeAddr] using congrArg Addr.offset h
  have hl : l₁ = l₂ := by omega
  have h1 : (w₁ * sites + i₁) * bound + occ₁ = (w₂ * sites + i₂) * bound + occ₂ := by omega
  have hocc : occ₁ = occ₂ := by
    have hm : ((w₁ * sites + i₁) * bound + occ₁) % bound =
        ((w₂ * sites + i₂) * bound + occ₂) % bound := congrArg (· % bound) h1
    rw [Nat.mul_add_mod_self_right, Nat.mul_add_mod_self_right,
      Nat.mod_eq_of_lt ho₁, Nat.mod_eq_of_lt ho₂] at hm
    exact hm
  have h2 : w₁ * sites + i₁ = w₂ * sites + i₂ := by
    have hb : 0 < bound := Nat.lt_of_le_of_lt (Nat.zero_le _) ho₁
    have hd : ((w₁ * sites + i₁) * bound + occ₁) / bound =
        ((w₂ * sites + i₂) * bound + occ₂) / bound := congrArg (· / bound) h1
    rw [Nat.mul_comm _ bound, Nat.mul_comm _ bound,
      Nat.mul_add_div hb, Nat.mul_add_div hb,
      Nat.div_eq_of_lt ho₁, Nat.div_eq_of_lt ho₂] at hd
    omega
  have hi : i₁ = i₂ := by
    have hm : (w₁ * sites + i₁) % sites = (w₂ * sites + i₂) % sites := congrArg (· % sites) h2
    rw [Nat.mul_add_mod_self_right, Nat.mul_add_mod_self_right,
      Nat.mod_eq_of_lt hi₁, Nat.mod_eq_of_lt hi₂] at hm
    exact hm
  have hw : w₁ = w₂ := by
    have hs : 0 < sites := Nat.lt_of_le_of_lt (Nat.zero_le _) hi₁
    have hd : (w₁ * sites + i₁) / sites = (w₂ * sites + i₂) / sites := congrArg (· / sites) h2
    rw [Nat.mul_comm _ sites, Nat.mul_comm _ sites,
      Nat.mul_add_div hs, Nat.mul_add_div hs,
      Nat.div_eq_of_lt hi₁, Nat.div_eq_of_lt hi₂] at hd
    omega
  exact ⟨hw, hi, hocc, hl⟩

/-- Shared exchange buffer (`[nx / 32, sites, bound, 32]` in `.shared c`) plus thread-local
occurrence counters (`[sites]` in `.local c t`). -/
def sharedBindings (c : Cta) (nx t sites bound : Nat) : List (Name × Expr.Scalar) :=
  [(WarpShuffle.exchangeName, .region (sharedExchangeRegion c (nx / 32) sites bound)),
   (WarpShuffle.occurrenceName,
     .region ⟨⟨.«local» c t, ⟨"#warp_occurrence"⟩, 0⟩, Expr.denseAxes [sites], .int, Bool.false⟩)]

/-- Both `#warp_exchange` (`.shared c`) and `#warp_occurrence` (`.local c t`) are scoped to every
thread `.thread c g t` of CTA `c`. -/
theorem sharedBindings_scoped (c : Cta) (g nx t sites bound : Nat) :
    Expr.Scoped (.thread c g t) (sharedBindings c nx t sites bound) := by
  intro n r hm
  simp only [sharedBindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
    List.mem_nil_iff, or_false] at hm
  rw [ViewName.visible_iff_accessible]
  rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> simp [sharedExchangeRegion, Accessible, Agent.within, Agent.cta?]

/-! ## 2. Per-lane operational lowering (`write -> T.sync_warp() -> peer read -> advance`) -/

/-- Expression reading `#warp_exchange[w, i, #warp_occurrence[i], laneExpr]`. -/
def cell (w i : Nat) (laneExpr : Value) : Value :=
  .index WarpShuffle.exchangeName
    [.atIndex (.integer w), .atIndex (.integer i), .atIndex (WarpShuffle.occurrence i),
     .atIndex laneExpr]

/-- Place writing `#warp_exchange[w, i, #warp_occurrence[i], l]`. -/
def cellPlace (w i l : Nat) : Place :=
  .index WarpShuffle.exchangeName
    [.atIndex (.integer w), .atIndex (.integer i), .atIndex (WarpShuffle.occurrence i),
     .atIndex (.integer l)]

/-! ### Link from `cellPlace` / `cell` to `sharedExchangeAddr` & exchange-cell race-freedom -/

/-- `Expr.Region.select` on `sharedExchangeRegion c numWarps sites bound` at `(w, i, occ, l)` lands
on the exact cell address `sharedExchangeAddr c sites bound w i occ l` with empty residual axes. -/
theorem sharedExchangeRegion_select (c : Cta) (numWarps sites bound w i occ l : Nat)
    (hw : w < numWarps) (hi : i < sites) (ho : occ < bound) (hl : l < 32) :
    (sharedExchangeRegion c numWarps sites bound).select
      [.point w, .point i, .point occ, .point l] =
      .ok ⟨sharedExchangeAddr c sites bound w i occ l, [], .int, Bool.false⟩ := by
  unfold sharedExchangeRegion Expr.Region.select sharedExchangeAddr
  simp only [Expr.denseAxes, List.prod_cons, List.prod_nil, Nat.mul_one,
    List.length_cons, List.length_nil, beq_self_eq_true, ↓reduceIte,
    List.zip_cons_cons, List.zip_nil_right, List.forIn_cons, List.forIn_nil,
    Bind.bind, Except.bind, Pure.pure, Except.pure, Int.toNat_natCast,
    Nat.cast_nonneg, Nat.cast_lt, hw, hi, ho, hl, decide_true, Bool.and_self, Nat.zero_add]
  have hoff : w * (sites * (bound * 32)) + i * (bound * 32) + occ * 32 + l =
      ((w * sites + i) * bound + occ) * 32 + l := by
    ring
  rw [hoff]

private theorem eval_nat_lit (f : Expr.Frame) (n : Nat) (hn : n < 2 ^ 31) :
    VeriTile.TileLang.Expr.eval f (.integer n) = .ok (.integer n) := by
  rw [VeriTile.TileLang.Expr.eval]
  have hlt : n < 2147483648 := by omega
  simp [hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.integer from VeriTile.TileLang.DSL.Expr in
/-- Evaluating `cellPlace`'s four subscripts in a frame where `#warp_occurrence[i] = occ` yields
`[.point w, .point i, .point occ, .point l]`. -/
theorem cellPlace_subscripts (f : Expr.Frame) (w i occ l : Nat)
    (hw : w < 2 ^ 31) (hi : i < 2 ^ 31) (hl : l < 32)
    (hocc : VeriTile.TileLang.Expr.eval f (WarpShuffle.occurrence i) = .ok (.integer occ)) :
    VeriTile.TileLang.Expr.subscripts f
      [.atIndex (.integer w), .atIndex (.integer i), .atIndex (WarpShuffle.occurrence i),
       .atIndex (.integer l)] =
      .ok [.point w, .point i, .point occ, .point l] := by
  have hl31 : l < 2 ^ 31 := by omega
  have hew := eval_nat_lit f w hw
  have hei := eval_nat_lit f i hi
  have hel := eval_nat_lit f l hl31
  simp only [VeriTile.TileLang.Expr.subscripts, hew, hei, hocc, hel, Expr.integer,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.assign Expr.lookupView Expr.narrow from VeriTile.TileLang.DSL.Expr in
/-- **Link from `cellPlace` to `sharedExchangeAddr` (`#3024` review fix):** stepping
`Statement.assign (cellPlace w i l) rhs` updates `f.memory` at the exact address
`sharedExchangeAddr c sites bound w i occ l` (with `(Int32.ofInt z).toInt`), leaving every other
cell and all frame bindings unchanged. -/
theorem cellPlace_step_eq (f : Expr.Frame) (c : Cta) (numWarps sites bound w i occ l : Nat)
    (rhs : Value) (z : Int)
    (hreg : f.names.lookup WarpShuffle.exchangeName =
      some (.region (sharedExchangeRegion c numWarps sites bound)))
    (hocc : VeriTile.TileLang.Expr.eval f (WarpShuffle.occurrence i) = .ok (.integer occ))
    (hrhs : VeriTile.TileLang.Expr.eval f rhs = .ok (.integer z))
    (hw : w < numWarps) (hw31 : w < 2 ^ 31)
    (hi : i < sites) (hi31 : i < 2 ^ 31)
    (ho : occ < bound) (hl : l < 32) :
    VeriTile.TileLang.Expr.step f (.assign (cellPlace w i l) rhs) =
      .ok { f with memory :=
        (f.memory.putCell (sharedExchangeAddr c sites bound w i occ l)
          (VeriTile.Triton.MemCell.of .int (Int32.ofInt z).toInt)) } := by
  have hsub := cellPlace_subscripts f w i occ l hw31 hi31 hl hocc
  have hsel := sharedExchangeRegion_select c numWarps sites bound w i occ l hw hi ho hl
  simp only [VeriTile.TileLang.Expr.step, cellPlace, hrhs, Bind.bind, Except.bind, Expr.assign,
    Expr.lookupView, hreg, hsub, hsel, List.isEmpty_nil, ↓reduceIte, Bool.false_eq_true,
    Expr.narrow, Pure.pure, Except.pure]

open private Expr.integer Expr.lookupView Expr.read Expr.narrow from VeriTile.TileLang.DSL.Expr in
/-- **Link from `cell` (peer read) to `sharedExchangeAddr`:** evaluating `cell w i laneExpr` when
`laneExpr` evaluates to `l < 32` reads the exact cell `sharedExchangeAddr c sites bound w i occ l`. -/
theorem cell_eval_eq (f : Expr.Frame) (c : Cta) (numWarps sites bound w i occ l : Nat)
    (laneExpr : Value) (z : Int)
    (hreg : f.names.lookup WarpShuffle.exchangeName =
      some (.region (sharedExchangeRegion c numWarps sites bound)))
    (hocc : VeriTile.TileLang.Expr.eval f (WarpShuffle.occurrence i) = .ok (.integer occ))
    (hlane : VeriTile.TileLang.Expr.eval f laneExpr = .ok (.integer l))
    (hcell : (f.memory.cell (sharedExchangeAddr c sites bound w i occ l)).readAs .int = some z)
    (hw : w < numWarps) (hw31 : w < 2 ^ 31)
    (hi : i < sites) (hi31 : i < 2 ^ 31)
    (ho : occ < bound) (hl : l < 32) :
    VeriTile.TileLang.Expr.eval f (cell w i laneExpr) = .ok (.integer (Int32.ofInt z).toInt) := by
  have hew := eval_nat_lit f w hw31
  have hei := eval_nat_lit f i hi31
  have hsub : VeriTile.TileLang.Expr.subscripts f
      [.atIndex (.integer w), .atIndex (.integer i), .atIndex (WarpShuffle.occurrence i),
       .atIndex laneExpr] =
      .ok [.point w, .point i, .point occ, .point l] := by
    simp only [VeriTile.TileLang.Expr.subscripts, hew, hei, hocc, hlane, Expr.integer,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsel := sharedExchangeRegion_select c numWarps sites bound w i occ l hw hi ho hl
  rw [cell, VeriTile.TileLang.Expr.eval]
  simp only [Expr.lookupView, hreg, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
    hcell, Bool.false_eq_true, Expr.narrow, Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- **Write-footprint precision:** stepping `cellPlace w i l := rhs` leaves every address other
than `sharedExchangeAddr c sites bound w i occ l` unchanged. -/
theorem cellPlace_step_frame (f f' : Expr.Frame) (c : Cta) (numWarps sites bound w i occ l : Nat)
    (rhs : Value) (z : Int) (p : Addr)
    (hreg : f.names.lookup WarpShuffle.exchangeName =
      some (.region (sharedExchangeRegion c numWarps sites bound)))
    (hocc : VeriTile.TileLang.Expr.eval f (WarpShuffle.occurrence i) = .ok (.integer occ))
    (hrhs : VeriTile.TileLang.Expr.eval f rhs = .ok (.integer z))
    (hw : w < numWarps) (hw31 : w < 2 ^ 31)
    (hi : i < sites) (hi31 : i < 2 ^ 31)
    (ho : occ < bound) (hl : l < 32)
    (hstep : VeriTile.TileLang.Expr.step f (.assign (cellPlace w i l) rhs) = .ok f')
    (hne : p ≠ sharedExchangeAddr c sites bound w i occ l) :
    f'.memory.cell p = f.memory.cell p := by
  rw [cellPlace_step_eq f c numWarps sites bound w i occ l rhs z hreg hocc hrhs hw hw31 hi hi31 ho hl] at hstep
  cases hstep
  simp [DistState.putCell, Function.update, hne]

/-- **Write–write race-freedom for exchange cells (`#3024` review fix):** any two distinct threads
`t₁ ≠ t₂` in CTA `c` write strictly disjoint addresses through `cellPlace (t / 32) i (t % 32)`,
even at the same site and occurrence. -/
theorem sharedExchange_write_write_race_free (c : Cta) (sites bound t₁ t₂ i₁ i₂ occ₁ occ₂ : Nat)
    (hne : t₁ ≠ t₂)
    (hi₁ : i₁ < sites) (hi₂ : i₂ < sites)
    (ho₁ : occ₁ < bound) (ho₂ : occ₂ < bound) :
    sharedExchangeAddr c sites bound (t₁ / 32) i₁ occ₁ (t₁ % 32) ≠
      sharedExchangeAddr c sites bound (t₂ / 32) i₂ occ₂ (t₂ % 32) := by
  intro heq
  obtain ⟨hw, -, -, hl⟩ :=
    sharedExchangeAddr_inj hi₁ hi₂ ho₁ ho₂ (Nat.mod_lt t₁ (by decide)) (Nat.mod_lt t₂ (by decide)) heq
  apply hne
  omega

/-- **Semantic write–write commutation:** two distinct threads' `cellPlace` writes to a shared
`DistState` commute and preserve each other's written cell. -/
theorem sharedExchange_write_commute (σ : DistState) (c : Cta) (sites bound t₁ t₂ i₁ i₂ occ₁ occ₂ : Nat)
    (v₁ v₂ : VeriTile.Triton.MemCell)
    (hne : t₁ ≠ t₂)
    (hi₁ : i₁ < sites) (hi₂ : i₂ < sites)
    (ho₁ : occ₁ < bound) (ho₂ : occ₂ < bound) :
    let p₁ := sharedExchangeAddr c sites bound (t₁ / 32) i₁ occ₁ (t₁ % 32)
    let p₂ := sharedExchangeAddr c sites bound (t₂ / 32) i₂ occ₂ (t₂ % 32)
    (σ.putCell p₁ v₁).putCell p₂ v₂ = (σ.putCell p₂ v₂).putCell p₁ v₁ := by
  intro p₁ p₂
  have hdisj : p₁ ≠ p₂ :=
    sharedExchange_write_write_race_free c sites bound t₁ t₂ i₁ i₂ occ₁ occ₂ hne hi₁ hi₂ ho₁ ho₂
  cases σ
  simp only [DistState.putCell, DistState.mk.injEq, true_and, and_true]
  funext q
  by_cases h1 : q = p₁ <;> by_cases h2 : q = p₂
  · exact absurd (h1.symm.trans h2) hdisj
  · simp [Function.update, h1, hdisj]
  · simp [Function.update, h2, hdisj.symm]
  · simp [Function.update, h1, h2]

/-- **Cross-occurrence race-freedom:** advancing `#warp_occurrence[i]` from `occ₁` to `occ₂`
(`occ₁ ≠ occ₂ < bound`) targets strictly disjoint exchange cells across all warps, sites, and
lanes, so a subsequent occurrence's writes cannot race with an earlier occurrence's peer reads. -/
theorem sharedExchange_occurrence_disjoint (c : Cta) (sites bound w₁ w₂ i₁ i₂ occ₁ occ₂ l₁ l₂ : Nat)
    (hne : occ₁ ≠ occ₂)
    (hi₁ : i₁ < sites) (hi₂ : i₂ < sites)
    (ho₁ : occ₁ < bound) (ho₂ : occ₂ < bound)
    (hl₁ : l₁ < 32) (hl₂ : l₂ < 32) :
    sharedExchangeAddr c sites bound w₁ i₁ occ₁ l₁ ≠
      sharedExchangeAddr c sites bound w₂ i₂ occ₂ l₂ := by
  intro heq
  obtain ⟨-, -, hocc, -⟩ := sharedExchangeAddr_inj hi₁ hi₂ ho₁ ho₂ hl₁ hl₂ heq
  exact hne hocc

/-- Warp barrier statement inserted between the shared write and peer read(s). -/
def syncWarpStmt : Statement := .invoke `T.sync_warp []

/-- Sum of all 32 lanes' cells `#warp_exchange[w, i, #warp_occurrence[i], 0] + ... + 31`. -/
def sumCells (w i : Nat) : Value :=
  (List.range 31).foldl (fun acc j => .binary .add acc (cell w i (.integer (j + 1))))
    (cell w i (.integer 0))

/-- Disjunction `(#warp_exchange[w, i, occ, 0] != 0) || ... || (#warp_exchange[w, i, occ, 31] != 0)`. -/
def anyCells (w i : Nat) : Value :=
  (List.range 31).foldl
    (fun acc j => .binary .or acc (.binary .ne (cell w i (.integer (j + 1))) (.integer 0)))
    (.binary .ne (cell w i (.integer 0)) (.integer 0))

/-- Peer-read expression for lane `l` of warp `w` at site `i` of parsed exchange `site`. -/
def peerRead (w l i : Nat) (site : WarpShuffle.Site) : Value :=
  let lane : Fin 32 := ⟨l % 32, Nat.mod_lt _ (by decide)⟩
  match site.kind with
  | .idx =>
    match site.arg with
    | .integer src => cell w i (.integer (src % 32))
    | arg => cell w i (.binary .mod arg (.integer 32))
  | .up | .down =>
    let d : Int := match site.arg with | .integer n => (n : Int) | _ => 0
    cell w i (.integer (WarpShuffle.srcLane site.kind d lane).val)
  | .sum => sumCells w i
  | .any => anyCells w i

/-- Lower one assignment exchange site into `[write own cell, T.sync_warp(), peer read, advance]`. -/
def rewriteSite (w l : Nat) (p : Place) (c : Name) (args : List Argument) (orig : Statement) :
    StateM Nat (List Statement) := do
  match WarpShuffle.parse c args with
  | .ok site =>
    let i ← WarpShuffle.fresh
    let writeStmt := Statement.assign (cellPlace w i (l % 32)) site.operand
    return [writeStmt, syncWarpStmt, .assign p (peerRead w l i site), WarpShuffle.advance i]
  | .error _ => return [orig]

open private isSelfCellShuffle from VeriTile.TileLang.Scale.WarpShuffle in
mutual
/-- Per-lane operational lowering of warp exchanges (`.idx`, `.up`, `.down`, `.sum`, `.any`) for
warp `w` and lane `l`. Matches `WarpShuffle.rewriteS`'s site numbering in source order. -/
def rewriteS (w l : Nat) : Statement → StateM Nat (List Statement)
  | s@(.assign p@(.variable _) (.call c args)) =>
    if WarpOps.isShuffle c || WarpShuffle.isReduce c then rewriteSite w l p c args s else return [s]
  | s@(.assign p@(.index n [.atIndex (.integer 0)]) (.call c args)) =>
    if isSelfCellShuffle n c args || WarpShuffle.isReduce c then
      rewriteSite w l p c args s
    else return [s]
  | s@(.whileLoop (.call `T.warp_any args) body) => do
    match WarpShuffle.parse `T.warp_any args with
    | .ok site =>
      let i ← WarpShuffle.fresh
      let b ← rewriteL w l body
      let writeStmt :=
        Statement.assign (cellPlace w i (l % 32)) (.conditional (.integer 1) site.operand (.integer 0))
      let exitBranch := Statement.branch (.not (anyCells w i)) [WarpShuffle.advance i, .breakLoop] []
      return [.whileLoop (.boolean Bool.true)
        (writeStmt :: syncWarpStmt :: exitBranch :: WarpShuffle.advance i :: b)]
    | .error _ => return [s]
  | .branch c y n => do return [.branch c (← rewriteL w l y) (← rewriteL w l n)]
  | .loop bs it args body => do return [.loop bs it args (← rewriteL w l body)]
  | .whileLoop c body => do return [.whileLoop c (← rewriteL w l body)]
  | .kernel g bs body => do return [.kernel g bs (← rewriteL w l body)]
  | .role n body => do return [.role n (← rewriteL w l body)]
  | s => return [s]

def rewriteL (w l : Nat) : List Statement → StateM Nat (List Statement)
  | [] => return []
  | s :: ss => do return (← rewriteS w l s) ++ (← rewriteL w l ss)
end

def rewrite (w l : Nat) (body : List Statement) : List Statement × Nat :=
  (rewriteL w l body).run 0

/-! ## 3. Per-thread start (`WarpShuffleShared.generatedStart`) -/

/-- Bind `SyncCut.threadsName` to `nx` if it is neither already bound in `p.names` nor assigned in
`p.todo` (avoiding shadowing an explicit `SyncCut.declareThreads` prelude while guaranteeing
`WarpSyncCut` always finds `#block_threads`). -/
def bindThreadsIfMissing (nx : Nat) (p : Cursor) : Cursor :=
  match p.names.lookup SyncCut.threadsName with
  | some _ => p
  | none =>
    if (Params.statementsNames p.todo).contains SyncCut.threadsName then p
    else
      { p with
        names := (SyncCut.threadsName, .integer nx) :: p.names
        fixed := SyncCut.threadsName :: p.fixed }

theorem bindThreadsIfMissing_scoped {a : Agent} {nx : Nat} {p : Cursor}
    (hs : Expr.Scoped a p.names) : Expr.Scoped a (bindThreadsIfMissing nx p).names := by
  unfold bindThreadsIfMissing
  cases p.names.lookup SyncCut.threadsName with
  | some _ => exact hs
  | none =>
    cases hc : (Params.statementsNames p.todo).contains SyncCut.threadsName
    · simp only [Bool.false_eq_true, ↓reduceIte]
      intro n r hm
      simp only [List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, false_or] at hm
      exact hs n r hm
    · simp only [↓reduceIte]
      exact hs

/-- Option (a) per-thread start: runs `ThreadReturn.elim` and `WarpShuffle.check` (DL-159, while
`T.shuffle_elect` is still unlowered), then lowers every exchange site to CTA-shared write +
`T.sync_warp()` + peer read + occurrence advance, binding `#warp_exchange` (`.shared c`),
`#warp_occurrence` (`.local c t`), and `#threads` (if absent). Bodies with no exchange site start
at `a.initialCursor`, identical to `WarpShuffle.generatedStart`. -/
def generatedStart (a : ScaleArgs) (σ : DistState) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Except String Cursor := do
  let body ← ThreadReturn.elim body []
  if (WarpShuffle.rewrite body).2 = 0 then a.initialCursor σ body signals floats else do
    let f ← a.toExecFrame σ floats
    let ℓ := match f.names.lookup Expr.electLaneName with
      | some (.integer i) => i.toNat
      | _ => 0
    let (_, ps) ← WarpShuffle.check ℓ a.threads a.linearThreadIdx body
    unless ps.isEmpty do throw WarpShuffle.premiseRefusal
    let [nx, 1, 1] := a.threads | throw "warp exchange needs a one-dimensional thread block"
    let w := a.linearThreadIdx / 32
    let l := a.linearThreadIdx % 32
    let (b, n) := rewrite w l body
    let initOcc := (List.range n).map fun i =>
      Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer i)]) (.integer 0)
    let p0 ← a.initialCursor σ (initOcc ++ b) signals floats
    let p := bindThreadsIfMissing nx p0
    let xs := sharedBindings a.cta nx a.linearThreadIdx n WarpShuffle.occurrenceBound
    return { p with names := xs ++ p.names, fixed := xs.map (·.1) ++ p.fixed }

/-- A body with no `T.thread_return()` and no exchange site starts identically to `initialCursor`. -/
theorem generatedStart_none {a : ScaleArgs} {σ : DistState} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats}
    (hr : ThreadReturn.hasReturn body = Bool.false) (h : (WarpShuffle.rewrite body).2 = 0) :
    generatedStart a σ body signals floats = a.initialCursor σ body signals floats := by
  simp [generatedStart, ThreadReturn.elim_of_not_hasReturn body [] hr, h, bind, Except.bind]

/-! ## 4. Phase-preserving `T.serial` loop exit (`exitAtWithPhase`) & `programWithPhase` -/

/-- `Unroll.exitAt` extended to propagate only `(WarpSyncCut.phaseName, .integer k)` out of a
`T.serial` loop iteration when `T.sync_warp()` fires inside the loop. Every non-phase cut agrees
with `Unroll.exitAt`, and every other lexical change still fails with `Unroll.scopeRefusal`. -/
noncomputable def exitAtWithPhase (f g : Expr.Frame) (i : Name) (v : Nat) (Rb ss : List Statement)
    (c : Cursor) : Except String Cursor :=
  if c.names = g.names ∧ c.fixed = g.fixed ∧ c.floats = g.floats then
    .ok { Unroll.exitTo f i v ss c with todo := Unroll.unit i v (Rb ++ c.todo) :: ss }
  else
    match c.names with
    | (nm, .integer k) :: rest =>
      if nm = WarpSyncCut.phaseName ∧ rest = g.names ∧ c.fixed = g.fixed ∧ c.floats = g.floats then
        .ok { Unroll.exitTo f i v ss c with
              names := (nm, .integer k) :: f.names
              todo := Unroll.unit i v (Rb ++ c.todo) :: ss }
      else .error Unroll.scopeRefusal
    | _ => .error Unroll.scopeRefusal

/-- `exitAtWithPhase` preserves `RegionsIn` (hence `Expr.Scoped`): any prepended phase entry is an
integer, never a buffer region. -/
theorem exitAtWithPhase_regionsIn {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c c' : Cursor} (h : exitAtWithPhase f g i v Rb ss c = .ok c') :
    RegionsIn f.names c'.names := by
  unfold exitAtWithPhase at h
  split at h
  · cases h
    exact RegionsIn.refl f.names
  · split at h
    · split at h
      · cases h
        exact RegionsIn.cons_integer _ _
      · cases h
    · cases h

theorem exitAtWithPhase_memory (f g : Expr.Frame) (i : Name) (v : Nat) (Rb ss : List Statement)
    (σ τ : DistState) (c : Cursor) :
    exitAtWithPhase { f with memory := σ } { g with memory := τ } i v Rb ss c =
      exitAtWithPhase f g i v Rb ss c := rfl

private def mapNext {P Q : Type} (g : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (g ∘ k)

private theorem sizeOf_append_right {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ _ ih =>
    simp only [List.cons_append, List.cons.sizeOf_spec]
    omega

/-- `UnifiedLaunch.cutInWith` using `exitAtWithPhase`, allowing `T.sync_warp()` inside (possibly
nested) `T.serial` loops to preserve its per-warp phase counter across iterations. -/
noncomputable def cutInWithPhase (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, htodo : p.todo with
  | none, s :: ss => match hu : Unroll.unitHead? p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (Unroll.enter f i v) with
        | .ok g => mapNext (fun c => c >>= exitAtWithPhase f g i v Rb ss) <$>
            if (Unroll.unitHead? p.signals t).isSome then
              cutInWithPhase slot ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              UnifiedLaunch.resolveCut slot (Cursor.start g S p.signals) t ctx.agent layout
        | .error e => .error e
    | none => UnifiedLaunch.cutAfterWith slot ctx p layout f
  | _, _ => UnifiedLaunch.cutAfterWith slot ctx p layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (Unroll.unitHead_spec hu).1
  have hle := sizeOf_append_right Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S)) := by
    unfold Unroll.unit
    simp only [Statement.loop.sizeOf_spec]
    omega
  have h2 : sizeOf (Unroll.unit i v (Rb ++ t :: S)) <
      sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]
    omega
  omega

/-- Resolving a cut with `cutInWithPhase slot` reads no memory. -/
theorem cutInWithPhase_memory (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (σ : DistState) :
    cutInWithPhase slot ctx layout p { f with memory := σ } = cutInWithPhase slot ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f σ with
  | _ n ih =>
  rw [cutInWithPhase, cutInWithPhase]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : Unroll.unitHead? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := Unroll.unitHead_spec hu
        have hR := hspec.2.1
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi]
          rw [show Unroll.enter { f with memory := σ } i v = { Unroll.enter f i v with memory := σ } from rfl,
            (Unroll.replay_run ctx _ Rb hR (Unroll.enter f i v) σ).1]
          cases hrb : (stmtsFx ctx Rb).run (Unroll.enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only [Functor.map, Except.map]
            by_cases ht : (Unroll.unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S)) := by
                  unfold Unroll.unit
                  simp only [Statement.loop.sizeOf_spec]
                  omega
                have h2 : sizeOf (Unroll.unit i v (Rb ++ t :: S)) <
                    sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]
                  omega
                omega
              have hcur : Cursor.start { g with memory := σ } (t :: S) p.signals =
                  Cursor.start g (t :: S) p.signals := rfl
              rw [hcur, ih _ hlt (Cursor.start g (t :: S) p.signals) g σ rfl]
              rfl
            · simp only [ht]
              rfl

noncomputable def checkWithPhase (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (r : List Statement)
    (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutInWithPhase slot ctx layout (Nested.resume p r) f

theorem checkWithPhase_memory (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (r : List Statement)
    (f : Expr.Frame) (σ : DistState) :
    checkWithPhase slot ctx layout p r { f with memory := σ } =
      checkWithPhase slot ctx layout p r f := by
  unfold checkWithPhase
  rw [cutInWithPhase_memory]

noncomputable def walkWithPhase (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  .seq (LocalWord.writeback ctx p.pending)
    (CursorWhile.walkL ctx p.signals (checkWithPhase slot ctx layout p) lib fuel none none
      p.todo [] (.leaf (checkWithPhase slot ctx layout p []) []))

noncomputable def programWithPhase (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithPhase slot ctx layout fuel p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

theorem walkWithPhase_sound {slot : UnifiedLaunch.CutSlot} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (p : Cursor) :
    (walkWithPhase slot ctx layout fuel p lib).Sound ctx :=
  Walk.seq_sound (LocalWord.writeback_sound _ _)
    (CursorWhile.walkL_sound ctx p.signals (checkWithPhase slot ctx layout p) lib
      (hk := hk) (ha := ha) (checkWithPhase_memory slot ctx layout p) fuel none none
      (fun _ hw => by cases hw) (fun _ hw => by cases hw)
      p.todo [] _ (Walk.leaf_sound (checkWithPhase_memory slot ctx layout p []) []))

theorem programWithPhase_sound {slot : UnifiedLaunch.CutSlot} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithPhase slot ctx layout fuel lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithPhase]
  | ok p => exact (walkWithPhase_sound hk ha layout fuel p).fx.segment _ (hs p rfl)

theorem programWithPhase_next_determine {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {lib : Ops.Library} (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat}
    {p : Cursor} {σ τ : DistState} {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithPhase slot ctx layout fuel p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithPhase slot ctx layout fuel lib).next (.ok p) τ =
      (programWithPhase slot ctx layout fuel lib).next (.ok p) σ := by
  have hs := walkWithPhase_sound (slot := slot) hk ha layout fuel p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithPhase slot ctx layout fuel p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithPhase slot ctx layout fuel p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithPhase slot ctx layout fuel p lib).run (p.frame τ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [h, hτ, hg]
  simp only [Bind.bind, Except.bind, cutInWithPhase_memory]

/-! ## 5. Candidate unified launch (`sharedExchangeStartAt`, `sharedExchangeRewrittenLaunchAt`) -/

/-- Candidate per-thread start composing:
1. `#3005` storage-label check (`execContextChecked`),
2. `#2991` loop-local `continue` elimination (`UnifiedLaunch.elimContinueL`),
3. `#2992` + `#2993` `Nested.preLowerBody`,
4. **Option (a)** `WarpShuffleShared.generatedStart` (while `T.shuffle_elect` is still unlowered,
   preserving DL-159),
5. `#2988` `ShuffleElect.lowerL ℓ`,
6. `#3006` `CursorWhile.elimBreakL 0` (also eliminating the `break` emitted for `T.warp_any`). -/
def sharedExchangeStartAt (ℓ : Nat) (a : ScaleArgs) (σ : DistState) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) : Except String Cursor := do
  let _ ← a.execContextChecked
  let body1 ← UnifiedLaunch.elimContinueL body
  let body2 ← Nested.preLowerBody a body1
  let p ← generatedStart a σ body2 signals floats
  let todo1 ← ShuffleElect.lowerL ℓ a.threads a.linearThreadIdx p.todo
  let todo2 ← CursorWhile.elimBreakL 0 todo1
  return { p with todo := todo2 }

def sharedExchangeStart (a : ScaleArgs) (σ : DistState) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) : Except String Cursor :=
  sharedExchangeStartAt 0 a σ body signals floats

private def blocked (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Candidate Option (a) thread launch composing `programWithPhase slot` with
`sharedExchangeStartAt ℓ`. -/
noncomputable def sharedExchangeLaunchAt (ℓ fuel : Nat) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none)
    (slot : UnifiedLaunch.CutSlot := {}) : Dist.Launch (Except String Cursor) :=
  let base := CursorWhile.threadLaunchAt fuel plan env σ threads body signals floats
  { base with
    program := fun actor => match threads actor with
      | some a => if actor = a.threadAgent then
          programWithPhase slot a.worker a.signalRegion fuel
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)
        else blocked actor
      | none => blocked actor
    start := fun actor => match UnifiedLaunch.elimContinueL body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok body1 => match ThreadReturn.uniformCheck body1 with
        | .ok _ => (threads actor).map fun a =>
            if actor = a.threadAgent then sharedExchangeStartAt ℓ a σ body signals floats
            else .error "TileScale thread identity mismatch"
        | .error e => (threads actor).map fun _ => .error e }

theorem sharedExchangeLaunchAt_program {ℓ fuel : Nat} {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {slot : UnifiedLaunch.CutSlot} {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    (sharedExchangeLaunchAt ℓ fuel plan env σ threads body signals floats slot).program a.threadAgent =
      programWithPhase slot a.worker a.signalRegion fuel
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [sharedExchangeLaunchAt, h, ↓reduceIte]

theorem sharedExchangeLaunchAt_footprints {ℓ fuel : Nat} {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {slot : UnifiedLaunch.CutSlot} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((sharedExchangeLaunchAt ℓ fuel plan env σ threads body signals floats slot).program actor).segment
      pc).FootprintSound := by
  simp only [sharedExchangeLaunchAt]
  cases hth : threads actor with
  | none => constructor <;> simp [blocked]
  | some a =>
    by_cases heq : actor = a.threadAgent
    · simp only [heq, ↓reduceIte]
      exact programWithPhase_sound (contractsSoundAt_threadLibraryAt a.worker plan)
        (thread_allocsScoped _ _ _) a.signalRegion fuel pc (fun p hp => hs a p hth hp)
    · simp only [heq, ↓reduceIte]
      constructor <;> simp [blocked]

/-- Candidate Option (a) rewritten launch composing `UnifiedLaunch.launchBody`,
`Nested.withAllocs`, `sharedExchangeStartAt ℓ`, and `programWithPhase slot`. -/
noncomputable def sharedExchangeRewrittenLaunchAt (ℓ fuel : Nat) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (outer : List Name) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) (slot : UnifiedLaunch.CutSlot := {}) :
    Dist.Launch (Except String Cursor) :=
  match UnifiedLaunch.launchBody outer body with
  | .ok (allocs, code) =>
    sharedExchangeLaunchAt ℓ fuel plan env σ (Nested.withAllocs allocs threads) code signals floats slot
  | .error e =>
    { sharedExchangeLaunchAt ℓ fuel plan env σ threads [] signals floats slot with
      start := fun actor => (threads actor).map fun _ => .error e }

theorem sharedExchangeRewrittenLaunchAt_program {ℓ fuel : Nat} {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {slot : UnifiedLaunch.CutSlot}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : UnifiedLaunch.launchBody outer body = .ok (allocs, code))
    (h : threads a.threadAgent = some a) :
    (sharedExchangeRewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot).program
        a.threadAgent =
      programWithPhase slot (Nested.entry allocs a).worker a.signalRegion fuel
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [sharedExchangeRewrittenLaunchAt, hb]
  rw [← Nested.entry_agent allocs a, sharedExchangeLaunchAt_program (Nested.withAllocs_entry h)]
  cases allocs <;> simp [Nested.entry, ScaleArgs.worker, ScaleArgs.execContext]

theorem sharedExchangeRewrittenLaunchAt_roster {ℓ fuel : Nat} {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {slot : UnifiedLaunch.CutSlot}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody outer body = .ok (allocs, code)) :
    (sharedExchangeRewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot).roster =
      env.roster := by
  simp only [sharedExchangeRewrittenLaunchAt, hb, sharedExchangeLaunchAt,
    CursorWhile.threadLaunchAt, Nested.threadLaunchAt, Unroll.threadLaunchLib, Nested.threadLaunch,
    Scale.threadLaunch]

theorem sharedExchangeRewrittenLaunchAt_initialCount {ℓ fuel : Nat} {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {slot : UnifiedLaunch.CutSlot}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody outer body = .ok (allocs, code)) :
    (sharedExchangeRewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot).initialCount =
      env.initialCount := by
  funext c
  simp only [sharedExchangeRewrittenLaunchAt, hb, sharedExchangeLaunchAt,
    CursorWhile.threadLaunchAt, Nested.threadLaunchAt, Unroll.threadLaunchLib, Nested.threadLaunch,
    Scale.threadLaunch]
  cases c <;> rfl

theorem sharedExchangeRewrittenLaunchAt_symm {ℓ fuel : Nat} {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {slot : UnifiedLaunch.CutSlot}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody outer body = .ok (allocs, code)) :
    (sharedExchangeRewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot).symm =
      env.symm := by
  simp only [sharedExchangeRewrittenLaunchAt, hb, sharedExchangeLaunchAt,
    CursorWhile.threadLaunchAt, Nested.threadLaunchAt, Unroll.threadLaunchLib, Nested.threadLaunch,
    Scale.threadLaunch]

theorem programWithPhase_segment_run_of_walk {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {σ : DistState} {f₁ : Expr.Frame} {r : List Statement}
    (hwalk : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) = .ok (f₁, r)) :
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).run σ = some f₁.memory := by
  show (Prod.fst <$> (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ)).toOption.map Expr.Frame.memory =
    some f₁.memory
  rw [hwalk]
  rfl

theorem sharedExchangeRewrittenLaunchAt_footprints {ℓ fuel : Nat} {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {slot : UnifiedLaunch.CutSlot}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : UnifiedLaunch.launchBody outer body = .ok (allocs, code)) (actor : Agent)
    (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((sharedExchangeRewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot).program
        actor).segment pc).FootprintSound := by
  simp only [sharedExchangeRewrittenLaunchAt, hb]
  refine sharedExchangeLaunchAt_footprints actor pc fun a' p hth hp => ?_
  cases allocs with
  | none =>
    simp only [Nested.withAllocs] at hth
    exact hs a' p hth hp
  | some l =>
    simp only [Nested.withAllocs, Option.map_eq_some_iff] at hth
    obtain ⟨a, ha, rfl⟩ := hth
    exact hs a p ha hp

/-! ## 6. `programWithPhase` stepping theorems across straight-line, loop-nested, and `while` B sites -/

private theorem cons_ne_self {α : Type} (x : α) (xs : List α) : x :: xs ≠ xs := by
  intro h
  have := congrArg List.length h
  simp at this

theorem exitAtWithPhase_phase_cons (f g : Expr.Frame) (i : Name) (v : Nat) (ss : List Statement)
    (k : Int) (c : Cursor)
    (hn : c.names = (WarpSyncCut.phaseName, .integer k) :: g.names)
    (hf : c.fixed = g.fixed) (hfl : c.floats = g.floats) :
    exitAtWithPhase f g i v [] ss c =
      .ok { Unroll.exitTo f i v ss c with
            names := (WarpSyncCut.phaseName, .integer k) :: f.names
            todo := Unroll.unit i v c.todo :: ss } := by
  unfold exitAtWithPhase
  have hne : ¬ (c.names = g.names ∧ c.fixed = g.fixed ∧ c.floats = g.floats) := by
    intro h
    exact cons_ne_self (WarpSyncCut.phaseName, .integer k) g.names (hn.symm.trans h.1)
  rw [if_neg hne, hn]
  simp only [hf, hfl, and_self, ↓reduceIte, List.nil_append]

theorem unitHead_syncWarp (signals : List Name) (i : Name) (v : Nat) (S : List Statement)
    (hv : v + 1 < 2 ^ 31) :
    Unroll.unitHead? signals (Unroll.unit i v (syncWarpStmt :: S)) =
      some (i, v, [], syncWarpStmt, S) := by
  have hdrop : (syncWarpStmt :: S).dropWhile Unroll.replayable = syncWarpStmt :: S := rfl
  have htake : (syncWarpStmt :: S).takeWhile Unroll.replayable = [] := rfl
  have hsite : Cursor.site signals syncWarpStmt = Bool.true := rfl
  have hreb : (Macro.rebinds syncWarpStmt).isEmpty = Bool.true := rfl
  unfold Unroll.unit
  rw [Unroll.unitHead?]
  split
  · rename_i t S₁ hd
    rw [hdrop] at hd
    cases hd
    simp only [htake, hsite, hreb, Bool.and_true, Bool.true_or, beq_self_eq_true, Bool.true_and,
      decide_eq_true_eq]
    rw [if_pos hv]
  · rename_i hd
    rw [hdrop] at hd
    cases hd

theorem unitHead_nested_syncWarp (signals : List Name) (i₁ i₂ : Name) (v₁ v₂ : Nat)
    (S : List Statement) (hv₁ : v₁ + 1 < 2 ^ 31) (hv₂ : v₂ + 1 < 2 ^ 31) :
    Unroll.unitHead? signals (Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (syncWarpStmt :: S)]) =
      some (i₁, v₁, [], Unroll.unit i₂ v₂ (syncWarpStmt :: S), []) := by
  have hinner := unitHead_syncWarp signals i₂ v₂ S hv₂
  set inner := Unroll.unit i₂ v₂ (syncWarpStmt :: S)
  have hdrop : [inner].dropWhile Unroll.replayable = [inner] := rfl
  have htake : [inner].takeWhile Unroll.replayable = [] := rfl
  change Unroll.unitHead? signals
      (.loop [i₁] `T.serial [.pos (.integer v₁), .pos (.integer (v₁ + 1))] [inner]) =
      some (i₁, v₁, [], inner, [])
  rw [Unroll.unitHead?]
  split
  · rename_i t S₁ hd
    rw [hdrop] at hd
    cases hd
    simp only [htake, hinner, Option.isSome_some, Bool.or_true, Bool.and_true, beq_self_eq_true,
      Bool.true_and, decide_eq_true_eq]
    rw [if_pos hv₁]
  · rename_i hd
    rw [hdrop] at hd
    cases hd

private theorem cutInWithPhase_sync_warp (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    {ss : List Statement} (ht : p.terminal = none) (htodo : p.todo = syncWarpStmt :: ss) :
    cutInWithPhase slot ctx layout p f =
      (Cursor.start f ss p.signals).resolveWarpBarrier slot.named syncWarpStmt ctx.agent := by
  cases p with
  | mk names fixed floats todo signals pending terminal =>
    dsimp only at ht htodo
    subst ht htodo
    rw [cutInWithPhase]
    dsimp only
    split
    · rename_i _ _ _ _ _ hu
      simp [syncWarpStmt, Unroll.unitHead?] at hu
    · simp only [UnifiedLaunch.cutAfterWith, Cursor.rest, syncWarpStmt]
      have hdrop : (Statement.invoke `T.sync_warp [] :: ss).dropWhile (fun s => !Cursor.site signals s) =
          Statement.invoke `T.sync_warp [] :: ss := by
        simp [Cursor.site]
      rw [hdrop]
      rfl

/-- Straight-line `programWithPhase` step at a `T.sync_warp()` cut. -/
theorem programWithPhase_next_sync_warp {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {ss : List Statement} {σ : DistState} {ev : Next (Except String Cursor)}
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (htodo : p.todo = syncWarpStmt :: ss)
    (hres : (Cursor.start (p.frame σ) ss p.signals).resolveWarpBarrier slot.named syncWarpStmt ctx.agent =
        .ok ev) :
    (programWithPhase slot ctx layout fuel lib).next (.ok p) σ = ev := by
  have hstop : Unroll.stop p.signals syncWarpStmt = Bool.true := by
    simp [Unroll.stop, syncWarpStmt, Cursor.site]
  have hcut : cutInWithPhase slot ctx layout (Nested.resume p (syncWarpStmt :: ss)) (p.frame σ) = .ok ev := by
    rw [cutInWithPhase_sync_warp slot ctx layout (Nested.resume p (syncWarpStmt :: ss)) (p.frame σ)
      (ss := ss) (by simp [Nested.resume, hterm]) (by simp [Nested.resume])]
    exact hres
  have hchk : checkWithPhase slot ctx layout p (syncWarpStmt :: ss) (p.frame σ) = .ok () := by
    simp [checkWithPhase, hcut]
  have hwalk : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) =
      .ok (p.frame σ, syncWarpStmt :: ss) := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      syncWarpStmt, show Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true from hstop,
      ↓reduceIte, Walk.leaf, bind, Except.bind]
    have hchk' : checkWithPhase slot ctx layout p (Statement.invoke `T.sync_warp [] :: ss) (p.frame σ) = .ok () := hchk
    simp [hchk']
  show ((walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = ev
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

/-- At a `T.sync_warp()` cut with no pending writeback, `programWithPhase`'s segment performs no
memory accesses (`reads = ∅`, `writes = ∅`) and leaves memory unchanged (`run σ = some σ`). -/
theorem programWithPhase_segment_sync_warp_empty {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {ss : List Statement} {σ : DistState} {ev : Next (Except String Cursor)}
    (hpend : p.pending = none) (hterm : p.terminal = none) (htodo : p.todo = syncWarpStmt :: ss)
    (hres : (Cursor.start (p.frame σ) ss p.signals).resolveWarpBarrier slot.named syncWarpStmt ctx.agent = .ok ev) :
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).run σ = some σ ∧
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).reads σ = ∅ ∧
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).writes σ = ∅ := by
  have hstop : Unroll.stop p.signals syncWarpStmt = Bool.true := by
    simp [Unroll.stop, syncWarpStmt, Cursor.site]
  have hcut : cutInWithPhase slot ctx layout (Nested.resume p (syncWarpStmt :: ss)) (p.frame σ) = .ok ev := by
    rw [cutInWithPhase_sync_warp slot ctx layout (Nested.resume p (syncWarpStmt :: ss)) (p.frame σ)
      (ss := ss) (by simp [Nested.resume, hterm]) (by simp [Nested.resume])]
    exact hres
  have hchk : checkWithPhase slot ctx layout p (syncWarpStmt :: ss) (p.frame σ) = .ok () := by
    simp [checkWithPhase, hcut]
  have hwalk : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) =
      .ok (p.frame σ, syncWarpStmt :: ss) := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      syncWarpStmt, show Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true from hstop,
      ↓reduceIte, Walk.leaf, bind, Except.bind]
    have hchk' : checkWithPhase slot ctx layout p (Statement.invoke `T.sync_warp [] :: ss) (p.frame σ) = .ok () := hchk
    simp [hchk']
  have hreads : (walkWithPhase slot ctx layout fuel p lib).reads (p.frame σ) = ∅ := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok,
      Fx.cond, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      syncWarpStmt, show Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true from hstop,
      ↓reduceIte, Walk.leaf, List.append_nil, Set.empty_union]
    cases checkWithPhase slot ctx layout p (Statement.invoke `T.sync_warp [] :: ss) (p.frame σ) <;> rfl
  have hwrites : (walkWithPhase slot ctx layout fuel p lib).writes (p.frame σ) = ∅ := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok,
      Fx.cond, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      syncWarpStmt, show Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true from hstop,
      ↓reduceIte, Walk.leaf, List.append_nil, Set.empty_union]
    cases checkWithPhase slot ctx layout p (Statement.invoke `T.sync_warp [] :: ss) (p.frame σ) <;> rfl
  exact ⟨programWithPhase_segment_run_of_walk hwalk, hreads, hwrites⟩

/-- Footprints of a single assignment immediately before `T.sync_warp()` under `programWithPhase`. -/
theorem programWithPhase_segment_assign_sync_warp_footprints {slot : UnifiedLaunch.CutSlot}
    {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat}
    {lib : Ops.Library} {p : Cursor} {dst : Place} {val : Value} {ss : List Statement}
    {σ : DistState} {f₁ : Expr.Frame}
    (hpend : p.pending = none)
    (htodo : p.todo = .assign dst val :: syncWarpStmt :: ss)
    (hstopW : Unroll.stop p.signals (.assign dst val) = Bool.false)
    (hctrlW : CursorWhile.hasStopOrCtrl p.signals [.assign dst val] = Bool.false)
    (hstep : (stmtFx ctx (.assign dst val) lib).run (p.frame σ) = .ok f₁) :
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).reads σ =
        (stmtFx ctx (.assign dst val) lib).reads (p.frame σ) ∧
    ((programWithPhase slot ctx layout fuel lib).segment (.ok p)).writes σ =
        (stmtFx ctx (.assign dst val) lib).writes (p.frame σ) := by
  have hstop : Unroll.stop p.signals syncWarpStmt = Bool.true := by
    simp [Unroll.stop, syncWarpStmt, Cursor.site]
  constructor
  · show (walkWithPhase slot ctx layout fuel p lib).reads (p.frame σ) = _
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok,
      Fx.cond, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hstopW, hctrlW, Bool.false_eq_true, ↓reduceIte, hstep,
      syncWarpStmt, show Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true from hstop,
      Walk.leaf, List.append_nil, Set.empty_union]
    cases checkWithPhase slot ctx layout p (Statement.invoke `T.sync_warp [] :: ss) f₁ <;>
      simp [Set.union_empty]
  · show (walkWithPhase slot ctx layout fuel p lib).writes (p.frame σ) = _
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Walk.fx, Fx.seq, Fx.ok,
      Fx.cond, CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hstopW, hctrlW, Bool.false_eq_true, ↓reduceIte, hstep,
      syncWarpStmt, show Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true from hstop,
      Walk.leaf, List.append_nil, Set.empty_union]
    cases checkWithPhase slot ctx layout p (Statement.invoke `T.sync_warp [] :: ss) f₁ <;>
      simp [Set.union_empty]

/-- Straight-line `programWithPhase` step executing one non-site assignment (such as the
shared-exchange cell write `cellPlace w i l = operand`) followed immediately by `T.sync_warp()`.
Proves BOTH the segment walk result (`f₁`) and the emitted warp-barrier event (`ev`). -/
theorem programWithPhase_walk_assign_sync_warp {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {dst : Place} {val : Value} {ss : List Statement} {σ : DistState}
    {f₁ : Expr.Frame} {ev : Next (Except String Cursor)}
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (htodo : p.todo = .assign dst val :: syncWarpStmt :: ss)
    (hstopW : Unroll.stop p.signals (.assign dst val) = Bool.false)
    (hctrlW : CursorWhile.hasStopOrCtrl p.signals [.assign dst val] = Bool.false)
    (hstep : (stmtFx ctx (.assign dst val) lib).run (p.frame σ) = .ok f₁)
    (hres : (Cursor.start f₁ ss p.signals).resolveWarpBarrier slot.named syncWarpStmt ctx.agent = .ok ev) :
    (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) = .ok (f₁, syncWarpStmt :: ss) ∧
      (programWithPhase slot ctx layout fuel lib).next (.ok p) σ = ev := by
  have hstop : Unroll.stop p.signals syncWarpStmt = Bool.true := by
    simp [Unroll.stop, syncWarpStmt, Cursor.site]
  have hcut : cutInWithPhase slot ctx layout (Nested.resume p (syncWarpStmt :: ss)) f₁ = .ok ev := by
    rw [cutInWithPhase_sync_warp slot ctx layout (Nested.resume p (syncWarpStmt :: ss)) f₁
      (ss := ss) (by simp [Nested.resume, hterm]) (by simp [Nested.resume])]
    exact hres
  have hchk : checkWithPhase slot ctx layout p (syncWarpStmt :: ss) f₁ = .ok () := by
    simp [checkWithPhase, hcut]
  have hwalk : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) =
      .ok (f₁, syncWarpStmt :: ss) := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith,
      hstopW, hctrlW, Bool.false_eq_true, ↓reduceIte, hstep,
      syncWarpStmt, show Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true from hstop,
      Walk.leaf, bind, Except.bind]
    have hchk' : checkWithPhase slot ctx layout p (Statement.invoke `T.sync_warp [] :: ss) f₁ = .ok () := hchk
    simp [hchk']
  refine ⟨hwalk, ?_⟩
  show ((walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = ev
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

private theorem cutInWithPhase_unit_sync_warp (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    {i : Name} {v k : Nat} {S ss : List Statement} {hd : Emission} {tl : List Emission}
    (ht : p.terminal = none) (htodo : p.todo = Unroll.unit i v (syncWarpStmt :: S) :: ss)
    (hv : v + 1 < 2 ^ 31) (hfix : f.fixed.contains i = Bool.false)
    (hres : (Cursor.start (Unroll.enter f i v) S p.signals).resolveWarpBarrier
        slot.named syncWarpStmt ctx.agent =
        .ok (.emitGroup hd tl (fun _ => .ok ((Cursor.start (Unroll.enter f i v) S p.signals).warpBarrierNext syncWarpStmt k)))) :
    cutInWithPhase slot ctx layout p f =
      .ok (.emitGroup hd tl (fun _ => .ok {
        names := (WarpSyncCut.phaseName, .integer (k + 1)) :: f.names
        fixed := f.fixed
        floats := f.floats
        todo := Unroll.unit i v (if k % 2 = 0 then syncWarpStmt :: S else S) :: ss
        signals := p.signals
        pending := none
        terminal := none })) := by
  have hu := unitHead_syncWarp p.signals i v S hv
  cases p with
  | mk names fixed floats todo signals pending terminal =>
    dsimp only at ht htodo hres hu
    subst ht htodo
    rw [cutInWithPhase]
    dsimp only
    split
    · rename_i i' v' Rb t S' hu'
      rw [hu] at hu'
      cases hu'
      have hun : (Unroll.unitHead? signals syncWarpStmt).isSome = Bool.false := by
        simp [syncWarpStmt, Unroll.unitHead?]
      simp only [hfix, Bool.false_eq_true, ↓reduceIte, stmtsFx, Fx.ok, hun]
      have hrc : UnifiedLaunch.resolveCut slot (Cursor.start (Unroll.enter f i v) S signals)
          syncWarpStmt ctx.agent layout =
          .ok (.emitGroup hd tl (fun _ => .ok ((Cursor.start (Unroll.enter f i v) S signals).warpBarrierNext syncWarpStmt k))) :=
        hres
      rw [hrc]
      simp only [Functor.map, Except.map, mapNext]
      congr 2
      funext _
      simp only [Function.comp_apply, bind, Except.bind]
      rw [exitAtWithPhase_phase_cons _ _ i v ss (k + 1) _ (by rfl) (by rfl) (by rfl)]
      simp only [Unroll.exitTo, Cursor.warpBarrierNext, Cursor.start]
    · rename_i hu'
      rw [hu] at hu'
      cases hu'

/-- Singly nested `T.serial` unit `programWithPhase` step at `T.sync_warp()` (K23 `DD:106` shape):
emits `WarpSyncCut.half` and propagates `(WarpSyncCut.phaseName, .integer (k + 1))` out of the
loop unit via `exitAtWithPhase`. -/
theorem programWithPhase_next_unit_sync_warp {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {i : Name} {v k : Nat} {S ss : List Statement} {σ : DistState}
    {hd : Emission} {tl : List Emission}
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (htodo : p.todo = Unroll.unit i v (syncWarpStmt :: S) :: ss)
    (hv : v + 1 < 2 ^ 31)
    (hfix : p.fixed.contains i = Bool.false)
    (hres : (Cursor.start (Unroll.enter (p.frame σ) i v) S p.signals).resolveWarpBarrier
        slot.named syncWarpStmt ctx.agent =
        .ok (.emitGroup hd tl (fun _ => .ok ((Cursor.start (Unroll.enter (p.frame σ) i v) S p.signals).warpBarrierNext syncWarpStmt k)))) :
    (programWithPhase slot ctx layout fuel lib).next (.ok p) σ =
      .emitGroup hd tl (fun _ => .ok { p with
        names := (WarpSyncCut.phaseName, .integer (k + 1)) :: p.names
        todo := Unroll.unit i v (if k % 2 = 0 then syncWarpStmt :: S else S) :: ss }) := by
  have hu := unitHead_syncWarp p.signals i v S hv
  have hstop : Unroll.stop p.signals (Unroll.unit i v (syncWarpStmt :: S)) = Bool.true := by
    simp [Unroll.stop, hu]
  have hcut : cutInWithPhase slot ctx layout
      (Nested.resume p (Unroll.unit i v (syncWarpStmt :: S) :: ss)) (p.frame σ) =
      .ok (.emitGroup hd tl (fun _ => .ok { p with
        names := (WarpSyncCut.phaseName, .integer (k + 1)) :: p.names
        todo := Unroll.unit i v (if k % 2 = 0 then syncWarpStmt :: S else S) :: ss })) := by
    rw [cutInWithPhase_unit_sync_warp slot ctx layout
      (Nested.resume p (Unroll.unit i v (syncWarpStmt :: S) :: ss)) (p.frame σ)
      (i := i) (v := v) (k := k) (S := S) (ss := ss)
      (by simp [Nested.resume, hterm]) (by simp [Nested.resume]) hv hfix hres]
    cases p with
    | mk names fixed floats todo signals pending terminal =>
      dsimp only [Cursor.frame] at hpend hterm ⊢
      subst hpend hterm
      rfl
  have hchk : checkWithPhase slot ctx layout p (Unroll.unit i v (syncWarpStmt :: S) :: ss) (p.frame σ) =
      .ok () := by
    simp [checkWithPhase, hcut]
  have hwalk : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) =
      .ok (p.frame σ, Unroll.unit i v (syncWarpStmt :: S) :: ss) := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, bind, Except.bind]
    have hstop' : Unroll.stop p.signals (Statement.loop [i] `T.serial
        [Argument.pos (Value.integer ↑v), Argument.pos (Value.integer ↑(v + 1))] (syncWarpStmt :: S)) =
        Bool.true := hstop
    change (CursorWhile.walkSWith ctx p.signals (checkWithPhase slot ctx layout p) lib
      (CursorWhile.walkWhile ctx p.signals (checkWithPhase slot ctx layout p) lib fuel) none none
      (Statement.loop [i] `T.serial [Argument.pos (Value.integer ↑v), Argument.pos (Value.integer ↑(v + 1))]
        (syncWarpStmt :: S)) (ss ++ []) _).run (p.frame σ) = _
    simp only [CursorWhile.walkSWith, hstop', ↓reduceIte, List.append_nil]
    have hchk' : checkWithPhase slot ctx layout p (Statement.loop [i] `T.serial
        [Argument.pos (Value.integer ↑v), Argument.pos (Value.integer ↑(v + 1))] (syncWarpStmt :: S) :: ss)
        (p.frame σ) = .ok () := hchk
    simp [Walk.leaf, hchk', Unroll.unit]
  show ((walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = _
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

private theorem cutInWithPhase_nested_unit_sync_warp (slot : UnifiedLaunch.CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    {i₁ i₂ : Name} {v₁ v₂ k : Nat} {S ss : List Statement} {hd : Emission} {tl : List Emission}
    (ht : p.terminal = none)
    (htodo : p.todo = Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (syncWarpStmt :: S)] :: ss)
    (hv₁ : v₁ + 1 < 2 ^ 31) (hv₂ : v₂ + 1 < 2 ^ 31)
    (hfix₁ : f.fixed.contains i₁ = Bool.false)
    (hfix₂ : (i₁ :: f.fixed).contains i₂ = Bool.false)
    (hres : (Cursor.start (Unroll.enter (Unroll.enter f i₁ v₁) i₂ v₂) S p.signals).resolveWarpBarrier
        slot.named syncWarpStmt ctx.agent =
        .ok (.emitGroup hd tl (fun _ => .ok ((Cursor.start (Unroll.enter (Unroll.enter f i₁ v₁) i₂ v₂) S p.signals).warpBarrierNext syncWarpStmt k)))) :
    cutInWithPhase slot ctx layout p f =
      .ok (.emitGroup hd tl (fun _ => .ok {
        names := (WarpSyncCut.phaseName, .integer (k + 1)) :: f.names
        fixed := f.fixed
        floats := f.floats
        todo := Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (if k % 2 = 0 then syncWarpStmt :: S else S)] :: ss
        signals := p.signals
        pending := none
        terminal := none })) := by
  have hu₁ := unitHead_nested_syncWarp p.signals i₁ i₂ v₁ v₂ S hv₁ hv₂
  have hu₂ := unitHead_syncWarp p.signals i₂ v₂ S hv₂
  cases p with
  | mk names fixed floats todo signals pending terminal =>
    dsimp only at ht htodo hres hu₁ hu₂
    subst ht htodo
    rw [cutInWithPhase]
    dsimp only
    split
    · rename_i i' v' Rb t S' hu'
      rw [hu₁] at hu'
      cases hu'
      simp only [hfix₁, Bool.false_eq_true, ↓reduceIte, stmtsFx, Fx.ok, hu₂, Option.isSome_some]
      rw [cutInWithPhase_unit_sync_warp slot ctx layout _ (Unroll.enter f i₁ v₁)
        (i := i₂) (v := v₂) (k := k) (S := S) (ss := []) rfl rfl hv₂ hfix₂ hres]
      simp only [Functor.map, Except.map, mapNext]
      congr 2
      funext _
      simp only [Function.comp_apply, bind, Except.bind]
      rw [exitAtWithPhase_phase_cons _ _ i₁ v₁ ss (k + 1) _ (by rfl) (by rfl) (by rfl)]
      simp only [Unroll.exitTo]
      split <;> rfl
    · rename_i hu'
      rw [hu₁] at hu'
      cases hu'

/-- Doubly nested `T.serial` unit `programWithPhase` step at `T.sync_warp()` (K27 `DC:62`
`for token_idx_tail` / `for j` and K28 `DC:297` `for token_idx` / `for i` shape):
emits `WarpSyncCut.half` and propagates `(WarpSyncCut.phaseName, .integer (k + 1))` out of BOTH
nested loop units via two compositions of `exitAtWithPhase`. -/
theorem programWithPhase_next_nested_unit_sync_warp {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {i₁ i₂ : Name} {v₁ v₂ k : Nat} {S ss : List Statement} {σ : DistState}
    {hd : Emission} {tl : List Emission}
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (htodo : p.todo = Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (syncWarpStmt :: S)] :: ss)
    (hv₁ : v₁ + 1 < 2 ^ 31) (hv₂ : v₂ + 1 < 2 ^ 31)
    (hfix₁ : p.fixed.contains i₁ = Bool.false)
    (hfix₂ : (i₁ :: p.fixed).contains i₂ = Bool.false)
    (hres : (Cursor.start (Unroll.enter (Unroll.enter (p.frame σ) i₁ v₁) i₂ v₂) S p.signals).resolveWarpBarrier
        slot.named syncWarpStmt ctx.agent =
        .ok (.emitGroup hd tl (fun _ => .ok ((Cursor.start (Unroll.enter (Unroll.enter (p.frame σ) i₁ v₁) i₂ v₂) S p.signals).warpBarrierNext syncWarpStmt k)))) :
    (programWithPhase slot ctx layout fuel lib).next (.ok p) σ =
      .emitGroup hd tl (fun _ => .ok { p with
        names := (WarpSyncCut.phaseName, .integer (k + 1)) :: p.names
        todo := Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (if k % 2 = 0 then syncWarpStmt :: S else S)] :: ss }) := by
  have hu₁ := unitHead_nested_syncWarp p.signals i₁ i₂ v₁ v₂ S hv₁ hv₂
  have hstop : Unroll.stop p.signals (Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (syncWarpStmt :: S)]) = Bool.true := by
    simp [Unroll.stop, hu₁]
  have hcut : cutInWithPhase slot ctx layout
      (Nested.resume p (Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (syncWarpStmt :: S)] :: ss)) (p.frame σ) =
      .ok (.emitGroup hd tl (fun _ => .ok { p with
        names := (WarpSyncCut.phaseName, .integer (k + 1)) :: p.names
        todo := Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (if k % 2 = 0 then syncWarpStmt :: S else S)] :: ss })) := by
    rw [cutInWithPhase_nested_unit_sync_warp slot ctx layout
      (Nested.resume p (Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (syncWarpStmt :: S)] :: ss)) (p.frame σ)
      (i₁ := i₁) (i₂ := i₂) (v₁ := v₁) (v₂ := v₂) (k := k) (S := S) (ss := ss)
      (by simp [Nested.resume, hterm]) (by simp [Nested.resume]) hv₁ hv₂ hfix₁ hfix₂ hres]
    cases p with
    | mk names fixed floats todo signals pending terminal =>
      dsimp only [Cursor.frame] at hpend hterm ⊢
      subst hpend hterm
      rfl
  have hchk : checkWithPhase slot ctx layout p
      (Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (syncWarpStmt :: S)] :: ss) (p.frame σ) = .ok () := by
    simp [checkWithPhase, hcut]
  have hwalk : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) =
      .ok (p.frame σ, Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (syncWarpStmt :: S)] :: ss) := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, bind, Except.bind]
    have hstop' : Unroll.stop p.signals (Statement.loop [i₁] `T.serial
        [Argument.pos (Value.integer ↑v₁), Argument.pos (Value.integer ↑(v₁ + 1))]
        [Unroll.unit i₂ v₂ (syncWarpStmt :: S)]) = Bool.true := hstop
    change (CursorWhile.walkSWith ctx p.signals (checkWithPhase slot ctx layout p) lib
      (CursorWhile.walkWhile ctx p.signals (checkWithPhase slot ctx layout p) lib fuel) none none
      (Statement.loop [i₁] `T.serial [Argument.pos (Value.integer ↑v₁), Argument.pos (Value.integer ↑(v₁ + 1))]
        [Unroll.unit i₂ v₂ (syncWarpStmt :: S)]) (ss ++ []) _).run (p.frame σ) = _
    simp only [CursorWhile.walkSWith, hstop', ↓reduceIte, List.append_nil]
    have hchk' : checkWithPhase slot ctx layout p (Statement.loop [i₁] `T.serial
        [Argument.pos (Value.integer ↑v₁), Argument.pos (Value.integer ↑(v₁ + 1))]
        [Unroll.unit i₂ v₂ (syncWarpStmt :: S)] :: ss) (p.frame σ) = .ok () := hchk
    simpa [Walk.leaf, Unroll.unit] using congrArg (·.map fun _ => (p.frame σ, Unroll.unit i₁ v₁ [Unroll.unit i₂ v₂ (syncWarpStmt :: S)] :: ss)) hchk'
  show ((walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = _
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

/-- `while (True)` round `programWithPhase` step (K28 `DC:285` `T.warp_any` shape): with `fuel + 1`,
`CursorWhile.walkWhile` peels one round, executes the shared-exchange write `.assign dst val`,
stops at `T.sync_warp()`, and emits `WarpSyncCut.half` with the remaining round body followed by
the loop statement. -/
theorem programWithPhase_walk_while_true_assign_sync_warp {slot : UnifiedLaunch.CutSlot}
    {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat}
    {lib : Ops.Library} {p : Cursor} {dst : Place} {val : Value} {S ss : List Statement}
    {σ : DistState} {f₁ : Expr.Frame} {ev : Next (Except String Cursor)}
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (htodo : p.todo = .whileLoop (.boolean Bool.true) (.assign dst val :: syncWarpStmt :: S) :: ss)
    (hstopW : Unroll.stop p.signals (.assign dst val) = Bool.false)
    (hctrlW : CursorWhile.hasStopOrCtrl p.signals [.assign dst val] = Bool.false)
    (hstep : (stmtFx ctx (.assign dst val) lib).run (p.frame σ) = .ok f₁)
    (hres : (Cursor.start f₁
        (S ++ [.whileLoop (.boolean Bool.true) (.assign dst val :: syncWarpStmt :: S)] ++ ss)
        p.signals).resolveWarpBarrier slot.named syncWarpStmt ctx.agent = .ok ev) :
    let loopStmt := Statement.whileLoop (.boolean Bool.true) (.assign dst val :: syncWarpStmt :: S)
    (walkWithPhase slot ctx layout (fuel + 1) p lib).run (p.frame σ) =
        .ok (f₁, syncWarpStmt :: (S ++ loopStmt :: ss)) ∧
      (programWithPhase slot ctx layout (fuel + 1) lib).next (.ok p) σ = ev := by
  intro loopStmt
  have hstop : Unroll.stop p.signals syncWarpStmt = Bool.true := by
    simp [Unroll.stop, syncWarpStmt, Cursor.site]
  have hbodyStop : CursorWhile.hasStopOrCtrl p.signals (.assign dst val :: syncWarpStmt :: S) = Bool.true := by
    simp [CursorWhile.hasStopOrCtrl, Macro.anyNestedList, Macro.anyNested, syncWarpStmt,
      show Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true from hstop]
  have hcut : cutInWithPhase slot ctx layout
      (Nested.resume p (syncWarpStmt :: (S ++ loopStmt :: ss))) f₁ = .ok ev := by
    rw [cutInWithPhase_sync_warp slot ctx layout
      (Nested.resume p (syncWarpStmt :: (S ++ loopStmt :: ss))) f₁
      (ss := S ++ loopStmt :: ss) (by simp [Nested.resume, hterm]) (by simp [Nested.resume])]
    simpa [loopStmt, List.append_assoc] using hres
  have hchk : checkWithPhase slot ctx layout p (syncWarpStmt :: (S ++ loopStmt :: ss)) f₁ = .ok () := by
    simp [checkWithPhase, hcut]
  have hwalk : (walkWithPhase slot ctx layout (fuel + 1) p lib).run (p.frame σ) =
      .ok (f₁, syncWarpStmt :: (S ++ loopStmt :: ss)) := by
    simp only [walkWithPhase, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok,
      CursorWhile.walkL, CursorWhile.walkLWith, CursorWhile.walkSWith, bind, Except.bind]
    rw [if_pos hbodyStop]
    simp only [CursorWhile.walkWhile, Walk.cond, Expr.eval, pure, Except.pure, bind, Except.bind,
      CursorWhile.walkLWith, CursorWhile.walkSWith,
      hstopW, hctrlW, Bool.false_eq_true, ↓reduceIte, Walk.seq, hstep,
      syncWarpStmt, show Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true from hstop,
      Walk.leaf, List.append_nil]
    have hchk' : checkWithPhase slot ctx layout p
        (Statement.invoke `T.sync_warp [] :: (S ++ Statement.whileLoop (Value.boolean Bool.true)
          (Statement.assign dst val :: Statement.invoke `T.sync_warp [] :: S) :: ss)) f₁ = .ok () := hchk
    simp [hchk', loopStmt, syncWarpStmt]
  refine ⟨hwalk, ?_⟩
  show ((walkWithPhase slot ctx layout (fuel + 1) p lib).run (p.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = ev
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

/-- Post-barrier `programWithPhase` completion: when `walkWithPhase` drains `p.todo` to `[]` with
final frame `f₁`, `programWithPhase.next (.ok p) σ = .finish`. -/
theorem programWithPhase_next_finish_of_walk {slot : UnifiedLaunch.CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {σ : DistState} {f₁ : Expr.Frame}
    (hterm : p.terminal = none)
    (hwalk : (walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) = .ok (f₁, [])) :
    (programWithPhase slot ctx layout fuel lib).next (.ok p) σ = .finish := by
  have hcut : cutInWithPhase slot ctx layout (Nested.resume p []) f₁ = .ok .finish := by
    cases p with
    | mk names fixed floats todo signals pending terminal =>
      dsimp only at hterm
      subst hterm
      rw [cutInWithPhase]
      simp [Nested.resume, UnifiedLaunch.cutAfterWith, Cursor.rest]
  show ((walkWithPhase slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWithPhase slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = .finish
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

/-! ## 7. Write–read happens-before (`Dist.HB` via `RoundEdge`) and barrier blocking (`Dist.step`) -/

/-- CTA-scoped release/acquire `WarpSyncCut` events pair for any two lanes of the same CTA on
any shared exchange address (`sharedExchangeAddr`). -/
theorem sharedExchange_modePairs (reach : ShmemReach) (c : Cta) (sites bound w i occ l₀ l₁ : Nat) :
    Mode.Pairs reach (sharedExchangeAddr c sites bound w i occ l₀)
      (.thread c w l₀) (.thread c w l₁) (.atomic .cta .release) (.atomic .cta .acquire) := by
  refine ⟨rfl, rfl, ?_, ?_⟩ <;> exact ⟨by simp [Agent.cta?], rfl⟩

/-- **Write–read ordering (`Dist.HB` via `RoundEdge`):**
In any history `h` where lane `l₀` executes its pre-barrier write segment (`iw`), fires its
round-`(r + 1)` `WarpSyncCut` release bump (`ib`), all 32 warp members arrive by `jw`, lane `l₁`
fires its round-`(r + 1)` `WarpSyncCut` acquire wait (`jw`), and lane `l₁` executes its
post-barrier read segment (`ir`), lane `l₀`'s write happens-before lane `l₁`'s read on
`sharedExchangeAddr c sites bound w i occ l₀`. -/
theorem sharedExchange_write_read_hb {P : Type} {l : Dist.Launch P} {h : Dist.History}
    {named : List Nat} {c : Cta} {sites bound w i occ l₀ l₁ r iw ib jw ir : Nat}
    {members : List Agent} {xw xr : Occurrence}
    (hrost : l.roster (WarpSyncCut.phaseObject named c w) = some members)
    (hnodup : members.Nodup)
    (hlen : members.length = WarpSyncCut.width)
    (h0 : .thread c w l₀ ∈ members) (h1 : .thread c w l₁ ∈ members)
    (hinit : l.initialCount (WarpSyncCut.phaseObject named c w) = 0)
    (hlt1 : iw < ib) (hlt2 : ib < jw) (hlt3 : jw < ir)
    (hxw : h[iw]? = some xw) (hpw : xw.program? = some (.thread c w l₀))
    (hbump : h[ib]? = some (.issued (.thread c w l₀)
      ⟨.thread c w l₀, WarpSyncCut.half named c w (2 * r), .noValue⟩))
    (hwait : h[jw]? = some (.issued (.thread c w l₁)
      ⟨.thread c w l₁, WarpSyncCut.half named c w (2 * r + 1), .noValue⟩))
    (hxr : h[ir]? = some xr) (hpr : xr.program? = some (.thread c w l₁))
    (honly : ∀ x ∈ h.take jw, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
      bump.counter = WarpSyncCut.phaseObject named c w →
      ae.1 ∈ members ∧ ae.2 = .bump ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩)
    (harr_a : ((h.take (ib + 1)).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = .thread c w l₀ ∧
        ae.2.bump? = some ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩)) = r + 1)
    (harr_all : ∀ who ∈ members, r + 1 ≤ ((h.take jw).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧
        ae.2.bump? = some ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩))) :
    Dist.HB l h (sharedExchangeAddr c sites bound w i occ l₀) iw ir := by
  have hev_even : WarpSyncCut.half named c w (2 * r) =
      .bump ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩ := by
    simp [WarpSyncCut.half]
  have hev_odd : WarpSyncCut.half named c w (2 * r + 1) =
      .wait (WarpSyncCut.phaseObject named c w) .ge ((r + 1) * members.length) (.atomic .cta .acquire) := by
    have hd : (2 * r + 1) / 2 = r := by omega
    simp [WarpSyncCut.half, hd, hlen]
  have hb1 : Dist.DirectHB l h (sharedExchangeAddr c sites bound w i occ l₀) iw ib :=
    ⟨xw, .issued (.thread c w l₀) ⟨.thread c w l₀, WarpSyncCut.half named c w (2 * r), .noValue⟩,
      hxw, hbump, hlt1, Or.inl ⟨.thread c w l₀, hpw, rfl⟩⟩
  have hround : Dist.RoundEdge l h (sharedExchangeAddr c sites bound w i occ l₀) ib jw := by
    refine ⟨WarpSyncCut.phaseObject named c w, .thread c w l₀, .thread c w l₁,
      .atomic .cta .release, .atomic .cta .acquire, members, r + 1,
      ?_, hrost, hnodup, h0, h1, hinit, Nat.succ_pos r, hlt2, ?_, ?_, honly, ⟨harr_a, harr_all⟩,
      sharedExchange_modePairs l.reach c sites bound w i occ l₀ l₁⟩
    · simp [WarpSyncCut.phaseObject]
    · simp [hbump, Occurrence.event?, hev_even]
    · simp [hwait, Occurrence.event?, hev_odd]
  have hb2 : Dist.DirectHB l h (sharedExchangeAddr c sites bound w i occ l₀) ib jw :=
    ⟨.issued (.thread c w l₀) ⟨.thread c w l₀, WarpSyncCut.half named c w (2 * r), .noValue⟩,
      .issued (.thread c w l₁) ⟨.thread c w l₁, WarpSyncCut.half named c w (2 * r + 1), .noValue⟩,
      hbump, hwait, hlt2, Or.inr (Or.inl hround)⟩
  have hb3 : Dist.DirectHB l h (sharedExchangeAddr c sites bound w i occ l₀) jw ir :=
    ⟨.issued (.thread c w l₁) ⟨.thread c w l₁, WarpSyncCut.half named c w (2 * r + 1), .noValue⟩,
      xr, hwait, hxr, hlt3, Or.inl ⟨.thread c w l₁, rfl, hpr⟩⟩
  exact Dist.HB.trans (.single hb1) (Dist.HB.trans (.single hb2) (.single hb3))

/-- **No `Dist.DataRace` witness at `(iw, ir)`:** any pre-barrier write (`iw`) and post-barrier
read (`ir`) separated by a complete `WarpSyncCut` round cannot form the `(iw, ir)` witness of
`Dist.DataRace` on `sharedExchangeAddr c sites bound w i occ l₀` (replaces double-negation lemma
per `#3024` review `8146400411` FIX 2). -/
theorem sharedExchange_write_read_not_dataRace_witness {P : Type} {l : Dist.Launch P} {h : Dist.History}
    {named : List Nat} {c : Cta} {sites bound w i occ l₀ l₁ r iw ib jw ir : Nat}
    {members : List Agent} {xw xr : Occurrence}
    (hrost : l.roster (WarpSyncCut.phaseObject named c w) = some members)
    (hnodup : members.Nodup)
    (hlen : members.length = WarpSyncCut.width)
    (h0 : .thread c w l₀ ∈ members) (h1 : .thread c w l₁ ∈ members)
    (hinit : l.initialCount (WarpSyncCut.phaseObject named c w) = 0)
    (hlt1 : iw < ib) (hlt2 : ib < jw) (hlt3 : jw < ir)
    (hxw : h[iw]? = some xw) (hpw : xw.program? = some (.thread c w l₀))
    (hbump : h[ib]? = some (.issued (.thread c w l₀)
      ⟨.thread c w l₀, WarpSyncCut.half named c w (2 * r), .noValue⟩))
    (hwait : h[jw]? = some (.issued (.thread c w l₁)
      ⟨.thread c w l₁, WarpSyncCut.half named c w (2 * r + 1), .noValue⟩))
    (hxr : h[ir]? = some xr) (hpr : xr.program? = some (.thread c w l₁))
    (honly : ∀ x ∈ h.take jw, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
      bump.counter = WarpSyncCut.phaseObject named c w →
      ae.1 ∈ members ∧ ae.2 = .bump ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩)
    (harr_a : ((h.take (ib + 1)).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = .thread c w l₀ ∧
        ae.2.bump? = some ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩)) = r + 1)
    (harr_all : ∀ who ∈ members, r + 1 ≤ ((h.take jw).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧
        ae.2.bump? = some ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩))) :
    ¬ ∃ k k' m m',
      iw < ir ∧ h[iw]? = some xw ∧ h[ir]? = some xr ∧
      xw.access (sharedExchangeAddr c sites bound w i occ l₀) k m ∧
      xr.access (sharedExchangeAddr c sites bound w i occ l₀) k' m' ∧
      (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor xw.owner xr.owner m m' ∧
      ¬ Dist.HB l h (sharedExchangeAddr c sites bound w i occ l₀) iw ir := by
  rintro ⟨_, _, _, _, _, _, _, _, _, _, _, hnoHB⟩
  exact hnoHB (sharedExchange_write_read_hb hrost hnodup hlen h0 h1 hinit hlt1 hlt2 hlt3
    hxw hpw hbump hwait hxr hpr honly harr_a harr_all)

/-- **Literal `¬ Dist.DataRace l h` on a single-round warp-exchange history:**
Given any launch `l` with the 32-lane warp-`w` roster on `WarpSyncCut.phaseObject named c w` and
initial count `0`, and any 36-entry history
`xw :: ((List.range 32).map bump ++ [xpre, wait(l₁), xr])` where:
- `xw` is lane `l₀`'s pre-barrier write segment accessing only addresses whose space is either
  `.local c (w * 32 + l₀)` or equal to `sharedExchangeAddr c sites bound w i occ l₀`,
- `xpre` is an empty segment (`reads = ∅`, `writes = ∅`),
- `xr` is lane `l₁`'s post-barrier read segment (`l₁ ≠ l₀`) accessing only addresses whose space is
  either `.local c (w * 32 + l₁)` or equal to `sharedExchangeAddr c sites bound w i occ l₀`,
then **`¬ Dist.DataRace l h`** holds literally on `VeriTile.Dist.DataRace`! -/
theorem sharedExchange_single_round_no_dataRace {P : Type} {l : Dist.Launch P}
    {named : List Nat} {c : Cta} {sites bound w i occ l₀ l₁ : Nat}
    {r0 w0 r1 w1 : Set Addr}
    (hl₀ : l₀ < 32) (hl₁ : l₁ < 32) (hne : l₀ ≠ l₁)
    (hrost : l.roster (WarpSyncCut.phaseObject named c w) =
      some ((List.range 32).map (fun j => Agent.thread c w j)))
    (hinit : l.initialCount (WarpSyncCut.phaseObject named c w) = 0)
    (hacc0 : ∀ p ∈ r0 ∪ w0,
      p.space = .local c (w * 32 + l₀) ∨ p = sharedExchangeAddr c sites bound w i occ l₀)
    (hacc1 : ∀ p ∈ r1 ∪ w1,
      p.space = .local c (w * 32 + l₁) ∨ p = sharedExchangeAddr c sites bound w i occ l₀) :
    let xw : Occurrence := .segment (.thread c w l₀) r0 w0
    let bump : Nat → Occurrence := fun j =>
      .issued (.thread c w j) ⟨.thread c w j, WarpSyncCut.half named c w 0, .noValue⟩
    let xpre : Occurrence := .segment (.thread c w l₁) ∅ ∅
    let xwait : Occurrence :=
      .issued (.thread c w l₁) ⟨.thread c w l₁, WarpSyncCut.half named c w 1, .noValue⟩
    let xr : Occurrence := .segment (.thread c w l₁) r1 w1
    let h : Dist.History := xw :: ((List.range 32).map bump ++ [xpre, xwait, xr])
    ¬ Dist.DataRace l h := by
  intro xw bump xpre xwait xr h
  have hlenH : h.length = 36 := by simp [h]
  have hnoAccBump : ∀ j p k m, ¬ (bump j).access p k m := by
    intro j p k m ha
    simp [bump, Occurrence.access, WarpSyncCut.half, Event.accesses, Bump.accesses,
      WarpSyncCut.phaseObject] at ha
  have hnoAccPre : ∀ p k m, ¬ xpre.access p k m := by
    intro p k m ha
    cases k <;> cases m <;> simp [xpre, Occurrence.access] at ha
  have hnoAccWait : ∀ p k m, ¬ xwait.access p k m := by
    intro p k m ha
    simp [xwait, Occurrence.access, WarpSyncCut.half, Event.accesses,
      WarpSyncCut.phaseObject] at ha
  have hOnly0Or35 : ∀ idx x p k m, h[idx]? = some x → x.access p k m →
      (idx = 0 ∧ x = xw) ∨ (idx = 35 ∧ x = xr) := by
    intro idx x p k m hget ha
    have hlt : idx < 36 := by
      rw [← hlenH]; exact (List.getElem?_eq_some_iff.mp hget).1
    cases idx with
    | zero =>
      simp only [h, List.getElem?_cons_zero, Option.some.injEq] at hget
      exact Or.inl ⟨rfl, hget.symm⟩
    | succ idx' =>
      simp only [h, List.getElem?_cons_succ] at hget
      by_cases h32 : idx' < 32
      · have hlenB : ((List.range 32).map bump).length = 32 := by simp
        rw [List.getElem?_append_left (by omega), List.getElem?_map, List.getElem?_range h32] at hget
        simp only [Option.map_some, Option.some.injEq] at hget
        subst hget
        exact absurd ha (hnoAccBump idx' p k m)
      · have hlenB : ((List.range 32).map bump).length = 32 := by simp
        rw [List.getElem?_append_right (by omega), hlenB] at hget
        have hrem : idx' - 32 = 0 ∨ idx' - 32 = 1 ∨ idx' - 32 = 2 := by omega
        rcases hrem with h0 | h1 | h2
        · rw [h0] at hget; simp at hget; subst hget; exact absurd ha (hnoAccPre p k m)
        · rw [h1] at hget; simp at hget; subst hget; exact absurd ha (hnoAccWait p k m)
        · rw [h2] at hget; simp at hget; subst hget; exact Or.inr ⟨by omega, rfl⟩
  rintro ⟨i', j', x, y, p, k, k', m, m', hij, hxi, hyj, hax, hay, _, _, hnoHB⟩
  rcases hOnly0Or35 i' x p k m hxi hax with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · rcases hOnly0Or35 j' y p k' m' hyj hay with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact Nat.lt_irrefl 0 hij
    · have hp0 : p ∈ r0 ∪ w0 := by
        cases k <;> cases m <;> simp [xw, Occurrence.access] at hax <;> simp [hax]
      have hp1 : p ∈ r1 ∪ w1 := by
        cases k' <;> cases m' <;> simp [xr, Occurrence.access] at hay <;> simp [hay]
      have hpEq : p = sharedExchangeAddr c sites bound w i occ l₀ := by
        rcases hacc0 p hp0 with hsp0 | hEq0
        · rcases hacc1 p hp1 with hsp1 | hEq1
          · exfalso
            have hEqSp : Space.local c (w * 32 + l₀) = Space.local c (w * 32 + l₁) :=
              hsp0.symm.trans hsp1
            injection hEqSp with _ htid
            omega
          · exact hEq1
        · exact hEq0
      subst hpEq
      have hmembers : ((List.range 32).map (fun j => Agent.thread c w j)).Nodup := by
        refine List.Nodup.map ?_ List.nodup_range
        intro a b hab; injection hab
      have hlenM : ((List.range 32).map (fun j => Agent.thread c w j)).length = WarpSyncCut.width := by
        simp [WarpSyncCut.width]
      have h0M : Agent.thread c w l₀ ∈ (List.range 32).map (fun j => Agent.thread c w j) :=
        List.mem_map.mpr ⟨l₀, List.mem_range.mpr hl₀, rfl⟩
      have h1M : Agent.thread c w l₁ ∈ (List.range 32).map (fun j => Agent.thread c w j) :=
        List.mem_map.mpr ⟨l₁, List.mem_range.mpr hl₁, rfl⟩
      have hbump : h[l₀ + 1]? = some (bump l₀) := by
        simp only [h, List.getElem?_cons_succ]
        rw [List.getElem?_append_left (by simp; omega), List.getElem?_map, List.getElem?_range hl₀]
        rfl
      have hwait : h[34]? = some xwait := by
        have hlenB : ((List.range 32).map bump).length = 32 := by simp
        simp only [h, List.getElem?_cons_succ]
        rw [List.getElem?_append_right (by omega), hlenB]
        rfl
      have hxr : h[35]? = some xr := by
        have hlenB : ((List.range 32).map bump).length = 32 := by simp
        simp only [h, List.getElem?_cons_succ]
        rw [List.getElem?_append_right (by omega), hlenB]
        rfl
      have htake34 : h.take 34 = xw :: ((List.range 32).map bump ++ [xpre]) := by
        have hlenB : ((List.range 32).map bump).length = 32 := by simp
        simp only [h, List.take_succ_cons]
        simp [List.take_append, hlenB]
      have honly : ∀ z ∈ h.take 34, ∀ ae ∈ z.event?, ∀ b ∈ ae.2.bump?,
          b.counter = WarpSyncCut.phaseObject named c w →
          ae.1 ∈ (List.range 32).map (fun j => Agent.thread c w j) ∧
            ae.2 = .bump ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩ := by
        rw [htake34]
        intro z hz ae hae b _ _
        rcases List.mem_cons.mp hz with rfl | hz'
        · simp [xw, Occurrence.event?] at hae
        · rcases List.mem_append.mp hz' with hzB | hzP
          · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hzB
            simp only [bump, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
            subst hae
            exact ⟨List.mem_map.mpr ⟨j, hj, rfl⟩, rfl⟩
          · simp only [List.mem_singleton] at hzP; subst hzP
            simp [xpre, Occurrence.event?] at hae
      have htakeBump : h.take (l₀ + 2) = xw :: (List.range (l₀ + 1)).map bump := by
        simp only [h, List.take_succ_cons]
        rw [List.take_append_of_le_length (by simp; omega), ← List.map_take, List.take_range,
          Nat.min_eq_left (by omega)]
      have harr_a : ((h.take (l₀ + 2)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = .thread c w l₀ ∧
            ae.2.bump? = some ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩)) = 1 := by
        rw [htakeBump]
        have hxwEv : xw.event? = none := rfl
        simp only [List.filterMap_cons, hxwEv, List.range_succ, List.map_append,
          List.map_singleton, List.filterMap_append, List.countP_append]
        have hzero : (((List.range l₀).map bump).filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = .thread c w l₀ ∧
              ae.2.bump? = some ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩)) = 0 := by
          rw [List.countP_eq_zero]
          intro ae hae
          obtain ⟨z, hz, hze⟩ := List.mem_filterMap.mp hae
          obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hz
          simp only [bump, Occurrence.event?, Option.some.injEq] at hze
          subst hze
          have hjl : j < l₀ := List.mem_range.mp hj
          simp only [decide_eq_true_eq, not_and]
          intro heq _; injection heq with _ _ hjlEq; omega
        rw [hzero]
        simp [bump, Occurrence.event?, WarpSyncCut.half, Event.bump?, WarpSyncCut.phaseObject]
      have harr_all : ∀ who ∈ (List.range 32).map (fun j => Agent.thread c w j),
          1 ≤ ((h.take 34).filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = who ∧
              ae.2.bump? = some ⟨WarpSyncCut.phaseObject named c w, .add, 1, .atomic .cta .release⟩)) := by
        rw [htake34]
        intro who hwho
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hwho
        have hmem : (.thread c w j, WarpSyncCut.half named c w 0) ∈
            ((xw :: ((List.range 32).map bump ++ [xpre])).filterMap Occurrence.event?) := by
          simp only [List.filterMap_cons, xw, Occurrence.event?]
          exact List.mem_filterMap.mpr
            ⟨bump j, List.mem_append_left _ (List.mem_map.mpr ⟨j, hj, rfl⟩), rfl⟩
        exact List.countP_pos_iff.mpr ⟨_, hmem, by simp [WarpSyncCut.half, Event.bump?]⟩
      exact hnoHB (sharedExchange_write_read_hb (r := 0) hrost hmembers hlenM h0M h1M hinit
        (by omega) (by omega) (by decide) rfl rfl hbump hwait hxr rfl honly harr_a harr_all)
  · rcases hOnly0Or35 j' y p k' m' hyj hay with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · omega
    · exact Nat.lt_irrefl 35 hij

/-- **Model-level barrier blocking (`Dist.step`):** a thread waiting on the odd half
(`WarpSyncCut.half named c w (2 * r + 1)`) of `T.sync_warp()` cannot execute a `Dist.step` while
fewer than `(r + 1) * 32` arrivals have been recorded on `WarpSyncCut.phaseObject named c w`. -/
theorem sharedExchange_barrier_blocks_before_quorum {P : Type} {l : Dist.Launch P}
    {s : Dist.Config P} {named : List Nat} {c : Cta} {w lane r : Nat}
    {k : List (Option VeriTile.Triton.MemCell) → P}
    (hpc : s.pc (.thread c w lane) =
      some (.waiting ⟨.thread c w lane, WarpSyncCut.half named c w (2 * r + 1), .noValue⟩ [] k))
    (hlt : Counter.value l.initialCount s.trace (WarpSyncCut.phaseObject named c w) <
      (r + 1) * WarpSyncCut.width) :
    ¬ ∃ u, Dist.step l s (.agent (.thread c w lane)) u := by
  rintro ⟨u, hstep⟩
  cases hstep with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | fire atPC _ events =>
    rw [hpc] at atPC
    injection atPC with hwaitEq
    injection hwaitEq with hh _ _
    subst hh
    cases events with
    | cons _ _ _ fire _ =>
      have hm : (2 * r + 1) % 2 ≠ 0 := by omega
      have hd : (2 * r + 1) / 2 = r := by omega
      simp only [WarpSyncCut.half, hm, ↓reduceIte, hd] at fire
      cases fire with
      | wait _ _ _ _ _ _ hread enabled =>
        simp only [Machine.count?, WarpSyncCut.phaseObject] at hread
        injection hread with hold
        subst hold
        simp only [Cmp.holds] at enabled
        simp only [WarpSyncCut.phaseObject] at hlt
        omega

end WarpShuffleShared
end VeriTile.TileLang.Scale
