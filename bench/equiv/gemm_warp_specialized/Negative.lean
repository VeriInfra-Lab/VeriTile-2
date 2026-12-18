import bench.equiv.gemm_warp_specialized.Equiv

/-! # V3.5 (`#253`): Negative Example — Upstream Parity `(ko // num_stages) % num_stages`

Models and analyzes the pinned TileLang upstream warp-specialized GEMM parity expression
(`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`,
`examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py`, lines 13, 30, 43):
- Consumer full-barrier wait (line 43): `parity=(ko // num_stages) % num_stages`
- Producer empty-barrier wait (line 30): `parity=((ko // num_stages) % num_stages) ^ 1`

Proves:
1. **Why `num_stages = 2` silently masks the latent defect (`upstream_parity_coincides_stage2`):**
   at `num_stages = 2`, `(ko / 2) % 2` coincides identically with `(ko / 2) % 2`.
2. **Exact signed S2 (`A19`, `TileLangSync.underReading`) characterization
   (`upstream_s2_rejected_of_ne_two`, `upstream_s2_accepted_iff_stage2`):**
   the upstream parity expressions are accepted by signed `TileLangSync.underReading` for all
   iterations `ko` **if and only if** `num_stages = 2`. For `num_stages = 1`, `ko = 1` fails
   (`parity = 0 ≠ (1 + 1) % 2` / `0 ^ 1 = 1 ≠ 2 % 2`); for every `num_stages ≥ 3`,
   `ko = 2 * num_stages` produces parity operand `2 ∉ {0, 1}` (rejected by A19 / `#1298 Q1 (b)`).
3. **`#1298` `MbarrierRing` protocol trichotomy (`upstream_protocol_trichotomy`):**
   packages the three `#1298 Q1 (b)` results (PTX `lowBit` rejects every odd `num_stages`;
   `lowBit` admits even `num_stages` despite parity operands `≥ 2` outside A19; unsourced
   `exact` rejects every `num_stages ≠ 2`).
4. **Full S4 GEMM failure under PTX `lowBit` lowering (`upstreamOddLaunch`) for EVERY odd
   `num_stages` (`stages % 2 = 1`, `stages * stages < numK`):**
   - `upstreamOddLaunch_dataRace` / `upstreamOddLaunch_not_drf` / `upstreamOddLaunch_not_safe`:
     at `ko = stages * stages`, producer's premature `tmaA` write to `A_shared[0]` races with
     consumer's `T.gemm` read of `A_shared[0]` for iteration `stages * (stages - 1)` (concrete
     S4 `DataRace`, refuting `DRF` and `Safe`).
   - `upstreamOddLaunch_corrupted_complete` / `upstreamOddLaunch_not_equiv`:
     a complete schedule runs consumer iteration `ko = stages * stages` before producer loads it,
     reading stale tile `stages * (stages - 1)` from slot `0` and producing the exact corrupted
     output `matmulSpec - tileDot (stages^2) + tileDot (stages * (stages - 1))`, refuting
     `DistEquiv` against both `seqGemmLaunch` and `wsGemmLaunch`. -/

namespace VeriTile.Bench.Equiv.GemmWarpSpecialized

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Dist.MbarrierRing (uses uses_slot uses_succ slot_add_div)
open VeriTile.Dist.MbarrierRingS2 (emptySegment opProducerEmptyWait opConsumerFullWait)
open VeriTile.Equiv
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel)
open VeriTile.TileLang.Expr
open VeriTile.TileLang.Ops
open VeriTile.Bench.Equiv.GemmWarpSpecialized.Sequential
open VeriTile.Bench.Equiv.GemmWarpSpecialized.WarpSpecialized

namespace Negative

/-! ## 1. Upstream Parity Expressions & Signed S2 (`A19`) Exact Characterization -/

/-- Pinned upstream consumer parity operand (line 43): `(ko // num_stages) % num_stages`. -/
def upstreamFullParity (stages ko : Nat) : Nat := (ko / stages) % stages

/-- Pinned upstream producer parity operand (line 30): `((ko // num_stages) % num_stages) ^ 1`. -/
def upstreamEmptyParity (stages ko : Nat) : Nat := ((ko / stages) % stages) ^^^ 1

/-- S2 arguments for `opProducerEmptyWait` using the upstream parity expression. -/
def upstreamProdEmptyWaitArgs (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko : Nat) : TileLangSync.Args :=
  { cfg.prodEmptyWaitArgs by_ bx ko with parity := upstreamEmptyParity cfg.stages ko }

/-- S2 arguments for `opConsumerFullWait` using the upstream parity expression. -/
def upstreamConsFullWaitArgs (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko : Nat) : TileLangSync.Args :=
  { cfg.consFullWaitArgs by_ bx ko with parity := upstreamFullParity cfg.stages ko }

/-- At `num_stages = 2` (the hardcoded value on line 13 of the upstream example), the upstream
parity expressions coincide identically with `% 2`, so signed `TileLangSync.underReading` accepts
every iteration `ko` and produces the exact same S2 events as the repaired kernel. -/
theorem upstream_parity_coincides_stage2 (cfg : GemmConfig) (h2 : cfg.stages = 2)
    (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    upstreamProdEmptyWaitArgs cfg by_ bx ko = cfg.prodEmptyWaitArgs by_ bx ko ∧
    upstreamConsFullWaitArgs cfg by_ bx ko = cfg.consFullWaitArgs by_ bx ko ∧
    TileLangSync.underReading r opProducerEmptyWait (upstreamProdEmptyWaitArgs cfg by_ bx ko) =
      some (.events [cfg.prodEmptyWaitEvent by_ bx ko]) ∧
    TileLangSync.underReading r opConsumerFullWait (upstreamConsFullWaitArgs cfg by_ bx ko) =
      some (.events [cfg.consFullWaitEvent by_ bx ko]) := by
  have h1 : upstreamProdEmptyWaitArgs cfg by_ bx ko = cfg.prodEmptyWaitArgs by_ bx ko := by
    simp [upstreamProdEmptyWaitArgs, upstreamEmptyParity, GemmConfig.prodEmptyWaitArgs, h2]
  have h2' : upstreamConsFullWaitArgs cfg by_ bx ko = cfg.consFullWaitArgs by_ bx ko := by
    simp [upstreamConsFullWaitArgs, upstreamFullParity, GemmConfig.consFullWaitArgs, h2]
  exact ⟨h1, h2', h1 ▸ cfg.prodEmptyWait_underReading r by_ bx ko,
    h2' ▸ cfg.consFullWait_underReading r by_ bx ko⟩

/-- For **every** `num_stages ≠ 2` (both `num_stages = 1` and every `num_stages ≥ 3`), there is an
explicit iteration `ko` (`ko = 1` for `num_stages = 1`, `ko = 2 * num_stages` for `num_stages ≥ 3`)
where signed `TileLangSync.underReading` (`A19`) rejects **both** the consumer full wait and the
producer empty wait. -/
theorem upstream_s2_rejected_of_ne_two (cfg : GemmConfig) (hne : cfg.stages ≠ 2)
    (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    let ko := if cfg.stages = 1 then 1 else 2 * cfg.stages
    TileLangSync.underReading r opConsumerFullWait (upstreamConsFullWaitArgs cfg by_ bx ko) = none ∧
    TileLangSync.underReading r opProducerEmptyWait (upstreamProdEmptyWaitArgs cfg by_ bx ko) = none := by
  have hpos := cfg.stages_pos
  dsimp only
  split_ifs with h1
  · -- stages = 1, ko = 1: upstreamFullParity = 0 ≠ (2 + 1) % 2 = 1; upstreamEmptyParity = 1 ≠ (1 + 1) % 2 = 0
    constructor
    · apply TileLangSync.mbarrierWaitParity_parity
      simp [upstreamConsFullWaitArgs, upstreamFullParity, GemmConfig.consFullWaitArgs, h1]
    · apply TileLangSync.mbarrierWaitParity_parity
      simp [upstreamProdEmptyWaitArgs, upstreamEmptyParity, GemmConfig.prodEmptyWaitArgs, h1]
  · -- stages ≥ 3, ko = 2 * stages: upstreamFullParity = 2 ∉ {0, 1}, upstreamEmptyParity = 3 ∉ {0, 1}
    have hge3 : 3 ≤ cfg.stages := by omega
    have hdiv : 2 * cfg.stages / cfg.stages = 2 := Nat.mul_div_cancel 2 hpos
    have hmod : 2 % cfg.stages = 2 := Nat.mod_eq_of_lt (by omega)
    constructor
    · apply TileLangSync.mbarrierWaitParity_parity
      simp only [upstreamConsFullWaitArgs, upstreamFullParity, GemmConfig.consFullWaitArgs,
        hdiv, hmod]
      omega
    · apply TileLangSync.mbarrierWaitParity_parity
      simp only [upstreamProdEmptyWaitArgs, upstreamEmptyParity, GemmConfig.prodEmptyWaitArgs,
        hdiv, hmod]
      have hx : (2 ^^^ 1 : Nat) = 3 := by decide
      rw [hx]; omega

/-- Exact S2 (`A19`) iff characterization: the upstream parity expressions are accepted by signed
`TileLangSync.underReading` across all `ko` **if and only if** `num_stages = 2`. -/
theorem upstream_s2_accepted_iff_stage2 (cfg : GemmConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (∀ ko,
      (TileLangSync.underReading r opConsumerFullWait (upstreamConsFullWaitArgs cfg by_ bx ko)).isSome ∧
      (TileLangSync.underReading r opProducerEmptyWait (upstreamProdEmptyWaitArgs cfg by_ bx ko)).isSome) ↔
    cfg.stages = 2 := by
  constructor
  · intro hall
    by_contra hne
    obtain ⟨hC, _⟩ := upstream_s2_rejected_of_ne_two cfg hne r by_ bx
    have hc := (hall (if cfg.stages = 1 then 1 else 2 * cfg.stages)).1
    rw [hC] at hc
    cases hc
  · intro h2 ko
    obtain ⟨_, _, hP, hC⟩ := upstream_parity_coincides_stage2 cfg h2 r by_ bx ko
    simp [hP, hC]

/-! ## 2. `#1298` `MbarrierRing` Protocol Trichotomy -/

/-- Exact `#1298 Q1 (b)` protocol trichotomy for upstream `(ko // stages) % stages`:
1. Under PTX ISA 9.5 `Reading.lowBit` (the documented CUDA lowering), every odd `stages` fails
   (`¬ NoPrematureRead`) once `stages * stages < numK`.
2. Under `Reading.lowBit` and even `stages`, bit 0 agrees with `% 2`, so the protocol is safe
   (even though for even `stages ≥ 4` the operand takes values `≥ 2`, outside signed A19).
3. Under `Reading.exact` (**unsourced**, per `#1298 Q1 (b)`), every `stages ≠ 2` fails once
   `2 * stages < numK`. -/
theorem upstream_protocol_trichotomy (ns : Nat) (hns : 0 < ns) (n : Nat) :
    (ns % 2 = 1 → ns * ns < n →
      ∃ s, (MbarrierRing.upstream ns hns n .lowBit).Reachable s ∧
        ¬ (MbarrierRing.upstream ns hns n .lowBit).NoPrematureRead s) ∧
    (2 ∣ ns → ∀ s, (MbarrierRing.upstream ns hns n .lowBit).Reachable s →
      (MbarrierRing.upstream ns hns n .lowBit).NoPrematureRead s ∧
      (MbarrierRing.upstream ns hns n .lowBit).NoPrematureOverwrite s) ∧
    (ns ≠ 2 → 2 * ns < n →
      ∃ s, (MbarrierRing.upstream ns hns n .exact).Reachable s ∧
        ¬ (MbarrierRing.upstream ns hns n .exact).NoPrematureRead s) :=
  ⟨fun hodd hn => MbarrierRing.upstream_lowBit_odd_rejected ns hns hodd n hn,
   fun heven _ h => MbarrierRing.upstream_lowBit_even_safe ns hns heven n h,
   fun hne hn => MbarrierRing.upstream_exact_rejected ns hns hne n hn⟩

/-! ## 3. Full S4 GEMM Failure (`upstreamOddLaunch`) for Every Odd `num_stages` Under PTX `lowBit` -/

/-- Producer empty-wait threshold under PTX `lowBit` lowering of `((ko // stages) % stages) ^ 1`
for odd `stages`: at lap `ko = stages * stages`, `((stages^2 / stages) % stages) ^ 1 = 0 ^ 1 = 1`,
so PTX `lowBit` passes on any **even** completed-phase count — already satisfied at
`stages - 1` completed phases! -/
def upstreamOddEmptyThreshold (cfg : GemmConfig) (ko : Nat) : Nat :=
  if ko = cfg.stages * cfg.stages then (cfg.stages - 1) * cfg.emptyWeight
  else (ko / cfg.stages) * cfg.emptyWeight

/-- Consumer full-wait threshold under PTX `lowBit` lowering of `(ko // stages) % stages`
for odd `stages`: at lap `ko = stages * stages`, `(stages^2 / stages) % stages = 0`,
so PTX `lowBit` passes on any **odd** completed-phase count — already satisfied at
`stages` completed phases (before the producer has even started iteration `stages^2`)! -/
def upstreamOddFullThreshold (cfg : GemmConfig) (ko : Nat) : Nat :=
  if ko = cfg.stages * cfg.stages then cfg.stages * cfg.fullWeight
  else (ko / cfg.stages + 1) * cfg.fullWeight

/-- Producer empty-wait emission of `upstreamOddLaunch`. -/
def upstreamOddProdEmptyWaitEm (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko : Nat) : Emission :=
  ⟨cfg.prodWaitThread by_ bx,
    .wait (.word (cfg.emptyBar by_ bx (cfg.slot ko))) .ge (upstreamOddEmptyThreshold cfg ko)
      (.atomic .cta .acquire),
    .noValue⟩

/-- Producer TMA A emission of `upstreamOddLaunch`. -/
def upstreamOddProdTmaAEm (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko : Nat) : Emission :=
  ⟨cfg.prodActor by_ bx, .initiate (cfg.tmaATransfer by_ bx ko), .noValue⟩

/-- Producer TMA B emission of `upstreamOddLaunch`. -/
def upstreamOddProdTmaBEm (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko : Nat) : Emission :=
  ⟨cfg.prodActor by_ bx, .initiate (cfg.tmaBTransfer by_ bx ko), .noValue⟩

/-- Producer full-arrive emission of `upstreamOddLaunch`. -/
def upstreamOddProdFullArriveEm (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko : Nat) : Emission :=
  ⟨cfg.prodWaitThread by_ bx, cfg.prodFullArriveEvent by_ bx ko, .noValue⟩

/-- Consumer full-wait emission of `upstreamOddLaunch`. -/
def upstreamOddConsFullWaitEm (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko : Nat) : Emission :=
  ⟨cfg.consWaitThread by_ bx,
    .wait (.word (cfg.fullBar by_ bx (cfg.slot ko))) .ge (upstreamOddFullThreshold cfg ko)
      (.atomic .cta .acquire),
    .noValue⟩

/-- Consumer empty-arrive emission of `upstreamOddLaunch`. -/
def upstreamOddConsEmptyArriveEm (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko : Nat) : Emission :=
  ⟨cfg.consWaitThread by_ bx, cfg.consEmptyArriveEvent by_ bx ko, .noValue⟩

/-- Producer program of `upstreamOddLaunch`. -/
def upstreamOddProdProgram (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    AgentProgram WsPC where
  segment _ := emptySegment (cfg.prodActor by_ bx)
  next pc _ :=
    match pc with
    | .prodWait ko =>
      if ko < cfg.numK then
        .emitGroup (upstreamOddProdEmptyWaitEm cfg by_ bx ko) [] (fun _ => .prodIssueA ko)
      else .finish
    | .prodIssueA ko =>
      .emitGroup (upstreamOddProdTmaAEm cfg by_ bx ko) [] (fun _ => .prodIssueB ko)
    | .prodIssueB ko =>
      .emitGroup (upstreamOddProdTmaBEm cfg by_ bx ko) [] (fun _ => .prodArrive ko)
    | .prodArrive ko =>
      .emitGroup (upstreamOddProdFullArriveEm cfg by_ bx ko) [] (fun _ => .prodWait (ko + 1))
    | _ => .finish

/-- Consumer program of `upstreamOddLaunch`. -/
noncomputable def upstreamOddConsProgram (cfg : GemmConfig) (by_ : Fin cfg.numM)
    (bx : Fin cfg.numN) : AgentProgram WsPC where
  segment
    | .consWait ko =>
      if ko = 0 then
        if cfg.numK = 0 then clearThenStoreSegment cfg (cfg.consActor by_ bx) by_ bx
        else (cfg.clearContract (cfg.consActor by_ bx) by_ bx).segment
      else if ko < cfg.numK then emptySegment (cfg.consActor by_ bx)
      else (cfg.copyOutContract (cfg.consActor by_ bx) by_ bx).segment
    | .consGemm ko =>
      (cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx (cfg.slot ko)).segment
    | _ => emptySegment (cfg.consActor by_ bx)
  next pc _ :=
    match pc with
    | .consWait ko =>
      if ko < cfg.numK then
        .emitGroup (upstreamOddConsFullWaitEm cfg by_ bx ko) [] (fun _ => .consGemm ko)
      else .finish
    | .consGemm ko =>
      .emitGroup (upstreamOddConsEmptyArriveEm cfg by_ bx ko) [] (fun _ => .consWait (ko + 1))
    | _ => .finish

/-- Hand-written S4 warp-specialized GEMM launch (class 1b) modeling the candidate upstream
`(ko // num_stages) % num_stages` parity defect under PTX `lowBit` lowering for odd `num_stages`
(`stages * stages < numK`). Uses the exact same `tileGemmContract`, `clearContract`, `copyOutContract`,
and multi-cell TMA transfers as `wsGemmLaunch`, with hand-coded wait thresholds that differ from
`wsGemmLaunch` only at `ko = stages * stages`. -/
noncomputable def upstreamOddLaunch (cfg : GemmConfig) : Launch WsPC where
  program a :=
    match a with
    | .group c 1 =>
      match cfg.findCta c with
      | some (by_, bx) => upstreamOddProdProgram cfg by_ bx
      | none => ⟨fun _ => emptySegment a, fun _ _ => .finish⟩
    | .group c 0 =>
      match cfg.findCta c with
      | some (by_, bx) => upstreamOddConsProgram cfg by_ bx
      | none => ⟨fun _ => emptySegment a, fun _ _ => .finish⟩
    | _ => ⟨fun _ => emptySegment a, fun _ _ => .finish⟩
  start a :=
    match a with
    | .group c 1 =>
      match cfg.findCta c with
      | some _ => some (.prodWait 0)
      | none => none
    | .group c 0 =>
      match cfg.findCta c with
      | some _ => some (.consWait 0)
      | none => none
    | _ => none
  symm _ := Bool.false
  reach := .ownRank
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := cfg.cells

/-! ### Reusable single-step & single-iteration executors for `upstreamOddLaunch` -/

private theorem prodActor_inj {cfg : GemmConfig} {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    (h : cfg.prodActor by₁ bx₁ = cfg.prodActor by₂ bx₂) : by₁ = by₂ ∧ bx₁ = bx₂ := by
  injection h with hc _; exact cfg.cta_injective hc

private theorem consActor_inj {cfg : GemmConfig} {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    (h : cfg.consActor by₁ bx₁ = cfg.consActor by₂ bx₂) : by₁ = by₂ ∧ bx₁ = bx₂ := by
  injection h with hc _; exact cfg.cta_injective hc

private theorem aShared_disj_bShared {cfg : GemmConfig} (by₁ by₂ : Fin cfg.numM)
    (bx₁ bx₂ : Fin cfg.numN) (s₁ s₂ : Fin cfg.stages) (m k k' n : Nat) :
    (cfg.aSharedRegion by₁ bx₁ s₁).addrAt [m, k] ≠ (cfg.bSharedRegion by₂ bx₂ s₂).addrAt [k', n] := by
  intro h; exact aShared_reg_ne_bShared_reg (congrArg Addr.region h)

private theorem run_append {P : Type} {l : Launch P} {s₁ s₂ s₃ : Config P}
    {cs₁ cs₂ : Schedule} (h₁ : Run l s₁ cs₁ s₂) (h₂ : Run l s₂ cs₂ s₃) :
    Run l s₁ (cs₁ ++ cs₂) s₃ := by
  induction h₁ with
  | nil _ => exact h₂
  | cons st _ ih => exact .cons st (ih h₂)

private theorem run_single {P : Type} {l : Launch P} {s₁ s₂ : Config P} {c : Choice}
    (st : step l s₁ c s₂) : Run l s₁ [c] s₂ :=
  .cons st (.nil _)

private def TracePendingOk (s : Config WsPC) : Prop :=
  ∀ tr, s.trace.countP (fun x => decide (x.2 = .initiate tr)) =
    s.trace.countP (fun x => decide (x.2 = .complete tr)) +
    s.pending.countP (fun o => decide (o.transfer = tr))

private theorem tracePending_fireGroup_neg {P : Type} {l : Launch P} {a : Agent}
    {m final : Machine} {xs : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m xs final vs)
    (h : ∀ tr, m.trace.countP (fun x => decide (x.2 = .initiate tr)) =
      m.trace.countP (fun x => decide (x.2 = .complete tr)) +
      m.pending.countP (fun o => decide (o.transfer = tr))) :
    ∀ tr, final.trace.countP (fun x => decide (x.2 = .initiate tr)) =
      final.trace.countP (fun x => decide (x.2 = .complete tr)) +
      final.pending.countP (fun o => decide (o.transfer = tr)) := by
  induction fg with
  | nil => exact h
  | @cons s x mem pend v xs final vs _ _ _ hfire _ ih =>
    apply ih
    intro tr
    have htr : (Machine.mk mem (s.history ++ [.issued a x]) pend).trace =
        s.trace ++ [(x.actor, x.event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr]
    have h0 := h tr
    cases hfire with
    | load _ _ _ | store _ _ _ _ | update _ _ _ _ | fence _ _
    | wait _ _ _ _ _ _ _ _ | bump _ _ _ _ | discardAdd _ _ _ _ _ _ =>
      rw [List.countP_append, List.countP_singleton, List.countP_append, List.countP_singleton]
      simp [h0]
    | initiate act t0 _ =>
      rw [List.countP_append, List.countP_singleton, List.countP_append, List.countP_singleton, List.countP_cons]
      by_cases heq : t0 = tr
      · subst heq; simp; omega
      · simp [heq]; omega

private theorem step_tracePending {l : Launch WsPC} {s t : Config WsPC} {c : Choice}
    (hs : TracePendingOk s) (st : step l s c t) : TracePendingOk t := by
  cases st with
  | @segment a pc seg mem _ _ _ _ _ =>
    intro tr
    have htr : (Machine.mk mem (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])
        s.pending).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    simpa [htr] using hs tr
  | fire _ _ events =>
    exact tracePending_fireGroup_neg events hs
  | @deliver pre post o b old hout _ _ _ _ _ _ =>
    intro tr
    have htr : ∀ m' : DistState,
        (Machine.mk m' (s.history ++ [.delivered o.owner o.transfer o.start]) (pre ++ post)).trace =
        s.trace ++ [(o.owner, .complete o.transfer)] := fun _ => by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    dsimp only [Config.toMachine]
    rw [htr]
    have h0 := hs tr
    rw [hout, List.countP_append, List.countP_cons] at h0
    rw [List.countP_append, List.countP_singleton, List.countP_append, List.countP_singleton,
      List.countP_append]
    by_cases heq : o.transfer = tr
    · subst heq; simp at h0 ⊢; omega
    · simp [heq] at h0 ⊢; omega

private theorem run_tracePending_from {l : Launch WsPC} {s t : Config WsPC} {cs : Schedule}
    (hs : TracePendingOk s) (hr : Run l s cs t) : TracePendingOk t := by
  induction hr with
  | nil => exact hs
  | cons st _ ih => exact ih (step_tracePending hs st)

private theorem no_inFlight_of_pending_nil {s : Config WsPC} (htp : TracePendingOk s)
    (hpend : s.pending = []) (p : Addr) : ¬ InFlight s.trace p := by
  rintro ⟨tr, hpos, _⟩
  have h0 := htp tr
  rw [hpend] at h0
  simp only [List.countP_nil, Nat.add_zero] at h0
  unfold Transfer.pending at hpos
  omega

private theorem not_pendingFence_of_nil {s : Machine} (hpend : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  rintro (⟨old, ho, _⟩ | ⟨_, old, ho, _⟩) <;> rw [hpend] at ho <;> cases ho

private theorem accessibleAt_global0 (symm : VeriTile.Triton.RegionName → Bool) (a : Agent)
    (r : VeriTile.Triton.RegionName) (off : Nat) (hrank : a.rankOf = 0) :
    AccessibleAt symm a ⟨.global 0, r, off⟩ :=
  ⟨by simp [Accessible], Or.inl hrank.symm⟩

private theorem accessibleAt_shared (symm : VeriTile.Triton.RegionName → Bool) (a : Agent)
    (c : Cta) (r : VeriTile.Triton.RegionName) (off : Nat) (hcta : a.cta? = some c) :
    AccessibleAt symm a ⟨.shared c, r, off⟩ :=
  ⟨by cases a <;> simp_all [Agent.cta?, Agent.within, Accessible], trivial⟩

private theorem accessibleAt_barrier (symm : VeriTile.Triton.RegionName → Bool) (a : Agent)
    (c : Cta) (r : VeriTile.Triton.RegionName) (off : Nat) (hcta : a.cta? = some c) :
    AccessibleAt symm a ⟨.barrier c, r, off⟩ :=
  ⟨by cases a <;> simp_all [Agent.cta?, Agent.within, Accessible], trivial⟩

private theorem accessibleAt_fragment (symm : VeriTile.Triton.RegionName → Bool) (a : Agent)
    (c : Cta) (r : VeriTile.Triton.RegionName) (off : Nat) (hcta : a.cta? = some c) :
    AccessibleAt symm a ⟨.fragment c, r, off⟩ :=
  ⟨by cases a <;> simp_all [Agent.cta?, Agent.within, Accessible], trivial⟩

private theorem fireGroup_one {l : Launch WsPC} {prog : Agent} {s : Machine} {em : Emission}
    {mem : DistState} {pending : List Outstanding} {v : Option MemCell}
    (hacc : em.event.AccessibleBy l.symm em.actor)
    (havail : ∀ k p m, (k, p, m) ∈ em.event.accesses → ¬ InFlight s.trace p)
    (hord : ¬ PendingFence s em)
    (hfire : Fire l s em mem pending v) :
    FireGroup l prog s [em] ⟨mem, s.history ++ [.issued prog em], pending⟩ [v] :=
  .cons hacc havail hord hfire (.nil _)

private theorem wait_word_fire (cfg : GemmConfig) (s : Config WsPC)
    (a : Agent) (bar : Addr) (val thr : Nat)
    (hmem : s.mem.cell bar = .of .nat val) (hle : thr ≤ val) :
    Fire (upstreamOddLaunch cfg) s.toMachine
      ⟨a, .wait (.word bar) .ge thr (.atomic .cta .acquire), .noValue⟩
      s.mem s.pending (some (.of .nat val)) :=
  Fire.wait a (.word bar) .ge thr (.atomic .cta .acquire) val
    (by rw [Machine.count?, hmem]; simp [MemCell.readAs, MemCell.of])
    (by simp [Cmp.holds, hle])

private theorem bump_word_add_fire (cfg : GemmConfig) (s : Config WsPC)
    (a : Agent) (bar : Addr) (val amt : Nat)
    (hmem : s.mem.cell bar = .of .nat val) :
    Fire (upstreamOddLaunch cfg) s.toMachine
      ⟨a, .bump ⟨.word bar, .add, amt, .atomic .cta .release⟩, .noValue⟩
      (cfg.cells.put s.mem bar (.of .nat (val + amt))) s.pending (some (.of .nat val)) :=
  Fire.bump a ⟨.word bar, .add, amt, .atomic .cta .release⟩ val
    (fun _ => by rw [Machine.count?, hmem]; simp [MemCell.readAs, MemCell.of])

private theorem deliver_tmaA_step (cfg : GemmConfig) (s : Config WsPC)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko st fval : Nat)
    (hpend : s.pending = [⟨cfg.prodActor by_ bx, cfg.tmaATransfer by_ bx ko, st, none⟩])
    (hbar : s.mem.cell (cfg.fullBar by_ bx (cfg.slot ko)) = .of .nat fval) :
    let o : Outstanding := ⟨cfg.prodActor by_ bx, cfg.tmaATransfer by_ bx ko, st, none⟩
    let copied := (o.transfer.dst.zip (o.transfer.src.map s.mem.cell)).foldl
      (fun acc x => cfg.cells.put acc x.1 x.2) s.mem
    let mem' := cfg.cells.put copied (cfg.fullBar by_ bx (cfg.slot ko)) (.of .nat (fval + cfg.bytesA))
    step (upstreamOddLaunch cfg) s (.delivery st)
      { s with
        mem := mem'
        pending := []
        history := s.history ++ [.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st] } := by
  intro o copied mem'
  have hacc : (Event.complete o.transfer).AccessibleBy (upstreamOddLaunch cfg).symm o.owner := by
    intro k p m hmem
    simp only [o, Event.accesses, GemmConfig.tmaATransfer, ite_true, List.mem_append, List.mem_map,
      Option.map_some, Option.getD_some, Bump.accesses, List.mem_singleton] at hmem
    rcases hmem with (⟨q, hq, hEq⟩ | ⟨q, hq, hEq⟩) | hEq
    · cases hEq
      have hsp := space_of_mem_addrs hq
      simp only [GemmConfig.aSharedRegion] at hsp
      cases p with | mk sp reg off =>
        dsimp only at hsp; subst hsp
        exact accessibleAt_shared _ _ _ _ _ (by simp [o, GemmConfig.prodActor, Agent.cta?])
    · cases hEq
      have hsp := space_of_mem_addrs hq
      simp only [GemmConfig.aTileRegion] at hsp
      cases p with | mk sp reg off =>
        dsimp only at hsp; subst hsp
        exact accessibleAt_global0 _ _ _ _ (by simp [o, GemmConfig.prodActor, Agent.rankOf, GemmConfig.cta])
    · cases hEq
      exact accessibleAt_barrier _ _ _ _ _ (by simp [o, GemmConfig.prodActor, Agent.cta?])
  have hstep := step.deliver (l := upstreamOddLaunch cfg) (s := s)
    (pre := []) (post := []) (o := o)
    (b := ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, cfg.bytesA, .atomic .cta .release⟩)
    (old := fval)
    (by simpa [o] using hpend)
    rfl
    (fun _ => by rw [Machine.count?, hbar]; simp [MemCell.readAs, MemCell.of])
    (fun _ hp => by cases hp)
    (fun p hp hm => by
      injection hp with hp; subst hp
      have hsp := space_of_mem_addrs hm
      simp [GemmConfig.aSharedRegion, GemmConfig.fullBar] at hsp)
    hacc
    (fun _ _ _ _ _ hp => by cases hp)
  exact hstep

private theorem deliver_tmaB_step (cfg : GemmConfig) (s : Config WsPC)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko st fval : Nat)
    (hpend : s.pending = [⟨cfg.prodActor by_ bx, cfg.tmaBTransfer by_ bx ko, st, none⟩])
    (hbar : s.mem.cell (cfg.fullBar by_ bx (cfg.slot ko)) = .of .nat fval) :
    let o : Outstanding := ⟨cfg.prodActor by_ bx, cfg.tmaBTransfer by_ bx ko, st, none⟩
    let copied := (o.transfer.dst.zip (o.transfer.src.map s.mem.cell)).foldl
      (fun acc x => cfg.cells.put acc x.1 x.2) s.mem
    let mem' := cfg.cells.put copied (cfg.fullBar by_ bx (cfg.slot ko)) (.of .nat (fval + cfg.bytesB))
    step (upstreamOddLaunch cfg) s (.delivery st)
      { s with
        mem := mem'
        pending := []
        history := s.history ++ [.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st] } := by
  intro o copied mem'
  have hacc : (Event.complete o.transfer).AccessibleBy (upstreamOddLaunch cfg).symm o.owner := by
    intro k p m hmem
    simp only [o, Event.accesses, GemmConfig.tmaBTransfer, ite_true, List.mem_append, List.mem_map,
      Option.map_some, Option.getD_some, Bump.accesses, List.mem_singleton] at hmem
    rcases hmem with (⟨q, hq, hEq⟩ | ⟨q, hq, hEq⟩) | hEq
    · cases hEq
      have hsp := space_of_mem_addrs hq
      simp only [GemmConfig.bSharedRegion] at hsp
      cases p with | mk sp reg off =>
        dsimp only at hsp; subst hsp
        exact accessibleAt_shared _ _ _ _ _ (by simp [o, GemmConfig.prodActor, Agent.cta?])
    · cases hEq
      have hsp := space_of_mem_addrs hq
      simp only [GemmConfig.bTileRegion] at hsp
      cases p with | mk sp reg off =>
        dsimp only at hsp; subst hsp
        exact accessibleAt_global0 _ _ _ _ (by simp [o, GemmConfig.prodActor, Agent.rankOf, GemmConfig.cta])
    · cases hEq
      exact accessibleAt_barrier _ _ _ _ _ (by simp [o, GemmConfig.prodActor, Agent.cta?])
  have hstep := step.deliver (l := upstreamOddLaunch cfg) (s := s)
    (pre := []) (post := []) (o := o)
    (b := ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, cfg.bytesB, .atomic .cta .release⟩)
    (old := fval)
    (by simpa [o] using hpend)
    rfl
    (fun _ => by rw [Machine.count?, hbar]; simp [MemCell.readAs, MemCell.of])
    (fun _ hp => by cases hp)
    (fun p hp hm => by
      injection hp with hp; subst hp
      have hsp := space_of_mem_addrs hm
      simp [GemmConfig.bSharedRegion, GemmConfig.fullBar] at hsp)
    hacc
    (fun _ _ _ _ _ hp => by cases hp)
  exact hstep

/-- Execute one complete producer iteration `ko` on CTA `(by_, bx)` (wait + TMA A + deliver A +
TMA B + deliver B + full arrive) when `s.pending = []` and `emptyBar` meets `upstreamOddEmptyThreshold`. -/
private theorem exec_prod_iter (cfg : GemmConfig) (A B : Nat → Nat → ℝ)
    (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko fCount eCount : Nat)
    (hko : ko < cfg.numK)
    (htp : TracePendingOk s)
    (hpc : s.pc (cfg.prodActor by_ bx) = some (.ready (.prodWait ko)))
    (hpend : s.pending = [])
    (hA : ∀ i < cfg.M, ∀ k < cfg.K, s.mem.cell (cfg.aGlobalAddr i k) = .of .fp16 (some (A i k)))
    (hB : ∀ k < cfg.K, ∀ j < cfg.N, s.mem.cell (cfg.bGlobalAddr k j) = .of .fp16 (some (B k j)))
    (hFull : s.mem.cell (cfg.fullBar by_ bx (cfg.slot ko)) = .of .nat (fCount * cfg.fullWeight))
    (hEmpty : s.mem.cell (cfg.emptyBar by_ bx (cfg.slot ko)) = .of .nat (eCount * cfg.emptyWeight))
    (hle : upstreamOddEmptyThreshold cfg ko ≤ eCount * cfg.emptyWeight) :
    ∃ cs s',
      Run (upstreamOddLaunch cfg) s cs s' ∧
      s'.pc = Function.update s.pc (cfg.prodActor by_ bx) (some (.ready (.prodWait (ko + 1)))) ∧
      s'.pending = [] ∧
      s'.mem.cell (cfg.fullBar by_ bx (cfg.slot ko)) = .of .nat ((fCount + 1) * cfg.fullWeight) ∧
      (∀ m < cfg.BM, ∀ k < cfg.BK,
        s'.mem.cell ((cfg.aSharedRegion by_ bx (cfg.slot ko)).addrAt [m, k]) =
          .of .fp16 (some (A (by_.val * cfg.BM + m) (ko * cfg.BK + k)))) ∧
      (∀ k < cfg.BK, ∀ n < cfg.BN,
        s'.mem.cell ((cfg.bSharedRegion by_ bx (cfg.slot ko)).addrAt [k, n]) =
          .of .fp16 (some (B (ko * cfg.BK + k) (bx.val * cfg.BN + n)))) ∧
      (∀ p, p ∉ (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs →
            p ∉ (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs →
            p ≠ cfg.fullBar by_ bx (cfg.slot ko) →
            s'.mem.cell p = s.mem.cell p) := by
  let pAct := cfg.prodActor by_ bx
  let sl := cfg.slot ko
  -- 1. segment prodWait ko -> waiting prodEmptyWait
  have st1 : step (upstreamOddLaunch cfg) s (.agent pAct) _ :=
    step.segment (seg := emptySegment pAct) hpc
      (by simp [upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram])
      rfl (fun _ hp => by simp [emptySegment] at hp) rfl
  set s1 : Config WsPC := _
  have htp1 : TracePendingOk s1 := step_tracePending htp st1
  have hpc1 : s1.pc pAct = some (.waiting (upstreamOddProdEmptyWaitEm cfg by_ bx ko) []
      (fun _ => .prodIssueA ko)) := by
    simp [s1, upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram, Next.cursor, hko]
  -- 2. fire prodEmptyWait -> ready (prodIssueA ko)
  have st2 : step (upstreamOddLaunch cfg) s1 (.agent pAct) _ :=
    step.fire hpc1
      (fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx
        simp [upstreamOddProdEmptyWaitEm, pAct, GemmConfig.prodActor, GemmConfig.prodWaitThread, Agent.within])
      (fireGroup_one
        (fun k p m hm => by
          simp only [upstreamOddProdEmptyWaitEm, Event.accesses, List.mem_singleton] at hm
          cases hm
          exact accessibleAt_barrier _ _ _ _ _ (by simp [upstreamOddProdEmptyWaitEm, GemmConfig.prodWaitThread, Agent.cta?]))
        (fun _ p _ _ => no_inFlight_of_pending_nil htp1 hpend p)
        (not_pendingFence_of_nil (s := s1.toMachine) hpend _)
        (wait_word_fire cfg s1 _ _ _ _ hEmpty hle))
  set s2 : Config WsPC := _
  have htp2 : TracePendingOk s2 := step_tracePending htp1 st2
  have hpc2 : s2.pc pAct = some (.ready (.prodIssueA ko)) := by simp [s2]
  -- 3. segment prodIssueA ko -> waiting prodTmaA
  have st3 : step (upstreamOddLaunch cfg) s2 (.agent pAct) _ :=
    step.segment (seg := emptySegment pAct) hpc2
      (by simp [upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram])
      rfl (fun _ hp => by simp [emptySegment] at hp) rfl
  set s3 : Config WsPC := _
  have htp3 : TracePendingOk s3 := step_tracePending htp2 st3
  have hpc3 : s3.pc pAct = some (.waiting (upstreamOddProdTmaAEm cfg by_ bx ko) []
      (fun _ => .prodIssueB ko)) := by
    simp [s3, upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram, Next.cursor]
  -- 4. fire prodTmaA -> ready (prodIssueB ko)
  have st4 : step (upstreamOddLaunch cfg) s3 (.agent pAct) _ :=
    step.fire hpc3
      (fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx
        simp [upstreamOddProdTmaAEm, pAct, GemmConfig.prodActor, Agent.within])
      (fireGroup_one
        (fun _ _ _ hm => by simp [upstreamOddProdTmaAEm, Event.accesses, GemmConfig.tmaATransfer] at hm)
        (fun _ _ _ hm => by simp [upstreamOddProdTmaAEm, Event.accesses, GemmConfig.tmaATransfer] at hm)
        (not_pendingFence_of_nil (s := s3.toMachine) hpend _)
        (Fire.initiate pAct (cfg.tmaATransfer by_ bx ko)
          (by simp [GemmConfig.tmaATransfer, Region.addrs, GemmConfig.aTileRegion,
            GemmConfig.aSharedRegion, Region.extents, denseAxes])))
  set s4 : Config WsPC := _
  have htp4 : TracePendingOk s4 := step_tracePending htp3 st4
  have hpc4 : s4.pc pAct = some (.ready (.prodIssueB ko)) := by simp [s4]
  -- 5. deliver tmaA
  have st5 := deliver_tmaA_step cfg s4 by_ bx ko s3.history.length (fCount * cfg.fullWeight)
    (by simp [s4, s3, s2, s1, hpend, pAct, GemmConfig.tmaATransfer]) hFull
  set s5 : Config WsPC := _
  have htp5 : TracePendingOk s5 := step_tracePending htp4 st5
  have hA5 : ∀ m < cfg.BM, ∀ k < cfg.BK,
      s5.mem.cell ((cfg.aSharedRegion by_ bx sl).addrAt [m, k]) =
        .of .fp16 (some (A (by_.val * cfg.BM + m) (ko * cfg.BK + k))) := fun m hm k hk =>
    deliver_tmaA_shared (cfg := cfg) (A := A) (s := s4.toMachine) hko hA hm hk
  have hFull5 : s5.mem.cell (cfg.fullBar by_ bx sl) = .of .nat (fCount * cfg.fullWeight + cfg.bytesA) :=
    cfg.cells.read_same _ _ _
  have hOther5 : ∀ p, p ∉ (cfg.aSharedRegion by_ bx sl).addrs → p ≠ cfg.fullBar by_ bx sl →
      s5.mem.cell p = s.mem.cell p := fun p hna hnb =>
    deliver_other_cell (cfg := cfg) (s := s4.toMachine) hna hnb
  have hB5 : ∀ k < cfg.K, ∀ j < cfg.N, s5.mem.cell (cfg.bGlobalAddr k j) = .of .fp16 (some (B k j)) := by
    intro k hk j hj
    rw [hOther5 _ (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.bGlobalAddr] at this)
      (fun h => by cases h)]
    exact hB k hk j hj
  -- 6. segment prodIssueB -> waiting prodTmaB
  have st6 : step (upstreamOddLaunch cfg) s5 (.agent pAct) _ :=
    step.segment (seg := emptySegment pAct) hpc4
      (by simp [upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram])
      rfl (fun _ hp => by simp [emptySegment] at hp) rfl
  set s6 : Config WsPC := _
  have htp6 : TracePendingOk s6 := step_tracePending htp5 st6
  have hpc6 : s6.pc pAct = some (.waiting (upstreamOddProdTmaBEm cfg by_ bx ko) []
      (fun _ => .prodArrive ko)) := by
    simp [s6, upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram, Next.cursor]
  -- 7. fire prodTmaB -> ready (prodArrive ko)
  have st7 : step (upstreamOddLaunch cfg) s6 (.agent pAct) _ :=
    step.fire hpc6
      (fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx
        simp [upstreamOddProdTmaBEm, pAct, GemmConfig.prodActor, Agent.within])
      (fireGroup_one
        (fun _ _ _ hm => by simp [upstreamOddProdTmaBEm, Event.accesses, GemmConfig.tmaBTransfer] at hm)
        (fun _ _ _ hm => by simp [upstreamOddProdTmaBEm, Event.accesses, GemmConfig.tmaBTransfer] at hm)
        (not_pendingFence_of_nil (s := s6.toMachine) rfl _)
        (Fire.initiate pAct (cfg.tmaBTransfer by_ bx ko)
          (by simp [GemmConfig.tmaBTransfer, Region.addrs, GemmConfig.bTileRegion,
            GemmConfig.bSharedRegion, Region.extents, denseAxes])))
  set s7 : Config WsPC := _
  have htp7 : TracePendingOk s7 := step_tracePending htp6 st7
  have hpc7 : s7.pc pAct = some (.ready (.prodArrive ko)) := by simp [s7]
  -- 8. deliver tmaB
  have st8 := deliver_tmaB_step cfg s7 by_ bx ko s6.history.length
    (fCount * cfg.fullWeight + cfg.bytesA) (by simp [s7, s6, s5, pAct, GemmConfig.tmaBTransfer]) hFull5
  set s8 : Config WsPC := _
  have htp8 : TracePendingOk s8 := step_tracePending htp7 st8
  have hB8 : ∀ k < cfg.BK, ∀ n < cfg.BN,
      s8.mem.cell ((cfg.bSharedRegion by_ bx sl).addrAt [k, n]) =
        .of .fp16 (some (B (ko * cfg.BK + k) (bx.val * cfg.BN + n))) := fun k hk n hn =>
    deliver_tmaB_shared (cfg := cfg) (B := B) (s := s7.toMachine) hko hB5 hk hn
  have hFull8 : s8.mem.cell (cfg.fullBar by_ bx sl) =
      .of .nat (fCount * cfg.fullWeight + cfg.bytesA + cfg.bytesB) :=
    cfg.cells.read_same _ _ _
  have hOther8 : ∀ p, p ∉ (cfg.bSharedRegion by_ bx sl).addrs → p ≠ cfg.fullBar by_ bx sl →
      s8.mem.cell p = s5.mem.cell p := fun p hnb hnf =>
    deliver_other_cell (cfg := cfg) (s := s7.toMachine) hnb hnf
  -- 9. segment prodArrive -> waiting prodFullArrive
  have st9 : step (upstreamOddLaunch cfg) s8 (.agent pAct) _ :=
    step.segment (seg := emptySegment pAct) hpc7
      (by simp [upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram])
      rfl (fun _ hp => by simp [emptySegment] at hp) rfl
  set s9 : Config WsPC := _
  have htp9 : TracePendingOk s9 := step_tracePending htp8 st9
  have hpc9 : s9.pc pAct = some (.waiting (upstreamOddProdFullArriveEm cfg by_ bx ko) []
      (fun _ => .prodWait (ko + 1))) := by
    simp [s9, upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram, Next.cursor]
  -- 10. fire prodFullArrive -> ready (prodWait (ko + 1))
  have st10 : step (upstreamOddLaunch cfg) s9 (.agent pAct) _ :=
    step.fire hpc9
      (fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx
        simp [upstreamOddProdFullArriveEm, pAct, GemmConfig.prodActor, GemmConfig.prodWaitThread, Agent.within])
      (fireGroup_one
        (fun k p m hm => by
          simp only [upstreamOddProdFullArriveEm, GemmConfig.prodFullArriveEvent, Event.accesses,
            Bump.accesses, List.mem_singleton] at hm
          cases hm
          exact accessibleAt_barrier _ _ _ _ _ (by simp [upstreamOddProdFullArriveEm, GemmConfig.prodWaitThread, Agent.cta?]))
        (fun _ p _ _ => no_inFlight_of_pending_nil htp9 rfl p)
        (not_pendingFence_of_nil (s := s9.toMachine) rfl _)
        (bump_word_add_fire cfg s9 _ _ _ 1 hFull8))
  set s10 : Config WsPC := _
  have hrun : Run (upstreamOddLaunch cfg) s _ s10 :=
    .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.cons st8
      (.cons st9 (.cons st10 (.nil _))))))))))
  have hpcEq : s10.pc = Function.update s.pc pAct (some (.ready (.prodWait (ko + 1)))) := by
    funext a
    by_cases ha : a = pAct
    · subst ha; simp [s10]
    · simp [s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, ha]
  have hFull10 : s10.mem.cell (cfg.fullBar by_ bx sl) = .of .nat ((fCount + 1) * cfg.fullWeight) := by
    have hr := cfg.cells.read_same s8.mem (cfg.fullBar by_ bx sl)
      (.of .nat (fCount * cfg.fullWeight + cfg.bytesA + cfg.bytesB + 1))
    have hmath : fCount * cfg.fullWeight + cfg.bytesA + cfg.bytesB + 1 =
        (fCount + 1) * cfg.fullWeight := by
      unfold GemmConfig.fullWeight; rw [Nat.add_mul, Nat.one_mul]; omega
    simpa [s10, s9, hmath] using hr
  have hA10 : ∀ m < cfg.BM, ∀ k < cfg.BK,
      s10.mem.cell ((cfg.aSharedRegion by_ bx sl).addrAt [m, k]) =
        .of .fp16 (some (A (by_.val * cfg.BM + m) (ko * cfg.BK + k))) := by
    intro m hm k hk
    have hnf : (cfg.aSharedRegion by_ bx sl).addrAt [m, k] ≠ cfg.fullBar by_ bx sl := by
      intro h; have := congrArg Addr.space h
      simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.fullBar] at this
    have hnb : (cfg.aSharedRegion by_ bx sl).addrAt [m, k] ∉ (cfg.bSharedRegion by_ bx sl).addrs := by
      intro hm'
      obtain ⟨k', n', _, _, heq⟩ := cfg.mem_bSharedRegion_addrs.1 hm'
      exact aShared_disj_bShared by_ by_ bx bx sl sl m k k' n' heq
    change (cfg.cells.put s8.mem (cfg.fullBar by_ bx sl) _).cell _ = _
    rw [cfg.cells.read_other _ _ _ _ hnf, hOther8 _ hnb hnf]
    exact hA5 m hm k hk
  have hB10 : ∀ k < cfg.BK, ∀ n < cfg.BN,
      s10.mem.cell ((cfg.bSharedRegion by_ bx sl).addrAt [k, n]) =
        .of .fp16 (some (B (ko * cfg.BK + k) (bx.val * cfg.BN + n))) := by
    intro k hk n hn
    have hnf : (cfg.bSharedRegion by_ bx sl).addrAt [k, n] ≠ cfg.fullBar by_ bx sl := by
      intro h; have := congrArg Addr.space h
      simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.fullBar] at this
    change (cfg.cells.put s8.mem (cfg.fullBar by_ bx sl) _).cell _ = _
    rw [cfg.cells.read_other _ _ _ _ hnf]
    exact hB8 k hk n hn
  have hOther10 : ∀ p, p ∉ (cfg.aSharedRegion by_ bx sl).addrs →
      p ∉ (cfg.bSharedRegion by_ bx sl).addrs → p ≠ cfg.fullBar by_ bx sl →
      s10.mem.cell p = s.mem.cell p := by
    intro p hna hnb hnf
    change (cfg.cells.put s8.mem (cfg.fullBar by_ bx sl) _).cell p = _
    rw [cfg.cells.read_other _ _ _ _ hnf, hOther8 p hnb hnf, hOther5 p hna hnf]
  exact ⟨_, s10, hrun, hpcEq, rfl, hFull10, hA10, hB10, hOther10⟩

/-- Execute one complete consumer iteration `ko` on CTA `(by_, bx)` (clear-or-empty + full wait +
`T.gemm` reading whatever tiles `ka, kb` currently reside in slot `ko % stages` + empty arrive). -/
private theorem exec_cons_iter (cfg : GemmConfig) (A B : Nat → Nat → ℝ)
    (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (ko fCount eCount kTile : Nat) (acc : Nat → Nat → ℝ)
    (hko : ko < cfg.numK)
    (htp : TracePendingOk s)
    (hpc : s.pc (cfg.consActor by_ bx) = some (.ready (.consWait ko)))
    (hpend : s.pending = [])
    (hFull : s.mem.cell (cfg.fullBar by_ bx (cfg.slot ko)) = .of .nat (fCount * cfg.fullWeight))
    (hle : upstreamOddFullThreshold cfg ko ≤ fCount * cfg.fullWeight)
    (hEmpty : s.mem.cell (cfg.emptyBar by_ bx (cfg.slot ko)) = .of .nat (eCount * cfg.emptyWeight))
    (hASh : ∀ m < cfg.BM, ∀ k < cfg.BK,
      s.mem.cell ((cfg.aSharedRegion by_ bx (cfg.slot ko)).addrAt [m, k]) =
        .of .fp16 (some (A (by_.val * cfg.BM + m) (kTile * cfg.BK + k))))
    (hBSh : ∀ k < cfg.BK, ∀ n < cfg.BN,
      s.mem.cell ((cfg.bSharedRegion by_ bx (cfg.slot ko)).addrAt [k, n]) =
        .of .fp16 (some (B (kTile * cfg.BK + k) (bx.val * cfg.BN + n))))
    (hCLoc : ko ≠ 0 → ∀ m < cfg.BM, ∀ n < cfg.BN,
      s.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) = .of .fp32 (some (acc m n))) :
    ∃ cs s',
      Run (upstreamOddLaunch cfg) s cs s' ∧
      s'.pc = Function.update s.pc (cfg.consActor by_ bx) (some (.ready (.consWait (ko + 1)))) ∧
      s'.pending = [] ∧
      s'.mem.cell (cfg.emptyBar by_ bx (cfg.slot ko)) = .of .nat ((eCount + 1) * cfg.emptyWeight) ∧
      (∀ m < cfg.BM, ∀ n < cfg.BN,
        s'.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
          .of .fp32 (some ((if ko = 0 then 0 else acc m n) + cfg.tileDot A B by_ bx kTile m n))) ∧
      (∀ p, p ∉ (cfg.cLocalRegion by_ bx).addrs → p ≠ cfg.emptyBar by_ bx (cfg.slot ko) →
        s'.mem.cell p = s.mem.cell p) := by
  let cAct := cfg.consActor by_ bx
  let sl := cfg.slot ko
  -- 1. segment consWait ko (clear if ko = 0 else empty) -> waiting consFullWait
  have hseg1 : ∃ s1, step (upstreamOddLaunch cfg) s (.agent cAct) s1 ∧
      s1.pc = Function.update s.pc cAct
        (some (.waiting (upstreamOddConsFullWaitEm cfg by_ bx ko) [] (fun _ => .consGemm ko))) ∧
      s1.pending = [] ∧
      (∀ m < cfg.BM, ∀ n < cfg.BN,
        s1.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
          .of .fp32 (some (if ko = 0 then 0 else acc m n))) ∧
      (∀ p, p ∉ (cfg.cLocalRegion by_ bx).addrs → s1.mem.cell p = s.mem.cell p) := by
    by_cases hk0 : ko = 0
    · subst hk0
      have hnumK0 : cfg.numK ≠ 0 := by omega
      obtain ⟨σ₁, hrun1⟩ := Option.isSome_iff_exists.1
        (cfg.clearContract_run_isSome (agent := cAct) rfl s.mem)
      have hsegRun : (cfg.clearContract cAct by_ bx).segment =
          ((upstreamOddLaunch cfg).program cAct).segment (.consWait 0) := by
        simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, hnumK0]
      have st1 : step (upstreamOddLaunch cfg) s (.agent cAct) _ :=
        step.segment hpc hsegRun rfl
          (fun p hp => ⟨by
            rcases hp with hr | hw
            · exact False.elim hr
            · have hm := mem_cells.1 (cfg.clearContract_writes_subset cAct by_ bx s.mem hw)
              have hsp := space_of_mem_addrs hm
              simp only [GemmConfig.cLocalRegion] at hsp
              cases p with | mk sp reg off =>
                dsimp only at hsp; subst hsp
                exact accessibleAt_fragment _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?]),
            no_inFlight_of_pending_nil htp hpend p⟩)
          hrun1
      refine ⟨_, st1, ?_, hpend, ?_, ?_⟩
      · simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, Next.cursor, hko]
      · intro m hm n hn
        simpa using cfg.clearContract_read hrun1 hm hn
      · intro p hp
        exact (cfg.clearContract_sound cAct by_ bx).frame hrun1
          (fun hw => hp (mem_cells.1 (cfg.clearContract_writes_subset cAct by_ bx _ hw)))
    · have hsegRun : emptySegment cAct =
          ((upstreamOddLaunch cfg).program cAct).segment (.consWait ko) := by
        simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, hk0, hko]
      have st1 : step (upstreamOddLaunch cfg) s (.agent cAct) _ :=
        step.segment hpc hsegRun rfl (fun _ hp => by simp [emptySegment] at hp) rfl
      refine ⟨_, st1, ?_, hpend, ?_, fun _ _ => rfl⟩
      · simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, Next.cursor, hko]
      · intro m hm n hn; simp [hk0, hCLoc hk0 m hm n hn]
  obtain ⟨s1, st1, hpc1Eq, hpend1, hCLoc1, hFrame1⟩ := hseg1
  have htp1 : TracePendingOk s1 := step_tracePending htp st1
  have hpc1 : s1.pc cAct = some (.waiting (upstreamOddConsFullWaitEm cfg by_ bx ko) []
      (fun _ => .consGemm ko)) := by rw [hpc1Eq]; simp
  have hFull1 : s1.mem.cell (cfg.fullBar by_ bx sl) = .of .nat (fCount * cfg.fullWeight) := by
    rw [hFrame1 _ (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)]
    exact hFull
  -- 2. fire consFullWait -> ready (consGemm ko)
  have st2 : step (upstreamOddLaunch cfg) s1 (.agent cAct) _ :=
    step.fire hpc1
      (fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx
        simp [upstreamOddConsFullWaitEm, cAct, GemmConfig.consActor, GemmConfig.consWaitThread, Agent.within])
      (fireGroup_one
        (fun k p m hm => by
          simp only [upstreamOddConsFullWaitEm, Event.accesses, List.mem_singleton] at hm
          cases hm
          exact accessibleAt_barrier _ _ _ _ _ (by simp [upstreamOddConsFullWaitEm, GemmConfig.consWaitThread, Agent.cta?]))
        (fun _ p _ _ => no_inFlight_of_pending_nil htp1 hpend1 p)
        (not_pendingFence_of_nil (s := s1.toMachine) hpend1 _)
        (wait_word_fire cfg s1 _ _ _ _ hFull1 hle))
  set s2 : Config WsPC := _
  have htp2 : TracePendingOk s2 := step_tracePending htp1 st2
  have hpc2 : s2.pc cAct = some (.ready (.consGemm ko)) := by simp [s2]
  -- 3. segment consGemm ko (tileGemmContract) -> waiting consEmptyArrive
  have hgemmRun : ((cfg.tileGemmContract cAct by_ bx sl).run s2.mem).isSome := by
    dsimp only [GemmConfig.tileGemmContract]
    rw [gemmContract_run_isSome]
    exact cfg.tileGemmContract_admits (agent := cAct) (by_ := by_) (bx := bx) (s := sl) rfl
  obtain ⟨σ₃, hrun3⟩ := Option.isSome_iff_exists.1 hgemmRun
  have hseg3 : (cfg.tileGemmContract cAct by_ bx sl).segment =
      ((upstreamOddLaunch cfg).program cAct).segment (.consGemm ko) := by
    dsimp only [sl]
    simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram]
  have st3 : step (upstreamOddLaunch cfg) s2 (.agent cAct) _ :=
    step.segment hpc2 hseg3 rfl
      (fun p hp => ⟨by
        rcases hp with hr | hw
        · rcases hr with (hA | hB) | hC
          · have hsp := space_of_mem_addrs (mem_cells.1 hA)
            simp only [GemmConfig.aSharedRegion] at hsp
            cases p with | mk sp reg off =>
              dsimp only at hsp; subst hsp
              exact accessibleAt_shared _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?])
          · have hsp := space_of_mem_addrs (mem_cells.1 hB)
            simp only [GemmConfig.bSharedRegion] at hsp
            cases p with | mk sp reg off =>
              dsimp only at hsp; subst hsp
              exact accessibleAt_shared _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?])
          · have hsp := space_of_mem_addrs (mem_cells.1 hC)
            simp only [GemmConfig.cLocalRegion] at hsp
            cases p with | mk sp reg off =>
              dsimp only at hsp; subst hsp
              exact accessibleAt_fragment _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?])
        · dsimp only [GemmConfig.tileGemmContract, Contract.segment] at hw
          have hm := mem_cells.1 (gemmContract_writes_subset supportConservative cAct
            (cfg.aSharedRegion by_ bx sl) (cfg.bSharedRegion by_ bx sl) (cfg.cLocalRegion by_ bx)
            [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN] Bool.false Bool.false Bool.false s2.mem hw)
          have hsp := space_of_mem_addrs hm
          simp only [GemmConfig.cLocalRegion] at hsp
          cases p with | mk sp reg off =>
            dsimp only at hsp; subst hsp
            exact accessibleAt_fragment _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?]),
        no_inFlight_of_pending_nil htp2 hpend1 p⟩)
      hrun3
  set s3 : Config WsPC := _
  have htp3 : TracePendingOk s3 := step_tracePending htp2 st3
  have hpc3 : s3.pc cAct = some (.waiting (upstreamOddConsEmptyArriveEm cfg by_ bx ko) []
      (fun _ => .consWait (ko + 1))) := by
    simp [s3, upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, Next.cursor]
  have hCLoc3 : ∀ m < cfg.BM, ∀ n < cfg.BN,
      s3.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
        .of .fp32 (some ((if ko = 0 then 0 else acc m n) + cfg.tileDot A B by_ bx kTile m n)) := by
    intro m hm n hn
    have hrd := gemmContract_read hrun3 (cfg.tileGemmContract_dims by_ bx sl) hm hn
    have hdot := cfg.gemmDot_eq_tileDot A B by_ bx sl kTile m n s2.mem
      (fun k hk => by
        change s1.mem.cell _ = _
        rw [hFrame1 _ (fun h => by have := space_of_mem_addrs h; simp [GemmConfig.cLocalRegion, GemmConfig.aSharedRegion, Region.addrAt] at this)]
        exact hASh m hm k hk)
      (fun k hk => by
        change s1.mem.cell _ = _
        rw [hFrame1 _ (fun h => by have := space_of_mem_addrs h; simp [GemmConfig.cLocalRegion, GemmConfig.bSharedRegion, Region.addrAt] at this)]
        exact hBSh k hk n hn)
    have hprev : s2.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
        .of .fp32 (some (if ko = 0 then 0 else acc m n)) := hCLoc1 m hm n hn
    change σ₃.cell _ = _
    rw [hrd]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [hprev, hdot]
    simp [accumCell, realValue]; rfl
  have hFrame3 : ∀ p, p ∉ (cfg.cLocalRegion by_ bx).addrs → s3.mem.cell p = s.mem.cell p := by
    intro p hp
    have h3 : σ₃.cell p = s2.mem.cell p :=
      (cfg.tileGemmContract_sound cAct by_ bx sl).frame hrun3
        (fun hw => by
          dsimp only [GemmConfig.tileGemmContract, Contract.segment] at hw
          exact hp (mem_cells.1 (gemmContract_writes_subset supportConservative cAct
            (cfg.aSharedRegion by_ bx sl) (cfg.bSharedRegion by_ bx sl) (cfg.cLocalRegion by_ bx)
            [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN] Bool.false Bool.false Bool.false s2.mem hw)))
    exact h3.trans (hFrame1 p hp)
  have hEmpty3 : s3.mem.cell (cfg.emptyBar by_ bx sl) = .of .nat (eCount * cfg.emptyWeight) := by
    rw [hFrame3 _ (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.emptyBar] at this)]
    exact hEmpty
  -- 4. fire consEmptyArrive -> ready (consWait (ko + 1))
  have st4 : step (upstreamOddLaunch cfg) s3 (.agent cAct) _ :=
    step.fire hpc3
      (fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx
        simp [upstreamOddConsEmptyArriveEm, cAct, GemmConfig.consActor, GemmConfig.consWaitThread, Agent.within])
      (fireGroup_one
        (fun k p m hm => by
          simp only [upstreamOddConsEmptyArriveEm, GemmConfig.consEmptyArriveEvent, Event.accesses,
            Bump.accesses, List.mem_singleton] at hm
          cases hm
          exact accessibleAt_barrier _ _ _ _ _ (by simp [upstreamOddConsEmptyArriveEm, GemmConfig.consWaitThread, Agent.cta?]))
        (fun _ p _ _ => no_inFlight_of_pending_nil htp3 hpend1 p)
        (not_pendingFence_of_nil (s := s3.toMachine) hpend1 _)
        (bump_word_add_fire cfg s3 _ _ _ 1 hEmpty3))
  set s4 : Config WsPC := _
  have hrun : Run (upstreamOddLaunch cfg) s _ s4 :=
    .cons st1 (.cons st2 (.cons st3 (.cons st4 (.nil _))))
  have hpcEq : s4.pc = Function.update s.pc cAct (some (.ready (.consWait (ko + 1)))) := by
    funext a
    by_cases ha : a = cAct
    · subst ha; simp [s4]
    · simp [s4, s3, s2, hpc1Eq, ha]
  have hEmpty4 : s4.mem.cell (cfg.emptyBar by_ bx sl) = .of .nat ((eCount + 1) * cfg.emptyWeight) := by
    have hr := cfg.cells.read_same s3.mem (cfg.emptyBar by_ bx sl)
      (.of .nat (eCount * cfg.emptyWeight + 1))
    have hmath : eCount * cfg.emptyWeight + 1 = (eCount + 1) * cfg.emptyWeight := by
      unfold GemmConfig.emptyWeight; omega
    simpa [s4, hmath] using hr
  have hCLoc4 : ∀ m < cfg.BM, ∀ n < cfg.BN,
      s4.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
        .of .fp32 (some ((if ko = 0 then 0 else acc m n) + cfg.tileDot A B by_ bx kTile m n)) := by
    intro m hm n hn
    have hne : (cfg.cLocalRegion by_ bx).addrAt [m, n] ≠ cfg.emptyBar by_ bx sl := by
      intro h; have := congrArg Addr.space h
      simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.emptyBar] at this
    change (cfg.cells.put s3.mem (cfg.emptyBar by_ bx sl) _).cell _ = _
    rw [cfg.cells.read_other _ _ _ _ hne]
    exact hCLoc3 m hm n hn
  have hOther4 : ∀ p, p ∉ (cfg.cLocalRegion by_ bx).addrs → p ≠ cfg.emptyBar by_ bx sl →
      s4.mem.cell p = s.mem.cell p := by
    intro p hnc hne
    change (cfg.cells.put s3.mem (cfg.emptyBar by_ bx sl) _).cell p = _
    rw [cfg.cells.read_other _ _ _ _ hne, hFrame3 p hnc]
  exact ⟨_, s4, hrun, hpcEq, hpend1, hEmpty4, hCLoc4, hOther4⟩

/-- Run iterations `0 .. k - 1` sequentially on CTA `(by_, bx)` (producer then consumer per `ko`). -/
private theorem exec_seq_prefix (cfg : GemmConfig) (A B : Nat → Nat → ℝ)
    (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (k : Nat)
    (hk : k ≤ cfg.numK)
    (htp : TracePendingOk s)
    (hPpc : s.pc (cfg.prodActor by_ bx) = some (.ready (.prodWait 0)))
    (hCpc : s.pc (cfg.consActor by_ bx) = some (.ready (.consWait 0)))
    (hpend : s.pending = [])
    (hA : ∀ i < cfg.M, ∀ j < cfg.K, s.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)))
    (hB : ∀ i < cfg.K, ∀ j < cfg.N, s.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)))
    (hFull0 : ∀ sl, s.mem.cell (cfg.fullBar by_ bx sl) = .of .nat 0)
    (hEmpty0 : ∀ sl, s.mem.cell (cfg.emptyBar by_ bx sl) = .of .nat 0) :
    ∃ cs s',
      Run (upstreamOddLaunch cfg) s cs s' ∧
      s'.pc (cfg.prodActor by_ bx) = some (.ready (.prodWait k)) ∧
      s'.pc (cfg.consActor by_ bx) = some (.ready (.consWait k)) ∧
      (∀ a, a ≠ cfg.prodActor by_ bx → a ≠ cfg.consActor by_ bx → s'.pc a = s.pc a) ∧
      s'.pending = [] ∧
      (∀ sl, s'.mem.cell (cfg.fullBar by_ bx sl) = .of .nat (uses cfg.stages k sl * cfg.fullWeight)) ∧
      (∀ sl, s'.mem.cell (cfg.emptyBar by_ bx sl) = .of .nat (uses cfg.stages k sl * cfg.emptyWeight)) ∧
      (∀ sl, 0 < uses cfg.stages k sl →
        let prevKo := sl.val + (uses cfg.stages k sl - 1) * cfg.stages
        (∀ m < cfg.BM, ∀ r < cfg.BK,
          s'.mem.cell ((cfg.aSharedRegion by_ bx sl).addrAt [m, r]) =
            .of .fp16 (some (A (by_.val * cfg.BM + m) (prevKo * cfg.BK + r)))) ∧
        (∀ r < cfg.BK, ∀ n < cfg.BN,
          s'.mem.cell ((cfg.bSharedRegion by_ bx sl).addrAt [r, n]) =
            .of .fp16 (some (B (prevKo * cfg.BK + r) (bx.val * cfg.BN + n))))) ∧
      (k ≠ 0 → ∀ m < cfg.BM, ∀ n < cfg.BN,
        s'.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
          .of .fp32 (some (cfg.partialTileSum A B by_ bx m n k))) ∧
      (∀ p, (∀ sl, p ∉ (cfg.aSharedRegion by_ bx sl).addrs) →
            (∀ sl, p ∉ (cfg.bSharedRegion by_ bx sl).addrs) →
            p ∉ (cfg.cLocalRegion by_ bx).addrs →
            (∀ sl, p ≠ cfg.fullBar by_ bx sl) →
            (∀ sl, p ≠ cfg.emptyBar by_ bx sl) →
            s'.mem.cell p = s.mem.cell p) := by
  induction k with
  | zero =>
    refine ⟨[], s, .nil _, hPpc, hCpc, fun _ _ _ => rfl, hpend,
      fun sl => by simp [uses, hFull0 sl],
      fun sl => by simp [uses, hEmpty0 sl],
      fun sl hu => by simp [uses] at hu,
      fun h0 => absurd rfl h0,
      fun _ _ _ _ _ _ => rfl⟩
  | succ ko ih =>
    obtain ⟨cs₁, s₁, hr₁, hP1, hC1, hPcOther1, hPend1, hFull1, hEmpty1, hSh1, hCLoc1, hFrame1⟩ :=
      ih (by omega)
    have hA1 : ∀ i < cfg.M, ∀ j < cfg.K, s₁.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
      intro i hi j hj
      rw [hFrame1 _
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.aGlobalAddr] at this)
        (fun _ h => by cases h) (fun _ h => by cases h)]
      exact hA i hi j hj
    have hB1 : ∀ i < cfg.K, ∀ j < cfg.N, s₁.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
      intro i hi j hj
      rw [hFrame1 _
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.bGlobalAddr] at this)
        (fun _ h => by cases h) (fun _ h => by cases h)]
      exact hB i hi j hj
    have hu : uses cfg.stages ko (cfg.slot ko) = ko / cfg.stages := uses_slot ko (cfg.slot ko) rfl
    have hleP : upstreamOddEmptyThreshold cfg ko ≤ uses cfg.stages ko (cfg.slot ko) * cfg.emptyWeight := by
      rw [hu]; unfold upstreamOddEmptyThreshold
      split_ifs with heq
      · rw [heq, Nat.mul_div_cancel _ cfg.stages_pos]; exact Nat.mul_le_mul_right _ (by omega)
      · exact Nat.le_refl _
    have htp1 : TracePendingOk s₁ := run_tracePending_from htp hr₁
    obtain ⟨cs₂, s₂, hr₂, hPc2, hPend2, hFull2, hA2, hB2, hOther2⟩ :=
      exec_prod_iter cfg A B s₁ by_ bx ko (uses cfg.stages ko (cfg.slot ko))
        (uses cfg.stages ko (cfg.slot ko)) (by omega) htp1 hP1 hPend1 hA1 hB1 (hFull1 _) (hEmpty1 _) hleP
    have htp2 : TracePendingOk s₂ := run_tracePending_from htp1 hr₂
    have hC2 : s₂.pc (cfg.consActor by_ bx) = some (.ready (.consWait ko)) := by
      rw [hPc2, Function.update_of_ne (cfg.prodActor_ne_consActor by_ by_ bx bx).symm, hC1]
    have hEmpty2 : s₂.mem.cell (cfg.emptyBar by_ bx (cfg.slot ko)) =
        .of .nat (uses cfg.stages ko (cfg.slot ko) * cfg.emptyWeight) := by
      rw [hOther2 _
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
        (cfg.fullBar_ne_emptyBar by_ by_ bx bx _ _).symm]
      exact hEmpty1 _
    have hCLoc2 : ko ≠ 0 → ∀ m < cfg.BM, ∀ n < cfg.BN,
        s₂.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
          .of .fp32 (some (cfg.partialTileSum A B by_ bx m n ko)) := by
      intro hko0 m hm n hn
      rw [hOther2 _
        (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.aSharedRegion, GemmConfig.cLocalRegion, Region.addrAt] at this)
        (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.bSharedRegion, GemmConfig.cLocalRegion, Region.addrAt] at this)
        (fun h => by have := congrArg Addr.space h; simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.fullBar] at this)]
      exact hCLoc1 hko0 m hm n hn
    have hleC : upstreamOddFullThreshold cfg ko ≤ (uses cfg.stages ko (cfg.slot ko) + 1) * cfg.fullWeight := by
      rw [hu]; unfold upstreamOddFullThreshold
      split_ifs with heq
      · rw [heq, Nat.mul_div_cancel _ cfg.stages_pos]; exact Nat.mul_le_mul_right _ (by omega)
      · exact Nat.le_refl _
    obtain ⟨cs₃, s₃, hr₃, hPc3, hPend3, hEmpty3, hCLoc3, hOther3⟩ :=
      exec_cons_iter cfg A B s₂ by_ bx ko (uses cfg.stages ko (cfg.slot ko) + 1)
        (uses cfg.stages ko (cfg.slot ko)) ko (fun m n => cfg.partialTileSum A B by_ bx m n ko)
        (by omega) htp2 hC2 hPend2 hFull2 hleC hEmpty2 hA2 hB2 hCLoc2
    refine ⟨cs₁ ++ cs₂ ++ cs₃, s₃, run_append (run_append hr₁ hr₂) hr₃, ?_, ?_, ?_, hPend3, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hPc3, Function.update_of_ne (cfg.prodActor_ne_consActor by_ by_ bx bx), hPc2]; simp
    · rw [hPc3]; simp
    · intro a haP haC
      rw [hPc3, Function.update_of_ne haC, hPc2, Function.update_of_ne haP]
      exact hPcOther1 a haP haC
    · intro sl
      rw [uses_succ cfg.stages_pos]
      by_cases hsl : sl = cfg.slot ko
      · subst hsl
        have heq : ko % cfg.stages = (cfg.slot ko).val := rfl
        rw [if_pos heq, hOther3 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)
          (cfg.fullBar_ne_emptyBar by_ by_ bx bx _ _)]
        exact hFull2
      · have hne : ko % cfg.stages ≠ sl.val := fun e => hsl (Fin.ext (by simp [GemmConfig.slot]; omega))
        rw [if_neg hne, Nat.add_zero,
          hOther3 _
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)
            (cfg.fullBar_ne_emptyBar by_ by_ bx bx _ _),
          hOther2 _
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.fullBar] at this)
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.fullBar] at this)
            (fun h => hsl (by have := cfg.fullBar_inj h; exact this.2.2))]
        exact hFull1 sl
    · intro sl
      rw [uses_succ cfg.stages_pos]
      by_cases hsl : sl = cfg.slot ko
      · subst hsl
        have heq : ko % cfg.stages = (cfg.slot ko).val := rfl
        rw [if_pos heq]; exact hEmpty3
      · have hne : ko % cfg.stages ≠ sl.val := fun e => hsl (Fin.ext (by simp [GemmConfig.slot]; omega))
        rw [if_neg hne, Nat.add_zero,
          hOther3 _
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.emptyBar] at this)
            (fun h => hsl (by have := cfg.emptyBar_inj h; exact this.2.2)),
          hOther2 _
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
            (cfg.fullBar_ne_emptyBar by_ by_ bx bx _ _).symm]
        exact hEmpty1 sl
    · intro sl hupos
      by_cases hsl : sl = cfg.slot ko
      · subst hsl
        have hu1 : uses cfg.stages (ko + 1) (cfg.slot ko) = ko / cfg.stages + 1 := by
          have heq : ko % cfg.stages = (cfg.slot ko).val := rfl
          rw [uses_succ cfg.stages_pos, hu, if_pos heq]
        have hprev : (cfg.slot ko).val + (uses cfg.stages (ko + 1) (cfg.slot ko) - 1) * cfg.stages = ko := by
          rw [hu1]; simp only [Nat.add_sub_cancel]; exact slot_add_div ko (cfg.slot ko) rfl
        rw [hprev]
        constructor
        · intro m hm r hr
          rw [hOther3 _
            (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.cLocalRegion, GemmConfig.aSharedRegion, Region.addrAt] at this)
            (fun h => by have := congrArg Addr.space h; simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.emptyBar] at this)]
          exact hA2 m hm r hr
        · intro r hr n hn
          rw [hOther3 _
            (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.cLocalRegion, GemmConfig.bSharedRegion, Region.addrAt] at this)
            (fun h => by have := congrArg Addr.space h; simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.emptyBar] at this)]
          exact hB2 r hr n hn
      · have hne : ko % cfg.stages ≠ sl.val := fun e => hsl (Fin.ext (by simp [GemmConfig.slot]; omega))
        have huEq : uses cfg.stages (ko + 1) sl = uses cfg.stages ko sl := by
          rw [uses_succ cfg.stages_pos, if_neg hne, Nat.add_zero]
        rw [huEq] at hupos ⊢
        obtain ⟨hAold, hBold⟩ := hSh1 sl hupos
        constructor
        · intro m hm r hr
          rw [hOther3 _
            (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.cLocalRegion, GemmConfig.aSharedRegion, Region.addrAt] at this)
            (fun h => by have := congrArg Addr.space h; simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.emptyBar] at this),
            hOther2 _
            (fun hm' => by
              have hmem1 : (cfg.aSharedRegion by_ bx sl).addrAt [m, r] ∈ (cfg.aSharedRegion by_ bx sl).addrs :=
                cfg.mem_aSharedRegion_addrs.2 ⟨m, r, hm, hr, rfl⟩
              exact hsl (cfg.aSharedRegion_disjoint hmem1 hm').2.2)
            (fun hm' => by
              obtain ⟨r', n', _, _, heq⟩ := cfg.mem_bSharedRegion_addrs.1 hm'
              exact aShared_disj_bShared by_ by_ bx bx sl (cfg.slot ko) m r r' n' heq)
            (fun h => by have := congrArg Addr.space h; simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.fullBar] at this)]
          exact hAold m hm r hr
        · intro r hr n hn
          rw [hOther3 _
            (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.cLocalRegion, GemmConfig.bSharedRegion, Region.addrAt] at this)
            (fun h => by have := congrArg Addr.space h; simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.emptyBar] at this),
            hOther2 _
            (fun hm' => by
              obtain ⟨m', r', _, _, heq⟩ := cfg.mem_aSharedRegion_addrs.1 hm'
              exact (aShared_disj_bShared by_ by_ bx bx (cfg.slot ko) sl m' r' r n heq.symm))
            (fun hm' => by
              have hmem1 : (cfg.bSharedRegion by_ bx sl).addrAt [r, n] ∈ (cfg.bSharedRegion by_ bx sl).addrs :=
                cfg.mem_bSharedRegion_addrs.2 ⟨r, n, hr, hn, rfl⟩
              exact hsl (cfg.bSharedRegion_disjoint hmem1 hm').2.2)
            (fun h => by have := congrArg Addr.space h; simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.fullBar] at this)]
          exact hBold r hr n hn
    · intro _ m hm n hn
      rw [hCLoc3 m hm n hn, cfg.partialTileSum_succ]
      split_ifs with h0
      · subst h0; simp [GemmConfig.partialTileSum]
      · rfl
    · intro p hna hnb hnc hnf hne
      rw [hOther3 p hnc (hne _), hOther2 p (hna _) (hnb _) (hnf _),
          hFrame1 p hna hnb hnc hnf hne]

/-- Run producer-only for `d` iterations starting at `base` on CTA `(by_, bx)` (assuming `emptyBar`
for every slot is at least `base / stages * emptyWeight` and `base + d ≤ stages * stages`). -/
private theorem exec_prod_only_range (cfg : GemmConfig) (A B : Nat → Nat → ℝ)
    (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (base d : Nat)
    (hdiv : base % cfg.stages = 0)
    (hd : d ≤ cfg.stages)
    (hltK : base + d ≤ cfg.numK)
    (htp : TracePendingOk s)
    (hPpc : s.pc (cfg.prodActor by_ bx) = some (.ready (.prodWait base)))
    (hpend : s.pending = [])
    (hA : ∀ i < cfg.M, ∀ j < cfg.K, s.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)))
    (hB : ∀ i < cfg.K, ∀ j < cfg.N, s.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)))
    (hFull : ∀ sl : Fin cfg.stages, s.mem.cell (cfg.fullBar by_ bx sl) = .of .nat ((base / cfg.stages) * cfg.fullWeight))
    (hEmpty : ∀ sl : Fin cfg.stages, s.mem.cell (cfg.emptyBar by_ bx sl) = .of .nat ((base / cfg.stages) * cfg.emptyWeight)) :
    ∃ cs s',
      Run (upstreamOddLaunch cfg) s cs s' ∧
      s'.pc = Function.update s.pc (cfg.prodActor by_ bx) (some (.ready (.prodWait (base + d)))) ∧
      s'.pending = [] ∧
      (∀ sl : Fin cfg.stages, sl.val < d →
        s'.mem.cell (cfg.fullBar by_ bx sl) = .of .nat ((base / cfg.stages + 1) * cfg.fullWeight)) ∧
      (∀ sl : Fin cfg.stages, d ≤ sl.val →
        s'.mem.cell (cfg.fullBar by_ bx sl) = .of .nat ((base / cfg.stages) * cfg.fullWeight)) ∧
      (∀ sl : Fin cfg.stages, sl.val < d →
        (∀ m < cfg.BM, ∀ r < cfg.BK,
          s'.mem.cell ((cfg.aSharedRegion by_ bx sl).addrAt [m, r]) =
            .of .fp16 (some (A (by_.val * cfg.BM + m) ((base + sl.val) * cfg.BK + r)))) ∧
        (∀ r < cfg.BK, ∀ n < cfg.BN,
          s'.mem.cell ((cfg.bSharedRegion by_ bx sl).addrAt [r, n]) =
            .of .fp16 (some (B ((base + sl.val) * cfg.BK + r) (bx.val * cfg.BN + n))))) ∧
      (∀ p, (∀ sl, p ∉ (cfg.aSharedRegion by_ bx sl).addrs) →
            (∀ sl, p ∉ (cfg.bSharedRegion by_ bx sl).addrs) →
            (∀ sl, p ≠ cfg.fullBar by_ bx sl) →
            s'.mem.cell p = s.mem.cell p) := by
  induction d with
  | zero =>
    refine ⟨[], s, .nil _, ?_, hpend,
      fun _ h => absurd h (Nat.not_lt_zero _),
      fun sl _ => hFull sl,
      fun _ h => absurd h (Nat.not_lt_zero _),
      fun _ _ _ _ => rfl⟩
    funext a; by_cases ha : a = cfg.prodActor by_ bx
    · subst ha; simp [hPpc]
    · simp [ha]
  | succ k ih =>
    obtain ⟨cs₁, s₁, hr₁, hPc1, hPend1, hFullLt, hFullGe, hSh1, hFrame1⟩ :=
      ih (by omega) (by omega)
    have hP1 : s₁.pc (cfg.prodActor by_ bx) = some (.ready (.prodWait (base + k))) := by
      rw [hPc1]; simp
    have hSlotEq : (cfg.slot (base + k)).val = k := by
      simp only [GemmConfig.slot]
      rw [Nat.add_mod, hdiv, Nat.zero_add, Nat.mod_mod, Nat.mod_eq_of_lt (by omega)]
    have hDivEq : (base + k) / cfg.stages = base / cfg.stages := by
      have hbd : base = cfg.stages * (base / cfg.stages) := by
        have := Nat.div_add_mod base cfg.stages; omega
      conv_lhs => rw [hbd, Nat.mul_add_div cfg.stages_pos, Nat.div_eq_of_lt (by omega : k < cfg.stages), Nat.add_zero]
    have hleP : upstreamOddEmptyThreshold cfg (base + k) ≤ (base / cfg.stages) * cfg.emptyWeight := by
      unfold upstreamOddEmptyThreshold
      split_ifs with heq
      · have hq : (base + k) / cfg.stages = cfg.stages := by rw [heq, Nat.mul_div_cancel _ cfg.stages_pos]
        rw [← hDivEq, hq]; exact Nat.mul_le_mul_right _ (by omega)
      · rw [hDivEq]
    have hA1 : ∀ i < cfg.M, ∀ j < cfg.K, s₁.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
      intro i hi j hj
      rw [hFrame1 _
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun _ h => by cases h)]
      exact hA i hi j hj
    have hB1 : ∀ i < cfg.K, ∀ j < cfg.N, s₁.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
      intro i hi j hj
      rw [hFrame1 _
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun _ h => by cases h)]
      exact hB i hi j hj
    have hEmpty1 : s₁.mem.cell (cfg.emptyBar by_ bx (cfg.slot (base + k))) =
        .of .nat ((base / cfg.stages) * cfg.emptyWeight) := by
      rw [hFrame1 _
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
        (fun sl => (cfg.fullBar_ne_emptyBar by_ by_ bx bx sl _).symm)]
      exact hEmpty _
    have htp1 : TracePendingOk s₁ := run_tracePending_from htp hr₁
    obtain ⟨cs₂, s₂, hr₂, hPc2, hPend2, hFull2, hA2, hB2, hOther2⟩ :=
      exec_prod_iter cfg A B s₁ by_ bx (base + k) (base / cfg.stages) (base / cfg.stages)
        (by omega) htp1 hP1 hPend1 hA1 hB1 (hFullGe _ (by omega)) hEmpty1 hleP
    refine ⟨cs₁ ++ cs₂, s₂, run_append hr₁ hr₂, ?_, hPend2, ?_, ?_, ?_, ?_⟩
    · funext a; by_cases ha : a = cfg.prodActor by_ bx
      · subst ha; rw [hPc2]; simp [Nat.add_assoc]
      · rw [hPc2, Function.update_of_ne ha, hPc1, Function.update_of_ne ha, Function.update_of_ne ha]
    · intro sl hsl
      by_cases heq : sl = cfg.slot (base + k)
      · subst heq; exact hFull2
      · have hlt : sl.val < k := by
          have : sl.val ≠ k := fun e => heq (Fin.ext (by omega))
          omega
        rw [hOther2 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.fullBar] at this)
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.fullBar] at this)
          (fun h => heq (by have := cfg.fullBar_inj h; exact this.2.2))]
        exact hFullLt sl hlt
    · intro sl hsl
      have hne : sl ≠ cfg.slot (base + k) := fun e => by rw [e] at hsl; omega
      rw [hOther2 _
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.fullBar] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.fullBar] at this)
        (fun h => hne (by have := cfg.fullBar_inj h; exact this.2.2))]
      exact hFullGe sl (by omega)
    · intro sl hsl
      by_cases heq : sl = cfg.slot (base + k)
      · subst heq; rw [hSlotEq]; exact ⟨hA2, hB2⟩
      · have hlt : sl.val < k := by
          have : sl.val ≠ k := fun e => heq (Fin.ext (by omega))
          omega
        obtain ⟨hAo, hBo⟩ := hSh1 sl hlt
        constructor
        · intro m hm r hr
          rw [hOther2 _
            (fun hm' => by
              have hmem1 : (cfg.aSharedRegion by_ bx sl).addrAt [m, r] ∈ (cfg.aSharedRegion by_ bx sl).addrs :=
                cfg.mem_aSharedRegion_addrs.2 ⟨m, r, hm, hr, rfl⟩
              exact heq (cfg.aSharedRegion_disjoint hmem1 hm').2.2)
            (fun hm' => by
              obtain ⟨r', n', _, _, h⟩ := cfg.mem_bSharedRegion_addrs.1 hm'
              exact aShared_disj_bShared by_ by_ bx bx sl _ m r r' n' h)
            (fun h => by have := congrArg Addr.space h; simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.fullBar] at this)]
          exact hAo m hm r hr
        · intro r hr n hn
          rw [hOther2 _
            (fun hm' => by
              obtain ⟨m', r', _, _, h⟩ := cfg.mem_aSharedRegion_addrs.1 hm'
              exact aShared_disj_bShared by_ by_ bx bx _ sl m' r' r n h.symm)
            (fun hm' => by
              have hmem1 : (cfg.bSharedRegion by_ bx sl).addrAt [r, n] ∈ (cfg.bSharedRegion by_ bx sl).addrs :=
                cfg.mem_bSharedRegion_addrs.2 ⟨r, n, hr, hn, rfl⟩
              exact heq (cfg.bSharedRegion_disjoint hmem1 hm').2.2)
            (fun h => by have := congrArg Addr.space h; simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.fullBar] at this)]
          exact hBo r hr n hn
    · intro p hna hnb hnf
      rw [hOther2 p (hna _) (hnb _) (hnf _), hFrame1 p hna hnb hnf]

private theorem hb_lt_neg {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (hb : HB l h p i j) : i < j := by
  induction hb with
  | single e => exact e.choose_spec.choose_spec.2.2.1
  | tail _ e ih => exact Nat.lt_trans ih e.choose_spec.choose_spec.2.2.1

/-- Adjacent-index HB refutation: a `.delivered` occurrence immediately before a `.segment`
occurrence can NEVER have an `HB` edge between them (`x.program? = none` and `y.event? = none`). -/
private theorem no_hb_delivered_to_adjacent_segment {P : Type} {l : Launch P} {h : History}
    {p : Addr} {i : Nat} {a b : Agent} {tr : Transfer} {st : Nat} {rSet wSet : Set Addr}
    (hi : h[i]? = some (.delivered a tr st))
    (hj : h[i + 1]? = some (.segment b rSet wSet)) :
    ¬ HB l h p i (i + 1) := by
  intro hb
  have hdir : DirectHB l h p i (i + 1) := by
    cases hb with
    | single e => exact e
    | tail hb' e =>
      have h1 := hb_lt_neg hb'
      have h2 := e.choose_spec.choose_spec.2.2.1
      omega
  obtain ⟨x, y, hx, hy, _, hdisj⟩ := hdir
  rw [hi] at hx; injection hx with hx; subst hx
  rw [hj] at hy; injection hy with hy; subst hy
  rcases hdisj with ⟨_, hxP, _⟩ | hround | ⟨_, _, _, hyD⟩ | ⟨_, _, _, _, _, hyE, _⟩ | hcnt | hbar | hq
  · simp [Occurrence.program?] at hxP
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hround
    rw [hj] at hdst; simp [Occurrence.event?] at hdst
  · cases hyD
  · simp [Occurrence.event?] at hyE
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hdst, _⟩ := hcnt
    rw [hj] at hdst; simp [Occurrence.event?] at hdst
  · obtain ⟨_, _, _, _, hdst, _⟩ := BarrierCompletionEdge.target hbar
    rw [hj] at hdst; simp [Occurrence.event?] at hdst
  · obtain ⟨_, _, _, _, hdst, _⟩ := QuietCompletionEdge.target hq
    rw [hj] at hdst; simp [Occurrence.event?] at hdst

/-- **Full S4 GEMM `DataRace` for EVERY odd `num_stages` (`stages % 2 = 1`, `stages * stages < numK`):**
Under PTX `lowBit` lowering of upstream `(ko // stages) % stages`, at `ko = stages * stages`,
the producer passes its empty wait on slot `0` early (seeing `emptyBar[0] = stages - 1`, even)
and delivers `tmaA (stages * stages)` writing `A_shared[0]` without any synchronizing edge before
the consumer's `T.gemm` reads `A_shared[0]` for iteration `stages * (stages - 1)`. -/
theorem upstreamOddLaunch_dataRace (cfg : GemmConfig) (hodd : cfg.stages % 2 = 1)
    (hK : cfg.stages * cfg.stages < cfg.numK)
    (A B : Nat → Nat → ℝ) (init : DistState) (hinit : cfg.ValidGemmInit A B init) :
    ∃ sched final,
      Run (upstreamOddLaunch cfg) ((upstreamOddLaunch cfg).initial init) sched final ∧
      DataRace (upstreamOddLaunch cfg) final.history := by
  let by0 : Fin cfg.numM := ⟨0, cfg.numM_pos⟩
  let bx0 : Fin cfg.numN := ⟨0, cfg.numN_pos⟩
  let pAct := cfg.prodActor by0 bx0
  let cAct := cfg.consActor by0 bx0
  let sl0 : Fin cfg.stages := ⟨0, cfg.stages_pos⟩
  let M := cfg.stages * cfg.stages
  let base := cfg.stages * (cfg.stages - 1)
  have hbase_add : base + cfg.stages = M := by
    dsimp only [base, M]
    have hpos := cfg.stages_pos
    have : cfg.stages - 1 + 1 = cfg.stages := by omega
    calc cfg.stages * (cfg.stages - 1) + cfg.stages
        = cfg.stages * (cfg.stages - 1 + 1) := by rw [Nat.mul_add, Nat.mul_one]
      _ = cfg.stages * cfg.stages := by rw [this]
  have hbase_div : base / cfg.stages = cfg.stages - 1 := by
    dsimp only [base]
    rw [Nat.mul_comm, Nat.mul_div_cancel _ cfg.stages_pos]
  have hbase_mod : base % cfg.stages = 0 := by
    dsimp only [base]; exact Nat.mul_mod_right _ _
  have hslot_base : cfg.slot base = sl0 := Fin.ext (by simp [GemmConfig.slot, sl0, hbase_mod])
  have hslot_M : cfg.slot M = sl0 := Fin.ext (by simp [GemmConfig.slot, sl0, M])
  let s0 := (upstreamOddLaunch cfg).initial init
  have htp0 : TracePendingOk s0 := fun _ => by simp [s0, Launch.initial, Machine.trace]
  -- Step 1: run iterations 0 .. base - 1 sequentially on CTA (0, 0)
  obtain ⟨cs1, s1, hr1, hP1, hC1, _, hPend1, hFull1, hEmpty1, _, hCLoc1, hFrame1⟩ :=
    exec_seq_prefix cfg A B s0 by0 bx0 base (by omega) htp0
      (by simp [s0, Launch.initial, upstreamOddLaunch, GemmConfig.prodActor])
      (by simp [s0, Launch.initial, upstreamOddLaunch, GemmConfig.consActor])
      rfl hinit.aInit hinit.bInit (hinit.fullZero by0 bx0) (hinit.emptyZero by0 bx0)
  have htp1 : TracePendingOk s1 := run_tracePending_from htp0 hr1
  have hUsesBase : ∀ sl : Fin cfg.stages, uses cfg.stages base sl = cfg.stages - 1 := fun sl => by
    simp [uses, hbase_div, hbase_mod]
  have hA1 : ∀ i < cfg.M, ∀ j < cfg.K, s1.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
    intro i hi j hj
    rw [hFrame1 _
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.aGlobalAddr] at this)
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.aGlobalAddr] at this)
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.aGlobalAddr] at this)
      (fun _ h => by cases h) (fun _ h => by cases h)]
    exact hinit.aInit i hi j hj
  have hB1 : ∀ i < cfg.K, ∀ j < cfg.N, s1.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
    intro i hi j hj
    rw [hFrame1 _
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.bGlobalAddr] at this)
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.bGlobalAddr] at this)
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.bGlobalAddr] at this)
      (fun _ h => by cases h) (fun _ h => by cases h)]
    exact hinit.bInit i hi j hj
  -- Step 2: producer runs base .. M - 1 alone (fills all `stages` slots, consumer still at `base`)
  obtain ⟨cs2, s2, hr2, hPc2, hPend2, hFull2, _, _, hFrame2⟩ :=
    exec_prod_only_range cfg A B s1 by0 bx0 base cfg.stages hbase_mod (Nat.le_refl _)
      (by omega) htp1 hP1 hPend1 hA1 hB1
      (fun sl => by rw [hbase_div]; simpa [hUsesBase sl] using hFull1 sl)
      (fun sl => by rw [hbase_div]; simpa [hUsesBase sl] using hEmpty1 sl)
  have htp2 : TracePendingOk s2 := run_tracePending_from htp1 hr2
  have hP2 : s2.pc pAct = some (.ready (.prodWait M)) := by
    rw [hPc2, Function.update_self, hbase_add]
  have hC2 : s2.pc cAct = some (.ready (.consWait base)) := by
    rw [hPc2, Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0).symm, hC1]
  have hFull2_0 : s2.mem.cell (cfg.fullBar by0 bx0 sl0) = .of .nat (cfg.stages * cfg.fullWeight) := by
    have h := hFull2 sl0 cfg.stages_pos
    rw [hbase_div, (by omega : cfg.stages - 1 + 1 = cfg.stages)] at h
    exact h
  have hEmpty2_0 : s2.mem.cell (cfg.emptyBar by0 bx0 sl0) = .of .nat ((cfg.stages - 1) * cfg.emptyWeight) := by
    rw [hFrame2 _
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
      (fun sl => (cfg.fullBar_ne_emptyBar by0 by0 bx0 bx0 sl sl0).symm)]
    simpa [hUsesBase sl0] using hEmpty1 sl0
  -- Step 3: consumer runs segment consWait base (clear if base = 0 else empty) -> waiting consFullWait base
  have hC3Step : ∃ s3, step (upstreamOddLaunch cfg) s2 (.agent cAct) s3 ∧
      s3.pc = Function.update s2.pc cAct
        (some (.waiting (upstreamOddConsFullWaitEm cfg by0 bx0 base) [] (fun _ => .consGemm base))) ∧
      s3.pending = [] ∧
      s3.mem.cell (cfg.fullBar by0 bx0 sl0) = .of .nat (cfg.stages * cfg.fullWeight) ∧
      s3.mem.cell (cfg.emptyBar by0 bx0 sl0) = .of .nat ((cfg.stages - 1) * cfg.emptyWeight) := by
    by_cases hb0 : base = 0
    · have hnumK0 : cfg.numK ≠ 0 := by omega
      obtain ⟨σ₃, hrun3⟩ := Option.isSome_iff_exists.1
        (cfg.clearContract_run_isSome (agent := cAct) rfl s2.mem)
      have hsegRun : (cfg.clearContract cAct by0 bx0).segment =
          ((upstreamOddLaunch cfg).program cAct).segment (.consWait base) := by
        simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, hb0, hnumK0]
      have st3 : step (upstreamOddLaunch cfg) s2 (.agent cAct) _ :=
        step.segment hC2 hsegRun rfl
          (fun p hp => ⟨by
            rcases hp with hr | hw
            · exact False.elim hr
            · have hm := mem_cells.1 (cfg.clearContract_writes_subset cAct by0 bx0 s2.mem hw)
              have hsp := space_of_mem_addrs hm
              simp only [GemmConfig.cLocalRegion] at hsp
              cases p with | mk sp reg off =>
                dsimp only at hsp; subst hsp
                exact accessibleAt_fragment _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?]),
            no_inFlight_of_pending_nil htp2 hPend2 p⟩)
          hrun3
      refine ⟨_, st3, ?_, hPend2, ?_, ?_⟩
      · simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, Next.cursor, (by omega : base < cfg.numK)]
      · rw [(cfg.clearContract_sound cAct by0 bx0).frame hrun3 (fun hw => by
          have := space_of_mem_addrs (mem_cells.1 (cfg.clearContract_writes_subset cAct by0 bx0 s2.mem hw))
          simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)]
        exact hFull2_0
      · rw [(cfg.clearContract_sound cAct by0 bx0).frame hrun3 (fun hw => by
          have := space_of_mem_addrs (mem_cells.1 (cfg.clearContract_writes_subset cAct by0 bx0 s2.mem hw))
          simp [GemmConfig.cLocalRegion, GemmConfig.emptyBar] at this)]
        exact hEmpty2_0
    · have hsegRun : emptySegment cAct =
          ((upstreamOddLaunch cfg).program cAct).segment (.consWait base) := by
        simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, hb0, (by omega : base < cfg.numK)]
      have st3 : step (upstreamOddLaunch cfg) s2 (.agent cAct) _ :=
        step.segment hC2 hsegRun rfl (fun _ hp => by simp [emptySegment] at hp) rfl
      refine ⟨_, st3, ?_, hPend2, hFull2_0, hEmpty2_0⟩
      simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, Next.cursor, (by omega : base < cfg.numK)]
  obtain ⟨s3, st3, hPc3, hPend3, hFull3_0, hEmpty3_0⟩ := hC3Step
  have htp3 : TracePendingOk s3 := step_tracePending htp2 st3
  have hC3 : s3.pc cAct = some (.waiting (upstreamOddConsFullWaitEm cfg by0 bx0 base) []
      (fun _ => .consGemm base)) := by rw [hPc3]; simp
  -- Step 4: consumer fires consFullWait base -> ready (consGemm base)
  have hleBase : upstreamOddFullThreshold cfg base ≤ cfg.stages * cfg.fullWeight := by
    unfold upstreamOddFullThreshold
    rw [if_neg (by omega : base ≠ cfg.stages * cfg.stages), hbase_div,
        (by omega : cfg.stages - 1 + 1 = cfg.stages)]
  have st4 : step (upstreamOddLaunch cfg) s3 (.agent cAct) _ :=
    step.fire hC3
      (fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx
        simp [upstreamOddConsFullWaitEm, cAct, GemmConfig.consActor, GemmConfig.consWaitThread, Agent.within])
      (fireGroup_one
        (fun k p m hm => by
          simp only [upstreamOddConsFullWaitEm, Event.accesses, List.mem_singleton] at hm
          cases hm
          exact accessibleAt_barrier _ _ _ _ _ (by simp [upstreamOddConsFullWaitEm, GemmConfig.consWaitThread, Agent.cta?]))
        (fun _ p _ _ => no_inFlight_of_pending_nil htp3 hPend3 p)
        (not_pendingFence_of_nil (s := s3.toMachine) hPend3 _)
        (wait_word_fire cfg s3 _ _ _ _ (by rw [hslot_base]; exact hFull3_0) hleBase))
  set s4 : Config WsPC := _
  have htp4 : TracePendingOk s4 := step_tracePending htp3 st4
  have hC4 : s4.pc cAct = some (.ready (.consGemm base)) := by simp [s4]
  have hP4 : s4.pc pAct = some (.ready (.prodWait M)) := by
    simp only [s4]
    rw [Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0),
        hPc3, Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0), hP2]
  -- Step 5: producer segments prodWait M -> waiting prodEmptyWait M
  have st5 : step (upstreamOddLaunch cfg) s4 (.agent pAct) _ :=
    step.segment (seg := emptySegment pAct) hP4
      (by simp [upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram])
      rfl (fun _ hp => by simp [emptySegment] at hp) rfl
  set s5 : Config WsPC := _
  have htp5 : TracePendingOk s5 := step_tracePending htp4 st5
  have hP5 : s5.pc pAct = some (.waiting (upstreamOddProdEmptyWaitEm cfg by0 bx0 M) []
      (fun _ => .prodIssueA M)) := by
    simp [s5, upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram, Next.cursor,
      M, hK]
  -- Step 6: producer fires premature prodEmptyWait M (enabled because emptyBar[0] = (stages - 1) * emptyWeight!)
  have hleM : upstreamOddEmptyThreshold cfg M ≤ (cfg.stages - 1) * cfg.emptyWeight := by
    simp [upstreamOddEmptyThreshold, M]
  have st6 : step (upstreamOddLaunch cfg) s5 (.agent pAct) _ :=
    step.fire hP5
      (fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx
        simp [upstreamOddProdEmptyWaitEm, pAct, GemmConfig.prodActor, GemmConfig.prodWaitThread, Agent.within])
      (fireGroup_one
        (fun k p m hm => by
          simp only [upstreamOddProdEmptyWaitEm, Event.accesses, List.mem_singleton] at hm
          cases hm
          exact accessibleAt_barrier _ _ _ _ _ (by simp [upstreamOddProdEmptyWaitEm, GemmConfig.prodWaitThread, Agent.cta?]))
        (fun _ p _ _ => no_inFlight_of_pending_nil htp5 hPend3 p)
        (not_pendingFence_of_nil (s := s5.toMachine) hPend3 _)
        (wait_word_fire cfg s5 _ _ _ _ (by rw [hslot_M]; exact hEmpty3_0) hleM))
  set s6 : Config WsPC := _
  have htp6 : TracePendingOk s6 := step_tracePending htp5 st6
  have hP6 : s6.pc pAct = some (.ready (.prodIssueA M)) := by simp [s6]
  -- Step 7: producer segments prodIssueA M -> waiting prodTmaA M
  have st7 : step (upstreamOddLaunch cfg) s6 (.agent pAct) _ :=
    step.segment (seg := emptySegment pAct) hP6
      (by simp [upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram])
      rfl (fun _ hp => by simp [emptySegment] at hp) rfl
  set s7 : Config WsPC := _
  have htp7 : TracePendingOk s7 := step_tracePending htp6 st7
  have hP7 : s7.pc pAct = some (.waiting (upstreamOddProdTmaAEm cfg by0 bx0 M) []
      (fun _ => .prodIssueB M)) := by
    simp [s7, upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram, Next.cursor]
  -- Step 8: producer fires prodTmaA M (enqueues tmaATransfer by0 bx0 M into s8.pending!)
  have st8 : step (upstreamOddLaunch cfg) s7 (.agent pAct) _ :=
    step.fire hP7
      (fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx
        simp [upstreamOddProdTmaAEm, pAct, GemmConfig.prodActor, Agent.within])
      (fireGroup_one
        (fun _ _ _ hm => by simp [upstreamOddProdTmaAEm, Event.accesses, GemmConfig.tmaATransfer] at hm)
        (fun _ _ _ hm => by simp [upstreamOddProdTmaAEm, Event.accesses, GemmConfig.tmaATransfer] at hm)
        (not_pendingFence_of_nil (s := s7.toMachine) hPend3 _)
        (Fire.initiate pAct (cfg.tmaATransfer by0 bx0 M)
          (by simp [GemmConfig.tmaATransfer, Region.addrs, GemmConfig.aTileRegion,
            GemmConfig.aSharedRegion, Region.extents, denseAxes])))
  set s8 : Config WsPC := _
  have htp8 : TracePendingOk s8 := step_tracePending htp7 st8
  -- Step 9: deliver tmaA M (writes A_shared[0], appended at idx = s8.history.length, clears pending!)
  have st9 := deliver_tmaA_step cfg s8 by0 bx0 M s7.history.length (cfg.stages * cfg.fullWeight)
    (by simp [s8, s7, s6, s5, s4, hPend3, pAct, GemmConfig.tmaATransfer])
    (by rw [hslot_M]; exact hFull3_0)
  set s9 : Config WsPC := _
  have htp9 : TracePendingOk s9 := step_tracePending htp8 st9
  have hC9 : s9.pc cAct = some (.ready (.consGemm base)) := by
    simp only [s9, s8, s7, s6, s5]
    rw [Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0).symm,
        Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0).symm,
        Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0).symm,
        Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0).symm, hC4]
  -- Step 10: consumer executes consGemm base segment (reads A_shared[0], appended at idx + 1!)
  have hgemmRun : ((cfg.tileGemmContract cAct by0 bx0 (cfg.slot base)).run s9.mem).isSome := by
    dsimp only [GemmConfig.tileGemmContract]
    rw [gemmContract_run_isSome]
    exact cfg.tileGemmContract_admits (agent := cAct) (by_ := by0) (bx := bx0) (s := cfg.slot base) rfl
  obtain ⟨σ₁₀, hrun10⟩ := Option.isSome_iff_exists.1 hgemmRun
  have hseg10 : (cfg.tileGemmContract cAct by0 bx0 (cfg.slot base)).segment =
      ((upstreamOddLaunch cfg).program cAct).segment (.consGemm base) := by
    simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram]
  have st10 : step (upstreamOddLaunch cfg) s9 (.agent cAct) _ :=
    step.segment hC9 hseg10 rfl
      (fun p hp => ⟨by
        rcases hp with hr | hw
        · rcases hr with (hA | hB) | hC
          · have hsp := space_of_mem_addrs (mem_cells.1 hA)
            simp only [GemmConfig.aSharedRegion] at hsp
            cases p with | mk sp reg off =>
              dsimp only at hsp; subst hsp
              exact accessibleAt_shared _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?])
          · have hsp := space_of_mem_addrs (mem_cells.1 hB)
            simp only [GemmConfig.bSharedRegion] at hsp
            cases p with | mk sp reg off =>
              dsimp only at hsp; subst hsp
              exact accessibleAt_shared _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?])
          · have hsp := space_of_mem_addrs (mem_cells.1 hC)
            simp only [GemmConfig.cLocalRegion] at hsp
            cases p with | mk sp reg off =>
              dsimp only at hsp; subst hsp
              exact accessibleAt_fragment _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?])
        · dsimp only [GemmConfig.tileGemmContract, Contract.segment] at hw
          have hm := mem_cells.1 (gemmContract_writes_subset supportConservative cAct
            (cfg.aSharedRegion by0 bx0 (cfg.slot base)) (cfg.bSharedRegion by0 bx0 (cfg.slot base))
            (cfg.cLocalRegion by0 bx0) [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN]
            Bool.false Bool.false Bool.false s9.mem hw)
          have hsp := space_of_mem_addrs hm
          simp only [GemmConfig.cLocalRegion] at hsp
          cases p with | mk sp reg off =>
            dsimp only at hsp; subst hsp
            exact accessibleAt_fragment _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?]),
        no_inFlight_of_pending_nil htp9 rfl p⟩)
      hrun10
  set s10 : Config WsPC := _
  have hrun : Run (upstreamOddLaunch cfg) s0 _ s10 :=
    run_append (run_append hr1 hr2)
      (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.cons st7 (.cons st8 (.cons st9 (.cons st10 (.nil _)))))))))
  -- Exhibit the S4 DataRace at (idx, idx + 1) on (aSharedRegion by0 bx0 sl0).addrAt [0, 0]!
  let idx := s8.history.length
  let raceCell := (cfg.aSharedRegion by0 bx0 sl0).addrAt [0, 0]
  have hHist9 : s9.history = s8.history ++ [.delivered pAct (cfg.tmaATransfer by0 bx0 M) s7.history.length] := rfl
  have hHist10 : s10.history = s9.history ++
      [.segment cAct (((cfg.tileGemmContract cAct by0 bx0 (cfg.slot base)).segment).reads s9.mem)
        (((cfg.tileGemmContract cAct by0 bx0 (cfg.slot base)).segment).writes s9.mem)] := rfl
  have hGetI : s10.history[idx]? = some (.delivered pAct (cfg.tmaATransfer by0 bx0 M) s7.history.length) := by
    rw [hHist10, hHist9, List.append_assoc, List.getElem?_append_right (Nat.le_refl _)]
    simp
  have hGetJ : s10.history[idx + 1]? = some (.segment cAct
      (((cfg.tileGemmContract cAct by0 bx0 (cfg.slot base)).segment).reads s9.mem)
      (((cfg.tileGemmContract cAct by0 bx0 (cfg.slot base)).segment).writes s9.mem)) := by
    rw [hHist10, hHist9, List.append_assoc, List.getElem?_append_right (by omega : idx ≤ idx + 1)]
    simp [idx]
  have hMemCell : raceCell ∈ (cfg.aSharedRegion by0 bx0 sl0).addrs :=
    cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩
  have hAccI : (Occurrence.delivered pAct (cfg.tmaATransfer by0 bx0 M) s7.history.length).access
      raceCell .store .plain := by
    simp only [Occurrence.access, Event.accesses, GemmConfig.tmaATransfer, hslot_M,
      List.mem_append, List.mem_map]
    exact Or.inl (Or.inl ⟨raceCell, hMemCell, rfl⟩)
  have hAccJ : (Occurrence.segment cAct
      (((cfg.tileGemmContract cAct by0 bx0 (cfg.slot base)).segment).reads s9.mem)
      (((cfg.tileGemmContract cAct by0 bx0 (cfg.slot base)).segment).writes s9.mem)).access
      raceCell .load .plain := by
    simp only [Occurrence.access, hslot_base, GemmConfig.tileGemmContract, Contract.segment,
      gemmContract]
    exact Or.inl (Or.inl (mem_cells.2 hMemCell))
  refine ⟨_, s10, hrun,
    idx, idx + 1, _, _, raceCell, .store, .load, .plain, .plain,
    Nat.lt_succ_self idx, hGetI, hGetJ, hAccI, hAccJ, Or.inl rfl,
    by simp [Mode.AtomicFor],
    no_hb_delivered_to_adjacent_segment hGetI hGetJ⟩

theorem upstreamOddLaunch_not_drf (cfg : GemmConfig) (hodd : cfg.stages % 2 = 1)
    (hK : cfg.stages * cfg.stages < cfg.numK)
    (A B : Nat → Nat → ℝ) (init : DistState) (hinit : cfg.ValidGemmInit A B init) :
    ¬ DRF (upstreamOddLaunch cfg) init := by
  intro hdrf
  obtain ⟨sched, final, hrun, hrace⟩ := upstreamOddLaunch_dataRace cfg hodd hK A B init hinit
  exact hdrf sched final hrun hrace

theorem upstreamOddLaunch_not_safe (cfg : GemmConfig) (hodd : cfg.stages % 2 = 1)
    (hK : cfg.stages * cfg.stages < cfg.numK)
    (A B : Nat → Nat → ℝ) (init : DistState) (hinit : cfg.ValidGemmInit A B init) :
    ¬ Safe (upstreamOddLaunch cfg) init := by
  intro hsafe
  exact upstreamOddLaunch_not_drf cfg hodd hK A B init hinit hsafe.2.1

/-! ### Complete corrupted-output schedule & `¬ DistEquiv` for EVERY odd `num_stages` -/

/-- Finish CTA `(by_, bx)` once both `prodWait numK` and `consWait numK` are reached (`numK > 0`). -/
private theorem exec_finish_cta (cfg : GemmConfig)
    (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (res : Nat → Nat → ℝ)
    (hnumK : 0 < cfg.numK)
    (htp : TracePendingOk s)
    (hPpc : s.pc (cfg.prodActor by_ bx) = some (.ready (.prodWait cfg.numK)))
    (hCpc : s.pc (cfg.consActor by_ bx) = some (.ready (.consWait cfg.numK)))
    (hpend : s.pending = [])
    (hCLoc : ∀ m < cfg.BM, ∀ n < cfg.BN,
      s.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) = .of .fp32 (some (res m n))) :
    ∃ cs s',
      Run (upstreamOddLaunch cfg) s cs s' ∧
      s'.pc (cfg.prodActor by_ bx) = none ∧
      s'.pc (cfg.consActor by_ bx) = none ∧
      (∀ a, a ≠ cfg.prodActor by_ bx → a ≠ cfg.consActor by_ bx → s'.pc a = s.pc a) ∧
      s'.pending = [] ∧
      (∀ m < cfg.BM, ∀ n < cfg.BN,
        s'.mem.cell (cfg.cGlobalAddr (by_.val * cfg.BM + m) (bx.val * cfg.BN + n)) =
          .of .fp16 (some (res m n))) ∧
      (∀ p, p ∉ (cfg.cTileRegion by_ bx).addrs → s'.mem.cell p = s.mem.cell p) := by
  let pAct := cfg.prodActor by_ bx
  let cAct := cfg.consActor by_ bx
  -- 1. producer finishes at prodWait numK
  have st1 : step (upstreamOddLaunch cfg) s (.agent pAct) _ :=
    step.segment (seg := emptySegment pAct) hPpc
      (by simp [upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram])
      rfl (fun _ hp => by simp [emptySegment] at hp) rfl
  set s1 : Config WsPC := _
  have htp1 : TracePendingOk s1 := step_tracePending htp st1
  have hP1 : s1.pc pAct = none := by
    simp [s1, upstreamOddLaunch, pAct, GemmConfig.prodActor, GemmConfig.findCta_cta, upstreamOddProdProgram, Next.cursor]
  have hC1 : s1.pc cAct = some (.ready (.consWait cfg.numK)) := by
    simp only [s1]
    rw [Function.update_of_ne (cfg.prodActor_ne_consActor by_ by_ bx bx).symm, hCpc]
  -- 2. consumer executes copyOutContract at consWait numK and finishes
  have hcopyRun : ((cfg.copyOutContract cAct by_ bx).run s1.mem).isSome := by
    unfold GemmConfig.copyOutContract
    rw [copyContract_run_isSome]
    exact cfg.copyOutContract_admits (by simp [cAct, GemmConfig.consActor, Agent.cta?])
  obtain ⟨σ₂, hrun2⟩ := Option.isSome_iff_exists.1 hcopyRun
  have hseg2 : (cfg.copyOutContract cAct by_ bx).segment =
      ((upstreamOddLaunch cfg).program cAct).segment (.consWait cfg.numK) := by
    simp [upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram]
    intro h0; omega
  have st2 : step (upstreamOddLaunch cfg) s1 (.agent cAct) _ :=
    step.segment hC1 hseg2 rfl
      (fun p hp => ⟨by
        rcases hp with hr | hw
        · have hsp := space_of_mem_addrs (mem_cells.1 hr)
          simp only [GemmConfig.cLocalRegion] at hsp
          cases p with | mk sp reg off =>
            dsimp only at hsp; subst hsp
            exact accessibleAt_fragment _ _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.cta?])
        · have hm := mem_cells.1 (copyContract_writes_subset .triv cAct
            (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx) s1.mem hw)
          have hsp := space_of_mem_addrs hm
          simp only [GemmConfig.cTileRegion] at hsp
          cases p with | mk sp reg off =>
            dsimp only at hsp; subst hsp
            exact accessibleAt_global0 _ _ _ _ (by simp [cAct, GemmConfig.consActor, Agent.rankOf, GemmConfig.cta]),
        no_inFlight_of_pending_nil htp1 hpend p⟩)
      hrun2
  set s2 : Config WsPC := _
  refine ⟨[.agent pAct, .agent cAct], s2, .cons st1 (.cons st2 (.nil _)), ?_, ?_, ?_, hpend, ?_, ?_⟩
  · simp only [s2]
    rw [Function.update_of_ne (cfg.prodActor_ne_consActor by_ by_ bx bx), hP1]
  · simp [s2, upstreamOddLaunch, cAct, GemmConfig.consActor, GemmConfig.findCta_cta, upstreamOddConsProgram, Next.cursor]
  · intro a haP haC
    simp only [s2, s1]
    rw [Function.update_of_ne haC, Function.update_of_ne haP]
  · intro m hm n hn
    have hselS : (cfg.cLocalRegion by_ bx).select ([m, n].map fun i => .point (Int.ofNat i)) =
        .ok { cfg.cLocalRegion by_ bx with base := (cfg.cLocalRegion by_ bx).addrAt [m, n], axes := [] } :=
      select_points.2 ⟨by simp [GemmConfig.cLocalRegion, Region.extents, denseAxes, inBounds, hm, hn], rfl⟩
    have hselD : (cfg.cTileRegion by_ bx).select ([m, n].map fun i => .point (Int.ofNat i)) =
        .ok { cfg.cTileRegion by_ bx with base := (cfg.cTileRegion by_ bx).addrAt [m, n], axes := [] } :=
      select_points.2 ⟨by simp [GemmConfig.cTileRegion, Region.extents, inBounds, hm, hn], rfl⟩
    have hrd := copyContract_read_store .triv cAct (sf := .fp32) (df := .fp16) rfl rfl rfl hrun2 hselS hselD
    dsimp only at hrd
    change σ₂.cell _ = _
    rw [← cfg.cTileRegion_addrAt, hrd, hCLoc m hm n hn]
    simp [readFloat, floatCell, RoundingModel.triv, MemCell.readAs, MemCell.of,
      FloatDType.toWithBot]
  · intro p hp
    exact (copyContract_sound .triv _ _ _).frame hrun2
      (fun hw => hp (mem_cells.1 (copyContract_writes_subset .triv cAct
        (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx) s1.mem hw)))

/-- Run remaining iterations `start .. start + len - 1` sequentially on CTA `(by_, bx)` starting from
synced state at iteration `start` (`start > 0`) with accumulated sum `acc`, preserving `fullBar`/`emptyBar`. -/
private theorem exec_seq_suffix_full (cfg : GemmConfig) (A B : Nat → Nat → ℝ)
    (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (start len : Nat) (acc : Nat → Nat → ℝ)
    (hstart : 0 < start) (hlen : start + len ≤ cfg.numK)
    (htp : TracePendingOk s)
    (hPpc : s.pc (cfg.prodActor by_ bx) = some (.ready (.prodWait start)))
    (hCpc : s.pc (cfg.consActor by_ bx) = some (.ready (.consWait start)))
    (hpend : s.pending = [])
    (hA : ∀ i < cfg.M, ∀ j < cfg.K, s.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)))
    (hB : ∀ i < cfg.K, ∀ j < cfg.N, s.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)))
    (hFull : ∀ sl, s.mem.cell (cfg.fullBar by_ bx sl) = .of .nat (uses cfg.stages start sl * cfg.fullWeight))
    (hEmpty : ∀ sl, s.mem.cell (cfg.emptyBar by_ bx sl) = .of .nat (uses cfg.stages start sl * cfg.emptyWeight))
    (hCLoc : ∀ m < cfg.BM, ∀ n < cfg.BN,
      s.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) = .of .fp32 (some (acc m n))) :
    ∃ cs s',
      Run (upstreamOddLaunch cfg) s cs s' ∧
      s'.pc (cfg.prodActor by_ bx) = some (.ready (.prodWait (start + len))) ∧
      s'.pc (cfg.consActor by_ bx) = some (.ready (.consWait (start + len))) ∧
      (∀ a, a ≠ cfg.prodActor by_ bx → a ≠ cfg.consActor by_ bx → s'.pc a = s.pc a) ∧
      s'.pending = [] ∧
      (∀ sl, s'.mem.cell (cfg.fullBar by_ bx sl) = .of .nat (uses cfg.stages (start + len) sl * cfg.fullWeight)) ∧
      (∀ sl, s'.mem.cell (cfg.emptyBar by_ bx sl) = .of .nat (uses cfg.stages (start + len) sl * cfg.emptyWeight)) ∧
      (∀ m < cfg.BM, ∀ n < cfg.BN,
        s'.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
          .of .fp32 (some (acc m n + ∑ d ∈ Finset.range len, cfg.tileDot A B by_ bx (start + d) m n))) ∧
      (∀ p, (∀ sl, p ∉ (cfg.aSharedRegion by_ bx sl).addrs) →
            (∀ sl, p ∉ (cfg.bSharedRegion by_ bx sl).addrs) →
            p ∉ (cfg.cLocalRegion by_ bx).addrs →
            (∀ sl, p ≠ cfg.fullBar by_ bx sl) →
            (∀ sl, p ≠ cfg.emptyBar by_ bx sl) →
            s'.mem.cell p = s.mem.cell p) := by
  induction len with
  | zero =>
    refine ⟨[], s, .nil _, hPpc, hCpc, fun _ _ _ => rfl, hpend, hFull, hEmpty,
      fun m hm n hn => by simp [hCLoc m hm n hn],
      fun _ _ _ _ _ _ => rfl⟩
  | succ d ih =>
    obtain ⟨cs₁, s₁, hr₁, hP1, hC1, hPcOther1, hPend1, hFull1, hEmpty1, hCLoc1, hFrame1⟩ :=
      ih (by omega)
    let ko := start + d
    have hA1 : ∀ i < cfg.M, ∀ j < cfg.K, s₁.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
      intro i hi j hj
      rw [hFrame1 _
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.aGlobalAddr] at this)
        (fun _ h => by cases h) (fun _ h => by cases h)]
      exact hA i hi j hj
    have hB1 : ∀ i < cfg.K, ∀ j < cfg.N, s₁.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
      intro i hi j hj
      rw [hFrame1 _
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.bGlobalAddr] at this)
        (fun _ h => by cases h) (fun _ h => by cases h)]
      exact hB i hi j hj
    have hu : uses cfg.stages ko (cfg.slot ko) = ko / cfg.stages := uses_slot ko (cfg.slot ko) rfl
    have hleP : upstreamOddEmptyThreshold cfg ko ≤ uses cfg.stages ko (cfg.slot ko) * cfg.emptyWeight := by
      rw [hu]; unfold upstreamOddEmptyThreshold
      split_ifs with heq
      · rw [heq, Nat.mul_div_cancel _ cfg.stages_pos]; exact Nat.mul_le_mul_right _ (by omega)
      · exact Nat.le_refl _
    have htp1 : TracePendingOk s₁ := run_tracePending_from htp hr₁
    obtain ⟨cs₂, s₂, hr₂, hPc2, hPend2, hFull2, hA2, hB2, hOther2⟩ :=
      exec_prod_iter cfg A B s₁ by_ bx ko (uses cfg.stages ko (cfg.slot ko))
        (uses cfg.stages ko (cfg.slot ko)) (by omega) htp1 hP1 hPend1 hA1 hB1 (hFull1 _) (hEmpty1 _) hleP
    have htp2 : TracePendingOk s₂ := run_tracePending_from htp1 hr₂
    have hC2 : s₂.pc (cfg.consActor by_ bx) = some (.ready (.consWait ko)) := by
      rw [hPc2, Function.update_of_ne (cfg.prodActor_ne_consActor by_ by_ bx bx).symm, hC1]
    have hEmpty2 : s₂.mem.cell (cfg.emptyBar by_ bx (cfg.slot ko)) =
        .of .nat (uses cfg.stages ko (cfg.slot ko) * cfg.emptyWeight) := by
      rw [hOther2 _
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
        (cfg.fullBar_ne_emptyBar by_ by_ bx bx _ _).symm]
      exact hEmpty1 _
    have hCLoc2 : ko ≠ 0 → ∀ m < cfg.BM, ∀ n < cfg.BN,
        s₂.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
          .of .fp32 (some (acc m n + ∑ j ∈ Finset.range d, cfg.tileDot A B by_ bx (start + j) m n)) := by
      intro _ m hm n hn
      rw [hOther2 _
        (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.aSharedRegion, GemmConfig.cLocalRegion, Region.addrAt] at this)
        (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.bSharedRegion, GemmConfig.cLocalRegion, Region.addrAt] at this)
        (fun h => by have := congrArg Addr.space h; simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.fullBar] at this)]
      exact hCLoc1 m hm n hn
    have hleC : upstreamOddFullThreshold cfg ko ≤ (uses cfg.stages ko (cfg.slot ko) + 1) * cfg.fullWeight := by
      rw [hu]; unfold upstreamOddFullThreshold
      split_ifs with heq
      · rw [heq, Nat.mul_div_cancel _ cfg.stages_pos]; exact Nat.mul_le_mul_right _ (by omega)
      · exact Nat.le_refl _
    obtain ⟨cs₃, s₃, hr₃, hPc3, hPend3, hEmpty3, hCLoc3, hOther3⟩ :=
      exec_cons_iter cfg A B s₂ by_ bx ko (uses cfg.stages ko (cfg.slot ko) + 1)
        (uses cfg.stages ko (cfg.slot ko)) ko
        (fun m n => acc m n + ∑ j ∈ Finset.range d, cfg.tileDot A B by_ bx (start + j) m n)
        (by omega) htp2 hC2 hPend2 hFull2 hleC hEmpty2 hA2 hB2 hCLoc2
    refine ⟨cs₁ ++ cs₂ ++ cs₃, s₃, run_append (run_append hr₁ hr₂) hr₃, ?_, ?_, ?_, hPend3, ?_, ?_, ?_, ?_⟩
    · rw [hPc3, Function.update_of_ne (cfg.prodActor_ne_consActor by_ by_ bx bx), hPc2]
      simp [ko, Nat.add_assoc]
    · rw [hPc3]; simp [ko, Nat.add_assoc]
    · intro a haP haC
      rw [hPc3, Function.update_of_ne haC, hPc2, Function.update_of_ne haP]
      exact hPcOther1 a haP haC
    · intro sl
      have hsucc : start + (d + 1) = ko + 1 := by omega
      rw [hsucc, uses_succ cfg.stages_pos]
      by_cases hsl : sl = cfg.slot ko
      · subst hsl
        have heq : ko % cfg.stages = (cfg.slot ko).val := rfl
        rw [if_pos heq, hOther3 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)
          (cfg.fullBar_ne_emptyBar by_ by_ bx bx _ _)]
        exact hFull2
      · have hne : ko % cfg.stages ≠ sl.val := fun e => hsl (Fin.ext (by simp [GemmConfig.slot]; omega))
        rw [if_neg hne, Nat.add_zero,
          hOther3 _
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)
            (cfg.fullBar_ne_emptyBar by_ by_ bx bx _ _),
          hOther2 _
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.fullBar] at this)
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.fullBar] at this)
            (fun h => hsl (by have := cfg.fullBar_inj h; exact this.2.2))]
        exact hFull1 sl
    · intro sl
      have hsucc : start + (d + 1) = ko + 1 := by omega
      rw [hsucc, uses_succ cfg.stages_pos]
      by_cases hsl : sl = cfg.slot ko
      · subst hsl; have heq : ko % cfg.stages = (cfg.slot ko).val := rfl; rw [if_pos heq]; exact hEmpty3
      · have hne : ko % cfg.stages ≠ sl.val := fun e => hsl (Fin.ext (by simp [GemmConfig.slot]; omega))
        rw [if_neg hne, Nat.add_zero,
          hOther3 _
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.emptyBar] at this)
            (fun h => hsl (by have := cfg.emptyBar_inj h; exact this.2.2)),
          hOther2 _
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
            (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
            (cfg.fullBar_ne_emptyBar by_ by_ bx bx _ _).symm]
        exact hEmpty1 sl
    · intro m hm n hn
      have hko0 : ko ≠ 0 := by omega
      rw [hCLoc3 m hm n hn, if_neg hko0, Finset.sum_range_succ, ← add_assoc]
    · intro p hna hnb hnc hnf hne
      rw [hOther3 p hnc (hne _), hOther2 p (hna _) (hnb _) (hnf _),
          hFrame1 p hna hnb hnc hnf hne]

/-- Drain any list of remaining CTAs `(by_, bx) ≠ (0, 0)` sequentially to completion without
disturbing CTA `(0, 0)`'s output tile. -/
private theorem exec_drain_ctas (cfg : GemmConfig) (A B : Nat → Nat → ℝ)
    (hnumK : 0 < cfg.numK) :
    ∀ (ctas : List (Fin cfg.numM × Fin cfg.numN)) (s : Config WsPC),
      ctas.Nodup →
      TracePendingOk s →
      s.pending = [] →
      (∀ i < cfg.M, ∀ j < cfg.K, s.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j))) →
      (∀ i < cfg.K, ∀ j < cfg.N, s.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j))) →
      (∀ c ∈ ctas,
        s.pc (cfg.prodActor c.1 c.2) = some (.ready (.prodWait 0)) ∧
        s.pc (cfg.consActor c.1 c.2) = some (.ready (.consWait 0)) ∧
        (∀ sl, s.mem.cell (cfg.fullBar c.1 c.2 sl) = .of .nat 0) ∧
        (∀ sl, s.mem.cell (cfg.emptyBar c.1 c.2 sl) = .of .nat 0)) →
      ∃ cs s',
        Run (upstreamOddLaunch cfg) s cs s' ∧
        s'.pending = [] ∧
        (∀ c ∈ ctas, s'.pc (cfg.prodActor c.1 c.2) = none ∧ s'.pc (cfg.consActor c.1 c.2) = none) ∧
        (∀ a, (∀ c ∈ ctas, a ≠ cfg.prodActor c.1 c.2 ∧ a ≠ cfg.consActor c.1 c.2) → s'.pc a = s.pc a) ∧
        (∀ p, (∀ c ∈ ctas, p ∉ (cfg.cTileRegion c.1 c.2).addrs) →
              (∀ c ∈ ctas, ∀ sl, p ∉ (cfg.aSharedRegion c.1 c.2 sl).addrs) →
              (∀ c ∈ ctas, ∀ sl, p ∉ (cfg.bSharedRegion c.1 c.2 sl).addrs) →
              (∀ c ∈ ctas, p ∉ (cfg.cLocalRegion c.1 c.2).addrs) →
              (∀ c ∈ ctas, ∀ sl, p ≠ cfg.fullBar c.1 c.2 sl) →
              (∀ c ∈ ctas, ∀ sl, p ≠ cfg.emptyBar c.1 c.2 sl) →
              s'.mem.cell p = s.mem.cell p)
  | [], s, _, _, hpend, _, _, _ =>
    ⟨[], s, .nil _, hpend, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl,
     fun _ _ _ _ _ _ _ => rfl⟩
  | (by_, bx) :: rest, s, hnd, htp, hpend, hA, hB, hReady => by
    rw [List.nodup_cons] at hnd
    obtain ⟨hP0, hC0, hF0, hE0⟩ := hReady (by_, bx) List.mem_cons_self
    obtain ⟨cs1, s1, hr1, hP1, hC1, hPcOther1, hPend1, _, _, _, hCLoc1, hFrame1⟩ :=
      exec_seq_prefix cfg A B s by_ bx cfg.numK (Nat.le_refl _) htp hP0 hC0 hpend hA hB hF0 hE0
    have htp1 : TracePendingOk s1 := run_tracePending_from htp hr1
    obtain ⟨cs2, s2, hr2, hP2, hC2, hPcOther2, hPend2, _, hFrame2⟩ :=
      exec_finish_cta cfg s1 by_ bx (fun m n => cfg.partialTileSum A B by_ bx m n cfg.numK)
        hnumK htp1 hP1 hC1 hPend1 (hCLoc1 (by omega))
    have htp2 : TracePendingOk s2 := run_tracePending_from htp1 hr2
    have hFrame12 : ∀ p, p ∉ (cfg.cTileRegion by_ bx).addrs →
        (∀ sl, p ∉ (cfg.aSharedRegion by_ bx sl).addrs) →
        (∀ sl, p ∉ (cfg.bSharedRegion by_ bx sl).addrs) →
        p ∉ (cfg.cLocalRegion by_ bx).addrs →
        (∀ sl, p ≠ cfg.fullBar by_ bx sl) →
        (∀ sl, p ≠ cfg.emptyBar by_ bx sl) →
        s2.mem.cell p = s.mem.cell p := fun p hct hna hnb hnc hnf hne =>
      (hFrame2 p hct).trans (hFrame1 p hna hnb hnc hnf hne)
    have hA2 : ∀ i < cfg.M, ∀ j < cfg.K, s2.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
      intro i hi j hj
      rw [hFrame12 _
        (fun hm => by
          obtain ⟨m, n, _, _, h⟩ := cfg.mem_cTileRegion_addrs.1 hm
          rw [cfg.cTileRegion_addrAt] at h; have hr := congrArg Addr.region h
          simp [GemmConfig.aGlobalAddr, GemmConfig.cGlobalAddr] at hr)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.aGlobalAddr] at this)
        (fun _ h => by cases h) (fun _ h => by cases h)]
      exact hA i hi j hj
    have hB2 : ∀ i < cfg.K, ∀ j < cfg.N, s2.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
      intro i hi j hj
      rw [hFrame12 _
        (fun hm => by
          obtain ⟨m, n, _, _, h⟩ := cfg.mem_cTileRegion_addrs.1 hm
          rw [cfg.cTileRegion_addrAt] at h; have hr := congrArg Addr.region h
          simp [GemmConfig.bGlobalAddr, GemmConfig.cGlobalAddr] at hr)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.bGlobalAddr] at this)
        (fun _ h => by cases h) (fun _ h => by cases h)]
      exact hB i hi j hj
    have hReady2 : ∀ c ∈ rest,
        s2.pc (cfg.prodActor c.1 c.2) = some (.ready (.prodWait 0)) ∧
        s2.pc (cfg.consActor c.1 c.2) = some (.ready (.consWait 0)) ∧
        (∀ sl, s2.mem.cell (cfg.fullBar c.1 c.2 sl) = .of .nat 0) ∧
        (∀ sl, s2.mem.cell (cfg.emptyBar c.1 c.2 sl) = .of .nat 0) := by
      intro c hc
      have hne : c ≠ (by_, bx) := fun h => hnd.1 (h ▸ hc)
      have hPne : cfg.prodActor c.1 c.2 ≠ cfg.prodActor by_ bx := fun h => by
        obtain ⟨h1, h2⟩ := prodActor_inj h; exact hne (Prod.ext h1 h2)
      have hCne : cfg.consActor c.1 c.2 ≠ cfg.consActor by_ bx := fun h => by
        obtain ⟨h1, h2⟩ := consActor_inj h; exact hne (Prod.ext h1 h2)
      obtain ⟨hPr, hCr, hFr, hEr⟩ := hReady c (List.mem_cons_of_mem _ hc)
      refine ⟨?_, ?_, ?_, ?_⟩
      · rw [hPcOther2 _ hPne (cfg.prodActor_ne_consActor c.1 by_ c.2 bx),
            hPcOther1 _ hPne (cfg.prodActor_ne_consActor c.1 by_ c.2 bx), hPr]
      · rw [hPcOther2 _ (cfg.prodActor_ne_consActor by_ c.1 bx c.2).symm hCne,
            hPcOther1 _ (cfg.prodActor_ne_consActor by_ c.1 bx c.2).symm hCne, hCr]
      · intro sl
        rw [hFrame12 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cTileRegion, GemmConfig.fullBar] at this)
          (fun sl' hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.fullBar] at this)
          (fun sl' hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.fullBar] at this)
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)
          (fun sl' h => by obtain ⟨h1, h2, _⟩ := cfg.fullBar_inj h; exact hne (Prod.ext h1 h2))
          (fun sl' => cfg.fullBar_ne_emptyBar c.1 by_ c.2 bx sl sl')]
        exact hFr sl
      · intro sl
        rw [hFrame12 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cTileRegion, GemmConfig.emptyBar] at this)
          (fun sl' hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
          (fun sl' hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.emptyBar] at this)
          (fun sl' => (cfg.fullBar_ne_emptyBar by_ c.1 bx c.2 sl' sl).symm)
          (fun sl' h => by obtain ⟨h1, h2, _⟩ := cfg.emptyBar_inj h; exact hne (Prod.ext h1 h2))]
        exact hEr sl
    obtain ⟨cs3, s3, hr3, hPend3, hDone3, hPcOther3, hFrame3⟩ :=
      exec_drain_ctas cfg A B hnumK rest s2 hnd.2 htp2 hPend2 hA2 hB2 hReady2
    refine ⟨cs1 ++ cs2 ++ cs3, s3, run_append (run_append hr1 hr2) hr3, hPend3, ?_, ?_, ?_⟩
    · intro c hc
      rcases List.mem_cons.1 hc with rfl | hmem
      · constructor
        · rw [hPcOther3 _ (fun d hd => ⟨fun h => by
              obtain ⟨h1, h2⟩ := prodActor_inj h; exact hnd.1 ((Prod.ext h1.symm h2.symm : d = (by_, bx)) ▸ hd),
              cfg.prodActor_ne_consActor _ _ _ _⟩), hP2]
        · rw [hPcOther3 _ (fun d hd => ⟨(cfg.prodActor_ne_consActor _ _ _ _).symm,
              fun h => by obtain ⟨h1, h2⟩ := consActor_inj h; exact hnd.1 ((Prod.ext h1.symm h2.symm : d = (by_, bx)) ▸ hd)⟩), hC2]
      · exact hDone3 c hmem
    · intro a ha
      have h0 := ha (by_, bx) List.mem_cons_self
      rw [hPcOther3 a (fun c hc => ha c (List.mem_cons_of_mem _ hc)),
          hPcOther2 a h0.1 h0.2, hPcOther1 a h0.1 h0.2]
    · intro p hct hna hnb hnc hnf hne
      rw [hFrame3 p
        (fun c hc => hct c (List.mem_cons_of_mem _ hc))
        (fun c hc => hna c (List.mem_cons_of_mem _ hc))
        (fun c hc => hnb c (List.mem_cons_of_mem _ hc))
        (fun c hc => hnc c (List.mem_cons_of_mem _ hc))
        (fun c hc => hnf c (List.mem_cons_of_mem _ hc))
        (fun c hc => hne c (List.mem_cons_of_mem _ hc))]
      exact hFrame12 p
        (hct _ List.mem_cons_self) (hna _ List.mem_cons_self)
        (hnb _ List.mem_cons_self) (hnc _ List.mem_cons_self)
        (hnf _ List.mem_cons_self) (hne _ List.mem_cons_self)

/-- **Complete corrupted-output schedule for EVERY odd `num_stages` (`stages % 2 = 1`,
`stages * stages < numK`):**
On CTA `(0, 0)` at `ko = stages * stages`, consumer passes its full wait prematurely (PTX `lowBit`
sees `fullBar[0] = stages`, odd ≠ `0`) and reads stale tile `stages * (stages - 1)` from slot `0`
before the producer loads tile `stages * stages`. Every CTA runs to completion, and CTA `(0, 0)`'s
output cell `(m, n)` holds the exact corrupted sum
`matmulSpec A B m n - tileDot (stages^2) + tileDot (stages * (stages - 1))`. -/
theorem upstreamOddLaunch_corrupted_complete (cfg : GemmConfig) (hodd : cfg.stages % 2 = 1)
    (hK : cfg.stages * cfg.stages < cfg.numK)
    (A B : Nat → Nat → ℝ) (init : DistState) (hinit : cfg.ValidGemmInit A B init) :
    ∃ sched final,
      Run (upstreamOddLaunch cfg) ((upstreamOddLaunch cfg).initial init) sched final ∧
      Complete final ∧
      ∀ m < cfg.BM, ∀ n < cfg.BN,
        final.mem.cell (cfg.cGlobalAddr m n) =
          .of .fp16 (some (cfg.matmulSpec A B m n -
            cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * cfg.stages) m n +
            cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * (cfg.stages - 1)) m n)) := by
  let by0 : Fin cfg.numM := ⟨0, cfg.numM_pos⟩
  let bx0 : Fin cfg.numN := ⟨0, cfg.numN_pos⟩
  let sl0 : Fin cfg.stages := ⟨0, cfg.stages_pos⟩
  let M := cfg.stages * cfg.stages
  let prev := cfg.stages * (cfg.stages - 1)
  have hMpos : 0 < M := Nat.mul_pos cfg.stages_pos cfg.stages_pos
  have hnumKpos : 0 < cfg.numK := by omega
  have hslotM : cfg.slot M = sl0 := Fin.ext (by simp [GemmConfig.slot, sl0, M])
  have hUsesM : ∀ sl : Fin cfg.stages, uses cfg.stages M sl = cfg.stages := fun sl => by
    simp [uses, M, Nat.mul_div_cancel _ cfg.stages_pos]
  let s0 := (upstreamOddLaunch cfg).initial init
  have htp0 : TracePendingOk s0 := fun _ => by simp [s0, Launch.initial, Machine.trace]
  -- Step 1: CTA (0, 0) runs 0 .. M - 1 sequentially
  obtain ⟨cs1, s1, hr1, hP1, hC1, hPcOther1, hPend1, hFull1, hEmpty1, hSh1, hCLoc1, hFrame1⟩ :=
    exec_seq_prefix cfg A B s0 by0 bx0 M (by omega) htp0
      (by simp [s0, Launch.initial, upstreamOddLaunch, GemmConfig.prodActor])
      (by simp [s0, Launch.initial, upstreamOddLaunch, GemmConfig.consActor])
      rfl hinit.aInit hinit.bInit (hinit.fullZero by0 bx0) (hinit.emptyZero by0 bx0)
  have htp1 : TracePendingOk s1 := run_tracePending_from htp0 hr1
  have hPrevEq : sl0.val + (uses cfg.stages M sl0 - 1) * cfg.stages = prev := by
    rw [hUsesM sl0]; simp only [sl0, Nat.zero_add, prev]; exact Nat.mul_comm _ _
  obtain ⟨hASh1, hBSh1⟩ := hSh1 sl0 (by rw [hUsesM sl0]; exact cfg.stages_pos)
  rw [hPrevEq] at hASh1 hBSh1
  -- Step 2: At ko = M, CONSUMER runs FIRST (premature fullWait threshold `stages * fullWeight` already met!),
  -- reading STALE tile `prev = stages * (stages - 1)` from slot 0!
  obtain ⟨cs2, s2, hr2, hPc2, hPend2, hEmpty2, hCLoc2, hOther2⟩ :=
    exec_cons_iter cfg A B s1 by0 bx0 M cfg.stages cfg.stages prev
      (fun m n => cfg.partialTileSum A B by0 bx0 m n M) hK htp1 hC1 hPend1
      (by rw [hslotM, ← hUsesM sl0]; exact hFull1 sl0)
      (by simp [upstreamOddFullThreshold, M])
      (by rw [hslotM, ← hUsesM sl0]; exact hEmpty1 sl0)
      (by rw [hslotM]; exact hASh1)
      (by rw [hslotM]; exact hBSh1)
      (fun _ => hCLoc1 (by omega))
  -- Step 3: At ko = M, PRODUCER runs SECOND (emptyBar[0] = (stages + 1) * emptyWeight ≥ (stages - 1) * emptyWeight!)
  have hP2 : s2.pc (cfg.prodActor by0 bx0) = some (.ready (.prodWait M)) := by
    rw [hPc2, Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0), hP1]
  have hA2 : ∀ i < cfg.M, ∀ j < cfg.K, s2.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
    intro i hi j hj
    rw [hOther2 _
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.aGlobalAddr] at this)
      (fun h => by cases h),
      hFrame1 _
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.aGlobalAddr] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.aGlobalAddr] at this)
        (fun _ h => by cases h) (fun _ h => by cases h)]
    exact hinit.aInit i hi j hj
  have hB2 : ∀ i < cfg.K, ∀ j < cfg.N, s2.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
    intro i hi j hj
    rw [hOther2 _
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.bGlobalAddr] at this)
      (fun h => by cases h),
      hFrame1 _
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.bGlobalAddr] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.bGlobalAddr] at this)
        (fun _ h => by cases h) (fun _ h => by cases h)]
    exact hinit.bInit i hi j hj
  have hFull2 : s2.mem.cell (cfg.fullBar by0 bx0 (cfg.slot M)) = .of .nat (cfg.stages * cfg.fullWeight) := by
    rw [hOther2 _
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)
      (cfg.fullBar_ne_emptyBar by0 by0 bx0 bx0 _ _),
      hslotM, ← hUsesM sl0]
    exact hFull1 sl0
  have htp2 : TracePendingOk s2 := run_tracePending_from htp1 hr2
  obtain ⟨cs3, s3, hr3, hPc3, hPend3, hFull3, _, _, hOther3⟩ :=
    exec_prod_iter cfg A B s2 by0 bx0 M cfg.stages (cfg.stages + 1) hK htp2 hP2 hPend2 hA2 hB2
      hFull2 hEmpty2 (by simp [upstreamOddEmptyThreshold, M]; exact Nat.mul_le_mul_right _ (by omega))
  have htp3 : TracePendingOk s3 := run_tracePending_from htp2 hr3
  -- Now barriers of CTA (0, 0) are back in exact sync at iteration M + 1!
  have hP3 : s3.pc (cfg.prodActor by0 bx0) = some (.ready (.prodWait (M + 1))) := by rw [hPc3]; simp
  have hC3 : s3.pc (cfg.consActor by0 bx0) = some (.ready (.consWait (M + 1))) := by
    rw [hPc3, Function.update_of_ne (cfg.prodActor_ne_consActor by0 by0 bx0 bx0).symm, hPc2]; simp
  have hFull3All : ∀ sl, s3.mem.cell (cfg.fullBar by0 bx0 sl) =
      .of .nat (uses cfg.stages (M + 1) sl * cfg.fullWeight) := by
    intro sl
    rw [uses_succ cfg.stages_pos, hUsesM sl]
    by_cases hsl : sl = sl0
    · subst hsl; rw [if_pos (by simp [M, sl0])]; simpa [hslotM] using hFull3
    · have hne : M % cfg.stages ≠ sl.val := fun e => hsl (Fin.ext (by simp [M, sl0] at e ⊢; omega))
      rw [if_neg hne, Nat.add_zero,
        hOther3 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.fullBar] at this)
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.fullBar] at this)
          (fun h => hsl (by have := cfg.fullBar_inj h; rw [hslotM] at this; exact this.2.2)),
        hOther2 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)
          (cfg.fullBar_ne_emptyBar by0 by0 bx0 bx0 _ _)]
      simpa [hUsesM sl] using hFull1 sl
  have hEmpty3All : ∀ sl, s3.mem.cell (cfg.emptyBar by0 bx0 sl) =
      .of .nat (uses cfg.stages (M + 1) sl * cfg.emptyWeight) := by
    intro sl
    rw [uses_succ cfg.stages_pos, hUsesM sl]
    by_cases hsl : sl = sl0
    · subst hsl
      rw [if_pos (by simp [M, sl0]),
        hOther3 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
          (cfg.fullBar_ne_emptyBar by0 by0 bx0 bx0 _ _).symm]
      simpa [hslotM] using hEmpty2
    · have hne : M % cfg.stages ≠ sl.val := fun e => hsl (Fin.ext (by simp [M, sl0] at e ⊢; omega))
      rw [if_neg hne, Nat.add_zero,
        hOther3 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
          (cfg.fullBar_ne_emptyBar by0 by0 bx0 bx0 _ _).symm,
        hOther2 _
          (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.emptyBar] at this)
          (fun h => hsl (by have := cfg.emptyBar_inj h; rw [hslotM] at this; exact this.2.2))]
      simpa [hUsesM sl] using hEmpty1 sl
  let corruptedAcc : Nat → Nat → ℝ :=
    fun m n => cfg.partialTileSum A B by0 bx0 m n M + cfg.tileDot A B by0 bx0 prev m n
  have hCLoc3 : ∀ m < cfg.BM, ∀ n < cfg.BN,
      s3.mem.cell ((cfg.cLocalRegion by0 bx0).addrAt [m, n]) = .of .fp32 (some (corruptedAcc m n)) := by
    intro m hm n hn
    rw [hOther3 _
      (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.aSharedRegion, GemmConfig.cLocalRegion, Region.addrAt] at this)
      (fun hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.bSharedRegion, GemmConfig.cLocalRegion, Region.addrAt] at this)
      (fun h => by have := congrArg Addr.space h; simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.fullBar] at this)]
    have hMne : M ≠ 0 := by omega
    have h2 := hCLoc2 m hm n hn
    rw [if_neg hMne] at h2
    exact h2
  have hA3 : ∀ i < cfg.M, ∀ j < cfg.K, s3.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
    intro i hi j hj
    rw [hOther3 _
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.aGlobalAddr] at this)
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.aGlobalAddr] at this)
      (fun h => by cases h)]
    exact hA2 i hi j hj
  have hB3 : ∀ i < cfg.K, ∀ j < cfg.N, s3.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
    intro i hi j hj
    rw [hOther3 _
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.bGlobalAddr] at this)
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.bGlobalAddr] at this)
      (fun h => by cases h)]
    exact hB2 i hi j hj
  -- Step 4: Run remaining iterations M + 1 .. numK - 1 sequentially on CTA (0, 0)
  obtain ⟨cs4, s4, hr4, hP4, hC4, hPcOther4, hPend4, _, _, hCLoc4, hFrame4⟩ :=
    exec_seq_suffix_full cfg A B s3 by0 bx0 (M + 1) (cfg.numK - (M + 1)) corruptedAcc
      (by omega) (by omega) htp3 hP3 hC3 hPend3 hA3 hB3 hFull3All hEmpty3All hCLoc3
  have htp4 : TracePendingOk s4 := run_tracePending_from htp3 hr4
  have hSumEq : M + 1 + (cfg.numK - (M + 1)) = cfg.numK := by omega
  rw [hSumEq] at hP4 hC4
  -- Algebraic identity: corruptedAcc + ∑_{d < numK-(M+1)} tileDot (M+1+d) = matmulSpec - tileDot M + tileDot prev
  have hCorrMath : ∀ m n,
      corruptedAcc m n + ∑ d ∈ Finset.range (cfg.numK - (M + 1)), cfg.tileDot A B by0 bx0 (M + 1 + d) m n =
        cfg.matmulSpec A B m n - cfg.tileDot A B by0 bx0 M m n + cfg.tileDot A B by0 bx0 prev m n := by
    intro m n
    have hspec : cfg.matmulSpec A B m n = cfg.partialTileSum A B by0 bx0 m n cfg.numK := by
      simpa [by0, bx0] using (cfg.partialTileSum_numK_eq_matmulSpec A B by0 bx0 m n).symm
    have hsplit : cfg.partialTileSum A B by0 bx0 m n cfg.numK =
        cfg.partialTileSum A B by0 bx0 m n M + cfg.tileDot A B by0 bx0 M m n +
        ∑ d ∈ Finset.range (cfg.numK - (M + 1)), cfg.tileDot A B by0 bx0 (M + 1 + d) m n := by
      unfold GemmConfig.partialTileSum
      conv_lhs => rw [← hSumEq]
      rw [Finset.sum_range_add, Finset.sum_range_succ]
    rw [hspec, hsplit]
    dsimp only [corruptedAcc]
    ring
  -- Step 5: Finish CTA (0, 0) (copyOutContract writes corrupted output to C[0..BM, 0..BN])
  obtain ⟨cs5, s5, hr5, hP5, hC5, hPcOther5, hPend5, hOut5, hFrame5⟩ :=
    exec_finish_cta cfg s4 by0 bx0
      (fun m n => cfg.matmulSpec A B m n - cfg.tileDot A B by0 bx0 M m n + cfg.tileDot A B by0 bx0 prev m n)
      hnumKpos htp4 hP4 hC4 hPend4
      (fun m hm n hn => by dsimp only; rw [← hCorrMath m n]; exact hCLoc4 m hm n hn)
  have htp5 : TracePendingOk s5 := run_tracePending_from htp4 hr5
  -- Step 6: Drain all other CTAs `(by_, bx) ≠ (0, 0)` sequentially to completion
  let allCtas : List (Fin cfg.numM × Fin cfg.numN) :=
    (List.finRange cfg.numM).flatMap fun i => (List.finRange cfg.numN).map fun j => (i, j)
  let otherCtas := allCtas.filter fun c => decide (c ≠ (by0, bx0))
  have hAllNodup : allCtas.Nodup := by
    dsimp only [allCtas]
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => (List.nodup_finRange cfg.numN).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
    exact (List.nodup_finRange cfg.numM).pairwise_of_forall_ne fun i₁ _ i₂ _ hne c h1 h2 => by
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 h1
      obtain ⟨_, _, heq⟩ := List.mem_map.1 h2
      exact hne (Prod.mk.inj heq).1.symm
  have hOtherNodup : otherCtas.Nodup := hAllNodup.filter _
  have hFrame05 : ∀ p, p ∉ (cfg.cTileRegion by0 bx0).addrs →
      (∀ sl, p ∉ (cfg.aSharedRegion by0 bx0 sl).addrs) →
      (∀ sl, p ∉ (cfg.bSharedRegion by0 bx0 sl).addrs) →
      p ∉ (cfg.cLocalRegion by0 bx0).addrs →
      (∀ sl, p ≠ cfg.fullBar by0 bx0 sl) →
      (∀ sl, p ≠ cfg.emptyBar by0 bx0 sl) →
      s5.mem.cell p = init.cell p := fun p hct hna hnb hnc hnf hne => by
    rw [hFrame5 p hct, hFrame4 p hna hnb hnc hnf hne, hOther3 p (hna _) (hnb _) (hnf _),
        hOther2 p hnc (hne _), hFrame1 p hna hnb hnc hnf hne]
    rfl
  have hPc05 : ∀ a, a ≠ cfg.prodActor by0 bx0 → a ≠ cfg.consActor by0 bx0 → s5.pc a = s0.pc a := by
    intro a haP haC
    rw [hPcOther5 a haP haC, hPcOther4 a haP haC, hPc3, Function.update_of_ne haP,
        hPc2, Function.update_of_ne haC, hPcOther1 a haP haC]
  have hA5 : ∀ i < cfg.M, ∀ j < cfg.K, s5.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
    intro i hi j hj
    rw [hFrame05 _
      (fun hm => by
        obtain ⟨m, n, _, _, h⟩ := cfg.mem_cTileRegion_addrs.1 hm
        rw [cfg.cTileRegion_addrAt] at h; have hr := congrArg Addr.region h
        simp [GemmConfig.aGlobalAddr, GemmConfig.cGlobalAddr] at hr)
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.aGlobalAddr] at this)
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.aGlobalAddr] at this)
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.aGlobalAddr] at this)
      (fun _ h => by cases h) (fun _ h => by cases h)]
    exact hinit.aInit i hi j hj
  have hB5 : ∀ i < cfg.K, ∀ j < cfg.N, s5.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
    intro i hi j hj
    rw [hFrame05 _
      (fun hm => by
        obtain ⟨m, n, _, _, h⟩ := cfg.mem_cTileRegion_addrs.1 hm
        rw [cfg.cTileRegion_addrAt] at h; have hr := congrArg Addr.region h
        simp [GemmConfig.bGlobalAddr, GemmConfig.cGlobalAddr] at hr)
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.bGlobalAddr] at this)
      (fun sl hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.bGlobalAddr] at this)
      (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.bGlobalAddr] at this)
      (fun _ h => by cases h) (fun _ h => by cases h)]
    exact hinit.bInit i hi j hj
  have hReady5 : ∀ c ∈ otherCtas,
      s5.pc (cfg.prodActor c.1 c.2) = some (.ready (.prodWait 0)) ∧
      s5.pc (cfg.consActor c.1 c.2) = some (.ready (.consWait 0)) ∧
      (∀ sl, s5.mem.cell (cfg.fullBar c.1 c.2 sl) = .of .nat 0) ∧
      (∀ sl, s5.mem.cell (cfg.emptyBar c.1 c.2 sl) = .of .nat 0) := by
    intro c hc
    have hne : c ≠ (by0, bx0) := of_decide_eq_true (List.mem_filter.1 hc).2
    have hPne : cfg.prodActor c.1 c.2 ≠ cfg.prodActor by0 bx0 := fun h => by
      obtain ⟨h1, h2⟩ := prodActor_inj h; exact hne (Prod.ext h1 h2)
    have hCne : cfg.consActor c.1 c.2 ≠ cfg.consActor by0 bx0 := fun h => by
      obtain ⟨h1, h2⟩ := consActor_inj h; exact hne (Prod.ext h1 h2)
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [hPc05 _ hPne (cfg.prodActor_ne_consActor c.1 by0 c.2 bx0)]
      simp [s0, Launch.initial, upstreamOddLaunch, GemmConfig.prodActor]
    · rw [hPc05 _ (cfg.prodActor_ne_consActor by0 c.1 bx0 c.2).symm hCne]
      simp [s0, Launch.initial, upstreamOddLaunch, GemmConfig.consActor]
    · intro sl
      rw [hFrame05 _
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cTileRegion, GemmConfig.fullBar] at this)
        (fun sl' hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.fullBar] at this)
        (fun sl' hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.fullBar] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.fullBar] at this)
        (fun sl' h => by obtain ⟨h1, h2, _⟩ := cfg.fullBar_inj h; exact hne (Prod.ext h1 h2))
        (fun sl' => cfg.fullBar_ne_emptyBar c.1 by0 c.2 bx0 sl sl')]
      exact hinit.fullZero c.1 c.2 sl
    · intro sl
      rw [hFrame05 _
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cTileRegion, GemmConfig.emptyBar] at this)
        (fun sl' hm => by have := space_of_mem_addrs hm; simp [GemmConfig.aSharedRegion, GemmConfig.emptyBar] at this)
        (fun sl' hm => by have := space_of_mem_addrs hm; simp [GemmConfig.bSharedRegion, GemmConfig.emptyBar] at this)
        (fun hm => by have := space_of_mem_addrs hm; simp [GemmConfig.cLocalRegion, GemmConfig.emptyBar] at this)
        (fun sl' => (cfg.fullBar_ne_emptyBar by0 c.1 bx0 c.2 sl' sl).symm)
        (fun sl' h => by obtain ⟨h1, h2, _⟩ := cfg.emptyBar_inj h; exact hne (Prod.ext h1 h2))]
      exact hinit.emptyZero c.1 c.2 sl
  obtain ⟨cs6, s6, hr6, hPend6, hDone6, hPcOther6, hFrame6⟩ :=
    exec_drain_ctas cfg A B hnumKpos otherCtas s5 hOtherNodup htp5 hPend5 hA5 hB5 hReady5
  have hRunAll : Run (upstreamOddLaunch cfg) s0 _ s6 :=
    run_append (run_append (run_append (run_append (run_append hr1 hr2) hr3) hr4) hr5) hr6
  have hComp : Complete s6 := by
    refine ⟨?_, fun o ho => by rw [hPend6] at ho; cases ho⟩
    intro a
    by_cases h0P : a = cfg.prodActor by0 bx0
    · subst h0P
      rw [hPcOther6 _ (fun c hc => ⟨fun h => by
        obtain ⟨h1, h2⟩ := prodActor_inj h
        exact of_decide_eq_true (List.mem_filter.1 hc).2 (Prod.ext h1.symm h2.symm),
        cfg.prodActor_ne_consActor _ _ _ _⟩), hP5]
    · by_cases h0C : a = cfg.consActor by0 bx0
      · subst h0C
        rw [hPcOther6 _ (fun c hc => ⟨(cfg.prodActor_ne_consActor _ _ _ _).symm, fun h => by
          obtain ⟨h1, h2⟩ := consActor_inj h
          exact of_decide_eq_true (List.mem_filter.1 hc).2 (Prod.ext h1.symm h2.symm)⟩), hC5]
      · cases a with
        | group c g =>
          cases hfc : cfg.findCta c with
          | none =>
            have hna : ∀ d ∈ otherCtas, Agent.group c g ≠ cfg.prodActor d.1 d.2 ∧
                Agent.group c g ≠ cfg.consActor d.1 d.2 := fun d _ =>
              ⟨(fun h => by dsimp only [GemmConfig.prodActor] at h; injection h with hc; rw [hc, cfg.findCta_cta] at hfc; cases hfc),
               (fun h => by dsimp only [GemmConfig.consActor] at h; injection h with hc; rw [hc, cfg.findCta_cta] at hfc; cases hfc)⟩
            rw [hPcOther6 _ hna, hPc05 _ h0P h0C]
            simp only [s0, Launch.initial, upstreamOddLaunch]
            match g with
            | 0 => simp [hfc]
            | 1 => simp [hfc]
            | _ + 2 => rfl
          | some p =>
            obtain ⟨by_, bx⟩ := p
            have hcEq : c = cfg.cta by_ bx := cfg.findCta_eq_some_iff.1 hfc
            subst hcEq
            have hmemAll : (by_, bx) ∈ allCtas :=
              List.mem_flatMap.2 ⟨by_, List.mem_finRange _,
                List.mem_map.2 ⟨bx, List.mem_finRange _, rfl⟩⟩
            by_cases h1 : g = 1
            · subst h1
              have hne : (by_, bx) ≠ (by0, bx0) := fun h => h0P (by cases h; rfl)
              exact (hDone6 (by_, bx) (List.mem_filter.2 ⟨hmemAll, decide_eq_true hne⟩)).1
            · by_cases h0 : g = 0
              · subst h0
                have hne : (by_, bx) ≠ (by0, bx0) := fun h => h0C (by cases h; rfl)
                exact (hDone6 (by_, bx) (List.mem_filter.2 ⟨hmemAll, decide_eq_true hne⟩)).2
              · have hna : ∀ d ∈ otherCtas, Agent.group (cfg.cta by_ bx) g ≠ cfg.prodActor d.1 d.2 ∧
                    Agent.group (cfg.cta by_ bx) g ≠ cfg.consActor d.1 d.2 := fun d _ =>
                  ⟨fun h => h1 (by injection h), fun h => h0 (by injection h)⟩
                rw [hPcOther6 _ hna, hPc05 _ h0P h0C]
                simp [s0, Launch.initial, upstreamOddLaunch, h1, h0]
        | rank r =>
          have hna : ∀ d ∈ otherCtas, Agent.rank r ≠ cfg.prodActor d.1 d.2 ∧ Agent.rank r ≠ cfg.consActor d.1 d.2 :=
            fun _ _ => ⟨(fun h => by cases h), (fun h => by cases h)⟩
          rw [hPcOther6 _ hna, hPc05 _ h0P h0C]
          simp [s0, Launch.initial, upstreamOddLaunch]
        | cta c =>
          have hna : ∀ d ∈ otherCtas, Agent.cta c ≠ cfg.prodActor d.1 d.2 ∧ Agent.cta c ≠ cfg.consActor d.1 d.2 :=
            fun _ _ => ⟨(fun h => by cases h), (fun h => by cases h)⟩
          rw [hPcOther6 _ hna, hPc05 _ h0P h0C]
          simp [s0, Launch.initial, upstreamOddLaunch]
        | thread c g t =>
          have hna : ∀ d ∈ otherCtas, Agent.thread c g t ≠ cfg.prodActor d.1 d.2 ∧ Agent.thread c g t ≠ cfg.consActor d.1 d.2 :=
            fun _ _ => ⟨(fun h => by cases h), (fun h => by cases h)⟩
          rw [hPcOther6 _ hna, hPc05 _ h0P h0C]
          simp [s0, Launch.initial, upstreamOddLaunch]
  refine ⟨_, s6, hRunAll, hComp, fun m hm n hn => ?_⟩
  rw [hFrame6 (cfg.cGlobalAddr m n)
    (fun c hc hm' => by
      have hne : c ≠ (by0, bx0) := of_decide_eq_true (List.mem_filter.1 hc).2
      obtain ⟨m', n', hm', hn', h⟩ := cfg.mem_cTileRegion_addrs.1 hm'
      rw [cfg.cTileRegion_addrAt] at h
      have hoff := congrArg Addr.offset h
      simp only [GemmConfig.cGlobalAddr] at hoff
      -- c.1 * BM + m' = m and c.2 * BN + n' = n with m < BM, n < BN -> c = (0, 0)
      have hN : 0 < cfg.N := Nat.mul_pos cfg.numN_pos cfg.BN_pos
      have hdiv : (c.1.val * cfg.BM + m') = m := by
        have := congrArg (· / cfg.N) hoff
        dsimp only at this
        have hl : (m * cfg.N + n) / cfg.N = m := by
          rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hN, Nat.div_eq_of_lt (by unfold GemmConfig.N; have := cfg.numN_pos; nlinarith), Nat.zero_add]
        have hr : ((c.1.val * cfg.BM + m') * cfg.N + (c.2.val * cfg.BN + n')) / cfg.N = c.1.val * cfg.BM + m' := by
          have hcol : c.2.val * cfg.BN + n' < cfg.N := by
            unfold GemmConfig.N
            have : (c.2.val + 1) * cfg.BN ≤ cfg.numN * cfg.BN := Nat.mul_le_mul_right cfg.BN c.2.isLt
            rw [Nat.add_mul, Nat.one_mul] at this; omega
          rw [Nat.mul_comm (c.1.val * cfg.BM + m') cfg.N, Nat.mul_add_div hN, Nat.div_eq_of_lt hcol, Nat.add_zero]
        rw [hl, hr] at this; exact this.symm
      have hmod : c.2.val * cfg.BN + n' = n := by
        have := congrArg (· % cfg.N) hoff
        dsimp only at this
        have hcol1 : n < cfg.N := by unfold GemmConfig.N; have := cfg.numN_pos; nlinarith
        have hcol2 : c.2.val * cfg.BN + n' < cfg.N := by
          unfold GemmConfig.N
          have : (c.2.val + 1) * cfg.BN ≤ cfg.numN * cfg.BN := Nat.mul_le_mul_right cfg.BN c.2.isLt
          rw [Nat.add_mul, Nat.one_mul] at this; omega
        rw [Nat.mul_comm m cfg.N, Nat.mul_comm (c.1.val * cfg.BM + m') cfg.N,
            Nat.mul_add_mod, Nat.mul_add_mod, Nat.mod_eq_of_lt hcol1, Nat.mod_eq_of_lt hcol2] at this
        exact this.symm
      have hc1 : c.1 = by0 := Fin.ext (by
        by_contra h0; have : 1 ≤ c.1.val := Nat.pos_of_ne_zero h0
        have : cfg.BM ≤ c.1.val * cfg.BM := Nat.le_mul_of_pos_left _ this; omega)
      have hc2 : c.2 = bx0 := Fin.ext (by
        by_contra h0; have : 1 ≤ c.2.val := Nat.pos_of_ne_zero h0
        have : cfg.BN ≤ c.2.val * cfg.BN := Nat.le_mul_of_pos_left _ this; omega)
      exact hne (Prod.ext hc1 hc2))
    (fun _ _ _ hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.aSharedRegion, GemmConfig.cGlobalAddr] at this)
    (fun _ _ _ hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.bSharedRegion, GemmConfig.cGlobalAddr] at this)
    (fun _ _ hm' => by have := space_of_mem_addrs hm'; simp [GemmConfig.cLocalRegion, GemmConfig.cGlobalAddr] at this)
    (fun _ _ _ h => by cases h)
    (fun _ _ _ h => by cases h)]
  simpa [by0, bx0] using hOut5 m hm n hn

/-- **Non-equivalence theorem for EVERY odd `num_stages` (`stages % 2 = 1`, `stages * stages < numK`):**
Whenever tile `stages * (stages - 1)` and tile `stages * stages` contribute different dot products
to some `(m, n) ∈ [0..BM) × [0..BN)` of CTA `(0, 0)`, `upstreamOddLaunch cfg` fails `DRF`, `Safe`,
and `DistEquiv` against **both** `seqGemmLaunch cfg` and `wsGemmLaunch cfg r`. -/
theorem upstreamOddLaunch_not_equiv (cfg : GemmConfig) (hodd : cfg.stages % 2 = 1)
    (hK : cfg.stages * cfg.stages < cfg.numK)
    (r : Assumption.tilelang_barrier_phase_reading)
    (A B : Nat → Nat → ℝ) (init : DistState) (hinit : cfg.ValidGemmInit A B init)
    (m n : Nat) (hm : m < cfg.BM) (hn : n < cfg.BN)
    (hdiff : cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * (cfg.stages - 1)) m n ≠
             cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * cfg.stages) m n) :
    ¬ DRF (upstreamOddLaunch cfg) init ∧
    ¬ Safe (upstreamOddLaunch cfg) init ∧
    ¬ DistEquiv (upstreamOddLaunch cfg) (seqGemmLaunch cfg) init cfg.observeC ∧
    ¬ DistEquiv (upstreamOddLaunch cfg) (wsGemmLaunch cfg r) init cfg.observeC := by
  have hnotDrf := upstreamOddLaunch_not_drf cfg hodd hK A B init hinit
  have hnotSafe := upstreamOddLaunch_not_safe cfg hodd hK A B init hinit
  obtain ⟨sched, final, hrun, hcomp, hOut⟩ :=
    upstreamOddLaunch_corrupted_complete cfg hodd hK A B init hinit
  have hmM : m < cfg.M := by unfold GemmConfig.M; have := cfg.numM_pos; nlinarith
  have hnN : n < cfg.N := by unfold GemmConfig.N; have := cfg.numN_pos; nlinarith
  have hvalNe : cfg.matmulSpec A B m n -
      cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * cfg.stages) m n +
      cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * (cfg.stages - 1)) m n ≠
      cfg.matmulSpec A B m n := by
    intro heq
    apply hdiff
    linarith
  have hnotSeq : ¬ DistEquiv (upstreamOddLaunch cfg) (seqGemmLaunch cfg) init cfg.observeC := by
    intro heq
    obtain ⟨s₂, f₂, hr₂, hc₂, ho₂⟩ := (heq (cfg.observeC final.mem.cell)).1 ⟨sched, final, hrun, hcomp, rfl⟩
    have hcell := congrFun (congrFun ho₂ ⟨m, hmM⟩) ⟨n, hnN⟩
    have hseq := (seqGemmLaunch_post cfg hinit hr₂ hc₂).1 ⟨m, hmM⟩ ⟨n, hnN⟩
    have hbad := hOut m hm n hn
    simp only [GemmConfig.observeC] at hcell
    rw [hseq, hbad] at hcell
    have hopt : cfg.matmulSpec A B m n = cfg.matmulSpec A B m n -
        cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * cfg.stages) m n +
        cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * (cfg.stages - 1)) m n := by
      have := congrArg (fun c => c.readAs .fp16) hcell
      simp only [MemCell.readAs, MemCell.of, dite_true, cast_eq] at this
      exact Option.some.inj (Option.some.inj this)
    exact hvalNe hopt.symm
  have hnotWs : ¬ DistEquiv (upstreamOddLaunch cfg) (wsGemmLaunch cfg r) init cfg.observeC := by
    intro heq
    obtain ⟨s₂, f₂, hr₂, hc₂, ho₂⟩ := (heq (cfg.observeC final.mem.cell)).1 ⟨sched, final, hrun, hcomp, rfl⟩
    have hcell := congrFun (congrFun ho₂ ⟨m, hmM⟩) ⟨n, hnN⟩
    have hws := (wsGemmLaunch_post hinit hr₂ hc₂).1 ⟨m, hmM⟩ ⟨n, hnN⟩
    have hbad := hOut m hm n hn
    simp only [GemmConfig.observeC] at hcell
    rw [hws, hbad] at hcell
    have hopt : cfg.matmulSpec A B m n = cfg.matmulSpec A B m n -
        cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * cfg.stages) m n +
        cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * (cfg.stages - 1)) m n := by
      have := congrArg (fun c => c.readAs .fp16) hcell
      simp only [MemCell.readAs, MemCell.of, dite_true, cast_eq] at this
      exact Option.some.inj (Option.some.inj this)
    exact hvalNe hopt.symm
  exact ⟨hnotDrf, hnotSafe, hnotSeq, hnotWs⟩

end Negative
end VeriTile.Bench.Equiv.GemmWarpSpecialized
