-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619
-- Licence: MIT
-- Changes: list-valued footprints of the launch's stages, toward its data-race freedom
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerDRF

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 2 (DRF),
second step: the cells every stage of `A2AConsumerSound.launch` reads and writes.

- `ftsL`: a list-valued over-approximation of `stmtsFoot` for the statement forms the
  launch runs (assignments whose operand is pure or a load with pure operands, stores with
  pure operands, and a one-iteration `range` over one assignment). `ftsL_sound`: whenever
  it returns lists, they contain every cell of `stmtsFoot`.
- `SegFoot`: per stage, where its segment may read and write, as physical addresses.
  `seg_foot`: every stage's segment, run under its invariant, stays inside `SegFoot`. The
  per-stage facts are kernel-checked on the compiled cuts.
- `hfoot_run`: on every run, every segment occurrence is inside `SegFoot` of a stage of its
  agent.
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerDRF
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
noncomputable section

/-! ### List-valued footprints -/

abbrev FootL := List BlockCell × List BlockCell

/-- `f` is inside the lists `F`. -/
def FootLe (f : Foot) (F : FootL) : Prop := (∀ c ∈ f.1, c ∈ F.1) ∧ ∀ c ∈ f.2, c ∈ F.2

def memPure {d : TileDType} {sh : TileShape} : MemAccess d sh → Bool
  | .region _ off => pureOp off
  | .ptr p => pureOp p
  | .blockPtr .. => Bool.false

def maskPure {d : TileDType} {sh : TileShape} : MaskOpt d sh → Bool
  | .none => Bool.true
  | .mask m => pureOp m
  | .maskOther m o => pureOp m && pureOp o

/-- The lanes a mask leaves active (none when the mask does not evaluate). -/
def activeL {d : TileDType} {sh : TileShape} (mask : MaskOpt d sh) (s : BlockState) : List (TileIndex sh) :=
  match mask with
  | .none => TileShape.allIndices sh
  | .mask m | .maskOther m _ => match evalOp m s with
    | some ms => (TileShape.allIndices sh).filter fun i => ms.data i
    | none => []

/-- The cells a memory operand addresses at the lanes `act`. -/
def cellsL {d : TileDType} {sh : TileShape} (mem : MemAccess d sh) (s : BlockState)
    (act : List (TileIndex sh)) : Option (List BlockCell) :=
  match mem with
  | .region r off => (evalOp off s).map fun offs => act.map fun i => (Region.cast r, offs.data i)
  | .ptr p => (evalOp p s).map fun ps => act.map fun i => ((ps.data i).1, (ps.data i).2)
  | .blockPtr .. => none

/-- The cells a load with pure operands reads: its active lanes; otherwise no answer. -/
def loadReadsL {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState) : Option (List BlockCell) :=
  match e with
  | .load _ mem mask _ => if memPure mem && maskPure mask then cellsL mem s (activeL mask s) else none
  | _ => none

/-- The cells an operand reads: none for a pure operand; a load with pure operands, alone
or added to a pure operand (the `reduced_topk += tl.load(...)` loop body); otherwise no
answer. -/
def opReadsL {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState) : Option (List BlockCell) :=
  if pureOp e then some [] else
  match e with
  | .add _ _ a b => if pureOp a then loadReadsL b s else none
  | _ => loadReadsL e s

/-- The statement step the list footprints follow: scalar unmasked stores (as the
frontend's fast path does), and otherwise `simpleStmt`. -/
def nxt : Stmt → BlockState → Option BlockState
  | .store d [] (.region rg off) v .none, s => do
    let value ← evalOp v s
    let o ← evalOp off s
    return s.writeMemTyped d (Region.cast rg) (o.data PUnit.unit) (value.data PUnit.unit)
  | .store d [] (.ptr p) v .none, s => do
    let value ← evalOp v s
    let address := (← evalOp p s).data PUnit.unit
    return s.writeMemTyped d address.1 address.2 (value.data PUnit.unit)
  | st, s => simpleStmt st s

theorem nxt_sound {st : Stmt} {s s' : BlockState} (h : nxt st s = some s') : stepStmt st s = some s' := by
  unfold nxt at h
  split at h
  · rw [stepStmt]; exact h
  · rw [stepStmt]; exact h
  · exact simpleStmt_sound h

/-- The cells one statement reads and writes. -/
def ftL (st : Stmt) (s : BlockState) : Option FootL :=
  match st with
  | .assign _ _ _ e => (opReadsL e s).map fun R => (R, [])
  | .store _ _ mem v mask =>
    if memPure mem && pureOp v && maskPure mask then (cellsL mem s (activeL mask s)).map fun W => ([], W)
    else none
  | .forRange idx a b c [.assign _ _ _ e] =>
    if c ≠ 0 ∧ a < b ∧ b ≤ a + c then (opReadsL e (s.setReg idx .nat [] (Tile.scalar a))).map fun R => (R, [])
    else none
  | _ => none

/-- The cells a statement list reads and writes. -/
def ftsL : List Stmt → BlockState → Option FootL
  | [], _ => some ([], [])
  | st :: rest, s => do
    let f ← ftL st s
    let s' ← nxt st s
    let g ← ftsL rest s'
    return (f.1 ++ g.1, f.2 ++ g.2)

/-! ### Soundness -/

theorem memReads_pure {d : TileDType} {sh : TileShape} (mem : MemAccess d sh) (h : memPure mem = Bool.true)
    (s : BlockState) : memReads mem s = ∅ := by
  cases mem with
  | region r off => simp only [memPure] at h; simp [memReads, opReads_of_pureOp _ h]
  | ptr q => simp only [memPure] at h; simp [memReads, opReads_of_pureOp _ h]
  | blockPtr q bc => exact absurd h Bool.false_ne_true

theorem maskReads_pure {d : TileDType} {sh : TileShape} (mask : MaskOpt d sh) (h : maskPure mask = Bool.true)
    (s : BlockState) : maskReads mask s = ∅ := by
  cases mask with
  | none => rfl
  | mask m => simp only [maskPure] at h; simp [maskReads, opReads_of_pureOp _ h]
  | maskOther m o =>
    simp only [maskPure, Bool.and_eq_true] at h; simp [maskReads, opReads_of_pureOp _ h.1]

theorem activeL_sound {d : TileDType} {sh : TileShape} (mask : MaskOpt d sh) (s : BlockState)
    {i : TileIndex sh} (hi : mask.Active s i) : i ∈ activeL mask s := by
  cases mask with
  | none => simp [activeL]
  | mask m =>
    obtain ⟨ms, he, hm⟩ := hi
    simp [activeL, he, hm]
  | maskOther m o =>
    obtain ⟨ms, he, hm⟩ := hi
    simp [activeL, he, hm]

theorem cellsL_sound {d : TileDType} {sh : TileShape} (mem : MemAccess d sh) (s : BlockState)
    (mask : MaskOpt d sh) {L : List BlockCell} (h : cellsL mem s (activeL mask s) = some L) :
    ∀ c ∈ accessCells mem s (mask.Active s), c ∈ L := by
  intro c hc
  cases mem with
  | region r off =>
    obtain ⟨offs, he, i, hi, rfl⟩ := hc
    simp only [cellsL, he, Option.map_some, Option.some.injEq] at h
    subst h
    exact List.mem_map.mpr ⟨i, activeL_sound mask s hi, rfl⟩
  | ptr p =>
    obtain ⟨ps, he, i, hi, rfl⟩ := hc
    simp only [cellsL, he, Option.map_some, Option.some.injEq] at h
    subst h
    exact List.mem_map.mpr ⟨i, activeL_sound mask s hi, rfl⟩
  | blockPtr p bc => cases h

theorem loadReadsL_load {d : TileDType} {sh : TileShape} (mem : MemAccess d sh) (mask : MaskOpt d sh)
    (pad : PaddingOption) (s : BlockState) {L : List BlockCell}
    (h : loadReadsL (Op.load d mem mask pad) s = some L) : ∀ c ∈ opReads (Op.load d mem mask pad) s, c ∈ L := by
  intro c hc
  simp only [loadReadsL] at h
  split at h
  · rename_i hm
    simp only [Bool.and_eq_true] at hm
    rw [opReads.eq_def] at hc
    dsimp only at hc
    rcases hc with hc | hc | hc
    · cases mem with
      | region r off => simp only [memPure] at hm; simp [opReads_of_pureOp off hm.1 s] at hc
      | ptr q => simp only [memPure] at hm; simp [opReads_of_pureOp q hm.1 s] at hc
      | blockPtr q bc => simp [memPure] at hm
    · cases mask with
      | none => exact absurd hc (by simp)
      | mask m =>
        simp only [maskPure] at hm
        simp [opReads_of_pureOp m hm.2 s] at hc
      | maskOther m o =>
        simp only [maskPure, Bool.and_eq_true] at hm
        simp [opReads_of_pureOp m hm.2.1 s, opReads_of_pureOp o hm.2.2 s] at hc
    exact cellsL_sound mem s mask h c hc
  · cases h

theorem loadReadsL_sound {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState) {L : List BlockCell}
    (h : loadReadsL e s = some L) : ∀ c ∈ opReads e s, c ∈ L := by
  cases e
  case load => exact loadReadsL_load _ _ _ s h
  all_goals simp [loadReadsL] at h

theorem opReadsL_sound {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState) {L : List BlockCell}
    (h : opReadsL e s = some L) : ∀ c ∈ opReads e s, c ∈ L := by
  intro c hc
  unfold opReadsL at h
  by_cases hp : pureOp e = Bool.true
  · rw [opReads_of_pureOp e hp s] at hc; exact hc.elim
  · rw [if_neg hp] at h
    split at h
    · rename_i a b
      split at h
      · rename_i ha
        rw [opReads, opReads_of_pureOp a ha s, Set.empty_union] at hc
        exact loadReadsL_sound b s h c hc
      · cases h
    · exact loadReadsL_sound e s h c hc

theorem ftL_sound {st : Stmt} {s : BlockState} {F : FootL} (h : ftL st s = some F) : FootLe (stmtFoot st s) F := by
  unfold ftL at h
  split at h
  · rename_i e
    obtain ⟨R, hR, rfl⟩ := Option.map_eq_some_iff.mp h
    rw [stmtFoot]
    exact ⟨opReadsL_sound e s hR, fun c hc => hc.elim⟩
  · rename_i mem v mask
    split at h
    · rename_i hp
      simp only [Bool.and_eq_true] at hp
      obtain ⟨W, hW, rfl⟩ := Option.map_eq_some_iff.mp h
      rw [stmtFoot]
      refine ⟨fun c hc => ?_, cellsL_sound mem s mask hW⟩
      simp [memReads_pure mem hp.1.1, opReads_of_pureOp v hp.1.2, maskReads_pure mask hp.2] at hc
    · cases h
  · rename_i idx a b c d sh n e
    split at h
    · rename_i hc
      obtain ⟨R, hR, rfl⟩ := Option.map_eq_some_iff.mp h
      rw [stmtFoot, rangeFoot_lt hc.1 hc.2.1]
      have hge : ¬ a + c < b := by omega
      refine ⟨fun x hx => ?_, fun x hx => ?_⟩
      · simp only [Foot.seq_fst, Set.mem_union] at hx
        rcases hx with hx | hx
        · rw [stmtsFoot_singleton, stmtFoot] at hx
          exact opReadsL_sound e _ hR x hx
        · split at hx
          · rw [rangeFoot_ge hc.1 hge] at hx; exact hx.elim
          · exact hx.elim
      · simp only [Foot.seq_snd, Set.mem_union] at hx
        rcases hx with hx | hx
        · rw [stmtsFoot_singleton, stmtFoot] at hx; exact hx.elim
        · split at hx
          · rw [rangeFoot_ge hc.1 hge] at hx; exact hx.elim
          · exact hx.elim
    · cases h
  · cases h

theorem ftsL_sound : ∀ {code : List Stmt} {s : BlockState} {F : FootL}, ftsL code s = some F →
    FootLe (stmtsFoot code s) F
  | [], s, F, h => by
    simp only [ftsL, Option.some.injEq] at h; subst h
    rw [stmtsFoot]; exact ⟨fun c hc => hc.elim, fun c hc => hc.elim⟩
  | st :: rest, s, F, h => by
    simp only [ftsL, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at h
    obtain ⟨f, hf, s', hs', g, hg, rfl⟩ := h
    have h1 := ftL_sound hf
    have h2 := ftsL_sound hg
    rw [stmtsFoot, nxt_sound hs']
    exact ⟨fun c hc => by
        rcases hc with hc | hc
        · exact List.mem_append_left _ (h1.1 c hc)
        · exact List.mem_append_right _ (h2.1 c hc),
      fun c hc => by
        rcases hc with hc | hc
        · exact List.mem_append_left _ (h1.2 c hc)
        · exact List.mem_append_right _ (h2.2 c hc)⟩

/-! ### From list footprints to a segment's addresses -/

/-- Every cell of `F` resolves, at agent `a`, to an address that `pR` (reads) and `pW`
(writes) accept. -/
def chk (a : Agent) (pR pW : Addr → Bool) (F : FootL) : Bool :=
  F.1.all (fun q => pR (ViewName.address a q.1 q.2)) && F.2.all (fun q => pW (ViewName.address a q.1 q.2))

open private view_setView_of_enter from bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerProducer

/-- A segment of `agentProgramLocal` stays inside the addresses its list footprint
accepts. -/
theorem seg_chk {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c) {pc : Cursor} {σ start : DistState}
    {cut : CutResult} {F : FootL} {pR pW : Addr → Bool}
    (hp : pc.prepare args (σ.view args.agent) = some cut) (hd : enterDist args pc σ = some start)
    (hF : ftsL cut.evaluated.code (start.view args.agent) = some F) (hk : chk args.agent pR pW F = Bool.true) :
    (∀ p ∈ ((agentProgramLocal args).segment pc).reads σ, pR p = Bool.true) ∧
      ∀ p ∈ ((agentProgramLocal args).segment pc).writes σ, pW p = Bool.true := by
  have hc : prepareLocal args pc σ = some cut := by simpa [prepareLocal, ha] using hp
  have hL := ftsL_sound hF
  simp only [chk, Bool.and_eq_true, List.all_eq_true] at hk
  simp only [agentProgramLocal, hc, hd, Segment.ofStmts]
  refine ⟨?_, ?_⟩
  · rintro p ⟨q, hq, rfl⟩; exact hk.1 q (hL.1 q hq)
  · rintro p ⟨q, hq, rfl⟩; exact hk.2 q (hL.2 q hq)

theorem enterDist_plain {args : LaunchArgs} {pc : Cursor} (h : pc.returned = none) (σ : DistState) :
    enterDist args pc σ = some σ := by
  simp [enterDist, h]

theorem enterDist_entered {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c) {pc : Cursor} {σ : DistState}
    {s' : BlockState} (h : pc.enter (σ.view args.agent) = some s') :
    ∃ start, enterDist args pc σ = some start ∧ start.view args.agent = s' :=
  ⟨_, enterDist_of_enter h, view_setView_of_enter ha σ h⟩

/-! ### Where each stage reads and writes -/

/-- The consumer CTA's peer-store stage reads its own rank's `input` rows. -/
def ctaR (r : Nat) (p : Addr) : Bool := decide (p.space = .global r) && decide (p.region = "input")
/-- ... and writes the `symm` cell `r` (of a peer). -/
def ctaW (r : Nat) (p : Addr) : Bool := decide (p.region = "symm") && decide (p.offset = r)
/-- A producer's GEMM store reads `gemm_out` ... -/
def prodR (p : Addr) : Bool := decide (p.region = "gemm_out")
/-- ... and writes rows `2j` and `2j + 1` of its rank's `input`. -/
def prodW (r j : Nat) (p : Addr) : Bool :=
  decide (p.space = .global r) && decide (p.region = "input") && decide (p.offset / 2 = j)
/-- The last producer's counter reset writes its rank's counter. -/
def resetW (r : Nat) (p : Addr) : Bool := decide (p = counterAddr r)

/-- The addresses each stage may read. -/
def footR : Who → PC → Addr → Bool
  | .cta r, .cta .afterReady => ctaR r
  | .prod _ _, .prod .start => prodR
  | _, _ => fun _ => Bool.false

/-- The addresses each stage may write. -/
def footW : Who → PC → Addr → Bool
  | .cta r, .cta .afterReady => ctaW r
  | .prod r j, .prod .start => prodW r j
  | .prod r _, .prod .ready => resetW r
  | _, _ => fun _ => Bool.false

/-! ### Kernel-checked stage facts -/

@[irreducible] def CtaFoot (r : Nat) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  (ftsL (codeB r) (mixA r m₀ m)).map (chk (ctaAgent r) (ctaR r) (ctaW r)) = some Bool.true

theorem ctaFoot_0 (m₀ m : RegionName → Nat → MemCell) : CtaFoot 0 m₀ m := by unfold CtaFoot; kernel_rfl
theorem ctaFoot_1 (m₀ m : RegionName → Nat → MemCell) : CtaFoot 1 m₀ m := by unfold CtaFoot; kernel_rfl

theorem cta_foot (r : Fin 2) (m₀ m : RegionName → Nat → MemCell) :
    (ftsL (codeB r) (mixA r m₀ m)).map (chk (ctaAgent r) (ctaR r) (ctaW r)) = some Bool.true := by
  have h : CtaFoot r m₀ m := by fin_cases r; exacts [ctaFoot_0 m₀ m, ctaFoot_1 m₀ m]
  unfold CtaFoot at h; exact h

/-- The list footprint of a producer stage, on the view the stage runs on. -/
@[irreducible] def ProdFoot (keep : Bool) (r j : Fin 2) (s : PPC) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  ((prodCursor keep r j s).prepare (prodArgs r j) (prodView keep r j m₀ m s)).bind (fun cut =>
    ((prodCursor keep r j s).enter (prodView keep r j m₀ m s)).bind (fun s' =>
      (ftsL cut.evaluated.code s').map (chk (prodAgent r j) (footR (.prod r j) (.prod s)) (footW (.prod r j) (.prod s))))) =
    some Bool.true

theorem prodFoot_false_0_0_start (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 0 0 .start m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_0_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 0 0 (.rmw Bool.false) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_0_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 0 0 (.rmw Bool.true) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_0_0_ready (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 0 0 .ready m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_0_1_start (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 0 1 .start m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_0_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 0 1 (.rmw Bool.false) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_0_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 0 1 (.rmw Bool.true) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_0_1_ready (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 0 1 .ready m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_1_0_start (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 1 0 .start m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_1_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 1 0 (.rmw Bool.false) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_1_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 1 0 (.rmw Bool.true) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_1_0_ready (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 1 0 .ready m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_1_1_start (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 1 1 .start m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_1_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 1 1 (.rmw Bool.false) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_1_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 1 1 (.rmw Bool.true) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_false_1_1_ready (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.false 1 1 .ready m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_0_0_start (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 0 0 .start m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_0_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 0 0 (.rmw Bool.false) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_0_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 0 0 (.rmw Bool.true) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_0_0_ready (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 0 0 .ready m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_0_1_start (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 0 1 .start m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_0_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 0 1 (.rmw Bool.false) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_0_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 0 1 (.rmw Bool.true) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_0_1_ready (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 0 1 .ready m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_1_0_start (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 1 0 .start m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_1_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 1 0 (.rmw Bool.false) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_1_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 1 0 (.rmw Bool.true) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_1_0_ready (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 1 0 .ready m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_1_1_start (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 1 1 .start m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_1_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 1 1 (.rmw Bool.false) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_1_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 1 1 (.rmw Bool.true) m₀ m := by
  unfold ProdFoot; kernel_rfl
theorem prodFoot_true_1_1_ready (m₀ m : RegionName → Nat → MemCell) : ProdFoot Bool.true 1 1 .ready m₀ m := by
  unfold ProdFoot; kernel_rfl

theorem prod_foot (keep : Bool) (r j : Fin 2) (s : PPC) (hs : s ≠ .stuck) (m₀ m : RegionName → Nat → MemCell) :
    ProdFoot keep r j s m₀ m := by
  cases s with
  | stuck => exact (hs rfl).elim
  | start =>
    cases keep <;> fin_cases r <;> fin_cases j
    exacts [prodFoot_false_0_0_start m₀ m, prodFoot_false_0_1_start m₀ m, prodFoot_false_1_0_start m₀ m, prodFoot_false_1_1_start m₀ m, prodFoot_true_0_0_start m₀ m, prodFoot_true_0_1_start m₀ m, prodFoot_true_1_0_start m₀ m, prodFoot_true_1_1_start m₀ m]
  | rmw last =>
    cases last <;> cases keep <;> fin_cases r <;> fin_cases j
    exacts [prodFoot_false_0_0_rmw0 m₀ m, prodFoot_false_0_1_rmw0 m₀ m, prodFoot_false_1_0_rmw0 m₀ m, prodFoot_false_1_1_rmw0 m₀ m, prodFoot_true_0_0_rmw0 m₀ m, prodFoot_true_0_1_rmw0 m₀ m, prodFoot_true_1_0_rmw0 m₀ m, prodFoot_true_1_1_rmw0 m₀ m, prodFoot_false_0_0_rmw1 m₀ m, prodFoot_false_0_1_rmw1 m₀ m, prodFoot_false_1_0_rmw1 m₀ m, prodFoot_false_1_1_rmw1 m₀ m, prodFoot_true_0_0_rmw1 m₀ m, prodFoot_true_0_1_rmw1 m₀ m, prodFoot_true_1_0_rmw1 m₀ m, prodFoot_true_1_1_rmw1 m₀ m]
  | ready =>
    cases keep <;> fin_cases r <;> fin_cases j
    exacts [prodFoot_false_0_0_ready m₀ m, prodFoot_false_0_1_ready m₀ m, prodFoot_false_1_0_ready m₀ m, prodFoot_false_1_1_ready m₀ m, prodFoot_true_0_0_ready m₀ m, prodFoot_true_0_1_ready m₀ m, prodFoot_true_1_0_ready m₀ m, prodFoot_true_1_1_ready m₀ m]

/-! ### Every stage's segment stays inside its footprint -/

/-- **Stage footprints.** The segment of every stage, run under its invariant, reads only
addresses `footR` accepts and writes only addresses `footW` accepts. -/
theorem seg_foot (keep : Bool) (x : Who) (p : PC) (σ : DistState) (hI : Inv keep x p (σ.view x.agent)) :
    (∀ a ∈ ((stagesOf keep x).program.segment p).reads σ, footR x p a = Bool.true) ∧
      ∀ a ∈ ((stagesOf keep x).program.segment p).writes σ, footW x p a = Bool.true := by
  have hgd := inv_guard hI
  have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
  rw [← hag] at hgd
  have hR : ((stagesOf keep x).program.segment p).reads σ =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).reads σ := if_pos hgd
  have hW : ((stagesOf keep x).program.segment p).writes σ =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).writes σ := if_pos hgd
  have hpure : PureStage x p → ((stagesOf keep x).program.segment p).reads σ = ∅ ∧
      ((stagesOf keep x).program.segment p).writes σ = ∅ := stage_foot_pure keep x p σ hI
  by_cases hps : PureStage x p
  · obtain ⟨h1, h2⟩ := hpure hps
    rw [h1, h2]; exact ⟨fun _ h => h.elim, fun _ h => h.elim⟩
  rw [hR, hW]
  cases x with
  | lane r t => cases p <;> exact (hps trivial).elim
  | cta r =>
    cases p with
    | cta s =>
        have hs : s = .afterReady := by by_contra h; exact hps h
        subst hs
        obtain ⟨s', hs', g⟩ := hgd
        cases hs'
        obtain ⟨cut, hc, hcode, -⟩ := cta_prepare r .afterReady _ g
        obtain ⟨m₀, g⟩ := g
        have hk := cta_foot r m₀ (σ.view (ctaAgent r)).mem
        obtain ⟨F, hF, hk⟩ := Option.map_eq_some_iff.mp hk
        refine seg_chk (args := runArgs r) (c := ⟨r, [0]⟩) rfl hc (enterDist_plain (cta_returned r _) σ) ?_ hk
        change ftsL cut.evaluated.code (σ.view (ctaAgent r)) = some F
        rw [hcode]; change ftsL (codeB r) _ = _
        change σ.view (ctaAgent r) = mixA r m₀ (σ.view (ctaAgent r)).mem at g
        rw [g]; exact hF
    | _ => exact hI.elim
  | prod r j =>
    cases p with
    | prod s =>
        have hs : s ≠ .stuck := by rintro rfl; exact hI
        change prodGuard keep r j s (σ.view (prodAgent r j)) at hI
        obtain ⟨m₀, hv⟩ : ∃ m₀, σ.view (prodAgent r j) = prodView keep r j m₀ (σ.view (prodAgent r j)).mem s := by
          cases s with
          | start => exact ⟨(σ.view (prodAgent r j)).mem, hI⟩
          | rmw _ => exact hI
          | ready => exact hI
          | stuck => exact hI.elim
        have hk := prod_foot keep r j s hs m₀ (σ.view (prodAgent r j)).mem
        unfold ProdFoot at hk
        rw [← hv] at hk
        obtain ⟨cut, hc, hk⟩ := Option.bind_eq_some_iff.mp hk
        obtain ⟨s', he, hk⟩ := Option.bind_eq_some_iff.mp hk
        obtain ⟨F, hF, hk⟩ := Option.map_eq_some_iff.mp hk
        obtain ⟨start, hd, hsv⟩ := enterDist_entered (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl he
        exact seg_chk (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl hc hd (by rw [hsv]; exact hF) hk
    | _ => exact hI.elim

/-! ### Along every run -/

/-- **Segment footprints along every run.** Every segment occurrence of the history reads
only addresses `footR` accepts and writes only addresses `footW` accepts, for a stage of
its agent. -/
theorem hfoot_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) {a : Agent} {R W : Set Addr}
    (ho : .segment a R W ∈ f.history) :
    ∃ x p, a = x.agent ∧ (∀ q ∈ R, footR x p q = Bool.true) ∧ ∀ q ∈ W, footW x p q = Bool.true := by
  obtain ⟨x, p, σ, hI, hx, rfl, rfl⟩ := hseg_run hstart hz run _ ho _ R W rfl
  exact ⟨x, p, hx, seg_foot keep x p σ hI⟩

#axiomsClean ftsL_sound
#axiomsClean cta_foot
#axiomsClean prod_foot
#axiomsClean seg_foot
#axiomsClean hfoot_run
#print_trust_assumptions seg_foot
#print_trust_assumptions hfoot_run

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
