-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327
-- Licence: MIT
-- Changes: run the repaired elected producer branches of both ranks behind a model GEMM-store segment, as guarded stage programs
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerLaunch
import bench.dist.GuardedFootprint
import VeriTile.Meta.KernelRfl

/-! Step 2 of the source-level D4 consumer obligations (#187), part 1: the producers.

- `gemmStore` is the model GEMM-store segment: the elected thread of producer CTA
  `j + 1` copies its tile, rows `2j` and `2j + 1` of `gemm_out`, into the consumer's
  `input` rows. It is a model, not source.
- After it the thread runs the compiled repaired elected branch
  (`A2AConsumer.producer keep`, `CounterRepair.ordinary` / `persistent`) on
  `prodArgs r j`, the per-rank copy of `producerArgs`.
- The stage after the counter RMW depends on the value read (`prodCont`): 0 and 1
  select the two branches, any other value stops the agent.
- `localStages_good`: a guarded stage program over `agentProgramLocal` whose stages
  prepare, enter and emit a fixed group under memory-free guards is `Good`
  (`NextLocal`, `FootprintSound`, fixed groups). This also covers a cursor that
  carries the RMW's returned register, which `Stages.Exact` does not.
  `prodStages_good` instantiates it for every producer. -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

/-! ### `Good` stage programs -/

section good
variable {S : Type}

/-- What `SoundLaunch` needs of one agent's stage program: the next step under
the guard is the fixed group `grp s`, `NextLocal`, and `FootprintSound`. -/
structure Stages.Good (P : Stages S) (grp : S → Option (Emission × List Emission)) : Prop where
  next : ∀ s σ, P.guard s (σ.view P.agent) → P.program.next s σ = fixedNext (P.cont s) (grp s)
  nextLocal : P.program.NextLocal
  footprints : ∀ s, (P.program.segment s).FootprintSound

theorem Stages.Exact.good {P : Stages S} {code : S → List Stmt} {grp : S → Option (Emission × List Emission)}
    (hE : P.Exact code grp) {c : Cta} (ha : P.agent.cta? = some c) : P.Good grp where
  next _ _ g := (hE.of_guard g).2.2.2
  nextLocal := hE.nextLocal
  footprints := hE.footprintSound ha

theorem Stages.Good.next_emit {P : Stages S} {grp : S → Option (Emission × List Emission)} (hG : P.Good grp)
    {s : S} {σ : DistState} {h : Emission} {t : List Emission} {k : List (Option MemCell) → S}
    (hn : P.program.next s σ = .emitGroup h t k) : grp s = some (h, t) ∧ k = P.cont s := by
  by_cases g : P.guard s (σ.view P.agent)
  · rw [hG.next s σ g] at hn
    cases hg : grp s with
    | none => rw [hg] at hn; cases hn
    | some ht =>
      obtain ⟨h', t'⟩ := ht
      rw [hg] at hn
      simp only [fixedNext, Next.emitGroup.injEq] at hn
      obtain ⟨rfl, rfl, rfl⟩ := hn
      exact ⟨rfl, rfl⟩
  · rw [(Stages.Exact.not_guard g).2.2.2] at hn; cases hn

end good

end VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.Dist.GuardedFootprint
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
noncomputable section
set_option maxRecDepth 30000


section good2
variable {S : Type}

/-- The emissions of a prepared cut, without its continuation. -/
def headsOf (a : Agent) (x : Option CutResult) : Option (Emission × List Emission) :=
  (x.bind (·.next)).map (fun gk => (gk.1.head.emission a, gk.1.tail.map (·.emission a)))

theorem next_red {args : LaunchArgs} (hcta : args.agent.cta?.isSome = Bool.true) (pc : Cursor) (σ : DistState) :
    nextHeads ((agentProgramLocal args).next pc σ) = headsOf args.agent (pc.prepare args (σ.view args.agent)) := by
  have : (agentProgramLocal args).next pc σ =
      match (pc.prepare args (σ.view args.agent)).bind (·.next) with
      | none => .finish
      | some (g, rest) => .emitGroup (g.head.emission args.agent) (g.tail.map (·.emission args.agent)) (rest.resume g) := by
    rcases args with ⟨agent⟩
    cases agent with
    | rank _ => cases hcta
    | cta _ => rfl
    | group _ _ => rfl
    | thread _ _ _ => rfl
  rw [this, headsOf]
  cases (pc.prepare args (σ.view args.agent)).bind (·.next) with
  | none => rfl
  | some x => obtain ⟨g, rest⟩ := x; rfl

theorem enterDist_of_enter {args : LaunchArgs} {pc : Cursor} {σ : DistState} {s' : BlockState}
    (h : pc.enter (σ.view args.agent) = some s') : enterDist args pc σ = some (σ.setView args.agent s') := by
  unfold enterDist
  cases hret : pc.returned with
  | none =>
    have hs : s' = σ.view args.agent := by
      unfold Cursor.enter at h
      cases hinv : pc.invalid <;> simp only [hinv] at h
      · simp only [hret] at h; cases h; rfl
      · cases h
    simp [hs, DistState.setView_view]
  | some _ => simp [h]

/-- A guarded stage program over `agentProgramLocal args`. -/
def localStages (args : LaunchArgs) (cursorOf : S → Cursor) (guard : S → BlockState → Prop)
    (cont : S → List (Option MemCell) → S) : Stages S :=
  { agent := args.agent, base := agentProgramLocal args, cursorOf, guard, cont }

open Classical in
/-- A guarded stage program over `agentProgramLocal` whose stages prepare, enter and
emit a fixed group under memory-free guards is `Good`. -/
theorem localStages_good {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c)
    (hbr : ∀ Q, args.ByteRangeRespects Q) {cursorOf : S → Cursor} {guard : S → BlockState → Prop}
    {cont : S → List (Option MemCell) → S} {grp : S → Option (Emission × List Emission)}
    (hmem : ∀ s, MemFree (guard s))
    (hprep : ∀ s b, guard s b → ((cursorOf s).prepare args b).isSome = Bool.true)
    (hent : ∀ s b, guard s b → ((cursorOf s).enter b).isSome = Bool.true)
    (hheads : ∀ s b, guard s b → headsOf args.agent ((cursorOf s).prepare args b) = grp s) :
    (localStages args cursorOf guard cont).Good grp := by
  have hcta : args.agent.cta?.isSome = Bool.true := by rw [ha]; rfl
  have hnext : ∀ s σ, guard s (σ.view args.agent) →
      (localStages args cursorOf guard cont).program.next s σ = fixedNext (cont s) (grp s) := by
    intro s σ g
    show (if guard s (σ.view args.agent) then mapNext (cont s) ((agentProgramLocal args).next (cursorOf s) σ)
      else .finish) = _
    rw [if_pos g, mapNext_eq, next_red hcta, hheads s _ g]
  refine ⟨hnext, ?_, fun s => ?_⟩
  · intro s σ τ _ hloc
    change DistState.SameLocal args.agent σ τ at hloc
    by_cases g : guard s (σ.view args.agent)
    · rw [hnext s σ g, hnext s τ ((hmem s).sameLocal hloc g)]
    · have g' : ¬ guard s (τ.view args.agent) := fun g' => g ((hmem s).sameLocal (sameLocal_symm hloc) g')
      rw [(Stages.Exact.not_guard (P := localStages args cursorOf guard cont) g).2.2.2,
        (Stages.Exact.not_guard (P := localStages args cursorOf guard cont) g').2.2.2]
  · exact guarded_agentProgramLocal_footprintSound (G := guard s) (pc := cursorOf s) ha hbr
      (fun σ₁ σ₂ hl => ⟨(hmem s).sameLocal hl, (hmem s).sameLocal (sameLocal_symm hl)⟩)
      (fun σ g => Option.isSome_iff_exists.mp (hprep s _ g))
      (fun σ g => by
        obtain ⟨s', hs'⟩ := Option.isSome_iff_exists.mp (hent s _ g)
        exact ⟨s', hs', enterDist_of_enter hs'⟩)

end good2

/-! ### The producers -/

def gemmStoreSig : CallSignature where
  pointers := [("gemm_ptr", .fp16), ("input_ptr", .fp16)]
  scalars := [("tile", .integer)]

/-- Model GEMM-store segment (not source): the producer's tile, rows `2 * tile` and
`2 * tile + 1` of `gemm_out`, is stored into the same rows of the consumer's `input`. -/
def gemmKernel (gemm_ptr input_ptr : RegionName) : ComputeKernel :=
  with_triton_signature gemmStoreSig in triton {
  row = tile * 2
  tl.store(input_ptr + row, tl.load(gemm_ptr + row))
  tl.store(input_ptr + row + 1, tl.load(gemm_ptr + row + 1))
}

def gemmStore (gemm_ptr input_ptr : RegionName) : Body :=
  Body.ofKernel (((gemmKernel gemm_ptr input_ptr).toAlgorithm?).toOption.getD ⟨[], [], []⟩)

/-- The elected thread of producer CTA `j + 1` on rank `r`. -/
def prodAgent (r j : Nat) : Agent := .thread ⟨r, [j + 1]⟩ 0 0

/-- `producerArgs` of `A2AConsumer` for every rank and producer CTA. -/
def prodArgs (r j : Nat) : LaunchArgs where
  agent := prodAgent r j
  numRanks := 2
  symmetric := fun _ => Bool.false
  signalRegion := fun p => if p.region = "counter" ∨ p.region = "ready" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

/-- Group 0 with two tiles; producer `j` has tile `j`. The pinned geometry is
`num_block_m = 2`, `tiles_n_this_group = 1` (pin 197–204); the registers here are
1 and 2, which is the same for the elected branch, as it reads only the product
`num_block_m * tiles_n_this_group = 2` (pin 244). -/
def prodRegs (j : Nat) : BlockState :=
  let s : BlockState := default
  let s := s.setReg "group_id" .int [] (Tile.scalar 0)
  let s := s.setReg "num_block_m" .int [] (Tile.scalar 1)
  let s := s.setReg "tiles_n_this_group" .int [] (Tile.scalar 2)
  let s := s.setReg "tile" .int [] (Tile.scalar (j : Int))
  { s with pids := DistState.programIds [j + 1] }

/-- The model GEMM store, then the compiled elected branch. -/
def prodStart (keep : Bool) : Cursor :=
  { work := [.code (gemmStore "gemm_out" "input").nodes, .code (producer keep).nodes] }

/-- The value the counter RMW reads: 1 for the last CTA of the group, 0 otherwise. -/
def lastVal (last : Bool) : MemCell := .of .nat (if last then 1 else 0)

/-- Producer stages: before the GEMM store, after the counter RMW (`last` read 1),
after the ready store, and stopped. -/
inductive PPC
  | start
  | rmw (last : Bool)
  | ready
  | stuck

def resumeAt (x : Option CutResult) (vs : List (Option MemCell)) : Cursor :=
  match x.bind (·.next) with
  | some (g, rest) => rest.resume g vs
  | none => { work := [] }

def stateOf (x : Option CutResult) : BlockState := (x.map (·.evaluated.state)).getD default

/-- The registers after the GEMM store and the RMW cut, when the store ran on memory
`m₀`: the GEMM store's loads stay in registers, so these depend on `m₀`. -/
def st0 (keep : Bool) (r j : Nat) (m₀ : RegionName → Nat → MemCell) : BlockState :=
  stateOf ((prodStart keep).prepare (prodArgs r j) { prodRegs j with mem := m₀ })

def rmwCursor (keep : Bool) (r j : Nat) (last : Bool) : Cursor :=
  resumeAt ((prodStart keep).prepare (prodArgs r j) (prodRegs j)) [some (lastVal last)]

def st1 (keep : Bool) (r j : Nat) (m₀ : RegionName → Nat → MemCell) : BlockState :=
  stateOf ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) (st0 keep r j m₀))

def prodCursor (keep : Bool) (r j : Nat) : PPC → Cursor
  | .start => prodStart keep
  | .rmw last => rmwCursor keep r j last
  | .ready => resumeAt ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) (st0 keep r j (default : BlockState).mem)) [none]
  | .stuck => { work := [] }

def prodGuard (keep : Bool) (r j : Nat) : PPC → BlockState → Prop
  | .start, b => b = { prodRegs j with mem := b.mem }
  | .rmw _, b => ∃ m₀, b = { st0 keep r j m₀ with mem := b.mem }
  | .ready, b => ∃ m₀, b = { st1 keep r j m₀ with mem := b.mem }
  | .stuck, _ => False

open Classical in
def prodCont : PPC → List (Option MemCell) → PPC
  | .start, vs =>
    if vs = [some (lastVal Bool.false)] then .rmw Bool.false
    else if vs = [some (lastVal Bool.true)] then .rmw Bool.true else .stuck
  | .rmw _, _ => .ready
  | _, _ => .stuck

def stageAt : Fin 4 → PPC
  | 0 => .start
  | 1 => .rmw Bool.false
  | 2 => .rmw Bool.true
  | 3 => .ready

/-- The view each stage runs on, at memory `m`, after a GEMM store on memory `m₀`. -/
def prodView (keep : Bool) (r j : Nat) (m₀ m : RegionName → Nat → MemCell) : PPC → BlockState
  | .start => { prodRegs j with mem := m }
  | .rmw _ => { st0 keep r j m₀ with mem := m }
  | .ready => { st1 keep r j m₀ with mem := m }
  | .stuck => default

def prodGroup (keep : Bool) (r j : Nat) (s : PPC) : Option (Emission × List Emission) :=
  headsOf (prodAgent r j) ((prodCursor keep r j s).prepare (prodArgs r j) (prodView keep r j (default : BlockState).mem (default : BlockState).mem s))

theorem prodGuard_memFree (keep : Bool) (r j : Nat) (s : PPC) : MemFree (prodGuard keep r j s) := by
  intro b m g
  cases s
  · exact with_mem_of_eq (F := prodRegs j) m g
  · obtain ⟨m₀, g⟩ := g; exact ⟨m₀, with_mem_of_eq m g⟩
  · obtain ⟨m₀, g⟩ := g; exact ⟨m₀, with_mem_of_eq m g⟩
  · exact g


/-- The facts of one producer stage on memory `m`, after a GEMM store on memory `m₀`. -/
@[irreducible] def StageFacts (keep : Bool) (r j : Fin 2) (s : PPC) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  ((prodCursor keep r j s).prepare (prodArgs r j) (prodView keep r j m₀ m s)).isSome = Bool.true ∧
    ((prodCursor keep r j s).enter (prodView keep r j m₀ m s)).isSome = Bool.true ∧
    headsOf (prodAgent r j) ((prodCursor keep r j s).prepare (prodArgs r j) (prodView keep r j m₀ m s)) =
      prodGroup keep r j s

theorem stage_false_0_0_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 0 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 0 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 0 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_0_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 0 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_1_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 1 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 1 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 1 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_0_1_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 0 1 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_0_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 0 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 0 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 0 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_0_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 0 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_1_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 1 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 1 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 1 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_false_1_1_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.false 1 1 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_0_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 0 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 0 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 0 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_0_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 0 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_1_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 1 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 1 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 1 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_0_1_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 0 1 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_0_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 0 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_0_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 0 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_0_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 0 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_0_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 0 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_1_start (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 1 (.start) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_1_rmw0 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 1 (.rmw Bool.false) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_1_rmw1 (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 1 (.rmw Bool.true) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem stage_true_1_1_ready (m₀ m : RegionName → Nat → MemCell) : StageFacts Bool.true 1 1 (.ready) m₀ m :=
  by unfold StageFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

/-- Every producer stage prepares, enters and emits its fixed group on any memory. -/
theorem prod_stage (keep : Bool) (r j : Fin 2) (s : Fin 4) (m₀ m : RegionName → Nat → MemCell) :
    StageFacts keep r j (stageAt s) m₀ m := by
  cases keep <;> fin_cases r <;> fin_cases j <;> fin_cases s
  exacts [stage_false_0_0_start m₀ m, stage_false_0_0_rmw0 m₀ m, stage_false_0_0_rmw1 m₀ m, stage_false_0_0_ready m₀ m, stage_false_0_1_start m₀ m, stage_false_0_1_rmw0 m₀ m, stage_false_0_1_rmw1 m₀ m, stage_false_0_1_ready m₀ m, stage_false_1_0_start m₀ m, stage_false_1_0_rmw0 m₀ m, stage_false_1_0_rmw1 m₀ m, stage_false_1_0_ready m₀ m, stage_false_1_1_start m₀ m, stage_false_1_1_rmw0 m₀ m, stage_false_1_1_rmw1 m₀ m, stage_false_1_1_ready m₀ m, stage_true_0_0_start m₀ m, stage_true_0_0_rmw0 m₀ m, stage_true_0_0_rmw1 m₀ m, stage_true_0_0_ready m₀ m, stage_true_0_1_start m₀ m, stage_true_0_1_rmw0 m₀ m, stage_true_0_1_rmw1 m₀ m, stage_true_0_1_ready m₀ m, stage_true_1_0_start m₀ m, stage_true_1_0_rmw0 m₀ m, stage_true_1_0_rmw1 m₀ m, stage_true_1_0_ready m₀ m, stage_true_1_1_start m₀ m, stage_true_1_1_rmw0 m₀ m, stage_true_1_1_rmw1 m₀ m, stage_true_1_1_ready m₀ m]

/-- The producers' groups: the counter RMW, then (last CTA only) the ready store. -/
theorem prod_groups (keep : Bool) (r j : Fin 2) :
    (prodGroup keep r j .start).map (fun x => (x.1.actor, x.1.event, x.2)) =
      some (prodAgent r j, .access .update ⟨.global r, "counter", 0⟩ (.atomic .gpu .acqRel), []) ∧
    (prodGroup keep r j (.rmw Bool.true)).map (fun x => (x.1.actor, x.1.event, x.2)) =
      some (prodAgent r j, .access .store ⟨.global r, "ready", 0⟩
        (.atomic (if keep then .sys else .gpu) .release), []) ∧
    prodGroup keep r j (.rmw Bool.false) = none ∧ prodGroup keep r j .ready = none ∧
    prodGroup keep r j .stuck = none := by
  cases keep <;> fin_cases r <;> fin_cases j <;> exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, by kernel_rfl, by kernel_rfl⟩

theorem prodArgs_byteRange (r j : Nat) (Q : Set BlockCell) : (prodArgs r j).ByteRangeRespects Q := by
  intro s t _ p off n; rfl

def prodStages (keep : Bool) (r j : Nat) : Stages PPC :=
  localStages (prodArgs r j) (prodCursor keep r j) (prodGuard keep r j) prodCont

theorem prod_view_of_guard {keep : Bool} {r j : Fin 2} {s : PPC} {b : BlockState}
    (g : prodGuard keep r j s b) : ∃ (i : Fin 4) (m₀ : RegionName → Nat → MemCell),
      s = stageAt i ∧ b = prodView keep r j m₀ b.mem s := by
  cases s with
  | start => exact ⟨0, b.mem, rfl, g⟩
  | rmw last => obtain ⟨m₀, g⟩ := g; cases last; exacts [⟨1, m₀, rfl, g⟩, ⟨2, m₀, rfl, g⟩]
  | ready => obtain ⟨m₀, g⟩ := g; exact ⟨3, m₀, rfl, g⟩
  | stuck => exact g.elim

/-- Under its guard, every producer stage prepares, enters and emits `prodGroup`. -/
theorem prod_facts (keep : Bool) (r j : Fin 2) (s : PPC) (b : BlockState) (g : prodGuard keep r j s b) :
    ((prodCursor keep r j s).prepare (prodArgs r j) b).isSome = Bool.true ∧
      ((prodCursor keep r j s).enter b).isSome = Bool.true ∧
      headsOf (prodAgent r j) ((prodCursor keep r j s).prepare (prodArgs r j) b) = prodGroup keep r j s := by
  obtain ⟨i, m₀, rfl, hb⟩ := prod_view_of_guard g
  rw [hb]
  have h := prod_stage keep r j i m₀ b.mem
  unfold StageFacts at h
  exact h

theorem prodStages_good (keep : Bool) (r j : Fin 2) :
    (prodStages keep r j).Good (prodGroup keep r j) :=
  localStages_good (c := ⟨r, [j + 1]⟩) rfl (prodArgs_byteRange r j) (prodGuard_memFree keep r j)
    (fun s b g => (prod_facts keep r j s b g).1) (fun s b g => (prod_facts keep r j s b g).2.1)
    (fun s b g => (prod_facts keep r j s b g).2.2)


/-! ### The compiled continuations -/

theorem lastVal_ne : lastVal Bool.true ≠ lastVal Bool.false := by
  intro h
  cases h

/-- The producer's cursors and registers: the RMW group resumes to `rmwCursor` when it
reads 0 or 1; after the ready store the registers are `st1` and the cursor is the
`.ready` cursor. -/
@[irreducible] def ProdFacts (keep : Bool) (r j : Nat) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  resumeAt ((prodStart keep).prepare (prodArgs r j) { prodRegs j with mem := m }) [some (lastVal Bool.false)] =
      rmwCursor keep r j Bool.false ∧
    resumeAt ((prodStart keep).prepare (prodArgs r j) { prodRegs j with mem := m }) [some (lastVal Bool.true)] =
      rmwCursor keep r j Bool.true ∧
    stateOf ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) { st0 keep r j m₀ with mem := m }) =
      { st1 keep r j m₀ with
        mem := (stateOf ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) { st0 keep r j m₀ with mem := m })).mem } ∧
    ∀ vs, resumeAt ((rmwCursor keep r j Bool.true).prepare (prodArgs r j) { st0 keep r j m₀ with mem := m }) vs =
      prodCursor keep r j .ready

theorem prodFacts_false_0_0 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.false 0 0 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_false_0_1 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.false 0 1 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_false_1_0 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.false 1 0 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_false_1_1 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.false 1 1 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_true_0_0 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.true 0 0 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_true_0_1 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.true 0 1 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_true_1_0 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.true 1 0 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_true_1_1 (m₀ m : RegionName → Nat → MemCell) : ProdFacts Bool.true 1 1 m₀ m := by
  unfold ProdFacts; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun _ => by kernel_rfl⟩

theorem prodFacts_all (keep : Bool) (r j : Fin 2) (m₀ m : RegionName → Nat → MemCell) : ProdFacts keep r j m₀ m := by
  cases keep <;> fin_cases r <;> fin_cases j
  exacts [prodFacts_false_0_0 m₀ m, prodFacts_false_0_1 m₀ m, prodFacts_false_1_0 m₀ m, prodFacts_false_1_1 m₀ m, prodFacts_true_0_0 m₀ m, prodFacts_true_0_1 m₀ m, prodFacts_true_1_0 m₀ m, prodFacts_true_1_1 m₀ m]


/-- The producer's compiled group resumes to the cursor of the stage `prodCont` picks,
for every read result that does not stop it. -/
theorem prod_resume (keep : Bool) (r j : Fin 2) (s : PPC) {σ : DistState}
    (g : prodGuard keep r j s (σ.view (prodAgent r j))) {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → Cursor}
    (hn : (agentProgramLocal (prodArgs r j)).next (prodCursor keep r j s) σ = .emitGroup h t k)
    (vs : List (Option MemCell)) (hs : prodCont s vs ≠ .stuck) :
    k vs = prodCursor keep r j (prodCont s vs) := by
  have hk : ∀ vs, k vs = resumeAt ((prodCursor keep r j s).prepare (prodArgs r j) (σ.view (prodAgent r j))) vs := by
    have : (agentProgramLocal (prodArgs r j)).next (prodCursor keep r j s) σ =
        match ((prodCursor keep r j s).prepare (prodArgs r j) (σ.view (prodAgent r j))).bind (·.next) with
        | none => .finish
        | some (g, rest) => .emitGroup (g.head.emission (prodAgent r j)) (g.tail.map (·.emission (prodAgent r j)))
            (rest.resume g) := rfl
    rw [this] at hn
    unfold resumeAt
    split at hn
    · cases hn
    · rename_i gr rest heq
      simp only [Next.emitGroup.injEq] at hn
      obtain ⟨-, -, rfl⟩ := hn
      intro vs; rw [heq]
  have hsome : (prodGroup keep r j s).isSome := by
    have hn' := next_red (args := prodArgs r j) rfl (prodCursor keep r j s) σ
    rw [hn] at hn'
    have e : (prodArgs (r : Nat) j).agent = prodAgent r j := rfl
    rw [e] at hn'
    rw [← (prod_facts keep r j s _ g).2.2, ← hn']; rfl
  have G := prod_groups keep r j
  rw [hk]
  generalize σ.view (prodAgent r j) = b at g
  cases s with
  | start =>
    change b = _ at g
    rw [g]
    have F := prodFacts_all keep r j b.mem b.mem
    unfold ProdFacts at F
    by_cases h0 : vs = [some (lastVal Bool.false)]
    · subst h0; simpa [prodCont] using F.1
    by_cases h1 : vs = [some (lastVal Bool.true)]
    · subst h1; simpa [prodCont, lastVal_ne] using F.2.1
    exact (hs (by simp [prodCont, h0, h1])).elim
  | rmw last =>
    obtain ⟨m₀, g⟩ := g
    rw [g]
    cases last
    · simp [G.2.2.1] at hsome
    · have F := prodFacts_all keep r j m₀ b.mem
      unfold ProdFacts at F
      exact F.2.2.2 vs
  | ready => exact (hs rfl).elim
  | stuck => exact g.elim

#axiomsClean localStages_good
#axiomsClean prod_stage
#axiomsClean prod_groups
#axiomsClean prod_facts
#axiomsClean prodStages_good
#axiomsClean prod_resume
#print_trust_assumptions prodStages_good
#print_trust_assumptions prod_resume

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
