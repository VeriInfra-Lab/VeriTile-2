-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619
-- Licence: MIT
-- Changes: cut the compiled a2a consumer CTA and its K11 lanes into guarded stage programs over `agentProgramLocal`
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerCuts
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Step 2 of the source-level D4 consumer obligations (#187), part 1 (launch
programs): the compiled consumer CTA and its K11 lanes as agent programs of a
launch.

- `Stages`: a guarded stage program over a compiled cursor program. At stage
  `s` it runs `base` at the cursor `cursorOf s` when `guard s` holds on the
  agent's view, and finishes otherwise; the group it emits continues at stage
  `cont s`. The segment and the emitted group are those of `base` (here
  `agentProgramLocal`), so nothing of the compiled program is restated.
- `Stages.Exact`: under its guard every stage runs a fixed statement list and
  emits a fixed group, and the guard does not read memory. From it,
  `Stages.Exact.nextLocal` and `Stages.Exact.footprintSound` give the
  `NextLocal` and `FootprintSound` fields of `SoundLaunch` for any CTA, group
  or thread agent, and `Stages.Exact.next_emit` names every emitted group.
- `ctaStages_exact`: the consumer CTA of rank `r` (six stages, from the cuts of
  `A2AConsumerCuts.cta_cuts`), with `cta_resume`: each stage's continuation is
  the cursor the compiled group resumes to.

Scope: programs only. The lanes' stages are below as well (`laneStages_exact`);
the producers are in `A2AConsumerProducer`, and the launch and its `SoundLaunch`
in `A2AConsumerSound`. -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts
noncomputable section
set_option maxRecDepth 30000

/-! ### Guarded stage programs -/

/-- A guard on a view that does not read its memory. -/
def MemFree (G : BlockState → Prop) : Prop := ∀ b m, G b → G { b with mem := m }

theorem sameLocal_symm {a : Agent} {σ τ : DistState} (h : DistState.SameLocal a σ τ) :
    DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at h ⊢
  generalize σ.view a = x at h ⊢
  generalize τ.view a = y at h ⊢
  cases x; cases y
  injection h with _ h2 h3 h4 h5
  subst h2 h3 h4 h5
  rfl

theorem MemFree.sameLocal {G : BlockState → Prop} (hG : MemFree G) {a : Agent} {σ τ : DistState}
    (h : DistState.SameLocal a σ τ) (g : G (σ.view a)) : G (τ.view a) := by
  have := hG _ (τ.view a).mem g
  rwa [show { σ.view a with mem := (τ.view a).mem } = τ.view a from h] at this

/-- An agent program cut at stages `S`: at stage `s` it runs the compiled program
`base` at the cursor `cursorOf s` when `guard s` holds on its view, and finishes
otherwise; the group it emits continues at stage `cont s`. -/
structure Stages (S : Type) where
  agent : Agent
  base : AgentProgram Cursor
  cursorOf : S → Cursor
  guard : S → BlockState → Prop
  cont : S → List (Option MemCell) → S

section stages
variable {S : Type}

def mapNext (k : List (Option MemCell) → S) : Next Cursor → Next S
  | .finish => .finish
  | .emitGroup h t _ => .emitGroup h t k

def fixedNext (k : List (Option MemCell) → S) : Option (Emission × List Emission) → Next S
  | none => .finish
  | some (h, t) => .emitGroup h t k

/-- The emissions of a step, without its continuation. -/
def nextHeads {P : Type} : Next P → Option (Emission × List Emission)
  | .finish => none
  | .emitGroup h t _ => some (h, t)

theorem mapNext_eq (k : List (Option MemCell) → S) (x : Next Cursor) :
    mapNext k x = fixedNext k (nextHeads x) := by
  cases x <;> rfl

open Classical in
def Stages.program (P : Stages S) : AgentProgram S where
  segment s :=
    { agent := P.agent
      run := fun σ => if P.guard s (σ.view P.agent) then (P.base.segment (P.cursorOf s)).run σ else none
      reads := fun σ => if P.guard s (σ.view P.agent) then (P.base.segment (P.cursorOf s)).reads σ else ∅
      writes := fun σ => if P.guard s (σ.view P.agent) then (P.base.segment (P.cursorOf s)).writes σ else ∅ }
  next s σ := if P.guard s (σ.view P.agent) then mapNext (P.cont s) (P.base.next (P.cursorOf s) σ) else .finish

/-- Under its guard every stage runs the fixed statements `code s` and emits the
fixed group `grp s`; the guards do not read memory. -/
structure Stages.Exact (P : Stages S) (code : S → List Stmt)
    (grp : S → Option (Emission × List Emission)) : Prop where
  memFree : ∀ s, MemFree (P.guard s)
  cut : ∀ s σ, P.guard s (σ.view P.agent) →
    (P.base.segment (P.cursorOf s)).run σ = (Segment.ofStmts P.agent (code s)).run σ ∧
    (P.base.segment (P.cursorOf s)).reads σ = (Segment.ofStmts P.agent (code s)).reads σ ∧
    (P.base.segment (P.cursorOf s)).writes σ = (Segment.ofStmts P.agent (code s)).writes σ ∧
    nextHeads (P.base.next (P.cursorOf s) σ) = grp s

variable {P : Stages S} {code : S → List Stmt} {grp : S → Option (Emission × List Emission)}

theorem Stages.Exact.of_guard (hE : P.Exact code grp) {s : S} {σ : DistState}
    (g : P.guard s (σ.view P.agent)) :
    (P.program.segment s).run σ = (Segment.ofStmts P.agent (code s)).run σ ∧
    (P.program.segment s).reads σ = (Segment.ofStmts P.agent (code s)).reads σ ∧
    (P.program.segment s).writes σ = (Segment.ofStmts P.agent (code s)).writes σ ∧
    P.program.next s σ = fixedNext (P.cont s) (grp s) := by
  obtain ⟨h1, h2, h3, h4⟩ := hE.cut s σ g
  simp only [Stages.program, if_pos g]
  exact ⟨h1, h2, h3, by rw [mapNext_eq, h4]⟩

theorem Stages.Exact.not_guard {s : S} {σ : DistState} (g : ¬ P.guard s (σ.view P.agent)) :
    (P.program.segment s).run σ = none ∧ (P.program.segment s).reads σ = ∅ ∧
    (P.program.segment s).writes σ = ∅ ∧ P.program.next s σ = .finish := by
  simp [Stages.program, g]

theorem Stages.Exact.nextLocal (hE : P.Exact code grp) : P.program.NextLocal := by
  intro s σ τ _ hloc
  change DistState.SameLocal P.agent σ τ at hloc
  by_cases g : P.guard s (σ.view P.agent)
  · rw [(hE.of_guard g).2.2.2, (hE.of_guard ((hE.memFree s).sameLocal hloc g)).2.2.2]
  · have g' : ¬ P.guard s (τ.view P.agent) :=
      fun g' => g ((hE.memFree s).sameLocal (sameLocal_symm hloc) g')
    rw [(Stages.Exact.not_guard g).2.2.2, (Stages.Exact.not_guard g').2.2.2]

theorem Stages.Exact.footprintSound (hE : P.Exact code grp) {c : Cta} (ha : P.agent.cta? = some c)
    (s : S) : (P.program.segment s).FootprintSound := by
  have hseg : (Segment.ofStmts P.agent (code s)).FootprintSound :=
    Segment.ofStmts_footprintSound_of_cta ha _
  constructor
  · intro σ σ' hrun q hq
    by_cases g : P.guard s (σ.view P.agent)
    · rw [(hE.of_guard g).1] at hrun
      rw [(hE.of_guard g).2.2.1] at hq
      exact hseg.frame σ σ' hrun q hq
    · rw [(Stages.Exact.not_guard g).1] at hrun; cases hrun
  · intro σ σ' hrun
    by_cases g : P.guard s (σ.view P.agent)
    · rw [(hE.of_guard g).1] at hrun
      exact hseg.confined σ σ' hrun
    · rw [(Stages.Exact.not_guard g).1] at hrun; cases hrun
  · intro σ₁ σ₂ hag hloc
    change DistState.SameLocal P.agent σ₁ σ₂ at hloc
    by_cases g : P.guard s (σ₁.view P.agent)
    · have g2 := (hE.memFree s).sameLocal hloc g
      have h1e := hE.of_guard g
      have h2e := hE.of_guard g2
      rw [h1e.2.1] at hag
      obtain ⟨hr, hw, hdet⟩ := hseg.reads_determine σ₁ σ₂ hag hloc
      refine ⟨by rw [h1e.2.1, h2e.2.1]; exact hr, by rw [h1e.2.2.1, h2e.2.2.1]; exact hw, ?_⟩
      intro σ₁' hrun₁
      rw [h1e.1] at hrun₁
      obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
      exact ⟨σ₂', by rw [h2e.1]; exact hrun₂, by rw [h1e.2.2.1]; exact hagW, hlocW⟩
    · have g2 : ¬ P.guard s (σ₂.view P.agent) :=
        fun g2 => g ((hE.memFree s).sameLocal (sameLocal_symm hloc) g2)
      have n1 := Stages.Exact.not_guard g
      have n2 := Stages.Exact.not_guard g2
      refine ⟨by rw [n1.2.1, n2.2.1], by rw [n1.2.2.1, n2.2.2.1], ?_⟩
      intro σ₁' hrun₁; rw [n1.1] at hrun₁; cases hrun₁

/-- Every group a stage program emits is its stage's fixed group, continued at `cont`. -/
theorem Stages.Exact.next_emit (hE : P.Exact code grp) {s : S} {σ : DistState} {h : Emission}
    {t : List Emission} {k : List (Option MemCell) → S} (hn : P.program.next s σ = .emitGroup h t k) :
    grp s = some (h, t) ∧ k = P.cont s := by
  by_cases g : P.guard s (σ.view P.agent)
  · rw [(hE.of_guard g).2.2.2] at hn
    cases hg : grp s with
    | none => rw [hg] at hn; cases hn
    | some ht =>
      obtain ⟨h', t'⟩ := ht
      rw [hg] at hn
      simp only [fixedNext, Next.emitGroup.injEq] at hn
      obtain ⟨rfl, rfl, rfl⟩ := hn
      exact ⟨rfl, rfl⟩
  · rw [(Stages.Exact.not_guard g).2.2.2] at hn; cases hn

/-- The stages `S` inside a larger stage type `T`: `proj` recovers a stage of `S`;
any other stage finishes. -/
def Stages.embed {T : Type} (P : Stages S) (e : S → T) (proj : T → Option S) : Stages T where
  agent := P.agent
  base := P.base
  cursorOf t := match proj t with
    | some s => P.cursorOf s
    | none => { work := [] }
  guard t b := ∃ s, proj t = some s ∧ P.guard s b
  cont t vs := match proj t with
    | some s => e (P.cont s vs)
    | none => t

theorem Stages.Exact.embed (hE : P.Exact code grp) {T : Type} (e : S → T) (proj : T → Option S) :
    (P.embed e proj).Exact (fun t => match proj t with | some s => code s | none => [])
      (fun t => (proj t).bind grp) where
  memFree t b m := fun ⟨s, hs, g⟩ => ⟨s, hs, hE.memFree s b m g⟩
  cut t σ := fun ⟨s, hs, g⟩ => by
    have := hE.cut s σ g
    simp only [Stages.embed, hs, Option.bind]
    exact this

/-- `agentProgramLocal` at a cursor without a returned register, through one prepared
cut. `hred` is the definitional unfolding, proved by `rfl` on each concrete cursor. -/
theorem local_cut {args : LaunchArgs} {a : Agent} {pc : Cursor} {σ : DistState} {cut : CutResult}
    {c : List Stmt} {g : Option (Emission × List Emission)}
    (hred : ((agentProgramLocal args).segment pc).run σ =
        (pc.prepare args (σ.view a)).bind (fun x => (Segment.ofStmts a x.evaluated.code).run σ) ∧
      ((agentProgramLocal args).segment pc).reads σ =
        (match pc.prepare args (σ.view a), some σ with
         | some x, some st => (Segment.ofStmts a x.evaluated.code).reads st
         | _, _ => ∅) ∧
      ((agentProgramLocal args).segment pc).writes σ =
        (match pc.prepare args (σ.view a), some σ with
         | some x, some st => (Segment.ofStmts a x.evaluated.code).writes st
         | _, _ => ∅) ∧
      (agentProgramLocal args).next pc σ =
        match (pc.prepare args (σ.view a)).bind (·.next) with
        | none => .finish
        | some (g, rest) => .emitGroup (g.head.emission a) (g.tail.map (·.emission a)) (rest.resume g))
    (hp : pc.prepare args (σ.view a) = some cut) (hc : cut.evaluated.code = c)
    (hg : cut.next.map (fun gk => (gk.1.head.emission a, gk.1.tail.map (·.emission a))) = g) :
    ((agentProgramLocal args).segment pc).run σ = (Segment.ofStmts a c).run σ ∧
    ((agentProgramLocal args).segment pc).reads σ = (Segment.ofStmts a c).reads σ ∧
    ((agentProgramLocal args).segment pc).writes σ = (Segment.ofStmts a c).writes σ ∧
    nextHeads ((agentProgramLocal args).next pc σ) = g := by
  obtain ⟨h1, h2, h3, h4⟩ := hred
  rw [h1, h2, h3, h4, hp]
  subst hc hg
  refine ⟨rfl, rfl, rfl, ?_⟩
  rcases hn : cut.next with _ | ⟨g, rest⟩ <;> simp [hn, nextHeads]

/-- The definitional unfolding `local_cut` needs, for any cursor without a returned
register and any CTA, group or thread agent. -/
theorem local_red {args : LaunchArgs} {pc : Cursor} (hret : pc.returned = none)
    (hcta : args.agent.cta?.isSome = Bool.true) (σ : DistState) :
    ((agentProgramLocal args).segment pc).run σ =
        (pc.prepare args (σ.view args.agent)).bind (fun x => (Segment.ofStmts args.agent x.evaluated.code).run σ) ∧
      ((agentProgramLocal args).segment pc).reads σ =
        (match pc.prepare args (σ.view args.agent), some σ with
         | some x, some st => (Segment.ofStmts args.agent x.evaluated.code).reads st
         | _, _ => ∅) ∧
      ((agentProgramLocal args).segment pc).writes σ =
        (match pc.prepare args (σ.view args.agent), some σ with
         | some x, some st => (Segment.ofStmts args.agent x.evaluated.code).writes st
         | _, _ => ∅) ∧
      (agentProgramLocal args).next pc σ =
        match (pc.prepare args (σ.view args.agent)).bind (·.next) with
        | none => .finish
        | some (g, rest) =>
          .emitGroup (g.head.emission args.agent) (g.tail.map (·.emission args.agent)) (rest.resume g) := by
  rcases pc with ⟨w, _, _, _, _, _, _, ret⟩
  obtain rfl : ret = none := hret
  rcases args with ⟨agent⟩
  cases agent with
  | rank _ => cases hcta
  | cta _ => exact ⟨rfl, rfl, rfl, rfl⟩
  | group _ _ => exact ⟨rfl, rfl, rfl, rfl⟩
  | thread _ _ _ => exact ⟨rfl, rfl, rfl, rfl⟩

end stages

/-! ### The consumer CTA -/

/-- The six stages of the consumer CTA: before the chunk-ready wait, after it,
after the grid-barrier arrival, after the grid-barrier wait, after the handoff
entry, and after the handoff exit. -/
inductive CPC
  | start | afterReady | afterArrive | afterGridWait | afterEntry | done
  deriving DecidableEq

def ctaAgent (r : Nat) : Agent := .cta ⟨r, [0]⟩

def cpcCursor (r : Nat) : CPC → Cursor
  | .start => consumer.start
  | .afterReady => kA
  | .afterArrive => kB r
  | .afterGridWait => kC
  | .afterEntry => kD
  | .done => kE

def cpcCont : CPC → List (Option MemCell) → CPC
  | .start, _ => .afterReady
  | .afterReady, _ => .afterArrive
  | .afterArrive, _ => .afterGridWait
  | .afterGridWait, _ => .afterEntry
  | .afterEntry, _ => .done
  | .done, _ => .done

/-- The view each stage starts from, up to its memory: the launch registers
before cut A, cut A's registers before cut B, and cut B's registers before cut
D; cuts C, E and F run on any view. -/
def cpcGuard (r : Nat) : CPC → BlockState → Prop
  | .start, b => b = ctaInit r b.mem
  | .afterReady, b => ∃ m₀, b = mixA r m₀ b.mem
  | .afterGridWait, b => ∃ m₀ m₁, b = { gArr r (mixA r m₀ m₁) with mem := b.mem }
  | _, _ => True

def cpcCode (r : Nat) : CPC → List Stmt
  | .start => codeA
  | .afterReady => codeB r
  | .afterGridWait => nodeCode ctaNodes 4
  | _ => []

/-- A group of one event issued by `a`. -/
def oneEvent (a : Agent) (e : Event) : Option (Emission × List Emission) := some (⟨a, e, .noValue⟩, [])

def cpcGroup (r : Nat) : CPC → Option (Emission × List Emission)
  | .start => oneEvent (ctaAgent r) (readyWait r)
  | .afterReady => oneEvent (ctaAgent r) (.bump ⟨.rendezvous (2 * r), .add, 1, .atomic .gpu .release⟩)
  | .afterArrive => oneEvent (ctaAgent r) (.wait (.rendezvous (2 * r)) .ge 1 (.atomic .gpu .acquire))
  | .afterGridWait => oneEvent (ctaAgent r) (ctaEntry perCta ⟨r, [0]⟩)
  | .afterEntry => oneEvent (ctaAgent r) (ctaExit perCta ⟨r, [0]⟩ 1 2)
  | .done => none

/-- The consumer CTA of rank `r` over the compiled `agentProgramLocal (runArgs r)`. -/
def ctaStages (r : Nat) : Stages CPC where
  agent := ctaAgent r
  base := agentProgramLocal (runArgs r)
  cursorOf := cpcCursor r
  guard := cpcGuard r
  cont := cpcCont

/-- A view that is `F` up to its memory stays so when its memory is replaced
(stated for an opaque `F`, so that no register computation is unfolded). -/
theorem with_mem_of_eq {F b : BlockState} (m : RegionName → Nat → MemCell) (g : b = { F with mem := b.mem }) :
    { b with mem := m } = { F with mem := m } := by
  rw [g]

theorem cpcGuard_memFree (r : Nat) (s : CPC) : MemFree (cpcGuard r s) := by
  intro b m g
  cases s
  · exact with_mem_of_eq (F := consumerRegs r) m g
  · obtain ⟨m₀, g⟩ := g
    exact ⟨m₀, with_mem_of_eq (F := sA r m₀) m g⟩
  · trivial
  · obtain ⟨m₀, m₁, g⟩ := g
    exact ⟨m₀, m₁, with_mem_of_eq m g⟩
  · trivial
  · trivial

theorem cta_returned (r : Nat) (s : CPC) : (cpcCursor r s).returned = none := by
  cases s <;> rfl

/-- Each stage's cut under its guard (from `A2AConsumerCuts.cta_cuts`): its statements,
its group, and the cursor the group resumes to for any read result. -/
theorem cta_prepare (r : Fin 2) (s : CPC) (b : BlockState) (g : cpcGuard r s b) :
    ∃ cut, (cpcCursor r s).prepare (runArgs r) b = some cut ∧ cut.evaluated.code = cpcCode r s ∧
      cut.next.map (fun gk => (gk.1.head.emission (ctaAgent r), gk.1.tail.map (·.emission (ctaAgent r)))) =
        cpcGroup r s ∧
      ∀ gr rest, cut.next = some (gr, rest) → ∀ vs, rest.resume gr vs = cpcCursor r (cpcCont s vs) := by
  cases s
  · change b = ctaInit r b.mem at g
    rw [g]
    exact ⟨_, cutA r b.mem, rfl, rfl, by intro gr rest h vs; cases h; rfl⟩
  · obtain ⟨m₀, g⟩ := g
    rw [g]
    have h1 := cutB_mixed r m₀ b.mem
    obtain ⟨cut, hp, hc⟩ := Option.map_eq_some_iff.mp (cutB_code r m₀ b.mem)
    rw [hp] at h1
    simp only [Option.map, Option.some.injEq, Prod.mk.injEq] at h1
    refine ⟨cut, hp, hc, by rw [h1.2]; rfl, ?_⟩
    intro gr rest h vs; rw [h1.2] at h; cases h; rfl
  · exact ⟨_, cutC r b, rfl, rfl, by intro gr rest h vs; cases h; rfl⟩
  · obtain ⟨m₀, m₁, g⟩ := g
    rw [g]
    have h1 := (cta_cuts r m₀ m₁ b.mem).2.2.2.1
    obtain ⟨cut, hp, hc⟩ := Option.map_eq_some_iff.mp (cutD_code r _ _ (q20 r m₀ m₁ b.mem))
    rw [hp] at h1
    simp only [Option.map, Option.some.injEq, Prod.mk.injEq] at h1
    refine ⟨cut, hp, hc, by rw [h1.2]; rfl, ?_⟩
    intro gr rest h vs; rw [h1.2] at h; cases h; rfl
  · exact ⟨_, cutE r b, rfl, rfl, by intro gr rest h vs; cases h; rfl⟩
  · exact ⟨_, cutF r b, rfl, rfl, by intro gr rest h vs; cases h⟩

theorem ctaStages_exact (r : Fin 2) : (ctaStages r).Exact (cpcCode r) (cpcGroup r) where
  memFree := cpcGuard_memFree r
  cut s σ g := by
    obtain ⟨cut, hp, hc, hg, _⟩ := cta_prepare r s (σ.view (runArgs r).agent) g
    exact local_cut (local_red (cta_returned r s) rfl σ) hp hc hg

/-- Under its guard, the continuation of each stage is the cursor the compiled
group resumes to, for every read result. -/
theorem cta_resume (r : Fin 2) (s : CPC) (σ : DistState) (g : cpcGuard r s (σ.view (ctaAgent r)))
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → Cursor}
    (hn : (agentProgramLocal (runArgs r)).next (cpcCursor r s) σ = .emitGroup h t k) :
    ∀ vs, k vs = cpcCursor r (cpcCont s vs) := by
  obtain ⟨cut, hp, _, _, hres⟩ := cta_prepare r s (σ.view (runArgs r).agent) g
  rw [(local_red (args := runArgs r) (cta_returned r s) rfl σ).2.2.2, hp] at hn
  rcases hnx : cut.next with _ | ⟨gr, rest⟩
  · simp [hnx] at hn
  · simp only [hnx, Option.bind_some, Next.emitGroup.injEq] at hn
    obtain ⟨-, -, rfl⟩ := hn
    exact hres gr rest hnx

theorem ctaStages_nextLocal (r : Fin 2) : (ctaStages r).program.NextLocal :=
  (ctaStages_exact r).nextLocal

theorem ctaStages_footprintSound (r : Fin 2) (s : CPC) : ((ctaStages r).program.segment s).FootprintSound :=
  (ctaStages_exact r).footprintSound (c := ⟨r, [0]⟩) rfl s


/-! ### The K11 lanes -/

def laneAgent (r t : Nat) : Agent := .thread ⟨r, [0]⟩ 0 t

/-- One step of a lane: prepare its cut and resume the group without a read result. -/
def laneStep (args : LaunchArgs) (x : Cursor × BlockState) : Option (Cursor × BlockState) := do
  let cut ← x.1.prepare args x.2
  let (g, k) ← cut.next
  pure (k.resume g [none], cut.evaluated.state)

/-- The cursor and the view of lane `t` of rank `r` before its group `i`, from the launch registers. -/
def laneAt (r t : Nat) : Nat → Option (Cursor × BlockState)
  | 0 => some (consumer.start, consumerRegs r)
  | i + 1 => (laneAt r t i).bind (laneStep (laneArgs r t))

def laneCursor (r t i : Nat) : Cursor := ((laneAt r t i).map (·.1)).getD consumer.start
def laneState (r t i : Nat) : BlockState := ((laneAt r t i).map (·.2)).getD default
def laneCode (r t i : Nat) : List Stmt :=
  (((laneCursor r t i).prepare (laneArgs r t) (laneState r t i)).map (·.evaluated.code)).getD []

/-- Group `i` of `A2AConsumerRun.k11Groups`, issued by the lane. -/
def laneGroup (r t i : Nat) : Option (Emission × List Emission) :=
  ((k11Groups r t)[i]?).map fun et =>
    (⟨laneAgent r t, et.1, .noValue⟩, et.2.map fun e => ⟨laneAgent r t, e, .noValue⟩)

/-- Before group `i` (at most six groups and the finish), the lane has the
registers of `laneState`, with any memory. -/
def laneGuard (r t i : Nat) (b : BlockState) : Prop := i ≤ 6 ∧ b = { laneState r t i with mem := b.mem }

/-- Lane `t` of rank `r` over the compiled `agentProgramLocal (laneArgs r t)`. -/
def laneStages (r t : Nat) : Stages Nat where
  agent := laneAgent r t
  base := agentProgramLocal (laneArgs r t)
  cursorOf := laneCursor r t
  guard := laneGuard r t
  cont i _ := i + 1

theorem cut_of_view {o : Option CutResult} {a : Agent} {c : List Stmt} {G : Option (Emission × List Emission)}
    {nx : Cursor}
    (h : o.map (fun x => (x.evaluated.code, x.next.map fun gk =>
        (gk.1.head.emission a, gk.1.tail.map (·.emission a), gk.1.readLane, gk.2))) =
      some (c, G.map fun ht => (ht.1, ht.2, none, nx))) :
    ∃ cut, o = some cut ∧ cut.evaluated.code = c ∧
      cut.next.map (fun gk => (gk.1.head.emission a, gk.1.tail.map (·.emission a))) = G ∧
      ∀ gr rest, cut.next = some (gr, rest) → ∀ vs, rest.resume gr vs = nx := by
  obtain ⟨cut, rfl, hc⟩ := Option.map_eq_some_iff.mp h
  simp only [Prod.mk.injEq] at hc
  obtain ⟨hc1, hc2⟩ := hc
  refine ⟨cut, rfl, hc1, ?_, ?_⟩
  · rcases hn : cut.next with _ | ⟨gr, rest⟩ <;> rcases G with _ | ⟨h, tl⟩ <;> simp_all
  · intro gr rest hn vs
    rw [hn] at hc2
    rcases G with _ | ⟨h, tl⟩ <;> simp at hc2
    obtain ⟨-, -, hr, rfl⟩ := hc2
    simp [Cursor.resume, hr]

set_option maxHeartbeats 40000000 in
/-- Each cut of a lane reads no memory: from its registers with any memory it runs
the statements of the launch registers' trace, emits group `i` of `k11_lane_trace`,
and resumes to the next cursor for any read result. -/
theorem lane_cut (r t : Fin 2) (i : Fin 7) (m : RegionName → Nat → MemCell) :
    ((laneCursor r t i).prepare (laneArgs r t) { laneState r t i with mem := m }).map
        (fun c => (c.evaluated.code, c.next.map fun gk =>
          (gk.1.head.emission (laneAgent r t), gk.1.tail.map (·.emission (laneAgent r t)), gk.1.readLane, gk.2))) =
      some (laneCode r t i, (laneGroup r t i).map fun ht => (ht.1, ht.2, none, laneCursor r t (i + 1))) ∧
    (laneCursor r t i).returned = none := by
  fin_cases r <;> fin_cases t <;> fin_cases i <;> exact ⟨by rfl', by rfl'⟩

theorem lane_prepare (r t : Fin 2) (i : Nat) (b : BlockState) (g : laneGuard r t i b) :
    ∃ cut, (laneCursor r t i).prepare (laneArgs r t) b = some cut ∧ cut.evaluated.code = laneCode r t i ∧
      cut.next.map (fun gk => (gk.1.head.emission (laneAgent r t), gk.1.tail.map (·.emission (laneAgent r t)))) =
        laneGroup r t i ∧
      ∀ gr rest, cut.next = some (gr, rest) → ∀ vs, rest.resume gr vs = laneCursor r t (i + 1) := by
  obtain ⟨hi, g⟩ := g
  have h := (lane_cut r t ⟨i, by omega⟩ b.mem).1
  rw [← g] at h
  exact cut_of_view h

theorem laneGuard_memFree (r t i : Nat) : MemFree (laneGuard r t i) := by
  intro b m g
  exact ⟨g.1, with_mem_of_eq m g.2⟩

theorem laneStages_exact (r t : Fin 2) : (laneStages r t).Exact (laneCode r t) (laneGroup r t) where
  memFree := laneGuard_memFree r t
  cut i σ g := by
    obtain ⟨cut, hp, hc, hg, _⟩ := lane_prepare r t i (σ.view (laneArgs r t).agent) g
    exact local_cut (local_red (lane_cut r t ⟨i, by have := g.1; omega⟩ (default : BlockState).mem).2 rfl σ) hp hc hg

theorem laneStages_nextLocal (r t : Fin 2) : (laneStages r t).program.NextLocal :=
  (laneStages_exact r t).nextLocal

theorem laneStages_footprintSound (r t : Fin 2) (i : Nat) :
    ((laneStages r t).program.segment i).FootprintSound :=
  (laneStages_exact r t).footprintSound (c := ⟨r, [0]⟩) rfl i

/-- Non-vacuous instance: lane 1 of rank 0 first waits on its CTA's handoff entry word. -/
example : laneGroup 0 1 0 = some (⟨laneAgent 0 1, threadEntry perCta ⟨0, [0]⟩ 1, .noValue⟩, []) := rfl

#axiomsClean ctaStages_exact
#axiomsClean ctaStages_nextLocal
#axiomsClean ctaStages_footprintSound
#axiomsClean cta_resume
#axiomsClean laneStages_exact
#axiomsClean laneStages_nextLocal
#axiomsClean laneStages_footprintSound
#print_trust_assumptions ctaStages_footprintSound
#print_trust_assumptions laneStages_footprintSound

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
