/-
VeriTile.Staging.Dist.SegmentSpec

Historical design record. The declarations now live in
`VeriTile.Dist.SegmentBridge` (#46 E).

Segment interface, bridge statements and per-agent continuation of the Dist
line, drafted by ticket S3.1 (#43) and revised to the user's decisions of
2026-11-13. Part 1 is signed on 2026-11-23: its five theorems, each with the
definitions under it (`documents/dist/FrozenStatements.tsv`,
`FrozenDefinitions.tsv`). The user approved the choices N2, N3 and N4 below as
taken; the agent recorded the signature on the user's delegation. S3.3 (#45)
replaced the part-1 stub `Segment.ofStmts` with a definition whose footprints
are computed from the statements; that changed recorded fingerprints, which the
coordinator records after the user re-signs them.
The executable continuation data now live in VeriTile.Dist.Exec (#48); the view laws
for sliced segments live in VeriTile.Dist.Slice.
Part 2 is signed on 2026-11-27 (user decision 三 of 2026-11-25, recorded on
#43): the six statements `AgentProgram.Step.deterministic`,
`AgentProgram.ofBody_step_noSync`, `slice_noSync`, `slice_sync`,
`AgentProgram.ofBody_steps` and `exec_noSync_eq_exec`, with the definitions
under them (`AgentProgram.Step`, `AgentProgram.Steps`, `AgentProgram.ofBody`,
`slice`). The same decision ratifies N1, N5, N5' and N6 as already frozen:
`AccessValue`, `Emission`, `Next`, `AgentProgram` and `AgentProgram.NextLocal`
lie under the signed `step_comm` (#47) and are frozen with it;
`AgentProgram.NextLocal` now lives in VeriTile.Dist.Judgment (#50). It takes N7
(both `ofBody` and `ofCuts`) and N9 (`ofBody` a definition) as written, and
makes `slice` a definition. `EventCut` and `AgentProgram.ofCuts` are decided
by N7 but not frozen: no signed statement mentions them. The notes on N1 to
N9 below are the record of the choices as first drafted; where they differ
from the declarations, the 2026-11-24 choices on #47 (part 2 below) and
decision 三 govern.

An agent runs sequential code between synchronization or communication
points. A segment is one such piece of code, seen as a transformer of the
distributed state together with the cells it may read and may write. The
program of an agent is run step by step: from a program state the agent runs
the segment up to its next event, emits that event and continues, or finishes.

The file has two parts, signed separately. No declaration of part 1 mentions a
declaration of part 2 or an `Event`.

- Part 1: `Segment`, `Segment.FootprintSound`, and the bridge for one segment
  made from upstream statements. The agent views, `Segment`,
  `Segment.FootprintSound` and `Segment.frame` now live in
  `VeriTile/Dist/Segment.lean` (S3.2, #44); this file imports them.
- Part 2: `Next`, `AgentProgram`, the step relation `AgentProgram.Step`, the
  flat body as one program (`AgentProgram.ofBody`, `slice`) and the statements
  about them.

The main target proves both parts, including S3.4's upstream execution bridge.
This module re-exports that target for the original clients. `EventControlFlow.md` below is
`documents/dist/EventControlFlow.md`; K1 to K28 are its kernel rows.

Decisions (user decision, 2026-11-13, recorded on #43):

1. A segment is a partial function `DistState → Option DistState`; `none` is
   the failure of the upstream sequential execution. Access violations and
   data races are judged by the execution semantics (S4) from the footprints.
2. A footprint is a set of cells, `Set Addr`.
3. A footprint is a function of the state in which the segment starts;
   `FootprintSound` says that it is stable.
4. `FootprintSound` has three clauses: `frame`, `confined`, `reads_determine`.
5. A segment is owned by an agent: a CTA, or a group or a thread below it. The
   CTA is the special case.
6. Slicing yields, per agent, a continuation that is run to the next event,
   stated as a step relation. The flat list of segments fixed before execution
   is kept as a derived lemma for the programs it covers.
7. A body with `n` events gives `n + 1` segments, some of which may hold no
   statement.
8. `DistState.cell` and `DistState.setBlock` are declared here and belong to
   the multi-rank state of ticket S1.5 (#34).
9. Signing is in two steps: part 1 first, part 2 after it.

Decisions on spin loops and waits (user decisions), recorded where they meet
part 2:

- 2026-11-13: a spin loop with an empty body is one blocking event. It is an
  event of the step relation, not a loop of segments.
- 2026-11-21: the spin loops of the DeepEP port have bodies that are not empty
  and are left to the continuation. A round is steps of one agent: it
  evaluates the condition, which reads memory another agent writes, and then
  runs the body or leaves the loop. `AgentProgram` expresses both ways of
  reading: a load that is an event hands its value to the continuation
  (`Next.emit e k`; `k v` is the body or the exit), and a load inside the
  segment is seen by `next`, which reads the state the segment starts in.
- 2026-11-21: a wait followed by a swap in one step is a `wait` and a `set`
  write that the step relation fires together; there is no new event
  constructor. `Next.emit` carries one event, so the file does not express
  this yet: two `emit`s in a row are two steps. Settled by the 2026-11-24
  choices on #47: `Next.emitGroup` issues the wait and the `set` as one
  group, the CAS group that `SoundLaunch` admits.

New choices. Each was needed to make the file elaborate; the file takes the
option marked "taken". N2, N3 and N4 bear on part 1 and are decided as taken
(user decision, 2026-11-23). The others bear on part 2 and are decided by
decision 三 of 2026-11-25 (above); N8 is superseded by the 2026-11-24 choices
on #47.
The pull request of the revision (#474) gives the evidence.

N1. The program state of an agent.
    (a) Taken: any type `P`, with two functions (`AgentProgram P`): the
        segment that starts at a program state, and what follows it. The flat
        body `List (Stmt ⊕ Event)` is one instance. Cost: no shared syntax, so
        each front end defines its own `P` and proves its own footprints; a
        loop is whatever the front end makes `next` return.
    (b) One syntax tree of the Dist line: upstream statements, an event
        marker, a branch and a loop that may hold events. Cost: fixes a syntax
        before the TileLang line has one; the kernels that need a loop (K25,
        K26, K28) are TileLang, not upstream statements.
    Recommended: (a) now; (b) can later be given as an instance of (a).
N2. The local state of a group or a thread.
    (a) Taken: an upstream `BlockState` again (`DistState.view`): the memory
        the agent can reach and the registers that are its own. Whether a
        group's registers are a store of their own or the CTA's registers
        restricted to the group is left to S1.6 (#35): `confined` speaks only
        of agents that do not contain one another, so it holds under both.
        Cost: S1.6 owes the laws listed at `DistState.subView`.
    (b) A new state type for agents below the CTA. Cost: `stepStmts` does not
        run on it, so there is no bridge for such an agent.
    Recommended: (a), with a separate register store per agent.
N3. A whole rank (`Agent.rank`) owns no segment that changes the state: its
    view is the default state and writing it back does nothing. The other
    option, a stub, adds laws about the host that no ticket owns.
N4. The bridge for an agent below the CTA.
    (a) Taken: the run equation is claimed for every agent
        (`Segment.ofStmts_run_view`); it defines what running upstream
        statements on a projection is. Soundness of the computed footprints is
        claimed for a CTA only (`Segment.ofStmts_footprintSound`).
    (b) Soundness for every agent now. Cost: signs a statement whose proof
        needs laws that S1.6 has not designed.
    (c) No bridge below the CTA. Cost: the flat body of a thread (K3, K4,
        K11) has no segment.
    Recommended: (a); state soundness below the CTA when S1.6 is frozen.
N5. How the value that an event reads reaches the agent. `Event` carries no
    such value and no destination register.
    (a) Taken: the continuation takes it (`Next.emit e k`, `k : Option MemCell
        → P`); `none` for an event that reads nothing. Cost: S4.1 has to say,
        per event, which value it passes.
    (b) The event comes with a transformer that S4 runs with it. Cost: a
        second place that says what an event does to memory.
    (c) A slot of the distributed state. Cost: one more stub for S1.5.
    Recommended: (a).
N6. `AgentProgram.next` reads the state in which the segment starts, not the
    one it ends in: the end state need not record which branch was taken.
    Not stated: that `next` depends only on the read footprint and the local
    state. The commutation theorem of S4 needs it; S4.1 (#47) should add it.
N7. The flat body carries evaluated events (`Stmt ⊕ Event`), so the derived
    lemma covers only bodies whose event arguments are known before execution.
    K6 is not among them (`EventControlFlow.md`, section 1.4). The other
    option, an event computed from the state at each cut, covers K6 at the
    cost of a flat list that is no longer fixed before execution.
N8. An event is performed by the agent whose program emits it. A program of a
    CTA cannot give one of its events to a single thread (the fence of K1,
    thread 0 of K6). The other option is an agent field on `Next.emit`; it
    decides the ordering convention of K3, K4, K23 and K27 and is not taken.
N9. `AgentProgram.ofBody` is a definition, not a stub: it is five lines and the
    reader sees which program a flat body is. `slice` is a definition too
    (user decision, 2026-11-25): `slice_noSync` and `slice_sync` determine it.

The event type is `Event` of `VeriTile/Dist/Event.lean`, signed
on 2026-11-13; it is no longer a parameter.
-/
import VeriTile.Dist.SegmentBridge
import VeriTile.Staging.Dist.LocationSpec
