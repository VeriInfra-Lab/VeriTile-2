-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:94-276
-- Licence: MIT
-- Changes: lower the complete b1 quotations (two CTA barriers, per-thread quiet after the fence) through the signed cursor for every CTA of a W × W grid.
import bench.dist.tutorials.T04.Proofs.HostReturnGrid
import VeriTile.Staging.Dist.TritonDistProgram

/-! Whole lowered launch of repaired K6 (#1373, owner decision on #156 question 2 (c)).

Each CTA `(s, p)` runs the signed `agentProgram` cursor over the complete compiled b1 body
(`GridSignals.repaired`, geometry `e = 1, M = 4, H = 128, BM = 16, BN = 128`): its local
prologue, the dispatch header staging, the copy loop, both CTA barriers, the block puts,
the fence, the elected `SET` and `EQ`. The b1 `quiet` is not in the signed mapping yet
(#1358), so it is spliced at the visited fence as `with_k6_quiet` checks it in the source
text, with its delivered target counted by `IssuerQuiet`. The quiet is a CTA-collective
event, by the `wholeCta` convention the frontend applies to the per-thread `fence()` and
`putmem_nbi_block` calls: `SoundLaunch.groups` admits no 512-member wait group and
`SoundLaunch.nestedPath` no sibling-thread events in one CTA program. After its source
finishes, each CTA emits the B3(b) kernel-exit release of `HostReturnGrid`. The
host-return actors are those of `HostReturnGrid.launch`. -/

namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open GridCompleted (Params)
noncomputable section

/-- The compiled b1 body shared by every CTA of a `W`-rank launch. -/
def body (combine : Bool) (W : Nat) : Body := (GridSignals.repaired combine W).withoutQuiet

/-- Delivered-count target of the b1 quiet: the block NBIs the source issues before it. -/
def quietTarget (combine : Bool) (W : Nat) : Nat := (GridSignals.repaired combine W).putsBeforeQuiet

theorem quietTarget_eq (combine : Bool) (W : Nat) : quietTarget combine W = if combine then 1 else 2 :=
  (GridSignals.b1_source combine W).2

/-- Launch arguments of CTA `q`: the two-rank fixture's byte ranges, symmetric regions and
signal ABI, at `W` ranks. -/
def args {W : Nat} (q : Route W) : LaunchArgs :=
  { Repaired.args (Repaired.sample Bool.false Bool.false Bool.true) with
    agent := Delivered.owner q, numRanks := W }

/-- The b1 call of CTA `q` as a CTA-collective wait on its own delivered count. -/
def quietWait (combine : Bool) {W : Nat} (q : Route W) : Emission :=
  ⟨Delivered.owner q, .wait (.delivered (Delivered.owner q)) .ge (quietTarget combine W) (.shmem .acquire), .noValue⟩

/-- The signed `quiet` row gives this guard for the issuing CTA. -/
theorem quietWait_from_signed_row (combine : Bool) {W : Nat} (q : Route W) (a : Primitive.Args) :
    Primitive.Rows.Shmem.quiet.instantiate
      {a with issuer := Delivered.owner q, deliveredTarget := quietTarget combine W} =
      some (.quiet (Delivered.owner q) (quietWait combine q).event) := rfl

/-- Physical caller `tid` of the b1 quiet in CTA `q`, with the guard `IssuerQuiet.waitFor`
gives the 512 callers of the two-rank fixture. -/
def threadQuiet (combine : Bool) {W : Nat} (q : Route W) (tid : Fin 512) : Emission :=
  ⟨.thread (GridCompleted.Params.ctaOf q) 0 tid.val, (quietWait combine q).event, .noValue⟩

/-- Every physical caller waits on the same counter and threshold as the collective quiet, so
in any machine state one can fire exactly when the other can, with the same result. -/
theorem threadQuiet_fires_iff (combine : Bool) {W : Nat} (q : Route W) (tid : Fin 512)
    {P : Type} (l : Launch P) (s : Machine) (mem : DistState) (os : List Outstanding) (r : Option MemCell) :
    Fire l s (threadQuiet combine q tid) mem os r ↔ Fire l s (quietWait combine q) mem os r := by
  constructor <;> intro h <;> cases h with
  | wait _ _ _ _ _ _ read enabled => exact .wait _ _ _ _ _ _ read enabled

/-- Program states: the source cursor, the spliced quiet before resuming the cursor, the
kernel-exit release, and the host-return program of `HostReturnGrid`. -/
inductive PC where
  | src (c : Frontend.TritonDist.Cursor)
  | quiet (c : Frontend.TritonDist.Cursor)
  | done
  | host (n : Nat)

private def isFence (x : Emission) : Bool :=
  match x.event with
  | .fence (.shmem .release) => Bool.true
  | _ => Bool.false

private def idle (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

/-- Program of CTA `q`: the signed cursor, with the b1 quiet after the visited fence (when
`withQuiet`; `false` is the drop-quiet mutation) and the B3(b) exit release after the source
finishes. -/
def ctaProgram (combine : Bool) {W : Nat} (q : Route W) (withQuiet : Bool := Bool.true) : AgentProgram PC where
  segment
    | .src c => (agentProgram (args q)).segment c
    | _ => idle (Delivered.owner q)
  next
    | .src c, σ =>
      match (agentProgram (args q)).next c σ with
      | .finish => .emitGroup (HostReturnGrid.ctaExit q) [] (fun _ => .done)
      | .emitGroup h t k =>
        if withQuiet && isFence h && t.isEmpty then .emitGroup h t (fun vs => .quiet (k vs))
        else .emitGroup h t (fun vs => .src (k vs))
    | .quiet c, _ => .emitGroup (quietWait combine q) [] (fun _ => .src c)
    | _, _ => .finish

/-- Program of the host-return actor on rank `d`, as in `HostReturnGrid.launch`. -/
def hostProgram (p : Params) (d : Fin p.W) : AgentProgram PC where
  segment
    | .host n => if n = 1 then HostReturnGrid.hostReadSegment p d else idle (HostReturnGrid.hostActor d)
    | _ => idle (HostReturnGrid.hostActor d)
  next
    | .host n, _ =>
      match (HostReturnGrid.hostCode p.W d)[n]? with
      | some e => .emitGroup e [] (fun _ => .host (n + 1))
      | none => .finish
    | _, _ => .finish

/-- The whole lowered launch: all `W × W` CTAs and all `W` host-return actors. Only
`combine`, `withQuiet` (whether the b1 quiet is spliced), `W` and the host-return footprints
are taken from `p`; bank, round count, ranks
and expert counts are inputs in the initial state, as in the source. -/
def launch (p : Params) (reach : ShmemReach) (w : CellWrites) : Launch PC where
  program a :=
    match Params.agentRoute p.W a with
    | some q => ctaProgram p.combine q p.withQuiet
    | none =>
      match HostReturnGrid.hostRank p.W a with
      | some d => hostProgram p d
      | none => ⟨fun _ => idle a, fun _ _ => .finish⟩
  start a :=
    match Params.agentRoute p.W a with
    | some _ => some (.src (body p.combine p.W).start)
    | none => if (HostReturnGrid.hostRank p.W a).isSome then some (.host 0) else none
  symm := Params.symmRegion
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster
    | .phase c 0 => some [.cta c]
    | _ => none
  cells := w

theorem program_owner (p : Params) (reach : ShmemReach) (w : CellWrites) (q : Route p.W) :
    (launch p reach w).program (Delivered.owner q) = ctaProgram p.combine q p.withQuiet := by
  simp [launch, GridCompleted.Params.agentRoute_owner]

theorem program_host (p : Params) (reach : ShmemReach) (w : CellWrites) (d : Fin p.W) :
    (launch p reach w).program (HostReturnGrid.hostActor d) = hostProgram p d := by
  simp [launch, HostReturnGrid.agentRoute_hostActor, HostReturnGrid.hostRank_hostActor]

#axiomsClean quietTarget_eq
#axiomsClean quietWait_from_signed_row
#axiomsClean threadQuiet_fires_iff
#axiomsClean program_owner
#axiomsClean program_host
end
end VeriTile.Bench.T04.WholeLaunch
