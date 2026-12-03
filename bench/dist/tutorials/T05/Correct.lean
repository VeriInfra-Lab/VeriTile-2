import bench.dist.tutorials.T05.Proofs.AlignedFootprint
import bench.dist.tutorials.T05.Proofs.Lanes
import tests.lean.dist.Tutorial05NoStreamWait

namespace VeriTile.Bench.T05.BF16
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole

/-- Real physical cells in the signed scheduler represent the finite values of
BF16 words. Each destination's host placement and source iteration order are
shared with the S7 reduction. -/
def WordOutput {n rows cols : Nat} (word : Fin n → Fin (n*rows) × Fin cols → Word) (s : DistState) : Prop :=
  ∀ (r : Fin n) (u : Coordinate rows cols),
    (((addWords ((senders r).map (fun src => word src (finProdFinEquiv (r,u.1),u.2)))).toRat?).map
      (fun (v : Rat) => finiteCell (v : ℝ))) = some (s.cell (outputSlot r u.1 u.2))

/-- The hand-transcribed scheduler computes real outputs. On every complete
run, each output equals the decoded source-order BF16 fold when its inputs
decode and every prefix sum is representable. At least one run completes.
Each rank needs an active lane. `OrdinaryInvocation` selects the scheduler
under three named assumptions. Refining each full descriptor execution to
the scheduler's single tile step remains open. -/
theorem ordered_launch {n lanes rows cols : Nat} {program : Launch Nat} {s : DistState} {w : CellWrites}
    (word : Fin n → Fin (n*rows) × Fin cols → Word) (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (invocation : OrdinaryInvocation n lanes rows cols w program)
    (initial : Initial (fun src coord => (value src coord : ℝ)) s) (fits : n ≤ lanes)
    (finite : ∀ src coord, (word src coord).toRat? = some (value src coord))
    (exactSums : ∀ (r : Fin n) (u : Coordinate rows cols),
      ExactOrder ((senders r).map (fun src => value src (finProdFinEquiv (r,u.1),u.2)))) :
    ImplementsAll program s (fun final => WordOutput word final.mem) ∧ Completes program s := by
  obtain ⟨all,complete⟩ := t05 invocation initial fits
  refine ⟨⟨all.1,?_⟩,complete⟩
  intro cs f run done r u
  have result := all.2 cs f run done r u
  have same := reduceScatter_exact word value r u.1 u.2 (fun src => finite src _) (exactSums r u)
  rw [result]
  simpa only [Option.map_map, Function.comp_def, Option.map_some] using congrArg (Option.map finiteCell) same

open VeriTile.Tests.FetchAddObservation (putCellWrites)
/-- The two-rank, 128-lane completed schedule runs from stale scatter words. Both
senders contribute nonzero BF16 values to each coordinate and all intermediate
sums are exactly representable. The two physical scheduler outputs are 3/4 and
5/8. The compiled source readbacks use the same inputs in `SourceWords`. -/
theorem twoRank128Witness :
    (∀ (r : Fin 2) (u : Coordinate 1 1),
      sourceValue 0 (finProdFinEquiv (r,u.1),u.2) ≠ 0 ∧ sourceValue 1 (finProdFinEquiv (r,u.1),u.2) ≠ 0) ∧
    (∀ (r : Fin 2) (u : Coordinate 1 1),
      ExactOrder ((senders r).map (fun src => sourceValue src (finProdFinEquiv (r,u.1),u.2)))) ∧
    ∃ cs f, Run (launch Bool.true 2 128 1 1 putCellWrites)
      ((launch Bool.true 2 128 1 1 putCellWrites).initial TwoRank128.initial) cs f ∧ Complete f ∧
      ¬ DataRace (launch Bool.true 2 128 1 1 putCellWrites) f.history ∧ WordOutput sourceWord f.mem ∧
      f.mem.cell (outputSlot (0 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (3/4) ∧
      f.mem.cell (outputSlot (1 : Fin 2) (0 : Fin 1) (0 : Fin 1)) = finiteCell (5/8) := by
  obtain ⟨cs,f,run,done,safe,first,second⟩ := TwoRank128.witnessed
  refine ⟨fun r u => twoNonzero r u.1 u.2, sourceExact, cs, f, run, done, safe, ?_, first, second⟩
  have sources : (fun src coord => (sourceValue src coord : ℝ)) = TwoRank128.sources := by
    funext src coord
    by_cases rs : src.val = 0 <;> by_cases ix : coord.1.val = 0 <;>
      norm_num [sourceValue, TwoRank128.sources,rs,ix]
  obtain ⟨all,_⟩ := model_t05 TwoRank128.initial_data (by decide : 2 ≤ 128) putCellWrites
  intro r u
  have numeric := reduceScatter_exact sourceWord sourceValue r u.1 u.2 (fun src => sourceFinite src _) (sourceExact r u)
  rw [sources] at numeric
  rw [all.2 cs f run done r u]
  simpa only [Option.map_map, Function.comp_def, Option.map_some] using congrArg (Option.map finiteCell) numeric

#axiomsClean twoRank128Witness

open VeriTile.Tests.E2ReadsFromDetermined

/-- Removing only K10's stream wait lets the rank-zero CTA finish its physical
output store from stale zero slots before any peer copy. That output is zero;
the same launch with its stream handoff intact returns three quarters at this cell. -/
theorem accumulatorReadEarly :
    let altered := NoStreamWait.withoutTileWait 2 128 1 1 putCellWrites
    let init := altered.initial TwoRank128.initial
    let p := outputSlot (0 : Fin 2) (0 : Fin 1) (0 : Fin 1)
    ∃ mid, Run altered init [.agent (Stream.tile 0 0)] mid ∧
      mid.mem.cell p = finiteCell 0 ∧ mid.mem.cell p ≠ finiteCell (3/4) := by
  let l := NoStreamWait.withoutTileWait 2 128 1 1 putCellWrites
  let s := l.initial TwoRank128.initial
  let a := Stream.tile 0 0
  let tile := encodedTileSeg 1 1 (0 : Fin 2) 0
  have stale (u : Coordinate 1 1) (src : Fin 2) (_ : tileIndex u = 0) :
      (s.mem.cell (scatterSlot (0 : Fin 2) src u.1 u.2)).readAs .real = some ((0:ℝ) : WithBot ℝ) := rfl
  obtain ⟨out,exec,stored,_⟩ := encodedTile_run (fun (_ : Fin 2) (_ : Fin (2*1) × Fin 1) => (0:ℝ))
    (0 : Fin 2) 0 s.mem stale
  let mid : Config Nat :=
    { s with
      mem := out
      history := [.segment a (tile.reads s.mem) (tile.writes s.mem)]
      pc := Function.update s.pc a (((l.program a).next 1 s.mem).cursor) }
  have st : step l s (.agent a) mid := by
    apply step.segment (l := l) (a := a) (pc := 1) (seg := tile) rfl rfl rfl _ exec
    intro p mem
    refine ⟨?_,quiet_free (h := s.history) (by simp [s,Launch.initial,Quiet]) p⟩
    rcases mem with ⟨u,src,_,rfl⟩|⟨u,_,rfl⟩ <;> exact ⟨trivial,.inl rfl⟩
  have zero := stored ((0,0) : Coordinate 1 1) rfl
  change out.cell _ = finiteCell ((0 : ℝ) + 0) at zero
  rw [zero_add] at zero
  refine ⟨mid,.cons st (.nil _),zero,?_⟩
  change out.cell _ ≠ finiteCell (3/4)
  rw [zero]
  intro eq
  have h := congrArg (fun c => c.readAs .real) eq
  change some ((0 : ℝ) : WithBot ℝ) = some (((3/4 : ℝ)) : WithBot ℝ) at h
  norm_num at h

#axiomsClean ordered_launch
#axiomsClean accumulatorReadEarly
open VeriTile.Tests.E2ReadsFromDetermined (filterA fullLog AgentLog)
/-- A completed run's per-role issue history equals its entire source-role log.
`erase` forgets compute-segment footprints and preserves every issued event.
Thus each CAS wait, CTA join and stream wait in the witnessed run actually fired. -/
theorem completedRoleLog {n lanes rows cols : Nat} {w : CellWrites} {initial : DistState} {cs f}
    (run : Run (launch Bool.true n lanes rows cols w) ((launch Bool.true n lanes rows cols w).initial initial) cs f)
    (done : Complete f) (role : Role n lanes rows cols) :
    filterA role.owner (f.history.map erase) = fullLog role.owner (role.groups Bool.true) := by
  have h := (reachableShape run).log role.owner
  simpa only [done.1 role.owner,script,decode_owner,Option.map_some,AgentLog] using h

/-- The same completed run witnesses the copy publication, every K11 lane's
groups, and the K10 tile's stream wait on each rank. -/
theorem witnessedAllRoles : ∃ cs f,
    Run (launch Bool.true 2 128 1 1 putCellWrites)
      ((launch Bool.true 2 128 1 1 putCellWrites).initial TwoRank128.initial) cs f ∧
    Complete f ∧ WordOutput sourceWord f.mem ∧
    ∀ role : Role 2 128 1 1,
      filterA role.owner (f.history.map erase) = fullLog role.owner (role.groups Bool.true) := by
  obtain ⟨_,_,cs,f,run,done,_,out,_,_⟩ := twoRank128Witness
  exact ⟨cs,f,run,done,out,completedRoleLog run done⟩

/-- All 256 K11 lanes in the concrete nonzero witness fire their full groups
in the same completed run that yields the word-level result. `K11.laneEvents`
independently identifies each lane's internal source cursor groups. -/
theorem witnessedWaits : ∃ cs f,
    Run (launch Bool.true 2 128 1 1 putCellWrites)
      ((launch Bool.true 2 128 1 1 putCellWrites).initial TwoRank128.initial) cs f ∧
    Complete f ∧ WordOutput sourceWord f.mem ∧
    ∀ r : Fin 2, ∀ t : Fin 128, let lane : Role 2 128 1 1 := .lane r t
      filterA lane.owner (f.history.map erase) = fullLog lane.owner (lane.groups Bool.true) := by
  obtain ⟨cs,f,run,done,out,allRoles⟩ := witnessedAllRoles
  exact ⟨cs,f,run,done,out,fun r t => allRoles (.lane r t)⟩

#axiomsClean completedRoleLog
#axiomsClean witnessedAllRoles
#axiomsClean witnessedWaits

end VeriTile.Bench.T05.BF16
