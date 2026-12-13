import bench.dist.tutorials.T06.Proofs.HostShardResult
import bench.dist.tutorials.T06.Proofs.FullHostNegative
import tests.lean.dist.FetchAddObservation

/-! Unsigned #1536, stage 2. Concrete clients from physical inputs.
The per-coordinate perturbation changes the exact output from 10 to 14.
Both shapes check reader count, waits and numerical observations. -/
namespace VeriTile.Tests.T06HostShard
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot (Coordinate)
open WholeGrid HostShard
open FullHostNegative (bf16ZeroAmbient)
open FetchAddObservation (putCellWrites)

set_option maxRecDepth 20000
set_option maxHeartbeats 1600000

variable {m n : Nat}

private def phase (r : Fin 4) (u : Coordinate m n) : Fin 2 :=
  ⟨(r.val + u.1.val + u.2.val + u.1.val / 256 + u.2.val / 64) % 2, by omega⟩
private def contribution (q : Fin 4) (b : Fin 2) : Rat := q.val + 1 + (b.val : Rat)
private def values : GlobalValues m n := fun q r u => contribution q (phase r u)
private def inputWords : GlobalWords m n :=
  fun q r u => FP.round .bf16 .ieeeValue (values q r u)

private theorem finite (q r : Fin 4) (u : Coordinate m n) :
    (inputWords q r u).toRat? = some (values q r u) := by
  unfold inputWords values
  generalize phase r u = b
  fin_cases q <;> fin_cases b <;> decide +kernel

private theorem inner : LocalExact (values (m:=m) (n:=n)) := by
  intro r u node
  unfold values
  generalize phase r u = b
  fin_cases b <;> fin_cases r <;> fin_cases node <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

private theorem outer : NodeExact (values (m:=m) (n:=n)) := by
  intro r u
  unfold values
  generalize phase r u = b
  fin_cases b <;> fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

private theorem number (r : Fin 4) (u : Coordinate m n) :
    reference values r u = (10 + 4 * (phase r u).val : ℝ) := by
  unfold reference reduceScatter
  have eq : (fun q => tensor values q (finProdFinEquiv (r, u.1), u.2)) =
      (fun q => (contribution q (phase r u) : ℝ)) := by
    funext q; simp [tensor, values]
  rw [eq, T06Order.sourceFold (nodes:=2) (locals:=2)]
  generalize phase r u = b
  fin_cases r
  · change (((contribution 3 b : ℝ) + contribution 2 b) + (contribution 1 b + contribution 0 b)) = _
    norm_num [contribution]; ring
  · change (((contribution 2 b : ℝ) + contribution 3 b) + (contribution 0 b + contribution 1 b)) = _
    norm_num [contribution]; ring
  · change (((contribution 1 b : ℝ) + contribution 0 b) + (contribution 3 b + contribution 2 b)) = _
    norm_num [contribution]; ring
  · change (((contribution 0 b : ℝ) + contribution 1 b) + (contribution 2 b + contribution 3 b)) = _
    norm_num [contribution]; ring

def Example (g : Shape) (ctas : Nat) : Prop :=
  numReaders g.tma g.rows g.cols = ctas ∧
  g.Result inputWords bf16ZeroAmbient values ∧
  ∃ cs f, Run g.launch (g.launch.initial (initial (rows:=g.rows) (cols:=g.cols)
    inputWords bf16ZeroAmbient)) cs f ∧ Complete f ∧ g.Fired f.history ∧
    ∀ (r : Fin 4) (u : Coordinate g.rows g.cols),
      observation f r u = some (10 + 4 * (phase r u).val : ℝ)

private theorem via_public (g : Shape) : Example g (numReaders g.tma g.rows g.cols) := by
  have h := g.host_s7 inputWords bf16ZeroAmbient values finite inner outer
  refine ⟨rfl,h,?_⟩
  obtain ⟨_,_,_,_,_,_,_,⟨_,f,run,done_,fired,out⟩,_⟩ := h
  exact ⟨_,f,run,done_,fired,fun r u => by rw [out,number]⟩

theorem flat : Example ⟨Bool.false,2,3,putCellWrites⟩ 16 :=
  via_public ⟨Bool.false,2,3,putCellWrites⟩
theorem tiled : Example ⟨Bool.true,257,65,putCellWrites⟩ 4 :=
  via_public ⟨Bool.true,257,65,putCellWrites⟩

private def grid : Shape := ⟨Bool.true,257,65,putCellWrites⟩
private def agent0 := proxy grid.tma grid.rows grid.cols 0

/-- Replace just proxy zero's wait-all instruction by an early finish. -/
private noncomputable def dropWait (l : Launch Nat) : Launch Nat :=
  {l with program := fun a => {(l.program a) with next := fun pc mem =>
    if a = agent0 ∧ pc = 5 then .finish else (l.program a).next pc mem}}

private def waits (l : Launch Nat) : Prop :=
  (l.program agent0).next 5 bf16ZeroAmbient =
    .emitGroup ⟨agent0,WorldBarrier.waitAll,.noValue⟩ [] (fun _ => 6)

/-- Replacing the launch in the positive check with the mutant makes it fail. -/
theorem proxy_wait : waits grid.launch := by unfold waits; rfl
theorem proxy_mutation : ¬ waits (dropWait grid.launch) := by
  intro h
  change Next.finish = Next.emitGroup _ _ _ at h
  cases h

#axiomsClean proxy_mutation
#print_trust_assumptions proxy_mutation
#axiomsClean flat
#print_trust_assumptions flat
#axiomsClean tiled
#print_trust_assumptions tiled
#axiomsClean proxy_wait
#print_trust_assumptions proxy_wait
end VeriTile.Tests.T06HostShard
