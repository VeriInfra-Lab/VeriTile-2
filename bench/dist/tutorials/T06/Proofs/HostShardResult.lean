import bench.dist.tutorials.T06.Proofs.HostShardFiring

/-! Unsigned #1536 stage 2. S7 for a single host-started launch, with
a chosen local prefix and arbitrary interleavings after its last copy. -/
namespace VeriTile.Bench.T06.HostShard.Shape
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot (Coordinate senders)
open ShardReaders (index peer output offset)
open WholeGrid

variable {g : Shape} {x : GlobalWords g.rows g.cols} {value : GlobalValues g.rows g.cols}

theorem observe {f : Config Nat}
    (finite : ∀ q r u, (x q r u).toRat? = some (value q r u))
    (inner : LocalExact value) (outer : NodeExact value)
    (r : Fin 4) (u : Coordinate g.rows g.cols)
    (raw : readBF16 (f.mem.cell (output r (offset u))) =
      some (addWords [words x 0 (peer r) (index u), words x 1 r (index u)])) :
    observation f r u = some (reference value r u) := by
  have eq : addWords [words x 0 (peer r) (index u), words x 1 r (index u)] =
      addWords ((senders ((@finProdFinEquiv 2 2).symm r).1).map
        (FinalOutput.nodeWord (nodes:=2) (locals:=2) (fun q => x q r u) r)) := by
    simp only [words,coord_index]
    fin_cases r <;> rfl
  unfold observation
  rw [raw,Option.bind_some,eq]
  exact FinalOutput.hierarchical_s7 (nodes:=2) (locals:=2) r u.1 u.2 (tensor value)
    (fun q => x q r u) (fun q => value q r u) (fun q => finite q r u)
    (by intro q; simp [tensor]) (inner r u) (outer r u)

def Output (g : Shape) (value : GlobalValues g.rows g.cols) (f : Config Nat) : Prop :=
  g.Fired f.history ∧ ∀ r u, observation f r u = some (reference value r u)

def Result (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState)
    (value : GlobalValues g.rows g.cols) : Prop :=
  ∃ pre s t,
    Run g.launch (g.launch.initial (initial x ambient)) pre s ∧
    s.history = g.localHistory ∧
    Run g.launch s (sends [0,1,2,3]) t ∧
    step g.launch t (.agent (.rank 3)) (g.after 3 t) ∧
    (∃ ds f, Run g.launch (g.launch.initial (initial x ambient))
      (pre ++ sends [0,1,2,3] ++ [.agent (.rank 3)] ++ ds) f ∧ Complete f ∧ g.Output value f) ∧
    (∀ ds f, Run g.launch (g.after 3 t) ds f → Complete f → g.Output value f) ∧
    ∀ ds v, Run g.launch (g.after 3 t) ds v → ∃ rest f, Run g.launch v rest f ∧ Complete f

/-- Both scatter sweeps and both native K11 rounds run before the first
local reduction and four K12 submissions. Following the second reduction
and local copy, every continuation can complete, and every completed
continuation fires all reader and world waits and yields S7. The launch
encodes no host stream order. All four sweeps and the K12 senders start
ready. A sender can snapshot before the first reduction, and the second
reduction can run first. S7 excludes these reachable runs. An all-runs
claim would first require stream-order synchronization in the launch. -/
theorem host_s7 (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState)
    (value : GlobalValues g.rows g.cols)
    (finite : ∀ q r u, (x q r u).toRat? = some (value q r u))
    (inner : LocalExact value) (outer : NodeExact value) :
    g.Result x ambient value := by
  obtain ⟨pre,s,start_,b⟩ := g.before x ambient
  have valid_ := valid (g:=g) b.data_
  have c := Cut.begin_ b
  obtain ⟨u,t,sent,real,cut,_⟩ := c.batch [0,1,2,3] (by decide) (by
    intro r _
    rw [b.ready.actor _ (fun _ _ eq => by cases eq)]
    simp [suffix, WholeGrid.launch, isActive_sender]; rfl)
  obtain ⟨last,p⟩ := cut.finish
  have allrun := appendRuns' (appendRuns' start_ real) (.cons last (.nil _))
  have reach : g.Reached u := ⟨_,_,valid_.fresh,sent⟩
  have out : ∀ ds f, Run g.launch (g.after 3 t) ds f → Complete f → g.Output value f := by
    intro ds f run done_
    obtain ⟨_,v,rr,pp⟩ := project reach p run
    have vals := ((whole_grid_implements_all (tma:=g.tma) (w:=g.w) valid_).1.2
      _ _ (appendRuns' sent rr) (pp.flip.complete done_)).1
    refine ⟨fired (appendRuns' allrun run) done_,fun r z => observe (g:=g) finite inner outer r z ?_⟩
    rw [← pp.mem]
    exact vals r z
  have more : ∀ ds v, Run g.launch (g.after 3 t) ds v → ∃ rest f, Run g.launch v rest f ∧ Complete f := by
    intro ds v run
    obtain ⟨_,_,rr,pp⟩ := project reach p run
    have source := appendRuns' sent rr
    obtain ⟨_,_,rest,done_⟩ := whole_grid_can_complete (tma:=g.tma) (w:=g.w) valid_ _ _ source
    obtain ⟨_,_,lifted,pp'⟩ := lift (g:=g) ⟨_,_,valid_.fresh,source⟩ pp rest
    exact ⟨_,_,lifted,pp'.complete done_⟩
  obtain ⟨ds,f,run,done_⟩ := more _ _ (.nil _)
  exact ⟨pre,s,t,start_,b.records,real,last,⟨ds,f,appendRuns' allrun run,done_,out ds f run done_⟩,out,more⟩

#axiomsClean host_s7
#print_trust_assumptions host_s7
end VeriTile.Bench.T06.HostShard.Shape
