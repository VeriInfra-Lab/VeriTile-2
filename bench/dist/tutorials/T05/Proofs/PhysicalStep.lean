import bench.dist.tutorials.T05.Proofs.EdgeReadOrder

/-! Record every physical K10 descriptor read in a candidate S4 payload step.
The prefix leading to the payload is an execution of the original T05 pilot. -/
namespace VeriTile.Bench.T05.Aligned
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
open private source_reads_descriptor from bench.dist.tutorials.T05.Proofs.AlignedFootprint

/-- An S4 segment with the K10 physical read footprint and the pilot tile action. -/
noncomputable def physicalTileSeg {n : Nat} (r : Fin n) (rows cols pid : Nat) : Segment :=
  {encodedTileSeg rows cols r pid with reads := fun _ => descriptorReads r rows cols pid}

/-- The source descriptor reads suffice to determine the pilot’s ideal-real tile action. -/
theorem physicalTileSeg_sound {n : Nat} (r : Fin n) (rows cols pid : Nat) :
    (physicalTileSeg r rows cols pid).FootprintSound := by
  have sound := encodedTileSeg_sound rows cols r pid
  refine ⟨sound.frame,sound.confined,?_⟩
  intro a b agree sameLocal
  exact sound.reads_determine a b
    (fun p hp => agree p (logical_reads_subset r hp)) sameLocal |>.imp (fun _ => rfl) id

/-- On any default-grid CTA the segment records all and only the physical source loads. -/
theorem physicalTileSeg_reads {n rows cols : Nat} (r : Fin n)
    (pid : Fin (Whole.tiles rows cols)) (s : BlockState) (id : s.pids 0 = pid.val)
    (grid : s.numPids 0 = Whole.tiles rows cols) (m : DistState) :
    (physicalTileSeg r rows cols pid).reads m = sourceReads r rows cols pid s :=
  (source_reads_descriptor r pid s id grid).symm

#axiomsClean physicalTileSeg_reads
#axiomsClean physicalTileSeg_sound
open VeriTile.Tests.T05Pilot.Whole VeriTile.Tests.E2ReadsFromDetermined
/-- Use the source read set only for each K10 payload segment. The stream
and K11 segments and every program transition come from the pilot launch. -/
noncomputable def physicalLaunch (n lanes rows cols : Nat) (w : CellWrites) : Launch Nat :=
  let l := launch Bool.true n lanes rows cols w
  {l with program := fun a => {(l.program a) with segment := fun pc =>
    match (decode n lanes rows cols a), pc with
    | some (.tile r pid),1 => physicalTileSeg r rows cols pid
    | _,_ => (l.program a).segment pc}}

/-- A ready K10 payload can take an S4 step from the pilot configuration.
The new history records the physical source reads and the existing tile writes.
Placement follows from initialization and the reachable pilot state. This
statement supplies one step of the candidate launch and its ideal-real result. -/
theorem physical_ready_step {n lanes rows cols : Nat} {w : CellWrites}
    {x : RankTensor n (Fin (n*rows) × Fin cols)} {initial : DistState} {cs : Schedule} {s : Config Nat}
    (init : Initial x initial) (fits : n ≤ lanes)
    (run : Run (launch Bool.true n lanes rows cols w) ((launch Bool.true n lanes rows cols w).initial initial) cs s)
    (r : Fin n) (pid : Fin (tiles rows cols)) (ready : s.pc (Stream.tile r pid) = some (.ready 1)) :
    ∃ f, step (physicalLaunch n lanes rows cols w) s (.agent (Stream.tile r pid)) f ∧
      f.history = s.history ++ [.segment (Stream.tile r pid) (descriptorReads r rows cols pid)
        (@writesOf n rows cols r pid)] ∧
      ∀ u : Coordinate rows cols, tileIndex u = pid →
        f.mem.cell (outputSlot r u.1 u.2) = finiteCell (reduceScatter (fun q _ => shapeOrder (senders q)) x r u) := by
  have copied := copyBeforeTile init fits run r pid ready
  have values := values_of_classified_run init.inputs
    (fun prior st => classifyValueStep (reachableShape prior) st (copyBeforeTile init fits prior)) run
  obtain ⟨mem,go,outputs,_⟩ := encodedTile_run x r pid s.mem
    (fun u src _ => values.scatter src (copied src) r u)
  let role : Role n lanes rows cols := .tile r pid
  have code : physicalTileSeg r rows cols pid = ((physicalLaunch n lanes rows cols w).program role.owner).segment 1 := by
    simp [physicalLaunch,decode_owner,role]
  have vis (p : Addr) (hp : p ∈ (physicalTileSeg r rows cols pid).reads s.mem ∪
      (physicalTileSeg r rows cols pid).writes s.mem) : AccessibleAt symmetric role.owner p := by
    rcases hp with ⟨src,_,i,j,_,rfl⟩|⟨u,_,rfl⟩ <;> exact ⟨trivial,.inl rfl⟩
  exact ⟨_,step.segment ready code rfl
    (fun p hp => ⟨vis p hp, quiet_free (reachableQuiet run) p⟩) go,rfl,outputs⟩

#axiomsClean physical_ready_step
#print_trust_assumptions physical_ready_step

/-- A tile in a completed pilot run must reach its payload before it finishes. -/
private theorem ready_before_finish {n lanes rows cols : Nat} {w : CellWrites}
    {s f : Config Nat} {cs : Schedule} (r : Fin n) (b : Fin (tiles rows cols))
    (run : Run (launch Bool.true n lanes rows cols w) s cs f)
    (shape : Whole.Shape Bool.true n lanes rows cols s)
    (live : s.pc (Stream.tile r b) ≠ none) (finished : f.pc (Stream.tile r b) = none) :
    ∃ shorter t rest, cs = shorter ++ rest ∧ Run (launch Bool.true n lanes rows cols w) s shorter t ∧
      Run (launch Bool.true n lanes rows cols w) t rest f ∧ t.pc (Stream.tile r b) = some (.ready 1) := by
  induction run with
  | nil => exact (live finished).elim
  | @cons s t f ch cs st tail ih =>
    by_cases gone : t.pc (Stream.tile r b) = none
    · refine ⟨[],s,_,rfl,.nil _,.cons st tail,?_⟩
      cases st with
      | @segment a pc seg mem atPC code owner access success =>
        change Function.update s.pc a _ (Stream.tile r b) = none at gone
        by_cases eq : Stream.tile r b = a
        · rw [← eq] at atPC gone
          rw [Function.update_self] at gone
          have log := shape.log (Stream.tile r b)
          rw [atPC] at log
          obtain ⟨gs,gsEq,bound,_⟩ := log
          have dec := decode_owner (Role.tile r b : Role n lanes rows cols)
          change decode _ _ _ _ (Stream.tile r b) = _ at dec
          simp [script,dec] at gsEq
          subst gs
          change pc ≤ 1 at bound
          interval_cases pc
          · simp [launch,agentProgram,dec,Role.groups,lineNext,Next.cursor] at gone
          · exact atPC
        · exact (live (by simpa [Function.update_of_ne eq] using gone)).elim
      | @fire a h t k final vs atPC own events =>
        change Function.update s.pc a _ (Stream.tile r b) = none at gone
        by_cases eq : Stream.tile r b = a
        · subst a; simp at gone
        · exact (live (by simpa [Function.update_of_ne eq] using gone)).elim
      | deliver => exact (live gone).elim
    · obtain ⟨shorter,m,rest,split,reach,later,atPC⟩ := ih (step_shape shape st) gone finished
      exact ⟨_,m,rest,congrArg (List.cons ch) split,.cons st reach,later,atPC⟩

namespace EdgeOrder
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private inputs starts rank tile cta block wait from bench.dist.tutorials.T05.Proofs.EdgeReadOrder

/-- In the 257-row pilot a tile waits for all 128 arrivals and reaches
its payload. From that very configuration the proposed physical launch takes
one S4 segment, records the extra scatter word and writes the last row's first
output. The run to the ready configuration belongs to the original pilot. -/
theorem physical_edge_step :
    (initial.cell BF16.edgeWord).readAs .real = some (0 : WithBot ℝ) ∧
    ∃ cs s f, Run pilot (pilot.initial initial) cs s ∧
      (∃ rest done, Run pilot s rest done ∧ Complete done) ∧ s.pc cta = some (.ready 1) ∧
      (∃ k : Nat, s.history[k]? = some (Occurrence.issued cta wait) ∧
        ∀ lane : Fin 128, ∃ m < k, s.history[m]? = some (arrival rank lane Bool.true)) ∧
      (s.mem.cell BF16.edgeWord).readAs .real = some (2 : WithBot ℝ) ∧
      step (physicalLaunch 2 128 257 64 putCellWrites) s (.agent cta) f ∧
      ∃ rd wr, f.history = s.history ++ [.segment cta rd wr] ∧
        (⟨.global 0,"scatter",16448⟩ : Addr) ∈ rd ∧
        (⟨.global 0,"output",16384⟩ : Addr) ∈ wr ∧
        (f.mem.cell ⟨.global 0,"output",16384⟩).readAs .real = some (3 : WithBot ℝ) := by
  obtain ⟨_,hit,_,zero,cs,done,run,complete,_⟩ := completed_edge_order
  obtain ⟨_,s,rest,_,reached,later,ready⟩ := ready_before_finish rank tile run (shape_initial _ _ _ _ _ _ _)
    (by decide) (by rw [complete.1])
  obtain ⟨k,fired⟩ := tileWaitOfReady (reachableShape reached) rank tile ready
  have arrivals (lane : Fin 128) := everyLaneBefore reached (r := rank) (post := Bool.true)
    (by intro p hp; cases hp; rfl) fired rfl lane
  have fits : 2 ≤ 128 := by decide
  have copied := copyBeforeTile starts fits reached rank tile ready (1 : Fin 2)
  have values := values_of_classified_run starts.inputs
    (fun prior st => classifyValueStep (reachableShape prior) st (copyBeforeTile starts fits prior)) reached
  have two : (s.mem.cell BF16.edgeWord).readAs .real = some (2 : WithBot ℝ) :=
    values.scatter 1 copied rank ((0,0) : Coordinate 257 64)
  obtain ⟨f,st,hist,outputs⟩ := physical_ready_step starts fits reached rank tile ready
  let u : Coordinate 257 64 := (256,0)
  have own : tileIndex u = tile.val := by decide
  have result := outputs u own
  have sum : reduceScatter (fun q _ => shapeOrder (senders q)) inputs rank u = 3 := by
    rw [reduceScatter_eq_sum_of_covers _ _ _ u.1 u.2 (source_covers rank),Fin.sum_univ_two]
    norm_num [inputs]
  rw [sum] at result
  have wrote : (f.mem.cell ⟨.global 0,"output",16384⟩).readAs .real = some (3 : WithBot ℝ) := by
    change (f.mem.cell (outputSlot rank u.1 u.2)).readAs .real = _
    rw [result]; rfl
  exact ⟨zero,_,s,f,reached,⟨rest,done,later,complete⟩,ready,⟨k,fired,arrivals⟩,two,st,_,_,hist,
    source_reads_descriptor rank tile block rfl rfl ▸ hit,⟨u,own,rfl⟩,wrote⟩
#axiomsClean physical_edge_step
#print_trust_assumptions physical_edge_step
end EdgeOrder

end VeriTile.Bench.T05.Aligned
