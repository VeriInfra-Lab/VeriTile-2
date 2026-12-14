import bench.dist.tutorials.T06.Proofs.HostShardOrders
import bench.dist.tutorials.T06.Proofs.FullHostNegative
import bench.dist.tutorials.T06.Proofs.WholeGridNegative

/-! Unsigned #1612. Omit the scatter-to-reduction stream dependency.
Use the actual #1536 launch, from zero ambient BF16 memory. Rank slot 2
can compute the first local partial before slot 0 writes the scatter.
The resulting run still executes both K11 epochs, K12 and all readers. -/
namespace VeriTile.Bench.T06.HostShard.Shape
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot (Coordinate senders)
open ShardReaders (index peer output offset)
open WholeGrid

variable {g : Shape} {x : GlobalWords g.rows g.cols} {value : GlobalValues g.rows g.cols}

open FullHostNegative (bf16Zero bf16ZeroAmbient)
open private WholeGridNegative.not_hb_adjacent_segment from bench.dist.tutorials.T06.Proofs.WholeGridNegative
open WholeGridNegative
noncomputable section

def zeros {rows cols : Nat} : GlobalWords rows cols := fun _ _ _ => bf16Zero

def staleStart (g : Shape) (x : GlobalWords g.rows g.cols) :=
  g.after 1 (g.after 0 (g.after 2 (g.launch.initial (initial x bf16ZeroAmbient))))

def wrongOrder : Schedule := [.agent (.rank 2),.agent (.rank 0),.agent (.rank 1)]

theorem stale_run (g : Shape) (x : GlobalWords g.rows g.cols) :
    Run g.launch (g.launch.initial (initial x bf16ZeroAmbient)) wrongOrder (g.staleStart x) := by
  refine .cons (g.hostStep 2 rfl ?_) (.cons (g.hostStep 0 rfl ?_) (.cons
    (g.hostStep 1 rfl ?_) (.nil _)))
  all_goals rintro z _ ⟨tr,h,_⟩; exact Nat.not_lt_zero _ h

theorem stale_race (g : Shape) (x : GlobalWords g.rows g.cols) (j : Fin g.size) :
    DataRace g.launch (g.staleStart x).history := by
  have first : (g.staleStart x).history[0]? =
      some (.segment (.rank 2) (g.reads 2) (g.writes 2)) := rfl
  have second : (g.staleStart x).history[1]? =
      some (.segment (.rank 0) (g.reads 0) (g.writes 0)) := rfl
  refine ⟨0,1,_,_,scatter 0 (0,0,j),.load,.store,.plain,.plain,by decide,first,second,
    ?_,?_,.inr rfl,by simp [Mode.AtomicFor],?_⟩
  · exact Set.mem_range_self _
  · exact Set.mem_range_self _
  · exact WholeGridNegative.not_hb_adjacent_segment first second (by simp [Occurrence.program?])

theorem unguarded_not_drf (g : Shape) (x : GlobalWords g.rows g.cols) (j : Fin g.size) :
    ¬ DRF g.launch (initial x bf16ZeroAmbient) :=
  fun safe => safe _ _ (g.stale_run x) (g.stale_race x j)

theorem stale_ready (g : Shape) (x : GlobalWords g.rows g.cols) :
    g.Ready (g.staleStart x) 3 [] := by
  have p := g.init x bf16ZeroAmbient
  constructor
  · intro a off
    cases a with
    | rank n =>
      change Nat at n
      change _ = if 3 ≤ n ∧ n < 4 then some (Cursor.ready 0) else none
      have h : (g.launch.initial (initial x bf16ZeroAmbient)).pc (.rank n) =
          if 0 ≤ n ∧ n < 4 then some (.ready 0) else none := p.actor _ off
      rcases (show n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ 4 ≤ n by omega) with rfl | rfl | rfl | rfl | le
      · rfl
      · rfl
      · rfl
      · rfl
      · have ne (i : Nat) (lt : i < 3) : Agent.rank n ≠ Agent.rank i :=
          fun eq => by have hne : n = i := Agent.rank.inj eq; omega
        simp only [staleStart,after,Function.update_of_ne (ne 0 (by decide)),
          Function.update_of_ne (ne 1 (by decide)),Function.update_of_ne (ne 2 (by decide)),h]
        simp [Nat.not_lt.mpr le]
    | cta | group | thread => simpa [staleStart,after] using p.actor _ off
  · intro b u
    simpa [staleStart,after,Bank.who,FullHost.k11Lane] using p.bank b u
  · intro b q
    have nc (e : Fin 2) : ∀ i : Contribution g.size, scatter e i ≠ b.flag q := by
      intro i h; have := congrArg (fun a => a.region.name) h
      change "scatter" = "flag" at this; contradiction
    have nr : ∀ i : Slice g.size, result 0 i ≠ b.flag q := by
      intro i h; have := congrArg (fun a => a.region.name) h
      change "rs_per_node" = "flag" at this; contradiction
    simp only [staleStart,after,action,copied,early,reduced]
    rw [frame (nc 1),frame (nc 0),frame nr]
    exact p.flag b q
  · intros; rfl
  · rfl
  · simp [staleStart,after,Bank.NativeTrace,Occurrence.event?,Launch.initial]

def Misplaced (x : GlobalWords g.rows g.cols) (s : DistState) :=
  Markers s ∧ Placed x 1 s ∧ ∀ r (j : Fin g.size),
    readBF16 (s.cell (Shard.source r g.size j)) = some (words zeros 0 r j)

theorem stale_bits (g : Shape) (x : GlobalWords g.rows g.cols) :
    Misplaced (g:=g) x (g.staleStart x).mem := by
  have zero : Placed (rows:=g.rows) (cols:=g.cols) zeros 0 (initial x bf16ZeroAmbient) := by
    intro i
    unfold initial
    rw [frame (by intro j h; have := congrArg (fun a => a.region.name) h
                  change "input" = "scatter" at this; contradiction)]
    simp [SourceStages.setup,scatter,i.1.isLt,bf16ZeroAmbient,read_written_word,zeros]
  simp only [staleStart,after,action,early,Launch.initial]
  refine ⟨mark_copy (mark_copy (mark_reduce (mark0 x bf16ZeroAmbient) _ _ _ _) _ _) _ _,?_,?_⟩
  · intro i
    unfold copied
    rw [get (fun _ _ eq => (scatter_inj _ eq).1)]
    unfold reduced initial
    rw [frame (by intro j h; have := congrArg (fun a => a.region.name) h
                  change "scatter" = "input" at this; contradiction),
      frame (by intro j h; have := congrArg (fun a => a.region.name) h
                change "rs_per_node" = "input" at this; contradiction),
      get (input_inj _),read_written_word]; rfl
  · intro r j
    have off (e : Fin 2) : ∀ i : Contribution g.size, scatter e i ≠ Shard.source r g.size j := by
      intro i h; have := congrArg (fun a => a.region.name) h
      change "scatter" = "rs_per_node" at this; contradiction
    unfold copied
    rw [frame (off 1),frame (off 0),src_eq,reduce_at _ zero,read_written_word]

theorem misplaced_valid {x : GlobalWords g.rows g.cols} {s} (p : Misplaced (g:=g) x s) :
    WholeGrid.ValidInit g.rows g.cols (g.late s) (words zeros 0) (words x 1) := by
  refine ⟨mark_own (mark_reduce p.1 _ _ _ _) _,?_,?_⟩
  · intro r j
    unfold late copyOwn
    rw [frame (by intro i eq; have := congrArg (fun a => a.region.name) eq; change "p2p" = "rs_per_node" at this; contradiction)]
    unfold reduced
    rw [src_eq,frame (by intro i eq; have : (1 : Fin 2) = 0 := (result_inj _ eq).2; contradiction),← src_eq]
    exact p.2.2 r j
  · intro r j
    change readBF16 ((copyOwn g.size _).cell (own (r,j))) = _
    unfold copyOwn
    rw [get (own_inj _)]
    rw [reduce_at _ p.2.1,read_written_word]

/-- Even after all native K11 sweeps and all final waits, every completed
continuation of this prefix reads a zero remote partial. -/
theorem stale_output (g : Shape) (x : GlobalWords g.rows g.cols) :
    ∃ pre s, Run g.launch (g.launch.initial (initial x bf16ZeroAmbient)) (wrongOrder ++ pre) s ∧
      ∀ rs : List (Fin 4), rs.Perm [0,1,2,3] →
        g.Batch s rs (g.readback (words zeros 0) (words x 1)) := by
  obtain ⟨_,a,r1,p1,d1⟩ := (g.stale_ready x).bankRun ⟨0,0⟩ (by decide)
  obtain ⟨_,b,r2,p2,d2⟩ := p1.bankRun ⟨1,0⟩ (by decide)
  obtain ⟨_,c,r3,p3,d3⟩ := p2.bankRun ⟨0,1⟩ (by decide)
  obtain ⟨_,d,r4,p4,d4⟩ := p3.bankRun ⟨1,1⟩ (by decide)
  have fr := d1.frameData.trans (d2.frameData.trans (d3.frameData.trans d4.frameData))
  have h := g.stale_bits x
  have st : Misplaced (g:=g) x d.mem := by
    refine ⟨fr.markers h.1,fr.placed h.2.1,?_⟩
    intro r j
    rw [fr _ (by simp [Shard.source])]
    exact h.2.2 r j
  have run := appendRuns' (g.stale_run x) (appendRuns' r1 (appendRuns' r2 (appendRuns' r3 r4)))
  exact ⟨_,_,run,replay run p4 (misplaced_valid st)⟩

#axiomsClean stale_run
#print_trust_assumptions stale_run
#axiomsClean stale_race
#print_trust_assumptions stale_race
#axiomsClean unguarded_not_drf
#print_trust_assumptions unguarded_not_drf
#axiomsClean stale_ready
#print_trust_assumptions stale_ready
#axiomsClean stale_bits
#print_trust_assumptions stale_bits
#axiomsClean misplaced_valid
#print_trust_assumptions misplaced_valid
#axiomsClean stale_output
#print_trust_assumptions stale_output
end
end VeriTile.Bench.T06.HostShard.Shape
