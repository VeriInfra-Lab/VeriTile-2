import bench.dist.tutorials.T06.Proofs.HostShardStale
import bench.dist.tutorials.T06.Proofs.HostShardOrdered
import bench.dist.tutorials.T06.Proofs.HostShardStaleDone
import tests.lean.dist.FetchAddObservation

/-! Non-vacuous #1612 witnesses, for both actual dispatch geometries. -/
namespace VeriTile.Tests.T06HostStream
open VeriTile VeriTile.Dist VeriTile.Triton VeriTile.Bench.T06 VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot (Coordinate)
open WholeGrid HostShard
open FullHostNegative (bf16ZeroAmbient sampleInputs sampleValues)
open FetchAddObservation (putCellWrites)
open E2ReadsFromDetermined (appendRuns')

variable {m n : Nat}

def vals : GlobalValues m n := fun q r _ => sampleValues q r
def tensorWords : GlobalWords m n := fun q r _ => sampleInputs q r

theorem ref_ten (u : Coordinate m n) : reference vals 3 u = (10 : ℝ) := by
  unfold reference reduceScatter
  have eq : (fun q => tensor vals q (finProdFinEquiv (3, u.1), u.2)) =
      (fun q => (sampleValues q 3 : ℝ)) := by
    funext q; simp [tensor, vals]
  rw [eq, T06Order.sourceFold (nodes:=2) (locals:=2)]
  change (((sampleValues 0 3 : ℝ) + sampleValues 1 3) + (sampleValues 2 3 + sampleValues 3 3)) = _
  norm_num [sampleValues]

theorem sample_outer : NodeExact (vals (m:=m) (n:=n)) := by
  intro r u
  unfold vals
  fin_cases r <;> constructor <;> first | trivial | (intro z; cases z <;> decide +kernel)

theorem sample_inner : LocalExact (vals (m:=m) (n:=n)) := by
  intro r u q
  unfold vals
  fin_cases r <;> fin_cases q <;> constructor <;> first | trivial | (intro z; cases z <;> decide +kernel)

def reverseOrder : List (Fin 4) := [3,2,1,0]

theorem reversed : reverseOrder.Perm [0,1,2,3] := (List.reverse_perm [0,1,2,3])

def Both (g : Shape) (u : Coordinate g.rows g.cols) : Prop :=
  let s := g.launch.initial (initial (rows:=g.rows) (cols:=g.cols) tensorWords bf16ZeroAmbient)
  (∃ pre ds f, Run g.launch s
      (pre ++ Shape.sends reverseOrder ++ [.agent (.rank 3)] ++ ds) f ∧
    Complete f ∧ g.Fired f.history ∧ observation f 3 u = some (10 : ℝ)) ∧
  (∃ pre ds f, Run g.launch s
      ((Shape.wrongOrder ++ pre) ++ Shape.sends reverseOrder ++ [.agent (.rank 3)] ++ ds) f ∧
    Complete f ∧ g.Fired f.history ∧ observation f 3 u = some (7 : ℝ) ∧
    observation f 3 u ≠ some (reference vals 3 u)) ∧
  ¬ DRF g.launch s.mem

theorem both (g : Shape) (u : Coordinate g.rows g.cols) : Both g u := by
  refine ⟨?_,?_,g.unguarded_not_drf tensorWords (ShardReaders.index u)⟩
  · obtain ⟨pre,s,start_,_,ok⟩ := g.all_submissions tensorWords bf16ZeroAmbient vals
      (fun q _ _ => by unfold tensorWords vals sampleInputs sampleValues; fin_cases q <;> decide +kernel) sample_inner sample_outer
    obtain ⟨t,batch,copy,⟨ds,f,suf,done_,fire,val⟩,_⟩ := ok reverseOrder reversed
    refine ⟨_,_,_,appendRuns' (appendRuns' (appendRuns' start_ batch) (.cons copy (.nil _))) suf,
      done_,fire,?_⟩
    rw [val,ref_ten]
  · obtain ⟨pre,s,start_,ok⟩ := g.stale_output tensorWords
    obtain ⟨t,batch,copy,⟨ds,f,suf,done_,fire,val⟩,_⟩ := ok reverseOrder reversed
    have obs : observation f 3 u = some (7 : ℝ) := by
      unfold observation
      rw [val,Option.bind_some]
      have seven : (addWords [LocalReduction.expected (fun _ _ => FullHostNegative.bf16Zero) 1 0,
          LocalReduction.expected sampleInputs 3 1]).toRat? = some (7 : Rat) := by decide +kernel
      change Option.map _ (addWords [LocalReduction.expected (fun _ _ => FullHostNegative.bf16Zero)
        1 0,LocalReduction.expected sampleInputs 3 1]).toRat? = _
      rw [seven]; norm_num
    refine ⟨_,_,_,appendRuns' (appendRuns' (appendRuns' start_ batch) (.cons copy (.nil _))) suf,
      done_,fire,obs,?_⟩
    rw [obs,ref_ten]; norm_num

def Guard (g : Shape) : Prop :=
  let s := (HostShard.Stream.launch g).initial (HostShard.Stream.boot g tensorWords bf16ZeroAmbient)
  let t := HostShard.Stream.blocked (HostShard.Stream.blocked s 3) 2
  SoundLaunch (HostShard.Stream.launch g) ∧
    HostShard.Stream.Interleaved g tensorWords bf16ZeroAmbient 3 127 ∧
    Run (HostShard.Stream.launch g) s [.agent (Shard.sender 3),.agent (Shard.sender 2)] t ∧
    t.pending = [] ∧
    (¬ ∃ v, step (HostShard.Stream.launch g) t (.agent (Shard.sender 2)) v) ∧
    (¬ ∃ v, step (HostShard.Stream.launch g) t (.agent (Shard.sender 3)) v)

theorem flat :
    Both ⟨Bool.false,2,3,putCellWrites⟩ (⟨1,by decide⟩,⟨2,by decide⟩) ∧
      Guard ⟨Bool.false,2,3,putCellWrites⟩ :=
  ⟨both _ _, HostShard.Stream.sound _, HostShard.Stream.interleaved _ _ _ _ _,
    HostShard.Stream.waiting_pair _ _ _ _ _ (by decide)⟩

theorem tiled :
    Both ⟨Bool.true,257,65,putCellWrites⟩ (⟨256,by decide⟩,⟨64,by decide⟩) ∧
      Guard ⟨Bool.true,257,65,putCellWrites⟩ :=
  ⟨both _ _, HostShard.Stream.sound _, HostShard.Stream.interleaved _ _ _ _ _,
    HostShard.Stream.waiting_pair _ _ _ _ _ (by decide)⟩

/-- The new stream roles must not displace a K13 tile above the flat grid. -/
theorem beyond16 :
    let g : Shape := ⟨Bool.true,2049,257,putCellWrites⟩
    SoundLaunch (HostShard.Stream.launch g) ∧
    (HostShard.Stream.launch g).start (ShardReaders.actor 3 17) = some 0 ∧
    (HostShard.Stream.launch g).program (ShardReaders.actor 3 17) =
      g.suffix.program (ShardReaders.actor 3 17) :=
  ⟨HostShard.Stream.sound _,HostShard.Stream.reader _ _ _ (by decide) (by decide)⟩

/-- Every K11 lane must publish before even the first reduction can
acquire the per-rank stream join. The history is that of the actual launch. -/
theorem return_join (g : Shape) (r : Fin 4) (t : Fin 128) {cs f j}
    (run : Run (HostShard.Stream.launch g)
      ((HostShard.Stream.launch g).initial (HostShard.Stream.boot g tensorWords bf16ZeroAmbient)) cs f)
    (hit : (f.history[j]? >>= Occurrence.event?) = some (HostShard.Stream.reduce g r,
      (FullHost.acqEm (HostShard.Stream.reduce g r) (FullHost.k11Done r 0) 128).event)) :
    ∃ i, (f.history[i]? >>= Occurrence.event?) = some (FullHost.k11Lane r 0 t,
      (FullHost.relEm (FullHost.k11Lane r 0 t) (FullHost.k11Done r 0)).event) ∧
      ∀ q, HB (HostShard.Stream.launch g) f.history q i j :=
  HostShard.Stream.handoff run (.returned r 0 t) rfl hit

/-- The local copy for rank 3 shares the p2p allocation with rank 1's K12
delivery. Check the latter's exact slot at a tile or flat-grid reader. -/
def RemoteRead (g : Shape) (pid : Nat) (u : Fin g.size) :=
  ∀ cs f, Run (HostShard.Stream.launch g)
    ((HostShard.Stream.launch g).initial (HostShard.Stream.boot g tensorWords bf16ZeroAmbient)) cs f →
    f.pc (ShardReaders.actor 3 pid) = none →
    ∃ i j start, f.history[i]? = some (Occurrence.delivered (Shard.sender 1)
        (Shard.packet 1 g.size) start) ∧
      f.history[j]? = some (WholeGrid.readerOcc g.tma g.rows g.cols pid 3) ∧
      HB (HostShard.Stream.launch g) f.history (Shard.dest 1 g.size u) i j

theorem remote_read (g : Shape) (pid : Nat) (lt : pid < numReaders g.tma g.rows g.cols)
    (u : Fin g.size) : RemoteRead g pid u := by
  intro cs f run done
  obtain ⟨i,j,start,send,read,_,_,hb⟩ := HostShard.Stream.payload_hb run 3 pid lt done u
  exact ⟨i,j,start,send,read,hb⟩

theorem remote_both :
    RemoteRead ⟨Bool.false,2,3,putCellWrites⟩ 0 ⟨5,by decide⟩ ∧
    RemoteRead ⟨Bool.true,257,65,putCellWrites⟩ 3 ⟨16704,by decide⟩ :=
  ⟨remote_read _ _ (by decide) _,remote_read _ _ (by decide) _⟩

/-- In the concrete blocked-lane run the selected word of this rank's scatter
is present when the wait fires. At a finished reduction role both the
outgoing K12 source and the own slice still contain the specified words. -/
def PartialSums (g : Shape) (j : Fin g.size) : Prop :=
  let l := HostShard.Stream.launch g
  let s := l.initial (HostShard.Stream.boot g tensorWords bf16ZeroAmbient)
  let a := HostShard.Stream.main g 3
  let b := FullHost.k11Lane 3 0 127
  (∃ f, Run l s [.agent b,.agent a,.agent a,.agent b] f ∧
    (f.history[3]? >>= Occurrence.event?) =
      some (b,(FullHost.acqEm b (FullHost.k11Start 3 0) 1).event) ∧
    f.mem.cell (scatter 0 (3,1,j)) =
      HostShard.Stream.inputWord (g:=g) tensorWords (pull 0 (3,1,j))) ∧
  ∀ cs f, Run l s cs f → f.pc (HostShard.Stream.reduce g 3) = none →
    f.mem.cell (Shard.source 3 g.size j) = bf16Payload (words (tensorWords (m:=g.rows) (n:=g.cols)) 0 3 j) ∧
    f.mem.cell (own (3,j)) = bf16Payload (words (tensorWords (m:=g.rows) (n:=g.cols)) 1 3 j)

theorem partial_sums (g : Shape) (j : Fin g.size) : PartialSums g j := by
  constructor
  · obtain ⟨f,run,_,wake,_⟩ := HostShard.Stream.interleaved g tensorWords bf16ZeroAmbient 3 127
    exact ⟨f,run,wake,HostShard.Stream.scatter_started run 3 0 127 (j:=3) wake (3,1,j)
      (by change LocalReduction.rankAt (LocalReduction.node 3) 1 = 3; decide)⟩
  · intro cs f run done
    rw [src_eq]
    exact ⟨HostShard.Stream.resident run 3 0 j (by simp [HostShard.Stream.Past,done]),
      HostShard.Stream.resident run 3 1 j (by simp [HostShard.Stream.Past,done])⟩

theorem partial_both :
    PartialSums ⟨Bool.false,2,3,putCellWrites⟩ ⟨5,by decide⟩ ∧
    PartialSums ⟨Bool.true,257,65,putCellWrites⟩ ⟨16704,by decide⟩ :=
  ⟨partial_sums _ _,partial_sums _ _⟩

/-- Conditional on completion only. Use the same input and exactness
checks as 'both', but impose no initial prefix or permutation of senders. -/
def OrderedTen (g : Shape) (u : Coordinate g.rows g.cols) : Prop :=
  let l := HostShard.Stream.launch g
  ∀ cs f, Run l (l.initial (HostShard.Stream.boot g tensorWords bf16ZeroAmbient)) cs f →
    Complete f → observation f 3 u = some (10 : ℝ)

theorem ordered_ten (g : Shape) (u : Coordinate g.rows g.cols) : OrderedTen g u := by
  intro cs f run done
  have value := HostShard.Stream.all_completed_s7 g tensorWords bf16ZeroAmbient vals
    (fun q _ _ => by unfold tensorWords vals sampleInputs sampleValues; fin_cases q <;> decide +kernel)
    sample_inner sample_outer run done 3 u
  rw [ref_ten] at value
  exact value

theorem ordered_both :
    OrderedTen ⟨Bool.false,2,3,putCellWrites⟩ (⟨1,by decide⟩,⟨2,by decide⟩) ∧
    OrderedTen ⟨Bool.true,257,65,putCellWrites⟩ (⟨256,by decide⟩,⟨64,by decide⟩) :=
  ⟨ordered_ten _ _,ordered_ten _ _⟩

#axiomsClean ordered_ten
#print_trust_assumptions ordered_ten
#axiomsClean ordered_both
#print_trust_assumptions ordered_both
#axiomsClean partial_sums
#print_trust_assumptions partial_sums
#axiomsClean partial_both
#print_trust_assumptions partial_both
#axiomsClean remote_read
#print_trust_assumptions remote_read
#axiomsClean remote_both
#print_trust_assumptions remote_both
#axiomsClean return_join
#print_trust_assumptions return_join
#axiomsClean beyond16
#print_trust_assumptions beyond16
#axiomsClean ref_ten
#print_trust_assumptions ref_ten
#axiomsClean sample_outer
#print_trust_assumptions sample_outer
#axiomsClean sample_inner
#print_trust_assumptions sample_inner
#axiomsClean reversed
#print_trust_assumptions reversed
#axiomsClean both
#print_trust_assumptions both
#axiomsClean flat
#print_trust_assumptions flat
#axiomsClean tiled
#print_trust_assumptions tiled

/-- The early lane-127 prefix is extended, with both rounds' native waits
and a final observation in the same completed execution. -/
def InterleavedCompletion (g : Shape) (u : Coordinate g.rows g.cols) : Prop :=
  let l := HostShard.Stream.launch g
  let m := HostShard.Stream.boot g tensorWords bf16ZeroAmbient
  let a := HostShard.Stream.main g 3
  let b := FullHost.k11Lane 3 0 127
  CanCompleteFromEveryPrefix l m ∧ ImplementsAll l m (g.Output vals) ∧
    ∃ rest f, Run l (l.initial m) ([.agent b,.agent a,.agent a,.agent b] ++ rest) f ∧
      Complete f ∧ ¬ DataRace l f.history ∧ ¬ Fault l f ∧ g.Fired f.history ∧
      (∀ e : Fin 2, ∀ t : Fin 128, .issued (FullHost.k11Lane 3 e t)
        (FullHost.k11Wait 3 e t).1 ∈ f.history) ∧ observation f 3 u = some (10 : ℝ)

theorem interleaved_completion (g : Shape) (u : Coordinate g.rows g.cols) :
    InterleavedCompletion g u := by
  obtain ⟨progress,all⟩ := HostShard.Stream.ordered g tensorWords bf16ZeroAmbient vals
    (fun q _ _ => by unfold tensorWords vals sampleInputs sampleValues; fin_cases q <;> decide +kernel)
    sample_inner sample_outer
  obtain ⟨s,early,_⟩ := HostShard.Stream.interleaved g tensorWords bf16ZeroAmbient 3 127
  obtain ⟨rest,f,last,done⟩ := progress _ s early
  have run := appendRuns' early last
  obtain ⟨fire,value⟩ := all.2 _ _ run done
  refine ⟨progress,all,rest,f,run,done,all.1.2.1 _ _ run,all.1.2.2 _ _ run,fire,
    fun e t => (HostShard.Stream.native_fired run done 3 e t).2.1,?_⟩
  rw [value,ref_ten]

theorem completes_both :
    InterleavedCompletion ⟨Bool.false,2,3,putCellWrites⟩ (⟨1,by decide⟩,⟨2,by decide⟩) ∧
    InterleavedCompletion ⟨Bool.true,257,65,putCellWrites⟩ (⟨256,by decide⟩,⟨64,by decide⟩) :=
  ⟨interleaved_completion _ _,interleaved_completion _ _⟩

#axiomsClean interleaved_completion
#print_trust_assumptions interleaved_completion
#axiomsClean completes_both
#print_trust_assumptions completes_both

end VeriTile.Tests.T06HostStream
