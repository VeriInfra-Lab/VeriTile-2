import bench.dist.tutorials.T06.Proofs.HostShardLaunch

/-! Unsigned #1536 stage 2. One ordered host prefix: both copies and
both native K11 sweeps, then the reduction for the peer node. -/
namespace VeriTile.Bench.T06.HostShard
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open WholeGrid (GlobalWords)
noncomputable section

def Frame (s t : DistState) := ∀ p : Addr, p.region.name ≠ "flag" → t.cell p = s.cell p

def Markers (s : DistState) := ∀ r : Fin 4, (s.cell (WholeGrid.marker r)).readAs .nat = some 0

theorem Frame.trans {s t u : DistState} (h : Frame s t) (k : Frame t u) : Frame s u :=
  fun p hp => (k p hp).trans (h p hp)

theorem Frame.markers {s t} (h : Frame s t) (x : Markers s) : Markers t :=
  fun r => by rw [h _ (by simp [WholeGrid.marker])]; exact x r

theorem Frame.placed {rows cols} {x : GlobalWords rows cols} {e s t}
    (h : Frame s t) (p : Placed x e s) : Placed x e t :=
  fun i => by rw [h _ (by simp [scatter])]; exact p i

theorem Bank.Done.frameData {b : Bank} {s t} (p : b.Done s t) : Frame s.mem t.mem :=
  fun z hz => p.frame z (fun _ eq => hz (by rw [← eq]; rfl))

theorem mark0 {rows cols} (x : GlobalWords rows cols) (ambient : DistState) : Markers (initial x ambient) := by
  intro r
  unfold initial
  rw [frame (by intro i h; have := congrArg (fun a => a.region.name) h; change "input" = "T06.final.stream" at this; contradiction)]
  exact SourceStages.setup_markers _ _ _

theorem mark_copy {s} (x : Markers s) (n e) : Markers (copied n e s) := by
  intro r
  unfold copied
  rw [frame (by intro i h; have := congrArg (fun a => a.region.name) h; change "scatter" = "T06.final.stream" at this; contradiction)]
  exact x r

theorem mark_reduce {s} (x : Markers s) (tma rows cols e) : Markers (reduced tma rows cols e s) := by
  intro r
  unfold reduced
  rw [frame (by intro i h; have := congrArg (fun a => a.region.name) h; change "rs_per_node" = "T06.final.stream" at this; contradiction)]
  exact x r

theorem mark_own {s} (x : Markers s) (n) : Markers (copyOwn n s) := by
  intro r
  unfold copyOwn
  rw [frame (by intro i h; have := congrArg (fun a => a.region.name) h; change "p2p" = "T06.final.stream" at this; contradiction)]
  exact x r

def Prepared {rows cols} (x : GlobalWords rows cols) (s : DistState) :=
  Markers s ∧ Placed x 1 s ∧ ∀ r (j : Fin (rows*cols)),
      readBF16 (s.cell (Shard.source r (rows*cols) j)) = some (words x 0 r j)

namespace Shape
variable {g : Shape}

theorem prepare {x : GlobalWords g.rows g.cols} {ambient s t}
    (h : Frame (copied g.size 0 (initial x ambient)) s)
    (h' : Frame (copied g.size 1 s) t) : Prepared x (g.early t) := by
  have first : Placed x 0 (copied g.size 0 (initial x ambient)) := by
    intro i
    unfold copied initial
    rw [get (fun _ _ eq => (scatter_inj _ eq).1),get (input_inj _),read_written_word]; rfl
  have first' : Placed x 0 (copied g.size 1 s) := by
    intro i
    unfold copied
    rw [frame (by intro j eq; have : (1 : Fin 2) = 0 := (scatter_inj _ eq).2; contradiction)]
    exact h.placed first i
  have second : Placed x 1 (copied g.size 1 s) := by
    intro i
    unfold copied
    rw [get (fun _ _ eq => (scatter_inj _ eq).1),h _ (by simp [input])]
    unfold copied initial
    rw [frame (by intro j eq; have := congrArg (fun a => a.region.name) eq; change "scatter" = "input" at this; contradiction),
      get (input_inj _),read_written_word]; rfl
  refine ⟨mark_reduce (h'.markers (mark_copy (h.markers (mark_copy (mark0 x ambient) _ _)) _ _)) _ _ _ _,?_,?_⟩
  · intro i
    unfold early reduced
    rw [frame (by intro j eq; have := congrArg (fun a => a.region.name) eq; change "rs_per_node" = "scatter" at this; contradiction)]
    exact h'.placed second i
  · intro r j
    rw [src_eq,early,reduce_at _ (h'.placed first'),read_written_word]

theorem valid {x : GlobalWords g.rows g.cols} {s} (p : Prepared x s) :
    WholeGrid.ValidInit g.rows g.cols (g.late s) (words x 0) (words x 1) := by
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

def banks : List Bank := [⟨1,1⟩,⟨0,1⟩,⟨1,0⟩,⟨0,0⟩]

theorem mem_banks (b : Bank) : b ∈ banks := by
  rcases b with ⟨n,e⟩; fin_cases n <;> fin_cases e <;> decide

structure Before (g : Shape) (x : GlobalWords g.rows g.cols) (s : Config Nat) : Prop where
  ready : g.Ready s 3 banks
  data_ : Prepared x s.mem
  records : ∀ (b : Bank), ∃ left right, s.history = left ++ b.history ++ right

theorem before (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState) :
    ∃ cs s, Run g.launch (g.launch.initial (initial x ambient)) cs s ∧ g.Before x s := by
  obtain ⟨cp,ready⟩ := (g.init x ambient).next (by decide)
  obtain ⟨_,a,r1,p1,d1⟩ := ready.bankRun ⟨0,0⟩ (by decide)
  obtain ⟨_,b,r2,p2,d2⟩ := p1.bankRun ⟨1,0⟩ (by decide)
  obtain ⟨cp',q⟩ := p2.next (by decide)
  obtain ⟨_,c,r3,p3,d3⟩ := q.bankRun ⟨0,1⟩ (by decide)
  obtain ⟨_,d,r4,p4,d4⟩ := p3.bankRun ⟨1,1⟩ (by decide)
  obtain ⟨red,last⟩ := p4.next (by decide)
  refine ⟨_,_,.cons cp (appendRuns' r1 (appendRuns' r2 (.cons cp' (appendRuns' r3
    (appendRuns' r4 (.cons red (.nil _))))))),last,
    prepare (g := g) (ambient := ambient) (s := b.mem) (t := d.mem)
      (d1.frameData.trans d2.frameData) (d3.frameData.trans d4.frameData),?_⟩
  intro k
  have mem := mem_banks k
  simp [banks] at mem
  have h1 := d1.records
  have h3 := d3.records
  simp only [after] at h1 h3 ⊢
  rw [d4.records,h3,d2.records,h1]
  rcases mem with rfl | rfl | rfl | rfl
  · exact ⟨_,_,rfl⟩
  · rw [List.append_assoc]
    exact ⟨_,_,rfl⟩
  · rw [List.append_assoc,List.append_assoc,List.append_assoc]
    exact ⟨_,_,rfl⟩
  · rw [List.append_assoc,List.append_assoc,List.append_assoc,List.append_assoc]
    exact ⟨_,_,rfl⟩

#axiomsClean valid
#print_trust_assumptions valid
#axiomsClean before
#print_trust_assumptions before
end Shape
end
end VeriTile.Bench.T06.HostShard
