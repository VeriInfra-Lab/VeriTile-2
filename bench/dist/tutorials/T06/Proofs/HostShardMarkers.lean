import bench.dist.tutorials.T06.Proofs.HostShardStreamSound
import bench.dist.tutorials.T06.Proofs.FullHostInv

/-! Unsigned #1612. Only the stream producer may release each order marker. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm isMarkerRegion)
open WholeGrid (proxyPid numReaders)
open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound
open Classical

inductive Producer (g : Shape) : Addr → Agent → Prop where
  | start (r e) : Producer g (k11Start r e) (main g r)
  | returned (r e t) : Producer g (k11Done r e) (k11Lane r e t)
  | reduced (r) : Producer g (k12Start r) (reduce g r)
  | submitted (r) : Producer g (k12Issued r) (Shard.sender r)
  | copied (r) : Producer g (redDone r) (reduce g r)
  | released (r) : Producer g (WholeGrid.marker r) (barrier g r)

theorem Producer.rank {g a p} (h : Producer g p a) : p.space = .global a.rankOf := by
  cases h <;> rfl

theorem Producer.marker {g a p} (h : Producer g p a) : isMarkerRegion p.region = Bool.true := by
  cases h <;> rfl

theorem Producer.zero {g a p} (h : Producer g p a) (x : WholeGrid.GlobalWords g.rows g.cols)
    (ambient : DistState) : ((boot g x ambient).cell p).readAs .nat = some 0 := by
  unfold boot initial
  rw [frame (by rintro i rfl; have bad := h.marker; simp [input,isMarkerRegion] at bad)]
  cases h with
  | start r e | returned r e =>
    have le : e.val ≤ 1 := by omega
    simp [FullHost.setup,SourceStages.setup,k11Start,k11Done,r.isLt,le]
  | reduced r | submitted r | copied r | released r =>
    simp [FullHost.setup,SourceStages.setup,k12Start,k12Issued,redDone,WholeGrid.marker,r.isLt]

def permits (g : Shape) (a : Agent) (e : Event) : Prop :=
  ∀ k p m, (k,p,m) ∈ e.accesses → k.writes = Bool.true → isMarkerRegion p.region = Bool.true →
    Producer g p a ∧ e = (relEm a p).event

private theorem goodWait (g a c cmp n m) : permits g a (.wait c cmp n m) := by
  intro k p mode h wr _
  cases c <;> simp [Event.accesses] at h
  cases h.1; cases wr

private theorem goodRelease {g p a} (h : Producer g p a) : permits g a (relEm a p).event := by
  intro k q m hm _ _
  simp [Event.accesses,relEm,Bump.accesses] at hm
  rw [hm.2.1]
  exact ⟨h,rfl⟩

private theorem goodPath {g a gs seg}
    (each : ∀ h t, (h,t) ∈ gs → ∀ x ∈ h :: t, permits g a x.event)
    {pc s h t k} (eq : (path seg gs).next pc s = .emitGroup h t k) :
    ∀ x ∈ h :: t, permits g a x.event := by
  simp only [path] at eq
  cases val : gs[pc]? with
  | none => rw [val] at eq; cases eq
  | some group =>
    rcases group with ⟨v,w⟩
    rw [val] at eq
    cases eq
    exact each _ _ (List.mem_of_getElem? val)

private theorem goodLane (g : Shape) (r e t) (h tl) (he : (h,tl) ∈ FullHost.roleGroups (.k11 r e t)) :
    ∀ x ∈ h :: tl, permits g (k11Lane r e t) x.event := by
  simp only [FullHost.roleGroups,FullHost.k11BodyGroups,FullHost.k11Send,FullHost.k11Recv,
    FullHost.k11Arrive,FullHost.k11Wait] at he
  split at he
  all_goals
    simp only [List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false] at he
    repeat' first | (rcases he with he|he) | (cases he)
    all_goals
      intro x hx
      simp only [List.mem_cons,List.not_mem_nil,or_false] at hx
      first | subst x | rcases hx with rfl|rfl
      all_goals
        first
        | exact goodWait _ _ _ _ _ _
        | exact goodRelease (.returned r e t)
        | intro k p m hit _ marker
          simp [Event.accesses,Bump.accesses] at hit
          all_goals obtain ⟨_,rfl,_⟩ := hit; simp [isMarkerRegion,NativeWorld.flag,NativeSite.word] at marker

private theorem goodEvent (g : Shape) (a : Agent) {pc s h t k}
    (eq : ((launch g).program a).next pc s = .emitGroup h t k) :
    ∀ x ∈ h :: t, permits g a x.event := by
  cases classify g a with
  | off _ _ dead =>
    rw [dead] at eq; cases eq
  | nativeLane r e t =>
    rw [native_code] at eq
    exact goodPath (goodLane g r e t) eq
  | mainActor r =>
    rw [(hosts g r).2.1] at eq
    refine goodPath ?_ eq
    intro x xs he em hem
    simp [Prod.mk.injEq] at he
    rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;>
      cases List.mem_singleton.mp hem <;> first | exact goodWait _ _ _ _ _ _ | exact goodRelease (.start r _)
  | red r =>
    rw [(hosts g r).2.2.2] at eq
    refine goodPath ?_ eq
    intro x xs he em hem
    simp [Prod.mk.injEq] at he
    rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;>
      cases List.mem_singleton.mp hem <;>
      first | exact goodWait _ _ _ _ _ _ | exact goodRelease (.reduced r) | exact goodRelease (.copied r)
  | reader r i pos lt =>
    rw [(reader g r i pos lt).2] at eq
    simp only [Shape.suffix,WholeGrid.launch,WholeGrid.script_reader_pos _ _ _ r pos lt] at eq
    cases pc with
    | zero =>
      cases eq
      intro x hx
      cases List.mem_singleton.mp hx; exact goodWait _ _ _ _ _ _
    | succ j => simp at eq
  | sender r =>
    rw [(issuer g r).2] at eq
    refine goodPath ?_ eq
    intro x xs he em hem
    split at he <;> simp [Prod.mk.injEq] at he
    · rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩
      all_goals
        cases List.mem_singleton.mp hem
        first
        | exact goodWait _ _ _ _ _ _
        | exact goodRelease (.submitted r)
        | intro k p m hit wr _
          cases ((WholeGrid.initiate_accesses_iff ..).mp hit).1
          cases wr
    · rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩
      all_goals
        cases List.mem_singleton.mp hem
        first
        | exact goodWait _ _ _ _ _ _
        | exact goodRelease (.submitted r)
        | intro k p m hit wr _
          cases ((WholeGrid.initiate_accesses_iff ..).mp hit).1
          cases wr
  | proxy r =>
    rw [(proxy g r).2] at eq
    refine goodPath ?_ eq
    intro x xs he em hem
    change (x,xs) ∈ _ :: (WholeGrid.script g.tma g.rows g.cols
      (WholeGrid.proxy g.tma g.rows g.cols r)).map _ at he
    rw [WholeGrid.script_proxy] at he
    simp [WorldBarrier.ranks] at he
    rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;>
      cases List.mem_singleton.mp hem
    all_goals
      first
      | exact goodWait _ _ _ _ _ _
      | exact goodRelease (.released r)
      | intro k p m hit; simp [WorldBarrier.arrive,Event.accesses,Bump.accesses] at hit

theorem cleanTrace {g : Shape} {m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {y} (hy : y ∈ f.trace) : permits g y.1 y.2 := by
  have cls : (launch g).Closed (fun _ _ => True) := ⟨by simp,by simp⟩
  rcases Run.sources_within cls run y hy with ⟨x,⟨a,pc,s,h,t,k,_,next,mem⟩,rfl⟩ | ⟨x,t,hx,init,rfl⟩
  · rw [((duties g a pc s h t k next).2 x mem).1]
    exact goodEvent g a next x mem
  · rcases source run hy with (⟨r,_,bad⟩ | ⟨_,bad,_⟩) | ⟨r,eq⟩
    · cases bad
    · exact (bad _ rfl).elim
    · rw [eq]
      intro k p mode acc _ marker
      obtain ⟨_,_,i,rfl⟩ := (WholeGrid.complete_accesses_iff ..).mp acc
      simp [isMarkerRegion,Shard.dest] at marker

private theorem noReader (g : Shape) (r : Fin 4) (i : Nat) (s : DistState) (p : Addr)
    (hp : isMarkerRegion p.region = Bool.true) :
    p ∉ (ShardReaders.segment g.tma r g.rows g.cols i).writes s := by
  change p ∉ ShardReaders.writes g.tma r g.rows g.cols i
  rintro ⟨u,_,rfl⟩
  simp [isMarkerRegion,ShardReaders.output] at hp

theorem noSegment (g : Shape) (a : Agent) (pc : Nat) (s : DistState) (p : Addr)
    (hp : isMarkerRegion p.region = Bool.true) (live : (launch g).start a ≠ none) :
    p ∉ (((launch g).program a).segment pc).writes s := by
  cases classify g a with
  | off _ dead => contradiction
  | mainActor r =>
    rw [(hosts g r).2.1]
    change p ∉ (scatterCode g r pc).writes s
    unfold scatterCode
    split
    · rintro ⟨i,_,rfl⟩; simp [isMarkerRegion,scatter] at hp
    · rintro ⟨i,_,rfl⟩; simp [isMarkerRegion,scatter] at hp
    · exact fun h => h
  | red r =>
    rw [(hosts g r).2.2.2]
    change p ∉ (reduceCode g r pc).writes s
    unfold reduceCode
    split
    · rintro ⟨i,rfl⟩; simp [isMarkerRegion,result] at hp
    · rintro (⟨i,rfl⟩ | ⟨i,rfl⟩)
      · simp [isMarkerRegion,result] at hp
      · simp [isMarkerRegion,own,ShardReaders.slot] at hp
    · exact fun h => h
  | nativeLane r e t =>
    rw [native_code]; exact fun h => h
  | proxy r => rw [(proxy g r).2]; exact fun h => h
  | sender r =>
    rw [(issuer g r).2]
    simp only [issuerPath,path]
    split
    · exact noReader g r _ s p hp
    · exact fun h => h
  | reader r i pos lt =>
    rw [(reader g r i pos lt).2]
    simp only [Shape.suffix,WholeGrid.launch,ShardReaders.actor,r.isLt,dif_pos]
    split
    · exact noReader g r _ s p hp
    · exact fun h => h

theorem segment_frame {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {p : Addr} (hp : isMarkerRegion p.region = Bool.true)
    {a rd wr} (mem : Occurrence.segment a rd wr ∈ f.history) : p ∉ wr := by
  let P (s : Config Nat) :=
    (∀ a, (launch g).start a = none → s.pc a = none) ∧
    (∀ a rd wr, Occurrence.segment a rd wr ∈ s.history → p ∉ wr)
  have go {s u ds} (r : Run (launch g) s ds u) (inv : P s) : P u := by
    induction r with
    | nil => exact inv
    | @cons old _ _ _ _ st _ ih =>
      apply ih
      cases st with
      | @segment a pc seg mem at_ code _ _ _ =>
        have live : (launch g).start a ≠ none := by
          intro bad; rw [inv.1 a bad] at at_; cases at_
        refine ⟨fun b off => ?_,fun b rd wr hm => ?_⟩
        · have ne : b ≠ a := by intro eq; subst b; contradiction
          simp only [Function.update_of_ne ne]; exact inv.1 b off
        · rcases List.mem_append.mp hm with prev|last
          · exact inv.2 _ _ _ prev
          · cases List.mem_singleton.mp last
            subst seg; exact noSegment _ _ _ _ _ hp live
      | @fire a x xs k final vs at_ _ grp =>
        refine ⟨fun b off => ?_,fun b rd wr hm => ?_⟩
        · have ne : b ≠ a := by intro eq; subst b; rw [inv.1 a off] at at_; cases at_
          simp only [Function.update_of_ne ne]; exact inv.1 b off
        · rw [Shape.fireHistory grp] at hm
          rcases List.mem_append.mp hm with prev|last
          · exact inv.2 _ _ _ prev
          · obtain ⟨_,_,bad⟩ := List.mem_map.mp last; cases bad
      | deliver =>
        refine ⟨inv.1,fun b rd wr hm => ?_⟩
        rcases List.mem_append.mp hm with prev|last
        · exact inv.2 _ _ _ prev
        · cases List.mem_singleton.mp last
  exact (go run ⟨fun a off => by simp [Launch.initial,off],by simp [Launch.initial]⟩).2 _ _ _ mem

theorem extends_marker {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {p : Addr} (hp : isMarkerRegion p.region = Bool.true)
    {o} (mem : o ∈ f.history) : o.extendsRelease (.word p) := by
  intro k mode acc wr
  have events {a e} (ev : o.event? = some (a,e))
      (access : (k,p,mode) ∈ e.accesses) : k = .update ∧ ∃ s ord, mode = .atomic s ord := by
    obtain ⟨prod,hrel⟩ := cleanTrace run (List.mem_filterMap.mpr ⟨_,mem,ev⟩) k p mode access wr hp
    change e = _ at hrel
    rw [hrel] at access
    simp [relEm,Event.accesses,Bump.accesses,SignalOp.kind] at access
    exact ⟨access.1,.gpu,.release,access.2⟩
  cases o with
  | issued a x => exact events (a:=x.actor) (e:=x.event) rfl acc
  | delivered a t n => exact events (a:=a) (e:=.complete t) rfl acc
  | segment a rd w =>
    cases k <;> cases mode <;> simp [Occurrence.access,AccessKind.writes] at acc wr
    exact (segment_frame run hp mem acc).elim

#axiomsClean Producer.rank
#print_trust_assumptions Producer.rank
#axiomsClean Producer.marker
#print_trust_assumptions Producer.marker
#axiomsClean Producer.zero
#print_trust_assumptions Producer.zero
#axiomsClean cleanTrace
#print_trust_assumptions cleanTrace
#axiomsClean noSegment
#print_trust_assumptions noSegment
#axiomsClean segment_frame
#print_trust_assumptions segment_frame
#axiomsClean extends_marker
#print_trust_assumptions extends_marker
end VeriTile.Bench.T06.HostShard.Stream
