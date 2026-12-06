import bench.dist.tutorials.T08.Kernels
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T08.Publication
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
-- Typed source registers at T08:263. One 128-row chunk spans two 256-column tiles.
def args (r pid : Nat) : LaunchArgs where
  agent := .cta ⟨r,[pid]⟩
  numRanks := 2
  symmetric := (· == "ready")
  signalRegion := fun p => if p.region == "ready" then some .int64 else
    if p.region == "counter" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true

def state (r row : Nat) : BlockState :=
  let s := (default : BlockState).setReg "N" .int [] (Tile.scalar 512)
  (((s.setReg "offs_am" .int [] (Tile.scalar row)).setReg "M_per_rank" .int [] (Tile.scalar 128)).setReg
    "num_ranks" .int [] (Tile.scalar 2)).setReg "rank" .int [] (Tile.scalar r)

def word (r : Nat) (region : RegionName) (chunk : Nat) : Addr := ⟨.global r,region,chunk⟩
def add (r chunk : Nat) : Event := .access .update (word r "counter" chunk) (.atomic .gpu .release)
def set (r chunk : Nat) : Event := .bump ⟨.word (word r "ready" chunk),.set,1,.atomic .gpu .release⟩

/-- Ask the original publication loop for the read/modify/write and resume its
actual returned-value continuation with the scheduler's old storage word. -/
def visit (r pid row : Nat) (old : MemCell) : Option (Event × MemCell × Option Event) := do
  let cut ← (publishLastTile "counter" "ready" 128 256).start.prepare (args r pid) (state r row)
  let (g,k) ← cut.next
  let .update f := (g.head.emission (args r pid).agent).data | none
  let s ← (k.resume g [some old]).prepare (args r pid) cut.evaluated.state
  return (g.head.event,f old,s.next.map (·.1.head.event))

set_option maxRecDepth 16000 in
/-- Two distinct CTAs on PE0 increment the same chunk. The first cannot publish;
the second publishes locally. On PE1 a second row chunk uses different words. -/
theorem two_tiles :
    visit 0 1 0 (.of .nat 0) = some (add 0 0,.of .nat 1,none) ∧
    visit 0 3 0 (.of .nat 1) = some (add 0 0,.of .nat 2,some (set 0 0)) ∧
    visit 1 3 128 (.of .nat 1) = some (add 1 1,.of .nat 2,some (set 1 1)) := by
  exact ⟨by rfl',by rfl',by rfl'⟩

def poll (r chunk : Nat) : Emission :=
  ⟨.cta ⟨r,[4]⟩,.wait (.word (word r "ready" chunk)) .eq 1 .plain,.noValue⟩

/-- The EQ poll cannot fire on a zero ready flag, including after the first
producer's update to a different word. A stale 1 would enable the same poll. -/
theorem poll_enabled_iff {P} (l : Launch P) (s : Machine) (r chunk old : Nat)
    (flag : (s.mem.cell (word r "ready" chunk)).readAs .nat = some old) :
    (∃ m pending v, Fire l s (poll r chunk) m pending v) ↔ old = 1 := by
  constructor
  · rintro ⟨m,p,v,h⟩
    unfold poll at h
    cases h with
    | wait _ _ _ _ _ v read enabled =>
      change (s.mem.cell _).readAs .nat = some v at read
      rw [flag] at read
      cases read
      exact enabled
  · rintro rfl
    exact ⟨_,_,_,Fire.wait (l := l) (s := s) _ (.word (word r "ready" chunk)) .eq 1 .plain 1 flag rfl⟩

/-- A committed S4 issue of this actual value comparison, at the waiting PC on
the host RS stream's normalized local participant. Any outstanding transfer
must already be clear of this word. -/
theorem fire_ready {P} (l : Launch P) (s : Config P) (r chunk : Nat)
    (k : List (Option MemCell) → P) (waiting : s.pc (poll r chunk).actor = some (.waiting (poll r chunk) [] k))
    (one : (s.mem.cell (word r "ready" chunk)).readAs .nat = some 1)
    (free : ¬ InFlight s.trace (word r "ready" chunk)) :
    ∃ f, Run l s [.agent (poll r chunk).actor] f ∧ f.history = s.history ++ [.issued (poll r chunk).actor (poll r chunk)] := by
  let e := poll r chunk
  have group : FireGroup l e.actor s.toMachine [e] ⟨s.mem,s.history ++ [.issued e.actor e],s.pending⟩ [some (.of .nat 1)] := by
    apply FireGroup.cons (x := e)
    · intro kind p mode hp
      simp [e,poll,Event.accesses] at hp
      rcases hp with ⟨rfl,rfl,rfl⟩
      simp [AccessibleAt, Accessible, e,poll,word,Agent.rankOf]
    · intro k' p m hp
      simp [e,poll,Event.accesses] at hp
      rcases hp with ⟨_,rfl,_⟩
      exact free
    · rintro (h | ⟨⟨_, _, ev⟩, _⟩)
      obtain ⟨_,_,_,_,_,_,_,_,_,_,_,impossible,_⟩ := h
      contradiction
      all_goals first | (cases ev; done) | (simp_all; done)
    · exact Fire.wait (l := l) (s := s.toMachine) _ (.word (word r "ready" chunk)) .eq 1 .plain 1 one rfl
    · exact .nil _
  have step_ := step.fire waiting (by simp [poll,Agent.within,Agent.cta?]) group
  exact ⟨_,.cons step_ (.nil _),rfl⟩

#axiomsClean two_tiles
#axiomsClean poll_enabled_iff
#axiomsClean fire_ready
end
end VeriTile.Bench.T08.Publication

namespace VeriTile.Bench.T08.Overlap
open VeriTile.Triton VeriTile.Dist

def worker (pid : Nat) : Agent := .cta ⟨0,[pid]⟩
def counter : Addr := Publication.word 0 "counter" 0
def ready : Addr := Publication.word 0 "ready" 0
def dataCell (i : Nat) : Addr := ⟨.global 0,"c",i⟩
abbrev addEvent : Event := Publication.add 0 0
abbrev publish : Event := Publication.set 0 0
def poll (mode : Mode) : Event := .wait (.word ready) .eq 1 mode
def issue (pid : Nat) (e : Event) (v : AccessValue := .noValue) : Occurrence :=
  .issued (worker pid) ⟨worker pid, e, v⟩

/-- Observable fragment. Two CTAs write distinct columns of the same rank chunk;
the RS participant reads the non-publishing CTA's column after its ready-word poll. -/
def fragment (update : MemCell → MemCell) (mode : Mode) : History :=
  [.segment (worker 1) ∅ {dataCell 0}, issue 1 addEvent (.update update),
   .segment (worker 3) ∅ {dataCell 256}, issue 3 addEvent (.update update),
   issue 3 publish, issue 4 (poll mode), .segment (worker 4) {dataCell 0} ∅]

private theorem noCross {P} (l : Launch P) (p : Addr) (u : MemCell → MemCell) (mode : Mode)
    {i j : Nat} (hi : i < 2) (hj : 2 ≤ j) : ¬ DirectHB l (fragment u mode) p i j := by
  rintro ⟨x,y,hx,hy,_,h⟩
  have bound : j < 7 := (List.getElem?_eq_some_iff.mp hy).1
  have source : x.program? = some (worker 1) ∧
      ∀ e, x.event? = some e → e.2 = addEvent := by
    interval_cases i <;> simp [fragment] at hx <;> subst x <;>
      simp [issue, Occurrence.program?, Occurrence.event?]
  have target : y.program? ≠ some (worker 1) ∧
      ∀ e, y.event? = some e → e.2 = addEvent ∨ e.2 = publish ∨ e.2 = poll mode := by
    interval_cases j <;> simp [fragment] at hy <;> subst y <;>
      simp [issue, worker, Occurrence.program?, Occurrence.event?]
  rcases h with po | round | delivery | sync | count | m6 | quiet
  · obtain ⟨a,h1,h2⟩ := po
    rw [source.1] at h1
    exact target.1 (h1 ▸ h2)
  · obtain ⟨c,a,_,m,_,_,_,_,_,_,_,_,_,_,_,src,_⟩ := round
    rw [hx] at src
    have impossible := source.2 _ (by simpa using src)
    contradiction
  · obtain ⟨a,t,src,_⟩ := delivery
    exact Event.noConfusion (source.2 _ src)
  · obtain ⟨a,b,_,_,sa,sb,_,_,c,m,m',hr,ha,hp⟩ := sync
    rw [source.2 _ sa] at hr
    rcases target.2 _ sb with e | e | e
    all_goals rw [e] at ha
    all_goals simp [addEvent,publish,Publication.add,Publication.set,poll,Event.releaseOf?,Event.acquireOf?,
      AccessKind.writes,AccessKind.reads] at hr ha
    · obtain ⟨rfl,rfl⟩ := hr
      obtain ⟨_,rfl⟩ := ha
      exact Bool.noConfusion hp.2.1
    · obtain ⟨rfl,_⟩ := hr
      exact (by decide : Counter.word ready ≠ .word counter) ha.1
  · obtain ⟨a,e,_,_,_,_,_,_,_,_,src,bumped,_⟩ := count
    rw [hx] at src
    have eq : e = addEvent := source.2 (a,e) (by simpa using src)
    rw [eq] at bumped
    contradiction
  · obtain ⟨_, _, _, del⟩ := m6.delivered
    rw [hx] at del; cases del
    simp [Occurrence.program?] at source
  · obtain ⟨_, _, _, del⟩ := quiet.delivered
    rw [hx] at del; cases del
    simp [Occurrence.program?] at source

/-- Even granting the consumer an acquire on the ready word, the earlier CTA's
plain output store has no happens-before path to the consumer's plain load. -/
theorem earlier_store_unordered {P} (l : Launch P) (u : MemCell → MemCell) (mode : Mode) :
    ¬ HB l (fragment u mode) (dataCell 0) 0 6 := by
  have stays {i j : Nat} (h : HB l (fragment u mode) (dataCell 0) i j) (hi : i < 2) : j < 2 := by
    induction h with
    | single e => exact Nat.lt_of_not_le fun hj => noCross l _ u mode hi hj e
    | tail _ e ih => exact Nat.lt_of_not_le fun hj => noCross l _ u mode ih hj e
  intro h
  exact (by decide : ¬ 6 < 2) (stays h (by decide))

#axiomsClean earlier_store_unordered

/-- The paired counterfactual is discriminating: if the ready-word poll were
a GPU acquire, the last producer's ready SET would synchronize on this PE. -/
theorem last_set_orders_acquire {P} (l : Launch P) (u : MemCell → MemCell) :
    HB l (fragment u (.atomic .gpu .acquire)) (dataCell 0) 4 5 := by
  let a := (worker 3,publish)
  let b := (worker 4,poll (.atomic .gpu .acquire))
  apply SyncEdge.hb_of_readsFrom (rel := a) (acq := b) (c := .word ready) (m := .atomic .gpu .release)
  · exact ⟨.word ready,.atomic .gpu .release,.atomic .gpu .acquire,rfl,rfl,by
      simp [Mode.Pairs,MemOrder.releases,MemOrder.acquires,Scope.covers,Agent.rankOf,a,b,worker]⟩
  · rfl
  · rfl
  · rfl
  · exact ⟨by decide,fun k _ lt gt _ => by omega,by simp [Counter.IsBarrier]⟩

#axiomsClean last_set_orders_acquire

end VeriTile.Bench.T08.Overlap
