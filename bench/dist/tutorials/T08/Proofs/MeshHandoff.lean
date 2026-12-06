import bench.dist.tutorials.T08.Proofs.CounterPublication
import VeriTile.Dist.CurrentStreamOrder.Source
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.T08.MeshHandoff
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open CurrentStreamOrder
open scoped VeriTile.Dist.Frontend.TritonDist
noncomputable section

/-- Signed wait at the start of the repaired RS:570 kernel. The host passes
one already-sliced int64 flag; the remaining instructions consume its token
in a register-only move. This quotation covers the memory operation. -/
def waitBody (ready_ptr : RegionName) : Body := with_triton_signature
    ({pointers := [("ready_ptr", .i64)], scalars := [], constexpr := []} : CallSignature) in triton {
  token = dl.wait(ready_ptr, 1, "gpu", "acquire", waitValue=1)
}

def waiter : Agent := .cta ⟨0,[4]⟩
def engine : Agent := .cta ⟨0,[5]⟩
def ready := Publication.word 0 "ready" 0
def privateWord := Publication.word 0 "mesh_stream_completion" 0

def acquire : Event := .wait (.word ready) .eq 1 (.atomic .gpu .acquire)

def quotedEvent : Option Event := do
  let p ← (waitBody "ready").start.prepare (Publication.args 0 4) default
  let (g,_) ← p.next
  pure g.head.event

theorem quoted_acquire : quotedEvent = some acquire := by rfl'

def use_ : Use := ⟨⟨0,7⟩, ⟨waiter,"RS:570.device-wait",0⟩, ⟨engine,"RS:573.cudaMemcpyAsync",0⟩, 0, .queued ⟨0,7⟩ 1⟩

def book : Bookkeeping := ⟨privateWord, {p | p.region ≠ "mesh_stream_completion"}, [waiter]⟩

theorem eligible : use_.Admitted ∧ book.Valid use_ := by
  constructor
  · exact ⟨rfl,rfl,by decide,rfl,by decide⟩
  · exact ⟨rfl, by simp [book,privateWord,Publication.word], by simp [book], by simp [book], by simp [book,use_,waiter,Agent.rankOf]⟩

/-- The actual signed return from the producer's ready SET synchronizes with
this PE's EQ1. A single stream participant then links the completed wait to
the copy start on its own PE. The final segment must list p in its read footprint. -/
theorem ready_to_copy {P} {l : Launch P} {f : Config P} {plan j} (g : GuardedHistory l use_ book plan f j)
    (p : Addr) (producer : Cta) (local_ : producer.rank = 0) (s k : Nat)
    (published : (f.history[s]? >>= Occurrence.event?) = some (.cta producer, Publication.set 0 0))
    (waited : (f.history[g.completionAt waiter]? >>= Occurrence.event?) = some (waiter,acquire))
    (readsFrom : ReadsFrom f.history s (g.completionAt waiter) (.word ready))
    (only : ∀ x ∈ f.history.take j, x.onlyAddsTo (.word privateWord))
    (rs ws : Set Addr) (read : p ∈ rs)
    (copied : f.history[k]? = some (.segment engine rs ws)) (before : j < k) :
    (∃ x, f.history[k]? = some x ∧ x.access p .load .plain) ∧ HB l f.history p s k := by
  refine ⟨⟨_,copied,read⟩, ?_⟩
  have start := sourceCompletion use_ book plan g only p waiter (by simp [book])
  have producerHB : HB l f.history p s (g.completionAt waiter) := by
    apply SyncEdge.hb_of_readsFrom _ published waited rfl readsFrom
    exact ⟨_,.atomic .gpu .release,.atomic .gpu .acquire,rfl,rfl,by simp [Mode.Pairs,Scope.covers,MemOrder.releases,MemOrder.acquires,waiter,Agent.rankOf,local_]⟩
  have atStart := g.atWait
  rw [g.source.plan_eq] at atStart
  exact producerHB.trans (start.trans (.single ⟨_,_,atStart,copied,before,Or.inl ⟨engine,rfl,rfl⟩⟩))


/-- Source wait CTA and local copy-engine proxy. The input contains the ready
and data words at the post-publication cut. The last segment lists the copy
source in its read footprint and leaves memory unchanged. -/
def payload := Overlap.dataCell 0
private def curr (a : Agent) (pc : Nat) : Event :=
  if a = waiter then (if pc = 0 then acquire else book.release) else book.acquire
private def e (a : Agent) (pc : Nat) : Emission := ⟨a,curr a pc,.noValue⟩

def launch (w : CellWrites) : Launch Nat where
  program a := ⟨fun pc => ⟨a,some,fun _ => if a = engine ∧ pc = 1 then {payload} else ∅,fun _ => ∅⟩,
    fun pc _ => if pc < (if a = waiter then 2 else 1) then .emitGroup (e a pc) [] (fun _ => pc+1) else .finish⟩
  start a := if a = waiter ∨ a = engine then some 0 else none
  symm := fun _ => Bool.false
  reach := .ownRank
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

private def park (s : Config Nat) (a : Agent) (pc : Nat) : Config Nat := {s with
  history := s.history ++ [.segment a ∅ ∅], pc := Function.update s.pc a (some (.waiting (e a pc) [] (fun _ => pc+1)))}
private def issue (s : Config Nat) (a : Agent) (pc : Nat) (m : DistState) : Config Nat := {s with
  mem := m, history := s.history ++ [.issued a (e a pc)],pc := Function.update s.pc a (some (.ready (pc+1)))}
private def start (w : CellWrites) (m : DistState) := (launch w).initial m
private def one (w : CellWrites) (m : DistState) := park (start w m) waiter 0
private def two (w : CellWrites) (m : DistState) := issue (one w m) waiter 0 m
private def three (w : CellWrites) (m : DistState) := park (two w m) waiter 1
private def nextMem (w : CellWrites) (m : DistState) := w.put m privateWord (.of .nat 1)
private def four (w : CellWrites) (m : DistState) := issue (three w m) waiter 1 (nextMem w m)
private def five (w : CellWrites) (m : DistState) := park (four w m) engine 0
private def six (w : CellWrites) (m : DistState) := issue (five w m) engine 0 (nextMem w m)
private def seven (w : CellWrites) (m : DistState) : Config Nat := let s := six w m; {s with
  history := s.history ++ [.segment engine {payload} ∅],pc := Function.update s.pc engine none}

private theorem parkStep {w s a pc} (cursor : s.pc a = some (.ready pc))
    (around : pc < (if a = waiter then 2 else 1)) (empty : ¬(a = engine ∧ pc = 1)) :
    step (launch w) s (.agent a) (park s a pc) := by
  have h := @step.segment Nat (launch w) s a pc (((launch w).program a).segment pc) s.mem cursor rfl rfl
    (by simp [launch,empty]) rfl
  simpa [park,launch,empty,around,Next.cursor] using h

private theorem issueStep {w s a pc mem v} (cursor : s.pc a = some (.waiting (e a pc) [] (fun _ => pc+1)))
    (own : a.within a) (empty : s.pending = [])
    (accessible : (e a pc).event.AccessibleBy (launch w).symm a)
    (free : ∀ k p mode, (k,p,mode) ∈ (e a pc).event.accesses → ¬InFlight s.trace p)
    (fire : Fire (launch w) s.toMachine (e a pc) mem s.pending v) : step (launch w) s (.agent a) (issue s a pc mem) := by
  apply step.fire cursor (by simpa [e] using own)
  apply FireGroup.cons (x := e a pc)
  · exact accessible
  · exact free
  · rintro (⟨t,member,_⟩ | ⟨_,t,member,_⟩) <;> simp [empty] at member
  · exact fire
  · exact .nil _

private theorem live_waiter : waiter.within waiter := by simp [waiter,Agent.within,Agent.cta?]
private theorem live_engine : engine.within engine := by simp [engine,Agent.within,Agent.cta?]

private theorem run7 (w : CellWrites) (m : DistState) (fresh : (m.cell privateWord).readAs .nat = some 0)
    (published : (m.cell ready).readAs .nat = some 1) :
    Run (launch w) (start w m) [.agent waiter,.agent waiter,.agent waiter,.agent waiter,.agent engine,.agent engine,.agent engine] (seven w m) := by
  have clean {a : Agent} {pc : Nat} {s : Config Nat} (h : ∀ p, ¬InFlight s.trace p) : ∀ k p mode, (k,p,mode) ∈ (e a pc).event.accesses → ¬ InFlight s.trace p := fun _ p _ _ => h p
  apply Run.cons (t := one w m) (parkStep (by rfl') (by decide) (by decide))
  refine Run.cons (t := two w m) (issueStep (v := some (.of .nat 1)) (by simp [one,park]) live_waiter rfl ?_ (clean ?_) ?_) ?_
  · simp [e,curr,acquire,launch,waiter,ready,Publication.word,Event.AccessibleBy,Event.accesses,AccessibleAt,Accessible,Agent.rankOf] <;> rintro _ p _ _ rfl _ <;> exact ⟨trivial,rfl⟩
  · intro p; simp [one,park,start,Launch.initial,Machine.trace,InFlight,Transfer.pending,Occurrence.event?]
  · exact Fire.wait _ _ .eq 1 (.atomic .gpu .acquire) 1 published rfl
  apply Run.cons (t := three w m) (parkStep (by simp [two,issue]) (by decide) (by decide))
  refine Run.cons (t := four w m) (issueStep (v := some (.of .nat 0)) (by simp [three,park]) live_waiter rfl ?_ (clean ?_) ?_) ?_
  · simp [e,curr,book,Bookkeeping.release,launch,waiter,privateWord,Publication.word,Event.AccessibleBy,Event.accesses,Bump.accesses,AccessibleAt,Accessible,Agent.rankOf] <;> rintro _ p _ _ rfl _ <;> exact ⟨trivial,rfl⟩
  · intro p; simp [three,park,two,issue,one,start,Launch.initial,Machine.trace,Occurrence.event?,e,curr,acquire,InFlight,Transfer.pending]
  · exact Fire.bump _ _ 0 (fun _ => fresh)
  apply Run.cons (t := five w m) (parkStep (by rfl') (by decide) (by decide))
  refine Run.cons (t := six w m) (issueStep (v := some (.of .nat 1)) (by simp [five,park]) live_engine rfl ?_ (clean ?_) ?_) ?_
  · simp [e,curr,book,Bookkeeping.acquire,launch,waiter,engine,privateWord,Publication.word,Event.AccessibleBy,Event.accesses,AccessibleAt,Accessible,Agent.rankOf] <;> rintro _ p _ _ rfl _ <;> exact ⟨trivial,rfl⟩
  · intro p; simp [five,four,three,park,two,issue,one,start,Launch.initial,Machine.trace,Occurrence.event?,e,curr,acquire,book,Bookkeeping.release,InFlight,Transfer.pending]
  · exact Fire.wait _ _ .ge 1 (.atomic .gpu .acquire) 1 (by change ((w.put m privateWord (.of .nat 1)).cell privateWord).readAs .nat = some 1; rw [w.read_same];rfl) (by exact Nat.le_refl _)
  apply Run.cons (t := seven w m) ?_ (.nil _)
  apply @step.segment Nat (launch w) (six w m) engine 1 _ (nextMem w m) (by simp [six,issue]) rfl rfl
  · intro p hp; have eq : p = payload := by simpa [launch] using hp
    subst p; constructor
    · simp [AccessibleAt,Accessible,launch,payload,Overlap.dataCell,Publication.word,engine,Agent.rankOf]
    · simp [six,five,four,three,park,two,issue,one,start,Launch.initial,Machine.trace,Occurrence.event?,e,curr,acquire,book,Bookkeeping.release,Bookkeeping.acquire,engine,waiter,InFlight,Transfer.pending]
  · rfl


/-- Real seven-step S4 prefix for the first PE0 chunk after publication. The
source EQ1 and private GE1 both issue. The following CE proxy declares the local
GEMM word in its read footprint and preserves memory. The opaque stream interpretation is
only needed to attribute the marker edges to these two submitted actions. -/
theorem committed (w : CellWrites) (m : DistState)
    (fresh : (m.cell privateWord).readAs .nat = some 0)
    (published : (m.cell ready).readAs .nat = some 1) :
    ∃ cs f, cs.length = 7 ∧ Run (launch w) ((launch w).initial m) cs f ∧
    f.history[1]? = some (.issued waiter ⟨waiter,acquire,.noValue⟩) ∧
    f.history[3]? = some (.issued waiter ⟨waiter,book.release,.noValue⟩) ∧
    f.history[5]? = some (.issued engine ⟨engine,book.acquire,.noValue⟩) ∧
    f.history[6]? = some (.segment engine {payload} ∅) ∧ f.mem.cell payload = m.cell payload ∧
    (Assumption.same_rank_current_stream_order use_ → HB (launch w) f.history payload 1 6) := by
  let f := seven w m
  refine ⟨_,f,rfl,run7 w m fresh published,by rfl',by rfl',by rfl',by rfl',?_,?_⟩
  · exact w.read_other _ _ _ _ (by decide : payload ≠ privateWord)
  · intro order
    let g : GuardedHistory (launch w) use_ book (book.plan use_) f 5 := {
      source := .pinned order eligible.2
      initial := m
      schedule := _
      run := run7 w m fresh published
      initialZero := fresh
      completionAt := fun _ => 1
      releaseAt := fun _ => 3
      beforeRelease := by intros; decide
      atCompletion := by intro en h; have he : en = (waiter,book.release) := by simpa [book,Bookkeeping.plan] using h
                         subst en; exact ⟨_,by rfl',rfl⟩
      beforeWait := by intros; decide
      atRelease := by intro en h; have he : en = (waiter,book.release) := by simpa [book,Bookkeeping.plan] using h
                      subst en; rfl'
      atWait := by rfl' }
    have only : ∀ x ∈ f.history.take 5, x.onlyAddsTo (.word privateWord) := by
      intro x h
      change x ∈ [.segment waiter ∅ ∅,.issued waiter ⟨waiter,acquire,.noValue⟩,.segment waiter ∅ ∅,
        .issued waiter ⟨waiter,book.release,.noValue⟩,.segment engine ∅ ∅] at h
      simp only [List.mem_cons,List.not_mem_nil,or_false] at h
      rcases h with rfl|rfl|rfl|rfl|rfl <;> simp [Occurrence.onlyAddsTo,Event.onlyAddsTo,acquire,book,Bookkeeping.release]
    have hb := sourceCompletion use_ book _ g only payload waiter (by simp [book])
    exact hb.trans (.single ⟨_,_,g.atWait,(by rfl' : f.history[6]? = some (.segment engine {payload} ∅)),by decide,Or.inl ⟨engine,rfl,rfl⟩⟩)

/-- A fresh zero prevents the very same GPU EQ1 from issuing. The signed run
above exhibits the stale-one case when the old context is reused without fill. -/
theorem zero_blocks {P} (l : Launch P) (s : Machine) (fresh : (s.mem.cell ready).readAs .nat = some 0) :
    ¬ ∃ m p v, Fire l s ⟨waiter,acquire,.noValue⟩ m p v := by
  rintro ⟨m,p,v,h⟩; cases h with
  | wait _ _ _ _ _ n read enabled =>
    change (s.mem.cell ready).readAs .nat = some n at read
    rw [fresh] at read; cases read; cases enabled

#axiomsClean quoted_acquire
#axiomsClean ready_to_copy
#axiomsClean zero_blocks
#axiomsClean committed
#print_trust_assumptions ready_to_copy
#print_trust_assumptions committed
end
end VeriTile.Bench.T08.MeshHandoff
