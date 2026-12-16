/- S6.6 (#65). Clients of `multimemStore_correct`: a non-vacuous instance with
one writer rank and two reader ranks, and the negative example of the ticket:
a reader that copies its replica without the flag wait races with the peer's
multimem store. -/
import VeriTile.Staging.Dist.Protocol.Multimem

namespace VeriTile.Tests.Multimem
open VeriTile.Dist VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)

def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

def initial : DistState where
  numRanks := 3
  cell _ := .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

def env : Launch Unit where
  program a := ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
  start _ := none
  symm _ := true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := writes

def buf (r : Rank) : Addr := ⟨.global r, "buf", 0⟩
def out (r : Rank) : Addr := ⟨.global r, "out", 0⟩
def flag : Addr := ⟨.global 0, "flag", 0⟩

/-- Rank 0 stores 7 through the multicast address into the copies of ranks 1
and 2, then releases the flag at system scope. -/
def two : MultimemStore where
  writer := .rank 0
  readers := [.rank 1, .rank 2]
  replica a := buf a.rankOf
  result a := out a.rankOf
  value := .of .nat 7
  flag := flag
  release := .atomic .sys .release
  acquire := .atomic .sys .acquire

theorem two_valid : two.Valid (launch env two.body) initial where
  oneRole := by decide
  onRank := by simp [two, buf]
  separate := by simp [two, MultimemStore.sequentialWrites, buf, out, flag, Agent.rankOf]
  initiallyClear := rfl
  writerAccess := by simp [two, AccessibleAt, Accessible, launch, env, flag, buf, Agent.rankOf]
  readerAccess := by simp [two, AccessibleAt, Accessible, launch, env, flag, buf, out, Agent.rankOf]
  visible := by simp [two, Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]

theorem two_sound : SoundLaunch (launch env two.body) :=
  launch_sound env two.body
    (by
      intro a c _ hc
      cases a <;> simp [Agent.cta?] at hc
      all_goals simp_all [MultimemStore.body, two])
    (launch_rosters env two.body fun _ _ hb => MultimemStore.body_barrierFree hb)

/-- The theorem applies: every hypothesis holds for this launch. -/
theorem two_correct :
    Outcome (launch env two.body) initial (fun final => final =
      two.sequentialWrites.foldl (fun mem pv => writes.put mem pv.1 pv.2) initial) :=
  MultimemStore.multimemStore_correct two _ initial two_sound two_valid (launch_realizes env two.body)

/-- The final state is the one stated: both copies, the flag and both results. -/
example : two.sequentialWrites =
    [(buf 1, .of .nat 7), (buf 2, .of .nat 7), (flag, .of .nat 1),
      (out 1, .of .nat 7), (out 2, .of .nat 7)] := rfl

/-! ## Negative example: the copy without the wait -/

/-- The same writer; each reader copies its replica with no flag wait. -/
def noWait (a : Agent) : Option (List Instr) :=
  if a = two.writer then some two.writerCode
  else if a ∈ two.readers then some [.copy (two.replica a) (two.result a)] else none

private theorem direct_lt {l : Launch P} {h p i j} (e : DirectHB l h p i j) : i < j :=
  e.choose_spec.choose_spec.2.2.1

private theorem hb_lt {l : Launch P} {h p i j} (e : HB l h p i j) : i < j := by
  induction e with
  | single edge => exact direct_lt edge
  | tail _ edge ih => exact lt_trans ih (direct_lt edge)

private def storeOcc : Occurrence :=
  .issued (.rank 0) ⟨.rank 0, .access .store (buf 1) .plain, .store (.of .nat 7)⟩
private def loadOcc : Occurrence :=
  .issued (.rank 1) ⟨.rank 1, .access .load (buf 1) .plain, .noValue⟩

/-- A plain store has no edge to a plain load of another program. -/
private theorem noEdge {l : Launch P} {h : History} {i j : Nat} (p : Addr)
    (first : h[i]? = some storeOcc) (second : h[j]? = some loadOcc) : ¬ DirectHB l h p i j := by
  rintro ⟨x,y,hx,hy,_,po | round | delivery | sync | count | m6 | quiet⟩
  all_goals rw [first] at hx; rw [second] at hy; cases hx; cases hy
  · simp [Occurrence.program?, storeOcc, loadOcc] at po
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
    simp [second, loadOcc, Occurrence.event?] at dst
  · obtain ⟨_,_,_,bad⟩ := delivery
    cases bad
  · obtain ⟨x,y,_,_,hx,hy,_,_,s⟩ := sync
    simp [storeOcc, loadOcc, Occurrence.event?] at hx hy
    subst x; subst y
    simp [SyncEdge, Event.releaseOf?, Event.acquireOf?, Mode.Pairs, AccessKind.writes,
      AccessKind.reads] at s
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := count
    simp [second, loadOcc, Occurrence.event?] at dst
  · obtain ⟨_, edge⟩ := m6.round
    obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := edge
    simp [second, loadOcc, Occurrence.event?] at dst
  · obtain ⟨_, _, _, del⟩ := quiet.delivered
    simp [first, storeOcc] at del

/-- Schedule: both segments, the multimem store to rank 1's copy, then rank 1's
load of that copy. The store and the load are unordered: a data race. -/
theorem noWait_races : ¬ DRF (launch env noWait) initial := by
  intro drf
  let l := launch env noWait
  have run : Run l (l.initial initial) [.agent (.rank 0), .agent (.rank 1), .agent (.rank 0), .agent (.rank 1)] _ :=
    .cons (step.segment (a := .rank 0) (pc := two.writerCode) (seg := idleSegment (.rank 0))
      (by simp [l, Launch.initial, launch, noWait, two]) rfl rfl (by simp [idleSegment]) rfl)
    (.cons (step.segment (a := .rank 1) (pc := [.copy (buf 1) (out 1)]) (seg := idleSegment (.rank 1))
      (by simp [l, Launch.initial, launch, noWait, two, buf, out, Function.update, Agent.rankOf]) rfl rfl
      (by simp [idleSegment]) rfl)
    (.cons (step.fire (a := .rank 0)
      (h := ⟨.rank 0, .access .store (buf 1) .plain, .store (.of .nat 7)⟩) (t := [])
      (by simp [l, launch, nextAction, Next.cursor, MultimemStore.writerCode,
        MultimemStore.broadcast, two, store, Function.update, Agent.rankOf]; rfl)
      (by simp; rfl)
      (.cons (by
          intro k p mo hm
          simp [Event.accesses] at hm
          obtain ⟨rfl, rfl, rfl⟩ := hm
          simp [AccessibleAt, Accessible, l, launch, env, buf])
        (by simp [InFlight, Transfer.pending, Machine.trace, Occurrence.event?, Launch.initial])
        (by simp [PendingFence, PendingArrival])
        (.store _ _ _ _) (.nil _)))
    (.cons (step.fire (a := .rank 1)
      (h := ⟨.rank 1, .access .load (buf 1) .plain, .noValue⟩) (t := [])
      (by simp [l, launch, nextAction, Next.cursor, Function.update]; rfl)
      (by simp; rfl)
      (.cons (by
          intro k p mo hm
          simp [Event.accesses] at hm
          obtain ⟨rfl, rfl, rfl⟩ := hm
          simp [AccessibleAt, Accessible, l, launch, env, buf])
        (by simp [InFlight, Transfer.pending, Machine.trace, Occurrence.event?, Launch.initial])
        (by simp [PendingFence, PendingArrival])
        (.load _ _ _) (.nil _)))
    (.nil _))))
  refine drf _ _ run ⟨2, 3, storeOcc, loadOcc, buf 1, .store, .load, .plain, .plain, by decide,
    by simp [Launch.initial, storeOcc], by simp [Launch.initial, loadOcc],
    by simp [storeOcc, Occurrence.access, Event.accesses],
    by simp [loadOcc, Occurrence.access, Event.accesses], by simp [AccessKind.writes],
    by simp [Mode.AtomicFor], ?_⟩
  intro path
  cases path with
  | single edge => exact noEdge _ (by simp [Launch.initial, storeOcc]) (by simp [Launch.initial, loadOcc]) edge
  | tail prev last => have := hb_lt prev; have := direct_lt last; omega

#axiomsClean two_correct
#print_trust_assumptions two_correct
#axiomsClean noWait_races
#print_trust_assumptions noWait_races

end VeriTile.Tests.Multimem
