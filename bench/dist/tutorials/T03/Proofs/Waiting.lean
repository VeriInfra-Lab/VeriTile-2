import bench.dist.tutorials.T03.Kernels

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T03.Waiting
open private typedArgs typedState from bench.dist.tutorials.T03.Kernels
open Frontend.RegionHandoff
set_option maxRecDepth 30000
set_option maxHeartbeats 1300000
noncomputable section

def cta (rank : Fin 4) : Cta := ⟨rank,[rank.val]⟩
def laneActor (rank : Fin 4) (lane : Nat) := Agent.thread (cta rank) 0 lane
private def args (rank : Fin 4) (lane : Nat) : LaunchArgs :=
  { (typedArgs rank rank) with
    agent := laneActor rank lane
    wholeCta := Bool.false
    threadCount := 128
    handoffWords := some ⟨perCta,perCta_separated⟩}

private def state (rank : Fin 4) : BlockState :=
  (typedState rank).setReg "rank" .int [] (Tile.scalar (rank.val : Int))

/-- Enumerate the actual singleton events until the end cursor. Exhausting
the bound, an unexpected event result, or a non-singleton packet is an error. -/
private def traceAll (args : LaunchArgs) (pc : Cursor) (s : BlockState) : Nat → Option (List SiteEvent)
  | 0 => none
  | fuel+1 => do
    let cut ← pc.prepare args s
    let some (g,k) := cut.next | return []
    guard (g.tail.isEmpty && g.readLane.isNone)
    return g.head :: (← traceAll args (k.resume g [none]) cut.evaluated.state fuel)

def stream (rank : Fin 4) (lane : Nat) :=
  traceAll (args rank lane) (SourceCases.all_gather_push_1d_kernel "buf" "flag" 4).start (state rank) 8

private def peerWait (rank lane : Fin 4) : SiteEvent :=
  .mk (.wait (.word ⟨.global rank,"flag",lane.val⟩) .eq 11 (.shmem .acquire)) none

private def expected (rank lane : Fin 4) : List SiteEvent :=
  let c := cta rank
  [.mk (threadEntry perCta c 1) none] ++
    (if lane = rank then [] else [peerWait rank lane]) ++
    [.mk (threadExit perCta c) none]

theorem peer_lanes (rank lane : Fin 4) : stream rank lane = some (expected rank lane) := by
  fin_cases rank <;> fin_cases lane <;> rfl'

set_option maxHeartbeats 9000000 in
/-- Every default lane outside the four-PE world participates in the join
without reading a PE flag. All 128 lanes of the PE0 waiting CTA are covered. -/
theorem remaining_lanes (i : Fin 124) :
    stream 0 (4+i.val) = some [.mk (threadEntry perCta (cta 0) 1) none,
      .mk (threadExit perCta (cta 0)) none] := by
  fin_cases i <;> rfl'

/-- K4 explicitly launches with 32 warps in the pinned host. This uses its
1,024-lane admission and the same real signature-wrapped body. -/
def k4stream (rank : Fin 4) (lane : Nat) :=
  traceAll { (args rank lane) with threadCount := 1024 }
    (SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4).start (state rank) 8

theorem k4_peer_lanes (rank lane : Fin 4) :
    k4stream rank lane = some (expected rank lane) := by
  fin_cases rank <;> fin_cases lane <;> rfl'

/-- The last lane of the last warp also joins and exits without polling. -/
theorem k4_high_lane :
    k4stream 3 1023 = some [.mk (threadEntry perCta (cta 3) 1) none,
      .mk (threadExit perCta (cta 3)) none] := by rfl'

private def flag (r lane : Nat) : Addr := ⟨.global r,"flag",lane⟩

/-- Projected S4 signal cells contain natural words. On PE0 the peer lane
can retire its actual source acquire at 11. Zero cannot authorize that
retirement. The separate host-word representation still needs its boundary. -/
theorem nonzero_peer {P : Type} (l : Launch P) (m : Machine)
    (word : (m.mem.cell (flag 0 1)).readAs .nat = some 11) :
    (stream 0 1).bind (·[1]?) = some (peerWait 0 1) ∧
    Fire l m ⟨laneActor 0 1,(peerWait 0 1).event,.noValue⟩ m.mem m.pending (some (.of .nat 11)) := by
  constructor
  · rfl'
  · exact Fire.wait _ _ _ _ _ 11 word (by rfl)

theorem zero_blocks {P : Type} (l : Launch P) (m : Machine)
    (word : (m.mem.cell (flag 0 1)).readAs .nat = some 0) {after pending result} :
    ¬ Fire l m ⟨laneActor 0 1,(peerWait 0 1).event,.noValue⟩ after pending result := by
  intro fired
  cases fired with
  | wait _ _ _ _ _ old read enabled =>
    change (m.mem.cell (flag 0 1)).readAs .nat = some old at read
    have h : 0 = old := Option.some.inj (word.symm.trans read)
    change old = 11 at enabled
    omega

private def waitingCut (k4 : Bool) : Option (SiteEvent × (List (Option MemCell) → Cursor)) := do
  let b := if k4 then SourceCases.all_gather_push_2d_kernel "buf" "flag" 2 4
    else SourceCases.all_gather_push_1d_kernel "buf" "flag" 4
  let arg := { (args 0 1) with threadCount := if k4 then 1024 else 128 }
  let first ← b.start.prepare arg (state 0)
  let (g,k) ← first.next
  let second ← (k.resume g [some (.of .nat 1)]).prepare arg first.evaluated.state
  let (w,resume) ← second.next
  return (w.head,resume.resume w)

private def actual (k4 : Bool) := ((waitingCut k4).get (by cases k4 <;> rfl')).1
private def continued (k4 : Bool) := ((waitingCut k4).get (by cases k4 <;> rfl')).2

theorem actual_eq (k4 : Bool) : actual k4 = peerWait 0 1 := by cases k4 <;> rfl'

private def e (k4 : Bool) : Emission := ⟨laneActor 0 1,(actual k4).event,.noValue⟩
private def atCut (k4 : Bool) (mem : DistState) : Config Cursor :=
  {mem,pc := fun a => if a = laneActor 0 1 then some (.waiting (e k4) [] (continued k4)) else none}

/-- From the second prepared source cut (after entering the SIMT region), a
matching public word drives one actual S4 wait transition and records the lane
and event. Reaching this cut from the full distributed launch is separate. -/
theorem source_wait_run (k4 : Bool) (l : Launch Cursor) (mem : DistState)
    (word : (mem.cell (flag 0 1)).readAs .nat = some 11) :
    ∃ f, Run l (atCut k4 mem) [.agent (laneActor 0 1)] f ∧ f.history = [.issued (laneActor 0 1) (e k4)] ∧
      f.pc (laneActor 0 1) = some (.ready (continued k4 [some (.of .nat 11)])) := by
  classical
  let a := laneActor 0 1
  let m := (atCut k4 mem).toMachine
  have isWait : e k4 = ⟨a,(peerWait 0 1).event,.noValue⟩ := by unfold e; rw [actual_eq]
  have fire : Fire l m (e k4) mem [] (some (.of .nat 11)) := by
    rw [isWait]; exact (nonzero_peer l m word).2
  have gr : FireGroup l a m [e k4] ⟨mem,[.issued a (e k4)],[]⟩ [some (.of .nat 11)] := by
    refine .cons ?_ ?_ ?_ fire (.nil _)
    · rw [isWait]
      intro kind p mode h
      change (kind,p,mode) ∈ [(_,flag 0 1,_)] at h
      simp only [List.mem_singleton,Prod.mk.injEq] at h
      rw [h.2.1]
      exact ⟨True.intro,Or.inl rfl⟩
    · intro _ _ _ _; simp [m,atCut,Machine.trace,Occurrence.event?,InFlight,Transfer.pending]
    · simp [m,atCut,PendingFence]
  refine ⟨_,.cons (.fire (k := continued k4) ?_ ?_ gr) (.nil _),rfl,?_⟩
  · simp [atCut,a]
  · intro x h; simp only [List.mem_singleton] at h; subst x; rw [isWait]; rfl
  · simp [Function.update]

#axiomsClean source_wait_run
#axiomsClean k4_peer_lanes
#axiomsClean k4_high_lane
#axiomsClean peer_lanes
#axiomsClean remaining_lanes
#axiomsClean nonzero_peer
#axiomsClean zero_blocks
end
end VeriTile.Bench.T03.Waiting
