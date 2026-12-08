import bench.dist.tutorials.T04.Proofs.QuietHost

namespace VeriTile.Bench.T04.HostRace
open VeriTile.Dist SignalBeforeDelivery HostReadPoint
open private opening fired announced secondReturn secondArrival fenced firstReturn firstArrival localStep beforeFence snapshot returned announceTurn waitTurn fenceTurn append deliverNextRecorded from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
open private can_observe pc from bench.dist.tutorials.T04.Proofs.HostReadPoint
open private cellAt from bench.dist.tutorials.T04.Proofs.Completed
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns

/-- In adjacent positions a delivery and a host segment share neither
program order nor a matching synchronization event. Chronology by itself
does not give an edge in the signed HB relation. -/
private theorem unordered {P} (l : Launch P) (h : History) (p : Addr) {i a t start b rs ws}
    (src : h[i]? = some (.delivered a t start)) (dst : h[i+1]? = some (.segment b rs ws)) :
    ¬ HB l h p i (i+1) := by
  intro hb
  cases hb with
  | tail prev last =>
    obtain ⟨_,_,_,_,lt,_⟩ := last
    have first := HB.lt prev
    omega
  | single edge =>
    obtain ⟨x,y,ex,ey,_,po|round|issue|sync|count|m6|quiet⟩ := edge
    all_goals rw [src] at ex; rw [dst] at ey; cases ex; cases ey
    · obtain ⟨_,e,_⟩ := po; cases e
    · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,bad,_⟩ := round
      simp [src,Occurrence.event?] at bad
    · obtain ⟨_,_,_,eq⟩ := issue; cases eq
    · obtain ⟨_,_,_,_,_,eq,_⟩ := sync; cases eq
    · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,bad,_⟩ := count
      simp [dst,Occurrence.event?] at bad
    · obtain ⟨_,_,_,_,bad,_⟩ := m6.target
      simp [dst,Occurrence.event?] at bad
    · obtain ⟨_,_,_,_,bad,_⟩ := quiet.target
      simp [dst,Occurrence.event?] at bad

theorem adjacent_race {P} (l : Launch P) (h : History) (p : Addr) {i a t start b rs ws}
    (delivery : h[i]? = some (.delivered a t start)) (read_ : h[i+1]? = some (.segment b rs ws))
    (word : p ∈ t.dst) (footprint : p ∈ rs) : DataRace l h := by
  refine ⟨i,i+1,_,_,p,.store,.load,.plain,.plain,by omega,delivery,read_,?_,footprint,Or.inl rfl,?_,
    unordered l h p delivery read_⟩
  · change (_,_,_) ∈ (Event.complete t).accesses
    simp [Event.accesses,word]
  · simp [Mode.AtomicFor]

/-- The last two occurrences fix the exact conflicting address and actors. -/
private theorem suffix_race {P} (l : Launch P) (pre : History) (p : Addr)
    (a b : Agent) (t : Transfer) (start : Nat) (ws : Set Addr) (word : p ∈ t.dst) :
    DataRace l (pre ++ [.delivered a t start, .segment b {p} ws]) := by
  apply adjacent_race (i := pre.length) (a := a) (t := t) (start := start)
    (b := b) (rs := {p}) (ws := ws) l _ p _ _ word (Set.mem_singleton _)
  · rw [List.getElem?_append_right (Nat.le_refl _)]
    simp
  · rw [List.getElem?_append_right (Nat.le_succ _)]
    simp

private theorem available {d w init cs} {s : Config Nat} {p : Addr}
    (run : Run (SignalBeforeDelivery.launch d w) ((SignalBeforeDelivery.launch d w).initial init) cs s)
    (off : ∀ o ∈ s.pending, p ∉ o.transfer.dst) : ¬ InFlight s.trace p := by
  rintro ⟨t,positive,mem⟩
  have zero : s.pending.countP (fun o => decide (o.transfer = t)) = 0 := by
    refine List.countP_eq_zero.mpr ?_
    intro o ho
    simp only [decide_eq_true_eq]
    intro eq; exact off o ho (eq ▸ mem)
  have balance := runBalance run t (by simp [balanced,Launch.initial,Machine.trace])
  simp only [balanced,zero,Nat.add_zero] at balance
  change _ < _ - _ at positive
  omega

private theorem host_history {w p m f} (read_ : step (hostLaunch w p) (attach w p m) (.agent proxy) f) :
    f.history = m.history ++ [.segment proxy {p} {observation}] := by
  cases read_ with
  | segment atPC code _ _ _ => subst code; rfl
  | fire atPC _ _ => rw [pc] at atPC; cases atPC

set_option maxHeartbeats 2000000 in
/-- After the no-quiet peer EQ2, the engine actually delivers the selected
payload. The next signed proxy step records its value. The same data word
has an unordered conflicting store/load pair in this reachable history. -/
theorem no_quiet_race (d : Bool) (w : CellWrites) (init : DistState) (i : Fin 2) :
    let l := SignalBeforeDelivery.launch d w
    let p := cellAt d Bool.false Bool.true i
    l.reach = .global ∧ ∃ cs mid copied final, Run l (l.initial init) cs mid ∧
      mid.history.getLast? = some (.issued reader poll) ∧
      step l mid (.delivery 5) copied ∧
      step (hostLaunch w p) (attach w p copied.toMachine) (.agent proxy) final ∧
      final.mem.cell observation = init.cell (cellAt d Bool.false Bool.false i) ∧
      final.history = mid.history ++ [.delivered writer (dataPut d) 5, .segment proxy {p} {observation}] ∧
      DataRace (hostLaunch w p) final.history := by
  dsimp only
  let mid := returned d w init
  obtain ⟨_,barriers⟩ := fenceTurn d w init
  have past := append barriers (append (announceTurn d w init) (waitTurn d w init))
  obtain ⟨s,delivery,history,queue,_⟩ := deliverNextRecorded d w init
  have run := append past (.cons delivery (.nil _))
  let p := cellAt d Bool.false Bool.true i
  have away : ¬ InFlight s.trace p := available run fun o ho => by
    rw [queue o ho]; cases d <;> fin_cases i <;> decide
  have slot : ¬ InFlight s.trace observation := available run fun o ho => by rw [queue o ho]; decide
  have visible : AccessibleAt (hostLaunch w p).symm proxy p := ⟨trivial,Or.inl rfl⟩
  obtain ⟨f,read_,_⟩ := can_observe w p s.toMachine visible away slot
  have finalHistory := (host_history read_).trans (congrArg (· ++ _) history)
  have p0 : p ∈ (dataPut d).dst := by cases d <;> fin_cases i <;> decide
  have joined : (writer,.initiate (dataPut d)) ∈ s.trace := by
    change _ ∈ s.history.filterMap _
    rw [history]
    cases d <;> simp [returned,announced,secondReturn,secondArrival,fenced,firstReturn,firstArrival,
      localStep,beforeFence,snapshot,opening,fired,Launch.initial,Occurrence.event?,issue]
  have end_ : f.history = mid.history ++ [.delivered writer (dataPut d) 5, .segment proxy {p} {observation}] := by
    simpa only [List.append_assoc] using finalHistory
  refine ⟨rfl,_,mid,s,f,past,?_,delivery,read_,?_,end_,?_⟩
  · cases d <;> rfl
  · exact after_issue Bool.false i rfl run joined read_
  · rw [end_]
    exact suffix_race _ _ _ _ _ _ _ _ p0

#axiomsClean no_quiet_race
#print_trust_assumptions no_quiet_race
end VeriTile.Bench.T04.HostRace
