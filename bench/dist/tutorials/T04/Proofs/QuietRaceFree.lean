import bench.dist.tutorials.T04.Proofs.QuietHost

namespace VeriTile.Bench.T04.QuietRaceFree
open VeriTile.Dist VeriTile.Triton SignalBeforeDelivery HostReadPoint
open QuietHost (issuerQuiet)

private def idle (a : Agent) := Occurrence.segment a ∅ ∅
private def sent (x : Emission) := Occurrence.issued writer x
private def packetDone (d h : Bool) : Occurrence :=
  if h then .delivered writer headerPut 7 else .delivered writer (dataPut d) 5
private def pre (d : Bool) : History :=
  [idle writer,sent arrive,idle writer,sent (atPhase 1),idle writer,sent (issue (dataPut d))] ++
  (if d then [idle writer,sent (issue headerPut)] else []) ++ [idle writer,sent fence]

private def packets (d : Bool) := [packetDone d Bool.false] ++ (if d then [packetDone d Bool.true] else [])
/-- Canonical communication prefix through the last engine delivery, before the issuer quiet. -/
def beforeQuiet (d : Bool) : History := pre d ++ packets d
private def rest (d : Bool) := ((List.range 511).map (fun i => sent (issuerQuiet d (i+1))))
private def exitEvents (p : Addr) : History :=
  [idle writer,sent arrive,idle writer,sent (atPhase 2),idle writer,sent notify,idle proxy,
   .issued proxy poll,.segment proxy {p} {observation}]
/-- The concrete two-rank prefix, including both the issuing thread's quiet and the 511
other callers, the exit barrier, the actual peer wait and the physical host read. -/
def history (d : Bool) (p : Addr) : History :=
  pre d ++ (packets d ++ (sent (issuerQuiet d 0) :: (rest d ++ exitEvents p)))

private theorem indexed {xs ys : History} {i : Nat} {x : Occurrence}
    (at_ : ys[i]? = some x) : (xs ++ ys)[xs.length+i]? = some x := by
  rw [List.getElem?_append_right (by omega)]; simpa using at_

private theorem po {P} {l : Launch P} {hist : History} {p : Addr} {a i j} {x y : Occurrence}
    (xat : hist[i]? = some x) (yat : hist[j]? = some y) (lt : i < j)
    (xa : x.program? = some a) (ya : y.program? = some a) : HB l hist p i j :=
  .single ⟨x,y,xat,yat,lt,Or.inl ⟨a,xa,ya⟩⟩

private theorem quiet_edge {P} (l : Launch P) (global : l.reach = .global)
    (d h : Bool) (active : h = Bool.true → d = Bool.true) (p a : Addr) :
    HB l (history d p) a ((pre d).length + (if h then 1 else 0)) ((pre d).length + (packets d).length) := by
  apply CountingEdge.hb
  let t := if h then headerPut else dataPut d
  refine ⟨writer,.complete t,(issuerQuiet d 0).actor,.delivered writer,1,.shmem .release,.ge,
    (if d then 2 else 1),.shmem .acquire,?_,?_,?_,?_,Or.inl rfl,by simp [Counter.IsBarrier],?_,
    ⟨rfl,rfl,Or.inl global⟩⟩
  · cases h <;> cases d <;> simp_all [packets]
  · change ((history d p)[_]? >>= Occurrence.event?) = _
    have which : (history d p)[(pre d).length + (if h then 1 else 0)]? = some (packetDone d h) := by
      apply indexed
      cases h <;> cases d <;> simp_all [packets]
    rw [which]; cases h <;> rfl
  · cases h <;> cases d <;> rfl
  · have which : (history d p)[(pre d).length+(packets d).length]? = some (sent (issuerQuiet d 0)) := by
      apply indexed
      rw [List.getElem?_append_right (Nat.le_refl _)]; simp
    rw [which]; rfl
  · intro k x lo hi got
    cases d <;> cases h <;> simp_all [pre,packets] <;> try omega
    have atK : k = 11 := by omega
    subst k
    change some (packetDone Bool.true Bool.true) = some x at got
    cases got
    simp [packetDone,Occurrence.onlyAddsTo,Event.onlyAddsTo,headerPut]

private theorem suffix_at (d : Bool) (p : Addr) {i : Nat} {x : Occurrence}
    (at_ : (exitEvents p)[i]? = some x) :
    (history d p)[(pre d).length+(packets d).length+1+(rest d).length+i]? = some x := by
  unfold history
  rw [List.getElem?_append_right (by omega), List.getElem?_append_right (by omega)]
  have eq : (pre d).length + (packets d).length + 1 + (rest d).length + i - (pre d).length - (packets d).length =
    ((rest d).length+i)+1 := by omega
  rw [eq,List.getElem?_cons_succ]
  exact indexed at_

/-- At global SHMEM reach, the corresponding data or header delivery happens before the
host's actual segment occurrence in the fixture. The actual GE2 barrier is in the history.
The proof uses the issuing CTA's program order from its quiet to the elected SET. -/
private theorem chain_edges {P} (l : Launch P) (global : l.reach = .global)
    (d h : Bool) (active : h = Bool.true → d = Bool.true) (p a : Addr) :
    let e := (pre d).length+(packets d).length+1+(rest d).length
    HB l (history d p) a ((pre d).length + (if h then 1 else 0)) (e+5) ∧
    HB l (history d p) a (e+5) (e+7) ∧ HB l (history d p) a (e+7) (e+8) := by
  dsimp only
  let q := (pre d).length + (packets d).length
  let e := q+1+(rest d).length
  have atQ : (history d p)[q]? = some (sent (issuerQuiet d 0)) := by
    apply indexed
    rw [List.getElem?_append_right (Nat.le_refl _)]; simp
  have atS := suffix_at d p (i := 5) (x := sent notify) rfl
  have atE := suffix_at d p (i := 7) (x := .issued proxy poll) rfl
  have atR := suffix_at d p (i := 8) (x := .segment proxy {p} {observation}) rfl
  have beforeSet : HB l (history d p) a q (e+5) := po atQ atS (by dsimp [e]; omega) rfl rfl
  have afterEq : HB l (history d p) a (e+7) (e+8) := po atE atR (by omega) rfl rfl
  have middle : HB l (history d p) a (e+5) (e+7) := by
    apply SyncEdge.hb_of_readsFrom (c := .word flag) (m := .shmem .release)
        (rel := (writerLane,notify.event)) (acq := (readerLane,poll.event))
    · exact ⟨_,_,_,rfl,rfl,rfl,rfl,Or.inl global⟩
    · change ((history d p)[_]? >>= Occurrence.event?) = _; rw [atS]; rfl
    · change ((history d p)[_]? >>= Occurrence.event?) = _; rw [atE]; rfl
    · rfl
    · refine ⟨by omega,?_,by simp [Counter.IsBarrier]⟩
      intro k x lo hi hit
      have where_ : k = e+6 := by omega
      subst k
      rw [show (history d p)[e+6]? = some (idle proxy) from suffix_at d p (i := 6) rfl] at hit
      cases hit
      intro kind m acc writes
      cases kind <;> cases m <;> simp [idle,Occurrence.access] at acc
  exact ⟨(quiet_edge l global d h active p a).trans beforeSet,middle,afterEq⟩
#axiomsClean chain_edges
private def startExit (d : Bool) := (pre d).length+(packets d).length+1+(rest d).length
private def wherePacket (d h : Bool) := (pre d).length + (if h then 1 else 0)

private theorem idle_free {a p k m} : ¬ (idle a).access p k m := by
  cases k <;> cases m <;> simp [idle,Occurrence.access]

private theorem pre_free (d : Bool) {x p k m} (seen : x ∈ pre d) : ¬ x.access p k m := by
  cases d <;> simp [pre] at seen
  all_goals rcases seen with (rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl)
  all_goals first
    | exact idle_free
    | simp [sent,Occurrence.access,arrive,phase,issue,atPhase,fence,Event.accesses,Bump.accesses,headerPut,dataPut]

private theorem wait_free (d : Bool) (n : Nat) {p k m} : ¬ (sent (issuerQuiet d n)).access p k m := by
  simp [sent,Occurrence.access,issuerQuiet,Event.accesses]

private theorem locate (d : Bool) (p : Addr) {n x a k m}
    (at_ : (history d p)[n]? = some x) (acc : x.access a k m) :
    (∃ h : Bool, (h = Bool.true → d = Bool.true) ∧ n = wherePacket d h ∧ x = packetDone d h) ∨
      n = startExit d + 5 ∨ n = startExit d + 7 ∨ n = startExit d + 8 := by
  unfold history at at_
  by_cases early : n < (pre d).length
  · rw [List.getElem?_append_left early] at at_
    exact False.elim (pre_free d (List.mem_of_getElem? at_) acc)
  rw [List.getElem?_append_right (by omega)] at at_
  by_cases pkt : n - (pre d).length < (packets d).length
  · rw [List.getElem?_append_left pkt] at at_
    left
    have lo : (pre d).length ≤ n := by omega
    cases d <;> simp [packets,pre] at pkt
    · have : n = 8 := by simp [pre] at lo; omega
      subst n
      exact ⟨Bool.false,by decide,rfl,(Option.some.inj at_).symm⟩
    · by_cases first : n = (pre Bool.true).length
      · refine ⟨Bool.false,by decide,?_,?_⟩
        subst n; rfl
        subst n; exact (Option.some.inj at_).symm
      · have : n = 11 := by simp [pre] at lo first; omega
        subst n
        exact ⟨Bool.true,by decide,rfl,(Option.some.inj at_).symm⟩
  rw [List.getElem?_append_right (by omega)] at at_
  cases eq : n - (pre d).length - (packets d).length with
  | zero =>
    rw [eq] at at_
    cases at_; exact False.elim (wait_free d 0 acc)
  | succ t =>
    rw [eq,List.getElem?_cons_succ] at at_
    by_cases inside : t < (rest d).length
    · rw [List.getElem?_append_left inside] at at_
      obtain ⟨j,_,rfl⟩ := List.mem_map.mp (List.mem_of_getElem? at_)
      exact False.elim (wait_free d _ acc)
    rw [List.getElem?_append_right (by omega)] at at_
    have size := (List.getElem?_eq_some_iff.mp at_).1
    change _ < 9 at size
    have pos : n = startExit d + (t - (rest d).length) := by unfold startExit; omega
    generalize e : t - (rest d).length = v at at_ size pos
    interval_cases v <;> cases at_
    all_goals first | omega | exact False.elim (idle_free acc) |
      simp [sent,Occurrence.access,arrive,phase,atPhase,Event.accesses,Bump.accesses] at acc

private theorem disjoint_packets {x k m k' m'} (first : (packetDone Bool.true Bool.false).access x k m)
    (other : (packetDone Bool.true Bool.true).access x k' m') : False := by
  simp [packetDone,dataPut,headerPut,Occurrence.access,Event.accesses,Bump.accesses] at first other
  rcases first with h|h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;>
    simp [addr] at other

set_option maxHeartbeats 800000 in
set_option maxRecDepth 8192 in
/-- Every conflict in this staged two-rank history is ordered. Data and header use distinct
regions, while delivery, source publication, peer observation and the host read form an HB chain. -/
theorem history_no_race {P} (l : Launch P) (global : l.reach = .global) (d : Bool) (p : Addr) :
    ¬ DataRace l (history d p) := by
  rintro ⟨i,j,x,y,a,k,v,m,t,ij,xi,yj,ax,ay,_,_,noHB⟩
  have ran := locate d p xi ax
  have later := locate d p yj ay
  have before (h : Bool) (active : h = Bool.true → d = Bool.true) := chain_edges l global d h active p a
  change ∀ h (active : h = Bool.true → d = Bool.true),
    HB l (history d p) a (wherePacket d h) (startExit d+5) ∧
    HB l (history d p) a (startExit d+5) (startExit d+7) ∧
    HB l (history d p) a (startExit d+7) (startExit d+8) at before
  have flagEdges := (before Bool.false (fun e => by cases e)).2
  have pktLt (z : Bool) : wherePacket d z < startExit d + 5 := by
    unfold wherePacket startExit; cases z <;> simp <;> omega
  rcases ran with ⟨h,active,rfl,rfl⟩|rfl|rfl|rfl <;>
    rcases later with ⟨h',active',rfl,rfl⟩|rfl|rfl|rfl
  · cases d <;> cases h <;> cases h' <;> simp_all only [wherePacket, Bool.false_eq_true,
      forall_const, if_false, if_true, Nat.add_zero, Nat.lt_irrefl, implies_true] <;> try omega
    exact disjoint_packets ax ay
  · exact noHB (before h active).1
  · exact noHB ((before h active).1.trans flagEdges.1)
  · exact noHB (((before h active).1.trans flagEdges.1).trans flagEdges.2)
  · have := pktLt h'; omega
  · omega
  · exact noHB flagEdges.1
  · exact noHB (flagEdges.1.trans flagEdges.2)
  · have := pktLt h'; omega
  · omega
  · omega
  · exact noHB flagEdges.2
  · have := pktLt h'; omega
  · omega
  · omega
  · omega

#axiomsClean history_no_race

/-- Append the entire actual group to the preserved machine history, followed by the four
segment/Fire pairs and the host segment that writes the private observation slot. -/
theorem history_parts (d : Bool) (p : Addr) :
    history d p = beforeQuiet d ++ ((QuietHost.quiets d).map (Occurrence.issued writer)) ++
      [.segment writer ∅ ∅,.issued writer arrive,.segment writer ∅ ∅,.issued writer (atPhase 2),
       .segment writer ∅ ∅,.issued writer notify,.segment proxy ∅ ∅,.issued proxy poll,
       .segment proxy {p} {observation}] := by
  simp [history,beforeQuiet,QuietHost.quiets,List.append_assoc,List.map_map,Function.comp_def,
    rest,exitEvents,idle,sent]

#print_trust_assumptions history_no_race
end VeriTile.Bench.T04.QuietRaceFree
