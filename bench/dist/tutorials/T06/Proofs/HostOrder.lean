import bench.dist.tutorials.T06.Proofs.LocalReduction

namespace VeriTile.Bench.T06.HostOrder
open VeriTile.Triton VeriTile.Dist LocalReduction WorldBarrier
open private everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private fields appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-- The iteration-one host copy at T06:360 moves a cell from the local
rs_per_node slice to the same rank's own p2p slot. -/
def localCopy (w : CellWrites) (r : Fin 4) (s : DistState) :=
  w.put s (ownSlot r) (s.cell (partialSlot r (node r)))

private theorem own_ne_destination (r q : Fin 4) : ownSlot r ≠ dstOf q := by
  fin_cases r <;> fin_cases q <;> decide
private theorem reduction_ne_p2p (r q : Fin 4) : partialSlot r (node r) ≠ dstOf q := by
  fin_cases r <;> fin_cases q <;> decide
private theorem transfer_ne_own (r q : Fin 4) : srcOf q ≠ ownSlot r := by
  fin_cases r <;> fin_cases q <;> decide

/-- The copy does not change any K12 source at initiation, whichever PE
issues that transfer. -/
theorem source_preserved (w : CellWrites) (r q : Fin 4) (s : DistState) :
    (localCopy w r s).cell (srcOf q) = s.cell (srcOf q) :=
  w.read_other _ _ _ _ (transfer_ne_own r q)

private theorem commute_copy (w : CellWrites) (r q : Fin 4) (mem : DistState) (word : MemCell) :
    localCopy w r (w.put mem (dstOf q) word) = w.put (localCopy w r mem) (dstOf q) word := by
  unfold localCopy
  rw [w.read_other _ _ _ _ (reduction_ne_p2p r q)]
  exact w.commute _ _ _ _ _ (Ne.symm (own_ne_destination r q))

/-- For any pending K12 in an actual reachable prefix, its recorded
snapshot survives the host copy. Applying its actual S4 memory delivery
before or after that copy gives the same complete physical memory state.
This is a memory commutation. It does not reorder entries in the source
stream history or provide an interleaving of the native K11 CTAs. -/
theorem pending_copy_commutes {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    {o : Outstanding} (pending : o ∈ f.pending) (r : Fin 4) (old : Nat) :
    ∃ q : Fin 4, o.transfer = transfer q ∧
      o.values = some [(localCopy w r init).cell (srcOf q)] ∧
      let bump : Bump := ⟨.delivered (issuer q),.add,1,.shmem .release⟩
      localCopy w r (deliverMemory w f.toMachine o bump old) =
        deliverMemory w {f.toMachine with mem := localCopy w r f.mem} o bump old := by
  obtain ⟨_,captures,_⟩ := everyPayload run
  obtain ⟨q,tr,snap⟩ := captures o pending
  refine ⟨q,tr,by rw [source_preserved,snap],?_⟩
  simp [deliverMemory,bumpMem,snap,tr,(fields q).2.1,commute_copy]

private theorem copied_fire {w : CellWrites} {s : Machine} {a e mem p v} (r : Fin 4)
    (src : SourceEvent a e)
    (fire : Fire (launch Bool.true w) s ⟨a,e,.noValue⟩ mem p v) :
    Fire (launch Bool.true w) {s with mem := localCopy w r s.mem}
      ⟨a,e,.noValue⟩ (localCopy w r mem) p v := by
  cases src with
  | initiate q _ =>
    cases fire with
    | initiate _ _ sizes =>
      have same : (transfer q).src.map (localCopy w r s.mem).cell = (transfer q).src.map s.mem.cell := by
        simp [(fields q).1,source_preserved]
      simpa only [same] using
        (Fire.initiate (l := launch Bool.true w) (s := {s with mem := localCopy w r s.mem}) a (transfer q) sizes)
  | acquire q k _ =>
    cases fire with
    | wait _ _ _ _ _ n read enabled => exact .wait _ _ _ _ _ n read enabled
  | leave q _ =>
    cases fire with
    | wait _ _ _ _ _ n read enabled => exact .wait _ _ _ _ _ n read enabled
  | arrive q _ =>
    cases fire with
    | bump _ _ old read => exact .bump _ _ old read

/-- Hoist the rank's T06:360 local copy across any scheduler step of a
reachable, joined K12/barrier phase. It transforms the physical memory and
preserves the issued events, transfer snapshots, program counters and choice. -/
theorem localCopy_step {w : CellWrites} {init : DistState} {pre s t ch}
    (reachable : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
    (one : step (launch Bool.true w) s ch t) (r : Fin 4) :
    step (launch Bool.true w) {s with mem := localCopy w r s.mem} ch {t with mem := localCopy w r t.mem} := by
  cases one with
  | @segment a pc seg mem atPC code own access success =>
    subst seg
    have equal : s.mem = mem := Option.some.inj success
    subst mem
    exact step.segment (s := {s with mem := localCopy w r s.mem}) atPC rfl own access rfl
  | @fire a h xs k f vs atPC own grp =>
    obtain ⟨e,src,rfl,rfl⟩ := waiting_own_event reachable atPC
    cases grp with
    | cons access free ordered fired rest =>
      cases rest
      exact .fire atPC own (.cons access free ordered (copied_fire r src fired) (.nil _))
  | @deliver pre' post o b old pending bound count ordered disjoint access free =>
    obtain ⟨q,tr,_,pair⟩ := pending_copy_commutes reachable (show o ∈ s.pending by simp [pending]) r old
    obtain rfl : b = ⟨.delivered (issuer q),.add,1,.shmem .release⟩ :=
      Option.some.inj (bound.symm.trans (tr ▸ (fields q).2.2.2))
    change step _ _ _ { s with
      mem := localCopy w r (deliverMemory w s.toMachine o ⟨.delivered (issuer q),.add,1,.shmem .release⟩ old)
      pending := pre' ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }
    rw [pair]
    exact step.deliver (s := {s with mem := localCopy w r s.mem}) pending bound count ordered disjoint access free

/-- A host copy can move across an entire suffix from any reachable joined
phase state, with the same schedule and the local copy applied to its exact
final configuration. This includes unfinished runs with pending transfers. -/
theorem localCopy_run {w : CellWrites} {init : DistState} {pre s t cs}
    (reachable : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
    (run : Run (launch Bool.true w) s cs t) (r : Fin 4) :
    Run (launch Bool.true w) {s with mem := localCopy w r s.mem} cs {t with mem := localCopy w r t.mem} := by
  induction run generalizing pre with
  | nil => exact .nil _
  | cons one _ ih =>
    exact .cons (localCopy_step reachable one r) (ih (appendRun reachable (.cons one (.nil _))))

/-- Apply the hoist to the complete four-rank phase, preserving the four
physical destinations and all four GE4 returns on the same schedule. -/
theorem localCopy_complete_world (w : CellWrites) (init : DistState) (r : Fin 4) :
    ∃ cs f, Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f ∧ Complete f ∧
      Run (launch Bool.true w) ((launch Bool.true w).initial (localCopy w r init)) cs
        {f with mem := localCopy w r f.mem} ∧
      (∀ q : Fin 4, (localCopy w r f.mem).cell (dstOf q) = init.cell (srcOf q)) ∧
      (∀ q : Fin 4, (f.history[53+2*q.val]? >>= Occurrence.event?) = some (proxy q,waitAll)) := by
  obtain ⟨cs,f,run,done_,words,_,waits,_⟩ := complete_world w init
  refine ⟨cs,f,run,done_,localCopy_run (.nil _) run r,fun q => ?_,waits⟩
  exact (w.read_other _ _ _ _ (Ne.symm (own_ne_destination r q))).trans (words q)

#axiomsClean localCopy_step
#axiomsClean localCopy_run
#axiomsClean localCopy_complete_world
#print_trust_assumptions localCopy_run

/-- An alias with the destination breaks the hoist. Two distinct values
written at the same physical address are observable in the opposite orders. -/
theorem alias_breaks_order (w : CellWrites) (s : DistState) :
    let d := dstOf 1
    let a := MemCell.of .nat (3 : Nat)
    let b := MemCell.of .nat (7 : Nat)
    w.put (w.put s d a) d b ≠ w.put (w.put s d b) d a := by
  dsimp only
  intro eq
  have h := congrArg (fun m : DistState => m.cell (dstOf 1)) eq
  simp only [w.read_same] at h
  have hv := congrArg (fun c : MemCell => c.readAs .nat) h
  exact (by decide : (some 7 : Option Nat) ≠ some 3) hv

open private putRun from bench.dist.tutorials.T06.Proofs.BarrierSweep

private theorem pending_at_delivery {l : Launch Nat} {s f : Config Nat} {ticket : Nat}
    (h : step l s (.delivery ticket) f) : ∃ o, o ∈ s.pending := by
  cases h with
  | @deliver pre post o b old eq _ _ _ _ _ _ => exact ⟨o,by rw [eq]; simp⟩

/-- The nonempty-pending premise is reachable after opening and issuing
PE1's actual K12 and before its peer delivery. -/
theorem pending_example (w : CellWrites) (init : DistState) :
    ∃ f o, Run (launch Bool.true w) ((launch Bool.true w).initial init)
        [.agent (issuer 1),.agent (issuer 1)] f ∧ o ∈ f.pending := by
  let s := (launch Bool.true w).initial init
  obtain h := putRun w init s 1 ⟨[],.nil _⟩ rfl (by rfl)
  cases h with
  | cons opened rest =>
    cases rest with
    | cons issued rest =>
      cases rest with
      | cons delivered _ =>
        obtain ⟨o,mem⟩ := pending_at_delivery delivered
        exact ⟨_,o,.cons opened (.cons issued (.nil _)),mem⟩

/-- On PE1's concrete two-step prefix the captured cross-node word is 7,
while the PE3 local copy reads and writes 3. Thus the commutation need
not rely on coincident words. -/
theorem nonzero_prefix (w : CellWrites) :
    let seven := FP.round .bf16 .ieeeValue 7
    let three := FP.round .bf16 .ieeeValue 3
    let init := handoff { (DistState.single default) with numRanks := 4 } (fun _ => (seven,three))
    ∃ f o, Run (launch Bool.true w) ((launch Bool.true w).initial init)
        [.agent (issuer 1),.agent (issuer 1)] f ∧ o ∈ f.pending ∧
      (o.values.bind List.head?).bind readBF16 = some seven ∧
      readBF16 ((localCopy w 3 f.mem).cell (ownSlot 3)) = some three := by
  dsimp only
  let base := { (DistState.single default) with numRanks := 4 }
  let init := handoff base (fun _ => (FP.round .bf16 .ieeeValue 7,FP.round .bf16 .ieeeValue 3))
  obtain ⟨f,o,run,waiting⟩ := pending_example w init
  obtain ⟨framed,captures,_⟩ := everyPayload run
  obtain ⟨q,_,snapshot⟩ := captures o waiting
  refine ⟨f,o,run,waiting,?_,?_⟩
  · rw [snapshot]
    exact (source_slots base _ q).1
  · rw [localCopy,w.read_same,framed _ (reduction_ne_p2p 3)]
    change readBF16 (bf16Payload (FP.round .bf16 .ieeeValue 3)) = _
    exact read_written_word _

#axiomsClean nonzero_prefix

/-- The public host registration supplies the stream and source-site
projection. The caller's preexisting action stays in this exported trace. -/
def submitted (r : Fin 4) : List (Nat × String × Nat) :=
  (call Bool.true r).history.flatMap fun step =>
    step.submitted.map fun (stream,action) => (stream.id,action.site,action.occurrence)

private def showAddr (p : Addr) : String :=
  match p.space with
  | .global r => s!"{p.region.name}/{r}/{p.offset}"
  | _ => "other-space"
private def addr (r : Rank) (name : RegionName) (at_ : Nat) : Addr := ⟨.global r,name,at_⟩

/-- Expand the scalar rows that the registered source timeline groups into
one scatter action. Public physical placement, local-grid and K12 definitions
supply the operands used for comparison with the executed Python host. -/
def operands (r : Fin 4) (tma : Bool) : List (List String) := Id.run do
  let mut calls := []
  for n in List.finRange 2 do
    let t := target r n
    for i in List.finRange 2 do
      let remote : Fin 2 := ⟨((localRank r).val+i.val+1)%2,Nat.mod_lt _ (by decide)⟩
      let placed := (scatterCopy (fun _ _ => FP.Value.zero .bf16) r t remote).1
      calls := calls ++ [["copy",showAddr (addr r "input" (rankAt t remote).val),showAddr placed]]
    calls := calls ++ [["reduce",showAddr (addr r "scatter" (2*t.val)),showAddr (partialSlot r t),
      toString (localRank r).val,toString (localGrid tma n),
      if tma then (if n.val = 0 then "256x128" else "256x64") else "32768",
      if tma then (if n.val = 0 then "8" else "4") else "32"]]
    if n.val = 0 then
      calls := calls ++ [["put",showAddr (srcOf r),showAddr (dstOf r),"2"]]
    else
      calls := calls ++ [["copy",showAddr (partialSlot r (node r)),showAddr (ownSlot r)]]
  return calls ++ [["reduce",showAddr (addr r "p2p" 0),showAddr (addr r "output" 0),
    toString (node r).val,if tma then "1" else "16",if tma then "256x64" else "32768",
    if tma then "4" else "32"],["fill",showAddr (addr r "signal" 0),"8","0"]]

def exportedPlan : String :=
  (Lean.toJson ((List.finRange 4).map fun r =>
    (submitted r,operands r Bool.false,operands r Bool.true))).compress

#axiomsClean pending_example
#axiomsClean alias_breaks_order
#axiomsClean pending_copy_commutes
#print_trust_assumptions pending_copy_commutes
end VeriTile.Bench.T06.HostOrder
