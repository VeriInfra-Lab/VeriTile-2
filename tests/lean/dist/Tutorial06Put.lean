-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/06-inter-node-reduce-scatter.py:211,246-261,340-374
-- Licence: MIT
-- Changes: transcribed to Lean; specialize one physical K12 transfer after successful context construction
import VeriTile.Dist.Exec

namespace VeriTile.Tests.T06Put
open VeriTile.Dist
open VeriTile.Triton (MemCell)

/-- K12 lines 246–260. Offsets count whole elements. Its byte count is
`cells * elem_size`. The last iteration uses the host-local copy instead. -/
def k12 (rank world localSize offset cells : Nat) : Transfer :=
  let node := rank / localSize
  let remote := (offset + 1 + node) % (world / localSize)
  let peer := rank % localSize + remote * localSize
  let actor := Agent.cta ⟨rank, [0]⟩
  ⟨(List.range cells).map (fun i => ⟨.global rank, "rs_per_node", remote*cells+i⟩),
   (List.range cells).map (fun i => ⟨.global peer, "p2p", node*cells+i⟩),
   false, some ⟨.delivered actor, .add, 1, .shmem .release⟩⟩

/-- Four ranks on two nodes. The two elements are transmitted to the same
local rank on the other node, from that node's slice into the sender's slice. -/
theorem twoCellRoute :
    (k12 1 4 2 0 2).src = [⟨.global 1,"rs_per_node",2⟩, ⟨.global 1,"rs_per_node",3⟩] ∧
    (k12 1 4 2 0 2).dst = [⟨.global 3,"p2p",0⟩, ⟨.global 3,"p2p",1⟩] :=
  ⟨rfl,rfl⟩

/-- At nonzero offset a three-node route skips node 1 and reaches PE 5. -/
example : (k12 1 6 2 1 1).src = [⟨.global 1,"rs_per_node",2⟩] ∧
    (k12 1 6 2 1 1).dst = [⟨.global 5,"p2p",0⟩] := ⟨rfl, rfl⟩

def actor : Agent := .cta ⟨1,[0]⟩
def src : Addr := ⟨.global 1,"rs_per_node",1⟩
def dst : Addr := ⟨.global 3,"p2p",0⟩
private def x : Emission := ⟨actor,.initiate (k12 1 4 2 0 1),.noValue⟩
private def idle (a : Agent) : Segment := ⟨a,some,fun _ => ∅,fun _ => ∅⟩

/-- This client starts from the context and symmetric buffers the constructor
would return on success. In the modeled two-node, two-local-rank geometry, the
pinned constructor raises on ranks 2 and 3 (T06:202), so no run of the unmodified
entry satisfies this precondition. The one CTA at rank 1 (num_p2p_sms = 1,
T06:211) issues the put and the engine delivers to rank 3. The executor uses
those ranks as address labels; the example's single-state seed is sufficient. -/
def launch (w : CellWrites) : Launch Bool where
  program a := ⟨fun _ => idle a, fun done _ => if done then .finish else .emitGroup x [] (fun _ => true)⟩
  start a := if a = actor then some false else none
  symm := fun _ => true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

private def opening (w : CellWrites) (s : DistState) : Config Bool :=
  { (launch w).initial s with
    history := [.segment actor ∅ ∅]
    pc := Function.update ((launch w).initial s).pc actor (some (.waiting x [] (fun _ => true))) }

private def issued (w : CellWrites) (s : DistState) : Config Bool :=
  { opening w s with
    history := [.segment actor ∅ ∅,.issued actor x]
    pending := [⟨actor,k12 1 4 2 0 1,1,some [s.cell src]⟩]
    pc := Function.update (opening w s).pc actor (some (.ready true)) }

private theorem issue (w : CellWrites) (s : DistState) :
    Run (launch w) ((launch w).initial s) [.agent actor,.agent actor] (issued w s) := by
  apply Run.cons (t := opening w s)
  · exact .segment (pc := false) (by simp [Launch.initial,launch]) rfl rfl (by simp [launch,idle]) rfl
  apply Run.cons (t := issued w s) _ (.nil _)
  apply step.fire (a := actor) (h := x) (t := []) (k := fun _ => true)
    (final := (issued w s).toMachine) (values := [none]) (by simp [opening])
  · intro y h; simp at h; subst y; decide
  apply FireGroup.cons
  · intro kind p m h
    change (kind,p,m) ∈ [(.load,src,.plain)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩
  · intro _ p _ _
    simp [opening, Machine.trace, Occurrence.event?, InFlight, Transfer.pending]
  · rintro (⟨o,mem,_⟩ | ⟨_,o,mem,_⟩) <;> simp [opening,Launch.initial] at mem
  · exact Fire.initiate _ _ rfl
  · exact .nil _

private theorem deliver (w : CellWrites) (s : DistState) :
    ∃ f, step (launch w) (issued w s) (.delivery 1) f ∧
      f.mem.cell dst = s.cell src ∧
      (∀ p, p ≠ dst → f.mem.cell p = s.cell p) ∧
      f.history = (issued w s).history ++ [.delivered actor (k12 1 4 2 0 1) 1] ∧
      f.pending = [] := by
  refine ⟨_, step.deliver (l := launch w) (s := issued w s)
    (pre := []) (post := []) (o := ⟨actor,k12 1 4 2 0 1,1,some [s.cell src]⟩)
    (b := ⟨.delivered actor,.add,1,.shmem .release⟩) (old := 0) rfl rfl ?_ ?_ ?_ ?_ ?_,
          w.read_same _ _ _, fun p apart => w.read_other _ _ _ _ apart, rfl, rfl⟩
  · intro _; rfl
  · simp
  · intro p impossible; cases impossible
  · intro kind p m h
    change (kind,p,m) ∈ [(.store,dst,.plain)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inr rfl⟩
  · simp

/-- The same reachable prefix leaves the peer untouched until scheduled delivery.
Arbitrary distinct values distinguish the physical states. The completion changes
exactly the destination and records the original initiation position. -/
theorem blockingPutDelivery (w : CellWrites) (s : DistState)
    (different : s.cell src ≠ s.cell dst) :
    ∃ mid final, Run (launch w) ((launch w).initial s) [.agent actor,.agent actor] mid ∧
      mid.mem.cell dst = s.cell dst ∧ step (launch w) mid (.delivery 1) final ∧
      final.mem.cell dst = s.cell src ∧ final.mem.cell dst ≠ mid.mem.cell dst ∧
      (∀ p, p ≠ dst → final.mem.cell p = s.cell p) ∧
      final.history = mid.history ++ [.delivered actor (k12 1 4 2 0 1) 1] ∧
      final.pending = [] := by
  obtain ⟨f,delivery,word,frame,log,empty⟩ := deliver w s
  exact ⟨_,f,issue w s,rfl,delivery,word,word ▸ different,frame,log,empty⟩

/-- A real-valued payload of 7 replaces peer sentinel 19 only at delivery. -/
theorem sevenReplacesNineteen (w : CellWrites) :
    ∃ start mid final,
      Run (launch w) ((launch w).initial start) [.agent actor,.agent actor] mid ∧
      mid.mem.cell dst = .of .real 19 ∧ step (launch w) mid (.delivery 1) final ∧
      final.mem.cell dst = .of .real 7 := by
  let start := ((DistState.single default).putCell dst (.of .real 19)).putCell src (.of .real 7)
  have hs : start.cell src = .of .real 7 := DistState.cell_putCell _ _ _
  have hd : start.cell dst = .of .real 19 := by
    rw [DistState.cell_putCell_ne _ (show dst ≠ src by decide), DistState.cell_putCell]
  have apart : start.cell src ≠ start.cell dst := by
    rw [hs,hd]
    intro h
    have values := congrArg (fun c : MemCell => c.readAs .real) h
    norm_num at values
  obtain ⟨mid,final,path,old,delivery,newWord,_⟩ := blockingPutDelivery w start apart
  exact ⟨start,mid,final,path,old.trans hd,delivery,newWord.trans hs⟩

/-- While this put is pending, the executor rejects an issued load of its
destination even though the physical cell still carries its sentinel. The
pilot's eventual no-barrier race needs a different reachable order. -/
theorem pendingPeerLoadBlocked (w : CellWrites) (s : DistState) (reader : Agent) :
    ∃ mid, Run (launch w) ((launch w).initial s) [.agent actor,.agent actor] mid ∧
      InFlight mid.trace dst ∧
      ∀ f vs, ¬ FireGroup (launch w) reader mid.toMachine
        [⟨reader,.access .load dst .plain,.noValue⟩] f vs := by
  have flight : InFlight (issued w s).trace dst := by
    refine ⟨k12 1 4 2 0 1, ?_, by decide⟩
    change 0 < (k12 1 4 2 0 1).pending [(actor,x.event)]
    decide
  refine ⟨issued w s,issue w s,flight,?_⟩
  intro f vs group
  cases group with
  | cons _ available _ _ _ =>
    exact available .load dst .plain (by simp [Event.accesses]) flight

#print axioms pendingPeerLoadBlocked
#print axioms sevenReplacesNineteen
#print axioms twoCellRoute
#print axioms blockingPutDelivery
end VeriTile.Tests.T06Put
