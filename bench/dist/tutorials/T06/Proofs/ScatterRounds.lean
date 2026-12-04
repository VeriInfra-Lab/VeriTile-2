import bench.dist.tutorials.T06.Proofs.SourceWords
import bench.dist.tutorials.T06.Proofs.HostOrder
import bench.dist.tutorials.T06.Proofs.NativeWorld

namespace VeriTile.Bench.T06.SerialCopy
open VeriTile.Dist VeriTile.Triton VeriTile.Interp LocalReduction
open VeriTile.Bench.T05.BF16 VeriTile.Tests.T05Pilot

def input (r d : Fin 4) : Addr := ⟨.global r.val,"input",d.val⟩
def scatter (r : Fin 4) (t q : Fin 2) : Addr := ⟨.global r.val,"scatter",2*t.val+q.val⟩
def initialized (x : Inputs) (s : DistState) := ∀ r d, s.cell (input r d) = bf16Payload (x r d)
def flagsZero (s : DistState) := ∀ n d k, (s.cell (NativeWorld.flag n d k)).readAs .nat = some 0

/-- One scalar host copy reads its sender's physical input. -/
def copy (iter : Fin 2) (r : Fin 4) (i : Fin 2) (s : DistState) : DistState :=
  let d : Fin 2 := ⟨((localRank r).val+i.val+1)%2,Nat.mod_lt _ (by decide)⟩
  let t := target r iter
  s.putCell (scatter (rankAt (node r) d) t (localRank r)) (s.cell (input r (rankAt t d)))

open private showAddr from bench.dist.tutorials.T06.Proofs.HostOrder in
/-- The source-swizzled transfer in the pinned host replay has exactly these
physical operands, in the recorded order, for either reducer dispatch. -/
theorem host_operands (r : Fin 4) (iter i : Fin 2) (tma : Bool) (s : DistState) :
    let dstLocal : Fin 2 := ⟨((localRank r).val+i.val+1)%2,Nat.mod_lt _ (by decide)⟩
    let src := input r (rankAt (target r iter) dstLocal)
    let dst := scatter (rankAt (node r) dstLocal) (target r iter) (localRank r)
    copy iter r i s = s.putCell dst (s.cell src) ∧
    (HostOrder.operands r tma)[4*iter.val+i.val]? = some ["copy",showAddr src,showAddr dst] := by
  fin_cases r <;> fin_cases iter <;> fin_cases i <;> cases tma <;> exact ⟨rfl,rfl⟩

#axiomsClean host_operands

def scatterAll (iter : Fin 2) (s : DistState) : DistState :=
  (List.finRange 4).foldl (fun m r => copy iter r 1 (copy iter r 0 m)) s

def placedIn (x : Inputs) (iter : Fin 2) (s : DistState) := ∀ (r : Fin 4) (q : Fin 2),
  s.cell (scatter r (target r iter) q) = bf16Payload (x (rankAt (node r) q) (rankAt (target r iter) (localRank r)))

private theorem copy_frame {p : Addr} (out : p.region.name ≠ "scatter") (iter : Fin 2) (r : Fin 4) (i : Fin 2) (s : DistState) :
    (copy iter r i s).cell p = s.cell p := by
  simp only [copy,DistState.putCell]
  apply Function.update_of_ne
  intro eq
  exact out (congrArg (fun a : Addr => a.region.name) eq)

private theorem scatter_frame {p : Addr} (out : p.region.name ≠ "scatter") (iter : Fin 2) (s : DistState) :
    (scatterAll iter s).cell p = s.cell p := by
  change (copy iter 3 1 (copy iter 3 0 (copy iter 2 1 (copy iter 2 0
    (copy iter 1 1 (copy iter 1 0 (copy iter 0 1 (copy iter 0 0 s)))))))).cell p = s.cell p
  simp only [copy_frame out]

private theorem scatter_init {x s} (h : initialized x s) (i : Fin 2) : initialized x (scatterAll i s) :=
  fun r d => (scatter_frame (by change "input" ≠ "scatter"; decide) i s).trans (h r d)

private theorem scatter_zero {s} (h : flagsZero s) (i : Fin 2) : flagsZero (scatterAll i s) := by
  intro n d k
  rw [scatter_frame (by change "flag" ≠ "scatter"; decide : (NativeWorld.flag n d k).region.name ≠ "scatter")]
  exact h n d k

private theorem copy_read (iter : Fin 2) (r : Fin 4) (i : Fin 2) (s : DistState) (p : Addr) :
    (copy iter r i s).cell p =
      if p = scatter (rankAt (node r) ⟨((localRank r).val+i.val+1)%2,Nat.mod_lt _ (by decide)⟩) (target r iter) (localRank r)
      then s.cell (input r (rankAt (target r iter) ⟨((localRank r).val+i.val+1)%2,Nat.mod_lt _ (by decide)⟩)) else s.cell p := by
  simp [copy,DistState.putCell,Function.update_apply]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 6000000 in
theorem scatter_places {x s} (h : initialized x s) (iter : Fin 2) : placedIn x iter (scatterAll iter s) := by
  intro r q
  change (copy iter 3 1 (copy iter 3 0 (copy iter 2 1 (copy iter 2 0
    (copy iter 1 1 (copy iter 1 0 (copy iter 0 1 (copy iter 0 0 s)))))))).cell _ = _
  have src := h (rankAt (node r) q) (rankAt (target r iter) (localRank r))
  fin_cases iter <;> fin_cases r <;> fin_cases q <;>
    simp +decide [copy_read,scatter,input,node,rankAt,target,localRank] <;> exact src

structure Single (n : Fin 2) (w : CellWrites) (s : DistState) (cs : List Choice) (f : Config Nat) : Prop where
  run : Run (@NativeBank.bankLaunch ⟨n⟩ 1 w) ((@NativeBank.bankLaunch ⟨n⟩ 1 w).initial s) cs f
  complete : Complete f
  history : f.history = @NativeBank.fullHistory ⟨n⟩
  zero : ∀ d k, (f.mem.cell (NativeWorld.flag n d k)).readAs .nat = some 0
  frame : ∀ p, (∀ d k, NativeWorld.flag n d k ≠ p) → f.mem.cell p = s.cell p

private theorem once (n : Fin 2) (w : CellWrites) (s : DistState) (z : flagsZero s) :
    ∃ cs f, Single n w s cs f := by
  obtain ⟨cs,f,a,b,c,d,e⟩ := @NativeBank.single_invocation ⟨n⟩ w s (z n)
  exact ⟨cs,f,a,b,c,d,e⟩

private theorem Single.framed {n w s cs f} (one : Single n w s cs f) {p : Addr}
    (outside : p.region.name ≠ "flag") : f.mem.cell p = s.cell p :=
  one.frame p (fun _ _ eq => outside ((congrArg (fun a : Addr => a.region.name) eq).symm))

private theorem Single.allZero {n w s cs f} (one : Single n w s cs f) (z : flagsZero s) : flagsZero f.mem := by
  intro t d k
  by_cases same : n = t
  · subst t; exact one.zero d k
  · rw [one.frame _ (fun i j => NativeWorld.disjoint same i j d k)]
    exact z t d k

structure Round (iter : Fin 2) (w : CellWrites) (s : DistState) (f : Config Nat) : Prop where
  runs : ∃ c d g, Single 0 w (scatterAll iter s) c g ∧ Single 1 w g.mem d f

theorem Round.outside {i w s f} (round : Round i w s f) (p : Addr)
    (nf : p.region.name ≠ "flag") (ns : p.region.name ≠ "scatter") : f.mem.cell p = s.cell p := by
  obtain ⟨_,_,_,a,b⟩ := round.runs
  exact (b.framed nf).trans ((a.framed nf).trans (scatter_frame ns i s))

theorem one_round (iter : Fin 2) (w : CellWrites) (s : DistState) (x : Inputs)
    (h : initialized x s) (z : flagsZero s) :
    ∃ f, Round iter w s f ∧ placedIn x iter f.mem ∧ initialized x f.mem ∧ flagsZero f.mem := by
  have zs := scatter_zero z iter
  obtain ⟨c,g,one⟩ := once 0 w _ zs
  obtain ⟨d,f,two⟩ := once 1 w _ (one.allZero zs)
  refine ⟨f,⟨c,d,g,one,two⟩,?_,?_,two.allZero (one.allZero zs)⟩
  · intro r q
    exact (two.framed (by change "scatter" ≠ "flag"; decide)).trans ((one.framed (by change "scatter" ≠ "flag"; decide)).trans (scatter_places h iter r q))
  · intro r q
    exact (two.framed (by change "input" ≠ "flag"; decide)).trans ((one.framed (by change "input" ≠ "flag"; decide)).trans (scatter_init h iter r q))


private theorem put_self (s : DistState) (p : Addr) : s.putCell p (s.cell p) = s := by
  change {s with cell := Function.update s.cell p (s.cell p)} = s
  rw [Function.update_eq_self]

/-- The existing adapter's two placements are identities when it receives
the actual returned bank memory. No independent scatter state is supplied. -/
theorem adapter_identity {x i m} (h : placedIn x i m) (r : Fin 4) : placed x r (target r i) m = m := by
  have h0 := h r 0
  have h1 := h r 1
  have equalAt (p : Addr) (v : MemCell) (hv : m.cell p = v) : m.putCell p v = m := by
    rw [← hv,put_self]
  fin_cases r <;> fin_cases i <;>
    exact (congrArg (fun st : DistState => st.putCell _ _) (equalAt _ _ h0)).trans (equalAt _ _ h1)

/-- Both actual quotation branches read from the physical post-CAS state,
including the returned snapshot at arbitrary indices outside the two copied words. -/
theorem source_on_return {x i m} (h : placedIn x i m) (tma : Bool) (r : Fin 4) :
    ((∀ k : Nat, ((kernelState x r (target r i) m (localGrid tma i) 0).read "scatter" k).read .bf16 =
      readBF16 (m.cell ⟨.global r.val,"scatter",2*(target r i).val+k⟩))) ∧
    localWords tma x r i m = some (expected x r i,FP.round .bf16 .ieeeValue 19) := by
  refine ⟨?_,source_words tma x r i m⟩
  intro k
  let s := kernelState x r (target r i) m (localGrid tma i) 0
  have base : s.read "scatter" k = s.init "scatter" k := Std.HashMap.getD_empty
  change (s.read "scatter" k).read .bf16 = _
  rw [base]
  change readBF16 ((placed x r (target r i) m).cell _) = _
  rw [adapter_identity h r]

#axiomsClean source_on_return
#print_trust_assumptions source_on_return
#axiomsClean one_round

private theorem second_separate (s : DistState) (r : Fin 4) (q : Fin 2) :
    (scatterAll 1 s).cell (scatter r (target r 0) q) = s.cell (scatter r (target r 0) q) := by
  change (copy 1 3 1 (copy 1 3 0 (copy 1 2 1 (copy 1 2 0
    (copy 1 1 1 (copy 1 1 0 (copy 1 0 1 (copy 1 0 0 s)))))))).cell _ = _
  fin_cases r <;> fin_cases q <;> simp +decide [copy_read,scatter,node,target]

private theorem Round.keeps_previous {w s f} (two : Round 1 w s f) {x} (p : placedIn x 0 s) :
    placedIn x 0 f.mem := by
  obtain ⟨_,_,_,a,b⟩ := two.runs
  intro r q
  exact (b.framed (by change "scatter" ≠ "flag"; decide)).trans
    ((a.framed (by change "scatter" ≠ "flag"; decide)).trans ((second_separate ..).trans (p r q)))

/-- The main stream can finish both native calls before the reduction stream next executes.
The two scatter slices never alias. All eight actual reducer inputs then come directly
from the final CAS state, with the same physical flags reset in each call. -/
theorem two_rounds (w : CellWrites) (s : DistState) (x : Inputs)
    (h : initialized x s) (z : flagsZero s) :
    ∃ a b, Round 0 w s a ∧ Round 1 w a.mem b ∧ flagsZero b.mem ∧
      (∀ i : Fin 2, placedIn x i b.mem) ∧
      (∀ (tma : Bool) (r : Fin 4) (i : Fin 2), placed x r (target r i) b.mem = b.mem ∧
        localWords tma x r i b.mem = some (expected x r i,FP.round .bf16 .ieeeValue 19)) := by
  obtain ⟨a,ra,p0,ha,za⟩ := one_round 0 w s x h z
  obtain ⟨b,rb,p1,_,zb⟩ := one_round 1 w a.mem x ha za
  have pp : ∀ i : Fin 2, placedIn x i b.mem := by
    intro i; fin_cases i
    · exact rb.keeps_previous p0
    · exact p1
  exact ⟨a,b,ra,rb,zb,pp,fun t r i => ⟨adapter_identity (pp i) r,(source_on_return (pp i) t r).2⟩⟩

#axiomsClean two_rounds
end VeriTile.Bench.T06.SerialCopy
