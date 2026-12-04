import bench.dist.tutorials.T06.Proofs.SignedOutputs
import bench.dist.tutorials.T06.Proofs.HostOrder

namespace VeriTile.Bench.T06.SerialK12
open VeriTile.Dist VeriTile.Triton VeriTile.Interp LocalReduction WorldBarrier
open VeriTile.Bench.T05.BF16 VeriTile.Tests.T05Pilot
open private finishedPut putRun taken parked appendRun copyRank endState end_complete read_payload read_outside observedGE
  from bench.dist.tutorials.T06.Proofs.BarrierSweep

def early (x : Inputs) (s : DistState) : DistState :=
  (List.finRange 4).foldl (fun m r => m.putCell (partialSlot r (target r 0)) (bf16Payload (expected x r 0))) s

def lateRank (w : CellWrites) (x : Inputs) (r : Fin 4) (s : DistState) :=
  HostOrder.localCopy w r (w.put s (partialSlot r (node r)) (bf16Payload (expected x r 1)))

def late (w : CellWrites) (x : Inputs) (s : DistState) :=
  (List.finRange 4).foldl (fun m r => lateRank w x r m) s

private theorem host_ne_src (r q : Fin 4) : partialSlot r (node r) ≠ srcOf q := by
  fin_cases r <;> fin_cases q <;> decide
private theorem host_ne_dst (r q : Fin 4) : partialSlot r (node r) ≠ dstOf q := by
  fin_cases r <;> fin_cases q <;> decide
private theorem own_ne_dst (r q : Fin 4) : ownSlot r ≠ dstOf q := by
  fin_cases r <;> fin_cases q <;> decide
private theorem own_ne_src (r q : Fin 4) : ownSlot r ≠ srcOf q := by
  fin_cases r <;> fin_cases q <;> decide

private theorem commute_one (w : CellWrites) (x : Inputs) (r q : Fin 4) (m : DistState) :
    lateRank w x r (copyRank w m q) = copyRank w (lateRank w x r m) q := by
  simp only [lateRank,HostOrder.localCopy,w.read_same,copyRank]
  rw [w.read_other _ _ _ _ (Ne.symm (own_ne_src r q)),w.read_other _ _ _ _ (Ne.symm (host_ne_src r q))]
  rw [w.commute _ _ _ _ _ (Ne.symm (host_ne_dst r q))]
  rw [w.commute _ _ _ _ _ (Ne.symm (own_ne_dst r q))]

private theorem commute_late (w : CellWrites) (x : Inputs) (q : Fin 4) (m : DistState) :
    late w x (copyRank w m q) = copyRank w (late w x m) q := by
  change lateRank w x 3 (lateRank w x 2 (lateRank w x 1 (lateRank w x 0 _))) =
    copyRank w (lateRank w x 3 (lateRank w x 2 (lateRank w x 1 (lateRank w x 0 m)))) q
  simp only [commute_one]

private def after (w : CellWrites) (s : DistState) : Config Nat :=
  finishedPut w (finishedPut w (finishedPut w (finishedPut w ((launch Bool.true w).initial s) 0) 1) 2) 3

def puts : List Choice := (List.finRange 4).flatMap fun (r : Fin 4) => [.agent (issuer r),.agent (issuer r),.delivery (3*r.val+1)]

set_option maxRecDepth 15000 in
private theorem all_puts (w : CellWrites) (s : DistState) :
    Run (launch Bool.true w) ((launch Bool.true w).initial s) puts (after w s) := by
  let l := launch Bool.true w
  let a := l.initial s
  have pa := putRun w s a 0 ⟨[],.nil _⟩ rfl (by rfl)
  let b := finishedPut w a 0
  have pb := putRun w s b 1 ⟨_,pa⟩ rfl (by rfl)
  let c := finishedPut w b 1
  have pc := putRun w s c 2 (taken ⟨_,pa⟩ pb) rfl (by rfl)
  let d := finishedPut w c 2
  have pd := putRun w s d 3 (taken (taken ⟨_,pa⟩ pb) pc) rfl (by rfl)
  exact appendRun pa (appendRun pb (appendRun pc pd))

set_option maxRecDepth 15000 in
private theorem commute_cut (w : CellWrites) (x : Inputs) (s : DistState) :
    { after w s with mem := late w x (after w s).mem } = after w (late w x s) := by
  let applyCopies (m : DistState) (rs : List (Fin 4)) := rs.foldl (fun v (q : Fin 4) => copyRank w v q.val) m
  have commute (rs : List (Fin 4)) (m : DistState) :
      late w x (applyCopies m rs) = applyCopies (late w x m) rs := by
    induction rs generalizing m with
    | nil => rfl
    | cons q qs ih =>
      exact (ih (copyRank w m q)).trans (congrArg (fun u => applyCopies u qs) (commute_late w x q m))
  exact congrArg (fun m : DistState => { after w s with mem := m }) (commute [0,1,2,3] s)


open private Turn Turn.put Turn.acquire Turn.arrive Turn.leave Turn.finishPut Turn.finishProxy Turn.advance
  checked outcome ps sweep replayFrom sweep_ok from bench.dist.tutorials.T06.Proofs.BarrierSweep

set_option maxRecDepth 40000 in
set_option maxHeartbeats 3200000 in
private theorem finalWaits (w : CellWrites) (s : DistState) :
    ∃ xs, Run (launch Bool.true w) (after w s) xs (endState w s) := by
  let tail := ps.flatMap (fun r => ps.map (Turn.acquire r) ++ [Turn.arrive r]) ++
    ps.map Turn.leave ++ ps.map Turn.finishPut ++ ps.map Turn.finishProxy
  let front := ps.map Turn.put
  have eqS : sweep = front ++ tail := by simp only [sweep,front,tail,List.append_assoc]
  have splitOk (ts us : List Turn) (c : Config Nat) (ok : checked w c (ts ++ us)) :
      checked w (outcome w c ts) us := by
    induction ts generalizing c with
    | nil => exact ok
    | cons t ts ih => exact ih (Turn.advance w c t) (Bool.and_eq_true_iff.mp ok).2
  have safe := sweep_ok w s
  rw [eqS] at safe
  have good := splitOk front tail _ safe
  have forward : outcome w ((launch Bool.true w).initial s) front = after w s := rfl
  rw [forward] at good
  obtain ⟨⟨xs,run⟩,_⟩ := replayFrom w s (after w s) tail ⟨_,all_puts w s⟩ rfl good
  refine ⟨xs,?_⟩
  have eqF : endState w s = outcome w (after w s) tail := by
    unfold endState; rw [eqS]; simp only [outcome,List.foldl_append]; rfl
  rw [eqF]
  exact run

private theorem physical_scatter (w : CellWrites) (x : Inputs) (s : DistState) (p : Addr)
    (hp : p.region.name = "scatter") : (after w (early x s)).mem.cell p = s.cell p := by
  have ne₁ (r : Fin 4) : p ≠ dstOf r := fun eq => (by decide : "scatter" ≠ "p2p")
    (hp.symm.trans (congrArg (fun a : Addr => a.region.name) eq))
  have ne₂ (r : Fin 4) : p ≠ partialSlot r (target r 0) := fun eq => (by decide : "scatter" ≠ "rs_per_node")
    (hp.symm.trans (congrArg (fun a : Addr => a.region.name) eq))
  have copy (q : Fin 4) (m : DistState) : (copyRank w m q).cell p = m.cell p :=
    w.read_other _ _ _ _ (ne₁ q)
  have e : (early x s).cell p = s.cell p := by
    change ((((s.putCell _ _).putCell _ _).putCell _ _).putCell _ _).cell _ = _
    exact (DistState.cell_putCell_ne _ (ne₂ 3) _).trans ((DistState.cell_putCell_ne _ (ne₂ 2) _).trans
      ((DistState.cell_putCell_ne _ (ne₂ 1) _).trans (DistState.cell_putCell_ne _ (ne₂ 0) _)))
  exact (copy 3 _).trans ((copy 2 _).trans ((copy 1 _).trans ((copy 0 _).trans e)))

/-- Source-ordered four-PUT prefix followed by the last local reducer stores
and local copies. Their updates preserve the saved launch cursor, history
and empty work queue, so the four real GE4 waits execute from that state. -/
theorem split (w : CellWrites) (x : Inputs) (s : DistState) :
    ∃ a cs f, Run (launch Bool.true w) ((launch Bool.true w).initial (early x s)) puts a ∧
      Run (launch Bool.true w) {a with mem := late w x a.mem} cs f ∧ Complete f ∧
      (∀ p : Addr, p.region.name = "scatter" → a.mem.cell p = s.cell p) ∧
      Run (launch Bool.true w) ((launch Bool.true w).initial (late w x (early x s))) puts {a with mem := late w x a.mem} ∧
      (∀ r : Fin 4, (f.history[53+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll)) ∧
      (∀ r : Fin 4, f.mem.cell (dstOf r) = (late w x (early x s)).cell (srcOf r)) ∧
      ∀ p, (∀ r : Fin 4, p ≠ dstOf r) → f.mem.cell p = (late w x (early x s)).cell p := by
  let e := early x s
  let z := late w x e
  obtain ⟨cs,finish⟩ := finalWaits w z
  exact ⟨after w e,cs,endState w z,all_puts w e,(by rw [commute_cut]; exact finish),end_complete w z,
    physical_scatter w x s,(by rw [commute_cut]; exact all_puts w z),observedGE w z,read_payload w z,read_outside w z⟩

#axiomsClean split
#print_trust_assumptions split


private theorem late_cell (w : CellWrites) (x : Inputs) (r : Fin 4) (s : DistState) (p : Addr) :
    (lateRank w x r s).cell p =
      if p = ownSlot r ∨ p = partialSlot r (node r) then bf16Payload (expected x r 1) else s.cell p := by
  by_cases ho : p = ownSlot r
  · subst p; simp [lateRank,HostOrder.localCopy,w.read_same]
  by_cases hp : p = partialSlot r (node r)
  · subst p; simp [lateRank,HostOrder.localCopy,w.read_same,w.read_other _ _ _ _ ho]
  simp [lateRank,HostOrder.localCopy,w.read_same,ho,hp,w.read_other _ _ _ _ ho,w.read_other _ _ _ _ hp]

theorem early_cell (x : Inputs) (s : DistState) (r : Fin 4) :
    (early x s).cell (srcOf r) = bf16Payload (expected x r 0) := by
  unfold early
  change ((((s.putCell _ _).putCell _ _).putCell _ _).putCell _ _).cell _ = _
  fin_cases r <;> simp +decide [DistState.putCell,Function.update,srcOf,partialSlot,target,node]

private theorem late_source (w : CellWrites) (x : Inputs) (s : DistState) (r : Fin 4) :
    (late w x s).cell (srcOf r) = s.cell (srcOf r) := by
  change (lateRank w x 3 (lateRank w x 2 (lateRank w x 1 (lateRank w x 0 s)))).cell _ = _
  simp only [late_cell,Ne.symm (own_ne_src _ r),Ne.symm (host_ne_src _ r),or_self,if_false]

theorem late_own (w : CellWrites) (x : Inputs) (s : DistState) (r : Fin 4) :
    (late w x s).cell (ownSlot r) = bf16Payload (expected x r 1) := by
  change (lateRank w x 3 (lateRank w x 2 (lateRank w x 1 (lateRank w x 0 s)))).cell _ = _
  fin_cases r <;> simp +decide [late_cell,ownSlot,node]

theorem normalized_frame {p : Addr} (nP : p.region.name ≠ "p2p") (nR : p.region.name ≠ "rs_per_node")
    (w : CellWrites) (x : Inputs) (s : DistState) : (late w x (early x s)).cell p = s.cell p := by
  have own (q : Fin 4) : p ≠ ownSlot q := fun eq => nP (congrArg (fun a : Addr => a.region.name) eq)
  have rs (q : Fin 4) (t : Fin 2) : p ≠ partialSlot q t := fun eq => nR (congrArg (fun a : Addr => a.region.name) eq)
  change (lateRank w x 3 (lateRank w x 2 (lateRank w x 1 (lateRank w x 0 (early x s))))).cell p = _
  simp only [late_cell,own,rs,or_self,if_false]
  change ((((s.putCell _ _).putCell _ _).putCell _ _).putCell _ _).cell _ = _
  exact (DistState.cell_putCell_ne _ (rs 3 _) _).trans ((DistState.cell_putCell_ne _ (rs 2 _) _).trans
    ((DistState.cell_putCell_ne _ (rs 1 _) _).trans (DistState.cell_putCell_ne _ (rs 0 _) _)))

theorem final_cells {w : CellWrites} {x : Inputs} {s m : DistState}
    (delivered : ∀ r : Fin 4, m.cell (dstOf r) = (late w x (early x s)).cell (srcOf r))
    (frame : ∀ p, (∀ r : Fin 4, p ≠ dstOf r) → m.cell p = (late w x (early x s)).cell p)
    (r : Fin 4) (k : Fin 2) :
    readBF16 (m.cell (FinalFour.slot r k)) = some (SignedOutputs.nodeResult x r k) := by
  have rem (q : Fin 4) := (congrArg readBF16 ((delivered q).trans ((late_source ..).trans (early_cell ..)))).trans
    (read_written_word (expected x q 0))
  have loc (q : Fin 4) := (congrArg readBF16 ((frame _ (own_ne_dst q)).trans (late_own w x (early x s) q))).trans
    (read_written_word (expected x q 1))
  fin_cases r <;> fin_cases k <;> first
    | exact rem 0 | exact rem 1 | exact rem 2 | exact rem 3
    | exact loc 0 | exact loc 1 | exact loc 2 | exact loc 3

open private wordFrom from bench.dist.tutorials.T06.Proofs.FinalFour in
theorem final_payload {w : CellWrites} {x : Inputs} {s m : DistState}
    (delivered : ∀ r : Fin 4, m.cell (dstOf r) = (late w x (early x s)).cell (srcOf r))
    (frame : ∀ p, (∀ r : Fin 4, p ≠ dstOf r) → m.cell p = (late w x (early x s)).cell p)
    (tma : Bool) (r : Fin 4) :
    FinalFour.payload tma r m = some (SignedOutputs.result x r) := by
  simp only [FinalFour.payload,wordFrom,final_cells delivered frame]
  exact SignedOutputs.final_fold tma _ _

#axiomsClean final_payload
end VeriTile.Bench.T06.SerialK12
