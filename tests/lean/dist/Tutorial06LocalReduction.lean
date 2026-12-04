import bench.dist.tutorials.T06.Proofs.SourceWords

namespace VeriTile.Tests.T06LocalReduction
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T06
open VeriTile.Bench.T06.LocalReduction VeriTile.Bench.T06.WorldBarrier

-- The two descriptor widths happen to give the same single-cell result.
-- Check the real dispatch as well as its observable value.
example (r : Fin 4) : localBody Bool.true r 0 =
    VeriTile.Bench.T05.ringAt.mirror "scatter" "output" 1 1 (localRank r).val 2 256 128 := rfl
example (r : Fin 4) : localBody Bool.true r 1 =
    VeriTile.Bench.T05.ringAt.mirror "scatter" "output" 1 1 (localRank r).val 2 256 64 := rfl
#guard localGrid Bool.false 0 == 15 && localGrid Bool.false 1 == 16

-- Every source PE and destination row contributes. PE1's two output words
-- are distinct so a wrong source slice or an early local copy is observable.
private def inputs (s d : Fin 4) : VeriTile.Bench.T05.BF16.Word :=
  FP.round .bf16 .ieeeValue ((s.val+1)*(d.val+1) : Nat)
private def initial := { (DistState.single default) with numRanks := 4 }
private def values : Fin 4 → Nat × Nat := ![(9,3),(12,6),(7,21),(14,28)]

private def checkHost (tma : Bool) : Bool := Id.run do
  let some tbl := runLocal tma inputs initial | return Bool.false
  let mem := handoff initial tbl
  return (List.finRange 4).all fun r =>
    let pair := values r
    ((readBF16 (mem.cell (srcOf r))).bind FP.Value.toRat? == some (pair.1 : Rat)) &&
    ((readBF16 (mem.cell (ownSlot r))).bind FP.Value.toRat? == some (pair.2 : Rat))

#guard checkHost Bool.true
#guard checkHost Bool.false

private def checkMasks (tma : Bool) : Bool :=
  (List.finRange 2).all fun n =>
    (List.range (localGrid tma n)).all fun pid => Id.run do
      let some (out,sentinel) := localWordsAt tma inputs 1 n initial pid | return Bool.false
      return (sentinel.toRat? == some 19) &&
        (out.toRat? == some (if pid != 0 then 19 else if n.val == 0 then 12 else 6))

#guard checkMasks Bool.true
#guard checkMasks Bool.false

-- Addition of two BF16 words can hide a reversed starting rank. Observe the
-- real flat CTA's register after execution on every PE and in both rounds.
private def flatBeginRanks (iteration : Fin 2) : Option (List Int) :=
  (List.finRange 4).mapM fun r => do
    let s := kernelState inputs r (target r iteration) initial (localGrid Bool.false iteration) 0
    let f ← VeriTile.Interp.interp (VeriTile.Interp.FPValue.partialAlgebra .bf16)
      (localBody Bool.false r iteration) s
    let v ← f.getReg .int [] "begin_idx"
    return v PUnit.unit

#guard flatBeginRanks 0 == some [0,1,0,1]
#guard flatBeginRanks 1 == some [0,1,0,1]

example (w : CellWrites) {tma table} (host : runLocal tma inputs initial = some table)
    {sched f} (run : Run (launch Bool.true w) ((launch Bool.true w).initial (handoff initial table)) sched f)
    (ret : Complete f) :
    localRow tma inputs 1 initial = some (table 1) ∧
    readBF16 (f.mem.cell pe3Remote) = some (table 1).1 ∧
    readBF16 (f.mem.cell pe3Local) = some (table 3).2 :=
  ⟨row_of_run host 1,(completed_handoff _ _ _ run ret 1).1,(completed_handoff _ _ _ run ret 3).2⟩

-- Arbitrary inputs enter the four-PE switch and fire every recorded GE4.
-- No successful-reduction or precomputed-partial hypothesis is needed.
example (raw : Inputs) (tma : Bool) (w : CellWrites) (init : DistState) :
    let table : Partials := fun r => (expected raw r 0,expected raw r 1)
    ∃ cs f, Run (launch Bool.true w) ((launch Bool.true w).initial (handoff init table)) cs f ∧
      Complete f ∧ (∀ r : Fin 4, readBF16 (f.mem.cell (dstOf r)) = some (expected raw r 0) ∧
        readBF16 (f.mem.cell (ownSlot r)) = some (expected raw r 1)) ∧
      ∀ r : Fin 4, (f.history[53+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll) := by
  obtain ⟨cs,f,run,ret,words,waits⟩ := computed_complete init w (runLocal_expected tma raw init)
  exact ⟨cs,f,run,ret,fun r => (words r).2,waits⟩

end VeriTile.Tests.T06LocalReduction
