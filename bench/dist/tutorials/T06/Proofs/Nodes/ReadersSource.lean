import bench.dist.tutorials.T06.Proofs.Nodes.Geometry
import bench.dist.tutorials.T06.Proofs.WholeGrid

/-! K14's prologue and scatter are independent of N. Reuse FlatShard for those
pieces, and prove the two ranges against the reflected program with N splits. -/
namespace VeriTile.Bench.T06.Nodes.Flat
open VeriTile.Triton VeriTile.Interp VeriTile.Bench.T05.BF16 VeriTile.Tests.T05Pilot
open private get_same get_other read_set run_append from bench.dist.tutorials.T05.Proofs.WordLoop
open private senderAt ranked_senders from bench.dist.tutorials.T05.Proofs.WordOutput
open private M S sh I getBody msk lane plusOpt wordBinary store_run count start from bench.dist.tutorials.T06.Proofs.FlatShard
set_option maxHeartbeats 2500000
set_option maxRecDepth 20000
set_option linter.unusedSimpArgs false
variable {N : Nat}

private def stmts (N : Nat) : List QStmt := let .mk _ _ code := FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" N 32768; code
private def body (N : Nat) := (stmts N)[3]?.toList.flatMap getBody
private def inside (N : Nat) := (body N)[4]?.toList.flatMap getBody

private theorem active_mask (s n i : Nat) (q : Int) :
    (s : Int)*q + 32768*(n : Int) + (i : Int) < (s : Int)*(q+1) ↔ 32768*n+i<s := by
  rw [Int.mul_add, Int.mul_one, Int.add_assoc, Int.add_lt_add_iff_left]
  exact_mod_cast Iff.rfl

private theorem seed_run (s : S) (beg : Fin N) (size n : Nat)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int))) :
    ∃ t seed, run M ((body N).take 4) s = some t ∧ t.getReg .bf16 sh "accum" = some seed ∧
      (∀ i, msk size n i = Bool.true → seed i = lane s (size*(senderAt beg 0).val+32768*n+i.1.val)) ∧
      t.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
      t.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)) ∧
      t.getReg .int [] "n" = some (fun _ => (n : Int)) ∧
      t.getReg .bool sh "mask" = some (msk size n) ∧ t.read = s.read := by
  simp [body,stmts,getBody,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
    Interp.numeric,Interp.numericEq,(Nat.zero_lt_of_lt beg.isLt).ne',Interp.numericLt,get_same,get_other,read_set,el,b,k,FP.Structural.bop,sh,lane]
  constructor
  · intro i on
    simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,IntegerExpr.sameShape,msk,senderAt] at *
    intro live
    rw [if_neg (show ¬ (beg.val : Int) + 1 < 0 by omega)]
    simp only [FP.Structural.integralFloorDiv, ← Int.emod_def]
    rw [if_pos ((active_mask ..).2 live)]
    congr 2

  · funext i
    simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,IntegerExpr.sameShape,msk]
    exact active_mask ..

private theorem add_run (s : S) (beg : Fin N) (size n z : Nat) (seed : I → Option Word)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int)))
    (one : s.getReg .nat [] "i" = some (fun _ => z))
    (mask : s.getReg .bool sh "mask" = some (msk size n))
    (reg : s.getReg .bf16 sh "accum" = some seed) :
    ∃ t acc, run M (inside N) s = some t ∧ t.getReg .bf16 sh "accum" = some acc ∧
      (∀ i, msk size n i = Bool.true → acc i = plusOpt (seed i) (lane s (size*(senderAt beg z).val+32768*n+i.1.val))) ∧
      t.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
      t.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)) ∧
      t.getReg .int [] "n" = some (fun _ => (n : Int)) ∧
      t.getReg .bool sh "mask" = some (msk size n) ∧ t.read = s.read := by
  simp [inside,body,stmts,getBody,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
    Interp.numeric,Interp.numericEq,(Nat.zero_lt_of_lt beg.isLt).ne',Interp.numericLt,get_same,get_other,read_set,el,b,k,one,mask,reg,FP.Structural.bop,sh,lane]
  intro i on
  rw [wordBinary]
  simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,IntegerExpr.sameShape,msk,senderAt] at *

  intro live
  rw [if_pos live, if_neg (show ¬ (z : Int) + beg.val + 1 < 0 by omega)]
  simp only [FP.Structural.integralFloorDiv, ← Int.emod_def]
  congr 3

private def foldAt (s : S) (beg : Fin N) (size j k len : Nat) (a : Option Word) : Option Word :=
  ((List.range' k len).map (fun z => lane s (size*(senderAt beg z).val+j))).foldl plusOpt a

/-- The inner range starts after the seed and visits the remaining node slices in ring order. -/
private theorem inner (s : S) (beg : Fin N) (size n z len : Nat) (seed : I → Option Word)
    (bound : z+len=N)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int)))
    (mask : s.getReg .bool sh "mask" = some (msk size n))
    (reg : s.getReg .bf16 sh "accum" = some seed) :
    ∃ t acc, Interp.range M "i" z N 1 (inside N) s = some t ∧ t.getReg .bf16 sh "accum" = some acc ∧
      (∀ i, msk size n i = Bool.true → acc i = foldAt s beg size (32768*n+i.1.val) z len (seed i)) ∧
      t.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
      t.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)) ∧
      t.getReg .int [] "n" = some (fun _ => (n : Int)) ∧
      t.getReg .bool sh "mask" = some (msk size n) ∧ t.read = s.read := by
  induction len generalizing z s seed with
  | zero =>
    refine ⟨s,seed,?_,reg,fun _ _ => rfl,el,b,k,mask,rfl⟩
    rw [Interp.range]; simp [show ¬ z < N by omega]
  | succ len ih =>
    let v := s.setReg "i" .nat [] (fun _ => z)
    obtain ⟨u,acc,one,hacc,added,ue,ub,nval,ma,umem⟩ := add_run v beg size n z seed
      (by simpa [v,get_other] using el) (by simpa [v,get_other] using b)
      (by simpa [v,get_other] using k) (by simp [v,get_same])
      (by simpa [v,get_other] using mask) (by simpa [v,get_other] using reg)
    obtain ⟨t,out,rest,hout,sum,te,tb,tn,tm,tmem⟩ := ih u (z+1) acc (by omega) ue ub nval ma hacc
    refine ⟨t,out,?_,hout,?_,te,tb,tn,tm,tmem.trans umem⟩
    · rw [Interp.range]
      simp only [Nat.one_ne_zero, show z < N by omega, ↓reduceIte]
      change (run M (inside N) v).bind _ = _
      rw [one]
      exact rest
    · intro i on
      rw [sum i on, added i on]
      simp only [foldAt,List.range'_succ,List.map_cons,List.foldl_cons,lane,umem,v,read_set,Nat.add_assoc]

private def abi (s : S) (beg : Fin N) (size : Nat) : Prop :=
  s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
  s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int))

private def total (s : S) (beg : Fin N) (size j : Nat) :=
  foldAt s beg size j 1 (N-1) (lane s (size*(senderAt beg 0).val+j))

private theorem block (s : S) (beg : Fin N) (size n : Nat) (args : abi s beg size)
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int))) :
    ∃ f, run M (body N) s = some f ∧ abi f beg size ∧
      (∀ i : I, msk size n i = Bool.true →
        (f.read "output" (32768*n+i.1.val)).read .bf16 =
          total s beg size (32768*n+i.1.val)) ∧
      (∀ r o, (r ≠ "output" ∨ o / 32768 ≠ n ∨ size ≤ o) → f.read r o = s.read r o) := by
  obtain ⟨t,seed,first,hseed,word,hel,hb,hn,hmask,mem⟩ := seed_run s beg size n args.1 args.2 k
  obtain ⟨u,acc,ran,hacc,added,ue,ub,nval,mask,umem⟩ := inner t beg size n 1 (N-1) seed
    (by have := beg.isLt; omega) hel hb hn hmask hseed
  have it : step M (.forRange "i" 1 N 1 (inside N)) t = some u := by
    rw [step]
    exact ran
  obtain ⟨f,post,value,frame,regs⟩ := store_run u size n acc nval mask hacc
  refine ⟨f,?_,⟨?_,?_⟩,?_,?_⟩
  · change run M (((body N).take 4) ++ [.forRange "i" 1 N 1 (inside N)] ++ (body N).drop 5) s = _
    rw [List.append_assoc,run_append,first,Option.bind_some,List.singleton_append,run]
    change (step M (.forRange "i" 1 N 1 (inside N)) t).bind _ = _
    rw [it]; exact post
  · rw [regs _ _ _ (by decide)]; exact ue
  · rw [regs _ _ _ (by decide)]; exact ub
  · intro i on
    rw [value i on,added i on,word i on]
    simp only [total,foldAt,lane,mem,Nat.add_assoc]
  · intro r o guard
    rw [frame r o guard,umem]
    change t.read r o = s.read r o
    rw [mem]

/-- After starting at any point in the real grid-stride range, exactly the
remaining tiles with the CTA's residue can write the selected address. -/
private theorem grid (s : S) (beg : Fin N) (size cur : Nat) (j : Fin size)
    (args : abi s beg size) :
    ∃ f, Interp.rangeInt M "n" (cur : Int) (count size : Int) 16 (body N) s = some f ∧
      (f.read "output" j).read .bf16 =
        if cur ≤ j.val/32768 ∧ cur%16 = (j.val/32768)%16 then total s beg size j
        else (s.read "output" j).read .bf16 := by
  have lt := j.isLt
  have last : j.val/32768 < count size := by unfold count; omega
  by_cases more : cur < count size
  · let e := s.setReg "n" .int [] (fun _ => (cur : Int))
    obtain ⟨u,au,reg,hit,frame⟩ := block e beg size cur
      ⟨by simpa [e,get_other] using args.1,by simpa [e,get_other] using args.2⟩ (by simp [e,get_same])
    obtain ⟨f,rest,read⟩ := grid u beg size (cur+16) j reg
    refine ⟨f,?_,?_⟩
    · rw [Interp.rangeInt]
      simp only [Nat.reduceEqDiff,↓reduceIte,Int.ofNat_lt,more,↓reduceIte]
      change (run M (body N) e).bind _ = _
      rw [au]
      exact rest
    · have om (off : Nat) : u.read "p2p" off = s.read "p2p" off := frame _ _ (.inl (by decide))
      have same : total u beg size j = total s beg size j := by simp [total,foldAt,lane,om]
      rw [read,same]
      by_cases here : cur = j.val/32768
      · have go : ¬cur+16 ≤ j.val/32768 := by omega
        simp [go,here]
        let i : I := (⟨j.val%32768,by omega⟩,())
        have eq : 32768*cur+i.1.val = j.val := by change 32768*cur+j.val%32768=j.val; omega
        have live : msk size cur i = Bool.true := by simp [msk,eq,j.isLt]
        have atJ := hit i live
        rw [eq] at atJ
        exact atJ
      · have keep : u.read "output" j = s.read "output" j := frame _ _ (.inr (.inl (Ne.symm here)))
        rw [keep]
        by_cases residue : cur%16 = (j.val/32768)%16
        · have sameRange : cur ≤ j.val/32768 ↔ cur+16 ≤ j.val/32768 := by omega
          simp [residue,sameRange,Nat.add_mod]
        · simp [residue,Nat.add_mod]
  · refine ⟨s,?_,?_⟩
    · rw [Interp.rangeInt]
      simp [show ¬(cur : Int) < (count size : Int) by exact_mod_cast more]
    · simp [show ¬cur ≤ j.val/32768 by omega]
termination_by count size - cur



private theorem fold_words (ls : List Word) (a : Word) :
    (ls.map some).foldl plusOpt (some a) = some (ls.foldl (FP.add .ieeeValue) a) := by
  induction ls generalizing a with
  | nil => rfl
  | cons x xs ih => exact ih (FP.add .ieeeValue a x)

/-- The owner CTA in the default 16-CTA launch writes a BF16 sum with
the first physical sender as seed, followed by the remaining senders in order. -/
theorem flat_output (s : State (Option Word)) (beg : Fin N) (size : Nat) (j : Fin size)
    (id : s.pids 0 = j.val/32768%16) (gr : s.numPids 0 = 16)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (word : Fin N → Word)
    (placed : ∀ q : Fin N, (s.read "p2p" (size*q.val+j.val)).read .bf16 = some (word q)) :
    ∃ f, interp (FPValue.partialAlgebra .bf16)
        (FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" N 32768) s = some f ∧
      (f.read "output" j).read .bf16 = some (addWords ((senders beg).map word)) := by
  let pid := j.val/32768%16
  let t := ((s.setReg "num_blocks" .int [] (fun _ => (count size : Int))).setReg
       "pid" .nat [] (fun _ => pid)).setReg "npid" .nat [] (fun _ => 16)
  obtain ⟨f,result,read⟩ := grid t beg size pid j
    ⟨by simpa [t,get_other] using el,by simpa [t,get_other] using b⟩
  refine ⟨f,?_,?_⟩
  · let lp := (stmts N)[3]'(by simp [stmts,FinalRead.kernel_ring_reduce_non_tma.mirror])
    change run M ((stmts N).take 3 ++ [lp]) s = _
    have first : run M ((stmts N).take 3) s = some t := start s size pid id gr el
    rw [run_append,first,Option.bind_some]
    change run M [lp] t = _
    rw [run]
    suffices h : step M lp t = some f by rw [h]; simp [run]
    change step M (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "num_blocks") (.ref .nat [] "npid") (body N)) t = _
    simpa [step,Interp.evalOp,t,get_other,get_same] using result
  · have owned : pid ≤ j.val/32768 ∧ pid%16 = (j.val/32768)%16 := by
      dsimp [pid]; constructor <;> omega
    rw [if_pos owned] at read
    refine read.trans ?_
    rw [← ranked_senders beg]
    simp only [total,foldAt,lane,t,read_set,List.map_map,Function.comp_def,placed,List.map_cons,addWords]
    have eq : ((List.range' 1 (N-1)).map (fun k => some (word (senderAt beg k)))) =
        (((List.range' 1 (N-1)).map (fun k => word (senderAt beg k))).map some) := by simp [Function.comp_def]
    rw [eq]
    exact fold_words _ _

#axiomsClean active_mask
/--
info: Trust assumptions used by active_mask:
  none
-/
#guard_msgs in
#print_trust_assumptions active_mask

#axiomsClean seed_run
/--
info: Trust assumptions used by seed_run:
  none
-/
#guard_msgs in
#print_trust_assumptions seed_run

#axiomsClean add_run
/--
info: Trust assumptions used by add_run:
  none
-/
#guard_msgs in
#print_trust_assumptions add_run

#axiomsClean inner
/--
info: Trust assumptions used by inner:
  none
-/
#guard_msgs in
#print_trust_assumptions inner

#axiomsClean block
/--
info: Trust assumptions used by block:
  none
-/
#guard_msgs in
#print_trust_assumptions block

#axiomsClean grid
/--
info: Trust assumptions used by grid:
  none
-/
#guard_msgs in
#print_trust_assumptions grid

#axiomsClean fold_words
/--
info: Trust assumptions used by fold_words:
  none
-/
#guard_msgs in
#print_trust_assumptions fold_words

#axiomsClean flat_output
/--
info: Trust assumptions used by flat_output:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_output
end VeriTile.Bench.T06.Nodes.Flat

/-! K13 and K14 on N nodes with any number of local ranks.
Both readers address the calling rank's N packed slices. The source
receives the node number as its ring position. -/
namespace VeriTile.Bench.T06.Nodes.Readers
open VeriTile VeriTile.Interp VeriTile.Triton VeriTile.Dist
open VeriTile.Tests.T05Pilot (Coordinate tileAction tileAction_sound senders)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (offset index owner)
open VeriTile.Bench.T06.WholeGrid (numReaders paintState reader_active_or_idle)

noncomputable section
variable {N L : Nat}

open private get_same get_other run_append from bench.dist.tutorials.T05.Proofs.WordLoop
set_option maxRecDepth 25000
set_option maxHeartbeats 2000000

def slot (r : Fin (N * L)) (n : Fin N) (size j : Nat) : Addr := ⟨.global r,"p2p",n.val*size+j⟩
def output (r : Fin (N * L)) (j : Nat) : Addr := ⟨.global r,"output",j⟩

private def fromRaw (tma : Bool) (r : Fin (N * L)) (rows cols pid : Nat) (get : RegionName → Nat → Option Word) : State (Option Word) :=
  let init : State (Option Word) := {
    init := fun region k => .mk .bf16 (get region k)
    pids := fun _ => pid
    numPids := fun _ => if tma then VeriTile.Tests.T05Pilot.Whole.tiles rows cols else 16
    undef := fun d _ _ => FP.Structural.defaultValue d }
  (init.setReg "elems_per_rank" .int [] (fun _ => (rows*cols : Nat))).setReg "begin_idx" .int []
    (fun _ => ((node r).val : Int))

def sourceState (tma : Bool) (r : Fin (N * L)) (rows cols pid : Nat) (s : DistState) : State (Option Word) :=
  fromRaw tma r rows cols pid fun region k => if region = "p2p" ∧ k < N*(rows*cols) then
    readBF16 (s.cell ⟨.global r,region,k⟩) else none

def execute (tma : Bool) (r : Fin (N * L)) (rows cols pid : Nat) (s : DistState) :=
  let k := if tma then T05.ringAt.mirror "p2p" "output" rows cols (node r).val N 256 64
    else FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" N 32768
  interp (FPValue.partialAlgebra .bf16) k (sourceState tma r rows cols pid s)

theorem source_cell (tma : Bool) (r : Fin (N * L)) (rows cols pid : Nat) (s : DistState)
    (q : Fin N) (j : Fin (rows*cols)) :
    ((sourceState tma r rows cols pid s).read "p2p" (q.val*(rows*cols)+j)).read .bf16 =
      readBF16 (s.cell (slot r q (rows*cols) j)) := by
  let st := sourceState tma r rows cols pid s
  have noWrites (reg : RegionName) (k : Nat) : st.read reg k = st.init reg k := Std.HashMap.getD_empty
  change (st.read _ _).read .bf16 = _
  rw [noWrites]
  have lim : q.val*(rows*cols)+j.val < N*(rows*cols) := by
    calc
      _ < (q.val+1)*(rows*cols) := by rw [Nat.succ_mul]; exact Nat.add_lt_add_left j.isLt _
      _ ≤ _ := Nat.mul_le_mul_right _ q.isLt
  simp [st,sourceState,fromRaw,slot,FP.Structural.Cell.read,lim,State.setReg]

/-- The default TMA grid executes the actual bound 256×64 source quotation
for any valid output coordinate, including partial row and column tiles.
Only the N contributing physical inputs need be defined for this value. -/
theorem k13_output (r : Fin (N * L)) {rows cols : Nat} (u : Coordinate rows cols) (s : DistState)
    (word : Fin N → Word) (placed : ∀ q, readBF16 (s.cell (slot r q (rows*cols) (offset u))) = some (word q)) :
    ∃ f, execute Bool.true r rows cols (owner Bool.true u) s = some f ∧
      (f.read "output" (offset u)).read .bf16 = some (addWords ((senders (node r)).map word)) := by
  let st := sourceState Bool.true r rows cols (owner Bool.true u) s
  let ws (q : Fin N) (_ : Fin (N*rows) × Fin cols) := word q
  have inputs (q : Fin N) : (st.read "p2p" ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16 =
      some (ws q (finProdFinEquiv (node r,u.1),u.2)) := by
    have h := source_cell Bool.true r rows cols (owner Bool.true u) s q (index u)
    change (st.read "p2p" _).read .bf16 = some (word q)
    rw [Nat.add_mul,Nat.mul_assoc,Nat.add_assoc]
    exact h.trans (placed q)
  obtain ⟨f,ran,value⟩ := valid_output_of_placement_from (inputRegion := "p2p") (node r) u st rfl rfl ws inputs
  exact ⟨f,ran,value⟩

/-- The flat reader uses all grid-stride tiles of the owner PID and its actual final mask. -/
theorem k14_output (r : Fin (N * L)) {rows cols : Nat} (u : Coordinate rows cols) (s : DistState)
    (word : Fin N → Word) (placed : ∀ q, readBF16 (s.cell (slot r q (rows*cols) (offset u))) = some (word q)) :
    ∃ f, execute Bool.false r rows cols (owner Bool.false u) s = some f ∧
      (f.read "output" (offset u)).read .bf16 = some (addWords ((senders (node r)).map word)) := by
  let st := sourceState Bool.false r rows cols (owner Bool.false u) s
  have cell (q : Fin N) := (source_cell Bool.false r rows cols (owner Bool.false u) s q (index u)).trans (placed q)
  exact Flat.flat_output st (node r) (rows*cols) (index u) rfl rfl
    (by simp [st,sourceState,fromRaw,get_same,get_other]) (by simp [st,sourceState,fromRaw,get_same]) word
    (fun q => by rw [Nat.mul_comm (rows*cols)]; exact cell q)

open private M start count from bench.dist.tutorials.T06.Proofs.FlatShard in
open Flat in
/-- A K14 CTA beyond the tile count executes the prologue and takes
the zero-trip branch in the actual flat kernel. -/
theorem k14_idle_execute (r : Fin (N * L)) (rows cols pid : Nat) (s : DistState)
    (hidle : (rows * cols + 32767) / 32768 ≤ pid) :
    ∃ f, execute Bool.false r rows cols pid s = some f := by
  let st := sourceState Bool.false r rows cols pid s
  let size := rows * cols
  let t := ((st.setReg "num_blocks" .int [] (fun _ => (count size : Int))).setReg
    "pid" .nat [] (fun _ => pid)).setReg "npid" .nat [] (fun _ => 16)
  have hel : st.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) := by
    simp [st, size, sourceState, fromRaw, get_same, get_other]
  have startRun : Interp.run M ((stmts N).take 3) st = some t := start st size pid rfl rfl hel
  refine ⟨t, ?_⟩
  change Interp.run M ((stmts N).take 3 ++ [(stmts N)[3]'(by simp [stmts,FinalRead.kernel_ring_reduce_non_tma.mirror])]) st = some t
  rw [run_append, startRun, Option.bind_some]
  have last : Interp.step M ((stmts N)[3]'(by simp [stmts,FinalRead.kernel_ring_reduce_non_tma.mirror])) t = some t := by
    change Interp.step M (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "num_blocks") (.ref .nat [] "npid") (body N)) t = _
    have halt : ¬ (pid : Int) < (count size : Int) := by
      have : count size ≤ pid := hidle
      omega
    have done_ : Interp.rangeInt M "n" (pid : Int) (count size : Int) 16 (body N) t = some t := by
      rw [Interp.rangeInt]; simp [halt]
    simpa [Interp.step, Interp.evalOp, t, get_same, get_other] using done_
  simp [Interp.run, last]

/-- All inputs lie in the N physical slices. A default TMA descriptor may
load padding rows that belong to the next split, so this footprint includes
all N complete slices even when only one output tile is active. -/
def reads (r : Fin (N * L)) (size : Nat) : Set Addr :=
  {p | p.space = .global r ∧ p.region = "p2p" ∧ p.offset < N*size}

def writes (tma : Bool) (r : Fin (N * L)) (rows cols pid : Nat) : Set Addr :=
  {p | ∃ u : Coordinate rows cols, owner tma u = pid ∧ p = output r (offset u)}

/-- Require a BF16 value for every owned output coordinate before committing
a segment. A reader with no owned coordinates still executes its source. -/
def readerValues (tma : Bool) (r : Fin (N * L)) (rows cols pid : Nat) (s : DistState) :
    Option (Addr → MemCell) := do
  let f ← execute tma r rows cols pid s
  guard ((((List.finRange rows).flatMap fun a => (List.finRange cols).map (fun b => (a, b)))).all fun u =>
    decide (owner tma u ≠ pid) || ((f.read "output" (offset u)).read .bf16).isSome)
  return fun p => bf16Payload (((f.read "output" p.offset).read .bf16).getD (FP.Value.zero .bf16))

def actor (r : Fin (N * L)) (pid : Nat) := Agent.cta ⟨r,[pid]⟩

def segment (tma : Bool) (r : Fin (N * L)) (rows cols pid : Nat) : Segment :=
  tileAction ⟨r,[pid]⟩ (reads r (rows*cols)) (writes tma r rows cols pid) (readerValues tma r rows cols pid)

theorem segment_run_eq (tma : Bool) (r : Fin (N * L)) (rows cols pid : Nat) (s : DistState) :
    (segment tma r rows cols pid).run s =
      (readerValues tma r rows cols pid s).map (paintState s (writes tma r rows cols pid)) :=
  rfl

theorem readerValues_congr {tma : Bool} {r : Fin (N * L)} {rows cols pid : Nat} {s t : DistState}
    (agree : DistState.AgreesOn (reads r (rows * cols)) s t) :
    readerValues tma r rows cols pid s = readerValues tma r rows cols pid t := by
  have same : (fun (region : RegionName) (k : Nat) =>
      if region = "p2p" ∧ k < N*(rows*cols) then readBF16 (s.cell ⟨.global r,region,k⟩) else none) =
      (fun (region : RegionName) (k : Nat) =>
      if region = "p2p" ∧ k < N*(rows*cols) then readBF16 (t.cell ⟨.global r,region,k⟩) else none) := by
    funext reg k
    split
    next h => rw [agree _ ⟨rfl,h⟩]
    next => rfl
  have src : sourceState tma r rows cols pid s = sourceState tma r rows cols pid t :=
    congrArg (fromRaw tma r rows cols pid) same
  simp only [readerValues, execute, src]

theorem footprint (tma : Bool) (r : Fin (N * L)) (rows cols pid : Nat) :
    (segment tma r rows cols pid).FootprintSound := by
  apply tileAction_sound
  · intro p h; obtain ⟨u,_,rfl⟩ := h; exact ViewName.visible_global _ _ _ _
  · intro a b agree
    exact readerValues_congr agree

#axiomsClean source_cell
/--
info: Trust assumptions used by source_cell:
  none
-/
#guard_msgs in
#print_trust_assumptions source_cell
#axiomsClean k13_output
/--
info: Trust assumptions used by k13_output:
  none
-/
#guard_msgs in
#print_trust_assumptions k13_output
#axiomsClean k14_output
/--
info: Trust assumptions used by k14_output:
  none
-/
#guard_msgs in
#print_trust_assumptions k14_output
#axiomsClean k14_idle_execute
/--
info: Trust assumptions used by k14_idle_execute:
  none
-/
#guard_msgs in
#print_trust_assumptions k14_idle_execute
#axiomsClean segment_run_eq
/--
info: Trust assumptions used by segment_run_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_run_eq
#axiomsClean readerValues_congr
/--
info: Trust assumptions used by readerValues_congr:
  none
-/
#guard_msgs in
#print_trust_assumptions readerValues_congr
#axiomsClean footprint
/--
info: Trust assumptions used by footprint:
  none
-/
#guard_msgs in
#print_trust_assumptions footprint

end
end VeriTile.Bench.T06.Nodes.Readers
