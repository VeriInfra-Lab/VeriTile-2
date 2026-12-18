import bench.dist.tutorials.T06.Proofs.SourceWords

namespace VeriTile.Bench.T06.FlatShard
open VeriTile.Triton VeriTile.Interp VeriTile.Bench.T05.BF16
open private get_same get_other pid_set grid_set read_set run_append from bench.dist.tutorials.T05.Proofs.WordLoop
set_option maxHeartbeats 2500000
set_option maxRecDepth 20000
set_option linter.unusedSimpArgs false

private abbrev M := FPValue.partialAlgebra .bf16
private abbrev S := State (Option Word)
private abbrev sh : TileShape := [32768]
private abbrev I := TileIndex sh
private def stmts : List QStmt := let .mk _ _ code := FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768; code
private def getBody : QStmt → List QStmt
| .forRangeInt _ _ _ _ b | .forRangeDyn _ _ _ _ b | .forRange _ _ _ _ b => b
| _ => []
private def body := stmts[3]?.toList.flatMap getBody
private def inside := body[4]?.toList.flatMap getBody
private def msk (size n : Nat) (i : I) := decide (32768*n+i.1.val < size)
private def lane (s : S) (k : Nat) := (s.read "p2p" k).read .bf16
private def plusOpt (a b : Option Word) : Option Word := do return FP.add .ieeeValue (← a) (← b)
private theorem wordBinary (a b : Option Word) : M.binary none .bf16 .add a b = plusOpt a b := by
  cases a <;> cases b <;> rfl

private theorem maskOne (s n i : Nat) :
    (s : Int) + 32768*(n : Int) + (i : Int) < (s : Int)*2 ↔ 32768*n+i<s := by omega
private theorem maskZero (s n i : Nat) :
    32768*(n : Int) + (i : Int) < (s : Int) ↔ 32768*n+i<s := by omega

private theorem seed_run (s : S) (beg : Fin 2) (size n : Nat)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int))) :
    ∃ t seed, run M (body.take 4) s = some t ∧ t.getReg .bf16 sh "accum" = some seed ∧
      (∀ i, msk size n i = Bool.true → seed i = lane s (size*((beg.val+1)%2)+32768*n+i.1.val)) ∧
      t.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
      t.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)) ∧
      t.getReg .int [] "n" = some (fun _ => (n : Int)) ∧
      t.getReg .bool sh "mask" = some (msk size n) ∧ t.read = s.read := by
  fin_cases beg <;>
    simp [body,stmts,getBody,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
      Interp.numeric,Interp.numericEq,Interp.numericLt,get_same,get_other,read_set,el,b,k,FP.Structural.bop,sh,lane]
  all_goals constructor
  all_goals try intro i on
  all_goals try funext i
  all_goals simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,IntegerExpr.sameShape,
    FP.Structural.integralFloorDiv,Int.ediv,msk] at *
  all_goals first | exact maskOne .. | exact maskZero .. | skip
  all_goals intro live
  all_goals first | rw [if_pos ((maskOne ..).2 live)] | rw [if_pos ((maskZero ..).2 live)]
  all_goals congr 2

private theorem add_run (s : S) (beg : Fin 2) (size n : Nat) (seed : I → Option Word)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int)))
    (one : s.getReg .nat [] "i" = some (fun _ => 1))
    (mask : s.getReg .bool sh "mask" = some (msk size n))
    (reg : s.getReg .bf16 sh "accum" = some seed) :
    ∃ t acc, run M inside s = some t ∧ t.getReg .bf16 sh "accum" = some acc ∧
      (∀ i, msk size n i = Bool.true → acc i = plusOpt (seed i) (lane s (size*beg.val+32768*n+i.1.val))) ∧
      t.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
      t.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)) ∧
      t.getReg .int [] "n" = some (fun _ => (n : Int)) ∧
      t.getReg .bool sh "mask" = some (msk size n) ∧ t.read = s.read := by
  fin_cases beg <;>
    simp [inside,body,stmts,getBody,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
      Interp.numeric,Interp.numericEq,Interp.numericLt,get_same,get_other,read_set,el,b,k,one,mask,reg,FP.Structural.bop,sh,lane]
  all_goals intro i on
  all_goals rw [wordBinary]
  all_goals simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,IntegerExpr.sameShape,
    FP.Structural.integralFloorDiv,Int.ediv,msk] at *

  all_goals intro live; rw [if_pos live]; cases on; congr 3

private theorem scatter_at {ι : Type} (s : S) (xs : List ι) (hit : ι)
    (en : ι → Bool) (addr : ι → RegionName × Nat) (v : ι → Option Word)
    (atHit : en hit = Bool.true) (h : hit ∈ xs) (out : RegionName) (j : Nat)
    (a : addr hit = (out,j)) (uniq : ∀ i, addr i = (out,j) → i = hit) :
    ((s.scatter xs en addr (fun i _ => .mk .bf16 (v i))).read out j).read .bf16 = v hit := by
  change ((s.scatter xs en addr _).lift.mem out j).read .bf16 = _
  rw [State.lift_scatter]
  suffices go : ∀ (ls : List ι) (t : FP.Structural.State (Option Word)),
      (hit ∈ ls ∨ (t.mem out j).read .bf16 = v hit) →
      ((ls.foldl (fun u i => if en i then u.write (addr i).1 (addr i).2 (.mk .bf16 (v i)) else u) t).mem out j).read .bf16 = v hit from
    go xs _ (.inl h)
  intro ls t pre
  induction ls generalizing t with
  | nil => simpa using pre
  | cons i ls ih =>
    rw [List.foldl_cons]
    apply ih
    by_cases hi : i = hit
    · subst i
      right
      rw [if_pos atHit,a]
      change ((t.write out j _).mem out j).read .bf16 = _
      rw [FP.Structural.State.write_same]
      rfl
    · have pre' : hit ∈ ls ∨ (t.mem out j).read .bf16 = v hit := by simpa [Ne.symm hi] using pre
      rcases pre' with hi' | word
      · exact .inl hi'
      · right
        split
        · rw [FP.Structural.State.write_other]
          · exact word
          · by_cases r : out = (addr i).1
            · right; intro offset; exact hi (uniq i (Prod.ext r.symm offset.symm))
            · exact .inl r
        · exact word

private theorem scatter_regs {ι : Type} (s : S) (xs : List ι)
    (en : ι → Bool) (addr : ι → RegionName × Nat) (v : ι → Option Word) :
    (s.scatter xs en addr (fun i _ => .mk .bf16 (v i))).regs = s.regs := by
  induction xs generalizing s with
  | nil => rfl
  | cons i xs ih =>
    unfold State.scatter
    rw [List.foldl_cons]
    change (State.scatter (if en i then s.write (addr i).1 (addr i).2 (.mk .bf16 (v i)) else s) xs en addr (fun i _ => .mk .bf16 (v i))).regs = _
    rw [ih]
    split <;> rfl

private theorem store_run (s : S) (size n : Nat) (acc : I → Option Word)
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int)))
    (mask : s.getReg .bool sh "mask" = some (msk size n))
    (reg : s.getReg .bf16 sh "accum" = some acc) :
    ∃ f, run M (body.drop 5) s = some f ∧
      (∀ i : I, msk size n i = Bool.true → (f.read "output" (32768*n+i.1.val)).read .bf16 = acc i) ∧
      (∀ r o, (r ≠ "output" ∨ o / 32768 ≠ n ∨ size ≤ o) → f.read r o = s.read r o) ∧
      (∀ d sh' (name : RegName), name ≠ "out_offs" → f.getReg d sh' name = s.getReg d sh' name) := by
  simp [body,stmts,getBody,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
      Interp.numeric,Interp.numericLt,get_same,get_other,k,mask,reg,store]
  refine ⟨?_,?_,?_⟩
  · intro i tail on
    let hit : I := (i,tail)
    apply scatter_at _ _ hit (msk size n) _ acc on (TileShape.mem_allIndices sh hit)
    · simp [hit,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,sh,IntegerExpr.sameShape]
      omega
    · intro j eq
      apply Prod.ext (Fin.ext ?_) (Subsingleton.elim ..)
      change j.1.val = i.val
      have off := congrArg Prod.snd eq
      simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,sh,IntegerExpr.sameShape] at off
      omega
  · intro r o guard
    apply scatter_read_outside
    intro i _ on eq
    have region := congrArg Prod.fst eq
    have offset := congrArg Prod.snd eq
    simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,sh,IntegerExpr.sameShape] at region offset
    have bound := i.1.isLt
    simp [msk] at on
    change i.1.val < 32768 at bound
    rcases guard with h | h | h
    · exact h region.symm
    · omega
    · omega
  · intro d sh' name neq
    unfold State.getReg
    rw [scatter_regs]
    simp [State.setReg,Std.HashMap.getElem?_insert,neq,Ne.symm neq]

private def abi (s : S) (beg : Fin 2) (size : Nat) : Prop :=
  s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
  s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int))

private theorem block (s : S) (beg : Fin 2) (size n : Nat) (args : abi s beg size)
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int))) :
    ∃ f, run M body s = some f ∧ abi f beg size ∧
      (∀ i : I, msk size n i = Bool.true →
        (f.read "output" (32768*n+i.1.val)).read .bf16 =
          plusOpt (lane s (size*((beg.val+1)%2)+32768*n+i.1.val))
            (lane s (size*beg.val+32768*n+i.1.val))) ∧
      (∀ r o, (r ≠ "output" ∨ o / 32768 ≠ n ∨ size ≤ o) → f.read r o = s.read r o) := by
  obtain ⟨t,seed,first,hseed,word,hel,hb,hn,hmask,mem⟩ := seed_run s beg size n args.1 args.2 k
  let v := t.setReg "i" .nat [] (fun _ => 1)
  obtain ⟨u,acc,inner,hacc,added,ue,ub,nval,mask,umem⟩ := add_run v beg size n seed
    (by simpa [v,get_other] using hel) (by simpa [v,get_other] using hb)
    (by simpa [v,get_other] using hn) (by simp [v,get_same])
    (by simpa [v,get_other] using hmask) (by simpa [v,get_other] using hseed)
  have it : step M (.forRange "i" 1 2 1 inside) t = some u := by
    rw [step,Interp.range]; simp only [Nat.one_ne_zero, ↓reduceIte, Nat.reduceLT, Nat.reduceAdd]
    change (run M inside v).bind (fun q => Interp.range M "i" 2 2 1 inside q) = _
    rw [inner]; simp only [Option.bind_some,Interp.range,Nat.one_ne_zero,lt_self_iff_false,↓reduceIte]
  obtain ⟨f,post,value,frame,regs⟩ := store_run u size n acc nval mask hacc
  refine ⟨f,?_,⟨?_,?_⟩,?_,?_⟩
  · change run M ((body.take 4) ++ [.forRange "i" 1 2 1 inside] ++ body.drop 5) s = _
    rw [List.append_assoc,run_append,first,Option.bind_some,List.singleton_append,run]
    change (step M (.forRange "i" 1 2 1 inside) t).bind _ = _
    rw [it]; exact post
  · rw [regs _ _ _ (by decide)]; exact ue
  · rw [regs _ _ _ (by decide)]; exact ub
  · intro i on
    rw [value i on,added i on,word i on]
    unfold lane
    change plusOpt _ ((t.read "p2p" _).read .bf16) = _
    rw [mem]
  · intro r o guard
    rw [frame r o guard,umem]
    change t.read r o = s.read r o
    rw [mem]

private def count (size : Nat) := (size+32767)/32768
private def total (s : S) (beg : Fin 2) (size j : Nat) :=
  plusOpt (lane s (size*((beg.val+1)%2)+j)) (lane s (size*beg.val+j))

/-- After starting at any point in the real grid-stride range, exactly the
remaining tiles with the CTA's residue can write the selected address. -/
private theorem grid (s : S) (beg : Fin 2) (size cur : Nat) (j : Fin size)
    (args : abi s beg size) :
    ∃ f, Interp.rangeInt M "n" (cur : Int) (count size : Int) 16 body s = some f ∧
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
      change (run M body e).bind _ = _
      rw [au]
      exact rest
    · have om (off : Nat) : u.read "p2p" off = s.read "p2p" off := frame _ _ (.inl (by decide))
      have same : total u beg size j = total s beg size j := by simp [total,lane,om]
      rw [read,same]
      by_cases here : cur = j.val/32768
      · have go : ¬cur+16 ≤ j.val/32768 := by omega
        simp [go,here]
        let i : I := (⟨j.val%32768,by omega⟩,())
        have eq : 32768*cur+i.1.val = j.val := by change 32768*cur+j.val%32768=j.val; omega
        have live : msk size cur i = Bool.true := by simp [msk,eq,j.isLt]
        have atJ := hit i live
        rw [eq] at atJ
        simpa only [total,lane,e,read_set,Nat.add_assoc,eq] using atJ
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


private theorem start (s : S) (size id : Nat)
    (pid : s.pids 0 = id) (gr : s.numPids 0 = 16)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int))) :
    run M (stmts.take 3) s = some (((s.setReg "num_blocks" .int [] (fun _ => (count size : Int))).setReg
       "pid" .nat [] (fun _ => id)).setReg "npid" .nat [] (fun _ => 16)) := by
  simp [stmts,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
     Interp.numeric,Interp.numericEq,FP.Structural.bop,Interp.numericLt,get_same,get_other,pid_set,grid_set,pid,gr,el]
  congr 4

/-- The owner CTA in T06's default 16-CTA flat launch writes the rotated
two-node BF16 sum at every valid shard offset. The two inputs occupy
different physical slices of the actual p2p allocation. -/
theorem flat_output (s : State (Option Word)) (beg : Fin 2) (size : Nat) (j : Fin size)
    (id : s.pids 0 = j.val/32768%16) (gr : s.numPids 0 = 16)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (x y : Word) (hx : (s.read "p2p" (size*((beg.val+1)%2)+j.val)).read .bf16 = some x)
    (hy : (s.read "p2p" (size*beg.val+j.val)).read .bf16 = some y) :
    ∃ f, interp (FPValue.partialAlgebra .bf16)
        (FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768) s = some f ∧
      (f.read "output" j).read .bf16 = some (addWords [x,y]) := by
  let pid := j.val/32768%16
  let t := ((s.setReg "num_blocks" .int [] (fun _ => (count size : Int))).setReg
       "pid" .nat [] (fun _ => pid)).setReg "npid" .nat [] (fun _ => 16)
  obtain ⟨f,result,read⟩ := grid t beg size pid j
    ⟨by simpa [t,get_other] using el,by simpa [t,get_other] using b⟩
  refine ⟨f,?_,?_⟩
  · let lp := stmts[3]'(by decide)
    change run M (stmts.take 3 ++ [lp]) s = _
    rw [run_append,start s size pid id gr el,Option.bind_some]
    change run M [lp] t = _
    rw [run]
    suffices h : step M lp t = some f by rw [h]; simp [run]
    change step M (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "num_blocks") (.ref .nat [] "npid") body) t = _
    simpa [step,Interp.evalOp,t,get_other,get_same] using result
  · have owned : pid ≤ j.val/32768 ∧ pid%16 = (j.val/32768)%16 := by
      dsimp [pid]; constructor <;> omega
    rw [if_pos owned] at read
    simpa only [total,lane,t,read_set,hx,hy] using read

#axiomsClean flat_output
end VeriTile.Bench.T06.FlatShard
