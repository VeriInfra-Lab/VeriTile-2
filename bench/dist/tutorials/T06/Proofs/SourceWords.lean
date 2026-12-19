import bench.dist.tutorials.T06.Proofs.LocalReduction

/-! Both T06 one-word reduction kernels, from their quoted instruction
streams to the physical word at output[0]. The width-32768 flat kernel
runs its original signed index arithmetic. The descriptor kernel accepts
both source-selected tile widths. Both perform the two BF16 inputs' rotated
addition and leave output[1] intact. -/

namespace VeriTile.Bench.T06.LocalReduction
open VeriTile.Triton VeriTile.Interp VeriTile.Bench.T05.BF16
open private get_same get_other pid_set grid_set read_set run_append from bench.dist.tutorials.T05.Proofs.WordLoop
set_option maxHeartbeats 1000000
set_option maxRecDepth 20000
set_option linter.unusedSimpArgs false
private abbrev M := FPValue.partialAlgebra .bf16
private abbrev S := State (Option Word)
private def plusOpt (a b : Option Word) : Option Word := do
  return FP.add .ieeeValue (← a) (← b)

private theorem wordBinary (a b : Option Word) : M.binary none .bf16 .add a b = plusOpt a b := by
  cases a <;> cases b <;> rfl

private theorem singleton_store {ι : Type} (s : State (Option Word)) (is : List ι) (hit : ι)
    (en : ι → Bool) (addr : ι → RegionName × Nat) (v : ι → Option Word) (h : hit ∈ is)
    (active : ∀ i, en i = Bool.true ↔ i = hit) (p : RegionName) (offset : Nat) (a : addr hit = (p,offset)) :
    ((s.scatter is en addr (fun i _ => .mk .bf16 (v i))).read p offset).read .bf16 = v hit := by
  change ((s.scatter is en addr _).lift.mem p offset).read .bf16 = _
  rw [State.lift_scatter]
  suffices go : ∀ (xs : List ι) (t : FP.Structural.State (Option Word)),
      (hit ∈ xs ∨ (t.mem p offset).read .bf16 = v hit) →
      ((xs.foldl (fun u i => if en i then u.write (addr i).1 (addr i).2 (.mk .bf16 (v i)) else u) t).mem p offset).read .bf16 = v hit from
    go _ _ (.inl h)
  intro xs t pre
  induction xs generalizing t with
  | nil => simpa using pre
  | cons i xs ih =>
    rw [List.foldl_cons]
    apply ih
    by_cases eq : i = hit
    · subst i
      right
      rw [if_pos ((active hit).2 rfl),a]
      change ((t.write p offset _).mem p offset).read .bf16 = _
      rw [FP.Structural.State.write_same]
      rfl
    · have off : en i = Bool.false := Bool.eq_false_iff.mpr (fun b => eq ((active _).1 b))
      simpa [off,Ne.symm eq] using pre

/-- There is one live output word in the source shape. The neighbouring
address cannot be reached by an active store, independently of BF16 data. -/
private theorem store_and_frame {ι : Type} (s : State (Option Word)) (is : List ι) (hit : ι)
    (en : ι → Bool) (addr : ι → RegionName × Nat) (v : ι → Option Word) (h : hit ∈ is)
    (active : ∀ i, en i = Bool.true ↔ i = hit) (a : addr hit = (("output" : RegionName),0)) :
    let f := s.scatter is en addr (fun i _ => .mk .bf16 (v i))
    (f.read "output" 0).read .bf16 = v hit ∧ f.read "output" 1 = s.read "output" 1 := by
  refine ⟨singleton_store s is hit en addr v h active _ _ a,?_⟩
  apply scatter_read_outside
  intro i _ on
  rw [(active i).1 on,a]
  decide +kernel

namespace Flat

variable (src : RegionName)
private def stmts (w : Nat) : List QStmt := let .mk _ _ code := FinalRead.kernel_ring_reduce_non_tma.mirror src "output" 2 w; code
private def getBody : QStmt → List QStmt
| .forRangeInt _ _ _ _ b | .forRangeDyn _ _ _ _ b | .forRange _ _ _ _ b => b
| _ => []
private def body (w : Nat) := (stmts src w)[3]?.toList.flatMap getBody

private theorem start (s : S) (g : Nat) (id : s.pids 0 = 0) (gr : s.numPids 0 = g)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => 1)) :
    run M ((stmts src 32768).take 3) s = some (((s.setReg "num_blocks" .int [] (fun _ => 1)).setReg
       "pid" .nat [] (fun _ => 0)).setReg "npid" .nat [] (fun _ => g)) := by
  simp [stmts,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
     Interp.numeric,Interp.numericEq,FP.Structural.bop,Interp.numericLt,get_same,get_other,pid_set,grid_set,id,gr,el]
  rfl
private abbrev sh : TileShape := [32768]
private abbrev I := TileIndex sh
private def z : I := (⟨0,by decide⟩,())
private def lane (s : S) (k : Nat) := (s.read src k).read .bf16
private def pre (s : S) (beg : Fin 2) (seed : I → Option Word) (t : S) : Prop :=
  t.getReg .bf16 sh "accum" = some seed ∧ seed z = lane src s ((beg.val+1)%2) ∧
  t.getReg .int [] "elems_per_rank" = some (fun _ => 1) ∧
  t.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)) ∧
  t.getReg .int [] "n" = some (fun _ => 0) ∧
  t.getReg .bool sh "mask" = some (fun i => decide (i.1.val < 1)) ∧ t.read = s.read

private theorem seed_run (s : S) (beg : Fin 2)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => 1))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (n : s.getReg .int [] "n" = some (fun _ => 0)) :
    ∃ t seed, run M ((body src 32768).take 4) s = some t ∧ pre src s beg seed t := by
  fin_cases beg <;>
    simp [pre,body,stmts,getBody,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
      Interp.numeric,Interp.numericEq,Interp.numericLt,get_same,get_other,read_set,el,b,n,FP.Structural.bop,sh,z,lane]
  all_goals constructor
  all_goals try rfl
  all_goals funext i
  all_goals simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,IntegerExpr.sameShape,
    FP.Structural.integralFloorDiv,Int.ediv]

private def inside := (body src 32768)[4]?.toList.flatMap getBody
private def msk (i : I) := decide (i.1.val < 1)
private theorem add_run (s : S) (beg : Fin 2) (seed : I → Option Word)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => 1))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (n : s.getReg .int [] "n" = some (fun _ => 0))
    (i : s.getReg .nat [] "i" = some (fun _ => 1))
    (mask : s.getReg .bool sh "mask" = some msk)
    (reg : s.getReg .bf16 sh "accum" = some seed) :
    ∃ t acc, run M (inside src) s = some t ∧ t.getReg .bf16 sh "accum" = some acc ∧
      acc z = plusOpt (seed z) (lane src s beg.val) ∧ t.getReg .bool sh "mask" = some msk ∧
      t.getReg .int [] "n" = some (fun _ => 0) ∧ t.read = s.read := by
  fin_cases beg <;>
    simp [inside,body,stmts,getBody,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
      Interp.numeric,Interp.numericEq,Interp.numericLt,get_same,get_other,read_set,el,b,n,i,mask,reg,FP.Structural.bop,msk,sh,z,lane]
  all_goals rw [wordBinary]; rfl

private theorem store_run (s : S) (acc : I → Option Word)
    (n : s.getReg .int [] "n" = some (fun _ => 0))
    (mask : s.getReg .bool sh "mask" = some msk)
    (reg : s.getReg .bf16 sh "accum" = some acc) :
    ∃ f, run M ((body src 32768).drop 5) s = some f ∧ (f.read "output" 0).read .bf16 = acc z ∧ f.read "output" 1 = s.read "output" 1 := by
  simp [body,stmts,getBody,FinalRead.kernel_ring_reduce_non_tma.mirror,run,step,Interp.evalExpr,Interp.evalOp,
      Interp.numeric,Interp.numericLt,get_same,get_other,n,mask,reg,store]
  apply store_and_frame _ _ z _ _ _ (TileShape.mem_allIndices sh z)
  · intro i
    change decide (i.1.val < 1) = Bool.true ↔ i = z
    rw [decide_eq_true_eq]
    constructor
    · intro h
      apply Prod.ext (Fin.ext (by change i.1.val = 0; omega)) (Subsingleton.elim ..)
    · intro h; subst i; decide
  · rfl
private theorem body_value (s : S) (beg : Fin 2)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => 1))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (n : s.getReg .int [] "n" = some (fun _ => 0)) :
    ∃ f, run M (body src 32768) s = some f ∧
      (f.read "output" 0).read .bf16 = plusOpt (lane src s ((beg.val+1)%2)) (lane src s beg.val) ∧ f.read "output" 1 = s.read "output" 1 := by
  obtain ⟨t,seed,first,hseed,word,hel,hb,hn,hmask,mem⟩ := seed_run src s beg el b n
  change t.getReg .bool sh "mask" = some msk at hmask
  let v := t.setReg "i" .nat [] (fun _ => 1)
  obtain ⟨u,acc,inner,hacc,added,mask,nval,umem⟩ := add_run src v beg seed
    (by simpa [v,get_other] using hel) (by simpa [v,get_other] using hb)
    (by simpa [v,get_other] using hn) (by simp [v,get_same])
    (by simpa [v,get_other] using hmask) (by simpa [v,get_other] using hseed)
  have it : step M (.forRange "i" 1 2 1 (inside src)) t = some u := by
    rw [step,Interp.range]; simp only [Nat.one_ne_zero, ↓reduceIte, Nat.reduceLT, Nat.reduceAdd]
    change (run M (inside src) v).bind (fun q => Interp.range M "i" 2 2 1 (inside src) q) = _
    rw [inner]; simp only [Option.bind_some,Interp.range,Nat.one_ne_zero,lt_self_iff_false,↓reduceIte]
  obtain ⟨f,post,value,frame⟩ := store_run src u acc nval mask hacc
  refine ⟨f,?_,?_,?_⟩
  · change run M (((body src 32768).take 4) ++ [.forRange "i" 1 2 1 (inside src)] ++ (body src 32768).drop 5) s = _
    rw [List.append_assoc,run_append,first,Option.bind_some]
    rw [List.singleton_append,run]
    change (step M (.forRange "i" 1 2 1 (inside src)) t).bind _ = _
    rw [it]; exact post
  · rw [value,added,word]
    change plusOpt _ ((t.read src _).read .bf16) = _
    rw [mem]
    rfl

  · rw [frame,umem]
    change t.read "output" 1 = s.read "output" 1
    rw [mem]

/-- The source-selected flat CTA consumes the two physical BF16 words in the
sender rotation on any positive launch grid. The upper bound is one block. -/
private theorem flat_word (s : S) (beg : Fin 2) (g : Nat) (hg : 0 < g)
    (id : s.pids 0 = 0) (gr : s.numPids 0 = g)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => 1))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int))) :
    ∃ f, interp M (FinalRead.kernel_ring_reduce_non_tma.mirror src "output" 2 32768) s = some f ∧
      (f.read "output" 0).read .bf16 = plusOpt (lane src s ((beg.val+1)%2)) (lane src s beg.val) ∧ f.read "output" 1 = s.read "output" 1 := by
  let t := ((s.setReg "num_blocks" .int [] (fun _ => 1)).setReg
       "pid" .nat [] (fun _ => 0)).setReg "npid" .nat [] (fun _ => g)
  let e := t.setReg "n" .int [] (fun _ => 0)
  obtain ⟨f,inner,val,frame⟩ := body_value src e beg (by simpa [e,t,get_other] using el)
    (by simpa [e,t,get_other] using b) (by simp [e,get_same])
  refine ⟨f,?_,val,frame⟩
  let lp := (stmts src 32768)[3]'(by change 3 < 4; decide)
  change run M (((stmts src 32768).take 3) ++ [lp]) s = _
  rw [run_append,start src s g id gr el,Option.bind_some]
  change run M [lp] t = _
  rw [run]
  suffices h : step M lp t = some f by rw [h]; simp [run]
  change step M (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "num_blocks") (.ref .nat [] "npid") (body src 32768)) t = _
  simp [step,Interp.evalOp,t,get_other,get_same]
  change Interp.rangeInt M "n" 0 1 g (body src 32768) t = _
  rw [Interp.rangeInt]; simp only [Nat.ne_of_gt hg,↓reduceIte,Int.reduceLT]
  change (run M (body src 32768) e).bind _ = _
  rw [inner,Option.bind_some,Interp.rangeInt]
  simp [Nat.ne_of_gt hg,show ¬(0+(g : Int)<1) by omega]

/-- Readback interface for either the host-local scatter buffer or the final
p2p buffer. Both words must be at their actual source offsets. -/
theorem flat_of_reads (s : State (Option Word)) (beg : Fin 2) (g : Nat) (hg : 0 < g)
    (id : s.pids 0 = 0) (gr : s.numPids 0 = g)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => 1))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (x y : Word) (hx : (s.read src ((beg.val+1)%2)).read .bf16 = some x)
    (hy : (s.read src beg.val).read .bf16 = some y) :
    ∃ f, interp (FPValue.partialAlgebra .bf16)
        (FinalRead.kernel_ring_reduce_non_tma.mirror src "output" 2 32768) s = some f ∧
      (f.read "output" 0).read .bf16 = some (addWords [x,y]) ∧ f.read "output" 1 = s.read "output" 1 := by
  obtain ⟨f,run,read,frame⟩ := flat_word src s beg g hg id gr el b
  refine ⟨f,run,?_,frame⟩
  simp only [lane,hx,hy] at read
  exact read
#axiomsClean flat_of_reads

end Flat

namespace Wide

variable (src : RegionName) (wide : Bool)
/-- The descriptor widths selected by the host budget and default dispatch. -/
def width (wide : Bool) : Nat := if wide then 128 else 64
private abbrev sh : TileShape := [256,width wide]
private abbrev I := TileIndex (sh wide)
private def z : (I wide) := (0,⟨0,by cases wide <;> decide⟩,())
private def stmts (beg : Fin 2) : List QStmt :=
  let .mk _ _ code := T05.ringAt.mirror src "output" 1 1 beg.val 2 256 (width wide); code
private def body (beg : Fin 2) := match (stmts src wide beg)[7]? with
  | some (.forRangeDyn _ _ _ _ code) => code | _ => []
private def inside (beg : Fin 2) := match (body src wide beg)[4]? with
  | some (.forRange _ _ _ _ code) => code | _ => []
private def input : BlockPtr := ⟨src,0,[2,1],sh wide,[1,1],[0,0]⟩
private def output : BlockPtr := ⟨"output",0,[1,1],sh wide,[1,1],[0,0]⟩
private def lane (s : S) (k : Nat) := (s.read src k).read .bf16
private theorem prologue (s : S) (beg : Fin 2) (id : s.pids 0 = 0) (grid : s.numPids 0 = 1) :
    ∃ t, run M ((stmts src wide beg).take 7) s = some t ∧ t.read = s.read ∧
      t.getReg .nat [] "pid" = some (fun _ => 0) ∧
      t.getReg .nat [] "total_tiles" = some (fun _ => 1) ∧
      t.getReg .nat [] "num_pid" = some (fun _ => 1) ∧
      t.getReg .nat [] "num_tiles_n" = some (fun _ => 1) ∧
      t.getReg .blockPtr (sh wide) "c_desc" = some (fun _ => (input src wide)) ∧
      t.getReg .blockPtr (sh wide) "output_desc" = some (fun _ => (output wide)) := by
  cases wide <;> simp [width,stmts,T05.ringAt.mirror,run,step,Interp.evalExpr,Interp.evalOp,Interp.numeric,get_same,get_other,
    read_set,pid_set,grid_set,id,grid,sh,input,output]
  all_goals decide +kernel
private def before (s : S) (beg : Fin 2) (seed : (I wide) → Option Word) (t : S) : Prop :=
  t.getReg .bf16 (sh wide) "accum" = some seed ∧ seed (z wide) = lane src s ((beg.val+1)%2) ∧
  t.getReg .nat [] "tile_id_m" = some (fun _ => 0) ∧ t.getReg .nat [] "tile_id_n" = some (fun _ => 0) ∧
  t.getReg .blockPtr (sh wide) "c_desc" = some (fun _ => (input src wide)) ∧
  t.getReg .blockPtr (sh wide) "output_desc" = some (fun _ => (output wide)) ∧ t.read = s.read

private theorem seed_run (s : S) (beg : Fin 2)
    (tile : s.getReg .nat [] "tile_id" = some (fun _ => 0))
    (num : s.getReg .nat [] "num_tiles_n" = some (fun _ => 1))
    (rd : s.getReg .blockPtr (sh wide) "c_desc" = some (fun _ => (input src wide)))
    (wr : s.getReg .blockPtr (sh wide) "output_desc" = some (fun _ => (output wide))) :
    ∃ t seed, run M ((body src wide beg).take 4) s = some t ∧ before src wide s beg seed t := by
  fin_cases beg <;>
    simp [before,body,stmts,T05.ringAt.mirror,run,step,Interp.evalExpr,Interp.evalOp,Interp.evalDeltas,
      Interp.numeric,Interp.numericEq,get_same,get_other,read_set,tile,num,rd,wr,FP.Structural.bop,sh,z,lane,input,output]
  all_goals constructor <;> funext ⟨⟩ <;> decide +kernel

private theorem add_run (s : S) (beg : Fin 2) (seed : (I wide) → Option Word)
    (i : s.getReg .nat [] "i" = some (fun _ => 1))
    (row : s.getReg .nat [] "tile_id_m" = some (fun _ => 0))
    (col : s.getReg .nat [] "tile_id_n" = some (fun _ => 0))
    (rd : s.getReg .blockPtr (sh wide) "c_desc" = some (fun _ => (input src wide)))
    (wr : s.getReg .blockPtr (sh wide) "output_desc" = some (fun _ => (output wide)))
    (reg : s.getReg .bf16 (sh wide) "accum" = some seed) :
    ∃ t acc, run M (inside src wide beg) s = some t ∧ t.getReg .bf16 (sh wide) "accum" = some acc ∧
      acc (z wide) = plusOpt (seed (z wide)) (lane src s beg.val) ∧
      t.getReg .nat [] "tile_id_m" = some (fun _ => 0) ∧ t.getReg .nat [] "tile_id_n" = some (fun _ => 0) ∧
      t.getReg .blockPtr (sh wide) "output_desc" = some (fun _ => (output wide)) ∧ t.read = s.read := by
  fin_cases beg <;>
    simp [inside,body,stmts,T05.ringAt.mirror,run,step,Interp.evalExpr,Interp.evalOp,Interp.evalDeltas,
      Interp.numeric,Interp.numericEq,get_same,get_other,read_set,row,col,rd,wr,reg,i,FP.Structural.bop,sh,z,lane,input,output]
  all_goals rw [wordBinary] <;> rfl

private theorem store_run (s : S) (beg : Fin 2) (acc : (I wide) → Option Word)
    (row : s.getReg .nat [] "tile_id_m" = some (fun _ => 0))
    (col : s.getReg .nat [] "tile_id_n" = some (fun _ => 0))
    (wr : s.getReg .blockPtr (sh wide) "output_desc" = some (fun _ => (output wide)))
    (reg : s.getReg .bf16 (sh wide) "accum" = some acc) :
    ∃ f, run M ((body src wide beg).drop 5) s = some f ∧ (f.read "output" 0).read .bf16 = acc (z wide) ∧ f.read "output" 1 = s.read "output" 1 := by
  simp [body,stmts,T05.ringAt.mirror,run,step,Interp.evalExpr,Interp.evalOp,Interp.evalDeltas,
      Interp.numeric,get_same,get_other,row,col,wr,reg,store]
  apply store_and_frame _ _ (z wide) _ _ _ (TileShape.mem_allIndices (sh wide) (z wide))
  all_goals simp only [FP.Structural.bop, zero_mul]
  · rintro ⟨i,j,⟨⟩⟩
    change (output wide).inBounds [i.val,j.val] [0,1] = Bool.true ↔ (i,j,PUnit.unit) = (z wide)
    rw [show (output wide).inBounds [i.val,j.val] [0,1] = decide (i.val < 1 ∧ j.val < 1) from
      BlockPtr.inBounds_2d_zero_offsets ..,decide_eq_true_eq]
    constructor
    · rintro ⟨a,b⟩
      apply Prod.ext (Fin.ext (by change i.val = 0; omega))
      exact Prod.ext (Fin.ext (by change j.val = 0; omega)) rfl
    · rintro e
      have h0 := congrArg (fun u : (I wide) => u.1.val) e
      have h1 := congrArg (fun u : (I wide) => u.2.1.val) e
      change i.val = 0 at h0
      change j.val = 0 at h1
      omega
  · rfl
private theorem body_value (s : S) (beg : Fin 2)
    (tile : s.getReg .nat [] "tile_id" = some (fun _ => 0))
    (num : s.getReg .nat [] "num_tiles_n" = some (fun _ => 1))
    (rd : s.getReg .blockPtr (sh wide) "c_desc" = some (fun _ => (input src wide)))
    (wr : s.getReg .blockPtr (sh wide) "output_desc" = some (fun _ => (output wide))) :
    ∃ f, run M (body src wide beg) s = some f ∧
      (f.read "output" 0).read .bf16 = plusOpt (lane src s ((beg.val+1)%2)) (lane src s beg.val) ∧ f.read "output" 1 = s.read "output" 1 := by
  obtain ⟨t,seed,first,hseed,word,row,col,hread,hout,mem⟩ := seed_run src wide s beg tile num rd wr
  let v := t.setReg "i" .nat [] (fun _ => 1)
  obtain ⟨u,acc,inner,hacc,added,ur,uc,ud,umem⟩ := add_run src wide v beg seed
    (by simp [v,get_same]) (by simpa [v,get_other] using row)
    (by simpa [v,get_other] using col) (by simpa [v,get_other] using hread)
    (by simpa [v,get_other] using hout) (by simpa [v,get_other] using hseed)
  have it : step M (.forRange "i" 1 2 1 (inside src wide beg)) t = some u := by
    rw [step,Interp.range]; simp only [Nat.one_ne_zero, ↓reduceIte, Nat.reduceLT, Nat.reduceAdd]
    change (run M (inside src wide beg) v).bind (fun q => Interp.range M "i" 2 2 1 (inside src wide beg) q) = _
    rw [inner]; simp only [Option.bind_some,Interp.range,Nat.one_ne_zero,lt_self_iff_false,↓reduceIte]
  obtain ⟨f,post,value,frame⟩ := store_run src wide u beg acc ur uc ud hacc
  refine ⟨f,?_,?_,?_⟩
  · change run M (((body src wide beg).take 4) ++ [.forRange "i" 1 2 1 (inside src wide beg)] ++ (body src wide beg).drop 5) s = _
    rw [List.append_assoc,run_append,first,Option.bind_some,List.singleton_append,run]
    change (step M (.forRange "i" 1 2 1 (inside src wide beg)) t).bind _ = _
    rw [it]; exact post
  · rw [value,added,word]
    change plusOpt _ ((t.read src _).read .bf16) = _
    rw [mem]; rfl

  · rw [frame,umem]
    change t.read "output" 1 = s.read "output" 1
    rw [mem]

private theorem source_word (s : S) (beg : Fin 2) (id : s.pids 0 = 0) (gr : s.numPids 0 = 1) :
    ∃ f, interp M (T05.ringAt.mirror src "output" 1 1 beg.val 2 256 (width wide)) s = some f ∧
      (f.read "output" 0).read .bf16 = plusOpt (lane src s ((beg.val+1)%2)) (lane src s beg.val) ∧ f.read "output" 1 = s.read "output" 1 := by
  obtain ⟨t,pre,mem,tid,total,npi,num,rd,wr⟩ := prologue src wide s beg id gr
  let v := t.setReg "tile_id" .nat [] (fun _ => 0)
  obtain ⟨f,inner,val,frame⟩ := body_value src wide v beg (by simp [v,get_same]) (by simpa [v,get_other] using num)
    (by simpa [v,get_other] using rd) (by simpa [v,get_other] using wr)
  refine ⟨f,?_,?_,?_⟩
  · let lp := (stmts src wide beg)[7]'(by change 7 < 8; decide)
    change run M (((stmts src wide beg).take 7) ++ [lp]) s = _
    rw [run_append,pre,Option.bind_some,run]
    suffices h : step M lp t = some f by rw [h]; simp [run]
    change step M (.forRangeDyn "tile_id" (.ref .nat [] "pid") (.ref .nat [] "total_tiles") (.ref .nat [] "num_pid") (body src wide beg)) t = _
    simp [step,Interp.evalOp,tid,total,npi]
    rw [Interp.range]; simp only [Nat.one_ne_zero,↓reduceIte,Nat.reduceLT,Nat.reduceAdd]
    change (run M (body src wide beg) v).bind _ = _
    rw [inner,Option.bind_some,Interp.range]; simp
  · rw [val]
    change plusOpt ((t.read _ _).read .bf16) ((t.read _ _).read .bf16) = _
    rw [mem]; rfl

  · rw [frame]
    change t.read "output" 1 = s.read "output" 1
    rw [mem]

/-- Exact checked readback for the two real descriptor widths, on either
physical input region. Prefix exactness is unnecessary for this bitwise BF16
statement; it is needed separately to compare with a rational sum. -/
theorem tma_of_reads (s : State (Option Word)) (beg : Fin 2)
    (id : s.pids 0 = 0) (gr : s.numPids 0 = 1)
    (x y : Word) (hx : (s.read src ((beg.val+1)%2)).read .bf16 = some x)
    (hy : (s.read src beg.val).read .bf16 = some y) :
    ∃ f, interp (FPValue.partialAlgebra .bf16)
      (T05.ringAt.mirror src "output" 1 1 beg.val 2 256 (width wide)) s = some f ∧
      (f.read "output" 0).read .bf16 = some (addWords [x,y]) ∧ f.read "output" 1 = s.read "output" 1 := by
  obtain ⟨f,run,val,frame⟩ := source_word src wide s beg id gr
  exact ⟨f,run,by simpa only [lane,hx,hy] using val,frame⟩

#axiomsClean tma_of_reads
#print_trust_assumptions tma_of_reads

end Wide

/-- From the host's physical scatter placements, execute the selected source
body, return its BF16 partial and preserve the adjacent sentinel. This covers
every word payload, both host iterations and all four destination PEs. -/
theorem source_words (tma : Bool) (x : Inputs) (r : Fin 4) (n : Fin 2) (init : VeriTile.Dist.DistState) :
    localWords tma x r n init = some (expected x r n,FP.round .bf16 .ieeeValue 19) := by
  let dest := rankAt (target r n) (localRank r)
  let q : Fin 2 := ⟨((localRank r).val + 1)%2,Nat.mod_lt _ (by decide)⟩
  let a := x (rankAt (node r) q) dest
  let b := x (rankAt (node r) (localRank r)) dest
  let s := kernelState x r (target r n) init (localGrid tma n) 0
  have ra : (s.read "scatter" (((localRank r).val+1)%2)).read .bf16 = some a := by
    exact kernel_reads x r (target r n) q init _ 0
  have rb : (s.read "scatter" (localRank r).val).read .bf16 = some b :=
    kernel_reads x r (target r n) (localRank r) init _ 0
  have ex : addWords [a,b] = expected x r n := by
    dsimp only [a,b,dest,q]; fin_cases r <;> rfl
  have run : ∃ f, interp M (localBody tma r n) s = some f ∧
      (f.read "output" 0).read .bf16 = some (addWords [a,b]) ∧ f.read "output" 1 = s.read "output" 1 := by
    cases tma
    ·
      have g : 0 < localGrid Bool.false n := by fin_cases n <;> decide +kernel
      exact Flat.flat_of_reads "scatter" s (localRank r) _ g rfl rfl
        (by simp [s,kernelState,get_other,get_same]) (by simp [s,kernelState,get_same]) a b ra rb
    ·
      have width : (if n.val = 1 then 64 else 128) = Wide.width (n == 0) := by fin_cases n <;> rfl
      change ∃ f, interp M (T05.ringAt.mirror "scatter" "output" 1 1 (localRank r).val 2 256 _) s = some f ∧ _
      rw [width]
      exact Wide.tma_of_reads "scatter" _ s (localRank r) rfl rfl a b ra rb
  obtain ⟨f,ran,read,frame⟩ := run
  change (do let f ← interp M (localBody tma r n) s
             return (← (f.read "output" 0).read .bf16,← (f.read "output" 1).read .bf16)) = _
  rw [ran]
  change (do let active ← (f.read "output" 0).read .bf16
             let next ← (f.read "output" 1).read .bf16
             return (active,next)) = _
  have untouched : s.read "output" 1 = s.init "output" 1 := Std.HashMap.getD_empty
  rw [read,frame,ex,untouched]
  rfl

/-- The complete local table is computed from arbitrary original sender
words, with no assumed postcondition, successful execution or numeric limit. -/
theorem runLocal_expected (tma : Bool) (x : Inputs) (init : VeriTile.Dist.DistState) :
    runLocal tma x init = some (fun r => (expected x r 0, expected x r 1)) := by
  simp [runLocal,localRow,source_words]
  funext r
  fin_cases r <;> rfl

#axiomsClean source_words
#axiomsClean runLocal_expected
#print_trust_assumptions runLocal_expected

end VeriTile.Bench.T06.LocalReduction
