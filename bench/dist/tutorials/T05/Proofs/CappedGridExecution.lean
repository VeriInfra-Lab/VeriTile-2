import bench.dist.tutorials.T05.Proofs.CappedGridRun

/-! A capped-grid CTA executes all of its source rounds in order, on the
same structural state. The induction keeps the layout and scatter intact
and frames addresses that belong to strictly earlier tiles. -/
namespace VeriTile.Bench.T05.CapExecution
open VeriTile.Triton VeriTile.Tests.T05Pilot FP.Structural
open VeriTile.Dist (DistState)
open Capped.Persistent
open SourceSegment (memoryView)
open private grid_set fold_cast from bench.dist.tutorials.T05.Proofs.SourceSegment
open private senderAt ranked_senders from bench.dist.tutorials.T05.Proofs.WordOutput
open private model RealState statements tileBody prologue prologue_layout SourceTile plus plusTile
  physicalSender loadValues inputTile outputTile sourceFold sh ix Layout Layout.mk round_output
  tileCols tileRow tileCol from bench.dist.tutorials.T05.Proofs.CappedGridRun
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 2500000

def index {rows cols : Nat} (u : Coordinate rows cols) :=
  u.1.val / 256 * ((cols+127)/128) + u.2.val/128

private theorem coordinate_lane {rows cols : Nat} (u : Coordinate rows cols) :
    tileRow cols (index u) * 256 + (u.1.val%256) = u.1.val ∧
    tileCol cols (index u) * 128 + (u.2.val%128) = u.2.val := by
  have j := u.2.isLt
  have rem : u.2.val / 128 < tileCols cols := by dsimp [tileCols]; omega
  have pos : 0 < tileCols cols := by omega
  have eqn : index u = tileCols cols * (u.1.val/256) + u.2.val/128 := by
    simp [tileCols,index,Nat.mul_comm]
  simp only [tileRow,tileCol,eqn,Nat.mul_add_div pos,Nat.div_eq_of_lt rem,Nat.add_zero,
    Nat.mul_add_mod,Nat.mod_eq_of_lt rem]
  omega

private theorem owning_round {rows cols k : Nat} (u : Coordinate rows cols)
    (i : TileIndex sh)
    (active : (outputTile rows cols (tileRow cols k) (tileCol cols k)).inBounds (ix i) [0,1])
    (eqn : (outputTile rows cols (tileRow cols k) (tileCol cols k)).address (ix i) =
      u.1.val * cols + u.2.val) : index u = k := by
  rcases i with ⟨a,b,⟨⟩⟩
  simp [outputTile,ix,TileShape.indexToList] at active eqn
  have pos := Nat.zero_lt_of_lt u.2.isLt
  have unique (r j : Nat) (bound : j < cols) :
      (r*cols+j)/cols = r ∧ (r*cols+j)%cols = j := by
    constructor
    · rw [Nat.mul_comm r cols,Nat.mul_add_div pos,Nat.div_eq_of_lt bound,Nat.add_zero]
    · rw [Nat.mul_comm r cols,Nat.mul_add_mod,Nat.mod_eq_of_lt bound]
  have here := unique (tileRow cols k * 256 + a.val) (tileCol cols k * 128 + b.val) active.2
  rw [eqn] at here
  have there := unique u.1.val u.2.val u.2.isLt
  have x : u.1.val / 256 = tileRow cols k := by omega
  have y : u.2.val / 128 = tileCol cols k := by omega
  unfold index
  rw [x,y,Nat.mul_comm]
  exact Nat.div_add_mod _ _

private def laneOf {rows cols : Nat} (u : Coordinate rows cols) : TileIndex sh :=
  (⟨u.1.val%256,Nat.mod_lt _ (by decide)⟩,⟨u.2.val%128,Nat.mod_lt _ (by decide)⟩,PUnit.unit)

private theorem fold_lane (ls : List SourceTile) (a : SourceTile) (i : TileIndex sh) :
    (ls.foldl plusTile a) i = (ls.map (fun x => x i)).foldl plus (a i) := by
  induction ls generalizing a with
  | nil => rfl
  | cons x xs ih => exact ih (plusTile a x)

private theorem fold_value {n rows cols tr tc : Nat} (r : Fin n) (s : RealState)
    (i : TileIndex sh) (w : Fin n → ℝ)
    (placed : ∀ k, physicalSender s n rows cols tr tc r k i = (w (senderAt r k) : WithBot ℝ)) :
    sourceFold s n rows cols tr tc r 1 (n-1) (physicalSender s n rows cols tr tc r 0) i =
      ((foldValues w (senders r) : ℝ) : WithBot ℝ) := by
  rw [←ranked_senders r]
  unfold sourceFold
  rw [fold_lane, placed]
  simp only [List.map_map,Function.comp_def,placed,foldValues,List.foldl_map]
  exact fold_cast _ (fun k => w (senderAt r k)) _


private def Reads {n : Nat} (r : Fin n) (m : DistState) (s : RealState) :=
  ∀ k, s.mem "scatter" k = (memoryView r 0 1 m).mem "scatter" k

private def CorrectAt {n rows cols : Nat} (r : Fin n) (mem : DistState) (f : RealState)
    (u : Coordinate rows cols) :=
  (f.mem "output" (u.1.val*cols+u.2.val)).read .bf16 =
    ((foldValues (fun q => (cellValue mem (scatterSlot r q u.1 u.2)).getD 0) (senders r) : ℝ) : WithBot ℝ)

private theorem one_round {n rows cols : Nat} (r : Fin n) (mem : DistState) (pid : Nat)
    (nz : tileCols cols ≠ 0)
    (s : RealState) (layout : Layout s n rows cols) (read : Reads r mem s) :
    ∃ f, run model (tileBody n rows cols r) (s.setReg "tile_id" .nat [] (fun _ => pid)) = some f ∧
      Layout f n rows cols ∧ Reads r mem f ∧
      (∀ u : Coordinate rows cols, index u = pid → CorrectAt r mem f u) ∧
      ∀ u : Coordinate rows cols, index u ≠ pid →
        f.mem "output" (u.1.val*cols+u.2.val) = s.mem "output" (u.1.val*cols+u.2.val) := by
  obtain ⟨f,ran,next,out,frame⟩ := round_output r pid nz s layout
  refine ⟨f,ran,next,?_,?_,?_⟩
  · intro k
    exact (frame _ _ (fun _ _ h => (by decide : ("output" : RegionName) ≠ "scatter") (congrArg Prod.fst h))).trans (read k)
  case refine_3 =>
    intro u ne
    apply frame
    intro i active eqn
    exact ne (owning_round u i active (congrArg Prod.snd eqn))
  intro u eqp
  let tr := tileRow cols pid
  let tc := tileCol cols pid
  let i := laneOf u
  obtain ⟨row,col⟩ := coordinate_lane u
  change tileRow cols (index u) * 256 + u.1.val%256 = u.1.val at row
  change tileCol cols (index u) * 128 + u.2.val%128 = u.2.val at col
  rw [eqp] at row col
  change tr*256+u.1.val%256=_ at row
  change tc*128+u.2.val%128=_ at col
  have active : (outputTile rows cols tr tc).inBounds (ix i) [0,1] := by
    simp [outputTile,i,laneOf,ix,TileShape.indexToList,row,col,u.1.isLt,u.2.isLt]
  have addr : (outputTile rows cols tr tc).address (ix i) = u.1.val*cols+u.2.val := by
    simp [outputTile,i,laneOf,ix,TileShape.indexToList,row,col]
  have a := out i active
  change (f.mem "output" ((outputTile rows cols tr tc).address (ix i))).read .bf16 = _ at a
  rw [addr] at a
  refine a.trans (fold_value r s i _ ?_)
  intro k
  let q := senderAt r k
  have reordered : tr*256+q.val*rows+u.1.val%256 = q.val*rows+u.1.val := by omega
  have valid : q.val*rows+u.1.val < rows*n := calc
    _ < (q.val+1)*rows := by rw [Nat.succ_mul]; exact Nat.add_lt_add_left u.1.isLt _
    _ ≤ n*rows := Nat.mul_le_mul_right rows q.isLt
    _ = rows*n := Nat.mul_comm _ _
  change loadValues s (inputTile n rows cols tr tc q) i =
    (((cellValue mem (scatterSlot r q u.1 u.2)).getD 0 : ℝ) : WithBot ℝ)
  unfold Reads at read
  simp [loadValues,inputTile,i,laneOf,TileShape.indexToList,valid,col,reordered,u.2.isLt,
    read,memoryView,scatterSlot]


private theorem range_output {n rows cols : Nat} (r : Fin n) (mem : DistState)
    (cur stop stride : Nat) (pos : 0 < stride) (nz : tileCols cols ≠ 0)
    (s : RealState) (layout : Layout s n rows cols) (read : Reads r mem s) :
    ∃ f, FP.Structural.range model "tile_id" cur stop stride (tileBody n rows cols r) s = some f ∧
      (∀ u : Coordinate rows cols, index u ∈ visits cur stop stride → CorrectAt r mem f u) ∧
      ∀ u : Coordinate rows cols, index u < cur →
        f.mem "output" (u.1.val*cols+u.2.val) = s.mem "output" (u.1.val*cols+u.2.val) := by
  rw [FP.Structural.range,visits,if_neg pos.ne',if_neg pos.ne']
  split
  next h =>
    obtain ⟨t,step,hLayout,hRead,wrote,frame⟩ := one_round r mem cur nz s layout read
    obtain ⟨f,ran,complete,keep⟩ := range_output r mem (cur + stride) stop stride pos nz t hLayout hRead
    refine ⟨f,?_,?_,?_⟩
    · rw [step]; exact ran
    · intro u hu
      rcases List.mem_cons.mp hu with eq|tail
      · unfold CorrectAt
        rw [keep u (by omega)]
        exact wrote u eq
      · exact complete u tail
    · intro u hu
      exact (keep u (by omega)).trans (frame u hu.ne)
  · exact ⟨s,rfl,by simp,fun _ _ => rfl⟩
termination_by stop - cur
decreasing_by omega

private theorem prologue_registers (g : Geometry) (r : Fin g.ranks) (p : Nat)
    (m : DistState) :
    ∃ t, prologue g.ranks g.rows g.cols r (memoryView r p (grid g) m) = some t ∧
      t.regs .nat [] "pid" = some (fun _ => p) ∧
      t.regs .nat [] "total_tiles" = some (fun _ => tiles g) ∧
      t.regs .nat [] "num_pid" = some (fun _ => grid g) := by
  simp [prologue,statements,ringAt,run,step,FP.Structural.evalExpr,FP.Structural.evalOp,
    FP.Structural.numeric,grid_set,memoryView,tiles]
  funext u
  change (g.rows + 256 - 1) / 256 * ((g.cols + 128 - 1) / 128) = _
  rw [show g.rows + 256 - 1 = g.rows + 255 by omega,show g.cols + 128 - 1 = g.cols + 127 by omega]

/-- Each addressed word returned by a persistent CTA comes from the original
rank-local scatter allocation, folded in the pinned sender order. This covers
all positive grids including partial row and column tiles. -/
theorem live_output (g : Geometry) (r : Fin g.ranks) (p : Fin (grid g)) (mem : DistState) :
    ∃ f, exec VeriTile.Interp.realAlgebra
        (ringAt "scatter" "output" g.rows g.cols r g.ranks 256 128)
        (memoryView r p (grid g) mem) = some f ∧
      ∀ u : Coordinate g.rows g.cols, index u ∈ visits p (tiles g) (grid g) →
        (f.mem "output" (u.1.val*g.cols+u.2.val)).read .bf16 =
          ((foldValues (fun q => (cellValue mem (scatterSlot r q u.1 u.2)).getD 0) (senders r) : ℝ) : WithBot ℝ) := by
  obtain ⟨t, pre, hp, ht, hg⟩ := prologue_registers g r p mem
  obtain ⟨cols,input,output,memEq⟩ := prologue_layout _ _ _ _ _ _ pre
  have read : Reads r mem t := by intro k; rw [memEq]; rfl
  have nz : tileCols g.cols ≠ 0 := by
    have bound := lt_of_lt_of_le p.isLt (min_le_left (tiles g) g.sms)
    intro h
    change p.val < ((g.rows + 255) / 256) * tileCols g.cols at bound
    simp [h] at bound
  obtain ⟨f,ran,outputs,_⟩ := range_output (rows := g.rows) (cols := g.cols) r mem p (tiles g) (grid g)
    (Nat.zero_lt_of_lt p.isLt) nz t (Layout.mk cols input output) read
  refine ⟨f,?_,outputs⟩
  let body := tileBody g.ranks g.rows g.cols r
  let loop := ComputeStmt.forRangeDyn "tile_id" (.ref .nat [] "pid")
    (.ref .nat [] "total_tiles") (.ref .nat [] "num_pid") body
  change run model (((statements g.ranks g.rows g.cols r).take 7) ++ [loop]) (memoryView r p (grid g) mem) = _
  rw [run_append]
  change (prologue g.ranks g.rows g.cols r (memoryView r p (grid g) mem)).bind _ = _
  rw [pre]
  simp only [Option.bind_some,run]
  change (step model loop t).bind some = _
  calc
    _ = step model loop t := by cases step model loop t <;> rfl
    _ = _ := by simpa only [loop,body,step,FP.Structural.evalOp,hp,ht,hg,Option.bind_some,bind,Option.bind] using ran

#axiomsClean live_output
#print_trust_assumptions live_output

end
end VeriTile.Bench.T05.CapExecution
