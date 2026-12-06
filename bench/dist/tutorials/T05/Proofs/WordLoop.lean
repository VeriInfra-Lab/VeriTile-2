import bench.dist.tutorials.T05.Proofs.AlignedFootprint

/-! Execution of the outer grid-stride loop in the pinned default K10. -/
namespace VeriTile.Bench.T05.Aligned
open VeriTile.Triton VeriTile.Interp VeriTile.Tests.T05Pilot
set_option maxRecDepth 16000
set_option maxHeartbeats 450000

private abbrev wordAlgebra := FPValue.partialAlgebra .bf16
private abbrev WordState := State (Option BF16.Word)

private def statements {inputRegion : RegionName} (n rows cols rank : Nat) : List QStmt :=
  let .mk _ _ code := ringAt.mirror inputRegion "output" rows cols rank n 256 64
  code

/-- Body of the default grid-stride loop in the reflected K10 quotation. -/
def wordTileBody (n rows cols rank : Nat) : List QStmt :=
  match (statements (inputRegion := "scatter") n rows cols rank)[7]? with
  | some (QStmt.forRangeDyn _ _ _ _ body) => body
  | _ => []

/-- Execute both descriptor creations and all five launch-register assignments
of the reflected K10 before entering its outer range. -/
def wordPrologueFrom {inputRegion : RegionName} (n rows cols rank : Nat) (s : State (Option BF16.Word)) : Option (State (Option BF16.Word)) :=
  run wordAlgebra ((statements (inputRegion := inputRegion) n rows cols rank).take 7) s

private theorem step_loop (rows cols : Nat) (pid : Fin (Whole.tiles rows cols))
    (body : List QStmt) (s : WordState)
    (h₁ : s.getReg .nat [] "pid" = some (fun _ => pid.val))
    (h₂ : s.getReg .nat [] "total_tiles" = some (fun _ => Whole.tiles rows cols))
    (h₃ : s.getReg .nat [] "num_pid" = some (fun _ => Whole.tiles rows cols)) :
    step wordAlgebra (.forRangeDyn "tile_id" (.ref .nat [] "pid") (.ref .nat [] "total_tiles")
      (.ref .nat [] "num_pid") body) s =
      run wordAlgebra body (s.setReg "tile_id" .nat [] (fun _ => pid.val)) := by
  simpa only [step,VeriTile.Interp.evalOp,h₁,h₂,h₃,Option.bind_some,bind,Option.bind]
    using default_word_loop rows cols pid body s

private theorem get_same (s : WordState) (d : TileDType) (sh : TileShape) (name : RegName)
    (v : FP.Structural.Values (Option BF16.Word) d sh) :
    (s.setReg name d sh v).getReg d sh name = some v := by simp [State.getReg,State.setReg]
private theorem get_other (s : WordState) (d e : TileDType) (sh sh' : TileShape) (name other : RegName)
    (v : FP.Structural.Values (Option BF16.Word) d sh) (diff : name ≠ other) :
    (s.setReg name d sh v).getReg e sh' other = s.getReg e sh' other := by
  simp [State.getReg,State.setReg,Std.HashMap.getElem?_insert,diff]
private theorem pid_set (s : WordState) (n d sh v) :
    (s.setReg n d sh v).pids = s.pids := rfl
private theorem grid_set (s : WordState) (n d sh v) :
    (s.setReg n d sh v).numPids = s.numPids := rfl
private theorem read_set (s : WordState) (n d sh v) :
    (s.setReg n d sh v).read = s.read := rfl

/-- The reflected prologue overwrites the loop registers from the launch grid,
regardless of the initial register contents. -/
theorem word_prologue_registers_from {inputRegion : RegionName} (n rows cols rank : Nat) (pid : Fin (Whole.tiles rows cols))
    (s : State (Option BF16.Word)) (id : s.pids 0 = pid.val) (grid : s.numPids 0 = Whole.tiles rows cols) :
    ∃ t, wordPrologueFrom (inputRegion := inputRegion) n rows cols rank s = some t ∧
      t.getReg .nat [] "pid" = some (fun _ => pid.val) ∧
      t.getReg .nat [] "total_tiles" = some (fun _ => Whole.tiles rows cols) ∧
      t.getReg .nat [] "num_pid" = some (fun _ => Whole.tiles rows cols) := by
  have rowEq : rows + 256 - 1 = rows + 255 := by omega
  have colEq : cols + 64 - 1 = cols + 63 := by omega
  simp [wordPrologueFrom,statements,ringAt.mirror,run,step,VeriTile.Interp.evalExpr,VeriTile.Interp.evalOp,
    Interp.numeric,get_same,get_other,pid_set,grid_set,Whole.tiles,id,grid]
  funext u
  change (rows + 256 - 1) / 256 * ((cols + 64 - 1) / 64) = _
  rw [rowEq,colEq]

/-- The same prologue state fixes the two BF16 descriptor layouts and the
column tile count. It leaves every physical word in the input state intact. -/
theorem word_prologue_layout_from {inputRegion : RegionName} (n rows cols rank : Nat) (s t : State (Option BF16.Word))
    (pre : wordPrologueFrom (inputRegion := inputRegion) n rows cols rank s = some t) :
    t.getReg .nat [] "num_tiles_n" = some (fun _ => (cols + 63) / 64) ∧
    t.getReg .blockPtr [256,64] "c_desc" =
      some (fun _ => ⟨inputRegion,0,[rows * n,cols],[256,64],[cols,1],[0,0]⟩) ∧
    t.getReg .blockPtr [256,64] "output_desc" =
      some (fun _ => ⟨"output",0,[rows,cols],[256,64],[cols,1],[0,0]⟩) ∧
    t.read = s.read := by
  simp [wordPrologueFrom,statements,ringAt.mirror,run,step,VeriTile.Interp.evalExpr,
    VeriTile.Interp.evalOp,Interp.numeric,get_same,get_other,pid_set,grid_set] at pre
  subst t
  simp [get_same,get_other,read_set]
  funext u
  change (cols + 64 - 1) / 64 = (cols + 63) / 64
  omega

private theorem run_append (xs ys : List QStmt) (s : WordState) :
    run wordAlgebra (xs ++ ys) s = (run wordAlgebra xs s).bind (fun t => run wordAlgebra ys t) := by
  induction xs generalizing s with
  | nil => simp [run]
  | cons x xs ih =>
    simp only [List.cons_append,run]
    cases step wordAlgebra x s <;> simp [ih]

/-- From an arbitrary executable BF16 state with a valid default-grid PID,
the whole quoted K10 executes its seven prologue statements (inputRegion := "scatter") and then its
own tile body once. Both sides return the same failure or final state. -/
theorem word_kernel_tile_from {inputRegion : RegionName} (n rows cols rank : Nat) (pid : Fin (Whole.tiles rows cols))
    (s : State (Option BF16.Word)) (id : s.pids 0 = pid.val) (grid : s.numPids 0 = Whole.tiles rows cols) :
    ∃ t, wordPrologueFrom (inputRegion := inputRegion) n rows cols rank s = some t ∧
      interp (FPValue.partialAlgebra .bf16) (ringAt.mirror inputRegion "output" rows cols rank n 256 64) s =
      run (FPValue.partialAlgebra .bf16) (wordTileBody n rows cols rank) (t.setReg "tile_id" .nat [] (fun _ => pid.val)) := by
  obtain ⟨t, pre, hp, ht, hg⟩ := word_prologue_registers_from (inputRegion := inputRegion) n rows cols rank pid s id grid
  refine ⟨t, pre, ?_⟩
  let body := wordTileBody n rows cols rank
  let loop := QStmt.forRangeDyn "tile_id" (.ref .nat [] "pid")
    (.ref .nat [] "total_tiles") (.ref .nat [] "num_pid") body
  change run wordAlgebra (((statements (inputRegion := inputRegion) n rows cols rank).take 7) ++ [loop]) s = _
  rw [run_append]
  change (wordPrologueFrom (inputRegion := inputRegion) n rows cols rank s).bind _ = _
  rw [pre]
  simp only [Option.bind_some,run]
  change (step wordAlgebra loop t).bind some = _
  calc
    _ = step wordAlgebra loop t := by cases step wordAlgebra loop t <;> rfl
    _ = _ := step_loop rows cols pid body t hp ht hg

#axiomsClean word_prologue_registers_from
#axiomsClean word_prologue_layout_from
#axiomsClean word_kernel_tile_from
#print_trust_assumptions word_kernel_tile_from
abbrev wordPrologue := @wordPrologueFrom ("scatter" : RegionName)

theorem word_prologue_registers : type_of% (@word_prologue_registers_from ("scatter" : RegionName)) := (@word_prologue_registers_from ("scatter" : RegionName))

theorem word_prologue_layout : type_of% (@word_prologue_layout_from ("scatter" : RegionName)) := (@word_prologue_layout_from ("scatter" : RegionName))

theorem word_kernel_tile : type_of% (@word_kernel_tile_from ("scatter" : RegionName)) := (@word_kernel_tile_from ("scatter" : RegionName))

end VeriTile.Bench.T05.Aligned
