import bench.dist.tutorials.T05.Proofs.WordLoop

namespace VeriTile.Bench.T05.BF16
open VeriTile.Triton VeriTile.Interp VeriTile.Tests.T05Pilot

private def alignedSeed (sender row col : Nat) : Nat :=
  if sender = 0 then 1 + row % 2 + col % 2 else 8 + 2 * (row % 3) + col % 4

/-- Run the complete quoted K10 on PID 1 of two: 256 whole rows and
72 columns, so its second 256×64 column tile contains eight valid columns.
Check both source shards, the last sender's data register, every accumulator
lane including the padded zeros, all 18,432 destination cells, and the
sentinel beyond the last physical row. -/
def alignedSourceTile (rank : Fin 2) : Bool := Id.run do
  let rows := 256
  let cols := 72
  let encode (v : Nat) := FP.round .bf16 .ieeeValue v
  let seed (i : Nat) := encode (alignedSeed (i / (rows * cols)) (i / cols % rows) (i % cols))
  let state : State (Option Word) := {
    init := fun r i => .mk .bf16 (some (if r == "scatter" then seed i else encode 31))
    pids := fun _ => 1
    numPids := fun _ => 2
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let kernel := ringAt.mirror "scatter" "out" rows cols rank 2 256 64
  let some final := interp (FPValue.partialAlgebra .bf16) kernel state | return Bool.false
  let some data := final.getReg .bf16 [256,64] "data" | return Bool.false
  let some accum := final.getReg .bf16 [256,64] "accum" | return Bool.false
  let raw (r : RegionName) (i : Nat) := ((final.read r i).read .bf16).map FP.Value.raw
  let check (w : Option Word) (v : Nat) := w.map FP.Value.raw == some (encode v).raw
  let expected (r c : Nat) := alignedSeed 0 r c + alignedSeed 1 r c
  let allLanes := (List.finRange 256).all fun row => (List.finRange 64).all fun lane =>
    let r := row.val
    let c := 64 + lane.val
    let valid := c < cols
    check (data (row,lane,PUnit.unit)) (if valid then alignedSeed rank r c else 0) &&
      check (accum (row,lane,PUnit.unit)) (if valid then expected r c else 0)
  let memory := (List.range rows).all fun row => (List.range cols).all fun col =>
    let i := row * cols + col
    raw "scatter" i == some (encode (alignedSeed 0 row col)).raw &&
      raw "scatter" (rows * cols + i) == some (encode (alignedSeed 1 row col)).raw &&
      raw "out" i == some (encode (if col < 64 then 31 else expected row col)).raw
  return allLanes && memory && raw "out" (rows * cols) == some (encode 31).raw

#guard alignedSourceTile 0
#guard alignedSourceTile 1

end VeriTile.Bench.T05.BF16

namespace VeriTile.Bench.T05.Aligned
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot

/-- In the last column block both source shards contribute column 71.
Offset 72 is the next row's column zero and belongs to the other CTA. -/
theorem last_column (s : BlockState) (id : s.pids 0 = 1) (grid : s.numPids 0 = 2) :
    let rank : Fin 2 := 0
    ⟨.global 0,"scatter",71⟩ ∈ sourceReads rank 256 72 1 s ∧
    ⟨.global 0,"scatter",256*72+71⟩ ∈ sourceReads rank 256 72 1 s ∧
    ⟨.global 0,"output",71⟩ ∈ sourceWrites rank 256 72 1 s ∧
    ⟨.global 0,"scatter",72⟩ ∉ sourceReads rank 256 72 1 s ∧
    ⟨.global 0,"output",72⟩ ∉ sourceWrites rank 256 72 1 s := by
  let rank : Fin 2 := 0
  let pid : Fin (Whole.tiles 256 72) := ⟨1,by decide⟩
  change _ ∈ sourceReads rank 256 72 pid s ∧ _ ∈ sourceReads rank 256 72 pid s ∧
    _ ∈ sourceWrites rank 256 72 pid s ∧ _ ∉ sourceReads rank 256 72 pid s ∧ _ ∉ sourceWrites rank 256 72 pid s
  rw [source_reads_exact rank (by decide) pid s id grid,source_writes_exact rank pid s id grid]
  refine ⟨⟨(0,71),0,rfl,rfl⟩,⟨(0,71),1,rfl,rfl⟩,⟨(0,71),rfl,rfl⟩,?_,?_⟩
  · rintro ⟨⟨i,j⟩,src,owns,addr⟩
    have off := congrArg Addr.offset addr
    have bound := j.isLt
    change i.val / 256 * 2 + j.val / 64 = 1 at owns
    change 72 = (src.val*256+i.val)*72+j.val at off
    omega
  · rintro ⟨⟨i,j⟩,owns,addr⟩
    have off := congrArg Addr.offset addr
    have bound := j.isLt
    change i.val / 256 * 2 + j.val / 64 = 1 at owns
    change 72 = i.val*72+j.val at off
    omega

/-- The tutorial’s own 256×64 shape has PID zero of one. The last
physical cell of each descriptor is present on both sides of the exact
set equalities for one concrete rank with two senders. -/
theorem default_shape :
    let r := (1 : Fin 2)
    let s := (default : BlockState)
    let reads := sourceReads r 256 64 0 s
    let writes := sourceWrites r 256 64 0 s
    reads = @readsOf 2 256 64 r 0 ∧ writes = @writesOf 2 256 64 r 0 ∧
      ⟨.global 1,"scatter",32767⟩ ∈ reads ∧ ⟨.global 1,"output",16383⟩ ∈ writes := by
  dsimp only
  let pid := (⟨0,by decide⟩ : Fin (Whole.tiles 256 64))
  let s := (default : BlockState)
  have hr := source_reads_exact (1 : Fin 2) (by decide : 256 ∣ 256) pid s rfl rfl
  have hw := source_writes_exact (1 : Fin 2) pid s rfl rfl
  refine ⟨hr,hw,?_,?_⟩
  · rw [hr]; exact ⟨(255,63),1,rfl,rfl⟩
  · rw [hw]; exact ⟨(255,63),rfl,rfl⟩

#axiomsClean default_shape
#axiomsClean last_column
#print_trust_assumptions last_column
end VeriTile.Bench.T05.Aligned

namespace VeriTile.Bench.T05.Aligned
open VeriTile.Triton VeriTile.Interp

/-- The last column CTA starts with deliberately stale loop registers. Its
quoted prologue loads the real PID and grid, and its two senders contribute
three and five to the last word. The preceding column and exterior stay at 19. -/
private def lastCtaResult (stride : Nat) : Option (Nat × Nat × Nat) := do
  let encode (v : Nat) := FP.round .bf16 .ieeeValue v
  let s : State (Option BF16.Word) := {
    init := fun r i => .mk .bf16 (some (encode (if r == "scatter" then
      if i < 256 * 65 then 3 else 5 else 19)))
    pids := fun _ => 1
    numPids := fun _ => stride
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let stale := ((s.setReg "pid" .nat [] (fun _ => 0)).setReg "total_tiles" .nat []
    (fun _ => 0)).setReg "num_pid" .nat [] (fun _ => 0)
  let final ← interp (FPValue.partialAlgebra .bf16)
    (ringAt.mirror "scatter" "output" 256 65 1 2 256 64) stale
  let raw (i : Nat) := ((final.read "output" i).read .bf16).map FP.Value.raw
  return (← raw 63, ← raw (256 * 65 - 1), ← raw (256 * 65))

#guard lastCtaResult 2 == some ((FP.round .bf16 .ieeeValue 19).raw,
  (FP.round .bf16 .ieeeValue 8).raw, (FP.round .bf16 .ieeeValue 19).raw)
-- A zero launch stride executes no tile, so even the last valid output stays at 19.
#guard lastCtaResult 0 == some ((FP.round .bf16 .ieeeValue 19).raw,
  (FP.round .bf16 .ieeeValue 19).raw, (FP.round .bf16 .ieeeValue 19).raw)
end VeriTile.Bench.T05.Aligned
