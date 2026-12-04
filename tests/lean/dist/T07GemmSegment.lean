import bench.dist.tutorials.T07.Proofs.GemmSegment

namespace VeriTile.Tests.T07GemmSegment
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T07.GemmSegment

private def plan (ready : Bool) : TilePlan :=
  ⟨"left","weight","out",130,264,72,128,256,64,128,256,2,ready⟩

private def left (r k : Nat) : ℝ :=
  if r = 129 then (if k = 1 then 2 else if k = 65 then 4 else 0)
  else if r = 130 ∧ k = 0 then 17 else 0
private def right (r k : Nat) : ℝ :=
  if r = 258 then (if k = 1 then 3 else if k = 65 then 5 else 0)
  else if r = 259 ∧ k = 0 then 19 else 0

private noncomputable def fixture (ready : Bool) : BlockState :=
  let s : BlockState := { (default : BlockState) with mem := fun r o => MemCell.of .fp16 (some
      (if r.name = "left" then left (o/72) (o%72) else if r.name = "weight" then right (o/72) (o%72) else 73)) }
  let s := s.setReg "a_desc" .blockPtr [128,64] (descriptor "left" 0 130 72 128 64)
  let s := s.setReg "b_desc" .blockPtr [256,64] (descriptor "weight" 0 264 72 256 64)
  let s := s.setReg "c_desc" .blockPtr [128,256] (descriptor "out" 0 130 264 128 256)
  let s := s.setReg "offs_am" .int [] (Tile.scalar 128)
  let s := s.setReg "offs_bn" .int [] (Tile.scalar 256)
  let s := s.setReg "tile_ready" .bool [] (Tile.scalar ready)
  let s := s.setReg "k_tiles" .int [] (Tile.scalar 2)
  let s := s.setReg "ki" .int [] (Tile.scalar 0)
  s.setReg "accumulator" .real [128,256] ⟨fun _ => some 0⟩

private noncomputable def start (r : Bool) := DistState.single (fixture r)
private def actor : Cta := ⟨0,[]⟩
private def kernel (k : Nat) := VeriTile.Bench.T07.repairedConsumer "left" "weight" "out" "ready" "comm"
  130 264 k 1 2 128 256 64 8 1 9 1 (by decide)

private theorem backed (r : Bool) : (plan r).Backed ((start r).view (.cta actor)) left right := by
  constructor <;> intro row _ key hk
  all_goals
    change (((DistState.single (fixture r)).block 0 []).mem _ _).readAs .fp16 = _
    rw [DistState.block_single _ _ (by rfl)]
    change (MemCell.of .fp16 (some _)).readAs .fp16 = _
    rw [MemCell.readAs_of_same]
    change key < 72 at hk
  · change some (some (left ((row*72+key)/72) ((row*72+key)%72))) = some (some (left row key))
    have div : (row*72+key)/72 = row := by omega
    simp [div,Nat.mod_eq_of_lt hk]
  · change some (some (right ((row*72+key)/72) ((row*72+key)%72))) = some (some (right row key))
    have div : (row*72+key)/72 = row := by omega
    simp [div,Nat.mod_eq_of_lt hk]

private theorem reference : (plan Bool.true).result left right ((1:Fin 128),(2:Fin 256),PUnit.unit) = 26 := by
  change (∑ k ∈ Finset.range 72, left 129 k * right 258 k) = 26
  have summands (k : Nat) : left 129 k * right 258 k =
      (if k = 1 then 6 else 0) + (if k = 65 then 20 else 0) := by
    by_cases one : k = 1
    · subst k; norm_num [left,right]
    by_cases late : k = 65
    · subst k; norm_num [left,right]
    simp [left,right,one,late]
  simp_rw [summands]
  rw [Finset.sum_add_distrib]
  norm_num

/-- Both K blocks contribute (6 and 20). The excluded ninth tail lane would instead
consume 17 and 19, and the first excluded output column aliases the next row's guard 73. -/
theorem host_client (r : Bool) :
    ∃ out, (Segment.ofStmts (.cta actor) (TilePlan.sourceTile (kernel 72) 2)).run (start r) = some out ∧
      (out.view (.cta actor)).mem "out" (129*264+258) = MemCell.of .fp16 (some (if r then 26 else 0)) ∧
      (out.view (.cta actor)).mem "out" (129*264) = MemCell.of .fp16 (some 73) := by
  let p := plan r
  have live : p.Live ((start r).view (.cta actor)) := ⟨⟨rfl,rfl,rfl⟩,rfl,rfl,rfl,rfl⟩
  obtain ⟨out,ran,_,write,frame⟩ := p.tile_run "ready" "comm" 1 2 8 1 9 1 (by decide) actor (start r) left right ⟨fun _ => some 0⟩
    live (backed r) (by norm_num [p,plan]) (by change 0 < 72; decide) (by change 0 < 64; decide) rfl rfl (fun _ _ => rfl)
  refine ⟨out,ran,?_,?_⟩
  · have w := write ((1:Fin 128),(2:Fin 256),PUnit.unit) (by change 128+1<130 ∧ 256+2<264; decide)
    change (out.view (.cta actor)).mem "out" (129*264+258) = MemCell.of .fp16 (some ((plan r).result left right ((1:Fin 128),(2:Fin 256),PUnit.unit))) at w
    rw [w]; cases r
    · rfl
    · rw [reference]; rfl
  · apply (frame "out" (129*264) _).trans
    · rfl
    · intro i inside hit
      obtain ⟨_,bound⟩ := inside
      change 256 + i.2.1.val < 264 at bound
      have eq := hit.2; change 129*264 = (128+i.1.val)*264+(256+i.2.1.val) at eq
      omega

theorem poison :
    ((start Bool.true).view (.cta actor)).mem "left" (129*72+72) = MemCell.of .fp16 (some 17) ∧
    ((start Bool.true).view (.cta actor)).mem "weight" (258*72+72) = MemCell.of .fp16 (some 19) := by
  constructor <;> rfl

example := host_client Bool.true
example := host_client Bool.false
#axiomsClean host_client
#axiomsClean poison


/-- Instantiate the other handoff providers on the same 130×264×72 geometry.
The descriptor test starts with K and N registers only. -/
private noncomputable def arguments : BlockState :=
  ((default : BlockState).setReg "K" .int [] (Tile.scalar 72)).setReg "N" .int [] (Tile.scalar 264)

example : ∃ out, (Segment.ofStmts (.cta actor) (plan Bool.true).setup).run (DistState.single arguments) = some out ∧
    (plan Bool.true).descriptors (out.view (.cta actor)) :=
  (plan Bool.true).descriptor_setup actor (DistState.single arguments) rfl rfl

example : stepStmt (plan Bool.true).countStmt arguments =
    some (arguments.setReg "k_tiles" .int [] (Tile.scalar 2)) :=
  (plan Bool.true).count_run arguments rfl (by decide)

private noncomputable def initialHeader :=
  (arguments.setReg "k_tiles" .int [] (Tile.scalar 2)).setReg "ki" .int [] (Tile.scalar (-1))

example := (plan Bool.true).first_header initialHeader (-1) rfl rfl (Or.inl rfl)

/-- An already populated C cell at K=0 is left at 73. -/
example : ∃ out, (Segment.ofStmts (.cta actor) (TilePlan.sourceTile
    (kernel 0) 0)).run
    (start Bool.true) = some out ∧ (out.view (.cta actor)).mem "out" 0 = MemCell.of .fp16 (some 73) := by
  obtain ⟨out,ran,mem⟩ := TilePlan.zero_blocks (kernel 0) actor (start Bool.true)
  refine ⟨out,ran,?_⟩
  rw [mem]; rfl

end VeriTile.Tests.T07GemmSegment
