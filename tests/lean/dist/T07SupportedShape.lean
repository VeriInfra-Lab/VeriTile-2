import bench.dist.tutorials.T07.Contract

/-! K17 supported-shape clients and the committed ch reproducer. The original
host omits local_world_size when launching K17, whose default is 8. Both the
explicit 4/2 specialization and the default-8 16/8 geometry are exercised. -/
namespace VeriTile.Bench.T07.SupportedClient
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
set_option maxRecDepth 60000
set_option maxHeartbeats 2500000
private def unmodified (world localSize rank rows : Nat) := originalConsumer "A" "B" "C" "ready" "comm"
  (world*rows) 256 64 rank world 128 256 64 8 131 1 localSize (by decide)
private def originalIter (world localSize rank rows : Nat) := match (unmodified world localSize rank rows).nodes with
  | [.code _,.loop _ _ iter] => iter
  | _ => []
private def yes (world localSize rank rows : Nat) := match originalIter world localSize rank rows with
  | [.code _,.branch _ yes [],.code _] => yes | _ => []

private def sourceRegs (world localSize rank rows pid : Nat) : Option BlockState := do
  let [.code pre,.loop _ _ [.code top,.branch _ (.code select :: _) [],.code _]] := (unmodified world localSize rank rows).nodes | none
  let arg := {Concurrent.args pid with agent := .cta ⟨rank,[pid]⟩, numRanks := world}
  let ds := {Concurrent.host rows 64 with numRanks := world}
  let view := {ds.view arg.agent with numPids := fun ax => if ax=0 then min 131 (Geometry.cdiv (world*rows) 128) else 1}
  let entry := view.setReg "M" .int [] (Tile.scalar ((world*rows : Nat):Int))
  [pre,top,select].foldlM (fun t ss => ss.foldlM (fun u cmd => Concurrent.evalStage 3 cmd u) t) entry
def selection (world localSize rank rows pid : Nat) : Option (Int × Int × Int) := do
  let t ← sourceRegs world localSize rank rows pid
  let reg (name : RegName) := (t.regs .int [] name).map (·.data PUnit.unit)
  return (← reg "offs_am",← reg "rank_beg",← reg "rank_end")
def sourceWait (bounded : Bool) (world localSize rank rows pid : Nat) : Option (Option Event) := do
  let .code _ :: site :: _ := yes world localSize rank rows | none
  let cfg := {Concurrent.args pid with agent := .cta ⟨rank,[pid]⟩, numRanks := world, signalRegion := fun p => if p.region="ready" ∧ (bounded = Bool.false ∨ p.offset < world) then some .int64 else none}
  let pc : Cursor := {(unmodified world localSize rank rows).start with work := [.code [site]]}
  let cut ← pc.prepare cfg (← sourceRegs world localSize rank rows pid)
  return cut.next.map (·.1.head.event)
theorem covering : [0,1,2,3,4].map (selection 4 2 2 129) =
    [some (512,3,3),some (640,4,3),some (768,5,3),some (896,6,3),some (0,0,0)] := by rfl'
theorem missing_wait : sourceWait Bool.false 4 2 2 129 1 = some none := by rfl'
theorem rejected_wait : sourceWait Bool.true 4 2 2 129 1 = none := by rfl'
theorem active_wait : sourceWait Bool.true 4 2 2 129 0 = some (some (.wait (.word ⟨.global 2,"ready",3⟩) .eq 1 (.atomic .gpu .acquire))) := by rfl'
/-- The upstream host omits local_world_size and K17 defaults to eight. 16 PEs
with PE8 and an actual 17-tile grid expose the same short-rank-tile defect. -/
theorem default_eight : selection 16 8 8 129 0 = some (2048,15,15) ∧
    selection 16 8 8 129 1 = some (2176,16,15) ∧ sourceWait Bool.true 16 8 8 129 1 = none := by
  exact ⟨by rfl',by rfl',by rfl'⟩

/-- Every K17 program in the pinned host's 17-program grid runs the original
selection code. The valid row starts are 0, 128, …, 2048. -/
theorem default_eight_grid :
    (List.range 17).map (fun pid => (selection 16 8 8 129 pid).map Prod.fst) =
      [some 2048, some 2176, some 2304, some 2432, some 2560, some 2688,
       some 2816, some 2944, some 3072, some 3200, some 3328, some 3456,
       some 3584, some 3712, some 3840, some 3968, some 0] := by rfl'

/-- Exactly 15 valid row tiles have no writer in this one-column grid. -/
theorem default_eight_missing :
    let starts := (List.range 17).map (fun pid => (selection 16 8 8 129 pid).map Prod.fst)
    (List.range 17).filter (fun tile => !(starts.contains (some (128 * (tile : Int))))) =
      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] := by
  simp only [default_eight_grid]
  decide

theorem default_eight_waits : sourceWait Bool.true 16 8 8 129 0 =
    some (some (.wait (.word ⟨.global 8,"ready",15⟩) .eq 1 (.atomic .gpu .acquire))) ∧
    sourceWait Bool.false 16 8 8 129 1 = some none := by exact ⟨by rfl',by rfl'⟩

theorem unsupported : ¬ Geometry.Supported 4 2 129 128 ∧ ¬ Geometry.Supported 5 2 128 128 := by unfold Geometry.Supported Geometry.Aligned; decide
/-- A real scalar source interval straddles PE0/PE1 despite the short per-rank
shape. The other exercised tile contains only the last two physical rows. -/
theorem single_tail (fixed : Bool) :
    let b := Geometry.sourceBody fixed 258 256 64 1 2 128 256 64 8 131 1 2 (by decide)
    Geometry.sourceSwizzle b (Geometry.rowEntry 2 2 1 2 3 2) = some 1 ∧
    Geometry.sourceInterval b (Geometry.intervalEntry 2 129 1 0) = some (128,0,1) ∧
    Geometry.sourceSwizzle b (Geometry.rowEntry 2 2 1 0 3 2) = some 2 ∧
    Geometry.sourceInterval b (Geometry.intervalEntry 2 129 2 0) = some (256,1,1) := by
  exact ⟨Geometry.source_row fixed 2 2 129 128 1 256 64 256 64 8 131 1 2 (by decide),
    Geometry.interval_from_source fixed 2 2 129 128 1 256 64 256 64 8 131 1 1 0 (by decide) (by decide),
    Geometry.source_row fixed 2 2 129 128 1 256 64 256 64 8 131 1 0 (by decide),
    Geometry.interval_from_source fixed 2 2 129 128 1 256 64 256 64 8 131 1 2 0 (by decide) (by decide)⟩
/-- Six PEs on three nodes. Both node and local-rank rotations matter; the
second within-rank tile stays second and both rows' endpoints name PE3. -/
theorem three_nodes (fixed : Bool) :
    let b := Geometry.sourceBody fixed 1536 256 64 3 6 128 256 64 8 131 1 2 (by decide)
    Geometry.sourceSwizzle b (Geometry.rowEntry 6 2 3 1 12 2) = some 7 ∧
    Geometry.sourceInterval b (Geometry.intervalEntry 6 256 7 0) = some (896,3,3) := by
  exact ⟨Geometry.source_row fixed 6 2 256 128 3 256 64 256 64 8 131 1 1 (by decide),
    Geometry.interval_from_source fixed 6 2 256 128 3 256 64 256 64 8 131 1 7 0 (by decide) (by decide)⟩

/-- The public domain theorem supplies the actual permutation, the selected
rank interval, and both writers of the same physical tile. -/
theorem two_writer_tile : ∃ p : Equiv.Perm (Fin 3), (p (2 : Fin 3)).val = 1 ∧
    (let off := (p (2 : Fin 3)).val*128
     off/129 ≤ 128/129 ∧ 129/129 ≤ (min (off+128) 258-1)/129) := by
  have domain : Geometry.Supported 2 2 129 128 := Or.inl rfl
  obtain ⟨p,hs⟩ := Geometry.source_wait_coverage Bool.true domain (by decide) (by decide) (by decide)
    (by decide) (1 : Fin 2) 256 64 256 64 8 131 1 0 (by decide)
  obtain ⟨cut,_,_,_,_,writers⟩ := hs (2 : Fin 3)
  have selected := Geometry.source_row Bool.true 2 2 129 128 1 256 64 256 64 8 131 1 2 (by decide)
  have eq : (p (2 : Fin 3)).val = 1 := by
    have atOne : (↑(p (2 : Fin 3)).val : Int) = 1 := Option.some.inj (cut.symm.trans selected)
    omega
  have lo := writers 128 (by norm_num [eq]) (by norm_num [eq]) (by decide)
  have hi := writers 129 (by norm_num [eq]) (by norm_num [eq]) (by decide)
  exact ⟨p,eq,lo.1,hi.2⟩

/-- Host-facing boundary for the checked unmodified K17 reproduction,
an aligned four-rank launch, a single-node tail and the tutorial demo. -/
example :
    Geometry.hostAccepts 4 2 129 128 2 = Bool.false ∧
    Geometry.hostAccepts 4 2 128 128 2 = Bool.true ∧
    Geometry.hostAccepts 4 4 129 128 3 = Bool.true ∧
    Geometry.hostAccepts 128 8 64 128 0 = Bool.false := by decide

#axiomsClean two_writer_tile
#axiomsClean default_eight




/-- Starting with a representable previous ID, the two source cuts at IDs 16
and 19 agree on the rotated row and produce different columns. -/
theorem rotated_group :
    let body := Geometry.sourceBody Bool.true 1282 512 64 1 2 128 256 64 8 132 1 2 (by decide)
    Geometry.sourceGrouped body (Geometry.groupedEntry 11 2 8 132 16) = some (9,0) ∧
    Geometry.sourceGrouped body (Geometry.groupedEntry 11 2 8 132 19) = some (9,1) ∧
    Geometry.sourceSwizzle body (Geometry.rowEntry 2 2 1 9 11 6) = some 4 ∧
    Geometry.sourceInterval body (Geometry.intervalEntry 2 641 4 1) = some (512,0,0) := by
  exact ⟨Geometry.grouped_from_source Bool.true 2 2 1282 128 1 512 64 256 64 8 132 1 11 2 16
      (by decide) (by decide) (by decide) (by decide) (by decide),
    Geometry.grouped_from_source Bool.true 2 2 1282 128 1 512 64 256 64 8 132 1 11 2 19
      (by decide) (by decide) (by decide) (by decide) (by decide),
    Geometry.source_row Bool.true 2 2 641 128 1 512 64 256 64 8 132 1 9 (by decide),
    Geometry.interval_from_source Bool.true 2 2 641 128 1 512 64 256 64 8 132 1 4 1 (by decide) (by decide)⟩

/-- The 22 physical output coordinates are reached exactly once by the
grouped source and the subsequent swizzle, including the short group. -/
theorem tail_grid :
    ∃ perm : Fin 22 ≃ Fin 11 × Fin 2, ∀ t : Fin 22, ∃ pre : Fin 11,
      let body := Geometry.sourceBody Bool.true 1282 512 64 1 2 128 256 64 8 132 1 2 (by decide)
      Geometry.sourceGrouped body (Geometry.groupedEntry 11 2 8 132 t) = some ((pre.val:Int),((perm t).2.val:Int)) ∧
      Geometry.sourceSwizzle body (Geometry.rowEntry 2 2 1 pre 11 6) = some ((perm t).1.val:Int) := by
  exact Geometry.accepted_grouped_tiles (w:=2) (l:=2) (rows:=641) (bm:=128) (rank:=1) (by decide)
    512 64 256 64 8 132 1 (by decide) (by decide) (by decide) (by decide)

/-- Above signed-int32 tile IDs, the actual increment can
produce a negative tile ID on geometry passing the earlier row guard. This is a register
cut with a representable previous ID, independent of GPU allocation limits. -/
theorem wrapped_tile :
    Geometry.hostAccepts 2 2 4194304 128 1 = Bool.true ∧
    (let body := Geometry.sourceBody Bool.true 8388608 16777216 64 1 2 128 256 64 8 132 1 2 (by decide)
     Geometry.nextTileId body (Geometry.groupedEntry 65536 65536 8 132 (2^31)) = some (-2147483648)) := by
  exact ⟨by decide, Geometry.signed_turn Bool.true 2 2 8388608 128 1 16777216 64 256 64 8 132 1 65536 65536 (2^31) (by decide)⟩

/-- For a six-CTA budget, tile ID 19 belongs to the fourth turn of CTA 1.
Its column follows the 3-row final group's divisor. -/
theorem fourth_turn :
    (∃! p : Fin 6 × Nat, p.1.val + 6*p.2 = 19) ∧
    (19%6,19/6) = (1,3) ∧ Grouped.coords 11 2 8 19 = (9,1) := by
  exact ⟨(Grouped.persistent_owner (total:=22) (sms:=6) (tile:=19) (by decide) (by decide)).2.2,
    by decide,by decide⟩

/-- Evaluate the row, column and K tile counts and their row–column product
in the quoted repaired K17 prologue, starting with its scalar shape registers. -/
private def prologueCount (m n bm bn rank world : Nat) : Option Int := do
  let body := Geometry.sourceBody Bool.true m n 64 rank world bm bn 64 8 132 1 world (by decide)
  let some (.code pre) := body.nodes.head? | none
  let shape := (default : BlockState).setReg "M" .int [] (Tile.scalar (m:Int))
  let shape := shape.setReg "N" .int [] (Tile.scalar (n:Int))
  let shape := shape.setReg "K" .int [] (Tile.scalar 64)
  let out ← ((pre.drop 1).take 4).foldlM (fun t cmd => Concurrent.evalStage 1 cmd t) shape
  let count ← out.regs .int [] "num_tiles"
  return count.data PUnit.unit

/-- The public grouped theorem applies to the maximum signed count. At the
next count the quoted product is 2³¹ in S3's integer register and the public
premise rejects it, although the largest zero-based ID still fits int32. -/
theorem count_endpoints :
    prologueCount 2147483647 256 1 256 0 1 = some 2147483647 ∧
    prologueCount 4194304 16777216 128 256 1 2 = some 2147483648 ∧
    Geometry.launchAccepts 1 1 2147483647 1 0 256 64 256 64 132 = Bool.true ∧
    Geometry.launchAccepts 2 2 2097152 128 1 16777216 64 256 64 132 = Bool.false ∧
    (BitVec.ofNat 32 2147483647).toInt = 2147483647 ∧
    (BitVec.ofNat 32 2147483648).toInt = -2147483648 := by
  have _ := Geometry.accepted_launch_tiles (w:=1) (l:=1) (rows:=1) (bm:=128) (rank:=0)
    (N:=0) (K:=64) (bn:=256) (bk:=64) (sms:=132) (by decide) 1
  have _ := Geometry.accepted_grouped_tiles (w:=1) (l:=1) (rows:=2147483647) (bm:=1) (rank:=0)
    (by decide) 256 64 256 64 8 132 1 (by decide) (by decide) (by decide) (by decide)
  fail_if_success
    have _ := Geometry.accepted_grouped_tiles (w:=2) (l:=2) (rows:=2097152) (bm:=128) (rank:=1)
      (by decide) 16777216 64 256 64 8 132 1 (by decide) (by decide) (by decide) (by decide)
  exact ⟨by rfl', by rfl', by decide, by decide, by decide, by decide⟩

#axiomsClean count_endpoints

#axiomsClean fourth_turn

#axiomsClean rotated_group
#axiomsClean tail_grid
#axiomsClean wrapped_tile

#axiomsClean default_eight_grid
#axiomsClean default_eight_missing
#axiomsClean default_eight_waits
#axiomsClean covering
#axiomsClean missing_wait
#axiomsClean rejected_wait
#axiomsClean active_wait
#axiomsClean single_tail
#axiomsClean three_nodes
#print_trust_assumptions default_eight
end
end VeriTile.Bench.T07.SupportedClient

namespace VeriTile.Bench.T07.PersistentClient
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
set_option maxRecDepth 60000
set_option maxHeartbeats 800000

private def kernel (k : Nat) := Geometry.sourceBody Bool.true 1282 512 k 1 2 128 256 64 8 6 1 2 (by decide)

/-- Host M/N/K registers and the physical CTA's program ID on a six-CTA grid. -/
private def entry (k pid : Nat) : BlockState :=
  let view := (Concurrent.host 641 k).view (.cta ⟨1,[pid]⟩)
  let geometry := {view with numPids := fun ax => if ax = 0 then 6 else 1}
  (geometry.setReg "M" .int [] (Tile.scalar 1282)).setReg "N" .int [] (Tile.scalar 512)

private def fullCount (k pid : Nat) : Option Nat :=
  Persistent.launchIterations (kernel k) (entry k pid)

/-- 22 tile IDs on six CTAs: at K=128, four CTAs receive four two-block
tiles and two receive three. With K=0 there are no loop bindings. -/
theorem counts : (List.range 6).map (fullCount 128) = [some 8,some 8,some 8,some 8,some 6,some 6] ∧
    fullCount 0 1 = some 0 := by exact ⟨by rfl',by rfl'⟩

/-- Tile 19 belongs to the fourth turn of CTA 1. Its eight actual bindings
cover both K blocks of that turn and satisfy the accepted host's signed bound. -/
theorem fourth_turn : fullCount 128 1 = some 8 ∧
    2 * (19 / 6 + 1) ≤ 8 ∧ 8 < 2^31 ∧ ∃! p : Fin 6 × Nat, p.1.val + 6 * p.2 = 19 := by
  have reached : fullCount 128 1 = some 8 := by rfl'
  refine ⟨reached, ?_⟩
  let sms : Fin (2^31) := ⟨6,by decide⟩
  let t : Fin (Geometry.cdiv (2*641) 128 * Geometry.cdiv 512 256) := ⟨19,by decide⟩
  exact Persistent.launch_owner_iterations (w:=2) (l:=2) (rows:=641) (bm:=128) (rank:=1) (N:=512) (K:=128)
    (bn:=256) (bk:=64) (sms:=sms) (value:=1) (by decide) t (entry 128 1) (by rfl') (by rfl') (by rfl') (by rfl') reached

#axiomsClean counts
#axiomsClean fourth_turn
private noncomputable def observed (w rows bm rank row : Nat) : Option Int :=
  let body := Geometry.sourceBody Bool.true (w*rows) 256 64 rank w bm 256 64 8 132 1 w (by decide)
  Geometry.sourceSwizzle body (Geometry.rowEntry w w rank row (Geometry.cdiv (w*rows) bm) (Geometry.cdiv rows bm))
theorem small_block_wrap : Geometry.launchAccepts 2 2 (2^30-1) 1 1 256 64 256 64 132 = Bool.true ∧
    observed 2 (2^30-1) 1 1 (2^30+1) = some 2 ∧
    (BitVec.ofNat 32 ((2^30+1)+(2^30-1))).toInt = -2147483648 := by
  exact ⟨by decide,by
    unfold observed
    rw [Geometry.source_row Bool.true 2 2 (2^30-1) 1 1 256 64 256 64 8 132 1 (2^30+1) (by decide)
      (by decide) (by decide) (by decide) (by decide)]
    decide,by decide⟩
theorem wide_rank_wrap : Geometry.launchAccepts (2^31-16) (2^31-16) 1 16 (2^31-17) 256 64 256 64 132 = Bool.true ∧
    observed (2^31-16) 1 16 (2^31-17) 17 = some 16 ∧
    (BitVec.ofNat 32 (17+(2^31-17)*1)).toInt = -2147483648 := by
  exact ⟨by decide,by
    unfold observed
    rw [Geometry.source_row Bool.true (2^31-16) (2^31-16) 1 16 (2^31-17) 256 64 256 64 8 132 1 17 (by decide)
      (by decide) (by decide) (by decide) (by decide)]
    decide,by decide⟩

/-- Read all six values from the full K17 source for the fourth-turn fixture,
then instantiate the signed-width theorem on that same physical entry. -/
theorem source_words :
    Persistent.observedValues (kernel 128) (entry 128 1) = some (11,2,2,22,16,8) ∧
    (11,2,2,22,16,8) = Persistent.prologue32 1282 512 128 128 256 64 6 1 := by
  have reached : fullCount 128 1 = some 8 := by rfl'
  have seen : Persistent.observedValues (kernel 128) (entry 128 1) = some (11,2,2,22,16,8) :=
    Persistent.observedValues_of_launch (w:=2) (l:=2) (rows:=641) (bm:=128) (rank:=1) (n:=512)
      (k:=128) (bn:=256) (bk:=64) (v:=1) (sms:=⟨6,by decide⟩) (by decide) (entry 128 1)
      (by rfl') (by rfl') (by rfl') reached
  refine ⟨seen,?_⟩
  have hpid : (entry 128 1).pids 0 < 6 := by
    have : (entry 128 1).pids 0 = 1 := by rfl'
    omega
  exact Persistent.source_prologue32 (w:=2) (l:=2) (rows:=641) (bm:=128) (rank:=1) (n:=512)
    (k:=128) (bn:=256) (bk:=64) (v:=1) (sms:=⟨6,by decide⟩) (by decide) (entry 128 1)
    hpid (by rfl') (by rfl') (by rfl') seen

/-- The largest legal count (for which `Geometry.launchAccepts` holds) survives
signed multiplication and ceiling division. The zero-size branch also covers the
model edge of a block-size operand at 2³¹. -/
theorem signed_edges :
    Persistent.prologue32 (2^31-1) 256 64 1 256 64 132 0 =
      (2147483647,1,1,2147483647,8,((2147483647/132+1 : Nat) : Int)) ∧
    Geometry.launchAccepts 1 1 16 16 0 0 0 (2^31) (2^31) 4 = Bool.true ∧
    Persistent.prologue32 16 0 0 16 (2^31) (2^31) 4 0 = (1,0,0,0,0,0) := by
  exact ⟨by decide,by decide,by decide⟩

#axiomsClean small_block_wrap
#axiomsClean wide_rank_wrap
#axiomsClean source_words
#axiomsClean signed_edges

/-- The named host-domain swizzle shape bound rejects both single-node wrap
counterexamples (`small_block_wrap` at BM=1 and `wide_rank_wrap` at BM=16). -/
theorem swizzle_bound_excludes_wraps :
    ¬ Geometry.swizzleShapeBound 2 2 (2^30 - 1) 1 ∧
    ¬ Geometry.swizzleShapeBound (2^31 - 16) (2^31 - 16) 1 16 := by
  exact ⟨by decide, by decide⟩

/-- The swizzle shape bound admits valid single-node BM=1 geometries (BM=1 is
not excluded by any frontend rule; no backend compilation claim is made) as well
as standard single-node and multi-node launches, and equates the quoted swizzle
to signed-width `swizzle32`. -/
theorem swizzle_bound_examples :
    Geometry.swizzleShapeBound 1 1 (2^31 - 1) 1 ∧
    Geometry.swizzleShapeBound 2 2 (2^29) 1 ∧
    Geometry.swizzleShapeBound 2 2 641 128 ∧
    Geometry.swizzleShapeBound 6 2 256 128 ∧
    Geometry.sourceSwizzle
      (Geometry.sourceBody Bool.true (2 * 2^29) 256 64 1 2 1 256 64 8 132 1 2 (by decide))
      (Geometry.rowEntry 2 2 1 (2^29 + 3) (2^30) (2^29)) =
      some (Persistent.swizzle32 2 2 (2^29) 1 1 (2^29 + 3)) ∧
    Geometry.sourceSwizzle
      (Geometry.sourceBody Bool.true 1536 256 64 3 6 128 256 64 8 131 1 2 (by decide))
      (Geometry.rowEntry 6 2 3 1 12 2) =
      some (Persistent.swizzle32 6 2 256 128 3 1) := by
  refine ⟨by decide, by decide, by decide, by decide, ?_, ?_⟩
  · exact Persistent.source_swizzle32 Bool.true (w := 2) (l := 2) (rows := 2^29) (bm := 1)
      (rank := 1) (n := 256) (k := 64) (bn := 256) (bk := 64) (group := 8) (v := 1)
      (tile := 2^29 + 3) (sms := ⟨132, by decide⟩) (by decide) (by decide) (by decide)
  · exact Persistent.source_swizzle32 Bool.true (w := 6) (l := 2) (rows := 256) (bm := 128)
      (rank := 3) (n := 256) (k := 64) (bn := 256) (bk := 64) (group := 8) (v := 1)
      (tile := 1) (sms := ⟨131, by decide⟩) (by decide) (by decide) (by decide)

#axiomsClean swizzle_bound_excludes_wraps
#axiomsClean swizzle_bound_examples

end
end VeriTile.Bench.T07.PersistentClient
