import bench.dist.tutorials.T05.Proofs.SourceWords

namespace VeriTile.Bench.T05.BF16
open VeriTile.Dist VeriTile.Interp VeriTile.Tests.T05Pilot VeriTile.Triton

/-- The first word of the next source shard, at row 257, column zero of the parent descriptor. -/
def edgeWord : Addr := ⟨.global 0, "scatter", 257 * 64⟩

theorem pilotReadsTileStart : ⟨.global 0, "scatter", 256 * 64⟩ ∈ @readsOf 2 257 64 (0 : Fin 2) 1 :=
  ⟨(⟨256, by decide⟩, 0), 0, rfl, rfl⟩

/-- The pilot's final CTA reads the last logical row of each sender's shard.
The first physical word of sender one's shard belongs to another logical tile. -/
theorem outsidePilotReads : edgeWord ∉ @readsOf 2 257 64 (0 : Fin 2) 1 := by
  rintro ⟨⟨i, j⟩, src, owns, eq⟩
  have off := congrArg Addr.offset eq
  change 257 * 64 = (src.val * 257 + i.val) * 64 + j.val at off
  change i.val / 256 * 1 + j.val / 64 = 1 at owns
  have hi := i.isLt
  have hj := j.isLt
  have last : i.val = 256 := by omega
  fin_cases src <;> norm_num [last] at off <;> omega

/-- When a shard consists of whole row tiles, every row of any tile starting
inside it stays in that sender's shard. This bound concerns row addresses. -/
theorem alignedRowsStayInShard (rows blockRows src tile lane : Nat)
    (aligned : blockRows ∣ rows) (tileInside : tile * blockRows < rows)
    (laneInside : lane < blockRows) :
    src * rows + tile * blockRows + lane < (src + 1) * rows := by
  obtain ⟨blocks, h⟩ := aligned
  have stop : tile < blocks := by
    by_contra! le
    have bound := Nat.mul_le_mul_right blockRows le
    rw [h, Nat.mul_comm blockRows blocks] at tileInside
    omega
  have bound := Nat.mul_le_mul_right blockRows (Nat.succ_le_of_lt stop)
  rw [Nat.succ_mul, ← Nat.mul_comm blockRows blocks, ← h] at bound
  rw [Nat.succ_mul]
  omega

/-- Run the unchanged K10 descriptor body on CTA 1 of 2. Only the first word of
sender one's physical shard varies. Inspect data and accumulator lane (1,0),
the valid destination word (256,0), and the sentinel beyond the destination.
Also check the stored value across all 64 valid columns of the last destination row. -/
def edgeObservation (probe : Nat) : Option (Option Rat × Option Rat × Option Rat × Option Rat) := do
  let zero := FP.round .bf16 .ieeeValue 0
  let changed := FP.round .bf16 .ieeeValue probe
  let sentinel := FP.round .bf16 .ieeeValue 19
  let state : State (Option Word) := {
    init := fun r i => .mk .bf16 (some (if r == "scatter" then
      (if i == edgeWord.offset then changed else zero) else sentinel))
    pids := fun _ => 1
    numPids := fun _ => 2
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let s ← interp (FPValue.partialAlgebra .bf16) (ringAt.mirror "scatter" "out" 257 64 0 2 256 64) state
  let data ← s.getReg .bf16 [256,64] "data"
  let accum ← s.getReg .bf16 [256,64] "accum"
  let out (i : Nat) := ((s.read "out" i).read .bf16).bind FP.Value.toRat?
  guard ((List.range 64).all fun col => out (256 * 64 + col) == some 0)
  return ((data (1,0,PUnit.unit)).bind FP.Value.toRat?, (accum (1,0,PUnit.unit)).bind FP.Value.toRat?,
    out (256 * 64), out (257 * 64))

#guard edgeObservation 0 == some (some 0, some 0, some 0, some 19)
#guard edgeObservation 7 == some (some 7, some 7, some 0, some 19)

#axiomsClean outsidePilotReads
#axiomsClean pilotReadsTileStart
#axiomsClean alignedRowsStayInShard

end VeriTile.Bench.T05.BF16
