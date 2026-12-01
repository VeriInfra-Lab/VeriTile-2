import VeriTile.Dist.Frontend.SignalExecution

namespace VeriTile.Tests.SignalExecution
open VeriTile.Dist VeriTile.Dist.Frontend.SignalRegion
open VeriTile.Triton (MemCell)
open private checkCell checkLimit checkMode from VeriTile.Dist.Frontend.SignalExecution

private def flag : Addr := ⟨.global 0, "flag", 0⟩
private def peer : Addr := ⟨.global 1, "flag", 0⟩
private def producer : Agent := .cta ⟨0, [0]⟩
private def add : Bump := ⟨.word flag, .add, 1, .plain⟩
private def all32 : Layout := fun _ => some .int32
private def put (s : DistState) (n : Nat) := s.putCell flag (.of .nat n)

-- Two individually valid submissions must be checked against the actual
-- firing state, after the first writer's increment has reached the limit.
example (s : DistState) :
    checkBump all32 (put s (2^31-2)) add = .ok () ∧
    checkBump all32 (put s (2^31-1)) add =
      .error "signal execution: value outside counting range" := by
  simp [checkBump, checkMode, add, all32, put, Reading.readCount, checkLimit, Reading.limit,
    SignalOp.apply, VeriTile.Triton.MemCell.readAs] <;> constructor <;> rfl

private def packet (snapshot : Option (List MemCell)) : Outstanding :=
  ⟨producer, ⟨[peer], [flag], snapshot.isNone, some ⟨.delivered producer, .add, 1, .plain⟩⟩,
    0, snapshot⟩
private def ack : Bump := ⟨.delivered producer, .add, 1, .plain⟩

-- A stored blocking snapshot is independent of a later source overwrite.
-- NBI reads that overwritten source at delivery, so the wrong tag is rejected.
example (s : DistState) :
    let after := s.putCell peer (.of .int (-1))
    checkDelivery all32 after (packet (some [.of .nat 7])) ack = .ok () ∧
    checkDelivery all32 after (packet none) ack =
      .error "signal execution: expected a projected counting word" := by
  simp [checkDelivery, packet, ack, all32, checkBump, checkCell, Reading.readCount,
    Reading.limit, VeriTile.Triton.MemCell.readAs] <;> constructor <;> rfl

example (s : DistState) :
    checkEmission (fun _ => none) s ⟨producer,.wait (.word flag) .eq 0 .plain,.noValue⟩ =
      .error "signal execution: unregistered wait word" ∧
    checkBump (fun _ => none) s add = .error "signal execution: unregistered bump word" := by
  constructor <;> rfl

example (s : DistState) :
    checkEmission all32 s ⟨producer,.wait (.word flag) .eq 7 (.shmem .acquire),.noValue⟩ =
      .error "signal execution: mode and registered reading disagree" ∧
    checkBump (fun _ => some (.nvshmem true)) s add =
      .error "signal execution: mode and registered reading disagree" := by
  constructor <;> rfl

end VeriTile.Tests.SignalExecution
