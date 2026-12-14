import VeriTile.TileLang.Scale.Mem
import VeriTile.Staging.Dist.Protocol.Multimem
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A4.1 (#93) bridge from `VeriTile.TileLang.Scale.Mem` to S6.6's
`VeriTile.Dist.Protocol.MultimemStore` (`VeriTile/Staging/Dist/Protocol/Multimem.lean`).

This bridge stays in `VeriTileStaging` only because `Outcome`, `Realizes`, and
`MultimemStore` still live in `VeriTile/Staging/Dist/` (`ProtocolSpec.lean` and
`Protocol/Multimem.lean`), and `VeriTileTileLang` is a main target barred from
importing staging modules (`scripts/check_fork_target.py`). Every declaration here
uses its final namespace `VeriTile.TileLang.Scale.Mem` so it can move into
`VeriTile/TileLang/Scale/` unchanged once S6 moves out of staging.

Per the 2026-12-09 coordinator decision (after #65 / PR #1418), the S6 multimem
collective covers `multimem_st` only. `multimem_ld_reduce` and `multimem_red` lower
only to their W1 event rows in `VeriTile/Dist/Event/Instances.lean` via
`lowerMultimem`; `lowerMultimemS6` always returns `none` for them. -/

namespace VeriTile.TileLang.Scale.Mem
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)

/-- UNSIGNED. A4.1/#93. Lift a validated TileScale `MultimemStoreCollective` into
S6.6's `VeriTile.Dist.Protocol.MultimemStore`. -/
def MultimemStoreCollective.toS6 (c : MultimemStoreCollective) : MultimemStore where
  writer := c.writer
  readers := c.readers
  replica := c.replica
  result := c.result
  value := c.value
  flag := c.flag
  release := c.release
  acquire := c.acquire

/-- UNSIGNED. A4.1/#93. Lower a TileScale multimem operation directly to S6.6's
`VeriTile.Dist.Protocol.MultimemStore`. Succeeds only for `MultimemOp.st` when the
paired `T.st` flag store releases and the paired `T.wait_eq` flag wait acquires.
Returns `none` for `multimem_ld_reduce` and `multimem_red` (no S6 collective). -/
def lowerMultimemS6 (op : MultimemOp) (source : Source)
    (releaseScope releaseSem waitScope waitSem : String)
    (writer : Agent) (readers : List Agent) (replica result : Agent → Addr)
    (value : MemCell) (flag : Addr) : Option MultimemStore :=
  (lowerMultimemCollective op source releaseScope releaseSem waitScope waitSem
    writer readers replica result value flag).map MultimemStoreCollective.toS6

/-- UNSIGNED. A4.1/#93. Only `multimem_st` lowers to an S6.6 `MultimemStore`. -/
theorem lowerMultimemS6_only_st {op : MultimemOp} {source : Source}
    {rs rsem ws wsem : String} {writer : Agent} {readers : List Agent}
    {replica result : Agent → Addr} {value : MemCell} {flag : Addr}
    {m : MultimemStore}
    (h : lowerMultimemS6 op source rs rsem ws wsem
      writer readers replica result value flag = some m) :
    op = .st := by
  simp only [lowerMultimemS6, Option.map_eq_some_iff] at h
  obtain ⟨c, hc, _⟩ := h
  exact lowerMultimemCollective_only_st hc

/-- UNSIGNED. A4.1/#93. `multimem_ld_reduce` has no S6 collective. -/
theorem lowerMultimemS6_ldReduce_none (r : MultimemReduceOp) (source : Source)
    (rs rsem ws wsem : String) (writer : Agent) (readers : List Agent)
    (replica result : Agent → Addr) (value : MemCell) (flag : Addr) :
    lowerMultimemS6 (.ldReduce r) source rs rsem ws wsem
      writer readers replica result value flag = none :=
  rfl

/-- UNSIGNED. A4.1/#93. `multimem_red` has no S6 collective. -/
theorem lowerMultimemS6_red_none (r : MultimemReduceOp) (source : Source)
    (rs rsem ws wsem : String) (writer : Agent) (readers : List Agent)
    (replica result : Agent → Addr) (value : MemCell) (flag : Addr) :
    lowerMultimemS6 (.red r) source rs rsem ws wsem
      writer readers replica result value flag = none :=
  rfl

/-- UNSIGNED. A4.1/#93. The per-replica broadcast stores of `m.broadcast` emit the
exact same W1 plain store events as `lowerMultimem .st` (`Rows.TileScale.«multimem_st»`). -/
theorem lowerMultimemS6_broadcast_eq_w1 (m : MultimemStore) (args : Primitive.Args) :
    lowerMultimem .st { args with cells := m.readers.map m.replica } =
      some (.lanes (m.readers.map fun a => [m.storeEv a])) := by
  simp [lowerMultimem_st_eq, MultimemStore.storeEv, List.map_map, Function.comp_def]

/-- UNSIGNED. A4.1/#93. Each reader's wait event in a lowered `MultimemStore` is the
exact event produced by `Scale.Comm.lowerWait .eq` on the validated wait strings. -/
theorem lowerMultimemS6_wait_eq_comm {source : Source} {rs rsem ws wsem : String}
    {writer : Agent} {readers : List Agent} {replica result : Agent → Addr}
    {value : MemCell} {flag : Addr} {m : MultimemStore}
    (h : lowerMultimemS6 .st source rs rsem ws wsem
      writer readers replica result value flag = some m)
    (args : Primitive.Args) :
    Comm.lowerWait .eq ws wsem { args with word := m.flag, value := 1 } =
      some (.events [m.waitEv]) := by
  simp only [lowerMultimemS6, Option.map_eq_some_iff] at h
  obtain ⟨c, hc, rfl⟩ := h
  have hflag : c.flag = flag := by
    unfold lowerMultimemCollective at hc
    cases hrel : releaseMode source rs rsem with
    | none => simp [hrel] at hc
    | some rel =>
      cases hacq : acquireWaitMode ws wsem with
      | none => simp [hrel, hacq] at hc
      | some acq =>
        simp [hrel, hacq] at hc
        subst hc
        rfl
  simpa [MultimemStoreCollective.toS6, MultimemStore.waitEv, hflag] using
    lowerMultimemCollective_wait_eq_lowerWait hc args

/-- UNSIGNED. A4.1/#93. Soundness of a lowered TileScale `multimem_st` collective:
when `lowerMultimemS6` succeeds and the launch satisfies S6.6's obligations (`SoundLaunch`,
`m.Valid`, and `Realizes l m.body`), the collective is sound, race-free, fault-free,
terminates on a completing schedule, and leaves every replica, the flag, and every
reader's result with the expected writes on every completed schedule. -/
theorem lowerMultimemS6_correct {P : Type} {op : MultimemOp} {source : Source}
    {rs rsem ws wsem : String} {writer : Agent} {readers : List Agent}
    {replica result : Agent → Addr} {value : MemCell} {flag : Addr}
    {m : MultimemStore}
    (_h : lowerMultimemS6 op source rs rsem ws wsem
      writer readers replica result value flag = some m)
    (l : Launch P) (s : DistState)
    (sound : SoundLaunch l) (valid : m.Valid l s) (program : Realizes l m.body) :
    Outcome l s (fun final => final =
      m.sequentialWrites.foldl (fun mem pv => l.cells.put mem pv.1 pv.2) s) :=
  MultimemStore.multimemStore_correct m l s sound valid program

/-- UNSIGNED. A4.1/#93. Reverse control at the S6 `Valid` level: a GPU-scope flag
release + acquire lowered from TileScale cannot satisfy `m.Valid` whenever any reader
is on a different rank from the writer. -/
theorem lowerMultimemS6_gpu_crossRank_not_valid {P : Type} (source : Source)
    {writer reader : Agent} {readers : List Agent}
    (hmem : reader ∈ readers) (hne : writer.rankOf ≠ reader.rankOf)
    (replica result : Agent → Addr) (value : MemCell) (flag : Addr)
    {m : MultimemStore}
    (h : lowerMultimemS6 .st source "gpu" "release" "gpu" "acquire"
      writer readers replica result value flag = some m)
    (l : Launch P) (s : DistState) :
    ¬ m.Valid l s := by
  rw [lowerMultimemS6, lowerMultimemCollective_gpu_eq] at h
  simp only [Option.map_some, Option.some.injEq] at h
  subst h
  intro valid
  have hp := valid.visible reader hmem flag (by simp [MultimemStoreCollective.toS6])
  simp [MultimemStoreCollective.toS6, Mode.Pairs, Scope.covers, hne] at hp

#axiomsClean lowerMultimemS6_only_st
#axiomsClean lowerMultimemS6_broadcast_eq_w1
#axiomsClean lowerMultimemS6_wait_eq_comm
#axiomsClean lowerMultimemS6_correct
#axiomsClean lowerMultimemS6_gpu_crossRank_not_valid
#print_trust_assumptions lowerMultimemS6_correct
#print_trust_assumptions lowerMultimemS6_gpu_crossRank_not_valid

end VeriTile.TileLang.Scale.Mem
