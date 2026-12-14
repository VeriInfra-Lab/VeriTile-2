import VeriTile.TileLang
import VeriTile.Staging.TileLang.ScaleMultimem
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A4.1 (#93) regressions for TileScale multimem operations (`multimem_st`,
`multimem_ld_reduce`, `multimem_red`):
- Public `tilescale { }` parser coverage for `T.multimem_st` and `T.multimem_ld_reduce`
  (and recorded rejection of `T.multimem_red`, which is outside `syntacticCall`).
- W1 event-row lowering (`VeriTile.Dist.Event.Instances`) for all three direct forms,
  pinned `MultimemReduceOp.ADD`-only validation, and proof that W1 plain replica accesses
  create no `SyncEdge` on their own.
- End-to-end S6.6 `MultimemStore` lowering (`lowerMultimemS6`) and soundness
  (`lowerMultimemS6_correct`) for `multimem_st` + `T.st(sys, release)` +
  `T.wait_eq(sys, acquire)` across ranks, plus reverse/negative controls:
  - GPU scope fails `MultimemStore.Valid` across ranks;
  - unsynchronized `multimem_st` (no `wait_eq`) races (`¬ DRF`);
  - `multimem_ld_reduce` and `multimem_red` have no S6 collective (`= none`);
  - invalid, plain (`weak`/`volatile`/default `cta`), and `relaxed` release/acquire
    modes are rejected (`= none`). -/
namespace VeriTile.Tests.TileScaleMultimem
open Lean VeriTile.TileLang VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.TileLang.Scale.Mem
open VeriTile.Triton (MemCell)

/-! ## 1. Public `tilescale { }` parser coverage and parsed lowering -/

run_cmd
  for (body, expected) in [
      ("T.multimem_st(X[0], Y[0])", Bool.true),
      ("T.multimem_ld_reduce(X[0], Y[0], reduce_op=T.MultimemReduceOp.ADD)", Bool.true),
      ("T.multimem_ld_reduce(X[0], Y[0], reduce_op=T.MultimemReduceOp.MIN)", Bool.true),
      ("T.multimem_red(X[0], Y[0], reduce_op=T.MultimemReduceOp.ADD)", Bool.false)] do
    let source := "tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {" ++
      body ++ "}; return X} }"
    unless (Parser.runParserCategory (← getEnv) `term source).isOk == expected do
      throwError "TileScale multimem parser coverage changed: {body}"

private def firstCall : Program → Option (Name × List Argument)
  | ⟨_, _, _, .direct ⟨_, _, .kernel _ _ (.invoke f as :: _) :: _⟩⟩ => some (f, as)
  | _ => none

private def reduceOpArg (as : List Argument) : Option MultimemReduceOp :=
  match as.findSome? fun
    | .keyword `reduce_op (.ident (.str (.str `T "MultimemReduceOp") s)) => some s
    | _ => none with
  | some s => parseMultimemReduceOp s
  | none => some .add

private def lowerParsedMultimem (prog : Program) (args : Args) : Option Instance := do
  let (f, as) ← firstCall prog
  let op ← match f with
    | `T.multimem_st => some MultimemOp.st
    | `T.multimem_ld_reduce => return ← (← reduceOpArg as) |> fun r => lowerMultimem (.ldReduce r) args
    | _ => none
  lowerMultimem op args

private def mmStCall : Program :=
  tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {T.multimem_st(X[0], Y[0])}; return X} }
private def mmLdAddCall : Program :=
  tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {T.multimem_ld_reduce(X[0], Y[0], reduce_op=T.MultimemReduceOp.ADD)}; return X} }
private def mmLdMinCall : Program :=
  tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {T.multimem_ld_reduce(X[0], Y[0], reduce_op=T.MultimemReduceOp.MIN)}; return X} }
private def mmLdDefaultCall : Program :=
  tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {T.multimem_ld_reduce(X[0], Y[0])}; return X} }

private def buf (r : Rank) : Addr := ⟨.global r, "buf", 0⟩
private def out (r : Rank) : Addr := ⟨.global r, "out", 0⟩
private def flag : Addr := ⟨.global 0, "flag", 0⟩

private def replicaArgs (issuer : Agent) (cuda : CudaMode := .plain) : Args :=
  { issuer, cells := [buf 1, buf 2], src := [], dst := [], word := flag, cuda }

example : lowerParsedMultimem mmStCall (replicaArgs (.rank 0)) =
    some (.lanes [[.access .store (buf 1) .plain], [.access .store (buf 2) .plain]]) := rfl
example : lowerParsedMultimem mmLdAddCall (replicaArgs (.rank 1)) =
    some (.lanes [[.access .load (buf 1) .plain], [.access .load (buf 2) .plain]]) := rfl
example : lowerParsedMultimem mmLdDefaultCall (replicaArgs (.rank 1)) =
    some (.lanes [[.access .load (buf 1) .plain], [.access .load (buf 2) .plain]]) := rfl
example : lowerParsedMultimem mmLdMinCall (replicaArgs (.rank 1)) = none := rfl

/-! ## 2. W1 event-row positive and negative controls -/

-- W1 overrides any caller-supplied atomic `cuda` mode: every direct multimem row emits `.plain`.
example : lowerMultimem .st (replicaArgs (.rank 0) (.atomic .sys .release)) =
    some (.lanes [[.access .store (buf 1) .plain], [.access .store (buf 2) .plain]]) := rfl
example : lowerMultimem (.ldReduce .add) (replicaArgs (.rank 1) (.atomic .sys .acquire)) =
    some (.lanes [[.access .load (buf 1) .plain], [.access .load (buf 2) .plain]]) := rfl
example : lowerMultimem (.red .add) (replicaArgs (.rank 0) (.atomic .sys .acqRel)) =
    some (.lanes [[.access .update (buf 1) .plain], [.access .update (buf 2) .plain]]) := rfl

-- Direct CUDA path rejects non-ADD `MultimemReduceOp` members.
example : lowerMultimem (.ldReduce .min) (replicaArgs (.rank 1)) = none := rfl
example : lowerMultimem (.ldReduce .max) (replicaArgs (.rank 1)) = none := rfl
example : lowerMultimem (.ldReduce .none) (replicaArgs (.rank 1)) = none := rfl
example : lowerMultimem (.red .min) (replicaArgs (.rank 0)) = none := rfl
example : lowerMultimem (.red .max) (replicaArgs (.rank 0)) = none := rfl
example : lowerMultimem (.red .none) (replicaArgs (.rank 0)) = none := rfl
example : parseMultimemReduceOp "ADD" = some .add := rfl
example : parseMultimemReduceOp "MIN" = some .min := rfl
example : parseMultimemReduceOp "MAX" = some .max := rfl
example : parseMultimemReduceOp "NONE" = some .none := rfl
example : parseMultimemReduceOp "SUB" = none := rfl

/-- W1 non-synchronization: a `multimem_st` plain store creates no `SyncEdge` even to a
system-scope acquire load on the same replica cell. -/
theorem multimemSt_no_syncEdge :
    ¬ SyncEdge .global (buf 1)
      (.rank 0, .access .store (buf 1) .plain)
      (.rank 1, .access .load (buf 1) (.atomic .sys .acquire)) :=
  lowerMultimem_no_syncEdge_left (op := .st) (args := replicaArgs (.rank 0))
    (lane := [.access .store (buf 1) .plain])
    (lowerMultimem_st_eq _) (by simp [replicaArgs]) (by simp) .global (buf 1) (.rank 0) _

/-- W1 non-synchronization: a `multimem_ld_reduce` plain load ends no `SyncEdge` even from a
system-scope release store on the same replica cell. -/
theorem multimemLdReduce_no_syncEdge :
    ¬ SyncEdge .global (buf 1)
      (.rank 0, .access .store (buf 1) (.atomic .sys .release))
      (.rank 1, .access .load (buf 1) .plain) :=
  lowerMultimem_no_syncEdge_right (op := .ldReduce .add) (args := replicaArgs (.rank 1))
    (lane := [.access .load (buf 1) .plain])
    (lowerMultimem_ldReduce_add_eq _) (by simp [replicaArgs]) (by simp) .global (buf 1) _ (.rank 1)

/-- W1 non-synchronization: a `multimem_red` plain update neither starts nor ends a `SyncEdge`. -/
theorem multimemRed_no_syncEdge :
    ¬ SyncEdge .global (buf 1)
      (.rank 0, .access .update (buf 1) .plain)
      (.rank 1, .access .load (buf 1) (.atomic .sys .acquire)) ∧
    ¬ SyncEdge .global (buf 1)
      (.rank 0, .access .store (buf 1) (.atomic .sys .release))
      (.rank 1, .access .update (buf 1) .plain) :=
  ⟨lowerMultimem_no_syncEdge_left (op := .red .add) (args := replicaArgs (.rank 0))
      (lane := [.access .update (buf 1) .plain])
      (lowerMultimem_red_add_eq _) (by simp [replicaArgs]) (by simp) .global (buf 1) (.rank 0) _,
   lowerMultimem_no_syncEdge_right (op := .red .add) (args := replicaArgs (.rank 1))
      (lane := [.access .update (buf 1) .plain])
      (lowerMultimem_red_add_eq _) (by simp [replicaArgs]) (by simp) .global (buf 1) _ (.rank 1)⟩

/-! ## 3. S6.6 `MultimemStore` lowering: positive client -/

private def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => s.putCell_commute h u v

private def initial : DistState where
  numRanks := 3
  cell _ := .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

private def env : Launch Unit where
  program a := ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
  start _ := none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := writes

private def twoScale : MultimemStore where
  writer := .rank 0
  readers := [.rank 1, .rank 2]
  replica a := buf a.rankOf
  result a := out a.rankOf
  value := .of .nat 7
  flag := flag
  release := .atomic .sys .release
  acquire := .atomic .sys .acquire

private theorem twoScale_lowered :
    lowerMultimemS6 .st .tileScale71e7145 "sys" "release" "sys" "acquire"
      (.rank 0) [.rank 1, .rank 2] (fun a => buf a.rankOf) (fun a => out a.rankOf)
      (.of .nat 7) flag = some twoScale :=
  rfl

-- The broadcast stores and reader wait match the TileScale W1 and Comm lowerings.
example : lowerMultimem .st (replicaArgs (.rank 0)) =
    some (.lanes (twoScale.readers.map fun a => [twoScale.storeEv a])) :=
  lowerMultimemS6_broadcast_eq_w1 twoScale (replicaArgs (.rank 0))

example : VeriTile.TileLang.Scale.Comm.lowerWait .eq "sys" "acquire"
    { replicaArgs (.rank 1) with word := flag, value := 1 } =
    some (.events [twoScale.waitEv]) :=
  lowerMultimemS6_wait_eq_comm twoScale_lowered (replicaArgs (.rank 1))

private theorem twoScale_valid : twoScale.Valid (launch env twoScale.body) initial where
  oneRole := by decide
  onRank := by simp [twoScale, buf]
  separate := by simp [twoScale, MultimemStore.sequentialWrites, buf, out, flag, Agent.rankOf]
  initiallyClear := rfl
  writerAccess := by simp [twoScale, AccessibleAt, Accessible, launch, env, flag, buf, Agent.rankOf]
  readerAccess := by simp [twoScale, AccessibleAt, Accessible, launch, env, flag, buf, out, Agent.rankOf]
  visible := by simp [twoScale, Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]

private theorem twoScale_sound : SoundLaunch (launch env twoScale.body) :=
  launch_sound env twoScale.body
    (by
      intro a c _ hc
      cases a <;> simp [Agent.cta?] at hc
      all_goals simp_all [MultimemStore.body, twoScale])
    (launch_rosters env twoScale.body fun _ _ hb => MultimemStore.body_barrierFree hb)

/-- End-to-end positive client: TileScale `multimem_st` + `T.st(sys, release)` +
`T.wait_eq(sys, acquire)` lowers to S6.6 `MultimemStore` and satisfies `Outcome`. -/
theorem twoScale_correct :
    Outcome (launch env twoScale.body) initial (fun final => final =
      twoScale.sequentialWrites.foldl (fun mem pv => writes.put mem pv.1 pv.2) initial) :=
  lowerMultimemS6_correct twoScale_lowered _ initial twoScale_sound twoScale_valid
    (launch_realizes env twoScale.body)

example : twoScale.sequentialWrites =
    [(buf 1, .of .nat 7), (buf 2, .of .nat 7), (flag, .of .nat 1),
      (out 1, .of .nat 7), (out 2, .of .nat 7)] := rfl

/-! ## 4. S6.6 negative and reverse controls -/

private def twoScaleGpu : MultimemStore :=
  { twoScale with release := .atomic .gpu .release, acquire := .atomic .gpu .acquire }

private theorem twoScaleGpu_lowered :
    lowerMultimemS6 .st .tileScale71e7145 "gpu" "release" "gpu" "acquire"
      (.rank 0) [.rank 1, .rank 2] (fun a => buf a.rankOf) (fun a => out a.rankOf)
      (.of .nat 7) flag = some twoScaleGpu :=
  rfl

/-- Reverse control: GPU-scope flag synchronization lowers to `twoScaleGpu`, which cannot
satisfy `MultimemStore.Valid` for cross-rank readers. -/
theorem twoScaleGpu_invalid : ¬ twoScaleGpu.Valid (launch env twoScaleGpu.body) initial :=
  lowerMultimemS6_gpu_crossRank_not_valid .tileScale71e7145
    (reader := .rank 1) (by simp) (by decide)
    (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag
    twoScaleGpu_lowered _ _

-- No S6 collective for `multimem_ld_reduce` or `multimem_red` (coordinator note 2026-12-09).
example (r : MultimemReduceOp) :
    lowerMultimemS6 (.ldReduce r) .tileScale71e7145 "sys" "release" "sys" "acquire"
      (.rank 0) [.rank 1, .rank 2] (fun a => buf a.rankOf) (fun a => out a.rankOf)
      (.of .nat 7) flag = none := rfl

example (r : MultimemReduceOp) :
    lowerMultimemS6 (.red r) .tileScale71e7145 "sys" "release" "sys" "acquire"
      (.rank 0) [.rank 1, .rank 2] (fun a => buf a.rankOf) (fun a => out a.rankOf)
      (.of .nat 7) flag = none := rfl

-- Invalid, plain, or non-releasing `T.st` flags and non-acquiring `T.wait_eq` flags are rejected.
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "weak" "sys" "acquire"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "volatile" "sys" "acquire"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "relaxed" "sys" "acquire"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "acquire" "sys" "acquire"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "cta" "release" "sys" "acquire"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "warp" "release" "sys" "acquire"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "release" "sys" "volatile"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "release" "cta" "acquire"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "release" "sys" "relaxed"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "release" "sys" "release"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "release" "warp" "acquire"
    (.rank 0) [.rank 1] (fun a => buf a.rankOf) (fun a => out a.rankOf) (.of .nat 7) flag = none := rfl

-- Case-insensitive `wait_eq` strings at the API pin are accepted.
example : lowerMultimemS6 .st .tileScale71e7145 "sys" "release" "SYS" "ACQUIRE"
    (.rank 0) [.rank 1, .rank 2] (fun a => buf a.rankOf) (fun a => out a.rankOf)
    (.of .nat 7) flag = some twoScale := rfl

-- Negative control: dropping the reader's `T.wait_eq` after `T.multimem_st` causes a data race.
private def noWait (a : Agent) : Option (List Instr) :=
  if a = twoScale.writer then some twoScale.writerCode
  else if a ∈ twoScale.readers then some [.copy (twoScale.replica a) (twoScale.result a)] else none

private theorem direct_lt {l : Launch P} {h p i j} (e : DirectHB l h p i j) : i < j :=
  e.choose_spec.choose_spec.2.2.1

private theorem hb_lt {l : Launch P} {h p i j} (e : HB l h p i j) : i < j := by
  induction e with
  | single edge => exact direct_lt edge
  | tail _ edge ih => exact lt_trans ih (direct_lt edge)

private def storeOcc : Occurrence :=
  .issued (.rank 0) ⟨.rank 0, .access .store (buf 1) .plain, .store (.of .nat 7)⟩
private def loadOcc : Occurrence :=
  .issued (.rank 1) ⟨.rank 1, .access .load (buf 1) .plain, .noValue⟩

private theorem noEdge {l : Launch P} {h : History} {i j : Nat} (p : Addr)
    (first : h[i]? = some storeOcc) (second : h[j]? = some loadOcc) : ¬ DirectHB l h p i j := by
  rintro ⟨x, y, hx, hy, _, po | round | delivery | sync | count | m6 | quiet⟩
  all_goals rw [first] at hx; rw [second] at hy; cases hx; cases hy
  · simp [Occurrence.program?, storeOcc, loadOcc] at po
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := round
    simp [second, loadOcc, Occurrence.event?] at dst
  · obtain ⟨_, _, _, bad⟩ := delivery
    cases bad
  · obtain ⟨x, y, _, _, hx, hy, _, _, s⟩ := sync
    simp [storeOcc, loadOcc, Occurrence.event?] at hx hy
    subst x; subst y
    simp [SyncEdge, Event.releaseOf?, Event.acquireOf?, Mode.Pairs, AccessKind.writes,
      AccessKind.reads] at s
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := count
    simp [second, loadOcc, Occurrence.event?] at dst
  · obtain ⟨_, edge⟩ := m6.round
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := edge
    simp [second, loadOcc, Occurrence.event?] at dst
  · obtain ⟨_, _, _, del⟩ := quiet.delivered
    simp [first, storeOcc] at del

/-- Reverse control: executing `twoScale`'s lowered `T.multimem_st` broadcast with readers
that copy their replica without `T.wait_eq` is not DRF. -/
theorem twoScale_noWait_races : ¬ DRF (launch env noWait) initial := by
  intro drf
  let l := launch env noWait
  have run : Run l (l.initial initial) [.agent (.rank 0), .agent (.rank 1), .agent (.rank 0), .agent (.rank 1)] _ :=
    .cons (step.segment (a := .rank 0) (pc := twoScale.writerCode) (seg := idleSegment (.rank 0))
      (by simp [l, Launch.initial, launch, noWait, twoScale]) rfl rfl (by simp [idleSegment]) rfl)
    (.cons (step.segment (a := .rank 1) (pc := [.copy (buf 1) (out 1)]) (seg := idleSegment (.rank 1))
      (by simp [l, Launch.initial, launch, noWait, twoScale, buf, out, Function.update, Agent.rankOf]) rfl rfl
      (by simp [idleSegment]) rfl)
    (.cons (step.fire (a := .rank 0)
      (h := ⟨.rank 0, .access .store (buf 1) .plain, .store (.of .nat 7)⟩) (t := [])
      (by simp [l, launch, nextAction, Next.cursor, MultimemStore.writerCode,
        MultimemStore.broadcast, twoScale, store, Function.update, Agent.rankOf]; rfl)
      (by simp; rfl)
      (.cons (by
          intro k p mo hm
          simp [Event.accesses] at hm
          obtain ⟨rfl, rfl, rfl⟩ := hm
          simp [AccessibleAt, Accessible, l, launch, env, buf])
        (by simp [InFlight, Transfer.pending, Machine.trace, Occurrence.event?, Launch.initial])
        (by simp [PendingFence, PendingArrival])
        (.store _ _ _ _) (.nil _)))
    (.cons (step.fire (a := .rank 1)
      (h := ⟨.rank 1, .access .load (buf 1) .plain, .noValue⟩) (t := [])
      (by simp [l, launch, nextAction, Next.cursor, Function.update]; rfl)
      (by simp; rfl)
      (.cons (by
          intro k p mo hm
          simp [Event.accesses] at hm
          obtain ⟨rfl, rfl, rfl⟩ := hm
          simp [AccessibleAt, Accessible, l, launch, env, buf])
        (by simp [InFlight, Transfer.pending, Machine.trace, Occurrence.event?, Launch.initial])
        (by simp [PendingFence, PendingArrival])
        (.load _ _ _) (.nil _)))
    (.nil _))))
  refine drf _ _ run ⟨2, 3, storeOcc, loadOcc, buf 1, .store, .load, .plain, .plain, by decide,
    by simp [Launch.initial, storeOcc], by simp [Launch.initial, loadOcc],
    by simp [storeOcc, Occurrence.access, Event.accesses],
    by simp [loadOcc, Occurrence.access, Event.accesses], by simp [AccessKind.writes],
    by simp [Mode.AtomicFor], ?_⟩
  intro path
  cases path with
  | single edge => exact noEdge _ (by simp [Launch.initial, storeOcc]) (by simp [Launch.initial, loadOcc]) edge
  | tail prev last => have := hb_lt prev; have := direct_lt last; omega

#axiomsClean multimemSt_no_syncEdge
#axiomsClean multimemLdReduce_no_syncEdge
#axiomsClean multimemRed_no_syncEdge
#axiomsClean twoScale_correct
#axiomsClean twoScaleGpu_invalid
#axiomsClean twoScale_noWait_races
#print_trust_assumptions twoScale_correct
#print_trust_assumptions twoScaleGpu_invalid
#print_trust_assumptions twoScale_noWait_races

end VeriTile.Tests.TileScaleMultimem
