import bench.dist.tutorials.T06.Proofs.SourceStages
import bench.dist.tutorials.T06.Proofs.NativeWorld

/-! Single-scheduler full host transcription of T06 for the repaired two-node,
two-local-rank, one-BF16-word-per-shard geometry (#160 / #721).

Unlike the staged `SourceStages.source_model`, every host copy, both 128-thread
native K11 barrier rounds on both nodes, both quoted local reduction calls, all
four K12 puts and asynchronous deliveries, the iteration-1 local copies, the
world-barrier proxies (T06:398, §5.9 lowering), and all four quoted
final K13/K14 readers execute concurrently inside one `Launch Nat`.

This module defines `FullHost.launch`, connects its segments and K11 groups to
the pinned T06 sources, establishes unconditional `SoundLaunch`, the inductive
reachability invariant `Inv`, fault-freedom (`full_no_fault`), and universal
postcondition (`full_post`). `FullHostDRF.lean` builds on `Inv` to prove `DRF`,
`CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, and signed S7.
-/

namespace VeriTile.Bench.T06.FullHost
open VeriTile.Dist VeriTile.Triton VeriTile.Interp
open VeriTile.Bench.T05.BF16 VeriTile.Bench.T06.LocalReduction
open VeriTile.Bench.T06.WorldBarrier
open VeriTile.Tests.E2ReadsFromDetermined (Group)
open private deliverMemory from VeriTile.Dist.Exec

/-! ## 1. Agents, stream markers, and K11 source correspondence -/

def k11Cta (r : Fin 4) (e : Fin 2) : Cta := ⟨r.val, [e.val + 1]⟩
def k11Lane (r : Fin 4) (e : Fin 2) (t : Fin 128) : Agent := .thread (k11Cta r e) 0 t.val
def mainHost (r : Fin 4) : Agent := .cta ⟨r.val, [17]⟩
def reduceStream (r : Fin 4) : Agent := .cta ⟨r.val, [18]⟩

def k11Start (r : Fin 4) (e : Fin 2) : Addr := ⟨.global r.val, "T06.k11.start", e.val⟩
def k11Done (r : Fin 4) (e : Fin 2) : Addr := ⟨.global r.val, "T06.k11.done", e.val⟩
def k12Start (r : Fin 4) : Addr := ⟨.global r.val, "T06.k12.start", 0⟩
def k12Issued (r : Fin 4) : Addr := ⟨.global r.val, "T06.k12.issued", 0⟩
def redDone (r : Fin 4) : Addr := ⟨.global r.val, "T06.red.done", 0⟩

def relEm (a : Agent) (p : Addr) : Emission :=
  ⟨a, .bump ⟨.word p, .add, 1, .atomic .gpu .release⟩, .noValue⟩

def acqEm (a : Agent) (p : Addr) (n : Nat) : Emission :=
  ⟨a, .wait (.word p) .ge n (.atomic .gpu .acquire), .noValue⟩

def k11Send (r : Fin 4) (e : Fin 2) (dst : Fin 2) : Group :=
  let a := k11Lane r e ⟨dst.val, by omega⟩
  let f := NativeWorld.flag (node r) dst (localRank r)
  (⟨a, .wait (.word f) .eq 0 (.atomic .sys .relaxed), .noValue⟩,
   [⟨a, .bump ⟨.word f, .set, 1, .atomic .sys .release⟩, .noValue⟩])

def k11Recv (r : Fin 4) (e : Fin 2) (src : Fin 2) : Group :=
  let a := k11Lane r e ⟨src.val, by omega⟩
  let f := NativeWorld.flag (node r) (localRank r) src
  (⟨a, .wait (.word f) .eq 1 (.atomic .sys .acquire), .noValue⟩,
   [⟨a, .bump ⟨.word f, .set, 0, .atomic .sys .relaxed⟩, .noValue⟩])

def k11Arrive (r : Fin 4) (e : Fin 2) (t : Fin 128) : Group :=
  (⟨k11Lane r e t, .bump ⟨.phase (k11Cta r e) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩, [])

def k11Wait (r : Fin 4) (e : Fin 2) (t : Fin 128) : Group :=
  (⟨k11Lane r e t, .wait (.phase (k11Cta r e) 0) .ge 128 (.atomic .cta .acquire), .noValue⟩, [])

def k11BodyGroups (r : Fin 4) (e : Fin 2) (t : Fin 128) : List Group :=
  if h : t.val < 2 then
    [k11Send r e ⟨t.val, h⟩, k11Recv r e ⟨t.val, h⟩, k11Arrive r e t, k11Wait r e t]
  else
    [k11Arrive r e t, k11Wait r e t]

/-- Retarget a CTA-local emission from `NativeSite.cta` (`pid = [0]`) to the
invocation's distinct CTA `c` (`pid = [e + 1]`). Flag addresses and modes are unchanged. -/
def retargetCounter (c : Cta) : Counter → Counter
  | .phase _ i => .phase c i
  | other => other

def retargetEvent (c : Cta) : Event → Event
  | .bump ⟨cnt, op, amt, m⟩ => .bump ⟨retargetCounter c cnt, op, amt, m⟩
  | .wait cnt cmp n m => .wait (retargetCounter c cnt) cmp n m
  | other => other

def retargetAgent (c : Cta) : Agent → Agent
  | .thread _ g t => .thread c g t
  | other => other

def retargetEmission (c : Cta) (em : Emission) : Emission :=
  ⟨retargetAgent c em.actor, retargetEvent c em.event, em.data⟩

def retargetGroup (c : Cta) (g : Group) : Group :=
  (retargetEmission c g.1, g.2.map (retargetEmission c))

/-- Signed (K-T06.2, #160). Every K11 lane in both rounds executes the exact pinned K11 source groups
from `NativeBank.checked_lanes`, retargeted to its invocation CTA `k11Cta r e`. -/
theorem k11_matches_source (r : Fin 4) (e : Fin 2) (t : Fin 128) :
    letI : NativeSite.Placement := ⟨node r⟩
    (NativeBank.issuedGroups (localRank r) t).map (List.map (retargetGroup (k11Cta r e))) =
      some (k11BodyGroups r e t) := by
  letI : NativeSite.Placement := ⟨node r⟩
  rw [NativeBank.checked_lanes (localRank r) t]
  simp only [Option.map_some, Option.some.injEq]
  unfold NativeBank.sourceGroups k11BodyGroups
  split_ifs with h
  · simp [NativeSite.send, NativeSite.recv, NativeSite.phase128, NativeSite.lane, NativeSite.emit,
      NativeWorld.flag, k11Send, k11Recv, k11Arrive, k11Wait, k11Lane,
      retargetGroup, retargetEmission, retargetAgent, retargetEvent, retargetCounter]
  · simp [NativeSite.phase128, NativeSite.emit, k11Arrive, k11Wait, k11Lane,
      retargetGroup, retargetEmission, retargetAgent, retargetEvent, retargetCounter]

#axiomsClean k11_matches_source

/-! ## 2. Physical host and quoted local-reduction segments -/

def scatterReads (r : Fin 4) (iter : Fin 2) : Set Addr :=
  {SerialCopy.input r (rankAt (target r iter) 0), SerialCopy.input r (rankAt (target r iter) 1)}

def scatterWrites (r : Fin 4) (iter : Fin 2) : Set Addr :=
  {SerialCopy.scatter (rankAt (node r) 0) (target r iter) (localRank r),
   SerialCopy.scatter (rankAt (node r) 1) (target r iter) (localRank r)}

def scatterRoundSeg (r : Fin 4) (iter : Fin 2) : Segment where
  agent := mainHost r
  run s := some (SerialCopy.copy iter r 1 (SerialCopy.copy iter r 0 s))
  reads _ := scatterReads r iter
  writes _ := scatterWrites r iter

private theorem scatterRoundSeg_eq_tileAction (r : Fin 4) (iter : Fin 2) :
    scatterRoundSeg r iter = VeriTile.Tests.T05Pilot.tileAction ⟨r.val, [17]⟩
      (scatterReads r iter) (scatterWrites r iter)
      (fun s => some (fun p =>
        if p = SerialCopy.scatter (rankAt (node r) 0) (target r iter) (localRank r)
        then s.cell (SerialCopy.input r (rankAt (target r iter) 0))
        else s.cell (SerialCopy.input r (rankAt (target r iter) 1)))) := by
  classical
  unfold scatterRoundSeg VeriTile.Tests.T05Pilot.tileAction
  congr 1
  funext s
  simp only [Option.map_some, Option.some.injEq]
  cases s with | mk n cell ctx =>
    apply congrArg₂ (DistState.mk n) _ rfl
    funext p
    by_cases h0 : p = SerialCopy.scatter (rankAt (node r) 0) (target r iter) (localRank r)
    · subst h0
      fin_cases r <;> fin_cases iter <;>
        simp [scatterWrites, SerialCopy.copy, DistState.putCell,
          node, localRank, rankAt, target, SerialCopy.scatter, SerialCopy.input]
    · by_cases h1 : p = SerialCopy.scatter (rankAt (node r) 1) (target r iter) (localRank r)
      · subst h1
        fin_cases r <;> fin_cases iter <;>
          simp [scatterWrites, SerialCopy.copy, DistState.putCell,
            node, localRank, rankAt, target, SerialCopy.scatter, SerialCopy.input]
      · fin_cases r <;> fin_cases iter <;>
          simp [scatterWrites, SerialCopy.copy, DistState.putCell, Function.update_apply,
            node, localRank, rankAt, target, SerialCopy.scatter, SerialCopy.input] at h0 h1 ⊢ <;>
          simp [h0, h1]

theorem scatterRoundSeg_sound (r : Fin 4) (iter : Fin 2) :
    (scatterRoundSeg r iter).FootprintSound := by
  rw [scatterRoundSeg_eq_tileAction]
  apply VeriTile.Tests.T05Pilot.tileAction_sound
  · intro p hp
    rcases hp with rfl | rfl <;> fin_cases r <;> fin_cases iter <;> decide
  · intro a b agree
    congr 1; funext p
    split_ifs
    · exact agree _ (Or.inl rfl)
    · exact agree _ (Or.inr rfl)

/-- Build the Triton interpreter state from the two physical scatter cells for
rank `r`, iteration `iter`. -/
def localKernelState (r : Fin 4) (iter : Fin 2) (a b : Word) : State (Option Word) :=
  let s : State (Option Word) := {
    init := fun reg i => .mk .bf16 (if reg == "scatter" then
      (if i = 0 then some a else if i = 1 then some b else none)
      else some (FP.round .bf16 .ieeeValue 19))
    pids := fun _ => 0, numPids := fun _ => localGrid Bool.false iter
    undef := fun d _ _ => FP.Structural.defaultValue d }
  (s.setReg "elems_per_rank" .int [] (fun _ => 1)).setReg "begin_idx" .int [] (fun _ => (localRank r).val)

def localKernelStateAt (tma : Bool) (r : Fin 4) (iter : Fin 2) (a b : Word) : State (Option Word) :=
  let s : State (Option Word) := {
    init := fun reg i => .mk .bf16 (if reg == "scatter" then
      (if i = 0 then some a else if i = 1 then some b else none)
      else some (FP.round .bf16 .ieeeValue 19))
    pids := fun _ => 0, numPids := fun _ => localGrid tma iter
    undef := fun d _ _ => FP.Structural.defaultValue d }
  (s.setReg "elems_per_rank" .int [] (fun _ => 1)).setReg "begin_idx" .int [] (fun _ => (localRank r).val)

def localWordFrom (tma : Bool) (r : Fin 4) (iter : Fin 2) (c0 c1 : MemCell) : Option Word := do
  let w0 ← readBF16 c0
  let w1 ← readBF16 c1
  let st ← interp (FPValue.partialAlgebra .bf16) (localBody tma r iter)
    (localKernelStateAt tma r iter w0 w1)
  (st.read "output" 0).read .bf16

open private get_same get_other from bench.dist.tutorials.T05.Proofs.WordLoop in
theorem localWordFrom_bf16 (tma : Bool) (r : Fin 4) (iter : Fin 2) (w0 w1 : Word) :
    localWordFrom tma r iter (bf16Payload w0) (bf16Payload w1) =
      some (addWords (if (localRank r).val = 0 then [w1, w0] else [w0, w1])) := by
  unfold localWordFrom
  rw [read_written_word, read_written_word]
  let s := localKernelStateAt tma r iter w0 w1
  have r0 : (s.read "scatter" 0).read .bf16 = some w0 := by
    have base : s.read "scatter" 0 = s.init "scatter" 0 := Std.HashMap.getD_empty
    change (s.read "scatter" 0).read .bf16 = _; rw [base]; rfl
  have r1 : (s.read "scatter" 1).read .bf16 = some w1 := by
    have base : s.read "scatter" 1 = s.init "scatter" 1 := Std.HashMap.getD_empty
    change (s.read "scatter" 1).read .bf16 = _; rw [base]; rfl
  have ra : (s.read "scatter" (((localRank r).val + 1) % 2)).read .bf16 =
      some (if (localRank r).val = 0 then w1 else w0) := by
    fin_cases r <;> simpa [localRank] using (by first | exact r1 | exact r0)
  have rb : (s.read "scatter" (localRank r).val).read .bf16 =
      some (if (localRank r).val = 0 then w0 else w1) := by
    fin_cases r <;> simpa [localRank] using (by first | exact r0 | exact r1)
  have run : ∃ f, interp (FPValue.partialAlgebra .bf16) (localBody tma r iter) s = some f ∧
      (f.read "output" 0).read .bf16 =
        some (addWords [if (localRank r).val = 0 then w1 else w0,
                        if (localRank r).val = 0 then w0 else w1]) := by
    cases tma
    · have g : 0 < localGrid Bool.false iter := by fin_cases iter <;> decide +kernel
      obtain ⟨f, hf, ho, _⟩ := Flat.flat_of_reads "scatter" s (localRank r) _ g rfl rfl
        (by simp [s, localKernelStateAt, get_other, get_same])
        (by simp [s, localKernelStateAt, get_same]) _ _ ra rb
      exact ⟨f, hf, ho⟩
    · have width : (if iter.val = 1 then 64 else 128) = Wide.width (iter == 0) := by fin_cases iter <;> rfl
      change ∃ f, interp (FPValue.partialAlgebra .bf16)
        (VeriTile.Bench.T05.ringAt.mirror "scatter" "output" 1 1 (localRank r).val 2 256 _) s = some f ∧ _
      rw [width]
      obtain ⟨f, hf, ho, _⟩ := Wide.tma_of_reads "scatter" _ s (localRank r) rfl rfl _ _ ra rb
      exact ⟨f, hf, ho⟩
  obtain ⟨f, hf, ho⟩ := run
  change (do let st ← interp (FPValue.partialAlgebra .bf16) (localBody tma r iter) s
             (st.read "output" 0).read .bf16) = _
  rw [hf]
  split_ifs at ho ⊢ <;> exact ho

theorem localWordFrom_expected (tma : Bool) (x : Inputs) (r : Fin 4) (iter : Fin 2) :
    localWordFrom tma r iter
      (bf16Payload (x (rankAt (node r) 0) (rankAt (target r iter) (localRank r))))
      (bf16Payload (x (rankAt (node r) 1) (rankAt (target r iter) (localRank r)))) =
    some (expected x r iter) := by
  rw [localWordFrom_bf16]
  congr 1
  fin_cases r <;> fin_cases iter <;> rfl

def localReduceReads (r : Fin 4) (iter : Fin 2) : Set Addr :=
  {SerialCopy.scatter r (target r iter) 0, SerialCopy.scatter r (target r iter) 1}

def localReduceWrites (r : Fin 4) (iter : Fin 2) : Set Addr :=
  {partialSlot r (target r iter)}

def localPayload (tma : Bool) (r : Fin 4) (iter : Fin 2) (s : DistState) : Option Word :=
  localWordFrom tma r iter
    (s.cell (SerialCopy.scatter r (target r iter) 0))
    (s.cell (SerialCopy.scatter r (target r iter) 1))

def localReduceSeg (tma : Bool) (r : Fin 4) (iter : Fin 2) : Segment where
  agent := reduceStream r
  run s := (localPayload tma r iter s).map fun v =>
    s.putCell (partialSlot r (target r iter)) (bf16Payload v)
  reads _ := localReduceReads r iter
  writes _ := localReduceWrites r iter

theorem localReduceSeg_sound (tma : Bool) (r : Fin 4) (iter : Fin 2) :
    (localReduceSeg tma r iter).FootprintSound := by
  let values (s : DistState) := (localPayload tma r iter s).map fun v => fun _ : Addr => bf16Payload v
  have equal : localReduceSeg tma r iter =
      VeriTile.Tests.T05Pilot.tileAction ⟨r.val, [18]⟩
        (localReduceReads r iter) (localReduceWrites r iter) values := by
    unfold localReduceSeg VeriTile.Tests.T05Pilot.tileAction
    congr 1; funext s
    cases h : localPayload tma r iter s with
    | none => simp [values, h]
    | some v =>
      simp only [values, h, Option.map_some, Option.some.injEq]
      cases s with | mk n cell ctx =>
        apply congrArg₂ (DistState.mk n) _ rfl
        funext p
        by_cases hp : p = partialSlot r (target r iter) <;>
          simp [localReduceWrites, Function.update_apply, hp]
  rw [equal]
  apply VeriTile.Tests.T05Pilot.tileAction_sound
  · intro p hp; obtain rfl : p = partialSlot r (target r iter) := hp; fin_cases r <;> fin_cases iter <;> decide
  · intro a b agree
    simp only [values, localPayload,
      agree _ (show SerialCopy.scatter r (target r iter) 0 ∈ localReduceReads r iter by simp [localReduceReads]),
      agree _ (show SerialCopy.scatter r (target r iter) 1 ∈ localReduceReads r iter by simp [localReduceReads])]

def localCopyReads (r : Fin 4) : Set Addr := {partialSlot r (node r)}
def localCopyWrites (r : Fin 4) : Set Addr := {ownSlot r}

def localCopySeg (r : Fin 4) : Segment where
  agent := reduceStream r
  run s := some (s.putCell (ownSlot r) (s.cell (partialSlot r (node r))))
  reads _ := localCopyReads r
  writes _ := localCopyWrites r

theorem localCopySeg_sound (r : Fin 4) : (localCopySeg r).FootprintSound := by
  let values (s : DistState) : Option (Addr → MemCell) :=
    some (fun _ => s.cell (partialSlot r (node r)))
  have equal : localCopySeg r =
      VeriTile.Tests.T05Pilot.tileAction ⟨r.val, [18]⟩
        (localCopyReads r) (localCopyWrites r) values := by
    unfold localCopySeg VeriTile.Tests.T05Pilot.tileAction
    congr 1; funext s
    simp only [values, Option.map_some, Option.some.injEq]
    cases s with | mk n cell ctx =>
      apply congrArg₂ (DistState.mk n) _ rfl
      funext p
      by_cases hp : p = ownSlot r <;>
        simp [localCopyWrites, Function.update_apply, hp]
  rw [equal]
  apply VeriTile.Tests.T05Pilot.tileAction_sound
  · intro p hp; obtain rfl : p = ownSlot r := hp; fin_cases r <;> decide
  · intro a b agree
    simp only [values, agree _ (show partialSlot r (node r) ∈ localCopyReads r by simp [localCopyReads])]

def idleSeg (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

theorem idleSeg_sound (a : Agent) : (idleSeg a).FootprintSound := by
  constructor
  · intro s t h p _; cases h; rfl
  · intro s t h; cases h
    refine ⟨⟨s.view a, ?_⟩, fun b _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => simp [idleSeg, DistState.setView, DistState.view, DistState.setBlock_block]
    | group c g => simp [idleSeg, DistState.setView, DistState.view, DistState.setSubView_subView]
    | thread c g t => simp [idleSeg, DistState.setView, DistState.view, DistState.setSubView_subView]
  · intro s t _ loc
    exact ⟨rfl, rfl, fun s' h => by cases h; exact ⟨t, rfl, fun _ hp => hp.elim, loc⟩⟩

#axiomsClean scatterRoundSeg_sound
#axiomsClean localReduceSeg_sound
#axiomsClean localCopySeg_sound

/-! ## 3. Uniform single-scheduler launch definition -/

inductive Role where
  | main (r : Fin 4)
  | k11 (r : Fin 4) (e : Fin 2) (t : Fin 128)
  | reduce (r : Fin 4)
  | issuer (r : Fin 4)
  | proxy (r : Fin 4)
  deriving DecidableEq

def agentOf : Role → Agent
  | .main r => mainHost r
  | .k11 r e t => k11Lane r e t
  | .reduce r => reduceStream r
  | .issuer r => WorldBarrier.issuer r
  | .proxy r => WorldBarrier.proxy r

def roleOf (a : Agent) : Option Role :=
  match a with
  | .cta ⟨rank, [0]⟩ => if h : rank < 4 then some (.issuer ⟨rank, h⟩) else none
  | .cta ⟨rank, [16]⟩ => if h : rank < 4 then some (.proxy ⟨rank, h⟩) else none
  | .cta ⟨rank, [17]⟩ => if h : rank < 4 then some (.main ⟨rank, h⟩) else none
  | .cta ⟨rank, [18]⟩ => if h : rank < 4 then some (.reduce ⟨rank, h⟩) else none
  | .thread ⟨rank, [1]⟩ 0 t =>
      if h : rank < 4 then
        if ht : t < 128 then some (.k11 ⟨rank, h⟩ 0 ⟨t, ht⟩) else none
      else none
  | .thread ⟨rank, [2]⟩ 0 t =>
      if h : rank < 4 then
        if ht : t < 128 then some (.k11 ⟨rank, h⟩ 1 ⟨t, ht⟩) else none
      else none
  | _ => none

theorem roleOf_agentOf (rl : Role) : roleOf (agentOf rl) = some rl := by
  cases rl with
  | main r => simp [roleOf, agentOf, mainHost, r.isLt]
  | k11 r e t => fin_cases e <;> simp [roleOf, agentOf, k11Lane, k11Cta, r.isLt, t.isLt]
  | reduce r => simp [roleOf, agentOf, reduceStream, r.isLt]
  | issuer r => simp [roleOf, agentOf, WorldBarrier.issuer, r.isLt]
  | proxy r => simp [roleOf, agentOf, WorldBarrier.proxy, r.isLt]

theorem agentOf_of_roleOf {a : Agent} {rl : Role} (h : roleOf a = some rl) : a = agentOf rl := by
  cases a with
  | rank _ => simp [roleOf] at h
  | group _ _ => simp [roleOf] at h
  | cta c =>
    rcases c with ⟨rk, pid⟩
    match pid with
    | [0] => simp [roleOf] at h; rcases h with ⟨hr, rfl⟩; rfl
    | [16] => simp [roleOf] at h; rcases h with ⟨hr, rfl⟩; rfl
    | [17] => simp [roleOf] at h; rcases h with ⟨hr, rfl⟩; rfl
    | [18] => simp [roleOf] at h; rcases h with ⟨hr, rfl⟩; rfl
    | [] | [_ + 19] | [1] | [2] | [3] | [4] | [5] | [6] | [7] | [8] | [9] | [10] | [11] | [12] | [13] | [14] | [15] | _ :: _ :: _ =>
      simp [roleOf] at h
  | thread c g t =>
    rcases c with ⟨rk, pid⟩
    match pid, g with
    | [1], 0 => simp [roleOf] at h; rcases h with ⟨hr, ht, rfl⟩; rfl
    | [2], 0 => simp [roleOf] at h; rcases h with ⟨hr, ht, rfl⟩; rfl
    | [], _ | [0], _ | [_ + 3], _ | _ :: _ :: _, _ | [1], _ + 1 | [2], _ + 1 =>
      simp [roleOf] at h

theorem agentOf_injective : Function.Injective agentOf := by
  intro r₁ r₂ h
  have := congrArg roleOf h
  rw [roleOf_agentOf, roleOf_agentOf] at this
  exact Option.some.inj this

def roleGroups : Role → List Group
  | .main r =>
      [(relEm (mainHost r) (k11Start r 0), []),
       (acqEm (mainHost r) (k11Done r 0) 128, []),
       (relEm (mainHost r) (k11Start r 1), []),
       (acqEm (mainHost r) (k11Done r 1) 128, [])]
  | .k11 r e t =>
      (acqEm (k11Lane r e t) (k11Start r e) 1, []) ::
      k11BodyGroups r e t ++
      [(relEm (k11Lane r e t) (k11Done r e), [])]
  | .reduce r =>
      [(acqEm (reduceStream r) (k11Done r 0) 128, []),
       (relEm (reduceStream r) (k12Start r), []),
       (acqEm (reduceStream r) (k12Issued r) 1, []),
       (acqEm (reduceStream r) (k11Done r 1) 128, []),
       (⟨reduceStream r, .fence (.atomic .gpu .relaxed), .noValue⟩, []),
       (relEm (reduceStream r) (redDone r), [])]
  | .issuer r =>
      [(acqEm (WorldBarrier.issuer r) (k12Start r) 1, []),
       (⟨WorldBarrier.issuer r, .initiate (transfer r), .noValue⟩, []),
       (relEm (WorldBarrier.issuer r) (k12Issued r), []),
       (FourStream.acquire r, [])]
  | .proxy r =>
      [(acqEm (WorldBarrier.proxy r) (redDone r) 1, []),
       (⟨WorldBarrier.proxy r, waitFor 0, .noValue⟩, []),
       (⟨WorldBarrier.proxy r, waitFor 1, .noValue⟩, []),
       (⟨WorldBarrier.proxy r, waitFor 2, .noValue⟩, []),
       (⟨WorldBarrier.proxy r, waitFor 3, .noValue⟩, []),
       (⟨WorldBarrier.proxy r, WorldBarrier.arrive, .noValue⟩, []),
       (⟨WorldBarrier.proxy r, waitAll, .noValue⟩, []),
       (FourStream.release r, [])]

def roleSeg (tma : Bool) : Role → Nat → Segment
  | .main r, 0 => scatterRoundSeg r 0
  | .main r, 2 => scatterRoundSeg r 1
  | .reduce r, 1 => localReduceSeg tma r 0
  | .reduce r, 4 => localReduceSeg tma r 1
  | .reduce r, 5 => localCopySeg r
  | .issuer r, 4 => FinalFour.segment tma r
  | rl, _ => idleSeg (agentOf rl)

def fullRoster : Counter → Option (List Agent)
  | .rendezvous 1 => some (WorldBarrier.ranks.map WorldBarrier.proxy)
  | .phase c 0 =>
      if h : c.rank < 4 then
        match c.pid with
        | [1] => some ((List.finRange 128).map (k11Lane ⟨c.rank, h⟩ 0))
        | [2] => some ((List.finRange 128).map (k11Lane ⟨c.rank, h⟩ 1))
        | _ => none
      else none
  | _ => none

def launch (tma : Bool) (w : CellWrites) : Launch Nat where
  program a := match roleOf a with
    | some rl =>
        ⟨fun pc => roleSeg tma rl pc,
         fun pc _ => match (roleGroups rl)[pc]? with
           | some (h, t) => .emitGroup h t (fun _ => pc + 1)
           | none => .finish⟩
    | none => ⟨fun _ => idleSeg a, fun _ _ => .finish⟩
  start a := if (roleOf a).isSome then some 0 else none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster := fullRoster
  cells := w

/-- Initial state for the single-scheduler full T06 launch: populates the 16
BF16 input words, the 8 K11 int32 flag words (zero), and all rank-local stream
markers (zero). All other cells (including `scatter`, `rs_per_node`, `p2p`, and
`output`) come from the arbitrary `ambient` state. -/
def setup (x : Inputs) (ambient : DistState) : DistState :=
  { ambient with numRanks := 4, cell := fun p =>
    match p.space with
    | .global rank =>
      if h : rank < 4 then
        if p.region.name = "input" then
          if d : p.offset < 4 then bf16Payload (x ⟨rank, h⟩ ⟨p.offset, d⟩) else ambient.cell p
        else if (p.region.name = "flag" ∧ p.offset < 2)
          ∨ (p.region.name = "T06.k11.start" ∧ p.offset < 2)
          ∨ (p.region.name = "T06.k11.done" ∧ p.offset < 2)
          ∨ (p.region.name = "T06.k12.start" ∧ p.offset = 0)
          ∨ (p.region.name = "T06.k12.issued" ∧ p.offset = 0)
          ∨ (p.region.name = "T06.red.done" ∧ p.offset = 0)
          ∨ (p.region.name = "T06.final.stream" ∧ p.offset = 0)
        then MemCell.of .nat (0 : Nat)
        else ambient.cell p
      else ambient.cell p
    | _ => ambient.cell p }

theorem setup_input (x : Inputs) (ambient : DistState) (r d : Fin 4) :
    (setup x ambient).cell (SerialCopy.input r d) = bf16Payload (x r d) := by
  simp [setup, SerialCopy.input, r.isLt, d.isLt]

theorem setup_flags (x : Inputs) (ambient : DistState) :
    SerialCopy.flagsZero (setup x ambient) := by
  intro n d s
  have lt : 2 * n.val + d.val < 4 := by omega
  have hs : s.val ≤ 1 := by omega
  simp [setup, NativeWorld.flag, NativeSite.word, NativeSite.rank, lt, hs]

theorem setup_k11Start (x : Inputs) (ambient : DistState) (r : Fin 4) (e : Fin 2) :
    ((setup x ambient).cell (k11Start r e)).readAs .nat = some 0 := by
  have he : e.val ≤ 1 := by omega
  simp [setup, k11Start, r.isLt, he]

theorem setup_k11Done (x : Inputs) (ambient : DistState) (r : Fin 4) (e : Fin 2) :
    ((setup x ambient).cell (k11Done r e)).readAs .nat = some 0 := by
  have he : e.val ≤ 1 := by omega
  simp [setup, k11Done, r.isLt, he]

theorem setup_k12Start (x : Inputs) (ambient : DistState) (r : Fin 4) :
    ((setup x ambient).cell (k12Start r)).readAs .nat = some 0 := by
  simp [setup, k12Start, r.isLt]

theorem setup_k12Issued (x : Inputs) (ambient : DistState) (r : Fin 4) :
    ((setup x ambient).cell (k12Issued r)).readAs .nat = some 0 := by
  simp [setup, k12Issued, r.isLt]

theorem setup_redDone (x : Inputs) (ambient : DistState) (r : Fin 4) :
    ((setup x ambient).cell (redDone r)).readAs .nat = some 0 := by
  simp [setup, redDone, r.isLt]

theorem setup_marker (x : Inputs) (ambient : DistState) (r : Fin 4) :
    ((setup x ambient).cell (FourStream.marker r)).readAs .nat = some 0 := by
  simp [setup, FourStream.marker, r.isLt]

/-! ## 4. Uniform linear cursor and static program properties -/

def cursorAt (rl : Role) (st : Nat) : Option (Cursor Nat) :=
  if st % 2 = 0 then
    if st / 2 ≤ (roleGroups rl).length then some (.ready (st / 2)) else none
  else
    match (roleGroups rl)[st / 2]? with
    | some (h, t) => some (.waiting h t (fun _ => st / 2 + 1))
    | none => none

theorem cursorAt_even (rl : Role) (k : Nat) (hk : k ≤ (roleGroups rl).length) :
    cursorAt rl (2 * k) = some (.ready k) := by
  simp [cursorAt, hk]

theorem cursorAt_odd_lt (rl : Role) (k : Nat) {h t} (hg : (roleGroups rl)[k]? = some (h, t)) :
    cursorAt rl (2 * k + 1) = some (.waiting h t (fun _ => k + 1)) := by
  have mod1 : (2 * k + 1) % 2 = 1 := by omega
  have divk : (2 * k + 1) / 2 = k := by omega
  simp [cursorAt, mod1, divk, hg]

theorem cursorAt_done (rl : Role) : cursorAt rl (2 * (roleGroups rl).length + 1) = none := by
  have mod1 : (2 * (roleGroups rl).length + 1) % 2 = 1 := by omega
  have divk : (2 * (roleGroups rl).length + 1) / 2 = (roleGroups rl).length := by omega
  simp [cursorAt, mod1, divk]

theorem cursorAt_inj (rl : Role) {st₁ st₂ : Nat}
    (h₁ : st₁ ≤ 2 * (roleGroups rl).length + 1)
    (h₂ : st₂ ≤ 2 * (roleGroups rl).length + 1)
    (eq : cursorAt rl st₁ = cursorAt rl st₂) : st₁ = st₂ := by
  by_cases e1 : st₁ % 2 = 0 <;> by_cases e2 : st₂ % 2 = 0
  · have l1 : st₁ / 2 ≤ (roleGroups rl).length := by omega
    have l2 : st₂ / 2 ≤ (roleGroups rl).length := by omega
    simp [cursorAt, e1, e2, l1, l2] at eq; omega
  · have l1 : st₁ / 2 ≤ (roleGroups rl).length := by omega
    simp [cursorAt, e1, e2, l1] at eq
    cases h : (roleGroups rl)[st₂ / 2]? <;> simp [h] at eq
  · have l2 : st₂ / 2 ≤ (roleGroups rl).length := by omega
    simp [cursorAt, e1, e2, l2] at eq
    cases h : (roleGroups rl)[st₁ / 2]? <;> simp [h] at eq
  · simp [cursorAt, e1, e2] at eq
    cases g1 : (roleGroups rl)[st₁ / 2]? <;> cases g2 : (roleGroups rl)[st₂ / 2]? <;> simp [g1, g2] at eq
    · have := (List.getElem?_eq_none_iff).mp g1
      have := (List.getElem?_eq_none_iff).mp g2
      omega
    · have hc : st₁ / 2 + 1 = st₂ / 2 + 1 := congrFun eq.2.2 []
      omega

theorem roleGroups_cas (rl : Role) {pc : Nat} {h : Emission} {t : List Emission}
    (hg : (roleGroups rl)[pc]? = some (h, t)) :
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor = agentOf rl := by
  cases rl with
  | main r =>
    rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals obtain ⟨rfl, rfl⟩ := hg; exact ⟨Or.inl rfl, by simp [relEm, acqEm, agentOf]⟩
  | k11 r e u =>
    unfold roleGroups k11BodyGroups at hg
    by_cases hu : u.val < 2
    · simp only [hu, dif_pos] at hg
      rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
      all_goals obtain ⟨rfl, rfl⟩ := hg
      · exact ⟨Or.inl rfl, by simp [acqEm, agentOf]⟩
      · refine ⟨Or.inr ⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl⟩, ?_⟩
        simp [agentOf, k11Lane]
      · refine ⟨Or.inr ⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl⟩, ?_⟩
        simp [agentOf, k11Lane]
      · exact ⟨Or.inl rfl, by simp [agentOf]⟩
      · exact ⟨Or.inl rfl, by simp [agentOf]⟩
      · exact ⟨Or.inl rfl, by simp [relEm, agentOf]⟩
    · simp only [hu, dif_neg, not_false_eq_true] at hg
      rcases pc with _ | _ | _ | _ | pc <;> simp at hg
      all_goals obtain ⟨rfl, rfl⟩ := hg
      · exact ⟨Or.inl rfl, by simp [acqEm, agentOf]⟩
      · exact ⟨Or.inl rfl, by simp [agentOf]⟩
      · exact ⟨Or.inl rfl, by simp [agentOf]⟩
      · exact ⟨Or.inl rfl, by simp [relEm, agentOf]⟩
  | reduce r =>
    rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals obtain ⟨rfl, rfl⟩ := hg; exact ⟨Or.inl rfl, by simp [relEm, acqEm, agentOf]⟩
  | issuer r =>
    rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals obtain ⟨rfl, rfl⟩ := hg
    all_goals exact ⟨Or.inl rfl, by simp [relEm, acqEm, FourStream.acquire, agentOf]⟩
  | proxy r =>
    rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
    all_goals obtain ⟨rfl, rfl⟩ := hg
    all_goals exact ⟨Or.inl rfl, by simp [acqEm, FourStream.release, agentOf]⟩

theorem roleSeg_agent (tma : Bool) (rl : Role) (pc : Nat) :
    (roleSeg tma rl pc).agent = agentOf rl := by
  cases rl <;> cases pc with
  | zero => simp [roleSeg, scatterRoundSeg, idleSeg, agentOf]
  | succ pc =>
    cases pc with
    | zero => simp [roleSeg, localReduceSeg, idleSeg, agentOf]
    | succ pc =>
      cases pc with
      | zero => simp [roleSeg, scatterRoundSeg, idleSeg, agentOf]
      | succ pc =>
        cases pc with
        | zero => simp [roleSeg, idleSeg, agentOf]
        | succ pc =>
          cases pc with
          | zero => simp [roleSeg, localReduceSeg, FinalFour.segment, FinalFour.actor, WorldBarrier.issuer, idleSeg, agentOf]
          | succ pc =>
            cases pc with
            | zero => simp [roleSeg, localCopySeg, idleSeg, agentOf]
            | succ _ => simp [roleSeg, idleSeg, agentOf]

theorem roleSeg_sound (tma : Bool) (rl : Role) (pc : Nat) :
    (roleSeg tma rl pc).FootprintSound := by
  cases rl with
  | main r =>
    rcases pc with _ | _ | _ | _
    · exact scatterRoundSeg_sound r 0
    · exact idleSeg_sound _
    · exact scatterRoundSeg_sound r 1
    · exact idleSeg_sound _
  | k11 r e t => exact idleSeg_sound _
  | reduce r =>
    rcases pc with _ | _ | _ | _ | _ | _ | _
    · exact idleSeg_sound _
    · exact localReduceSeg_sound tma r 0
    · exact idleSeg_sound _
    · exact idleSeg_sound _
    · exact localReduceSeg_sound tma r 1
    · exact localCopySeg_sound r
    · exact idleSeg_sound _
  | issuer r =>
    rcases pc with _ | _ | _ | _ | _ | _
    · exact idleSeg_sound _
    · exact idleSeg_sound _
    · exact idleSeg_sound _
    · exact idleSeg_sound _
    · exact FinalFour.footprint tma r
    · exact idleSeg_sound _
  | proxy r => exact idleSeg_sound _


/-! ## 5. Linear state tracking and unconditional `SoundLaunch` -/

/-- Exact stage `0 .. 2 * (roleGroups rl).length + 1` read directly from the cursor. -/
def stageOf (s : Config Nat) (rl : Role) : Nat :=
  match s.pc (agentOf rl) with
  | some (.ready k) => 2 * k
  | some (.waiting _ _ k) => 2 * (k [] - 1) + 1
  | none => 2 * (roleGroups rl).length + 1

theorem stageOf_cursorAt (rl : Role) {st : Nat} (hb : st ≤ 2 * (roleGroups rl).length + 1) :
    (match cursorAt rl st with
     | some (.ready k) => 2 * k
     | some (.waiting _ _ k) => 2 * (k [] - 1) + 1
     | none => 2 * (roleGroups rl).length + 1) = st := by
  unfold cursorAt
  by_cases he : st % 2 = 0
  · have hl : st / 2 ≤ (roleGroups rl).length := by omega
    rw [if_pos he, if_pos hl]
    change 2 * (st / 2) = st
    omega
  · rw [if_neg he]
    cases hg : (roleGroups rl)[st / 2]? with
    | none =>
      have hge := List.getElem?_eq_none_iff.mp hg
      change 2 * (roleGroups rl).length + 1 = st
      omega
    | some g =>
      rcases g with ⟨h, t⟩
      change 2 * (st / 2 + 1 - 1) + 1 = st
      omega

def expectedArr (st : Role → Nat) (c : Counter) (a : Agent) : Nat :=
  match c with
  | .rendezvous 1 =>
      match roleOf a with
      | some (.proxy r) => if 12 ≤ st (.proxy r) then 1 else 0
      | _ => 0
  | .phase cta 0 =>
      match roleOf a with
      | some (.k11 r e u) =>
          if cta = k11Cta r e then
            if (if u.val < 2 then 8 else 4) ≤ st (.k11 r e u) then 1 else 0
          else 0
      | _ => 0
  | _ => 0

/-- Exact linear stage assignment and program-owner invariant valid from *any* initial `DistState`. -/
structure LinearInv (l : Launch Nat) (s : Config Nat) : Prop where
  bound : ∀ rl, stageOf s rl ≤ 2 * (roleGroups rl).length + 1
  pcRole : ∀ rl, s.pc (agentOf rl) = cursorAt rl (stageOf s rl)
  pcOther : ∀ a, roleOf a = none → s.pc a = none
  ownerEq : ∀ o ∈ s.history, ∀ a, o.program? = some a → o.owner = a
  histEvent : ∀ o ∈ s.history, ∀ a e, o.event? = some (a, e) →
    (∃ rl pc h t, a = agentOf rl ∧ (roleGroups rl)[pc]? = some (h, t) ∧
      2 * pc + 2 ≤ stageOf s rl ∧ ∃ x ∈ h :: t, x.actor = a ∧ x.event = e) ∨
    (∃ r : Fin 4, a = WorldBarrier.issuer r ∧ e = .complete (transfer r) ∧ 4 ≤ stageOf s (.issuer r))
  pendFrom : ∀ o ∈ s.pending, ∃ r : Fin 4, o.owner = WorldBarrier.issuer r ∧
    o.transfer = transfer r ∧ 4 ≤ stageOf s (.issuer r)
  rosterDisc : RosterDiscipline l s.trace
  barrierArr : ∀ c a, c.IsBarrier → Trace.arrivals s.trace a c = expectedArr (stageOf s) c a

private theorem stageOf_update {s : Config Nat} {rl : Role} {st : Nat}
    (hb : st ≤ 2 * (roleGroups rl).length + 1) (m : DistState) (h : History) (p : List Outstanding) :
    ∀ rl', stageOf (Config.mk ⟨m, h, p⟩ (Function.update s.pc (agentOf rl) (cursorAt rl st))) rl' =
      Function.update (stageOf s) rl st rl' := by
  intro rl'
  by_cases eq : rl' = rl
  · subst eq
    simp only [stageOf, Function.update_self]
    exact stageOf_cursorAt rl' hb
  · have ne : agentOf rl' ≠ agentOf rl := fun e => eq (agentOf_injective e)
    simp only [stageOf, Function.update_of_ne ne, Function.update_of_ne eq]

private theorem trace_arrivals_append (tr₁ tr₂ : Trace) (a : Agent) (c : Counter) :
    Trace.arrivals (tr₁ ++ tr₂) a c = Trace.arrivals tr₁ a c + Trace.arrivals tr₂ a c := by
  simp [Trace.arrivals, List.countP_append]

private theorem trace_arrivals_singleton (x : Agent × Event) (a : Agent) (c : Counter) :
    Trace.arrivals [x] a c = if x.1 = a ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp [Trace.arrivals]

private theorem roster_nodup_world : (WorldBarrier.ranks.map WorldBarrier.proxy).Nodup := by decide

private theorem roster_nodup_k11 (r : Fin 4) (e : Fin 2) :
    ((List.finRange 128).map (k11Lane r e)).Nodup := by
  apply List.Nodup.map _ (List.nodup_finRange 128)
  intro t₁ t₂ h
  simp only [k11Lane, Agent.thread.injEq] at h
  exact Fin.ext h.2.2

private theorem list_split_append_last {α : Type} {tr pre post : List α} {x y : α}
    (eq : tr ++ [x] = pre ++ y :: post) :
    (post = [] ∧ pre = tr ∧ y = x) ∨ ∃ post', tr = pre ++ y :: post' := by
  cases post with
  | nil =>
    have ⟨h1, h2⟩ : tr = pre ∧ x = y := by simpa using eq
    exact Or.inl ⟨rfl, h1.symm, h2.symm⟩
  | cons z zs =>
    have hlen : pre.length + 1 ≤ tr.length := by
      have := congrArg List.length eq; simp at this; omega
    have htake := congrArg (List.take tr.length) eq
    rw [List.take_left, List.take_append, List.take_of_length_le (by omega)] at htake
    have hpos : 0 < tr.length - pre.length := by omega
    obtain ⟨d, hd⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hpos)
    rw [hd, List.take_succ_cons] at htake
    exact Or.inr ⟨(z :: zs).take d, htake⟩

private theorem roster_disc_append {l : Launch Nat} {tr : Trace} {x : Agent × Event}
    (old : RosterDiscipline l tr)
    (atX : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post eq c hc
  rcases list_split_append_last eq with ⟨rfl, rfl, rfl⟩ | ⟨post', htr⟩
  · exact atX c hc
  · exact old pre y post' htr c hc

private theorem nonbarrier_step {l : Launch Nat} {tr : Trace} {x : Agent × Event}
    (old : RosterDiscipline l tr)
    (nb : ∀ b, x.2.bump? = some b → ¬ b.counter.IsBarrier)
    (nw : ∀ c cmp n m, x.2 = .wait c cmp n m → ¬ c.IsBarrier) :
    RosterDiscipline l (tr ++ [x]) :=
  roster_disc_append old (fun c hc =>
    ⟨fun b hb eq => absurd (eq ▸ hc) (nb b hb),
     fun cmp n m _ hw _ => absurd hc (nw c cmp n m hw)⟩)

private theorem expectedArr_update_nonArrive {st : Role → Nat} {rl : Role} {v : Nat}
    (hproxy : ∀ r, rl = .proxy r → (12 ≤ v ↔ 12 ≤ st (.proxy r)))
    (hk11 : ∀ r e u, rl = .k11 r e u →
      ((if u.val < 2 then 8 else 4) ≤ v ↔ (if u.val < 2 then 8 else 4) ≤ st (.k11 r e u)))
    (c : Counter) (a : Agent) :
    expectedArr (Function.update st rl v) c a = expectedArr st c a := by
  unfold expectedArr
  cases c with
  | rendezvous i =>
    cases i with | zero => rfl | succ i =>
      cases i with | succ _ => rfl | zero =>
        cases roleOf a with
        | none => rfl
        | some rl' =>
          cases rl' with
          | proxy r =>
            by_cases eq : Role.proxy r = rl
            · subst eq; simp [Function.update_self, hproxy r rfl]
            · simp [Function.update_of_ne eq]
          | _ => rfl
  | phase cta k =>
    cases k with | succ _ => rfl | zero =>
      cases roleOf a with
      | none => rfl
      | some rl' =>
        cases rl' with
        | k11 r e u =>
          by_cases eq : Role.k11 r e u = rl
          · subst eq
            by_cases hcta : cta = k11Cta r e
            · simp only [hcta, if_true, Function.update_self, hk11 r e u rfl]
            · simp only [hcta, if_false]
          · simp [Function.update_of_ne eq]
        | _ => rfl
  | _ => rfl

private theorem fireGroup_linear {tma : Bool} {w : CellWrites} {s : Config Nat}
    (inv : LinearInv (launch tma w) s) {rl : Role} {pc : Nat} {h : Emission} {t : List Emission}
    (hst : stageOf s rl = 2 * pc + 1)
    (hg : (roleGroups rl)[pc]? = some (h, t))
    {final : Machine} {vs : List (Option MemCell)}
    (grp : FireGroup (launch tma w) (agentOf rl) s.toMachine (h :: t) final vs) :
    LinearInv (launch tma w)
      { final with pc := Function.update s.pc (agentOf rl) (some (.ready (pc + 1))) } := by
  have pcLt : pc < (roleGroups rl).length := (List.getElem?_eq_some_iff.mp hg).1
  have hcur : some (.ready (pc + 1)) = cursorAt rl (2 * pc + 2) := (cursorAt_even rl (pc + 1) (by omega)).symm
  let cfg' : Config Nat := { final with pc := Function.update s.pc (agentOf rl) (some (.ready (pc + 1))) }
  have hst' : ∀ rl', stageOf cfg' rl' = Function.update (stageOf s) rl (2 * pc + 2) rl' := by
    intro rl'
    change stageOf (Config.mk ⟨final.mem, final.history, final.pending⟩
      (Function.update s.pc (agentOf rl) (some (.ready (pc + 1))))) rl' = _
    rw [hcur]
    exact stageOf_update (by omega) final.mem final.history final.pending rl'
  have stBound : ∀ rl', stageOf cfg' rl' ≤ 2 * (roleGroups rl').length + 1 := by
    intro rl'; rw [hst' rl']; by_cases eq : rl' = rl
    · subst eq; simp; omega
    · simp [eq]; exact inv.bound rl'
  have stPc : ∀ rl', cfg'.pc (agentOf rl') = cursorAt rl' (stageOf cfg' rl') := by
    intro rl'; rw [hst' rl']; by_cases eq : rl' = rl
    · subst eq; simp [cfg', hcur]
    · simp only [cfg', Function.update_of_ne eq, Function.update_of_ne (fun e => eq (agentOf_injective e))]
      exact inv.pcRole rl'
  have stOther : ∀ a, roleOf a = none → cfg'.pc a = none := by
    intro a ha
    have ne : a ≠ agentOf rl := fun eq => by rw [eq, roleOf_agentOf] at ha; cases ha
    simp [cfg', Function.update_of_ne ne, inv.pcOther a ha]
  have ⟨hCas, hown⟩ := roleGroups_cas rl hg
  have groupStep : ∀ (m₀ : Machine) (em : Emission) (mem₁ : DistState) (hist₁ : History) (pend₁ : List Outstanding) (v : Option MemCell)
      (_ : em ∈ h :: t)
      (_ : Fire (launch tma w) m₀ em mem₁ pend₁ v),
      hist₁ = m₀.history ++ [.issued (agentOf rl) em] →
      (∀ o ∈ m₀.history, ∀ a, o.program? = some a → o.owner = a) →
      (∀ o ∈ m₀.history, ∀ a e, o.event? = some (a, e) →
        (∃ rl' pc' h' t', a = agentOf rl' ∧ (roleGroups rl')[pc']? = some (h', t') ∧
          2 * pc' + 2 ≤ stageOf cfg' rl' ∧ ∃ x ∈ h' :: t', x.actor = a ∧ x.event = e) ∨
        (∃ r : Fin 4, a = WorldBarrier.issuer r ∧ e = .complete (transfer r) ∧ 4 ≤ stageOf cfg' (.issuer r))) →
      (∀ o ∈ m₀.pending, ∃ r : Fin 4, o.owner = WorldBarrier.issuer r ∧
        o.transfer = transfer r ∧ 4 ≤ stageOf cfg' (.issuer r)) →
      (∀ o ∈ hist₁, ∀ a, o.program? = some a → o.owner = a) ∧
      (∀ o ∈ hist₁, ∀ a e, o.event? = some (a, e) →
        (∃ rl' pc' h' t', a = agentOf rl' ∧ (roleGroups rl')[pc']? = some (h', t') ∧
          2 * pc' + 2 ≤ stageOf cfg' rl' ∧ ∃ x ∈ h' :: t', x.actor = a ∧ x.event = e) ∨
        (∃ r : Fin 4, a = WorldBarrier.issuer r ∧ e = .complete (transfer r) ∧ 4 ≤ stageOf cfg' (.issuer r))) ∧
      (∀ o ∈ pend₁, ∃ r : Fin 4, o.owner = WorldBarrier.issuer r ∧
        o.transfer = transfer r ∧ 4 ≤ stageOf cfg' (.issuer r)) := by
    intro m₀ em mem₁ hist₁ pend₁ v inG fire hhist ho he hp
    have actEq : em.actor = agentOf rl := hown em inG
    refine ⟨?_, ?_, ?_⟩
    · intro o mo a pa; rw [hhist] at mo
      rcases List.mem_append.mp mo with old | last
      · exact ho o old a pa
      · simp at last; subst o; simp [Occurrence.program?] at pa; subst pa; exact actEq
    · intro o mo a e ev; rw [hhist] at mo
      rcases List.mem_append.mp mo with old | last
      · exact he o old a e ev
      · simp at last; subst o; simp [Occurrence.event?] at ev
        obtain ⟨h1, h2⟩ := ev
        exact Or.inl ⟨rl, pc, h, t, h1.symm.trans actEq, hg, by rw [hst' rl]; simp, em, inG, h1, h2⟩
    · intro o mo
      cases fire with
      | initiate a tr _ =>
        rcases List.mem_cons.mp mo with rfl | old
        · cases rl with
          | issuer r =>
            rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
            all_goals obtain ⟨rfl, rfl⟩ := hg
            all_goals simp [acqEm, relEm, FourStream.acquire, FourStream.book, CurrentStreamOrder.Bookkeeping.acquire] at inG
            exact ⟨r, inG.1, inG.2, by rw [hst']; simp⟩
          | main _ =>
            rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
            all_goals (obtain ⟨rfl, rfl⟩ := hg; simp [relEm, acqEm] at inG)
          | reduce _ =>
            rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
            all_goals (obtain ⟨rfl, rfl⟩ := hg; simp [relEm, acqEm] at inG)
          | proxy _ =>
            rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
            all_goals (obtain ⟨rfl, rfl⟩ := hg; simp [acqEm, FourStream.release, FourStream.book, CurrentStreamOrder.Bookkeeping.release, waitFor, WorldBarrier.arrive, waitAll] at inG)
          | k11 _ _ u =>
            unfold roleGroups k11BodyGroups at hg
            by_cases hu : u.val < 2
            · simp only [hu, dif_pos] at hg
              rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
              all_goals (obtain ⟨rfl, rfl⟩ := hg; simp [acqEm, relEm] at inG)
            · simp only [hu, dif_neg, not_false_eq_true] at hg
              rcases pc with _ | _ | _ | _ | pc <;> simp at hg
              all_goals (obtain ⟨rfl, rfl⟩ := hg; simp [acqEm, relEm] at inG)
        · exact hp o old
      | load | store | update | fence | wait | bump | discardAdd => exact hp o mo
  have liftE : ∀ o ∈ s.history, ∀ a e, o.event? = some (a, e) →
      (∃ rl' pc' h' t', a = agentOf rl' ∧ (roleGroups rl')[pc']? = some (h', t') ∧
        2 * pc' + 2 ≤ stageOf cfg' rl' ∧ ∃ x ∈ h' :: t', x.actor = a ∧ x.event = e) ∨
      (∃ r : Fin 4, a = WorldBarrier.issuer r ∧ e = .complete (transfer r) ∧ 4 ≤ stageOf cfg' (.issuer r)) := by
    intro o mo a e ev
    rcases inv.histEvent o mo a e ev with ⟨rl', pc', h', t', ha, hg', hle, hx⟩ | ⟨r, ha, he, hle⟩
    · refine Or.inl ⟨rl', pc', h', t', ha, hg', ?_, hx⟩
      rw [hst' rl']; by_cases eq : rl' = rl
      · subst eq; simp; omega
      · simp [eq]; exact hle
    · refine Or.inr ⟨r, ha, he, ?_⟩
      rw [hst']; by_cases eq : Role.issuer r = rl
      · rw [eq]; simp; rw [← eq] at hst; omega
      · simp [eq]; exact hle
  have liftP : ∀ o ∈ s.pending, ∃ r : Fin 4, o.owner = WorldBarrier.issuer r ∧
      o.transfer = transfer r ∧ 4 ≤ stageOf cfg' (.issuer r) := by
    intro o mo
    obtain ⟨r, ha, ht, hle⟩ := inv.pendFrom o mo
    refine ⟨r, ha, ht, ?_⟩
    rw [hst']; by_cases eq : Role.issuer r = rl
    · rw [eq]; simp; rw [← eq] at hst; omega
    · simp [eq]; exact hle
  have stFunEq : stageOf cfg' = Function.update (stageOf s) rl (2 * pc + 2) := funext hst'
  cases grp with
  | @cons _ _ mem1 pend1 v1 _ _ vs1 _ _ _ fire1 rest =>
    cases rest with
    | nil =>
      have ⟨ho1, he1, hp1⟩ := groupStep s.toMachine h mem1 (s.history ++ [.issued (agentOf rl) h]) pend1
        v1 (List.mem_cons_self ..) fire1 rfl inv.ownerEq liftE liftP
      have htr : cfg'.trace = s.trace ++ [(h.actor, h.event)] := by
        simp [cfg', Machine.trace, Occurrence.event?]
      have nonB (nb : ∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier)
          (nw : ∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier)
          (hp : ∀ r, rl = .proxy r → (12 ≤ 2 * pc + 2 ↔ 12 ≤ stageOf s (.proxy r)))
          (hk : ∀ r e u, rl = .k11 r e u →
            ((if u.val < 2 then 8 else 4) ≤ 2 * pc + 2 ↔ (if u.val < 2 then 8 else 4) ≤ stageOf s (.k11 r e u))) :
          RosterDiscipline (launch tma w) cfg'.trace ∧
          ∀ c a, c.IsBarrier → Trace.arrivals cfg'.trace a c = expectedArr (stageOf cfg') c a := by
        rw [htr, stFunEq]
        refine ⟨nonbarrier_step inv.rosterDisc nb nw, fun c a hc => ?_⟩
        rw [trace_arrivals_append, inv.barrierArr c a hc, trace_arrivals_singleton,
          expectedArr_update_nonArrive hp hk]
        have h0 : ¬ (h.actor = a ∧ h.event.bump?.map Bump.counter = some c) := by
          rintro ⟨_, hb⟩
          cases hb' : h.event.bump? with
          | none => simp [hb'] at hb
          | some b => simp [hb'] at hb; exact nb b hb' (hb ▸ hc)
        rw [if_neg h0, Nat.add_zero]
      have ⟨hRD, hBA⟩ : RosterDiscipline (launch tma w) cfg'.trace ∧
          ∀ c a, c.IsBarrier → Trace.arrivals cfg'.trace a c = expectedArr (stageOf cfg') c a := by
        cases rl with
        | main r =>
          rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg <;> obtain ⟨rfl, rfl⟩ := hg <;>
            exact nonB
              (by intro b hb; simp [relEm, acqEm, Event.bump?] at hb; try (subst hb; simp [Counter.IsBarrier]))
              (by intro c cmp n m hw; simp [relEm, acqEm] at hw; try (obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier]))
              (fun _ h => by cases h) (fun _ _ _ h => by cases h)
        | reduce r =>
          rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg <;> obtain ⟨rfl, rfl⟩ := hg <;>
            exact nonB
              (by intro b hb; simp [relEm, acqEm, Event.bump?] at hb; try (subst hb; simp [Counter.IsBarrier]))
              (by intro c cmp n m hw; simp [relEm, acqEm] at hw; try (obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier]))
              (fun _ h => by cases h) (fun _ _ _ h => by cases h)
        | issuer r =>
          rcases pc with _ | _ | _ | _ | pc <;> simp [roleGroups] at hg <;> obtain ⟨rfl, rfl⟩ := hg <;>
            exact nonB
              (by intro b hb; simp [relEm, acqEm, FourStream.acquire, FourStream.book, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb; try (subst hb; simp [Counter.IsBarrier]))
              (by intro c cmp n m hw; simp [relEm, acqEm, FourStream.acquire, FourStream.book, CurrentStreamOrder.Bookkeeping.acquire] at hw; try (obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier]))
              (fun _ h => by cases h) (fun _ _ _ h => by cases h)
        | proxy r =>
          rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
          all_goals obtain ⟨rfl, rfl⟩ := hg
          · exact nonB (by intro b hb; simp [acqEm, Event.bump?] at hb)
              (by intro c cmp n m hw; simp [acqEm] at hw; obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier])
              (fun _ e => by cases e; omega) (fun _ _ _ h => by cases h)
          · exact nonB (by intro b hb; simp [waitFor, Event.bump?] at hb)
              (by intro c cmp n m hw; simp [waitFor] at hw; obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier])
              (fun _ e => by cases e; omega) (fun _ _ _ h => by cases h)
          · exact nonB (by intro b hb; simp [waitFor, Event.bump?] at hb)
              (by intro c cmp n m hw; simp [waitFor] at hw; obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier])
              (fun _ e => by cases e; omega) (fun _ _ _ h => by cases h)
          · exact nonB (by intro b hb; simp [waitFor, Event.bump?] at hb)
              (by intro c cmp n m hw; simp [waitFor] at hw; obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier])
              (fun _ e => by cases e; omega) (fun _ _ _ h => by cases h)
          · exact nonB (by intro b hb; simp [waitFor, Event.bump?] at hb)
              (by intro c cmp n m hw; simp [waitFor] at hw; obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier])
              (fun _ e => by cases e; omega) (fun _ _ _ h => by cases h)
          · -- pc 5: WorldBarrier.arrive
            have hArr0 : Trace.arrivals s.trace (WorldBarrier.proxy r) (.rendezvous 1) = 0 := by
              rw [inv.barrierArr (.rendezvous 1) (WorldBarrier.proxy r) trivial]
              unfold expectedArr
              change (match roleOf (agentOf (.proxy r)) with | some (.proxy q) => if 12 ≤ stageOf s (.proxy q) then 1 else 0 | _ => 0) = 0
              rw [roleOf_agentOf]; simp [hst]
            rw [htr, stFunEq]
            refine ⟨roster_disc_append inv.rosterDisc (fun c hc => ⟨?_, ?_⟩), fun c a hc => ?_⟩
            · intro b hb eq; simp [WorldBarrier.arrive, Event.bump?] at hb; subst b; subst c
              exact ⟨WorldBarrier.ranks.map WorldBarrier.proxy, .shmem .release, rfl, roster_nodup_world, rfl,
                List.mem_map.mpr ⟨r.val, by fin_cases r <;> decide, rfl⟩, rfl, Or.inl hArr0⟩
            · intro _ _ _ _ hw _; simp [WorldBarrier.arrive] at hw
            · rw [trace_arrivals_append, inv.barrierArr c a hc, trace_arrivals_singleton]
              cases c with
              | rendezvous i =>
                cases i with | zero => simp [WorldBarrier.arrive, Event.bump?, expectedArr] | succ i =>
                  cases i with | succ _ => simp [WorldBarrier.arrive, Event.bump?, expectedArr] | zero =>
                    by_cases ha : a = WorldBarrier.proxy r
                    · subst ha
                      have hro : roleOf (WorldBarrier.proxy r) = some (.proxy r) := roleOf_agentOf (.proxy r)
                      simp [expectedArr, hro, WorldBarrier.arrive, Event.bump?, hst]
                    · simp [WorldBarrier.arrive, Event.bump?, Ne.symm ha, expectedArr]
                      cases hro : roleOf a with
                      | none => rfl
                      | some rl' =>
                        cases rl' with
                        | proxy q =>
                          have neq : Role.proxy q ≠ Role.proxy r := fun e => ha ((agentOf_of_roleOf hro).trans (congrArg agentOf e))
                          simp [neq]
                        | _ => rfl
              | phase cta k =>
                simp [WorldBarrier.arrive, Event.bump?, expectedArr]
                cases k with | succ _ => rfl | zero =>
                  cases roleOf a with
                  | none => rfl
                  | some rl' => cases rl' <;> simp
              | _ => cases hc
          · -- pc 6: waitAll
            have hArr1 : Trace.arrivals s.trace (WorldBarrier.proxy r) (.rendezvous 1) = 1 := by
              rw [inv.barrierArr (.rendezvous 1) (WorldBarrier.proxy r) trivial]
              unfold expectedArr
              change (match roleOf (agentOf (.proxy r)) with | some (.proxy q) => if 12 ≤ stageOf s (.proxy q) then 1 else 0 | _ => 0) = 1
              rw [roleOf_agentOf]; simp [hst]
            rw [htr, stFunEq]
            refine ⟨roster_disc_append inv.rosterDisc (fun c hc => ⟨?_, ?_⟩), fun c a hc => ?_⟩
            · intro b hb _; simp [waitAll, Event.bump?] at hb
            · intro cmp n m members hw hr
              simp [waitAll] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
              simp [launch, fullRoster] at hr; subst members
              exact ⟨List.mem_map.mpr ⟨r.val, by fin_cases r <;> decide, rfl⟩, rfl, by rw [hArr1]; decide, by rw [hArr1]; rfl⟩
            · rw [trace_arrivals_append, inv.barrierArr c a hc, trace_arrivals_singleton,
                expectedArr_update_nonArrive (fun _ e => by cases e; simp [hst]) (fun _ _ _ h => by cases h)]
              simp [waitAll, Event.bump?]
          · -- pc 7: FourStream.release r
            exact nonB
              (by intro b hb; simp [FourStream.release, FourStream.book, CurrentStreamOrder.Bookkeeping.release, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier])
              (by intro c cmp n m hw; simp [FourStream.release, FourStream.book, CurrentStreamOrder.Bookkeeping.release] at hw)
              (fun _ e => by cases e; omega) (fun _ _ _ h => by cases h)
        | k11 r e u =>
          unfold roleGroups k11BodyGroups at hg
          have phaseRoster : (launch tma w).roster (.phase (k11Cta r e) 0) =
              some ((List.finRange 128).map (k11Lane r e)) := by
            fin_cases e <;> simp [launch, fullRoster, k11Cta, r.isLt]
          have memRoster : k11Lane r e u ∈ (List.finRange 128).map (k11Lane r e) :=
            List.mem_map.mpr ⟨u, List.mem_finRange u, rfl⟩
          have doArrive (hthr : (if u.val < 2 then 8 else 4) = 2 * pc + 2)
              (hEq : h = (k11Arrive r e u).1) :
              RosterDiscipline (launch tma w) cfg'.trace ∧
              ∀ c a, c.IsBarrier → Trace.arrivals cfg'.trace a c = expectedArr (stageOf cfg') c a := by
            have hArr0 : Trace.arrivals s.trace (k11Lane r e u) (.phase (k11Cta r e) 0) = 0 := by
              rw [inv.barrierArr (.phase (k11Cta r e) 0) (k11Lane r e u) trivial]
              unfold expectedArr
              change (match roleOf (agentOf (.k11 r e u)) with
                | some (.k11 r' e' u') => if k11Cta r e = k11Cta r' e' then
                    if (if u'.val < 2 then 8 else 4) ≤ stageOf s (.k11 r' e' u') then 1 else 0 else 0
                | _ => 0) = 0
              rw [roleOf_agentOf]; simp only [if_true, hthr, hst]; split_ifs <;> first | rfl | omega
            rw [htr, stFunEq, hEq]
            refine ⟨roster_disc_append inv.rosterDisc (fun c hc => ⟨?_, ?_⟩), fun c a hc => ?_⟩
            · intro b hb eq; simp [k11Arrive, Event.bump?] at hb; subst b; subst c
              exact ⟨(List.finRange 128).map (k11Lane r e), .atomic .cta .release, phaseRoster,
                roster_nodup_k11 r e, rfl, memRoster, rfl, Or.inl hArr0⟩
            · intro _ _ _ _ hw _; simp [k11Arrive] at hw
            · rw [trace_arrivals_append, inv.barrierArr c a hc, trace_arrivals_singleton]
              cases c with
              | rendezvous i =>
                simp [k11Arrive, Event.bump?, expectedArr]
                cases i with | zero => rfl | succ i => cases i with | succ _ => rfl | zero =>
                  cases roleOf a with | none => rfl | some rl' => cases rl' <;> simp
              | phase cta k =>
                cases k with | succ _ => simp [k11Arrive, Event.bump?, expectedArr] | zero =>
                  by_cases hca : cta = k11Cta r e ∧ a = k11Lane r e u
                  · obtain ⟨rfl, rfl⟩ := hca
                    have hro : roleOf (k11Lane r e u) = some (.k11 r e u) := roleOf_agentOf (.k11 r e u)
                    unfold expectedArr
                    simp only [hro, k11Arrive, Event.bump?, Option.map_some, true_and, if_true,
                      Function.update_self, hthr, hst]
                    split_ifs <;> omega
                  · have hne : ¬ (k11Lane r e u = a ∧ k11Cta r e = cta) := fun ⟨h1, h2⟩ => hca ⟨h2.symm, h1.symm⟩
                    simp [k11Arrive, Event.bump?, hne, expectedArr]
                    cases hro : roleOf a with
                    | none => rfl
                    | some rl' =>
                      cases rl' with
                      | k11 r' e' u' =>
                        by_cases heq : Role.k11 r' e' u' = Role.k11 r e u
                        · cases heq
                          have : cta ≠ k11Cta r e := fun h' => hca ⟨h', agentOf_of_roleOf hro⟩
                          simp [this]
                        · simp [heq]
                      | _ => rfl
              | _ => cases hc
          have doWait (hthr : (if u.val < 2 then 8 else 4) ≤ stageOf s (.k11 r e u))
              (hEq : h = (k11Wait r e u).1) :
              RosterDiscipline (launch tma w) cfg'.trace ∧
              ∀ c a, c.IsBarrier → Trace.arrivals cfg'.trace a c = expectedArr (stageOf cfg') c a := by
            have hArr1 : Trace.arrivals s.trace (k11Lane r e u) (.phase (k11Cta r e) 0) = 1 := by
              rw [inv.barrierArr (.phase (k11Cta r e) 0) (k11Lane r e u) trivial]
              unfold expectedArr
              change (match roleOf (agentOf (.k11 r e u)) with
                | some (.k11 r' e' u') => if k11Cta r e = k11Cta r' e' then
                    if (if u'.val < 2 then 8 else 4) ≤ stageOf s (.k11 r' e' u') then 1 else 0 else 0
                | _ => 0) = 1
              rw [roleOf_agentOf]; simp only [if_true, hthr]
            rw [htr, stFunEq, hEq]
            refine ⟨roster_disc_append inv.rosterDisc (fun c hc => ⟨?_, ?_⟩), fun c a hc => ?_⟩
            · intro b hb _; simp [k11Wait, Event.bump?] at hb
            · intro cmp n m members hw hr
              simp [k11Wait] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
              rw [phaseRoster] at hr; cases hr
              exact ⟨memRoster, rfl, by simp [k11Wait, hArr1], by simp [k11Wait, hArr1]⟩
            · rw [trace_arrivals_append, inv.barrierArr c a hc, trace_arrivals_singleton,
                expectedArr_update_nonArrive (fun _ e => by cases e)
                  (fun _ _ _ eq => by cases eq; constructor <;> intro _ <;> omega)]
              simp [k11Wait, Event.bump?]
          by_cases hu : u.val < 2
          · simp only [hu, dif_pos] at hg
            rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp [k11Send, k11Recv] at hg
            · obtain ⟨rfl, rfl⟩ := hg
              exact nonB (by intro b hb; simp [acqEm, Event.bump?] at hb)
                (by intro c cmp n m hw; simp [acqEm] at hw; obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier])
                (fun _ e => by cases e) (fun _ _ _ eq => by cases eq; simp [hu, hst])
            · obtain ⟨rfl, _⟩ := hg; exact doArrive (by simp [hu]) rfl
            · obtain ⟨rfl, _⟩ := hg; exact doWait (by simp [hu, hst]) rfl
            · obtain ⟨rfl, rfl⟩ := hg
              exact nonB (by intro b hb; simp [relEm, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier])
                (by intro c cmp n m hw; simp [relEm] at hw)
                (fun _ e => by cases e) (fun _ _ _ eq => by cases eq; simp [hu, hst])
          · simp only [hu, dif_neg, not_false_eq_true] at hg
            rcases pc with _ | _ | _ | _ | pc <;> simp at hg
            · obtain ⟨rfl, rfl⟩ := hg
              exact nonB (by intro b hb; simp [acqEm, Event.bump?] at hb)
                (by intro c cmp n m hw; simp [acqEm] at hw; obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier])
                (fun _ e => by cases e) (fun _ _ _ eq => by cases eq; simp [hu, hst])
            · obtain ⟨rfl, _⟩ := hg; exact doArrive (by simp [hu]) rfl
            · obtain ⟨rfl, _⟩ := hg; exact doWait (by simp [hu, hst]) rfl
            · obtain ⟨rfl, rfl⟩ := hg
              exact nonB (by intro b hb; simp [relEm, Event.bump?] at hb; subst hb; simp [Counter.IsBarrier])
                (by intro c cmp n m hw; simp [relEm] at hw)
                (fun _ e => by cases e) (fun _ _ _ eq => by cases eq; simp [hu, hst])
      exact ⟨stBound, stPc, stOther, ho1, he1, hp1, hRD, hBA⟩
    | @cons _ e2 mem2 pend2 v2 rest2 _ _ _ _ _ fire2 rest3 =>
      rcases hCas with htNil | ⟨a0, p0, exp0, nxt0, sc0, ro0, wo0, rfl, htail, _, _⟩
      · cases htNil
      cases htail
      cases rest3
      have ⟨ho1, he1, hp1⟩ := groupStep s.toMachine _ mem1 (s.history ++ [.issued (agentOf rl) _]) pend1
        v1 (List.mem_cons_self ..) fire1 rfl inv.ownerEq liftE liftP
      have ⟨ho2, he2, hp2⟩ := groupStep ⟨mem1, s.history ++ [.issued (agentOf rl) _], pend1⟩ _
        mem2 ((s.history ++ [.issued (agentOf rl) _]) ++ [.issued (agentOf rl) _]) pend2
        v2 (List.mem_cons_of_mem _ (List.mem_cons_self ..)) fire2 rfl ho1 he1 hp1
      have htr : cfg'.trace =
          (s.trace ++ [(a0, .wait (.word p0) .eq exp0 (.atomic sc0 ro0))]) ++
          [(a0, .bump ⟨.word p0, .set, nxt0, .atomic sc0 wo0⟩)] := by
        simp [cfg', Machine.trace, Occurrence.event?]
      have hRD1 : RosterDiscipline (launch tma w) (s.trace ++ [(a0, .wait (.word p0) .eq exp0 (.atomic sc0 ro0))]) :=
        nonbarrier_step inv.rosterDisc (by intro b hb; simp [Event.bump?] at hb)
          (by intro c cmp n m hw; cases hw; simp [Counter.IsBarrier])
      have hRD2 : RosterDiscipline (launch tma w) cfg'.trace := by
        rw [htr]
        exact nonbarrier_step hRD1 (by intro b hb; simp [Event.bump?] at hb; subst hb; simp [Counter.IsBarrier])
          (by intro c cmp n m hw; cases hw)
      have hnotProxy : ∀ r, rl ≠ .proxy r := by
        intro r eq; subst eq
        rcases pc with _ | _ | _ | _ | _ | _ | _ | _ | pc <;> simp [roleGroups] at hg
      have hk11Low : ∀ r e u, rl = .k11 r e u → u.val < 2 ∧ pc < 3 := by
        intro r e u heq; subst heq
        unfold roleGroups k11BodyGroups at hg
        by_cases hu : u.val < 2
        · simp only [hu, dif_pos] at hg
          rcases pc with _ | _ | _ | _ | _ | _ | pc <;> simp at hg
          all_goals try exact ⟨hu, by omega⟩
          all_goals simp [k11Arrive, k11Wait] at hg
        · simp only [hu, dif_neg, not_false_eq_true] at hg
          rcases pc with _ | _ | _ | _ | pc <;> simp at hg
          all_goals simp [k11Arrive, k11Wait] at hg
      have hBA : ∀ c a, c.IsBarrier → Trace.arrivals cfg'.trace a c = expectedArr (stageOf cfg') c a := by
        intro c a hc
        rw [htr, stFunEq, trace_arrivals_append, trace_arrivals_append, inv.barrierArr c a hc,
          trace_arrivals_singleton, trace_arrivals_singleton,
          expectedArr_update_nonArrive (fun r eq => absurd eq (hnotProxy r))
            (fun r e u eq => by have ⟨hu, hlt⟩ := hk11Low r e u eq; subst eq; simp only [hu, if_true, hst]; omega)]
        have nb2 : ¬ (a0 = a ∧ some (.word p0) = some c) := by
          rintro ⟨_, h'⟩; cases h'; exact hc
        simp only [Event.bump?, Option.map_none, Option.map_some, if_neg nb2]
        simp
      exact ⟨stBound, stPc, stOther, ho2, he2, hp2, hRD2, hBA⟩

private theorem linear_step {tma : Bool} {w : CellWrites} {s t : Config Nat} {ch : Choice}
    (inv : LinearInv (launch tma w) s) (mv : step (launch tma w) s ch t) :
    LinearInv (launch tma w) t := by
  cases mv with
  | @segment a pc seg mem atPC code owner acc ran =>
    cases hro : roleOf a with
    | none => rw [inv.pcOther a hro] at atPC; cases atPC
    | some rl =>
      have ha : a = agentOf rl := agentOf_of_roleOf hro
      subst ha
      have hpc := inv.pcRole rl
      rw [atPC] at hpc
      have hst : stageOf s rl = 2 * pc := by
        have hlt : pc ≤ (roleGroups rl).length := by
          unfold cursorAt at hpc
          by_cases hm : stageOf s rl % 2 = 0
          · simp only [hm, if_true] at hpc
            by_cases hl : stageOf s rl / 2 ≤ (roleGroups rl).length
            · simp only [hl, if_true, Option.some.injEq, Cursor.ready.injEq] at hpc; omega
            · simp [hl] at hpc
          · simp only [hm, if_false] at hpc
            cases h : (roleGroups rl)[stageOf s rl / 2]? <;> simp [h] at hpc
        exact cursorAt_inj rl (inv.bound rl) (by omega) (hpc.symm.trans (cursorAt_even rl pc hlt).symm)
      have hbound : pc ≤ (roleGroups rl).length := by have := inv.bound rl; omega
      have hnext : (((launch tma w).program (agentOf rl)).next pc s.mem).cursor = cursorAt rl (2 * pc + 1) := by
        simp only [launch, roleOf_agentOf]
        cases hg : (roleGroups rl)[pc]? with
        | none =>
          have hge : (roleGroups rl).length ≤ pc := List.getElem?_eq_none_iff.mp hg
          have heq : pc = (roleGroups rl).length := by omega
          subst heq; simp [Next.cursor, cursorAt_done]
        | some g =>
          rcases g with ⟨h, tail⟩
          simp [Next.cursor, cursorAt_odd_lt rl pc hg]
      let cfg' : Config Nat := Config.mk
        ⟨mem, s.history ++ [.segment (agentOf rl) (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩
        (Function.update s.pc (agentOf rl) (((launch tma w).program (agentOf rl)).next pc s.mem).cursor)
      have hst' : ∀ rl', stageOf cfg' rl' = Function.update (stageOf s) rl (2 * pc + 1) rl' := by
        intro rl'; simp only [cfg', hnext]
        exact stageOf_update (by omega) mem _ s.pending rl'
      have htr : cfg'.trace = s.trace := by simp [cfg', Machine.trace, Occurrence.event?]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, by rw [htr]; exact inv.rosterDisc, ?_⟩
      · intro rl'; rw [hst' rl']; by_cases eq : rl' = rl
        · subst eq; simp; omega
        · simp [eq]; exact inv.bound rl'
      · intro rl'; rw [hst' rl']; by_cases eq : rl' = rl
        · subst eq; simp [hnext]
        · simp only [Function.update_of_ne eq, Function.update_of_ne (fun e => eq (agentOf_injective e))]
          exact inv.pcRole rl'
      · intro b hb
        have ne : b ≠ agentOf rl := fun eq => by rw [eq, roleOf_agentOf] at hb; cases hb
        simp [Function.update_of_ne ne, inv.pcOther b hb]
      · intro o mo b pb
        rcases List.mem_append.mp mo with old | last
        · exact inv.ownerEq o old b pb
        · simp at last; subst o; simp [Occurrence.program?] at pb; exact pb
      · intro o mo b e ev
        rcases List.mem_append.mp mo with old | last
        · rcases inv.histEvent o old b e ev with ⟨rl', pc', h', t', hb, hg', hle, hx⟩ | ⟨r, hb, he, hle⟩
          · refine Or.inl ⟨rl', pc', h', t', hb, hg', ?_, hx⟩
            rw [hst' rl']; by_cases eq : rl' = rl
            · subst eq; simp; omega
            · simp [eq]; exact hle
          · refine Or.inr ⟨r, hb, he, ?_⟩
            rw [hst']; by_cases eq : Role.issuer r = rl
            · rw [eq]; simp; rw [← eq] at hst; omega
            · simp [eq]; exact hle
        · simp at last; subst o; simp [Occurrence.event?] at ev
      · intro o mo
        obtain ⟨r, hb, ht, hle⟩ := inv.pendFrom o mo
        refine ⟨r, hb, ht, ?_⟩
        rw [hst']; by_cases eq : Role.issuer r = rl
        · rw [eq]; simp; rw [← eq] at hst; omega
        · simp [eq]; exact hle
      · intro c b hc
        rw [htr, inv.barrierArr c b hc, funext hst',
          expectedArr_update_nonArrive (fun r eq => by subst eq; omega)
            (fun r e u eq => by subst eq; split_ifs <;> omega)]
  | @fire a h tail k final values atPC owned grp =>
    cases hro : roleOf a with
    | none => rw [inv.pcOther a hro] at atPC; cases atPC
    | some rl =>
      have ha : a = agentOf rl := agentOf_of_roleOf hro
      subst ha
      have hpc := inv.pcRole rl
      rw [atPC] at hpc
      have ⟨pc, hst, hg, hk⟩ : ∃ pc, stageOf s rl = 2 * pc + 1 ∧
          (roleGroups rl)[pc]? = some (h, tail) ∧ k = fun _ => pc + 1 := by
        unfold cursorAt at hpc
        by_cases hm : stageOf s rl % 2 = 0
        · simp only [hm, if_true] at hpc
          by_cases hl : stageOf s rl / 2 ≤ (roleGroups rl).length <;> simp [hl] at hpc
        · simp only [hm, if_false] at hpc
          cases hg' : (roleGroups rl)[stageOf s rl / 2]? with
          | none => simp [hg'] at hpc
          | some g =>
            rcases g with ⟨h', t'⟩
            simp [hg'] at hpc
            obtain ⟨rfl, rfl, rfl⟩ := hpc
            exact ⟨stageOf s rl / 2, by omega, hg', rfl⟩
      subst hk
      exact fireGroup_linear inv hst hg grp
  | @deliver pre post o b old outstanding bound counter ordered disj acc free =>
    obtain ⟨r, ho, htr, hst⟩ := inv.pendFrom o (by rw [outstanding]; simp)
    let cfg' : Config Nat := Config.mk
      ⟨deliverMemory (launch tma w).cells s.toMachine o b old,
        s.history ++ [.delivered o.owner o.transfer o.start], pre ++ post⟩ s.pc
    have hst' : stageOf cfg' = stageOf s := rfl
    have htrEq : cfg'.trace = s.trace ++ [(o.owner, .complete o.transfer)] := by
      simp [cfg', Machine.trace, Occurrence.event?]
    have hbEq : b = ⟨.delivered (WorldBarrier.issuer r), .add, 1, .shmem .release⟩ := by
      rw [htr] at bound
      have : (transfer r).completion = some ⟨.delivered (WorldBarrier.issuer r), .add, 1, .shmem .release⟩ := by
        fin_cases r <;> rfl
      exact Option.some.inj (bound.symm.trans this)
    have hnb : ∀ b', (Event.complete o.transfer).bump? = some b' → ¬ b'.counter.IsBarrier := by
      intro b' hb'
      simp [Event.bump?] at hb'
      rw [bound] at hb'; cases hb'; rw [hbEq]; simp [Counter.IsBarrier]
    refine ⟨inv.bound, inv.pcRole, inv.pcOther, ?_, ?_, ?_, ?_, ?_⟩
    · intro x mx a pa
      rcases List.mem_append.mp mx with old | last
      · exact inv.ownerEq x old a pa
      · simp at last; subst x; simp [Occurrence.program?] at pa
    · intro x mx a e ev
      rcases List.mem_append.mp mx with old | last
      · exact inv.histEvent x old a e ev
      · simp at last; subst x; simp [Occurrence.event?] at ev
        obtain ⟨rfl, rfl⟩ := ev
        exact Or.inr ⟨r, ho, by rw [htr], hst⟩
    · intro x mx
      exact inv.pendFrom x (by rw [outstanding]; simp only [List.mem_append, List.mem_cons] at mx ⊢; tauto)
    · rw [htrEq]
      exact nonbarrier_step inv.rosterDisc hnb (fun _ _ _ _ hw => by cases hw)
    · intro c a hc
      rw [htrEq, hst', trace_arrivals_append, inv.barrierArr c a hc, trace_arrivals_singleton]
      have h0 : ¬ (o.owner = a ∧ (Event.complete o.transfer).bump?.map Bump.counter = some c) := by
        rintro ⟨_, hb'⟩
        cases hb'' : (Event.complete o.transfer).bump? with
        | none => simp [hb''] at hb'
        | some b' => simp [hb''] at hb'; exact hnb b' hb'' (hb' ▸ hc)
      rw [if_neg h0, Nat.add_zero]

theorem linear_reachable {tma : Bool} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) :
    LinearInv (launch tma w) f := by
  have go : ∀ {s u : Config Nat} {ys}, Run (launch tma w) s ys u →
      LinearInv (launch tma w) s → LinearInv (launch tma w) u := by
    intro s u ys r; induction r with
    | nil => exact id
    | cons mv _ ih => exact fun h => ih (linear_step h mv)
  apply go run
  have hst0 : ∀ rl, stageOf ((launch tma w).initial init) rl = 0 := by
    intro rl; simp [stageOf, Launch.initial, launch, roleOf_agentOf]
  refine ⟨fun rl => by rw [hst0]; omega, ?_, ?_, by simp [Launch.initial],
    by simp [Launch.initial], by simp [Launch.initial], ?_, ?_⟩
  · intro rl; rw [hst0]; simp [Launch.initial, launch, roleOf_agentOf, cursorAt]
  · intro a ha; simp [Launch.initial, launch, ha]
  · intro pre x post eq; simp [Launch.initial, Machine.trace] at eq
  · intro c a hc
    simp only [Launch.initial, Machine.trace, List.filterMap_nil, Trace.arrivals, List.countP_nil]
    unfold expectedArr
    cases c with
    | rendezvous i =>
      cases i with | zero => rfl | succ i =>
        cases i with | succ _ => rfl | zero =>
          cases roleOf a with
          | none => rfl
          | some rl => cases rl with
            | proxy r => change 0 = if 12 ≤ stageOf ((launch tma w).initial init) (.proxy r) then 1 else 0; rw [hst0]; rfl
            | _ => rfl
    | phase cta k =>
      cases k with | succ _ => rfl | zero =>
        cases roleOf a with
        | none => rfl
        | some rl => cases rl with
          | k11 r e u =>
            change 0 = if cta = k11Cta r e then
              if (if u.val < 2 then 8 else 4) ≤ stageOf ((launch tma w).initial init) (.k11 r e u) then 1 else 0 else 0
            rw [hst0]; split_ifs <;> first | rfl | omega
          | _ => rfl
    | _ => cases hc

/-- Unconditional `SoundLaunch` for the full single-scheduler T06 launch:
all seven fields including M2 128-thread K11 CTA phase rosters and world-barrier
rendezvous roster discipline from any initial `DistState`. -/
theorem full_sound (tma : Bool) (w : CellWrites) : SoundLaunch (launch tma w) where
  localNext := fun a pc σ τ _ _ => by
    simp only [launch]; cases roleOf a <;> rfl
  footprints := fun a pc => by
    simp only [launch]; cases hro : roleOf a with
    | none => exact idleSeg_sound a
    | some rl => exact roleSeg_sound tma rl pc
  pidLength := fun a c hs hc => by
    simp only [launch] at hs
    cases hro : roleOf a with
    | none => simp [hro] at hs
    | some rl =>
      have ha := agentOf_of_roleOf hro
      subst ha
      cases rl with
      | main r => simp [agentOf, mainHost, Agent.cta?] at hc; subst hc; rfl
      | k11 r e t => simp [agentOf, k11Lane, k11Cta, Agent.cta?] at hc; subst hc; rfl
      | reduce r => simp [agentOf, reduceStream, Agent.cta?] at hc; subst hc; rfl
      | issuer r => simp [agentOf, WorldBarrier.issuer, Agent.cta?] at hc; subst hc; rfl
      | proxy r => simp [agentOf, WorldBarrier.proxy, Agent.cta?] at hc; subst hc; rfl
  groups := fun a pc σ h t k hn => by
    simp only [launch] at hn
    cases hro : roleOf a with
    | none => simp [hro] at hn
    | some rl =>
      simp only [hro] at hn
      cases hg : (roleGroups rl)[pc]? with
      | none => simp [hg] at hn
      | some g =>
        rcases g with ⟨h', t'⟩
        simp only [hg, Next.emitGroup.injEq] at hn
        obtain ⟨rfl, rfl, rfl⟩ := hn
        have ⟨hcas, hown⟩ := roleGroups_cas rl hg
        have ha := agentOf_of_roleOf hro
        refine ⟨hcas, fun x hx => ?_⟩
        rw [hown x hx, ← ha]
        exact VeriTile.Tests.FetchAddObservation.own a
  nestedPath := fun _ _ _ run x hx y hy a px py => by
    have lin := linear_reachable run
    rw [lin.ownerEq x hx a px, lin.ownerEq y hy a py]
    exact Or.inl (VeriTile.Tests.FetchAddObservation.own a)
  uniqueThreadPath := fun _ _ _ run x hx y hy c g t ox oy a b px py => by
    have lin := linear_reachable run
    exact (lin.ownerEq x hx a px).symm.trans (ox.trans (oy.symm.trans (lin.ownerEq y hy b py)))
  rosters := fun _ _ _ run => (linear_reachable run).rosterDisc

#axiomsClean full_sound
#print_trust_assumptions full_sound

end VeriTile.Bench.T06.FullHost

#stmtSurfaceSubset VeriTile.Bench.T06.FullHost.k11_matches_source ⊆
  [VeriTile.Bench.T06.FullHost.k11BodyGroups, VeriTile.Bench.T06.FullHost.k11Cta,
   VeriTile.Bench.T06.FullHost.retargetGroup, VeriTile.Bench.T06.LocalReduction.localRank,
   VeriTile.Bench.T06.LocalReduction.node, VeriTile.Bench.T06.NativeBank.issuedGroups,
   VeriTile.Bench.T06.NativeSite.Placement.mk, VeriTile.Tests.E2ReadsFromDetermined.Group]
