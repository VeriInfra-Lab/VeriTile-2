import bench.dist.tutorials.T06.Proofs.NativeRounds
import bench.dist.tutorials.T05.Proofs.RankedBarrier
import bench.dist.tutorials.T06.Proofs.NativeSite

namespace VeriTile.Bench.T06.NativeBank
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist NativeSite
open VeriTile.Tests.E2ReadsFromDetermined (Group)
open private body cuts args from bench.dist.tutorials.T06.K11Offset
open private lowerExtra visitWork visitNode visitNodes visitSite lowerSite scalarResult writeCode
  Prefix.run stepPrefixCode stepPrefixStmt noAtomicStmt from VeriTile.Dist.Frontend.TritonDist.Segments

variable [place : Placement]

def actor (r : Fin 2) (t : Fin 128) := Agent.thread (cta r) 0 t
def sourceGroups (r : Fin 2) (t : Fin 128) : List Group :=
  if h : t.val < 2 then [send r ⟨t,h⟩,recv r ⟨t,h⟩] ++ phase128 r t
  else phase128 r t

noncomputable def issuedGroups (r : Fin 2) (t : Fin 128) :=
  physical r t (if t.val < 2 then 4 else 2)

set_option maxRecDepth 64000 in
set_option maxHeartbeats 900000 in
private theorem inactive (r : Fin 2) (t : Fin 128) (skip : ¬ t.val < 2) :
    physical r t 2 = some (phase128 r t) := by
  have rValid : (cta r).rank < 4 := by change 2 * place.node.val + r.val < 4; have bound := place.node.isLt; omega
  have condition :
      (Tile.cop ComparableDType.nat.lt Broadcast.nil (Tile.scalar t.val) (Tile.scalar 2)).data PUnit.unit =
        Bool.false := decide_eq_false skip
  have whole : (body r (rank r) "flag").wholeSimt = Bool.true := by rfl'
  simp only [physical,cuts,Cursor.prepare,Body.start,whole,physicalArgs,argsAt,args,Agent.cta?,Agent.rankOf,rValid,
    Bool.not_true,Bool.true_and,Bool.and_true,Bool.false_or,Option.isSome_some,Fin.is_lt,decide_true,
    guard,Bool.not_false,if_true,Option.pure_def,Cursor.enter]
  simp only [body,cutNodes,cutNode,noAtomicStmts,noAtomicStmt,Bool.true_and,
    if_true,List.cons_append,List.nil_append]
  simp (config := {maxSteps := 900000}) (disch := decide) only [condition,visitWork,
    visitNodes,visitNode,visitSite,Prefix.run,lowerSite,scalarResult,writeCode,
    BlockState.setReg_same,BlockState.setReg_ne_name,Bool.false_eq_true,if_false,and_true,
    guard,if_true,noAtomicStmts,noAtomicStmt,stepPrefixCode,stepPrefixStmt,Bind.bind,
    Option.bind,Option.map,Bool.true_and,Option.pure_def,evalOp]
  simp only [lowerExtra,LanguageExtra.Call.lower,LanguageExtra.Barrier.events,zero_add,
    Nat.zero_lt_one,Fin.is_lt,and_true,guard,if_true,Option.pure_def,Bind.bind,
    Option.bind,List.map_cons,List.map_nil,List.nil_append,List.cons_append]
  rfl'

set_option maxRecDepth 64000 in
set_option maxHeartbeats 2000000 in
/-- On both PEs, every thread in the physical four-warp roster completes
its real cursor. The four active lanes each emit both CAS groups. All 256
participants, including the inactive lanes, issue the CTA arrival and GE128. -/
theorem checked_lanes (r : Fin 2) (t : Fin 128) : issuedGroups r t = some (sourceGroups r t) := by
  by_cases h : t.val < 2
  · have : t.val = 0 ∨ t.val = 1 := by omega
    rcases place with ⟨node⟩
    rcases this with z|z
    · have e : t = 0 := Fin.ext z
      subst t; fin_cases node <;> fin_cases r <;> rfl'
    · have e : t = 1 := Fin.ext z
      subst t; fin_cases node <;> fin_cases r <;> rfl'
  · simpa [issuedGroups,sourceGroups,h] using inactive r t h

private def returning (r : Fin 2) (t : Fin 128) : Emission :=
  ⟨actor r t,.wait (.phase (cta r) 0) .ge 128 (.atomic .cta .acquire),.noValue⟩

private def arrival (r : Fin 2) (t : Fin 128) : Emission :=
  ⟨actor r t,.bump ⟨.phase (cta r) 0,.add,1,.atomic .cta .release⟩,.noValue⟩

/-- The control suffix is independent of the four peer CAS paths. Both
public cursor invocations start phase 0 and emit a wait for exactly 128. -/
theorem control_suffix (r : Fin 2) (t : Fin 128) :
    (issuedGroups r t).map (·.reverse.take 2) =
      some [(returning r t,[]),(arrival r t,[])] := by
  rw [checked_lanes]
  unfold sourceGroups
  split <;> rfl

private def firstControl : History :=
  (List.finRange 128).map (fun t => .issued (actor 1 t) (arrival 1 t)) ++
  (List.finRange 128).map (fun t => .issued (actor 1 t) (returning 1 t))

private def firstInNext : History := [.issued (actor 1 0) (arrival 1 0)]

set_option maxRecDepth 128000 in
set_option maxHeartbeats 1200000 in
/-- If separate CUDA launches are flattened into a single S4 phase ID, a
second GE128 already fires when only one participant has arrived in the
new call. Starting with a fresh trace keeps that exact wait disabled.
This is a Fire/count counterexample to reusing the abstract CTA counter;
the CUDA source and a complete cross-launch schedule are separate. -/
theorem reusing_phase_fires_early (w : CellWrites) (mem : DistState) :
    let l := VeriTile.Tests.E2ReadsFromDetermined.lineLaunch (fun _ => none) w
    let carried : Machine := ⟨mem,firstControl ++ firstInNext,[]⟩
    let fresh : Machine := ⟨mem,firstInNext,[]⟩
    carried.count? l.initialCount (.phase (cta 1) 0) = some 129 ∧
    fresh.count? l.initialCount (.phase (cta 1) 0) = some 1 ∧
    Fire l carried (returning 1 0) mem [] none ∧
    ¬ ∃ m p v, Fire l fresh (returning 1 0) m p v := by
  intro l carried fresh
  have enough : carried.count? l.initialCount (.phase (cta 1) 0) = some 129 := by rcases place with ⟨node⟩; fin_cases node <;> rfl'
  have freshCount : fresh.count? l.initialCount (.phase (cta 1) 0) = some 1 := by rcases place with ⟨node⟩; fin_cases node <;> rfl
  refine ⟨enough,freshCount,?_,?_⟩
  · exact .wait (actor 1 0) (.phase (cta 1) 0) .ge 128 (.atomic .cta .acquire) 129 enough (by decide : 128 ≤ 129)
  · rintro ⟨m,p,v,fire⟩
    cases fire with
    | wait _ _ _ _ _ v seen holds =>
      rw [freshCount] at seen
      cases seen
      exact (by decide : ¬ 128 ≤ 1) holds

#axiomsClean checked_lanes
#axiomsClean control_suffix
#axiomsClean reusing_phase_fires_early
end VeriTile.Bench.T06.NativeBank
