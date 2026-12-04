import tests.lean.dist.TritonDistRegions
import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import tests.lean.dist.FetchAddObservation

/-! T06:223,344 and pinned common_ops.py:172–196,235–243,250–262. The
intra-node context allocates and zeros one int32 word per local PE. On a
machine without native peer atomics the host selects K15 and starts with
target 1. K15 calls K16 twice; the second base advances by the team size.
We instantiate the existing two-region source quotation, which inlines K16.
The separate typed pointer checker validates the addresses before any memory
access. Its results also distinguish an explicitly enlarged allocation. -/
namespace VeriTile.Bench.T06.Fallback
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.PointerCasts (Access)
open VeriTile.Tests.E2ReadsFromDetermined (Group)
open private k15Body cuts launchArgs from tests.lean.dist.TritonDistRegions

/-- Project the actual K15/K16 quoted body for a participant on the second
two-PE node (global PEs 2 and 3). The example supplies a 128-thread CTA. -/
noncomputable def sourceLane (localPE lane : Fin 2) : Option (List Group) := do
  let rank := 2 + localPE.val
  let body := k15Body "flag" localPE.val rank 2 1
  let roster ← body.threadArgs (launchArgs (.cta ⟨rank,[0]⟩) 4) 128
  let args ← roster[lane.val]?
  cuts args body.start default 8

private abbrev pe (r : Fin 2) := 2 + r.val
private def actor (r t : Fin 2) := Agent.thread ⟨pe r,[0]⟩ 0 t.val
private def flag (r : Fin 2) (i : Nat) : Addr := ⟨.global (pe r),"flag",i⟩
private def release (r t : Fin 2) (base : Nat) : Emission :=
  ⟨actor r t, .access .store (flag t (base+r.val)) (.atomic .sys .release), .store (.of .nat 1)⟩
private def acquire (r t : Fin 2) (base : Nat) : Emission :=
  ⟨actor r t, .wait (.word (flag r (base+t.val))) .eq 1 (.atomic .sys .acquire), .noValue⟩
private def once (r t : Fin 2) (base phase : Nat) : List Group :=
  let c := Counter.phase ⟨pe r,[0]⟩ 0
  [(release r t base,[]), (acquire r t base,[]),
   (⟨actor r t,.bump ⟨c,.add,1,.atomic .cta .release⟩,.noValue⟩,[]),
   (⟨actor r t,.wait c .ge (128*phase) (.atomic .cta .acquire),.noValue⟩,[])]

set_option maxRecDepth 32000 in
set_option maxHeartbeats 3000000 in
/-- Both cross-PE participants emit the source stores, acquire waits, and both
CTA joins, with second-round targets 2 words above the first round. -/
theorem reciprocal_source :
    sourceLane 0 1 = some (once 0 1 0 1 ++ once 0 1 2 2) ∧
    sourceLane 1 0 = some (once 1 0 0 1 ++ once 1 0 2 2) := by
  exact ⟨by rfl',by rfl'⟩

/-- The host extent in words is the team's size. First-round indices fit it.
The two second-round indices fit exactly the helper's two-bank specification. -/
theorem bank_bounds {n : Nat} (r t : Fin n) :
    r.val < n ∧ t.val < n ∧ n ≤ n+r.val ∧ n ≤ n+t.val ∧
      n+r.val < 2*n ∧ n+t.val < 2*n := by
  have := r.isLt
  have := t.isLt
  omega

/-- Validate a concrete release-store or acquire-load address from the
projected cursor against an int32 symmetric allocation of the supplied extent.
This checks address geometry; S4 interprets the synchronization event itself. -/
def checkedWord (words : Nat) (e : Emission) : Except String (List Access) := do
  let (a, store) ← match e.event with
    | .access .store a _ => pure (a,Bool.true)
    | .wait (.word a) _ _ _ => pure (a,Bool.false)
    | _ => throw "expected a K16 flag access"
  unless a.region = "flag" do throw "expected K16 symmetric flags"
  let alloc : Frontend.TritonExt.PointerCasts.Allocation := ⟨a.space,"flag",0,4*words,.i32,Bool.true⟩
  let ptr := Frontend.TritonExt.PointerCasts.AddressExpr.add (.var "flags") (.literal a.offset)
  Frontend.TritonExt.PointerCasts.project { pointers := [⟨"flags",alloc,.i32⟩] }
    [if store then .store ptr (.literal 1) else .load "flagValue" ptr]

def checkedAccessAt (words : Nat) (gs : List Group) (k : Nat) :=
  (gs[k]?).map (fun g => checkedWord words g.1)

theorem host_extent_client :
    ∃ gs, sourceLane 1 0 = some gs ∧
      checkedAccessAt 2 gs 0 = some (.ok [.write .i32 ⟨⟨.global 2,"flag",1⟩,1⟩]) ∧
      checkedAccessAt 2 gs 1 = some (.ok [.read .i32 ⟨⟨.global 3,"flag",0⟩,1⟩]) ∧
      checkedAccessAt 2 gs 4 = some (.error "pointer view: pointer outside allocation") ∧
      checkedAccessAt 2 gs 5 = some (.error "pointer view: access outside allocation") ∧
      checkedAccessAt 4 gs 4 = some (.ok [.write .i32 ⟨⟨.global 2,"flag",3⟩,1⟩]) ∧
      checkedAccessAt 4 gs 5 = some (.ok [.read .i32 ⟨⟨.global 3,"flag",2⟩,1⟩]) := by
  refine ⟨_,reciprocal_source.2,?_⟩
  exact ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩

open VeriTile.Tests.E2ReadsFromDetermined
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private abbrev sender := actor 0 1
private abbrev receiver := actor 1 0
private abbrev word := flag 1 0
private abbrev send := release 0 1 0
private abbrev recv := acquire 1 0 0
private def raw : DistState :=
  { (DistState.single default) with numRanks := 4, cell := fun _ => .of .int 0 }
private def zeroed := raw.putCell word (.of .nat 0)

theorem admitted_zero_word : Frontend.SignalRegion.Reading.int32.install "flag" raw word = .ok zeroed := by rfl

/-- One first-round writer and its matching acquire on PE3. The groups are
taken from the public projection of both physical source lanes. They form a
residual execution of these two operations. -/
private noncomputable def firstWord (a : Agent) : Option (List Group) := do
  if a = sender then return [← (← sourceLane 0 1)[0]?]
  if a = receiver then return [← (← sourceLane 1 0)[1]?]
  none

noncomputable def firstExchange := lineLaunch firstWord putCellWrites

/-- The first legal bank actually communicates. From zero, PE2 publishes to
PE3; the matching acquire fires with PE3 flag[0] equal to one. The schedule
exercises this pair of source operations; the two CTA joins belong to the
complete projection in reciprocal_source. -/
theorem first_release_acquire_fires :
    (zeroed.cell word).readAs .nat = some 0 ∧
    ∃ f, Run firstExchange (firstExchange.initial zeroed)
      [.agent sender,.agent sender,.agent receiver,.agent receiver] f ∧
      (f.mem.cell word).readAs .nat = some 1 ∧
      Frontend.SignalRegion.Reading.int32.toStorage "flag" (f.mem.cell word) = .ok (.of .int 1) ∧
      f.history = groupLog sender (send,[]) ++ groupLog receiver (recv,[]) := by
  have hs : firstWord sender = some [(send,[])] := by
    simp [firstWord,reciprocal_source.1,once]
  have others : receiver ≠ sender := by decide
  have hr : firstWord receiver = some [(recv,[])] := by
    simp [firstWord,others,reciprocal_source.2,once]
  let s := firstExchange.initial zeroed
  have start : s.pc sender = some (.ready 0) := by simp [s,firstExchange,Launch.initial,lineLaunch,hs]
  obtain ⟨mid,published,m⟩ := turn1E (s := s) (w := putCellWrites) (n := 0) (x := send)
    start hs (by rfl) (by simp [release,actor,Agent.within])
    (by intro k p md h; simp [release,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
    rfl (by simp [s,firstExchange,Launch.initial,Quiet]) fire_store
  have before : mid.pc receiver = some (.ready 0) := by
    rw [m.pc,Function.update_of_ne others]; simp [s,firstExchange,Launch.initial,lineLaunch,hr]
  have one : (mid.mem.cell word).readAs .nat = some 1 := by
    rw [m.mem]
    change ((putCellWrites.put s.mem word (.of .nat 1)).cell word).readAs .nat = some 1
    rw [putCellWrites.read_same]
    rfl
  have quietMid : Quiet mid.history := by
    rw [m.history]; simp [s,firstExchange,Launch.initial,Quiet,segOf,Occurrence.event?,release]
  obtain ⟨f,observed,after⟩ := turn1E (s := mid) (w := putCellWrites) (n := 0) (x := recv)
    before hr (by rfl) (by simp [acquire,actor,Agent.within])
    (by intro k p md h; simp [acquire,Event.accesses] at h; rcases h with ⟨_,rfl,_⟩; exact ⟨3,rfl⟩)
    (by rw [m.pending]; rfl) quietMid (fire_waitWord one (by rfl))
  have mem := after.mem.trans m.mem
  change f.mem = putCellWrites.put s.mem word (.of .nat 1) at mem
  refine ⟨rfl,f,appendRuns' published observed,after.mem ▸ one,?_,?_⟩
  · rw [mem,putCellWrites.read_same]; rfl
  · rw [after.history,m.history]; rfl

/-- With the released word still zero, the same acquire emitted by PE3
cannot fire at the first round's admitted address. -/
theorem early_acquire_blocked :
    ∀ final vs, ¬ FireGroup firstExchange receiver ⟨zeroed,[segOf receiver],[]⟩ [recv] final vs := by
  intro final vs attempted
  cases attempted with
  | cons _ _ _ fire _ =>
    cases fire with
    | wait _ _ _ _ _ old read enabled =>
      change some 0 = some old at read
      cases read
      exact (by decide : (0 : Nat) ≠ 1) enabled

#axiomsClean admitted_zero_word
#axiomsClean early_acquire_blocked
#axiomsClean first_release_acquire_fires
#axiomsClean reciprocal_source
#axiomsClean bank_bounds
#axiomsClean host_extent_client
end VeriTile.Bench.T06.Fallback
