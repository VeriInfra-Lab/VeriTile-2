import VeriTile.Dist.Eval.Mutants.GlobalOperand
import VeriTile.Dist.Eval.Mutants.Queue
import VeriTile.Dist.Eval.Mutants.ReleaseControl
import VeriTile.Dist.Eval.Mutants.SystemControl
import VeriTile.Dist.MbarrierRing
import VeriTile.TileLang.Scale.Mem
import tests.lean.dist.ScopeCheckTutorial01
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! E.2 (#265). The eight operators of E.1 are classified as signed under #264.
Separate output and scope failures from source restrictions and admission failures. -/
namespace VeriTile.Tests.DistEvalMutants
open VeriTile.Dist VeriTile.Dist.Explore VeriTile.Dist.Eval VeriTile.Dist.Eval.Queue

theorem remove_wait_refuted : ¬ ImplementsAll (launch (a07 Bool.true)) init
    (fun f => readOut f = some 42) := removed_wait.refutes

/-- Follow-up #1625 (unsigned): dropping the consumer's full wait on fixed T01
admits an output violation under both `.eq` and `.ge` wait comparators. -/
theorem t01_remove_wait_refuted (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    ¬ ImplementsAll (launch (t01 cmp Bool.false (dropWait := Bool.true))) init
      (fun f => readOut f = some 10) :=
  (t01_removed_wait cmp hc).refutes

theorem early_read_refuted (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    ¬ ImplementsAll (launch (t01 cmp Bool.true)) init (fun f => readOut f = some 10) :=
  (early_read cmp hc).refutes

theorem original_outputs (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) (cs : Schedule) :
    (¬ Violates (launch (a07 Bool.false)) init cs (fun f => readOut f = some 42)) ∧
    (¬ Violates (launch (t01 cmp Bool.false)) init cs (fun f => readOut f = some 10)) :=
  ⟨no_bad_output _ _ a07_control cs, no_bad_output _ _ (t01_control cmp hc) cs⟩

-- Search independently of the explicit actor lists used by the proofs.
-- A stale zero is distinguishable from both the sentinel 99 and the sent value.
#guard (explore (X (a07 Bool.true)) init [("out", out)] 12).finals.contains [("out", some 0)]
#guard [Cmp.eq, .ge].all fun cmp =>
  (explore (X (t01 cmp Bool.true)) init [("out", out)] 34).finals.contains [("out", some 0)]

open ScopeCheckTutorial01

/-- Observe all three handoffs on the explorer's concrete two-round execution.
Also count the consumer helper fences to distinguish omission from the control. -/
def checkPairs (emptyOK : Bool) (helpers : Nat) (t : Trace) : Bool :=
  results t == some (expected Bool.true emptyOK) &&
  (extract slot [] t).map (scopeConsistent .global) == some emptyOK &&
  (t.filter (fun e => e.1 == c && e.2 == .fence .plain)).length == helpers

def witnessed (cmp : Cmp) (scope : Scope) (dropHelper : Bool) (test : Trace → Bool) : Prop :=
  let l := launch (reuse cmp scope dropHelper)
  ∃ f, Run l (l.initial init) ((rounds dropHelper).map Choice.agent) f ∧
    Complete f ∧ test f.trace = Bool.true

set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

/-- Only the empty handoff to the producer fails S5. The acquire reads 2.
The other two waits still pair with the producer's system releases. -/
theorem narrow_scope (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    witnessed cmp .gpu Bool.false (checkPairs Bool.false 2) := by
  apply checkedTrace
  rcases hc with rfl | rfl <;> decide +kernel

def scopeSpec (f : Config PC) : Prop :=
  (extract slot [] f.trace).map (scopeConsistent .global) = some Bool.true

theorem narrow_violation (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    Violates (launch (reuse cmp .gpu Bool.false)) init
      ((rounds Bool.false).map Choice.agent) scopeSpec := by
  obtain ⟨f, run, fin, pairs⟩ := narrow_scope cmp hc
  simp only [checkPairs, Bool.and_eq_true, beq_iff_eq] at pairs
  refine ⟨f,run,fin,?_⟩
  unfold scopeSpec
  rw [pairs.1.2]
  simp

theorem narrow_refuted (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    ¬ ImplementsAll (launch (reuse cmp .gpu Bool.false)) init scopeSpec :=
  (narrow_violation cmp hc).refutes

open private enabled from tests.lean.dist.ScopeCheckTutorial01

private theorem word_release {pre rest : Trace} {a : Addr} {x : Agent × Event}
    (ok : SystemControl.ValidTrace (pre ++ rest))
    (found : pre.reverse.find? (fun y => y.2.bump?.any (fun b => b.counter == .word a)) = some x) :
    x.2.releaseOf? = some (.word a,.atomic .sys .release) := by
  have mem : x ∈ pre := List.mem_reverse.mp (List.mem_of_find?_eq_some found)
  obtain ⟨s,t,eq⟩ := List.append_of_mem mem
  have valid := ok s x (t ++ rest) (by simp [eq])
  have fired := List.find?_some found
  cases ev : x.2 <;> rw [ev] at valid fired <;>
    simp [Event.bump?,SystemControl.Valid] at valid fired
  rename_i b
  rw [Event.releaseOf?,fired,valid _ fired]

private theorem scope_extract {pre rest : Trace} (ok : SystemControl.ValidTrace (pre ++ rest)) :
    ∃ xs, extract slot pre rest = some xs ∧ scopeConsistent .global xs = Bool.true := by
  induction rest generalizing pre with
  | nil => exact ⟨[],rfl,rfl⟩
  | cons x rest ih =>
    obtain ⟨a,e⟩ := x
    have valid := ok pre (a,e) rest rfl
    obtain ⟨xs,ext,good⟩ := ih (pre:=pre ++ [(a,e)]) (by simpa using ok)
    cases e with
    | wait k cmp n mode =>
      obtain ⟨en,md⟩ := valid
      have chk : enabled cmp (Counter.value (fun _ => 0) pre k) n = Bool.true :=
        decide_eq_true en
      cases k with
      | word addr =>
        specialize md addr rfl
        subst mode
        cases found : pre.reverse.find? (fun y => y.2.bump?.any (fun b => b.counter == .word addr)) with
        | none => exact ⟨xs,by simp [extract,chk,found,ext],good⟩
        | some writer =>
          have rel := word_release ok found
          refine ⟨⟨slot,writer,(a,.wait (.word addr) cmp n (.atomic .sys .acquire))⟩ :: xs,?_,?_⟩
          · simp [extract,chk,found,ext]
          · simp [scopeConsistent,rel,Event.acquireOf?,Mode.Pairs,Scope.covers,
              MemOrder.releases,MemOrder.acquires] at good ⊢
            exact good
      | _ => exact ⟨xs,by simp [extract,chk,ext],good⟩
    | _ => exact ⟨xs,by simp [extract,ext],good⟩

/-- Neither the original two-round system-scope fixture nor its W2 helper
deletion has a completed S5 counterexample, for any scheduler. -/
theorem system_scope_control (cmp : Cmp) (dropHelper : Bool) (cs : Schedule) :
    ¬ Violates (launch (reuse cmp .sys dropHelper)) init cs scopeSpec := by
  rintro ⟨f,run,_,bad⟩
  obtain ⟨xs,eq,good⟩ := scope_extract (pre:=[]) (rest:=f.trace) (SystemControl.valid_run run)
  exact bad (by simp [scopeSpec,eq,good])

theorem original_pairs (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    witnessed cmp .sys Bool.false (checkPairs Bool.true 2) := by
  apply checkedTrace
  rcases hc with rfl | rfl <;> decide +kernel

/-- W2 grants no ordering to this helper. Removing just its consumer site
leaves all three scope checks passing in this replay. -/
theorem omit_fence_limit (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    witnessed cmp .sys Bool.true (checkPairs Bool.true 0) := by
  apply checkedTrace
  rcases hc with rfl | rfl <;> decide +kernel

theorem omit_fence_output (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) (cs : Schedule) :
    ¬ Violates (launch (t01 cmp Bool.false Bool.true)) init cs (fun f => readOut f = some 10) :=
  no_bad_output _ _ (no_helper_control cmp hc) cs

/-! ## Omit NVSHMEM fence (#1626, unsigned follow-up)
In the fixed T01 tutorial, `libshmem_device.fence()` lowers to `.fence (.shmem .release)`
at producer line 133 and consumer line 166. Under D1/D7, an NVSHMEM fence creates no
synchronization edge (`releaseOf? = none`, `acquireOf? = none`) and only constrains
pending blocking puts before shmem-mode signals (`PendingFence`); T01 issues plain
`tl.store`/`tl.load` accesses (no `.initiate` transfers, so `pending = []`) and
`dl.notify(..., comm_scope="intra_node")` (modeled under A2 as `.atomic .sys .release`).
Omitting `libshmem_device.fence()` at line 133 (or line 166, or both) is therefore a
surviving mutant, equivalent under the E.2 model. -/

/-- Under D1/D7, `.fence (.shmem .release)` has neither a `releaseOf?` nor an
`acquireOf?` (it forms no `SyncEdge`), and `PendingFence` is false whenever no
blocking transfer is pending (`s.pending = []`). -/
theorem omit_shmem_fence_no_sync_edge :
    Event.releaseOf? (.fence (.shmem .release)) = none ∧
    Event.acquireOf? (.fence (.shmem .release)) = none ∧
    ∀ (s : Machine) (x : Emission), s.pending = [] → ¬ PendingFence s x := by
  refine ⟨rfl, rfl, fun s x hp hpf => ?_⟩
  rcases hpf with ⟨old, hmem, -⟩ | ⟨-, old, hmem, -⟩ <;> simp [hp] at hmem

/-- Observe all three two-round handoffs together with the counts of consumer
W2 helper fences and producer/consumer NVSHMEM fences. -/
def checkPairsShmem (emptyOK : Bool) (helpers prodShmem consShmem : Nat) (t : Trace) : Bool :=
  checkPairs emptyOK helpers t &&
  (t.filter (fun e => e.1 == p && e.2 == .fence (.shmem .release))).length == prodShmem &&
  (t.filter (fun e => e.1 == c && e.2 == .fence (.shmem .release))).length == consShmem

def witnessedShmem (cmp : Cmp) (scope : Scope)
    (dropHelper dropProdShmem dropConsShmem : Bool) (test : Trace → Bool) : Prop :=
  let l := launch (reuse cmp scope dropHelper dropProdShmem dropConsShmem)
  ∃ f, Run l (l.initial init) ((rounds dropHelper dropProdShmem dropConsShmem).map Choice.agent) f ∧
    Complete f ∧ test f.trace = Bool.true

/-- Baseline two-round replay emits two producer and two consumer NVSHMEM fences
alongside both consumer W2 helpers, and all three S5 handoffs pass. -/
theorem original_shmem_pairs (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    witnessedShmem cmp .sys Bool.false Bool.false Bool.false (checkPairsShmem Bool.true 2 2 2) := by
  apply checkedTrace
  rcases hc with rfl | rfl <;> decide +kernel

/-- Follow-up #1626 (`omit-shmem-fence`, producer line 133): omitting the producer's
`libshmem_device.fence()` drops the producer's `.fence (.shmem .release)` count from
2 to 0 while retaining the consumer's 2 NVSHMEM fences and 2 W2 helpers; all three
S5 handoffs still pass in this replay. -/
theorem omit_shmem_fence_limit (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    witnessedShmem cmp .sys Bool.false Bool.true Bool.false (checkPairsShmem Bool.true 2 0 2) := by
  apply checkedTrace
  rcases hc with rfl | rfl <;> decide +kernel

/-- Consumer-site contrast (T01 line 166): omitting the consumer's
`libshmem_device.fence()` drops the consumer's `.fence (.shmem .release)` count from
2 to 0 while leaving all three S5 handoffs passing. -/
theorem omit_cons_shmem_fence_limit (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    witnessedShmem cmp .sys Bool.false Bool.false Bool.true (checkPairsShmem Bool.true 2 2 0) := by
  apply checkedTrace
  rcases hc with rfl | rfl <;> decide +kernel

/-- Neither the baseline two-round fixture nor omitting `libshmem_device.fence()` on
the producer (line 133), the consumer (line 166), or both has a completed S5
counterexample, for any scheduler. -/
theorem omit_shmem_fence_scope_control (cmp : Cmp) (dropProdShmem dropConsShmem : Bool)
    (cs : Schedule) :
    ¬ Violates (launch (reuse cmp .sys Bool.false dropProdShmem dropConsShmem)) init cs scopeSpec := by
  rintro ⟨f,run,_,bad⟩
  obtain ⟨xs,eq,good⟩ := scope_extract (pre:=[]) (rest:=f.trace) (SystemControl.valid_run run)
  exact bad (by simp [scopeSpec,eq,good])

/-- For any scheduler on the one-round fixture, omitting `libshmem_device.fence()` on
the producer (line 133), the consumer (line 166), or both cannot violate the expected
output `10`. -/
theorem omit_shmem_fence_output (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge)
    (dropProdShmem dropConsShmem : Bool) (cs : Schedule) :
    ¬ Violates (launch (t01 cmp Bool.false
      (dropProdShmem := dropProdShmem) (dropConsShmem := dropConsShmem)))
      init cs (fun f => readOut f = some 10) :=
  no_bad_output _ _ (no_shmem_control cmp hc dropProdShmem dropConsShmem) cs

open VeriTile.TileLang.Scale.Mem VeriTile.Dist.Primitive

/-- The default weak load emits the very same action with nc=True, even
though the peer-writer condition of E-TS5 is a separate source restriction. -/
theorem load_projection (nc : Bool) :
    lower .tileScale71e7145 (.ld nc) "gpu" "weak"
      { issuer := c, cells := [slot], src := [], dst := [], word := slot } =
      some (.lanes [[.access .load slot .plain]]) := by cases nc <;> rfl

def peerWriteLoad (t : Trace) : Bool :=
  t == [(p, .access .store slot .plain), (p, .access .store flag (.atomic .sys .release)),
        (c, .wait (.word flag) .ge 1 (.atomic .sys .acquire)), (c, .access .load slot .plain),
        (c, .access .store out .plain)]

/-- The noncoherent source proposal keeps the acquire. The peer store and
the load occur on one completed run. Both lowerings have the a07_control output. -/
theorem peer_writer :
    ∃ f, Run (launch (a07 Bool.false)) ((launch (a07 Bool.false)).initial init)
      ((List.replicate 5 p ++ List.replicate 7 c).map Choice.agent) f ∧
      Complete f ∧ peerWriteLoad f.trace = Bool.true := by
  apply checkedTrace
  decide +kernel

/-- E-TS5 on this fixture, with the load site selected by the source flag.
The clause excludes a peer writer anywhere in the same kernel. -/
def validLoad (nc : Bool) (t : Trace) : Prop :=
  nc = Bool.true → (p, Event.access .store slot .plain) ∉ t

theorem noncoherent_load :
    Violates (launch (a07 Bool.false)) init
      ((List.replicate 5 p ++ List.replicate 7 c).map Choice.agent)
      (fun f => validLoad Bool.true f.trace) := by
  obtain ⟨f, run, fin, trace⟩ := peer_writer
  refine ⟨f, run, fin, fun ok => ok rfl ?_⟩
  simp only [peerWriteLoad, beq_iff_eq] at trace
  rw [trace]
  simp

theorem coherent_load (t : Trace) : validLoad Bool.false t := by simp [validLoad]

open MbarrierRing

/-- At exactly two stages, the mutated consumer parity is definitionally
unchanged. Reuse the protocol theorem for both readings, every iteration
count and every reachable state. -/
theorem stage_modulus (n : Nat) (r : Reading) {s : State 2}
    (h : (upstream 2 (by decide) n r).Reachable s) :
    (upstream 2 (by decide) n r).NoPrematureRead s ∧
    (upstream 2 (by decide) n r).NoPrematureOverwrite s :=
  barrierPipe_safe 2 (by decide) n r h

/-! ## Weaken release (#1592)
Weakening the sender's tail publication in LIT-a07 from `sem="release"` to
`sem="relaxed"` changes the TileScale lowering from `.atomic .sys .release`
to `.atomic .sys .relaxed`. Even though the receiver's wait remains enabled,
the weakened store loses its release-acquire `SyncEdge` (S5 rejects the pair
for every reach) and leaves the sender's plain payload store and receiver's
plain payload load unordered by `HB`, producing a concrete `DataRace` on a
completed run and refuting `DRF`, `Safe` and `ImplementsAll` for every spec. -/

/-- Weakening `sem="release"` to `sem="relaxed"` on `T.st(..., scope="sys")` lowers
to a system-scope relaxed atomic store instead of a system-scope release store. -/
theorem weaken_release_lowering :
    lower .tileScale71e7145 .st "sys" "release"
      { issuer := p, cells := [flag], src := [], dst := [], word := flag } =
      some (.lanes [[.access .store flag (.atomic .sys .release)]]) ∧
    lower .tileScale71e7145 .st "sys" "relaxed"
      { issuer := p, cells := [flag], src := [], dst := [], word := flag } =
      some (.lanes [[.access .store flag (.atomic .sys .relaxed)]]) :=
  ⟨rfl, rfl⟩

/-- LIT-a07 parameterized by the memory order of the sender's tail store.
`a07With .release` is definitionally `a07 Bool.false`; `a07With .relaxed` is
the single-site `weaken-release` mutant. -/
def a07With (ord : MemOrder) : Pair :=
  ⟨[store 42, fun _ => ⟨p, .access .store flag (.atomic .sys ord), .store (.of .nat 1)⟩],
    [wait c .ge 1, load, save]⟩

def a07Reliance (ord : MemOrder) : ScopeReliance :=
  ⟨slot, (p, .access .store flag (.atomic .sys ord)),
    (c, .wait (.word flag) .ge 1 (.atomic .sys .acquire))⟩

/-- S5 rejects the weakened tail handoff for every reach because a relaxed store
cannot start a release-acquire `SyncEdge`, whereas the baseline release store passes. -/
theorem weaken_release_scope (reach : ShmemReach) :
    scopeConsistent reach [a07Reliance .relaxed] = Bool.false ∧
    scopeConsistent reach [a07Reliance .release] = Bool.true := by
  cases reach <;> decide

def a07Actors : List Agent := List.replicate 5 p ++ List.replicate 7 c

private def occSummary (o : Occurrence) : Option Agent × Option (Agent × Event) :=
  (o.program?, o.event?)

def a07Summary (ord : MemOrder) : List (Option Agent × Option (Agent × Event)) :=
  [(some p, none),
   (some p, some (p, .access .store slot .plain)),
   (some p, none),
   (some p, some (p, .access .store flag (.atomic .sys ord))),
   (some p, none),
   (some c, none),
   (some c, some (c, .wait (.word flag) .ge 1 (.atomic .sys .acquire))),
   (some c, none),
   (some c, some (c, .access .load slot .plain)),
   (some c, none),
   (some c, some (c, .access .store out .plain)),
   (some c, none)]

private theorem a07_replay_run (ord : MemOrder) (ho : ord = .relaxed ∨ ord = .release) :
    ∃ f, Run (launch (a07With ord)) ((launch (a07With ord)).initial init)
      (a07Actors.map Choice.agent) f ∧ Complete f ∧
      f.history.map occSummary = a07Summary ord ∧ readOut f = some 42 := by
  have ok : (replay (X (a07With ord)) a07Actors ((launch (a07With ord)).initial init)).any
      (fun f => f.history.map occSummary == a07Summary ord && readOut f == some 42) = Bool.true := by
    rcases ho with rfl | rfl <;> decide +kernel
  cases hr : replay (X (a07With ord)) a07Actors ((launch (a07With ord)).initial init) with
  | none => simp [hr] at ok
  | some f =>
    have run := replay_sound (X (a07With ord)) ((X (a07With ord)).within_initial init) hr
    simp [hr] at ok
    exact ⟨f, run.1, run.2, ok.1, ok.2⟩

private theorem occSummary_at {h : History} {ord : MemOrder}
    (hsum : h.map occSummary = a07Summary ord) {k : Nat} {x : Occurrence}
    (hx : h[k]? = some x) :
    occSummary x = (a07Summary ord)[k]?.getD (none, none) := by
  have hm : (h.map occSummary)[k]? = some (occSummary x) := by simp [hx]
  rw [hsum] at hm
  simp [hm]

private theorem a07_len {h : History} {ord : MemOrder}
    (hsum : h.map occSummary = a07Summary ord) : h.length = 12 := by
  have := congrArg List.length hsum
  simpa [a07Summary] using this

private theorem occ_issued_of_summary {x : Occurrence} {a b : Agent} {ev : Event}
    (hp : x.program? = some a) (he : x.event? = some (b, ev)) :
    ∃ e, x = .issued a e ∧ e.actor = b ∧ e.event = ev := by
  cases x with
  | segment => simp [Occurrence.event?] at he
  | issued prog e =>
    simp [Occurrence.program?] at hp
    simp [Occurrence.event?] at he
    exact ⟨e, by rw [hp], he.1, he.2⟩
  | delivered => simp [Occurrence.program?] at hp

private theorem relaxed_low {h : History} (hsum : h.map occSummary = a07Summary .relaxed)
    {k : Nat} {x : Occurrence} (hk : k ≤ 4) (hx : h[k]? = some x) :
    x.program? = some p ∧
    (x.event? = none ∨ x.event? = some (p, .access .store slot .plain) ∨
     x.event? = some (p, .access .store flag (.atomic .sys .relaxed))) := by
  have hs := occSummary_at hsum hx
  simp only [occSummary] at hs
  interval_cases k <;> simp [a07Summary] at hs <;> exact ⟨hs.1, by simp [hs.2]⟩

private theorem relaxed_high {h : History} (hsum : h.map occSummary = a07Summary .relaxed)
    {j : Nat} {y : Occurrence} (hj : 5 ≤ j) (hy : h[j]? = some y) :
    y.program? = some c := by
  have hlen : j < 12 := a07_len hsum ▸ (List.getElem?_eq_some_iff.mp hy).1
  have hs := occSummary_at hsum hy
  simp only [occSummary] at hs
  interval_cases j <;> simp [a07Summary] at hs <;> exact hs.1

private theorem relaxed_no_cross {h : History} (hsum : h.map occSummary = a07Summary .relaxed)
    {k j : Nat} (hk : k ≤ 4) (hj : 5 ≤ j) :
    ¬ DirectHB (launch (a07With .relaxed)) h slot k j := by
  rintro ⟨x, y, hx, hy, -, po | round | delivery | sync | count | m6 | quiet⟩
  · obtain ⟨a, ha, hb⟩ := po
    have hp := (relaxed_low hsum hk hx).1
    have hc := relaxed_high hsum hj hy
    rw [hp] at ha; rw [hc] at hb
    cases ha; simp [p, c, pc0, pc1] at hb
  · obtain ⟨_, _, _, _, _, _, _, -, _, _, _, _, _, _, _, src, -⟩ := round
    rw [hx] at src
    rcases (relaxed_low hsum hk hx).2 with he | he | he <;> simp [he] at src
  · obtain ⟨_, _, _, rfl⟩ := delivery
    have hc := relaxed_high hsum hj hy
    simp [Occurrence.program?] at hc
  · obtain ⟨a, b, _, _, ha, -, rel, -, se⟩ := sync
    rcases (relaxed_low hsum hk hx).2 with h0 | h1 | h2
    · rw [h0] at ha; cases ha
    · rw [h1] at ha; cases ha
      exact not_syncEdge_of_plain (Or.inl rfl) se
    · rw [h2] at ha; cases ha
      obtain ⟨_, m, m', hrel, -, hp⟩ := se
      simp [Event.releaseOf?] at hrel
      cases hrel.2.2
      cases m' <;> simp [Mode.Pairs, MemOrder.releases] at hp
  · obtain ⟨_, _, _, _, _, _, _, _, _, -, src, bump, -⟩ := count
    rw [hx] at src
    rcases (relaxed_low hsum hk hx).2 with he | he | he <;>
      simp [he] at src
    · obtain ⟨rfl, rfl⟩ := src; simp [Event.bump?] at bump
    · obtain ⟨rfl, rfl⟩ := src; simp [Event.bump?] at bump
  · obtain ⟨_, _, _, _, _, _, del, -⟩ := m6
    rw [hx] at del; cases del
    have hp := (relaxed_low hsum hk hx).1
    simp [Occurrence.program?] at hp
  · obtain ⟨_, _, _, _, _, _, _, _, del, -⟩ := quiet
    rw [hx] at del; cases del
    have hp := (relaxed_low hsum hk hx).1
    simp [Occurrence.program?] at hp

private theorem relaxed_hb_stays {h : History} (hsum : h.map occSummary = a07Summary .relaxed)
    {j : Nat} (hb : HB (launch (a07With .relaxed)) h slot 1 j) : j ≤ 4 := by
  induction hb with
  | single e => exact Nat.le_of_not_lt fun hj => relaxed_no_cross hsum (by decide) hj e
  | tail _ e ih => exact Nat.le_of_not_lt fun hj => relaxed_no_cross hsum ih hj e

/-- Weakening the sender's tail store from `.release` to `.relaxed` produces a
concrete `DataRace` on `slot` in a completed run of `a07With .relaxed`, refuting
`DRF`, `Safe` and `ImplementsAll` for every postcondition. -/
theorem weaken_release_refuted :
    let l := launch (a07With .relaxed)
    (∃ f, Run l (l.initial init) (a07Actors.map Choice.agent) f ∧ Complete f ∧
      DataRace l f.history) ∧
    ¬ DRF l init ∧ ¬ Safe l init ∧ ∀ spec, ¬ ImplementsAll l init spec := by
  intro l
  obtain ⟨f, run, fin, hsum, -⟩ := a07_replay_run .relaxed (Or.inl rfl)
  have hlen := a07_len hsum
  have hx1 : ∃ x, f.history[1]? = some x :=
    ⟨f.history[1]'(by omega), List.getElem?_eq_getElem (by omega)⟩
  have hy8 : ∃ y, f.history[8]? = some y :=
    ⟨f.history[8]'(by omega), List.getElem?_eq_getElem (by omega)⟩
  obtain ⟨x, hx⟩ := hx1
  obtain ⟨y, hy⟩ := hy8
  have sx := occSummary_at hsum hx
  have sy := occSummary_at hsum hy
  simp [occSummary, a07Summary] at sx sy
  obtain ⟨ex, rfl, -, hex⟩ := occ_issued_of_summary sx.1 sx.2
  obtain ⟨ey, rfl, -, hey⟩ := occ_issued_of_summary sy.1 sy.2
  have race : DataRace l f.history :=
    ⟨1, 8, _, _, slot, .store, .load, .plain, .plain, by decide, hx, hy,
      by simp [Occurrence.access, hex, Event.accesses],
      by simp [Occurrence.access, hey, Event.accesses],
      Or.inl rfl, by simp [Mode.AtomicFor],
      fun hb => by have := relaxed_hb_stays hsum hb; omega⟩
  have notDRF : ¬ DRF l init := fun h => h _ _ run race
  have notSafe : ¬ Safe l init := fun h => notDRF h.2.1
  exact ⟨⟨f, run, fin, race⟩, notDRF, notSafe, fun _ h => notSafe h.1⟩

private theorem fireGroup_segments_empty {q : Pair} {a : Agent} {s final : Machine} {es vs}
    (fg : FireGroup (launch q) a s es final vs)
    (hs : ∀ o ∈ s.history, ∀ b r w, o = .segment b r w → r = ∅ ∧ w = ∅) :
    ∀ o ∈ final.history, ∀ b r w, o = .segment b r w → r = ∅ ∧ w = ∅ := by
  induction fg with
  | nil => exact hs
  | cons _ _ _ _ _ ih =>
    apply ih
    intro o ho b r w heq
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact hs o ho b r w heq
    · cases heq

private theorem run_segments_empty {q : Pair} {s f : Config PC} {cs : Schedule}
    (run : Run (launch q) s cs f)
    (hs : ∀ o ∈ s.history, ∀ b r w, o = .segment b r w → r = ∅ ∧ w = ∅) :
    ∀ o ∈ f.history, ∀ b r w, o = .segment b r w → r = ∅ ∧ w = ∅ := by
  induction run with
  | nil => exact hs
  | cons mv _ ih =>
    apply ih
    cases mv with
    | segment _ code _ _ _ =>
      subst code
      intro o ho b r w heq
      simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hs o ho b r w heq
      · cases heq; exact ⟨rfl, rfl⟩
    | fire _ _ events => exact fireGroup_segments_empty events hs
    | deliver =>
      intro o ho b r w heq
      simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hs o ho b r w heq
      · cases heq

/-- Baseline contrast: keeping `sem="release"` (`a07With .release = a07 Bool.false`)
on the same schedule establishes `HB` from the sender's payload store to the
receiver's payload load, has no `DataRace` on that run, and writes `42` to `out`. -/
theorem a07_release_control :
    let l := launch (a07 Bool.false)
    ∃ f, Run l (l.initial init) (a07Actors.map Choice.agent) f ∧ Complete f ∧
      (∃ i j, (f.history[i]? >>= Occurrence.event?) = some (p, .access .store slot .plain) ∧
        (f.history[j]? >>= Occurrence.event?) = some (c, .access .load slot .plain) ∧
        HB l f.history slot i j) ∧
      ¬ DataRace l f.history ∧ readOut f = some 42 := by
  intro l
  obtain ⟨f, run, fin, hsum, hout⟩ := a07_replay_run .release (Or.inr rfl)
  have hlen := a07_len hsum
  have hseg : ∀ o ∈ f.history, ∀ b r w, o = .segment b r w → r = ∅ ∧ w = ∅ :=
    run_segments_empty run (by simp [Launch.initial])
  have hget : ∀ (k : Nat) (hk : k < 12),
      ∃ x, f.history[k]? = some x ∧ occSummary x = (a07Summary .release)[k]?.getD (none, none) := by
    intro k hk
    refine ⟨f.history[k]'(by omega), List.getElem?_eq_getElem (by omega), ?_⟩
    exact occSummary_at hsum (List.getElem?_eq_getElem (by omega))
  obtain ⟨x1, hx1, sx1⟩ := hget 1 (by decide)
  obtain ⟨x3, hx3, sx3⟩ := hget 3 (by decide)
  obtain ⟨x6, hx6, sx6⟩ := hget 6 (by decide)
  obtain ⟨x8, hx8, sx8⟩ := hget 8 (by decide)
  simp [occSummary, a07Summary] at sx1 sx3 sx6 sx8
  have hb13 : HB l f.history slot 1 3 :=
    .single ⟨x1, x3, hx1, hx3, by decide, Or.inl ⟨p, sx1.1, sx3.1⟩⟩
  have hb68 : HB l f.history slot 6 8 :=
    .single ⟨x6, x8, hx6, hx8, by decide, Or.inl ⟨c, sx6.1, sx8.1⟩⟩
  have hb36 : HB l f.history slot 3 6 := by
    apply SyncEdge.hb_of_readsFrom (l := l) (h := f.history) (p := slot)
      (rel := (p, .access .store flag (.atomic .sys .release)))
      (acq := (c, .wait (.word flag) .ge 1 (.atomic .sys .acquire)))
      (c := .word flag) (m := .atomic .sys .release)
    · exact scopeConsistent_sound .global [a07Reliance .release]
        (weaken_release_scope .global).2 _ (List.mem_singleton_self _)
    · simp [hx3, sx3.2]
    · simp [hx6, sx6.2]
    · rfl
    · refine ⟨by decide, fun k x h3k hk6 hxk => ?_, by simp [Counter.IsBarrier]⟩
      have sk := occSummary_at hsum hxk
      simp only [occSummary] at sk
      have hmem : x ∈ f.history := List.mem_of_getElem? hxk
      have hnone : x.event? = none := by
        interval_cases k <;> simp [a07Summary] at sk <;> exact sk.2
      cases x with
      | segment b r w =>
        obtain ⟨hr, hw⟩ := hseg _ hmem b r w rfl
        subst hr; subst hw
        intro kind mode hacc hw'
        cases kind <;> cases mode <;> simp [Occurrence.access] at hacc
      | issued => simp [Occurrence.event?] at hnone
      | delivered => simp [Occurrence.event?] at hnone
  have hb18 : HB l f.history slot 1 8 := (hb13.trans hb36).trans hb68
  have noRace : ¬ DataRace l f.history := by
    rintro ⟨i, j, x, y, addr, k, k', m, m', hij, hxi, hyj, haccx, haccy, -, hna, hnhb⟩
    have hi12 : i < 12 := hlen ▸ (List.getElem?_eq_some_iff.mp hxi).1
    have hj12 : j < 12 := hlen ▸ (List.getElem?_eq_some_iff.mp hyj).1
    have segNoAcc : ∀ {o : Occurrence} {q : Addr} {kd : AccessKind} {md : Mode},
        o ∈ f.history → o.event? = none → ¬ o.access q kd md := by
      intro o q kd md hmem hnone hacc
      cases o with
      | segment b r w =>
        obtain ⟨hr, hw⟩ := hseg _ hmem b r w rfl
        subst hr; subst hw
        cases kd <;> cases md <;> simp [Occurrence.access] at hacc
      | issued => simp [Occurrence.event?] at hnone
      | delivered => simp [Occurrence.event?] at hnone
    have accInfo : ∀ {idx : Nat} {o : Occurrence} {q : Addr} {kd : AccessKind} {md : Mode},
        f.history[idx]? = some o → o.access q kd md →
        (idx = 1 ∧ o.owner = p ∧ q = slot ∧ kd = .store ∧ md = .plain) ∨
        (idx = 3 ∧ o.owner = p ∧ q = flag ∧ kd = .store ∧ md = .atomic .sys .release) ∨
        (idx = 6 ∧ o.owner = c ∧ q = flag ∧ kd = .load ∧ md = .atomic .sys .acquire) ∨
        (idx = 8 ∧ o.owner = c ∧ q = slot ∧ kd = .load ∧ md = .plain) ∨
        (idx = 10 ∧ o.owner = c ∧ q = out ∧ kd = .store ∧ md = .plain) := by
      intro idx o q kd md hidx hacc
      have hlt : idx < 12 := hlen ▸ (List.getElem?_eq_some_iff.mp hidx).1
      have hmem : o ∈ f.history := List.mem_of_getElem? hidx
      have hs := occSummary_at hsum hidx
      simp only [occSummary] at hs
      interval_cases idx <;> simp [a07Summary] at hs
      · exact False.elim (segNoAcc hmem hs.2 hacc)
      · obtain ⟨e, rfl, ha, hev⟩ := occ_issued_of_summary hs.1 hs.2
        simp [Occurrence.access, hev, Event.accesses] at hacc
        exact Or.inl ⟨rfl, ha, hacc.2.1, hacc.1, hacc.2.2⟩
      · exact False.elim (segNoAcc hmem hs.2 hacc)
      · obtain ⟨e, rfl, ha, hev⟩ := occ_issued_of_summary hs.1 hs.2
        simp [Occurrence.access, hev, Event.accesses] at hacc
        exact Or.inr (Or.inl ⟨rfl, ha, hacc.2.1, hacc.1, hacc.2.2⟩)
      · exact False.elim (segNoAcc hmem hs.2 hacc)
      · exact False.elim (segNoAcc hmem hs.2 hacc)
      · obtain ⟨e, rfl, ha, hev⟩ := occ_issued_of_summary hs.1 hs.2
        simp [Occurrence.access, hev, Event.accesses] at hacc
        exact Or.inr (Or.inr (Or.inl ⟨rfl, ha, hacc.2.1, hacc.1, hacc.2.2⟩))
      · exact False.elim (segNoAcc hmem hs.2 hacc)
      · obtain ⟨e, rfl, ha, hev⟩ := occ_issued_of_summary hs.1 hs.2
        simp [Occurrence.access, hev, Event.accesses] at hacc
        exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, ha, hacc.2.1, hacc.1, hacc.2.2⟩)))
      · exact False.elim (segNoAcc hmem hs.2 hacc)
      · obtain ⟨e, rfl, ha, hev⟩ := occ_issued_of_summary hs.1 hs.2
        simp [Occurrence.access, hev, Event.accesses] at hacc
        exact Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, ha, hacc.2.1, hacc.1, hacc.2.2⟩)))
      · exact False.elim (segNoAcc hmem hs.2 hacc)
    rcases accInfo hxi haccx with
      ⟨rfl, hox, rfl, -, rfl⟩ | ⟨rfl, hox, rfl, -, rfl⟩ | ⟨rfl, hox, rfl, -, rfl⟩ |
      ⟨rfl, hox, rfl, -, rfl⟩ | ⟨rfl, hox, rfl, -, rfl⟩ <;>
    rcases accInfo hyj haccy with
      ⟨rfl, hoy, hq, -, rfl⟩ | ⟨rfl, hoy, hq, -, rfl⟩ | ⟨rfl, hoy, hq, -, rfl⟩ |
      ⟨rfl, hoy, hq, -, rfl⟩ | ⟨rfl, hoy, hq, -, rfl⟩ <;>
    try omega
    · simp [slot, flag] at hq
    · simp [slot, flag] at hq
    · exact hnhb hb18
    · simp [slot, out] at hq
    · exact hna (by simp [Mode.AtomicFor, Scope.covers])
    · simp [flag, slot] at hq
    · simp [flag, out] at hq
    · simp [flag, slot] at hq
    · simp [flag, out] at hq
    · simp [slot, out] at hq
  exact ⟨f, run, fin, ⟨1, 8, by simp [hx1, sx1.2], by simp [hx8, sx8.2], hb18⟩, noRace, hout⟩

/-- The five signed real-defect classifications have matching controls.
The three postconditions range over completed schedules. For weakened
release and the rejected GEMM operand the controls instead rule out
the corresponding race and fault on every prefix. -/
theorem unmutated_controls (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge)
    (cs : Schedule) (σ : DistState) :
    (¬ Violates (launch (a07 Bool.false)) init cs (fun f => readOut f = some 42)) ∧
    (¬ Violates (launch (t01 cmp Bool.false)) init cs (fun f => readOut f = some 10)) ∧
    (¬ Violates (launch (reuse cmp .sys Bool.false)) init cs scopeSpec) ∧
    DRF (launch (a07 Bool.false)) init ∧
    (∀ f, Run (GlobalOperand.launch GlobalOperand.bTile)
      ((GlobalOperand.launch GlobalOperand.bTile).initial σ) cs f →
      ¬ Fault (GlobalOperand.launch GlobalOperand.bTile) f) := by
  obtain ⟨a,b⟩ := original_outputs cmp hc cs
  exact ⟨a,b,system_scope_control cmp Bool.false cs,a07_release_drf,
    fun _ run => GlobalOperand.baseline_no_fault σ run⟩

#axiomsClean unmutated_controls
#print_trust_assumptions unmutated_controls
#axiomsClean remove_wait_refuted
#axiomsClean t01_remove_wait_refuted
#axiomsClean early_read_refuted
#axiomsClean original_outputs
#axiomsClean narrow_scope
#axiomsClean narrow_violation
#axiomsClean system_scope_control
#axiomsClean GlobalOperand.baseline_no_fault
#axiomsClean GlobalOperand.baseline_drf
#axiomsClean narrow_refuted
#axiomsClean original_pairs
#axiomsClean omit_fence_limit
#axiomsClean omit_fence_output
#axiomsClean omit_shmem_fence_no_sync_edge
#axiomsClean original_shmem_pairs
#axiomsClean omit_shmem_fence_limit
#axiomsClean omit_cons_shmem_fence_limit
#axiomsClean omit_shmem_fence_scope_control
#axiomsClean omit_shmem_fence_output
#axiomsClean noncoherent_load
#axiomsClean coherent_load
#axiomsClean GlobalOperand.baseline
#axiomsClean GlobalOperand.rejected
#axiomsClean GlobalOperand.refutes
#axiomsClean GlobalOperand.completed
#axiomsClean load_projection
#axiomsClean peer_writer
#axiomsClean stage_modulus
#axiomsClean weaken_release_lowering
#axiomsClean weaken_release_scope
#axiomsClean weaken_release_refuted
#axiomsClean a07_release_control
#print_trust_assumptions remove_wait_refuted
#print_trust_assumptions t01_remove_wait_refuted
#print_trust_assumptions early_read_refuted
#print_trust_assumptions noncoherent_load
#print_trust_assumptions GlobalOperand.rejected
#print_trust_assumptions GlobalOperand.refutes
#print_trust_assumptions GlobalOperand.completed
#print_trust_assumptions GlobalOperand.baseline
#print_trust_assumptions omit_fence_limit
#print_trust_assumptions omit_shmem_fence_no_sync_edge
#print_trust_assumptions original_shmem_pairs
#print_trust_assumptions omit_shmem_fence_limit
#print_trust_assumptions omit_cons_shmem_fence_limit
#print_trust_assumptions omit_shmem_fence_scope_control
#print_trust_assumptions omit_shmem_fence_output
#print_trust_assumptions narrow_scope
#print_trust_assumptions narrow_violation
#print_trust_assumptions system_scope_control
#print_trust_assumptions GlobalOperand.baseline_no_fault
#print_trust_assumptions GlobalOperand.baseline_drf
#print_trust_assumptions original_outputs
#print_trust_assumptions stage_modulus
#print_trust_assumptions weaken_release_lowering
#print_trust_assumptions weaken_release_scope
#print_trust_assumptions weaken_release_refuted
#print_trust_assumptions a07_release_control
end VeriTile.Tests.DistEvalMutants
