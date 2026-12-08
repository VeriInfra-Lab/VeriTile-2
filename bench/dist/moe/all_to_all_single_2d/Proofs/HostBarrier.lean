import VeriTile.Dist.HostBarrier
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.all_to_all_single_2d.Proofs.Layout

/-! Signed §5.9 `HostBarrier` lowering for the repaired host wrapper
`all_to_all_single_2d_fixed.py` (`D1:177-204`, `#182`).

In `all_to_all_single_2d_fixed.py`, every rank `r < W` submits all actions on its
single default CUDA stream `⟨r, 0⟩` with zero cross-stream joins:
- `D1:177`: `ctx.send_buf[:...].data.copy_(input_tensor)`
- `D1:180`: `all_to_all_single_2d_kernel` (under `num_sm = 1`, `rankAgent r` issues `W` NBI puts)
- `D1:184`: mid-call `nvshmem_barrier_all_on_stream()` (with `is_intra_node = False` at `D1:183`)
- `D1:188`: `cp_from_recv_buf(..., IS_INTRA_NODE=False)` (0 NVSHMEM puts)
- `D1:204`: trailing `nvshmem_barrier_all_on_stream()`

Because there are zero cross-stream joins (`Call.joins = []`), `Call.Admitted` and
`Call.TeamAdmitted` hold vacuously on the join list (`#print_trust_assumptions` prints B3(b)
`same_rank_stream_join_order` on `TeamAdmitted`, vacuous with zero joins, because
`Call.Admitted`'s `joins` field quantifies over it, while `midCall_plan` prints
`Trust assumptions: none`).

Only `Call.Admitted` and `Call.TeamAdmitted` (host-history conditions) are proved, not
`Call.RunAdmitted`: both calls use the same proxy `.cta ⟨r, [1]⟩` in one host history, and
`RunAdmitted` allows one arrive per barrier agent in a history. These facts are not used by
the correctness theorems: `SingleCall.launch` and `TwoCallReuse.launch` represent the host
barrier by the M6 device-barrier lowering on `rankAgent r` (follow-up #1331).

Scope note (`PrimitiveSources.md`, list `bh`): the owner decided on 2026-12-04 (list `bh`,
option (ii)) that §5.9 makes no claim for direct load/store connectivity
(`NVSHMEMI_JOB_GPU_LDST` / `NVSHMEMI_JOB_GPU_LDST_ATOMICS`). The repaired wrapper forces
`is_intra_node = False` on single-node NVLink runs as well, so on those runs this gives no
source-level claim. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier
open VeriTile.Dist VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder (HostStep)
open VeriTile.Dist.Frontend.TritonDist.Shmem (Barrier TeamRound)
open VeriTile.Bench.MoeAllToAllSingle2D.Layout

/-- Proxy CTA `[1]` on rank `r` for the §5.9 host-barrier lowering (distinct from the
send CTA `rankAgent r = .cta ⟨r, [0]⟩`). -/
def proxy (r : Nat) : Agent := .cta ⟨r, [1]⟩

/-- Host action submitted on rank `r` at source site `site` in call `epoch`. -/
def action (r : Nat) (site : String) (epoch : Nat := 1) : Action :=
  ⟨.cta ⟨r, [0]⟩, site, epoch⟩

private def submit (r s : Nat) (site : String) (epoch : Nat := 1) : HostStep :=
  ⟨[(⟨r, s⟩, action r site epoch)], none⟩

/-- Single-stream host history of one call to `all_to_all_single_2d_fixed.py` (`D1:177-204`)
on rank `r`, with optional `sendStream` (default `0`; setting `sendStream = 1` models the
unjoined-stream negative control). -/
def callHistory (r : Nat) (sendStream : Nat := 0) : List HostStep :=
  [submit r 0 "D1:177",
   submit r sendStream "D1:180",
   submit r 0 "D1:184",
   submit r 0 "D1:188",
   submit r 0 "D1:204"]

/-- `Issued` map for `num_sm = 1`: `all_to_all_single_2d_kernel` (`D1:180`) on rank `r`
issues `W` unsignalled `putmem_nbi_block` transfers from CTA `.cta ⟨r, [0]⟩`. -/
def d1Issued (W : Nat) : Issued := fun a =>
  if a.site = "D1:180" then [(.cta ⟨a.issuer.rankOf, [0]⟩, W)] else []

/-- Mid-call `nvshmem_barrier_all_on_stream()` (`D1:184`) at host step index `2`. -/
def midCall (r : Nat) (sendStream : Nat := 0) : Call :=
  ⟨r, ⟨r, 0⟩, "D1:184", callHistory r sendStream, 2, proxy r⟩

/-- Trailing `nvshmem_barrier_all_on_stream()` (`D1:204`) at host step index `4`. -/
def trailCall (r : Nat) (sendStream : Nat := 0) : Call :=
  ⟨r, ⟨r, 0⟩, "D1:204", callHistory r sendStream, 4, proxy r⟩

def midTeam (W : Nat) (sendStream : Nat := 0) : List Call :=
  (List.range W).map (fun r => midCall r sendStream)

def trailTeam (W : Nat) (sendStream : Nat := 0) : List Call :=
  (List.range W).map (fun r => trailCall r sendStream)

def midRound : TeamRound := ⟨0, 1⟩
def trailRound : TeamRound := ⟨0, 2⟩

/-- Coverage and empty join list of `midCall` on the default single stream (`sendStream = 0`). -/
theorem midCall_covered_and_no_joins (r : Nat) :
    (midCall r 0).covered = [action r "D1:177", action r "D1:180"] ∧
    (midCall r 0).joins = [] := by
  constructor
  · simp [midCall, Call.covered, callHistory, coveredAt, StreamJoinOrder.submissions,
      submit, action, List.dedup]
  · simp [midCall, Call.joins, callHistory, joinsAt, submit]

/-- Negative control: moving `D1:180` (`all_to_all_single_2d_kernel`) onto an unjoined
stream `1` drops it from `midCall.covered` and strips all delivery waits from `Call.plan`. -/
theorem unjoined_send_dropped (W r : Nat) :
    action r "D1:180" ∉ (midCall r 1).covered ∧
    (midTeam W 1).flatMap (·.waits (d1Issued W)) = [] := by
  have hcov : ∀ k, (midCall k 1).covered = [action k "D1:177"] := fun k => by
    simp [midCall, Call.covered, callHistory, coveredAt, StreamJoinOrder.submissions,
      submit, action]
  constructor
  · rw [hcov r]; simp [action]
  · simp only [midTeam, List.flatMap_map, List.flatMap_eq_nil_iff]
    intro k _
    simp [Call.waits, Call.issuers, hcov k, d1Issued, action]

/-- Exact §5.9 `Call.Admitted` for `midCall r 0` with zero stream-join assumptions. -/
theorem midCall_admitted (W r : Nat) : (midCall r 0).Admitted (d1Issued W) where
  streamRank := rfl
  proxyCta := ⟨[1], rfl⟩
  submitted := ⟨action r "D1:184", by simp [midCall, callHistory, submit]⟩
  joins := by
    intro u hu
    rw [(midCall_covered_and_no_joins r).2] at hu
    cases hu
  localIssuers := by
    intro x hx e he
    rw [(midCall_covered_and_no_joins r).1] at hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl
    · simp [d1Issued, action] at he
    · simp only [d1Issued, action, ↓reduceIte, List.mem_singleton] at he
      subst he; rfl
  proxyFresh := by
    intro x hx e he
    rw [(midCall_covered_and_no_joins r).1] at hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl
    · simp [d1Issued, action] at he
    · simp only [d1Issued, action, ↓reduceIte, List.mem_singleton] at he
      subst he; intro h
      simp [midCall, proxy] at h

/-- Exact §5.9 `Call.TeamAdmitted` for the mid-call barrier across all `W` ranks (`r < W`)
with `joins = []`. -/
theorem midTeam_admitted (W r : Nat) (hr : r < W) :
    (midCall r 0).TeamAdmitted (midTeam W 0) (d1Issued W) where
  member := List.mem_map.mpr ⟨r, List.mem_range.mpr hr, rfl⟩
  distinct := by
    have hmap : (midTeam W 0).map (·.rank) = List.range W := by
      simp [midTeam, midCall, Function.comp_def]
    rw [hmap]
    exact List.nodup_range
  admitted := by
    intro k hk
    rcases List.mem_map.mp hk with ⟨r', _, rfl⟩
    exact midCall_admitted W r'

/-- Exact §5.9 `Call.plan` for `midCall r 0` when `0 < W`: waits for `W` deliveries from
every rank's send CTA `.cta ⟨k, [0]⟩` (`k < W`), followed by the M2 rendezvous
`[.bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩, .wait (.rendezvous 1) .ge W (.shmem .acquire)]`. -/
theorem midCall_plan (W r : Nat) (hW : 0 < W) :
    (midCall r 0).plan (midTeam W 0) (d1Issued W) midRound =
      (List.range W).map (fun k =>
        Event.wait (.delivered (.cta ⟨k, [0]⟩)) .ge W (.shmem .acquire)) ++
      [.bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩,
       .wait (.rendezvous 1) .ge W (.shmem .acquire)] := by
  unfold Call.plan
  congr 1
  · simp only [midTeam, List.flatMap_map]
    have hstep : ∀ k : Nat, (midCall k 0).waits (d1Issued W) =
        [.wait (.delivered (.cta ⟨k, [0]⟩)) .ge W (.shmem .acquire)] := fun k => by
      have hcov := (midCall_covered_and_no_joins k).1
      have hiss : (midCall k 0).issuers (d1Issued W) = [.cta ⟨k, [0]⟩] := by
        simp [Call.issuers, hcov, d1Issued, action, Agent.rankOf]
      have hcnt : (midCall k 0).count (d1Issued W) (.cta ⟨k, [0]⟩) = W := by
        simp [Call.count, hcov, d1Issued, action, Agent.rankOf]
      simp [Call.waits, hiss, hcnt, hW]
    simp only [hstep]
    induction (List.range W) with
    | nil => rfl
    | cons a t ih => simp [ih]
  · simp [Barrier.events, Barrier.counter, midRound, midTeam]

/-- Coverage, empty joins, and `TeamAdmitted` for the trailing barrier (`D1:204`)
across all `W` ranks (`r < W`). -/
theorem trailCall_covered_and_no_joins (r : Nat) :
    (trailCall r 0).covered =
      [action r "D1:177", action r "D1:180", action r "D1:184", action r "D1:188"] ∧
    (trailCall r 0).joins = [] := by
  constructor
  · simp [trailCall, Call.covered, callHistory, coveredAt, StreamJoinOrder.submissions,
      submit, action, List.dedup, List.pwFilter]
  · simp [trailCall, Call.joins, callHistory, joinsAt, submit]

theorem trailCall_admitted (W r : Nat) : (trailCall r 0).Admitted (d1Issued W) where
  streamRank := rfl
  proxyCta := ⟨[1], rfl⟩
  submitted := ⟨action r "D1:204", by simp [trailCall, callHistory, submit]⟩
  joins := by
    intro u hu
    rw [(trailCall_covered_and_no_joins r).2] at hu
    cases hu
  localIssuers := by
    intro x hx e he
    rw [(trailCall_covered_and_no_joins r).1] at hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl <;> simp [d1Issued, action] at he
    subst he; rfl
  proxyFresh := by
    intro x hx e he
    rw [(trailCall_covered_and_no_joins r).1] at hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl <;> simp [d1Issued, action] at he
    subst he; intro h; simp [trailCall, proxy] at h

theorem trailTeam_admitted (W r : Nat) (hr : r < W) :
    (trailCall r 0).TeamAdmitted (trailTeam W 0) (d1Issued W) where
  member := List.mem_map.mpr ⟨r, List.mem_range.mpr hr, rfl⟩
  distinct := by
    have hmap : (trailTeam W 0).map (·.rank) = List.range W := by
      simp [trailTeam, trailCall, Function.comp_def]
    rw [hmap]
    exact List.nodup_range
  admitted := by
    intro k hk
    rcases List.mem_map.mp hk with ⟨r', _, rfl⟩
    exact trailCall_admitted W r'

/-- Precondition (c) under `.ownRank`: every §5.9 edge into rank `r`'s barrier proxy pairs
only at rank `r`'s own global cells. -/
theorem midCall_pairs_only_own_rank (W r : Nat) {p : Addr} {a : Agent} {m m' : MemOrder}
    (hp : Mode.Pairs .ownRank p a (midCall r 0).proxy (.shmem m) (.shmem m')) :
    p.space = .global r :=
  (midCall_admitted W r).pairs_only_own_rank hp

/-- Host-barrier rendezvous counter (`.rendezvous 1`) is disjoint from every device
barrier with key `∉ [0]` and from every even grid/block rendezvous counter. -/
theorem host_counter_disjoint (deviceKeys : List Nat) (hfresh : 0 ∉ deviceKeys) :
    (∀ b : Barrier, b.round.key ∈ deviceKeys → counter midRound ≠ b.counter) ∧
      ∀ k, counter midRound ≠ .rendezvous (2 * k) :=
  counter_disjoint (round := midRound) hfresh

#axiomsClean midCall_covered_and_no_joins
#axiomsClean unjoined_send_dropped
#axiomsClean midTeam_admitted
#axiomsClean midCall_plan
#axiomsClean trailTeam_admitted
#axiomsClean midCall_pairs_only_own_rank
#axiomsClean host_counter_disjoint
#print_trust_assumptions midTeam_admitted
#print_trust_assumptions midCall_plan
#print_trust_assumptions trailTeam_admitted

end VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier
