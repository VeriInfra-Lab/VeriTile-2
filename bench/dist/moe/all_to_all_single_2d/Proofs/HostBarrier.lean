import VeriTile.Dist.HostBarrier
import VeriTile.Dist.CurrentStreamOrder.Source
import VeriTile.Triton.DSL.BoolTerms
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.all_to_all_single_2d.Proofs.Layout

/-! Signed §5.9 `HostBarrier` lowering and B3(b) `CurrentStreamOrder` stream handoff for
single-call repaired MoE D1 (`all_to_all_single_2d_fixed.py`, `D1:177-204`, `#182`, `#1331`).

`D1:n` in this module is line `n` of `all_to_all_single_2d_fixed.py`. The registered §7 D1 row
and `midStreamUse` spell the handoff sites `all_to_all_single_2d_fixed.py:184` and
`all_to_all_single_2d_fixed.py:188-203` (the whole `cp_from_recv_buf` launch); the host-history
labels `"D1:184"` and `"D1:188"` below are model labels, not tied to those strings.

In `all_to_all_single_2d_fixed.py`, every rank `r < W` submits all actions on its single
default CUDA stream `⟨r, 0⟩` with zero cross-stream joins:
- `D1:177`: `ctx.send_buf[:...].data.copy_(input_tensor)`
- `D1:180`: `all_to_all_single_2d_kernel` (modeled at the caller argument `num_sm = W` of
  `grid = (num_sm, )` at `D1:179`: the loop `for tgt_rank in range(pid, WORLD_SIZE, npid)` at
  `D1:62` gives each sender CTA `sendAgent r d = .cta ⟨r, [3 + d]⟩` for `d < W` one target, so
  it issues `1` NBI put to peer `d`)
- `D1:184`: mid-call `nvshmem_barrier_all_on_stream()` (with `is_intra_node = False` at `D1:183`),
  lowered to proxy `midProxy r = .cta ⟨r, [1]⟩` on `midRound = ⟨0, 1⟩` (`.rendezvous 1`)
- `D1:188-203`: `cp_from_recv_buf(..., IS_INTRA_NODE = False)` on `copyAgent r = .cta ⟨r, [0]⟩`
  (0 NVSHMEM puts), ordered after `D1:184` via a B3(b) `CurrentStreamOrder` private marker
  word `midMarker r` released by `midProxy r` after its `.rendezvous 1` wait
- `D1:204`: trailing `nvshmem_barrier_all_on_stream()`, lowered to distinct proxy
  `trailProxy r = .cta ⟨r, [2]⟩` on `trailRound = ⟨1, 1⟩` (`.rendezvous 3`)

Distinct proxies (`midProxy r ≠ trailProxy r`) and distinct round keys (`0 ≠ 1`) allow
`SingleCall.lean` to prove `Call.RunAdmitted` at `reach = .ownRank` for BOTH `D1:184` and
`D1:204` on every reachable history of `SingleCall.launch`, since `Call.RunAdmitted` allows
at most one barrier arrival per proxy agent per history and `Call.RunsPlanFirst` (guard B2)
keeps pre-arrive B3(b) markers off every barrier proxy.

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

/-! ## Distinct per-rank agents for `SingleCall` -/

/-- Copy CTA `[0]` on rank `r` (coincides with `Layout.rankAgent` for `copyAllSeg`). -/
def copyAgent (r : Nat) : Agent := .cta ⟨r, [0]⟩

/-- Sender CTA `[3 + d]` on rank `r` issuing the single unsignalled put to peer `d`
(`num_sm = W`; the loop `for tgt_rank in range(pid, WORLD_SIZE, npid)` at `D1:62`). Uses 1-D PIDs so
every active CTA in `SingleCall.launch` satisfies `SoundLaunch.pidLength` (`gridRank _ = 1`). -/
def sendAgent (r d : Nat) : Agent := .cta ⟨r, [3 + d]⟩

/-- Proxy CTA `[1]` on rank `r` for the mid-call §5.9 host barrier (`D1:184`). -/
def midProxy (r : Nat) : Agent := .cta ⟨r, [1]⟩

/-- Proxy CTA `[2]` on rank `r` for the trailing §5.9 host barrier (`D1:204`), distinct from
`midProxy r` so both calls satisfy `Call.RunAdmitted` in the same run history. -/
def trailProxy (r : Nat) : Agent := .cta ⟨r, [2]⟩

theorem sendAgent_inj {r₁ d₁ r₂ d₂ : Nat} (h : sendAgent r₁ d₁ = sendAgent r₂ d₂) :
    r₁ = r₂ ∧ d₁ = d₂ := by
  simp only [sendAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨h.1, by omega⟩

theorem midProxy_inj {r₁ r₂ : Nat} (h : midProxy r₁ = midProxy r₂) : r₁ = r₂ := by
  simp only [midProxy, Agent.cta.injEq, Cta.mk.injEq] at h
  exact h.1

theorem trailProxy_inj {r₁ r₂ : Nat} (h : trailProxy r₁ = trailProxy r₂) : r₁ = r₂ := by
  simp only [trailProxy, Agent.cta.injEq, Cta.mk.injEq] at h
  exact h.1

theorem copyAgent_inj {r₁ r₂ : Nat} (h : copyAgent r₁ = copyAgent r₂) : r₁ = r₂ := by
  simp only [copyAgent, Agent.cta.injEq, Cta.mk.injEq] at h
  exact h.1

theorem midProxy_ne_trailProxy (r₁ r₂ : Nat) : midProxy r₁ ≠ trailProxy r₂ := by
  intro h; simp [midProxy, trailProxy] at h

theorem sendAgent_ne_midProxy (r₁ d r₂ : Nat) : sendAgent r₁ d ≠ midProxy r₂ := by
  intro h; simp only [sendAgent, midProxy, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h; omega

theorem sendAgent_ne_trailProxy (r₁ d r₂ : Nat) : sendAgent r₁ d ≠ trailProxy r₂ := by
  intro h; simp only [sendAgent, trailProxy, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h; omega

theorem sendAgent_ne_copyAgent (r₁ d r₂ : Nat) : sendAgent r₁ d ≠ copyAgent r₂ := by
  intro h; simp only [sendAgent, copyAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h; omega

theorem midProxy_ne_copyAgent (r₁ r₂ : Nat) : midProxy r₁ ≠ copyAgent r₂ := by
  intro h; simp [midProxy, copyAgent] at h

theorem trailProxy_ne_copyAgent (r₁ r₂ : Nat) : trailProxy r₁ ≠ copyAgent r₂ := by
  intro h; simp [trailProxy, copyAgent] at h

/-! ## Host submission history, `Issued` map, and §5.9 calls -/

/-- Host action submitted on rank `r` at source site `site` in call `epoch`. -/
def action (r : Nat) (site : String) (epoch : Nat := 1) : Action :=
  ⟨copyAgent r, site, epoch⟩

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

/-- `Issued` map for `num_sm = W`: `all_to_all_single_2d_kernel` (`D1:180`) on rank `r`
launches `W` sender CTAs `sendAgent r d` (`d = 0..W-1`), each issuing `1` unsignalled
`putmem_nbi_block` transfer to peer `d`. -/
def d1Issued (W : Nat) : Issued := fun a =>
  if a.site = "D1:180" then
    (List.range W).map (fun d => (sendAgent a.issuer.rankOf d, 1))
  else []

/-- Mid-call `nvshmem_barrier_all_on_stream()` (`D1:184`) at host step index `2` on `midProxy r`. -/
def midCall (r : Nat) (sendStream : Nat := 0) : Call :=
  ⟨r, ⟨r, 0⟩, "D1:184", callHistory r sendStream, 2, midProxy r⟩

/-- Trailing `nvshmem_barrier_all_on_stream()` (`D1:204`) at host step index `4` on `trailProxy r`. -/
def trailCall (r : Nat) (sendStream : Nat := 0) : Call :=
  ⟨r, ⟨r, 0⟩, "D1:204", callHistory r sendStream, 4, trailProxy r⟩

def midTeam (W : Nat) (sendStream : Nat := 0) : List Call :=
  (List.range W).map (fun r => midCall r sendStream)

def trailTeam (W : Nat) (sendStream : Nat := 0) : List Call :=
  (List.range W).map (fun r => trailCall r sendStream)

/-- Key 0 → `.rendezvous 1` for `D1:184`. -/
def midRound : TeamRound := ⟨0, 1⟩

/-- Key 1 → `.rendezvous 3` for `D1:204` (distinct from `midRound`). -/
def trailRound : TeamRound := ⟨1, 1⟩

/-! ## B3(b) `CurrentStreamOrder` private-marker handoff (`D1:184 → D1:188-203`) -/

/-- Private rank-local B3(b) completion/start marker word ordering `D1:184` (`midProxy r`,
after its `.rendezvous 1` wait) before `D1:188-203` (`copyAgent r`, the `cp_from_recv_buf` launch). -/
def midMarker (r : Nat) : Addr := ⟨.global r, "D1.mid.stream", 0⟩

/-- Same-rank current-stream handoff `all_to_all_single_2d_fixed.py:184 → 188-203` on rank `r`'s
default stream `⟨r, 0⟩`. -/
def midStreamUse (r : Nat) : CurrentStreamOrder.Use :=
  ⟨⟨r, 0⟩, ⟨midProxy r, "all_to_all_single_2d_fixed.py:184", 0⟩,
    ⟨copyAgent r, "all_to_all_single_2d_fixed.py:188-203", 0⟩, 2, .queued ⟨r, 0⟩ 3⟩

/-- Bookkeeping word and sole completion participant `[midProxy r]` for `midStreamUse r`. -/
def midBook (r : Nat) (reserved : Set Addr := {q | q.region ≠ "D1.mid.stream"}) :
    CurrentStreamOrder.Bookkeeping :=
  ⟨midMarker r, reserved, [midProxy r]⟩

/-- Under B3(b) `same_rank_current_stream_order`, `midBook r` selects the exact private marker
plan `[midProxy r ↦ release]` / `copyAgent r ↦ acquire` on `midMarker r`. -/
theorem midMarker_plan (r : Nat) (reserved : Set Addr) (hfresh : midMarker r ∉ reserved)
    (horder : Assumption.same_rank_current_stream_order (midStreamUse r)) :
    CurrentStreamOrder.SourceHandoff (midStreamUse r) (midBook r reserved)
      ((midBook r reserved).plan (midStreamUse r)) :=
  CurrentStreamOrder.SourceHandoff.pinned horder
    ⟨rfl, hfresh, by simp [midBook], by simp [midBook], by
      intro a ha; simp [midBook] at ha; subst ha; rfl⟩

/-! ## §5.9 coverage, `TeamAdmitted`, exact `Call.plan`, `.ownRank` bound, and counter disjointness -/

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
    · simp only [d1Issued, action, ↓reduceIte, List.mem_map, List.mem_range] at he
      obtain ⟨d, _, rfl⟩ := he
      rfl
  proxyFresh := by
    intro x hx e he
    rw [(midCall_covered_and_no_joins r).1] at hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl
    · simp [d1Issued, action] at he
    · simp only [d1Issued, action, ↓reduceIte, List.mem_map, List.mem_range] at he
      obtain ⟨d, _, rfl⟩ := he
      exact sendAgent_ne_midProxy _ d r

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

/-- Helper: `filter` on `(List.range W).map (fun d => (sendAgent k d, 1))` for `sendAgent k d₀`. -/
private theorem filter_sendAgents_sum (W k d₀ : Nat) (hd₀ : d₀ < W) :
    ((((List.range W).map (fun d => (sendAgent k d, 1))).filter
        (fun x => decide (x.1 = sendAgent k d₀))).map Prod.snd).sum = 1 := by
  have hgen : ∀ (xs : List Nat), xs.Nodup →
      (((xs.map (fun d => (sendAgent k d, 1))).filter
        (fun x => decide (x.1 = sendAgent k d₀))).map Prod.snd).sum =
      if d₀ ∈ xs then 1 else 0 := by
    intro xs hnd
    induction xs with
    | nil => simp
    | cons x xs ih =>
      rw [List.nodup_cons] at hnd
      simp only [List.map_cons, List.filter_cons, List.mem_cons]
      by_cases hxd : x = d₀
      · subst hxd
        have hsub := ih hnd.2
        simp [hnd.1] at hsub
        simp [hsub]
      · have hne : sendAgent k x ≠ sendAgent k d₀ := fun h => hxd (sendAgent_inj h).2
        have hsub := ih hnd.2
        simp [hne, Ne.symm hxd, hsub]
  rw [hgen (List.range W) List.nodup_range, if_pos (List.mem_range.mpr hd₀)]

/-- Helper: exact `Call.waits` of any call whose covered list contains `action k "D1:180"`
once and no other `"D1:180"` action. -/
private theorem waits_of_single_send (W k : Nat) (c : Call)
    (hflat : c.covered.flatMap (d1Issued W) = (List.range W).map (fun d => (sendAgent k d, 1))) :
    c.waits (d1Issued W) =
      (List.range W).map (fun d => Event.wait (.delivered (sendAgent k d)) .ge 1 (.shmem .acquire)) := by
  have hmap : (c.covered.flatMap (d1Issued W)).map Prod.fst =
      (List.range W).map (fun d => sendAgent k d) := by
    rw [hflat, List.map_map]; rfl
  have hnodup : ((List.range W).map (fun d => sendAgent k d)).Nodup :=
    List.nodup_range.map (fun _ _ h => (sendAgent_inj h).2)
  have hiss : c.issuers (d1Issued W) = (List.range W).map (fun d => sendAgent k d) := by
    unfold Call.issuers
    rw [hmap, List.Nodup.dedup hnodup]
  have hcnt : ∀ d < W, c.count (d1Issued W) (sendAgent k d) = 1 := fun d hd => by
    unfold Call.count
    rw [hflat]
    exact filter_sendAgents_sum W k d hd
  unfold Call.waits
  rw [hiss, List.filterMap_map]
  suffices ∀ (xs : List Nat), (∀ d ∈ xs, d < W) →
      xs.filterMap (fun d =>
        if 0 < c.count (d1Issued W) (sendAgent k d) then
          some (Event.wait (.delivered (sendAgent k d)) .ge (c.count (d1Issued W) (sendAgent k d)) (.shmem .acquire))
        else none) =
      xs.map (fun d => Event.wait (.delivered (sendAgent k d)) .ge 1 (.shmem .acquire)) by
    exact this (List.range W) (fun d hd => List.mem_range.mp hd)
  intro xs hxs
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hx := hcnt x (hxs x List.mem_cons_self)
    simp [hx, ih (fun d hd => hxs d (List.mem_cons_of_mem _ hd))]

/-- Exact delivery-wait prefix shared by both `midCall.plan` and `trailCall.plan`:
one `GE 1` wait on `.delivered (sendAgent k d)` for every `(k, d) ∈ range W × range W`. -/
def allDeliveryWaits (W : Nat) : List Event :=
  (List.range W).flatMap (fun k =>
    (List.range W).map (fun d => Event.wait (.delivered (sendAgent k d)) .ge 1 (.shmem .acquire)))

/-- Exact §5.9 `Call.plan` for `midCall r 0`: `W * W` delivery waits (`GE 1` per
`sendAgent k d`), followed by the M2 rendezvous on `.rendezvous 1`. -/
theorem midCall_plan (W r : Nat) :
    (midCall r 0).plan (midTeam W 0) (d1Issued W) midRound =
      allDeliveryWaits W ++
      [.bump ⟨.rendezvous 1, .add, 1, .shmem .release⟩,
       .wait (.rendezvous 1) .ge W (.shmem .acquire)] := by
  unfold Call.plan allDeliveryWaits
  congr 1
  · simp only [midTeam, List.flatMap_map]
    congr 1; funext k
    apply waits_of_single_send W k (midCall k 0)
    rw [(midCall_covered_and_no_joins k).1]
    simp [d1Issued, action, copyAgent, Agent.rankOf]
  · simp [Barrier.events, Barrier.counter, midRound, midTeam]

/-- Coverage and empty join list for the trailing barrier (`D1:204`) on `trailProxy r`. -/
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
  proxyCta := ⟨[2], rfl⟩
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
    obtain ⟨d, _, rfl⟩ := he
    rfl
  proxyFresh := by
    intro x hx e he
    rw [(trailCall_covered_and_no_joins r).1] at hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl <;> simp [d1Issued, action] at he
    obtain ⟨d, _, rfl⟩ := he
    exact sendAgent_ne_trailProxy _ d r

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

/-- Exact §5.9 `Call.plan` for `trailCall r 0`: `W * W` delivery waits (`GE 1` per
`sendAgent k d`), followed by the M2 rendezvous on `.rendezvous 3`. -/
theorem trailCall_plan (W r : Nat) :
    (trailCall r 0).plan (trailTeam W 0) (d1Issued W) trailRound =
      allDeliveryWaits W ++
      [.bump ⟨.rendezvous 3, .add, 1, .shmem .release⟩,
       .wait (.rendezvous 3) .ge W (.shmem .acquire)] := by
  unfold Call.plan allDeliveryWaits
  congr 1
  · simp only [trailTeam, List.flatMap_map]
    congr 1; funext k
    apply waits_of_single_send W k (trailCall k 0)
    rw [(trailCall_covered_and_no_joins k).1]
    simp [d1Issued, action, copyAgent, Agent.rankOf]
  · simp [Barrier.events, Barrier.counter, trailRound, trailTeam]

/-- Precondition (c) under `.ownRank`: every §5.9 edge into `midProxy r` pairs only at rank `r`'s
own global cells. -/
theorem midCall_pairs_only_own_rank (W r : Nat) {p : Addr} {a : Agent} {m m' : MemOrder}
    (hp : Mode.Pairs .ownRank p a (midCall r 0).proxy (.shmem m) (.shmem m')) :
    p.space = .global r :=
  (midCall_admitted W r).pairs_only_own_rank hp

/-- Precondition (c) under `.ownRank`: every §5.9 edge into `trailProxy r` pairs only at rank `r`'s
own global cells. -/
theorem trailCall_pairs_only_own_rank (W r : Nat) {p : Addr} {a : Agent} {m m' : MemOrder}
    (hp : Mode.Pairs .ownRank p a (trailCall r 0).proxy (.shmem m) (.shmem m')) :
    p.space = .global r :=
  (trailCall_admitted W r).pairs_only_own_rank hp

/-- Mid-call host rendezvous counter (`.rendezvous 1`) is disjoint from every device barrier
with key `∉ [0]` and from every even grid/block rendezvous counter. -/
theorem host_counter_disjoint (deviceKeys : List Nat) (hfresh : 0 ∉ deviceKeys) :
    (∀ b : Barrier, b.round.key ∈ deviceKeys → counter midRound ≠ b.counter) ∧
      ∀ k, counter midRound ≠ .rendezvous (2 * k) :=
  counter_disjoint (round := midRound) hfresh

/-- Trailing host rendezvous counter (`.rendezvous 3`) is disjoint from every device barrier
with key `∉ [1]` and from every even grid/block rendezvous counter. -/
theorem trail_counter_disjoint (deviceKeys : List Nat) (hfresh : 1 ∉ deviceKeys) :
    (∀ b : Barrier, b.round.key ∈ deviceKeys → counter trailRound ≠ b.counter) ∧
      ∀ k, counter trailRound ≠ .rendezvous (2 * k) :=
  counter_disjoint (round := trailRound) hfresh

theorem mid_ne_trail_counter : counter midRound ≠ counter trailRound := by
  decide

/-! ## Indexing helpers for `allDeliveryWaits` (used by `SingleCall`) -/

private theorem flatMap_map_range_length {α : Type} (W : Nat) (f : Nat → Nat → α) :
    ∀ n, ((List.range n).flatMap (fun k => (List.range W).map (f k))).length = n * W := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, List.length_append, ih]
    simp [Nat.succ_mul]

theorem allDeliveryWaits_length (W : Nat) : (allDeliveryWaits W).length = W * W := by
  unfold allDeliveryWaits
  exact flatMap_map_range_length W _ W

private theorem flatMap_map_range_getElem? {α : Type} (W : Nat) (f : Nat → Nat → α) :
    ∀ n idx, idx < n * W →
      ((List.range n).flatMap (fun k => (List.range W).map (f k)))[idx]? =
        some (f (idx / W) (idx % W)) := by
  intro n
  induction n with
  | zero => intro idx hlt; simp at hlt
  | succ n ih =>
    intro idx hlt
    have hW : 0 < W := by
      by_contra h0; have : W = 0 := by omega
      rw [this] at hlt; simp at hlt
    rw [List.range_succ, List.flatMap_append, List.flatMap_singleton]
    have hlen := flatMap_map_range_length W f n
    by_cases hleft : idx < n * W
    · rw [List.getElem?_append_left (by omega)]
      exact ih idx hleft
    · rw [List.getElem?_append_right (by omega), hlen]
      have hsub : idx - n * W < W := by
        rw [Nat.succ_mul] at hlt; omega
      rw [List.getElem?_map, List.getElem?_range hsub, Option.map_some]
      congr 1
      have hdiv : idx / W = n := by
        have h1 : n * W ≤ idx := by omega
        have h2 : idx < (n + 1) * W := by simpa [Nat.succ_mul] using hlt
        exact Nat.le_antisymm
          (Nat.lt_succ_iff.mp ((Nat.div_lt_iff_lt_mul hW).mpr h2))
          ((Nat.le_div_iff_mul_le hW).mpr h1)
      have hmod : idx % W = idx - n * W := by
        have hdm := Nat.div_add_mod idx W
        rw [hdiv, Nat.mul_comm] at hdm
        omega
      rw [hdiv, hmod]

theorem allDeliveryWaits_getElem? (W idx : Nat) (hlt : idx < W * W) :
    (allDeliveryWaits W)[idx]? =
      some (Event.wait (.delivered (sendAgent (idx / W) (idx % W))) .ge 1 (.shmem .acquire)) :=
  flatMap_map_range_getElem? W
    (fun k d => Event.wait (.delivered (sendAgent k d)) .ge 1 (.shmem .acquire)) W idx hlt

#axiomsClean midMarker_plan
#axiomsClean midCall_covered_and_no_joins
#axiomsClean unjoined_send_dropped
#axiomsClean midTeam_admitted
#axiomsClean midCall_plan
#axiomsClean trailTeam_admitted
#axiomsClean trailCall_plan
#axiomsClean midCall_pairs_only_own_rank
#axiomsClean trailCall_pairs_only_own_rank
#axiomsClean host_counter_disjoint
#axiomsClean trail_counter_disjoint
#print_trust_assumptions midMarker_plan
#print_trust_assumptions midTeam_admitted
#print_trust_assumptions midCall_plan
#print_trust_assumptions trailTeam_admitted
#print_trust_assumptions trailCall_plan

end VeriTile.Bench.MoeAllToAllSingle2D.HostBarrier
