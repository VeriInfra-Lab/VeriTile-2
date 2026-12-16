import bench.dist.tutorials.T03.Contract
import bench.dist.tutorials.T03.Proofs.WaitingCta
import VeriTile.Dist.Judgment
import VeriTile.Dist.Slice
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Full 4-rank K3 (`all_gather_push_1d_kernel`) grid launch, source extraction,
all-schedules safety (`SoundLaunch`, `DRF`, `NoFault`, `ImplementsAll`),
arbitrary-prefix completion (`CanCompleteFromEveryPrefix`, `Completes`),
global S7 allgather postcondition across all 4 ranks × 4 segments,
global frame on untouched cells, and cross-rank delivery-to-wait-to-barrier HB. -/

namespace VeriTile.Bench.T03.K3Grid
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist VeriTile.Dist.Frontend.RegionHandoff
open private typedArgs typedState collectEvents from bench.dist.tutorials.T03.Kernels
open private deliverMemory bumpMem from VeriTile.Dist.Exec
noncomputable section

/-! ### Grid actors, transfers, and launch definition -/

/-- Waiting CTA `⟨r, [r]⟩` on rank `r`. -/
abbrev waitCtaId (r : Fin 4) : Cta := Waiting.cta r

/-- Sender CTA `⟨src, [dst]⟩` pushing `src`'s segment to `dst` (`src ≠ dst`). -/
def senderCta (src dst : Fin 4) : Agent := .cta ⟨src.val, [dst.val]⟩

/-- Waiting parent CTA on rank `r`. -/
def waitCta (r : Fin 4) : Agent := .cta (waitCtaId r)

/-- Waiting lane `t` inside rank `r`'s waiting CTA. -/
def waitLane (r : Fin 4) (t : Nat) : Agent := Waiting.laneActor r t

/-- K3 blocking put-with-signal from `src` to `dst` (`2`-byte segment, `signal_value = 11`). -/
def k3Put (src dst : Fin 4) : Transfer :=
  ⟨[byteAt src (src.val * 2), byteAt src (src.val * 2 + 1)],
   [byteAt dst (src.val * 2), byteAt dst (src.val * 2 + 1)],
   Bool.false,
   some ⟨.word (signalAt dst src), .set, 11, .shmem .release⟩⟩

/-- K3 peer acquire wait on `dst`'s flag slot for `src` (`EQ 11`). -/
def k3Poll (dst src : Fin 4) : Event :=
  .wait (.word (signalAt dst src)) .eq 11 (.shmem .acquire)

/-- Event list for waiting parent CTA on rank `r` with `numThreads` threads. -/
def k3ParentEvents (numThreads : Nat) (r : Fin 4) : List Event :=
  [ctaEntry perCta (waitCtaId r), ctaExit perCta (waitCtaId r) 1 numThreads]

/-- Event list for lane `t` of rank `r`'s waiting CTA. -/
def k3LaneEvents (r : Fin 4) (t : Nat) : List Event :=
  [threadEntry perCta (waitCtaId r) 1] ++
    (if h : t < 4 ∧ t ≠ r.val then [k3Poll r ⟨t, h.1⟩] else []) ++
    [threadExit perCta (waitCtaId r)]

/-- Number of events emitted by waiting lane `(r, t)`. -/
def k3LaneLen (r : Fin 4) (t : Nat) : Nat :=
  if t < 4 ∧ t ≠ r.val then 3 else 2

theorem k3LaneEvents_length (r : Fin 4) (t : Nat) :
    (k3LaneEvents r t).length = k3LaneLen r t := by
  unfold k3LaneEvents k3LaneLen
  split_ifs <;> rfl

/-- Complete event script for every active actor in the 4-rank K3 grid
(12 sender CTAs + 4 waiting parent CTAs + `4 * numThreads` waiting lanes). -/
def k3Events (numThreads : Nat) : Agent → Option (List Event)
  | .cta ⟨r, [pid]⟩ =>
      if hr : r < 4 then
        if hp : pid < 4 then
          if pid = r then some (k3ParentEvents numThreads ⟨r, hr⟩)
          else some [.initiate (k3Put ⟨r, hr⟩ ⟨pid, hp⟩)]
        else none
      else none
  | .thread ⟨r, [pid]⟩ 0 t =>
      if hr : r < 4 then
        if pid = r ∧ t < numThreads then some (k3LaneEvents ⟨r, hr⟩ t)
        else none
      else none
  | _ => none

/-- Full 4-rank K3 distributed launch parameterized by waiting thread count
`numThreads` (with `4 ≤ numThreads`, covering both `4` and K3's pinned `128`),
NVSHMEM visibility `reach` (covering both `.global` and `.ownRank`), and
physical cell writer `w`. -/
def k3Launch (numThreads : Nat) (reach : ShmemReach) (w : CellWrites) : Launch Nat where
  program a :=
    { segment := fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩
      next := fun pc _ =>
        match (k3Events numThreads a).bind (·[pc]?) with
        | some ev => .emitGroup ⟨a, ev, .noValue⟩ [] (fun _ => pc + 1)
        | none => .finish }
  start a := if (k3Events numThreads a).isSome then some 0 else none
  symm := fun _ => Bool.true
  reach := reach
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

@[simp] theorem k3Events_sender (numThreads : Nat) (src dst : Fin 4) (ne : src ≠ dst) :
    k3Events numThreads (senderCta src dst) = some [.initiate (k3Put src dst)] := by
  have hne : dst.val ≠ src.val := fun h => ne (Fin.ext h.symm)
  simp [k3Events, senderCta, src.isLt, dst.isLt, hne]

@[simp] theorem k3Events_waitCta (numThreads : Nat) (r : Fin 4) :
    k3Events numThreads (waitCta r) = some (k3ParentEvents numThreads r) := by
  simp [k3Events, waitCta, waitCtaId, Waiting.cta, r.isLt]

@[simp] theorem k3Events_waitLane (numThreads : Nat) (r : Fin 4) {t : Nat} (ht : t < numThreads) :
    k3Events numThreads (waitLane r t) = some (k3LaneEvents r t) := by
  simp [k3Events, waitLane, Waiting.laneActor, Waiting.cta, r.isLt, ht]

/-! ### Machine-checked source extraction from verbatim typed K3 (`SourceCases`) -/

private def k3SenderArgs (numThreads : Nat) (src dst : Fin 4) : LaunchArgs :=
  { (typedArgs src.val dst.val) with threadCount := numThreads }

private def k3State (rank pid : Fin 4) : BlockState :=
  (typedState pid.val).setReg "rank" .int [] (Tile.scalar (rank.val : Int))

private def k3ParentArgs (numThreads : Nat) (r : Fin 4) : LaunchArgs :=
  { (typedArgs r.val r.val) with
    threadCount := numThreads
    wholeCta := Bool.true
    handoffWords := some ⟨perCta, perCta_separated⟩ }

private def k3LaneArgs (numThreads : Nat) (r : Fin 4) (t : Nat) : LaunchArgs :=
  { (typedArgs r.val r.val) with
    agent := waitLane r t
    wholeCta := Bool.false
    threadCount := numThreads
    handoffWords := some ⟨perCta, perCta_separated⟩ }

set_option maxRecDepth 32000 in
set_option maxHeartbeats 4000000 in
/-- All 12 K3 sender CTAs (`src ≠ dst`) at K3's pinned `threadCount = 128`
extract their exact blocking put-with-signal from the verbatim typed K3 body. -/
theorem source_k3_senders_128 (src dst : Fin 4) (ne : src ≠ dst) :
    collectEvents (k3SenderArgs 128 src dst)
      (SourceCases.all_gather_push_1d_kernel "buf" "flag" 4).start
      (k3State src dst) 4 = some [.initiate (k3Put src dst)] := by
  fin_cases src <;> fin_cases dst <;> first | exact (ne rfl).elim | rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 4000000 in
/-- All 12 K3 sender CTAs (`src ≠ dst`) at `threadCount = 4` extract their exact
blocking put-with-signal from the verbatim typed K3 body. -/
theorem source_k3_senders_4 (src dst : Fin 4) (ne : src ≠ dst) :
    collectEvents (k3SenderArgs 4 src dst)
      (SourceCases.all_gather_push_1d_kernel "buf" "flag" 4).start
      (k3State src dst) 4 = some [.initiate (k3Put src dst)] := by
  fin_cases src <;> fin_cases dst <;> first | exact (ne rfl).elim | rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 2000000 in
/-- All 4 K3 waiting parent CTAs at `threadCount = 4` extract `[ctaEntry, ctaExit]`
from the verbatim typed K3 body. -/
theorem source_k3_wait_parents_4 (r : Fin 4) :
    collectEvents (k3ParentArgs 4 r)
      (SourceCases.all_gather_push_1d_kernel "buf" "flag" 4).start
      (k3State r r) 12 = some (k3ParentEvents 4 r) := by
  fin_cases r <;> rfl'

/-- All 4 K3 waiting parent CTAs at pinned `threadCount = 128` extract `[ctaEntry, ctaExit]`
from the verbatim typed K3 body (reusing `WaitingCta.source_parent`). -/
theorem source_k3_wait_parents_128 (r : Fin 4) :
    WaitingCta.parentEvents r = some (k3ParentEvents 128 r) :=
  WaitingCta.source_parent r

set_option maxRecDepth 32000 in
set_option maxHeartbeats 4000000 in
/-- All 16 K3 waiting lanes (`4 ranks × 4 lanes`) at `threadCount = 4` extract their exact
`[threadEntry, (optional EQ 11), threadExit]` event sequence from the verbatim typed K3 body. -/
theorem source_k3_wait_lanes_4 (r t : Fin 4) :
    collectEvents (k3LaneArgs 4 r t.val)
      (SourceCases.all_gather_push_1d_kernel "buf" "flag" 4).start
      (k3State r r) 12 = some (k3LaneEvents r t.val) := by
  fin_cases r <;> fin_cases t <;> rfl'

/-- All 16 peer/self K3 waiting lanes (`4 ranks × lanes 0..3`, `t : Fin 4`) at pinned
`threadCount = 128` match `k3LaneEvents` (reusing `Waiting.peer_lanes`). Combined with
`source_k3_senders_128` (12), `source_k3_wait_parents_128` (4), and `WaitingCta.source_lanes`
(PE0 lanes `4..127`), source extraction at `128` threads covers 156 of 528 actors; lanes
`4..127` on PEs 1–3 are not extracted. -/
theorem source_k3_wait_lanes_128 (r t : Fin 4) :
    Waiting.stream r t.val = some ((k3LaneEvents r t.val).map (SiteEvent.mk · none)) := by
  rw [Waiting.peer_lanes]
  fin_cases r <;> fin_cases t <;> rfl

/-- Complete actor-for-actor source correspondence for the `numThreads = 4` K3 launch:
every one of the 32 active actors (12 senders + 4 waiting parents + 16 waiting lanes)
has its exact event list extracted from the verbatim typed K3 body. -/
theorem source_k3_every_actor_4 (a : Agent) (evs : List Event) (h : k3Events 4 a = some evs) :
    ∃ (args : LaunchArgs) (st : BlockState) (fuel : Nat),
      args.agent = a ∧
      collectEvents args (SourceCases.all_gather_push_1d_kernel "buf" "flag" 4).start st fuel =
        some evs := by
  cases a with
  | rank _ => simp [k3Events] at h
  | group _ _ => simp [k3Events] at h
  | cta c =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [k3Events] at h
    | cons pid rest =>
      cases rest with
      | cons _ _ => simp [k3Events] at h
      | nil =>
        simp only [k3Events] at h
        split at h
        · rename_i hr
          split at h
          · rename_i hp
            split at h
            · rename_i heq
              subst pid
              cases h
              exact ⟨k3ParentArgs 4 ⟨r, hr⟩, k3State ⟨r, hr⟩ ⟨r, hr⟩, 12, rfl,
                source_k3_wait_parents_4 ⟨r, hr⟩⟩
            · rename_i hne
              cases h
              have ne : (⟨r, hr⟩ : Fin 4) ≠ ⟨pid, hp⟩ := fun e => hne (congrArg Fin.val e).symm
              exact ⟨k3SenderArgs 4 ⟨r, hr⟩ ⟨pid, hp⟩, k3State ⟨r, hr⟩ ⟨pid, hp⟩, 4, rfl,
                source_k3_senders_4 ⟨r, hr⟩ ⟨pid, hp⟩ ne⟩
          · cases h
        · cases h
  | thread c g t =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [k3Events] at h
    | cons pid rest =>
      cases rest with
      | cons _ _ => simp [k3Events] at h
      | nil =>
        cases g with
        | succ _ => simp [k3Events] at h
        | zero =>
          simp only [k3Events] at h
          split at h
          · rename_i hr
            split at h
            · rename_i hpt
              rcases hpt with ⟨heq, ht⟩
              subst pid
              cases h
              exact ⟨k3LaneArgs 4 ⟨r, hr⟩ t, k3State ⟨r, hr⟩ ⟨r, hr⟩, 12, rfl,
                source_k3_wait_lanes_4 ⟨r, hr⟩ ⟨t, ht⟩⟩
            · cases h
          · cases h

#axiomsClean source_k3_senders_128
#axiomsClean source_k3_senders_4
#axiomsClean source_k3_wait_parents_4
#axiomsClean source_k3_wait_parents_128
#axiomsClean source_k3_wait_lanes_4
#axiomsClean source_k3_wait_lanes_128
#axiomsClean source_k3_every_actor_4

/-! ### Initial condition and address disjointness -/

/-- Valid initial state for one K3 round at `signal_value = 11`:
every peer flag slot reads as a natural number distinct from 11 (e.g. `0` after
`HostInit` or a prior round's signal), and every waiting CTA's private A14
entry/exit handoff words start at 0. -/
structure InitK3 (init : DistState) : Prop where
  flags : ∀ (dst src : Fin 4), src ≠ dst →
    ∃ n : Nat, (init.cell (signalAt dst src)).readAs .nat = some n ∧ n ≠ 11
  entries : ∀ (r : Fin 4), (init.cell (perCta.entry (waitCtaId r))).readAs .nat = some 0
  exits : ∀ (r : Fin 4), (init.cell (perCta.exit (waitCtaId r))).readAs .nat = some 0

/-- Physical cells that K3 may write during one round. -/
def WrittenByK3 (p : Addr) : Prop :=
  (∃ (dst src : Fin 4) (b : Fin 2), src ≠ dst ∧ p = byteAt dst (src.val * 2 + b.val)) ∨
  (∃ (dst src : Fin 4), src ≠ dst ∧ p = signalAt dst src) ∨
  (∃ (r : Fin 4), p = perCta.entry (waitCtaId r) ∨ p = perCta.exit (waitCtaId r))

private theorem byte_ne_flag (r1 o1 r2 o2 : Nat) : byteAt r1 o1 ≠ signalAt r2 o2 := by
  simp [byteAt, signalAt]

private theorem byte_ne_entry (r1 o1 : Nat) (r2 : Fin 4) : byteAt r1 o1 ≠ perCta.entry (waitCtaId r2) := by
  simp [byteAt, perCta]

private theorem byte_ne_exit (r1 o1 : Nat) (r2 : Fin 4) : byteAt r1 o1 ≠ perCta.exit (waitCtaId r2) := by
  simp [byteAt, perCta]

private theorem flag_ne_entry (r1 o1 : Nat) (r2 : Fin 4) : signalAt r1 o1 ≠ perCta.entry (waitCtaId r2) := by
  simp [signalAt, perCta]

private theorem flag_ne_exit (r1 o1 : Nat) (r2 : Fin 4) : signalAt r1 o1 ≠ perCta.exit (waitCtaId r2) := by
  simp [signalAt, perCta]

private theorem entry_ne_exit (r1 r2 : Fin 4) :
    perCta.entry (waitCtaId r1) ≠ perCta.exit (waitCtaId r2) :=
  perCta_separated.distinct _ _

private theorem entry_inj {r1 r2 : Fin 4}
    (h : perCta.entry (waitCtaId r1) = perCta.entry (waitCtaId r2)) : r1 = r2 := by
  have hc := perCta_separated.entry_injective h
  exact Fin.ext (by simpa [waitCtaId, Waiting.cta] using congrArg Cta.rank hc)

private theorem exit_inj {r1 r2 : Fin 4}
    (h : perCta.exit (waitCtaId r1) = perCta.exit (waitCtaId r2)) : r1 = r2 := by
  have hc := perCta_separated.exit_injective h
  exact Fin.ext (by simpa [waitCtaId, Waiting.cta] using congrArg Cta.rank hc)

private theorem own_byte_not_written (r : Fin 4) (b : Fin 2) :
    ¬ WrittenByK3 (byteAt r (r.val * 2 + b.val)) := by
  rintro (⟨dst, src, b', ne, h⟩ | ⟨dst, src, _, h⟩ | ⟨r', h | h⟩)
  · simp only [byteAt, Addr.mk.injEq, Space.global.injEq] at h
    rcases h with ⟨hdst, _, hoff⟩
    have hsrc : src.val = r.val := by omega
    exact ne (Fin.ext (hsrc.trans hdst))
  · exact byte_ne_flag _ _ _ _ h
  · exact byte_ne_entry _ _ _ h
  · exact byte_ne_exit _ _ _ h

private theorem k3Put_inj {s1 d1 s2 d2 : Fin 4} (h : k3Put s1 d1 = k3Put s2 d2) :
    s1 = s2 ∧ d1 = d2 := by
  have hc := congrArg Transfer.completion h
  simp only [k3Put, Option.some.injEq, Bump.mk.injEq, Counter.word.injEq,
    signalAt, Addr.mk.injEq, Space.global.injEq] at hc
  exact ⟨Fin.ext hc.1.2.2, Fin.ext hc.1.1⟩

private theorem byte_pair_ne (src1 dst1 src2 dst2 : Fin 4) (b1 b2 : Fin 2)
    (h : byteAt dst1 (src1.val * 2 + b1.val) = byteAt dst2 (src2.val * 2 + b2.val)) :
    dst1 = dst2 ∧ src1 = src2 ∧ b1 = b2 := by
  simp only [byteAt, Addr.mk.injEq, Space.global.injEq] at h
  rcases h with ⟨hd, _, ho⟩
  exact ⟨Fin.ext hd, Fin.ext (by omega), Fin.ext (by omega)⟩

private theorem flag_pair_ne (dst1 src1 dst2 src2 : Fin 4)
    (h : signalAt dst1 src1 = signalAt dst2 src2) : dst1 = dst2 ∧ src1 = src2 := by
  simp only [signalAt, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.2⟩

/-! ### `List.countP` helpers over `List.range` -/

private theorem countP_range_congr (n : Nat) (p q : Nat → Bool)
    (h : ∀ t < n, p t = q t) : (List.range n).countP p = (List.range n).countP q := by
  apply List.countP_congr
  intro t ht
  rw [h t (List.mem_range.mp ht)]

private theorem countP_range_flip_true (n t0 : Nat) (ht0 : t0 < n) (p q : Nat → Bool)
    (hp : p t0 = Bool.false) (hq : q t0 = Bool.true)
    (hother : ∀ t < n, t ≠ t0 → q t = p t) :
    (List.range n).countP q = (List.range n).countP p + 1 := by
  induction n with
  | zero => omega
  | succ k ih =>
    rw [List.range_succ, List.countP_append, List.countP_append]
    by_cases heq : t0 = k
    · subst heq
      have hpre : (List.range t0).countP q = (List.range t0).countP p :=
        countP_range_congr t0 q p (fun t ht => hother t (by omega) (by omega))
      simp [hpre, hp, hq]
    · have hlt : t0 < k := by omega
      have hrec := ih hlt (fun t ht hne => hother t (by omega) hne)
      have hlast : q k = p k := hother k (by omega) (Ne.symm heq)
      simp [hrec, hlast]
      omega

private theorem countP_range_le (n : Nat) (p : Nat → Bool) :
    (List.range n).countP p ≤ n := by
  calc (List.range n).countP p ≤ (List.range n).length := List.countP_le_length
    _ = n := List.length_range

private theorem countP_range_eq_of_all (n : Nat) (p : Nat → Bool) (h : ∀ t < n, p t = Bool.true) :
    (List.range n).countP p = n := by
  have : (List.range n).countP p = (List.range n).length :=
    List.countP_eq_length.mpr (fun t ht => h t (List.mem_range.mp ht))
  simpa [List.length_range] using this

private theorem all_of_countP_range_ge (n : Nat) (p : Nat → Bool)
    (h : n ≤ (List.range n).countP p) : ∀ t < n, p t = Bool.true := by
  have heq : (List.range n).countP p = (List.range n).length := by
    have hle := countP_range_le n p
    rw [List.length_range]; omega
  intro t ht
  exact List.countP_eq_length.mp heq t (List.mem_range.mpr ht)

/-! ### `stepCount` and full-grid inductive invariant -/

/-- Number of emitted events already completed by actor `a` (capped at `maxLen`).
Unchanged by `segment` and `deliver`; incremented by `1` on `fire`. -/
def stepCount (s : Config Nat) (a : Agent) (maxLen : Nat) : Nat :=
  match s.pc a with
  | none => maxLen
  | some (.ready n) => n
  | some (.waiting _ _ cont) => cont [] - 1

/-- Number of waiting lanes on rank `r` that have already fired `threadExit`. -/
def exitCount (numThreads : Nat) (s : Config Nat) (r : Fin 4) : Nat :=
  (List.range numThreads).countP fun t =>
    decide (k3LaneLen r t ≤ stepCount s (waitLane r t) (k3LaneLen r t))

/-- Whether transfer `(src, dst)` has been delivered in `h`. -/
def K3Delivered (src dst : Fin 4) (h : History) : Prop :=
  ∃ (j : Nat) (start : Nat), h[j]? = some (.delivered (senderCta src dst) (k3Put src dst) start)

/-- Complete inductive invariant for every reachable configuration of `k3Launch`. -/
structure K3Inv (numThreads : Nat) (init : DistState) (s : Config Nat) : Prop where
  /-- Program-counter shape for every agent (active and inactive). -/
  pcShape : ∀ a,
    match k3Events numThreads a with
    | none => s.pc a = none
    | some evs =>
        match s.pc a with
        | none => True
        | some (.ready n) => n ≤ evs.length
        | some (.waiting e tail cont) =>
            tail = [] ∧ ∃ n < evs.length, ∃ ev,
              evs[n]? = some ev ∧ e = ⟨a, ev, .noValue⟩ ∧ cont = fun _ => n + 1
  /-- Every cell not written by K3 retains its initial value. -/
  frame : ∀ p, ¬ WrittenByK3 p → s.mem.cell p = init.cell p
  /-- Every pending transfer belongs to some K3 sender with its exact initial snapshot. -/
  pendingInfo : ∀ o ∈ s.pending,
    ∃ (src dst : Fin 4), src ≠ dst ∧
      o.owner = senderCta src dst ∧ o.transfer = k3Put src dst ∧
      o.values = some [init.cell (byteAt src (src.val * 2)), init.cell (byteAt src (src.val * 2 + 1))]
  /-- Pending transfers have pairwise distinct transfer descriptors. -/
  pendingNodup : s.pending.Pairwise (fun o1 o2 => o1.transfer ≠ o2.transfer)
  /-- Per-pair transfer lifecycle: before issue / in flight / delivered. -/
  pairState : ∀ (src dst : Fin 4), src ≠ dst →
    let sent := 1 ≤ stepCount s (senderCta src dst) 1
    let initCnt := s.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst)))
    let compCnt := s.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst)))
    (¬ sent →
      ¬ K3Delivered src dst s.history ∧
      (∀ o ∈ s.pending, o.transfer ≠ k3Put src dst) ∧
      s.mem.cell (signalAt dst src) = init.cell (signalAt dst src) ∧
      initCnt = 0 ∧ compCnt = 0) ∧
    (sent → ¬ K3Delivered src dst s.history →
      (∃ o ∈ s.pending, o.transfer = k3Put src dst) ∧
      s.mem.cell (signalAt dst src) = init.cell (signalAt dst src) ∧
      initCnt = 1 ∧ compCnt = 0) ∧
    (K3Delivered src dst s.history →
      sent ∧
      (∀ o ∈ s.pending, o.transfer ≠ k3Put src dst) ∧
      s.mem.cell (signalAt dst src) = .of .nat 11 ∧
      (∀ b : Fin 2, s.mem.cell (byteAt dst (src.val * 2 + b.val)) =
        init.cell (byteAt src (src.val * 2 + b.val))) ∧
      initCnt = 1 ∧ compCnt = 1)
  /-- Waiting CTA `entry` word equals 1 iff parent CTA fired `ctaEntry`, else 0. -/
  entryWord : ∀ (r : Fin 4),
    (s.mem.cell (perCta.entry (waitCtaId r))).readAs .nat =
      some (if 1 ≤ stepCount s (waitCta r) 2 then 1 else 0)
  /-- Waiting CTA `exit` word equals the count of lanes that fired `threadExit`. -/
  exitWord : ∀ (r : Fin 4),
    (s.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some (exitCount numThreads s r)
  /-- Every history occurrence is a well-formed K3 segment, emission, or delivery. -/
  histShape : ∀ (j : Nat) occ, s.history[j]? = some occ →
    (∃ a, occ = .segment a ∅ ∅ ∧ (k3Events numThreads a).isSome) ∨
    (∃ a evs idx ev, k3Events numThreads a = some evs ∧
      idx < evs.length ∧ evs[idx]? = some ev ∧ idx < stepCount s a evs.length ∧
      occ = .issued a ⟨a, ev, .noValue⟩) ∨
    (∃ (src dst : Fin 4) (start : Nat), src ≠ dst ∧
      occ = .delivered (senderCta src dst) (k3Put src dst) start)
  /-- Each K3 transfer delivers at most once in the history. -/
  delivUnique : ∀ (i : Nat) (j : Nat) (src dst : Fin 4) (s1 s2 : Nat),
    s.history[i]? = some (.delivered (senderCta src dst) (k3Put src dst) s1) →
    s.history[j]? = some (.delivered (senderCta src dst) (k3Put src dst) s2) →
    i = j
  /-- Every peer `EQ 11` wait occurs strictly after the matching delivery. -/
  pollAfterDeliv : ∀ (j : Nat) (dst src : Fin 4), src ≠ dst →
    s.history[j]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, k3Poll dst src, .noValue⟩) →
    ∃ (i : Nat) (start : Nat), i < j ∧
      s.history[i]? = some (.delivered (senderCta src dst) (k3Put src dst) start)
  /-- If peer lane `(dst, src)` has passed `k3Poll`, that poll is in the history. -/
  pollRecorded : ∀ (dst src : Fin 4), src ≠ dst →
    2 ≤ stepCount s (waitLane dst src.val) 3 →
    ∃ (j : Nat), s.history[j]? =
      some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, k3Poll dst src, .noValue⟩)
  /-- Every peer lane's `threadExit` occurs strictly after its `k3Poll`. -/
  lexitAfterPoll : ∀ (k : Nat) (dst src : Fin 4), src ≠ dst →
    s.history[k]? = some (.issued (waitLane dst src.val)
      ⟨waitLane dst src.val, threadExit perCta (waitCtaId dst), .noValue⟩) →
    ∃ (j : Nat), j < k ∧
      s.history[j]? = some (.issued (waitLane dst src.val)
        ⟨waitLane dst src.val, k3Poll dst src, .noValue⟩)
  /-- If lane `(r, t)` has passed `threadExit`, that exit is in the history. -/
  lexitRecorded : ∀ (r : Fin 4) (t : Nat), t < numThreads →
    k3LaneLen r t ≤ stepCount s (waitLane r t) (k3LaneLen r t) →
    ∃ (k : Nat), s.history[k]? =
      some (.issued (waitLane r t) ⟨waitLane r t, threadExit perCta (waitCtaId r), .noValue⟩)
  /-- Every waiting parent's `ctaExit` occurs strictly after every lane's `threadExit`. -/
  cexitAfterLexit : ∀ (m : Nat) (r : Fin 4),
    s.history[m]? = some (.issued (waitCta r)
      ⟨waitCta r, ctaExit perCta (waitCtaId r) 1 numThreads, .noValue⟩) →
    ∀ t < numThreads, ∃ (k : Nat), k < m ∧
      s.history[k]? = some (.issued (waitLane r t)
        ⟨waitLane r t, threadExit perCta (waitCtaId r), .noValue⟩)
  /-- If waiting parent `r` has passed `ctaExit`, that exit is in the history. -/
  cexitRecorded : ∀ (r : Fin 4),
    2 ≤ stepCount s (waitCta r) 2 →
    ∃ (m : Nat), s.history[m]? =
      some (.issued (waitCta r) ⟨waitCta r, ctaExit perCta (waitCtaId r) 1 numThreads, .noValue⟩)

/-! ### Helper lemmas for invariant preservation -/

private theorem k3Delivered_append {src dst : Fin 4} {h ext : History}
    (d : K3Delivered src dst h) : K3Delivered src dst (h ++ ext) := by
  obtain ⟨j, st, hj⟩ := d
  have hlt : j < h.length := (List.getElem?_eq_some_iff.mp hj).1
  exact ⟨j, st, by rw [List.getElem?_append_left hlt]; exact hj⟩

private theorem getElem?_append_single {α : Type} {xs : List α} {x y : α} {j : Nat}
    (h : (xs ++ [x])[j]? = some y) :
    (j < xs.length ∧ xs[j]? = some y) ∨ (j = xs.length ∧ y = x) := by
  by_cases hlt : j < xs.length
  · left; rw [List.getElem?_append_left hlt] at h; exact ⟨hlt, h⟩
  · right
    rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at h
    cases hj : j - xs.length with
    | zero =>
      rw [hj] at h; simp at h
      exact ⟨by omega, h.symm⟩
    | succ k =>
      rw [hj] at h; simp at h

private theorem not_delivered_append_other {src dst : Fin 4} {h : History} {occ : Occurrence}
    (hno : ¬ K3Delivered src dst h)
    (hne : ∀ st, occ ≠ .delivered (senderCta src dst) (k3Put src dst) st) :
    ¬ K3Delivered src dst (h ++ [occ]) := by
  rintro ⟨j, st, hj⟩
  rcases getElem?_append_single hj with ⟨_, hprev⟩ | ⟨_, heq⟩
  · exact hno ⟨j, st, hprev⟩
  · exact hne st heq.symm

private theorem stepCount_update_ne {s : Config Nat} {a b : Agent} {v : Option (Cursor Nat)} {L : Nat}
    (hne : b ≠ a) :
    stepCount { s with pc := Function.update s.pc a v } b L = stepCount s b L := by
  simp [stepCount, Function.update_of_ne hne]

private theorem trace_append_single (h : History) (occ : Occurrence) :
    (h ++ [occ]).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ ([occ].filterMap Occurrence.event?) :=
  List.filterMap_append

private theorem k3_init_inv (numThreads : Nat) (hT : 4 ≤ numThreads) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hinit : InitK3 init) :
    K3Inv numThreads init ((k3Launch numThreads reach w).initial init) := by
  refine ⟨?_, fun _ _ => rfl, by simp [Launch.initial], by simp [Launch.initial],
    ?_, ?_, ?_, by simp [Launch.initial], by simp [Launch.initial],
    by simp [Launch.initial], ?_, by simp [Launch.initial], ?_, by simp [Launch.initial], ?_⟩
  · intro a
    cases he : k3Events numThreads a with
    | none => simp [Launch.initial, k3Launch, he]
    | some evs => simp [Launch.initial, k3Launch, he]
  · intro src dst ne
    have hsc : stepCount ((k3Launch numThreads reach w).initial init) (senderCta src dst) 1 = 0 := by
      simp [stepCount, Launch.initial, k3Launch, k3Events_sender numThreads src dst ne]
    refine ⟨?_, ?_, ?_⟩
    · intro _
      exact ⟨by rintro ⟨j, st, hj⟩; simp [Launch.initial] at hj,
        by simp [Launch.initial], rfl, by simp [Launch.initial, Machine.trace],
        by simp [Launch.initial, Machine.trace]⟩
    · intro hs; simp [hsc] at hs
    · rintro ⟨j, st, hj⟩; simp [Launch.initial] at hj
  · intro r
    have hsc : stepCount ((k3Launch numThreads reach w).initial init) (waitCta r) 2 = 0 := by
      simp [stepCount, Launch.initial, k3Launch, k3Events_waitCta]
    rw [hsc]
    simpa [Launch.initial] using hinit.entries r
  · intro r
    have hcnt : exitCount numThreads ((k3Launch numThreads reach w).initial init) r = 0 := by
      unfold exitCount
      rw [List.countP_eq_zero]
      intro t ht
      have hlt : t < numThreads := List.mem_range.mp ht
      have hsc : stepCount ((k3Launch numThreads reach w).initial init) (waitLane r t) (k3LaneLen r t) = 0 := by
        simp [stepCount, Launch.initial, k3Launch, k3Events_waitLane numThreads r hlt]
      have hpos : 0 < k3LaneLen r t := by unfold k3LaneLen; split_ifs <;> omega
      simp [hsc]; omega
    rw [hcnt]
    simpa [Launch.initial] using hinit.exits r
  · intro dst src _ hge
    have ht : src.val < numThreads := lt_of_lt_of_le src.isLt hT
    have hsc : stepCount ((k3Launch numThreads reach w).initial init) (waitLane dst src.val) 3 = 0 := by
      simp [stepCount, Launch.initial, k3Launch, k3Events_waitLane numThreads dst ht]
    omega
  · intro r t ht hge
    have hsc : stepCount ((k3Launch numThreads reach w).initial init) (waitLane r t) (k3LaneLen r t) = 0 := by
      simp [stepCount, Launch.initial, k3Launch, k3Events_waitLane numThreads r ht]
    have hpos : 0 < k3LaneLen r t := by unfold k3LaneLen; split_ifs <;> omega
    omega
  · intro r hge
    have hsc : stepCount ((k3Launch numThreads reach w).initial init) (waitCta r) 2 = 0 := by
      simp [stepCount, Launch.initial, k3Launch, k3Events_waitCta]
    omega

/-! ### Disjointness of K3 actors and event classification -/

private theorem sender_ne_waitCta (src dst r : Fin 4) (ne : src ≠ dst) :
    senderCta src dst ≠ waitCta r := by
  intro h
  simp only [senderCta, waitCta, waitCtaId, Waiting.cta, Agent.cta.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true] at h
  exact ne (Fin.ext (h.1.trans h.2.symm))

private theorem sender_ne_waitLane (src dst r : Fin 4) (t : Nat) :
    senderCta src dst ≠ waitLane r t := by
  simp [senderCta, waitLane, Waiting.laneActor]

private theorem waitCta_ne_waitLane (r1 r2 : Fin 4) (t : Nat) :
    waitCta r1 ≠ waitLane r2 t := by
  simp [waitCta, waitLane, Waiting.laneActor]

private theorem sender_inj {s1 d1 s2 d2 : Fin 4} (h : senderCta s1 d1 = senderCta s2 d2) :
    s1 = s2 ∧ d1 = d2 := by
  simp only [senderCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

private theorem waitCta_inj {r1 r2 : Fin 4} (h : waitCta r1 = waitCta r2) : r1 = r2 := by
  simp only [waitCta, waitCtaId, Waiting.cta, Agent.cta.injEq, Cta.mk.injEq] at h
  exact Fin.ext h.1

private theorem waitLane_inj {r1 r2 : Fin 4} {t1 t2 : Nat}
    (h : waitLane r1 t1 = waitLane r2 t2) : r1 = r2 ∧ t1 = t2 := by
  simp only [waitLane, Waiting.laneActor, Waiting.cta, Agent.thread.injEq, Cta.mk.injEq] at h
  exact ⟨Fin.ext h.1.1, h.2.2⟩

/-- Classify any active agent in `k3Events numThreads`. -/
private inductive K3Role (numThreads : Nat) : Agent → List Event → Prop where
  | sender (src dst : Fin 4) (ne : src ≠ dst) :
      K3Role numThreads (senderCta src dst) [.initiate (k3Put src dst)]
  | parent (r : Fin 4) :
      K3Role numThreads (waitCta r) (k3ParentEvents numThreads r)
  | lane (r : Fin 4) (t : Nat) (ht : t < numThreads) :
      K3Role numThreads (waitLane r t) (k3LaneEvents r t)

private theorem k3Role_of_some {numThreads : Nat} {a : Agent} {evs : List Event}
    (h : k3Events numThreads a = some evs) : K3Role numThreads a evs := by
  cases a with
  | rank _ => simp [k3Events] at h
  | group _ _ => simp [k3Events] at h
  | cta c =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [k3Events] at h
    | cons pid rest =>
      cases rest with
      | cons _ _ => simp [k3Events] at h
      | nil =>
        simp only [k3Events] at h
        split at h
        · rename_i hr
          split at h
          · rename_i hp
            split at h
            · rename_i heq; subst pid; cases h
              exact K3Role.parent ⟨r, hr⟩
            · rename_i hne; cases h
              have ne : (⟨r, hr⟩ : Fin 4) ≠ ⟨pid, hp⟩ := fun e => hne (congrArg Fin.val e).symm
              exact K3Role.sender ⟨r, hr⟩ ⟨pid, hp⟩ ne
          · cases h
        · cases h
  | thread c g t =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [k3Events] at h
    | cons pid rest =>
      cases rest with
      | cons _ _ => simp [k3Events] at h
      | nil =>
        cases g with
        | succ _ => simp [k3Events] at h
        | zero =>
          simp only [k3Events] at h
          split at h
          · rename_i hr
            split at h
            · rename_i hpt
              rcases hpt with ⟨heq, ht⟩; subst pid; cases h
              exact K3Role.lane ⟨r, hr⟩ t ht
            · cases h
          · cases h

private theorem k3Events_len_eq {numThreads : Nat} {a : Agent} {evs : List Event}
    (h : k3Events numThreads a = some evs) :
    match a with
    | .cta ⟨r, [pid]⟩ => evs.length = if pid = r then 2 else 1
    | .thread ⟨r, [_]⟩ 0 t => ∃ hr : r < 4, evs.length = k3LaneLen ⟨r, hr⟩ t
    | _ => False := by
  cases k3Role_of_some h with
  | sender src dst ne =>
    have hne : dst.val ≠ src.val := fun e => ne (Fin.ext e.symm)
    simp [senderCta, hne]
  | parent r => simp [waitCta, waitCtaId, Waiting.cta, k3ParentEvents]
  | lane r t _ =>
    exact ⟨r.isLt, k3LaneEvents_length r t⟩

/-! ### Invariant preservation under `step` -/

private theorem history_getElem?_append_old {h : History} {occ x : Occurrence} {j : Nat}
    (hj : h[j]? = some x) : (h ++ [occ])[j]? = some x := by
  have hlt : j < h.length := (List.getElem?_eq_some_iff.mp hj).1
  rw [List.getElem?_append_left hlt]; exact hj

private theorem step_segment_inv {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K3Inv numThreads init s)
    {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    let nextCursor := (((k3Launch numThreads reach w).program a).next pc s.mem).cursor
    K3Inv numThreads init
      { s with
        history := s.history ++ [.segment a ∅ ∅]
        pc := Function.update s.pc a nextCursor } := by
  intro nextCursor
  let s' : Config Nat :=
    { s with
      history := s.history ++ [.segment a ∅ ∅]
      pc := Function.update s.pc a nextCursor }
  have haSome : ∃ evs, k3Events numThreads a = some evs := by
    have hsh := inv.pcShape a
    cases he : k3Events numThreads a with
    | none => rw [he] at hsh; rw [hsh] at atPC; cases atPC
    | some evs => exact ⟨evs, rfl⟩
  obtain ⟨evs, haEvs⟩ := haSome
  have hle : pc ≤ evs.length := by
    have hsh := inv.pcShape a; rw [haEvs, atPC] at hsh; exact hsh
  have hscEq : ∀ b L, (∀ evsB, k3Events numThreads b = some evsB → L = evsB.length) →
      stepCount s' b L = stepCount s b L := by
    intro b L hL
    by_cases hba : b = a
    · subst b
      have hLa : L = evs.length := hL evs haEvs
      simp only [stepCount, s', Function.update_self, nextCursor, k3Launch, haEvs, Option.bind_some]
      cases hget : evs[pc]? with
      | some ev =>
        simp [Next.cursor, atPC]
      | none =>
        have hge : evs.length ≤ pc := (List.getElem?_eq_none_iff.mp hget)
        have heq : pc = evs.length := by omega
        simp [Next.cursor, atPC, hLa, heq]
    · exact stepCount_update_ne hba
  have htr : s'.trace = s.trace := by
    simp [s', Machine.trace, Occurrence.event?]
  have hscSender : ∀ src dst : Fin 4, src ≠ dst →
      stepCount s' (senderCta src dst) 1 = stepCount s (senderCta src dst) 1 := by
    intro src dst ne
    exact hscEq _ 1 (fun evsB hB => by rw [k3Events_sender numThreads src dst ne] at hB; cases hB; rfl)
  have hscParent : ∀ r : Fin 4, stepCount s' (waitCta r) 2 = stepCount s (waitCta r) 2 := by
    intro r
    exact hscEq _ 2 (fun evsB hB => by rw [k3Events_waitCta] at hB; cases hB; rfl)
  have hscLane : ∀ (r : Fin 4) (t : Nat), t < numThreads →
      stepCount s' (waitLane r t) (k3LaneLen r t) = stepCount s (waitLane r t) (k3LaneLen r t) := by
    intro r t ht
    exact hscEq _ (k3LaneLen r t) (fun evsB hB => by
      rw [k3Events_waitLane numThreads r ht] at hB; cases hB; exact (k3LaneEvents_length r t).symm)
  have hscPeer : ∀ (dst src : Fin 4), src ≠ dst →
      stepCount s' (waitLane dst src.val) 3 = stepCount s (waitLane dst src.val) 3 := by
    intro dst src ne
    exact hscEq _ 3 (fun evsB hB => by
      by_cases ht : src.val < numThreads
      · rw [k3Events_waitLane numThreads dst ht] at hB
        cases hB
        have hne : src.val ≠ dst.val := fun e => ne (Fin.ext e)
        rw [k3LaneEvents_length]; simp [k3LaneLen, src.isLt, hne]
      · simp [k3Events, waitLane, Waiting.laneActor, Waiting.cta, dst.isLt, ht] at hB)
  have hexit : ∀ r : Fin 4, exitCount numThreads s' r = exitCount numThreads s r := by
    intro r
    apply countP_range_congr
    intro t ht
    rw [hscLane r t ht]
  refine ⟨?_, inv.frame, inv.pendingInfo, inv.pendingNodup, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro b
    by_cases hba : b = a
    · subst b
      rw [haEvs]
      simp only [Function.update_self]
      change match nextCursor with
        | none => True
        | some (.ready n) => n ≤ evs.length
        | some (.waiting e tail cont) =>
            tail = [] ∧ ∃ n < evs.length, ∃ ev,
              evs[n]? = some ev ∧ e = ⟨a, ev, .noValue⟩ ∧ cont = fun _ => n + 1
      simp only [nextCursor, k3Launch, haEvs, Option.bind_some]
      cases hget : evs[pc]? with
      | none => simp [Next.cursor]
      | some ev =>
        have hlt : pc < evs.length := (List.getElem?_eq_some_iff.mp hget).1
        dsimp only [Next.cursor]
        exact ⟨rfl, pc, hlt, ev, hget, rfl, rfl⟩
    · have hsh := inv.pcShape b
      simpa [s', Function.update_of_ne hba] using hsh
  · intro src dst ne
    obtain ⟨h0, h1, h2⟩ := inv.pairState src dst ne
    rw [hscSender src dst ne, htr]
    have hnd : ¬ K3Delivered src dst s.history → ¬ K3Delivered src dst s'.history :=
      fun h => not_delivered_append_other h (fun _ hc => by cases hc)
    have hdIff : K3Delivered src dst s'.history ↔ K3Delivered src dst s.history := by
      constructor
      · intro h
        by_contra hno
        exact hnd hno h
      · exact k3Delivered_append
    exact ⟨fun hs => let ⟨a1, a2, a3, a4, a5⟩ := h0 hs; ⟨hnd a1, a2, a3, a4, a5⟩,
      fun hs hd => h1 hs (fun h => hd (k3Delivered_append h)),
      fun hd => h2 (hdIff.mp hd)⟩
  · intro r; rw [hscParent r]; exact inv.entryWord r
  · intro r; rw [hexit r]; exact inv.exitWord r
  · intro j occ hj
    rcases getElem?_append_single hj with ⟨_, hold⟩ | ⟨_, rfl⟩
    · rcases inv.histShape j occ hold with hseg | ⟨b, evsB, idx, ev, hB, hlt, hget, hstep, rfl⟩ | hdel
      · exact Or.inl hseg
      · exact Or.inr (Or.inl ⟨b, evsB, idx, ev, hB, hlt, hget,
          by rw [hscEq b evsB.length (fun evs' h' => by rw [hB] at h'; cases h'; rfl)]; exact hstep, rfl⟩)
      · exact Or.inr (Or.inr hdel)
    · exact Or.inl ⟨a, rfl, by simp [haEvs]⟩
  · intro i j src dst s1 s2 hi hj
    rcases getElem?_append_single hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
    · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
      · exact inv.delivUnique i j src dst s1 s2 hi' hj'
      · cases hbad
    · cases hbad
  · intro j dst src ne hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
      exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro dst src ne hge
    rw [hscPeer dst src ne] at hge
    obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge
    exact ⟨j, history_getElem?_append_old hj⟩
  · intro k dst src ne hk
    rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
    · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
      exact ⟨j, hlt, history_getElem?_append_old hj⟩
    · cases hbad
  · intro r t ht hge
    rw [hscLane r t ht] at hge
    obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
    exact ⟨k, history_getElem?_append_old hk⟩
  · intro m r hm
    rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
    · intro t ht
      obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
      exact ⟨k, hlt, history_getElem?_append_old hk⟩
    · cases hbad
  · intro r hge
    rw [hscParent r] at hge
    obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
    exact ⟨m, history_getElem?_append_old hm⟩

private theorem k3Put_not_written_flag (src dst : Fin 4) (ne : src ≠ dst) :
    WrittenByK3 (signalAt dst src) := Or.inr (Or.inl ⟨dst, src, ne, rfl⟩)

private theorem k3Put_not_written_byte (src dst : Fin 4) (ne : src ≠ dst) (b : Fin 2) :
    WrittenByK3 (byteAt dst (src.val * 2 + b.val)) := Or.inl ⟨dst, src, b, ne, rfl⟩

private theorem step_deliver_inv {numThreads : Nat} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K3Inv numThreads init s)
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (queue : s.pending = pre ++ o :: post)
    (bound : o.transfer.completion = some b) :
    K3Inv numThreads init
      { s with
        mem := deliverMemory w s.toMachine o b old
        pending := pre ++ post
        history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have hoMem : o ∈ s.pending := by rw [queue]; simp
  obtain ⟨src, dst, ne, hown, htr, hvals⟩ := inv.pendingInfo o hoMem
  have hb : b = ⟨.word (signalAt dst src), .set, 11, .shmem .release⟩ := by
    rw [htr] at bound; simp [k3Put] at bound; exact bound.symm
  subst hb
  let s' : Config Nat :=
    { s with
      mem := deliverMemory w s.toMachine o ⟨.word (signalAt dst src), .set, 11, .shmem .release⟩ old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }
  have hcell : ∀ p, s'.mem.cell p =
      if p = signalAt dst src then .of .nat 11
      else if p = byteAt dst (src.val * 2 + 1) then init.cell (byteAt src (src.val * 2 + 1))
      else if p = byteAt dst (src.val * 2) then init.cell (byteAt src (src.val * 2))
      else s.mem.cell p := by
    intro p
    have hdiff : byteAt dst (src.val * 2 + 1) ≠ byteAt dst (src.val * 2) := by simp [byteAt]
    have hmem : s'.mem =
        w.put (w.put (w.put s.mem (byteAt dst (src.val * 2)) (init.cell (byteAt src (src.val * 2))))
          (byteAt dst (src.val * 2 + 1)) (init.cell (byteAt src (src.val * 2 + 1))))
          (signalAt dst src) (.of .nat 11) := by
      simp [s', deliverMemory, htr, hvals, k3Put, bumpMem, SignalOp.apply]
    rw [hmem]
    split_ifs with h1 h2 h3
    · subst p; exact w.read_same _ _ _
    · subst p; rw [w.read_other _ _ _ _ h1, w.read_same]
    · subst p; rw [w.read_other _ _ _ _ h1, w.read_other _ _ _ _ h2, w.read_same]
    · rw [w.read_other _ _ _ _ h1, w.read_other _ _ _ _ h2, w.read_other _ _ _ _ h3]
  have hkept : ∀ u ∈ pre ++ post, u ∈ s.pending := by
    intro u hu; rw [queue]; simp at hu ⊢; tauto
  have hnodup' : (pre ++ post).Pairwise (fun u v => u.transfer ≠ v.transfer) ∧
      ∀ u ∈ pre ++ post, u.transfer ≠ o.transfer := by
    have hp := inv.pendingNodup
    rw [queue, List.pairwise_append] at hp
    rcases hp with ⟨hpre, hcons, hcross⟩
    rcases List.pairwise_cons.mp hcons with ⟨hoPost, hpost⟩
    refine ⟨List.pairwise_append.mpr ⟨hpre, hpost, fun u hu v hv => hcross u hu v (List.mem_cons_of_mem _ hv)⟩, ?_⟩
    intro u hu
    rcases List.mem_append.mp hu with h1 | h2
    · exact hcross u h1 o (List.mem_cons_self ..)
    · exact Ne.symm (hoPost u h2)
  have hnotDelBefore : ¬ K3Delivered src dst s.history := by
    intro hd
    exact (inv.pairState src dst ne).2.2 hd |>.2.1 o hoMem htr
  have hsentBefore : 1 ≤ stepCount s (senderCta src dst) 1 := by
    by_contra hns
    exact (inv.pairState src dst ne).1 hns |>.2.1 o hoMem htr
  have htrace : s'.trace = s.trace ++ [(senderCta src dst, .complete (k3Put src dst))] := by
    simp [s', Machine.trace, hown, htr, Occurrence.event?]
  refine ⟨inv.pcShape, ?_, fun u hu => inv.pendingInfo u (hkept u hu), hnodup'.1,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro p hnw
    rw [hcell p]
    have h1 : p ≠ signalAt dst src := fun e => hnw (e ▸ k3Put_not_written_flag src dst ne)
    have h2 : p ≠ byteAt dst (src.val * 2 + 1) := fun e => hnw (e ▸ k3Put_not_written_byte src dst ne 1)
    have h3 : p ≠ byteAt dst (src.val * 2) := fun e => hnw (e ▸ k3Put_not_written_byte src dst ne 0)
    simp only [h1, h2, h3, ↓reduceIte]
    exact inv.frame p hnw
  · intro s'r d'r ne'
    obtain ⟨h0, h1, h2⟩ := inv.pairState s'r d'r ne'
    by_cases hsame : s'r = src ∧ d'r = dst
    · rcases hsame with ⟨hsEq, hdEq⟩
      subst s'r; subst d'r
      have hdelNow : K3Delivered src dst s'.history :=
        ⟨s.history.length, o.start, by simp [s', hown, htr]⟩
      obtain ⟨_, _, hinitCnt, hcompCnt⟩ := h1 hsentBefore hnotDelBefore
      refine ⟨fun hns => (hns hsentBefore).elim, fun _ hnd => (hnd hdelNow).elim, fun _ => ?_⟩
      refine ⟨hsentBefore, fun u hu => htr ▸ hnodup'.2 u hu, ?_, ?_, ?_, ?_⟩
      · rw [hcell]; simp
      · intro b
        fin_cases b
        · rw [hcell]; simp [byte_ne_flag, show byteAt dst (src.val * 2) ≠ byteAt dst (src.val * 2 + 1) by simp [byteAt]]
        · rw [hcell]; simp [byte_ne_flag]
      · rw [htrace, List.countP_append]; simpa using hinitCnt
      · rw [htrace, List.countP_append]; simpa using hcompCnt
    · have hnePut : k3Put src dst ≠ k3Put s'r d'r := fun e =>
        hsame (let ⟨h1, h2⟩ := k3Put_inj e; ⟨h1.symm, h2.symm⟩)
      have hneFlag : signalAt d'r s'r ≠ signalAt dst src := fun e =>
        hsame (let ⟨hd, hs⟩ := flag_pair_ne _ _ _ _ e; ⟨hs, hd⟩)
      have hneByte0 : signalAt d'r s'r ≠ byteAt dst (src.val * 2) := (byte_ne_flag _ _ _ _).symm
      have hneByte1 : signalAt d'r s'r ≠ byteAt dst (src.val * 2 + 1) := (byte_ne_flag _ _ _ _).symm
      have hflagSame : s'.mem.cell (signalAt d'r s'r) = s.mem.cell (signalAt d'r s'r) := by
        rw [hcell]; simp [hneFlag, hneByte0, hneByte1]
      have hbyteSame : ∀ b : Fin 2, s'.mem.cell (byteAt d'r (s'r.val * 2 + b.val)) =
          s.mem.cell (byteAt d'r (s'r.val * 2 + b.val)) := by
        intro b
        rw [hcell]
        have hf : byteAt d'r (s'r.val * 2 + b.val) ≠ signalAt dst src := byte_ne_flag _ _ _ _
        have hb1 : byteAt d'r (s'r.val * 2 + b.val) ≠ byteAt dst (src.val * 2 + 1) := fun e =>
          let ⟨hd, hs, _⟩ := byte_pair_ne s'r d'r src dst b 1 e; hsame ⟨hs, hd⟩
        have hb0 : byteAt d'r (s'r.val * 2 + b.val) ≠ byteAt dst (src.val * 2) := fun e =>
          let ⟨hd, hs, _⟩ := byte_pair_ne s'r d'r src dst b 0 (by simpa using e); hsame ⟨hs, hd⟩
        simp [hf, hb1, hb0]
      have hdelIff : K3Delivered s'r d'r s'.history ↔ K3Delivered s'r d'r s.history := by
        constructor
        · rintro ⟨j, st, hj⟩
          rcases getElem?_append_single hj with ⟨_, hold⟩ | ⟨_, heq⟩
          · exact ⟨j, st, hold⟩
          · rw [htr] at heq; injection heq with _ htrEq; exact (hnePut htrEq.symm).elim
        · exact k3Delivered_append
      have hinitEq : s'.trace.countP (fun x => decide (x.2 = .initiate (k3Put s'r d'r))) =
          s.trace.countP (fun x => decide (x.2 = .initiate (k3Put s'r d'r))) := by
        rw [htrace, List.countP_append]; simp
      have hcompEq : s'.trace.countP (fun x => decide (x.2 = .complete (k3Put s'r d'r))) =
          s.trace.countP (fun x => decide (x.2 = .complete (k3Put s'r d'r))) := by
        rw [htrace, List.countP_append]; simp [hnePut]
      refine ⟨?_, ?_, ?_⟩
      · intro hns
        obtain ⟨a1, a2, a3, a4, a5⟩ := h0 hns
        exact ⟨fun h => a1 (hdelIff.mp h), fun u hu => a2 u (hkept u hu),
          hflagSame.trans a3, hinitEq.trans a4, hcompEq.trans a5⟩
      · intro hs hnd
        obtain ⟨⟨u, hu, huTr⟩, a2, a3, a4⟩ := h1 hs (fun h => hnd (hdelIff.mpr h))
        have hu' : u ∈ pre ++ post := by
          rw [queue] at hu
          simp only [List.mem_append, List.mem_cons] at hu ⊢
          rcases hu with hpre | rfl | hpost
          · exact Or.inl hpre
          · exact (hnePut (htr.symm.trans huTr)).elim
          · exact Or.inr hpost
        exact ⟨⟨u, hu', huTr⟩, hflagSame.trans a2, hinitEq.trans a3, hcompEq.trans a4⟩
      · intro hd
        obtain ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdelIff.mp hd)
        exact ⟨a1, fun u hu => a2 u (hkept u hu), hflagSame.trans a3,
          fun b => (hbyteSame b).trans (a4 b), hinitEq.trans a5, hcompEq.trans a6⟩
  · intro r
    rw [hcell]; simp [(flag_ne_entry _ _ _).symm, (byte_ne_entry _ _ _).symm]
    exact inv.entryWord r
  · intro r
    rw [hcell]; simp [(flag_ne_exit _ _ _).symm, (byte_ne_exit _ _ _).symm]
    exact inv.exitWord r
  · intro j occ hj
    rcases getElem?_append_single hj with ⟨_, hold⟩ | ⟨_, rfl⟩
    · exact inv.histShape j occ hold
    · exact Or.inr (Or.inr ⟨src, dst, o.start, ne, by simp [hown, htr]⟩)
  · intro i j s1 d1 st1 st2 hi hj
    rcases getElem?_append_single hi with ⟨hlti, hi'⟩ | ⟨rfl, hiEq⟩
    · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, hjEq⟩
      · exact inv.delivUnique i j s1 d1 st1 st2 hi' hj'
      · rw [hown, htr] at hjEq
        injection hjEq with _ htrEq _
        obtain ⟨rfl, rfl⟩ := k3Put_inj htrEq
        exact (hnotDelBefore ⟨i, st1, hi'⟩).elim
    · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨heqj, _⟩
      · rw [hown, htr] at hiEq
        injection hiEq with _ htrEq _
        obtain ⟨rfl, rfl⟩ := k3Put_inj htrEq
        exact (hnotDelBefore ⟨j, st2, hj'⟩).elim
      · exact heqj.symm
  · intro j dst' src' ne' hj
    rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
    · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst' src' ne' hj'
      exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
    · cases hbad
  · intro dst' src' ne' hge
    obtain ⟨j, hj⟩ := inv.pollRecorded dst' src' ne' hge
    exact ⟨j, history_getElem?_append_old hj⟩
  · intro k dst' src' ne' hk
    rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
    · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst' src' ne' hk'
      exact ⟨j, hlt, history_getElem?_append_old hj⟩
    · cases hbad
  · intro r t ht hge
    obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
    exact ⟨k, history_getElem?_append_old hk⟩
  · intro m r hm
    rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
    · intro t ht
      obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
      exact ⟨k, hlt, history_getElem?_append_old hk⟩
    · cases hbad
  · intro r hge
    obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
    exact ⟨m, history_getElem?_append_old hm⟩

private theorem step_fire_inv {numThreads : Nat}
    {reach : ShmemReach} {w : CellWrites}
    {init : DistState} (hinit : InitK3 init) {s : Config Nat} (inv : K3Inv numThreads init s)
    {a : Agent} {h : Emission} {tail : List Emission} {k : List (Option MemCell) → Nat}
    {final : Machine} {values : List (Option MemCell)}
    (atPC : s.pc a = some (.waiting h tail k))
    (fires : FireGroup (k3Launch numThreads reach w) a s.toMachine (h :: tail) final values) :
    K3Inv numThreads init
      { mem := final.mem
        history := final.history
        pending := final.pending
        pc := Function.update s.pc a (some (.ready (k values))) } := by
  have haSome : ∃ evs, k3Events numThreads a = some evs := by
    have hsh := inv.pcShape a
    cases he : k3Events numThreads a with
    | none => rw [he] at hsh; rw [hsh] at atPC; cases atPC
    | some evs => exact ⟨evs, rfl⟩
  obtain ⟨evs, haEvs⟩ := haSome
  have hshA := inv.pcShape a
  rw [haEvs, atPC] at hshA
  obtain ⟨rfl, n, hnLt, ev, hevGet, rfl, rfl⟩ := hshA
  cases fires with
  | @cons _ _ m' p' v' _ _ _ _ _ _ fire tailFires =>
    cases tailFires
    let s' : Config Nat :=
      { mem := m'
        history := s.history ++ [.issued a ⟨a, ev, .noValue⟩]
        pending := p'
        pc := Function.update s.pc a (some (.ready (n + 1))) }
    change K3Inv numThreads init s'
    have hscA : ∀ L, stepCount s a L = n := fun L => by simp [stepCount, atPC]
    have hscA' : ∀ L, stepCount s' a L = n + 1 := fun L => by simp [stepCount, s']
    have hscOther : ∀ b L, b ≠ a → stepCount s' b L = stepCount s b L := fun b L hne =>
      stepCount_update_ne hne
    have hpcShape' : ∀ b,
        match k3Events numThreads b with
        | none => s'.pc b = none
        | some evsB =>
            match s'.pc b with
            | none => True
            | some (.ready m) => m ≤ evsB.length
            | some (.waiting e tail' cont) =>
                tail' = [] ∧ ∃ m < evsB.length, ∃ ev',
                  evsB[m]? = some ev' ∧ e = ⟨b, ev', .noValue⟩ ∧ cont = fun _ => m + 1 := by
      intro b
      by_cases hba : b = a
      · subst b; rw [haEvs]; simp only [s', Function.update_self]; omega
      · have hsh := inv.pcShape b; simpa [s', Function.update_of_ne hba] using hsh
    have hhistShape' : ∀ (j : Nat) occ, s'.history[j]? = some occ →
        (∃ b, occ = .segment b ∅ ∅ ∧ (k3Events numThreads b).isSome) ∨
        (∃ b evsB idx ev', k3Events numThreads b = some evsB ∧
          idx < evsB.length ∧ evsB[idx]? = some ev' ∧ idx < stepCount s' b evsB.length ∧
          occ = .issued b ⟨b, ev', .noValue⟩) ∨
        (∃ (src dst : Fin 4) (start : Nat), src ≠ dst ∧
          occ = .delivered (senderCta src dst) (k3Put src dst) start) := by
      intro j occ hj
      rcases getElem?_append_single hj with ⟨_, hold⟩ | ⟨_, rfl⟩
      · rcases inv.histShape j occ hold with hseg | ⟨b, evsB, idx, ev', hB, hlt, hget, hstep, rfl⟩ | hdel
        · exact Or.inl hseg
        · refine Or.inr (Or.inl ⟨b, evsB, idx, ev', hB, hlt, hget, ?_, rfl⟩)
          by_cases hba : b = a
          · subst b; rw [hscA'] ; rw [hscA] at hstep; omega
          · rw [hscOther b _ hba]; exact hstep
        · exact Or.inr (Or.inr hdel)
      · exact Or.inr (Or.inl ⟨a, evs, n, ev, haEvs, hnLt, hevGet, by rw [hscA']; omega, rfl⟩)
    have hdelivUnique' : ∀ (i : Nat) (j : Nat) (src dst : Fin 4) (s1 s2 : Nat),
        s'.history[i]? = some (.delivered (senderCta src dst) (k3Put src dst) s1) →
        s'.history[j]? = some (.delivered (senderCta src dst) (k3Put src dst) s2) →
        i = j := by
      intro i j src dst s1 s2 hi hj
      rcases getElem?_append_single hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
      · rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · exact inv.delivUnique i j src dst s1 s2 hi' hj'
        · cases hbad
      · cases hbad
    have hrole := k3Role_of_some haEvs
    cases hrole with
    | sender src0 dst0 ne0 =>
      have hn0 : n = 0 := by simp at hnLt; omega
      subst hn0
      simp at hevGet; subst hevGet
      cases fire with
      | initiate _ _ htrEq =>
        have hnsBefore : ¬ (1 ≤ stepCount s (senderCta src0 dst0) 1) := by rw [hscA]; omega
        obtain ⟨hnd0, hnp0, hfl0, hic0, hcc0⟩ := (inv.pairState src0 dst0 ne0).1 hnsBefore
        let oNew : Outstanding :=
          ⟨senderCta src0 dst0, k3Put src0 dst0, s.history.length,
            some ((k3Put src0 dst0).src.map s.mem.cell)⟩
        have hsnap : oNew.values =
            some [init.cell (byteAt src0 (src0.val * 2)), init.cell (byteAt src0 (src0.val * 2 + 1))] := by
          have hb0 : s.mem.cell (byteAt src0 (src0.val * 2)) = init.cell (byteAt src0 (src0.val * 2)) := by
            simpa using inv.frame _ (own_byte_not_written src0 0)
          have hb1 : s.mem.cell (byteAt src0 (src0.val * 2 + 1)) = init.cell (byteAt src0 (src0.val * 2 + 1)) := by
            simpa using inv.frame _ (own_byte_not_written src0 1)
          simp [oNew, k3Put, hb0, hb1]
        have htr' : s'.trace = s.trace ++ [(senderCta src0 dst0, .initiate (k3Put src0 dst0))] := by
          simp [s', Machine.trace, Occurrence.event?]
        refine ⟨hpcShape', inv.frame, ?_, ?_, ?_, ?_, ?_, hhistShape', hdelivUnique',
          ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro u hu
          rcases List.mem_cons.mp hu with rfl | hold
          · exact ⟨src0, dst0, ne0, rfl, rfl, hsnap⟩
          · exact inv.pendingInfo u hold
        · exact List.pairwise_cons.mpr ⟨fun u hu heq => hnp0 u hu heq.symm, inv.pendingNodup⟩
        · intro src dst ne
          obtain ⟨h0, h1, h2⟩ := inv.pairState src dst ne
          have hnd : ¬ K3Delivered src dst s.history → ¬ K3Delivered src dst s'.history :=
            fun h => not_delivered_append_other h (fun _ hc => by cases hc)
          have hdIff : K3Delivered src dst s'.history ↔ K3Delivered src dst s.history :=
            ⟨fun h => by by_contra hno; exact hnd hno h, k3Delivered_append⟩
          by_cases hsame : src = src0 ∧ dst = dst0
          · rcases hsame with ⟨rfl, rfl⟩
            have hscNow : 1 ≤ stepCount s' (senderCta src dst) 1 := by rw [hscA']
            refine ⟨fun h => (h hscNow).elim, fun _ _ => ?_, fun hd => (hnd0 (hdIff.mp hd)).elim⟩
            refine ⟨⟨oNew, List.mem_cons_self .., rfl⟩, hfl0, ?_, ?_⟩
            · rw [htr', List.countP_append]; simpa using hic0
            · rw [htr', List.countP_append]; simpa using hcc0
          · have hneAct : senderCta src dst ≠ senderCta src0 dst0 := fun e => hsame (sender_inj e)
            have hnePut : k3Put src0 dst0 ≠ k3Put src dst := fun e =>
              hsame (let ⟨h1, h2⟩ := k3Put_inj e; ⟨h1.symm, h2.symm⟩)
            rw [hscOther _ _ hneAct]
            have hicEq : s'.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) =
                s.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) := by
              rw [htr', List.countP_append]; simp [hnePut]
            have hccEq : s'.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) =
                s.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) := by
              rw [htr', List.countP_append]; simp
            refine ⟨fun hns => let ⟨a1, a2, a3, a4, a5⟩ := h0 hns;
              ⟨hnd a1, fun u hu => by
                rcases List.mem_cons.mp hu with rfl | hu'
                · exact hnePut
                · exact a2 u hu', a3, hicEq.trans a4, hccEq.trans a5⟩,
              fun hs hnd' => let ⟨⟨u, hu, huTr⟩, a2, a3, a4⟩ := h1 hs (fun h => hnd' (hdIff.mpr h));
                ⟨⟨u, List.mem_cons_of_mem _ hu, huTr⟩, a2, hicEq.trans a3, hccEq.trans a4⟩,
              fun hd => let ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd);
                ⟨a1, fun u hu => by
                  rcases List.mem_cons.mp hu with rfl | hu'
                  · exact hnePut
                  · exact a2 u hu', a3, a4, hicEq.trans a5, hccEq.trans a6⟩⟩
        · intro r; rw [hscOther _ _ (sender_ne_waitCta src0 dst0 r ne0).symm]; exact inv.entryWord r
        · intro r
          have hex : exitCount numThreads s' r = exitCount numThreads s r :=
            countP_range_congr _ _ _ (fun t _ => by rw [hscOther _ _ (sender_ne_waitLane src0 dst0 r t).symm])
          rw [hex]; exact inv.exitWord r
        · intro j dst src ne hj
          rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
          · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
            exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
          · injection hbad with h1; exact (sender_ne_waitLane src0 dst0 dst src.val h1.symm).elim
        · intro dst src ne hge
          rw [hscOther _ _ (sender_ne_waitLane src0 dst0 dst src.val).symm] at hge
          obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge
          exact ⟨j, history_getElem?_append_old hj⟩
        · intro k dst src ne hk
          rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
          · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
            exact ⟨j, hlt, history_getElem?_append_old hj⟩
          · injection hbad with h1; exact (sender_ne_waitLane src0 dst0 dst src.val h1.symm).elim
        · intro r t ht hge
          rw [hscOther _ _ (sender_ne_waitLane src0 dst0 r t).symm] at hge
          obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
          exact ⟨k, history_getElem?_append_old hk⟩
        · intro m r hm
          rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
          · intro t ht
            obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
            exact ⟨k, hlt, history_getElem?_append_old hk⟩
          · injection hbad with h1; exact (sender_ne_waitCta src0 dst0 r ne0 h1.symm).elim
        · intro r hge
          rw [hscOther _ _ (sender_ne_waitCta src0 dst0 r ne0).symm] at hge
          obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
          exact ⟨m, history_getElem?_append_old hm⟩
    | parent r0 =>
      have hnCases : n = 0 ∨ n = 1 := by simp [k3ParentEvents] at hnLt; omega
      rcases hnCases with rfl | rfl
      · -- n = 0: ctaEntry
        simp [k3ParentEvents] at hevGet; subst hevGet
        cases fire with
        | bump _ _ old hread =>
          have hsc0 : stepCount s (waitCta r0) 2 = 0 := hscA 2
          have hold0 : old = 0 := by
            have h1 := hread rfl
            have h2 := inv.entryWord r0
            rw [hsc0] at h2
            simp [Machine.count?] at h1
            exact (Option.some.inj (h1.symm.trans h2))
          subst hold0
          have hmCell : ∀ p, s'.mem.cell p =
              if p = perCta.entry (waitCtaId r0) then .of .nat 1 else s.mem.cell p := by
            intro p
            split_ifs with hp
            · subst p; simp [s', bumpMem, k3Launch, SignalOp.apply, w.read_same]
            · simp [s', bumpMem, k3Launch, w.read_other _ _ _ _ hp]
          have htr' : s'.trace = s.trace ++ [(waitCta r0, ctaEntry perCta (waitCtaId r0))] := by
            simp [s', Machine.trace, Occurrence.event?]
          refine ⟨hpcShape', ?_, inv.pendingInfo, inv.pendingNodup, ?_, ?_, ?_, hhistShape',
            hdelivUnique', ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro p hnw
            rw [hmCell p]
            have hne : p ≠ perCta.entry (waitCtaId r0) := fun e => hnw (Or.inr (Or.inr ⟨r0, Or.inl e⟩))
            simp [hne, inv.frame p hnw]
          · intro src dst ne
            rw [hscOther _ _ (sender_ne_waitCta src dst r0 ne)]
            have hnd : ¬ K3Delivered src dst s.history → ¬ K3Delivered src dst s'.history :=
              fun h => not_delivered_append_other h (fun _ hc => by cases hc)
            have hdIff : K3Delivered src dst s'.history ↔ K3Delivered src dst s.history :=
              ⟨fun h => by by_contra hno; exact hnd hno h, k3Delivered_append⟩
            have hfl : s'.mem.cell (signalAt dst src) = s.mem.cell (signalAt dst src) := by
              rw [hmCell]; simp [flag_ne_entry]
            have hby : ∀ b : Fin 2, s'.mem.cell (byteAt dst (src.val * 2 + b.val)) =
                s.mem.cell (byteAt dst (src.val * 2 + b.val)) := fun b => by
              rw [hmCell]; simp [byte_ne_entry]
            have hicEq : s'.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) =
                s.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) := by
              rw [htr', List.countP_append]; simp [ctaEntry]
            have hccEq : s'.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) =
                s.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) := by
              rw [htr', List.countP_append]; simp [ctaEntry]
            obtain ⟨h0, h1, h2⟩ := inv.pairState src dst ne
            exact ⟨fun hns => let ⟨a1, a2, a3, a4, a5⟩ := h0 hns;
                ⟨hnd a1, a2, hfl.trans a3, hicEq.trans a4, hccEq.trans a5⟩,
              fun hs hnd' => let ⟨a1, a2, a3, a4⟩ := h1 hs (fun h => hnd' (hdIff.mpr h));
                ⟨a1, hfl.trans a2, hicEq.trans a3, hccEq.trans a4⟩,
              fun hd => let ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd);
                ⟨a1, a2, hfl.trans a3, fun b => (hby b).trans (a4 b), hicEq.trans a5, hccEq.trans a6⟩⟩
          · intro r
            by_cases hr : r = r0
            · subst r; rw [hscA', hmCell]; simp only [↓reduceIte, le_refl]; rfl
            · rw [hscOther _ _ (fun e => hr (waitCta_inj e)), hmCell]
              have hne : perCta.entry (waitCtaId r) ≠ perCta.entry (waitCtaId r0) :=
                fun e => hr (entry_inj e)
              simp [hne, inv.entryWord r]
          · intro r
            have hex : exitCount numThreads s' r = exitCount numThreads s r :=
              countP_range_congr _ _ _ (fun t _ => by rw [hscOther _ _ (waitCta_ne_waitLane r0 r t).symm])
            rw [hex, hmCell]; simp [(entry_ne_exit r0 r).symm]; exact inv.exitWord r
          · intro j dst src ne hj
            rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (waitCta_ne_waitLane r0 dst src.val h1.symm).elim
          · intro dst src ne hge
            rw [hscOther _ _ (waitCta_ne_waitLane r0 dst src.val).symm] at hge
            obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge
            exact ⟨j, history_getElem?_append_old hj⟩
          · intro k dst src ne hk
            rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
            · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
              exact ⟨j, hlt, history_getElem?_append_old hj⟩
            · injection hbad with h1; exact (waitCta_ne_waitLane r0 dst src.val h1.symm).elim
          · intro r t ht hge
            rw [hscOther _ _ (waitCta_ne_waitLane r0 r t).symm] at hge
            obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
            exact ⟨k, history_getElem?_append_old hk⟩
          · intro m r hm
            rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
            · intro t ht
              obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
              exact ⟨k, hlt, history_getElem?_append_old hk⟩
            · injection hbad with _ hbad'
              injection hbad' with _ hbad''
              simp [ctaEntry, ctaExit] at hbad''
          · intro r hge
            by_cases hr : r = r0
            · subst r; rw [hscA'] at hge; omega
            · rw [hscOther _ _ (fun e => hr (waitCta_inj e))] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
              exact ⟨m, history_getElem?_append_old hm⟩
      · -- n = 1: ctaExit
        simp [k3ParentEvents] at hevGet; subst hevGet
        cases fire with
        | wait _ _ _ _ _ old hread henab =>
          have holdEq : old = exitCount numThreads s r0 := by
            have h2 := inv.exitWord r0
            simp [Machine.count?] at hread
            exact (Option.some.inj (hread.symm.trans h2))
          have hallLanes : ∀ t < numThreads,
              k3LaneLen r0 t ≤ stepCount s (waitLane r0 t) (k3LaneLen r0 t) := by
            have hge : numThreads ≤ exitCount numThreads s r0 := by
              change 1 * numThreads ≤ old at henab
              omega
            have hall := all_of_countP_range_ge numThreads _ hge
            intro t ht
            exact of_decide_eq_true (hall t ht)
          have htr' : s'.trace = s.trace ++ [(waitCta r0, ctaExit perCta (waitCtaId r0) 1 numThreads)] := by
            simp [s', Machine.trace, Occurrence.event?]
          refine ⟨hpcShape', inv.frame, inv.pendingInfo, inv.pendingNodup, ?_, ?_, ?_, hhistShape',
            hdelivUnique', ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro src dst ne
            rw [hscOther _ _ (sender_ne_waitCta src dst r0 ne)]
            have hnd : ¬ K3Delivered src dst s.history → ¬ K3Delivered src dst s'.history :=
              fun h => not_delivered_append_other h (fun _ hc => by cases hc)
            have hdIff : K3Delivered src dst s'.history ↔ K3Delivered src dst s.history :=
              ⟨fun h => by by_contra hno; exact hnd hno h, k3Delivered_append⟩
            have hicEq : s'.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) =
                s.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) := by
              rw [htr', List.countP_append]; simp [ctaExit]
            have hccEq : s'.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) =
                s.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) := by
              rw [htr', List.countP_append]; simp [ctaExit]
            obtain ⟨h0, h1, h2⟩ := inv.pairState src dst ne
            exact ⟨fun hns => let ⟨a1, a2, a3, a4, a5⟩ := h0 hns;
                ⟨hnd a1, a2, a3, hicEq.trans a4, hccEq.trans a5⟩,
              fun hs hnd' => let ⟨a1, a2, a3, a4⟩ := h1 hs (fun h => hnd' (hdIff.mpr h));
                ⟨a1, a2, hicEq.trans a3, hccEq.trans a4⟩,
              fun hd => let ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd);
                ⟨a1, a2, a3, a4, hicEq.trans a5, hccEq.trans a6⟩⟩
          · intro r
            by_cases hr : r = r0
            · subst r; have h2 := inv.entryWord r0; rw [hscA] at h2; rw [hscA']; simpa using h2
            · rw [hscOther _ _ (fun e => hr (waitCta_inj e))]; exact inv.entryWord r
          · intro r
            have hex : exitCount numThreads s' r = exitCount numThreads s r :=
              countP_range_congr _ _ _ (fun t _ => by rw [hscOther _ _ (waitCta_ne_waitLane r0 r t).symm])
            rw [hex]; exact inv.exitWord r
          · intro j dst src ne hj
            rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
              exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · injection hbad with h1; exact (waitCta_ne_waitLane r0 dst src.val h1.symm).elim
          · intro dst src ne hge
            rw [hscOther _ _ (waitCta_ne_waitLane r0 dst src.val).symm] at hge
            obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge
            exact ⟨j, history_getElem?_append_old hj⟩
          · intro k dst src ne hk
            rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
            · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
              exact ⟨j, hlt, history_getElem?_append_old hj⟩
            · injection hbad with h1; exact (waitCta_ne_waitLane r0 dst src.val h1.symm).elim
          · intro r t ht hge
            rw [hscOther _ _ (waitCta_ne_waitLane r0 r t).symm] at hge
            obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
            exact ⟨k, history_getElem?_append_old hk⟩
          · intro m r hm
            rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨rfl, heq⟩
            · intro t ht
              obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
              exact ⟨k, hlt, history_getElem?_append_old hk⟩
            · injection heq with h1
              have hr : r = r0 := waitCta_inj h1
              subst r
              intro t ht
              obtain ⟨k, hk⟩ := inv.lexitRecorded r0 t ht (hallLanes t ht)
              have hlt : k < s.history.length := (List.getElem?_eq_some_iff.mp hk).1
              exact ⟨k, hlt, history_getElem?_append_old hk⟩
          · intro r hge
            by_cases hr : r = r0
            · subst r
              exact ⟨s.history.length, by simp [s']⟩
            · rw [hscOther _ _ (fun e => hr (waitCta_inj e))] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
              exact ⟨m, history_getElem?_append_old hm⟩
    | lane r0 t0 ht0 =>
      -- Split on whether (r0, t0) is a peer lane (t0 < 4 ∧ t0 ≠ r0.val) or non-peer lane
      by_cases hpeer : t0 < 4 ∧ t0 ≠ r0.val
      · -- Peer lane: [threadEntry, k3Poll r0 ⟨t0, hpeer.1⟩, threadExit]
        have hlen3 : k3LaneLen r0 t0 = 3 := by simp [k3LaneLen, hpeer]
        have hevs3 : k3LaneEvents r0 t0 =
            [threadEntry perCta (waitCtaId r0) 1,
             k3Poll r0 ⟨t0, hpeer.1⟩,
             threadExit perCta (waitCtaId r0)] := by
          simp [k3LaneEvents, hpeer]
        rw [hevs3] at hnLt hevGet
        have hnCases : n = 0 ∨ n = 1 ∨ n = 2 := by simp at hnLt; omega
        rcases hnCases with rfl | rfl | rfl
        · -- n = 0: threadEntry
          simp at hevGet; subst hevGet
          cases fire with
          | wait _ _ _ _ _ _ _ _ =>
            have htr' : s'.trace = s.trace ++ [(waitLane r0 t0, threadEntry perCta (waitCtaId r0) 1)] := by
              simp [s', Machine.trace, Occurrence.event?]
            refine ⟨hpcShape', inv.frame, inv.pendingInfo, inv.pendingNodup, ?_, ?_, ?_, hhistShape',
              hdelivUnique', ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro src dst ne
              rw [hscOther _ _ (sender_ne_waitLane src dst r0 t0)]
              have hnd : ¬ K3Delivered src dst s.history → ¬ K3Delivered src dst s'.history :=
                fun h => not_delivered_append_other h (fun _ hc => by cases hc)
              have hdIff : K3Delivered src dst s'.history ↔ K3Delivered src dst s.history :=
                ⟨fun h => by by_contra hno; exact hnd hno h, k3Delivered_append⟩
              have hicEq : s'.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [threadEntry]
              have hccEq : s'.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [threadEntry]
              obtain ⟨h0, h1, h2⟩ := inv.pairState src dst ne
              exact ⟨fun hns => let ⟨a1, a2, a3, a4, a5⟩ := h0 hns;
                  ⟨hnd a1, a2, a3, hicEq.trans a4, hccEq.trans a5⟩,
                fun hs hnd' => let ⟨a1, a2, a3, a4⟩ := h1 hs (fun h => hnd' (hdIff.mpr h));
                  ⟨a1, a2, hicEq.trans a3, hccEq.trans a4⟩,
                fun hd => let ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd);
                  ⟨a1, a2, a3, a4, hicEq.trans a5, hccEq.trans a6⟩⟩
            · intro r; rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0)]; exact inv.entryWord r
            · intro r
              have hex : exitCount numThreads s' r = exitCount numThreads s r := by
                apply countP_range_congr
                intro t _
                by_cases hsame : r = r0 ∧ t = t0
                · rcases hsame with ⟨rfl, rfl⟩
                  rw [hscA, hscA', hlen3]; simp
                · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))]
              rw [hex]; exact inv.exitWord r
            · intro j dst src ne hj
              rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with _ hbad'; injection hbad' with _ hbad''
                simp [threadEntry, k3Poll] at hbad''
            · intro dst src ne hge
              by_cases hsame : dst = r0 ∧ src.val = t0
              · rcases hsame with ⟨rfl, hts⟩; rw [hts, hscA'] at hge; omega
              · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))] at hge
                obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge
                exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk
              rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection hbad with _ hbad'; injection hbad' with _ hbad''
                simp [threadEntry, threadExit] at hbad''
            · intro r t ht hge
              by_cases hsame : r = r0 ∧ t = t0
              · rcases hsame with ⟨rfl, rfl⟩; rw [hscA', hlen3] at hge; omega
              · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))] at hge
                obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
                exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm
              rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht
                obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (waitCta_ne_waitLane r r0 t0 h1).elim
            · intro r hge
              rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
              exact ⟨m, history_getElem?_append_old hm⟩
        · -- n = 1: k3Poll r0 ⟨t0, hpeer.1⟩
          simp at hevGet; subst hevGet
          cases fire with
          | wait _ _ _ _ _ old hread henab =>
            let src0 : Fin 4 := ⟨t0, hpeer.1⟩
            have hne0 : src0 ≠ r0 := fun e => hpeer.2 (congrArg Fin.val e)
            have hdel0 : K3Delivered src0 r0 s.history := by
              by_contra hnd
              have hfl : s.mem.cell (signalAt r0 src0) = init.cell (signalAt r0 src0) := by
                by_cases hs : 1 ≤ stepCount s (senderCta src0 r0) 1
                · exact (inv.pairState src0 r0 hne0).2.1 hs hnd |>.2.1
                · exact (inv.pairState src0 r0 hne0).1 hs |>.2.2.1
              obtain ⟨n0, hn0Read, hn0Ne⟩ := hinit.flags r0 src0 hne0
              simp [Machine.count?] at hread
              rw [hfl, hn0Read] at hread
              have holdEq : n0 = old := Option.some.inj hread
              change old = 11 at henab
              exact hn0Ne (holdEq.trans henab)
            have htr' : s'.trace = s.trace ++ [(waitLane r0 t0, k3Poll r0 src0)] := by
              simp [s', Machine.trace, Occurrence.event?, src0]
            refine ⟨hpcShape', inv.frame, inv.pendingInfo, inv.pendingNodup, ?_, ?_, ?_, hhistShape',
              hdelivUnique', ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro src dst ne
              rw [hscOther _ _ (sender_ne_waitLane src dst r0 t0)]
              have hnd : ¬ K3Delivered src dst s.history → ¬ K3Delivered src dst s'.history :=
                fun h => not_delivered_append_other h (fun _ hc => by cases hc)
              have hdIff : K3Delivered src dst s'.history ↔ K3Delivered src dst s.history :=
                ⟨fun h => by by_contra hno; exact hnd hno h, k3Delivered_append⟩
              have hicEq : s'.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [k3Poll]
              have hccEq : s'.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [k3Poll]
              obtain ⟨h0, h1, h2⟩ := inv.pairState src dst ne
              exact ⟨fun hns => let ⟨a1, a2, a3, a4, a5⟩ := h0 hns;
                  ⟨hnd a1, a2, a3, hicEq.trans a4, hccEq.trans a5⟩,
                fun hs hnd' => let ⟨a1, a2, a3, a4⟩ := h1 hs (fun h => hnd' (hdIff.mpr h));
                  ⟨a1, a2, hicEq.trans a3, hccEq.trans a4⟩,
                fun hd => let ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd);
                  ⟨a1, a2, a3, a4, hicEq.trans a5, hccEq.trans a6⟩⟩
            · intro r; rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0)]; exact inv.entryWord r
            · intro r
              have hex : exitCount numThreads s' r = exitCount numThreads s r := by
                apply countP_range_congr
                intro t _
                by_cases hsame : r = r0 ∧ t = t0
                · rcases hsame with ⟨rfl, rfl⟩
                  rw [hscA, hscA', hlen3]; simp
                · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))]
              rw [hex]; exact inv.exitWord r
            · intro j dst src ne hj
              rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨rfl, heq⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection heq with h1
                obtain ⟨hr, hts⟩ := waitLane_inj h1
                subst hr
                have hs : src = src0 := Fin.ext hts
                subst hs
                obtain ⟨i, st, hi⟩ := hdel0
                have hlt : i < s.history.length := (List.getElem?_eq_some_iff.mp hi).1
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
            · intro dst src ne hge
              by_cases hsame : dst = r0 ∧ src.val = t0
              · rcases hsame with ⟨rfl, hts⟩
                have hs : src = src0 := Fin.ext hts
                subst hs
                exact ⟨s.history.length, by simp [s', src0]⟩
              · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))] at hge
                obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge
                exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk
              rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection hbad with _ hbad'; injection hbad' with _ hbad''
                simp [k3Poll, threadExit] at hbad''
            · intro r t ht hge
              by_cases hsame : r = r0 ∧ t = t0
              · rcases hsame with ⟨rfl, rfl⟩; rw [hscA', hlen3] at hge; omega
              · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))] at hge
                obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
                exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm
              rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht
                obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (waitCta_ne_waitLane r r0 t0 h1).elim
            · intro r hge
              rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
              exact ⟨m, history_getElem?_append_old hm⟩
        · -- n = 2: threadExit (peer lane)
          simp at hevGet; subst hevGet
          cases fire with
          | bump _ _ old hread =>
            have holdEq : old = exitCount numThreads s r0 := by
              have h1 := hread rfl
              have h2 := inv.exitWord r0
              simp [Machine.count?] at h1
              exact Option.some.inj (h1.symm.trans h2)
            subst holdEq
            have hmCell : ∀ p, s'.mem.cell p =
                if p = perCta.exit (waitCtaId r0) then .of .nat (exitCount numThreads s r0 + 1)
                else s.mem.cell p := by
              intro p
              split_ifs with hp
              · subst p; simp [s', bumpMem, k3Launch, SignalOp.apply, w.read_same]
              · simp [s', bumpMem, k3Launch, w.read_other _ _ _ _ hp]
            have htr' : s'.trace = s.trace ++ [(waitLane r0 t0, threadExit perCta (waitCtaId r0))] := by
              simp [s', Machine.trace, Occurrence.event?]
            let src0 : Fin 4 := ⟨t0, hpeer.1⟩
            have hne0 : src0 ≠ r0 := fun e => hpeer.2 (congrArg Fin.val e)
            have hpollBefore : ∃ (j : Nat), s.history[j]? =
                some (.issued (waitLane r0 t0) ⟨waitLane r0 t0, k3Poll r0 src0, .noValue⟩) :=
              inv.pollRecorded r0 src0 hne0 (by rw [hscA])
            refine ⟨hpcShape', ?_, inv.pendingInfo, inv.pendingNodup, ?_, ?_, ?_, hhistShape',
              hdelivUnique', ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro p hnw
              rw [hmCell p]
              have hne : p ≠ perCta.exit (waitCtaId r0) := fun e => hnw (Or.inr (Or.inr ⟨r0, Or.inr e⟩))
              simp [hne, inv.frame p hnw]
            · intro src dst ne
              rw [hscOther _ _ (sender_ne_waitLane src dst r0 t0)]
              have hnd : ¬ K3Delivered src dst s.history → ¬ K3Delivered src dst s'.history :=
                fun h => not_delivered_append_other h (fun _ hc => by cases hc)
              have hdIff : K3Delivered src dst s'.history ↔ K3Delivered src dst s.history :=
                ⟨fun h => by by_contra hno; exact hnd hno h, k3Delivered_append⟩
              have hfl : s'.mem.cell (signalAt dst src) = s.mem.cell (signalAt dst src) := by
                rw [hmCell]; simp [flag_ne_exit]
              have hby : ∀ b : Fin 2, s'.mem.cell (byteAt dst (src.val * 2 + b.val)) =
                  s.mem.cell (byteAt dst (src.val * 2 + b.val)) := fun b => by
                rw [hmCell]; simp [byte_ne_exit]
              have hicEq : s'.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [threadExit]
              have hccEq : s'.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [threadExit]
              obtain ⟨h0, h1, h2⟩ := inv.pairState src dst ne
              exact ⟨fun hns => let ⟨a1, a2, a3, a4, a5⟩ := h0 hns;
                  ⟨hnd a1, a2, hfl.trans a3, hicEq.trans a4, hccEq.trans a5⟩,
                fun hs hnd' => let ⟨a1, a2, a3, a4⟩ := h1 hs (fun h => hnd' (hdIff.mpr h));
                  ⟨a1, hfl.trans a2, hicEq.trans a3, hccEq.trans a4⟩,
                fun hd => let ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd);
                  ⟨a1, a2, hfl.trans a3, fun b => (hby b).trans (a4 b), hicEq.trans a5, hccEq.trans a6⟩⟩
            · intro r
              rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0), hmCell]
              simp [entry_ne_exit]; exact inv.entryWord r
            · intro r
              by_cases hr : r = r0
              · subst r
                have hex : exitCount numThreads s' r0 = exitCount numThreads s r0 + 1 :=
                  countP_range_flip_true numThreads t0 ht0 _ _
                    (by rw [hscA, hlen3]; decide)
                    (by rw [hscA', hlen3]; decide)
                    (fun t _ hne => by rw [hscOther _ _ (fun e => hne (waitLane_inj e).2)])
                rw [hex, hmCell]; simp only [↓reduceIte]; rfl
              · have hex : exitCount numThreads s' r = exitCount numThreads s r :=
                  countP_range_congr _ _ _ (fun t _ => by rw [hscOther _ _ (fun e => hr (waitLane_inj e).1)])
                have hneEx : perCta.exit (waitCtaId r) ≠ perCta.exit (waitCtaId r0) :=
                  fun e => hr (exit_inj e)
                rw [hex, hmCell]; simp [hneEx, inv.exitWord r]
            · intro j dst src ne hj
              rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with _ hbad'; injection hbad' with _ hbad''
                simp [threadExit, k3Poll] at hbad''
            · intro dst src ne hge
              by_cases hsame : dst = r0 ∧ src.val = t0
              · rcases hsame with ⟨rfl, hts⟩
                have hs : src = src0 := Fin.ext hts; subst hs
                obtain ⟨j, hj⟩ := hpollBefore
                exact ⟨j, history_getElem?_append_old hj⟩
              · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))] at hge
                obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge
                exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk
              rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨rfl, heq⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection heq with h1
                obtain ⟨hr, hts⟩ := waitLane_inj h1
                subst hr
                have hs : src = src0 := Fin.ext hts; subst hs
                obtain ⟨j, hj⟩ := hpollBefore
                have hlt : j < s.history.length := (List.getElem?_eq_some_iff.mp hj).1
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
            · intro r t ht hge
              by_cases hsame : r = r0 ∧ t = t0
              · rcases hsame with ⟨rfl, rfl⟩
                exact ⟨s.history.length, by simp [s']⟩
              · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))] at hge
                obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
                exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm
              rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht
                obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (waitCta_ne_waitLane r r0 t0 h1).elim
            · intro r hge
              rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
              exact ⟨m, history_getElem?_append_old hm⟩
      · -- Non-peer lane: [threadEntry, threadExit]
        have hlen2 : k3LaneLen r0 t0 = 2 := by simp [k3LaneLen, hpeer]
        have hevs2 : k3LaneEvents r0 t0 =
            [threadEntry perCta (waitCtaId r0) 1,
             threadExit perCta (waitCtaId r0)] := by
          simp [k3LaneEvents, hpeer]
        rw [hevs2] at hnLt hevGet
        have hnePeer : ∀ (dst src : Fin 4), src ≠ dst → waitLane dst src.val ≠ waitLane r0 t0 := by
          intro dst src ne e
          obtain ⟨rfl, hts⟩ := waitLane_inj e
          exact hpeer ⟨hts ▸ src.isLt, fun eq => ne (Fin.ext (hts.trans eq))⟩
        have hnCases : n = 0 ∨ n = 1 := by simp at hnLt; omega
        rcases hnCases with rfl | rfl
        · -- n = 0: threadEntry (non-peer lane)
          simp at hevGet; subst hevGet
          cases fire with
          | wait _ _ _ _ _ _ _ _ =>
            have htr' : s'.trace = s.trace ++ [(waitLane r0 t0, threadEntry perCta (waitCtaId r0) 1)] := by
              simp [s', Machine.trace, Occurrence.event?]
            refine ⟨hpcShape', inv.frame, inv.pendingInfo, inv.pendingNodup, ?_, ?_, ?_, hhistShape',
              hdelivUnique', ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro src dst ne
              rw [hscOther _ _ (sender_ne_waitLane src dst r0 t0)]
              have hnd : ¬ K3Delivered src dst s.history → ¬ K3Delivered src dst s'.history :=
                fun h => not_delivered_append_other h (fun _ hc => by cases hc)
              have hdIff : K3Delivered src dst s'.history ↔ K3Delivered src dst s.history :=
                ⟨fun h => by by_contra hno; exact hnd hno h, k3Delivered_append⟩
              have hicEq : s'.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [threadEntry]
              have hccEq : s'.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [threadEntry]
              obtain ⟨h0, h1, h2⟩ := inv.pairState src dst ne
              exact ⟨fun hns => let ⟨a1, a2, a3, a4, a5⟩ := h0 hns;
                  ⟨hnd a1, a2, a3, hicEq.trans a4, hccEq.trans a5⟩,
                fun hs hnd' => let ⟨a1, a2, a3, a4⟩ := h1 hs (fun h => hnd' (hdIff.mpr h));
                  ⟨a1, a2, hicEq.trans a3, hccEq.trans a4⟩,
                fun hd => let ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd);
                  ⟨a1, a2, a3, a4, hicEq.trans a5, hccEq.trans a6⟩⟩
            · intro r; rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0)]; exact inv.entryWord r
            · intro r
              have hex : exitCount numThreads s' r = exitCount numThreads s r := by
                apply countP_range_congr
                intro t _
                by_cases hsame : r = r0 ∧ t = t0
                · rcases hsame with ⟨rfl, rfl⟩
                  rw [hscA, hscA', hlen2]; simp
                · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))]
              rw [hex]; exact inv.exitWord r
            · intro j dst src ne hj
              rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hnePeer dst src ne h1).elim
            · intro dst src ne hge
              rw [hscOther _ _ (hnePeer dst src ne)] at hge
              obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge
              exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk
              rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection hbad with h1; exact (hnePeer dst src ne h1).elim
            · intro r t ht hge
              by_cases hsame : r = r0 ∧ t = t0
              · rcases hsame with ⟨rfl, rfl⟩; rw [hscA', hlen2] at hge; omega
              · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))] at hge
                obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
                exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm
              rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht
                obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (waitCta_ne_waitLane r r0 t0 h1).elim
            · intro r hge
              rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
              exact ⟨m, history_getElem?_append_old hm⟩
        · -- n = 1: threadExit (non-peer lane)
          simp at hevGet; subst hevGet
          cases fire with
          | bump _ _ old hread =>
            have holdEq : old = exitCount numThreads s r0 := by
              have h1 := hread rfl
              have h2 := inv.exitWord r0
              simp [Machine.count?] at h1
              exact Option.some.inj (h1.symm.trans h2)
            subst holdEq
            have hmCell : ∀ p, s'.mem.cell p =
                if p = perCta.exit (waitCtaId r0) then .of .nat (exitCount numThreads s r0 + 1)
                else s.mem.cell p := by
              intro p
              split_ifs with hp
              · subst p; simp [s', bumpMem, k3Launch, SignalOp.apply, w.read_same]
              · simp [s', bumpMem, k3Launch, w.read_other _ _ _ _ hp]
            have htr' : s'.trace = s.trace ++ [(waitLane r0 t0, threadExit perCta (waitCtaId r0))] := by
              simp [s', Machine.trace, Occurrence.event?]
            refine ⟨hpcShape', ?_, inv.pendingInfo, inv.pendingNodup, ?_, ?_, ?_, hhistShape',
              hdelivUnique', ?_, ?_, ?_, ?_, ?_, ?_⟩
            · intro p hnw
              rw [hmCell p]
              have hne : p ≠ perCta.exit (waitCtaId r0) := fun e => hnw (Or.inr (Or.inr ⟨r0, Or.inr e⟩))
              simp [hne, inv.frame p hnw]
            · intro src dst ne
              rw [hscOther _ _ (sender_ne_waitLane src dst r0 t0)]
              have hnd : ¬ K3Delivered src dst s.history → ¬ K3Delivered src dst s'.history :=
                fun h => not_delivered_append_other h (fun _ hc => by cases hc)
              have hdIff : K3Delivered src dst s'.history ↔ K3Delivered src dst s.history :=
                ⟨fun h => by by_contra hno; exact hnd hno h, k3Delivered_append⟩
              have hfl : s'.mem.cell (signalAt dst src) = s.mem.cell (signalAt dst src) := by
                rw [hmCell]; simp [flag_ne_exit]
              have hby : ∀ b : Fin 2, s'.mem.cell (byteAt dst (src.val * 2 + b.val)) =
                  s.mem.cell (byteAt dst (src.val * 2 + b.val)) := fun b => by
                rw [hmCell]; simp [byte_ne_exit]
              have hicEq : s'.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .initiate (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [threadExit]
              have hccEq : s'.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) =
                  s.trace.countP (fun x => decide (x.2 = .complete (k3Put src dst))) := by
                rw [htr', List.countP_append]; simp [threadExit]
              obtain ⟨h0, h1, h2⟩ := inv.pairState src dst ne
              exact ⟨fun hns => let ⟨a1, a2, a3, a4, a5⟩ := h0 hns;
                  ⟨hnd a1, a2, hfl.trans a3, hicEq.trans a4, hccEq.trans a5⟩,
                fun hs hnd' => let ⟨a1, a2, a3, a4⟩ := h1 hs (fun h => hnd' (hdIff.mpr h));
                  ⟨a1, hfl.trans a2, hicEq.trans a3, hccEq.trans a4⟩,
                fun hd => let ⟨a1, a2, a3, a4, a5, a6⟩ := h2 (hdIff.mp hd);
                  ⟨a1, a2, hfl.trans a3, fun b => (hby b).trans (a4 b), hicEq.trans a5, hccEq.trans a6⟩⟩
            · intro r
              rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0), hmCell]
              simp [entry_ne_exit]; exact inv.entryWord r
            · intro r
              by_cases hr : r = r0
              · subst r
                have hex : exitCount numThreads s' r0 = exitCount numThreads s r0 + 1 :=
                  countP_range_flip_true numThreads t0 ht0 _ _
                    (by rw [hscA, hlen2]; decide)
                    (by rw [hscA', hlen2]; decide)
                    (fun t _ hne => by rw [hscOther _ _ (fun e => hne (waitLane_inj e).2)])
                rw [hex, hmCell]; simp only [↓reduceIte]; rfl
              · have hex : exitCount numThreads s' r = exitCount numThreads s r :=
                  countP_range_congr _ _ _ (fun t _ => by rw [hscOther _ _ (fun e => hr (waitLane_inj e).1)])
                have hneEx : perCta.exit (waitCtaId r) ≠ perCta.exit (waitCtaId r0) :=
                  fun e => hr (exit_inj e)
                rw [hex, hmCell]; simp [hneEx, inv.exitWord r]
            · intro j dst src ne hj
              rcases getElem?_append_single hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hlt, hi⟩ := inv.pollAfterDeliv j dst src ne hj'
                exact ⟨i, st, hlt, history_getElem?_append_old hi⟩
              · injection hbad with h1; exact (hnePeer dst src ne h1).elim
            · intro dst src ne hge
              rw [hscOther _ _ (hnePeer dst src ne)] at hge
              obtain ⟨j, hj⟩ := inv.pollRecorded dst src ne hge
              exact ⟨j, history_getElem?_append_old hj⟩
            · intro k dst src ne hk
              rcases getElem?_append_single hk with ⟨_, hk'⟩ | ⟨_, hbad⟩
              · obtain ⟨j, hlt, hj⟩ := inv.lexitAfterPoll k dst src ne hk'
                exact ⟨j, hlt, history_getElem?_append_old hj⟩
              · injection hbad with h1; exact (hnePeer dst src ne h1).elim
            · intro r t ht hge
              by_cases hsame : r = r0 ∧ t = t0
              · rcases hsame with ⟨rfl, rfl⟩
                exact ⟨s.history.length, by simp [s']⟩
              · rw [hscOther _ _ (fun e => hsame (waitLane_inj e))] at hge
                obtain ⟨k, hk⟩ := inv.lexitRecorded r t ht hge
                exact ⟨k, history_getElem?_append_old hk⟩
            · intro m r hm
              rcases getElem?_append_single hm with ⟨_, hm'⟩ | ⟨_, hbad⟩
              · intro t ht
                obtain ⟨k, hlt, hk⟩ := inv.cexitAfterLexit m r hm' t ht
                exact ⟨k, hlt, history_getElem?_append_old hk⟩
              · injection hbad with h1; exact (waitCta_ne_waitLane r r0 t0 h1).elim
            · intro r hge
              rw [hscOther _ _ (waitCta_ne_waitLane r r0 t0)] at hge
              obtain ⟨m, hm⟩ := inv.cexitRecorded r hge
              exact ⟨m, history_getElem?_append_old hm⟩

private theorem k3_step_inv {numThreads : Nat}
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK3 init)
    {s u : Config Nat} {c : Choice} (inv : K3Inv numThreads init s)
    (st : step (k3Launch numThreads reach w) s c u) : K3Inv numThreads init u := by
  cases st with
  | @segment a pc seg mem atPC code _ _ success =>
    subst seg
    change some s.mem = some mem at success
    cases success
    exact step_segment_inv inv atPC
  | @fire a h tail k final values atPC _ fires =>
    exact step_fire_inv hinit inv atPC fires
  | @deliver pre post o b old queue bound _ _ _ _ _ =>
    exact step_deliver_inv inv queue bound

private theorem k3_run_inv {numThreads : Nat} (hT : 4 ≤ numThreads)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK3 init)
    {sched : Schedule} {f : Config Nat}
    (run : Run (k3Launch numThreads reach w) ((k3Launch numThreads reach w).initial init) sched f) :
    K3Inv numThreads init f := by
  have go : ∀ {s u : Config Nat} {cs : Schedule},
      K3Inv numThreads init s → Run (k3Launch numThreads reach w) s cs u → K3Inv numThreads init u := by
    intro s u cs h r
    induction r with
    | nil => exact h
    | cons st _ ih => exact ih (k3_step_inv hinit h st)
  exact go (k3_init_inv numThreads hT reach w init hinit) run

/-! ### `SoundLaunch` -/

private theorem k3_history_owner_eq_program {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {s : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (k3Launch numThreads reach w) ((k3Launch numThreads reach w).initial s) sched f) :
    ∀ x ∈ f.history, ∀ a, x.program? = some a → x.owner = a := by
  have inv : ∀ {u v : Config Nat} {cs : Schedule},
      (∀ x ∈ u.history, ∀ a, x.program? = some a → x.owner = a) →
      (∀ b h t k, u.pc b = some (.waiting h t k) → h.actor = b ∧ t = []) →
      Run (k3Launch numThreads reach w) u cs v →
      (∀ x ∈ v.history, ∀ a, x.program? = some a → x.owner = a) ∧
      (∀ b h t k, v.pc b = some (.waiting h t k) → h.actor = b ∧ t = []) := by
    intro u v cs hh hpc r
    induction r with
    | nil => exact ⟨hh, hpc⟩
    | cons st _ ih =>
      cases st with
      | @segment b pc seg mem atPC _ _ _ _ =>
        apply ih
        · intro x hx a hp
          rcases List.mem_append.mp hx with old | hnew
          · exact hh x old a hp
          · simp at hnew; subst hnew; simp [Occurrence.program?, Occurrence.owner] at hp ⊢; exact hp
        · intro b' h' t' k' hwb
          by_cases hbb : b' = b
          · subst b'
            simp only [Function.update_self, k3Launch] at hwb
            cases hbind : (k3Events numThreads b).bind (·[pc]?) with
            | none => simp [hbind, Next.cursor] at hwb
            | some ev => simp [hbind, Next.cursor] at hwb; obtain ⟨rfl, rfl, rfl⟩ := hwb; exact ⟨rfl, rfl⟩
          · exact hpc b' h' t' k' (by simpa [Function.update_of_ne hbb] using hwb)
      | @fire b h t k final vs atPC _ fires =>
        obtain ⟨hact, rfl⟩ := hpc b h t k atPC
        cases fires with
        | cons _ _ _ _ tailFires =>
          cases tailFires
          apply ih
          · intro x hx a hp
            rcases List.mem_append.mp hx with old | hnew
            · exact hh x old a hp
            · simp at hnew; subst hnew; simp [Occurrence.program?, Occurrence.owner] at hp ⊢
              exact hp ▸ hact
          · intro b' h' t' k' hwb
            by_cases hbb : b' = b
            · subst b'; simp at hwb
            · exact hpc b' h' t' k' (by simpa [Function.update_of_ne hbb] using hwb)
      | deliver =>
        apply ih
        · intro x hx a hp
          rcases List.mem_append.mp hx with old | hnew
          · exact hh x old a hp
          · simp at hnew; subst hnew; simp [Occurrence.program?] at hp
        · exact hpc
  exact (inv (by simp [Launch.initial]) (fun b h t k hp => by
    cases hst : (k3Launch numThreads reach w).start b <;> simp [Launch.initial, hst] at hp) run).1

private theorem k3_no_barrier_events {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {s : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (k3Launch numThreads reach w) ((k3Launch numThreads reach w).initial s) sched f) :
    ∀ x ∈ f.trace, ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter ≠ c) ∧
      ∀ cmp n m, x.2 ≠ .wait c cmp n m := by
  have noBarEv : ∀ a evs, k3Events numThreads a = some evs → ∀ ev ∈ evs,
      (∀ c, c.IsBarrier →
        (∀ b, ev.bump? = some b → b.counter ≠ c) ∧
        ∀ cmp n m, ev ≠ .wait c cmp n m) ∧
      (∀ tr, ev = .initiate tr → ∀ bp, tr.completion = some bp → ¬ bp.counter.IsBarrier) := by
    intro a evs ha ev hev
    cases k3Role_of_some ha with
    | sender src dst _ =>
      simp at hev; subst hev
      refine ⟨fun _ _ => ⟨fun _ hb => (by cases hb), fun _ _ _ h => (by cases h)⟩, ?_⟩
      intro tr htr bp hbp
      cases htr; simp [k3Put] at hbp; subst hbp; simp [Counter.IsBarrier]
    | parent r =>
      simp [k3ParentEvents] at hev
      rcases hev with rfl | rfl
      · refine ⟨fun c hbar =>
          ⟨fun b hb => by simp [ctaEntry, Event.bump?] at hb; subst hb; intro he; subst he; exact hbar,
           fun _ _ _ h => by simp [ctaEntry] at h⟩,
          fun _ h => by simp [ctaEntry] at h⟩
      · refine ⟨fun c hbar =>
          ⟨fun b hb => by simp [ctaExit, Event.bump?] at hb,
           fun _ _ _ h => by simp [ctaExit] at h; rcases h with ⟨rfl, _⟩; exact hbar⟩,
          fun _ h => by simp [ctaExit] at h⟩
    | lane r t _ =>
      unfold k3LaneEvents at hev
      simp only [List.mem_append, List.mem_singleton] at hev
      rcases hev with (rfl | hmid) | rfl
      · refine ⟨fun c hbar =>
          ⟨fun b hb => by simp [threadEntry, Event.bump?] at hb,
           fun _ _ _ h => by simp [threadEntry] at h; rcases h with ⟨rfl, _⟩; exact hbar⟩,
          fun _ h => by simp [threadEntry] at h⟩
      · split at hmid
        · simp at hmid; subst hmid
          refine ⟨fun c hbar =>
            ⟨fun b hb => by simp [k3Poll, Event.bump?] at hb,
             fun _ _ _ h => by simp [k3Poll] at h; rcases h with ⟨rfl, _⟩; exact hbar⟩,
            fun _ h => by simp [k3Poll] at h⟩
        · simp at hmid
      · refine ⟨fun c hbar =>
          ⟨fun b hb => by simp [threadExit, Event.bump?] at hb; subst hb; intro he; subst he; exact hbar,
           fun _ _ _ h => by simp [threadExit] at h⟩,
          fun _ h => by simp [threadExit] at h⟩
  have inv : ∀ {u v : Config Nat} {cs : Schedule},
      (∀ x ∈ u.trace, ∀ c, c.IsBarrier →
        (∀ b, x.2.bump? = some b → b.counter ≠ c) ∧ ∀ cmp n m, x.2 ≠ .wait c cmp n m) →
      (∀ b h t k, u.pc b = some (.waiting h t k) →
        t = [] ∧
        (∀ c, c.IsBarrier →
          (∀ bp, h.event.bump? = some bp → bp.counter ≠ c) ∧ ∀ cmp n m, h.event ≠ .wait c cmp n m) ∧
        (∀ tr, h.event = .initiate tr → ∀ bp, tr.completion = some bp → ¬ bp.counter.IsBarrier)) →
      (∀ o ∈ u.pending, ∀ bp, o.transfer.completion = some bp → ¬ bp.counter.IsBarrier) →
      Run (k3Launch numThreads reach w) u cs v →
      (∀ x ∈ v.trace, ∀ c, c.IsBarrier →
        (∀ b, x.2.bump? = some b → b.counter ≠ c) ∧ ∀ cmp n m, x.2 ≠ .wait c cmp n m) := by
    intro u v cs htr hpc hpend r
    induction r with
    | nil => exact htr
    | cons st _ ih =>
      cases st with
      | @segment b pc seg mem atPC _ _ _ _ =>
        apply ih
        · simpa [Machine.trace, Occurrence.event?] using htr
        · intro b' h' t' k' hwb
          by_cases hbb : b' = b
          · subst b'
            simp only [Function.update_self, k3Launch] at hwb
            cases hE : k3Events numThreads b with
            | none => simp [hE, Next.cursor] at hwb
            | some evs =>
              rw [hE] at hwb
              cases hG : evs[pc]? with
              | none => simp [hG, Next.cursor] at hwb
              | some ev =>
                simp [hG, Next.cursor] at hwb
                obtain ⟨rfl, rfl, rfl⟩ := hwb
                obtain ⟨hb1, hb2⟩ := noBarEv b evs hE ev (List.mem_of_getElem? hG)
                exact ⟨rfl, hb1, hb2⟩
          · exact hpc b' h' t' k' (by simpa [Function.update_of_ne hbb] using hwb)
        · exact hpend
      | @fire b h t k final vs atPC _ fires =>
        obtain ⟨rfl, hbarH, hinitH⟩ := hpc b h t k atPC
        cases fires with
        | cons _ _ _ fire tailFires =>
          cases tailFires
          apply ih
          · intro x hx c hc
            simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
              Occurrence.event?, List.filterMap_nil, List.mem_append, List.mem_singleton] at hx
            rcases hx with old | rfl
            · exact htr x old c hc
            · exact hbarH c hc
          · intro b' h' t' k' hwb
            by_cases hbb : b' = b
            · subst b'; simp at hwb
            · exact hpc b' h' t' k' (by simpa [Function.update_of_ne hbb] using hwb)
          · intro o ho bp hbp
            cases fire with
            | initiate _ tr _ =>
              rcases List.mem_cons.mp ho with rfl | old
              · exact hinitH tr rfl bp hbp
              · exact hpend o old bp hbp
            | _ => exact hpend o ho bp hbp
      | @deliver pre post o bp old queue bound _ _ _ _ _ =>
        apply ih
        · intro x hx c hc
          simp only [Machine.trace, List.filterMap_append, List.filterMap_cons,
            Occurrence.event?, List.filterMap_nil, List.mem_append, List.mem_singleton] at hx
          rcases hx with old | rfl
          · exact htr x old c hc
          · refine ⟨fun b' hb' => ?_, fun _ _ _ heq => by cases heq⟩
            simp [Event.bump?] at hb'
            rw [bound] at hb'; cases hb'
            intro he; subst he
            exact hpend o (by rw [queue]; simp) bp bound hc
        · exact hpc
        · intro u hu; exact hpend u (by rw [queue]; simp at hu ⊢; tauto)
  exact inv (by simp [Launch.initial, Machine.trace]) (fun b h t k hp => by
    cases hst : (k3Launch numThreads reach w).start b <;> simp [Launch.initial, hst] at hp)
    (by simp [Launch.initial]) run

/-- `k3Launch` satisfies all seven `SoundLaunch` obligations. -/
theorem k3_soundLaunch (numThreads : Nat) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (k3Launch numThreads reach w) where
  localNext a _ _ _ _ _ := rfl
  footprints a _ :=
    ⟨fun _ _ h _ _ => by cases h; rfl,
     fun s _ h => by cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩,
     fun _ _ _ hloc => ⟨rfl, rfl, fun _ h => by cases h; exact ⟨_, rfl, fun _ hp => hp.elim, hloc⟩⟩⟩
  pidLength a c hstart hcta := by
    simp only [k3Launch] at hstart
    cases he : k3Events numThreads a with
    | none => simp [he] at hstart
    | some evs =>
      cases k3Role_of_some he with
      | sender src dst _ => simp [senderCta, Agent.cta?] at hcta; subst hcta; rfl
      | parent r => simp [waitCta, waitCtaId, Waiting.cta, Agent.cta?] at hcta; subst hcta; rfl
      | lane r t _ => simp [waitLane, Waiting.laneActor, Waiting.cta, Agent.cta?] at hcta; subst hcta; rfl
  groups a pc s h t k hnext := by
    simp only [k3Launch] at hnext
    cases hb : (k3Events numThreads a).bind (·[pc]?) with
    | none => simp [hb] at hnext
    | some ev =>
      simp [hb] at hnext
      obtain ⟨rfl, rfl, rfl⟩ := hnext
      refine ⟨Or.inl rfl, fun x hx => ?_⟩
      simp at hx; subst hx
      cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have hox := k3_history_owner_eq_program run x hx a hpx
    have hoy := k3_history_owner_eq_program run y hy a hpy
    rw [hox, hoy]
    left; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpx hpy := by
    have h1 := k3_history_owner_eq_program run x hx a hpx
    have h2 := k3_history_owner_eq_program run y hy b hpy
    rw [← h1, ← h2, hox, hoy]
  rosters s sched f run pre x post heq c hbar := by
    have hxMem : x ∈ f.trace := by rw [heq]; simp
    obtain ⟨hbump, hwait⟩ := k3_no_barrier_events run x hxMem c hbar
    exact ⟨fun b hb hc => (hbump b hb hc).elim,
      fun cmp n m _ hw _ => (hwait cmp n m hw).elim⟩

/-! ### `DRF` (race freedom on every reachable prefix) -/

private theorem k3_access_classify {numThreads : Nat} {init : DistState} {s : Config Nat}
    (inv : K3Inv numThreads init s) {j : Nat} {x : Occurrence}
    (hj : s.history[j]? = some x) {p : Addr} {k : AccessKind} {m : Mode}
    (hacc : x.access p k m) :
    (∃ (src dst : Fin 4) (b : Fin 2), src ≠ dst ∧
      p = byteAt src (src.val * 2 + b.val) ∧ k = .load ∧ m = .plain) ∨
    (∃ (src dst : Fin 4) (b : Fin 2) (start : Nat), src ≠ dst ∧
      p = byteAt dst (src.val * 2 + b.val) ∧ k = .store ∧ m = .plain ∧
      x = .delivered (senderCta src dst) (k3Put src dst) start) ∨
    (∃ (dst src : Fin 4) (o : MemOrder), src ≠ dst ∧ p = signalAt dst src ∧ m = .shmem o) ∨
    (∃ (r : Fin 4) (o : MemOrder),
      (p = perCta.entry (waitCtaId r) ∨ p = perCta.exit (waitCtaId r)) ∧
      m = .atomic .gpu o ∧ x.owner.rankOf = r.val) := by
  rcases inv.histShape j x hj with ⟨a, rfl, _⟩ | ⟨a, evs, idx, ev, hA, hlt, hget, _, rfl⟩ | ⟨src, dst, st, ne, rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · simp only [Occurrence.access] at hacc
    cases k3Role_of_some hA with
    | sender src dst ne =>
      have hidx : idx = 0 := by simp at hlt; omega
      subst hidx; simp at hget; subst hget
      simp [k3Put, Event.accesses] at hacc
      rcases hacc with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact Or.inl ⟨src, dst, 0, ne, rfl, rfl, rfl⟩
      · exact Or.inl ⟨src, dst, 1, ne, rfl, rfl, rfl⟩
    | parent r =>
      have hidx : idx = 0 ∨ idx = 1 := by simp [k3ParentEvents] at hlt; omega
      rcases hidx with rfl | rfl
      · simp [k3ParentEvents] at hget; subst hget
        simp [ctaEntry, Event.accesses, Bump.accesses] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact Or.inr (Or.inr (Or.inr ⟨r, .release, Or.inl rfl, rfl, rfl⟩))
      · simp [k3ParentEvents] at hget; subst hget
        simp [ctaExit, Event.accesses] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact Or.inr (Or.inr (Or.inr ⟨r, .acquire, Or.inr rfl, rfl, rfl⟩))
    | lane r t _ =>
      have hmem : ev ∈ k3LaneEvents r t := List.mem_of_getElem? hget
      unfold k3LaneEvents at hmem
      simp only [List.mem_append, List.mem_singleton] at hmem
      rcases hmem with (rfl | hmid) | rfl
      · simp [threadEntry, Event.accesses] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact Or.inr (Or.inr (Or.inr ⟨r, .acquire, Or.inl rfl, rfl, rfl⟩))
      · split at hmid
        · rename_i hp
          simp at hmid; subst hmid
          simp [k3Poll, Event.accesses] at hacc
          rcases hacc with ⟨rfl, rfl, rfl⟩
          have hne : (⟨t, hp.1⟩ : Fin 4) ≠ r := fun e => hp.2 (congrArg Fin.val e)
          exact Or.inr (Or.inr (Or.inl ⟨r, ⟨t, hp.1⟩, .acquire, hne, rfl, rfl⟩))
        · simp at hmid
      · simp [threadExit, Event.accesses, Bump.accesses] at hacc
        rcases hacc with ⟨rfl, rfl, rfl⟩
        exact Or.inr (Or.inr (Or.inr ⟨r, .release, Or.inr rfl, rfl, rfl⟩))
  · simp [Occurrence.access, Event.accesses, Bump.accesses, k3Put] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · exact Or.inr (Or.inl ⟨src, dst, 0, st, ne, rfl, rfl, rfl, rfl⟩)
    · exact Or.inr (Or.inl ⟨src, dst, 1, st, ne, rfl, rfl, rfl, rfl⟩)
    · exact Or.inr (Or.inr (Or.inl ⟨dst, src, .release, ne, rfl, rfl⟩))

/-- Every reachable schedule prefix of `k3Launch` is data-race-free. -/
theorem k3_drf (numThreads : Nat) (hT : 4 ≤ numThreads) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hinit : InitK3 init) :
    DRF (k3Launch numThreads reach w) init := by
  intro sched f run race
  have inv := k3_run_inv hT hinit run
  obtain ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hx, hy, hwr, hna, _⟩ := race
  have cx := k3_access_classify inv hi hx
  have cy := k3_access_classify inv hj hy
  rcases cx with
    ⟨s1, d1, b1, ne1, rfl, rfl, rfl⟩ |
    ⟨s1, d1, b1, st1, ne1, rfl, rfl, rfl, rfl⟩ |
    ⟨d1, s1, o1, ne1, rfl, rfl⟩ |
    ⟨r1, o1, hp1, rfl, hr1⟩
  · -- x is plain load of own byte s1
    rcases cy with
      ⟨_, _, _, _, _, rfl, _⟩ |
      ⟨s2, d2, b2, _, ne2, hpeq, _, _, _⟩ |
      ⟨_, _, _, _, hpeq, _⟩ |
      ⟨_, _, hp2, _, _⟩
    · simp [AccessKind.writes] at hwr
    · obtain ⟨hd, hs, _⟩ := byte_pair_ne s1 s1 s2 d2 b1 b2 hpeq
      exact ne2 (hs.symm.trans hd)
    · exact byte_ne_flag _ _ _ _ hpeq
    · rcases hp2 with hpeq | hpeq
      · exact byte_ne_entry _ _ _ hpeq
      · exact byte_ne_exit _ _ _ hpeq
  · -- x is plain store of remote byte (d1, s1)
    rcases cy with
      ⟨s2, d2, b2, _, hpeq, _, _⟩ |
      ⟨s2, d2, b2, st2, ne2, hpeq, _, _, rfl⟩ |
      ⟨_, _, _, _, hpeq, _⟩ |
      ⟨_, _, hp2, _, _⟩
    · obtain ⟨hd, hs, _⟩ := byte_pair_ne s1 d1 s2 s2 b1 b2 hpeq
      exact ne1 (hs.trans hd.symm)
    · obtain ⟨rfl, rfl, _⟩ := byte_pair_ne s1 d1 s2 d2 b1 b2 hpeq
      have heq := inv.delivUnique i j s1 d1 st1 st2 hi hj
      omega
    · exact byte_ne_flag _ _ _ _ hpeq
    · rcases hp2 with hpeq | hpeq
      · exact byte_ne_entry _ _ _ hpeq
      · exact byte_ne_exit _ _ _ hpeq
  · -- x is shmem access to flag
    rcases cy with
      ⟨_, _, _, _, hpeq, _, _⟩ |
      ⟨_, _, _, _, _, hpeq, _, _, _⟩ |
      ⟨_, _, o2, _, _, rfl⟩ |
      ⟨_, _, hp2, _, _⟩
    · exact byte_ne_flag _ _ _ _ hpeq.symm
    · exact byte_ne_flag _ _ _ _ hpeq.symm
    · exact hna trivial
    · rcases hp2 with hpeq | hpeq
      · exact flag_ne_entry _ _ _ hpeq
      · exact flag_ne_exit _ _ _ hpeq
  · -- x is atomic gpu access to perCta word of r1
    rcases cy with
      ⟨_, _, _, _, hpeq, _, _⟩ |
      ⟨_, _, _, _, _, hpeq, _, _, _⟩ |
      ⟨_, _, _, _, hpeq, _⟩ |
      ⟨r2, o2, hp2, rfl, hr2⟩
    · rcases hp1 with rfl | rfl
      · exact byte_ne_entry _ _ _ hpeq.symm
      · exact byte_ne_exit _ _ _ hpeq.symm
    · rcases hp1 with rfl | rfl
      · exact byte_ne_entry _ _ _ hpeq.symm
      · exact byte_ne_exit _ _ _ hpeq.symm
    · rcases hp1 with rfl | rfl
      · exact flag_ne_entry _ _ _ hpeq.symm
      · exact flag_ne_exit _ _ _ hpeq.symm
    · have hrEq : r1 = r2 := by
        rcases hp1 with rfl | rfl <;> rcases hp2 with hp2 | hp2
        · exact entry_inj hp2
        · exact (entry_ne_exit r1 r2 hp2).elim
        · exact (entry_ne_exit r2 r1 hp2.symm).elim
        · exact exit_inj hp2
      subst hrEq
      have hcov : Scope.gpu.covers x.owner y.owner := by
        simp [Scope.covers, hr1, hr2]
      exact hna ⟨hcov, hcov⟩

/-! ### `NoFault` (fault freedom on every reachable prefix) -/

private theorem k3_no_inFlight_nonRemote {numThreads : Nat} {init : DistState} {s : Config Nat}
    (inv : K3Inv numThreads init s) (p : Addr)
    (hnon : ∀ (src dst : Fin 4) (b : Fin 2), src ≠ dst → p ≠ byteAt dst (src.val * 2 + b.val)) :
    ¬ InFlight s.trace p := by
  rintro ⟨tr, hpos, hmem⟩
  have hzero : s.trace.countP (fun z => decide (z.2 = .initiate tr)) = 0 := by
    rw [List.countP_eq_zero]
    rintro ⟨a, ev⟩ htrMem
    simp only [decide_eq_true_eq]
    intro hev
    subst hev
    -- Find the history occurrence producing (a, .initiate tr)
    simp only [Machine.trace, List.mem_filterMap] at htrMem
    obtain ⟨occ, hoccMem, hoccEv⟩ := htrMem
    obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hoccMem
    rcases inv.histShape j occ hj with ⟨_, rfl, _⟩ | ⟨a', evs, idx, ev', hA, hlt, hget, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
    · simp [Occurrence.event?] at hoccEv
    · simp [Occurrence.event?] at hoccEv
      obtain ⟨_, rfl⟩ := hoccEv
      cases k3Role_of_some hA with
      | sender src dst ne =>
        have hidx : idx = 0 := by simp at hlt; omega
        subst hidx; simp at hget
        cases hget
        simp [k3Put] at hmem
        rcases hmem with rfl | rfl
        · exact hnon src dst 0 ne rfl
        · exact hnon src dst 1 ne rfl
      | parent r =>
        have hmemE : Event.initiate tr ∈ k3ParentEvents numThreads r :=
          List.mem_of_getElem? hget
        simp [k3ParentEvents, ctaEntry, ctaExit] at hmemE
      | lane r t _ =>
        have hmemE : Event.initiate tr ∈ k3LaneEvents r t := List.mem_of_getElem? hget
        unfold k3LaneEvents at hmemE
        simp only [List.mem_append, List.mem_singleton] at hmemE
        rcases hmemE with (h1 | hmid) | h2
        · simp [threadEntry] at h1
        · split at hmid
          · simp [k3Poll] at hmid
          · simp at hmid
        · simp [threadExit] at h2
    · simp [Occurrence.event?] at hoccEv
  simp [Transfer.pending, hzero] at hpos

private theorem k3_no_pendingFence {numThreads : Nat} {init : DistState} {s : Config Nat}
    {a : Agent} {evs : List Event}
    (inv : K3Inv numThreads init s) (hA : k3Events numThreads a = some evs)
    {x : Emission} (hx : x.event ∈ evs) :
    ¬ PendingFence s.toMachine x := by
  rintro (⟨_, _, i, mode, _, _, _, _, _, _, atFence, _⟩ | ⟨⟨_, _, harr⟩, _⟩)
  · obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp atFence
    rcases inv.histShape i occ hocc with ⟨_, rfl, _⟩ | ⟨a', evs', idx, ev', hA', _, hget, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
      obtain ⟨_, hfe⟩ := hev
      have hmemE : Event.fence (.shmem mode) ∈ evs' := hfe ▸ List.mem_of_getElem? hget
      cases k3Role_of_some hA' with
      | sender _ _ _ => simp at hmemE
      | parent _ => simp [k3ParentEvents, ctaEntry, ctaExit] at hmemE
      | lane _ _ _ =>
        unfold k3LaneEvents at hmemE
        simp only [List.mem_append, List.mem_singleton] at hmemE
        rcases hmemE with (h1 | hmid) | h2
        · simp [threadEntry] at h1
        · split at hmid
          · simp [k3Poll] at hmid
          · simp at hmid
        · simp [threadExit] at h2
    · simp [Occurrence.event?] at hev
  · -- M6 (#1228): no K3 event is a PE-barrier rendezvous arrival.
    rw [harr] at hx
    cases k3Role_of_some hA with
    | sender _ _ _ => simp at hx
    | parent _ => simp [k3ParentEvents, ctaEntry, ctaExit] at hx
    | lane _ _ _ =>
      unfold k3LaneEvents at hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with (h1 | hmid) | h2
      · simp [threadEntry] at h1
      · split at hmid
        · simp [k3Poll] at hmid
        · simp at hmid
      · simp [threadExit] at h2

private theorem k3_event_accessible {numThreads : Nat} {a : Agent} {evs : List Event}
    (hA : k3Events numThreads a = some evs) {ev : Event} (hev : ev ∈ evs) :
    ev.AccessibleBy (fun _ => Bool.true) a := by
  cases k3Role_of_some hA with
  | sender src dst _ =>
    simp at hev; subst hev
    intro k p m hp
    simp [k3Put, Event.accesses] at hp
    rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
  | parent r =>
    simp [k3ParentEvents] at hev
    rcases hev with rfl | rfl <;>
    · intro k p m hp
      simp [ctaEntry, ctaExit, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, trivial⟩
  | lane r t _ =>
    unfold k3LaneEvents at hev
    simp only [List.mem_append, List.mem_singleton] at hev
    rcases hev with (rfl | hmid) | rfl
    · intro k p m hp
      simp [threadEntry, Event.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, trivial⟩
    · split at hmid
      · simp at hmid; subst hmid
        intro k p m hp
        simp [k3Poll, Event.accesses] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩
        exact ⟨trivial, Or.inl rfl⟩
      · simp at hmid
    · intro k p m hp
      simp [threadExit, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, trivial⟩

private theorem k3_event_free {numThreads : Nat} {init : DistState} {s : Config Nat}
    (inv : K3Inv numThreads init s) {a : Agent} {evs : List Event}
    (hA : k3Events numThreads a = some evs) {ev : Event} (hev : ev ∈ evs) :
    ∀ k p m, (k, p, m) ∈ ev.accesses → ¬ InFlight s.trace p := by
  intro k p m hp
  apply k3_no_inFlight_nonRemote inv p
  cases k3Role_of_some hA with
  | sender src dst _ =>
    simp at hev; subst hev
    simp [k3Put, Event.accesses] at hp
    rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · intro s' d' b' ne' heq
      obtain ⟨hd, hs, _⟩ := byte_pair_ne src src s' d' 0 b' (by simpa using heq)
      exact ne' (hs.symm.trans hd)
    · intro s' d' b' ne' heq
      obtain ⟨hd, hs, _⟩ := byte_pair_ne src src s' d' 1 b' (by simpa using heq)
      exact ne' (hs.symm.trans hd)
  | parent r =>
    simp [k3ParentEvents] at hev
    rcases hev with rfl | rfl <;>
    · simp [ctaEntry, ctaExit, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      intro _ _ _ _ heq
      first | exact (byte_ne_entry _ _ _ heq.symm) | exact (byte_ne_exit _ _ _ heq.symm)
  | lane r t _ =>
    unfold k3LaneEvents at hev
    simp only [List.mem_append, List.mem_singleton] at hev
    rcases hev with (rfl | hmid) | rfl
    · simp [threadEntry, Event.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      intro _ _ _ _ heq; exact byte_ne_entry _ _ _ heq.symm
    · split at hmid
      · simp at hmid; subst hmid
        simp [k3Poll, Event.accesses] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩
        intro _ _ _ _ heq; exact byte_ne_flag _ _ _ _ heq.symm
      · simp at hmid
    · simp [threadExit, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩
      intro _ _ _ _ heq; exact byte_ne_exit _ _ _ heq.symm

/-- Every reachable configuration of `k3Launch` is fault-free. -/
theorem k3_noFault (numThreads : Nat) (hT : 4 ≤ numThreads) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hinit : InitK3 init) :
    ∀ sched f, Run (k3Launch numThreads reach w) ((k3Launch numThreads reach w).initial init) sched f →
      ¬ Fault (k3Launch numThreads reach w) f := by
  intro sched f run hfault
  have inv := k3_run_inv hT hinit run
  let l := k3Launch numThreads reach w
  rcases hfault with ⟨a, cursor, hatPC, hnostep, hnotBlocked⟩ | ⟨o, hoMem, hpf⟩
  · cases cursor with
    | ready pc =>
      exact hnostep ⟨_, step.segment (l := l) (s := f) (a := a) (pc := pc) (mem := f.mem)
        hatPC rfl rfl (by simp [l, k3Launch]) rfl⟩
    | waiting h tail cont =>
      have haSome : ∃ evs, k3Events numThreads a = some evs := by
        have hsh := inv.pcShape a
        cases he : k3Events numThreads a with
        | none => rw [he] at hsh; rw [hsh] at hatPC; cases hatPC
        | some evs => exact ⟨evs, rfl⟩
      obtain ⟨evs, hA⟩ := haSome
      have hshA := inv.pcShape a; rw [hA, hatPC] at hshA
      obtain ⟨rfl, n, hnLt, ev, hget, rfl, rfl⟩ := hshA
      have hevMem : ev ∈ evs := List.mem_of_getElem? hget
      have hacc : ev.AccessibleBy l.symm a := k3_event_accessible hA hevMem
      have hfree : ∀ k p m, (k, p, m) ∈ ev.accesses → ¬ InFlight f.trace p :=
        k3_event_free inv hA hevMem
      have hord : ¬ PendingFence f.toMachine ⟨a, ev, .noValue⟩ := k3_no_pendingFence inv hA hevMem
      have hown : a.within a := by cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
      have hblockedOfWait : ∀ (p : Addr) (cmp : Cmp) (target : Nat) (mode : Mode) (old : Nat),
          ev = .wait (.word p) cmp target mode →
          (f.mem.cell p).readAs .nat = some old → False := by
        intro p cmp target mode old hevEq hread
        by_cases henab : cmp.holds old target
        · exact hnostep ⟨_, step.fire hatPC (by simpa using hown)
            (.cons hacc hfree hord (hevEq ▸ Fire.wait a (.word p) cmp target mode old
              (by simpa [Machine.count?] using hread) henab) (.nil _))⟩
        · apply hnotBlocked
          refine ⟨by simpa using hown, [], ⟨a, ev, .noValue⟩, [], f.toMachine, [], rfl, .nil _, ?_⟩
          exact ⟨hacc, hfree, Or.inr ⟨.word p, cmp, target, mode, old, rfl, hevEq,
            by simpa [Machine.count?] using hread, henab⟩⟩
      cases k3Role_of_some hA with
      | sender src dst ne =>
        have hn0 : n = 0 := by simp at hnLt; omega
        subst hn0; simp at hget; subst hget
        exact hnostep ⟨_, step.fire hatPC (by simpa using hown)
          (.cons hacc hfree hord (Fire.initiate (senderCta src dst) (k3Put src dst) rfl) (.nil _))⟩
      | parent r =>
        have hnCases : n = 0 ∨ n = 1 := by simp [k3ParentEvents] at hnLt; omega
        rcases hnCases with rfl | rfl
        · simp [k3ParentEvents] at hget; subst hget
          have hread := inv.entryWord r
          exact hnostep ⟨_, step.fire hatPC (by simpa using hown)
            (.cons hacc hfree hord
              (Fire.bump (waitCta r) _ _ (fun _ => by simpa [Machine.count?, ctaEntry] using hread)) (.nil _))⟩
        · simp [k3ParentEvents] at hget; subst hget
          exact hblockedOfWait _ _ _ _ _ rfl (inv.exitWord r)
      | lane r t _ =>
        unfold k3LaneEvents at hget
        have hevM := List.mem_of_getElem? hget
        simp only [List.mem_append, List.mem_singleton] at hevM
        rcases hevM with (rfl | hmid) | rfl
        · exact hblockedOfWait _ _ _ _ _ rfl (inv.entryWord r)
        · split at hmid
          · rename_i hp
            simp at hmid; subst hmid
            let src : Fin 4 := ⟨t, hp.1⟩
            have hne : src ≠ r := fun e => hp.2 (congrArg Fin.val e)
            have hreadNat : ∃ old : Nat, (f.mem.cell (signalAt r src)).readAs .nat = some old := by
              by_cases hd : K3Delivered src r f.history
              · exact ⟨11, by rw [(inv.pairState src r hne).2.2 hd |>.2.2.1]; rfl⟩
              · obtain ⟨n0, hn0, _⟩ := hinit.flags r src hne
                by_cases hs : 1 ≤ stepCount f (senderCta src r) 1
                · exact ⟨n0, by rw [(inv.pairState src r hne).2.1 hs hd |>.2.1]; exact hn0⟩
                · exact ⟨n0, by rw [(inv.pairState src r hne).1 hs |>.2.2.1]; exact hn0⟩
            obtain ⟨old, hread⟩ := hreadNat
            exact hblockedOfWait _ _ _ _ old rfl hread
          · simp at hmid
        · have hread := inv.exitWord r
          exact hnostep ⟨_, step.fire hatPC (by simpa using hown)
            (.cons hacc hfree hord
              (Fire.bump (waitLane r t) _ _ (fun _ => by simpa [Machine.count?, threadExit] using hread)) (.nil _))⟩
  · -- PendingFault
    obtain ⟨src, dst, ne, hown, htr, _⟩ := inv.pendingInfo o hoMem
    rcases hpf with hacc | ⟨k, p, m, hp, hdead⟩ | ⟨b, hb, hadd, _⟩ | ⟨b, p, hb, hc, hdst⟩
    · apply hacc
      rw [hown, htr]
      intro k p m hp
      simp [k3Put, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;> exact ⟨trivial, Or.inr rfl⟩
    · rw [htr] at hp
      simp [k3Put, Event.accesses, Bump.accesses] at hp
      rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;> exact hdead trivial
    · rw [htr] at hb; simp [k3Put] at hb; subst hb; cases hadd
    · rw [htr] at hb hdst; simp [k3Put] at hb hdst; subst hb
      simp at hc; subst hc
      rcases hdst with h1 | h1 <;> exact byte_ne_flag _ _ _ _ h1.symm

/-! ### Global S7 allgather, frame, and delivery-to-wait-to-barrier HB on every completed run -/

/-- On every completed schedule of `k3Launch`, for every rank pair `src ≠ dst` and every
payload byte `b`, there are strictly ordered history indices for the sender's delivery,
receiver peer lane's `EQ 11`, receiver lane's `threadExit`, and receiver parent's `ctaExit`,
connected by signed `HB` edges on `byteAt dst (src * 2 + b)` (under BOTH `.global` and `.ownRank`). -/
def K3GlobalHB (numThreads : Nat) (reach : ShmemReach) (w : CellWrites) (h : History) : Prop :=
  ∀ (dst src : Fin 4), src ≠ dst →
    ∃ (iDeliv iPoll iLexit iCexit start : Nat),
      iDeliv < iPoll ∧ iPoll < iLexit ∧ iLexit < iCexit ∧
      h[iDeliv]? = some (.delivered (senderCta src dst) (k3Put src dst) start) ∧
      h[iPoll]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, k3Poll dst src, .noValue⟩) ∧
      h[iLexit]? = some (.issued (waitLane dst src.val) ⟨waitLane dst src.val, threadExit perCta (waitCtaId dst), .noValue⟩) ∧
      h[iCexit]? = some (.issued (waitCta dst) ⟨waitCta dst, ctaExit perCta (waitCtaId dst) 1 numThreads, .noValue⟩) ∧
      ∀ (b : Fin 2),
        HB (k3Launch numThreads reach w) h (byteAt dst (src.val * 2 + b.val)) iDeliv iPoll ∧
        HB (k3Launch numThreads reach w) h (byteAt dst (src.val * 2 + b.val)) iDeliv iCexit

/-- Full K3 postcondition on every completed schedule:
1. Global S7 allgather output across ALL 4 ranks × ALL 4 segments × ALL 2 bytes (`Result x f.mem`);
2. Every peer flag slot set to 11;
3. Every waiting CTA's A14 entry (`1`) and exit (`numThreads`) completed;
4. Global frame: every cell outside `WrittenByK3` retains `init.cell p`;
5. Global HB chain from every sender delivery through peer `EQ 11` and lane exit to CTA exit. -/
theorem k3_all_completed (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hinit : InitK3 init)
    (x : Fin 4 → Fin 2 → Byte) (inputs : Inputs x init)
    {sched : Schedule} {f : Config Nat}
    (run : Run (k3Launch numThreads reach w) ((k3Launch numThreads reach w).initial init) sched f)
    (done_ : Complete f) :
    Result x f.mem ∧
    (∀ (dst src : Fin 4), src ≠ dst → f.mem.cell (signalAt dst src) = .of .nat 11) ∧
    (∀ (r : Fin 4), (f.mem.cell (perCta.entry (waitCtaId r))).readAs .nat = some 1 ∧
      (f.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some numThreads) ∧
    (∀ p, ¬ WrittenByK3 p → f.mem.cell p = init.cell p) ∧
    K3GlobalHB numThreads reach w f.history := by
  have inv := k3_run_inv hT hinit run
  have allDelivered : ∀ (src dst : Fin 4), src ≠ dst → K3Delivered src dst f.history := by
    intro src dst ne
    by_contra hnd
    have hsent : 1 ≤ stepCount f (senderCta src dst) 1 := by
      simp [stepCount, done_.1 (senderCta src dst)]
    obtain ⟨⟨o, hoMem, hoTr⟩, _⟩ := (inv.pairState src dst ne).2.1 hsent hnd
    have hunb := done_.2 o hoMem
    rw [hoTr] at hunb; simp [k3Put] at hunb
  refine ⟨?_, ?_, ?_, inv.frame, ?_⟩
  · apply result_of_cells
    intro dst src b
    by_cases heq : src = dst
    · subst heq
      exact (inv.frame _ (own_byte_not_written src b)).trans (inputs src b)
    · exact ((inv.pairState src dst heq).2.2 (allDelivered src dst heq) |>.2.2.2.1 b).trans (inputs src b)
  · intro dst src ne
    exact (inv.pairState src dst ne).2.2 (allDelivered src dst ne) |>.2.2.1
  · intro r
    have hscP : stepCount f (waitCta r) 2 = 2 := by simp [stepCount, done_.1 (waitCta r)]
    have hcnt : exitCount numThreads f r = numThreads := by
      apply countP_range_eq_of_all
      intro t _
      simp [stepCount, done_.1 (waitLane r t)]
    exact ⟨by simpa [hscP] using inv.entryWord r, by simpa [hcnt] using inv.exitWord r⟩
  · -- K3GlobalHB
    intro dst src ne
    have hscP : 2 ≤ stepCount f (waitCta dst) 2 := by simp [stepCount, done_.1 (waitCta dst)]
    obtain ⟨iCexit, hCexit⟩ := inv.cexitRecorded dst hscP
    have hsrcLt : src.val < numThreads := lt_of_lt_of_le src.isLt hT
    obtain ⟨iLexit, hLltC, hLexit⟩ := inv.cexitAfterLexit iCexit dst hCexit src.val hsrcLt
    obtain ⟨iPoll, hPltL, hPoll⟩ := inv.lexitAfterPoll iLexit dst src ne hLexit
    obtain ⟨iDeliv, start, hDltP, hDeliv⟩ := inv.pollAfterDeliv iPoll dst src ne hPoll
    refine ⟨iDeliv, iPoll, iLexit, iCexit, start, hDltP, hPltL, hLltC, hDeliv, hPoll, hLexit, hCexit, ?_⟩
    intro b
    let p := byteAt dst (src.val * 2 + b.val)
    -- Edge 1: iDeliv → iPoll via ReadsFrom + SyncEdge on signalAt dst src
    have hRF1 : ReadsFrom f.history iDeliv iPoll (.word (signalAt dst src)) := by
      refine ⟨hDltP, ?_, by simp [Counter.IsBarrier]⟩
      intro k occ hlt1 _ hk kAcc mAcc hacc hwr
      rcases inv.histShape k occ hk with ⟨_, rfl, _⟩ | ⟨a', evs, idx, ev', hA, _, hget, _, rfl⟩ | ⟨s'', d'', st'', _, rfl⟩
      · cases kAcc <;> cases mAcc <;> simp [Occurrence.access] at hacc
      · simp only [Occurrence.access] at hacc
        cases k3Role_of_some hA with
        | sender _ _ _ =>
          have hmemE := List.mem_of_getElem? hget; simp at hmemE; subst hmemE
          simp [k3Put, Event.accesses] at hacc
          rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ <;> exact (byte_ne_flag _ _ _ _ he.symm).elim
        | parent _ =>
          have hmemE := List.mem_of_getElem? hget
          simp [k3ParentEvents] at hmemE
          rcases hmemE with rfl | rfl <;>
            simp [ctaEntry, ctaExit, Event.accesses, Bump.accesses, flag_ne_entry, flag_ne_exit] at hacc
        | lane r' t' _ =>
          have hmemE := List.mem_of_getElem? hget
          unfold k3LaneEvents at hmemE
          simp only [List.mem_append, List.mem_singleton] at hmemE
          rcases hmemE with (rfl | hmid) | rfl
          · simp [threadEntry, Event.accesses, flag_ne_entry] at hacc
          · split at hmid
            · simp at hmid; subst hmid
              simp [k3Poll, Event.accesses] at hacc
              rw [hacc.1] at hwr; simp [AccessKind.writes] at hwr
            · simp at hmid
          · simp [threadExit, Event.accesses, Bump.accesses, flag_ne_exit] at hacc
      · simp [Occurrence.access, Event.accesses, Bump.accesses, k3Put] at hacc
        rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩
        · exact (byte_ne_flag _ _ _ _ he.symm).elim
        · exact (byte_ne_flag _ _ _ _ he.symm).elim
        · obtain ⟨rfl, rfl⟩ := flag_pair_ne _ _ _ _ he
          have heq := inv.delivUnique iDeliv k src dst start st'' hDeliv hk
          omega
    have hSync1 : SyncEdge reach p
        (senderCta src dst, Event.complete (k3Put src dst))
        (waitLane dst src.val, k3Poll dst src) := by
      refine ⟨.word (signalAt dst src), .shmem .release, .shmem .acquire, ?_, ?_, ?_⟩
      · simp [Event.releaseOf?, k3Put]
      · simp [Event.acquireOf?, k3Poll]
      · refine ⟨rfl, rfl, Or.inr ?_⟩
        simp [p, byteAt, waitLane, Waiting.laneActor, Waiting.cta, Agent.rankOf]
    have hbDP : HB (k3Launch numThreads reach w) f.history p iDeliv iPoll :=
      SyncEdge.hb_of_readsFrom (m := .shmem .release) hSync1
        (by rw [hDeliv]; rfl) (by rw [hPoll]; rfl)
        (by simp [Event.releaseOf?, k3Put]) hRF1
    -- Edge 2: iPoll → iLexit via program order on waitLane dst src
    have hbPL : HB (k3Launch numThreads reach w) f.history p iPoll iLexit :=
      .single ⟨_, _, hPoll, hLexit, hPltL, Or.inl ⟨waitLane dst src.val, rfl, rfl⟩⟩
    -- Edge 3: iLexit → iCexit via ReadsFrom + SyncEdge on perCta.exit (waitCtaId dst)
    have hRF2 : ReadsFrom f.history iLexit iCexit (.word (perCta.exit (waitCtaId dst))) := by
      refine ⟨hLltC, ?_, by simp [Counter.IsBarrier]⟩
      intro k occ _ _ hk kAcc mAcc hacc hwr
      rcases inv.histShape k occ hk with ⟨_, rfl, _⟩ | ⟨a', evs, idx, ev', hA, _, hget, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
      · cases kAcc <;> cases mAcc <;> simp [Occurrence.access] at hacc
      · simp only [Occurrence.access] at hacc
        cases k3Role_of_some hA with
        | sender _ _ _ =>
          have hmemE := List.mem_of_getElem? hget; simp at hmemE; subst hmemE
          simp [k3Put, Event.accesses] at hacc
          rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ <;> exact (byte_ne_exit _ _ _ he.symm).elim
        | parent r' =>
          have hmemE := List.mem_of_getElem? hget
          simp [k3ParentEvents] at hmemE
          rcases hmemE with rfl | rfl
          · simp [ctaEntry, Event.accesses, Bump.accesses] at hacc
            exact (entry_ne_exit r' dst hacc.2.1.symm).elim
          · simp [ctaExit, Event.accesses] at hacc
            rw [hacc.1] at hwr; simp [AccessKind.writes] at hwr
        | lane r' t' _ =>
          have hmemE := List.mem_of_getElem? hget
          unfold k3LaneEvents at hmemE
          simp only [List.mem_append, List.mem_singleton] at hmemE
          rcases hmemE with (rfl | hmid) | rfl
          · simp [threadEntry, Event.accesses] at hacc
            exact (entry_ne_exit r' dst hacc.2.1.symm).elim
          · split at hmid
            · simp at hmid; subst hmid
              simp [k3Poll, Event.accesses] at hacc
              exact (flag_ne_exit _ _ _ hacc.2.1.symm).elim
            · simp at hmid
          · simp [threadExit, Event.accesses, Bump.accesses] at hacc
            exact ⟨hacc.1, .gpu, .release, hacc.2.2⟩
      · simp [Occurrence.access, Event.accesses, Bump.accesses, k3Put] at hacc
        rcases hacc with ⟨_, he, _⟩ | ⟨_, he, _⟩ | ⟨_, he, _⟩
        · exact (byte_ne_exit _ _ _ he.symm).elim
        · exact (byte_ne_exit _ _ _ he.symm).elim
        · exact (flag_ne_exit _ _ _ he.symm).elim
    have hSync2 : SyncEdge reach p
        (waitLane dst src.val, threadExit perCta (waitCtaId dst))
        (waitCta dst, ctaExit perCta (waitCtaId dst) 1 numThreads) := by
      refine ⟨.word (perCta.exit (waitCtaId dst)), .atomic .gpu .release, .atomic .gpu .acquire,
        ?_, ?_, ?_⟩
      · simp [Event.releaseOf?, threadExit]
      · simp [Event.acquireOf?, ctaExit]
      · refine ⟨rfl, rfl, ?_, ?_⟩ <;>
          simp [Scope.covers, waitLane, Waiting.laneActor, waitCta, waitCtaId, Waiting.cta, Agent.rankOf]
    have hbLC : HB (k3Launch numThreads reach w) f.history p iLexit iCexit :=
      SyncEdge.hb_of_readsFrom (m := .atomic .gpu .release) hSync2
        (by rw [hLexit]; rfl) (by rw [hCexit]; rfl)
        (by simp [Event.releaseOf?, threadExit]) hRF2
    exact ⟨hbDP, hbDP.trans (hbPL.trans hbLC)⟩

/-- Signed (K-T03.2, #154). Main K3 `ImplementsAll` judgment: `Safe` (`SoundLaunch`, `DRF`,
`NoFault`) plus global S7 `Result x f.mem`, flags, waiting CTA completion, global frame, and
global HB on EVERY completed schedule. -/
theorem k3_implementsAll (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hinit : InitK3 init)
    (x : Fin 4 → Fin 2 → Byte) (inputs : Inputs x init) :
    ImplementsAll (k3Launch numThreads reach w) init
      (fun f =>
        Result x f.mem ∧
        (∀ (dst src : Fin 4), src ≠ dst → f.mem.cell (signalAt dst src) = .of .nat 11) ∧
        (∀ (r : Fin 4), (f.mem.cell (perCta.entry (waitCtaId r))).readAs .nat = some 1 ∧
          (f.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some numThreads) ∧
        (∀ p, ¬ WrittenByK3 p → f.mem.cell p = init.cell p) ∧
        K3GlobalHB numThreads reach w f.history) :=
  ⟨⟨k3_soundLaunch numThreads reach w,
    k3_drf numThreads hT reach w init hinit,
    k3_noFault numThreads hT reach w init hinit⟩,
   fun _ _ run done_ => k3_all_completed numThreads hT reach w init hinit x inputs run done_⟩

/-! ### `CanCompleteFromEveryPrefix` and `Completes` -/

private theorem run_append {l : Launch Nat} {s m u : Config Nat} {xs ys : Schedule}
    (r1 : Run l s xs m) (r2 : Run l m ys u) : Run l s (xs ++ ys) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

/-- Helper: advance a single actor `a` by one segment step if it is `ready`. -/
private theorem k3_step_ready {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {s : Config Nat} {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    ∃ u, step (k3Launch numThreads reach w) s (.agent a) u :=
  ⟨_, step.segment (l := k3Launch numThreads reach w) (s := s) (a := a) (pc := pc) (mem := s.mem)
    atPC rfl rfl (by simp [k3Launch]) rfl⟩

/-- Helper: deliver any pending transfer `o ∈ s.pending` (always enabled in K3 because
K3 has no fences and all 12 transfer destinations/signals are pairwise disjoint). -/
private theorem k3_deliver_one {numThreads : Nat} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {s : Config Nat} (inv : K3Inv numThreads init s)
    {o : Outstanding} (ho : o ∈ s.pending) :
    ∃ u, step (k3Launch numThreads reach w) s (.delivery o.start) u ∧
      u.pending.length + 1 = s.pending.length ∧ u.pc = s.pc := by
  obtain ⟨pre, post, hq⟩ := List.append_of_mem ho
  obtain ⟨src, dst, ne, hown, htr, _⟩ := inv.pendingInfo o ho
  let b : Bump := ⟨.word (signalAt dst src), .set, 11, .shmem .release⟩
  have hnodup := inv.pendingNodup
  rw [hq, List.pairwise_append] at hnodup
  have hneOther : ∀ u ∈ pre ++ post, u.transfer ≠ k3Put src dst := by
    intro u hu
    rcases List.mem_append.mp hu with h1 | h2
    · exact htr ▸ hnodup.2.2 u h1 o (List.mem_cons_self ..)
    · exact htr ▸ Ne.symm ((List.pairwise_cons.mp hnodup.2.1).1 u h2)
  refine ⟨_, step.deliver (l := k3Launch numThreads reach w) (s := s)
      (pre := pre) (post := post) (o := o) (b := b) (old := 0)
      hq (by rw [htr]; rfl) (by intro h; cases h) ?_ ?_ ?_ ?_,
      by rw [hq]; simp; omega, rfl⟩
  · -- ordered: K3 has no fences
    intro prior _ ⟨_, _, ⟨_, i, mode, _, _, _, _, atFence⟩, _⟩
    obtain ⟨occ, hocc, hev⟩ := Option.bind_eq_some_iff.mp atFence
    rcases inv.histShape i occ hocc with ⟨_, rfl, _⟩ | ⟨a', evs, idx, ev', hA, _, hget, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
      obtain ⟨_, hfe⟩ := hev
      have hmemE : Event.fence (.shmem mode) ∈ evs := hfe ▸ List.mem_of_getElem? hget
      cases k3Role_of_some hA with
      | sender _ _ _ => simp at hmemE
      | parent _ => simp [k3ParentEvents, ctaEntry, ctaExit] at hmemE
      | lane _ _ _ =>
        unfold k3LaneEvents at hmemE
        simp only [List.mem_append, List.mem_singleton] at hmemE
        rcases hmemE with (h1 | hmid) | h2
        · simp [threadEntry] at h1
        · split at hmid
          · simp [k3Poll] at hmid
          · simp at hmid
        · simp [threadExit] at h2
    · simp [Occurrence.event?] at hev
  · -- disjointSignal
    intro p hp; simp [b] at hp; subst hp; rw [htr]; simp [k3Put, (byte_ne_flag _ _ _ _).symm]
  · -- access
    rw [hown, htr]
    intro k p m hp
    simp [k3Put, Event.accesses, Bump.accesses] at hp
    rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;> exact ⟨trivial, Or.inr rfl⟩
  · -- free: other pending transfers have disjoint dst
    intro k p m hp other hoth hdst
    have hothMem : other ∈ s.pending := by rw [hq]; simp at hoth ⊢; tauto
    obtain ⟨s2, d2, ne2, _, htr2, _⟩ := inv.pendingInfo other hothMem
    have hnePut : k3Put s2 d2 ≠ k3Put src dst := htr2 ▸ hneOther other hoth
    rw [htr] at hp; rw [htr2] at hdst
    simp [k3Put, Event.accesses, Bump.accesses] at hp
    simp [k3Put] at hdst
    rcases hp with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · rcases hdst with h | h
      · obtain ⟨hd, hs, _⟩ := byte_pair_ne src dst s2 d2 0 0 (by simpa using h)
        exact hnePut (by rw [hs, hd])
      · obtain ⟨hd, hs, _⟩ := byte_pair_ne src dst s2 d2 0 1 (by simpa using h)
        exact hnePut (by rw [hs, hd])
    · rcases hdst with h | h
      · obtain ⟨hd, hs, _⟩ := byte_pair_ne src dst s2 d2 1 0 (by simpa using h)
        exact hnePut (by rw [hs, hd])
      · obtain ⟨hd, hs, _⟩ := byte_pair_ne src dst s2 d2 1 1 (by simpa using h)
        exact hnePut (by rw [hs, hd])
    · rcases hdst with h | h <;> exact byte_ne_flag _ _ _ _ h.symm

/-- Drain all pending K3 transfers from any reachable configuration. -/
private theorem k3_drain_pending {numThreads : Nat}
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK3 init)
    (s : Config Nat) (inv : K3Inv numThreads init s) :
    ∃ cs u, Run (k3Launch numThreads reach w) s cs u ∧
      K3Inv numThreads init u ∧ u.pending = [] ∧ ∀ a, u.pc a = s.pc a := by
  generalize hn : s.pending.length = n
  induction n generalizing s with
  | zero =>
    exact ⟨[], s, .nil _, inv, List.eq_nil_of_length_eq_zero hn, fun _ => rfl⟩
  | succ k ih =>
    have hne : s.pending ≠ [] := fun h => by simp [h] at hn
    obtain ⟨o, ho⟩ := List.exists_mem_of_ne_nil _ hne
    obtain ⟨u1, hst, hlen, hpc1⟩ := k3_deliver_one inv ho
    have inv1 := k3_step_inv hinit inv hst
    obtain ⟨cs, u2, r2, inv2, hemp, hpc2⟩ := ih u1 inv1 (by omega)
    exact ⟨_ :: cs, u2, .cons hst r2, inv2, hemp, fun a => (hpc2 a).trans (congrFun hpc1 a)⟩

/-- Helper: execute one segment step on `a` at `pc`, returning explicit next config `u`. -/
private theorem k3_seg_exec {numThreads : Nat}
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK3 init)
    {s : Config Nat} (inv : K3Inv numThreads init s)
    {a : Agent} {pc : Nat} (atPC : s.pc a = some (.ready pc)) :
    ∃ u, step (k3Launch numThreads reach w) s (.agent a) u ∧
      K3Inv numThreads init u ∧
      u.mem = s.mem ∧
      u.pc = Function.update s.pc a (((k3Launch numThreads reach w).program a).next pc s.mem).cursor := by
  have st := step.segment (l := k3Launch numThreads reach w) (s := s) (a := a) (pc := pc) (mem := s.mem)
    atPC rfl rfl (by simp [k3Launch]) rfl
  exact ⟨_, st, k3_step_inv hinit inv st, rfl, rfl⟩

/-- Advance one sender CTA `(src, dst)` to retirement (`pc = none`). -/
private theorem k3_retire_sender {numThreads : Nat}
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK3 init)
    (src dst : Fin 4) (ne : src ≠ dst)
    (s : Config Nat) (inv : K3Inv numThreads init s) :
    ∃ cs u, Run (k3Launch numThreads reach w) s cs u ∧
      K3Inv numThreads init u ∧ u.pc (senderCta src dst) = none ∧
      ∀ b, b ≠ senderCta src dst → u.pc b = s.pc b := by
  let a := senderCta src dst
  have hA : k3Events numThreads a = some [.initiate (k3Put src dst)] :=
    k3Events_sender numThreads src dst ne
  have hown : a.within a := by simp [a, senderCta, Agent.within, Agent.cta?]
  have retireFromReady1 : ∀ (s0 : Config Nat) (inv0 : K3Inv numThreads init s0),
      s0.pc a = some (.ready 1) →
      ∃ cs u, Run (k3Launch numThreads reach w) s0 cs u ∧
        K3Inv numThreads init u ∧ u.pc a = none ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0
    obtain ⟨u1, st1, inv1, _, hpc1⟩ := k3_seg_exec hinit inv0 hpc0
    refine ⟨[.agent a], u1, .cons st1 (.nil _), inv1, ?_, ?_⟩
    · rw [hpc1, Function.update_self]; simp [k3Launch, hA, Next.cursor]
    · intro b hne; rw [hpc1, Function.update_of_ne hne]
  have retireFromWait0 : ∀ (s0 : Config Nat) (inv0 : K3Inv numThreads init s0),
      s0.pc a = some (.waiting ⟨a, .initiate (k3Put src dst), .noValue⟩ [] (fun _ => 1)) →
      ∃ cs u, Run (k3Launch numThreads reach w) s0 cs u ∧
        K3Inv numThreads init u ∧ u.pc a = none ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0
    have st1 := step.fire (l := k3Launch numThreads reach w) hpc0 (by simpa using hown)
      (.cons (k3_event_accessible hA (by simp)) (k3_event_free inv0 hA (by simp))
        (k3_no_pendingFence inv0 hA (by simp)) (Fire.initiate a (k3Put src dst) rfl) (.nil _))
    have inv1 := k3_step_inv hinit inv0 st1
    obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromReady1 _ inv1 (by simp)
    exact ⟨.agent a :: cs2, u2, .cons st1 r2, inv2, hpc2,
      fun b hne => (hoth2 b hne).trans (by simp [Function.update_of_ne hne])⟩
  have hsh := inv.pcShape a; rw [hA] at hsh
  cases hpc : s.pc a with
  | none => exact ⟨[], s, .nil _, inv, hpc, fun _ _ => rfl⟩
  | some c =>
    rw [hpc] at hsh
    cases c with
    | ready n =>
      have hn : n = 0 ∨ n = 1 := by simp at hsh; omega
      rcases hn with rfl | rfl
      · obtain ⟨u1, st1, inv1, _, hpc1⟩ := k3_seg_exec hinit inv hpc
        have hwait1 : u1.pc a = some (.waiting ⟨a, .initiate (k3Put src dst), .noValue⟩ [] (fun _ => 1)) := by
          rw [hpc1, Function.update_self]; simp [k3Launch, hA, Next.cursor]
        obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromWait0 u1 inv1 hwait1
        exact ⟨.agent a :: cs2, u2, .cons st1 r2, inv2, hpc2,
          fun b hne => (hoth2 b hne).trans (by rw [hpc1, Function.update_of_ne hne])⟩
      · exact retireFromReady1 s inv hpc
    | waiting e tail cont =>
      obtain ⟨rfl, n, hnLt, ev, hget, rfl, rfl⟩ := hsh
      have hn0 : n = 0 := by simp at hnLt; omega
      subst hn0; simp at hget; subst hget
      exact retireFromWait0 s inv hpc

/-- Helper: advance a waiting parent CTA `r` until it has fired `ctaEntry` (`1 ≤ stepCount`). -/
private theorem k3_parent_enter {numThreads : Nat}
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK3 init)
    (r : Fin 4) (s : Config Nat) (inv : K3Inv numThreads init s) :
    ∃ cs u, Run (k3Launch numThreads reach w) s cs u ∧
      K3Inv numThreads init u ∧ 1 ≤ stepCount u (waitCta r) 2 ∧
      ∀ b, b ≠ waitCta r → u.pc b = s.pc b := by
  let a := waitCta r
  have hA : k3Events numThreads a = some (k3ParentEvents numThreads r) := k3Events_waitCta numThreads r
  have hown : a.within a := by simp [a, waitCta, Agent.within, Agent.cta?]
  have fireEntry : ∀ (s0 : Config Nat) (inv0 : K3Inv numThreads init s0),
      s0.pc a = some (.waiting ⟨a, ctaEntry perCta (waitCtaId r), .noValue⟩ [] (fun _ => 1)) →
      ∃ cs u, Run (k3Launch numThreads reach w) s0 cs u ∧
        K3Inv numThreads init u ∧ 1 ≤ stepCount u (waitCta r) 2 ∧
        ∀ b, b ≠ waitCta r → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0
    have hread := inv0.entryWord r
    have st1 := step.fire (l := k3Launch numThreads reach w) hpc0 (by simpa using hown)
      (.cons (k3_event_accessible hA (by simp [k3ParentEvents]))
        (k3_event_free inv0 hA (by simp [k3ParentEvents]))
        (k3_no_pendingFence inv0 hA (by simp [k3ParentEvents]))
        (Fire.bump a _ _ (fun _ => by simpa [Machine.count?, ctaEntry] using hread)) (.nil _))
    refine ⟨[.agent a], _, .cons st1 (.nil _), k3_step_inv hinit inv0 st1,
      by simp [stepCount, a], fun b hne => by simp [a, Function.update_of_ne hne]⟩
  have hsh := inv.pcShape a; rw [hA] at hsh
  cases hpc : s.pc a with
  | none => exact ⟨[], s, .nil _, inv, by simp [stepCount, a, hpc], fun _ _ => rfl⟩
  | some c =>
    rw [hpc] at hsh
    cases c with
    | ready n =>
      by_cases h1 : 1 ≤ n
      · exact ⟨[], s, .nil _, inv, by simp [stepCount, a, hpc, h1], fun _ _ => rfl⟩
      · have hn0 : n = 0 := by omega
        subst hn0
        obtain ⟨u1, st1, inv1, _, hpc1⟩ := k3_seg_exec hinit inv hpc
        have hwait1 : u1.pc a = some (.waiting ⟨a, ctaEntry perCta (waitCtaId r), .noValue⟩ [] (fun _ => 1)) := by
          rw [hpc1, Function.update_self]; simp [k3Launch, hA, k3ParentEvents, Next.cursor]
        obtain ⟨cs2, u2, r2, inv2, hen2, hoth2⟩ := fireEntry u1 inv1 hwait1
        exact ⟨.agent a :: cs2, u2, .cons st1 r2, inv2, hen2,
          fun b hne => (hoth2 b hne).trans (by rw [hpc1, Function.update_of_ne hne])⟩
    | waiting e tail cont =>
      obtain ⟨rfl, n, hnLt, ev, hget, rfl, rfl⟩ := hsh
      by_cases h1 : 1 ≤ n
      · exact ⟨[], s, .nil _, inv, by simp [stepCount, a, hpc, h1], fun _ _ => rfl⟩
      · have hn0 : n = 0 := by omega
        subst hn0; simp [k3ParentEvents] at hget; subst hget
        exact fireEntry s inv hpc

/-- Helper: once all peer flags = 11 and parent CTA `r` has entered (`entry = 1`),
any single waiting lane `(r, t)` (`t < numThreads`) can advance all the way to retirement (`pc = none`). -/
private theorem k3_retire_lane {numThreads : Nat}
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK3 init)
    (r : Fin 4) (t : Nat) (ht : t < numThreads)
    (s : Config Nat) (inv : K3Inv numThreads init s)
    (hflags : ∀ src : Fin 4, src ≠ r → s.mem.cell (signalAt r src) = .of .nat 11)
    (hentry : 1 ≤ stepCount s (waitCta r) 2) :
    ∃ cs u, Run (k3Launch numThreads reach w) s cs u ∧
      K3Inv numThreads init u ∧ u.pc (waitLane r t) = none ∧
      (∀ b, b ≠ waitLane r t → u.pc b = s.pc b) ∧
      (∀ src : Fin 4, src ≠ r → u.mem.cell (signalAt r src) = .of .nat 11) := by
  let a := waitLane r t
  have hA : k3Events numThreads a = some (k3LaneEvents r t) := k3Events_waitLane numThreads r ht
  have hown : a.within a := by simp [a, waitLane, Waiting.laneActor, Agent.within]
  have fireOne : ∀ (s0 : Config Nat) (inv0 : K3Inv numThreads init s0) (n : Nat) (ev : Event),
      s0.pc a = some (.waiting ⟨a, ev, .noValue⟩ [] (fun _ => n + 1)) →
      (k3LaneEvents r t)[n]? = some ev →
      (∀ src : Fin 4, src ≠ r → s0.mem.cell (signalAt r src) = .of .nat 11) →
      1 ≤ stepCount s0 (waitCta r) 2 →
      ∃ u, step (k3Launch numThreads reach w) s0 (.agent a) u ∧
        K3Inv numThreads init u ∧
        u.pc a = some (.ready (n + 1)) ∧
        (∀ b, b ≠ a → u.pc b = s0.pc b) ∧
        (∀ src : Fin 4, src ≠ r → u.mem.cell (signalAt r src) = .of .nat 11) := by
    intro s0 inv0 n ev hpc0 hget0 hfl0 hen0
    have hevM : ev ∈ k3LaneEvents r t := List.mem_of_getElem? hget0
    have hacc := k3_event_accessible hA hevM
    have hfree := k3_event_free inv0 hA hevM
    have hord := k3_no_pendingFence inv0 hA (x := ⟨a, ev, .noValue⟩) hevM
    unfold k3LaneEvents at hevM
    simp only [List.mem_append, List.mem_singleton] at hevM
    rcases hevM with (rfl | hmid) | rfl
    · have hread := inv0.entryWord r
      rw [if_pos hen0] at hread
      have st := step.fire (l := k3Launch numThreads reach w) hpc0 (by simpa using hown)
        (.cons hacc hfree hord (Fire.wait a _ _ _ _ 1 (by simpa [Machine.count?, threadEntry] using hread) (Nat.le_refl _)) (.nil _))
      exact ⟨_, st, k3_step_inv hinit inv0 st, by simp, fun b hne => by simp [Function.update_of_ne hne], hfl0⟩
    · split at hmid
      · rename_i hp
        simp at hmid; subst hmid
        let src : Fin 4 := ⟨t, hp.1⟩
        have hne : src ≠ r := fun e => hp.2 (congrArg Fin.val e)
        have hread : (s0.mem.cell (signalAt r src)).readAs .nat = some 11 := by rw [hfl0 src hne]; rfl
        have st := step.fire (l := k3Launch numThreads reach w) hpc0 (by simpa using hown)
          (.cons hacc hfree hord (Fire.wait a _ _ _ _ 11 (by simpa [Machine.count?, k3Poll] using hread) rfl) (.nil _))
        exact ⟨_, st, k3_step_inv hinit inv0 st, by simp, fun b hne => by simp [Function.update_of_ne hne], hfl0⟩
      · simp at hmid
    · have hread := inv0.exitWord r
      have st := step.fire (l := k3Launch numThreads reach w) hpc0 (by simpa using hown)
        (.cons hacc hfree hord (Fire.bump a _ _ (fun _ => by simpa [Machine.count?, threadExit] using hread)) (.nil _))
      refine ⟨_, st, k3_step_inv hinit inv0 st, by simp, fun b hne => by simp [Function.update_of_ne hne], ?_⟩
      intro src hne
      simp [bumpMem, k3Launch, w.read_other _ _ _ _ (flag_ne_exit _ _ _), hfl0 src hne]
  have advanceFromReady : ∀ (rem : Nat) (s0 : Config Nat) (inv0 : K3Inv numThreads init s0) (n : Nat),
      s0.pc a = some (.ready n) →
      (k3LaneEvents r t).length - n = rem →
      (∀ src : Fin 4, src ≠ r → s0.mem.cell (signalAt r src) = .of .nat 11) →
      1 ≤ stepCount s0 (waitCta r) 2 →
      ∃ cs u, Run (k3Launch numThreads reach w) s0 cs u ∧
        K3Inv numThreads init u ∧ u.pc a = none ∧
        (∀ b, b ≠ a → u.pc b = s0.pc b) ∧
        (∀ src : Fin 4, src ≠ r → u.mem.cell (signalAt r src) = .of .nat 11) := by
    intro rem
    induction rem with
    | zero =>
      intro s0 inv0 n hpc0 hrem hfl0 _
      have hsh0 := inv0.pcShape a; rw [hA, hpc0] at hsh0
      have hge : (k3LaneEvents r t).length ≤ n := by omega
      have hnone : (k3LaneEvents r t)[n]? = none := List.getElem?_eq_none hge
      obtain ⟨u1, st1, inv1, hmem1, hpc1⟩ := k3_seg_exec hinit inv0 hpc0
      refine ⟨[.agent a], u1, .cons st1 (.nil _), inv1, ?_, ?_, ?_⟩
      · rw [hpc1, Function.update_self]; simp [k3Launch, hA, hnone, Next.cursor]
      · intro b hne; rw [hpc1, Function.update_of_ne hne]
      · intro src hne; rw [hmem1]; exact hfl0 src hne
    | succ k ih =>
      intro s0 inv0 n hpc0 hrem hfl0 hen0
      have hlt : n < (k3LaneEvents r t).length := by omega
      have hget : (k3LaneEvents r t)[n]? = some ((k3LaneEvents r t)[n]'hlt) := List.getElem?_eq_getElem hlt
      let ev := (k3LaneEvents r t)[n]'hlt
      obtain ⟨u1, st1, inv1, hmem1, hpc1⟩ := k3_seg_exec hinit inv0 hpc0
      have hwait1 : u1.pc a = some (.waiting ⟨a, ev, .noValue⟩ [] (fun _ => n + 1)) := by
        rw [hpc1, Function.update_self]; simp [k3Launch, hA, hget, Next.cursor, ev]
      have hen1 : 1 ≤ stepCount u1 (waitCta r) 2 := by
        have hp : u1.pc (waitCta r) = s0.pc (waitCta r) := by
          rw [hpc1, Function.update_of_ne (waitCta_ne_waitLane r r t)]
        simpa [stepCount, hp] using hen0
      have hfl1 : ∀ src : Fin 4, src ≠ r → u1.mem.cell (signalAt r src) = .of .nat 11 := by
        intro src hne; rw [hmem1]; exact hfl0 src hne
      obtain ⟨u2, st2, inv2, hpc2, hoth2, hfl2⟩ := fireOne u1 inv1 n ev hwait1 hget hfl1 hen1
      have hen2 : 1 ≤ stepCount u2 (waitCta r) 2 := by
        have hp := hoth2 (waitCta r) (waitCta_ne_waitLane r r t)
        simpa [stepCount, hp] using hen1
      obtain ⟨cs, u3, r3, inv3, hpc3, hoth3, hfl3⟩ := ih u2 inv2 (n + 1) hpc2 (by omega) hfl2 hen2
      refine ⟨.agent a :: .agent a :: cs, u3, .cons st1 (.cons st2 r3), inv3, hpc3, ?_, hfl3⟩
      intro b hne
      rw [hoth3 b hne, hoth2 b hne, hpc1, Function.update_of_ne hne]
  have hsh := inv.pcShape a; rw [hA] at hsh
  cases hpc : s.pc a with
  | none => exact ⟨[], s, .nil _, inv, hpc, fun _ _ => rfl, hflags⟩
  | some c =>
    rw [hpc] at hsh
    cases c with
    | ready n =>
      exact advanceFromReady ((k3LaneEvents r t).length - n) s inv n hpc rfl hflags hentry
    | waiting e tail cont =>
      obtain ⟨rfl, n, hnLt, ev, hget, rfl, rfl⟩ := hsh
      obtain ⟨u1, st1, inv1, hpc1, hoth1, hfl1⟩ := fireOne s inv n ev hpc hget hflags hentry
      have hen1 : 1 ≤ stepCount u1 (waitCta r) 2 := by
        have hp := hoth1 (waitCta r) (waitCta_ne_waitLane r r t)
        simpa [stepCount, hp] using hentry
      obtain ⟨cs, u2, r2, inv2, hpc2, hoth2, hfl2⟩ :=
        advanceFromReady ((k3LaneEvents r t).length - (n + 1)) u1 inv1 (n + 1) hpc1 rfl hfl1 hen1
      exact ⟨.agent a :: cs, u2, .cons st1 r2, inv2, hpc2,
        fun b hne => (hoth2 b hne).trans (hoth1 b hne), hfl2⟩

/-- Helper: retire waiting parent CTA `r` once all `numThreads` lanes of rank `r` have retired (`exit = numThreads`). -/
private theorem k3_retire_parent {numThreads : Nat}
    {reach : ShmemReach} {w : CellWrites} {init : DistState} (hinit : InitK3 init)
    (r : Fin 4) (s : Config Nat) (inv : K3Inv numThreads init s)
    (hlanes : ∀ t < numThreads, s.pc (waitLane r t) = none) :
    ∃ cs u, Run (k3Launch numThreads reach w) s cs u ∧
      K3Inv numThreads init u ∧ u.pc (waitCta r) = none ∧
      ∀ b, b ≠ waitCta r → u.pc b = s.pc b := by
  let a := waitCta r
  have hA : k3Events numThreads a = some (k3ParentEvents numThreads r) := k3Events_waitCta numThreads r
  have hown : a.within a := by simp [a, waitCta, Agent.within, Agent.cta?]
  have retireFromReady2 : ∀ (s0 : Config Nat) (inv0 : K3Inv numThreads init s0),
      s0.pc a = some (.ready 2) →
      ∃ cs u, Run (k3Launch numThreads reach w) s0 cs u ∧
        K3Inv numThreads init u ∧ u.pc a = none ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0
    obtain ⟨u1, st1, inv1, _, hpc1⟩ := k3_seg_exec hinit inv0 hpc0
    refine ⟨[.agent a], u1, .cons st1 (.nil _), inv1, ?_, ?_⟩
    · rw [hpc1, Function.update_self]; simp [k3Launch, hA, k3ParentEvents, Next.cursor]
    · intro b hne; rw [hpc1, Function.update_of_ne hne]
  have retireFromWait1 : ∀ (s0 : Config Nat) (inv0 : K3Inv numThreads init s0),
      s0.pc a = some (.waiting ⟨a, ctaExit perCta (waitCtaId r) 1 numThreads, .noValue⟩ [] (fun _ => 2)) →
      exitCount numThreads s0 r = numThreads →
      ∃ cs u, Run (k3Launch numThreads reach w) s0 cs u ∧
        K3Inv numThreads init u ∧ u.pc a = none ∧
        ∀ b, b ≠ a → u.pc b = s0.pc b := by
    intro s0 inv0 hpc0 hex0
    have hread := inv0.exitWord r; rw [hex0] at hread
    have st1 := step.fire (l := k3Launch numThreads reach w) hpc0 (by simpa using hown)
      (.cons (k3_event_accessible hA (by simp [k3ParentEvents]))
        (k3_event_free inv0 hA (by simp [k3ParentEvents]))
        (k3_no_pendingFence inv0 hA (by simp [k3ParentEvents]))
        (Fire.wait a _ _ _ _ numThreads (by simpa [Machine.count?, ctaExit] using hread)
          (by change 1 * numThreads ≤ numThreads; omega)) (.nil _))
    have inv1 := k3_step_inv hinit inv0 st1
    obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromReady2 _ inv1 (by simp)
    exact ⟨.agent a :: cs2, u2, .cons st1 r2, inv2, hpc2,
      fun b hne => (hoth2 b hne).trans (by simp [Function.update_of_ne hne])⟩
  obtain ⟨cs1, s1, r1, inv1, hen1, hoth1⟩ := k3_parent_enter hinit r s inv
  have hex1 : exitCount numThreads s1 r = numThreads := by
    apply countP_range_eq_of_all
    intro t ht
    have hpcT : s1.pc (waitLane r t) = none :=
      (hoth1 (waitLane r t) (waitCta_ne_waitLane r r t).symm).trans (hlanes t ht)
    simp [stepCount, hpcT]
  have hsh1 := inv1.pcShape a; rw [hA] at hsh1
  cases hpc1 : s1.pc a with
  | none => exact ⟨cs1, s1, r1, inv1, hpc1, hoth1⟩
  | some c =>
    rw [hpc1] at hsh1
    cases c with
    | ready n =>
      have hn12 : n = 1 ∨ n = 2 := by
        change 1 ≤ stepCount s1 a 2 at hen1
        simp only [stepCount, hpc1] at hen1
        simp only [k3ParentEvents, List.length_cons, List.length_nil] at hsh1
        omega
      rcases hn12 with rfl | rfl
      · obtain ⟨u1, st1, inv2, _, hpc2⟩ := k3_seg_exec hinit inv1 hpc1
        have hwait2 : u1.pc a =
            some (.waiting ⟨a, ctaExit perCta (waitCtaId r) 1 numThreads, .noValue⟩ [] (fun _ => 2)) := by
          rw [hpc2, Function.update_self]; simp [k3Launch, hA, k3ParentEvents, Next.cursor]
        have hex2 : exitCount numThreads u1 r = numThreads := by
          have : exitCount numThreads u1 r = exitCount numThreads s1 r :=
            countP_range_congr _ _ _ (fun t _ => by
              have hp : u1.pc (waitLane r t) = s1.pc (waitLane r t) := by
                rw [hpc2, Function.update_of_ne (waitCta_ne_waitLane r r t).symm]
              simp [stepCount, hp])
          exact this.trans hex1
        obtain ⟨cs3, u3, r3, inv3, hpc3, hoth3⟩ := retireFromWait1 u1 inv2 hwait2 hex2
        exact ⟨cs1 ++ .agent a :: cs3, u3, run_append r1 (.cons st1 r3), inv3, hpc3,
          fun b hne => (hoth3 b hne).trans ((by rw [hpc2, Function.update_of_ne hne] : u1.pc b = s1.pc b).trans (hoth1 b hne))⟩
      · obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromReady2 s1 inv1 hpc1
        exact ⟨cs1 ++ cs2, u2, run_append r1 r2, inv2, hpc2,
          fun b hne => (hoth2 b hne).trans (hoth1 b hne)⟩
    | waiting e tail cont =>
      obtain ⟨rfl, n, hnLt, ev, hget, rfl, rfl⟩ := hsh1
      have hn1 : n = 1 := by
        change 1 ≤ stepCount s1 a 2 at hen1
        simp only [stepCount, hpc1] at hen1
        simp only [k3ParentEvents, List.length_cons, List.length_nil] at hnLt
        omega
      subst hn1; simp [k3ParentEvents] at hget; subst hget
      obtain ⟨cs2, u2, r2, inv2, hpc2, hoth2⟩ := retireFromWait1 s1 inv1 hpc1 hex1
      exact ⟨cs1 ++ cs2, u2, run_append r1 r2, inv2, hpc2,
        fun b hne => (hoth2 b hne).trans (hoth1 b hne)⟩

/-- Signed (K-T03.2, #154). Every reachable finite prefix of `k3Launch` can be extended to a
completed configuration (`CanCompleteFromEveryPrefix`): no reachable prefix can deadlock. -/
theorem k3_canCompleteFromEveryPrefix (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) (hinit : InitK3 init) :
    CanCompleteFromEveryPrefix (k3Launch numThreads reach w) init := by
  intro sched f run
  have inv0 := k3_run_inv hT hinit run
  -- Phase 1: retire all 12 sender CTAs
  let allPairs : List (Fin 4 × Fin 4) :=
    ((List.finRange 4).flatMap fun src => (List.finRange 4).map fun dst => (src, dst)).filter
      fun p => decide (p.1 ≠ p.2)
  have retireSenders : ∀ (ps : List (Fin 4 × Fin 4)) (s : Config Nat),
      K3Inv numThreads init s →
      (∀ p ∈ ps, p.1 ≠ p.2) →
      ∃ cs u, Run (k3Launch numThreads reach w) s cs u ∧
        K3Inv numThreads init u ∧
        (∀ p ∈ ps, u.pc (senderCta p.1 p.2) = none) ∧
        (∀ a, (∀ p ∈ ps, a ≠ senderCta p.1 p.2) → u.pc a = s.pc a) := by
    intro ps
    induction ps with
    | nil => intro s inv _; exact ⟨[], s, .nil _, inv, by simp, fun _ _ => rfl⟩
    | cons p rest ih =>
      intro s inv hne
      have hpNe : p.1 ≠ p.2 := hne p (List.mem_cons_self ..)
      obtain ⟨cs1, s1, r1, inv1, hpc1, hoth1⟩ := k3_retire_sender hinit p.1 p.2 hpNe s inv
      obtain ⟨cs2, s2, r2, inv2, hpc2, hoth2⟩ := ih s1 inv1 (fun q hq => hne q (List.mem_cons_of_mem _ hq))
      refine ⟨cs1 ++ cs2, s2, run_append r1 r2, inv2, ?_, ?_⟩
      · intro q hq
        rcases List.mem_cons.mp hq with rfl | hq'
        · by_cases hmem : q ∈ rest
          · exact hpc2 q hmem
          · have hneq : ∀ q' ∈ rest, senderCta q.1 q.2 ≠ senderCta q'.1 q'.2 := fun q' hq' e =>
              hmem (by obtain ⟨h1, h2⟩ := sender_inj e; cases q; cases q'; simp_all)
            exact (hoth2 _ hneq).trans hpc1
        · exact hpc2 q hq'
      · intro a ha
        exact (hoth2 a (fun q hq => ha q (List.mem_cons_of_mem _ hq))).trans
          (hoth1 a (ha p (List.mem_cons_self ..)))
  obtain ⟨cs1, s1, r1, inv1, hsenders1, _⟩ :=
    retireSenders allPairs f inv0 (fun p hp => of_decide_eq_true (List.mem_filter.mp hp).2)
  have hallSenders1 : ∀ (src dst : Fin 4), src ≠ dst → s1.pc (senderCta src dst) = none := by
    intro src dst ne
    apply hsenders1 (src, dst)
    simp [allPairs, List.mem_filter, List.mem_flatMap, List.mem_finRange, ne]
  -- Phase 2: drain all pending transfers (all 12 transfers become delivered)
  obtain ⟨cs2, s2, r2, inv2, hpend2, hpc2⟩ := k3_drain_pending hinit s1 inv1
  have hallSenders2 : ∀ (src dst : Fin 4), src ≠ dst → s2.pc (senderCta src dst) = none :=
    fun src dst ne => (hpc2 _).trans (hallSenders1 src dst ne)
  have hallDel2 : ∀ (src dst : Fin 4), src ≠ dst → K3Delivered src dst s2.history := by
    intro src dst ne
    have hsent : 1 ≤ stepCount s2 (senderCta src dst) 1 := by simp [stepCount, hallSenders2 src dst ne]
    by_contra hnd
    obtain ⟨⟨o, ho, _⟩, _⟩ := (inv2.pairState src dst ne).2.1 hsent hnd
    rw [hpend2] at ho; cases ho
  -- Phase 3: for each rank r : Fin 4, enter parent, retire all numThreads lanes, retire parent
  have retireRank : ∀ (r : Fin 4) (s : Config Nat),
      K3Inv numThreads init s →
      (∀ (src dst : Fin 4), src ≠ dst → K3Delivered src dst s.history) →
      ∃ cs u, Run (k3Launch numThreads reach w) s cs u ∧
        K3Inv numThreads init u ∧
        (∀ (src dst : Fin 4), src ≠ dst → K3Delivered src dst u.history) ∧
        u.pc (waitCta r) = none ∧ (∀ t < numThreads, u.pc (waitLane r t) = none) ∧
        (∀ b, b ≠ waitCta r → (∀ t < numThreads, b ≠ waitLane r t) → u.pc b = s.pc b) := by
    intro r s invS hdelS
    obtain ⟨csE, sE, rE, invE, henE, hothE⟩ := k3_parent_enter hinit r s invS
    have hdelE : ∀ (src dst : Fin 4), src ≠ dst → K3Delivered src dst sE.history := by
      intro src dst ne
      obtain ⟨ext, hext⟩ := rE.history_ext
      rw [hext]; exact k3Delivered_append (hdelS src dst ne)
    have hflE : ∀ src : Fin 4, src ≠ r → sE.mem.cell (signalAt r src) = .of .nat 11 :=
      fun src ne => (invE.pairState src r ne).2.2 (hdelE src r ne) |>.2.2.1
    -- Retire lanes 0 .. k-1 by induction on k ≤ numThreads
    have retireLanes : ∀ (k : Nat), k ≤ numThreads →
        ∀ (s0 : Config Nat), K3Inv numThreads init s0 →
        1 ≤ stepCount s0 (waitCta r) 2 →
        (∀ src : Fin 4, src ≠ r → s0.mem.cell (signalAt r src) = .of .nat 11) →
        ∃ cs u, Run (k3Launch numThreads reach w) s0 cs u ∧
          K3Inv numThreads init u ∧
          (∀ t < k, u.pc (waitLane r t) = none) ∧
          (∀ b, (∀ t < k, b ≠ waitLane r t) → u.pc b = s0.pc b) := by
      intro k
      induction k with
      | zero => intro _ s0 inv0 _ _; exact ⟨[], s0, .nil _, inv0, by simp, fun _ _ => rfl⟩
      | succ j ih =>
        intro hjLe s0 inv0 hen0 hfl0
        obtain ⟨csA, sA, rA, invA, hpcA, hothA, hflA⟩ :=
          k3_retire_lane hinit r j (by omega) s0 inv0 hfl0 hen0
        have henA : 1 ≤ stepCount sA (waitCta r) 2 := by
          have hp := hothA (waitCta r) (waitCta_ne_waitLane r r j)
          simpa [stepCount, hp] using hen0
        obtain ⟨csB, sB, rB, invB, hpcB, hothB⟩ := ih (by omega) sA invA henA hflA
        refine ⟨csA ++ csB, sB, run_append rA rB, invB, ?_, ?_⟩
        · intro t ht
          by_cases heq : t = j
          · subst t
            exact (hothB _ (fun t' ht' e => by have := (waitLane_inj e).2; omega)).trans hpcA
          · exact hpcB t (by omega)
        · intro b hb
          exact (hothB b (fun t' ht' => hb t' (by omega))).trans (hothA b (hb j (by omega)))
    obtain ⟨csL, sL, rL, invL, hlanesL, hothL⟩ := retireLanes numThreads (le_refl _) sE invE henE hflE
    obtain ⟨csP, sP, rP, invP, hparP, hothP⟩ := k3_retire_parent hinit r sL invL hlanesL
    have rAll : Run (k3Launch numThreads reach w) s (csE ++ csL ++ csP) sP :=
      run_append (run_append rE rL) rP
    refine ⟨csE ++ csL ++ csP, sP, rAll, invP, ?_, hparP, ?_, ?_⟩
    · intro src dst ne
      obtain ⟨ext, hext⟩ := rAll.history_ext
      rw [hext]; exact k3Delivered_append (hdelS src dst ne)
    · intro t ht
      exact (hothP _ (waitCta_ne_waitLane r r t).symm).trans (hlanesL t ht)
    · intro b hbP hbL
      exact (hothP b hbP).trans ((hothL b hbL).trans (hothE b hbP))
  -- Apply retireRank for ranks 0, 1, 2, 3
  obtain ⟨c0, u0, ru0, iu0, hd0, wp0, wl0, o0⟩ := retireRank 0 s2 inv2 hallDel2
  obtain ⟨c1, u1, ru1, iu1, hd1, wp1, wl1, o1⟩ := retireRank 1 u0 iu0 hd0
  obtain ⟨c2, u2, ru2, iu2, hd2, wp2, wl2, o2⟩ := retireRank 2 u1 iu1 hd1
  obtain ⟨c3, u3, ru3, iu3, hd3, wp3, wl3, o3⟩ := retireRank 3 u2 iu2 hd2
  have hpend3 : u3.pending = [] := by
    cases hp : u3.pending with
    | nil => rfl
    | cons o _ =>
      have ho : o ∈ u3.pending := by rw [hp]; simp
      obtain ⟨src, dst, ne, _, htr, _⟩ := iu3.pendingInfo o ho
      exact ((iu3.pairState src dst ne).2.2 (hd3 src dst ne) |>.2.1 o ho htr).elim
  refine ⟨cs1 ++ cs2 ++ c0 ++ c1 ++ c2 ++ c3, u3,
    run_append (run_append (run_append (run_append (run_append r1 r2) ru0) ru1) ru2) ru3,
    ?_, fun o ho => by rw [hpend3] at ho; cases ho⟩
  intro a
  cases he : k3Events numThreads a with
  | none =>
    have hsh := iu3.pcShape a; rw [he] at hsh; exact hsh
  | some evs =>
    cases k3Role_of_some he with
    | sender src dst ne =>
      have h0 : u0.pc (senderCta src dst) = none :=
        (o0 _ (sender_ne_waitCta src dst 0 ne) (fun t _ => sender_ne_waitLane src dst 0 t)).trans (hallSenders2 src dst ne)
      have h1 : u1.pc (senderCta src dst) = none :=
        (o1 _ (sender_ne_waitCta src dst 1 ne) (fun t _ => sender_ne_waitLane src dst 1 t)).trans h0
      have h2 : u2.pc (senderCta src dst) = none :=
        (o2 _ (sender_ne_waitCta src dst 2 ne) (fun t _ => sender_ne_waitLane src dst 2 t)).trans h1
      exact (o3 _ (sender_ne_waitCta src dst 3 ne) (fun t _ => sender_ne_waitLane src dst 3 t)).trans h2
    | parent r =>
      fin_cases r
      · exact (o3 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 0 3 t)).trans
          ((o2 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 0 2 t)).trans
            ((o1 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 0 1 t)).trans wp0))
      · exact (o3 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 1 3 t)).trans
          ((o2 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 1 2 t)).trans wp1)
      · exact (o3 _ (fun e => by cases waitCta_inj e) (fun t _ => waitCta_ne_waitLane 2 3 t)).trans wp2
      · exact wp3
    | lane r t ht =>
      fin_cases r
      · exact (o3 _ (waitCta_ne_waitLane 3 0 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans
          ((o2 _ (waitCta_ne_waitLane 2 0 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans
            ((o1 _ (waitCta_ne_waitLane 1 0 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans (wl0 t ht)))
      · exact (o3 _ (waitCta_ne_waitLane 3 1 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans
          ((o2 _ (waitCta_ne_waitLane 2 1 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans (wl1 t ht))
      · exact (o3 _ (waitCta_ne_waitLane 3 2 t).symm (fun t' _ e => by cases (waitLane_inj e).1)).trans (wl2 t ht)
      · exact wl3 t ht

/-- Signed (K-T03.2, #154). Existence of a completed, race-free execution from any valid
initial state (`Completes`). -/
theorem k3_completes (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) (hinit : InitK3 init) :
    Completes (k3Launch numThreads reach w) init := by
  obtain ⟨sched, final, run, done_⟩ :=
    k3_canCompleteFromEveryPrefix numThreads hT reach w init hinit [] _ (.nil _)
  exact ⟨sched, final, run, done_, k3_drf numThreads hT reach w init hinit sched final run⟩

#axiomsClean k3_soundLaunch
#axiomsClean k3_drf
#axiomsClean k3_noFault
#axiomsClean k3_all_completed
#axiomsClean k3_implementsAll
#axiomsClean k3_canCompleteFromEveryPrefix
#axiomsClean k3_completes
#print_trust_assumptions k3_implementsAll
#print_trust_assumptions k3_canCompleteFromEveryPrefix
#print_trust_assumptions k3_completes

end
end VeriTile.Bench.T03.K3Grid

#stmtSurfaceSubset VeriTile.Bench.T03.K3Grid.k3_implementsAll ⊆
  [VeriTile.Bench.T03.Byte, VeriTile.Bench.T03.Inputs, VeriTile.Bench.T03.K3Grid.InitK3,
   VeriTile.Bench.T03.K3Grid.K3GlobalHB, VeriTile.Bench.T03.K3Grid.WrittenByK3,
   VeriTile.Bench.T03.K3Grid.k3Launch, VeriTile.Bench.T03.K3Grid.waitCtaId,
   VeriTile.Bench.T03.Result, VeriTile.Bench.T03.signalAt, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Frontend.RegionHandoff.Words.entry,
   VeriTile.Dist.Frontend.RegionHandoff.Words.exit, VeriTile.Dist.Frontend.RegionHandoff.perCta,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of,
   VeriTile.Triton.MemCell.readAs, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T03.K3Grid.k3_completes ⊆
  [VeriTile.Bench.T03.K3Grid.InitK3, VeriTile.Bench.T03.K3Grid.k3Launch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState, VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.T03.K3Grid.k3_canCompleteFromEveryPrefix ⊆
  [VeriTile.Bench.T03.K3Grid.InitK3, VeriTile.Bench.T03.K3Grid.k3Launch,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.DistState,
   VeriTile.Dist.ShmemReach]
