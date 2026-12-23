import bench.tilelang.deepep_v1.ParametricDispatchLink

/-! # DeepEP v1 K25/K26 Address-Bound and Call-Site Link (`#2610`)

UNSIGNED. New statements only; no existing statement or sign-package definition changes.

`ParametricDispatchLink.lean` (`#2671`) proved `RingEventBackedByKernels` for `ringLaunch` and
`extRingLaunch`, fixing event kind and memory order against `bench/tilelang/deepep_v1/Kernels.lean`
while quantifying existentially over the address `p : Addr` and conflating ordinary plain tensor
loads/stores with `T.put_warp`.

This module sharpens that link for the extended multi-channel, multi-hidden, chunked S4 launches
(`extRingLaunch`, `extendedDispatchLaunch` for K25, `extendedCachedDispatchLaunch` for K26):

1. **Explicit source call-site index (`DispatchSite`):**
   Every emitting step of `extSenderNext` and `extRecvNext` is tagged with one of 16 concrete
   call-site constructors recording its exact line in pinned `dispatch.py@9ba8a605` for both K25
   (`dispatch_main`, `DD:314-511`) and K26 (`cached_dispatch_main`, `DD:584-740`), along with its
   agent role (`isSender`).
2. **Concrete address-bound lowering predicate (`ExtSiteLowered`):**
   - Every atomic access, blocking wait, and ring-buffer `T.put_warp` step is bound to its exact
     `bench/tilelang/deepep_v1/Kernels.lean` lowering theorem **at the exact concrete
     `ExtRingSchema` address** (`chStartOff ch s d`, `chEndOff ch s d`, `chHeadAddr ch s d`,
     `chTailAddr ch s d`, `S.slotAddr ch s d slot f`) — no unconstrained existential `p : Addr`.
   - The four ordinary plain tensor steps (`sSendHead` at `DD:347`/`616`, `rLdRankPrefix` at
     `DD:425`/`667`, `rStRecvChOff` at `DD:438`/`680`, and `rStOut` at `DD:473-500`/`714-732`)
     are separated into dedicated `plainTensorStore` / `plainTensorLoad` constructors at their
     exact concrete addresses (`chSendHeadAddr`, `rankPrefixAddr`, `chRecvOffsetAddr`,
     `S.outAddr`) rather than being conflated with `T.put_warp`.
3. **Emission-level and run-level history links (`extRingLaunch_emit_site_lowered`,
   `extRingLaunch_run_history_site_lowered`, plus K25/K26 specializations):**
   For every reachable `Run` of `extRingLaunch S v` (and specifically `extendedDispatchLaunch`
   and `extendedCachedDispatchLaunch` under all supported variants), every history event `(a, e)`
   determines an exact `(ch, s, d, site)` matching the emitting agent (`extSenderGroup ch s d` or
   `extRecvGroup ch d s`) and satisfying `ExtSiteLowered S v ch s d site e`.
4. **Address / region separation and concrete witnesses:**
   Proves pairwise region separation between all control/metadata sites and K25/K26 ring-slot and
   output addresses, and exhibits zero-binder K25 and K26 run witnesses at
   `numRanks = 2, numChannels = 2, hidden = 2, chunk = 2, ringCap = 2`.

## Remaining Idealized / Unlinked Boundary (Disclosed Honestly)
- **Full AST quotation lowering (`#1606`, `#2582`, `#2622`):** `References/Dispatch.lean` and
  `References/CachedDispatch.lean` currently hold quotation text pending `#2622` admission. The
  mapping from `ExtPC` transitions to `DispatchSite` line numbers rests on reading the cited lines
  of pinned `dispatch.py@9ba8a605`, not on an automated compiler pass from the Python AST to S4.
- **Ordinary plain tensor accesses:** `sSendHead`, `rLdRankPrefix`, `rStRecvChOff`, and `rStOut`
  have no separate primitive-lowering theorem in `bench/tilelang/deepep_v1/Kernels.lean`; their
  constructors bind the exact concrete S4 address and `.plain` mode directly. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.ParametricSiteLink

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink

/-! ## 1. Source Call-Site Index for K25 (`dispatch_main`) and K26 (`cached_dispatch_main`) -/

/-- Exact call-site tag for every emitting step of `extSenderNext` and `extRecvNext` in pinned
`bench/tilelang/deepep_v1/intranode/dispatch.py` (`tile-ai/tilescale@9ba8a605`). -/
inductive DispatchSite where
  /-- Sender relaxed sys-store of encoded `channel_start_offset[c, s]` to peer `d`. -/
  | sStartOff
  /-- Sender relaxed sys-store of encoded `channel_end_offset[c, s]` to peer `d`. -/
  | sEndOff
  /-- Sender plain store of `send_head[tok, d]` on local rank `s`. -/
  | sSendHead
  /-- Sender blocking sys-acquire `wait_ge` on `channel_head_idx[c, s]` on peer `d`. -/
  | sWaitHead
  /-- Sender `T.put_warp` / plain write to ring slot `S.slotAddr c s d slot f`. -/
  | sWriteField
  /-- Sender sys-release store of `channel_tail_idx[c, s]` on peer `d`. -/
  | sTail
  /-- Receiver plain load of `rank_prefix_matrix[s - 1, d]` on local rank `d`. -/
  | rLdRankPrefix
  /-- Receiver blocking sys-acquire `wait_ne 0` on `channel_start_offset[c, s]`. -/
  | rWaitStart
  /-- Receiver volatile load (`sys.relaxed` repaired / `gpu.relaxed` unmodified) of `channel_start_offset[c, s]`. -/
  | rLdStart
  /-- Receiver plain store of `recv_channel_offset[s, c]` on local rank `d`. -/
  | rStRecvChOff
  /-- Receiver blocking sys-acquire `wait_ne 0` on `channel_end_offset[c, s]`. -/
  | rWaitEnd
  /-- Receiver volatile load of `channel_end_offset[c, s]`. -/
  | rLdEnd
  /-- Receiver blocking sys-acquire `wait_ge` on `channel_tail_idx[c, s]`. -/
  | rWaitTail
  /-- Receiver `T.put_warp` / plain load from ring slot `S.slotAddr c s d slot f`. -/
  | rLdField
  /-- Receiver plain store to output tensor `S.outAddr d row f`. -/
  | rStOut
  /-- Receiver sys-release (repaired) / sys-relaxed (unrepaired) store of `channel_head_idx[c, s]`. -/
  | rStHead
  deriving DecidableEq, Repr

/-- Exact line number in `dispatch.py@9ba8a605` for K25 (`dispatch_main`). -/
def DispatchSite.k25Line : DispatchSite → Nat
  | .sStartOff     => 314
  | .sEndOff       => 316
  | .sSendHead     => 347
  | .sWaitHead     => 335
  | .sWriteField   => 363
  | .sTail         => 412
  | .rLdRankPrefix => 425
  | .rWaitStart    => 431
  | .rLdStart      => 432
  | .rStRecvChOff  => 438
  | .rWaitEnd      => 433
  | .rLdEnd        => 434
  | .rWaitTail     => 453
  | .rLdField      => 471
  | .rStOut        => 473
  | .rStHead       => 511

/-- Exact line number in `dispatch.py@9ba8a605` for K26 (`cached_dispatch_main`). -/
def DispatchSite.k26Line : DispatchSite → Nat
  | .sStartOff     => 584
  | .sEndOff       => 586
  | .sSendHead     => 616
  | .sWaitHead     => 604
  | .sWriteField   => 632
  | .sTail         => 655
  | .rLdRankPrefix => 667
  | .rWaitStart    => 673
  | .rLdStart      => 674
  | .rStRecvChOff  => 680
  | .rWaitEnd      => 675
  | .rLdEnd        => 676
  | .rWaitTail     => 695
  | .rLdField      => 712
  | .rStOut        => 714
  | .rStHead       => 740

/-- Whether a `DispatchSite` belongs to the sender CTA (`extSenderGroup`) or receiver CTA
(`extRecvGroup`). -/
def DispatchSite.isSender : DispatchSite → Bool
  | .sStartOff | .sEndOff | .sSendHead | .sWaitHead | .sWriteField | .sTail => Bool.true
  | .rLdRankPrefix | .rWaitStart | .rLdStart | .rStRecvChOff | .rWaitEnd | .rLdEnd
  | .rWaitTail | .rLdField | .rStOut | .rStHead => Bool.false

/-- Exact address accessed or awaited by an `Event`, when present. -/
def eventAddr? : Event → Option Addr
  | .access _ p _ => some p
  | .wait (.word p) _ _ _ => some p
  | _ => none

/-- The agent expected to execute `site` for channel `ch`, source rank `s`, destination rank `d`. -/
def siteAgent (ch s d : Nat) (site : DispatchSite) : Agent :=
  if site.isSender then extSenderGroup ch s d else extRecvGroup ch d s

/-! ## 2. Address-Bound, Site-Tagged Lowering Relation (`ExtSiteLowered`) -/

private theorem put_warp_singleton_lower' (args : Args) (src dst : Addr) :
    Rows.TileScale.«put_warp».instantiate { args with src := [src], dst := [dst] } =
      some (.lanes [[.access .load src .plain, .access .store dst .plain]]) := by
  simpa using dispatch_put_warp_lower { args with src := [src], dst := [dst] } rfl

/-- Address-bound, call-site-tagged lowering predicate for `extRingLaunch S v`.
Every atomic/wait/`T.put_warp` constructor binds its `Kernels.lean` lowering theorem at the exact
concrete address of `(S, ch, s, d)`. The four ordinary plain tensor steps (`sSendHead`,
`rLdRankPrefix`, `rStRecvChOff`, `rStOut`) are kept explicitly separate from `T.put_warp`. -/
inductive ExtSiteLowered (S : ExtRingSchema) (v : ExtVariant)
    (ch : Fin S.numChannels) (s d : Fin S.numRanks) : DispatchSite → Event → Prop where
  | sStartOff
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed"
          { args with cells := [chStartOff ch.val s.val d.val] } =
          some (.lanes [[.access .store (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      ExtSiteLowered S v ch s d .sStartOff
        (.access .store (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | sEndOff
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed"
          { args with cells := [chEndOff ch.val s.val d.val] } =
          some (.lanes [[.access .store (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      ExtSiteLowered S v ch s d .sEndOff
        (.access .store (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | sSendHead (tok : Fin S.numTokens) (hMem : tok ∈ S.chSliceTokens ch) :
      ExtSiteLowered S v ch s d .sSendHead
        (.access .store (chSendHeadAddr s.val tok.val d.val) .plain)
  | sWaitHead (n : Nat)
      (hLower : ∀ args : Args,
        Comm.lowerWait .ge "sys" "acquire"
          { args with word := chHeadAddr ch.val s.val d.val, value := n } =
          some (.events [.wait (.word (chHeadAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire)])) :
      ExtSiteLowered S v ch s d .sWaitHead
        (.wait (.word (chHeadAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire))
  | sWriteField (slot : Nat) (hSlot : slot < S.ringCap) (f : Fin S.numFields) (src : Addr)
      (hLower : ∀ args : Args,
        Rows.TileScale.«put_warp».instantiate
          { args with src := [src], dst := [S.slotAddr ch.val s.val d.val slot f] } =
          some (.lanes [[.access .load src .plain,
            .access .store (S.slotAddr ch.val s.val d.val slot f) .plain]])) :
      ExtSiteLowered S v ch s d .sWriteField
        (.access .store (S.slotAddr ch.val s.val d.val slot f) .plain)
  | sTail
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release"
          { args with cells := [chTailAddr ch.val s.val d.val] } =
          some (.lanes [[.access .store (chTailAddr ch.val s.val d.val) (.atomic .sys .release)]])) :
      ExtSiteLowered S v ch s d .sTail
        (.access .store (chTailAddr ch.val s.val d.val) (.atomic .sys .release))
  | rLdRankPrefix :
      ExtSiteLowered S v ch s d .rLdRankPrefix
        (.access .load (rankPrefixAddr (s.val - 1) d.val) .plain)
  | rWaitStart
      (hLower : ∀ args : Args,
        Comm.lowerWait .ne "sys" "acquire"
          { args with word := chStartOff ch.val s.val d.val, value := 0 } =
          some (.events [.wait (.word (chStartOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire)])) :
      ExtSiteLowered S v ch s d .rWaitStart
        (.wait (.word (chStartOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire))
  | rLdStartRepaired
      (hMode : v.offsetLdMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "volatile"
          { args with cells := [chStartOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      ExtSiteLowered S v ch s d .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | rLdStartUnmodified
      (hMode : v.offsetLdMode = .atomic .gpu .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "volatile"
          { args with cells := [chStartOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chStartOff ch.val s.val d.val) (.atomic .gpu .relaxed)]])) :
      ExtSiteLowered S v ch s d .rLdStart
        (.access .load (chStartOff ch.val s.val d.val) (.atomic .gpu .relaxed))
  | rStRecvChOff :
      ExtSiteLowered S v ch s d .rStRecvChOff
        (.access .store (chRecvOffsetAddr ch.val s.val d.val) .plain)
  | rWaitEnd
      (hLower : ∀ args : Args,
        Comm.lowerWait .ne "sys" "acquire"
          { args with word := chEndOff ch.val s.val d.val, value := 0 } =
          some (.events [.wait (.word (chEndOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire)])) :
      ExtSiteLowered S v ch s d .rWaitEnd
        (.wait (.word (chEndOff ch.val s.val d.val)) .ne 0 (.atomic .sys .acquire))
  | rLdEndRepaired
      (hMode : v.offsetLdMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "volatile"
          { args with cells := [chEndOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      ExtSiteLowered S v ch s d .rLdEnd
        (.access .load (chEndOff ch.val s.val d.val) (.atomic .sys .relaxed))
  | rLdEndUnmodified
      (hMode : v.offsetLdMode = .atomic .gpu .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "volatile"
          { args with cells := [chEndOff ch.val s.val d.val] } =
          some (.lanes [[.access .load (chEndOff ch.val s.val d.val) (.atomic .gpu .relaxed)]])) :
      ExtSiteLowered S v ch s d .rLdEnd
        (.access .load (chEndOff ch.val s.val d.val) (.atomic .gpu .relaxed))
  | rWaitTail (n : Nat)
      (hPollLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "sys" "acquire"
          { args with cells := [chTailAddr ch.val s.val d.val] } =
          some (.lanes [[.access .load (chTailAddr ch.val s.val d.val) (.atomic .sys .acquire)]]))
      (hAcqEq : (Event.wait (.word (chTailAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire)).acquireOf? =
        (Event.access .load (chTailAddr ch.val s.val d.val) (.atomic .sys .acquire)).acquireOf?)
      (hSync : ∀ reach q a b,
        SyncEdge reach q
          (a, .access .store (chTailAddr ch.val s.val d.val) (.atomic .sys .release))
          (b, .wait (.word (chTailAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire)))
      (hWaitLower : ∀ args : Args,
        Comm.lowerWait .ge "sys" "acquire"
          { args with word := chTailAddr ch.val s.val d.val, value := n } =
          some (.events [.wait (.word (chTailAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire)])) :
      ExtSiteLowered S v ch s d .rWaitTail
        (.wait (.word (chTailAddr ch.val s.val d.val)) .ge n (.atomic .sys .acquire))
  | rLdField (slot : Nat) (hSlot : slot < S.ringCap) (f : Fin S.numFields) (dst : Addr)
      (hLower : ∀ args : Args,
        Rows.TileScale.«put_warp».instantiate
          { args with src := [S.slotAddr ch.val s.val d.val slot f], dst := [dst] } =
          some (.lanes [[.access .load (S.slotAddr ch.val s.val d.val slot f) .plain,
            .access .store dst .plain]])) :
      ExtSiteLowered S v ch s d .rLdField
        (.access .load (S.slotAddr ch.val s.val d.val slot f) .plain)
  | rStOut (row : Nat) (f : Fin S.numFields) :
      ExtSiteLowered S v ch s d .rStOut
        (.access .store (S.outAddr d.val row f) .plain)
  | rStHeadRepaired
      (hMode : v.headMode = .atomic .sys .release)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "release"
          { args with cells := [chHeadAddr ch.val s.val d.val] } =
          some (.lanes [[.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .release)]])) :
      ExtSiteLowered S v ch s d .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .release))
  | rStHeadUnrepaired
      (hMode : v.headMode = .atomic .sys .relaxed)
      (hLower : ∀ args : Args,
        Mem.lower .deepEPIntranode9ba8a605 .st "sys" "relaxed"
          { args with cells := [chHeadAddr ch.val s.val d.val] } =
          some (.lanes [[.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .relaxed)]])) :
      ExtSiteLowered S v ch s d .rStHead
        (.access .store (chHeadAddr ch.val s.val d.val) (.atomic .sys .relaxed))

/-- `ExtSiteLowered` strictly strengthens `RingEventBackedByKernels`: forgetting the concrete
address and source call-site tag recovers `RingEventBackedByKernels v e`. -/
theorem extSiteLowered_implies_backed (S : ExtRingSchema) (v : ExtVariant)
    (ch : Fin S.numChannels) (s d : Fin S.numRanks) (site : DispatchSite) (e : Event)
    (h : ExtSiteLowered S v ch s d site e) : RingEventBackedByKernels v e := by
  cases h with
  | sStartOff hL => exact .offsetStore _ hL
  | sEndOff hL => exact .offsetStore _ hL
  | sSendHead tok _ =>
    let p := chSendHeadAddr s.val tok.val d.val
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | sWaitHead n hL => exact .headWaitGe _ n hL
  | sWriteField slot _ f src hL => exact .plainPutWarpStore src _ hL
  | sTail hL => exact .tailRelease _ hL
  | rLdRankPrefix =>
    let p := rankPrefixAddr (s.val - 1) d.val
    exact .plainPutWarpLoad p p (fun args => put_warp_singleton_lower' args p p)
  | rWaitStart hL => exact .offsetWaitNe _ hL
  | rLdStartRepaired hM hL => exact .offsetLdRepaired _ hM hL
  | rLdStartUnmodified hM hL => exact .offsetLdUnmodified _ hM hL
  | rStRecvChOff =>
    let p := chRecvOffsetAddr ch.val s.val d.val
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | rWaitEnd hL => exact .offsetWaitNe _ hL
  | rLdEndRepaired hM hL => exact .offsetLdRepaired _ hM hL
  | rLdEndUnmodified hM hL => exact .offsetLdUnmodified _ hM hL
  | rWaitTail n hP hA hS hW => exact .tailAcquireWait _ n hP hA hS hW
  | rLdField slot _ f dst hL => exact .plainPutWarpLoad _ dst hL
  | rStOut row f =>
    let p := S.outAddr d.val row f
    exact .plainPutWarpStore p p (fun args => put_warp_singleton_lower' args p p)
  | rStHeadRepaired hM hL => exact .headStoreRepaired _ hM hL
  | rStHeadUnrepaired hM hL => exact .headStoreUnrepaired _ hM hL

/-! ## 3. Emission-Level and Run-Level Address & Call-Site Links -/

/-- **Emission-level address and call-site link for `extRingLaunch`:**
every emission of `(extRingLaunch S v).program a` at `(pc, σ)` is singleton (`t = []`) and
determines an exact `(ch, s, d, site)` whose expected agent equals both `a` and `h.agent` and
whose emitted event satisfies `ExtSiteLowered S v ch s d site h.event`. -/
theorem extRingLaunch_emit_site_lowered (S : ExtRingSchema) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (a : Agent) (pc : ExtPC) (σ : DistState)
    (h : Emission) (t : List Emission) (k : List (Option MemCell) → ExtPC)
    (heq : ((extRingLaunch S v).program a).next pc σ = .emitGroup h t k) :
    t = [] ∧
    ∃ (ch : Fin S.numChannels) (s d : Fin S.numRanks) (site : DispatchSite),
      a = siteAgent ch.val s.val d.val site ∧
      h.actor = a ∧
      ExtSiteLowered S v ch s d site h.event := by
  dsimp [extRingLaunch, extRingProgram] at heq
  cases a with
  | rank _ | cta _ | thread _ _ _ => simp at heq
  | group ct g =>
    rcases ct with ⟨r, pid⟩
    cases pid with
    | nil => simp at heq
    | cons bx xs =>
      cases xs with
      | cons _ _ => simp at heq
      | nil =>
        dsimp only at heq
        by_cases hCh : bx / 2 < S.numChannels
        · simp only [dif_pos hCh] at heq
          by_cases hEven : bx % 2 = 0
          · simp only [if_pos hEven] at heq
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at heq
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at heq
                have hBx : 2 * (bx / 2) = bx := by omega
                have hAg : Agent.group ⟨r, [bx]⟩ g = siteAgent (bx / 2) r g .sStartOff := by
                  simp [siteAgent, DispatchSite.isSender, extSenderGroup, hBx]
                cases pc with
                | sStartOff =>
                  simp [extSenderNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, .sStartOff, hAg, rfl,
                    .sStartOff (fun args => dispatch_offset_store_lower args _)⟩
                | sEndOff =>
                  simp [extSenderNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, .sEndOff,
                    by simp [siteAgent, DispatchSite.isSender, extSenderGroup, hBx], rfl,
                    .sEndOff (fun args => dispatch_offset_store_lower args _)⟩
                | sSendHead idx =>
                  simp only [extSenderNext] at heq
                  by_cases hi : idx < (S.chSliceTokens ⟨bx / 2, hCh⟩).length
                  · simp only [dif_pos hi, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, .sSendHead,
                      by simp [siteAgent, DispatchSite.isSender, extSenderGroup, hBx], rfl,
                      .sSendHead ((S.chSliceTokens ⟨bx / 2, hCh⟩)[idx]'hi) (List.getElem_mem hi)⟩
                  · simp only [dif_neg hi] at heq; cases heq
                | sWaitHead b =>
                  simp [extSenderNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, .sWaitHead,
                    by simp [siteAgent, DispatchSite.isSender, extSenderGroup, hBx], rfl,
                    .sWaitHead _ (fun args => dispatch_head_wait_ge_lower args _ _)⟩
                | sWriteField b rnd f =>
                  simp only [extSenderNext] at heq
                  by_cases hf : f < S.numFields
                  · simp only [dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    let slot := rnd % S.ringCap
                    let p := S.slotAddr (bx / 2) r g slot ⟨f, hf⟩
                    exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, .sWriteField,
                      by simp [siteAgent, DispatchSite.isSender, extSenderGroup, hBx], rfl,
                      .sWriteField slot (Nat.mod_lt _ S.hCap) ⟨f, hf⟩ p
                        (fun args => put_warp_singleton_lower' args p p)⟩
                  · simp only [dif_neg hf] at heq; cases heq
                | sTail b =>
                  simp only [extSenderNext] at heq
                  cases ht : v.tailLeader
                  · simp [ht] at heq
                  · simp only [ht, ↓reduceIte, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨r, hr⟩, ⟨g, hg⟩, .sTail,
                      by simp [siteAgent, DispatchSite.isSender, extSenderGroup, hBx], rfl,
                      .sTail (fun args => dispatch_tail_release_lower args _)⟩
                | rLdRankPrefix | rWaitStart _ | rLdStart _ | rStRecvChOff _ _ | rWaitEnd _ _
                | rLdEnd _ _ | rWaitTail _ _ _ | rLdField _ _ _ _ _ | rStOut _ _ _ _ _ _
                | rStHead _ _ _ | done =>
                  simp [extSenderNext] at heq
              · simp only [dif_neg hg] at heq; cases heq
            · simp only [dif_neg hr] at heq; cases heq
          · simp only [if_neg hEven] at heq
            by_cases hr : r < S.numRanks
            · simp only [dif_pos hr] at heq
              by_cases hg : g < S.numRanks
              · simp only [dif_pos hg] at heq
                have hBx : 2 * (bx / 2) + 1 = bx := by omega
                cases pc with
                | rLdRankPrefix =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rLdRankPrefix,
                    by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl,
                    .rLdRankPrefix⟩
                | rWaitStart rOff =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rWaitStart,
                    by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl,
                    .rWaitStart (fun args => dispatch_offset_wait_ne_lower args _)⟩
                | rLdStart rOff =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  rcases hv.2 with hSys | hGpu
                  · refine ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rLdStart,
                      by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl, ?_⟩
                    change ExtSiteLowered S v ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ .rLdStart
                      (.access .load (chStartOff (bx / 2) g r) v.offsetLdMode)
                    rw [hSys]
                    exact .rLdStartRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
                  · refine ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rLdStart,
                      by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl, ?_⟩
                    change ExtSiteLowered S v ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ .rLdStart
                      (.access .load (chStartOff (bx / 2) g r) v.offsetLdMode)
                    rw [hGpu]
                    exact .rLdStartUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
                | rStRecvChOff rOff chSt =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rStRecvChOff,
                    by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl,
                    .rStRecvChOff⟩
                | rWaitEnd rOff chSt =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rWaitEnd,
                    by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl,
                    .rWaitEnd (fun args => dispatch_offset_wait_ne_lower args _)⟩
                | rLdEnd rOff chSt =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  rcases hv.2 with hSys | hGpu
                  · refine ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rLdEnd,
                      by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl, ?_⟩
                    change ExtSiteLowered S v ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ .rLdEnd
                      (.access .load (chEndOff (bx / 2) g r) v.offsetLdMode)
                    rw [hSys]
                    exact .rLdEndRepaired hSys (fun args => dispatch_offset_ld_repaired_lower args _)
                  · refine ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rLdEnd,
                      by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl, ?_⟩
                    change ExtSiteLowered S v ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ .rLdEnd
                      (.access .load (chEndOff (bx / 2) g r) v.offsetLdMode)
                    rw [hGpu]
                    exact .rLdEndUnmodified hGpu (fun args => dispatch_offset_ld_unmodified_lower args _)
                | rWaitTail baseOff rem b =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rWaitTail,
                    by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl,
                    .rWaitTail _
                      (fun args => dispatch_tail_acquire_lower args _)
                      rfl
                      (fun reach q a' b' => dispatch_tail_wait_syncEdge reach _ q _ a' b')
                      (fun args => dispatch_head_wait_ge_lower args _ _)⟩
                | rLdField baseOff rem b rnd f =>
                  simp only [extRecvNext] at heq
                  by_cases hf : f < S.numFields
                  · simp only [dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    let slot := rnd % S.ringCap
                    let p := S.slotAddr (bx / 2) g r slot ⟨f, hf⟩
                    exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rLdField,
                      by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl,
                      .rLdField slot (Nat.mod_lt _ S.hCap) ⟨f, hf⟩ p
                        (fun args => put_warp_singleton_lower' args p p)⟩
                  · simp only [dif_neg hf] at heq; cases heq
                | rStOut baseOff rem b rnd f val =>
                  simp only [extRecvNext] at heq
                  by_cases hf : f < S.numFields
                  · simp only [dif_pos hf, Next.emitGroup.injEq] at heq; rcases heq with ⟨rfl, rfl, _⟩
                    exact ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rStOut,
                      by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl,
                      .rStOut (baseOff + rnd) ⟨f, hf⟩⟩
                  · simp only [dif_neg hf] at heq; cases heq
                | rStHead baseOff rem b =>
                  simp [extRecvNext] at heq; rcases heq with ⟨rfl, rfl, _⟩
                  rcases hv.1 with hRel | hRlx
                  · refine ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rStHead,
                      by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl, ?_⟩
                    change ExtSiteLowered S v ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ .rStHead
                      (.access .store (chHeadAddr (bx / 2) g r) v.headMode)
                    rw [hRel]
                    exact .rStHeadRepaired hRel (fun args => dispatch_head_store_repaired_lower args _)
                  · refine ⟨rfl, ⟨bx / 2, hCh⟩, ⟨g, hg⟩, ⟨r, hr⟩, .rStHead,
                      by simp [siteAgent, DispatchSite.isSender, extRecvGroup, hBx], rfl, ?_⟩
                    change ExtSiteLowered S v ⟨bx / 2, hCh⟩ ⟨g, hg⟩ ⟨r, hr⟩ .rStHead
                      (.access .store (chHeadAddr (bx / 2) g r) v.headMode)
                    rw [hRlx]
                    exact .rStHeadUnrepaired hRlx (fun args => dispatch_head_store_unrepaired_lower args _)
                | sStartOff | sEndOff | sSendHead _ | sWaitHead _ | sWriteField _ _ _ | sTail _
                | done =>
                  simp [extRecvNext] at heq
              · simp only [dif_neg hg] at heq; cases heq
            · simp only [dif_neg hr] at heq; cases heq
        · simp only [dif_neg hCh] at heq; cases heq

/-- **Run-level address and call-site link for `extRingLaunch`:**
along EVERY reachable `Run` of `extRingLaunch S v` (for arbitrary `S : ExtRingSchema`, supported
`v`, and initial state `σ₀`), every history event `(a, e)` determines an exact `(ch, s, d, site)`
matching `a` and satisfying `ExtSiteLowered S v ch s d site e`. -/
theorem extRingLaunch_run_history_site_lowered (S : ExtRingSchema) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (σ₀ : DistState) (sched : Schedule) (f : Config ExtPC)
    (hRun : Run (extRingLaunch S v) ((extRingLaunch S v).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      ∃ (ch : Fin S.numChannels) (s d : Fin S.numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        ExtSiteLowered S v ch s d site e := by
  let Inv (c : Config ExtPC) : Prop :=
    c.pending = [] ∧
    (∀ b h t k, c.pc b = some (.waiting h t k) →
      t = [] ∧
      ∃ (ch : Fin S.numChannels) (s d : Fin S.numRanks) (site : DispatchSite),
        b = siteAgent ch.val s.val d.val site ∧
        h.actor = b ∧
        ExtSiteLowered S v ch s d site h.event) ∧
    (∀ x ∈ c.history, ∀ a e, x.event? = some (a, e) →
      ∃ (ch : Fin S.numChannels) (s d : Fin S.numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        ExtSiteLowered S v ch s d site e)
  have hInit : Inv ((extRingLaunch S v).initial σ₀) := by
    refine ⟨rfl, ?_, fun x hx => by cases hx⟩
    intro b h t k hp
    simp only [Launch.initial, extRingLaunch] at hp
    cases b with
    | rank _ | cta _ | thread _ _ _ => simp at hp
    | group ct g =>
      rcases ct with ⟨r, pid⟩
      cases pid with
      | nil => simp at hp
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp at hp
        | nil =>
          dsimp only at hp
          split_ifs at hp <;> simp at hp
  have hStep : ∀ {u w : Config ExtPC} {ch : Choice},
      Inv u → step (extRingLaunch S v) u ch w → Inv w := by
    intro u w ch ⟨hPend, hWait, hHist⟩ hst
    cases hst with
    | @segment a pc seg mem atPC =>
      refine ⟨hPend, ?_, ?_⟩
      · intro b h t k hp
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self] at hp
          cases hn : ((extRingLaunch S v).program b).next pc u.mem with
          | finish => simp [hn, Next.cursor] at hp
          | emitGroup h' t' k' =>
            simp [hn, Next.cursor] at hp
            rcases hp with ⟨rfl, rfl, _⟩
            exact extRingLaunch_emit_site_lowered S v hv b pc u.mem h' t' k' hn
        · simp only [Function.update_of_ne hb] at hp
          exact hWait b h t k hp
      · intro x hx a' e' he
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hHist x hx a' e' he
        · cases he
    | @fire a h t k final values atPC owned events =>
      obtain ⟨rfl, ch0, s0, d0, site0, hAg0, hHAg0, hSite0⟩ := hWait a h t k atPC
      cases events with
      | @cons _ _ mem pend _ _ _ _ _ _ _ f1 frest =>
        cases frest
        have hPend' : pend = [] := by
          cases f1 with
          | initiate _ _ _ => cases hSite0
          | _ => exact hPend
        refine ⟨hPend', ?_, ?_⟩
        · intro b h' t' k' hp
          by_cases hb : b = a
          · subst hb; simp at hp
          · simp only [Function.update_of_ne hb] at hp
            exact hWait b h' t' k' hp
        · intro x hx a' e' he
          rw [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hHist x hx a' e' he
          · simp [Occurrence.event?] at he
            rcases he with ⟨rfl, rfl⟩
            exact ⟨ch0, s0, d0, site0, hHAg0.trans hAg0, hSite0⟩
    | @deliver pre post o _ _ hEq =>
      rw [hPend] at hEq; cases pre <;> cases hEq
  have hReach : ∀ {u w : Config ExtPC} {sc : Schedule},
      Inv u → Run (extRingLaunch S v) u sc w → Inv w := by
    intro u w sc hu hr
    induction hr with
    | nil => exact hu
    | cons hst _ ih => exact ih (hStep hu hst)
  exact (hReach hInit hRun).2.2

/-- **K25 (`dispatch_main`) run-level address and call-site link** for any `ExtendedDispatchParams`
and any supported variant (`repairedExtVariant`, `unrepairedHeadModeExtVariant`,
`unmodifiedOffsetLdRingVariant`). -/
theorem extendedDispatch_run_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (σ₀ : DistState) (sched : Schedule) (f : Config ExtPC)
    (hRun : Run (extendedDispatchLaunch E v) ((extendedDispatchLaunch E v).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      ∃ (ch : Fin (extK25Schema E).numChannels)
        (s d : Fin (extK25Schema E).numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        ExtSiteLowered (extK25Schema E) v ch s d site e :=
  extRingLaunch_run_history_site_lowered (extK25Schema E) v hv σ₀ sched f hRun

/-- **K26 (`cached_dispatch_main`) run-level address and call-site link** for any
`ExtendedDispatchParams` and any supported variant. -/
theorem extendedCachedDispatch_run_site_lowered (E : ExtendedDispatchParams) (v : ExtVariant)
    (hv : SupportedRingVariantModes v) (σ₀ : DistState) (sched : Schedule) (f : Config ExtPC)
    (hRun : Run (extendedCachedDispatchLaunch E v)
      ((extendedCachedDispatchLaunch E v).initial σ₀) sched f) :
    ∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
      ∃ (ch : Fin (extK26Schema E).numChannels)
        (s d : Fin (extK26Schema E).numRanks) (site : DispatchSite),
        a = siteAgent ch.val s.val d.val site ∧
        ExtSiteLowered (extK26Schema E) v ch s d site e :=
  extRingLaunch_run_history_site_lowered (extK26Schema E) v hv σ₀ sched f hRun

/-! ## 4. Site Address Separation & Concrete Non-Vacuity Witnesses -/

/-- Exact region name targeted by each control/metadata call site. -/
def ctrlSiteRegion : DispatchSite → Option String
  | .sStartOff | .rWaitStart | .rLdStart => some "channel_start_offset"
  | .sEndOff | .rWaitEnd | .rLdEnd       => some "channel_end_offset"
  | .sSendHead                           => some "send_head"
  | .sWaitHead | .rStHead                => some "channel_head_idx"
  | .sTail | .rWaitTail                  => some "channel_tail_idx"
  | .rLdRankPrefix                       => some "rank_prefix_matrix"
  | .rStRecvChOff                        => some "recv_channel_offset"
  | .sWriteField | .rLdField | .rStOut   => none

/-- Every event lowered at a control/metadata site targets the exact region named by
`ctrlSiteRegion site`, and ring/output sites never alias any control/metadata region. -/
theorem extSiteLowered_addr_region (S : ExtRingSchema) (v : ExtVariant)
    (ch : Fin S.numChannels) (s d : Fin S.numRanks) (site : DispatchSite) (e : Event)
    (h : ExtSiteLowered S v ch s d site e) :
    match ctrlSiteRegion site, eventAddr? e with
    | some rname, some p => p.region.name = rname
    | none, some p => ¬ IsExtMetaAddr p
    | _, none => True := by
  cases h with
  | sStartOff _ => rfl
  | sEndOff _ => rfl
  | sSendHead _ _ => rfl
  | sWaitHead _ _ => rfl
  | sWriteField slot _ f _ _ => exact S.slotAddr_not_meta ch.val s.val d.val slot f
  | sTail _ => rfl
  | rLdRankPrefix => rfl
  | rWaitStart _ => rfl
  | rLdStartRepaired _ _ => rfl
  | rLdStartUnmodified _ _ => rfl
  | rStRecvChOff => rfl
  | rWaitEnd _ => rfl
  | rLdEndRepaired _ _ => rfl
  | rLdEndUnmodified _ _ => rfl
  | rWaitTail _ _ _ _ _ => rfl
  | rLdField slot _ f _ _ => exact S.slotAddr_not_meta ch.val s.val d.val slot f
  | rStOut row f => exact S.outAddr_not_meta d.val row f
  | rStHeadRepaired _ _ => rfl
  | rStHeadUnrepaired _ _ => rfl

/-- Zero-binder concrete witness for **K25 address & call-site link** at
`numRanks = 2, numChannels = 2, hidden = 2, chunk = 2, ringCap = 2`: exhibits a complete,
race-free K25 run whose every history event is address- and site-linked to `dispatch.py`. -/
theorem concreteExtSiteLink_k25_nonVacuous (σ' : DistState) :
    ∃ sched f,
      Run (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial
          (witnessExtDispatchState concreteExtWitnessParams σ')) sched f ∧
      Complete f ∧
      ¬ DataRace (extendedDispatchLaunch concreteExtWitnessParams repairedExtVariant) f.history ∧
      (∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin (extK25Schema concreteExtWitnessParams).numChannels)
          (s d : Fin (extK25Schema concreteExtWitnessParams).numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          ExtSiteLowered (extK25Schema concreteExtWitnessParams) repairedExtVariant ch s d site e) := by
  obtain ⟨_, sched, f, hRun, hDone, hNoRace, _⟩ := concreteExtWitness_k25_nonVacuous σ'
  exact ⟨sched, f, hRun, hDone, hNoRace,
    extendedDispatch_run_site_lowered concreteExtWitnessParams repairedExtVariant
      repairedRingVariant_supported _ sched f hRun⟩

/-- Zero-binder concrete witness for **K26 address & call-site link** at
`numRanks = 2, numChannels = 2, hidden = 2, chunk = 2, ringCap = 2`: exhibits a complete,
race-free K26 run whose every history event is address- and site-linked to `dispatch.py`. -/
theorem concreteExtSiteLink_k26_nonVacuous (σ' : DistState) :
    ∃ sched f,
      Run (extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant)
        ((extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant).initial
          (witnessExtCachedDispatchState concreteExtWitnessParams σ')) sched f ∧
      Complete f ∧
      ¬ DataRace (extendedCachedDispatchLaunch concreteExtWitnessParams repairedExtVariant) f.history ∧
      (∀ x ∈ f.history, ∀ a e, x.event? = some (a, e) →
        ∃ (ch : Fin (extK26Schema concreteExtWitnessParams).numChannels)
          (s d : Fin (extK26Schema concreteExtWitnessParams).numRanks) (site : DispatchSite),
          a = siteAgent ch.val s.val d.val site ∧
          ExtSiteLowered (extK26Schema concreteExtWitnessParams) repairedExtVariant ch s d site e) := by
  obtain ⟨_, sched, f, hRun, hDone, hNoRace, _⟩ := concreteExtWitness_k26_nonVacuous σ'
  exact ⟨sched, f, hRun, hDone, hNoRace,
    extendedCachedDispatch_run_site_lowered concreteExtWitnessParams repairedExtVariant
      repairedRingVariant_supported _ sched f hRun⟩

/-! ## 5. Axiom and Trust Audits -/

#axiomsClean extSiteLowered_implies_backed
#axiomsClean extRingLaunch_emit_site_lowered
#axiomsClean extRingLaunch_run_history_site_lowered
#axiomsClean extendedDispatch_run_site_lowered
#axiomsClean extendedCachedDispatch_run_site_lowered
#axiomsClean extSiteLowered_addr_region
#axiomsClean concreteExtSiteLink_k25_nonVacuous
#axiomsClean concreteExtSiteLink_k26_nonVacuous

/--
info: Trust assumptions used by extSiteLowered_implies_backed:
  none
-/
#guard_msgs in #print_trust_assumptions extSiteLowered_implies_backed

/--
info: Trust assumptions used by extRingLaunch_emit_site_lowered:
  none
-/
#guard_msgs in #print_trust_assumptions extRingLaunch_emit_site_lowered

/--
info: Trust assumptions used by extRingLaunch_run_history_site_lowered:
  none
-/
#guard_msgs in #print_trust_assumptions extRingLaunch_run_history_site_lowered

/--
info: Trust assumptions used by extendedDispatch_run_site_lowered:
  none
-/
#guard_msgs in #print_trust_assumptions extendedDispatch_run_site_lowered

/--
info: Trust assumptions used by extendedCachedDispatch_run_site_lowered:
  none
-/
#guard_msgs in #print_trust_assumptions extendedCachedDispatch_run_site_lowered

/--
info: Trust assumptions used by extSiteLowered_addr_region:
  none
-/
#guard_msgs in #print_trust_assumptions extSiteLowered_addr_region

/--
info: Trust assumptions used by concreteExtSiteLink_k25_nonVacuous:
  none
-/
#guard_msgs in #print_trust_assumptions concreteExtSiteLink_k25_nonVacuous

/--
info: Trust assumptions used by concreteExtSiteLink_k26_nonVacuous:
  none
-/
#guard_msgs in #print_trust_assumptions concreteExtSiteLink_k26_nonVacuous

end VeriTile.Bench.TileScaleDeepEPV1.ParametricSiteLink
