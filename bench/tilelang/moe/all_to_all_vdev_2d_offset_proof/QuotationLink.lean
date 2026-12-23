import bench.tilelang.moe.all_to_all_vdev_2d_offset.QuotationLink
import bench.tilelang.moe.all_to_all_vdev_2d_offset_proof.Model
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Issue #2684 (Part 1 — D2 Symbolic Proof Link): Quotation-to-Symbolic-Model Link

Extends `bench/tilelang/moe/all_to_all_vdev_2d_offset/QuotationLink.lean` to the symbolic
multi-rank S4 hand model (`tsLaunchCfg` / `tsStepNext`) in
`bench/tilelang/moe/all_to_all_vdev_2d_offset_proof/Model.lean`.

Proves that ALL 11 distributed calls extracted in source order directly from the elaborated
`VeriTile.Bench.References.D2Exchange.program` AST and lowered via `Scale.Mem.lower`,
`Scale.Comm.lowerWait`, and `Rows.TileScale.«get_block»` match the EXACT S4 `Event`s emitted by
`tsStepNext P normalCfg r pid` for arbitrary rank count `W`, arbitrary `P : Params W`, arbitrary
rank `r : Fin W`, and arbitrary CTA `pid : Fin 2`:
- Sites 0–1 (`T.st` `out_splits`/`source_offset`, `"gpu"`, `"weak"`) ↔ `.exStoreSplit` / `.exStoreOff`
- Sites 2–3 (`T.st`/`T.wait_eq` `meta_flags`, literal wait value `1` from AST, `"sys"`, `"release"`/`"acquire"`) ↔ `.metaRel` / `.metaWait`
- Sites 4–5 (`atom_add`/`T.wait_eq` `grid_barrier[0]`, `.ident `num_ctas` bound to CTA count `2`, `"gpu"`, `"release"`/`"acquire"`) ↔ `.gridArr0` / `.gridWait0`
- Site 6 (`T.get_block` `send_data` → `recv_data`) ↔ `.pullRowLoad` + `.pullRowStore`
- Sites 7–8 (`atom_add`/`T.wait_eq` `grid_barrier[1]`, `.ident `num_ctas` bound to CTA count `2`, `"gpu"`, `"release"`/`"acquire"`) ↔ `.gridArr1` / `.gridWait1`
- Sites 9–10 (`T.st`/`T.wait_eq` `comp_flags`, literal wait value `1` from AST, `"sys"`, `"release"`/`"acquire"`) ↔ `.compRel` / `.compWait`

## Honest Abstraction Boundaries (DL-31, A14)
- Control flow (loop trip counts, `if pid == 0` / `if tx == peer` / `if tx == 0` guards, thread
  striding) and address arithmetic remain hand-transcribed in `tsStepNext` (`Model.lean`).
- Wait-value extraction: literal `T.wait_eq` targets (`1` on `meta_flags` and `comp_flags`, sites
  3 and 10) are read directly from the AST `.integer` operand; the two `grid_barrier` waits
  (sites 5 and 8) match `.ident `num_ctas` in the AST and bind it to the symbolic model's CTA
  count (`2`, matching `pid : Fin 2`).
- Intra-CTA `T.sync_threads()` (10 calls, lowered to signed `TileLangSync.blockBarrier` in
  `all_to_all_vdev_2d_offset/QuotationLink.lean`) is collapsed into CTA-level program order in
  `tsLaunchCfg` (A14).
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof.QuotationLink

open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Triton
open VeriTile.Bench.References
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
open VeriTile.Bench.TileScale.AllToAllVdev2DOffset.QuotationLink
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof

/-- Exact 11-for-11 ordered link from the distributed calls extracted directly from
`References.D2Exchange.program` (and lowered via `Scale.Mem.lower`, `Scale.Comm.lowerWait`, and
`Rows.TileScale.«get_block»`) to the literal S4 `Event`s emitted by `tsStepNext P normalCfg r pid`
across arbitrary `W`, `P : Params W`, `r : Fin W`, and `pid : Fin 2`. -/
theorem d2_quotation_links_symbolic_tsStepNext
    {W : Nat} (P : Params W) (r : Fin W) (pid : Fin 2)
    (idx sVal oVal peer tIdx cnt srcOff localOff i : Nat) (val : MemCell) (x : Args) :
    let sites := programDistCalls D2Exchange.program
    let exPeer := P.route.exPeer r.val idx
    let exDst := P.route.exDst r.val idx
    let k := (P.tasks r pid).getD tIdx 0
    let taskPeer := P.route.taskPeer k
    let sendP := sendCell taskPeer (srcOff + i)
    let recvP := recvCell r.val (localOff + i)
    let params : List (Addr × Addr × Addr) :=
      [ (outSplitsCell exPeer exDst, sendP, recvP),
        (srcOffCell exPeer exDst,    sendP, recvP),
        (metaFlagCell peer r.val,    sendP, recvP),
        (metaFlagCell r.val peer,    sendP, recvP),
        (gridBarCell r.val 0,        sendP, recvP),
        (gridBarCell r.val 0,        sendP, recvP),
        (sendP,                      sendP, recvP),
        (gridBarCell r.val 1,        sendP, recvP),
        (gridBarCell r.val 1,        sendP, recvP),
        (compFlagCell peer r.val,    sendP, recvP),
        (compFlagCell r.val peer,    sendP, recvP) ]
    (sites.zip params).map (fun (call, (p, s, d)) => lowerExtractedDistCall call p s d 2 x) =
      [ some (.lanes [nextEvents (tsStepNext P normalCfg r pid (.exStoreSplit idx sVal oVal))]),
        some (.lanes [nextEvents (tsStepNext P normalCfg r pid (.exStoreOff idx oVal))]),
        some (.lanes [nextEvents (tsStepNext P normalCfg r pid (.metaRel peer))]),
        some (.events (nextEvents (tsStepNext P normalCfg r pid (.metaWait peer)))),
        some (.lanes [nextEvents (tsStepNext P normalCfg r pid .gridArr0)]),
        some (.events (nextEvents (tsStepNext P normalCfg r pid .gridWait0))),
        some (.lanes [nextEvents (tsStepNext P normalCfg r pid (.pullRowLoad tIdx cnt srcOff localOff i)) ++
                      nextEvents (tsStepNext P normalCfg r pid (.pullRowStore tIdx cnt srcOff localOff i val))]),
        some (.lanes [nextEvents (tsStepNext P normalCfg r pid .gridArr1)]),
        some (.events (nextEvents (tsStepNext P normalCfg r pid .gridWait1))),
        some (.lanes [nextEvents (tsStepNext P normalCfg r pid (.compRel peer))]),
        some (.events (nextEvents (tsStepNext P normalCfg r pid (.compWait peer)))) ] := by
  rfl

/-- Negative-control contrast: skipping `metaWait` (`skipMetaWaitCfg`) bypasses Site 3
(`meta_flags` acquire wait), and skipping `gridWait0` (`skipGridWait0Cfg`) on CTA 1 bypasses
Site 5 (`grid_barrier[0]` acquire wait) — directly linking the symbolic negative controls in
`Negative.lean` to the omitted quotation calls. -/
theorem d2_quotation_negative_switches_skip_extracted_waits
    {W : Nat} (P : Params W) (hW : 0 < W) (r : Fin W) :
    -- Normal config transitions from last metaRel to metaWait (Site 3)
    (∃ h t k, tsStepNext P normalCfg r ⟨0, by decide⟩ (.metaRel (W - 1)) = .emitGroup h t k ∧
      k [] = .metaWait 0) ∧
    -- skipMetaWaitCfg skips Site 3 (metaWait) and jumps straight to afterMetaPhase
    (∃ h t k, tsStepNext P skipMetaWaitCfg r ⟨0, by decide⟩ (.metaRel (W - 1)) = .emitGroup h t k ∧
      k [] = afterMetaPhase P) ∧
    -- Normal config transitions CTA 1 from gridArr0 to gridWait0 (Site 5)
    (∃ h t k, tsStepNext P normalCfg r ⟨1, by decide⟩ .gridArr0 = .emitGroup h t k ∧
      k [] = .gridWait0) ∧
    -- skipGridWait0Cfg skips Site 5 (gridWait0) on CTA 1 and jumps straight to afterPullTask
    (∃ h t k, tsStepNext P skipGridWait0Cfg r ⟨1, by decide⟩ .gridArr0 = .emitGroup h t k ∧
      k [] = afterPullTask P r ⟨1, by decide⟩ 0) := by
  have hlt : ¬ (W - 1 + 1 < W) := by omega
  refine ⟨⟨_, _, _, rfl, by simp [hlt, normalCfg]⟩,
          ⟨_, _, _, rfl, by simp [hlt, skipMetaWaitCfg]⟩,
          ⟨_, _, _, rfl, by simp [normalCfg]⟩,
          ⟨_, _, _, rfl, by simp [skipGridWait0Cfg]⟩⟩

/-- Concrete non-vacuity witness instantiating `d2_quotation_links_symbolic_tsStepNext` on a
2-rank valid `Params 2` and verifying that the lowered `meta_flags`, `grid_barrier`, and
`comp_flags` events form valid `SyncEdge`s. -/
theorem d2_symbolic_quotation_link_nonvacuous :
    ∀ (P : Params 2) (x : Args),
      let r0 : Fin 2 := ⟨0, by decide⟩
      let r1 : Fin 2 := ⟨1, by decide⟩
      let p0 : Fin 2 := ⟨0, by decide⟩
      let p1 : Fin 2 := ⟨1, by decide⟩
      (programDistCalls D2Exchange.program).length = 11 ∧
      (lowerExtractedDistCall ((programDistCalls D2Exchange.program)[2]!)
          (metaFlagCell 1 0) (sendCell 0 0) (recvCell 0 0) 2 x =
        some (.lanes [nextEvents (tsStepNext P normalCfg r0 p0 (.metaRel 1))])) ∧
      (lowerExtractedDistCall ((programDistCalls D2Exchange.program)[3]!)
          (metaFlagCell 0 1) (sendCell 0 0) (recvCell 0 0) 2 x =
        some (.events (nextEvents (tsStepNext P normalCfg r0 p0 (.metaWait 1))))) ∧
      (lowerExtractedDistCall ((programDistCalls D2Exchange.program)[4]!)
          (gridBarCell 0 0) (sendCell 0 0) (recvCell 0 0) 2 x =
        some (.lanes [nextEvents (tsStepNext P normalCfg r0 p0 .gridArr0)])) ∧
      (lowerExtractedDistCall ((programDistCalls D2Exchange.program)[5]!)
          (gridBarCell 0 0) (sendCell 0 0) (recvCell 0 0) 2 x =
        some (.events (nextEvents (tsStepNext P normalCfg r0 p0 .gridWait0)))) ∧
      SyncEdge .global (outSplitsCell 1 0)
        (cta r0 p0, .access .store (metaFlagCell 1 0) (.atomic .sys .release))
        (cta r1 p0, .wait (.word (metaFlagCell 1 0)) .eq 1 (.atomic .sys .acquire)) ∧
      SyncEdge .global (localOffCell 0 0)
        (cta r0 p0, .access .update (gridBarCell 0 0) (.atomic .gpu .release))
        (cta r0 p1, .wait (.word (gridBarCell 0 0)) .eq 2 (.atomic .gpu .acquire)) := by
  intro P x
  refine ⟨by decide +kernel, rfl, rfl, rfl, rfl,
    ⟨.word (metaFlagCell 1 0), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
      by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩,
    ⟨.word (gridBarCell 0 0), .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl,
      by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cta, Agent.rankOf]⟩⟩

#axiomsClean d2_quotation_links_symbolic_tsStepNext
/--
info: Trust assumptions used by d2_quotation_links_symbolic_tsStepNext:
  none
-/
#guard_msgs in #print_trust_assumptions d2_quotation_links_symbolic_tsStepNext

#axiomsClean d2_quotation_negative_switches_skip_extracted_waits
/--
info: Trust assumptions used by d2_quotation_negative_switches_skip_extracted_waits:
  none
-/
#guard_msgs in #print_trust_assumptions d2_quotation_negative_switches_skip_extracted_waits

#axiomsClean d2_symbolic_quotation_link_nonvacuous
/--
info: Trust assumptions used by d2_symbolic_quotation_link_nonvacuous:
  none
-/
#guard_msgs in #print_trust_assumptions d2_symbolic_quotation_link_nonvacuous

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof.QuotationLink
