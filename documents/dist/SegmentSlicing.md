# Segment Slicing and Agent View Spelling (S3.3)

This note documents the S3.3 body-spelling contract for [`BodySpelling.statements`](../../VeriTile/Dist/Slice.lean),
[`ViewName.address`](../../VeriTile/Dist/State.lean), and the signed segment bridge in
[`VeriTile/Dist/SegmentBridge.lean`](../../VeriTile/Dist/SegmentBridge.lean)
(following the user's 2026-12-01 sign-off decision for #45, list `ar`, option (a), tracked in #921).

## Region-tag layout by agent kind

`ViewName.spaceAt` in [`VeriTile/Dist/State.lean`](../../VeriTile/Dist/State.lean) assigns space tags per agent kind:

| Agent kind | Tag `0` | Inner tags (`innerCount`) | Peer-global tags |
| --- | --- | --- | --- |
| `.cta c`, `.group c _` | `.global c.rank` | `1`: `.shared c`, `2`: `.fragment c`, `3`: `.barrier c`, `4`: `.tmem c` (`4`) | `i + 5`: `.global (peer c.rank i)` |
| `.thread c _ t` | `.global c.rank` | `1..4` as above, `5`: `.local c t` (`5`) | `i + 6`: `.global (peer c.rank i)` |
| `.rank r` | `.global r` | none (`0`) | `i + 1`: `.global (peer r i)` |

Because `.cta` and `.thread` place peer globals at different offsets (`i + 5` vs `i + 6`),
`BodySpelling.enclosingCTA` respells literal region operands from `.cta c` to `.thread c g t`
via `ViewName.respellRegion` when slicing an enclosing CTA body onto a `.thread` agent
([`VeriTile/Dist/Slice.lean`](../../VeriTile/Dist/Slice.lean)).

## Rank default spelling (R3, decision list `ar`, option (a))

Under the default spelling `BodySpelling.enclosingCTA`:

- On a `.rank r` agent, `BodySpelling.enclosingCTA.statements (.rank r) code` leaves `code` **unchanged**
  (only `.thread c g t` triggers `ViewName.respellRegion`).
- Because `.rank r` has no CTA-local spaces (`innerCount (.rank r) = 0`), any CTA-spelled region
  operand carrying a non-zero tag is decoded under `spaceAt (.rank r) (i + 1) = .global (peer r i)`.
  In particular, a CTA's `.shared` spelling (tag `1`) executed as `.rank r` names a peer's global
  cell `.global (peer r 0)` rather than a CTA shared cell (and CTA tags `2..4` similarly name peer
  global cells, while CTA peer-global tags `i + 5` shift to `peer r (i + 4)`). This is the
  pre-sign reader's finding R3.
- Per the user's 2026-12-01 decision (list `ar`, option (a): "keep and document"), this default
  behavior is retained without changing any frozen S3.3 definition or statement.
- **Current client invariant:** no client places a CTA body at a `.rank` agent today. The
  distributed frontend projection returns `none` whenever `args.agent.cta? = none`
  (`agentProgram_run_rank` and `projectFlat_rank` in
  [`VeriTile/Staging/Dist/TritonDistProgram.lean`](../../VeriTile/Staging/Dist/TritonDistProgram.lean)),
  and the segment footprint soundness theorem `Segment.ofStmts_footprintSound_of_cta` in
  [`VeriTile/Dist/SegmentBridge.lean`](../../VeriTile/Dist/SegmentBridge.lean) explicitly requires
  `a.cta? = some c`. Callers that construct a body already spelled in the executing agent's own
  view pass `BodySpelling.executingAgent`.
