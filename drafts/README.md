# Drafts (2026-12-02), not for merge

These are probes supplied by the project owner with their decisions of 2026-12-02. They are references for the implementing PRs; they are not part of `main`.

- `t02/` (#152, PR #910):
  - `ProbeDRF.lean`: theorem `source_drf`, all-schedule race freedom. It uses `open private` on #910's lemmas, so when moving it into the PR, make those lemmas non-private or put the proof in `Race.lean`.
  - `ProbeSound.lean`: `¬ SoundLaunch (sourceLaunch 2 1 w)`. The program ignores the agent, so the launch must emit events only when `j.owner = a`.
  - `ProbeInst.lean`: `initial_not_result`, for the sign-off package.
- `ay/ProbeAY.lean` (#70/#66): theorem `moeCombine_token_scaled`. Its `Inst` section is an instance with an unrouted token and can be committed as is.
- `669/` (#669): `Dump.lean` (it writes `corpus.raw`), `Probe.lean`, `grp.py` and `mine.py`. They reproduce the owner's count: 329 rows re-signed, 1,593 rows deleted, 0 statement rows. The 68 MB corpus is not committed; regenerate it with `Dump.lean`.
