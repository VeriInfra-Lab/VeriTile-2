# Content-fingerprint re-sign of the frozen tables (#669)

Refs #669, PR #1289. This records the table change that moves
`FrozenStatements.tsv` and `FrozenDefinitions.tsv` to the content-fingerprint
format of #669 (the method the user approved on 2026-12-02, option C), and the
proof that was promised for it: on one tree, the old algorithm reproduces the
old tables and the new algorithm produces the new ones.

The user re-signed the recomputed tables on 2026-12-08 (decision list fp),
without accepting any increment: the recomputation had to match the signed
package byte for byte. Signing text, appended to the `signed` column of the six
re-signed statement rows:

> 2026-12-08, content fingerprints (#669, PR #1289), re-signed by the user (decision list fp)

## Tree

PR #1289 at `bc0522e3b80365d5bb14b3f22949ccdc61a65f5c`, merged with `main`
`acbe87788c344aeac93ed96e4329e525da6c6b53`. The tables do not feed the Lean
build, so the commit that adds them has the same Lean tree as this merge.

- Old checker: `scripts/check_frozen_statements.py` as of `acbe87788` (main).
- New checker: `scripts/check_frozen_statements.py` of this PR.

Every run below used copies of the tables. No run used `--fill` or
`--accept-definitions` on the recorded tables.

## Runs

| # | Checker | Tables (copies) | Command | Exit | Result |
| --- | --- | --- | --- | ---: | --- |
| 1 | old | old, read only | `python3 <old checker> --tsv S.old --definitions D.old --jobs 32` | 0 | `[ok] 164 frozen statement(s) and 4634 definition(s)` (80 s) |
| 2 | new | old, read only | `python3 scripts/check_frozen_statements.py --tsv S.old --definitions D.old --jobs 32` | 1 | expected: 6 statements changed, 397 definitions changed, 46 private rows not recorded under their new key, 1,977 rows no longer depended on (163 s) |
| 3 | new | old, with the six statement digests set to `-` | `python3 scripts/check_frozen_statements.py --tsv S.fill --definitions D.fill --fill --accept-definitions --jobs 32` | 0 | `[ok] 164 frozen statement(s) and 2703 definition(s)` (150 s) |
| 4 | new | output of run 3, read only | `python3 scripts/check_frozen_statements.py --tsv S.new --definitions D.new --jobs 32` | 0 | `[ok] 164 frozen statement(s) and 2703 definition(s)` |

The read-only copies had the same sha256 after each run as before it. The error
list of run 2 is line for line the one in the signed package.

## Hashes

| Table | sha256 |
| --- | --- |
| Old `FrozenStatements.tsv` (main, 172 lines) | `c9ac5cb0378e41c91f9222fd46af28a1584fc276fbe3da264b2c4ab066d6ad0b` |
| Old `FrozenDefinitions.tsv` (main, 4,634 rows) | `a1f0a419196b4095e471636d90dcccb949a455a9498f741042079f3f795f6a27` |
| New `FrozenStatements.tsv` from run 3, before the signing text | `e6868c4d93e9ce28f163fd8200c019f0c929658ea07447c6fe2eb81e5fc8b7c3` |
| New `FrozenStatements.tsv` as committed, with the signing text | `a67f8b6d4034774e845137c2bd31e3bc43415b92c98f9d8f25dc9425112c4e6f` |
| New `FrozenDefinitions.tsv` from run 3, as committed (2,703 rows) | `80c5e34121d36aa9c3d5ae34539d3a8a5c4da5b146e7ac08c6da9b5a412526b3` |

Run 3's two tables are byte-identical to the ones in the signed package
(`e6868c4d…` and `80c5e341…`). The committed statement table differs from run
3's only by the signing text at the end of the `signed` column of the six rows
below; the `statement`, `module` and `sha256` columns are identical. The
`signed` column is not part of any fingerprint.

## What changed

- **Statements: 6 new digests.** All in `VeriTile.Bench.NanoGPT.CrossEntropy`
  (module `bench.nanogpt.cross_entropy.Spec`). Their types name private
  constants of `Spec.lean`, which the new format records as
  `_private._.0.<name>`.

  | Statement | Old sha256 | New sha256 |
  | --- | --- | --- |
  | `concrete_two_active_forward` | `280f36d3dd6b046bcac993d9e2465799f57e0a2fe3d8a07388b7d72c96e8a038` | `5d3daa98aa8e18b6e5f3d099a7927e417d3e92478764a668450a2a4be9e33520` |
  | `concrete_two_active_backward` | `2e3f9bde16c3c486d2cb3d0f29f034aa3dd9416bbdf8b8513eb0f9b7e708c670` | `5673f92c16fda9d02bd52ce32f0d578c809b182462147815859677ecaafba0a2` |
  | `concrete_mixed_forward` | `34dbfcca65c6be8f79e75d404339659db9e6658727a37a1c798200dfd32fe766` | `f3abde67787935b427809e6defffd8029f54afd92d6a71e49d284da66e02fbd2` |
  | `wrong_ignoreIndex_differs` | `19cbb8e60ada6dad18de48563b5ecc8d1be97a469ac305e3e2a8a2e2e6025936` | `0de3d6c862d03a45757c8b5480afa021996a339fd2165ff57abb3cf21a9600fe` |
  | `wrong_denominator_N_differs` | `138ec72ed1c01c8ea86ff2b6873fda65ae4eca1980ac4c743d34e9dabf7624f5` | `d8d28ab03592412e055ff6d22182ce292fbfbb17052cfb952ab15433c9d1f8ed` |
  | `concrete_allIgnored` | `a080bfb640679a4023c6f4f8f84a95653b3af3cd6077c36fec46cae66b63ebff` | `5a716cc04aca0473126400dc599bbec94943cdc4ee79efb203642a90bee69d7d` |

- **Definitions: 397 new digests** (same names; their text references a
  generated auxiliary or private constant, now folded in by content).
- **Definitions: 46 private rows re-keyed** from `_private.<Module>.0.<name>`
  to `_private._.0.<name>` (26 of them also with a new digest).
- **Definitions: 1,977 rows deleted:** 378 matchers, 86 sparse eliminators,
  1,446 `_proof_N`/`_aux_N` theorems, 21 auxiliaries under old private keys,
  and the 46 old private keys above. Each deleted auxiliary is referenced by
  content from a kept row or a signed statement.

449 rows re-signed (6 + 397 + 46), 4,634 definition rows down to 2,703.

## Base check

`scripts/local_gate.sh` unsets `VERITILE_FROZEN_OVERRIDE`, so its
`check_frozen_base.py` line fails on this change by design: 2,380 rows
(6 statements, 397 changed and 1,977 deleted definitions) differ from `main`.
The re-sign batch is checked in a separate run that names exactly those rows
(see `VeriTile/Staging/README.md`):

```sh
VERITILE_FROZEN_OVERRIDE=<the 2,380 names> python3 scripts/check_frozen_base.py --main <main>
```

The 46 new private keys are new rows and need no override.

## Checks on the committed tables

| Command | Exit | Result |
| --- | ---: | --- |
| `python3 scripts/check_frozen_statements.py --jobs 32` | 0 | `[ok] 164 frozen statement(s) and 2703 definition(s)` |
| `VERITILE_FROZEN_OVERRIDE=<2,380 names> python3 scripts/check_frozen_base.py --main <main>` | 0 | 2,380 `[override]` rows; `164 FrozenStatements.tsv row(s), 0 new; 4634 FrozenDefinitions.tsv row(s), 46 new` |
| `python3 scripts/check_frozen_base.py --main <main>` (no override, as in the gate) | 1 | expected: the same 2,380 rows refused |
| `python3 scripts/check_frozen_witnesses.py` | 0 | `158 witnessed signed rows ... 3 closed rows witness themselves` |
