#!/usr/bin/env python3
"""Check DL-09's ledger census and generate the paper table (#1697).

The default static check compares with the versioned print snapshot (204 distributed prints
plus the generated-launch prints of K22–K28).
After building the signed clients, independently replay the actual prints:
  python3 scripts/check_source_trust.py --probe > /tmp/source-trust.lean
  lake env lean /tmp/source-trust.lean > /tmp/source-trust.log
  python3 scripts/check_source_trust.py --prints /tmp/source-trust.log
"""
import argparse
import csv
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
ROWS = [f"K{i}" for i in (*range(1, 20), 21)] + [f"D{i}" for i in range(1, 7)]
# Generated-launch rows join after K21 once signed; only they may cite these clients (owner list 87 item 5).
GENERATED = [f"K{i}" for i in range(22, 29)]
GENERATED_MODULES = ("bench.tilelang.deepep_v1.", "bench.tilelang.deepep_v1_combine.")
DISTRIBUTED = 204
# Signed tutorial rows outside the 26-row census: K20 (owner list 80 item 9 (1)).
OUTSIDE = {503, 504, 505}
EXPORT = "documents/generated/SourceTrust.md"
TABLE = "documents/dist/SourceTrust.tsv"
SNAPSHOT = "documents/dist/SourceTrustPrints.tsv"
FROZEN = "documents/dist/FrozenStatements.tsv"
REGISTRY = "documents/dist/PrimitiveSources.md"
LEDGER = "documents/TargetLedger.md"


def records(text, header):
    reader = csv.reader((s for s in text.splitlines() if not s.startswith("#")),
                        delimiter="\t", quoting=csv.QUOTE_NONE)
    if next(reader, []) != header.split():
        raise ValueError(f"expected columns {header}")
    return list(reader)


def clients(text):
    return {name: mod for name, mod, _, _ in records(text, "statement module sha256 signed")
            if mod.startswith(("bench.dist.", "tests.lean.dist.", *GENERATED_MODULES))}


def probe(signed):
    imports = sorted(set(signed.values()) | {"VeriTile.Dist.Meta.PrintTrustAssumptions"})
    return "\n".join([f"import {m}" for m in imports] +
                     [f"#print_trust_assumptions {n}" for n in signed])


def raw_prints(log):
    outputs = {}
    for name, block in re.findall(r"^Trust assumptions used by ([^:\n]+):\n((?:  .+\n)+)",
                                  log + "\n", re.M):
        if name in outputs:
            raise ValueError(f"duplicate trust print for {name}")
        outputs[name] = ",".join(line.split()[0] for line in block.splitlines())
    return outputs


def aliases(document):
    result = {name: "registry:" + key for key, name in
              re.findall(r"^### (A\d+) `(\w+)`", document, re.M)}
    result.update(same_rank_current_stream_order="B3(b):C", same_rank_stream_join_order="B3(b):J",
                  host_barrier_on_stream="record:H", documented_atomic_update_lowering="registry:N5′",
                  warp_quiet_completes_warp_calls="registry:A13")
    return result


def ledger_ids(text, alias):
    result = {code for name, code in alias.items() if name in text}
    result.update("registry:" + x for x in re.findall(r"\bA\d+\b|N5′", text))
    result.update("model:" + x for x in re.findall(r"\bML\d+\b", text))
    # Bare D numbers can denote MoE files. Require decision context.
    for group in re.findall(r"(?i)\bdecisions?[: ]+((?:D\d+\b(?:,? (?:and )?)?)+)", text):
        result.update("decision:" + x for x in re.findall(r"D\d+", group))
    if "§5.9" in text or "HostBarrier" in text or "record:H" in text:
        result.add("record:H")
    if "B3(b)" in text:
        if re.search(r"B3\(b\)(?: stream-join|[: ]+J\b)", text):
            result.add("B3(b):J")
        if re.search(r"B3\(b\)(?: current-stream|[: ]+C\b)", text):
            result.add("B3(b):C")
        if not result.intersection({"B3(b):C", "B3(b):J"}):
            result.add("B3(b)")
    return result


def expand(spec):
    result = set()
    if spec != "-":
        for part in spec.split(","):
            first, _, last = part.partition("-")
            values = set(range(int(first), int(last or first) + 1))
            if not values or values & result:
                raise ValueError(f"invalid signed ID range {spec}")
            result.update(values)
    return result


def check(table, snapshot, frozen, ledger, document, log=None):
    alias = aliases(document)
    valid = set(alias.values()) | {"model:ML1"} | {f"decision:D{i}" for i in range(1, 10)}

    def codes(field):
        values = [] if field == "-" else field.split(",")
        if len(set(values)) != len(values) or set(values) - valid:
            raise ValueError(f"unknown or duplicate source ID in {field}")
        return set(values)

    prints, by_name, generated = {}, {}, set()
    modules = clients(frozen)
    for number, name, names in records(snapshot, "id statement printed_names"):
        if int(number) in prints or name in by_name:
            raise ValueError(f"duplicate snapshot entry {number} {name}")
        by_name[name] = names
        prints[int(number)] = set() if names == "none" else {alias[x] for x in names.split(",")}
        if modules.get(name, "").startswith(GENERATED_MODULES):
            generated.add(int(number))
    if len(prints) - len(generated) != DISTRIBUTED or by_name.keys() != modules.keys():
        raise ValueError(f"snapshot does not cover the {DISTRIBUTED} signed distributed clients "
                         "and the generated-launch clients")
    if log is not None:
        actual = raw_prints(log)
        diff = sorted(n for n in by_name.keys() | actual.keys() if by_name.get(n) != actual.get(n))
        if diff:
            raise ValueError(f"trust print replay differs for {diff}")

    bodies = {}
    for key, body in re.findall(r"^\| ([KD]\d+) (`.*)$", ledger, re.M):
        if key in bodies:
            raise ValueError(f"duplicate ledger row {key}")
        bodies[key] = body
    entries = records(table, "row signed_ids in_trust_print in_text_only contrast_only scope")
    keys = [row[0] for row in entries]
    if keys != ROWS[:20] + [k for k in GENERATED if k in keys] + ROWS[20:]:
        raise ValueError("expected K1–K19, K21, any of K22–K28 and D1–D6 once in order")
    covered = set()
    for key, ids, printed, text, contrast, note in entries:
        numbers = expand(ids)
        if not numbers or not note or "|" in note:
            raise ValueError(f"{key}: invalid signed scope or note")
        if key not in GENERATED and numbers & generated:
            raise ValueError(f"{key}: generated-launch clients {sorted(numbers & generated)} outside K22–K28")
        covered.update(numbers)
        # Groups `ids=names` are separated by ";" when IDs of one row print different names.
        expected = {}
        for group in ([] if printed == "-" else printed.split(";")):
            positive, _, names = group.partition("=")
            ids = expand(positive)
            if not ids or names in ("", "-") or ids & expected.keys():
                raise ValueError(f"{key}: invalid printed group")
            expected.update(dict.fromkeys(ids, codes(names)))
        if not expected.keys() <= numbers:
            raise ValueError(f"{key}: invalid printed group")
        got = set().union(*expected.values())
        for n in numbers:
            if prints[n] != expected.get(n, set()):
                raise ValueError(f"{key}: trust print mismatch at {n}")
        text_only, context = codes(text), codes(contrast)
        if got & text_only or (got | text_only) & context:
            raise ValueError(f"{key}: overlapping source categories")
        listed = got | text_only | context
        if listed & {"B3(b):C", "B3(b):J"}:
            listed.add("B3(b)")
        missing = ledger_ids(bodies[key], alias) - listed
        if missing:
            raise ValueError(f"{key}: unlisted ledger references {sorted(missing)}")
    if covered & OUTSIDE or covered | OUTSIDE != prints.keys():
        raise ValueError("not every trust print is assigned to a row")
    return entries


def render(entries):
    output = [
        "<!-- Generated by scripts/check_source_trust.py --write. Do not edit. -->",
        "# Source applicability and signed trust prints", "",
        "The [census](../dist/SourceTrust.tsv) records source conditions and limits. "
        "The [print snapshot](../dist/SourceTrustPrints.tsv) maps IDs to declarations and records "
        "the pin. Shared launches recur across rows. Only the indicated IDs print the listed names. "
        "All other signed IDs print `none`. This checks dependencies of a Lean term. "
        "It does not certify the representation of the source.", "",
        "Registry and decision IDs refer to [PrimitiveSources](../dist/PrimitiveSources.md) §§7 and 6. "
        "H denotes §5.9. B3(b) C and J denote current-stream and stream-join order. "
        "ML1 is a [model limitation](../dist/ModelLimitations.md). "
        "Text-only entries include limits and source handoffs outside the theorem. "
        "Contrast entries are mentions only. K20 (IDs 503–505) is a signed tutorial row outside this census.", "",
        "| Ledger row | Signed IDs | In trust print | In text only | Contrast only | Scope |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key, ids, printed, text, contrast, scope in entries:
        fields = [key, ids, printed, text, contrast, scope]
        if printed == "-":
            fields[2] = "none"
        cells = ["—" if x == "-" else x.replace(",", ", ").replace(";", "; ") for x in fields[:-1]]
        output.append("| " + " | ".join([*cells, scope]) + " |")
    return "\n".join(output) + "\n"


def main(root=ROOT, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prints", type=Path, help="also compare fresh Lean output")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="regenerate only the paper table")
    mode.add_argument("--probe", action="store_true", help="print Lean commands for replay")
    args = parser.parse_args(argv)
    if args.probe:
        print(probe(clients((root / FROZEN).read_text())))
        return
    inputs = [(root / p).read_text() for p in (TABLE, SNAPSHOT, FROZEN, LEDGER, REGISTRY)]
    entries = check(*inputs, log=args.prints.read_text() if args.prints else None)
    result = render(entries)
    if args.write:
        (root / EXPORT).write_text(result)
    elif (root / EXPORT).read_text() != result:
        raise ValueError(f"stale {EXPORT}, run {parser.prog} --write")
    print(f"Source trust: {len(entries)} ledger rows, {len(clients(inputs[2]))} signed clients, "
          "paper table current")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, csv.Error) as error:
        sys.exit(f"Source trust: {error}")
