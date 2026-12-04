#!/usr/bin/env python3
"""Reject unapproved sorry warnings in any module of this repository, and test axioms.

A `sorry` in a test certificate is only a warning to Lean and Lake, and the
environment audit of check_fork_target.py cannot see it in an `example`,
which leaves no constant behind. scripts/local_gate.sh therefore runs this
check on the output of every gate command: the warnings of `lake env lean
tests/lean/...` and those Lake replays for every module it builds or finds
cached. Since the gate builds every registered module (#962), a `sorry`
warning of any source file of this repository fails, not only of tests/lean.
Only a file listed in sorry-module-allowlist.txt (`file<TAB>reason`, the
normalised path of an existing `.lean` file under VeriTile/Staging/, the one
target in which `sorry` is allowed) may warn.

The compiled check imports the gate-built tests.lean and bench modules together and
audits test-owned axiom declarations throughout their import closure. It also
fails a declaration of those modules that reaches `sorryAx` through another
declaration, and any direct `sorryAx` in bench: a `def` that fails to elaborate
under `#guard_msgs` still enters the environment with the value `sorry`, and no
warning reports a theorem that uses it (#1032). A direct `sorryAx` stays allowed
in tests/lean, where such a `def` is a rejection test. A `sorry` of a file in
sorry-module-allowlist.txt is exempt, as in the warning scan, and test-sorry-allowlist.txt
exempts a tests/lean declaration by its fully qualified name.
Source checks also reject a test's own axiom declarations. Log checks audit
the dependencies reported by `#print axioms` at test sites. Lake supplies
the site in its log; direct Lean runs supply the test file on the command line.

Both test-sorry-allowlist.txt and test-axiom-allowlist.txt use
`file<TAB>declaration<TAB>reason`. Source axioms use the spelling in the source.
The compiled check uses the declaring module and fully qualified declaration.
For a sorry warning use the word at the reported position (or `example`).
To permit sorryAx in printed dependencies use the fully qualified name printed
for the audited declaration. An allowed source axiom still fails as a dependency.

The scan only sees warnings that Lean prints, and options and `#guard_msgs`
can hide them. `--sources` (one gate command) therefore matches what is being
hidden, not the ways of hiding it. It fails on
- the word `sorry` outside `#` comment lines of lakefile.toml and
  library/lakefile.toml (any spelling of the `warn.sorry` option);
- in a tests/lean source: the words `sorry` and `sorryAx` (also inside «»);
  `admit` and `stop` (which is `repeat sorry`) in tactic position; the
  `#guard_msgs` filters `drop warning` and `drop all`; a `#guard_msgs` whose
  expected-message docstring contains the word `warning`; and a
  `substring := true` guard whose filter does not name its severities, or
  names `warning` or `all`. A substring guard captures every message of its
  command, the `sorry` warning included, as soon as its docstring is a
  substring of the output; with the severities named, as in
  `(error, substring := true)`, the warning passes through to the log scan
  instead. The guard header
  (from the keyword to its `in`, across lines) may not contain a comment,
  since Lean reads a comment as whitespace and it would hide the filter from
  this check. Such a line passes
  only if its file is allowlisted and the line, or for a guard the next line,
  names the allowlisted declaration.
- in a tests/lean source: command-level metaprogramming (`macro`,
  `macro_rules`, `syntax`, `elab`, `elab_rules`, `notation`, `infix`,
  `infixl`, `infixr`, `prefix`, `postfix`) unless the file and the declared
  name are in scripts/test-metaprogram-allowlist.txt, since a metaprogram can
  assemble a hiding guard or a `sorry` out of pieces no rule here sees.
Guards and metaprograms are found anywhere in code, not only at a line start;
`--` and `/- -/` comments (which nest) and string contents are skipped, and
docstrings are kept for the guard rules. The compiled audit also checks axioms
introduced during elaboration of gate-built test modules and their test imports.
The gate also builds every `tests/lean` file it runs directly with `lake env lean`,
so the audit covers those files too (scripts/test_fork_targets.py checks this).
The `--run` program `tests/interp/ReshapeOrder.lean` has no theorems and is not audited.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / 'scripts/test-sorry-allowlist.txt'
AXIOM_ALLOWLIST = ROOT / 'scripts/test-axiom-allowlist.txt'
# Kept apart from ALLOWLIST: an accepted macro name must not exempt the lines that use it from the sorry rules.
META_ALLOWLIST = ROOT / 'scripts/test-metaprogram-allowlist.txt'
MODULE_ALLOWLIST = ROOT / 'scripts/sorry-module-allowlist.txt'
STAGING = 'VeriTile/Staging/'
# Lake prints `warning: FILE:L:C: MSG`, Lean prints `FILE:L:C: warning: MSG`; this toolchain quotes with backticks.
# FILE is any file of this repository (relative, or under ROOT), not a dependency's under .lake/packages.
WARNING = re.compile(r'^(?:warning: )?(?:\./|' + re.escape(str(ROOT)) + r'/)?((?!\.lake/|\.\./)[^\s:/][^\s:]*\.lean)'
                     r':(\d+):(\d+): (?:warning: )?declaration uses .sorry.', re.MULTILINE)


# Lean's identifier continuations include non-word Unicode letter-like characters
# (Init/Meta/Defs.lean). The declaration command itself is sufficient for a hit.
IDENT_REST = r"\w'!?\u03ca-\u03fb\u1f00-\u1ffe\u2100-\u214f\U0001d49c-\U0001d59f"
NAME_PART = r"(?:«[^»\n]+»|[^\s.:«»(){}\[\]]+)"
AXIOM_DECL = re.compile(rf"(?<![{IDENT_REST}.«])axiom(?![{IDENT_REST}»])(?:\s*({NAME_PART}(?:\.{NAME_PART})*))?")
AXIOM_REPORT = re.compile(
    r"^(?:(?:info: )?(?:\./|" + re.escape(str(ROOT)) + r"/)?"
    r"(?P<file>tests/lean/[^:\n]+\.lean):\d+:\d+: (?:info: )?)?"
    r"'(?P<name>[^\n]+?)' depends on axioms:\s*\[(?P<deps>[^\]]*)\]", re.MULTILINE)
STANDARD_AXIOMS = {'propext', 'Classical.choice', 'Quot.sound'}


def axiom_reports(text, direct_file, accepted):
    for match in AXIOM_REPORT.finditer(text):
        file = match['file'] or direct_file
        if file is None:
            continue
        name = match['name']
        deps = {item.strip() for item in match['deps'].split(',')} - STANDARD_AXIOMS
        if (file, name) in accepted:
            deps.discard('sorryAx')
        for dep in sorted(deps):
            yield f'AXIOM dependency\t{file}\t{name}\t{dep}'


def allowed(path):
    entries = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.startswith('#'):
            continue
        fields = line.split('\t')
        if len(fields) != 3 or not all(field.strip() for field in fields):
            raise ValueError(f'{path.name}:{number}: expected file<TAB>declaration<TAB>reason')
        entries.add((fields[0], fields[1]))
    return entries


def staging_files(path):
    """The files of sorry-module-allowlist.txt: each an existing `.lean` file under VeriTile/Staging/, with a reason.

    The path must be normalised (no empty, `.` or `..` component), so that an entry names exactly the file
    Lake reports and a stale entry fails once its file is gone (#1020).
    """
    files = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.startswith('#'):
            continue
        fields = line.split('\t')
        if len(fields) != 2 or not all(field.strip() for field in fields):
            raise ValueError(f'{path.name}:{number}: expected file<TAB>reason')
        file = fields[0]
        if not file.startswith(STAGING):
            raise ValueError(f'{path.name}:{number}: {file} is not under {STAGING}')
        if any(part in ('', '.', '..') for part in file.split('/')):
            raise ValueError(f'{path.name}:{number}: {file} is not a normalised path')
        if not file.endswith('.lean'):
            raise ValueError(f'{path.name}:{number}: {file} is not a .lean file')
        if not (ROOT / file).is_file():
            raise ValueError(f'{path.name}:{number}: {file} does not exist in this checkout')
        files.add(file)
    return files


def declaration(file, line, column):
    """The word at a reported position, or `?` if the file is not in this checkout."""
    source = ROOT / file
    lines = source.read_text().splitlines() if source.is_file() else []
    word = re.match(r'[^\s(){}\[\]:]+', lines[line - 1][column:]) if line <= len(lines) else None
    return word.group(0) if word else '?'


LAKEFILE_WORDS = re.compile(r'\bsorry\b')
TEST_WORDS = re.compile(r'\bsorry(?:Ax)?\b|\bdrop\s+(?:warning|all)\b')
# Tactic position only, in code: `admit` and `stop` are also English words and names.
TACTICS = re.compile(r'(?:^|\bby\b|<;>|;|\(|·)\s*admit\b|(?:\bby\b|<;>|;|·)\s*stop\b|^\s*stop\s*$')
# A guard anywhere in code (`open Nat in #guard_msgs ...`), with the docstring before it that holds the
# messages it expects.
GUARD = re.compile(r'(?:/--((?:(?!-/).)*?)-/\s*)?#guard_msgs\b', re.DOTALL)
GUARD_END = re.compile(r'\bin\b')
# Command-level metaprogramming can build a hiding guard or a sorry out of pieces no rule here sees.
META = re.compile(r'(?<![\w.])(macro_rules|macro|syntax|elab_rules|elab|notation|infixl|infixr|infix|prefix|postfix)'
                  r'(?![\w\'!?»])')
META_NAME = re.compile(r'\s*(?:\(\s*name\s*:=\s*([^\s)]+)\s*\)\s*)?(?:\(\s*priority\s*:=[^)]*\)\s*)?'
                       r'(?:"([^"]*)"|([^\s(:"]+))?')


# Read names as whole tokens, including qualified components. A final letter r
# in a name does not start a raw string. These are the identifier ranges from
# Lean 4.29's Init/Meta/Defs.lean (isIdFirst, isIdRest).
ID_FIRST = (r'A-Za-z_\u03b1-\u03ba\u03bc-\u03c9\u0391-\u039f\u03a1-\u03a2\u03a4-\u03a9'
            r'\u03ca-\u03fb\u1f00-\u1ffe\u2100-\u214f\U0001d49c-\U0001d59f'
            r'\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f')
ID_SUFFIX = r"0-9'!?\u2080-\u2089\u2090-\u209c\u1d62-\u1d6a\u2c7c"
LEX_NAME = rf'[{ID_FIRST}][{ID_FIRST}{ID_SUFFIX}]*'
LEX_PART = rf'(?:{LEX_NAME}|«[^»]*(?:»|\Z))'
LEX_IDENT = re.compile(rf'`?{LEX_PART}(?:\.{LEX_PART})*')
RAW_OPEN = re.compile(r'r(#*)"')


def views(text):
    """The text with comments and string contents blanked (code), and the same keeping docstrings (guards).

    Both keep offsets and newlines. Lean block comments nest. Raw string
    contents are opaque, and quoted identifier components stay visible.
    """
    code, guard = list(text), list(text)

    def blank(buffer, start, end):
        for k in range(start, end):
            if buffer[k] != '\n':
                buffer[k] = ' '
    i, n = 0, len(text)
    while i < n:
        if text.startswith('--', i):
            end = text.find('\n', i)
            end = n if end < 0 else end
            blank(code, i, end)
            blank(guard, i, end)
            i = end
        elif text.startswith('/-', i):
            depth, end = 1, i + 2
            while end < n and depth:
                if text.startswith('/-', end):
                    depth, end = depth + 1, end + 2
                elif text.startswith('-/', end):
                    depth, end = depth - 1, end + 2
                else:
                    end += 1
            blank(code, i, end)
            if not text.startswith('/--', i):
                blank(guard, i, end)
            i = end
        elif text[i] == 'r' and (raw := RAW_OPEN.match(text, i)):
            delimiter = '"' + raw[1]
            closing = text.find(delimiter, raw.end())
            end = n if closing < 0 else closing
            blank(code, raw.end(), end)
            blank(guard, raw.end(), end)
            i = n if closing < 0 else end + len(delimiter)
        elif name := LEX_IDENT.match(text, i):
            i = name.end()
        elif text[i] == '"':
            end = i + 1
            while end < n and text[end] != '"':
                end += 2 if text[end] == '\\' else 1
            end = min(n, end)
            blank(code, i + 1, end)
            blank(guard, i + 1, end)
            i = end + 1
        elif text.startswith(('\'"\'', "'«'"), i):  # Character literal, outside an identifier.
            i += 3
        elif text.startswith('\'\\"\'', i):
            i += 4
        else:
            i += 1
    return ''.join(code), ''.join(guard)


def guard_header(text, start):
    """The text from just after `#guard_msgs` to its `in`."""
    end = GUARD_END.search(text, start)
    return text[start:end.start() if end else len(text)]


def guard_options(header):
    """The filter options of a comment-free guard header, or None."""
    flat = ' '.join(header.split())
    return flat[1:flat.index(')')] if flat.startswith('(') and ')' in flat else None


def captures_warnings(options):
    """Whether a substring guard with these filter options can swallow a warning."""
    items = [item.strip() for item in (options or '').split(',')]
    if not any(re.fullmatch(r'substring\s*:=\s*true', item) for item in items):
        return False
    severities = [item for item in items if item and ':=' not in item]
    return not severities or any(re.search(r'\b(?:warning|all)\b', item) for item in severities)


def tripwires(root, accepted, metaprograms=frozenset(), axioms=frozenset()):
    """Source lines that use or could hide a `sorry` outside the allowlists."""
    hits = []
    for name in ('lakefile.toml', 'library/lakefile.toml'):
        path = root / name
        lines = path.read_text(errors='replace').splitlines() if path.is_file() else []
        hits += [f'{name}:{number}: {match.group(0)}' for number, line in enumerate(lines, 1)
                 if not line.lstrip().startswith('#') for match in LAKEFILE_WORDS.finditer(line)]
    for path in sorted((root / 'tests/lean').rglob('*.lean')):
        file = path.relative_to(root).as_posix()
        names = {name for f, name in accepted if f == file}
        text = path.read_text(errors='replace')
        lines = text.splitlines()
        code, guards = views(text)
        code_lines = code.splitlines()

        def named(*texts):
            return any(re.search(r'(?<![\w.])' + re.escape(name) + r'(?![\w.])', t) for name in names for t in texts)
        for number, line in enumerate(lines, 1):
            if not named(line):
                hits += [f'{file}:{number}: {match.group(0).strip()}' for match in
                         [*TEST_WORDS.finditer(line), *TACTICS.finditer(code_lines[number - 1])]]
        for match in AXIOM_DECL.finditer(code):
            name = match[1] or '?'
            if match[1] is None or (file, name) not in axioms:
                hits.append(f'{file}:{text.count(chr(10), 0, match.start()) + 1}: axiom {name}')
        for match in META.finditer(code):
            found = META_NAME.match(text, match.end())
            name = match.group(1) if match.group(1) == 'macro_rules' else \
                (found.group(1) or found.group(2) or found.group(3) or '?')
            if (file, name) not in metaprograms:
                hits.append(f'{file}:{text.count(chr(10), 0, match.start()) + 1}: {match.group(1)} {name} '
                            f'(metaprogramming outside {META_ALLOWLIST.name})')
        for match in GUARD.finditer(guards):
            number = text.count('\n', 0, match.end()) + 1
            if named(*lines[number - 1:number + 1]):
                continue
            if match.group(1) and re.search(r'\bwarning\b', match.group(1), re.IGNORECASE):
                hits.append(f'{file}:{number}: #guard_msgs expecting a warning')
            header = text[match.end():match.end() + len(guard_header(guards, match.end()))]
            if '/-' in header or '--' in header:
                hits.append(f'{file}:{number}: comment in a #guard_msgs header')
            elif captures_warnings(guard_options(header)):
                hits.append(f'{file}:{number}: #guard_msgs ({guard_options(header)}) can swallow warnings; '
                            'name the severities, e.g. (error, substring := true)')
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('logs', nargs='*', type=Path, help='output of gate commands')
    parser.add_argument('--allowlist', type=Path, default=ALLOWLIST)
    parser.add_argument('--axiom-allowlist', type=Path, default=AXIOM_ALLOWLIST)
    parser.add_argument('--compiled', nargs='+', metavar='MODULE',
                        help='audit these compiled test and bench modules and their imports '
                             '(test axiom declarations, hidden sorryAx)')
    parser.add_argument('--meta-allowlist', type=Path, default=META_ALLOWLIST)
    parser.add_argument('--module-allowlist', type=Path, default=MODULE_ALLOWLIST)
    parser.add_argument('--test-file', help='test file of a direct Lean run (bare #print axioms output)')
    parser.add_argument('--sources', action='store_true', help='check the sources for ways to hide the warning')
    parser.add_argument('--root', type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.compiled:
        checked = subprocess.run(['lake', 'env', 'lean', '--run', 'scripts/TestAxiomAudit.lean', *args.compiled,
                                  '--exempt', *sorted(staging_files(args.module_allowlist))],
                                 cwd=ROOT, capture_output=True, text=True)
        if checked.returncode:
            raise ValueError('compiled test audit failed:\n' + checked.stdout + checked.stderr)
        report = json.loads(checked.stdout)
        declared = {tuple(row) for row in report['axioms']}
        rejected = sorted(declared - allowed(args.axiom_allowlist))
        if rejected:
            raise ValueError('unapproved compiled test axiom:\n' +
                             '\n'.join(f'{file}\t{name}' for file, name in rejected))
        # A direct sorryAx in tests/lean is an explicit sorry (the log scan) or a def that failed to elaborate
        # under an error-expecting #guard_msgs, a rejection test; a declaration using it is a hidden sorry (#1032).
        accepted = allowed(args.allowlist)
        hidden = sorted(f'SORRY {kind}\t{file}\t{name}\tvia {source}\t{via}'
                        for file, name, kind, source, via in report['sorry']
                        if (kind == 'inherited' or file.startswith('bench/'))
                        and not (file.startswith('tests/lean/') and (file, name) in accepted))
        if hidden:
            raise ValueError('sorryAx in a compiled test or bench declaration:\n' + '\n'.join(hidden))
        print(f'[ok] imported {len(args.compiled)} test and bench module(s); '
              f'{len(declared)} test axiom declaration(s), all approved; no inherited sorryAx, none in bench')
    if args.sources:
        hits = tripwires(args.root, allowed(args.allowlist), allowed(args.meta_allowlist),
                         allowed(args.axiom_allowlist))
        if hits:
            raise ValueError('unapproved test source:\n' + '\n'.join(hits))
        print('[ok] test sources passed the proof and metaprogramming checks')
    accepted = allowed(args.allowlist)
    staging = staging_files(args.module_allowlist)
    found = set()
    reports = set()
    for log in args.logs:
        text = log.read_text(errors='replace')
        reports.update(axiom_reports(text, args.test_file, accepted))
        for match in WARNING.finditer(text):
            file, line, column = match.group(1), int(match.group(2)), int(match.group(3))
            found.add((file, declaration(file, line, column), f'{file}:{line}:{column}'))
    rejected = sorted(f'SORRY\t{file}\t{name}\t({where})' for file, name, where in found
                      # test-sorry-allowlist.txt exempts tests/lean declarations only.
                      if not (file.startswith('tests/lean/') and (file, name) in accepted) and file not in staging)
    if reports:
        rejected.extend(sorted(reports))
    if rejected:
        raise ValueError(f'unapproved test evidence ({args.allowlist.name}, {args.module_allowlist.name}):\n'
                         + '\n'.join(rejected))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        print(f'[FAIL] {error}', file=sys.stderr)
        raise SystemExit(1)
