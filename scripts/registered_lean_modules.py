"""List root Lake modules needing an explicit build or compiled test audit (Python 3.11+).

With `--audit`, list instead every gate-built tests.lean and bench module: the members of
all root libraries (the gate builds each) and the modules it builds by name (#1032).

Fails unless every module of every root library that `lake query <lib>:modules`
reports is among this reading of the lakefile; a glob over a missing directory
makes Lake itself fail (#962).
"""
import json
from pathlib import Path
import subprocess
import sys
import tomllib


def registered_modules(root, built_targets, audit=False):
    with (root / 'lakefile.toml').open('rb') as source:
        libraries = tomllib.load(source)['lean_lib']
    modules, covered, by_library = set(), set(built_targets), {}
    for library in libraries:
        directory = root / library.get('srcDir', '.')
        members = set()
        for glob in library.get('globs', library.get('roots', [library['name']])):
            name, _, suffix = glob.rpartition('.')
            if suffix not in ('*', '+'):
                # Keep missing explicit registrations: Lake must reject them.
                members.add(glob)
                continue
            if suffix == '*':
                members.add(name)
            for path in directory.joinpath(*name.split('.')).rglob('*.lean'):
                members.add('.'.join(path.relative_to(directory).with_suffix('').parts))
        by_library[library['name']] = members
        modules.update(members)
        if library['name'] in built_targets:
            covered.update(members)
    names = list(by_library)
    query = subprocess.run(['lake', 'query', '--json', *(f'{name}:modules' for name in names)],
                           cwd=root, capture_output=True, text=True)
    if query.returncode:
        raise ValueError('lake query failed:\n' + query.stdout + query.stderr)
    results = query.stdout.splitlines()
    if len(results) != len(names):
        raise ValueError(f'lake query printed {len(results)} result(s) for {len(names)} libraries')
    for name, result in zip(names, results):
        missed = set(json.loads(result)) - by_library[name]
        if missed:
            raise ValueError(f'{name}: {len(missed)} module(s) that Lake registers are missing here: '
                             + ' '.join(sorted(missed)))
    if audit:
        return sorted(module for module in modules | {t for t in built_targets if '.' in t}
                      if module.startswith(('tests.lean.', 'bench.')))
    return sorted(module for module in modules
                  if module.startswith('tests.lean.') or module not in covered)


if __name__ == '__main__':
    try:
        audit = sys.argv[1:2] == ['--audit']
        print(*registered_modules(Path(__file__).resolve().parents[1], set(sys.argv[1 + audit:]), audit), sep='\n')
    except (OSError, ValueError) as error:
        print(f'[FAIL] {error}', file=sys.stderr)
        raise SystemExit(1)
