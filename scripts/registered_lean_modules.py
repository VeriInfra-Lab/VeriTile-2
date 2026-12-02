"""List root Lake modules needing an explicit build or compiled test audit (Python 3.11+)."""
from pathlib import Path
import sys
import tomllib


def registered_modules(root, built_targets):
    with (root / 'lakefile.toml').open('rb') as source:
        libraries = tomllib.load(source)['lean_lib']
    modules, covered = set(), set(built_targets)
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
        modules.update(members)
        if library['name'] in built_targets:
            covered.update(members)
    return sorted(module for module in modules
                  if module.startswith('tests.lean.') or module not in covered)


if __name__ == '__main__':
    print(*registered_modules(Path(__file__).resolve().parents[1], set(sys.argv[1:])), sep='\n')
