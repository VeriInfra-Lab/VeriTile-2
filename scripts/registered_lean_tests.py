"""Print tests.lean modules registered by the root Lake package (Python 3.11+)."""
from pathlib import Path
import tomllib


def registered_tests(root):
    with (root / 'lakefile.toml').open('rb') as source:
        libraries = tomllib.load(source)['lean_lib']
    modules = set()
    for library in libraries:
        directory = root / library.get('srcDir', '.')
        for glob in library.get('globs', library.get('roots', [library['name']])):
            name, _, suffix = glob.rpartition('.')
            if suffix not in ('*', '+'):
                if glob.startswith('tests.lean.'):
                    # Keep missing explicit registrations: Lake must fail the build.
                    modules.add(glob)
                continue
            if not (name.startswith('tests.lean.') or name in ('tests', 'tests.lean')):
                continue
            if suffix == '*' and name.startswith('tests.lean.'):
                modules.add(name)
            for path in directory.joinpath(*name.split('.')).rglob('*.lean'):
                module = '.'.join(path.relative_to(directory).with_suffix('').parts)
                if module.startswith('tests.lean.'):
                    modules.add(module)
    if not modules:
        raise ValueError('root lakefile registers no tests.lean modules')
    return sorted(modules)


if __name__ == '__main__':
    print(*registered_tests(Path(__file__).resolve().parents[1]), sep='\n')
