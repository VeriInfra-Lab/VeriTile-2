"""What a registered Lean module printed, served from Lake's build cache.

`lake env lean` on a module's file, or on a copy of it, elaborates it again on
every test run. `lake build` elaborates it once per change and keeps its
messages in the module's trace, so an up-to-date build returns them at once and
a gate lane seeded from an earlier build starts warm (#989).
"""
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
POSITION = re.compile(r'(\S+:\d+:\d+): (.*)', re.S)
HEADERS = ('FP assumptions used by ', 'Strict model certificates used by ')


def messages(module, timeout=1200):
    """Build `module` and return (position, level, text) for each message it logged."""
    result = subprocess.run(['lake', 'build', module], cwd=ROOT, text=True, capture_output=True,
                            timeout=timeout)
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return logged(ROOT / '.lake/build/lib/lean' / Path(*module.split('.')).with_suffix('.trace'))


def logged(trace):
    """(position, level, text) for each message in a Lake trace file."""
    data = json.loads(trace.read_text())
    # An artifact restored from Lake's cache has a synthetic trace with an empty log, which
    # would pass every check on the messages; only a local build records them.
    if data.get('synthetic'):
        raise AssertionError(f'{trace} is synthetic: Lake restored the module without its messages')
    found, report = [], None
    for entry in data['log']:
        if entry['level'] == 'trace':
            continue
        match = POSITION.fullmatch(entry['message'])
        position, text = match.groups() if match else ('', entry['message'])
        # Lake drops a message's leading spaces. Every line of an FP report but its two
        # headers is logged by the header's command with two, as `lake env lean` shows.
        if entry['level'] == 'info' and text.startswith(HEADERS):
            report = position
        elif entry['level'] == 'info' and position == report:
            text = '  ' + text
        else:
            report = None
        found.append((position, entry['level'], text))
    return found


def lake_output(module, timeout=1200):
    """What `lake env lean` prints for `module`'s file: info messages bare, others with
    their position and level."""
    return ''.join((text if level == 'info' else f'{position}: {level}: {text}') + '\n'
                   for position, level, text in messages(module, timeout))


def clean_output(module):
    """`lake_output(module)`, failing if the module logged a warning."""
    text = lake_output(module)
    if 'warning:' in text:
        raise AssertionError(text)
    return text


def fp_assumptions(module, theorem):
    """The report that `#print_fp_assumptions {theorem}` in `module` printed."""
    found = messages(module)
    header = f'FP assumptions used by {theorem}:'
    starts = [position for position, level, text in found if level == 'info' and text == header]
    if len(starts) != 1:
        raise AssertionError(f'{module} printed {len(starts)} reports on {theorem}, not one')
    return ''.join(text + '\n' for position, level, text in found
                   if level == 'info' and position == starts[0])
