#!/usr/bin/env python3
"""Check that the duplicated GeLU scalar, kernel, and Taylor-20 definitions stay in sync.

Guards against drift between:
1. VeriTile/Examples/ApproxGeLU/Kernel.lean (`exactGeLUScalar`, `approxGeLUScalar`,
   and the `c`/`k` constants of `approxGeLUKernel`),
2. VeriTile/Math/GeluTaylor20Cert.lean (`exactGeLUScalarForCert`,
   `approxGeLUScalarForCert`),
3. VeriTile/Examples/ApproxGeLU/Certified.lean (`geluError_mid_taylor20`) and
   VeriTile/Math/GeluTaylor20PolyDef.lean (`geluError_mid_taylor20_forCert`),
4. bench/nanogpt/gelu/Spec.lean (`forward` aliases `exactGeLUScalarForCert`).
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

TOP_LEVEL = re.compile(
    r'^(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*'
    r'(?:def|abbrev|theorem|lemma|axiom|structure|inductive|class|instance|example|end|namespace|section|open|import)\b'
)
TOKEN_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_.\']*|\d+|:=|[^\sA-Za-z0-9_]')


def strip_lean_comments(text: str) -> str:
    """Remove Lean `--` line comments and nested `/- ... -/` block comments."""
    out = []
    i = 0
    n = len(text)
    block_depth = 0
    in_string = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ''
        if block_depth > 0:
            if ch == '/' and nxt == '-':
                block_depth += 1
                i += 2
            elif ch == '-' and nxt == '/':
                block_depth -= 1
                i += 2
            else:
                if ch == '\n':
                    out.append('\n')
                i += 1
        elif in_string:
            out.append(ch)
            if ch == '\\' and i + 1 < n:
                out.append(nxt)
                i += 2
            else:
                if ch == '"':
                    in_string = False
                i += 1
        else:
            if ch == '/' and nxt == '-':
                block_depth = 1
                i += 2
            elif ch == '-' and nxt == '-':
                while i < n and text[i] != '\n':
                    i += 1
            else:
                if ch == '"':
                    in_string = True
                out.append(ch)
                i += 1
    return ''.join(out)


def extract_def_body(text: str, name: str) -> str | None:
    """Extract the body (after `:=`) of a top-level Lean `def <name>`."""
    cleaned = strip_lean_comments(text)
    lines = cleaned.splitlines()
    header_re = re.compile(
        rf'^(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*def\s+{re.escape(name)}\b'
    )
    start = None
    for idx, line in enumerate(lines):
        if header_re.match(line):
            start = idx
            break
    if start is None:
        return None
    collected = [lines[start]]
    for line in lines[start + 1:]:
        if TOP_LEVEL.match(line):
            break
        collected.append(line)
    block = '\n'.join(collected)
    if ':=' not in block:
        return None
    return block.split(':=', 1)[1].strip()


def tokenize(expr: str) -> list[str]:
    return TOKEN_RE.findall(expr)


def extract_binding(body: str, var: str) -> list[str] | None:
    """Extract normalized RHS tokens for `let <var> [: T] := <rhs>` or `<var> := <rhs>`."""
    pattern = re.compile(rf'(?m)^\s*(?:let\s+)?{re.escape(var)}\b(?:\s*:\s*[^:\n]+)?\s*:=\s*(.+?)\s*$')
    m = pattern.search(body)
    if not m:
        return None
    return tokenize(m.group(1))


def check_repo(root: Path = ROOT) -> list[str]:
    errors: list[str] = []

    files = {
        'kernel': root / 'VeriTile/Examples/ApproxGeLU/Kernel.lean',
        'cert': root / 'VeriTile/Math/GeluTaylor20Cert.lean',
        'certified': root / 'VeriTile/Examples/ApproxGeLU/Certified.lean',
        'polydef': root / 'VeriTile/Math/GeluTaylor20PolyDef.lean',
        'nanogpt': root / 'bench/nanogpt/gelu/Spec.lean',
    }
    texts: dict[str, str] = {}
    for key, path in files.items():
        if not path.is_file():
            errors.append(f'missing required file: {path.relative_to(root)}')
        else:
            texts[key] = path.read_text(encoding='utf-8')
    if errors:
        return errors

    def require_body(file_key: str, def_name: str) -> str | None:
        body = extract_def_body(texts[file_key], def_name)
        if body is None:
            errors.append(
                f'{files[file_key].relative_to(root)}: definition `{def_name}` not found'
            )
        return body

    exact_kernel = require_body('kernel', 'exactGeLUScalar')
    exact_cert = require_body('cert', 'exactGeLUScalarForCert')
    approx_kernel_fn = require_body('kernel', 'approxGeLUScalar')
    approx_cert_fn = require_body('cert', 'approxGeLUScalarForCert')
    dsl_kernel = require_body('kernel', 'approxGeLUKernel')
    poly_certified = require_body('certified', 'geluError_mid_taylor20')
    poly_def = require_body('polydef', 'geluError_mid_taylor20_forCert')
    nanogpt_forward = require_body('nanogpt', 'forward')

    if exact_kernel is not None and exact_cert is not None:
        if tokenize(exact_kernel) != tokenize(exact_cert):
            errors.append(
                'exactGeLUScalar (VeriTile/Examples/ApproxGeLU/Kernel.lean) '
                'differs from exactGeLUScalarForCert (VeriTile/Math/GeluTaylor20Cert.lean)'
            )

    if approx_kernel_fn is not None and approx_cert_fn is not None:
        if tokenize(approx_kernel_fn) != tokenize(approx_cert_fn):
            errors.append(
                'approxGeLUScalar (VeriTile/Examples/ApproxGeLU/Kernel.lean) '
                'differs from approxGeLUScalarForCert (VeriTile/Math/GeluTaylor20Cert.lean)'
            )

    if dsl_kernel is not None and approx_kernel_fn is not None:
        for var in ('c', 'k'):
            dsl_val = extract_binding(dsl_kernel, var)
            scalar_val = extract_binding(approx_kernel_fn, var)
            if dsl_val is None:
                errors.append(
                    f'approxGeLUKernel (VeriTile/Examples/ApproxGeLU/Kernel.lean): '
                    f'missing constant binding `{var}`'
                )
            elif scalar_val is None:
                errors.append(
                    f'approxGeLUScalar (VeriTile/Examples/ApproxGeLU/Kernel.lean): '
                    f'missing constant binding `{var}`'
                )
            elif dsl_val != scalar_val:
                errors.append(
                    f'approxGeLUKernel constant `{var}` ({"".join(dsl_val)}) '
                    f'differs from approxGeLUScalar `{var}` ({"".join(scalar_val)})'
                )

    if poly_certified is not None and poly_def is not None:
        if tokenize(poly_certified) != tokenize(poly_def):
            errors.append(
                'geluError_mid_taylor20 (VeriTile/Examples/ApproxGeLU/Certified.lean) '
                'differs from geluError_mid_taylor20_forCert (VeriTile/Math/GeluTaylor20PolyDef.lean)'
            )

    if nanogpt_forward is not None:
        tokens = tokenize(nanogpt_forward)
        if tokens not in (['exactGeLUScalarForCert'], ['VeriTile.Math.exactGeLUScalarForCert']):
            errors.append(
                'bench/nanogpt/gelu/Spec.lean: `forward` must alias `exactGeLUScalarForCert` '
                f'(got {nanogpt_forward!r})'
            )

    return errors


def main() -> int:
    errors = check_repo(ROOT)
    if errors:
        for err in errors:
            print(f'[FAIL] {err}', file=sys.stderr)
        return 1
    print('[ok] GeLU scalar, kernel constants, Taylor-20 polynomial, and nanoGPT Spec alias are synchronized.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
