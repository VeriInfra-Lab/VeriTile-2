"""Source-pinned parser for the S8.3 TileLang and TileScale litmus table (Refs #281).

Reads allowed outcome sets, classifications, marks, A8 requirements, and Lean
theorem bindings directly from `documents/dist/LitmusTileLang.md` and verifies
both `documents/dist/LitmusTileLang.md` and `tests/lean/dist/LitmusTileLang.lean`
against pinned SHA-256 digests. No allowed outcome set is hand-copied here.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[4]

LITMUS_TABLE_REL = Path("documents/dist/LitmusTileLang.md")
LITMUS_LEAN_REL = Path("tests/lean/dist/LitmusTileLang.lean")

# Pinned SHA-256 digests of the S8.3 table (#277 / PR #2207) on fork/main.
LITMUS_TABLE_SHA256 = "f54c4bcb9713f4038233c038dae685f5f18bfa6fce2b75f4403fb494f7566c15"
LITMUS_LEAN_SHA256 = "a008c9b4b786d8f241f1db34ca72bb4fb6e92866cd4a1bc98eaa8438675a9356"

EXPECTED_TILELANG_IDS = tuple(f"TL-{i:02d}" for i in range(1, 11))
EXPECTED_TILESCALE_IDS = tuple(f"TS-{i:02d}" for i in range(1, 11))
EXPECTED_ALL_IDS = EXPECTED_TILELANG_IDS + EXPECTED_TILESCALE_IDS

TS03_DEFERRAL_REASON = (
    "TS-03 requires 3 ranks (ranks 0, 1, 2) and NVSHMEM put/quiet/signal semantics "
    "(D2 split); Protocol-1 defaults to one 2-GPU NVLink pair (GpuExchangeProtocol.md §9), "
    "TileScale 71e7145 disables NVSHMEM (E-TS1), and scripts/gpurun/dist.py has no "
    "3-rank NVSHMEM TileScale launcher on main."
)

_ROW_RE = re.compile(r"^\|\s*(TL-\d{2}|TS-\d{2})\s*\|")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_INT_LIST_RE = re.compile(r"^\[(-?\d+(?:\s*,\s*-?\d+)*)\]$")
_INT_SCALAR_RE = re.compile(r"^(-?\d+)$")
_AXIOMS_CLEAN_RE = re.compile(r"^#axiomsClean\s+([A-Za-z0-9_']+)", re.MULTILINE)


@dataclass(frozen=True)
class LitmusRow:
    """One S8.3 litmus entry parsed directly from `documents/dist/LitmusTileLang.md`."""

    row_id: str
    frontend: str
    construct: str
    example: str
    expected_text: str
    mark: str
    theorems: tuple[str, ...]
    classification: str  # "drf" | "ub" | "d2_split"
    allowed: frozenset[tuple[int, ...]] | None
    allowed_global: frozenset[tuple[int, ...]] | None
    allowed_own_rank: frozenset[tuple[int, ...]] | None
    output_width: int
    requires_a8: bool
    ranks: int
    observing_ranks: tuple[int, ...]
    batch_runnable: bool
    deferral_reason: str | None = None


def verify_pinned_file(path: Path, expected_sha256: str, label: str) -> str:
    """Read a repository file and fail closed if its SHA-256 differs from the pin."""
    if not path.is_file():
        raise ValueError(f"missing pinned {label}: {path}")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 drift: expected {expected_sha256}, got {digest}"
        )
    return raw.decode("utf-8")


def _parse_outcome_token(token: str) -> tuple[int, ...]:
    """Parse a scalar (`42`) or list (`[11, 22, 33]`) outcome literal from the Markdown table."""
    token = token.strip()
    m_list = _INT_LIST_RE.fullmatch(token)
    if m_list:
        return tuple(int(part.strip()) for part in m_list.group(1).split(","))
    m_scalar = _INT_SCALAR_RE.fullmatch(token)
    if m_scalar:
        return (int(m_scalar.group(1)),)
    raise ValueError(f"cannot parse outcome literal {token!r} from S8.3 table")


def _parse_expected(row_id: str, expected_text: str, mark: str):
    """Derive classification and allowed outcome set(s) solely from the table row."""
    if mark == "D2":
        # Format: `.global`: `42` (DRF); `.ownRank`: UB (`DataRace`)
        global_match = re.search(r"`\.global`:\s*`([^`]+)`\s*\(DRF\)", expected_text)
        own_rank_ub = bool(re.search(r"`\.ownRank`:\s*UB\b", expected_text))
        if not global_match or not own_rank_ub:
            raise ValueError(f"{row_id}: unexpected D2 expected column {expected_text!r}")
        outcome = _parse_outcome_token(global_match.group(1))
        return "d2_split", None, frozenset({outcome}), None, len(outcome)

    if expected_text.startswith("UB"):
        # Infer output width from the example/witness text for UB rows.
        # Rows with multi-slot output arrays (e.g. TL-05 `out[0] = 33`) match their DRF pair width.
        return "ub", None, None, None, None

    # DRF row: leading backticked outcome literal (e.g. `42`, `[11, 22, 33]`, `[11, 21]`, `12`, `[77, 42]`).
    first_code = _BACKTICK_RE.match(expected_text.strip())
    if not first_code or "(DRF" not in expected_text:
        raise ValueError(f"{row_id}: expected DRF outcome literal in {expected_text!r}")
    outcome = _parse_outcome_token(first_code.group(1))
    return "drf", frozenset({outcome}), None, None, len(outcome)


def _infer_geometry(row_id: str, frontend: str, example: str, parsed_width: int | None):
    """Determine rank geometry, observing rank(s), output width, and batch eligibility."""
    if frontend == "tilelang":
        # TL-05 is the UB companion of 3-element TL-04 (`out[0..2]`).
        if parsed_width is not None:
            width = parsed_width
        elif row_id == "TL-05":
            width = 3
        else:
            width = 1
        return 1, (0,), width, True, None

    # TileScale rows (`TS-01`..`TS-10`):
    if "rank 2" in example.lower():
        # TS-03: 3 ranks (0, 1, 2), rank 2 observes `out`.
        width = parsed_width if parsed_width is not None else 1
        return 3, (2,), width, False, TS03_DEFERRAL_REASON

    if row_id == "TS-04":
        # Symmetric 2-rank exchange: rank 0 observes its own buffer (77), rank 1 observes its own (42).
        width = parsed_width if parsed_width is not None else 2
        return 2, (0, 1), width, True, None

    width = parsed_width if parsed_width is not None else 1
    return 2, (1,), width, True, None


def load_table(root: Path = ROOT) -> dict[str, LitmusRow]:
    """Load and validate all 20 S8.3 rows from pinned `LitmusTileLang.md` and `LitmusTileLang.lean`."""
    root = Path(root)
    md_text = verify_pinned_file(root / LITMUS_TABLE_REL, LITMUS_TABLE_SHA256, str(LITMUS_TABLE_REL))
    lean_text = verify_pinned_file(root / LITMUS_LEAN_REL, LITMUS_LEAN_SHA256, str(LITMUS_LEAN_REL))
    clean_theorems = set(_AXIOMS_CLEAN_RE.findall(lean_text))

    rows: dict[str, LitmusRow] = {}
    section_frontend: str | None = None
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("### 4.1 "):
            section_frontend = "tilelang"
            continue
        if stripped.startswith("### 4.2 "):
            section_frontend = "tilescale"
            continue
        if stripped.startswith("## 5."):
            break
        if section_frontend is None or not _ROW_RE.match(stripped):
            continue

        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 6:
            raise ValueError(f"malformed summary row in {LITMUS_TABLE_REL}: {line!r}")
        row_id, construct, example, expected_text, mark_raw, theorems_raw = cells
        mark = mark_raw.strip("`").strip()
        theorems = tuple(_BACKTICK_RE.findall(theorems_raw))
        if not theorems:
            raise ValueError(f"{row_id}: missing Lean theorem references")
        missing_clean = [thm for thm in theorems if thm not in clean_theorems]
        if missing_clean:
            raise ValueError(
                f"{row_id}: theorem(s) missing #axiomsClean in {LITMUS_LEAN_REL}: {missing_clean}"
            )
        if row_id in rows:
            raise ValueError(f"duplicate S8.3 row {row_id}")

        classification, allowed, allowed_global, allowed_own_rank, parsed_width = _parse_expected(
            row_id, expected_text, mark
        )
        ranks, observing_ranks, output_width, batch_runnable, deferral_reason = _infer_geometry(
            row_id, section_frontend, example, parsed_width
        )
        requires_a8 = bool(re.search(r"\bA8\b", mark))

        rows[row_id] = LitmusRow(
            row_id=row_id,
            frontend=section_frontend,
            construct=construct,
            example=example,
            expected_text=expected_text,
            mark=mark,
            theorems=theorems,
            classification=classification,
            allowed=allowed,
            allowed_global=allowed_global,
            allowed_own_rank=allowed_own_rank,
            output_width=output_width,
            requires_a8=requires_a8,
            ranks=ranks,
            observing_ranks=observing_ranks,
            batch_runnable=batch_runnable,
            deferral_reason=deferral_reason,
        )

    if tuple(rows.keys()) != EXPECTED_ALL_IDS:
        raise ValueError(
            f"S8.3 table row set drift: expected {EXPECTED_ALL_IDS}, got {tuple(rows.keys())}"
        )
    return rows


def load_frontend_table(frontend: str, root: Path = ROOT) -> dict[str, LitmusRow]:
    """Return the ordered 10-row subset for `'tilelang'` or `'tilescale'`."""
    if frontend not in ("tilelang", "tilescale"):
        raise ValueError(f"unknown frontend {frontend!r}")
    return {k: v for k, v in load_table(root).items() if v.frontend == frontend}
