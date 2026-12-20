/-
VeriTile.TileLang.Persistent

Unsigned (#1552, #102 Q3 (b)): grid-level meaning of `T.Persistent` in TileLang.

Pinned TileLang source (`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`):
* `tilelang/language/loop.py:83-110`:
  `Persistent(domain, wave_size, index, group_size=8, num_stages=0, *, annotations=None)`
  calls `_ffi_api.Persistent(domain, wave_size, index, group_size, num_stages, annotations)`.
* `src/ir.cc:157-237` (`PersistentFor`):
  - `ICHECK(!domain.empty())` (L161)
  - `last_extent = domain[domain.size() - 1]` (L170)
  - `eff_group_size = max(1, min(group_size, last_extent))` (L171-172)
  - `grouped_domain = [ceildiv(last_extent, eff_group_size), domain[0], ..., domain[k-2], eff_group_size]` (L173-178)
  - `padded_domain_size = prod(grouped_domain)` (L179-182)
  - `waves = ceildiv(padded_domain_size, wave_size)` (L184)
  - Outer serial loop `for w in 0 .. waves - 1` (L226):
    * `rem = w * wave_size + index` (L205)
    * Right-to-left mixed-radix decode over `grouped_domain` for `i = k` down to `1`:
      `idxs[i] = rem % grouped_domain[i]`, `rem /= grouped_domain[i]`, and `idxs[0] = rem` (L207-211)
    * `last_coord = idxs[0] * eff_group_size + idxs[k]` (L212-213)
    * `coords = [idxs[1], ..., idxs[k-1], last_coord]` (L229-232)
    * Guard `if last_coord < domain[k-1]` (L214-215), plus an outer guard when the analyzer proves `waves >= 2`
      `if w * wave_size + index < padded_domain_size` (L219-223).

Launch, body, and semantic premises:
* **Launch premise:** this model is faithful only when the enclosing kernel launches exactly
  `wave_size` blocks (as in `T.Kernel(wave_size)`) and `index` is that kernel's block index
  (matching `testing/python/issue/test_tilelang_issue_2433.py`). Admitted counterexamples such as
  `with T.Kernel(4) as bx: for x, y in T.Persistent([2, 3], 2, bx, group_size=2)` (blocks 2 and 3
  revisit tiles) and constant `index` (e.g. `T.Persistent([2, 3], 2, 0, group_size=2)`) are
  outside the claim.
* **Body premise:** `runTile : List Nat → σ → σ` sees only the loop tile coordinates (not the
  block index or wave number), and each tile's body executes atomically (tile-granular order;
  sub-tile interleavings between persistent blocks are not modelled). Admitted bodies that read
  the block variable (e.g. `B[x * 3 + y] = A[bx]`) are outside the claim.
* `num_stages` (and `annotations`) is a software-pipelining annotation (admission rejects
  `num_stages`, so only `num_stages = 0` reaches this model) and does not affect the
  tile-coordinate bijection; `VeriTile.TileLang.DSL.Loops` elaborates `(domain, wave_size,
  index, group_size)`.
* `TileIndependent` (or `DisjointFootprints`) is sufficient; without it, persistent execution
  can reach a different final state from plain grid execution (e.g. the negative witness in the
  tests).

Every definition and theorem in this file is unsigned (#1552, #102 Q3 (b)).
-/
import VeriTile.TileLang.DSL.Loops
import VeriTile.TileLang.Erase
import VeriTile.Meta.StatementAudit

namespace VeriTile.TileLang.Persistent

/-! ## Configuration and source decoding -/

/-- Unsigned (#1552, #102 Q3 (b)). Parameters of a `T.Persistent` loop
(`tilelang/language/loop.py:83-110`): tile grid extents `domain`, persistent block count
`waveSize`, and last-dimension grouping factor `groupSize` (default `8`). -/
structure PersistentConfig where
  domain : List Nat
  waveSize : Nat
  groupSize : Nat := 8
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Unsigned (#1552, #102 Q3 (b)). Well-formedness of a `T.Persistent` configuration:
a non-empty domain with strictly positive extents (`src/ir.cc:161`) and a strictly positive
`waveSize`. Any `groupSize : Nat` (including `0`) is valid because `effGroupSize` clamps to
at least `1` (`src/ir.cc:171-172`). -/
def PersistentConfig.Valid (cfg : PersistentConfig) : Prop :=
  cfg.domain ≠ [] ∧ (∀ d ∈ cfg.domain, 0 < d) ∧ 0 < cfg.waveSize

private def evalNatWith? (env : Lean.Name → Option Nat) : Value → Option Nat
  | .integer n => some n
  | .ident x => env x
  | _ => none

/-- Unsigned (#1552, #102 Q3 (b)). Decode a `LoopForm` with `.persistent` schedule into a
`PersistentConfig` and its source `index` expression, evaluating symbolic identifiers through
`env`. Returns `none` for non-persistent loops, non-unit/non-zero-based ranges, empty domains,
or unresolved symbolic extents/sizes. -/
def PersistentConfig.ofLoopFormWith? (env : Lean.Name → Option Nat) (l : LoopForm) :
    Option (PersistentConfig × Value) :=
  match l.schedule with
  | .persistent waveVal indexVal groupVal =>
    match evalNatWith? env waveVal, evalNatWith? env groupVal,
        l.ranges.mapM (fun r =>
          match r.start, r.step with
          | .integer 0, .integer 1 => evalNatWith? env r.stop
          | _, _ => none) with
    | some waveSize, some groupSize, some domain =>
      if domain.isEmpty then none
      else some ({ domain, waveSize, groupSize }, indexVal)
    | _, _, _ => none
  | _ => none

/-- Unsigned (#1552, #102 Q3 (b)). Decode a `LoopForm` with `.persistent` schedule whose
domain extents, `waveSize`, and `groupSize` are integer literals. -/
def PersistentConfig.ofLoopForm? (l : LoopForm) : Option PersistentConfig :=
  (PersistentConfig.ofLoopFormWith? (fun _ => none) l).map Prod.fst

/-- Unsigned (#1552, #102 Q3 (b)). Decode a `Statement` directly through `Statement.loopForm`
and `PersistentConfig.ofLoopForm?`. -/
def PersistentConfig.ofLoop? (s : Statement) : Option PersistentConfig :=
  match s.loopForm with
  | .ok l => PersistentConfig.ofLoopForm? l
  | .error _ => none

/-! ## Arithmetic transcription of `src/ir.cc:170-234` -/

/-- Unsigned (#1552, #102 Q3 (b)). Ceiling division `⌈a / b⌉` for natural numbers. -/
def ceilDiv (a b : Nat) : Nat :=
  (a + b - 1) / b

/-- Unsigned (#1552, #102 Q3 (b)). Product of a list of natural extents. -/
def listProd : List Nat → Nat
  | [] => 1
  | d :: ds => d * listProd ds

/-- Unsigned (#1552, #102 Q3 (b)). Last extent `domain[k - 1]` (`src/ir.cc:170`), or `0` on `[]`. -/
def lastExtent (domain : List Nat) : Nat :=
  domain.getLastD 0

/-- Unsigned (#1552, #102 Q3 (b)). Leading extents `[domain[0], ..., domain[k - 2]]`. -/
def prefixDomain (domain : List Nat) : List Nat :=
  domain.dropLast

/-- Unsigned (#1552, #102 Q3 (b)). Effective group size `max(1, min(group_size, last_extent))`
(`src/ir.cc:171-172`). -/
def PersistentConfig.effGroupSize (cfg : PersistentConfig) : Nat :=
  max 1 (min cfg.groupSize (lastExtent cfg.domain))

/-- Unsigned (#1552, #102 Q3 (b)). Padded grouped domain
`[ceildiv(last_extent, eff_group_size), domain[0], ..., domain[k-2], eff_group_size]`
(`src/ir.cc:173-178`). -/
def PersistentConfig.groupedDomain (cfg : PersistentConfig) : List Nat :=
  match cfg.domain with
  | [] => []
  | _ =>
    let last := lastExtent cfg.domain
    let g := cfg.effGroupSize
    ceilDiv last g :: (prefixDomain cfg.domain ++ [g])

/-- Unsigned (#1552, #102 Q3 (b)). Padded domain size `prod(grouped_domain)` (`src/ir.cc:179-182`). -/
def PersistentConfig.paddedDomainSize (cfg : PersistentConfig) : Nat :=
  listProd cfg.groupedDomain

/-- Unsigned (#1552, #102 Q3 (b)). Number of waves `ceildiv(padded_domain_size, wave_size)`
(`src/ir.cc:184`). -/
def PersistentConfig.numWaves (cfg : PersistentConfig) : Nat :=
  ceilDiv cfg.paddedDomainSize cfg.waveSize

/-- Unsigned (#1552, #102 Q3 (b)). Right-to-left mixed-radix decoding over `dims`
(`src/ir.cc:207-211`): returns `(quotient, coords)` where the rightmost dimension is divided out
first and `quotient` is the remaining quotient after dividing by all entries of `dims`. -/
def decodeTail (rem : Nat) : List Nat → Nat × List Nat
  | [] => (rem, [])
  | d :: ds =>
    let (q, cs) := decodeTail rem ds
    (q / d, (q % d) :: cs)

/-- Unsigned (#1552, #102 Q3 (b)). Row-major mixed-radix encoding over `dims`, inverse to
`decodeTail` on in-bounds coordinates. -/
def encodeTail : List Nat → List Nat → Nat
  | [], _ => 0
  | _ :: ds, [] => encodeTail ds []
  | _ :: ds, c :: cs => c * listProd ds + encodeTail ds cs

/-- Unsigned (#1552, #102 Q3 (b)). Result of decoding linear index `rem = w * wave_size + index`
over `cfg.groupedDomain` (`src/ir.cc:205-213`). -/
structure DecodedRem where
  groupIdx : Nat
  midCoords : List Nat
  inGroupIdx : Nat
  lastCoord : Nat
  deriving Repr, BEq, DecidableEq

/-- Unsigned (#1552, #102 Q3 (b)). Reconstructed domain coordinates
`[idxs[1], ..., idxs[k-1], last_coord]` (`src/ir.cc:229-232`). -/
def DecodedRem.coords (d : DecodedRem) : List Nat :=
  d.midCoords ++ [d.lastCoord]

/-- Unsigned (#1552, #102 Q3 (b)). Decode linear index `rem` into group index, leading
coordinates, in-group offset, and `last_coord = idxs[0] * eff_group_size + idxs[k]`
(`src/ir.cc:207-213`). -/
def decodeRem (cfg : PersistentConfig) (rem : Nat) : DecodedRem :=
  let g := cfg.effGroupSize
  let (q, tailCoords) := decodeTail rem (prefixDomain cfg.domain ++ [g])
  { groupIdx := q
    midCoords := tailCoords.dropLast
    inGroupIdx := tailCoords.getLastD 0
    lastCoord := q * g + tailCoords.getLastD 0 }

/-- Unsigned (#1552, #102 Q3 (b)). The tile coordinate visited by persistent block `index` in
wave `w`, or `none` when skipped by `last_coord < domain[k-1]` (`src/ir.cc:214-215`). -/
def persistentVisit? (cfg : PersistentConfig) (index w : Nat) : Option (List Nat) :=
  if cfg.domain.isEmpty then none
  else
    let rem := w * cfg.waveSize + index
    let d := decodeRem cfg rem
    if d.lastCoord < lastExtent cfg.domain then some d.coords else none

/-- Unsigned (#1552, #102 Q3 (b)). Explicit two-level guarded form emitted by `src/ir.cc:219-223`
when `waves >= 2`: checks `w * wave_size + index < padded_domain_size` before checking
`last_coord < domain[k-1]`. Proved equal to `persistentVisit?` by `persistentVisit?_eq_guarded`. -/
def persistentVisitGuarded? (cfg : PersistentConfig) (index w : Nat) : Option (List Nat) :=
  if cfg.domain.isEmpty then none
  else
    let rem := w * cfg.waveSize + index
    if rem < cfg.paddedDomainSize then
      let d := decodeRem cfg rem
      if d.lastCoord < lastExtent cfg.domain then some d.coords else none
    else none

/-! ## Tile bounds, schedules, and explicit inverse -/

/-- Unsigned (#1552, #102 Q3 (b)). Coordinate `c` is an in-bounds tile of `domain`:
same length and every coordinate strictly below its extent. -/
inductive TileInBounds : List Nat → List Nat → Prop
  | nil : TileInBounds [] []
  | cons {d c : Nat} {ds cs : List Nat} :
      c < d → TileInBounds ds cs → TileInBounds (d :: ds) (c :: cs)

private def tileInBoundsDec : (domain c : List Nat) → Decidable (TileInBounds domain c)
  | [], [] => isTrue .nil
  | [], _ :: _ => isFalse (by intro h; cases h)
  | _ :: _, [] => isFalse (by intro h; cases h)
  | d :: ds, x :: xs =>
    match inferInstanceAs (Decidable (x < d)), tileInBoundsDec ds xs with
    | isTrue hx, isTrue hxs => isTrue (.cons hx hxs)
    | isFalse hx, _ => isFalse (fun h => by cases h with | cons h1 _ => exact hx h1)
    | _, isFalse hxs => isFalse (fun h => by cases h with | cons _ h2 => exact hxs h2)

instance (domain c : List Nat) : Decidable (TileInBounds domain c) :=
  tileInBoundsDec domain c

/-- Unsigned (#1552, #102 Q3 (b)). All in-bounds tile coordinates of `domain` in plain
row-major grid order (last dimension fastest). -/
def domainTiles : List Nat → List (List Nat)
  | [] => [[]]
  | d :: ds => (List.range d).flatMap fun i => (domainTiles ds).map (i :: ·)

/-- Unsigned (#1552, #102 Q3 (b)). The sequence of valid tiles visited by persistent block `index`
across waves `w ∈ [0, ..., cfg.numWaves - 1]`. -/
def blockTiles (cfg : PersistentConfig) (index : Nat) : List (List Nat) :=
  (List.range cfg.numWaves).filterMap fun w => persistentVisit? cfg index w

/-- Unsigned (#1552, #102 Q3 (b)). Grid-level tile sequence in block-major order: each persistent
block `index ∈ [0, ..., cfg.waveSize - 1]` runs its complete `blockTiles cfg index` loop. -/
def persistentBlockMajorTiles (cfg : PersistentConfig) : List (List Nat) :=
  (List.range cfg.waveSize).flatMap (blockTiles cfg)

/-- Unsigned (#1552, #102 Q3 (b)). Grid-level tile sequence in wave-major order: wave by wave
for `w ∈ [0, ..., cfg.numWaves - 1]`, across persistent blocks `index ∈ [0, ..., cfg.waveSize - 1]`. -/
def persistentWaveMajorTiles (cfg : PersistentConfig) : List (List Nat) :=
  (List.range cfg.numWaves).flatMap fun w =>
    (List.range cfg.waveSize).filterMap fun index => persistentVisit? cfg index w

/-- Unsigned (#1552, #102 Q3 (b)). Explicit inverse linear index `rem` for an in-bounds tile `c`:
maps `c = mid ++ [lastCoord]` to `(lastCoord / g) * listProd (prefix ++ [g]) +
encodeTail (prefix ++ [g]) (mid ++ [lastCoord % g])`. -/
def encodeRem (cfg : PersistentConfig) (c : List Nat) : Nat :=
  let g := cfg.effGroupSize
  let last := c.getLastD 0
  let q := last / g
  let r := last % g
  let dims := prefixDomain cfg.domain ++ [g]
  q * listProd dims + encodeTail dims (c.dropLast ++ [r])

/-- Unsigned (#1552, #102 Q3 (b)). Explicit inverse `(w, index)` of `persistentVisit?` for an
in-bounds tile `c`: `w = encodeRem cfg c / cfg.waveSize` and
`index = encodeRem cfg c % cfg.waveSize`. -/
def encodePersistentTile (cfg : PersistentConfig) (c : List Nat) : Nat × Nat :=
  let rem := encodeRem cfg c
  (rem / cfg.waveSize, rem % cfg.waveSize)

/-! ## Arithmetic and mixed-radix lemmas -/

private theorem ceilDiv_mul_ge {a b : Nat} (hb : 0 < b) : a ≤ ceilDiv a b * b := by
  unfold ceilDiv
  have hdiv := Nat.div_add_mod (a + b - 1) b
  have hmod := Nat.mod_lt (a + b - 1) hb
  rw [Nat.mul_comm] at hdiv
  omega

private theorem lt_ceilDiv_of_mul_lt {q a b : Nat} (hb : 0 < b) (h : q * b < a) :
    q < ceilDiv a b := by
  have hge := ceilDiv_mul_ge (a := a) hb
  match Nat.lt_or_ge q (ceilDiv a b) with
  | Or.inl hlt => exact hlt
  | Or.inr hle =>
    have hmul : ceilDiv a b * b ≤ q * b := Nat.mul_le_mul_right b hle
    omega

private theorem div_lt_ceilDiv_of_lt {r a b : Nat} (hb : 0 < b) (h : r < a) :
    r / b < ceilDiv a b := by
  apply lt_ceilDiv_of_mul_lt hb
  have hdiv := Nat.div_add_mod r b
  rw [Nat.mul_comm] at hdiv
  omega

private theorem listProd_pos : ∀ {ds : List Nat}, (∀ d ∈ ds, 0 < d) → 0 < listProd ds
  | [], _ => Nat.zero_lt_one
  | d :: ds, h => by
    have hd : 0 < d := h d List.mem_cons_self
    have hds : 0 < listProd ds := listProd_pos (fun x hx => h x (List.mem_cons_of_mem d hx))
    exact Nat.mul_pos hd hds

private theorem domain_split {domain : List Nat} (hne : domain ≠ []) :
    domain = prefixDomain domain ++ [lastExtent domain] := by
  induction domain with
  | nil => exact absurd rfl hne
  | cons x xs ih =>
    cases xs with
    | nil => rfl
    | cons y ys =>
      have hxs : y :: ys ≠ [] := List.cons_ne_nil y ys
      have hih := ih hxs
      simpa [prefixDomain, lastExtent] using congrArg (x :: ·) hih

private theorem lastExtent_pos {domain : List Nat} (hne : domain ≠ [])
    (hpos : ∀ d ∈ domain, 0 < d) : 0 < lastExtent domain := by
  have hsplit := domain_split hne
  have hmem : lastExtent domain ∈ prefixDomain domain ++ [lastExtent domain] :=
    List.mem_append_right _ List.mem_cons_self
  rw [← hsplit] at hmem
  exact hpos _ hmem

private theorem getLastD_append_singleton {α : Type} (xs : List α) (x d : α) :
    (xs ++ [x]).getLastD d = x := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    cases ys with
    | nil => rfl
    | cons z zs => simpa [List.getLastD] using ih

private theorem prefixDomain_pos {domain : List Nat} (hne : domain ≠ [])
    (hpos : ∀ d ∈ domain, 0 < d) : ∀ d ∈ prefixDomain domain, 0 < d := by
  intro d hd
  have hsplit := domain_split hne
  apply hpos d
  rw [hsplit]
  exact List.mem_append_left _ hd

private theorem effGroupSize_pos (cfg : PersistentConfig) : 0 < cfg.effGroupSize := by
  unfold PersistentConfig.effGroupSize
  omega

private theorem tileInBounds_append_iff {ds₁ ds₂ cs₁ cs₂ : List Nat}
    (hlen : ds₁.length = cs₁.length) :
    TileInBounds (ds₁ ++ ds₂) (cs₁ ++ cs₂) ↔ TileInBounds ds₁ cs₁ ∧ TileInBounds ds₂ cs₂ := by
  induction ds₁ generalizing cs₁ with
  | nil =>
    cases cs₁ with
    | nil => simp [TileInBounds.nil]
    | cons _ _ => simp at hlen
  | cons d ds ih =>
    cases cs₁ with
    | nil => simp at hlen
    | cons c cs =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      constructor
      · intro h
        cases h with
        | cons hcd hrest =>
          obtain ⟨h1, h2⟩ := (ih hlen).mp hrest
          exact ⟨.cons hcd h1, h2⟩
      · rintro ⟨h1, h2⟩
        cases h1 with
        | cons hcd hrest =>
          exact .cons hcd ((ih hlen).mpr ⟨hrest, h2⟩)

private theorem tileInBounds_length {ds cs : List Nat} (h : TileInBounds ds cs) :
    cs.length = ds.length := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]

private theorem tileInBounds_split_last {ds cs : List Nat} {d : Nat}
    (h : TileInBounds (ds ++ [d]) cs) :
    cs = cs.dropLast ++ [cs.getLastD 0] ∧
      TileInBounds ds cs.dropLast ∧ cs.getLastD 0 < d := by
  have hlen : cs.length = ds.length + 1 := by
    simpa using tileInBounds_length h
  have hne : cs ≠ [] := by
    intro heq
    rw [heq] at hlen
    simp at hlen
  have hsplit : cs = cs.dropLast ++ [cs.getLastD 0] := domain_split hne
  have hlen_drop : ds.length = cs.dropLast.length := by
    rw [List.length_dropLast, hlen]
    omega
  rw [hsplit] at h
  obtain ⟨h1, h2⟩ := (tileInBounds_append_iff hlen_drop).mp h
  cases h2 with
  | cons hlt _ => exact ⟨hsplit, h1, hlt⟩

private theorem decodeTail_spec (rem : Nat) :
    ∀ (dims : List Nat), (∀ d ∈ dims, 0 < d) →
      let (q, cs) := decodeTail rem dims
      TileInBounds dims cs ∧ q * listProd dims + encodeTail dims cs = rem
  | [], _ => by
    simp [decodeTail, listProd, encodeTail, TileInBounds.nil]
  | d :: ds, hpos => by
    have hd : 0 < d := hpos d List.mem_cons_self
    have hds : ∀ x ∈ ds, 0 < x := fun x hx => hpos x (List.mem_cons_of_mem d hx)
    have ih := decodeTail_spec rem ds hds
    rcases hdec : decodeTail rem ds with ⟨q₁, cs⟩
    rw [hdec] at ih
    obtain ⟨htib, heq⟩ := ih
    simp only [decodeTail, hdec, listProd, encodeTail]
    refine ⟨TileInBounds.cons (Nat.mod_lt q₁ hd) htib, ?_⟩
    have hdiv := Nat.div_add_mod q₁ d
    rw [Nat.mul_comm] at hdiv
    have hmul : q₁ / d * (d * listProd ds) + (q₁ % d * listProd ds + encodeTail ds cs) =
        (q₁ / d * d + q₁ % d) * listProd ds + encodeTail ds cs := by
      rw [← Nat.mul_assoc, ← Nat.add_assoc, ← Nat.add_mul]
    rw [hmul, hdiv, heq]

private theorem encodeTail_lt_listProd {dims cs : List Nat} (h : TileInBounds dims cs) :
    encodeTail dims cs < listProd dims := by
  induction h with
  | nil => simp [encodeTail, listProd]
  | @cons d c ds cs hcd htib ih =>
    simp only [encodeTail, listProd]
    have hprod_pos : 0 < listProd ds := Nat.lt_of_le_of_lt (Nat.zero_le _) ih
    have hle : (c + 1) * listProd ds ≤ d * listProd ds :=
      Nat.mul_le_mul_right (listProd ds) hcd
    rw [Nat.add_mul, Nat.one_mul] at hle
    omega

private theorem decodeTail_encode (q₀ : Nat) {dims cs : List Nat} (h : TileInBounds dims cs) :
    decodeTail (q₀ * listProd dims + encodeTail dims cs) dims = (q₀, cs) := by
  induction h generalizing q₀ with
  | nil => simp [decodeTail, listProd, encodeTail]
  | @cons d c ds cs hcd htib ih =>
    have hd : 0 < d := Nat.lt_of_le_of_lt (Nat.zero_le c) hcd
    have hrew : q₀ * listProd (d :: ds) + encodeTail (d :: ds) (c :: cs) =
        (q₀ * d + c) * listProd ds + encodeTail ds cs := by
      simp only [listProd, encodeTail]
      rw [← Nat.mul_assoc, ← Nat.add_assoc, ← Nat.add_mul]
    simp only [decodeTail, hrew, ih (q₀ * d + c)]
    have hdiv : (q₀ * d + c) / d = q₀ := by
      rw [Nat.mul_comm, Nat.mul_add_div hd, Nat.div_eq_of_lt hcd, Nat.add_zero]
    have hmod : (q₀ * d + c) % d = c := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hcd]
    rw [hdiv, hmod]

/-! ## Guard equivalence (`src/ir.cc:214-223`) -/

/-- Unsigned (#1552, #102 Q3 (b)). Key guard implication: under `cfg.Valid`, the inner coordinate
guard `last_coord < domain[k-1]` (`src/ir.cc:214-215`) automatically implies the outer padded-size
guard `rem < padded_domain_size` (`src/ir.cc:219-223`). -/
theorem rem_lt_paddedDomainSize_of_lastCoord_lt (cfg : PersistentConfig) (hvalid : cfg.Valid)
    (rem : Nat) (hlast : (decodeRem cfg rem).lastCoord < lastExtent cfg.domain) :
    rem < cfg.paddedDomainSize := by
  obtain ⟨hne, hpos, _⟩ := hvalid
  have hg_pos : 0 < cfg.effGroupSize := effGroupSize_pos cfg
  have hdims_pos : ∀ d ∈ prefixDomain cfg.domain ++ [cfg.effGroupSize], 0 < d := by
    intro d hd
    rcases List.mem_append.mp hd with h1 | h2
    · exact prefixDomain_pos hne hpos d h1
    · rw [List.mem_singleton.mp h2]; exact hg_pos
  have hspec := decodeTail_spec rem (prefixDomain cfg.domain ++ [cfg.effGroupSize]) hdims_pos
  rcases hdec : decodeTail rem (prefixDomain cfg.domain ++ [cfg.effGroupSize]) with ⟨q, tailCoords⟩
  rw [hdec] at hspec
  obtain ⟨htib, hrem_eq⟩ := hspec
  have hlast_eq : (decodeRem cfg rem).lastCoord = q * cfg.effGroupSize + tailCoords.getLastD 0 := by
    simp [decodeRem, hdec]
  rw [hlast_eq] at hlast
  have hq_lt : q < ceilDiv (lastExtent cfg.domain) cfg.effGroupSize :=
    lt_ceilDiv_of_mul_lt hg_pos (by omega)
  have henc_lt : encodeTail (prefixDomain cfg.domain ++ [cfg.effGroupSize]) tailCoords <
      listProd (prefixDomain cfg.domain ++ [cfg.effGroupSize]) :=
    encodeTail_lt_listProd htib
  have hpad : cfg.paddedDomainSize =
      ceilDiv (lastExtent cfg.domain) cfg.effGroupSize *
        listProd (prefixDomain cfg.domain ++ [cfg.effGroupSize]) := by
    cases hd : cfg.domain with
    | nil => exact absurd hd hne
    | cons _ _ => simp [PersistentConfig.paddedDomainSize, PersistentConfig.groupedDomain, hd, listProd]
  rw [hpad, ← hrem_eq]
  have hle : (q + 1) * listProd (prefixDomain cfg.domain ++ [cfg.effGroupSize]) ≤
      ceilDiv (lastExtent cfg.domain) cfg.effGroupSize *
        listProd (prefixDomain cfg.domain ++ [cfg.effGroupSize]) :=
    Nat.mul_le_mul_right _ hq_lt
  rw [Nat.add_mul, Nat.one_mul] at hle
  omega

/-- Unsigned (#1552, #102 Q3 (b)). Equivalence of the two-level guard emitted by `src/ir.cc:219-223`
when `waves >= 2` (`w * wave_size + index < padded_domain_size ∧ last_coord < domain[k-1]`) with
the single coordinate guard `last_coord < domain[k-1]` (`src/ir.cc:214-215`). -/
theorem lastCoord_lt_iff_guarded (cfg : PersistentConfig) (hvalid : cfg.Valid) (index w : Nat) :
    (w * cfg.waveSize + index < cfg.paddedDomainSize ∧
      (decodeRem cfg (w * cfg.waveSize + index)).lastCoord < lastExtent cfg.domain) ↔
      (decodeRem cfg (w * cfg.waveSize + index)).lastCoord < lastExtent cfg.domain :=
  ⟨And.right, fun h => ⟨rem_lt_paddedDomainSize_of_lastCoord_lt cfg hvalid _ h, h⟩⟩

/-- Unsigned (#1552, #102 Q3 (b)). `persistentVisit?` and `persistentVisitGuarded?` produce
the exact same tile (or `none`) at every `(index, w)`. -/
theorem persistentVisit?_eq_guarded (cfg : PersistentConfig) (hvalid : cfg.Valid)
    (index w : Nat) :
    persistentVisit? cfg index w = persistentVisitGuarded? cfg index w := by
  have hne : cfg.domain ≠ [] := hvalid.1
  have hempty : cfg.domain.isEmpty = false := List.isEmpty_eq_false_iff.mpr hne
  simp only [persistentVisit?, persistentVisitGuarded?, hempty, Bool.false_eq_true, ↓reduceIte]
  by_cases hlast : (decodeRem cfg (w * cfg.waveSize + index)).lastCoord < lastExtent cfg.domain
  · have hrem := rem_lt_paddedDomainSize_of_lastCoord_lt cfg hvalid _ hlast
    simp [hlast, hrem]
  · by_cases hrem : w * cfg.waveSize + index < cfg.paddedDomainSize <;> simp [hlast, hrem]

/-! ## Bijection between `domainTiles` and valid `(w, index)` pairs -/

/-- Unsigned (#1552, #102 Q3 (b)). Membership in `domainTiles domain` is exact tile bounds. -/
theorem mem_domainTiles_iff : ∀ (domain c : List Nat), c ∈ domainTiles domain ↔ TileInBounds domain c
  | [], c => by
    simp only [domainTiles, List.mem_singleton]
    constructor
    · rintro rfl; exact .nil
    · intro h; cases h; rfl
  | d :: ds, c => by
    simp only [domainTiles, List.mem_flatMap, List.mem_range, List.mem_map]
    constructor
    · rintro ⟨i, hi, cs, hcs, rfl⟩
      exact .cons hi ((mem_domainTiles_iff ds cs).mp hcs)
    · intro h
      cases h with
      | cons hi hrest =>
        exact ⟨_, hi, _, (mem_domainTiles_iff ds _).mpr hrest, rfl⟩

private theorem nodup_map_of_inj {α β : Type} {f : α → β} {l : List α}
    (hnd : l.Nodup) (hinj : ∀ a₁ a₂, f a₁ = f a₂ → a₁ = a₂) : (l.map f).Nodup := by
  rw [List.Nodup, List.pairwise_map]
  exact hnd.imp fun hne heq => hne (hinj _ _ heq)

private theorem nodup_flatMap_of_nodup {α β : Type} {l : List α} {f : α → List β}
    (hl : l.Nodup) (hf : ∀ a ∈ l, (f a).Nodup)
    (hdisj : ∀ a₁ ∈ l, ∀ a₂ ∈ l, a₁ ≠ a₂ → ∀ b ∈ f a₁, b ∉ f a₂) :
    (l.flatMap f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a rest ih =>
    obtain ⟨ha, hrest⟩ := List.nodup_cons.mp hl
    simp only [List.flatMap_cons, List.nodup_append]
    refine ⟨hf a List.mem_cons_self,
      ih hrest (fun x hx => hf x (List.mem_cons_of_mem a hx))
        (fun x hx y hy => hdisj x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy)), ?_⟩
    intro b hb c hc heq
    subst heq
    rw [List.mem_flatMap] at hc
    obtain ⟨y, hy, hby⟩ := hc
    have hay : a ≠ y := fun h => ha (h ▸ hy)
    exact hdisj a List.mem_cons_self y (List.mem_cons_of_mem a hy) hay b hb hby

private theorem nodup_flatMap_range {α : Type} (n : Nat) (f : Nat → List α)
    (hnd : ∀ i < n, (f i).Nodup)
    (hdisj : ∀ i < n, ∀ j < n, i ≠ j → ∀ x ∈ f i, x ∉ f j) :
    ((List.range n).flatMap f).Nodup :=
  nodup_flatMap_of_nodup List.nodup_range
    (fun i hi => hnd i (List.mem_range.mp hi))
    (fun i hi j hj => hdisj i (List.mem_range.mp hi) j (List.mem_range.mp hj))

private theorem perm_of_nodup_iff {α : Type} :
    ∀ {l₁ l₂ : List α}, l₁.Nodup → l₂.Nodup → (∀ x, x ∈ l₁ ↔ x ∈ l₂) → l₁.Perm l₂
  | [], l₂, _, _, hmem => by
    cases l₂ with
    | nil => exact List.Perm.nil
    | cons x xs =>
      have hx : x ∈ ([] : List α) := (hmem x).mpr List.mem_cons_self
      cases hx
  | a :: l₁, l₂, h₁, h₂, hmem => by
    obtain ⟨ha₁, hl₁⟩ := List.nodup_cons.mp h₁
    obtain ⟨p, q, rfl⟩ := List.append_of_mem ((hmem a).mp List.mem_cons_self)
    have hperm_mid : (a :: (p ++ q)).Perm (p ++ a :: q) := List.perm_middle.symm
    have h₂' : (a :: (p ++ q)).Nodup := (hperm_mid.nodup_iff).mpr h₂
    obtain ⟨ha₂, hpq⟩ := List.nodup_cons.mp h₂'
    have hmem' : ∀ x, x ∈ l₁ ↔ x ∈ p ++ q := fun x => by
      have hx := hmem x
      rw [← hperm_mid.mem_iff] at hx
      simp only [List.mem_cons] at hx
      constructor
      · intro hxl₁
        rcases hx.mp (Or.inr hxl₁) with rfl | hxpq
        · exact absurd hxl₁ ha₁
        · exact hxpq
      · intro hxpq
        rcases hx.mpr (Or.inr hxpq) with rfl | hxl₁
        · exact absurd hxpq ha₂
        · exact hxl₁
    exact (List.Perm.cons a (perm_of_nodup_iff hl₁ hpq hmem')).trans hperm_mid

/-- Unsigned (#1552, #102 Q3 (b)). `domainTiles domain` has no duplicate coordinates. -/
theorem nodup_domainTiles : ∀ (domain : List Nat), (domainTiles domain).Nodup
  | [] => by simp [domainTiles]
  | d :: ds => by
    apply nodup_flatMap_range
    · intro i _
      exact nodup_map_of_inj (nodup_domainTiles ds) (fun _ _ h => (List.cons.inj h).2)
    · intro i _ j _ hij x hxi hxj
      rw [List.mem_map] at hxi hxj
      obtain ⟨_, _, rfl⟩ := hxi
      obtain ⟨_, _, heq⟩ := hxj
      exact hij (List.cons.inj heq).1.symm

/-- Unsigned (#1552, #102 Q3 (b)). `encodeRem` maps every in-bounds tile into
`0 .. cfg.paddedDomainSize - 1`, and `encodePersistentTile` maps it into
`w < cfg.numWaves` and `index < cfg.waveSize`. -/
theorem encodePersistentTile_bounds (cfg : PersistentConfig) (hvalid : cfg.Valid)
    {c : List Nat} (hc : TileInBounds cfg.domain c) :
    encodeRem cfg c < cfg.paddedDomainSize ∧
      (encodePersistentTile cfg c).1 < cfg.numWaves ∧
      (encodePersistentTile cfg c).2 < cfg.waveSize := by
  have ⟨hne, _, hwave⟩ := hvalid
  have hg_pos : 0 < cfg.effGroupSize := effGroupSize_pos cfg
  have hsplit_dom := domain_split hne
  rw [hsplit_dom] at hc
  obtain ⟨_, hmid, hlast⟩ := tileInBounds_split_last hc
  have hr_lt : c.getLastD 0 % cfg.effGroupSize < cfg.effGroupSize :=
    Nat.mod_lt (c.getLastD 0) hg_pos
  have hq_lt : c.getLastD 0 / cfg.effGroupSize < ceilDiv (lastExtent cfg.domain) cfg.effGroupSize :=
    div_lt_ceilDiv_of_lt hg_pos hlast
  have htib_tail : TileInBounds (prefixDomain cfg.domain ++ [cfg.effGroupSize])
      (c.dropLast ++ [c.getLastD 0 % cfg.effGroupSize]) :=
    (tileInBounds_append_iff (tileInBounds_length hmid).symm).mpr
      ⟨hmid, TileInBounds.cons hr_lt .nil⟩
  have henc_lt : encodeTail (prefixDomain cfg.domain ++ [cfg.effGroupSize])
      (c.dropLast ++ [c.getLastD 0 % cfg.effGroupSize]) <
      listProd (prefixDomain cfg.domain ++ [cfg.effGroupSize]) :=
    encodeTail_lt_listProd htib_tail
  have hpad : cfg.paddedDomainSize =
      ceilDiv (lastExtent cfg.domain) cfg.effGroupSize *
        listProd (prefixDomain cfg.domain ++ [cfg.effGroupSize]) := by
    cases hd : cfg.domain with
    | nil => exact absurd hd hne
    | cons _ _ => simp [PersistentConfig.paddedDomainSize, PersistentConfig.groupedDomain, hd, listProd]
  have hrem_lt : encodeRem cfg c < cfg.paddedDomainSize := by
    rw [hpad]
    simp only [encodeRem]
    have hle : (c.getLastD 0 / cfg.effGroupSize + 1) *
        listProd (prefixDomain cfg.domain ++ [cfg.effGroupSize]) ≤
        ceilDiv (lastExtent cfg.domain) cfg.effGroupSize *
          listProd (prefixDomain cfg.domain ++ [cfg.effGroupSize]) :=
      Nat.mul_le_mul_right _ hq_lt
    rw [Nat.add_mul, Nat.one_mul] at hle
    omega
  refine ⟨hrem_lt, ?_, Nat.mod_lt _ hwave⟩
  exact div_lt_ceilDiv_of_lt hwave hrem_lt

/-- Unsigned (#1552, #102 Q3 (b)). Right inverse: visiting `(index, w)` produced by
`encodePersistentTile cfg c` recovers `some c` for every in-bounds tile `c`. -/
theorem persistentVisit?_encode (cfg : PersistentConfig) (hvalid : cfg.Valid)
    {c : List Nat} (hc : TileInBounds cfg.domain c) :
    persistentVisit? cfg (encodePersistentTile cfg c).2 (encodePersistentTile cfg c).1 = some c := by
  have ⟨hne, _, _⟩ := hvalid
  have hg_pos : 0 < cfg.effGroupSize := effGroupSize_pos cfg
  have hsplit_dom := domain_split hne
  rw [hsplit_dom] at hc
  obtain ⟨hc_split, hmid, hlast⟩ := tileInBounds_split_last hc
  have hempty : cfg.domain.isEmpty = false := List.isEmpty_eq_false_iff.mpr hne
  have hrem_recon : (encodePersistentTile cfg c).1 * cfg.waveSize + (encodePersistentTile cfg c).2 =
      encodeRem cfg c := by
    simp only [encodePersistentTile]
    have hdiv := Nat.div_add_mod (encodeRem cfg c) cfg.waveSize
    rw [Nat.mul_comm] at hdiv
    exact hdiv
  have htib_tail : TileInBounds (prefixDomain cfg.domain ++ [cfg.effGroupSize])
      (c.dropLast ++ [c.getLastD 0 % cfg.effGroupSize]) :=
    (tileInBounds_append_iff (tileInBounds_length hmid).symm).mpr
      ⟨hmid, TileInBounds.cons (Nat.mod_lt (c.getLastD 0) hg_pos) .nil⟩
  have hdec : decodeTail (encodeRem cfg c) (prefixDomain cfg.domain ++ [cfg.effGroupSize]) =
      (c.getLastD 0 / cfg.effGroupSize, c.dropLast ++ [c.getLastD 0 % cfg.effGroupSize]) := by
    simpa [encodeRem] using decodeTail_encode (c.getLastD 0 / cfg.effGroupSize) htib_tail
  have hlast_recon : c.getLastD 0 / cfg.effGroupSize * cfg.effGroupSize +
      c.getLastD 0 % cfg.effGroupSize = c.getLastD 0 := by
    have hdiv := Nat.div_add_mod (c.getLastD 0) cfg.effGroupSize
    rw [Nat.mul_comm] at hdiv
    exact hdiv
  have hdrop : (c.dropLast ++ [c.getLastD 0 % cfg.effGroupSize]).dropLast = c.dropLast := by
    simp [List.dropLast_append_of_ne_nil]
  have hgetLast : (c.dropLast ++ [c.getLastD 0 % cfg.effGroupSize]).getLastD 0 =
      c.getLastD 0 % cfg.effGroupSize :=
    getLastD_append_singleton c.dropLast (c.getLastD 0 % cfg.effGroupSize) 0
  simp only [persistentVisit?, hempty, Bool.false_eq_true, ↓reduceIte, hrem_recon,
    decodeRem, DecodedRem.coords, hdec, hdrop, hgetLast, hlast_recon, hlast]
  rw [← hc_split]

/-- Unsigned (#1552, #102 Q3 (b)). Left inverse: whenever `persistentVisit? cfg index w = some c`
with `index < cfg.waveSize`, the visited coordinate `c` is in bounds, `w < cfg.numWaves`,
and `encodePersistentTile cfg c = (w, index)`. -/
theorem encode_persistentVisit? (cfg : PersistentConfig) (hvalid : cfg.Valid)
    {index w : Nat} {c : List Nat}
    (hidx : index < cfg.waveSize) (hvis : persistentVisit? cfg index w = some c) :
    TileInBounds cfg.domain c ∧ w < cfg.numWaves ∧ encodePersistentTile cfg c = (w, index) := by
  have ⟨hne, hpos, hwave⟩ := hvalid
  have hg_pos : 0 < cfg.effGroupSize := effGroupSize_pos cfg
  have hempty : cfg.domain.isEmpty = false := List.isEmpty_eq_false_iff.mpr hne
  simp only [persistentVisit?, hempty, Bool.false_eq_true, ↓reduceIte] at hvis
  split at hvis
  · rename_i hlast
    have hc_eq : (decodeRem cfg (w * cfg.waveSize + index)).coords = c := Option.some.inj hvis
    have hrem_lt : w * cfg.waveSize + index < cfg.paddedDomainSize :=
      rem_lt_paddedDomainSize_of_lastCoord_lt cfg hvalid _ hlast
    have hw_lt : w < cfg.numWaves := by
      have hdiv_lt : (w * cfg.waveSize + index) / cfg.waveSize < cfg.numWaves :=
        div_lt_ceilDiv_of_lt hwave hrem_lt
      have hdiv_eq : (w * cfg.waveSize + index) / cfg.waveSize = w := by
        rw [Nat.mul_comm, Nat.mul_add_div hwave, Nat.div_eq_of_lt hidx, Nat.add_zero]
      rwa [hdiv_eq] at hdiv_lt
    have hdims_pos : ∀ d ∈ prefixDomain cfg.domain ++ [cfg.effGroupSize], 0 < d := by
      intro d hd
      rcases List.mem_append.mp hd with h1 | h2
      · exact prefixDomain_pos hne hpos d h1
      · rw [List.mem_singleton.mp h2]; exact hg_pos
    have hspec := decodeTail_spec (w * cfg.waveSize + index)
      (prefixDomain cfg.domain ++ [cfg.effGroupSize]) hdims_pos
    rcases hdec : decodeTail (w * cfg.waveSize + index)
        (prefixDomain cfg.domain ++ [cfg.effGroupSize]) with ⟨q, tailCoords⟩
    rw [hdec] at hspec
    obtain ⟨htib_tail, hrem_eq⟩ := hspec
    obtain ⟨htail_split, hmid_tib, hin_lt⟩ := tileInBounds_split_last htib_tail
    have hlast_def : (decodeRem cfg (w * cfg.waveSize + index)).lastCoord =
        q * cfg.effGroupSize + tailCoords.getLastD 0 := by
      simp [decodeRem, hdec]
    have hcoords_def : c = tailCoords.dropLast ++ [q * cfg.effGroupSize + tailCoords.getLastD 0] := by
      rw [← hc_eq]
      simp [decodeRem, DecodedRem.coords, hdec]
    have hc_tib : TileInBounds cfg.domain c := by
      rw [domain_split hne, hcoords_def]
      exact (tileInBounds_append_iff (tileInBounds_length hmid_tib).symm).mpr
        ⟨hmid_tib, TileInBounds.cons (hlast_def ▸ hlast) .nil⟩
    have hc_drop : c.dropLast = tailCoords.dropLast := by
      rw [hcoords_def]
      simp [List.dropLast_append_of_ne_nil]
    have hc_last : c.getLastD 0 = q * cfg.effGroupSize + tailCoords.getLastD 0 := by
      rw [hcoords_def]
      exact getLastD_append_singleton tailCoords.dropLast _ 0
    have hq_eq : c.getLastD 0 / cfg.effGroupSize = q := by
      rw [hc_last, Nat.mul_comm, Nat.mul_add_div hg_pos, Nat.div_eq_of_lt hin_lt, Nat.add_zero]
    have hr_eq : c.getLastD 0 % cfg.effGroupSize = tailCoords.getLastD 0 := by
      rw [hc_last, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hin_lt]
    have henc_rem : encodeRem cfg c = w * cfg.waveSize + index := by
      simp only [encodeRem, hq_eq, hr_eq, hc_drop, ← htail_split]
      exact hrem_eq
    have henc_tile : encodePersistentTile cfg c = (w, index) := by
      simp only [encodePersistentTile, henc_rem]
      have hdiv : (w * cfg.waveSize + index) / cfg.waveSize = w := by
        rw [Nat.mul_comm, Nat.mul_add_div hwave, Nat.div_eq_of_lt hidx, Nat.add_zero]
      have hmod : (w * cfg.waveSize + index) % cfg.waveSize = index := by
        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hidx]
      rw [hdiv, hmod]
    exact ⟨hc_tib, hw_lt, henc_tile⟩
  · cases hvis

/-! ## Permutation theorems for block-major and wave-major schedules -/

private theorem nodup_filterMap_of_inj {α β : Type} {l : List α} {f : α → Option β}
    (hnd : l.Nodup)
    (hinj : ∀ a₁ ∈ l, ∀ a₂ ∈ l, ∀ b, f a₁ = some b → f a₂ = some b → a₁ = a₂) :
    (l.filterMap f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons x xs ih =>
    obtain ⟨hx, hxs⟩ := List.nodup_cons.mp hnd
    have hih := ih hxs (fun a₁ h1 a₂ h2 =>
      hinj a₁ (List.mem_cons_of_mem x h1) a₂ (List.mem_cons_of_mem x h2))
    cases hfx : f x with
    | none => simp [hfx, hih]
    | some b =>
      simp only [List.filterMap_cons, hfx, List.nodup_cons]
      refine ⟨?_, hih⟩
      intro hmem
      rw [List.mem_filterMap] at hmem
      obtain ⟨y, hy, hfy⟩ := hmem
      have hxy : x = y := hinj x List.mem_cons_self y (List.mem_cons_of_mem x hy) b hfx hfy
      exact hx (hxy ▸ hy)

private theorem flatMap_filterMap_eq {α β γ : Type} (xs : List α) (ys : α → List β)
    (f : α → β → Option γ) :
    (xs.flatMap fun a => (ys a).filterMap (f a)) =
      (xs.flatMap fun a => (ys a).map (a, ·)).filterMap (fun p => f p.1 p.2) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.flatMap_cons, List.filterMap_append, List.filterMap_map, ih]
    rfl

private theorem nodup_prod_range (m n : Nat) :
    ((List.range m).flatMap fun i => (List.range n).map (i, ·)).Nodup := by
  apply nodup_flatMap_range
  · intro i _
    exact nodup_map_of_inj List.nodup_range (fun _ _ h => (Prod.mk.inj h).2)
  · intro i _ j _ hij p hpi hpj
    rw [List.mem_map] at hpi hpj
    obtain ⟨_, _, rfl⟩ := hpi
    obtain ⟨_, _, heq⟩ := hpj
    exact hij (Prod.mk.inj heq).1.symm

/-- Unsigned (#1552, #102 Q3 (b)). Under `cfg.Valid`, the block-major persistent schedule
(each of the `waveSize` blocks executing `blockTiles cfg index`) is a permutation of all
in-bounds tiles `domainTiles cfg.domain`. -/
theorem persistentBlockMajorTiles_perm (cfg : PersistentConfig) (hvalid : cfg.Valid) :
    (persistentBlockMajorTiles cfg).Perm (domainTiles cfg.domain) := by
  have hflat : persistentBlockMajorTiles cfg =
      ((List.range cfg.waveSize).flatMap fun index =>
          (List.range cfg.numWaves).map (index, ·)).filterMap
        (fun p => persistentVisit? cfg p.1 p.2) :=
    flatMap_filterMap_eq (List.range cfg.waveSize) (fun _ => List.range cfg.numWaves)
      (persistentVisit? cfg)
  have hnd : (persistentBlockMajorTiles cfg).Nodup := by
    rw [hflat]
    apply nodup_filterMap_of_inj (nodup_prod_range cfg.waveSize cfg.numWaves)
    intro p₁ hp₁ p₂ hp₂ c h1 h2
    simp only [List.mem_flatMap, List.mem_range, List.mem_map] at hp₁ hp₂
    obtain ⟨i₁, hi₁, w₁, _, rfl⟩ := hp₁
    obtain ⟨i₂, hi₂, w₂, _, rfl⟩ := hp₂
    have he₁ := (encode_persistentVisit? cfg hvalid hi₁ h1).2.2
    have he₂ := (encode_persistentVisit? cfg hvalid hi₂ h2).2.2
    have hpair : (w₁, i₁) = (w₂, i₂) := he₁.symm.trans he₂
    cases Prod.mk.inj hpair with
    | intro hw hi => rw [hw, hi]
  apply perm_of_nodup_iff hnd (nodup_domainTiles cfg.domain)
  intro c
  rw [mem_domainTiles_iff]
  simp only [persistentBlockMajorTiles, blockTiles, List.mem_flatMap, List.mem_range,
    List.mem_filterMap]
  constructor
  · rintro ⟨index, hidx, w, _, hvis⟩
    exact (encode_persistentVisit? cfg hvalid hidx hvis).1
  · intro hc
    obtain ⟨_, hw, hidx⟩ := encodePersistentTile_bounds cfg hvalid hc
    exact ⟨(encodePersistentTile cfg c).2, hidx, (encodePersistentTile cfg c).1, hw,
      persistentVisit?_encode cfg hvalid hc⟩

/-- Unsigned (#1552, #102 Q3 (b)). Under `cfg.Valid`, the wave-major persistent schedule
is a permutation of all in-bounds tiles `domainTiles cfg.domain`. -/
theorem persistentWaveMajorTiles_perm (cfg : PersistentConfig) (hvalid : cfg.Valid) :
    (persistentWaveMajorTiles cfg).Perm (domainTiles cfg.domain) := by
  have hflat : persistentWaveMajorTiles cfg =
      ((List.range cfg.numWaves).flatMap fun w =>
          (List.range cfg.waveSize).map (w, ·)).filterMap
        (fun p => persistentVisit? cfg p.2 p.1) :=
    flatMap_filterMap_eq (List.range cfg.numWaves) (fun _ => List.range cfg.waveSize)
      (fun w index => persistentVisit? cfg index w)
  have hnd : (persistentWaveMajorTiles cfg).Nodup := by
    rw [hflat]
    apply nodup_filterMap_of_inj (nodup_prod_range cfg.numWaves cfg.waveSize)
    intro p₁ hp₁ p₂ hp₂ c h1 h2
    simp only [List.mem_flatMap, List.mem_range, List.mem_map] at hp₁ hp₂
    obtain ⟨w₁, _, i₁, hi₁, rfl⟩ := hp₁
    obtain ⟨w₂, _, i₂, hi₂, rfl⟩ := hp₂
    have he₁ := (encode_persistentVisit? cfg hvalid hi₁ h1).2.2
    have he₂ := (encode_persistentVisit? cfg hvalid hi₂ h2).2.2
    exact he₁.symm.trans he₂
  apply perm_of_nodup_iff hnd (nodup_domainTiles cfg.domain)
  intro c
  rw [mem_domainTiles_iff]
  simp only [persistentWaveMajorTiles, List.mem_flatMap, List.mem_range, List.mem_filterMap]
  constructor
  · rintro ⟨w, _, index, hidx, hvis⟩
    exact (encode_persistentVisit? cfg hvalid hidx hvis).1
  · intro hc
    obtain ⟨_, hw, hidx⟩ := encodePersistentTile_bounds cfg hvalid hc
    exact ⟨(encodePersistentTile cfg c).1, hw, (encodePersistentTile cfg c).2, hidx,
      persistentVisit?_encode cfg hvalid hc⟩

/-- Unsigned (#1552, #102 Q3 (b)). Wave-major and block-major persistent schedules are
permutations of each other under `cfg.Valid`. -/
theorem persistentWaveMajorTiles_perm_blockMajor (cfg : PersistentConfig) (hvalid : cfg.Valid) :
    (persistentWaveMajorTiles cfg).Perm (persistentBlockMajorTiles cfg) :=
  (persistentWaveMajorTiles_perm cfg hvalid).trans
    (persistentBlockMajorTiles_perm cfg hvalid).symm

/-! ## Tile independence and grid-level equivalence -/

/-- Unsigned (#1552, #102 Q3 (b)). Tile independence over `domain`: any two distinct
in-bounds tiles commute under `runTile`. -/
def TileIndependent {σ : Type} (runTile : List Nat → σ → σ) (domain : List Nat) : Prop :=
  ∀ c₁ c₂, TileInBounds domain c₁ → TileInBounds domain c₂ → c₁ ≠ c₂ →
    Erase.Commutes runTile c₁ c₂

/-- Unsigned (#1552, #102 Q3 (b)). Footprint-based non-interference over a cell-indexed state
`Cell → Val`: each in-bounds tile only modifies cells in `writes c`, its written outputs depend
only on cells in `reads c`, and distinct in-bounds tiles have no write-read or write-write
conflict. -/
structure DisjointFootprints {Cell Val : Type}
    (runTile : List Nat → (Cell → Val) → (Cell → Val))
    (domain : List Nat)
    (reads writes : List Nat → Cell → Prop) : Prop where
  frame : ∀ c, TileInBounds domain c → ∀ (s : Cell → Val) (p : Cell),
    ¬ writes c p → runTile c s p = s p
  readsDetermine : ∀ c, TileInBounds domain c → ∀ (s₁ s₂ : Cell → Val),
    (∀ p, reads c p → s₁ p = s₂ p) →
    ∀ p, writes c p → runTile c s₁ p = runTile c s₂ p
  disjointWriteRead : ∀ c₁ c₂, TileInBounds domain c₁ → TileInBounds domain c₂ → c₁ ≠ c₂ →
    ∀ p, writes c₁ p → ¬ reads c₂ p
  disjointWriteWrite : ∀ c₁ c₂, TileInBounds domain c₁ → TileInBounds domain c₂ → c₁ ≠ c₂ →
    ∀ p, writes c₁ p → ¬ writes c₂ p

/-- Unsigned (#1552, #102 Q3 (b)). Disjoint tile footprints imply `TileIndependent`. -/
theorem tileIndependent_of_disjointFootprints {Cell Val : Type}
    {runTile : List Nat → (Cell → Val) → (Cell → Val)}
    {domain : List Nat} {reads writes : List Nat → Cell → Prop}
    (h : DisjointFootprints runTile domain reads writes) :
    TileIndependent runTile domain := by
  intro c₁ c₂ hc₁ hc₂ hne s
  funext p
  by_cases hw₁ : writes c₁ p
  · have hnw₂ : ¬ writes c₂ p := h.disjointWriteWrite c₁ c₂ hc₁ hc₂ hne p hw₁
    rw [h.frame c₂ hc₂ (runTile c₁ s) p hnw₂]
    exact h.readsDetermine c₁ hc₁ (runTile c₂ s) s
      (fun q hq => h.frame c₂ hc₂ s q (fun hw₂q => h.disjointWriteRead c₂ c₁ hc₂ hc₁ hne.symm q hw₂q hq))
      p hw₁
  · by_cases hw₂ : writes c₂ p
    · rw [h.frame c₁ hc₁ (runTile c₂ s) p hw₁]
      exact (h.readsDetermine c₂ hc₂ (runTile c₁ s) s
        (fun q hq => h.frame c₁ hc₁ s q (fun hw₁q => h.disjointWriteRead c₁ c₂ hc₁ hc₂ hne q hw₁q hq))
        p hw₂).symm
    · rw [h.frame c₁ hc₁ (runTile c₂ s) p hw₁, h.frame c₂ hc₂ s p hw₂,
        h.frame c₂ hc₂ (runTile c₁ s) p hw₂, h.frame c₁ hc₁ s p hw₁]

private theorem runSteps_eq_plainGrid_of_perm {σ : Type} (runTile : List Nat → σ → σ)
    {domain : List Nat} {sched : List (List Nat)}
    (hp : sched.Perm (domainTiles domain))
    (hind : TileIndependent runTile domain) (s : σ) :
    Erase.runSteps runTile sched s = Erase.runSteps runTile (domainTiles domain) s := by
  apply Erase.runSteps_eq_of_perm runTile hp _ s
  intro a b _ hba
  by_cases hab : a = b
  · subst hab; exact fun _ => rfl
  · have hb : b ∈ domainTiles domain := hba.subset List.mem_cons_self
    have ha : a ∈ domainTiles domain := hba.subset (List.mem_cons_of_mem b List.mem_cons_self)
    exact hind a b ((mem_domainTiles_iff domain a).mp ha) ((mem_domainTiles_iff domain b).mp hb) hab

/-- Unsigned (#1552, #102 Q3 (b)). Any tile-granular order (each tile's body runs atomically),
i.e. any permutation of `persistentBlockMajorTiles cfg`, gives the same result as the plain grid
launch when `cfg.Valid` and `TileIndependent runTile cfg.domain`. -/
theorem runPersistent_of_perm {σ : Type} (cfg : PersistentConfig)
    (runTile : List Nat → σ → σ) {sched : List (List Nat)}
    (hvalid : cfg.Valid) (hperm : sched.Perm (persistentBlockMajorTiles cfg))
    (hind : TileIndependent runTile cfg.domain) (s : σ) :
    Erase.runSteps runTile sched s = Erase.runSteps runTile (domainTiles cfg.domain) s :=
  runSteps_eq_plainGrid_of_perm runTile (hperm.trans (persistentBlockMajorTiles_perm cfg hvalid)) hind s

/-- Unsigned (#1552, #102 Q3 (b)). Block-major persistent execution equals plain grid execution
under `cfg.Valid` and `TileIndependent`. -/
theorem runPersistentBlockMajor_eq_plainGrid {σ : Type} (cfg : PersistentConfig)
    (runTile : List Nat → σ → σ) (hvalid : cfg.Valid)
    (hind : TileIndependent runTile cfg.domain) (s : σ) :
    Erase.runSteps runTile (persistentBlockMajorTiles cfg) s =
      Erase.runSteps runTile (domainTiles cfg.domain) s :=
  runPersistent_of_perm cfg runTile hvalid (List.Perm.refl _) hind s

/-- Unsigned (#1552, #102 Q3 (b)). Wave-major persistent execution equals plain grid execution
under `cfg.Valid` and `TileIndependent`. -/
theorem runPersistentWaveMajor_eq_plainGrid {σ : Type} (cfg : PersistentConfig)
    (runTile : List Nat → σ → σ) (hvalid : cfg.Valid)
    (hind : TileIndependent runTile cfg.domain) (s : σ) :
    Erase.runSteps runTile (persistentWaveMajorTiles cfg) s =
      Erase.runSteps runTile (domainTiles cfg.domain) s :=
  runPersistent_of_perm cfg runTile hvalid
    (persistentWaveMajorTiles_perm_blockMajor cfg hvalid) hind s

/-- Unsigned (#1552, #102 Q3 (b)). Footprint-disjoint corollary: any interleaving `sched`
permuting `persistentBlockMajorTiles cfg` (in particular, block-major and wave-major persistent
launches) equals plain grid execution whenever tiles have disjoint footprints. -/
theorem runPersistent_eq_plainGrid_of_disjointFootprints {Cell Val : Type}
    (cfg : PersistentConfig)
    (runTile : List Nat → (Cell → Val) → (Cell → Val))
    (reads writes : List Nat → Cell → Prop)
    {sched : List (List Nat)}
    (hvalid : cfg.Valid) (hperm : sched.Perm (persistentBlockMajorTiles cfg))
    (hfoot : DisjointFootprints runTile cfg.domain reads writes)
    (s : Cell → Val) :
    Erase.runSteps runTile sched s = Erase.runSteps runTile (domainTiles cfg.domain) s :=
  runPersistent_of_perm cfg runTile hvalid hperm (tileIndependent_of_disjointFootprints hfoot) s

#axiomsClean rem_lt_paddedDomainSize_of_lastCoord_lt
#axiomsClean lastCoord_lt_iff_guarded
#axiomsClean persistentVisit?_eq_guarded
#axiomsClean mem_domainTiles_iff
#axiomsClean nodup_domainTiles
#axiomsClean encodePersistentTile_bounds
#axiomsClean persistentVisit?_encode
#axiomsClean encode_persistentVisit?
#axiomsClean persistentBlockMajorTiles_perm
#axiomsClean persistentWaveMajorTiles_perm
#axiomsClean persistentWaveMajorTiles_perm_blockMajor
#axiomsClean tileIndependent_of_disjointFootprints
#axiomsClean runPersistent_of_perm
#axiomsClean runPersistentBlockMajor_eq_plainGrid
#axiomsClean runPersistentWaveMajor_eq_plainGrid
#axiomsClean runPersistent_eq_plainGrid_of_disjointFootprints

end VeriTile.TileLang.Persistent
