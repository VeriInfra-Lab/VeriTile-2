import VeriTile.Dist.Event.Instances

/-! Rank queries, peer copies and waits of TileScale, compared with the
Triton-distributed rows they correspond to. The caller supplies evaluated
operands: resolved physical cells (after any peer remapping) and the scope
and semantics strings of a wait. The wait API is
[sync.py:28–131](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/sync.py#L28-L131)
at the API pin. Elaboration from the `tilescale { }` grammar is not part of
this module. -/
namespace VeriTile.TileLang.Scale.Comm
open VeriTile.Dist Primitive Frontend.TritonDist
open private instantiateResolved from VeriTile.Dist.Event.Instances

/-- `BinaryRelation` of `_wait` at the API pin. -/
inductive Relation where
  | eq | ne | ge | le | gt | lt
  deriving DecidableEq

/-- The §5.5 row of the same name. -/
def Relation.row : Relation → Row
  | .eq => Rows.TileScale.«wait_eq»
  | .ne => Rows.TileScale.«wait_ne»
  | .ge => Rows.TileScale.«wait_ge»
  | .le => Rows.TileScale.«wait_le»
  | .gt => Rows.TileScale.«wait_gt»
  | .lt => Rows.TileScale.«wait_lt»

def Relation.cmp : Relation → Cmp
  | .eq => .eq | .ne => .ne | .ge => .ge | .le => .le | .gt => .gt | .lt => .lt

/-- The `dl.wait` reading with the same comparison, if there is one. -/
def Relation.reading? : Relation → Option DL.WaitReading
  | .eq => some .eq
  | .ge => some .ge
  | _ => none

/-- `_enum_value` at the API pin upper-cases a string and looks it up in
`WaitScope` (`SYS`, `GPU`) and `WaitSemantics` (`ACQUIRE`, `VOLATILE`); any
other string raises. The Python defaults are `"sys"` and `"acquire"`.
`ACQUIRE` is an atomic acquire at the named scope (A1, clause (c));
`VOLATILE` is a poll by plain loads (W1), as for the other TileScale calls in
`Scale/Mem.lean`.
shortcut: `Char.toUpper` maps ASCII only, while Python's `str.upper` also
maps a few other letters (for example `ſ` to `S`); such spellings are
rejected here. Upgrade if a pinned call site uses one. -/
def waitMode (scope semantics : String) : Option CudaMode := do
  -- Compared as character lists: `String.toUpper` does not reduce in proofs.
  let upper (t : String) := t.toList.map Char.toUpper
  let s ← if upper scope = "SYS".toList then some Scope.sys
    else if upper scope = "GPU".toList then some .gpu else none
  if upper semantics = "ACQUIRE".toList then some (.atomic s .acquire)
  else if upper semantics = "VOLATILE".toList then some .plain else none

/-- A TileScale wait on the resolved word `args.word` against `args.value`.
A rejected string produces no event. -/
def lowerWait (rel : Relation) (scope semantics : String) (args : Args) : Option Instance := do
  rel.row.instantiate { args with cuda := ← waitMode scope semantics }

theorem lowerWait_eq {scope semantics : String} {m : CudaMode}
    (hm : waitMode scope semantics = some m) (rel : Relation) (x : Args) :
    lowerWait rel scope semantics x =
      some (.events [.wait (.word x.word) rel.cmp x.value (Ordering.cuda.mode m)]) := by
  cases rel <;> simp only [lowerWait, hm] <;> rfl

/-! ## Rank queries -/

/-- `get_rank` instantiates exactly as `dl.rank`: no event. -/
theorem get_rank_eq_dl (x : Args) :
    Rows.TileScale.«get_rank».instantiate x = Rows.DL.«rank».instantiate x ∧
      Rows.DL.«rank».instantiate x = some (.events []) := ⟨rfl, rfl⟩

/-- `get_num_ranks` instantiates exactly as `dl.num_ranks`: no event. -/
theorem get_num_ranks_eq_dl (x : Args) :
    Rows.TileScale.«get_num_ranks».instantiate x = Rows.DL.«num_ranks».instantiate x ∧
      Rows.DL.«num_ranks».instantiate x = some (.events []) := ⟨rfl, rfl⟩

/-! ## Peer copies -/

def copyRows : List Row :=
  [Rows.TileScale.«put_block», Rows.TileScale.«get_block»,
   Rows.TileScale.«put_warp», Rows.TileScale.«get_warp»]

/-- Each lane of a peer copy is the plain load that `Rows.LanguageExtra.ld`
emits for the source cell followed by the plain store that
`Rows.LanguageExtra.st` emits for the destination cell. The peer address
comes from `dl.symm_at`, which emits nothing. -/
theorem copy_lane_eq_ld_st (r : Row) (hr : r ∈ copyRows) (x : Args)
    (h : x.src.length = x.dst.length) :
    r.instantiate x = some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
      [.access .load s .plain, .access .store d .plain])) ∧
    (∀ s d,
      Rows.LanguageExtra.«ld».instantiate { x with cells := [s], cuda := .plain } =
        some (.lanes [[.access .load s .plain]]) ∧
      Rows.LanguageExtra.«st».instantiate { x with cells := [d], cuda := .plain } =
        some (.lanes [[.access .store d .plain]])) ∧
    Rows.DL.«symm_at».instantiate x = some (.events []) := by
  refine ⟨?_, fun _ _ => ⟨rfl, rfl⟩, rfl⟩
  simp only [copyRows, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl | rfl | rfl <;>
    simp [Row.instantiate, instantiateResolved, h] <;> rfl

/-! ## Waits -/

/-- With `ACQUIRE`, `wait_eq` and `wait_ge` emit exactly the one observation
that `dl.wait` makes of a one-word wait under the equality or
greater-or-equal reading, at the same scope. -/
theorem wait_eq_dl {rel : Relation} {reading : DL.WaitReading}
    (hr : rel.reading? = some reading) {scope semantics : String} {s : Scope}
    (hm : waitMode scope semantics = some (.atomic s .acquire)) (x : Args) :
    lowerWait rel scope semantics x =
      some (.events [(DL.Wait.mk x.word 1 x.value s .acquire).event reading 0]) ∧
    Rows.DL.«wait».instantiate { x with count := 1, scope := s, order := .acquire, reading } =
      some (.wordWait ⟨x.word, 1, x.value, s, .acquire⟩ reading) := by
  refine ⟨?_, rfl⟩
  rw [lowerWait_eq hm]
  cases rel <;> cases reading <;> simp [Relation.reading?] at hr <;> rfl

/-- `wait_ne`, `wait_gt`, `wait_le` and `wait_lt` emit no single observation
of any `dl.wait`, whatever their strings. -/
theorem wait_other_no_dl {rel : Relation} (hr : rel.reading? = none)
    (scope semantics : String) (x : Args) (w : DL.Wait) (reading : DL.WaitReading)
    (i : Fin w.count) :
    lowerWait rel scope semantics x ≠ some (.events [w.event reading i]) := by
  cases hm : waitMode scope semantics with
  | none => simp [lowerWait, hm]
  | some m =>
    rw [lowerWait_eq hm]
    cases rel <;> cases reading <;>
      simp_all [Relation.reading?, Relation.cmp, DL.Wait.event]

/-- Calls recorded with no Triton-distributed counterpart in
`documents/dist/TileScaleSubset.md`: the four waits of `wait_other_no_dl`
and the two block rendezvous, which have no identical SHMEM barrier. -/
def noCounterpart : List Row :=
  [Rows.TileScale.«wait_ne», Rows.TileScale.«wait_gt», Rows.TileScale.«wait_le»,
   Rows.TileScale.«wait_lt», Rows.TileScale.«sync_blocks», Rows.TileScale.«barrier_blocks»]

end VeriTile.TileLang.Scale.Comm
