import VeriTile.TileLang.Scale.PeerCopyCut
import VeriTile.TileLang.Scale.LocalNormalCopy

/-! (#2596). Additive per-statement `T.copy` dispatcher combining `PeerCopyCut` (remote PE
`T.copy`, lowering via `LowerRemoteSIMTCopy` -> `cp_block` / `threadgroup_cp`) and
`LocalNormalCopy` (local `T.copy` with no `src_pe`/`dst_pe` or literal `-1` `src_pe`/`dst_pe`,
lowering via `LowerNormal`), leaving every frozen definition and existing `VeriTile/` module
untouched.

At `tile-ai/tilescale@71e7145` (`src/cuda/op/copy.cc:977-1031`, `src/op/copy.cc:31-83`,
`src/op/distributed_utils.h:21-26`), `IsRemotePE(-1) == false`: literal `-1` `src_pe`/`dst_pe`
keywords route through `LowerNormal` (`LocalNormalCopy`), never `cp_block` (`PeerCopyCut`), while
any non-literal-`-1` `src_pe` or `dst_pe` (including remote rank expressions and dynamic variables
whose runtime value happens to be `-1`) stays on the `PeerCopyCut` communication-cut path (where
a non-literal `-1` fails closed with `"non-literal peer -1"`).

This module provides:
1. **Per-statement classification and mutual exclusion** (`MixedCopyDispatch`):
   - `isRemotePeerCopyStmt` (claimed by `PeerCopyCut`) vs `isLocalNormalCopyStmt` (claimed by
     `LocalNormalCopy`).
   - Syntactic disjointness (`mixedCopy_disjoint_claim`) and exact partition of every
     `.invoke `T.copy args` (`mixedCopy_partition_copy`).
   - Semantic disjointness: no statement claimed by `LocalNormalCopy` is ever admitted by
     `Cursor.resolvePeerCopy` (`isLocalNormalCopyStmt_resolvePeerCopy_not_ok`), and no statement
     claimed by `PeerCopyCut` is ever admitted by `LocalNormalCopy`'s TileScale builders
     (`isRemotePeerCopyStmt_localNormalCopy_not_ok`).
2. **Combined execution stack** (`Cursor.siteWithMixedCopy`, `Cursor.resolveCutWithMixedCopy`,
   `Cursor.programWithMixedCopy`, `Nested.programWithMixedCopy`, `Unroll.programWithMixedCopy`,
   `Nested.threadLaunchAtWithMixedCopy`), with footprint soundness, frame preservation, W1
   no-`SyncEdge` preservation, `T.atomic_add` W6 refusal preservation, exact agreement with
   frozen `Cursor.program` / `Nested.program` when no `T.copy` or `T.atomic_add` appears, and
   exact agreement with each landed single-cut program (`PeerCopyCut` on bodies with no
   `LocalNormalCopy`-claimed `T.copy`, and `LocalNormalCopy` on bodies with no
   `PeerCopyCut`-claimed `T.copy`) across `Cursor`, `Nested`, `Unroll`, and per-thread launch.

No DRF claim: footprints only; race freedom of mixed bodies (including remote-vs-local writes to
one buffer) remains a launch-level obligation. -/

namespace VeriTile.TileLang.Scale.MixedCopyDispatch
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell RoundingModel)

/-! ## Per-Statement Classification Predicates -/

/-- Whether a `T.copy` argument list is claimed by `PeerCopyCut`: it carries a `src_pe` or
`dst_pe` keyword and is not a well-formed local literal-`-1` `T.copy` argument list. -/
def isRemotePeerCopyArgs (args : List Argument) : Bool :=
  PeerCopyCut.isPeerCopyArgs args && !LocalNormalCopy.isLocalNormalCopyArgs args

/-- Whether a `T.copy` argument list is claimed by `LocalNormalCopy`: either no `src_pe`/`dst_pe`
keyword is present, or every present `src_pe`/`dst_pe` keyword is literal `-1` with well-ordered
unique keywords. -/
def isLocalNormalCopyDispatchArgs (args : List Argument) : Bool :=
  !isRemotePeerCopyArgs args

/-- Statement-level predicate for `PeerCopyCut` ownership: `.invoke `T.copy args` with at least
one non-literal-`-1` (or malformed) `src_pe`/`dst_pe` keyword. -/
def isRemotePeerCopyStmt : Statement → Bool
  | .invoke `T.copy args => isRemotePeerCopyArgs args
  | _ => Bool.false

/-- Statement-level predicate for `LocalNormalCopy` ownership: `.invoke `T.copy args` that is not
claimed by `PeerCopyCut` (plain `T.copy`, or `T.copy` whose present `src_pe`/`dst_pe` keywords
are all literal `-1`). -/
def isLocalNormalCopyStmt : Statement → Bool
  | .invoke `T.copy args => isLocalNormalCopyDispatchArgs args
  | _ => Bool.false

/-- Statements handled differently by the mixed-copy dispatcher than by frozen `Cursor.resolveCut`:
every `T.copy` statement and every `T.atomic_add` statement (statement or assignment form). -/
def isCopyOrAtomicAdd : Statement → Bool
  | .invoke `T.copy _ => Bool.true
  | s => PeerCopyCut.isAtomicAdd s

/-- Defensive refusal when a `LocalNormalCopy`-claimed `T.copy` is passed directly to
`Cursor.resolveCutWithMixedCopy` (under `siteWithMixedCopy`, such calls stay in the local segment
and never reach the cut resolver). -/
def localCopyNotACutRefusal : String :=
  "local LowerNormal T.copy is not a communication cut (handled by LocalNormalCopy)"

/-- `PeerCopyCut.isPeerCopyArgs` and `LocalNormalCopy.hasPeKeyword` coincide definitionally. -/
theorem isPeerCopyArgs_eq_hasPeKeyword (args : List Argument) :
    PeerCopyCut.isPeerCopyArgs args = LocalNormalCopy.hasPeKeyword args := rfl

/-! ## Syntactic Mutual Exclusion and Complete Partition -/

/-- **Mutual exclusion (no double claim):** for every statement `s`, `PeerCopyCut` and
`LocalNormalCopy` never both claim `s`. -/
theorem mixedCopy_disjoint_claim (s : Statement) :
    ¬ (isRemotePeerCopyStmt s = Bool.true ∧ isLocalNormalCopyStmt s = Bool.true) := by
  cases s with
  | invoke fn args =>
    by_cases h : fn = `T.copy
    · subst h
      simp [isRemotePeerCopyStmt, isLocalNormalCopyStmt, isLocalNormalCopyDispatchArgs]
    · simp [isRemotePeerCopyStmt, isLocalNormalCopyStmt, h]
  | _ => simp [isRemotePeerCopyStmt, isLocalNormalCopyStmt]

theorem mixedCopy_remote_implies_not_local {s : Statement}
    (h : isRemotePeerCopyStmt s = Bool.true) :
    isLocalNormalCopyStmt s = Bool.false := by
  cases hloc : isLocalNormalCopyStmt s with
  | «false» => rfl
  | «true» => exact False.elim (mixedCopy_disjoint_claim s ⟨h, hloc⟩)

theorem mixedCopy_local_implies_not_remote {s : Statement}
    (h : isLocalNormalCopyStmt s = Bool.true) :
    isRemotePeerCopyStmt s = Bool.false := by
  cases hrem : isRemotePeerCopyStmt s with
  | «false» => rfl
  | «true» => exact False.elim (mixedCopy_disjoint_claim s ⟨hrem, h⟩)

/-- **Exact partition of `T.copy`:** every `.invoke `T.copy args` statement is claimed by
exactly one of `PeerCopyCut` or `LocalNormalCopy`. -/
theorem mixedCopy_partition_copy (args : List Argument) :
    (isRemotePeerCopyStmt (.invoke `T.copy args) = Bool.true ∧
      isLocalNormalCopyStmt (.invoke `T.copy args) = Bool.false) ∨
    (isRemotePeerCopyStmt (.invoke `T.copy args) = Bool.false ∧
      isLocalNormalCopyStmt (.invoke `T.copy args) = Bool.true) := by
  cases hr : isRemotePeerCopyArgs args with
  | «true» =>
    exact .inl ⟨by simp [isRemotePeerCopyStmt, hr],
      by simp [isLocalNormalCopyStmt, isLocalNormalCopyDispatchArgs, hr]⟩
  | «false» =>
    exact .inr ⟨by simp [isRemotePeerCopyStmt, hr],
      by simp [isLocalNormalCopyStmt, isLocalNormalCopyDispatchArgs, hr]⟩

/-- Non-`T.copy` statements are claimed by neither `PeerCopyCut` nor `LocalNormalCopy`. -/
theorem mixedCopy_non_copy_neither {s : Statement} (h : ∀ args, s ≠ .invoke `T.copy args) :
    isRemotePeerCopyStmt s = Bool.false ∧ isLocalNormalCopyStmt s = Bool.false := by
  cases s with
  | invoke fn args =>
    have hne : fn ≠ `T.copy := fun hfn => h args (by rw [hfn])
    simp [isRemotePeerCopyStmt, isLocalNormalCopyStmt]
  | _ => simp [isRemotePeerCopyStmt, isLocalNormalCopyStmt]

/-! ## Semantic Disjointness Against `PeerCopyCut` and `LocalNormalCopy` -/

private theorem parseKeywords_hasPe {rest : List Argument} {accS accD sP dP : Option Value}
    (h : PeerCopyCut.parseKeywords rest accS accD = .ok (sP, dP)) :
    (accS.isSome || accD.isSome || PeerCopyCut.isPeerCopyArgs rest) = Bool.true := by
  induction rest generalizing accS accD with
  | nil =>
    unfold PeerCopyCut.parseKeywords at h
    split at h
    · rename_i hs; simp [hs]
    · cases h
  | cons a tl ih =>
    cases a with
    | pos _ => cases h
    | keyword k v =>
      by_cases hsrc : k = `src_pe
      · subst hsrc
        simp [PeerCopyCut.isPeerCopyArgs]
      · by_cases hdst : k = `dst_pe
        · subst hdst
          simp [PeerCopyCut.isPeerCopyArgs]
        · unfold PeerCopyCut.parseKeywords at h
          simp [hsrc, hdst] at h

private def isPosArg : Argument → Bool
  | .pos _ => Bool.true
  | _ => Bool.false

private def kwName? : Argument → Option Name
  | .keyword k _ => some k
  | _ => none

private def isLocalNormalPeArg : Argument → Bool
  | .keyword n v =>
    if n == `src_pe || n == `dst_pe then LocalNormalCopy.isLiteralNegOne v else Bool.true
  | .pos _ => Bool.false

private theorem isLocalNormalCopyArgs_eq (args : List Argument) :
    LocalNormalCopy.isLocalNormalCopyArgs args =
      (((args.dropWhile isPosArg).filterMap kwName?).length == (args.dropWhile isPosArg).length &&
        decide ((args.dropWhile isPosArg).filterMap kwName?).Nodup &&
        (args.dropWhile isPosArg).all isLocalNormalPeArg) := rfl

private theorem parseKeywords_noPos {rest : List Argument} {accS accD sP dP : Option Value}
    (h : PeerCopyCut.parseKeywords rest accS accD = .ok (sP, dP)) :
    rest.dropWhile isPosArg = rest := by
  cases rest with
  | nil => rfl
  | cons a tl =>
    cases a with
    | pos _ => cases h
    | keyword _ _ => rfl

private theorem parseKeywords_pe_mem {rest : List Argument} {accS accD sP dP : Option Value}
    (h : PeerCopyCut.parseKeywords rest accS accD = .ok (sP, dP))
    (haccS : ∀ v, accS = some v → LocalNormalCopy.isLiteralNegOne v = Bool.true)
    (haccD : ∀ v, accD = some v → LocalNormalCopy.isLiteralNegOne v = Bool.true)
    (hall : rest.all (fun
      | .keyword n v =>
        if n == `src_pe || n == `dst_pe then LocalNormalCopy.isLiteralNegOne v else Bool.true
      | .pos _ => Bool.false) = Bool.true) :
    (∀ v, sP = some v → LocalNormalCopy.isLiteralNegOne v = Bool.true) ∧
    (∀ v, dP = some v → LocalNormalCopy.isLiteralNegOne v = Bool.true) := by
  induction rest generalizing accS accD with
  | nil =>
    unfold PeerCopyCut.parseKeywords at h
    split at h
    · cases h; exact ⟨haccS, haccD⟩
    · cases h
  | cons a tl ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hall
    cases a with
    | pos _ => cases h
    | keyword k v =>
      by_cases hsrc : k = `src_pe
      · subst hsrc
        cases accS with
        | some _ => cases h
        | none =>
          simp only [PeerCopyCut.parseKeywords] at h
          have hv : LocalNormalCopy.isLiteralNegOne v = Bool.true := by simpa using hall.1
          exact ih h (fun w hw => by cases hw; exact hv) haccD hall.2
      · by_cases hdst : k = `dst_pe
        · subst hdst
          cases accD with
          | some _ => cases h
          | none =>
            simp only [PeerCopyCut.parseKeywords] at h
            have hv : LocalNormalCopy.isLiteralNegOne v = Bool.true := by simpa using hall.1
            exact ih h haccS (fun w hw => by cases hw; exact hv) hall.2
        · unfold PeerCopyCut.parseKeywords at h
          simp [hsrc, hdst] at h

private theorem isLiteralNegOne_eq {v : Value} (h : LocalNormalCopy.isLiteralNegOne v = Bool.true) :
    v = .neg (.integer 1) := by
  cases v with
  | neg x =>
    cases x with
    | integer n =>
      cases n with
      | zero => simp [LocalNormalCopy.isLiteralNegOne] at h
      | succ m =>
        cases m with
        | zero => rfl
        | succ _ => simp [LocalNormalCopy.isLiteralNegOne] at h
    | _ => simp [LocalNormalCopy.isLiteralNegOne] at h
  | _ => simp [LocalNormalCopy.isLiteralNegOne] at h

/-- **Semantic disjointness (Local -> Peer):** no `T.copy` claimed by `LocalNormalCopy` is ever
admitted by `Cursor.resolvePeerCopy`. -/
theorem isLocalNormalCopyStmt_resolvePeerCopy_not_ok {q : Cursor} {a : Agent}
    {args : List Argument} (h : isLocalNormalCopyStmt (.invoke `T.copy args) = Bool.true) :
    ∀ n, q.resolvePeerCopy (.invoke `T.copy args) a args ≠ .ok n := by
  intro n hok
  obtain ⟨_, _, _, _, P, _, -, -, -, hP, -, -⟩ := Cursor.resolvePeerCopy_spec hok
  obtain ⟨-, -, -, -, -, -, -, parsed, srcPe, dstPe, hp, hsrc, hdst, hexact⟩ :=
    Cursor.peerCopyPlan_invariants hP
  cases args with
  | nil => cases hp
  | cons a1 args1 =>
    cases a1 with
    | keyword _ _ => cases hp
    | pos srcV =>
      cases args1 with
      | nil => cases hp
      | cons a2 rest =>
        cases a2 with
        | keyword _ _ => cases hp
        | pos dstV =>
          simp only [PeerCopyCut.parseArgs, bind, Except.bind, pure, Except.pure] at hp
          cases hkw : PeerCopyCut.parseKeywords rest none none with
          | error _ => simp [hkw] at hp
          | ok pair =>
            obtain ⟨sP, dP⟩ := pair
            simp only [hkw, Except.ok.injEq] at hp
            subst hp
            have hhas : PeerCopyCut.isPeerCopyArgs (.pos srcV :: .pos dstV :: rest) = Bool.true := by
              have hr := parseKeywords_hasPe hkw
              simp only [Option.isSome_none, Bool.false_or] at hr
              simpa [PeerCopyCut.isPeerCopyArgs] using hr
            have hloc : LocalNormalCopy.isLocalNormalCopyArgs (.pos srcV :: .pos dstV :: rest) =
                Bool.true := by
              simp only [isLocalNormalCopyStmt, isLocalNormalCopyDispatchArgs, isRemotePeerCopyArgs,
                hhas, Bool.true_and, Bool.not_not] at h
              exact h
            rw [isLocalNormalCopyArgs_eq] at hloc
            have hdrop : (Argument.pos srcV :: Argument.pos dstV :: rest).dropWhile isPosArg =
                rest := by
              simp only [List.dropWhile_cons, isPosArg, ↓reduceIte]
              exact parseKeywords_noPos hkw
            rw [hdrop] at hloc
            simp only [Bool.and_eq_true] at hloc
            obtain ⟨hsLit, hdLit⟩ := parseKeywords_pe_mem hkw
              (fun _ hw => nomatch hw) (fun _ hw => nomatch hw) hloc.2
            have hnoS : PeerCopyCut.isRemotePe srcPe = Bool.false := by
              cases hsP : sP with
              | none =>
                rw [hsP] at hsrc
                have : srcPe = none := Except.ok.inj hsrc.symm
                rw [this]; rfl
              | some v =>
                have hv := isLiteralNegOne_eq (hsLit v hsP)
                rw [hsP, hv] at hsrc
                have : q.peerCopyDone.peArg (some (.neg (.integer 1))) = .ok (some (-1)) := by rfl'
                rw [this] at hsrc
                have : srcPe = some (-1) := Except.ok.inj hsrc.symm
                rw [this]; rfl
            have hnoD : PeerCopyCut.isRemotePe dstPe = Bool.false := by
              cases hdP : dP with
              | none =>
                rw [hdP] at hdst
                have : dstPe = none := Except.ok.inj hdst.symm
                rw [this]; rfl
              | some v =>
                have hv := isLiteralNegOne_eq (hdLit v hdP)
                rw [hdP, hv] at hdst
                have : q.peerCopyDone.peArg (some (.neg (.integer 1))) = .ok (some (-1)) := by rfl'
                rw [this] at hdst
                have : dstPe = some (-1) := Except.ok.inj hdst.symm
                rw [this]; rfl
            rcases hexact with ⟨h1, _⟩ | ⟨_, h2⟩
            · rw [hnoS] at h1; cases h1
            · rw [hnoD] at h2; cases h2

private theorem drop_takeWhile_length {α : Type} (p : α → Bool) :
    ∀ l : List α, l.drop (l.takeWhile p).length = l.dropWhile p
  | [] => rfl
  | x :: xs => by
    cases h : p x with
    | «true» => simp [h, drop_takeWhile_length p xs]
    | «false» => simp [h]

private theorem findSome_keyword_of_nodup {rest : List Argument} {k : Name} {v : Value}
    (hkwOnly : (rest.filterMap kwName?).length = rest.length)
    (hnodup : (rest.filterMap kwName?).Nodup)
    (hmem : Argument.keyword k v ∈ rest) :
    rest.findSome? (fun | .keyword n w => if n == k then some w else none | _ => none) = some v := by
  induction rest with
  | nil => cases hmem
  | cons a tl ih =>
    cases a with
    | pos _ =>
      rw [List.filterMap_cons_none rfl] at hkwOnly
      simp only [List.length_cons] at hkwOnly
      have hle : (tl.filterMap kwName?).length ≤ tl.length := List.length_filterMap_le _ _
      omega
    | keyword n w =>
      simp only [List.filterMap_cons, kwName?, List.length_cons, Nat.succ.injEq, List.nodup_cons] at hkwOnly hnodup
      simp only [List.mem_cons] at hmem
      rcases hmem with heq | htl
      · cases heq
        simp
      · have hne : n ≠ k := by
          intro hnk
          subst hnk
          apply hnodup.1
          exact List.mem_filterMap.mpr ⟨.keyword n v, htl, rfl⟩
        have hbeq : (n == k) = Bool.false := beq_eq_false_iff_ne.2 hne
        simp only [List.findSome?_cons, hbeq, Bool.false_eq_true, ↓reduceIte]
        exact ih hkwOnly hnodup.2 htl

private theorem findSome_keyword_append_pos {pref rest : List Argument} {k : Name}
    (hpos : ∀ a ∈ pref, ∃ w, a = .pos w) :
    (pref ++ rest).findSome? (fun | .keyword n w => if n == k then some w else none | _ => none) =
      rest.findSome? (fun | .keyword n w => if n == k then some w else none | _ => none) := by
  induction pref with
  | nil => rfl
  | cons a tl ih =>
    obtain ⟨w, rfl⟩ := hpos a (by simp)
    simp only [List.cons_append, List.findSome?_cons]
    exact ih (fun b hb => hpos b (by simp [hb]))

private theorem exists_false_of_all_false {α : Type} {p : α → Bool} :
    ∀ {l : List α}, l.all p = Bool.false → ∃ a ∈ l, p a = Bool.false
  | [], h => by simp at h
  | x :: xs, h => by
    cases hx : p x with
    | «false» => exact ⟨x, by simp, hx⟩
    | «true» =>
      simp only [List.all_cons, hx, Bool.true_and] at h
      obtain ⟨a, ha, hfa⟩ := exists_false_of_all_false h
      exact ⟨a, by simp [ha], hfa⟩

private theorem pos_not_mem_of_kw_len_eq :
    ∀ {l : List Argument},
      (l.filterMap kwName?).length = l.length →
      ∀ w, Argument.pos w ∉ l
  | [], _, _, hm => nomatch hm
  | .pos v :: tl, hlen, _, _ => by
    rw [List.filterMap_cons_none rfl] at hlen
    simp only [List.length_cons] at hlen
    have := List.length_filterMap_le kwName? tl
    omega
  | .keyword k v :: tl, hlen, w, hm => by
    simp only [List.filterMap_cons, kwName?, List.length_cons, Nat.succ.injEq] at hlen
    simp only [List.mem_cons, reduceCtorEq, false_or] at hm
    exact pos_not_mem_of_kw_len_eq hlen w hm

private theorem mem_takeWhile_true {α : Type} {p : α → Bool} :
    ∀ {l : List α} {x : α}, x ∈ l.takeWhile p → p x = Bool.true
  | [], _, hm => nomatch hm
  | y :: ys, x, hm => by
    cases hy : p y with
    | «false» => simp [hy] at hm
    | «true» =>
      simp only [List.takeWhile_cons, hy, ↓reduceIte, List.mem_cons] at hm
      rcases hm with rfl | htl
      · exact hy
      · exact mem_takeWhile_true htl

private theorem tileSignature_binds_kw {sig : TileSignature} {args : List Argument}
    (h : sig.binds args = Bool.true) :
    ((args.dropWhile isPosArg).filterMap kwName?).length = (args.dropWhile isPosArg).length ∧
    ((args.dropWhile isPosArg).filterMap kwName?).Nodup := by
  unfold TileSignature.binds at h
  dsimp only at h
  simp only [drop_takeWhile_length, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨h1, h2⟩, -⟩, -⟩, -⟩ := h
  exact ⟨h1, h2⟩

private theorem tileOpAt_remote_pe_mem {args : List Argument} {call : TileOpCall}
    (hrem : isRemotePeerCopyArgs args = Bool.true)
    (htop : (Statement.invoke `T.copy args).tileOpAt .tileScale = .ok call) :
    call.contract = `T.copy ∧
      ∃ k v, (k, some v) ∈ call.operands ∧ (k = `src_pe ∨ k = `dst_pe) ∧
        LocalNormalCopy.isLiteralNegOne v = Bool.false := by
  unfold Statement.tileOpAt at htop
  have hmode : (Mode.tileScale == Mode.tileLang) = Bool.false := rfl
  have hsig : tileSignatureAt .tileScale `T.copy =
      some ⟨[`src, `dst, `coalesced_width, `disable_tma, `eviction_policy,
        `prefer_instruction, `src_pe, `dst_pe, `annotations, `loop_layout], 2, 8⟩ := rfl
  simp only [hmode, Bool.false_eq_true, ↓reduceIte, hsig, bind, Except.bind, pure, Except.pure] at htop
  cases hbinds : (⟨[`src, `dst, `coalesced_width, `disable_tma, `eviction_policy,
      `prefer_instruction, `src_pe, `dst_pe, `annotations, `loop_layout], 2, 8⟩ : TileSignature).binds args with
  | «false» => simp [hbinds] at htop
  | «true» =>
    simp only [hbinds, ↓reduceIte, beq_self_eq_true] at htop
    split at htop
    · rename_i hchk
      simp only [Except.ok.injEq] at htop
      set posList := args.filterMap fun | .pos v => some v | _ => none
      have hposLe : posList.length ≤ 2 := by
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
        exact hchk.1
      obtain ⟨hlen, hnodup⟩ := tileSignature_binds_kw hbinds
      have hnotLoc : LocalNormalCopy.isLocalNormalCopyArgs args = Bool.false := by
        simp only [isRemotePeerCopyArgs, Bool.and_eq_true, Bool.not_eq_true'] at hrem
        exact hrem.2
      rw [isLocalNormalCopyArgs_eq] at hnotLoc
      simp only [hlen, beq_self_eq_true, hnodup, decide_true, Bool.true_and] at hnotLoc
      obtain ⟨a, haMem, haFalse⟩ := exists_false_of_all_false hnotLoc
      cases a with
      | pos w => exact False.elim (pos_not_mem_of_kw_len_eq hlen w haMem)
      | keyword k v =>
        dsimp only [isLocalNormalPeArg] at haFalse
        have hk : k = `src_pe ∨ k = `dst_pe := by
          by_cases hpe : (k == `src_pe || k == `dst_pe) = Bool.true
          · simp only [Bool.or_eq_true, beq_iff_eq] at hpe; exact hpe
          · simp [hpe] at haFalse
        have hlit : LocalNormalCopy.isLiteralNegOne v = Bool.false := by
          have hpe : (k == `src_pe || k == `dst_pe) = Bool.true := by
            rcases hk with rfl | rfl <;> simp
          simpa [hpe] using haFalse
        have hsplit : args = args.takeWhile isPosArg ++ args.dropWhile isPosArg :=
          List.takeWhile_append_dropWhile.symm
        have hprefPos : ∀ b ∈ args.takeWhile isPosArg, ∃ w, b = .pos w := by
          intro b hb
          have hpred := mem_takeWhile_true hb
          cases b with
          | pos w => exact ⟨w, rfl⟩
          | keyword _ _ => simp [isPosArg] at hpred
        have hfind : args.findSome? (fun | .keyword n w => if n == k then some w else none | _ => none) =
            some v := by
          rw [hsplit, findSome_keyword_append_pos hprefPos]
          exact findSome_keyword_of_nodup hlen hnodup haMem
        have hfindGen : ∀ (f : Argument → Option Value),
            (∀ w, f (.pos w) = none) →
            (∀ n w, f (.keyword n w) = if n == k then some w else none) →
            args.findSome? f = some v := by
          intro f hf1 hf2
          convert hfind using 2
          funext x; cases x with
          | pos w => exact hf1 w
          | keyword n w => exact hf2 n w
        refine ⟨by rw [← htop], k, v, ?_, hk, hlit⟩
        rw [← htop]
        rcases hk with rfl | rfl
        · have hp6 : posList[6]? = none := List.getElem?_eq_none (by omega)
          have hfs : args.findSome? (fun | .keyword k w => if k == `src_pe then some w else none | _ => none) =
              some v := hfindGen _ (fun _ => rfl) (fun _ _ => rfl)
          change (`src_pe, some v) ∈
            ([(`src, 0), (`dst, 1), (`coalesced_width, 2), (`disable_tma, 3),
              (`eviction_policy, 4), (`prefer_instruction, 5), (`src_pe, 6), (`dst_pe, 7)].map
              fun x : Name × Nat => (x.1, posList[x.2]? <|>
                args.findSome? fun | .keyword k w => if k == x.1 then some w else none | _ => none))
          apply List.mem_map.mpr
          refine ⟨(`src_pe, 6), by simp, ?_⟩
          simp only [hp6, hfs]
          rfl
        · have hp7 : posList[7]? = none := List.getElem?_eq_none (by omega)
          have hfs : args.findSome? (fun | .keyword k w => if k == `dst_pe then some w else none | _ => none) =
              some v := hfindGen _ (fun _ => rfl) (fun _ _ => rfl)
          change (`dst_pe, some v) ∈
            ([(`src, 0), (`dst, 1), (`coalesced_width, 2), (`disable_tma, 3),
              (`eviction_policy, 4), (`prefer_instruction, 5), (`src_pe, 6), (`dst_pe, 7)].map
              fun x : Name × Nat => (x.1, posList[x.2]? <|>
                args.findSome? fun | .keyword k w => if k == x.1 then some w else none | _ => none))
          apply List.mem_map.mpr
          refine ⟨(`dst_pe, 7), by simp, ?_⟩
          simp only [hp7, hfs]
          rfl
    · simp at htop

/-- **Semantic disjointness (Peer -> Local):** no `T.copy` claimed by `PeerCopyCut` is ever
admitted by `LocalNormalCopy`'s per-thread or CTA TileScale libraries. -/
theorem isRemotePeerCopyStmt_localNormalCopy_not_ok {ctx : Context} {f : Expr.Frame} {a : Agent}
    {args : List Argument} {plan : Ops.FillPlan}
    (h : isRemotePeerCopyStmt (.invoke `T.copy args) = Bool.true)
    (hm : ctx.mode = .tileScale) :
    (∀ k, contractFor ctx f (.invoke `T.copy args) a
      (LocalNormalCopy.threadLibraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding plan) ≠ .ok k) ∧
    (∀ k, contractFor ctx f (.invoke `T.copy args) a
      (LocalNormalCopy.libraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding) ≠ .ok k) := by
  have hrem : isRemotePeerCopyArgs args = Bool.true := h
  constructor
  · intro k hok
    unfold contractFor at hok
    rw [hm] at hok
    obtain ⟨call, htop, hok⟩ := Expr.bind_ok hok
    obtain ⟨hcon, kv, v, hmem, hk, hlit⟩ := tileOpAt_remote_pe_mem hrem htop
    rw [hcon] at hok
    simp only [LocalNormalCopy.threadLibraryWithLocalNormalCopy] at hok
    rw [LocalNormalCopy.threadLocalNormalCopyBuilder_remote_pe_refused plan .tileScale
      ctx.rounding a f.names hmem hk hlit] at hok
    cases hok
  · intro k hok
    unfold contractFor at hok
    rw [hm] at hok
    obtain ⟨call, htop, hok⟩ := Expr.bind_ok hok
    obtain ⟨hcon, kv, v, hmem, hk, hlit⟩ := tileOpAt_remote_pe_mem hrem htop
    rw [hcon] at hok
    simp only [LocalNormalCopy.libraryWithLocalNormalCopy] at hok
    rw [LocalNormalCopy.localNormalCopyBuilder_remote_pe_refused .tileScale
      ctx.rounding a f.names hmem hk hlit] at hok
    cases hok

end VeriTile.TileLang.Scale.MixedCopyDispatch

/-! ## `Cursor` Mixed-Copy Site Classifier, Cut Resolver, and Program -/

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell RoundingModel)

/-- Per-statement site classifier for mixed remote + local `T.copy` bodies: agrees with frozen
`Cursor.site` on every non-`T.copy` statement; marks `PeerCopyCut`-claimed `T.copy` as a cut site
(`true`) and keeps `LocalNormalCopy`-claimed `T.copy` inside the local segment (`false`). -/
def siteWithMixedCopy (signals : List Name) (s : Statement) : Bool :=
  LocalNormalCopy.siteWithLocalNormalCopy signals s

theorem siteWithMixedCopy_remotePeerCopy (signals : List Name) {s : Statement}
    (h : MixedCopyDispatch.isRemotePeerCopyStmt s = Bool.true) :
    siteWithMixedCopy signals s = Bool.true := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.copy
    · subst hfn
      simpa [siteWithMixedCopy, LocalNormalCopy.siteWithLocalNormalCopy,
        MixedCopyDispatch.isRemotePeerCopyStmt, MixedCopyDispatch.isRemotePeerCopyArgs,
        MixedCopyDispatch.isPeerCopyArgs_eq_hasPeKeyword] using h
    · simp [MixedCopyDispatch.isRemotePeerCopyStmt, hfn] at h
  | _ => simp [MixedCopyDispatch.isRemotePeerCopyStmt] at h

theorem siteWithMixedCopy_localNormalCopy (signals : List Name) {s : Statement}
    (h : MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.true) :
    siteWithMixedCopy signals s = Bool.false := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.copy
    · subst hfn
      have hnr : MixedCopyDispatch.isRemotePeerCopyArgs args = Bool.false := by
        simpa [MixedCopyDispatch.isLocalNormalCopyStmt,
          MixedCopyDispatch.isLocalNormalCopyDispatchArgs] using h
      simpa [siteWithMixedCopy, LocalNormalCopy.siteWithLocalNormalCopy,
        MixedCopyDispatch.isRemotePeerCopyArgs,
        MixedCopyDispatch.isPeerCopyArgs_eq_hasPeKeyword] using hnr
    · simp [MixedCopyDispatch.isLocalNormalCopyStmt, hfn] at h
  | _ => simp [MixedCopyDispatch.isLocalNormalCopyStmt] at h

theorem siteWithMixedCopy_atomicAdd (signals : List Name) (args : List Argument) :
    siteWithMixedCopy signals (.invoke `T.atomic_add args) = Bool.true := by
  simp [siteWithMixedCopy, LocalNormalCopy.siteWithLocalNormalCopy, site]

theorem siteWithMixedCopy_nonCopy (signals : List Name) {s : Statement}
    (h : ∀ args, s ≠ .invoke `T.copy args) :
    siteWithMixedCopy signals s = site signals s := by
  cases s with
  | invoke fn args =>
    have hne : (fn == `T.copy) = Bool.false := beq_eq_false_iff_ne.2 (fun hfn => h args (by rw [hfn]))
    simp [siteWithMixedCopy, LocalNormalCopy.siteWithLocalNormalCopy, hne]
  | _ => rfl

theorem siteWithMixedCopy_eq_cursor_site_normalize (signals : List Name) (s : Statement) :
    site signals (LocalNormalCopy.normalizeLocalNormalCopyStmt s) = siteWithMixedCopy signals s :=
  LocalNormalCopy.cursor_site_normalizeLocalNormalCopyStmt signals s

/-- Per-statement cut resolver for mixed remote + local `T.copy` bodies:
- `PeerCopyCut`-claimed `T.copy` (`isRemotePeerCopyArgs args = true`) dispatches directly to
  `Cursor.resolvePeerCopy`;
- `LocalNormalCopy`-claimed `T.copy` never reaches here under `siteWithMixedCopy` and fails closed
  with `MixedCopyDispatch.localCopyNotACutRefusal` if called directly;
- `T.atomic_add` (statement or assignment form) preserves `PeerCopyCut.atomicAddRefusal`;
- every other statement delegates unchanged to frozen `Cursor.resolveCut`. -/
noncomputable def resolveCutWithMixedCopy (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.copy args =>
    if MixedCopyDispatch.isRemotePeerCopyArgs args then q.resolvePeerCopy s a args
    else .error MixedCopyDispatch.localCopyNotACutRefusal
  | .invoke `T.atomic_add _ | .assign _ (.call `T.atomic_add _) => resolveAtomicAddRefusal
  | _ => q.resolveCut s a layout

theorem resolveCutWithMixedCopy_remotePeer (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {args : List Argument}
    (h : MixedCopyDispatch.isRemotePeerCopyArgs args = Bool.true) :
    q.resolveCutWithMixedCopy (.invoke `T.copy args) a layout =
      q.resolvePeerCopy (.invoke `T.copy args) a args := by
  simp [resolveCutWithMixedCopy, h]

theorem resolveCutWithMixedCopy_localNormal_refused (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {args : List Argument}
    (h : MixedCopyDispatch.isLocalNormalCopyStmt (.invoke `T.copy args) = Bool.true) :
    q.resolveCutWithMixedCopy (.invoke `T.copy args) a layout =
      .error MixedCopyDispatch.localCopyNotACutRefusal := by
  have hr : MixedCopyDispatch.isRemotePeerCopyArgs args = Bool.false :=
    MixedCopyDispatch.mixedCopy_local_implies_not_remote h
  simp [resolveCutWithMixedCopy, hr]

theorem resolveCutWithMixedCopy_atomic_add_refused (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithMixedCopy (.invoke `T.atomic_add args) a layout =
      .error PeerCopyCut.atomicAddRefusal :=
  rfl

theorem resolveCutWithMixedCopy_atomic_add_assign_refused (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lhs : Place) (args : List Argument) :
    q.resolveCutWithMixedCopy (.assign lhs (.call `T.atomic_add args)) a layout =
      .error PeerCopyCut.atomicAddRefusal :=
  rfl

theorem resolveCutWithMixedCopy_other (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : MixedCopyDispatch.isCopyOrAtomicAdd s = Bool.false) :
    q.resolveCutWithMixedCopy s a layout = q.resolveCut s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hcopy : fn = `T.copy
    · subst hcopy; simp [MixedCopyDispatch.isCopyOrAtomicAdd] at h
    · by_cases hatom : fn = `T.atomic_add
      · subst hatom
        simp [MixedCopyDispatch.isCopyOrAtomicAdd, PeerCopyCut.isAtomicAdd] at h
      · simp [resolveCutWithMixedCopy, hcopy, hatom]
  | assign lhs rhs =>
    cases rhs with
    | call fn args =>
      by_cases hatom : fn = `T.atomic_add
      · subst hatom
        simp [MixedCopyDispatch.isCopyOrAtomicAdd, PeerCopyCut.isAtomicAdd] at h
      · simp [resolveCutWithMixedCopy, hatom]
    | _ => rfl
  | _ => rfl

/-- **W1 No-SyncEdge, `resolveCutWithMixedCopy`.** Every emission produced by
`resolveCutWithMixedCopy` on a `T.copy` statement is a singleton `.plain` access issued by `a`,
satisfying `CASGroup`, and can never be the source or target of any `SyncEdge`. -/
theorem resolveCutWithMixedCopy_no_syncEdge {q : Cursor} {a a' : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {args : List Argument}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (h : q.resolveCutWithMixedCopy (.invoke `T.copy args) a layout =
      .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ CASGroup ⟨a', e, d⟩ ms ∧ a' = a ∧
      (∃ ak p, e = .access ak p .plain) ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  cases hr : MixedCopyDispatch.isRemotePeerCopyArgs args with
  | «true» =>
    simp only [resolveCutWithMixedCopy, hr, ↓reduceIte] at h
    exact resolvePeerCopy_no_syncEdge h
  | «false» =>
    simp [resolveCutWithMixedCopy, hr] at h

/-- CTA-level local library for mixed-copy dispatch (delegates local `T.copy` to `LocalNormalCopy`). -/
noncomputable abbrev localLibraryWithMixedCopy (mode : Mode) (support : Ops.GemmSupport)
    (R : RoundingModel) : Ops.Library :=
  LocalNormalCopy.libraryWithLocalNormalCopy mode support R

/-- Per-thread local library for mixed-copy dispatch (delegates local `T.copy` to
`LocalNormalCopy.threadLibraryWithLocalNormalCopy`). -/
noncomputable abbrev threadLibraryWithMixedCopy (mode : Mode) (support : Ops.GemmSupport)
    (R : RoundingModel) (plan : Ops.FillPlan) : Ops.Library :=
  LocalNormalCopy.threadLibraryWithLocalNormalCopy mode support R plan

/-- Direct site-aware local prefix statements using `siteWithMixedCopy` (no preprocessing needed). -/
def codeWithMixedCopy (p : Cursor) : List Statement :=
  p.todo.takeWhile fun s => !siteWithMixedCopy p.signals s

/-- Direct site-aware remainder statements starting at the next `siteWithMixedCopy` cut. -/
def restWithMixedCopy (p : Cursor) : List Statement :=
  p.todo.dropWhile fun s => !siteWithMixedCopy p.signals s

/-- Direct site-aware local prefix check using `siteWithMixedCopy`. -/
def localPrefixWithMixedCopy (p : Cursor) : Except String (List Statement) :=
  if Macro.anyNestedList (siteWithMixedCopy p.signals) (codeWithMixedCopy p) then
    .error "nested communication site inside local control flow"
  else .ok (codeWithMixedCopy p)

/-- Direct site-aware local effect using `siteWithMixedCopy` and `lib`. -/
noncomputable def effectWithMixedCopy (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := localLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding) : Fx :=
  match localPrefixWithMixedCopy p with
  | .error reason => Fx.fail reason
  | .ok code => Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx code lib)

theorem effectWithMixedCopy_sound_lib {ctx : Worker} {lib : Ops.Library} (p : Cursor)
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) :
    (effectWithMixedCopy ctx p lib).Sound ctx := by
  unfold effectWithMixedCopy
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound_lib ctx hk ha _)

/-- Direct site-aware cut resolution at the head of `restWithMixedCopy p`, dispatching via
`resolveCutWithMixedCopy`. -/
noncomputable def cutAfterWithMixedCopy (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, restWithMixedCopy p with
  | none, [] => .ok .finish
  | none, s :: ss => (start f ss p.signals).resolveCutWithMixedCopy s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return emitActions ctx.agent ops

theorem cutAfterWithMixedCopy_memory (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) (σ : DistState) :
    cutAfterWithMixedCopy ctx p layout { f with memory := σ } =
      cutAfterWithMixedCopy ctx p layout f := rfl

/-- Direct site-aware checked effect combining `effectWithMixedCopy` and `cutAfterWithMixedCopy`. -/
noncomputable def checkedEffectWithMixedCopy (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := localLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (effectWithMixedCopy ctx p lib)
    (Fx.cond (cutAfterWithMixedCopy ctx p layout) (fun _ => ∅) (fun _ => Fx.ok))

theorem checkedEffectWithMixedCopy_sound_lib {ctx : Worker} {lib : Ops.Library} (p : Cursor)
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (checkedEffectWithMixedCopy ctx p layout lib).Sound ctx :=
  Fx.seq_sound (effectWithMixedCopy_sound_lib p hk ha)
    (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩) (fun _ _ => Fx.ok_sound _))

/-- Direct mixed-copy `Cursor` agent program: runs plain and literal-`-1` `T.copy` calls inside
the local segment via `lib` (`LocalNormalCopy`), and cuts at remote `T.copy` calls via
`resolveCutWithMixedCopy` (`PeerCopyCut`). -/
noncomputable def programWithMixedCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := localLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (checkedEffectWithMixedCopy ctx p layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (effectWithMixedCopy ctx p lib).run (p.frame σ) >>=
      cutAfterWithMixedCopy ctx p layout).toOption.getD .finish

/-- **FootprintSound, `Cursor.programWithMixedCopy`** for any sound library `lib`. -/
theorem programWithMixedCopy_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMixedCopy ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithMixedCopy]
  | ok p => exact (checkedEffectWithMixedCopy_sound_lib p hk ha layout).segment _ (hs p rfl)

/-- **FootprintSound, `Cursor.programWithMixedCopy`** at the default CTA mixed-copy library. -/
theorem programWithMixedCopy_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMixedCopy ctx layout).segment pc).FootprintSound :=
  programWithMixedCopy_sound_lib
    (LocalNormalCopy.contractsSoundAt_libraryWithLocalNormalCopy ctx) ha layout pc hs

/-- **FootprintSound, `Cursor.programWithMixedCopy`** at the per-thread mixed-copy library. -/
theorem programWithMixedCopy_thread_sound {ctx : Worker} (plan : Ops.FillPlan)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMixedCopy ctx layout
        (threadLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding plan)).segment
      pc).FootprintSound :=
  programWithMixedCopy_sound_lib
    (LocalNormalCopy.contractsSoundAt_threadLibraryWithLocalNormalCopy ctx plan) ha layout pc hs

theorem programWithMixedCopy_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithMixedCopy ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ (effectWithMixedCopy ctx p lib).run (p.frame σ) = .ok f ∧ f.memory = τ ∧
      cutAfterWithMixedCopy ctx p layout f =
        .ok ((programWithMixedCopy ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((checkedEffectWithMixedCopy ctx p layout lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hc : (checkedEffectWithMixedCopy ctx p layout lib).run (p.frame σ) with
    | error _ => rw [hc] at h; cases h
    | ok f =>
      rw [hc] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨x, hx, h1⟩ := Expr.bind_ok hc
      obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
      have hxf : x = f := Except.ok.inj h2
      subst hxf
      refine ⟨p, x, rfl, hx, hm, ?_⟩
      show cutAfterWithMixedCopy ctx p layout x = Except.ok
        (((effectWithMixedCopy ctx p lib).run (p.frame σ) >>=
          cutAfterWithMixedCopy ctx p layout).toOption.getD .finish)
      rw [hx]
      show cutAfterWithMixedCopy ctx p layout x =
        Except.ok ((cutAfterWithMixedCopy ctx p layout x).toOption.getD .finish)
      rw [he]; rfl

/-- **Frame and Determinism, `Cursor.programWithMixedCopy`.** A step of `programWithMixedCopy`
modifies no cell outside its write footprint, and agreement on its read footprint and agent-local
state yields the exact same next cut and matching written cells. -/
theorem programWithMixedCopy_frame {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithMixedCopy ctx layout lib).segment (.ok p)).run σ = some τ)
    (hag : DistState.AgreesOn (((programWithMixedCopy ctx layout lib).segment (.ok p)).reads σ) σ σ')
    (hl : DistState.SameLocal ctx.agent σ σ') :
    (∀ addr, addr ∉ ((programWithMixedCopy ctx layout lib).segment (.ok p)).writes σ →
      τ.cell addr = σ.cell addr) ∧
    (∃ τ', ((programWithMixedCopy ctx layout lib).segment (.ok p)).run σ' = some τ' ∧
      DistState.AgreesOn (((programWithMixedCopy ctx layout lib).segment (.ok p)).writes σ) τ τ' ∧
      DistState.SameLocal ctx.agent τ τ') ∧
    (programWithMixedCopy ctx layout lib).next (.ok p) σ' =
      (programWithMixedCopy ctx layout lib).next (.ok p) σ := by
  have hsound := programWithMixedCopy_sound_lib hk ha layout (.ok p) (fun _ h => by cases h; exact hs)
  have heff := checkedEffectWithMixedCopy_sound_lib p hk ha layout
  obtain ⟨p', f, hp', hf, hmem, hcut⟩ := programWithMixedCopy_run hrun
  cases hp'
  have hchk : (checkedEffectWithMixedCopy ctx p layout lib).run (p.frame σ) = .ok f := by
    show (effectWithMixedCopy ctx p lib).run (p.frame σ) >>= _ = _
    rw [hf]
    show (cutAfterWithMixedCopy ctx p layout f >>= fun _ => .ok f) = _
    rw [hcut]; rfl
  obtain ⟨-, -, hdet⟩ := heff.determine (p.frame σ) σ' hag hl
  obtain ⟨υ, hυ, hagree, hloc⟩ := hdet f hchk
  have hrun' : ((programWithMixedCopy ctx layout lib).segment (.ok p)).run σ' = some υ := by
    change ((checkedEffectWithMixedCopy ctx p layout lib).run (p.frame σ')).toOption.map (·.memory) =
      some υ
    have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
    rw [hfr] at hυ
    rw [hυ]; rfl
  refine ⟨fun addr haddr => hsound.frame σ τ hrun addr haddr,
    ⟨υ, hrun', by rw [← hmem]; exact hagree, by rw [← hmem]; exact hloc⟩, ?_⟩
  have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
  rw [hfr] at hυ
  obtain ⟨x', hx', h1'⟩ := Expr.bind_ok hυ
  obtain ⟨e', he', h2'⟩ := Expr.bind_ok h1'
  have hx'eq : x' = { f with memory := υ } := Except.ok.inj h2'
  subst hx'eq
  show (((effectWithMixedCopy ctx p lib).run (p.frame σ') >>=
      cutAfterWithMixedCopy ctx p layout).toOption.getD .finish) =
    (((effectWithMixedCopy ctx p lib).run (p.frame σ) >>=
      cutAfterWithMixedCopy ctx p layout).toOption.getD .finish)
  rw [hx', hf]
  rfl

end VeriTile.TileLang.Scale.Cursor

/-! ## Frozen-Agreement Helpers and `Nested` / `Unroll` / Launch Instantiations -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec

section NoCopyHelpers

private abbrev noCA (l : List Statement) : Prop :=
  Macro.anyNestedList MixedCopyDispatch.isCopyOrAtomicAdd l = Bool.false

private theorem noCA_nil : noCA [] := rfl

private theorem noCA_cons {s : Statement} {ss : List Statement} :
    noCA (s :: ss) ↔
      Macro.anyNested MixedCopyDispatch.isCopyOrAtomicAdd s = Bool.false ∧ noCA ss := by
  simp [noCA, Macro.anyNestedList]

private theorem noCA_append {a b : List Statement} :
    noCA (a ++ b) ↔ noCA a ∧ noCA b := by
  induction a with
  | nil => exact ⟨fun h => ⟨noCA_nil, h⟩, fun h => h.2⟩
  | cons s ss ih => simp [noCA_cons, ih, and_assoc]

private theorem noCA_self {s : Statement}
    (h : Macro.anyNested MixedCopyDispatch.isCopyOrAtomicAdd s = Bool.false) :
    MixedCopyDispatch.isCopyOrAtomicAdd s = Bool.false := by
  cases s <;> simp_all [Macro.anyNested]

private theorem noCA_nonCopy {s : Statement}
    (h : MixedCopyDispatch.isCopyOrAtomicAdd s = Bool.false) :
    ∀ args, s ≠ .invoke `T.copy args := by
  intro args heq
  subst heq
  simp [MixedCopyDispatch.isCopyOrAtomicAdd] at h

private theorem noCA_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested MixedCopyDispatch.isCopyOrAtomicAdd (.branch c yes no) = Bool.false) :
    noCA yes ∧ noCA no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

private theorem noCA_takeWhile (q : Statement → Bool) :
    ∀ {l : List Statement}, noCA l → noCA (l.takeWhile q)
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noCA_cons.mp h
    by_cases hq : q s = Bool.true
    · rw [List.takeWhile_cons_of_pos hq]
      exact noCA_cons.mpr ⟨hs, noCA_takeWhile q hss⟩
    · rw [List.takeWhile_cons_of_neg hq]
      rfl

private theorem noCA_dropWhile (q : Statement → Bool) :
    ∀ {l : List Statement}, noCA l → noCA (l.dropWhile q)
  | [], _ => rfl
  | s :: ss, h => by
    by_cases hq : q s = Bool.true
    · rw [List.dropWhile_cons_of_pos hq]
      exact noCA_dropWhile q (noCA_cons.mp h).2
    · rw [List.dropWhile_cons_of_neg hq]
      exact h

mutual
private theorem anyNested_siteWithMixedCopy_eq (signals : List Name) :
    ∀ s : Statement, Macro.anyNested MixedCopyDispatch.isCopyOrAtomicAdd s = Bool.false →
      Macro.anyNested (Cursor.siteWithMixedCopy signals) s =
        Macro.anyNested (Cursor.site signals) s
  | .invoke fn args, h => by
    have hnc := noCA_nonCopy (noCA_self h)
    simp [Macro.anyNested, Cursor.siteWithMixedCopy_nonCopy signals hnc]
  | .branch c yes no, h => by
    obtain ⟨hy, hn⟩ := noCA_branch h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq signals yes hy,
      anyNestedList_siteWithMixedCopy_eq signals no hn]
    rfl
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq signals body h.2]
    rfl
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq signals body h.2]
    rfl
  | .role n body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq signals body h.2]
    rfl
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq signals body h.2]
    rfl
  | .assign _ _, _ | .annotate _ _ _, _ | .update _ _ _, _ | .ret _, _
  | .assertStatic _ _, _ | .breakLoop, _ | .continueLoop, _ => rfl

private theorem anyNestedList_siteWithMixedCopy_eq (signals : List Name) :
    ∀ ss : List Statement, noCA ss →
      Macro.anyNestedList (Cursor.siteWithMixedCopy signals) ss =
        Macro.anyNestedList (Cursor.site signals) ss
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noCA_cons.mp h
    simp only [Macro.anyNestedList, anyNested_siteWithMixedCopy_eq signals s hs,
      anyNestedList_siteWithMixedCopy_eq signals ss hss]
end

mutual
private theorem normalizeStmt_of_noCA :
    ∀ s : Statement, Macro.anyNested MixedCopyDispatch.isCopyOrAtomicAdd s = Bool.false →
      LocalNormalCopy.normalizeLocalNormalCopyStmt s = s
  | .invoke fn args, h => by
    have hne : (fn == `T.copy) = Bool.false :=
      beq_eq_false_iff_ne.2 (fun hfn => noCA_nonCopy (noCA_self h) args (by rw [hfn]))
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, hne]
  | .branch c yes no, h => by
    obtain ⟨hy, hn⟩ := noCA_branch h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt,
      normalizeBody_of_noCA yes hy, normalizeBody_of_noCA no hn]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_of_noCA body h.2]
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_of_noCA body h.2]
  | .role n body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_of_noCA body h.2]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_of_noCA body h.2]
  | .assign _ _, _ | .annotate _ _ _, _ | .update _ _ _, _ | .ret _, _
  | .assertStatic _ _, _ | .breakLoop, _ | .continueLoop, _ => rfl

private theorem normalizeBody_of_noCA :
    ∀ ss : List Statement, noCA ss →
      LocalNormalCopy.normalizeLocalNormalCopyBody ss = ss
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noCA_cons.mp h
    simp [LocalNormalCopy.normalizeLocalNormalCopyBody,
      normalizeStmt_of_noCA s hs, normalizeBody_of_noCA ss hss]
end

private theorem takeWhile_siteWithMixedCopy_eq (signals : List Name) :
    ∀ {l : List Statement}, noCA l →
      l.takeWhile (fun s => !Cursor.siteWithMixedCopy signals s) =
        l.takeWhile (fun s => !Cursor.site signals s)
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noCA_cons.mp h
    have hse : Cursor.siteWithMixedCopy signals s = Cursor.site signals s :=
      Cursor.siteWithMixedCopy_nonCopy signals (noCA_nonCopy (noCA_self hs))
    simp only [List.takeWhile_cons, hse]
    split
    · exact congrArg (s :: ·) (takeWhile_siteWithMixedCopy_eq signals hss)
    · rfl

private theorem dropWhile_siteWithMixedCopy_eq (signals : List Name) :
    ∀ {l : List Statement}, noCA l →
      l.dropWhile (fun s => !Cursor.siteWithMixedCopy signals s) =
        l.dropWhile (fun s => !Cursor.site signals s)
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noCA_cons.mp h
    have hse : Cursor.siteWithMixedCopy signals s = Cursor.site signals s :=
      Cursor.siteWithMixedCopy_nonCopy signals (noCA_nonCopy (noCA_self hs))
    simp only [List.dropWhile_cons, hse]
    split
    · exact dropWhile_siteWithMixedCopy_eq signals hss
    · rfl

end NoCopyHelpers

namespace Cursor

/-- On any cursor whose `todo` contains neither `T.copy` nor `T.atomic_add`,
`cutAfterWithMixedCopy` agrees identically with frozen `Cursor.cutAfter`. -/
theorem cutAfterWithMixedCopy_eq_cutAfter_of_noCopyOrAtomicAdd (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isCopyOrAtomicAdd p.todo = Bool.false)
    (f : Expr.Frame) :
    cutAfterWithMixedCopy ctx p layout f = p.cutAfter ctx layout f := by
  have hrest : restWithMixedCopy p = p.rest := dropWhile_siteWithMixedCopy_eq p.signals h
  unfold cutAfterWithMixedCopy cutAfter
  rw [hrest]
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      have hno : noCA p.rest := noCA_dropWhile _ h
      rw [hr] at hno
      exact resolveCutWithMixedCopy_other _ s ctx.agent layout (noCA_self (noCA_cons.mp hno).1)

/-- Exact agreement of `Cursor.programWithMixedCopy` with frozen `Cursor.program` on any cursor
whose `todo` contains neither `T.copy` nor `T.atomic_add` (for any library `lib`). -/
theorem programWithMixedCopy_eq_program_of_noCopyOrAtomicAdd (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isCopyOrAtomicAdd p.todo = Bool.false) :
    (programWithMixedCopy ctx layout lib).segment (.ok p) =
        (Cursor.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout lib).next (.ok p) σ =
        (Cursor.program ctx layout lib).next (.ok p) σ := by
  have hcode : codeWithMixedCopy p = p.code := takeWhile_siteWithMixedCopy_eq p.signals h
  have hcodeNo : noCA p.code := noCA_takeWhile _ h
  have hpref : localPrefixWithMixedCopy p = p.localPrefix := by
    unfold localPrefixWithMixedCopy localPrefix
    rw [hcode, anyNestedList_siteWithMixedCopy_eq p.signals p.code hcodeNo]
  have heff : effectWithMixedCopy ctx p lib = p.effect ctx lib := by
    unfold effectWithMixedCopy effect
    rw [hpref]
    cases p.localPrefix <;> rfl
  have hcut : cutAfterWithMixedCopy ctx p layout = p.cutAfter ctx layout :=
    funext fun f => cutAfterWithMixedCopy_eq_cutAfter_of_noCopyOrAtomicAdd ctx layout h f
  refine ⟨?_, fun σ => ?_⟩
  · show (checkedEffectWithMixedCopy ctx p layout lib).segment ctx (p.frame (.single default)) =
      (p.checkedEffect ctx layout lib).segment ctx (p.frame (.single default))
    simp only [checkedEffectWithMixedCopy, checkedEffect, heff, hcut]
  · show ((effectWithMixedCopy ctx p lib).run (p.frame σ) >>=
        cutAfterWithMixedCopy ctx p layout).toOption.getD .finish =
      ((p.effect ctx lib).run (p.frame σ) >>= p.cutAfter ctx layout).toOption.getD .finish
    rw [heff, hcut]

end Cursor

namespace Nested

/-- `Nested` mixed-copy agent program: normalizes well-formed literal-`-1` `T.copy` calls (stripping
only literal `-1` `src_pe`/`dst_pe`, leaving remote/symbolic `T.copy` calls untouched), then walks
nested branches and resolves cuts through `Cursor.resolveCutWithMixedCopy` while running local
segments with `lib` (`LocalNormalCopy`). -/
noncomputable def programWithMixedCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Cursor.localLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment pc :=
    (programWith Cursor.resolveCutWithMixedCopy ctx layout lib).segment
      (pc.map LocalNormalCopy.normalizeCursor)
  next pc σ :=
    (programWith Cursor.resolveCutWithMixedCopy ctx layout lib).next
      (pc.map LocalNormalCopy.normalizeCursor) σ

/-- **FootprintSound, `Nested.programWithMixedCopy`** for any sound library `lib`. -/
theorem programWithMixedCopy_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMixedCopy ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error e =>
    exact programWith_sound_lib Cursor.resolveCutWithMixedCopy hk ha layout (.error e)
      (fun _ h => by cases h)
  | ok p =>
    exact programWith_sound_lib Cursor.resolveCutWithMixedCopy hk ha layout
      (.ok (LocalNormalCopy.normalizeCursor p))
      (fun q hq => by cases hq; exact hs p rfl)

/-- **FootprintSound, `Nested.programWithMixedCopy`** at the default CTA mixed-copy library. -/
theorem programWithMixedCopy_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMixedCopy ctx layout).segment pc).FootprintSound :=
  programWithMixedCopy_sound_lib
    (LocalNormalCopy.contractsSoundAt_libraryWithLocalNormalCopy ctx) ha layout pc hs

/-- **FootprintSound, `Nested.programWithMixedCopy`** at the per-thread mixed-copy library. -/
theorem programWithMixedCopy_thread_sound {ctx : Worker} (plan : Ops.FillPlan)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMixedCopy ctx layout
        (Cursor.threadLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding plan)).segment
      pc).FootprintSound :=
  programWithMixedCopy_sound_lib
    (LocalNormalCopy.contractsSoundAt_threadLibraryWithLocalNormalCopy ctx plan) ha layout pc hs

/-- **Frame preservation, `Nested.programWithMixedCopy`.** -/
theorem programWithMixedCopy_frame {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {pc : Except String Cursor}
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) {σ σ' : DistState}
    (hrun : ((programWithMixedCopy ctx layout lib).segment pc).run σ = some σ')
    {addr : Addr} (haddr : addr ∉ ((programWithMixedCopy ctx layout lib).segment pc).writes σ) :
    σ'.cell addr = σ.cell addr :=
  (programWithMixedCopy_sound_lib hk ha layout pc hs).frame σ σ' hrun addr haddr

private theorem checkWithMixedCopy_eq_of_noCA (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {r : List Statement}
    (hr : noCA r) :
    checkWith Cursor.resolveCutWithMixedCopy ctx layout p r =
      checkWith Cursor.resolveCut ctx layout p r := by
  funext f
  simp only [checkWith]
  have hres : (resume p r).todo = r := rfl
  have hcut := Cursor.cutAfterWithMixedCopy_eq_cutAfter_of_noCopyOrAtomicAdd ctx layout
    (p := resume p r) (by rw [hres]; exact hr) f
  have hrest : Cursor.restWithMixedCopy (resume p r) = (resume p r).rest :=
    dropWhile_siteWithMixedCopy_eq (resume p r).signals (by rw [hres]; exact hr)
  have hcf : (resume p r).cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout f =
      Cursor.cutAfterWithMixedCopy ctx (resume p r) layout f := by
    unfold Cursor.cutAfterWith Cursor.cutAfterWithMixedCopy
    rw [hrest]
    cases (resume p r).terminal <;> cases (resume p r).rest <;> rfl
  rw [Cursor.cutAfterWith_resolveCut, hcf, hcut]

private theorem walkL_eq_of_noCA (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K₁ K₂, noCA l → noCA after → K₁ = K₂ →
      walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) l after K₁ lib =
        walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noCA_cons.mp hl
    have hK' : walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) ss after K₁ lib =
        walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) ss after K₂ lib :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K₁ K₂
        hss ha hK
    have hcons : noCA (s :: (ss ++ after)) := noCA_cons.mpr ⟨hs, noCA_append.mpr ⟨hss, ha⟩⟩
    have hchk : checkWith Cursor.resolveCutWithMixedCopy ctx layout p (s :: (ss ++ after)) =
        checkWith Cursor.resolveCut ctx layout p (s :: (ss ++ after)) :=
      checkWithMixedCopy_eq_of_noCA ctx layout p hcons
    show walkS ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) ss after K₁ lib) lib =
      walkS ctx p.signals (checkWith Cursor.resolveCut ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) ss after K₂ lib) lib
    cases s with
    | branch c yes no =>
      simp only [walkS]
      split
      · rw [hchk]
      · split
        · congr 1
          funext v
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noCA_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hno (noCA_append.mpr ⟨hss, ha⟩) hK'
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hyes (noCA_append.mpr ⟨hss, ha⟩) hK'
          | _ => rfl
        · rw [hK']
    | _ =>
      simp only [walkS, plain]
      split
      · rw [hchk]
      · split
        · rfl
        · rw [hK']

private theorem walkL_noCA_out (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K, noCA l → noCA after →
      (∀ f g r, K.run f = .ok (g, r) → noCA r) →
      ∀ f g r,
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) l after K lib).run f =
          .ok (g, r) → noCA r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noCA_cons.mp hl
    have hK' : ∀ f g r,
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) ss after K lib).run f =
          .ok (g, r) → noCA r :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K
        hss ha hK
    have hcons : noCA (s :: (ss ++ after)) := noCA_cons.mpr ⟨hs, noCA_append.mpr ⟨hss, ha⟩⟩
    change (walkS ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) s (ss ++ after)
      (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) ss after K lib) lib).run f =
      .ok (g, r) at hrun
    cases s with
    | branch c yes no =>
      simp only [walkS] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · obtain ⟨v, -, hrun⟩ := Expr.bind_ok hrun
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noCA_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hno (noCA_append.mpr ⟨hss, ha⟩) hK' f g r hrun
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hyes (noCA_append.mpr ⟨hss, ha⟩) hK' f g r hrun
          | _ => cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun
    | _ =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun

/-- Exact agreement of `Nested.programWithMixedCopy` with frozen `Nested.program` on any cursor
whose `todo` contains neither `T.copy` nor `T.atomic_add` (for any library `lib`). -/
theorem programWithMixedCopy_eq_program_of_noCopyOrAtomicAdd (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isCopyOrAtomicAdd p.todo = Bool.false) :
    (programWithMixedCopy ctx layout lib).segment (.ok p) =
        (Nested.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout lib).next (.ok p) σ =
        (Nested.program ctx layout lib).next (.ok p) σ := by
  have hnorm : LocalNormalCopy.normalizeCursor p = p := by
    unfold LocalNormalCopy.normalizeCursor
    rw [normalizeBody_of_noCA p.todo h]
  have hcutEq : ∀ q : Cursor, noCA q.todo → ∀ f,
      q.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout f =
        q.cutAfterWith Cursor.resolveCut ctx layout f := by
    intro q hq f
    have hrest : Cursor.restWithMixedCopy q = q.rest := dropWhile_siteWithMixedCopy_eq q.signals hq
    have hcf : q.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout f =
        Cursor.cutAfterWithMixedCopy ctx q layout f := by
      unfold Cursor.cutAfterWith Cursor.cutAfterWithMixedCopy
      rw [hrest]
      cases q.terminal <;> cases q.rest <;> rfl
    rw [Cursor.cutAfterWith_resolveCut, hcf,
      Cursor.cutAfterWithMixedCopy_eq_cutAfter_of_noCopyOrAtomicAdd ctx layout hq f]
  have hwalk : walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib =
      walkWith Cursor.resolveCut ctx layout p lib := by
    unfold walkWith
    split
    · congr 1
      apply walkL_eq_of_noCA ctx layout p lib p.todo [] _ _ h noCA_nil
      rw [checkWithMixedCopy_eq_of_noCA ctx layout p noCA_nil]
    · unfold flatWith
      have hcut : p.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout =
          p.cutAfterWith Cursor.resolveCut ctx layout := funext (hcutEq p h)
      simp only [Cursor.checkedEffectWith, hcut]
  have hresNoCA : ∀ f g r, (walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib).run f =
      .ok (g, r) → noCA r := by
    intro f g r hr
    unfold walkWith at hr
    split at hr
    · obtain ⟨g₁, -, hr⟩ := Expr.bind_ok hr
      exact walkL_noCA_out ctx layout p lib p.todo [] _ h noCA_nil
        (fun f g r hleaf => by
          obtain ⟨_, _, hpair⟩ := Walk.map_ok hleaf
          obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
          exact noCA_nil) g₁ g r hr
    · obtain ⟨g₀, -, hpair⟩ := Walk.map_ok hr
      obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
      exact noCA_dropWhile _ h
  rw [← programWith_resolveCut ctx layout lib]
  simp only [programWithMixedCopy, Except.map, hnorm]
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (walkWith Cursor.resolveCut ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hwalk]
  · show ((walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout fr.1).toOption.getD .finish =
      ((walkWith Cursor.resolveCut ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCut ctx layout fr.1).toOption.getD .finish
    cases hw : (walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib).run (p.frame σ) with
    | error _ => rw [← hwalk, hw]; rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hnr := hresNoCA (p.frame σ) g r hw
      rw [← hwalk, hw]
      show ((resume p r).cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout g).toOption.getD .finish =
        ((resume p r).cutAfterWith Cursor.resolveCut ctx layout g).toOption.getD .finish
      rw [hcutEq (resume p r) hnr g]

end Nested

namespace Unroll

/-- `Unroll` mixed-copy agent program: normalizes literal-`-1` `T.copy` calls and runs
`Unroll.programWith Cursor.resolveCutWithMixedCopy` with `lib` (`LocalNormalCopy`). -/
noncomputable def programWithMixedCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Cursor.localLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment pc :=
    (programWith Cursor.resolveCutWithMixedCopy ctx layout lib).segment
      (pc.map LocalNormalCopy.normalizeCursor)
  next pc σ :=
    (programWith Cursor.resolveCutWithMixedCopy ctx layout lib).next
      (pc.map LocalNormalCopy.normalizeCursor) σ

/-- **FootprintSound, `Unroll.programWithMixedCopy`** for any sound library `lib`. -/
theorem programWithMixedCopy_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMixedCopy ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error e =>
    exact programWith_sound_lib Cursor.resolveCutWithMixedCopy hk ha layout (.error e)
      (fun _ h => by cases h)
  | ok p =>
    exact programWith_sound_lib Cursor.resolveCutWithMixedCopy hk ha layout
      (.ok (LocalNormalCopy.normalizeCursor p))
      (fun q hq => by cases hq; exact hs p rfl)

/-- **FootprintSound, `Unroll.programWithMixedCopy`** at the per-thread mixed-copy library. -/
theorem programWithMixedCopy_thread_sound {ctx : Worker} (plan : Ops.FillPlan)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithMixedCopy ctx layout
        (Cursor.threadLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding plan)).segment
      pc).FootprintSound :=
  programWithMixedCopy_sound_lib
    (LocalNormalCopy.contractsSoundAt_threadLibraryWithLocalNormalCopy ctx plan) ha layout pc hs

end Unroll

namespace Nested

private def blockedMixed (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Per-thread nested launch combining `LocalNormalCopy` (local `T.copy` including literal `-1`
`src_pe`/`dst_pe`, Regime A and Regime B) with `PeerCopyCut` (remote `T.copy` via
`Cursor.resolveCutWithMixedCopy`) in one body. -/
noncomputable def threadLaunchAtWithMixedCopy (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let normBody := LocalNormalCopy.normalizeLocalNormalCopyBody body
  let base := Unroll.threadLaunchLibWith Cursor.resolveCutWithMixedCopy env σ threads normBody
    signals floats fun a =>
      Cursor.threadLibraryWithMixedCopy a.worker.mode a.worker.support a.worker.rounding plan
  { base with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then
          Unroll.programWithMixedCopy a.worker a.signalRegion
            (Cursor.threadLibraryWithMixedCopy a.worker.mode a.worker.support a.worker.rounding plan)
        else blockedMixed actor
      | none => blockedMixed actor
    start := fun actor => match ThreadReturn.uniformCheck normBody with
      | .error e => (threads actor).map fun _ => .error e
      | .ok () => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ normBody signals floats
          else .error "TileScale thread identity mismatch" }

theorem threadLaunchAtWithMixedCopy_program {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithMixedCopy plan env σ threads body signals floats).program a.threadAgent =
      Unroll.programWithMixedCopy a.worker a.signalRegion
        (Cursor.threadLibraryWithMixedCopy a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [threadLaunchAtWithMixedCopy, h, if_true]

/-- **FootprintSound, `Nested.threadLaunchAtWithMixedCopy`** for every actor and scoped cursor. -/
theorem threadLaunchAtWithMixedCopy_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithMixedCopy plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchAtWithMixedCopy]
  cases h : threads actor with
  | none => constructor <;> simp [blockedMixed]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact Unroll.programWithMixedCopy_thread_sound plan (thread_allocsScoped _ _ _) a.signalRegion
        pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedMixed]

/-- **Frame preservation, `Nested.threadLaunchAtWithMixedCopy`.** -/
theorem threadLaunchAtWithMixedCopy_frame {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {actor : Agent} {pc : Except String Cursor}
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names)
    {σ₁ σ₂ : DistState}
    (hrun : (((threadLaunchAtWithMixedCopy plan env σ threads body signals floats).program
      actor).segment pc).run σ₁ = some σ₂)
    {addr : Addr}
    (haddr : addr ∉ (((threadLaunchAtWithMixedCopy plan env σ threads body signals floats).program
      actor).segment pc).writes σ₁) :
    σ₂.cell addr = σ₁.cell addr :=
  (threadLaunchAtWithMixedCopy_footprints actor pc hs).frame σ₁ σ₂ hrun addr haddr

end Nested

/-! ## Agreement with `PeerCopyCut` and `LocalNormalCopy` on Single-Cut Bodies -/

section SingleCutAgreementHelpers

private def isCopyStmt : Statement → Bool
  | .invoke `T.copy _ => Bool.true
  | _ => Bool.false

private theorem tileOpAt_contract_eq {mode : Mode} {n : Name} {args : List Argument}
    {call : TileOpCall} (h : (Statement.invoke n args).tileOpAt mode = .ok call) :
    call.contract = n := by
  cases mode with
  | tileScale => exact Exec.tileOpAt_tileScale_contract h
  | tileLang =>
    rw [Statement.tileOpAt_tileLang] at h
    unfold Statement.tileOp at h
    simp only [bind, Except.bind, pure, Except.pure] at h
    repeat' split at h
    all_goals (cases h; try rfl)

private theorem contractFor_lib_eq_nonCopy (ctx : Worker) {lib₁ lib₂ : Ops.Library}
    (hlib : ∀ m, m ≠ `T.copy → lib₁ m = lib₂ m)
    (n : Name) (args : List Argument) (f : Expr.Frame)
    (hnc : isCopyStmt (.invoke n args) = Bool.false) :
    contractFor ctx.toContext f (.invoke n args) ctx.agent lib₁ =
      contractFor ctx.toContext f (.invoke n args) ctx.agent lib₂ := by
  have hne : n ≠ `T.copy := by
    intro h
    subst h
    simp [isCopyStmt] at hnc
  unfold contractFor
  cases hc : (Statement.invoke n args).tileOpAt ctx.mode with
  | error e => rfl
  | ok call =>
    have hcon : call.contract = n := tileOpAt_contract_eq hc
    simp only [bind, Except.bind, hcon, hlib n hne]

private theorem localLibraryWithMixedCopy_eq_libraryAt_nonCopy (mode : Mode)
    (support : Ops.GemmSupport) (R : VeriTile.Triton.RoundingModel) {m : Name} (hm : m ≠ `T.copy) :
    Cursor.localLibraryWithMixedCopy mode support R m = Ops.libraryAt mode support R m := by
  unfold Cursor.localLibraryWithMixedCopy LocalNormalCopy.libraryWithLocalNormalCopy
  split
  · exact absurd rfl hm
  · rfl

private theorem threadLibraryWithMixedCopy_eq_threadLibraryAt_nonCopy (mode : Mode)
    (support : Ops.GemmSupport) (R : VeriTile.Triton.RoundingModel) (plan : Ops.FillPlan)
    {m : Name} (hm : m ≠ `T.copy) :
    Cursor.threadLibraryWithMixedCopy mode support R plan m =
      Ops.threadLibraryAt mode support R plan m := by
  unfold Cursor.threadLibraryWithMixedCopy LocalNormalCopy.threadLibraryWithLocalNormalCopy
  split
  · exact absurd rfl hm
  · rfl

private theorem sizeOf_append_right_mc {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem dynamicCells_body_mc {cells signals : List Name} {bs : List Name} {it : Name}
    {args : List Argument} {body B' : List Statement} {l' : LoopForm} {i' : Name}
    (h : Unroll.dynamicCells? cells signals (.loop bs it args body) = some (l', i', B')) :
    B' = body := by
  simp only [Unroll.dynamicCells?] at h
  split at h
  · split at h
    · split at h
      · cases h; rfl
      · cases h
    · cases h
  · cases h

private theorem unitHead_inner_site {signals : List Name} {s : Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement}
    (hu : Unroll.unitHead? signals s = some (i, v, Rb, t, S))
    (ht : (Unroll.unitHead? signals t).isSome = Bool.false) :
    Cursor.site signals t = Bool.true := by
  unfold Unroll.unitHead? at hu
  split at hu
  · split at hu
    · split at hu
      · rename_i hc
        cases hu
        simp only [Bool.and_eq_true, Bool.or_eq_true] at hc
        rcases hc.2 with ⟨hsite, _⟩ | hsome
        · exact hsite
        · rw [ht] at hsome; cases hsome
      · cases hu
    · cases hu
  · cases hu

private theorem walk_ext_mc {W₁ W₂ : Walk} (hr : ∀ f, W₁.run f = W₂.run f)
    (hR : ∀ f, W₁.reads f = W₂.reads f) (hW : ∀ f, W₁.writes f = W₂.writes f) :
    W₁ = W₂ := by
  cases W₁; cases W₂
  congr <;> funext f
  · exact hr f
  · exact hR f
  · exact hW f

/-- Equivalence of `Walk` values up to error messages (preserving `.toOption`, `reads`, `writes`). -/
private def WalkEq (W₁ W₂ : Walk) : Prop :=
  (∀ f, (W₁.run f).toOption = (W₂.run f).toOption) ∧
    (∀ f, W₁.reads f = W₂.reads f) ∧
    (∀ f, W₁.writes f = W₂.writes f)

private theorem except_bind_toOption_congr {α β : Type} {x₁ x₂ : Except String α}
    {k₁ k₂ : α → Except String β}
    (hx : x₁.toOption = x₂.toOption)
    (hk : ∀ a, x₁ = .ok a → (k₁ a).toOption = (k₂ a).toOption) :
    (x₁ >>= k₁).toOption = (x₂ >>= k₂).toOption := by
  cases x₁ with
  | error e₁ =>
    cases x₂ with
    | error e₂ => rfl
    | ok b => simp [Except.toOption] at hx
  | ok a =>
    cases x₂ with
    | error e₂ => simp [Except.toOption] at hx
    | ok b =>
      simp only [Except.toOption, Option.some.injEq] at hx
      subst hx
      exact hk a rfl

private theorem except_map_toOption_congr {α β : Type} {f : α → β} {x₁ x₂ : Except String α}
    (hx : x₁.toOption = x₂.toOption) :
    (f <$> x₁).toOption = (f <$> x₂).toOption := by
  cases x₁ <;> cases x₂ <;> simp [Except.toOption] at hx ⊢
  rw [hx]

private theorem walkEq_refl (W : Walk) : WalkEq W W :=
  ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩

private theorem walkEq_leaf {chk₁ chk₂ : Expr.Frame → Except String Unit} {r : List Statement}
    (hchk : ∀ f, (chk₁ f).toOption = (chk₂ f).toOption) :
    WalkEq (.leaf chk₁ r) (.leaf chk₂ r) := by
  refine ⟨fun f => except_map_toOption_congr (hchk f), fun f => ?_, fun f => ?_⟩
  · simp only [Walk.leaf, Fx.cond, Fx.ok]
    cases h1 : chk₁ f <;> cases h2 : chk₂ f <;> rfl
  · simp only [Walk.leaf, Fx.cond, Fx.ok]
    cases h1 : chk₁ f <;> cases h2 : chk₂ f <;> rfl

private theorem walkEq_seq (A : Fx) {W₁ W₂ : Walk} (hW : WalkEq W₁ W₂) :
    WalkEq (.seq A W₁) (.seq A W₂) := by
  refine ⟨fun f => except_bind_toOption_congr rfl (fun g _ => hW.1 g), fun f => ?_, fun f => ?_⟩
  · simp only [Walk.seq, Fx.seq, Walk.fx]
    cases A.run f with
    | error _ => rfl
    | ok g => dsimp only; rw [hW.2.1 g]
  · simp only [Walk.seq, Fx.seq, Walk.fx]
    cases A.run f with
    | error _ => rfl
    | ok g => dsimp only; rw [hW.2.2 g]

private theorem walkEq_cond {α : Type} (g : Expr.Frame → Except String α)
    (G : Expr.Frame → Set Addr) {k₁ k₂ : α → Walk}
    (hk : ∀ x, (∃ f, g f = .ok x) → WalkEq (k₁ x) (k₂ x)) :
    WalkEq (.cond g G k₁) (.cond g G k₂) := by
  refine ⟨fun f => except_bind_toOption_congr rfl (fun x hx => (hk x ⟨f, hx⟩).1 f),
    fun f => ?_, fun f => ?_⟩
  · simp only [Walk.cond, Fx.cond, Walk.fx]
    cases hg : g f with
    | error _ => rfl
    | ok x => dsimp only; rw [(hk x ⟨f, hg⟩).2.1 f]
  · simp only [Walk.cond, Fx.cond, Walk.fx]
    cases hg : g f with
    | error _ => rfl
    | ok x => dsimp only; rw [(hk x ⟨f, hg⟩).2.2 f]

private theorem walkEq_scopeW (i : Name) (v : Nat) {W₁ W₂ : Walk}
    {κ₁ κ₂ : Expr.Frame → List Statement → Walk}
    (hW : WalkEq W₁ W₂)
    (hκ : ∀ g r, (∃ f, W₁.run f = .ok (g, r)) → WalkEq (κ₁ g r) (κ₂ g r)) :
    WalkEq (Unroll.scopeW i v W₁ κ₁) (Unroll.scopeW i v W₂ κ₂) := by
  refine ⟨fun f => except_bind_toOption_congr (hW.1 (Unroll.enter f i v))
      (fun gr hgr => (hκ gr.1 gr.2 ⟨Unroll.enter f i v, hgr⟩).1 _),
    fun f => ?_, fun f => ?_⟩
  · simp only [Unroll.scopeW, hW.2.1]
    have hopt := hW.1 (Unroll.enter f i v)
    cases h1 : W₁.run (Unroll.enter f i v) with
    | error _ =>
      cases h2 : W₂.run (Unroll.enter f i v) with
      | error _ => rfl
      | ok _ => simp [h1, h2, Except.toOption] at hopt
    | ok gr =>
      cases h2 : W₂.run (Unroll.enter f i v) with
      | error _ => simp [h1, h2, Except.toOption] at hopt
      | ok gr' =>
        simp only [h1, h2, Except.toOption, Option.some.injEq] at hopt
        subst hopt
        dsimp only
        rw [(hκ gr.1 gr.2 ⟨Unroll.enter f i v, h1⟩).2.1]
  · simp only [Unroll.scopeW, hW.2.2]
    have hopt := hW.1 (Unroll.enter f i v)
    cases h1 : W₁.run (Unroll.enter f i v) with
    | error _ =>
      cases h2 : W₂.run (Unroll.enter f i v) with
      | error _ => rfl
      | ok _ => simp [h1, h2, Except.toOption] at hopt
    | ok gr =>
      cases h2 : W₂.run (Unroll.enter f i v) with
      | error _ => simp [h1, h2, Except.toOption] at hopt
      | ok gr' =>
        simp only [h1, h2, Except.toOption, Option.some.injEq] at hopt
        subst hopt
        dsimp only
        rw [(hκ gr.1 gr.2 ⟨Unroll.enter f i v, h1⟩).2.2]

private theorem walkEq_segment (ctx : Worker) (f : Expr.Frame) {W₁ W₂ : Walk}
    (hW : WalkEq W₁ W₂) :
    W₁.fx.segment ctx f = W₂.fx.segment ctx f := by
  unfold Fx.segment Walk.fx
  congr 1
  · funext σ
    dsimp only
    rw [except_map_toOption_congr (hW.1 { f with memory := σ })]
  · funext σ; exact hW.2.1 { f with memory := σ }
  · funext σ; exact hW.2.2 { f with memory := σ }

private theorem walkEq_next {α : Type} (p : Cursor) {W₁ W₂ : Walk}
    {cut₁ cut₂ : List Statement → Expr.Frame → Except String (Next α)}
    (hW : WalkEq W₁ W₂)
    (hcut : ∀ f g r, W₁.run f = .ok (g, r) → (cut₁ r g).toOption = (cut₂ r g).toOption)
    (σ : DistState) :
    (W₁.run (p.frame σ) >>= fun fr => cut₁ fr.2 fr.1).toOption.getD .finish =
      (W₂.run (p.frame σ) >>= fun fr => cut₂ fr.2 fr.1).toOption.getD .finish := by
  have hopt := except_bind_toOption_congr (hW.1 (p.frame σ)) (fun fr hfr => hcut (p.frame σ) fr.1 fr.2 hfr)
  rw [hopt]

end SingleCutAgreementHelpers

/-! ### Part 1: Agreement with `PeerCopyCut` on `PeerCopyCut`-Only Bodies -/

section NoLocalCopyHelpers

private abbrev noLC (l : List Statement) : Prop :=
  Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt l = Bool.false

private theorem noLC_nil : noLC [] := rfl

private theorem noLC_cons {s : Statement} {ss : List Statement} :
    noLC (s :: ss) ↔
      Macro.anyNested MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.false ∧ noLC ss := by
  simp [noLC, Macro.anyNestedList]

private theorem noLC_append {a b : List Statement} :
    noLC (a ++ b) ↔ noLC a ∧ noLC b := by
  induction a with
  | nil => exact ⟨fun h => ⟨noLC_nil, h⟩, fun h => h.2⟩
  | cons s ss ih => simp [noLC_cons, ih, and_assoc]

private theorem noLC_self {s : Statement}
    (h : Macro.anyNested MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.false) :
    MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.false := by
  cases s <;> simp_all [Macro.anyNested]

private theorem noLC_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested MixedCopyDispatch.isLocalNormalCopyStmt (.branch c yes no) = Bool.false) :
    noLC yes ∧ noLC no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

private theorem noLC_loop {bs : List Name} {it : Name} {args : List Argument}
    {body : List Statement}
    (h : Macro.anyNested MixedCopyDispatch.isLocalNormalCopyStmt (.loop bs it args body) = Bool.false) :
    noLC body := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact h.2

private theorem noLC_takeWhile (q : Statement → Bool) :
    ∀ {l : List Statement}, noLC l → noLC (l.takeWhile q)
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noLC_cons.mp h
    by_cases hq : q s = Bool.true
    · rw [List.takeWhile_cons_of_pos hq]
      exact noLC_cons.mpr ⟨hs, noLC_takeWhile q hss⟩
    · rw [List.takeWhile_cons_of_neg hq]
      rfl

private theorem noLC_dropWhile (q : Statement → Bool) :
    ∀ {l : List Statement}, noLC l → noLC (l.dropWhile q)
  | [], _ => rfl
  | s :: ss, h => by
    by_cases hq : q s = Bool.true
    · rw [List.dropWhile_cons_of_pos hq]
      exact noLC_dropWhile q (noLC_cons.mp h).2
    · rw [List.dropWhile_cons_of_neg hq]
      exact h

private theorem noLC_of_replayable :
    ∀ {Rb : List Statement}, Rb.all Unroll.replayable = Bool.true → noLC Rb
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine noLC_cons.mpr ⟨?_, noLC_of_replayable h.2⟩
    cases s with
    | assign p v =>
      cases p with
      | «variable» _ => rfl
      | _ => simp [Unroll.replayable] at h
    | _ => simp [Unroll.replayable] at h

private theorem noLC_unit (i : Name) (v : Nat) {B : List Statement} (h : noLC B) :
    Macro.anyNested MixedCopyDispatch.isLocalNormalCopyStmt (Unroll.unit i v B) = Bool.false := by
  simpa [Unroll.unit, Macro.anyNested, MixedCopyDispatch.isLocalNormalCopyStmt] using h

private theorem noLC_units (i : Name) {B : List Statement} (h : noLC B) :
    ∀ vs : List Nat, noLC (Unroll.units i B vs)
  | [] => rfl
  | v :: vs => noLC_cons.mpr ⟨noLC_unit i v h, noLC_units i h vs⟩

private theorem not_localCopy_copy_implies_remote {args : List Argument}
    (h : MixedCopyDispatch.isLocalNormalCopyStmt (.invoke `T.copy args) = Bool.false) :
    MixedCopyDispatch.isRemotePeerCopyArgs args = Bool.true ∧
      PeerCopyCut.isPeerCopyArgs args = Bool.true ∧
      LocalNormalCopy.isLocalNormalCopyArgs args = Bool.false := by
  have hrem : MixedCopyDispatch.isRemotePeerCopyArgs args = Bool.true := by
    rcases MixedCopyDispatch.mixedCopy_partition_copy args with ⟨hr, _⟩ | ⟨_, hl⟩
    · exact hr
    · rw [h] at hl; cases hl
  have hparts : PeerCopyCut.isPeerCopyArgs args = Bool.true ∧
      LocalNormalCopy.isLocalNormalCopyArgs args = Bool.false := by
    simp only [MixedCopyDispatch.isRemotePeerCopyArgs, Bool.and_eq_true, Bool.not_eq_true'] at hrem
    exact hrem
  exact ⟨hrem, hparts.1, hparts.2⟩

end NoLocalCopyHelpers

namespace Cursor

/-- On any statement not claimed by `LocalNormalCopy`, `siteWithMixedCopy` equals frozen
`Cursor.site`. -/
theorem siteWithMixedCopy_eq_site_of_not_localNormalCopy (signals : List Name) {s : Statement}
    (h : MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.false) :
    siteWithMixedCopy signals s = site signals s := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.copy
    · subst hfn
      obtain ⟨hrem, hpc, -⟩ := not_localCopy_copy_implies_remote h
      have hremS : MixedCopyDispatch.isRemotePeerCopyStmt (.invoke `T.copy args) = Bool.true := hrem
      rw [siteWithMixedCopy_remotePeerCopy signals hremS, site_peerCopy signals hpc]
    · exact siteWithMixedCopy_nonCopy signals (fun _ heq => by cases heq; exact hfn rfl)
  | _ => exact siteWithMixedCopy_nonCopy signals (fun _ heq => by cases heq)

/-- On any statement not claimed by `LocalNormalCopy`, `resolveCutWithMixedCopy` equals
`resolveCutWithPeerCopy` identically (including `T.atomic_add` and all other statements). -/
theorem resolveCutWithMixedCopy_eq_peerCopy_of_not_localNormalCopy (q : Cursor) {s : Statement}
    (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.false) :
    q.resolveCutWithMixedCopy s a layout = q.resolveCutWithPeerCopy s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hcopy : fn = `T.copy
    · subst hcopy
      obtain ⟨hrem, hpc, -⟩ := not_localCopy_copy_implies_remote h
      rw [resolveCutWithMixedCopy_remotePeer q a layout hrem,
        resolveCutWithPeerCopy_peerCopy q a layout hpc]
    · by_cases hatom : fn = `T.atomic_add
      · subst hatom; rfl
      · simp [resolveCutWithMixedCopy, resolveCutWithPeerCopy, hcopy, hatom]
  | assign lhs rhs =>
    cases rhs with
    | call fn args =>
      by_cases hatom : fn = `T.atomic_add
      · subst hatom; rfl
      · simp [resolveCutWithMixedCopy, resolveCutWithPeerCopy, hatom]
    | _ => rfl
  | _ => rfl

end Cursor

section NoLocalCopyWalkHelpers

mutual
private theorem anyNested_siteWithMixedCopy_eq_of_noLC (signals : List Name) :
    ∀ s : Statement, Macro.anyNested MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.false →
      Macro.anyNested (Cursor.siteWithMixedCopy signals) s =
        Macro.anyNested (Cursor.site signals) s
  | .invoke fn args, h => by
    simp [Macro.anyNested, Cursor.siteWithMixedCopy_eq_site_of_not_localNormalCopy signals (noLC_self h)]
  | .branch c yes no, h => by
    obtain ⟨hy, hn⟩ := noLC_branch h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq_of_noLC signals yes hy,
      anyNestedList_siteWithMixedCopy_eq_of_noLC signals no hn]
    rfl
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq_of_noLC signals body h.2]
    rfl
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq_of_noLC signals body h.2]
    rfl
  | .role n body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq_of_noLC signals body h.2]
    rfl
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Macro.anyNested, anyNestedList_siteWithMixedCopy_eq_of_noLC signals body h.2]
    rfl
  | .assign _ _, _ | .annotate _ _ _, _ | .update _ _ _, _ | .ret _, _
  | .assertStatic _ _, _ | .breakLoop, _ | .continueLoop, _ => rfl

private theorem anyNestedList_siteWithMixedCopy_eq_of_noLC (signals : List Name) :
    ∀ ss : List Statement, noLC ss →
      Macro.anyNestedList (Cursor.siteWithMixedCopy signals) ss =
        Macro.anyNestedList (Cursor.site signals) ss
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noLC_cons.mp h
    simp only [Macro.anyNestedList, anyNested_siteWithMixedCopy_eq_of_noLC signals s hs,
      anyNestedList_siteWithMixedCopy_eq_of_noLC signals ss hss]
end

mutual
private theorem normalizeStmt_of_noLC :
    ∀ s : Statement, Macro.anyNested MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.false →
      LocalNormalCopy.normalizeLocalNormalCopyStmt s = s
  | .invoke fn args, h => by
    by_cases hfn : fn = `T.copy
    · subst hfn
      obtain ⟨-, -, hnotLoc⟩ := not_localCopy_copy_implies_remote (noLC_self h)
      simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, hnotLoc]
    · have hne : (fn == `T.copy) = Bool.false := beq_eq_false_iff_ne.2 hfn
      simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, hne]
  | .branch c yes no, h => by
    obtain ⟨hy, hn⟩ := noLC_branch h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt,
      normalizeBody_of_noLC yes hy, normalizeBody_of_noLC no hn]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_of_noLC body h.2]
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_of_noLC body h.2]
  | .role n body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_of_noLC body h.2]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_of_noLC body h.2]
  | .assign _ _, _ | .annotate _ _ _, _ | .update _ _ _, _ | .ret _, _
  | .assertStatic _ _, _ | .breakLoop, _ | .continueLoop, _ => rfl

private theorem normalizeBody_of_noLC :
    ∀ ss : List Statement, noLC ss →
      LocalNormalCopy.normalizeLocalNormalCopyBody ss = ss
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noLC_cons.mp h
    simp [LocalNormalCopy.normalizeLocalNormalCopyBody,
      normalizeStmt_of_noLC s hs, normalizeBody_of_noLC ss hss]
end

/-- On any statement list containing no `LocalNormalCopy`-claimed `T.copy` at any depth,
`LocalNormalCopy.normalizeLocalNormalCopyBody` is the identity. -/
theorem MixedCopyDispatch.normalizeLocalNormalCopyBody_eq_of_noLocalCopy {ss : List Statement}
    (h : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt ss = Bool.false) :
    LocalNormalCopy.normalizeLocalNormalCopyBody ss = ss :=
  normalizeBody_of_noLC ss h

private theorem takeWhile_siteWithMixedCopy_eq_of_noLC (signals : List Name) :
    ∀ {l : List Statement}, noLC l →
      l.takeWhile (fun s => !Cursor.siteWithMixedCopy signals s) =
        l.takeWhile (fun s => !Cursor.site signals s)
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noLC_cons.mp h
    have hse := Cursor.siteWithMixedCopy_eq_site_of_not_localNormalCopy signals (noLC_self hs)
    simp only [List.takeWhile_cons, hse]
    split
    · exact congrArg (s :: ·) (takeWhile_siteWithMixedCopy_eq_of_noLC signals hss)
    · rfl

private theorem dropWhile_siteWithMixedCopy_eq_of_noLC (signals : List Name) :
    ∀ {l : List Statement}, noLC l →
      l.dropWhile (fun s => !Cursor.siteWithMixedCopy signals s) =
        l.dropWhile (fun s => !Cursor.site signals s)
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noLC_cons.mp h
    have hse := Cursor.siteWithMixedCopy_eq_site_of_not_localNormalCopy signals (noLC_self hs)
    simp only [List.dropWhile_cons, hse]
    split
    · exact dropWhile_siteWithMixedCopy_eq_of_noLC signals hss
    · rfl

mutual
private theorem anyNested_isCopyStmt_of_noSite_noLC (signals : List Name) :
    ∀ s : Statement,
      Macro.anyNested (Cursor.site signals) s = Bool.false →
      Macro.anyNested MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.false →
      Macro.anyNested isCopyStmt s = Bool.false
  | .invoke fn args, hs, hl => by
    by_cases hfn : fn = `T.copy
    · subst hfn
      obtain ⟨-, hpc, -⟩ := not_localCopy_copy_implies_remote (noLC_self hl)
      have hst : Cursor.site signals (.invoke `T.copy args) = Bool.true :=
        Cursor.site_peerCopy signals hpc
      simp [Macro.anyNested, hst] at hs
    · simp [Macro.anyNested, isCopyStmt, hfn]
  | .branch c yes no, hs, hl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs hl ⊢
    exact ⟨⟨rfl, anyNestedList_isCopyStmt_of_noSite_noLC signals yes hs.1.2 hl.1.2⟩,
      anyNestedList_isCopyStmt_of_noSite_noLC signals no hs.2 hl.2⟩
  | .loop bs it args body, hs, hl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs hl ⊢
    exact ⟨rfl, anyNestedList_isCopyStmt_of_noSite_noLC signals body hs.2 hl.2⟩
  | .kernel g bs body, hs, hl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs hl ⊢
    exact ⟨rfl, anyNestedList_isCopyStmt_of_noSite_noLC signals body hs.2 hl.2⟩
  | .role n body, hs, hl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs hl ⊢
    exact ⟨rfl, anyNestedList_isCopyStmt_of_noSite_noLC signals body hs.2 hl.2⟩
  | .whileLoop c body, hs, hl => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs hl ⊢
    exact ⟨rfl, anyNestedList_isCopyStmt_of_noSite_noLC signals body hs.2 hl.2⟩
  | .assign _ _, _, _ | .annotate _ _ _, _, _ | .update _ _ _, _, _ | .ret _, _, _
  | .assertStatic _ _, _, _ | .breakLoop, _, _ | .continueLoop, _, _ => rfl

private theorem anyNestedList_isCopyStmt_of_noSite_noLC (signals : List Name) :
    ∀ ss : List Statement,
      Macro.anyNestedList (Cursor.site signals) ss = Bool.false →
      noLC ss →
      Macro.anyNestedList isCopyStmt ss = Bool.false
  | [], _, _ => rfl
  | s :: ss, hs, hl => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hs ⊢
    obtain ⟨hl1, hl2⟩ := noLC_cons.mp hl
    exact ⟨anyNested_isCopyStmt_of_noSite_noLC signals s hs.1 hl1,
      anyNestedList_isCopyStmt_of_noSite_noLC signals ss hs.2 hl2⟩
end

mutual
private theorem anyNested_site_of_noStop (signals : List Name) :
    ∀ s : Statement,
      Macro.anyNested (Unroll.stop signals) s = Bool.false →
      Macro.anyNested (Cursor.site signals) s = Bool.false
  | .invoke fn args, h => by
    simp only [Macro.anyNested, Unroll.stop, Bool.or_eq_false_iff] at h ⊢
    exact h.1
  | .branch c yes no, h => by
    simp only [Macro.anyNested, Unroll.stop, Bool.or_eq_false_iff] at h ⊢
    exact ⟨⟨h.1.1.1, anyNestedList_site_of_noStop signals yes h.1.2⟩,
      anyNestedList_site_of_noStop signals no h.2⟩
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, Unroll.stop, Bool.or_eq_false_iff] at h ⊢
    exact ⟨h.1.1, anyNestedList_site_of_noStop signals body h.2⟩
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, Unroll.stop, Bool.or_eq_false_iff] at h ⊢
    exact ⟨h.1.1, anyNestedList_site_of_noStop signals body h.2⟩
  | .role n body, h => by
    simp only [Macro.anyNested, Unroll.stop, Bool.or_eq_false_iff] at h ⊢
    exact ⟨h.1.1, anyNestedList_site_of_noStop signals body h.2⟩
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, Unroll.stop, Bool.or_eq_false_iff] at h ⊢
    exact ⟨h.1.1, anyNestedList_site_of_noStop signals body h.2⟩
  | .assign _ _, h => by
    simp only [Macro.anyNested, Unroll.stop, Bool.or_eq_false_iff] at h ⊢
    exact h.1
  | .annotate _ _ _, _ | .update _ _ _, _ | .ret _, _
  | .assertStatic _ _, _ | .breakLoop, _ | .continueLoop, _ => rfl

private theorem anyNestedList_site_of_noStop (signals : List Name) :
    ∀ ss : List Statement,
      Macro.anyNestedList (Unroll.stop signals) ss = Bool.false →
      Macro.anyNestedList (Cursor.site signals) ss = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h ⊢
    exact ⟨anyNested_site_of_noStop signals s h.1, anyNestedList_site_of_noStop signals ss h.2⟩
end

private theorem effectWithMixedCopy_eq_effect_of_noLC (ctx : Worker) {lib₁ lib₂ : Ops.Library}
    (hlib : ∀ m, m ≠ `T.copy → lib₁ m = lib₂ m) {p : Cursor} (h : noLC p.todo) :
    Cursor.effectWithMixedCopy ctx p lib₁ = p.effect ctx lib₂ := by
  have hcode : Cursor.codeWithMixedCopy p = p.code := takeWhile_siteWithMixedCopy_eq_of_noLC p.signals h
  have hcodeNo : noLC p.code := noLC_takeWhile _ h
  have hpref : Cursor.localPrefixWithMixedCopy p = p.localPrefix := by
    unfold Cursor.localPrefixWithMixedCopy Cursor.localPrefix
    rw [hcode, anyNestedList_siteWithMixedCopy_eq_of_noLC p.signals p.code hcodeNo]
  unfold Cursor.effectWithMixedCopy Cursor.effect
  rw [hpref]
  cases hp : p.localPrefix with
  | error _ => rfl
  | ok code =>
    obtain ⟨hcEq, hns⟩ : code = p.code ∧ Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
      unfold Cursor.localPrefix at hp
      cases hns : Macro.anyNestedList (Cursor.site p.signals) p.code with
      | «true» => simp [hns] at hp
      | «false» =>
        simp only [hns, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hp
        exact ⟨hp.symm, rfl⟩
    subst hcEq
    have hnoCopy := anyNestedList_isCopyStmt_of_noSite_noLC p.signals p.code hns hcodeNo
    dsimp only
    rw [Exec.stmtsFx_lib_congr ctx isCopyStmt (contractFor_lib_eq_nonCopy ctx hlib) p.code hnoCopy]

end NoLocalCopyWalkHelpers

namespace Cursor

/-- On any cursor whose `todo` contains no `LocalNormalCopy`-claimed `T.copy` at any depth,
`cutAfterWithMixedCopy` equals `cutAfterWithPeerCopy` identically. -/
theorem cutAfterWithMixedCopy_eq_peerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt p.todo = Bool.false)
    (f : Expr.Frame) :
    cutAfterWithMixedCopy ctx p layout f = p.cutAfterWithPeerCopy ctx layout f := by
  have hrest : restWithMixedCopy p = p.rest := dropWhile_siteWithMixedCopy_eq_of_noLC p.signals h
  unfold cutAfterWithMixedCopy cutAfterWithPeerCopy cutAfterWith
  rw [hrest]
  cases p.terminal with
  | some _ => cases p.rest <;> rfl
  | none =>
    cases hr : p.rest with
    | nil => rfl
    | cons s ss =>
      have hno : noLC p.rest := noLC_dropWhile _ h
      rw [hr] at hno
      exact resolveCutWithMixedCopy_eq_peerCopy_of_not_localNormalCopy _ ctx.agent layout
        (noLC_self (noLC_cons.mp hno).1)

/-- **Agreement with `PeerCopyCut` (`Cursor`, arbitrary libraries agreeing outside `T.copy`):**
on any cursor whose `todo` contains no `LocalNormalCopy`-claimed `T.copy`, `Cursor.programWithMixedCopy`
agrees identically (`segment` and `next`) with `Cursor.programWithPeerCopy`. -/
theorem programWithMixedCopy_eq_peerCopy_lib (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {lib₁ lib₂ : Ops.Library}
    (hlib : ∀ m, m ≠ `T.copy → lib₁ m = lib₂ m) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout lib₁).segment (.ok p) =
        (programWithPeerCopy ctx layout lib₂).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout lib₁).next (.ok p) σ =
        (programWithPeerCopy ctx layout lib₂).next (.ok p) σ := by
  have heff : effectWithMixedCopy ctx p lib₁ = p.effect ctx lib₂ :=
    effectWithMixedCopy_eq_effect_of_noLC ctx hlib h
  have hcut : cutAfterWithMixedCopy ctx p layout = p.cutAfterWithPeerCopy ctx layout :=
    funext fun f => cutAfterWithMixedCopy_eq_peerCopy ctx layout h f
  refine ⟨?_, fun σ => ?_⟩
  · show (checkedEffectWithMixedCopy ctx p layout lib₁).segment ctx (p.frame (.single default)) =
      (p.checkedEffectWithPeerCopy ctx layout lib₂).segment ctx (p.frame (.single default))
    simp only [checkedEffectWithMixedCopy, checkedEffectWithPeerCopy, checkedEffectWith, heff,
      show p.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout =
        p.cutAfterWithPeerCopy ctx layout from rfl, hcut]
  · show ((effectWithMixedCopy ctx p lib₁).run (p.frame σ) >>=
        cutAfterWithMixedCopy ctx p layout).toOption.getD .finish =
      ((p.effect ctx lib₂).run (p.frame σ) >>= p.cutAfterWithPeerCopy ctx layout).toOption.getD .finish
    rw [heff, hcut]

/-- **Agreement with `PeerCopyCut` (`Cursor`, default CTA libraries):**
on any `PeerCopyCut`-only cursor, `Cursor.programWithMixedCopy ctx layout` agrees identically
with `Cursor.programWithPeerCopy ctx layout`. -/
theorem programWithMixedCopy_eq_peerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout).segment (.ok p) =
        (programWithPeerCopy ctx layout).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout).next (.ok p) σ =
        (programWithPeerCopy ctx layout).next (.ok p) σ :=
  programWithMixedCopy_eq_peerCopy_lib ctx layout
    (fun _ hm => localLibraryWithMixedCopy_eq_libraryAt_nonCopy _ _ _ hm) h

/-- **Agreement with `PeerCopyCut` (`Cursor`, per-thread libraries):**
on any `PeerCopyCut`-only cursor, `Cursor.programWithMixedCopy` at `threadLibraryWithMixedCopy`
agrees identically with `Cursor.programWithPeerCopy` at `Ops.threadLibraryAt`. -/
theorem programWithMixedCopy_eq_peerCopy_thread (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (plan : Ops.FillPlan) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout
        (threadLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding plan)).segment (.ok p) =
        (programWithPeerCopy ctx layout
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan)).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout
          (threadLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding plan)).next (.ok p) σ =
        (programWithPeerCopy ctx layout
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan)).next (.ok p) σ :=
  programWithMixedCopy_eq_peerCopy_lib ctx layout
    (fun _ hm => threadLibraryWithMixedCopy_eq_threadLibraryAt_nonCopy _ _ _ _ hm) h

end Cursor

namespace Nested

private theorem cutAfterWithMixedCopy_eq_peerCopy_resume (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (q : Cursor) (hq : noLC q.todo)
    (f : Expr.Frame) :
    q.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout f =
      q.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout f := by
  have hrest : Cursor.restWithMixedCopy q = q.rest := dropWhile_siteWithMixedCopy_eq_of_noLC q.signals hq
  have hcf : q.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout f =
      Cursor.cutAfterWithMixedCopy ctx q layout f := by
    unfold Cursor.cutAfterWith Cursor.cutAfterWithMixedCopy
    rw [hrest]
    cases q.terminal <;> cases q.rest <;> rfl
  rw [hcf]
  exact Cursor.cutAfterWithMixedCopy_eq_peerCopy ctx layout hq f

private theorem checkWithMixedCopy_eq_peerCopy_of_noLC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {r : List Statement}
    (hr : noLC r) :
    checkWith Cursor.resolveCutWithMixedCopy ctx layout p r =
      checkWith Cursor.resolveCutWithPeerCopy ctx layout p r := by
  funext f
  simp only [checkWith]
  rw [cutAfterWithMixedCopy_eq_peerCopy_resume ctx layout (resume p r) hr f]

private theorem walkL_eq_peerCopy_of_noLC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {lib₁ lib₂ : Ops.Library}
    (hlib : ∀ m, m ≠ `T.copy → lib₁ m = lib₂ m) :
    ∀ l after K₁ K₂, noLC l → noLC after → K₁ = K₂ →
      walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) l after K₁ lib₁ =
        walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) l after K₂ lib₂ := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noLC_cons.mp hl
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K₁ K₂ hss ha hK
    have hcons : noLC (s :: (ss ++ after)) := noLC_cons.mpr ⟨hs, noLC_append.mpr ⟨hss, ha⟩⟩
    have hchk := checkWithMixedCopy_eq_peerCopy_of_noLC ctx layout p hcons
    show walkS ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) ss after K₁ lib₁) lib₁ =
      walkS ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) ss after K₂ lib₂) lib₂
    cases s with
    | branch c yes no =>
      simp only [walkS]
      split
      · rw [hchk]
      · rename_i hns
        split
        · congr 1
          funext v
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noLC_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hno (noLC_append.mpr ⟨hss, ha⟩) hK'
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hyes (noLC_append.mpr ⟨hss, ha⟩) hK'
          | _ => rfl
        · rename_i hyn
          have hnoSite : Macro.anyNested (Cursor.site p.signals) (.branch c yes no) = Bool.false := by
            simp only [Bool.not_eq_true] at hns
            simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hyn
            simp [Macro.anyNested, hns, hyn.1, hyn.2]
          have hnoCopy := anyNested_isCopyStmt_of_noSite_noLC p.signals _ hnoSite hs
          rw [Exec.stmtFx_lib_congr ctx isCopyStmt (contractFor_lib_eq_nonCopy ctx hlib) _ hnoCopy, hK']
    | _ =>
      simp only [walkS, plain]
      split
      · rw [hchk]
      · split
        · rfl
        · rename_i hna
          have hnoCopy := anyNested_isCopyStmt_of_noSite_noLC p.signals _ (by simpa using hna) hs
          rw [Exec.stmtFx_lib_congr ctx isCopyStmt (contractFor_lib_eq_nonCopy ctx hlib) _ hnoCopy, hK']

private theorem walkL_noLC_out (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K, noLC l → noLC after →
      (∀ f g r, K.run f = .ok (g, r) → noLC r) →
      ∀ f g r, (walkL ctx p.signals (checkWith res ctx layout p) l after K lib).run f = .ok (g, r) →
        noLC r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noLC_cons.mp hl
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K hss ha hK
    have hcons : noLC (s :: (ss ++ after)) := noLC_cons.mpr ⟨hs, noLC_append.mpr ⟨hss, ha⟩⟩
    change (walkS ctx p.signals (checkWith res ctx layout p) s (ss ++ after)
      (walkL ctx p.signals (checkWith res ctx layout p) ss after K lib) lib).run f = .ok (g, r) at hrun
    cases s with
    | branch c yes no =>
      simp only [walkS] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · obtain ⟨v, -, hrun⟩ := Expr.bind_ok hrun
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noLC_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hno (noLC_append.mpr ⟨hss, ha⟩) hK' f g r hrun
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hyes (noLC_append.mpr ⟨hss, ha⟩) hK' f g r hrun
          | _ => cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun
    | _ =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun

/-- **Agreement with `PeerCopyCut` (`Nested`, arbitrary libraries agreeing outside `T.copy`):**
on any `PeerCopyCut`-only cursor, `Nested.programWithMixedCopy` agrees identically (`segment` and
`next`) with `Nested.programWithPeerCopy`. -/
theorem programWithMixedCopy_eq_peerCopy_lib (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {lib₁ lib₂ : Ops.Library}
    (hlib : ∀ m, m ≠ `T.copy → lib₁ m = lib₂ m) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout lib₁).segment (.ok p) =
        (programWithPeerCopy ctx layout lib₂).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout lib₁).next (.ok p) σ =
        (programWithPeerCopy ctx layout lib₂).next (.ok p) σ := by
  have hnorm : LocalNormalCopy.normalizeCursor p = p := by
    unfold LocalNormalCopy.normalizeCursor
    rw [normalizeBody_of_noLC p.todo h]
  have hwalk : walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁ =
      walkWith Cursor.resolveCutWithPeerCopy ctx layout p lib₂ := by
    unfold walkWith
    split
    · congr 1
      apply walkL_eq_peerCopy_of_noLC ctx layout p hlib p.todo [] _ _ h noLC_nil
      rw [checkWithMixedCopy_eq_peerCopy_of_noLC ctx layout p noLC_nil]
    · unfold flatWith
      have heff : p.effect ctx lib₁ = p.effect ctx lib₂ := by
        have h1 := effectWithMixedCopy_eq_effect_of_noLC ctx (lib₁ := lib₁) (lib₂ := lib₁) (fun _ _ => rfl) h
        have h2 := effectWithMixedCopy_eq_effect_of_noLC ctx hlib h
        exact h1.symm.trans h2
      have hcut : p.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout =
          p.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout :=
        funext (cutAfterWithMixedCopy_eq_peerCopy_resume ctx layout p h)
      simp only [Cursor.checkedEffectWith, heff, hcut]
  have hresNoLC : ∀ f g r, (walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁).run f =
      .ok (g, r) → noLC r := by
    intro f g r hr
    unfold walkWith at hr
    split at hr
    · obtain ⟨g₁, -, hr⟩ := Expr.bind_ok hr
      exact walkL_noLC_out Cursor.resolveCutWithMixedCopy ctx layout p lib₁ p.todo [] _ h noLC_nil
        (fun f g r hleaf => by
          obtain ⟨_, _, hpair⟩ := Walk.map_ok hleaf
          obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
          exact noLC_nil) g₁ g r hr
    · obtain ⟨g₀, -, hpair⟩ := Walk.map_ok hr
      obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
      exact noLC_dropWhile _ h
  simp only [programWithMixedCopy, programWithPeerCopy, Except.map, hnorm]
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁).fx.segment ctx (p.frame (.single default)) =
      (walkWith Cursor.resolveCutWithPeerCopy ctx layout p lib₂).fx.segment ctx (p.frame (.single default))
    rw [hwalk]
  · show ((walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout fr.1).toOption.getD .finish =
      ((walkWith Cursor.resolveCutWithPeerCopy ctx layout p lib₂).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout fr.1).toOption.getD .finish
    cases hw : (walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁).run (p.frame σ) with
    | error _ => rw [← hwalk, hw]; rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hnr := hresNoLC (p.frame σ) g r hw
      rw [← hwalk, hw]
      show ((resume p r).cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout g).toOption.getD .finish =
        ((resume p r).cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout g).toOption.getD .finish
      rw [cutAfterWithMixedCopy_eq_peerCopy_resume ctx layout (resume p r) hnr g]

/-- **Agreement with `PeerCopyCut` (`Nested`, default CTA libraries):**
on any `PeerCopyCut`-only cursor, `Nested.programWithMixedCopy ctx layout` agrees identically
with `Nested.programWithPeerCopy ctx layout`. -/
theorem programWithMixedCopy_eq_peerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout).segment (.ok p) =
        (programWithPeerCopy ctx layout).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout).next (.ok p) σ =
        (programWithPeerCopy ctx layout).next (.ok p) σ :=
  programWithMixedCopy_eq_peerCopy_lib ctx layout
    (fun _ hm => localLibraryWithMixedCopy_eq_libraryAt_nonCopy _ _ _ hm) h

end Nested

namespace Unroll

private theorem cutInWithMixedCopy_eq_peerCopy_of_noLC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (h : noLC p.todo) :
    cutInWith Cursor.resolveCutWithMixedCopy ctx layout p f =
      cutInWith Cursor.resolveCutWithPeerCopy ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWith, cutInWith]
  cases hterm : p.terminal with
  | some _ =>
    exact Nested.cutAfterWithMixedCopy_eq_peerCopy_resume ctx layout p h f
  | none =>
    cases htodo : p.todo with
    | nil =>
      exact Nested.cutAfterWithMixedCopy_eq_peerCopy_resume ctx layout p h f
    | cons s ss =>
      dsimp only
      cases hu : unitHead? p.signals s with
      | none =>
        exact Nested.cutAfterWithMixedCopy_eq_peerCopy_resume ctx layout p h f
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hbody : noLC (Rb ++ t :: S) := by
          have hs0 : Macro.anyNested MixedCopyDispatch.isLocalNormalCopyStmt s = Bool.false := by
            rw [htodo] at h; exact (noLC_cons.mp h).1
          rw [hspec.1] at hs0
          exact noLC_loop hs0
        have htS : noLC (t :: S) := (noLC_append.mp hbody).2
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, ↓reduceIte]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_mc Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g htS rfl]
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]
              have ht0 : MixedCopyDispatch.isLocalNormalCopyStmt t = Bool.false :=
                noLC_self (noLC_cons.mp htS).1
              rw [Cursor.resolveCutWithMixedCopy_eq_peerCopy_of_not_localNormalCopy _ ctx.agent layout ht0]

private theorem checkWithMixedCopy_eq_peerCopy_of_noLC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {r : List Statement}
    (hr : noLC r) :
    checkWith Cursor.resolveCutWithMixedCopy ctx layout p r =
      checkWith Cursor.resolveCutWithPeerCopy ctx layout p r := by
  funext f
  simp only [checkWith]
  rw [cutInWithMixedCopy_eq_peerCopy_of_noLC ctx layout (Nested.resume p r) f hr]

private theorem dynK_noLC_out (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : noLC B) (ha : noLC after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → noLC r)
    (hK : ∀ f g r, K.run f = .ok (g, r) → noLC r) :
    ∀ vs f g r, (dynK ctx p.signals (checkWith res ctx layout p) i B Wb after K vs).run f = .ok (g, r) →
      noLC r
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, hr₁, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynK_noLC_out res ctx layout p i B Wb after K hB ha hWb hK vs
        { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterCont] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨_, _, hpair⟩ := Walk.map_ok h
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hB'
        have htS : noLC (t :: S) := hWb _ _ _ hr₁
        have hB'no : noLC (Rb ++ t :: S) := noLC_append.mpr ⟨noLC_of_replayable hR, htS⟩
        exact noLC_cons.mpr ⟨noLC_unit i v hB'no, noLC_append.mpr ⟨noLC_units i hB vs, ha⟩⟩
      · cases h

private theorem walkL_noLC_out (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K, noLC l → noLC after →
      (∀ f g r, K.run f = .ok (g, r) → noLC r) →
      ∀ f g r,
        (walkL ctx p.signals (checkWith res ctx layout p) l after K lib).run f = .ok (g, r) →
          noLC r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noLC_cons.mp hl
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K hss ha hK
    have hcons : noLC (s :: (ss ++ after)) := noLC_cons.mpr ⟨hs, noLC_append.mpr ⟨hss, ha⟩⟩
    change (walkS ctx p.signals (checkWith res ctx layout p) s (ss ++ after)
      (walkL ctx p.signals (checkWith res ctx layout p) ss after K lib) lib).run f = .ok (g, r) at hrun
    cases s with
    | branch c yes no =>
      simp only [walkS] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · obtain ⟨v, -, hrun⟩ := Expr.bind_ok hrun
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noLC_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hno (noLC_append.mpr ⟨hss, ha⟩) hK' f g r hrun
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hyes (noLC_append.mpr ⟨hss, ha⟩) hK' f g r hrun
          | _ => cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun
    | loop bs it args body =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · rename_i l' i' B' hdyn
          obtain rfl : body = B' := (dynamicCells_body_mc hdyn).symm
          obtain ⟨vs, -, hrun⟩ := Expr.bind_ok hrun
          have hBno : noLC body := noLC_loop hs
          have hWb := ih (sizeOf body)
            (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
            body rfl [] (.leaf (checkWith res ctx layout p []) []) hBno noLC_nil (fun f g r hl' => by
              obtain ⟨_, _, hp⟩ := Walk.map_ok hl'
              obtain ⟨-, rfl⟩ := Prod.mk.inj hp
              exact noLC_nil)
          exact dynK_noLC_out res ctx layout p i' body _ (ss ++ after) _ hBno
            (noLC_append.mpr ⟨hss, ha⟩) hWb hK' vs f g r hrun
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact hK' g₁ g r hrun
    | _ =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · rename_i hdyn; simp [dynamicCells?] at hdyn
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact hK' g₁ g r hrun

private theorem dynK_eq_peerCopy_of_noLC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : noLC B) (ha : noLC after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → noLC r) :
    ∀ vs,
      dynK ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) i B Wb after K vs =
        dynK ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    have ih := dynK_eq_peerCopy_of_noLC ctx layout p i B Wb after K hB ha hWb vs
    have hiter : ∀ g r, noLC r →
        iterCont ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p)
          i v (units i B vs ++ after)
          (dynK ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) i B Wb after K vs)
          g r =
        iterCont ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p)
          i v (units i B vs ++ after)
          (dynK ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) i B Wb after K vs)
          g r := by
      intro g r hr
      cases r with
      | nil => exact ih
      | cons t S =>
        simp only [iterCont]
        split
        · apply walk_ext_mc <;> intro f
          · simp only [Walk.cond]
            cases hsc : scopeStop ctx i v f g (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hsc
              have hno : noLC (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                noLC_cons.mpr ⟨noLC_unit i v (noLC_append.mpr ⟨noLC_of_replayable hR, hr⟩),
                  noLC_append.mpr ⟨noLC_units i hB vs, ha⟩⟩
              simp only [bind, Except.bind, Walk.leaf,
                checkWithMixedCopy_eq_peerCopy_of_noLC ctx layout p hno]
          · simp only [Walk.cond, Fx.cond]
            cases hsc : scopeStop ctx i v f g (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hsc
              have hno : noLC (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                noLC_cons.mpr ⟨noLC_unit i v (noLC_append.mpr ⟨noLC_of_replayable hR, hr⟩),
                  noLC_append.mpr ⟨noLC_units i hB vs, ha⟩⟩
              simp only [Walk.leaf, Fx.cond, checkWithMixedCopy_eq_peerCopy_of_noLC ctx layout p hno]
          · simp only [Walk.cond, Fx.cond]
            cases hsc : scopeStop ctx i v f g (t :: S) with
            | error _ => rfl
            | ok B' =>
              obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hsc
              have hno : noLC (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
                noLC_cons.mpr ⟨noLC_unit i v (noLC_append.mpr ⟨noLC_of_replayable hR, hr⟩),
                  noLC_append.mpr ⟨noLC_units i hB vs, ha⟩⟩
              simp only [Walk.leaf, Fx.cond, checkWithMixedCopy_eq_peerCopy_of_noLC ctx layout p hno]
        · rfl
    apply walk_ext_mc <;> intro f
    · simp only [dynK, scopeW]
      cases hrun : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr =>
        simp only [bind, Except.bind]
        rw [hiter gr.1 gr.2 (hWb _ _ _ hrun)]
    · simp only [dynK, scopeW]
      cases hrun : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr => dsimp only; rw [hiter gr.1 gr.2 (hWb _ _ _ hrun)]
    · simp only [dynK, scopeW]
      cases hrun : Wb.run (enter f i v) with
      | error _ => rfl
      | ok gr => dsimp only; rw [hiter gr.1 gr.2 (hWb _ _ _ hrun)]

private theorem walkL_eq_peerCopy_of_noLC (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {lib₁ lib₂ : Ops.Library}
    (hlib : ∀ m, m ≠ `T.copy → lib₁ m = lib₂ m) :
    ∀ l after K₁ K₂, noLC l → noLC after → K₁ = K₂ →
      walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) l after K₁ lib₁ =
        walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) l after K₂ lib₂ := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noLC_cons.mp hl
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K₁ K₂ hss ha hK
    have hcons : noLC (s :: (ss ++ after)) := noLC_cons.mpr ⟨hs, noLC_append.mpr ⟨hss, ha⟩⟩
    have hchk := checkWithMixedCopy_eq_peerCopy_of_noLC ctx layout p hcons
    show walkS ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) ss after K₁ lib₁) lib₁ =
      walkS ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p) ss after K₂ lib₂) lib₂
    cases s with
    | branch c yes no =>
      simp only [walkS]
      split
      · rw [hchk]
      · rename_i hnst
        split
        · congr 1
          funext v
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noLC_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hno (noLC_append.mpr ⟨hss, ha⟩) hK'
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hyes (noLC_append.mpr ⟨hss, ha⟩) hK'
          | _ => rfl
        · rename_i hyn
          have hnoStop : Macro.anyNested (Unroll.stop p.signals) (.branch c yes no) = Bool.false := by
            simp only [Bool.not_eq_true] at hnst
            simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hyn
            simp [Macro.anyNested, hnst, hyn.1, hyn.2]
          have hnoSite := anyNested_site_of_noStop p.signals _ hnoStop
          have hnoCopy := anyNested_isCopyStmt_of_noSite_noLC p.signals _ hnoSite hs
          rw [Exec.stmtFx_lib_congr ctx isCopyStmt (contractFor_lib_eq_nonCopy ctx hlib) _ hnoCopy, hK']
    | loop bs it args body =>
      simp only [walkS, plain]
      split
      · rw [hchk]
      · split
        · rename_i l' i' B' hdyn
          obtain rfl : body = B' := (dynamicCells_body_mc hdyn).symm
          have hBno : noLC body := noLC_loop hs
          have hWbEq : walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p)
              body [] (.leaf (checkWith Cursor.resolveCutWithMixedCopy ctx layout p []) []) lib₁ =
            walkL ctx p.signals (checkWith Cursor.resolveCutWithPeerCopy ctx layout p)
              body [] (.leaf (checkWith Cursor.resolveCutWithPeerCopy ctx layout p []) []) lib₂ := by
            apply ih (sizeOf body)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              body rfl [] _ _ hBno noLC_nil
            rw [checkWithMixedCopy_eq_peerCopy_of_noLC ctx layout p noLC_nil]
          have hWbOut := walkL_noLC_out Cursor.resolveCutWithPeerCopy ctx layout p lib₂ body []
            (.leaf (checkWith Cursor.resolveCutWithPeerCopy ctx layout p []) [])
            hBno noLC_nil (fun f g r hl' => by
              obtain ⟨_, _, hp⟩ := Walk.map_ok hl'
              obtain ⟨-, rfl⟩ := Prod.mk.inj hp
              exact noLC_nil)
          rw [hWbEq, hK']
          congr 1
          funext vs
          exact dynK_eq_peerCopy_of_noLC ctx layout p i' body _ (ss ++ after) _ hBno
            (noLC_append.mpr ⟨hss, ha⟩) hWbOut vs
        · split
          · rfl
          · rename_i hna
            have hnoSite := anyNested_site_of_noStop p.signals _ (by simpa using hna)
            have hnoCopy := anyNested_isCopyStmt_of_noSite_noLC p.signals _ hnoSite hs
            rw [Exec.stmtFx_lib_congr ctx isCopyStmt (contractFor_lib_eq_nonCopy ctx hlib) _ hnoCopy, hK']
    | _ =>
      simp only [walkS, plain]
      split
      · rw [hchk]
      · split
        · rename_i hdyn; simp [dynamicCells?] at hdyn
        · split
          · rfl
          · rename_i hna
            have hnoSite := anyNested_site_of_noStop p.signals _ (by simpa using hna)
            have hnoCopy := anyNested_isCopyStmt_of_noSite_noLC p.signals _ hnoSite hs
            rw [Exec.stmtFx_lib_congr ctx isCopyStmt (contractFor_lib_eq_nonCopy ctx hlib) _ hnoCopy, hK']

/-- **Agreement with `PeerCopyCut` (`Unroll`, arbitrary libraries agreeing outside `T.copy`):**
on any `PeerCopyCut`-only cursor, `Unroll.programWithMixedCopy` agrees identically (`segment` and
`next`) with `Unroll.programWithPeerCopy`. -/
theorem programWithMixedCopy_eq_peerCopy_lib (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {lib₁ lib₂ : Ops.Library}
    (hlib : ∀ m, m ≠ `T.copy → lib₁ m = lib₂ m) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout lib₁).segment (.ok p) =
        (programWithPeerCopy ctx layout lib₂).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout lib₁).next (.ok p) σ =
        (programWithPeerCopy ctx layout lib₂).next (.ok p) σ := by
  have hnorm : LocalNormalCopy.normalizeCursor p = p := by
    unfold LocalNormalCopy.normalizeCursor
    rw [normalizeBody_of_noLC p.todo h]
  have hwalk : walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁ =
      walkWith Cursor.resolveCutWithPeerCopy ctx layout p lib₂ := by
    unfold walkWith
    split
    · congr 1
      apply walkL_eq_peerCopy_of_noLC ctx layout p hlib p.todo [] _ _ h noLC_nil
      rw [checkWithMixedCopy_eq_peerCopy_of_noLC ctx layout p noLC_nil]
    · unfold Nested.flatWith
      have heff : p.effect ctx lib₁ = p.effect ctx lib₂ := by
        have h1 := effectWithMixedCopy_eq_effect_of_noLC ctx (lib₁ := lib₁) (lib₂ := lib₁) (fun _ _ => rfl) h
        have h2 := effectWithMixedCopy_eq_effect_of_noLC ctx hlib h
        exact h1.symm.trans h2
      have hcut : p.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout =
          p.cutAfterWith Cursor.resolveCutWithPeerCopy ctx layout :=
        funext (Nested.cutAfterWithMixedCopy_eq_peerCopy_resume ctx layout p h)
      simp only [Cursor.checkedEffectWith, heff, hcut]
  have hresNoLC : ∀ f g r, (walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁).run f =
      .ok (g, r) → noLC r := by
    intro f g r hr
    unfold walkWith at hr
    split at hr
    · obtain ⟨g₁, -, hr⟩ := Expr.bind_ok hr
      exact walkL_noLC_out Cursor.resolveCutWithMixedCopy ctx layout p lib₁ p.todo [] _ h noLC_nil
        (fun f g r hleaf => by
          obtain ⟨_, _, hpair⟩ := Walk.map_ok hleaf
          obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
          exact noLC_nil) g₁ g r hr
    · obtain ⟨g₀, -, hpair⟩ := Walk.map_ok hr
      obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
      exact noLC_dropWhile _ h
  simp only [programWithMixedCopy, programWithPeerCopy, Except.map, hnorm]
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁).fx.segment ctx (p.frame (.single default)) =
      (walkWith Cursor.resolveCutWithPeerCopy ctx layout p lib₂).fx.segment ctx (p.frame (.single default))
    rw [hwalk]
  · show ((walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁).run (p.frame σ) >>= fun fr =>
        cutInWith Cursor.resolveCutWithMixedCopy ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((walkWith Cursor.resolveCutWithPeerCopy ctx layout p lib₂).run (p.frame σ) >>= fun fr =>
        cutInWith Cursor.resolveCutWithPeerCopy ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
    cases hw : (walkWith Cursor.resolveCutWithMixedCopy ctx layout p lib₁).run (p.frame σ) with
    | error _ => rw [← hwalk, hw]; rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hnr := hresNoLC (p.frame σ) g r hw
      rw [← hwalk, hw]
      show (cutInWith Cursor.resolveCutWithMixedCopy ctx layout (Nested.resume p r) g).toOption.getD .finish =
        (cutInWith Cursor.resolveCutWithPeerCopy ctx layout (Nested.resume p r) g).toOption.getD .finish
      rw [cutInWithMixedCopy_eq_peerCopy_of_noLC ctx layout (Nested.resume p r) g hnr]

/-- **Agreement with `PeerCopyCut` (`Unroll`, default CTA libraries):**
on any `PeerCopyCut`-only cursor, `Unroll.programWithMixedCopy ctx layout` agrees identically
with `Unroll.programWithPeerCopy ctx layout`. -/
theorem programWithMixedCopy_eq_peerCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout).segment (.ok p) =
        (programWithPeerCopy ctx layout).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout).next (.ok p) σ =
        (programWithPeerCopy ctx layout).next (.ok p) σ :=
  programWithMixedCopy_eq_peerCopy_lib ctx layout
    (fun _ hm => localLibraryWithMixedCopy_eq_libraryAt_nonCopy _ _ _ hm) h

end Unroll

namespace Nested

/-- **Agreement with `PeerCopyCut` (per-thread launch):**
on any `PeerCopyCut`-only body, `Nested.threadLaunchAtWithMixedCopy` has the exact same `start`
as `Nested.threadLaunchAtWithPeerCopy`, and agrees identically (`segment` and `next`) for every
actor at every `PeerCopyCut`-only cursor. -/
theorem threadLaunchAtWithMixedCopy_eq_peerCopy (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    {body : List Statement} (signals : List Name) (floats : Option Expr.Floats := none)
    (hbody : Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt body = Bool.false) :
    (threadLaunchAtWithMixedCopy plan env σ threads body signals floats).start =
        (threadLaunchAtWithPeerCopy plan env σ threads body signals floats).start ∧
      ∀ actor pc,
        (∀ p, pc = .ok p →
          Macro.anyNestedList MixedCopyDispatch.isLocalNormalCopyStmt p.todo = Bool.false) →
        ((threadLaunchAtWithMixedCopy plan env σ threads body signals floats).program actor).segment pc =
          ((threadLaunchAtWithPeerCopy plan env σ threads body signals floats).program actor).segment pc ∧
        ∀ s, ((threadLaunchAtWithMixedCopy plan env σ threads body signals floats).program actor).next pc s =
          ((threadLaunchAtWithPeerCopy plan env σ threads body signals floats).program actor).next pc s := by
  have hnorm : LocalNormalCopy.normalizeLocalNormalCopyBody body = body :=
    normalizeBody_of_noLC body hbody
  refine ⟨?_, fun actor pc hpc => ?_⟩
  · funext actor
    show (match ThreadReturn.uniformCheck (LocalNormalCopy.normalizeLocalNormalCopyBody body) with
      | .error e => (threads actor).map fun _ => Except.error e
      | .ok () => (threads actor).map fun (a : ScaleArgs) =>
          if actor = a.threadAgent then
            generatedStart a σ (LocalNormalCopy.normalizeLocalNormalCopyBody body) signals floats
          else Except.error "TileScale thread identity mismatch") = _
    rw [hnorm]
    rfl
  · simp only [threadLaunchAtWithMixedCopy, threadLaunchAtWithPeerCopy, threadLaunchAtWith,
      Unroll.threadLaunchLibWith]
    cases hth : threads actor with
    | none => exact ⟨rfl, fun _ => rfl⟩
    | some a =>
      simp only
      split
      · cases pc with
        | error e => exact ⟨rfl, fun _ => rfl⟩
        | ok p =>
          exact Unroll.programWithMixedCopy_eq_peerCopy_lib a.worker a.signalRegion
            (fun _ hm => threadLibraryWithMixedCopy_eq_threadLibraryAt_nonCopy _ _ _ _ hm)
            (hpc p rfl)
      · exact ⟨rfl, fun _ => rfl⟩

end Nested

/-! ### Part 2: Agreement with `LocalNormalCopy` on `LocalNormalCopy`-Only Bodies -/

section NoRemotePeerCopyHelpers

private abbrev noRPC (l : List Statement) : Prop :=
  Macro.anyNestedList MixedCopyDispatch.isRemotePeerCopyStmt l = Bool.false

private abbrev noPeerCopyOnly (l : List Statement) : Prop :=
  Macro.anyNestedList PeerCopyCut.isPeerCopy l = Bool.false

private theorem noRPC_cons {s : Statement} {ss : List Statement} :
    noRPC (s :: ss) ↔
      Macro.anyNested MixedCopyDispatch.isRemotePeerCopyStmt s = Bool.false ∧ noRPC ss := by
  simp [noRPC, Macro.anyNestedList]

private theorem noRPC_self {s : Statement}
    (h : Macro.anyNested MixedCopyDispatch.isRemotePeerCopyStmt s = Bool.false) :
    MixedCopyDispatch.isRemotePeerCopyStmt s = Bool.false := by
  cases s <;> simp_all [Macro.anyNested]

private theorem noRPC_dropWhile (q : Statement → Bool) :
    ∀ {l : List Statement}, noRPC l → noRPC (l.dropWhile q)
  | [], _ => rfl
  | s :: ss, h => by
    by_cases hq : q s = Bool.true
    · rw [List.dropWhile_cons_of_pos hq]
      exact noRPC_dropWhile q (noRPC_cons.mp h).2
    · rw [List.dropWhile_cons_of_neg hq]
      exact h

private theorem dropWhile_head_false {α : Type} {p : α → Bool} {l : List α} {x : α} {xs : List α}
    (h : l.dropWhile p = x :: xs) : p x = Bool.false := by
  induction l with
  | nil => cases h
  | cons a tl ih =>
    cases ha : p a with
    | «true» =>
      rw [List.dropWhile_cons_of_pos ha] at h
      exact ih h
    | «false» =>
      rw [List.dropWhile_cons_of_neg (by simp [ha])] at h
      cases h
      exact ha

private theorem noPeerCopyOnly_nil : noPeerCopyOnly [] := rfl

private theorem noPeerCopyOnly_cons {s : Statement} {ss : List Statement} :
    noPeerCopyOnly (s :: ss) ↔
      Macro.anyNested PeerCopyCut.isPeerCopy s = Bool.false ∧ noPeerCopyOnly ss := by
  simp [noPeerCopyOnly, Macro.anyNestedList]

private theorem noPeerCopyOnly_append {a b : List Statement} :
    noPeerCopyOnly (a ++ b) ↔ noPeerCopyOnly a ∧ noPeerCopyOnly b := by
  induction a with
  | nil => exact ⟨fun h => ⟨noPeerCopyOnly_nil, h⟩, fun h => h.2⟩
  | cons s ss ih => simp [noPeerCopyOnly_cons, ih, and_assoc]

private theorem noPeerCopyOnly_self {s : Statement}
    (h : Macro.anyNested PeerCopyCut.isPeerCopy s = Bool.false) :
    PeerCopyCut.isPeerCopy s = Bool.false := by
  cases s <;> simp_all [Macro.anyNested]

private theorem noPeerCopyOnly_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested PeerCopyCut.isPeerCopy (.branch c yes no) = Bool.false) :
    noPeerCopyOnly yes ∧ noPeerCopyOnly no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

private theorem noPeerCopyOnly_loop {bs : List Name} {it : Name} {args : List Argument}
    {body : List Statement}
    (h : Macro.anyNested PeerCopyCut.isPeerCopy (.loop bs it args body) = Bool.false) :
    noPeerCopyOnly body := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact h.2

private theorem noPeerCopyOnly_dropWhile (q : Statement → Bool) :
    ∀ {l : List Statement}, noPeerCopyOnly l → noPeerCopyOnly (l.dropWhile q)
  | [], _ => rfl
  | s :: ss, h => by
    by_cases hq : q s = Bool.true
    · rw [List.dropWhile_cons_of_pos hq]
      exact noPeerCopyOnly_dropWhile q (noPeerCopyOnly_cons.mp h).2
    · rw [List.dropWhile_cons_of_neg hq]
      exact h

private theorem noPeerCopyOnly_of_replayable :
    ∀ {Rb : List Statement}, Rb.all Unroll.replayable = Bool.true → noPeerCopyOnly Rb
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine noPeerCopyOnly_cons.mpr ⟨?_, noPeerCopyOnly_of_replayable h.2⟩
    cases s with
    | assign p v =>
      cases p with
      | «variable» _ => rfl
      | _ => simp [Unroll.replayable] at h
    | _ => simp [Unroll.replayable] at h

private theorem noPeerCopyOnly_unit (i : Name) (v : Nat) {B : List Statement}
    (h : noPeerCopyOnly B) :
    Macro.anyNested PeerCopyCut.isPeerCopy (Unroll.unit i v B) = Bool.false := by
  simpa [Unroll.unit, Macro.anyNested, PeerCopyCut.isPeerCopy] using h

private theorem noPeerCopyOnly_units (i : Name) {B : List Statement} (h : noPeerCopyOnly B) :
    ∀ vs : List Nat, noPeerCopyOnly (Unroll.units i B vs)
  | [] => rfl
  | v :: vs => noPeerCopyOnly_cons.mpr ⟨noPeerCopyOnly_unit i v h, noPeerCopyOnly_units i h vs⟩

private theorem stripLocalPeArgs_idempotent (args : List Argument) :
    LocalNormalCopy.stripLocalPeArgs (LocalNormalCopy.stripLocalPeArgs args) =
      LocalNormalCopy.stripLocalPeArgs args := by
  unfold LocalNormalCopy.stripLocalPeArgs
  rw [List.filter_filter]
  congr 1
  funext a
  cases a <;> simp

mutual
private theorem normalizeStmt_idempotent :
    ∀ s : Statement,
      LocalNormalCopy.normalizeLocalNormalCopyStmt (LocalNormalCopy.normalizeLocalNormalCopyStmt s) =
        LocalNormalCopy.normalizeLocalNormalCopyStmt s
  | .invoke fn args => by
    by_cases hfn : fn = `T.copy
    · subst hfn
      cases hl : LocalNormalCopy.isLocalNormalCopyArgs args with
      | «false» =>
        simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, hl]
      | «true» =>
        simp only [LocalNormalCopy.normalizeLocalNormalCopyStmt, beq_self_eq_true, Bool.true_and,
          hl, ↓reduceIte]
        cases LocalNormalCopy.isLocalNormalCopyArgs (LocalNormalCopy.stripLocalPeArgs args) with
        | «false» => rfl
        | «true» =>
          simp only [↓reduceIte]
          rw [stripLocalPeArgs_idempotent]
    · have hne : (fn == `T.copy) = Bool.false := beq_eq_false_iff_ne.2 hfn
      simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, hne]
  | .branch c yes no => by
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt,
      normalizeBody_idempotent yes, normalizeBody_idempotent no]
  | .loop bs it args body => by
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_idempotent body]
  | .kernel g bs body => by
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_idempotent body]
  | .role n body => by
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_idempotent body]
  | .whileLoop c body => by
    simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, normalizeBody_idempotent body]
  | .assign _ _ | .annotate _ _ _ | .update _ _ _ | .ret _
  | .assertStatic _ _ | .breakLoop | .continueLoop => rfl

private theorem normalizeBody_idempotent :
    ∀ ss : List Statement,
      LocalNormalCopy.normalizeLocalNormalCopyBody (LocalNormalCopy.normalizeLocalNormalCopyBody ss) =
        LocalNormalCopy.normalizeLocalNormalCopyBody ss
  | [] => rfl
  | s :: ss => by
    simp [LocalNormalCopy.normalizeLocalNormalCopyBody,
      normalizeStmt_idempotent s, normalizeBody_idempotent ss]
end

/-- `LocalNormalCopy.normalizeLocalNormalCopyBody` is idempotent on every statement list. -/
theorem MixedCopyDispatch.normalizeLocalNormalCopyBody_idempotent (ss : List Statement) :
    LocalNormalCopy.normalizeLocalNormalCopyBody (LocalNormalCopy.normalizeLocalNormalCopyBody ss) =
      LocalNormalCopy.normalizeLocalNormalCopyBody ss :=
  normalizeBody_idempotent ss

mutual
private theorem normalizeStmt_noPeerCopy :
    ∀ s : Statement, Macro.anyNested MixedCopyDispatch.isRemotePeerCopyStmt s = Bool.false →
      Macro.anyNested PeerCopyCut.isPeerCopy (LocalNormalCopy.normalizeLocalNormalCopyStmt s) =
        Bool.false
  | .invoke fn args, h => by
    by_cases hfn : fn = `T.copy
    · subst hfn
      have hr : MixedCopyDispatch.isRemotePeerCopyArgs args = Bool.false := noRPC_self h
      simp only [LocalNormalCopy.normalizeLocalNormalCopyStmt, beq_self_eq_true, Bool.true_and]
      cases hl : LocalNormalCopy.isLocalNormalCopyArgs args with
      | «true» =>
        simp only [↓reduceIte, Macro.anyNested, PeerCopyCut.isPeerCopy]
        exact LocalNormalCopy.hasPeKeyword_stripLocalPeArgs args
      | «false» =>
        have hpc : PeerCopyCut.isPeerCopyArgs args = Bool.false := by
          simp only [MixedCopyDispatch.isRemotePeerCopyArgs, hl, Bool.not_false, Bool.and_true] at hr
          exact hr
        simp [Macro.anyNested, PeerCopyCut.isPeerCopy, hpc]
    · have hne : (fn == `T.copy) = Bool.false := beq_eq_false_iff_ne.2 hfn
      simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, hne, Macro.anyNested,
        PeerCopyCut.isPeerCopy, hfn]
  | .branch c yes no, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [LocalNormalCopy.normalizeLocalNormalCopyStmt, Macro.anyNested,
      normalizeBody_noPeerCopy yes h.1.2, normalizeBody_noPeerCopy no h.2]
    rfl
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [LocalNormalCopy.normalizeLocalNormalCopyStmt, Macro.anyNested,
      normalizeBody_noPeerCopy body h.2]
    rfl
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [LocalNormalCopy.normalizeLocalNormalCopyStmt, Macro.anyNested,
      normalizeBody_noPeerCopy body h.2]
    rfl
  | .role n body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [LocalNormalCopy.normalizeLocalNormalCopyStmt, Macro.anyNested,
      normalizeBody_noPeerCopy body h.2]
    rfl
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [LocalNormalCopy.normalizeLocalNormalCopyStmt, Macro.anyNested,
      normalizeBody_noPeerCopy body h.2]
    rfl
  | .assign _ _, _ | .annotate _ _ _, _ | .update _ _ _, _ | .ret _, _
  | .assertStatic _ _, _ | .breakLoop, _ | .continueLoop, _ => rfl

private theorem normalizeBody_noPeerCopy :
    ∀ ss : List Statement, noRPC ss →
      noPeerCopyOnly (LocalNormalCopy.normalizeLocalNormalCopyBody ss)
  | [], _ => rfl
  | s :: ss, h => by
    obtain ⟨hs, hss⟩ := noRPC_cons.mp h
    exact noPeerCopyOnly_cons.mpr ⟨normalizeStmt_noPeerCopy s hs, normalizeBody_noPeerCopy ss hss⟩
end

/-- Normalizing a `LocalNormalCopy`-only body eliminates every `src_pe`/`dst_pe` keyword from
every `T.copy` call at any depth. -/
theorem MixedCopyDispatch.normalizeLocalNormalCopyBody_noPeerCopy {ss : List Statement}
    (h : Macro.anyNestedList MixedCopyDispatch.isRemotePeerCopyStmt ss = Bool.false) :
    Macro.anyNestedList PeerCopyCut.isPeerCopy (LocalNormalCopy.normalizeLocalNormalCopyBody ss) =
      Bool.false :=
  normalizeBody_noPeerCopy ss h

end NoRemotePeerCopyHelpers

namespace Cursor

/-- On any cut site (`siteWithMixedCopy = true`) that is not a remote peer `T.copy`,
`resolveCutWithMixedCopy` and frozen `Cursor.resolveCut` have the exact same `.toOption` result
(agreeing identically on every non-`T.atomic_add` site, and both failing closed on `T.atomic_add`). -/
theorem resolveCutWithMixedCopy_toOption_eq_resolveCut_of_site (q : Cursor)
    {signals : List Name} {s : Statement} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hno : MixedCopyDispatch.isRemotePeerCopyStmt s = Bool.false)
    (hsite : siteWithMixedCopy signals s = Bool.true) :
    (q.resolveCutWithMixedCopy s a layout).toOption = (q.resolveCut s a layout).toOption := by
  cases s with
  | invoke fn args =>
    by_cases hcopy : fn = `T.copy
    · subst hcopy
      have hloc : MixedCopyDispatch.isLocalNormalCopyStmt (.invoke `T.copy args) = Bool.true := by
        rcases MixedCopyDispatch.mixedCopy_partition_copy args with ⟨hr, _⟩ | ⟨_, hl⟩
        · rw [hno] at hr; cases hr
        · exact hl
      have hfalse := siteWithMixedCopy_localNormalCopy signals hloc
      rw [hfalse] at hsite; cases hsite
    · by_cases hatom : fn = `T.atomic_add
      · subst hatom; rfl
      · simp [resolveCutWithMixedCopy, hcopy, hatom]
  | assign lhs rhs =>
    cases rhs with
    | call fn args =>
      by_cases hatom : fn = `T.atomic_add
      · subst hatom; rfl
      · simp [resolveCutWithMixedCopy, hatom]
    | _ => rfl
  | _ => rfl

private theorem resolveCutWithMixedCopy_toOption_eq_resolveCut_of_cursorSite (q : Cursor)
    {signals : List Name} {s : Statement} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hno : PeerCopyCut.isPeerCopy s = Bool.false)
    (hsite : site signals s = Bool.true) :
    (q.resolveCutWithMixedCopy s a layout).toOption = (q.resolveCut s a layout).toOption := by
  cases s with
  | invoke fn args =>
    by_cases hcopy : fn = `T.copy
    · subst hcopy
      have hfalse : site signals (.invoke `T.copy args) = Bool.false := hno
      rw [hfalse] at hsite; cases hsite
    · by_cases hatom : fn = `T.atomic_add
      · subst hatom; rfl
      · simp [resolveCutWithMixedCopy, hcopy, hatom]
  | assign lhs rhs =>
    cases rhs with
    | call fn args =>
      by_cases hatom : fn = `T.atomic_add
      · subst hatom; rfl
      · simp [resolveCutWithMixedCopy, hatom]
    | _ => rfl
  | _ => rfl

/-- On any `LocalNormalCopy`-only cursor (no remote peer `T.copy` at any depth),
`cutAfterWithMixedCopy` and `LocalNormalCopy.cursorCutAfter` have the exact same `.toOption` result. -/
theorem cutAfterWithMixedCopy_toOption_eq_localNormalCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isRemotePeerCopyStmt p.todo = Bool.false)
    (f : Expr.Frame) :
    (cutAfterWithMixedCopy ctx p layout f).toOption =
      (LocalNormalCopy.cursorCutAfter ctx p layout f).toOption := by
  unfold cutAfterWithMixedCopy LocalNormalCopy.cursorCutAfter
  change (match p.terminal, restWithMixedCopy p with
    | none, [] => Except.ok Next.finish
    | none, s :: ss => (start f ss p.signals).resolveCutWithMixedCopy s ctx.agent layout
    | some _, _ :: _ => .error "terminal actions require a local prefix"
    | some resolve, [] => do
      let ops ← resolve { f with memory := .single default }
      return emitActions ctx.agent ops).toOption =
    (match p.terminal, restWithMixedCopy p with
    | none, [] => Except.ok Next.finish
    | none, s :: ss => (start f ss p.signals).resolveCut s ctx.agent layout
    | some _, _ :: _ => .error "terminal actions require a local prefix"
    | some resolve, [] => do
      let ops ← resolve { f with memory := .single default }
      return emitActions ctx.agent ops).toOption
  cases p.terminal with
  | some _ => cases restWithMixedCopy p <;> rfl
  | none =>
    cases hr : restWithMixedCopy p with
    | nil => rfl
    | cons s ss =>
      have hsite : siteWithMixedCopy p.signals s = Bool.true := by
        have hf := dropWhile_head_false hr
        simpa using hf
      have hno : noRPC (restWithMixedCopy p) := noRPC_dropWhile _ h
      rw [hr] at hno
      exact resolveCutWithMixedCopy_toOption_eq_resolveCut_of_site _ ctx.agent layout
        (noRPC_self (noRPC_cons.mp hno).1) hsite

/-- **Agreement with `LocalNormalCopy` (`Cursor`, arbitrary library `lib`):**
on any `LocalNormalCopy`-only cursor (un-normalized, including plain `T.copy` and literal `-1`
`src_pe`/`dst_pe`), `Cursor.programWithMixedCopy` agrees identically (`segment` and `next`)
with `LocalNormalCopy.cursorProgram`. -/
theorem programWithMixedCopy_eq_localNormalCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := localLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isRemotePeerCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout lib).segment (.ok p) =
        (LocalNormalCopy.cursorProgram ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWithMixedCopy ctx layout lib).next (.ok p) σ =
        (LocalNormalCopy.cursorProgram ctx layout lib).next (.ok p) σ := by
  have heff : effectWithMixedCopy ctx p lib = LocalNormalCopy.cursorEffect ctx p lib := rfl
  have hcut : ∀ f, (cutAfterWithMixedCopy ctx p layout f).toOption =
      (LocalNormalCopy.cursorCutAfter ctx p layout f).toOption :=
    cutAfterWithMixedCopy_toOption_eq_localNormalCopy ctx layout h
  refine ⟨?_, fun σ => ?_⟩
  · show (checkedEffectWithMixedCopy ctx p layout lib).segment ctx (p.frame (.single default)) =
      (LocalNormalCopy.cursorCheckedEffect ctx p layout lib).segment ctx (p.frame (.single default))
    unfold Fx.segment
    congr 1
    · funext σ
      dsimp only
      refine congrArg (Option.map Expr.Frame.memory) ?_
      change ((effectWithMixedCopy ctx p lib).run (p.frame σ) >>= fun g =>
          cutAfterWithMixedCopy ctx p layout g >>= fun _ => Except.ok g).toOption =
        ((LocalNormalCopy.cursorEffect ctx p lib).run (p.frame σ) >>= fun g =>
          LocalNormalCopy.cursorCutAfter ctx p layout g >>= fun _ => Except.ok g).toOption
      rw [heff]
      exact except_bind_toOption_congr rfl fun g _ =>
        except_bind_toOption_congr (hcut g) fun _ _ => rfl
    · funext σ
      simp only [checkedEffectWithMixedCopy, LocalNormalCopy.cursorCheckedEffect, Fx.seq, Fx.cond,
        Fx.ok, heff]
      cases (LocalNormalCopy.cursorEffect ctx p lib).run { p.frame (.single default) with memory := σ } with
      | error _ => rfl
      | ok g =>
        dsimp only
        cases cutAfterWithMixedCopy ctx p layout g <;>
          cases LocalNormalCopy.cursorCutAfter ctx p layout g <;> simp
    · funext σ
      simp only [checkedEffectWithMixedCopy, LocalNormalCopy.cursorCheckedEffect, Fx.seq, Fx.cond,
        Fx.ok, heff]
      cases (LocalNormalCopy.cursorEffect ctx p lib).run { p.frame (.single default) with memory := σ } with
      | error _ => rfl
      | ok g =>
        dsimp only
        cases cutAfterWithMixedCopy ctx p layout g <;>
          cases LocalNormalCopy.cursorCutAfter ctx p layout g <;> simp
  · show ((effectWithMixedCopy ctx p lib).run (p.frame σ) >>=
        cutAfterWithMixedCopy ctx p layout).toOption.getD .finish =
      ((LocalNormalCopy.cursorEffect ctx p lib).run (p.frame σ) >>=
        LocalNormalCopy.cursorCutAfter ctx p layout).toOption.getD .finish
    rw [heff]
    have hbind := except_bind_toOption_congr (x₁ := (LocalNormalCopy.cursorEffect ctx p lib).run (p.frame σ))
      (x₂ := (LocalNormalCopy.cursorEffect ctx p lib).run (p.frame σ)) rfl (fun g _ => hcut g)
    rw [hbind]

end Cursor

namespace Nested

private theorem cutAfterWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (q : Cursor)
    (hq : noPeerCopyOnly q.todo) (f : Expr.Frame) :
    (q.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout f).toOption =
      (q.cutAfterWith Cursor.resolveCut ctx layout f).toOption := by
  unfold Cursor.cutAfterWith
  cases q.terminal with
  | some _ => cases q.rest <;> rfl
  | none =>
    cases hr : q.rest with
    | nil => rfl
    | cons s ss =>
      have hsite : Cursor.site q.signals s = Bool.true := Cursor.rest_head hr
      have hno : noPeerCopyOnly q.rest := noPeerCopyOnly_dropWhile _ hq
      rw [hr] at hno
      exact Cursor.resolveCutWithMixedCopy_toOption_eq_resolveCut_of_cursorSite _ ctx.agent layout
        (noPeerCopyOnly_self (noPeerCopyOnly_cons.mp hno).1) hsite

private theorem checkWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {r : List Statement}
    (hr : noPeerCopyOnly r) (f : Expr.Frame) :
    (checkWith Cursor.resolveCutWithMixedCopy ctx layout p r f).toOption =
      (checkWith Cursor.resolveCut ctx layout p r f).toOption :=
  except_map_toOption_congr
    (cutAfterWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout (resume p r) hr f)

private theorem walkL_walkEq_resolveCut_of_noPCOnly (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K₁ K₂, noPeerCopyOnly l → noPeerCopyOnly after → WalkEq K₁ K₂ →
      WalkEq
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) l after K₁ lib)
        (walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) l after K₂ lib) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noPeerCopyOnly_cons.mp hl
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K₁ K₂ hss ha hK
    have hcons : noPeerCopyOnly (s :: (ss ++ after)) :=
      noPeerCopyOnly_cons.mpr ⟨hs, noPeerCopyOnly_append.mpr ⟨hss, ha⟩⟩
    have hchk := checkWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout p hcons
    show WalkEq
      (walkS ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) ss after K₁ lib) lib)
      (walkS ctx p.signals (checkWith Cursor.resolveCut ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) ss after K₂ lib) lib)
    cases s with
    | branch c yes no =>
      simp only [walkS]
      split
      · exact walkEq_leaf hchk
      · split
        · refine walkEq_cond (Expr.eval · c) (Expr.evalReads · c) fun v _ => ?_
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noPeerCopyOnly_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hno (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hK'
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hyes (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hK'
          | _ => exact walkEq_refl _
        · exact walkEq_seq _ hK'
    | _ =>
      simp only [walkS, plain]
      split
      · exact walkEq_leaf hchk
      · split
        · exact walkEq_refl _
        · exact walkEq_seq _ hK'

private theorem walkL_noPCOnly_out (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K, noPeerCopyOnly l → noPeerCopyOnly after →
      (∀ f g r, K.run f = .ok (g, r) → noPeerCopyOnly r) →
      ∀ f g r, (walkL ctx p.signals (checkWith res ctx layout p) l after K lib).run f = .ok (g, r) →
        noPeerCopyOnly r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noPeerCopyOnly_cons.mp hl
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K hss ha hK
    have hcons : noPeerCopyOnly (s :: (ss ++ after)) :=
      noPeerCopyOnly_cons.mpr ⟨hs, noPeerCopyOnly_append.mpr ⟨hss, ha⟩⟩
    change (walkS ctx p.signals (checkWith res ctx layout p) s (ss ++ after)
      (walkL ctx p.signals (checkWith res ctx layout p) ss after K lib) lib).run f = .ok (g, r) at hrun
    cases s with
    | branch c yes no =>
      simp only [walkS] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · obtain ⟨v, -, hrun⟩ := Expr.bind_ok hrun
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noPeerCopyOnly_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hno (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hK' f g r hrun
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hyes (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hK' f g r hrun
          | _ => cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun
    | _ =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun

private theorem flatWith_walkEq_resolveCut_of_noPCOnly (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library)
    (hp : noPeerCopyOnly p.todo) :
    WalkEq (flatWith Cursor.resolveCutWithMixedCopy ctx layout p lib)
      (flatWith Cursor.resolveCut ctx layout p lib) := by
  have hcut := cutAfterWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout p hp
  refine ⟨fun f => ?_, fun f => ?_, fun f => ?_⟩
  · unfold flatWith Cursor.checkedEffectWith Fx.seq Fx.cond Fx.ok
    refine except_map_toOption_congr (except_bind_toOption_congr rfl fun g _ =>
      except_bind_toOption_congr (hcut g) fun _ _ => rfl)
  · simp only [flatWith, Cursor.checkedEffectWith, Fx.seq, Fx.cond, Fx.ok]
    cases (p.effect ctx lib).run f with
    | error _ => rfl
    | ok g =>
      dsimp only
      cases p.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout g <;>
        cases p.cutAfterWith Cursor.resolveCut ctx layout g <;> simp
  · simp only [flatWith, Cursor.checkedEffectWith, Fx.seq, Fx.cond, Fx.ok]
    cases (p.effect ctx lib).run f with
    | error _ => rfl
    | ok g =>
      dsimp only
      cases p.cutAfterWith Cursor.resolveCutWithMixedCopy ctx layout g <;>
        cases p.cutAfterWith Cursor.resolveCut ctx layout g <;> simp

/-- **Agreement with `LocalNormalCopy` (`Nested`, arbitrary library `lib`):**
on any `LocalNormalCopy`-only cursor `p`, `Nested.programWithMixedCopy ctx layout lib` at `.ok p`
agrees identically (`segment` and `next`) with `Nested.program ctx layout lib` at
`.ok (LocalNormalCopy.normalizeCursor p)`. -/
theorem programWithMixedCopy_eq_localNormalCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Cursor.localLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding)
    {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isRemotePeerCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout lib).segment (.ok p) =
        (Nested.program ctx layout lib).segment (.ok (LocalNormalCopy.normalizeCursor p)) ∧
      ∀ σ, (programWithMixedCopy ctx layout lib).next (.ok p) σ =
        (Nested.program ctx layout lib).next (.ok (LocalNormalCopy.normalizeCursor p)) σ := by
  let q := LocalNormalCopy.normalizeCursor p
  have hq : noPeerCopyOnly q.todo := normalizeBody_noPeerCopy p.todo h
  have hwalk : WalkEq (walkWith Cursor.resolveCutWithMixedCopy ctx layout q lib)
      (walkWith Cursor.resolveCut ctx layout q lib) := by
    unfold walkWith
    split
    · refine walkEq_seq _ (walkL_walkEq_resolveCut_of_noPCOnly ctx layout q lib q.todo [] _ _ hq
        noPeerCopyOnly_nil (walkEq_leaf
          (checkWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout q noPeerCopyOnly_nil)))
    · exact flatWith_walkEq_resolveCut_of_noPCOnly ctx layout q lib hq
  have hresNo : ∀ f g r, (walkWith Cursor.resolveCutWithMixedCopy ctx layout q lib).run f =
      .ok (g, r) → noPeerCopyOnly r := by
    intro f g r hr
    unfold walkWith at hr
    split at hr
    · obtain ⟨g₁, -, hr⟩ := Expr.bind_ok hr
      exact walkL_noPCOnly_out Cursor.resolveCutWithMixedCopy ctx layout q lib q.todo [] _ hq
        noPeerCopyOnly_nil (fun f g r hleaf => by
          obtain ⟨_, _, hpair⟩ := Walk.map_ok hleaf
          obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
          exact noPeerCopyOnly_nil) g₁ g r hr
    · obtain ⟨g₀, -, hpair⟩ := Walk.map_ok hr
      obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
      exact noPeerCopyOnly_dropWhile _ hq
  rw [← programWith_resolveCut ctx layout lib]
  refine ⟨walkEq_segment ctx (q.frame (.single default)) hwalk, fun σ => ?_⟩
  exact walkEq_next q hwalk (fun f g r hr =>
    cutAfterWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout (resume q r)
      (hresNo f g r hr) g) σ

end Nested

namespace Unroll

private theorem cutInWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (h : noPeerCopyOnly p.todo) :
    (cutInWith Cursor.resolveCutWithMixedCopy ctx layout p f).toOption =
      (cutInWith Cursor.resolveCut ctx layout p f).toOption := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWith, cutInWith]
  cases hterm : p.terminal with
  | some _ =>
    exact Nested.cutAfterWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout p h f
  | none =>
    cases htodo : p.todo with
    | nil =>
      exact Nested.cutAfterWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout p h f
    | cons s ss =>
      dsimp only
      cases hu : unitHead? p.signals s with
      | none =>
        exact Nested.cutAfterWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout p h f
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hbody : noPeerCopyOnly (Rb ++ t :: S) := by
          have hs0 : Macro.anyNested PeerCopyCut.isPeerCopy s = Bool.false := by
            rw [htodo] at h; exact (noPeerCopyOnly_cons.mp h).1
          rw [hspec.1] at hs0
          exact noPeerCopyOnly_loop hs0
        have htS : noPeerCopyOnly (t :: S) := (noPeerCopyOnly_append.mp hbody).2
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, ↓reduceIte]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            cases ht : (unitHead? p.signals t).isSome with
            | «true» =>
              simp only [↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_mc Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              exact except_map_toOption_congr (ih _ hlt (Cursor.start g (t :: S) p.signals) g htS rfl)
            | «false» =>
              simp only [Bool.false_eq_true, ↓reduceIte]
              have hsite : Cursor.site p.signals t = Bool.true := unitHead_inner_site hu ht
              have ht0 : PeerCopyCut.isPeerCopy t = Bool.false :=
                noPeerCopyOnly_self (noPeerCopyOnly_cons.mp htS).1
              exact except_map_toOption_congr
                (Cursor.resolveCutWithMixedCopy_toOption_eq_resolveCut_of_cursorSite _ ctx.agent
                  layout ht0 hsite)

private theorem checkWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {r : List Statement}
    (hr : noPeerCopyOnly r) (f : Expr.Frame) :
    (checkWith Cursor.resolveCutWithMixedCopy ctx layout p r f).toOption =
      (checkWith Cursor.resolveCut ctx layout p r f).toOption :=
  except_map_toOption_congr
    (cutInWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout (Nested.resume p r) f hr)

private theorem dynK_noPCOnly_out (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (i : Name) (B : List Statement) (Wb : Walk) (after : List Statement) (K : Walk)
    (hB : noPeerCopyOnly B) (ha : noPeerCopyOnly after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → noPeerCopyOnly r)
    (hK : ∀ f g r, K.run f = .ok (g, r) → noPeerCopyOnly r) :
    ∀ vs f g r, (dynK ctx p.signals (checkWith res ctx layout p) i B Wb after K vs).run f = .ok (g, r) →
      noPeerCopyOnly r
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, hr₁, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynK_noPCOnly_out res ctx layout p i B Wb after K hB ha hWb hK vs
        { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterCont] at h
      split at h
      · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨_, _, hpair⟩ := Walk.map_ok h
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hB'
        have htS : noPeerCopyOnly (t :: S) := hWb _ _ _ hr₁
        have hB'no : noPeerCopyOnly (Rb ++ t :: S) :=
          noPeerCopyOnly_append.mpr ⟨noPeerCopyOnly_of_replayable hR, htS⟩
        exact noPeerCopyOnly_cons.mpr
          ⟨noPeerCopyOnly_unit i v hB'no, noPeerCopyOnly_append.mpr ⟨noPeerCopyOnly_units i hB vs, ha⟩⟩
      · cases h

private theorem walkL_noPCOnly_out (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K, noPeerCopyOnly l → noPeerCopyOnly after →
      (∀ f g r, K.run f = .ok (g, r) → noPeerCopyOnly r) →
      ∀ f g r,
        (walkL ctx p.signals (checkWith res ctx layout p) l after K lib).run f = .ok (g, r) →
          noPeerCopyOnly r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noPeerCopyOnly_cons.mp hl
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K hss ha hK
    have hcons : noPeerCopyOnly (s :: (ss ++ after)) :=
      noPeerCopyOnly_cons.mpr ⟨hs, noPeerCopyOnly_append.mpr ⟨hss, ha⟩⟩
    change (walkS ctx p.signals (checkWith res ctx layout p) s (ss ++ after)
      (walkL ctx p.signals (checkWith res ctx layout p) ss after K lib) lib).run f = .ok (g, r) at hrun
    cases s with
    | branch c yes no =>
      simp only [walkS] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · obtain ⟨v, -, hrun⟩ := Expr.bind_ok hrun
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noPeerCopyOnly_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ hno (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hK' f g r hrun
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ hyes (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hK' f g r hrun
          | _ => cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact hK' g₁ g r hrun
    | loop bs it args body =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · rename_i l' i' B' hdyn
          obtain rfl : body = B' := (dynamicCells_body_mc hdyn).symm
          obtain ⟨vs, -, hrun⟩ := Expr.bind_ok hrun
          have hBno : noPeerCopyOnly body := noPeerCopyOnly_loop hs
          have hWb := ih (sizeOf body)
            (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
            body rfl [] (.leaf (checkWith res ctx layout p []) []) hBno noPeerCopyOnly_nil
            (fun f g r hl' => by
              obtain ⟨_, _, hp⟩ := Walk.map_ok hl'
              obtain ⟨-, rfl⟩ := Prod.mk.inj hp
              exact noPeerCopyOnly_nil)
          exact dynK_noPCOnly_out res ctx layout p i' body _ (ss ++ after) _ hBno
            (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hWb hK' vs f g r hrun
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact hK' g₁ g r hrun
    | _ =>
      simp only [walkS, plain] at hrun
      split at hrun
      · obtain ⟨_, _, hpair⟩ := Walk.map_ok hrun
        obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
        exact hcons
      · split at hrun
        · rename_i hdyn; simp [dynamicCells?] at hdyn
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact hK' g₁ g r hrun

private theorem dynK_walkEq_resolveCut_of_noPCOnly (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (i : Name) (B : List Statement) {Wb₁ Wb₂ : Walk} (after : List Statement) {K₁ K₂ : Walk}
    (hB : noPeerCopyOnly B) (ha : noPeerCopyOnly after)
    (hWb : WalkEq Wb₁ Wb₂) (hK : WalkEq K₁ K₂)
    (hWbOut : ∀ f g r, Wb₁.run f = .ok (g, r) → noPeerCopyOnly r) :
    ∀ vs,
      WalkEq
        (dynK ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) i B Wb₁ after K₁ vs)
        (dynK ctx p.signals (checkWith Cursor.resolveCut ctx layout p) i B Wb₂ after K₂ vs)
  | [] => hK
  | v :: vs => by
    have ih := dynK_walkEq_resolveCut_of_noPCOnly ctx layout p i B after hB ha hWb hK hWbOut vs
    refine walkEq_scopeW i v hWb fun g r hgr => ?_
    obtain ⟨f0, hf0⟩ := hgr
    have hr : noPeerCopyOnly r := hWbOut f0 g r hf0
    cases r with
    | nil => exact ih
    | cons t S =>
      simp only [iterCont]
      split
      · refine walkEq_cond (fun h => scopeStop ctx i v h g (t :: S)) (fun _ => ∅) fun B' hB' => ?_
        obtain ⟨h0, hh0⟩ := hB'
        obtain ⟨Rb, _, rfl, hR, -⟩ := scopeStop_spec hh0
        have hno : noPeerCopyOnly (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
          noPeerCopyOnly_cons.mpr
            ⟨noPeerCopyOnly_unit i v (noPeerCopyOnly_append.mpr ⟨noPeerCopyOnly_of_replayable hR, hr⟩),
              noPeerCopyOnly_append.mpr ⟨noPeerCopyOnly_units i hB vs, ha⟩⟩
        exact walkEq_leaf (checkWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout p hno)
      · exact walkEq_refl _

private theorem walkL_walkEq_resolveCut_of_noPCOnly (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (lib : Ops.Library) :
    ∀ l after K₁ K₂, noPeerCopyOnly l → noPeerCopyOnly after → WalkEq K₁ K₂ →
      WalkEq
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) l after K₁ lib)
        (walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) l after K₂ lib) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    obtain ⟨hs, hss⟩ := noPeerCopyOnly_cons.mp hl
    have hK' := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K₁ K₂ hss ha hK
    have hcons : noPeerCopyOnly (s :: (ss ++ after)) :=
      noPeerCopyOnly_cons.mpr ⟨hs, noPeerCopyOnly_append.mpr ⟨hss, ha⟩⟩
    have hchk := checkWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout p hcons
    show WalkEq
      (walkS ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCutWithMixedCopy ctx layout p) ss after K₁ lib) lib)
      (walkS ctx p.signals (checkWith Cursor.resolveCut ctx layout p) s (ss ++ after)
        (walkL ctx p.signals (checkWith Cursor.resolveCut ctx layout p) ss after K₂ lib) lib)
    cases s with
    | branch c yes no =>
      simp only [walkS]
      split
      · exact walkEq_leaf hchk
      · split
        · refine walkEq_cond (Expr.eval · c) (Expr.evalReads · c) fun v _ => ?_
          cases v with
          | boolean b =>
            obtain ⟨hyes, hno⟩ := noPeerCopyOnly_branch hs
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hno (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hK'
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hyes (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hK'
          | _ => exact walkEq_refl _
        · exact walkEq_seq _ hK'
    | loop bs it args body =>
      simp only [walkS, plain]
      split
      · exact walkEq_leaf hchk
      · split
        · rename_i l' i' B' hdyn
          obtain rfl : body = B' := (dynamicCells_body_mc hdyn).symm
          have hBno : noPeerCopyOnly body := noPeerCopyOnly_loop hs
          have hWbEq := ih (sizeOf body)
            (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
            body rfl []
            (Walk.leaf (checkWith Cursor.resolveCutWithMixedCopy ctx layout p []) [])
            (Walk.leaf (checkWith Cursor.resolveCut ctx layout p []) [])
            hBno noPeerCopyOnly_nil (walkEq_leaf
              (checkWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout p noPeerCopyOnly_nil))
          have hWbOut := walkL_noPCOnly_out Cursor.resolveCutWithMixedCopy ctx layout p lib
            body [] (.leaf (checkWith Cursor.resolveCutWithMixedCopy ctx layout p []) [])
            hBno noPeerCopyOnly_nil (fun f g r hl' => by
              obtain ⟨_, _, hp⟩ := Walk.map_ok hl'
              obtain ⟨-, rfl⟩ := Prod.mk.inj hp
              exact noPeerCopyOnly_nil)
          refine walkEq_cond (dynPlan l' i') (planReads · l') fun vs _ =>
            dynK_walkEq_resolveCut_of_noPCOnly ctx layout p i' body (ss ++ after) hBno
              (noPeerCopyOnly_append.mpr ⟨hss, ha⟩) hWbEq hK' hWbOut vs
        · split
          · exact walkEq_refl _
          · exact walkEq_seq _ hK'
    | _ =>
      simp only [walkS, plain]
      split
      · exact walkEq_leaf hchk
      · split
        · rename_i hdyn; simp [dynamicCells?] at hdyn
        · split
          · exact walkEq_refl _
          · exact walkEq_seq _ hK'

/-- **Agreement with `LocalNormalCopy` (`Unroll`, arbitrary library `lib`):**
on any `LocalNormalCopy`-only cursor `p`, `Unroll.programWithMixedCopy ctx layout lib` at `.ok p`
agrees identically (`segment` and `next`) with `Unroll.program ctx layout lib` at
`.ok (LocalNormalCopy.normalizeCursor p)`. -/
theorem programWithMixedCopy_eq_localNormalCopy (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Cursor.localLibraryWithMixedCopy ctx.mode ctx.support ctx.rounding)
    {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isRemotePeerCopyStmt p.todo = Bool.false) :
    (programWithMixedCopy ctx layout lib).segment (.ok p) =
        (Unroll.program ctx layout lib).segment (.ok (LocalNormalCopy.normalizeCursor p)) ∧
      ∀ σ, (programWithMixedCopy ctx layout lib).next (.ok p) σ =
        (Unroll.program ctx layout lib).next (.ok (LocalNormalCopy.normalizeCursor p)) σ := by
  let q := LocalNormalCopy.normalizeCursor p
  have hq : noPeerCopyOnly q.todo := normalizeBody_noPeerCopy p.todo h
  have hwalk : WalkEq (walkWith Cursor.resolveCutWithMixedCopy ctx layout q lib)
      (walkWith Cursor.resolveCut ctx layout q lib) := by
    unfold walkWith
    split
    · refine walkEq_seq _ (walkL_walkEq_resolveCut_of_noPCOnly ctx layout q lib q.todo [] _ _ hq
        noPeerCopyOnly_nil (walkEq_leaf
          (checkWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout q noPeerCopyOnly_nil)))
    · exact Nested.flatWith_walkEq_resolveCut_of_noPCOnly ctx layout q lib hq
  have hresNo : ∀ f g r, (walkWith Cursor.resolveCutWithMixedCopy ctx layout q lib).run f =
      .ok (g, r) → noPeerCopyOnly r := by
    intro f g r hr
    unfold walkWith at hr
    split at hr
    · obtain ⟨g₁, -, hr⟩ := Expr.bind_ok hr
      exact walkL_noPCOnly_out Cursor.resolveCutWithMixedCopy ctx layout q lib q.todo [] _ hq
        noPeerCopyOnly_nil (fun f g r hleaf => by
          obtain ⟨_, _, hpair⟩ := Walk.map_ok hleaf
          obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
          exact noPeerCopyOnly_nil) g₁ g r hr
    · obtain ⟨g₀, -, hpair⟩ := Walk.map_ok hr
      obtain ⟨-, rfl⟩ := Prod.mk.inj hpair
      exact noPeerCopyOnly_dropWhile _ hq
  rw [← programWith_resolveCut ctx layout lib]
  refine ⟨walkEq_segment ctx (q.frame (.single default)) hwalk, fun σ => ?_⟩
  exact walkEq_next q hwalk (fun f g r hr =>
    cutInWithMixedCopy_toOption_eq_resolveCut_of_noPCOnly ctx layout (Nested.resume q r) g
      (hresNo f g r hr)) σ

end Unroll

namespace Nested

/-- **Agreement with `LocalNormalCopy` (per-thread launch program):**
for any actor and any `LocalNormalCopy`-only cursor `p` without hidden loop cuts (where `Unroll`
and `Nested` coincide), `Nested.threadLaunchAtWithMixedCopy`'s program at `.ok p` agrees
identically (`segment` and `next`) with `LocalNormalCopy.threadLaunchWithLocalNormalCopy`'s
program at `.ok (LocalNormalCopy.normalizeCursor p)`. -/
theorem threadLaunchAtWithMixedCopy_program_eq_localNormalCopy (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none)
    (actor : Agent) {p : Cursor}
    (h : Macro.anyNestedList MixedCopyDispatch.isRemotePeerCopyStmt p.todo = Bool.false)
    (hloop : Macro.anyNestedList (Unroll.loopHides p.signals)
        (LocalNormalCopy.normalizeLocalNormalCopyBody p.todo) = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals)
        (LocalNormalCopy.normalizeCursor p).code = Bool.false) :
    ((threadLaunchAtWithMixedCopy plan env σ threads body signals floats).program actor).segment
        (.ok p) =
      ((LocalNormalCopy.threadLaunchWithLocalNormalCopy plan env σ threads body signals floats).program
        actor).segment (.ok (LocalNormalCopy.normalizeCursor p)) ∧
      ∀ s, ((threadLaunchAtWithMixedCopy plan env σ threads body signals floats).program actor).next
          (.ok p) s =
        ((LocalNormalCopy.threadLaunchWithLocalNormalCopy plan env σ threads body signals floats).program
          actor).next (.ok (LocalNormalCopy.normalizeCursor p)) s := by
  simp only [threadLaunchAtWithMixedCopy, LocalNormalCopy.threadLaunchWithLocalNormalCopy,
    Nested.threadLaunch]
  cases threads actor with
  | none => exact ⟨rfl, fun _ => rfl⟩
  | some a =>
    simp only
    split
    · have hunr := Unroll.programWithMixedCopy_eq_localNormalCopy a.worker a.signalRegion
        (Cursor.threadLibraryWithMixedCopy a.worker.mode a.worker.support a.worker.rounding plan) h
      have hnest := Unroll.programWith_eq_nestedWith Cursor.resolveCut a.worker a.signalRegion
        (Cursor.threadLibraryWithMixedCopy a.worker.mode a.worker.support a.worker.rounding plan)
        (p := LocalNormalCopy.normalizeCursor p) hloop
      rw [Unroll.programWith_resolveCut a.worker a.signalRegion
            (Cursor.threadLibraryWithMixedCopy a.worker.mode a.worker.support a.worker.rounding plan),
          Nested.programWith_resolveCut a.worker a.signalRegion
            (Cursor.threadLibraryWithMixedCopy a.worker.mode a.worker.support a.worker.rounding plan)] at hnest
      exact ⟨hunr.1.trans hnest.1, fun s => (hunr.2 s).trans (hnest.2 s)⟩
    · exact ⟨rfl, fun _ => rfl⟩

end Nested

/-! ## Axiom Cleanliness Audit -/

#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.isPeerCopyArgs_eq_hasPeKeyword
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.mixedCopy_disjoint_claim
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.mixedCopy_remote_implies_not_local
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.mixedCopy_local_implies_not_remote
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.mixedCopy_partition_copy
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.mixedCopy_non_copy_neither
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.isLocalNormalCopyStmt_resolvePeerCopy_not_ok
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.isRemotePeerCopyStmt_localNormalCopy_not_ok
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithMixedCopy_remotePeerCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithMixedCopy_localNormalCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithMixedCopy_atomicAdd
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithMixedCopy_nonCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithMixedCopy_eq_cursor_site_normalize
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_remotePeer
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_localNormal_refused
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_atomic_add_refused
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_atomic_add_assign_refused
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.effectWithMixedCopy_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.checkedEffectWithMixedCopy_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_thread_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_run
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithMixedCopy_eq_cutAfter_of_noCopyOrAtomicAdd
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_eq_program_of_noCopyOrAtomicAdd
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMixedCopy_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMixedCopy_sound
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMixedCopy_thread_sound
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMixedCopy_frame
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMixedCopy_eq_program_of_noCopyOrAtomicAdd
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithMixedCopy_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithMixedCopy_thread_sound
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_program
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_frame
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.normalizeLocalNormalCopyBody_eq_of_noLocalCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithMixedCopy_eq_site_of_not_localNormalCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_eq_peerCopy_of_not_localNormalCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithMixedCopy_eq_peerCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_eq_peerCopy_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_eq_peerCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_eq_peerCopy_thread
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMixedCopy_eq_peerCopy_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMixedCopy_eq_peerCopy
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithMixedCopy_eq_peerCopy_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithMixedCopy_eq_peerCopy
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_eq_peerCopy
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.normalizeLocalNormalCopyBody_idempotent
#axiomsClean VeriTile.TileLang.Scale.MixedCopyDispatch.normalizeLocalNormalCopyBody_noPeerCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithMixedCopy_toOption_eq_resolveCut_of_site
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithMixedCopy_toOption_eq_localNormalCopy
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithMixedCopy_eq_localNormalCopy
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithMixedCopy_eq_localNormalCopy
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithMixedCopy_eq_localNormalCopy
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithMixedCopy_program_eq_localNormalCopy

end VeriTile.TileLang.Scale
