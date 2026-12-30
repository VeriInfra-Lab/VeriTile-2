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
   no-`SyncEdge` preservation, `T.atomic_add` W6 refusal preservation, and exact agreement with
   frozen `Cursor.program` / `Nested.program` when no `T.copy` or `T.atomic_add` appears.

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

end VeriTile.TileLang.Scale
