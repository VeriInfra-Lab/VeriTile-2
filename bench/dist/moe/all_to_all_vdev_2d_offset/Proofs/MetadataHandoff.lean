import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FlagReuse
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ExchangeBridge
import VeriTile.Dist.Frontend.RegionHandoff
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#184), part 4a: the A14 handoff at D2:179 and metadata visibility

V1's CTA `pid == 0` (D2:242) runs the exchange `exchange_split_offset_2d_intra_node` inside an
explicit `dl.simt_exec_region` (D2:179–197): every thread stores its share of the split and
source-offset metadata to the peers with `dl.symm_at` and ordinary `st` (D2:196–197). Then the
K11 helper (D2:199, common_ops.py:154–168, itself an explicit region) publishes word
`flags[s]` of each rank `d` (thread `d` of rank `s`, CAS `0 → 1`, system release) and consumes
the local words (thread `s` of rank `d`, CAS `1 → 0`, system acquire). Rank `d` then scans the
received `out_splits` (D2:259–268, a lane-source call). This module shows that the stores of
rank `s` happen before the scan's reads on rank `d`, in the signed happens-before relation
(`VeriTile.Dist.HB`), through the A14 handoff words, under the signed A14 premise
(`Assumption.simt_region_handoff`, PrimitiveSources.md A14, signed on #840; lane-source
clause signed on #183) as a named hypothesis:

1. **`v1_region_shape`** (compiled V1 root, every payload type, route, `has_input_off`, region
   names and constexprs). In the `pid == 0` lane program the top-level A14 handoff sites,
   K11's two CAS branches, CTA barriers, the exchange loop and the scan branch come in the
   order `K11 (D2:243) · [input scan] · exchange (D2:179) · K11 (D2:199) · output scan`, each
   between an `entry` and an `exit` handoff. In the `pid == 0` CTA program the exchange
   region's `exit` is directly followed by K11's `entry`, and K11's `exit` by the scan's
   `entry`: no CTA node lies between them. Reduction of the actual root (`rfl`).
2. **`handoff_events`**. With A14 words `w` in the launch, the frontend lowers a handoff site
   to the event interface of A14: `threadEntry`/`threadExit` on a lane,
   `ctaEntry`/`ctaExit` on the CTA (`LaunchArgs.regionEvent`, `lowerSite`).
3. **`visible_after_handshake`** (signed HB, any launch and history). If a thread `t` of CTA
   `cs` writes cell `p` and then exits its region, the CTA joins (`ctaExit`), enters the next
   region (`ctaEntry`), thread `d` enters it (`threadEntry`) and publishes word `f`
   (`bump set 1`, system release); thread `s` of CTA `cd` consumes `f` (`wait eq 1`, system
   acquire) with no write of `f` between other than atomic read-modify-writes, exits, the CTA
   `cd` joins and enters the next region and thread `u` enters it and reads, then the write
   happens before the read for every cell `p`. The edges are program order, the A14 counting
   edges on the private handoff words (GPU release/acquire on one rank) and the reads-from
   edge of the CAS words (system release/acquire across ranks).
4. **`v1_metadata_visible`**: 1, 2 and 3 together for V1.
5. **`instance_visible`**: a two-rank run in which every wait fires (the A14 entry and exit
   waits of both CTAs and all four threads, the publication wait for `0` and the consumption
   wait for `1`): thread `1` of rank `1` stores into rank `0`, thread `0` of rank `1`
   publishes, thread `1` of rank `0` consumes and thread `0` of rank `0` loads; the store
   happens before the load. Store, publication, consumption and load are on four different
   threads, so the order needs both CTA handoffs.
6. **`no_join_no_order`** (negative): without the CTA's `ctaExit`, the storing thread's exit
   does not order its store before the publishing thread.

**The #664 caveat.** The consumption group writes `0` with a *relaxed* `set` (a store), and
under the signed release-sequence rule (#55 D5) a plain or relaxed set ends a release
sequence. So the first publication (D2:243) gives no edge to the consumption of D2:199: the
reset of the first call lies between them. The theorem does not use it: it takes the edge from
the second publication (after the exchange) to the second consumption, between which no write
of the word occurs (`FlagReuse.v1_flag_reuse`: the writes alternate and the second consumption
needs the second publication). The caveat does not block the visibility statement; the
reverse direction (rank `d`'s work before its reset, ordered before rank `s`'s next
publication) has no edge, and nothing here needs it.

**Not covered.** The theorem in 3 takes the event positions as hypotheses: that the compiled
root's cursor emits exactly these events in this order on every schedule (the source-cursor
execution of the whole root), that the store's cell is `symm_at(out_splits, peer) + dst_offset`
of the receiving rank and the scan reads that cell (store-pointer evaluation), that the CAS
word of D2's own zero-offset K11 call is `flags[s]` of rank `d` (cut correspondence; part 2
ties the group shapes to T06 for two local ranks only), and that no write of the flag word lies
between the second publication and the second consumption in the full launch (shown on the
projection of part 2, not on the full launch) are not proved here. The round numbers are the
static positions of the handoff sites in the shape of 1. A14's "Not checked" items (the IR
barrier surviving later passes, the launched block size) remain as in the registry. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.MetadataHandoff
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset VeriTile.Bench.AllToAllVdev2DOffset.ExchangeBridge
open VeriTile.Dist.Frontend.RegionHandoff

/-! ## 1. Compiled shape: where the A14 handoffs sit in V1's `pid == 0` programs -/

private def hasCas (nodes : List Node) : Bool :=
  nodes.any fun n => match n with
    | .site s => match s.call with
      | .extra (.compareExchangeSpin ..) => Bool.true
      | _ => Bool.false
    | _ => Bool.false

/-- Top-level tags of a lane program: A14 handoff sites (`entry`, `exit`), CTA barriers
(`sync`), loops, branches holding a CAS spin site (`cas`, K11's two guarded CAS loops) and other
branches; code nodes and other sites (scalar launch queries, lane parameters, warp sites) are
dropped. -/
def laneTags (nodes : List Node) : List String :=
  nodes.flatMap fun n => match n with
    | .site s => match s.call with
      | .handoff b => [if b then "entry" else "exit"]
      | .extra .barrier => ["sync"]
      | _ => []
    | .loop .. => ["loop"]
    | .branch _ yes no => if hasCas yes || hasCas no then ["cas"] else ["branch"]
    | _ => []

/-- One tag for every top-level node of a CTA program, so adjacency is exact. -/
def ctaTags (nodes : List Node) : List String :=
  nodes.map fun n => match n with
    | .site s => match s.call with
      | .handoff b => if b then "entry" else "exit"
      | _ => "site"
    | .code _ => "code"
    | .loop .. => "loop"
    | .branch .. => "branch"
    | .atomic .. => "atomic"

/-- The CTA program of a role-selected body. -/
def ctaNodes? (b : Body) : Option (List Node) :=
  match b.nodes with
  | [.site sel, .branch _ _ cta] =>
    match sel.call with
    | .selectRole _ => some cta
    | _ => none
  | _ => none

/-- V1's `pid == 0` lane program: K11 (D2:243), the input scan when `has_input_off` is false
(D2:165–174), the exchange region (D2:179–197), K11 (D2:199), the output scan (D2:259–268). -/
def expectedLane (hasInputOff : Bool) : List String :=
  ["entry", "cas", "cas", "sync", "exit"] ++
  (if hasInputOff then [] else ["entry", "branch", "exit"]) ++
  ["entry", "loop", "exit", "entry", "cas", "cas", "sync", "exit", "entry", "branch", "exit"]

/-- V1's `pid == 0` CTA program: one `entry, exit` pair per region of the lane program, the
helper's scalar launch queries (D2:157–158) after the first, then the grid branch (D2:272). -/
def expectedCta (hasInputOff : Bool) : List String :=
  ["entry", "exit", "site", "code", "site", "code"] ++
  (if hasInputOff then [] else ["entry", "exit"]) ++
  ["entry", "exit", "entry", "exit", "entry", "exit", "code", "branch"]

set_option maxRecDepth 24000 in
set_option maxHeartbeats 4000000 in
/-- **Headline 1 (compiled shape).** For every payload type, route, `has_input_off`, region
names and constexprs, the `pid == 0` lane program of the compiled V1 root has the region
sequence `expectedLane`: the exchange loop lies between the third-to-last `entry` and its
`exit`, K11's publication and consumption branches (D2:199) between the next `entry` and
`exit`, and the output scan in the last region. The `pid == 0` CTA program is `expectedCta`:
the exchange region's `exit` is directly followed by K11's `entry` and K11's `exit` by the
scan's `entry`. -/
theorem v1_region_shape (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    ((laneNodes? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff)).bind firstBranchThen?).map laneTags =
      some (expectedLane hasInputOff) ∧
    ((ctaNodes? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff)).bind firstBranchThen?).map ctaTags =
      some (expectedCta hasInputOff) := by
  cases payloadType <;> cases rankInRow <;> cases hasInputOff <;> exact ⟨rfl, rfl⟩

/-! ## 2. The frontend lowers handoff sites to A14's event interface -/

open private sourceMarker lowerSite from VeriTile.Dist.Frontend.TritonDist.Segments

/-- A handoff site emits the event `LaunchArgs.regionEvent` gives for the next round (entry)
or the current round (exit). -/
theorem lowerSite_handoff (args : LaunchArgs) (pc : Cursor) (state : BlockState) (site : CallSite)
    (entry : Bool) (call : site.call = .handoff entry) :
    lowerSite args pc state site =
      (args.regionEvent entry (if entry then pc.regionRound + 1 else pc.regionRound)).map
        fun e => ({ pc with regionRound := if entry then pc.regionRound + 1 else pc.regionRound },
          [Work.emit { head := .mk e none }]) := by
  unfold lowerSite; rw [call]; rfl

/-- **Headline 2 (A14 event interface).** With A14 words `w` in the launch, round `k > 0`: a
lane `t < threadCount` of CTA `c` gets `threadEntry w c k` and `threadExit w c`; the CTA gets
`ctaEntry w c` and `ctaExit w c k threadCount`. -/
theorem handoff_events {args : LaunchArgs} {w : Words} {sep : w.Separated}
    (hw : args.handoffWords = some ⟨w, sep⟩) {c : Cta} {k : Nat} (hk : 0 < k) :
    (∀ t, args.agent = .thread c 0 t → args.wholeCta = Bool.false → t < args.threadCount →
      args.regionEvent Bool.true k = some (threadEntry w c k) ∧
      args.regionEvent Bool.false k = some (threadExit w c)) ∧
    (args.agent = .cta c → args.wholeCta = Bool.true → 0 < args.threadCount →
      args.regionEvent Bool.true k = some (ctaEntry w c) ∧
      args.regionEvent Bool.false k = some (ctaExit w c k args.threadCount)) := by
  cases args
  dsimp only at hw ⊢
  constructor
  · intro t ha hwh ht
    subst ha hwh
    have hn : 0 < _ := Nat.lt_of_le_of_lt (Nat.zero_le t) ht
    simp [LaunchArgs.regionEvent, hw, ht, hk, hn, sourceMarker, Marker.event]
  · intro ha hwh hn
    subst ha hwh
    simp [LaunchArgs.regionEvent, hw, hk, hn, sourceMarker, Marker.event]

/-! ## 3. The chain in the signed happens-before relation -/

section Chain
variable {P : Type} {l : Launch P} {h : History} {p : Addr}

/-- Agent `a` issued event `e` at position `i`, as its own program. -/
def IssuedAt (h : History) (i : Nat) (a : Agent) (e : Event) : Prop :=
  ∃ v, h[i]? = some (.issued a ⟨a, e, v⟩)

theorem IssuedAt.event {i : Nat} {a : Agent} {e : Event} (at_ : IssuedAt h i a e) :
    (h[i]? >>= Occurrence.event?) = some (a, e) := by
  obtain ⟨v, hv⟩ := at_; simp [hv, Occurrence.event?]

theorem IssuedAt.program {i : Nat} {a : Agent} {e : Event} (at_ : IssuedAt h i a e) :
    (h[i]? >>= Occurrence.program?) = some a := by
  obtain ⟨v, hv⟩ := at_; simp [hv, Occurrence.program?]

/-- Program order. -/
theorem po_hb {i j : Nat} {a : Agent} (lt : i < j)
    (hi : (h[i]? >>= Occurrence.program?) = some a) (hj : (h[j]? >>= Occurrence.program?) = some a) :
    HB l h p i j := by
  obtain ⟨x, hx, ax⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y, hy, ay⟩ := Option.bind_eq_some_iff.mp hj
  exact .single ⟨x, y, hx, hy, lt, Or.inl ⟨a, ax, ay⟩⟩

/-- A14's words are private to the event interface: every occurrence only adds to them
("No source operation and no output observation reads or writes the words"). -/
def HandoffPrivate (h : History) (w : Words) : Prop :=
  ∀ x ∈ h, ∀ c, x.onlyAddsTo (.word (w.entry c)) ∧ x.onlyAddsTo (.word (w.exit c))

/-- An A14 handoff: an `add 1` GPU-release bump of a word, then a `ge` GPU-acquire wait on it
on the same rank, with only adds to the word in the history (S4.1 counting edge). -/
theorem handoff_hb {i j : Nat} {a b : Agent} {q : Addr} {n : Nat} (lt : i < j)
    (hi : (h[i]? >>= Occurrence.event?) = some (a, .bump ⟨.word q, .add, 1, .atomic .gpu .release⟩))
    (hj : (h[j]? >>= Occurrence.event?) = some (b, .wait (.word q) .ge n (.atomic .gpu .acquire)))
    (rank : a.rankOf = b.rankOf) (adds : ∀ x ∈ h, x.onlyAddsTo (.word q)) :
    HB l h p i j :=
  CountingEdge.hb ⟨a, _, b, .word q, 1, .atomic .gpu .release, .ge, n, .atomic .gpu .acquire,
    lt, hi, rfl, hj, Or.inl rfl, by simp [Counter.IsBarrier],
    fun _ x _ _ hx => adds x (List.mem_of_getElem? hx), ⟨rfl, rfl, rank, rank⟩⟩

/-- K11's CAS word: the publication (`set 1`, system release) read by the consumption's wait
(`eq 1`, system acquire), when every write of the word between them is an atomic
read-modify-write (#55 D5 release sequence; here there is none). Any two ranks. -/
theorem flag_hb {i j : Nat} {a b : Agent} {f : Addr} (lt : i < j)
    (hi : (h[i]? >>= Occurrence.event?) = some (a, .bump ⟨.word f, .set, 1, .atomic .sys .release⟩))
    (hj : (h[j]? >>= Occurrence.event?) = some (b, .wait (.word f) .eq 1 (.atomic .sys .acquire)))
    (seq : ∀ k x, i < k → k < j → h[k]? = some x → x.extendsRelease (.word f)) :
    HB l h p i j :=
  SyncEdge.hb_of_readsFrom (rel := (a, _)) (acq := (b, _))
    ⟨.word f, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl, rfl, rfl, trivial, trivial⟩
    hi hj rfl ⟨lt, seq, by simp [Counter.IsBarrier]⟩

/-- **Headline 3 (visibility after the handshake).** Under A14, if thread `t` of CTA `cs`
writes (any occurrence of its program at `i0`) and exits its region, CTA `cs` joins and enters
the next region, thread `d` enters it and publishes word `f`, thread `s` of CTA `cd` consumes
`f` with no write of `f` between other than atomic read-modify-writes, exits, CTA `cd` joins
and enters the next region, and thread `u` enters it and then reads (at `i11`), the write
happens before the read, for every cell `p`. -/
theorem visible_after_handshake (_a14 : Assumption.simt_region_handoff) (w : Words)
    (priv : HandoffPrivate h w) {cs cd : Cta} {t d s u kS kD n m eS eD : Nat} {f : Addr}
    {i0 i1 i2 i3 i4 i5 i6 i7 i8 i9 i10 i11 : Nat}
    (o1 : i0 < i1) (o2 : i1 < i2) (o3 : i2 < i3) (o4 : i3 < i4) (o5 : i4 < i5) (o6 : i5 < i6)
    (o7 : i6 < i7) (o8 : i7 < i8) (o9 : i8 < i9) (o10 : i9 < i10) (o11 : i10 < i11)
    (write : (h[i0]? >>= Occurrence.program?) = some (.thread cs 0 t))
    (exitS : IssuedAt h i1 (.thread cs 0 t) (threadExit w cs))
    (joinS : IssuedAt h i2 (.cta cs) (ctaExit w cs kS n))
    (enterS : IssuedAt h i3 (.cta cs) (ctaEntry w cs))
    (wakeS : IssuedAt h i4 (.thread cs 0 d) (threadEntry w cs eS))
    (pub : IssuedAt h i5 (.thread cs 0 d) (.bump ⟨.word f, .set, 1, .atomic .sys .release⟩))
    (cons : IssuedAt h i6 (.thread cd 0 s) (.wait (.word f) .eq 1 (.atomic .sys .acquire)))
    (seq : ∀ k x, i5 < k → k < i6 → h[k]? = some x → x.extendsRelease (.word f))
    (exitD : IssuedAt h i7 (.thread cd 0 s) (threadExit w cd))
    (joinD : IssuedAt h i8 (.cta cd) (ctaExit w cd kD m))
    (enterD : IssuedAt h i9 (.cta cd) (ctaEntry w cd))
    (wakeD : IssuedAt h i10 (.thread cd 0 u) (threadEntry w cd eD))
    (read : (h[i11]? >>= Occurrence.program?) = some (.thread cd 0 u)) (p : Addr) :
    HB l h p i0 i11 := by
  have exitW : ∀ c, ∀ x ∈ h, x.onlyAddsTo (.word (w.exit c)) := fun c x hx => (priv x hx c).2
  have entryW : ∀ c, ∀ x ∈ h, x.onlyAddsTo (.word (w.entry c)) := fun c x hx => (priv x hx c).1
  have e1 : HB l h p i0 i1 := po_hb o1 write exitS.program
  have e2 : HB l h p i1 i2 := handoff_hb o2 exitS.event joinS.event rfl (exitW cs)
  have e3 : HB l h p i2 i3 := po_hb o3 joinS.program enterS.program
  have e4 : HB l h p i3 i4 := handoff_hb o4 enterS.event wakeS.event rfl (entryW cs)
  have e5 : HB l h p i4 i5 := po_hb o5 wakeS.program pub.program
  have e6 : HB l h p i5 i6 := flag_hb o6 pub.event cons.event seq
  have e7 : HB l h p i6 i7 := po_hb o7 cons.program exitD.program
  have e8 : HB l h p i7 i8 := handoff_hb o8 exitD.event joinD.event rfl (exitW cd)
  have e9 : HB l h p i8 i9 := po_hb o9 joinD.program enterD.program
  have e10 : HB l h p i9 i10 := handoff_hb o10 enterD.event wakeD.event rfl (entryW cd)
  have e11 : HB l h p i10 i11 := po_hb o11 wakeD.program read
  exact ((((((((((e1.trans e2).trans e3).trans e4).trans e5).trans e6).trans e7).trans e8).trans
    e9).trans e10).trans e11)

end Chain

#axiomsClean v1_region_shape
#axiomsClean lowerSite_handoff
#axiomsClean handoff_events
#axiomsClean visible_after_handshake
#print_trust_assumptions visible_after_handshake

end VeriTile.Bench.AllToAllVdev2DOffset.MetadataHandoff
