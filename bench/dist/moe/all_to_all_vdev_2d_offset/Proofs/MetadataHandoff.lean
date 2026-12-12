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
3. **`visible_rf`** (signed HB, any launch and history). If a thread `t` of CTA
   `cs` writes cell `p` and then exits its region, the CTA joins (`ctaExit`), enters the next
   region (`ctaEntry`), thread `d` enters it (`threadEntry`) and publishes word `f`
   (`bump set 1`, system release); thread `s` of CTA `cd` consumes `f` (`wait eq 1`, system
   acquire) with no write of `f` between other than atomic read-modify-writes, exits, the CTA
   `cd` joins and enters the next region and thread `u` enters it and reads, then the write
   happens before the read for every cell `p`, provided every write of an A14 word in the
   history is an atomic read-modify-write (`HandoffRel`). The edges are program order,
   reads-from edges on the handoff words (GPU release/acquire on one rank; the waits read
   from the adds' release sequences, #55 D5, so no new counting edge) and the reads-from edge
   of the CAS words (system release/acquire across ranks).
4. **`v1_metadata_visible`**: 1, 2 and 3 together for V1.
5. **`instance_visible`**: a two-rank run of a hand-written `script` (`lineLaunch`, not the
   lowered root; it drops the first K11 call (D2:243), the other threads' stores and rank
   `0`'s own publication) in which every wait fires (the A14 entry and exit waits of both CTAs
   and all four threads, the publication wait for `0` and the consumption wait for `1`): thread `1` of rank `1` stores into rank `0`, thread `0` of rank `1`
   publishes, thread `1` of rank `0` consumes and thread `0` of rank `0` loads; the store
   happens before the load. Store, publication, consumption and load are on four different
   threads, so the order needs both CTA handoffs.
6. **`no_join_no_order`** (negative): without the CTA's `ctaExit`, the storing thread's exit
   does not order its store before the publishing thread. **`no_join_no_order_sharp`** keeps the
   CTA's `ctaEntry`, the publisher's `threadEntry` and the publication and removes only the
   CTA's `ctaExit` wait; its twin **`switch_join_orders`** adds the join back and gets the order.
7. **`reset_ends_release_sequence`** (negative, the #664 caveat): on one flag word, the
   consumption's relaxed reset ends the first publication's release sequence, so the second
   consumption reads from the second publication only.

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
projection of part 2, not on the full launch) are not proved here. Nor is `HandoffRel` for
V1's launch (every write of an A14 word is an atomic read-modify-write): it needs the
frontend's word freshness (`Words.Valid.fresh`), and `perCta`'s word names can collide with an
unusual source region name. The round numbers are the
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

/-- A14's words are private to the event interface: every write of them in the history is a
CUDA atomic read-modify-write ("No source operation and no output observation reads or writes
the words"; the interface writes them only by GPU-release adds). For V1's launch this is a
hypothesis: it needs the frontend's word freshness, and `perCta`'s names can collide with an
unusual source region name. -/
def HandoffRel (h : History) (w : Words) : Prop :=
  ∀ x ∈ h, ∀ c, x.extendsRelease (.word (w.entry c)) ∧ x.extendsRelease (.word (w.exit c))

/-- An A14 handoff: an `add 1` GPU-release bump of a word, then a `ge` GPU-acquire wait on it
on the same rank, with only atomic read-modify-writes of the word between them: the wait reads
from the bump's release sequence (#55 D5), a reads-from edge. -/
theorem handoff_rf {i j : Nat} {a b : Agent} {q : Addr} {n : Nat} (lt : i < j)
    (hi : (h[i]? >>= Occurrence.event?) = some (a, .bump ⟨.word q, .add, 1, .atomic .gpu .release⟩))
    (hj : (h[j]? >>= Occurrence.event?) = some (b, .wait (.word q) .ge n (.atomic .gpu .acquire)))
    (rank : a.rankOf = b.rankOf)
    (seq : ∀ k x, i < k → k < j → h[k]? = some x → x.extendsRelease (.word q)) :
    HB l h p i j :=
  SyncEdge.hb_of_readsFrom (rel := (a, _)) (acq := (b, _))
    ⟨.word q, .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl, rfl, rfl, rank, rank⟩
    hi hj rfl ⟨lt, seq, by simp [Counter.IsBarrier]⟩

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
theorem visible_rf (_a14 : Assumption.simt_region_handoff) (w : Words)
    (priv : HandoffRel h w) {cs cd : Cta} {t d s u kS kD n m eS eD : Nat} {f : Addr}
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
  have exitW : ∀ c (i j k : Nat) (x : Occurrence), i < k → k < j → h[k]? = some x →
      x.extendsRelease (.word (w.exit c)) :=
    fun c _ _ _ x _ _ hx => (priv x (List.mem_of_getElem? hx) c).2
  have entryW : ∀ c (i j k : Nat) (x : Occurrence), i < k → k < j → h[k]? = some x →
      x.extendsRelease (.word (w.entry c)) :=
    fun c _ _ _ x _ _ hx => (priv x (List.mem_of_getElem? hx) c).1
  have e1 : HB l h p i0 i1 := po_hb o1 write exitS.program
  have e2 : HB l h p i1 i2 := handoff_rf o2 exitS.event joinS.event rfl (exitW cs i1 i2)
  have e3 : HB l h p i2 i3 := po_hb o3 joinS.program enterS.program
  have e4 : HB l h p i3 i4 := handoff_rf o4 enterS.event wakeS.event rfl (entryW cs i3 i4)
  have e5 : HB l h p i4 i5 := po_hb o5 wakeS.program pub.program
  have e6 : HB l h p i5 i6 := flag_hb o6 pub.event cons.event seq
  have e7 : HB l h p i6 i7 := po_hb o7 cons.program exitD.program
  have e8 : HB l h p i7 i8 := handoff_rf o8 exitD.event joinD.event rfl (exitW cd i7 i8)
  have e9 : HB l h p i8 i9 := po_hb o9 joinD.program enterD.program
  have e10 : HB l h p i9 i10 := handoff_rf o10 enterD.event wakeD.event rfl (entryW cd i9 i10)
  have e11 : HB l h p i10 i11 := po_hb o11 wakeD.program read
  exact ((((((((((e1.trans e2).trans e3).trans e4).trans e5).trans e6).trans e7).trans e8).trans
    e9).trans e10).trans e11)

/-- The chain of `visible_rf` from the write at `i0` to the read at `i11`:
thread `t` of CTA `cs` writes and exits, `cs` joins and enters, thread `d` enters and publishes
`f`, thread `s` of CTA `cd` consumes `f` (no write of `f` between but atomic
read-modify-writes), exits, `cd` joins and enters, thread `u` enters and reads. -/
def Handshake (h : History) (w : Words) (cs cd : Cta) (f : Addr) (i0 i11 : Nat) : Prop :=
  ∃ t d s u kS kD n m eS eD i1 i2 i3 i4 i5 i6 i7 i8 i9 i10 : Nat,
    i0 < i1 ∧ i1 < i2 ∧ i2 < i3 ∧ i3 < i4 ∧ i4 < i5 ∧ i5 < i6 ∧ i6 < i7 ∧ i7 < i8 ∧ i8 < i9 ∧
    i9 < i10 ∧ i10 < i11 ∧
    (h[i0]? >>= Occurrence.program?) = some (.thread cs 0 t) ∧
    IssuedAt h i1 (.thread cs 0 t) (threadExit w cs) ∧
    IssuedAt h i2 (.cta cs) (ctaExit w cs kS n) ∧
    IssuedAt h i3 (.cta cs) (ctaEntry w cs) ∧
    IssuedAt h i4 (.thread cs 0 d) (threadEntry w cs eS) ∧
    IssuedAt h i5 (.thread cs 0 d) (.bump ⟨.word f, .set, 1, .atomic .sys .release⟩) ∧
    IssuedAt h i6 (.thread cd 0 s) (.wait (.word f) .eq 1 (.atomic .sys .acquire)) ∧
    (∀ k x, i5 < k → k < i6 → h[k]? = some x → x.extendsRelease (.word f)) ∧
    IssuedAt h i7 (.thread cd 0 s) (threadExit w cd) ∧
    IssuedAt h i8 (.cta cd) (ctaExit w cd kD m) ∧
    IssuedAt h i9 (.cta cd) (ctaEntry w cd) ∧
    IssuedAt h i10 (.thread cd 0 u) (threadEntry w cd eD) ∧
    (h[i11]? >>= Occurrence.program?) = some (.thread cd 0 u)

theorem visible_of_handshake (a14 : Assumption.simt_region_handoff) {w : Words}
    (priv : HandoffRel h w) {cs cd : Cta} {f : Addr} {i0 i11 : Nat}
    (hs : Handshake h w cs cd f i0 i11) (p : Addr) : HB l h p i0 i11 := by
  obtain ⟨t, d, s, u, kS, kD, n, m, eS, eD, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10,
    o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, write, exitS, joinS, enterS, wakeS, pub, cons,
    seq, exitD, joinD, enterD, wakeD, read⟩ := hs
  exact visible_rf a14 w priv o1 o2 o3 o4 o5 o6 o7 o8 o9 o10 o11 write exitS joinS
    enterS wakeS pub cons seq exitD joinD enterD wakeD read p

/-- **Negative (no join).** Without the CTA's join (`ctaExit`) and the next region's entry,
the storing thread's exit does not order its store before the publication of another thread
of the same CTA: no edge of the signed relation ends at a `set` bump of another program. -/
theorem no_join_no_order (w : Words) (c : Cta) {t d : Nat} (hne : t ≠ d) (f q : Addr) (v : MemCell) :
    ¬ HB l [.issued (.thread c 0 t) ⟨.thread c 0 t, .access .store q .plain, .store v⟩,
      .issued (.thread c 0 t) ⟨.thread c 0 t, threadExit w c, .noValue⟩,
      .issued (.thread c 0 d) ⟨.thread c 0 d, .bump ⟨.word f, .set, 1, .atomic .sys .release⟩, .noValue⟩]
      p 0 2 := by
  intro hb
  have last : ∃ i, i < 2 ∧ DirectHB l [.issued (.thread c 0 t) ⟨.thread c 0 t, .access .store q .plain, .store v⟩,
      .issued (.thread c 0 t) ⟨.thread c 0 t, threadExit w c, .noValue⟩,
      .issued (.thread c 0 d) ⟨.thread c 0 d, .bump ⟨.word f, .set, 1, .atomic .sys .release⟩, .noValue⟩]
      p i 2 := by
    cases hb with
    | single e => exact ⟨0, by decide, e⟩
    | tail _ e => exact ⟨_, e.choose_spec.choose_spec.2.2.1, e⟩
  obtain ⟨i, hi, x, y, hx, hy, _, edge⟩ := last
  simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hy
  subst hy
  have hd : ∀ j, j < 2 → ∀ x, [Occurrence.issued (.thread c 0 t) ⟨.thread c 0 t, .access .store q .plain, .store v⟩,
      .issued (.thread c 0 t) ⟨.thread c 0 t, threadExit w c, .noValue⟩][j]? = some x →
      x.program? = some (.thread c 0 t) ∧ ∃ e, x = .issued (.thread c 0 t) e := by
    intro j hj x hx
    interval_cases j <;> simp at hx <;> subst hx <;> simp [Occurrence.program?]
  have hx' : [Occurrence.issued (.thread c 0 t) ⟨.thread c 0 t, .access .store q .plain, .store v⟩,
      .issued (.thread c 0 t) ⟨.thread c 0 t, threadExit w c, .noValue⟩][i]? = some x := by
    rw [← hx]; interval_cases i <;> rfl
  obtain ⟨prog, e, rfl⟩ := hd i hi x hx'
  rcases edge with ⟨a, pa, pb⟩ | round | ⟨_, _, _, bad⟩ | ⟨_, _, _, _, _, eb, _, _, sync⟩ | count |
      m6 | quiet
  · simp only [Occurrence.program?, Option.some.injEq] at pa pb
    subst pa; cases pb; exact hne rfl
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := round
    simp [Occurrence.event?] at dst
  · cases bad
  · simp only [Occurrence.event?, Option.some.injEq] at eb
    subst eb
    obtain ⟨_, _, _, _, acq, _⟩ := sync
    simp [Event.acquireOf?] at acq
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, dst, _⟩ := count
    simp [Occurrence.event?] at dst
  · obtain ⟨_, _, _, _, _, _, src, _⟩ := m6
    rw [hx] at src; cases src
  · obtain ⟨_, _, _, _, _, _, _, _, src, _⟩ := quiet
    rw [hx] at src; cases src

/-- Every position that `HB` reaches from a set of positions closed under `DirectHB` lies in
the set. -/
theorem hb_stays {S : Nat → Prop} (closed : ∀ i j, S i → DirectHB l h p i j → S j)
    {i j : Nat} (hb : HB l h p i j) (hi : S i) : S j := by
  induction hb with
  | single e => exact closed _ _ hi e
  | tail _ e ih => exact closed _ _ ih e

/-- The region switch of the sharper no-join negative: thread `t` of CTA `c` stores and
exits its region; with `join`, the CTA's join (`ctaExit`) follows; then the CTA enters the
next region (`ctaEntry`), thread `d` enters it (`threadEntry`) and publishes (`set 1`,
system release). -/
def switchHist (join : Bool) (w : Words) (c : Cta) (t d k r n : Nat) (f q : Addr) (v : MemCell) :
    History :=
  [.issued (.thread c 0 t) ⟨.thread c 0 t, .access .store q .plain, .store v⟩,
   .issued (.thread c 0 t) ⟨.thread c 0 t, threadExit w c, .noValue⟩] ++
  (if join then [.issued (.cta c) ⟨.cta c, ctaExit w c k n, .noValue⟩] else []) ++
  [.issued (.cta c) ⟨.cta c, ctaEntry w c, .noValue⟩,
   .issued (.thread c 0 d) ⟨.thread c 0 d, threadEntry w c r, .noValue⟩,
   .issued (.thread c 0 d) ⟨.thread c 0 d, .bump ⟨.word f, .set, 1, .atomic .sys .release⟩, .noValue⟩]

-- The two simp rounds share one lemma list; each round uses part of it.
set_option linter.unusedSimpArgs false in
set_option maxHeartbeats 4000000 in
/-- In the region switch without the join, no `DirectHB` edge leaves the storing thread's two
positions (its store and its exit). -/
theorem switch_closed {w : Words} (sep : w.Separated) (c : Cta) {t d : Nat} (hne : t ≠ d)
    (k r n : Nat) (f q : Addr) (v : MemCell) (i j : Nat) (hi : i < 2)
    (e : DirectHB l (switchHist Bool.false w c t d k r n f q v) p i j) : j < 2 := by
  have H : switchHist Bool.false w c t d k r n f q v =
      [.issued (.thread c 0 t) ⟨.thread c 0 t, .access .store q .plain, .store v⟩,
       .issued (.thread c 0 t) ⟨.thread c 0 t, threadExit w c, .noValue⟩,
       .issued (.cta c) ⟨.cta c, ctaEntry w c, .noValue⟩,
       .issued (.thread c 0 d) ⟨.thread c 0 d, threadEntry w c r, .noValue⟩,
       .issued (.thread c 0 d)
         ⟨.thread c 0 d, .bump ⟨.word f, .set, 1, .atomic .sys .release⟩, .noValue⟩] := rfl
  rw [H] at e
  clear H
  obtain ⟨x, y, hx, hy, lt, edge⟩ := e
  have hj : j < 5 := by
    have := (List.getElem?_eq_some_iff.mp hy).1; simpa using this
  by_contra hj2
  have ent := sep.distinct c c
  have ent' := Ne.symm ent
  interval_cases i <;> interval_cases j <;>
    simp at hx hy <;> subst hx hy <;>
    rcases edge with ⟨a, pa, pb⟩ | ⟨cn, _, _, _, _, _, _, hc, _, _, _, _, _, _, _, src, dst, _⟩ |
      ⟨_, _, bad, _⟩ | ⟨ea, eb, cn, m, hea, heb, rel, _, cn', m1, m2, r1, a1, pairs⟩ |
      ⟨_, ev, _, cn, _, _, _, _, _, _, src, bp, dst, _⟩ | ⟨_, _, _, _, _, _, del, _⟩ |
      ⟨_, _, _, _, _, _, _, _, del, _⟩
  all_goals (try simp [Occurrence.event?, Occurrence.program?, Event.releaseOf?, Event.acquireOf?,
    Event.bump?, threadExit, ctaEntry, threadEntry, AccessKind.writes, AccessKind.reads] at *)
  all_goals (try casesm* _ ∧ _)
  all_goals (try subst_vars)
  -- a second round: the `SyncEdge` facts name the events only after the first substitution
  all_goals (try simp [Occurrence.event?, Occurrence.program?, Event.releaseOf?, Event.acquireOf?,
    Event.bump?, threadExit, ctaEntry, threadEntry, AccessKind.writes, AccessKind.reads] at *)
  all_goals (try casesm* _ ∧ _)
  all_goals (try subst_vars)
  all_goals simp_all [Mode.Pairs]

/-- **Negative (no join, sharp).** The region switch without only the CTA's join: the CTA's
`ctaEntry`, the publisher's `threadEntry` and the publication are kept. The store of thread
`t` does not happen before the publication of thread `d ≠ t`, for any launch and cell: the
storing thread's exit is a GPU-release add on the exit word, and nothing in the history
acquires that word (`switch_closed`, `hb_stays`). With the join, `switch_join_orders` gives
the order. -/
theorem no_join_no_order_sharp {w : Words} (sep : w.Separated) (c : Cta) {t d : Nat}
    (hne : t ≠ d) (k r n : Nat) (f q : Addr) (v : MemCell) :
    ¬ HB l (switchHist Bool.false w c t d k r n f q v) p 0 4 := fun hb =>
  absurd (hb_stays (S := (· < 2)) (fun i j hi e => switch_closed sep c hne k r n f q v i j hi e)
    hb (by decide)) (by decide)

/-- **Positive twin.** The same region switch with the CTA's join: the store happens before
the publication, for every cell (program order, the exit/join reads-from edge on the exit
word, program order, the entry/wake reads-from edge on the entry word, program order). -/
theorem switch_join_orders (w : Words) (c : Cta) (t d k r n : Nat) (f q : Addr) (v : MemCell) :
    HB l (switchHist Bool.true w c t d k r n f q v) p 0 5 := by
  have e1 : HB l (switchHist Bool.true w c t d k r n f q v) p 0 1 :=
    po_hb (a := .thread c 0 t) (by decide) rfl rfl
  have e2 : HB l (switchHist Bool.true w c t d k r n f q v) p 1 2 :=
    handoff_rf (a := .thread c 0 t) (b := .cta c) (by decide) rfl rfl rfl
      (fun _ _ lo hi _ => by omega)
  have e3 : HB l (switchHist Bool.true w c t d k r n f q v) p 2 3 :=
    po_hb (a := .cta c) (by decide) rfl rfl
  have e4 : HB l (switchHist Bool.true w c t d k r n f q v) p 3 4 :=
    handoff_rf (a := .cta c) (b := .thread c 0 d) (by decide) rfl rfl rfl
      (fun _ _ lo hi _ => by omega)
  have e5 : HB l (switchHist Bool.true w c t d k r n f q v) p 4 5 :=
    po_hb (a := .thread c 0 d) (by decide) rfl rfl
  exact (((e1.trans e2).trans e3).trans e4).trans e5

end Chain

/-- **Headline 4.** For the compiled V1 root (every payload type, route, `has_input_off`,
region names and constexprs): the A14 handoffs sit as in `v1_region_shape`, a launch with A14
words lowers them to A14's event interface, and, under the signed A14 premise, any history
realizing the handshake chain of the exchange region's exit (D2:179) and K11's CAS words
orders the write before the peer's read for every cell. The event positions are hypotheses
(see "Not covered"). -/
theorem v1_metadata_visible (a14 : Assumption.simt_region_handoff) (payloadType : SourceDType)
    (prof ins outs loc psum sig recv send : RegionName) (stride E align warps : Nat)
    (rankInRow hasInputOff : Bool) :
    ((laneNodes? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff)).bind firstBranchThen?).map laneTags =
      some (expectedLane hasInputOff) ∧
    ((ctaNodes? (all_to_all_v_2d_kernel payloadType prof ins outs loc psum sig recv send
        stride E align warps rankInRow hasInputOff)).bind firstBranchThen?).map ctaTags =
      some (expectedCta hasInputOff) ∧
    (∀ (args : LaunchArgs) (w : Words) (sep : w.Separated), args.handoffWords = some ⟨w, sep⟩ →
      ∀ (c : Cta) (k : Nat), 0 < k →
      (∀ t, args.agent = .thread c 0 t → args.wholeCta = Bool.false → t < args.threadCount →
        args.regionEvent Bool.true k = some (threadEntry w c k) ∧
        args.regionEvent Bool.false k = some (threadExit w c)) ∧
      (args.agent = .cta c → args.wholeCta = Bool.true → 0 < args.threadCount →
        args.regionEvent Bool.true k = some (ctaEntry w c) ∧
        args.regionEvent Bool.false k = some (ctaExit w c k args.threadCount))) ∧
    (∀ {P : Type} (l : Launch P) (h : History) (w : Words) (cs cd : Cta) (f : Addr) (i0 i11 : Nat),
      HandoffRel h w → Handshake h w cs cd f i0 i11 → ∀ p, HB l h p i0 i11) :=
  ⟨(v1_region_shape payloadType prof ins outs loc psum sig recv send stride E align warps
      rankInRow hasInputOff).1,
   (v1_region_shape payloadType prof ins outs loc psum sig recv send stride E align warps
      rankInRow hasInputOff).2,
   fun _ _ _ hw _ _ hk => handoff_events hw hk,
   fun _ _ _ _ _ _ _ _ priv hs p => visible_of_handshake a14 priv hs p⟩

/-! ## 4. A two-rank run in which every wait fires -/

section Instance
open VeriTile.Tests.E2ReadsFromDetermined VeriTile.Bench.AllToAllVdev2DOffset.FlagReuse
open private bumpMem from VeriTile.Dist.Exec

/-- CTA `pid == 0` of rank `r`. -/
abbrev cta (r : Nat) : Cta := ⟨r, [0]⟩

/-- Cell `3` of rank `0`'s `out_splits` (`dst_offset = 3` of `instance_index`). -/
def payload : Addr := ⟨.global 0, "outs", 3⟩

/-- Word `flags[1]` of rank `0`: published by thread `0` of rank `1`, consumed by thread `1`
of rank `0`. -/
def word : Addr := flag "sig" 0 1

def one (a : Agent) (e : Event) : Group := (emitE a (e), [])

/-- The store of D2:196 by thread `1` of rank `1`. -/
def storeE : Event := .access .store payload .plain
def storeG : Group := (⟨lane 1 1, storeE, .store (.of .nat 7)⟩, [])
/-- A read of the received cell by thread `0` of rank `0` (the scan's load, D2:259–268). -/
def loadE : Event := .access .load payload .plain

/-- Rank `1` (sender) runs the exchange region (round 1) and K11 (round 2); rank `0`
(receiver) runs its exchange region (round 1), K11 (round 2) and enters the scan (round 3).
Two threads per CTA. Only the groups the chain needs are kept: thread `1` of rank `1`
stores, thread `0` of rank `1` publishes, thread `1` of rank `0` consumes, thread `0` of
rank `0` reads. -/
def script (a : Agent) : Option (List Group) :=
  if a = .cta (cta 1) then some [one a (ctaEntry perCta (cta 1)), one a (ctaExit perCta (cta 1) 1 2),
    one a (ctaEntry perCta (cta 1)), one a (ctaExit perCta (cta 1) 2 2)]
  else if a = lane 1 1 then some [one a (threadEntry perCta (cta 1) 1), storeG,
    one a (threadExit perCta (cta 1)), one a (threadEntry perCta (cta 1) 2),
    one a (threadExit perCta (cta 1))]
  else if a = lane 1 0 then some [one a (threadEntry perCta (cta 1) 1), one a (threadExit perCta (cta 1)),
    one a (threadEntry perCta (cta 1) 2), sendG a word, one a (threadExit perCta (cta 1))]
  else if a = .cta (cta 0) then some [one a (ctaEntry perCta (cta 0)), one a (ctaExit perCta (cta 0) 1 2),
    one a (ctaEntry perCta (cta 0)), one a (ctaExit perCta (cta 0) 2 2), one a (ctaEntry perCta (cta 0))]
  else if a = lane 0 1 then some [one a (threadEntry perCta (cta 0) 1), one a (threadExit perCta (cta 0)),
    one a (threadEntry perCta (cta 0) 2), recvG a word, one a (threadExit perCta (cta 0))]
  else if a = lane 0 0 then some [one a (threadEntry perCta (cta 0) 1), one a (threadExit perCta (cta 0)),
    one a (threadEntry perCta (cta 0) 2), one a (threadExit perCta (cta 0)),
    one a (threadEntry perCta (cta 0) 3), one a loadE]
  else none

variable {w : CellWrites}

theorem turn1A {s : Config Nat} {a : Agent} {gs : List Group} {n : Nat} {x : Emission}
    {mem : DistState} {v} (hs : s.pc a = some (.ready n)) (hg : script a = some gs)
    (hx : gs[n]? = some (x, [])) (own : x.actor.within a)
    (acc : x.event.AccessibleBy (fun _ => Bool.true) x.actor)
    (pend : s.pending = []) (q : Quiet s.history)
    (fire : Fire (lineLaunch script w) ⟨s.mem, s.history ++ [segOf a], s.pending⟩ x mem s.pending v) :
    Run (lineLaunch script w) s [.agent a, .agent a]
      { s with mem := mem, history := s.history ++ [segOf a, .issued a x],
               pc := Function.update s.pc a (some (.ready (n + 1))) } := by
  have st1 := line_seg_step (script := script) (w := w) hs
  have hs1 : (Function.update s.pc a ((lineNext ((script a).getD []) n).cursor)) a =
      some (.waiting x [] (fun _ => n + 1)) := by
    simp [hg, lineNext, hx, Next.cursor]
  have q1 : Quiet (s.history ++ [segOf a]) := quiet_snoc q (by simp [segOf, Occurrence.event?])
  have st2 := line_fire_step (s := ⟨⟨s.mem, s.history ++ [segOf a], s.pending⟩,
      Function.update s.pc a ((lineNext ((script a).getD []) n).cursor)⟩)
    hs1 (by simpa using own)
    (.cons acc (fun _ p _ _ => quiet_free q1 p) (by simp [PendingFence, pend]) fire (.nil _))
  convert Run.cons st1 (.cons st2 (.nil _)) using 1
  simp [Function.update_idem]

theorem turn2A {s : Config Nat} {a : Agent} {gs : List Group} {n : Nat} {x y : Emission}
    {mem mem' : DistState} {v v'} (hs : s.pc a = some (.ready n)) (hg : script a = some gs)
    (hx : gs[n]? = some (x, [y])) (ownx : x.actor.within a) (owny : y.actor.within a)
    (gx : ∀ k p md, (k, p, md) ∈ x.event.accesses → ∃ r, p.space = .global r)
    (gy : ∀ k p md, (k, p, md) ∈ y.event.accesses → ∃ r, p.space = .global r)
    (pend : s.pending = []) (q : Quiet s.history) (xi : ∀ t, x.event ≠ .initiate t)
    (fx : Fire (lineLaunch script w) ⟨s.mem, s.history ++ [segOf a], s.pending⟩ x mem s.pending v)
    (fy : Fire (lineLaunch script w) ⟨mem, s.history ++ [segOf a] ++ [.issued a x], s.pending⟩ y mem'
      s.pending v') :
    Run (lineLaunch script w) s [.agent a, .agent a]
      { s with mem := mem', history := s.history ++ [segOf a, .issued a x, .issued a y],
               pc := Function.update s.pc a (some (.ready (n + 1))) } :=
  line_turn2 hs hg hx ownx owny gx gy pend q xi fx fy

/-- A reachable state of `script` from all-zero memory: nothing in flight, history `H`,
every cell holds the natural number `v q`, cursors `c`. -/
structure Inv (s : Config Nat) (v : Addr → Nat) (c : Agent → Option (Cursor Nat)) (H : History) :
    Prop where
  pending : s.pending = []
  quiet : Quiet s.history
  hist : s.history = H
  vals : ∀ q, (s.mem.cell q).readAs .nat = some (v q)
  pcs : s.pc = c

def Good (w : CellWrites) (v : Addr → Nat) (c : Agent → Option (Cursor Nat)) (H : History) : Prop :=
  ∃ sched s, Run (lineLaunch script w) ((lineLaunch script w).initial initZ) sched s ∧ Inv s v c H

theorem good_initial (w : CellWrites) :
    Good w (fun _ => 0) (fun a => (script a).map fun _ => .ready 0) [] :=
  ⟨[], _, .nil _, ⟨rfl, by simp [Quiet, Launch.initial], rfl, fun q => by simp [Launch.initial, initZ],
    by funext a; simp [Launch.initial, lineLaunch]; rfl⟩⟩

theorem vals_put {s : DistState} {v : Addr → Nat} (vals : ∀ q, (s.cell q).readAs .nat = some (v q))
    (q : Addr) (k : Nat) :
    ∀ q', ((w.put s q (.of .nat k)).cell q').readAs .nat = some (Function.update v q k q') := by
  intro q'
  by_cases h : q' = q
  · subst h; rw [w.read_same]; simp
  · rw [w.read_other _ _ _ _ h, vals]; simp [h]

/-- One single-emission group whose firing leaves every cell a natural number. -/
theorem good_one {v : Addr → Nat} {c : Agent → Option (Cursor Nat)} {H : History} {a : Agent}
    {gs : List Group} {n : Nat} {x : Emission} {v' : Addr → Nat}
    (g : Good w v c H) (hs : c a = some (.ready n)) (hg : script a = some gs)
    (hx : gs[n]? = some (x, [])) (own : x.actor.within a)
    (acc : x.event.AccessibleBy (fun _ => Bool.true) x.actor) (xi : ∀ t, x.event ≠ .initiate t)
    (fire : ∀ M : Machine, (∀ q, (M.mem.cell q).readAs .nat = some (v q)) →
      ∃ mem val, Fire (lineLaunch script w) M x mem M.pending val ∧
        ∀ q, (mem.cell q).readAs .nat = some (v' q)) :
    Good w v' (Function.update c a (some (.ready (n + 1)))) (H ++ [segOf a, .issued a x]) := by
  obtain ⟨sched, s, run, inv⟩ := g
  obtain ⟨mem, val, f, vals'⟩ := fire ⟨s.mem, s.history ++ [segOf a], s.pending⟩ inv.vals
  have r := turn1A (w := w) (by rw [inv.pcs]; exact hs) hg hx own acc inv.pending inv.quiet f
  refine ⟨_, _, appendRuns' run r, ⟨inv.pending, ?_, by simp [inv.hist], vals', by simp [inv.pcs]⟩⟩
  show Quiet (s.history ++ [segOf a, .issued a x])
  exact quiet_append inv.quiet (by
    intro e he t; simp [segOf, Occurrence.event?] at he; subst he; exact xi t)

theorem fire_add {v : Addr → Nat} {a : Agent} {q : Addr} {md : Mode} (M : Machine)
    (vals : ∀ q, (M.mem.cell q).readAs .nat = some (v q)) :
    ∃ mem val, Fire (lineLaunch script w) M (emitE a (.bump ⟨.word q, .add, 1, md⟩)) mem M.pending val ∧
      ∀ q', (mem.cell q').readAs .nat = some (Function.update v q (v q + 1) q') :=
  ⟨_, _, .bump a _ (v q) (fun _ => vals q), by simpa [bumpMem, SignalOp.apply] using vals_put vals q (v q + 1)⟩

theorem fire_wait {v : Addr → Nat} {a : Agent} {q : Addr} {cmp : Cmp} {k : Nat} {md : Mode} (M : Machine)
    (vals : ∀ q, (M.mem.cell q).readAs .nat = some (v q)) (ok : cmp.holds (v q) k) :
    ∃ mem val, Fire (lineLaunch script w) M (emitE a (.wait (.word q) cmp k md)) mem M.pending val ∧
      ∀ q', (mem.cell q').readAs .nat = some (v q') :=
  ⟨_, _, fire_waitWord (vals q) ok, vals⟩

theorem fire_store' {v : Addr → Nat} {a : Agent} {q : Addr} {k : Nat} (M : Machine)
    (vals : ∀ q, (M.mem.cell q).readAs .nat = some (v q)) :
    ∃ mem val, Fire (lineLaunch script w) M ⟨a, .access .store q .plain, .store (.of .nat k)⟩ mem M.pending val ∧
      ∀ q', (mem.cell q').readAs .nat = some (Function.update v q k q') :=
  ⟨_, _, fire_store, vals_put vals q k⟩

theorem fire_load' {v : Addr → Nat} {a : Agent} {q : Addr} (M : Machine)
    (vals : ∀ q, (M.mem.cell q).readAs .nat = some (v q)) :
    ∃ mem val, Fire (lineLaunch script w) M (emitE a (.access .load q .plain)) mem M.pending val ∧
      ∀ q', (mem.cell q').readAs .nat = some (v q') :=
  ⟨_, _, fire_load, vals⟩

/-- One K11 CAS group (a wait for `k0`, then a set to `k1`) on a word that holds `k0`. -/
theorem good_cas {v : Addr → Nat} {c : Agent → Option (Cursor Nat)} {H : History} {a : Agent}
    {gs : List Group} {n : Nat} {q : Addr} {r k0 k1 : Nat} {md md' : Mode}
    (g : Good w v c H) (hs : c a = some (.ready n)) (hg : script a = some gs)
    (hx : gs[n]? = some (emitE a (.wait (.word q) .eq k0 md), [emitE a (.bump ⟨.word q, .set, k1, md'⟩)]))
    (own : a.within a) (gq : q.space = .global r) (val : v q = k0) :
    Good w (Function.update v q k1) (Function.update c a (some (.ready (n + 1))))
      (H ++ [segOf a, .issued a (emitE a (.wait (.word q) .eq k0 md)),
        .issued a (emitE a (.bump ⟨.word q, .set, k1, md'⟩))]) := by
  obtain ⟨sched, s, run, inv⟩ := g
  have r2 := turn2A (w := w) (by rw [inv.pcs]; exact hs) hg hx own own
    (by intro k p m h; simp [emitE, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨r, gq⟩)
    (by intro k p m h; simp [emitE, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨r, gq⟩)
    inv.pending inv.quiet (by intro t; simp [emitE])
    (fire_waitWord (inv.vals q) (show Cmp.holds .eq (v q) k0 from val)) fire_set
  refine ⟨_, _, appendRuns' run r2, ⟨inv.pending, ?_, by simp [inv.hist], vals_put inv.vals q k1,
    by simp [inv.pcs]⟩⟩
  show Quiet (s.history ++ [segOf a, _, _])
  exact quiet_append inv.quiet (by simp [Quiet, segOf, emitE, Occurrence.event?])

/-- The A14 interface and the payload accesses are accessible to their actors: the handoff
words are in the CTA's shared space, the payload and the flag in global memory. -/
theorem acc_shared {a : Agent} {c : Cta} (hc : a.cta? = some c) {e : Event}
    (he : ∀ k p m, (k, p, m) ∈ e.accesses → p.space = .shared c) :
    e.AccessibleBy (fun _ => Bool.true) a := by
  intro k p m h
  have hs := he k p m h
  unfold AccessibleAt; rw [hs]; exact ⟨hc, trivial⟩

/-- The handoff words are in the CTA's shared space. -/
theorem acc_cE {a : Agent} {c : Cta} (hc : a.cta? = some c) :
    (ctaEntry perCta c).AccessibleBy (fun _ => Bool.true) a :=
  acc_shared hc fun k p m h => by
    simp [ctaEntry, Event.accesses, Bump.accesses] at h; rw [h.2.1]; rfl

theorem acc_cX {a : Agent} {c : Cta} (hc : a.cta? = some c) {k n : Nat} :
    (ctaExit perCta c k n).AccessibleBy (fun _ => Bool.true) a :=
  acc_shared hc fun k p m h => by
    simp [ctaExit, Event.accesses] at h; rw [h.2.1]; rfl

theorem acc_tE {a : Agent} {c : Cta} (hc : a.cta? = some c) {k : Nat} :
    (threadEntry perCta c k).AccessibleBy (fun _ => Bool.true) a :=
  acc_shared hc fun k p m h => by
    simp [threadEntry, Event.accesses] at h; rw [h.2.1]; rfl

theorem acc_tX {a : Agent} {c : Cta} (hc : a.cta? = some c) :
    (threadExit perCta c).AccessibleBy (fun _ => Bool.true) a :=
  acc_shared hc fun k p m h => by
    simp [threadExit, Event.accesses, Bump.accesses] at h; rw [h.2.1]; rfl

theorem acc_payload {a : Agent} {e : Event}
    (he : ∀ k p m, (k, p, m) ∈ e.accesses → p = payload) : e.AccessibleBy (fun _ => Bool.true) a :=
  acc_global fun k p m h => ⟨0, by rw [he k p m h]; rfl⟩

macro "xi_tac" : tactic => `(tactic| (intro t h; simp [emitE, storeE, loadE, ctaEntry, ctaExit, threadEntry, threadExit] at h))

macro "ge_tac" : tactic => `(tactic| (simp only [Cmp.holds]; decide))

/-- One single-event group in the history: the empty segment, then the event. -/
def ev (a : Agent) (e : Event) : History := [segOf a, .issued a (emitE a e)]

/-- The history of `instance_good` (62 occurrences). -/
def instHistory : History :=
  ev (.cta (cta 1)) (ctaEntry perCta (cta 1)) ++
  ev (lane 1 1) (threadEntry perCta (cta 1) 1) ++
  [segOf (lane 1 1), .issued (lane 1 1) ⟨lane 1 1, storeE, .store (.of .nat 7)⟩] ++
  ev (lane 1 1) (threadExit perCta (cta 1)) ++
  ev (lane 1 0) (threadEntry perCta (cta 1) 1) ++
  ev (lane 1 0) (threadExit perCta (cta 1)) ++
  ev (.cta (cta 1)) (ctaExit perCta (cta 1) 1 2) ++
  ev (.cta (cta 1)) (ctaEntry perCta (cta 1)) ++
  ev (lane 1 0) (threadEntry perCta (cta 1) 2) ++
  [segOf (lane 1 0), .issued (lane 1 0) (sendG (lane 1 0) word).1] ++ (sendG (lane 1 0) word).2.map (.issued (lane 1 0)) ++
  ev (lane 1 0) (threadExit perCta (cta 1)) ++
  ev (lane 1 1) (threadEntry perCta (cta 1) 2) ++
  ev (lane 1 1) (threadExit perCta (cta 1)) ++
  ev (.cta (cta 1)) (ctaExit perCta (cta 1) 2 2) ++
  ev (.cta (cta 0)) (ctaEntry perCta (cta 0)) ++
  ev (lane 0 1) (threadEntry perCta (cta 0) 1) ++
  ev (lane 0 1) (threadExit perCta (cta 0)) ++
  ev (lane 0 0) (threadEntry perCta (cta 0) 1) ++
  ev (lane 0 0) (threadExit perCta (cta 0)) ++
  ev (.cta (cta 0)) (ctaExit perCta (cta 0) 1 2) ++
  ev (.cta (cta 0)) (ctaEntry perCta (cta 0)) ++
  ev (lane 0 1) (threadEntry perCta (cta 0) 2) ++
  [segOf (lane 0 1), .issued (lane 0 1) (recvG (lane 0 1) word).1] ++ (recvG (lane 0 1) word).2.map (.issued (lane 0 1)) ++
  ev (lane 0 1) (threadExit perCta (cta 0)) ++
  ev (lane 0 0) (threadEntry perCta (cta 0) 2) ++
  ev (lane 0 0) (threadExit perCta (cta 0)) ++
  ev (.cta (cta 0)) (ctaExit perCta (cta 0) 2 2) ++
  ev (.cta (cta 0)) (ctaEntry perCta (cta 0)) ++
  ev (lane 0 0) (threadEntry perCta (cta 0) 3) ++
  ev (lane 0 0) (loadE)

set_option maxRecDepth 8000 in
set_option maxHeartbeats 8000000 in
/-- The schedule of `instance_visible`: 30 groups, every wait fires. -/
theorem instance_good (w : CellWrites) : ∃ v c, Good w v c instHistory := by
  have g0 := good_initial w
  -- rank 1: exchange region (round 1)
  have g1 := good_one (a := .cta (cta 1)) (n := 0) g0 rfl rfl rfl rfl (acc_cE rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g2 := good_one (a := lane 1 1) (n := 0) g1 rfl rfl rfl rfl (acc_tE rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  have g3 := good_one (a := lane 1 1) (n := 1) g2 rfl rfl rfl rfl (acc_payload (by intro k p m h; simp [storeE, Event.accesses] at h; exact h.2.1)) (by xi_tac) (fun M vals => fire_store' M vals)
  have g4 := good_one (a := lane 1 1) (n := 2) g3 rfl rfl rfl rfl (acc_tX rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g5 := good_one (a := lane 1 0) (n := 0) g4 rfl rfl rfl rfl (acc_tE rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  have g6 := good_one (a := lane 1 0) (n := 1) g5 rfl rfl rfl rfl (acc_tX rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g7 := good_one (a := .cta (cta 1)) (n := 1) g6 rfl rfl rfl rfl (acc_cX rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  -- rank 1: K11 (round 2)
  have g8 := good_one (a := .cta (cta 1)) (n := 2) g7 rfl rfl rfl rfl (acc_cE rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g9 := good_one (a := lane 1 0) (n := 2) g8 rfl rfl rfl rfl (acc_tE rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  have g10 := good_cas (a := lane 1 0) (n := 3) (r := 0) g9 rfl rfl rfl rfl rfl (by decide)
  have g11 := good_one (a := lane 1 0) (n := 4) g10 rfl rfl rfl rfl (acc_tX rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g12 := good_one (a := lane 1 1) (n := 3) g11 rfl rfl rfl rfl (acc_tE rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  have g13 := good_one (a := lane 1 1) (n := 4) g12 rfl rfl rfl rfl (acc_tX rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g14 := good_one (a := .cta (cta 1)) (n := 3) g13 rfl rfl rfl rfl (acc_cX rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  -- rank 0: its own exchange region (round 1)
  have g15 := good_one (a := .cta (cta 0)) (n := 0) g14 rfl rfl rfl rfl (acc_cE rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g16 := good_one (a := lane 0 1) (n := 0) g15 rfl rfl rfl rfl (acc_tE rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  have g17 := good_one (a := lane 0 1) (n := 1) g16 rfl rfl rfl rfl (acc_tX rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g18 := good_one (a := lane 0 0) (n := 0) g17 rfl rfl rfl rfl (acc_tE rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  have g19 := good_one (a := lane 0 0) (n := 1) g18 rfl rfl rfl rfl (acc_tX rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g20 := good_one (a := .cta (cta 0)) (n := 1) g19 rfl rfl rfl rfl (acc_cX rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  -- rank 0: K11 (round 2)
  have g21 := good_one (a := .cta (cta 0)) (n := 2) g20 rfl rfl rfl rfl (acc_cE rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g22 := good_one (a := lane 0 1) (n := 2) g21 rfl rfl rfl rfl (acc_tE rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  have g23 := good_cas (a := lane 0 1) (n := 3) (r := 0) g22 rfl rfl rfl rfl rfl (by decide)
  have g24 := good_one (a := lane 0 1) (n := 4) g23 rfl rfl rfl rfl (acc_tX rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g25 := good_one (a := lane 0 0) (n := 2) g24 rfl rfl rfl rfl (acc_tE rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  have g26 := good_one (a := lane 0 0) (n := 3) g25 rfl rfl rfl rfl (acc_tX rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g27 := good_one (a := .cta (cta 0)) (n := 3) g26 rfl rfl rfl rfl (acc_cX rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  -- rank 0: the scan region (round 3) and the read
  have g28 := good_one (a := .cta (cta 0)) (n := 4) g27 rfl rfl rfl rfl (acc_cE rfl) (by xi_tac) (fun M vals => fire_add M vals)
  have g29 := good_one (a := lane 0 0) (n := 4) g28 rfl rfl rfl rfl (acc_tE rfl) (by xi_tac) (fun M vals => fire_wait M vals (by ge_tac))
  have g30 := good_one (a := lane 0 0) (n := 5) g29 rfl rfl rfl rfl (acc_payload (by intro k p m h; simp [loadE, emitE, Event.accesses] at h; exact h.2.1)) (by xi_tac) (fun M vals => fire_load' M vals)
  exact ⟨_, _, g30⟩

set_option maxHeartbeats 8000000 in
/-- Every write of an A14 word in the instance history is an atomic read-modify-write. -/
theorem instHistory_rel : HandoffRel instHistory perCta := by
  intro x hx c
  simp only [instHistory, ev, sendG, recvG, List.map_cons, List.map_nil, List.cons_append,
    List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
  refine ⟨fun k m acc wr => ?_, fun k m acc wr => ?_⟩ <;> cases k <;> cases m <;>
  simp_all [segOf, emitE, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind,
    AccessKind.writes, ctaEntry, ctaExit, threadEntry, threadExit, storeE, loadE, word,
    FlagReuse.flag, payload, perCta]

/-- No occurrence between the publication (20) and the consumption's wait (46) accesses the
flag word. -/
theorem instHistory_seq : ∀ k x, 20 < k → k < 46 → instHistory[k]? = some x →
    x.extendsRelease (.word word) := by
  intro k x lo hi hk
  interval_cases k <;>
  · simp only [instHistory, ev, sendG, recvG, List.map_cons, List.map_nil, List.cons_append,
      List.nil_append, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hk
    subst hk
    intro kd md acc
    cases kd <;> cases md <;> simp [segOf, emitE, Occurrence.access, Event.accesses, Bump.accesses, ctaEntry, ctaExit,
      threadEntry, threadExit, word, FlagReuse.flag, perCta] at acc

/-- **Instance (non-vacuity).** A two-rank run of `script` from all-zero memory in which every
wait fires: both CTAs' `ctaExit` waits (for `2` and `4` thread exits), all nine
`threadEntry` waits, the publication's wait for `0` and the consumption's wait for `1`. In it,
the store of thread `1` of rank `1` into rank `0` (position 5) happens before the read of
thread `0` of rank `0` (position 61), for every cell, by `visible_rf`. -/
theorem instance_visible (a14 : Assumption.simt_region_handoff) (w : CellWrites) :
    ∃ sched f, Run (lineLaunch script w) ((lineLaunch script w).initial initZ) sched f ∧
      f.history[5]? = some (.issued (lane 1 1) ⟨lane 1 1, storeE, .store (.of .nat 7)⟩) ∧
      f.history[46]? = some (.issued (lane 0 1)
        (emitE (lane 0 1) (.wait (.word word) .eq 1 (.atomic .sys .acquire)))) ∧
      f.history[61]? = some (.issued (lane 0 0) (emitE (lane 0 0) loadE)) ∧
      ∀ p, HB (lineLaunch script w) f.history p 5 61 := by
  obtain ⟨v, c, sched, f, run, inv⟩ := instance_good w
  refine ⟨sched, f, run, by rw [inv.hist]; rfl, by rw [inv.hist]; rfl, by rw [inv.hist]; rfl, ?_⟩
  intro p
  rw [inv.hist]
  exact visible_rf (cs := cta 1) (cd := cta 0) (t := 1) (d := 0) (s := 1) (u := 0)
    (i0 := 5) (i1 := 7) (i2 := 13) (i3 := 15) (i4 := 17) (i5 := 20) (i6 := 46) (i7 := 49)
    (i8 := 55) (i9 := 57) (i10 := 59) (i11 := 61) a14 perCta instHistory_rel
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide)
    rfl ⟨_, rfl⟩ ⟨_, rfl⟩ ⟨_, rfl⟩ ⟨_, rfl⟩ ⟨_, rfl⟩ ⟨_, rfl⟩ instHistory_seq ⟨_, rfl⟩ ⟨_, rfl⟩
    ⟨_, rfl⟩ ⟨_, rfl⟩ rfl p

/-- The instance history realizes `Handshake` from the store (5) to the read (61). -/
theorem instHistory_handshake : Handshake instHistory perCta (cta 1) (cta 0) word 5 61 :=
  ⟨1, 0, 1, 0, _, _, _, _, _, _, 7, 13, 15, 17, 20, 46, 49, 55, 57, 59,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, rfl, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩,
    ⟨_, rfl⟩, instHistory_seq, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, rfl⟩

/-- **Negative (#664 caveat).** On one flag word, the consumption's reset (`set 0`, relaxed: a
store) between the first publication and the second consumption ends the first publication's
release sequence (#55 D5): the second consumption reads from the second publication only. -/
theorem reset_ends_release_sequence (a b : Agent) (f : Addr) :
    ¬ ReadsFrom [.issued a (emitE a (.bump ⟨.word f, .set, 1, .atomic .sys .release⟩)),
        .issued b (emitE b (.wait (.word f) .eq 1 (.atomic .sys .acquire))),
        .issued b (emitE b (.bump ⟨.word f, .set, 0, .atomic .sys .relaxed⟩)),
        .issued a (emitE a (.wait (.word f) .eq 0 (.atomic .sys .relaxed))),
        .issued a (emitE a (.bump ⟨.word f, .set, 1, .atomic .sys .release⟩)),
        .issued b (emitE b (.wait (.word f) .eq 1 (.atomic .sys .acquire)))] 0 5 (.word f) ∧
    ReadsFrom [.issued a (emitE a (.bump ⟨.word f, .set, 1, .atomic .sys .release⟩)),
        .issued b (emitE b (.wait (.word f) .eq 1 (.atomic .sys .acquire))),
        .issued b (emitE b (.bump ⟨.word f, .set, 0, .atomic .sys .relaxed⟩)),
        .issued a (emitE a (.wait (.word f) .eq 0 (.atomic .sys .relaxed))),
        .issued a (emitE a (.bump ⟨.word f, .set, 1, .atomic .sys .release⟩)),
        .issued b (emitE b (.wait (.word f) .eq 1 (.atomic .sys .acquire)))] 4 5 (.word f) := by
  refine ⟨fun ⟨_, seq, _⟩ => ?_, ⟨by decide, fun k x lo hi _ => by omega, by simp [Counter.IsBarrier]⟩⟩
  have := seq 2 _ (by decide) (by decide) rfl .store (.atomic .sys .relaxed)
    (by simp [Occurrence.access, emitE, Event.accesses, Bump.accesses, SignalOp.kind]) rfl
  simp at this

end Instance

#axiomsClean v1_region_shape
#axiomsClean lowerSite_handoff
#axiomsClean handoff_events
#axiomsClean visible_rf
#axiomsClean visible_of_handshake
#axiomsClean v1_metadata_visible
#axiomsClean no_join_no_order
#axiomsClean hb_stays
#axiomsClean switch_closed
#axiomsClean no_join_no_order_sharp
#axiomsClean switch_join_orders
#axiomsClean instance_good
#axiomsClean instance_visible
#axiomsClean instHistory_handshake
#axiomsClean reset_ends_release_sequence
#print_trust_assumptions visible_rf
#print_trust_assumptions instance_visible
#print_trust_assumptions v1_metadata_visible
#print_trust_assumptions no_join_no_order_sharp
#print_trust_assumptions switch_join_orders

end VeriTile.Bench.AllToAllVdev2DOffset.MetadataHandoff
