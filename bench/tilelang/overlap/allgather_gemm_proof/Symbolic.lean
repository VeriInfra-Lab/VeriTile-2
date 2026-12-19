import bench.tilelang.overlap.allgather_gemm.Contract
import VeriTile.Equiv.ChunkedMulti
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! K-S.3. Single-destination chunk projection for an arbitrary number of
ranks. One producer publishes snapshots of immutable source shards in cyclic
order. One receiver executes the local row alongside its first remote row.
The public S4 proof uses the actual cell observations of the eager consumer.
It does not identify this projection with a simultaneous multi-CTA launch. -/

namespace VeriTile.Bench.TileScale.AllGatherGemm.Symbolic

open VeriTile.Triton VeriTile.Dist VeriTile.Equiv.ChunkedMulti
open VeriTile.Bench.TileScale.AllGatherGemm.Contract
noncomputable section

variable {n : Nat}

abbrev Shards (n : Nat) := RankTensor (n + 2) (TileIndex [1, 2])
abbrev Weights (n : Nat) := RankTensor (n + 2) (TileIndex [2, 1])

/-- One local A row and one local B column per rank. Remote slots are stale,
all signal words are zero, and the output is initially untyped as a real. -/
def initial (A : Shards n) (B : Weights n) : DistState where
  numRanks := n + 2
  context := agInit.context
  cell p := match p.space with
    | .global t =>
      if h : t < n + 2 then
        let r : Fin (n + 2) := ⟨t,h⟩
        if p.region = "ag_buffer" then
          if p.offset = t * 2 then .real (A r (0, 0, PUnit.unit))
          else if p.offset = t * 2 + 1 then .real (A r (0, 1, PUnit.unit))
          else .real 99
        else if p.region = "B" then
          .real (B r ((if p.offset = 0 then 0 else 1), 0, PUnit.unit))
        else .of .nat 0
      else .of .nat 0
    | _ => .of .nat 0

theorem source_cell (A : Shards n) (B : Weights n) (q : Fin (n + 2)) (k : Fin 2) :
    (initial A B).cell (agAddr q.val q.val k.val) = .real (A q (0, k, PUnit.unit)) := by
  fin_cases k <;> simp [initial, agAddr]

def sources (r : Fin (n + 2)) :=
  ((List.finRange (n + 2)).map (r + ·)).filter (· ≠ r)

theorem mem_sources (r q : Fin (n + 2)) : q ∈ sources r ↔ q ≠ r := by
  simp only [sources, List.mem_filter, List.mem_map, decide_eq_true_eq]
  exact ⟨fun h => h.2, fun h => ⟨⟨q - r, by simp, by simp⟩, h⟩⟩

theorem sources_nodup (r : Fin (n + 2)) : (sources r).Nodup :=
  ((List.nodup_finRange _).map (fun _ _ e => add_left_cancel e)).filter _

private theorem next_ne (r : Fin (n + 2)) : r + 1 ≠ r := by
  intro h
  have e : (1 : Fin (n + 2)) = 0 := add_left_cancel (h.trans (add_zero r).symm)
  exact one_ne_zero e

private def realVal (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some (some x) => x
  | _ => 0

private def multiply (payload inputs : List MemCell) (index : Nat) : MemCell :=
  match payload, inputs with
  | [x,y], [b,d,u,v] =>
    let a₀ := if index = 0 then x else u
    let a₁ := if index = 0 then y else v
    .real (realVal a₀ * realVal b + realVal a₁ * realVal d)
  | _, _ => .of .nat 0

/-- The publisher scatters the two source words into the destination's
gathered row. Local inputs and the published payload are read by the
receiver at its compute cut, never taken from the reference product. -/
def chunk (A : Shards n) (B : Weights n) (r q : Fin (n + 2)) : MultiChunk where
  publisher := ⟨r.val,[0]⟩
  flag := sigAddr r.val q.val
  waitCmp := .eq
  waitVal := 1
  releaseMode := .atomic .sys .release
  acquireMode := .atomic .sys .acquire
  payload := [(agAddr r.val q.val 0, (initial A B).cell (agAddr q.val q.val 0)),
              (agAddr r.val q.val 1, (initial A B).cell (agAddr q.val q.val 1))]
  inputs := [bAddr r.val 0, bAddr r.val 1, agAddr r.val r.val 0, agAddr r.val r.val 1]
  outputs := cAddr r.val q.val :: (if q = r + 1 then [cAddr r.val r.val] else [])
  value data inputs _ i := multiply data inputs i.val

def layout (A : Shards n) (B : Weights n) (r : Fin (n + 2)) : MultiLayout :=
  ⟨[⟨r.val, [0]⟩], ⟨r.val, [2]⟩, (sources r).map (chunk A B r)⟩

/-- The existing K-S.2 launch supplies the cell store, visibility,
CTA dimensionality, reach and empty roster. -/
abbrev env := agGemmLaunch fixedVariant

variable (A : Shards n) (B : Weights n) (r : Fin (n + 2))

private theorem out_iff (q : Fin (n + 2)) (p : Addr) :
    p ∈ (chunk A B r q).outputs ↔
    p = cAddr r.val q.val ∨ (q = r + 1 ∧ p = cAddr r.val r.val) := by
  by_cases first : q = r + 1 <;> simp [chunk, first]

private theorem mem_chunk (c : MultiChunk) :
    c ∈ (layout A B r).chunks ↔ ∃ q, q ≠ r ∧ chunk A B r q = c := by
  simp [layout, mem_sources]

private theorem published_iff (q : Fin (n + 2)) (p : Addr) :
    p ∈ (chunk A B r q).flag :: (chunk A B r q).payload.map Prod.fst ↔
      p = sigAddr r.val q.val ∨ p = agAddr r.val q.val 0 ∨ p = agAddr r.val q.val 1 := by
  simp [chunk]

private theorem protocol_valid :
    (layout A B r).Valid env (initial A B) where
  canonicalWrites := rfl
  producersNodup := by simp [layout]
  different := by simp [layout]
  chunkPublisher := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp hc
    exact List.mem_singleton.mpr rfl
  dims := by
    refine ⟨fun p h => ?_, rfl⟩
    obtain rfl := List.mem_singleton.mp h
    rfl
  waitCondition := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp hc
    exact ⟨.inl rfl, Nat.zero_lt_one⟩
  modeAtomic := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp hc
    trivial
  modePairs := by
    intro c hc pv _
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp hc
    exact (Kernels.fixed_pull_scopeConsistent _ _ (sigAddr r.val q.val) _ _).1
  fresh := by
    simp only [layout, List.flatMap_map, List.nodup_flatMap]
    refine ⟨fun q _ => ?_, (sources_nodup r).imp fun {x y} ne => ?_⟩
    · simp [chunk, sigAddr, agAddr]
    · intro p hx hy
      have hy := (published_iff A B r y p).mp hy
      rcases (published_iff A B r x p).mp hx with rfl | rfl | rfl <;>
        simp [sigAddr, agAddr] at hy <;> omega
  separate := by
    intro c hc p hp h
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp hc
    obtain ⟨d, hd, hit⟩ := List.mem_flatMap.mp h
    obtain ⟨t, remote, rfl⟩ := (mem_chunk A B r d).mp hd
    rw [List.mem_append, out_iff] at hp
    rcases (published_iff A B r t p).mp hit with rfl | rfl | rfl <;>
      simp [chunk, sigAddr, cAddr, agAddr, bAddr] at hp <;> omega
  outputVisible := by
    intro c hc p hp
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp hc
    rcases (out_iff A B r q p).mp hp with rfl | ⟨_, rfl⟩ <;> exact ViewName.visible_global ..
  initial := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp hc
    simp [chunk, initial, sigAddr]
  shared := by
    intro c hc p hp
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp hc
    rcases (published_iff A B r q p).mp hp with rfl | rfl | rfl <;>
      exact ⟨⟨_, rfl⟩, ⟨trivial, .inl rfl⟩, ⟨trivial, .inl rfl⟩⟩
  localCells := by
    intro c hc p hp
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp hc
    rw [List.mem_append, out_iff] at hp
    rcases hp with h | rfl | ⟨_, rfl⟩
    · simp [chunk] at h
      rcases h with rfl | rfl | rfl | rfl <;> exact ⟨trivial, .inl rfl⟩
    all_goals exact ⟨trivial, .inl rfl⟩

/-- The canonical memory after publishing all chunks. Used only to evaluate
the normal form supplied by the eager S4 theorem. -/
private structure Inputs (s : DistState) : Prop where
  a : ∀ q : Fin (n + 2), ∀ k : Fin 2,
    s.cell (agAddr r.val q.val k.val) = .real (A q (0, k, PUnit.unit))
  b : ∀ k : Fin 2, s.cell (bAddr r.val k.val) = .real (B r (k, 0, PUnit.unit))

private theorem published_inputs :
    Inputs A B r (publishedState (layout A B r).chunks (initial A B)) := by
  have outside (q : Fin (n + 2)) (p : Addr)
      (hp : p ∈ (chunk A B r q).inputs) (remote : q ≠ r) :
      (publishedState (layout A B r).chunks (initial A B)).cell p =
        (initial A B).cell p :=
    publishedState_frame_outside ((protocol_valid A B r).separate _
      ((mem_chunk A B r _).mpr ⟨q, remote, rfl⟩) p (List.mem_append_right _ hp)) _
  constructor
  · intro q k
    by_cases localRow : q = r
    · subst q
      rw [outside (r + 1) _ (by fin_cases k <;> simp [chunk]) (next_ne r)]
      exact source_cell A B r k
    have hc := (mem_chunk A B r _).mpr ⟨q, localRow, rfl⟩
    have hp : (agAddr r.val q.val k.val, (initial A B).cell (agAddr q.val q.val k.val))
        ∈ (chunk A B r q).payload := by fin_cases k <;> simp [chunk]
    exact (publishedState_payload (protocol_valid A B r).fresh hc hp _).trans (source_cell A B q k)
  · intro k
    rw [outside (r + 1) _ (by fin_cases k <;> simp [chunk]) (next_ne r)]
    fin_cases k <;> simp [initial, bAddr]

private theorem keeps_inputs (q : Fin (n + 2)) (s : DistState) (h : Inputs A B r s) :
    Inputs A B r (applyCanonical (chunk A B r q) s) := by
  constructor
  · intro t k
    rw [applyCanonical_frame (by simp [out_iff, agAddr, cAddr])]
    exact h.a t k
  · intro k
    rw [applyCanonical_frame (by simp [out_iff, bAddr, cAddr])]
    exact h.b k

private def result (q : Fin (n + 2)) : MemCell :=
  .real (VeriTile.Dist.allGatherGemm A B r (finProdFinEquiv (q, (0 : Fin 1)), 0, PUnit.unit))

private theorem writes_result (q : Fin (n + 2)) (s : DistState) (h : Inputs A B r s)
    (t : Fin (n + 2)) (ho : cAddr r.val t.val ∈ (chunk A B r q).outputs) :
    (applyCanonical (chunk A B r q) s).cell (cAddr r.val t.val) = result A B r t := by
  have nd : (chunk A B r q).outputs.Nodup := by
    by_cases first : q = r + 1 <;> simp [chunk, first, cAddr, Fin.val_inj]
  have readA (x : Fin (n + 2)) :
      s.cell (agAddr r.val x.val 0) = .real (A x (0, 0, PUnit.unit)) ∧
      s.cell (agAddr r.val x.val 1) = .real (A x (0, 1, PUnit.unit)) :=
    ⟨h.a x 0, h.a x 1⟩
  have readB : s.cell (bAddr r.val 0) = .real (B r (0, 0, PUnit.unit)) ∧
      s.cell (bAddr r.val 1) = .real (B r (1, 0, PUnit.unit)) := ⟨h.b 0, h.b 1⟩
  obtain ⟨i, hi⟩ := List.mem_iff_get.mp ho
  rw [← show (chunk A B r q).outputs[i] = cAddr r.val t.val from hi,
      applyCanonical_mem nd]
  simp only [chunk, List.map_cons, List.map_nil, (readA q).1, (readA q).2, (readA r).1,
    (readA r).2, readB.1, readB.2, multiply, result]
  rw [allGatherGemm_apply A B r t 0 0, Fin.sum_univ_two]
  rcases i with ⟨i, bound⟩
  cases i with
  | zero =>
    have e : q = t := Fin.ext (congrArg Addr.offset hi)
    subst t
    rfl
  | succ i =>
    have first : q = r + 1 := by
      by_contra ne
      simp [chunk, ne] at bound
    simp [chunk, first] at bound
    subst i
    have e : r = t := by
      simpa [chunk, first, cAddr, Fin.val_inj] using hi
    subst t
    rfl

private theorem apply_result (cs : List MultiChunk)
    (sub : ∀ c ∈ cs, c ∈ (layout A B r).chunks)
    (s : DistState) (h : Inputs A B r s)
    (t : Fin (n + 2))
    (covered : cAddr r.val t.val ∈ cs.flatMap MultiChunk.outputs ∨
      s.cell (cAddr r.val t.val) = result A B r t) :
    (applyAll cs s).cell (cAddr r.val t.val) = result A B r t := by
  induction cs generalizing s with
  | nil => exact covered.resolve_left (by simp)
  | cons c cs ih =>
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp (sub c (List.mem_cons_self ..))
    apply ih (fun d hd => sub d (List.mem_cons_of_mem _ hd)) _
      (keeps_inputs A B r q s h)
    by_cases hit : cAddr r.val t.val ∈ (chunk A B r q).outputs
    · exact .inr (writes_result A B r q s h t hit)
    rw [applyCanonical_frame hit]
    simpa only [List.flatMap_cons, List.mem_append, hit, false_or] using covered

private theorem final_result (q : Fin (n + 2)) :
    (finalState (layout A B r).chunks (initial A B)).cell (cAddr r.val q.val) =
      result A B r q := by
  apply apply_result A B r _ (fun _ h => h) _ (published_inputs A B r)
  left
  apply List.mem_flatMap.mpr
  by_cases localRow : q = r
  · subst q
    exact ⟨_, (mem_chunk A B r _).mpr ⟨r + 1, next_ne r, rfl⟩,
      (out_iff A B r _ _).mpr (.inr ⟨rfl, rfl⟩)⟩
  · exact ⟨_, (mem_chunk A B r _).mpr ⟨q, localRow, rfl⟩,
      (out_iff A B r _ _).mpr (.inl rfl)⟩

def launch : Launch Nat :=
  (layout A B r).launch env (eager [] (layout A B r).chunks)

/-- Every complete schedule of this destination's eager receiver computes
every gathered row, including its local row, with the local column of B.
The launch has an actual completing schedule. -/
theorem receiver_correct :
    ImplementsAll (launch A B r) (initial A B) (fun f => ∀ q : Fin (n + 2),
      f.mem.cell (cAddr r.val q.val) =
        .real (VeriTile.Dist.allGatherGemm A B r (finProdFinEquiv (q, (0 : Fin 1)), 0, PUnit.unit))) ∧
    Completes (launch A B r) (initial A B) := by
  obtain ⟨safe, done, post⟩ := (layout A B r).eager_correct env (initial A B) (protocol_valid A B r)
  refine ⟨⟨safe, ?_⟩, done⟩
  intro sched f run complete q
  rw [post sched f run complete]
  exact final_result A B r q

/-- The first remote chunk is nonempty on every instance. Dropping its
wait in the receiver gives an S4 race on every rank, independently of data. -/
theorem early_races :
    ∃ c cs, (layout A B r).chunks = c :: cs ∧
      let bad := (layout A B r).launch env (eager [c] cs)
      (∃ sched f, Run bad (bad.initial (initial A B)) sched f ∧ DataRace bad f.history) ∧
      ¬ Safe bad (initial A B) := by
  have first := (mem_chunk A B r _).mpr ⟨r + 1, next_ne r, rfl⟩
  cases list : (layout A B r).chunks with
  | nil => rw [list] at first; contradiction
  | cons c cs =>
    obtain ⟨q, _, rfl⟩ := (mem_chunk A B r c).mp (by rw [list]; exact List.mem_cons_self ..)
    obtain ⟨race, _, notSafe⟩ := DropWait.dropFirstWait_races (layout A B r) env (initial A B)
      (protocol_valid A B r) list (by rfl)
    exact ⟨_, cs, rfl, race, notSafe⟩

/-! Every remote flag in the layout occurs as an issued acquire in a
completed schedule. We distinguish the waiting cursor from that event. -/

private def acquire (a : Agent) (c : MultiChunk) : Emission :=
  ⟨a, .wait (.word c.flag) c.waitCmp c.waitVal c.acquireMode, .noValue⟩

private theorem eager_wait (cs prev : List MultiChunk) (i : Nat) (c : MultiChunk)
    (entry : cs[i]? = some c) :
    ((eager prev cs)[i]? >>= MultiCut.issue) = some ((acquire (.rank 0) c).event, .noValue) := by
  induction cs generalizing prev i with
  | nil => simp at entry
  | cons d ds ih =>
    cases i with
    | zero => simp at entry; subst c; rfl
    | succ i => exact ih [d] i entry

private theorem fire_keeps {l : Launch Nat} {a s xs f vs x}
    (fire : FireGroup l a s xs f vs) (h : x ∈ s.history) : x ∈ f.history := by
  induction fire with
  | nil => exact h
  | cons _ _ _ _ _ ih => exact ih (List.mem_append_left _ h)

private def NotPassed (cs : List MultiChunk) (a : Agent) (i : Nat) (s : Config Nat) : Prop :=
  ∃ j ≤ i, s.pc a = some (.ready j) ∨
    ∃ c, cs[j]? = some c ∧ s.pc a = some (.waiting (acquire a c) [] (fun _ => j + 1))

private theorem fires {q : MultiLayout} {c : MultiChunk} {i : Nat}
    (hit : q.chunks[i]? = some c) {sched s f}
    (run : Run (q.launch env (eager [] q.chunks)) s sched f)
    (done : Complete f)
    (start : NotPassed q.chunks (.cta q.receiver) i s) :
    Occurrence.issued (.cta q.receiver) (acquire (.cta q.receiver) c) ∈ f.history := by
  let a := Agent.cta q.receiver
  let event := Occurrence.issued a (acquire a c)
  suffices ∀ {s t sched}, Run (q.launch env (eager [] q.chunks)) s sched t →
      event ∈ s.history ∨ NotPassed q.chunks a i s →
      event ∈ t.history ∨ NotPassed q.chunks a i t by
    rcases this run (.inr start) with e | ⟨j, _, hj | ⟨_, _, hj⟩⟩
    · exact e
    · rw [done.1] at hj; contradiction
    · rw [done.1] at hj; contradiction
  intro s t sched steps inv
  induction steps with
  | nil => exact inv
  | cons st _ ih =>
    apply ih
    cases st with
    | @segment b pc seg mem cursor =>
      rcases inv with e | ⟨j, le, pending⟩
      · exact .inl (List.mem_append_left _ e)
      by_cases same : a = b
      · subst same
        rcases pending with ready | ⟨_, _, waiting⟩
        · rw [ready] at cursor
          cases cursor
          have hj := lt_of_le_of_lt le (List.getElem?_eq_some_iff.mp hit).1
          have eq := List.getElem?_eq_getElem hj
          refine .inr ⟨pc, le, .inr ⟨_, eq, ?_⟩⟩
          simp only [Function.update_self, MultiLayout.launch, a, ↓reduceIte, program,
            eager_wait q.chunks [] pc _ eq, Next.cursor]
          rfl
        · rw [waiting] at cursor; cases cursor
      · right
        refine ⟨j, le, ?_⟩
        simp only [Function.update_of_ne same]
        exact pending
    | @fire b x xs k final values cursor _ fire =>
      rcases inv with e | ⟨j, le, pending⟩
      · exact .inl (fire_keeps fire e)
      by_cases same : a = b
      · subst same
        rcases pending with ready | ⟨d, entry, waiting⟩
        · rw [ready] at cursor; cases cursor
        rw [waiting] at cursor
        cases cursor
        rcases le.eq_or_lt with rfl | earlier
        · rw [hit] at entry
          cases entry
          cases fire with
          | cons _ _ _ _ rest => exact .inl (fire_keeps rest (List.mem_append_right _ (by simp [event])))
        · exact .inr ⟨j + 1, earlier, .inl (Function.update_self ..)⟩
      · right
        refine ⟨j, le, ?_⟩
        simp only [Function.update_of_ne same]
        exact pending
    | deliver =>
      rcases inv with e | p
      · exact .inl (List.mem_append_left _ e)
      · exact .inr p

/-- Each required remote wait fires, including in the completing schedule
of receiver_correct. No wait is required for the local bootstrap row. -/
theorem waits_fire {sched f}
    (run : Run (launch A B r) ((launch A B r).initial (initial A B)) sched f)
    (done : Complete f) (q : Fin (n + 2)) (remote : q ≠ r) :
    let a := Agent.cta ⟨r.val, [2]⟩
    Occurrence.issued a ⟨a, .wait (.word (sigAddr r.val q.val)) .eq 1
      (.atomic .sys .acquire), .noValue⟩ ∈ f.history := by
  have hc := (mem_chunk A B r _).mpr ⟨q, remote, rfl⟩
  obtain ⟨i, hit⟩ := List.mem_iff_getElem?.mp hc
  apply fires (q := layout A B r) hit run done
  exact ⟨0, Nat.zero_le _, .inl (by simp [launch, Launch.initial, MultiLayout.launch])⟩

private theorem disjoint_first {q : Fin (n + 2)} {cs : List MultiChunk}
    (head : (layout A B r).chunks = chunk A B r q :: cs) :
    ∀ p ∈ (chunk A B r q).outputs, p ∉ cs.flatMap MultiChunk.outputs := by
  have nd : (layout A B r).chunks.Nodup := by
    apply (sources_nodup r).map
    exact fun _ _ h => Fin.ext (congrArg (fun c : MultiChunk => c.flag.offset) h)
  rw [head, List.nodup_cons] at nd
  have hq : q ≠ r := by
    have hc : chunk A B r q ∈ (layout A B r).chunks := by rw [head]; exact List.mem_cons_self ..
    obtain ⟨t, ht, eq⟩ := (mem_chunk A B r _).mp hc
    have e : t = q := Fin.ext (congrArg (fun c : MultiChunk => c.flag.offset) eq)
    exact e ▸ ht
  intro p hp hit
  obtain ⟨d, hd, hout⟩ := List.mem_flatMap.mp hit
  obtain ⟨t, ht, rfl⟩ := (mem_chunk A B r d).mp (by rw [head]; exact List.mem_cons_of_mem _ hd)
  have ne : q ≠ t := fun eq => nd.1 (eq.symm ▸ hd)
  rw [out_iff] at hp hout
  rcases hp with rfl | ⟨_, rfl⟩ <;> simp [cAddr, Fin.val_inj] at hout <;> aesop

/-- With A = 3 and B = 1, dropping just the first wait admits a complete
schedule storing 198 from the two stale 99s in place of the correct 6.
This control works at every destination for every rank count ≥ 2. -/
theorem early_wrong :
    let a : Shards n := fun _ _ => 3
    let b : Weights n := fun _ _ => 1
    ∃ (q : Fin (n + 2)) (cs : List MultiChunk), q ≠ r ∧ (layout a b r).chunks = chunk a b r q :: cs ∧
      let bad := (layout a b r).launch env (eager [chunk a b r q] cs)
      ∃ sched f, Run bad (bad.initial (initial a b)) sched f ∧ Complete f ∧
        f.mem.cell (cAddr r.val q.val) = .real 198 ∧
        VeriTile.Dist.allGatherGemm a b r (finProdFinEquiv (q, (0 : Fin 1)), 0, PUnit.unit) = 6 := by
  intro a b
  obtain ⟨c, cs, head, _⟩ := early_races a b r
  obtain ⟨q, hq, rfl⟩ := (mem_chunk a b r c).mp (by rw [head]; exact List.mem_cons_self ..)
  obtain ⟨sched, f, run, done, write⟩ := DropWait.dropFirstWait_complete_stale
    (layout a b r) env (initial a b) (protocol_valid a b r) head (disjoint_first a b r head)
  refine ⟨q, cs, hq, head, sched, f, run, done, ?_, ?_⟩
  · rw [write _ (List.mem_cons_self ..)]
    have nd : (chunk a b r q).outputs.Nodup := by
      by_cases first : q = r + 1 <;> simp [chunk, first, cAddr, Fin.val_inj]
    have stale (k : Nat) (hk : k < 2) :
        (initial a b).cell (agAddr r.val q.val k) = .real 99 := by
      have h₀ : q.val * 2 + k ≠ r.val * 2 := by omega
      have h₁ : q.val * 2 + k ≠ r.val * 2 + 1 := by omega
      simp [initial, agAddr, h₀, h₁]
    have cell := applyCanonical_mem nd ⟨0, by simp [chunk]⟩ (initial a b)
    refine cell.trans ?_
    simp only [chunk, List.map_cons, List.map_nil, stale 0 (by decide), stale 1 (by decide)]
    have hb (k : Nat) : (initial a b).cell (bAddr r.val k) = .real 1 := by simp [initial, bAddr, b]
    rw [hb, hb]
    change MemCell.real (99 * 1 + 99 * 1) = _
    norm_num
  · rw [allGatherGemm_apply a b r q 0 0, Fin.sum_univ_two]
    norm_num [a,b]

#axiomsClean source_cell
#axiomsClean receiver_correct
#axiomsClean early_races
#axiomsClean waits_fire
#axiomsClean early_wrong
#print_trust_assumptions receiver_correct
#print_trust_assumptions early_races
#print_trust_assumptions waits_fire
#print_trust_assumptions early_wrong

end
end VeriTile.Bench.TileScale.AllGatherGemm.Symbolic
