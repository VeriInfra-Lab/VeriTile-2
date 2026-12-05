import bench.dist.tutorials.T08.K19Repair
import bench.dist.tutorials.T08.Contract

namespace VeriTile.Bench.T08.K19Repair
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section

/-- The code and counter loop in the compiled final-K branch of K19. -/
def epilogue (m n : Nat) : Option (List Stmt × Node) := do
  let body := producer "a" "b" "c" "ready" "counter" m n 64 128 256 64 8 4 (by decide) Bool.false
  let .loop _ _ iteration ← body.nodes[4]? | none
  let .branch _ (.code stmts :: counterLoop :: _) _ ← iteration[1]? | none
  return (stmts, counterLoop)

/-- In the complete full-width producer the two instructions immediately before
the counter cut are the BF16 accumulator cast and the concrete output store. -/
theorem source_store (m n : Nat) :
    (epilogue m n).map (fun e => e.1.take 2) = some
      [.assign .bf16 [128,256] "c" (.castFloat .real .bf16
          (.withPrecision .real .fp32 (.ref .real [128,256] "accumulator"))),
       .store .bf16 [128,256] (.blockPtr
          (.advanceBlockPtrDyn (.ref .blockPtr [128,256] "c_desc")
            [.ref .int [] "offs_am", .ref .int [] "offs_bn"]) [0,1])
          (.ref .bf16 [128,256] "c") .none] := by rfl

/-- The actual compiled post-store counter instructions and loop at the full-width
epilogue. Its caller supplies the live row, rank, N and rows-per-rank registers. -/
def publicationCut (m n : Nat) : Body :=
  let b := producer "a" "b" "c" "ready" "counter" m n 64 128 256 64 8 4 (by decide) Bool.false
  let nodes := match epilogue m n with
    | some (ss, counterLoop) => [Node.code (ss.drop 2), counterLoop]
    | none => []
  {b with nodes := nodes}

def update (r chunk : Nat) := Event.access .update (Publication.word r "counter" chunk) (.atomic .gpu .acqRel)

/-- Signed offsets and N coexist with the Nat results of dl.rank and dl.num_ranks. -/
def sourceState (rank row : Nat) := ((Publication.state rank row).setReg "rank" .nat [] (Tile.scalar rank)).setReg "num_ranks" .nat [] (Tile.scalar 2)

/-- Run the full producer's post-store cursor to its RMW, return the old int32
word to that cursor and inspect the optional ready publication it issues. -/
def inspect (rank pid row : Nat) (old : MemCell) : Option (Event × MemCell × Option Event) := do
  let args := Publication.args rank pid
  let cut ← (publicationCut 256 512).start.prepare args (sourceState rank row)
  let (g,k) ← cut.next
  let .update f := (g.head.emission args.agent).data | none
  let later ← (k.resume g [some old]).prepare args cut.evaluated.state
  return (g.head.event,f old,later.next.map (·.1.head.event))

def emission (pid row : Nat) : Option Emission := do
  let args := Publication.args 0 pid
  let cut ← (publicationCut 256 512).start.prepare args (sourceState 0 row)
  let (group,_) ← cut.next
  return group.head.emission args.agent

def transform (pid row : Nat) (old : MemCell) : MemCell :=
  match (emission pid row).map (·.data) with
  | some (AccessValue.update f) => f old
  | _ => .of .nat 0

set_option maxRecDepth 16000 in
theorem source_returns :
    inspect 0 1 0 (.of .nat 0) = some (update 0 0,.of .nat 1,none) ∧
    inspect 0 1 0 (.of .nat 1) = some (update 0 0,.of .nat 2,some (Publication.set 0 0)) ∧
    inspect 0 3 0 (.of .nat 0) = some (update 0 0,.of .nat 1,none) ∧
    inspect 0 3 0 (.of .nat 1) = some (update 0 0,.of .nat 2,some (Publication.set 0 0)) ∧
    inspect 0 0 128 (.of .nat 1) = some (update 0 1,.of .nat 2,some (Publication.set 0 1)) := by
  exact ⟨by rfl',by rfl',by rfl',by rfl',by rfl'⟩

def pidFor (other : Bool) : Nat := if other then 3 else 1

def rmw (which : Bool) : Emission :=
  ⟨Overlap.worker (pidFor which),update 0 0,.update (transform (pidFor which) 0)⟩

set_option maxRecDepth 16000 in
theorem actual_rmw (which : Bool) :
    emission (pidFor which) 0 = some (rmw which) := by cases which <;> rfl'

set_option maxRecDepth 16000 in
theorem increment (which : Bool) (n : Nat) :
    transform (pidFor which) 0 (.of .nat n) = .of .nat (n+1) := by cases which <;> rfl'

/-- Count the actual returning ADD functions in this finite, isolated counter
prefix. The bound certifies the representable part of the modeled Nat words. -/
theorem finite_count (order : List Bool) (start : Nat) (fits : start + order.length < 2^31) :
    order.foldl (fun cell who => transform (pidFor who) 0 cell) (.of .nat start) =
      .of .nat (start + order.length) ∧ start + order.length < 2^31 := by
  refine ⟨?_,fits⟩
  induction order generalizing start with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons,increment, ih (start+1) (by simpa [List.length_cons, Nat.add_assoc,
      Nat.add_comm, Nat.add_left_comm] using fits)]
    apply congrArg (MemCell.of .nat)
    simp [Nat.add_comm,Nat.add_left_comm]

def afterAdd {P} (l : Launch P) (m : Machine) (who : Bool) : Machine :=
  ⟨l.cells.put m.mem Overlap.counter (transform (pidFor who) 0 (m.mem.cell Overlap.counter)),
    m.history ++ [.issued (Overlap.worker (pidFor who)) (rmw who)], m.pending⟩

def signal (who : Bool) : Emission := ⟨Overlap.worker (pidFor who),Publication.set 0 0,.noValue⟩

/-- Starting from the physical zero counter, both orders of the actual two
source CTAs return zero and one. Only the second continuation supplies SET.
The final physical ready word is one. The three signed Fire steps start at
the source publication cuts. A scheduled full-grid run is a separate obligation. -/
theorem physical_two {P} (l : Launch P) (m : Machine) (who : Bool)
    (zero : m.mem.cell Overlap.counter = .of .nat 0) :
    let a := afterAdd l m who
    let b := afterAdd l a (!who)
    let ready := l.cells.put b.mem Overlap.ready (.of .nat 1)
    Fire l m (rmw who) a.mem m.pending (some (.of .nat 0)) ∧
    Fire l a (rmw (!who)) b.mem a.pending (some (.of .nat 1)) ∧
    Fire l b (signal (!who)) ready b.pending none ∧
    inspect 0 (pidFor who) 0 (.of .nat 0) = some (update 0 0,.of .nat 1,none) ∧
    inspect 0 (pidFor (!who)) 0 (.of .nat 1) = some (update 0 0,.of .nat 2,some (Publication.set 0 0)) ∧
    ready.cell Overlap.counter = .of .nat 2 ∧ ready.cell Overlap.ready = .of .nat 1 := by
  dsimp only
  have readOne : (afterAdd l m who).mem.cell Overlap.counter = .of .nat 1 := by
    simp only [afterAdd,l.cells.read_same,zero,increment]
  have readTwo : (afterAdd l (afterAdd l m who) (!who)).mem.cell Overlap.counter = .of .nat 2 := by
    simp only [afterAdd,l.cells.read_same,zero,increment]
  refine ⟨?_,?_,?_,?_,?_,?_,l.cells.read_same ..⟩
  · rw [← zero]
    exact (Fire.update (l := l) (s := m) (Overlap.worker (pidFor who)) Overlap.counter
      (.atomic .gpu .acqRel) (transform (pidFor who) 0))
  · rw [← readOne]
    exact (Fire.update (l := l) (s := afterAdd l m who)
      (Overlap.worker (pidFor (!who))) Overlap.counter (.atomic .gpu .acqRel) (transform (pidFor (!who)) 0))
  · exact Fire.bump _ _ 0 (by intro h; cases h)
  · cases who
    · exact source_returns.1
    · exact source_returns.2.2.1
  · cases who
    · exact source_returns.2.2.2.1
    · exact source_returns.2.1
  · rw [l.cells.read_other _ _ _ _ (by decide : Overlap.counter ≠ Overlap.ready)]
    exact readTwo

private theorem po {P} (l : Launch P) {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {who : Agent} (hx : h[i]? = some x) (hy : h[j]? = some y)
    (before : i < j) (xa : x.program? = some who) (ya : y.program? = some who) :
    HB l h p i j := .single ⟨x,y,hx,hy,before,Or.inl ⟨who,xa,ya⟩⟩

/-- In a single invocation, only CUDA RMWs may write this counter between the
two returning ADDs. The two source CTAs run on the same PE. Their GPU scopes
pair at the payload, and the actual history determines the release sequence. -/
theorem earlier_update {P} (l : Launch P) (h : History) (p : Addr) (r chunk : Nat)
    (a b : Cta) (ra : a.rank = r) (rb : b.rank = r) (i j : Nat)
    (ai : (h[i]? >>= Occurrence.event?) = some (.cta a,update r chunk))
    (bj : (h[j]? >>= Occurrence.event?) = some (.cta b,update r chunk)) (lt : i < j)
    (only : ∀ k x, i < k → k < j → h[k]? = some x →
      x.extendsRelease (.word (Publication.word r "counter" chunk))) : HB l h p i j := by
  apply SyncEdge.hb_of_readsFrom (c := .word (Publication.word r "counter" chunk))
      (m := .atomic .gpu .acqRel) _ ai bj rfl ⟨lt,only,by simp [Counter.IsBarrier]⟩
  refine ⟨_,.atomic .gpu .acqRel,.atomic .gpu .acqRel,rfl,rfl,?_,?_,?_,?_⟩
  · rfl
  · rfl
  · exact ra.trans rb.symm
  · exact ra.trans rb.symm

/-- A contributor's own output store precedes the ready SET of the last CTA.
The history identifies both updates, the two program-order positions, and the
counter's intervening writes. This applies to any contributor before the last. -/
theorem store_before_publish {P} (l : Launch P) (h : History) (p : Addr) (r chunk : Nat)
    (a b : Cta) (ra : a.rank = r) (rb : b.rank = r) (s i j t : Nat)
    (reads writes : Set Addr) (stored : p ∈ writes)
    (hs : h[s]? = some (.segment (.cta a) reads writes)) (firstValue lastValue : AccessValue)
    (hi : h[i]? = some (.issued (.cta a) ⟨.cta a,update r chunk,firstValue⟩))
    (hj : h[j]? = some (.issued (.cta b) ⟨.cta b,update r chunk,lastValue⟩))
    (ht : h[t]? = some (.issued (.cta b) ⟨.cta b,Publication.set r chunk,.noValue⟩))
    (si : s < i) (ij : i < j) (jt : j < t)
    (only : ∀ k x, i < k → k < j → h[k]? = some x →
      x.extendsRelease (.word (Publication.word r "counter" chunk))) :
    (∃ x, h[s]? = some x ∧ x.access p .store .plain) ∧ HB l h p s t := by
  refine ⟨⟨_,hs,?_⟩, (po l hs hi si rfl rfl).trans ((earlier_update l h p r chunk a b ra rb i j
    (by rw [hi]; rfl) (by rw [hj]; rfl) ij only).trans (po l hj ht jt rfl rfl))⟩
  exact stored

def payload (other : Bool) := Overlap.dataCell (if other then 256 else 0)

def pairHistory (first : Bool) : History :=
  let actor := fun who => Overlap.worker (pidFor who)
  [.segment (actor first) ∅ {payload first}, .issued (actor first) (rmw first),
   .segment (actor (!first)) ∅ {payload (!first)}, .issued (actor (!first)) (rmw (!first)),
   .issued (actor (!first)) (signal (!first))]

/-- Each actual contributor's source output store is ordered before the same
ready publication in both five-occurrence histories. The two old values and
SET in those histories fire in the matching order in `physical_two`. -/
theorem both_stores {P} (l : Launch P) (first : Bool) :
    HB l (pairHistory first) (payload first) 0 4 ∧
    HB l (pairHistory first) (payload (!first)) 2 4 := by
  obtain ⟨_,early⟩ := store_before_publish l (pairHistory first) (payload first) 0 0
    ⟨0,[pidFor first]⟩ ⟨0,[pidFor (!first)]⟩ rfl rfl 0 1 3 4 ∅ {payload first}
    (by simp) rfl (.update (transform (pidFor first) 0)) (.update (transform (pidFor (!first)) 0))
    rfl rfl rfl (by decide) (by decide) (by decide) (by
      intro k x low high atK
      have : k = 2 := by omega
      subst k
      simp [pairHistory] at atK
      subst x
      intro kind mode access writes
      cases kind <;> cases mode <;> simp [Occurrence.access,Publication.word,payload,Overlap.dataCell] at access)
  exact ⟨early,po l (i := 2) (j := 4) (h := pairHistory first)
    (x := .segment (Overlap.worker (pidFor (!first))) ∅ {payload (!first)})
    (y := .issued (Overlap.worker (pidFor (!first))) (signal (!first))) rfl rfl (by decide) rfl rfl⟩

#axiomsClean source_store
#axiomsClean source_returns
#axiomsClean actual_rmw
#axiomsClean finite_count
#axiomsClean physical_two
#axiomsClean store_before_publish
#axiomsClean both_stores

end
end VeriTile.Bench.T08.K19Repair
