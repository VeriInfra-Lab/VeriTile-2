import bench.dist.tutorials.T03.Proofs.HostPacketState
import bench.dist.tutorials.T03.Proofs.HostOverlapCursor

/-! Unsigned #1433. Count actual releases to the per-CTA entry and exit
words and the rank-local stream join. Each participant can arrive once. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.RegionHandoff
open private deliverMemory bumpMem from VeriTile.Dist.Exec
noncomputable section
open Classical

inductive Mark (n l rounds : Nat)
  | entry (q : Fin rounds) (r : PE n l)
  | exit (q : Fin rounds) (r : PE n l)
  | host (q : Fin rounds) (r : PE n l)

namespace Mark
variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}

def slot : Mark n l rounds → Addr
  | .entry q r => perCta.entry (waitCtaId q r)
  | .exit q r => perCta.exit (waitCtaId q r)
  | .host q r => hostWord q r

def need (m : Mark n l rounds) (threads : Nat) : Nat :=
  match m with
  | .entry .. => 1
  | .exit .. => threads
  | .host .. => n*l

def crew (m : Mark n l rounds) (threads : Nat) : Finset Agent :=
  match m with
  | .entry q r => {parent q r}
  | .exit q r => Finset.univ.image (fun i : Fin threads => lane q r i.val)
  | .host q r => Finset.univ.image (fun v : PE n l => Agent.cta (cta q r v))

def add (p : Addr) : Event := .bump ⟨.word p,.add,1,.atomic .gpu .release⟩
def take (p : Addr) (v : Nat) : Event := .wait (.word p) .ge v (.atomic .gpu .acquire)

theorem card (m : Mark n l rounds) (t : Nat) : (m.crew t).card = m.need t := by
  cases m with
  | entry => simp [crew,need]
  | exit q r =>
    have inj : Function.Injective (fun i : Fin t => lane q r i.val) := by
      intro i j eq; exact Fin.ext (Agent.thread.inj eq).2.2
    simp [crew,need,Finset.card_image_of_injective _ inj]
  | host q r =>
    have inj : Function.Injective (fun v : PE n l => Agent.cta (cta q r v)) :=
      fun _ _ eq => (cta_inj (Agent.cta.inj eq)).2.2
    rw [crew,Finset.card_image_of_injective _ inj]; simp [need,PE]

theorem slot_inj {m b : Mark n l rounds} (eq : m.slot = b.slot) : m = b := by
  cases m <;> cases b <;> simp [slot,perCta,waitCtaId,hostWord] at eq
  · obtain ⟨rfl,rfl,_⟩ := cta_inj eq; rfl
  · obtain ⟨rfl,rfl,_⟩ := cta_inj eq; rfl
  · obtain ⟨h,e⟩ := eq; rw [rank_inj h,Fin.ext e]

theorem word_ne (m : Mark n l rounds) (q : Fin rounds) (p : Pair n l) : m.slot ≠ word q p := by
  cases m <;> simp [slot,perCta,word,hostWord,bankName]
  split <;> simp

theorem dst_ne (m : Mark n l rounds) (q : Fin rounds) (p : Pair n l) :
    m.slot ∉ (packet k4 width q p).dst := by
  intro h
  obtain ⟨i,_,eq⟩ := List.mem_map.mp h
  cases m <;> simp [slot,perCta,addr,hostWord,bankName] at eq
  split at eq <;> exact absurd eq.2.1 (by decide)

private def byAgent (p : Addr) : Occurrence → Option Agent
  | .issued a x => if x.event = add p then some a else none
  | _ => none

def writers (p : Addr) (h : History) := h.filterMap (byAgent p)

theorem count_actual (p : Addr) (a : Agent) (h : History) :
    (writers p h).count a = ((actual a h).map Emission.event).count (add p) := by
  induction h with
  | nil => rfl
  | cons o h ih =>
    cases o with
    | segment | delivered => exact ih
    | issued b x =>
      by_cases who : b = a <;> by_cases hit : x.event = add p <;>
        simp [actual,writers,byAgent,who,hit] at ih ⊢ <;> omega

private theorem once (p : Addr) (k4 : Bool) (w : Nat) (i : Role n l rounds threads) :
    ((emits k4 w i).map Emission.event).count (add p) ≤ 1 := by
  cases i <;> simp only [emits,gate,relay,lanePoll] <;> split_ifs <;>
    simp [List.count_cons,release,add,threadEntry,threadExit,ctaEntry,ctaExit,pollEv] <;>
    split_ifs <;> simp_all [perCta,hostWord] <;> subst p <;> rename_i h <;> cases h

private theorem contributes {i : Role n l rounds threads} {m : Mark n l rounds}
    (hit : add m.slot ∈ (emits k4 width i).map Emission.event) :
    actor k4 i ∈ m.crew threads := by
  cases i with
  | put q p =>
    have eq : m.slot = (host q (issuer k4 p)).slot := by
      simp only [emits,gate,relay] at hit
      split_ifs at hit <;> simpa [add,release,pollEv,slot] using hit
    rw [slot_inj eq]
    exact Finset.mem_image.mpr ⟨target k4 p,Finset.mem_univ _,rfl⟩
  | wait q r =>
    have eq : m.slot = (entry q r).slot ∨ m.slot = (host q r).slot := by
      simp only [emits,gate] at hit
      split_ifs at hit <;> simpa [add,release,ctaEntry,ctaExit,slot] using hit
    rcases eq with e | e
    · rw [slot_inj e]; simp [crew,actor]
    · rw [slot_inj e]; exact Finset.mem_image.mpr ⟨r,Finset.mem_univ _,rfl⟩
  | poll q r t =>
    have eq : m.slot = (exit q r).slot := by
      simp only [emits,lanePoll] at hit
      split_ifs at hit <;> simpa [add,threadEntry,threadExit,pollEv,slot] using hit
    rw [slot_inj eq]; exact Finset.mem_image.mpr ⟨t,Finset.mem_univ _,rfl⟩

private def Valid (p : Addr) (a : Agent) (x : Emission) :=
  (x.event = add p ∧ x.actor = a) ∨
    (∀ k md, (k,p,md) ∈ x.event.accesses → k.writes = Bool.true → False)

private theorem valid_emit {i : Role n l rounds threads} {x : Emission}
    (p : Addr) (hit : x ∈ emits k4 width i) : Valid p (actor k4 i) x := by
  have skip (a c cmp v mode) : Valid p a ⟨a,.wait c cmp v mode,.noValue⟩ := by
    right; intro k md h wr; cases c <;> simp [Event.accesses] at h
    cases h.1; cases wr
  have inc (a r) : Valid p a ⟨a,add r,.noValue⟩ := by
    by_cases eq : r = p
    · exact .inl ⟨by rw [eq],rfl⟩
    right; intro k md h wr
    simp [add,Event.accesses,Bump.accesses,Ne.symm eq] at h
  cases i <;> simp only [emits,gate,relay,lanePoll] at hit
  all_goals
    split_ifs at hit <;> simp at hit
    repeat' first | (rcases hit with hit|hit) | (subst x)
    all_goals first | exact skip .. | exact inc .. | right
    all_goals
      intro k md h wr
      cases k <;> simp [Event.accesses,Bump.accesses,pollEv,AccessKind.writes] at wr h

private theorem not_add {x : Emission} {p : Addr}
    (off : ∀ k md, (k,p,md) ∈ x.event.accesses → k.writes = Bool.true → False) :
    x.event ≠ add p := by
  intro eq; rw [eq] at off
  exact off .update (.atomic .gpu .release) (.head _) rfl

private theorem one_fire {a : Agent} {x : Emission} {s : Machine} {m pend v p}
    {L : Launch Nat} (inv : (s.mem.cell p).readAs .nat = some (writers p s.history).length)
    (ok : Valid p a x) (fire : Fire L s x m pend v) :
    (m.cell p).readAs .nat = some (writers p (s.history ++ [.issued a x])).length := by
  rcases ok with ⟨eq,actor⟩|off
  · clear actor
    cases fire <;> try cases eq
    · rename_i old read
      have before : (s.mem.cell p).readAs .nat = some old := read rfl
      rw [inv] at before
      cases before
      simp [bumpMem,SignalOp.apply,CellWrites.read_same,writers,byAgent,add]
    · rename_i old read
      change (s.mem.cell p).readAs .nat = _ at read
      rw [inv] at read
      cases read
      simp [CellWrites.read_same,writers,byAgent,add]
  · have cell : m.cell p = s.mem.cell p := by
      cases fire with
      | store b q mode value | update b q mode value | discardAdd b q value mode =>
        apply L.cells.read_other; intro same; subst q
        exact off _ _ (.head _) rfl
      | bump b op old _ =>
        unfold bumpMem
        split
        · rename_i q eq
          apply L.cells.read_other; intro same; subst q
          exact off op.op.kind op.mode (by simp [Event.accesses,Bump.accesses,eq])
            (by cases op.op <;> rfl)
        · rfl
      | _ => rfl
    rw [cell,inv]
    simp [writers,byAgent,not_add off]

variable {init : DistState} {cs : Schedule} {f : Config Nat}
local notation "L" => launch n l rounds k4 width threads reach w

private theorem cover (run : Run L ((L).initial init) cs f) (m : Mark n l rounds)
    {h : History} (sub : List.Sublist h f.history) :
    (m.need threads ≤ (writers m.slot h).length ↔
      ∀ a ∈ m.crew threads, add m.slot ∈ (actual a h).map Emission.event) := by
  have belongs {a} (mem : a ∈ writers m.slot h) :
      ∃ i : Role n l rounds threads, a = actor k4 i ∧ add m.slot ∈ (emits k4 width i).map Emission.event := by
    rw [← List.count_pos_iff,count_actual,List.count_pos_iff] at mem
    obtain ⟨x,hx,eq⟩ := List.mem_map.mp mem
    obtain ⟨i,e,ok⟩ := role_of_issued run (sub.subset (actual_mem_iff.mp hx))
    exact ⟨i,e.symm,List.mem_map.mpr ⟨x,ok,eq⟩⟩
  have unique : (writers m.slot h).Nodup := by
    rw [List.nodup_iff_count_le_one]
    intro a
    by_cases ha : a ∈ writers m.slot h
    · obtain ⟨i,rfl,_⟩ := belongs ha
      have pre : List.Sublist (actual (actor k4 i) h) (actual (actor k4 i) f.history) := List.Sublist.filterMap _ sub
      rw [count_actual]
      exact le_trans (List.Sublist.count_le _ ((pre.trans (actual_prefix run i).sublist).map _))
        (once _ _ _ _)
    · rw [List.count_eq_zero_of_not_mem ha]; decide
  have inside : (writers m.slot h).toFinset ⊆ m.crew threads := by
    intro a ha
    obtain ⟨i,rfl,hit⟩ := belongs (List.mem_toFinset.mp ha)
    exact contributes hit
  rw [← m.card,← List.toFinset_card_of_nodup unique]
  have back (a) : add m.slot ∈ (actual a h).map Emission.event ↔ a ∈ (writers m.slot h).toFinset := by
    rw [List.mem_toFinset,← List.count_pos_iff,← List.count_pos_iff,count_actual]
  simp_rw [back]
  exact ⟨fun ge => (Finset.eq_of_subset_of_card_le inside ge).symm.subset,
    fun all => Finset.card_le_card (fun {a} ha => all a ha)⟩

private structure Trace (p : Addr) (h : History) (s : DistState) : Prop where
  count : (s.cell p).readAs .nat = some (writers p h).length
  monotone : ∀ o ∈ h, o.extendsRelease (.word p)
  passed : ∀ j b v, (h[j]? >>= Occurrence.event?) = some (b,take p v) →
    v ≤ (writers p (h.take j)).length

private theorem Trace.push {p h s} (inv : Trace p h s) {o : Occurrence} {t : DistState}
    (cell : (t.cell p).readAs .nat = some (writers p (h ++ [o])).length)
    (step : o.extendsRelease (.word p))
    (ok : ∀ a n, o.event? = some (a,take p n) → n ≤ (writers p h).length) :
    Trace p (h ++ [o]) t := by
  refine ⟨cell,?_,?_⟩
  · intro x hx
    rcases List.mem_append.mp hx with left | right
    · exact inv.monotone _ left
    · rwa [List.mem_singleton.mp right]
  intro j a n hit
  by_cases prev : j < h.length
  · rw [List.getElem?_append_left prev] at hit
    rw [List.take_append_of_le_length prev.le]
    exact inv.passed _ _ _ hit
  · have lt := (List.getElem?_eq_some_iff.mp (Option.bind_eq_some_iff.mp hit).choose_spec.1).choose
    simp only [List.length_append,List.length_singleton] at lt
    have eq : j = h.length := by omega
    subst j
    rw [List.getElem?_append_right (le_refl _)] at hit
    simp only [Nat.sub_self,List.getElem?_cons_zero] at hit
    rw [List.take_append_of_le_length (le_refl _),List.take_length]
    exact ok _ _ hit

private theorem tally (run : Run L ((L).initial init) cs f) (m : Mark n l rounds)
    (zero : (init.cell m.slot).readAs .nat = some 0) :
    Trace m.slot f.history f.mem := by
  have go {s u ps ds} (seen : Run L ((L).initial init) ps s)
      (r : Run L s ds u) (inv : Trace m.slot s.history s.mem) : Trace m.slot u.history u.mem := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      apply ih (run_snoc seen st)
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        rw [code] at success
        change some old.mem = some mem at success
        cases success
        apply inv.push (ok:=fun _ _ e => by cases e)
        · simpa [writers,byAgent] using inv.count
        · intro k md acc wr
          rw [code] at acc
          cases k <;> cases md <;> simp [launch,Occurrence.access] at acc
      | @fire a h t k final vs pos _ grp =>
        obtain ⟨rfl,i,rfl,valid⟩ := waiting_script seen pos
        obtain ⟨v,fire,hist⟩ := fire_single grp
        have ok := valid_emit m.slot valid
        change Trace m.slot final.history final.mem
        rw [hist]
        apply inv.push (one_fire inv.count ok fire)
        · intro kind mode acc wr
          change (kind,m.slot,mode) ∈ h.event.accesses at acc
          rcases ok with ⟨ev,_⟩|off
          · simp [ev,add,Event.accesses,Bump.accesses] at acc
            exact ⟨acc.1,_,_,acc.2⟩
          · exact (off _ _ acc wr).elim
        · intro b n hit
          generalize final.mem = z at fire
          generalize final.pending = ps at fire
          cases fire <;> try cases hit
          rename_i oldVal read enabled _
          change (old.mem.cell m.slot).readAs .nat = _ at read
          rw [inv.count] at read; cases read
          exact enabled
      | @deliver pre post o z v eq bound =>
        obtain ⟨q,p,_,pkt⟩ := pending_packet seen (o:=o) (by rw [eq]; simp)
        have sep : ¬ PacketCell m.slot := by cases m <;> simp [PacketCell,slot,perCta,hostWord]
        apply inv.push (ok:=fun _ _ e => by cases e)
        · rw [delivery_frame sep pkt bound]
          simpa [writers,byAgent] using inv.count
        · intro k md acc wr
          change (k,m.slot,md) ∈ (Event.complete o.transfer).accesses at acc
          rw [pkt] at acc
          have ne := m.dst_ne (k4:=k4) (width:=width) q p
          cases k <;> simp [AccessKind.writes,Event.accesses,packet,signal,Bump.accesses,
            word_ne] at wr acc
          exact (ne acc.1).elim
  exact go (.nil _) run ⟨zero,by simp [Launch.initial],by simp [Launch.initial]⟩

theorem ready (run : Run L ((L).initial init) cs f) (m : Mark n l rounds)
    (zero : (init.cell m.slot).readAs .nat = some 0) :
    ∃ v : Nat, (f.mem.cell m.slot).readAs .nat = some v ∧
      (m.need threads ≤ v ↔ ∀ a ∈ m.crew threads, add m.slot ∈ (actual a f.history).map Emission.event) :=
  ⟨_,(tally run m zero).count,cover run m (List.Sublist.refl _)⟩

private theorem arrived (run : Run L ((L).initial init) cs f) (m : Mark n l rounds)
    (zero : (init.cell m.slot).readAs .nat = some 0) {a b : Agent} {j : Nat}
    (mem : a ∈ m.crew threads)
    (hit : (f.history[j]? >>= Occurrence.event?) = some (b,take m.slot (m.need threads))) :
    ∃ i, i < j ∧ (f.history[i]? >>= Occurrence.event?) = some (a,add m.slot) ∧
      add m.slot ∈ (actual a f.history).map Emission.event := by
  have count := (tally run m zero).passed _ _ _ hit
  have yes := (cover run m (List.take_sublist j _)).mp count a mem
  obtain ⟨em,hx,ev⟩ := List.mem_map.mp yes
  obtain ⟨i,h⟩ := List.mem_iff_getElem?.mp (actual_mem_iff.mp hx)
  have lt : i < j := by
    have bound := (List.getElem?_eq_some_iff.mp h).choose
    rw [List.length_take] at bound; omega
  rw [List.getElem?_take_of_lt lt] at h
  have earlier := List.mem_of_getElem? h
  obtain ⟨r,eq,emits_⟩ := role_of_issued run earlier
  have valid := valid_emit m.slot emits_
  rw [eq] at valid
  have who := valid.resolve_right (fun off => not_add off ev)
  refine ⟨i,lt,?_,List.mem_map.mpr ⟨_,actual_mem_iff.mpr earlier,ev⟩⟩
  rw [h]; simp [Occurrence.event?,who.2,ev]

theorem before (run : Run L ((L).initial init) cs f) (m : Mark n l rounds)
    (zero : (init.cell m.slot).readAs .nat = some 0) {a b : Agent}
    (hit : take m.slot (m.need threads) ∈ (actual b f.history).map Emission.event)
    (mem : a ∈ m.crew threads) :
    add m.slot ∈ (actual a f.history).map Emission.event := by
  obtain ⟨em,hx,ev⟩ := List.mem_map.mp hit
  obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp (actual_mem_iff.mp hx)
  have obs : (f.history[j]? >>= Occurrence.event?) = some (em.actor,take m.slot (m.need threads)) := by
    simp [hj,Occurrence.event?,ev]
  obtain ⟨_,_,_,h⟩ := arrived run m zero mem obs
  exact h

theorem handoff (run : Run L ((L).initial init) cs f) (m : Mark n l rounds)
    (zero : (init.cell m.slot).readAs .nat = some 0) {a b : Agent} {j : Nat}
    (mem : a ∈ m.crew threads) (same : a.rankOf = b.rankOf)
    (hit : (f.history[j]? >>= Occurrence.event?) = some (b,take m.slot (m.need threads))) :
    ∃ i, i < j ∧ (f.history[i]? >>= Occurrence.event?) = some (a,add m.slot) ∧
      add m.slot ∈ (actual a f.history).map Emission.event ∧ ∀ p, HB L f.history p i j := by
  obtain ⟨i,lt,rel,issued_⟩ := arrived run m zero mem hit
  refine ⟨i,lt,rel,issued_,fun p => ?_⟩
  have edge : SyncEdge (L).reach p (a,add m.slot) (b,take m.slot (m.need threads)) :=
    ⟨.word m.slot,.atomic .gpu .release,.atomic .gpu .acquire,rfl,rfl,
      by simp [Mode.Pairs,MemOrder.releases,MemOrder.acquires,Scope.covers,same]⟩
  exact edge.hb_of_readsFrom rel hit (c:=.word m.slot) (m:=.atomic .gpu .release) rfl
    ⟨lt,fun _ _ _ _ h => (tally run m zero).monotone _ (List.mem_of_getElem? h),by simp [Counter.IsBarrier]⟩

#axiomsClean ready
#print_trust_assumptions ready
#axiomsClean before
#print_trust_assumptions before
#axiomsClean handoff
#print_trust_assumptions handoff
end Mark

def MarkerZero {n l : Nat} (rounds : Nat) (m : DistState) :=
  ∀ t : Mark n l rounds, (m.cell t.slot).readAs .nat = some 0

end
end VeriTile.Bench.T03.RoundOrder.Grid
