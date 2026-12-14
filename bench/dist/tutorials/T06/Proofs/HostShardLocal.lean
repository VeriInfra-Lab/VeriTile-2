import bench.dist.tutorials.T06.Proofs.HostShardFlags

/-! Unsigned #1612. Per-rank readback from the two physical scatter inputs
through each quoted local reduction, including the own-slice copy. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open VeriTile.Bench.T05.BF16
open LocalReduction
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm)
open WholeGrid (GlobalWords)
open private passed_main from bench.dist.tutorials.T06.Proofs.HostShardScatter
open private find_event hb_path from bench.dist.tutorials.T06.Proofs.HostShardDelivery
open FullHost (k11SendSetEm k11RecvWaitEm)
open Classical

/-- Only the two senders on this node are needed for the rank's reduction. -/
def Joined (g : Shape) (s : Config Nat) (r : Fin 4) (e : Fin 2) :=
  ∀ src : Fin 2, Past s (main g (rankAt (node r) src)) (2*e.val)

theorem joined_of_starts {g m cs s} (run : Run (launch g) ((launch g).initial m) cs s)
    (r : Fin 4) (e : Fin 2)
    (sent : ∀ src : Fin 2, let q := rankAt (node r) src
      ∃ j : Nat, (s.history[j]? >>= Occurrence.event?) =
        some (main g q,(relEm (main g q) (k11Start q e)).event)) :
    Joined g s r e := by
  intro src
  obtain ⟨j,here⟩ := sent src
  exact passed_main run _ _ here

theorem rank_result {g : Shape} {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    {r e} (joined : Joined g s r e) (j : Fin g.size) :
    (reduced g.tma g.rows g.cols e s.mem).cell (result e (r,j)) = bf16Payload (words x e r j) := by
  let w := copied g.size e (initial x ambient)
  have placed : Placed x e w := by
    intro i
    unfold w copied initial
    rw [get (fun _ _ eq => (scatter_inj _ eq).1),get (input_inj _),read_written_word]
    rfl
  have agree : DistState.AgreesOn (localSet g r e) s.mem w := by
    rintro p ⟨i,who,rfl⟩
    have ready : Past s (main g (pull e i).1) (2 * e.val) := by
      simp only [pull,who]
      exact joined i.2.1
    unfold w copied initial
    rw [(scatter_inv run).filled _ _ ready,
        get (fun _ _ eq => (scatter_inj _ eq).1),get (input_inj _)]
    rfl
  exact (result_agree g r e agree j).trans (reduce_at _ placed _ _)

theorem early_value {g : Shape} {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    {r} (joined : Joined g s r 0) {mem}
    (success : (reduceCode g r 1).run s.mem = some mem) (j : Fin g.size) :
    mem.cell (Shard.source r g.size j) = bf16Payload (words x 0 r j) := by
  have here : result 0 (r,j) ∈ resultSet g r 0 := ⟨j,rfl⟩
  cases success
  rw [src_eq]
  simp only [here,if_true]
  exact rank_result run joined j

theorem late_value {g : Shape} {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    {r} (joined : Joined g s r 1) {mem}
    (success : (reduceCode g r 4).run s.mem = some mem) (j : Fin g.size) :
    mem.cell (result 1 (r,j)) = bf16Payload (words x 1 r j) ∧
    mem.cell (own (r,j)) = bf16Payload (words x 1 r j) := by
  have res : result 1 (r,j) ∈ resultSet g r 1 ∪ ownSet g r := .inl ⟨j,rfl⟩
  have out : own (r,j) ∈ resultSet g r 1 ∪ ownSet g r := .inr ⟨j,rfl⟩
  have sep : ∀ i : Slice g.size, own i ≠ result 1 (r,j) := by
    intro i eq; simp [own,ShardReaders.slot,result] at eq
  cases success
  simp only [res,out,if_true,Shape.late,copyOwn]
  rw [frame sep,get (own_inj _)]
  exact ⟨rank_result run joined j,rank_result run joined j⟩

/-- The two dispatch PCs are read from the program in the ordered launch. -/
private theorem local_early {g : Shape} {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    {r} (joined : Joined g s r 0) {f}
    (at_ : s.pc (reduce g r) = some (.ready 1))
    (next : step (launch g) s (.agent (reduce g r)) f) (j : Fin g.size) :
    f.mem.cell (Shard.source r g.size j) = bf16Payload (words x 0 r j) := by
  cases next with
  | segment pos code _ _ success =>
    rw [at_] at pos; cases pos
    rw [code,(hosts g r).2.2.2] at success
    exact early_value run joined success j
  | fire pos => rw [at_] at pos; cases pos

private theorem local_late {g : Shape} {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    {r} (joined : Joined g s r 1) {f}
    (at_ : s.pc (reduce g r) = some (.ready 4))
    (next : step (launch g) s (.agent (reduce g r)) f) (j : Fin g.size) :
    f.mem.cell (result 1 (r,j)) = bf16Payload (words x 1 r j) ∧
    f.mem.cell (own (r,j)) = bf16Payload (words x 1 r j) := by
  cases next with
  | segment pos code _ _ success =>
    rw [at_] at pos; cases pos
    rw [code,(hosts g r).2.2.2] at success
    exact late_value run joined success j
  | fire pos => rw [at_] at pos; cases pos

/-- The matching rank's scatter release lies before the native flag wait,
including the second use of the physical flag. -/
theorem peer_start {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {n d src e j} (seen : atEm f.history j (k11RecvWaitEm n d src e)) :
    let q := rankAt n src
    ∃ i, atEm f.history i (relEm (main g q) (k11Start q e)) ∧
      ∀ p, HB (launch g) f.history p i j := by
  intro q
  have cause : ∃ i a, atEm f.history i (k11SendSetEm n d src a) ∧
      e.val ≤ a.val ∧ ∀ p, HB (launch g) f.history p i j := by
    fin_cases e
    · obtain ⟨i,a,_,ev,hb,_⟩ := recv_from run seen
      exact ⟨i,a,ev,Nat.zero_le _,hb⟩
    · obtain ⟨i,ev,hb⟩ := second_round run seen
      exact ⟨i,1,ev,le_rfl,hb⟩
  obtain ⟨i,a,ev,le,hb⟩ := cause
  obtain ⟨k,ki,acq⟩ := send_started run ev
  obtain ⟨w,rel,startHB⟩ := handoff run (.start q a) (b:=k11Lane q a (small d)) rfl (j:=k) acq
  have seq (p : Addr) : HB (launch g) f.history p w j :=
    HB.trans (startHB p) (HB.trans
      (hb_path run acq ev (fun _ h => by cases h) (fun _ h => by cases h) ki p) (hb p))
  by_cases same : e = a
  · subst a; exact ⟨w,rel,seq⟩
  have lt : e.val < a.val := lt_of_le_of_ne le (fun eq => same (Fin.ext eq))
  have first : e = 0 := Fin.ext (by change e.val = 0; omega)
  have last : a = 1 := Fin.ext (by change a.val = 1; omega)
  subst e a
  have earlier : [(relEm (main g q) (k11Start q 0)).event,(acqEm (main g q) (k11Done q 0) 128).event]
      <+: events (main g q) (f.history.take w) := by
    refine earlier_log run (after:=[(acqEm (main g q) (k11Done q 1) 128).event])
      (script_prefix (hosts g q).1 (hosts g q).2.1 run) ?_ (fun _ h => by cases h) rel
    simp [relEm,acqEm,k11Start]
  obtain ⟨u,uw,atZero⟩ := find_event run (earlier.subset (.head _))
  exact ⟨u,atZero,fun p => HB.trans
    (hb_path run atZero rel (fun _ h => by cases h) (fun _ h => by cases h) uw p) (seq p)⟩

theorem cross_rank {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (e src : Fin 2) {j}
    (join : atEm f.history j (acqEm (reduce g r) (k11Done r e) 128)) :
    let q := rankAt (node r) src
    ∃ i, atEm f.history i (relEm (main g q) (k11Start q e)) ∧
      ∀ p, HB (launch g) f.history p i j := by
  intro q
  obtain ⟨k,release,hb⟩ := handoff run (.returned r e (small src)) (b:=reduce g r) rfl (j:=j) join
  have atEnd : atEm f.history k (ended (node r) (localRank r) src e) := by
    unfold ended
    rw [FullHost.rankAt_node_local]
    exact release
  obtain ⟨u,v,uv,vk,wait,_⟩ := recv_ended run atEnd
  obtain ⟨i,atStart,first⟩ := peer_start run wait
  exact ⟨i,atStart,fun p => HB.trans (first p) (HB.trans
    (hb_path run wait atEnd (fun _ h => by cases h) (fun _ h => by cases h) (uv.trans vk) p) (hb p))⟩

private theorem reduce_join {g : Shape} {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    (r : Fin 4) (e : Fin 2)
    (at_ : s.pc (reduce g r) = some (.ready (1 + 3 * e.val))) : Joined g s r e := by
  have mem : (acqEm (reduce g r) (k11Done r e) 128).event ∈ events (reduce g r) s.history := by
    rcases (trace_of_path (hosts g r).2.2.1 (hosts g r).2.2.2 run).1 with ⟨off,_⟩|⟨i,eq,pos⟩
    · rw [at_] at off; cases off
    rw [at_] at pos
    rcases pos with ready|⟨_,_,_,bad⟩
    · cases ready
      rw [eq]
      fin_cases e <;> simp [logOf]
    · cases bad
  have in_all : (acqEm (reduce g r) (k11Done r e) 128).event ∈
      events (reduce g r) (s.history.take s.history.length) := by simpa using mem
  obtain ⟨j,_,ev⟩ := find_event run in_all
  apply joined_of_starts run r e
  intro src
  obtain ⟨i,hit,_⟩ := cross_rank run r e src (j:=j) ev
  exact ⟨i,hit⟩

/-- The actual PC 1 step computes every source word of the outgoing K12
packet, with no placement or numeric premise on the input words. -/
theorem outgoing {g : Shape} {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    {r f} (at_ : s.pc (reduce g r) = some (.ready 1))
    (next : step (launch g) s (.agent (reduce g r)) f) (j : Fin g.size) :
    f.mem.cell (Shard.source r g.size j) = bf16Payload (words x 0 r j) :=
  local_early run (reduce_join run r 0 at_) at_ next j

/-- The actual PC 4 step computes the local result and its own-slice copy
from the second use of the same physical K11 flags. -/
theorem copied_local {g : Shape} {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    {r f} (at_ : s.pc (reduce g r) = some (.ready 4))
    (next : step (launch g) s (.agent (reduce g r)) f) (j : Fin g.size) :
    f.mem.cell (result 1 (r,j)) = bf16Payload (words x 1 r j) ∧
    f.mem.cell (own (r,j)) = bf16Payload (words x 1 r j) :=
  local_late run (reduce_join run r 1 at_) at_ next j

open private wait_const past_segment from bench.dist.tutorials.T06.Proofs.HostShardScatter
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private transferFrame from bench.dist.tutorials.T06.Proofs.HostShardHandoff

/-- The outgoing packet's source or the local slice at the receiving rank. -/
def homeCell (r : Fin 4) (e : Fin 2) {n} (j : Fin n) :=
  if e = 0 then result 0 (r,j) else own (r,j)

private theorem home_only {g a pc seg} (kind : SegmentKind g a pc seg)
    {s r e} {j : Fin g.size} (wr : homeCell r e j ∈ seg.writes s) :
    a = reduce g r ∧ pc = 1 + 3 * e.val := by
  cases kind with
  | scatter _ _ _ _ code =>
    subst seg
    obtain ⟨_,_,eq⟩ := wr
    fin_cases e <;> simp [homeCell,scatter,result,own,ShardReaders.slot] at eq
  | early q who isPC code =>
    subst seg
    obtain ⟨i,eq⟩ := wr
    fin_cases e
    · obtain ⟨rfl,rfl⟩ := Prod.mk.inj (result_inj _ eq).1
      exact ⟨who,isPC⟩
    · simp [homeCell,result,own,ShardReaders.slot] at eq
  | late q who isPC code =>
    subst seg
    rcases wr with ⟨i,eq⟩|⟨i,eq⟩
    · fin_cases e
      · have bad : (1 : Fin 2) = 0 := (result_inj _ eq).2
        contradiction
      · simp [homeCell,result,own,ShardReaders.slot] at eq
    · fin_cases e
      · simp [homeCell,result,own,ShardReaders.slot] at eq
      · obtain ⟨rfl,rfl⟩ := Prod.mk.inj (own_inj _ eq)
        exact ⟨who,isPC⟩
  | read _ _ _ _ code =>
    subst seg
    obtain ⟨_,_,eq⟩ := wr
    fin_cases e <;> simp [homeCell,ShardReaders.output,result,own,ShardReaders.slot] at eq
  | idle code => subst seg; cases wr

private theorem home_delivery {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {o : Outstanding} {b} (pending : o ∈ f.pending) (bound : o.transfer.completion = some b)
    (old : Nat) (r e) (j : Fin g.size) :
    (deliverMemory (launch g).cells f.toMachine o b old).cell (homeCell r e j) =
      f.mem.cell (homeCell r e j) := by
  fin_cases e
  · exact delivery_frame run pending bound old (by simp [homeCell,result])
  obtain ⟨q,_,packet⟩ := pending_kind run pending
  rw [packet,WholeGrid.packet_completion] at bound
  cases bound
  simp only [deliverMemory,bumpMem,Shard.finished]
  apply transferFrame
  intro v h
  have dst : own (r,j) ∈ o.transfer.dst := (List.of_mem_zip h).1
  rw [packet,WholeGrid.packet_dst] at dst
  obtain ⟨k,lt,eq⟩ := List.mem_map.mp dst
  have space := congrArg Addr.space eq
  rw [WholeGrid.dest_space] at space
  have match_ : ShardReaders.peer q = r := Fin.ext (Space.global.inj space)
  subst r
  exact WholeGrid.separate_own_dest _ _ j ⟨k,List.mem_range.mp lt⟩ (by rw [WholeGrid.peer_peer]; exact eq.symm)

/-- Both partial sums persist under later deliveries, reader segments,
marker updates and arbitrary interleavings of other ranks. -/
theorem resident {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (e : Fin 2) (j : Fin g.size)
    (past : Past f (reduce g r) (1 + 3 * e.val)) :
    f.mem.cell (homeCell r e j) = bf16Payload (words x e r j) := by
  let ok (s : Config Nat) := Past s (reduce g r) (1 + 3 * e.val) →
    s.mem.cell (homeCell r e j) = bf16Payload (words x e r j)
  have go {s z ds ps} (seen : Run (launch g) ((launch g).initial (boot g x ambient)) ps s)
      (rest : Run (launch g) s ds z) (inv : ok s) : ok z := by
    induction rest generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      have pre := appendRuns' seen (.cons st (.nil _))
      apply ih pre
      intro ready
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        have kind : SegmentKind g a pc seg := code.symm ▸ segment_kind g a pc (active_of_pc seen at_)
        by_cases same : a = reduce g r ∧ pc = 1 + 3 * e.val
        · obtain ⟨actor,time⟩ := same
          subst actor time
          rw [code,(hosts g r).2.2.2] at success
          have joined := reduce_join seen r e at_
          fin_cases e
          · change mem.cell (result 0 (r,j)) = _
            rw [← src_eq]
            exact early_value seen joined success j
          · exact (late_value seen joined success j).2
        apply Eq.trans (Segment.frame (code.symm ▸ (sound g).footprints a pc) success
          (fun wr => same (home_only kind wr)))
        apply inv
        by_cases actor : a = reduce g r
        · subst actor
          unfold Past at ready
          simp only [Function.update_self,(hosts g r).2.2.2] at ready
          unfold reducePath at ready
          exact (past_segment at_ (by change 1 + 3 * e.val ≤ 5; omega) ready).resolve_right
            (fun eq => same ⟨rfl,eq.symm⟩)
        · simpa only [Past,Function.update_of_ne (Ne.symm actor)] using ready
      | @fire a h t k final vs at_ _ grp =>
        have hp : dataCell (homeCell r e j) := by
          fin_cases e <;> exact ⟨rfl,by simp [homeCell,result,own,ShardReaders.slot]⟩
        apply Eq.trans (group_frame pre grp (fun _ mem => mem) hp)
        apply inv
        by_cases actor : a = reduce g r
        · subst actor
          have hconst := wait_const seen (hosts g r).2.2.1 (hosts g r).2.2.2 at_ vs
          simpa only [Past,Function.update_self,at_,hconst] using ready
        · simpa only [Past,Function.update_of_ne (Ne.symm actor)] using ready
      | @deliver pre post o b value outstanding bound =>
        have pend : o ∈ old.pending := by rw [outstanding]; simp
        exact (home_delivery seen pend bound value r e j).trans (inv ready)
  apply go (.nil _) run _ past
  intro bad
  simp [Past,Launch.initial,(hosts g r).2.2.1] at bad

#axiomsClean joined_of_starts
#print_trust_assumptions joined_of_starts
#axiomsClean rank_result
#print_trust_assumptions rank_result
#axiomsClean early_value
#print_trust_assumptions early_value
#axiomsClean late_value
#print_trust_assumptions late_value
#axiomsClean peer_start
#print_trust_assumptions peer_start
#axiomsClean cross_rank
#print_trust_assumptions cross_rank
#axiomsClean outgoing
#print_trust_assumptions outgoing
#axiomsClean copied_local
#print_trust_assumptions copied_local
#axiomsClean resident
#print_trust_assumptions resident
end VeriTile.Bench.T06.HostShard.Stream
