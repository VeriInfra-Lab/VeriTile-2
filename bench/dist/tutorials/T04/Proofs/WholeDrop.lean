-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:94-276
-- Licence: MIT
-- Changes: the drop-quiet mutation of the whole lowered K6 launch: without the b1 quiet it races.
import bench.dist.tutorials.T04.Proofs.WholeCorrect

/-!
# T04 whole launch without the b1 quiet races (#1373, step 6)

The drop-quiet mutation of `WholeLaunch.launch`: with `withQuiet = false` the CTA program does
not splice the b1 quiet after the fence, and the whole dispatch launch is not race free, for
every admissible input (`whole_unquiet_racy`).

The proof reuses the simulation of `WholeSim`, which is stated for both values of `withQuiet`:
the projection without the quiet (`HostReturnGrid.launch` with `withQuiet = false`) races
(`HostReturnGrid.unquiet_header_race_and_fault`, the run behind Correct's
`hostReturn_unquiet_header_race`); `proj_matched` gives the whole run under the same
schedule; and `race_transfer_bwd` carries the race to the whole history. That direction needs
no staging argument: a projection access is the same access of the matched whole occurrence
(a staging segment's projection counterpart has no footprint, and the b1 quiet has no
access), and a whole happens-before edge is a projection edge (`hb_transfer_bwd`, the converse
of `WholeCorrect.hb_transfer`).
-/

namespace VeriTile.Bench.T04.WholeDrop
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeStage WholeInit WholeView WholeSim WholeCorrect
noncomputable section

variable {c : Bool} {bank roundCount : Nat} {count : Nat → Nat → Nat}

/-! ### Matched occurrences, read from the projection side -/

theorem evrel_symm {e₁ e₂ : Option (Agent × Event)} (h : EvRel e₁ e₂) : EvRel e₂ e₁ := by
  rcases h with h | ⟨a, b, d, cmp, n, o, h1, h2, hr⟩
  · exact Or.inl h.symm
  · exact Or.inr ⟨b, a, d, cmp, n, o, h2, h1, hr.symm⟩

theorem evr_bwd {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp) {i : Nat}
    {ae : Agent × Event} (hae : (hw[i]? >>= Occurrence.event?) = some ae) :
    EvRel (hp[i]? >>= Occurrence.event?) (some ae) := by
  have := evrel_symm (ev_at h i)
  rwa [hae] at this

/-- A projection access is the same access, by the same owner, of the matched whole occurrence. -/
theorem hm_access_bwd {o o' : Occurrence} (h : HistMatch c bank count o o') {p : Addr} {k : AccessKind}
    {m : Mode} (ha : o'.access p k m) : o.access p k m ∧ o.owner = o'.owner := by
  cases o <;> cases o' <;> simp only [HistMatch] at h
  · obtain ⟨rfl, ⟨rfl, rfl⟩ | ⟨q, rfl, rfl, rfl, -, -⟩⟩ := h
    · exact ⟨ha, rfl⟩
    · exfalso
      revert ha
      cases k <;> cases m <;> simp [Occurrence.access]
  · obtain ⟨rfl, rfl | ⟨e, -, -, d, cmp, n, mo, wt⟩⟩ := h
    · exact ⟨ha, rfl⟩
    · exfalso
      simp only [Occurrence.access] at ha
      rw [← e, wt] at ha
      simp [Event.accesses] at ha
  · obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨ha, rfl⟩

theorem hm_onlyAdds_bwd {o o' : Occurrence} (h : HistMatch c bank count o o') {cn : Counter}
    (h' : o.onlyAddsTo cn) : o'.onlyAddsTo cn := by
  cases o <;> cases o' <;> simp only [HistMatch] at h
  · obtain ⟨rfl, ⟨rfl, rfl⟩ | ⟨q, rfl, rfl, rfl, -, -⟩⟩ := h
    · exact h'
    · intro r _ hr; exact absurd hr (Set.notMem_empty r)
  · obtain ⟨rfl, rfl | ⟨e, -⟩⟩ := h
    · exact h'
    · simp only [Occurrence.onlyAddsTo] at h' ⊢; rw [← e]; exact h'
  · obtain ⟨rfl, rfl, rfl⟩ := h; exact h'

theorem hm_extends_bwd {o o' : Occurrence} (h : HistMatch c bank count o o') {cn : Counter}
    (h' : o.extendsRelease cn) : o'.extendsRelease cn := by
  cases cn
  case word r =>
    intro kd m ha hw
    exact h' kd m (hm_access_bwd h ha).1 hw
  all_goals
    simp only [Occurrence.extendsRelease] at h' ⊢
    intro e he b hb hbc
    rcases evrel_symm (hm_event h) with e' | ⟨a, b', d, cmp, n, mo, h1, -, -⟩
    · rw [e'] at he; exact h' e he b hb hbc
    · rw [h1] at he; cases he; simp [Event.bump?] at hb

/-! ### Happens-before carries over to the projection -/

theorem reads_transfer_bwd {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    {i j : Nat} {cn : Counter} (rf : ReadsFrom hw i j cn) : ReadsFrom hp i j cn := by
  refine ⟨rf.1, fun k x hik hkj hx => ?_, rf.2.2⟩
  obtain ⟨y, hy, r⟩ := rel_at h hx
  exact hm_extends_bwd r (rf.2.1 k y hik hkj hy)

private theorem counting_transfer_bwd {P₁ P₂ : Type} {l₁ : Launch P₁} {l₂ : Launch P₂} (hr : l₂.reach = l₁.reach)
    {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    {p : Addr} {i j : Nat} (e : CountingEdge l₁ hw p i j) : CountingEdge l₂ hp p i j := by
  obtain ⟨a, event, b, cn, amount, m, cmp, n, m', hij, src, bump, dst, hcmp, nb, mid, pairs⟩ := e
  have src' := (evr_bwd h src).eq (by
    intro d cmp' n' o he; rw [he] at bump; simp [Event.bump?] at bump)
  obtain ⟨b', dst', hrk, hb'⟩ := (evr_bwd h dst).some
  refine ⟨a, event, b', cn, amount, m, cmp, n, m', hij, src', bump, dst', hcmp, nb, fun k x hik hkj hx => ?_, ?_⟩
  · obtain ⟨y, hy, r⟩ := rel_at h hx
    exact hm_onlyAdds_bwd r (mid k y hik hkj hy)
  · rw [hr]; exact pairs_at (c' := cn) pairs hrk hb' (Or.inr ⟨cn, cmp, n, rfl⟩)

theorem round_transfer_bwd {P₁ P₂ : Type} {l₁ : Launch P₁} {l₂ : Launch P₂} (hr : l₂.reach = l₁.reach)
    (hro : l₂.roster = l₁.roster) (hi : l₂.initialCount = l₁.initialCount)
    {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    {p : Addr} {i j : Nat} (e : RoundEdge l₁ hw p i j) : RoundEdge l₂ hp p i j := by
  obtain ⟨cn, a, b, m, m', members, k, kind, ros, nd, ha, hb, i0, hk, hij, evi, evj, tk, arr, pairs⟩ := e
  have notq : ∀ d cmp n o, Event.wait cn .ge (k * members.length) m' ≠ .wait (.delivered d) cmp n (.shmem o) := by
    intro d cmp n o he; simp only [Event.wait.injEq] at he; rw [he.1] at kind; exact kind
  have evi' := (evr_bwd h evi).eq (by intro _ _ _ _ he; cases he)
  have evj' := (evr_bwd h evj).eq notq
  have harr : ∀ n who, ((hp.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨cn, .add, 1, m⟩)) =
      ((hw.take n).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨cn, .add, 1, m⟩)) := by
    intro n who
    exact (countP_take h _ (fun _ _ _ _ _ => by simp [Event.bump?]) n).symm
  refine ⟨cn, a, b, m, m', members, k, kind, by rw [hro]; exact ros, nd, ha, hb, by rw [hi]; exact i0, hk, hij,
    evi', evj', fun x hx ae hae bump hbump hc => ?_, ?_, by rw [hr]; exact pairs⟩
  · obtain ⟨y, hy, r⟩ := rel_mem' (List.forall₂_take j h) hx
    rcases evrel_symm (hm_event r) with e | ⟨a', b', d, cmp, n, o, h1, -, -⟩
    · rw [e] at hae; exact tk y hy ae hae bump hbump hc
    · rw [h1] at hae; cases hae; simp [Event.bump?] at hbump
  · dsimp only at arr ⊢
    simp only [harr]; exact arr

section hb
variable {wq : Bool} {reach : ShmemReach} {w : CellWrites}

/-- A direct edge of a whole history is a direct edge of the matched projection history. -/
theorem direct_transfer_bwd {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    {p : Addr} {i j : Nat} (e : DirectHB (wholeL wq c bank roundCount count reach w) hw p i j) :
    DirectHB (projL wq c bank roundCount count reach w) hp p i j := by
  have hro : (projL wq c bank roundCount count reach w).roster =
      (wholeL wq c bank roundCount count reach w).roster := rfl
  obtain ⟨x, y, hx, hy, hij, hcase⟩ := e
  obtain ⟨x', hx', rx⟩ := rel_at' h hx
  obtain ⟨y', hy', ry⟩ := rel_at' h hy
  refine ⟨x', y', hx', hy', hij, ?_⟩
  rcases hcase with ⟨a, pa, pb⟩ | round | ⟨a, t, hxe, rfl⟩ | ⟨a, b, cn, m, hxa, hyb, rel, rf, sync⟩ | count |
      ⟨a, t, s, r, n, o, hd, hsr, hr, round⟩ | ⟨a, t, s, q, r, b, o, e, hd, hdst, hcomp, cnt, hqr, hq, hr, hrank, hj, obs, pub⟩
  · left; exact ⟨a, by rw [← hm_program rx]; exact pa, by rw [← hm_program ry]; exact pb⟩
  · exact Or.inr (Or.inl (round_transfer_bwd rfl hro init_eq.symm h round))
  · right; right; left
    refine ⟨a, t, ?_, ?_⟩
    · have hae : (hw[i]? >>= Occurrence.event?) = some (a, .initiate t) := by rw [hx]; exact hxe
      have := (evr_bwd h hae).eq (by intro _ _ _ _ he; cases he)
      rw [hx'] at this; exact this
    · cases y' <;> simp only [HistMatch] at ry
      obtain ⟨rfl, rfl, rfl⟩ := ry; rfl
  · right; right; right; left
    have hxa' : (hw[i]? >>= Occurrence.event?) = some a := by rw [hx]; exact hxa
    have hyb' : (hw[j]? >>= Occurrence.event?) = some b := by rw [hy]; exact hyb
    have ea := (evr_bwd h hxa').eq (by
      intro d cmp n o he; rw [he] at rel; simp [Event.releaseOf?] at rel)
    obtain ⟨b', eb, hrk, hb'⟩ := (evr_bwd h hyb').some
    rw [hx'] at ea; rw [hy'] at eb
    obtain ⟨cc, mm, mm', r1, r2, pr⟩ := sync
    refine ⟨a, (b', b.2), cn, m, ea, eb, rel, reads_transfer_bwd h rf, cc, mm, mm', r1, r2, ?_⟩
    exact pairs_at (c' := cc) pr hrk hb' (Or.inl r2)
  · right; right; right; right; left
    exact counting_transfer_bwd rfl h count
  · right; right; right; right; right; left
    refine ⟨a, t, s, r, n, o, ?_, hsr, ?_, round_transfer_bwd rfl hro init_eq.symm h round⟩
    · rw [hx] at hd; cases hd
      cases x' <;> simp only [HistMatch] at rx
      obtain ⟨rfl, rfl, rfl⟩ := rx; exact hx'
    · exact (evr_bwd h hr).eq (by intro _ _ _ _ he; cases he)
  · right; right; right; right; right; right
    obtain ⟨o', ho', hrk, hb'⟩ := (evr_bwd h hj).some
    have hd' : hp[i]? = some (.delivered a t s) := by
      rw [hx] at hd; cases hd
      cases x' <;> simp only [HistMatch] at rx
      obtain ⟨rfl, rfl, rfl⟩ := rx; exact hx'
    refine ⟨a, t, s, q, r, b, o', e, hd', hdst, hcomp, counting_transfer_bwd rfl h cnt, hqr,
      by rw [← prog_at h q]; exact hq, by rw [← prog_at h r]; exact hr, hrank, ho', ?_, ?_⟩
    · rcases obs with obs | obs
      · exact Or.inl obs
      · exact Or.inr (by rw [hrk]; exact obs)
    · rcases pub with pub | ⟨rel, cn, m, hrel, rr, rf, sync⟩
      · exact Or.inl (counting_transfer_bwd rfl h pub)
      · right
        have er := (evr_bwd h hrel).eq (by
          intro d cmp n o he; rw [he] at rr; simp [Event.releaseOf?] at rr)
        obtain ⟨cc, mm, mm', r1, r2, pr⟩ := sync
        exact ⟨rel, cn, m, er, rr, reads_transfer_bwd h rf, cc, mm, mm', r1, r2,
          pairs_at (c' := cc) pr hrk hb' (Or.inl r2)⟩

theorem hb_transfer_bwd {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    {p : Addr} {i j : Nat} (e : HB (wholeL wq c bank roundCount count reach w) hw p i j) :
    HB (projL wq c bank roundCount count reach w) hp p i j := by
  induction e with
  | single e => exact .single (direct_transfer_bwd h e)
  | tail _ e ih => exact .tail ih (direct_transfer_bwd h e)

/-- **Races carry over to the whole launch.** A race in a projection history is a race in
the matched whole history. -/
theorem race_transfer_bwd {hw hp : List Occurrence} (h : List.Forall₂ (HistMatch c bank count) hw hp)
    (hrace : DataRace (projL wq c bank roundCount count reach w) hp) :
    DataRace (wholeL wq c bank roundCount count reach w) hw := by
  obtain ⟨i, j, x', y', p, k, k', m, m', hij, hx', hy', ax', ay', hwr, hat, hnhb⟩ := hrace
  obtain ⟨x, hx, rx⟩ := rel_at h hx'
  obtain ⟨y, hy, ry⟩ := rel_at h hy'
  obtain ⟨ax, ox⟩ := hm_access_bwd rx ax'
  obtain ⟨ay, oy⟩ := hm_access_bwd ry ay'
  exact ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, ax, ay, hwr, by rw [ox, oy]; exact hat,
    fun hb => hnhb (hb_transfer_bwd h hb)⟩

end hb

/-! ### The drop-quiet mutation -/

/-- **Without the b1 quiet the whole dispatch launch races.** For every admissible input,
the whole lowered dispatch launch with `withQuiet = false` (no b1 quiet spliced after the
fence) is not race free: the projection's run in which the host reads CTA `(0, 0)`'s first
split-header cell before its delivery has a matching whole run with the same race. -/
theorem whole_unquiet_racy {σ : DistState} {w : CellWrites}
    (adm : Admissible Bool.false bank roundCount count σ w) (reach : ShmemReach)
    (hjoin0 : HostReturnGrid.InitializedJoinWords 2 σ) :
    ¬ DRF (wholeL Bool.false Bool.false bank roundCount count reach w) σ := by
  intro drf
  obtain ⟨-, hndrf, -⟩ := HostReturnGrid.unquiet_header_race_and_fault
    (projQ Bool.false Bool.false bank roundCount count) rfl rfl adm.fits (by show 0 < 128; decide) reach w
    (stage Bool.false bank count σ) (stage_join Bool.false bank count σ hjoin0)
    (⟨0, by show 0 < 2; decide⟩, ⟨0, by show 0 < 2; decide⟩) 0 (Nat.succ_pos _)
  apply hndrf
  intro cs sp run hr
  obtain ⟨sw, runW, hsim, -⟩ := proj_matched adm reach run
  exact drf cs sw runW (race_transfer_bwd hsim.hist hr)

end

#axiomsClean evrel_symm
#axiomsClean hm_access_bwd
#axiomsClean direct_transfer_bwd
#axiomsClean hb_transfer_bwd
#axiomsClean race_transfer_bwd
#axiomsClean whole_unquiet_racy
#print_trust_assumptions whole_unquiet_racy

end VeriTile.Bench.T04.WholeDrop
