# Memo: Wordle Entropy Unified Codebase — Project Briefing

I'm continuing a project that began in another Claude Code session. You can't see that conversation, so this memo carries what I want you to know coming in. **Do not assume anything about the existing code yet** — I've copied the previous repo (built with OpenAI Codex) into `legacy/wordle_entropy_codex/`. Your job is to read it, decide what to keep, what to refactor, and where to plug in the missing pieces I describe below.

---

## 1. Project Goal

Build a unified Wordle entropy codebase for finding entropy-maximizing **fixed (non-adaptive) opening sequences** — pairs and triples of guesses chosen for high *joint* expected information. The premise: humans are bad at conditioning guess #2 on guess #1's feedback, so a precommitted pair (or triple, for Octordle-style multi-solve) beats "optimal #1 + human #2" in expectation. The precommit is non-binding — if guess #1 reveals an obvious answer, the human bails.

**Features the unified codebase needs:**
- Persistent state for restart (already exists in some form in the prior code).
- Truly-static computations cached, never redone.
- Maintain top-N output lists.
- Compose cleanly across the axes below.

---

## 2. Axes

The codebase needs to compose along three orthogonal axes:

| Axis | Values |
|---|---|
| **Layers** | 2 (pair) and 3 (triple) |
| **Backend** | single-threaded, multi-threaded, GPU |
| **Candidate filter** | (1) all allowed, (2) answers-only, (3) single-vowel allowed, (4) single-vowel answers |

**Important:** the candidate-filter axis is already a runtime artifact in the prior code — `--allowed-file <path>` selects the candidate set. So (1)/(2)/(3)/(4) are just different input files, not separate code paths. The single-vowel variants need an offline filter script (not yet built).

In all four modes, scoring is always against the **full** ~2314-answer list. The constraint is on guess *selection* only.

Single-vowel definition is open: AEIOU only with Y as consonant; or AEIOUY; or "≤1 vowel" (allowing zero, e.g., NYMPH/CRWTH). Pick one, document the choice, allow CLI override if cheap.

---

## 3. Empirical Timing Budget (from prior runs)

| Mode | Wall time |
|---|---|
| 2-level all-candidates, ST CPU | ~18 min |
| 3-level all-candidates, MT/GPU | ~1 week |
| 3-level answers-only | < 1 hr |
| 3-level SV-allowed | < 4 hr |
| 3-level SV-answers | ~1.5 min |

Pass A (3-level mode 1) dominates everything. All optimization attention should focus there.

Word-list sizes: N_allowed ≈ 14854, N_answers ≈ 2314, N_sv_allowed ≈ 4211, N_sv_answers ≈ 733 (Y treated as consonant).

---

## 4. Plan for Runs

**2-level:** one combined pass with dual heaps (top-N for full set, plus filtered top-N for answer-only sub-pairs) and dual-floor pruning. Marginal cost over (1)-alone is in the seconds range. Skip combining if it complicates the code; running them separately costs ~2.5% overhead, also fine.

**3-level:** three separate passes
- **Pass A:** mode (1) alone. Maximum pruning, tightest floor, no shared-floor compromise. ~1 week.
- **Pass B:** mode (2) alone, on answer-only candidate set. <1 hr.
- **Pass C:** mode (3)+(4) combined, on SV-allowed set with dual-heap output. <4 hr.

**Rationale for not combining (1)+(2) at 3-level:** the answer-answer slice would force pruning by mode-2's looser floor in those branches, and at week-long scale the unpruned overhead is non-trivial. Cleaner to run separately.

---

## 5. Pruning Bounds Discussed

Letter is **H** (entropy), inequality is **≤** with equality iff guesses independent (rarely true in Wordle).

### Bounds, in increasing tightness:

- **(A) Subadditivity:** H(G₁,…,Gₖ) ≤ Σ H(Gᵢ). The main bound. Already in prior code.
- **(B) Trivial cap:** H ≤ log₂(N_answers) ≈ 11.18 bits. Already in prior code.
- **(C) Chain rule with cached prefix:** H(G₁,…,Gₖ) ≤ H(prefix) + H(remaining marginals). Collapses to (A) at depth 2; **adds value at depth 3+** by reusing H₁₂ once per (i,j) branch. Prior code does this for triples.
- **(D) Bucket-aware marginal cap (NEW — likely not in prior code):** when you compute G's partition, you get bucket sizes {c_b}. A next guess can split a size-c bucket into at most min(243, c) sub-buckets (only 243 feedback patterns possible). So:

  > H(G_next | G) ≤ Σ_b p_b · log₂(min(243, c_b))

  - At depth 2: H(G₁,G₂) ≤ H(G₁) + bucket_sum_{G₁}, depends only on G₁ → amortized per outer loop iteration → can kill the entire G₁ branch.
  - At depth 3: H(G₁,G₂,G₃) ≤ H(G₁,G₂) + bucket_sum_{G₁,G₂}, depends only on (i,j) → can kill the whole k-loop.
  - Tighter than (B) when the partition has fat buckets; tighter than (A) when the marginal H of the next guess is loose.
  - **One free byproduct of the bincount you'd already compute for H or H₁₂.** No extra computation, just one float per row/branch.

  Use min(all available bounds) per skip test.

### What I am still digesting (per my own admission)

I've been told about (B), (C), and (D) but haven't yet internalized them all. Treat my agreement to use them as provisional. When you're ready to commit code that depends on (D), explain it once more in code comments or a short doc so I can sanity-check.

### Cross-pair tightening at depth 3 (deferred discussion item)

In the previous-codebase work, all three pairings were tried for triples — H_ab + H_c, H_ac + H_b, H_bc + H_a — and the **min** taken as the tightest pre-bound. Costs precomputing pair entropies. We never finished discussing whether the pruning gain pays for the precompute. **Park this until pass A's other optimizations are in.**

---

## 6. Iteration Order / Geometry

### Pair search (2-level)

The prior code uses **row-major** with i<j and per-row inner-break + outer-break. Standard.

We discussed switching to **anti-diagonal scan** (k = i+j ascending). The benefit:

- On anti-diagonal k, max(H_i + H_j) is monotone non-increasing in k. Single global termination test: if max sum on diagonal k ≤ floor → break globally.
- Within a diagonal, H_i + H_j is non-monotone in i, so no sub-break — but the cheap `if H_i + H_j ≤ floor: continue` test costs ~nanoseconds and skips computation. Same set of pairs computed as row-major.
- The "free linear pruning" trick: as we scan diagonals, for fixed i, the visits move j upward, so H_i + H_j is monotone *along row i's visits*. First failure at row i → mark `dead[i] = True` → skip all future visits to row i. Same for columns. One O(N) bitmap.
- Net effect: floor rises faster (best Hi+Hj pairs visited first), and every pair row-major would skip is also skipped here, plus some cross-row inversions caught earlier.

For 2-level, this is the proposed default geometry on CPU.

### Triple search (3-level)

Generalizes to **anti-hyperplane scan** (K = i+j+k ascending). Same monotonicity proof. Within a plane, no clean sub-iteration order, so you must enumerate (cheap test only) every (i,j) on the plane.

**Trade-off vs row-major:** row-major has three nested breaks (outer/middle/inner) that drop sub-cubes in O(1). Anti-hyperplane has only one global break. With **tight floor** (e.g., from prior-pass seeding), anti-hyperplane wins; with **loose floor**, row-major wins by orders of magnitude.

Since the prior-pass-floor trick is already proven in the prior codebase (the `--floor-source-mode t-1` thing), anti-hyperplane is plausible. **But this needs a calibration run.** Don't assume it beats the existing row-major + hierarchical-break approach without measuring.

---

## 7. Optimizations to Look For in the Prior Code

When you read `legacy/wordle_entropy_codex/`, expect these (some confirmed, some I'm not sure about):

- **Strict-only pruning** that guarantees exact top-50.
- **Pre-H12 suffix prune** (monotonic, kills j-tail).
- **Post-H12 singleton prune** (non-monotonic, kills individual j).
- **Inner-k bound prune** (monotonic, kills k-suffix).
- **Shared floor synchronization** across multiprocessing workers.
- **`--floor-source-mode t|t-1`** for GPU hybrid: t-1 uses prior-pass floor to decouple CPU host build from GPU result merge — closes the host-idle gap that was 20% on live floor down to ~zero. **This is the trick I want to keep.**
- **Custom CUDA kernel** for batched entropy computation.
- **Hybrid scheduler:** CPU pre-dispatch builds reduced indexed payload (drops singletons + tails), then GPU runs indexed kernel.
- **Checkpoint/resume** with elapsed-time persistence across restarts.
- **Homogenized TUI dashboard** spec across CPU/GPU/2-guess/3-guess.
- **Geometric vs hybrid GPU dispatch modes.**
- **Antidiagonal pair geometry** in GPU 2-guess (`--pair-order antidiag`) — but not in CPU.

Do not refactor blindly. Read first, identify what's solid, identify what's redundant or fragile.

---

## 8. What's NOT in the Prior Code (to be added)

- **List-curation axis:** modes (1) and (2) are runtime artifacts via `--allowed-file`. Modes (3) and (4) just need an offline single-vowel filter script that emits `data/sv_allowed.txt` and `data/sv_answers.txt`.
- **Bucket-aware bound (D)** at depth 2 and depth 3.
- **Anti-diagonal scan in CPU 2-level.**
- **Anti-hyperplane scan in CPU/GPU 3-level** (optional — only worth doing if calibration shows it beats hierarchical row-major with prior-pass-floor seeding).
- **Dual-heap output mode** for combined (1)+(2) and (3)+(4) passes (only relevant at 2-level if we choose to combine; deferred for 3-level).
- The min-of-three-pairings 3-level tightening is open and deferred.

---

## 9. Pending Items I Have Not Yet Digested

In the prior conversation, I asked about a bunch of things and acknowledged some without fully internalizing them. Specifically:

- The full implications of (B), (C), (D) — provisional agreement, may push back when seeing code.
- The anti-hyperplane vs hierarchical-row-major trade-off in 3D (no calibration done).
- The min-of-three-pairings tightening for triples.
- Whether the per-(i,j) branch computation inside the GPU kernel is "meaty enough" to amortize launch/transfer overhead — never instrumented inside the kernel, only on the host side.
- Whether bincount/unique/dense-histogram is the right innermost primitive — the prior code uses several variants.

When any of these come up in implementation, surface them so I can engage explicitly.

---

## 10. About Working With Me

- I'm a senior engineer with prior Wordle entropy projects (this is iteration 3+). Skip explanations of basic entropy / branch-and-bound / multiprocessing — engage at the level of "is this bound tighter than that one and when."
- I dump context in waves and will say "are you with me?" — read back tightly, don't pad.
- I correct directly when reasoning is off (including with cultural references — "Lou" is Big Lebowski, etc.). Update on the spot, don't defend.
- I want terse responses. Markdown tables and inline math are fine. No trailing summaries, no end-of-response recaps.
- I'll interrupt when I have more to say before wanting input — respect "I want to spew at you before I ask for views" style and just acknowledge until I ask.
- I have empirical timing data from prior runs and trust those numbers over a priori estimates.
- I make decisions; I want recommendations with tradeoffs, not menus.

---

## 11. Where to Start

1. **Read the prior repo** under `legacy/wordle_entropy_codex/`. Pay particular attention to:
   - The CUDA kernel (`*.cu`) and its Python wrapper.
   - The hybrid scheduler with `floor-source-mode`.
   - The checkpoint/resume infrastructure.
   - The TUI dashboard spec doc.
   - The strict-pruning correctness invariants.
2. **Report back** what you think is solid vs what you'd refactor, *before* writing new code.
3. We'll then settle on the new project layout: single codebase or multiple, axis composition, where the new bounds plug in.

The empirical timing budget makes pass A the only optimization-critical workload. Don't waste time tuning passes B/C/D — they're already trivial in absolute terms.
