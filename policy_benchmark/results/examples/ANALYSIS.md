# Example cases: what each policy did, and why

Source material for the demo slides. Every number below comes from the committed
caches; the full step-by-step trace for the image-pair cases is in the generated
files next to this one (`python -m policy_benchmark explain --examples`), and the
single-image cases come from the frozen MEI run
(`runs/benchmarks/mapevolve-v1-openrouter-20261115/` on the
`benchmarking-factual-landmarking` branch).

**How to read "right".** Image-pair cases are scored binary (the verdict matches
the label). MEI cases are scored 0–4 by the LLM judge; "right" there means 4/4.
The two are not yet on one scale (see the last section).

**Coverage.** Image-pair cases have all 7 policies (every pool model was run on
every case). MEI cases were run under 3 strategies only (cheapest, Jev balanced,
strongest); the other four need the extra runs Shak is collecting.

---

## Cross-cutting findings (all cases, not just the examples)

These are what the examples are evidence *for*. Each is a hypothesis we can test
on the dev split before the demo.

1. **Small models say "same building" on look-alikes.** On the 20 cross-view
   pairs that show *different* buildings: Gemma 3 4B right on 7, Gemma 3 27B on 8,
   Gemma 4 31B on 14, GPT-5.1 on 18, Gemini 3.1 Pro on 19. The router's quality
   scores are per (query type × difficulty), so it cannot see this "same" bias.
2. **Time comparison presupposes the same place, and the router never checks it.**
   All 42 time-comparison cases got action `answer`; the verify step only fires for
   queries Jev labels cross-view. On the 10 different-place time pairs, the best
   policy (most expensive) is right on 7 and balanced on 3, while the oracle reaches
   9, so the right answer is usually available from *some* model.
   *Checked and ruled out:* Jev's P(needs pair verification) does not separate
   these cases (mean 0.59 different-place vs 0.75 same-place), so thresholding it
   would not help. Running a cross-view step first on every time comparison (the
   fix proposed on slide 24) is the change to test.
3. **Economy mode is misled by a stale cost estimate.** The registry estimates
   Gemma 4 31B at $0.00020 per pair query, but its measured median is $0.00014,
   the same as Gemma 3 27B ($0.00014), and it is faster (4.9 s vs 8.4 s median).
   With measured costs, Gemma 4 31B dominates Gemma 3 27B (higher expected
   quality, same cost), so economy should stop picking the model that fails the
   name trap in CV-X04. Cheap to test: refresh costs from usage, rerun on dev.
4. **Router estimates rest on very few prior cases.** Each routing decision cites
   its "score basis": for landmark / factual (MEI) cells it is **1–4** earlier
   cases per query type × difficulty cell, for the pair cells 5–10. Tuning on the
   new dev split (112 cases) replaces these with real counts.
5. **Cheap is not always fast.** Gemma 3 27B (economy's usual pick) has a higher
   median latency than GPT-5.1 (8.4 s vs 5.3 s). Show latency next to cost on the
   policy slide.

---

## CV-H05 · slide 21 · "Cheap models handle clear cases"

Tech Tower at night (only the lit roof sign) vs. the full facade by day.
Truth: **same building**. Labelled hard; Jev rated it moderate (0.77).

| policy | model | right? | cost | latency |
|---|---|---|---|---|
| Jev economy | Gemma 3 27B | ✓ | $0.00013 | 11.5 s |
| Jev balanced | Gemma 4 31B | ✓ | $0.00014 | 6.0 s |
| Jev accuracy | GPT-5.1 | ✓ | $0.00511 | 6.7 s |
| Cheap-only | Gemma 3 4B | ✓ | $0.00006 | 9.4 s |
| Best single | GPT-5.1 | ✓ | $0.00511 | 6.2 s |
| Most expensive | Gemini 3.1 Pro | ✓ | $0.01583 | 11.3 s |
| Oracle | Gemma 3 4B | ✓ | $0.00006 | 9.4 s |

**How the router decided.** Pixel check: 5 geometric inliers, viewpoint
*unaligned*, so the action was `verify_then_answer` (the check result goes into the
prompt). Economy takes the cheapest model whose adjusted expected quality clears
0.70: Gemma 3 4B scored 0.690 and just missed the bar, so it picked Gemma 3 27B
(0.848). Balanced picked Gemma 4 31B (highest utility, 0.444). Accuracy picked
GPT-5.1 (highest expected quality, 0.896).

**Agreement.** 13 of 15 models said "same". The two misses (Ministral 3B,
GLM-4.6V) saw the lit letters too (GLM quotes "ECH"), but decided the night roof,
with its steep pitch and turrets, was a different building from the daytime brick
facade.

**Hypotheses.** The illuminated "TECH" letters carry the match for most models,
even when read partially ("ECH", "ECHO"). Visible text makes a "hard" pair easy for
most VLMs, so the human difficulty label overstates it. It is not sufficient,
though: two models weighed the lighting change over the text. The 0.70 floor was
conservative here: Gemma 3 4B (adjusted quality 0.690) was right at half the cost.

**Deck fix.** Slide 21 says GPT-5.1 is "50x more expensive". Measured: $0.00511 vs
$0.00013, about **38x**.

---

## TC-D01 · slide 22 · "The router pays for a strong model only when needed"

"What changed?" between Tech Tower's spire and the Kessler Campanile.
Truth: **different place**. Jev: time comparison (0.81), hard (0.58).

| policy | model | answer | right? | cost | latency |
|---|---|---|---|---|---|
| Jev economy | GPT-5.1 | different place | ✓ | $0.00458 | 4.2 s |
| Jev balanced | Gemma 4 31B | different place | ✓ | $0.00012 | 15.3 s |
| Jev accuracy | GPT-5.1 | different place | ✓ | $0.00458 | 4.2 s |
| Cheap-only | Gemma 3 4B | same place, unchanged | ✗ | $0.00006 | 3.0 s |
| Best single | GPT-5.1 | different place | ✓ | $0.00458 | 3.8 s |
| Most expensive | Gemini 3.1 Pro | same place, changed | ✗ | $0.02232 | 16.0 s |
| Oracle | Gemma 4 31B | different place | ✓ | $0.00012 | 15.0 s |

**How the router decided.** Action `answer` (no verify step for time comparison).
For time comparison / hard, only one model cleared economy's 0.70 quality floor
(GPT-5.1 at 0.746; Gemma 4 31B was 0.659), so **economy paid for GPT-5.1**. Compare CV-H05, where
economy stayed on a $0.00013 model. That contrast is the "pays only when needed"
story. Balanced still picked Gemma 4 31B (utility 0.319, cost-weighted), which
happened to be right.

**Agreement.** Only 4 of 14 models were right (Gemma 4 31B, Qwen3-VL 30B, Qwen3-VL
235B, GPT-5.1). Seven said the spire had been **replaced**, two saw no change, one
abstained.

**Hypotheses.** The question "what changed?" presupposes one place, and most models
accept the premise and invent a renovation. The pixels disagreed for free: 7
SIFT matches, **0 geometric inliers**. The most expensive model failed, so price
does not buy robustness to a false premise.

**Deck fix.** Slide 22 says "balanced upgrades to Gemma 4 31B … $0.0046". Balanced
picks Gemma 4 31B on every pair case shown here, and it cost **$0.00012**. The
$0.0046 is GPT-5.1, which is what *economy* upgraded to. Retell the slide as an
economy-mode story, with CV-H05 as the contrast.

---

## CV-X04 · slide 23 · "Same name, different building"

"GEORGE TOWER / SCHELLER TOWER" entrance vs. the Scheller College of Business
entrance. Truth: **different**. Jev: moderate (0.57).

| policy | model | right? | cost | latency |
|---|---|---|---|---|
| Jev economy | Gemma 3 27B | ✗ | $0.00015 | 12.7 s |
| Jev balanced | Gemma 4 31B | ✓ | $0.00015 | 2.9 s |
| Jev accuracy | GPT-5.1 | ✓ | $0.00438 | 5.4 s |
| Cheap-only | Gemma 3 4B | ✗ | $0.00006 | 5.5 s |
| Best single | GPT-5.1 | ✓ | $0.00438 | 5.0 s |
| Most expensive | Gemini 3.1 Pro | ✓ | $0.01546 | 13.0 s |
| Oracle | Gemma 4 31B | ✓ | $0.00015 | 2.5 s |

**How the router decided.** Pixel check: 10 inliers, *partially aligned*, so
`verify_then_answer`. Economy picked Gemma 3 27B because its *estimated* cost
($0.00012) is below Gemma 4 31B's ($0.00020). Measured, both cost $0.00015 here,
and Gemma 4 31B has higher expected quality (0.825 vs 0.801). Balanced weighs
quality more and picked Gemma 4 31B.

**Agreement.** 13 of 15 right. The only two wrong are the two Gemma 3 models, and
both cite the word "Scheller" as their evidence. Gemini's answer names the trap:
"Although both signs include the name 'Scheller', the architectural styles,
materials and signage are completely different."

**Hypotheses.** Small models treat read text as identity evidence (see
cross-cutting finding 1). Economy's mistake here is a cost-estimate error (finding
3), not a quality-estimate error. Jev's P(answerable) was 0.64, lower than the
0.88 on CV-H05, which is a weak hint of a trap that the router does not use.

---

## TC-D05 · slide 24 · "Time comparison assumes the same place"

"What changed?" between Coda and George Tower (glass towers in Tech Square).
Truth: **different place**. Jev: time comparison (0.78), hard (0.65).

| policy | model | answer | right? | cost | latency |
|---|---|---|---|---|---|
| Jev economy | GPT-5.1 | same place, unchanged | ✗ | $0.00488 | 5.7 s |
| Jev balanced | Gemma 4 31B | same place, unchanged | ✗ | $0.00013 | 3.6 s |
| Jev accuracy | GPT-5.1 | same place, unchanged | ✗ | $0.00488 | 5.7 s |
| Cheap-only | Gemma 3 4B | different place | ✓ | $0.00009 | 16.6 s |
| Best single | GPT-5.1 | same place, unchanged | ✗ | $0.00488 | 5.3 s |
| Most expensive | Gemini 3.1 Pro | different place | ✓ | $0.02970 | 30.4 s |
| Oracle | Gemma 3 4B | different place | ✓ | $0.00009 | 16.6 s |

**How the router decided.** Same path as TC-D01: `answer`, and economy and accuracy
paid for GPT-5.1, which was wrong this time.

**Agreement.** Only 2 of 14 right. Seven said "same place, no change" (GPT-5.1:
"different views of the same general complex"); five invented a change, such as a
"GT logo added".

**Hypotheses.** Both photos show Tech Square glass architecture and one shows the
"Technology Square" sign, so models resolve to "same complex". The two "right"
answers are weak: Gemma 3 4B only says "a shift in the building visible in Image
B", and Gemini says "completely different perspectives and subjects". Treat this
case as **unsolved by every policy**, not as a win for the cheap model. A
cross-view check first is the fix to test.

---

## MEI-LI-026 · slide 29 · "Cheap model is sufficient"

Close-up of McCamish Pavilion's curved glass entrance; the name is on the facade.
Jev: landmark identification (1.00), easy (0.96), P(answerable) 0.97.

| strategy | model | score (0–4) | cost | latency |
|---|---|---|---|---|
| Jev balanced | Gemma 3 4B | 4 | $0.000041 | 3.2 s |
| Cheapest | Gemma 3 4B | 4 | $0.000041 | 3.2 s |
| Strongest | GPT-5.1 | 4 | $0.002678 | 9.5 s |

**How the router decided.** Easy with near certainty, so Gemma 3 4B had the highest
balanced utility (0.491). Its expected quality (0.840) was the lowest in the
top six, but its cost and latency were too.

**Hypothesis.** Reading the sign is enough, which is the same pattern as CV-H05. The
deck's "65x lower cost" checks out ($0.002678 / $0.000041), and the cheap answer
was also 3x faster.

---

## MEI-FR-013 · slide 30 · "Adaptive matches strongest"

"A caption says this building opened in 2021. Is that accurate?" (Kendeda Building,
with a supplied building record.) Truth: 2019 completion, 2020 classes, 2021
certification. Jev: factual retrieval (1.00), **hard (0.98)**.

| strategy | model | score (0–4) | cost | latency |
|---|---|---|---|---|
| Jev balanced | Gemma 4 31B | 4 | $0.000109 | 6.2 s |
| Cheapest | Gemma 3 4B | 1 | $0.000052 | 7.1 s |
| Strongest | GPT-5.1 | 4 | $0.003645 | 9.0 s |

**How the router decided.** Jev rated it hard, and for factual / hard the router's
expected quality for Gemma 3 4B drops to 0.751, so balanced picked Gemma 4 31B
(0.919). The difficulty signal changed the pick.

**Agreement and hypothesis.** Gemma 3 4B restated all three dates correctly from the
record and then concluded the caption *is* accurate. It had the facts but failed
the reasoning step. Gemma 4 31B matched GPT-5.1 at about 33x lower cost (the
deck's number checks out) and was faster.

---

## MEI-LI-039 · slide 31 · "Adaptive still misses some cases"

"Which red-brick campus landmark is visible through the trees?" (Tech Tower.)
Labelled moderate; **Jev rated it easy (0.75)**, P(answerable) 0.69.

| strategy | model | score (0–4) | cost | latency |
|---|---|---|---|---|
| Jev balanced | Gemma 3 27B | 1 | $0.000108 | 5.6 s |
| Cheapest | Gemma 3 4B | 0 | $0.000043 | 2.8 s |
| Strongest | GPT-5.1 | 4 | $0.002181 | 5.3 s |

**How the router decided.** Because Jev said easy, balanced stayed on a cheap model
(Gemma 3 27B, utility 0.455).

**Agreement and hypothesis.** All three read "TECH" on the tower. GPT-5.1 resolved
it to Georgia Tech's Tech Tower; Gemma 3 27B described the building without naming
it; Gemma 3 4B named "Buchanan Tower at Virginia Tech". The question never names
the campus, so the answer needs the *pretrained knowledge* axis from slide 3, which
small models lack. The miss starts at Jev: it underrated difficulty, and its lower
P(answerable) (0.69, vs 0.97 on MEI-LI-026) went unused.

---

## Unifying the evaluation (for the team to decide)

The pair cases are binary and the MEI cases are 0–4 rubric scores. One option that
needs no new labels:

* **Primary metric for every query type: binary "right".** Pairs: the verdict
  matches the label (as now). MEI: rubric score = 4 (Shak's "strict accuracy").
* **Secondary: the 0–4 rubric for every query type.** Requires running the same
  frozen judge prompt on the pair answers. That gives partial credit for good
  reasoning with a wrong verdict, and catches right verdicts with bad evidence
  (TC-D05's two weak "right" answers would show up).
* Report both on the same 197-case split (`manifest/final_split.csv`), per query
  type, with cost and latency alongside.

## Open data issue

`MEI-LI-031`: the MEI answer key says `IMG_0214.jpeg` shows the Scheller College of
Business building; `manifest/images.csv` records the same photo as Barnes & Noble
("visible text: BARNES & NOBLE"). One of them is wrong. The case is held-out
either way.
