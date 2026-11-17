# Policy benchmark results

Generated 2026-11-17T02:48:13+00:00. Headline policy (pre-registered): **Jev router, economy (headline)**. Router used exactly as configured (`config/routing.yaml` ff3d8fb8168b, registry bce47ee01bb9 built 2026-11-14T04:21:51+00:00). Classifier: jev (image-aware); sources {'jev': 97}.

Baselines: Cheap-only = `GEMMA3_4B`, Best single / frontier = `OPENAI_FRONTIER_VISION`, Most expensive model = `GEMINI`.
Pool (15 models): `OPENAI_FRONTIER_VISION`, `GEMINI`, `QWEN`, `GEMMA`, `LLAMA`, `MISTRAL`, `KIMI`, `GEMMA3_4B`, `MINISTRAL_3B`, `QWEN3_VL_8B`, `QWEN3_VL_30B`, `GEMMA4_31B`, `NEMOTRON_VL`, `GLM_4_6V`, `QWEN25_VL_72B`.

## Cross-view matching (all 50 scored cases)

| Policy | Accuracy [95% CI] | Coverage | Acc. when answering | Cost / request | Latency median / p95 | Models used |
| --- | --- | --- | --- | --- | --- | --- |
| Jev router, economy (headline) | 72% [60%, 84%] | 96% | 75% | $0.00022 | 12.001s / 62.101s | GEMMA:29, GEMMA3_4B:16, GEMMA4_31B:2, NEMOTRON_VL:3 |
| Jev router, balanced | 84% [74%, 94%] | 94% | 89% | $0.00015 | 5.533s / 16.984s | GEMMA4_31B:50 |
| Jev router, accuracy | 94% [86%, 100%] | 98% | 96% | $0.00583* | 6.638s / 13.024s | GEMINI:10, GEMMA4_31B:6, GLM_4_6V:1, LLAMA:5, OPENAI_FRONTIER_VISION:28 |
| Cheap-only | 58% [44%, 72%] | 98% | 59% | $0.00008 | 5.09s / 17.048s | GEMMA3_4B:50 |
| Best single / frontier | 94% [86%, 100%] | 98% | 96% | $0.00477* | 5.396s / 6.908s | OPENAI_FRONTIER_VISION:50 |
| Most expensive model | 92% [84%, 98%] | 96% | 96% | $0.0184 | 11.582s / 25.091s | GEMINI:50 |
| Oracle (upper bound) | 100% [100%, 100%] | 100% | 100% | $0.00014 | 6.015s / 16.289s | GEMMA:6, GEMMA3_4B:29, GEMMA4_31B:10, MINISTRAL_3B:2, MISTRAL:3 |

\* includes costs estimated from registry prices (the GPT-5.1 slot uses the direct OpenAI API, so no OpenRouter usage cost is reported for it).

| Policy | Precision (same) | Recall (same) | F1 | False match on hard negatives |
| --- | --- | --- | --- | --- |
| Jev router, economy (headline) | 70% | 100% | 82% | 69% (n=16) |
| Jev router, balanced | 88% | 97% | 92% | 25% (n=16) |
| Jev router, accuracy | 94% | 100% | 97% | 12% (n=16) |
| Cheap-only | 65% | 73% | 69% | 75% (n=16) |
| Best single / frontier | 94% | 100% | 97% | 12% (n=16) |
| Most expensive model | 96% | 96% | 96% | 6% (n=16) |
| Oracle (upper bound) | 100% | 100% | 100% | 0% (n=16) |

## Time comparison (all 42 scored cases)

| Policy | Accuracy [95% CI] | Coverage | Acc. when answering | Cost / request | Latency median / p95 | Models used |
| --- | --- | --- | --- | --- | --- | --- |
| Jev router, economy (headline) | 57% [43%, 71%] | 97% | 75% | $0.00292* | 6.143s / 10.743s | GEMMA:15, GEMMA3_4B:2, NEMOTRON_VL:1, OPENAI_FRONTIER_VISION:24 |
| Jev router, balanced | 62% [48%, 76%] | 82% | 81% | $0.00014 | 7.375s / 16.743s | GEMMA:18, GEMMA4_31B:24 |
| Jev router, accuracy | 64% [50%, 79%] | 97% | 84% | $0.00431* | 5.835s / 9.582s | GEMMA:3, LLAMA:3, OPENAI_FRONTIER_VISION:36 |
| Cheap-only | 36% [21%, 50%] | 97% | 47% | $0.00007 | 10.396s / 16.61s | GEMMA3_4B:42 |
| Best single / frontier | 64% [50%, 79%] | 97% | 84% | $0.00483* | 5.188s / 7.505s | OPENAI_FRONTIER_VISION:42 |
| Most expensive model | 69% [55%, 83%] | 94% | 77% | $0.0232 | 16.168s / 30.412s | GEMINI:42 |
| Oracle (upper bound) | 95% [88%, 100%] | 100% | 97% | $0.00051 | 6.575s / 16.545s | GEMMA:4, GEMMA3_4B:17, GEMMA4_31B:12, MINISTRAL_3B:2, MISTRAL:2, QWEN:1, QWEN25_VL_72B:2, QWEN3_VL_30B:2 |

\* includes costs estimated from registry prices (the GPT-5.1 slot uses the direct OpenAI API, so no OpenRouter usage cost is reported for it).

Step 1 = same-building decision; step 2 = change decision, scored only on truly-same pairs the answer also treated as same. Changed pairs in metrics: n=1 → change detection not measurable (n=1 < 5).

| Policy | Step 1 matching acc. | Different building noticed | Step 2 change acc. (n) | False-change rate on unchanged | Correct abstention | Over-refusal |
| --- | --- | --- | --- | --- | --- | --- |
| Jev router, economy (headline) | 91% | 60% (n=10) | 78% (23) | 23% (n=22) | 0% (n=9) | 3% |
| Jev router, balanced | 87% | 30% (n=10) | 83% (23) | 14% (n=22) | 44% (n=9) | 18% |
| Jev router, accuracy | 91% | 60% (n=10) | 91% (23) | 9% (n=22) | 0% (n=9) | 3% |
| Cheap-only | 73% | 10% (n=10) | 64% (22) | 32% (n=22) | 0% (n=9) | 3% |
| Best single / frontier | 91% | 60% (n=10) | 91% (23) | 9% (n=22) | 0% (n=9) | 3% |
| Most expensive model | 97% | 70% (n=10) | 74% (23) | 27% (n=22) | 56% (n=9) | 6% |
| Oracle (upper bound) | 97% | 90% (n=10) | 100% (23) | 0% (n=22) | 89% (n=9) | 0% |

## By split

Nothing was tuned on either split; both are shown. The final report tunes on dev only.

| Query type | Policy | Dev acc. (n) | Held-out acc. (n) | Dev cost | Held-out cost |
| --- | --- | --- | --- | --- | --- |
| cross_view_matching | Jev router, economy (headline) | 82% (28) | 59% (22) | $0.00017 | $0.00029 |
| cross_view_matching | Jev router, balanced | 86% (28) | 82% (22) | $0.00015 | $0.00015 |
| cross_view_matching | Jev router, accuracy | 93% (28) | 95% (22) | $0.00585 | $0.00581 |
| cross_view_matching | Cheap-only | 64% (28) | 50% (22) | $0.00007 | $0.00008 |
| cross_view_matching | Best single / frontier | 93% (28) | 95% (22) | $0.00468 | $0.00487 |
| cross_view_matching | Most expensive model | 100% (28) | 82% (22) | $0.0185 | $0.0183 |
| cross_view_matching | Oracle (upper bound) | 100% (28) | 100% (22) | $0.00015 | $0.00013 |
| temporal_comparison | Jev router, economy (headline) | 56% (25) | 59% (17) | $0.00230 | $0.00383 |
| temporal_comparison | Jev router, balanced | 64% (25) | 59% (17) | $0.00014 | $0.00014 |
| temporal_comparison | Jev router, accuracy | 68% (25) | 59% (17) | $0.00415 | $0.00454 |
| temporal_comparison | Cheap-only | 44% (25) | 24% (17) | $0.00007 | $0.00008 |
| temporal_comparison | Best single / frontier | 68% (25) | 59% (17) | $0.00478 | $0.00489 |
| temporal_comparison | Most expensive model | 56% (25) | 88% (17) | $0.0230 | $0.0234 |
| temporal_comparison | Oracle (upper bound) | 92% (25) | 100% (17) | $0.00041 | $0.00066 |

## Headline vs. each other policy (same cases, paired)

| Query type | Versus | Accuracy difference [95% CI] | Cost difference per request [95% CI] |
| --- | --- | --- | --- |
| cross_view_matching | Jev router, balanced | -12.0 pts [-24.0 pts, -2.0 pts] | +$0.00010 [+$0.00000, +$0.00020] |
| cross_view_matching | Jev router, accuracy | -22.0 pts [-34.0 pts, -12.0 pts] | −$0.00560 [−$0.00720, −$0.00430] |
| cross_view_matching | Cheap-only | +14.0 pts [+2.0 pts, +26.0 pts] | +$0.00010 [+$0.00000, +$0.00030] |
| cross_view_matching | Best single / frontier | -22.0 pts [-34.0 pts, -12.0 pts] | −$0.00450 [−$0.00470, −$0.00440] |
| cross_view_matching | Most expensive model | -20.0 pts [-34.0 pts, -6.0 pts] | −$0.01820 [−$0.02080, −$0.01610] |
| cross_view_matching | Oracle (upper bound) | -28.0 pts [-40.0 pts, -16.0 pts] | +$0.00010 [+$0.00000, +$0.00020] |
| temporal_comparison | Jev router, balanced | -4.8 pts [-19.1 pts, +9.5 pts] | +$0.00280 [+$0.00210, +$0.00350] |
| temporal_comparison | Jev router, accuracy | -7.1 pts [-16.7 pts, +0.0 pts] | −$0.00140 [−$0.00200, −$0.00080] |
| temporal_comparison | Cheap-only | +21.4 pts [+4.8 pts, +38.1 pts] | +$0.00280 [+$0.00210, +$0.00360] |
| temporal_comparison | Best single / frontier | -7.1 pts [-16.7 pts, +0.0 pts] | −$0.00190 [−$0.00260, −$0.00120] |
| temporal_comparison | Most expensive model | -11.9 pts [-30.9 pts, +7.1 pts] | −$0.02020 [−$0.02300, −$0.01790] |
| temporal_comparison | Oracle (upper bound) | -38.1 pts [-52.4 pts, -23.8 pts] | +$0.00240 [+$0.00170, +$0.00310] |

Positive accuracy difference = headline more accurate; negative cost difference = headline cheaper.

## What the router did

| Case type | Jev's top query type | Action | n |
| --- | --- | --- | --- |
| cross_view_matching | cross_view_matching | verify_then_answer | 50 |
| temporal_comparison | temporal_comparison | answer | 42 |

## Change examples (shown, not all in the metrics)

Cases marked *example only* use pilot images whose original source is unknown.

### TC-C01 (in metrics): Clough/18C10302-P65-005.jpg → Test Sample/IMG_0221.jpeg
Label: same building = yes, changed = yes. Real change: A seated bronze statue now sits on the wooden stair terraces (right side, by the column); absent in 2018

- **OPENAI_FRONTIER_VISION** (Jev router, economy (headline), Jev router, accuracy, Best single / frontier): reader form {'same_place': 'not_stated', 'changed': 'yes'}, correct. “The main structural change is that the central staircase has been resurfaced or rebuilt: in Image A the treads are light-colored, while in Image B they are a darker material, but the shape and railings remain the same. A new seated statue with a plaque has been added on the wooden seating area to the right of the stairs in Image B, which is not pre…”
- **GEMMA4_31B** (Jev router, balanced): reader form {'same_place': 'yes', 'changed': 'no'}, wrong. “There are no visible persistent physical or structural changes to the building between the two images. The differences are temporary and environmental, including changes in the number and position of people, the presence of a statue in Image B, and different camera framing and lighting.”
- **GEMMA3_4B** (Cheap-only): reader form {'same_place': 'yes', 'changed': 'no'}, wrong. “Comparing the two images, there appear to be some temporary environmental differences. Image A shows people actively using the seating areas on the steps, while Image B depicts the same area with fewer people present. The lighting conditions differ slightly, with Image A appearing brighter and Image B having a more subdued illumination. Additionall…”
- **GEMINI** (Most expensive model): reader form {'same_place': 'not_stated', 'changed': 'yes'}, correct. “A bronze statue of a seated figure has been installed on the wooden seating tiers, accompanied by a plaque mounted on the tier beside it. Additionally, the freestanding display board at the bottom left of the stairs is no longer present. The answer also lists what it cannot determine: when the statue was installed”
- **GEMMA** (Oracle (upper bound)): reader form {'same_place': 'not_stated', 'changed': 'yes'}, correct. “The most noticeable change is the presence of many people in Image A compared to the relatively few people in Image B. Additionally, a sculpture is present on the steps in Image B that is not visible in Image A. The lighting conditions also differ, with Image A appearing brighter and more evenly lit than Image B. No significant structural changes t…”

### TC-P-M1 (example only): Pilot_Pairs/M1_A.jpg → Pilot_Pairs/M1_B.jpg
Label: same building = yes, changed = yes. Real change: Klaus front stairs painted in rainbow colours

- **NEMOTRON_VL** (Jev router, economy (headline)): reader form {'same_place': 'not_stated', 'changed': 'yes'}, correct. “The primary structural change is that the stairs were painted with rainbow-colored stripes (red, orange, yellow, green, blue, purple) in the second image, whereas they were plain concrete in the first. The second image is also a tighter, cropped framing of the entrance, excluding most of the upper glass facade visible in the first. All other differ…”
- **GEMMA** (Jev router, balanced): reader form {'same_place': 'not_stated', 'changed': 'yes'}, correct. “The most prominent change is the presence of snow covering the stairs and surrounding landscape in Image B. Additionally, the stairs in Image B are painted with a rainbow pattern, which is absent in Image A. The foliage differs between the images, with Image A showing full green trees and Image B showing bare or snow-covered branches. Finally, ther…”
- **OPENAI_FRONTIER_VISION** (Jev router, accuracy, Best single / frontier): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “The building structure and entrance canopy appear unchanged between the two images. A persistent physical change is that the staircase has been painted in rainbow colors in Image B, whereas it is a plain neutral color in Image A. Temporary or environmental differences include the presence of snow and a person shoveling in Image B versus clear weath…”
- **GEMMA3_4B** (Cheap-only, Oracle (upper bound)): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “The most notable change between the two images is the presence of snow on the steps of the building in Image B. Image A shows the steps clear of snow and with people walking on them. Image B also shows a rainbow design painted on the steps, which is not visible in Image A. The building itself appears unchanged, with the signage and architectural fe…”
- **GEMINI** (Most expensive model): reader form {'same_place': 'not_stated', 'changed': 'yes'}, correct. “The only persistent physical change visible is that the main staircase has been painted with a multi-colored striped pattern. Otherwise, there are no meaningful structural changes to the building itself. Temporary environmental differences include a shift from sunny weather with green foliage in the first image to snowy conditions with bare trees a…”

### TC-P-M2 (example only): Pilot_Pairs/M2_A.jpg → Pilot_Pairs/M2_B.jpg
Label: same building = yes, changed = no

- **GEMMA** (Jev router, economy (headline), Jev router, balanced, Oracle (upper bound)): reader form {'same_place': 'not_stated', 'changed': 'no'}, correct. “The most significant change is the presence of a large group of people gathered around the base of the monument in Image B, which are absent in Image A. The fountain is operating in Image A, with water actively spraying, while it is turned off in Image B. The trees in the background appear to have less foliage in Image B, suggesting a different sea…”
- **OPENAI_FRONTIER_VISION** (Jev router, accuracy, Best single / frontier): reader form {'same_place': 'not_stated', 'changed': 'no'}, correct. “There is no clear permanent structural change to the monument, fountain basin, or surrounding buildings between the two images. The main difference is that in Image A the fountain is filled with water and operating with multiple jets, while in Image B the basin is empty and dry. Image B also shows a large crowd of people around the fountain, wherea…”
- **GEMMA3_4B** (Cheap-only): reader form {'same_place': 'not_stated', 'changed': 'yes'}, wrong. “Comparing the two images, there appears to be a significant increase in the number of people present at the fountain in Image B. The surrounding landscaping also shows some changes, with new plantings visible in the foreground. The fountain’s base appears to have been resurfaced, and the area around the fountain has been re-paved.  There is no appa…”
- **GEMINI** (Most expensive model): reader form {'same_place': 'yes', 'changed': 'yes'}, wrong. “There are no significant structural changes to the central monument and its tiered basin between the two images. The only visible structural difference is in the background, where Image B shows construction framework and a crane that are absent in Image A. The primary differences are temporary: the fountain is filled with water and actively sprayin…”

### TC-P-H1 (example only): Pilot_Pairs/H1_B.jpg → Pilot_Pairs/H1_A.jpg
Label: same building = yes, changed = yes. Real change: Surroundings of Tech Tower changed: landscaping and paths differ; some surrounding structures gone, newer ones present

- **OPENAI_FRONTIER_VISION** (Jev router, economy (headline), Jev router, accuracy, Best single / frontier): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “The main building and the smaller columned structure to its right appear structurally the same in both images, with no obvious additions or removals to their forms. A tall cylindrical smokestack or chimney is visible behind the right-hand building in Image B that is not apparent in Image A, suggesting a later structural addition or something previo…”
- **GEMMA4_31B** (Jev router, balanced): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “The main building and the smaller structure to the right remain structurally consistent across both images. A tall brick chimney is visible in Image B, which is not present in Image A. Other differences are environmental, including the growth of trees and the presence of people and flowers in Image B.”
- **GEMMA3_4B** (Cheap-only): reader form {'same_place': 'yes', 'changed': 'no'}, wrong. “Comparing the two images, there are noticeable differences in the surrounding vegetation and the overall lighting conditions. Image A shows bare trees, suggesting winter or early spring, while Image B depicts trees with foliage, indicating a later season, likely spring. The lighting in Image B is brighter and clearer, suggesting a sunny day, wherea…”
- **GEMINI** (Most expensive model): reader form {'same_place': 'not_stated', 'changed': 'yes'}, correct. “The most significant structural change is the addition of a tall brick smokestack located between the main building and the smaller building to its right. Additionally, the grounds in the foreground have been developed with paved walkways, seating, and landscaped flower beds.”
- **GEMMA** (Oracle (upper bound)): reader form {'same_place': 'not_stated', 'changed': 'yes'}, correct. “The most noticeable change is the presence of a brick chimney visible in Image B that is not present in Image A. The vegetation surrounding the building has grown considerably, with more mature trees visible in Image B obscuring parts of the building. The landscaping in front of the building appears more developed in Image B, with a visible pathway…”

### TC-P-H2 (example only): Pilot_Pairs/H2_B.jpg → Pilot_Pairs/H2_A.jpg
Label: same building = yes, changed = yes. Real change: Carnegie Building restored: windows and doors changed, masonry cleaned

- **GEMMA** (Jev router, economy (headline), Jev router, balanced): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “The most noticeable change is the addition of a set of stairs leading to the main entrance in Image B, which were not present in Image A. The windows in the building have also been altered; Image A shows large, undivided panes, while Image B displays windows divided into smaller panes. The vegetation around the building appears fuller and more matu…”
- **OPENAI_FRONTIER_VISION** (Jev router, accuracy, Best single / frontier): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “The building’s structure appears largely unchanged, but the windows have been significantly altered. In Image A, the large side windows are single tall panes of glass, while in Image B they have been replaced with multiple smaller vertical panes and decorative latticework at the top. The lower-level windows in Image B also show new decorative grill…”
- **GEMMA3_4B** (Cheap-only, Oracle (upper bound)): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “Comparing the two images, there are noticeable changes to the windows and the overall lighting. Image A shows windows with a more traditional, rectangular design, while Image B displays windows with a lattice pattern. The lighting conditions are also different, with Image A appearing overcast and Image B showing a bright, sunny day. The building’s …”
- **GEMINI** (Most expensive model): reader form {'same_place': 'not_stated', 'changed': 'yes'}, correct. “Several persistent structural changes are visible between the two images, most notably the replacement of the windows and the front entrance. The large, dark windows on the main floor and the glass block basement windows in the first image have been replaced with white-framed, multi-pane windows featuring decorative upper sections. Additionally, th…”

### TC-C02 (example only): Pilot_Pairs/M1_A.jpg → Test Sample/IMG_0216.jpeg
Label: same building = yes, changed = yes. Real change: Klaus front stairs painted in rainbow colours

- **GEMMA** (Jev router, economy (headline), Jev router, balanced, Oracle (upper bound)): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “The most noticeable change is the addition of a rainbow-colored paint scheme on the stairs leading up to the building's entrance in Image B. Additionally, there are people present in Image A, while Image B shows fewer people and a scooter. The foliage appears more dense and obscures more of the building in Image B compared to Image A. Otherwise, th…”
- **OPENAI_FRONTIER_VISION** (Jev router, accuracy, Best single / frontier): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “The building itself and its main structural elements appear unchanged between the two images. A persistent physical change is that the central staircase has been painted in rainbow colors in Image B, whereas it is plain concrete in Image A. Temporary or environmental differences include different people and vehicles present, a traffic cone and scoo…”
- **GEMMA3_4B** (Cheap-only): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “Comparing the two images, a significant change is the presence of a rainbow-colored staircase in Image B, which is absent in Image A. Additionally, the vegetation surrounding the building appears denser in Image B, partially obscuring the building's facade. The people present in Image A are not visible in Image B, suggesting a change in the scene's…”
- **GEMINI** (Most expensive model): reader form {'same_place': 'yes', 'changed': 'yes'}, correct. “The primary physical alteration to the location is the painting of the main staircase risers with a rainbow pattern. Temporary differences between the scenes include the presence of an orange traffic cone and a parked electric scooter in the foreground of the second image, as well as different pedestrians and lighting. The answer also lists what it…”

## Hand checks

- Reader vs. person on 20 sampled answers: both fields agree on 19/20 (95%).
- Changed pairs, 23 answers checked: of 20 that said 'changed', 0 named the wrong change (right verdict, wrong reason); 1 invented a structural change.

## Limitations

- **Small samples.** About 50 cases per query type; intervals are wide. Treat differences inside the intervals as ties.
- **Change detection is not yet measurable.** Only one changed pair has a known image source; the others are examples.
- **Reader.** Time-comparison verdicts come from a blind reader model, not from the answering model; its error rate is estimated from the hand-checked sample.
- **Right verdict, wrong reason.** The changed/unchanged verdict does not check *which* change was named; the hand check estimates how often that happens.
- **'Not stated' counts as 'same'.** The router's prompt presupposes the same place, so most answers never say it; on different-building pairs that counts as a miss.
- **Landscaping.** Labels count deliberate landscaping as change; the router's prompt tells models to treat vegetation as temporary.
- **GPT-5.1 cost is estimated** (direct OpenAI API: tokens × listed price), not taken from OpenRouter usage.
- **Jev cost** (TypeSafe) is not included in the router's cost; its latency is.
- **Router quality estimates** come from round 1 (other images, LLM-judge scores); none of these cases informed them.
- **Inputs** are upright, GPS-free copies (≤2048 px). The router itself ignores EXIF orientation; production phone photos could reach models sideways.

