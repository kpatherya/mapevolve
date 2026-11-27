## CV-X04 (cross_view_matching, dev, labelled hard)

**Question:** Do these two photos show the same building (possibly from a different viewpoint, distance, time of day, or year, or one inside and one outside)? Answer yes or no, then give the visual evidence.

**Images:** Test Sample/IMG_0204.jpeg | Test Sample/IMG_0210.jpeg  
**Buildings:** scheller-college, scheller-george  
**Correct answer:** different  
**Why it is hard:** name trap: 'SCHELLER TOWER' entrance vs 'SCHELLER COLLEGE OF BUSINESS' entrance

### 1. Pixel features (local, free)

colour-histogram similarity 0.115, perceptual-hash similarity 0.504, SIFT 49 good matches -> 10 geometric inliers (ratio 0.204), viewpoint **partially_aligned**, brightness gap 0.068, EXIF year gap 0.

### 2. Jev classification

query type **cross_view_matching** (p=1.00); difficulty **moderate** (easy 0.16, moderate 0.57, hard 0.27); expertise architectural_detail; P(needs pair verification)=0.57, P(needs retrieval)=0.19, P(needs tools)=0.38, P(answerable)=0.64. Jev + features took 0.405s.

### 3. Action

**verify_then_answer**: P(query type in ['cross_view_matching'])=1.00 >= 0.5; lightweight geometric check: partially_aligned (10 keypoint inliers).

### 4. Router: scoring table per mode

Expected quality is the registry's score for this query type, weighted by Jev's difficulty probabilities. 'Actual' is what that model really answered on this case.

**economy** -> picks **GEMMA** (fallbacks: GEMMA4_31B, NEMOTRON_VL; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| GEMMA | 0.806 | 0.051 | 0.801 | - | $0.00012 | 8.9s | same ✗ |
| GEMMA4_31B | 0.829 | 0.034 | 0.825 | - | $0.00020 | 5.5s | different ✓ |
| NEMOTRON_VL | 0.730 | 0.051 | 0.725 | - | $0.00121 | 6.2s | different ✓ |
| OPENAI_FRONTIER_VISION | 0.869 | 0.081 | 0.861 | - | $0.00431 | 5.8s | different ✓ |
| GLM_4_6V | 0.844 | 0.046 | 0.839 | - | $0.00224 | 20.2s | different ✓ |
| GEMINI | 0.840 | 0.067 | 0.833 | - | $0.02139 | 17.0s | different ✓ |

**balanced** -> picks **GEMMA4_31B** (fallbacks: GEMMA, GEMMA3_4B; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| GEMMA4_31B | 0.829 | 0.034 | 0.825 | 0.418 | $0.00020 | 5.5s | different ✓ |
| GEMMA | 0.806 | 0.051 | 0.801 | 0.401 | $0.00012 | 8.9s | same ✗ |
| GEMMA3_4B | 0.666 | 0.299 | 0.637 | 0.377 | $0.00006 | 3.8s | same ✗ |
| QWEN3_VL_8B | 0.785 | 0.150 | 0.770 | 0.332 | $0.00123 | 3.4s | different ✓ |
| LLAMA | 0.806 | 0.031 | 0.803 | 0.326 | $0.00156 | 4.7s | different ✓ |
| OPENAI_FRONTIER_VISION | 0.869 | 0.081 | 0.861 | 0.309 | $0.00431 | 5.8s | different ✓ |

**accuracy** -> picks **OPENAI_FRONTIER_VISION** (fallbacks: GLM_4_6V, GEMINI; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| OPENAI_FRONTIER_VISION | 0.869 | 0.081 | 0.861 | - | $0.00431 | 5.8s | different ✓ |
| GLM_4_6V | 0.844 | 0.046 | 0.839 | - | $0.00224 | 20.2s | different ✓ |
| GEMINI | 0.840 | 0.067 | 0.833 | - | $0.02139 | 17.0s | different ✓ |
| GEMMA4_31B | 0.829 | 0.034 | 0.825 | - | $0.00020 | 5.5s | different ✓ |
| QWEN | 0.830 | 0.178 | 0.812 | - | $0.00132 | 9.5s | different ✓ |
| LLAMA | 0.806 | 0.031 | 0.803 | - | $0.00156 | 4.7s | different ✓ |

### 5. Every policy on this case

| policy | model | answer | right? | cost | latency |
|---|---|---|---|---|---|
| Jev router, economy (headline) | GEMMA | same | ✗ | $0.00015 | 12.7s |
| Jev router, balanced | GEMMA4_31B | different | ✓ | $0.00015 | 2.9s |
| Jev router, accuracy | OPENAI_FRONTIER_VISION | different | ✓ | $0.00438 | 5.4s |
| Cheap-only | GEMMA3_4B | same | ✗ | $0.00006 | 5.5s |
| Best single / frontier | OPENAI_FRONTIER_VISION | different | ✓ | $0.00438 | 5.0s |
| Most expensive model | GEMINI | different | ✓ | $0.01546 | 13.0s |
| Oracle (upper bound) | GEMMA4_31B | different | ✓ | $0.00015 | 2.5s |

### 6. All 15 pool models (cheapest first)

13 of 15 right; verdicts: same 2, different 13; cheapest right model: GEMMA4_31B.

| model | answer | right? | cost | latency | first words |
|---|---|---|---|---|---|
| GEMMA3_4B | same | ✗ | $0.00006 | 5.5s | Yes, both images appear to show the George Tower at Scheller College of Business. Image A shows the exterior entrance with signage, while Image B depicts the in |
| GEMMA4_31B | different | ✓ | $0.00015 | 2.5s | No, these images do not show the same building. Image A shows a modern glass and metal entrance for 'George Tower' and 'Scheller Tower', while Image B shows a y |
| GEMMA | same | ✗ | $0.00015 | 12.3s | Yes, the two images appear to show the same building. Both images prominently feature 'Scheller Tower' or 'Scheller College of Business'. Image A shows a modern |
| MINISTRAL_3B | different | ✓ | $0.00052 | 3.5s | No, these images do not show the same building. Image A depicts an exterior entrance of a modern glass-and-steel structure with the signage 'GEORGE TOWER / SCHE |
| MISTRAL | different | ✓ | $0.00061 | 4.9s | No, the two images show different buildings. The answer also lists what it cannot determine: The specific locations or exact orientations of the buildings canno |
| QWEN3_VL_30B | different | ✓ | $0.00107 | 5.2s | No The answer also lists what it cannot determine: Whether the two buildings are part of the same campus or complex.; The exact location or year the photos were |
| NEMOTRON_VL | different | ✓ | $0.00139 | 5.1s | No. The two photos do not show the same building. Image A displays an exterior entrance with a sign reading "GEORGE TOWER / SCHELLER TOWER" featuring a modern g |
| LLAMA | different | ✓ | $0.00153 | 3.5s | No, the two images do not show the same building. Image A shows the exterior of a modern building with a sign reading 'GEORGE TOWER / SCHELLER TOWER', while Ima |
| QWEN3_VL_8B | different | ✓ | $0.00172 | 7.2s | No, the two photos show different buildings. Image A shows the entrance to George Tower / Scheller Tower with a modern glass and white facade, while Image B sho |
| QWEN | different | ✓ | $0.00189 | 7.2s | No, these two photos do not show the same building. The exterior architecture, materials, and signage are fundamentally different. Image A shows a modern buildi |
| GLM_4_6V | different | ✓ | $0.00279 | 10.7s | No. Image A shows the entrance to George Tower / Scheller Tower with a modern design featuring white and blue vertical panels, glass doors, and a paved walkway. |
| OPENAI_FRONTIER_VISION | different | ✓ | $0.00438 | 5.0s | No. Image A shows the entrance labeled “GEORGE TOWER / SCHELLER TOWER” with a modern glass façade, metal-framed sliding doors, and a light-colored overhang with |
| QWEN25_VL_72B | different | ✓ | $0.00674 | 5.9s | No |
| KIMI | different | ✓ | $0.01486 | 199.8s | No. Image A shows the entrance to "GEORGE TOWER / SCHELLER TOWER" featuring a modern glass facade with white and blue vertical panels, automatic glass doors, an |
| GEMINI | different | ✓ | $0.01546 | 13.0s | No, these images do not show the same building. Although both signs include the name "Scheller", the architectural styles, materials, and specific signage are c |
