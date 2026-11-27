## CV-H05 (cross_view_matching, dev, labelled hard)

**Question:** Do these two photos show the same building (possibly from a different viewpoint, distance, time of day, or year, or one inside and one outside)? Answer yes or no, then give the visual evidence.

**Images:** Tech_Tower/12C2003-P9-036.jpg | Tech_Tower/0701006-P1-1.jpg  
**Buildings:** tech-tower  
**Correct answer:** same  
**Why it is hard:** night roof sign vs day facade (Tech Tower / Tech Tower)

### 1. Pixel features (local, free)

colour-histogram similarity 0.021, perceptual-hash similarity 0.578, SIFT 14 good matches -> 5 geometric inliers (ratio 0.357), viewpoint **unaligned**, brightness gap 0.304, EXIF year gap 5.

### 2. Jev classification

query type **cross_view_matching** (p=1.00); difficulty **moderate** (easy 0.01, moderate 0.77, hard 0.22); expertise architectural_detail; P(needs pair verification)=0.61, P(needs retrieval)=0.11, P(needs tools)=0.18, P(answerable)=0.88. Jev + features took 0.423s.

### 3. Action

**verify_then_answer**: P(query type in ['cross_view_matching'])=1.00 >= 0.5; lightweight geometric check: unaligned (5 keypoint inliers).

### 4. Router: scoring table per mode

Expected quality is the registry's score for this query type, weighted by Jev's difficulty probabilities. 'Actual' is what that model really answered on this case.

**economy** -> picks **GEMMA** (fallbacks: GEMMA4_31B, NEMOTRON_VL; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| GEMMA | 0.852 | 0.046 | 0.848 | - | $0.00012 | 8.9s | same ✓ |
| GEMMA4_31B | 0.871 | 0.031 | 0.868 | - | $0.00020 | 5.5s | same ✓ |
| NEMOTRON_VL | 0.724 | 0.046 | 0.719 | - | $0.00121 | 6.2s | same ✓ |
| OPENAI_FRONTIER_VISION | 0.903 | 0.071 | 0.896 | - | $0.00431 | 5.8s | same ✓ |
| GLM_4_6V | 0.864 | 0.041 | 0.860 | - | $0.00224 | 20.2s | different ✗ |
| LLAMA | 0.860 | 0.028 | 0.857 | - | $0.00156 | 4.7s | same ✓ |

**balanced** -> picks **GEMMA4_31B** (fallbacks: GEMMA, GEMMA3_4B; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| GEMMA4_31B | 0.871 | 0.031 | 0.868 | 0.444 | $0.00020 | 5.5s | same ✓ |
| GEMMA | 0.852 | 0.046 | 0.848 | 0.429 | $0.00012 | 8.9s | same ✓ |
| GEMMA3_4B | 0.720 | 0.297 | 0.690 | 0.409 | $0.00006 | 3.8s | same ✓ |
| LLAMA | 0.860 | 0.028 | 0.857 | 0.359 | $0.00156 | 4.7s | same ✓ |
| QWEN3_VL_8B | 0.832 | 0.173 | 0.814 | 0.359 | $0.00123 | 3.4s | same ✓ |
| OPENAI_FRONTIER_VISION | 0.903 | 0.071 | 0.896 | 0.330 | $0.00431 | 5.8s | same ✓ |

**accuracy** -> picks **OPENAI_FRONTIER_VISION** (fallbacks: GEMMA4_31B, GLM_4_6V; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| OPENAI_FRONTIER_VISION | 0.903 | 0.071 | 0.896 | - | $0.00431 | 5.8s | same ✓ |
| GEMMA4_31B | 0.871 | 0.031 | 0.868 | - | $0.00020 | 5.5s | same ✓ |
| GLM_4_6V | 0.864 | 0.041 | 0.860 | - | $0.00224 | 20.2s | different ✗ |
| LLAMA | 0.860 | 0.028 | 0.857 | - | $0.00156 | 4.7s | same ✓ |
| GEMMA | 0.852 | 0.046 | 0.848 | - | $0.00012 | 8.9s | same ✓ |
| GEMINI | 0.853 | 0.060 | 0.847 | - | $0.02139 | 17.0s | same ✓ |

### 5. Every policy on this case

| policy | model | answer | right? | cost | latency |
|---|---|---|---|---|---|
| Jev router, economy (headline) | GEMMA | same | ✓ | $0.00013 | 11.5s |
| Jev router, balanced | GEMMA4_31B | same | ✓ | $0.00014 | 6.0s |
| Jev router, accuracy | OPENAI_FRONTIER_VISION | same | ✓ | $0.00511 | 6.7s |
| Cheap-only | GEMMA3_4B | same | ✓ | $0.00006 | 9.4s |
| Best single / frontier | OPENAI_FRONTIER_VISION | same | ✓ | $0.00511 | 6.2s |
| Most expensive model | GEMINI | same | ✓ | $0.01583 | 11.3s |
| Oracle (upper bound) | GEMMA3_4B | same | ✓ | $0.00006 | 9.4s |

### 6. All 15 pool models (cheapest first)

13 of 15 right; verdicts: same 13, different 2; cheapest right model: GEMMA3_4B.

| model | answer | right? | cost | latency | first words |
|---|---|---|---|---|---|
| GEMMA3_4B | same | ✓ | $0.00006 | 9.4s | Yes, the two images appear to show the same building. Image A shows a nighttime view of the tower with the letters ‘ECH’ illuminated, while Image B presents a d |
| GEMMA | same | ✓ | $0.00013 | 11.1s | Yes, the two images likely show the same building. Both images feature a brick structure with a prominent tower displaying the letters 'TECH' in illuminated sig |
| GEMMA4_31B | same | ✓ | $0.00014 | 5.6s | Yes, these images show the same building. Image A shows a close-up night view of the tower's peak with illuminated lettering, while Image B shows a daytime wide |
| MISTRAL | same | ✓ | $0.00039 | 5.6s | Yes, the two images show the same building. The distinctive architectural features, such as the pointed roof and the illuminated sign with the letters 'ECH' and |
| MINISTRAL_3B | different | ✗ | $0.00053 | 5.0s | No. Image A shows a nighttime illuminated sign with a distinctively shaped roof and letters spelling out part of a name, while Image B depicts an exterior view  |
| QWEN3_VL_30B | same | ✓ | $0.00100 | 4.2s | Yes The answer also lists what it cannot determine: The exact location or year the photos were taken.; Whether the images were taken from the same viewpoint or  |
| QWEN | same | ✓ | $0.00164 | 5.3s | Yes, the two photos show the same building. The distinctive tower with a steep, pointed roof and the prominent 'TECH' lettering on its upper levels are identica |
| QWEN3_VL_8B | same | ✓ | $0.00165 | 6.4s | Yes, both images show the same building, identified by the distinctive tower and "TECH" signage. The architectural style, brick construction, and tower shape ar |
| LLAMA | same | ✓ | $0.00169 | 4.7s | Yes, the two images show the same building. The distinctive pyramidal tower and 'ECHO' signage are visible in both images, indicating they are of the same landm |
| GLM_4_6V | different | ✗ | $0.00271 | 19.1s | No. Image A shows a building with a dark, steeply pitched roof, neon 'ECH' signage, and rounded turrets at night. Image B shows a red-brick building with a ligh |
| NEMOTRON_VL | same | ✓ | $0.00416 | 16.9s | Yes. Both images show a tower with a pointed spire roof bearing “TECH” lettering. Image A is a night view with illuminated letters, while Image B is a daytime v |
| OPENAI_FRONTIER_VISION | same | ✓ | $0.00511 | 6.2s | Yes, the two photos show the same building from different viewpoints and times of day. Image A shows a close-up night view of a steep pyramidal roof with brick  |
| QWEN25_VL_72B | same | ✓ | $0.00636 | 6.5s | Yes |
| KIMI | same | ✓ | $0.00950 | 88.4s | Yes, the two photos show the same building. Image A is a nighttime close-up of the tower peak with illuminated signage, while Image B is a daytime wider view sh |
| GEMINI | same | ✓ | $0.01583 | 11.3s | Yes, these images show the same building. Image A is a close-up taken at night focusing on the top of the tower, while Image B is a daytime view showing the bro |
