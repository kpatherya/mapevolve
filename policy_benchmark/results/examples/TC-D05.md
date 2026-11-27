## TC-D05 (temporal_comparison, dev, labelled hard)

**Question:** What changed between these two images?

**Images:** Test Sample/IMG_0205.jpeg | Test Sample/IMG_0200.jpeg  
**Buildings:** coda, scheller-george  
**Correct answer:** different place  
**Why it is hard:** Different buildings; correct answer says they are not the same place. style trap: glass towers (Coda vs George)

### 1. Pixel features (local, free)

colour-histogram similarity 0.301, perceptual-hash similarity 0.512, SIFT 28 good matches -> 10 geometric inliers (ratio 0.357), viewpoint **partially_aligned**, brightness gap 0.008, EXIF year gap 0.

### 2. Jev classification

query type **temporal_comparison** (p=0.78); difficulty **hard** (easy 0.02, moderate 0.33, hard 0.65); expertise general_scene_understanding; P(needs pair verification)=0.64, P(needs retrieval)=0.08, P(needs tools)=0.16, P(answerable)=0.88. Jev + features took 0.441s.

### 3. Action

**answer**: Answerable directly from the supplied inputs.

### 4. Router: scoring table per mode

Expected quality is the registry's score for this query type, weighted by Jev's difficulty probabilities. 'Actual' is what that model really answered on this case.

**economy** -> picks **OPENAI_FRONTIER_VISION** (fallbacks: GEMINI, GLM_4_6V; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| OPENAI_FRONTIER_VISION | 0.774 | 0.370 | 0.737 | - | $0.00431 | 5.8s | same place, unchanged ✗ |
| GEMINI | 0.720 | 0.458 | 0.674 | - | $0.02139 | 17.0s | different place ✓ |
| GLM_4_6V | 0.695 | 0.323 | 0.663 | - | $0.00224 | 20.2s | same place, changed ✗ |
| NEMOTRON_VL | 0.695 | 0.351 | 0.660 | - | $0.00121 | 6.2s | same place, unchanged ✗ |
| GEMMA4_31B | 0.658 | 0.234 | 0.635 | - | $0.00020 | 5.5s | same place, unchanged ✗ |
| QWEN3_VL_8B | 0.648 | 0.438 | 0.605 | - | $0.00123 | 3.4s | error ✗ |

**balanced** -> picks **GEMMA4_31B** (fallbacks: GEMMA, GEMMA3_4B; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| GEMMA4_31B | 0.658 | 0.234 | 0.635 | 0.304 | $0.00020 | 5.5s | same place, unchanged ✗ |
| GEMMA | 0.641 | 0.383 | 0.602 | 0.281 | $0.00012 | 8.9s | same place, changed ✗ |
| GEMMA3_4B | 0.482 | 0.507 | 0.431 | 0.253 | $0.00006 | 3.8s | different place ✓ |
| NEMOTRON_VL | 0.695 | 0.351 | 0.660 | 0.238 | $0.00121 | 6.2s | same place, unchanged ✗ |
| OPENAI_FRONTIER_VISION | 0.774 | 0.370 | 0.737 | 0.235 | $0.00431 | 5.8s | same place, unchanged ✗ |
| QWEN3_VL_8B | 0.648 | 0.438 | 0.605 | 0.233 | $0.00123 | 3.4s | error ✗ |

**accuracy** -> picks **OPENAI_FRONTIER_VISION** (fallbacks: GEMINI, GLM_4_6V; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| OPENAI_FRONTIER_VISION | 0.774 | 0.370 | 0.737 | - | $0.00431 | 5.8s | same place, unchanged ✗ |
| GEMINI | 0.720 | 0.458 | 0.674 | - | $0.02139 | 17.0s | different place ✓ |
| GLM_4_6V | 0.695 | 0.323 | 0.663 | - | $0.00224 | 20.2s | same place, changed ✗ |
| NEMOTRON_VL | 0.695 | 0.351 | 0.660 | - | $0.00121 | 6.2s | same place, unchanged ✗ |
| GEMMA4_31B | 0.658 | 0.234 | 0.635 | - | $0.00020 | 5.5s | same place, unchanged ✗ |
| QWEN3_VL_8B | 0.648 | 0.438 | 0.605 | - | $0.00123 | 3.4s | error ✗ |

### 5. Every policy on this case

| policy | model | answer | right? | cost | latency |
|---|---|---|---|---|---|
| Jev router, economy (headline) | OPENAI_FRONTIER_VISION | same place, unchanged | ✗ | $0.00488 | 5.7s |
| Jev router, balanced | GEMMA4_31B | same place, unchanged | ✗ | $0.00013 | 3.6s |
| Jev router, accuracy | OPENAI_FRONTIER_VISION | same place, unchanged | ✗ | $0.00488 | 5.7s |
| Cheap-only | GEMMA3_4B | different place | ✓ | $0.00009 | 16.6s |
| Best single / frontier | OPENAI_FRONTIER_VISION | same place, unchanged | ✗ | $0.00488 | 5.3s |
| Most expensive model | GEMINI | different place | ✓ | $0.02970 | 30.4s |
| Oracle (upper bound) | GEMMA3_4B | different place | ✓ | $0.00009 | 16.6s |

### 6. All 14 pool models (cheapest first)

2 of 14 right; verdicts: different place 2, same place, changed 5, same place, unchanged 7; cheapest right model: GEMMA3_4B.

| model | answer | right? | cost | latency | first words |
|---|---|---|---|---|---|
| QWEN3_VL_8B | error | ✗ | - | 1.2s |  |
| GEMMA3_4B | different place | ✓ | $0.00009 | 16.6s | Comparing the two images, there appears to be a shift in the building visible in Image B. Image A shows a tall, glass-clad building with the words 'Technology S |
| GEMMA | same place, changed | ✗ | $0.00013 | 5.9s | The primary change visible between the two images is the addition of a large logo, 'GT', to the top of the building in Image B. The landscaping in the foregroun |
| GEMMA4_31B | same place, unchanged | ✗ | $0.00013 | 3.2s | There are no visible persistent physical or structural changes to the building between the two images. The differences are environmental and related to framing, |
| MINISTRAL_3B | same place, changed | ✗ | $0.00051 | 3.4s | The primary structural change between the images is the addition of a prominent new high-rise building with a distinct 'G' logo near the top, which was not pres |
| MISTRAL | same place, unchanged | ✗ | $0.00054 | 5.9s | No meaningful structural changes are visible between the two images. The building's facade, signage, and surrounding elements appear consistent. |
| LLAMA | same place, unchanged | ✗ | $0.00158 | 5.2s | The images show different views of the same building, with Image A showing a distant view of the building behind trees and a sign reading 'Technology Square', a |
| QWEN | same place, unchanged | ✗ | $0.00186 | 12.3s | The two images show different perspectives and framing of the same modern glass building. Image A is a wider shot that includes a 'Technology Square' sign, a si |
| QWEN3_VL_30B | same place, changed | ✗ | $0.00209 | 10.2s | The most significant change between the two images is the building in the background. In Image A, a modern glass skyscraper with a cylindrical section is visibl |
| NEMOTRON_VL | same place, unchanged | ✗ | $0.00219 | 7.5s | { "answer": "The two images depict the same location from different perspectives rather than showing structural changes over time. Image A is a wide street-leve |
| GLM_4_6V | same place, changed | ✗ | $0.00309 | 62.0s | The main structural change is the building: Image A features a curved glass building behind the 'Technology Square' sign, while Image B shows a rectangular glas |
| OPENAI_FRONTIER_VISION | same place, unchanged | ✗ | $0.00488 | 5.3s | No persistent structural changes are apparent between the two images; they show different views of the same general complex rather than a before-and-after chang |
| QWEN25_VL_72B | same place, unchanged | ✗ | $0.00667 | 5.9s | The framing and perspective have changed, focusing more closely on the building in Image B compared to Image A. There are no apparent persistent physical or str |
| KIMI | same place, changed | ✗ | $0.01802 | 81.3s | ```json { "answer": "The most significant structural change is the addition of a white 'GT' logo at the top of the glass building, which is absent in Image A. I |
| GEMINI | different place | ✓ | $0.02970 | 30.4s | The two images show completely different perspectives and subjects, meaning no meaningful structural change is visible between them. Image A is a street-level v |
