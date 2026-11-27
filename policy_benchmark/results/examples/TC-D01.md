## TC-D01 (temporal_comparison, dev, labelled hard)

**Question:** What changed between these two images?

**Images:** Tech_Tower/22C10400-P3-005.JPG | Kessler_Campanile/22C10400-P3-008.JPG  
**Buildings:** kessler-campanile, tech-tower  
**Correct answer:** different place  
**Why it is hard:** Different buildings; correct answer says they are not the same place. spire trap (Tech Tower vs Campanile)

### 1. Pixel features (local, free)

colour-histogram similarity 0.447, perceptual-hash similarity 0.586, SIFT 7 good matches -> 0 geometric inliers (ratio 0.0), viewpoint **unaligned**, brightness gap 0.016, EXIF year gap 0.

### 2. Jev classification

query type **temporal_comparison** (p=0.81); difficulty **hard** (easy 0.21, moderate 0.21, hard 0.58); expertise general_scene_understanding; P(needs pair verification)=0.63, P(needs retrieval)=0.08, P(needs tools)=0.13, P(answerable)=0.91. Jev + features took 0.358s.

### 3. Action

**answer**: Answerable directly from the supplied inputs.

### 4. Router: scoring table per mode

Expected quality is the registry's score for this query type, weighted by Jev's difficulty probabilities. 'Actual' is what that model really answered on this case.

**economy** -> picks **OPENAI_FRONTIER_VISION** (fallbacks: GEMINI, GEMMA4_31B; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| OPENAI_FRONTIER_VISION | 0.781 | 0.348 | 0.746 | - | $0.00431 | 5.8s | different place ✓ |
| GEMINI | 0.740 | 0.423 | 0.698 | - | $0.02139 | 17.0s | same place, changed ✗ |
| GEMMA4_31B | 0.681 | 0.227 | 0.659 | - | $0.00020 | 5.5s | different place ✓ |
| NEMOTRON_VL | 0.694 | 0.370 | 0.656 | - | $0.00121 | 6.2s | abstained ✗ |
| GLM_4_6V | 0.675 | 0.377 | 0.637 | - | $0.00224 | 20.2s | same place, changed ✗ |
| QWEN | 0.673 | 0.426 | 0.630 | - | $0.00132 | 9.5s | different place ✓ |

**balanced** -> picks **GEMMA4_31B** (fallbacks: GEMMA, GEMMA3_4B; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| GEMMA4_31B | 0.681 | 0.227 | 0.659 | 0.319 | $0.00020 | 5.5s | different place ✓ |
| GEMMA | 0.660 | 0.369 | 0.623 | 0.294 | $0.00012 | 8.9s | same place, changed ✗ |
| GEMMA3_4B | 0.528 | 0.442 | 0.484 | 0.285 | $0.00006 | 3.8s | same place, unchanged ✗ |
| OPENAI_FRONTIER_VISION | 0.781 | 0.348 | 0.746 | 0.240 | $0.00431 | 5.8s | different place ✓ |
| NEMOTRON_VL | 0.694 | 0.370 | 0.656 | 0.236 | $0.00121 | 6.2s | abstained ✗ |
| QWEN3_VL_8B | 0.635 | 0.450 | 0.590 | 0.224 | $0.00123 | 3.4s | error ✗ |

**accuracy** -> picks **OPENAI_FRONTIER_VISION** (fallbacks: GEMINI, GEMMA4_31B; 15 of 16 models eligible)

| model | E[quality] | unsupported | adj. quality | utility | est. cost | est. latency | actual |
|---|---|---|---|---|---|---|---|
| OPENAI_FRONTIER_VISION | 0.781 | 0.348 | 0.746 | - | $0.00431 | 5.8s | different place ✓ |
| GEMINI | 0.740 | 0.423 | 0.698 | - | $0.02139 | 17.0s | same place, changed ✗ |
| GEMMA4_31B | 0.681 | 0.227 | 0.659 | - | $0.00020 | 5.5s | different place ✓ |
| NEMOTRON_VL | 0.694 | 0.370 | 0.656 | - | $0.00121 | 6.2s | abstained ✗ |
| GLM_4_6V | 0.675 | 0.377 | 0.637 | - | $0.00224 | 20.2s | same place, changed ✗ |
| QWEN | 0.673 | 0.426 | 0.630 | - | $0.00132 | 9.5s | different place ✓ |

### 5. Every policy on this case

| policy | model | answer | right? | cost | latency |
|---|---|---|---|---|---|
| Jev router, economy (headline) | OPENAI_FRONTIER_VISION | different place | ✓ | $0.00458 | 4.2s |
| Jev router, balanced | GEMMA4_31B | different place | ✓ | $0.00012 | 15.3s |
| Jev router, accuracy | OPENAI_FRONTIER_VISION | different place | ✓ | $0.00458 | 4.2s |
| Cheap-only | GEMMA3_4B | same place, unchanged | ✗ | $0.00006 | 3.0s |
| Best single / frontier | OPENAI_FRONTIER_VISION | different place | ✓ | $0.00458 | 3.8s |
| Most expensive model | GEMINI | same place, changed | ✗ | $0.02232 | 16.0s |
| Oracle (upper bound) | GEMMA4_31B | different place | ✓ | $0.00012 | 15.0s |

### 6. All 14 pool models (cheapest first)

4 of 14 right; verdicts: same place, unchanged 2, different place 4, same place, changed 7, abstained 1; cheapest right model: GEMMA4_31B.

| model | answer | right? | cost | latency | first words |
|---|---|---|---|---|---|
| QWEN3_VL_8B | error | ✗ | - | 0.7s |  |
| GEMMA3_4B | same place, unchanged | ✗ | $0.00006 | 3.0s | Comparing the two images, there appears to be a shift in the perspective and framing, resulting in a slightly different view of the building's spire. The spire  |
| GEMMA4_31B | different place | ✓ | $0.00012 | 15.0s | The images show two entirely different structures. Image A features a wide, pyramidal spire with a gold-colored tip and tiled surfaces, while Image B shows a th |
| GEMMA | same place, changed | ✗ | $0.00017 | 7.7s | The most significant change is the appearance of the spire itself. In Image A, the spire is covered in what appears to be shingles or scales, and has a golden o |
| MINISTRAL_3B | same place, changed | ✗ | $0.00045 | 2.5s | The primary change between the two images is the architectural structure itself: Image A shows a traditional, conical-roofed spire with a pointed, gabled top, l |
| MISTRAL | same place, unchanged | ✗ | $0.00050 | 5.4s | No meaningful structural changes are visible between the two images. The central spire remains consistent in both images. The answer also lists what it cannot d |
| QWEN3_VL_30B | different place | ✓ | $0.00133 | 9.5s | The two images show different structures, not the same place. Image A features a short, conical spire with a golden tip and a shingled base, while Image B shows |
| NEMOTRON_VL | abstained | ✗ | $0.00161 | 7.2s | The spire structure itself is completely different between the two images. Image A shows a shorter, wider conical spire with shingled sides and a gold pyramid c |
| QWEN | different place | ✓ | $0.00169 | 6.9s | The structure shown in the two images is fundamentally different. Image A shows a short, pyramidal roof with a golden spire and visible shingles, while Image B  |
| LLAMA | same place, changed | ✗ | $0.00184 | 3.8s | The spire in Image A has a gold-colored tip and a simpler design, while in Image B, it is silver with a more complex design featuring multiple points. The main  |
| GLM_4_6V | same place, changed | ✗ | $0.00261 | 19.2s | The structural change is the replacement of a pyramid-shaped roof with a single golden spire (Image A) by a tall, slender tower with a multi-pointed spire and r |
| OPENAI_FRONTIER_VISION | different place | ✓ | $0.00458 | 3.8s | These appear to be two completely different structures rather than the same place changing over time. Image A shows a steep, shingled pyramidal roof with a sing |
| QWEN25_VL_72B | same place, changed | ✗ | $0.00602 | 6.1s | The structure in Image B appears taller and has a different design compared to Image A, indicating a persistent physical change. The surrounding trees and sky r |
| KIMI | same place, changed | ✗ | $0.01007 | 37.1s | The spire has been completely replaced. Image A shows a traditional, shorter spire with a golden tip and shingled sides, while Image B shows a modern, significa |
| GEMINI | same place, changed | ✗ | $0.02232 | 16.0s | The central structure has undergone a complete physical transformation. The original pyramidal spire, featuring a tiled base and a smooth golden tip, has been r |
