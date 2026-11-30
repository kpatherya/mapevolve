MapEvolve slide visuals

Use the PNG files to insert figures into Google Slides, or upload mapevolve_benchmark_visualizations.pptx to import all six slides. Each PNG is 3200 x 1800, 16:9. SVG files preserve vector text/shapes for editing; PDFs are vector exports. The PPTX uses full-slide PNGs with methodology and interpretation in speaker notes.

Suggested short presentation: 01 overall accuracy, 02 task results, 04 model choices, and 05 differing-model outcomes. Use 03 for cost discussion and 06 for concrete examples.

All charts use saved binary outcomes. Original 0-4 grades and benchmark outputs are unchanged. Costs are VLM-only, not full-system costs. Factual questions mostly include supplied evidence. Historical execution differs between benchmark sets; MEI answer keys still await human review.

Source CSVs, hashes, notes and generator are included. Rebuild from the repository with: .venv/bin/python -m scripts.build_benchmark_slides
Additional figure dependencies: matplotlib and python-pptx.
