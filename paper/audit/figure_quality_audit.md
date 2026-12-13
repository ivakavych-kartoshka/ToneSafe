# Figure quality audit

The manuscript pages containing figures were rendered at 150 dpi. Diagrams and plots were checked against the 110 dpi anchor figure pages and in grayscale. Color, text and plot marks remain visible at print size. Each caption starts with a bold statement about the illustrated design or comparison.

| File | Label | Page | Width | Icons | Flow / arrow over text | Text overlap | Readable | Style / grayscale | Caption and preview | Reference comparison | Fix | Pass |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fig_overview.tex | fig:overview | 2 | Full | Contour strokes | Clear / none | None | Yes | Pass | Bold first sentence, inspected | #54534 Fig. 1 and #59058 Fig. 1 | Paired card geometry, visible schematic label | Pass |
| fig_threat_model.tex | fig:threat | 11 | Full | None | Clear / none | None | Yes | Pass | Bold first sentence, inspected | #59058 Fig. 1 | Shortened evaluator label and separated arrow lanes | Pass |
| fig_pipeline.tex | fig:pipeline | 11 | Full | None | Clear / none | None | Yes | Pass | Bold first sentence, inspected | #54534 Fig. 1(b) | Moved trust labels outside dashed enclosure | Pass |
| fig_experimental_setup.tex | fig:setup | 12 | Full | None | Clear / none | None | Yes | Pass | Bold first sentence, inspected | #59058 Figs. 1 and 5 | Lowered reference lane for clean arrowhead clearance | Pass |
| fig_gap_evidence.tex | fig:gap | 13 | Full | Square and circle marks | N/A | None | Yes | Pass | Bold first sentence, inspected | #54534 Fig. 3 | Shared ticks; explicit pending label | Pass for placeholder |
| pgfplots_results.tex | fig:ablation | 13 | Full | Square and circle marks | N/A | None | Yes | Pass | Bold first sentence, inspected | #59058 Fig. 10 | Shortened and rotated tick labels | Pass for placeholder |
| pgfplots_results.tex | fig:adaptive | 13 | Full | Square and triangle marks | N/A | None | Yes | Pass | Bold first sentence, inspected | #54534 Figs. 2 and 9 | Removed duplicate y labels from right panel | Pass for placeholder |

Figure 1 and the experiment design diagrams are illustrations. Figures 5–7 need a fresh render and audit after measured data are imported.
