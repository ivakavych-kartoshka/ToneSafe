# ToneSafe

Anonymous ACL 2027 / ARR long-paper draft. Open main.pdf for the compiled manuscript and main.tex for the LaTeX entry point. This draft specifies the study and leaves pending outcomes visibly unpopulated.

- sections and appendix contain the manuscript.
- figures and tables contain the editable TikZ, PGFPlots and TeX components.
- results contains the generated plot and table inputs and their provenance.
- code contains the experiment scaffold. See code/README.md for configuration, dependencies and resource estimates.
- audit contains scope, citation, method, figure, venue and reviewer checks.
- figure_previews contains manuscript renderings. reference_figures contains 23 reference figure-bearing page renderings for local style review. The supplied ICLR review copies and their previews are local research materials.

## Compile

Run latexmk -pdf main.tex from this directory with BibTeX, the listed LaTeX packages and Perl available. The official upstream acl.sty and acl_natbib.bst are pinned at commit d5adc823ff0f80f98c80405ca0ab66c68e684409. The style selects its own bibliography style. On this Windows host, adding the installed Git for Windows usr/bin directory to PATH supplies Perl for MiKTeX's latexmk launcher.

For production submission use the compiled anonymous PDF only after resolving audit/TODO_before_submission.md. Remove study-side private data paths and never package restricted datasets or the supplied reference pages with a review supplement.
