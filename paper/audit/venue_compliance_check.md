# ACL 2027 / ARR venue compliance

Checked 24 November 2026. Official sources are the [ACL 2027 main call](https://2027.aclweb.org/calls/main/), [ARR call](https://aclrollingreview.org/cfp), [ARR dates](https://aclrollingreview.org/dates), and the [ACL style repository](https://github.com/acl-org/acl-style-files).

| Requirement | State | Evidence |
| --- | --- | --- |
| Target and cycle | Pass for specified venue | ACL 2027 uses ARR. The last eligible ARR deadline is January 4, 2027, 11:59 p.m. AoE. Confirm the live submission and commitment links. |
| Official template | Pass | 11pt article and review option. acl.sty and acl_natbib.bst byte-match upstream d5adc823ff0f80f98c80405ca0ab66c68e684409. |
| Paper size, columns, Times, line numbering | Pass | PDF metadata shows A4. The standard two-column review layout, Times and line numbers are visible. Default dimensions are untouched. |
| Eight-page long-paper body | Pass | Main content including the abstract and conclusion occupies pages 1–8. Total PDF is 14 pages without padding. |
| Required unnumbered Limitations | Pass | Starts on page 8 immediately after Conclusion. |
| Ethical Considerations | Pass as draft | Starts on page 8 before References. Uses ARR's recommended heading. |
| Responsible NLP checklist | Draft | Local checklist covers evidence available and questions pending. Confirm answers in the live form. |
| Source citation style and reference page exemption | Pass | ACL natbib style selected by acl.sty. References start on page 8 after the ethics section. |
| Appendices in the same PDF after references | Pass | Appendix A begins on page 10. |
| Section order | Pass | Introduction, Related Work, Task and Threat Model, Data and Paired Tone Measurement, ToneSafe, Evaluation, Analysis and Conclusion, followed by exempt sections. |
| Figure columns | Pass | All seven figures use full-width float environments. TikZ diagrams occupy the full canvas. PGFPlots are inset for axis-label and panel margins. |
| Anonymity and PDF properties | Pass for manuscript | Anonymous ACL submission; blank PDF Author field. No affiliations, acknowledgements, grants or identifying project links in manuscript. |
| Build status | Pass | latexmk -pdf resolves references and cites. No missing glyph or overfull boxes. Routine underfull layout diagnostics and the MiKTeX update advisory remain. |
| Completed original experiments | Pending | This is a format-checked protocol draft. Outcome tables, three result plots and the substantive review evidence still require data. |

| Section | Starts |
| --- | ---: |
| Abstract and Introduction | 1 |
| Related Work and Task and Threat Model | 2 |
| Data and Paired Tone Measurement | 3 |
| ToneSafe | 4 |
| Evaluation | 5 |
| Analysis | 7 |
| Conclusion, Limitations, Ethical Considerations, References | 8 |
| Appendix A | 10 |
| Appendix B | 11 |
| Appendices C and D | 12 |
