# Reviewer audit

## Scope and contributions

The manuscript follows A7's bilingual question, five methods, released baseline family, five study steps, locked transformations, ablations, adaptive pitch-shift case and native-listener study. Its proposed contributions are a paired tone-error measurement design, tone-constrained waveform embedding and separate native tone-identification and MOS outcomes. The abstract and conclusion disclose the evidence still required.

The closest overlap is tone-aware ASR and TTS evaluation, including ViTone and prior uses of TER. The novelty record found no exact combined study. The title names the design goal. The text avoids a priority claim and avoids transferring Redwing or SimpleMark empirical performance.

## Major objections to resolve

1. **Lack of results.** An ARR long paper must present a complete contribution. All four tables, three data plots, classifier validation, cost results and the listening outcomes require verified data. The schematic in Figure 1 cannot establish that the failure is common or caused by any named baseline.
2. **Scorer validity.** The lesson from changed predicted labels depends on clean eligibility, dialectal and contextual effects, alignment and human agreement. Report false and missed flips, coverage, per-tone results and independent evaluator behavior. Generated speech and medical speech require separate reports.
3. **Strength and compatibility.** Compare aligned clips and matched operating points where the released interfaces allow it. For SimpleMark, publish the verified source and configuration or report its unavailability and impact on completeness. Disclose payload pilots, durations, calibration resolution and failed decode denominators.
4. **Attribution of lexical damage after edits.** Show attack-only, marked-only and matched post-attack effects. Voice conversion requires intelligibility and independent re-alignment before claiming tone damage. Qualify what a protected-band test at fixed semitones holds constant.
5. **Quality-valid adaptive comparisons.** Register the channel budget and filtering before evaluation. A content-destroying transform gives weak evidence for practical removal. Report eligible and unconditional examples separately.
6. **People, institutions and reproducibility.** Approval and listener materials remain pending. Verify medical-audio terms and adaptation rights. The scaffold still requires approved data, complete model integrations, full training, and production analysis for all protocols. Isolated CPU and export checks establish basic code behavior. GPU resource use and scientific outcomes require the full experiment.

## Mechanics

The distribution PDF builds with the ACL kit, has eight body pages and 14 total, contains the mandatory sections, and is anonymous. Seven figures have passed the draft visual review. The BibTeX audit finds 42 entries, with one anonymous anchor. The DOI and named-version follow-ups are in citation_todo.md. The only remaining LaTeX diagnostics are underfull layout reports and the MiKTeX update advisory. No proofs are claimed. The main evidence, licences, approvals and format rechecks are in TODO_before_submission.md.
