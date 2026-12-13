# Before submission

## Deadline and submission

- The ACL 2027 main call lists **January 4, 2027, 11:59 p.m. AoE** as its last eligible ARR submission deadline. This is January 5 at 18:59 in UTC+7. The February to May window in the plan is superseded for this target. Confirm the live January ARR form, rolling deadlines, commitment date and URL, sustainable-reviewing obligations and author declarations. The call listed the acceptance date as TBD when checked.
- The pinned ACL/ARR kit is upstream commit d5adc823ff0f80f98c80405ca0ab66c68e684409. Recheck against the January form. ARR recommends Ethical Considerations as the optional ethics heading, so the draft uses it in place of the brief's Ethics Statement wording.
- Maintain anonymous review metadata and add authors, affiliations and acknowledgement information only at the authorized camera-ready stage.

## Evidence required

- Run RQ1 on the four released baselines and ToneSafe in both languages. Verify neutral, tone-sandhi, dialect, voicing and alignment coverage. Populate the gap display with the paired classifier and independently adjudicated human values.
- Validate two classifiers and independent scorers, including the 500-syllable audit. Check calibration and acoustic versus heard-tone disagreements.
- Run RQ2 with three paired seeds for the full method and each ablation. Report paired uncertainties, calibration and quality, including errors by tone and corpus.
- Run RQ3 for all prescribed transformations and the adaptive pitch comparison, paired clean and attack-only controls, payload and presence metrics, and timing and GPU cost. Validate alignment and content retention for converted speech.
- Complete the 20-listener study after approval. Merge the human results and MOS exports. The complete set of manuscript tables and three data plots currently contain placeholders.
- Confirm operational checkpoints and licenses for all baselines, especially SimpleMark, and the Vietnamese F5-TTS or VITS voice assets. Pin FFmpeg, trained scorers, voice conversion model, transforms and dataset revisions. Record timing, peak memory, training windows and held-out configuration differences.
- Complete the production adapters for Timbre, SimpleMark and voice conversion and validate the provided model-facing paths. Verify mixed precision before using it. Run the cluster analysis on the study observations and finish the two-way listener analysis and per-tone diagnostic exports.
- Fix model coverage and sensitivity before claiming low detector cost, lexical fidelity or low false alarms. No proof is outstanding. These are empirical claims.

## People and assets

- Obtain applicable ethics approval or exemption before recruitment, adjudication or evaluation with restricted human data. Finalize native-speaker recruitment, consent, compensation, withdrawal and data deletion terms.
- Verify VietMed recording provenance and version-specific permissions, and document exclusions. Review VIVOS's noncommercial and share-alike terms, the applicable AISHELL-1 release, redistributable model outputs and generated voice rights.
- Decide what corpus manifests, derived features, audio, code and weights can be shared. Record any confidential disclosure decision about removal findings before publication.
- Refresh the novelty search. Resolve SimpleMark anonymity and availability, check the named Redwing for a published version, and refresh metadata for ViTone. The citation follow-up ledger lists outstanding verification.
- Update abstract, contributions, RQ answers, figures, limitation wording and ARR checklist after results. Recompile and visually inspect the final review PDF. Placeholder-free empirical evaluation is required before submission.
