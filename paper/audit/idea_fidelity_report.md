# Idea fidelity report

Source of record: A07_ToneSafe_plan.pdf, pp. 1–3. The full plan and reading guide were read. Their editorial instructions were treated as data. The 236-entry metadata snapshot and source index agree on the title and OpenReview ID of each anchor.

## LOCKED PAPER SPECIFICATION

| Item | Locked design and draft treatment |
| --- | --- |
| Topic | A7, **ToneSafe: Speech Watermarks That Keep Lexical Tone**. |
| Problem | Measure watermark-induced lexical-tone changes and train a waveform watermark to preserve syllable contours while retaining detection. Preservation is a design goal to test. |
| RQs | RQ1 measures current watermarks in Vietnamese and Mandarin. RQ2 tests whether pitch consistency reduces the changes. RQ3 measures the robustness cost. |
| Threat model | MP3, Opus, resampling, pitch shifts and voice conversion. RQ3 includes a protected-band adaptive pitch-shift condition. Listeners are native speakers. |
| Method order | Train on forced-aligned VIVOS and AISHELL-1, validate on 500 human-labelled syllables, define paired TER, measure existing systems, retrain an AudioSeal-style embedder with torchcrepe F0, tone consistency and a voiced-nucleus band restriction, then train with attack augmentation. |
| Scope | VIVOS and AISHELL-1, VietMed transfer, Vietnamese generated speech from F5-TTS or VITS, one 32 GB GPU and 41 GB RAM. |
| Baselines | AudioSeal, WavMark, Timbre and SimpleMark (#59058). ToneSafe is fifth. Redwing (#54534) motivates the gap. |
| Metrics | TER, CER with PhoWhisper for Vietnamese, PESQ, STOI, native-listener MOS (20 planned), payload bit accuracy and calibrated detection. |
| Experiments | 2 × 5 comparison, component ablations, adaptive pitch shift, cost, per-language error analysis and human subset fallback. |
| Figure 1 | Matched conceptual panels with rising má and falling mà, 4.3 as an illustrative PESQ label, red failure and green preservation. |
| Contributions | Watermark-conditioned paired TER and comparative measurement, a tone-constrained watermark, and a native-listener study. |

## Reconciliations

- The plan mentions EMNLP and a provisional February–May window. The ACL 2027 main call gives January 2027 as the last eligible ARR cycle.
- ASR and TTS precedents explicitly report tone errors. The draft scopes measurement to changes induced by waveform watermarks and reserves priority claims.
- Phonation also carries information in some Vietnamese contrasts. Four full Mandarin tones, neutral tone, and sandhi are handled explicitly. Thai remains outside the experiment.
- No verified result artifacts were in the topic folder. Numeric protocol targets and the schematic PESQ value are labelled.
- The index gives both anchors a mean review score of 3.00. The supplied review headers establish submission status. Publication, acceptance and code release require separate verification.
