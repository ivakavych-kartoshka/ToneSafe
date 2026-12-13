# Method audit

| Item | Definition and assumptions | Verification or remaining gap |
| --- | --- | --- |
| Classifier TER | Eq. 1, fraction of clean-eligible aligned spans with a different or missing marked prediction. Lower is better. | Formula and scorer scaffold implemented. Both language classifiers, abstention calibration and human validity are pending. |
| Human TER | Same paired estimator using independently adjudicated labels. Clean side determines eligibility. | Rater design specified. Obtain approval, register sampling, collect labels and quantify missingness. |
| Tone shifts against reference | Clean-to-marked confusion with regression, correction and signed error differences. | Prespecified. The production per-tone and direction export still needs study integration. |
| F0 error and loss | Mean absolute local soft-bin difference in cents on clean voiced frames. Training coefficient uses 100-cent units. | A CPU fixture produced finite marked-side gradients for the three losses. Validate pitch octave errors, voiced coverage and alternative pitch estimator. |
| Tone consistency | Clean-detached KL to marked posterior. | Implemented. Validate calibration and assess errors with an independent scorer and human judgments. |
| Residual band | Hann STFT residual-to-host energy in a clean-F0-centered tapered mask. | Implemented as a penalty. Measure realized ratio and mask eligibility. Could allow changes outside the protected band or in phonation. |
| Payload bit accuracy | Eq. 6, correct independently scored bits divided by all target bits. Absent predictions count as wrong. | Per-cell and exporter implement ratio-of-sums. Pilot bits excluded in the stock WavMark setup. Track matched payload eligibility and report decoder coverage. |
| CER | Eq. 7, pooled character edit count over reference characters. | Implemented. Check Mandarin script mapping under the selected ASR checkpoint. Separate watermarked versus attack-only quality and alignment. |
| PESQ and STOI | Mean standardized score on valid clean-reference pairs. Use wideband PESQ for comparator continuity. | Implementation hooks added. Check conformance vectors and timestamp alignment. P.862/P.862.2 are legacy methods. Confirm executable/use rights for the study. |
| MOS | Arithmetic mean of observed 1–5 judgments on balanced assignments. | Input merger supports MOS sums and counts. Separate ratings and two-way speaker/listener inference remain pending. |
| Presence and removal | Threshold frozen at empirical calibration FPR ≤1%. TPR/FPR use separate denominators, removal is conditional on detection before the channel. | Threshold and raw components implemented. Validate the calibration sample and unsupported binary-score conditions. Export the conditional statistic and uncertainty from diagnostics. |
| Attacks and controls | Identity, codecs, resampling, duration-preserving pitch change and voice conversion. An informed case targets the public band. | Local scaffold exists, with conversion adapter and exact valid-alignment policy pending. Document all channel versions and matched attack-only controls. |
| RQ1–RQ3 tests | Matched speaker-level mean differences, sign-flip inference, Holm family correction and cluster intervals. | Code tested on an isolated fixture. Confirm exchangeability, denominators, channel completeness and sparse strata on actual data. |
| Code resource bound | FFT cost scales as O(F N log N) for F frames and FFT length N. Frozen networks add forward and marked-side backward compute. | Analytical operation count. The 32 GB budget and runtimes require pilot measurements. |

## Formal statements

The draft includes metric definitions, a training objective, one training and evaluation algorithm and an asymptotic FFT cost statement. It makes no theorem, proposition, certification claim, or general false-positive guarantee.
