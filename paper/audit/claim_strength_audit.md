# Claim strength audit

| Original or possible claim | Disposition |
| --- | --- |
| No paper reports tone errors. | Removed. Prior ASR and TTS papers explicitly define or use TER. |
| ToneSafe introduces the first tone-error metric. | Wording narrowed to a watermark-conditioned paired estimator. Priority for watermark-specific measurement remains undetermined. |
| Word identity depends only on F0. | Replaced by the role of contours and the documented contribution of phonation and context. |
| Figure 1 shows an actual watermark changing má to mà at PESQ 4.3. | Figure and caption identify a possible event and a schematic value. The figure supplies no baseline evidence. |
| ToneSafe keeps every syllable in its category. | Recast as a training objective and empirical question. |
| ToneSafe improves robustness or reduces TER. | All RQ answers explicitly await results. |
| The listener study confirms the classifier. | Sample size is a design target and approval and ratings are pending. |
| Threshold calibration ensures 1% FPR. | Restricted to empirical calibration performance. Held-out FPR and uncertainty are separate. |
| One 32 GB GPU fits the full workload. | Treated as a design budget. Ledger and memory pilot pending. |
| Watermark detection establishes authenticity. | Limited to a signal tied to the verifier and tested channel. |
| Redwing or SimpleMark results generalize to these corpora. | No anchor result is transferred. Anchor method statements cite the supported descriptions. |
