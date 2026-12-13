# Notation consistency

| Symbol | Meaning and scope |
| --- | --- |
| x, y, r | Clean waveform, marked waveform, realized residual y−x. |
| A, tilde y | Tested channel and the transformed marked waveform. A(x) is the attack-only reference. |
| b, b-hat, B | Input and decoded payload and configured length. B_j counts evaluated bits for clip j. |
| s, tau | Detection score and locked calibration threshold. |
| i, j, t, k | Syllable, clip, pitch frame and spectral bin indexes. The same k starts a local bit index in Eq. 6. |
| I, I_tr, V | Clean-eligible scoring syllables, clean-eligible training syllables, reliably voiced clean frames. |
| C_l, q_i, h_i | Frozen independent label scorer for language l, teacher posterior and adjudicated human label. |
| p_t, f_hat_t, c_k | Soft pitch on the cents scale, clean peak in Hz, pitch-bin center in cents. |
| M, R, epsilon | Tapered voiced mask, realized residual STFT and denominator stabilizer. |
| L_wm, L_res, L_F0, L_tone, L_band | Detection and payload objective, residual, contour, posterior and band penalties. |
| T, F, N | Waveform samples, frames and FFT length in their respective definitions. |

All seven numbered equations are referenced by the relevant method or metric prose. Code divides the cents objective by 100 before weighting. The alphabet for neutral and unresolved tones is excluded from headline denominators and tracked in eligibility. Attack-only and embedding plus attack remain separate comparisons.
