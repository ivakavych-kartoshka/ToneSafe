
# ToneSafe experiment scaffold

The checked-in result assets are empty protocol placeholders. The standard-library matrix and export paths run independently of models, participant audio and GPU libraries. The model-facing scripts expect a local research environment with Python 3.11 or 3.12, a matching CUDA build of PyTorch and torchaudio, the packages in requirements.txt, FFmpeg with MP3 and Opus encoders, and approved data and checkpoint access. Create an environment and pin exact revisions after the initial compatibility checks.

## Prepare the study assets

Run commands from the paper directory. Force-align the original VIVOS and AISHELL-1 recordings using Montreal Forced Aligner, then export the syllable and nucleus intervals alongside tone labels created from the checked pronunciation rulebooks. Keep intended labels and human heard-tone labels in different files. Use 16 kHz sample coordinates for the aligned data and exclude neutral or ambiguous syllables from the two main inventories.

- clips.csv fields: clip_id, corpus, language, speaker_id, source_id, split, wav, transcript. Split names are teacher, scorer, dev, calibration and test. Reserve teacher and scorer speakers independently. Keep official test speakers held out.
- syllables.csv fields: clip_id, start_sample, end_sample, nucleus_start, nucleus_end, tone, eligible. Use numeric categories 1–6 (Vietnamese) and 1–4 (Mandarin), with zero for flagged ineligible items. See appendix A for dialect and sandhi handling.
- Use one permitted reference per TTS speaker and record TTS checkpoint, revision and rights before import. VietMed admission follows its item-level provenance review.

    python code/protocol.py prepare --clips input/clips.csv --syllables input/syllables.csv --root input --out runs/manifest
    python code/protocol.py plan code/configs/rq1.json --out runs/rq1.csv
    python code/protocol.py plan code/configs/rq2.json --out runs/rq2.csv
    python code/protocol.py plan code/configs/rq3.json --out runs/rq3.csv

## Train and score

Copy configs/local.example.json to the local run area and update all checkpoint paths. Fit four tone models, one teacher and one independent scorer per language. Check development performance and calibrate the confidence threshold before fitting the watermark. Perform native-speaker validation and inspect confusion before committing to the score policy. The classifiers use waveform syllables and expose an ordinary PyTorch checkpoint.

    python code/train.py --data runs/manifest --out checkpoints/vi-teacher.pt tone --language vi --split teacher
    python code/train.py --data runs/manifest --out checkpoints/vi-scorer.pt tone --language vi --split scorer
    python code/train.py --data runs/manifest --out checkpoints/zh-teacher.pt tone --language zh --split teacher
    python code/train.py --data runs/manifest --out checkpoints/zh-scorer.pt tone --language zh --split scorer
    python code/train.py --data runs/manifest --out checkpoints/full-17.pt --seed 17 watermark --settings runs/local.json --variant full
    python code/score.py cell --data runs/manifest --settings runs/local.json --method ToneSafe --checkpoint checkpoints/full-17.pt --corpus VIVOS --seed 17 --out runs/full-vi-17.csv
    python code/score.py cell --data runs/manifest --settings runs/local.json --method AudioSeal --corpus AISHELL-1 --channel mp3 --severity 64 --out runs/audioseal-zh-mp3-64-17.csv

The plan commands enumerate conditions. Run each cell serially or use the institution's local scheduler, with one GPU training job at a time. Fit each RQ2 variant for seeds 17, 31 and 47. The scaffold starts from AudioSeal's released generator and detector. Its STE is used for length-preserving transformations. Voice conversion uses a detached, clip-level augmentation and a clean update. The nucleus_stress module supplies the local adaptive-target and adjacent-band controls from marked-waveform pitch tracks. Voice conversion requires a separate local adapter. Register a qualified conversion checkpoint and adapter before including voice conversion in training. The AudioSeal and WavMark APIs require locally compatible releases. WavMark's stock Python wrapper treats its synchronization prefix as a fixed pilot and exposes 16 user bits. Presence is a pilot event unless a verified score adapter exposes the underlying continuous score.

Timbre and SimpleMark adapters may be loaded from a local Python module exposing Adapter(settings, device), a bits attribute, embed(wave, payload), and decode(wave) returning a presence score and bits. Optional channel adapters expose transform(wave, sample_rate, name, severity). Use the paper's registered conditions and matched controls. These modules, checkpoint provenance, force-alignment models, licensing decisions, listening workflow, diagnostic per-tone plots and two-way listening inference require study-side integration. Leave unsupported cells absent and record the cause in the run ledger.

## Export to the manuscript

Each score cell produces a metrics CSV and separate diagnostics and calibration files. After adjudication export per-clip counts (human_flips, human_total, mos_sum, mos_count) associated with the clean scoring conditions, leaving unavailable fields blank. Run stats.py on the merged observation file for registered speaker-level contrasts. Complete the two-way listening analysis on the raw rating files. Merge scored cells and feed the result to the manuscript exporter.

    python code/score.py merge runs/full-vi-17.csv runs/audioseal-zh-mp3-64-17.csv --out runs/observations.csv
    python code/stats.py runs/observations.csv --out runs/contrasts.csv
    python code/protocol.py export --observations runs/observations.csv
    latexmk -pdf main.tex

Use --listening on the merge step when adjudicated summaries are ready. Export writes ratio-of-sums per seed, cell means and sample SD, gap/ablation/adaptive plot CSVs, TeX rows and a source hash. Partial data remain labelled and missing outcomes are shown with an em dash. The original protocol placeholders can be recreated with export given an empty destination and no observation input.

## Resource estimates

Planning estimates only, based on serial execution and four-second crops. Measure a 100-step pilot on the 32 GB RTX 5000 Ada and scale from its wall time.

| Work | Initial scheduling allowance |
| --- | --- |
| Corpus normalization and forced alignment | 3–12 CPU hours, additional asset-download time |
| Four tone-model fits and clean classification | 6–20 GPU hours |
| RQ1 released watermark comparison and scoring | 3–12 GPU hours |
| RQ2 full and six ablated variants, 3 seeds | 4–16 GPU hours per run, 84–336 GPU hours total |
| RQ3 codec, resampling and pitch grids | 6–18 GPU hours plus codec CPU time |
| Conversion cells and adaptive controls | 6–30 additional GPU hours after adapter validation |
| Listening | Schedule separately after approvals; pilot duration and burden with the study team |

Use a microbatch of six with four accumulation steps as a starting point. The supplied trainer uses float32. If needed, lower the microbatch and increase accumulation to preserve the effective batch size, or validate mixed precision on the detector and generator while keeping pitch reductions in float32. Limit preprocessing workers and stream audio from disk to stay within 41 GB RAM. Run a short profiling experiment for each channel and hardware configuration before sweeping. The local CPU smoke test passed the voiced loss and gradient, tone classifier, resampling, targeted pitch stress, CER normalization, and threshold checks. The observation exporter, paired tests and LaTeX build also passed on an isolated fixture. GPU runtime and memory are unmeasured.
