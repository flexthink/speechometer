# speechometer

Reusable SpeechBrain-compatible metrics for evaluating generated and
reconstructed speech.

## Metrics

The speech metrics are available from `speechometer.metrics.speech_metrics`:

- `UTMOSStats` and `DNSMOSStats` for non-intrusive speech quality
- `STOIStats` and `PESQStats` for reference-based intelligibility and quality
- `MelDistanceStats` and `STFTDistanceStats` for spectral distortion
- `ASRPerplexityStats` for transcript language-model perplexity
- `SpkSimWavLMStats` and `SpkSimECAPATDNNStats` for speaker similarity
- `ABXMetricStats` for corpus-level phoneme ABX discriminability with
  frame-level representations and phoneme alignments
- `PhonemePCAMetricStats` for a phoneme-category PCA visualization and its
  complete reproducibility dataset

The ZeroSpeech spoken-language-model metrics are available from
`speechometer.metrics.slm_metrics`:

- `SWUGGYStats` for ZeroSpeech 2021 lexical word/non-word accuracy
- `SBLIMPStats` for ZeroSpeech 2021 syntactic sentence-pair accuracy
- `TSCStats` for Topic Story Cloze continuation-selection accuracy

All metric wrappers implement the common `SpeechMetricStats.append(...)`,
`summarize(...)`, and `write_reports(...)` interface.

`ABXMetricStats.append(ids, features, length, phoneme_alignments)` takes
representations shaped `(batch, frames, dimensions)`. Each phoneme alignment
is a sequence of mappings with `phoneme` (or `phone`), `start`, and `end`,
where the offsets are zero-based frame indices and `end` is exclusive. Add a
`speaker` field to an alignment when within/across-speaker ABX is required.

`SWUGGYStats(gold_file)` accumulates language-model scores with
`append(ids, scores)` and uses the official evaluator to calculate overall
and in-vocabulary accuracy. ZeroSpeech is an optional dependency because its
legacy build configuration needs this installation workaround:

```bash
python -m pip install numpy cython
python -m pip install --no-build-isolation '.[zerospeech2021]'
```

`SBLIMPStats(gold_file)` has the same `append(ids, scores)` API and optional
dependency, returning the official syntactic accuracy and per-error-type CSV
report.

`TSCStats` takes `append(ids, positive_scores, negative_scores)`. It expects
scores of the complete positive and topic-mismatched negative stories; set
`higher_is_better=False` when using per-token perplexity or loss.

`PhonemePCAMetricStats(phonemes, categorization)` consumes the corresponding
2D examples or 3D batches through `append(ids, features, length)`. Its
`write_reports(path)` method fits PCA on per-phoneme mean embeddings, writes
`phoneme_pca.png`, and stores the raw embeddings, labels, fitted PCA state,
projections, and plot colors in `phoneme_pca.hdf5`.

Whisper-backed metrics use `WhisperTranscriber`, which loads the tokenizer
with the already loaded model configuration. It checks both `save_path` and
the default Hugging Face cache before attempting a download, including older
setups where model and tokenizer files were cached separately. Hugging Face
offline mode still applies. An explicitly supplied transcriber or Whisper
model is reused.

## Attribution

The DNSMOS, STOI, PESQ, Mel distance, STFT distance, and ASR perplexity
implementations were adapted from Luca Della Libera's Apache-2.0-licensed
[audiocodecs](https://github.com/lucadellalib/audiocodecs) SLM recipe. The
original copyright and license notice is retained in [NOTICE](NOTICE), and a
copy of Apache License 2.0 is included in `LICENSES/Apache-2.0.txt`.
