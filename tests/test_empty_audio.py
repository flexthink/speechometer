import math
from unittest.mock import Mock

import pytest
import torch

from speechometer.metrics import speech_metrics as metrics


@pytest.mark.parametrize(
    ("metric_class", "expected"),
    [
        (metrics.UTMOSStats, {"score": 1.0}),
        (metrics.DNSMOSStats, {"p808_mos": 1.0}),
        (metrics.STOIStats, {"score": 0.0}),
        (metrics.PESQStats, {"score": -0.5}),
        (metrics.MelDistanceStats, {"score": math.inf}),
        (metrics.STFTDistanceStats, {"score": math.inf}),
        (metrics.ASRPerplexityStats, {"perplexity": math.inf}),
        (metrics.NISQAStats, dict.fromkeys(
            ("mos", "noisiness", "discontinuity", "coloration", "loudness"),
            1.0,
        )),
        (metrics.SpkSimECAPATDNNStats, {"score": -1.0}),
        (metrics.SpkSimWavLMStats, {"score": -1.0}),
    ],
)
def test_empty_waveforms_bypass_scalar_backends(metric_class, expected):
    # Leave the scorer uninitialized to catch any attempt to invoke it.
    metric = metric_class.__new__(metric_class)
    metric.clear()
    metric.append(["zero", "rounded"], torch.ones(2, 8), torch.tensor([0.0, 0.01]))
    metric.append(["width-zero"], torch.empty(1, 0), None)

    assert metric.ids == ["zero", "rounded", "width-zero"]
    assert metric.scores == [expected] * 3
    for key, value in expected.items():
        assert metric.summarize(f"{key}_mean") == value
        assert metric.summarize(f"{key}_median") == value


def test_mixed_dnsmos_batch_preserves_scores_and_order():
    metric = metrics.DNSMOSStats.__new__(metrics.DNSMOSStats)
    metric.clear()
    metric.sample_rate = 16000
    metric._score = Mock(side_effect=[4.0, 3.0])

    metric.append(
        ["before", "empty", "after"],
        torch.ones(3, 8),
        torch.tensor([1.0, 0.0, 0.5]),
    )

    assert metric.ids == ["before", "empty", "after"]
    assert metric.scores == [{"p808_mos": value} for value in (4.0, 1.0, 3.0)]
    assert [call.args[0].size for call in metric._score.call_args_list] == [8, 4]


def test_paired_metric_skips_zero_length_reference():
    metric = metrics.PESQStats.__new__(metrics.PESQStats)
    metric.clear()
    metric.append(
        ["empty-ref"], torch.ones(1, 8), torch.ones(1),
        wavs_ref=torch.ones(1, 8), length_ref=torch.zeros(1),
    )
    assert metric.scores == [{"score": -0.5}]


def test_asr_counts_empty_generation_as_deletions_without_transcribing_it():
    metric = metrics.ASRStats.__new__(metrics.ASRStats)
    metric.metrics = metric._init_metrics()
    metric.clear()
    metric.transcriber = Mock()
    metric.transcriber.transcribe.side_effect = [["yes"], ["yes"]]
    metric.append(
        ["empty", "valid"], torch.ones(2, 8), torch.tensor([0.0, 1.0]),
        text=["two words", "yes"], wavs_ref=torch.ones(2, 8),
        length_ref=torch.ones(2), sample_rate=24000, sample_rate_ref=16000,
    )

    assert metric.transcriber.transcribe.call_count == 2
    assert metric.transcriber.transcribe.call_args_list[0].kwargs["wavs"].shape == (1, 8)
    assert metric.transcriber.transcribe.call_args_list[1].args[0].shape == (1, 8)
    for stats in metric.metrics.values():
        assert stats.ids == ["empty", "valid"]
        assert [score["WER"] for score in stats.scores] == [100.0, 0.0]


def test_speech_bleu_empty_prediction_is_recorded_without_transcription():
    metric = metrics.SpeechBLEUStats.__new__(metrics.SpeechBLEUStats)
    metric.bleu = Mock()
    metric.transcriber = Mock()
    metric.clear()
    metric.append(["empty"], torch.empty(1, 0), None, text=["two words"])

    metric.transcriber.transcribe.assert_not_called()
    metric.bleu.append.assert_called_once_with(
        ids=["empty"], predict=[""], targets=[["two words"]]
    )
