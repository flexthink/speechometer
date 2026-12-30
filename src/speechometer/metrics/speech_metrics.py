"""Reusable speech metric wrappers.

Some metrics were adopted from the DASB benchmark
https://github.com/speechbrain/benchmarks

DNSMOS, STOI, PESQ, Mel distance, STFT distance, and ASR perplexity are
adapted from the Apache-2.0-licensed ``lucadellalib/audiocodecs`` project:
https://github.com/lucadellalib/audiocodecs

Authors
 * Artem Ploujnikov 2026
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
import csv
from functools import wraps
from itertools import groupby
import json
import os
from os import PathLike
import re
import string
from pathlib import Path
from typing import Any, Mapping, Sequence, TextIO

import numpy as np
import torch
import torchaudio

from speechbrain.dataio.dataio import length_to_mask
from speechbrain.decoders.seq2seq import S2SWhisperGreedySearcher
from speechbrain.inference.speaker import SpeakerRecognition
from speechbrain.integrations.huggingface import Whisper
from speechbrain.utils.fetching import fetch
from speechbrain.utils.importutils import LazyModule
from speechbrain.utils.logger import get_logger
from speechbrain.utils.metric_stats import ErrorRateStats, MetricStats
from speechometer.models.utmos import UTMOSModel
from transformers import (
    AutoModelForAudioXVector,
    AutoModelForCausalLM,
    AutoTokenizer,
)

from speechometer.stats import descriptive_statistics
from speechometer.utils import undo_padding

from .bleu import BLEUStats

logger = get_logger(__name__)

nisqa = LazyModule("nisqa", "torchmetrics.functional.audio.nisqa", None)
librosa = LazyModule("librosa", "librosa", None)
onnxruntime = LazyModule("onnxruntime", "onnxruntime", None)
pesq = LazyModule("pesq", "torchmetrics.functional.audio.pesq", None)
stoi = LazyModule("stoi", "torchmetrics.functional.audio.stoi", None)
fastabx = LazyModule("fastabx", "fastabx", None)
h5py = LazyModule("h5py", "h5py", None)
matplotlib = LazyModule("matplotlib", "matplotlib", None)
plt = LazyModule("plt", "matplotlib.pyplot", None)
polars = LazyModule("polars", "polars", None)

RE_PUNCTUATION = re.compile(
    "|".join(re.escape(char) for char in string.punctuation)
)
SEPARATOR_WIDTH = 80

ASR_METRICS = ["wer", "cer", "dwer", "dcer"]
ASR_METRIC_KIND = {
    "wer": "word",
    "cer": "character",
    "dwer": "word",
    "dcer": "character",
}

ASR_METRIC_TARGETS = {
    "wer": "text",
    "cer": "text",
    "dwer": "ground_pred",
    "dcer": "ground_pred",
}

ASR_WHISPER_DEFAULT_SOURCE = "openai/whisper-small"

SPKSIM_WAVLM_DEFAULT_MODEL_HUB = "microsoft/wavlm-base-sv"

UTMOS_SAMPLE_RATE = 16000
UTMOS_DEFAULT_SOURCE = "chaanks/UTMOS"
UTMOS_DEFAULT_SOURCE_BASE = "chaanks/wav2vec2-small"
UTMOS_DEFAULT_MODEL_NAME = "utmos.ckpt"
UTMOS_DEFAULT_SAVE_DIR = "./pretrained_models"
UTMOS_DEFAULT_JUDGE_ID = 288
UTMOS_DEFAULT_DOMAIN_ID = 0

AUDIOCODECS_METRIC_SAMPLE_RATE = 16000
PESQ_MINIMUM_SCORE = -0.5
DNSMOS_INPUT_LENGTH = 9.01
DNSMOS_DEFAULT_MODEL_PATH = Path(__file__).with_name("model_v8.onnx")
ASR_PERPLEXITY_DEFAULT_MODEL_HUB = "meta-llama/Llama-3.2-1B"


def _pesq_has_no_utterances(error: Exception) -> bool:
    """Whether a PESQ backend error means the waveform contains no speech.

    ``cypesq`` normally exposes this as ``NoUtterancesError``. Some versions
    instead leak a ``ValueError`` while converting the resulting NaN.
    """
    return error.__class__.__name__ == "NoUtterancesError" or (
        isinstance(error, ValueError)
        and str(error) == "cannot convert float NaN to integer"
    )


def _has_audio(wavs, length):
    if wavs.size(-1) == 0:
        return torch.zeros(len(wavs), dtype=torch.bool, device=wavs.device)
    if length is None:
        return torch.ones(len(wavs), dtype=torch.bool, device=wavs.device)
    return (length.to(wavs.device) * wavs.size(-1)).round() > 0


def _skip_empty_audio(*, paired=False, shared_reference_length=False):
    """Keep empty utterances out of waveform backends, preserving report order."""
    def decorate(append):
        @wraps(append)
        def wrapped(
            self,
            ids,
            wavs,
            length,
            text=None,
            wavs_ref=None,
            length_ref=None,
            sample_rate=None,
            sample_rate_ref=None,
            language=None,
        ):
            valid = _has_audio(wavs, length)
            if paired and wavs_ref is not None:
                ref_length = length_ref
                if ref_length is None and shared_reference_length:
                    ref_length = length
                valid &= _has_audio(wavs_ref, ref_length).to(valid.device)

            stop = 0
            for has_audio, group in groupby(valid.tolist()):
                start = stop
                stop += sum(1 for _ in group)
                rows = slice(start, stop)
                batch_text = text[rows] if text is not None else None
                if has_audio:
                    append(
                        self, ids[rows], wavs[rows],
                        length[rows] if length is not None else None,
                        batch_text,
                        wavs_ref[rows] if wavs_ref is not None else None,
                        length_ref[rows] if length_ref is not None else None,
                        sample_rate, sample_rate_ref, language,
                    )
                else:
                    self._append_empty(ids[rows], batch_text)

        return wrapped

    return decorate


class SpeechMetricStats(MetricStats, ABC):
    @abstractmethod
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluates a batch of samples

        Arguments
        ---------
        ids : list
            The utterance IDs
        wavs : torch.Tensor
            A batch of waveforms
        length : torch.Tensor
            Relative lengths
        text : list | None
            Text labels corresponding to the waveforms
        wavs_ref : torch.Tensor | None
            A batch of waveforms (ground truth)
        length_ref : torch.Tensor | None
            Relative lengths (ground truth)
        sample_rate : int | None
            The sample rate of the waveforms
        sample_rate_ref : int | None
            The sample rate of the reference waveforms
        language : str | None
            The language identifier, if applicable
        """
        pass

    def write_report(self, filestream: TextIO, **kwargs: dict) -> None:
        """Outputs a detailed CSV report for the metric

        Arguments
        ---------
        filestream : TextIO
            The target stream
        **kwargs: dict
            Metric-specific arguments
        """
        pass

    def write_reports(self, path: str | PathLike) -> None:
        """Outputs all relevant reports for the metric to the specified path

        Arguments
        ---------
        path : str | PathLike
            The path where reports will be output
        """
        pass

    def summarize(self, field: str | None = None) -> Any:
        """Computes the summary if not already computed and returns
        either the entire summary or one of the available fields

        Arguments
        ---------
        field : str | None
            The name of the field to be retreived

        Returns
        -------
        result : Any
            a dictionary with computed statistics if no field is provided
            or a specific value from that dictionary if one is provided
        """
        summary = self._summarize()
        return summary.get(field) if field is not None else summary

    def _summarize(self) -> dict:
        """Computes the summary

        Returns
        -------
        summary : dict
            A dictionary of computed statistics
        """
        if not self.summary:
            self.summary = descriptive_statistics(self.scores)
        return self.summary

    def write_stats(self, filestream: TextIO):
        """Outputs high-level summary statistics

        Arguments
        ---------
        filestream : TextIO
            The target stream
        """
        summary = self._summarize()
        json.dumps(summary, filestream, indent=4)


class SingleMetricStats(SpeechMetricStats):
    def __init__(self):
        self.clear()
        self.report_key = type(self).__name__.replace("Stats", "").lower()

    def _append_empty(self, ids: list, text: list | None) -> None:
        self.append_scores(ids, [self.empty_scores.copy() for _ in ids])

    def append_scores(
        self, ids: list, scores: torch.Tensor | list, key: str = "score"
    ) -> None:
        """Adds scores from a metrc

        Argument
        --------
        ids : list
            A list of data identifiers
        scores : torch.Tensor | list
            A single tensor of scores or a list
            of dicts
        key : str
            If a tensor is provided, this will be
            used as a dictionary key
        """
        if torch.is_tensor(scores):
            scores = [{key: score} for score in scores.cpu().tolist()]
        self.scores.extend(scores)
        self.ids.extend(ids)
        self.summary = {}

    def write_report(self, filestream: TextIO, **kwargs: dict) -> None:
        """Outputs a detailed CSV report for the metric

        Arguments
        ---------
        filestream : TextIO
            The target stream
        **kwargs: dict
            Metric-specific arguments
        """
        if not self.scores:
            return
        columns = ["id"] + list(self.scores[0].keys())
        writer = csv.DictWriter(filestream, fieldnames=columns)
        writer.writeheader()
        for uttid, scores in zip(self.ids, self.scores):
            row = {"id": uttid, **scores}
            writer.writerow(row)

    def write_reports(self, path: str | PathLike) -> None:
        """Outputs all relevant reports for the metric to the specified path

        Arguments
        ---------
        path : str | PathLike
            The path where reports will be output
        """
        path = Path(path)
        file_name = path / f"{self.report_key}.csv"
        with open(file_name, "w") as report_file:
            self.write_report(report_file)


class ABXMetricStats(SpeechMetricStats):
    """Corpus-level phoneme ABX discriminability statistics.

    Frame-level representations and their phoneme alignments are accumulated
    with :meth:`append`.  The ABX task is evaluated when :meth:`summarize` is
    called, so A, B, and X tokens can come from different batches.

    Each alignment is a sequence of mappings.  A mapping must contain
    ``phoneme`` (or ``phone``), ``start``, and ``end``.  ``start`` and ``end``
    are zero-based frame offsets into the corresponding representation, with
    ``end`` exclusive.  Optional ``speaker``, ``prev-phone``,
    ``next-phone``, and any other label fields are passed to fastabx.  Missing
    context labels are inferred from neighbouring aligned phonemes.

    Arguments
    ---------
    on : str
        fastabx ON condition. By default the phoneme label is used.
    by : Sequence[str] | None
        fastabx BY conditions. Defaults to phonetic context and speaker.
    across : Sequence[str] | None
        fastabx ACROSS conditions.
    distance : str
        fastabx distance name.
    max_size_group, max_x_across : int | None
        Optional fastabx subsampling limits.
    seed : int
        Random seed used by the fastabx subsampler.
    weighted : bool
        Use size-weighted aggregation when no ``levels`` are given.
    levels : Sequence[tuple[str, ...] | str] | None
        Explicit fastabx collapse levels. Takes precedence over ``weighted``.
    """

    def __init__(
        self,
        on: str = "#phone",
        by: Sequence[str] | None = ("prev-phone", "next-phone", "speaker"),
        across: Sequence[str] | None = None,
        distance: str = "angular",
        max_size_group: int | None = 10,
        max_x_across: int | None = None,
        seed: int = 0,
        weighted: bool = True,
        levels: Sequence[tuple[str, ...] | str] | None = None,
    ):
        self.on = on
        self.by = list(by) if by is not None else None
        self.across = list(across) if across is not None else None
        self.distance = distance
        self.max_size_group = max_size_group
        self.max_x_across = max_x_across
        self.seed = seed
        self.weighted = weighted
        self.levels = levels
        self.clear()

    def clear(self):
        """Discard all accumulated representations and alignments."""
        self.ids = []
        self._features = []
        self._labels = []
        self.summary = {}

    def append(
        self,
        ids: list,
        features: torch.Tensor,
        length: torch.Tensor | None,
        phoneme_alignments: Sequence[Sequence[Mapping[str, Any]]],
    ) -> None:
        """Accumulate representations and their phoneme alignments.

        ``features`` must have shape ``(batch, frames, dimensions)``.  When
        padded, ``length`` contains SpeechBrain-style relative frame lengths.
        """
        if features.ndim != 3:
            raise ValueError(
                "features must have shape (batch, frames, dimensions)"
            )
        if len(ids) != len(features) or len(ids) != len(phoneme_alignments):
            raise ValueError(
                "ids, features, and phoneme_alignments must have one item "
                "per batch element"
            )
        if length is not None and len(length) != len(features):
            raise ValueError("length must contain one item per batch element")

        utterances = (
            undo_padding(features, length)
            if length is not None
            else list(features)
        )
        for uttid, representation, alignment in zip(
            ids, utterances, phoneme_alignments
        ):
            self._append_alignment(uttid, representation, alignment)
        self.summary = {}

    def _append_alignment(
        self,
        uttid: str,
        representation: torch.Tensor,
        alignment: Sequence[Mapping[str, Any]],
    ) -> None:
        for position, item in enumerate(alignment):
            if not isinstance(item, Mapping):
                raise TypeError("each phoneme alignment must be a mapping")
            phone = item.get("phoneme", item.get("phone"))
            if phone is None:
                raise ValueError(
                    "each phoneme alignment needs 'phoneme' or 'phone'"
                )
            if "start" not in item or "end" not in item:
                raise ValueError(
                    "each phoneme alignment needs 'start' and 'end'"
                )
            start, end = int(item["start"]), int(item["end"])
            if not 0 <= start < end <= len(representation):
                raise ValueError(
                    f"invalid frame range [{start}, {end}) for utterance {uttid!r}"
                )
            previous = alignment[position - 1] if position else None
            following = (
                alignment[position + 1]
                if position + 1 < len(alignment)
                else None
            )
            labels = dict(item)
            labels["#phone"] = phone
            labels.setdefault("prev-phone", self._phone_or_boundary(previous))
            labels.setdefault("next-phone", self._phone_or_boundary(following))
            labels.setdefault("speaker", "<unknown>")
            labels["id"] = str(uttid)
            self.ids.append(uttid)
            self._features.append(representation[start:end].detach().cpu())
            self._labels.append(labels)

    @staticmethod
    def _phone_or_boundary(item: Mapping[str, Any] | None) -> str:
        if item is None:
            return "<boundary>"
        phone = item.get("phoneme", item.get("phone"))
        if phone is None:
            raise ValueError(
                "each phoneme alignment needs 'phoneme' or 'phone'"
            )
        return str(phone)

    def summarize(self, field: str | None = None) -> Any:
        """Compute and return the corpus ABX error rate."""
        if not self.summary:
            if not self._features:
                self.summary = {}
            else:
                self.summary = {"abx_error_rate": self._compute_score()}
        return self.summary.get(field) if field is not None else self.summary

    def write_report(self, filestream: TextIO, **kwargs: dict) -> None:
        """Write the corpus ABX error rate as a one-row CSV report."""
        summary = self.summarize()
        if not summary:
            return
        writer = csv.DictWriter(filestream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    def write_reports(self, path: str | PathLike) -> None:
        """Write the corpus ABX report to ``abxmetric.csv``."""
        with open(Path(path) / "abxmetric.csv", "w") as report_file:
            self.write_report(report_file)

    def _compute_score(self) -> float:
        feature_dim = self._features[0].shape[-1]
        if any(feature.shape[-1] != feature_dim for feature in self._features):
            raise ValueError(
                "all representations must have the same feature size"
            )
        indices = {}
        offsets = []
        offset = 0
        for index, feature in enumerate(self._features):
            next_offset = offset + len(feature)
            indices[index] = (offset, next_offset)
            offsets.append(feature)
            offset = next_offset
        data = torch.cat(offsets, dim=0).float().contiguous()
        labels = polars.DataFrame(self._labels)
        dataset = fastabx.Dataset(
            labels, fastabx.InMemoryAccessor(indices, data)
        )
        subsampler = fastabx.Subsampler(
            self.max_size_group, self.max_x_across, seed=self.seed
        )
        task = fastabx.Task(
            dataset,
            on=self.on,
            by=self.by,
            across=self.across,
            subsampler=subsampler,
        )
        score = fastabx.Score(task, self.distance)
        if self.levels is not None:
            return float(score.collapse(levels=self.levels))
        return float(score.collapse(weighted=self.weighted))


class PhonemePCAMetricStats(SpeechMetricStats):
    """PCA visualization of phoneme-labelled representations.

    Following Huang et al. (2026), PCA is fitted on the average embedding for
    each phoneme and all individual examples are then projected into that
    two-dimensional space. The plot colors examples by phoneme category and
    draws the per-phoneme means as larger, black-edged markers.

    Arguments
    ---------
    phonemes : Sequence[str]
        Phoneme label for every representation frame that will be appended,
        in append order.
    categorization : Mapping[str, str] | Sequence[str]
        Mapping from phoneme labels to display categories, or one category for
        each item in ``phonemes``.
    image_name : str
        Name of the PNG written by :meth:`write_reports`.
    data_name : str
        Name of the HDF5 file written by :meth:`write_reports`.
    category_colors : Mapping[str, str] | None
        Optional Matplotlib colors keyed by category.
    """

    def __init__(
        self,
        phonemes: Sequence[str],
        categorization: Mapping[str, str] | Sequence[str],
        image_name: str = "phoneme_pca.png",
        data_name: str = "phoneme_pca.hdf5",
        category_colors: Mapping[str, str] | None = None,
    ):
        self.phonemes = [str(phoneme) for phoneme in phonemes]
        if isinstance(categorization, Mapping):
            self.categorization = {
                str(phoneme): str(category)
                for phoneme, category in categorization.items()
            }
        else:
            if len(categorization) != len(self.phonemes):
                raise ValueError(
                    "categorization must contain one category per phoneme"
                )
            self.categorization = {}
            for phoneme, category in zip(self.phonemes, categorization):
                category = str(category)
                if (
                    phoneme in self.categorization
                    and self.categorization[phoneme] != category
                ):
                    raise ValueError(
                        f"phoneme {phoneme!r} has multiple categories"
                    )
                self.categorization[phoneme] = category
        self.image_name = image_name
        self.data_name = data_name
        self.category_colors = dict(category_colors or {})
        self.clear()

    def clear(self) -> None:
        """Discard accumulated representations and fitted PCA state."""
        self.ids = []
        self._features = []
        self._phoneme_offset = 0
        self._pca = None
        self.summary = {}

    def append(
        self,
        ids: list,
        features: torch.Tensor,
        length: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        """Accumulate phoneme-labelled embeddings.

        ``features`` may be ``(examples, dimensions)`` or
        ``(batch, frames, dimensions)``. For batched padded input, ``length``
        contains SpeechBrain-style relative frame lengths. Labels are consumed
        from ``phonemes`` in the same order as the unpadded feature frames.
        """
        if features.ndim == 2:
            if length is not None:
                raise ValueError("length is only valid for 3D batched features")
            feature_parts = [features]
            if len(ids) == len(features):
                example_ids = [str(item) for item in ids]
            elif len(ids) == 1:
                example_ids = [str(ids[0])] * len(features)
            else:
                raise ValueError(
                    "ids must contain one ID per example or one batch ID"
                )
        elif features.ndim == 3:
            if len(ids) != len(features):
                raise ValueError("ids must contain one ID per batch element")
            if length is not None and len(length) != len(features):
                raise ValueError(
                    "length must contain one item per batch element"
                )
            feature_parts = (
                undo_padding(features, length)
                if length is not None
                else list(features)
            )
            example_ids = [
                str(uttid)
                for uttid, part in zip(ids, feature_parts)
                for _ in range(len(part))
            ]
        else:
            raise ValueError(
                "features must have shape (examples, dimensions) or "
                "(batch, frames, dimensions)"
            )

        flat_features = torch.cat(feature_parts, dim=0).detach().cpu()
        next_offset = self._phoneme_offset + len(flat_features)
        if next_offset > len(self.phonemes):
            raise ValueError(
                "more feature examples were appended than phoneme labels"
            )
        labels = self.phonemes[self._phoneme_offset : next_offset]
        missing = sorted(set(labels) - self.categorization.keys())
        if missing:
            raise ValueError(f"phonemes missing from categorization: {missing}")
        self._features.append(flat_features)
        self.ids.extend(example_ids)
        self._phoneme_offset = next_offset
        self._pca = None
        self.summary = {}

    def summarize(self, field: str | None = None) -> Any:
        """Return dataset size and fitted PCA explained-variance statistics."""
        pca = self._fit_pca()
        if not self.summary:
            self.summary = {
                "num_examples": len(pca["phonemes"]),
                "num_phonemes": len(pca["phoneme_names"]),
                "pc1_explained_variance_ratio": float(
                    pca["explained_variance_ratio"][0]
                ),
                "pc2_explained_variance_ratio": float(
                    pca["explained_variance_ratio"][1]
                ),
            }
        return self.summary.get(field) if field is not None else self.summary

    def write_report(self, filestream: TextIO, **kwargs: dict) -> None:
        """Write PCA summary statistics as a one-row CSV report."""
        summary = self.summarize()
        writer = csv.DictWriter(filestream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    def write_reports(self, path: str | PathLike) -> None:
        """Write the PCA image and its complete reproducibility dataset."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        pca = self._fit_pca()
        colors = self._plot(path / self.image_name, pca)
        self._write_hdf5(path / self.data_name, pca, colors)

    def _fit_pca(self) -> dict[str, Any]:
        if self._pca is not None:
            return self._pca
        if not self._features:
            raise ValueError("no features have been appended")
        if self._phoneme_offset != len(self.phonemes):
            raise ValueError(
                f"received {self._phoneme_offset} feature examples for "
                f"{len(self.phonemes)} phoneme labels"
            )
        features = torch.cat(self._features, dim=0).float().numpy()
        if not np.isfinite(features).all():
            raise ValueError("features must contain only finite values")
        phonemes = np.asarray(self.phonemes, dtype=object)
        phoneme_names = np.asarray(
            list(dict.fromkeys(self.phonemes)), dtype=object
        )
        if len(phoneme_names) < 2:
            raise ValueError("PCA requires examples from at least two phonemes")
        phoneme_means = np.stack(
            [
                features[phonemes == phoneme].mean(axis=0)
                for phoneme in phoneme_names
            ]
        )
        if min(phoneme_means.shape) < 2:
            raise ValueError("PCA requires at least two feature dimensions")

        pca_mean = phoneme_means.mean(axis=0)
        centered_means = phoneme_means - pca_mean
        _, singular_values, right_singular_vectors = np.linalg.svd(
            centered_means, full_matrices=False
        )
        components = right_singular_vectors[:2]
        explained_variance = singular_values[:2] ** 2 / (len(phoneme_means) - 1)
        total_variance = (singular_values**2).sum()
        if total_variance == 0:
            raise ValueError("phoneme mean embeddings have zero variance")
        explained_variance_ratio = singular_values[:2] ** 2 / total_variance
        projected_examples = (features - pca_mean) @ components.T
        projected_phoneme_means = centered_means @ components.T
        categories = np.asarray(
            [self.categorization[phoneme] for phoneme in self.phonemes],
            dtype=object,
        )
        phoneme_categories = np.asarray(
            [self.categorization[phoneme] for phoneme in phoneme_names],
            dtype=object,
        )
        self._pca = {
            "features": features,
            "phonemes": phonemes,
            "categories": categories,
            "phoneme_names": phoneme_names,
            "phoneme_categories": phoneme_categories,
            "phoneme_means": phoneme_means,
            "pca_mean": pca_mean,
            "components": components,
            "explained_variance": explained_variance,
            "explained_variance_ratio": explained_variance_ratio,
            "projected_examples": projected_examples,
            "projected_phoneme_means": projected_phoneme_means,
        }
        return self._pca

    def _category_color_map(self, categories: np.ndarray) -> dict[str, Any]:
        category_names = list(dict.fromkeys(categories.tolist()))
        cmap = plt.get_cmap("tab10")
        return {
            category: self.category_colors.get(category, cmap(index % 10))
            for index, category in enumerate(category_names)
        }

    def _plot(self, image_path: Path, pca: dict[str, Any]) -> dict[str, Any]:
        matplotlib.use("Agg")
        colors = self._category_color_map(pca["categories"])
        figure, axis = plt.subplots(figsize=(8, 8))
        for category, color in colors.items():
            mask = pca["categories"] == category
            axis.scatter(
                pca["projected_examples"][mask, 0],
                pca["projected_examples"][mask, 1],
                color=color,
                s=8,
                alpha=0.2,
                edgecolors="none",
                label=category,
            )
            mean_mask = pca["phoneme_categories"] == category
            axis.scatter(
                pca["projected_phoneme_means"][mean_mask, 0],
                pca["projected_phoneme_means"][mean_mask, 1],
                color=color,
                s=55,
                edgecolors="black",
                linewidths=0.8,
                zorder=3,
            )
        axis.set_xlabel("Principal Component 1")
        axis.set_ylabel("Principal Component 2")
        axis.legend(frameon=True)
        figure.tight_layout()
        figure.savefig(image_path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        return colors

    def _write_hdf5(
        self,
        data_path: Path,
        pca: dict[str, Any],
        colors: Mapping[str, Any],
    ) -> None:
        string_type = h5py.string_dtype(encoding="utf-8")
        with h5py.File(data_path, "w") as output:
            output.attrs["schema_version"] = 1
            output.attrs["pca_fit_data"] = "per-phoneme mean embeddings"
            raw = output.create_group("raw")
            raw.create_dataset("embeddings", data=pca["features"])
            raw.create_dataset(
                "phonemes", data=pca["phonemes"], dtype=string_type
            )
            raw.create_dataset(
                "categories", data=pca["categories"], dtype=string_type
            )
            raw.create_dataset(
                "ids",
                data=np.asarray(self.ids, dtype=object),
                dtype=string_type,
            )

            fitted = output.create_group("pca")
            fitted.create_dataset("mean", data=pca["pca_mean"])
            fitted.create_dataset("components", data=pca["components"])
            fitted.create_dataset(
                "explained_variance", data=pca["explained_variance"]
            )
            fitted.create_dataset(
                "explained_variance_ratio",
                data=pca["explained_variance_ratio"],
            )
            fitted.create_dataset(
                "projected_examples", data=pca["projected_examples"]
            )
            fitted.create_dataset(
                "phoneme_names", data=pca["phoneme_names"], dtype=string_type
            )
            fitted.create_dataset(
                "phoneme_categories",
                data=pca["phoneme_categories"],
                dtype=string_type,
            )
            fitted.create_dataset(
                "phoneme_mean_embeddings", data=pca["phoneme_means"]
            )
            fitted.create_dataset(
                "projected_phoneme_means",
                data=pca["projected_phoneme_means"],
            )

            plot = output.create_group("plot")
            category_names = np.asarray(list(colors), dtype=object)
            plot.create_dataset(
                "category_names", data=category_names, dtype=string_type
            )
            plot.create_dataset(
                "category_rgba",
                data=np.asarray(
                    [matplotlib.colors.to_rgba(colors[name]) for name in colors]
                ),
            )


class Transcriber(ABC):
    """An ASR transcriber wrapper"""

    @abstractmethod
    def transcribe(
        self,
        wavs: torch.Tensor,
        length: torch.Tensor,
        sample_rate: int,
        language: str = None,
    ) -> list:
        """Makes an ASR prediction

        Arguments
        ---------
        wavs : torch.Tensor
            Raw waveforms
        length : torch.Tensor
            Relative lengths
        sample_rate : int
            The sample rate of the waveform
        language : str
            The language identifier

        Returns
        -------
        predictions : list
            The text predictions
        """
        pass


class CachedWhisper(Whisper):
    """Load Whisper's tokenizer from save_path, including older split caches."""

    def __init__(self, source, save_path, *args, **kwargs):
        self._tokenizer_cache_dir = save_path
        super().__init__(source, save_path, *args, **kwargs)

    def load_tokenizer(self, source, **kwargs):
        # SpeechBrain does not pass save_path to this hook. Reuse the loaded
        # config: recent AutoTokenizer versions also require config.json,
        # which older downloads kept only in the model cache.
        kwargs["config"] = self.model.config
        cache_dirs = list(dict.fromkeys((self._tokenizer_cache_dir, None)))
        for cache_dir in cache_dirs:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    source, cache_dir=cache_dir, local_files_only=True, **kwargs
                )
            except OSError:
                continue
            except TypeError as exc:
                # Transformers 4.52+ can call open(None) for a missing
                # Whisper vocab.json in a model-only snapshot.
                if str(exc) != (
                    "expected str, bytes or os.PathLike object, not NoneType"
                ):
                    raise
                continue
            if CachedWhisper._tokenizer_has_vocabulary(tokenizer):
                self.tokenizer = tokenizer
                return

        # Only fetch after checking both caches. HF_HUB_OFFLINE still applies.
        tokenizer = AutoTokenizer.from_pretrained(
            source, cache_dir=self._tokenizer_cache_dir, **kwargs
        )
        if not CachedWhisper._tokenizer_has_vocabulary(tokenizer):
            raise OSError(
                f"Whisper tokenizer for {source!r} has an incomplete vocabulary"
            )
        self.tokenizer = tokenizer

    @staticmethod
    def _tokenizer_has_vocabulary(tokenizer) -> bool:
        # Transformers can return an empty BPE tokenizer from a model-only
        # snapshot. SpeechBrain requires both leading punctuation encodings.
        return all(
            tokenizer.encode(probe, add_special_tokens=False)
            for probe in ("hello", " -", " '")
        )


class WhisperTranscriber(Transcriber):
    """A Transcriber implementation for Whisper

    Attributes
    ----------
    source : str | None
        The source (path or HuggingFace hub) of the
        Whisper model to use
    model : torch.nn.Module | Non
        A pre-loaded Whisper model. Useful for situations
        where a single training recipe uses Whisper for
        more than only the metric or for multiple metrics
    sample_rate : int
        The sample rate of the Whisper model
    min_decode_ratio : float
        The minimum decode ratio
    max_decode_ratio : float
        The maximum decode ratio
    unbatch : bool
        Whether to "undo" batches and process
        one example at a time. This has been known to
        improve performance
    run_opts : dict | None
        Runtime options

        "device": the device identifier
    """

    def __init__(
        self,
        source: str | None = None,
        model: torch.nn.Module | None = None,
        save_path: str | PathLike | None = None,
        sample_rate: int = 22050,
        min_decode_ratio: float = 0.0,
        max_decode_ratio: float = 1.0,
        unbatch: bool = True,
        run_opts: dict | None = None,
    ):
        if source is None:
            source = ASR_WHISPER_DEFAULT_SOURCE
        if run_opts is None:
            run_opts = {}
        if save_path is None:
            save_path = "."
        if model is not None:
            self.model = model
        else:
            self.model = CachedWhisper(
                source,
                save_path,
                sample_rate,
                freeze=True,
                freeze_encoder=True,
            )
        self.sample_rate = sample_rate
        self.model.tokenizer.set_prefix_tokens("english", "transcribe", False)
        self.searcher = S2SWhisperGreedySearcher(
            self.model,
            min_decode_ratio=min_decode_ratio,
            max_decode_ratio=max_decode_ratio,
        )
        device = run_opts.get("device", next(self.model.parameters()).device)
        self.unbatch = unbatch
        self.to(device)

    def transcribe(
        self,
        wavs: torch.Tensor,
        length: torch.Tensor,
        sample_rate: int,
        language: str = None,
    ) -> list:
        """Makes an ASR prediction

        Arguments
        ---------
        wavs : torch.Tensor
            Raw waveforms
        length : torch.Tensor
            Relative lengths
        sample_rate : int
            The sample rate of the waveform
        language : str
            The language identifier

        Returns
        -------
        predictions : list
            The text predictions
        """
        if self.unbatch:
            full_length = torch.ones(1, device=wavs.device)
            wavs = undo_padding(wavs, length)
            result = [
                self._transcribe(
                    wavs=wavs_item.unsqueeze(0),
                    length=full_length,
                    sample_rate=sample_rate,
                    language=language,
                )[0]
                for wavs_item in wavs
            ]
        else:
            result = self._transcribe(
                wavs=wavs,
                length=length,
                sample_rate=sample_rate,
                language=language,
            )
        return result

    def _transcribe(
        self,
        wavs: torch.Tensor,
        length: torch.Tensor,
        sample_rate: int,
        language: str = None,
    ) -> list:
        """Makes an ASR prediction

        Arguments
        ---------
        wavs : torch.Tensor
            Raw waveforms
        length : torch.Tensor
            Relative lengths
        sample_rate : int
            The sample rate of the waveform
        language : str
            The language identifier

        Returns
        -------
        predictions : list
            The text predictions
        """
        if sample_rate is None:
            sample_rate = self.sample_rate
        if language is not None:
            self.model.tokenizer.set_prefix_tokens(
                language=language, task="transcribe", predict_timestamps=False
            )
            self.searcher.set_task("transcribe")
        wavs = torchaudio.functional.resample(
            wavs, sample_rate, self.sample_rate
        )
        wavs = self.model.pad_or_trim(wavs)
        mels = self.model.log_mel_spectrogram(wavs)
        enc_out = self.model.forward_encoder(mels)
        predictions, _, _, _ = self.searcher(enc_out.detach(), length)
        predictions = self.model.tokenizer.batch_decode(
            predictions, skip_special_tokens=True
        )
        predictions = [normalize(text) for text in predictions]
        return predictions

    def to(self, device: str | torch.device) -> "Transcriber":
        """Transfers this module to the spcieifed device

        Arguments
        ---------
        device : str | torch.device
            the target device

        Returns
        -------
        result : Transcriber
            The evaluator, on the correct device
        """
        self.model = self.model.to(device)
        return self


class ASRStats(SpeechMetricStats):
    """A base class for ASR-based evaluators

    Arguments
    ---------
    transcriber : Transcriber | Callable | None
        The ASR wrapper to use
    save_path: str | PathLike | None
        The path to save the transcriber model
        (if the default model is used)
    run_opts : dict | None
        Run options for the transcriber
    """

    def __init__(
        self,
        transcriber: Transcriber | Callable | None = None,
        save_path: str | PathLike | None = None,
        run_opts: dict | None = None,
    ):
        self.ids = []
        self.metrics = self._init_metrics()
        if transcriber is None:
            self.transcriber = WhisperTranscriber(
                save_path=save_path, run_opts=run_opts
            )
        elif isinstance(transcriber, Transcriber):
            self.transcriber = transcriber
        else:
            self.transcriber = transcriber(run_opts=run_opts)
        self.clear()

    def _init_metrics(self):
        return {
            key: ErrorRateStats(
                split_tokens=ASR_METRIC_KIND[key] == "character"
            )
            for key in ASR_METRICS
        }

    def clear(self):
        """Clears the metrics"""
        self.ids = []
        for metric in self.metrics.values():
            metric.clear()
        self.summary = {}

    @_skip_empty_audio(paired=True)
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluates a batch of samples

        Arguments
        ---------
        ids : list
            The utterance IDs
        wavs : torch.Tensor
            A batch of waveforms
        length : torch.Tensor
            Relative lengths
        text : list | None
            Text labels corresponding to the waveforms
        wavs_ref : torch.Tensor | None
            A batch of waveforms (ground truth)
        length_ref : torch.Tensor | None
            Relative lengths (ground truth)
        sample_rate : int | None
            The sample rate of the waveforms
        sample_rate_ref : int | None
            The sample rate of the reference waveforms
        language : str | None
            The language identifier, if applicable
        """
        self.ids.extend(ids)
        if sample_rate_ref is None:
            sample_rate_ref = sample_rate
        predictions = self.transcriber.transcribe(
            wavs=wavs, length=length, sample_rate=sample_rate, language=language
        )
        predictions_words = self._split_words(predictions)
        text_words = self._split_words(text)
        predictions_ref = self.transcriber.transcribe(
            wavs_ref,
            length_ref,
            sample_rate_ref,
            language,
        )
        predictions_ref_words = self._split_words(predictions_ref)
        self._update_metrics(
            self.metrics,
            ids,
            predictions_words,
            predictions_ref_words,
            text_words,
        )

    def _append_empty(self, ids: list, text: list | None) -> None:
        # No transcript can be produced for an empty waveform. Use the label
        # for all four error rates and count every reference token as deleted.
        labels = text if text is not None else [""] * len(ids)
        targets = [
            normalize(label).split() or ["<missing>"] for label in labels
        ]
        self.ids.extend(ids)
        self._update_metrics(self.metrics, ids, [[] for _ in ids], targets, targets)

    def _update_metrics(
        self,
        metrics: dict[str, ErrorRateStats],
        ids: list,
        predictions_words: list,
        predictions_ref_words: list,
        text_words: list,
    ):
        for key, metric in metrics.items():
            target_kind = ASR_METRIC_TARGETS[key]
            if target_kind == "text":
                target_words = text_words
            else:
                target_words = predictions_ref_words
            metric.append(ids, predictions_words, target_words)

    def _split_words(self, items: str) -> list:
        return [normalize(utt_seq).split(" ") for utt_seq in items]

    def summarize(self, field: str | None = None) -> Any:
        """Computes the summary if not already computed and returns
        either the entire summary or one of the available fields

        Arguments
        ---------
        field : str | None
            The name of the field to be retreived

        Returns
        -------
        result : Any
            a dictionary with computed statistics if no field is provided
            or a specific value from that dictionary if one is provided
        """
        summary = self._summarize()
        return summary.get(field) if field is not None else summary

    def _summarize(self) -> dict:
        scores = {key: metric.scores for key, metric in self.metrics.items()}
        summary = {
            stat_key: value
            for key, item_scores in scores.items()
            for stat_key, value in descriptive_statistics(
                item_scores, "WER", key
            ).items()
        }
        micro_stats = {
            f"{key}_micro": metric.summarize("WER")
            for key, metric in self.metrics.items()
        }
        summary.update(micro_stats)
        return summary

    def to(self, device: str | torch.device) -> "ASRStats":
        """Transfers this module to the spcieifed device

        Arguments
        ---------
        device : str | torch.device
            the target device

        Returns
        -------
        result : ASRStats
            The evaluator, on the correct device
        """
        self.model = self.model.to(device)
        return self

    def write_report(self, filestream: TextIO, **kwargs: dict):
        """Write metric statistics to a file-like object.

        Arguments
        ---------
        filestream : TextIO
            An open file or file-like object to which stats will be written.
        **kwargs : dict
            Method-specific arguments

            Supported:
            key: the metric key
        """
        key = kwargs.pop("key")
        if key is not None:
            metric = self.metrics[key]
            metric.write_stats(filestream)
        else:
            for key, metric in self.metrics.items():
                print(key, file=filestream)
                print(file=filestream)
                metric.write_stats(filestream)

    def write_reports(self, path: str | PathLike) -> None:
        """Outputs all relevant reports for the metric to the specified path

        Arguments
        ---------
        path : str | PathLike
            The path where reports will be output
        """
        path = Path(path)
        for key in self.stats_keys:
            file_name = path / f"{key}_report.txt"
            with open(file_name, "w") as report_file:
                self.write_report(report_file, key=key)

    stats_keys = ASR_METRICS


class UTMOSStats(SingleMetricStats):
    """A metric implementing UTMOS

    Arguments
    ---------
    sample_rate : int
        The audio sample rate
    source : str, optional
        The HuggingFace hube name for the encoder
    source_base : str, optional
        The source for the base model (wav2vec2)
    save_path : str | PathLike | None
        The path where the model will be saved
    model_name : str, optional
        The name of the model
    features_dim : int, optional
        The features dimension
    num_domains : int, optional
        The number of domains
    domain_dim : int, optional
        The dimension of each domain
    num_judges : int, optional
        The number of "judges"
    judge_dim : int, optional
        The dimension of each judge
    decoder_hidden_size : int, optional
        The size of the decoder hidden state
    domain_id : int, optional
        The domain identifier
    judge_id : int, optional
        The judge identifier
    run_opts : dict | None
        Run options when instantiating the metric
    """

    empty_scores = {"score": 1.0}

    def __init__(
        self,
        sample_rate: int = 16000,
        source: str = None,
        source_base: str = None,
        save_path: str | PathLike | None = None,
        model_name: str = "utmos.ckpt",
        features_dim: int = 768,
        num_domains: int = 3,
        domain_dim: int = 128,
        num_judges: int = 3000,
        judge_dim: int = 128,
        decoder_hidden_size: int = 512,
        domain_id: int = None,
        judge_id: int = None,
        run_opts: dict | None = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.clear()

        if source is None:
            source = UTMOS_DEFAULT_SOURCE
        if source_base is None:
            source_base = UTMOS_DEFAULT_SOURCE_BASE
        if model_name is None:
            model_name = UTMOS_DEFAULT_MODEL_NAME
        if save_path is None:
            save_path = UTMOS_DEFAULT_SAVE_DIR
        if domain_id is None:
            domain_id = UTMOS_DEFAULT_DOMAIN_ID
        if judge_id is None:
            judge_id = UTMOS_DEFAULT_JUDGE_ID
        if sample_rate is None:
            sample_rate = UTMOS_SAMPLE_RATE

        encoder_path = Path(save_path)
        encoder_path.mkdir(parents=True, exist_ok=True)
        self.model = UTMOSModel(
            source=source_base,
            save_path=encoder_path.as_posix(),
            features_dim=features_dim,
            num_domains=num_domains,
            domain_dim=domain_dim,
            num_judges=num_judges,
            judge_dim=judge_dim,
            decoder_hidden_size=decoder_hidden_size,
        )

        # Download utmos model checkpoint
        fetch(model_name, source, save_path)
        model_path = Path(save_path) / model_name
        assert model_path.exists()

        # Load weights
        state_dict = torch.load(model_path)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.domain_id = domain_id
        self.judge_id = judge_id

        if run_opts:
            device = run_opts.get("device")
            if device:
                self.model.to(device)

    @_skip_empty_audio()
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluates a batch of samples

        Arguments
        ---------
        ids : list
            The utterance IDs
        wavs : torch.Tensor
            A batch of waveforms
        length : torch.Tensor
            Relative lengths
        text : list | None
            Text labels corresponding to the waveforms
        wavs_ref : torch.Tensor | None
            A batch of waveforms (ground truth)
        length_ref : torch.Tensor | None
            Relative lengths (ground truth)
        sample_rate : int | None
            The sample rate of the waveforms
        sample_rate_ref : int | None
            The sample rate of the reference waveforms
        language : str | None
            The language identifier, if applicable
        """
        if wavs.dim() > 2:
            wavs = wavs.squeeze(1)

        # Resample
        hyp_audio = wavs
        if sample_rate is not None:
            hyp_audio = torchaudio.functional.resample(
                wavs, sample_rate, self.sample_rate
            )

        self.model.device = hyp_audio.device
        self.model.to(hyp_audio.device)
        output = self.model(hyp_audio)
        self.append_scores(ids, output)


def _resample_audio(
    wavs: torch.Tensor,
    sample_rate: int | None,
    default_sample_rate: int,
    target_sample_rate: int = AUDIOCODECS_METRIC_SAMPLE_RATE,
) -> torch.Tensor:
    """Resample audio, using a metric's configured rate as the fallback."""
    source_rate = default_sample_rate if sample_rate is None else sample_rate
    if source_rate == target_sample_rate:
        return wavs
    return torchaudio.functional.resample(wavs, source_rate, target_sample_rate)


def _unpadded_audio(
    wavs: torch.Tensor, length: torch.Tensor | None
) -> list[torch.Tensor]:
    """Return individual unpadded waveforms."""
    if length is None:
        return list(wavs)
    return undo_padding(wavs, length)


class DNSMOSStats(SingleMetricStats):
    """Deep Noise Suppression Mean Opinion Score (DNSMOS P.808).

    This is the DNSMOS implementation used by the audiocodecs SLM recipe.
    The bundled ONNX model is evaluated over 9.01-second windows at 16 kHz.

    Arguments
    ---------
    sample_rate : int
        Default input sample rate.
    model : object | None
        An existing ONNX Runtime session.
    model_path : str | PathLike | None
        Path to the DNSMOS P.808 ONNX model.
    """

    empty_scores = {"p808_mos": 1.0}

    def __init__(
        self,
        sample_rate: int = AUDIOCODECS_METRIC_SAMPLE_RATE,
        model: object | None = None,
        model_path: str | PathLike | None = None,
        run_opts: dict | None = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        if model is None:
            model_path = (
                DNSMOS_DEFAULT_MODEL_PATH
                if model_path is None
                else Path(model_path)
            )
            if not Path(model_path).is_file():
                raise FileNotFoundError(
                    f"DNSMOS model not found at {model_path}. Reinstall speechometer "
                    "with package data or provide model_path."
                )
            session_options = onnxruntime.SessionOptions()
            session_options.inter_op_num_threads = os.cpu_count()
            session_options.intra_op_num_threads = os.cpu_count()
            model = onnxruntime.InferenceSession(
                str(model_path), sess_options=session_options
            )
        self.model = model

    @_skip_empty_audio()
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor | None,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluate a batch and append one P.808 MOS score per waveform."""
        if wavs.ndim != 2:
            raise ValueError("DNSMOS expects waveforms shaped [batch, time]")
        wavs = _resample_audio(wavs, sample_rate, self.sample_rate)
        scores = [
            {"p808_mos": self._score(wav.cpu().numpy())}
            for wav in _unpadded_audio(wavs, length)
        ]
        self.append_scores(ids, scores)

    def _score(self, audio: np.ndarray) -> float:
        sample_rate = AUDIOCODECS_METRIC_SAMPLE_RATE
        required_samples = int(DNSMOS_INPUT_LENGTH * sample_rate)
        if audio.size == 0:
            return float("nan")
        if audio.size < required_samples:
            repeats = int(np.ceil(required_samples / audio.size))
            audio = np.tile(audio, repeats)

        num_hops = (
            int(np.floor(audio.size / sample_rate) - DNSMOS_INPUT_LENGTH) + 1
        )
        scores = []
        for index in range(max(num_hops, 0)):
            start = index * sample_rate
            segment = audio[start : start + required_samples]
            if segment.size < required_samples:
                continue
            features = np.asarray(
                self._audio_melspec(segment[:-160]), dtype=np.float32
            )[None]
            scores.append(
                float(self.model.run(None, {"input_1": features})[0][0][0])
            )
        return float(np.mean(scores)) if scores else float("nan")

    @staticmethod
    def _audio_melspec(audio: np.ndarray) -> np.ndarray:
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=AUDIOCODECS_METRIC_SAMPLE_RATE,
            n_fft=321,
            hop_length=160,
            n_mels=120,
        )
        return ((librosa.power_to_db(mel_spec, ref=np.max) + 40) / 40).T


class STOIStats(SingleMetricStats):
    """Short-time objective intelligibility (STOI)."""

    empty_scores = {"score": 0.0}

    def __init__(
        self,
        sample_rate: int = AUDIOCODECS_METRIC_SAMPLE_RATE,
        run_opts: dict | None = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate

    @_skip_empty_audio(paired=True, shared_reference_length=True)
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor | None,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluate STOI against reference waveforms."""
        if wavs_ref is None:
            raise ValueError("STOI requires wavs_ref")
        if length_ref is None:
            length_ref = length
        wavs = _resample_audio(wavs, sample_rate, self.sample_rate)
        wavs_ref = _resample_audio(wavs_ref, sample_rate_ref, self.sample_rate)
        scores = []
        for hyp, ref in zip(
            _unpadded_audio(wavs, length),
            _unpadded_audio(wavs_ref, length_ref),
        ):
            size = min(hyp.numel(), ref.numel())
            score = stoi.short_time_objective_intelligibility(
                hyp[:size].cpu(),
                ref[:size].cpu(),
                AUDIOCODECS_METRIC_SAMPLE_RATE,
            ).float()
            scores.append(score)
        self.append_scores(ids, torch.stack(scores))


class PESQStats(SingleMetricStats):
    """Wide-band perceptual evaluation of speech quality (PESQ)."""

    empty_scores = {"score": PESQ_MINIMUM_SCORE}

    def __init__(
        self,
        sample_rate: int = AUDIOCODECS_METRIC_SAMPLE_RATE,
        run_opts: dict | None = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate

    @_skip_empty_audio(paired=True, shared_reference_length=True)
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor | None,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluate PESQ against reference waveforms."""
        if wavs_ref is None:
            raise ValueError("PESQ requires wavs_ref")
        if length_ref is None:
            length_ref = length
        wavs = _resample_audio(wavs, sample_rate, self.sample_rate)
        wavs_ref = _resample_audio(wavs_ref, sample_rate_ref, self.sample_rate)
        scores = []
        for utterance_id, hyp, ref in zip(
            ids,
            _unpadded_audio(wavs, length),
            _unpadded_audio(wavs_ref, length_ref),
        ):
            size = min(hyp.numel(), ref.numel())
            try:
                score = pesq.perceptual_evaluation_speech_quality(
                    hyp[:size], ref[:size], AUDIOCODECS_METRIC_SAMPLE_RATE, "wb"
                ).cpu()
            except Exception as error:
                # cypesq raises this for silent / too-short synthesized audio.
                # Do not hide other PESQ errors, which may indicate bad inputs.
                if not _pesq_has_no_utterances(error):
                    raise
                logger.warning(
                    "PESQ found no utterances for %s; using its minimum score (%s).",
                    utterance_id,
                    PESQ_MINIMUM_SCORE,
                )
                score = torch.tensor(PESQ_MINIMUM_SCORE)
            scores.append(score)
        self.append_scores(ids, torch.stack(scores))


class MelDistanceStats(SingleMetricStats):
    """L2 distance between log-Mel spectrograms."""

    empty_scores = {"score": float("inf")}

    def __init__(
        self,
        sample_rate: int = AUDIOCODECS_METRIC_SAMPLE_RATE,
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 320,
        run_opts: dict | None = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=AUDIOCODECS_METRIC_SAMPLE_RATE,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=1.0,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    @_skip_empty_audio(paired=True, shared_reference_length=True)
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor | None,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluate Mel distance against reference waveforms."""
        if wavs_ref is None:
            raise ValueError("Mel distance requires wavs_ref")
        if length_ref is None:
            length_ref = length
        wavs = _resample_audio(wavs, sample_rate, self.sample_rate)
        wavs_ref = _resample_audio(wavs_ref, sample_rate_ref, self.sample_rate)
        self.mel_spec.to(wavs.device)
        self.amplitude_to_db.to(wavs.device)
        scores = []
        for hyp, ref in zip(
            _unpadded_audio(wavs, length),
            _unpadded_audio(wavs_ref, length_ref),
        ):
            size = min(hyp.numel(), ref.numel())
            hyp_mel = self.amplitude_to_db(self.mel_spec(hyp[:size]))
            ref_mel = self.amplitude_to_db(self.mel_spec(ref[:size]))
            scores.append((hyp_mel - ref_mel).norm(dim=0).mean().cpu())
        self.append_scores(ids, torch.stack(scores))


class STFTDistanceStats(SingleMetricStats):
    """L2 distance between log-magnitude STFT spectrograms."""

    empty_scores = {"score": float("inf")}

    def __init__(
        self,
        sample_rate: int = AUDIOCODECS_METRIC_SAMPLE_RATE,
        n_fft: int = 1024,
        hop_length: int = 320,
        run_opts: dict | None = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    @_skip_empty_audio(paired=True, shared_reference_length=True)
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor | None,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluate STFT distance against reference waveforms."""
        if wavs_ref is None:
            raise ValueError("STFT distance requires wavs_ref")
        if length_ref is None:
            length_ref = length
        wavs = _resample_audio(wavs, sample_rate, self.sample_rate)
        wavs_ref = _resample_audio(wavs_ref, sample_rate_ref, self.sample_rate)
        self.amplitude_to_db.to(wavs.device)
        window = torch.hann_window(self.n_fft, device=wavs.device)
        scores = []
        for hyp, ref in zip(
            _unpadded_audio(wavs, length),
            _unpadded_audio(wavs_ref, length_ref),
        ):
            size = min(hyp.numel(), ref.numel())
            hyp_stft = torch.stft(
                hyp[:size],
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=window,
                return_complex=True,
            ).abs()
            ref_stft = torch.stft(
                ref[:size],
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=window,
                return_complex=True,
            ).abs()
            hyp_db = self.amplitude_to_db(hyp_stft)
            ref_db = self.amplitude_to_db(ref_stft)
            scores.append((hyp_db - ref_db).norm(dim=0).mean().cpu())
        self.append_scores(ids, torch.stack(scores))


class ASRPerplexityStats(SingleMetricStats):
    """Perplexity of ASR transcripts under a causal language model.

    The corpus-level ``perplexity`` summary is token-weighted. Descriptive
    statistics over per-utterance perplexities are included alongside it.

    Arguments
    ---------
    model_hub : str
        Hugging Face causal language model identifier.
    sample_rate : int
        Default input sample rate.
    transcriber : Transcriber | Callable | None
        ASR transcriber; defaults to the project's Whisper wrapper.
    asr_model_hub : str
        Whisper model size or full Hugging Face identifier.
    model : torch.nn.Module | None
        Existing causal language model.
    tokenizer : object | None
        Existing tokenizer for the causal language model.
    """

    empty_scores = {"perplexity": float("inf")}

    def __init__(
        self,
        model_hub: str = ASR_PERPLEXITY_DEFAULT_MODEL_HUB,
        sample_rate: int = AUDIOCODECS_METRIC_SAMPLE_RATE,
        save_path: str | PathLike | None = None,
        model: torch.nn.Module | None = None,
        tokenizer: object | None = None,
        asr_model_hub: str = "small",
        asr_model: Transcriber | Callable | None = None,
        transcriber: Transcriber | Callable | None = None,
        run_opts: dict | None = None,
        **kwargs,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        cache_dir = None if save_path is None else str(save_path)
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(
            model_hub, cache_dir=cache_dir
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = model or AutoModelForCausalLM.from_pretrained(
            model_hub, cache_dir=cache_dir
        )

        transcriber = transcriber or asr_model
        if transcriber is None:
            source = (
                asr_model_hub
                if "/" in asr_model_hub
                else f"openai/whisper-{asr_model_hub}"
            )
            self.transcriber = WhisperTranscriber(
                source=source,
                save_path=save_path,
                sample_rate=AUDIOCODECS_METRIC_SAMPLE_RATE,
                run_opts=run_opts,
                **{
                    key: value
                    for key, value in kwargs.items()
                    if key
                    in {"min_decode_ratio", "max_decode_ratio", "unbatch"}
                },
            )
        elif isinstance(transcriber, Transcriber):
            self.transcriber = transcriber
        else:
            self.transcriber = transcriber(run_opts=run_opts)
        self.clear()

    def clear(self):
        """Clear accumulated scores, transcripts, and token counts."""
        super().clear()
        self.texts = []
        self.perplexities = []
        self.counts = []

    @_skip_empty_audio()
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor | None,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Transcribe audio and append per-utterance perplexities."""
        if length is None:
            length = torch.ones(len(wavs), device=wavs.device)
        if sample_rate is None:
            sample_rate = self.sample_rate
        texts = self.transcriber.transcribe(
            wavs=wavs,
            length=length,
            sample_rate=sample_rate,
            language=language,
        )
        device = wavs.device
        self.model.to(device)
        self.model.eval()
        tokenized = self.tokenizer(texts, return_tensors="pt", padding=True)
        input_ids = tokenized["input_ids"].to(device)
        attention_mask = tokenized["attention_mask"].to(device)
        logits = self.model(input_ids, attention_mask=attention_mask).logits
        labels = input_ids[..., 1:].contiguous()
        mask = attention_mask[..., 1:].contiguous()
        counts = mask.sum(dim=1)
        log_perplexities = (
            torch.nn.functional.cross_entropy(
                logits[..., :-1, :].movedim(-1, -2),
                labels,
                reduction="none",
            )
            * mask
        ).sum(dim=1) / counts.clamp_min(1)
        valid = (counts > 0) & log_perplexities.isfinite()
        if not valid.any():
            return

        valid_items = valid.cpu().tolist()
        valid_ids = [item for item, keep in zip(ids, valid_items) if keep]
        valid_texts = [item for item, keep in zip(texts, valid_items) if keep]
        log_perplexities = log_perplexities[valid]
        counts = counts[valid]
        perplexities = log_perplexities.exp().cpu().tolist()
        self.append_scores(
            valid_ids,
            [{"perplexity": value} for value in perplexities],
        )
        self.texts.extend(valid_texts)
        self.perplexities.extend(perplexities)
        self.counts.extend(counts.cpu().tolist())

    def _append_empty(self, ids: list, text: list | None) -> None:
        super()._append_empty(ids, text)
        self.texts.extend([""] * len(ids))
        self.perplexities.extend([float("inf")] * len(ids))
        # Give each failed utterance one token of weight in corpus perplexity.
        self.counts.extend([1] * len(ids))

    def _summarize(self) -> dict:
        if not self.scores:
            return {}
        summary = descriptive_statistics(self.scores)
        log_perplexities = torch.tensor(self.perplexities).log()
        counts = torch.tensor(self.counts)
        summary["perplexity"] = (
            ((log_perplexities * counts).sum() / counts.sum()).exp().item()
        )
        self.summary = summary
        return summary


class NISQAStats(SingleMetricStats):
    """A wrapper for the NISQA metric

    Arguments
    ---------
    hop_length : float
        The hop length
    seg_length : int
        The length of one segment, in frames
    max_segments : int
        The maximum number of segments
    seg_hop : int
        The segment hop
    sample_rate : int
        The sample rate
    run_opts : dict | None
        Run options (e.g., device) used when instantiating the metric.
    """

    empty_scores = dict.fromkeys(("mos", "noisiness", "discontinuity", "coloration", "loudness"), 1.0)

    def __init__(
        self,
        hop_length: float = 0.01,
        seg_length: int = 15,
        max_segments: int = 1300,
        seg_hop: int = 4,
        sample_rate: int = 16000,
        run_opts: dict | None = None,
    ):
        super().__init__()
        self.hop_length = hop_length
        self.seg_length = seg_length
        self.max_segments = max_segments
        self.seg_hop = seg_hop
        self.sample_rate = sample_rate
        self.clear()

    def clear(self):
        """Reset accumulated scores and language-specific mappings.

        This clears `ids`, `scores`, language-specific containers, and any
        cached summary.
        """
        super().clear()

    @_skip_empty_audio()
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluates a batch of samples

        Arguments
        ---------
        ids : list
            The utterance IDs
        wavs : torch.Tensor
            A batch of waveforms
        length : torch.Tensor
            Relative lengths
        text : list | None
            Text labels corresponding to the waveforms
        wavs_ref : torch.Tensor | None
            A batch of waveforms (ground truth)
        length_ref : torch.Tensor | None
            Relative lengths (ground truth)
        sample_rate : int | None
            The sample rate of the waveforms
        sample_rate_ref : int | None
            The sample rate of the reference waveforms
        language : str | None
            The language identifier, if applicable
        """
        if sample_rate is None:
            sample_rate = self.sample_rate
        max_wav_length = int(
            (self.max_segments + (self.seg_length - 1) // self.seg_hop)
            * self.hop_length
            * sample_rate
            * self.seg_hop
        )
        wavs = wavs[..., :max_wav_length]
        results = (
            nisqa.non_intrusive_speech_quality_assessment(wavs, sample_rate)
            .detach()
            .to("cpu")
            .numpy()
            .tolist()
        )
        scores = []
        for mos, noisiness, discontinuity, coloration, loudness in results:
            item_scores = {
                "mos": mos,
                "noisiness": noisiness,
                "discontinuity": discontinuity,
                "coloration": coloration,
                "loudness": loudness,
            }
            scores.append(item_scores)
        self.append_scores(ids, scores)


class SpkSimECAPATDNNStats(SingleMetricStats):
    """Speaker Similarity using ECAPA-TDNN

    Arguments
    ---------
    source : str
        The HuggingFace hub or path from which to fetch the model
    save_path : str | PathLike
        The path where the model will be saved
    sample_rate : int
        The default sample rate of the audio files
    model_sample_rate : int
        The sample rate of the model
    run_opts : dict | None
        The run options (the device, etc)
    """

    empty_scores = {"score": -1.0}

    def __init__(
        self,
        source: str,
        save_path: str | PathLike = None,
        sample_rate: int = 16000,
        model_sample_rate: int = 16000,
        run_opts: dict | None = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        if run_opts is None:
            run_opts = {}
        self.model = SpeakerRecognition.from_hparams(
            source, savedir=save_path, run_opts=run_opts
        )
        self.clear()
        self.model_sample_rate = model_sample_rate

    @_skip_empty_audio(paired=True)
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluates a batch of samples

        Arguments
        ---------
        ids : list
            The utterance IDs
        wavs : torch.Tensor
            A batch of waveforms
        length : torch.Tensor
            Relative lengths
        text : list | None
            Text labels corresponding to the waveforms
        wavs_ref : torch.Tensor | None
            A batch of waveforms (ground truth)
        length_ref : torch.Tensor | None
            Relative lengths (ground truth)
        sample_rate : int | None
            The sample rate of the waveforms
        sample_rate_ref : int | None
            The sample rate of the reference waveforms
        language : str | None
            The language identifier, if applicable
        """
        assert wavs.ndim == 2
        assert wavs_ref is not None
        assert wavs_ref.ndim == 2
        assert len(wavs) == len(wavs_ref)

        if sample_rate is None:
            sample_rate = self.sample_rate
        if sample_rate != self.model_sample_rate:
            wavs = torchaudio.functional.resample(
                wavs, sample_rate, self.model_sample_rate
            )

        if sample_rate_ref is None:
            sample_rate_ref = self.sample_rate
        if sample_rate_ref != self.model_sample_rate:
            wavs_ref = torchaudio.functional.resample(
                wavs_ref, sample_rate_ref, self.model_sample_rate
            )

        assert self.model is not None
        self.model.device = wavs.device
        self.model.to(wavs.device)
        self.model.eval()

        # Encode separately because the hypothesis and reference batches may
        # have different padded time dimensions and relative lengths.
        hyp_embs = self.model.encode_batch(wavs, length, normalize=False)
        ref_embs = self.model.encode_batch(
            wavs_ref, length_ref, normalize=False
        )
        scores = self.model.similarity(hyp_embs, ref_embs)[:, 0]
        self.append_scores(ids, scores)


class SpkSimWavLMStats(SingleMetricStats):
    """Speaker Similarity using WavLM

    Arguments
    ---------
    source : str
        The HuggingFace hub or path from which to fetch the model
    save_path : str | PathLike
        The path where the model will be saved
    sample_rate : int
        The default sample rate of the audio files
    model_sample_rate : int
        The sample rate of the model
    run_opts : dict | None
        The run options (the device, etc)
    """

    empty_scores = {"score": -1.0}

    def __init__(
        self,
        source: str = SPKSIM_WAVLM_DEFAULT_MODEL_HUB,
        save_path: str | PathLike = None,
        sample_rate: int = 16000,
        model_sample_rate: int = 16000,
        run_opts: dict | None = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.model = AutoModelForAudioXVector.from_pretrained(
            source, cache_dir=save_path
        )
        if run_opts is None:
            run_opts = {}
        device = run_opts.get("device")
        if device is not None:
            self.model = self.model.to(device)
        self.model_sample_rate = model_sample_rate
        self.clear()

    @_skip_empty_audio(paired=True)
    @torch.no_grad()
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluates a batch of samples

        Arguments
        ---------
        ids : list
            The utterance IDs
        wavs : torch.Tensor
            A batch of waveforms
        length : torch.Tensor
            Relative lengths
        text : list | None
            Text labels corresponding to the waveforms
        wavs_ref : torch.Tensor | None
            A batch of waveforms (ground truth)
        length_ref : torch.Tensor | None
            Relative lengths (ground truth)
        sample_rate : int | None
            The sample rate of the waveforms
        sample_rate_ref : int | None
            The sample rate of the reference waveforms
        language : str | None
            The language identifier, if applicable
        """
        assert wavs_ref is not None
        assert wavs.ndim == 2
        assert wavs_ref.ndim == 2
        assert len(wavs) == len(wavs_ref)

        if sample_rate is None:
            sample_rate = self.sample_rate
        if sample_rate != self.model_sample_rate:
            wavs = torchaudio.functional.resample(
                wavs, sample_rate, self.model_sample_rate
            )

        if sample_rate_ref is None:
            sample_rate_ref = self.sample_rate
        if sample_rate_ref != self.model_sample_rate:
            wavs_ref = torchaudio.functional.resample(
                wavs_ref, sample_rate_ref, self.model_sample_rate
            )

        self.model.to(wavs.device)
        self.model.eval()

        # Build masks and encode separately because the hypothesis and
        # reference batches may have different padded time dimensions.
        attention_mask = None
        if length is not None:
            attention_mask = length_to_mask(
                (length * wavs.shape[-1]).int(),
                max_len=wavs.shape[-1],
            ).long()  # 0 for masked tokens
        attention_mask_ref = None
        if length_ref is not None:
            attention_mask_ref = length_to_mask(
                (length_ref * wavs_ref.shape[-1]).int(),
                max_len=wavs_ref.shape[-1],
            ).long()  # 0 for masked tokens

        hyp_embs = self.model(
            input_values=wavs,
            attention_mask=attention_mask,
            output_attentions=False,
        ).embeddings
        ref_embs = self.model(
            input_values=wavs_ref,
            attention_mask=attention_mask_ref,
            output_attentions=False,
        ).embeddings
        scores = torch.nn.functional.cosine_similarity(
            hyp_embs, ref_embs, dim=-1
        )

        self.append_scores(ids, scores)


class SpeechBLEUStats(SpeechMetricStats):
    """Statistics for the BLEU metric

    Arguments
    ---------
    transcriber: Transcriber | Callable | None
        An ASR wrapper
    save_path: str | PathLike | None
        The path to save the transcriber model
        (if the default model is used)
    run_opts : dict | None
        Run options for the transcriber
    """

    def __init__(
        self,
        transcriber: Transcriber | Callable | None = None,
        save_path: str | PathLike | None = None,
        run_opts: dict | None = None,
    ):
        self.bleu = BLEUStats()
        self.ids = []
        if transcriber is None:
            self.transcriber = WhisperTranscriber(
                save_path=save_path, run_opts=run_opts
            )
        elif isinstance(transcriber, Transcriber):
            self.transcriber = transcriber
        else:
            self.transcriber = transcriber(run_opts=run_opts)
        self.clear()

    @_skip_empty_audio(paired=True)
    def append(
        self,
        ids: list,
        wavs: torch.Tensor,
        length: torch.Tensor,
        text: list | None = None,
        wavs_ref: torch.Tensor | None = None,
        length_ref: torch.Tensor | None = None,
        sample_rate: int | None = None,
        sample_rate_ref: int | None = None,
        language: str | None = None,
    ):
        """Evaluates a batch of samples

        Arguments
        ---------
        ids : list
            The utterance IDs
        wavs : torch.Tensor
            A batch of waveforms
        length : torch.Tensor
            Relative lengths
        text : list | None
            Text labels corresponding to the waveforms
        wavs_ref : torch.Tensor | None
            A batch of waveforms (ground truth)
        length_ref : torch.Tensor | None
            Relative lengths (ground truth)
        sample_rate : int | None
            The sample rate of the waveforms
        sample_rate_ref : int | None
            The sample rate of the reference waveforms
        language : str | None
            The language identifier, if applicable
        """
        self.ids.extend(ids)
        text = self.transcriber.transcribe(
            wavs=wavs, length=length, sample_rate=sample_rate, language=language
        )
        text_ref = self.transcriber.transcribe(
            wavs=wavs_ref,
            length=length_ref,
            sample_rate=sample_rate,
            language=language,
        )
        self.bleu.append(ids=ids, predict=text, targets=[text_ref])
        self.summary = {}

    def _append_empty(self, ids: list, text: list | None) -> None:
        self.ids.extend(ids)
        labels = text if text is not None else [""] * len(ids)
        targets = [label.strip() or "<missing>" for label in labels]
        self.bleu.append(ids=ids, predict=[""] * len(ids), targets=[targets])
        self.summary = {}

    def summarize(self, field: str | None = None) -> Any:
        """Computes the summary if not already computed and returns
        either the entire summary or one of the available fields

        Arguments
        ---------
        field : str | None
            The name of the field to be retreived

        Returns
        -------
        result : Any
            a dictionary with computed statistics if no field is provided
            or a specific value from that dictionary if one is provided
        """
        if not self.summary:
            self.summary = self.bleu.summarize()
        return self.summary


def normalize(text: str) -> str:
    """Performs text normalization (uppercase, remove whitespace,
    remove punctuation)

    Arguments
    ---------
    text : str
        Unnormalized text

    Returns
    -------
    text : str
        Normalized text
    """
    text = text.upper()
    text = text.strip()
    text = RE_PUNCTUATION.sub("", text)
    return text
