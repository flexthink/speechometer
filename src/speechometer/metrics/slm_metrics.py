"""Spoken language model metrics backed by ZeroSpeech 2021.

The ZeroSpeech dependency is optional and imported only when an evaluation is
requested. Install it from a checkout with ``pip install --no-build-isolation
'.[zerospeech2021]'`` after installing ``numpy`` and ``cython``.
"""

import importlib
import csv
from os import PathLike
from pathlib import Path
import tempfile
from typing import Any, Sequence, TextIO

import numpy as np
import torch

from speechometer.metrics.speech_metrics import SpeechMetricStats


class _PersistentZeroSpeechScores:
    """Durably store whitespace-delimited ZeroSpeech score submissions."""

    score_file: Path | None = None

    def set_score_file(self, path: str | PathLike) -> None:
        """Load an existing submission, or create one for batch-by-batch appends."""
        self.score_file = Path(path)
        self.score_file.parent.mkdir(parents=True, exist_ok=True)
        self.clear()
        if not self.score_file.exists():
            self.score_file.touch()
            return
        with self.score_file.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream, delimiter=" "))
        for row in rows:
            if not row:
                continue
            if len(row) != 2 or not row[0]:
                raise ValueError(f"Invalid score row in {self.score_file}: {row}")
            self.ids.append(row[0])
            self.scores.append(float(row[1]))
        if len(set(self.ids)) != len(self.ids):
            raise ValueError(f"Duplicate IDs in {self.score_file}")

    def _append_scores(self, ids: list[str], scores: list[float]) -> None:
        if self.score_file is None:
            return
        with self.score_file.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter=" ", lineterminator="\n")
            writer.writerows(zip(ids, scores))
            stream.flush()

    def _write_scores(self, path: Path) -> None:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter=" ", lineterminator="\n")
            writer.writerows(zip(self.ids, self.scores))


class SWUGGYStats(_PersistentZeroSpeechScores, SpeechMetricStats):
    """Official ZeroSpeech 2021 sWUGGY lexical evaluation.

    ``append(ids, scores)`` accumulates one language-model score per challenge
    filename (without ``.wav``). At summary time the optional
    ``zerospeech2021`` evaluator joins those scores with ``gold_file`` and
    computes word/non-word accuracy, including the official in-vocabulary
    breakdown.
    """

    def __init__(self, gold_file: str | PathLike):
        self.gold_file = Path(gold_file)
        self.clear()

    def clear(self) -> None:
        self.ids = []
        self.scores = []
        self.summary = {}
        self._by_pair = self._by_frequency = self._by_length = None

    def append(
        self,
        ids: list,
        scores: torch.Tensor | Sequence[float],
        **kwargs: Any,
    ) -> None:
        """Accumulate a score for each challenge filename."""
        del kwargs
        values = (
            scores.detach().cpu().reshape(-1).tolist()
            if torch.is_tensor(scores)
            else list(scores)
        )
        if len(ids) != len(values):
            raise ValueError("ids and scores must have the same length")
        if len(set(ids)) != len(ids):
            raise ValueError("ids must not contain duplicates within a batch")
        checked_ids, checked_scores = [], []
        for uttid, score in zip(ids, values):
            if not isinstance(uttid, str) or not uttid or any(
                char.isspace() for char in uttid
            ):
                raise ValueError(
                    "each sWUGGY ID must be a non-empty filename without whitespace"
                )
            score = float(score)
            if not np.isfinite(score):
                raise ValueError("sWUGGY scores must be finite")
            checked_ids.append(uttid)
            checked_scores.append(score)
        if len(set(checked_ids)) != len(checked_ids) or set(self.ids).intersection(checked_ids):
            raise ValueError("an sWUGGY ID was appended more than once")
        self._append_scores(checked_ids, checked_scores)
        self.ids.extend(checked_ids)
        self.scores.extend(checked_scores)
        self.summary = {}
        self._by_pair = self._by_frequency = self._by_length = None

    def summarize(self, field: str | None = None) -> Any:
        """Return ``swuggy`` and ``swuggy_invocab`` official accuracies."""
        self._evaluate()
        return self.summary.get(field) if field is not None else self.summary

    def _evaluate(self) -> None:
        if self.summary:
            return
        if not self.ids:
            raise ValueError("no sWUGGY scores have been appended")
        try:
            lexical = importlib.import_module("zerospeech2021.lexical")
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("zerospeech2021"):
                raise ModuleNotFoundError(
                    "SWUGGYStats requires the zerospeech2021 extra."
                ) from error
            raise
        with tempfile.TemporaryDirectory(prefix="speechometer-swuggy-") as directory:
            submission_file = self.score_file or Path(directory) / "scores.csv"
            if self.score_file is None:
                self._write_scores(submission_file)
            by_pair, by_frequency, by_length = lexical.evaluate(
                self.gold_file, submission_file
            )
        self._by_pair = by_pair
        self._by_frequency = by_frequency
        self._by_length = by_length
        invocab = by_frequency[by_frequency["frequency"] != "oov"]
        self.summary = {
            "swuggy": float(by_pair["score"].mean()),
            "swuggy_invocab": float(
                np.average(invocab["score"], weights=invocab["n"])
            ),
        }

    def write_report(self, filestream: TextIO, **kwargs: dict) -> None:
        """Write the official sWUGGY score for each word/non-word pair."""
        del kwargs
        self._evaluate()
        self._by_pair.to_csv(filestream, index=False)

    def write_reports(self, path: str | PathLike) -> None:
        """Write official pair, frequency-band, and length reports."""
        self._evaluate()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._by_pair.to_csv(path / "swuggy_by_pair.csv", index=False)
        self._by_frequency.to_csv(
            path / "swuggy_by_frequency.csv", index=False
        )
        self._by_length.to_csv(path / "swuggy_by_length.csv", index=False)


class SBLIMPStats(_PersistentZeroSpeechScores, SpeechMetricStats):
    """Official ZeroSpeech 2021 sBLIMP syntactic evaluation.

    ``append(ids, scores)`` accumulates one language-model score per challenge
    filename (without ``.wav``). At summary time the optional
    ``zerospeech2021`` evaluator joins those scores with ``gold_file`` and
    computes the accuracy of preferring grammatical over ungrammatical speech.
    """

    def __init__(self, gold_file: str | PathLike):
        self.gold_file = Path(gold_file)
        self.clear()

    def clear(self) -> None:
        self.ids = []
        self.scores = []
        self.summary = {}
        self._by_pair = self._by_type = None

    def append(
        self,
        ids: list,
        scores: torch.Tensor | Sequence[float],
        **kwargs: Any,
    ) -> None:
        """Accumulate a score for each challenge filename."""
        del kwargs
        values = (
            scores.detach().cpu().reshape(-1).tolist()
            if torch.is_tensor(scores)
            else list(scores)
        )
        if len(ids) != len(values):
            raise ValueError("ids and scores must have the same length")
        if len(set(ids)) != len(ids):
            raise ValueError("ids must not contain duplicates within a batch")
        checked_ids, checked_scores = [], []
        for uttid, score in zip(ids, values):
            if not isinstance(uttid, str) or not uttid or any(
                char.isspace() for char in uttid
            ):
                raise ValueError(
                    "each sBLIMP ID must be a non-empty filename without whitespace"
                )
            score = float(score)
            if not np.isfinite(score):
                raise ValueError("sBLIMP scores must be finite")
            checked_ids.append(uttid)
            checked_scores.append(score)
        if len(set(checked_ids)) != len(checked_ids) or set(self.ids).intersection(checked_ids):
            raise ValueError("an sBLIMP ID was appended more than once")
        self._append_scores(checked_ids, checked_scores)
        self.ids.extend(checked_ids)
        self.scores.extend(checked_scores)
        self.summary = {}
        self._by_pair = self._by_type = None

    def summarize(self, field: str | None = None) -> Any:
        """Return the official sBLIMP accuracy."""
        self._evaluate()
        return self.summary.get(field) if field is not None else self.summary

    def _evaluate(self) -> None:
        if self.summary:
            return
        if not self.ids:
            raise ValueError("no sBLIMP scores have been appended")
        try:
            syntactic = importlib.import_module("zerospeech2021.syntactic")
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("zerospeech2021"):
                raise ModuleNotFoundError(
                    "SBLIMPStats requires the zerospeech2021 extra."
                ) from error
            raise
        with tempfile.TemporaryDirectory(prefix="speechometer-sblimp-") as directory:
            submission_file = self.score_file or Path(directory) / "scores.csv"
            if self.score_file is None:
                self._write_scores(submission_file)
            by_pair, by_type = syntactic.evaluate(
                self.gold_file, submission_file
            )
        self._by_pair = by_pair
        self._by_type = by_type
        self.summary = {"sblimp": float(by_pair["score"].mean())}

    def write_report(self, filestream: TextIO, **kwargs: dict) -> None:
        """Write the official sBLIMP score for each sentence pair."""
        del kwargs
        self._evaluate()
        self._by_pair.to_csv(filestream, index=False)

    def write_reports(self, path: str | PathLike) -> None:
        """Write official pair and syntactic-error-type reports."""
        self._evaluate()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._by_pair.to_csv(path / "sblimp_by_pair.csv", index=False)
        self._by_type.to_csv(path / "sblimp_by_type.csv", index=False)


class TSCStats(SpeechMetricStats):
    """Topic Story Cloze (tSC) continuation-selection accuracy.

    tSC presents a spoken four-sentence story prefix with a correct ending and
    an ending sampled from a different topic. The score is the fraction of
    examples for which the model ranks the correct continuation higher. Unlike
    sWUGGY and sBLIMP, this benchmark has no evaluator package: callers supply
    the already-computed scores for the positive and negative full stories.

    Arguments
    ---------
    higher_is_better : bool
        Whether a larger value is preferred. Use ``False`` for per-token
        negative log-likelihood or perplexity.
    tie_score : float
        Credit assigned when both alternatives receive the same score. The
        default of 0.5 treats an unresolved pair as chance performance.
    """

    def __init__(
        self, higher_is_better: bool = True, tie_score: float = 0.5
    ) -> None:
        if not 0 <= tie_score <= 1:
            raise ValueError("tie_score must be between zero and one")
        self.higher_is_better = higher_is_better
        self.tie_score = tie_score
        self.clear()

    def clear(self) -> None:
        """Discard accumulated continuation-pair results."""
        self.ids = []
        self.scores = []
        self.summary = {}

    def set_score_file(self, path: str | PathLike) -> None:
        """Load or create the durable, resumable tSC score CSV."""
        self.score_file = Path(path)
        self.score_file.parent.mkdir(parents=True, exist_ok=True)
        self.clear()
        fields = ["id", "positive_score", "negative_score", "correct"]
        if not self.score_file.exists():
            with self.score_file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                stream.flush()
            return
        with self.score_file.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fields:
                raise ValueError(f"Invalid tSC score header in {self.score_file}")
            for row in reader:
                uttid = row["id"]
                self.ids.append(uttid)
                self.scores.append(
                    {
                        "positive_score": float(row["positive_score"]),
                        "negative_score": float(row["negative_score"]),
                        "correct": float(row["correct"]),
                    }
                )
        if len(set(self.ids)) != len(self.ids):
            raise ValueError(f"Duplicate IDs in {self.score_file}")

    def _append_scores(self, ids: list[str], scores: list[dict]) -> None:
        if not hasattr(self, "score_file"):
            return
        with self.score_file.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["id", "positive_score", "negative_score", "correct"],
            )
            writer.writerows(
                {"id": uttid, **score} for uttid, score in zip(ids, scores)
            )
            stream.flush()

    def append(
        self,
        ids: list,
        positive_scores: torch.Tensor | Sequence[float],
        negative_scores: torch.Tensor | Sequence[float],
        **kwargs: Any,
    ) -> None:
        """Accumulate scores for correct and topic-mismatched endings.

        The supplied score must be computed for the complete story (prefix
        plus continuation), using the same normalization for both choices.
        """
        del kwargs
        positive = self._as_scores(positive_scores, "positive_scores")
        negative = self._as_scores(negative_scores, "negative_scores")
        if len(ids) != len(positive) or len(ids) != len(negative):
            raise ValueError(
                "ids, positive_scores, and negative_scores must have the "
                "same length"
            )
        if len(set(ids)) != len(ids):
            raise ValueError("ids must not contain duplicates within a batch")
        if len(set(self.ids).intersection(ids)):
            raise ValueError("a tSC ID was appended more than once")
        checked_ids, checked_scores = [], []
        for uttid, positive_score, negative_score in zip(
            ids, positive, negative
        ):
            if not isinstance(uttid, str) or not uttid:
                raise ValueError("each tSC ID must be a non-empty string")
            if self.higher_is_better:
                correct = (
                    1.0
                    if positive_score > negative_score
                    else 0.0
                    if positive_score < negative_score
                    else self.tie_score
                )
            else:
                correct = (
                    1.0
                    if positive_score < negative_score
                    else 0.0
                    if positive_score > negative_score
                    else self.tie_score
                )
            checked_ids.append(uttid)
            checked_scores.append(
                {
                    "positive_score": positive_score,
                    "negative_score": negative_score,
                    "correct": correct,
                }
            )
        if len(set(self.ids).intersection(checked_ids)):
            raise ValueError("a tSC ID was appended more than once")
        self._append_scores(checked_ids, checked_scores)
        self.ids.extend(checked_ids)
        self.scores.extend(checked_scores)
        self.summary = {}

    @staticmethod
    def _as_scores(
        scores: torch.Tensor | Sequence[float], name: str
    ) -> list[float]:
        values = (
            scores.detach().cpu().reshape(-1).tolist()
            if torch.is_tensor(scores)
            else list(scores)
        )
        values = [float(value) for value in values]
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")
        return values

    def summarize(self, field: str | None = None) -> Any:
        """Return the aggregate tSC accuracy."""
        if not self.summary:
            if not self.scores:
                self.summary = {}
            else:
                self.summary = {
                    "tsc": float(np.mean([score["correct"] for score in self.scores]))
                }
        return self.summary.get(field) if field is not None else self.summary

    def write_report(self, filestream: TextIO, **kwargs: dict) -> None:
        """Write per-story continuation scores and correctness."""
        del kwargs
        if not self.scores:
            return
        fields = ["id", "positive_score", "negative_score", "correct"]
        import csv

        writer = csv.DictWriter(filestream, fieldnames=fields)
        writer.writeheader()
        for uttid, score in zip(self.ids, self.scores):
            writer.writerow({"id": uttid, **score})

    def write_reports(self, path: str | PathLike) -> None:
        """Write the tSC per-story report to ``tsc.csv``."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with (path / "tsc.csv").open("w", encoding="utf-8") as stream:
            self.write_report(stream)
