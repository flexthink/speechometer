from types import SimpleNamespace

import pytest

from speechometer.metrics import speech_metrics as metrics


@pytest.mark.parametrize("available_cache", ["/models", None, "download"])
@pytest.mark.parametrize(
    "missing_error",
    [
        OSError("Not cached"),
        TypeError("expected str, bytes or os.PathLike object, not NoneType"),
    ],
)
def test_whisper_tokenizer_reuses_config_and_checks_caches(
    monkeypatch, available_cache, missing_error
):
    config = object()
    model = SimpleNamespace(
        _tokenizer_cache_dir="/models", model=SimpleNamespace(config=config)
    )
    calls = []
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1])

    def load(source, **kwargs):
        calls.append((source, kwargs))
        assert kwargs["config"] is config
        assert kwargs["bos_token"] == "<|startoftranscript|>"
        if (
            kwargs.get("local_files_only")
            and kwargs["cache_dir"] != available_cache
        ):
            raise missing_error
        return tokenizer

    monkeypatch.setattr(metrics.AutoTokenizer, "from_pretrained", load)
    metrics.CachedWhisper.load_tokenizer(
        model, "openai/whisper-small", bos_token="<|startoftranscript|>"
    )
    assert model.tokenizer is tokenizer
    expected = {
        "/models": ["/models"],
        None: ["/models", None],
        "download": ["/models", None, "/models"],
    }[available_cache]
    assert [kw["cache_dir"] for _, kw in calls] == expected
    assert all(kw.get("local_files_only") for _, kw in calls[:2])
    if available_cache == "download":
        assert "local_files_only" not in calls[-1][1]


def test_whisper_propagates_unrelated_type_error(monkeypatch):
    model = SimpleNamespace(
        _tokenizer_cache_dir="/models", model=SimpleNamespace(config=object())
    )
    calls = []

    def load(source, *, cache_dir, local_files_only=False, **kwargs):
        calls.append((cache_dir, local_files_only))
        raise TypeError("Invalid tokenizer option")

    monkeypatch.setattr(metrics.AutoTokenizer, "from_pretrained", load)
    with pytest.raises(TypeError, match="Invalid tokenizer option"):
        metrics.CachedWhisper.load_tokenizer(model, "openai/whisper-small")
    assert calls == [("/models", True)]


def test_whisper_tokenizer_propagates_download_failure(monkeypatch):
    model = SimpleNamespace(
        _tokenizer_cache_dir="/models",
        model=SimpleNamespace(config=object()),
    )
    calls = []

    def load(source, **kwargs):
        calls.append(kwargs)
        raise OSError("Offline and not cached")

    monkeypatch.setattr(metrics.AutoTokenizer, "from_pretrained", load)
    with pytest.raises(OSError, match="Offline and not cached"):
        metrics.CachedWhisper.load_tokenizer(model, "openai/whisper-small")
    assert len(calls) == 3
    assert "local_files_only" not in calls[-1]


def test_transcriber_uses_cached_whisper_and_preserves_injected_model(
    monkeypatch,
):
    import torch

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.tokenizer = SimpleNamespace(
                set_prefix_tokens=lambda *args: None
            )

    model = Model()
    calls = []

    def load(*args, **kwargs):
        calls.append((args, kwargs))
        return model

    monkeypatch.setattr(metrics, "CachedWhisper", load)
    monkeypatch.setattr(
        metrics, "S2SWhisperGreedySearcher", lambda *a, **kw: None
    )
    transcriber = metrics.WhisperTranscriber(
        source="openai/whisper-small", save_path="/models", sample_rate=16000
    )
    assert transcriber.model is model
    assert calls == [
        (
            ("openai/whisper-small", "/models", 16000),
            {"freeze": True, "freeze_encoder": True},
        )
    ]
    calls.clear()
    assert metrics.WhisperTranscriber(model=model).model is model
    assert calls == []


@pytest.mark.parametrize("has_complete_cache", [True, False])
def test_whisper_rejects_incomplete_cached_tokenizer(monkeypatch, has_complete_cache):
    model = SimpleNamespace(
        _tokenizer_cache_dir="/models", model=SimpleNamespace(config=object())
    )
    incomplete = SimpleNamespace(encode=lambda *args, **kwargs: [])
    complete = SimpleNamespace(encode=lambda *args, **kwargs: [1])
    calls = []

    def load(source, *, cache_dir, local_files_only=False, **kwargs):
        calls.append((cache_dir, local_files_only))
        return complete if cache_dir is None and has_complete_cache else incomplete

    monkeypatch.setattr(metrics.AutoTokenizer, "from_pretrained", load)
    if has_complete_cache:
        metrics.CachedWhisper.load_tokenizer(model, "openai/whisper-small")
        assert model.tokenizer is complete
        assert calls == [("/models", True), (None, True)]
    else:
        with pytest.raises(OSError, match="incomplete vocabulary"):
            metrics.CachedWhisper.load_tokenizer(model, "openai/whisper-small")
        assert calls == [("/models", True), (None, True), ("/models", False)]
