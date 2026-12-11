"""The fused CUDA solver graph is gated by a cached out-of-process probe."""

import json

import pytest

from rgi_toolkit.optim import _cuda_probe as probe


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("RGI_TOOLKIT_CACHE", str(tmp_path))
    monkeypatch.delenv(probe.SKIP, raising=False)
    monkeypatch.setattr(probe, "_key", lambda: "key")
    monkeypatch.setattr(probe, "_VERDICTS", {})
    return tmp_path


def fake_run(calls, returncode, stdout):
    class Result:
        pass

    def run(*args, **kwargs):
        calls.append(kwargs["env"][probe.SKIP])
        result = Result()
        result.returncode, result.stdout = returncode, stdout
        return result

    return run


@pytest.mark.parametrize(
    ("returncode", "stdout", "expected"),
    [(-11, "", False), (0, "RGI_CUDA_GRAPH_PROBE_OK\n", True), (0, "", False)],
)
def test_probe_verdict_is_cached_on_disk(
    isolated, monkeypatch, returncode, stdout, expected
):
    calls = []
    monkeypatch.setattr(probe.subprocess, "run", fake_run(calls, returncode, stdout))
    assert probe.supported() is expected
    probe._VERDICTS.clear()
    assert probe.supported() is expected
    assert calls == ["1"]
    cache = json.loads((isolated / "cuda_graph_probe.json").read_text())
    assert cache == {"key": expected}


def test_probe_is_skipped_inside_the_probe(isolated, monkeypatch):
    monkeypatch.setenv(probe.SKIP, "1")
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **k: pytest.fail("probed"))
    assert probe.supported() is True
