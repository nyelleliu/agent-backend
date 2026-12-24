import hashlib
import io
import tarfile

import pytest

from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

from evals.run_rag_eval import (
    OfflineEmbeddingDownloadBlocked,
    OFFLINE_MODEL_FILES,
    _block_embedding_download,
    _validate_offline_model_cache,
)


def _write_cached_model(root, *, omit=None):
    omit = omit or set()
    onnx_dir = root / "onnx"
    onnx_dir.mkdir(parents=True)
    contents = {}
    for index, name in enumerate(OFFLINE_MODEL_FILES):
        if name in omit:
            continue
        payload = f"offline test fixture {index}:{name}".encode()
        (onnx_dir / name).write_bytes(payload)
        contents[name] = payload

    archive_path = root / "onnx.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, payload in contents.items():
            info = tarfile.TarInfo(f"onnx/{name}")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return archive_path, contents


def _set_fake_cache(monkeypatch, root, archive_path):
    monkeypatch.setattr(ONNXMiniLM_L6_V2, "DOWNLOAD_PATH", root)
    monkeypatch.setattr(
        ONNXMiniLM_L6_V2,
        "_MODEL_SHA256",
        hashlib.sha256(archive_path.read_bytes()).hexdigest(),
    )


def test_offline_cache_and_actual_source_path_do_not_download_when_complete(tmp_path, monkeypatch):
    cache = tmp_path / "complete-cache"
    archive, _contents = _write_cached_model(cache)
    _set_fake_cache(monkeypatch, cache, archive)
    _block_embedding_download(ONNXMiniLM_L6_V2)

    assert _validate_offline_model_cache(ONNXMiniLM_L6_V2) == cache
    # Exercise Chroma's actual cache decision method without constructing or
    # loading an ONNX model. All six files exist, so the guarded entry is unused.
    object.__new__(ONNXMiniLM_L6_V2)._download_model_if_not_exists()


def test_missing_cache_fails_preflight_and_download_guard_before_network(tmp_path, monkeypatch):
    cache = tmp_path / "incomplete-cache"
    archive, _contents = _write_cached_model(cache, omit={"model.onnx"})
    _set_fake_cache(monkeypatch, cache, archive)
    _block_embedding_download(ONNXMiniLM_L6_V2)

    with pytest.raises(RuntimeError, match="cached embedding files are missing.*model.onnx"):
        _validate_offline_model_cache(ONNXMiniLM_L6_V2)

    # Exercise the source download branch: the preflight has already failed,
    # and a later cache race/removal must be stopped at the guarded method.
    archive.unlink()

    def forbidden_network(*args, **kwargs):
        pytest.fail("httpx.stream must not be reached by the offline download guard")

    monkeypatch.setattr("chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2.httpx.stream", forbidden_network)
    with pytest.raises(OfflineEmbeddingDownloadBlocked, match="blocked an attempt to download"):
        object.__new__(ONNXMiniLM_L6_V2)._download_model_if_not_exists()


def test_offline_cache_rejects_archive_hash_mismatch(tmp_path, monkeypatch):
    cache = tmp_path / "bad-archive-cache"
    archive, _contents = _write_cached_model(cache)
    _set_fake_cache(monkeypatch, cache, archive)
    archive.write_bytes(archive.read_bytes() + b"tampered")

    with pytest.raises(RuntimeError, match="archive SHA256 does not match"):
        _validate_offline_model_cache(ONNXMiniLM_L6_V2)
