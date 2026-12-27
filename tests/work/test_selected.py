import base64
import hashlib
import io
import json
import sys
from unittest.mock import Mock

import pytest

from pirateface import cli
from pirateface.client import api
from pirateface.seed import hub, package, user
from pirateface.work import checkpoint, hf_file, site

REPO = "org/model"
REVISION = "a" * 40
WEIGHTS = b"model weights" * 7000
DIGEST = hashlib.sha256(WEIGHTS).hexdigest()


@pytest.fixture
def model(monkeypatch, tmp_path):
    monkeypatch.setattr(checkpoint, "STATE_FILE", tmp_path / "work-lease.json")
    monkeypatch.setattr(user, "YES", False)
    monkeypatch.setenv("PF_NO_BLOCK_PROOFS", "0")
    monkeypatch.setattr(site, "request", Mock(side_effect=AssertionError("unexpected lease request")))
    monkeypatch.setattr(api, "request", Mock(side_effect=lambda *args, **kwargs: rescue_response()))
    metadata = {"id": REPO, "sha": REVISION, "private": False, "gated": False, "cardData": {"license": "mit"}}
    files = [{"path": "model.safetensors", "size": len(WEIGHTS), "sha256": DIGEST}]
    revisions = Mock(return_value=iter([(metadata, files)]))
    monkeypatch.setattr(hub, "revisions", revisions)

    def stream(url, headers, path, offset, size, connections):
        yield WEIGHTS[offset:]

    download = Mock(side_effect=stream)
    monkeypatch.setattr(hf_file, "Download", download)
    return metadata, revisions, download


def run_cli(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["pf", "work", "--repo", REPO, "--revision", REVISION, *flags])
    cli.main()


def rescue_response(request=None, variants=None):
    return io.BytesIO(json.dumps({"request": request, "variantRequests": variants or {}}).encode())


def test_selected_model_uploads_hybrid_torrent_in_memory(monkeypatch, tmp_path, model, capsys):
    _, revisions, download = model
    monkeypatch.setattr(user, "load_key", lambda: "test-key")
    monkeypatch.setattr(api, "min_client_version", lambda: None)
    monkeypatch.setattr(api, "trackers", lambda key: api.TRACKERS)
    monkeypatch.setattr(
        hub,
        "licenses_or_fail",
        lambda: {"licenses": [{"id": "mit", "hfNames": ["mit"], "requiredFile": None}], "repoLicenses": []},
    )
    submit = Mock(side_effect=[(200, {"blocks": []}), (200, {"status": "approved"})])
    monkeypatch.setattr(api, "submit", submit)

    run_cli(monkeypatch, "-y")

    revisions.assert_called_once_with(REPO, REVISION)
    assert download.call_args.args[2] == "model.safetensors"
    challenge, upload = submit.call_args_list
    assert challenge.args[2] == "/api/block-challenge"
    key, body = upload.args
    assert key == "test-key"
    assert body["repoId"] == REPO and body["revision"] == REVISION
    assert body["manifest"] == [{"path": "model.safetensors", "sha256": DIGEST}]
    assert body["torrent"] == challenge.args[1]["torrent"]
    _, v1, v2, _ = package.info(base64.b64decode(body["torrent"]))
    assert v2 and body["magnet"] == package.magnet(v1, v2)
    assert api.request.call_count == 2
    assert all(call.args[0].endswith(f"/api/models/{REPO}/rescue-request") for call in api.request.call_args_list)
    assert {path.suffix for path in tmp_path.iterdir()} <= {".json", ".lock"}
    assert "Listed:" in capsys.readouterr().out


def test_selected_model_dry_run_builds_without_key_or_upload(monkeypatch, model, capsys):
    _, _, download = model
    monkeypatch.setattr(user, "load_key", Mock(side_effect=AssertionError("unexpected key request")))
    monkeypatch.setattr(api, "submit", Mock(side_effect=AssertionError("unexpected upload")))
    run_cli(monkeypatch, "--dry-run")
    download.assert_called_once()
    assert "Built torrent:" in capsys.readouterr().out


def test_selected_model_rejects_gated_repository_before_streaming(monkeypatch, model):
    metadata, _, download = model
    metadata["gated"] = "manual"
    with pytest.raises(SystemExit, match="gated"):
        run_cli(monkeypatch, "--dry-run")
    download.assert_not_called()


def test_selected_model_stops_before_streaming_when_any_variant_is_rescuing(monkeypatch, model):
    _, _, download = model
    monkeypatch.setattr(user, "load_key", lambda: "test-key")
    monkeypatch.setattr(api, "min_client_version", lambda: None)
    monkeypatch.setattr(api, "trackers", lambda key: api.TRACKERS)
    api.request.side_effect = None
    api.request.return_value = rescue_response({"status": "rescued"}, {"Q2_K": "rescuing"})
    monkeypatch.setattr(api, "submit", Mock())

    with pytest.raises(SystemExit, match="active rescue"):
        run_cli(monkeypatch, "-y")

    download.assert_not_called()
    api.submit.assert_not_called()


def test_selected_model_rechecks_before_submission_and_keeps_hashes(monkeypatch, model):
    monkeypatch.setattr(user, "load_key", lambda: "test-key")
    monkeypatch.setattr(api, "min_client_version", lambda: None)
    monkeypatch.setattr(api, "trackers", lambda key: api.TRACKERS)
    monkeypatch.setattr(
        hub,
        "licenses_or_fail",
        lambda: {"licenses": [{"id": "mit", "hfNames": ["mit"], "requiredFile": None}], "repoLicenses": []},
    )
    api.request.side_effect = [rescue_response({"status": "queued"}), rescue_response({"status": "rescuing"})]
    submit = Mock(return_value=(200, {"blocks": []}))
    monkeypatch.setattr(api, "submit", submit)

    with pytest.raises(SystemExit, match="active rescue"):
        run_cli(monkeypatch, "-y")

    assert submit.call_count == 1 and submit.call_args.args[2] == "/api/block-challenge"
    assert checkpoint.files_path("repo+").is_file()


def test_selected_model_stops_when_rescue_status_is_unavailable(monkeypatch, model):
    _, _, download = model
    monkeypatch.setattr(user, "load_key", lambda: "test-key")
    monkeypatch.setattr(api, "min_client_version", lambda: None)
    monkeypatch.setattr(api, "trackers", lambda key: api.TRACKERS)
    api.request.side_effect = OSError("network down")

    with pytest.raises(SystemExit, match="could not verify Pirate Face rescue status"):
        run_cli(monkeypatch, "-y")

    download.assert_not_called()
