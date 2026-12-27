"""Build and submit a user-selected Hugging Face model through the community API."""

import http.client
import sys

from pirateface import ui
from pirateface.client import api
from pirateface.config import API
from pirateface.seed import hub, package, proofs, user
from pirateface.seed.plan import _require_lfs, plan
from pirateface.seed.submit.helpers import Answers
from pirateface.seed.submit.payload import request_body
from pirateface.seed.submit.request import confirm_terms
from pirateface.seed.submit.validate import check_client_version, check_repo, check_revision, choose_license
from pirateface.work import build, checkpoint, control, quantization, site, state
from pirateface.work.errors import WorkError
from pirateface.work.runner.helpers import _job_size, _said


def _model(args):
    repo = args.repo
    metadata, listed = next(hub.revisions(repo, "main" if args.quant else args.revision))
    if reason := hub.gate_problem_in_answer(repo, metadata):
        raise user.SeedError(f"{reason}; refusing to package or submit it")
    revision = metadata.get("sha")
    if not isinstance(revision, str) or not revision:
        raise user.SeedError(f"Hugging Face did not return a commit ID for {repo}")
    check_revision(revision)
    if args.quant:
        if args.revision and args.revision.lower() != revision.lower():
            raise user.SeedError(f"{repo}: --quant only supports the current main commit ({revision})")
        listed = quantization.select(repo, metadata, listed, args.quant, args.include_file)
    _, files = plan(repo, revision, listed)
    if args.quant and len(files) != len(listed):
        dropped = {file["path"] for file in listed} - {file["path"] for file in files}
        raise user.SeedError(f"{repo}: selected paths are excluded by the packing rules: {', '.join(sorted(dropped))}")
    _require_lfs(repo, revision, files)
    job = {"repoId": repo, "revision": revision, "files": files}
    max_bytes = args.max_size * 1024**3 if args.max_size is not None else None
    total = _job_size(job, max_bytes)
    ui.aligned([("repo", repo), ("revision", revision), ("files", str(len(files))), ("size", ui.gb(total))])
    if args.quant or args.list_files:
        if args.quant:
            print(f"    Quantization: {args.quant}")
        for file in files:
            print(f"    {file['path']} ({file['size']:,} bytes)")
    return job, metadata.get("cardData") or {}


def _submit(key, job, card, data, sums, v1, v2, blocks, lane):
    repo, revision = job["repoId"], job["revision"]
    licenses = hub.licenses_or_fail()
    lic = choose_license(repo, hub.license_id(card, licenses), sums, licenses, Answers(False))
    confirm_terms(repo, lic, sums)
    evidence = (
        f"Source: https://huggingface.co/{repo} at revision {revision}. License: {lic}. "
        "pf work streamed the files from this commit and checked the SHA-256 of each packed LFS file "
        "against Hugging Face."
    )
    body = request_body(repo, revision, lic, evidence, sums, data, v1, v2, None, None)
    lane.publish("submitting", repo)
    body |= proofs.answer(key, data, blocks)
    site.ensure_rescue_unassigned(repo)
    code, answer = api.submit(key, body)
    status = answer.get("status") if isinstance(answer, dict) else None
    if code == 200 and status in {"approved", "pending"}:
        phase = "listed" if status == "approved" else "pending"
        lane.publish(phase, repo, status=code)
        print(f"{'Listed' if phase == 'listed' else 'Submitted for review'}: {API}/{repo}")
    elif code == 409 and isinstance(answer, dict) and isinstance(answer.get("existing"), dict):
        lane.publish("idle", repo, status=code)
        print(f"Already submitted: {API}/{repo}")
    else:
        raise WorkError(
            f"submission failed (HTTP {code}): {_said(answer, status or 'unexpected response')}", status=code
        )


def _build(args, key, lane, name):
    lane.publish("verifying", args.repo)
    if key:
        check_client_version()
    job, card = _model(args)
    trackers = api.trackers(key) if key else api.TRACKERS
    rate = args.max_download_rate * 1_000_000 if args.max_download_rate is not None else None
    if key:
        site.ensure_rescue_unassigned(job["repoId"])
    lane.publish("hashing", args.repo)
    with proofs.sidecar(checkpoint.blocks_path(name)) as blocks:
        data, manifest, v1 = build.build(
            job, key, trackers, name, blocks, rate, args.connections, report=lane.progress, threads=args.hashing_threads
        )
        user.torrent_size_or_fail(data)
        print(f"Built torrent: {v1}")
        if args.dry_run:
            lane.publish("idle", args.repo)
            print("Dry run: no upload.")
            return
        _, _, v2, _ = package.info(data)
        sums = {file["path"]: file["sha256"] for file in manifest}
        _submit(key, job, card, data, sums, v1, v2, blocks, lane)
    try:
        checkpoint.clear_files(name)
    except OSError as error:
        print(f"Could not clear the saved hash checkpoint: {error}", file=sys.stderr)


def run(args, *, events=None):
    user.YES = args.yes
    # A selected revision must never overwrite a queued worker's reusable file hashes.
    name = f"repo+{args.name or ''}"
    try:
        check_repo(args.repo, "--repo")
        check_revision(args.revision)
        if args.list_files:
            _model(args)
            return
        key = None if args.dry_run else user.load_key()
        with state.lock(args.name), control.running(args.name, events) as lane:
            try:
                if args.clear_progress:
                    checkpoint.clear_files(name)
                _build(args, key, lane, name)
            except (user.SeedError, OSError, ValueError, RuntimeError, http.client.HTTPException) as error:
                raise WorkError(str(error)) from error
    except (user.SeedError, WorkError, OSError, state.CheckpointLocked) as error:
        sys.exit(f"error: {error}")
