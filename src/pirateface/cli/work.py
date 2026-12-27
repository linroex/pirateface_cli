import sys
from contextlib import redirect_stdout

from pirateface.cli import arguments


def register(sub):
    w = sub.add_parser(
        "work",
        help="stream and submit a Hugging Face model; use pf seed --build for queued work",
        description="Stream a Hugging Face model through memory, build a hybrid torrent and submit it. "
        "Use --repo to build one specified model and submit it through the community endpoint. "
        "A private checkpoint stores hashes and progress so an interrupted run can resume. "
        "Without --repo, lease queued models until stopped (Ctrl-C). This queued mode is deprecated "
        "in favor of pf seed --build. In queued mode, --seed --budget SIZE also keeps and seeds model files.",
    )
    w.add_argument("--once", action="store_true", help="take one job and exit")
    mode = w.add_mutually_exclusive_group()
    mode.add_argument(
        "--repo", type=arguments._nonempty, metavar="ORG/MODEL", help="build this model from Hugging Face"
    )
    w.add_argument("--revision", type=arguments._nonempty, help="with --repo: full commit ID (default: main)")
    w.add_argument(
        "--quant", type=arguments._nonempty, metavar="LABEL", help="with --repo: exact Hugging Face GGUF label"
    )
    w.add_argument(
        "--include-file",
        action="append",
        type=arguments._nonempty,
        default=[],
        metavar="PATH",
        help="with --quant: include a shared file by its repo-relative path (repeatable)",
    )
    preview = w.add_mutually_exclusive_group()
    preview.add_argument(
        "--list-files", action="store_true", help="with --repo: preview the file list without streaming"
    )
    preview.add_argument(
        "--dry-run", action="store_true", help="with --repo: build and print the infohash without uploading"
    )
    mode.add_argument("--status", action="store_true", help="list local workers and their last activity")
    mode.add_argument(
        "--allowance",
        action="store_true",
        help="show whether this account can claim work right now and exit; no lease is taken, no worker starts",
    )
    w.add_argument(
        "--seed",
        action="store_true",
        help="also keep the files of each model it builds and seed them while it runs; needs --budget",
    )
    w.add_argument(
        "--budget",
        type=arguments._fleet_budget,
        metavar="SIZE",
        help="with --seed: disk space for the whole Smart Seeding directory, like 500G or 1.5T (binary units). "
        "A model that does not fit is still built and submitted, but not kept",
    )
    w.add_argument(
        "--dir",
        type=arguments._nonempty,
        metavar="PATH",
        help="with --seed: the Smart Seeding directory, the same one pf smart-seed uses "
        "(default: a fleet subdirectory of the CLI's cache directory)",
    )
    w.add_argument("--json", action="store_true", help="print --allowance or --status as JSON")
    w.add_argument("--log-json", action="store_true", help="emit worker events as JSON lines on stdout")
    w.add_argument(
        "--hashing-threads",
        type=arguments._hashing_threads,
        default=1,
        metavar="N",
        help="stream and hash up to N files concurrently (1 to 256, default 1). "
        "Parallel jobs checkpoint at file boundaries and share --max-download-rate.",
    )
    w.add_argument(
        "--clear-progress",
        action="store_true",
        help="discard this worker's saved piece and file hashes; the lease is kept",
    )
    mode.add_argument(
        "--drain", action="store_true", help="stop the local worker selected by --name after its current job"
    )
    w.add_argument(
        "--name",
        type=arguments._work_name,
        help="optional label shown next to your account name on the rescue board (1 to 24 letters, digits, . _ -)",
    )
    w.add_argument("--idle", type=int, default=300, help="seconds between checks when nothing is queued (default 300)")
    w.add_argument(
        "--max-size",
        type=arguments._max_size,
        metavar="GiB",
        help="biggest model to take, in GiB; 0 means any size (default: the server's 500 GiB cap)",
    )
    w.add_argument(
        "--max-download-rate",
        type=arguments._download_rate,
        metavar="MB/s",
        help="per-process Hugging Face download rate in decimal MB/s (default: unlimited)",
    )
    w.add_argument(
        "--connections",
        type=arguments._connections,
        default=4,
        metavar="N",
        help="connections to Hugging Face's Xet storage at once, 1 to 8 (default 4)",
    )
    w.add_argument("-y", "--yes", action="store_true", help="skip the prompt; only on the user's explicit OK")


def _run_drain(args):
    from pirateface.work import drain

    if args.once or args.clear_progress or args.json or args.log_json:
        sys.exit("error: use --drain alone or with --name")
    try:
        return drain.request(args.name)
    except OSError as e:
        sys.exit(f"error: could not request a drain: {e}")


def _run_status(args):
    from pirateface.work import control

    if args.once or args.clear_progress:
        sys.exit("error: --status cannot be used with --once or --clear-progress")
    try:
        return control.run(args)
    except OSError as e:
        sys.exit(f"error: could not access local worker status: {e}")


def _run_allowance(args):
    from pirateface.work import allowance

    return allowance.run(args)


def _run_worker(args):
    from pirateface import work

    if args.log_json:
        events = sys.stdout
        with redirect_stdout(sys.stderr):
            return work.run(args, events=events)
    return work.run(args)


def _run_selected(args):
    from pirateface.work import selected

    if args.log_json:
        events = sys.stdout
        with redirect_stdout(sys.stderr):
            return selected.run(args, events=events)
    return selected.run(args)


def _deprecation_notice(args):
    from pirateface import ui

    replacement = "pf seed --budget SIZE --build" if args.seed else "pf seed --build"
    ui.note("notice", f"pf work is deprecated; use {replacement} instead")


def run(args):
    if args.repo:
        if args.seed or args.budget is not None or args.dir or args.json:
            sys.exit("error: --repo cannot be used with --seed, --budget, --dir or --json")
        if args.include_file and not args.quant:
            sys.exit("error: --include-file requires --quant")
        return _run_selected(args)
    if args.quant or args.include_file or args.list_files:
        sys.exit("error: --quant, --include-file and --list-files require --repo")
    if args.revision or args.dry_run:
        sys.exit("error: --revision and --dry-run require --repo")
    _deprecation_notice(args)
    if args.drain:
        return _run_drain(args)
    if args.log_json and (args.status or args.allowance):
        sys.exit("error: --log-json requires starting a worker")
    if args.json and not (args.allowance or args.status):
        sys.exit("error: --json requires --allowance or --status")
    if args.status:
        return _run_status(args)
    if args.allowance:
        return _run_allowance(args)
    if args.seed != (args.budget is not None) or (args.dir and not args.seed):
        sys.exit("error: --seed and --budget SIZE go together, and --dir needs both")
    return _run_worker(args)
