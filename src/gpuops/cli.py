"""Command-line entry point for GPUOps."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from pydantic import ValidationError

from gpuops.cli_errors import CommandError, error_payload, print_error
from gpuops.cli_output import PAGE_SIZE, add_detail, control_view, monitor, print_json
from gpuops.config import MONITOR_TIMEOUT_SECONDS, select_client_targets, select_targets
from gpuops.control import HostSelectionError, RemoteTarget, require_targets
from gpuops.models import (
    ACTIVE_JOB_STATUSES,
    JOB_EMAIL_POLICIES,
    JOB_EMAIL_POLICY_KEY,
    WORKLOADS,
    JobSpec,
    validate_new_submission,
)
from gpuops.monitor import MonitorService, ServerTarget
from gpuops.monitor.formatting import format_doctor_table, format_status_table

if TYPE_CHECKING:
    from gpuops.transport import SshWorkerTransport


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise CommandError("invalid_argument", message)


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(prog="gpuops", description="Local GPU compute control plane")
    subparsers = parser.add_subparsers(dest="command", required=True)
    from gpuops.followup_commands import add_parser

    add_parser(subparsers)

    version = subparsers.add_parser("version", help="show release and interface versions")
    version.add_argument("--json", action="store_true", dest="as_json")

    skill = subparsers.add_parser("skill", help="optional Codex skill installation")
    skill_commands = skill.add_subparsers(dest="skill_command", required=True)
    install = skill_commands.add_parser("install", help="install the bundled Codex skill")
    install.add_argument("--server", help="install on a registered server instead of this machine")
    install.add_argument("--json", action="store_true", dest="as_json")

    server = subparsers.add_parser("server", help="connect SSH servers to GPUOps")
    server_commands = server.add_subparsers(dest="server_command", required=True)
    add = server_commands.add_parser("add", help="install or reuse a Worker via an SSH alias")
    add.add_argument("ssh_alias")
    add.add_argument("--project-root", type=Path, default=None, help=argparse.SUPPRESS)
    add.add_argument("--json", action="store_true", dest="as_json")
    listing = server_commands.add_parser("list", help="list registered servers")
    listing.add_argument("--json", action="store_true", dest="as_json")
    remove = server_commands.add_parser("remove", help="disconnect a server with no active jobs")
    remove.add_argument("server_id")
    remove.add_argument("--json", action="store_true", dest="as_json")

    status = subparsers.add_parser("status", help="show the current GPU state")
    _add_remote_options(status)
    status.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit machine-readable JSON",
    )

    doctor = subparsers.add_parser("doctor", help="check server access and shared GPU sampling")
    _add_remote_options(doctor)
    doctor.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit machine-readable JSON",
    )

    schema = subparsers.add_parser("schema", help="print the local JSON Schema for job manifests")
    schema.add_argument("kind", choices=("job",))
    schema.add_argument("--json", action="store_true", dest="as_json")

    validate = subparsers.add_parser("validate", help="validate a gpuops/v1 JSON job manifest")
    add_detail(validate)
    validate.add_argument("job_file", help="JSON manifest path, or - for standard input")
    validate.add_argument("--json", action="store_true", dest="as_json")

    web = subparsers.add_parser("web", help="start the local web console")
    web.add_argument("--bind", dest="host", default="127.0.0.1", help="local bind address")
    web.add_argument("--port", default=8787, type=int, help="local bind port")
    web.add_argument(
        "--timeout",
        default=MONITOR_TIMEOUT_SECONDS,
        type=float,
        help="per-server timeout in seconds",
    )
    web.add_argument("--demo", action="store_true", help="show deterministic demo data")

    worker = subparsers.add_parser("worker", help="manage the host-local remote worker")
    worker_commands = worker.add_subparsers(dest="worker_command", required=True)
    for name in ("run", "start"):
        command = worker_commands.add_parser(name)
        command.add_argument("--server-id", required=True)
        command.add_argument("--state-dir", type=Path, default=None)
        command.add_argument("--interval", type=float, default=5.0)
        command.add_argument("--json", action="store_true", dest="as_json")
        if name == "run":
            command.add_argument("--once", action="store_true")
    for name in ("stop", "status"):
        command = worker_commands.add_parser(name)
        command.add_argument("--state-dir", type=Path, default=None)
        command.add_argument("--json", action="store_true", dest="as_json")

    remote = subparsers.add_parser("remote", help="serve one fixed worker JSON request")
    remote.add_argument("--server-id", required=True)
    remote.add_argument("--state-dir", type=Path, default=None)

    deploy = subparsers.add_parser("deploy", help="manage user-level remote installations")
    deploy_commands = deploy.add_subparsers(dest="deploy_command", required=True)
    for name in ("install", "status", "rollback", "uninstall"):
        command = deploy_commands.add_parser(name)
        placement = command.add_mutually_exclusive_group()
        placement.add_argument("--server", action="append")
        placement.add_argument(
            "--ssh-alias",
            action="append",
            default=[],
            help="direct SSH target for installation or maintenance",
        )
        command.add_argument("--json", action="store_true", dest="as_json")
        if name == "install":
            command.add_argument("--project-root", type=Path, default=None)
            command.add_argument(
                "--no-start", action="store_true", help="install while keeping the Worker stopped"
            )

    submit = subparsers.add_parser("submit", help="submit one or more jobs in manifest order")
    submit.add_argument("job_files", nargs="+", metavar="JOB_FILE", help="JSON path or - for stdin")
    submit.add_argument("--batch", help="create a named local batch or append new runs to it")
    submit.add_argument("--run-id", help="explicit run ID for a single job")
    submit.add_argument(
        "--email", choices=["default", "off"], help="override this job's completion email policy"
    )
    submit.add_argument("--server", help="override the manifest server")
    submit.add_argument("--json", action="store_true", dest="as_json")

    wait = subparsers.add_parser("wait", help="wait here for one or more jobs without messaging")
    watch = subparsers.add_parser("watch", help="read selected job states and GPU allocations")
    for command in (wait, watch):
        command.add_argument("run_ids", nargs="*", metavar="RUN_ID")
        command.add_argument("--batch", help="use accepted members of a complete local batch")
        command.add_argument("--server", help="destination for jobs without a local journal")
        command.add_argument("--timeout", type=int, metavar="SECONDS", help="optional time limit")
        command.add_argument("--json", action="store_true", dest="as_json")
        add_detail(command)
    wait.add_argument(
        "--fail-fast",
        dest="until",
        action="store_const",
        const="failure",
        default="complete",
        help="return on any failure or cancellation, including earlier ones",
    )
    watch.add_argument(
        "--until-change",
        dest="until",
        action="store_const",
        const="change",
        default="snapshot",
        help="wait for a status change from the first read, or return if all are terminal",
    )

    batch = subparsers.add_parser(
        "batch", help="inspect, list, resume or annotate experiment batches"
    )
    batch.add_argument("action", metavar="ID|list|resume|note")
    batch.add_argument("batch_id", nargs="?", metavar="ID")
    batch.add_argument("--project", help="filter batch list by exact project")
    batch.add_argument(
        "--metrics", action="store_true", help="include per-run GPU hours, memory and reports"
    )
    batch.add_argument("--summary", help="replace the note on a batch")
    batch.add_argument("--needs-user", action="store_true", help="flag a decision in the note")
    batch.add_argument("--json", action="store_true", dest="as_json")

    recap = subparsers.add_parser(
        "recap", help="review project activity, GPU hours and reported model FLOPs"
    )
    recap.add_argument(
        "--since",
        default="24h",
        help="lookback duration such as 24h, 7d or all retained history (all)",
    )
    recap.add_argument(
        "--summary", action="store_true", help="GPU accounting without jobs or notes"
    )
    recap.add_argument("--project", help="exact project name")
    recap.add_argument("--server", action="append")
    recap.add_argument("--json", action="store_true", dest="as_json")

    queue = subparsers.add_parser("queue", help="show active job summaries")
    queue.add_argument("--server", action="append")
    queue.add_argument("--json", action="store_true", dest="as_json")

    history = subparsers.add_parser("history", help="show recently completed jobs")
    history.add_argument("--server", action="append")
    history.add_argument("--project", help="filter by exact project name")
    history.add_argument("--limit", type=int, help="page size, 1–100 (default: 10, full: 50)")
    history.add_argument("--cursor", help="next_cursor from the previous history response")
    history.add_argument("--json", action="store_true", dest="as_json")

    job = subparsers.add_parser("job", help="show one managed job")
    job.add_argument("run_id")
    job.add_argument("--server")
    job.add_argument("--json", action="store_true", dest="as_json")

    logs = subparsers.add_parser("logs", help="show bounded console output for one job")
    logs.add_argument("run_id")
    logs.add_argument("--server")
    logs.add_argument(
        "--tail-bytes", type=int, help="default 4096 with --json, 65536 with --full or text"
    )
    logs.add_argument("--json", action="store_true", dest="as_json")

    cancel = subparsers.add_parser("cancel", help="cancel one managed job safely")
    cancel.add_argument("run_id")
    cancel.add_argument("--server")
    cancel.add_argument("--reason", help="record the reason on the first cancellation request")
    cancel.add_argument("--json", action="store_true", dest="as_json")

    reconcile = subparsers.add_parser("reconcile", help="retry pending submissions safely")
    reconcile.add_argument("run_id", nargs="?", help="recover one saved submission")
    reconcile.add_argument(
        "--list",
        action="store_true",
        dest="list_pending",
        help="list pending local submissions without contacting servers",
    )
    reconcile.add_argument("--json", action="store_true", dest="as_json")

    fleet = subparsers.add_parser("fleet", help="manage workers on selected servers")
    fleet.add_argument("fleet_command", choices=["start", "stop", "status"])
    fleet.add_argument("--server", action="append")
    fleet.add_argument("--json", action="store_true", dest="as_json")

    for command in (status, submit, queue, history, job, logs, cancel, reconcile, fleet):
        add_detail(command)
    add_detail(recap, paged=True)
    add_detail(batch, paged=True)

    alerts = subparsers.add_parser("alerts", help="manage macOS Worker notifications")
    alerts.add_argument(
        "alerts_command",
        metavar="{enable,disable,status,test}",
        choices=["enable", "disable", "status", "test"],
    )
    alerts.add_argument("--json", action="store_true", dest="as_json")
    email = alerts.add_mutually_exclusive_group()
    email.add_argument("--email-config", type=Path, help="with enable: save local SMTP settings")
    email.add_argument(
        "--no-email", action="store_true", help="with enable: use desktop alerts only"
    )

    background = subparsers.add_parser("background", help="inspect the macOS background checker")
    background.add_argument("background_command", metavar="status", choices=["status", "_run"])
    background.add_argument("--json", action="store_true", dest="as_json")

    notify = subparsers.add_parser("notify", help="manage server-side job email notifications")
    notification_commands = notify.add_subparsers(dest="notify_action", required=True)
    for action in ("configure", "status", "test", "disable"):
        command = notification_commands.add_parser(action)
        if action == "configure":
            command.add_argument("config_file", help="SMTP settings JSON file, or - for stdin")
        command.add_argument("--server", action="append")
        command.add_argument("--json", action="store_true", dest="as_json")
    return parser


def _add_remote_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--server", action="append")
    parser.add_argument(
        "--timeout",
        type=float,
        default=MONITOR_TIMEOUT_SECONDS,
        help="per-server timeout in seconds",
    )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        args = build_parser().parse_args(arguments)
        if (
            args.command == "recap"
            and args.summary
            and (args.full or args.limit is not None or args.offset is not None)
        ):
            raise CommandError(
                "invalid_argument", "--summary excludes --full, --limit and --offset"
            )
        if args.command == "history":
            if args.limit is None:
                args.limit = 50 if args.full else PAGE_SIZE
        elif hasattr(args, "offset") and (args.limit is not None or args.offset is not None):
            if (
                args.full
                or (args.command == "batch" and args.action != "list")
                or getattr(args, "run_ids", None)
            ):
                raise CommandError("invalid_argument", "paging applies only to summary lists")
            if (args.limit is not None and args.limit <= 0) or (args.offset or 0) < 0:
                raise CommandError(
                    "invalid_argument", "use a positive --limit and nonnegative --offset"
                )
        if args.command == "logs" and args.tail_bytes is None:
            args.tail_bytes = 4096 if args.as_json and not args.full else 65536
        if args.command == "submit":
            if args.batch is not None and (args.run_id is not None or not args.batch):
                raise CommandError(
                    "invalid_argument", "--batch needs a name and generates its own run IDs"
                )
            if len(args.job_files) > 1 and args.run_id is not None:
                raise CommandError("invalid_argument", "--run-id requires a single job file")
            if args.job_files.count("-") > 1:
                raise CommandError("invalid_argument", "stdin can supply only one job file")
        if args.command == "batch":
            if args.metrics and args.action in {"list", "resume", "note"}:
                raise CommandError("invalid_argument", "--metrics requires a batch ID")
            if (args.action in {"resume", "note"}) != (args.batch_id is not None):
                raise CommandError(
                    "invalid_argument", "use batch ID, batch list, batch resume ID or batch note ID"
                )
            if (args.action == "note") != (args.summary is not None) or (
                args.needs_user and args.action != "note"
            ):
                raise CommandError(
                    "invalid_argument", "use batch note ID --summary TEXT [--needs-user]"
                )
            if args.project and args.action != "list":
                raise CommandError("invalid_argument", "--project is only available for batch list")
        if args.command in {"wait", "watch"}:
            if bool(args.batch) == bool(args.run_ids) or (args.batch and args.server):
                raise CommandError("invalid_argument", "use RUN_ID... [--server ID] or --batch ID")
            if args.timeout is not None and args.timeout <= 0:
                raise CommandError("invalid_argument", "--timeout must be positive")
        if args.command == "followup" and args.followup_command == "register":
            if args.server is not None and not args.run_ids:
                raise CommandError("invalid_argument", "use --server only with --run-id")
            if args.action is not None and args.file is not None:
                raise CommandError("invalid_argument", "use --action only with --run-id or --batch")
        if args.command == "reconcile" and args.list_pending and args.run_id:
            raise CommandError(
                "invalid_argument", "reconcile --list cannot be combined with RUN_ID"
            )
        if (
            args.command == "alerts"
            and args.alerts_command != "enable"
            and (args.email_config is not None or args.no_email)
        ):
            raise CommandError("invalid_argument", "email options require alerts enable")
    except CommandError as error:
        print_error(error_payload(error), as_json="--json" in arguments)
        return 2
    if args.command == "version":
        from gpuops.version import version_info

        value = version_info()
        if args.as_json:
            print_json(value)
        else:
            print(f"GPUOps {value['version']}")
        return 0
    if args.command == "followup":
        from gpuops.followup_commands import run_command

        return run_command(args)
    if args.command == "skill":
        return asyncio.run(_run_skill_command(args))
    if args.command == "server":
        return asyncio.run(_run_server_command(args))
    if args.command == "notify":
        from gpuops.notifications.commands import run_notification_command

        return asyncio.run(run_notification_command(args))
    if args.command == "background":
        from gpuops.background import run_command

        return run_command(args)
    if args.command == "alerts":
        from gpuops.alerts import run_alerts

        try:
            return run_alerts(
                args.alerts_command,
                as_json=args.as_json,
                email_config=args.email_config,
                no_email=args.no_email,
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            print_error(error_payload(error), as_json=args.as_json)
            return 1
    if args.command == "worker":
        return _run_worker_command(args)
    if args.command == "remote":
        return _run_worker_rpc(args)
    if args.command == "deploy":
        return asyncio.run(_run_deploy_command(args))
    if args.command in {
        "submit",
        "batch",
        "recap",
        "wait",
        "watch",
        "queue",
        "history",
        "job",
        "logs",
        "cancel",
        "reconcile",
        "fleet",
    }:
        return asyncio.run(_run_control_command(args))
    if args.command == "web":
        return _run_web(args.host, args.port, args.demo, args.timeout)
    if args.command == "schema":
        schema = JobSpec.model_json_schema()
        schema["properties"]["metadata"]["properties"] = {
            "workload": {"enum": list(WORKLOADS)},
            JOB_EMAIL_POLICY_KEY: {"enum": sorted(JOB_EMAIL_POLICIES)},
        }
        print_json({"ok": True, "schema": schema}, pretty=not args.as_json)
        return 0
    if args.command == "validate":
        return _validate_job(args.job_file, args.as_json, full=args.full)
    try:
        targets = select_client_targets(args.server)
    except (OSError, ValueError) as exc:
        print_error(error_payload(exc), as_json=args.as_json)
        return 2
    if args.timeout <= 0:
        print_error(
            error_payload(CommandError("invalid_argument", "--timeout must be positive")),
            as_json=args.as_json,
        )
        return 2
    try:
        return asyncio.run(_run_remote_command(args, targets))
    except (OSError, RuntimeError, ValueError) as error:
        print_error(error_payload(error), as_json=args.as_json)
        return 1


def _run_worker_rpc(args: argparse.Namespace) -> int:
    from gpuops.worker.app import DEFAULT_STATE_DIRECTORY
    from gpuops.worker.rpc import WorkerRpc

    state_directory = args.state_dir or DEFAULT_STATE_DIRECTORY
    response = WorkerRpc(state_directory, server_id=args.server_id).handle_json(
        sys.stdin.buffer.read()
    )
    print(json.dumps(response, ensure_ascii=False, separators=(",", ":")))
    return 0


async def _run_deploy_command(args: argparse.Namespace) -> int:
    from gpuops.deploy import RemoteDeploymentManager

    try:
        targets = select_targets(args.server) if not args.ssh_alias else ()
        hosts = args.ssh_alias or [target.ssh_host for target in targets]
        require_targets(hosts)
    except (OSError, ValueError, HostSelectionError) as error:
        print_error(error_payload(error), as_json=args.as_json)
        return 1
    by_host = {target.ssh_host: target.id for target in targets}
    manager = RemoteDeploymentManager()

    async def execute(host: str):  # type: ignore[no-untyped-def]
        try:
            if args.deploy_command == "install":
                result = await manager.deploy(
                    host,
                    package=package,
                    server_id=by_host.get(host),
                    start_after_install=not args.no_start,
                )
                return {"host": host, "ok": True, "result": asdict(result)}
            if args.deploy_command == "status":
                deployment_status = await manager.status(host)
                return {"host": host, "ok": True, "result": asdict(deployment_status)}
            if args.deploy_command == "rollback":
                result = await manager.rollback(host)
                return {"host": host, "ok": True, "result": asdict(result)}
            result = await manager.uninstall(host)
            return {"host": host, "ok": True, "result": asdict(result)}
        except (OSError, RuntimeError, ValueError) as error:
            return {"host": host, **error_payload(error)}

    try:
        build = (
            manager.package(args.project_root)
            if args.deploy_command == "install"
            else nullcontext()
        )
        with build as package:
            results = await asyncio.gather(*(execute(host) for host in hosts))
    except (OSError, RuntimeError, ValueError) as error:
        results = [{"host": host, **error_payload(error)} for host in hosts]
    if args.as_json:
        print_json(results)
    else:
        for result in results:
            if result["ok"]:
                status = result["result"].get("status", result["result"])
                current = status.get("current_release") or "not installed"
                print(f"{result['host']}: {current}")
            else:
                print(f"{result['host']}: {result['error']}", file=sys.stderr)
    return 0 if all(result["ok"] for result in results) else 1


async def _run_server_command(args: argparse.Namespace) -> int:
    from gpuops.servers import add_server, remove_server

    try:
        if args.server_command == "add":
            payload = await add_server(args.ssh_alias, project_root=args.project_root)
        elif args.server_command == "remove":
            payload = await remove_server(args.server_id)
        else:
            payload = {"servers": [asdict(target) for target in select_targets()]}
    except (OSError, RuntimeError, ValueError) as error:
        print_error(error_payload(error), as_json=args.as_json)
        return 1
    print_json({"ok": True, **payload}, pretty=not args.as_json)
    return 0


async def _run_skill_command(args: argparse.Namespace) -> int:
    from gpuops.agent_skill import install_skill

    try:
        result = await install_skill(args.server)
    except (OSError, RuntimeError, ValueError) as error:
        print_error(error_payload(error), as_json=args.as_json)
        return 1
    print_json({"ok": True, **result}, pretty=not args.as_json)
    return 0


async def _run_wait_command(args: argparse.Namespace) -> int:
    import signal
    import threading

    from gpuops.followup_lookup import current_chat_followups
    from gpuops.transport import SshWorkerTransport
    from gpuops.watch import (
        WATCH_TIMEOUT_SECONDS,
        JobReference,
        resolve_jobs,
        wait_for_jobs,
    )

    if args.batch:
        from gpuops.batches import local_batches

        jobs, skipped = local_batches().accepted_jobs(args.batch)
    else:
        jobs = resolve_jobs(
            JobReference(run_id=run_id, server_id=args.server)
            for run_id in dict.fromkeys(args.run_ids)
        )
    active = current_chat_followups(jobs) if args.until != "snapshot" else []
    if active:
        print(
            "This chat already has follow-ups for these jobs. "
            f"Check before waiting twice: {', '.join(active)}",
            file=sys.stderr,
            flush=True,
        )

    # A client may terminate its background command mid-query. Cancel the
    # coroutine so the transport can reap its own SSH child before we exit.
    loop = asyncio.get_running_loop()
    waiter = asyncio.current_task()
    assert waiter is not None
    interrupted = 0

    def stop(signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = 128 + signum
        loop.call_soon_threadsafe(waiter.cancel)

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, stop)
    try:
        payload = await wait_for_jobs(
            SshWorkerTransport(timeout_seconds=WATCH_TIMEOUT_SECONDS),
            jobs,
            timeout=args.timeout,
            until=args.until,
        )
    except asyncio.CancelledError:
        if not interrupted:
            raise
        return interrupted
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if args.batch:
        payload["batch_id"] = args.batch
        payload["skipped_indices"] = skipped
    if active:
        payload["existing_followup_ids"] = active
    print_json(control_view(args, payload), pretty=not args.as_json)
    if payload.get("error_code") == "wait_timeout":
        return 124
    return 0 if payload["ok"] else 1


async def _run_control_command(args: argparse.Namespace) -> int:
    from gpuops.batches import BatchStore
    from gpuops.control import ControlClient, SubmissionJournal, journal_directory
    from gpuops.submission import submission_payload, submit_batch, submit_single
    from gpuops.transport import SshWorkerTransport

    outcome = "success"
    run_id = getattr(args, "run_id", None)
    payload: dict[str, Any]

    try:
        if args.command in {"submit", "batch", "reconcile"}:
            journal = SubmissionJournal(journal_directory())
        if args.command == "reconcile" and args.list_pending:
            payload = {
                "ok": True,
                "pending": [
                    {
                        "run_id": entry.run_id,
                        "server_id": entry.server_id,
                        "job_id": entry.request_spec.id,
                        "project": entry.request_spec.project,
                        "created_at": entry.created_at.isoformat(),
                    }
                    for entry in journal.list_pending()
                ],
            }
            print_json(payload, pretty=not args.as_json)
            return 0
        if args.command in {"wait", "watch"}:
            return await _run_wait_command(args)
        transport = SshWorkerTransport()
        if args.command == "submit" and len(args.job_files) == 1 and not args.batch:
            payload = await submit_single(args, transport, journal)
            if not payload["ok"]:
                print_error(payload, as_json=args.as_json)
                return 1
        elif args.command == "submit" or (args.command == "batch" and args.action == "resume"):
            payload = await submit_batch(args, transport, BatchStore(journal))
            accepted = sum(item["ok"] for item in payload["submissions"])
            outcome = _aggregate_outcome(accepted, len(payload["submissions"]) - accepted)
            payload["outcome"] = outcome
        elif args.command == "batch":
            store = BatchStore(journal)
            if args.action == "list":
                payload = store.summaries(args.project)
                if payload["invalid_records"]:
                    outcome = "partial"
            elif args.action == "note":
                payload = store.note(args.batch_id, args.summary, args.needs_user).summary()
            else:
                payload = await store.inspect(args.action, transport, metrics=args.metrics)
                if payload["unavailable_indices"]:
                    outcome = "partial"
        elif args.command == "reconcile":
            client = ControlClient(
                [RemoteTarget(target.id, target.ssh_host) for target in select_client_targets()],
                transport,
                journal,
            )
            if args.run_id:
                payload = submission_payload(await client.reconcile(args.run_id))
            else:
                report = await client.reconcile_pending()
                outcome = _aggregate_outcome(len(report.accepted), len(report.pending))
                payload = {
                    "outcome": outcome,
                    "accepted": list(report.accepted),
                    "pending": list(report.pending),
                    "errors": report.errors,
                    "submission_states": report.outcomes,
                    "error_codes": report.error_codes,
                    "journal_warnings": report.warnings,
                }
        else:
            server_ids = getattr(args, "server", None)
            if args.command in {"job", "logs", "cancel"} and args.server:
                server_ids = [args.server]
            targets = tuple(
                RemoteTarget(target.id, target.ssh_host)
                for target in select_client_targets(server_ids)
            )
            require_targets(targets)
        if args.command == "recap":
            from gpuops.recap import collect_recap

            payload = await collect_recap(
                transport,
                targets,
                since=args.since,
                project=args.project,
                include_open=not args.server,
                include_charts=args.full,
                summary=args.summary,
            )
            if payload["partial"]:
                outcome = "partial"
        elif args.command == "queue":
            rows = await _collect_queues(transport, targets)
            outcome = _fleet_outcome(rows)
            payload = {"outcome": outcome, "view": "active", "servers": rows}
        elif args.command == "history":
            from gpuops.queries import collect_history

            page = await collect_history(
                transport, targets, limit=args.limit, project=args.project, cursor=args.cursor
            )
            rows = [
                {
                    "server_id": host.target.server_id,
                    "online": host.error is None,
                    **(error_payload(host.error) if host.error is not None else {}),
                }
                for host in page.hosts
            ]
            outcome = _fleet_outcome(rows)
            payload = {
                "outcome": outcome,
                "jobs": [
                    {"server_id": target.server_id, **job.model_dump(mode="json")}
                    for target, job in page.items
                ],
                "next_cursor": page.next_cursor,
                "projects": page.projects,
                "servers": rows,
            }
        elif args.command == "fleet":
            from gpuops.queries import fleet_worker_action

            rows = await fleet_worker_action(transport, targets, args.fleet_command)
            outcome = _fleet_outcome(rows)
            payload = {"outcome": outcome, "servers": rows}
        elif args.command in {"job", "logs", "cancel"}:
            target = await _locate_job(transport, targets, args)
            if args.command == "job":
                detail = await transport.get_job_detail(target, args.run_id)
                if detail is None:
                    raise CommandError("job_not_found", f"job {args.run_id!r} was not found")
                payload = {
                    "server_id": target.server_id,
                    "job": detail.record.model_dump(mode="json"),
                    "explanation": detail.explanation,
                }
            elif args.command == "cancel":
                record = await transport.cancel(target, args.run_id, reason=args.reason)
                payload = {
                    "server_id": target.server_id,
                    "durable": True,
                    "job": record.model_dump(mode="json"),
                }
            else:
                payload = {
                    "server_id": target.server_id,
                    **await transport.get_logs(
                        target,
                        args.run_id,
                        tail_bytes=args.tail_bytes,
                        filter_telemetry=args.as_json and not args.full,
                    ),
                }
    except (OSError, RuntimeError, ValidationError, ValueError) as error:
        print_error(
            error_payload(error, operation=args.command, run_id=run_id),
            as_json=args.as_json,
        )
        return 1

    payload = control_view(args, payload)
    if getattr(args, "as_json", False):
        print_json({"ok": outcome == "success", **payload})
    elif args.command == "logs":
        if payload.get("console_incomplete"):
            print(
                "gpuops: disk space or quota ran out, console output may have gaps", file=sys.stderr
            )
        print(payload["content"], end="" if payload["content"].endswith("\n") else "\n")
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if outcome == "success" else 1


def _aggregate_outcome(success_count: int, failure_count: int) -> str:
    if failure_count == 0:
        return "success"
    if success_count == 0:
        return "failed"
    return "partial"


def _fleet_outcome(rows: Sequence[dict[str, Any]]) -> str:
    online = sum(bool(row["online"]) for row in rows)
    return _aggregate_outcome(online, len(rows) - online)


async def _collect_queues(
    transport: SshWorkerTransport, targets: Sequence[RemoteTarget]
) -> list[dict[str, Any]]:
    async def collect(target: RemoteTarget) -> dict[str, Any]:
        try:
            jobs = await transport.list_summaries(target, statuses=ACTIVE_JOB_STATUSES)
            return {
                "server_id": target.server_id,
                "online": True,
                "jobs": [job.model_dump(mode="json") for job in jobs],
            }
        except Exception as error:
            return {
                "server_id": target.server_id,
                "online": False,
                **error_payload(error),
                "jobs": [],
            }

    return list(await asyncio.gather(*(collect(target) for target in targets)))


async def _locate_job(
    transport: SshWorkerTransport, targets: Sequence[RemoteTarget], args: argparse.Namespace
) -> RemoteTarget:
    from gpuops.control import JournalState, saved_submission

    if args.server is not None:
        return targets[0]
    run_id = args.run_id
    try:
        entry = saved_submission(run_id)
    except (OSError, ValidationError) as error:
        raise CommandError(
            "invalid_state",
            f"cannot read the saved submission for {run_id!r}. "
            "Verify the target and specify --server",
        ) from error
    if entry is not None:
        if entry.target not in targets:
            raise CommandError(
                "destination_changed",
                f"saved destination for {run_id!r} is no longer configured. "
                "Verify the target and specify --server",
            )
        if args.command == "cancel" and entry.state != JournalState.ACCEPTED:
            raise CommandError(
                "submission_unconfirmed",
                f"verify the job with gpuops job {run_id} "
                f"before cancelling with --server {entry.server_id}",
            )
        return entry.target
    if len(targets) == 1:
        return targets[0]

    async def find(target: RemoteTarget) -> tuple[RemoteTarget, bool, Exception | None]:
        try:
            found = await transport.get_job(target, run_id) is not None
            return target, found, None
        except Exception as error:
            return target, False, error

    results = await asyncio.gather(*(find(target) for target in targets))
    matches = [target for target, found, _error in results if found]
    if len(matches) == 1:
        return matches[0]
    if matches:
        names = ", ".join(target.server_id for target in matches)
        raise CommandError("ambiguous_job", f"job {run_id!r} exists on {names}. Specify --server")
    failures = [(t.server_id, error) for t, _, error in results if error is not None]
    if not failures:
        raise CommandError("job_not_found", f"job {run_id!r} was not found")
    unavailable = "; ".join(f"{server}: {error}" for server, error in failures)
    if all(getattr(error, "code", None) == "version_mismatch" for _, error in failures):
        raise CommandError("version_mismatch", unavailable)
    checked = [target.server_id for target, _, error in results if error is None]
    details = f"; unavailable hosts: {unavailable}"
    if checked:
        details += f"; not found on: {', '.join(checked)}"
    raise CommandError("job_lookup_incomplete", f"job {run_id!r} could not be located{details}")


def _run_worker_command(args: argparse.Namespace) -> int:
    from gpuops.worker.app import (
        DEFAULT_STATE_DIRECTORY,
        render_worker_result,
        run_worker,
        start_worker,
        stop_worker,
        worker_status,
    )

    state_directory = args.state_dir or DEFAULT_STATE_DIRECTORY
    if getattr(args, "interval", 1) <= 0:
        print_error(
            error_payload(CommandError("invalid_argument", "--interval must be positive")),
            as_json=args.as_json,
        )
        return 2
    try:
        if args.worker_command == "run":
            return run_worker(
                server_id=args.server_id,
                state_directory=state_directory,
                interval_seconds=args.interval,
                once=args.once,
            )
        if args.worker_command == "start":
            result = start_worker(
                server_id=args.server_id,
                state_directory=state_directory,
                interval_seconds=args.interval,
            )
        elif args.worker_command == "stop":
            result = stop_worker(state_directory=state_directory)
        else:
            result = worker_status(state_directory=state_directory)
    except (OSError, RuntimeError, ValueError) as exc:
        print_error(error_payload(exc), as_json=args.as_json)
        return 1
    render_worker_result({"ok": True, **result}, as_json=args.as_json)
    return 0


async def _run_remote_command(args: argparse.Namespace, targets: tuple[ServerTarget, ...]) -> int:
    require_targets(targets)
    service = MonitorService(targets, timeout_seconds=args.timeout)
    if args.command == "status":
        from gpuops.status import collect_worker_health, format_worker_health
        from gpuops.transport import SshWorkerTransport

        results, workers = await asyncio.gather(
            service.collect_all(),
            collect_worker_health(targets, SshWorkerTransport(timeout_seconds=args.timeout)),
        )
        payload = [{**result.as_dict(), "worker": workers[result.server.id]} for result in results]
        rendered = format_status_table(results) + "\n\n" + format_worker_health(workers)
        # Preserve direct-monitor exit semantics; scheduling reads worker.ready explicitly.
        healthy = all(result.online for result in results)
    else:
        results = await service.doctor_all()
        payload = [result.as_dict() for result in results]
        rendered = format_doctor_table(results)
        healthy = all(
            result.online and bool(result.data and result.data.get("telemetry_ok"))
            for result in results
        )
    if args.as_json:
        print_json(monitor(payload) if args.command == "status" and not args.full else payload)
    else:
        print(rendered)
    return 0 if healthy else 1


def _run_web(host: str, port: int, demo: bool, timeout_seconds: float) -> int:
    try:
        from gpuops.web.app import run_web
    except (ImportError, ModuleNotFoundError):
        print("gpuops: web dependencies are not installed yet", file=sys.stderr)
        return 2
    try:
        run_web(
            host=host,
            port=port,
            demo=demo,
            timeout_seconds=timeout_seconds,
        )
    except ValueError as exc:
        print(f"gpuops: {exc}", file=sys.stderr)
        return 2
    return 0


def _validate_job(path: str, as_json: bool, *, full: bool = False) -> int:
    try:
        raw = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
        spec = JobSpec.model_validate_json(raw)
        validate_new_submission(spec)
    except (OSError, ValidationError, ValueError) as exc:
        print_error({"valid": False, **error_payload(exc, operation="validate")}, as_json=as_json)
        return 2
    if as_json:
        job = (
            spec.model_dump(mode="json")
            if full
            else spec.model_dump(
                mode="json", include={"id", "project", "resources"}, exclude_none=True
            )
        )
        result: dict[str, Any] = {"valid": True, "job": job}
        if "workload" not in spec.metadata:
            result["warnings"] = ["workload_unset"]
        print_json(result)
    else:
        print(f"valid gpuops/v1 job: {spec.id}")
    return 0
