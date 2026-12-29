from __future__ import annotations

import shlex
import smtplib
import ssl
from datetime import timedelta, timezone
from email.message import EmailMessage
from email.utils import format_datetime, make_msgid

from gpuops.models import JobRecord, utc_now
from gpuops.notifications.config import NotificationConfig, NotificationConfigError, SMTPSettings

SMTP_TIMEOUT_SECONDS = 10


class MailDeliveryError(RuntimeError):
    pass


def _message(settings: SMTPSettings, subject: str, body: str) -> EmailMessage:
    message = EmailMessage()
    message["From"] = settings.sender
    message["To"] = settings.recipient
    message["Date"] = format_datetime(utc_now())
    message["Message-ID"] = make_msgid(domain="gpuops.local")
    message["Subject"] = subject
    message.set_content(body)
    return message


def followup_message(
    settings: SMTPSettings, *, event_id: str, subject: str, body: str
) -> EmailMessage:
    """Build a follow-up email with a stable Message-ID for one persisted event."""

    from uuid import UUID

    stable_id = str(UUID(event_id))
    message = _message(settings, subject, body)
    message.replace_header("Message-ID", f"<{stable_id}@gpuops.local>")
    return message


def job_message(settings: SMTPSettings, server_id: str, record: JobRecord) -> EmailMessage:
    finished = record.finished_at
    if finished is None:
        raise ValueError("cannot notify about an unfinished job")
    server = " ".join(server_id.split())
    name = " ".join((record.spec.metadata.get("name") or record.spec.id).split())[:120]
    project = " ".join(record.spec.project.split())
    status = record.status.value
    details = [
        f"Server: {server}",
        f"Project: {project}",
        f"Job: {name}",
        f"Run ID: {record.run_id}",
        f"Status: {status}",
        f"Started: {record.launch.started_at.astimezone(timezone.utc).isoformat()}"
        if record.launch
        else "Started: not started",
        f"Finished: {finished.astimezone(timezone.utc).isoformat()}",
    ]
    if record.launch is not None:
        duration = max(0, int((finished - record.launch.started_at).total_seconds()))
        details.append(f"Duration: {timedelta(seconds=duration)}")
    reason = record.launch_error or (record.failure_reason if record.exit_code is None else None)
    if record.exit_code is not None:
        details.append(f"Exit code: {record.exit_code}")
    if reason and reason.strip():
        details.append(f"Reason: {reason.strip().splitlines()[0][:180]}")
    if record.cancel_requested_at is not None:
        requested = record.cancel_requested_at.astimezone(timezone.utc).isoformat()
        details.append(f"Cancellation requested: {requested}")
    if record.cancel_reason:
        details.append(f"Cancellation reason: {record.cancel_reason.strip().splitlines()[0][:180]}")
    if record.console_incomplete:
        details.append("Console output may be incomplete due to insufficient disk space or quota.")
    logs_command = shlex.join(["gpuops", "logs", "--server", server_id, "--", record.run_id])
    return _message(
        settings,
        f"[GPUOps] {status}: {name} ({server})",
        "\n".join([*details, "", f"View logs: {logs_command}"]),
    )


def send_mail(settings: SMTPSettings, message: EmailMessage) -> None:
    try:
        context = ssl.create_default_context()
        client: smtplib.SMTP
        if settings.security == "ssl":
            client = smtplib.SMTP_SSL(
                settings.host, settings.port, timeout=SMTP_TIMEOUT_SECONDS, context=context
            )
        else:
            client = smtplib.SMTP(settings.host, settings.port, timeout=SMTP_TIMEOUT_SECONDS)
        try:
            if settings.security == "starttls":
                client.starttls(context=context)
            if settings.username is not None:
                assert settings.password is not None
                client.login(settings.username, settings.password)
            client.send_message(message)
        finally:
            client.close()
    except (OSError, ValueError) as error:
        raise MailDeliveryError(delivery_error_message(error)) from None


def worker_alert_message(
    settings: SMTPSettings,
    *,
    server_id: str,
    label: str,
    worker_status: str | None,
    disk_warning: str,
    output_warning: bool = False,
    detected_at: str,
    last_heartbeat: str | None,
    last_worker_error: str | None,
) -> EmailMessage:
    server = " ".join(server_id.split())
    title = " ".join(label.split())[:120]
    subject = "Job output disk warning" if output_warning else "Low disk space"
    details = [
        f"Server: {title} ({server})",
        f"Detected at: {detected_at}",
    ]
    if disk_warning:
        details.append(disk_warning)
    if worker_status == "ready":
        subject = "Worker recovered"
        details.append("Worker recovered and is ready to schedule.")
    elif worker_status == "stopped":
        subject = "Worker stopped"
        details.append("Worker has stopped.")
    if last_heartbeat:
        details.append(f"Last heartbeat: {last_heartbeat}")
    if last_worker_error:
        details.append(f"Last Worker error: {last_worker_error.splitlines()[0][:320]}")
    if worker_status == "stopped":
        details.append(
            "A stopped Worker does not imply that already-started experiments have stopped."
        )
    details.extend(["", "Reported by the GPUOps alert poller on your Mac."])
    return _message(settings, f"[GPUOps] {subject}: {title} ({server})", "\n".join(details))


def worker_alert_test_message(settings: SMTPSettings) -> EmailMessage:
    return _message(
        settings,
        "[GPUOps] Worker alert test (Mac)",
        "Worker stop/recovery email is configured on your Mac.\n"
        "This is a test; no Worker or experiment was stopped.",
    )


def delivery_error_message(error: Exception) -> str:
    if isinstance(error, MailDeliveryError):
        return str(error)
    if isinstance(error, smtplib.SMTPAuthenticationError):
        return f"SMTP authentication failed (status {error.smtp_code})"
    if isinstance(error, smtplib.SMTPResponseException):
        return f"SMTP server rejected the request (status {error.smtp_code})"
    if isinstance(error, smtplib.SMTPRecipientsRefused):
        return "SMTP server refused the recipient"
    if isinstance(error, ssl.SSLCertVerificationError):
        return "SMTP TLS certificate verification failed"
    if isinstance(error, TimeoutError):
        return "SMTP connection or delivery timed out"
    return f"SMTP delivery failed ({type(error).__name__})"


def send_test(config: NotificationConfig, server_id: str) -> None:
    if config.smtp is None:
        raise NotificationConfigError("email notifications are not configured")
    settings = config.smtp
    server = " ".join(server_id.split())
    message = _message(
        settings,
        f"[GPUOps] Test notification ({server})",
        f"This is a test of GPUOps job notifications from {server}.",
    )
    send_mail(settings, message)
