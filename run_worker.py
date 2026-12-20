import logging
import sys

from redis import Redis
from rq import Queue

from config import get_settings
from provider_routes import routes
from recovery import RecoveringWorker


def configure_job_logging() -> None:
    """Ensure rq.job structured timing logs (timed_step) emit to stdout."""
    job_logger = logging.getLogger("rq.job")
    job_logger.setLevel(logging.INFO)
    if not job_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
        )
        job_logger.addHandler(handler)
    job_logger.propagate = False


def main() -> None:
    configure_job_logging()
    settings = get_settings()
    routes()  # Reject a malformed recovery map before claiming a task.
    ready = None
    if settings.inline_uv:
        from inline_uv import LocalUV
        ready = LocalUV.from_environment(settings).ready
    requested = (
        sys.argv[1:]
        if len(sys.argv) > 1
        else ["queue_real_to_render"]
    )
    names = [f"high_{name}" for name in requested] + requested
    worker_type = RecoveringWorker
    client_options = {}
    if settings.inline_uv and getattr(settings, "batch_scheduling", False):
        from rq import __version__ as rq_version
        if rq_version != "2.10.0" or len(requested) != 1:
            logging.warning("Using standard scheduling for this RQ version or queue layout")
        else:
            from batched_worker import BatchedWorker
            worker_type = BatchedWorker
            # Avoid two optional CLIENT SETINFO round trips on every fork.
            client_options = dict(lib_name=None, lib_version=None)
    connection = Redis.from_url(
        settings.redis_url,
        health_check_interval=20,
        socket_connect_timeout=5,
        socket_timeout=20,
        retry_on_timeout=True,
        **client_options,
    )
    queues = [Queue(name, connection=connection) for name in names]
    print(
        f"[*] Task-group stage-1 worker listening on: {names} "
        f"(UV mode: {'inline_http' if settings.inline_uv else settings.stage2_queue_base})"
    )
    worker = worker_type(
        queues,
        connection=connection,
        recovery_interval=settings.recovery_interval,
        maintenance_interval=settings.maintenance_interval,
        orphan_grace_seconds=settings.orphan_grace,
        group_job_timeout=settings.group_job_timeout,
        inline_ready=ready,
        log_job_description=worker_type is RecoveringWorker,
        stage2_queue_base=settings.stage2_queue_base,
        group_lease_key=settings.group_lease_key,
        group_lease_ttl=settings.group_lease_ttl,
        group_gate_poll_interval=settings.group_gate_poll_interval,
    )
    print(f"[*] Scheduler: {worker_type.__name__}", flush=True)
    worker.work(with_scheduler=True)


if __name__ == "__main__":
    main()
