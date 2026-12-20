"""Optional high-latency Redis path for pinned inline workers on RQ 2.10.

Read the queue head without removing it. Commit the pop, lease, RQ execution
and current job in the same watched transaction. A lost EXEC response must
never cause the same worker to pop a second job or dispatch an unowned job.
"""
import json
import time
import uuid

from redis.exceptions import ConnectionError, TimeoutError, WatchError
from rq.executions import Execution
from rq.job import JobStatus
from rq.suspension import WORKERS_SUSPENDED
from rq.utils import as_text, current_timestamp, now, utcparse
from rq.worker_registration import WORKERS_BY_QUEUE_KEY
from rq.worker import WorkerStatus

from recovery import RecoveringWorker, enforce_group_job_timeout
from task_group import RELEASE_LEASE_SCRIPT


# Only read the two FIFO heads. Never claim on a busy slot or while suspended.
_HEAD = """
if redis.call('exists', KEYS[1], KEYS[2]) ~= 0 then return {} end
for i = 3, #KEYS do
    local id = redis.call('lindex', KEYS[i], 0)
    if id then return {i-2, id} end
end
return {}
"""

# Read again under WATCH. If a promotion, peer or cancellation won the
# race, leave everything untouched and start with the new priority order.
_VERIFY = """
if redis.call('exists', KEYS[1], KEYS[2]) ~= 0 then return {} end
for i = 4, #KEYS do
    local id = redis.call('lindex', KEYS[i], 0)
    if id then
        if i-3 ~= tonumber(ARGV[1]) or id ~= ARGV[2] then return {} end
        return {1, redis.call('hgetall', KEYS[3])}
    end
end
return {}
"""


# Only rule out orphans on a small, healthy standalone Redis deployment.
# Return heartbeat timestamps for Python's usual UTC parser. Missing or
# ambiguous ownership always falls through to the locked recovery path.
_LIVE = """
local stamps = {}
for _, key in ipairs(KEYS) do
    local entries = redis.call('zrange', key, 0, 16)
    if #entries > 16 then return {0} end
    for _, entry in ipairs(entries) do
        local id = string.match(entry, '^([%w_%-]+):[%x]+$')
        if not id then return {0} end
        local job = redis.call('hmget', 'rq:job:'..id, 'status', 'worker_name')
        if job[1] ~= 'started' or not job[2] then return {0} end
        local w = redis.call('hmget', 'rq:worker:'..job[2], 'death', 'current_job', 'last_heartbeat')
        if w[1] or w[2] ~= id or not w[3] then return {0} end
        table.insert(stamps, w[3])
    end
end
return stamps
"""

# A single atomic pass for RQ 2.10's ordinary empty/healthy registry case.
# No callbacks or recovery logic are reimplemented. Return 0 for any
# nontrivial work so RQ itself handles abandoned jobs and stale workers.
_CLEAN = """
for i = 1, #KEYS, 6 do
    if redis.call('exists', KEYS[i]) == 0 then
        if redis.call('zcount', KEYS[i+1], 0, ARGV[1]) > 0
            or redis.call('llen', KEYS[i+2]) > 0
            or redis.call('scard', KEYS[i+3]) > 32
            or redis.call('zcount', KEYS[i+4], 0, ARGV[1]) > 256
            or redis.call('zcount', KEYS[i+5], 0, ARGV[1]) > 256 then return 0 end
        for _, worker in ipairs(redis.call('smembers', KEYS[i+3])) do
            if not string.match(worker, '^rq:worker:') or redis.call('exists', worker) == 0 then
                return 0
            end
        end
    end
end
for i = 1, #KEYS, 6 do
    if redis.call('exists', KEYS[i]) == 0 then
        redis.call('zremrangebyscore', KEYS[i+4], 0, ARGV[1])
        redis.call('zremrangebyscore', KEYS[i+5], 0, ARGV[1])
    end
end
return 1
"""


class BatchedWorker(RecoveringWorker):
    """Keep the RQ supervisor, per-job fork, timeouts, callbacks and scheduler."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        if self.inline_ready is None or len(self.queues) != 2:
            raise ValueError("Batched dispatch requires one inline priority queue pair")
        if self.queues[0].name != 'high_' + self.queues[1].name:
            raise ValueError("Priority queue must be first")
        self._next_pulse = 0.0
        self._maintenance_ms = 0.0

    def heartbeat(self, timeout=None, pipeline=None):
        if pipeline is not None:
            return super().heartbeat(timeout, pipeline=pipeline)
        # BaseWorker.work sends another heartbeat immediately after execute_job.
        # The release transaction has just sent that exact heartbeat.
        if timeout is None and time.monotonic() < self._next_pulse:
            return
        with self.connection.pipeline() as p:
            super().heartbeat(timeout, pipeline=p)
            p.execute()

    def recover_interrupted_jobs(self):
        keys = [q.started_job_registry.key for q in self.queues]
        stamps = self.connection.eval(_LIVE, len(keys), *keys)
        current = now()
        if all(stamp and (current - utcparse(as_text(stamp))).total_seconds()
               <= self.orphan_grace_seconds for stamp in stamps):
            return 0
        return super().recover_interrupted_jobs()

    def clean_registries(self):
        keys = []
        for q in self.queues:
            keys.extend([q.registry_cleaning_key, q.started_job_registry.key,
                         q.intermediate_queue_key, WORKERS_BY_QUEUE_KEY % q.name,
                         q.finished_job_registry.key, q.failed_job_registry.key])
        if not self.connection.eval(_CLEAN, len(keys), *keys, current_timestamp()):
            return super().clean_registries()
        self.last_cleaned_at = now()

    def run_maintenance_tasks(self):
        t = time.monotonic()
        super().run_maintenance_tasks()
        self._maintenance_ms += (time.monotonic() - t) * 1000

    def _take(self):
        ordered = self._ordered_queues
        slot = self.group_lease_key
        queues = [q.key for q in ordered]
        keys = [slot, WORKERS_SUSPENDED, *queues]
        # This preliminary read keeps readiness checks off idle workers.
        selection = self.connection.eval(_HEAD, len(keys), *keys)
        if not selection:
            return None
        if not self.inline_ready() or self._stop_requested:
            return None
        index, raw_id = selection
        q = ordered[index - 1]
        job_id = as_text(raw_id)
        job = self.job_class(job_id, connection=self.connection, serializer=self.serializer)
        keys = [slot, WORKERS_SUSPENDED, job.key, *queues]
        token = f"{self.name}:{uuid.uuid4().hex}"
        with self.connection.pipeline() as p:
            p.watch(*keys)
            res = p.eval(_VERIFY, len(keys), *keys, index, raw_id)
            if not res:
                return None
            flat = res[1]
            if not flat:
                # Match RQ's handling of queue entries whose job expired.
                p.multi()
                p.lpop(q.key)
                p.execute()
                return None
            job.restore(dict(zip(flat[::2], flat[1::2])))
            if job.get_status(refresh=False) in (
                JobStatus.CANCELED, JobStatus.FINISHED, JobStatus.FAILED, JobStatus.STOPPED
            ):
                p.multi()
                p.lpop(q.key)
                p.execute()
                return None
            if job.origin != q.name or job.get_status(refresh=False) != JobStatus.QUEUED:
                raise RuntimeError("Queue item does not match its job state")
            enforce_group_job_timeout(job, self.group_job_timeout)
            if self._stop_requested:
                return None
            ttl = self.get_heartbeat_ttl(job)
            p.multi()
            p.lpop(q.key)
            p.set(slot, token, ex=self.group_lease_ttl)
            execution = Execution.create(job, ttl, pipeline=p)
            self.set_current_job_id(job.id, pipeline=p)
            self.set_current_job_working_time(0, pipeline=p)
            self.heartbeat(ttl, pipeline=p)
            job.prepare_for_execution(self.name, pipeline=p)
            # RQ warm shutdown now waits for this job. Never issue another
            # pop after a network error until we know whether EXEC committed.
            self.set_state(WorkerStatus.BUSY, pipeline=p)
            try:
                p.execute()
            except (WatchError, ConnectionError, TimeoutError):
                # A conflicting write or a lost reply can both surface as a
                # WatchError. The unique token is a durable commit witness.
                # A failed read propagates to RQ for normal worker recovery.
                if self.connection.get(slot) != token.encode():
                    self._state = WorkerStatus.IDLE
                    return None
        self._active_group_lease_token = token
        self.execution = execution
        job.redis_server_version = self.redis_server_version
        job._inline_batch = True
        self.reorder_queues(reference_queue=q)
        self.log.info("%s: %s", q.name, job.id)
        return job, q

    def dequeue_job_and_maintain_ttl(self, timeout, max_idle_time=None):
        start = time.monotonic()
        if self.get_state() != WorkerStatus.IDLE:
            self.set_state(WorkerStatus.IDLE)
        self.get_redis_server_version()
        last_pulse = start
        attempts = 0
        while not self._stop_requested:
            current = time.monotonic()
            if current - last_pulse >= min(30, self.group_lease_ttl / 4):
                self.heartbeat()
                last_pulse = current
            if self.should_run_maintenance_tasks:
                self.run_maintenance_tasks()
            if self._stop_requested:
                return None
            attempts += 1
            claim = time.monotonic()
            try:
                found = self._take()
            except (ConnectionError, TimeoutError, WatchError):
                # Only retry reads before the transaction. A failed read of
                # the commit witness leaves us BUSY. In that case let RQ exit
                # and recover the registered execution, never pop another.
                if self.get_state() != WorkerStatus.IDLE:
                    raise
                self.log.warning("Dispatch read interrupted, retrying while idle")
                found = None
            if found:
                claim_end = time.monotonic()
                self.log.info(json.dumps(dict(
                    event="worker_dispatch", attempts=attempts,
                    claim_ms=round((claim_end - claim) * 1000, 2),
                    maintenance_ms=round(self._maintenance_ms, 2),
                )))
                self._maintenance_ms = 0.0
                return found
            if timeout is None or (max_idle_time is not None and time.monotonic() - start >= max_idle_time):
                return None
            time.sleep(self.group_gate_poll_interval)
        return None

    def prepare_execution(self, job):
        if not getattr(job, "_inline_batch", False):
            return super().prepare_execution(job)
        if self.execution is None or self.execution.job_id != job.id:
            raise RuntimeError("Job is missing its registered execution")
        return self.execution

    def prepare_job_execution(self, job, remove_from_intermediate_queue=False):
        if not getattr(job, "_inline_batch", False):
            return super().prepare_job_execution(job, remove_from_intermediate_queue)
        # RQ already prepared this job in the claim transaction. redis-py
        # resets its pool after fork. Use the normal task timeout in this
        # child rather than the supervisor's long blocking dequeue timeout.
        if self.is_horse:
            job.connection.connection_pool.connection_kwargs["socket_timeout"] = 20
        self.procline(f"Processing {job.func_name} from {job.origin} since {time.time()}")

    def set_current_job_working_time(self, current_job_working_time, pipeline=None):
        # monitor_work_horse resets this right after wait4. Coalesce it with
        # the IDLE transition below. Nonzero monitoring updates stay live.
        if (current_job_working_time == 0 and pipeline is None
                and self._active_group_lease_token and not self.is_horse):
            self.current_job_working_time = 0
            return
        return super().set_current_job_working_time(current_job_working_time, pipeline)

    def set_state(self, state, pipeline=None):
        token = self._active_group_lease_token
        if state != WorkerStatus.IDLE or pipeline is not None or not token or self.is_horse:
            return super().set_state(state, pipeline=pipeline)
        # Called by RQ only after the job process has exited. On exception
        # RecoveringWorker.execute_job still releases this exact token.
        with self.connection.pipeline() as p:
            super().set_current_job_working_time(0, pipeline=p)
            super().set_state(state, pipeline=p)
            super().heartbeat(pipeline=p)
            p.eval(RELEASE_LEASE_SCRIPT, 1, self.group_lease_key, token)
            p.execute()
        self._active_group_lease_token = None
        self.execution = None
        self._next_pulse = time.monotonic() + 1.0
