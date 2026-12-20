# EntropyDrop Real-to-Render Worker (sample)

This is an isolated worker for stage 1 of the image-to-skin pipeline. It does
not import or copy `SkingDataset/DDJ_real2render`.

## Default queue mode

```text
entropydrop_backend
  -> [high_]queue_real_to_render (all waiting task groups stay queued here)
  -> this task-group coordinator worker (1 active task group per lease)
       wait until [high_]queue_render_to_uv is idle & acquire active-group lease
       submit provider task (at most three automatic retries)
       persist provider_task_id in Redis and report it to the backend
       poll in-group every REAL_TO_RENDER_POLL_INTERVAL_SECONDS
       upload real_to_render_intermediate/<log_id>.png
       enqueue [high_]queue_render_to_uv
       wait until stage-2 render_to_uv reaches terminal state
  -> [high_]queue_render_to_uv
  -> entropydrop_gpu_worker (publishes generation:render_to_uv:done:<log_id>)
```

The backend remains the only service allowed to update the SQL user balance.
This worker reports `failed`; the backend performs one idempotent refund and
adds a positive `CreditLog(action="refund")`.

## Failure policy

- A request has one shared budget of **three automatic retries** after the
  initial attempt, persisted in Redis across worker restarts and all phases.
- Provider `status="failed", error="generate failed"` and a render that fails
  background/shape validation trigger a new generation using the same input.
- Network failures (connection errors, timeouts, interrupted downloads, HTTP
  408/429/5xx) retry the failed operation. Status/download retries keep the
  accepted provider task; submit retries issue a new POST. The latter may incur
  another provider charge if a timed-out POST was accepted, but never charge
  the user again.
- Moderation, unknown statuses, malformed responses, invalid input, and other
  non-network errors fail immediately without retrying.
- Intermediate failures remain in progress. Only terminal failure triggers
  the existing backend's idempotent refund. The worker includes the English
  reason and "Your credits have been refunded. Please try again." in its final
  error message; the backend commits this message and the refund together.
  This behavior requires deploying only this worker.
- The 320-second provider wait is soft; polling slows to once per minute.
- The hard provider wait defaults to 1800 seconds. Result recovery continues
  for up to 5400 seconds, below the result URL's two-hour lifetime.
- Each scheduled poll RQ execution has a 320-second hard timeout, configured
  by `REAL_TO_RENDER_JOB_TIMEOUT_SECONDS`.
- Poll jobs have a bounded RQ retry as a fallback for worker/Redis interruption.
- GPU handoff uses five bounded RQ retries. The billable Provider POST itself
  still uses `retry=None`.

An interrupted worker with no known submission outcome still requires
reconciliation; a confirmed network exception uses the bounded retry policy.

## Task-group serialization and polling

Stage 1 (`real_to_render`) and Stage 2 (`render_to_uv`) execute as one task group.
Coordinators sharing a lease key serialize work. In queue mode the following rules apply.

1. Before dequeuing a new Stage-1 job, `RecoveringWorker` verifies that
   `[high_]queue_render_to_uv` has no live pending/running/retrying work and
   acquires the Redis active-group lease (`skin_generation:active_group`).
2. `submit_real_to_render` runs Stage 1 end-to-end inside the group (submit,
   poll every `REAL_TO_RENDER_POLL_INTERVAL_SECONDS`, handle up to three
   bounded retries, validate silhouette, upload intermediate), hands off to
   `[high_]queue_render_to_uv`, and waits for Stage 2 to finish before
   releasing the group for the next queued task.
3. Waiting tasks remain `queued` in `[high_]queue_real_to_render` so Pro
   priority promotion and FIFO ordering stay accurate end-to-end.

The provider result URL is downloaded immediately because it is valid for only
two hours. Legacy `poll_real_to_render` and `resume_real_to_render` entry
points run through the same task-group flow for rolling-upgrade compatibility.

## Same-device HTTP execution

To run both stages on a selected device, install the matching GPU worker's CPU
client modules on the coordinator. Use a dedicated lease per host and slot.
Use a private environment file for the provider and UV credentials.

```ini
RENDER_TO_UV_MODE=inline_http
RENDER_TO_UV_CLIENT_DIR=/srv/entropydrop_gpu_worker
SKIN_GENERATION_GROUP_LEASE_KEY=skin_generation:active_group:host-a:0
IMAGE_API_SLOT=0
DENSE_UV_HTTP_SLOT=0
DENSE_UV_HTTP_MODEL=SKING_DDJ_v131
DENSE_UV_HTTP_BASE_URL=http://127.0.0.1:8793
```

Set `DENSE_UV_HTTP_API_KEY` and `DENSE_UV_HTTP_RELEASE_SHA256` from the
trusted release configuration. Only use a private listener or trusted
tunnel. Both providers must expose readiness. On a single-device provider
without slot selection, leave `IMAGE_API_SLOT` unset. Multi-device providers
must acknowledge `X-Image-Slot` and return the actual slot at completion.
Use the same slot numbering on both services. Duplicate the coordinator for
slot 1 with both slot settings and a different lease key.

Before dequeue the coordinator checks the assigned endpoints, keeping
priority ordering on the original input queues. Each slot runs one generation,
validates and saves its intermediate, submits the same PNG bytes directly
to the assigned UV endpoint, and uploads the verified skin before taking
another job. Concurrent slots do not wait for the shared UV queue to clear.
The controller retries UV inference and storage separately from generation.
After interruption it verifies the cached PNG or retrieves it from storage.
Only an explicit generation or silhouette failure advances the provider
idempotency key. Recovery continues to poll the original provider.

Keep the upgraded queue consumer running for pre-existing jobs and repairs.
The two paths share a per-job owner and terminal receipt in Redis. Coordinate
the same result list, cancellation and completion key prefixes and state TTL
on each host. Drain a coordinator before reverting to `RENDER_TO_UV_MODE=queue`.
The integration tests use a temporary Unix-socket Redis. Set
`RENDER_TO_UV_CLIENT_DIR` to a matching checkout for the cross-worker tests.

### Optional scheduling for high-latency Redis links

On standalone Redis with RQ 2.10.0, a pinned inline worker consuming one
priority/normal pair can set `REAL_TO_RENDER_BATCH_SCHEDULING=1`.
The default is off. Other RQ versions and queue layouts use the standard
worker. This optimization keeps one job per slot. It never reserves a
second task while the first is active. A watched Redis transaction verifies
queue order and registers the pop, slot lease, execution and owner together.
A unique lease token resolves an ambiguous transaction reply. The job
process uses its own post-fork connection. Only new tasks combine state,
ownership and cancellation checks with progress updates. Retries and
unusual registry states use the existing recovery logic.

Roll out one healthy slot at a time via RQ warm shutdown. Check
`Scheduler: BatchedWorker`, the `worker_dispatch` timings, completed job
counts, priority queues and successful UV receipts before changing the
other slot. Compare successive source download start times on the same
slot. The dispatch marker now occurs after RQ registration. To revert,
unset the option and warm-restart one slot at a time. No queue migration,
model reload or provider parameter change is required.

## Generated-shape validation

Before upload and GPU handoff, the worker removes the provider image's
pure-color background and compares its foreground silhouette with
`masks/front_left_core_back_left_core.png`. The committed 1024x1024 black-on-
white mask is generated horizontally from differentiable_minecraft_renderer's
512x1024 `front_left_core` and `back_left_core` mappings. The foreground/mask
intersection divided by the mask's black-pixel count must be strictly greater
than 95%. Foreground outside the core mask, including the outer skin layer, is
not penalized. Otherwise the stage fails with `error_msg="invalid shape"` and
`failure_reason="invalid_shape"`.

Regenerate the mask from a sibling renderer checkout with:

```bash
python scripts/generate_shape_mask.py
```

## Pipeline task parameters

The versioned stage-1 inputs are:

1. `templates/template41.png` as 图2;
2. `templates/template51.png` as 图3;
3. `templates/template52.png` as 图4;
4. `prompts/real_to_render.zh-hans.txt`.

The backend owns the immutable `model_version` mapping and sends all seven
pipeline fields with every task. This worker does not map model versions to
resources. It resolves the received bare prompt and template filenames under
`PROMPTS_ROOT_DIR` and `TEMPLATES_ROOT_DIR`, then forwards the received Dense UV
checkpoint filename and DMR mappings directory to the GPU task.

Because this changes the RQ task contract, drain or pause the affected queues,
deploy the GPU worker and this worker, then deploy the backend before resuming
traffic.

## Local setup

```bash
cp .env.example .env
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
.venv/bin/python run_worker.py
```

Scale concurrency by running 2-4 worker processes/containers. Do not add a
thread pool to the FastAPI process or GPU process.

## HTTP proxy and Redis

By default, requests to `IMAGE_API_BASE_URL` are sent directly:

- `IMAGE_API_USE_PROXY=false`: provider submit and poll requests bypass the
  proxy;
- `OUTBOUND_HTTP_PROXY`: provider result-image downloads and S3 traffic use
  this proxy;
- set `IMAGE_API_USE_PROXY=true` only when provider submit and poll requests
  should also use `OUTBOUND_HTTP_PROXY`.

For a proxy listening on the Docker host:

```dotenv
OUTBOUND_HTTP_PROXY=http://host.docker.internal:9100
IMAGE_API_USE_PROXY=false
REDIS_URL=redis://:replace-me@host.docker.internal:6380/0
```

The second line is not an HTTP proxy setting. Redis uses its own TCP protocol,
so `REDIS_URL` must point to Redis directly or to a local TCP forward like the
GPU worker's `autossh -L` tunnel. On Linux Docker, add
`host.docker.internal:host-gateway` to the container if that hostname is not
already available.

When the HTTP proxy and Redis tunnel run as sidecars in the same Compose
network, use service names instead:

```dotenv
OUTBOUND_HTTP_PROXY=http://http-proxy:9100
IMAGE_API_USE_PROXY=false
REDIS_URL=redis://:replace-me@redis-tunnel:6380/0
```

Do not put credentials directly in the committed `.env.example`; inject the
real proxy URL, Redis URL, and AWS credentials through the deployment secret
store.

## Step timing logs

Each stage-1 job emits one JSON log record per significant step. The record
contains `log_id`, `step`, `duration_seconds`, and `outcome`. File-transfer
records also contain `size_mb` (1 MB = 1024 x 1024 bytes); provider poll
records contain `poll_number`,
`provider_status`, and `provider_progress`.

Logged steps are `s3_download`, `prepare_api_request`,
`provider_submit_api`, `provider_status_api`, `provider_result_download`,
`normalize_render`, `validate_shape`, `s3_upload`, and
`enqueue_render_to_uv`. The validation record includes `overlap_ratio`.
Signed URLs, credentials, prompts, and image contents are not logged.

## Polling and queue maintenance

For a low-latency local endpoint, set `REAL_TO_RENDER_POLL_INTERVAL_SECONDS=1`.
This measures the interval between request starts, including the status call
and Redis time. Each poll checks task ownership and cancellation and updates
progress and TTL in one Redis call. Slow responses never overlap. The default
remains 10 seconds. Delayed jobs and transient errors use their own backoff.

Both queue priorities are checked in a single Redis transaction before
acquiring the group lease, then checked again under the lease. The worker
runs full RQ registry maintenance at startup and every
`REAL_TO_RENDER_MAINTENANCE_INTERVAL_SECONDS` (default 300) between jobs.
Orphan recovery and scheduler checks keep the shorter interval below.

## Restart recovery

The worker checks the started registries at boot and every
`REAL_TO_RENDER_RECOVERY_INTERVAL_SECONDS`. A job is requeued only when its
recorded owner has stopped heartbeating for
`REAL_TO_RENDER_ORPHAN_GRACE_SECONDS` (or has registered its death).

Submission state is persisted before polling begins. If a recovered submit
job already has a `provider_task_id`, it resumes polling that task instead of
calling the provider submit API again.

## Backend enqueue contract

The eventual backend branch for the new model should enqueue:

```python
from rq.job import Callback

q_real_to_render.enqueue(
    "tasks.submit_real_to_render",
    args=(
        log.id,
        log.is_public,
        log.source,
        content_type,
        prefix,
        log.model_version,
        pipeline_payload,
    ),
    job_id=f"generation_{log.id}_real_to_render",
    job_timeout=60,
    retry=None,
    on_failure=Callback("tasks.real_to_render_job_failure", timeout=20),
    on_stopped=Callback("tasks.real_to_render_job_stopped", timeout=20),
)
```

The new model must use `recoverable=False`. The backend should retain the
original upload in `source`; this worker reports the normalized render in
`image_to_skin_edited_result`.

The GPU worker sample contract is:

```python
def task_render_to_uv(
    log_id: str,
    is_public: bool,
    source: str,
    content_type: str,
    model_version: str,
    dense_uv_checkpoint_file: str,
    DMR_mappings_dir: str,
): ...
```

The GPU worker joins those two relative values to its deployment-specific root
directories, loads the requested runtime lazily, and caches it for later jobs.

## License

GNU Affero General Public License v3.0. See `LICENSE`.

## Multiple provider hosts

A provider job ID is valid only at the service which accepted the generation.
Set `IMAGE_API_NODE` to a stable name for that job store. Workers sharing the
same service can share the name. Set `IMAGE_API_LEGACY_NODE` to the original
provider for submissions accepted before this setting existed. Both default
to `default` for single-host installations.

On every worker, set `IMAGE_API_PEERS` to a JSON object mapping the other
names to their `base_url` and `api_key`. Keep this configuration in a private
secret file. See `.env.example` for the shape. The new state field
`provider_node` stores the name only. A recovering worker polls the original
provider. A new submission uses the local provider. Unknown names fail closed.
Update existing coordinators before adding consumers that submit to a new
provider. Keep peer routes until all accepted jobs have finished.

Use the same Redis queue names and object storage for every host. Assign a
unique `SKIN_GENERATION_GROUP_LEASE_KEY` per independent generation slot to
allow concurrent groups. Keep a shared lease for workers that must serialize.
The Stage-2 gate, task locks, deterministic Stage-2 job IDs and high-priority
queues still apply across hosts. An intermediate is always uploaded before
handoff so workers without a local cache hit can download it.
