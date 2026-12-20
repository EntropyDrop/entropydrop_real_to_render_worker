import json
import pytest
import requests
import tasks
from provider import RealToRenderProvider
from test_provider import RecordingSession
from test_tasks import retry_flow, MODEL_VERSION, PIPELINE_PAYLOAD


@pytest.mark.parametrize('seed', [0, 42, 43, 4294967295])
def test_seed_round_trip(seed):
    p = tasks.SkinPipelineParams.from_payload({**PIPELINE_PAYLOAD, 'seed': seed})
    assert p.seed == seed and p.to_payload()['seed'] == seed
    assert tasks.resolve_task_pipeline(
        MODEL_VERSION, MODEL_VERSION, p.to_payload(), json.dumps(p.to_payload())
    )[1] == p


@pytest.mark.parametrize('seed', [-1, 4294967296, True, False, 1.2, '42', {}, []])
def test_invalid_seed_rejected(seed):
    with pytest.raises(ValueError):
        tasks.SkinPipelineParams.from_payload({**PIPELINE_PAYLOAD, 'seed': seed})


@pytest.mark.parametrize('seed', [None, 0, 43, 4294967295])
def test_http_submission_seed(seed):
    session = RecordingSession()
    p = RealToRenderProvider('http://local', 'test', 'model', 5, 20, 30, session=session)
    p.submit(['source'], 'prompt', '1:1', '1K', seed=seed)
    data = session.calls[0][2]['json']
    assert (data['seed'] == seed if seed is not None else 'seed' not in data)


@pytest.mark.parametrize('seed', [-1, 4294967296, True, 1.1, '42'])
def test_invalid_http_seed_does_not_send(seed):
    session = RecordingSession()
    p = RealToRenderProvider('http://local', 'test', 'model', 5, 20, 30, session=session)
    with pytest.raises(ValueError):
        p.submit(['source'], 'prompt', '1:1', '1K', seed=seed)
    assert session.calls == []


@pytest.mark.parametrize('persisted,requested,expected', [(None, 123, None), (123, None, 123), (0, 0, 0)])
def test_rolling_upgrade_keeps_frozen_seed(persisted, requested, expected):
    old = {**PIPELINE_PAYLOAD, **({'seed': persisted} if persisted is not None else {})}
    new = {**PIPELINE_PAYLOAD, **({'seed': requested} if requested is not None else {})}
    v, p = tasks.resolve_task_pipeline(MODEL_VERSION, MODEL_VERSION, new, json.dumps(old))
    assert p.seed == expected


def test_different_explicit_seed_rejected():
    with pytest.raises(ValueError, match='changed'):
        tasks.resolve_task_pipeline(
            MODEL_VERSION,
            MODEL_VERSION,
            {**PIPELINE_PAYLOAD, 'seed': 1},
            json.dumps({**PIPELINE_PAYLOAD, 'seed': 0}),
        )


@pytest.mark.parametrize('seed', [0, 123456])
def test_seed_survives_submit_retry_and_resume(retry_flow, monkeypatch, seed):
    flow = retry_flow
    calls = []
    factory = tasks.provider_client

    def provider(model):
        obj = factory(model)
        original = obj.submit

        def submit(**kwargs):
            calls.append(kwargs)
            return original(**kwargs)

        obj.submit = submit
        return obj

    monkeypatch.setattr(tasks, 'provider_client', provider)

    def clear_error_on_second_attempt(f, kwargs):
        if f.submissions == 2:
            f.submit_error = None

    flow.submit_error = requests.ReadTimeout('submit transient timeout')
    flow.on_submit = clear_error_on_second_attempt

    tasks.submit_real_to_render(
        'retry-flow',
        True,
        'uploads/source.png',
        'image/png',
        'high_',
        MODEL_VERSION,
        {**PIPELINE_PAYLOAD, 'seed': seed},
    )
    assert json.loads(flow.state['pipeline_json'])['seed'] == seed
    assert len(calls) == 2 and all(call['seed'] == seed for call in calls)
    assert flow.state['terminal_status'] == 'completed'
    assert flow.state['provider_node'] == 'default'

    # Simulate an older backend recovery request that omits seed for an active
    # task (reset terminal/intermediate state to represent an accepted mid-flight job).
    flow.state.pop('terminal_status', None)
    flow.state.pop('intermediate_key', None)
    flow.state['recovery_phase'] = ''
    tasks.resume_real_to_render(
        'retry-flow',
        True,
        'uploads/source.png',
        'image/png',
        'high_',
        flow.state['provider_task_id'],
        MODEL_VERSION,
        PIPELINE_PAYLOAD,
    )
    assert len(calls) == 2 and json.loads(flow.state['pipeline_json'])['seed'] == seed
    assert flow.state['terminal_status'] == 'completed'
    assert flow.state['provider_node'] == 'default'
