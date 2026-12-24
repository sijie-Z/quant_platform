"""WP-2: Web API security hardening regressions.

Covers:
- token-less Host checks ignore QUANT_ALLOWED_HOSTS (reverse-proxy bypass) in
  the request guard, early auth, rate-limit exemption and WebSocket handshake;
- CORS reuses the normalized QUANT_ALLOWED_ORIGINS parser while keeping the
  local dev defaults;
- /api/trading/order and /api/trading/start validate their bodies (422) and
  never accept a client-supplied ``mode="live"`` (server env decides);
- sweep override keys cannot start with ``_`` (e.g. ``__class__``) and
  overridden configs are validated with ``validate_config``;
- /api/parallel/sweep enforces the research holdout guard (including
  data-window overrides in ``base_overrides``/``param_grid``).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from quant_platform.api import routes
from quant_platform.api.schemas import (
    ParallelSweepRequest,
    TradingStartRequest,
)
from quant_platform.app import (
    _cors_allow_origins,
    _quick_authorized,
    _serialize_origin,
    RequestGuardMiddleware,
    create_app,
)
from quant_platform.utils.config import load_config

REMOTE = ("203.0.113.9", 50000)
LOCAL = ("127.0.0.1", 50000)


# ---------------------------------------------------------------------------
# Raw ASGI helpers
# ---------------------------------------------------------------------------


def _http_scope(
    path="/api/config",
    *,
    host="127.0.0.1:8000",
    method="GET",
    client=LOCAL,
    headers=(),
):
    raw = [(b"host", host.encode("latin-1"))] if host is not None else []
    raw.extend(
        (name.encode("latin-1"), value.encode("latin-1"))
        for name, value in headers
    )
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": raw,
        "client": client,
        "server": ("127.0.0.1", 8000),
    }


async def _drive_http(app, scope):
    sent = {"status": None, "body": b"", "headers": {}}
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            sent["status"] = message["status"]
            sent["headers"] = {
                name.decode("latin-1").lower(): value.decode("latin-1")
                for name, value in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            sent["body"] += message.get("body", b"")

    await app(scope, receive, send)
    return sent


async def _drive_ws(app, *, host):
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "scheme": "ws",
        "path": "/api/ws",
        "raw_path": b"/api/ws",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", host.encode("latin-1"))],
        "client": LOCAL,
        "server": ("127.0.0.1", 8000),
        "subprotocols": [],
    }
    sent = {"close_code": None, "accepted": False}
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "websocket.connect"}
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(message):
        if message["type"] == "websocket.close":
            sent["close_code"] = message.get("code")
        elif message["type"] == "websocket.accept":
            sent["accepted"] = True

    await app(scope, receive, send)
    return sent


@pytest.fixture
def tokenless_app(monkeypatch):
    monkeypatch.delenv("QUANT_API_TOKEN", raising=False)
    monkeypatch.delenv("QUANT_ALLOWED_HOSTS", raising=False)
    return create_app(serve_frontend=False)


@pytest.fixture
def api_client():
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Token-less Host checks must ignore QUANT_ALLOWED_HOSTS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("allowed", ["only.example,*.corp.example", "*"])
def test_reverse_proxy_allowlist_does_not_bypass_tokenless_host_check(
    monkeypatch, tokenless_app, allowed,
):
    monkeypatch.setenv("QUANT_ALLOWED_HOSTS", allowed)
    for host in ("only.example:8000", "desk.corp.example", "attacker.example"):
        sent = asyncio.run(_drive_http(
            tokenless_app, _http_scope(host=host, client=LOCAL),
        ))
        assert sent["status"] == 403, host
        assert b"default_config" not in sent["body"]


def test_tokenless_quick_auth_requires_loopback_peer_and_host(monkeypatch):
    monkeypatch.delenv("QUANT_API_TOKEN", raising=False)
    monkeypatch.setenv("QUANT_ALLOWED_HOSTS", "proxy.example")

    # Allowlisted reverse-proxy host must not satisfy early auth without a
    # token, even from a loopback peer.
    assert _quick_authorized(_http_scope(host="proxy.example:8000")) is False
    # Both ends loopback is the only way through.
    assert _quick_authorized(_http_scope(host="localhost:8000")) is True
    assert _quick_authorized(_http_scope(host="127.0.0.1:8000")) is True
    assert _quick_authorized(
        _http_scope(host="localhost:8000", client=REMOTE),
    ) is False


def test_rate_limit_exemption_ignores_allowlist_without_token(monkeypatch):
    monkeypatch.delenv("QUANT_API_TOKEN", raising=False)
    monkeypatch.setenv("QUANT_ALLOWED_HOSTS", "proxy.example")
    guard = RequestGuardMiddleware(app=None)
    scope = _http_scope(
        path="/api/analysis/ic-decay",
        host="proxy.example:8000",
        client=LOCAL,
    )
    results = [
        guard._rate_limited(scope, "/api/analysis/ic-decay")[0]
        for _ in range(25)
    ]
    assert results[-1] is True, "allowlisted host must not bypass rate limiting"


def test_tokenless_websocket_ignores_allowlist_host(monkeypatch, tokenless_app):
    monkeypatch.setenv("QUANT_ALLOWED_HOSTS", "proxy.example")
    outcome = asyncio.run(_drive_ws(tokenless_app, host="proxy.example:8000"))
    assert outcome["accepted"] is False
    assert outcome["close_code"] == 1008

    ok = asyncio.run(_drive_ws(tokenless_app, host="localhost:8000"))
    assert ok["accepted"] is True


# ---------------------------------------------------------------------------
# 2. CORS allowlist reuses QUANT_ALLOWED_ORIGINS normalization
# ---------------------------------------------------------------------------


def test_cors_reuses_normalized_allowed_origins(monkeypatch):
    monkeypatch.delenv("QUANT_API_TOKEN", raising=False)
    monkeypatch.setenv(
        "QUANT_ALLOWED_ORIGINS",
        " https://UI.Example.COM:443/ , http://dev-box:8080, "
        "http://[::1]:5173, * , nonsense, https://x.example:99999 ",
    )
    allowed = _cors_allow_origins()
    assert allowed == [
        "http://127.0.0.1:5173",
        "http://[::1]:5173",
        "http://dev-box:8080",
        "http://localhost:5173",
        "https://ui.example.com",
    ]

    client = TestClient(create_app(serve_frontend=False))
    for origin in ("https://ui.example.com", "http://dev-box:8080", "http://localhost:5173"):
        resp = client.options(
            "/api/run",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        assert resp.status_code in (200, 204), origin
        assert resp.headers.get("access-control-allow-origin") == origin

    bad = client.options(
        "/api/run",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in bad.headers


def test_cors_origin_serialization_handles_default_ports_and_ipv6():
    assert _serialize_origin(("https", "app.example.com", 443)) == "https://app.example.com"
    assert _serialize_origin(("http", "app.example.com", 80)) == "http://app.example.com"
    assert _serialize_origin(("http", "app.example.com", 8080)) == "http://app.example.com:8080"
    assert _serialize_origin(("http", "::1", 5173)) == "http://[::1]:5173"
    assert _serialize_origin(("http", "::1", 80)) == "http://[::1]"


# ---------------------------------------------------------------------------
# 3. Trading order / start request validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"code": "600519", "side": "buy", "quantity": 0, "price": 10},
        {"code": "600519", "side": "buy", "quantity": -100, "price": 10},
        {"code": "600519", "side": "buy", "quantity": 100, "price": 0},
        {"code": "600519", "side": "buy", "quantity": 100, "price": -1},
        {"code": "600519", "side": "hold", "quantity": 100, "price": 10},
        {"code": "600519", "side": "buy", "quantity": True, "price": 10},
        {"code": "600519", "side": "buy", "quantity": 100},
    ],
)
def test_trading_order_rejects_invalid_params_with_422(api_client, payload):
    resp = api_client.post("/api/trading/order", json=payload)
    assert resp.status_code == 422, resp.text


def test_trading_order_valid_request_and_defaults(api_client, monkeypatch):
    calls: list[dict] = []

    class RunningEngine:
        _running = True

        def manual_order(self, **kwargs):
            calls.append(kwargs)
            return {"order_id": "o1", "status": "filled"}

    monkeypatch.setattr(routes, "_live_engine", RunningEngine())

    resp = api_client.post("/api/trading/order", json={
        "code": "600519", "side": "sell", "quantity": 200, "price": 12.5,
    })
    assert resp.status_code == 200, resp.text
    assert calls[-1] == {
        "code": "600519", "side": "sell", "quantity": 200, "price": 12.5,
    }

    # Old clients that omit side/quantity keep the previous defaults.
    resp = api_client.post("/api/trading/order", json={"code": "600519", "price": 10})
    assert resp.status_code == 200, resp.text
    assert calls[-1]["side"] == "buy"
    assert calls[-1]["quantity"] == 100


def test_trading_order_direct_dict_call_keeps_engine_check(monkeypatch):
    class StoppedEngine:
        _running = False

    monkeypatch.setattr(routes, "_live_engine", StoppedEngine())
    with pytest.raises(HTTPException) as exc:
        routes.trading_manual_order({"code": "600519"})
    assert exc.value.status_code == 400


@pytest.mark.parametrize(
    "payload",
    [
        {"broker": "qmt", "mode": "live"},
        {"broker": "qmt", "mode": "LIVE"},
        {"broker": "simulated", "mode": " live "},
        {"mode": "live"},
    ],
)
def test_trading_start_refuses_client_live_mode(api_client, payload):
    resp = api_client.post("/api/trading/start", json=payload)
    assert resp.status_code == 422, resp.text
    detail = str(resp.json()["detail"])
    assert "mode" in detail
    assert "server-side" in detail or "QUANT_QMT_MODE" in detail


@pytest.mark.parametrize(
    "payload",
    [
        {"broker": "simulated", "initial_cash": 0},
        {"broker": "simulated", "initial_cash": -100},
        {"broker": "simulated", "n_stocks": 0},
        {"broker": "simulated", "n_stocks": -1},
        {"broker": "simulated", "initial_cash": True},
    ],
)
def test_trading_start_rejects_invalid_sizing(api_client, payload):
    resp = api_client.post("/api/trading/start", json=payload)
    assert resp.status_code == 422, resp.text


def test_qmt_mode_is_decided_by_server_env_only(monkeypatch):
    monkeypatch.delenv("QUANT_QMT_MODE", raising=False)
    monkeypatch.delenv("QMT_MODE", raising=False)
    assert routes._server_qmt_mode() == "sim"

    monkeypatch.setenv("QUANT_QMT_MODE", "live")
    assert routes._server_qmt_mode() == "live"

    monkeypatch.setenv("QUANT_QMT_MODE", "bogus")
    with pytest.raises(HTTPException) as exc:
        routes._server_qmt_mode()
    assert exc.value.status_code == 500


def test_trading_start_passes_server_mode_to_qmt_broker(api_client, monkeypatch):
    seen: dict = {}

    class FakeQMTBroker:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    class FakeEngine:
        def __init__(self, **kwargs):
            self._running = False
            seen["engine_broker"] = kwargs["broker"]

        def set_universe(self, codes):
            pass

        def start(self):
            self._running = True

    import quant_platform.trading.broker as broker_module
    import quant_platform.trading.engine as engine_module

    monkeypatch.setenv("QUANT_QMT_MODE", "live")
    monkeypatch.delenv("QMT_PASSWORD", raising=False)
    monkeypatch.setenv("QMT_SERVER", "127.0.0.1:58610")
    monkeypatch.setattr(routes, "_live_engine", None)
    monkeypatch.setattr(
        routes, "_get_rt_market",
        lambda: (_ for _ in ()).throw(RuntimeError("no network in tests")),
    )
    monkeypatch.setattr(broker_module, "QMTBroker", FakeQMTBroker)
    monkeypatch.setattr(engine_module, "LiveTradingEngine", FakeEngine)
    old_state = (routes._core_sm, routes._core_audit, routes._core_risk)
    try:
        # A body asking for mode="sim" cannot downgrade the server-side live
        # configuration, and the server env (not the body) reaches the broker.
        resp = api_client.post(
            "/api/trading/start", json={"broker": "qmt", "mode": "sim"},
        )
        assert resp.status_code == 200, resp.text
        assert seen["mode"] == "live"
        assert seen["server"] == "127.0.0.1:58610"
    finally:
        routes._live_engine = None
        routes._core_sm, routes._core_audit, routes._core_risk = old_state


def test_trading_start_schema_keeps_extra_fields_for_route_checks():
    model = TradingStartRequest(broker="qmt", password="p", server="s")
    dumped = model.model_dump()
    assert dumped["password"] == "p"
    assert dumped["server"] == "s"
    assert model.mode is None


# ---------------------------------------------------------------------------
# 4. Sweep override key hardening (__class__ injection) + config validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "__class__",
        "__dict__",
        "__globals__",
        "_private",
        "portfolio.__class__",
        "portfolio._private",
        "1bad",
    ],
)
def test_sweep_override_keys_reject_underscore_or_digit_prefix(key):
    with pytest.raises(ValidationError):
        ParallelSweepRequest(param_grid={key: [1]})
    with pytest.raises(ValidationError):
        ParallelSweepRequest(
            param_grid={"n_stocks": [100]}, base_overrides={key: 1},
        )


def test_parallel_sweep_rejects_class_injection_over_http(api_client):
    resp = api_client.post(
        "/api/parallel/sweep", json={"param_grid": {"__class__": ["x"]}},
    )
    assert resp.status_code == 422, resp.text
    assert "__class__" in resp.text


def test_apply_config_overrides_validates_the_result():
    from quant_platform.backtest.distributed import _apply_config_overrides
    from quant_platform.config.schema import Config
    from quant_platform.utils.config import ConfigValidationError

    with pytest.raises(ConfigValidationError):
        _apply_config_overrides(Config(), {"portfolio.optimizer": "evil"})
    with pytest.raises(ConfigValidationError):
        _apply_config_overrides(Config(), {"universe.n_stocks": 0})
    with pytest.raises(ConfigValidationError):
        _apply_config_overrides(Config(), {"backtest.initial_capital": -1.0})

    config = Config()
    assert _apply_config_overrides(config, {"n_stocks": 120}) is config
    assert config.universe.n_stocks == 120


# ---------------------------------------------------------------------------
# 5. /api/parallel/sweep research holdout guard
# ---------------------------------------------------------------------------


def _raw_config(start="", end="", data_window=("2021-01-01", "2025-12-31")):
    return {
        "data": {"start_date": data_window[0], "end_date": data_window[1]},
        "research": {"holdout": {"start_date": start, "end_date": end}},
    }


def _parallel_request(**extra):
    body = {"param_grid": {"n_stocks": [50]}}
    body.update(extra)
    return body


@pytest.fixture
def parallel_sweep_spy(monkeypatch):
    from quant_platform.backtest.distributed import (
        ParallelBacktester,
        SweepResult,
    )

    calls: list[dict] = []

    def fake_run_sweep(self, **kwargs):
        calls.append(kwargs)
        return SweepResult()

    monkeypatch.setattr(ParallelBacktester, "run_sweep", fake_run_sweep)
    return calls


def test_parallel_sweep_overlapping_holdout_is_422(
    api_client, monkeypatch, parallel_sweep_spy,
):
    config = load_config(raw=_raw_config(
        "2024-07-01", "2024-12-31",
        data_window=("2021-01-01", "2024-07-01"),
    ))
    monkeypatch.setattr(routes, "load_config", lambda _path=None: config)

    resp = api_client.post("/api/parallel/sweep", json=_parallel_request())

    assert resp.status_code == 422, resp.text
    detail = resp.json()["detail"]
    assert "holdout" in detail
    assert "disable the holdout" in detail
    assert parallel_sweep_spy == []


def test_parallel_sweep_base_override_onto_holdout_is_422(
    api_client, monkeypatch, parallel_sweep_spy,
):
    """A data.end_date override must not move the window onto the holdout."""
    config = load_config(raw=_raw_config(
        "2024-07-01", "2024-12-31",
        data_window=("2021-01-01", "2024-06-30"),
    ))
    monkeypatch.setattr(routes, "load_config", lambda _path=None: config)

    resp = api_client.post(
        "/api/parallel/sweep",
        json=_parallel_request(base_overrides={"data.end_date": "2024-08-01"}),
    )

    assert resp.status_code == 422, resp.text
    assert "holdout" in resp.json()["detail"]
    assert parallel_sweep_spy == []


def test_parallel_sweep_grid_override_onto_holdout_is_422(
    api_client, monkeypatch, parallel_sweep_spy,
):
    config = load_config(raw=_raw_config(
        "2024-07-01", "2024-12-31",
        data_window=("2021-01-01", "2024-06-30"),
    ))
    monkeypatch.setattr(routes, "load_config", lambda _path=None: config)

    resp = api_client.post(
        "/api/parallel/sweep",
        json=_parallel_request(param_grid={
            "n_stocks": [50],
            "data.end_date": ["2024-06-30", "2024-09-01"],
        }),
    )

    assert resp.status_code == 422, resp.text
    assert "holdout" in resp.json()["detail"]
    assert parallel_sweep_spy == []


def test_parallel_sweep_non_overlapping_holdout_still_runs(
    api_client, monkeypatch, parallel_sweep_spy,
):
    config = load_config(raw=_raw_config(
        "2024-07-01", "2024-12-31",
        data_window=("2021-01-01", "2024-06-30"),
    ))
    monkeypatch.setattr(routes, "load_config", lambda _path=None: config)

    resp = api_client.post("/api/parallel/sweep", json=_parallel_request())

    assert resp.status_code == 200, resp.text
    assert len(parallel_sweep_spy) == 1


def test_parallel_sweep_disabled_holdout_behaves_as_before(
    api_client, monkeypatch, parallel_sweep_spy,
):
    config = load_config(raw=_raw_config("", ""))
    monkeypatch.setattr(routes, "load_config", lambda _path=None: config)

    resp = api_client.post("/api/parallel/sweep", json=_parallel_request())

    assert resp.status_code == 200, resp.text
    assert len(parallel_sweep_spy) == 1


def test_parallel_sweep_invalid_holdout_config_is_422(
    api_client, monkeypatch, parallel_sweep_spy,
):
    def broken_loader(_path=None):
        raise ValueError(
            "holdout start_date must be strictly before end_date",
        )

    monkeypatch.setattr(routes, "load_config", broken_loader)

    resp = api_client.post("/api/parallel/sweep", json=_parallel_request())

    assert resp.status_code == 422, resp.text
    assert "strictly before" in resp.json()["detail"]
    assert parallel_sweep_spy == []


def test_parallel_sweep_holdout_without_data_window_is_422(
    api_client, monkeypatch, parallel_sweep_spy,
):
    config = SimpleNamespace(
        data=None,
        research=SimpleNamespace(
            holdout=SimpleNamespace(
                start_date="2024-01-01", end_date="2024-12-31",
            ),
        ),
    )
    monkeypatch.setattr(routes, "load_config", lambda _path=None: config)

    resp = api_client.post("/api/parallel/sweep", json=_parallel_request())

    assert resp.status_code == 422, resp.text
    assert "data window" in resp.json()["detail"]
    assert parallel_sweep_spy == []
