"""WebSocket real-time quotes sub-router.

Extracted from ``api/routes.py`` (WP-6). Enforces safe HTTP semantics:
``GET /ws-quotes`` and ``GET /ws-quotes/{code}`` never start background
provider threads implicitly; callers must explicitly invoke
``POST /api/ws-quotes/start`` first.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from quant_platform.api.schemas import (
    RealtimeQuoteResponse,
    WebSocketStatsResponse,
)

router = APIRouter()


def _provider():
    from quant_platform.api import routes as api_routes

    return api_routes._get_ws_provider()


@router.get("/ws-quotes/start", include_in_schema=False)
def ws_quotes_start_get():
    """State-changing endpoint: GET is rejected so a link/img cannot start it."""
    raise HTTPException(
        status_code=405,
        detail="Use POST /api/ws-quotes/start",
        headers={"Allow": "POST"},
    )


@router.post("/ws-quotes/start")
def ws_quotes_start():
    """Start WebSocket quote provider."""
    provider = _provider()
    provider.start()
    return {"status": "started", **provider.stats}


@router.get("/ws-quotes/stop", include_in_schema=False)
def ws_quotes_stop_get():
    """State-changing endpoint: GET is rejected."""
    raise HTTPException(
        status_code=405,
        detail="Use POST /api/ws-quotes/stop",
        headers={"Allow": "POST"},
    )


@router.post("/ws-quotes/stop")
def ws_quotes_stop():
    """Stop WebSocket quote provider."""
    provider = _provider()
    provider.stop()
    return {"status": "stopped", **provider.stats}


@router.get("/ws-quotes/stats", response_model=WebSocketStatsResponse)
async def ws_quotes_stats():
    """Get WebSocket provider statistics."""
    provider = _provider()
    stats = provider.stats
    return WebSocketStatsResponse(**stats)


@router.get("/ws-quotes/{code}", response_model=RealtimeQuoteResponse)
async def ws_quote_by_code(code: str):
    """Get real-time quote for a single stock (read-only; never starts provider)."""
    provider = _provider()
    if not provider.is_connected:
        raise HTTPException(
            status_code=503,
            detail="Quote provider is not started; call POST /api/ws-quotes/start first",
            headers={"Retry-After": "1"},
        )
    quote = provider.get_quote(code)
    if not quote:
        raise HTTPException(404, f"No quote for {code}")
    return RealtimeQuoteResponse(**quote.to_dict())


@router.get("/ws-quotes", response_model=list[RealtimeQuoteResponse])
async def ws_all_quotes():
    """Get all cached real-time quotes (read-only; never starts provider)."""
    provider = _provider()
    if not provider.is_connected:
        raise HTTPException(
            status_code=503,
            detail="Quote provider is not started; call POST /api/ws-quotes/start first",
            headers={"Retry-After": "1"},
        )
    quotes = provider.get_all_quotes()
    return [RealtimeQuoteResponse(**q.to_dict()) for q in quotes.values()]
