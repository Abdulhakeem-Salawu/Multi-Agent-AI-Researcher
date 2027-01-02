from __future__ import annotations

import hmac
import logging
import os
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
# HTTPX INFO logs include full request URLs. Modal continuation URLs carry
# short-lived signed attempt tokens in the query string, so never log them.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("course-qwen-gateway")

app = FastAPI(
    title="LangChain Academy Qwen Gateway",
    description="OpenAI-compatible proxy from Cloud Run to the private Modal Qwen vLLM endpoint.",
    version="1.0.0",
)

CONNECT_TIMEOUT = float(os.getenv("UPSTREAM_CONNECT_TIMEOUT_SECONDS", "20"))
REQUEST_TIMEOUT = float(os.getenv("UPSTREAM_REQUEST_TIMEOUT_SECONDS", "840"))
MODEL_ALIAS = os.getenv("COURSE_MODEL_ALIAS", "gpt-5.5")
ALLOWED_MODELS = {MODEL_ALIAS, "axteam/Qwen3.5-4B-AWQ-4bit"}


def _setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise HTTPException(status_code=503, detail=f"Gateway is missing required configuration: {name}.")
    return value


def _verify_key(authorization: str) -> None:
    expected = _setting("COURSE_GATEWAY_API_KEY")
    supplied = authorization.removeprefix("Bearer ").strip()
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def _upstream_headers() -> dict[str, str]:
    return {
        "Modal-Key": _setting("MODAL_PROXY_TOKEN_ID"),
        "Modal-Secret": _setting("MODAL_PROXY_TOKEN_SECRET"),
        "Accept": "application/json",
        "Content-Type": "application/json",
    }


def _upstream_url(path: str) -> str:
    base = _setting("MODAL_QWEN_API_URL").rstrip("/")
    return f"{base}/{path.lstrip('/')}"


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "course-qwen-openai-gateway",
        "model": MODEL_ALIAS,
        "upstream": "modal",
    }


@app.get("/v1/models")
def list_models(authorization: str = Header(default="")) -> dict[str, Any]:
    _verify_key(authorization)
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ALIAS,
                "object": "model",
                "created": 0,
                "owned_by": "qwen",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    authorization: str = Header(default=""),
) -> JSONResponse:
    _verify_key(authorization)
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
    if payload.get("stream"):
        raise HTTPException(
            status_code=400,
            detail="Streaming is not enabled by this course gateway. Use non-streaming model calls.",
        )

    requested_model = payload.get("model")
    if requested_model not in ALLOWED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model. Use {MODEL_ALIAS}.",
        )

    # The course calls its model gpt-5.5. The Modal worker maps that alias
    # to the actual Qwen checkpoint before passing the request to vLLM.
    payload["model"] = MODEL_ALIAS

    timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=CONNECT_TIMEOUT)
    upstream_url = _upstream_url("/v1/chat/completions")
    upstream_headers = _upstream_headers()
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            response = await client.post(
                upstream_url,
                headers=upstream_headers,
                json=payload,
            )

            # Modal returns 303 See Other after 150 seconds for long-running
            # Web Function requests. The Location URL resumes/retrieves that
            # request. Follow it explicitly because HTTPX does not follow
            # redirects by default, and only forward Modal proxy credentials
            # when the redirect remains on the configured Modal host.
            redirect_count = 0
            origin = urlsplit(upstream_url)
            while response.status_code == 303:
                if redirect_count >= 20:
                    raise HTTPException(
                        status_code=502,
                        detail="The inference service exceeded Modal's continuation redirect limit.",
                    )
                location = response.headers.get("location")
                if not location:
                    raise HTTPException(
                        status_code=502,
                        detail="The inference service returned a continuation redirect without a Location header.",
                    )

                next_url = urljoin(str(response.url), location)
                target = urlsplit(next_url)
                if (
                    target.scheme != "https"
                    or target.hostname != origin.hostname
                    or target.port not in (None, 443)
                    or target.username is not None
                    or target.password is not None
                ):
                    logger.error(
                        "Refusing a Modal continuation redirect outside the configured host."
                    )
                    raise HTTPException(
                        status_code=502,
                        detail="The inference service returned an untrusted continuation URL.",
                    )

                response = await client.get(next_url, headers=upstream_headers)
                redirect_count += 1

            if redirect_count:
                logger.info("Completed Modal inference after %d continuation redirect(s).", redirect_count)
    except httpx.TimeoutException as exc:
        logger.warning("Modal inference request timed out.")
        raise HTTPException(
            status_code=504,
            detail="The Qwen inference request timed out. Check the Modal worker and retry.",
        ) from exc
    except httpx.HTTPError as exc:
        logger.exception("Could not reach Modal inference service.")
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach the Modal inference service ({type(exc).__name__}).",
        ) from exc

    if response.is_error:
        # Modal's proxy edge returns a short authentication error body for 401s.
        # Log that status for troubleshooting, without logging prompts or headers.
        if response.status_code in (401, 403):
            logger.warning(
                "Modal proxy authentication failed with HTTP %s: %s",
                response.status_code,
                response.text[:300],
            )
        return JSONResponse(
            status_code=response.status_code,
            content={
                "error": {
                    "message": "The upstream Qwen inference service rejected the request.",
                    "type": "upstream_error",
                    "upstream_status": response.status_code,
                }
            },
        )

    try:
        result = response.json()
    except ValueError as exc:
        logger.error("Modal returned a non-JSON chat completion.")
        raise HTTPException(status_code=502, detail="The inference service returned invalid JSON.") from exc

    if isinstance(result, dict):
        result["model"] = MODEL_ALIAS
    return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "LangChain Academy Qwen gateway", "health": "/health", "api": "/v1"}
