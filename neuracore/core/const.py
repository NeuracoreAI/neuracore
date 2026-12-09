"""Configuration constants for Neuracore client behavior."""

import os
from pathlib import Path
from urllib.parse import urlparse
from warnings import warn

API_URL = (os.getenv("NEURACORE_API_URL") or "https://api.neuracore.com/api").strip()

STANDARD_API_URLS = {
    "https://api.neuracore.com/api",
    "https://staging.api.neuracore.com/api",
    "http://localhost:8000/api",
}

if API_URL not in STANDARD_API_URLS:
    warn(f"API Base Url {API_URL} is non-standard, are you sure it is correct?")


API_URL = os.getenv("NEURACORE_API_URL", "https://api.neuracore.com/api")

# Long-lived connections (WebRTC signalling, recording notifications) are served
# by a backend service of their own, selected by this path prefix. A prefix is
# what the load balancer can route on: the organization id sits in the middle of
# the path, which it cannot match.
STREAM_API_URL = f"{API_URL}/stream"


def shared_signalling_url(api_url: str) -> str | None:
    """Return the shared signalling URL of an `https://...api.<domain>/api` URL."""
    url = urlparse(api_url.strip())
    host = url.hostname or ""
    if url.scheme != "https" or not (host.startswith("api.") or ".api." in host):
        return None
    return f"https://{host.replace('api.', 'signalling.', 1)}"


# Robots register through it, so the nearest healthy region takes them.
SIGNALLING_URL = os.getenv("NEURACORE_SIGNALLING_URL") or shared_signalling_url(API_URL)

DEFAULT_CACHE_DIR = Path.home() / ".neuracore" / "training"
DEFAULT_RECORDING_CACHE_DIR = DEFAULT_CACHE_DIR / "recording_cache"
MAX_DATA_STREAMS = 1000
MAX_INPUT_ATTEMPTS = 3

STREAMING_MINIMUM_BACKOFF_TIME_S = 0.05
STREAMING_MAXIMUM_BACKOFF_TIME_S = 5

CONFIRMATION_INPUT = {
    "yes",
    "y",
    "ok",
    "okay",
    "sure",
    "confirm",
    "agreed",
    "accept",
    "proceed",
    "go ahead",
    "yeah",
    "yep",
    "absolutely",
    "true",
    "continue",
    "do it",
}

REJECTION_INPUT = {
    "no",
    "n",
    "cancel",
    "decline",
    "disagree",
    "reject",
    "stop",
    "nope",
    "false",
    "not now",
    "abort",
    "never",
    "don't",
    "exit",
    "quit",
    "q",
}


# Disabling these can help when running tests or if you just want to run a
# local endpoint
REMOTE_RECORDING_TRIGGER_ENABLED = (
    os.getenv("NEURACORE_REMOTE_RECORDING_TRIGGER_ENABLED") or "yes"
).lower().strip() in CONFIRMATION_INPUT
PROVIDE_LIVE_DATA = (
    os.getenv("NEURACORE_PROVIDE_LIVE_DATA") or "yes"
).lower().strip() in CONFIRMATION_INPUT
CONSUME_LIVE_DATA = (
    os.getenv("NEURACORE_CONSUME_LIVE_DATA") or "yes"
).lower().strip() in CONFIRMATION_INPUT

# Server endpoint paths
PING_ENDPOINT = "/ping"
PREDICT_ENDPOINT = "/predict"
MODEL_INFO_ENDPOINT = "/model_info"
SET_CHECKPOINT_ENDPOINT = "/set_checkpoint"
