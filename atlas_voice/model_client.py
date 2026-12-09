"""Connections to local model services."""

from urllib.parse import urlsplit

import httpx

from .config import Settings


def model_headers(settings: Settings, url: str) -> dict[str, str]:
    headers = {}
    key = getattr(settings, "torch_api_key", None)
    if key:
        target = urlsplit(url)
        torch = urlsplit(settings.torch_base_url or "")
        if (target.scheme, target.netloc) == (torch.scheme, torch.netloc):
            headers["Authorization"] = f"Bearer {key}"
    return headers


def model_client(settings: Settings, url: str, timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout, headers=model_headers(settings, url), trust_env=False)
