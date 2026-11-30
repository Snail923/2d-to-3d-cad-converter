"""Local vision-model clients. ``create_client(cfg)`` picks the adapter from ``model.provider``."""
from __future__ import annotations

from .lm_studio_adapter import LMStudioClient, OpenAICompatibleClient
from .mock_adapter import MockVisionClient, SelfTestClient
from .ollama_adapter import OllamaClient
from .vision_client import (Capabilities, NullClient, StructuredResult, TransportError, VisionModelClient,
                            VisionUnavailable)

ADAPTERS = {"lmstudio": LMStudioClient, "openai_compatible": OpenAICompatibleClient, "ollama": OllamaClient,
            "mock": MockVisionClient, "selftest": SelfTestClient, "none": NullClient}


def register_adapter(name: str, cls: type[VisionModelClient]) -> None:
    """Add a provider for another local inference server."""
    ADAPTERS[name] = cls


def create_client(cfg) -> VisionModelClient:
    m = dict(cfg["model"])
    prov = m.get("provider", "lmstudio")
    if prov not in ADAPTERS:
        raise ValueError(f"unknown model provider '{prov}' (available: {sorted(ADAPTERS)})")
    return ADAPTERS[prov](m)


__all__ = ["ADAPTERS", "Capabilities", "LMStudioClient", "MockVisionClient", "NullClient", "SelfTestClient", "OllamaClient",
           "OpenAICompatibleClient", "StructuredResult", "TransportError", "VisionModelClient", "VisionUnavailable",
           "create_client", "register_adapter"]
