"""Extensible image model provider discovery for npcpy."""

from .discovery import ProviderRegistry, discover_all, register_provider

__all__ = ["ProviderRegistry", "discover_all", "register_provider", "DEFAULT_REGISTRY"]

DEFAULT_REGISTRY = ProviderRegistry()
