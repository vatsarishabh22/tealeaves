"""Every plug-in kind owns its registry: a new kind is a subclass, never an if/elif or a module-level dict."""

from __future__ import annotations

from collections.abc import Hashable
from typing import ClassVar, Self


class Plugin:
    """A subclass without `key` is a kind with its own registry; a subclass with `key` registers one stateless
    instance of itself, found again with `Kind.of(key)`."""

    _plugins: ClassVar[dict[Hashable, Plugin]]

    def __init_subclass__(cls, key: Hashable | None = None, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if key is None:
            cls._plugins = {}
            return
        if key in cls._plugins:
            raise ValueError(f"{cls.__name__}: key {key!r} is already registered")
        cls._plugins[key] = cls()

    @classmethod
    def of(cls, key: Hashable) -> Self:
        found = cls._plugins.get(key)
        if not isinstance(found, cls):
            raise KeyError(f"unknown {cls.__name__} {key!r}; known: {sorted(map(str, cls._plugins))}")
        return found
