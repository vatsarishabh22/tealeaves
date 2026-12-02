"""Every plug-in kind owns its registry: a new kind is a subclass, never an if/elif or a module-level dict."""

from __future__ import annotations

import inspect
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
        if not hasattr(cls, "_plugins"):
            raise TypeError(f"{cls.__name__}: subclass a plug-in kind with its own registry, not Plugin itself")
        if inspect.isabstract(cls):  # ABCMeta checks only after this hook returns, so cls() here would slip past it
            missing = sorted(n for n in dir(cls) if getattr(getattr(cls, n, None), "__isabstractmethod__", False))
            raise TypeError(f"{cls.__name__} leaves {missing} unimplemented")
        if key in cls._plugins:
            raise ValueError(f"{cls.__name__}: key {key!r} is already registered")
        cls._plugins[key] = cls()

    @classmethod
    def of(cls, key: Hashable) -> Self:
        found = cls._plugins.get(key)
        if not isinstance(found, cls):
            known = sorted(str(k) for k, p in cls._plugins.items() if isinstance(p, cls))
            raise KeyError(f"unknown {cls.__name__} {key!r}; known: {known}")
        return found
