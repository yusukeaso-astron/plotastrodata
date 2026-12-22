"""Preserve historical cross-module imports without loading their dependencies."""
from collections.abc import Callable
from importlib import import_module
from typing import Any


def lazy_exports(module: str, **sources: tuple[str, ...]
                 ) -> Callable[[str], Any]:
    """Build a module __getattr__ for explicitly listed package re-exports."""
    origins = {name: source
               for source, names in sources.items()
               for name in names}

    def resolve(name: str) -> Any:
        if name not in origins:
            raise AttributeError(f'module {module!r} has no attribute {name!r}')
        return getattr(import_module(f'.{origins[name]}', __package__), name)

    return resolve
