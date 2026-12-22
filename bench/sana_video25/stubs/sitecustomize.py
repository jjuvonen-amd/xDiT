"""Reference-run only: stub optional packages that upstream Sana imports at package level but
SANA-Video 2.5 inference never calls. Any attribute of a stubbed module is a dummy that raises if used."""
import importlib.abc
import importlib.machinery
import os
import sys
import types

_STUB = set(filter(None, os.environ.get("SANA_STUB_MODULES", "").split(",")))


class _Dummy:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        # Registry-style decorators (``@REG.register_module()``) pass the decorated object through.
        if len(a) == 1 and not k and (isinstance(a[0], type) or callable(a[0])):
            return a[0]
        return _Dummy()

    def __getattr__(self, name):
        return _Dummy()

    def __mro_entries__(self, bases):
        return (object,)


class _StubModule(types.ModuleType):
    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Dummy


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in _STUB:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _Finder())
