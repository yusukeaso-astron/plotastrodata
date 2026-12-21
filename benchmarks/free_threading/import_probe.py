"""Probe one dependency in a fresh interpreter without forcing GIL settings."""
import importlib
import importlib.metadata
import json
import sys
import sysconfig
import warnings

name = sys.argv[1]
result = {'module': name, 'free_threaded_build': bool(sysconfig.get_config_var('Py_GIL_DISABLED')),
          'gil_before': getattr(sys, '_is_gil_enabled', lambda: True)()}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    try:
        module = importlib.import_module(name)
        result['status'] = 'imported'
    except Exception as exc:
        result['status'] = 'failed'
        result['error'] = f'{type(exc).__name__}: {exc}'
    result['warnings'] = [str(w.message) for w in caught]
result['gil_after'] = getattr(sys, '_is_gil_enabled', lambda: True)()
print(json.dumps(result))
