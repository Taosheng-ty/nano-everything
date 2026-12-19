#!/usr/bin/env python
"""Run the assignment test-suite against a chosen implementation file.

The tests import ``nano_everything.modules`` lazily (inside each adapter), so we
alias that name to the requested module before pytest starts.

Usage:
    python test_with_impl.py mine        # nano_everything/modules.py           (your original)
    python test_with_impl.py reference   # nano_everything/modules_reference.py
    python test_with_impl.py skeleton    # nano_everything/modules_skeleton.py  (your re-implementation)
    python test_with_impl.py reference tests/test_model.py -k rope   # extra args go to pytest

The engine tutorial (docs/engine_tutorial.md, tests/test_engine.py) aliases a second
module, ``nano_everything.engine``. By default it follows the same choice; override with
``--engine``:
    python test_with_impl.py mine --engine reference tests/test_engine.py  # your model, reference engine
    python test_with_impl.py mine --engine skeleton   tests/test_engine.py  # your model, your engine
"""

from __future__ import annotations

import importlib
import os
import sys

import pytest

IMPLS = {
    "mine": "nano_everything.modules",
    "reference": "nano_everything.modules_reference",
    "skeleton": "nano_everything.modules_skeleton",
}

ENGINE_IMPLS = {
    "mine": "nano_everything.engine",
    "reference": "nano_everything.engine_reference",
    "skeleton": "nano_everything.engine_skeleton",
}

DEFAULT_TESTS = [
    "tests/test_model.py",
    "tests/test_nn_utils.py",
    "tests/test_optimizer.py",
    "tests/test_serialization.py",
    "tests/test_data.py",
    "tests/test_tokenizer.py",
    "tests/test_kv_cache.py",
    "tests/test_engine.py",
]


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in IMPLS:
        print(__doc__)
        return 2
    target = IMPLS[sys.argv[1]]
    sys.modules["nano_everything.modules"] = importlib.import_module(target)
    extra = sys.argv[2:]
    engine_choice = sys.argv[1]
    if "--engine" in extra:
        i = extra.index("--engine")
        engine_choice = extra[i + 1]
        del extra[i:i + 2]
    candidates = [ENGINE_IMPLS[engine_choice]]
    if engine_choice == "mine":
        candidates.append(ENGINE_IMPLS["skeleton"])  # the tutorial has you fill in engine_skeleton.py
    for name in candidates:
        try:
            sys.modules["nano_everything.engine"] = importlib.import_module(name)
            print(f"[test_with_impl] model={target}  engine={name}")
            break
        except ModuleNotFoundError:
            continue
    else:
        print(f"[test_with_impl] no engine module found for '{engine_choice}'; tests/test_engine.py will be skipped")
    default = [t for t in DEFAULT_TESTS if os.path.exists(t)]
    args = extra if any(not a.startswith("-") for a in extra) else default + extra
    return pytest.main(["-q", "-p", "no:cacheprovider", *args])


if __name__ == "__main__":
    raise SystemExit(main())
