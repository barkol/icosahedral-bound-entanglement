"""
Convenience import bridge for reproduce/ scripts.

Allows:
    from grobner_negativity_chirality_common import quantum_ops, state_generators

This redirects to grobner-negativity-chirality/common/ which has dashes
in the directory name (not importable directly as a Python module).
"""

import importlib.util
import sys
from pathlib import Path

_base = Path(__file__).resolve().parent / "grobner-negativity-chirality" / "common"

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

# Load submodules
quantum_ops = _load_module(
    "grobner_negativity_chirality_common.quantum_ops",
    _base / "quantum_ops.py"
)

state_generators = _load_module(
    "grobner_negativity_chirality_common.state_generators",
    _base / "state_generators.py"
)
