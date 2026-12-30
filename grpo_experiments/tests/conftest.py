import os
import sys

try:  # On some Windows setups importing pyarrow after torch crashes (DLL order); harmless elsewhere.
    import pyarrow  # noqa: F401
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
