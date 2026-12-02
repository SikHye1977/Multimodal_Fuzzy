"""Separate enrollment sketch generation from query-only reconstruction.

recover() NEVER receives enrollment bits; exact equality is a research metric
computed by the caller afterwards. This is not a complete cryptographic FE.
"""
import ctypes
from pathlib import Path
import shutil
import subprocess

import numpy as np

from scripts.common.paths import ROOT


class BCHSketch:
    def __init__(self, directory, t=32):
        if t != 32:
            raise ValueError("This baseline experiment fixes BCH t=32")
        self.t, self.helper_bytes = t, (20 * t + 7) // 8
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        compiler = shutil.which("g++")
        if not compiler:
            raise RuntimeError("g++ is required; no packages will be installed")
        library = directory / "bch512.so"
        result = subprocess.run([compiler, "-std=c++17", "-O2", "-shared", "-fPIC",
                                 "-I", str(ROOT/"BCH"), str(Path(__file__).with_name("bch_bridge.cpp")),
                                 str(ROOT/"BCH/BCH.cpp"), "-o", str(library)], capture_output=True, text=True)
        (directory/"compiler.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"Compilation failed: {directory/'compiler.log'}")
        self.library = ctypes.CDLL(str(library))
        ptr = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        self.sketch_call = self.library.baseline_sketch
        self.sketch_call.argtypes = (ctypes.c_int, ptr, ctypes.c_size_t, ptr)
        self.sketch_call.restype = ctypes.c_int
        self.recover_call = self.library.baseline_recover
        self.recover_call.argtypes = (ctypes.c_int, ptr, ptr, ctypes.c_size_t, ptr, ptr)
        self.recover_call.restype = ctypes.c_int

    @staticmethod
    def packed(bits):
        bits = np.asarray(bits)
        if bits.ndim != 2 or bits.shape[1] != 512 or not np.isin(bits, (0, 1)).all():
            raise ValueError("Expected binary [N,512] arrays")
        return np.ascontiguousarray(np.packbits(bits.astype(np.uint8), axis=1, bitorder="big"))

    def sketch(self, enrolled):
        packed = self.packed(enrolled)
        helpers = np.empty((len(packed), self.helper_bytes), np.uint8)
        if self.sketch_call(self.t, packed, len(packed), helpers):
            raise RuntimeError("BCH sketch generation failed")
        return helpers

    def recover(self, query, helpers):
        packed = self.packed(query)
        helpers = np.asarray(helpers)
        if helpers.shape != (len(packed), self.helper_bytes) or helpers.dtype != np.uint8:
            raise ValueError("Expected one serialized uint8 helper per query")
        helpers = np.ascontiguousarray(helpers)
        output, status = np.empty_like(packed), np.empty(len(packed), np.uint8)
        if self.recover_call(self.t, packed, helpers, len(packed), output, status):
            raise RuntimeError("BCH reconstruction rejected inputs")
        return np.unpackbits(output, axis=1, bitorder="big"), status.astype(bool)
