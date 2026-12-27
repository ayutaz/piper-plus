"""Importing this module imports onnxruntime quietly (see :mod:`.ort_import`).

For a CLI whose other imports load onnxruntime on their own (pyopenjtalk does):
import this module before them, so that the first import of onnxruntime is the
one with fd 2 silenced (docs/spec/output-file-contract.toml [ort_log]).
"""

from .ort_import import import_onnxruntime


import_onnxruntime()
