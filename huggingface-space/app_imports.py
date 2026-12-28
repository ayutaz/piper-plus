"""Optional imports for text-to-phoneme conversion"""

# These imports are optional and loaded dynamically
# to allow the app to work with fallback methods
import importlib.util


PYOPENJTALK_AVAILABLE = importlib.util.find_spec("pyopenjtalk") is not None

try:
    import pypinyin  # noqa: F401

    HAS_PYPINYIN = True
except ImportError:
    HAS_PYPINYIN = False

try:
    import g2pk2  # noqa: F401

    HAS_G2PK2 = True
except ImportError:
    HAS_G2PK2 = False
