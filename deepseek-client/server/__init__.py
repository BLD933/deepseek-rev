"""OpenAI-compatible server subpackage for the DeepSeek chat client.

Bootstraps sys.path so the flat-layout project root (containing
``api_client``, ``refresh_token``, etc.) is importable from inside the
subpackage. This makes ``python -m server`` work from the project dir
even though there is no installed package at the root level.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
