"""Compatibility shim - the implementation lives in ``localdeploy.chat_cli``.

``sys.modules`` aliasing makes ``import chat_cli`` yield the *same* module object
as ``localdeploy.chat_cli``, so attribute access, monkeypatching, and ``from
chat_cli import X`` all behave exactly as before the module moved into the
package.
"""
import sys

from localdeploy import chat_cli as _mod

# Another thread that imported this module while it loaded is handed this shim object, not the module it
# swaps in below: give the shim the same names, so `from <shim> import X` works for that importer too.
globals().update({key: value for key, value in vars(_mod).items() if not key.startswith("__")})
sys.modules[__name__] = _mod

if __name__ == "__main__":
    raise SystemExit(_mod.main())
