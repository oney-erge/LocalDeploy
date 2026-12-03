"""``python -m localdeploy``: the same as the ``localdeploy`` command (serve, or a terminal command)."""
import sys

from .cli import main

sys.exit(main())
