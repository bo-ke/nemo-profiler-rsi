"""Allow ``python -m profiler_rsi ...`` invocation."""

import sys

from profiler_rsi.cli import main

if __name__ == "__main__":
    sys.exit(main())
