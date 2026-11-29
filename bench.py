#!/usr/bin/env python3
"""llmbench - local LLM benchmark for inference speed, coding, medical and legal-review accuracy.

    python3 bench.py run                      # full run against Splash on 127.0.0.1:8000
    python3 bench.py run --quick              # ~10-20 minute subset
    python3 bench.py compare results/*        # side-by-side table
    python3 bench.py selftest                 # verify the bench itself
"""
import sys

from llmbench.cli import main

if __name__ == "__main__":
    sys.exit(main())
