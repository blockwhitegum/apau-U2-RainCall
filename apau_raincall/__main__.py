"""python -m apau_raincall."""

import os

# Limit numerical reductions and prevent threads from competing during a render.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from .cli import main

raise SystemExit(main())
