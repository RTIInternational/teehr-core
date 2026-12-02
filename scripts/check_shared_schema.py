"""Check the spec models' JSON Schema against teehr-shared-eval-spec's copy.

    uv run python scripts/check_shared_schema.py \
        ../teehr-shared-eval-spec/spec/evaluation-spec-v1.schema.json

The shared copy is the agreed spec: a model change that alters the schema needs a
teehr-shared-eval-spec PR with the regenerated schema (``docs/spec/`` holds the same file;
``tests/test_spec.py`` keeps that one current).
"""

import json
import sys
from pathlib import Path

from teehr_core.spec import json_schema


def main(path: str) -> int:
    shared = json.loads(Path(path).read_text())
    if shared == json_schema():
        print(f"schema matches {path}")
        return 0
    print(
        f"the spec models' schema differs from {path}: agree the change in "
        "teehr-shared-eval-spec, with the schema regenerated (docs/spec/ holds it)",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
