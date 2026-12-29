"""Run a self-contained example of selection and retrospective evaluation."""

import json

from .demo import demo

if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
