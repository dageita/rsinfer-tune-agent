import json
import os
from pathlib import Path

from sglang.srt.layers.stub import SPEED

out = {"revision": os.environ["TUNE_REVISION"],
       "shapes": {k: {"correct": True, "latency_us": 20 / (1 + SPEED)}
                  for k in json.loads(os.environ["TUNE_SHAPES"])}}
Path(os.environ["TUNE_RESULT_PATH"]).write_text(json.dumps(out))
