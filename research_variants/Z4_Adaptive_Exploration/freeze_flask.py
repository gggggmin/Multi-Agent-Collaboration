"""Freeze the experiment before running held-out catalog configurations."""
from pathlib import Path
import hashlib
import json
HERE=Path(__file__).resolve().parent
paths=['adaptive.py','flask_eval.py','option_b_sut.py','option_b_run.py','protocol.md']
manifest={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in paths}
(HERE/'frozen_flask.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
