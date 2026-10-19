"""临时脚本：核验真实数据字段（只读，不修改数据集）。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "exercises-dataset" / "data" / "exercises_zh.json"

rows = json.loads(DATA.read_text(encoding="utf-8"))
print("总数:", len(rows))
keys: set[str] = set()
for row in rows:
    keys.update(row.keys())
print("字段:", sorted(keys))
print("含 duration 的记录数:", sum(1 for r in rows if "duration" in r))
print("样例:", json.dumps(rows[0], ensure_ascii=False)[:600])
