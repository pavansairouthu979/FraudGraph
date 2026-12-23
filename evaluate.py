from pay import report, restore
import json
from pathlib import Path

result = json.dumps(report(*restore()), indent=2)
Path("data/report.json").write_text(result)
print(result)
