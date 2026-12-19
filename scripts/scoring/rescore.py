"""Optional paid re-evaluation. A dry run is the default."""
import argparse
import csv
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from score_translations_fast import api

base = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("model", choices=["Gemini","DeepSeek","Doubao","NLLB"])
parser.add_argument("--limit", type=int, default=1)
parser.add_argument("--send", action="store_true")
args = parser.parse_args()
if not 1 <= args.limit <= 5400:
    parser.error("Choose 1 to 5400 records.")
with (base/"data/sources_by_model.csv").open(encoding="utf8", newline="") as f:
    originals = {r["passage_id"]:r["original"] for r in csv.DictReader(f) if r["model"] == args.model}
with (base/"data"/(args.model+".jsonl")).open(encoding="utf8") as f:
    rows = [json.loads(next(f)) for _ in range(args.limit)]
if not args.send:
    print("Dry run. Selected",len(rows),"records. No requests sent.")
    raise SystemExit
args.base = os.environ["LLM_API_BASE"]
args.judge = os.environ["LLM_JUDGE_MODEL"]
args.attempts = 4
args.json_mode = False
url = urlsplit(args.base)
if url.scheme != "https" or not url.hostname or url.username or url.query or url.fragment:
    parser.error("Use a trusted HTTPS API base without credentials or query parameters.")
key = os.environ["LLM_API_KEY"]
dest = base/"local"
dest.mkdir(exist_ok=True)
target = dest/(args.model+".jsonl")
done = set()
if target.exists():
    for line in target.read_text("utf8").splitlines():
        obj = json.loads(line)
        if obj["judge"] != args.judge or obj["base"] != args.base:
            parser.error("Archive the previous local run before changing evaluators.")
        done.add(obj["record_id"])
with target.open("a", encoding="utf8") as f:
    for row in rows:
        if row["record_id"] in done:
            continue
        s,d,reason = api(args,key,None,originals[row["passage_id"]],row["back_translation"])
        result = dict(record_id=row["record_id"],judge=args.judge,base=args.base,
                      semantic_equivalence_score=s,semantic_drift_score=d,reason=reason)
        print(json.dumps(result,ensure_ascii=False),file=f,flush=True)
