import sqlite3
import sys
from pathlib import Path

from score_translations_fast import main


if __name__ == "__main__":
    try:
        main(input_dir=Path(__file__).resolve().parent / "NLLB回翻结果",
             output_name="scoring_results_nllb_strict", label="NLLB")
    except KeyboardInterrupt:
        print("\n已暂停，已保存的记录可续跑。", file=sys.stderr)
        sys.exit(130)
    except (ValueError, RuntimeError, OSError, KeyError, sqlite3.Error) as error:
        print(f"错误：{error}", file=sys.stderr)
        sys.exit(1)
