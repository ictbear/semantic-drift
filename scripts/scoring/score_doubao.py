import sqlite3
import sys
from io import BytesIO
from pathlib import Path

from openpyxl import load_workbook

from score_translations_fast import FIELDS, digest, main, required

ROUTES = {"英-中-英": "A 英→中→英", "英-德-英": "B 英→德→英", "英-日-英": "C 英→日→英"}


def read_doubao(folder, label):
    records, workbooks, originals = {}, {}, {}
    for number in range(1, 16):
        path = folder / f"第{number:02d}轮.xlsx"
        snapshot = path.read_bytes()
        book = load_workbook(BytesIO(snapshot), read_only=True)
        tabs = []
        try:
            for sheet, route in ROUTES.items():
                rows = iter(book[sheet].values)
                headers = next(rows)
                if not {"文本编号", "初始原文", "回译"} <= set(headers) or set(headers) & set(FIELDS):
                    raise ValueError(f"{path.name} / {sheet} 表头不符合预期")
                group, keys = {}, set()
                for row_number, row in enumerate(rows, 2):
                    item = dict(zip(headers, row))
                    key = required(item["文本编号"]).strip()
                    original = required(item["初始原文"])
                    back = required(item["回译"])
                    if key in keys or originals.setdefault(key, original) != original:
                        raise ValueError(f"{path.name} / {sheet} 第 {row_number} 行编号重复或原文冲突")
                    keys.add(key)
                    uid = digest(label, number, key, route)
                    records[uid] = (original, back, route, number)
                    group[row_number] = uid
                if len(group) != 120:
                    raise ValueError(f"{path.name} / {sheet} 预期 120 条记录")
                tabs.append((sheet, len(headers), group))
        finally:
            book.close()
        workbooks[path] = (snapshot, tabs)
    if len(originals) != 120:
        raise ValueError(f"预期 120 个原文编号，实际 {len(originals)}")
    return records, workbooks


if __name__ == "__main__":
    try:
        main(read_doubao, Path(__file__).resolve().parent / "豆包翻译结果",
             "scoring_results_doubao_strict", "豆包")
    except KeyboardInterrupt:
        print("\n已暂停，已保存的记录可续跑。", file=sys.stderr)
        sys.exit(130)
    except (ValueError, RuntimeError, OSError, KeyError, sqlite3.Error) as error:
        print(f"错误：{error}", file=sys.stderr)
        sys.exit(1)
