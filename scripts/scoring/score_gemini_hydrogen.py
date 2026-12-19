import sqlite3
import sys
from io import BytesIO
from pathlib import Path

from openpyxl import load_workbook

from score_translations_fast import DEFAULT, FIELDS, digest, main, required

ROOT = Path(__file__).resolve().parent
HEADERS = ("文本编号", "类型", "标题", "翻译轮数", "转换路径", "最终翻译结果")
ROUTES = {"英-中-英": "A 英→中→英", "英-德-英": "B 英→德→英", "英-日-英": "C 英→日→英"}


def read_gemini(folder, label):
    book = load_workbook(DEFAULT / "第一轮数据.xlsx", read_only=True)
    originals = {}
    try:
        for key, kind, title, _, _, original, _ in book["原文"].iter_rows(min_row=2, values_only=True):
            key = required(key).strip()
            if key in originals:
                raise ValueError(f"原文编号重复 {key}")
            originals[key] = (required(original), kind, title)
    finally:
        book.close()
    if len(originals) != 120:
        raise ValueError("预期 120 条英文原文")

    records, sheets = {}, {}
    for number in range(1, 16):
        candidates = list(folder.rglob(f"{number}轮.xlsx"))
        if len(candidates) != 1:
            raise ValueError(f"第 {number} 轮预期恰好一个工作簿，实际 {len(candidates)} 个")
        path = candidates[0]
        snapshot = path.read_bytes()
        book = load_workbook(BytesIO(snapshot), read_only=True)
        try:
            sheet = book["Sheet1"]
            rows = iter(sheet.values)
            headers = next(rows)
            if not set(HEADERS) <= set(headers) or set(headers) & set(FIELDS):
                raise ValueError(f"{path.name} 的表头不符合预期")
            group = {}
            for row_number, row in enumerate(rows, 2):
                item = dict(zip(headers, row))
                key = required(item["文本编号"]).strip()
                route = ROUTES.get(required(item["转换路径"]).strip())
                if key not in originals or route is None or item["翻译轮数"] != number:
                    raise ValueError(f"{path.name} 第 {row_number} 行编号、路径或轮次有误")
                original, kind, title = originals[key]
                if tuple(required(item[name]).strip().casefold() for name in ("类型", "标题")) != (
                        required(kind).strip().casefold(), required(title).strip().casefold()):
                    raise ValueError(f"{path.name} 第 {row_number} 行 {key} 的类型或标题与原文不符")
                uid = digest(label, number, key, route)
                if uid in records:
                    raise ValueError(f"{path.name} 第 {row_number} 行实验键重复")
                records[uid] = (original, required(item["最终翻译结果"]), route, number)
                group[row_number] = uid
            if len(group) != 360:
                raise ValueError(f"{path.name} 预期 360 条记录，实际 {len(group)} 条")
            sheets[path] = (sheet.title, len(headers), group, snapshot)
        finally:
            book.close()
    return records, sheets


if __name__ == "__main__":
    try:
        main(read_gemini, ROOT / "Gemini 4 Hydrogen结果", "scoring_results_gemini_strict",
             "Gemini 4 Hydrogen")
    except KeyboardInterrupt:
        print("\n已暂停，已保存的记录可续跑。", file=sys.stderr)
        sys.exit(130)
    except (ValueError, RuntimeError, OSError, KeyError, sqlite3.Error) as error:
        print(f"错误：{error}", file=sys.stderr)
        sys.exit(1)
