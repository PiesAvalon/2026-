"""Check the public CSV, or rebuild it from authorized local survey exports."""
import argparse
import csv
from pathlib import Path
from secrets import SystemRandom

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "data" / "survey_public.csv"
MASK = "*"
N_COLUMNS = 183
N_TOTAL = 974
N_RETAINED = 105
COLLECTOR = 9
# Zero-based positions in the original export. Q1, Q14–33, Q35–51 only.
KEEP = (6, *range(26, 93), *range(99, 182))
HIDDEN = sorted(set(range(N_COLUMNS)) - set(KEEP))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(headers, rows):
    require(len(headers) == len(set(headers)) == N_COLUMNS, "列数或字段名异常")
    for index, name in [(6, "enumerator_id"), (26, "q14_attitude_1"),
                        (70, "q26_algorithm_switch_right"), (84, "q30_attention_check"),
                        (93, "q34_peer_unverified_forwarding"), (99, "q35_policy_attention"),
                        (182, "q52_open_suggestion_raw")]:
        require(headers[index] == name, "字段顺序异常")
    require(len(rows) == N_TOTAL, "总行数异常")
    retained = []
    for line, row in enumerate(rows, 2):
        require(len(row) == N_COLUMNS, f"第 {line} 行列数异常")
        if row[6] == MASK:
            require(all(value == MASK for value in row), f"第 {line} 行未完全遮盖")
            continue
        require(row[6] == str(COLLECTOR), f"第 {line} 行调研员不匹配")
        require(all(row[i] == MASK for i in HIDDEN), f"第 {line} 行有未遮盖字段")
        require(all(row[i] in set("0123456") for i in KEEP[1:]), f"第 {line} 行编码异常")
        retained.append(row)
    require(len(retained) == N_RETAINED, "保留行数异常")
    return retained


def rebuild(directory):
    # Dependencies are needed only for the private export step.
    import sys
    from docx import Document
    from openpyxl import load_workbook

    sys.path.insert(0, str(ROOT / "analysis"))
    from common import COLUMN_NAMES

    source, = directory.glob("372658699_*问卷_*.xlsx")
    table = Document(directory / "372658699_statics.docx").tables[0]
    counts = {}
    for number in range(1, 11):
        cells = table.rows[number].cells
        counts[number] = int(cells[1].text.strip())
    require(table.rows[COLLECTOR].cells[0].text.strip() == "葛家韬", "调研员映射不匹配")
    require(counts[COLLECTOR] == N_RETAINED, "统计表人数不匹配")
    book = load_workbook(source, read_only=True, data_only=True)
    try:
        records = book.worksheets[0].values
        fields = next(records)
        require(len(fields) == N_COLUMNS and "调研人员" in fields[6], "原表结构不匹配")
        for index, question in [(26, 14), (93, 34), (99, 35), (182, 52)]:
            require(fields[index].startswith(f"{question}."), "题目位置不匹配")
        rows = []
        observed = dict.fromkeys(counts, 0)
        for source_row in records:
            observed[source_row[6]] += 1
            row = [MASK] * N_COLUMNS
            if source_row[6] == COLLECTOR:
                for i in KEEP:
                    row[i] = str(source_row[i])
            rows.append(row)
        require(counts == observed, "分组计数与统计表不匹配")
    finally:
        book.close()
    check(COLUMN_NAMES, rows)
    SystemRandom().shuffle(rows)
    with PUBLIC.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COLUMN_NAMES)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", type=Path, metavar="PRIVATE_DIR",
                        help="从原始问卷及统计表重建公开 CSV，行序将重新随机化")
    args = parser.parse_args()
    if args.rebuild:
        rebuild(args.rebuild)
    with PUBLIC.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        retained = check(next(reader), list(reader))
    print(f"共 {N_TOTAL} 行，保留 {len(retained)} 行，整行占位 {N_TOTAL - len(retained)} 行。")
    print("以下统计仅针对保留的答卷，未执行完整质量筛选。")
    for label, column, code in [("通过注意力题", 84, "3"), ("自报知道如何关闭算法推荐", 70, "1")]:
        n = sum(row[column] == code for row in retained)
        print(f"{label}：{n}/{len(retained)}（{n / len(retained):.2%}）")


if __name__ == "__main__":
    main()
