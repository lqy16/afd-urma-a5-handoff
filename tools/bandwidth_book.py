import csv
import sys
from pathlib import Path
import xlsxwriter

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
w = xlsxwriter.Workbook(D / "URMA_1to1.xlsx")


def style(**kw):
    return w.add_format(
        dict(font_name="Microsoft YaHei", font_size=10, valign="vcenter") | kw
    )


title = style(font_size=15, bold=True, bg_color="#13314D", font_color="white", indent=1)
note = style(bg_color="#EAF1F6", font_color="#153752", indent=1)
band = style(bg_color="#09635F", font_color="white", bold=True, indent=1)
headers = [
    style(bold=True, bg_color=color, font_color="white", align="center", text_wrap=True)
    for color in ["#234A6C", "#05776F", "#865116"]
]


def plain(num=None, color="#142C3C", bg="#F0F5F7"):
    return style(
        bg_color=bg, font_color=color, align="center", num_format=num or "General"
    )


tags = [plain(), plain(bg="#FFFFFF")]
numbers = [
    [plain("0.00", color, bg) for color in ["#182E42", "#00695E", "#964703"]]
    for bg in ["#F0F5F7", "#FFFFFF"]
]
ratio = [plain('0.0000"×"', bg=bg) for bg in ["#F0F5F7", "#FFFFFF"]]


def rows(d, f):
    return list(csv.DictReader((d / f).open(encoding="utf-8-sig")))


def base(name, s, desc, widths):
    ws = w.add_worksheet(name)
    ws.hide_gridlines(2)
    ws.set_default_row(21)
    ws.set_row(0, 35)
    ws.set_row(1, 25)
    for i, width in enumerate(widths):
        ws.set_column(i, i, width)
    ws.merge_range(0, 0, 0, len(widths) - 1, s, title)
    ws.merge_range(1, 0, 1, len(widths) - 1, desc, note)
    ws.set_landscape()
    ws.fit_to_pages(1, 1)
    return ws


def label(ws, r, labels, groups=None):
    ws.set_row(r, 32)
    for i, txt in enumerate(labels):
        ws.write(r, i, txt, headers[groups[i] if groups else 0])


cols = ["AW", "AR", "CW", "CR"]
methods = ["AIV WRITE", "AIV READ", "CCU WRITE", "CCU READ"]
raw = rows(D, "summary.csv")
details = rows(D, "details.csv")
by_pair = rows(D, "by_pair.csv")
sizes = sorted({float(x["MiB"]) for x in raw})
data = {(int(x["ccu_layer"]), int(x["calls"]), float(x["MiB"])): x for x in raw}
for n in (1, 5):
    nm = "单次" if n == 1 else "连续五次"
    ws = base(
        nm,
        "URMA   /   一对一   ·   " + nm + "调用",
        "每列为 12 个有向卡对的有效带宽中位数，单位 GB/s。固定 AIV 层 1，只改变 CCU 的 RankGraph 层号。",
        [16] + [14] * 8,
    )
    ws.freeze_panes(4, 1)
    for k, desc in enumerate(
        [
            "原选路   /   AIV 层 1   ·   CCU 层 0",
            "对齐端点   /   AIV 层 1   ·   CCU 层 1",
        ]
    ):
        r = 2 + k * 11
        ws.merge_range(r, 0, r, 8, desc, band)
        label(
            ws,
            r + 1,
            [
                "每对端 MiB",
                *methods,
                "AIV\n读 / 写",
                "CCU\n读 / 写",
                "WRITE\nCCU / AIV",
                "READ\nCCU / AIV",
            ],
            [0, 1, 1, 2, 2, 1, 2, 0, 0],
        )
        for j, size in enumerate(sizes):
            row = r + 2 + j
            d = data[k, n, size]
            ws.write(row, 0, size, tags[j % 2])
            vals = [float(d[key]) for key in cols]
            for c, v in enumerate(vals):
                ws.write(row, c + 1, v, numbers[j % 2][1 + c // 2])
            for c, (a, b) in enumerate([(1, 0), (3, 2), (2, 0), (3, 1)]):
                ws.write_formula(
                    row,
                    c + 5,
                    f"={chr(66 + a)}{row + 1}/{chr(66 + b)}{row + 1}",
                    ratio[j % 2],
                    vals[a] / vals[b],
                )
    for j, txt in enumerate(
        [
            "计时前插入 4 或 8 ms 设备延迟，延迟不计入结果。每格有 12 个有向卡对 × 4 轮 × 2 档延迟。",
            "每次仅一张卡主动发起，一个对端参与。READ 的数据由对端流向发起卡，WRITE 的方向相反。",
            "带宽按每次有效字节数除以平均单次设备时间计算。连续五次的样本先将总耗时除以五。",
        ]
    ):
        ws.merge_range(24 + j, 0, 24 + j, 8, txt, note)
tab = base(
    "一对三对照",
    "单发起卡聚合带宽   /   一对三 ÷ 一对一",
    "均用单次调用中位数，单位 GB/s。固定每个对端的数据量，一对三的有效载荷总量是一对一的三倍。",
    [14] + [12] * 12,
)
tab.freeze_panes(4, 1)
for k in [0, 1]:
    r = 2 + k * 11
    tab.merge_range(
        r,
        0,
        r,
        12,
        [
            "原选路   /   AIV 层 1   ·   CCU 层 0",
            "对齐端点   /   AIV 层 1   ·   CCU 层 1",
        ][k],
        band,
    )
    label(
        tab,
        r + 1,
        ["MiB / 对端"]
        + [f"{m}\n{s}" for m in methods for s in ["一对一", "一对三", "倍率"]],
        [0] + [1] * 6 + [2] * 6,
    )
    for j, size in enumerate(sizes):
        row = r + 2 + j
        tab.write(row, 0, size, tags[j % 2])
        for i, method in enumerate(methods):
            (d,) = [
                x
                for x in details
                if int(x["ccu_layer"]) == k
                and int(x["calls"]) == 1
                and float(x["MiB"]) == size
                and x["method"] == method
            ]
            c = 1 + i * 3
            for col, name in enumerate(["p50_GBs", "fan3_GBs"]):
                tab.write(row, c + col, float(d[name]), numbers[j % 2][1 + i // 2])
            tab.write_formula(
                row,
                c + 2,
                f"={chr(66 + c)}{row + 1}/{chr(65 + c)}{row + 1}",
                ratio[j % 2],
                float(d["fan3_ratio"]),
            )
tab.merge_range(
    24,
    0,
    24,
    12,
    "一对三引用 2026-12-26 已完成的同机实验。倍率描述增加对端后的单卡聚合带宽变化。",
    note,
)
tab = base(
    "240MiB卡对",
    "单次传输 240 MiB   /   全部有向卡对",
    "发起卡与对端是调用关系，READ 操作的数据方向与调用方向相反。各格为该卡对的带宽中位数，单位 GB/s。",
    [13, 13] + [15] * 8,
)
tab.freeze_panes(4, 2)
tab.merge_range(2, 0, 2, 1, "调用关系", band)
tab.merge_range(2, 2, 2, 5, "原选路   /   CCU 层 0", band)
tab.merge_range(2, 6, 2, 9, "对齐端点   /   CCU 层 1", band)
label(tab, 3, ["发起卡", "对端", *methods, *methods], [0, 0] + [1, 1, 2, 2] * 2)
pv = {
    (int(x["initiator"]), int(x["peer"]), int(x["ccu_layer"]), x["method"]): float(
        x["GBs"]
    )
    for x in by_pair
    if x["calls"] == "1" and float(x["MiB"]) == 240
}
for j, (a, b) in enumerate((i, j) for i in range(4) for j in range(4) if i != j):
    tab.write(4 + j, 0, f"A{a}", tags[j % 2])
    tab.write(4 + j, 1, f"A{b}", tags[j % 2])
    for k in [0, 1]:
        for i, method in enumerate(methods):
            tab.write(
                4 + j, 2 + 4 * k + i, pv[a, b, k, method], numbers[j % 2][1 + i // 2]
            )
for title_, dat, labels, widths in [
    (
        "统计明细",
        details,
        [
            "CCU层",
            "调用数",
            "MiB",
            "方法",
            "样本数",
            "P50 μs",
            "P50 GB/s",
            "P05",
            "P95",
            "卡对最小",
            "卡对最大",
            "延迟4ms",
            "延迟8ms",
            "轮间极差\n相对值 %",
            "一对三\nGB/s",
            "一对三\n÷一对一",
        ],
        [10, 10, 12, 16] + [13] * 12,
    ),
    (
        "卡对明细",
        by_pair,
        [
            "CCU层",
            "调用数",
            "MiB",
            "方法",
            "发起卡",
            "对端",
            "样本数",
            "P50 GB/s",
            "P05",
            "P95",
            "P50 μs",
        ],
        [11, 11, 13, 17] + [14] * 7,
    ),
]:
    tab = base(
        title_,
        "一对一   /   " + title_,
        "以 MiB 表示单对端有效载荷。带宽为十进制 GB/s，时延为微秒。表中数字卡号 0～3 对应 A0～A3。",
        widths,
    )
    label(tab, 2, labels)
    tab.freeze_panes(3, 4)
    for i, x in enumerate(dat):
        assert len(x) == len(labels)
        for j, (key, value) in enumerate(x.items()):
            fmt = (
                tags[i % 2]
                if j < 4 or key in ("valid", "peer", "initiator")
                else ratio[i % 2]
                if key == "fan3_ratio"
                else numbers[i % 2][1 if key in ("GBs", "p50_GBs") else 0]
            )
            tab.write(3 + i, j, value if key == "method" else float(value), fmt)
    tab.autofilter(2, 0, len(dat) + 2, len(labels) - 1)
    tab.fit_to_pages(1, 0)
w.close()
