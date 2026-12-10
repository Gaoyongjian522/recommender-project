# -*- coding: utf-8 -*-
"""
阶段二配套工具：把 ECharts 数据分析报告导出为 PNG 图片。

用途
----
作业要求提交「图表」，而 outputs/02_数据分析报告_ECharts.html 是 HTML 文件，
放进 Word 只能截图。本脚本调用本机 Chrome 无头浏览器把报告整页渲染为高清 PNG，
并自动按「卡片边界」切分出 6 张独立图表图片，直接可插入 Word / PPT。

产出（默认输出到 outputs/charts/）
----
  00_完整报告长图.png        整页长图（含标题、KPI、6 张图、结论汇总表）
  图1_数据清洗漏斗留存分析.png
  图2_月度订单量与交易额趋势.png
  图3_一周订单分布.png
  图4_Top10热销商品排行.png
  图5_商品长尾分布帕累托.png
  图6_海外市场订单分布.png

原理
----
1. 用 Chrome --headless 的 --screenshot 渲染整页（--force-device-scale-factor=2 → 2 倍图，缩放不失真）；
2. 报告页面背景为浅灰 #F4F6F9，卡片为纯白，二者色差显著；
   逐行统计「非背景色像素数」，即可自动找出每张卡片的上下边界；
3. 按边界裁切，得到独立的图表卡片图片。

依赖：Pillow（项目 .venv 已安装）、本机 Chrome。无需联网。

用法
----
    .venv\\Scripts\\python.exe scripts\\03_export_charts.py
"""
import os
import subprocess
import sys

try:
    from PIL import Image
except ImportError:
    sys.exit("缺少 Pillow，请先执行：.venv\\Scripts\\pip install pillow")

# ---------------- 路径与常量配置 ----------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")
REPORT_HTML = os.path.join(OUTPUT_DIR, "02_数据分析报告_ECharts.html")

# 报告中图表容器的 id 顺序，对应 6 张图的文件名
CHART_NAMES = [
    ("c1", "图1_数据清洗漏斗留存分析"),
    ("c2", "图2_月度订单量与交易额趋势"),
    ("c3", "图3_一周订单分布"),
    ("c4", "图4_Top10热销商品排行"),
    ("c5", "图5_商品长尾分布帕累托"),
    ("c6", "图6_海外市场订单分布"),
]

# 页面背景色（报告中 .page 的底色），用于识别卡片边界
BG_RGB = (244, 246, 249)
BG_TOL = 3                 # 颜色容差
SCALE = 2                  # 渲染倍率，2 = 2 倍图
VIEW_W = 1440              # CSS 视口宽度（与报告设计宽度一致）
VIEW_H = 7000              # CSS 视口高度，需大于报告总高，避免底部被截断


def find_chrome():
    """定位本机 Chrome。找不到就明确报错，不用模糊的默认浏览器兜底。"""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    sys.exit("未找到 Chrome / Edge，请安装后重试")


def render_page(browser, out_png):
    """把报告 HTML 整页渲染为 PNG。返回渲染后的图片尺寸。"""
    # file URL 需要对中文文件名做百分号编码，否则 Chrome 打不开
    from urllib.parse import quote
    url = "file:///" + quote(REPORT_HTML.replace("\\", "/"))
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=%d" % SCALE,
        "--window-size=%d,%d" % (VIEW_W, VIEW_H),
        "--virtual-time-budget=25000",   # 给 ECharts 留足绘制时间
        "--screenshot=%s" % out_png,
        url,
    ]
    subprocess.run(cmd, capture_output=True, timeout=300)
    if not os.path.exists(out_png):
        sys.exit("渲染失败，未生成截图")
    return Image.open(out_png).size


def detect_blocks(img):
    """
    逐行扫描，按「非背景色像素数」找出所有内容块（= 卡片）的纵向边界。
    返回 [(top, bottom, height), ...]，已按从上到下排序。
    """
    import numpy as np

    a = np.asarray(img.convert("RGB")).astype(int)
    h, w = a.shape[:2]
    # 背景判定：三通道同时接近页面底色
    is_bg = ((np.abs(a[:, :, 0] - BG_RGB[0]) < BG_TOL)
             & (np.abs(a[:, :, 1] - BG_RGB[1]) < BG_TOL)
             & (np.abs(a[:, :, 2] - BG_RGB[2]) < BG_TOL))
    not_bg = (~is_bg).sum(axis=1)
    # 一行中非背景像素超过宽度 2% 即视为「有内容」
    has_content = not_bg > int(w * 0.02)

    segs, start = [], None
    for y in range(h):
        if has_content[y] and start is None:
            start = y
        elif not has_content[y] and start is not None:
            segs.append((start, y - 1))
            start = None
    if start is not None:
        segs.append((start, h - 1))
    # 过滤掉过矮的碎片（如误检的孤立线条）
    return [(s, e, e - s + 1) for s, e in segs if e - s > 60]


def pick_chart_cards(blocks, expect):
    """
    从所有内容块中挑出「图表卡片」。

    判别依据：图表卡片内含「图表 + 数据解读 + 结论」三段，是整份报告里最高的内容块；
    而标题栏、KPI 指标行、结论汇总表都明显更矮。
    因此按高度降序取前 expect 个，再按纵坐标还原阅读顺序即可。
    """
    tall = sorted(blocks, key=lambda b: b[2], reverse=True)[:expect]
    return sorted(tall, key=lambda b: b[0])


def main():
    if not os.path.exists(REPORT_HTML):
        sys.exit("未找到报告文件：%s\n请先运行 scripts\\02_analysis_report.py" % REPORT_HTML)
    if not os.path.isdir(CHARTS_DIR):
        os.makedirs(CHARTS_DIR)

    browser = find_chrome()
    tmp_png = os.path.join(OUTPUT_DIR, "_report_full.png")

    print("① 渲染报告整页（%d 倍图）..." % SCALE)
    size = render_page(browser, tmp_png)
    print("   渲染尺寸：%d × %d" % size)

    img = Image.open(tmp_png).convert("RGB")
    print("② 识别内容块与卡片边界 ...")
    blocks = detect_blocks(img)
    expect = len(CHART_NAMES)
    cards = pick_chart_cards(blocks, expect)
    print("   识别到 %d 个内容块，按高度取前 %d 个作为图表卡片：" % (len(blocks), expect))
    for i, (s, e, hh) in enumerate(cards, 1):
        print("     卡片%d  y=%d~%d  高=%d" % (i, s, e, hh))
    if len(cards) != expect:
        print("   ⚠ 只找到 %d 张图表卡片，与预期 %d 不符，请检查报告结构" % (len(cards), expect))

    print("③ 切分并导出图片 ...")
    w = img.size[0]
    made = []
    for idx, (s, e, hh) in enumerate(cards):
        if idx < len(CHART_NAMES):
            fname = CHART_NAMES[idx][1] + ".png"
        else:
            fname = "图表_%02d.png" % (idx + 1)
        dst = os.path.join(CHARTS_DIR, fname)
        # 上下各留 6px 白边，避免卡片阴影被切掉
        box = (0, max(0, s - 6), w, min(img.size[1], e + 7))
        img.crop(box).save(dst, "PNG", optimize=True)
        print("   [ok] %-30s %d × %d  (%.0f KB)"
              % (fname, box[2] - box[0], box[3] - box[1], os.path.getsize(dst) / 1024))
        made.append(dst)

    # 整页长图：裁掉底部多余空白
    bottom = blocks[-1][1] + 40 if blocks else img.size[1]
    long_png = os.path.join(CHARTS_DIR, "00_完整报告长图.png")
    img.crop((0, 0, w, min(img.size[1], bottom))).save(long_png, "PNG", optimize=True)
    print("   [ok] %-30s (完整长图, %.1f MB)"
          % ("00_完整报告长图.png", os.path.getsize(long_png) / 1024 / 1024))

    print("\n完成：共 %d 张图表 + 1 张长图 → %s" % (len(made), CHARTS_DIR))
    print("提示：中间文件 %s 可保留用于复核，也可直接删除。" % os.path.basename(tmp_png))


if __name__ == "__main__":
    main()
