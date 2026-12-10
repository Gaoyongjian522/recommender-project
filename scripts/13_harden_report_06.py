# -*- coding: utf-8 -*-
"""
作业06 报告加固：注入静态兜底图（JS 被禁时报告依然有图）。

基于技能 echarts-html-static-fallback/scripts/harden_report.py，
本副本做两处适配：
    1) SRC/OUT 指向本作业报告；
    2) 修复隐患：对 </head> 的注入同样用 rfind 定位最后一次出现
       （ECharts 库 JS 字符串内可能含 </head>，全量 replace 会破坏页面——
        与 02 作业 </body> 同款坑）；
       隐藏选择器补充 footer（页脚否则会混进切图页）。

产出：outputs/高永健_06_特征挖掘.html（提交用，原始报告保持只读）
"""
import base64
import os
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_HTML = Path(BASE_DIR) / "outputs" / "06_特征挖掘报告.html"
OUT_HTML = Path(BASE_DIR) / "outputs" / "高永健_06_特征挖掘.html"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

PAGE_WIDTH, PAD_LEFT, GAP = 1440, 24, 30
SCALE = 2
IMG_WIDTH = 1200

REMOVE_FALLBACK_JS = """
<script>
/* ECharts 绘制完成后撤掉静态兜底图，避免与画布重影。
   若环境禁用 JS，这段不执行 —— 兜底图保留，报告依然有图。 */
(function () {
  var tries = 0;
  function drop() {
    var n = document.querySelectorAll('.chart canvas').length;
    if (n >= CHARTS_TOTAL || tries > 40) {
      document.querySelectorAll('img.cfb').forEach(function (el) {
        el.parentNode && el.parentNode.removeChild(el);
      });
      return;
    }
    tries += 1;
    setTimeout(drop, 250);
  }
  drop();
})();
</script>
"""


def parse_containers(html):
    """解析图表容器 id 与高度（.chart 与 .chart.tall）。"""
    h_base = 420
    m = re.search(r'\.chart\s*\{[^}]*height:\s*(\d+)px', html)
    if m:
        h_base = int(m.group(1))
    h_tall = h_base
    m = re.search(r'\.chart\.tall\s*\{[^}]*height:\s*(\d+)px', html)
    if m:
        h_tall = int(m.group(1))

    ids, heights = [], {}
    for m in re.finditer(r'<div id="([A-Za-z][\w-]*)" class="chart([^"]*)"', html):
        cid, extra = m.group(1), m.group(2)
        ids.append(cid)
        heights[cid] = h_tall if "tall" in extra else h_base
    if not ids:
        sys.exit("未解析到图表容器")
    return ids, heights


def build_chart_only_css(ids, heights, tops):
    """只保留图表容器的渲染样式；隐藏选择器含 footer/列表，防止杂元素混入切图。"""
    return (
        "<style>\n"
        "  html, body { background:#FFFFFF !important; margin:0 !important; padding:0 !important;"
        " position:relative !important; }\n"
        "  header, footer, h1, h2, h3, h4, p, table, ul, ol, li, .hint, .note, .kpi-grid, .kpi, .tag"
        " { display:none !important; }\n"
        "  .wrap, .card { padding:0 !important; margin:0 !important; max-width:none !important;"
        " background:#FFFFFF !important; box-shadow:none !important; border:0 !important;"
        " position:static !important; }\n"
        "  .chart { position:absolute !important; left:%dpx !important;"
        " width:%dpx !important; border:0 !important; }\n" % (PAD_LEFT, PAGE_WIDTH - 2 * PAD_LEFT)
        + "".join("  #%s { top:%dpx !important; height:%dpx !important; }\n" % (c, tops[c], heights[c])
                  for c in ids)
        + "</style>\n")


def render(tmp_html, shot, page_height):
    """无头 Chrome 截图：输出重定向 DEVNULL（避免管道卡死）、唯一 user-data-dir。"""
    if shot.exists():
        shot.unlink()
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
           "--disable-extensions",
           "--user-data-dir=%s" % (Path.home() / ("AppData/Local/Temp/cbhard_" + str(os.getpid()))),
           "--hide-scrollbars", "--force-device-scale-factor=%d" % SCALE,
           "--window-size=%d,%d" % (PAGE_WIDTH, page_height),
           "--virtual-time-budget=12000",
           "--screenshot=%s" % shot, tmp_html.as_uri()]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    if not shot.exists():
        sys.exit("Chrome 渲染失败：未生成截图")


def insert_before_last(html, tag, payload):
    """只在最后一次出现处插入（库代码里也可能含 </body> / </head>）。"""
    idx = html.rfind(tag)
    if idx == -1:
        sys.exit("未找到 %s" % tag)
    return html[:idx] + payload + html[idx:]


def main():
    html = SRC_HTML.read_text(encoding="utf-8")
    ids, heights = parse_containers(html)
    print("解析到 %d 个图表容器：%s" % (len(ids), {c: heights[c] for c in ids}))

    tops, y = {}, 0
    for c in ids:
        tops[c] = y
        y += heights[c] + GAP
    page_height = y + 60

    # 1) 渲染仅图表页（</head> 注入同样走 rfind）
    tmp_html = OUT_HTML.parent / "_chartonly.html"
    tmp_html.write_text(insert_before_last(html, "</head>",
                                           build_chart_only_css(ids, heights, tops)),
                        encoding="utf-8")
    shot = OUT_HTML.parent / "_chartonly_render.png"
    render(tmp_html, shot, page_height)
    img = Image.open(shot).convert("RGB")
    print("[1/3] 渲染完成 %dx%d" % img.size)

    # 2) 按固定坐标切图
    x0, x1 = PAD_LEFT * SCALE, (PAGE_WIDTH - PAD_LEFT) * SCALE
    paths = []
    for i, c in enumerate(ids, 1):
        y0, y1 = tops[c] * SCALE, (tops[c] + heights[c]) * SCALE
        crop = img.crop((x0, y0, x1, y1))
        ratio = IMG_WIDTH / crop.width
        crop = crop.resize((IMG_WIDTH, max(1, int(crop.height * ratio))), Image.LANCZOS)
        p = OUT_HTML.parent / ("_fallback_%d.png" % i)
        crop.save(p, optimize=True)
        paths.append(p)
    print("[2/3] 已切出 %d 张图，合计 %.0f KB"
          % (len(paths), sum(p.stat().st_size for p in paths) / 1024))

    # 3) 内联兜底图 + 注入移除逻辑
    out = insert_before_last(html, "</head>",
                             "\n<style>\n  .chart img.cfb { width:100%; height:100%;"
                             " object-fit:contain; display:block; }\n</style>\n")
    for c, p in zip(ids, paths):
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        out, n = re.subn(r'(<div id="%s" class="chart[^"]*"[^>]*>)' % c,
                         lambda m: m.group(1)
                         + '<img class="cfb" alt="图表（静态兜底图）" src="data:image/png;base64,%s">' % b64,
                         out, count=1)
        if n != 1:
            sys.exit("容器 %s 注入失败" % c)
    out = insert_before_last(out, "</body>",
                             REMOVE_FALLBACK_JS.replace("CHARTS_TOTAL", str(len(ids))))
    OUT_HTML.write_text(out, encoding="utf-8")
    print("[3/3] 已输出 %s（%.2f MB）" % (OUT_HTML, OUT_HTML.stat().st_size / 1024 / 1024))

    # 自检（02 作业教训：注入后必须验结构）
    checks = {
        "兜底图数量正确": out.count('class="cfb"') == len(ids),
        "移除逻辑注入 1 次": out.count("静态兜底图") == len(ids) + 1,
        # 注入动作本身新增 1 个 <script>（兜底移除逻辑），故期望为原数量 + 1；
        # 若注入导致库代码内标签破坏，该数值会异常
        "script 标签数 = 原数量 + 1": out.count("<script") == html.count("<script") + 1,
        "占位符无残留": "__T_" not in out and "__DATA_JSON__" not in out,
        "文件收尾完好": out.rstrip().endswith("</html>"),
    }
    for k, v in checks.items():
        print("[自检] %s: %s" % (k, "通过" if v else "失败"))
    if not all(checks.values()):
        sys.exit("自检未通过")
    print("完成。请做双模式验证（JS 开/关各渲染一次）。")


if __name__ == "__main__":
    main()
