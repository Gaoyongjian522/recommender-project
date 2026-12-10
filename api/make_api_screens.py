# -*- coding: utf-8 -*-
"""
Postman 风格验收截图生成
========================
读取 self_test.py 捕获的 captures.json（真实请求/响应），
为每个用例渲染一张 HTTP 客户端风格的卡片页面，
用 Chrome 无头模式截图，再用 Pillow 裁掉底部空白。

产物：output/api-doc-20260921/stage2/images/T{n}_xxx.png （供 Word 第四章引用）
"""
import html
import json
import os
import re
import subprocess

from PIL import Image

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = r"D:\PythonProjects\recommender_project"
IMG_DIR = os.path.join(BASE, "output", "api-doc-20260921", "stage2", "images")
TMP_DIR = os.path.join(IMG_DIR, "_cards")
os.makedirs(TMP_DIR, exist_ok=True)

with open(os.path.join(IMG_DIR, "captures.json"), encoding="utf-8") as f:
    CASES = json.load(f)

# ----------------------------------------------------------------------
# JSON 语法高亮：key 蓝、数字橙、布尔/null 紫、字符串深灰
# ----------------------------------------------------------------------
def highlight_json(obj) -> str:
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    text = html.escape(text)
    text = re.sub(r'(&quot;[^&]*?&quot;)(\s*:)', r'<span class="k">\1</span>\2', text)
    text = re.sub(r':\s*(-?\d+\.?\d*)', r': <span class="n">\1</span>', text)
    text = re.sub(r':\s*(true|false|null)', r': <span class="b">\1</span>', text)
    return text


METHOD_COLOR = {"GET": "#1565C0", "POST": "#2E7D32"}
STATUS_COLOR = lambda s: "#2E7D32" if s < 400 else "#C62828"

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: "Microsoft YaHei", sans-serif; background: #FFFFFF; padding: 18px 22px; width: 1000px; }}
  .card {{ border: 1px solid #E0E0E0; border-radius: 10px; overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
  .topbar {{ display: flex; align-items: center; gap: 10px; background: #F5F7FA;
            padding: 12px 16px; border-bottom: 1px solid #E0E0E0; }}
  .method {{ color: #FFF; font-weight: 700; font-size: 13px; padding: 4px 12px; border-radius: 5px; }}
  .url {{ font-family: Consolas, monospace; font-size: 14px; color: #212121; flex: 1;
         white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .status {{ font-weight: 700; font-size: 13px; padding: 4px 12px; border-radius: 5px; color: #FFF; }}
  .elapsed {{ font-size: 12px; color: #616161; }}
  .meta {{ padding: 12px 16px 4px; }}
  .case-id {{ display: inline-block; font-weight: 700; color: #1565C0; font-size: 14px; margin-right: 8px; }}
  .case-title {{ font-weight: 700; font-size: 15px; color: #212121; }}
  .expect {{ font-size: 12px; color: #616161; margin-top: 4px; }}
  .section-title {{ font-size: 12px; font-weight: 700; color: #616161; letter-spacing: 0.06em;
                   padding: 12px 16px 6px; }}
  table.hdrs {{ width: calc(100% - 32px); margin: 0 16px; border-collapse: collapse; font-size: 12px; }}
  table.hdrs td {{ border: 1px solid #EEEEEE; padding: 4px 10px; }}
  table.hdrs td:first-child {{ color: #616161; width: 190px; font-family: Consolas, monospace; }}
  table.hdrs td:last-child {{ font-family: Consolas, monospace; word-break: break-all; }}
  pre.body {{ margin: 0 16px 14px; background: #FAFBFC; border: 1px solid #EEEEEE; border-radius: 6px;
             padding: 12px 14px; font-family: Consolas, monospace; font-size: 12.5px; line-height: 1.55;
             white-space: pre-wrap; word-break: break-all; color: #37474F; }}
  pre.body .k {{ color: #1565C0; font-weight: 700; }}
  pre.body .n {{ color: #C62828; }}
  pre.body .b {{ color: #6A1B9A; font-weight: 700; }}
  .verdict {{ display: flex; align-items: center; gap: 10px; padding: 10px 16px;
             background: {verdict_bg}; border-top: 1px solid #E0E0E0; }}
  .verdict .tag {{ color: #FFF; font-weight: 700; font-size: 13px; padding: 3px 14px; border-radius: 5px;
                  background: {verdict_color}; }}
  .verdict .txt {{ font-size: 12.5px; color: #37474F; }}
</style></head><body>
  <div class="card">
    <div class="topbar">
      <span class="method" style="background:{method_bg}">{method}</span>
      <span class="url">{url}</span>
      <span class="status" style="background:{status_bg}">HTTP {status}</span>
      <span class="elapsed">{elapsed} ms</span>
    </div>
    <div class="meta">
      <span class="case-id">{case_id}</span><span class="case-title">{title}</span>
      <div class="expect">预期：{expect}</div>
    </div>
    <div class="section-title">REQUEST HEADERS</div>
    <table class="hdrs">{req_headers}</table>
    {req_body_block}
    <div class="section-title">RESPONSE</div>
    <table class="hdrs">{resp_headers}</table>
    <div class="section-title">RESPONSE BODY</div>
    <pre class="body">{resp_body}</pre>
    <div class="verdict"><span class="tag">{result}</span>
      <span class="txt">断言：业务码与 HTTP 状态码均符合预期 —— {verdict_text}</span></div>
  </div>
</body></html>"""


def headers_rows(hdrs: dict) -> str:
    return "".join("<tr><td>%s</td><td>%s</td></tr>" % (html.escape(k), html.escape(v))
                   for k, v in hdrs.items())


def est_height(case) -> int:
    req_lines = json.dumps(case["request_body"], ensure_ascii=False, indent=2).count("\n") + 1 \
        if case["request_body"] else 0
    resp_lines = json.dumps(case["response_json"], ensure_ascii=False, indent=2).count("\n") + 1
    hdr_lines = len(case["request_headers"]) + len(case["response_headers"])
    # 300 基础框架 + 每行约 19px + 保险余量（上限放宽，Pillow 会裁掉底部空白）
    return min(8000, 300 + (req_lines + resp_lines) * 19 + hdr_lines * 30 + 170)


passed_count = 0
for case in CASES:
    ok_run = case["result"] == "PASS"
    passed_count += ok_run
    req_body_block = ""
    if case["request_body"]:
        req_body_block = ('<div class="section-title">REQUEST BODY (application/json)</div>'
                          '<pre class="body">%s</pre>' % highlight_json(case["request_body"]))
    page = PAGE.format(
        method=case["method"], method_bg=METHOD_COLOR.get(case["method"], "#455A64"),
        url=html.escape(case["url"]),
        status=case["http_status"], status_bg=STATUS_COLOR(case["http_status"]),
        elapsed=case["elapsed_ms"],
        case_id=case["id"], title=html.escape(case["title"]), expect=html.escape(case["expect"]),
        req_headers=headers_rows(case["request_headers"]),
        req_body_block=req_body_block,
        resp_headers=headers_rows(case["response_headers"]),
        resp_body=highlight_json(case["response_json"]),
        result=case["result"],
        verdict_bg="#E8F5E9" if ok_run else "#FFEBEE",
        verdict_color="#2E7D32" if ok_run else "#C62828",
        verdict_text="与预期一致，用例通过" if ok_run else "与预期不符，需要排查",
    )
    html_path = os.path.join(TMP_DIR, case["id"] + ".html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(page)

    png_path = os.path.join(IMG_DIR, case["id"] + "_" + case["title"].replace("：", "_") + ".png")
    subprocess.run([
        CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--screenshot=" + png_path,
        "--window-size=1000,%d" % est_height(case),
        "--default-background-color=FFFFFFFF",
        "--virtual-time-budget=3000",
        "file:///" + html_path.replace("\\", "/"),
    ], capture_output=True, timeout=60)

    # Pillow 裁掉底部空白（扫描自下而上第一行非纯白像素）
    img = Image.open(png_path).convert("RGB")
    width, height = img.size
    px = img.load()
    bottom = height - 1
    while bottom > 10:
        row_has_content = any(px[x, bottom] != (255, 255, 255) for x in range(0, width, 4))
        if row_has_content:
            break
        bottom -= 1
    img.crop((0, 0, width, min(height, bottom + 26))).save(png_path)
    print("OK " + os.path.basename(png_path), img.size)

print("[screens] %d/%d PASS, done -> %s" % (passed_count, len(CASES), IMG_DIR))
