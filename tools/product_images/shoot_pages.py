# -*- coding: utf-8 -*-
"""用本机 Edge 无头模式给页面截图，用于视觉核对。

要点：
- 需要登录的页面（猜你喜欢）走「同源自动登录」：先访问 static/_autologin.html，
  它用隐藏表单 POST 到 /login，登录成功后 302 到 /guess，最终渲染的就是推荐流。
- 每个页面用独立的 user-data-dir，避免 cookie 串页。
- 输出写到文件，不依赖控制台（本机 PowerShell 不回传 stdout）。
"""
import os, sys, subprocess, shutil, time

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
# 项目根 = 本文件上溯两级（tools/product_images/ -> 项目根）
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "screenshots_new")
STATIC = os.path.join(ROOT, "static")
BASE = "http://127.0.0.1:5000"

AUTOLOGIN = """<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>auto login</title></head>
<body>
<form id="f" method="post" action="/login">
  <input type="hidden" name="username" value="__USER__">
  <input type="hidden" name="password" value="demo123">
</form>
<script>document.getElementById('f').submit();</script>
</body></html>
"""

PAGES = [
    ("01_登录页",           BASE + "/login",              None,      1440, 1000),
    ("02_首页",             BASE + "/",                   None,      1440, 1250),
    ("03_猜你喜欢",          BASE + "/static/_autologin.html", "user_a", 1440, 1500),
    ("04_商品详情_23199",    BASE + "/product/23199",      None,      1440, 1650),
    ("05_用户详情_16272",    BASE + "/user/16272",         None,      1440, 1150),
    ("06_技术设计文档",       BASE + "/docs/技术设计文档.html", None,   1440, 1400),
    ("07_猜你喜欢_用户C",    BASE + "/static/_autologin.html", "user_c", 1440, 1500),
]


def shoot(tag, url, user, w, h):
    profile = os.path.join(ROOT, "_work", "_edge", tag)
    shutil.rmtree(profile, ignore_errors=True)
    png = os.path.join(OUT, tag + ".png")
    if os.path.exists(png):
        os.remove(png)
    cmd = [EDGE, "--headless=new", "--disable-gpu", "--no-first-run",
           "--hide-scrollbars", "--force-device-scale-factor=1",
           "--user-data-dir=" + profile,
           "--window-size=%d,%d" % (w, h),
           "--virtual-time-budget=12000",
           "--screenshot=" + png, url]
    r = subprocess.run(cmd, capture_output=True, timeout=180)
    ok = os.path.exists(png)
    return ok, (os.path.getsize(png) if ok else 0), r.returncode


def main():
    os.makedirs(OUT, exist_ok=True)
    log = []
    for tag, url, user, w, h in PAGES:
        if user:
            with open(os.path.join(STATIC, "_autologin.html"), "w",
                      encoding="utf-8", newline="") as f:
                f.write(AUTOLOGIN.replace("__USER__", user))
        t0 = time.time()
        ok, size, rc = shoot(tag, url, user, w, h)
        log.append("%-12s ok=%-5s %8d B  rc=%d  %.1fs" % (tag, ok, size, rc, time.time() - t0))
    # 清理自动登录页面与临时浏览器 profile（每次截图都会新建，留着很占地方）
    p = os.path.join(STATIC, "_autologin.html")
    if os.path.exists(p):
        os.remove(p)
    shutil.rmtree(os.path.join(ROOT, "_work", "_edge"), ignore_errors=True)
    with open(os.path.join(ROOT, "_work", "_shoot_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log))


if __name__ == "__main__":
    main()
