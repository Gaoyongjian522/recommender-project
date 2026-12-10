# -*- coding: utf-8 -*-
"""
网页截图脚本
============
用 Chrome 无头模式对 7 个页面截图（供 Word 报告插入）：
  1  首页
  3  用户详情页（样本 16272 / 14288 / 12732）
  3  商品详情页（样本 22679 / 23174 / 22916）
"""
import os
import subprocess

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = r"D:\PythonProjects\recommender_project"
OUT = os.path.join(BASE, "screenshots")
os.makedirs(OUT, exist_ok=True)

BASE_URL = "http://127.0.0.1:5000"

# (文件名, 路径, 窗口高度)
PAGES = [
    ("01_首页.png",               "/",                 900),
    ("02_用户详情_16272.png",     "/user/16272",       1500),
    ("03_用户详情_14288.png",     "/user/14288",       1500),
    ("04_用户详情_12732.png",     "/user/12732",       1500),
    ("05_商品详情_22679.png",     "/product/22679",    1750),
    ("06_商品详情_23174.png",     "/product/23174",    1750),
    ("07_商品详情_22916.png",     "/product/22916",    1750),
]

for name, path, height in PAGES:
    out_path = os.path.join(OUT, name)
    cmd = [
        CHROME,
        "--headless=new",             # 新无头模式，渲染与真实浏览器一致
        "--disable-gpu",
        "--hide-scrollbars",          # 隐藏滚动条，截图干净
        f"--screenshot={out_path}",
        f"--window-size=1400,{height}",
        "--virtual-time-budget=8000", # 等待页面与字体渲染完成
        BASE_URL + path,
    ]
    subprocess.run(cmd, capture_output=True, timeout=60)
    ok = os.path.exists(out_path)
    print(("OK  " if ok else "FAIL") + " " + name)

print("[screenshots] 完成 ->", OUT)
