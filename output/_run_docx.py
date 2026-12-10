# -*- coding: utf-8 -*-
"""Stage 3 runner: 调用 html-to-docx 把 Stage2 HTML 转为 docx（规避 shell 中文路径/引号问题）."""
import os
import subprocess
import sys

VENV_PY = r"C:\Users\高永健\.workbuddy\binaries\python\envs\html2docx\Scripts\python.exe"
PLUGIN = r"C:\Users\高永健\.workbuddy\plugins\cache\workbuddy-builtin\tencent-docx\5.5.6-wb.38337834.g5f969292.h4918b5ced607"
SCRIPTS = os.path.join(PLUGIN, "skills", "html-to-docx", "scripts")

BASE = r"D:\PythonProjects\recommender_project\output\recsys04-similar-items-20260921"
HTML = os.path.join(BASE, "stage2", "formatted-相似商品协同过滤实验报告.html")
OUT_DIR = os.path.join(BASE, "stage3")
OUT = os.path.join(OUT_DIR, "【推荐系统】04_相似商品（协同过滤）.docx")

os.makedirs(OUT_DIR, exist_ok=True)

print("[check] venv python exists:", os.path.exists(VENV_PY))
print("[check] html exists:", os.path.exists(HTML))

proc = subprocess.run(
    [VENV_PY, "-m", "html_to_docx", "convert", HTML, "-o", OUT, "--page-size", "A4"],
    cwd=SCRIPTS,
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="replace",
)

print("[exit]", proc.returncode)
print("[stdout]", proc.stdout)
print("[stderr]", proc.stderr)

if os.path.exists(OUT):
    print("[result] OK size_bytes =", os.path.getsize(OUT))
else:
    print("[result] FAIL: output not found")
    sys.exit(1)
