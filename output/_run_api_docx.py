# -*- coding: utf-8 -*-
"""API 文档 Stage 3：HTML -> DOCX（复用 html2docx 隔离环境）。"""
import os
import subprocess
import sys

VENV_PY = r"C:\Users\高永健\.workbuddy\binaries\python\envs\html2docx\Scripts\python.exe"
PLUGIN = r"C:\Users\高永健\.workbuddy\plugins\cache\workbuddy-builtin\tencent-docx\5.5.6-wb.38337834.g5f969292.h4918b5ced607"
SCRIPTS = os.path.join(PLUGIN, "skills", "html-to-docx", "scripts")

BASE = r"D:\PythonProjects\recommender_project\output\api-doc-20260921"
HTML = os.path.join(BASE, "stage2", "formatted-电商推荐服务API接口文档.html")
OUT_DIR = os.path.join(BASE, "stage3")
OUT = os.path.join(OUT_DIR, "电商推荐服务API接口文档（含自测验收）.docx")

os.makedirs(OUT_DIR, exist_ok=True)
assert os.path.exists(HTML), "HTML 不存在"

proc = subprocess.run(
    [VENV_PY, "-m", "html_to_docx", "convert", HTML, "-o", OUT, "--page-size", "A4"],
    cwd=SCRIPTS, capture_output=True, text=True, encoding="utf-8", errors="replace")

print("[exit]", proc.returncode)
print("[stdout]", proc.stdout)
print("[stderr]", proc.stderr)
print("[result]", "OK size_bytes = %d" % os.path.getsize(OUT) if os.path.exists(OUT) else "FAIL")
sys.exit(0 if proc.returncode == 0 and os.path.exists(OUT) else 1)
