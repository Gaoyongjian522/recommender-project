# -*- coding: utf-8 -*-
"""按 body 顺序输出 docx 的块级结构，定位图题/表题是否落地。"""
import os

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

BASE = r"D:\PythonProjects\recommender_project\output\recsys04-similar-items-20260921"
DOCX = os.path.join(BASE, "stage3", "【推荐系统】04_相似商品（协同过滤）.docx")
doc = Document(DOCX)


def iter_blocks(parent):
    body = parent.element.body
    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            yield Paragraph(child, parent)
        elif tag == "tbl":
            yield Table(child, parent)


n = 0
for b in iter_blocks(doc):
    n += 1
    if isinstance(b, Paragraph):
        t = b.text.strip().replace("\n", " / ")
        has_img = b._element.findall(
            ".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip"
        )
        flag = "[IMG]" if has_img else "      "
        print(f"{n:3d} P {flag} <{b.style.name}> {t[:70]}")
    else:
        print(f"{n:3d} T ---- TABLE {len(b.rows)}x{len(b.columns)} ----")
