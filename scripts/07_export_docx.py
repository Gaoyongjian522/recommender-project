# -*- coding: utf-8 -*-
"""
把 Embedding 实验报告的 Markdown 转成排版规范的 Word 文档。

设计要点：
  1. 纯离线转换 —— 图片以二进制嵌入 docx，文档单独发出去不会丢图
  2. 中文排版优先 —— 正文宋体、标题微软雅黑，并显式设置 eastAsia 字体，
     否则中文 Word 里英文字符会套用西文字体导致字形不一致
  3. 支持 Markdown 全语法子集：标题 / 表格 / 代码块 / 引用块 / 有序无序列表 /
     图片 / 行内粗体·斜体·行内代码
  4. 图片按页面可用宽度等比缩放，避免超宽溢出；配居中图题
  5. 自动追加页脚页码，便于打印后装订

用法：
    .venv\\Scripts\\python.exe scripts\\07_export_docx.py
"""

import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

from config.settings import EMBED_DIR, OUTPUT_DIR  # noqa: E402

# ============================== 样式常量 ==============================
FONT_ZH = "宋体"          # 正文中文字体
FONT_ZH_TITLE = "微软雅黑"  # 标题中文字体
FONT_EN = "Times New Roman"
FONT_CODE = "Consolas"

COLOR_PRIMARY = RGBColor(0x1F, 0x3A, 0x5F)   # 主色：深蓝
COLOR_ACCENT = RGBColor(0x1F, 0x6F, 0xBF)    # 次级标题色
COLOR_GRAY = RGBColor(0x5A, 0x5A, 0x5A)      # 说明文字

# A4 页面左右边距各 2.5cm，正文可用宽度 16cm，图片略收以保证留白
PAGE_WIDTH_CM = 21.0
MARGIN_CM = 2.5
MAX_IMG_WIDTH_CM = 15.5

SRC_MD = os.path.join(OUTPUT_DIR, "03_Embedding实验报告.md")
OUT_DOCX = os.path.join(OUTPUT_DIR, "03_Embedding实验报告.docx")


# ============================== 底层工具 ==============================
def set_font(run, name_zh=FONT_ZH, name_en=FONT_EN, size=None,
             bold=None, italic=None, color=None):
    """统一设置 run 的字体，并同时指定东亚字体（中文 Word 必需）。"""
    run.font.name = name_en
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name_zh)
    rfonts.set(qn("w:ascii"), name_en)
    rfonts.set(qn("w:hAnsi"), name_en)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_rich_text(paragraph, text, base_size=10.5, base_zh=FONT_ZH):
    """
    把含 Markdown 行内标记的文本写进段落。
    支持：**粗体**、*斜体*、`行内代码`
    """
    if text is None:
        return
    # 先切分 token，保留分隔符本身便于判断类型
    tokens = re.split(r"(\*\*.+?\*\*|`.+?`|\*[^*]+?\*)", text)
    for tk in tokens:
        if not tk:
            continue
        if tk.startswith("**") and tk.endswith("**") and len(tk) > 4:
            run = paragraph.add_run(tk[2:-2])
            set_font(run, name_zh=FONT_ZH_TITLE, size=base_size, bold=True)
        elif tk.startswith("`") and tk.endswith("`") and len(tk) > 2:
            run = paragraph.add_run(tk[1:-1])
            set_font(run, name_zh=FONT_CODE, name_en=FONT_CODE,
                     size=base_size - 0.5, color=RGBColor(0xB0, 0x3A, 0x2E))
        elif tk.startswith("*") and tk.endswith("*") and len(tk) > 2:
            run = paragraph.add_run(tk[1:-1])
            set_font(run, name_zh=base_zh, size=base_size, italic=True)
        else:
            run = paragraph.add_run(tk)
            set_font(run, name_zh=base_zh, size=base_size)


def set_paragraph_format(p, space_before=0, space_after=6, line_spacing=1.5,
                         first_line_indent=None, align=None):
    """统一设置段落格式：间距、行距、首行缩进、对齐。"""
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if first_line_indent is not None:
        pf.first_line_indent = Cm(first_line_indent)
    if align is not None:
        p.alignment = align


def shade_cell(cell, hex_color):
    """给表格单元格填充底色。"""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def shade_paragraph(p, hex_color):
    """给段落加底纹（代码块 / 引用块用）。"""
    ppr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_color)
    ppr.append(shd)


def add_left_bar(p, color="1F6FBF", size=18):
    """给段落左侧加竖线（引用块视觉标记）。"""
    ppr = p._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), str(size))
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), color)
    borders.append(left)
    ppr.append(borders)


def add_footer_page_number(doc):
    """在页脚插入居中页码。"""
    footer = doc.sections[0].footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_format(p, space_after=0, line_spacing=1.0)
    run = p.add_run()
    set_font(run, size=9, color=COLOR_GRAY)
    # Word 页码域：PAGE
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


# ============================== 内容渲染 ==============================
def add_heading(doc, text, level):
    """按层级添加标题。level: 1/2/3"""
    conf = {
        1: dict(size=20, color=COLOR_PRIMARY, before=0, after=14, align=WD_ALIGN_PARAGRAPH.CENTER),
        2: dict(size=15, color=COLOR_PRIMARY, before=16, after=8, align=WD_ALIGN_PARAGRAPH.LEFT),
        3: dict(size=12.5, color=COLOR_ACCENT, before=12, after=6, align=WD_ALIGN_PARAGRAPH.LEFT),
    }[level]
    p = doc.add_paragraph()
    set_paragraph_format(p, space_before=conf["before"], space_after=conf["after"],
                         line_spacing=1.3, align=conf["align"])
    run = p.add_run(text)
    set_font(run, name_zh=FONT_ZH_TITLE, size=conf["size"],
             bold=True, color=conf["color"])
    return p


def add_body(doc, text, indent=True):
    """正文段落，默认首行缩进 2 字符（0.74cm ≈ 10.5pt × 2）。"""
    p = doc.add_paragraph()
    set_paragraph_format(p, space_after=6, line_spacing=1.5,
                         first_line_indent=0.74 if indent else None)
    add_rich_text(p, text)
    return p


def add_bullet(doc, text, ordered=False, index=None, indent_level=0):
    """列表项。ordered=True 时用「1.」前缀，否则用项目符号。"""
    p = doc.add_paragraph()
    left = Cm(0.74 + indent_level * 0.8)
    set_paragraph_format(p, space_after=4, line_spacing=1.45)
    p.paragraph_format.left_indent = left
    prefix = "%s. " % index if ordered else "• "
    run = p.add_run(prefix)
    set_font(run, size=10.5, bold=ordered)
    add_rich_text(p, text)
    return p


def add_quote(doc, lines):
    """引用块：左竖线 + 浅灰底纹 + 小一号字。"""
    for i, raw in enumerate(lines):
        text = raw
        # 引用块内部的项目符号单独处理层级
        if text.startswith("- "):
            text = text[2:]
            p = doc.add_paragraph()
            set_paragraph_format(p, space_after=3, line_spacing=1.4)
            p.paragraph_format.left_indent = Cm(1.2)
            run = p.add_run("• ")
            set_font(run, size=10, color=COLOR_GRAY)
            add_rich_text(p, text, base_size=10)
        else:
            p = doc.add_paragraph()
            set_paragraph_format(p, space_after=4, line_spacing=1.45)
            p.paragraph_format.left_indent = Cm(0.6)
            add_rich_text(p, text, base_size=10)
        shade_paragraph(p, "F7F9FB")
        add_left_bar(p)
    return True


def add_code_block(doc, lines):
    """代码块：等宽字体 + 浅灰底纹 + 保留原始换行。"""
    for line in lines:
        p = doc.add_paragraph()
        set_paragraph_format(p, space_after=0, line_spacing=1.15)
        p.paragraph_format.left_indent = Cm(0.5)
        run = p.add_run(line if line else " ")
        set_font(run, name_zh=FONT_CODE, name_en=FONT_CODE, size=9.5,
                 color=RGBColor(0x1A, 0x1A, 0x1A))
        shade_paragraph(p, "F2F4F7")
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def calc_col_widths(header, body, total_cm=16.0, min_cm=1.7):
    """
    按各列内容的平均显示宽度，自适应分配列宽。

    权重取「平均宽度开平方根」：
      - 直接按长度分配会让「选择理由」这类长文本列吃掉全部空间；
      - 完全等宽又会让「取值」这种只有 1~5 个字符的列空占大量版面。
      - 开方是两者之间的折中，再配合 min_cm 下限兜底。

    宽度单位：中文/全角字符记 2，英文数字记 1。
    """
    def disp(s):
        return sum(2 if ord(ch) > 0x2000 else 1 for ch in str(s))

    n = len(header)
    sums = [disp(h) for h in header]
    counts = [1] * n
    for row in body:
        for i in range(min(n, len(row))):
            sums[i] += disp(row[i])
            counts[i] += 1

    avg = [s / float(c) for s, c in zip(sums, counts)]
    weights = [max(1.0, a) ** 0.5 for a in avg]
    total_w = sum(weights)
    widths = [w / total_w * total_cm for w in weights]

    # 迭代修正：把低于下限的列抬到下限，差额从较宽的列按比例扣除
    for _ in range(3):
        deficit = 0.0
        for i, w in enumerate(widths):
            if w < min_cm:
                deficit += min_cm - w
                widths[i] = min_cm
        if deficit <= 1e-6:
            break
        big = [i for i, w in enumerate(widths) if w > min_cm + 0.01]
        big_total = sum(widths[i] for i in big)
        if big_total <= deficit:
            break
        for i in big:
            widths[i] -= deficit * (widths[i] / big_total)
    return widths


def add_table(doc, rows):
    """
    Markdown 管道表格 → Word 表格。
    rows[0] 为表头，rows[1] 是分隔符行（跳过），其余为数据行。
    """
    header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    body = []
    for r in rows[2:]:
        body.append([c.strip() for c in r.strip().strip("|").split("|")])

    table = doc.add_table(rows=1 + len(body), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    tbl_pr = table._tbl.tblPr
    # 固定布局：不加这一条，Word 会忽略我们设定的列宽自行重排
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    # 收紧单元格内边距，把空间让给文字
    cell_mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", 25), ("left", 85), ("bottom", 25), ("right", 85)):
        el = OxmlElement("w:" + side)
        el.set(qn("w:w"), str(val))       # 单位 dxa：1/20 pt
        el.set(qn("w:type"), "dxa")
        cell_mar.append(el)
    tbl_pr.append(cell_mar)

    # 表头
    hdr = table.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        set_paragraph_format(p, space_before=2, space_after=2, line_spacing=1.2)
        add_rich_text(p, h, base_size=9.5)
        for run in p.runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            run.font.name = FONT_EN
            run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_ZH_TITLE)
        shade_cell(hdr[i], "1F6FBF")

    # 表头跨页重复：长表格翻页后仍能看清每列含义
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))

    # 数据行（隔行浅色，便于横向阅读）
    for ri, row in enumerate(body):
        cells = table.rows[ri + 1].cells
        for ci, val in enumerate(row):
            if ci >= len(cells):
                break
            cells[ci].text = ""
            p = cells[ci].paragraphs[0]
            set_paragraph_format(p, space_before=2, space_after=2, line_spacing=1.25)
            add_rich_text(p, val, base_size=9.5)
            if ri % 2 == 1:
                shade_cell(cells[ci], "F5F8FB")

    # 逐单元格写入计算好的列宽（python-docx 必须这样做才生效）
    widths = calc_col_widths(header, body)
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            if i < len(widths):
                cell.width = Cm(widths[i])

    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_image(doc, img_path, caption):
    """插入图片（等比缩放居中）+ 图题。"""
    if not os.path.exists(img_path):
        print("   [警告] 图片缺失，已跳过：%s" % img_path)
        p = doc.add_paragraph()
        set_paragraph_format(p, line_spacing=1.2, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_font(p.add_run("[图片缺失：%s]" % os.path.basename(img_path)),
                 size=9, color=RGBColor(0xC0, 0x39, 0x2B))
        return

    # 按页面可用宽度等比缩放，超高图片自然会跨页
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    ratio = h_px / float(w_px)
    width_cm = min(MAX_IMG_WIDTH_CM, w_px / 96.0 * 2.54)  # 先按 96dpi 估算
    if width_cm > MAX_IMG_WIDTH_CM:
        width_cm = MAX_IMG_WIDTH_CM
    height_cm = width_cm * ratio

    p = doc.add_paragraph()
    set_paragraph_format(p, space_before=8, space_after=2,
                         line_spacing=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
    p.add_run().add_picture(img_path, width=Cm(width_cm), height=Cm(height_cm))

    cap = doc.add_paragraph()
    set_paragraph_format(cap, space_after=10, line_spacing=1.2,
                         align=WD_ALIGN_PARAGRAPH.CENTER)
    set_font(cap.add_run(caption), name_zh=FONT_ZH, size=9.5,
             italic=True, color=COLOR_GRAY)


# ============================== 主流程 ==============================
def build_docx():
    """读取 Markdown 逐块解析，生成 docx。"""
    lines = io.open(SRC_MD, encoding="utf-8").read().splitlines()

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(PAGE_WIDTH_CM)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(MARGIN_CM)
    sec.right_margin = Cm(MARGIN_CM)
    sec.top_margin = Cm(2.4)
    sec.bottom_margin = Cm(2.2)

    # 正文默认字体
    style = doc.styles["Normal"]
    style.font.name = FONT_EN
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_ZH)

    add_footer_page_number(doc)

    i = 0
    n_img = 0
    n_table = 0
    ordered_counter = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()
        stripped = line.strip()

        # ---- 代码块（优先，避免内部 # 被当成标题）----
        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i].rstrip())
                i += 1
            i += 1
            add_code_block(doc, buf)
            continue

        # ---- 空行 ----
        if not stripped:
            ordered_counter = 0
            i += 1
            continue

        # ---- 水平分隔线：Word 中靠标题留白区分，直接跳过 ----
        if stripped in ("---", "***", "___"):
            ordered_counter = 0
            i += 1
            continue

        # ---- 标题 ----
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            add_heading(doc, m.group(2).strip(), min(level, 3))
            i += 1
            continue

        # ---- 图片 ----
        m = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m:
            caption, rel = m.group(1), m.group(2)
            # 图片文件名含中文，按 basename 重拼路径，规避不同系统的分隔符差异
            fname = rel.replace("\\", "/").split("/")[-1]
            add_image(doc, os.path.join(EMBED_DIR, fname), caption)
            n_img += 1
            i += 1
            continue

        # ---- 表格 ----
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(
                r"^\|[\s:\-\|]+\|$", lines[i + 1].strip()):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            add_table(doc, rows)
            n_table += 1
            continue

        # ---- 引用块 ----
        if stripped.startswith(">"):
            buf = []
            while i < len(lines):
                s = lines[i].strip()
                if s.startswith(">"):
                    buf.append(s.lstrip(">").strip())
                    i += 1
                elif not s:
                    # 引用内部允许空行分段
                    if i + 1 < len(lines) and lines[i + 1].strip().startswith(">"):
                        buf.append("")
                        i += 1
                    else:
                        break
                else:
                    break
            # 去掉引用块首尾的空行
            while buf and not buf[0]:
                buf.pop(0)
            while buf and not buf[-1]:
                buf.pop()
            add_quote(doc, buf)
            continue

        # ---- 有序列表 ----
        m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m:
            ordered_counter += 1
            add_bullet(doc, m.group(2), ordered=True, index=m.group(1))
            i += 1
            continue

        # ---- 无序列表 ----
        if re.match(r"^[-*+]\s+", stripped):
            add_bullet(doc, re.sub(r"^[-*+]\s+", "", stripped))
            i += 1
            continue

        # ---- 普通正文 ----
        add_body(doc, stripped)
        i += 1

    doc.save(OUT_DOCX)
    return OUT_DOCX, n_img, n_table


def main():
    if not os.path.exists(SRC_MD):
        sys.exit("未找到 Markdown 报告：%s\n请先运行 scripts\\06_gen_report.py" % SRC_MD)

    print("=" * 66)
    print("Embedding 实验报告 → Word 文档")
    print("=" * 66)
    print("\n[1/2] 解析 Markdown 并渲染 ...")
    out, n_img, n_table = build_docx()
    print("   嵌入图片 %d 张，转换表格 %d 个" % (n_img, n_table))

    print("\n[2/2] 输出文件")
    print("   %s（%.2f MB）" % (os.path.basename(out),
                               os.path.getsize(out) / 1024 / 1024))
    print("\n完成 ✅")


if __name__ == "__main__":
    main()
