import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "BEV工程设计实践报告_20261105.md"
OUT = Path("C:/Users/dell/Desktop/BEV工程设计实践报告_20261105.docx")

INTRO = [
("前言", "近年来，倾斜摄影、无人机和多视角遥感影像为城市三维感知提供了丰富数据。将斜视图转换为指定下视相机图像，表面上是图像生成问题，实际上同时受到相机标定、空间高度、遮挡关系和视野覆盖的约束。若只使用二维图像特征或直接依赖生成模型，容易出现道路边缘错位、建筑纹理重影以及把立面纹理错误复制到屋顶等问题。"),
("项目介绍", "本项目围绕“基于几何与可见性感知 BEV 表征的多视角斜视到下视 RGB 生成”展开。项目输入是一组带内外参的斜视 RGB 图像，输出是指定目标相机下的透视下视 RGB 图像。工程目标不是先追求生成图像的视觉锐度，而是先建立可验证的几何闭环，再逐步加入学习式高度估计、多视角一致性、可见性融合和扩散细化。"),
("研究与工程问题", "项目需要回答三个问题：第一，数据中的相机坐标、深度和裁剪内参是否能够形成正确投影；第二，单视角和多视角模型是否能在训练区域以外保持空间对应；第三，新增视角带来的收益究竟来自高度估计、颜色覆盖还是遮挡处理。报告因此同时记录成功结果和失败结果，避免把小样本实验误写成最终性能结论。"),
("相关工作", "BEV 表征方法通常将图像特征沿预测深度提升到三维或伪三维空间，再通过目标视角查询生成输出。LSS 类方法提供了图像到空间体素的基本思路；FB-BEV 类方法强调面向目标视角的反向查询；多视角几何方法利用相机参数、深度和跨视角一致性减少错误对应；扩散模型则适合补充纹理和不可见区域。"),
("相关工作的适用边界", "本项目借鉴这些方法的工程思想，但当前原型不是任何单篇工作的复现，也不能仅凭模块组合宣称创新。真正的研究贡献需要在文献查重、严格数据协议、可见性消融和区域级测试中得到支持。当前阶段的价值在于建立可重复的几何、数据和实验基础。")
]

def para(text, style=None):
    p = "<w:p>"
    if style:
        p += f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
    p += '<w:r><w:t xml:space="preserve">' + escape(text) + "</w:t></w:r></w:p>"
    return p

def heading(text, level):
    return para(text, f"Heading{min(level,9)}")

def table(rows):
    out = ['<w:tbl><w:tblPr><w:tblBorders><w:top w:val="single" w:sz="4"/><w:left w:val="single" w:sz="4"/><w:bottom w:val="single" w:sz="4"/><w:right w:val="single" w:sz="4"/><w:insideH w:val="single" w:sz="4"/><w:insideV w:val="single" w:sz="4"/></w:tblBorders></w:tblPr>']
    for row in rows:
        out.append("<w:tr>")
        for cell in row:
            out.append("<w:tc><w:p><w:r><w:t>" + escape(cell.strip()) + "</w:t></w:r></w:p></w:tc>")
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)

def build_body():
    lines = MD.read_text(encoding="utf-8").splitlines()
    body = [para("工程设计实践报告", "Title"), para("基于几何与可见性感知 BEV 表征的多视角斜视到下视 RGB 生成", "Subtitle"), para("项目日期：2026年11月5日")]
    body.append(para("摘要：本项目从 WHU-OMVS 数据核验开始，完成了相机、深度、数据读取、几何验证、单视角 BEV、高度修正和三视角一致性原型。当前三视角模型优于同结构单视角模型，但尚未全面超过旧 BEV 基线；主要瓶颈仍是高度、遮挡和可见性。"))
    for title, text in INTRO:
        body += [heading(title, 1), para(text)]
    in_table = False
    rows = []
    for line in lines:
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            if in_table:
                body.append(table(rows)); rows=[]; in_table=False
            body.append(heading(line[3:].strip(), 1))
        elif line.startswith("### "):
            if in_table:
                body.append(table(rows)); rows=[]; in_table=False
            body.append(heading(line[4:].strip(), 2))
        elif line.startswith("|") and line.endswith("|"):
            cells = [x.strip() for x in line.strip("|").split("|")]
            if all(set(x) <= set("-: ") for x in cells):
                continue
            in_table = True; rows.append(cells)
        else:
            if in_table:
                body.append(table(rows)); rows=[]; in_table=False
            s=line.strip()
            if not s:
                continue
            if s.startswith("- "):
                body.append(para("• " + s[2:]))
            elif re.match(r"^d+.s+", s):
                body.append(para(s))
            elif s.startswith("~~~"):
                continue
            else:
                body.append(para(s))
    if in_table:
        body.append(table(rows))
    return "".join(body)

def write_docx():
    document = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{build_body()}<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr></w:body></w:document>'''
    styles = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:eastAsia="Microsoft YaHei"/><w:sz w:val="22"/></w:rPr></w:rPrDefault></w:docDefaults><w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:rPr><w:sz w:val="26"/></w:rPr></w:style>''' + ''.join(f'<w:style w:type="paragraph" w:styleId="Heading{i}"><w:name w:val="heading {i}"/><w:basedOn w:val="Normal"/><w:rPr><w:b/><w:sz w:val="{32-i*2}"/></w:rPr></w:style>' for i in range(1,10)) + '</w:styles>'
    rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'''
    docrels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>'''
    content = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>'''
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", styles)
        z.writestr("word/_rels/document.xml.rels", docrels)

if __name__ == "__main__":
    write_docx()
    print(OUT)
