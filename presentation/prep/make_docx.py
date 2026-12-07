"""Build Progress_Presentation_Prep.docx from Progress_Presentation_Prep.html.

Standard library only (html.parser + zipfile), because macOS textutil drops tables
when it writes .docx. Supports the small HTML subset the prep file uses: h1-h3, p
(classes "say" and "small"), ul/ol/li, table/tr/th/td, b and a.

Usage: python3 make_docx.py   (run inside presentation/prep)
"""
import zipfile
from html.parser import HTMLParser
from xml.sax.saxutils import escape

SRC = "Progress_Presentation_Prep.html"
OUT = "Progress_Presentation_Prep.docx"


class Block:
    def __init__(self, kind, cls=""):
        self.kind, self.cls, self.runs = kind, cls, []  # runs: (text, bold)


class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []        # paragraphs and tables in order
        self.cur = None         # current Block
        self.bold = 0
        self.skip = 0           # inside <style>/<title>
        self.lists = []         # stack of ["ul"|"ol", counter]
        self.table = None       # list of rows; row = list of (Block, is_header)
        self.cell = None
        self.in_body = False

    def start_block(self, kind, cls=""):
        self.cur = Block(kind, cls)

    def end_block(self):
        if self.cur is not None and "".join(t for t, _ in self.cur.runs).strip():
            if self.cell is not None:
                self.cell[0].runs += ([("\n", False)] if self.cell[0].runs else []) + self.cur.runs
            else:
                self.blocks.append(self.cur)
        self.cur = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("style", "title"):
            self.skip += 1
        elif tag == "body":
            self.in_body = True
        elif tag in ("h1", "h2", "h3", "p"):
            self.start_block(tag, a.get("class", ""))
        elif tag in ("ul", "ol"):
            self.lists.append([tag, 0])
        elif tag == "li":
            self.lists[-1][1] += 1
            kind, n = self.lists[-1]
            self.start_block("li")
            self.cur.runs.append(("• " if kind == "ul" else f"{n}. ", False))
        elif tag == "table":
            self.table = []
        elif tag == "tr":
            self.table.append([])
        elif tag in ("td", "th"):
            self.cell = (Block("cell"), tag == "th", a.get("colspan"))
            self.start_block("cellpara")
        elif tag == "b":
            self.bold += 1

    def handle_endtag(self, tag):
        if tag in ("style", "title"):
            self.skip -= 1
        elif tag in ("h1", "h2", "h3", "p", "li"):
            self.end_block()
        elif tag in ("ul", "ol"):
            self.lists.pop()
        elif tag in ("td", "th"):
            self.end_block()
            self.table[-1].append(self.cell)
            self.cell = None
        elif tag == "table":
            self.blocks.append(("table", self.table))
            self.table = None
        elif tag == "b":
            self.bold -= 1

    def handle_data(self, data):
        if self.skip or not self.in_body or self.cur is None:
            return
        text = " ".join(data.split())
        if not text:
            if data and self.cur.runs and not self.cur.runs[-1][0].endswith(" "):
                self.cur.runs.append((" ", False))
            return
        if data[:1].isspace() and self.cur.runs and not self.cur.runs[-1][0].endswith((" ", "\n")):
            text = " " + text
        if data[-1:].isspace():
            text += " "
        self.cur.runs.append((text, self.bold > 0))


def run_xml(text, bold=False, size=None, color=None):
    props = ""
    if bold:
        props += "<w:b/>"
    if color:
        props += f'<w:color w:val="{color}"/>'
    if size:
        props += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    parts = text.split("\n")
    out = []
    for i, part in enumerate(parts):
        if i:
            out.append(f"<w:r><w:rPr>{props}</w:rPr><w:br/></w:r>")
        if part:
            out.append(f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)


def para_xml(block):
    k, cls = block.kind, block.cls
    ppr, size, color, allbold = "", None, None, False
    if k == "h1":
        ppr, size, color, allbold = '<w:spacing w:after="120"/>', 36, "1B3B6F", True
    elif k == "h2":
        ppr = ('<w:keepNext/><w:spacing w:before="360" w:after="120"/>'
               '<w:pBdr><w:bottom w:val="single" w:sz="12" w:space="2" w:color="1B3B6F"/></w:pBdr>')
        size, color, allbold = 28, "1B3B6F", True
    elif k == "h3":
        ppr, size, allbold = '<w:keepNext/><w:spacing w:before="240" w:after="80"/>', 23, True
    elif k == "li":
        ppr = '<w:spacing w:after="60"/><w:ind w:left="360" w:hanging="240"/>'
    elif cls == "say":
        ppr = ('<w:spacing w:after="140"/><w:shd w:val="clear" w:color="auto" w:fill="F3F2F2"/>'
               '<w:pBdr><w:left w:val="single" w:sz="18" w:space="6" w:color="1EA896"/></w:pBdr>'
               '<w:ind w:left="160"/>')
    elif cls == "small":
        ppr, size, color = '<w:spacing w:after="120"/>', 19, "5F5B58"
    else:
        ppr = '<w:spacing w:after="140"/>'
    runs = "".join(run_xml(t.rstrip("\n") if i == len(block.runs) - 1 else t, b or allbold, size, color)
                   for i, (t, b) in enumerate(block.runs))
    return f"<w:p><w:pPr>{ppr}</w:pPr>{runs}</w:p>"


def table_xml(rows):
    ncols = max(sum(int(c[2] or 1) for c in r) for r in rows)
    width = 9638  # A4 text width in twentieths of a point (17 cm)
    grid = "".join(f'<w:gridCol w:w="{width // ncols}"/>' for _ in range(ncols))
    border = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="9C9894"/>'
    borders = "".join(border.format(s) for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="{width}" w:type="dxa"/><w:tblBorders>{borders}</w:tblBorders>'
           '<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
           '<w:bottom w:w="40" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
           f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
    for r in rows:
        header = all(c[1] for c in r)
        out.append("<w:tr>" + ("<w:trPr><w:tblHeader/></w:trPr>" if header else ""))
        for block, is_th, span in r:
            span = int(span or 1)
            tcpr = f'<w:tcW w:w="{width // ncols * span}" w:type="dxa"/>'
            if span > 1:
                tcpr += f'<w:gridSpan w:val="{span}"/>'
            if is_th:
                tcpr += '<w:shd w:val="clear" w:color="auto" w:fill="E3E8F0"/>'
            runs = "".join(run_xml(t, b or is_th, 19) for t, b in block.runs)
            out.append(f'<w:tc><w:tcPr>{tcpr}</w:tcPr><w:p><w:pPr><w:spacing w:after="0"/></w:pPr>{runs}</w:p></w:tc>')
        out.append("</w:tr>")
    out.append('</w:tbl><w:p><w:pPr><w:spacing w:after="80"/></w:pPr></w:p>')
    return "".join(out)


def main():
    p = Parser()
    p.feed(open(SRC, encoding="utf-8").read())
    body = "".join(table_xml(b[1]) if isinstance(b, tuple) else para_xml(b) for b in p.blocks)
    doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           f'<w:body>{body}<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
           '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="567" w:footer="567" w:gutter="0"/>'
           '</w:sectPr></w:body></w:document>')
    styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
              '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial" w:eastAsia="Arial"/>'
              '<w:color w:val="201E1D"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:rPrDefault>'
              '<w:pPrDefault><w:pPr><w:spacing w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
              '</w:styles>')
    ctypes = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
              '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
              '<Default Extension="xml" ContentType="application/xml"/>'
              '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
              '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
              '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>')
    docrels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
               '</Relationships>')
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ctypes)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", doc)
        z.writestr("word/_rels/document.xml.rels", docrels)
        z.writestr("word/styles.xml", styles)
    n_tables = sum(isinstance(b, tuple) for b in p.blocks)
    print(f"wrote {OUT}: {len(p.blocks)} blocks, {n_tables} tables")


if __name__ == "__main__":
    main()
