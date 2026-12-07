"""Pure-Python OpenXML (.pptx) 16:9 Widescreen Presentation Builder with Korean UTF-8 & Speaker Notes."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
from xml.sax.saxutils import escape

from PIL import Image

SLIDE_W = 12192000  # 13.333 in
SLIDE_H = 6858000   # 7.5 in
EMU_PER_IN = 914400


def _esc(text: str) -> str:
    return escape(str(text), {'"': "&quot;", "'": "&apos;"})


@dataclass
class TextBoxSpec:
    x: float
    y: float
    w: float
    h: float
    paragraphs: List[Tuple[str, int, bool, str]]  # (text, font_pt, bold, hex_color)
    fill_hex: Optional[str] = None
    border_hex: Optional[str] = None
    accent_top_hex: Optional[str] = None
    valign: str = "t"
    align: str = "l"
    margin_in: float = 0.12


@dataclass
class TableSpec:
    x: float
    y: float
    w: float
    h: float
    headers: List[str]
    rows: List[List[str]]
    col_widths_frac: Optional[List[float]] = None
    font_pt: int = 10
    header_fill: str = "0F172A"
    highlight_row_idx: Optional[int] = None


@dataclass
class ImageSpec:
    x: float
    y: float
    w: float
    h: float
    path: Path


@dataclass
class SlideSpec:
    title: str
    section_tag: str
    subtitle: str = ""
    is_cover: bool = False
    text_boxes: List[TextBoxSpec] = field(default_factory=list)
    tables: List[TableSpec] = field(default_factory=list)
    images: List[ImageSpec] = field(default_factory=list)
    footer_takeaway: str = ""
    speaker_notes: str = ""


class PptxDeckBuilder:
    """Build a valid OpenXML .pptx presentation package from SlideSpec definitions."""

    def __init__(self, slides: List[SlideSpec]) -> None:
        self.slides = slides
        self._shape_id = 2

    def _next_id(self) -> int:
        val = self._shape_id
        self._shape_id += 1
        return val

    def _rect_xml(
        self,
        x_emu: int,
        y_emu: int,
        w_emu: int,
        h_emu: int,
        fill_hex: str,
        border_hex: Optional[str] = None,
    ) -> str:
        sid = self._next_id()
        ln_xml = (
            f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill></a:ln>'
            if border_hex
            else "<a:ln><a:noFill/></a:ln>"
        )
        return f"""<p:sp>
  <p:nvSpPr>
    <p:cNvPr id="{sid}" name="Rect{sid}"/>
    <p:cNvSpPr/>
    <p:nvPr/>
  </p:nvSpPr>
  <p:spPr>
    <a:xfrm><a:off x="{x_emu}" y="{y_emu}"/><a:ext cx="{w_emu}" cy="{h_emu}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
    <a:solidFill><a:srgbClr val="{fill_hex}"/></a:solidFill>
    {ln_xml}
  </p:spPr>
</p:sp>"""

    def _textbox_xml(self, tb: TextBoxSpec) -> str:
        sid = self._next_id()
        x = int(tb.x * EMU_PER_IN)
        y = int(tb.y * EMU_PER_IN)
        w = int(tb.w * EMU_PER_IN)
        h = int(tb.h * EMU_PER_IN)
        m = int(tb.margin_in * EMU_PER_IN)

        fill_xml = (
            f'<a:solidFill><a:srgbClr val="{tb.fill_hex}"/></a:solidFill>'
            if tb.fill_hex
            else "<a:noFill/>"
        )
        ln_xml = (
            f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{tb.border_hex}"/></a:solidFill></a:ln>'
            if tb.border_hex
            else "<a:ln><a:noFill/></a:ln>"
        )

        paras_xml = []
        for text, font_pt, bold, color in tb.paragraphs:
            b_attr = ' b="1"' if bold else ' b="0"'
            sz = int(font_pt * 100)
            paras_xml.append(
                f"""<a:p>
  <a:pPr algn="{tb.align}" marL="0" indent="0">
    <a:spcBef><a:spcPts val="200"/></a:spcBef>
    <a:spcAft><a:spcPts val="200"/></a:spcAft>
  </a:pPr>
  <a:r>
    <a:rPr lang="ko-KR" sz="{sz}"{b_attr} dirty="0">
      <a:solidFill><a:srgbClr val="{color}"/></a:solidFill>
      <a:latin typeface="Malgun Gothic"/>
      <a:ea typeface="Malgun Gothic"/>
    </a:rPr>
    <a:t>{_esc(text)}</a:t>
  </a:r>
</a:p>"""
            )
        if not paras_xml:
            paras_xml.append("<a:p><a:endParaRPr lang=\"ko-KR\" sz=\"1200\"/></a:p>")

        accent_xml = ""
        if tb.accent_top_hex:
            accent_xml = self._rect_xml(x, y, w, int(0.055 * EMU_PER_IN), tb.accent_top_hex)

        main_xml = f"""<p:sp>
  <p:nvSpPr>
    <p:cNvPr id="{sid}" name="TextBox{sid}"/>
    <p:cNvSpPr txBox="1"/>
    <p:nvPr/>
  </p:nvSpPr>
  <p:spPr>
    <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
    {fill_xml}
    {ln_xml}
  </p:spPr>
  <p:txBody>
    <a:bodyPr wrap="square" lIns="{m}" rIns="{m}" tIns="{m}" bIns="{m}" anchor="{tb.valign}"/>
    <a:lstStyle/>
    {"".join(paras_xml)}
  </p:txBody>
</p:sp>"""
        return main_xml + accent_xml

    def _table_xml(self, tbl: TableSpec) -> str:
        sid = self._next_id()
        x = int(tbl.x * EMU_PER_IN)
        y = int(tbl.y * EMU_PER_IN)
        w = int(tbl.w * EMU_PER_IN)
        h = int(tbl.h * EMU_PER_IN)
        n_cols = len(tbl.headers)
        n_rows = 1 + len(tbl.rows)

        if tbl.col_widths_frac and len(tbl.col_widths_frac) == n_cols:
            fracs = [f / sum(tbl.col_widths_frac) for f in tbl.col_widths_frac]
        else:
            fracs = [1.0 / n_cols] * n_cols
        col_ws = [int(w * f) for f in fracs]
        col_ws[-1] += w - sum(col_ws)
        row_h = max(int(0.24 * EMU_PER_IN), h // max(1, n_rows))

        grid_cols = "".join(f'<a:gridCol w="{cw}"/>' for cw in col_ws)
        sz = int(tbl.font_pt * 100)

        def _cell(txt: str, fill: str, txt_col: str, bold: bool, align: str = "ctr") -> str:
            b_attr = ' b="1"' if bold else ' b="0"'
            return f"""<a:tc>
  <a:txBody>
    <a:bodyPr wrap="square" lIns="45720" rIns="45720" tIns="22860" bIns="22860" anchor="ctr"/>
    <a:lstStyle/>
    <a:p>
      <a:pPr algn="{align}"/>
      <a:r>
        <a:rPr lang="ko-KR" sz="{sz}"{b_attr} dirty="0">
          <a:solidFill><a:srgbClr val="{txt_col}"/></a:solidFill>
          <a:latin typeface="Malgun Gothic"/>
          <a:ea typeface="Malgun Gothic"/>
        </a:rPr>
        <a:t>{_esc(txt)}</a:t>
      </a:r>
    </a:p>
  </a:txBody>
  <a:tcPr anchor="ctr">
    <a:lnL w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnL>
    <a:lnR w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnR>
    <a:lnT w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnT>
    <a:lnB w="6350"><a:solidFill><a:srgbClr val="CBD5E1"/></a:solidFill></a:lnB>
    <a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>
  </a:tcPr>
</a:tc>"""

        trs = []
        hdr_cells = "".join(_cell(hd, tbl.header_fill, "FFFFFF", True, "ctr") for hd in tbl.headers)
        trs.append(f'<a:tr h="{row_h}">{hdr_cells}</a:tr>')
        for r_idx, row in enumerate(tbl.rows):
            is_hi = tbl.highlight_row_idx is not None and r_idx == tbl.highlight_row_idx
            fill = "DBEAFE" if is_hi else ("F1F5F9" if r_idx % 2 == 1 else "FFFFFF")
            row_cells = "".join(
                _cell(val, fill, "0F172A", is_hi or c_idx == 0, "l" if c_idx == 0 else "ctr")
                for c_idx, val in enumerate(row)
            )
            trs.append(f'<a:tr h="{row_h}">{row_cells}</a:tr>')

        return f"""<p:graphicFrame>
  <p:nvGraphicFramePr>
    <p:cNvPr id="{sid}" name="Table{sid}"/>
    <p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr>
    <p:nvPr/>
  </p:nvGraphicFramePr>
  <p:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></p:xfrm>
  <a:graphic>
    <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">
      <a:tbl>
        <a:tblPr firstRow="1" bandRow="1"/>
        <a:tblGrid>{grid_cols}</a:tblGrid>
        {"".join(trs)}
      </a:tbl>
    </a:graphicData>
  </a:graphic>
</p:graphicFrame>"""

    def _pic_xml(self, img: ImageSpec, rel_id: str) -> str:
        sid = self._next_id()
        with Image.open(img.path) as im:
            px_w, px_h = im.size
        box_w = int(img.w * EMU_PER_IN)
        box_h = int(img.h * EMU_PER_IN)
        scale = min(box_w / px_w, box_h / px_h)
        w_emu = int(px_w * scale)
        h_emu = int(px_h * scale)
        x_emu = int(img.x * EMU_PER_IN) + (box_w - w_emu) // 2
        y_emu = int(img.y * EMU_PER_IN) + (box_h - h_emu) // 2

        # Subtle white frame behind image
        frame = self._rect_xml(
            int(img.x * EMU_PER_IN),
            int(img.y * EMU_PER_IN),
            box_w,
            box_h,
            "FFFFFF",
            border_hex="CBD5E1",
        )
        pic = f"""<p:pic>
  <p:nvPicPr>
    <p:cNvPr id="{sid}" name="Image{sid}"/>
    <p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>
    <p:nvPr/>
  </p:nvPicPr>
  <p:blipFill>
    <a:blip r:embed="{rel_id}"/>
    <a:stretch><a:fillRect/></a:stretch>
  </p:blipFill>
  <p:spPr>
    <a:xfrm><a:off x="{x_emu}" y="{y_emu}"/><a:ext cx="{w_emu}" cy="{h_emu}"/></a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
  </p:spPr>
</p:pic>"""
        return frame + pic

    def _build_slide_xml(self, slide_idx: int, spec: SlideSpec, img_rels: List[Tuple[ImageSpec, str]]) -> str:
        self._shape_id = 2
        shapes = []

        if spec.is_cover:
            shapes.append(self._rect_xml(0, 0, SLIDE_W, SLIDE_H, "0F172A"))
            shapes.append(self._rect_xml(0, 0, int(0.18 * EMU_PER_IN), SLIDE_H, "2563EB"))
            shapes.append(self._rect_xml(int(0.18 * EMU_PER_IN), 0, int(0.06 * EMU_PER_IN), SLIDE_H, "D97706"))
        else:
            # Light canvas + dark navy header banner
            shapes.append(self._rect_xml(0, 0, SLIDE_W, SLIDE_H, "F8FAFC"))
            shapes.append(self._rect_xml(0, 0, SLIDE_W, int(0.95 * EMU_PER_IN), "0F172A"))
            shapes.append(self._rect_xml(0, int(0.95 * EMU_PER_IN), SLIDE_W, int(0.05 * EMU_PER_IN), "2563EB"))

            # Section badge & Title
            shapes.append(self._textbox_xml(TextBoxSpec(
                x=0.45, y=0.08, w=9.8, h=0.30,
                paragraphs=[(spec.section_tag, 10, True, "60A5FA")],
                margin_in=0.02,
            )))
            shapes.append(self._textbox_xml(TextBoxSpec(
                x=0.45, y=0.35, w=11.0, h=0.55,
                paragraphs=[(spec.title, 20, True, "FFFFFF")],
                margin_in=0.02,
            )))
            shapes.append(self._textbox_xml(TextBoxSpec(
                x=11.75, y=0.25, w=1.2, h=0.45,
                paragraphs=[(f"{slide_idx} / {len(self.slides)}", 12, True, "FFFFFF")],
                fill_hex="1E3A8A",
                align="ctr",
                valign="ctr",
                margin_in=0.04,
            )))

        for tb in spec.text_boxes:
            shapes.append(self._textbox_xml(tb))
        for tbl in spec.tables:
            shapes.append(self._table_xml(tbl))
        for img, rel_id in img_rels:
            shapes.append(self._pic_xml(img, rel_id))

        if not spec.is_cover and spec.footer_takeaway:
            shapes.append(self._textbox_xml(TextBoxSpec(
                x=0.45,
                y=6.92,
                w=12.43,
                h=0.44,
                paragraphs=[(spec.footer_takeaway, 10, True, "1E3A8A")],
                fill_hex="EFF6FF",
                border_hex="93C5FD",
                valign="ctr",
                margin_in=0.08,
            )))

        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr>
        <p:cNvPr id="1" name=""/>
        <p:cNvGrpSpPr/>
        <p:nvPr/>
      </p:nvGrpSpPr>
      <p:grpSpPr>
        <a:xfrm>
          <a:off x="0" y="0"/>
          <a:ext cx="0" cy="0"/>
          <a:chOff x="0" y="0"/>
          <a:chExt cx="0" cy="0"/>
        </a:xfrm>
      </p:grpSpPr>
      {"".join(shapes)}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""

    def _build_notes_xml(self, notes_text: str) -> str:
        paras = "".join(
            f"""<a:p><a:r><a:rPr lang="ko-KR" sz="1200" dirty="0"/><a:t>{_esc(line)}</a:t></a:r></a:p>"""
            for line in (notes_text.splitlines() or [""])
        )
        return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
         xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
         xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="2" name="Notes Placeholder"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>
        <p:spPr/>
        <p:txBody><a:bodyPr/><a:lstStyle/>{paras}</p:txBody>
      </p:sp>
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:notes>"""

    def save(self, out_path: Path) -> None:
        """Write complete OpenXML .pptx archive."""
        media_map: dict[Path, str] = {}
        media_counter = 1
        for s in self.slides:
            for img in s.images:
                if img.path not in media_map:
                    media_map[img.path] = f"image{media_counter}.png"
                    media_counter += 1

        n_slides = len(self.slides)
        overrides = [
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
            '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
            '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
        ]
        for i in range(1, n_slides + 1):
            overrides.append(
                f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            )
            overrides.append(
                f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
            )

        content_types = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  {"".join(overrides)}
</Types>"""

        root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"""

        sld_id_list = "".join(
            f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, n_slides + 1)
        )
        presentation_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                saveSubsetFonts="1">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:notesMasterIdLst><p:notesMasterId r:id="rId{n_slides + 2}"/></p:notesMasterIdLst>
  <p:sldIdLst>{sld_id_list}</p:sldIdLst>
  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>"""

        pres_rels_items = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        ]
        for i in range(1, n_slides + 1):
            pres_rels_items.append(
                f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            )
        pres_rels_items.append(
            f'<Relationship Id="rId{n_slides + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>'
        )
        pres_rels_items.append(
            f'<Relationship Id="rId{n_slides + 3}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>'
        )
        pres_rels = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  {"".join(pres_rels_items)}
</Relationships>"""

        slide_master = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    </p:spTree>
  </p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>"""

        slide_master_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""

        slide_layout = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
             type="blank" preserve="1">
  <p:cSld name="Blank">
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>"""

        slide_layout_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>"""

        notes_master = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:notesMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
               xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
               xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    </p:spTree>
  </p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
</p:notesMaster>"""

        notes_master_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""

        theme_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Office Theme">
  <a:themeElements>
    <a:clrScheme name="Office">
      <a:dk1><a:srgbClr val="0F172A"/></a:dk1>
      <a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="1E293B"/></a:dk2>
      <a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>
      <a:accent1><a:srgbClr val="2563EB"/></a:accent1>
      <a:accent2><a:srgbClr val="D97706"/></a:accent2>
      <a:accent3><a:srgbClr val="DC2626"/></a:accent3>
      <a:accent4><a:srgbClr val="0D9488"/></a:accent4>
      <a:accent5><a:srgbClr val="7C3AED"/></a:accent5>
      <a:accent6><a:srgbClr val="64748B"/></a:accent6>
      <a:hlink><a:srgbClr val="2563EB"/></a:hlink>
      <a:folHlink><a:srgbClr val="7C3AED"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="Office">
      <a:majorFont><a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/><a:cs typeface=""/></a:majorFont>
      <a:minorFont><a:latin typeface="Malgun Gothic"/><a:ea typeface="Malgun Gothic"/><a:cs typeface=""/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="Office">
      <a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
      <a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>"""

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("ppt/presentation.xml", presentation_xml)
            zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
            zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master)
            zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels)
            zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout)
            zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels)
            zf.writestr("ppt/notesMasters/notesMaster1.xml", notes_master)
            zf.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels", notes_master_rels)
            zf.writestr("ppt/theme/theme1.xml", theme_xml)

            for src_path, media_name in media_map.items():
                zf.write(src_path, f"ppt/media/{media_name}")

            for i, spec in enumerate(self.slides, start=1):
                rels = [
                    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>',
                    f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{i}.xml"/>',
                ]
                img_rels: List[Tuple[ImageSpec, str]] = []
                r_counter = 3
                for img in spec.images:
                    rid = f"rId{r_counter}"
                    r_counter += 1
                    media_name = media_map[img.path]
                    rels.append(
                        f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{media_name}"/>'
                    )
                    img_rels.append((img, rid))

                slide_xml = self._build_slide_xml(i, spec, img_rels)
                slide_rels_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  {"".join(rels)}
</Relationships>"""
                notes_xml = self._build_notes_xml(spec.speaker_notes)
                notes_rels_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{i}.xml"/>
</Relationships>"""

                zf.writestr(f"ppt/slides/slide{i}.xml", slide_xml)
                zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels_xml)
                zf.writestr(f"ppt/notesSlides/notesSlide{i}.xml", notes_xml)
                zf.writestr(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels", notes_rels_xml)
