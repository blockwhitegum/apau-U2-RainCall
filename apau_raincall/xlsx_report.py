"""Write a small typed workbook using only zipfile and OOXML."""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .schemas import atomic_bytes

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
LINK = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
CONTENT = "http://schemas.openxmlformats.org/package/2006/content-types"
MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml."


@dataclass(frozen=True)
class Formula:
    expression: str
    result: int | float


@dataclass(frozen=True)
class Link:
    label: str
    url: str


def _element(tag, **attributes):
    return ET.Element(tag, {key: str(value) for key, value in attributes.items()})


def _add(parent, tag, **attributes):
    child = _element(tag, **attributes)
    parent.append(child)
    return child


def _xml(value):
    return ET.tostring(value, encoding="utf-8", xml_declaration=True)


def _column(number):
    result = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(ord("A") + remainder) + result
    return result


def _styles():
    root = _element("styleSheet", xmlns=MAIN)
    fonts = _add(root, "fonts", count=4)
    for weight, color, size, underline in (
            (False, "233B50", 10, False), (True, "233B50", 14, False), (True, "233B50", 10, False),
            (False, "336B87", 10, True)):
        font = _add(fonts, "font")
        _add(font, "sz", val=size)
        _add(font, "name", val="Helvetica Neue")
        _add(font, "color", rgb=f"FF{color}")
        if weight:
            _add(font, "b")
        if underline:
            _add(font, "u")
    fills = _add(root, "fills", count=3)
    for name in ("none", "gray125", "solid"):
        fill = _add(_add(fills, "fill"), "patternFill", patternType=name)
        if name == "solid":
            _add(fill, "fgColor", rgb="FFF2F2F2")
            _add(fill, "bgColor", indexed=64)
    borders = _add(root, "borders", count=2)
    for underlined in (False, True):
        border = _add(borders, "border")
        for key in ("left", "right", "top", "bottom", "diagonal"):
            element = _add(border, key, **({"style": "thin"} if underlined and key == "bottom" else {}))
            if underlined and key == "bottom":
                _add(element, "color", rgb="FFACC1CE")
    styles = _add(root, "cellStyleXfs", count=1)
    _add(styles, "xf", numFmtId=0, fontId=0, fillId=0, borderId=0)
    cell = _add(root, "cellXfs", count=7)
    for font, fill, border, numfmt, align, wrap in (
            (0, 0, 0, 0, "left", True), (1, 0, 1, 0, "left", False),
            (0, 0, 1, 0, "left", False), (2, 2, 0, 0, "center", True),
            (0, 0, 0, 4, "right", False), (3, 0, 0, 0, "left", False), (0, 0, 0, 3, "right", False)):
        xf = _add(cell, "xf", xfId=0, numFmtId=numfmt, fontId=font, fillId=fill, borderId=border,
                  applyNumberFormat=int(numfmt > 0), applyAlignment=1)
        _add(xf, "alignment", horizontal=align, vertical="center", wrapText=int(wrap))
    _add(_add(root, "cellStyles", count=1), "cellStyle", name="Normal", xfId=0, builtinId=0)
    return root


def _sheet(title, headers, widths, rows, *, freeze=False):
    last = _column(len(headers) + 1)
    links = _element("Relationships", xmlns=PKG)
    root = _element("worksheet", xmlns=MAIN, **{"xmlns:r": LINK})
    _add(root, "sheetPr").append(_element("pageSetUpPr", fitToPage=1))
    _add(root, "dimension", ref=f"A1:{last}{len(rows) + 5}")
    view = _add(_add(root, "sheetViews"), "sheetView", workbookViewId=0, showGridLines=0, zoomScale=100)
    if freeze:
        _add(view, "pane", ySplit=5, topLeftCell="A6", activePane="bottomLeft", state="frozen")
        _add(view, "selection", pane="bottomLeft", activeCell="B6", sqref="B6")
    _add(root, "sheetFormatPr", defaultRowHeight=14)
    cols = _add(root, "cols")
    for index, width in enumerate((2.83, *widths), 1):
        _add(cols, "col", min=index, max=index, width=width, customWidth=1, style=0)
    data = _add(root, "sheetData")
    link_objects = []

    def row(index, values, height=14, custom=None):
        record = _add(data, "row", r=index, ht=height, customHeight=1)
        for offset, value in enumerate(values, 2):
            address = f"{_column(offset)}{index}"
            payload = value.result if isinstance(value, Formula) else value
            format_id = custom[offset - 2] if custom else 5 if isinstance(value, Link) else (
                6 if isinstance(payload, int) else 4 if isinstance(payload, float) else 0)
            if value is None:
                continue
            cell = _add(record, "c", r=address, s=format_id)
            if isinstance(value, Formula):
                _add(cell, "f").text = value.expression
                _add(cell, "v").text = str(value.result)
            elif isinstance(value, (int, float)):
                _add(cell, "v").text = str(value)
            else:
                cell.set("t", "inlineStr")
                if isinstance(value, Link):
                    link_id = f"rId{len(link_objects) + 1}"
                    _add(links, "Relationship", Id=link_id, Type=LINK + "/hyperlink", Target=value.url, TargetMode="External")
                    link_objects.append((address, link_id))
                    value = value.label
                _add(_add(cell, "is"), "t", **{"xml:space": "preserve"}).text = value
        return record

    row(2, [title, *("" for _ in headers[1:])], height=22, custom=[1, *([2] * (len(headers) - 1))])
    row(5, headers, height=19, custom=[3] * len(headers))
    for index, values in enumerate(rows, 6):
        height = 30 if any(isinstance(item, str) and (len(item) > 49 or "\n" in item) for item in values) else 14
        row(index, values, height=height)
    _add(_add(root, "mergeCells", count=1), "mergeCell", ref=f"B2:{last}2")
    if link_objects:
        hyperlinks = _add(root, "hyperlinks")
        for address, target in link_objects:
            _add(hyperlinks, "hyperlink", ref=address, **{"r:id": target})
    _add(root, "pageMargins", left=.25, right=.25, top=.25, bottom=.25, header=0, footer=0)
    _add(root, "pageSetup", paperSize=9, orientation="landscape", fitToWidth=1, fitToHeight=0)
    return root, links


def write_workbook(path, sheets):
    import io

    kinds = _element("Types", xmlns=CONTENT)
    _add(kinds, "Default", Extension="rels", ContentType="application/vnd.openxmlformats-package.relationships+xml")
    _add(kinds, "Default", Extension="xml", ContentType="application/xml")
    for name, content in (("/xl/workbook.xml", MIME + "sheet.main+xml"), ("/xl/styles.xml", MIME + "styles+xml")):
        _add(kinds, "Override", PartName=name, ContentType=content)
    relationships = _element("Relationships", xmlns=PKG)
    _add(relationships, "Relationship", Id="rId1", Type=LINK + "/officeDocument", Target="xl/workbook.xml")
    workbook = _element("workbook", xmlns=MAIN, **{"xmlns:r": LINK})
    _add(_add(workbook, "bookViews"), "workbookView", activeTab=0)
    names = _add(workbook, "sheets")
    workbook_links = _element("Relationships", xmlns=PKG)
    _add(workbook_links, "Relationship", Id="rIdStyles", Type=LINK + "/styles", Target="styles.xml")
    parts = {"_rels/.rels": relationships, "xl/styles.xml": _styles()}
    for index, (name, title, headers, widths, rows, freeze) in enumerate(sheets, 1):
        element, links = _sheet(title, headers, widths, rows, freeze=freeze)
        sheet = f"worksheets/sheet{index}.xml"
        _add(names, "sheet", name=name, sheetId=index, **{"r:id": f"rId{index}"})
        _add(workbook_links, "Relationship", Id=f"rId{index}", Type=LINK + "/worksheet", Target=sheet)
        _add(kinds, "Override", PartName="/xl/" + sheet, ContentType=MIME + "worksheet+xml")
        parts["xl/" + sheet] = element
        if len(links):
            parts[f"xl/worksheets/_rels/sheet{index}.xml.rels"] = links
    _add(workbook, "calcPr", calcId=191029, calcMode="autoNoTable", iterate=1, iterateCount=100, iterateDelta=.001)
    parts.update({"[Content_Types].xml": kinds, "xl/workbook.xml": workbook,
                  "xl/_rels/workbook.xml.rels": workbook_links})
    blob = io.BytesIO()
    with ZipFile(blob, "w", ZIP_DEFLATED) as archive:
        for name, xml in parts.items():
            info = ZipInfo(name, date_time=(2000, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, _xml(xml))
    atomic_bytes(Path(path), blob.getvalue())


def verify_workbook(path):
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Workbook ZIP integrity check failed")
        xml = {name: ET.fromstring(archive.read(name)) for name in archive.namelist()}
        ns = {"m": MAIN}
        workbook = xml["xl/workbook.xml"]
        sheets = workbook.findall(".//m:sheet", ns)
        for index, item in enumerate(sheets, 1):
            sheet = xml[f"xl/worksheets/sheet{index}.xml"]
            if not sheet.findall(".//m:sheetData/m:row/m:c", ns) or not item.attrib.get(f"{{{LINK}}}id"):
                raise ValueError("OOXML workbook contains a sheet with no contents or relation")
            for cell in sheet.findall(".//m:c[@t='e']", ns):
                raise ValueError(f"OOXML worksheet contains an error cell {cell.attrib['r']}")
        return [item.attrib["name"] for item in sheets]
