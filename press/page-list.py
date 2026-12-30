"""Remove GitHub navigation from EPUB chapters and add optional PDF page markers."""

import hashlib
import html
import io
import json
import re
import sys
import unicodedata
import zipfile
from xml.etree import ElementTree


def title(node):
    text = "".join(node.itertext()).replace("\u200e", "").replace("\u200f", "")
    return " ".join(unicodedata.normalize("NFC", text).split())


def replace_once(xml, before, after):
    if xml.count(before) != 1:
        raise ValueError(f"Expected one {before} in the EPUB")
    return xml.replace(before, after)


def omit_controls(xml, section, badges):
    # The web buttons precede the next H1, so Press puts them in this chapter.
    if len(section) < 2:
        return xml
    badge, row = section[-2:]
    image = badge.find('{*}a[@href="nav.xhtml#toc"]/{*}img[@class="small"]')
    sub = row.find("{*}sub")
    if image is None or sub is None:
        return xml
    label = image.get("alt", "")
    if not (
        re.fullmatch(r"(فصل|پیوست) [۰-۹]+", label)
        and title(sub).startswith(label + " از ")
        and sub.find('{*}a[@href="nav.xhtml#toc"]') is not None
    ):
        return xml
    # Keep all preceding XHTML bytes, including MathML and code.
    body, icon, controls = xml.rsplit("<p>", 2)
    if (
        len(badge) != 1
        or len(row) != 1
        or title(badge)
        or image.attrib["src"] not in icon
        or not controls.endswith("</sub></p></section></body></html>")
    ):
        raise ValueError(f"Check the navigation for {label}")
    badges.add(image.attrib["src"])
    del section[-2:]
    return body + "</section></body></html>"


def paginate(source, index):
    data = source.read()
    if hashlib.sha256(data).hexdigest() != index["sha256"]:
        raise ValueError("The EPUB changed after the build")
    output = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(data)) as book,
        zipfile.ZipFile(output, "w") as result,
    ):
        nav = book.read("EPUB/nav.xhtml").decode()
        entries = ElementTree.fromstring(nav).findall(
            ".//{*}nav[@id='toc']/{*}ol/{*}li/{*}a"
        )
        changes = {}
        links = []
        badges, images = set(), set()
        link_count = 0
        outputs = set(index["outputs"])
        chapters = index["chapters"]
        if chapters is None:
            chapters = [None] * len(entries)
        for entry, chapter in zip(entries, chapters, strict=True):
            path, anchor = entry.attrib["href"].split("#")
            name = "EPUB/" + path
            xml = book.read(name).decode()
            section = ElementTree.fromstring(xml).find(".//{*}section")
            if section is None or name in changes:
                raise ValueError(f"Check the chapter in {path}")
            xml = omit_controls(xml, section, badges)
            for block in section.findall('.//{*}pre[@dir="rtl"]/{*}code[@dir="rtl"]'):
                if block.text in outputs:
                    start = '<pre dir="rtl"><code dir="rtl">'
                    code = html.escape(block.text, quote=False)
                    # Separate Persian JSON keys from their values for bidi layout.
                    rendered = code
                    if code.startswith("{"):
                        rendered = re.sub(
                            r'"(?:[^"\\]|\\.)*"',
                            r'<bdi dir="ltr">\g<0></bdi>',
                            code,
                        )
                    xml = replace_once(
                        xml, start + code, start.replace("rtl", "ltr") + rendered
                    )
            changes[name] = xml
            images.update(img.attrib["src"] for img in section.iterfind(".//{*}img"))
            link_count += len(section.findall(".//{*}a[@href]"))
            if chapter is None:
                continue
            heading = section.find(".//{*}h1")
            if (
                heading is None
                or heading.get("id") != anchor
                or title(heading) != chapter["title"]
                or title(entry) != chapter["title"]
            ):
                raise ValueError(f"Check the chapter start in {path}")
            marker, label = f"page-{chapter['page']}", chapter["label"]
            if f'id="{marker}"' in xml or not label.isdecimal():
                raise ValueError(f"Invalid page marker in {path}")
            tag = f'<h1 id="{anchor}">'
            span = (
                '<span epub:type="pagebreak" role="doc-pagebreak" '
                f'id="{marker}" aria-label="{label}"></span>'
            )
            changes[name] = replace_once(xml, tag, tag + span)
            links.append(f'<li><a href="{path}#{marker}">{label}</a></li>')

        opf = book.read("EPUB/book.opf").decode()
        if links:
            pages = '<nav epub:type="page-list" role="doc-pagelist">'
            pages += "<h2>صفحهٔ شروع فصل‌ها در PDF</h2>"
            changes["EPUB/nav.xhtml"] = replace_once(
                nav, "</body>", pages + "<ol>" + "".join(links) + "</ol></nav></body>"
            )
            reference = f'<dc:source id="source">urn:sha256:{index["pdf"]}</dc:source>'
            reference += (
                '<meta refines="#source" property="source-of">pagination</meta>'
            )
            opf = replace_once(opf, "</metadata>", reference + "</metadata>")
        # Assets can recur in another chapter. Discard only unused badge files.
        omitted = set()
        for item in ElementTree.fromstring(opf).findall(".//{*}item"):
            href = item.attrib["href"]
            if href in badges and href not in images and not item.get("properties"):
                uid = item.attrib["id"]
                tag = f'<item id="{uid}" href="{href}" media-type="image/png"/>'
                opf = replace_once(opf, tag, "")
                omitted.add("EPUB/" + href)
        changes["EPUB/book.opf"] = opf
        for info in book.infolist():
            if info.filename not in omitted:
                content = changes.get(info.filename)
                result.writestr(
                    info, content if content is not None else book.read(info)
                )
    return output.getvalue(), link_count, len(omitted)


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as stream:
        archive, links, removed = paginate(stream, json.load(sys.stdin))
    with open(sys.argv[2], "xb") as target:
        target.write(archive)
    print(json.dumps({"links": links, "removed": removed}))
