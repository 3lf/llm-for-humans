"""Add chapter page markers to local EPUBs from the same build."""

import hashlib
import io
import json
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
        for entry, chapter in zip(entries, index["chapters"], strict=True):
            path, anchor = entry.attrib["href"].split("#")
            name = "EPUB/" + path
            xml = book.read(name).decode()
            heading = ElementTree.fromstring(xml).find(".//{*}h1")
            if (
                name in changes
                or heading is None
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

        pages = '<nav epub:type="page-list" role="doc-pagelist">'
        pages += "<h2>صفحهٔ شروع فصل‌ها در PDF</h2>"
        changes["EPUB/nav.xhtml"] = replace_once(
            nav, "</body>", pages + "<ol>" + "".join(links) + "</ol></nav></body>"
        )
        reference = f'<dc:source id="source">urn:sha256:{index["pdf"]}</dc:source>'
        reference += '<meta refines="#source" property="source-of">pagination</meta>'
        changes["EPUB/book.opf"] = replace_once(
            book.read("EPUB/book.opf").decode(),
            "</metadata>",
            reference + "</metadata>",
        )
        for item in book.infolist():
            content = changes.get(item.filename)
            result.writestr(item, content if content is not None else book.read(item))
    return output.getvalue()


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as stream:
        sys.stdout.buffer.write(paginate(stream, json.load(sys.stdin)))
