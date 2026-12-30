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
from xml.parsers import expat


def title(node):
    text = "".join(node.itertext()).replace("\u200e", "").replace("\u200f", "")
    return " ".join(unicodedata.normalize("NFC", text).split())


class XML:
    """Edit only selected elements. Keep all other bytes, including MathML."""

    def __init__(self, data):
        self.data = data
        self.root = ElementTree.fromstring(data)
        self.spans = {}
        self.edits = []
        nodes = self.root.iter()
        stack = []
        parser = expat.ParserCreate()

        def start(_tag, _attrs):
            pos = parser.CurrentByteIndex
            tag = re.compile(rb"""(?:[^'">]|"[^"]*"|'[^']*')*>""").match(data, pos)
            stack.append((next(nodes), pos, tag.end()))

        def end(_tag):
            node, pos, opened = stack.pop()
            close = parser.CurrentByteIndex
            stop = (
                close
                if data[opened - 2 : opened] == b"/>"
                else data.index(b">", close) + 1
            )
            self.spans[node] = pos, opened, close, stop

        parser.StartElementHandler = start
        parser.EndElementHandler = end
        parser.Parse(data, True)

    def remove(self, element):
        start, _, _, stop = self.spans[element]
        self.edits.append((start, stop, b""))

    def append(self, element, text):
        close = self.spans[element][2]
        self.edits.append((close, close, text.encode()))

    def prepend(self, element, text):
        opened = self.spans[element][1]
        self.edits.append((opened, opened, text.encode()))

    def attribute(self, element, name, value):
        start, opened, _, _ = self.spans[element]
        pattern = rb"""\s""" + name + rb"""\s*=\s*(["'])(.*?)\1"""
        match = re.search(pattern, self.data[start:opened])
        self.edits.append((start + match.start(2), start + match.end(2), value))

    def render(self):
        chunks = []
        offset = 0
        for start, stop, replacement in sorted(self.edits):
            if start < offset:
                raise ValueError("Overlapping XML edits")
            chunks.extend([self.data[offset:start], replacement])
            offset = stop
        chunks.append(self.data[offset:])
        return b"".join(chunks)


def omit_controls(xml, section, badges):
    # The web buttons precede the next H1, so Press puts them in this chapter.
    if len(section) < 2:
        return
    badge, row = section[-2:]
    image = badge.find('{*}a[@href="nav.xhtml#toc"]/{*}img[@class="small"]')
    sub = row.find("{*}sub")
    if image is None or sub is None:
        return
    label = image.get("alt", "")
    if not (
        badge.tag == row.tag
        and badge.tag.endswith("}p")
        and re.fullmatch(r"(فصل|پیوست) [۰-۹]+", label)
        and title(sub).startswith(label + " از ")
        and sub.find('{*}a[@href="nav.xhtml#toc"]') is not None
    ):
        return
    if (
        len(badge) != 1
        or len(badge[0]) != 1
        or len(row) != 1
        or title(badge)
        or title(row) != title(sub)
        or any(
            not re.fullmatch(r"nav\.xhtml#toc|chapter-\d+\.xhtml#.+", a.get("href", ""))
            for a in sub.findall(".//{*}a")
        )
    ):
        raise ValueError(f"Check the navigation for {label}")
    badges.add(image.attrib["src"])
    xml.remove(badge)
    xml.remove(row)
    del section[-2:]


def direct_outputs(xml, section, outputs):
    for pre in section.findall('.//{*}pre[@dir="rtl"]'):
        code = pre.find('{*}code[@dir="rtl"]')
        if code is None or len(code) or code.text not in outputs:
            continue
        for element in (pre, code):
            xml.attribute(element, b"dir", b"ltr")
        # Separate Persian JSON keys from their values for bidi layout.
        if code.text.startswith("{"):
            rendered = re.sub(
                r'"(?:[^"\\]|\\.)*"',
                r'<bdi dir="ltr">\g<0></bdi>',
                html.escape(code.text, quote=False),
            )
            _, opened, close, _ = xml.spans[code]
            xml.edits.append((opened, close, rendered.encode()))


def keep_table_numbers(xml, section):
    # Press flags tables with more than six columns. Keep each number on one line.
    for table in section.iterfind(".//{*}table"):
        headers = table.findall("{*}thead/{*}tr/{*}th")
        if len(headers) <= 6 or "style" in table.attrib:
            continue
        if all(title(cell).isdecimal() for cell in headers[1:]):
            pos = xml.spans[table][1] - 1
            xml.edits.append((pos, pos, b' style="overflow-wrap: normal"'))


def image_id(canonical):
    return "urn:sha256:" + hashlib.sha256((canonical + ":image").encode()).hexdigest()


def set_image_identity(opf, display_title):
    # Retain the common volume metadata. The primary ID identifies this rendition.
    metadata = opf.root.find("{*}metadata")
    canonical = metadata.find('{*}identifier[@id="book"]').text
    opf.attribute(opf.root, b"unique-identifier", b"image")
    opf.prepend(
        metadata,
        f'<dc:identifier id="image">{image_id(canonical)}</dc:identifier>'
        f'<dc:title id="main-title">{html.escape(display_title)}</dc:title>'
        '<meta refines="#main-title" property="title-type">main</meta>',
    )


def check_identity(data, display_title):
    package = ElementTree.fromstring(data)
    metadata = package.find("{*}metadata")
    identifiers = metadata.findall("{*}identifier")
    titles = metadata.findall("{*}title")
    canonical = metadata.find('{*}identifier[@id="book"]').text
    if display_title:
        main = metadata.find('{*}meta[@refines="#main-title"][@property="title-type"]')
        if (
            package.get("unique-identifier") != "image"
            or len(identifiers) != 2
            or len(titles) != 2
            or identifiers[0].get("id") != "image"
            or identifiers[0].text != image_id(canonical)
            or titles[0].get("id") != "main-title"
            or titles[0].text != display_title
            or titles[0].text == titles[-1].text
            or main is None
            or main.text != "main"
        ):
            raise ValueError("Check the image EPUB identifier and title")
    elif (
        package.get("unique-identifier") != "book"
        or len(identifiers) != 1
        or len(titles) != 1
    ):
        raise ValueError("Check the main EPUB identifier and title")


def paginate(source, index):
    data = source.read()
    if hashlib.sha256(data).hexdigest() != index["sha256"]:
        raise ValueError("The EPUB changed after the build")
    output = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(data)) as book,
        zipfile.ZipFile(output, "w") as result,
    ):
        nav = XML(book.read("EPUB/nav.xhtml"))
        entries = nav.root.findall(".//{*}nav[@id='toc']/{*}ol/{*}li/{*}a")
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
            xml = XML(book.read(name))
            section = xml.root.find(".//{*}section")
            if section is None or name in changes:
                raise ValueError(f"Check the chapter in {path}")
            omit_controls(xml, section, badges)
            direct_outputs(xml, section, outputs)
            keep_table_numbers(xml, section)
            images.update(img.attrib["src"] for img in section.iterfind(".//{*}img"))
            link_count += len(section.findall(".//{*}a[@href]"))
            if chapter is not None:
                heading = section.find(".//{*}h1")
                if (
                    heading is None
                    or heading.get("id") != anchor
                    or title(heading) != chapter["title"]
                    or title(entry) != chapter["title"]
                ):
                    raise ValueError(f"Check the chapter start in {path}")
                marker, label = f"page-{chapter['page']}", chapter["label"]
                if (
                    xml.root.find(f'.//*[@id="{marker}"]') is not None
                    or not label.isdecimal()
                ):
                    raise ValueError(f"Invalid page marker in {path}")
                xml.prepend(
                    heading,
                    '<span epub:type="pagebreak" role="doc-pagebreak" '
                    f'id="{marker}" aria-label="{label}"></span>',
                )
                links.append(f'<li><a href="{path}#{marker}">{label}</a></li>')
            changes[name] = xml.render()

        opf = XML(book.read("EPUB/book.opf"))
        if links:
            pages = '<nav epub:type="page-list" role="doc-pagelist">'
            pages += "<h2>صفحهٔ شروع فصل‌ها در PDF</h2>"
            nav.append(
                nav.root.find("{*}body"),
                pages + "<ol>" + "".join(links) + "</ol></nav>",
            )
            changes["EPUB/nav.xhtml"] = nav.render()
            reference = f'<dc:source id="source">urn:sha256:{index["pdf"]}</dc:source>'
            reference += (
                '<meta refines="#source" property="source-of">pagination</meta>'
            )
            opf.append(opf.root.find("{*}metadata"), reference)
        # Assets can recur in another chapter. Discard only unused badge files.
        omitted = set()
        for item in opf.root.findall(".//{*}item"):
            href = item.attrib["href"]
            if (
                href in badges
                and href not in images
                and not item.get("properties")
                and item.get("media-type") == "image/png"
            ):
                opf.remove(item)
                omitted.add("EPUB/" + href)
        display_title = index.get("displayTitle")
        if display_title:
            set_image_identity(opf, display_title)
        changes["EPUB/book.opf"] = opf.render()
        check_identity(changes["EPUB/book.opf"], display_title)
        for info in book.infolist():
            if info.filename not in omitted:
                content = changes.get(info.filename)
                result.writestr(
                    info, content if content is not None else book.read(info)
                )
    return output.getvalue(), link_count, len(omitted)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        with zipfile.ZipFile(sys.argv[2]) as archive:
            item = archive.getinfo("EPUB/book.opf")
            if max(item.compress_size, item.file_size) > 4 * 1024 * 1024:
                raise ValueError("EPUB metadata exceeds 4 MiB")
            check_identity(archive.read(item), sys.argv[3])
        sys.exit()
    with open(sys.argv[1], "rb") as stream:
        archive, links, removed = paginate(stream, json.load(sys.stdin))
    with open(sys.argv[2], "xb") as target:
        target.write(archive)
    print(json.dumps({"links": links, "removed": removed}))
