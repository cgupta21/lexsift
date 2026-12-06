"""Generate real PDF and DOCX test fixtures for Phase 05A verification."""

from __future__ import annotations

import zipfile
from pathlib import Path


def build_pdf(pages_content: list[bytes], encrypted: bool = False) -> bytes:
    """Build a valid minimal PDF 1.4 document with multiple pages and optional /Encrypt dict."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font (Helvetica / WinAnsiEncoding)
    num_pages = len(pages_content)
    kids_refs = " ".join(f"{4 + i * 2} 0 R" for i in range(num_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids_refs}] /Count {num_pages} >>".encode("ascii"))
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )

    for i, stream_bytes in enumerate(pages_content):
        page_obj_num = 4 + i * 2
        content_obj_num = page_obj_num + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_num} 0 R >>"
            ).encode("ascii")
        )
        objects.append(
            b"<< /Length "
            + str(len(stream_bytes)).encode("ascii")
            + b" >>\nstream\n"
            + stream_bytes
            + b"\nendstream"
        )

    if encrypted:
        enc_obj_num = 4 + num_pages * 2
        objects.append(
            b"<< /Filter /Standard /V 2 /R 3 /Length 128 "
            b"/O <0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF> "
            b"/U <FEDCBA9876543210FEDCBA9876543210FEDCBA9876543210FEDCBA9876543210> /P -4 >>"
        )
    else:
        enc_obj_num = None

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    encrypt_ref = f" /Encrypt {enc_obj_num} 0 R" if enc_obj_num else ""
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R{encrypt_ref} >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def build_docx(path: Path, body_xml: str, extra_entries: dict[str, bytes] | None = None) -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>
</w:styles>"""
    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    {body_xml}
  </w:body>
</w:document>"""

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/styles.xml", styles)
        zf.writestr("word/document.xml", document_xml)
        if extra_entries:
            for name, data in extra_entries.items():
                zf.writestr(name, data)


def main() -> None:
    out_dir = Path("e2e/fixtures/docs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Multi-page PDF with Unicode (WinAnsi cafe \xe9) + scanned/image-only page 2
    p1 = (
        b"BT /F1 12 Tf 72 720 Td (Page One: Local Document Inspection) Tj "
        b"0 -24 Td (First paragraph with caf\xe9 and structured text.) Tj ET"
    )
    p2_scanned = b"q 100 0 0 100 72 600 cm /Im1 Do Q"  # Zero text operators
    p3 = b"BT /F1 12 Tf 72 720 Td (Page Three: Final summary paragraph.) Tj ET"
    (out_dir / "multi_page_unicode.pdf").write_bytes(build_pdf([p1, p2_scanned, p3]))

    # 2. Empty PDF
    (out_dir / "empty.pdf").write_bytes(build_pdf([b""]))

    # 3. Encrypted PDF
    (out_dir / "encrypted.pdf").write_bytes(build_pdf([p1], encrypted=True))

    # 4. Corrupted PDF
    (out_dir / "corrupted.pdf").write_bytes(b"%PDF-1.4\n%%corrupted-body-no-xref")

    # 5. Spoofed PDF (wrong magic bytes)
    (out_dir / "spoofed.pdf").write_text("Plain text pretending to be a PDF.", encoding="utf-8")

    # 6. Structured DOCX with heading, paragraph, list, table, Unicode
    structured_body = """
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Project Overview</w:t></w:r></w:p>
    <w:p><w:r><w:t>Local-first extraction preserves structure — including “smart quotes” and naïve café.</w:t></w:r></w:p>
    <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>First list item</w:t></w:r></w:p>
    <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Second list item</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Metric</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Value</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Coverage</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>100%</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p><w:r><w:t>Closing paragraph after table.</w:t></w:r></w:p>
    """
    build_docx(out_dir / "structured.docx", structured_body)

    # 7. Empty DOCX
    build_docx(out_dir / "empty.docx", "")

    # 8. Corrupted DOCX
    (out_dir / "corrupted.docx").write_bytes(b"PK\x03\x04corrupted-zip-data")

    # 9. ZIP bomb DOCX (55 MiB uncompressed zeros -> ~55 KB compressed)
    build_docx(
        out_dir / "zip_bomb.docx",
        "<w:p><w:r><w:t>Bomb</w:t></w:r></w:p>",
        extra_entries={"word/bomb.bin": b"\x00" * (55 * 1024 * 1024)},
    )

    print(f"Generated 9 PDF/DOCX test fixtures in {out_dir}")


if __name__ == "__main__":
    main()
