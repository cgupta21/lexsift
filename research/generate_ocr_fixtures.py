"""Generate controlled OCR (PNG, mixed PDF) and RTF test fixtures for Phase 05B."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

# Minimal 5x7 uppercase + space + period bitmap font for crisp synthetic scan fixtures
FONT_5X7: dict[str, list[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
}


def render_text_rgb(
    lines: list[str],
    scale: int = 5,
    fg: tuple[int, int, int] = (15, 15, 15),
    bg: tuple[int, int, int] = (255, 255, 255),
) -> tuple[int, int, bytes]:
    margin = 40
    char_w = 6 * scale
    line_h = 11 * scale
    max_cols = max((len(line) for line in lines), default=1)
    width = margin * 2 + max_cols * char_w
    height = margin * 2 + max(1, len(lines)) * line_h

    buf = bytearray([bg[0], bg[1], bg[2]] * (width * height))
    for row_idx, line in enumerate(lines):
        y0 = margin + row_idx * line_h
        for col_idx, ch in enumerate(line.upper()):
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            x0 = margin + col_idx * char_w
            for gy, g_row in enumerate(glyph):
                for gx, bit in enumerate(g_row):
                    if bit == "1":
                        for sy in range(scale):
                            for sx in range(scale):
                                px = x0 + gx * scale + sx
                                py = y0 + gy * scale + sy
                                idx = (py * width + px) * 3
                                buf[idx : idx + 3] = bytes(fg)
    return width, height, bytes(buf)


def encode_png(width: int, height: int, rgb: bytes) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw_rows = bytearray()
    stride = width * 3
    for y in range(height):
        raw_rows.append(0)
        raw_rows.extend(rgb[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def build_mixed_pdf(img_w: int, img_h: int, img_rgb: bytes) -> bytes:
    """2-page PDF: Page 1 has direct text, Page 2 is an image-only scanned page."""
    p1_stream = b"BT /F1 12 Tf 72 720 Td (PAGE ONE DIRECT TEXT FROM PDF.) Tj ET"
    p2_stream = f"q {img_w} 0 0 {img_h} 40 300 cm /Im1 Do Q".encode("ascii")
    compressed_rgb = zlib.compress(img_rgb, level=6)

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R 6 0 R] /Count 2 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        b"<< /Length " + str(len(p1_stream)).encode("ascii") + b" >>\nstream\n" + p1_stream + b"\nendstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 900 900] /Resources << /XObject << /Im1 8 0 R >> >> /Contents 7 0 R >>",
        b"<< /Length " + str(len(p2_stream)).encode("ascii") + b" >>\nstream\n" + p2_stream + b"\nendstream",
        (
            f"<< /Type /XObject /Subtype /Image /Width {img_w} /Height {img_h} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(compressed_rgb)} >>\nstream\n"
        ).encode("ascii")
        + compressed_rgb
        + b"\nendstream",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def main() -> None:
    out_dir = Path("e2e/fixtures/docs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean scan PNG
    w, h, rgb = render_text_rgb(["LOCAL BROWSER OCR TEST", "PRIVATE DOCUMENT ANALYSIS."], scale=5)
    (out_dir / "clean_scan.png").write_bytes(encode_png(w, h, rgb))

    # 2. Low-contrast scan PNG (tests grayscale contrast normalization!)
    lw, lh, lrgb = render_text_rgb(
        ["LOW CONTRAST SCAN", "CONTRAST NORMALIZED."],
        scale=5,
        fg=(135, 135, 135),
        bg=(165, 165, 165),
    )
    (out_dir / "low_contrast_scan.png").write_bytes(encode_png(lw, lh, lrgb))

    # 3. Blank image PNG
    bw, bh, brgb = render_text_rgb(["   "], scale=4)
    (out_dir / "empty_blank.png").write_bytes(encode_png(bw, bh, brgb))

    # 4. Corrupted PNG
    (out_dir / "corrupted_image.png").write_bytes(b"NOT_A_PNG_FILE_PAYLOAD")

    # 5. Mixed PDF (page 1 direct text + page 2 scanned image)
    mw, mh, mrgb = render_text_rgb(["PAGE TWO SCANNED IMAGE"], scale=5)
    (out_dir / "mixed_scanned_text.pdf").write_bytes(build_mixed_pdf(mw, mh, mrgb))

    # 6. RTF with Unicode escapes, paragraphs, and ignored embedded \pict & \object
    rtf_content = (
        r"{\rtf1\ansi\deff0"
        r"{\fonttbl{\f0 Arial;}}"
        r"{\colortbl;\red255\green255\blue255;}"
        r"{\pict\pngblip 89504E470D0A1A0A}"
        r"{\*\objdata 01020304}"
        r"\pard First paragraph with \u8220?smart quotes\u8221? and caf\'e9.\par"
        r"\pard Second paragraph after RTF break.\par"
        r"}"
    )
    (out_dir / "sample_unicode.rtf").write_text(rtf_content, encoding="latin-1")

    print(f"Generated 6 OCR/RTF fixtures in {out_dir}")


if __name__ == "__main__":
    main()
