from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import TYPE_CHECKING, Callable
import xml.etree.ElementTree as ET
import zipfile

from qwen_ide.repo_map import estimate_tokens

if TYPE_CHECKING:
    from qwen_ide.vision_ocr import VisionOCREngine

SubProgressCB = Callable[[int, int, str], None]

IMAGE_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TABLE_EXTENSIONS: set[str] = {".xlsx", ".xlsm", ".csv", ".tsv"}
DOC_EXTENSIONS: set[str] = {".md", ".markdown", ".txt", ".pdf", ".docx"} | IMAGE_EXTENSIONS | TABLE_EXTENSIONS

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
CROSS_REF_RE = re.compile(
    r"(?:lásd|see|section|fejezet|melléklet|appendix|table|ábra)\s+([0-9]+(?:\.[0-9]+)*|[IVX]+)",
    re.IGNORECASE,
)


@dataclass
class DocSection:
    section_id: str
    file_path: str
    title: str
    level: int
    start_line: int
    end_line: int
    content: str
    summary: str
    cross_refs: list[str] = field(default_factory=list)


@dataclass
class DocChunk:
    chunk_id: str
    file_path: str
    kind: str  # "doc"
    symbol: str  # Section title
    start_line: int
    end_line: int
    content: str  # Child chunk (~250 words for sharp vector search)
    parent_context: str  # Full parent section text for coherent LLM reading


@dataclass
class ParsedDocument:
    file_path: str
    sections: list[DocSection] = field(default_factory=list)
    chunks: list[DocChunk] = field(default_factory=list)


def _docx_table_to_markdown(tbl_el: ET.Element, w_ns: str) -> str:
    """Convert a Word <w:tbl> XML element into a clean Markdown table."""
    rows: list[list[str]] = []
    for tr in tbl_el.findall(f"{w_ns}tr"):
        cells: list[str] = []
        for tc in tr.findall(f"{w_ns}tc"):
            cell_texts = [t.text for t in tc.iter(f"{w_ns}t") if t.text]
            cell = " ".join("".join(cell_texts).split()).replace("|", "\\|")
            cells.append(cell)
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    max_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep, *body])


def _extract_docx_markdown(
    path: Path,
    vision_engine: VisionOCREngine | None = None,
    progress_cb: SubProgressCB | None = None,
) -> str:
    """
    Zero-dependency DOCX -> Markdown extractor preserving headings, paragraphs,
    Markdown tables (<w:tbl>), AND in-place contextual VLM interpretation of embedded images!
    """
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    a_ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    r_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

    lines: list[str] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            # Map relationship IDs (rId -> word/media/image1.png) for in-place image extraction
            rel_map: dict[str, str] = {}
            if "word/_rels/document.xml.rels" in zf.namelist():
                rels_root = ET.fromstring(zf.read("word/_rels/document.xml.rels"))
                for rel in rels_root:
                    rid = rel.attrib.get("Id", "")
                    target = rel.attrib.get("Target", "")
                    if rid and target:
                        norm_target = target.lstrip("/")
                        if not norm_target.startswith("word/"):
                            norm_target = "word/" + norm_target
                        rel_map[rid] = norm_target

            root = ET.fromstring(zf.read("word/document.xml"))
            body_el = root.find(f"{w_ns}body")
            children = list(body_el) if body_el is not None else list(root.iter(f"{w_ns}p"))
            recent_context: list[str] = []

            for el in children:
                if el.tag == f"{w_ns}tbl":
                    md_tbl = _docx_table_to_markdown(el, w_ns)
                    if md_tbl:
                        lines.append(md_tbl)
                    continue

                if el.tag != f"{w_ns}p":
                    continue

                p = el
                style_el = p.find(f"{w_ns}pPr/{w_ns}pStyle")
                style_val = style_el.attrib.get(f"{w_ns}val", "") if style_el is not None else ""
                texts = [t.text for t in p.iter(f"{w_ns}t") if t.text]
                para = "".join(texts).strip()
                if para:
                    m = re.match(r"Heading(\d)", style_val, re.IGNORECASE)
                    if m:
                        level = min(6, max(1, int(m.group(1))))
                        lines.append(f"{'#' * level} {para}")
                    else:
                        lines.append(para)
                    recent_context.append(para)
                    recent_context = recent_context[-3:]

                # Check for embedded images inside this exact paragraph (in-place!)
                if vision_engine is not None:
                    for blip in p.iter(f"{a_ns}blip"):
                        rid = blip.attrib.get(f"{r_ns}embed", "")
                        media_path = rel_map.get(rid)
                        if media_path and media_path in zf.namelist():
                            if progress_cb:
                                progress_cb(1, 1, f"Qwen Vision: {Path(media_path).name} elemzése...")
                            img_bytes = zf.read(media_path)
                            ctx = "\n".join(recent_context)
                            desc = vision_engine.describe_image_with_context(
                                img_bytes,
                                surrounding_text=ctx,
                                source_label=f"{path.name} ({Path(media_path).name})",
                            )
                            if desc and not desc.lower().startswith("dekoratív elem"):
                                lines.append(f"> **[ÁBRA / KÉP — {Path(media_path).name}]:** {desc}")
    except Exception:
        return ""
    return "\n\n".join(lines)


def _extract_pdf_multimodal(
    path: Path,
    vision_engine: VisionOCREngine | None = None,
    progress_cb: SubProgressCB | None = None,
) -> str:
    """
    Page-by-page multimodal PDF extractor:
      - Text pages: extracts text + interprets embedded figures IN-PLACE with page text as context.
      - Scanned pages (<40 chars text): runs RapidOCR on CPU (0 MB VRAM!), falling back to VLM
        if the page is a pure visual diagram/photo.
    """
    import pymupdf

    parts: list[str] = []
    try:
        doc = pymupdf.open(str(path))
    except Exception:
        import pymupdf4llm

        return pymupdf4llm.to_markdown(str(path))

    try:
        prev_page_tail = ""
        total_pages = len(doc)
        for page_idx in range(total_pages):
            page = doc[page_idx]
            page_num = page_idx + 1
            if progress_cb:
                progress_cb(page_num, total_pages, f"PDF oldal {page_num} / {total_pages}...")
            raw_text = (page.get_text("text") or "").strip()

            # Case 1: Scanned / image-only PDF page -> RapidOCR on CPU!
            if len(raw_text) < 40 and vision_engine is not None:
                if progress_cb:
                    progress_cb(page_num, total_pages, f"Oldal {page_num}/{total_pages} — RapidOCR (CPU)...")
                pix = page.get_pixmap(dpi=180)
                page_png = pix.tobytes("png")
                ocr_text = vision_engine.ocr_image_bytes(page_png)
                if len(ocr_text.strip()) >= 20:
                    page_md = f"## Oldal {page_num} (Szkennelt — RapidOCR)\n\n{ocr_text}"
                    parts.append(page_md)
                    prev_page_tail = ocr_text[-300:]
                else:
                    # Pure visual page (technical drawing, chart, photo) -> Qwen Vision VLM
                    if progress_cb:
                        progress_cb(page_num, total_pages, f"Oldal {page_num}/{total_pages} — Qwen Vision (ábra/rajz)...")
                    vlm_desc = vision_engine.describe_image_with_context(
                        page_png,
                        surrounding_text=prev_page_tail,
                        source_label=f"{path.name}, oldal {page_num}",
                    )
                    if vlm_desc:
                        parts.append(
                            f"## Oldal {page_num} (Vizuális oldal)\n\n> **[ÁBRA / KÉP — Oldal {page_num}]:** {vlm_desc}"
                        )
                continue

            # Case 2: Text PDF page -> keep text + preserve Markdown tables + interpret embedded figures!
            page_blocks: list[str] = [f"## Oldal {page_num}\n\n{raw_text}" if raw_text else f"## Oldal {page_num}"]
            try:
                tf = page.find_tables()
                if tf and getattr(tf, "tables", None):
                    for t_idx, tbl in enumerate(tf.tables, start=1):
                        md_tbl = tbl.to_markdown()
                        if md_tbl and len(md_tbl.strip().splitlines()) >= 3:
                            page_blocks.append(f"### Táblázat (Oldal {page_num}, #{t_idx})\n\n{md_tbl.strip()}")
            except Exception:
                pass
            if vision_engine is not None and vision_engine.settings.enable_vlm_images:
                seen_xrefs: set[int] = set()
                for img_info in page.get_images(full=True):
                    xref = int(img_info[0])
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    try:
                        extracted = doc.extract_image(xref)
                        img_bytes = extracted.get("image")
                        if not img_bytes:
                            continue
                        if progress_cb:
                            progress_cb(page_num, total_pages, f"Oldal {page_num}/{total_pages} — Qwen Vision (beágyazott ábra)...")
                        desc = vision_engine.describe_image_with_context(
                            img_bytes,
                            surrounding_text=raw_text[:500] or prev_page_tail,
                            source_label=f"{path.name}, oldal {page_num}",
                        )
                        if desc and not desc.lower().startswith("dekoratív elem"):
                            page_blocks.append(f"> **[ÁBRA / KÉP — Oldal {page_num}]:** {desc}")
                    except Exception:
                        continue

            parts.append("\n\n".join(page_blocks))
            if raw_text:
                prev_page_tail = raw_text[-300:]
    finally:
        doc.close()

    return "\n\n".join(parts)


def _extract_standalone_image(
    path: Path,
    vision_engine: VisionOCREngine | None = None,
    progress_cb: SubProgressCB | None = None,
) -> str:
    """Process a standalone image file (.png/.jpg/etc.) using RapidOCR + Qwen Vision VLM."""
    if vision_engine is None:
        return f"# {path.name}\n\n(Képfájl — OCR/Vision kikapcsolva)"
    img_bytes = path.read_bytes()
    if progress_cb:
        progress_cb(1, 2, "RapidOCR (CPU) szövegfelismerés...")
    ocr_text = vision_engine.ocr_image_bytes(img_bytes)
    if progress_cb:
        progress_cb(2, 2, "Qwen Vision képelemzés...")
    vlm_desc = vision_engine.describe_image_with_context(
        img_bytes,
        surrounding_text=ocr_text[:400],
        source_label=path.name,
    )
    sections = [f"# {path.name}"]
    if vlm_desc:
        sections.append(f"## Vizuális leírás (Qwen Vision)\n\n{vlm_desc}")
    if ocr_text:
        sections.append(f"## Kiolvasott szöveg (RapidOCR)\n\n{ocr_text}")
    if len(sections) == 1:
        sections.append("(Nem található szöveg vagy leírás a képen.)")
    return "\n\n".join(sections)


def extract_document_text(
    path: Path,
    vision_engine: VisionOCREngine | None = None,
    progress_cb: SubProgressCB | None = None,
) -> str:
    """Extract clean hierarchical Markdown from PDF, DOCX, Images, or text/MD."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _extract_pdf_multimodal(path, vision_engine=vision_engine, progress_cb=progress_cb)
    if ext == ".docx":
        return _extract_docx_markdown(path, vision_engine=vision_engine, progress_cb=progress_cb)
    if ext in IMAGE_EXTENSIONS:
        return _extract_standalone_image(path, vision_engine=vision_engine, progress_cb=progress_cb)
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_document_file(file_path: str, text: str, child_max_words: int = 220) -> ParsedDocument:
    """
    Build a hierarchical Document Map + Parent-Child chunks + Cross-reference map.
    Child chunks (~220 words) drive accurate search; parent sections give Qwen full context.
    """
    lines = text.splitlines()
    parsed = ParsedDocument(file_path=file_path)

    # Split into heading-delimited sections
    raw_sections: list[tuple[str, int, int, list[str]]] = []
    cur_title = Path(file_path).stem
    cur_level = 1
    cur_start = 1
    cur_lines: list[str] = []

    for idx, line in enumerate(lines, start=1):
        m = HEADING_RE.match(line.strip())
        if m:
            if cur_lines:
                raw_sections.append((cur_title, cur_level, cur_start, cur_lines))
            cur_level = len(m.group(1))
            cur_title = m.group(2).strip()
            cur_start = idx
            cur_lines = [line]
        else:
            cur_lines.append(line)

    if cur_lines:
        raw_sections.append((cur_title, cur_level, cur_start, cur_lines))

    for s_idx, (title, level, start_line, sec_lines) in enumerate(raw_sections):
        sec_text = "\n".join(sec_lines).strip()
        if not sec_text:
            continue
        end_line = start_line + len(sec_lines) - 1
        # Fast extractive 1-line preview (0 LLM tokens!)
        body_lines = [ln.strip() for ln in sec_lines[1:] if ln.strip() and not ln.strip().startswith("#")]
        preview = body_lines[0][:140] if body_lines else ""
        refs = sorted(set(CROSS_REF_RE.findall(sec_text)))

        sec_id = f"{file_path}#sec{s_idx}"
        section = DocSection(
            section_id=sec_id,
            file_path=file_path,
            title=title,
            level=level,
            start_line=start_line,
            end_line=end_line,
            content=sec_text,
            summary=preview,
            cross_refs=refs,
        )
        parsed.sections.append(section)

        # Parent-child chunking: split section paragraphs into ~220-word child chunks
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", sec_text) if p.strip()]
        buf: list[str] = []
        buf_words = 0
        sub_idx = 0
        for para in paragraphs:
            w = len(para.split())
            if buf and buf_words + w > child_max_words:
                child_text = "\n\n".join(buf)
                parsed.chunks.append(
                    DocChunk(
                        chunk_id=f"{sec_id}:p{sub_idx}",
                        file_path=file_path,
                        kind="doc",
                        symbol=title,
                        start_line=start_line,
                        end_line=end_line,
                        content=child_text,
                        parent_context=sec_text[:4500],
                    )
                )
                sub_idx += 1
                buf = [para]
                buf_words = w
            else:
                buf.append(para)
                buf_words += w

        if buf:
            child_text = "\n\n".join(buf)
            parsed.chunks.append(
                DocChunk(
                    chunk_id=f"{sec_id}:p{sub_idx}",
                    file_path=file_path,
                    kind="doc",
                    symbol=title,
                    start_line=start_line,
                    end_line=end_line,
                    content=child_text,
                    parent_context=sec_text[:4500],
                )
            )

    return parsed


def render_document_map(docs: list[ParsedDocument], max_tokens: int = 1800) -> str:
    """Render a compact hierarchical Document Map (~1,500 tokens) for Prefix-Cached global vision."""
    if not docs:
        return "(No indexed documents yet.)"

    lines = ["# DOCUMENT MAP (Hierarchical Table of Contents)"]
    used = estimate_tokens(lines[0])

    for doc in docs:
        header = f"\n## {doc.file_path}"
        h_tok = estimate_tokens(header)
        if used + h_tok > max_tokens:
            break
        lines.append(header)
        used += h_tok

        for sec in doc.sections:
            indent = "  " * max(0, sec.level - 1)
            ref_str = f" [refs: {', '.join(sec.cross_refs[:4])}]" if sec.cross_refs else ""
            summary_str = f" — {sec.summary}" if sec.summary else ""
            entry = f"{indent}- [{sec.section_id}] {sec.title}{ref_str}{summary_str}"
            e_tok = estimate_tokens(entry)
            if used + e_tok > max_tokens:
                break
            lines.append(entry)
            used += e_tok

    return "\n".join(lines)
