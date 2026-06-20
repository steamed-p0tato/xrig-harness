"""Extract plain text from an uploaded file (code, markdown, txt, PDF, …)
and split it into chunks suitable for Graphiti episodes.
"""

from __future__ import annotations

from pathlib import Path

# Extensions we read as UTF-8 text directly (code, docs, configs).
_TEXTY = {
    ".md", ".txt", ".rst", ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs",
    ".java", ".kt", ".c", ".h", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".html", ".css", ".scss",
    ".sh", ".bash", ".sql", ".xml", ".csv", ".log", ".tex", ".org",
}


class ExtractError(RuntimeError):
    pass


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_text(path)
    if suffix in _TEXTY:
        return path.read_text(encoding="utf-8", errors="replace")
    # Unknown extension: try UTF-8; fail clearly on binary.
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ExtractError(str(exc)) from exc
    if b"\x00" in data[:4096]:
        raise ExtractError(f"unsupported binary file type: {suffix or '(none)'}")
    return data.decode("utf-8", errors="replace")


def _pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ExtractError("pypdf not installed (pip install pypdf)") from exc
    try:
        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as exc:
        raise ExtractError(f"failed to read PDF: {exc}") from exc


def chunk_text(text: str, target: int = 1400, overlap: int = 150) -> list[str]:
    """Split into ~target-char chunks on paragraph boundaries where possible."""
    text = text.strip()
    if not text:
        return []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(p) > target * 1.5:
            # very long paragraph (e.g. minified code) → hard-split
            if buf:
                chunks.append(buf)
                buf = ""
            for i in range(0, len(p), target):
                chunks.append(p[i : i + target])
            continue
        if len(buf) + len(p) + 2 <= target:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            if buf:
                chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks
