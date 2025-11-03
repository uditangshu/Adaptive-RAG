import re
from typing import List


class SimpleRecursiveTextSplitter:
    """Lightweight text splitter with overlap, avoiding heavy deps."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, separators: List[str] | None = None):
        self.chunk_size = max(1, chunk_size)
        self.chunk_overlap = max(0, min(chunk_overlap, chunk_size - 1))
        self.separators = separators or ["\n\n", "\n", " "]

    def split_text(self, text: str) -> List[str]:
        if not text:
            return []
        # Try progressively smaller separators
        chunks = [text]
        for sep in self.separators:
            chunks = self._split_by_separator(chunks, sep)
            chunks = self._merge_to_window(chunks)
        # Final windowing to enforce size
        return self._window_with_overlap("\n".join(chunks))

    def _split_by_separator(self, texts: List[str], sep: str) -> List[str]:
        out: List[str] = []
        for t in texts:
            if len(t) <= self.chunk_size:
                out.append(t)
                continue
            out.extend([s for s in t.split(sep) if s])
        return out

    def _merge_to_window(self, parts: List[str]) -> List[str]:
        merged: List[str] = []
        current: List[str] = []
        current_len = 0
        for p in parts:
            plen = len(p)
            if current_len + plen + (1 if current else 0) <= self.chunk_size:
                current.append(p)
                current_len += plen + (1 if current_len > 0 else 0)
            else:
                if current:
                    merged.append("\n".join(current))
                current = [p]
                current_len = plen
        if current:
            merged.append("\n".join(current))
        return merged

    def _window_with_overlap(self, text: str) -> List[str]:
        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = min(len(text), start + self.chunk_size)
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - self.chunk_overlap
        return chunks


