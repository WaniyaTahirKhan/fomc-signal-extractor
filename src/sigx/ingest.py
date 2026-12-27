"""Download FOMC documents and split them into chunks with stable character offsets."""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
RAW, DOCS = ROOT / "data" / "raw", ROOT / "data" / "docs.jsonl"
BREADCRUMBS = {"Home", "News & Events", "Press Releases", "Monetary Policy"}
BASE = "https://www.federalreserve.gov"
USER_AGENT = "signal-extractor-research/0.1"
LINK = re.compile(
    r'href="(/newsevents/pressreleases/monetary(20\d{6})(a1?)\.htm|/monetarypolicy/fomcminutes(20\d{6})\.htm)"'
)


@dataclass
class Doc:
    doc_id: str
    kind: str  # statement | implementation_note | minutes
    date: str  # meeting end date, ISO
    url: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    kind: str
    date: str
    start: int
    end: int
    text: str

    @property
    def indexed_text(self) -> str:
        """Text given to the retrievers: the date is metadata, so it must be added back."""
        d = time.strptime(self.date, "%Y-%m-%d")
        return f"FOMC {self.kind.replace('_', ' ')}, {time.strftime('%B', d)} {d.tm_mday}, {d.tm_year}. {self.text}"


def clean(s: str) -> str:
    s = s.replace("\u00a0", " ").replace("\u2011", "-").replace("\u2010", "-").replace("\u00ad", "").replace("\u200b", "")
    return re.sub(r"\s+", " ", s).strip()


def parse_html(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    body = soup.find(id="article") or soup.find(id="content")
    if body is None:
        raise ValueError("no article body")
    for tag in body.select("script, style, ul.list-unstyled, .shareDL, sup, .releaseTime, .article__time"):
        tag.decompose()
    paras = []
    for el in body.find_all(["p", "li", "h3", "h4", "h5", "td"]):
        if el.find(["p", "li", "td"]):
            continue  # its children are visited on their own
        t = clean(el.get_text(" "))
        t = re.sub(r"\s+([,.;:])", r"\1", t)
        if t and t not in BREADCRUMBS and "For media inquiries" not in t and not t.startswith(("Implementation Note issued", "Last Update")):
            paras.append(t)
    return "\n".join(paras)


def download(delay: float = 0.4) -> list[Doc]:
    RAW.mkdir(parents=True, exist_ok=True)
    docs = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True) as http:
        def get(path: str) -> str:
            f = RAW / path.rsplit("/", 1)[-1]
            if not f.exists():
                r = http.get(BASE + path)
                r.raise_for_status()
                f.write_text(r.text)
                time.sleep(delay)
            return f.read_text()

        links = sorted(set(LINK.findall(get("/monetarypolicy/fomccalendars.htm"))))
        for path, d1, suffix, d2 in links:
            d = d1 or d2
            kind = "minutes" if d2 else ("implementation_note" if suffix == "a1" else "statement")
            docs.append(Doc(f"{kind}-{d}", kind, f"{d[:4]}-{d[4:6]}-{d[6:]}", BASE + path, parse_html(get(path))))
    DOCS.write_text("".join(json.dumps(asdict(x)) + "\n" for x in docs))
    return docs


def load_docs() -> list[Doc]:
    return [Doc(**json.loads(line)) for line in DOCS.read_text().splitlines()]


def chunk_doc(doc: Doc, size: int = 1200, overlap: int = 1) -> list[Chunk]:
    """Pack whole sentences up to `size` characters, repeating `overlap` sentences.

    Invariant: chunk.text == doc.text[chunk.start:chunk.end]. The verifier relies on it.
    """
    spans = [m.span() for m in re.finditer(r"\S.*?(?:(?<!\b[A-Z])[.!?;:](?=\s)|\n|$)", doc.text, re.S)]
    spans = [(a, b) for a, b in spans if doc.text[a:b].strip()]
    out, i = [], 0
    while i < len(spans):
        j = i + 1
        while j < len(spans) and spans[j][1] - spans[i][0] <= size:
            j += 1
        a, b = spans[i][0], spans[j - 1][1]
        out.append(Chunk(f"{doc.doc_id}#{len(out)}", doc.doc_id, doc.kind, doc.date, a, b, doc.text[a:b]))
        if j >= len(spans):
            break
        i = max(j - overlap, i + 1)
    return out


if __name__ == "__main__":
    ds = download()
    print(f"{len(ds)} documents, {sum(len(d.text) for d in ds):,} characters")
