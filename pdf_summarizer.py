#!/usr/bin/env python3
"""Lokalne podsumowywanie plików PDF z użyciem Ollamy.

Przykłady:
    python pdf_summarizer.py raport.pdf
    python pdf_summarizer.py raport.pdf -m llama3.2 -s detailed -o streszczenia
    python pdf_summarizer.py C:\\dokumenty --pages 1-10

Długie dokumenty są streszczane metodą "map-reduce": tekst dzielony jest na
fragmenty mieszczące się w oknie kontekstu modelu, każdy fragment dostaje
notatki, a z notatek powstaje końcowe streszczenie.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, TextIO

import httpx
import ollama
from pypdf import PdfReader
from rich.console import Console
from rich.markup import escape

console = Console(stderr=True)

DEFAULT_NUM_CTX = 8192
CHARS_PER_TOKEN = 2.5
RESERVED_TOKENS = 1500
MIN_TEXT_CHARS = 50
MAX_REDUCE_ROUNDS = 4

PREFERRED_MODELS = ("llama3.2", "llama3.1", "qwen3", "qwen2.5", "gemma3", "mistral", "phi4")

STYLES = {
    "short": (
        "krótkie",
        "Napisz zwięzłe streszczenie w 3–5 zdaniach.",
    ),
    "standard": (
        "standardowe",
        "Napisz streszczenie: najpierw jeden akapit o tym, czego dotyczy dokument, "
        "a potem 5–8 najważniejszych punktów w formie listy wypunktowanej.",
    ),
    "detailed": (
        "szczegółowe",
        "Napisz szczegółowe streszczenie podzielone na sekcje z nagłówkami Markdown. "
        "Uwzględnij kluczowe fakty, liczby, daty, wnioski i rekomendacje.",
    ),
    "bullets": (
        "lista punktów",
        "Wypisz najważniejsze informacje z dokumentu jako listę wypunktowaną (maksymalnie 10 punktów).",
    ),
}

SYSTEM_PROMPT = (
    "Jesteś rzetelnym asystentem, który streszcza dokumenty. "
    "Opieraj się wyłącznie na dostarczonym tekście — niczego nie dodawaj i nie zgaduj. "
    "Odpowiadaj w języku: {lang}. "
    "Nie dodawaj wstępów w stylu „Oto streszczenie”, od razu podaj treść."
)

CONNECTION_HELP = (
    "Nie można połączyć się z Ollamą. Uruchom aplikację Ollama lub wpisz `ollama serve` "
    "(adres można zmienić opcją --host albo zmienną OLLAMA_HOST)."
)


class SummarizerError(Exception):
    """Błąd, który pokazujemy użytkownikowi bez śladu stosu."""


_HYPHEN_BREAK = re.compile(r"([^\W\d_])-\n([^\W\d_])")


def _join_hyphenated(match: re.Match[str]) -> str:
    if match.group(2).islower():
        return match.group(1) + match.group(2)
    return match.group(0)


def clean_text(text: str) -> str:
    """Porządkuje tekst wyciągnięty z PDF-a (łamanie wyrazów, nadmiar spacji)."""
    text = text.replace("\x00", "")
    text = _HYPHEN_BREAK.sub(_join_hyphenated, text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_long(text: str, limit: int) -> list[str]:
    """Tnie zbyt długi tekst, w miarę możliwości na końcu zdania lub wyrazu."""
    pieces: list[str] = []
    floor = int(limit * 0.7)
    while len(text) > limit:
        window = text[:limit]
        cut = limit
        for sep in ("\n", ". ", " "):
            idx = window.rfind(sep)
            if idx >= floor:
                cut = idx + len(sep)
                break
        pieces.append(text[:cut].strip())
        text = text[cut:].lstrip()
    if text.strip():
        pieces.append(text.strip())
    return pieces


def pack(units: Iterable[str], limit: int, sep: str = "\n\n") -> list[str]:
    """Skleja kolejne jednostki (strony, notatki) w porcje o długości <= limit znaków."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        for piece in _split_long(unit, limit) if len(unit) > limit else [unit]:
            extra = len(piece) + (len(sep) if current else 0)
            if current and size + extra > limit:
                chunks.append(sep.join(current))
                current, size = [], 0
                extra = len(piece)
            current.append(piece)
            size += extra
    if current:
        chunks.append(sep.join(current))
    return chunks


def parse_pages(spec: str, total: int) -> list[int]:
    """Zamienia np. '1-3,7' na indeksy stron liczone od zera: [0, 1, 2, 6]."""
    result: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not match:
            raise ValueError(f"nieprawidłowy zakres stron: '{part}' (przykład: 1-5,8)")
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start < 1 or end < start:
            raise ValueError(f"nieprawidłowy zakres stron: '{part}'")
        if start > total:
            raise ValueError(f"zakres '{part}' wykracza poza dokument ({total} stron)")
        result.update(range(start - 1, min(end, total)))
    if not result:
        raise ValueError("pusty zakres stron")
    return sorted(result)


def read_pdf(path: Path, page_spec: str | None = None) -> tuple[list[str], int]:
    """Zwraca (teksty stron z niepustym tekstem, liczba stron w pliku)."""
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise SummarizerError("plik jest zabezpieczony hasłem")
        total = len(reader.pages)
    except SummarizerError:
        raise
    except Exception as exc:
        raise SummarizerError(f"nie można otworzyć PDF ({type(exc).__name__}: {exc})") from exc

    try:
        indices = parse_pages(page_spec, total) if page_spec else range(total)
    except ValueError as exc:
        raise SummarizerError(str(exc)) from exc

    pages: list[str] = []
    for i in indices:
        try:
            raw = reader.pages[i].extract_text() or ""
        except Exception as exc:
            console.print(f"[yellow]  ! strona {i + 1}: pominięta ({type(exc).__name__})[/]")
            continue
        text = clean_text(raw)
        if text:
            pages.append(text)

    if sum(map(len, pages)) < MIN_TEXT_CHARS:
        raise SummarizerError(
            "w pliku nie ma tekstu — to prawdopodobnie skan. "
            "Najpierw wykonaj OCR (np. ocrmypdf), a potem uruchom podsumowanie."
        )
    return pages, total


def collect_pdfs(paths: Iterable[str]) -> list[Path]:
    """Rozwija pliki, foldery i wzorce (*.pdf) do listy plików PDF."""
    found: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found.extend(sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"))
        elif path.is_file():
            found.append(path)
        elif glob.has_magic(raw):
            found.extend(Path(p) for p in sorted(glob.glob(raw)) if p.lower().endswith(".pdf"))
        else:
            raise SummarizerError(f"nie znaleziono: {raw}")
    unique = list(dict.fromkeys(found))
    if not unique:
        raise SummarizerError("nie znaleziono żadnych plików PDF")
    return unique


def pick_model(client: ollama.Client, requested: str | None) -> str:
    """Sprawdza, czy model istnieje; bez wskazania wybiera lokalny model sam."""
    try:
        installed = [m.model for m in client.list().models if m.model]
    except (ConnectionError, httpx.ConnectError) as exc:
        raise SummarizerError(CONNECTION_HELP) from exc

    if requested:
        if requested in installed or f"{requested}:latest" in installed:
            return requested
        available = ", ".join(installed) or "brak"
        raise SummarizerError(
            f"model '{requested}' nie jest pobrany. Zainstalowane: {available}. "
            f"Pobierz go poleceniem: ollama pull {requested}"
        )

    local = [m for m in installed if "cloud" not in m and "embed" not in m]
    for preferred in PREFERRED_MODELS:
        for name in local:
            if name.startswith(preferred):
                return name
    if local:
        return local[0]
    raise SummarizerError("nie masz żadnego lokalnego modelu. Pobierz np.: ollama pull llama3.2")


class Summarizer:
    def __init__(
        self,
        client: ollama.Client,
        model: str,
        *,
        lang: str = "polski",
        style: str = "standard",
        num_ctx: int = DEFAULT_NUM_CTX,
        chunk_chars: int | None = None,
        temperature: float = 0.2,
        out: TextIO | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.style_instruction = STYLES[style][1]
        self.system = SYSTEM_PROMPT.format(lang=lang)
        self.options = {"num_ctx": num_ctx, "temperature": temperature}
        self.chunk_chars = chunk_chars or max(1000, int((num_ctx - RESERVED_TOKENS) * CHARS_PER_TOKEN))
        self.out = out

    def _ask(self, prompt: str, *, stream: bool = False) -> str:
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": prompt},
        ]
        try:
            if not stream:
                response = self.client.chat(model=self.model, messages=messages, options=self.options)
                return (response.message.content or "").strip()

            out = self.out or sys.stdout
            parts: list[str] = []
            status = console.status("Model czyta dokument i generuje streszczenie...")
            status.start()
            try:
                for chunk in self.client.chat(
                    model=self.model, messages=messages, options=self.options, stream=True
                ):
                    piece = chunk.message.content or ""
                    if not piece:
                        continue
                    status.stop()
                    parts.append(piece)
                    out.write(piece)
                    out.flush()
            finally:
                status.stop()
            out.write("\n")
            out.flush()
            return "".join(parts).strip()
        except (ConnectionError, httpx.ConnectError) as exc:
            raise SummarizerError(CONNECTION_HELP) from exc
        except ollama.ResponseError as exc:
            raise SummarizerError(f"Ollama zwróciła błąd {exc.status_code}: {exc.error}") from exc

    def _single_prompt(self, title: str, text: str) -> str:
        return f"Dokument: „{title}”\n\n{self.style_instruction}\n\nTEKST DOKUMENTU:\n\"\"\"\n{text}\n\"\"\""

    def _notes_prompt(self, title: str, i: int, n: int, chunk: str) -> str:
        return (
            f"To fragment {i} z {n} dokumentu „{title}”.\n"
            "Zrób zwięzłe notatki w formie listy wypunktowanej z najważniejszych informacji "
            "w tym fragmencie: fakty, liczby, daty, nazwy własne, wnioski. Nic nie dodawaj od siebie.\n\n"
            f"FRAGMENT:\n\"\"\"\n{chunk}\n\"\"\""
        )

    def _merge_prompt(self, title: str, notes: str) -> str:
        return (
            f"Poniżej są notatki z kolejnych części dokumentu „{title}”. "
            "Scal je w jedną, krótszą listę notatek, zachowując wszystkie istotne fakty "
            "i usuwając powtórzenia.\n\n"
            f"NOTATKI:\n\"\"\"\n{notes}\n\"\"\""
        )

    def _final_prompt(self, title: str, notes: str) -> str:
        return (
            f"Poniżej są notatki z kolejnych części dokumentu „{title}”. "
            f"Na ich podstawie przygotuj streszczenie całego dokumentu. {self.style_instruction}\n\n"
            f"NOTATKI:\n\"\"\"\n{notes}\n\"\"\""
        )

    def summarize(self, title: str, pages: list[str]) -> str:
        chunks = pack(pages, self.chunk_chars)
        if len(chunks) == 1:
            return self._ask(self._single_prompt(title, chunks[0]), stream=True)

        console.print(f"  dokument jest długi — streszczam go etapami (liczba fragmentów: {len(chunks)})")
        notes = self._map(chunks, lambda i, n, c: self._notes_prompt(title, i, n, c), "Notatki z fragmentu")

        rounds = 0
        while len("\n\n".join(notes)) > self.chunk_chars:
            groups = pack(notes, self.chunk_chars)
            rounds += 1
            if len(groups) >= len(notes) or rounds > MAX_REDUCE_ROUNDS:
                raise SummarizerError(
                    "notatki nie mieszczą się w oknie kontekstu. "
                    "Zwiększ --num-ctx albo ogranicz zakres stron (--pages)."
                )
            notes = self._map(groups, lambda i, n, c: self._merge_prompt(title, c), "Scalanie notatek")

        return self._ask(self._final_prompt(title, "\n\n".join(notes)), stream=True)

    def _map(self, items: list[str], make_prompt, label: str) -> list[str]:
        results: list[str] = []
        with console.status("") as status:
            for i, item in enumerate(items, 1):
                status.update(f"{label} {i}/{len(items)}...")
                results.append(self._ask(make_prompt(i, len(items), item)))
        return results


def save_summary(out_dir: Path, pdf: Path, summary: str, model: str, style: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{pdf.stem}.summary.md"
    header = (
        f"# Streszczenie: {pdf.name}\n\n"
        f"_Model: {model} · styl: {STYLES[style][0]} · {datetime.now():%Y-%m-%d %H:%M}_\n\n"
    )
    target.write_text(header + summary + "\n", encoding="utf-8")
    return target


def build_parser() -> argparse.ArgumentParser:
    styles_help = "; ".join(f"{key} = {label}" for key, (label, _) in STYLES.items())
    parser = argparse.ArgumentParser(
        prog="pdf_summarizer",
        description="Podsumowuje pliki PDF lokalnie, przy pomocy modeli Ollama.",
    )
    parser.add_argument("paths", nargs="+", metavar="PDF", help="pliki PDF, foldery z plikami PDF lub wzorce (np. *.pdf)")
    parser.add_argument(
        "-m", "--model", default=os.environ.get("OLLAMA_MODEL"),
        help="nazwa modelu Ollama (domyślnie: zmienna OLLAMA_MODEL albo pierwszy sensowny model lokalny)",
    )
    parser.add_argument("-l", "--lang", default="polski", help="język streszczenia (domyślnie: polski)")
    parser.add_argument("-s", "--style", choices=list(STYLES), default="standard", help=f"styl streszczenia: {styles_help}")
    parser.add_argument("-p", "--pages", metavar="ZAKRES", help="tylko wybrane strony, np. 1-5,8 (numeracja od 1)")
    parser.add_argument("-o", "--output", type=Path, metavar="FOLDER", help="zapisz streszczenia jako pliki .summary.md w tym folderze")
    parser.add_argument("--host", help="adres serwera Ollama (domyślnie: http://localhost:11434 lub OLLAMA_HOST)")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help=f"rozmiar okna kontekstu w tokenach (domyślnie: {DEFAULT_NUM_CTX})")
    parser.add_argument("--chunk-chars", type=int, help="rozmiar fragmentu w znakach (domyślnie wyliczany z --num-ctx)")
    parser.add_argument("--temperature", type=float, default=0.2, help="temperatura modelu (domyślnie: 0.2)")
    return parser


def process_file(pdf: Path, args: argparse.Namespace, summarizer: Summarizer, show_header: bool) -> None:
    started = time.monotonic()
    pages, total = read_pdf(pdf, args.pages)
    chars = sum(map(len, pages))
    console.print(f"[bold]{escape(pdf.name)}[/] — {len(pages)} z {total} stron, {chars:,} znaków".replace(",", " "))

    if show_header:
        print(f"\n# {pdf.name}\n")
    summary = summarizer.summarize(pdf.name, pages)
    if not summary:
        raise SummarizerError("model zwrócił pustą odpowiedź")

    if args.output:
        target = save_summary(args.output, pdf, summary, summarizer.model, args.style)
        console.print(f"  zapisano: {escape(str(target))}")
    console.print(f"  [dim]gotowe w {time.monotonic() - started:.0f} s[/]")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = build_parser().parse_args(argv)
    try:
        pdfs = collect_pdfs(args.paths)
        client = ollama.Client(host=args.host) if args.host else ollama.Client()
        model = pick_model(client, args.model)
        if "cloud" in model:
            console.print("[yellow]Uwaga: to model chmurowy — tekst PDF-a zostanie wysłany poza Twój komputer.[/]")
        console.print(f"Model: [bold]{escape(model)}[/], styl: {STYLES[args.style][0]}, język: {args.lang}")
        summarizer = Summarizer(
            client, model,
            lang=args.lang, style=args.style, num_ctx=args.num_ctx,
            chunk_chars=args.chunk_chars, temperature=args.temperature,
        )
    except SummarizerError as exc:
        console.print(f"[red]Błąd:[/] {escape(str(exc))}")
        return 1

    failed = 0
    try:
        for pdf in pdfs:
            try:
                process_file(pdf, args, summarizer, show_header=len(pdfs) > 1)
            except SummarizerError as exc:
                failed += 1
                console.print(f"[red]{escape(pdf.name)}: błąd —[/] {escape(str(exc))}")
    except KeyboardInterrupt:
        console.print("\n[yellow]Przerwano.[/]")
        return 130
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
