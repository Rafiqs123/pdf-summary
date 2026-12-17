# PDF Summarizer (Ollama)

Aplikacja konsolowa, która streszcza pliki PDF **lokalnie** — tekst nie opuszcza komputera, o ile używasz modelu lokalnego.

## Wymagania

- Python 3.10+
- [Ollama](https://ollama.com) uruchomiona w tle (aplikacja w zasobniku albo `ollama serve`)
- co najmniej jeden pobrany model, np. `ollama pull llama3.2`

```powershell
pip install -r requirements.txt
```

## Użycie

```powershell
# jeden plik, model wybrany automatycznie
python pdf_summarizer.py raport.pdf

# wybrany model, szczegółowe streszczenie, zapis do folderu
python pdf_summarizer.py raport.pdf -m llama3.2 -s detailed -o streszczenia

# cały folder, tylko strony 1–10 każdego pliku
python pdf_summarizer.py C:\dokumenty -p 1-10 -o streszczenia

# wzorzec i streszczenie po angielsku
python pdf_summarizer.py *.pdf -l angielski
```

| Opcja | Znaczenie |
|---|---|
| `-m`, `--model` | model Ollama (domyślnie zmienna `OLLAMA_MODEL`, a gdy jej nie ma — pierwszy pasujący model lokalny) |
| `-s`, `--style` | `short` (3–5 zdań), `standard` (akapit + punkty), `detailed` (sekcje), `bullets` (lista) |
| `-l`, `--lang` | język streszczenia, domyślnie `polski` |
| `-p`, `--pages` | zakres stron, np. `1-5,8` |
| `-o`, `--output` | folder, do którego zapisują się pliki `<nazwa>.summary.md` |
| `--num-ctx` | okno kontekstu w tokenach (domyślnie 8192) — im większe, tym mniej fragmentów, ale więcej RAM-u |
| `--chunk-chars` | ręczny rozmiar fragmentu w znakach (domyślnie liczony z `--num-ctx`) |
| `--host` | adres Ollamy, jeśli działa gdzie indziej niż `localhost:11434` |
| `--temperature` | domyślnie 0.2 (mało „kreatywności", więcej wierności tekstowi) |

Streszczenie wypisuje się na standardowe wyjście (strumieniowo, słowo po słowie), a komunikaty o postępie na wyjście błędów — można więc przekierować wynik: `python pdf_summarizer.py a.pdf > a.md`.

## Jak to działa

1. `pypdf` wyciąga tekst ze stron i czyści go (łamanie wyrazów, nadmiar spacji).
2. Jeśli tekst mieści się w oknie kontekstu modelu — idzie do modelu jednym zapytaniem.
3. Jeśli nie — dokument jest dzielony na fragmenty, z każdego powstają notatki, a z notatek (w razie potrzeby scalanych w kilku rundach) końcowe streszczenie. Dzięki temu długie PDF-y nie są po cichu ucinane przez Ollamę.

## Uwagi

- **Skany** (PDF-y będące obrazami) nie mają warstwy tekstowej — program zgłosi błąd. Wykonaj najpierw OCR, np. `ocrmypdf wejscie.pdf wyjscie.pdf`.
- **Modele chmurowe** (nazwy z `-cloud`, np. `gpt-oss:120b-cloud`) wysyłają tekst na serwery Ollamy. Program nigdy nie wybiera ich automatycznie, a przy ręcznym wyborze wyświetla ostrzeżenie.
- Duże modele (np. 26 GB `dolphin-mixtral:8x7b`) potrzebują odpowiednio dużo RAM-u/VRAM-u; na zwykłym laptopie dużo szybciej i wygodniej działają modele 3–8 mld parametrów (`llama3.2`, `qwen2.5:7b`, `gemma3:4b`).
- Jakość streszczenia zależy od modelu — model streszcza tylko to, co jest w tekście, ale małe modele mogą się mylić przy liczbach i nazwach.

## Testy

```powershell
python -m unittest -v
```

Testy nie wymagają Ollamy (używają atrapy klienta).
