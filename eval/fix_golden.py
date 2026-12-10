"""Re-point golden.json at the notes that currently exist in notes/.

Why this is needed: main.py names each note  <image stem>-<LLM title slug>.md,
and the slug changes whenever a page is re-transcribed. golden.json stores note
filenames, so they go stale. This script repairs them WITHOUT assuming anything
about how your images are named (any name, spaces, '&', '-', .jpg/.jpeg/.png).

How it works: each note records its image in the front matter
(source_image: "..."), so the image stem is the stable identity. An old golden
entry is matched to the note whose image stem it starts with (longest wins).

Run from the project root:  python eval/fix_golden.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = ROOT / "notes"
GOLDEN = ROOT / "eval" / "golden.json"
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def norm(s: str) -> str:
    # forgiving comparison only; never used to build filenames
    return s.replace("&", "_").lower().strip()


def strip_ext(name: str) -> str:
    p = Path(name)
    return p.stem if p.suffix.lower() in IMG_EXTS | {".md"} else name


def source_image_of(note: Path) -> str:
    m = re.search(r'^source_image:\s*"?(.*?)"?\s*$',
                  note.read_text(encoding="utf-8"), re.MULTILINE)
    return m.group(1) if m else ""


# image stem -> current note filename (stems read from the notes themselves)
stem_to_note = {}
for note in NOTES_DIR.glob("*.md"):
    img = source_image_of(note)
    if img:
        stem_to_note[norm(Path(img).stem)] = note.name
    else:
        print("WARNING: no source_image in", note.name)


def resolve(old: str):
    """Old golden entry (note filename, image filename or bare stem) -> current note."""
    o = norm(strip_ext(old)) if Path(old).suffix.lower() in IMG_EXTS else norm(old)
    best = None
    for stem in stem_to_note:
        # exact stem, or '<stem>-<anything>' (old note filename); the '-' boundary
        # stops 'page_1' from swallowing 'page_10'
        if o == stem or o.startswith(stem + "-"):
            if best is None or len(stem) > len(best):
                best = stem
    return stem_to_note[best] if best else None


data = json.loads(GOLDEN.read_text(encoding="utf-8"))
missing = 0
for q in data:
    fixed = []
    for n in q["relevant_notes"]:
        new = resolve(n)
        if new is None:
            print("NO MATCH:", q["id"], n)
            missing += 1
        elif new not in fixed:
            fixed.append(new)
    q["relevant_notes"] = fixed

GOLDEN.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Done. {len(stem_to_note)} notes found, {missing} unmatched entries.")
sys.exit(1 if missing else 0)