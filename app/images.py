"""Pictures for pes chat and pes code: dropped files, the clipboard, and files that the model opens itself. In a text, a picture is
a mark such as [Image #1]. macOS's own tools sips and osascript read them. Nothing of this leaves the Mac."""
from __future__ import annotations

import base64
import functools
import math
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

ENDINGS = {".png", ".jpg", ".jpeg", ".heic", ".heif", ".webp", ".gif", ".tif", ".tiff", ".bmp"}
SIDE = 1600  # pixels; the models look at 1,540 at most
LARGE = 600_000  # bytes; larger ones are made smaller, because every request sends all pictures of the chat
MOST = 40_000_000  # bytes of all pictures in a request, the server takes 64 MB
MARK = re.compile(r"\[Image #(\d+)\]")

CLIPBOARD = """
function run(a) {
  ObjC.import('AppKit');
  const board = a[1] ? $.NSPasteboard.pasteboardWithName(a[1]) : $.NSPasteboard.generalPasteboard, items = board.pasteboardItems, files = [];
  for (let i = 0; i < (items.isNil() ? 0 : items.count); i++) {
    const at = items.objectAtIndex(i).stringForType('public.file-url');
    if (!at.isNil()) files.push($.NSURL.URLWithString(at).path.js);
  }
  if (files.length) return files.join('\\n');
  for (const type of ['public.png', 'public.jpeg', 'public.heic', 'public.tiff']) {
    const data = board.dataForType(type);
    if (!data.isNil() && data.writeToFileAtomically(a[0], true)) return a[0];
  }
  return '';
}"""


class Bad(Exception):
    """Why a file cannot be used as a picture"""


def ask(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Bad(f"{command[0]} did not work: {type(e).__name__}") from None


def load(path: Path) -> SimpleNamespace:
    """A picture file -> name, data, kind, width, height. Large ones get smaller"""
    path = Path(os.path.abspath(path))
    if not path.exists():
        raise Bad(f"{path} does not exist")
    if not path.is_file():
        raise Bad(f"{path} is not a file")
    if not os.access(path, os.R_OK):
        raise Bad(f"{path} cannot be read")
    about = dict(re.findall(r"(pixelWidth|pixelHeight|format): (\w+)", ask("sips", "-g", "pixelWidth", "-g", "pixelHeight", "-g", "format", str(path))))
    try:
        width, height, form = int(about["pixelWidth"]), int(about["pixelHeight"]), about["format"].lower()
    except (LookupError, ValueError):
        raise Bad(f"{path} is not an image") from None
    if form in ("pdf", "svg"):
        raise Bad(f"{path} is a {form.upper()} file, not an image")
    data, long = path.read_bytes(), max(width, height)
    if form not in ("png", "jpeg") or len(data) > LARGE or long > 2 * SIDE:
        with tempfile.TemporaryDirectory() as folder:
            for form in ("png", "jpeg") if form == "png" else ("jpeg",):
                small = Path(folder) / f"small.{form}"
                ask("sips", "-Z", str(min(SIDE, long)), "-s", "format", form, *(["-s", "formatOptions", "85"] if form == "jpeg" else []), str(path), "--out", str(small))
                if not small.exists():
                    raise Bad(f"{path} cannot be read")
                data = small.read_bytes()
                if len(data) <= LARGE:
                    break
        width, height = (max(1, round(x * min(1, SIDE / long))) for x in (width, height))
    return SimpleNamespace(name=path.name, data=data, kind=form, width=width, height=height)


def dropped(text: str) -> list[Path]:
    """The files that a pasted text names, as a terminal writes them when they are dropped on it, or [] if it is an ordinary text"""
    text = text.strip()
    if not re.match(r"(?:['\"]?[/~]|file://)", text) or len(text) > 20_000:
        return []
    try:
        if "\n" not in text and Path(text).expanduser().is_file():
            return [Path(text).expanduser()]
        parts = shlex.split(text)
        paths = [Path(unquote(urlparse(p).path) if p.startswith("file://") else p).expanduser() for p in parts]
        return paths if all(p.is_absolute() and p.exists() for p in paths) else []
    except (ValueError, OSError, RuntimeError):  # not a path after all
        return []


def clipboard(board: str = "") -> tuple[list[Path], SimpleNamespace | None]:
    """The files that were copied, or else the picture. board: another one than that of the Mac, for the tests"""
    with tempfile.TemporaryDirectory() as folder:
        target = f"{folder}/clipboard"
        found = [line for line in ask("osascript", "-l", "JavaScript", "-e", CLIPBOARD, target, *([board] if board else [])).split("\n") if line]
        if found != [target]:
            return [Path(line) for line in found], None
        picture = load(Path(target))
        picture.name = "clipboard"
        return [], picture


def tokens(image: dict) -> int:
    """About how many tokens the model needs for it"""
    scale = min(1, 1540 / max(image["width"], image["height"], 1))
    return min(1024, math.ceil(image["width"] * scale / 28) * math.ceil(image["height"] * scale / 28)) + 8


@functools.lru_cache(maxsize=100)
def address(path: Path, kind: str) -> str:
    return f"data:image/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def parts(messages: list[dict], places: list[dict], folder: Path):
    """Put the pictures behind their marks. places: for every message its pictures by number"""
    room = MOST
    for message, images in reversed(list(zip(messages, places))):
        if not images:
            continue
        content, at = [], 0
        for mark in MARK.finditer(text := message["content"]):
            if not (image := images.get(int(mark[1]))):
                continue
            try:
                url = address(folder / image["file"], image["kind"])
            except OSError:
                url = ""
            room -= len(url)
            if url and room > 0:
                content += [{"type": "text", "text": text[at : mark.end()]}, {"type": "image_url", "image_url": {"url": url}}]
            else:
                content.append({"type": "text", "text": text[at : mark.end()] + " (it is not shown any more)"})
            at = mark.end()
        message["content"] = [*content, *([{"type": "text", "text": text[at:]}] if text[at:] else [])]
