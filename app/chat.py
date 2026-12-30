"""pes chat: a chat with the model in the terminal. It uses the `pes serve` that runs, or starts one that ends with it.

The screen, the keys and the loop come from Mini agent, which follows mini-swe-agent 3.0.0 (MIT license, see
docs/licenses/mini-swe-agent.txt). A chat has no tools: nothing that the model writes can run a command.
"""
from __future__ import annotations

import codecs
import functools
import http.client
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import termios
import threading
import time
import tty
import unicodedata
from types import SimpleNamespace

import color
import live
import options
import running
import section
import setup
from computer import Refuse

HOST = "127.0.0.1"  # a chat never talks to another computer
SYSTEM = """\
You are a helpful assistant in a chat. You have no tools here: you cannot run commands, open files or look things up. \
Answer in the language of the question, and as briefly as it allows."""


class Stopped(Exception):
    """The user pressed Esc."""


def plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text).strip()  # without colors


# === The server ===


class Server:
    """The running `pes serve`"""

    def __init__(self, port: int, log: list[str] | None = None):
        self.port, self.log = port, log  # log: what the server says, if it runs in this program

    def connect(self, timeout: float) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(HOST, self.port, timeout=timeout)

    def get(self, path: str, timeout: float = 3) -> dict:
        connection = self.connect(timeout)
        try:
            connection.request("GET", path)
            return json.loads(connection.getresponse().read())
        finally:
            connection.close()

    def dead(self) -> str:
        """Why no answer can come any more, or ''"""
        try:
            if self.get("/stats").get("state") != "stopped":
                return ""
            last = [plain(line) for line in list(self.log or []) if line.strip()][-3:]
            return "\n".join(["The model has stopped. Quit and start it again.", *last])
        except ConnectionError:
            return f"pes serve at port {self.port} has ended. Quit and start pes chat again."
        except (OSError, ValueError, http.client.HTTPException):
            return ""


# === The conversation ===


class Conversation:
    """The messages of a chat. Every question gets one answer, which shows while it is written."""

    def __init__(self, ui: UI):
        self.ui = ui
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM}]
        self.used = 0  # tokens, as the server counted them
        self.socket: socket.socket | None = None

    def turn(self, text: str):
        self.messages.append({"role": "user", "content": text})
        self.ui.show(self.messages[-1])
        while True:
            seen = len(self.ui.blocks)
            try:
                return self.ask()
            except Stopped:
                return self.ui.note("Stopped.")
            except Exception as e:
                if problem := self.ui.server.dead():
                    return self.ui.note(problem, "error")
                self.ui.note(f"{e or type(e).__name__}"[:1000], "error")
                options = [("Try again", True), ("Leave it", False)]
                if not self.ui.choose("That didn't work. What now?", options):
                    return
                del self.ui.blocks[seen:]

    def ask(self):
        """Get the answer to the last message. What is there when it is stopped stays in the conversation."""
        body = {"model": self.ui.model, "messages": self.messages, "stream": True, "stream_options": {"include_usage": True}}
        connection = self.ui.server.connect(600)
        answer = SimpleNamespace(text="", thought="", tokens=0, finish="")
        try:
            connection.connect()
            self.socket = connection.sock
            if self.ui.stopping.is_set():
                raise Stopped
            connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(self.reason(response.read()))
            self.read(response, answer)
        except Exception:
            if self.ui.stopping.is_set():
                raise Stopped from None
            raise
        finally:
            self.socket = None
            connection.close()
            self.ui.written()
            if answer.text.strip() and (answer.finish or self.ui.stopping.is_set()):
                message = {"role": "assistant", "content": answer.text}
                self.messages.append({**message, "reasoning_content": answer.thought} if answer.thought else message)
        self.used = answer.tokens or self.used
        if answer.finish == "length":
            self.ui.note("The answer ends here, because the context is full. Start a new chat in the menu.")

    @staticmethod
    def reason(reply: bytes) -> str:
        """The message in an error of the server"""
        try:
            error = json.loads(reply)["error"]
        except (ValueError, LookupError, TypeError):
            return reply.decode(errors="replace") or "The server sent an empty answer."
        if error.get("code") == "context_length_exceeded":
            return f"This chat is too long for the context ({error['n_prompt_tokens']:,} of {error['n_ctx']:,} tokens). Start a new one in the menu."
        return f"The server says: {error['message']}"

    def read(self, response, answer: SimpleNamespace):
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(f"The server says: {chunk['error']['message']}")
            answer.tokens = (chunk.get("usage") or {}).get("total_tokens") or answer.tokens
            for choice in chunk.get("choices") or []:
                answer.finish = choice.get("finish_reason") or answer.finish
                delta = choice.get("delta") or {}
                if more := delta.get("reasoning_content"):
                    answer.thought += more
                    self.ui.write("thought", more)
                if more := delta.get("content"):  # only text: a chat asks for no tools, so there is nothing else to take
                    answer.text += more
                    self.ui.write("reply", more)
        if self.ui.stopping.is_set():
            raise Stopped
        if not answer.finish:
            raise RuntimeError("The answer ended too early.")

    def stop(self):
        if self.socket:
            try:
                self.socket.shutdown(socket.SHUT_RDWR)  # wakes the thread that waits, and the server stops calculating
            except OSError:
                pass


# === Text. A line on screen is a pair: its text, and as many style letters (" " plain, b, d, r, e, y, as in STYLES) ===

STYLES = {" ": "0", "b": "0;1", "d": "0;2", "r": "0;7"}  # plain, bold, dim, reversed
STYLES.update({"e": "0;31", "y": "0;33"} if color.on(sys.stdout) else {"e": "0;1", "y": "0;1"})  # as in color.py: red not possible, yellow a warning


def visible(text: str) -> str:
    """Make control characters visible, so that no text can move the cursor or hide a part of itself."""
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069]", "\ufffd", text)
    return text.expandtabs(4)


@functools.lru_cache(maxsize=None)
def cells(char: str) -> int:
    """Columns that a character takes up on screen."""
    if unicodedata.category(char) in ("Mn", "Me", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(char) in "WF" else 1


def clip(line: tuple[str, str], width: int) -> tuple[str, str]:
    text, style = line
    if not text.isascii() or len(text) > width:
        end = used = 0
        while end < len(text) and used + cells(text[end]) <= width:
            used += cells(text[end])
            end += 1
        text = text[:end]
    return text, style[: len(text)]


def spans(text: str, width: int) -> list[tuple[int, int]]:
    """Where to break text into lines: at newlines, else after a space, else anywhere."""
    result, start, used, space = [], 0, 0, 0
    for i, char in enumerate(text):
        if char == "\n":
            result.append((start, i))
            start, used = i + 1, 0
            continue
        used += cells(char)
        if used > width and char != " ":  # spaces may hang over the edge
            cut = space if space > start and text[start:space].strip() else i
            result.append((start, cut))
            start, used = cut, sum(map(cells, text[cut : i + 1]))
        if char == " ":
            space = i + 1
    return [*result, (start, len(text))]


def wrap(text: str, style: str, width: int, first: str = "", rest: str | None = None) -> list[tuple[str, str]]:
    """Lines for a text with one style, or with one per character. They start with `first`, then `rest`."""
    style = style * len(text) if len(style) == 1 else style
    rest, lines = " " * len(first) if rest is None else rest, []
    for start, end in spans(text, max(10, width - len(first))):
        lead = rest if lines else first
        lines.append((lead + text[start:end], " " * len(lead) + style[start:end]))
    return lines


def markdown(line: str, code: bool, width: int) -> tuple[list[tuple[str, str]], bool]:
    """One line of an answer, and whether code goes on after it"""
    line = visible(line.rstrip("\r"))
    if line.lstrip().startswith("```"):
        return [], not code
    if code:
        return wrap(line, " ", width, "  "), True
    heading = re.match(r"#+ +", line)
    lead = "" if heading else re.match(r"\s*(?:[-*+] +|\d+[.)] +)?", line)[0]
    plain = style = ""
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*|`([^`]+)`", line[len(heading[0] if heading else lead) :])):
        plain += part or ""
        style += ("b" if heading or i % 3 else " ") * len(part or "")
    return wrap(plain, style, width, lead) if plain else [(lead, " " * len(lead))], False


class Block:
    """A part of the conversation on screen. One with a title can be folded. since: it is still being written"""

    def __init__(self, kind: str, text: str, title: str = "", folded: bool = False, since: float = 0):
        self.kind, self.text, self.title, self.folded, self.since = kind, text, title, folded, since
        self.drawn: tuple = (None, [])
        self.done: tuple = (0, 0, False, [])  # for this width: characters, whether code goes on, lines

    def lines(self, width: int) -> list[tuple[str, str]]:
        now = (width, self.folded, len(self.text), int(time.time()) if self.since else 0)
        if self.drawn[0] != now:
            self.drawn = now, [*self.render(width), ("", "")]
        return self.drawn[1]

    def render(self, width: int) -> list[tuple[str, str]]:
        if self.kind == "thought":
            title = f"Thinking, {live.span(time.time() - self.since)}" if self.since else self.title
            lines = wrap(f"{'▸' if self.folded else '▾'} {title}", " ", width)
            if not self.folded:
                return lines + self.growing(width, lambda line, code: (wrap(visible(line), "d", width, "  "), code))
            if self.since:  # folded, but its last lines show while they come
                lines += wrap(visible(self.text[-1500:]).strip(), "d", width, "  ")[-4:]
            return lines
        if self.kind == "reply":
            return self.growing(width, lambda line, code: markdown(line, code, width))
        lead = "> " if self.kind == "user" else ""
        return wrap(self.text, {"user": "b", "error": "e", "note": "d"}.get(self.kind, " "), width, lead)

    def growing(self, width: int, form) -> list[tuple[str, str]]:
        """The lines of a text that gets longer all the time: what is complete is only looked at once"""
        text = self.text
        wide, at, code, lines = self.done if self.done[0] == width else (width, 0, False, [])
        while (end := text.find("\n", at)) >= 0:
            more, code = form(text[at:end], code)
            lines += more if lines or any(t.strip() for t, _ in more) else []  # no empty lines at the top
            at = end + 1
        self.done = wide, at, code, lines
        lines = lines + form(text[at:], code)[0]
        while lines and not lines[-1][0].strip():
            lines.pop()
        return lines


# === The terminal UI. The main thread reads keys and draws; menus and answers run in threads of their own ===

ENTER = "\x1b[?1049h\x1b[?7l\x1b[?2004h\x1b[?1002h\x1b[?1006h\x1b[>1u"  # own screen, no wrapping, paste, mouse, all keys
LEAVE = "\x1b[<u\x1b[?1006l\x1b[?1002l\x1b[?2004l\x1b[?7h\x1b[0m\x1b[?25h\x1b[?1049l"
KEYS = re.compile(
    r"\x1b\[200~(?P<paste>.*?)\x1b\[201~|\x1b\[<(?P<mouse>\d+;\d+;\d+[Mm])"
    r"|\x1b\[(?P<code>\d+)(?::[\d:]*)?(?:;(?P<held>\d+)[\d:;]*)?u"
    r"|\x1b\[[0-?]*[ -/]*[@-~]|\x1bO.|\x1b[^\[O\x1b]|[^\x1b]",
    re.DOTALL,
)
UP, DOWN, RIGHT, LEFT = ("\x1b[A", "\x1bOA"), ("\x1b[B", "\x1bOB"), ("\x1b[C", "\x1bOC"), ("\x1b[D", "\x1bOD")
HOME, END = ("\x1b[H", "\x1bOH", "\x1b[1~", "\x1b[1;9D"), ("\x1b[F", "\x1bOF", "\x1b[4~", "\x1b[1;9C", "\x05")
WORD_LEFT, WORD_RIGHT = ("\x1bb", "\x1b[1;3D", "\x1b[1;5D"), ("\x1bf", "\x1b[1;3C", "\x1b[1;5C")


class UI:
    def __init__(self, server: Server, name: str = "", notes: tuple = ()):
        self.server, self.model, self.notes = server, name, notes
        self.window = 0  # tokens that the context has room for
        self.stats: dict = {}  # what the server says about itself, see live.stats
        self.talk: Conversation | None = None
        self.unfolded = False  # show thoughts in full
        self.busy = 0.0  # when the running answer was asked for, or 0
        self.stopping = threading.Event()
        self.look = threading.Event()  # the numbers may have changed
        self.queue: list[str] = []  # messages typed during an answer
        self.question: SimpleNamespace | None = None
        self.one_question = threading.Lock()
        self.handover = threading.RLock()
        self.quitting = False

        self.text, self.at = "", 0  # the input and the cursor in it
        self.all = False  # the whole input is selected
        self.last_key = 0.0
        self.pending = ""  # received but not yet complete keys

        self.blocks: list[Block] = []
        self.top: int | None = None  # first line of the conversation on screen, or None to follow its end
        self.shown = (0, 1)  # that line and the number of lines as last drawn
        self.rows: list[tuple[str, str]] = []  # the screen as last drawn
        self.targets: dict[int, Block | int] = {}  # rows that can be clicked: a foldable block or an option
        self.drag: list[tuple[int, int]] = []  # where the mouse was pressed and where it is now, as (row, column)
        self.notice = ("", 0.0)  # a short message and when it goes away
        self.size = (0, 0)
        self.dirty = True

    # --- choices ---

    def choose(self, title: str, options: list[tuple]):
        """Offer options in place of the input. Returns the value of the picked one, or None on Esc."""
        with self.one_question:
            while self.busy and time.time() - self.last_key < 1:  # don't let typing answer a question unseen
                time.sleep(0.05)
            question = SimpleNamespace(title=title, options=options, index=0, answer=None, done=threading.Event())
            self.question, self.top, self.dirty = question, None, True
            question.done.wait()
            self.question, self.dirty = None, True
            return question.answer

    def pick(self, index: int | None):
        question = self.question
        if question and not question.done.is_set():
            question.answer = None if index is None else question.options[index][1]
            question.done.set()

    def begin(self):
        while not self.window:
            try:
                model = self.server.get("/v1/models", 1)["data"][0]
                self.model, self.window = model["id"], model["max_model_len"]
            except socket.timeout:
                self.notice = ("The model is still loading", time.time() + 5)
                self.dirty = True
            except (OSError, ValueError, LookupError, http.client.HTTPException):
                if not self.choose(f"No answer from pes serve at port {self.server.port}", [("Try again", True), ("Quit", False)]):
                    return self.quit()
        self.notice = ("", 0.0)
        self.new()
        for text in self.notes:
            self.note(text)
        threading.Thread(target=self.watch, daemon=True).start()

    def new(self):
        self.talk, self.blocks, self.top = Conversation(self), [], None
        self.note(f"Chat with {self.model}. It has no tools, so it cannot run anything on this Mac.")

    def watch(self):
        """Ask the server for its numbers: twice a second during an answer, and once after it"""
        while not self.quitting:
            self.look.clear()
            try:
                self.stats, self.dirty = self.server.get("/stats"), True
                if self.busy and self.stats["state"] in ("reading", "writing") and not self.stats["waiting"]:
                    self.talk.used = self.stats["chat"]["tokens"]  # the exact number comes with the end of the answer
            except (OSError, ValueError, LookupError, http.client.HTTPException):
                self.stats, self.dirty = {}, True
            self.look.wait(0.5 if self.busy else None)
            if not self.busy:
                time.sleep(0.5)  # memory goes back a little later

    def menu(self, slash: bool = False):
        options = [("Stop the answer", self.stop)] if self.busy else [("New chat", self.new)]
        options += [
            ("Fold thoughts" if self.unfolded else "Unfold thoughts", self.toggle_folds),
            ("Copy the last answer", self.copy_reply),
            ("Quit", self.quit),
        ]
        if action := self.choose("Menu", options):
            action()
        elif slash:
            self.insert("/")

    def toggle_folds(self):
        self.unfolded = not self.unfolded
        for block in self.blocks:
            block.folded = block.kind == "thought" and not self.unfolded

    def copy_reply(self):
        replies = [m["content"] for m in self.talk.messages if m["role"] == "assistant"]
        if replies:
            self.copy(replies[-1])
        else:
            self.notice = ("There is no answer yet", time.time() + 2)

    def quit(self):
        self.quitting = True

    # --- answers ---

    def submit(self, text: str):
        with self.handover:
            self.top = None
            if self.busy:
                self.queue.append(text)
                self.dirty = True
            elif self.talk:
                self.job(self.talk.turn, text)

    def job(self, function, *args):
        """Get an answer: it can be stopped, and messages wait until it is done."""

        def work():
            try:
                function(*args)
            finally:
                with self.handover:
                    self.busy, self.dirty = 0.0, True
                    self.look.set()
                    if self.queue:
                        self.submit(self.queue.pop(0))

        self.stopping.clear()
        self.busy = time.time()
        self.look.set()
        self.start(work)

    def start(self, function, *args):
        """Run a function in a daemon thread, so that quitting never waits for it."""

        def work():
            try:
                function(*args)
            except Exception as e:
                self.note(f"{type(e).__name__}: {e}"[:1000], "error")
            self.dirty = True

        threading.Thread(target=work, daemon=True).start()

    def stop(self):
        if self.question:
            self.pick(None)
        elif self.busy:
            self.stopping.set()
            self.talk.stop()

    # --- keys ---

    def feed(self, data: str):
        """Take in what the terminal sent and handle every complete key in it."""
        self.pending += data
        while self.pending:
            if self.pending.startswith("\x1b[200~") and "\x1b[201~" not in self.pending:
                return  # the rest of a long paste is still coming
            match = KEYS.match(self.pending)
            if not match:
                if data:
                    return  # an unfinished sequence
                match = re.match("\x1b", self.pending)  # nothing followed, so it was the Esc key
            self.pending, self.dirty = self.pending[match.end() :], True
            found = match.groupdict() if match.re is KEYS else {}
            if found.get("mouse"):
                self.on_mouse(*map(int, found["mouse"][:-1].split(";")), found["mouse"][-1] == "m")
                continue
            self.drag = []
            if found.get("paste") is not None:
                if not self.question:
                    self.last_key = time.time()
                    self.insert(visible(re.sub(r"\r\n?", "\n", found["paste"])))
            elif found.get("code"):
                self.on_key(self.plain_key(int(found["code"]), int(found["held"] or 1) - 1))
            else:
                self.on_key(match[0])

    @staticmethod
    def plain_key(code: int, held: int) -> str:
        """Translate the detailed key codes of newer terminals, which also report the Cmd key (8)."""
        if held & 8:
            return {97: "\x01", 127: "\x15"}.get(code, "")  # Cmd+A selects all, Cmd+Backspace clears the line
        if held & 4:
            return chr(code & 31) if 97 <= code <= 122 else ""
        if code == 13 and held:
            return "\n"
        return ("\x1b" if held & 2 else "") + chr(code) if code < 0xE000 else ""

    def on_key(self, key: str):
        if key == "\x11":  # Ctrl+Q
            self.quit()
        elif key == "\x10":  # Ctrl+P
            if self.talk and not self.question:
                self.start(self.menu)
        elif key == "\x1b[5~":  # Page up
            self.scroll(1 - self.shown[1])
        elif key == "\x1b[6~":  # Page down
            self.scroll(self.shown[1] - 1)
        elif self.question:
            self.on_question_key(key)
        elif key == "/" and not self.text and self.talk:
            self.start(self.menu, True)
        else:
            self.on_input_key(key)

    def on_question_key(self, key: str):
        question = self.question
        if not question:
            return
        count = len(question.options)
        if key in UP or key in DOWN:
            question.index = (question.index + (1 if key in DOWN else -1)) % count
        elif key == "\r":
            self.pick(question.index)
        elif key in ("\x1b", "\x03"):
            self.pick(None)
        elif len(key) == 1 and key in "123456789" and int(key) <= count:
            self.pick(int(key) - 1)

    def on_input_key(self, key: str):
        text, at, end = self.text, self.at, len(self.text)
        self.last_key = time.time()
        if key == "\x1b":
            if self.all:
                self.all = False
            else:
                self.stop()
        elif key == "\x03":  # Ctrl+C
            if self.all:
                self.copy(text)
            elif self.busy:
                self.stop()
            elif text:
                self.delete(0, end)
            else:
                self.quit()
        elif key == "\r":
            if text.strip():
                self.delete(0, end)
                self.submit(text.strip())
        elif key in ("\n", "\x1b\r"):  # Ctrl+J, Alt+Enter, and Shift+Enter where the terminal reports it
            self.insert("\n")
        elif key == "\x01":  # Ctrl+A, and Cmd+A where the terminal reports it
            self.all = bool(text)
        elif key in ("\x7f", "\x08"):
            self.delete(at - 1, at)
        elif key in ("\x1b[3~", "\x04"):
            self.delete(at, at + 1)
        elif key in ("\x1b\x7f", "\x17"):  # Alt+Backspace, Ctrl+W
            self.delete(re.search(r"\S*\s*$", text[:at]).start(), at)
        elif key == "\x15":  # Ctrl+U
            self.delete(text.rfind("\n", 0, at) + 1, at)
        elif key == "\x0b":  # Ctrl+K
            self.delete(at, end if "\n" not in text[at:] else text.index("\n", at))
        elif key in LEFT:
            self.move(0 if self.all else at - 1)
        elif key in RIGHT:
            self.move(end if self.all else at + 1)
        elif key in UP or key in DOWN:
            self.move(self.beside(-1 if key in UP else 1))
        elif key in HOME:
            self.move(text.rfind("\n", 0, at) + 1)
        elif key in END:
            self.move(end if "\n" not in text[at:] else text.index("\n", at))
        elif key in WORD_LEFT:
            self.move(re.search(r"\S*\s*$", text[:at]).start())
        elif key in WORD_RIGHT:
            self.move(at + re.match(r"\s*\S*", text[at:]).end())
        elif len(key) == 1 and key.isprintable():
            self.insert(key)

    def insert(self, text: str):
        if self.all:
            self.delete(0, 0)
        self.text = self.text[: self.at] + text + self.text[self.at :]
        self.at += len(text)
        self.dirty = True

    def delete(self, start: int, end: int):
        """Delete part of the input, or all of it if it is selected."""
        start, end = (0, len(self.text)) if self.all else (max(0, start), end)
        self.text, self.at, self.all = self.text[:start] + self.text[end:], start, False

    def move(self, at: int):
        self.at, self.all = max(0, min(len(self.text), at)), False

    def beside(self, step: int) -> int:
        """The cursor position one line up or down."""
        if self.all:
            return 0 if step < 0 else len(self.text)
        lines = spans(self.text, self.size[0] - 3)
        row = max(i for i, (start, _) in enumerate(lines) if start <= self.at)
        if not 0 <= row + step < len(lines):
            return self.at
        start, end = lines[row + step]
        wrapped = row + step + 1 < len(lines) and lines[row + step + 1][0] == end  # its end is the next line's start
        return min(start + self.at - lines[row][0], end - wrapped)

    # --- mouse ---

    def on_mouse(self, button: int, column: int, row: int, released: bool):
        place = (row - 1, column - 1)
        if button in (64, 65):
            self.drag = []
            self.scroll(-3 if button == 64 else 3)
        elif button == 0 and not released:
            self.drag = [place, place]
        elif button == 32 and self.drag:
            self.drag[1] = place
        elif released and self.drag:
            if self.drag[0] != self.drag[1]:
                return self.copy("\n".join(self.rows[r][0][a:b].rstrip() for r, a, b in self.selected(self.rows)))
            self.drag, target = [], self.targets.get(place[0])
            if isinstance(target, Block):
                target.folded = not target.folded
                self.top = self.shown[0]
            elif target is not None:
                self.pick(target)

    def selected(self, rows: list) -> list[tuple[int, int, int]]:
        """What the mouse selected, as (row, start, end)."""
        if not self.drag or self.drag[0] == self.drag[1]:
            return []
        (first, left), (last, right) = sorted(self.drag)
        result = []
        for row in range(first, min(last + 1, len(rows))):
            text = rows[row][0]
            start = len(clip((text, ""), left)[0]) if row == first else 0
            result.append((row, start, len(clip((text, ""), right + 1)[0]) if row == last else len(text)))
        return result

    def scroll(self, lines: int):
        self.top = max(0, self.shown[0] + lines)

    def copy(self, text: str):
        subprocess.run(["pbcopy"], input=text.encode(), env={**os.environ, "LC_CTYPE": "UTF-8"}, stderr=subprocess.DEVNULL)
        self.notice = ("Copied", time.time() + 2)

    # --- drawing ---

    def note(self, text: str, kind: str = "note"):
        self.blocks.append(Block(kind, visible(text)))
        self.dirty = True

    def show(self, message: dict):
        """Add a message of the user to the conversation on screen."""
        self.blocks.append(Block("user", visible(message["content"])))
        self.dirty = True

    def write(self, kind: str, more: str):
        """The next piece of an answer or of the thoughts before it"""
        last = self.blocks[-1] if self.blocks else None
        if not last or last.kind != kind or not last.since:
            self.written()
            last = Block(kind, "", folded=kind == "thought" and not self.unfolded, since=time.time())
            self.blocks.append(last)
        last.text += more
        self.dirty = True

    def written(self):
        """The piece that was being written is complete"""
        for block in self.blocks[-3:]:
            if block.since:
                seconds = time.time() - block.since
                block.title, block.since = f"Thought for {live.span(seconds)}" if seconds >= 1 else "Thought", 0
        self.dirty = True

    def bottom(self, width: int) -> tuple[list[tuple[str, str]], int, tuple[int, int] | None]:
        """The lines between the two rules, the first option shown (or -1), and the cursor as (row, column)."""
        if question := self.question:
            title = wrap(visible(question.title), "b", width)[:4]
            count, first = len(question.options), max(0, question.index - 11)
            lines = []
            for i in range(first, min(first + 12, count)):
                mark, style = (">", "b") if i == question.index else (" ", " ")
                line = f"{mark} {i + 1}. {visible(question.options[i][0])}"
                lines.append((line, style * len(line)))
            return title + lines, first, (-len(title), 0)
        lines = spans(self.text, width - 3)
        row = max(i for i, (start, _) in enumerate(lines) if start <= self.at)
        first = max(0, row - 7)
        column = 2 + sum(map(cells, self.text[lines[row][0] : self.at]))
        drawn = []
        for i, (start, end) in list(enumerate(lines))[first : first + 8]:
            lead = "> " if i == 0 else "  "
            drawn.append((lead + self.text[start:end], "  " + ("r" if self.all else " ") * (end - start)))
        return drawn, -1, None if self.all else (row - first, column)

    def working(self, width: int) -> list[tuple[str, str]]:
        """What the model is doing, with the words of the section of pes serve, and the questions that wait"""
        if not self.busy or self.question:
            return []
        state, reading, last = self.stats.get("state"), self.stats.get("reading") or {}, self.blocks[-1] if self.blocks else None
        writes = last and last.since
        text = f"{'Writing' if last.kind == 'reply' else 'Thinking'}..." if writes else "Asking..."
        if self.stopping.is_set():
            text = "Stopping..."
        elif not writes and self.stats.get("waiting"):
            text = "Waiting for another request..."
        elif not writes and state == "reading":
            text = "Reading..."
            if reading.get("of"):
                left = f", {live.span(reading['seconds_left'])} left" if reading.get("seconds_left") is not None else ""
                text = f"Reading   {reading['done']:,} / {reading['of']:,} tokens ({reading['done'] / reading['of']:.0%}{left})"
        text = f"{'|/-' + chr(92)}"[int(time.time() * 8) % 4] + f" {text}"
        later = [wrap(visible(" ".join(q.split())), "d", width, "  Next: ")[0] for q in self.queue[:3]]
        return [(text, "d" * len(text)), *later]

    def status(self, width: int) -> tuple[str, str]:
        """The speed right now, the memory and the context, as in the section of pes serve. What has no room is left out"""
        if self.notice[0]:
            return self.notice[0], "d" * len(self.notice[0])
        if not self.stats:
            return "", ""
        state, memory = self.stats["state"], self.stats["memory"]
        what = "reading" if state == "reading" and self.stats["reading"]["tokens_per_second"] else "writing"
        speed = self.stats[what]
        n = speed["tokens_per_second"]
        rate = "-" if n is None else f"{n:,.{int(n < 10)}f} tokens/s"
        peak = f" (peak {max(n, speed['peak']):,.0f})" if n is not None and speed["peak"] else ""
        most = memory["limit"] or memory["used"]
        used = f"{memory['used'] / 1e9:.1f} / {most / 1e9:.1f} GB"
        style = "y" if memory["used"] > 1.03 * most else "d"
        now = "b" if speed["now"] and n is not None else "d"
        full = f"{self.talk.used:,} / {setup.short(self.window)}" if self.talk else "-"
        one = [(f"{what.capitalize()} ", "d"), (rate, now), (peak, "d")]
        two, three = [("   Memory ", "d"), (used, style)], [(f"   Context {full}", "d")]
        for parts in (one + two + three, one + two, one[:2] + two, one[1:2] + [("   ", "d")] + two[1:], one[1:2]):
            text = "".join(t for t, _ in parts)
            if len(text) <= width:
                break
        return text, "".join(s * len(t) for t, s in parts)

    def keys(self) -> str:
        if self.question:
            return "↑↓ Choose   enter Pick   esc Back   ^q Quit"
        keys = ["esc Stop"] if self.busy else []
        keys += ["^p Menu"] if self.talk else []
        if self.all:
            keys = ["type to replace   ⌫ Delete all   ^c Copy   esc Cancel"]
        elif self.text:
            keys += ["^a Select all"]
        return "   ".join([*keys, "^q Quit"])

    def draw(self):
        width, height = self.size
        rule = ("─" * width, " " * width)
        bottom, first_option, cursor = self.bottom(width)
        head = f"pes chat   {self.model}"
        after = [*self.working(width), rule, *bottom, rule, self.status(width)]
        after.append((self.keys(), "d" * len(self.keys())))

        view = max(1, height - 2 - len(after))
        lines, owners = [], []
        for block in list(self.blocks):
            part = block.lines(width)
            lines += part
            owners += [block if block.kind == "thought" and i < 1 else None for i in range(len(part))]
        last = max(0, len(lines) - view)
        if self.top is not None and self.top >= last:
            self.top = None
        top = last if self.top is None else self.top
        self.shown = (top, view)
        shown = lines[top : top + view]
        rows = [(head, "d" * len(head)), ("", ""), *shown, *[("", "")] * (view - len(shown)), *after]
        self.targets = {2 + i: owner for i, owner in enumerate(owners[top : top + view]) if owner}
        base = 2 + view + len(after) - len(bottom) - 3  # the first row between the rules
        if first_option >= 0:
            titles = -cursor[0]
            self.targets.update({base + titles + i: first_option + i for i in range(len(bottom) - titles)})
            cursor = None
        rows = [clip(row, width) for row in rows[:height]]
        for row, start, end in self.selected(rows):
            text, style = rows[row]
            rows[row] = (text, style[:start] + "r" * (end - start) + style[end:])

        out = ["\x1b[?2026h\x1b[?25l"]  # show it all at once
        for i, (text, style) in enumerate(rows):
            if i >= len(self.rows) or self.rows[i] != (text, style):
                out.append(f"\x1b[{i + 1};1H\x1b[0m\x1b[2K")
                for run in re.finditer(r"(.)\1*", style):
                    out.append(f"\x1b[{STYLES[run[1]]}m{text[run.start() : run.end()]}")
        self.rows = rows
        out.append("\x1b[0m")
        if cursor and base + cursor[0] < height:
            out.append(f"\x1b[{base + cursor[0] + 1};{cursor[1] + 1}H\x1b[?25h")
        out.append("\x1b[?2026l")
        self.put("".join(out))

    @staticmethod
    def put(text: str):
        data = text.encode("utf-8", "replace")
        while data:
            data = data[os.write(1, data) :]

    def run(self):
        decode = codecs.getincrementaldecoder("utf-8")("replace").decode
        before = termios.tcgetattr(0)
        for number in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, lambda *_: self.quit())
        try:
            tty.setraw(0)
            self.put(ENTER)
            self.start(self.begin)
            while not self.quitting:
                if select.select([0], [], [], 0.1)[0]:
                    data = os.read(0, 65536)
                    if not data:
                        break
                    self.feed(decode(data))
                elif self.pending:
                    self.feed("")
                size = os.get_terminal_size(1)
                if tuple(size) != self.size:
                    self.size, self.rows, self.dirty = tuple(size), [], True
                    self.put("\x1b[2J")
                if self.notice[0] and time.time() > self.notice[1]:
                    self.notice, self.dirty = ("", 0.0), True
                if self.dirty or self.busy:
                    self.dirty = False
                    self.draw()
        except OSError:
            pass  # the terminal was closed
        finally:
            self.stopping.set()
            if self.talk:
                self.talk.stop()
            try:
                self.put(LEAVE)
                termios.tcsetattr(0, termios.TCSAFLUSH, before)
            except (OSError, termios.error):
                pass


def main(args: list[str], folder: str | None) -> bool:
    """`pes chat` before a model is loaded -> whether one has to be. folder: that of the model, if one was named"""
    import web

    if not (section.able() and section.front()):
        raise Refuse("pes chat needs a terminal.")
    if any(x.split("=")[0] == "--host" for x in args):
        raise Refuse("a chat only runs on this Mac. For --host use pes serve.")
    found = running.running()
    if not found:
        web.then = opens
        return True
    port = next((args[i + 1] for i, x in enumerate(args[:-1]) if x == "--port"), next((x[7:] for x in args if x[:7] == "--port="), None))
    fit = [r for r in found if folder and r["model"] == os.path.realpath(folder)]
    if folder and not fit:
        raise Refuse(f"{found[0]['name']} is running at port {found[0]['ports'][0]}. End it first with: pes stop")
    r = fit[0] if len(fit) == 1 and not port else running.choose(options.port(port) if port else None, "chat with")
    unused = [x for x in args if x[:2] == "--" and x.split("=")[0] != "--port"]
    notes = (f"It was running already, so this had no effect: {' '.join(unused)}",) if unused else ()
    UI(Server(r["ports"][0]), r["name"], notes).run()
    if running.alive(r):
        print(f"{r['name']} goes on at port {r['ports'][0]}. " + color.side("End it with: pes stop"))
    return False


def opens(port: int, name: str, log: list[str], note: str):
    """The chat, once the server in this program is ready"""
    UI(Server(port, log), name, (plain(note),) if note else ()).run()
