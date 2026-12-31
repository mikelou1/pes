"""pes chat and pes code: the model in the terminal. They use the `pes serve` that runs, or start one that ends with them.

This is Mini agent with the server of pes behind it. Mini agent follows mini-swe-agent 3.0.0 (MIT license, see
docs/licenses/mini-swe-agent.txt). Chat has no tools: nothing that the model writes there can run a command. Code has
bash, and asks before every command, view_image, which only shows the model a picture, and job, for the commands that run
in the background. A reply without a call ends the turn. When a background command ends after that, the model goes on.
"""
from __future__ import annotations

import argparse
import codecs
import functools
import http.client
import json
import os
import platform
import re
import select
import shlex
import signal
import socket
import subprocess
import sys
import termios
import threading
import time
import tty
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import color
import images
import live
import options
import running
import section
import setup
from computer import Refuse

HOST = "127.0.0.1"  # a chat never talks to another computer
CHATS = Path.home() / ".pes" / ".chats"  # hidden, like the other notes of pes there: the installer looks at what else is in ~/.pes
COMPACT_AT = 0.8  # compact once this part of the context is used
TIMEOUT = 60  # seconds a command may run. --timeout, the menu and the model can change it
MOST = 600  # seconds that the model may ask for, or more if the user allows more
LIMITS = (30, 60, 120, 300, 600, 1800, 3600)  # in the menu
KEEP = 5000  # characters kept from the start and from the end of a command's output

CHAT = """\
You are a helpful assistant in a chat. You have no tools here: you cannot run commands, open files or look things up. \
Answer in the language of the question, and as briefly as it allows."""

CODE = """\
You are a helpful assistant that can interact with a computer. You work as a coding agent on {system}, with a user in {cwd}.
Use the bash tool to inspect, edit and test. Each call runs in a fresh shell without a terminal and is \
stopped after {timeout} seconds, unless you give it another timeout. Start servers and long jobs with background: you go on \
at once, are told when one ends, and the job tool shows its output, waits for it or stops it.
Look first, and see a problem yourself before you change something. Keep changes small, then test them, unusual cases, too. \
Keep calling the tool until the task is done, then reply without a tool call: briefly say what you did, or ask what you need to know."""
SEES = """ \
You can see images: when a question is about an image file, call view_image with its path first, instead of bash. \
That is not running a command, so do it even if you should not run any."""

SUMMARIZE = """\
The context window is almost full, so the conversation so far will be replaced by a summary that you write now, \
in at most {words} words. If there is an earlier summary in it, everything there that may still matter has to be in the \
new one, too, above all what the user told you: nobody can look it up later. """

SECTIONS = {
    "chat": """\
It must let you go on without the user having to repeat anything. Write it in the language of the conversation. \
Keep names, numbers, dates and decisions exactly as they were.

Organize your summary into these sections:

1. Topic: what the conversation is about.
2. The user: what they told you about themselves and the matter, what they want, and their wishes for your answers.
3. Answers so far: what you explained, wrote or worked out. Keep texts and code that may be changed later.
4. Open: questions without an answer yet, and what comes next.

Don't think about it for long. Respond with the summary only.""",
    "code": """\
It must let you continue working on the task without repeating any work that has already been done. It should be \
detailed enough to answer specific questions about what you did, what you found out, and why.

Organize your summary into these sections:

1. Task: what you were asked to do, including all requirements and constraints.
2. Approach: your overall plan and how you have gone about it so far.
3. Key decisions: important choices you made, alternatives you considered, and why you rejected them.
4. Files: every file you created, modified, or inspected (with full paths) and what changed in each.
5. Code details: relevant functions, classes, variables, and commands, and what they do.
6. Important outputs: command outputs, test results, and other observations you will need later.
7. Errors: problems you ran into and how you resolved them (or that they are still unresolved).
8. Current state and next steps: where you are now, what remains to be done, and what to do next.

Don't think about it for long. Respond with the summary only. Do not call any tools.""",
}

SUMMARY = """\
[Context compaction] The earlier conversation was replaced by the summary below. {more}

<summary>
{summary}
</summary>"""

DROPPED = "[Context compaction] The oldest part of the conversation was left out, because there was no room for it any more. {more}"

GO_ON = """\
Your last answer was cut off, because the context was full. It ended with:

{end}

Go on from exactly there. Do not repeat it."""

BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to execute"},
                "timeout": {"type": "number", "description": f"Seconds it may run, if it needs more than usual (at most {MOST})"},
                "background": {"type": "boolean", "description": "Start it and go on at once. It has no time limit, unless you give one"},
            },
            "required": ["command"],
        },
    },
}

JOB = {
    "type": "function",
    "function": {
        "name": "job",
        "description": "See what a background command has written since you last looked. It can also wait for its end or stop it",
        "parameters": {
            "type": "object",
            "properties": {
                "number": {"type": "integer", "description": "The number of the background command"},
                "wait": {"type": "number", "description": f"Seconds to wait for its end first (at most {MOST})"},
                "stop": {"type": "boolean", "description": "Stop it"},
            },
            "required": ["number"],
        },
    },
}

VIEW = {
    "type": "function",
    "function": {
        "name": "view_image",
        "description": "See an image file: a screenshot, a chart, a photo or a scan (PNG, JPEG, HEIC, WebP, GIF, TIFF). You get the picture itself",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "The path of the image file"}},
            "required": ["path"],
        },
    },
}
TOOLS = {"bash": "command", "job": "number", "view_image": "path"}  # and what each one needs
BY_USER = "(stopped by the user)"


class Stopped(Exception):
    """The user pressed Esc."""


class BadReply(Exception):
    """The model sent something that is neither text nor a valid command."""


class TooLong(Exception):
    """The conversation has more tokens than the context."""


def plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text).strip()  # without colors


def seconds(value, most: float) -> float | None:
    """A time that the model gave, if it did"""
    if value in (None, "", False):
        return None
    if value is True:
        return most
    if not 0 <= float(value) < 1e9:
        raise ValueError
    return min(float(value), most) or None


def yes(value) -> bool:
    return value is True or str(value).lower() == "true"


class Command:
    """A bash command that runs, and what it has written since someone looked: the start and the end, if that is long"""

    def __init__(self, text: str, cwd: Path, limit: float | None):
        self.text, self.since, self.limit = text, time.time(), limit
        self.head, self.tail, self.gone = "", "", 0
        self.code, self.why = -1, ""  # how it ended, and why if it was ended
        self.told = False  # the model knows that it has ended
        self.done, self.lock = threading.Event(), threading.Lock()
        env = {**os.environ, "PAGER": "cat", "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1"}
        self.process = subprocess.Popen(
            ["bash", "-c", text], cwd=cwd, env=env, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )  # fmt: skip
        self.timer = threading.Timer(limit or 0, self.end, (f"(timed out after {live.span(limit or 0)})",))
        self.timer.daemon = True
        if limit:
            self.timer.start()

    def follow(self, tell=lambda text: None):
        """Take in what it writes until it has ended. tell: gets the last output"""
        decode = codecs.getincrementaldecoder("utf-8")("replace").decode
        with self.process.stdout as pipe:
            while data := os.read(pipe.fileno(), 65536):
                text = decode(data)
                with self.lock:
                    room = KEEP - len(self.head)
                    self.head, tail = self.head + text[:room], self.tail + text[room:]
                    self.gone += max(0, len(tail) - KEEP)
                    self.tail = tail[-KEEP:]
                    last = self.tail or self.head
                tell(last)
        self.code = self.process.wait()
        self.timer.cancel()
        self.done.set()

    def take(self) -> str:
        """What it has written since the last time"""
        with self.lock:
            text = self.head + (f"\n[... {self.gone} characters cut ...]\n" if self.gone else "") + self.tail
            self.head, self.tail, self.gone = "", "", 0
        return text

    def end(self, why: str):
        """End it and everything it started"""
        if self.process.returncode is None:  # after that its number may belong to another program
            self.why = self.why or why
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except OSError:
                pass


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
            return f"pes serve at port {self.port} has ended. Quit and start pes again."
        except (OSError, ValueError, http.client.HTTPException):
            return ""


# === The conversation ===


def for_api(messages: list[dict], pictures: bool = False) -> list[dict]:
    """Messages as the server wants them. Those of the user that follow each other become one. pictures: with them, not only their marks"""
    result: list[dict] = []
    places: list[dict] = []
    for message in messages:
        shown = {image["n"]: image for image in message.get("extra", {}).get("images", [])}
        message = {key: value for key, value in message.items() if key != "extra"}
        if result and message["role"] == result[-1]["role"] == "user":
            result[-1]["content"] += "\n\n" + message["content"]
            places[-1].update(shown)
        else:
            result.append(message)
            places.append(shown)
    if pictures:
        images.parts(result, places, CHATS)
    return result


def asked(message: dict) -> bool:
    """Whether the user typed this message"""
    return message["role"] == "user" and "kind" not in message.get("extra", {})


def cut(text: str, keep: int) -> str:
    """A text without its middle, if it is longer than this many characters"""
    more = len(text) - keep
    return text if more < 100 else f"{text[: keep // 2]}\n[... {more} characters cut ...]\n{text[len(text) - keep // 2 :]}"


class Conversation:
    """A chat or a task. Every message of the user starts a turn, which ends when the model replies without a command."""

    def __init__(self, ui: UI, mode: str, cwd: Path, resume: Path | None = None):
        self.ui, self.mode, self.cwd = ui, mode, cwd
        self.messages: list[dict] = [{}]
        self.start = 1  # messages before this one, except the first, were replaced by a summary
        self.rate = 0.3  # tokens per byte of the messages, measured with every answer
        self.process: Command | None = None  # that the model waits for
        self.jobs: dict[int, Command] = {}  # in the background, by their number
        self.news: list[str] = []  # what else the model has to know before it goes on
        self.halted = False  # the model was stopped, so it waits for the user
        self.socket: socket.socket | None = None
        self.path = resume or CHATS / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{time.time_ns() % 10**6:06}.json"
        if resume:
            saved = json.loads(resume.read_text())
            self.messages, self.start, self.rate = saved["messages"], saved["start"], saved["rate"]
            self.mode, self.cwd = saved["mode"], Path(saved["cwd"])
            if self.mode == "code" and not self.cwd.is_dir():
                raise RuntimeError(f"its folder {tilde(self.cwd)} is gone")
            over = {extra["job"]: extra["over"] for m in self.messages if "job" in (extra := m.get("extra", {}))}
            self.news = [f"Background command {n} ended when this chat was closed." for n, ended in over.items() if not ended]
        self.prompt()
        self.used = self.tokens()

    def prompt(self):
        """The first message, which says what the model can do here"""
        text, self.notes = CHAT, ""
        if self.mode == "code":
            system = f"{platform.system()} ({platform.machine()})"
            text = CODE.format(system=system, cwd=self.cwd, timeout=f"{self.ui.limit:g}")
            text += SEES if self.ui.sees else ""
            notes = self.cwd / "AGENTS.md"
            if notes.is_file():
                self.notes = cut(notes.read_text(errors="replace"), min(20000, self.ui.window // 2))
                text += f"\n\nProject instructions from AGENTS.md:\n{self.notes}"
        self.messages[0] = {"role": "system", "content": text}

    def context(self) -> list[dict]:
        """What the model gets"""
        return self.messages[:1] + self.messages[self.start :]

    def old(self) -> list[dict]:
        """What a summary can replace: all but the system prompt and a question that has no answer yet"""
        messages = self.messages[self.start :]
        messages = messages[:-1] if messages and asked(messages[-1]) else messages
        return messages if any(m["role"] == "assistant" for m in messages) else []

    # --- how long it is ---

    @staticmethod
    def size(messages: list[dict]) -> int:
        return sum(len(json.dumps(m, ensure_ascii=False).encode("utf-8", "replace")) for m in for_api(messages))

    def guess(self, messages: list[dict]) -> int:
        """About how many tokens these are"""
        return int(self.rate * self.size(messages)) + self.seen(messages)

    def learn(self, tokens: int, messages: list[dict]):
        tokens -= self.seen(messages)
        if tokens >= 100:  # a short text says little about others
            self.rate = min(3.0, max(0.05, tokens / max(1, self.size(messages))))

    def seen(self, messages: list[dict]) -> int:
        """About how many tokens the pictures in these are"""
        found = ((image, m["content"]) for m in messages for image in m.get("extra", {}).get("images", ()))
        return sum(images.tokens(image) for image, text in found if f"[Image #{image['n']}]" in text) if self.ui.sees else 0

    def tokens(self) -> int:
        """Tokens in the context: what the server last counted, plus an estimate for what came after"""
        later: list[dict] = []
        for message in reversed(self.context()):
            if known := message.get("extra", {}).get("tokens"):
                return known + self.guess(later)
            later.insert(0, message)
        return self.guess(later)

    # --- keeping it ---

    def add(self, message: dict, live: bool = False):
        """live: its thoughts and its text are on the screen already"""
        self.messages.append(message)
        self.ui.show(message, live)
        self.save()

    def save(self):
        self.used = self.tokens()
        if len(self.messages) < 2:
            return
        try:
            CHATS.mkdir(mode=0o700, parents=True, exist_ok=True)
            draft = self.path.with_suffix(".tmp")
            with open(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                json.dump({"mode": self.mode, "cwd": str(self.cwd), "start": self.start, "rate": self.rate, "messages": self.messages}, f)
            draft.replace(self.path)
        except OSError as e:
            self.ui.notice = (f"This chat cannot be saved: {e.strerror}", time.time() + 5)

    # --- pictures ---

    def number(self) -> int:
        """For the next picture of this chat"""
        return 1 + max([0, *self.ui.pictures, *(image["n"] for m in self.messages for image in m.get("extra", {}).get("images", ()))])

    def keep(self, n: int, picture: SimpleNamespace) -> dict:
        """Put a picture next to the saved chat, so that it is still there when its file is not -> what the message says about it"""
        name = f"{self.path.stem}-{n}-{time.time_ns() % 10**6:06}.{picture.kind}"
        CHATS.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(os.open(CHATS / name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            f.write(picture.data)
        return {"n": n, "file": name, "kind": picture.kind, "name": picture.name, "width": picture.width, "height": picture.height}

    def said(self, text: str) -> dict:
        """A message of the user, with the pictures that are marked in it"""
        numbers = dict.fromkeys(int(n) for n in images.MARK.findall(text))
        found = [self.keep(n, self.ui.pictures[n]) for n in numbers if n in self.ui.pictures]
        return {"role": "user", "content": text, **({"extra": {"images": found}} if found else {})}

    def look(self, path: str) -> tuple[str, dict]:
        """What the model gets when it opens a picture -> the text for it, and what the message keeps"""
        try:
            picture = images.load(self.cwd / Path(path).expanduser())
            image = self.keep(self.number(), picture)
        except (images.Bad, OSError, RuntimeError) as e:
            return f"Error: {e}", {"output": f"{e}", "code": 1, "why": "(could not be opened)"}
        return f"[Image #{image['n']}]", {"output": "", "code": 0, "why": "", "images": [image]}

    # --- a turn ---

    def turn(self, text: str = ""):
        """An answer to this message, or without one to the end of a background command"""
        self.halted = True  # until it ends by itself
        self.tell()
        if text:
            self.add(self.said(text))
        elif self.messages[-1]["role"] != "user":
            self.halted = False
            return
        compacted = full = False  # since the last answer; the server says that there is no room
        bad = cuts = 0  # replies that could not be used, answers that were cut off
        while True:
            seen = len(self.ui.blocks)
            try:
                while self.mode == "code" and self.ui.queue:
                    self.add(self.said(self.ui.queue.pop(0)))
                if not asked(self.messages[-1]):
                    self.tell()
                if (full or self.used >= COMPACT_AT * self.ui.window) and not compacted and not self.alone():
                    compacted, full = self.compact(), False
                if self.messages[-1]["role"] == "assistant":
                    self.go_on(self.messages[-1]["content"])
                reply = self.ask(self.context())
                compacted = False
                if reply["extra"]["finish"] == "length":
                    cuts += 1
                    reply.pop("tool_calls", None)  # it is not complete
                    if reply["content"].strip():
                        self.add(reply, live=True)
                    if cuts > 3 or not self.old():
                        raise RuntimeError("The answer needs more room than the context has. Ask for a shorter one, or start pes with more --context.")
                    compacted = self.compact()
                    if reply["content"].strip():
                        self.go_on(reply["content"])
                    continue
                commands = self.commands(reply)
                bad = 0
                self.add(reply, live=True)
                if commands:
                    self.act(commands)
                elif not (self.mode == "code" and (self.ui.queue or self.wakes())):
                    self.halted = False
                    return
            except Stopped:
                on = "".join(f" Background command {n} goes on." for n, _ in self.running())
                return self.ui.note(("Stopped. Say what to do next." if self.mode == "code" else "Stopped.") + on)
            except BadReply as e:
                problem = f"Your reply could not be used: {e} Call the bash tool or reply with text."
                self.add({"role": "user", "content": problem, "extra": {"kind": "note"}})
                bad += 1
                if bad == 3:
                    bad = 0
                    if not self.recover("The model sent 3 unusable replies in a row.", len(self.ui.blocks)):
                        return
            except TooLong as e:
                if not compacted and self.old() and not self.alone():
                    full = True  # the number of tokens was only an estimate until now
                elif asked(self.messages[-1]):
                    self.messages.pop()
                    self.save()
                    return self.ui.give_back(text, f"{e} Shorten this message, or start pes with more --context.")
                elif not self.recover(str(e), seen):
                    return
            except Exception as e:
                if problem := self.ui.server.dead():
                    return self.ui.note(problem, "error")
                if not self.recover(f"{e or type(e).__name__}", seen):
                    return

    def alone(self) -> bool:
        """Whether the message that waits for an answer is too long by itself, so that no summary would help"""
        last = self.messages[-1]
        return asked(last) and self.guess([self.messages[0], last]) >= self.ui.window

    def go_on(self, text: str):
        """Ask for the rest of an answer that was cut off"""
        extra = {"kind": "note", "shown": "The answer was cut off, because the context was full. It goes on here."}
        self.add({"role": "user", "content": GO_ON.format(end=text.strip()[-1500:]), "extra": extra})

    def recover(self, problem: str, seen: int) -> bool:
        """Offer ways out of an error. Returns whether to go on."""
        self.ui.note(problem[:1000], "error")
        options = [("Try again", "again")]
        if self.old():
            options += [("Compact the chat, then try again", "compact"), ("Leave out the oldest messages, then try again", "drop")]
        choice = self.ui.choose("That didn't work. What now?", [*options, ("Leave it", None)])
        if choice:
            del self.ui.blocks[seen:]
        if choice == "compact":
            self.compact_now()
        elif choice == "drop":
            self.drop()
        return choice is not None

    # --- the model ---

    def ask(self, messages: list[dict], most: int = 0, effort: str = "") -> dict:
        """Get a reply, which shows while it is written and can be stopped. most: a summary with at most so many tokens, which doesn't show"""
        ui = self.ui
        body = {"model": ui.model, "messages": for_api(messages, ui.sees), "stream": True, "stream_options": {"include_usage": True}}
        if self.mode == "code":
            body["tools"] = [BASH, JOB, VIEW] if ui.sees else [BASH, JOB]  # also for a summary: without it the server would have to read everything again
        if most:
            body["max_tokens"] = most
        if effort:
            body["reasoning_effort"] = effort
        connection = ui.server.connect(600)
        answer = SimpleNamespace(text="", thought="", calls={}, tokens=0, finish="")
        ui.doing, ui.count, ui.wrote = "compact" if most else "answer", 0, False
        try:
            connection.connect()
            self.socket = connection.sock
            if ui.stopping.is_set():
                raise Stopped
            connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise self.problem(response.read(), messages)
            self.read(response, answer, bool(most))
        except Exception:
            if ui.stopping.is_set():
                if answer.text.strip() and not most:  # what is there stays in the conversation
                    answer.calls, answer.tokens, answer.finish = {}, 0, "stopped"
                    ui.written()
                    self.add(self.message(answer), live=True)
                raise Stopped from None
            raise
        finally:
            self.socket = None
            connection.close()
            ui.written()
            ui.doing = ""
        self.learn(answer.tokens, [*messages, self.message(answer)])
        return self.message(answer)

    @staticmethod
    def message(answer: SimpleNamespace) -> dict:
        reply = {"role": "assistant", "content": answer.text, "extra": {"tokens": answer.tokens, "finish": answer.finish}}
        if answer.thought:
            reply["reasoning_content"] = answer.thought
        if answer.calls:
            reply["tool_calls"] = [
                {
                    "id": call["id"] or f"call_{time.time_ns()}_{index}",
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
                for index, call in sorted(answer.calls.items())
            ]
        return reply

    def problem(self, reply: bytes, messages: list[dict]) -> Exception:
        """What an error of the server says"""
        try:
            error = json.loads(reply)["error"]
        except (ValueError, LookupError, TypeError):
            return RuntimeError(reply.decode(errors="replace") or "The server sent an empty answer.")
        if error.get("code") == "context_length_exceeded":
            self.learn(error["n_prompt_tokens"], messages)
            return TooLong(f"The chat is too long for the context: {error['n_prompt_tokens']:,} of {error['n_ctx']:,} tokens.")
        return RuntimeError(f"The server says: {error['message']}")

    def read(self, response, answer: SimpleNamespace, quiet: bool):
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
                self.ui.count += any(delta.get(key) for key in ("reasoning_content", "content", "tool_calls"))
                if more := delta.get("reasoning_content"):
                    answer.thought += more
                    quiet or self.ui.write("thought", more)
                if more := delta.get("content"):
                    answer.text += more
                    quiet or self.ui.write("reply", more)
                for part in (delta.get("tool_calls") or []) if self.mode == "code" else []:  # a chat runs nothing, whatever comes
                    call = answer.calls.setdefault(part.get("index", 0), {"id": "", "name": "", "arguments": ""})
                    call["id"] = call["id"] or part.get("id") or ""
                    call["name"] = call["name"] or part.get("function", {}).get("name") or ""
                    call["arguments"] += part.get("function", {}).get("arguments") or ""
                    self.ui.doing = "compact" if quiet else "call"
            self.ui.wrote = bool(answer.text)
        if self.ui.stopping.is_set():
            raise Stopped
        if not answer.finish:
            raise RuntimeError("The answer ended too early.")

    def commands(self, reply: dict) -> list[tuple[str, str, str | int, SimpleNamespace]]:
        """The calls in a reply as (call id, tool, command or path or number, the rest)."""
        result = []
        for call in reply.get("tool_calls", []):
            name = call["function"]["name"]
            if name not in TOOLS:
                raise BadReply(f"There is no tool named {name!r}.")
            try:
                given = json.loads(call["function"]["arguments"])
                value = given[TOOLS[name]]
                value = int(value) if name == "job" and not isinstance(value, bool) else value
            except (ValueError, LookupError, TypeError):
                value = None
            if not isinstance(value, int if name == "job" else str):
                raise BadReply(f"The {name} tool needs a JSON object with a '{TOOLS[name]}' {'number' if name == 'job' else 'string'}.")
            try:
                most = max(MOST, self.ui.limit)
                more = SimpleNamespace(timeout=seconds(given.get("timeout"), most), wait=seconds(given.get("wait"), most))
            except (ValueError, TypeError):
                raise BadReply(f"The {'wait' if name == 'job' else 'timeout'} must be a number of seconds.") from None
            more.background, more.stop = yes(given.get("background")), yes(given.get("stop"))
            result.append((call["id"], name, value, more))
        if not result and not reply["content"].strip():
            if self.mode == "chat":
                raise RuntimeError("The model wrote an empty answer.")
            raise BadReply("It was empty.")
        return result

    # --- compaction ---

    def compact(self) -> bool:
        """Replace the conversation so far with a summary by the model. Until that is complete nothing changes. -> whether there was something to replace"""
        old = self.old()
        if not old:
            return False
        window, before = self.ui.window, self.tokens()
        words = max(100, min(window // 30, 1000)) // 10 * 10
        self.ui.about = words * 3 // 2
        request = SUMMARIZE.format(words=f"{words:,}") + SECTIONS[self.mode]
        request += " The images will be gone, too: say what matters in them." if self.seen(old) else ""
        messages = [self.messages[0], *old, {"role": "user", "content": request, "extra": {"kind": "summarize"}}]
        left = window - min(before, self.guess(messages)) - self.guess(messages[-1:]) - 50
        most = max(min(window // 3, 1500), min(window // 5, 16000, left))  # tokens, thoughts included. Usually nothing has to be shortened
        for effort in ("", "low"):  # a second time with short thoughts, although the server then reads everything again
            try:
                reply = self.ask(self.shorten(messages, window - most - 50), most, effort)
            except TooLong:  # now it is known how many tokens the messages have
                try:
                    reply = self.ask(self.shorten(messages, int(0.9 * (window - most))), most, effort)
                except TooLong:
                    raise RuntimeError("The chat is too long, even for a summary.") from None
            summary, whole = reply["content"].strip(), reply["extra"]["finish"] != "length"
            if summary and whole:
                break
        else:
            what = f"the summary got longer than {most:,} tokens" if summary else "the model wrote no summary"
            raise RuntimeError(f"The chat could not be compacted: {what}. Nothing was changed.")
        self.replace(SUMMARY.format(summary=summary, more=self.latest(old)), old, before, ("Compacted", "became a summary"), summary)
        return True

    def replace(self, content: str, old: list[dict], before: int, what: tuple[str, str], summary: str):
        """Put this message in the place of the old ones, which stay in the saved chat. summary: the part of it that must never get lost"""
        at = self.start + len(old)
        message = {"role": "user", "content": content, "extra": {"kind": "summary", "summary": summary}}
        after = self.guess([self.messages[0], message, *self.messages[at:]])
        message["extra"]["shown"] = f"{what[0]} from {before:,} to {after:,} tokens: {len(old)} messages {what[1]}"
        for later in self.messages[at:]:
            later.get("extra", {}).pop("tokens", None)  # it counted what is gone now
        self.messages.insert(at, message)
        self.start = at
        self.ui.show(message)
        self.save()

    def latest(self, old: list[dict]) -> str:
        """The end of the old messages, word for word"""
        room = max(500, self.ui.window // 4)  # characters
        text = "Files and installed packages are unchanged. " * (self.mode == "code")
        text += "".join(f"Background command {n} is still running: {cut(job.text, 300)}\n" for n, job in self.running())
        if request := next((m["content"] for m in reversed(self.messages[: self.start + len(old)]) if asked(m)), ""):
            text += f"The user's latest message before this, word for word:\n\n<message>\n{cut(request, room)}\n</message>"
        last = old[-1]
        if last["role"] == "assistant" and not last.get("tool_calls") and last["content"].strip():
            text += f"\n\nYour answer to it:\n\n<answer>\n{cut(last['content'].strip(), room)}\n</answer>"
        elif self.mode == "code":
            text += "\n\nThe work on it is not finished. Go on with it."
        return text

    def shorten(self, messages: list[dict], most: int) -> list[dict]:
        """The same messages with at most so many tokens: long texts lose their middle, the oldest first. If that is not enough, the oldest messages go.
        An earlier summary stays whole, because only there is what came before it"""
        sizes = [self.guess([m]) for m in messages]
        if sum(sizes) <= most:
            return messages
        messages = [dict(m) for m in messages]
        for i, m in enumerate(messages):
            if sum(sizes) > most and self.seen([m]):
                m["extra"] = {}  # its mark stays
                sizes[i] = self.guess([m])
        first = 1
        if summary := messages[1].get("extra", {}).get("summary"):
            messages[1]["content"], first = SUMMARY.format(summary=summary, more=""), 2  # without the last messages before it
            sizes[1] = self.guess(messages[1:2])
        for keep in (4000, 1000, 200):
            for i, m in enumerate(messages[first:-1], first):
                if sum(sizes) <= most:
                    return messages
                m["content"] = cut(m["content"], keep)
                m.pop("reasoning_content", None)
                if m.get("tool_calls"):
                    m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": self.brief(c["function"]["arguments"], keep)}} for c in m["tool_calls"]]
                sizes[i] = self.guess([m])
        for first in range(first, 0, -1):
            while len(messages) > first + 1 and (sum(sizes) > most or messages[first]["role"] == "tool"):  # a result needs its command
                del messages[first], sizes[first]
        return messages

    @staticmethod
    def brief(arguments: str, keep: int) -> str:
        return arguments if len(arguments) < keep + 100 else json.dumps({key: cut(str(value), keep) for key, value in json.loads(arguments).items()})

    def drop(self):
        """Without the model: leave out the oldest messages, until the rest fills at most half of the context"""
        old, before, room = self.old(), self.tokens(), self.ui.window // 2 - self.guess(self.messages[:1])
        at = len(old)
        while at and (size := self.guess([old[at - 1]])) <= room:
            at, room = at - 1, room - size
        while at < len(old) and old[at]["role"] == "tool":
            at += 1
        if at:
            text, summary = DROPPED.format(more=self.latest(old[:at])), old[0].get("extra", {}).get("summary", "")
            text += f"\n\nA summary of what came before it:\n\n<summary>\n{summary}\n</summary>" if summary else ""
            self.replace(text, old[:at], before, ("Shortened", "were left out"), summary)

    def compact_now(self):
        """Compact however full the context is."""
        try:
            if not self.compact():
                self.ui.note("Nothing to compact yet.")
        except Stopped:
            self.ui.note("Compaction stopped. Nothing was changed.")
        except Exception as e:
            self.ui.note(self.ui.server.dead() or f"{e or type(e).__name__}"[:1000], "error")

    # --- commands ---

    def act(self, commands: list[tuple[str, str, str | int, SimpleNamespace]]):
        """Run the commands of a reply, asking first unless the user turned that off. Pictures and commands that run already need no question."""
        count, done, why = sum(name == "bash" for _, name, *_ in commands), 0, "(not run)"
        try:
            if count and not self.ui.auto:
                title = "Run this command?" if count == 1 else f"Run these {count} commands?"
                options = [("Yes, run it", "yes"), ("Yes, and don't ask again in this chat", "auto")]
                answer = self.ui.choose(title, [*options, ("No, and say what to do instead", None)])
                if answer is None:
                    why = "(declined by the user, not run)"
                    raise Stopped
                self.ui.auto = answer == "auto"
            for call, name, value, more in commands:
                if self.ui.stopping.is_set():
                    raise Stopped
                if name == "bash":
                    content, extra = self.launch(value, more.timeout) if more.background else self.run(value, more.timeout or self.ui.limit)
                else:
                    content, extra = self.job(value, more) if name == "job" else self.look(value)
                done += 1
                self.add({"role": "tool", "tool_call_id": call, "content": content, "extra": extra})
            if self.ui.stopping.is_set():
                raise Stopped
        finally:  # every tool call needs a result, or the server rejects the conversation
            for call, *_ in commands[done:]:
                content, extra = self.result("", -1, why)
                self.add({"role": "tool", "tool_call_id": call, "content": content, "extra": extra})

    @staticmethod
    def result(output: str, code: int, why: str) -> tuple[str, dict]:
        return f"exit code {code} {why}\n{output}", {"output": output, "code": code, "why": why}

    def run(self, command: str, limit: float) -> tuple[str, dict]:
        """Run a command with live output, and wait for its end -> what the model gets, and what the message keeps"""
        ui = self.ui
        ui.doing, ui.output, ui.since, ui.until = "run", "", time.time(), limit
        try:
            process = self.process = Command(command, self.cwd, limit)
            if ui.stopping.is_set():
                process.end(BY_USER)
            process.follow(lambda text: setattr(ui, "output", text))
            content, extra = self.result(process.take(), process.code, process.why)
            if process.why.startswith("(timed out"):
                content += f"\n[If it needs longer, give it a timeout of up to {max(MOST, ui.limit):g} seconds, or run it in the background.]"
            return content, extra
        except (OSError, ValueError) as e:
            return self.result("", -1, f"(could not start: {e})")
        finally:
            self.process, ui.doing = None, ""

    # --- commands in the background ---

    def running(self) -> list[tuple[int, Command]]:
        return [(n, job) for n, job in list(self.jobs.items()) if not job.done.is_set()]

    def launch(self, command: str, limit: float | None) -> tuple[str, dict]:
        """Start a command and go on. One that ends within a second gives its result at once, because then something is usually wrong"""
        try:
            job = Command(command, self.cwd, limit)
        except (OSError, ValueError) as e:
            return self.result("", -1, f"(could not start: {e})")
        n = 1 + max([0, *self.jobs, *(m["extra"]["job"] for m in self.messages if "job" in m.get("extra", {}))])
        self.jobs[n] = job

        def follow():
            job.follow()
            self.ui.wake()

        threading.Thread(target=follow, daemon=True).start()
        until = time.time() + 1
        while not job.done.wait(0.05) and time.time() < until and not self.ui.stopping.is_set():
            pass
        return self.report(n, job, "has started")

    def report(self, n: int, job: Command, what: str) -> tuple[str, dict]:
        """What the model gets about a background command: its end, or that it goes on, and its new output"""
        job.told = over = job.done.is_set()  # first, so that nothing it writes after this gets lost
        output = job.take()
        if over:
            content, extra = self.result(output, job.code, job.why)
            return f"Background command {n} has ended: {content}", {**extra, "job": n, "over": True}
        text = f"Background command {n} {what}. " + (f"New output:\n{output}" if output.strip() else "It has written nothing new.")
        return text, {"output": output, "code": 0, "why": f"(background command {n} {what})", "job": n, "over": False}

    def job(self, n: int, more: SimpleNamespace) -> tuple[str, dict]:
        """The job tool: look at a background command, wait for it or stop it"""
        job, ui = self.jobs.get(n), self.ui
        if not job or job.told:
            others = ", ".join(str(i) for i, _ in self.running())
            text = f"Background command {n} is not running. " + (f"These are: {others}." if others else "None is.")
            return text, {"output": "", "code": 1, "why": "(not running)"}
        if more.stop:
            job.end("(stopped)")
            job.done.wait(5)
        elif more.wait:
            ui.doing, ui.since, ui.until = f"wait {n}", time.time(), more.wait
            until = time.time() + more.wait
            while not job.done.wait(0.05) and time.time() < until and not ui.stopping.is_set() and not ui.queue:
                pass
            ui.doing = ""
        return self.report(n, job, f"is still running, for {live.span(time.time() - job.since)} now")

    def wakes(self) -> bool:
        """Whether a background command has ended that the model waits for"""
        return any(job.done.is_set() and not job.told and job.why != BY_USER for job in list(self.jobs.values()))

    def tell(self):
        """Tell the model what has happened since its last step"""
        while self.news:
            self.add({"role": "user", "content": self.news.pop(0), "extra": {"kind": "note"}})
        for n, job in list(self.jobs.items()):
            if job.done.is_set() and not job.told:
                content, extra = self.report(n, job, "")
                self.add({"role": "user", "content": content, "extra": {**extra, "kind": "job"}})

    def close(self):
        """Nothing goes on without its chat"""
        self.stop()
        for _, job in self.running():
            job.end(BY_USER)

    def stop(self):
        """End the answer and the command that the model waits for"""
        if process := self.process:
            process.end(BY_USER)
        if self.socket:
            try:
                self.socket.shutdown(socket.SHUT_RDWR)  # wakes the thread that waits, and the server stops calculating
            except OSError:
                pass


# === Text. A line on screen is a pair: its text, and as many style letters (" " plain, b, d, r, e, y, c, as in STYLES) ===

STYLES = {" ": "0", "b": "0;1", "d": "0;2", "r": "0;7"}  # plain, bold, dim, reversed
FOLDS = ("thought", "output", "summary")  # blocks that can be folded
STYLES.update({"e": "0;31", "y": "0;33", "c": f"0;{section.EXPERTS}"} if color.on(sys.stdout) else {"e": "0;1", "y": "0;1", "c": "0"})  # as in color.py: red not possible, yellow a warning; c: a bar


def tilde(path) -> str:
    text = re.sub(rf"^{re.escape(str(Path.home()))}(?=/|$)", "~", str(path))
    return text if len(text) <= 60 else f".../{Path(path).name}"


def visible(text: str) -> str:
    """Make control characters visible, so that no text can move the cursor, and no command can hide a part of itself."""
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069]", "\ufffd", text)
    return text.expandtabs(4)


def printed(output: str) -> str:
    """Command output as a terminal would leave it, without colors and overwritten lines."""
    output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[ -/]*[0-Z\\-~]", "", output)
    return visible(re.sub(r"[^\n]*\r(?!\n)", "", output.replace("\r\n", "\n")).strip("\n"))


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

    def __init__(self, kind: str, text: str, title: str = "", folded: bool = False, since: float = 0, call: str = ""):
        self.kind, self.text, self.title, self.folded, self.since, self.call = kind, text, title, folded, since, call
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
        if self.kind in FOLDS:
            lines = wrap(f"{'▸' if self.folded else '▾'} {self.title}", " ", width)
            return lines if self.folded or not self.text else lines + wrap(self.text, "d", width, "  ")
        lead = {"user": "> ", "command": "$ "}.get(self.kind, "")
        lines = wrap(self.text, {"user": "b", "error": "e", "note": "d"}.get(self.kind, " "), width, lead)
        return lines + (wrap(self.title, "d", width, "  ") if self.title else [])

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
    def __init__(self, server: Server, name: str = "", notes: tuple = (), mode: str = "chat"):
        self.server, self.model, self.notes, self.mode = server, name, notes, mode
        self.window = 0  # tokens that the context has room for
        self.stats: dict = {}  # what the server says about itself, see live.stats
        self.talk: Conversation | None = None
        self.seen = 0  # tokens of the conversation while an answer is written
        self.auto = False  # run commands without asking
        self.limit: float = TIMEOUT  # seconds a command may run
        self.unfolded = False  # show thoughts, outputs and summaries in full
        self.doing = ""  # answer, call (a command is being written), run, wait N (for a background command) or compact
        self.output, self.since, self.until = "", 0.0, 0.0  # of the running command: its last output, when it started, and its limit
        self.count, self.about, self.wrote = 0, 1, False  # of the answer that comes: its tokens, how many a summary usually has, whether it is text already
        self.busy = 0.0  # when the running answer was asked for, or 0
        self.stopping = threading.Event()
        self.look = threading.Event()  # the numbers may have changed
        self.queue: list[str] = []  # messages typed during an answer
        self.question: SimpleNamespace | None = None
        self.one_question = threading.Lock()
        self.handover = threading.RLock()
        self.choosing = False  # the menu is open
        self.quitting = False

        self.sees = False  # whether the model takes pictures
        self.sent = ""  # the last message, which may come back
        self.pictures: dict[int, SimpleNamespace] = {}  # those that were dropped or pasted here, by the number in their mark
        self.text, self.at = "", 0  # the input and the cursor in it
        self.anchor: int | None = None  # the input is selected from here to the cursor
        self.field: tuple = ()  # the input on the screen: its first row, the first line shown, and where each line starts and ends
        self.sweep: int | None = None  # where the mouse was pressed in the input, as long as it is held
        self.clicks = (0, 0.0, ())  # how many in a row, when the last one was, and where
        self.place = (1, 1)  # of the cursor, as (row, column)
        self.asked: list[tuple[int, int]] = []  # for every time the terminal was asked for it: the place it should have had
        self.painted = 0.0  # when all rows were last drawn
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
                self.sees = "image" in (model.get("architecture") or {}).get("input_modalities", ())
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

    def new(self, cwd: Path | None = None, resume: Path | None = None):
        count = len(self.talk.running()) if self.talk else 0
        if count:
            title = "This ends the background command of this chat." if count == 1 else f"This ends the {count} background commands of this chat."
            if not self.choose(title, [("Go on", True), ("Stay here", False)]):
                return
        try:
            talk = Conversation(self, self.talk.mode if self.talk else self.mode, cwd or (self.talk.cwd if self.talk else here()), resume)
        except Exception as e:
            return self.note(f"Could not open that: {e or type(e).__name__}", "error")
        if self.talk:
            self.talk.close()
        self.talk, self.auto, self.blocks, self.top = talk, False, [], None
        self.pictures = {n: picture for n, picture in self.pictures.items() if f"[Image #{n}]" in self.text}
        for message in talk.messages[1:]:
            self.show(message)
        resume or self.note(self.greeting())

    def greeting(self) -> str:
        if self.talk.mode == "chat":
            return f"Chat with {self.model}. It answers with text only. To let it run commands, switch to Code with Tab."
        following = ", following its AGENTS.md" if self.talk.notes else ""
        limit = f"One that runs longer than {live.span(self.limit)} is stopped; the menu can change that."
        return f"Code in {tilde(self.talk.cwd)}{following}. It can run commands on this Mac, and asks before each one. {limit}"

    def switch(self):
        """Between Chat and Code. The messages stay"""
        talk = self.talk
        if self.busy:
            self.notice = ("Stop the answer first", time.time() + 2)
            return
        talk.mode, self.auto = "code" if talk.mode == "chat" else "chat", False
        talk.prompt()
        text = self.greeting()
        if len(talk.messages) > 1:
            talk.save()
            speed = (self.stats.get("reading") or {}).get("tokens_per_second")
            text += f" The next answer reads the whole chat again: {talk.used:,} tokens" + (f", about {live.span(talk.used / speed)}." if speed else ".")
        else:
            self.blocks = []
        self.note(text)

    def sessions(self) -> list[tuple[str, Path]]:
        """Saved chats as (title, path), latest first."""
        result = []
        for path in sorted(CHATS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                saved = json.loads(path.read_text())
                first = next(m["content"] for m in saved["messages"][1:] if asked(m))
                kind = "Chat" if saved["mode"] == "chat" else f"Code in {tilde(saved['cwd'])}"
            except (OSError, ValueError, LookupError, TypeError, StopIteration):
                continue
            if path != self.talk.path:
                when = time.strftime("%d %b %H:%M", time.localtime(path.stat().st_mtime))
                result.append((f"{when}  {' '.join(first.split())[:40]}  ({kind})", path))
            if len(result) == 20:
                break
        return result

    def pick_session(self):
        saved = self.sessions()
        if not saved:
            return self.note("No earlier chats.")
        if path := self.choose("Earlier chats", saved):
            self.new(resume=path)

    def pick_folder(self):
        at = self.talk.cwd
        while True:
            try:
                inside = sorted((p for p in at.iterdir() if p.is_dir() and p.name[0] != "."), key=lambda p: p.name.lower())
            except OSError:
                inside = []
            options = [("Work here", "here"), ("Up one folder", at.parent), *((f"{p.name}/", p) for p in inside)]
            choice = self.choose(tilde(at), options)
            if choice is None:
                return
            if choice == "here":
                return self.new(at)
            at = choice

    def toggle_auto(self):
        self.auto = not self.auto

    def pick_limit(self):
        limits = sorted({*LIMITS, self.limit})
        options = [(live.span(x) + " (now)" * (x == self.limit), x) for x in limits]
        limit = self.choose("Stop a command after how long? The model can ask for more time for one command, and background commands have no limit.", options)
        if limit and limit != self.limit:
            self.limit, talk = limit, self.talk
            if len(talk.messages) > 1:  # a new system prompt would make the server read everything again
                talk.news.append(f"The user changed the time limit: from now on a command is stopped after {limit:g} seconds, unless you give it another timeout.")
            else:
                talk.prompt()
            self.notice = (f"Commands are stopped after {live.span(limit)}", time.time() + 3)

    def wake(self):
        """Let the model go on when a background command has ended after its answer. Not after Esc or a no, and not under an open menu"""
        with self.handover:
            talk = self.talk
            if talk and talk.mode == "code" and not (self.busy or self.choosing or self.quitting or talk.halted) and talk.wakes():
                self.job(talk.turn)

    def watch(self):
        """Ask the server for its numbers: twice a second during an answer, and once after it"""
        while not self.quitting:
            self.look.clear()
            try:
                self.stats, self.dirty = self.server.get("/stats"), True
                self.seen = self.stats["chat"]["tokens"] if self.busy and self.stats["state"] in ("reading", "writing") and not self.stats["waiting"] else 0
            except (OSError, ValueError, LookupError, http.client.HTTPException):
                self.stats, self.dirty = {}, True
            self.look.wait(0.5 if self.busy else None)
            if not self.busy:
                time.sleep(0.5)  # memory goes back a little later

    def menu(self, slash: bool = False):
        code = self.talk.mode == "code"
        if self.busy:
            options = [("Stop", self.stop)]
        else:
            self.choosing = True  # until something was chosen the model does not go on by itself
            options = [
                ("New chat", self.new),
                ("Continue an earlier chat...", self.pick_session),
                (f"Compact now ({self.talk.used:,} of {self.window:,} tokens used)", lambda: self.job(self.talk.compact_now)),
                ("Switch to Chat (cannot run anything)" if code else "Switch to Code (can run commands)", self.switch),
            ]
            options += [("Work in another folder...", self.pick_folder)] if code else []
        options += [("Ask before each command" if self.auto else "Run commands without asking", self.toggle_auto)] if code else []
        options += [(f"Time limit of commands ({live.span(self.limit)})...", self.pick_limit)] if code else []
        options += [(f"Stop background command {n}: {' '.join(job.text.split())[:50]}", functools.partial(job.end, BY_USER)) for n, job in self.talk.running()]
        what = "thoughts and outputs" if code else "thoughts"
        options += [
            (f"{'Fold' if self.unfolded else 'Unfold'} {what}", self.toggle_folds),
            ("Copy the last answer", self.copy_reply),
            ("Quit", self.quit),
        ]
        try:
            if action := self.choose("Menu", options):
                action()
            elif slash:
                self.insert("/")
        finally:
            self.choosing = False
            self.wake()

    def toggle_folds(self):
        self.unfolded = not self.unfolded
        for block in self.blocks:
            block.folded = block.kind in FOLDS and not self.unfolded

    def copy_reply(self):
        replies = [m["content"] for m in self.talk.messages if m["role"] == "assistant" and m["content"].strip()]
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
                self.sent = text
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
                    self.wake()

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
            self.pending = self.pending[match.end() :]
            if place := re.fullmatch(r"\x1b\[(\d+);(\d+)R", match[0]):
                self.on_place(int(place[1]), int(place[2]))
                continue
            self.dirty = True
            found = match.groupdict() if match.re is KEYS else {}
            if found.get("mouse"):
                self.on_mouse(*map(int, found["mouse"][:-1].split(";")), found["mouse"][-1] == "m")
                continue
            self.drag = []
            if found.get("paste") is not None:
                if not self.question:
                    self.last_key = time.time()
                    self.paste(re.sub(r"\r\n?", "\n", found["paste"]))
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
        elif key == "\t" and self.talk:
            self.start(self.switch)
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

    @property
    def mark(self) -> tuple[int, int] | None:
        """The part of the input that is selected"""
        return None if self.anchor in (None, self.at) else (min(self.anchor, self.at), max(self.anchor, self.at))

    def on_input_key(self, key: str):
        text, at, end, mark = self.text, self.at, len(self.text), self.mark
        self.last_key = time.time()
        shift = False
        if (held := re.fullmatch(r"\x1b\[1;(\d+)([ABCDHF])", key)) and int(held[1]) - 1 & 1:  # an arrow with Shift
            shift, rest = True, int(held[1]) - 1
            key = f"\x1b[1;{rest}{held[2]}" if rest > 1 else f"\x1b[{held[2]}"
        if key == "\x1b":
            if mark:
                self.anchor = None
            else:
                self.stop()
        elif key == "\x03":  # Ctrl+C
            if mark:
                self.copy(text[slice(*mark)])
            elif self.busy:
                self.stop()
            elif text:
                self.delete(0, end)
            else:
                self.quit()
        elif key == "\r":
            if text.strip():
                self.anchor = None
                self.delete(0, end)
                self.submit(text.strip())
        elif key in ("\n", "\x1b\r"):  # Ctrl+J, Alt+Enter, and Shift+Enter where the terminal reports it
            self.insert("\n")
        elif key == "\x16":  # Ctrl+V
            self.from_clipboard()
        elif key == "\x01":  # Ctrl+A, and Cmd+A where the terminal reports it
            self.anchor, self.at = 0, end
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
            self.move(mark[0] if mark and not shift else at - 1, shift)
        elif key in RIGHT:
            self.move(mark[1] if mark and not shift else at + 1, shift)
        elif key in UP or key in DOWN:
            self.move(self.beside(-1 if key in UP else 1), shift)
        elif key in HOME:
            self.move(text.rfind("\n", 0, at) + 1, shift)
        elif key in END:
            self.move(end if "\n" not in text[at:] else text.index("\n", at), shift)
        elif key in WORD_LEFT:
            self.move(re.search(r"\S*\s*$", text[:at]).start(), shift)
        elif key in WORD_RIGHT:
            self.move(at + re.match(r"\s*\S*", text[at:]).end(), shift)
        elif len(key) == 1 and key.isprintable():
            self.insert(key)

    def paste(self, text: str):
        """Dropped files come like a pasted text: pictures become marks, of others the path stays"""
        if not text.strip() and self.sees:  # so some terminals say that the clipboard has a picture
            return self.from_clipboard()
        if files := images.dropped(text):
            self.attach(files)
        else:
            self.insert(visible(text))

    def from_clipboard(self):
        try:
            files, picture = images.clipboard()
        except images.Bad as e:
            self.notice = (f"{e}"[:200], time.time() + 5)
            return
        if files:
            self.attach(files)
        elif picture and self.sees:
            self.tidy()
            self.insert(self.hold(picture) + " ")
        else:
            self.notice = ("This model was started without pictures" if picture else "There is no picture in the clipboard", time.time() + 4)

    def tidy(self):
        """Forget the pictures whose mark was deleted, so that their numbers are free again"""
        texts = [self.text, self.sent, *self.queue]
        self.pictures = {n: held for n, held in self.pictures.items() if any(f"[Image #{n}]" in text for text in texts)}

    def hold(self, picture: SimpleNamespace) -> str:
        """Keep a picture until the message goes out -> its mark"""
        n = self.talk.number() if self.talk else 1 + max([0, *self.pictures])
        self.pictures[n] = picture
        return f"[Image #{n}]"

    def attach(self, files: list[Path]):
        self.tidy()
        found = []
        for path in files:
            try:
                if path.suffix.lower() in images.ENDINGS and self.sees:
                    found.append(self.hold(images.load(path)))
                    continue
            except (images.Bad, OSError) as e:
                self.notice = (f"{e}"[:200], time.time() + 5)
            found.append(visible(shlex.quote(str(path))))
            if self.talk and self.talk.mode == "chat" and not self.notice[0]:
                why = "This model was started without pictures" if path.suffix.lower() in images.ENDINGS else "Chat cannot open files. Tab switches to Code, which can"
                self.notice = (why, time.time() + 5)
        self.insert(" ".join(found) + " ")

    def marks(self) -> list[tuple[int, int]]:
        """Where the marks of pictures are in the input. They are like one character"""
        return [m.span() for m in images.MARK.finditer(self.text) if int(m[1]) in self.pictures]

    def insert(self, text: str):
        if self.mark:
            self.delete(0, 0)
        self.text = self.text[: self.at] + text + self.text[self.at :]
        self.at += len(text)
        self.dirty = True

    def delete(self, start: int, end: int):
        """Delete this part of the input, or what is selected."""
        start, end = self.mark or (max(0, start), end)
        for left, right in self.marks():
            if start < right and left < end:
                start, end = min(start, left), max(end, right)
        self.text, self.at, self.anchor = self.text[:start] + self.text[end:], start, None

    def move(self, at: int, select: bool = False):
        self.anchor = (self.at if self.anchor is None else self.anchor) if select else None
        at = max(0, min(len(self.text), at))
        for left, right in self.marks():
            if left < at < right:
                at = right if at > self.at else left
        self.at = at

    def beside(self, step: int) -> int:
        """The cursor position one line up or down."""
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
        if button in (0, 32) and not self.question and (self.sweep is not None or button == 0 and not released and self.inside(place[0])):
            return self.sweeps(place, button == 0 and not released, released)
        if button == 0 and not released:
            self.anchor = None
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

    def inside(self, row: int) -> bool:
        """Whether this row of the screen belongs to the input"""
        return bool(self.field) and self.field[0] <= row < self.field[0] + min(8, len(self.field[2]) - self.field[1])

    def sweeps(self, place: tuple[int, int], pressed: bool, released: bool):
        """The mouse in the input: a click puts the cursor there, two take the word, three everything, and a move selects"""
        first, line, lines = self.field
        start, end = lines[max(line, min(line + 7, len(lines) - 1, line + place[0] - first))]
        at = min(len(self.text), start + len(clip((self.text[start:end], ""), max(0, place[1] - 2))[0]))
        if pressed:
            count, when, where = self.clicks
            count = count % 3 + 1 if where == place and time.time() - when < 0.5 else 1
            self.clicks, self.sweep, self.last_key = (count, time.time(), place), at, time.time()
            self.move(at)
            if count == 2 and self.text[at : at + 1].strip():
                self.anchor = re.search(r"\S*$", self.text[:at]).start()
                self.at = at + re.match(r"\S*", self.text[at:]).end()
            elif count == 3:
                self.anchor, self.at = 0, len(self.text)
        elif not released and place != self.clicks[2]:
            forward = at >= self.sweep  # the character under the mouse belongs to it, at both ends
            self.anchor, self.at = (self.sweep, min(at + 1, end)) if forward else (min(self.sweep + 1, len(self.text)), at)
        if released:
            self.sweep = None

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

    def show(self, message: dict, there: bool = False):
        """Add a message to the conversation on screen. there: its thoughts and its text are there already"""
        extra, content = message.get("extra", {}), message["content"]
        if message["role"] == "user" and extra.get("kind") == "summary":
            self.blocks.append(Block("summary", visible(content), extra["shown"], not self.unfolded))
        elif message["role"] == "user" and extra.get("kind") == "job":
            self.blocks.append(self.outcome(extra, f"Background command {extra['job']}: "))
        elif message["role"] == "user":
            self.blocks.append(Block(extra.get("kind", "user"), visible(extra.get("shown", content))))
        elif message["role"] == "assistant":
            if message.get("reasoning_content") and not there:
                self.blocks.append(Block("thought", message["reasoning_content"], "Thought", not self.unfolded))
            if content.strip() and not there:
                self.blocks.append(Block("reply", content))
            for call, name, value, more in self.talk.commands(message) if message.get("tool_calls") else ():
                if name == "bash":
                    limit = f"may run {live.span(more.timeout)}" if more.timeout and more.timeout != self.limit else ""
                    self.blocks.append(Block("command", visible(value), ", ".join(filter(None, ["in the background" * more.background, limit])), call=call))
                elif name == "job":
                    wait = f"Wait up to {live.span(more.wait)} for" if more.wait else "Look at"
                    self.blocks.append(Block("look", f"{'Stop' if more.stop else wait} background command {value}", call=call))
                else:
                    self.blocks.append(Block("look", f"Look at {visible(value)}", call=call))
        elif message["role"] == "tool":
            place = [i for i, block in enumerate(self.blocks) if block.call == message["tool_call_id"]][-1:]
            self.blocks.insert(place[0] + 1 if place else len(self.blocks), self.outcome(extra))
        self.dirty = True

    def outcome(self, extra: dict, lead: str = "") -> Block:
        """What a command has written, under a line that says how it went"""
        output = printed(extra["output"])
        count = len(output.splitlines())
        result = "Done" if extra["code"] == 0 else f"Failed with exit code {extra['code']}"
        title = f"{extra['why'].strip('()').capitalize() or result}, {count} line{'s' * (count != 1)}"
        for image in extra.get("images", ()):
            title = f"Image #{image['n']}, {image['width']:,} x {image['height']:,} pixels"
        return Block("output", output, lead + title, count > 12 and not self.unfolded)

    def give_back(self, text: str, why: str):
        """A message that cannot be sent goes back to the input"""
        for i in range(len(self.blocks) - 1, -1, -1):
            if self.blocks[i].kind == "user":
                del self.blocks[i]
                break
        self.note(why, "error")
        if not self.text:
            self.text, self.at, self.anchor = text, len(text), None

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
        self.field = ()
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
            style = [" "] * (end - start)
            for (left, right), letter in [*((mark, "c") for mark in self.marks()), *([(self.mark, "r")] if self.mark else [])]:
                left, right = (min(max(x, start), end) - start for x in (left, right))
                style[left:right] = letter * (right - left)
            drawn.append((lead + self.text[start:end], "  " + "".join(style)))
        self.field = (0, first, lines)
        return drawn, -1, None if self.mark else (row - first, column)

    def working(self, width: int) -> list[tuple[str, str]]:
        """What the model is doing, with the words of the section of pes serve, the questions that wait, and what runs in the background"""
        if self.question:
            return []
        now, on = time.time(), self.talk.running() if self.talk else []
        jobs = [f"  Background {n}, {live.span(now - job.since)}: {visible(' '.join(job.text.split()))}" for n, job in on[:3]]
        jobs += [f"  and {len(on) - 3} more"] if len(on) > 3 else []
        jobs = [(text, "d" * len(text)) for text in jobs]
        if not self.busy:
            return jobs
        state, reading, last = self.stats.get("state"), self.stats.get("reading") or {}, self.blocks[-1] if self.blocks else None
        writes = last and last.since
        text = f"{'Writing' if last.kind == 'reply' else 'Thinking'}..." if writes else "Asking..."
        later = [wrap(visible(" ".join(q.split())), "d", width, "  Next: ")[0] for q in self.queue[:3]]
        if self.stopping.is_set():
            text = "Stopping..."
        elif self.doing == "compact":
            return [self.compacting(width), *later, *jobs]
        elif self.doing == "call":
            text = "Writing a command..."
        elif self.doing == "run":
            text = f"Running, {live.span(now - self.since)} of {live.span(self.until)}"
            later = (wrap(printed(self.output[-1500:]), "d", width, "  ")[-4:] if self.output.strip() else []) + later
        elif self.doing[:4] == "wait":
            text = f"Waiting for background command {self.doing[5:]}, {live.span(now - self.since)} of {live.span(self.until)}"
        elif not writes and self.stats.get("waiting"):
            text = "Waiting for another request..."
        elif not writes and state == "reading":
            text = "Reading..."
            if reading.get("of"):
                left = f", {live.span(reading['seconds_left'])} left" if reading.get("seconds_left") is not None else ""
                text = f"Reading   {reading['done']:,} / {reading['of']:,} tokens ({reading['done'] / reading['of']:.0%}{left})"
        text = f"{'|/-' + chr(92)}"[int(time.time() * 8) % 4] + f" {text}"
        return [(text, "d" * len(text)), *later, *jobs]

    def compacting(self, width: int) -> tuple[str, str]:
        """How far a summary is. How long it gets is not known before, so while it is written the bar is an estimate"""
        reading, speed = self.stats.get("reading") or {}, (self.stats.get("writing") or {}).get("tokens_per_second")
        if self.count:
            share, what = min(0.95, self.count / self.about), "writing the summary" if self.wrote else "thinking"
            text = f"{what}, {self.count:,}" + (f" of about {self.about:,}" if self.count < self.about else "") + " tokens"
            texts = [text + (f", {speed:,.0f} tokens/s" if speed else ""), text, f"{self.count:,}"]
        elif self.stats.get("waiting"):
            share, texts = 0, ["waiting for another request"]
        elif reading.get("of") and self.stats.get("state") == "reading":
            share = reading["done"] / reading["of"]
            left = f", {live.span(reading['seconds_left'])} left" if reading.get("seconds_left") is not None else ""
            texts = [f"reading {reading['done']:,} / {reading['of']:,} tokens ({share:.0%}{left})", f"reading, {share:.0%}{left}", f"{share:.0%}"]
        else:
            share, texts = 0, ["reading"]
        size = max(4, min(20, width - 18 - len(texts[0]))) if width >= 60 else max(4, min(10, width - 16 - len(texts[-1])))
        full = min(size, int(size * share + 0.5))
        text = next((x for x in texts if len(x) <= width - size - 15), "")
        head = "Compacting  ["
        return head + "|" * full + " " * (size - full) + "] " + text, " " * len(head) + "c" * full + " " * (size - full + 2 + len(text))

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
        full = f"{self.seen or self.talk.used:,} / {setup.short(self.window)}" if self.talk else "-"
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
        keys += [f"tab {'Chat' if self.talk.mode == 'code' else 'Code'}"] if self.talk and not self.busy else []
        keys += ["^v Paste image"] if self.talk and self.sees and not self.text and not self.busy else []
        if self.mark:
            keys = [f"type to replace   ⌫ Delete{' all' * (self.mark == (0, len(self.text)))}   ^c Copy   esc Cancel"]
        elif self.text:
            keys += ["^a Select all"]
        return "   ".join([*keys, "^q Quit"])

    def draw(self):
        width, height = self.size
        rule = ("─" * width, " " * width)
        bottom, first_option, cursor = self.bottom(width)
        mode, code = self.talk.mode if self.talk else self.mode, self.talk and self.talk.mode == "code"
        head = f"pes {mode}   {self.model}" + (f"   {tilde(self.talk.cwd)}" if code else "")
        auto = "   Runs commands without asking" if code and self.auto else ""
        after = [*self.working(width), rule, *bottom, rule, self.status(width)]
        after.append((self.keys(), "d" * len(self.keys())))

        view = max(1, height - 2 - len(after))
        lines, owners = [], []
        for block in list(self.blocks):
            part = block.lines(width)
            lines += part
            owners += [block if block.kind in FOLDS and i < 1 else None for i in range(len(part))]
        last = max(0, len(lines) - view)
        if self.top is not None and self.top >= last:
            self.top = None
        top = last if self.top is None else self.top
        self.shown = (top, view)
        shown = lines[top : top + view]
        rows = [(head + auto, "d" * len(head) + "y" * len(auto)), ("", ""), *shown, *[("", "")] * (view - len(shown)), *after]
        self.targets = {2 + i: owner for i, owner in enumerate(owners[top : top + view]) if owner}
        base = 2 + view + len(after) - len(bottom) - 3  # the first row between the rules
        if self.field:
            self.field = (base, *self.field[1:])
        if first_option >= 0:
            titles = -cursor[0]
            self.targets.update({base + titles + i: first_option + i for i in range(len(bottom) - titles)})
            cursor = None
        rows = [clip(row, width) for row in rows[:height]]
        for row, start, end in self.selected(rows):
            text, style = rows[row]
            rows[row] = (text, style[:start] + "r" * (end - start) + style[end:])

        out = [self.where(), "\x1b[?2026h\x1b[?25l"]  # show it all at once
        every = time.time() - self.painted > 2  # also rows that did not change, see watch_place
        self.painted = time.time() if every else self.painted
        for i, (text, style) in enumerate(rows):
            if every or i >= len(self.rows) or self.rows[i] != (text, style):
                out.append(f"\x1b[{i + 1};1H")
                for run in re.finditer(r"(.)\1*", style):
                    out.append(f"\x1b[{STYLES[run[1]]}m{text[run.start() : run.end()]}")
                out.append("\x1b[0m" + "\x1b[K" * (sum(map(cells, text)) < width))
        self.rows = rows
        out.append("\x1b[0m")
        seen = bool(cursor and base + cursor[0] < height)
        self.place = (base + cursor[0] + 1, cursor[1] + 1) if seen else (height, 1)
        out.append(f"\x1b[{self.place[0]};{self.place[1]}H" + "\x1b[?25h" * seen)
        out.append("\x1b[?2026l")
        self.put("".join(out))

    def where(self) -> str:
        """Cmd+K empties the window, and no program is told. But it moves the cursor, so ask where that is, before every
        drawing, too. If a terminal leaves it in its place, the rows come back because all are drawn again every 2 seconds."""
        if len(self.asked) >= 20:
            return ""  # this terminal does not answer
        self.asked.append(self.place)
        return "\x1b[6n"

    def on_place(self, row: int, column: int):
        if self.asked and self.asked.pop(0) != (row, column):
            self.rows, self.dirty = [], True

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
            asked, drawn = time.time(), 0.0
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
                    self.asked = [(0, 0)] * len(self.asked)  # they may have moved
                    self.put("\x1b[2J")
                if self.notice[0] and time.time() > self.notice[1]:
                    self.notice, self.dirty = ("", 0.0), True
                if self.dirty or time.time() - drawn > (0.1 if self.busy else 2):
                    self.dirty, drawn = False, time.time()
                    self.draw()
                if time.time() - asked > 0.4:
                    asked = time.time()
                    self.put(self.where())
        except OSError:
            pass  # the terminal was closed
        finally:
            self.stopping.set()
            if self.talk:
                self.talk.close()
            try:
                late = b""  # the answers of the terminal must not end up in the shell
                while late.count(b"R") < len(self.asked) and select.select([0], [], [], 0.3)[0]:
                    late += os.read(0, 65536) or b"R" * 99
                self.put(LEAVE)
                termios.tcsetattr(0, termios.TCSAFLUSH, before)
            except (OSError, termios.error):
                pass


def here() -> Path:
    try:
        return Path.cwd()
    except OSError:  # it was deleted
        return Path.home()


def timeout(args: list[str]) -> list[str]:
    """Takes --timeout out of the arguments: only the commands in Code need it, not the server"""
    global TIMEOUT
    result = []
    args = iter(args)
    for x in args:
        if x.split("=")[0] == "--timeout":
            try:
                TIMEOUT = options.duration(x[10:] if "=" in x else next(args, ""))
            except argparse.ArgumentTypeError as e:
                raise Refuse(f"--timeout: {e}") from None
        else:
            result.append(x)
    return result


def main(args: list[str], folder: str | None, mode: str) -> bool:
    """`pes chat` and `pes code` before a model is loaded -> whether one has to be. folder: that of the model, if one was named"""
    import web

    if not (section.able() and section.front()):
        raise Refuse(f"pes {mode} needs a terminal.")
    if any(x.split("=")[0] == "--host" for x in args):
        raise Refuse(f"pes {mode} only runs on this Mac. For --host use pes serve.")
    found = running.running()
    if not found:
        web.then = functools.partial(opens, mode)
        return True
    port = next((args[i + 1] for i, x in enumerate(args[:-1]) if x == "--port"), next((x[7:] for x in args if x[:7] == "--port="), None))
    fit = [r for r in found if folder and r["model"] == os.path.realpath(folder)]
    if folder and not fit:
        raise Refuse(f"{found[0]['name']} is running at port {found[0]['ports'][0]}. End it first with: pes stop")
    r = fit[0] if len(fit) == 1 and not port else running.choose(options.port(port) if port else None, "chat with" if mode == "chat" else "work with")
    unused = [x for x in args if x[:2] == "--" and x.split("=")[0] != "--port"]
    notes = (f"It was running already, so this had no effect: {' '.join(unused)}",) if unused else ()
    UI(Server(r["ports"][0]), r["name"], notes, mode).run()
    if running.alive(r):
        print(f"{r['name']} goes on at port {r['ports'][0]}. " + color.side("End it with: pes stop"))
    return False


def opens(mode: str, port: int, name: str, log: list[str], note: str):
    """The chat, once the server in this program is ready"""
    UI(Server(port, log), name, (plain(note),) if note else (), mode).run()
