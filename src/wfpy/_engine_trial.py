"""``wfpy engines check --real``: an engine's model loaded and used through a
model host, as a run uses it (docs/engines.md).

The host, the model's own process and the requests are a run's. Nothing is
downloaded, and what is made goes to a folder that is removed at the end."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shlex
import shutil
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping

from wfpy import _engines
from wfpy._engine_check import FAILED, NOT_CHECKED, Check, failed, passed, sentence, unchecked
from wfpy._engine_outputs import (
    MEASURED,
    content,
    facts_of,
    file_fault,
    size_said,
    strange_facts,
)
from wfpy._engine_process import Programs, names, off_the_card, on_the_card
from wfpy._engine_samples import write_sample
from wfpy._engines import _INPUT_SAID as INPUTS
from wfpy._engines import DATA_FILE, Ask, Engine
from wfpy._engines import _listed as listed

if TYPE_CHECKING:
    from wfpy._model_host_client import HostSpec
    from wfpy.connectors import ModelTable

#: The least work a stop is tried on: a quick engine is asked for as many
#: files as take that long, so that the stop comes before it ends. An engine of
#: plain Python makes a file in a few milliseconds.
STOP_WORK_S = 3.0
STOP_FILES = 1000
#: A stop reaches the engine well within this: a step called later was called
#: by an engine that let the stop pass.
STOP_SEEN_S = 1.0
#: How long one thing may take before a line says that it goes on.
SLOW_S = 15.0
#: The most an engine's process may grow at each load and release, in MB,
#: before it is asked once more. Python and its libraries keep some.
GROWS_MB = 64
TEXTS = {
    "image": "a red kite over the sea",
    "video": "a red kite over the sea",
    "audio": "a small bell rings twice",
}
ONE = {"image": "picture", "video": "video", "audio": "sound"}
#: The options whose effect a file, or `job.step`, shows whatever the model
#: is, with what is the same of two files where generate does not read one.
SHOWN = {
    "steps": "with the same number of steps",
    "seconds": "of the same length",
    "size": "of the same size",
    "frames": "with the same number of frames",
}
#: How an engine says that a model does not make a picture, a video or a sound.
NOT_ITS_KIND = ("bad-options", "unsupported-pipeline")
#: Options that no small generation can try: they name a file on a hub, or a
#: sampler, or a LoRA.
UNTRIED = ("revision", "variant", "sampler", "loras")


class _Over(Exception):
    """Nothing more can be checked, after a last line."""

    def __init__(self, last: Check) -> None:
        super().__init__(last.said)
        self.last = last


@dataclasses.dataclass
class _Made:
    """How one generation went: its files, or the host's refusal."""

    paths: list[str]
    reply: dict[str, Any]
    #: Each `job.step`: what it said, and when, in seconds from the request.
    steps: list[tuple[int, int]]
    times: list[float]
    seconds: float
    code: str = ""
    said: str = ""

    @property
    def longest(self) -> float:
        """The longest time without a `job.step`."""
        at = [0.0, *self.times, self.seconds]
        return max(after - before for before, after in zip(at, at[1:]))


# ── What to ask, within what engine.toml allows ───────────────────────────


def allowed(rule: Mapping[str, Any], value: Any) -> bool:
    return _engines.value_fault(rule, value) is None


def steps_near(rule: Mapping[str, Any], wanted: int) -> int:
    """The number of steps nearest to ``wanted`` that the engine takes: the
    first of its ``values`` that is as large, or within its bounds."""
    if "values" in rule:
        values = sorted(rule["values"])
        return int(next((value for value in values if value >= wanted), values[-1]))
    least, most = math.ceil(rule.get("min", 1)), math.floor(rule.get("max", wanted))
    return int(min(max(wanted, least), most))


def few_steps(rule: Mapping[str, Any]) -> int:
    """Two steps or more where the engine takes them, and eight at most."""
    if "values" in rule:
        return int(min(rule["values"]))
    return steps_near(rule, max(2, min(int(rule.get("default", 8)), 8)))


def two_values(rule: Mapping[str, Any], first: Any = None) -> list[Any]:
    """Two values the engine takes, or fewer where wfpy cannot tell them:
    ``first``, else the default, and one beside it, less work if there is."""
    kind, first = rule.get("type"), rule.get("default") if first is None else first
    tries: list[Any] = [] if first is None else [first]
    if "values" in rule:
        tries += rule["values"]
    elif kind == "bool":
        tries += [False, True]
    elif kind == "size":
        tries += ["256x256", "512x512"]
    elif kind in ("int", "number"):
        if first is None:
            bounds = (1, rule.get("min"), rule.get("max"), rule.get("min", 0) + 1)
            first = next(value for value in bounds if allowed(rule, value))
        tries += [first, first / 2, first * 2, rule.get("min"), rule.get("max")]
        if kind == "int":
            tries = [value and round(value) for value in tries]
    found: list[Any] = []
    for value in tries:
        if value is not None and value not in found and allowed(rule, value):
            found.append(value)
    return found[:2]


class Trial:
    """The checks that load the model: through a model host, as a run does.
    ``tell`` is given a line for the person where something takes long."""

    def __init__(
        self,
        engine: Engine,
        table: ModelTable,
        spec: HostSpec,
        given: dict[str, str],
        tell: Callable[[str], None] = lambda line: None,
        workspace: str = ".",
    ) -> None:
        self.programs = Programs()
        self.workspace = workspace
        #: The host as the person has it, without what this check adds.
        self.theirs = spec
        # Nothing is downloaded by a check.
        env = {"HF_HUB_OFFLINE": "1", **dict(spec.env), **self.programs.env}
        self.engine, self.table, self.given, self.tell = engine, table, given, tell
        self.spec = dataclasses.replace(spec, env=tuple(sorted(env.items())))
        self.host: Any = None
        self.folder = ""
        self.kind = ""
        self.pid: int | None = None
        self.count = 0
        #: The most a generation of this kind took, as wfpy measured it.
        self.peak = 0
        #: Whether one seed makes one file: then a file that is the same was
        #: made the same way.
        self.same = False
        #: A generation failed: its model may have been released.
        self.unsure = False
        #: What the engine wrote beside its files.
        self.beside: list[str] = []
        self.log = _Log()

    def checks(self) -> Iterator[Check]:
        from wfpy._model_host_client import REGISTRY, ModelHostDied, ModelHostStartError

        left: list[str] = []
        REGISTRY.run_started()
        self.folder = tempfile.mkdtemp(prefix="wfpy-engine-")
        # A temporary folder of the engine's own, where what it leaves is seen.
        os.mkdir(self.temporary)
        env = {"TMPDIR": self.temporary, **dict(self.spec.env)}
        self.spec = dataclasses.replace(self.spec, env=tuple(sorted(env.items())))
        try:
            for one in self._all():
                # A file of the check's own is said by its name alone.
                said = one.said.replace(self.folder + os.sep, "")
                yield dataclasses.replace(one, said=said, printed=self.log.taken())
        except _Over as over:
            yield dataclasses.replace(over.last, printed=self.log.taken())
        except (ModelHostDied, ModelHostStartError) as exc:
            yield failed("host", f"The model host ended: {exc}")
        finally:
            shutil.rmtree(self.folder, ignore_errors=True)
            self._running()  # those of the last load, while they have a parent
            REGISTRY.run_finished()
            left = self.programs.left()
        if left:
            yield failed(
                "programs",
                f"It left {_a_program(left)} running after its model was gone: {listed(left)}. "
                "A run would leave it too: wfpy cannot end a program that has a session of its "
                "own. Start it without start_new_session, and end it before generate returns. "
                "This check has ended it now.",
            )

    @property
    def temporary(self) -> str:
        return os.path.join(self.folder, "tmp")

    def _all(self) -> Iterator[Check]:
        yield from self._missing_files()
        if "fetch" in self.engine.data["answers"]:
            said = "The engine's download: not tried, because this check downloads nothing."
            yield unchecked("fetch", "\n".join([said, *self._how_to_fetch(again=False)]))
        here = self._files_here()
        if here is not None:
            yield here
            return
        found = self._look()
        if found is not None:
            yield found
            if found.outcome == FAILED:
                return
        refused: list[Check] = []
        for kind in self.engine.data["makes"]:
            self.kind = kind
            for one in self._one_kind():
                if one.name == "load" and one.outcome == NOT_CHECKED:
                    refused.append(one)
                yield dataclasses.replace(one, kind=kind)
        if len(refused) == len(self.engine.data["makes"]):
            yield failed("load", "The model does not load, whatever it is asked to make.")

    # Its files ----------------------------------------------------------

    def _missing_files(self) -> Iterator[Check]:
        """The model asked for where none of its files is: refused in words,
        with nothing loaded."""
        data = self.engine.data
        model = str(self.table.model or self.table.name)
        what = "Missing model files"
        if os.path.isabs(model):
            yield unchecked("missing", f"{what}: not tried, because this model is your own folder.")
            return
        empty = os.path.join(self.folder, "empty")
        moved = ["WFPY_MODEL_CACHE"] if model in data["models"] else data["cache_env"]
        if model not in data["models"] and "look" not in data["answers"]:
            yield unchecked("missing", f"{what}: not tried, because {DATA_FILE} lists no files.")
            return
        if not moved:
            yield unchecked(
                "missing",
                f"{what}: not tried, because {DATA_FILE} does not say where your library keeps "
                'them. Name the variables that move that place: cache_env = ["HF_HOME"].',
            )
            return
        os.mkdir(empty)
        env = {**dict(self.spec.env), **{name: empty for name in moved}}
        spec = dataclasses.replace(self.spec, env=tuple(sorted(env.items())))
        self.kind = next(iter(data["makes"]))
        reply = self._asked(self._load_request(), spec.load_timeout_s, "load", spec=spec)
        if reply.get("code") == "not-cached":
            first = str(reply["said"]).splitlines()[0]
            yield passed("missing", f'{what}: the engine says so, and loads nothing. "{first}"')
        elif "code" in reply:
            said = f"{what}: the engine says something else. {reply['said']}"
            if reply["in"] == "start":
                said += (
                    "\nwfpy calls start before it looks for the model, which may not be here yet: "
                    "read the model's files in load."
                )
            yield failed("missing", said)
        else:  # Of its own look: wfpy finds a listed file missing itself.
            yield failed(
                "missing",
                f"{what}: with {listed(moved)} at an empty folder, look did not say that the model "
                "is missing, and it was loaded. Name in cache_env every variable that says "
                "where your library keeps its files, and have look read there.",
            )

    def _files_here(self) -> Check | None:
        """What is wrong with the files the engine lists of the model, None
        where they are here. Those that somebody put there by hand are read
        for their hash first, as each command does: no load has them before.
        Nothing is downloaded, whatever the person's settings allow."""
        from wfpy._generation_runtime import on_disk
        from wfpy._model_host_client import Generations
        from wfpy._models_needed import NOT_HERE, placed_checked

        name = self.table.name
        found = on_disk(self.table, self.theirs)
        if found is not None and found.get("placed"):
            read = placed_checked(
                self.table, self.spec, Generations(), prefix=name, say_line=self.tell
            )
            if read["state"] not in ("ready", NOT_HERE):
                said = f"The files of the model '{name}' could not be checked."
                return failed("load", f"{said} {sentence(str(read['reason']))}")
            # Asked anew by the person's own settings: that this check uses no
            # network is no reason for them to change one.
            found = on_disk(self.table, self.theirs)
        if found is None or found["state"] != NOT_HERE:
            return None
        lines = [
            f"The model '{name}' is not on this computer: {found['reason']}.",
            *(found.get("fix") or self._how_to_fetch()),
        ]
        return failed("load", "\n".join(lines))

    def _look(self) -> Check | None:
        """Its own look, asked as a check before a run asks it, whose note then
        spares the next run the question; None for an engine that has none, or
        that lists the files of this model."""
        from wfpy import _engine_look, _ready_notes
        from wfpy._generation_runtime import Resolved

        if not _engine_look.looks(self.table):
            return None
        self.kind = next(iter(self.engine.data["makes"]))
        load = self._load_request()
        asked = _engine_look.of_model(Resolved(model=self.table, host=self.spec), load).request
        look = _engine_look.of_model(Resolved(model=self.table, host=self.theirs), load)
        limit = min(_engine_look.LOOK_S, self.spec.load_timeout_s)
        began = time.monotonic()
        reply = self._asked({**asked, "asks": load["asks"]}, limit, "look")
        took, name = time.monotonic() - began, self.table.name
        if "code" in reply and reply["code"] != "not-cached":
            return failed("look", f"Its look: {reply['said']}")
        if reply.get("refusals"):
            look.not_here()  # what a note says of it is of before
            no = reply["refusals"][0]
            said = " ".join(no[key] for key in ("reason", "fix") if key in no)
            return failed("look", f"Its look refuses what this check asks: {said}")
        if reply.get("unknown"):
            why = str(reply["unknown"]).removesuffix(".")
            said = f"Its look cannot tell whether the model '{name}' is here"
            return unchecked("look", f"{said}: {why}.")
        if not reply.get("cached"):
            look.not_here()
            why = str(reply.get("said") or reply.get("reason")).removesuffix(".")
            lines = [f"The model '{name}' is not on this computer: {why}."]
            if look.fetches:
                lines += look.fix or self._how_to_fetch()
            return failed("look", "\n".join(lines))
        said = f"Its look says that the model '{name}' is here, in {took:.1f} s"
        files, most = reply.get("restsOn") or [], _ready_notes.MOST_FILES
        if reply["files"] > most:
            return passed(
                "look",
                f"{said}. It names {reply['files']:,} files, and wfpy keeps {most:,} at most, so "
                "wfpy asks it before every run.",
            )
        no_file = next((file for file in files if not os.path.isfile(file)), None)
        if no_file is not None:
            return failed(
                "look",
                f"{said}. Its files name {no_file}, which is no file. Name every file that the "
                "answer rests on, and no folder: wfpy looks at them before the next run.",
            )
        if files:
            return passed(
                "look",
                f"{said}, by the files it names ({len(files)}). wfpy does not ask it again before "
                "a run, until one of them changes.",
            )
        return passed(
            "look",
            f"{said}. It names no files, so wfpy asks it before every run. To spare that, return "
            'every file that the answer rests on too, by its whole path: {"files": [...]}.',
        )

    def _how_to_fetch(self, again: bool = True) -> list[str]:
        """The command that downloads the model, a line each. It takes the
        name of a model's table: one that the project lacks is written first.
        ``again``: this check wants the files."""
        from wfpy._engines import _shown
        from wfpy._generation_runtime import _BARE_KEY
        from wfpy.connectors import file_to_write

        name, engine = self.table.name, self.engine
        at = [] if self.workspace == "." else ["--workspace", self.workspace]
        pull = shlex.join(["wfpy", "models", "pull", name, *at])
        if self.table.origin:
            return [f"Download it, then check again: {pull}" if again else f"To try it: {pull}"]
        key = name if _BARE_KEY.fullmatch(name) else json.dumps(name)
        its = [] if engine.where else [f"  [engines.{engine.name}]",
                                       f"  path = {json.dumps(str(engine.folder))}"]  # fmt: skip
        return [
            f"To {'download' if again else 'try'} it, write this in "
            f"{_shown(file_to_write(self.workspace))}:",
            *its,
            f"  [models.{key}]",
            f"  engine = {json.dumps(engine.name)}",
            f"Then run this{', and check again' if again else ''}: {pull}",
        ]

    # Its requests -------------------------------------------------------

    def _load_request(self, op: str = "load") -> dict[str, Any]:
        from wfpy._generation_runtime import Resolved, load_request

        roles = {role: "" for role in self._roles()}
        ask = Ask("check", self.kind, roles, {}, self._options())
        resolved = Resolved(model=self.table, host=self.spec)
        request = load_request(resolved, self.kind, None, None, False, [ask])
        return {**request, "op": op}

    def _asked(
        self,
        request: dict[str, Any],
        limit: float,
        what: str,
        on_event: Any = None,
        spec: HostSpec | None = None,
        stop: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """The host's reply, or ``code`` and ``said`` of its refusal. A host
        that does not answer in time is ended, and nothing more checked.
        ``stop``: called after its cancel, which its first step brings."""
        from wfpy._model_host_client import REGISTRY, ModelHostError

        host, _ = REGISTRY.host_for(spec or self.spec)
        if spec is None:
            self.host = host
        rid = host.submit(request, on_event)
        try:
            if stop is not None:
                host.wait_until(rid, lambda p: p.done or "step" in p.events, limit)
                host.cancel(rid)
                stop()
                limit = self.spec.cancel_grace_s
            if not self._waited(host, rid, limit, what):
                host.kill()
                end = f"The {what} was not over after {limit:g} s, and wfpy ended it."
                raise _Over(failed(what, end))
            found: dict[str, Any] = host.result(rid)
            return found
        except ModelHostError as exc:
            return {"code": exc.code, "said": _said(exc), "in": (exc.where or {}).get("function")}
        finally:
            host.forget(rid)
            self.log.behind = host

    def _waited(self, host: Any, rid: int, limit: float, what: str) -> bool:
        """Whether the host answered within ``limit``. The person is told that
        it goes on, each time twice as late."""
        began, tell_at = time.monotonic(), SLOW_S
        while True:
            taken = time.monotonic() - began
            wait = max(0.0, min(limit, tell_at) - taken)
            if host.wait_until(rid, lambda p: p.done, wait).done:
                return True
            taken = time.monotonic() - began
            if taken >= limit:
                return False
            if taken >= tell_at:
                self.tell(f"The {what} goes on: {taken:.0f} s now, and {limit:g} s at most.")
                tell_at *= 2

    def _options(self) -> dict[str, Any]:
        """The options a generation is asked with: the engine's own, and few
        steps where it takes them."""
        rule = self._rule("steps")
        return {} if rule is None else {"steps": few_steps(rule)}

    def _rule(self, name: str) -> dict[str, Any] | None:
        rule: dict[str, Any] | None = self.engine.data["options"].get(name)
        return rule if rule is not None and self.kind in rule["kinds"] else None

    def _roles(self, more: str = "") -> list[str]:
        """What a generation gives: a text where the engine takes one, and
        what it needs, with ``more``."""
        makes = self.engine.data["makes"][self.kind]
        roles = [r for r in makes["inputs"] if r == "text" or r in makes["needs"] or r == more]
        if more == "mask" and "reference" in makes["inputs"] and "reference" not in roles:
            roles.append("reference")
        return roles or makes["inputs"][:1]

    def _file(self, role: str) -> str:
        """The file for an input: the one given, or one the check makes."""
        if role not in self.given:
            self.given[role] = write_sample(role, self.folder)
        return os.path.abspath(self.given[role])

    def _ours(self, roles: list[str]) -> list[str]:
        """The inputs of those that a person can give in place of the check's."""
        return [r for r in roles if r in ("video", "sound") and self.folder in self._file(r)]

    def _make(
        self,
        *,
        ext: str = "",
        seeds: tuple[int, ...] = (1,),
        text: str | None = None,
        negative: str | None = None,
        roles: list[str] | None = None,
        files: dict[str, str] | None = None,
        options: dict[str, Any] | None = None,
        stop: bool = False,
    ) -> _Made:
        """One generation of the loaded model; with ``stop``, stopped at its
        first step, its ``seconds`` and ``times`` then from the stop."""
        if self.unsure:
            self._load()
        self.count += 1
        folder = os.path.join(self.folder, str(self.count))
        os.mkdir(folder)
        ext = ext or self._best()
        outputs = [
            {"port": f"Out{n}", "ext": ext, "seed": seed, "path": f"{folder}/Out{n}{ext}"}
            for n, seed in enumerate(seeds, 1)
        ]
        roles = self._roles() if roles is None else roles
        inputs = {role: self._file(role) for role in roles if role != "text"}
        words = TEXTS[self.kind] if "text" in roles else ""
        given = {**self._options(), **(options or {})}
        own = {n: v for n, v in given.items() if n in self.engine.data["extra"]}
        request = {
            "op": "generate",
            "key": self._load_request()["key"],
            "label": "check",
            "name": self.table.name,
            "model": str(self.table.model or self.table.name),
            "kind": self.kind,
            "prompt": words if text is None else text,
            "negativePrompt": negative,
            "options": {
                **{name: value for name, value in given.items() if name not in own},
                **({"extra": own} if own else {}),
            },
            "inputs": {**inputs, **(files or {})},
            "outputs": outputs,
            "parameters": {"instance": "check", "fireCount": 0, "attempt": 0},
        }  # fmt: skip
        steps: list[tuple[int, int]] = []
        times: list[float] = []

        def on_event(event: dict[str, Any]) -> None:
            if event.get("event") == "step":
                steps.append((int(event.get("step") or 0), int(event.get("steps") or 0)))
                times.append(time.monotonic())

        paths = [str(output["path"]) for output in outputs]
        began = [time.monotonic()]
        stopped = (lambda: began.append(time.monotonic())) if stop else None
        reply = self._asked(request, self._limit(), "generation", on_event, stop=stopped)
        took = time.monotonic() - began[-1]
        self.peak = max(self.peak, int(reply.get("peakMb") or 0))
        code, said = reply.get("code", ""), reply.get("said", "")
        self.unsure = bool(code)
        if not code:
            wrote = {os.path.basename(path) for path in paths}
            self.beside += sorted(set(os.listdir(folder)) - wrote)
        return _Made(paths, reply, steps, [at - began[-1] for at in times], took, code, said)

    def _limit(self) -> float:
        from wfpy._generation_runtime import KINDS

        return KINDS[self.kind].timeout_ms / 1000

    def _best(self) -> str:
        """The extension whose content is compared: one with no seed in it."""
        writes: list[str] = self.engine.data["makes"][self.kind]["extensions"]
        return next((ext for ext in (".wav", ".png", ".mp4") if ext in writes), writes[0])

    def _load(self) -> dict[str, Any]:
        """The model loaded, or found loaded (``loadMs`` 0)."""
        from wfpy._model_host import WORKER_START_S

        reply = self._asked(self._load_request(), self.spec.load_timeout_s + WORKER_START_S, "load")
        self.pid, self.unsure = reply.get("pid", self.pid), "code" in reply
        return reply

    def _running(self) -> dict[int, str]:
        """The engine's own programs, now."""
        from wfpy._model_host_client import REGISTRY

        return self.programs.running(self.pid, [host.pid or 0 for host in REGISTRY.hosts()])

    # The checks of one kind ----------------------------------------------

    def _one_kind(self) -> Iterator[Check]:
        thing, self.peak = ONE[self.kind], 0
        weights = list(self._weights())
        self.log.keep()
        loaded = self._load()
        if loaded.get("code") in NOT_ITS_KIND and len(self.engine.data["makes"]) > 1:
            # An engine of several kinds may have a model for each.
            self.log.kept.clear()
            yield unchecked(
                "load",
                f"This model makes no {thing}, its engine says. To check that, name another "
                f"model with --model. {sentence(loaded['said'])}",
            )
            return
        yield from weights
        if "code" in loaded:
            yield failed("load", f"The model does not load. {sentence(loaded['said'])}")
            return
        where = f" on {loaded['device']}" if loaded.get("device") else ""
        yield passed(
            "load",
            f"The model '{self.table.name}' loads{where} in {loaded['loadMs'] / 1000:.1f} s.",
        )
        held = on_the_card(self.pid)

        made: list[_Made] = []
        first: _Made | None = None
        for ext in self.engine.data["makes"][self.kind]["extensions"]:
            one = self._make(ext=ext)
            fault = one.said or file_fault(one.paths[0], ext, one.reply)
            if fault:
                yield self._none_made(ext, one, fault)
                if one.code:
                    yield unchecked(
                        "rest", f"The other checks were skipped, because no {thing} was made."
                    )
                    return
                continue
            made.append(one)
            yield passed(
                "make", f"It makes a {ext} file in {one.seconds:.1f} s{size_said(one.reply)}."
            )
            if ext == self._best():
                first = one
        if first is None:
            yield unchecked(
                "rest",
                f"The other checks were skipped, because no right {self._best()} file was made.",
            )
            return
        helpers, cache = self._running(), os.listdir(self.temporary)
        yield self._steps(first)
        yield from self._seeds(first, made)
        yield self._facts(made)
        yield from self._leaves(helpers, cache)
        yield from self._reads(first)
        yield from self._other_inputs()
        yield from self._stop(first)
        yield from self._refusals()
        yield self._memory(loaded, held)
        yield self._release(held)

    def _none_made(self, ext: str, made: _Made, fault: str) -> Check:
        """Why a first file was not made, and where the engine says no to a
        file of the check's own, how to give another."""
        ours = self._ours(self._roles())
        if made.code != "bad-input" or not ours:
            return failed("make", f"A {ext} file: {sentence(fault)}")
        files = " ".join(f"--input {role}=FILE" for role in ours)
        its = listed([INPUTS[role] for role in ours])
        return failed(
            "make",
            f"No {ONE[self.kind]} was made. This engine needs {its}, and it does not take the "
            f'one this check makes: "{fault}" Run the check again with one of yours: {files}',
        )

    def _weights(self) -> Iterator[Check]:
        """What the engine says its model takes, asked before any load."""
        from wfpy._model_host import WORKER_START_S

        request = {"op": "estimate", "models": [self._load_request()]}
        reply = self._asked(request, WORKER_START_S + 30, "estimate")
        row = (reply.get("models") or [{}])[0]
        if row.get("weightsMb") is not None:
            yield passed(
                "weights",
                f"Before it loads, it says the memory the model takes: {row['weightsMb']:,} MB.",
            )
        elif "gives no figure" in str(row.get("why") or ""):
            yield unchecked(
                "weights",
                "The memory the model takes, before it loads: the engine does not say. Add a "
                "weights_mb function, and wfpy makes room first.",
            )
        else:
            why = str(row.get("why") or reply.get("said") or "no answer")
            why = _with_its_code(why, row.get("engineCode"))
            yield failed("weights", f"weights_mb gives no number. {sentence(why)}")

    def _facts(self, made: list[_Made]) -> Check:
        """What `job.wrote` said, of each file of each generation so far."""
        compared: list[str] = []
        others: list[str] = []
        unread: list[str] = []
        read: dict[str, float] = {}
        for one in made:
            for path, said in zip(one.paths, one.reply["outputs"]):
                strange = strange_facts(self.kind, said)
                if strange:
                    return failed("facts", f"{strange} Leave it out of job.wrote.")
                facts = facts_of(path)
                if not facts:
                    ext = os.path.splitext(path)[1]
                    unread += [] if ext in unread else [ext]
                    continue
                read = facts
                for key, value in facts.items():
                    if not isinstance(said.get(key), (int, float)):
                        continue
                    if abs(said[key] - value) > 0.02 * value:
                        name = MEASURED[key]
                        return failed(
                            "facts",
                            f"job.wrote says {key}={said[key]:g} of the file {_named(path, one)}, "
                            f"and its {name} is {value:g}. The run would say the wrong {name}.",
                        )
                    compared.append(key)
                others += [k for k in ("fps", "seconds", "frames") if k in said and k not in facts]
        if compared:
            its = listed([name for key, name in MEASURED.items() if key in compared])
            verb = "is that" if len(set(compared)) == 1 else "are those"
            rest = f" Not compared: {listed(sorted(set(others)))}." if others else ""
            files = "file" if len(unread) == 1 else "files"
            rest += f" Not read: the {listed(unread)} {files}." if unread else ""
            return passed("facts", f"The {its} it reports {verb} of the file.{rest}")
        if not read:
            return unchecked(
                "facts",
                "What it reports of its file: not compared. This check reads a .wav, a .png and "
                "a .gif only.",
            )
        keys = ", ".join(f"{key}=" for key in read)
        return unchecked(
            "facts",
            f"It reports nothing of its file. Call job.wrote(output, {keys}), and a run says it.",
        )

    def _steps(self, made: _Made) -> Check:
        if not made.steps:
            return failed(
                "steps",
                "It never calls job.step, so nobody sees how far it is, and a stop cannot end "
                "it. Call it as each step ends. If your library makes the file in one call, "
                "call it once after each file.",
            )
        done, total = made.steps[-1]
        if total and done != total:
            return failed(
                "steps",
                f"Its last job.step said {done} of {total}. The last must reach the total, "
                "which counts the steps of all the outputs.",
            )
        back = _goes_back(made.steps)
        if back:
            return failed("steps", f"{back} Each job.step says how many steps have ended so far.")
        if len(made.steps) == 1:
            return passed(
                "steps",
                "It calls job.step once for each file. That is right for a model that works in "
                "one step or one call.",
            )
        return passed("steps", f"It says how far it is: {len(made.steps)} steps.")

    def _seeds(self, first: _Made, made: list[_Made]) -> Iterator[Check]:
        thing, mine = ONE[self.kind], content(first.paths[0])
        again = self._make()
        if again.said:
            yield failed("same-seed", f"The second time: {sentence(again.said)}")
            return
        made.append(again)
        self.same = content(again.paths[0]) == mine
        if self.same:
            yield passed("same-seed", f"One seed twice makes the same {thing}.")
        else:
            yield unchecked(
                "same-seed",
                f"One seed twice made two different {thing}s. That can be right: wfpy asks no "
                "engine for the same bytes. Say in your README what yours promises.",
            )
        both = self._make(seeds=(1, 2))
        if both.said:
            yield failed("two-outputs", f"Two outputs in one firing: {sentence(both.said)}")
            return
        made.append(both)
        if content(both.paths[0]) == content(both.paths[1]):
            yield failed(
                "two-seeds",
                f'Two seeds made the same {thing}. Use the seed of each output, output["seed"].',
            )
        else:
            yield passed(
                "two-seeds",
                f"Two outputs of one firing, with two seeds, are two different {thing}s.",
            )
        done, total = both.steps[-1] if both.steps else (0, 0)
        back = _goes_back(both.steps)
        if (total and done != total) or back:
            said = back or f"Its last job.step said {done} of {total}."
            yield failed(
                "steps",
                f"With two outputs: {said} The total counts the steps of all the outputs: "
                "job.step(number * steps + step + 1, len(outputs) * steps).",
            )

    def _leaves(self, helpers: dict[int, str], cache: list[str]) -> Iterator[Check]:
        """What is there after some files that was not asked for. ``helpers``
        ran after the first ones, and ``cache`` was there: what is kept for
        the next firing is the engine's to keep."""
        if self.beside:
            named = listed(sorted(set(self.beside))[:3])
            yield failed(
                "files",
                f"It leaves {named} beside its file, in the person's folder. Write to "
                'output["path"] alone, or remove the rest before generate ends.',
            )
        temporary = sorted(set(os.listdir(self.temporary)) - set(cache))
        if temporary:
            yield failed(
                "files",
                f"It leaves {listed(temporary[:3])} in the temporary folder, and more with each "
                "firing. Remove what you make there before generate ends.",
            )
        more = self._new_programs(helpers)
        if more:
            yield failed(
                "programs",
                f"It leaves {_a_program(more)} running after each file: {listed(more)}. End it "
                "before generate returns.",
            )
        if not (self.beside or temporary or more):
            yield passed("files", "It leaves no other file, and no program running.")

    def _new_programs(self, before: dict[int, str]) -> list[str]:
        """The programs that were not there ``before``, once they had a moment
        to end."""
        for _ in range(10):
            new = {pid: at for pid, at in self._running().items() if before.get(pid) != at}
            if not new:
                return []
            time.sleep(0.1)
        return names(new)

    def _reads(self, first: _Made) -> Iterator[Check]:
        """Whether each option of the data file changes what is made: two
        values of it, one seed."""
        thing, changes, unseen, untried = ONE[self.kind], [], [], []
        rules = {**self.engine.data["options"], **self.engine.data["extra"]}
        for name, rule in rules.items():
            if self.kind not in rule.get("kinds", [self.kind]) or name == "*" or "refused" in rule:
                continue
            values: list[Any] = []
            if name == "negative_prompt":
                values = ["", "a dark room"]
            elif name not in UNTRIED:
                values = two_values(rule, self._options().get(name))
            if len(values) < 2:
                untried.append(name)
                continue
            two = [self._with(name, value) for value in values]
            wrong = next((n for n, one in enumerate(two) if one.code), None)
            if wrong is not None:
                fault = f"With {name} = {values[wrong]!r}, which {DATA_FILE} allows: "
                fault += sentence(two[wrong].said)
                if two[wrong].code == "failed":
                    yield failed("options", fault)
                else:
                    yield unchecked("options", fault)
                continue
            differ = self._differ(name, *two)
            if differ:
                changes.append(name)
            elif differ is None or name not in SHOWN or self._from_a_file(name):
                unseen.append(name)
            else:
                yield failed(
                    "options",
                    f"{name} = {values[0]} and {name} = {values[1]} made two {thing}s "
                    f'{SHOWN[name]}. Read job.option("{name}") in generate, or take {name} out '
                    f"of {DATA_FILE}.",
                )
        if changes:
            verb = "changes" if len(changes) == 1 else "change"
            yield passed("options", f"Of its options, {listed(changes)} {verb} what it makes.")
        if unseen:
            it = "it" if len(unseen) == 1 else "them"
            yield unchecked(
                "options",
                f"No change was seen from {listed(unseen)}. That can be right. If generate does "
                f"not read {it}, take {it} out of {DATA_FILE}.",
            )

        if untried:
            of = "it" if len(untried) == 1 else "each"
            yield unchecked(
                "options",
                f"Not tried: {listed(untried)}. {DATA_FILE} does not name two values of {of} "
                "that this check could compare.",
            )

    def _with(self, name: str, value: Any) -> _Made:
        if name == "negative_prompt":
            return self._make(negative=value or None)
        return self._make(options={name: value})

    def _from_a_file(self, name: str) -> bool:
        """Whether an input may say how long the file is, and not the option."""
        return name in ("seconds", "frames") and bool({"video", "sound"} & set(self._roles()))

    def _differ(self, name: str, one: _Made, two: _Made) -> bool | None:
        """Whether two values of an option made two files; None where that
        cannot be known."""
        if self.same and content(one.paths[0]) != content(two.paths[0]):
            return True

        def shown(made: _Made) -> Any:
            if name == "steps":
                return made.steps[-1] if made.steps else None
            facts = facts_of(made.paths[0])
            return (facts.get("width"), facts.get("height")) if name == "size" else facts.get(name)

        if name in SHOWN and shown(one) is not None:
            return bool(shown(one) != shown(two))
        return False if self.same else None

    def _other_inputs(self) -> Iterator[Check]:
        """The inputs a first firing did not give, one at a time."""
        makes = self.engine.data["makes"][self.kind]
        for role in makes["inputs"]:
            if role in self._roles():
                continue
            what = f"A firing with {INPUTS[role]}"
            made = self._make(roles=self._roles(role))
            fault = made.said or file_fault(made.paths[0], self._best(), made.reply)
            if fault and made.code == "bad-input" and self._ours([role]):
                yield unchecked(
                    "input",
                    f'{what}: it does not take the one this check makes: "{fault}" Run the check '
                    f"again with one of yours: --input {role}=FILE",
                )
            elif fault:
                yield failed("input", f"{what}: {sentence(fault)}")
            else:
                size = size_said(made.reply)
                yield passed("input", f"{what} works, in {made.seconds:.1f} s{size}.")

    def _stop(self, first: _Made) -> Iterator[Check]:
        """A generation stopped at its first step, as a run's stop does it."""
        if not first.steps:
            yield unchecked("stop", "A stop: not tried, because it never calls job.step.")
            return
        before, cache = self._running(), set(os.listdir(self.temporary))
        rule, work, took = self._rule("steps"), 1.0, first.seconds
        while True:
            # A quick engine is given more to do: more steps, then more files.
            work *= max(1.0, STOP_WORK_S / max(took, 0.001))
            files, steps = work, {}
            if rule is not None:
                few = few_steps(rule)
                steps = {"steps": steps_near(rule, math.ceil(few * work))}
                files *= few / steps["steps"]
            # Of an engine that says one step a file, a stop ends the second.
            count = min(STOP_FILES, max(math.ceil(files), 2 if len(first.steps) == 1 else 1))
            made = self._make(seeds=tuple(range(1, count + 1)), options=steps, stop=True)
            took = made.seconds
            if made.code or took > STOP_SEEN_S or count == STOP_FILES:
                break
        waits = self.spec.cancel_grace_s / 2
        goes_on = any(at > min(STOP_SEEN_S, waits / 2) for at in made.times)
        lets_pass = (
            "At a stop job.step raises job.Cancelled: let it pass. Where code around it catches "
            "every error, write except job.Cancelled: raise before that."
        )
        if not made.code:
            if goes_on:
                yield failed(
                    "stop",
                    f"A stop does not end it. It was told to stop at its first step, and it went "
                    f"on for {made.seconds:.1f} s, to its end. {lets_pass}",
                )
            elif made.seconds > STOP_SEEN_S:
                yield unchecked(
                    "stop",
                    f"A stop: not seen by the engine. After its last job.step it worked "
                    f"{made.seconds:.1f} s more. Call job.step as the work goes on, or ask "
                    "job.cancelled() there.",
                )
            else:
                yield unchecked(
                    "stop", "A stop: not tried, because it had made everything before one came."
                )
            return
        if made.code != "cancelled":
            yield failed("stop", f"A stop became an error. {sentence(made.said)}\n{lets_pass}")
            return
        again = self._load()
        if again.get("code"):
            yield failed("stop", f"After a stop it does not load: {sentence(again['said'])}")
            return
        left: list[str] = []
        programs: list[str] = []
        if again.get("loadMs") and first.longest >= 0.8 * waits:
            yield passed(
                "stop",
                f"A stop waits for one call of your library to end. That is longer than wfpy "
                f"waits ({waits:g} s), so wfpy ended its process, and the next firing loads the "
                "model again. If the library can call you back at each step, call job.step there.",
            )
        elif again.get("loadMs"):
            cause = lets_pass if goes_on else "In long work without steps, ask job.cancelled()."
            yield failed(
                "stop",
                f"A stop did not end it in {waits:g} s, so wfpy ended its process, and the model "
                f"had to load again. {cause}",
            )
            return
        else:
            left = os.listdir(os.path.dirname(made.paths[0]))
            left += sorted(set(os.listdir(self.temporary)) - cache)
            programs = self._new_programs(before)
            if left:
                yield failed(
                    "stop",
                    f"A stop left {listed(left[:3])}. wfpy removes the files at output["
                    '"path"], and no others. Remove yours in a finally, so that a stop does '
                    "it too.",
                )
            if programs:
                yield failed(
                    "stop",
                    f"A stop left {_a_program(programs)} running: {listed(programs)}. End it in "
                    "a finally, so that a stop ends it too.",
                )
        after = self._make()
        if after.said:
            yield failed("stop", f"After a stop it fails: {sentence(after.said)}")
        elif not (again.get("loadMs") or left or programs):
            yield passed(
                "stop",
                f"A stop ends it in {made.seconds:.1f} s and leaves nothing, and the model goes "
                "on working.",
            )

    def _refusals(self) -> Iterator[Check]:
        """What a run can bring and no model can use: an empty text, and a
        file that is not what its name says."""
        makes = self.engine.data["makes"][self.kind]
        if "text" in makes["inputs"]:
            yield self._refusal("An empty text", self._make(text=""), INPUTS["text"])
        for role in makes["inputs"]:
            if role == "text":
                continue
            ext = {"video": ".mp4", "sound": ".wav"}.get(role, ".png")
            broken = os.path.join(self.folder, f"broken{ext}")
            Path(broken).write_bytes(b"this is no media file\n" * 40)
            roles = [r for r in makes["inputs"] if r == "text" or r in makes["needs"]]
            made = self._make(roles=[r for r in roles if r != role], files={role: broken})
            yield self._refusal(f"A broken file for {INPUTS[role]}", made, INPUTS[role])

    def _refusal(self, what: str, made: _Made, thing: str) -> Check:
        if not made.code:
            if thing == INPUTS["text"]:
                return passed("refusal", f"{what}: it makes a {ONE[self.kind]} all the same.")
            return unchecked(
                "refusal",
                f"{what}: it made a {ONE[self.kind]} all the same, so it may not read the file.",
            )
        again = self._load()
        if again.get("code") or again.get("loadMs"):
            return failed(
                "refusal",
                f"{what} ended its process, and the model had to load again. Say no in words, "
                f'and wfpy keeps the model: raise job.error("bad-input", "..."). '
                f"{sentence(made.said)}",
            )
        return passed("refusal", f'{what}: it says no, and keeps the model. "{made.said}"')

    def _memory(self, loaded: dict[str, Any], held: int | None) -> Check:
        """What wfpy counts of the model beside what the card says."""
        counted = int(loaded.get("weightsMb") or 0)
        most = f", and up to {self.peak:,} MB while it works" if self.peak else ""
        said = f"wfpy counts {counted:,} MB for the model{most}"
        if held is None:
            if not counted:
                return unchecked(
                    "memory",
                    "Memory: the engine reported none. That is right if it uses no graphics card.",
                )
            return unchecked(
                "memory",
                f"Memory: {said}. Not compared: nvidia-smi names no process of this model.",
            )
        own = held - int(loaded.get("contextMb") or 0)
        if counted < 0.75 * own and own - counted > 256:
            return failed(
                "memory",
                f"Memory: the card holds {own:,} MB for the model, and wfpy counts {counted:,} "
                "MB. wfpy would load another model where there is no room. With PyTorch, choose "
                "the device with job.torch_device(torch). Without it, call "
                "job.holds(weights_mb=...).",
            )
        return passed("memory", f"Memory: {said}. The card says {own:,} MB after the load.")

    def _released(self) -> dict[str, Any]:
        """The model released, and what the host says of it."""
        key = self._load_request()["key"]
        return self._asked({"op": "release", "key": key}, 60, "release")

    def _release(self, held: int | None) -> Check:
        """The model released, then loaded and used again: what it held is
        given back, on the card and off it."""
        said = self._released()
        after, kept, pid = on_the_card(self.pid), [off_the_card(self.pid)], self.pid
        again = self._load()
        if "code" in again:
            return failed(
                "release", f"After a release it does not load again. {sentence(again['said'])}"
            )
        if self.pid != pid:
            why = said.get("failed") or {}
            words = str(why.get("message") or "It took too long.")
            words = sentence(_with_its_code(words, why.get("engineCode")))
            place = _place(why.get("where"))
            return failed(
                "release",
                f"Its release failed, so wfpy ended its process, and the library has to be read "
                f"again. {words}" + (f"\n{place}" if place else ""),
            )
        made = self._make()
        if made.said:
            return failed("release", f"Released and loaded again, it fails: {sentence(made.said)}")
        self._released()
        kept.append(off_the_card(self.pid))
        if _grew(kept):
            # Some libraries keep a buffer once. What grows each time is held.
            self._load()
            self._released()
            kept.append(off_the_card(self.pid))
            if _grew(kept):
                return failed(
                    "release",
                    f"It keeps {_grown_mb(kept):,} MB more of the computer's "
                    "memory each time it is loaded and released. Something of yours still holds "
                    "the model: a global of your module, a cache, a hook.",
                )
        back = f"Released and loaded again in {again['loadMs'] / 1000:.1f} s, it works"
        if kept[-1] is None:
            back += ". What it keeps of the computer's memory is read on Linux only"
        if held is None:
            return passed("release", f"{back}.")
        gone = held - (after or 0)
        if gone < held / 2 and held > 512:
            return failed(
                "release",
                f"Released, it still holds {after or 0:,} of {held:,} MB of the card. Something "
                "of yours still holds the model: a global of your module, a cache, a hook.",
            )
        return passed("release", f"{back}. The release gave back {gone:,} MB of the card.")


# ── Saying it ─────────────────────────────────────────────────────────────


def _grown_mb(kept: list[int | None]) -> int:
    """How much more the last release kept than the one before it, in MB, of
    two readings in kB (`off_the_card`); 0 where either was not made."""
    before, after = kept[-2:]
    return 0 if before is None or after is None else round((after - before) / 1024)


def _grew(kept: list[int | None]) -> bool:
    """Whether the last release kept more than the one before it."""
    return _grown_mb(kept) > GROWS_MB


def _goes_back(steps: list[tuple[int, int]]) -> str:
    """What is wrong with steps that do not go on; nothing where they do."""
    for (before, _), (done, total) in zip(steps, steps[1:]):
        if done < before:
            of = f" of {total}" if total else ""
            return f"job.step said {before}{of}, and then {done}{of}."
    still = sum(one == two for one, two in zip(steps, steps[1:]))
    if still > len(steps) / 2:
        return f"job.step was called {len(steps)} times, mostly with one number."
    return ""


def _a_program(which: list[str]) -> str:
    return "a program" if len(which) == 1 else f"{len(which)} programs"


def _named(path: str, made: _Made) -> str:
    name = os.path.basename(path)
    return name if len(made.paths) == 1 else f"{name}, one of two"


def _said(exc: Any) -> str:
    """What the host said, a code of the engine's that wfpy does not have,
    and for a mistake of the engine's code the line it is on."""
    from wfpy._model_host import NOT_INSTALLED

    said = _with_its_code(str(exc), exc.engine_code)
    if NOT_INSTALLED in said:
        said += (
            '\nIn job.error, packages= takes packages, as "hum[sound]>=1.0" or at an address, and '
            "no option of pip's. Give the whole command in command= where it needs one."
        )
    place = _place(exc.where) if exc.code == "failed" else ""
    return f"{said}\n{place}" if place else said


def _with_its_code(said: str, code: Any) -> str:
    from wfpy._model_host_client import engine_code_said

    its = engine_code_said(code)
    if not its:
        return said
    return f"{said}{'' if said.endswith(('.', '!', '?')) else '.'} {its}"


def _place(where: Any) -> str:
    if not isinstance(where, dict):
        return ""
    function = f", in {where['function']}" if where.get("function") else ""
    return f"In {where.get('file')}, line {where.get('line')}{function}."


class _Log:
    """What an engine prints, read from the end of its host's log: each line
    once, without the tracebacks, whose place a check says."""

    def __init__(self) -> None:
        #: The host that was asked something since the last reading.
        self.behind: Any = None
        self._tail: list[str] = []
        self._said: set[str] = set()
        #: What was read for a check that is said after more was asked.
        self.kept: list[tuple[str, ...]] = []

    def keep(self) -> None:
        """The lines so far are the next check's, whatever is printed until it
        is said."""
        self.kept.append(self.taken())

    def taken(self) -> tuple[str, ...]:
        """The lines not said yet. Reading them waits for the log's own pipe,
        so it is done once a check, and in no time that a check says."""
        if self.kept:
            return self.kept.pop()
        if self.behind is None:
            return ()
        was, self._tail = self._tail, self.behind.log_tail()
        self.behind = None
        most = min(len(was), len(self._tail))
        known = next(n for n in range(most, -1, -1) if was[len(was) - n :] == self._tail[:n])
        lines = dict.fromkeys(printed_lines(self._tail[known:]))
        new = tuple(line for line in lines if line not in self._said)
        self._said.update(new)
        return new


def printed_lines(lines: list[str]) -> list[str]:
    """The lines of a log that a person printed: not a traceback, and of a bar
    that is written again and again its last state."""
    found, inside = [], False
    for line in lines:
        if line.startswith("Traceback (most recent call last):"):
            inside = True
        elif inside:
            # The lines of the calls are indented; the error's own ends it.
            inside = line.startswith(" ") or not line
        elif not line.startswith(("During handling of the above", "The above exception was")):
            text = line.rstrip("\r").rpartition("\r")[2].strip()
            found += [text] if text else []
    return found
