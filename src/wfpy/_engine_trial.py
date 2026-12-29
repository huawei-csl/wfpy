"""``wfpy engines check --real``: an engine's model loaded and used through a
model host, as a run uses it (docs/engines.md).

The host, the model's own process and the requests are a run's. Nothing is
downloaded, and what is made goes to a folder that is removed at the end."""

from __future__ import annotations

import dataclasses
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

from wfpy._engine_check import Check, failed, passed, sentence, unchecked
from wfpy._engine_outputs import (
    content,
    facts_of,
    file_fault,
    on_the_card,
    size_said,
    write_picture,
)
from wfpy._engines import _INPUT_SAID as INPUTS
from wfpy._engines import DATA_FILE, Ask, Engine
from wfpy._engines import _listed as listed

if TYPE_CHECKING:
    from wfpy._model_host_client import HostSpec
    from wfpy.connectors import ModelTable

#: The least work a stop is tried on: a quick engine is asked for as many
#: files as take that long, so that the stop comes before it ends.
STOP_WORK_S = 1.5
STOP_FILES = 200
TEXTS = {
    "image": "a red kite over the sea",
    "video": "a red kite over the sea",
    "audio": "a small bell rings twice",
}
ONE = {"image": "picture", "video": "video", "audio": "sound"}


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
    steps: list[tuple[int, int]]
    seconds: float
    code: str = ""
    said: str = ""


class Trial:
    """The checks that load the model: through a model host, as a run does."""

    def __init__(
        self, engine: Engine, table: ModelTable, spec: HostSpec, given: dict[str, str]
    ) -> None:
        # Nothing is downloaded by a check.
        env = {"HF_HUB_OFFLINE": "1", **dict(spec.env)}
        self.engine, self.table, self.given = engine, table, given
        self.spec = dataclasses.replace(spec, env=tuple(sorted(env.items())))
        self.host: Any = None
        self.folder = ""
        self.kind = ""
        self.pid: int | None = None
        self.count = 0
        #: The most a generation of this kind took, as wfpy measured it.
        self.peak = 0

    def checks(self) -> Iterator[Check]:
        from wfpy._model_host_client import REGISTRY, ModelHostDied, ModelHostStartError

        REGISTRY.run_started()
        self.folder = tempfile.mkdtemp(prefix="wfpy-engine-")
        try:
            yield from self._missing_files()
            here = self._files_here()
            if here is not None:
                yield here
                return
            for kind in self.engine.data["makes"]:
                self.kind = kind
                for one in self._one_kind():
                    # A file of the check's own is said by its name alone.
                    said = one.said.replace(self.folder + os.sep, "")
                    yield dataclasses.replace(one, said=said, kind=kind)
        except _Over as over:
            yield over.last
        except (ModelHostDied, ModelHostStartError) as exc:
            yield failed("host", f"The model host ended: {exc}")
        finally:
            shutil.rmtree(self.folder, ignore_errors=True)
            REGISTRY.run_finished()

    # Its files ----------------------------------------------------------

    def _missing_files(self) -> Iterator[Check]:
        """The model asked for where none of its files is: refused in words,
        with nothing loaded."""
        data = self.engine.data
        model = str(self.table.model or self.table.name)
        what = "A model that is not on the computer"
        if os.path.isabs(model):
            yield unchecked("missing", f"{what}: this one is a folder of yours.")
            return
        empty = os.path.join(self.folder, "empty")
        moved = ["WFPY_MODEL_CACHE"] if model in data["models"] else data["cache_env"]
        if model not in data["models"] and "look" not in data["answers"]:
            yield unchecked(
                "missing",
                f"{what}: {DATA_FILE} lists no files, so wfpy "
                "takes it that nothing can be missing.",
            )
            return
        if not moved:
            yield unchecked(
                "missing",
                f"{what}: say in {DATA_FILE} which variables move "
                'your library\'s downloads: cache_env = ["HF_HOME"].',
            )
            return
        os.mkdir(empty)
        env = {**dict(self.spec.env), **{name: empty for name in moved}}
        spec = dataclasses.replace(self.spec, env=tuple(sorted(env.items())))
        self.kind = next(iter(data["makes"]))
        reply = self._asked(self._load_request(), spec.load_timeout_s, "load", spec=spec)
        if reply.get("code") == "not-cached":
            first = str(reply["said"]).splitlines()[0]
            yield passed("missing", f'{what}: it says so, and loads nothing. "{first}"')
        elif "code" in reply:
            yield failed("missing", f"{what}: it says something else. {reply['said']}")
        else:
            yield failed(
                "missing",
                f"{what}: it loaded all the same, so it reads files "
                f"that {DATA_FILE} does not name.",
            )

    def _files_here(self) -> Check | None:
        from wfpy._generation_runtime import on_disk

        found = on_disk(self.table, dict(self.spec.env))
        if found is None or found["state"] != "not-cached":
            return None
        lines = [
            f"The model '{self.table.name}' is not on this computer: {found['reason']}.",
            *(found.get("fix") or []),
        ]
        return failed("load", "\n".join(lines))

    # Its requests -------------------------------------------------------

    def _load_request(self, op: str = "load") -> dict[str, Any]:
        from wfpy._generation_runtime import Resolved, load_request

        roles = self._roles()
        ask = Ask("check", self.kind, {role: "" for role in roles or ()}, {}, self._options())
        resolved = Resolved(model=self.table, host=self.spec)
        request = load_request(resolved, self.kind, None, None, False, None, [ask])
        return {**request, "op": op}

    def _asked(
        self,
        request: dict[str, Any],
        limit: float,
        what: str,
        on_event: Any = None,
        spec: HostSpec | None = None,
    ) -> dict[str, Any]:
        """The host's reply, or ``code`` and ``said`` of its refusal. A host
        that does not answer in time is ended, and nothing more checked."""
        from wfpy._model_host_client import REGISTRY, ModelHostError, ModelHostTimeout

        host, _ = REGISTRY.host_for(spec or self.spec)
        if spec is None:
            self.host = host
        self._forget_errors(host)
        try:
            found: dict[str, Any] = host.request(request, timeout=limit, on_event=on_event)
            return found
        except ModelHostError as exc:
            return {"code": exc.code, "said": self._error(host, exc)}
        except ModelHostTimeout:
            host.kill()
            raise _Over(
                failed(what, f"The {what} was not over after {limit:g} s, and was ended.")
            ) from None

    def _forget_errors(self, host: Any) -> None:
        with host._guard:
            host._stderr_tail.clear()

    def _error(self, host: Any, exc: Any) -> str:
        """What the host said, and for a mistake of the engine's code the
        line it is on."""
        said = str(exc).partition(" wfpy does not call a pipeline again")[0]
        place = self._line_of_error(host) if exc.code == "failed" else ""
        return f"{said}\n{place}" if place else said

    def _line_of_error(self, host: Any, wait: float = 1.0) -> str:
        """The last line of the engine's code in the last traceback of the
        host's own log, or ""."""
        folder = re.escape(self.engine.folder + os.sep)
        frame = re.compile(rf'\s*File "{folder}(.+)", line (\d+), in (.+)')
        until = time.monotonic() + wait  # the log may come after the answer
        while time.monotonic() < until:
            with host._guard:
                frames = [at for line in host._stderr_tail if (at := frame.match(line))]
            if frames:
                file, line, function = frames[-1].groups()
                return f"In {file}, line {line}, in {function}."
            time.sleep(0.05)
        return ""

    def _options(self) -> dict[str, Any]:
        """The options a generation is asked with: the engine's own, and few
        steps where it takes them."""
        rule = self.engine.data["options"].get("steps")
        if rule is None or self.kind not in rule["kinds"]:
            return {}
        steps = min(int(rule.get("default", 8)), 8)
        return {"steps": max(2, steps, int(rule.get("min", 1)))}

    def _roles(self, more: str = "") -> list[str] | None:
        """What a generation gives: a text where the engine takes one, and
        what it needs, with ``more``; None where a file it needs is not
        there."""
        makes = self.engine.data["makes"][self.kind]
        roles = [r for r in makes["inputs"] if r == "text" or r in makes["needs"] or r == more]
        if more == "mask" and "reference" in makes["inputs"] and "reference" not in roles:
            roles.append("reference")
        if len(roles) == 0:
            roles = [next((r for r in makes["inputs"] if self._file(r)), "")]
        return roles if all(role == "text" or self._file(role) for role in roles) else None

    def _file(self, role: str) -> str | None:
        """A file for an input: a picture the check makes, or the one given."""
        if role in self.given:
            return os.path.abspath(self.given[role])
        if role not in ("reference", "mask"):
            return None
        path = os.path.join(self.folder, f"{role}.png")
        if not os.path.exists(path):
            write_picture(path, role)
        return path

    def _make(
        self,
        *,
        ext: str = "",
        seeds: tuple[int, ...] = (1,),
        text: str | None = None,
        roles: list[str] | None = None,
        files: dict[str, str] | None = None,
        options: dict[str, Any] | None = None,
        stop: bool = False,
    ) -> _Made:
        """One generation of the loaded model; with ``stop``, stopped at its
        first step."""
        self.count += 1
        folder = os.path.join(self.folder, str(self.count))
        os.mkdir(folder)
        ext = ext or self._best()
        outputs = [
            {"port": f"Out{n}", "ext": ext, "seed": seed, "path": f"{folder}/Out{n}{ext}"}
            for n, seed in enumerate(seeds, 1)
        ]
        roles = self._roles() if roles is None else roles
        assert roles is not None
        inputs = {role: str(self._file(role)) for role in roles if role != "text"}
        words = TEXTS[self.kind] if "text" in roles else ""
        request = {
            "op": "generate",
            "key": self._load_request()["key"],
            "label": "check",
            "name": self.table.name,
            "model": str(self.table.model or self.table.name),
            "kind": self.kind,
            "prompt": words if text is None else text,
            "negativePrompt": None,
            "options": self._options() if options is None else options,
            "inputs": {**inputs, **(files or {})},
            "outputs": outputs,
            "parameters": {"instance": "check", "fireCount": 0, "attempt": 0},
        }
        steps: list[tuple[int, int]] = []

        def on_event(event: dict[str, Any]) -> None:
            if event.get("event") == "step":
                steps.append((int(event.get("step") or 0), int(event.get("steps") or 0)))

        paths = [str(output["path"]) for output in outputs]
        began = time.monotonic()
        if stop:
            return self._stopped(request, on_event, paths, steps)
        reply = self._asked(request, self._limit(), "generation", on_event)
        took = time.monotonic() - began
        self.peak = max(self.peak, int(reply.get("peakMb") or 0))
        return _Made(paths, reply, steps, took, reply.get("code", ""), reply.get("said", ""))

    def _stopped(
        self, request: dict[str, Any], on_event: Any, paths: list[str], steps: list[Any]
    ) -> _Made:
        """The generation asked to stop at its first step, as a run's stop
        asks it: through the host. ``seconds`` is from the stop to its end."""
        from wfpy._model_host_client import ModelHostError, ModelHostTimeout

        host = self.host
        self._forget_errors(host)
        rid = host.submit(request, on_event)
        try:
            host.wait_until(rid, lambda p: p.done or "step" in p.events, self._limit())
            asked = time.monotonic()
            host.cancel(rid)
            bound = self.spec.cancel_grace_s
            try:
                reply = host.wait(rid, bound)
                return _Made(paths, reply, steps, time.monotonic() - asked)
            except ModelHostError as exc:
                said = self._error(host, exc)
                return _Made(paths, {}, steps, time.monotonic() - asked, exc.code, said)
            except ModelHostTimeout:
                host.kill()
                raise _Over(
                    failed("stop", f"A stop: it was not over {bound:g} s after it.")
                ) from None
        finally:
            host.forget(rid)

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
        self.pid = reply.get("pid", self.pid)
        return reply

    # The checks of one kind ----------------------------------------------

    def _one_kind(self) -> Iterator[Check]:
        thing, self.peak = ONE[self.kind], 0
        if self._roles() is None:
            needs = [r for r in self.engine.data["makes"][self.kind]["needs"] if not self._file(r)]
            needs = needs or ["video"]
            files = " ".join(f"--input {role}=FILE" for role in needs)
            yield unchecked(
                "make",
                f"A {thing}: it is made from "
                f"{listed([INPUTS[role] for role in needs])}. Give one: {files}",
            )
            return
        yield from self._weights()
        loaded = self._load()
        if "code" in loaded:
            yield failed("load", f"The model does not load. {sentence(loaded['said'])}")
            return
        where = f" on {loaded['device']}" if loaded.get("device") else ""
        yield passed(
            "load",
            f"The model '{self.table.name}' loads{where} in {loaded['loadMs'] / 1000:.1f} s.",
        )
        held = on_the_card(self.pid)

        first: _Made | None = None
        for ext in self.engine.data["makes"][self.kind]["extensions"]:
            made = self._make(ext=ext)
            fault = made.said or file_fault(made.paths[0], ext, made.reply)
            if fault:
                yield failed("make", f"A {ext} file: {sentence(fault)}")
                if made.code:
                    yield unchecked("rest", f"The rest: it made no {thing}.")
                    return
                continue
            size = size_said(made.reply)
            yield passed("make", f"It makes a {ext} file in {made.seconds:.1f} s{size}.")
            if ext == self._best():
                first = made
        if first is None:
            yield unchecked("rest", f"The rest: it made no right {self._best()} file.")
            return
        yield self._facts(first)
        yield self._steps(first)
        yield from self._seeds(first)
        yield from self._other_inputs()
        yield from self._stop(first)
        yield from self._refusals()
        yield self._memory(loaded, held)
        yield self._release(held)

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
                "The memory the model takes, before it loads: the engine gives no figure. With "
                "a weights_mb of its own, wfpy can make room first.",
            )
        else:
            why = row.get("why") or reply.get("said") or "no answer"
            yield failed("weights", f"weights_mb gives no number. {sentence(str(why))}")

    def _facts(self, made: _Made) -> Check:
        said = made.reply["outputs"][0]
        facts = facts_of(made.paths[0])
        names = {
            "sampleRate": "samples a second",
            "channels": "channels",
            "seconds": "seconds",
            "width": "pixels wide",
            "height": "pixels high",
        }
        told = {key: said[key] for key in facts if said.get(key) is not None}
        wrong = [
            f"{told[key]:g} {names[key]}, and the file has {facts[key]:g}"
            for key in told
            if abs(told[key] - facts[key]) > 0.02 * facts[key]
        ]
        if wrong:
            return failed("facts", f"It says {listed(wrong)}: mend its job.wrote.")
        if not facts:
            return unchecked(
                "facts", "What it says of its file: only a .wav, a .png and a .gif are read here."
            )
        if not told:
            keys = ", ".join(f"{key}=" for key in facts)
            return unchecked(
                "facts",
                "What it says of its file: nothing. Call "
                f"job.wrote(output, {keys}) and a run says it.",
            )
        return passed("facts", "What it says of its file is what the file has.")

    def _steps(self, made: _Made) -> Check:
        if len(made.steps) < 2:
            return failed(
                "steps",
                f"It called job.step {len(made.steps)} times. Call it "
                "as each step ends: nobody sees how far it is, and a stop cannot end it.",
            )
        done, total = made.steps[-1]
        if total and done != total:
            return failed(
                "steps",
                f"Its last job.step said {done} of {total}. The last "
                "must reach the total, which counts the steps of all the outputs.",
            )
        return passed("steps", f"It says how far it is: {len(made.steps)} steps.")

    def _seeds(self, first: _Made) -> Iterator[Check]:
        thing, mine = ONE[self.kind], content(first.paths[0])
        again = self._make()
        if again.said:
            yield failed("same-seed", f"The second time: {sentence(again.said)}")
            return
        if content(again.paths[0]) == mine:
            yield passed("same-seed", f"One seed twice makes the same {thing}.")
        else:
            yield unchecked(
                "same-seed",
                f"One seed twice made two different {thing}s. "
                "wfpy asks no engine for the same bytes: say in your README what yours "
                "promises.",
            )
        both = self._make(seeds=(1, 2))
        if both.said:
            yield failed("two-outputs", f"Two outputs in one firing: {sentence(both.said)}")
        elif content(both.paths[0]) == content(both.paths[1]):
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
            if total and done != total:
                yield failed(
                    "steps",
                    f"With two outputs, its last job.step said {done} of "
                    f"{total}. The total counts the steps of all the outputs.",
                )

    def _other_inputs(self) -> Iterator[Check]:
        """The inputs a first firing did not give, one at a time."""
        makes = self.engine.data["makes"][self.kind]
        for role in makes["inputs"]:
            if role == "text" or role in makes["needs"]:
                continue
            what = f"A firing with {INPUTS[role]}"
            roles = self._roles(role)
            if roles is None:
                yield unchecked("input", f"{what}: give one, --input {role}=FILE")
                continue
            made = self._make(roles=roles)
            fault = made.said or file_fault(made.paths[0], self._best(), made.reply)
            if fault:
                yield failed("input", f"{what}: {sentence(fault)}")
            else:
                size = size_said(made.reply)
                yield passed("input", f"{what} works, in {made.seconds:.1f} s{size}.")

    def _stop(self, first: _Made) -> Iterator[Check]:
        if not first.steps:
            yield unchecked("stop", "A stop: it has no step to stop at.")
            return
        # More of everything for a quick engine: more steps, and more files.
        more = min(STOP_FILES, max(1, math.ceil(STOP_WORK_S / max(first.seconds, 0.001))))
        options = self._options()
        if options:
            most = int(self.engine.data["options"]["steps"].get("max", 100_000))
            options = {"steps": min(most, options["steps"] * more)}
        made = self._make(seeds=tuple(range(1, more + 1)), options=options, stop=True)
        if made.code != "cancelled":
            if made.code:
                yield failed("stop", f"A stop: {sentence(made.said)}")
            else:
                yield unchecked(
                    "stop",
                    f"A stop: asked for at the first step, and all was made {made.seconds:.1f} s "
                    "later. A stop is seen at the next job.step: call it as the work goes on.",
                )
            return
        left = os.listdir(os.path.dirname(made.paths[0]))
        if left:
            yield failed(
                "stop",
                f"A stop left {listed(sorted(left)[:3])}. Write to "
                'output["path"] alone: wfpy removes that file.',
            )
        again = self._load()
        if again.get("code") or again.get("loadMs"):
            yield failed(
                "stop",
                f"A stop: it had not ended {made.seconds:.1f} s later, so "
                "wfpy ended its process, and the model had to load again. Call job.step "
                "more often, and let job.Cancelled pass.",
            )
            return
        after = self._make()
        if after.said:
            yield failed("stop", f"After a stop it fails: {sentence(after.said)}")
        elif not left:
            yield passed(
                "stop",
                f"A stop ends it in {made.seconds:.1f} s and leaves no "
                "file, and the model goes on working.",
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
            needs = [r for r in makes["needs"] if r != role]
            roles = [r for r in makes["inputs"] if r == "text" or r in needs]
            if not all(r == "text" or self._file(r) for r in roles):
                continue
            made = self._make(roles=roles, files={role: broken})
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
                f"{what} ended its process, and the model had to load "
                "again. Say no in words instead, and wfpy keeps the model: raise "
                f'job.error("bad-input", "..."). {sentence(made.said)}',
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
                    "Memory: wfpy counts none for the model, and "
                    "nvidia-smi names no process of it. Right for an engine that uses no "
                    "graphics card.",
                )
            return unchecked(
                "memory", f"Memory: {said}; nvidia-smi names no process of it to compare with."
            )
        own = held - int(loaded.get("contextMb") or 0)
        if counted < 0.75 * own and own - counted > 256:
            return failed(
                "memory",
                f"Memory: the card holds {own:,} MB for the model, and "
                f"wfpy counts {counted:,} MB. With PyTorch, choose the device with "
                "job.torch_device(torch); without, say job.holds(weights_mb=...). Else "
                "wfpy loads another model where there is no room.",
            )
        return passed("memory", f"Memory: {said}; the card says {own:,} MB after the load.")

    def _release(self, held: int | None) -> Check:
        """The model released, then loaded and used again."""
        key = self._load_request()["key"]
        self._asked({"op": "release", "key": key}, 60, "release")
        where = self._line_of_error(self.host, wait=0.1)
        after = on_the_card(self.pid)
        pid = self.pid
        again = self._load()
        if "code" in again:
            return failed(
                "release", f"After a release it does not load again. {sentence(again['said'])}"
            )
        if self.pid != pid:
            return failed(
                "release",
                "Its release failed, so wfpy ended its process, and the library has to be read "
                f"again.\n{where}".rstrip(),
            )
        made = self._make()
        if made.said:
            return failed("release", f"Released and loaded again, it fails: {sentence(made.said)}")
        back = f"Released and loaded again in {again['loadMs'] / 1000:.1f} s, it works"
        if held is None:
            return passed("release", f"{back}.")
        gone = held - (after or 0)
        if gone < held / 2 and held > 512:
            return failed(
                "release",
                f"Released, it still holds {after or 0:,} of "
                f"{held:,} MB of the card. Drop what your release, or your module, keeps "
                "of the model.",
            )
        return passed("release", f"{back}. The release gave back {gone:,} MB of the card.")
