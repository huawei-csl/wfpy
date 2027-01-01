"""``wfpy models search`` and ``inspect`` with ``--engine NAME``: the models
of an engine that is not the hub's (``diffusers``), whose answers are
`_hub_models`'.

An engine that has the function (``answers`` of its data file) is asked by a
model host, in a process of its own, as the driver is. One that lists its
models in the data file is not asked: that file says them, their files and
sizes, and what an agent can give them, and no host is started. The JSON has
`_hub_models`'s fields (``docs/model-downloads.md``): what an engine leaves
out is null or not there, and never guessed. Its options are the data file's,
since those are what an agent is held to.
"""

from __future__ import annotations

from typing import Any

from wfpy import _engines, _secret_pairs, connectors
from wfpy._engines import Engine
from wfpy._hub_models import HubQuestionRefused


def named(name: str, workspace: str, host: str | None = None) -> Engine | None:
    """The engine ``--engine`` names, as a model's table in ``workspace``
    would have it, asked on ``host``; None for the hub's (``of_the_hub``).
    Refused with the engines there are."""
    found = _engines.Finder(workspace).find(name, host=host)
    return None if found.of_the_hub else found


def _is_asked(engine: Engine, function: str, task: str | None) -> bool:
    """Whether the engine's ``function`` answers, or else the models of its
    data file: refused where neither does, or for a task it has not."""
    asked, tasks = function in engine.data["answers"], engine.data["tasks"]
    if not asked and not engine.data["models"]:
        raise HubQuestionRefused(
            f"The engine '{engine.name}' has no {function}. Whoever wrote it can say which "
            "models it runs."
        )
    if task is not None and not task.strip():
        raise HubQuestionRefused("--task is empty. Name a task, or leave --task out.")
    if task is not None and not asked:
        raise HubQuestionRefused(
            f"The engine '{engine.name}' lists its models and gives them no task. Run the command "
            "without --task."
        )
    if task is not None and tasks and task not in tasks:
        raise HubQuestionRefused(
            f"The engine '{engine.name}' has no task '{task}'. Its tasks are {', '.join(tasks)}."
        )
    return asked


# ── A search ──────────────────────────────────────────────────────────────


def search(
    engine: Engine,
    words: list[str],
    *,
    task: str | None,
    limit: int,
    workspace: str,
    host: str | None,
) -> dict[str, Any]:
    """The models of ``engine`` whose names hold the words, each with the
    verdict of `_hub_models.SEARCH_VERDICTS`."""
    from wfpy._hub_models import _ask, _held_to_a_count, _said_sizes

    _held_to_a_count(limit)
    said: dict[str, Any] = {"engine": engine.name, "task": task, "words": list(words)}
    if _is_asked(engine, "search", task):
        request = {"op": "search", "words": list(words), "task": task, "limit": limit}
        reply, spec = _ask(request, workspace, host, engine)
        rows = [{"verdict": "candidate", **row} for row in reply.get("models") or []]
        found: dict[str, Any] = {**reply, "host": spec.name, **said, "models": rows[:limit]}
        return dict(_said_sizes(found))
    names = [m for m in engine.data["models"] if all(w.lower() in m.lower() for w in words)]
    kinds = list(engine.data["makes"])
    rows = [
        {"model": name, "verdict": "candidate", "kinds": kinds, **_size(engine, name)}
        for name in names
    ]
    return dict(_said_sizes({"host": None, **said, "models": rows[:limit]}))


def _size(engine: Engine, model: str) -> dict[str, int]:
    files = [engine.data["files"][name] for name in engine.data["models"][model]["files"]]
    return {"files": len(files), "bytes": sum(file["bytes"] for file in files)}


# ── One model ─────────────────────────────────────────────────────────────


def inspect(
    engine: Engine,
    model: str,
    *,
    revision: str | None,
    variant: str | None,
    task: str | None,
    workspace: str,
    host: str | None,
    token_env: str | None,
    dtype: list[str],
) -> dict[str, Any]:
    """One model of ``engine``: whether it runs, its files' size, this
    machine's memory where the engine says what a load takes, what an agent can
    give it, and the table to write."""
    from wfpy import _hub_models as hub

    table = _table(engine, revision, variant, dtype)
    if token_env is not None and "token_env" not in engine.data["table"]:
        raise HubQuestionRefused(
            f"The engine '{engine.name}' takes no token. Run the command without --token-env."
        )
    on, spec = hub._host(workspace, host), None
    if _is_asked(engine, "inspect", task):
        if token_env is not None:
            hub._held_to_the_hub(token_env, model, on, workspace, engine)
        request = {"op": "inspect", "model": model, "name": hub.table_name(model),
                   "table": table, "tokenEnv": token_env}  # fmt: skip
        reply, spec = hub._ask(request, workspace, host, engine)
    elif model in engine.data["models"]:
        reply = _listed(engine, model)
    else:
        names = _engines._listed(sorted(engine.data["models"]))
        raise HubQuestionRefused(
            f"The engine '{engine.name}' has no model '{model}'. Its models are {names}."
        )
    makes = engine.data["makes"]
    kinds = [reply["kind"]] if reply.get("kind") in makes else list(makes)
    form, verdict, code, reason = _verdict(engine, model, task, reply)
    memory = _memory(engine, reply, spec)
    size = reply.get("toFetch") or {}
    its_from = "the engine's list of files" if spec is None else "the engine's look"
    card = reply.get("card")
    result: dict[str, Any] = {
        "host": spec.name if spec is not None else None,
        **{key: value for key, value in reply.items() if key not in _NOT_ITS},
        "engine": engine.name,
        "model": model,
        "kind": kinds[0] if len(kinds) == 1 else None,
        "verdict": verdict,
        "code": code,
        "reason": reason,
        "form": form,
        "forms": reply.get("forms") or {},
        "memory": memory,
        "inputs": {kind: makes[kind] for kind in kinds},
        "options": _options(engine, kinds) if verdict == "runs" else None,
        "fetch": {
            "files": size.get("files"),
            "bytes": size.get("bytes"),
            "from": its_from if size else None,
        },
        "card": {"is": hub.CARD_IS, "by": "publisher", **card} if card else None,
        "existing": [
            name
            for name, one in connectors.load_models(workspace).items()
            if (one.engine, one.model) == (engine.name, model)
        ],
        "table": None,
    }
    if verdict != "refused":
        # What it settled on is what the table pins.
        its = [key for key in ("revision", "variant") if reply.get(key) and key in _takes(engine)]
        table.update({key: reply[key] for key in its})
        if memory["verdict"] == "fits-with-offload":
            table["offload"] = "model"
        result.update(_lines(engine, model, table, token_env, workspace, on.name))
    return dict(hub._said_sizes(result))


#: What of an engine's answer is not passed on as it is: what wfpy says by
#: another name, and the lines it tells a person to write, which are its own.
_NOT_ITS = ("host", "checks", "card", "toFetch", "tokenTable", "loraTable", "topWeights")


def _memory(engine: Engine, reply: dict[str, Any], spec: Any) -> dict[str, Any]:
    """The verdict on this machine's memory, where the engine says what the
    weights take: against the card's alone for an engine with no ``offload``."""
    from wfpy import _hub_models as hub

    if spec is None:
        says = "the engine lists the sizes of its files, and not the memory a load takes"
        return {"verdict": "unknown", "reason": says}
    if not reply.get("weights"):
        says = f"the engine '{engine.name}' does not say what its weights take"
        return {"verdict": "unknown", "reason": says}
    machine = dict(reply.get("machine") or {})
    if "offload" not in engine.data["table"]:
        machine.pop("ramBytes", None)
    return hub._memory({**reply, "machine": machine}, spec)


def _takes(engine: Engine) -> dict[str, Any]:
    """The options of wfpy and the keys of a table that the engine takes."""
    return {**engine.data["options"], **engine.data["table"]}


def _table(
    engine: Engine, revision: str | None, variant: str | None, dtype: list[str]
) -> dict[str, Any]:
    """The model's table as the command's flags make it, held to what the
    engine takes."""
    from wfpy._hub_models import _dtype_asked

    default, parts = _dtype_asked(dtype)
    asked: dict[str, Any] = {"revision": revision, "variant": variant, "dtype": default}
    if parts:
        asked["dtype"] = {**({"default": default} if default else {}), **parts}
    table = {key: value for key, value in asked.items() if value is not None}
    takes = _takes(engine)
    for key, value in table.items():
        if key not in takes:
            raise HubQuestionRefused(
                f"The engine '{engine.name}' takes no {key}. Run the command without --{key}."
            )
        if isinstance(value, dict):
            must = None if takes[key].get("parts") else "one dtype, for the whole model"
        else:
            must = _engines.value_fault(takes[key], value)
        if must is not None:
            raise HubQuestionRefused(f"For the engine '{engine.name}', --{key} must be {must}.")
    return table


def _listed(engine: Engine, model: str) -> dict[str, Any]:
    """What a data file says of a model it lists."""
    files = [
        {"name": name, "bytes": engine.data["files"][name]["bytes"]}
        for name in engine.data["models"][model]["files"]
    ]
    return {"checks": {"verdict": "runs"}, "files": files, "toFetch": _size(engine, model)}


def _verdict(
    engine: Engine, model: str, task: str | None, reply: dict[str, Any]
) -> tuple[str | None, str, str | None, str]:
    """The form the verdict is for, the verdict, its code and its reason."""
    checks, forms = reply.get("checks") or {}, reply.get("forms") or {}
    form = task or next((f for f, one in forms.items() if one.get("verdict") == "runs"), None)
    form = form or next(iter(forms), None)
    if checks.get("verdict") != "refused" and forms and form not in forms:
        reason = f"{model}: {form} is not one of its forms, {', '.join(forms)}"
        return form, "refused", "unsupported-pipeline", reason
    # A check of the whole model before the form's own.
    for one in (checks, forms.get(form) or {}):
        if one.get("verdict") in ("refused", "unknown"):
            return form, one["verdict"], one.get("code"), str(one.get("reason") or "")
    if not checks.get("verdict") and not forms:
        return form, "unknown", None, f"the engine '{engine.name}' does not say whether it runs"
    return form, "runs", None, ""


def _options(engine: Engine, kinds: list[str]) -> dict[str, Any]:
    """What an agent that makes one of ``kinds`` can give, as the data file
    says it: wfpy's options, and the engine's own (``extra``)."""
    from wfpy._hub_models import option_forms

    def of(rules: dict[str, Any]) -> dict[str, Any]:
        return {
            name: rule
            for name, rule in rules.items()
            if set(rule.get("kinds") or kinds) & set(kinds)
        }

    takes, extra = of(engine.data["options"]), of(engine.described()["extra"])
    return {
        "taken": sorted(takes),
        "notTaken": sorted(set(of(_engines.words())) - set(takes)),
        "forms": option_forms(sorted(takes), takes),
        "extra": option_forms(sorted(extra), extra),
    }


def _lines(
    engine: Engine,
    model: str,
    table: dict[str, Any],
    token_env: str | None,
    workspace: str,
    host: str,
) -> dict[str, Any]:
    """The ``[models.*]`` lines that name the model, and, for a token whose
    variable no project's file may name, those of the person's own file.
    ``options``: what the agent gives, since the engine's table has no such
    key."""
    from wfpy import _hub_models as hub

    users = connectors._users_file(workspace, None, None)
    # As a pull has it (`_secret_pairs.token`): a mirror of the person's own is
    # another address than the one the hub's variable is for.
    paired = token_env in connectors.HUB_TOKENS and engine.data["token_origin"] == connectors.HUB
    paired = paired and users.hub(host) == connectors.HUB
    taken = set(connectors.load_models(workspace))
    # Not one of wfpy's own pairs, or one sent by a host that is not the default.
    theirs = bool(token_env) and (not paired or host != "default")
    if theirs:
        taken |= {grant.name for grant in connectors.model_grants(workspace)}
    name = hub.table_name(model, taken)
    which = [f"model = {hub._toml(model)}", f"engine = {hub._toml(engine.name)}"]
    lines = [f"[models.{name}]", *which]
    # An engine may take one of these as an agent's option alone.
    its = {key: value for key, value in table.items() if key not in engine.data["table"]}
    lines += [f"{key} = {hub._toml(value)}" for key, value in table.items() if key not in its]
    lines += hub._on_host(host)
    if token_env and paired:
        lines.append(f"token_env = {hub._toml(token_env)}")
    said: dict[str, Any] = {
        "table": {
            "name": name,
            "file": ".wfpy/connectors.toml",
            "lines": "\n".join(lines) + "\n",
            "pull": ["wfpy", "models", "pull", name] if engine.fetches() else None,
            **({"options": its} if its else {}),
        }
    }
    if token_env and theirs:
        # What the engine reads of the project's table, or its next pull would
        # hold the token back.
        read = _secret_pairs.texts_read(engine, table).items()
        which += [f"{key} = {hub._toml(value)}" for key, value in read]
        said["tokenTable"] = own = hub._token_table(name, token_env, host, which)
        # Whose code the engine is, where the project holds it.
        for turn in [] if paired else _secret_pairs._holder_turns(users, engine):
            for kind, its_name, line in turn.lines:
                table_line = _secret_pairs.head(kind, its_name)
                if its_name in connectors._read_kind(users.path, kind):
                    # A file that has one table twice is read by nothing.
                    own["set"] = {"table": table_line, "lines": f"{line}\n"}
                else:
                    own["lines"] += f"{table_line}\n{line}\n"
    return said


# ── For a person ──────────────────────────────────────────────────────────


def search_said(found: dict[str, Any]) -> list[str]:
    """``wfpy models search --engine`` as lines."""
    from wfpy._hub_models import _shown_all

    found = _shown_all(found)
    rows, engine = found["models"], found["engine"]
    models = f"{len(rows)} model{'' if len(rows) == 1 else 's'}"
    lines = [f"{models} of the engine '{engine}'" + (f" for {found['task']}" if found.get("task")
             else "") + ("" if found.get("host") is None else f", asked by host '{found['host']}'")
             + (":" if rows else ".")]  # fmt: skip
    for row in rows:
        facts = [row["verdict"], *(row.get("kinds") or []), row.get("bytesSaid")]
        lines.append(f"  {row['model']}  " + ", ".join(str(fact) for fact in facts if fact))
        if row["verdict"] != "candidate" and row.get("reason"):
            lines.append(f"      {row['reason']}")
    if rows:
        lines.append(
            f"Inspect one before choosing it: wfpy models inspect <model> --engine {engine}"
        )
    return lines


def inspect_said(found: dict[str, Any]) -> list[str]:
    """``wfpy models inspect --engine`` as lines."""
    from wfpy import _hub_models as hub

    found = hub._shown_all(found)
    at = f" at {str(found['revision'])[:7]}" if found.get("revision") else ""
    reason = f" ({found['reason']})" if found.get("reason") else ""
    lines = [f"{found['model']}{at}, of the engine '{found['engine']}': {found['verdict']}{reason}"]
    if found.get("form"):
        lines.append(f"  form {found['form']}, of {', '.join(found['forms']) or found['form']}")
    for kind, made in found["inputs"].items():
        needs = [f"{each} (needed)" if each in made["needs"] else each for each in made["inputs"]]
        lines.append(f"  makes {kind} ({', '.join(made['extensions'])}) from {', '.join(needs)}")
    fetch, memory, options = found["fetch"], found["memory"], found.get("options")
    if fetch.get("bytesSaid"):
        files = f"{fetch['files']} file{'' if fetch['files'] == 1 else 's'}"
        lines.append(f"  a pull fetches {files}, {fetch['bytesSaid']}")
    lines.append(f"  memory: {memory['verdict']}" + (
        f" ({memory['reason']})" if memory.get("reason") else ""))  # fmt: skip
    if options:
        taken = ", ".join(options["taken"])
        lines.append("  options it takes: " + (taken or "none of wfpy's own"))
        lines += [f"    {name}: {form['written']}" for name, form in options["forms"].items()]
        if options["extra"]:
            lines.append(f'  its own, in options["extra"]: {", ".join(options["extra"])}')
            lines += [f"    {name}: {form['written']}" for name, form in options["extra"].items()]
    lines += hub._tables_said(found)
    its = (found.get("table") or {}).get("options")
    if its:
        lines.append(f"  and on the agent: options={hub._python(its)}")
    return lines
