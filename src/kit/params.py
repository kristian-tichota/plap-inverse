import argparse
import copy
import dataclasses
import types
import typing
from dataclasses import MISSING, fields, is_dataclass

KINDS = {bool: "bool", int: "int", float: "float", str: "str"}


def param(default, *, help: str = "", live: bool = False, min: float | None = None, max: float | None = None,
          choices: tuple | None = None, group: str | None = None, step: float | None = None, label: str | None = None,
          advanced: bool = False):
    """Return a dataclass field that carries run parameter metadata."""
    meta = dict(help=help, live=live, min=min, max=max, choices=tuple(choices) if choices else None, group=group, step=step,
                label=label, advanced=advanced)
    if isinstance(default, (list, dict, set)):
        return dataclasses.field(default_factory=lambda: copy.deepcopy(default), metadata=meta)
    return dataclasses.field(default=default, metadata=meta)


def _kind(hint) -> tuple[str, bool]:
    nullable = False
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        nullable = len(args) < len(typing.get_args(hint))
        hint = args[0] if len(args) == 1 else str
    if typing.get_origin(hint) is typing.Literal:
        return "choice", nullable
    if typing.get_origin(hint) in (list, tuple) or hint in (list, tuple):
        return "list", nullable
    return KINDS.get(hint, "str"), nullable


def _default(f):
    if f.default is not MISSING:
        return f.default
    if f.default_factory is not MISSING:
        return f.default_factory()
    return None


def schema(cls, prefix: str = "") -> list[dict]:
    """Describe the fields of a parameter dataclass, flattening nested dataclasses with dotted names."""
    hints = typing.get_type_hints(cls)
    out = []
    for f in fields(cls):
        hint = hints[f.name]
        if is_dataclass(hint):
            out += schema(hint, f"{prefix}{f.name}.")
            continue
        kind, nullable = _kind(hint)
        meta = dict(f.metadata)
        choices = meta.get("choices")
        if kind == "choice":
            choices = typing.get_args(hint)
        out.append(dict(name=prefix + f.name, kind=kind if kind == "list" else "choice" if choices else kind, nullable=nullable,
                        default=_default(f), help=meta.get("help", ""), live=bool(meta.get("live")),
                        min=meta.get("min"), max=meta.get("max"), step=meta.get("step"),
                        choices=list(choices) if choices else None, group=meta.get("group") or prefix.rstrip(".") or None,
                        label=meta.get("label"), advanced=bool(meta.get("advanced"))))
    return out


def flatten(values: dict, prefix: str = "") -> dict:
    """Flatten nested dictionaries into dotted keys."""
    out = {}
    for key, value in values.items():
        if isinstance(value, dict) and not key.startswith("_"):
            out |= flatten(value, f"{prefix}{key}.")
        else:
            out[prefix + key] = value
    return out


def nest(values: dict) -> dict:
    """Invert `flatten`."""
    out: dict = {}
    for key, value in values.items():
        node = out
        *path, last = key.split(".")
        for part in path:
            node = node.setdefault(part, {})
        node[last] = value
    return out


def _coerce(spec: dict, value):
    if value is None:
        if spec["nullable"]:
            return None
        raise ValueError("a value is required")
    kind = spec["kind"]
    if kind == "bool":
        if isinstance(value, str):
            if value.lower() not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
                raise ValueError("expected true or false")
            return value.lower() in ("true", "1", "yes", "on")
        return bool(value)
    if kind == "int":
        number = float(value)
        if number != int(number):
            raise ValueError("expected an integer")
        value = int(number)
    elif kind == "float":
        value = float(value)
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("expected a finite number")
    elif kind == "list":
        value = list(value) if not isinstance(value, str) else [v.strip() for v in value.split(",") if v.strip()]
    elif kind == "choice":
        options = spec["choices"]
        match = [c for c in options if c == value or str(c) == str(value)]
        if not match:
            raise ValueError(f"expected one of {', '.join(map(str, options))}")
        value = match[0]
    else:
        value = str(value)
    if kind in ("int", "float"):
        if spec["min"] is not None and value < spec["min"]:
            raise ValueError(f"MUST be at least {spec['min']}")
        if spec["max"] is not None and value > spec["max"]:
            raise ValueError(f"MUST be at most {spec['max']}")
    if spec["choices"] and kind == "list":
        bad = [v for v in value if v not in spec["choices"] and str(v) not in map(str, spec["choices"])]
        if bad:
            raise ValueError(f"unknown {', '.join(map(str, bad))}; expected items of {', '.join(map(str, spec['choices']))}")
    elif spec["choices"] and kind != "choice" and value not in spec["choices"]:
        raise ValueError(f"expected one of {', '.join(map(str, spec['choices']))}")
    return value


class Invalid(ValueError):
    """Raised with a field-to-message map when parameter values do not validate."""

    def __init__(self, errors: dict[str, str]):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


def validate(cls, changes: dict, *, running: bool = False) -> dict:
    """Return coerced flat changes, or raise Invalid; a running run accepts only live fields."""
    specs = {s["name"]: s for s in schema(cls)}
    out, errors = {}, {}
    for key, value in flatten(changes).items():
        spec = specs.get(key)
        if spec is None:
            errors[key] = "unknown parameter"
            continue
        if running and not spec["live"]:
            errors[key] = "takes effect only after a restart; stop the run first"
            continue
        try:
            out[key] = _coerce(spec, value)
        except (TypeError, ValueError) as error:
            errors[key] = str(error)
    if errors:
        raise Invalid(errors)
    return out


def apply(target, changes: dict) -> None:
    """Assign flat dotted changes onto a parameter dataclass instance."""
    for key, value in changes.items():
        node = target
        *path, last = key.split(".")
        for part in path:
            node = getattr(node, part)
        setattr(node, last, value)


def values(obj) -> dict:
    """Return the nested values of a parameter dataclass instance."""
    return dataclasses.asdict(obj)


def build(cls, raw: dict | None = None):
    """Construct a parameter dataclass from nested values, ignoring unknown keys."""
    obj = cls()
    known = {s["name"] for s in schema(cls)}
    apply(obj, {k: v for k, v in validate(cls, {k: v for k, v in flatten(raw or {}).items() if k in known}).items()})
    return obj


def add_arguments(parser: argparse.ArgumentParser, cls) -> None:
    """Add one command-line flag per parameter, defaulting to None so that unset flags are detectable."""
    for spec in schema(cls):
        flag = "--" + spec["name"].replace(".", "-").replace("_", "-")
        if spec["kind"] == "bool":
            parser.add_argument(flag, dest=spec["name"], action=argparse.BooleanOptionalAction, default=None, help=spec["help"])
        else:
            parser.add_argument(flag, dest=spec["name"], default=None, help=spec["help"])


def from_namespace(cls, namespace: argparse.Namespace, base: dict | None = None):
    """Build parameters from saved values overridden by the flags that were given."""
    given = {k: v for k, v in vars(namespace).items() if v is not None and k in {s["name"] for s in schema(cls)}}
    return build(cls, nest(flatten(base or {}) | given))


def to_arguments(cls, raw: dict) -> list[str]:
    """Convert nested values into command-line flags accepted by `add_arguments`."""
    out = []
    for key, value in validate(cls, {k: v for k, v in flatten(raw).items() if k in {s["name"] for s in schema(cls)}}).items():
        flag = "--" + key.replace(".", "-").replace("_", "-")
        if isinstance(value, bool):
            out.append(flag if value else "--no-" + flag[2:])
        elif value is not None:
            out += [flag, ",".join(map(str, value)) if isinstance(value, list) else str(value)]
    return out
