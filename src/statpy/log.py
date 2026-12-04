from collections.abc import Mapping, Sequence
from time import perf_counter

import numpy as np

_t0: float | None = None


def message(s: str = "", silent: bool = False, *, continuation: bool = False) -> None:
    """Print elapsed seconds with a statpy prefix and aligned continuations.

    The timer starts at the first visible message; silent calls do not start it.
    Set continuation=True to align under the preceding message without a prefix.
    """
    global _t0
    if silent:
        return
    now = perf_counter()
    if _t0 is None:
        _t0 = now
    prefix = f"statpy {now - _t0:9.3f} s: "
    indent = " " * len(prefix)
    lines = s.split("\n")
    first = (indent + lines[0] if lines[0] else "") if continuation else (prefix + lines[0]).rstrip()
    print("\n".join([first, *(indent + line if line else "" for line in lines[1:])]))


def format_paren(val: float, err: float, sig: int = 2) -> str:
    """Format ``val(err)`` with ``sig`` significant digits on ``err``, e.g. ``0.1234(56)``.

    If the larger of ``|val|`` and ``err`` is below 1e-3 or from 1e4 on, it sets an exponent, e.g.
    ``3.548(48)e-07``.
    """
    if not np.isfinite(err) or err == 0:
        return f"{val}"
    exponent = int(np.floor(np.log10(max(abs(val), err))))
    if exponent < -3 or exponent >= 4:
        return f"{_paren(val / 10**exponent, err / 10**exponent, sig)}e{exponent:+03d}"
    return _paren(val, err, sig)


def _paren(val: float, err: float, sig: int) -> str:
    """Format ``val(err)`` in fixed-point notation."""
    k = int(np.floor(np.log10(abs(err))))
    decimals = max(0, -(k - (sig - 1)))
    err_digits = round(err * 10 ** decimals)
    if err_digits == 10 ** sig and decimals > 0:
        # rounding crossed a decade (e.g. 0.996e-3 -> "(100)"): re-round there
        decimals -= 1
        err_digits = round(err * 10 ** decimals)
    return f"{val:.{decimals}f}({err_digits})"


def format_value(val: float, err: float | None = None, sig: int = 2) -> str:
    """Format ``val(err)``, or ``val`` with six significant digits when ``err`` is ``None``."""
    return f"{val:.6g}" if err is None else format_paren(val, err, sig)


def format_error(err: float, sig: int = 2) -> str:
    """Format ``err`` to ``sig`` significant digits, keeping trailing zeros."""
    return f"{err:#.{sig}g}".rstrip(".")


def format_fields(fields: Mapping[str, object], *, indent: int = 0) -> str:
    """Format ``key  value`` lines with aligned values and indented continuations."""
    pad = " " * indent
    width = max(map(len, fields), default=0)
    continuation = " " * (indent + width + 2)
    lines = []
    for key, value in fields.items():
        parts = str(value).split("\n")
        lines.append(f"{pad}{key:<{width}}  {parts[0]}".rstrip())
        lines.extend(f"{continuation}{part}".rstrip() if part else "" for part in parts[1:])
    return "\n".join(lines)


def print_fields(fields: Mapping[str, object], *, indent: int = 0) -> None:
    """Print ``key  value`` lines with aligned values, followed by a blank line."""
    if fields:
        print(format_fields(fields, indent=indent) + "\n")


def format_table(rows: Sequence[Sequence[object]], *, align: str = "<", indent: int = 0,
                 drop_empty: bool = False) -> str:
    """Format ``rows`` with two-space column gaps; ``align`` sets ``<`` or ``>`` per column (last repeats)."""
    if not rows or not rows[0]:
        return ""
    str_rows = [[str(cell) for cell in row] for row in rows]
    columns = [i for i in range(len(str_rows[0])) if not drop_empty or any(row[i] for row in str_rows[1:])]
    if not columns:
        return ""
    widths = [max(len(row[i]) for row in str_rows) for i in columns]
    alignments = [align[min(i, len(align) - 1)] for i in columns]
    pad = " " * indent
    return "\n".join(
        (pad + "  ".join(f"{row[i]:{a}{w}}" for i, a, w in zip(columns, alignments, widths))).rstrip()
        for row in str_rows
    )


def print_table(rows: Sequence[Sequence[object]], *, align: str = "<", indent: int = 0,
                drop_empty: bool = False) -> None:
    """Print ``rows`` formatted with ``format_table``."""
    text = format_table(rows, align=align, indent=indent, drop_empty=drop_empty)
    if text:
        print(text)
