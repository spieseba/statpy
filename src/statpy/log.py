from collections.abc import Mapping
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
    print((indent if continuation else prefix) + s.replace("\n", "\n" + indent))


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


def print_fields(fields: Mapping[str, str]) -> None:
    """Print ``key  value`` lines with aligned values, followed by a blank line."""
    width = max(map(len, fields), default=0)
    for key, value in fields.items():
        print(f"{key:<{width}}  {value}")
    if fields:
        print()
