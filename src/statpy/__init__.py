import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

import jax

if "JAX_PLATFORMS" not in os.environ:
    jax.config.update("jax_platforms", "cpu")  # default to cpu unless JAX_PLATFORMS is set
jax.config.update('jax_enable_x64', True)  # enable 64-bit mode

import statpy.database
import statpy.log
import statpy.qcd
import statpy.simulation
import statpy.statistics
import statpy.variable
from statpy.variable import Layout, Variable


def _commit_hash() -> str | None:
    """Best-effort git commit hash of statpy (with ``-dirty`` for modified checkouts), or ``None``."""
    repo = Path(__file__).resolve().parents[2]
    if (repo / ".git").exists():
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, stderr=subprocess.DEVNULL)
            dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=repo, stderr=subprocess.DEVNULL) != 0
            return commit.decode().strip() + ("-dirty" if dirty else "")
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        direct_url = importlib.metadata.distribution("statpy").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if direct_url is None:
        return None
    return json.loads(direct_url).get("vcs_info", {}).get("commit_id")


__commit__ = _commit_hash()
