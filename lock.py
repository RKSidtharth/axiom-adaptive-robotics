from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

pins = {}


def pin(r):
    req = Requirement(r)
    if req.marker and not any(
        req.marker.evaluate({"extra": e}) for e in ("", "epath", "epy", "array_types")
    ):
        return
    name = canonicalize_name(req.name)
    if name in pins:
        return
    dist = distribution(name)
    assert dist.version in req.specifier, (req, dist.version)
    pins[name] = dist.version
    for dep in dist.requires or []:
        pin(dep)


for r in Path("deps.txt").read_text().splitlines():
    pin(r)
Path("requirements.lock").write_text(
    "--extra-index-url https://download.pytorch.org/whl/cpu\n"
    + "".join(f"{k}=={v}\n" for k, v in sorted(pins.items()))
)
