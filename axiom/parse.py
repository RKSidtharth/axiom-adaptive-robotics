"""Metadata import for trusted local serial robot files."""

import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from .robot import Arm, graph, mj, np


def read(path: Path) -> list[dict]:
    path = Path(path)
    if path.suffix in [".yml", ".yaml"]:
        d = yaml.safe_load(path.read_text())
        series = d["lengths"]
        if set(d) - {"lengths", "payload"}:
            raise ValueError("unknown field")
        return graph(Arm(len(series), L=series, payload=d.get("payload", 0)).m)
    root = ET.parse(path).getroot()
    if root.tag == "mujoco":
        return graph(mj.MjModel.from_xml_path(str(path)))
    if root.tag != "robot":
        raise ValueError("expected URDF")
    links = {v.attrib["name"]: v for v in root.findall("link")}
    js = root.findall("joint")
    parents = {j.find("parent").attrib["link"]: j for j in js}
    children = {j.find("child").attrib["link"] for j in js}
    base = set(links) - children
    if (
        len(links) != len(js) + 1
        or not js
        or len(base) != 1
        or len(parents) != len(js)
        or len(children) != len(js)
    ):
        raise ValueError("serial chain required")
    p = base.pop()
    nodes = []
    for i in range(len(js)):
        if p not in parents:
            raise ValueError("disconnected")
        j = parents[p]
        if j.attrib["type"] != "revolute":
            raise ValueError("revolute only")
        p = j.find("child").attrib["link"]
        axis = np.array(j.find("axis").attrib["xyz"].split(), float)
        limit = j.find("limit").attrib
        lo, hi = float(limit["lower"]), float(limit["upper"])
        mass = links[p].find("inertial/mass")
        mass = None if mass is None else float(mass.attrib["value"])
        effort = float(limit["effort"]) if "effort" in limit else None
        if (
            axis.shape != (3,)
            or not np.isclose(np.linalg.norm(axis), 1)
            or not np.isfinite([lo, hi]).all()
            or lo >= hi
            or any(
                v is not None and (v <= 0 or not np.isfinite(v)) for v in [mass, effort]
            )
        ):
            raise ValueError("invalid joint")
        nodes.append(
            dict(
                id=i,
                parent=i - 1,
                axis=axis.tolist(),
                limits=[lo, hi],
                mass=mass,
                effort=None if effort is None else [-effort, effort],
                offset=None,
                inertia=None,
            )
        )
    return nodes
