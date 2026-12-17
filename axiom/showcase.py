"""Create an offline, scrubbable viewer of actual simulation runs."""

import json
from pathlib import Path

from .worlds import simulate


def export():
    root = Path(__file__).parent
    data = {}
    for name in [
        "space",
        "reach",
        "recover",
        "push",
        "avoid",
        "place",
        "mobile",
        "gait",
        "adaptive",
    ]:
        runs = list(
            simulate(
                name,
                7 if name == "adaptive" else 3,
                1000,
                "weak" if name == "recover" else "none",
                vision=name == "place",
                joint=3 if name == "adaptive" else 0,
            )
        )
        for row in runs:
            row.pop("attention", None)
        data[name] = runs
        print(name, len(runs), runs[-1]["result"], flush=True)
    html = (root / "studio.html").read_text()
    js = (root / "three.js").read_text().replace("</script>", r"<\/script>")
    # Import the local renderer via a blob so opening from disk needs no server.
    lib = (
        "const T=await import(URL.createObjectURL(new Blob(["
        + json.dumps(js)
        + '],{type:"text/javascript"})));'
    )
    html = html.replace("import * as T from '/three.js';", lib).replace(
        "const archive=null;", f"const archive={json.dumps(data)};"
    )
    html = html.replace("LIVE SIMULATION", "RECORDED TRIALS").replace(
        "Simulation studio", "Simulation recordings"
    )
    Path("reports/AXIOM-Replay.html").write_text(
        html + "\n<!--" + (root / "THREE-LICENSE.txt").read_text() + "-->"
    )


if __name__ == "__main__":
    export()
