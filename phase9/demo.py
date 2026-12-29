"""Build or load six physical histories. No predictions are substituted."""
import json
from pathlib import Path
import numpy as np
from .engine import Engine, p, UNITS

INDEX = Path("phase9/evidence/demo.json")
FOLDER = Path("demo")
DATES = {"F1":["2024-01-14","2024-04-21"],"F2":["2024-05-26","2024-08-24"],
         "F3":["2024-08-31","2024-10-23"]}


def history(engine,day):
    path = FOLDER/(day+".npy")
    if day not in DATES[engine.fold] or p.digest(path)!=json.loads(INDEX.read_text())[day]:
        raise ValueError("Unexpected demo fixture")
    return dict(x=np.load(path,allow_pickle=False),nodes=engine.nodes.copy(),units=UNITS,
                dates=np.datetime64(day)+np.arange(-6,1)[None],features=engine.features)


def build(folder):
    folder.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for fold,days in DATES.items():
        engine = Engine(fold,"cpu")
        for day in days:
            x = engine.historical([day])["x"]
            path = folder/(day+".npy")
            np.save(path,x)
            hashes[day] = p.digest(path)
    if INDEX.exists() and hashes!=json.loads(INDEX.read_text()):
        raise ValueError("Demo histories changed")
    INDEX.write_text(json.dumps(hashes,indent=2)+"\n")


if __name__=="__main__":
    build(Path("phase9/.handoff/demo"))
