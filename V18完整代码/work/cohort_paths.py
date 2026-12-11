import json
import os
from pathlib import Path
import time

ROOT = Path(r"E:\017graduate\TumorReading")
BASE = Path(os.environ.get("BENCHMARK_DATA", ROOT / "lung_model_benchmark"))
WEIGHTS = Path(os.environ.get("BENCHMARK_WEIGHTS", ROOT / "肺肿瘤模型权重"))


def cases(modality):
    attempted = set()
    while True:
        finished = "prep.finished" if modality == "ct" else "pet.finished"
        final_pass = not os.environ.get("BENCHMARK_WAIT") or (BASE / finished).exists()
        for case, inputs in available_cases(modality):
            if case not in attempted:
                attempted.add(case)
                yield case, inputs
        if final_pass:
            break
        time.sleep(5)


def available_cases(modality):
    for manifest in sorted((BASE / "images").glob("*/manifest.json")):
        info = json.loads(manifest.read_text(encoding="utf-8"))
        case = info["case"]
        if os.environ.get("BENCHMARK_ONLY", case) != case:
            continue

        def local(name):
            return str(manifest.parent / name.replace("\\", "/").rsplit("/", 1)[-1])

        if modality == "ct":
            index = len(info["groups"]) - 1
            yield f"{case}_ct{index}", [local(info["groups"][index]["ct"])]
        elif "petct" in info:
            paired = info["petct"]
            if "fdg" in paired["tracer"].lower() or "fluorodeoxyglucose" in paired["tracer"].lower():
                yield case, [local(paired["ct"]), local(paired["pet"])]
