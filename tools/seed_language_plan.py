"""Parse ordered Chinese locomotion instructions and retrieve SEED temporal events."""
import argparse
import heapq
import json
import re
import unicodedata
from pathlib import Path

NUMBER = r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+)"
ACTIONS = {
    "reversal": r"(?:折返|掉头|调头)",
    "walk_forward": r"(?:向前|往前|朝前)(?:走路|走|迈步|迈)?|前进",
    "run_forward": r"(?:(?:向前|往前|朝前)(?:方)?\s*)?(?:奔跑|跑步|跑跑|跑)(?:起来)?",
    "turn_left": r"(?:向左|往左|左)(?:转身|转)",
    "turn_right": r"(?:向右|往右|右)(?:转身|转)",
    "sidestep_left": r"(?:向左|往左|左)(?:侧移|横移|平移)",
    "sidestep_right": r"(?:向右|往右|右)(?:侧移|横移|平移)",
    "walk_backward": r"(?:向后|往后)(?:再)?(?:退|走)|后退|倒退",
    "idle": r"停下来|停下|停止|站定|站住|站立",
}
# Match the entire utterance so an unsupported clause cannot silently disappear.
CLAUSE = re.compile(
    "(?:" + "|".join(f"(?P<{k}>{v})" for k, v in ACTIONS.items() if k != "walk_forward")
    + f"|(?P<walk_forward>{ACTIONS['walk_forward']}))"
    + rf"(?:\s*(?P<num>{NUMBER})\s*(?P<unit>秒钟|秒|s|度|°|步))?", re.I
)
SEPARATOR = re.compile(r"(?:[\s,，、。；;]+|接下来|接着|然后|最后|首先|先|再)+")
EVENT_TERMS = {
    "reversal": r"\b(?:turn(?:s|ed|ing)?|pivot(?:s|ed|ing)?|revers(?:es?|ing)|opposite direction)\b",
    "walk_forward": r"\bwalk(?:s|ing|ed)?\b",
    "run_forward": r"\b(?:run(?:s|ning)?|jog(?:s|ging)?|sprint(?:s|ing)?)\b",
    "walk_backward": r"\b(?:walk(?:s|ing)?|step(?:s|ping)?)\b",
    "turn_left": r"\b(?:turn(?:s|ing|ed)?|pivot(?:s|ing|ed)?|rotat(?:e|es|ing))\b",
    "turn_right": r"\b(?:turn(?:s|ing|ed)?|pivot(?:s|ing|ed)?|rotat(?:e|es|ing))\b",
    "sidestep_left": r"\b(?:sidestep(?:s|ping)?|step(?:s|ping)?|shuffl(?:e|es|ing))\b",
    "sidestep_right": r"\b(?:sidestep(?:s|ping)?|step(?:s|ping)?|shuffl(?:e|es|ing))\b",
    "idle": r"\b(?:stand(?:s|ing)? (?:still|idle|quietly)|stationary|at rest|idle stance)\b",
}


def number(value):
    if value[0].isdigit():
        return float(value)
    total = digit = 0
    for char in value.replace("两", "二"):
        if char in "十百":
            total += (digit or 1) * {"十": 10, "百": 100}[char]
            digit = 0
        else:
            digit = "零一二三四五六七八九".index(char)
    return total + digit


# A facing goal is relative to the body at command onset. Keep the optional
# turn side separate from the requested final bearing.
REAR = r"(?:正?后方|正?后面|身后|后边|背后|后)"
FACE_BACK = re.compile(
    rf"(?:原地)?(?:把身子|把身体)?(?:"
    rf"(?:往|朝|向){REAR}转(?:过去|过来|身)?|"
    rf"(?:向|往|朝)?(?P<side>[左右])转(?:身)?(?:到|向|朝向|面对|面向){REAR}|"
    rf"(?:转过身(?:去|来)?|转身|转过去|转过来|转)(?:朝向|面朝|面对|面向|到|向){REAR}|"
    rf"(?:面向|面朝|面对|朝向){REAR}|(?:向|往|朝)?(?P<half>[左右])转半圈|转半圈)"
)
RETURN_TRAVEL = re.compile(r"(?:沿(?:着)?(?:原路|来路)|按原路)(?P<gait>走|跑)回(?:来|去)")
POLITE = re.compile(r"^(?:请(?:你)?|麻烦(?:你)?|帮我|让(?:机器人|小人))+")


def parse(text):
    text = unicodedata.normalize("NFKC", text).strip()
    text = POLITE.sub("", text).strip()
    pos, stages = 0, []
    while pos < len(text):
        separator = SEPARATOR.match(text, pos)
        if separator:
            pos = separator.end()
            continue
        facing = FACE_BACK.match(text, pos)
        if facing:
            side = facing["side"] or facing["half"]
            stages.append({"action": "turn_left" if side == "左" else "turn_right", "angle_deg": 180})
            pos = facing.end()
            continue
        returning = RETURN_TRAVEL.match(text, pos)
        if returning:
            stages.extend([{"action":"reversal"}, {"action":"run_forward" if returning["gait"]=="跑" else "walk_forward"}])
            pos = returning.end()
            continue
        match = CLAUSE.match(text, pos)
        if not match:
            raise ValueError(f"未识别的指令片段：{text[pos:]}")
        action = next(key for key in ACTIONS if match[key])
        stage = {"action": action}
        if match["unit"]:
            unit = match["unit"].lower()
            field = {"步": "steps", "度": "angle_deg", "°": "angle_deg"}.get(unit, "duration_s")
            value = number(match["num"])
            if value <= 0 or (field == "steps" and int(value) != value):
                raise ValueError(f"无效数量：{match[0]}")
            if field == "angle_deg" and not action.startswith("turn_"):
                raise ValueError(f"动作与角度不匹配：{match[0]}")
            stage[field] = value
        stages.append(stage)
        pos = match.end()
    if not stages:
        raise ValueError("请输入动作")
    return stages


def score_event(action, description):
    text = description.lower()
    if not re.search(EVENT_TERMS[action], text):
        return 0
    if action == "reversal":
        return 3 if re.search(r"around|opposite direction|back(?:ward)?|180|one hundred", text) else 1
    if action.endswith(("left", "right")):
        side = action.rsplit("_", 1)[1]
        # 'right foot' alone is not a rightward command.
        return 2 if re.search(rf"\b{side}\b(?! (?:foot|leg|arm|hand|shoulder)\b)", text) else 0
    backward = bool(re.search(r"\bback(?:wards?)?\b", text))
    if action == "walk_backward":
        return 2 if backward else 0
    if action.endswith("forward"):
        if backward or re.search(r"\b(?:sideways|laterally|sidesteps?)\b", text):
            return 0
        return 2 if re.search(r"\b(?:forward[s]?|ahead)\b", text) else 1
    return 2


def retrieve(stages, labels, limit):
    heaps = {stage["action"]: [] for stage in stages}
    with labels.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            for event in record["events"]:
                start, end = event["start_time"], event["end_time"]
                if not 0 <= start < end:
                    continue
                description = event["description"]
                for action, heap in heaps.items():
                    score = score_event(action, description)
                    if score:
                        item = (score, end-start, record["filename"], start, end, description)
                        heapq.heappush(heap, item)
                        if len(heap) > limit:
                            heapq.heappop(heap)
    for stage in stages:
        stage["candidates"] = [
            dict(filename=name, start_s=start, end_s=end, description=desc)
            for _, _, name, start, end, desc in sorted(heaps[stage["action"]], reverse=True)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction")
    parser.add_argument("--labels", type=Path, help="SEED temporal labels JSONL")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    try:
        if args.top_k < 1:
            raise ValueError("--top-k must be positive")
        stages = parse(args.instruction)
        if args.labels:
            retrieve(stages, args.labels, args.top_k)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(stages, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
