"""Annotated Chinese motion commands; each split has separate paraphrase families."""

import random
import re

# Columns: intent, training expressions, validation expressions, blind test expressions.
ROWS = """
walk_forward|往前走;向前走;前进;朝正前方走;向前迈步;往前行进;向前走{d};朝前迈{s};前进{d};往前走{s}|向前行走;朝前走上{d};往前迈上{s}|朝面前走去;往前头走{d};向正前方迈出{s}
walk_backward|后退;往后走;倒着走;往后退;保持朝向后退;别转身，直接后退;倒着走{d};朝后退{s};面朝前方往后走{d}|向后倒着走;向后退上{d};倒退{s}|面朝前往后挪;不要掉头，往后退{d};往身后倒着迈{s}
run_forward|向前跑;跑起来;往前跑;向前奔跑;朝前小跑;往前跑{d};朝前方小跑{d}|向前跑起来;朝前跑上{d}|向正前方奔跑;往前头跑个{d}
turn_left|向左转{a};左转{a};往左拐{a};向左转身{a};朝左边转{a};左转;往左转|左拐{a};往左侧转身|朝左手边拐{a};把身体向左转
turn_right|向右转{a};右转{a};往右拐{a};向右转身{a};朝右边转{a};右转;往右转|右拐{a};往右侧转身|朝右手边拐{a};把身体向右转
face_back|向后转;转过身去;把身体转向后方;往后转身;面向后方;原地转个身面朝后面;转到背后那个方向|转身朝着身后;原地转向后面|把脸转到原来背对的方向;转过去面朝刚才的后方
reversal|折返;掉头;调头;运动中折回来;掉个头;跑动中折返|在行进中掉头;折回去|移动中调个头;在跑动中换到反方向
return_run|沿原路跑回去;沿着来路跑回来;跑着掉头沿原路返回;沿来路跑回去|顺原路跑回去|往来时的方向跑回去
return_walk|沿原路走回去;沿着来路走回来;沿来路走回去;掉头沿原路走回去|顺原路走回去|往来时的方向走回去
idle|停下;站住;站定;停下来;停止移动;别走了;别再跑了;停住别动|原地站住;停步|就站在这儿;别继续往前走了
side_left|向左侧移;往左横移;向左侧移{d}|朝左边平移{d}|保持朝向往左横着走{d}
side_right|向右侧移;往右横移;向右侧移{d}|朝右边平移{d}|保持朝向往右横着走{d}
unsupported|跳一下;蹲下;边走边转;边跑边左转;往左还是往右;不要转身;不要走;往后看一眼;和我打个招呼|一边跑一边右转;别向后转;跳起来|跑的同时向左拐;不要掉头;看看后面的人;坐到椅子上
""".strip()
ACTIONS = [line.split("|")[0] for line in ROWS.splitlines()]
FIELDS = {"a": "angle_deg", "d": "duration_s", "s": "steps"}
VALUES = {
    "a": ["30度", "45°", "两百度", "九十度", "直角", "半圈", "180度"],
    "d": ["2秒", "两秒半", "5s", "三秒", "0.5秒", "半秒", "1秒"],
    "s": ["一步", "两步", "3步", "五步"],
}
EXTRA = {"a": ["73度", "135°"], "d": ["2.5秒", "四秒半"], "s": ["四步", "7步"]}


def materialize(split, count, seed):
    rng = random.Random(seed)
    col = {"train": 1, "validation": 2, "test": 3}[split]
    rows = [line.split("|") for line in ROWS.splitlines()]

    def clause(row, template):
        text = ""
        slots = []
        for piece in re.split(r"(\{[ads]\})", template):
            if piece.startswith("{"):
                k = piece[1]
                word = rng.choice(
                    VALUES[k] if split == "train" else VALUES[k] + EXTRA[k]
                )
                slots.append([FIELDS[k], len(text), len(text) + len(word)])
                text += word
            else:
                text += piece
        return text, slots, row[0]

    # Always cover every authored expression, including short rare examples.
    singles = [(row, t) for row in rows for t in row[col].split(";")]
    result = []
    for i in range(count):
        if i < len(singles):
            chosen = [singles[i]]
        else:
            chosen = []
            for _ in range(rng.choice([1, 2, 2, 3])):
                row = rng.choice(rows)
                chosen.append((row, rng.choice(row[col].split(";"))))
        text = rng.choice(["", "请", "麻烦你", "让小人"]) if i >= len(singles) else ""
        clauses = []
        for row, t in chosen:
            if clauses:
                text += rng.choice(["，然后", "再", "接着", "，", "然后再"])
            start = len(text)
            part, slots, action = clause(row, t)
            text += part
            clauses.append(
                dict(
                    intent=action,
                    start=start,
                    end=len(text),
                    slots=[[k, a + start, b + start] for k, a, b in slots],
                )
            )
        result.append(dict(text=text, clauses=clauses))
    return result
