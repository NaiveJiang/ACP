"""Joint character-level clause and slot tagger for Chinese motion commands."""

import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import random
import re
import tempfile
import unicodedata

import torch
from torch import nn
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

from tools.seed_language_plan import number, POLITE, SEPARATOR, NUMBER
from tools.seed_nlu_data import ACTIONS, FIELDS, materialize

BASE = "uer/chinese_roberta_L-2_H-128"
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "logs/seed_nlu_001/model"
MAX_CHARS = 180


def vocabulary(kinds):
    return ["O"] + [prefix + k for k in kinds for prefix in ("B-", "I-")]


CLAUSES = vocabulary(ACTIONS)
SLOTS = vocabulary(FIELDS.values())


def quantity(text):
    if not re.fullmatch(NUMBER, text):
        raise ValueError(f"无法识别数量：{text}")
    return number(text)


def normalized_value(field, word):
    # A BIO boundary can extend over a clause delimiter; keep decimal points intact.
    word = unicodedata.normalize("NFKC", word).lower().strip(",;、。")
    if field == "angle_deg":
        if word in ("直角", "半圈"):
            return {"直角": 90, "半圈": 180}[word]
        if word[-1:] not in ("度", "°"):
            raise ValueError("请补充转角单位")
        value = quantity(word[:-1])
    elif field == "steps":
        if not word.endswith("步"):
            raise ValueError("请补充步数")
        value = quantity(word[:-1])
        if value != int(value):
            raise ValueError("步数需要是整数")
        value = int(value)
    else:
        half = word.endswith("秒半")
        raw = word[:-2] if half else word[:-1]
        if not (half or word.endswith(("秒", "s"))):
            raise ValueError("请补充时间单位")
        value = (0.5 if raw == "半" else quantity(raw)) + (0.5 if half else 0)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("参数必须为正数")
    return value


def gold_tags(row):
    outputs = [[0] * len(row["text"]) for _ in range(2)]

    def mark(target, vocab, kind, a, b):
        target[a:b] = [vocab.index("B-" + kind)] + [vocab.index("I-" + kind)] * (
            b - a - 1
        )

    for c in row["clauses"]:
        mark(outputs[0], CLAUSES, c["intent"], c["start"], c["end"])
        for k, a, b in c["slots"]:
            mark(outputs[1], SLOTS, k, a, b)
    return outputs


def spans(tags, vocab):
    result = []
    for i, tag in enumerate(tags):
        if tag == 0:
            continue
        prefix, kind = vocab[tag].split("-", 1)
        if prefix == "B" or not result or result[-1][0] != kind or result[-1][2] != i:
            result.append([kind, i, i + 1])
        else:
            result[-1][2] += 1
    return result


def frames(text, clause_tags, slot_tags):
    clauses = spans(clause_tags, CLAUSES)
    slots = spans(slot_tags, SLOTS)
    if not clauses:
        raise ValueError("没有识别到动作")
    result = []
    for intent, start, end in clauses:
        frame = {"intent": intent}
        for field, a, b in slots:
            if start <= a < b <= end:
                if field in frame:
                    raise ValueError("同一动作有多个相同参数")
                frame[field] = normalized_value(field, text[a:b])
        result.append(frame)
    if any(
        not any(a >= start and b <= end for _, start, end in clauses)
        for _, a, b in slots
    ):
        raise ValueError("无法判断参数属于哪个动作")
    return result


def execution(plan):
    result = []
    for f in plan:
        intent = f["intent"]
        args = {k: v for k, v in f.items() if k != "intent"}
        if intent == "unsupported":
            raise ValueError("这句话包含未支持或不明确的动作")
        if intent in ("return_run", "return_walk"):
            result.append({"action": "reversal"})
            intent = {"return_run": "run_forward", "return_walk": "walk_forward"}[
                intent
            ]
        if intent == "face_back":
            # The user specified a bearing only; right is the current player default.
            intent = "turn_right"
            args["angle_deg"] = 180
        intent = {"side_left": "sidestep_left", "side_right": "sidestep_right"}.get(
            intent, intent
        )
        if intent.startswith("turn_") and set(args) != {"angle_deg"}:
            raise ValueError("请写明转角")
        if not intent.startswith("turn_") and "angle_deg" in args:
            raise ValueError("角度与动作不匹配")
        result.append({"action": intent, **args})
    return result


class Tagger(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.clause = nn.Linear(encoder.config.hidden_size, len(CLAUSES))
        self.slot = nn.Linear(encoder.config.hidden_size, len(SLOTS))

    def forward(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.clause(hidden), self.slot(hidden)


def batch(rows, tok, device, labeled=True):
    ids = []
    targets = [[], []]
    length = max(len(r["text"]) for r in rows) + 2
    if length > MAX_CHARS + 2:
        raise ValueError("请把长指令拆成几条发送")
    for row in rows:
        # The checkpoint saw Chinese clause punctuation in its annotated corpus.
        # Canonicalize at tokenization for both training and inference, one token
        # per original character so the annotations retain their offsets.
        punct = {",": "，", ";": "；"}
        chars = [punct.get(ch, ch) for ch in row["text"].lower()]
        pad = length - len(chars) - 2
        ids.append(
            [tok.cls_token_id]
            + tok.convert_tokens_to_ids(chars)
            + [tok.sep_token_id]
            + [tok.pad_token_id] * pad
        )
        if labeled:
            for seq, out in zip(gold_tags(row), targets):
                out.append([-100] + seq + [-100] * (pad + 1))
    x = torch.tensor(ids, device=device)
    return (
        x,
        x.ne(tok.pad_token_id),
        [torch.tensor(t, device=device) for t in targets] if labeled else [],
    )


@torch.inference_mode()
def evaluate(net, tok, rows, device):
    net.eval()
    counts = Counter()
    mistakes = []
    for i in range(0, len(rows), 64):
        chunk = rows[i : i + 64]
        x, m, _ = batch(chunk, tok, device, False)
        predictions = [t.argmax(-1).tolist() for t in net(x, m)]
        for j, r in enumerate(chunk):
            text = r["text"]
            ct, st = [p[j][1 : len(text) + 1] for p in predictions]
            gt, gs = gold_tags(r)
            target = frames(text, gt, gs)
            try:
                pred = frames(text, ct, st)
            except (ValueError, IndexError):
                pred = []
            counts["exact"] += pred == target
            counts["intent"] += [p["intent"] for p in pred] == [
                p["intent"] for p in target
            ]
            found = set(tuple(v) for v in spans(st, SLOTS))
            gold = set(tuple(v) for v in spans(gs, SLOTS))
            counts["tp"] += len(found & gold)
            counts["fp"] += len(found - gold)
            counts["fn"] += len(gold - found)
            if pred != target and len(mistakes) < 25:
                mistakes.append(dict(text=text, expected=target, predicted=pred))
    return dict(
        examples=len(rows),
        plan_exact=counts["exact"] / len(rows),
        intent_sequence=counts["intent"] / len(rows),
        slot_span_f1=2
        * counts["tp"]
        / max(1, 2 * counts["tp"] + counts["fp"] + counts["fn"]),
        mistakes=mistakes,
    )


class Predictor:
    def __init__(self, folder):
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.net = Tagger(
            AutoModel.from_config(
                AutoConfig.from_pretrained(folder, local_files_only=True)
            )
        )
        self.net.load_state_dict(load_file(str(folder / "tagger.safetensors")))
        self.net.eval()

    @torch.inference_mode()
    def parse(self, text):
        text = "".join(unicodedata.normalize("NFKC", text).split())
        if not text:
            raise ValueError("请输入动作")
        x, m, _ = batch([{"text": text}], self.tok, "cpu", False)
        tags = []
        for logits in self.net(x, m):
            conf, ids = logits[0, 1:-1].softmax(-1).max(-1)
            if conf.min().item() < 0.55:
                raise ValueError("这条指令的动作或参数不够确定，请换一种说法")
            tags.append(ids.tolist())
        for kind, a, b in spans(tags[0], CLAUSES):
            if kind == "unsupported":
                raise ValueError(f"无法执行或需要澄清：{text[a:b]}")
        # Do not execute a partially understood utterance.
        for outside, group in itertools.groupby(
            enumerate(tags[0]), lambda v: v[1] == 0
        ):
            items = list(group)
            if outside:
                gap = text[items[0][0] : items[-1][0] + 1]
                if not SEPARATOR.fullmatch(gap) and not POLITE.fullmatch(gap):
                    raise ValueError(f"未理解这段话：{gap}")
        return execution(frames(text, *tags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL.parent)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--try-text", help="用已训练模型直接解析一句指令")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.try_text:
        try:
            print(
                json.dumps(
                    Predictor(args.out / "model").parse(args.try_text),
                    ensure_ascii=False,
                )
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    sets = {}
    for i, (split, size) in enumerate(
        [("train", 4800), ("validation", 400), ("test", 500)]
    ):
        path = out / (split + ".jsonl")
        if not path.exists():
            rows = materialize(split, size, args.seed + i)
            path.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            )
        sets[split] = [json.loads(line) for line in path.read_text().splitlines()]
    if args.prepare_only:
        return
    model = out / "model"
    if model.exists():
        parser.error(f"{model} 已存在，请指定新 --out")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.base)
    net = Tagger(AutoModel.from_pretrained(args.base)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    lossfn = nn.CrossEntropyLoss(ignore_index=-100)
    best = -1
    staging = Path(tempfile.mkdtemp(prefix=".training-", dir=out))
    for epoch in range(args.epochs):
        net.train()
        rng.shuffle(sets["train"])
        for i in range(0, len(sets["train"]), args.batch_size):
            x, m, targets = batch(sets["train"][i : i + args.batch_size], tok, device)
            opt.zero_grad()
            loss = sum(
                lossfn(logits.transpose(1, 2), y)
                for logits, y in zip(net(x, m), targets)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        scores = evaluate(net, tok, sets["validation"], device)
        print(
            epoch + 1, {k: v for k, v in scores.items() if k != "mistakes"}, flush=True
        )
        if scores["plan_exact"] > best:
            best = scores["plan_exact"]
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
                str(staging / "tagger.safetensors"),
            )
    net.load_state_dict(load_file(str(staging / "tagger.safetensors")))
    report = evaluate(net, tok, sets["test"], device)
    (out / "test_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    tok.save_pretrained(staging)
    net.encoder.config.save_pretrained(staging)
    staging.rename(model)
    print("test", {k: v for k, v in report.items() if k != "mistakes"}, model)


if __name__ == "__main__":
    main()
