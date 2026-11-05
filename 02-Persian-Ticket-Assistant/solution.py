from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "gemma3:4b"

CATEGORIES = {
    "billing": "مالی",
    "technical": "فنی",
    "account": "حساب کاربری",
    "general": "عمومی",
}

BASE_RULES = {
    "billing": {
        "پرداخت": 4, "تراکنش": 4, "کارت بانکی": 4, "درگاه": 3,
        "فاکتور": 2, "صورتحساب": 3, "بازپرداخت": 4, "استرداد وجه": 4,
        "برگشت وجه": 4, "مبلغ": 2, "دوبار کسر": 5, "کسر شده": 3,
        "پول": 2, "وجه": 2,
    },
    "technical": {
        "خطا": 3, "ارور": 3, "باز نمی شود": 4, "باز نمیشه": 4,
        "کار نمی کند": 4, "کار نمیکند": 4, "قطع شده": 5,
        "خراب": 3, "باگ": 3, "مشکل فنی": 4, "صفحه سفید": 4,
        "لود نمی شود": 4, "لود نمیشه": 4, "کند": 2, "نصب": 2,
        "آپدیت": 2,
    },
    "account": {
        "رمز عبور": 5, "رمز": 2, "پسورد": 3, "ورود": 3, "لاگین": 3,
        "وارد نمی شوم": 5, "وارد نمیشوم": 5, "حساب": 3, "اکانت": 3,
        "قفل شده": 5, "ثبت نام": 3, "ثبتنام": 3, "شماره موبایل": 3,
        "تغییر ایمیل": 3, "تغییر رمز": 4, "کد تایید": 3,
    },
}

URGENCY_RULES = {
    "high": {
        "فوری": 3, "ضروری": 2, "مهم": 3, "همین الان": 3,
        "سریع بررسی کنید": 2, "قطع شده": 3, "دوبار کسر": 3,
        "قفل شده": 2,
    },
    "medium": {
        "لطفا سریع": 1, "تاخیر": 1, "ناموفق": 1, "خطا": 1,
        "مشکل": 1, "کار نمی کند": 1, "کار نمیکند": 1, "نمی توانم": 1,
    },
}

CSV_FIELDS = [
    "id", "customer", "category", "urgency", "summary", "action",
    "confidence", "category_scores", "matched_rules",
    "ollama_category", "ollama_urgency", "ollama_summary",
    "ollama_action", "ollama_error", "agreement",
]


def normalize(text: Any) -> str:
    value = "" if text is None else str(text)
    replacements = {
        "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه",
        "ؤ": "و", "إ": "ا", "أ": "ا", "ٱ": "ا", "ـ": "",
        "\u200c": " ", "\u200f": " ", "\u200e": " ",
        "\r": " ", "\n": " ", "\t": " ",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    value = value.replace("،", " ").replace("؛", " ").replace("؟", " ")
    return re.sub(r"\s+", " ", value).strip().lower()


def has_phrase(text: str, phrase: str) -> bool:
    escaped = re.escape(phrase)
    pattern = rf"(?<![\wآ-ی]){escaped}(?![\wآ-ی])"
    return re.search(pattern, text) is not None


def load_learned_rules(path: str | Path = "learned_keywords.json") -> Dict[str, Dict[str, int]]:
    result = {category: dict(rules) for category, rules in BASE_RULES.items()}
    path = Path(path)
    if not path.exists():
        return result

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for category, phrases in data.items():
            if category not in result or not isinstance(phrases, dict):
                continue
            for phrase, weight in phrases.items():
                try:
                    result[category][normalize(phrase)] = max(1, min(10, int(weight)))
                except (TypeError, ValueError):
                    continue
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: could not read learned keywords file: {exc}", file=sys.stderr)
    return result


def classify_baseline(ticket: Dict[str, Any], rules: Dict[str, Dict[str, int]] | None = None) -> Dict[str, Any]:
    rules = rules or load_learned_rules()
    text = normalize(ticket.get("text", ""))

    scores = {category: 0 for category in CATEGORIES if category != "general"}
    matched = []

    for category, phrases in rules.items():
        for phrase, weight in phrases.items():
            phrase = normalize(phrase)
            if phrase and has_phrase(text, phrase):
                scores[category] += weight
                matched.append(f"{phrase} ({category}, +{weight})")

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ordered or ordered[0][1] == 0:
        category = "general"
        confidence = 0.25
    elif len(ordered) > 1 and ordered[0][1] == ordered[1][1]:
        category = "general"
        confidence = 0.40
    else:
        category = ordered[0][0]
        total = sum(scores.values())
        second = ordered[1][1] if len(ordered) > 1 else 0
        confidence = round(0.55 * ordered[0][1] / total + 0.45 * (ordered[0][1] - second) / ordered[0][1], 2)

    high_score = sum(
        weight for phrase, weight in URGENCY_RULES["high"].items()
        if has_phrase(text, normalize(phrase))
    )
    medium_score = sum(
        weight for phrase, weight in URGENCY_RULES["medium"].items()
        if has_phrase(text, normalize(phrase))
    )

    urgency = "high" if high_score >= 2 else "medium" if high_score + medium_score else "low"
    words = re.sub(r"[^\wآ-ی\s]", " ", text).split()
    summary = " ".join(words[:12]) or "بدون متن"

    actions = {
        "billing": "ارجاع به صف مالی برای بررسی تراکنش",
        "technical": "ارجاع به صف فنی برای بررسی مشکل",
        "account": "ارجاع به صف حساب کاربری برای بازیابی دسترسی",
        "general": "بررسی اولیه توسط پشتیبانی و درخواست جزئیات در صورت نیاز",
    }
    action = actions[category]
    if urgency == "high":
        action = "رسیدگی فوری؛ " + action

    return {
        "id": str(ticket.get("id", "")),
        "customer": str(ticket.get("customer", "")),
        "category": category,
        "urgency": urgency,
        "summary": summary,
        "action": action,
        "confidence": confidence,
        "category_scores": json.dumps(scores, ensure_ascii=False),
        "matched_rules": ", ".join(matched),
    }


def call_ollama(text: str, model: str = DEFAULT_MODEL, timeout: int = 90) -> Dict[str, str]:
    prompt = f"""متن زیر یک تیکت پشتیبانی فروشگاه اینترنتی است.
فقط یک شیء JSON معتبر با کلیدهای category, urgency, summary, action برگردان.
category فقط یکی از billing, technical, account, general باشد.
urgency فقط یکی از low, medium, high باشد.
summary حداکثر ۱۲ واژه فارسی باشد.
هیچ متن دیگری بیرون JSON ننویس.

متن تیکت:
{ text }
"""
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0},
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    result = json.loads(payload["message"]["content"])

    category = result.get("category", "general")
    urgency = result.get("urgency", "low")
    if category not in CATEGORIES:
        category = "general"
    if urgency not in {"low", "medium", "high"}:
        urgency = "low"

    summary_words = str(result.get("summary", "")).split()
    return {
        "category": category,
        "urgency": urgency,
        "summary": " ".join(summary_words[:12]),
        "action": str(result.get("action", "")),
    }


def process_ticket(
    ticket: Dict[str, Any],
    compare_ollama: bool = False,
    model: str = DEFAULT_MODEL,
    learned_rules: Dict[str, Dict[str, int]] | None = None,
) -> Dict[str, Any]:
    result = classify_baseline(ticket, learned_rules)
    result.update({
        "ollama_category": "",
        "ollama_urgency": "",
        "ollama_summary": "",
        "ollama_action": "",
        "ollama_error": "",
        "agreement": "",
    })

    if compare_ollama:
        try:
            llm = call_ollama(str(ticket.get("text", "")), model=model)
            result.update({
                "ollama_category": llm["category"],
                "ollama_urgency": llm["urgency"],
                "ollama_summary": llm["summary"],
                "ollama_action": llm["action"],
                "agreement": str(
                    result["category"] == llm["category"]
                    and result["urgency"] == llm["urgency"]
                ),
            })
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
            result["ollama_error"] = str(exc)

    return result


def read_jsonl(path: str | Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig") as file:
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("each line must be a JSON object")
                yield item
            except (json.JSONDecodeError, ValueError) as exc:
                print(f"Warning: skipped line {line_no}: {exc}", file=sys.stderr)


def write_csv(rows: List[Dict[str, Any]], output: str | Path) -> None:
    with Path(output).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_operator_correction(text: str, corrected_category: str, path: str | Path = "corrections.jsonl",) -> None:
    if corrected_category not in CATEGORIES:
        raise ValueError("invalid category")
    record = {
        "text": text,
        "normalized_text": normalize(text),
        "corrected_category": corrected_category,
    }
    with Path(path).open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def learn_keywords(corrections_path: str | Path = "corrections.jsonl", output_path: str | Path = "learned_keywords.json", min_frequency: int = 2,) -> Dict[str, Dict[str, int]]:
    """Simple keyword learning from frequent phrases in operator corrections."""
    base = {category: dict(rules) for category, rules in BASE_RULES.items()}
    counts: Dict[Tuple[str, str], int] = {}

    path = Path(corrections_path)
    if not path.exists():
        Path(output_path).write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
        return base

    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
            category = record["corrected_category"]
            text = normalize(record["normalized_text"])
            if category not in base:
                continue

            tokens = text.split()
            candidates = set(tokens)
            candidates.update(" ".join(tokens[i:i + n]) for n in (2, 3) for i in range(len(tokens) - n + 1))

            for phrase in candidates:
                if len(phrase) < 3 or phrase in base[category]:
                    continue
                counts[(category, phrase)] = counts.get((category, phrase), 0) + 1
        except (json.JSONDecodeError, KeyError, TypeError):
            print(f"Warning: invalid correction on line {line_no} ignored.", file=sys.stderr)

    for (category, phrase), count in counts.items():
        if count >= min_frequency:
            base[category][phrase] = min(5, 1 + count)

    Path(output_path).write_text(
        json.dumps(base, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--output", default="report.csv")
    parser.add_argument("--text")
    parser.add_argument("--ollama", action="store_true", help="Compare with Ollama")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--learn", action="store_true", help="Learn keywords from corrections.jsonl")
    parser.add_argument("--correct-text")
    parser.add_argument("--correct-category", choices=list(CATEGORIES))
    args = parser.parse_args()

    if args.learn:
        learned = learn_keywords()
        print("Keywords saved to learned_keywords.json.")
        return

    if args.correct_text is not None:
        if not args.correct_category:
            parser.error("--correct-category is required to record an operator correction")
        save_operator_correction(args.correct_text, args.correct_category)
        print("Operator correction saved to corrections.jsonl.")
        return

    learned_rules = load_learned_rules()

    if args.text is not None:
        ticket = {"id": "CLI-1", "customer": "", "text": args.text}
        result = process_ticket(ticket, args.ollama, args.model, learned_rules)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.input:
        try:
            tickets = list(read_jsonl(args.input))
        except FileNotFoundError:
            print(f"Input file not found: {args.input}", file=sys.stderr)
            return
    else:
        tickets = [
            {"id": "T-101", "customer": "سارا", "text": "پرداخت انجام شد اما سفارش ثبت نشده، فوری بررسی کنید"},
            {"id": "T-102", "customer": "رضا", "text": "رمز عبورم کار نمی‌کند و حسابم قفل شده"},
            {"id": "T-103", "customer": "مینا", "text": "اپلیکیشن باز نمی‌شود و صفحه سفید نمایش می‌دهد"},
            {"id": "T-104", "customer": "علی", "text": "سلام، درباره سفارش قبلی سوال داشتم"},
        ]

    rows = [process_ticket(ticket, args.ollama, args.model, learned_rules) for ticket in tickets]
    write_csv(rows, args.output)
    print(f"Saved {len(rows)} tickets to {args.output}.")


if __name__ == "__main__":
    main()