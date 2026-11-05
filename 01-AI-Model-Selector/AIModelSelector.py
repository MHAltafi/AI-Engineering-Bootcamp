import argparse
import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

TASKS = ("summary", "qa", "content", "coding")
DEFAULT_CATALOG_PATH = Path(__file__).resolve().with_name("models.json")


@dataclass
class Model:
    name: str
    provider: str
    local: bool
    ram_gb: float | None
    context_tokens: int | None
    input_price: float
    output_price: float
    task_scores: dict[str, int]
    latency_seconds: float | None
    energy_wh: float | None
    strengths: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    installed: bool = False


@dataclass
class Result:
    model: Model
    monthly_cost: float
    score: float
    reasons: list[str]
    limitations: list[str]


def _catalog_error(path, detail):
    raise ValueError(f"Invalid model catalog '{path}': {detail}")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _optional_nonnegative_number(value, label, path):
    if value is None:
        return None
    if not _is_number(value) or value < 0:
        _catalog_error(path, f"'{label}' must be a finite non-negative number or null.")
    return float(value)


def load_catalog(catalog_path=DEFAULT_CATALOG_PATH):
    """Load and validate catalog schema version 1 from JSON."""
    path = Path(catalog_path).expanduser()
    try:
        with path.open("r", encoding="utf-8") as catalog_file:
            data = json.load(catalog_file)
    except FileNotFoundError:
        raise ValueError(f"Model catalog not found: '{path}'. Provide --catalog or restore models.json.") from None
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read model catalog '{path}': {error}") from error

    if not isinstance(data, dict):
        _catalog_error(path, "top level must be a JSON object.")
    if data.get("schema_version") != 1:
        _catalog_error(path, "'schema_version' must be 1.")
    entries = data.get("models")
    if not isinstance(entries, list) or not entries:
        _catalog_error(path, "'models' must be a non-empty array.")

    models = []
    seen_names = set()
    required = ("name", "provider", "local", "ram_gb", "context_tokens", "input_price",
                "output_price", "task_scores", "latency_seconds", "energy_wh", "strengths", "limitations")
    for index, item in enumerate(entries):
        prefix = f"models[{index}]"
        if not isinstance(item, dict):
            _catalog_error(path, f"{prefix} must be an object.")
        missing = [key for key in required if key not in item]
        if missing:
            _catalog_error(path, f"{prefix} is missing required field(s): {', '.join(missing)}.")
        for key in ("name", "provider"):
            if not isinstance(item[key], str) or not item[key].strip():
                _catalog_error(path, f"{prefix}.{key} must be a non-empty string.")
        name = item["name"].strip()
        if name in seen_names:
            _catalog_error(path, f"duplicate model name '{name}'.")
        seen_names.add(name)
        if not isinstance(item["local"], bool):
            _catalog_error(path, f"{prefix}.local must be true or false.")

        ram = _optional_nonnegative_number(item["ram_gb"], f"{prefix}.ram_gb", path)
        context = item["context_tokens"]
        if context is not None and (not isinstance(context, int) or isinstance(context, bool) or context < 0):
            _catalog_error(path, f"{prefix}.context_tokens must be a non-negative integer or null.")
        prices = {}
        for key in ("input_price", "output_price"):
            value = item[key]
            if not _is_number(value) or value < 0:
                _catalog_error(path, f"{prefix}.{key} must be a finite non-negative number.")
            prices[key] = float(value)
        scores = item["task_scores"]
        if not isinstance(scores, dict):
            _catalog_error(path, f"{prefix}.task_scores must be an object.")
        for task, value in scores.items():
            if task not in TASKS or not isinstance(value, int) or isinstance(value, bool) or value < 0:
                _catalog_error(path, f"{prefix}.task_scores must contain known tasks with non-negative integer scores.")
        for key in ("strengths", "limitations"):
            if not isinstance(item[key], list) or any(not isinstance(text, str) for text in item[key]):
                _catalog_error(path, f"{prefix}.{key} must be an array of strings.")
        latency = _optional_nonnegative_number(item["latency_seconds"], f"{prefix}.latency_seconds", path)
        energy = _optional_nonnegative_number(item["energy_wh"], f"{prefix}.energy_wh", path)
        models.append(Model(
            name=name, provider=item["provider"].strip(), local=item["local"], ram_gb=ram,
            context_tokens=context, input_price=prices["input_price"], output_price=prices["output_price"],
            task_scores=dict(scores), latency_seconds=latency, energy_wh=energy,
            strengths=list(item["strengths"]), limitations=list(item["limitations"]),
        ))
    return models


def non_negative_int(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Value must be a whole number.")
    if number < 0:
        raise argparse.ArgumentTypeError("Value must be zero or greater.")
    return number


def non_negative_float(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Value must be a number.")
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Value must be finite and zero or greater.")
    return number


def parse_arguments():
    parser = argparse.ArgumentParser(description="AI model selector and monthly cost estimator")
    parser.add_argument("--task", choices=TASKS, default="summary")
    parser.add_argument("--privacy", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--ram", type=non_negative_float, default=16, help="Available RAM in GB")
    parser.add_argument("--requests", type=non_negative_int, default=1000, help="Monthly request count")
    parser.add_argument("--input-tokens", type=non_negative_int, default=1200, help="Average input tokens per request")
    parser.add_argument("--output-tokens", type=non_negative_int, default=300, help="Average output tokens per request")
    parser.add_argument("--budget", type=non_negative_float, default=50, help="Monthly budget in USD")
    parser.add_argument("--check-ollama", action="store_true", help="Check locally installed Ollama models")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG_PATH), help="Path to the model catalog JSON (default: bundled models.json)")
    parser.add_argument("--report", default="model_report.md", help="Markdown report output path (default: model_report.md)")
    parser.add_argument("--latency-weight", type=non_negative_float, default=10.0, help="Score penalty weight for latency relative to its target")
    parser.add_argument("--energy-weight", type=non_negative_float, default=10.0, help="Score penalty weight for energy relative to its target")
    parser.add_argument("--latency-target-seconds", type=non_negative_float, default=5.0, help="Target response latency per request in seconds")
    parser.add_argument("--energy-target-wh", type=non_negative_float, default=1.0, help="Target energy per request in Wh")
    parser.add_argument("--unknown-metric-penalty", type=non_negative_float, default=5.0, help="Penalty for each missing latency or energy estimate")
    return parser.parse_args()


def check_ollama():
    request = urllib.request.Request("http://localhost:11434/api/tags", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            data = json.loads(response.read().decode("utf-8"))
        if not isinstance(data, dict):
            return None, "Ollama returned an unexpected response."
        items = data.get("models")
        if not isinstance(items, list):
            return None, "Ollama returned an invalid model list."
        names = []
        for item in items:
            if not isinstance(item, dict):
                return None, "Ollama returned an invalid model entry."
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                return None, "Ollama returned an invalid model name."
            names.append(name)
        return sorted(set(names)), ""
    except (urllib.error.URLError, OSError, TimeoutError, UnicodeError, ValueError) as error:
        return None, f"Could not read Ollama models: {error}"


def update_local_models(models, installed_names):
    installed = set(installed_names)
    known_local_names = set()
    for model in models:
        if model.local:
            model.installed = model.name in installed
            known_local_names.add(model.name)
    for name in installed_names:
        if name in known_local_names:
            continue
        models.append(Model(
            name=name, provider="Ollama", local=True, ram_gb=None, context_tokens=None,
            input_price=0, output_price=0, task_scores={}, latency_seconds=None, energy_wh=None,
            strengths=["Local inference keeps prompts on this machine", "No API token charges"],
            limitations=["Task suitability has not been evaluated", "Hardware and electricity costs are excluded"],
            installed=True,
        ))


def calculate_cost(model, monthly_input, monthly_output):
    if model.local:
        return 0.0
    return monthly_input / 1_000_000 * model.input_price + monthly_output / 1_000_000 * model.output_price


def evaluate_model(model, args, monthly_cost, ollama_checked):
    score = 50.0
    reasons = list(model.strengths)
    limitations = list(model.limitations)
    task_score = model.task_scores.get(args.task)
    if task_score is None:
        score -= 10
        limitations.append("Task suitability is unknown: -10 points")
    else:
        score += task_score
        reasons.append(f"Sample suitability score for {args.task}: +{task_score} points")

    local_privacy_scores = {"low": 0, "medium": 15, "high": 40}
    cloud_privacy_scores = {"low": 0, "medium": -5, "high": -30}
    privacy_score = (local_privacy_scores if model.local else cloud_privacy_scores)[args.privacy]
    score += privacy_score
    privacy_reason = f"Privacy adjustment for {args.privacy}: {privacy_score:+d} points"
    (reasons if privacy_score >= 0 else limitations).append(privacy_reason)

    if model.local:
        if model.ram_gb is None:
            score -= 15
            limitations.append("RAM requirement is unknown: -15 points")
        elif args.ram < model.ram_gb:
            score -= 50
            limitations.append(f"Insufficient RAM: {args.ram:g} GB available, about {model.ram_gb:g} GB required: -50 points")
        else:
            score += 10
            reasons.append("Enough RAM for the sample requirement: +10 points")
        if ollama_checked:
            if model.installed:
                score += 5
                reasons.append("Installed in Ollama: +5 points")
            else:
                limitations.append("Not installed in Ollama; download is required")

    needed_context = args.input_tokens + args.output_tokens
    if model.context_tokens is None:
        score -= 15
        limitations.append("Context window is unknown: -15 points")
    elif needed_context > model.context_tokens:
        score -= 45
        limitations.append(f"Insufficient context: {needed_context:,} tokens needed, {model.context_tokens:,} available: -45 points")
    else:
        score += 10
        reasons.append("Enough context for input and output: +10 points")

    if monthly_cost <= args.budget:
        score += 15
        reasons.append("Estimated token cost is within budget: +15 points")
    else:
        score -= 35
        limitations.append(f"Estimated token cost exceeds budget by ${monthly_cost - args.budget:.4f}: -35 points")

    for label, estimate, weight, target, unit in (
        ("Response latency", model.latency_seconds, args.latency_weight, args.latency_target_seconds, "seconds/request"),
        ("Energy consumption", model.energy_wh, args.energy_weight, args.energy_target_wh, "Wh/request"),
    ):
        if estimate is None:
            score -= args.unknown_metric_penalty
            limitations.append(f"{label} estimate unknown: -{args.unknown_metric_penalty:g} points (unknown-metric penalty)")
        elif target == 0:
            # A zero target is a strict preference for zero; no division is needed.
            penalty = 0.0 if estimate == 0 else weight
            score -= penalty
            (reasons if penalty == 0 else limitations).append(
                f"{label}: {estimate:g} {unit}; target is 0; adjustment { -penalty:+.2f} points"
            )
        else:
            ratio = estimate / target
            penalty = weight * ratio
            score -= penalty
            (reasons if penalty == 0 else limitations).append(
                f"{label}: {estimate:g} {unit} vs target {target:g}; weight {weight:g}; "
                f"adjustment {-penalty:+.2f} points ({ratio:.2f}x target)"
            )

    return Result(model, monthly_cost, score, reasons, limitations)


def _report_text(args, results, monthly_input, monthly_output):
    lines = [
        "# AI Model Selection Report", "", "Prices, specifications, task scores, latency, and energy are editable sample estimates.",
        "Base score: 50. Ranking uses the adjustments listed below.", "",
        "## Inputs", "", f"- Task: {args.task}", f"- Privacy: {args.privacy}",
        f"- Available RAM: {args.ram:g} GB", f"- Monthly requests: {args.requests:,}",
        f"- Monthly budget: ${args.budget:.2f}", f"- Monthly input tokens: {monthly_input:,}",
        f"- Monthly output tokens: {monthly_output:,}",
        f"- Context needed per request: {args.input_tokens + args.output_tokens:,} tokens",
        f"- Latency score weight / target: {args.latency_weight:g} / {args.latency_target_seconds:g} seconds per request",
        f"- Energy score weight / target: {args.energy_weight:g} / {args.energy_target_wh:g} Wh per request",
        f"- Unknown metric penalty: {args.unknown_metric_penalty:g} points per missing estimate", "",
        "Each known latency/energy score adjustment is `-weight * (estimate / target)`. A zero target gives zero penalty only for a zero estimate and otherwise applies one full weight. Missing estimates receive the unknown-metric penalty. These are sample estimates, not measured guarantees.", "",
        "## Estimated Monthly Cost and Ranking", "",
        "| Rank | Model | Provider | Score | Monthly token cost | Latency/request | Energy/request | Monthly energy |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, result in enumerate(results, 1):
        model = result.model
        latency = "Unknown" if model.latency_seconds is None else f"{model.latency_seconds:g} s"
        energy = "Unknown" if model.energy_wh is None else f"{model.energy_wh:g} Wh"
        monthly_energy = "Unknown" if model.energy_wh is None else f"{model.energy_wh * args.requests:g} Wh"
        lines.append(f"| {rank} | {model.name} | {model.provider} | {result.score:.2f} | ${result.monthly_cost:.4f} | {latency} | {energy} | {monthly_energy} |")
    lines += ["", "Local estimates exclude hardware and electricity costs. Monthly energy is per-request estimate multiplied by request count; cloud values are illustrative estimates.", "", "## Top 3 Models", ""]
    for rank, result in enumerate(results[:3], 1):
        model = result.model
        lines += [f"### {rank}. {model.name}", "", f"- Provider: {model.provider}", f"- Execution: {'local' if model.local else 'cloud'}", f"- Score: {result.score:.2f}", f"- Monthly token cost: ${result.monthly_cost:.4f}"]
        lines.append(f"- Context window: {'unknown' if model.context_tokens is None else f'{model.context_tokens:,} tokens'}")
        lines.append(f"- Latency estimate: {'unknown' if model.latency_seconds is None else f'{model.latency_seconds:g} seconds/request'}")
        lines.append(f"- Energy estimate: {'unknown' if model.energy_wh is None else f'{model.energy_wh:g} Wh/request'}")
        lines += ["", "**Positive reasons**"]
        lines.extend(f"- {reason}" for reason in result.reasons)
        lines += ["", "**Limitations and penalties**"]
        lines.extend(f"- {limitation}" for limitation in result.limitations)
        if not result.limitations:
            lines.append("- No limitations identified by these rules.")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_markdown_report(report_path, args, results, monthly_input, monthly_output):
    path = Path(report_path).expanduser()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_report_text(args, results, monthly_input, monthly_output), encoding="utf-8")
    except OSError as error:
        raise ValueError(f"Could not write Markdown report '{path}': {error}") from error
    return path


def print_report(args, results, monthly_input, monthly_output):
    print("\nAI Model Selection Report")
    print("Prices, specifications, task scores, latency, and energy are editable samples.")
    print("Base score: 50. Ranking uses the adjustments listed below.")
    print(f"Task: {args.task}")
    print(f"Privacy: {args.privacy}")
    print(f"Available RAM: {args.ram:g} GB")
    print(f"Monthly requests: {args.requests:,}")
    print(f"Monthly budget: ${args.budget:.2f}")
    print(f"Monthly input tokens: {monthly_input:,}")
    print(f"Monthly output tokens: {monthly_output:,}")
    print(f"Monthly total tokens: {monthly_input + monthly_output:,}")
    print(f"Context needed per request: {args.input_tokens + args.output_tokens:,} tokens")
    print(f"Latency scoring: weight {args.latency_weight:g}, target {args.latency_target_seconds:g} seconds/request")
    print(f"Energy scoring: weight {args.energy_weight:g}, target {args.energy_target_wh:g} Wh/request")
    print(f"Unknown metric penalty: {args.unknown_metric_penalty:g} points per missing estimate")
    print("\nEstimated Monthly Token Costs")
    for result in results:
        print(f"- {result.model.name}: ${result.monthly_cost:.4f}")
    print("Local estimates exclude hardware and electricity.")
    print("\nTop 3 Models")
    for rank, result in enumerate(results[:3], 1):
        model = result.model
        print(f"\n{rank}. {model.name}")
        print(f"   Provider: {model.provider}")
        print(f"   Execution: {'local' if model.local else 'cloud'}")
        print(f"   Score: {result.score:.2f}")
        print(f"   Monthly token cost: ${result.monthly_cost:.4f}")
        print(f"   Latency estimate: {'unknown' if model.latency_seconds is None else f'{model.latency_seconds:g} seconds/request'}")
        print(f"   Energy estimate: {'unknown' if model.energy_wh is None else f'{model.energy_wh:g} Wh/request'}")
        print(f"   Monthly energy estimate: {'unknown' if model.energy_wh is None else f'{model.energy_wh * args.requests:g} Wh'}")
        print(f"   Context window: {'unknown' if model.context_tokens is None else f'{model.context_tokens:,} tokens'}")
        if model.local:
            print(f"   Estimated RAM requirement: {'unknown' if model.ram_gb is None else f'{model.ram_gb:g} GB'}")
        else:
            print(f"   Input price per million tokens: ${model.input_price:g}")
            print(f"   Output price per million tokens: ${model.output_price:g}")
        print("   Positive reasons:")
        for reason in result.reasons:
            print(f"   + {reason}")
        print("   Limitations:")
        for limitation in result.limitations:
            print(f"   - {limitation}")
        if not result.limitations:
            print("   - No limitations identified by these rules.")


def main():
    args = parse_arguments()
    try:
        models = load_catalog(args.catalog)
    except ValueError as error:
        raise SystemExit(f"Error: {error}")
    ollama_checked = False
    if args.check_ollama:
        installed_names, error = check_ollama()
        if installed_names is None:
            print(f"Warning: {error}")
        else:
            ollama_checked = True
            update_local_models(models, installed_names)
            print(f"Ollama is available: {len(installed_names)} installed model(s).")
    monthly_input = args.requests * args.input_tokens
    monthly_output = args.requests * args.output_tokens
    results = [evaluate_model(model, args, calculate_cost(model, monthly_input, monthly_output), ollama_checked) for model in models]
    results.sort(key=lambda result: (-result.score, result.monthly_cost, result.model.name))
    print_report(args, results, monthly_input, monthly_output)
    try:
        report_path = write_markdown_report(args.report, args, results, monthly_input, monthly_output)
    except ValueError as error:
        raise SystemExit(f"Error: {error}")
    print(f"\nMarkdown report written to: {report_path}")


if __name__ == "__main__":
    main()
