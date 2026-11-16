"""Build the offline model guide from published experiment artifacts; no training/data reads."""

import base64
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/models-guide"
EXP = "reports/experiments/"
SOURCES = {}


def read(path):
    raw = (ROOT / path).read_bytes()
    SOURCES[path] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


# One row per completed training run. Repeated seeds and warm-start controls stay distinct.
# Public artifacts, rather than ignored local checkpoints, make the guide rebuildable.
RUNS = [
    ("pilot", "Первый ID-пилот", "BCE", "sasrec-pilot/training.json", "Исходные данные без audio-фильтра; лимит 5 эпох."),
    ("audio-control", "Контроль на audio-каталоге", "BCE", "sasrec-frozen-audio/control-training.json", "Обычные обучаемые ID embeddings; лимит 5 эпох."),
    ("frozen-audio", "Замороженные аудиовекторы", "Embeddings", "sasrec-frozen-audio/frozen-training.json", "Готовые нормированные аудиовекторы 128D; обучаются проекции и encoder."),
    ("frozen-id", "Замороженные ID-векторы", "Embeddings", "sasrec-frozen-id/training.json", "Item-таблица из audio-control; остальная модель инициализирована заново."),
    ("bce256", "BCE50 · отдельное среднее", "BCE", "sasrec-control-early-stop/training.json", "Контроль до остановки по validation, история 50."),
    ("bce1k", "BCE50 · 1k · отдельное среднее", "BCE", "sasrec-1k/training.json", "Первый полный контроль на 1 000 пользователях."),
    ("bce1k-epoch", "BCE50 · 1k · одна эпоха", "BCE", "sasrec-1k-audit/one-epoch-training.json", "Диагностический запуск; остановлен лимитом одной эпохи."),
    ("joint1k", "BCE50 · 1k · общее среднее", "BCE", "sasrec-1k-joint-bce/training.json", "Общее среднее по positive и 16 negatives."),
    ("joint256", "BCE50 · общее среднее", "BCE", "sasrec-256-joint-bce/training.json", "Парный контроль для проверки усреднения BCE."),
    ("recent1k", "BCE2 · 1k", "Recent", "sasrec-recent-2/1k-training.json", "Видит только два последних события; вход при обучении дополнен PAD до 50."),
    ("recent256", "BCE2", "Recent", "sasrec-recent-2/256-training.json", "Короткая модель для проверки повторов и смешивания скоров."),
    ("large50", "Большой encoder · 50", "Architecture", "sasrec-large/256-long-training.json", "Hidden 256, четыре блока, восемь голов, FF 1024; item embeddings остаются 64D."),
    ("large2", "Большой encoder · 2", "Architecture", "sasrec-large/256-recent-training.json", "Та же увеличенная архитектура, физический вход длины 2."),
    ("large2-1k", "Большой encoder · 2 · 1k", "Architecture", "sasrec-large/1k-recent-training.json", "Завершён; большая длинная модель на 1k отменена внутри первой эпохи."),
    ("author", "Dim 50 · авторские гиперпараметры", "Architecture", "sasrec-256-author-params/training.json", "Dim 50, одна голова, dropout 0.5, batch 128, один negative. Наш prefix→last-position протокол сохраняется; это не точная реплика оригинала."),
    ("d50", "Dim 50 · наш метод обучения", "Architecture", "sasrec-256-d50-h1/training.json", "Dim 50, одна голова; 16 negatives, общий BCE, batch 256, dropout 0.2."),
    ("nodrop", "BCE50 · без dropout", "BCE", "sasrec-baseline-search/no-dropout-training.json", "Проверка регуляризации; остальные базовые настройки сохранены."),
    ("sampled", "Sampled CE50", "CE", "sasrec-baseline-search/sampled-ce-training.json", "Softmax по positive и 16 sampled negatives, а не по всему каталогу."),
    ("ce42", "CE50 · seed 42", "CE", "sasrec-baseline-search/full-ce-training.json", "Основной исходный full-CE encoder; используется в replay и гибридах."),
    ("joint43", "BCE50 · seed 43", "BCE", "sasrec-baseline-search/reference-seed43-training.json", "Повтор общего BCE другим seed."),
    ("ce43-search", "CE50 · seed 43 · поиск", "CE", "sasrec-baseline-search/full-ce-seed43-training.json", "Ранний повтор CE; отличается от более позднего парного CE43 checkpoint."),
    ("ce1k", "CE50 · 1k", "CE", "sasrec-1k-full-ce/training.json", "Полный CE на каталоге 244 194 треков; основа финальной проверки новых пользователей."),
    ("ce2", "CE2", "Recent", "sasrec-256-hybrid-ce/training.json", "Полный CE, только два последних события. Native-width-2 inference переиспользует эти же веса и позиции 48/49."),
    ("warm-control", "CE50 · продолжение без KD", "KD", "sasrec-256-distillation/training-control.json", "Старт из готового CE50. Обучены ещё две эпохи; лучшим остался исходный checkpoint (epoch 0)."),
    ("warm025", "Warm KD · λ 0.25", "KD", "sasrec-256-distillation/training-kd-0.25.json", "Учитель CE50+CE2, α 0.4, T 2. Лучшим остался epoch 0; улучшение не подтверждено."),
    ("warm1", "Warm KD · λ 1", "KD", "sasrec-256-distillation/training-kd-1.json", "Тот же учитель; лучшим остался epoch 0. Совпадение метрик не означает отсутствие обучения."),
    ("cold-mix", "Student42 · смесь · T 2", "KD", "sasrec-256-distillation-cold/training-student.json", "С нуля, α 0.4, T 2, λ 1; начальное состояние совпадает с CE42."),
    ("cold-long", "Student42 · CE50 · T 2", "KD", "student-teacher-control/training.json", "С нуля; только длинный учитель, α 0, T 2, λ 1."),
    ("student42", "Student42 · CE50 · T 1", "KD", "student-temperature-control/training.json", "С нуля; α 0, T 1, λ 1. Один encoder на inference, учитель не требуется."),
    ("ce43", "CE43 · парный контроль", "CE", "paired-seed-repeat/training-ce43.json", "Отдельный парный запуск seed 43; именно его веса использует учитель student43."),
    ("student43", "Student43 · CE50 · T 1", "KD", "paired-seed-repeat/training-student43.json", "С нуля с тем же начальным состоянием, что парный CE43; α 0, T 1, λ 1."),
]

DATASETS = {
    "original256": "reports/data/yambda50m-pilot.json",
    "audio256": EXP + "sasrec-frozen-audio/yambda50m-pilot-audio.json",
    "audio1k": EXP + "sasrec-1k/data-manifest.json",
}


def metric_row(split, metrics, source, **extra):
    return dict(split=split, metrics=metrics, source=source, **extra)


def parameters(config, items):
    dim, length = config["dim"], config["length"]
    item_dim, ff = config.get("item_dim", dim), config.get("ff_dim", dim)
    table = (items + 2) * item_dim
    encoder = length * dim + config["blocks"] * (4 * dim**2 + 9 * dim + 2 * dim * ff + ff) + 2 * dim
    projection = 2 * item_dim * dim if item_dim != dim else 0
    return table + encoder + projection, encoder + projection if config.get("freeze_items") else table + encoder + projection


def collect():
    datasets = {key: read(path) for key, path in DATASETS.items()}
    models = []
    for key, name, family, path, note in RUNS:
        source = EXP + path
        record = read(source)
        config = record["config"]
        cohort = "original256" if config["data"].endswith("pilot") else "audio1k" if "1k" in config["data"] else "audio256"
        computed = parameters(config, datasets[cohort]["candidate_items"])
        assert record.get("parameters", computed[0]) == computed[0], key
        assert record.get("trainable_parameters", computed[1]) == computed[1], key
        best = record["best_epoch"]
        selected = record["initial_validation"] if best == 0 else next(e["validation"] for e in record["epochs"] if e["epoch"] == best)
        models.append(dict(id=key, name=name, family=family, cohort=cohort, note=note,
                           config=config, parameters=computed[0], trainable_parameters=computed[1],
                           embedding_parameters=(datasets[cohort]["candidate_items"] + 2) * config.get("item_dim", config["dim"]),
                           train_examples=record["train_examples"], best_epoch=best, epochs=record["epochs"],
                           elapsed_seconds=record["elapsed_seconds"], stop_reason=record.get("stop_reason", "epoch_limit" if len(record["epochs"]) == config.get("epochs") else "validation_patience"),
                           checkpoint_sha256=record["checkpoint_sha256"], source=source,
                           metrics=[metric_row("model_valid", selected, source)]))
    by_id = {m["id"]: m for m in models}

    # Explicit scope: these are native test artifacts, not retrospective subsets or CPU ablations.
    evaluations = {
        "pilot": "sasrec-pilot/evaluation-mps.json", "audio-control": "sasrec-frozen-audio/control-evaluation-mps.json",
        "frozen-audio": "sasrec-frozen-audio/frozen-evaluation-mps.json", "frozen-id": "sasrec-frozen-id/evaluation-mps.json",
        "bce256": "sasrec-control-early-stop/evaluation-mps.json", "bce1k": "sasrec-1k/evaluation-mps.json",
        "joint1k": "sasrec-1k-joint-bce/evaluation-mps.json", "joint256": "sasrec-256-joint-bce/evaluation-mps.json",
        "recent1k": "sasrec-recent-2/1k-evaluation-mps.json", "recent256": "sasrec-recent-2/256-evaluation-mps.json",
        "author": "sasrec-256-author-params/evaluation-mps.json", "d50": "sasrec-256-d50-h1/comparison.json",
        "ce1k": "sasrec-1k-full-ce/comparison-1k.json", "ce42": "sasrec-baseline-search/full-ce-seed42-evaluation.json",
        "ce43-search": "sasrec-baseline-search/full-ce-seed43-evaluation.json", "joint43": "sasrec-baseline-search/joint-bce-seed43-evaluation.json",
    }
    for key, suffix in evaluations.items():
        source = EXP + suffix
        record = read(source)
        assert record["checkpoint_sha256"] == by_id[key]["checkpoint_sha256"], key
        by_id[key]["metrics"].append(metric_row("test", record["metrics"], source, examples=record.get("examples")))

    # One set of paired events for the final four encoders.
    source = EXP + "paired-seed-repeat/comparison.json"
    pairs = read(source)
    for split in ("controller_train", "policy_valid"):
        for key in ("ce42", "ce43", "student42", "student43"):
            by_id[key]["metrics"].append(metric_row(split, pairs["splits"][split]["all"]["metrics"][key], source))
    for suffix, roles in [
        ("sasrec-256-distillation/evaluation.json", {"control": "warm-control", "student": "warm025"}),
        ("sasrec-256-distillation-cold/evaluation.json", {"student": "cold-mix"}),
        ("student-teacher-control/evaluation.json", {"student": "cold-long"}),
    ]:
        source = EXP + suffix
        record = read(source)
        for role, key in roles.items():
            assert record["selection"][role]["checkpoint_sha256"] == by_id[key]["checkpoint_sha256"]
            for split, result in record["results"].items():
                by_id[key]["metrics"].append(metric_row(split, result["metrics"][role], source))
    source = EXP + "sasrec-256-hybrid-ce/summary.json"
    hybrid = read(source)
    for role, key in [("recent_ce", "ce2"), ("recent_bce", "recent256")]:
        by_id[key]["metrics"].append(metric_row("policy_valid", hybrid["fresh_policy_valid"][role], source))

    blends = []
    for prefix, cohort in [("256", "audio256"), ("1k", "audio1k")]:
        source = EXP + f"sasrec-score-blend/{prefix}-native.json"
        record = read(source)
        blends.append(dict(name=f"BCE50 + BCE2 · {prefix}", cohort=cohort, split="test", alpha=record["alpha"],
                           selection="model_valid", metrics=record["metrics"], source=source))
    source = EXP + "sasrec-large/256-native.json"
    record = read(source)
    blends.append(dict(name="Большие 50 + 2 · 256", cohort="audio256", split="test", alpha=record["alpha"],
                       selection="model_valid", metrics=record["metrics"], source=source))
    for role, source_role, key in [("long_50", "long", "large50"), ("recent_2", "recent", "large2")]:
        assert record["sources"][source_role]["checkpoint_sha256"] == by_id[key]["checkpoint_sha256"]
        by_id[key]["metrics"].append(metric_row("test", record["metrics"][role], source))
    for key, title, alpha in [("hybrid_bce", "CE50 + BCE2", 0.3), ("hybrid_ce", "CE50 + CE2", 0.4)]:
        blends.append(dict(name=title, cohort="audio256", split="policy_valid", alpha=alpha, selection="controller_train",
                           metrics={"blend": hybrid["fresh_policy_valid"][key]}, source=EXP + "sasrec-256-hybrid-ce/summary.json"))

    final = read(EXP + "final-user-holdout/comparison.json")
    serving = read(EXP + "final-user-holdout/serving-results.json")
    resources = {device: read(EXP + f"sasrec-256-short-inference/resources-{device}.json") for device in ("cpu", "mps")}
    baselines = read(EXP + "sasrec-1k-audit/simple-baselines.json")
    controllers = []
    for name, encoder, model_path, training_path in [
        ("Ridge 10/4", "student43", "student43-maintenance/model.json", None),
        ("Ridge 8/2/4", "student43", "controller-models/ridge8-model.json", None),
        ("MLP42", "student43", "controller-models/mlp42-model.json", "controller-models/mlp42-training.json"),
        ("MLP43", "student43", "controller-models/mlp43-model.json", "controller-models/mlp43-training.json"),
        ("MLP horizon5", "student43", "controller-horizon/model.json", "controller-horizon/model-training.json"),
        ("MLP transfer42", "student42", "policy-transfer/student42-model.json", "policy-transfer/student42-model-training.json"),
        ("MLP transfer1k", "ce1k", "policy-transfer/ce1k-model.json", "policy-transfer/ce1k-model-training.json"),
        ("MLP content4", "ce1k", "content-controller-probe/model.json", "content-controller-probe/model-training.json"),
    ]:
        model = read(EXP + model_path)
        training = read(EXP + training_path) if training_path else None
        controllers.append(dict(name=name, encoder=encoder, features=model["features"],
                                parameters=model.get("parameters", len(model["features"]) + 1),
                                seed=model.get("model_seed"), regularization=model.get("regularization"),
                                training=training, source=EXP + model_path))
    # These sources substantiate the prose summaries as well as the numeric figures.
    for suffix in ["student43-dense-policies/results.json", "controller-models/comparison.json",
                   "controller-horizon/comparison.json", "static-list-cache/equivalence.json",
                   "static-list-cache/benchmark-direct.json", "policy-transfer/comparison.json",
                   "kv-reuse-feasibility/results.json", "content-controller-probe/validation-gate.json"]:
        read(EXP + suffix)
    return dict(models=models, datasets=datasets, blends=blends, final=final, serving=serving,
                resources=resources, pairs=pairs, hybrid=hybrid, baselines=baselines, controllers=controllers)


def charts(data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "thesis-models-guide", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c6d1df", "text.color": "#21324b",
                         "axes.labelcolor": "#21324b", "xtick.color": "#54657c", "ytick.color": "#54657c",
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    models = {m["id"]: m for m in data["models"]}
    colors = ["#445e98", "#00858b", "#bd7c19", "#ad4d66"]
    figures = {}

    def save(key, fig):
        fig.tight_layout(pad=1.7)
        svg = OUT / f"{key}.svg"
        fig.savefig(svg, metadata={"Date": None})
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
        fig.savefig(OUT / f"{key}.png", dpi=160)
        plt.close(fig)
        figures[key] = "data:image/png;base64," + base64.b64encode((OUT / f"{key}.png").read_bytes()).decode()

    ids = ["author", "large50", "frozen-audio", "bce256", "joint256", "sampled", "nodrop", "d50", "ce42", "student42", "student43"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    labels = [models[key]["name"].replace(" · ", " / ") for key in ids]
    for axis, metric, title in zip(axes, ("ndcg@10", "recall@100"), ("NDCG@10", "Recall@100")):
        values = [models[key]["metrics"][0]["metrics"][metric] for key in ids]
        axis.barh(range(len(ids)), values, color=[colors[1] if "student" in k or k == "ce42" else colors[0] for k in ids], height=.64)
        axis.set_yticks(range(len(ids)), labels)
        axis.set_xlabel(title)
        axis.grid(axis="x", alpha=.16)
    fig.suptitle("Одна когорта 256: качество на model_valid", x=.58)
    save("baseline-quality", fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for key, color in zip(["joint256", "ce42", "student42", "student43"], colors):
        m = models[key]
        axes[0].plot([e["epoch"] for e in m["epochs"]], [e["validation"]["ndcg@10"] for e in m["epochs"]], marker="o", ms=3, label=m["name"], color=color)
    axes[0].set(xlabel="Эпоха", ylabel="model_valid NDCG@10")
    axes[0].legend(fontsize=8)
    keys = ["ce42", "student42", "ce43", "student43"]
    for key, color in zip(keys, colors):
        values = [data["pairs"]["splits"][s]["all"]["metrics"][key]["ndcg@10"] for s in ["model_valid", "policy_valid"]]
        axes[1].plot([0, 1], values, marker="o", color=color, label=key)
    axes[1].set(xticks=[0, 1], xticklabels=["model_valid", "policy_valid"], ylabel="NDCG@10")
    axes[1].legend(fontsize=8)
    for axis in axes: axis.grid(alpha=.16)
    save("learning-and-time", fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    labels = ["CE50", "BCE2", "CE2", "CE50+BCE2\nα=0.3", "CE50+CE2\nα=0.4"]
    for axis, metric, title in zip(axes, ["ndcg@10", "recall@100"], ["NDCG@10", "Recall@100"]):
        values = [data["hybrid"]["fresh_policy_valid"][k][metric] for k in ["long", "recent_bce", "recent_ce", "hybrid_bce", "hybrid_ce"]]
        axis.bar(range(5), values, color=[colors[0], "#9aacc9", "#50a5aa", colors[2], colors[1]], width=.63)
        axis.set(xticks=range(5), xticklabels=labels, ylabel=title)
        axis.tick_params(axis="x", labelsize=8)
        axis.grid(axis="y", alpha=.16)
    fig.suptitle("Fresh: одни события и кандидаты, policy_valid / 256")
    save("fresh-mixtures", fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True)
    for axis, mode, title in zip(axes, ["vector", "list"], ["Кэш вектора + scoring на каждом запросе", "Кэш готового top-100"]):
        rows = data["serving"]["results"][mode]["policies"]
        for controller, label, color, marker in [(False, "Простые правила", colors[0], "o"), (True, "MLP controller", colors[2], "^")]:
            selected = [r for r in rows if r["name"].startswith("controller/") == controller]
            axis.scatter([r["cost"]["estimated_ms_per_request"] for r in selected], [r["metrics"]["ndcg@10"] for r in selected], color=color, label=label, s=32, marker=marker, alpha=.8)
        for row in rows:
            if row["name"] in {"always", "never", "events_10", "time_86400"}:
                axis.annotate(row["name"], (row["cost"]["estimated_ms_per_request"], row["metrics"]["ndcg@10"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
        axis.set(title=title, xlabel="Локальная стоимость, мс / запрос")
        axis.grid(alpha=.16)
        axis.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("NDCG@10")
    fig.suptitle("Новые пользователи · CE1k · финальный holdout")
    save("final-cost", fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ids = ["joint256", "ce42", "large50", "student42", "student43", "joint1k", "ce1k", "large2-1k"]
    x = range(len(ids))
    axes[0].bar(x, [models[k]["elapsed_seconds"] / 60 for k in ids], color=[colors[0] if models[k]["cohort"] == "audio256" else colors[1] for k in ids])
    axes[0].set_ylabel("Полный train-run, минуты")
    axes[1].bar(x, [models[k]["parameters"] / 1e6 for k in ids], color=colors[0], label="Всего")
    axes[1].bar(x, [models[k]["embedding_parameters"] / 1e6 for k in ids], color="#a7bbdc", label="Item-таблица")
    axes[1].set_ylabel("Параметры, млн")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.set_xticks(list(x), ids, rotation=40, ha="right", fontsize=8)
        axis.grid(axis="y", alpha=.16)
    save("training-resources", fig)
    return figures


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = collect()
    figures = charts(data)
    # Reuse scientifically verified replay plots; embed so the HTML works as a single file.
    for key, path in {
        "staleness": EXP + "paired-staleness-replay/events-lags.png",
        "short-inference": EXP + "sasrec-256-short-inference/frontier-mps.png",
    }.items():
        raw = (ROOT / path).read_bytes()
        SOURCES[path] = hashlib.sha256(raw).hexdigest()
        figures[key] = "data:image/png;base64," + base64.b64encode(raw).decode()
    data["sources"] = SOURCES
    (OUT / "registry.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    template = (ROOT / "scripts/templates/models-guide.html").read_text()
    html = template.replace("__REPORT_DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    for key, image in figures.items(): html = html.replace("__FIG_" + key + "__", image)
    assert "__FIG_" not in html and "__REPORT_DATA__" not in html
    assert len(data["models"]) == 31
    target = OUT.with_suffix(".html")
    target.write_text(html)
    verification = dict(completed_encoder_runs=len(data["models"]), unique_training_sources=len({m["source"] for m in data["models"]}),
                        source_files=len(SOURCES), all_parameter_counts_checked=True, native_test_checkpoint_hashes_checked=True,
                        external_runtime_dependencies=0, html_bytes=target.stat().st_size,
                        html_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
