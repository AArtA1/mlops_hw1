"""Draw loadtest/throughput.png and loadtest/latency.png from results.json.

Usage: uv run --no-project --with matplotlib loadtest/plot.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COLORS = {1: "#257de0", 2: "#f47230", 4: "#00b894"}
MARKERS = {1: "o", 2: "s", 4: "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = {1: "1 процесс", 2: "2 процесса", 4: "4 процесса"}


def draw(runs: list[dict], metric: str, title: str, filename: str) -> None:
    figure, axes = plt.subplots(figsize=(8, 4.2), dpi=160)
    for workers, color in COLORS.items():
        points = [run for run in runs if run["workers"] == workers and run["batch"] == 1]
        values = [run[metric] for run in points]
        axes.plot(
            range(len(points)),
            values,
            color=color,
            linewidth=2,
            marker=MARKERS[workers],
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=LABELS[workers],
        )
        text = f"{values[-1]:,.0f}".replace(",", " ")
        axes.annotate(
            text, (len(points) - 1, values[-1]), (10, 0), textcoords="offset points", va="center", color=INK
        )
    axes.set_xticks(range(len(points)), [str(run["users"]) for run in points])
    axes.set_xlim(-0.2, len(points) - 0.5)
    axes.set_ylim(bottom=0)
    axes.set_xlabel("Одновременных пользователей", color=MUTED)
    axes.set_title(title, loc="left", color=INK, fontsize=12, pad=30)
    axes.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=3, frameon=False, labelcolor=MUTED)
    axes.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}".replace(",", " "))
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    figure.tight_layout()
    figure.savefig(HERE / filename)


def main() -> None:
    runs = json.loads((HERE / "results.json").read_text())["runs"]
    draw(runs, "rps", "Запросов в секунду, 1 строка в запросе", "throughput.png")
    draw(runs, "p95", "Задержка p95, мс, 1 строка в запросе", "latency.png")


if __name__ == "__main__":
    main()
