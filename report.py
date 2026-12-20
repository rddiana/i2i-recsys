"""Draw the documentation assets without a browser or external resources."""

from pathlib import Path
import csv
from html import escape

OUT = Path(__file__).parent / "reports"
COLORS = ["#13766D", "#325FBB", "#8546A4", "#B35319"]
MODELS = ["graph", "als", "tower", "ranking"]
TITLES = ["Graph", "Implicit ALS", "Two-Tower", "Learning to Rank"]


def box(x, y, w, h, fill, r=12):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'


def text(x, y, label, size=16, color="#14283C", weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>'


def save(name, h, content):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="{h}" viewBox="0 0 1160 {h}" font-family="DejaVu Sans, Arial, sans-serif">'
    svg += box(0, 0, 1160, h, "#F3F6FA", 18) + "".join(content) + "</svg>"
    (OUT / name).write_text(svg, encoding="utf-8")


def architecture():
    lines = [
        text(36, 47, "Четыре пути от истории действий до топ-10", 28, weight=700),
        box(36, 74, 1088, 82, "#14283C"),
        text(60, 106, "Общий временной срез", 20, "white", 700),
        text(
            60,
            134,
            "История до границы  ·  каталог  ·  покупатель и опорное объявление",
            16,
            "#D0DEED",
        ),
    ]
    notes = [
        ["Совместные просмотры", "P3α по покупателям", "Повторный интерес"],
        ["Матрица взаимодействий", "16 скрытых факторов", "Сходство с опорой"],
        ["Вектор пользователя", "Вектор объявления", "Полный поиск в сегменте"],
        ["Семь каналов отбора", "CatBoost и LightGBM", "Repeat / Discovery"],
    ]
    for j, (title, color) in enumerate(zip(TITLES, COLORS)):
        x = 36 + 276 * j
        lines.append(
            f'<path d="M{x+130} 156v30 M{x+130} 384v30" stroke="{color}" stroke-width="3"/>'
        )
        lines.extend(
            [
                box(x, 186, 260, 198, "white"),
                box(x + 18, 204, 44, 26, color, 7),
                text(x + 40, 223, f"0{j+1}", 15, "white", 700, "middle"),
                text(x + 18, 266, title, 22, color, 700),
            ]
        )
        for k, line in enumerate(notes[j]):
            lines.append(text(x + 18, 299 + k * 29, line, 15))
    lines.extend(
        [
            box(36, 414, 1088, 86, "#DFE8F2"),
            text(60, 446, "Четыре отдельные выдачи", 20, weight=700),
            text(
                60,
                475,
                "Регион и микрокатегория совпадают  ·  без опоры, дублей и прежних контактов",
                16,
            ),
            text(36, 547, "Сравнение", 19, weight=700),
            text(192, 547, "Recall@100  ·  NDCG@10  ·  три контрольных дня", 17),
            text(1124, 547, "→  answer.csv", 19, "#13766D", 700, "end"),
        ]
    )
    save("architecture.svg", 580, lines)


def chart():
    with (OUT / "comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    lines = [text(36, 46, "Среднее по трём контрольным дням", 26, weight=700)]
    for x, label in [(302, "NDCG@10"), (736, "Recall@100")]:
        lines.append(text(x, 89, label, 17, weight=700))
    for j, row in enumerate(rows):
        idx = MODELS.index(row["model"])
        y = 124 + 58 * j
        lines.append(text(36, y + 14, TITLES[idx], 18, COLORS[idx], 700))
        for x, key in [(302, "NDCG@10"), (736, "Recall@100")]:
            val = float(row[key])
            maximum = max(float(r[key]) for r in rows)
            lines.extend(
                [
                    box(x, y, 270, 16, "#DCE5EF", 6),
                    box(x, y, 270 * val / maximum, 16, COLORS[idx], 6),
                    text(x + 290, y + 15, f"{val:.5f}", 17, weight=700),
                ]
            )
    save("quality.svg", 360, lines)


if __name__ == "__main__":
    architecture()
    if (OUT / "comparison.csv").exists():
        chart()
