from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.document import Document as DocumentObject
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph


OLD_TITLE = "基于多智能体协同的需求驱动自动化测试生成与自愈方法研究"
NEW_TITLE = "基于安全约束PPO与成本敏感LinUCB的多智能体Web测试生成与自愈研究"


def iter_paragraphs(parent: DocumentObject | _Cell):
    for paragraph in parent.paragraphs:
        yield paragraph
    for table in parent.tables:
        yield from iter_table_paragraphs(table)


def iter_table_paragraphs(table: Table):
    seen_cells: set[int] = set()
    for row in table.rows:
        for cell in row.cells:
            cell_id = id(cell._tc)
            if cell_id in seen_cells:
                continue
            seen_cells.add(cell_id)
            yield from iter_paragraphs(cell)


def replace_in_paragraph(paragraph: Paragraph, old: str, new: str) -> int:
    replacements = 0
    while old in "".join(run.text for run in paragraph.runs):
        runs = paragraph.runs
        combined = "".join(run.text for run in runs)
        start = combined.index(old)
        end = start + len(old)

        cursor = 0
        first_run = None
        for run in runs:
            run_start = cursor
            run_end = cursor + len(run.text)
            cursor = run_end
            if run_end <= start or run_start >= end:
                continue

            local_start = max(0, start - run_start)
            local_end = min(len(run.text), end - run_start)
            if first_run is None:
                first_run = run
                run.text = run.text[:local_start] + new + run.text[local_end:]
            else:
                run.text = run.text[:local_start] + run.text[local_end:]

        if first_run is None:
            raise RuntimeError("Title match could not be mapped back to paragraph runs")
        replacements += 1
    return replacements


def update_title(source: Path, output: Path) -> tuple[int, int, int]:
    document = Document(source)
    replacements = 0
    for paragraph in iter_paragraphs(document):
        replacements += replace_in_paragraph(paragraph, OLD_TITLE, NEW_TITLE)

    for section in document.sections:
        for part in (section.header, section.footer):
            for paragraph in iter_paragraphs(part):
                replacements += replace_in_paragraph(paragraph, OLD_TITLE, NEW_TITLE)

    if replacements == 0:
        raise RuntimeError(f"Old title was not found in {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)

    verified = Document(output)
    body_text = "\n".join(paragraph.text for paragraph in iter_paragraphs(verified))
    old_count = body_text.count(OLD_TITLE)
    new_count = body_text.count(NEW_TITLE)
    if old_count != 0 or new_count < replacements:
        raise RuntimeError(
            f"Verification failed: old_count={old_count}, new_count={new_count}, "
            f"replacements={replacements}"
        )
    return replacements, old_count, new_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Update the thesis title in the Chinese proposal")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    replacements, old_count, new_count = update_title(args.source, args.output)
    print(f"output={args.output.resolve()}")
    print(f"replacements={replacements}")
    print(f"old_title_count={old_count}")
    print(f"new_title_count={new_count}")


if __name__ == "__main__":
    main()
