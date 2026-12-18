from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from xml.etree import ElementTree
from pathlib import Path

from docx import Document
from docx.document import Document as DocumentObject
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph


REPLACEMENTS = {
    (
        "Complete automated script generation and execution-feedback-based self-healing; "
        "implement failure diagnosis and repair strategy selection."
    ): (
        "Complete automated test script generation and execution-feedback-based self-healing; "
        "conduct the main comparison experiments and ablation studies; complete the first draft "
        "of the thesis by the end of February 2027."
    ),
    (
        "Conduct full comparison experiments and ablation studies; collect data on coverage, "
        "hallucination, pass rate, self-healing success rate and cost."
    ): (
        "Revise the thesis based on supervisor feedback, supplement and validate experimental "
        "results, and complete language polishing, formatting, reference checking, and figure "
        "and table verification."
    ),
    (
        "Complete the first draft of the thesis, including figures, experimental results, "
        "discussion, limitations and future work."
    ): (
        "Submit the final version of the thesis and prepare the presentation, system "
        "demonstration, and responses for the thesis defence."
    ),
}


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


def replace_across_runs(paragraph: Paragraph, old: str, new: str) -> int:
    count = 0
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
            raise RuntimeError("Matched timeline text could not be mapped to paragraph runs")
        count += 1
    return count


def collect_package_text(path: Path) -> str:
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
    chunks: list[str] = []
    with zipfile.ZipFile(path) as package:
        members = [
            name
            for name in package.namelist()
            if name == "word/document.xml"
            or name.startswith("word/header")
            or name.startswith("word/footer")
        ]
        for member in members:
            root = ElementTree.fromstring(package.read(member))
            chunks.extend(node.text or "" for node in root.iter(namespace))
    return "".join(chunks)


def update_document(source: Path) -> tuple[Path, Path, dict[str, int]]:
    backup = source.with_name(f"{source.stem}_before_timeline_update{source.suffix}")
    temp_output = source.with_name(f"{source.stem}._timeline_tmp{source.suffix}")
    fallback_output = source.with_name(f"{source.stem}_Timeline_Updated{source.suffix}")

    if not backup.exists():
        shutil.copy2(source, backup)

    document = Document(source)
    counts = {old: 0 for old in REPLACEMENTS}
    containers = list(iter_paragraphs(document))
    for section in document.sections:
        for part in (section.header, section.footer):
            containers.extend(iter_paragraphs(part))

    for paragraph in containers:
        for old, new in REPLACEMENTS.items():
            counts[old] += replace_across_runs(paragraph, old, new)

    missing = [old for old, count in counts.items() if count != 1]
    if missing:
        details = ", ".join(f"{text!r}: {counts[text]}" for text in missing)
        raise RuntimeError(f"Expected each timeline entry exactly once; mismatches: {details}")

    document.save(temp_output)
    final_text = collect_package_text(temp_output)
    for old, new in REPLACEMENTS.items():
        if old in final_text or new not in final_text:
            raise RuntimeError(f"Verification failed for replacement: {old!r}")

    try:
        os.replace(temp_output, source)
        output = source
    except PermissionError:
        shutil.move(temp_output, fallback_output)
        output = fallback_output

    return output, backup, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Update the thesis proposal timeline")
    parser.add_argument("source", type=Path)
    args = parser.parse_args()

    output, backup, counts = update_document(args.source)
    print(f"output={output.resolve()}")
    print(f"backup={backup.resolve()}")
    print(f"updated_entries={sum(counts.values())}")


if __name__ == "__main__":
    main()
