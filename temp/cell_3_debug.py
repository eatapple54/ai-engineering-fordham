# The following code is from codex

import base64
import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
from openai import OpenAI
from PIL import Image, ImageDraw

if Path("data/dogs").exists():
    repo_root = Path.cwd()
elif Path("../data/dogs").exists():
    repo_root = Path.cwd().parent
else:
    raise FileNotFoundError("Could not locate the repo data directory.")

image_dir = repo_root / "data" / "dogs"
temp_dir = repo_root / "temp"
temp_dir.mkdir(exist_ok=True)

image_paths = sorted(image_dir.glob("*.png"))


def evenly_spaced_sample(paths, sample_size=16):
    if len(paths) <= sample_size:
        return list(paths)
    indices = [round(i * (len(paths) - 1) / (sample_size - 1)) for i in range(sample_size)]
    return [paths[i] for i in indices]


def create_contact_sheet(paths, output_path, thumb_size=(256, 256), columns=4, padding=16, label_height=28):
    rows = math.ceil(len(paths) / columns)
    sheet_width = columns * thumb_size[0] + (columns + 1) * padding
    sheet_height = rows * (thumb_size[1] + label_height) + (rows + 1) * padding

    sheet = Image.new("RGB", (sheet_width, sheet_height), color="white")
    draw = ImageDraw.Draw(sheet)

    for idx, path in enumerate(paths):
        row, col = divmod(idx, columns)
        x = padding + col * thumb_size[0] + col * padding
        y = padding + row * (thumb_size[1] + label_height) + row * padding

        image = Image.open(path).convert("RGB")
        image.thumbnail(thumb_size)

        thumb = Image.new("RGB", thumb_size, color="#f4f4f4")
        offset_x = (thumb_size[0] - image.width) // 2
        offset_y = (thumb_size[1] - image.height) // 2
        thumb.paste(image, (offset_x, offset_y))

        sheet.paste(thumb, (x, y))
        draw.text((x, y + thumb_size[1] + 6), path.name, fill="black")

    sheet.save(output_path)
    return output_path


def to_data_url(image_path):
    suffix = image_path.suffix.lower()
    mime_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    mime_type = mime_types[suffix]
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


overview_sheet_paths = []
for batch_index, batch_paths in enumerate(chunked(image_paths, 16), start=1):
    sheet_path = temp_dir / f"dogs_overview_sheet_{batch_index:02d}.png"
    create_contact_sheet(batch_paths, sheet_path)
    overview_sheet_paths.append(sheet_path)

sheet_reports_path = temp_dir / "dogs_overview_sheet_reports.json"
report_path = temp_dir / "dogs_overview_report.json"

if os.environ.get("OPENAI_API_KEY"):
    client = OpenAI()
    sheet_reports = []

    for batch_index, batch_paths in enumerate(chunked(image_paths, 16), start=1):
        sheet_path = overview_sheet_paths[batch_index - 1]
        response = client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "This image is a labeled contact sheet from a dataset of dog images. "
                                "Each tile is labeled with its filename. Analyze every tile visible in this sheet and return JSON with keys: "
                                "sheet_index, filenames, likely_ai_generated, evidence, breeds, artistic_styles, settings, unusual_or_text_tiles, notes. "
                                "Use short lists for breeds, artistic_styles, settings, unusual_or_text_tiles. "
                                "In notes, briefly summarize what is on this sheet only."
                            ),
                        },
                        {
                            "type": "input_image",
                            "image_url": to_data_url(sheet_path),
                        },
                    ],
                }
            ],
            text={"format": {"type": "json_object"}},
        )

        sheet_report = json.loads(response.output_text)
        sheet_report["sheet_index"] = batch_index
        sheet_report["filenames"] = [path.name for path in batch_paths]
        sheet_reports.append(sheet_report)

    sheet_reports_path.write_text(json.dumps(sheet_reports, indent=2), encoding="utf-8")

    aggregate_response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You are summarizing an entire dataset of 100 dog images for a homework exploration question. "
                            "Below is JSON containing per-sheet observations that together cover the full dataset. "
                            "Write an aggregate answer for the whole dataset, not a per-image report. "
                            "Return JSON with keys: image_count, likely_ai_generated, evidence, breeds, artistic_styles, settings, unusual_or_text_images, summary_markdown. "
                            "For unusual_or_text_images, list filenames when mentioned in the sheet reports. "
                            "In summary_markdown, answer these prompts directly: how many images are there, whether they appear AI generated, what variety is present, what breeds appear, what artistic styles appear, and whether any images look unusual or contain text. "
                            "Keep the tone concise and ready to paste into the notebook.\n\n"
                            + json.dumps(sheet_reports, indent=2)
                        ),
                    }
                ],
            }
        ],
        text={"format": {"type": "json_object"}},
    )

    report = json.loads(aggregate_response.output_text)
    report["image_count"] = len(image_paths)
    report["sheet_count"] = len(overview_sheet_paths)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nAggregate summary:\n")
    print(report["summary_markdown"])
else:
    print("\nOPENAI_API_KEY is not set, so the OpenAI overview step was skipped.")
    print("The full-dataset contact sheets are ready in:", temp_dir)
    print("Set the API key and rerun this cell to generate an aggregate summary for Question 1.")
