# The following code is from codex
# Hybrid index: text-based metadata + direct multimodal embeddings

import json
import os
import sys
from pathlib import Path

if Path("data/dogs").exists() and Path("homework/helpers.py").exists():
    REPO_ROOT = Path.cwd()
elif Path("../data/dogs").exists() and Path("helpers.py").exists():
    REPO_ROOT = Path.cwd().parent
else:
    raise FileNotFoundError("Could not locate the repository root from the current working directory.")

HOMEWORK_DIR = REPO_ROOT / "homework"
if str(HOMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(HOMEWORK_DIR))

import lancedb
import numpy as np
import pandas as pd
from openai import OpenAI
from PIL import Image
from sentence_transformers import SentenceTransformer

DATA_DIR = REPO_ROOT / "data" / "dogs"
TEMP_DIR = REPO_ROOT / "temp"
METADATA_DIR = TEMP_DIR / "dog_metadata"
LANCEDB_DIR = TEMP_DIR / "lancedb"
METADATA_TABLE_PATH = TEMP_DIR / "dog_metadata_records.csv"
IMAGE_EMBEDDINGS_PATH = TEMP_DIR / "dog_image_embeddings.npy"
TEXT_EMBEDDINGS_PATH = TEMP_DIR / "dog_text_embeddings.npy"
HYBRID_RECORDS_PATH = TEMP_DIR / "dog_hybrid_records.json"
METADATA_DIR.mkdir(parents=True, exist_ok=True)
LANCEDB_DIR.mkdir(parents=True, exist_ok=True)

TEXT_MODEL_NAME = "all-MiniLM-L6-v2"
MULTIMODAL_MODEL_NAME = "clip-ViT-B-32"
TABLE_NAME = "dog_hybrid_index"


def slugify(value):
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def normalize_metadata(record):
    cleaned = dict(record)
    cleaned["breed"] = slugify(cleaned.get("breed", "unknown") or "unknown")
    cleaned["style"] = slugify(cleaned.get("style", "unknown") or "unknown")
    cleaned["setting"] = slugify(cleaned.get("setting", "unknown") or "unknown")
    cleaned["activity"] = slugify(cleaned.get("activity", "unknown") or "unknown")
    cleaned["has_text"] = bool(cleaned.get("has_text", False))
    cleaned["likely_ai_generated"] = bool(cleaned.get("likely_ai_generated", False))
    cleaned["visible_text"] = (cleaned.get("visible_text") or "").strip()
    cleaned["description"] = (cleaned.get("description") or "").strip()
    cleaned["notes"] = (cleaned.get("notes") or "").strip()
    return cleaned


def sanitize_metadata_df(df):
    cleaned = df.copy()
    string_columns = [
        "filename",
        "image_path",
        "breed",
        "style",
        "setting",
        "activity",
        "visible_text",
        "description",
        "notes",
        "document",
    ]
    for column in string_columns:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].fillna("").astype(str)

    for column in ["has_text", "likely_ai_generated"]:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].map(lambda x: str(x).strip().lower() == "true" if pd.notna(x) else False)

    for column in ["breed", "style", "setting", "activity"]:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].map(lambda x: slugify(x) if x else "unknown")

    return cleaned


def metadata_cache_path(image_path):
    return METADATA_DIR / f"{image_path.stem}.json"


def analyze_image_with_openai(image_path, client):
    
    prompt = """
        Analyze this dog image for a search index. Return a JSON object with exactly these keys:
        breed, style, setting, activity, has_text, visible_text, likely_ai_generated, description, notes.

        Rules:
        - Use short lowercase snake_case labels for breed, style, setting, and activity.
        - If breed is unclear, use unknown.
        - style should be one of: photo, painting, cartoon, sketch, digital_art, 3d_render, meme, mixed, unknown.
        - setting should be a concise scene label like beach, snow, park, living_room, studio, street, couch, grass, indoors, outdoors, unknown.
        - activity should be a concise action label like sitting, standing, running, sleeping, posing, eating, playing, unknown.
        - has_text must be true or false.
        - visible_text should be the text if any is visible, otherwise an empty string.
        - likely_ai_generated should be true if the image appears synthetic or AI-generated, false otherwise.
        - description should be one sentence useful for semantic search.
        - notes should be a short extra observation.
        Return only valid JSON.
        """.strip()

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": to_data_url(image_path)},
                ],
            }
        ],
        text={"format": {"type": "json_object"}},
    )
    return normalize_metadata(json.loads(response.output_text))


def load_or_create_metadata(image_paths, force_refresh=False):
    if METADATA_TABLE_PATH.exists() and not force_refresh:
        cached_df = pd.read_csv(METADATA_TABLE_PATH)
        cached_df = sanitize_metadata_df(cached_df)
        print(f"Loaded cached metadata table from {METADATA_TABLE_PATH}")
        return cached_df

    client = OpenAI() if os.environ.get("OPENAI_API_KEY") else None
    records = []

    for image_path in image_paths:
        cache_path = metadata_cache_path(image_path)

        if cache_path.exists() and not force_refresh:
            record = json.loads(cache_path.read_text(encoding="utf-8"))
            record = normalize_metadata(record)
        else:
            if client is None:
                raise RuntimeError(
                    f"Missing cached metadata for {image_path.name}. Set OPENAI_API_KEY and rerun to create it."
                )
            record = analyze_image_with_openai(image_path, client)
            cache_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

        record["filename"] = image_path.name
        record["image_path"] = str(image_path)
        record["document"] = (
            f"{record['description']} Breed: {record['breed']}. Style: {record['style']}. "
            f"Setting: {record['setting']}. Activity: {record['activity']}. "
            f"Has text: {record['has_text']}. Visible text: {record['visible_text']}. {record['notes']}"
        ).strip()
        records.append(record)
        print(f"Loaded metadata for {image_path.name}")

    metadata_df = sanitize_metadata_df(pd.DataFrame(records))
    metadata_df.to_csv(METADATA_TABLE_PATH, index=False)
    print(f"Saved metadata table to {METADATA_TABLE_PATH}")
    return metadata_df


def load_or_create_embeddings(metadata_df, image_paths, force_refresh=False):
    if IMAGE_EMBEDDINGS_PATH.exists() and TEXT_EMBEDDINGS_PATH.exists() and not force_refresh:
        image_embeddings = np.load(IMAGE_EMBEDDINGS_PATH)
        text_embeddings = np.load(TEXT_EMBEDDINGS_PATH)
        print(f"Loaded cached image embeddings from {IMAGE_EMBEDDINGS_PATH}")
        print(f"Loaded cached text embeddings from {TEXT_EMBEDDINGS_PATH}")
        return image_embeddings, text_embeddings

    clip_model = SentenceTransformer(MULTIMODAL_MODEL_NAME)
    pil_images = [Image.open(path).convert("RGB") for path in image_paths]
    image_embeddings = clip_model.encode(
        pil_images,
        batch_size=8,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    text_model = SentenceTransformer(TEXT_MODEL_NAME)
    text_embeddings = text_model.encode(
        metadata_df["document"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    np.save(IMAGE_EMBEDDINGS_PATH, image_embeddings)
    np.save(TEXT_EMBEDDINGS_PATH, text_embeddings)
    print(f"Saved image embeddings to {IMAGE_EMBEDDINGS_PATH}")
    print(f"Saved text embeddings to {TEXT_EMBEDDINGS_PATH}")
    return image_embeddings, text_embeddings


def build_hybrid_index(force_refresh_metadata=False, force_refresh_embeddings=False):
    image_paths = sorted(DATA_DIR.glob("*.png"))
    metadata_df = load_or_create_metadata(image_paths, force_refresh=force_refresh_metadata)
    metadata_df = sanitize_metadata_df(metadata_df)

    image_embeddings, text_embeddings = load_or_create_embeddings(
        metadata_df,
        image_paths,
        force_refresh=force_refresh_embeddings,
    )

    metadata_df["image_vector"] = [vec.tolist() for vec in image_embeddings]
    metadata_df["text_vector"] = [vec.tolist() for vec in text_embeddings]
    metadata_df.to_json(HYBRID_RECORDS_PATH, orient="records", indent=2)
    print(f"Saved hybrid records to {HYBRID_RECORDS_PATH}")

    db = lancedb.connect(LANCEDB_DIR)
    table = db.create_table(TABLE_NAME, data=metadata_df.to_dict(orient="records"), mode="overwrite")
    print(f"Saved LanceDB table to {LANCEDB_DIR}")
    clip_model = SentenceTransformer(MULTIMODAL_MODEL_NAME)
    return table, metadata_df, clip_model


def normalize_similarity(distances):
    scores = 1.0 / (1.0 + distances)
    if len(scores) == 0:
        return scores
    min_score = scores.min()
    max_score = scores.max()
    if max_score - min_score < 1e-12:
        return np.ones_like(scores)
    return (scores - min_score) / (max_score - min_score)


def normalize_filter_string(filter_text):
    if not filter_text:
        return filter_text
    aliases = {
        "pencil_sketch": "sketch",
    }
    normalized = filter_text
    for raw_value, canonical_value in aliases.items():
        normalized = normalized.replace(f"'{raw_value}'", f"'{canonical_value}'")
    return normalized


HYBRID_TABLE = None
DOGS_DF = None
CLIP_MODEL = None
TEXT_MODEL = None


def get_text_model(local_files_only=True):
    global TEXT_MODEL
    if TEXT_MODEL is None:
        TEXT_MODEL = SentenceTransformer(TEXT_MODEL_NAME, local_files_only=local_files_only)
    return TEXT_MODEL


def embed_texts(texts, batch_size=32, show_progress=False, local_files_only=True):
    text_model = get_text_model(local_files_only=local_files_only)
    return text_model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )


def ensure_index_ready(force_refresh_metadata=False, force_refresh_embeddings=False):
    global HYBRID_TABLE, DOGS_DF, CLIP_MODEL
    if HYBRID_TABLE is None or DOGS_DF is None or CLIP_MODEL is None or force_refresh_metadata or force_refresh_embeddings:
        HYBRID_TABLE, DOGS_DF, CLIP_MODEL = build_hybrid_index(
            force_refresh_metadata=force_refresh_metadata,
            force_refresh_embeddings=force_refresh_embeddings,
        )
    return HYBRID_TABLE, DOGS_DF, CLIP_MODEL


def query_index(query, filter=None, k=5, candidate_k=30, image_weight=0.6, text_weight=0.4):
    table, dogs_df, clip_model = ensure_index_ready()
    filter = normalize_filter_string(filter)

    image_query_vector = clip_model.encode([query], convert_to_numpy=True)[0].tolist()
    text_query_vector = embed_texts([query], batch_size=1, show_progress=False, local_files_only=True)[0].tolist()

    image_search = table.search(image_query_vector, vector_column_name="image_vector")
    text_search = table.search(text_query_vector, vector_column_name="text_vector")

    if filter:
        image_search = image_search.where(filter)
        text_search = text_search.where(filter)

    image_df = image_search.limit(candidate_k).to_pandas()
    text_df = text_search.limit(candidate_k).to_pandas()

    image_scores = dict(zip(image_df["filename"], normalize_similarity(image_df["_distance"].to_numpy())))
    text_scores = dict(zip(text_df["filename"], normalize_similarity(text_df["_distance"].to_numpy())))

    candidate_filenames = sorted(set(image_scores) | set(text_scores))
    if not candidate_filenames:
        return []

    merged = dogs_df[dogs_df["filename"].isin(candidate_filenames)].copy()
    merged["image_score"] = merged["filename"].map(image_scores).fillna(0.0)
    merged["text_score"] = merged["filename"].map(text_scores).fillna(0.0)
    merged["score"] = image_weight * merged["image_score"] + text_weight * merged["text_score"]
    merged = merged.sort_values(["score", "image_score", "text_score"], ascending=False).head(k)

    columns = [
        "filename",
        "breed",
        "style",
        "setting",
        "activity",
        "has_text",
        "visible_text",
        "likely_ai_generated",
        "description",
        "score",
        "image_score",
        "text_score",
    ]
    return merged[columns].to_dict(orient="records")

table, dogs_df, clip_model = ensure_index_ready()