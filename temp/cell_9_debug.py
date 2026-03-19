# Build the index, define a display helper, and run the Part 4 example queries

table, dogs_df, clip_model = ensure_index_ready()
print(f"Indexed {len(dogs_df)} images into LanceDB table '{TABLE_NAME}'.")
display(dogs_df[["filename", "breed", "style", "setting", "activity", "has_text"]].head())


def display_results(results):
    if not results:
        print("No results found.")
        return

    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4))
    if len(results) == 1:
        axes = [axes]

    for ax, row in zip(axes, results):
        ax.imshow(Image.open(row["image_path"]))
        ax.set_title(
            f"{row['filename']}\nscore={row['score']:.3f}\n{row['breed']} | {row['style']}",
            fontsize=9,
        )
        ax.axis("off")

    plt.tight_layout()

    results_df = pd.DataFrame(results)[[
        "filename",
        "breed",
        "style",
        "setting",
        "activity",
        "has_text",
        "likely_ai_generated",
        "score",
        "image_score",
        "text_score",
    ]].rename(columns={"score": "hybrid_score"})
    display(results_df)

def query_index(query, filter=None, k=5, candidate_k=30, image_weight=0.6, text_weight=0.4):
    table, dogs_df, clip_model = ensure_index_ready()
    filter = normalize_filter_string(filter)

    image_query_vector = clip_model.encode([query], convert_to_numpy=True)[0].tolist()
    text_query_vector = batch_embed_local([query], model_name=TEXT_MODEL_NAME, batch_size=1, show_progress=False)[0].tolist()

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


def query_index_with_paths(query, filter=None, k=5):
    rows = query_index(query, filter=filter, k=k)
    enriched = []
    for row in rows:
        row = dict(row)
        row["image_path"] = str(DATA_DIR / row["filename"])
        enriched.append(row)
    return enriched


example_queries = [
    ("a happy dog at the beach", None, 5),
    ("a dog sitting in a cafe", None, 5),
    ("a pencil drawing of a dog", None, 5),
    ("dog", "breed = 'corgi'", 20),
    ("dog", "style = 'cartoon'", 20),
    ("dog", "setting = 'living_room'", 20),
    ("dog", "activity = 'eating'", 20),
    ("dog in the snow", "breed = 'husky'", 5),
    ("cute dog posing", "style = 'pencil_sketch'", 5),
    ("running on the beach", "breed = 'dalmatian'", 5),
]

for query, filter_text, k in example_queries:
    print(f"\nQuery: {query}")
    print(f"Filter: {filter_text}")
    print(f"Top k: {k}")
    results = query_index_with_paths(query, filter=filter_text, k=k)
    display_results(results)
