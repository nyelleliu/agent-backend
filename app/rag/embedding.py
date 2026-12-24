import os


def open_collection(client, base_name: str, model: str | None = None):
    """EMBEDDING_MODEL 为空时沿用 Chroma 默认模型；不同模型使用不同 collection。"""
    model = model if model is not None else os.getenv("EMBEDDING_MODEL", "")
    if not model:
        return client.get_or_create_collection(name=base_name)

    from chromadb.utils import embedding_functions

    fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=model, normalize_embeddings=True
    )
    slug = "".join(c if c.isalnum() else "-" for c in model).strip("-")[-40:]
    return client.get_or_create_collection(
        name=f"{base_name}-{slug.strip('-')}", embedding_function=fn
    )
