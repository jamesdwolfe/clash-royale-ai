"""Supplement pinned vision embeddings with versioned public card-art references.

These are reference images, not reviewed emulator crops or a perception benchmark.
Installation is explicit; live inference never downloads assets.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path

import cv2
import httpx
import numpy as np

from royale import store
from royale.cards import CARDS, CATALOG_VERSION

SCHEMA = "public-card-art-references-v1"
MANIFEST = "catalog-card-art.json"


def load(vision):
    manifest = store.read_json(vision.directory / MANIFEST)
    if manifest is None:
        return
    from royale.learned_vision import FILES
    path = store.contained(vision.directory, manifest.get("file", "invalid"))
    if (manifest.get("schema") != SCHEMA or manifest.get("catalog") != CATALOG_VERSION
            or manifest.get("embedder_sha256") != FILES["card_embedder.onnx"]
            or not path.is_file() or store.sha256(path) != manifest.get("sha256")):
        raise ValueError("Supplemental card-art integrity mismatch; reinstall card references")
    with np.load(path, allow_pickle=False) as data:
        names, vectors = data["names"].tolist(), data["vectors"].astype(np.float32)
    if (not names or len(names) != len(set(names)) or set(names) - CARDS.keys()
            or vectors.shape != (len(names), vision.vectors.shape[1])
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
            or names != [entry.get("card") for entry in manifest.get("sources", [])]):
        raise ValueError("Invalid supplemental card-art identities or embeddings")
    vision.names.extend(names)
    vision.vectors = np.concatenate([vision.vectors, vectors])


def install(vision):
    """Build only absent forms using the already verified, frozen card embedder."""
    from royale.learned_vision import FILES
    # Include previous supplemental identities when rebuilding so one manifest
    # always describes the entire supplement, not just the latest additions.
    previous = store.read_json(vision.directory / MANIFEST, {})
    names = sorted((CARDS.keys() - set(vision.names))
                   | {entry["card"] for entry in previous.get("sources", [])})
    if set(names) - CARDS.keys():
        raise ValueError("Supplement contains an unknown card; review its manifest before reinstalling")
    if not names:
        return {"cards": 0, "already_covered": True}

    def fetch(card):
        url = f"https://cdn.royaleapi.com/static/img/cards-150/{card}.png"
        with httpx.Client(follow_redirects=True, timeout=20) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                raw = bytearray()
                for chunk in response.iter_bytes():
                    raw.extend(chunk)
                    if len(raw) > 1024 * 1024:
                        raise ValueError("Card reference exceeds size limit: " + card)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (180, 150):
            raise ValueError("Unexpected card reference geometry: " + card)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), {
            "card": card, "url": url, "sha256": hashlib.sha256(raw).hexdigest()}

    with ThreadPoolExecutor(max_workers=4) as pool:
        references = list(pool.map(fetch, names))
    vectors = vision.run("card_embedder", [image for image, _ in references])[0].astype(np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (lengths <= 0).any():
        raise ValueError("Invalid reference embeddings")
    vectors /= lengths
    buffer = io.BytesIO()
    np.savez_compressed(buffer, names=np.array(names), vectors=vectors)
    raw = buffer.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    path = Path(vision.directory) / f"catalog-card-art-{digest[:16]}.npz"
    path.write_bytes(raw)
    manifest = {"schema": SCHEMA, "catalog": CATALOG_VERSION, "file": path.name,
                "sha256": digest, "embedder_sha256": FILES["card_embedder.onnx"],
                "created_at": store.utc(), "sources": [source for _, source in references],
                "label_kind": "public_card_art_reference", "real_frame_validated": False}
    store.atomic_json(vision.directory / MANIFEST, manifest)
    return {"cards": len(names), "manifest": str(vision.directory / MANIFEST)}
