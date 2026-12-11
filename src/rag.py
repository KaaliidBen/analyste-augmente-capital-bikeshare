"""Indexation du corpus et recherche sémantique.

    python src/rag.py
"""
import os
import re
from functools import cache
from hashlib import sha256
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader

RACINE = Path(__file__).resolve().parent.parent
INDEX = RACINE / "chroma_db"
MODELE = "intfloat/multilingual-e5-small"
FICHIER_MODELE = "onnx/model.onnx"
TAILLE, RECOUVREMENT = 800, 150
MAX_RESULTATS = 8
MAX_REQUETE = 500
SCORE_MIN = 0.80


def _dossier_corpus() -> Path:
    load_dotenv(RACINE / ".env")
    return RACINE / (os.getenv("CORPUS_DIR") or "data/corpus")


def _fichiers(dossier: Path) -> list[Path]:
    return sorted(
        fichier for fichier in dossier.iterdir()
        if fichier.is_file() and fichier.suffix.lower() in {".pdf", ".txt"}
    )


def extraire_textes(dossier: Path) -> list[dict]:
    """Renvoie le texte de chaque page PDF et de chaque fichier TXT non vide."""
    textes = []
    for fichier in _fichiers(dossier):
        if fichier.suffix.lower() == ".pdf":
            pages = (
                (numero, page.extract_text() or "")
                for numero, page in enumerate(PdfReader(fichier).pages, start=1)
            )
        else:
            pages = [(None, fichier.read_text(encoding="utf-8-sig"))]

        for page, texte in pages:
            if texte.strip():
                textes.append({"texte": texte, "source": fichier.name, "page": page})
    return textes


def decouper(texte: str, taille: int = TAILLE, recouvrement: int = RECOUVREMENT) -> list[str]:
    """Découpe un texte par caractères en conservant un recouvrement entre morceaux."""
    if not 0 <= recouvrement < taille:
        raise ValueError("Le recouvrement doit être positif ou nul et inférieur à la taille.")

    texte = " ".join(texte.split())
    morceaux = []
    debut = 0
    while debut < len(texte):
        fin = min(debut + taille, len(texte))
        morceaux.append(texte[debut:fin].strip())
        if fin == len(texte):
            break
        debut = fin - recouvrement
    return morceaux


def _nom_collection(dossier: Path) -> str:
    """Lie la collection au contenu du corpus et aux paramètres d'indexation."""
    empreinte = sha256(f"{MODELE}:{FICHIER_MODELE}:{TAILLE}:{RECOUVREMENT}".encode())
    for fichier in _fichiers(dossier):
        empreinte.update(fichier.name.encode())
        empreinte.update(sha256(fichier.read_bytes()).digest())
    return f"documentation-{empreinte.hexdigest()[:20]}"


@cache
def _client():
    import chromadb

    return chromadb.PersistentClient(path=str(INDEX))


@cache
def _modele(hors_ligne: bool):
    from onnxruntime import InferenceSession, SessionOptions
    from tokenizers import Tokenizer

    dossier = INDEX / "models"
    fichiers_absents = [
        nom for nom in ("tokenizer.json", FICHIER_MODELE) if not (dossier / nom).is_file()
    ]
    if fichiers_absents:
        if hors_ligne:
            raise RuntimeError("Modèle local absent. Lancez python src/rag.py.")
        from huggingface_hub import hf_hub_download

        for nom in fichiers_absents:
            hf_hub_download(repo_id=MODELE, filename=nom, local_dir=dossier)

    tokenizer = Tokenizer.from_file(str(dossier / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    tokenizer.enable_truncation(max_length=512)

    session_options = SessionOptions()
    session_options.intra_op_num_threads = 2
    session = InferenceSession(
        str(dossier / FICHIER_MODELE),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def _encoder(textes: list[str], hors_ligne: bool) -> list[list[float]]:
    """Encode par lots, puis moyenne et normalise les vecteurs des tokens utiles."""
    import numpy as np

    tokenizer, session = _modele(hors_ligne)
    vecteurs = []
    for debut in range(0, len(textes), 16):
        lot = tokenizer.encode_batch(textes[debut:debut + 16])
        masques = np.array([tokens.attention_mask for tokens in lot], dtype=np.int64)
        ids = np.array([tokens.ids for tokens in lot], dtype=np.int64)
        types = np.array([tokens.type_ids for tokens in lot], dtype=np.int64)
        entrees = {"input_ids": ids, "attention_mask": masques, "token_type_ids": types}
        sorties, = session.run(["last_hidden_state"], entrees)
        moyennes = (sorties * masques[..., None]).sum(axis=1) / masques.sum(axis=1, keepdims=True)
        normalises = moyennes / np.linalg.norm(moyennes, axis=1, keepdims=True)
        vecteurs.extend(normalises.tolist())
    return vecteurs


def indexer(dossier: Path | None = None) -> int:
    """Encode les passages du corpus et construit leur index Chroma persistant."""
    dossier = dossier if dossier is not None else _dossier_corpus()
    nom_collection = _nom_collection(dossier)
    passages = []
    metadonnees = []
    for document in extraire_textes(dossier):
        for morceau in decouper(document["texte"]):
            passages.append(morceau)
            source = {"source": document["source"]}
            if document["page"] is not None:
                source["page"] = document["page"]
            metadonnees.append(source)

    if not passages:
        raise ValueError(f"Aucun texte à indexer dans {dossier}.")

    collection = _client().get_or_create_collection(
        name=nom_collection,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )
    _modele(False)
    if collection.count() != len(passages):
        vecteurs = _encoder([f"passage: {texte}" for texte in passages], hors_ligne=False)
        collection.upsert(
            ids=[str(i) for i in range(len(passages))],
            documents=passages,
            metadatas=metadonnees,
            embeddings=vecteurs,
        )
    return len(passages)


def chercher(requete: str, k: int = 4) -> list[dict]:
    """Retourne les passages les plus proches avec leur source et leur score cosinus."""
    requete = " ".join(requete.split())
    if not requete or len(requete) > MAX_REQUETE:
        raise ValueError(f"La question doit contenir de 1 à {MAX_REQUETE} caractères.")

    from chromadb.errors import NotFoundError

    nom_collection = _nom_collection(_dossier_corpus())
    try:
        collection = _client().get_collection(name=nom_collection, embedding_function=None)
    except NotFoundError as erreur:
        raise RuntimeError("Index absent ou corpus modifié. Lancez python src/rag.py.") from erreur

    nombre = min(max(k, 1), MAX_RESULTATS, collection.count())
    if nombre == 0:
        raise RuntimeError("L'index est vide. Lancez python src/rag.py.")

    vecteur = _encoder([f"query: {requete}"], hors_ligne=True)
    options = {
        "query_embeddings": vecteur,
        "n_results": nombre,
        "include": ["documents", "metadatas", "distances"],
    }
    mots = re.findall(r"\b[a-zA-Z][a-zA-Z0-9_]*\b", requete)
    definitions = None
    if mots:
        motif = rf"(?i)(?:^|[-+]\s+)(?:{'|'.join(mots)})\s*:"
        definitions = collection.query(
            **options, where={"source": "Readme.txt"}, where_document={"$regex": motif}
        )

    correspondance_exacte = bool(definitions and definitions["ids"][0])
    resultats = definitions if correspondance_exacte else collection.query(**options)

    passages = []
    for texte, meta, distance in zip(
        resultats["documents"][0], resultats["metadatas"][0], resultats["distances"][0]
    ):
        score = 1 - distance
        if correspondance_exacte or score >= SCORE_MIN:
            source, page = meta["source"], meta.get("page")
            citation = f"{source}, p. {page}" if page is not None else source
            passages.append({
                "texte": texte,
                "source": source,
                "page": page,
                "citation": citation,
                "score": round(score, 4),
            })
    return passages


if __name__ == "__main__":
    print(indexer(), "morceaux indexés")
