"""Vérifie l'installation (fourni) : python src/check_setup.py"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
PAQUETS = ["langgraph", "langchain", "langchain_openai", "pydantic", "dotenv", "pandas", "plotly",
           "streamlit", "chromadb", "pypdf", "mcp", "langchain_mcp_adapters"]

manquants = [p for p in PAQUETS if importlib.util.find_spec(p) is None]
if manquants:
    sys.exit(f"[manquant] {', '.join(manquants)} -> python -m pip install -r requirements.txt")

from openai import APIStatusError  # noqa: E402

from llm import get_llm  # noqa: E402

try:
    print("Réponse du modèle :", get_llm(timeout=30, max_tokens=8, max_retries=0).invoke("Réponds uniquement par le mot OK.").content)
    print("OK : l'environnement est prêt.")
except APIStatusError as erreur:
    sys.exit(f"[erreur] L’API du modèle a refusé l’appel (HTTP {erreur.status_code}).")
except Exception as erreur:  # noqa: BLE001
    sys.exit(f"[erreur] Appel au modèle impossible. {erreur}")
