"""Interface Streamlit de l'assistant Capital Bikeshare."""
import asyncio
from pathlib import Path
from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from openai import RateLimitError
from plotly.io import from_json

from graph import construire_graphe

st.set_page_config(page_title="Capital Bikeshare", page_icon="🚲", layout="wide")


@st.cache_resource
def graphe_assistant():
    return asyncio.run(construire_graphe())


if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid4().hex

try:
    graphe = graphe_assistant()
except RuntimeError as erreur:
    st.error(str(erreur))
    st.stop()

config = {"configurable": {"thread_id": st.session_state.thread_id}}
etat = graphe.get_state(config)
interruptions = [pause for tache in etat.tasks for pause in tache.interrupts]
apercu = interruptions[0].value if interruptions else None


def envoyer(entree):
    try:
        with st.spinner("Traitement de la demande…"):
            resultat = asyncio.run(graphe.ainvoke(entree, config))
    except RateLimitError:
        st.error("Limite de l’API atteinte (HTTP 429). Attendez le renouvellement du quota, puis réessayez.")
        return
    except Exception as erreur:
        st.error(f"{type(erreur).__name__} : {erreur}")
        return
    if resultat.get("dashboard"):
        st.session_state.export = (resultat["dashboard"], resultat["figures"])
    st.rerun()


st.title("Capital Bikeshare")
st.caption("Analyste de données augmenté · Washington, 2011–2012")

with st.sidebar:
    if st.button("Nouvelle conversation", width="stretch"):
        st.session_state.thread_id = uuid4().hex
        st.session_state.pop("export", None)
        st.rerun()
    st.markdown("**Questions à essayer**")
    st.markdown(
        "- Que signifie la colonne `workingday` ?\n"
        "- Quel est le nombre moyen de locations par heure observée les jours ouvrés ?\n"
        "- Fais un dashboard sur les horaires et les classes météo."
    )

for message in etat.values.get("messages", []):
    if isinstance(message, (HumanMessage, AIMessage)) and message.text:
        with st.chat_message("user" if isinstance(message, HumanMessage) else "assistant"):
            st.markdown(message.text)

if apercu:
    st.subheader("Aperçu à valider")
    for indice, figure in enumerate(apercu["figures"]):
        st.plotly_chart(from_json(figure), key=f"apercu-{apercu['revision']}-{indice}")
    with st.expander("Code Plotly"):
        st.code(apercu["code"], language="python")
    with st.form("validation"):
        remarque = st.text_area("Remarque pour modifier le tableau de bord", max_chars=1000)
        valider, modifier, annuler = st.columns(3)
        approuve = valider.form_submit_button("Valider", type="primary")
        corriger = modifier.form_submit_button("Demander une correction")
        rejeter = annuler.form_submit_button("Annuler")
    if approuve or rejeter:
        envoyer(Command(resume={"action": "valider" if approuve else "annuler"}))
    elif corriger:
        if remarque.strip():
            envoyer(Command(resume={"action": "modifier", "remarque": remarque}))
        else:
            st.warning("Saisis une remarque pour demander une correction.")

if st.session_state.get("export"):
    chemin, figures = st.session_state.export
    fichier = Path(chemin)
    if fichier.is_file():
        with st.expander("Dernier tableau de bord validé", expanded=not apercu):
            for indice, figure in enumerate(figures):
                st.plotly_chart(from_json(figure), key=f"export-{indice}")
            st.download_button(
                "Télécharger le tableau de bord", fichier.read_bytes(),
                file_name=fichier.name, mime="text/html",
            )

if question := st.chat_input("Pose une question sur Capital Bikeshare", disabled=bool(apercu), max_chars=1500):
    envoyer({"messages": [{"role": "user", "content": question}]})
