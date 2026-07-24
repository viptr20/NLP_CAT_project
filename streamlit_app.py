import os
import requests
import streamlit as st
import pandas as pd


DEFAULT_API_BASE = os.getenv("SAUDIAL_API_BASE", "http://localhost:8000")
APPROVED_CSV_PATH = "approved_translations.csv"

MODE_LABELS = {
    "baseline": "Baseline: TM + OPUS-MT (без metadata)",
    "proposed_nmt": "Proposed – NMT: TM + OPUS-MT + metadata + incremental adaptation",
    "proposed_llm": "Proposed – LLM: LLM TM + MT + metadata (prompt-based hybrid)",
}


def suggest_url(api_base: str) -> str:
    return api_base.rstrip("/") + "/suggest_translation"


def export_url(api_base: str) -> str:
    return api_base.rstrip("/") + "/export_tm_csv"


def modes_url(api_base: str) -> str:
    return api_base.rstrip("/") + "/available_modes"


def fetch_modes(api_base: str):
    try:
        resp = requests.get(modes_url(api_base), timeout=10)
        resp.raise_for_status()
        data = resp.json()
        modes = {m["value"]: m["label"] for m in data.get("modes", []) if "value" in m and "label" in m}
        return modes or MODE_LABELS
    except Exception:
        return MODE_LABELS


def call_backend(api_base: str, mode: str, payload: dict):
    resp = requests.post(
        suggest_url(api_base),
        params={"mode": mode},
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def export_tm(api_base: str):
    resp = requests.get(export_url(api_base), timeout=60)
    resp.raise_for_status()
    return resp.content


def load_uploaded_table(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return None


def extract_row_defaults(row):
    def g(*keys, default=""):
        for key in keys:
            if key in row and pd.notna(row[key]):
                return str(row[key])
        return default

    age_value = 12
    for key in ["Age Rating", "age_rating"]:
        if key in row and pd.notna(row[key]):
            try:
                age_value = int(row[key])
            except Exception:
                pass
            break

    return {
        "source_text": g("English Text", "english_text", "source_text"),
        "dialect": g("Dialect", "dialect"),
        "scenario": g("Scenario", "scenario"),
        "game_type": g("Game Type", "game_type"),
        "tone": g("Tone", "tone"),
        "age_rating": age_value,
    }


def init_state():
    defaults = {
        "source_text": "",
        "dialect": "",
        "scenario": "",
        "game_type": "",
        "tone": "",
        "age_rating": 12,
        "last_payload": None,
        "last_response": None,
        "last_mode": None,
        "tm_export": None,
        "proposed_translation": "",
        "edited_translation": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def append_approved_translation(row_dict: dict, csv_path: str = APPROVED_CSV_PATH):
    df = pd.DataFrame([row_dict])
    file_exists = os.path.isfile(csv_path)
    df.to_csv(
        csv_path,
        mode="a" if file_exists else "w",
        header=not file_exists,
        index=False,
        encoding="utf-8",
    )


st.set_page_config(page_title="SauDial CAT Demo", layout="wide")
init_state()

st.title("SauDial Game Localization CAT – Demo")
st.caption("Streamlit фронтенд с избор на режим, импорт на файл, експорт на TM и редакция на предложения превод.")


st.sidebar.header("Settings")
api_base = st.sidebar.text_input("API base URL", value=DEFAULT_API_BASE)
available_modes = fetch_modes(api_base)

mode = st.sidebar.selectbox(
    "Experiment mode",
    options=list(available_modes.keys()),
    format_func=lambda x: available_modes.get(x, x),
)
st.sidebar.info("Избраният режим се подава към FastAPI като query параметър ?mode=...")

st.sidebar.markdown("---")
st.sidebar.subheader("TM export (full memory)")

if st.sidebar.button("Export full TM"):
    try:
        st.session_state["tm_export"] = export_tm(api_base)
        st.sidebar.success("Full TM export ready.")
    except Exception as e:
        st.sidebar.error(f"TM export failed: {e}")

if st.session_state.get("tm_export"):
    st.sidebar.download_button(
        label="Download full SauDial TM CSV",
        data=st.session_state["tm_export"],
        file_name="SauDial_TM_all.csv",
        mime="text/csv",
    )


st.subheader("Import file (optional)")
uploaded_file = st.file_uploader(
    "Upload .xlsx, .csv, or .txt with dialogue segments",
    type=["xlsx", "xls", "csv", "txt"],
)

if uploaded_file is not None:
    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        imported_text = uploaded_file.read().decode("utf-8", errors="ignore")
        st.session_state["source_text"] = imported_text
        st.success("Text file loaded into source field.")
        st.text_area("Imported text preview", imported_text, height=150, disabled=True)
    else:
        imported_df = load_uploaded_table(uploaded_file)
        if imported_df is not None:
            st.markdown("Preview of imported table:")
            st.dataframe(imported_df.head(20), use_container_width=True)

            row_index = st.number_input(
                "Select row index (0-based)",
                min_value=0,
                max_value=max(len(imported_df) - 1, 0),
                value=0,
                step=1,
            )

            if st.button("Load selected row"):
                imported_row = imported_df.iloc[int(row_index)]
                defaults = extract_row_defaults(imported_row)
                for k, v in defaults.items():
                    st.session_state[k] = v
                st.success("Selected row loaded into input form.")


st.subheader("Translation request")
col1, col2, col3 = st.columns(3)

with col1:
    target_language = st.selectbox(
        "Target language",
        ["msa", "dialect"],
        index=0,
        format_func=lambda x: {
            "msa": "MSA (Arabic)",
            "dialect": "Dialect (Najdi/Hijazi/Eastern/Southern)",
        }.get(x, x),
    )
    st.text_input("Dialect", key="dialect")

with col2:
    st.text_input("Scenario", key="scenario")
    st.text_input("Game type", key="game_type")

with col3:
    st.text_input("Tone", key="tone")
    st.number_input(
        "Age rating",
        min_value=3,
        max_value=18,
        step=1,
        key="age_rating",
    )

st.text_area(
    "Source text (English)",
    key="source_text",
    height=160,
)

if st.button("Suggest translation", type="primary"):
    if not st.session_state["source_text"].strip():
        st.warning("Please enter source text or import from file.")
    else:
        payload = {
            "source_text": st.session_state["source_text"],
            "target_language": target_language,
            "dialect": st.session_state["dialect"] or None,
            "scenario": st.session_state["scenario"] or None,
            "game_type": st.session_state["game_type"] or None,
            "tone": st.session_state["tone"] or None,
            "age_rating": int(st.session_state["age_rating"]) if st.session_state["age_rating"] else None,
        }
        try:
            with st.spinner("Calling backend..."):
                data = call_backend(api_base, mode, payload)

            st.session_state["last_payload"] = payload
            st.session_state["last_response"] = data
            st.session_state["last_mode"] = mode
            st.session_state["proposed_translation"] = data.get("proposed_translation", "")
            st.session_state["edited_translation"] = data.get("proposed_translation", "")
        except Exception as e:
            st.error(f"Backend call failed: {e}")


if st.session_state.get("last_response") is not None:
    data = st.session_state["last_response"]

    st.subheader("Proposed translation")
    st.text_area(
        "Edit translation",
        key="edited_translation",
        height=140,
        label_visibility="collapsed",
    )
    st.caption(f"Model: {data.get('model_used', 'unknown')}")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Reset to suggested translation"):
            st.session_state["edited_translation"] = st.session_state.get("proposed_translation", "")
            st.rerun()
    with col_b:
        st.download_button(
            "Download edited translation",
            data=st.session_state.get("edited_translation", ""),
            file_name="edited_translation.txt",
            mime="text/plain",
        )

    st.subheader("Retrieved SauDial segments (top-k)")
    segs = data.get("retrieved_segments", []) or []

    if segs:
        rows = []
        for seg in segs:
            rows.append(
                {
                    "Score": round(seg.get("score", 0.0), 3),
                    "Dialect": seg.get("dialect", ""),
                    "Scenario": seg.get("scenario", ""),
                    "Game Type": seg.get("game_type", ""),
                    "Tone": seg.get("tone", ""),
                    "Age": seg.get("age_rating", ""),
                    "English": seg.get("english_text", ""),
                    "MSA": seg.get("msa_translation", ""),
                    "Dialect Translation": seg.get("dialect_translation", ""),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No retrieved segments returned.")


st.markdown("---")
st.subheader("Approval")

if st.session_state.get("last_response") is not None:
    if st.session_state.get("edited_translation", ""):
        st.write("Текущ превод за одобряване:")
        st.code(st.session_state["edited_translation"], language="text")

        if st.button("Одобри този превод"):
            try:
                payload = st.session_state.get("last_payload", {}) or {}
                mode_used = st.session_state.get("last_mode", mode)

                row = {
                    "source_text": payload.get("source_text", ""),
                    "target_language": payload.get("target_language", ""),
                    "dialect": payload.get("dialect", ""),
                    "scenario": payload.get("scenario", ""),
                    "game_type": payload.get("game_type", ""),
                    "tone": payload.get("tone", ""),
                    "age_rating": payload.get("age_rating", ""),
                    "mode": mode_used,
                    "suggested_translation": st.session_state.get("proposed_translation", ""),
                    "approved_translation": st.session_state.get("edited_translation", ""),
                }

                append_approved_translation(row, APPROVED_CSV_PATH)
                st.success(f"Одобреният превод е записан в {APPROVED_CSV_PATH}.")
            except Exception as e:
                st.error(f"Грешка при запис в {APPROVED_CSV_PATH}: {e}")
    else:
        st.info("Няма наличен предложен превод за одобряване.")
else:
    st.info("Първо извикай 'Suggest translation', за да има какво да одобриш.")