"""
Streamlit test panel for the Barcelona Trees API.

Usage (from the project folder, with the virtual environment activated,
and the API already running in another terminal with python src/api.py):
    streamlit run src/panel.py

How Streamlit works, in short: every time the user does something (presses a
button, picks an option...), Streamlit runs this whole file again from top to
bottom. That "rerun" is why this panel:
  - keeps the API's answer in st.session_state, so it is not lost on the next rerun
  - caches data that does not change (st.cache_data), so it is not read again on every rerun
  - sends the photo inside a form, so it only goes to the API when "Identify" is pressed
  - remembers the simulated location, so it does not jump to another tree on every rerun
It also saves every identification in data/history.csv, so the History tab still shows
them after the page is reloaded or the panel is restarted (st.session_state cannot do that).
The Chat tab answers questions about the trees with simple rules written in src/chatbot.py.
"""
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# Our own file src/chatbot.py. "streamlit run src/panel.py" adds the src folder to Python's
# search path, so it can be imported like any library
from chatbot import WELCOME, answer

# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------
API_URL = "http://localhost:5000"                        # the FastAPI server of src/api.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # project folder, wherever the terminal is
DOCS = PROJECT_ROOT / "docs"                             # charts made by the notebooks
SPECIES_INFO_PATH = PROJECT_ROOT / "data" / "species_info.csv"
# Barcelona's tree inventory (Open Data BCN), the same three files as notebook 01.
# They are not in Git: see data/README.md to download them
RAW = PROJECT_ROOT / "data" / "raw"
INVENTORY_FILES = [RAW / "arbrat_viari.csv",    # street trees
                   RAW / "arbrat_zona.csv",     # zone trees
                   RAW / "arbrat_parcs.csv"]    # park trees
MAX_BYTES = 10 * 1024 * 1024                             # same limit as the API: 10 MB
HISTORY_PATH = PROJECT_ROOT / "data" / "history.csv"     # every identification, kept between sessions (not in Git)
PLACA_CATALUNYA = (41.3870, 2.1701)                      # starting point for typed coordinates

st.set_page_config(page_title="Barcelona Trees", page_icon="🌳", layout="wide")

# ---------------------------------------------------------------------------
# 2. Session state: what this browser tab remembers between reruns
# ---------------------------------------------------------------------------
# Each browser tab is a separate session with its own st.session_state (like a dictionary).
# Reloading the page starts a new session, which starts empty again.
FIRST_CHAT = [{"role": "assistant", "content": WELCOME}]     # the chatbot starts by saying hello
for key, empty_value in {"result": None, "photo": None, "history": [], "sim_point": None,
                         "chat": list(FIRST_CHAT)}.items():      # list(): a copy, so FIRST_CHAT never changes
    if key not in st.session_state:                      # only the first time in this session
        st.session_state[key] = empty_value
# "result":  last answer of POST /process
# "photo":   bytes of the photo of that answer, to show it next to the answer
# "history": one row per photo identified in this session
# "sim_point": (latitude, longitude) of the tree chosen for the simulated location
# "chat":    the messages of the Chat tab, each one {"role": "user" or "assistant", "content": text}


# ---------------------------------------------------------------------------
# 3. Talking to the API. Streamlit's server is a client of the API, like Unity
# ---------------------------------------------------------------------------
def check_api():
    """GET /: the API's status (a dictionary), or None if the API is not running."""
    try:
        answer = requests.get(f"{API_URL}/", timeout=3)
        answer.raise_for_status()                        # an error code (like 500) becomes an exception
        return answer.json()
    except requests.exceptions.RequestException:         # no connection, timeout or error code
        return None


@st.cache_data(ttl=600)
def get_species():
    """
    GET /species: the 15 species the model knows, most common first, as a table.
    st.cache_data keeps the result for 10 minutes (ttl=600 s) and returns it in the next
    reruns without asking the API again, because the list only changes with a new model.
    If the request fails, nothing is cached and the next rerun tries again.
    """
    answer = requests.get(f"{API_URL}/species", params={"sort": "trees"}, timeout=5)
    answer.raise_for_status()
    return pd.DataFrame(answer.json())


def identify(photo, point=None):
    """
    POST /process with the photo, like the Unity app, and the location if there is one.
    Returns (answer, None) or (None, error message).
    """
    # Multipart form field "file": file name, bytes and type (image/jpeg, image/png)
    files = {"file": (photo.name, photo.getvalue(), photo.type)}
    # Optional form fields lat and lon. Without them the API answers from the photo only
    data = {"lat": point[0], "lon": point[1]} if point else None
    try:
        answer = requests.post(f"{API_URL}/process", files=files, data=data, timeout=30)
    except requests.exceptions.Timeout:                  # the API is running but did not answer in time
        return None, "The API took more than 30 seconds to answer. Try again."
    except requests.exceptions.ConnectionError:          # nothing is listening on port 5000
        return None, "Could not connect to the API. Start it in another terminal with: python src/api.py"
    except requests.exceptions.RequestException:         # any other problem with the request
        return None, "The request to the API failed."

    if answer.status_code in (400, 413):                 # errors the API explains in its "detail" field
        return None, f"The API could not use this file: {answer.json()['detail']}"
    if answer.status_code == 422:                        # the request did not have the expected shape
        return None, "The request did not have the format the API expects (form field 'file', lat and lon)."
    if not answer.ok:                                    # any other error code, such as 500
        return None, f"The API answered with an error (HTTP {answer.status_code})."
    return answer.json(), None


# ---------------------------------------------------------------------------
# 4. Local data (read from disk, not from the API)
# ---------------------------------------------------------------------------
def base_species(name):
    """Same rule as notebook 01: keep genus + species (+ "x" for hybrids), drop the variety."""
    parts = name.replace("×", "x").split()
    if len(parts) >= 3 and parts[1] == "x":              # hybrids like "Platanus x acerifolia"
        return " ".join(parts[:3])
    return " ".join(parts[:2])


@st.cache_data
def load_inventory():
    """
    Read the city's tree inventory (222,975 trees) and keep the 15 species of the model.
    Reading the three CSV files takes a few seconds, so st.cache_data does it only once:
    the next reruns, and other browser tabs, get the saved table.
    """
    columns = ["cat_nom_cientific", "latitud", "longitud"]      # only what the map needs
    # Read each file and stack them into one table, like notebook 01
    trees = pd.concat([pd.read_csv(f, usecols=columns) for f in INVENTORY_FILES], ignore_index=True)
    trees = trees.dropna()                               # a tree without coordinates cannot go on the map
    trees["species"] = trees["cat_nom_cientific"].apply(base_species)
    model_species = pd.read_csv(SPECIES_INFO_PATH)["species"].str.replace("_", " ")
    return trees[trees["species"].isin(model_species)]   # only the species the model knows


def pick_tree():
    """
    Callback of the species list and the "Another tree" button: put the simulated user next to
    a random inventory tree of the chosen species, as if they were standing there with the phone.
    A callback runs before the rerun, so the new point is already there when the page is drawn.
    """
    trees = load_inventory()
    same_species = trees[trees["species"] == st.session_state["sim_species"]]
    tree = same_species.sample(1).iloc[0]                # a different random tree every time
    st.session_state["sim_point"] = (float(tree["latitud"]), float(tree["longitud"]))


def show_place(point, metres=60):
    """A small map: the user's point in red and the inventory trees of the 15 species around it in green."""
    lat, lon = point
    trees = load_inventory()
    # A square of about 120 x 120 m centred on the point (1 degree of latitude is ~111 km)
    dlat = metres / 111_320
    dlon = dlat / 0.75                                   # degrees of longitude are ~25% shorter in Barcelona
    around = trees[trees["latitud"].between(lat - dlat, lat + dlat)
                   & trees["longitud"].between(lon - dlon, lon + dlon)]
    dots = pd.concat([
        pd.DataFrame({"lat": around["latitud"], "lon": around["longitud"], "color": "#2e7d32", "size": 2.0}),
        pd.DataFrame({"lat": [lat], "lon": [lon], "color": ["#d62728"], "size": [4.0]}),   # drawn last, on top
    ], ignore_index=True)
    # color and size are column names: each dot takes its own colour and radius (in metres)
    st.map(dots, latitude="lat", longitude="lon", color="color", size="size", zoom=17, height=260)


# ---------------------------------------------------------------------------
# 5. History saved on disk: it survives reloading the page and restarting the panel
# ---------------------------------------------------------------------------
# st.session_state lives only as long as the browser tab: reloading the page empties it.
# To keep the identifications between sessions, each one is also added as a row to a CSV
# file. Only the answer is saved, never the photo: a camera photo could show someone's face.
HISTORY_COLUMNS = ["date", "species", "common_name_es", "confidence", "sure", "location_used", "source"]


def save_to_history(result, source):
    """Add one row to data/history.csv. The first time, the file is created with its header."""
    location = result.get("location")
    row = pd.DataFrame([{
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "species": result["species"],
        "common_name_es": result["common_name_es"],
        "confidence": round(result["confidence"], 3),
        "sure": result["sure"],
        "location_used": bool(location and location["used"]),
        "source": source,                                # "File" or "Camera"
    }], columns=HISTORY_COLUMNS)
    # mode="a" (append) adds the row at the end instead of overwriting the file;
    # the header (column names) is only written when the file does not exist yet
    row.to_csv(HISTORY_PATH, mode="a", header=not HISTORY_PATH.exists(), index=False)


def load_history():
    """
    Every saved identification, newest first, or an empty table if there are none yet.
    No st.cache_data here on purpose: the file changes after every identification, and a
    cached copy would show an old history. The file is small, so reading it is fast.
    """
    if not HISTORY_PATH.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    # The rows are in the order they were saved, so reversing them puts the newest first
    return pd.read_csv(HISTORY_PATH).iloc[::-1]


def delete_history():
    """Callback of the "Delete history" button: remove the file (the next identification creates a new one)."""
    HISTORY_PATH.unlink(missing_ok=True)                 # no error if it was already gone


# ---------------------------------------------------------------------------
# 6. Chat: the rules are in src/chatbot.py, here only what it needs from the panel
# ---------------------------------------------------------------------------
@st.cache_data
def load_species_info():
    """The 15 species with their names and number of trees (data/species_info.csv), read only once."""
    return pd.read_csv(SPECIES_INFO_PATH)


def clear_chat():
    """Callback of the "Clear the conversation" button: back to the welcome message only."""
    st.session_state["chat"] = list(FIRST_CHAT)          # a copy again, like at the start


# ---------------------------------------------------------------------------
# 7. Showing an answer
# ---------------------------------------------------------------------------
def show_result(result, photo_bytes):
    """The photo on the left; the species, three numbers and the top 3 on the right."""
    left, right = st.columns(2)
    left.image(photo_bytes, width="stretch")             # the photo fills its whole column

    with right:
        if result["sure"]:                               # confidence of at least 70%
            st.success(f"### {result['common_name_es']} · {result['common_name_ca']}\n"
                       f"*{result['species']}*")
        else:
            st.warning(f"**Not sure.** Maybe *{result['species']}* ({result['common_name_es']}).  \n"
                       "Try a closer photo of the leaves.")

        # st.metric: a big number with a small label, three side by side
        confidence, trees, time = st.columns(3)
        confidence.metric("Confidence", f"{result['confidence']:.0%}")
        trees.metric("Trees in Barcelona", f"{result['trees_in_barcelona']:,}")
        time.metric("Answer time", f"{result['processing_ms']} ms",
                    help="Time the API took to read the photo and run the model")

        # What the location added (only when lat and lon were sent)
        location = result.get("location")
        if location and location["used"]:
            nearby = ", ".join(f"*{n['species']}* ({n['trees']})" for n in location["nearby_species"])
            photo_only = location["photo_only"]
            st.info(f"📍 **Location used:** {location['trees_nearby']} trees of the 15 species "
                    f"within {location['radius_m']} m: {nearby}.  \n"
                    f"The photo alone said *{photo_only['species']}* ({photo_only['confidence']:.0%}).")
        elif location:
            st.info(f"📍 No inventory trees within {location['radius_m']} m (outside Barcelona, or a "
                    "private garden?), so the answer uses the photo only.")

        st.subheader("Top 3")
        for option in result["top3"]:                    # from most to least likely
            st.markdown(f"*{option['species']}* · {option['common_name_es']}: **{option['confidence']:.0%}**")
            st.progress(option["confidence"])            # a bar from 0 to 1

        # Everything the API sent, for whoever wants to see the raw JSON
        with st.expander("Full answer of the API (JSON)"):
            st.json(result)


# ---------------------------------------------------------------------------
# 8. Sidebar: server status and tips
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🖥️ Server")
    status = check_api()                                 # asked on every rerun, so it is always up to date
    if status is not None:
        st.success(f"API running · {status['species']} species")
        st.caption(f"Model: {status['model']}")
        # .get: an older API without these fields still works with this panel
        if status.get("location"):
            st.caption(f"Location: on · {status['inventory_trees']:,} trees in the inventory")
        else:
            st.caption("Location: off (the API did not find the inventory in data/raw)")
        st.markdown(f"[API documentation]({API_URL}/docs)")
    else:
        st.error("The API is not running. Start it in another terminal:")
        st.code("python src/api.py", language="bash")

    st.header("📸 Tips")
    st.markdown("- Fill the photo with **leaves**, close up and in focus.\n"
                "- The model only knows the 15 species of the **Species** tab: "
                "any other tree gets the most similar one.\n"
                "- Below 70% confidence the answer is shown in yellow: try a closer photo.\n"
                "- Add a **location** and the API also looks at the trees around you.\n"
                "- Questions about the trees or your results? Ask in the **Chat** tab.")


# ---------------------------------------------------------------------------
# 9. Main page: title and tabs
# ---------------------------------------------------------------------------
st.title("🌳 Barcelona Trees")
st.write("Identify the 15 most common street trees of Barcelona from a photo of their leaves.")

identify_tab, history_tab, chat_tab, map_tab, species_tab, model_tab = st.tabs(
    ["🔍 Identify", "🕓 History", "💬 Chat", "🗺️ Map", "🌳 Species", "📊 Model"])

# --- Tab 1: Identify -------------------------------------------------------
with identify_tab:
    # Outside the form: changing it reruns the page at once and shows the right input
    source = st.radio("Photo from", ["File", "Camera"], horizontal=True)

    # Location, also outside the form, because what it shows depends on the option chosen
    place = st.radio("Location", ["None", "Next to a tree (simulated)", "Type coordinates"], horizontal=True,
                     help="The API combines the photo with the trees of the inventory within 30 m")
    point = None                                         # (latitude, longitude) to send, or None
    if place == "Next to a tree (simulated)":
        if not all(f.exists() for f in INVENTORY_FILES):
            st.info("The simulated location needs the tree inventory in data/raw (see data/README.md).")
        else:
            names = sorted(load_inventory()["species"].unique())
            choose, another = st.columns([3, 1], vertical_alignment="bottom")
            # key: the chosen species is kept in st.session_state["sim_species"]
            choose.selectbox("Stand next to a tree of", names, key="sim_species", on_change=pick_tree)
            another.button("Another tree", on_click=pick_tree)
            if st.session_state["sim_point"] is None:    # first time: pick the first tree now
                pick_tree()
            point = st.session_state["sim_point"]
            st.caption(f"A random *{st.session_state['sim_species']}* of the inventory, at "
                       f"{point[0]:.5f}, {point[1]:.5f}: like being there with the phone's GPS. "
                       "Useful for a demo outside Barcelona.")
            show_place(point)
    elif place == "Type coordinates":
        lat_box, lon_box = st.columns(2)
        lat = lat_box.number_input("Latitude", -90.0, 90.0, PLACA_CATALUNYA[0], step=0.0001, format="%.5f")
        lon = lon_box.number_input("Longitude", -180.0, 180.0, PLACA_CATALUNYA[1], step=0.0001, format="%.5f")
        point = (lat, lon)

    # A form groups its inputs and only sends them when its button is pressed, like the
    # Identify button of the Unity app. Without it, every change would send the photo again
    with st.form("identify_form"):
        if source == "File":
            photo = st.file_uploader("Photo of the tree", type=["jpg", "jpeg", "png"])
        else:
            photo = st.camera_input("Take a photo of the leaves")   # the browser asks for permission
        submitted = st.form_submit_button("Identify", type="primary")

    if submitted:                                        # True only in the rerun right after pressing it
        st.session_state["result"] = None                # forget the previous answer, to avoid confusion
        if photo is None:
            st.warning("Choose a photo before pressing Identify.")
        elif photo.size > MAX_BYTES:                     # checked here too, so the API is not even called
            st.warning("The photo is larger than 10 MB.")
        else:
            with st.spinner("Asking the model..."):      # a spinning icon while we wait for the API
                result, error = identify(photo, point)
            if error:
                st.error(error)
            else:
                # Keep the answer and the photo for the next reruns, and add a row to the history
                st.session_state["result"] = result
                st.session_state["photo"] = photo.getvalue()
                st.session_state["history"].append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Photo": photo.name,
                    "Species": result["species"],
                    "Confidence": f"{result['confidence']:.0%}",
                    "Sure": "✅" if result["sure"] else "⚠️",
                    "Location": "📍" if result.get("location") and result["location"]["used"] else "–",
                })
                save_to_history(result, source)          # and a row to the file, for the History tab

    # Outside "if submitted": the last answer stays on screen in every later rerun
    if st.session_state["result"] is not None:
        show_result(st.session_state["result"], st.session_state["photo"])

    if st.session_state["history"]:
        st.subheader("Photos identified in this session")
        st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True)
        st.caption("Reloading the page starts a new session and empties this list. "
                   "The History tab keeps every identification.")

# --- Tab 2: History --------------------------------------------------------
with history_tab:
    st.subheader("Every photo identified with this panel")
    st.write("Saved in data/history.csv, so it is still here after reloading the page or restarting "
             "the panel. Only the answer is saved, never the photo.")
    history = load_history()
    if history.empty:
        st.info("No identifications yet: identify a photo in the Identify tab.")
    else:
        total, sure_share, different = st.columns(3)
        total.metric("Identifications", len(history))
        sure_share.metric("Sure answers", f"{history['sure'].mean():.0%}",
                          help="Answers with at least 70% confidence (green label)")
        different.metric("Different species", history["species"].nunique())

        shown = history.assign(confidence=history["confidence"] * 100)   # 0.953 -> 95.3 for the bar
        st.dataframe(shown, hide_index=True, column_config={
            "date": "Date",
            "species": "Species",
            "common_name_es": "Spanish",
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=100,
                                                          format="%.0f%%"),
            "sure": "Sure",
            "location_used": "Location",
            "source": "Photo from",
        })
        chart, actions = st.columns([2, 1])
        # How many times each species was identified, the most frequent first.
        # With horizontal=True the axes swap: x_label names the species axis, now vertical
        counts = history["species"].value_counts().rename_axis("species").reset_index(name="times")
        chart.bar_chart(counts, x="species", y="times", horizontal=True, sort="-times",
                        x_label="", y_label="Times identified")

        actions.download_button("Download the history (CSV)", history.to_csv(index=False),
                                file_name="history.csv", mime="text/csv")
        # Two steps, so one click by mistake cannot delete everything
        really = actions.checkbox("Yes, I want to delete the whole history")
        actions.button("Delete history", on_click=delete_history, disabled=not really)

# --- Tab 3: Chat -----------------------------------------------------------
with chat_tab:
    st.subheader("Ask about the trees")
    st.write("A chatbot with rules, not an AI model: it looks for keywords in your question (English, "
             "Spanish or Catalan) and answers with the project's own data. No internet or API key needed.")
    # A box of fixed height for the messages: when it is full, it scrolls instead of growing.
    # It is created here, above the input, and filled further down
    messages = st.container(height=430)
    question = st.chat_input("Ask something, for example: How many Platanus are there?")
    if question:                                         # only in the rerun right after sending it
        reply = answer(question, load_species_info(),    # the 15 species (cached)
                       st.session_state["result"],       # the last answer of this session, or None
                       load_history())                   # the history saved on disk
        st.session_state["chat"].append({"role": "user", "content": question})
        st.session_state["chat"].append({"role": "assistant", "content": reply})
    # Draw the whole conversation every rerun, like the rest of the page
    for message in st.session_state["chat"]:
        avatar = "🌳" if message["role"] == "assistant" else None   # None: Streamlit's default icon
        messages.chat_message(message["role"], avatar=avatar).markdown(message["content"])
    st.button("Clear the conversation", on_click=clear_chat)

# --- Tab 4: Map ------------------------------------------------------------
with map_tab:
    st.subheader("Where are they in Barcelona?")
    if not all(f.exists() for f in INVENTORY_FILES):
        # The inventory is not in Git: whoever clones the repository has to download it first
        st.info("The map needs Barcelona's tree inventory, which is not in Git. "
                "Download it as data/README.md explains.")
    else:
        trees = load_inventory()
        names = sorted(trees["species"].unique())
        # Start on the species of the last answer, if there is one
        last = st.session_state["result"]
        start = names.index(last["species"]) if last and last["species"] in names else 0
        chosen = st.selectbox("Species", names, index=start)
        chosen_trees = trees[trees["species"] == chosen]
        st.metric("Trees of this species in the inventory", f"{len(chosen_trees):,}")
        # One green dot per tree; size is the dot's radius in metres
        st.map(chosen_trees, latitude="latitud", longitude="longitud", size=6, color="#2e7d32")
        st.caption("Data: Ajuntament de Barcelona, Open Data BCN (CC BY 4.0).")

# --- Tab 5: Species --------------------------------------------------------
with species_tab:
    st.subheader("The 15 species the model knows")
    st.write("Leaving palms aside, they are 70% of Barcelona's street trees. "
             "The model can only answer one of them.")
    try:
        species = get_species()                          # from the cache after the first time
    except requests.exceptions.RequestException:
        st.info("Start the API to see the list of species.")
    else:                                                # runs only if there was no exception
        table, chart = st.columns(2)
        table.dataframe(species, hide_index=True, column_config={
            "species": "Scientific name",
            "common_name_es": "Spanish",
            "common_name_ca": "Catalan",
            "trees_in_barcelona": st.column_config.NumberColumn("Trees", format="%d"),
        })
        # Horizontal bars, from the most common species to the least common.
        # With horizontal=True the axes swap: x_label names the species axis, now vertical
        chart.bar_chart(species, x="species", y="trees_in_barcelona", horizontal=True,
                        sort="-trees_in_barcelona", x_label="", y_label="Trees in Barcelona")

# --- Tab 6: Model ----------------------------------------------------------
with model_tab:
    st.subheader("How good is the model?")
    st.write("Results on the test set: 620 photos that no model saw during training. "
             "Top-1: the first answer is right. Top-3: the right species is among the first three.")

    best, top3, sure = st.columns(3)
    best.metric("Top-1", "69.4%", help="MobileNetV2 fine-tuned, test set")
    top3.metric("Top-3", "90.8%", help="MobileNetV2 fine-tuned, test set")
    sure.metric("Right when it is sure", "88.3%",
                help="Answers with at least 70% confidence (validation set): 67% of the photos")

    # The results table of the README (notebooks 03 and 04)
    results = pd.DataFrame({
        "Model": ["Random guess", "SVM (colour + texture)", "MobileNetV2 frozen", "MobileNetV2 fine-tuned",
                  "MobileNetV2 frozen", "MobileNetV2 fine-tuned"],
        "Training photos": ["–", "2,891", "2,891", "2,891", "8,412", "8,412"],
        "Top-1 (%)": [6.7, 26.9, 55.2, 63.4, 54.8, 69.4],
        "Top-3 (%)": [20.0, 54.8, 79.0, 85.2, 78.5, 90.8],
    })
    st.dataframe(results, hide_index=True, column_config={
        "Top-1 (%)": st.column_config.NumberColumn(format="%.1f"),     # always one decimal: 20.0
        "Top-3 (%)": st.column_config.NumberColumn(format="%.1f"),
    })

    # The charts saved by notebook 04, if they are in docs/
    curves, confusion = st.columns(2)
    if (DOCS / "training_curves.png").exists():
        curves.image(str(DOCS / "training_curves.png"), caption="Training curves: frozen, then fine-tuned")
    if (DOCS / "confusion_finetuned.png").exists():
        confusion.image(str(DOCS / "confusion_finetuned.png"), caption="Confusion matrix on the test set")

    # Notebook 05: the photo combined with the trees of the inventory around the user
    st.subheader("With the location")
    st.write("Simulation on the same 620 test photos: each photo is placed next to a random inventory "
             "tree of its species, with 10 m of GPS error. The API looks at the trees within 30 m.")
    photo_col, map_col, both_col = st.columns(3)
    photo_col.metric("Photo only", "69.4%", help="Top-1 on the test set")
    map_col.metric("Map only", "65.9%", help="The most common species within 30 m")
    both_col.metric("Photo + location", "90.5%", delta="+21.1 points", help="Top-1; top-3: 99.5%")
    if (DOCS / "location_validation.png").exists():
        st.image(str(DOCS / "location_validation.png"), width=700,
                 caption="Validation set: how the search radius and the weight of the map were chosen")

    st.markdown("**Limits**\n"
                "- It only knows 15 species: any other tree gets the most similar one.\n"
                "- Lookalike species get mixed up: the two pines, *Pyrus* and *Cercis*, "
                "*Celtis* and *Ulmus*, *Quercus ilex* and *Ligustrum*.\n"
                "- Photos of fruits, bark or flowers are harder than photos of leaves.\n"
                "- The location only helps with trees of the city's inventory (streets and parks), "
                "and the simulation assumes the GPS works and the photo is of the tree next to you.")
