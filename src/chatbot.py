"""
A small rule-based chatbot for the Streamlit panel (src/panel.py, Chat tab).

It does not use a language model. It looks for keywords in the question and answers with
the project's own data: the 15 species, the last answer of the API, the saved history and
the results of the notebooks. That way it needs no API key, costs nothing, works without
internet in class, and every answer can be explained line by line.

It understands keywords in English, Spanish and Catalan, and the species by their scientific,
Spanish or Catalan name. It answers in English, like the rest of the panel.

This file has no Streamlit code: answer() is a plain function (question in, text out),
so it can be tested on its own:  python src/chatbot.py
"""
import re
import unicodedata

# ---------------------------------------------------------------------------
# 1. Fixed facts: the model's results (the same numbers as the panel's Model tab)
# ---------------------------------------------------------------------------
TOP1 = 0.694                 # test set: the first answer is right (MobileNetV2 fine-tuned)
TOP3 = 0.908                 # test set: the right species is among the first three
SVM_TOP1 = 0.269             # the classic baseline (notebook 03)
SURE_SHARE = 0.67            # validation: photos with at least 70% confidence...
SURE_RIGHT = 0.883           # ...and how often those are right
LOCATION_TOP1 = 0.905        # test set, simulated location (notebook 05)
THRESHOLD = 0.70             # the API's "sure" threshold
RADIUS_M = 30                # the API's search radius for the location

# Pairs the model mixes up (error analysis and confusion matrix of notebook 04), with the reason
LOOKALIKES = {
    "Pinus pinea": [("Pinus halepensis", "the two pines have needles and cones that look alike")],
    "Pinus halepensis": [("Pinus pinea", "the two pines have needles and cones that look alike")],
    "Pyrus calleryana": [("Cercis siliquastrum", "both have rounded leaves and light flowers")],
    "Cercis siliquastrum": [("Pyrus calleryana", "both have rounded leaves and light flowers")],
    "Celtis australis": [("Ulmus pumila", "both have toothed leaves of a similar shape"),
                         ("Platanus x acerifolia", "the model says plane tree when it doubts between green leaves")],
    "Ulmus pumila": [("Celtis australis", "both have toothed leaves of a similar shape")],
    "Quercus ilex": [("Ligustrum lucidum", "both have dark, glossy leaves that stay all year")],
    "Ligustrum lucidum": [("Quercus ilex", "both have dark, glossy leaves that stay all year")],
}
COMPOUND = ["Jacaranda mimosifolia", "Tipuana tipu", "Styphnolobium japonicum", "Melia azedarach"]
for name in COMPOUND:        # the four species with compound leaves (many small leaflets) get mixed up
    LOOKALIKES[name] = [(other, "both have compound leaves, made of many small leaflets")
                        for other in COMPOUND if other != name]

# ---------------------------------------------------------------------------
# 2. Keywords of each kind of question (written without accents, see normalize)
# ---------------------------------------------------------------------------
# Each keyword must appear at the start of a word: "confus" finds "confuse" and "confused"
LAST = ["last", "ultim", "previous", "my result", "mi resultado", "el meu resultat", "my photo", "mi foto",
        "la meva foto"]
HISTORY = ["history", "historial", "how many photos", "cuantas fotos", "quantes fotos", "identified",
           "identificad", "identificat"]
MOST = ["most common", "mas comun", "mes comu", "mas abundant", "mes abundant"]
LEAST = ["least common", "menos comun", "menys comu", "rarest", "mas rar", "mes rar"]
LIST = ["which species", "what species", "que especies", "quines especies", "list", "lista", "llista",
        "15 species", "15 especies", "all species", "todas las especies", "totes les especies"]
LOOKALIKE = ["confus", "confund", "mix", "similar", "parec", "assembl", "lookalike"]
WHERE = ["where", "donde", "on son", "on hi ha", "on es", "map"]
LOCATION = ["location", "ubicacio", "gps", "nearby", "cerca", "a prop", "coordinat", "coordenad"]
CONFIDENCE = ["confiden", "confianz", "confianc", "sure", "segur", "70", "yellow", "amarill", "groc", "green",
              "verd", "threshold", "umbral", "llindar"]
ACCURACY = ["accura", "precis", "aciert", "acierta", "encert", "how good", "fiable", "reliable", "top",
            "model", "svm", "error", "falla", "wrong"]
GREETING = ["hello", "hola", "hey", "bon dia", "buenas", "buenos dias", "good morning"]
HELP = ["help", "ayuda", "ajuda", "what can you", "que puedes", "que pots", "que sabes"]
THANKS = ["thank", "gracias", "gracies", "merci", "bye", "adios", "adeu"]

WELCOME = ("Hi! I answer questions about the 15 species, where they are, your last photo, your history "
           "and how good the model is. I understand English, Spanish and Catalan. Try: "
           "*How many Platanus are there?*, *¿Con qué se confunde la encina?* or *How good is the model?*")


# ---------------------------------------------------------------------------
# 3. Reading the question
# ---------------------------------------------------------------------------
def normalize(text):
    """Lowercase, without accents and with punctuation as spaces: "¿Plátanos?" -> " platanos " """
    text = unicodedata.normalize("NFD", text.lower())                   # "á" -> "a" + accent mark
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")  # drop the accent marks
    text = re.sub(r"[^a-z0-9]+", " ", text)                             # punctuation -> spaces
    return f" {text} "


def has(text, keywords):
    """True if one of the keywords is at the start of a word of the (normalized) text."""
    return any(re.search(r"\b" + re.escape(word), text) for word in keywords)


def species_aliases(species):
    """
    Every way to name each species: its scientific, Spanish and Catalan name, plus short names
    that only one of the 15 species has: the genus ("Quercus") and the first word of a common
    name ("olmo" for "Olmo siberiano"). "Pinus" and "pino" belong to two species, so they are not used.
    Returns a list of (alias, scientific name), longest aliases first.
    """
    full, short = [], {}
    for _, row in species.iterrows():
        names = [row["scientific"], row["name_es"], row["name_ca"]]
        full += [(normalize(n).strip(), row["scientific"]) for n in names]
        for n in names:
            first = normalize(n).split()[0]              # genus, or first word of a common name
            if len(first) >= 3:                          # not "pi" or "om": too short, too risky
                short.setdefault(first, set()).add(row["scientific"])
    # keep a short name only if it points to a single species
    full += [(word, owners.pop()) for word, owners in short.items() if len(owners) == 1]
    return sorted(set(full), key=lambda pair: -len(pair[0]))


# A pine without saying which one means both pines
PINES = ["Pinus pinea", "Pinus halepensis"]
PINE_WORDS = ["pino", "pinus", "pine", "pins"]


def find_species(text, species):
    """The species named in the text, in the order they appear. Plurals also count: "encinas"."""
    found = []
    for alias, scientific in species_aliases(species):
        # the alias as whole words, with an optional plural ending (s / es)
        match = re.search(r"\b" + re.escape(alias) + r"(s|es)?\b", text)
        if match and scientific not in [s for _, s in found]:
            found.append((match.start(), scientific))
    if not found and re.search(r"\b(" + "|".join(PINE_WORDS) + r")(s|es)?\b", text):
        return PINES
    return [scientific for _, scientific in sorted(found)]


# ---------------------------------------------------------------------------
# 4. Building each kind of answer
# ---------------------------------------------------------------------------
def name_of(species, scientific):
    """ "Plátano (*Platanus x acerifolia*)" """
    row = species[species["scientific"] == scientific].iloc[0]
    return f"{row['name_es']} (*{scientific}*)"


def species_card(species, scientific):
    """Names, number of trees, position among the 15 and lookalikes of one species."""
    ranked = species.sort_values("trees_in_barcelona", ascending=False).reset_index(drop=True)
    position = ranked.index[ranked["scientific"] == scientific][0] + 1
    row = ranked.iloc[position - 1]
    share = row["trees_in_barcelona"] / ranked["trees_in_barcelona"].sum()
    lines = [f"**{row['name_es']}** · {row['name_ca']} · *{scientific}*",
             f"- {row['trees_in_barcelona']:,} trees in Barcelona: number {position} of the 15 species "
             f"({share:.0%} of their trees).",
             "- Open the **Map** tab to see where they are."]
    if scientific in LOOKALIKES:
        others = ", ".join(name_of(species, other) for other, _ in LOOKALIKES[scientific])
        lines.insert(2, f"- The model sometimes mixes it up with {others}.")
    return "\n".join(lines)


def lookalike_answer(species, scientific):
    """Which species it gets confused with, and why."""
    if scientific not in LOOKALIKES:
        return f"{name_of(species, scientific)} is not among the pairs the model mixes up most."
    lines = [f"The model sometimes mixes up {name_of(species, scientific)} with:"]
    lines += [f"- {name_of(species, other)}: {reason}." for other, reason in LOOKALIKES[scientific]]
    # The empty line ("\n" at the start) ends the list, so this sentence is not glued to the last item
    lines.append("\nIf the answer is yellow, look at the top 3: the right species is usually second or third.")
    return "\n".join(lines)


def last_answer(result):
    """The last answer of the API in this session, explained."""
    if result is None:
        return "You have not identified any photo in this session yet. Do it in the **Identify** tab."
    text = (f"Your last photo looks like **{result['common_name_es']}** (*{result['species']}*), "
            f"with {result['confidence']:.0%} confidence. ")
    if result["sure"]:
        text += f"That is at least {THRESHOLD:.0%}, so the answer is sure (green label)."
    else:
        text += (f"That is below {THRESHOLD:.0%}, so the answer is not sure (yellow label): "
                 "a closer photo of the leaves usually helps.")
    others = [f"*{o['species']}* ({o['confidence']:.0%})" for o in result["top3"][1:]]
    if others:
        text += f"\n\nThe next options were {' and '.join(others)}."
    location = result.get("location")
    if location and location["used"]:
        text += (f"\n\nThe location was used: {location['trees_nearby']} trees of the 15 species within "
                 f"{location['radius_m']} m. ")
        if location["photo_only"]["species"] == result["species"]:
            text += "The photo alone said the same species."
        else:
            text += f"The photo alone said *{location['photo_only']['species']}*: the trees nearby changed the answer."
    return text


def history_answer(history):
    """A summary of data/history.csv."""
    if history is None or history.empty:
        return "The history is empty: identify a photo in the **Identify** tab and it will be saved."
    counts = history["species"].value_counts()
    return (f"The history has **{len(history)}** identifications of {history['species'].nunique()} "
            f"different species. The most identified is *{counts.index[0]}* ({counts.iloc[0]} times), "
            f"and {history['sure'].mean():.0%} of the answers were sure. See the **History** tab.")


def ranking_answer(species, most=True, n=3):
    """The n most (or least) common species in Barcelona."""
    ranked = species.sort_values("trees_in_barcelona", ascending=not most).head(n)
    title = "most" if most else "least"
    lines = [f"The {n} {title} common of the 15 species in Barcelona:"]
    lines += [f"{i}. {name_of(species, r['scientific'])}: {r['trees_in_barcelona']:,} trees"
              for i, (_, r) in enumerate(ranked.iterrows(), start=1)]
    return "\n".join(lines)


def list_answer(species):
    """The 15 species, most common first."""
    ranked = species.sort_values("trees_in_barcelona", ascending=False)
    lines = ["These are the 15 species the model knows, the most common first:"]
    lines += [f"{i}. {name_of(species, r['scientific'])}: {r['trees_in_barcelona']:,}"
              for i, (_, r) in enumerate(ranked.iterrows(), start=1)]
    return "\n".join(lines)


ACCURACY_TEXT = (f"On 620 test photos it never saw during training, the first answer is right "
                 f"**{TOP1:.1%}** of the time, and the right species is among the first three "
                 f"**{TOP3:.1%}** of the time. A classic SVM only got {SVM_TOP1:.1%}. The mistakes are mostly "
                 f"between lookalike species, like the two pines.")
CONFIDENCE_TEXT = (f"The confidence is the probability the model gives to its first answer. From "
                   f"{THRESHOLD:.0%} up the API marks the answer as sure (green label): in the validation "
                   f"photos that happened {SURE_SHARE:.0%} of the time, and those answers were right "
                   f"{SURE_RIGHT:.1%} of the time. Below {THRESHOLD:.0%} the label is yellow and the top 3 "
                   f"is worth a look.")
LOCATION_TEXT = (f"If you send a location, the API counts the inventory trees of each species within "
                 f"{RADIUS_M} m and combines them with the photo. In a simulation with the test photos, the "
                 f"first answer was right {LOCATION_TOP1:.1%} of the time instead of {TOP1:.1%}. Outside "
                 f"Barcelona there are no trees nearby, so only the photo counts. Try *Next to a tree "
                 f"(simulated)* in the **Identify** tab.")
MAP_TEXT = ("The **Map** tab shows every inventory tree of the species you choose: one green dot per tree. "
            "Ask me about one species, for example *Where are the Tipuana?*, and I will tell you how many there are.")
HELP_TEXT = ("I can answer things like:\n"
             "- *How many Platanus are there?* or *¿Cuántas encinas hay?*\n"
             "- *¿Con qué se confunde el pino piñonero?*\n"
             "- *What was my last result?*\n"
             "- *What is in my history?*\n"
             "- *Which are the most common species?* or *List the species*\n"
             "- *How good is the model?*, *What does sure mean?*, *How does the location help?*")


# ---------------------------------------------------------------------------
# 5. The chatbot: the first rule that matches gives the answer
# ---------------------------------------------------------------------------
def answer(question, species, last_result=None, history=None):
    """
    question:    what the user typed
    species:     table of the 15 species (columns species, name_es, name_ca, trees_in_barcelona,
                 as in data/species_info.csv)
    last_result: the last answer of POST /process in this session, or None
    history:     the table of data/history.csv, or None
    """
    species = species.assign(scientific=species["species"].str.replace("_", " "))
    text = normalize(question)

    named = find_species(text, species)
    if named:                                            # a question about one or more species
        if has(text, LOOKALIKE):
            return "\n\n".join(lookalike_answer(species, s) for s in named)
        return "\n\n".join(species_card(species, s) for s in named)
    if has(text, LAST):
        return last_answer(last_result)
    if has(text, HISTORY):
        return history_answer(history)
    if has(text, LEAST):
        return ranking_answer(species, most=False)
    if has(text, MOST):
        return ranking_answer(species, most=True)
    if has(text, LIST):
        return list_answer(species)
    if has(text, LOCATION):
        return LOCATION_TEXT
    if has(text, WHERE):
        return MAP_TEXT
    if has(text, CONFIDENCE):
        return CONFIDENCE_TEXT
    if has(text, ACCURACY):
        return ACCURACY_TEXT
    if has(text, HELP):
        return HELP_TEXT
    if has(text, GREETING):
        return WELCOME
    if has(text, THANKS):
        return "You're welcome! Ask me anything else about the trees."
    return "Sorry, I did not understand that. " + HELP_TEXT


# Quick test without Streamlit: python src/chatbot.py
if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd
    table = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "species_info.csv")
    for q in ["¿Cuántas encinas hay?", "¿Con qué se confunde el pino piñonero?", "How good is the model?"]:
        print(f"> {q}\n{answer(q, table)}\n")
