"""
Streamlit test panel: upload a photo of a tree and see what the API answers.

Usage (from the project folder, with the virtual environment activated,
and the API already running in another terminal with python src/api.py):
    streamlit run src/panel.py
"""
import requests
import streamlit as st

API_URL = "http://localhost:5000/process"   # the FastAPI server of src/api.py

st.set_page_config(page_title="Barcelona Trees", page_icon="🌳")
st.title("Barcelona Trees")
st.write("Upload a photo of a street tree in Barcelona, ideally of its leaves, "
         "and the model will tell you which of the 15 most common species it is.")

# Two ways to get a photo: a file from the computer or the webcam
photo = st.file_uploader("Photo of the tree", type=["jpg", "jpeg", "png"])
if photo is None:
    photo = st.camera_input("Or take one with the camera")

if photo is not None:
    try:
        # Send the photo to the API exactly as the Unity app will do
        answer = requests.post(API_URL, files={"file": (photo.name, photo.getvalue())}, timeout=30)
        answer.raise_for_status()                # turn an error answer (like 400) into an exception
        result = answer.json()
    except requests.exceptions.ConnectionError:
        st.error("The API is not running. Start it in another terminal with: python src/api.py")
        st.stop()                                # stop drawing the page here
    except requests.exceptions.HTTPError:
        st.error("The API could not read that file. Try another photo.")
        st.stop()

    left, right = st.columns(2)                  # photo on the left, answer on the right
    left.image(photo, width="stretch")          # the photo fills its whole column

    with right:
        if result["sure"]:
            st.success(f"**{result['common_name_es']}** · {result['common_name_ca']}  \n"
                       f"*{result['species']}*, {result['confidence']:.0%} sure")
            st.write(f"There are **{result['trees_in_barcelona']:,}** trees of this species in Barcelona.")
        else:
            st.warning(f"Not sure. Maybe *{result['species']}* ({result['confidence']:.0%}).  \n"
                       "Try a closer photo of the leaves.")

        # The 3 most likely species, from most to least likely, each with a bar
        st.subheader("Top 3")
        for option in result["top3"]:
            st.markdown(f"*{option['species']}* · {option['common_name_es']}: **{option['confidence']:.0%}**")
            st.progress(option["confidence"])

st.caption("Model: MobileNetV2 fine-tuned on 8,412 iNaturalist photos. "
           "On 620 test photos it gets the species right 69% of the time, and 91% within its top 3.")
