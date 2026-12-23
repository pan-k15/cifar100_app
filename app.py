"""CIFAR-100 Class classifier — Streamlit app.

Run:  streamlit run app.py
Models: copy the notebook's outputs_fine/models/ folder into ./models (or set the path in the sidebar).
"""
import base64
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import cifar_core as core

LABEL_LEVEL = "fine"          # "fine" = 100 classes, "coarse" = 20 superclasses
APP_TITLE = "CIFAR-100 Class Classifier"
DEFAULT_MODEL_DIR = Path(__file__).parent / "models"

st.set_page_config(page_title=APP_TITLE, page_icon="🖼️", layout="wide")


# ---------------------------------------------------------------- caching
@st.cache_data(show_spinner=False)
def cached_model_list(model_dir: str):
    return core.list_models(model_dir)


@st.cache_resource(show_spinner=False)
def cached_predictor(kind: str, path: str, model_dir: str):
    return core.load_predictor(kind, path, model_dir)


def thumb_data_url(img: Image.Image, size=96) -> str:
    im = img.convert("RGB").copy()
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def extra_info(label: str) -> str:
    if LABEL_LEVEL == "coarse":
        return ", ".join(core.COARSE_TO_FINE.get(label, []))
    return core.FINE_TO_COARSE.get(label, "")


EXTRA_COL = "Contains" if LABEL_LEVEL == "coarse" else "Superclass"


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Models")
model_dir = st.sidebar.text_input("Model folder", str(DEFAULT_MODEL_DIR),
                                  help="The models/ folder saved by the training notebook.")
if not Path(model_dir).is_dir():
    st.title(APP_TITLE)
    st.error(f"Model folder not found: `{model_dir}`. Copy the notebook's `outputs_fine/models/` folder here "
             "or type its path in the sidebar.")
    st.stop()

models_df = cached_model_list(model_dir)
if models_df.empty:
    st.title(APP_TITLE)
    st.error(f"No `.pt` or `.joblib` models found in `{model_dir}`.")
    st.stop()


def label_for(row):
    acc = f" · test {row.test_top1:.1%}" if pd.notna(row.test_top1) else ""
    return f"{row.model}{acc}"


options = {label_for(r): r for r in models_df.itertuples()}
families = ["Deep learning", "Classical ML", "Hybrid"]
fam_filter = st.sidebar.multiselect("Model families", families, default=families)
visible = [k for k, r in options.items() if r.family in fam_filter]
chosen = st.sidebar.multiselect("Models to run", visible, default=visible[:1],
                                help="Pick one or several. Models are sorted by test accuracy.")

st.sidebar.header("Options")
top_k = st.sidebar.slider("Top-k predictions to show", 1, 5, 3)
square_crop = st.sidebar.checkbox("Center-crop to square before resizing", True,
                                  help="Models were trained on 32×32 square images.")
show_32 = st.sidebar.checkbox("Show the 32×32 image the model sees", False)

with st.sidebar.expander("All available models"):
    st.dataframe(models_df[["model", "family", "test_top1"]].style.format({"test_top1": "{:.1%}"}),
                 hide_index=True, width="stretch")


# ---------------------------------------------------------------- main
st.title(APP_TITLE)
st.caption(
    ("Classifies images into the **20 CIFAR-100 superclasses**." if LABEL_LEVEL == "coarse"
     else "Classifies images into the **100 CIFAR-100 classes**.")
    + " Upload one or more images, choose the models in the sidebar, and compare their predictions."
)

files = st.file_uploader("Upload image(s)", type=["png", "jpg", "jpeg", "webp", "bmp"],
                         accept_multiple_files=True)

if not files:
    st.info("Upload images to get started. Tip: photos where one object fills the frame work best, "
            "because every image is shrunk to 32×32 pixels like the CIFAR training data.")
    st.stop()
if not chosen:
    st.warning("Select at least one model in the sidebar.")
    st.stop()

# load images
images, names, imgs32, bad = [], [], [], []
for f in files:
    try:
        im = Image.open(f)
        im.load()
        images.append(im); names.append(f.name); imgs32.append(core.prepare_image(im, square_crop))
    except Exception as e:
        bad.append(f"{f.name}: {e}")
for b in bad:
    st.warning(f"Skipped unreadable file — {b}")
if not images:
    st.stop()

# run models
rows, timings = [], []
progress = st.progress(0.0, text="Running models…")
for mi, key in enumerate(chosen):
    r = options[key]
    try:
        with st.spinner(f"Loading {r.model}…"):
            pred = cached_predictor(r.kind, r.path, model_dir)
        if pred.label_level != LABEL_LEVEL:
            st.error(f"{r.model} was trained on '{pred.label_level}' labels, but this app is for "
                     f"'{LABEL_LEVEL}'. Use the other app or the right model folder.")
            continue
        t0 = time.time()
        probs = pred.scores(imgs32)
        timings.append(dict(Model=r.model, **{"Time per image (ms)": 1000 * (time.time() - t0) / len(imgs32)}))
    except Exception as e:
        st.error(f"{r.model} failed: {e}")
        continue
    for i, p in enumerate(probs):
        order = np.argsort(-p)[:top_k]
        best = pred.class_names[order[0]]
        rows.append({
            "Image": thumb_data_url(images[i]),
            "File": names[i],
            "Model": r.model,
            "Prediction": best,
            "Confidence": float(p[order[0]]) if pred.has_proba else np.nan,
            f"Top-{top_k}": "  ·  ".join(
                f"{pred.class_names[j]} ({p[j]:.0%})" if pred.has_proba else pred.class_names[j] for j in order),
            EXTRA_COL: extra_info(best),
        })
    progress.progress((mi + 1) / len(chosen), text=f"Done: {r.model}")
progress.empty()

if not rows:
    st.stop()
results = pd.DataFrame(rows)

# summary
c1, c2, c3 = st.columns(3)
c1.metric("Images", len(images))
c2.metric("Models", results["Model"].nunique())
c3.metric("Predictions", len(results))

tab_detail, tab_compare, tab_images = st.tabs(["📋 Results", "⚖️ Compare models", "🖼️ Images"])

with tab_detail:
    st.dataframe(
        results, hide_index=True, width="stretch", row_height=70,
        column_config={
            "Image": st.column_config.ImageColumn("Image", width="small"),
            "Confidence": st.column_config.ProgressColumn("Confidence", format="percent", min_value=0, max_value=1),
            EXTRA_COL: st.column_config.TextColumn(EXTRA_COL, width="medium"),
        },
    )
    if results["Confidence"].isna().any():
        st.caption("Blank confidence = model has no probability output (SVMs); top-k is ranked by decision score.")
    st.download_button("Download results (CSV)", results.drop(columns="Image").to_csv(index=False).encode(),
                       "predictions.csv", "text/csv")

with tab_compare:
    if results["Model"].nunique() < 2:
        st.info("Select two or more models in the sidebar to compare them side by side.")
    cell = results.assign(Cell=[f"{p} ({c:.0%})" if pd.notna(c) else p
                                for p, c in zip(results["Prediction"], results["Confidence"])])
    wide = cell.pivot(index="File", columns="Model", values="Cell").reindex(names)
    votes = results.groupby("File")["Prediction"].agg(lambda s: s.value_counts().index[0])
    agree = results.groupby("File")["Prediction"].agg(lambda s: s.value_counts().iloc[0] / len(s))
    wide.insert(0, "Image", [thumb_data_url(images[names.index(n)]) for n in wide.index])
    wide["Majority vote"] = votes.reindex(wide.index)
    wide["Agreement"] = agree.reindex(wide.index)
    st.dataframe(wide.reset_index(), hide_index=True, width="stretch", row_height=70,
                 column_config={"Image": st.column_config.ImageColumn("Image", width="small"),
                                "Agreement": st.column_config.ProgressColumn("Agreement", format="percent",
                                                                             min_value=0, max_value=1)})
    if timings:
        st.subheader("Speed")
        st.dataframe(pd.DataFrame(timings).style.format({"Time per image (ms)": "{:.1f}"}), hide_index=True)

with tab_images:
    cols = st.columns(4)
    for i, (im, n) in enumerate(zip(images, names)):
        with cols[i % 4]:
            st.image(im, caption=n, width="stretch")
            if show_32:
                st.image(Image.fromarray(imgs32[i]).resize((128, 128), Image.NEAREST),
                         caption="what the model sees (32×32)")
            sub = results[results["File"] == n]
            for _, row in sub.iterrows():
                conf = f" — {row['Confidence']:.0%}" if pd.notna(row["Confidence"]) else ""
                st.markdown(f"**{row['Prediction']}**{conf}  \n<small>{row['Model']}</small>", unsafe_allow_html=True)
