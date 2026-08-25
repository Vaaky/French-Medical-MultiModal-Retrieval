import os, math, zipfile, tempfile
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
import numpy as np
import pandas as pd
from PIL import Image
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer, AutoModel, BertTokenizer, BertModel

# ──────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────
HF_TOKEN = st.secrets.get("HF_TOKEN", None)  # set in Streamlit Cloud → Settings → Secrets

USERNAME = "Vaak"
BIOMEDCLIP_HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
CAMEMBERT_NAME = "almanach/camembert-bio-base"

MODEL_REPOS = {
    "biomedclip": (f"{USERNAME}/pfe-biomedclip", "best_recall_biomedclip.pt"),
}

'''MODEL_REPOS = {
    "biomedclip": (f"{USERNAME}/pfe-biomedclip", "best_recall_biomedclip.pt"),
    "frenchclip":  (f"{USERNAME}/pfe-frenchclip",  "best_recall3.pt"),
    "distilled":   (f"{USERNAME}/pfe-distilled",   "best_new_distilled_v3.pt"),
}'''

DISTILLED_BERT_REPO      = f"{USERNAME}/pfe-distilled-bert"
DISTILLED_TOKENIZER_REPO = f"{USERNAME}/pfe-distilled-tokenizer"
GALLERY_REPO = f"{USERNAME}/pfe-gallery-1k"  # private dataset repo

EVAL_LABELS = ["pneumonia", "atelectasis", "edema", "cardiomegaly", "pleural effusion"]
EMBED_DIM, VISION_DIM, TEXT_DIM = 512, 512, 768
MAX_LENGTH = 256
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _strip(sd):
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


# ──────────────────────────────────────────────────────────────────────────
# MODEL DEFS
# ──────────────────────────────────────────────────────────────────────────
class FrenchCLIP(nn.Module):
    def __init__(self, vision_encoder, text_encoder):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.text_encoder = text_encoder
        self.vision_proj = nn.Linear(VISION_DIM, EMBED_DIM, bias=False)
        self.text_proj = nn.Linear(TEXT_DIM, EMBED_DIM, bias=False)
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def encode_image(self, image):
        return self.vision_proj(self.vision_encoder(image))

    def encode_text(self, input_ids, attention_mask):
        out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.text_proj(out.last_hidden_state[:, 0, :])


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.GELU(), nn.LayerNorm(in_dim),
            nn.Dropout(dropout), nn.Linear(in_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# ──────────────────────────────────────────────────────────────────────────
# LOADERS — download from HF Hub, then load exactly as before
# ──────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading BiomedCLIP…")
def load_biomedclip():
    repo_id, filename = MODEL_REPOS["biomedclip"]
    ckpt_path = hf_hub_download(repo_id, filename, token=HF_TOKEN)
    model, _, preprocess = open_clip.create_model_and_transforms(BIOMEDCLIP_HUB)
    sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(_strip(sd))
    model = model.to(DEVICE).eval()
    tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_HUB)
    return model, preprocess, tokenizer


@st.cache_resource(show_spinner="Loading FrenchCLIP…")
def load_frenchclip():
    repo_id, filename = MODEL_REPOS["frenchclip"]
    ckpt_path = hf_hub_download(repo_id, filename, token=HF_TOKEN)
    _clip, _, preprocess = open_clip.create_model_and_transforms(BIOMEDCLIP_HUB)
    model = FrenchCLIP(_clip.visual, AutoModel.from_pretrained(CAMEMBERT_NAME))
    sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(_strip(sd))
    model = model.to(DEVICE).eval()
    tokenizer = AutoTokenizer.from_pretrained(CAMEMBERT_NAME)
    return model, preprocess, tokenizer


@st.cache_resource(show_spinner="Loading distilled model…")
def load_distilled():
    repo_id, filename = MODEL_REPOS["distilled"]
    ckpt_path = hf_hub_download(repo_id, filename, token=HF_TOKEN)
    bert_path = snapshot_download(DISTILLED_BERT_REPO, token=HF_TOKEN)
    tok_path = snapshot_download(DISTILLED_TOKENIZER_REPO, token=HF_TOKEN)

    clip_base, _, preprocess = open_clip.create_model_and_transforms(BIOMEDCLIP_HUB)
    bert = BertModel.from_pretrained(bert_path)
    projection = ProjectionHead(TEXT_DIM, EMBED_DIM)

    try:
        tokenizer = BertTokenizer.from_pretrained(tok_path)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(tok_path)

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    clip_base.load_state_dict(_strip(ckpt["clip_visual"]))
    bert.load_state_dict(_strip(ckpt["bert"]))
    projection.load_state_dict(_strip(ckpt["projection"]))

    clip_base = clip_base.to(DEVICE).eval()
    bert = bert.to(DEVICE).eval()
    projection = projection.to(DEVICE).eval()
    return (clip_base, bert, projection), preprocess, tokenizer


@st.cache_resource(show_spinner="Loading all models…")
def load_all_models():
    return {
        "biomedclip": load_biomedclip(),
        "frenchclip": load_frenchclip(),
        "distilled": load_distilled(),
    }


# ──────────────────────────────────────────────────────────────────────────
# GALLERY — pull private dataset repo, unzip images, load CSV
# ──────────────────────────────────────────────────────────────────────────
def load_img(path):
    img = Image.open(path)
    arr = np.array(img).astype(np.float32)
    if arr.max() > 255 or arr.dtype == np.uint16 or "I" in img.mode:
        mn, mx = arr.min(), arr.max()
        arr = (arr - mn) / (mx - mn) * 255.0 if mx > mn else np.zeros_like(arr)
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    return img.convert("RGB")


@st.cache_resource(show_spinner="Downloading gallery…")
def load_gallery(n_per_class=200, seed=42):
    local_dir = snapshot_download(GALLERY_REPO, repo_type="dataset", token=HF_TOKEN)

    csv_path = os.path.join(local_dir, "fused_french_reports_local.csv")
    img_root = os.path.join(local_dir, "images")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df[(df[EVAL_LABELS] == 1.0).any(axis=1)]
    df = df.dropna(subset=["report_fr", "StudyInstanceUid"]).reset_index(drop=True)

    images, texts, labels = [], [], []
    for cls in EVAL_LABELS:
        cls_df = df[df[cls] == 1.0].sample(frac=1, random_state=seed)
        count = 0
        for _, row in cls_df.iterrows():
            if count >= n_per_class:
                break
            # StudyInstanceUid was an absolute local path originally; only the
            # filename is meaningful now that images live in the dataset repo's images/ folder
            fname = os.path.basename(str(row["StudyInstanceUid"]))
            candidate = os.path.join(img_root, fname)
            if not os.path.exists(candidate):
                continue
            try:
                img = load_img(candidate)
            except Exception:
                continue
            images.append(img)
            texts.append(row["report_fr"])
            labels.append(cls)
            count += 1
    return images, texts, labels


# ──────────────────────────────────────────────────────────────────────────
# ENCODE HELPERS
# ──────────────────────────────────────────────────────────────────────────
@torch.inference_mode()
def encode_images(models, model_name, pil_images):
    bundle, preprocess, tokenizer = models[model_name]
    embs = []
    for i in range(0, len(pil_images), BATCH_SIZE):
        batch = torch.stack([preprocess(im) for im in pil_images[i:i + BATCH_SIZE]]).to(DEVICE)
        if model_name == "distilled":
            clip_model, _, _ = bundle
            emb = clip_model.encode_image(batch)
        else:
            emb = bundle.encode_image(batch)
        embs.append(F.normalize(emb.float(), dim=-1).cpu())
    return torch.cat(embs)


@torch.inference_mode()
def encode_texts(models, model_name, texts):
    bundle, preprocess, tokenizer = models[model_name]
    texts = list(texts)
    embs = []
    for i in range(0, len(texts), BATCH_SIZE):
        chunk = texts[i:i + BATCH_SIZE]
        if model_name == "biomedclip":
            toks = tokenizer(chunk).to(DEVICE)
            emb = bundle.encode_text(toks)
        elif model_name == "frenchclip":
            enc = tokenizer(chunk, return_tensors="pt", padding=True,
                             truncation=True, max_length=MAX_LENGTH).to(DEVICE)
            emb = bundle.encode_text(enc["input_ids"], enc["attention_mask"])
        else:
            _, bert, projection = bundle
            enc = tokenizer(chunk, return_tensors="pt", padding=True,
                             truncation=True, max_length=MAX_LENGTH).to(DEVICE)
            cls = bert(**enc).last_hidden_state[:, 0, :]
            emb = projection(cls)
        embs.append(F.normalize(emb.float(), dim=-1).cpu())
    return torch.cat(embs)


@st.cache_resource(show_spinner="Caching gallery embeddings…")
def build_embed_cache(_models, _gallery_images, _gallery_texts):
    cache = {}
    for name in _models:
        cache[name] = {
            "img": encode_images(_models, name, _gallery_images).cpu(),
            "txt": encode_texts(_models, name, _gallery_texts).cpu(),
        }
    return cache


# ──────────────────────────────────────────────────────────────────────────
# APP
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Multimodal Medical Retrieval — FR", layout="wide")
st.title("Multimodal Text–Image Retrieval — Medical Domain (French)")

if HF_TOKEN is None:
    st.warning("HF_TOKEN not found in secrets — private repos (gallery) will fail to load.")

with st.spinner("Loading models and gallery (first run can take a few minutes)…"):
    models = load_all_models()
    gallery_images, gallery_texts, gallery_labels = load_gallery()
    embed_cache = build_embed_cache(models, gallery_images, gallery_texts)

st.success(f"Ready — {len(gallery_images)} gallery items loaded.")

model_name = st.selectbox("Model", list(models.keys()), index=list(models.keys()).index("distilled"))
top_k = st.slider("Top-K", 1, 10, 5)

tab1, tab2 = st.tabs(["Text → Image", "Image → Text"])

with tab1:
    query = st.text_input("French query", placeholder="ex: opacité basale droite")
    if st.button("Search", key="search_text"):
        if query.strip():
            q = encode_texts(models, model_name, [query]).cpu()
            sims = (q @ embed_cache[model_name]["img"].T).squeeze(0)
            topk = torch.topk(sims, k=int(top_k))
            idxs = topk.indices.tolist()

            cols = st.columns(4)
            for rank, i in enumerate(idxs):
                with cols[rank % 4]:
                    st.image(gallery_images[i], caption=f"[{gallery_labels[i]}] sim={sims[i]:.3f}")
                    with st.expander("Report"):
                        st.write(gallery_texts[i])

with tab2:
    uploaded = st.file_uploader("Query image", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        query_img = Image.open(uploaded).convert("RGB")
        st.image(query_img, caption="Query image", width=300)
        if st.button("Search", key="search_image"):
            q = encode_images(models, model_name, [query_img]).cpu()
            sims = (q @ embed_cache[model_name]["txt"].T).squeeze(0)
            topk = torch.topk(sims, k=int(top_k))
            for i in topk.indices.tolist():
                st.write(f"**[{gallery_labels[i]}]** (sim={sims[i]:.3f})")
                st.write(gallery_texts[i])
                st.divider()
