import logging
from io import BytesIO
import requests
from PIL import Image

import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from sentence_transformers import SentenceTransformer
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def collaborative_filtering(user_id, purchases, products):
    user_products = purchases[purchases["user_id"] == user_id]["product_id"].unique()
    similar_users = purchases[
        (purchases["product_id"].isin(user_products)) & (purchases["user_id"] != user_id)
    ]["user_id"].unique()

    if len(similar_users) == 0:
        return pd.DataFrame()

    scores = purchases[purchases["user_id"].isin(similar_users)].groupby("product_id")["quantity"].sum()

    recommendations = products[products["product_id"].isin(scores.index)].copy()
    recommendations = recommendations[~recommendations["product_id"].isin(user_products)]

    if recommendations.empty:
        return recommendations

    recommendations["score"] = recommendations["product_id"].map(scores)
    recommendations["source"] = "Collaborative Filtering"
    return recommendations.sort_values("score", ascending=False)


def content_based_filtering(user_id, purchases, browsing_history, products):
    history = purchases[purchases["user_id"] == user_id]["product_id"].tolist()
    if not browsing_history.empty:
        history += browsing_history[browsing_history["user_id"] == user_id]["product_id"].tolist()

    user_products = products[products["product_id"].isin(history)]
    if user_products.empty:
        return pd.DataFrame()

    categories = user_products["category"].unique()
    recommendations = products[products["category"].isin(categories)].copy()
    recommendations = recommendations[~recommendations["product_id"].isin(history)]

    recommendations["score"] = recommendations["ratings"] / 5.0
    recommendations["source"] = "Content Based"
    return recommendations.sort_values("score", ascending=False)


def hybrid_recommendation(user_id, purchases, browsing_history, products):
    cf = collaborative_filtering(user_id, purchases, products)
    cb = content_based_filtering(user_id, purchases, browsing_history, products)

    final = pd.concat([cf, cb], ignore_index=True)

    if final.empty:
        popular = purchases["product_id"].value_counts().head(5).index
        final = products[products["product_id"].isin(popular)].copy()
        final["score"] = 0.5
        final["source"] = "Popular Products"

    return final.sort_values("score", ascending=False).drop_duplicates("product_id")


class MultiModalModel(nn.Module):
    def __init__(self, num_users, num_products, embedding_dim=128):
        super().__init__()
        num_users = max(num_users, 1)
        num_products = max(num_products, 1)

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.product_embedding = nn.Embedding(num_products, embedding_dim)

        weights = ResNet50_Weights.DEFAULT
        self.image_encoder = resnet50(weights=weights)
        self.image_encoder.fc = nn.Linear(2048, embedding_dim)

        self.text_encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.text_projection = nn.Linear(384, embedding_dim)

        self.gcn = GCNConv(embedding_dim, embedding_dim)

        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 3, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def extract_image_features(self, urls, device):
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        images = []
        for url in urls:
            try:
                if not url:
                    raise ValueError("Empty URL")
                r = requests.get(url, timeout=3)
                img = Image.open(BytesIO(r.content)).convert("RGB")
                images.append(transform(img))
            except Exception:
                images.append(torch.zeros(3, 224, 224))

        batch = torch.stack(images).to(device)
        return self.image_encoder(batch)

    def forward(self, user_ids, product_ids, text_batch, edge_index=None, image_urls=None):
        user_emb = self.user_embedding(user_ids)
        product_emb = self.product_embedding(product_ids)

        if user_emb.size(0) == 1:
            user_emb = user_emb.expand(product_emb.size(0), -1)

        cf = user_emb * product_emb
        device = cf.device

        if image_urls and any(image_urls):
            image_emb = self.extract_image_features(image_urls, device)
        else:
            image_emb = torch.zeros_like(cf)

        if text_batch:
            text_features = self.text_encoder.encode(text_batch, convert_to_tensor=True).to(device)
            text_emb = self.text_projection(text_features)
        else:
            text_emb = torch.zeros_like(cf)

        combined = torch.cat([cf, image_emb, text_emb], dim=1)
        return self.fusion(combined)