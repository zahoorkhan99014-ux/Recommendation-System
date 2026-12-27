import gc
import logging
import os

from apscheduler.schedulers.background import BackgroundScheduler
from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from flask_cors import CORS
import pandas as pd
import torch
from waitress import serve

from loader import load_browsing, load_images, load_products, load_purchases, load_users
from model import (
    MultiModalModel,
    collaborative_filtering,
    content_based_filtering,
    hybrid_recommendation,
)

# Disable gradient calculation globally to save memory
torch.set_grad_enabled(False)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "recommendation-secret-key")

CORS(app, origins=[
    "https://shopit-frontend-taupe.vercel.app",
    "http://localhost:5173",
    "http://localhost:3000"
])

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global State Variables
users = pd.DataFrame()
products = pd.DataFrame()
product_images = pd.DataFrame()
purchases = pd.DataFrame()
browsing_history = pd.DataFrame()

user_id_mapping = {}
product_id_mapping = {}
model = None


def rebuild_mappings():
    global user_id_mapping, product_id_mapping, products
    if not users.empty and "user_id" in users.columns:
        user_id_mapping = {uid: index for index, uid in enumerate(users["user_id"].unique())}
    if not products.empty and "product_id" in products.columns:
        product_id_mapping = {pid: index for index, pid in enumerate(products["product_id"].unique())}
        products["product_index"] = products["product_id"].map(product_id_mapping)


def load_datasets():
    global users, products, product_images, purchases, browsing_history, model

    # Clear previous objects to allow memory release
    del users, products, product_images, purchases, browsing_history
    if model is not None:
        del model

    users = load_users()
    products = load_products()
    product_images = load_images()
    purchases = load_purchases()
    browsing_history = load_browsing()

    if not products.empty:
        products["price"] = pd.to_numeric(products["price"], errors="coerce").fillna(0)
        products["ratings"] = pd.to_numeric(products["ratings"], errors="coerce").fillna(0)
        products["stock"] = pd.to_numeric(products["stock"], errors="coerce").fillna(0)

    if not purchases.empty and "quantity" in purchases.columns:
        purchases["quantity"] = pd.to_numeric(purchases["quantity"], errors="coerce").fillna(1)

    if not product_images.empty:
        first_images = product_images.drop_duplicates(subset="product_id")[["product_id", "image_url"]]
        products = products.merge(first_images, on="product_id", how="left")
        del first_images
    else:
        products["image_url"] = ""

    rebuild_mappings()

    # Re-instantiate model with updated dataset size
    model = MultiModalModel(len(user_id_mapping), len(product_id_mapping))
    model.eval()

    # Explicitly run garbage collection to free unreferenced memory
    gc.collect()
    logger.info("Datasets and Model updated successfully; memory reclaimed.")


# Initialize Startup Data
load_datasets()

# Run dataset update every 60 minutes instead of every 5 minutes
scheduler = BackgroundScheduler()
scheduler.add_job(load_datasets, trigger="interval", minutes=60)
scheduler.start()


@app.route("/")
def index():
    return render_template("index.html", products=products.fillna("").to_dict(orient="records"))


@app.route("/refresh")
def refresh():
    try:
        load_datasets()
        return jsonify({"success": True, "message": "Datasets refreshed successfully."})
    except Exception as e:
        logger.exception(e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/recommend", methods=["POST"])
def get_html_recommendations():
    try:
        user_id = str(request.form.get("user_id", "")).strip()
        algorithm = request.form.get("algorithm", "hybrid")

        if user_id not in user_id_mapping:
            flash("User ID not found.")
            return redirect(url_for("index"))

        # -----------------------------------------------------------------
        # 1. FETCH USER'S PAST PURCHASES AND BROWSING HISTORY
        # -----------------------------------------------------------------
        purchased_pids = (
            purchases[purchases["user_id"] == user_id]["product_id"].tolist()
            if not purchases.empty and "user_id" in purchases.columns else []
        )
        
        browsed_pids = (
            browsing_history[browsing_history["user_id"] == user_id]["product_id"].tolist()
            if not browsing_history.empty and "user_id" in browsing_history.columns else []
        )

        all_interacted_pids = list(set(purchased_pids + browsed_pids))

        # Get full product details for interacted items
        interacted_df = products[products["product_id"].isin(all_interacted_pids)].copy()
        
        if not interacted_df.empty:
            interacted_df["source"] = interacted_df["product_id"].apply(
                lambda pid: "Purchased" if pid in purchased_pids else "Browsed"
            )
            interacted_products = interacted_df.fillna("").to_dict(orient="records")
        else:
            interacted_products = []

        # -----------------------------------------------------------------
        # 2. RUN RECOMMENDATION ALGORITHM
        # -----------------------------------------------------------------
        if algorithm == "collaborative":
            recommendations = collaborative_filtering(user_id, purchases, products)
        elif algorithm == "content-based":
            recommendations = content_based_filtering(user_id, purchases, browsing_history, products)
        elif algorithm == "hybrid":
            recommendations = hybrid_recommendation(user_id, purchases, browsing_history, products)
        elif algorithm == "multi-modal":
            user_tensor = torch.tensor([user_id_mapping[user_id]])
            product_tensor = torch.tensor(products["product_index"].values)
            descriptions = products["description"].fillna("").tolist()
            image_urls = products["image_url"].fillna("").tolist()

            with torch.no_grad():
                output = model(
                    user_ids=user_tensor,
                    product_ids=product_tensor,
                    text_batch=descriptions,
                    image_urls=image_urls
                )

            recommendations = products.copy()
            recommendations["score"] = output.squeeze().numpy()
            recommendations["source"] = "Multi Modal"
        else:
            flash("Invalid algorithm selected.")
            return redirect(url_for("index"))

        # Filter out products already bought/seen from recommended items
        recommendations = recommendations[~recommendations["product_id"].isin(all_interacted_pids)]

        if "score" in recommendations.columns:
            recommendations = recommendations.sort_values("score", ascending=False)

        # -----------------------------------------------------------------
        # 3. PASS BOTH HISTORIES & RECOMMENDATIONS TO JINJA
        # -----------------------------------------------------------------
        return render_template(
            "recommendations.html",
            interacted_products=interacted_products,
            recommended_products=recommendations.fillna("").to_dict(orient="records")
        )

    except Exception as e:
        logger.exception(e)
        flash(str(e))
        return redirect(url_for("index"))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": "Recommendation Engine",
        "users": len(users),
        "products": len(products),
        "orders": len(purchases)
    })


@app.route("/api/products", methods=["GET"])
def get_products():
    return jsonify({
        "success": True,
        "count": len(products),
        "products": products.fillna("").to_dict(orient="records")
    })


@app.route("/api/recommend", methods=["GET", "POST"])
def api_recommend():
    try:
        if request.method == "POST":
            data = request.get_json(silent=True) or request.form
            user_id = str(data.get("user_id", "")).strip()
            algorithm = data.get("algorithm", "hybrid")
        else:
            user_id = str(request.args.get("user_id", "")).strip()
            algorithm = request.args.get("algorithm", "hybrid")

        if user_id not in user_id_mapping:
            return jsonify({"success": False, "message": "User not found."}), 404

        purchased_products = []
        if not purchases.empty and "user_id" in purchases.columns:
            purchased_products = purchases[purchases["user_id"] == user_id]["product_id"].unique()

        if algorithm == "collaborative":
            recommendations = collaborative_filtering(user_id, purchases, products)
        elif algorithm == "content-based":
            recommendations = content_based_filtering(user_id, purchases, browsing_history, products)
        elif algorithm == "hybrid":
            recommendations = hybrid_recommendation(user_id, purchases, browsing_history, products)
        elif algorithm == "multi-modal":
            user_tensor = torch.tensor([user_id_mapping[user_id]])
            product_tensor = torch.tensor(products["product_index"].values)
            descriptions = products["description"].fillna("").tolist()
            image_urls = products["image_url"].fillna("").tolist()

            with torch.no_grad():
                output = model(
                    user_ids=user_tensor,
                    product_ids=product_tensor,
                    text_batch=descriptions,
                    image_urls=image_urls
                )

            recommendations = products.copy()
            recommendations["score"] = output.squeeze().numpy()
            recommendations["source"] = "Multi Modal"
        else:
            return jsonify({"success": False, "message": "Invalid algorithm."}), 400

        recommendations = recommendations[~recommendations["product_id"].isin(purchased_products)]

        if "score" in recommendations.columns:
            recommendations = recommendations.sort_values("score", ascending=False)

        return jsonify({
            "success": True,
            "user_id": user_id,
            "algorithm": algorithm,
            "recommended_products": recommendations.fillna("").to_dict(orient="records")
        })

    except Exception as e:
        logger.exception(e)
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    print(f"Starting Waitress production server on http://0.0.0.0:{port}")
    serve(app, host="0.0.0.0", port=port)