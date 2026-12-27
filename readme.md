# ShopIt - E-Commerce Product Recommendation API

## Project Overview

This repository contains the backend recommendation engine API for the **ShopIt E-commerce platform**. The system uses a combination of classical filtering algorithms (collaborative, content-based, hybrid) and a multi-modal PyTorch deep learning architecture (processing user interactions, product descriptions, and image data) to serve real-time recommendations.

The Flask backend is configured as a production-ready RESTful API served via Gunicorn/Waitress WSGI, deployed on **Railway**, with CORS enabled to seamlessly connect with modern frontend applications hosted on **Vercel**.

---

## 🌐 Live Production Deployment

* **Backend Recommendation API (Railway):** `https://recommendationsystem-production-2749.up.railway.app`
* **Web Frontend (Vercel):** `https://shopit-frontend-taupe.vercel.app`
* **Database:** MongoDB Atlas (`ITshop` cluster)

---

## Key Features

* **Collaborative Filtering:** Recommends items based on purchase similarities across users.
* **Content-Based Filtering:** Analyzes product attributes and user browsing history to recommend related products.
* **Hybrid Approach:** Blends collaborative and content-based filtering with popular item fallbacks.
* **Multi-Modal Neural Network:** Fuses PyTorch user/product embeddings, Sentence Transformer text embeddings, image representations, and graph relationships.
* **Production-Ready REST API:** Decoupled JSON endpoints served via WSGI (`gunicorn`/`waitress`), equipped with health checks, background data reloading via APScheduler, and CORS configuration.

---

## Technologies Used

* **Python 3.10+**: Core runtime for data pipelines and ML inference.
* **Flask, Gunicorn & Waitress**: Production-ready WSGI web server framework.
* **Flask-CORS**: Cross-Origin Resource Sharing configured for Vercel integration.
* **PyTorch & PyTorch Geometric**: Multi-modal model architecture and graph representation learning.
* **Pandas & NumPy**: High-performance data manipulation and evaluation.
* **Sentence Transformers**: Text embedding extraction for product descriptions (`all-MiniLM-L6-v2`).
* **ResNet50 / Torchvision**: Visual feature extraction for product images.
* **PyMongo & MongoDB Atlas**: Cloud document database for users, products, orders, and browsing logs.

---

## System Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│              ShopIt React Frontend (Vercel)                 │
└──────────────────────────────┬──────────────────────────────┘
                               │
                       JSON API│HTTPS / CORS
                               ▼
┌─────────────────────────────────────────────────────────────┐
│           Flask + WSGI Backend API (Railway)                │
│                                                             │
│  ┌────────────────────┐  ┌─────────────────┐  ┌───────────┐  │
│  │   Collaborative    │  │  Content-Based  │  │  Hybrid   │  │
│  │     Filtering      │  │    Filtering    │  │  Engine   │  │
│  └────────────────────┘  └─────────────────┘  └───────────┘  │
│                                                             │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ Multi-Modal PyTorch Deep Learning Architecture        │  │
│  │  ├── User / Product Embeddings                        │  │
│  │  ├── Text Vectors (Sentence Transformers)             │  │
│  │  ├── Image Features (ResNet50)                        │  │
│  │  └── Product Graph Convolutional Networks (PyG)       │  │
│  └───────────────────────────────────────────────────────┘  │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                MongoDB Atlas Cloud Database                 │
│         (users, products, orders, browsinghistories)        │
└─────────────────────────────────────────────────────────────┘