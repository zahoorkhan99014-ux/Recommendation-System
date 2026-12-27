import pandas as pd
from database import db


# ==========================================================
# LOAD USERS
# ==========================================================

def load_users():

    users = list(db.users.find())

    users_data = []

    for user in users:

        users_data.append({

            "user_id": str(user.get("_id")),

            "name": user.get("name"),

            "email": user.get("email"),

            "role": user.get("role"),

            "created_at": user.get("createdAt")

        })

    return pd.DataFrame(users_data)


# ==========================================================
# LOAD PRODUCTS
# ==========================================================

def load_products():

    products = list(db.products.find())

    products_data = []

    for product in products:

        products_data.append({

            "product_id": str(product.get("_id")),

            "name": product.get("name"),

            "description": product.get("description"),

            "category": product.get("category"),

            "seller": product.get("seller"),

            "price": product.get("price"),

            "ratings": product.get("ratings"),

            "stock": product.get("stock"),

            "typeTag": product.get("typeTag")

        })

    return pd.DataFrame(products_data)


# ==========================================================
# LOAD PRODUCT IMAGES
# ==========================================================

def load_images():

    products = list(db.products.find())

    images_data = []

    for product in products:

        images = product.get("images", [])

        for image in images:

            images_data.append({

                "product_id": str(product.get("_id")),

                "image_url": image.get("url")

            })

    return pd.DataFrame(images_data)


# ==========================================================
# LOAD PURCHASE HISTORY
# ==========================================================

def load_purchases():

    orders = list(db.orders.find())

    purchase_data = []

    for order in orders:

        user_id = str(order.get("user"))

        order_items = order.get("orderItems", [])

        for item in order_items:

            product_id = item.get("product")

            if product_id:

                product_id = str(product_id)

            purchase_data.append({

                "user_id": user_id,

                "product_id": product_id,

                "quantity": item.get("quantity", 1),

                "purchase_date": order.get("createdAt"),

                "order_status": order.get("orderStatus")

            })

    purchases = pd.DataFrame(purchase_data)

    if not purchases.empty:

        purchases["quantity"] = pd.to_numeric(

            purchases["quantity"],

            errors="coerce"

        ).fillna(1)

    return purchases


# ==========================================================
# LOAD BROWSING HISTORY
# ==========================================================

def load_browsing():

    if "browsinghistories" not in db.list_collection_names():

        return pd.DataFrame(

            columns=[

                "user_id",

                "product_id",

                "timestamp"

            ]

        )

    browsing_history = list(db.browsinghistories.find())

    browsing_data = []

    for history in browsing_history:

        browsing_data.append({

            "user_id": str(history.get("user")),

            "product_id": str(history.get("product")),

            "timestamp": history.get("viewedAt")

        })

    return pd.DataFrame(browsing_data)


# ==========================================================
# LOAD EVERYTHING
# ==========================================================

def load_all_datasets():

    users = load_users()

    products = load_products()

    product_images = load_images()

    purchases = load_purchases()

    browsing_history = load_browsing()

    # ----------------------------
    # Convert numeric columns
    # ----------------------------

    if not products.empty:

        products["price"] = pd.to_numeric(

            products["price"],

            errors="coerce"

        )

        products["ratings"] = pd.to_numeric(

            products["ratings"],

            errors="coerce"

        )

        products["stock"] = pd.to_numeric(

            products["stock"],

            errors="coerce"

        )

    # ----------------------------
    # Merge first product image
    # ----------------------------

    if not product_images.empty:

        first_images = (

            product_images

            .drop_duplicates(subset="product_id")

            [["product_id", "image_url"]]

        )

        products = products.merge(

            first_images,

            on="product_id",

            how="left"

        )

    return (

        users,

        products,

        product_images,

        purchases,

        browsing_history

    )