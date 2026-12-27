import os
import pandas as pd
from pymongo import MongoClient
from dotenv import load_dotenv


# ---------------------------------------
# LOAD ENVIRONMENT VARIABLES
# ---------------------------------------

load_dotenv()


MONGO_URI = os.getenv("MONGO_URI")


if not MONGO_URI:
    raise Exception("MONGO_URI not found in .env file")


# ---------------------------------------
# CONNECT TO MONGODB ATLAS
# ---------------------------------------

client = MongoClient(MONGO_URI)


# Your actual database name
db = client["ITshop"]


print("\nConnected to MongoDB")


# Check collections data
print("--------------------------------")
print("Users:", db.users.count_documents({}))
print("Products:", db.products.count_documents({}))
print("Orders:", db.orders.count_documents({}))
print("--------------------------------\n")



# ======================================================
# USERS EXPORT
# ======================================================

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



users_df = pd.DataFrame(users_data)


users_df.to_csv(
    "users_expanded.csv",
    index=False
)


print(
    f"users_expanded.csv created ({len(users_df)} records)"
)




# ======================================================
# PRODUCTS EXPORT
# ======================================================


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



products_df = pd.DataFrame(products_data)


products_df.to_csv(

    "products_expanded.csv",

    index=False

)


print(
    f"products_expanded.csv created ({len(products_df)} records)"
)




# ======================================================
# PRODUCT IMAGES EXPORT
# ======================================================


images_data = []


for product in products:


    images = product.get("images", [])


    for image in images:


        images_data.append({

            "product_id": str(product.get("_id")),

            "image_url": image.get("url")

        })



images_df = pd.DataFrame(images_data)



images_df.to_csv(

    "product_images_expanded.csv",

    index=False

)



print(
    f"product_images_expanded.csv created ({len(images_df)} records)"
)




# ======================================================
# ORDERS -> PURCHASE HISTORY EXPORT
# ======================================================


orders = list(db.orders.find())


purchase_data = []



for order in orders:


    user_id = str(order.get("user"))


    order_items = order.get(
        "orderItems",
        []
    )


    for item in order_items:


        # Product ID handling
        product_id = item.get("product")


        if product_id:

            product_id = str(product_id)



        purchase_data.append({

            "user_id": user_id,

            "product_id": product_id,

            "quantity": item.get(
                "quantity",
                1
            ),

            "purchase_date": order.get(
                "createdAt"
            ),

            "order_status": order.get(
                "orderStatus"
            )

        })




purchase_df = pd.DataFrame(purchase_data)



purchase_df.to_csv(

    "purchases_expanded.csv",

    index=False

)



print(
    f"purchases_expanded.csv created ({len(purchase_df)} records)"
)




# ======================================================
# BROWSING HISTORY EXPORT
# ======================================================

browsing_data = []

# Check whether collection exists
if "browsinghistories" in db.list_collection_names():

    browsing_history = list(db.browsinghistories.find())

    for history in browsing_history:

        browsing_data.append({

            "user_id": str(history.get("user")),

            "product_id": str(history.get("product")),

            "timestamp": history.get("viewedAt")

        })

    browsing_df = pd.DataFrame(browsing_data)

    browsing_df.to_csv(

        "browsing_history_expanded.csv",

        index=False

    )

    print(
        f"browsing_history_expanded.csv created ({len(browsing_df)} records)"
    )

else:

    print("Browsing history collection not found.")

    browsing_df = pd.DataFrame(

        columns=[
            "user_id",
            "product_id",
            "timestamp"
        ]

    )

    browsing_df.to_csv(

        "browsing_history_expanded.csv",

        index=False

    )

    print("Empty browsing_history_expanded.csv created")



# ======================================================
# COMPLETED
# ======================================================


print("\n================================")
print("All CSV files generated successfully!")
print("================================")