"""RetailPulse text sample: realistic, messy reviews + support chats. Same ids as bronze.reviews. Seed 42."""
import numpy as np
import pandas as pd

ITEMS = {"Electronics": ["headphones", "charger", "smart watch", "speaker", "keyboard"],
         "Fashion": ["jacket", "sneakers", "jeans", "dress", "backpack"],
         "Home": ["blender", "lamp", "frying pan", "duvet", "kettle"],
         "Beauty": ["face cream", "shampoo", "perfume", "hair dryer", "lipstick"],
         "Grocery": ["coffee beans", "olive oil", "tea", "snack box", "pasta"],
         "Sports": ["yoga mat", "running shoes", "dumbbells", "water bottle", "tent"],
         "Toys": ["lego set", "puzzle", "drone", "board game", "doll"],
         "Books": ["novel", "cookbook", "notebook", "kids book", "textbook"]}
POS = ["Love this {item}, works perfectly", "Great quality for the price", "Best {item} I have bought in years",
       "Arrived early and well packed", "Exactly as described, very happy", "Super comfortable and looks great",
       "Battery lasts all day, impressed", "My kids love the {item}", "Would definitely buy again",
       "Not bad at all, actually really good", "Five stars, no complaints", "Excellent value, highly recommend"]
NEG = ["Stopped working after a week", "Poor quality, returning it", "The {item} arrived damaged",
       "Not as described, very disappointed", "Waste of money", "Took three weeks to arrive and the box was crushed",
       "Customer service never replied", "Cheap material, fell apart", "Wrong size sent, refund still pending",
       "Not worth it, would not recommend", "Great, another broken {item}. Just great", "Smells weird and leaks"]
NEU = ["It's ok, does the job", "Average {item}, nothing special", "Decent but a bit overpriced",
       "Good quality but delivery was slow", "Works fine, the colour is slightly different", "Fine for the price I guess",
       "Arrived on time. Haven't used the {item} much yet", "Not great, not terrible", "Some parts good, some not",
       "Packaging was damaged but the {item} is fine"]
EXTRA = [" <br/>", " !!!", " :)", " :(", " 👍", " 😡", " 10/10", "...", " lol", " #fail", " https://rtlp.ul/x9"]
FIRST = ["Priya", "James", "Wei", "Maria", "Ahmed", "Sofia", "Lucas", "Aisha", "Tom", "Yuki"]
LAST = ["Sharma", "Smith", "Chen", "Garcia", "Khan", "Rossi", "Silva", "Bello", "Brown", "Tanaka"]
CITIES = ["London", "Mumbai", "Berlin", "Toronto", "Sydney", "Paris", "Tokyo", "Chicago"]
INTENTS = {"delivery_delay": ["my order #{order} still hasn't arrived, it's been {n} days", "where is my parcel? tracking says delayed since {n} days",
                              "the courier missed the delivery to {city} again"],
           "refund": ["I returned the {item} {n} days ago and still no refund", "please refund order #{order}, I was charged twice",
                      "when will my money come back for the {item}?"],
           "damaged": ["the {item} arrived broken, the box was crushed", "my {item} is cracked, can I get a replacement?",
                       "received a damaged {item} in order #{order}"],
           "size_exchange": ["the {item} is too small, can I swap for a bigger size?", "wrong size sent for order #{order}",
                             "I need to exchange the {item} for a medium"],
           "payment": ["my card was declined but money left my account", "can I pay for order #{order} with gift card?",
                       "the discount code did not apply at checkout"],
           "account": ["I can't log in to my account, password reset not working", "please update my address to {city}",
                       "how do I delete my account and data?"]}


def _typo(s, rng):
    if len(s) < 8:
        return s
    i = int(rng.integers(1, len(s) - 2))
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]


def reviews(bronze_reviews, products, seed=42):
    rng = np.random.default_rng(seed)
    df = bronze_reviews.merge(products[["sku_id", "category"]], on="sku_id", how="left")
    out = []
    for r in df.itertuples():
        item = rng.choice(ITEMS[r.category])
        u = rng.random()
        bank = POS if r.rating >= 4 else NEG if r.rating <= 2 else NEU
        if u < 0.12:  # real ratings are noisy: text and stars sometimes disagree
            bank = NEU if bank is not NEU else (POS if rng.random() < 0.5 else NEG)
        parts = [rng.choice(bank).format(item=item)]
        if rng.random() < 0.45:
            parts.append(rng.choice(POS if bank is POS else NEG if bank is NEG else NEU).format(item=item).lower())
        t = ". ".join(parts)
        if rng.random() < 0.15:
            t = t.upper()
        if rng.random() < 0.2:
            t = _typo(t, rng)
        if rng.random() < 0.35:
            t += rng.choice(EXTRA)
        if rng.random() < 0.04:
            t += f" email me at {rng.choice(FIRST).lower()}{int(rng.integers(10, 99))}@mail.com"
        out.append("  " + t + " " if rng.random() < 0.1 else t)
    res = bronze_reviews[["review_id", "customer_id", "sku_id", "rating"]].copy()
    res["text"] = out
    return res


def chats(n=20_000, customers=100_000, seed=42):
    rng = np.random.default_rng(seed + 1)
    names = list(INTENTS)
    rows = []
    for i in range(n):
        intent = names[int(rng.integers(len(names)))]
        fn, ln, city = rng.choice(FIRST), rng.choice(LAST), rng.choice(CITIES)
        body = rng.choice(INTENTS[intent]).format(order=int(rng.integers(100000, 999999)), n=int(rng.integers(3, 21)),
                                                  city=city, item=rng.choice(sum(ITEMS.values(), [])))
        greet = rng.choice([f"Hi, this is {fn} {ln} from {city}.", f"Hello, {fn} here.", "Hi team,", f"Good morning, my name is {fn} {ln}."])
        contact = rng.choice(["", f" Call me on +44 7700 {int(rng.integers(100000, 999999))}.", f" My email is {fn.lower()}.{ln.lower()}@mail.com.", ""])
        rows.append({"chat_id": i + 1, "customer_id": int(rng.integers(1, customers + 1)), "intent": intent,
                     "text": f"{greet} {body[0].upper() + body[1:]}.{contact}"})
    return pd.DataFrame(rows)
