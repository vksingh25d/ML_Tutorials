"""The tools the shopping agent may call. Each one reads a gold table."""
import pandas as pd
from rp_genai import embed, knowledge_base

kb, emb = knowledge_base()
weekly = pd.read_parquet("data/gold/store_sku_weekly.parquet")      # Ep 05 contract


def search_catalog(query: str, max_price: float = 1e9) -> str:
    """Find products in the RetailPulse catalog.

    Args:
        query: The kind of product, in plain English, without the price.
        max_price: Budget in dollars. Always set it when the shopper names a price.
    """
    hits = kb[(kb.source == "catalog") & (kb.price <= max_price)]
    scores = emb[hits.index] @ embed([query])[0]
    return "\n".join(hits.text.iloc[scores.argsort()[::-1][:3]])


def get_policy(topic: str) -> str:
    """Look up a RetailPulse store policy such as returns, shipping or warranty.

    Args:
        topic: The policy topic, for example "returns".
    """
    pol = kb[kb.source == "policy"]
    return pol.text.iloc[int((emb[pol.index] @ embed([topic])[0]).argmax())]


def weekly_sales(sku_id: int) -> str:
    """Average units of one product sold per store per week (a popularity signal).

    Args:
        sku_id: The product SKU number.
    """
    rows = weekly[weekly.sku_id == sku_id]
    return f"SKU {sku_id}: {rows.units.mean():.1f} units per store per week across {rows.store_id.nunique()} stores"


TOOLS = {f.__name__: f for f in (search_catalog, get_policy, weekly_sales)}
