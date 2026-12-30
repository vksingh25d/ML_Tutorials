"""Product names, features and store policies for the RetailPulse knowledge base (seeded, laptop scale)."""
BRANDS = ["Aurora", "Nordik", "Veloce", "Kairo", "Summit", "Lumen", "Pixel&Co", "Terra"]
ITEMS = {
    "Electronics": [("Wireless Earbuds", "Bluetooth 5.3, 30-hour battery, noise cancelling"), ("Smart Speaker", "voice assistant, Wi-Fi, room-filling sound"),
                    ("4K Action Camera", "waterproof to 10 m, image stabilisation"), ("USB-C Power Bank", "20,000 mAh, fast charging, fits in a pocket")],
    "Fashion": [("Rain Jacket", "waterproof, breathable, packable hood"), ("Leather Sneakers", "white leather, cushioned sole"),
                ("Wool Sweater", "merino wool, machine washable"), ("Denim Jeans", "slim fit, stretch denim")],
    "Home": [("Espresso Machine", "15-bar pump, milk frother"), ("Air Fryer", "5 litre basket, 8 presets, dishwasher-safe"),
             ("Robot Vacuum", "app control, 120-minute runtime, pet hair brush"), ("Cotton Bed Sheets", "400 thread count, queen size")],
    "Beauty": [("Vitamin C Serum", "brightening, fragrance free"), ("Hair Dryer", "ionic, 3 heat settings, quiet motor"),
               ("Sunscreen SPF 50", "water resistant, for sensitive skin"), ("Beard Trimmer", "cordless, 20 length settings")],
    "Grocery": [("Organic Coffee Beans", "medium roast, 1 kg, fair trade"), ("Green Tea", "100 bags, Japanese sencha"),
                ("Protein Bars", "box of 12, 20 g protein, no added sugar"), ("Olive Oil", "extra virgin, cold pressed, 1 litre")],
    "Sports": [("Trail Running Shoes", "waterproof, grippy outsole, lightweight"), ("Yoga Mat", "non-slip, 6 mm, eco-friendly"),
               ("Adjustable Dumbbells", "5 to 25 kg, quick-change dial"), ("Hiking Backpack", "30 litre, waterproof cover, hip belt")],
    "Toys": [("Building Blocks Set", "500 pieces, ages 6 and up"), ("Remote Control Car", "4WD, rechargeable, 25 km/h"),
             ("Plush Bear", "soft, machine washable, ages 0 and up"), ("Science Kit", "20 experiments, ages 8 and up")],
    "Books": [("Python Programming Guide", "beginner friendly, 2026 edition"), ("Mystery Novel", "paperback, bestseller"),
              ("Cookbook", "120 quick family recipes"), ("Children's Atlas", "illustrated, hardcover")],
}
POLICIES = [
    ("Returns policy", "Most items can be returned within 30 days of delivery for a full refund. Electronics have a 15-day return window and must include all accessories and the original box. Opened beauty products cannot be returned unless they arrived damaged."),
    ("Damaged or wrong item", "If an item arrives damaged or is not what you ordered, report it within 7 days with a photo in the app. RetailPulse ships a free replacement or gives a full refund, and you do not need to send the item back."),
    ("Shipping", "Standard shipping is free on orders over $35 and costs $4.99 otherwise. It takes 3 to 5 business days. Express shipping costs $12.99 and arrives in 1 to 2 business days."),
    ("Loyalty programme", "RetailPulse Rewards has three tiers. Members earn 1 point per dollar, Silver members earn 2 points per dollar, and Gold members earn 3 points per dollar plus free express shipping. 100 points are worth $1."),
    ("Price match", "If a major competitor sells the same item for less within 14 days of your purchase, RetailPulse refunds the difference. Marketplace sellers and flash sales are excluded."),
    ("Warranty", "All electronics carry a 1-year RetailPulse warranty against defects. Gold members get a 2-year warranty. Accidental damage is not covered."),
    ("Click and collect", "Order online and pick up in any of our 2,400 stores, usually within 2 hours. Orders are held for 5 days, then refunded automatically."),
    ("Privacy", "The RetailPulse assistant never reveals personal data such as email addresses, phone numbers, addresses or card numbers, and staff will never ask for your password."),
]
