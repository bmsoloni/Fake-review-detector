from src.pipeline import load_model, predict_one

m = load_model()
reviews = [
    ("FAKE", "I have bought many products online, but this is by far the greatest product in history. Perfect quality, perfect delivery, perfect everything."),
    ("FAKE", "Best product ever!!! Absolutely amazing!!! Changed my life completely. Everyone should buy this right now. 100% recommended!!!"),
    ("FAKE", "Wow wow wow! Fantastic, incredible, unbelievable! Worth every penny. Don't think, just buy!"),
    ("FAKE", "Received it yesterday and I'm already sure it's the best product available on the market. Highly recommend to all my friends and family."),
    ("FAKE", "Excellent product. Excellent service. Excellent quality. Excellent packaging. Excellent seller."),
    ("FAKE", "I've tried so many brands, but nothing compares to this. Best purchase I have ever made in my life."),
    ("GENUINE", "Battery lasts around 6 hours with moderate use. Charging takes 2 hours. Build quality decent but plastic feels cheap."),
    ("GENUINE", "Product is good but the sound is a bit less, you can manage it though."),
    ("GENUINE", "Screen is clear but I wish the battery lasted longer than 4 hours."),
]

correct = 0
for expected, r in reviews:
    res = predict_one(m, r)
    pred = res["label"].upper()
    ok = "OK" if pred == expected else "WRONG"
    if pred == expected:
        correct += 1
    print(f"[{ok}] Expected:{expected:7} Got:{pred:7} {res['confidence']:5.1f}%  {r[:75]}")

print(f"\n{correct}/{len(reviews)} correct")
