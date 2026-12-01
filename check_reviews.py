# ruff: noqa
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
    # The Durgesh review from screenshot — MUST be genuine
    ("GENUINE", "For my size I ordered UK 10 but they were quite narrow at the toe box, like they didn't fit my GIANT AHH Foot but yeah THEY ARE QUITE GOOD BUT NARROW SHOE BOX FOR SOME PEOPLE As honestly idk much about like EVA AND SHOE Material and all but these seem like a good material from Puma like better obviously than in feel from Sprakz or Campus in this range"),
    # Short but genuine
    ("GENUINE", "Good product, fast delivery."),
    ("GENUINE", "Works as expected. No complaints so far."),
    ("GENUINE", "Decent build. The cable is a bit short but overall fine."),
    # Short AND vague — legitimately suspicious
    ("FAKE", "O tenis e Original perfeito recomendo."),
    ("FAKE", "Amazing product! Highly recommend to everyone!"),
    ("FAKE", "Best ever. Love it so much."),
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
