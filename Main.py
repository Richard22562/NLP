import requests
from Config import HF_API_KEY
MODEL_ID = "facebook/bart-large-mnli"
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_ID}"
HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}
TOPICS = ["Sports", "Technology", "Business", "Politics", "Health"]
def ask_hf(headline):
    r=requests.post(API_URL,headers=HEADERS,json={"inputs":headline,"parameters":{"candidate_labels":TOPICS}}, timeout=30)
    if not r.ok:
        raise RuntimeError(F"HF error {r.status_code}: {r.text}")
    return r.json()
def bar(score):return "█" * int(score*100//10)+"░"*(18-int(score*100//10))
def show(headline,preds):
    best=max(preds,key=lambda x:x["score"])
    print(f"\n{'='*60}\n News Topic Classifier\n{'='*60}")
    print(f"Headline:{headline}\nBest topic: {best['label']}\nConfidence:{best["score"]*100:.1f}%[{bar(best['score'])}]")
    print("\nTop 3 guesses:")
    for i, p in enumerate(sorted(preds,key=lambda x:x["score"],reverse=True)[:3],1):
        print(f"{1}.{p['label']:<11}{p['score']*100:.1f}%[{bar(p['score'])}]")
    print("="*60)
def main():
    print("Welcome! Type a news headline and I'll guess the topic.\nTopics:", ", ".join(TOPICS), "\nType 'exit' to stop.\n")
    while True:
        headline = input("Headline: ").strip()
        if headline.lower() == "exit": return print("Bye! Keep coding 🚀")
        if not headline: print("Please type a headline.\n"); continue
        try:
            preds = ask_hf(headline)
            show(headline, preds) if preds and "label" in preds[0] else print("Oops! Unexpected reply:", preds)
        except Exception as e:
            print("\n⚠️ Oops! Something went wrong.\nReason:", e, "\nTip: Check HF_API_KEY + internet.\n")
if __name__ == "__main__":
    main()