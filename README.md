# Social-media-sentiment-analysis

## 1. Project overview

This project builds a **social media sentiment analysis pipeline** using a multiclass emotional dataset from Kaggle.  
The goal is to predict the **overall sentiment/emotion** of social media posts and compare a classical ML baseline (TF‑IDF + Logistic Regression) against a **fine‑tuned DistilBERT** transformer model.  

---

## 2. Dataset

- **Name:** Social Media Sentiments Analysis Dataset 📊  
- **Source:** Kaggle – `kashishparmar02/social-media-sentiments-analysis-dataset`  

Main columns:

- `Text`: Raw social media post.  
- `Sentiment`: Fine‑grained emotion label (many different strings, often with very few samples each).  
- Additional metadata: e.g. `Timestamp`, `Platform`, `Hashtags`, `Likes`, `Retweets`, `Country`, `User`.  

Because the raw labels are very sparse and noisy, they are mapped into a smaller set of grouped classes, for example:

- `positive` – joy, excitement, happiness, elation, contentment, gratitude, etc.  
- `negative` – sadness, anger, frustration, fear, hate, grief, loneliness, etc.  
- `neutral` – neutral, ambivalence, boredom, mild/unclear emotion.  
- `other` – rare or ambiguous labels.

---

## 3. Environment setup

### 3.1 Requirements

```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk torch transformers
