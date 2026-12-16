# 3-Class Arabic Sentiment Analysis (Deep Learning & AraBERTv02)

End-to-end **3-class Arabic Sentiment Analysis** (`Negative`, `Neutral`, `Positive`) built for our Natural Language Processing course at **Sohag University** on Google Colab (`T4 GPU`).

## Dataset & Preprocessing
- **Training set:** ~32,036 Arabic reviews | **Test set:** 1,000 reviews
- Preserved **Arabic negation words** and **emojis** during preprocessing to avoid losing sentiment polarity.

## Model Benchmark
Compared four architectures in `Arabic_Sentiment_Analysis_Final.ipynb`:
1. **LSTM** (TensorFlow)
2. **BiLSTM** (TensorFlow)
3. **Custom Transformer Encoder** (built from scratch in TensorFlow)
4. **AraBERTv02-Twitter-Large** (`aubmindlab/bert-large-arabertv02-twitter`, fine-tuned in PyTorch for 4 epochs)

### Best Model Results (`AraBERTv02-Twitter-Large`)
- **Validation Accuracy:** `87.33%`
- **Macro F1-Score:** `60.49%` *(reflecting `Neutral` class imbalance)*

## Interactive Gradio Web App
- Word-level sentiment explainability
- Arabic negation handling & hybrid domain-lexicon post-processing
- Batch CSV sentiment analysis

## How to Run (Google Colab — T4 GPU)
To avoid `CUDA Out of Memory`, run the notebook in two stages:
1. Run **Sections 1–7** (preprocessing & TensorFlow baselines).
2. Click **Runtime → Restart session**.
3. Run **Sections 8–11** (`AraBERTv02` fine-tuning & `Gradio` web app).

## Tech Stack
`Python` · `PyTorch` · `TensorFlow` · `Hugging Face Transformers` · `AraBERTv02` · `Gradio` · `Google Colab`
