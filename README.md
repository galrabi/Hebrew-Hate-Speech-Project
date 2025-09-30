# Detecting Offensive & Hateful Hebrew Tweets

## Overview
This project explores the detection of offensive and hateful language in Hebrew tweets.  
It was developed as a final project for the NLP course at Reichman University (IDC), 2025.

The work addresses two related tasks:
1. **Tweet-level classification** – deciding whether a tweet contains hate speech or offensive content.
2. **Phrase-level tagging** – identifying the exact spans (problematic phrases) that carry hateful or offensive meaning.

Unlike high-resource languages such as English, Hebrew lacks dedicated models and datasets for this problem.  
Our project fills this gap by combining classical machine learning baselines, transformer-based classifiers, and an LSTM sequence tagger.

---

## Dataset
- **Size:** 12,000 annotated Hebrew tweets  
- **Labels:** `Hate` or `None` (for classification)  
- **Additional annotations:** spans of text marked as *problematic phrases* (for tagging task)  
- The raw data is provided in `tweets.csv`.

---

## Methods
We experimented with several approaches:

### Classification
- **TF–IDF + Logistic Regression**  
- **TF–IDF + Linear SVM (LinearSVC)**  
- **TF–IDF + Gradient Boosted Decision Trees (GBDT)**  
- **XLM-RoBERTa base** (transformer model with weighted loss for class imbalance)

### Phrase-level Tagging
- **BiLSTM sequence tagger** with BIO encoding (`B-PROB`, `I-PROB`, `O`) trained on tokenized tweets.

---

## Results
- Classical baselines (TF–IDF + linear models) achieved solid performance with macro F1 around **0.70–0.71**.  
- XLM-RoBERTa significantly improved performance, reaching **macro F1 ≈ 0.80** and **accuracy ≈ 0.82**.  
- The BiLSTM phrase tagger achieved a **best token-level F1 ≈ 0.57** for problematic spans, showing feasibility but also highlighting the difficulty of this task in Hebrew.
