# Word2Vec: Efficient Estimation of Word Representations in Vector Space (Task 3)

## 📌 Overview
This repository contains a PyTorch implementation of the foundational **Word2Vec** models introduced by Tomas Mikolov et al. in their 2013 paper, *"Efficient Estimation of Word Representations in Vector Space."* This project demonstrates how to compute high-quality continuous vector representations of words from large text corpora using simple, highly efficient log-linear architectures that eliminate computationally expensive non-linear hidden layers.

## 🧠 Theory & Architectures

Traditional NLP systems treated words as isolated, atomic units (vocabulary indices) with zero inherent structural similarity. This model resolves that by mapping words into a continuous vector space where semantically similar words are placed near each other.

This project implements two core architectures:
1. **Continuous Bag-of-Words (CBOW):** Predicts a target (center) word based on its surrounding context words. The context word vectors are averaged in a shared projection layer, making the model fast and highly effective for syntactic tasks.
2. **Continuous Skip-gram:** The inverse of CBOW. It takes a single center word as input and predicts the surrounding context words. This architecture is slightly slower but vastly outperforms other models on complex semantic relationship tasks.

### ✨ Linear Regularities (Word Math)
A major breakthrough of these architectures is their ability to capture precise syntactic and semantic relationships as linear algebraic equations. For example:
> `vector("King") - vector("Man") + vector("Woman") ≈ vector("Queen")`

## 🛠️ Tech Stack & Tools
* **Language:** Python 3.x
* **Deep Learning Framework:** PyTorch (`torch`, `torch.nn`, `torch.optim`)
* **Data Processing:** `numpy`
* **Visualization:** `matplotlib`, `scikit-learn` (for t-SNE dimensionality reduction)

## 🗂️ Code Structure

* **`Embedding Layer (W Matrix)`:** An `nn.Embedding` lookup table translating discrete word indices into dense, continuous vector spaces.
* **`Linear Layer (W' Matrix)`:** An `nn.Linear` projection layer mapping hidden vectors back to the full vocabulary size to calculate output probabilities.
* **`forward(inputs)`:** Manages the forward pass (averaging context for CBOW or scoring vocabulary for Skip-gram).
* **`calculate_loss()`:** Utilizes `CrossEntropyLoss` to mimic the log-softmax objective for variation penalty.
* **`train_step()`:** Manages the training loop (clearing gradients, backpropagation, and SGD optimization).

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/BhushanDhavale99/Word2Vec-Model.git](https://github.com/BhushanDhavale99/Word2Vec-Model.git)
   cd Word2Vec-Model