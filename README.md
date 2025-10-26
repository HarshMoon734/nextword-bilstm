# Next Word Prediction using Bi-Directional LSTM

This project implements a **Bidirectional Long Short-Term Memory (Bi-LSTM)** model for next-word prediction.  
It is trained on the **WikiText-103** dataset and learns to predict the most likely next word given a sequence of previous words.

---

## Overview

The model uses a Bi-LSTM architecture to capture both forward and backward dependencies in text, allowing it to understand richer contextual relationships for language modeling tasks such as next-word prediction.  
It also measures **perplexity** — a common metric in natural language modeling that evaluates how well a model predicts a sequence.

---

## Requirements

Install the required dependencies before running the script:

```bash
pip install numpy pandas tensorflow scikit-learn nltk datasets
```

Then download the required NLTK resources:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

---

## How It Works

1. **Dataset Loading**  
   The script loads the **WikiText-103** dataset from Hugging Face using:
   ```python
   from datasets import load_dataset
   ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
   ```
   A subset of lines (first 3000 from each split) is used for training and testing.

2. **Text Preprocessing**  
   Each sentence is cleaned and tokenized:
   - Removes non-alphabetic characters  
   - Converts to lowercase  
   - Removes stopwords  
   - Lemmatizes words  
   using NLTK’s `WordNetLemmatizer` and `stopwords` list.

3. **Tokenization and Sequence Preparation**  
   - A Keras `Tokenizer` with a vocabulary size of 10,000 words is used.  
   - Sentences are converted into sequences of integers.  
   - Sequences are padded to a fixed length of 60 tokens.  
   - For each sequence, all possible input-output word pairs are created:
     - Inputs: word sequences up to position *i*
     - Target: the word at position *i+1*
   - The tokenizer is also saved to `tokenizer.json` for later use.

4. **Data Splitting**  
   The data is divided into:
   - 60% training  
   - 20% validation  
   - 20% testing  

5. **Model Architecture**  
   The Bi-LSTM model consists of:
   - Embedding layer: `(vocab_size=10000, output_dim=60, input_length=59)`  
   - Bi-LSTM layers (64 → 32 → 50 units) with Dropout and BatchNormalization  
   - Dense layers (128 → 64 → vocab_size) with ReLU and Softmax activations  

6. **Compilation and Metrics**  
   The model is compiled with:
   ```python
   optimizer = "adam"
   loss = "sparse_categorical_crossentropy"
   metrics = ["accuracy", perplexity]
   ```
   A custom **perplexity** metric is defined as:
   ```python
   def perplexity(y_true, y_pred):
       cross_entropy = K.sparse_categorical_crossentropy(y_true, y_pred)
       return K.exp(K.mean(cross_entropy))
   ```

7. **Training and Saving**  
   The model is trained for 25 epochs with validation.  
   After training, it is saved as:
   ```
   model.keras
   ```

---

## Running the Script

To train and evaluate the model, simply run:

```bash
python main.py
```

After training completes, the model file `model.keras` and `tokenizer.json` will be saved in the project directory.

---

## Notes

- The code currently uses only the first 3000 lines from each split of WikiText-103 for efficiency.  
- You can adjust `voc_size`, `sent_len`, or the number of epochs to improve results.  
- The model predicts the next word by selecting the token with the highest softmax probability.  
- Perplexity is a key indicator of language model quality — lower values indicate better predictions.
