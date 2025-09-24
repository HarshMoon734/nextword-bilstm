import json
import numpy as np
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

voc_size = 10000
sent_len = 60
input_len = sent_len - 1

with open("tokenizer.json", "r", encoding="utf-8") as f:
    tokenizer_json_str = f.read()
    tokenizer = tokenizer_from_json(tokenizer_json_str)


model = load_model("model.keras", compile=False)

import tensorflow.keras.backend as K
def perplexity(y_true, y_pred):
    cross_entropy = K.sparse_categorical_crossentropy(y_true, y_pred)
    return K.exp(K.mean(cross_entropy))
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy", perplexity])

def prepare_text(sentence):
    sent = re.sub('[^a-zA-Z]'," ", sentence)
    sent = sent.lower()
    sent = word_tokenize(sent)
    
    stp_word = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    final = [lemmatizer.lemmatize(w) for w in sent if w not in stp_word]
    return " ".join(final)

def predict_next_word(text):
    cleaned = prepare_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])[0]
    
    padded = pad_sequences([seq], maxlen=input_len, padding='pre')

    pred = model.predict(padded, verbose=0)
    next_word_index = np.argmax(pred)

    word_index = tokenizer.word_index
    index_word = {idx: word for word, idx in word_index.items() if idx < voc_size}

    return index_word.get(next_word_index, "<unknown>")

if __name__ == "__main__":
    import nltk

    while True:
        text = input("\nEnter a sentence (or type 'exit'): ").strip()
        if text.lower() == "exit":
            break
        next_word = predict_next_word(text)
        print(f"Predicted next word: {next_word}")
