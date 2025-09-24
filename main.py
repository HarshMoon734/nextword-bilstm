from datasets import load_dataset
import numpy as np
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

import tensorflow as tf
from tensorflow.keras.preprocessing.text import one_hot
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Bidirectional, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.text import Tokenizer

from sklearn.model_selection import train_test_split

import re

import json

import tensorflow.keras.backend as K

def perplexity(y_true, y_pred):
    cross_entropy = K.sparse_categorical_crossentropy(y_true, y_pred)
    return K.exp(K.mean(cross_entropy))

ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

text_file = ['train_text.txt','test_text.txt','validation_text.txt']

cp = []

for text in text_file:
    with open(text, "r") as f:
        cp.extend(f.readlines()[:3000])
    
def prepare_text(sentence):
    sent = re.sub('[^a-zA-Z]'," ",sentence)
    sent = sent.lower()
    sent = word_tokenize(sent)
    
    stp_word = set(stopwords.words('english'))
    
    lemmatizer = WordNetLemmatizer()
    
    final = []
    
    for w in sent:
        if w not in stp_word:
            final.append(lemmatizer.lemmatize(w))
            
    return " ".join(final)

voc_size = 10000
sent_len = 60
feature_size = 60

cp = [prepare_text(x) for x in cp]

tokenizer = Tokenizer(num_words=voc_size, oov_token="<OOV>")

tokenizer.fit_on_texts(cp)
cp = tokenizer.texts_to_sequences(cp)

# Save
token_json = tokenizer.to_json()
with open("tokenizer.json", "w", encoding='utf-8') as f:
    f.write(token_json)


cp = pad_sequences(cp, maxlen=sent_len, padding='post')

inputs = []
targets = []

for seq in cp:
    for i in range(1, len(seq)):
        input_seq = seq[:i]
        target_word = seq[i]
        
        input_seq = pad_sequences([input_seq], maxlen=sent_len-1, padding='pre')[0]
        
        inputs.append(input_seq)
        targets.append(target_word)

x = np.array(inputs)
y = np.array(targets)

x_train,x_test,y_train,y_test = train_test_split(x,y,train_size=0.6)
x_test,x_val,y_test,y_val = train_test_split(x_test,y_test,train_size=0.5)

model = Sequential()
model.add(Embedding(voc_size, feature_size, input_length = sent_len-1,mask_zero=True))
model.add(Bidirectional(LSTM(64, return_sequences=True)))
model.add(Dropout(0.3))
model.add(BatchNormalization())

model.add(Bidirectional(LSTM(32, return_sequences=True)))
model.add(Dropout(0.3))
model.add(BatchNormalization())

model.add(Bidirectional(LSTM(50, return_sequences=False)))
model.add(BatchNormalization())

model.add(Dense(128, activation="relu"))
model.add(Dense(64, activation="relu"))
model.add(Dense(voc_size, activation="softmax"))

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy", perplexity]
)

model.fit(x_train,y_train,validation_data = (x_val,y_val), epochs=25)

model.summary()

model.save("model.keras")
