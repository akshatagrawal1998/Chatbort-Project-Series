


# importing required libraries

import json
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.preprocessing import LabelBinarizer

# NLP setup
nltk.download('punkt')
nltk.download('wordnet') 
lemmatizer = WordNetLemmatizer()

# load data
with open("intents.json") as file:
    data = json.load(file)

# prepare training data
# We’re pairing sentences with their intent

words = []
labels = []
documents = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        tokens = nltk.word_tokenize(pattern.lower())
        words.extend(tokens)
        documents.append((tokens, intent["tag"]))
    labels.append(intent["tag"])

# clean vocabulary
words = [lemmatizer.lemmatize(w) for w in words]
words = sorted(set(words))
labels = sorted(set(labels))

# Bag of words
training = []
output = []

encoder = LabelBinarizer()
output_labels = encoder.fit_transform(labels)

label_map = dict(zip(labels, output_labels))

for doc in documents:
    bag = [1 if w in doc[0] else 0 for w in words]
    training.append(bag)
    output.append(label_map[doc[1]])


# building neural network
# Input → pattern detection
# Dropout → avoids memorization
# Softmax → probability


model = Sequential()
model.add(Dense(128, activation='relu', input_shape=(len(words),)))
model.add(Dropout(0.5))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(labels), activation='softmax'))


# train and save the model
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(np.array(training), np.array(output), epochs=200, batch_size=8)
model.save("model.h5")
