

import random
import numpy as np
import nltk
from tensorflow.keras.models import load_model

model = load_model("model.h5")

# converts user input to Bag of words
def preprocess(sentence):
    tokens = nltk.word_tokenize(sentence.lower())
    return [1 if w in tokens else 0 for w in words]


# chat loop
while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    bow = np.array(preprocess(user_input))
    prediction = model.predict(np.array([bow]))[0]
    intent = labels[np.argmax(prediction)]

    for i in data["intents"]:
        if i["tag"] == intent:
            print("Bot:", random.choice(i["responses"]))

