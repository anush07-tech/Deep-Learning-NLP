# step 1: Import Libraries and load the model

import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

# load the IMDB dataset word index

word_index=imdb.get_word_index()
reverse_word_index={value:key for key,value in word_index.items()}

# Load the pre-trained model with reLu activation

model=load_model('simple_rnn_imdb.h5')

# Helper functions

# Function to decode review

def decode_review(encode_review):
    return ' '.join([reverse_word_index.get(i - 3,'?') for i in encode_review])

# Function to preprocess user input

def preprocess_text(text):
    words=text.lower().split()
    encoded_review=[word_index.get(word,2) + 3 for word in words]
    padded_review=sequence.pad_sequences([encoded_review],maxlen=500)
    return padded_review


# prediction Function

def predict_sentiment(review):
    preprocessed_input=preprocess_text(review)
    prediction=model.predict(preprocessed_input)

    sentiment='Positive' if prediction[0][0]>0.5 else 'Negative'

    return sentiment,prediction[0][0]


# Streamlit app
import streamlit as st
st.title("Imdb Movie Review sentiment Analysis")
st.write('Enter your review to classify Positive or Negative')

# user input

user_input=st.text_area('Movie Review')

if st.button('classify'):

    preprocessed_input=preprocess_text(user_input)

    # make prediction

    prediction=model.predict(preprocessed_input)
    sentiment='Positive' if prediction[0][0]>0.5 else 'Negative'

    # Display the result
    st.write(f'sentiment:{sentiment}')
    st.write(f'Prediction Score:{prediction[0][0]}')
else:
    st.write('Please enter a moview review')