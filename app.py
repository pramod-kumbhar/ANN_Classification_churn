import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

MODEL_PATH = "model.h5"


def load_model_compat(model_path):
    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except TypeError as exc:
        message = str(exc)
        if (
            ("InputLayer" not in message or "batch_shape" not in message)
            and ("Dense" not in message or "quantization_config" not in message)
        ):
            raise

        input_layer = tf.keras.layers.InputLayer
        dense_layer = tf.keras.layers.Dense
        original_from_config = input_layer.from_config
        original_dense_from_config = dense_layer.from_config

        def patched_from_config(config):
            config = dict(config)
            if "batch_shape" in config and "batch_input_shape" not in config:
                config["batch_input_shape"] = config.pop("batch_shape")
            config.pop("optional", None)
            return original_from_config(config)

        def patched_dense_from_config(config):
            config = dict(config)
            config.pop("quantization_config", None)
            if isinstance(config.get("dtype"), dict):
                config["dtype"] = config["dtype"].get("config", {}).get("name", "float32")
            return original_dense_from_config(config)

        input_layer.from_config = staticmethod(patched_from_config)
        dense_layer.from_config = staticmethod(patched_dense_from_config)
        try:
            return tf.keras.models.load_model(model_path, compile=False)
        finally:
            input_layer.from_config = original_from_config
            dense_layer.from_config = original_dense_from_config


# load the trained model
try:
    model = load_model_compat(MODEL_PATH)
except OSError:
    st.error(
        f"Could not find {MODEL_PATH}. Run experiments.ipynb again to create it, "
        "or place the trained model in this folder."
    )
    st.stop()

## load the encoder and scaler
with open('onehot_encode_geo.pkl','rb') as file:
    label_encoder_geo=pickle.load(file)
    
with open('label_encoder_gender.pkl','rb')as file:
    lable_encoder_gender=pickle.load(file) 
    
with open('scaler.pkl','rb') as file:
    scaler=pickle.load(file)      
 
 ## streamlit app
st.title('Customer Churn Prediction')

# user input
geography=st.selectbox('Geography',label_encoder_geo.categories_[0])
gender=st.selectbox('Gender',lable_encoder_gender.classes_)
age=st.slider('Age',18,92)
balance=st.number_input('Balance')
credit_score=st.number_input('Credit Score')
estimated_salary=st.number_input('Estimated Salary')
tenure=st.slider('Tenure',0,10)
num_of_products=st.slider('Number of Products',1,4)
has_cr_card=st.selectbox('Has Credit Card',[0,1])
is_active_member=st.selectbox('Is Active Member',[0,1])

# Prepare the input data
input_data=pd.DataFrame({
    'CreditScore':[credit_score],
    'Geography':[geography],
    'Gender':[lable_encoder_gender.transform([gender])[0]],
    'Age':[age],
    'Tenure':[tenure],
    'Balance':[balance],
    'NumOfProducts':[num_of_products],
    'HasCrCard':[has_cr_card],
    'IsActiveMember':[is_active_member],
    'EstimatedSalary':[estimated_salary]
})

## one-hot encode 'Geography'
geo_encoded=label_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df=pd.DataFrame(geo_encoded,columns=label_encoder_geo.get_feature_names_out(['Geography'])) 

# droping geography data after encoding
input_data=input_data.drop('Geography',axis=1)

## combine one hot encoded columns with input data
input_data=pd.concat([input_data.reset_index(drop=True),geo_encoded_df],axis=1)

## scale the input data
input_data_scaled=scaler.transform(input_data)

# predict churn
prediction=model.predict(input_data_scaled)
prediction_proba=prediction[0][0]

st.write(f'Churn Probability:{prediction_proba:.2f}')

if prediction_proba > 0.5:
    print('The customer is likely to churn.')
else:
    print('The customer is not likely to churn')    
    
