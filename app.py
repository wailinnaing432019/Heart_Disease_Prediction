import streamlit as st
import numpy as np
import pickle


model=pickle.load(open("heart_disease.pkl",'rb'))
scaler=pickle.load(open("scaler.pkl",'rb'))

st.title("Heart Disease Prediction")
st.write("Fill the following detail to predict ")

age=st.number_input("Age",20,100,50)
sex=st.selectbox("Sex",[0,1],format_func=lambda x:"Female" if x==0 else "Male")
cp=st.selectbox("Chest Pain Type(cp)",[0,1,2,3])
chol=st.number_input("Cholesterol(chol)",100,600,200)
trestbps=st.number_input("Resing Blood Pressure(treslop)",80,200,120)
fbs=st.selectbox("Fasting Blood Sugar>120 mg/dl(fbs)",[0,1])
restcg=st.selectbox("Resting ECG(restcg)",[0,1,2])
thalach=st.number_input("Max Heart Rate Achived (thalach)",60,250,150)
exang=st.selectbox("Exercise Include Angina (exange)",[0,1])
oldpeak=st.number_input("ST depression(oldpeak)",0.0,6.0,1.0)
slope=st.selectbox("Slope of ST(slope)",[0,1,2,3,4])
ca=st.selectbox("Number of Majaor Vessels (ca)",[0,1,2,3,4])
thal=st.selectbox("Thalassemia (thal)",[0,1,2,3])

if st.button("Predict"):
    input_data=np.array([[age,sex,cp,trestbps,chol,fbs,restcg,thalach,exang,oldpeak,slope,ca,thal]])
    input_data_scaled=scaler.transform(input_data)
    prdiction=model.predict(input_data_scaled)
    if prdiction[0]==1:
        st.success("the person is likely to heart disease")
    else:
        st.success("The person is not likely to heartt disease")