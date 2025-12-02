import streamlit as st
import pandas 
import joblib

model = joblib.load("level.joblib")

st.title("Prediksi Level Coding Siswa")

hours = st.slider(1.0,5.5)
language = st.radio("preferred language",["Java","C++","Python"])
speed = st.slider("typing speed ",20.0,65.0)
impor = st.pills("import usage",["Yes","No"])
oop = st.pills("oops usage",["Yes","No"])

if st.button("prediksi", type="primary"):

             data_baru = pd.DataFrame([[hours,language,speed,impor,oop]],
                                     columns = ('hours_coding_daily', 'preferred_language', 'typing_speed','import_usage', 'oop_usage'))
             prediksi=model.predict(data_baru)[0]
             presentase=max(model.predict_proba(data_baru))[0]
             st.success(f"model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
             st.balloons()