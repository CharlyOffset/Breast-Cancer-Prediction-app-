import streamlit as st
import pickle as pickle
import pandas as pd
import plotly.graph_objects as go
import numpy as np


def get_clean_data():
    data = pd.read_csv('Data/data.csv')
    data=data.drop(['Unnamed: 32', 'id'], axis=1)

    data['diagnosis']= data['diagnosis'].map({'M':1, 'B':0})
    
    return data


def add_sidebar():
      st.sidebar.header("Cell Nuclei Measurements")
      data = get_clean_data()

      
      slider_labels =[
       ('radius_mean', 'radius_mean'),
       ('texture_mean', 'texture_mean'),
       ('perimeter_mean', 'perimeter_mean'),
       ('area_mean', 'area_mean'),
       ('smoothness_mean', 'smoothness_mean'),
       ('compactness_mean', 'compactness_mean'),
       ('concavity_mean', 'concavity_mean'),
       ('concave points_mean', 'concave points_mean'),
       ('symmetry_mean', 'symmetry_mean'),
       ('fractal_dimension_mean', 'fractal_dimension_mean'),
       ('radius_se', 'radius_se'),
       ('texture_se', 'texture_se'),
       ('perimeter_se', 'perimeter_se'),
       ('area_se', 'area_se'),
       ('smoothness_se', 'smoothness_se'),
       ('compactness_se', 'compactness_se'),
       ('concavity_se', 'concavity_se'),
       ('concave points_se', 'concave points_se'),
       ('symmetry_se', 'symmetry_se'),
       ('fractal_dimension_se', 'fractal_dimension_se'),
       ('radius_worst', 'radius_worst'),
       ('texture_worst', 'texture_worst'),
       ('perimeter_worst', 'perimeter_worst'),
       ('area_worst', 'area_worst'),
       ('smoothness_worst', 'smoothness_worst'),
       ('compactness_worst', 'compactness_worst'),
       ('concavity_worst', 'concavity_worst'),
       ('concave points_worst', 'concave points_worst'),
       ('symmetry_worst', 'symmetry_worst'),
       ('fractal_dimension_worst', 'fractal_dimension_worst'),]
      input_dict = {}

      for label, key in slider_labels:
            input_dict[key]=st.sidebar.slider(
                  label,
                  min_value=float(0),
                  max_value=float(data[key].max()),
                  value=float(data[key].mean())
            )
      
      return input_dict

def get_scaled_values(input_dict):
      data = get_clean_data()

      X = data.drop(['diagnosis'], axis=1)

      scaled_dict = {}

      for key, value in input_dict.items():
            max_val = X[key].max()
            min_val =X[key].min()
            scale_value = (value -min_val) / (max_val - min_val)
            scaled_dict[key] = scale_value

      return scaled_dict

def get_radar_chart(input_dict):
      input_dict = get_scaled_values(input_dict)
      categories = ['radius','texture','perimeter',
              'area', 'smoothness', 'compactness', 'concavity_mean', 'concave points', 'symmetry', 'fractal_dimension']

      fig = go.Figure()

      fig.add_trace(go.Scatterpolar(
      r=[
            input_dict['radius_mean'], input_dict['texture_mean'], input_dict['perimeter_mean'], input_dict['area_mean'], input_dict['smoothness_mean'],
            input_dict['compactness_mean'], input_dict['concavity_mean'], input_dict['concave points_mean'], input_dict['symmetry_mean'],
            input_dict['fractal_dimension_mean']
      ],
      theta=categories,
      fill='toself',
      name='Mean Value'
      ))
      fig.add_trace(go.Scatterpolar(
          r=[
            input_dict['radius_se'], input_dict['texture_se'], input_dict['perimeter_se'], input_dict['area_se'], input_dict['smoothness_se'],
            input_dict['compactness_se'], input_dict['concavity_se'], input_dict['concave points_se'], input_dict['symmetry_se'],
            input_dict['fractal_dimension_se']
          ],
          theta=categories,
          fill='toself',
          name='Standard Error'
      ))
      fig.add_trace(go.Scatterpolar(
          r=[
            input_dict['radius_worst'], input_dict['texture_worst'], input_dict['perimeter_worst'], input_dict['area_worst'], input_dict['smoothness_worst'],
            input_dict['compactness_worst'], input_dict['concavity_worst'], input_dict['concave points_worst'], input_dict['symmetry_worst'],
            input_dict['fractal_dimension_worst']
          ],
          theta=categories,
          fill='toself',
          name='Worst Value'
      ))

      fig.update_layout(
          polar=dict(
            radialaxis=dict(
              visible=True,
              range=[0, 1]
            )),
          showlegend=True
      )

      return fig

def add_predictions(input_dict):
      model = pickle.load(open("model/model.pkl", "rb"))
      scaler = pickle.load(open("model/scaler.pkl", "rb"))

      input_array = np.array(list(input_dict.values())).reshape(1, -1)

      input_array_scaled = scaler.transform(input_array)
      

      prediction = model.predict(input_array_scaled)

      st.subheader("Cell cluster prediction")
      st.write("The cell cluster is :")

      if prediction[0] == 0:
            st.write("<span class='diagnosis benign'>Benign</span>", unsafe_allow_html=True)
      else:
            st.write("<span class='diagnosis malicious'>Malicious</span>", unsafe_allow_html=True)

      st.write("Probability of being Benign: ", model.predict_proba(input_array_scaled)[0][0])
      st.write("Probability of being Malicious: ", model.predict_proba(input_array_scaled)[0][1])

      st.write("This app can assit medical professionals in making a diagnosis, but should not be use as substitute for a prefessional diagnosis.")


def main():
    st.set_page_config(
        page_title="Breast Cancer Prediction",
        page_icon="female-doctor:",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    with open("assets/style.css") as f:
          st.markdown("<style>{}</style>".format(f.read()), unsafe_allow_html=True)

    input_dict=add_sidebar()
    

    with st.container():
          st.title("Breast Cancer Prediction")
          st.write("Please connect this app to your breast cytology lab to help diagnose breast cancer from your tissue sample")


    col1, col2 = st.columns([4,1])

    with col1:
          radar_chart = get_radar_chart(input_dict)
          st.plotly_chart(radar_chart)
    with col2:
          add_predictions(input_dict)




if __name__ == "__main__":
        main()