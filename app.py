import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# --- Demo dataset ---
np.random.seed(42)
data = pd.DataFrame({
    "pH": np.random.uniform(6,9,50),
    "turbidity": np.random.uniform(1,10,50),
    "nitrate": np.random.uniform(0,50,50),
})
data["label_safe"] = (data["nitrate"] < 25).astype(int)
data["source"] = np.where(data["pH"] < 7.5, "Industrial runoff", "Agricultural runoff")

# --- Models ---
X = data[["pH","turbidity","nitrate"]]
y_lin = data["nitrate"]
y_log = data["label_safe"]
y_knn = np.where(data["source"]=="Industrial runoff",0,1)

lin_reg = LinearRegression().fit(X,y_lin)
log_reg = LogisticRegression().fit(X,y_log)
knn = KNeighborsClassifier(n_neighbors=3).fit(X,y_knn)

# --- Streamlit UI ---
st.title("💧 SmartWater Risk Assessment System")

ph = st.slider("pH",6.0,9.0,7.0,0.1)
turbidity = st.slider("Turbidity (NTU)",1.0,10.0,5.0,0.1)
nitrate = st.slider("Nitrate (mg/L)",0.0,50.0,10.0,0.5)

user_input = np.array([[ph,turbidity,nitrate]])
pred_concentration = lin_reg.predict(user_input)[0]
pred_safe = log_reg.predict(user_input)[0]
pred_source = knn.predict(user_input)[0]

st.write("**Predicted Nitrate Concentration:**", round(pred_concentration,2),"mg/L")
st.write("**Risk Classification:**", "Safe ✅" if pred_safe==1 else "Unsafe ⚠️")
st.write("**Water Source Category:**", "Agricultural runoff" if pred_source==1 else "Industrial runoff")

# --- Charts ---
data["pred_concentration"] = lin_reg.predict(X)

fig1 = px.scatter(data,x="nitrate",y="pred_concentration",
                  color=data["label_safe"].map({0:"red",1:"green"}),
                  title="Linear Regression: Actual vs Predicted Nitrate")
fig1.add_trace(go.Scatter(x=[nitrate],y=[pred_concentration],
                          mode="markers",marker=dict(color="blue",size=10),
                          name="Your Input"))
st.plotly_chart(fig1)

fig2 = go.Figure(data=[go.Bar(
    x=["Unsafe","Safe"],
    y=[(pred_safe==0)*1,(pred_safe==1)*1],
    marker_color=["red","green"]
)])
fig2.update_layout(title="Logistic Regression: Safe vs Unsafe")
st.plotly_chart(fig2)

fig3 = go.Figure(data=[go.Bar(
    x=["Industrial runoff","Agricultural runoff"],
    y=[(pred_source==0)*1,(pred_source==1)*1],
    marker_color=["blue","orange"]
)])
fig3.update_layout(title="KNN: Water Source Categorization")
st.plotly_chart(fig3)

