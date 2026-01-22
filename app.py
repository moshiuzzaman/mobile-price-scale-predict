import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the Model
with open("mobile_price_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# Logic Function
def predict_price_range(battery_power, int_memory, m_dep, 
                        mobile_wt, pc, px_height, px_width, 
                        ram, sc_h, sc_w):
    
    # Input into a DataFrame (column names must match the training data)
    input_df = pd.DataFrame([[
        battery_power,  int_memory, m_dep, 
        mobile_wt,  pc, px_height, px_width, 
        ram, sc_h, sc_w
    ]], 
    columns=[
        'battery_power',  'int_memory', 'm_dep', 
        'mobile_wt', 'pc', 'px_height', 'px_width', 
        'ram', 'sc_h', 'sc_w'
    ])
    
    # Predict
    prediction = model.predict(input_df)[0]
    
    # Convert classification result to readable format
    price_labels = {
        0: "Low Cost (0)",
        1: "Medium Cost (1)",
        2: "High Cost (2)",
        3: "Very High Cost (3)"
    }
    
    return f"The predicted price range is: {price_labels[prediction]}"

# The App Interface
# Input components arranged according to mobile features
inputs = [
    gr.Number(label="Battery Power (mAh)"),
    gr.Number(label="Internal Memory (GB)"),
    gr.Number(label="Mobile Depth (cm)"),
    gr.Number(label="Mobile Weight (g)"),
    gr.Number(label="Primary Camera (Mega Pixels)"),
    gr.Number(label="Pixel Height"),
    gr.Number(label="Pixel Width"),
    gr.Number(label="RAM (MB)"),
    gr.Slider(5, 20, step=1, label="Screen Height (cm)"),
    gr.Slider(1, 20, step=1, label="Screen Width (cm)")
]

# Create interface
app = gr.Interface(
    fn=predict_price_range,
    inputs=inputs,
    outputs="text",
    title="Mobile Price Range Predictor",
    description="Enter the mobile specifications to predict its price range category (0-3)."
)

# Launch the app
app.launch(share=True)