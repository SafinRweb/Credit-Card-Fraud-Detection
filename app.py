import gradio as gr
import pandas as pd
import joblib

# 1. LOAD THE MASTER AI
print("⏳ Loading Master AI...")
model = joblib.load('fraud_detection_ai.joblib')
print("✅ AI Loaded Successfully!")

# 2. DEFINE THE PREDICTION FUNCTION
def predict_fraud(amount, hour, day, month, is_weekend, trans_type, location):
    # Create a DataFrame with the EXACT column names your pipeline expects
    input_data = pd.DataFrame([{
        'Amount': amount,
        'TransactionHour': hour,
        'TransactionDay': day,
        'TransactionMonth': month,
        'IsWeekend': 1 if is_weekend else 0,
        'TransactionType': trans_type,
        'Location': location
    }])
    
    # Get the exact risk percentage
    risk_score = model.predict_proba(input_data)[0, 1]
    
    # Apply the optimized 0.40 threshold to catch the "San Jose" criminals
    if risk_score >= 0.35:
        return f"❌ TRANSACTION BLOCKED (Fraud Detected)\nRisk Score: {risk_score*100:.2f}%"
    else:
        return f"✅ TRANSACTION APPROVED (Safe)\nRisk Score: {risk_score*100:.2f}%"

# 3. BUILD THE WEB INTERFACE
with gr.Blocks(theme=gr.themes.Soft()) as dashboard:
    gr.Markdown("# 🛡️ AI Fraud Detection System")
    gr.Markdown("Enter transaction details below to simulate a live API request to the Master AI.")
    
    with gr.Row():
        with gr.Column():
            amount = gr.Number(label="Transaction Amount ($)", value=1703.80)
            hour = gr.Slider(minimum=0, maximum=23, step=1, label="Hour of Day (0-23)", value=18)
            day = gr.Slider(minimum=0, maximum=6, step=1, label="Day of Week (0=Mon, 6=Sun)", value=5)
            month = gr.Slider(minimum=1, maximum=12, step=1, label="Month (1-12)", value=9)
            
        with gr.Column():
            is_weekend = gr.Checkbox(label="Is it a Weekend?", value=True)
            # CHANGED: Now a text box so you can type "purchase" exactly as it appears in the data
            trans_type = gr.Textbox(label="Transaction Type", value="purchase", placeholder="e.g. purchase, online, POS")
            location = gr.Textbox(label="Location (City/Country)", value="San Jose", placeholder="e.g. San Jose, Dhaka")
            
    submit_btn = gr.Button("🔍 Run Security Check", variant="primary")
    
    output_text = gr.Textbox(label="System Directive", lines=3, text_align="center")
    
    # Connect the button to the function
    submit_btn.click(
        fn=predict_fraud,
        inputs=[amount, hour, day, month, is_weekend, trans_type, location],
        outputs=output_text
    )

# 4. LAUNCH THE SERVER
if __name__ == "__main__":
    print("🌐 Launching Web Dashboard...")
    dashboard.launch(share=True)