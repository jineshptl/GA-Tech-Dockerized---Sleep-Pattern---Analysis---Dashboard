# app.py
from flask import Flask, render_template, request
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import io
import base64

# Try importing kagglehub
try:
    import kagglehub
except ImportError:
    kagglehub = None

app = Flask(__name__)

# -------------------------
# Load Dataset Safely
# -------------------------
df = pd.DataFrame()
try:
    if kagglehub:
        path = kagglehub.dataset_download("mdsultanulislamovi/sleep-disorder-diagnosis-dataset")
        csv_file = os.path.join(path, "Sleep_health_and_lifestyle_dataset.csv")
        df = pd.read_csv(csv_file)
except Exception as e:
    print("Dataset loading error:", e)
    df = pd.DataFrame()

# Ensure required columns exist
required_cols = ["BMI Category", "Sleep Disorder", "Sleep Duration",
                 "Quality of Sleep", "Physical Activity Level", "Age"]
for col in required_cols:
    if col not in df.columns:
        df[col] = 0  # fallback to avoid crashes

# Calculate BMI & Sleep info
def calculate_bmi_info(weight_val, height_val):
    if weight_val <= 0 or height_val <= 0:
        return None, None, "Please enter valid weight and height!"
    
    bmi = (weight_val / (height_val ** 2)) * 703.0
    categories = ['Underweight', 'Normal', 'Overweight', 'Obese']
    ranges = [0, 18.5, 25, 30, 100]  # max BMI
    category = 'Obese'
    for i in range(len(ranges)-1):
        if ranges[i] < bmi <= ranges[i+1]:
            category = categories[i]
            break

    # Sleep disorder for BMI category
    most_common = df.groupby("BMI Category")["Sleep Disorder"].agg(lambda x: x.value_counts().idxmax() if not x.empty else None)
    disorder = most_common.get(category, None)
    disorder_text = "✅ No common sleep disorder" if pd.isna(disorder) else f"⚠️ {disorder}"

    return round(bmi, 1), category, disorder_text

# Convert matplotlib figure to HTML image
def fig_to_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_bytes = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return f'<img src="data:image/png;base64,{img_bytes}" class="img-fluid mb-3">'

soft_colors = ['#a6cee3', '#b2df8a', '#fb9a99', '#fdbf6f']

# Generate all figures
def generate_figures():
    figs = {}
    try:
        # Sleep Duration vs Stress Level
        fig1, ax1 = plt.subplots()
        df[['Sleep Duration', 'Stress Level']].plot(ax=ax1, color=soft_colors[:2])
        ax1.set_title('Sleep Duration vs Stress Level', fontsize=12, fontweight='bold')
        figs['fig_sleep_stress'] = fig_to_img(fig1)
    except Exception as e:
        figs['fig_sleep_stress'] = f"<p>Error generating chart: {e}</p>"

    try:
        # Quality of Sleep vs Physical Activity Level
        fig2, ax2 = plt.subplots()
        df[['Quality of Sleep', 'Physical Activity Level']].plot(ax=ax2, color=soft_colors[1:3])
        ax2.set_title('Quality of Sleep vs Physical Activity Level', fontsize=12, fontweight='bold')
        figs['fig_sleep_quality'] = fig_to_img(fig2)
    except Exception as e:
        figs['fig_sleep_quality'] = f"<p>Error generating chart: {e}</p>"

    try:
        # Sleep Duration vs Quality of Sleep
        fig3, ax3 = plt.subplots()
        df[['Sleep Duration', 'Quality of Sleep']].plot(ax=ax3, color=soft_colors[:2])
        ax3.set_title('Sleep Duration vs Quality of Sleep', fontsize=12, fontweight='bold')
        figs['fig_sleep_vs_quality'] = fig_to_img(fig3)
    except Exception as e:
        figs['fig_sleep_vs_quality'] = f"<p>Error generating chart: {e}</p>"

    try:
        # Average Physical Activity by BMI Category
        fig4, ax4 = plt.subplots()
        df.groupby('BMI Category')['Physical Activity Level'].mean().plot(kind='bar', ax=ax4, color=soft_colors[1])
        ax4.set_title('Average Physical Activity by BMI Category', fontsize=12, fontweight='bold')
        figs['fig_avg_activity_bmi'] = fig_to_img(fig4)
    except Exception as e:
        figs['fig_avg_activity_bmi'] = f"<p>Error generating chart: {e}</p>"

    try:
        # Average Sleep Hours by Age
        fig5, ax5 = plt.subplots()
        df.groupby('Age')['Sleep Duration'].mean().plot(ax=ax5, color=soft_colors[0])
        ax5.set_title('Average Sleep Hours by Age', fontsize=12, fontweight='bold')
        figs['fig_avg_sleep_age'] = fig_to_img(fig5)
    except Exception as e:
        figs['fig_avg_sleep_age'] = f"<p>Error generating chart: {e}</p>"

    return figs

@app.route("/", methods=["GET", "POST"])
def index():
    bmi = category = disorder = None
    active_tab = "visuals"
    if request.method == "POST":
        try:
            weight = float(request.form.get("weight", 0))
            height = float(request.form.get("height", 0))
        except ValueError:
            weight = height = 0
        bmi, category, disorder = calculate_bmi_info(weight, height)
        active_tab = "info"

    figs = generate_figures()

    summary = {
        'avg_sleep': round(df['Sleep Duration'].mean(), 1) if not df.empty else 'N/A',
        'avg_bmi': round(df['BMI'].mean(), 1) if 'BMI' in df.columns else 'N/A',
        'top_disorder': df['Sleep Disorder'].mode()[0] if not df['Sleep Disorder'].empty else 'N/A',
        'bmi_sleep_corr': round(df['BMI'].corr(df['Sleep Duration']), 2) if 'BMI' in df.columns else 'N/A'
    }

    return render_template(
        "index.html",
        bmi=bmi,
        category=category,
        disorder=disorder,
        figs=figs,
        summary=summary,
        active_tab=active_tab
    )

@app.errorhandler(500)
def internal_error(e):
    return f"<h3>Internal Server Error:</h3><p>{str(e)}</p>", 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
