from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# --- 1. LOAD MODEL & SCALER YANG BENAR ---
# Kita buka "kotak" (dictionary) dulu, baru ambil isinya
with open('model_iklim.pkl', 'rb') as f:
    loaded_data = pickle.load(f)

# Ambil 'mesin', 'meteran', dan 'pengolah data (PCA)' dari dalam kotak
model = loaded_data['model']    # Model KMeans
scaler = loaded_data['scaler']  # StandardScaler
pca = loaded_data['pca']       # Principal Component Analysis

# Mapping berdasarkan referensi user
CLUSTER_MAPPING = {
    0: 'kritis',   # BAHAYA / KRITIS 🔥
    1: 'menengah', # WASPADA ⚠️
    2: 'stabil'    # AMAN / STABIL 🌳
}

@app.route('/', methods=['GET'])
def index():
    return render_template('form.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # --- 2. AMBIL DATA DARI FORM ---
        avg_temp = float(request.form.get('avg_temp'))
        co2_emissions = float(request.form.get('co2_emissions'))
        forest_area = float(request.form.get('forest_area'))
        
        # --- 3. PREPROCESSING (SCALING & PCA) ---
        input_data = np.array([[avg_temp, co2_emissions, forest_area]])
        
        # Langkah A: Standarisasi Data (Wajib)
        input_scaled = scaler.transform(input_data)
        
        # Langkah B: Ubah jadi PCA (Dari 3 kolom menjadi 2 kolom)
        input_pca = pca.transform(input_scaled)
        
        # --- 4. PREDIKSI ---
        # Langkah C: Baru masukkan ke Model (Inputnya kini sudah 2 kolom)
        cluster_id = int(model.predict(input_pca)[0])
        
        # Terjemahkan Angka ke Label pakai mapping terbaru
        status_label = CLUSTER_MAPPING.get(cluster_id, 'menengah')

        # --- 5. GENERATE INSIGHT ---
        insight = {}
        
        if status_label == 'kritis':
            insight = {
                'level': f'BAHAYA / KRITIS 🔥 (Cluster {cluster_id})',
                'emoji': '🔥',
                'css_class': 'danger',
                'status': 'kritis',
                'temp': f"{avg_temp:.2f}°C (Sangat Panas)",
                'co2': f"{co2_emissions:.2f} Tons/Capita",
                'forest': f"{forest_area:.2f}%",
                'rekomendasi': "DARURAT! Suhu terlalu tinggi & Hutan menipis. Segera lakukan reboisasi secara masif!"
            }
        elif status_label == 'menengah':
            insight = {
                'level': f'WASPADA ⚠️ (Cluster {cluster_id})',
                'emoji': '⚠️',
                'css_class': 'warning',
                'status': 'menengah',
                'temp': f"{avg_temp:.2f}°C",
                'co2': f"{co2_emissions:.2f} Tons/Capita",
                'forest': f"{forest_area:.2f}%",
                'rekomendasi': "Kondisi ambang batas. Perlu pengawasan ketat, perbanyak energi terbarukan & ruang hijau."
            }
        else: # stabil
            insight = {
                'level': f'AMAN / STABIL 🌳 (Cluster {cluster_id})',
                'emoji': '🌳',
                'css_class': 'success',
                'status': 'stabil',
                'temp': f"{avg_temp:.2f}°C (Relatif Sejuk)",
                'co2': f"{co2_emissions:.2f} Tons/Capita",
                'forest': f"{forest_area:.2f}%",
                'rekomendasi': "Lingkungan terjaga dengan baik. Pertahankan kebijakan konservasi dan keseimbangan ekosistem ini."
            }


        return render_template('form.html', result=status_label.upper(), insight=insight)


    except Exception as e:
        # Jika ada error, tampilkan di console agar mudah diperbaiki
        print(f"Error: {e}")
        return render_template('form.html', result="ERROR", insight={'level': str(e), 'emoji': '❌'})

if __name__ == '__main__':
    app.run(debug=True)