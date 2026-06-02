import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os

# Set page configuration with a premium medical theme and layout
st.set_page_config(
    page_title="DBD Care - Predictor Durasi Rawat Inap Pasien",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Visual Aesthetics (Colors: Teal, Mint, Slate, and Dark Gray)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    /* Overall Font Family */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Main Background & Title Styling */
    .main {
        background-color: #f7f9fa;
    }
    
    /* Header Card Styling */
    .header-container {
        background: linear-gradient(135deg, #0f4c5c 0%, #156275 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px rgba(15, 76, 92, 0.15);
    }
    
    .header-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .header-subtitle {
        font-size: 1.1rem;
        font-weight: 300;
        opacity: 0.9;
        margin-top: 0.5rem;
    }
    
    /* Card Styles */
    .medical-card {
        background-color: white;
        padding: 1.8rem;
        border-radius: 16px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.03);
        border: 1px solid #eef2f3;
        margin-bottom: 1.5rem;
    }
    
    .card-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #0f4c5c;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Result Box Styling */
    .result-box-singkat {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border-left: 8px solid #28a745;
        color: #155724;
        padding: 1.5rem;
        border-radius: 12px;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(40, 167, 69, 0.1);
    }
    
    .result-box-lama {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border-left: 8px solid #dc3545;
        color: #721c24;
        padding: 1.5rem;
        border-radius: 12px;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(220, 53, 69, 0.1);
    }
    
    /* Metric Item Styling */
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #0f4c5c;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Styled Progress Bar Container */
    .custom-progress-container {
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Cache model loading for instant predictions
@st.cache_resource
def load_model():
    model_path = os.path.join("model", "model_ensemble_dbd.pkl")
    if not os.path.exists(model_path):
        st.error(f"File model tidak ditemukan di: {model_path}")
        return None
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None

# Load the model
model = load_model()

# Sidebar - Brand & App Information
with st.sidebar:
    st.markdown("""
        <div style='text-align: center; margin-bottom: 1.5rem;'>
            <h1 style='color: #0f4c5c; font-size: 1.8rem; font-weight: 800; margin-bottom: 0;'>🏥 DBD Care</h1>
            <p style='color: #6c757d; font-size: 0.9rem;'>Decision Support System Hospitalization</p>
        </div>
        <hr style='margin-top: 0; margin-bottom: 1.5rem; border-color: #eef2f3;'>
    """, unsafe_allow_html=True)
    
    st.markdown("### Tentang Aplikasi")
    st.info(
        "Aplikasi ini memprediksi **Durasi Rawat Inap (Length of Stay - LOS)** "
        "pasien Demam Berdarah Dengue (DBD) berdasarkan indikator laboratorium "
        "dan klinis saat pasien pertama kali masuk rumah sakit."
    )
    
    st.markdown("### Metodologi Model")
    st.success(
        "**Ensemble Voting Classifier (Soft Voting)**\n\n"
        "Menggabungkan 4 algoritma klasifikasi:\n"
        "- Logistic Regression (LR)\n"
        "- K-Nearest Neighbor (KNN)\n"
        "- Support Vector Machine (SVM)\n"
        "- Artificial Neural Network (ANN)\n\n"
        "Dengan penanganan kelas tidak seimbang menggunakan **SMOTE** dan normalisasi fitur menggunakan **RobustScaler**."
    )
    
    st.markdown(
        "<div style='font-size: 0.8rem; color: #adb5bd; text-align: center; margin-top: 3rem;'>"
        "Kecerdasan Bisnis A - Kelompok 4<br>© 2026"
        "</div>",
        unsafe_allow_html=True
    )

# Main Page Header
st.markdown("""
    <div class="header-container">
        <h1 class="header-title">Predictor Durasi Rawat Inap Pasien DBD</h1>
        <p class="header-subtitle">Input rekam medis klinis & laboratorium untuk memprediksi durasi penanganan rawat inap pasien di Rumah Sakit</p>
    </div>
""", unsafe_allow_html=True)

if model is None:
    st.stop()

# Tabs for Navigation
tab_prediksi, tab_analisis, tab_tentang = st.tabs([
    "🎯 Prediksi Durasi Rawat Inap", 
    "📈 Analisis Parameter Medis", 
    "📁 Tentang Model & Data"
])

with tab_prediksi:
    # Form layout with Columns
    col_input, col_result = st.columns([3, 2], gap="large")
    
    with col_input:
        st.markdown("""
            <div class="medical-card">
                <div class="card-title">📝 Formulir Masukan Rekam Medis</div>
            </div>
        """, unsafe_allow_html=True)
        
        # We group inputs into logical subsections: Demografi and Laboratorium
        st.subheader("1. Demografi & Gejala Klinis")
        col_dem1, col_dem2 = st.columns(2)
        
        with col_dem1:
            gender_label = st.radio(
                "Jenis Kelamin",
                options=["Laki-laki", "Perempuan"],
                help="Jenis kelamin pasien untuk analisis faktor biologis."
            )
            # Map Laki-laki -> 0, Perempuan -> 1
            gender_val = 0 if gender_label == "Laki-laki" else 1
            
        with col_dem2:
            fever_label = st.selectbox(
                "Jenis Diagnosa Demam",
                options=[
                    "Demam Berdarah Dengue (DBD)",
                    "Demam Dengue (DD)",
                    "Dengue Shock Syndrome (DSS)"
                ],
                help="Klasifikasi diagnosis klinis demam."
            )
            # Map DBD -> 0, DD -> 1, DSS -> 2
            fever_map = {
                "Demam Berdarah Dengue (DBD)": 0,
                "Demam Dengue (DD)": 1,
                "Dengue Shock Syndrome (DSS)": 2
            }
            fever_val = fever_map[fever_label]
            
        umur_val = st.slider(
            "Umur (Tahun)",
            min_value=0,
            max_value=100,
            value=14,
            step=1,
            help="Usia pasien dalam tahun."
        )
        
        st.markdown("<hr style='border-color: #eef2f3;'>", unsafe_allow_html=True)
        st.subheader("2. Hasil Pemeriksaan Laboratorium")
        
        col_lab1, col_lab2, col_lab3 = st.columns(3)
        
        with col_lab1:
            hb_val = st.number_input(
                "Hemoglobin (g/dL)",
                min_value=3.0,
                max_value=25.0,
                value=13.7,
                step=0.1,
                format="%.1f",
                help="Normal: Laki-laki (13.8 - 17.2 g/dL), Perempuan (12.1 - 15.1 g/dL)."
            )
            
        with col_lab2:
            hct_val = st.number_input(
                "Hematokrit / HCT (%)",
                min_value=10.0,
                max_value=80.0,
                value=39.8,
                step=0.1,
                format="%.1f",
                help="Kadar sel darah merah dalam darah. Normal: Laki-laki (40.7 - 50.3%), Perempuan (36.1 - 44.3%)."
            )
            
        with col_lab3:
            trombosit_val = st.number_input(
                "Trombosit (/mcL)",
                min_value=1000,
                max_value=800000,
                value=88000,
                step=1000,
                format="%d",
                help="Jumlah keping darah. Normal: 150.000 - 450.000 /mcL. DBD ditandai dengan trombositopenia (<150.000)."
            )
            
        predict_btn = st.button(
            "🔮 Hitung Prediksi Durasi Rawat Inap",
            type="primary",
            use_container_width=True
        )

    with col_result:
        st.markdown("""
            <div class="medical-card">
                <div class="card-title">📊 Hasil Prediksi Durasi Rawat Inap</div>
            </div>
        """, unsafe_allow_html=True)
        
        # Prepare input data matching exactly the model's feature names to avoid warnings
        input_df = pd.DataFrame([{
            'jenis_kelamin': gender_val,
            'umur': float(umur_val),
            'jenis_demam': fever_val,
            'hemoglobin': float(hb_val),
            'hct': float(hct_val),
            'trombosit': float(trombosit_val)
        }])
        
        # Compute prediction
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        
        prob_singkat = probabilities[0]
        prob_lama = probabilities[1]
        
        # Custom result boxes depending on class
        if prediction == 0:
            st.markdown(f"""
                <div class="result-box-singkat">
                    <h3 style="margin:0 0 0.5rem 0; color: #155724;">🛏️ Rawat Singkat (≤ 5 Hari)</h3>
                    <p style="margin:0; font-size: 0.95rem; font-weight: 400; line-height: 1.4;">
                        Berdasarkan indikator medis pasien, model memprediksi pasien memiliki kemungkinan besar untuk dirawat selama <b>1 - 5 hari</b>. 
                        Kondisi klinis ini umumnya aman dan berisiko rendah mengalami komplikasi parah.
                    </p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="result-box-lama">
                    <h3 style="margin:0 0 0.5rem 0; color: #721c24;">🚨 Rawat Lama (> 5 Hari)</h3>
                    <p style="margin:0; font-size: 0.95rem; font-weight: 400; line-height: 1.4;">
                        Berdasarkan indikator medis pasien, model memprediksi pasien memerlukan observasi klinis intensif selama <b>lebih dari 5 hari</b>. 
                        Hal ini menandakan adanya potensi fase kritis yang memerlukan pengawasan ketat terhadap hemodinamika darah.
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Render clean cards for probability values
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown(f"""
                <div style="background-color: white; border: 1px solid #eef2f3; padding: 1rem; border-radius: 12px; text-align: center;">
                    <span class="metric-label">Probabilitas Rawat Singkat</span>
                    <div class="metric-value" style="color: #28a745;">{prob_singkat*100:.2f}%</div>
                </div>
            """, unsafe_allow_html=True)
            
        with col_p2:
            st.markdown(f"""
                <div style="background-color: white; border: 1px solid #eef2f3; padding: 1rem; border-radius: 12px; text-align: center;">
                    <span class="metric-label">Probabilitas Rawat Lama</span>
                    <div class="metric-value" style="color: #dc3545;">{prob_lama*100:.2f}%</div>
                </div>
            """, unsafe_allow_html=True)
            
        # Graphical representation of risk
        st.markdown('<div class="custom-progress-container">', unsafe_allow_html=True)
        st.markdown(f"**Visualisasi Risiko Rawat Lama (> 5 Hari):**")
        st.progress(prob_lama)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Medical warnings & indicators
        st.markdown("### 🔍 Catatan Medis & Rekomendasi:")
        
        # Simple rule-based warnings to complement model prediction
        warnings = []
        if trombosit_val < 50000:
            warnings.append("⚠️ **Trombositopenia Berat (< 50.000 /mcL):** Risiko pendarahan spontan tinggi. Pasien wajib dipantau ketat untuk tanda-tanda efusi plasma.")
        if hct_val > 46.0 or (gender_val == 1 and hct_val > 42.0):
            warnings.append("⚠️ **Peningkatan Hematokrit:** Menunjukkan kebocoran plasma dan hemokonsentrasi cairan tubuh. Perlu terapi cairan infus yang teratur.")
        if fever_label == "Dengue Shock Syndrome (DSS)":
            warnings.append("🚨 **Dengue Shock Syndrome:** Merupakan kondisi gawat darurat medis dengan hipotensi, nadi lemah, dan perfusi jaringan yang buruk.")
            
        if warnings:
            for w in warnings:
                st.write(w)
        else:
            st.write("✅ Indikator laboratorium pasien menunjukkan kestabilan awal. Tetap lakukan monitoring kadar trombosit dan hematokrit setiap 12-24 jam.")

with tab_analisis:
    st.markdown("""
        <div class="medical-card">
            <div class="card-title">📈 Standar Klinis & Analisis Parameter Medis</div>
            <p>Berikut adalah penjelasan detail mengenai parameter pemeriksaan darah yang digunakan sebagai input dalam model prediksi durasi rawat inap pasien:</p>
        </div>
    """, unsafe_allow_html=True)
    
    col_a1, col_a2 = st.columns(2)
    
    with col_a1:
        st.markdown("""
            ### 🩸 Rasio Hematokrit & Trombosit dalam DBD
            Patofisiologi utama dari Demam Berdarah Dengue (DBD) adalah **kebocoran pembuluh darah (vascular leakage)** yang menyebabkan cairan plasma darah keluar ke jaringan sekitar.
            
            Hal ini dapat dideteksi secara akurat melalui dua parameter utama:
            1. **Penurunan Trombosit (Trombositopenia):** Jumlah keping darah turun drastis di bawah nilai normal (150.000 /mcL) akibat destruksi trombosit oleh sistem imun yang terpicu virus.
            2. **Peningkatan Hematokrit (Hemokonsentrasi):** Persentase sel darah merah meningkat secara relatif karena cairan plasma bocor keluar dari pembuluh darah. Kenaikan hematokrit $\ge 20\%$ dianggap sebagai tanda klinis penting kebocoran plasma.
            
            Model ensemble kami memanfaatkan korelasi non-linear dari rasio parameter-parameter ini untuk memetakan tingkat keparahan penyakit dan durasi pemulihan pasien.
        """, unsafe_allow_html=True)
        
    with col_a2:
        # Table of normal values
        normal_data = {
            "Parameter Darah": ["Hemoglobin (Laki-laki)", "Hemoglobin (Perempuan)", "Hematokrit (Laki-laki)", "Hematokrit (Perempuan)", "Trombosit (Keping Darah)"],
            "Rentang Normal": ["13.8 - 17.2 g/dL", "12.1 - 15.1 g/dL", "40.7 - 50.3 %", "36.1 - 44.3 %", "150.000 - 450.000 /mcL"],
            "Keterangan": ["Kadar sel darah merah pembawa oksigen", "Kadar sel darah merah pembawa oksigen", "Indikator kekentalan darah", "Indikator kekentalan darah", "Sel pembekuan darah (menurun drastis pada DBD)"]
        }
        st.markdown("### 📋 Rentang Referensi Laboratorium:")
        st.table(pd.DataFrame(normal_data))

with tab_tentang:
    st.markdown("""
        <div class="medical-card">
            <div class="card-title">📂 Informasi Pengembangan Model & Dataset</div>
            <p>Halaman ini memuat informasi teknis mengenai pembagian data, parameter evaluasi model, dan struktur dataset yang digunakan dalam melatih model <b>Ensemble Voting</b>.</p>
        </div>
    """, unsafe_allow_html=True)
    
    col_t1, col_t2 = st.columns(2)
    
    with col_t1:
        st.markdown("""
            ### 📊 Struktur Dataset
            Dataset yang digunakan untuk melatih model ini bersumber dari rekam medis pasien DBD rumah sakit historis dengan total **845 baris data**.
            
            **Karakteristik Distribusi Target Klasifikasi:**
            - **Kelas 0 (Rawat Singkat):** 536 data pasien ($\le 5$ hari rawat inap).
            - **Kelas 1 (Rawat Lama):** 309 data pasien ($> 5$ hari rawat inap).
            
            Karena sebaran data yang tidak seimbang (imbalanced class), dilakukan teknik **SMOTE (Synthetic Minority Over-sampling Technique)** pada data training untuk menyeimbangkan sampel kelas minoritas guna menghindari bias model terhadap kelas mayoritas.
        """)
        
    with col_t2:
        st.markdown("""
            ### ⚙️ Alur Pemrosesan Data (Pipeline)
            Aplikasi mengintegrasikan objek Pipeline utuh dari library `imblearn.pipeline`. Saat input dikirimkan melalui form, data diproses melalui alur berikut:
            
            ```
            [Input Dataframe]
                   │
                   ▼
            [Step 1: RobustScaler] ─────────► (Menormalkan skala numerik terhadap median & IQR)
                   │
                   ▼
            [Step 2: SMOTE] ──────────────► (Menyeimbangkan proporsi kelas saat fitting)
                   │
                   ▼
            [Step 3: Ensemble Voting] ─────► (Soft voting probabilitas dari LR, KNN, SVM, ANN)
                   │
                   ▼
            [Prediksi Kelas & Probabilitas]
            ```
            
            *Catatan: Objek scaler di dalam pipeline dikonfigurasi dengan feature names asli, sehingga input harus dikirim dalam format DataFrame dengan kolom yang sesuai guna menghindari inkonsistensi tipe data.*
        """)
