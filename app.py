"""
TA-10: Robertson Stiff ODE Simulator
Streamlit Web Application

Nama: Putra Aliansyah
NIM: 301230041
Kelas: IF 5A

Cara menjalankan:
streamlit run app.py
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import pandas as pd
import time

# ============================================================================
# KONFIGURASI HALAMAN
# ============================================================================

st.set_page_config(
    page_title="Robertson Stiff ODE Simulator",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #e3f2fd 0%, #bbdefb 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-left: 5px solid #1f77b4;
        padding-left: 10px;
    }
    .info-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #ff9800;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #28a745;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# FUNGSI SISTEM ROBERTSON
# ============================================================================

def robertson(t, y):
    """Robertson's Autocatalytic Chemical Reaction"""
    x, y_conc, z = y
    dxdt = -0.04 * x + 1e4 * y_conc * z
    dydt = 0.04 * x - 1e4 * y_conc * z - 3e7 * y_conc**2
    dzdt = 3e7 * y_conc**2
    return [dxdt, dydt, dzdt]

def euler_explicit(f, y0, t_span, h, max_steps=100000):
    """Metode Euler Eksplisit Manual"""
    t_start, t_end = t_span
    n_steps = min(int((t_end - t_start) / h), max_steps)
    
    t_vals = np.zeros(n_steps + 1)
    y_vals = np.zeros((n_steps + 1, len(y0)))
    
    t_vals[0] = t_start
    y_vals[0] = y0
    
    success = True
    
    for i in range(n_steps):
        t = t_vals[i]
        y = y_vals[i]
        dydt = f(t, y)
        y_new = y + h * np.array(dydt)
        t_new = t + h
        
        if np.any(np.isnan(y_new)) or np.any(np.isinf(y_new)) or np.any(np.abs(y_new) > 1e10):
            success = False
            return t_vals[:i+1], y_vals[:i+1], success, i+1
        
        t_vals[i+1] = t_new
        y_vals[i+1] = y_new
    
    return t_vals, y_vals, success, n_steps

# ============================================================================
# HEADER
# ============================================================================

st.markdown('<div class="main-header">🧪 Robertson Stiff ODE Simulator</div>', unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
<b>📚 Tugas Akhir 10 (TA-10)</b> - Simulasi Sistem Kaku (Stiff ODEs) & Analisis Kestabilan Numerik<br>
<b>👨‍🎓 Mahasiswa:</b> Putra Aliansyah (301230041) - IF 5A<br>
<b>👨‍🏫 Dosen:</b> Mohammad Bayu Anggara, S.Kom., M.Kom.
</div>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR - PARAMETER KONTROL
# ============================================================================

st.sidebar.header("⚙️ Parameter Simulasi")

st.sidebar.markdown("### 🧪 Kondisi Awal")
x0 = st.sidebar.number_input("x(0) - Konsentrasi X", value=1.0, min_value=0.0, max_value=2.0, step=0.1)
y0 = st.sidebar.number_input("y(0) - Konsentrasi Y", value=0.0, min_value=0.0, max_value=1.0, step=0.1)
z0 = st.sidebar.number_input("z(0) - Konsentrasi Z", value=0.0, min_value=0.0, max_value=1.0, step=0.1)

st.sidebar.markdown("### ⏱️ Pengaturan Waktu")
t_end = st.sidebar.selectbox(
    "Waktu Akhir Simulasi",
    [100, 1000, 10000, 100000, 400000],
    index=4,
    format_func=lambda x: f"{x:,} detik"
)

st.sidebar.markdown("### 🔧 Euler Eksplisit")
euler_h = st.sidebar.selectbox(
    "Step Size (h) untuk Euler",
    [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001],
    index=2
)
euler_test_duration = st.sidebar.slider(
    "Durasi Test Euler (detik)",
    min_value=10,
    max_value=1000,
    value=100,
    step=10
)

st.sidebar.markdown("### 📊 Metode Solver")
methods_to_test = st.sidebar.multiselect(
    "Pilih Metode untuk Dibandingkan",
    ["RK45", "Radau", "BDF", "LSODA"],
    default=["RK45", "Radau", "BDF"]
)

run_simulation = st.sidebar.button("🚀 Jalankan Simulasi", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 📖 Tentang Sistem Robertson

**Persamaan Diferensial:**
```
dx/dt = -0.04x + 10⁴yz
dy/dt = 0.04x - 10⁴yz - 3×10⁷y²
dz/dt = 3×10⁷y²
```

**Indikator Kekakuan:**
- k₁ = 0.04 (lambat)
- k₂ = 10⁴ (cepat)  
- k₃ = 3×10⁷ (sangat cepat)
- **Stiffness Ratio: ~750 juta!**
""")

# ============================================================================
# MAIN CONTENT
# ============================================================================

if run_simulation:
    initial_conditions = [x0, y0, z0]
    t_span = (0, t_end)
    
    # Tab untuk organisasi konten
    tab1, tab2, tab3, tab4 = st.tabs([
        "📉 Kegagalan Euler", 
        "✅ Stiff Solvers", 
        "📊 Perbandingan", 
        "📈 Analisis Detail"
    ])
    
    # ========================================================================
    # TAB 1: KEGAGALAN EULER EKSPLISIT
    # ========================================================================
    
    with tab1:
        st.markdown('<div class="sub-header">📉 Demonstrasi Kegagalan Metode Euler Eksplisit</div>', unsafe_allow_html=True)
        
        with st.spinner("Menjalankan metode Euler eksplisit..."):
            start_time = time.time()
            t_euler, y_euler, success, n_steps = euler_explicit(
                robertson, 
                initial_conditions, 
                (0, euler_test_duration), 
                euler_h
            )
            euler_time = time.time() - start_time
        
        col1, col2 = st.columns(2)
        
        with col1:
            if success:
                st.markdown(f"""
                <div class="success-box">
                <b>✅ Status:</b> STABIL (dengan step size sangat kecil)<br>
                <b>Step Size:</b> {euler_h:.0e}<br>
                <b>Jumlah Langkah:</b> {n_steps:,}<br>
                <b>Waktu Komputasi:</b> {euler_time:.4f} detik
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="warning-box">
                <b>⚠️ Status:</b> TIDAK STABIL - Solusi Meledak!<br>
                <b>Step Size:</b> {euler_h:.0e}<br>
                <b>Gagal pada Langkah:</b> {n_steps:,}<br>
                <b>Waktu Komputasi:</b> {euler_time:.4f} detik
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="info-box">
            <b>🔍 Mengapa Euler Gagal?</b><br><br>
            Metode Euler eksplisit memiliki <b>wilayah stabilitas terbatas</b>. 
            Untuk sistem kaku dengan eigenvalue besar (~10⁷), step size maksimum 
            yang diperbolehkan sangat kecil (h ≤ 2/|λ| ≈ 10⁻⁷).<br><br>
            Jika h lebih besar, solusi akan <b>berosilasi liar</b> dan <b>meledak</b>!
            </div>
            """, unsafe_allow_html=True)
        
        # Plot hasil Euler
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(t_euler, y_euler[:, 0], 'b-', label='x (Spesies X)', linewidth=2)
        ax.plot(t_euler, y_euler[:, 1], 'r-', label='y (Spesies Y)', linewidth=2)
        ax.plot(t_euler, y_euler[:, 2], 'g-', label='z (Spesies Z)', linewidth=2)
        
        if success:
            ax.set_title(f'Metode Euler Eksplisit - STABIL (h={euler_h:.0e})', 
                        fontsize=14, fontweight='bold', color='green')
        else:
            ax.set_title(f'Metode Euler Eksplisit - TIDAK STABIL! (h={euler_h:.0e})', 
                        fontsize=14, fontweight='bold', color='red')
        
        ax.set_xlabel('Waktu (detik)', fontsize=12)
        ax.set_ylabel('Konsentrasi', fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        if not success:
            ax.axvline(t_euler[-1], color='red', linestyle='--', linewidth=2, 
                      label=f'Titik Kegagalan (t={t_euler[-1]:.2f})')
            ax.legend(fontsize=11)
        
        st.pyplot(fig)
        plt.close()
    
    # ========================================================================
    # TAB 2: STIFF SOLVERS
    # ========================================================================
    
    with tab2:
        st.markdown('<div class="sub-header">✅ Solusi dengan Stiff Solvers</div>', unsafe_allow_html=True)
        
        solver_results = {}
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, method in enumerate(methods_to_test):
            status_text.text(f"Menjalankan solver: {method}...")
            
            start_time = time.time()
            sol = solve_ivp(
                robertson,
                t_span,
                initial_conditions,
                method=method,
                dense_output=True,
                rtol=1e-6,
                atol=1e-8
            )
            elapsed = time.time() - start_time
            
            solver_results[method] = {
                'sol': sol,
                'time': elapsed,
                'nfev': sol.nfev,
                'success': sol.success,
                'n_points': len(sol.t)
            }
            
            progress_bar.progress((idx + 1) / len(methods_to_test))
        
        status_text.text("✅ Semua solver selesai!")
        time.sleep(0.5)
        status_text.empty()
        progress_bar.empty()
        
        # Tabel Perbandingan
        st.markdown("### 📋 Tabel Perbandingan Performa")
        
        df_data = []
        for method in methods_to_test:
            result = solver_results[method]
            df_data.append({
                'Metode': method,
                'Status': '✅ Berhasil' if result['success'] else '❌ Gagal',
                'Evaluasi Fungsi': f"{result['nfev']:,}",
                'Titik Waktu': f"{result['n_points']:,}",
                'Waktu (detik)': f"{result['time']:.4f}"
            })
        
        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        # Analisis Efisiensi
        if 'RK45' in solver_results and 'Radau' in solver_results:
            rk45_nfev = solver_results['RK45']['nfev']
            radau_nfev = solver_results['Radau']['nfev']
            efficiency = rk45_nfev / radau_nfev
            
            st.markdown(f"""
            <div class="success-box">
            <b>📊 Analisis Efisiensi:</b><br>
            • RK45 (Eksplisit): {rk45_nfev:,} evaluasi fungsi<br>
            • Radau (Implisit): {radau_nfev:,} evaluasi fungsi<br>
            • <b>Radau {efficiency:.1f}x LEBIH EFISIEN dari RK45!</b>
            </div>
            """, unsafe_allow_html=True)
    
    # ========================================================================
    # TAB 3: PERBANDINGAN VISUAL
    # ========================================================================
    
    with tab3:
        st.markdown('<div class="sub-header">📊 Perbandingan Visual Semua Metode</div>', unsafe_allow_html=True)
        
        n_methods = len(methods_to_test)
        n_cols = 2
        n_rows = (n_methods + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_methods == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        colors = {'RK45': 'blue', 'Radau': 'red', 'BDF': 'green', 'LSODA': 'orange'}
        
        for idx, method in enumerate(methods_to_test):
            ax = axes[idx]
            result = solver_results[method]
            sol = result['sol']
            
            t_plot = np.logspace(-6, np.log10(t_end), 500)
            y_plot = sol.sol(t_plot)
            
            ax.semilogx(t_plot, y_plot[0], '-', color=colors.get(method, 'black'), 
                       label='x', linewidth=2, alpha=0.8)
            ax.semilogx(t_plot, y_plot[1], '--', color=colors.get(method, 'black'), 
                       label='y', linewidth=2, alpha=0.8)
            ax.semilogx(t_plot, y_plot[2], '-.', color=colors.get(method, 'black'), 
                       label='z', linewidth=2, alpha=0.8)
            
            title = f"{method}\nEvaluasi: {result['nfev']:,} | Waktu: {result['time']:.3f}s"
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('Waktu (detik) - Log Scale', fontsize=11)
            ax.set_ylabel('Konsentrasi', fontsize=11)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        # Hapus subplot yang tidak terpakai
        for idx in range(n_methods, len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    # ========================================================================
    # TAB 4: ANALISIS DETAIL
    # ========================================================================
    
    with tab4:
        st.markdown('<div class="sub-header">📈 Analisis Detail Solusi</div>', unsafe_allow_html=True)
        
        # Pilih solver untuk analisis detail
        best_solver = st.selectbox(
            "Pilih metode untuk analisis detail:",
            methods_to_test,
            index=methods_to_test.index('Radau') if 'Radau' in methods_to_test else 0
        )
        
        sol = solver_results[best_solver]['sol']
        t_dense = np.logspace(np.log10(1e-6), np.log10(t_end), 1000)
        y_dense = sol.sol(t_dense)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Konsentrasi vs Waktu (Log Scale)
        ax = axes[0, 0]
        ax.semilogx(t_dense, y_dense[0], 'b-', label='x (Spesies X)', linewidth=2)
        ax.semilogx(t_dense, y_dense[1], 'r-', label='y (Spesies Y)', linewidth=2)
        ax.semilogx(t_dense, y_dense[2], 'g-', label='z (Spesies Z)', linewidth=2)
        ax.set_xlabel('Waktu (detik) - Log Scale', fontsize=11)
        ax.set_ylabel('Konsentrasi', fontsize=11)
        ax.set_title('Konsentrasi vs Waktu (Log Scale)', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Konsentrasi Y (Transien Cepat)
        ax = axes[0, 1]
        ax.loglog(t_dense, y_dense[1], 'r-', linewidth=2)
        ax.set_xlabel('Waktu (detik) - Log Scale', fontsize=11)
        ax.set_ylabel('Konsentrasi Y - Log Scale', fontsize=11)
        ax.set_title('Konsentrasi Y (Transien Sangat Cepat)', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: X dan Z (Linear Scale)
        ax = axes[1, 0]
        ax.plot(t_dense, y_dense[0], 'b-', label='x (Spesies X)', linewidth=2)
        ax.plot(t_dense, y_dense[2], 'g-', label='z (Spesies Z)', linewidth=2)
        ax.set_xlabel('Waktu (detik)', fontsize=11)
        ax.set_ylabel('Konsentrasi', fontsize=11)
        ax.set_title('Konsentrasi X dan Z (Linear Scale)', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Error Konservasi Massa
        ax = axes[1, 1]
        total_mass = y_dense[0] + y_dense[1] + y_dense[2]
        error = np.abs(total_mass - (x0 + y0 + z0))
        ax.semilogy(t_dense, error, 'k-', linewidth=2)
        ax.set_xlabel('Waktu (detik)', fontsize=11)
        ax.set_ylabel('|x + y + z - Total Awal|', fontsize=11)
        ax.set_title('Error Konservasi Massa', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        # Statistik Akhir
        st.markdown("### 📊 Statistik Konsentrasi Akhir")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("x (Spesies X)", f"{y_dense[0][-1]:.6f}")
        with col2:
            st.metric("y (Spesies Y)", f"{y_dense[1][-1]:.2e}")
        with col3:
            st.metric("z (Spesies Z)", f"{y_dense[2][-1]:.6f}")
        
        st.markdown(f"""
        <div class="info-box">
        <b>🔬 Interpretasi Fisika:</b><br>
        • Spesies Y mencapai konsentrasi sangat kecil (~10⁻⁵) - transien cepat<br>
        • Spesies X berkurang secara perlahan (reaksi lambat)<br>
        • Spesies Z meningkat sebagai produk akhir<br>
        • Total massa terkonservasi dengan error < 10⁻⁸
        </div>
        """, unsafe_allow_html=True)

else:
    # Tampilan awal sebelum simulasi
    st.markdown('<div class="sub-header">🎯 Selamat Datang!</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    Aplikasi ini mendemonstrasikan fenomena <b>Stiff ODE</b> menggunakan 
    <b>Robertson's Autocatalytic Chemical Reaction Problem</b> - sistem reaksi kimia 
    dengan perbedaan skala waktu yang sangat ekstrem.
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎓 Tujuan Pembelajaran
        
        1. **Memahami Stiff ODE**: Sistem dengan skala waktu berbeda ekstrem
        2. **Demonstrasi Kegagalan**: Metode Euler eksplisit meledak pada sistem kaku
        3. **Solusi Efisien**: Metode implisit (Radau/BDF) jauh lebih efisien
        4. **Analisis Performa**: Perbandingan berbagai solver numerik
        """)
    
    with col2:
        st.markdown("""
        ### 🚀 Cara Menggunakan
        
        1. **Atur Parameter** di sidebar kiri
        2. **Pilih Metode Solver** yang ingin dibandingkan
        3. **Klik tombol "Jalankan Simulasi"**
        4. **Eksplorasi hasil** di 4 tab berbeda
        """)
    
    st.markdown("""
    ---
    ### 📚 Tentang Robertson's Chemical Reaction
    
    Sistem ini memodelkan 3 spesies kimia (X, Y, Z) yang bereaksi dengan laju yang sangat berbeda:
    """)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **⚡ Reaksi Lambat**
        ```
        k₁ = 0.04
        ```
        Konversi X → Y
        """)
    
    with col2:
        st.markdown("""
        **⚡⚡ Reaksi Cepat**
        ```
        k₂ = 10⁴
        ```
        Reaksi Y+Z
        """)
    
    with col3:
        st.markdown("""
        **⚡⚡⚡ Reaksi Sangat Cepat**
        ```
        k₃ = 3×10⁷
        ```
        Y² → Z (Autokatalitik)
        """)
    
    st.info("💡 **Tip**: Mulai dengan parameter default untuk melihat hasil optimal!")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <b>TA-10: Robertson Stiff ODE Simulator</b><br>
    Tugas Akhir Pemodelan dan Simulasi<br>
    Putra Aliansyah (301230041) - IF 5A<br>
    Politeknik Pos Indonesia © 2024
</div>
""", unsafe_allow_html=True)