import polars as pl
import matplotlib.pyplot as plt

# 1. Ekstraksi Data (Simulasi Polars)
csv_data = b"""date,peak_vcpu,peak_ram_gb,budget_allocated_usd
2026-04-01,76,216,2500.00
2026-04-02,76,216,2500.00
"""
df = pl.read_csv(csv_data)
target_vcpu = df['peak_vcpu'].mean()
target_ram = df['peak_ram_gb'].mean()
target_budget = df['budget_allocated_usd'].mean()

# 2. Perhitungan Gauss-Jordan (Sistem Persamaan Linier)
matrix = [
    [4.0, 4.0, 8.0, target_vcpu],
    [8.0, 16.0, 32.0, target_ram],
    [128.48, 122.64, 280.0, target_budget]
]

def gauss_jordan(mat):
    n = len(mat)
    for i in range(n):
        pivot = mat[i][i]
        for j in range(len(mat[i])):
            mat[i][j] /= pivot
        for k in range(n):
            if k != i:
                factor = mat[k][i]
                for j in range(len(mat[i])):
                    mat[k][j] -= factor * mat[i][j]
    return mat

result = gauss_jordan(matrix)
x1, x2, x3 = result[0][3], result[1][3], result[2][3]

# 3. Membuat Visualisasi Gambar yang Menarik
# Menggunakan style bawaan yang rapi
plt.style.use('ggplot')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Hasil Optimasi Alokasi Multi-Cloud (Gauss-Jordan)', fontsize=16, fontweight='bold')

# Grafik 1: Bar Chart (Jumlah Instance)
providers = ['AWS\n(c5a.xlarge)', 'GCP\n(e2-standard-4)', 'DigitalOcean\n(Std 2xl)']
instances = [x1, x2, x3]
colors = ['#FF9900', '#4285F4', '#0080FF'] # Warna khas tiap provider

bars = ax1.bar(providers, instances, color=colors)
ax1.set_title('Alokasi Jumlah Server', fontsize=14)
ax1.set_ylabel('Jumlah Instance (Hampiran)')

# Menambahkan label angka di atas batang
for bar in bars:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + 0.1, f'{yval:.2f}', ha='center', va='bottom', fontweight='bold')

# Grafik 2: Donut Chart (Distribusi Budget)
budget_aws = 128.48 * x1
budget_gcp = 122.64 * x2
budget_do = 280.0 * x3
budgets = [budget_aws, budget_gcp, budget_do]

# Membuat bentuk Donut (Pie chart dengan lubang di tengah)
wedges, texts, autotexts = ax2.pie(budgets, labels=providers, autopct='%1.1f%%', colors=colors, startangle=90, pctdistance=0.85)
for text in autotexts:
    text.set_color('white')
    text.set_fontweight('bold')

centre_circle = plt.Circle((0,0),0.70,fc='white')
fig.gca().add_artist(centre_circle)

ax2.set_title(f'Distribusi Budget\n(Total: ${target_budget:.2f})', fontsize=14)

# Menyimpan hasil sebagai gambar resolusi tinggi
plt.tight_layout()
plt.savefig('hasil_optimasi_cloud.png', dpi=300)
print("Gambar 'hasil_optimasi_cloud.png' berhasil dibuat!")