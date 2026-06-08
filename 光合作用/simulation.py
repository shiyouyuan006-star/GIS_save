import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# C3植物参数
Vcmax25 = 80.0 #Rubisco最大羧化速率
Jmax = 150.0 #最大电子传递速率
Gamma_star = 42.0 #CO₂补偿点
K_C3 = 400.0 #Rubisco对CO₂的米氏常数
Rd_C3 = 2.0 #暗呼吸速率

# C4植物参数
Amax25 = 60.0 #Rubisco最大羧化速率
Kc = 150.0 #PEP羧化最大速率
Rd_C4 = 1.0 #暗呼吸速率

# 光响应参数
alpha_C3 = 0.05        # C3表观量子效率
alpha_C4 = 0.04        # C4表观量子效率
theta_model = 0.7      # 非直角双曲线曲率参数

ACADEMIC_COLORS = {"c3": "#2166AC", "c4": "#B2182B"}
CO2_LEVELS = [100, 400, 1000]
TEMP_LEVELS = [10, 25, 40]
CO2_COLORS = ["#74ADD1", "#2166AC", "#67001F"]
TEMP_COLORS = ["#FDB863", "#B2182B", "#1A1A4E"]
PPFD = np.arange(0, 4000, 10)


# ====================== 光合作用模型 ======================

def c3_saturated_rate(Ci, T=25.0): #C3 25摄氏度
    Ci, T = float(Ci), float(T)
    Vcmax = Vcmax25 * np.exp(0.08 * (T - 25.0)) #Rubisco最大羧化能力
    Jmax_T = Jmax * np.exp(0.035 * (T - 25.0)) #电子传递能力温度修正
    with np.errstate(divide="ignore", invalid="ignore"):
        Ac = Vcmax * (Ci - Gamma_star) / (Ci + K_C3) #Farquhar 模型
        Aj = Jmax_T * (Ci - Gamma_star) / (4.0 * (Ci + 2.0 * Gamma_star)) #光反应供能不足导致限制
    return max(min(Ac, Aj) - Rd_C3, 0.0)


def c4_saturated_rate(Ci, T=25.0): #C4 25摄氏度
    Ci, T = float(Ci), float(T)
    Amax = Amax25 * np.exp(0.05 * (T - 25.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        A = Amax * Ci / (Ci + Kc) - Rd_C4
    return max(A, 0.0)


def light_response(ppfd, Asat, Rd, alpha): #光强，饱和光合速率
    asarray(ppfd, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sqrt_term = (alpha * I + Asat) ** 2 - 4.0 * theta_model * alpha * I * Asat
        sqrt_term = np.maximum(sqrt_term, 0.0)
        A = (alpha * I + Asat - np.sqrt(sqrt_term)) / (2.0 * theta_model) - Rd
    return np.maximum(A, 0.0)


# ====================== LCP / LSP 计算 ======================

def find_lcp_lsp(ppfd, A_curve, Asat, Rd):
    # 光补偿点：A由负转正，线性插值
    pos_idx = np.where(A_curve > 0)[0]
    lcp_val = float(ppfd[pos_idx[0]]) if len(pos_idx) > 0 else np.nan

    # 光饱和点：净光合速率首次达到90%A_sat_net时的光强
    Anet_sat = Asat - Rd
    if Anet_sat <= 0:
        return lcp_val, np.nan
    target = 0.85 * Anet_sat
    target_idx = np.where(np.maximum(A_curve, 0) >= target)[0]
    if len(target_idx) > 0:
        lsp_val = float(ppfd[target_idx[0]])
    else:
        lsp_val = np.nan
    return lcp_val, lsp_val

def mark_lcp_lsp(ax, ppfd, curve, lcp, lsp, color):
    max_plot = 2500
    if not np.isnan(lcp) and lcp > 0:
        A_at = np.interp(lcp, ppfd, curve)
        ax.plot(lcp, A_at, "o", color=color, markersize=7, zorder=6,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(f"LCP={lcp:.0f}",
                    xy=(lcp, A_at), xytext=(lcp + 60, A_at + 1.5),
                    fontsize=7.5, color=color, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.8), zorder=7)
    if not np.isnan(lsp) and lsp > 0:
        A_at = np.interp(min(lsp, max_plot), ppfd, curve)
        ax.plot(min(lsp, max_plot), A_at, "s", color=color, markersize=7, zorder=6,
                markeredgecolor="white", markeredgewidth=1.2)
        if lsp > max_plot:
            label = f"LSP>{max_plot}"
            x_pos = max_plot
        else:
            label = f"LSP={lsp:.0f}"
            x_pos = lsp
        ax.annotate(label,
                    xy=(x_pos, A_at), xytext=(x_pos - 200, A_at - 3),
                    fontsize=7.5, color=color, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.8), zorder=7)

def setup_ax(ax, title):
    ax.set_xlabel("PPFD (µmol m⁻² s⁻¹)", fontsize=13, fontweight="bold", labelpad=8)
    ax.set_ylabel("Photosynthetic Rate (µmol m⁻² s⁻¹)", fontsize=13, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.4, color="#CCCCCC")
    ax.tick_params(axis="both", labelsize=11)
    ax.set_xlim(-50, 2600)
    for s in ax.spines.values():
        s.set_color("#888888")
        s.set_linewidth(0.8)


def save_fig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  -> 已保存: {name}")
    return path

# ====================== 图1: C3 CO2限制 ======================

def plot_c3_co2():
    print("=" * 60)
    print("图1: C3植物 - CO2浓度限制下的光响应曲线")
    print("=" * 60)
    T = 25.0
    fig, ax = plt.subplots(figsize=(10, 6.5))
    setup_ax(ax, "C3 Plant Light Response under Different CO\u2082 Concentrations (25\u2103)")
    labels = []
    for i, Ci in enumerate(CO2_LEVELS):
        Asat = c3_saturated_rate(Ci, T)
        Rd = Rd_C3
        curve = light_response(PPFD, Asat, Rd, alpha_C3)
        lcp, lsp = find_lcp_lsp(PPFD, curve, Asat, Rd)
        c = CO2_COLORS[i]
        ax.plot(PPFD, curve, "-", color=c, linewidth=2.0)
        mark_lcp_lsp(ax, PPFD, curve, lcp, lsp, c)
        labels.append(f"Ci={Ci} ppm")
    ax.legend(labels, loc="lower right", fontsize=9, framealpha=0.9, facecolor="white")
    ax.set_ylim(-2, c3_saturated_rate(max(CO2_LEVELS), T) + 5)
    plt.tight_layout()
    save_fig(fig, "c3_co2_light_response.png")

# ====================== 图2: C3 温度限制 ======================

def plot_c3_temp():
    print()
    print("=" * 60)
    print("图2: C3植物 - 温度限制下的光响应曲线")
    print("=" * 60)
    Ci = 400.0
    fig, ax = plt.subplots(figsize=(10, 6.5))
    setup_ax(ax, "C3 Plant Light Response under Different Temperatures (Ci=400 ppm)")
    labels = []
    for i, T in enumerate(TEMP_LEVELS):
        Asat = c3_saturated_rate(Ci, T)
        Rd = Rd_C3
        curve = light_response(PPFD, Asat, Rd, alpha_C3)
        lcp, lsp = find_lcp_lsp(PPFD, curve, Asat, Rd)
        c = TEMP_COLORS[i]
        ax.plot(PPFD, curve, "-", color=c, linewidth=2.0)
        mark_lcp_lsp(ax, PPFD, curve, lcp, lsp, c)
        labels.append(f"T={T}\u2103")
    ax.legend(labels, loc="lower right", fontsize=9, framealpha=0.9, facecolor="white")
    ax.set_ylim(-2, c3_saturated_rate(Ci, max(TEMP_LEVELS)) + 5)
    plt.tight_layout()
    save_fig(fig, "c3_temp_light_response.png")

# ====================== 图3: C4 CO2限制 ======================

def plot_c4_co2():
    print()
    print("=" * 60)
    print("图3: C4植物 - CO2浓度限制下的光响应曲线")
    print("=" * 60)
    T = 25.0
    fig, ax = plt.subplots(figsize=(10, 6.5))
    setup_ax(ax, "C4 Plant Light Response under Different CO\u2082 Concentrations (25\u2103)")
    labels = []
    for i, Ci in enumerate(CO2_LEVELS):
        Asat = c4_saturated_rate(Ci, T)
        Rd = Rd_C4
        curve = light_response(PPFD, Asat, Rd, alpha_C4)
        lcp, lsp = find_lcp_lsp(PPFD, curve, Asat, Rd)
        c = CO2_COLORS[i]
        ax.plot(PPFD, curve, "-", color=c, linewidth=2.0)
        mark_lcp_lsp(ax, PPFD, curve, lcp, lsp, c)
        labels.append(f"Ci={Ci} ppm")
    ax.legend(labels, loc="lower right", fontsize=9, framealpha=0.9, facecolor="white")
    ax.set_ylim(-2, c4_saturated_rate(max(CO2_LEVELS), T) + 5)
    plt.tight_layout()
    save_fig(fig, "c4_co2_light_response.png")

# ====================== 图4: C4 温度限制 ======================

def plot_c4_temp():
    print()
    print("=" * 60)
    print("图4: C4植物 - 温度限制下的光响应曲线")
    print("=" * 60)
    Ci = 400.0
    fig, ax = plt.subplots(figsize=(10, 6.5))
    setup_ax(ax, "C4 Plant Light Response under Different Temperatures (Ci=400 ppm)")
    labels = []
    for i, T in enumerate(TEMP_LEVELS):
        Asat = c4_saturated_rate(Ci, T)
        Rd = Rd_C4
        curve = light_response(PPFD, Asat, Rd, alpha_C4)
        lcp, lsp = find_lcp_lsp(PPFD, curve, Asat, Rd)
        c = TEMP_COLORS[i]
        ax.plot(PPFD, curve, "-", color=c, linewidth=2.0)
        mark_lcp_lsp(ax, PPFD, curve, lcp, lsp, c)
        labels.append(f"T={T}\u2103")
    ax.legend(labels, loc="lower right", fontsize=9, framealpha=0.9, facecolor="white")
    ax.set_ylim(-2, c4_saturated_rate(Ci, max(TEMP_LEVELS)) + 5)
    plt.tight_layout()
    save_fig(fig, "c4_temp_light_response.png")

def run_simulation():
    print("#" * 60)
    print("  植物光合作用过程模拟与可视化分析")
    print("  C3 vs C4 光响应曲线比较")
    print("#" * 60)
    print()
    plot_c3_co2()
    plot_c3_temp()
    plot_c4_co2()
    plot_c4_temp()
    results = analyze_results()
    return results

if __name__ == "__main__":
    run_simulation()
