import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.sans-serif'] = ['SimHei']  # 微软雅黑
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# ================= 读取数据 =================
df = pd.read_csv("../data/train.csv")
drop_cols = ["Over18", "StandardHours", "EmployeeNumber"]
df = df.drop(drop_cols, axis=1)

target = "Attrition"
# 分类特征
cat_cols = [
    "BusinessTravel", "Department", "EducationField", "Gender",
    "JobRole", "MaritalStatus", "OverTime"
]
# 连续/数值特征
num_cols = [
    "Age", "DistanceFromHome", "MonthlyIncome", "TotalWorkingYears",
    "YearsAtCompany", "NumCompaniesWorked", "StockOptionLevel",
    "JobInvolvement", "JobSatisfaction", "EnvironmentSatisfaction",
    "WorkLifeBalance", "Education", "JobLevel"
]

# ================= 图表1：目标值分布（分组柱状图，替代饼图） =================
plt.figure(figsize=(6,4))
sns.countplot(x=target, data=df, palette=["#1f77b4", "#ff7f0e"])
plt.title("员工离职/未离职人数分布")
plt.xlabel("0=未离职  1=离职")
plt.ylabel("人数")
plt.tight_layout()
plt.show()

# ================= 图表2：分类特征 → 离职率（点须图 / 误差棒图） =================
for col in cat_cols:
    rate = df.groupby(col)[target].mean() * 100
    err = df.groupby(col)[target].std() * 100 / (df.groupby(col).size() ** 0.5)

    plt.figure(figsize=(10,5))
    plt.errorbar(x=rate.index, y=rate.values, yerr=err.values,
                 fmt='o-', color='#ff6b6b', capsize=5, markersize=8)
    plt.xticks(rotation=45, ha='right')
    plt.title(f"{col} 与员工离职率（%）")
    plt.ylabel("离职率 %")
    plt.tight_layout()
    plt.show()

# ================= 图表3：连续特征分箱 → 离职率趋势图（核心新图） =================
def plot_bin_trend(df, col, target, bins=5):
    df_temp = df.copy()
    df_temp["bin"] = pd.qcut(df_temp[col], q=bins, duplicates="drop")
    bin_rate = df_temp.groupby("bin")[target].mean() * 100
    bin_count = df_temp.groupby("bin").size()

    fig, ax1 = plt.subplots(figsize=(12,5))
    ax1.bar(bin_rate.index.astype(str), bin_rate.values, color='#4ecdc4', alpha=0.7)
    ax1.set_ylabel("离职率 %", color='#4ecdc4')
    ax1.tick_params(axis='y', labelcolor='#4ecdc4')

    ax2 = ax1.twinx()
    ax2.plot(bin_count.index.astype(str), bin_count.values, color='#ff7f0e', marker='o', linewidth=2)
    ax2.set_ylabel("样本数量", color='#ff7f0e')
    ax2.tick_params(axis='y', labelcolor='#ff7f0e')

    plt.title(f"{col} 分箱 → 离职率趋势 + 样本量")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()

for col in ["Age", "MonthlyIncome", "DistanceFromHome", "TotalWorkingYears", "YearsAtCompany"]:
    plot_bin_trend(df, col, target, bins=5)

# ================= 图表4：小提琴图（分布对比，比箱线图更细） =================
for col in ["Age", "MonthlyIncome", "YearsAtCompany"]:
    plt.figure(figsize=(8,5))
    sns.violinplot(x=target, y=col, data=df, palette=["#1f77b4", "#ff7f0e"])
    plt.title(f"{col} 在离职/未离职群体中的分布")
    plt.xlabel("0=未离职  1=离职")
    plt.tight_layout()
    plt.show()

# ================= 图表5：分类特征分组计数图（堆积count图） =================
for col in ["OverTime", "MaritalStatus", "BusinessTravel"]:
    plt.figure(figsize=(10,5))
    sns.countplot(x=col, hue=target, data=df, palette=["#1f77b4", "#ff7f0e"])
    plt.title(f"{col} 下离职/未离职人数分布")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# ================= 图表6：特征交叉热力图（双特征 → 离职率） =================
cross_features = [
    ("OverTime", "MaritalStatus"),
    ("BusinessTravel", "Department"),
    ("JobLevel", "WorkLifeBalance")
]
for xcol, ycol in cross_features:
    pivot = df.pivot_table(values=target, index=ycol, columns=xcol, aggfunc="mean") * 100
    plt.figure(figsize=(10,6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="Reds", linewidths=0.5)
    plt.title(f"{xcol} × {ycol} 交叉离职率（%）")
    plt.tight_layout()
    plt.show()

# ================= 图表7：有序等级特征 → 离职率直线趋势图 =================
ordinal_cols = [
    "JobInvolvement", "JobSatisfaction", "EnvironmentSatisfaction",
    "WorkLifeBalance", "StockOptionLevel", "JobLevel"
]
for col in ordinal_cols:
    rate = df.groupby(col)[target].mean() * 100
    plt.figure(figsize=(8,4))
    sns.lineplot(x=rate.index, y=rate.values, marker='o', linewidth=2, color='#9b59b6')
    plt.title(f"{col} 等级与离职率趋势")
    plt.xlabel(col)
    plt.ylabel("离职率 %")
    plt.tight_layout()
    plt.show()