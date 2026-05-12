import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 假设 df 是已经加载并清理过的 DataFrame（已删除 Over18, StandardHours, EmployeeNumber）
df = pd.read_csv("../data/train.csv")
drop_cols = ['Over18', 'StandardHours', 'EmployeeNumber']
df = df.drop(columns=drop_cols, errors='ignore')

# 设置画图风格
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 14

# 分离目标列
target = 'Attrition'
features = [col for col in df.columns if col != target]

# 自动区分数值特征和分类特征（object/category 类型）
numeric_features = df[features].select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = df[features].select_dtypes(include=['object', 'category']).columns.tolist()

print(f"数值特征 ({len(numeric_features)}): {numeric_features}")
print(f"分类特征 ({len(categorical_features)}): {categorical_features}\n")

# ==============================
# 一、数值特征的可视化（2种方式）
# ==============================
    # 方式2：分组聚合 + 折线图（类似月份-平均负荷）
    # 将数值特征离散化为等频分箱（例如10个箱），计算每个箱内的流失率
for col in numeric_features:
    try:
        # 创建分箱列（如果唯一值较少，直接使用原值；否则分箱）
        unique_vals = df[col].nunique()
        if unique_vals > 20:
            # 等频分箱，分成10组
            df[f'{col}_bin'] = pd.qcut(df[col], q=10, duplicates='drop')
            grouped = df.groupby(f'{col}_bin', observed=False)[target].mean().reset_index()
            # 将分箱区间转换为字符串作为x轴标签
            x_labels = grouped[f'{col}_bin'].astype(str)
            x = range(len(grouped))
            plt.figure(figsize=(12, 6))
            plt.plot(x, grouped[target], marker='o', linestyle='-', linewidth=2)
            plt.xticks(x, x_labels, rotation=45, ha='right', fontsize=10)
        else:
            # 唯一值较少，按原值分组计算流失率
            grouped = df.groupby(col)[target].mean().reset_index()
            plt.figure(figsize=(12, 6))
            plt.plot(grouped[col], grouped[target], marker='o', linestyle='-', linewidth=2)
            plt.xticks(fontsize=10)
        plt.title(f'Attrition Rate vs {col} (binned)', fontsize=16)
        plt.xlabel(col, fontsize=14)
        plt.ylabel('Attrition Rate (mean of target)', fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"无法为 {col} 绘制折线图: {e}")

    # 清理临时分箱列
    if f'{col}_bin' in df.columns:
        df.drop(columns=[f'{col}_bin'], inplace=True)

# ==============================
# 二、分类特征的可视化（条形图 + 流失率）
# ==============================
for col in categorical_features:
    # 计算每个类别的流失率
    rate_df = df.groupby(col)[target].mean().sort_values(ascending=False).reset_index()
    # 同时计算每个类别的样本数（可选，用于副轴）
    count_df = df.groupby(col)[target].count().reset_index()

    fig, ax1 = plt.subplots(figsize=(12, 6))
    # 条形图：流失率
    bars = ax1.bar(range(len(rate_df)), rate_df[target], color='skyblue', alpha=0.7, label='Attrition Rate')
    ax1.set_ylabel('Attrition Rate', fontsize=14)
    ax1.set_xlabel(col, fontsize=14)
    ax1.set_xticks(range(len(rate_df)))
    ax1.set_xticklabels(rate_df[col], rotation=45, ha='right', fontsize=11)
    ax1.set_ylim(0, max(rate_df[target]) * 1.2)

    # 添加数据标签
    for i, v in enumerate(rate_df[target]):
        ax1.text(i, v + 0.01, f'{v:.2%}', ha='center', fontsize=10)

    # 次轴：样本数（折线图）- 可选，帮助理解数据量影响
    ax2 = ax1.twinx()
    ax2.plot(range(len(count_df)), count_df[target], color='red', marker='o', linestyle='--', label='Sample Count')
    ax2.set_ylabel('Number of Employees', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='red')

    # 图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    plt.title(f'Attrition Rate and Sample Size by {col}', fontsize=16)
    plt.tight_layout()
    plt.show()