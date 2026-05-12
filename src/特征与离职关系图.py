# ===================== 1. 导入依赖库 =====================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.sans-serif'] = ['SimHei']  # 微软雅黑
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# ===================== 3. 读取数据 + 基础清洗 =====================
# 读取训练集数据（仅用训练集做EDA分析）
df = pd.read_csv("../data/train.csv")

# 删除无用特征（和你原代码完全一致）
drop_cols = ['Over18', 'StandardHours', 'EmployeeNumber']
df = df.drop(drop_cols, axis=1)

# 划分目标值和特征
target = 'Attrition'
features = df.columns.drop(target)

# 分类特征 + 数值特征 划分（和你原代码一致）
cat_features = ['BusinessTravel', 'Department', 'EducationField', 'Gender',
                'JobRole', 'MaritalStatus', 'OverTime']
num_features = ['Age', 'DistanceFromHome', 'Education', 'EnvironmentSatisfaction',
                'JobInvolvement', 'JobLevel', 'JobSatisfaction', 'MonthlyIncome',
                'NumCompaniesWorked', 'PercentSalaryHike', 'PerformanceRating',
                'RelationshipSatisfaction', 'StockOptionLevel', 'TotalWorkingYears',
                'TrainingTimesLastYear', 'WorkLifeBalance', 'YearsAtCompany',
                'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager']

# ===================== 4. 核心可视化图表（特征 vs 离职率） =====================

# -------------------- 图表1：目标值分布（离职/未离职） --------------------
plt.figure(figsize=(8, 6))
counts = df[target].value_counts().sort_index()
plt.pie(counts.values, labels=['未离职(0)', '离职(1)'], autopct='%1.1f%%',
        colors=sns.color_palette('pastel'))
plt.title('员工离职分布占比', fontsize=14)
plt.show()

# -------------------- 图表2：数值特征 - 离职vs未离职 密度图（核心连续特征） --------------------
key_num_features = ['Age', 'DistanceFromHome', 'MonthlyIncome', 'TotalWorkingYears', 'YearsAtCompany']
for col in key_num_features:
    plt.figure(figsize=(10, 5))
    sns.kdeplot(data=df, x=col, hue=target, fill=True, palette={0: '#1f77b4', 1: '#ff7f0e'})
    plt.title(f'{col} 分布与员工离职关系', fontsize=14)
    plt.xlabel(col)
    plt.ylabel('密度')
    plt.legend(['未离职', '离职'])
    plt.tight_layout()
    plt.show()

# -------------------- 图表3：数值特征 - 箱线图（查看异常值+离职差异） --------------------
for col in key_num_features:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=target, y=col, data=df, palette={0: '#1f77b4', 1: '#ff7f0e'})
    plt.title(f'{col} 与员工离职关系箱线图', fontsize=14)
    plt.xlabel('离职状态(0=未离职,1=离职)')
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()

# -------------------- 图表4：分类特征 - 堆叠柱状图（离职率对比） --------------------
for col in cat_features:
    # 计算每个分类下的离职率
    cross_tab = pd.crosstab(df[col], df[target], normalize='index') * 100
    cross_tab = cross_tab.sort_values(by=1, ascending=False)  # 按离职率降序排列

    plt.figure(figsize=(12, 6))
    cross_tab.plot(kind='bar', stacked=True, color=['#1f77b4', '#ff7f0e'], ax=plt.gca())
    plt.title(f'{col} 与员工离职率关系', fontsize=14)
    plt.xlabel(col)
    plt.ylabel('占比(%)')
    plt.xticks(rotation=45, ha='right')
    plt.legend(['未离职', '离职'])
    plt.tight_layout()
    plt.show()

# -------------------- 图表5：数值特征相关性热力图 --------------------
plt.figure(figsize=(16, 14))
corr = df[num_features + [target]].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('数值特征与离职率相关性热力图', fontsize=14)
plt.tight_layout()
plt.show()

# -------------------- 图表6：Top5 影响离职的核心特征柱状图 --------------------
# 计算核心特征的平均离职率
core_features = ['OverTime', 'JobInvolvement', 'WorkLifeBalance', 'JobSatisfaction', 'StockOptionLevel']
attrition_rate = df.groupby(core_features[0])[target].mean() * 100

plt.figure(figsize=(8, 5))
attrition_rate.sort_values(ascending=False).plot(kind='bar', color='#ff7f0e')
plt.title(f'{core_features[0]} 员工离职率', fontsize=14)
plt.xlabel(core_features[0])
plt.ylabel('离职率(%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()