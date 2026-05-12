# 人才流失预测项目（二分类，目标值Attrition，0未离职，1离职）
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # （matplotlib 图形）
import seaborn as sns            # 基于 Matplotlib 的统计数据可视化库（seaborn 图形）
from sklearn.preprocessing import StandardScaler, OneHotEncoder      # 特征工程的标准化 和 独热编码（）
from sklearn.metrics import f1_score, roc_auc_score   #F1值、AUC面积
from sklearn.model_selection import StratifiedKFold  # 分层交叉验证：保持各折类别比例一致
from sklearn.feature_selection import RFECV          # 递归特征消除+交叉验证，自动筛选有效特征
from sklearn.linear_model import LogisticRegression  # 逻辑回归：二分类基线模型
from imblearn.over_sampling import SMOTE             # 过采样少数类，缓解类别不平衡
# from sklearn.model_selection import train_test_split               # 使用了两个CSV文件作为训练集和测试集，所以不用划分
import xgboost as xgb       # xGBoost 模型不能直接处理字符串类型的特征
import joblib   # 保存和加载模型
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 微软雅黑
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
# 压制报错（RFECV 使用了 n_jobs=-1（调用所有 CPU 核心））
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"


# 1. 数据预处理
# 1.1 数据读取（读取训练集和测试集）
df_train = pd.read_csv("../data/train.csv")
df_test2 = pd.read_csv("../data/test2.csv")
# print(df_train.info())      # 1100行31列，non-null（没有空值），int64/object
# print(df_test.info())       # 350行31列，non-null，int64/object

# pandas中计算“唯一值个数”的方法（a、b、c返回3）。
# Over18和StandardHours，结果为 1，表示该列所有值相同，可以删除
# print(df_train.nunique())

# 1.2 数据清洗
# 删除无用特征(Over18和StandardHours，还有员工编号EmployeeNumber)（31列变28列，28包含目标值列）
df_train = df_train.drop(['Over18','StandardHours','EmployeeNumber'], axis=1)
df_test2 = df_test2.drop(['Over18','StandardHours','EmployeeNumber'], axis=1)

# 1.3 去掉空值和重复值
# dropna删除空值（how="any"某行有缺失值就删除该行），drop_duplicates 删除重复值
df_train = df_train.dropna(how="any").drop_duplicates()
df_test2 = df_test2.dropna(how="any").drop_duplicates()

# 2. EDA数据分析
# 2.1 数据划分（训练集划分为特征和目标值）（特征列为Attrition）
x_train = df_train.drop('Attrition', axis=1)
y_train = df_train['Attrition']
# 2.2 数据划分（测试集划分特征和目标值）
x_test = df_test2.drop('Attrition', axis=1)
y_test = df_test2['Attrition']

# 2.3 查看目标值 离职/未离职占比
# 对目标列y 统计每个类别出现的次数（value_counts），升序排序（sort_index）
attrition_counts = y_train.value_counts().sort_index()
# print(attrition_counts)   # Attrition:(0:922    1:178)

# 2.4 绘制pie饼状图(查看目标值分布的比例) ——> 目标值 类别不平衡
plt.figure(figsize=(8, 8))              # 画布尺寸
plt.pie(
    attrition_counts.values,            # 传入数据(0:922    1:178)
    labels=['未离职(0)', '离职(1)'],      # 设置饼状图pie的两个分类名
    autopct='%1.1f%%',                  # 显示百分比，保留一位小数
    colors=sns.color_palette('pastel')  # 设置色系，sns的pastel（柔和浅色）
 )
plt.title('员工流失分布')
plt.show()

# 2.5 单个特征值的分布形态（如DistanceFromHome的密度图 ——> 图形呈偏态分布）
plt.figure(figsize=(10, 6))
sns.kdeplot(x_train['DistanceFromHome'], fill=True)   # 用训练集特征‘DistanceFromHome’，绘制密度图kdeplot，fill=True曲线下方填充颜色
plt.title('离家距离密度图')
plt.xlabel('DistanceFromHome(离家距离)')
plt.show()

# 2.6 相关性分析（相关性热力图 用于观察特征间关系（特征理解），不作为特征筛选）
# 从训练集选出数值型特征，计算特征间（皮尔逊相关系数矩阵）（+1完全正相关，-1完全负相关，0无线性相关）
numerical_cols = df_train.select_dtypes(include=['int64', 'float64']).columns
corr_matrix = df_train[numerical_cols].corr()
# 绘图（annot=True每个单元格中显示相关系数的数值，保留两位小数，coolwarm红-蓝渐变配色）
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Matrix（相关矩阵）')
plt.show()


# 3. 特征工程
# 3.1 类别编码与偏态处理
# 1) 训练阶段：学习编码器并处理偏态分布
def fit_transform_features(df):
    # 1. 独热编码OneHotEncoder将"非数值的特征（如good/bad），"拆分为"布尔值"，特征列会增加
    def encode_categorical(df):
        # 字符串或分类类型的列
        nominal_features = ['BusinessTravel', 'Department', 'EducationField', 'Gender', 'JobRole', 'MaritalStatus', 'OverTime']
        before_encode_cols = df.shape[1]     # 记录 编码前 的特征列数，用于后续打印对比。
        # 每个类别扩展为多个二进制列（参1：当测试集出现训练集中未见过的类别时，不报错，全部编码为 0。参2：返回普通的 NumPy 数组）
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        encoded = encoder.fit_transform(df[nominal_features])     # 训练集上进行训练，生成编码后的数值数组
        encoded_feature_names = encoder.get_feature_names_out(nominal_features)   # 获取编码后新特征名
        encoded_df = pd.DataFrame(                                # 编码数组转换为 DataFrame，列名为上面获取的新特征名
            encoded,
            columns=encoded_feature_names,
            index=df.index
        )
        df = df.drop(nominal_features, axis=1)      # 从原 DataFrame 中删除原始的类别列
        df = pd.concat([df, encoded_df], axis=1)    # 剩余的特征（数值类 + 已编码的）与（新的独热编码列）拼接

        after_encode_cols = df.shape[1]      # 记录 编码后 的特征列数，用于对比。
        print(f'[编码前] 特征数: {before_encode_cols}')
        print(f'[被替换的原始类别特征数] {len(nominal_features)}')
        print(f'[独热编码新生成列数] {len(encoded_feature_names)}')
        print(f'[编码后] 特征数: {after_encode_cols} (净变化: {after_encode_cols - before_encode_cols:+d})')
        print('[编码后] 前20个特征:', list(df.columns[:20]))
        return df, encoder

    def handle_skewness(df):
        # 2. 处理数值特征的偏态分布（只改变数值分布，不增加/减少特征列）
        # 筛选出数值类型的列
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        skewed_features = []                 # 空列表，记录哪些列进行了对数变换
        for col in numeric_cols:
            if abs(df[col].skew()) > 0.5:
                df[col] = np.log1p(df[col])  # 对每个数值列计算偏度skew，如果偏度的绝对值>0.5（分布不对称），则执行 log1p 变换
                skewed_features.append(col)  # 将变换后的列名记录到 空列表 中(供测试集复用时知道哪些列需要做同样的变换)

        print(f'[偏态处理后] 特征数: {df.shape[1]}（特征数量不变）')
        print(f'[偏态处理后] 做log1p的特征: {skewed_features}')
        return df, skewed_features
    # 主函数体内调用内部函数并返回
    df, encoder = encode_categorical(df)         # 先调用独热编码，得到处理后的 df 和训练好的编码器
    df, skewed_features = handle_skewness(df)    # 对数值列进行偏态处理，得到最终 df 和需要变换的特征列表
    return df, encoder, skewed_features

# 2) 推理阶段：特征处理(# 对测试集（或新数据）用训练集相同的变换规则)
def transform_features(df, encoder, skewed_features):
    # 注意：测试集不能重新fit，只能复用训练集得到的encoder
    nominal_features = ['BusinessTravel', 'Department', 'EducationField', 'Gender', 'JobRole', 'MaritalStatus', 'OverTime']
    before_encode_cols = df.shape[1]
    encoded = encoder.transform(df[nominal_features])
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(nominal_features),
        index=df.index
    )
    df = df.drop(nominal_features, axis=1)
    df = pd.concat([df, encoded_df], axis=1)
    print(f'[测试集编码前] 特征数: {before_encode_cols}')
    print(f'[测试集编码后] 特征数: {df.shape[1]} (净变化: {df.shape[1] - before_encode_cols:+d})')
    print('[测试集编码后] 前20个特征:', list(df.columns[:20]))

    for col in skewed_features:
        df[col] = np.log1p(df[col])
    print(f'[测试集偏态处理后] 特征数: {df.shape[1]}（特征数量不变）')
    return df

# 3.2 特征标准化
# 标准化：让不同量纲特征处于可比较尺度
def fit_scale_features(df):
    # 仅对数值特征做标准化，类别独热列也属于数值，可一并处理
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    print(f'[标准化后] 特征数: {df.shape[1]}（特征数量不变）')
    print('[标准化后] 前20个特征:', list(df.columns[:20]))
    return df, scaler, numeric_cols

def scale_features(df, scaler, numeric_cols):
    # 测试集使用训练集拟合好的scaler进行变换
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    print(f'[测试集标准化后] 特征数: {df.shape[1]}（特征数量不变）')
    return df

# 3.3 处理样本不平衡
# 使用SMOTE缓解类别不平衡：在少数类邻域内“插值”生成新样本
# 注意：SMOTE只在训练集上使用，测试集保持原始分布，避免数据泄漏
def handle_imbalance(x, y):
    smote = SMOTE(random_state=42)
    x_balanced, y_balanced = smote.fit_resample(x, y)
    return x_balanced, y_balanced

# 3.4 特征选择（RFECV）
def select_features_cv(x, y, step=1, cv=5):
    # Step 4. 特征选择：RFECV会删除对模型贡献较小的特征
    # 因此特征数会减少，例如从48降到38
    estimator = LogisticRegression(max_iter=1000, random_state=42)
    rfecv = RFECV(
        estimator=estimator,
        step=step,
        cv=StratifiedKFold(cv),
        scoring='accuracy',
        n_jobs=-1
    )
    x_selected = rfecv.fit_transform(x, y)
    selected_features = x.columns[rfecv.support_]
    removed_count = x.shape[1] - len(selected_features)
    print(f'[特征选择前] 特征数: {x.shape[1]}')
    print(f'[特征选择后] 特征数: {len(selected_features)}')
    print(f'[被删除特征数] {removed_count}')
    print('[特征选择后] 保留特征:', list(selected_features))
    return x_selected, selected_features, rfecv

# 3.5 统一训练/测试处理流程
# 在训练集上拟合所有预处理步骤，再用同样规则处理测试集
# 目标解释：为什么特征数会从27 -> 48 -> 38

# Step 1. 编码 + 偏态处理
x_train, encoder, skewed_features = fit_transform_features(x_train)

# 说明：27 -> 48 的核心原因是“类别特征独热编码”
# 原来7个类别字段被替换为更多0/1列，净增列数 = 新增独热列数 - 7

# Step 2. 标准化（只改数值尺度，不改特征数量）
x_train, scaler, numeric_cols = fit_scale_features(x_train)

# Step 3. 处理样本不平衡（仅改变样本数量，不改变特征列）
x_train_balanced, y_train_balanced = handle_imbalance(x_train, y_train)
print(f'[SMOTE后] 样本数: {x_train_balanced.shape[0]}, 特征数: {x_train_balanced.shape[1]}')
print('[SMOTE后] 特征列表:', list(x_train.columns))

# Step 4. 特征选择（删除贡献较小特征，因此48 -> 38）
x_train_selected, selected_features, rfecv = select_features_cv(x_train_balanced, y_train_balanced)

# 对测试集应用同样的特征处理规则
x_test = transform_features(x_test, encoder, skewed_features)
x_test = scale_features(x_test, scaler, numeric_cols)
x_test_selected = x_test[selected_features]
print('[测试集最终特征] 特征列表:', list(x_test_selected.columns))

print('训练集特征维度:', x_train_selected.shape)      # (1844, 38)
print('测试集特征维度:', x_test_selected.shape)       # (350, 38)



# 4. 模型训练与评估
# 4.1 逻辑回归（模型1）
# 逻辑回归：作为可解释性较好的基线模型
model = LogisticRegression(max_iter=100, random_state=42)
model.fit(x_train_selected, y_train_balanced)

# 预测类别与概率
y_pred = model.predict(x_test_selected.values)
y_pred_proba = model.predict_proba(x_test_selected.values)[:, 1]

# 评估：F1值 和 AUC
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f'F1: {f1:.4f}')            # F1: 0.5385
print(f'AUC: {roc_auc:.4f}')      # AUC: 0.8797


# 4.2 XGBboost模型（对比模型）
model = xgb.XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    # eval_metric='logloss'
 )

model.fit(x_train_selected, y_train_balanced)
y_pred = model.predict(x_test_selected)
y_pred_proba = model.predict_proba(x_test_selected)[:, 1]
# 评估：F1值 和 AUC
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f'F1: {f1:.4f}')            # F1: 0.5455
print(f'AUC: {roc_auc:.4f}')      # AUC: 0.8415




