# 1. 数据预处理：去掉空值和重复值

import pandas as pd
# 1.数据预处理
def data_preprocess(data_path):
    df_train = pd.read_csv("../data/train.csv")

    # 去掉空值和重复值
    # dropna删除空值（how="any"某行有缺失值就删除该行）   drop_duplicates 删除重复值
    df = df_train.dropna(how="any").drop_duplicates()
    return df

if __name__ == '__main__':
    df = data_preprocess(r"../data/train.csv")





