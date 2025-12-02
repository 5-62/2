import numpy as np
import pandas as pd
import faiss

# 读取CSV文件
df = pd.read_csv("XiangLiangHua_bge-small-zh-v1.5.csv")

# 提取向量列（假设vec_dim_1到vec_dim_512是向量列）
vector_cols = [col for col in df.columns if col.startswith('vec_dim_')]
vectors = np.array(df[vector_cols].values, dtype="float32")

# 提取原始文本和其他元数据
metadata = df[['原始ID', '问题文本', '回答文本']]  # 选择需要保存的元数据列

# 创建FAISS索引
dimension = vectors.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(vectors)

# 保存索引和元数据
faiss.write_index(index, "bge_vectors.index")
metadata.to_pickle("metadata.pkl")  # 保存元数据以便后续查询

print(f"成功创建索引，包含 {len(vectors)} 个向量，每个向量 {dimension} 维")