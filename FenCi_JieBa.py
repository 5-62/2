import pandas as pd
import jieba
from collections import Counter

# 读取原始数据
df = pd.read_csv('nefu_qa_single_run.csv', encoding='utf-8-sig')

# 初始化词频统计
word_counter = Counter()

# 第一次遍历：计算全局词频
for _, row in df.iterrows():
    if isinstance(row['问题'], str):
        words = list(jieba.cut(row['问题'], cut_all=False))
        word_counter.update(words)
    if isinstance(row['回答'], str):
        words = list(jieba.cut(row['回答'], cut_all=False))
        word_counter.update(words)

# 预处理函数：在词语后添加词频
def add_word_freq(text):
    if not isinstance(text, str):
        return ""
    words = list(jieba.cut(text, cut_all=False))
    return " ".join([f"{word}_{word_counter[word]}" for word in words])

# 生成带词频标记的数据
vector_data = []
for _, row in df.iterrows():
    vector_data.append({
        '原始ID': row['id'],
        '问题文本': add_word_freq(row['问题']),
        '回答文本': add_word_freq(row['回答']),
        '查看次数': row['查看次数'],
        '提问时间': row['提问时间']
    })

# 转换为DataFrame并保存
vector_df = pd.DataFrame(vector_data)
vector_df.to_csv('FenCi_JieBa.csv', index=False, encoding='utf-8-sig')

print("处理完成！生成文件：text_with_word_freq.csv")
print(f"总唯一词数：{len(word_counter)}")
print("示例数据：")
print(vector_df.head(3).to_string(index=False))