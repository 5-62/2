import paddle
from paddlenlp.transformers import AutoModel, AutoTokenizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import re

def clean_text(text):
    """删除_数字后缀及多余空格"""
    if not isinstance(text, str):
        return ''
    # 删除 _数字
    text = re.sub(r'_\d+', '', text)
    # 删除多余空格
    text = re.sub(r'\s+', '', text)
    return text.strip()

def load_data(file_path):
    """加载CSV数据并合并问题回答文本，并清洗"""
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
        assert '问题文本' in df.columns and '回答文本' in df.columns
        
        # 删除_数字并去除空格
        df['问题文本_clean'] = df['问题文本'].fillna('').apply(clean_text)
        df['回答文本_clean'] = df['回答文本'].fillna('').apply(clean_text)
        
        # 合并问题和回答
        texts = (df['问题文本_clean'] + " " + df['回答文本_clean']).tolist()
        if not texts:
            raise ValueError("数据为空，请检查CSV文件内容")
        return texts, df
    except Exception as e:
        print(f"加载数据失败: {e}")
        raise

def load_model():
    """加载BGE-small-zh模型和tokenizer"""
    model_name = "BAAI/bge-small-zh-v1.5"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        return model, tokenizer
    except Exception as e:
        print(f"加载模型失败: {e}")
        print("尝试安装最新版PaddleNLP...")
        os.system('python -m pip install --upgrade paddlenlp -i https://pypi.org/simple')
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            return model, tokenizer
        except Exception as e:
            print(f"仍然无法加载模型: {e}")
            raise

def get_embeddings(texts, model, tokenizer, batch_size=32):
    """批量生成文本嵌入向量"""
    model.eval()
    all_embeddings = []
    
    with paddle.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="生成嵌入向量"):
            batch_texts = texts[i:i+batch_size]
            batch_texts = [str(text) for text in batch_texts if str(text).strip()]
            
            if not batch_texts:
                continue
                
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pd",
                return_attention_mask=True
            )
            
            inputs = {k: paddle.to_tensor(v) for k, v in inputs.items()}
            
            outputs = model(**inputs)
            
            # 获取句子表示
            if hasattr(outputs, 'pooler_output'):
                embeddings = outputs.pooler_output
            else:
                last_hidden_state = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state
                embeddings = last_hidden_state[:, 0]
            
            embeddings = paddle.nn.functional.normalize(embeddings, p=2, axis=1)
            all_embeddings.append(embeddings)
    
    if not all_embeddings:
        raise ValueError("未能生成任何嵌入向量，请检查输入文本")
    
    return paddle.concat(all_embeddings, axis=0)

def compute_similarity_matrix(embeddings):
    """计算余弦相似度矩阵"""
    try:
        embeddings_np = embeddings.numpy() if isinstance(embeddings, paddle.Tensor) else embeddings
        return cosine_similarity(embeddings_np)
    except Exception as e:
        print(f"计算相似度矩阵失败: {e}")
        raise

def save_to_csv(embeddings, sim_matrix, original_df):
    """保存向量和相似度结果到CSV"""
    try:
        result_df = original_df.copy()
        
        # 添加嵌入向量
        embeddings_np = embeddings.numpy() if isinstance(embeddings, paddle.Tensor) else embeddings
        for i in range(embeddings_np.shape[1]):
            result_df[f'vec_dim_{i+1}'] = embeddings_np[:, i]
        
        # 添加相似问题信息
        n = min(sim_matrix.shape[0], len(result_df))  # 确保不越界
        top5_indices = []
        top5_scores = []
        
        for i in range(n):
            row = sim_matrix[i].copy()
            row[i] = -1  # 排除自身
            indices = np.argsort(row)[-5:][::-1]
            scores = row[indices]
            top5_indices.append(",".join(map(str, indices)))
            top5_scores.append(",".join([f"{x:.4f}" for x in scores]))
        
        result_df['top5_similar_idx'] = top5_indices
        result_df['top5_similar_scores'] = top5_scores
        
        # 添加Top1精度列（Top1相似度）
        top1_scores = [float(s.split(",")[0]) if s else 0.0 for s in top5_scores]
        result_df['Top1_Score'] = top1_scores
        
        # 保存结果
        output_file = "XiangLiangHua_bge-small-zh-v1.5_clean.csv"
        result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"结果已保存至: {output_file}")
        print(f"Top1 平均精度: {np.mean(top1_scores):.4f}")
        return output_file
    except Exception as e:
        print(f"保存结果失败: {e}")
        raise

def main():
    try:
        print("开始文本向量化处理...")
        
        # 1. 加载数据
        data_file = "FenCi_JieBa.csv"
        texts, df = load_data(data_file)
        print(f"成功加载 {len(texts)} 条文本数据")
        
        # 2. 加载模型
        model, tokenizer = load_model()
        print("模型加载成功")
        
        # 3. 生成嵌入向量
        embeddings = get_embeddings(texts, model, tokenizer)
        print(f"生成 {embeddings.shape[0]} 个嵌入向量，维度: {embeddings.shape[1]}")
        
        # 4. 计算相似度
        sim_matrix = compute_similarity_matrix(embeddings)
        print("相似度矩阵计算完成")
        
        # 5. 保存结果
        save_to_csv(embeddings, sim_matrix, df)
        print("处理完成!")
        
    except Exception as e:
        print(f"处理过程中出错: {e}")
        print("可能的原因:")
        print("1. 数据文件路径或格式不正确")
        print("2. 模型下载失败")
        print("3. 内存不足（尝试减小batch_size）")

if __name__ == "__main__":
    main()
