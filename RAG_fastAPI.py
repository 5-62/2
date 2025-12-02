from fastapi import FastAPI, Form
from fastapi.responses import JSONResponse, FileResponse
import faiss
import numpy as np
import pandas as pd
import time
from openai import OpenAI
from transformers import AutoTokenizer, AutoModel
import torch
import re

app = FastAPI()

# ============ 全局初始化 ============

csv_path = "XiangLiangHua_bge-small-zh-v1.5.csv"
df = pd.read_csv(csv_path)

vector_cols = [col for col in df.columns if col.startswith("vec_dim_")]
embeddings = df[vector_cols].to_numpy().astype("float32")

# 假设你已经用 IVF_Flat 类型构建了索引文件 bge_vectors.index
index = faiss.read_index("bge_vectors.index")

client = OpenAI(api_key="sk-c01c7ae6770b41de9bfe12fa5dace471", base_url="https://api.deepseek.com")

embed_tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-zh-v1.5")
embed_model = AutoModel.from_pretrained("BAAI/bge-small-zh-v1.5").eval()

if torch.cuda.is_available():
    embed_model = embed_model.to("cuda").half()  # FP16半精度加速

chat_history = []

# ============ 工具函数 ============
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text_no_num = re.sub(r"_\d+", "", text)
    text_no_space = text_no_num.replace(" ", "")
    return text_no_space

def embed_text_batch(texts: list, batch_size=8) -> np.ndarray:
    embed_model.eval()
    all_vecs = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        inputs = embed_tokenizer(batch_texts, return_tensors="pt", padding=True,
                                 truncation=True, max_length=256)
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.no_grad():
            outputs = embed_model(**inputs)
            last_hidden_state = outputs.last_hidden_state
            attention_mask = inputs['attention_mask'].unsqueeze(-1)
            masked_hidden = last_hidden_state * attention_mask
            summed = masked_hidden.sum(dim=1)
            counts = attention_mask.sum(dim=1).clamp(min=1e-9)
            mean_pooled = summed / counts
            all_vecs.append(mean_pooled.cpu().float().numpy())
    return np.vstack(all_vecs).astype("float32")

def deepseek_generate(messages: list, max_tokens: int = 512, temperature: float = 0.7) -> str:
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=False
    )
    return response.choices[0].message.content

def get_page_num(original_id):
    try:
        id_value = int(original_id)
    except Exception:
        id_value = 0
    page_num = ((id_value - 1) // 10) + 1
    return id_value, page_num

def build_prompts(question, context):
    return [
        {"role": "system", "content": "你是一个有连续记忆的知识问答助手，根据上下文和检索到的知识进行回答。"},
        {"role": "system", "content": f"以下是与用户问题最相关的内容，请结合这些内容和常识进行准确回答：\n{context}"},
        *chat_history
    ]

# ============ 路由 ============

@app.get("/")
def read_index():
    return FileResponse("index.html")

@app.post("/ask")
async def ask(question: str = Form(...)):
    t1 = time.time()

    q_vec = embed_text_batch([question], batch_size=1)

    D, I = index.search(q_vec, 3)  # top3

    similar_questions = []
    page_nums_set = set()

    for idx, score in zip(I[0], D[0]):
        row = df.iloc[idx]
        id_value, page_num = get_page_num(row["原始ID"])
        page_nums_set.add(page_num)

        clean_question = clean_text(row["问题文本"])
        clean_answer = clean_text(row["回答文本"])

        similar_questions.append({
            "id": id_value,
            "question": clean_question,
            "answer": clean_answer,
            "similarity": float(score),
        })

    page_nums_list = sorted(page_nums_set)
    page_str = ",".join(str(p) for p in page_nums_list)

    base_url = "https://zhaoshengcx.nefu.edu.cn/f/qa/question/list"

    for item in similar_questions:
        item["url"] = base_url

    context = "\n".join(f"Q: {item['question']}\nA: {item['answer']}" for item in similar_questions)

    chat_history.append({"role": "user", "content": question})

    messages = build_prompts(question, context)
    answer = deepseek_generate(messages, max_tokens=512, temperature=0.7)

    clean_answer_text = clean_text(answer)
    clean_answer_text = re.sub(r"[*#]", "", clean_answer_text)  # 删除所有 * 和 #

    answer_with_source = f"{clean_answer_text}\n\n（回答的信息来自：{base_url}）"
    chat_history.append({"role": "assistant", "content": answer_with_source})

    t2 = time.time()

    return JSONResponse({
        "question": question,
        "answer": answer_with_source,
        "time": round(t2 - t1, 3),
        "sources": similar_questions,
        "url": base_url,
        "pages": page_str,
        "history": chat_history[-10:]
    })


@app.get("/topk_accuracy")
def topk_accuracy(k: int = 3):
    if k > 5 or k < 1:
        return {"error": "k 必须在1到5之间"}

    scores_list = []
    for scores_str in df['top5_similar_scores']:
        try:
            scores = list(map(float, scores_str.split(',')))
            scores_list.append(np.mean(scores[:k]))
        except Exception:
            continue

    avg_topk_score = float(np.mean(scores_list)) if scores_list else 0.0

    return {"topk": k, "average_topk_similarity": avg_topk_score}