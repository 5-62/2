---
license: Apache License 2.0
 
tasks:
- Large Language Models
- Text Generation
- Feature Extraction

---




---
##  bge-small-zh-v1.5 是 BAAI 开发的中文轻量嵌入模型，v1.5 版本优化相似度分布，支持 512 长度输入，384 维向量。MTEB
  基准平均得分 62.17，适用于文本检索、聚类、分类等任务，高效生成语义向量，兼顾性能与效率，适合轻量语义理解场景。
 
s
#### 使用 HuggingFace Transformers（飞桨版本）  
```python  
from paddlenlp.transformers import AutoTokenizer, AutoModel  
import paddle  
# 需要生成嵌入的句子  
sentences = ["样例数据-1", "样例数据-2"]  

# 从 HuggingFace Hub 加载模型  
tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-large-zh-v1.5')  
model = AutoModel.from_pretrained('BAAI/bge-large-zh-v1.5')  
model.eval()  

# 句子分词  
encoded_input = tokenizer(sentences, padding=True, truncation=True, return_tensors='pd')  
# 对于 s2p 检索任务，为查询添加指令（段落不添加）  
# encoded_input = tokenizer([instruction + q for q in queries], padding=True, truncation=True, return_tensors='pd')  

# 计算 token 嵌入  
with paddle.no_grad():  
    model_output = model(**encoded_input)  
    # 池化操作（此处为 CLS 池化）  
    sentence_embeddings = model_output[0][:, 0]  
# 归一化嵌入  
sentence_embeddings = paddle.nn.functional.normalize(sentence_embeddings, p=2, axis=1)  
print("句子嵌入：", sentence_embeddings)  
```  

### 重排序模型使用方法  

与嵌入模型不同，重排序模型以问题和文档为输入，直接输出相似度而非嵌入向量。  
输入查询和段落即可获取相关度得分，重排序模型基于交叉熵损失优化，因此得分无特定范围。  


#### 使用 FlagEmbedding  
```bash  
pip install -U FlagEmbedding  
```  

获取相关度得分（得分越高相关性越强）：  
```python  
from FlagEmbedding import FlagReranker  
reranker = FlagReranker('BAAI/bge-reranker-large', use_fp16=True) # 设为 True 可加速计算，性能轻微下降  

score = reranker.compute_score(['query', 'passage'])  
print(score)  

scores = reranker.compute_score([['what is panda?', 'hi'], ['what is panda?', '大熊猫（学名：Ailuropoda melanoleuca），属于食肉目熊科大熊猫属的唯一哺乳动物。']])  
print(scores)  
```  


#### 使用 Huggingface transformers（Paddle飞桨版本）  
```python  
import paddle  
from paddlenlp.transformers import AutoModelForSequenceClassification, AutoTokenizer  

tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-reranker-large')  
model = AutoModelForSequenceClassification.from_pretrained('BAAI/bge-reranker-large')  
model.eval()  

pairs = [['什么是熊猫？', '你好'], ['什么是熊猫？', '大熊猫（学名：Ailuropoda melanoleuca），属于食肉目熊科大熊猫属的唯一哺乳动物。']]  
with paddle.no_grad():  
    inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors='pd', max_length=512)  
    scores = model(**inputs, return_dict=True).logits.flatten()  
    print(scores)  
```  

#### 使用 ONNX 文件  
```python  
from optimum.onnxruntime import ORTModelForFeatureExtraction  # type: ignore  

import paddle  
from paddlenlp.transformers import AutoModel, AutoTokenizer  

tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5')  
model = AutoModel.from_pretrained('BAAI/bge-small-en-v1.5')  
model_ort = ORTModelForFeatureExtraction.from_pretrained('BAAI/bge-small-en-v1.5', file_name="onnx/model.onnx")  

# 需要生成嵌入的句子  
sentences = ["样例数据-1", "样例数据-2"]  

# 句子分词  
encoded_input = tokenizer(sentences, padding=True, truncation=True, return_tensors='pd')  
# 对于 s2p 检索任务，为查询添加指令（段落不添加）  
# encoded_input = tokenizer([instruction + q for q in queries], padding=True, truncation=True, return_tensors='pd')  

model_output_ort = model_ort(**encoded_input)  
# 计算 token 嵌入  
with paddle.no_grad():  
    model_output = model(**encoded_input)  

# model_output 和 model_output_ort 结果一致  
```  


## 引用

如果您觉得本仓库有用，欢迎star ⭐ 并引用：

```
@misc{bge_embedding,
      title={C-Pack: Packaged Resources To Advance General Chinese Embedding}, 
      author={Shitao Xiao and Zheng Liu and Peitian Zhang and Niklas Muennighoff},
      year={2023},
      eprint={2309.07597},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```

## 许可证
FlagEmbedding采用MIT许可证，发布的模型可免费用于商业用途。