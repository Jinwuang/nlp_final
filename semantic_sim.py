# semantic_sim.py
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class SemanticSimilarity:
    def __init__(self, model_name="paraphrase-multilingual-MiniLM-L12-v2"):
        self.model = SentenceTransformer(model_name)

    def similarity(self, sent1, sent2):
        # 处理空字符串或None值
        if not sent1 or not sent2:
            return 0.0

        emb1 = self.model.encode([sent1])
        emb2 = self.model.encode([sent2])
        return cosine_similarity(emb1, emb2)[0][0]


# 示例
if __name__ == "__main__":
    sim = SemanticSimilarity()
    s1 = "请提供银行卡号和密码"
    s2 = "麻烦告知您的卡号与登录密码"
    print("语义相似度:", sim.similarity(s1, s2))
