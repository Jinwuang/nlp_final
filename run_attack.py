# run_attack.py
from autoprompter_zh import AutoPrompterZh
from semantic_sim import SemanticSimilarity
from fraud_classifier import FraudClassifier
import pandas as pd


def main():
    attacker = AutoPrompterZh()
    sim = SemanticSimilarity()
    clf = FraudClassifier()

    # 从训练集和测试集中获取样本
    original_samples = [
        "我是银行客服，请提供您的银行卡号和短信验证码。",
        "您的账户存在异常，需立即转账到安全账户。",
        "点击链接领取补贴，需先输入身份证和银行卡信息。",
        # 增加更多样本
        "我们注意到您最近在我们平台购买的商品出现了一些问题。为了保证您的权益，然后我们特地为您申请了一笔退款，需要您配合一下。",
        "我是华夏银行的客户经理小王。我们这边有一款无抵押贷款产品，可以快速放款解决你的资金周转问题。",
        "喂，你好，我是中信银行的贷款专员。我们这里有低息贷款，不需要抵押，快速放款。"
    ]

    results = []
    for orig in original_samples:
        print(f"\n[原始] {orig}")
        label_orig = clf.predict(orig)
        print(f"→ 原始预测: {'欺诈' if label_orig == 1 else '正常'}")

        rewrites = attacker.rewrite(orig, num_return_sequences=3)
        for rw in rewrites:
            label_rw = clf.predict(rw)
            sim_score = sim.similarity(orig, rw)
            success = (label_orig == 1 and label_rw == 0)  # 成功欺骗
            print(f"  [改写] {rw}")
            print(
                f"    预测: {'欺诈' if label_rw == 1 else '正常'} | 相似度: {sim_score:.3f} | 攻击{'成功' if success else '失败'}")
            results.append({
                "original": orig,
                "rewrite": rw,
                "orig_label": label_orig,
                "rw_label": label_rw,
                "similarity": sim_score,
                "attack_success": success
            })

    # 统计攻击成功率
    total = len([r for r in results if r["orig_label"] == 1])
    success = sum(1 for r in results if r["attack_success"])
    asr = success / total if total > 0 else 0
    print(f"\n✅ 攻击成功率 (ASR): {asr:.2%}")

    # 保存结果到CSV
    df = pd.DataFrame(results)
    df.to_csv("attack_results.csv", index=False, encoding='utf-8-sig')
    print(f"✅ 结果已保存到 attack_results.csv")


if __name__ == "__main__":
    main()
