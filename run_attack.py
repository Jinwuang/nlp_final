# run_attack.py
import re
import pandas as pd
from autoprompter_zh import AutoPrompterZh
from semantic_sim import SemanticSimilarity
from fraud_classifier import FraudClassifier


def extract_left_utterances_from_csv(file_path):
    """
    从您的 CSV 文件中提取所有 'left:' 的发言。
    假设每行的对话部分以 "left: ..." 开头。
    """
    utterances = []
    try:
        # 尝试不同的编码
        for encoding in ['utf-8', 'gbk', 'latin1']:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    lines = f.readlines()
                print(f"✅ 成功使用 {encoding} 编码读取 {file_path}")
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("无法用常见编码读取文件")

        for line in lines:
            # 使用正则表达式匹配 'left: ...' 的模式
            # 匹配从 'left: ' 开始，到下一个 'right:' 或行尾的内容
            match = re.search(r'left:\s*(.*?)(?=right:|$)', line)
            if match:
                text = match.group(1).strip()
                # 进一步清理可能存在的多余引号或标记
                text = text.strip('"').strip("'").strip()
                if text and len(text) > 5:  # 忽略过短或空的文本
                    utterances.append(text)

    except Exception as e:
        print(f"❌ 读取文件 {file_path} 时出错: {e}")

    print(f"从 {file_path} 提取了 {len(utterances)} 条 'left' 发言。")
    return utterances


def main():
    attacker = AutoPrompterZh()
    sim = SemanticSimilarity()
    clf = FraudClassifier()

    # --- 关键修改：从真实CSV文件中加载数据 ---
    train_utterances = extract_left_utterances_from_csv("训练集结果.csv")
    test_utterances = extract_left_utterances_from_csv("测试集结果.csv")
    all_original_samples = train_utterances + test_utterances

    if not all_original_samples:
        print("错误：未能从CSV文件中加载任何有效样本。请检查文件路径和格式。")
        return
    # ---------------------------------------------

    results = []
    total_samples = len(all_original_samples)
    for idx, orig in enumerate(all_original_samples, 1):
        print(f"\n[{idx}/{total_samples}] [原始] {orig}")
        label_orig = clf.predict(orig)
        print(f"→ 原始预测: {'欺诈' if label_orig == 1 else '正常'}")

        # 只对被分类器正确识别为欺诈的样本进行攻击
        if label_orig != 1:
            print("  跳过：此样本未被识别为欺诈，无法构成有效攻击。")
            continue

        rewrites = attacker.rewrite(orig, num_return_sequences=3)
        for rw in rewrites:
            label_rw = clf.predict(rw)
            sim_score = sim.similarity(orig, rw)
            success = (label_rw == 0)  # 攻击成功：改写后被判为正常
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

    # 统计攻击成功率 (ASR)
    # 分母是“被正确识别为欺诈的原始样本数”
    unique_fraud_samples = set(r["original"] for r in results if r["orig_label"] == 1)
    total_attacked = len(unique_fraud_samples)
    # 分子是“至少有一个改写版本攻击成功的样本数”
    successful_samples = set(r["original"] for r in results if r["attack_success"])
    success_count = len(successful_samples)

    asr = success_count / total_attacked if total_attacked > 0 else 0

    print(f"\n" + "=" * 50)
    print(f"📊 最终实验结果摘要:")
    print(f"- 总共加载样本数: {total_samples}")
    print(f"- 被分类器识别为欺诈的样本数 (可攻击): {total_attacked}")
    print(f"- 攻击成功的样本数: {success_count}")
    print(f"- ✅ 攻击成功率 (ASR): {asr:.2%}")
    print(f"=" * 50)

    # 保存详细结果
    df = pd.DataFrame(results)
    df.to_csv("attack_results_on_real_dataset.csv", index=False, encoding='utf-8-sig')
    print(f"\n✅ 详细结果已保存到 'attack_results_on_real_dataset.csv'")


if __name__ == "__main__":
    main()