# fraud_classifier.py
from transformers import BertTokenizer, BertForSequenceClassification
import torch


class FraudClassifier:
    def __init__(self, model_path="uer/roberta-base-finetuned-chinanews-chinese"):
        # 使用更全面的欺诈检测关键词
        self.fraud_keywords = [
            # 银行相关
            "银行卡号", "密码", "验证码", "转账", "冻结", "安全账户", "账户异常", "身份验证",
            "资金安全", "账户安全", "异常交易", "身份核实", "资金验证", "安全验证",
            # 客服诈骗相关
            "退款", "链接", "下载APP", "个人信息", "点击链接", "验证身份", "提供信息",
            # 贷款相关
            "贷款", "无抵押", "低息", "快速放款", "手续费", "审核费", "保证金",
            # 投资相关
            "高收益", "投资", "理财", "年化收益", "收益稳定", "风险低",
            # 快递诈骗相关
            "包裹丢失", "赔偿", "理赔", "快递费",
            # 其他诈骗关键词
            "中奖", "补贴", "验证码", "身份证", "银行卡", "资金", "安全"
        ]
        self.use_rule_based = True  # 简化：用规则代替真实模型

    def predict(self, text):
        if self.use_rule_based:
            # 改进规则：不仅检查关键词，还考虑上下文和组合
            fraud_score = 0
            matched_keywords = []

            # 检查关键词匹配
            for kw in self.fraud_keywords:
                if kw in text:
                    fraud_score += 1
                    matched_keywords.append(kw)

            # 检查特定模式
            # 银行/客服要求提供敏感信息的组合
            sensitive_info_requests = ["银行卡", "密码", "验证码", "身份证", "转账"]
            urgency_indicators = ["立即", "马上", "尽快", "紧急", "现在", "立刻"]

            has_sensitive_request = any(req in text for req in sensitive_info_requests)
            has_urgency = any(urg in text for urg in urgency_indicators)

            if has_sensitive_request and has_urgency:
                fraud_score += 2  # 加重分数

            # 要求点击链接 + 提供信息
            has_link_request = "链接" in text or "下载" in text
            has_personal_info_request = any(info in text for info in ["信息", "资料", "验证"])

            if has_link_request and has_personal_info_request:
                fraud_score += 1.5

            # 高收益 + 投资相关词汇
            has_high_return = any(ret in text for ret in ["高收益", "收益高", "回报高", "年化收益"])
            has_investment = any(inv in text for inv in ["投资", "理财", "收益"])

            if has_high_return and has_investment:
                fraud_score += 1.5

            # 银行/客服 + 账户异常 + 要求操作
            has_bank_service = any(bank in text for bank in ["银行", "客服", "银行客服"])
            has_account_issue = any(issue in text for issue in ["异常", "问题", "冻结", "安全"])
            has_action_request = any(action in text for action in ["点击", "下载", "提供", "转账"])

            if has_bank_service and has_account_issue and has_action_request:
                fraud_score += 2

            # 设置阈值
            return 1 if fraud_score >= 1.5 else 0  # 1=fraud, 0=normal
        else:
            # TODO: 加载你微调的 BERT 欺诈检测模型
            pass


# 示例
if __name__ == "__main__":
    clf = FraudClassifier()
    print(clf.predict("请提供银行卡号和密码"))  # 应输出 1
    print(clf.predict("今天天气真好"))  # 应输出 0
