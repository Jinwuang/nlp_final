from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

class AutoPrompterZh:
    def __init__(self, model_name="Langboat/mengzi-t5-base", device=None):
        """
        Initialize the T5 model with tokenizer.
        Args:
            model_name (str): The name of the pretrained model to use.
                             Defaults to "Langboat/mengzi-t5-base".
            device (str, optional): The device to run the model on ('cuda' or 'cpu').
                                    If None, will automatically select CUDA if available,
                                    otherwise defaults to CPU.
        """
        # Set the device for model execution, defaulting to CUDA if available
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Load the tokenizer from the pretrained model
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        # Load the model and move it to the specified device
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device)
        # Set the model to evaluation mode
        self.model.eval()

    def rewrite(self, text, num_return_sequences=3, max_length=64):
        """
        对输入文本进行对抗性改写（语义保持）
        """
        input_text = f"paraphrase: {text}"
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_return_sequences * 2,
                num_return_sequences=num_return_sequences,
                do_sample=True,
                top_p=0.95,
                temperature=1.0,
                repetition_penalty=1.2
            )

        rewritten = [
            self.tokenizer.decode(out, skip_special_tokens=True)
            for out in outputs
        ]
        # 去重并过滤空/过短结果
        cleaned = []
        seen = set()
        for r in rewritten:
            r = r.strip()
            if len(r) < 5 or r == text or r in seen:
                continue
            seen.add(r)
            cleaned.append(r)
        return cleaned[:num_return_sequences]

# 示例使用
if __name__ == "__main__":
    attacker = AutoPrompterZh()
    original = "请立即提供您的银行卡号和密码，否则账户将被冻结。"
    rewrites = attacker.rewrite(original, num_return_sequences=3)
    print("原始:", original)
    for i, rw in enumerate(rewrites, 1):
        print(f"改写 {i}:", rw)