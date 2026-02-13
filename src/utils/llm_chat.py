import os
import time


class LLMChat:
    """Unified LLM interface: OpenAI-compatible API or HuggingFace transformers (llama/qwen)."""

    HF_MODEL_IDS = {
        'llama': 'meta-llama/Meta-Llama-3.1-8B-Instruct',
        'qwen':  'Qwen/Qwen2.5-7B-Instruct',
    }

    def __init__(self, model_name: str = "deepseek-chat", api_key: str = None,
                 api_base: str = None, device: str = None):
        self.model_name = model_name
        self._is_hf = model_name in self.HF_MODEL_IDS

        if self._is_hf:
            self._init_hf_model(device)
        else:
            self._init_api(api_key, api_base)

    def _init_api(self, api_key: str = None, api_base: str = None):
        try:
            import openai
        except ImportError:
            raise ImportError("pip install openai")

        if api_key is None:
            api_key = os.environ.get("API_KEY")
        if not api_key:
            raise ValueError("API_KEY not set. Run: export API_KEY='your-key'")

        base_url = api_base or os.environ.get("API_BASE_URL", "https://api.deepseek.com")
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def _init_hf_model(self, device: str = None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device

        model_id = self.HF_MODEL_IDS[self.model_name]
        print(f"Loading {model_id}...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.hf_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
            device_map='auto' if device == 'cuda' else None,
            trust_remote_code=True,
        )
        if device == 'cpu':
            self.hf_model.to('cpu')

    def chat(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7) -> str:
        """Send a prompt and return the generated text."""
        if self._is_hf:
            return self._chat_hf(prompt, max_tokens, temperature)
        return self._chat_api(prompt, max_tokens, temperature)

    def _chat_api(self, prompt: str, max_tokens: int, temperature: float) -> str:
        max_retries = 5
        last_exception = None

        for attempt in range(1, max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=180,
                )
                result = response.choices[0].message.content
                if result and result.strip():
                    return result
                last_exception = ValueError("API returned empty response")
            except Exception as e:
                last_exception = e
                print(f"  Attempt {attempt}/{max_retries} failed: {type(e).__name__}: {str(e)[:100]}")
                if attempt < max_retries:
                    time.sleep(2 * (2 ** (attempt - 1)))

        raise RuntimeError(f"API call failed after {max_retries} retries: {last_exception}")

    def _chat_hf(self, prompt: str, max_tokens: int, temperature: float) -> str:
        import torch

        max_retries = 3
        last_exception = None

        for attempt in range(1, max_retries + 1):
            try:
                messages = [{"role": "user", "content": prompt}]
                if hasattr(self.tokenizer, 'apply_chat_template'):
                    formatted = self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                else:
                    formatted = prompt

                inputs = self.tokenizer(formatted, return_tensors="pt").to(self.hf_model.device)
                with torch.no_grad():
                    outputs = self.hf_model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        do_sample=temperature > 0,
                        top_p=0.9,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                generated_tokens = outputs[0][inputs['input_ids'].shape[1]:]
                generated = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                if generated and generated.strip():
                    return generated.strip()
                last_exception = ValueError("Model returned empty response")
            except Exception as e:
                last_exception = e
                print(f"  Attempt {attempt}/{max_retries} failed: {type(e).__name__}: {str(e)[:100]}")
                if attempt < max_retries:
                    time.sleep(2 ** (attempt - 1))

        raise RuntimeError(f"Generation failed after {max_retries} retries: {last_exception}")


def create_chat_model(model_name: str = "deepseek-chat") -> LLMChat:
    """Factory function to create an LLMChat instance."""
    return LLMChat(model_name=model_name)
