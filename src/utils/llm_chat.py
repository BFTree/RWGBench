"""
Unified LLM chat interface supporting multiple models.

Supports:
- API-backed models through the standard OpenAI SDK or an OpenAI-compatible endpoint
- Llama 3.1 and Qwen 2.5 via transformers
- Easy to extend to other models
"""

import os
from typing import List, Dict, Optional
import torch


class LLMChat:
    """Unified interface for LLM inference."""

    def __init__(self, model_name: str = "deepseek", api_key: str = None,
                 api_base: str = None, device: str = None):
        """
        Initialize LLM chat interface.

        Args:
            model_name: Model to use ('gpt5', 'deepseek', 'llama', 'qwen')
            api_key: API key for API-backed models (reads from env if not provided)
            api_base: Optional OpenAI-compatible API base URL
            device: Device for local models ('cuda' or 'cpu')
        """
        self.model_name = model_name.lower()

        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device

        # Initialize model
        if self._uses_openai_sdk():
            self._init_openai_compatible(api_key, api_base)
        elif self.model_name in ["llama", "qwen"]:
            self._init_local_model()
        else:
            raise ValueError(f"Unsupported model: {model_name}")

    def _init_openai_compatible(self, api_key: str = None, api_base: str = None):
        """Initialize an API client through the standard OpenAI SDK."""
        try:
            from openai import OpenAI
            import httpx
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

        if api_key is None:
            api_key = os.environ.get("OPENAI_API_KEY")
        if api_key is None:
            key_file = os.environ.get("OPENAI_API_KEY_FILE")
            if key_file and os.path.exists(key_file):
                with open(key_file, encoding="utf-8") as f:
                    api_key = f.read().strip()
        if api_key is None or api_key == "":
            raise ValueError("OPENAI_API_KEY not set")

        api_base = api_base or os.environ.get("OPENAI_BASE_URL")
        default_models = {
            "gpt5": "gpt-5",
            "gpt-5": "gpt-5",
            "gpt55": "gpt-5.5",
            "gpt-5.5": "gpt-5.5",
            "deepseek": "deepseek-chat",
            "openai": "gpt-5",
        }
        self.model_id = os.environ.get(
            "OPENAI_MODEL",
            default_models.get(self.model_name, self.model_name),
        )

        print("\nInitializing OpenAI SDK client...")
        print(f"  API Base URL: {api_base}")
        print(f"  Model: {self.model_id}")
        print("  API Key: set")

        if api_base:
            self.client = OpenAI(
                base_url=api_base,
                api_key=api_key,
                http_client=httpx.Client(
                    base_url=api_base,
                    follow_redirects=True,
                ),
            )
        else:
            self.client = OpenAI(api_key=api_key)
        print("✓ OpenAI SDK client initialized successfully\n")

    def _init_local_model(self):
        """Initialize local open-source model (Llama or Qwen)."""
        # Use transformers directly (avoid vLLM multiprocessing issues)
        print(f"Initializing {self.model_name} with transformers...")
        self._init_transformers_model()

    def _init_transformers_model(self):
        """Initialize model using transformers library."""
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from pathlib import Path

        model_paths = {
            'llama': os.environ.get(
                'RWGBENCH_LLAMA_PATH',
                os.environ.get(
                    'LLAMA_MODEL_PATH',
                    'meta-llama/Meta-Llama-3.1-8B-Instruct'
                )
            ),
            'qwen': os.environ.get(
                'RWGBENCH_QWEN_PATH',
                os.environ.get(
                    'QWEN_MODEL_PATH',
                    'Qwen/Qwen2.5-7B-Instruct'
                )
            )
        }

        model_path = model_paths.get(self.model_name)
        if model_path is None:
            raise ValueError(f"Unknown model: {self.model_name}")

        # Check if it's a local path or HuggingFace repo ID
        path_exists = os.path.exists(model_path)
        is_absolute = os.path.isabs(model_path)
        is_local = path_exists or is_absolute

        print(f"\n{'='*80}")
        print(f"Loading {self.model_name.upper()} model with transformers")
        print(f"{'='*80}")
        print(f"Model path: {model_path}")
        print(f"Path exists: {path_exists}")
        print(f"Is absolute path: {is_absolute}")
        print(f"Detected as local: {is_local}")
        print(f"Source: {'Local files' if is_local else 'HuggingFace Hub'}")
        print(f"Device: {self.device}")

        # Prepare loading kwargs (shared between tokenizer and model)
        common_kwargs = {
            'trust_remote_code': True
        }

        # Tokenizer-specific kwargs
        tokenizer_kwargs = common_kwargs.copy()

        # Model-specific kwargs
        model_kwargs = common_kwargs.copy()

        # If local path, use local_files_only
        if is_local:
            tokenizer_kwargs['local_files_only'] = True
            tokenizer_kwargs['use_fast'] = True  # Use fast tokenizer if available
            model_kwargs['local_files_only'] = True
            print("Using local_files_only mode")

        # Load tokenizer
        print("Loading tokenizer...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, **tokenizer_kwargs)
        except Exception as e:
            print(f"\n❌ Failed to load tokenizer with error: {e}")
            print(f"Model path: {model_path}")
            print(f"Load kwargs: {tokenizer_kwargs}")
            if not path_exists and is_absolute:
                print(f"\n⚠️  Path does not exist! Please check the path:")
                print(f"   {model_path}")
                print(f"\n   Make sure the model files are at this location.")
            raise

        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        print("Loading model (this may take a few minutes)...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
            device_map='auto' if self.device == 'cuda' else None,
            **model_kwargs
        )

        if self.device == 'cpu':
            self.model.to('cpu')

        self.backend = 'transformers'
        print(f"✓ Model loaded successfully on {self.device}")
        print(f"{'='*80}\n")

    def chat(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7) -> str:
        """
        Generate response from LLM.

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated text
        """
        if self._uses_openai_sdk():
            return self._chat_openai_compatible(prompt, max_tokens, temperature)
        else:
            return self._chat_local(prompt, max_tokens, temperature)

    def _uses_openai_sdk(self) -> bool:
        return (
            self.model_name in {"gpt5", "gpt-5", "gpt55", "gpt-5.5", "deepseek", "openai"}
            or self.model_name.startswith("gpt-")
        )

    def _chat_openai_compatible(self, prompt: str, max_tokens: int, temperature: float) -> str:
        """Chat through the OpenAI SDK with retry mechanism."""
        import time

        max_retries = int(os.environ.get("OPENAI_MAX_RETRIES", "6"))
        base_delay = float(os.environ.get("OPENAI_RETRY_BASE_DELAY", "3"))
        max_delay = float(os.environ.get("OPENAI_RETRY_MAX_DELAY", "60"))

        print(f"  → Calling generator API (model: {self.model_id})...")
        print(f"  → Prompt length: {len(prompt)} chars, max_tokens: {max_tokens}")

        last_exception = None
        for attempt in range(1, max_retries + 1):
            try:
                start_time = time.time()
                payload = {
                    "model": self.model_id,
                    "messages": [
                        {"role": "system", "content": "You are a helpful academic writing assistant."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": temperature,
                    "timeout": float(os.environ.get("OPENAI_TIMEOUT", "240")),
                }
                if self.model_id.startswith("gpt-5"):
                    payload["max_completion_tokens"] = max_tokens
                    payload["reasoning_effort"] = os.environ.get("GPT5_REASONING_EFFORT", "minimal")
                else:
                    payload["max_tokens"] = max_tokens
                response = self.client.chat.completions.create(**payload)
                elapsed = time.time() - start_time
                result = response.choices[0].message.content
                if result and len(result.strip()) > 0:
                    print(f"  ✓ API call successful ({elapsed:.1f}s, {len(result)} chars generated)")
                    return result.strip()
                last_exception = ValueError("API returned empty response")
                print("  ⚠ API returned empty response, retrying...")
            except Exception as e:
                last_exception = e
                delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                print(f"\n  ⚠ Attempt {attempt}/{max_retries} failed: {type(e).__name__}: {str(e)[:100]}")
                if attempt < max_retries:
                    print(f"  → Retrying in {delay} seconds...")
                    time.sleep(delay)

        raise RuntimeError(f"Generator API failed after {max_retries} retries: {last_exception}")

    def _chat_local(self, prompt: str, max_tokens: int, temperature: float) -> str:
        """Chat with local model using transformers."""
        return self._chat_transformers(prompt, max_tokens, temperature)

    def _chat_transformers(self, prompt: str, max_tokens: int, temperature: float) -> str:
        """Generate with transformers with retry mechanism."""
        import time

        max_retries = 3
        base_delay = 1  # seconds

        print(f"  → Generating with {self.model_name} (transformers backend)...")
        print(f"  → Prompt length: {len(prompt)} chars, max_tokens: {max_tokens}")

        last_exception = None

        for attempt in range(1, max_retries + 1):
            try:
                start_time = time.time()

                # Use chat template for proper formatting
                messages = [{"role": "user", "content": prompt}]

                # Apply chat template if available
                if hasattr(self.tokenizer, 'apply_chat_template'):
                    formatted_prompt = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True
                    )
                else:
                    # Fallback to raw prompt
                    formatted_prompt = prompt

                # Tokenize and move to device
                inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.model.device)

                # Generate
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        do_sample=temperature > 0,
                        top_p=0.9,
                        pad_token_id=self.tokenizer.eos_token_id
                    )

                # Decode only the new tokens (skip input)
                generated_tokens = outputs[0][inputs['input_ids'].shape[1]:]
                generated = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                del outputs, inputs, generated_tokens
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                elapsed = time.time() - start_time

                if generated and len(generated.strip()) > 0:
                    print(f"  ✓ Generation successful ({elapsed:.1f}s, {len(generated)} chars generated)")
                    return generated.strip()
                else:
                    print(f"  ⚠ Model returned empty response, retrying...")
                    last_exception = ValueError("Model returned empty response")

            except Exception as e:
                last_exception = e
                delay = base_delay * (2 ** (attempt - 1))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                print(f"\n  ⚠ Attempt {attempt}/{max_retries} failed: {type(e).__name__}: {str(e)[:100]}")

                if attempt < max_retries:
                    print(f"  → Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    print(f"  ✗ All {max_retries} attempts failed!")

        # All retries exhausted - raise exception (no silent failure)
        error_msg = (
            f"\n{'='*80}\n"
            f"FATAL ERROR: Local model generation failed after {max_retries} attempts!\n"
            f"{'='*80}\n"
            f"Model: {self.model_name}\n"
            f"Prompt length: {len(prompt)} characters\n"
            f"Last error: {type(last_exception).__name__}: {last_exception}\n"
            f"{'='*80}\n"
        )
        print(error_msg)
        raise RuntimeError(f"Local model generation failed after {max_retries} retries: {last_exception}")


def create_chat_model(model_name: str = "gpt5") -> LLMChat:
    """
    Factory function to create LLM chat instance.

    Args:
        model_name: Model to use ('gpt5', 'deepseek', 'llama', 'qwen')

    Returns:
        LLMChat instance
    """
    return LLMChat(model_name=model_name)


def main():
    """Example usage of LLM chat."""
    print("LLM Chat Interface Example\n")

    print("1. GPT-5 or another OpenAI-compatible API model:")
    print("   Set OPENAI_API_KEY and optionally OPENAI_BASE_URL / OPENAI_MODEL")
    print("   chat = LLMChat('gpt5')")

    print("\n2. Llama 3.1 (local):")
    print("   chat = LLMChat('llama')")

    print("\n3. Qwen 2.5 (local):")
    print("   chat = LLMChat('qwen')")

    # Example with dummy response
    print("\nExample:")
    prompt = "Summarize the key contributions of BERT in one sentence."
    print(f"Prompt: {prompt}")
    print("Response: [LLM output would appear here]")


if __name__ == "__main__":
    main()
