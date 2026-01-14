"""
Letter Processing Module using Llama3 8B Model
Provides functionality to summarize letters and draft new letters based on summaries.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional import for quantization (GPU only)
try:
    from transformers import BitsAndBytesConfig
    BITSANDBYTES_AVAILABLE = True
except ImportError:
    BITSANDBYTES_AVAILABLE = False
    logger.warning("bitsandbytes not available. Quantization will be disabled (CPU-only mode).")


class LetterProcessor:
    """Processes letters using Llama3 8B model for summarization and drafting."""
    
    def __init__(self, model_name="unsloth/Llama-3-8b-bnb-4bit", use_quantization=True):
        """
        Initialize the Letter Processor with Llama3 8B model.
        
        Args:
            model_name: HuggingFace model identifier for Llama3 8B
            use_quantization: Whether to use 4-bit quantization to reduce memory usage
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # If on CPU and model requires bitsandbytes, use a CPU-compatible default
        if self.device == "cpu" and ("bnb" in model_name.lower() or not BITSANDBYTES_AVAILABLE):
            if model_name == "unsloth/Llama-3-8b-bnb-4bit":
                logger.info("Default model requires bitsandbytes. Using CPU-compatible model: Qwen/Qwen2.5-3B-Instruct")
                self.model_name = "Qwen/Qwen2.5-3B-Instruct"
            else:
                self.model_name = model_name
        else:
            self.model_name = model_name
            
        self.use_quantization = use_quantization
        self.tokenizer = None
        self.model = None
        logger.info(f"Initializing LetterProcessor with device: {self.device}")
        logger.info(f"Using model: {self.model_name}")
        
    def load_model(self):
        """Load the Llama3 8B model and tokenizer."""
        try:
            logger.info(f"Loading tokenizer from {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            
            # Set padding token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            if self.use_quantization and self.device == "cuda" and BITSANDBYTES_AVAILABLE and "bnb" in self.model_name.lower():
                logger.info("Loading model with 4-bit quantization...")
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    quantization_config=quantization_config,
                    device_map="auto",
                    dtype=torch.float16,
                    trust_remote_code=True,
                )
            else:
                if self.use_quantization and self.device == "cpu":
                    logger.info("Quantization not available on CPU. Loading model without quantization...")
                else:
                    logger.info("Loading model without quantization...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map="auto" if self.device == "cuda" else None,
                    trust_remote_code=True,
                )
                if self.device == "cpu":
                    self.model = self.model.to(self.device)
            
            logger.info("Model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading model {self.model_name}: {e}")
            # Fallback to a publicly available model if the primary one fails
            logger.info("Attempting to load fallback model: microsoft/Phi-3-mini-4k-instruct...")
            try:
                self.model_name = "microsoft/Phi-3-mini-4k-instruct"
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map="auto" if self.device == "cuda" else None,
                    trust_remote_code=True,
                )
                if self.device == "cpu":
                    self.model = self.model.to(self.device)
                logger.info("Fallback model loaded successfully!")
            except Exception as e2:
                logger.error(f"Failed to load fallback model: {e2}")
                raise RuntimeError(
                    "Failed to load any model. Please check:\n"
                    "1. Internet connection for model download\n"
                    "2. Sufficient disk space (~4-8GB)\n"
                    "3. HuggingFace authentication if using gated models (huggingface-cli login)\n"
                    "4. Try specifying a different model with --model-name"
                ) from e2
    
    def generate_text(self, prompt, max_length=512, temperature=0.7, top_p=0.9):
        """
        Generate text using the loaded model.
        
        Args:
            prompt: Input text prompt
            max_length: Maximum length of generated text
            temperature: Sampling temperature (lower = more deterministic)
            top_p: Nucleus sampling parameter
            
        Returns:
            Generated text string
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode output
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the input prompt from the output
        if prompt in generated_text:
            generated_text = generated_text[len(prompt):].strip()
        
        return generated_text
    
    def summarize_letter(self, letter_text, summary_length="medium"):
        """
        Summarize a letter.
        
        Args:
            letter_text: The full text of the letter to summarize
            summary_length: "short", "medium", or "long" - controls summary detail
            
        Returns:
            Summary string
        """
        length_map = {
            "short": "2-3 sentences",
            "medium": "4-6 sentences",
            "long": "8-10 sentences"
        }
        length_desc = length_map.get(summary_length, "4-6 sentences")
        
        prompt = f"""You are a helpful assistant that summarizes letters. Please provide a clear and concise summary of the following letter in approximately {length_desc}.

Letter:
{letter_text}

Summary:"""
        
        max_tokens = {"short": 150, "medium": 250, "long": 400}.get(summary_length, 250)
        
        logger.info("Generating letter summary...")
        summary = self.generate_text(prompt, max_length=max_tokens, temperature=0.7)
        return summary.strip()
    
    def draft_letter(self, summary, recipient="Dear Recipient", tone="professional", topic="general correspondence"):
        """
        Draft a new letter based on a summary.
        
        Args:
            summary: Summary of the original letter or key points
            recipient: Name/address of the recipient
            tone: "professional", "casual", or "formal"
            topic: Brief description of the letter topic
            
        Returns:
            Drafted letter string
        """
        prompt = f"""You are a helpful assistant that drafts letters. Based on the following summary and requirements, please draft a complete letter.

Summary or Key Points:
{summary}

Recipient: {recipient}
Tone: {tone}
Topic: {topic}

Please draft a complete letter that:
1. Has an appropriate greeting
2. Addresses the key points from the summary
3. Maintains a {tone} tone throughout
4. Includes a proper closing

Letter:"""
        
        logger.info("Drafting new letter...")
        letter = self.generate_text(prompt, max_length=800, temperature=0.8)
        return letter.strip()
    
    def process_letter(self, letter_text, recipient="Dear Recipient", tone="professional", summary_length="medium"):
        """
        Complete workflow: summarize a letter and draft a new one.
        
        Args:
            letter_text: The original letter text
            recipient: Recipient for the new letter
            tone: Tone for the new letter
            summary_length: Length of summary to generate
            
        Returns:
            Dictionary with 'summary' and 'drafted_letter' keys
        """
        logger.info("Processing letter: summarizing and drafting...")
        summary = self.summarize_letter(letter_text, summary_length)
        drafted_letter = self.draft_letter(summary, recipient, tone)
        
        return {
            "summary": summary,
            "drafted_letter": drafted_letter
        }

