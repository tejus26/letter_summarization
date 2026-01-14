# Letter Summarization and Drafting Application

An AI-powered application that uses Llama3 8B model to summarize letters and draft new letters based on summaries. This tool provides a complete workflow for processing correspondence efficiently.

## Features

- **Letter Summarization**: Generate concise summaries of letters with customizable length (short, medium, long)
- **Letter Drafting**: Create new letters based on summaries or key points
- **Complete Workflow**: Summarize a letter and draft a new one in a single operation
- **Flexible Tone**: Draft letters in professional, casual, or formal tones
- **Memory Efficient**: Supports 4-bit quantization for lower memory requirements

## Requirements

- Python 3.8 or higher
- CUDA-capable GPU (recommended) or sufficient RAM for CPU inference
- At least 8GB GPU memory (with 4-bit quantization) or 16GB+ RAM (CPU mode)
- Internet connection for model download (first run)

## Installation

1. Clone or navigate to the project directory:
```bash
cd /scratch/tejuss/code/letter_summarization
```

2. Create a virtual environment (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
   - **For CPU-only installation (default, smaller download ~184MB)**:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install transformers accelerate sentencepiece argparse
   ```
   
   - **OR install with requirements.txt (CPU version)**:
   ```bash
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
   ```
   
   - **For GPU installation (requires CUDA, larger download ~900MB)**:
   ```bash
   pip install -r requirements.txt
   pip install bitsandbytes  # GPU-only, for quantization support
   ```

4. (Optional) If using models that require authentication, set up HuggingFace token:
```bash
huggingface-cli login
```

## Usage

### Basic Usage

#### Summarize a letter:
```bash
python main.py --summarize --input letter.txt
```

#### Draft a new letter from summary:
```bash
python main.py --draft --input summary.txt --recipient "John Doe" --tone professional
```

#### Complete workflow (summarize + draft):
```bash
python main.py --full --input letter.txt --recipient "Jane Smith" --tone formal
```

### Advanced Usage

#### Save output to file:
```bash
python main.py --summarize --input letter.txt --output summary.txt
```

#### Save full workflow to directory:
```bash
python main.py --full --input letter.txt --output-dir ./results --recipient "Bob Johnson"
```

#### Customize summary length:
```bash
python main.py --summarize --input letter.txt --summary-length long
```

#### Disable quantization (requires more memory):
```bash
python main.py --full --input letter.txt --no-quantization
```

#### Use a different model:
```bash
python main.py --full --input letter.txt --model-name "meta-llama/Meta-Llama-3-8B-Instruct"
```

### Command Line Arguments

- `--summarize`: Summarize a letter
- `--draft`: Draft a new letter from summary/key points
- `--full`: Complete workflow (summarize + draft)
- `--input`: Input file path (required)
- `--recipient`: Recipient name/address (default: "Dear Recipient")
- `--tone`: Tone for drafted letter - professional/casual/formal (default: professional)
- `--summary-length`: Summary length - short/medium/long (default: medium)
- `--output`: Output file path (optional, prints to stdout if not specified)
- `--output-dir`: Output directory for full workflow
- `--model-name`: HuggingFace model identifier (default: unsloth/Llama-3-8b-bnb-4bit)
- `--no-quantization`: Disable 4-bit quantization

## Example Input Files

### letter.txt
```
Dear Customer Service Team,

I am writing to express my concern regarding my recent order #12345 that was placed on March 15, 2024. 
I received the package on March 20, but unfortunately, several items were damaged during shipping. 
Specifically, the glassware items in the package were broken, and some electronics appear to have been 
affected by moisture.

I have been a loyal customer for over five years and have always appreciated your excellent service. 
I would like to request a replacement for the damaged items or a full refund for this order. 
I have attached photographs of the damaged items as evidence.

I hope we can resolve this matter quickly and amicably. Please let me know the next steps at your 
earliest convenience.

Thank you for your attention to this matter.

Best regards,
Sarah Johnson
```

### Example Output

**Summary:**
```
The customer, Sarah Johnson, is writing to report damage to items in order #12345 received on March 20, 2024. 
The glassware was broken and electronics were affected by moisture during shipping. As a loyal five-year 
customer, she is requesting either replacement items or a full refund. She has provided photographic 
evidence of the damage and hopes for a quick resolution.
```

**Drafted Letter:**
```
Dear Customer Service Team,

I hope this letter finds you well. I am writing to follow up on order #12345, which was received on 
March 20, 2024. Upon inspection of the package, I discovered that several items sustained damage during 
transit, specifically broken glassware and electronics affected by moisture.

As a valued customer who has been with your company for over five years, I trust that we can resolve 
this matter promptly. I would appreciate either a replacement shipment for the damaged items or a full 
refund for this order. I have prepared photographic documentation of the damage to assist with your 
investigation.

I look forward to your response and remain confident in your commitment to customer satisfaction.

Sincerely,
[Your Name]
```

## Model Information

The application uses Llama3 8B by default, which is a powerful language model for text generation tasks. 
The default configuration uses 4-bit quantization to reduce memory requirements while maintaining good 
performance.

**Model Options:**
- `unsloth/Llama-3-8b-bnb-4bit` (default) - Pre-quantized version, faster to load
- `meta-llama/Meta-Llama-3-8B-Instruct` - Official instruction-tuned version (may require authentication)

## Troubleshooting

### Out of Memory Errors
- Use 4-bit quantization (default): Don't use `--no-quantization`
- Use a smaller batch size or shorter inputs
- Close other applications using GPU/RAM
- Consider using CPU mode if GPU memory is insufficient

### Model Download Issues
- Ensure you have internet connectivity
- Check HuggingFace authentication if using gated models
- Verify you have sufficient disk space (models are ~4-8GB)

### Slow Performance
- Use GPU for faster inference (CUDA required)
- With quantization enabled, first run may be slower due to model compilation
- Reduce `max_length` parameters in the code for faster generation

## License

This project is provided as-is for demonstration purposes. Please refer to the Llama3 model license 
for model usage terms.

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

