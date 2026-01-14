#!/usr/bin/env python3
"""
Main CLI application for letter summarization and drafting using Llama3 8B.
"""

import argparse
import sys
import os
from letter_processor import LetterProcessor
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def read_letter_from_file(file_path):
    """Read letter text from a file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error reading file: {e}")
        sys.exit(1)


def write_output_to_file(file_path, content):
    """Write content to a file."""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"Output written to {file_path}")
    except Exception as e:
        logger.error(f"Error writing to file: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Letter Summarization and Drafting Tool using Llama3 8B",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Summarize a letter from file
  python main.py --summarize --input letter.txt
  
  # Draft a new letter from summary
  python main.py --draft --input summary.txt --recipient "John Doe" --tone professional
  
  # Complete workflow: summarize and draft
  python main.py --full --input letter.txt --recipient "Jane Smith" --tone formal --output-dir ./output
  
  # Summarize with custom length
  python main.py --summarize --input letter.txt --summary-length long
        """
    )
    
    parser.add_argument(
        '--summarize',
        action='store_true',
        help='Summarize a letter'
    )
    parser.add_argument(
        '--draft',
        action='store_true',
        help='Draft a new letter from summary/key points'
    )
    parser.add_argument(
        '--full',
        action='store_true',
        help='Complete workflow: summarize letter and draft a new one'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input file path containing the letter or summary'
    )
    parser.add_argument(
        '--recipient',
        type=str,
        default='Dear Recipient',
        help='Recipient name/address for drafted letter (default: "Dear Recipient")'
    )
    parser.add_argument(
        '--tone',
        type=str,
        choices=['professional', 'casual', 'formal'],
        default='professional',
        help='Tone for the drafted letter (default: professional)'
    )
    parser.add_argument(
        '--summary-length',
        type=str,
        choices=['short', 'medium', 'long'],
        default='medium',
        help='Length of summary: short, medium, or long (default: medium)'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output file path (if not specified, prints to stdout)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Output directory for full workflow (creates summary.txt and draft.txt)'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        default='unsloth/Llama-3-8b-bnb-4bit',
        help='Model name from HuggingFace (default: unsloth/Llama-3-8b-bnb-4bit)'
    )
    parser.add_argument(
        '--no-quantization',
        action='store_true',
        help='Disable 4-bit quantization (requires more memory)'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not (args.summarize or args.draft or args.full):
        parser.error("Must specify at least one action: --summarize, --draft, or --full")
    
    if (args.summarize or args.draft) and args.full:
        parser.error("Cannot use --full with --summarize or --draft")
    
    # Read input
    logger.info(f"Reading input from {args.input}...")
    input_text = read_letter_from_file(args.input)
    
    # Initialize processor
    logger.info("Initializing Llama3 8B model...")
    processor = LetterProcessor(
        model_name=args.model_name,
        use_quantization=not args.no_quantization
    )
    
    try:
        processor.load_model()
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.error("Make sure you have:")
        logger.error("1. Sufficient memory (4-bit quantization helps)")
        logger.error("2. Proper HuggingFace credentials if model requires authentication")
        logger.error("3. Internet connection to download the model")
        sys.exit(1)
    
    # Process based on action
    try:
        if args.full:
            # Complete workflow
            logger.info("Running full workflow: summarize and draft...")
            result = processor.process_letter(
                input_text,
                recipient=args.recipient,
                tone=args.tone,
                summary_length=args.summary_length
            )
            
            if args.output_dir:
                os.makedirs(args.output_dir, exist_ok=True)
                write_output_to_file(
                    os.path.join(args.output_dir, "summary.txt"),
                    result['summary']
                )
                write_output_to_file(
                    os.path.join(args.output_dir, "draft.txt"),
                    result['drafted_letter']
                )
                logger.info(f"Results saved to {args.output_dir}/")
            else:
                print("\n" + "="*80)
                print("SUMMARY")
                print("="*80)
                print(result['summary'])
                print("\n" + "="*80)
                print("DRAFTED LETTER")
                print("="*80)
                print(result['drafted_letter'])
        
        elif args.summarize:
            # Summarize only
            logger.info("Generating summary...")
            summary = processor.summarize_letter(input_text, args.summary_length)
            
            if args.output:
                write_output_to_file(args.output, summary)
            else:
                print("\n" + "="*80)
                print("LETTER SUMMARY")
                print("="*80)
                print(summary)
        
        elif args.draft:
            # Draft only
            logger.info("Drafting letter...")
            draft = processor.draft_letter(
                input_text,
                recipient=args.recipient,
                tone=args.tone
            )
            
            if args.output:
                write_output_to_file(args.output, draft)
            else:
                print("\n" + "="*80)
                print("DRAFTED LETTER")
                print("="*80)
                print(draft)
    
    except Exception as e:
        logger.error(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    logger.info("Processing complete!")


if __name__ == "__main__":
    main()

