import argparse
import asyncio
import os
from dotenv import load_dotenv
from dataset_processor.pipeline import DatasetPipeline
from dataset_processor.utils import setup_logger

logger = setup_logger("main")

def main():
    load_dotenv()
    
    parser = argparse.ArgumentParser(description="Dataset Preparation Tool for LLM Fine-tuning")
    parser.add_argument("--input_file", required=True, help="Path to input JSONL file")
    parser.add_argument("--output_dir", default="output", help="Directory to save output files")
    parser.add_argument("--small_size", type=int, default=50, help="Size of small dataset")
    parser.add_argument("--medium_size", type=int, default=100, help="Size of medium dataset")
    parser.add_argument("--large_size", type=int, default=300, help="Size of large dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()

    # Basic validations
    if args.small_size > args.medium_size or args.medium_size > args.large_size:
        logger.error("Sizes must follow: small <= medium <= large")
        return

    sizes = {
        "small": args.small_size,
        "medium": args.medium_size,
        "large": args.large_size
    }

    try:
        pipeline = DatasetPipeline(
            input_file=args.input_file,
            output_dir=args.output_dir,
            sizes=sizes,
            seed=args.seed,
            model_name=os.getenv("MODEL_NAME", "gpt-4o-mini")
        )
        
        asyncio.run(pipeline.run())
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        exit(1)

if __name__ == "__main__":
    main()
