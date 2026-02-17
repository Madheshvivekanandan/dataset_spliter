import random
from typing import List, Dict, Any
from .utils import setup_logger, load_jsonl

logger = setup_logger(__name__)

class DataLoader:
    def __init__(self, seed: int = 42):
        self.seed = seed
        random.seed(self.seed)

    def load_and_clean(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Loads the dataset, validates schema, deduplicates based on instruction+input,
        and shuffles the data.
        """
        logger.info(f"Loading data from {file_path}")
        raw_data = load_jsonl(file_path)
        
        valid_data = self._validate_schema(raw_data)
        logger.info(f"Valid entries: {len(valid_data)} / {len(raw_data)}")
        
        unique_data = self._deduplicate(valid_data)
        logger.info(f"Unique entries after deduplication: {len(unique_data)}")
        
        random.shuffle(unique_data)
        return unique_data

    def _validate_schema(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ensures each entry has 'instruction', 'input', 'output'."""
        valid = []
        for entry in data:
            if all(key in entry for key in ["instruction", "input", "output"]):
                valid.append(entry)
            else:
                logger.warning(f"Skipping malformed entry: {entry}")
        return valid

    def _deduplicate(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Removes duplicates based on (instruction, input)."""
        seen = set()
        unique = []
        for entry in data:
            # Create a tuple identifier for deduplication
            identifier = (entry["instruction"].strip(), entry["input"].strip())
            if identifier not in seen:
                seen.add(identifier)
                unique.append(entry)
        return unique
