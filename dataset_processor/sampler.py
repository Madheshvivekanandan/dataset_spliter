import random
from typing import List, Dict, Any
from .utils import setup_logger

logger = setup_logger(__name__)

class Sampler:
    def __init__(self, seed: int = 42):
        self.seed = seed
        random.seed(self.seed)

    def create_splits(self, data: List[Dict[str, Any]], sizes: Dict[str, int]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Creates small, medium, and large splits.
        Ensures Small subset of Medium subset of Large.
        """
        if not data:
            raise ValueError("Dataset is empty.")
            
        required_size = sizes.get('large', 0)
        if len(data) < required_size:
            raise ValueError(f"Dataset size ({len(data)}) is smaller than requested large split size ({required_size}).")

        # Shuffle once to ensure randomness with the fixed seed
        shuffled_data = data[:]
        random.shuffle(shuffled_data)

        # Create slices
        small_data = shuffled_data[:sizes['small']]
        medium_data = shuffled_data[:sizes['medium']]
        large_data = shuffled_data[:sizes['large']]

        splits = {
            'small': small_data,
            'medium': medium_data,
            'large': large_data
        }
        
        for name, split in splits.items():
            logger.info(f"Created {name} split with {len(split)} samples.")
            
        return splits
