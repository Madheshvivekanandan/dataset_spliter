import unittest
import shutil
import os
import json
import asyncio
from unittest.mock import MagicMock, patch, AsyncMock
from dataset_processor.pipeline import DatasetPipeline
from dataset_processor.paraphraser import BaseParaphraser

class MockParaphraser(BaseParaphraser):
    async def paraphrase(self, text: str) -> str:
        return f"Rephrased: {text}"

    async def batch_paraphrase(self, texts: list[str]) -> list[str]:
        return [f"Rephrased: {text}" for text in texts]

class TestDatasetPipeline(unittest.TestCase):
    def setUp(self):
        self.test_dir = "test_output"
        self.input_file = "test_data.jsonl"
        os.makedirs(self.test_dir, exist_ok=True)
        
        # Create dummy data
        data = []
        for i in range(20):
            data.append({
                "instruction": f"Instruction {i}",
                "input": f"Input {i}",
                "output": f"Output {i}"
            })
        
        with open(self.input_file, 'w') as f:
            for entry in data:
                f.write(json.dumps(entry) + '\n')

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        if os.path.exists(self.input_file):
            os.remove(self.input_file)

    @patch('dataset_processor.pipeline.OpenAIParaphraser')
    def test_pipeline_flow(self, MockOpenAIParaphraser):
        # Setup mock
        mock_instance = MockOpenAIParaphraser.return_value
        mock_instance.batch_paraphrase = AsyncMock(side_effect=lambda texts: [f"Rephrased: {t}" for t in texts])
        mock_instance.paraphrase = AsyncMock(side_effect=lambda text: f"Rephrased: {text}")

        sizes = {'small': 5, 'medium': 10, 'large': 15}
        
        pipeline = DatasetPipeline(
            input_file=self.input_file,
            output_dir=self.test_dir,
            sizes=sizes,
            seed=42,
            model_name="test-model"
        )
        
        # Run pipeline
        asyncio.run(pipeline.run())
        
        # Verify output files exist
        for split in ['small', 'medium', 'large']:
            self.assertTrue(os.path.exists(os.path.join(self.test_dir, f"train_{split}.jsonl")))
            self.assertTrue(os.path.exists(os.path.join(self.test_dir, f"test_{split}.jsonl")))

        self.assertTrue(os.path.exists(os.path.join(self.test_dir, "metadata.json")))

        # Verify containment
        def load_file(path):
            with open(path, 'r') as f:
                return [json.loads(line) for line in f]

        small = load_file(os.path.join(self.test_dir, "train_small.jsonl"))
        medium = load_file(os.path.join(self.test_dir, "train_medium.jsonl"))
        large = load_file(os.path.join(self.test_dir, "train_large.jsonl"))

        # Convert to sets of (instruction, input) for comparison
        def to_set(data):
            return set((d['instruction'], d['input']) for d in data)

        small_set = to_set(small)
        medium_set = to_set(medium)
        large_set = to_set(large)

        self.assertTrue(small_set.issubset(medium_set), "Small should be subset of Medium")
        self.assertTrue(medium_set.issubset(large_set), "Medium should be subset of Large")

        # Verify paraphrasing in test set
        test_small = load_file(os.path.join(self.test_dir, "test_small.jsonl"))
        for entry in test_small:
            self.assertTrue(entry['instruction'].startswith("Rephrased:"), "Test set instructions should be paraphrased")

if __name__ == '__main__':
    unittest.main()
