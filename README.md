# Dataset Splitter

A tool for preparing and splitting datasets for LLM fine-tuning. This utility processes input JSONL files and generates subsets based on specified sizes for small, medium, and large datasets.

## Features

- Splits large JSONL datasets into smaller, manageable chunks.
- Configurable sizes for small, medium, and large dataset subsets.
- Randomized sampling with seed support for reproducibility.
- Async processing pipeline for efficiency.

## Prerequisites

- Python 3.8+
- `pip`

## Installation

1.  Clone the repository:

    ```bash
    git clone <repository-url>
    cd dataset_spliter
    ```

2.  Create and activate a virtual environment (optional but recommended):

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  Install the dependencies:

    ```bash
    pip install -r requirements.txt
    ```

4.  Set up environment variables:
    Copy `.env.example` to `.env` (if available) or create a `.env` file with necessary configurations.
    ```bash
    cp .env.example .env
    ```

## Usage

Run the script using `python main.py` with the required arguments.

### Basic Usage

```bash
python main.py --input_file path/to/your/dataset.jsonl
```

### Advanced Usage

You can customize the output directory and the sizes of the generated datasets:

```bash
python main.py \
  --input_file path/to/dataset.jsonl \
  --output_dir my_output \
  --small_size 100 \
  --medium_size 500 \
  --large_size 1000 \
  --seed 123
```

### Arguments

| Argument        | Description                             | Default  |
| :-------------- | :-------------------------------------- | :------- |
| `--input_file`  | Path to the input JSONL file (Required) | -        |
| `--output_dir`  | Directory to save output files          | `output` |
| `--small_size`  | Size of the small dataset subset        | `50`     |
| `--medium_size` | Size of the medium dataset subset       | `100`    |
| `--large_size`  | Size of the large dataset subset        | `300`    |
| `--seed`        | Random seed for reproducibility         | `42`     |

## Project Structure

```
dataset_spliter/
├── dataset_processor/    # Core logic package
├── tests/                # Unit tests
├── output/               # Default output directory (ignored in git)
├── main.py               # Entry point script
├── requirements.txt      # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # Project documentation
```

## License

[MIT](LICENSE)
