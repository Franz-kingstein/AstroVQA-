# SIH2 - Indian Earth Observation VQA Model

A project to train Nano-LLaVA model on Indian Earth Observation datasets for Visual Question Answering (VQA) tasks.

> **Note:** The model in this repository has not been fine-tuned due to insufficient hardware resources. This codebase provides the complete setup and training scripts for anyone with adequate GPU resources to train the model.

## 🚀 Features

- Fine-tuned Nano-LLaVA model for EO imagery (training scripts provided)
- Support for multiple EO datasets (EuroSAT, RESISC45, etc.)
- Optimized for low-resource training
- Compatible with Google Colab and local GPU setups

## 📋 Setup

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- HuggingFace account and token

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Franz-kingstein/AstroVQA-.git
cd AstroVQA-
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up HuggingFace token:
```bash
export HF_TOKEN=your_huggingface_token_here
```

### Dataset Preparation

Datasets are not included in the repository due to size limits. If you need to regenerate compatible datasets locally, run:
1. Generate EuroSAT VQA and combined VQA:
```bash
python create_eo_vqa.py
python generate_final_vqa.py
```

## 🏃 Training

### Local Training

Run the main training script:
```bash
python train_nano_llava.py
```

### Google Colab Training

1. Upload the notebook `Train_NanoLLaVA_Colab.ipynb` to Colab
2. Follow the instructions in the notebook
3. Ensure GPU runtime is enabled

## 📊 Datasets

- **EuroSAT**: Sentinel-2 satellite imagery classification
- **RESISC45**: Remote sensing image scene classification
- **Indian EO VQA**: Custom dataset for Indian context

> Note: Datasets are large and are excluded from the repo. Use one of the following:
> - Download from the original sources (links in their docs)
> - Or use HuggingFace datasets with `datasets.load_dataset`
> - Or place your prepared datasets under `dataset/` as expected by the scripts

## 🏗️ Project Structure

```
sih2/
├── train_nano_llava.py          # Main training script
├── create_eo_vqa.py             # Dataset creation from EuroSAT
├── generate_final_vqa.py        # Generate comprehensive VQA dataset
├── dataset/                     # Pre-processed datasets
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
└── README.md                    # This file
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Nano-LLaVA model by qnguyen3
- EuroSAT dataset
- RESISC45 dataset
