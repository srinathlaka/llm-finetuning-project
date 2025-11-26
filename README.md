# LLM Fine-Tuning Project – TinyLlama + LoRA + Streamlit

This repository contains an end-to-end example of **fine-tuning a small open-source LLM** (TinyLlama) using **LoRA (Low-Rank Adaptation)** and serving it through a clean **Streamlit chat interface**.

The project demonstrates how to:
- Prepare an instruction–response dataset  
- Fine-tune an LLM using LoRA  
- Save adapter weights  
- Build an interactive chat UI  
- Run inference locally  

This is ideal for a **portfolio or resume project** to show practical LLM fine-tuning skills.

---

## ✨ Features

- Fine-tunes `TinyLlama/TinyLlama-1.1B-Chat-v1.0` using **LoRA adapters**
- Small, clean instruction-based dataset for quick experimentation
- Training and inference using Hugging Face Transformers / PEFT
- CPU-friendly Streamlit chat interface
- Adjustable parameters (temperature, top-p, max tokens)
- Modular and extendable project structure

---

## 🧱 Project Structure

```
llm-finetuning-project/
│
├── app/
│   └── app.py                # Streamlit UI for inference
│
├── data/
│   └── support_data.csv      # Small support-style dataset
│
├── training/
│   └── train_lora.py         # LoRA fine-tuning script
│
├── lora_out/                 # (Created after training) LoRA adapter weights
│
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🧰 Tech Stack

- **Python 3.10**
- **Transformers** (Hugging Face)
- **Datasets**
- **PEFT (LoRA)**
- **Streamlit**
- **PyTorch (CPU build recommended on Windows)**
- **Conda environment**

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/<YOUR_USERNAME>/llm-finetuning-project.git
cd llm-finetuning-project
```

### 2. Create and activate a conda environment

```bash
conda create -n llmft python=3.10 -y
conda activate llmft
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

---

## 📁 Dataset

The dataset is located in `data/support_data.csv` and contains short instruction–response pairs, e.g.:

```csv
instruction,response
"How can I reset my account password?","To reset your password..."
"Where can I download my invoices?","You can download your invoices..."
```

You can extend this file to improve the model.

---

## 🏋️ Fine-Tuning (LoRA)

To fine-tune TinyLlama using LoRA:

```bash
python training/train_lora.py
```

This script:

1. Loads the dataset  
2. Builds instruction-style prompts  
3. Tokenizes them  
4. Attaches LoRA adapters  
5. Runs a small training loop  
6. Saves the adapter to `lora_out/`

---

## 💬 Running the Streamlit Chat App

```bash
streamlit run app/app.py
```

This launches a local web UI where you can chat with the fine-tuned model.

---

## 🚀 Future Improvements

- Add larger datasets for better specialization  
- Switch to Llama 3.1 3B or other modern models  
- Add RAG (Retrieval-Augmented Generation)  
- Deploy via Streamlit Cloud or Hugging Face Spaces  

---

## 📜 License

MIT License
