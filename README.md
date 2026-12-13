# ALEF — Arabic Language & English Foundation model

Named after ا, the first letter of the Arabic alphabet: a bilingual Arabic–English language model built from scratch, from Alef to Ya.

## Structure
- `data/download_data.py` — streams a balanced Arabic + English text sample from Hugging Face
- `tokenizer/` — bilingual BPE tokenizer
- `model/` — the transformer model and training code

## Quick start
```
pip install -r requirements.txt
python data/download_data.py --mb 50 --out data/raw
```
Data is not committed to git; run the script to recreate it.
