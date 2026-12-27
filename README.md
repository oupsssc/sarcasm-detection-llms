# LLM Sarcasm Detection

How well do large language models detect sarcasm, and which kinds do they miss? This project tests three LLMs on 1,400 English tweets labeled by their own authors, and compares them with fine-tuned RoBERTa models.

## Key results

F1 on the sarcastic class (the official metric of the [iSarcasmEval](https://aclanthology.org/2022.semeval-1.111/) shared task):

| Model | Zero-shot | Best setting |
|---|---|---|
| Gemini 3.1 Flash-Lite | 0.590 | **0.637** (high reasoning effort) |
| Claude Haiku 5.5 | 0.466 | 0.587 (few-shot chain-of-thought) |
| gpt-oss-120b | 0.518 | 0.568 (high reasoning effort) |
| RoBERTa-large, fine-tuned (3 seeds) | – | 0.401 |
| Twitter-RoBERTa-base, fine-tuned (3 seeds) | – | 0.372 |

- **All three LLMs beat the fine-tuned baselines**, even zero-shot.
- **More reasoning helped every model** (+0.04 to +0.06 F1 from low to high effort). Few-shot examples made almost no difference.
- **The models over-call sarcasm.** Zero-shot recall is about 0.9, but precision is only 0.31 to 0.43.
- **Emoji mislead some models.** Removing them cut Claude's false positives from 39% to 27% on tweets with emoji.

Confidence intervals, results by sarcasm type, and the error analysis are in [`results/SUMMARY.md`](results/SUMMARY.md).

## What it does

1. **Prompting:** compares zero-shot, few-shot, and chain-of-thought prompts, and low vs. high reasoning effort.
2. **Baselines:** fine-tunes RoBERTa models with PyTorch and Hugging Face Transformers.
3. **Statistics:** bootstrap confidence intervals and McNemar's exact test.
4. **Error analysis:** groups 60 errors shared by the models by cause.
5. **Hypothesis tests:** changes the input (no emoji, a non-sarcastic rephrase, added background facts) to see why the models fail.

## Built with

Python, PyTorch, Hugging Face Transformers, scikit-learn, pandas, SciPy, and the Anthropic, Google Gemini, and Groq APIs

## Run it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The model outputs are included, so the scores can be reproduced without API keys:

```bash
python src/evaluate.py
python src/bootstrap.py
python src/analyze_hypotheses.py
```

To run the models again, put your keys in a `.env` file (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`):

```bash
python src/run_llm.py --provider gemini --model gemini-3.1-flash-lite --setting zs --limit 50
```

`run_model.sh` runs every setting for one model. The RoBERTa baselines need a GPU; see `notebooks/baseline_colab.ipynb`.

## Files

| Path | Contents |
|---|---|
| `src/` | Data loading, prompts, API clients, fine-tuning, scoring, and statistics |
| `prompts/` | Prompt texts and filled-in examples |
| `data/` | iSarcasmEval and the modified inputs for the hypothesis tests |
| `outputs/` | Model predictions |
| `results/` | Score tables and summary |

## Limitations

- The test set has only 200 sarcastic tweets, so results by sarcasm type are rough.
- One annotator reviewed the error categories.
- Claude Haiku 5.5 has no temperature setting, so its outputs can vary between runs.

## Credits

Data: [iSarcasmEval](https://github.com/iabufarha/iSarcasmEval) (Abu Farha et al., 2022), MIT License. The zero-shot and few-shot instruction comes from [SarcasmBench](https://arxiv.org/abs/2408.11319) (Zhang et al., 2024).

Two-person course project at Stony Brook University, Fall 2026.
