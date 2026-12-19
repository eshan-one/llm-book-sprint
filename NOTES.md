# Notes

One line per session: date, chapter, the one idea.

## Sat 19 Dec 2026: Ch1 pp. 32-66
- BERT (encoder-only) reads text and outputs a contextual vector per token; `[CLS]` summarizes the whole input. Trained by masked language modeling.
- GPT (decoder-only) uses masked self-attention + feedforward (x12 in GPT-1) and predicts the next token, so it generates text.
- Size grew fast: GPT-1 117M, GPT-2 1.5B, GPT-3 175B parameters.
- LLM training is two steps: pretraining (huge unlabeled text, most of the compute, gives a base/foundation model that does not follow instructions), then fine-tuning on a narrower task (Ch12).
- Using an LLM loads two things: the model and its tokenizer. `transformers.pipeline` wraps both.
- Pipeline knobs: `return_full_text`, `max_new_tokens`, `do_sample` (False = always the most probable token; sampling comes in Ch6).
- Prompts are a list of `{"role", "content"}` messages. First text in the book: Phi-3-mini tells a chicken joke (`chapter01/first_text.py`).
- Ran `chapter01/first_text.py` locally (Mac, Apple GPU): got "Why did the chicken join the band? Because it had the drumsticks!" See `chapter01/output.md`. The first run downloads about 7.6 GB; later runs use the cache.
