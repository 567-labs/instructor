# Chain of Density

`summarize_article` returns the first summary and each successive rewrite.
The validators use NLTK to count words and spaCy to recognize entities.
See the [technique and worked example](../../docs/blog/posts/chain-of-density.md).

In a virtual environment, install the requirements and English language data.

```bash
uv pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
python -m spacy download en_core_web_sm
```

Set `OPENAI_API_KEY`, then run the following code in this directory.
Each summary step makes an OpenAI request and may incur charges.

```python
from pathlib import Path
from chain_of_density import summarize_article

article = Path("article.txt").read_text(encoding="utf-8")
print(summarize_article(article)[-1])
```
