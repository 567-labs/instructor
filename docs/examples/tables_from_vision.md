---
title: Convert extracted tables to Markdown or pandas
description: Preserve missing cells and leading zeros when converting validated tables for analysis.
---

# Turn a table from an image into a DataFrame

Start with the [table extraction example](extracting_tables.md). It
streams validated records containing a caption, column labels and rows.
Keep columns as text until you know which values can safely become numbers.

For optional display and analysis, install `pandas` and `tabulate`.
From the Instructor repository, set `IMAGE_URL` to an image you can share
with OpenAI and use the same extractor.

```python
import os

import pandas as pd

from examples.vision.run_table import extract_table

for table in extract_table(os.environ["IMAGE_URL"]):
    frame = pd.DataFrame(table.rows, columns=table.columns)
    print(table.caption)
    print(frame.to_markdown(index=False, disable_numparse=True))
```

The example keeps separate tables separate. The shape check cannot tell
whether a number was transcribed correctly. Keep the source image for review.
