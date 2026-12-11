"""Print the search result schema without credentials or network access."""

import json

from main import SearchResponse

print(json.dumps(SearchResponse.model_json_schema(), indent=2))
