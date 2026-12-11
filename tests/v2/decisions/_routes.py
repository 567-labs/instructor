"""Public Decisions routes expected by both configuration and loopback tests."""

JEV = [
    ("typesafe", "jev-latest", "https://api.typesafe.ai/v1/systemone"),
    ("openrouter", "typesafe/jev-1.13", "https://openrouter.ai/api/alpha/decisions"),
]
ROUTES = [*JEV, ("openai", "gpt-6-luna", "https://api.openai.com/v1/decisions")]
