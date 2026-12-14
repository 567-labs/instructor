"""Compare estimated circle coordinates with a known example."""

import base64
from io import BytesIO

from openai import OpenAI
from pydantic import BaseModel

import instructor


class Circle(BaseModel):
    x: int
    y: int
    color: str


def locate(x: int, y: int, color: str) -> Circle:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1024, 1024), "white")
    ImageDraw.Draw(image).ellipse((x - 80, y - 80, x + 80, y + 80), fill=color)
    data = BytesIO()
    image.save(data, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    content = [
        {
            "type": "text",
            "text": "Find the circle center in pixels from the top left and its color.",
        },
        {"type": "image_url", "image_url": {"url": uri}},
    ]
    with OpenAI() as sdk:
        return instructor.from_openai(sdk, model="gpt-6-luna").create(
            Circle, [{"role": "user", "content": content}]
        )


if __name__ == "__main__":
    known = Circle(x=380, y=620, color="blue")
    print("Drawn", known)
    print("Estimated", locate(known.x, known.y, known.color))
