import os
import base64
import requests

from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from langchain.tools import tool

load_dotenv()

ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID")
API_TOKEN = os.getenv("CF_API_TOKEN")

MODEL = "@cf/black-forest-labs/flux-2-dev"

API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/"
    f"{ACCOUNT_ID}/ai/run/{MODEL}"
)

OUTPUT_DIR = Path("generated_images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@tool
def generate_image(prompt: str) -> str:
    """
    Generate realistic, detailed images using
    Cloudflare FLUX.2 Dev.

    Use this tool whenever the user requests:
    - Image generation
    - Realistic photographs
    - Digital artwork
    - Product photography
    - Landscapes
    - Architecture
    - Creative visual content

    Returns the generated image file path
    so the frontend can display it.
    """

    if not ACCOUNT_ID or not API_TOKEN:
        return "ERROR: Cloudflare credentials are missing."

    headers = {
        "Authorization": f"Bearer {API_TOKEN}"
    }

    files = {
        "prompt": (None, prompt),
        "width": (None, "1024"),
        "height": (None, "1024"),
        "steps": (None, "25"),
        "guidance": (None, "4.5"),
    }

    try:

        response = requests.post(
            API_URL,
            headers=headers,
            files=files,
            timeout=300
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "content-type", ""
        )

        # Handle JSON response containing Base64 image.
        if "application/json" in content_type:

            result = response.json()

            if result.get("success") is False:
                raise RuntimeError(str(result.get("errors")))

            image_base64 = (
                result.get("result", {}).get("image")
                or result.get("image")
            )

            if not image_base64:
                raise ValueError(
                    f"No image found in response: {result}"
                )

            if image_base64.startswith("data:"):
                image_base64 = image_base64.split(",", 1)[1]

            image_bytes = base64.b64decode(image_base64)

        # Handle raw image response.
        else:
            image_bytes = response.content

        if not image_bytes:
            raise ValueError("Generated image is empty.")

        # Generate unique filename.
        filename = (
            "image_"
            + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            + ".png"
        )

        image_path = OUTPUT_DIR / filename

        # Save generated image.
        image_path.write_bytes(image_bytes)

        # Return a recognizable image path.
        return (
            f"IMAGE_GENERATED: {image_path.resolve()}\n"
            f"PROMPT: {prompt}"
        )

    except requests.exceptions.RequestException as error:

        return f"ERROR: Cloudflare API error: {error}"

    except Exception as error:

        return f"ERROR: Image generation failed: {error}"