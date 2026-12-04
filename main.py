import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import ToolMessage

from tools.image_generation import generate_image
from tools.web_search import web_search_tool


# =====================================
# 1. ENVIRONMENT
# =====================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Optional: comma-separated list, e.g. "https://your-site.netlify.app"
# Defaults to "*" (any origin).
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if o.strip()
]

# Public URL of this backend. Render sets RENDER_EXTERNAL_URL automatically.
PUBLIC_BASE_URL = (
    os.getenv("PUBLIC_BASE_URL")
    or os.getenv("RENDER_EXTERNAL_URL")
    or ""
).rstrip("/")


# =====================================
# 2. IMAGE STORAGE
# =====================================

OUTPUT_DIR = Path("generated_images").resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
IMAGE_MARKERS = ("IMAGE_GENERATED:", "File location:")


# =====================================
# 3. AGENT TOOLS
# =====================================

tools = [generate_image]

if web_search_tool is not None:
    tools.insert(0, web_search_tool)


# =====================================
# 4. SYSTEM PROMPT
# =====================================

SYSTEM_PROMPT = """

You are an advanced AI personal assistant.

You can help users with:
- General questions
- Programming
- Research
- Web searches
- Image generation
- Problem solving

TOOLS:

1. TAVILY WEB SEARCH
2. FLUX.2 DEV IMAGE GENERATION

WEB SEARCH:

Use Tavily when users request:
- Latest information
- Current news
- Recent developments
- Updated technology information
- Research requiring current sources

IMAGE GENERATION:

Whenever a user explicitly requests an image:

1. Understand the requested image.
2. Create a detailed generation prompt.
3. Include lighting, composition, perspective,
   environment and visual details.
4. Call generate_image.
5. Confirm image generation only if successful.

For realistic images, prioritize:
- Realistic textures
- Natural lighting
- Accurate proportions
- Professional photography
- Detailed environments
- High visual quality

IMPORTANT:

- Never claim an image was generated if the tool failed.
- Never invent search results.
- Never invent image URLs.
- Do not put image links or file paths in your reply. The app displays the image automatically.
- Be helpful, professional and accurate.

"""


# =====================================
# 5. LANGCHAIN AGENT
# =====================================

agent = None

if GROQ_API_KEY:
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.3,
        max_retries=2,
        timeout=60,
        api_key=GROQ_API_KEY
    )
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT
    )


# =====================================
# 6. FASTAPI APP
# =====================================

app = FastAPI(
    title="AI Personal Assistant API",
    description="AI assistant with web search and image generation.",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/generated_images",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="generated_images"
)


# =====================================
# 7. REQUEST MODELS
# =====================================

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    history: list[dict] = Field(default_factory=list)


class ImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=5000)


# =====================================
# 8. IMAGE HELPERS
# =====================================

def public_url(path: str) -> str:
    """Absolute URL when the public base is known, otherwise relative."""
    return f"{PUBLIC_BASE_URL}{path}" if PUBLIC_BASE_URL else path


def image_url_from_text(text: str):
    """
    Find an image path in tool output and return its public URL.

    If the tool saved the file outside generated_images/, the file is
    copied into generated_images/ so it can be served.
    """
    for marker in IMAGE_MARKERS:

        if marker not in text:
            continue

        raw = text.split(marker, 1)[1].split("\n")[0].strip().strip("'\"")

        if not raw:
            continue

        name = Path(raw).name

        if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
            print(f"[image] Unsupported file type: {raw}")
            continue

        target = OUTPUT_DIR / name

        # Already in the served folder.
        if target.is_file():
            return public_url(f"/generated_images/{name}")

        # Saved somewhere else: find it and copy it in.
        for candidate in (Path(raw), Path.cwd() / raw):
            try:
                if candidate.is_file():
                    shutil.copy2(candidate, target)
                    return public_url(f"/generated_images/{name}")
            except OSError as error:
                print(f"[image] Copy failed for {candidate}: {error}")

        print(f"[image] File not found: {raw} | served dir: {OUTPUT_DIR}")

    return None


def extract_image_path(tool_messages):
    """Return the image URL from the first ToolMessage that contains one."""
    for message in tool_messages:

        if not isinstance(message, ToolMessage):
            continue

        if isinstance(message.content, str):
            url = image_url_from_text(message.content)
            if url:
                return url

    return None


# =====================================
# 9. HEALTH CHECK
# =====================================

@app.api_route("/", methods=["GET", "HEAD"])
def home():
    return {
        "status": "online",
        "message": "AI Personal Assistant API is running.",
        "tools": [
            "Tavily Web Search",
            "Cloudflare FLUX.2 Dev Image Generation"
        ]
    }


# =====================================
# 10. CHAT ENDPOINT
# =====================================

@app.post("/chat")
def chat(request: ChatRequest):

    try:
        if agent is None:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Add it to the environment variables."
            )

        # Accept only user and assistant text history.
        conversation = []

        for item in request.history:

            role = item.get("role")
            content = item.get("content")

            if role in ("user", "assistant") and isinstance(content, str):
                conversation.append({"role": role, "content": content})

        conversation.append({"role": "user", "content": request.message})

        response = agent.invoke({"messages": conversation})
        messages = response["messages"]

        # Final AI answer (last AI message without tool calls).
        final_message = next(
            (
                m for m in reversed(messages)
                if getattr(m, "type", None) == "ai"
                and not getattr(m, "tool_calls", [])
            ),
            None
        )

        if final_message is None:
            raise RuntimeError("Agent did not return a final response.")

        answer = final_message.content

        if not isinstance(answer, str):
            answer = str(answer)

        # Image created during THIS request only.
        # (Skip the earlier history, which holds no ToolMessages anyway.)
        image_url = extract_image_path(messages)

        updated_history = list(conversation)
        updated_history.append({"role": "assistant", "content": answer})

        return {
            "success": True,
            "response": answer,
            "image_url": image_url,
            "history": updated_history
        }

    except Exception as error:
        print(f"[chat] Error: {error}")
        raise HTTPException(status_code=500, detail=str(error))


# =====================================
# 11. DIRECT IMAGE ENDPOINT
# =====================================

@app.post("/generate-image")
def generate_image_api(request: ImageRequest):

    try:
        result = generate_image.invoke({"prompt": request.prompt})

        if not isinstance(result, str):
            raise RuntimeError("Unexpected image tool response.")

        if result.startswith("ERROR:"):
            raise RuntimeError(result)

        image_url = image_url_from_text(result)

        if not image_url:
            print(f"[generate-image] Tool output was: {result[:500]}")
            raise RuntimeError(
                "Image was not saved or its path could not be verified."
            )

        return {
            "success": True,
            "message": "Image generated successfully!",
            "prompt": request.prompt,
            "image_url": image_url
        }

    except Exception as error:
        print(f"[generate-image] Error: {error}")
        raise HTTPException(status_code=500, detail=str(error))


# =====================================
# 12. TERMINAL CHAT (OPTIONAL)
# =====================================

def main():

    print("\n===================================")
    print("       AI PERSONAL ASSISTANT")
    print("===================================")
    print("Tools:")
    print("- Web Search: Tavily")
    print("- Image Generation: FLUX.2 Dev")
    print("\nType 'exit' to stop.\n")

    conversation = []

    while True:

        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "bye"):
            print("\nAssistant: Goodbye!")
            break

        if agent is None:
            print("\nError: GROQ_API_KEY is missing. Add it to a .env file.")
            continue

        previous = list(conversation)
        conversation.append({"role": "user", "content": user_input})

        try:
            response = agent.invoke({"messages": conversation})
            conversation = response["messages"]
            final_message = conversation[-1]

            print("\nAssistant:")

            if isinstance(final_message.content, str):
                print(final_message.content)
            else:
                for block in final_message.content:
                    if block.get("type") == "text":
                        print(block.get("text", ""))

        except Exception as error:
            print("\nError:", error)
            conversation = previous  # roll back to the state before this turn


if __name__ == "__main__":
    main()
