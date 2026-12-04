import os
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import ToolMessage

from tools.image_generation import generate_image
from tools.web_search import web_search_tool
from fastapi.middleware.cors import CORSMiddleware



# =====================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


# =====================================
# 2. IMAGE STORAGE
# =====================================

OUTPUT_DIR = Path("generated_images").resolve()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 3. INITIALIZE GROQ LLM
# =====================================

# =====================================
# 4. REGISTER AGENT TOOLS
# =====================================

tools = [generate_image]

if web_search_tool is not None:
    tools.insert(0, web_search_tool)


# =====================================
# 5. SYSTEM PROMPT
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
- Be helpful, professional and accurate.

"""


# =====================================
# 6. CREATE LANGCHAIN AGENT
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
# 7. INITIALIZE FASTAPI
# =====================================

app = FastAPI(
    title="AI Personal Assistant API",
    description="AI assistant with web search and image generation.",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Serve generated images through HTTP.
app.mount(
    "/generated_images",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="generated_images"
)


# =====================================
# 8. REQUEST MODELS
# =====================================

class ChatRequest(BaseModel):

    message: str = Field(min_length=1, max_length=10000)

    history: list[dict] = Field(default_factory=list)


class ImageRequest(BaseModel):

    prompt: str = Field(min_length=1, max_length=5000)


# =====================================
# 9. IMAGE PATH EXTRACTOR
# =====================================

def extract_image_path(tool_messages):

    for message in tool_messages:

        if not isinstance(message, ToolMessage):
            continue

        content = message.content

        if not isinstance(content, str):
            continue

        image_path = None

        # New image tool response.
        if "IMAGE_GENERATED:" in content:

            image_path = (
                content.split("IMAGE_GENERATED:", 1)[1]
                .split("\n")[0]
                .strip()
            )

        # Support your older image tool response.
        elif "File location:" in content:

            image_path = (
                content.split("File location:", 1)[1]
                .split("\n")[0]
                .strip()
            )

        if image_path:

            path = Path(image_path).resolve()

            # Ensure the image belongs to our image directory.
            if not path.is_relative_to(OUTPUT_DIR):
                continue

            if path.is_file():

                return f"/generated_images/{path.name}"

    return None


# =====================================
# 10. HEALTH CHECK
# =====================================

@app.get("/")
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
# 11. CHAT POST ENDPOINT
# =====================================

@app.post("/chat")
def chat(request: ChatRequest):

    try:
        if agent is None:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Add it to a .env file."
            )

        # Accept only user and assistant history.
        conversation = []

        for item in request.history:

            role = item.get("role")

            if role not in ["user", "assistant"]:
                continue

            content = item.get("content")

            if isinstance(content, str):

                conversation.append({
                    "role": role,
                    "content": content
                })

        # Add current user message.
        conversation.append({
            "role": "user",
            "content": request.message
        })

        # Execute LangChain agent.
        response = agent.invoke({
            "messages": conversation
        })

        messages = response["messages"]

        # Extract final AI response.
        final_message = next(
            (
                message
                for message in reversed(messages)
                if getattr(message, "type", None) == "ai"
                and not getattr(message, "tool_calls", [])
            ),
            None
        )

        if final_message is None:
            raise RuntimeError("Agent did not return a final response.")

        answer = final_message.content

        if not isinstance(answer, str):
            answer = str(answer)

        # Extract generated image.
        image_url = extract_image_path(messages)

        # Return updated conversation history.
        updated_history = [
            {
                "role": message.get("role"),
                "content": message.get("content")
            }
            for message in conversation
        ]

        updated_history.append({
            "role": "assistant",
            "content": answer
        })

        return {
            "success": True,
            "response": answer,
            "image_url": image_url,
            "history": updated_history
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =====================================
# 12. DIRECT IMAGE GENERATION ENDPOINT
# =====================================

@app.post("/generate-image")
def generate_image_api(request: ImageRequest):

    try:

        # Directly invoke FLUX image generation.
        result = generate_image.invoke({
            "prompt": request.prompt
        })

        if not isinstance(result, str):
            raise RuntimeError("Unexpected image tool response.")

        if result.startswith("ERROR:"):
            raise RuntimeError(result)

        # Extract image path.
        image_url = None

        if "IMAGE_GENERATED:" in result:

            image_path = (
                result.split("IMAGE_GENERATED:", 1)[1]
                .split("\n")[0]
                .strip()
            )

            path = Path(image_path).resolve()

            if path.is_relative_to(OUTPUT_DIR) and path.is_file():

                image_url = f"/generated_images/{path.name}"

        elif "File location:" in result:

            image_path = (
                result.split("File location:", 1)[1]
                .split("\n")[0]
                .strip()
            )

            path = Path(image_path).resolve()

            if path.is_relative_to(OUTPUT_DIR) and path.is_file():

                image_url = f"/generated_images/{path.name}"

        if not image_url:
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

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =====================================
# 13. TERMINAL CHAT (OPTIONAL)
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

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\nAssistant: Goodbye!")
            break

        conversation.append({
            "role": "user",
            "content": user_input
        })

        try:
            if agent is None:
                print(
                    "\nError: GROQ_API_KEY is missing. "
                    "Add it to a .env file."
                )
                conversation.pop()
                continue

            response = agent.invoke({
                "messages": conversation
            })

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

            conversation.pop()


# =====================================
# 14. RUN TERMINAL APPLICATION
# =====================================

if __name__ == "__main__":

    main()