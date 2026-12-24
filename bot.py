
import os
import re
import json
import sqlite3

import discord
from discord.ext import commands
from dotenv import load_dotenv
from openai import AsyncOpenAI

from research import WEB_SEARCH_TOOL, web_search


# -----------------------------
# Configuration
# -----------------------------

load_dotenv()

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")

LM_URL = os.getenv(
    "LM_STUDIO_URL",
    "http://127.0.0.1:1234/v1"
)

MODEL = os.getenv("LM_MODEL", "").strip()

if not DISCORD_TOKEN:
    raise RuntimeError("Missing DISCORD_TOKEN in .env")

ai = AsyncOpenAI(
    base_url=LM_URL,
    api_key="lm-studio"
)


# -----------------------------
# Local conversation database
# -----------------------------

DB_FILE = "memory.db"
MAX_HISTORY = 20
MAX_TOOL_CALLS = 3


def initialize_database():

    with sqlite3.connect(DB_FILE) as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                history TEXT NOT NULL
            )
        """)


def load_history(conversation_id):

    with sqlite3.connect(DB_FILE) as db:

        result = db.execute(
            "SELECT history FROM conversations WHERE conversation_id = ?",
            (conversation_id,)
        ).fetchone()

    if result:
        return json.loads(result[0])

    return []


def save_history(conversation_id, history):

    history = history[-MAX_HISTORY:]

    with sqlite3.connect(DB_FILE) as db:

        db.execute("""
            INSERT OR REPLACE INTO conversations
            (conversation_id, history)
            VALUES (?, ?)
        """, (conversation_id, json.dumps(history)))


def clear_history(conversation_id):

    with sqlite3.connect(DB_FILE) as db:

        db.execute(
            "DELETE FROM conversations WHERE conversation_id = ?",
            (conversation_id,)
        )


# -----------------------------
# Discord setup
# -----------------------------

intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(
    command_prefix="!",
    intents=intents
)


with open("system_prompt.txt", "r", encoding="utf-8") as file:
    SYSTEM_PROMPT = file.read()


# -----------------------------
# Model detection
# -----------------------------

async def get_model():

    global MODEL

    if MODEL:
        return MODEL

    models = await ai.models.list()

    if not models.data:
        raise RuntimeError(
            "No models found. Load a model in LM Studio."
        )

    MODEL = models.data[0].id

    print(f"Using model: {MODEL}")

    return MODEL


# -----------------------------
# AI response and tool calling
# -----------------------------

async def generate_response(model, messages):

    # First request: give Qwen3 access to web search.

    response = await ai.chat.completions.create(
        model=model,
        messages=messages,
        tools=[WEB_SEARCH_TOOL],
        tool_choice="auto",
        temperature=0.7,
        max_tokens=1200
    )

    assistant_message = response.choices[0].message

    tool_calls = assistant_message.tool_calls or []

    # No tools requested. Return the normal response.

    if not tool_calls:
        return assistant_message.content

    print(f"Vladimir requested {len(tool_calls)} tool call(s).")

    # Store sources returned by successful searches.

    collected_sources = []

    # Prepare the assistant tool-call message.

    prepared_calls = []

    for index, call in enumerate(tool_calls):

        raw_arguments = call.function.arguments or "{}"

        if not isinstance(raw_arguments, str):
            raw_arguments = json.dumps(raw_arguments)

        prepared_calls.append({
            "id": call.id or f"tool_call_{index}",
            "name": call.function.name,
            "arguments": raw_arguments
        })

    messages.append({
        "role": "assistant",
        "content": assistant_message.content or "",
        "tool_calls": [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": call["arguments"]
                }
            }
            for call in prepared_calls
        ]
    })

    # Execute the requested tools through Python.

    for index, call in enumerate(prepared_calls):

        if index >= MAX_TOOL_CALLS:

            result = {
                "error": "Maximum number of tool calls reached."
            }

        else:

            try:

                arguments = json.loads(call["arguments"])

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Tool arguments must be a JSON object."
                    )

                if call["name"] != "web_search":
                    raise ValueError(
                        f"Unknown tool: {call['name']}"
                    )

                # Execute Tavily search.

                result = await web_search(
                    query=arguments.get("query"),
                    domains=arguments.get("domains", [])
                )

                # Collect sources for automatic attribution.

                for item in result.get("results", []):

                    url = item.get("url")

                    if url and not any(
                        source.get("url") == url
                        for source in collected_sources
                    ):

                        collected_sources.append(item)

                print("Web search completed.")

            except Exception as error:

                print(f"Research tool error: {error}")

                result = {
                    "error": str(error)[:500]
                }

        # Return the tool result to the language model.

        messages.append({
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(
                result,
                ensure_ascii=False
            )
        })

    # Second request: let Qwen3 analyze the search results.
    # Tools are deliberately omitted from this request.

    final_response = await ai.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.7,
        max_tokens=1200
    )

    answer = final_response.choices[0].message.content or (
        "I couldn't generate a response."
    )

    # -----------------------------
    # Automatic source attribution
    # -----------------------------

    if collected_sources:

        answer += "\n\n### Sources\n"

        for index, source in enumerate(collected_sources, 1):

            title = source.get("title") or "Untitled"
            url = source.get("url")
            published = source.get("published_date")

            if not url:
                continue

            answer += f"\n[{index}] [{title}]({url})"

            if published:
                answer += f" — {published}"

        answer += (
            "\n\n*These are search results. "
            "The full webpages have not necessarily been retrieved or verified.*"
        )

    return answer


# -----------------------------
# Discord events
# -----------------------------

@bot.event
async def on_ready():

    initialize_database()

    print("--------------------------------")
    print(f"Logged in as {bot.user}")
    print("Vladimir is online!")
    print("--------------------------------")

    try:

        model = await get_model()

        print(f"LM Studio model: {model}")

    except Exception as error:

        print(f"LM Studio connection error: {error}")


@bot.event
async def on_message(message):

    # Ignore other bots.

    if message.author.bot:
        return

    # Only respond when explicitly mentioned.

    if bot.user not in message.mentions:
        return

    # Remove the bot mention from the prompt.

    prompt = re.sub(
        rf"<@!?{bot.user.id}>",
        "",
        message.content
    ).strip()

    if not prompt:

        await message.reply(
            "Hey! What would you like to talk about?"
        )

        return

    # Separate conversation history by user and channel.

    conversation_id = (
        f"{message.guild.id if message.guild else 'DM'}:"
        f"{message.channel.id}:"
        f"{message.author.id}"
    )

    # Allow users to clear their own conversation.

    if prompt.lower() in (
        "forget this conversation",
        "clear memory",
        "reset memory"
    ):

        clear_history(conversation_id)

        await message.reply("Conversation memory cleared!")

        return

    history = load_history(conversation_id)

    # Build the current request without modifying saved history yet.

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        *history,
        {
            "role": "user",
            "content": prompt
        }
    ]

    try:

        async with message.channel.typing():

            model = await get_model()

            answer = await generate_response(
                model,
                messages
            )

            if not answer:
                answer = "I couldn't generate a response."

            # Save only normal conversation messages.
            # Intermediate research calls remain temporary.

            history.extend([
                {
                    "role": "user",
                    "content": prompt
                },
                {
                    "role": "assistant",
                    "content": answer
                }
            ])

            save_history(conversation_id, history)

        # Discord messages have a 2000-character limit.

        chunks = [
            answer[i:i + 1900]
            for i in range(0, len(answer), 1900)
        ]

        for chunk in chunks:

            await message.reply(
                chunk,
                mention_author=False
            )

    except Exception as error:

        print(f"Error: {error}")

        await message.reply(
            "I encountered an error connecting to my AI model. "
            "Please check that LM Studio is running and a model is loaded."
        )


# -----------------------------
# Start bot
# -----------------------------

bot.run(DISCORD_TOKEN)
