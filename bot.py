
import os
import re
import json
import sqlite3
import asyncio

import discord
from discord.ext import commands
from dotenv import load_dotenv
from openai import AsyncOpenAI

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

    # Ignore other bots
    if message.author.bot:
        return

    # Only respond when explicitly mentioned
    if bot.user not in message.mentions:
        return

    # Remove the bot mention from the prompt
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

    # Conversation memory is separated by user and channel
    conversation_id = (
        f"{message.guild.id if message.guild else 'DM'}:"
        f"{message.channel.id}:"
        f"{message.author.id}"
    )

    # Allow users to clear their own conversation
    if prompt.lower() in (
        "forget this conversation",
        "clear memory",
        "reset memory"
    ):
        clear_history(conversation_id)
        await message.reply("Conversation memory cleared!")
        return

    history = load_history(conversation_id)

    history.append({
        "role": "user",
        "content": prompt
    })

    try:
        async with message.channel.typing():

            model = await get_model()

            response = await ai.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    *history
                ],
                temperature=0.7,
                max_tokens=1200
            )

            answer = response.choices[0].message.content

            if not answer:
                answer = "I couldn't generate a response."

            history.append({
                "role": "assistant",
                "content": answer
            })

            save_history(conversation_id, history)

        # Discord messages have a 2000-character limit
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

