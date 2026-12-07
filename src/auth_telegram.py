import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from telethon import TelegramClient

from src.harvesters.telegram_harvester import build_proxy_from_env


async def authorize() -> None:
    load_dotenv()
    api_id = int(os.environ["TG_API_ID"])
    api_hash = os.environ["TG_API_HASH"]
    session_path = os.getenv("TG_SESSION_PATH", "data/osint_worker")
    Path(session_path).parent.mkdir(parents=True, exist_ok=True)

    proxy = build_proxy_from_env()
    print(f"Connecting to Telegram (proxy={'ON' if proxy else 'OFF'})...")
    client = TelegramClient(session_path, api_id, api_hash, proxy=proxy)
    await client.start()
    me = await client.get_me()
    print(f"Authorized successfully as id={me.id}, username={me.username}")
    print(f"Session saved to: {session_path}.session")
    await client.disconnect()


if __name__ == "__main__":
    asyncio.run(authorize())