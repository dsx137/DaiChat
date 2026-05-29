import os

from src.base import models

if __name__ == "__main__":
    bot = models.Gemini(api_key=os.environ["GEMINI_API_KEY"])
    print(bot.chat("how are you?"))
