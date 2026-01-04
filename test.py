from src.base import models

if __name__ == "__main__":
    bot = models.Cohere(api_key="6VSuURLtXBjDCVJr5cHrSE2TdJHOLHclY9E8dxig")
    print(bot.chat("how are you?"))
