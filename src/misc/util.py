import os


def get_param(name: str, prompt: str = None) -> str:
    return (
        os.environ.get(name)
        if os.environ.get(name)
        else input(prompt if prompt else f"Enter your {name}: ")
    )


def get_env(name: str, default: str = None) -> str:
    return os.getenv(name) if os.getenv(name) else default
