"""EigenRacer – eine KI, die sich das Rennfahren selbst beibringt. Start: python main.py"""
import sys

if sys.version_info < (3, 10):
    sys.exit("EigenRacer braucht Python 3.10 oder neuer.")

try:
    import pygame  # noqa: F401
    import torch  # noqa: F401
except ImportError as e:
    sys.exit(f"Fehlendes Paket: {e.name}. Bitte zuerst setup_windows.bat bzw. setup_linux.sh ausführen.")

from racer.app import main

if __name__ == "__main__":
    main()
