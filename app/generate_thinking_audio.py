import asyncio
import sys
from pathlib import Path

from requests.help import main

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "audio" / "frontend"

STARTER_PHARASES = [
  ("starter_1", "One moment, Please."),
  ("starter_2", "Sure, one moment."),
  ("starter_3", "Let me think about that."),
  ("starter_4", "Just a second, I'm thinking."),
  ("starter_5", "Processing your request, please wait."),
  ("starter_6", "I'm processing your request, please wait."),
  ("starter_7", "I'm processing your request, please wait."),
  ("starter_8", "I'm processing your request, please wait."),
  ("starter_9", "I'm processing your request, please wait."),
  ("starter_10", "I'm processing your request, please wait."),
  ("starter_11", "I'm processing your request, please wait."),
  ("starter_12", "I'm processing your request, please wait."),
  ("starter_13", "I'm processing your request, please wait."),
  ("starter_14", "I'm processing your request, please wait."),
  ("starter_15", "I'm processing your request, please wait."),
  ("starter_16", "I'm processing your request, please wait."),
]

PHRASES = STARTER_PHARASES
VOICE = "en-GB-RyanNeural"
RATE = "+15%"

async def generate_one(name:str, text:str) -> bool:
  try:
    import edge_tts
  except ImportError:
    return False
  path = AUDIO_DIR / f"{name}.mp3"
  try:
    communicate = edge_tts.Communicate(text, VOICE, rate=RATE)
    await communicate.save(path)
    print(f"Generated {path}")
    return True
  except Exception as e:
    print(f"Error generating {path}: {e}")
    return False
  async def main():
    try:
      import edge_tts
    except ImportError:
      print("edge_tts not installed, skipping audio generation")
      return 1
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    for f in AUDIO_DIR.glob("followup_*.mp3"):
      try:
        f.unlink()
        print(f"Deleted existing file {f}")
      except OSError:
        pass
      print(f"Generating thinking audio in {AUDIO_DIR}")
      success = 0

    for name, text in PHRASES:
      if await generate_one(name, text):
        success += 1
    print(f"Generated {success}/{len(PHRASES)} audio files")
    return 0 if success == len(PHRASES) else 1

if __name__ == "__main__":
  try:
    sys.exit(asyncio.run(main()))
  except KeyboardInterrupt:
    exitcode = 130
    sys.exit(exitcode)
