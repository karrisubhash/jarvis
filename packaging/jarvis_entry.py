"""Entry point of the packaged app (Jarvis.exe). People start it by double-clicking, so after an
error the window stays open until Enter is pressed: otherwise the message vanishes with it."""

import sys
import traceback

from app.main import main


def run() -> int:
    try:
        code = main()
    except KeyboardInterrupt:
        return 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    if code and sys.stdin is not None and sys.stdin.isatty():
        try:
            input("\nPress Enter to close this window.")
        except (EOFError, KeyboardInterrupt):
            pass
    return code


if __name__ == "__main__":
    sys.exit(run())
