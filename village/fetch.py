"""Download every Chess.com game for a player into data/games.json."""
import json, os, sys, time, urllib.error, urllib.request

USER = (sys.argv[1] if len(sys.argv) > 1 else "MrTazz16").lower()
UA = {"User-Agent": f"ChessAI village (github.com/TarrinSk/ChessAI; player {USER})"}


def get(url):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=30).read()
        except urllib.error.HTTPError as err:
            if err.code == 404:  # an empty or missing month
                return None
            last = err; time.sleep(2 + attempt * 3)
            continue
        except Exception as err:  # rate limits / transient errors
            last = err
            time.sleep(2 + attempt * 3)
    raise last


MAX_GAMES = int(os.environ.get("MAX_GAMES", "0"))  # newest first, stop once this many are in hand
archives = json.loads(get(f"https://api.chess.com/pub/player/{USER}/games/archives"))["archives"]
games, used = [], 0
for url in reversed(archives):
    body = get(url); used += 1
    if body:
        games += json.loads(body).get("games", [])
    if MAX_GAMES and len(games) >= MAX_GAMES:
        break
    time.sleep(0.3)
archives = archives[-used:]
os.makedirs("data", exist_ok=True)
json.dump(games, open("data/games.json", "w"))
print(f"{len(archives)} months, {len(games)} games")
